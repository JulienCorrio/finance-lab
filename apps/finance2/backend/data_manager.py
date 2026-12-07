"""
Data Manager module for fetching, caching, and preprocessing historical financial data.
Supports 20+ years of history, multi-source downloads (yfinance + Stooq fallback),
universal asset search (tickers, company names, cryptos, ISIN), and disk caching.
"""

import os
import io
import logging
import hashlib
import requests
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data_cache")

USER_AGENT = "Mozilla/5.0"

SURVIVORSHIP_BIAS_DISCLAIMER = (
    "Avertissement méthodologique (Biais du survivant) : Les univers prédéfinis reflètent la "
    "composition actuelle des indices. Les entreprises radiées, en faillite ou sorties des indices "
    "au fil des 10 à 20 dernières années n'y figurent pas. Par conséquent, les rendements historiques "
    "simulés sont structurellement optimistes (survivorship bias)."
)

# Large predefined universes (S&P 500 Leaders, Tech 20, Global ETFs, CAC 40, Crypto Top 20)
PREDEFINED_UNIVERSES = {
    "tech_leaders_20": {
        "name": "US Tech Leaders (20 Actions)",
        "tickers": [
            "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "AMD", "NFLX",
            "ADBE", "CRM", "INTC", "CSCO", "QCOM", "ORCL", "IBM", "TXN", "NOW", "AMAT"
        ]
    },
    "sp500_top_40": {
        "name": "S&P 500 Top 40 Multi-Secteurs (40 Actions US)",
        "tickers": [
            "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "BRK-B", "LLY", "AVGO", "JPM",
            "TSLA", "UNH", "V", "PG", "MA", "COST", "HD", "JNJ", "ABBV", "WMT",
            "BAC", "KO", "MRK", "PEP", "CVX", "XOM", "DIS", "ADBE", "MCD", "CSCO",
            "ACN", "ABT", "LIN", "CRM", "VZ", "TMO", "NFLX", "AMD", "NKE", "INTC"
        ]
    },
    "etf_global_macro": {
        "name": "ETFs Macro Diversifiés (Actions, Bons, Or, Matières, Immo)",
        "tickers": ["SPY", "QQQ", "IWM", "EEM", "VGK", "TLT", "IEF", "LQD", "HYG", "GLD", "SLV", "DBC", "VNQ"]
    },
    "cac40_leaders": {
        "name": "France / CAC 40 Leaders (Euronext Paris)",
        "tickers": ["MC.PA", "OR.PA", "RMS.PA", "TTE.PA", "AIR.PA", "SAN.PA", "SU.PA", "BNP.PA", "AI.PA", "EL.PA", "SAF.PA", "CS.PA", "DG.PA"]
    },
    "crypto_top_15": {
        "name": "Crypto Majors (USD)",
        "tickers": ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "ADA-USD", "XRP-USD", "AVAX-USD", "LINK-USD", "DOT-USD", "NEAR-USD", "MATIC-USD", "LTC-USD"]
    }
}


class DataManager:
    def __init__(self, cache_dir: str = CACHE_DIR):
        self.cache_dir = cache_dir

    def _get_cache_path(self, ticker: str, start_date: str, end_date: str, source: str = "yfinance") -> str:
        safe_ticker = ticker.replace("/", "_").replace("^", "IDX_").replace(":", "_").replace("-", "_")
        key = f"{safe_ticker}_{start_date}_{end_date}_{source}"
        hash_str = hashlib.md5(key.encode()).hexdigest()[:10]
        return os.path.join(self.cache_dir, f"{safe_ticker}_{source}_{hash_str}.parquet")

    @staticmethod
    def _normalize_frame(df: pd.DataFrame, source: str) -> pd.DataFrame:
        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]
        df.index = pd.to_datetime(df.index)
        if getattr(df.index, "tz", None) is not None:
            df.index = df.index.tz_localize(None)
        df.index.name = "date"
        df = df.sort_index()
        for col in ["open", "high", "low", "close", "volume"]:
            if col not in df.columns and "close" in df.columns:
                df[col] = df["close"]
        df.attrs["source"] = source
        df.attrs["price_adjustment"] = "yfinance auto_adjust=True" if source == "yfinance" else "Stooq OHLC; dividendes non garantis ajustés"
        return df

    @staticmethod
    def _cache_is_fresh(df: pd.DataFrame, end_date: str) -> bool:
        if df.empty:
            return False
        try:
            end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
        except ValueError:
            return False
        today = datetime.now().date()
        # Historical requests are immutable. For recent requests, refresh a cache
        # that has not reached a recent completed session or contains today's
        # possibly partial bar.
        if end_dt >= today - timedelta(days=10):
            last_date = pd.Timestamp(df.index.max()).date()
            if last_date >= today or last_date < today - timedelta(days=7):
                return False
        return True

    def search_assets(self, query: str) -> List[Dict[str, Any]]:
        """
        Universal asset resolver. Searches by ticker, company name, crypto, or ISIN code.
        Uses Yahoo Finance search API with rich metadata.
        """
        query = query.strip()
        if not query:
            return []

        try:
            url = f"https://query2.finance.yahoo.com/v1/finance/search?q={requests.utils.quote(query)}"
            headers = {"User-Agent": USER_AGENT}
            resp = requests.get(url, headers=headers, timeout=5)
            if resp.status_code != 200:
                return []

            data = resp.json()
            results = []
            for item in data.get("quotes", []):
                sym = item.get("symbol")
                if not sym:
                    continue
                name = item.get("shortname") or item.get("longname") or sym
                quote_type = item.get("quoteType", "EQUITY")
                exchange = item.get("exchDisp") or item.get("exchange", "")

                results.append({
                    "symbol": sym,
                    "name": name,
                    "type": quote_type,
                    "exchange": exchange,
                    "display": f"{sym} - {name} ({exchange})"
                })
            return results
        except Exception as e:
            logger.warning(f"Error searching assets for '{query}': {e}")
            return []

    def fetch_ticker_data(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        force_refresh: bool = False,
        source: str = "auto"
    ) -> pd.DataFrame:
        """
        Fetch OHLCV historical data with 20+ years depth support and multi-source fallback.
        1. Local Parquet cache
        2. yfinance Ticker.history (adjusted, accurate)
        3. Stooq.com fallback
        """
        ticker = ticker.strip().upper()
        if not ticker:
            return pd.DataFrame()

        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        if end_dt <= start_dt:
            raise ValueError("end_date doit être strictement postérieure à start_date (borne exclusive).")
        if end_dt.date() > datetime.now().date():
            raise ValueError("end_date ne peut pas être une date future; la borne est exclusive.")
        source = source.lower().strip()
        if source not in {"auto", "yfinance", "stooq"}:
            raise ValueError("source doit être 'auto', 'yfinance' ou 'stooq'.")
        sources = ["yfinance", "stooq"] if source == "auto" else [source]

        # Cache identity includes ticker, requested interval, and provider.
        if not force_refresh:
            for provider in sources:
                cache_file = self._get_cache_path(ticker, start_date, end_date, provider)
                if not os.path.exists(cache_file):
                    continue
                try:
                    cached = pd.read_parquet(cache_file)
                    cached = self._normalize_frame(cached, provider)
                    if self._cache_is_fresh(cached, end_date):
                        return cached
                    logger.info("Cache périmé pour %s; téléchargement à nouveau.", ticker)
                except Exception as e:
                    logger.warning("Cache illisible pour %s; suppression avant téléchargement: %s", ticker, e)
                try:
                    os.remove(cache_file)
                except FileNotFoundError:
                    pass

        # Add warmup period (120 days before requested start_date) for technical indicators
        try:
            warmup_start = (start_dt - timedelta(days=120)).strftime("%Y-%m-%d")
        except ValueError:
            raise ValueError("Les dates doivent être au format AAAA-MM-JJ.")

        df = pd.DataFrame()
        used_source = ""
        for provider in sources:
            if provider == "yfinance":
                df = self._fetch_from_yfinance(ticker, warmup_start, end_date)
            else:
                logger.info("Attempting Stooq fallback for %s...", ticker)
                df = self._fetch_from_stooq(ticker, warmup_start, end_date)
            if df is not None and not df.empty:
                used_source = provider
                break

        if df is None or df.empty:
            return pd.DataFrame()

        df = self._normalize_frame(df, used_source)
        # Keep the same exclusive end-date contract for every provider.
        df = df.loc[(df.index >= pd.Timestamp(warmup_start)) & (df.index < pd.Timestamp(end_date))]
        cache_file = self._get_cache_path(ticker, start_date, end_date, used_source)
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            df.to_parquet(cache_file)
        except Exception as e:
            logger.warning("Could not write cache for %s: %s", ticker, e)
        return df

    def _fetch_from_yfinance(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        try:
            logger.info(f"Downloading from Yahoo Finance: {ticker} ({start_date} to {end_date})...")
            t_obj = yf.Ticker(ticker)
            # Ticker.history handles 20+ years without the yf.download multi-index bugs
            hist = t_obj.history(start=start_date, end=end_date, auto_adjust=True)
            if hist is not None and not hist.empty:
                return hist
        except Exception as e:
            if "rate limit" in str(e).lower() or "too many requests" in str(e).lower():
                raise DataRateLimitError(str(e)) from e
            logger.warning(f"yfinance download failed for {ticker}: {e}")
        return pd.DataFrame()

    def _fetch_from_stooq(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Free Stooq CSV historical data fallback. Excellent for US & global equities 20+ years.
        """
        try:
            # Format ticker for stooq (e.g. AAPL -> aapl.us)
            stooq_sym = ticker.lower()
            if not stooq_sym.endswith((".us", ".f", ".uk", ".pa")):
                stooq_sym = f"{stooq_sym}.us"

            url = f"https://stooq.com/q/d/l/?s={stooq_sym}&i=d"
            headers = {"User-Agent": USER_AGENT}
            resp = requests.get(url, headers=headers, timeout=8)
            if resp.status_code == 200 and "Date,Open,High,Low,Close" in resp.text:
                df = pd.read_csv(io.StringIO(resp.text), parse_dates=["Date"], index_col="Date")
                df = df.loc[(df.index >= pd.to_datetime(start_date)) & (df.index < pd.to_datetime(end_date))]
                return df
        except Exception as e:
            logger.warning(f"Stooq fallback failed for {ticker}: {e}")
        return pd.DataFrame()

    def fetch_universe_data(self, tickers: List[str], start_date: str, end_date: str) -> Dict[str, pd.DataFrame]:
        """
        Fetch historical data for a list of tickers.
        """
        universe_data = {}
        for ticker in tickers:
            ticker = ticker.strip().upper()
            if not ticker:
                continue
            df = self.fetch_ticker_data(ticker, start_date, end_date)
            if df is not None and not df.empty:
                universe_data[ticker] = df
        return universe_data

    def align_universe_close_prices(
        self,
        universe_data: Dict[str, pd.DataFrame],
        start_date: str,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Align closing prices on common dates across the universe.
        """
        series_dict = {}
        for ticker, df in universe_data.items():
            if "close" in df.columns and not df.empty:
                close = df["close"].copy()
                close.index = pd.to_datetime(close.index)
                if getattr(close.index, "tz", None) is not None:
                    close.index = close.index.tz_localize(None)
                close = close[~close.index.duplicated(keep="last")].sort_index()
                series_dict[ticker] = close

        if not series_dict:
            return pd.DataFrame()

        prices_df = pd.DataFrame(series_dict)
        # Use the union calendar, carry the last known close forward, and never
        # backfill from a future observation. Assets can only be traded on dates
        # present in their own source data.
        prices_df = prices_df.sort_index().ffill()
        req_start = pd.to_datetime(start_date)
        prices_df = prices_df.loc[prices_df.index >= req_start]
        if end_date is not None:
            prices_df = prices_df.loc[prices_df.index < pd.to_datetime(end_date)]
        return prices_df.dropna(how="all")

    @staticmethod
    def portfolio_warnings(tickers: List[str], universe_data: Optional[Dict[str, pd.DataFrame]] = None) -> List[str]:
        warnings = [SURVIVORSHIP_BIAS_DISCLAIMER]
        currency_by_suffix = {".PA": "EUR", ".L": "GBP", ".TO": "CAD", ".SW": "CHF", "-USD": "USD"}
        currencies = set()
        for ticker in tickers:
            upper = ticker.upper()
            currency = next((value for suffix, value in currency_by_suffix.items() if upper.endswith(suffix)), "USD")
            currencies.add(currency)
        if len(currencies) > 1:
            warnings.append("Le portefeuille mélange plusieurs devises sans conversion FX; les rendements ne sont pas comparables dans une devise unique.")
        crypto_flags = [ticker.upper().endswith("-USD") for ticker in tickers]
        if any(crypto_flags) and not all(crypto_flags):
            warnings.append("Panier mixte actions/crypto annualisé sur 252 séances; les rendements crypto 24/7 sont alignés sur le calendrier union.")
        if universe_data and any(df.attrs.get("source") == "stooq" for df in universe_data.values()):
            warnings.append("Certaines séries viennent de Stooq; l’ajustement des dividendes n’est pas garanti, contrairement à yfinance avec auto_adjust=True.")
        warnings.append("Actions et actifs 24/7 sont alignés sur le calendrier union avec report du dernier cours connu; aucun cours futur n’est rétro-propagé.")
        return warnings

    @staticmethod
    def annualization_periods(tickers: List[str]) -> int:
        normalized = [ticker.upper() for ticker in tickers]
        return 365 if normalized and all(ticker.endswith("-USD") for ticker in normalized) else 252


class DataRateLimitError(RuntimeError):
    """A data provider refused the request because its rate limit was reached."""


class DataUnavailableError(RuntimeError):
    """A ticker or benchmark could not be resolved by available data providers."""

    @staticmethod
    def get_predefined_universes() -> Dict[str, Dict]:
        return PREDEFINED_UNIVERSES
