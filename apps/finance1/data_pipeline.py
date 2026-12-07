"""Market and fundamentals data retrieval with provider fallback."""
from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf


class DataUnavailableError(RuntimeError):
    """Raised when no configured provider can return usable market data."""


@dataclass(frozen=True)
class ProviderResult:
    provider: str
    frame: pd.DataFrame
    adjustment_basis: str = "inconnu"


@dataclass(frozen=True)
class MarketRate:
    annual_rate: float
    currency: str
    source: str
    observed_on: pd.Timestamp


@dataclass(frozen=True)
class FXRate:
    rate: float
    source_currency: str
    target_currency: str
    source: str
    observed_on: pd.Timestamp


PROVIDERS = (
    "Yahoo Finance (sans clé)", "Alpha Vantage", "Financial Modeling Prep",
    "Twelve Data", "Finnhub", "Polygon.io", "Marketstack", "Tiingo",
    "EODHD", "Stooq (sans clé)",
)


_SUBUNIT_CURRENCIES = {
    "GBX": ("GBP", 0.01), "GBPENNY": ("GBP", 0.01),
    "ZAC": ("ZAR", 0.01), "ILA": ("ILS", 0.01),
}


def normalize_currency_code(currency: object) -> tuple[str, float]:
    """Return a major ISO currency code and its quote-unit scale.

    Some providers use case-sensitive/pseudo-ISO codes for minor units, such
    as ``GBp`` (pence). Detect them before uppercasing so GBP is not mistaken
    for a major-unit quote.
    """
    raw = str(currency or "").strip()
    if raw in {"GBp", "GBX", "gbpence"}:
        return "GBP", 0.01
    code = raw.upper()
    if code in _SUBUNIT_CURRENCIES:
        return _SUBUNIT_CURRENCIES[code]
    return code, 1.0


class MarketDataPipeline:
    """Fetches daily OHLCV data; API keys are provided per session and not saved."""

    def __init__(
        self,
        api_keys: dict[str, str] | None = None,
        timeout: int = 20,
        minimum_history_rows: int = 60,
        eodhd_default_exchange: str = "US",
    ) -> None:
        self.api_keys = api_keys or {}
        self.timeout = max(3, min(int(timeout), 120))
        self.minimum_history_rows = max(3, int(minimum_history_rows))
        self.eodhd_default_exchange = eodhd_default_exchange.strip().upper() or "US"

    def history(self, ticker: str, period: str = "5y", minimum_rows: int | None = None) -> ProviderResult:
        symbol = ticker.strip().upper()
        if not symbol:
            raise ValueError("Saisissez un ticker valide.")
        start_date = self._period_start(period)
        required_rows = max(3, int(minimum_rows or self.minimum_history_rows))
        loaders = [
            ("Yahoo Finance", lambda: self._yahoo(symbol, period)),
            ("Alpha Vantage", lambda: self._alpha_vantage(symbol, period)),
            ("Financial Modeling Prep", lambda: self._fmp(symbol, period)),
            ("Twelve Data", lambda: self._twelve(symbol, period)),
            ("Finnhub", lambda: self._finnhub(symbol, period)),
            ("Polygon.io", lambda: self._polygon(symbol, period)),
            ("Marketstack", lambda: self._marketstack(symbol, period)),
            ("Tiingo", lambda: self._tiingo(symbol, period)),
            ("EODHD", lambda: self._eodhd(symbol, period)),
            ("Stooq", lambda: self._stooq(symbol)),
        ]
        issues: list[str] = []
        for provider, loader in loaders:
            if provider not in ("Yahoo Finance", "Stooq") and not self._key_for(provider):
                continue
            try:
                frame = self._clean(loader())
                if start_date is not None and not frame.empty:
                    frame = frame.loc[frame.index >= start_date]
                if len(frame) >= required_rows:
                    return ProviderResult(
                        provider,
                        frame,
                        str(frame.attrs.get("price_adjustment", "brut / fournisseur")),
                    )
                issues.append(f"{provider}: {len(frame)} lignes valides (minimum demandé : {required_rows})")
            except Exception as exc:  # Providers have inconsistent error payloads.
                message = str(exc)
                for secret in self.api_keys.values():
                    if secret:
                        message = message.replace(secret, "[clé masquée]")
                issues.append(f"{provider}: {message[:180]}")
        raise DataUnavailableError("Aucune source n'a fourni de données. " + " | ".join(issues))

    def fundamentals(self, ticker: str) -> dict[str, Any]:
        """Return a best-effort quote and profile without inventing missing values."""
        data: dict[str, Any] = {}
        try:
            info = yf.Ticker(ticker).info
            data.update({
                "company": info.get("longName") or info.get("shortName") or ticker.upper(),
                "short_name": info.get("shortName"),
                "sector": info.get("sector", "—"),
                "industry": info.get("industry", "—"),
                "exchange": info.get("exchange", "—"),
                "market_cap": info.get("marketCap"),
                "shares": info.get("sharesOutstanding"),
                "beta": info.get("beta"),
                # Keep missing quote currency unknown; assuming USD can silently
                # apply the wrong FX rate to a non-US listing.
                "currency": info.get("currency"),
                # Do not assume that financial statements use the quote currency.
                "financial_currency": info.get("financialCurrency"),
                "quote_type": info.get("quoteType"),
                "price": info.get("currentPrice") or info.get("regularMarketPrice"),
                "trailing_pe": info.get("trailingPE"),
                "forward_pe": info.get("forwardPE"),
                "price_to_book": info.get("priceToBook"),
                "dividend_yield": info.get("dividendYield"),
                "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
                "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
            })
        except Exception:
            pass
        if not data.get("price"):
            try:
                quote = yf.Ticker(ticker).fast_info
                data["price"] = quote.get("lastPrice")
                data["shares"] = data.get("shares") or quote.get("shares")
                data["currency"] = data.get("currency") or quote.get("currency")
            except Exception:
                pass
        return data

    def financial_statements(self, ticker: str, frequency: str = "annual") -> dict[str, pd.DataFrame]:
        """Fetch income, balance-sheet and cash-flow statements, newest period first."""
        if frequency not in {"annual", "quarterly"}:
            raise ValueError("La fréquence doit être annual ou quarterly.")
        stock = yf.Ticker(ticker)
        prefix = "quarterly_" if frequency == "quarterly" else ""
        result: dict[str, pd.DataFrame] = {}
        for name, attribute in (
            ("income", f"{prefix}income_stmt"),
            ("balance", f"{prefix}balance_sheet"),
            ("cashflow", f"{prefix}cashflow"),
        ):
            try:
                table = getattr(stock, attribute)
                result[name] = self._normalize_statement(table)
            except Exception:
                result[name] = pd.DataFrame()

        if self._key_for("Financial Modeling Prep"):
            self._fill_fmp_statements(ticker, frequency, result)
        return result

    def _fill_fmp_statements(self, ticker: str, frequency: str,
                             statements: dict[str, pd.DataFrame]) -> None:
        """Extend Yahoo statements with older FMP periods when a key is supplied."""
        key = self._key_for("Financial Modeling Prep")
        if not key:
            return
        period = "quarter" if frequency == "quarterly" else "annual"
        for name, endpoint in (
            ("income", "income-statement"),
            ("balance", "balance-sheet-statement"),
            ("cashflow", "cash-flow-statement"),
        ):
            try:
                payload = self._get(
                    f"https://financialmodelingprep.com/stable/{endpoint}",
                    {"symbol": ticker.upper(), "period": period, "limit": 40},
                    headers={"apikey": key},
                )
                if isinstance(payload, list) and payload:
                    frame = pd.DataFrame(payload).set_index("date").T
                    frame.columns = pd.to_datetime(frame.columns, errors="coerce")
                    frame.index = [self._fmp_statement_label(label) for label in frame.index]
                    fmp_frame = self._normalize_statement(frame)
                    statements[name] = self._merge_statement_periods(statements[name], fmp_frame)
            except Exception:
                continue

    @staticmethod
    def _fmp_statement_label(label: object) -> str:
        """Map common FMP field names to labels used by valuation calculations."""
        names = {
            "revenue": "Total Revenue",
            "operatingrevenue": "Operating Revenue",
            "costofrevenue": "Cost Of Revenue",
            "grossprofit": "Gross Profit",
            "operatingincome": "Operating Income",
            "ebit": "EBIT",
            "ebitda": "EBITDA",
            "incomebeforetax": "Pretax Income",
            "incometaxexpense": "Tax Provision",
            "netincome": "Net Income",
            "netincomepercommonshare": "Net Income Per Share",
            "totalassets": "Total Assets",
            "currentassets": "Current Assets",
            "totalcurrentassets": "Current Assets",
            "currentliabilities": "Current Liabilities",
            "totalcurrentliabilities": "Current Liabilities",
            "totalliabilities": "Total Liabilities",
            "totalliabilitiesandstockholdersequity": "Total Liabilities And Stockholders Equity",
            "totalstockholdersequity": "Stockholders Equity",
            "stockholdersequity": "Stockholders Equity",
            "retainedearnings": "Retained Earnings",
            "totaldebt": "Total Debt",
            "longtermdebt": "Long Term Debt",
            "shorttermdebt": "Short Term Debt",
            "cashandcashequivalents": "Cash And Cash Equivalents",
            "cashandcashequivalentsandshortterminvestments": "Cash Cash Equivalents And Short Term Investments",
            "cashandcashequivalentsincludingshortterminvestments": "Cash Cash Equivalents And Short Term Investments",
            "cashandshortterminvestments": "Cash Cash Equivalents And Short Term Investments",
            "operatingcashflow": "Operating Cash Flow",
            "capitalexpenditure": "Capital Expenditure",
            "freecashflow": "Free Cash Flow",
            "depreciationandamortization": "Depreciation And Amortization",
            "interestexpense": "Interest Expense",
            "weightedaveragesharesoutstandingbasic": "Basic Average Shares",
            "weightedaveragesharesoutstandingdiluted": "Diluted Average Shares",
            "ordinarysharesnumber": "Ordinary Shares Number",
            "commonstocksharesoutstanding": "Common Stock Shares Outstanding",
            "sharesissued": "Share Issued",
        }
        key = "".join(character for character in str(label).casefold() if character.isalnum())
        return names.get(key, str(label))

    @staticmethod
    def _merge_statement_periods(existing: pd.DataFrame, newer: pd.DataFrame) -> pd.DataFrame:
        """Keep Yahoo values on duplicate dates and append additional FMP periods."""
        if existing.empty:
            return newer
        if newer.empty:
            return existing
        combined = pd.concat([existing, newer], axis=1)
        combined = combined.loc[:, ~combined.columns.duplicated(keep="first")]
        combined = combined.reindex(sorted(combined.columns, reverse=True), axis=1)
        combined = combined.loc[combined.notna().any(axis=1)]
        return combined

    @staticmethod
    def _normalize_statement(table: Any) -> pd.DataFrame:
        """Normalize provider statement orientation and retain numeric rows."""
        if not isinstance(table, pd.DataFrame) or table.empty:
            return pd.DataFrame()
        frame = table.copy()
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(-1)
        parsed_columns = pd.to_datetime(frame.columns, errors="coerce")
        if parsed_columns.notna().any():
            frame.columns = parsed_columns
            frame = frame.loc[:, parsed_columns.notna()]
            frame = frame.reindex(sorted(frame.columns, reverse=True), axis=1)
        else:
            parsed_index = pd.to_datetime(frame.index, errors="coerce")
            if parsed_index.notna().any():
                frame.index = parsed_index
                frame = frame.loc[parsed_index.notna()].T
                frame.columns = pd.to_datetime(frame.columns, errors="coerce")
                frame = frame.reindex(sorted(frame.columns, reverse=True), axis=1)
        if not frame.empty:
            frame = frame.apply(pd.to_numeric, errors="coerce")
            frame = frame.loc[frame.notna().any(axis=1)]
        return frame

    @staticmethod
    def risk_free_rate(currency: str = "USD", timeout: int = 15) -> MarketRate | None:
        """Return a 10-year sovereign yield matched to the requested currency."""
        currency = currency.strip().upper()
        try:
            if currency == "USD":
                url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10"
                response = requests.get(url, timeout=timeout)
                response.raise_for_status()
                frame = pd.read_csv(StringIO(response.text), na_values=["."]).dropna()
                if frame.empty:
                    return None
                return MarketRate(
                    annual_rate=float(frame.iloc[-1, 1]) / 100.0,
                    currency=currency,
                    source="FRED DGS10 — bons du Trésor américain à 10 ans",
                    observed_on=pd.Timestamp(frame.iloc[-1, 0]),
                )
            if currency == "EUR":
                url = (
                    "https://data-api.ecb.europa.eu/service/data/YC/"
                    "B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y"
                )
                response = requests.get(url, params={"lastNObservations": 5, "format": "csvdata"}, timeout=timeout)
                response.raise_for_status()
                frame = pd.read_csv(StringIO(response.text)).dropna(subset=["OBS_VALUE"])
                if frame.empty:
                    return None
                latest = frame.iloc[-1]
                return MarketRate(
                    annual_rate=float(latest["OBS_VALUE"]) / 100.0,
                    currency=currency,
                    source="BCE — taux zéro-coupon souverain AAA à 10 ans (zone euro)",
                    observed_on=pd.Timestamp(latest["TIME_PERIOD"]),
                )
        except Exception:
            return None
        return None

    @staticmethod
    def fx_rate(source_currency: str, target_currency: str, timeout: int = 15) -> FXRate | None:
        """Convert using daily ECB reference rates, routed through the euro."""
        source = source_currency.strip().upper()
        target = target_currency.strip().upper()
        if not source or not target:
            return None
        if source == target:
            return FXRate(1.0, source, target, "Aucune conversion nécessaire", pd.Timestamp.now().normalize())

        def units_per_euro(currency: str) -> tuple[float, pd.Timestamp] | None:
            if currency == "EUR":
                return 1.0, pd.Timestamp.now().normalize()
            url = f"https://data-api.ecb.europa.eu/service/data/EXR/D.{currency}.EUR.SP00.A"
            response = requests.get(url, params={"lastNObservations": 5, "format": "csvdata"}, timeout=timeout)
            response.raise_for_status()
            frame = pd.read_csv(StringIO(response.text)).dropna(subset=["OBS_VALUE"])
            if frame.empty:
                return None
            latest = frame.iloc[-1]
            return float(latest["OBS_VALUE"]), pd.Timestamp(latest["TIME_PERIOD"])

        try:
            source_rate = units_per_euro(source)
            target_rate = units_per_euro(target)
            if source_rate is None or target_rate is None or source_rate[0] <= 0:
                return None
            observed_on = min(source_rate[1], target_rate[1])
            age_days = (pd.Timestamp.now().normalize() - observed_on).days
            if age_days > 10:
                return None
            return FXRate(
                rate=target_rate[0] / source_rate[0],
                source_currency=source,
                target_currency=target,
                source="Références de change quotidiennes de la BCE, conversion via l'euro",
                observed_on=observed_on,
            )
        except Exception:
            return None

    @staticmethod
    def _period_start(period: str) -> pd.Timestamp | None:
        period = str(period).strip().lower()
        if period == "max":
            return None
        if period not in {"1y", "2y", "5y", "10y"}:
            raise ValueError("La période doit être 1y, 2y, 5y, 10y ou max.")
        years = int(period[:-1])
        today = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)
        return today - pd.DateOffset(years=years)

    def _provider_start(self, period: str) -> str:
        start = self._period_start(period)
        return (start if start is not None else pd.Timestamp("1970-01-01")).date().isoformat()

    def _key_for(self, provider: str) -> str | None:
        return self.api_keys.get(provider)

    @staticmethod
    def _clean(frame: pd.DataFrame) -> pd.DataFrame:
        if frame is None or frame.empty:
            return pd.DataFrame()
        result = frame.copy()
        original_adjustment = str(result.attrs.get("price_adjustment", ""))
        result.columns = ["".join(str(c).casefold().split()).replace("-", "_") for c in result.columns]
        aliases = {
            "adjclose": "adjusted_close", "adj_close": "adjusted_close",
            "adjustedclose": "adjusted_close", "adjopen": "adjusted_open",
            "adj_open": "adjusted_open", "adjustedopen": "adjusted_open",
            "adjhigh": "adjusted_high", "adj_high": "adjusted_high",
            "adjustedhigh": "adjusted_high", "adjlow": "adjusted_low",
            "adj_low": "adjusted_low", "adjustedlow": "adjusted_low",
            "adjvolume": "adjusted_volume", "adj_volume": "adjusted_volume",
            "datetime": "date", "time": "date", "timestamp": "date", "vol": "volume",
        }
        result = result.rename(columns={k: v for k, v in aliases.items() if k in result.columns and v not in result.columns})
        adjusted_close_col = next((name for name in ("adjusted_close", "adjustedclose") if name in result.columns), None)
        if adjusted_close_col and "close" in result.columns:
            raw_close = pd.to_numeric(result["close"], errors="coerce").replace(0, np.nan)
            adjusted_close = pd.to_numeric(result[adjusted_close_col], errors="coerce")
            factor = adjusted_close / raw_close
            for price_col, adjusted_col in (("open", "adjusted_open"), ("high", "adjusted_high"), ("low", "adjusted_low")):
                if adjusted_col in result.columns:
                    result[price_col] = pd.to_numeric(result[adjusted_col], errors="coerce")
                elif price_col in result.columns:
                    result[price_col] = pd.to_numeric(result[price_col], errors="coerce") * factor
            result["close"] = adjusted_close
            if "adjusted_volume" in result.columns:
                result["volume"] = result["adjusted_volume"]
            original_adjustment = original_adjustment or "cours ajustés du fournisseur, OHLC aligné sur la clôture ajustée"
        elif not original_adjustment:
            original_adjustment = "brut / aucune clôture ajustée fournie"
        result = result.rename(columns={k: v for k, v in aliases.items() if k in result.columns and v not in result.columns})
        if "date" not in result.columns:
            result.index.name = "date"
            result = result.reset_index().rename(columns={result.index.name or "index": "date"})
        required = {"date", "open", "high", "low", "close"}
        if not required.issubset(result.columns):
            return pd.DataFrame()
        if "volume" not in result:
            result["volume"] = np.nan
        result["date"] = pd.to_datetime(result["date"], errors="coerce", utc=True).dt.tz_convert(None)
        for col in ("open", "high", "low", "close", "volume"):
            result[col] = pd.to_numeric(result[col], errors="coerce")
        result = result.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates("date", keep="last").set_index("date")
        result = result.loc[result["close"] > 0]
        valid_volume = np.isfinite(result["volume"]) & (result["volume"] >= 0)
        result["volume"] = result["volume"].where(valid_volume)
        result = result.dropna(subset=["open", "high", "low", "close"])
        valid_ohlc = (
            (result["open"] > 0)
            & (result["high"] >= result["low"])
            & (result["close"] >= result["low"])
            & (result["close"] <= result["high"])
        )
        result = result.loc[valid_ohlc]
        cleaned = result[["open", "high", "low", "close", "volume"]]
        cleaned.attrs["price_adjustment"] = original_adjustment
        return cleaned

    @staticmethod
    def _latest_yf_value(ticker: str, statement: str, labels: tuple[str, ...]) -> float | None:
        try:
            table = getattr(yf.Ticker(ticker), statement)
            for label in labels:
                if label in table.index and not table.loc[label].dropna().empty:
                    return float(table.loc[label].dropna().iloc[0])
        except Exception:
            return None
        return None

    def _yahoo(self, symbol: str, period: str) -> pd.DataFrame:
        frame = yf.download(symbol, period=period, auto_adjust=True, progress=False, threads=False)
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
        frame = frame.rename_axis("date").reset_index()
        frame.columns = [str(c).lower() for c in frame.columns]
        frame.attrs["price_adjustment"] = "OHLC ajusté par Yahoo Finance (auto_adjust=true)"
        return frame

    def _get(self, url: str, params: dict[str, Any], headers: dict[str, str] | None = None) -> Any:
        response = requests.get(url, params=params, headers=headers, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict) and (payload.get("Error Message") or payload.get("Note") or payload.get("Information")):
            raise ValueError(str(payload.get("Error Message") or payload.get("Note") or payload.get("Information")))
        return payload

    def _alpha_vantage(self, s: str, period: str = "5y") -> pd.DataFrame:
        p = self._get("https://www.alphavantage.co/query", {"function": "TIME_SERIES_DAILY_ADJUSTED", "symbol": s, "outputsize": "full", "apikey": self._key_for("Alpha Vantage")})
        series = p.get("Time Series (Daily)", {})
        return pd.DataFrame.from_dict(series, orient="index").rename(columns={"1. open":"open","2. high":"high","3. low":"low","4. close":"close","5. adjusted close":"adj_close","6. volume":"volume"}).rename_axis("date").reset_index()

    def _fmp(self, s: str, period: str = "5y") -> pd.DataFrame:
        p = self._get(
            "https://financialmodelingprep.com/stable/historical-price-eod/full",
            {"symbol": s, "from": self._provider_start(period)},
            headers={"apikey": str(self._key_for("Financial Modeling Prep") or "")},
        )
        return pd.DataFrame(p).rename(columns={"date":"date","open":"open","high":"high","low":"low","close":"close","volume":"volume"})

    def _twelve(self, s: str, period: str = "5y") -> pd.DataFrame:
        p = self._get(
            "https://api.twelvedata.com/time_series",
            {"symbol": s, "interval": "1day", "start_date": self._provider_start(period), "outputsize": 5000},
            headers={"Authorization": f"apikey {self._key_for('Twelve Data') or ''}"},
        )
        return pd.DataFrame(p.get("values", []))

    def _finnhub(self, s: str, period: str = "5y") -> pd.DataFrame:
        end_date = pd.Timestamp.now(tz="UTC")
        end = int(end_date.timestamp()); start = int(pd.Timestamp(self._provider_start(period), tz="UTC").timestamp())
        p = self._get("https://finnhub.io/api/v1/stock/candle", {"symbol":s,"resolution":"D","from":start,"to":end,"token":self._key_for("Finnhub")})
        if p.get("s") != "ok": raise ValueError(str(p))
        return pd.DataFrame({"date":pd.to_datetime(p["t"],unit="s"),"open":p["o"],"high":p["h"],"low":p["l"],"close":p["c"],"volume":p["v"]})

    def _polygon(self, s: str, period: str = "5y") -> pd.DataFrame:
        end = pd.Timestamp.now().date(); start = pd.Timestamp(self._provider_start(period)).date()
        p = self._get(f"https://api.polygon.io/v2/aggs/ticker/{s}/range/1/day/{start}/{end}", {"adjusted":"true","sort":"asc","limit":50000,"apiKey":self._key_for("Polygon.io")})
        frame = pd.DataFrame(p.get("results", [])).rename(columns={"t":"date","o":"open","h":"high","l":"low","c":"close","v":"volume"}).assign(date=lambda x: pd.to_datetime(x["date"],unit="ms"))
        frame.attrs["price_adjustment"] = "ajusté des divisions d'actions (Polygon adjusted=true)"
        return frame

    def _marketstack(self, s: str, period: str = "5y") -> pd.DataFrame:
        p = self._get("https://api.marketstack.com/v1/eod", {"access_key":self._key_for("Marketstack"),"symbols":s,"date_from":self._provider_start(period),"limit":1000})
        return pd.DataFrame(p.get("data", []))

    def _tiingo(self, s: str, period: str = "5y") -> pd.DataFrame:
        response = requests.get(f"https://api.tiingo.com/tiingo/daily/{s}/prices", params={"startDate":self._provider_start(period)}, headers={"Authorization":f"Token {self._key_for('Tiingo')}"}, timeout=self.timeout)
        response.raise_for_status()
        frame = pd.DataFrame(response.json()).rename(columns={"date":"date","adjOpen":"open","adjHigh":"high","adjLow":"low","adjClose":"close","adjVolume":"volume"})
        frame.attrs["price_adjustment"] = "cours OHLC ajustés (Tiingo adjOpen/adjHigh/adjLow/adjClose)"
        return frame

    def _eodhd(self, s: str, period: str = "5y") -> pd.DataFrame:
        symbol = s if "." in s else f"{s}.{self.eodhd_default_exchange}"
        params: dict[str, Any] = {"api_token":self._key_for("EODHD"),"fmt":"json"}
        params["from"] = self._provider_start(period)
        frame = pd.DataFrame(self._get(f"https://eodhd.com/api/eod/{symbol}", params))
        frame.attrs["price_adjustment"] = "champs d'ajustement EODHD utilisés s'ils sont fournis"
        return frame

    def _stooq(self, s: str) -> pd.DataFrame:
        symbol = s.lower() if "." in s else f"{s.lower()}.us"
        response = requests.get("https://stooq.com/q/d/l/", params={"s":symbol,"i":"d"}, timeout=self.timeout)
        response.raise_for_status(); return pd.read_csv(StringIO(response.text))
