"""
Qbot Multi-Factor Model (MFM) & Alpha Factor Mining Module.
Inspired by UFund-Me/Qbot (multi-fact / mfm_learner).
Computes cross-sectional Alpha factors, Z-score normalization, composite factor scoring,
and tactical multi-factor portfolio rotation.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional

from .data_manager import DataManager, DataUnavailableError
from .backtester import Backtester
from .analytics import PortfolioAnalytics

logger = logging.getLogger(__name__)


class QbotMultiFactorModel:
    """
    Multi-Factor Model engine calculating Momentum, Quality, Volatility, Value/Reversion,
    and Volume factors across an asset universe to generate composite alpha rankings.
    """
    DEFAULT_WEIGHTS = {
        "momentum_roc": 0.35,     # Long/Medium-term price momentum
        "trend_spread": 0.20,     # Moving average spread (Trend strength)
        "low_volatility": 0.15,   # Inverse volatility (Low Beta / Low Risk anomaly)
        "money_flow": 0.15,       # MFI volume-weighted money flow
        "mean_reversion": 0.15    # RSI / short-term oversold boost
    }

    def __init__(
        self,
        factor_weights: Optional[Dict[str, float]] = None,
        data_manager: Optional[DataManager] = None,
        reports_dir: Optional[str] = None
    ):
        weights = factor_weights or self.DEFAULT_WEIGHTS
        total = sum(weights.values())
        self.weights = {k: v / total for k, v in weights.items()} if total > 0 else self.DEFAULT_WEIGHTS
        self.data_manager = data_manager or DataManager()
        self.reports_dir = reports_dir

    def compute_factors_for_universe(
        self,
        universe_data: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        """
        Compute historical factor series for every asset in the universe.
        Returns {ticker: DataFrame with factor columns}.
        """
        factors_by_ticker = {}

        for ticker, df in universe_data.items():
            if df.empty or len(df) < 50:
                continue

            close = df["close"]
            high = df.get("high", close)
            low = df.get("low", close)
            volume = df.get("volume", pd.Series(1, index=df.index))

            fac_df = pd.DataFrame(index=df.index)

            # 1. Momentum Factor: 3-month (63 trading days) ROC
            fac_df["momentum_roc"] = close.pct_change(63) * 100.0

            # 2. Trend Strength Factor: Spread between EMA 20 and SMA 100 in %
            ema_20 = close.ewm(span=20, adjust=False).mean()
            sma_100 = close.rolling(window=min(100, len(close)), min_periods=20).mean()
            fac_df["trend_spread"] = ((ema_20 - sma_100) / sma_100) * 100.0

            # 3. Low Volatility Factor: Inverted 21-day rolling volatility (Higher = Lower Volatility = Safer)
            daily_ret = close.pct_change().fillna(0)
            roll_vol = daily_ret.rolling(21).std() * np.sqrt(self.data_manager.annualization_periods([ticker])) * 100.0
            # Clip minimum volatility to 5% to avoid infinity
            roll_vol_clipped = roll_vol.clip(lower=5.0)
            fac_df["low_volatility"] = 100.0 / roll_vol_clipped

            # 4. Money Flow Factor (MFI approximation via price & volume)
            typ_price = (high + low + close) / 3.0
            raw_money_flow = typ_price * volume
            pos_flow = raw_money_flow.where(typ_price > typ_price.shift(1), 0.0).rolling(14).sum()
            neg_flow = raw_money_flow.where(typ_price < typ_price.shift(1), 0.0).rolling(14).sum()
            money_ratio = pos_flow / neg_flow.replace(0, np.nan)
            fac_df["money_flow"] = 100.0 - (100.0 / (1.0 + money_ratio)).fillna(50.0)

            # 5. Mean Reversion Factor: Inverted RSI (Oversold has high score)
            delta = close.diff()
            gain = delta.clip(lower=0).rolling(14).mean()
            loss = (-delta.clip(upper=0)).rolling(14).mean()
            rs = gain / loss.replace(0, np.nan)
            rsi = 100.0 - (100.0 / (1.0 + rs)).fillna(50.0)
            fac_df["mean_reversion"] = 100.0 - rsi  # Lower RSI gives higher score

            factors_by_ticker[ticker] = fac_df.fillna(0.0)

        return factors_by_ticker

    def compute_cross_sectional_scores(
        self,
        factors_by_ticker: Dict[str, pd.DataFrame],
        date: pd.Timestamp
    ) -> Dict[str, float]:
        """
        Cross-sectional Z-Score normalization across all tickers on a specific date.
        Combines normalized factors using specified weights into a single composite Alpha Score (0 to 100).
        """
        factor_names = list(self.weights.keys())
        raw_values = {f: {} for f in factor_names}

        for ticker, df in factors_by_ticker.items():
            if date in df.index:
                row = df.loc[date]
                for f in factor_names:
                    val = row.get(f, 0.0)
                    if not pd.isna(val):
                        raw_values[f][ticker] = float(val)

        # Compute Z-Scores per factor across the universe
        z_scores = {ticker: 0.0 for ticker in factors_by_ticker}

        for f, ticker_vals in raw_values.items():
            if len(ticker_vals) < 2:
                continue
            series = pd.Series(ticker_vals)
            mean = series.mean()
            std = series.std()
            if std > 1e-6:
                # Clip Z-score to [-3, +3] to prevent extreme outliers
                norm_series = ((series - mean) / std).clip(-3.0, 3.0)
            else:
                norm_series = pd.Series(0.0, index=series.index)

            w = self.weights.get(f, 0.2)
            for ticker, z in norm_series.items():
                z_scores[ticker] += z * w

        # Rescale final score from approx [-3, 3] to a clean [0, 100] scale
        composite_scores = {}
        for ticker, z_total in z_scores.items():
            score_0_100 = round(float(np.clip((z_total + 3.0) / 6.0 * 100.0, 0.0, 100.0)), 1)
            composite_scores[ticker] = score_0_100

        return composite_scores

    def run_qbot_multifactor_backtest(
        self,
        universe: List[str],
        start_date: str,
        end_date: str,
        initial_capital: float = 100_000.0,
        top_k: int = 5,
        rebalance_freq: str = "monthly",  # 'weekly' or 'monthly'
        allocation_mode: str = "equal",   # 'equal' or 'risk_parity'
        benchmark_ticker: str = "SPY"
    ) -> Dict[str, Any]:
        """
        Backtest a full Qbot Multi-Factor Rotation Strategy.
        On every rebalance interval, ranks the entire universe by composite alpha score,
        holds the top K assets, and weights them via Equal Weight or Risk Parity.
        """
        data_mgr = self.data_manager
        all_tickers = sorted(set(t.upper().strip() for t in universe if t.strip()))
        universe_data = data_mgr.fetch_universe_data(all_tickers, start_date, end_date)
        missing = sorted(set(all_tickers) - set(universe_data))
        if missing:
            raise DataUnavailableError(f"Ticker(s) introuvable(s) ou données indisponibles: {', '.join(missing)}.")
        bench_data = data_mgr.fetch_ticker_data(benchmark_ticker, start_date, end_date)
        if bench_data.empty:
            raise DataUnavailableError(f"Benchmark introuvable ou données indisponibles: {benchmark_ticker}.")

        prices_df = data_mgr.align_universe_close_prices(universe_data, start_date, end_date)
        if prices_df.empty:
            raise ValueError("Aucune donnée disponible pour l'univers sélectionné.")

        # Precompute factors across the universe
        factors_by_ticker = self.compute_factors_for_universe(universe_data)

        dates = prices_df.index
        cash = initial_capital
        active_positions: Dict[str, Dict[str, Any]] = {}
        trades_log = []
        history = []
        trade_id = 1
        last_rebalance_date = None

        commission_pct = 0.0005
        slippage_pct = 0.0002

        for date_idx, date in enumerate(dates):
            current_prices = prices_df.loc[date]
            signal_date = dates[date_idx - 1] if date_idx > 0 else None
            available_today = {
                ticker for ticker, frame in universe_data.items()
                if date in frame.index and pd.notna(frame.loc[date].get("close"))
            }
            current_positions_val = sum(pos["shares"] * current_prices.get(t, pos["entry_price"]) for t, pos in active_positions.items())
            total_equity = cash + current_positions_val

            # Check if rebalance is triggered
            rebalance_now = False
            if signal_date is not None and last_rebalance_date is None:
                rebalance_now = True
            elif signal_date is not None and rebalance_freq == "weekly" and date.isocalendar().week != last_rebalance_date.isocalendar().week:
                rebalance_now = True
            elif signal_date is not None and rebalance_freq == "monthly" and date.month != last_rebalance_date.month:
                rebalance_now = True

            if rebalance_now:
                # Signals use the prior close and execute on the next available bar.
                scores = self.compute_cross_sectional_scores(factors_by_ticker, signal_date)
                sorted_candidates = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
                target_tickers = [sym for sym, score in sorted_candidates if sym in available_today and current_prices[sym] > 0][:top_k]

                # 2. Liquidate positions not in target_tickers
                for ticker in list(active_positions.keys()):
                    if ticker not in target_tickers and ticker in available_today:
                        pos = active_positions.pop(ticker)
                        price = current_prices[ticker] * (1.0 - slippage_pct)
                        proceeds = pos["shares"] * price
                        fee = proceeds * commission_pct
                        net_cash = proceeds - fee
                        cash += net_cash

                        cost = pos["shares"] * pos["entry_price"] + pos.get("entry_fee", 0.0)
                        pnl = net_cash - cost
                        pnl_pct = (pnl / cost) if cost > 0 else 0.0

                        trades_log.append({
                            "id": trade_id,
                            "date": date.strftime("%Y-%m-%d"),
                            "ticker": ticker,
                            "type": "VENTE",
                            "price": round(float(price), 2),
                            "shares": round(float(pos["shares"]), 4),
                            "value": round(float(net_cash), 2),
                            "fee": round(float(fee), 2),
                            "pnl": round(float(pnl), 2),
                            "pnl_pct": round(float(pnl_pct * 100), 2),
                            "reason": f"Rotation Qbot Alpha (Sortie du Top {top_k})"
                        })
                        trade_id += 1

                # 3. Calculate target allocation per asset (Equal or Risk Parity)
                total_equity = cash + sum(pos["shares"] * current_prices[t] for t, pos in active_positions.items())
                
                if target_tickers:
                    if allocation_mode == "risk_parity":
                        # Weight inversely proportional to 21-day volatility
                        vols = {}
                        for t in target_tickers:
                            if t in universe_data and "close" in universe_data[t].columns:
                                ret_s = universe_data[t]["close"].loc[:signal_date].pct_change().tail(21)
                                vol = float(ret_s.std() * np.sqrt(data_mgr.annualization_periods([t]))) if len(ret_s) >= 5 else 0.20
                                vols[t] = max(0.05, vol)
                            else:
                                vols[t] = 0.20
                        inv_vols = {t: 1.0 / v for t, v in vols.items()}
                        sum_inv = sum(inv_vols.values())
                        target_weights = {t: inv_vols[t] / sum_inv for t in target_tickers}
                    else:
                        target_weights = {t: 1.0 / len(target_tickers) for t in target_tickers}

                    # Buy or adjust target positions
                    for ticker in target_tickers:
                        target_alloc_dollars = total_equity * target_weights[ticker]
                        current_alloc_dollars = active_positions[ticker]["shares"] * current_prices[ticker] if ticker in active_positions else 0.0
                        diff_dollars = target_alloc_dollars - current_alloc_dollars

                        price = current_prices[ticker]
                        if diff_dollars > 50.0 and cash >= 50.0:  # Buy more or enter
                            effective_price = price * (1.0 + slippage_pct)
                            dollars_to_spend = min(diff_dollars, cash * 0.98)
                            shares_to_buy = dollars_to_spend / effective_price
                            cost = shares_to_buy * effective_price
                            fee = cost * commission_pct

                            if cash >= (cost + fee):
                                cash -= (cost + fee)
                                if ticker in active_positions:
                                    prev = active_positions[ticker]
                                    new_shares = prev["shares"] + shares_to_buy
                                    new_entry = ((prev["shares"] * prev["entry_price"]) + cost) / new_shares
                                    active_positions[ticker] = {
                                        "shares": new_shares,
                                        "entry_price": new_entry,
                                        "entry_fee": prev.get("entry_fee", 0.0) + fee,
                                        "date": date,
                                    }
                                else:
                                    active_positions[ticker] = {"shares": shares_to_buy, "entry_price": effective_price, "entry_fee": fee, "date": date}

                                trades_log.append({
                                    "id": trade_id,
                                    "date": date.strftime("%Y-%m-%d"),
                                    "ticker": ticker,
                                    "type": "ACHAT",
                                    "price": round(float(effective_price), 2),
                                    "shares": round(float(shares_to_buy), 4),
                                    "value": round(float(cost), 2),
                                    "fee": round(float(fee), 2),
                                    "pnl": 0.0,
                                    "pnl_pct": 0.0,
                                    "reason": f"Qbot Alpha Top {top_k} (Score: {scores.get(ticker, 0)})"
                                })
                                trade_id += 1

                last_rebalance_date = date

            # End of day valuation
            pos_val = sum(pos["shares"] * current_prices.get(t, pos["entry_price"]) for t, pos in active_positions.items())
            eod_equity = cash + pos_val

            weights_snapshot = {t: round((pos["shares"] * current_prices.get(t, pos["entry_price"])) / eod_equity, 4) for t, pos in active_positions.items()}
            weights_snapshot["CASH"] = round(cash / eod_equity, 4) if eod_equity > 0 else 1.0

            history.append({
                "date": date,
                "equity": eod_equity,
                "cash": cash,
                "positions_value": pos_val,
                "weights": weights_snapshot
            })

        history_df = pd.DataFrame(history).set_index("date")
        equity_series = history_df["equity"]
        daily_returns = equity_series.pct_change().fillna(0.0)

        # Benchmark
        backtester_obj = Backtester(initial_capital=initial_capital, benchmark_ticker=benchmark_ticker, data_manager=data_mgr)
        benchmark_series, benchmark_returns = backtester_obj._process_benchmark(bench_data, dates, initial_capital)

        metrics = PortfolioAnalytics.calculate_metrics(
            equity_series=equity_series,
            daily_returns=daily_returns,
            benchmark_returns=benchmark_returns,
            trades=trades_log,
            initial_capital=initial_capital,
            annualization_periods=data_mgr.annualization_periods(all_tickers)
        )

        report_id = PortfolioAnalytics.generate_quantstats_report(
            daily_returns=daily_returns,
            benchmark_returns=benchmark_returns,
            title=f"Rapport Qbot Multi-Factor Model (Top {top_k})",
            reports_dir=self.reports_dir
        )

        sample_step = max(1, len(history_df) // 100)
        allocations_timeline = [
            {"date": dt.strftime("%Y-%m-%d"), "weights": row["weights"]}
            for dt, row in history_df.iloc[::sample_step].iterrows()
        ]

        return {
            "success": True,
            "strategy_name": f"Qbot Multi-Factor Alpha (Top {top_k} {allocation_mode.upper()})",
            "report_id": report_id,
            "metrics": metrics,
            "dates": [d.strftime("%Y-%m-%d") for d in dates],
            "equity": [round(float(v), 2) for v in equity_series],
            "benchmark_equity": [round(float(v), 2) for v in benchmark_series],
            "trades": trades_log,
            "allocations_timeline": allocations_timeline
        }
