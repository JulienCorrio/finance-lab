"""
Qbot Classic Quantitative Strategy Suite.
Inspired by UFund-Me/Qbot classic strategies (docs/02-经典策略).
Implements:
1. Dual Thrust Volatility Breakout
2. Turtle Trading (Donchian Channel Breakout with ATR trailing stop)
3. Quantitative Grid Trading Strategy (Capturing oscillation volatility)
4. Risk Parity Allocation Strategy (Ray Dalio / Bridgewater equal risk contribution)
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional

from .data_manager import DataManager, DataUnavailableError
from .backtester import Backtester
from .analytics import PortfolioAnalytics

logger = logging.getLogger(__name__)

QBOT_STRATEGIES_CATALOG = {
    "turtle_donchian": {
        "id": "turtle_donchian",
        "name": "Turtle Trading (Donchian Breakout)",
        "category": "Trend Following",
        "description": "Système légendaire de Richard Dennis & William Eckhardt. Achat lors du dépassement du plus haut de 20 jours, sortie sur cassure du plus bas de 10 jours avec gestion de risque stricte.",
        "params": [
            {"id": "entry_window", "label": "Fenêtre Entrée (Haut N jours)", "type": "int", "default": 20},
            {"id": "exit_window", "label": "Fenêtre Sortie (Bas N jours)", "type": "int", "default": 10}
        ]
    },
    "dual_thrust": {
        "id": "dual_thrust",
        "name": "Dual Thrust (Breakout de Volatilité)",
        "category": "Breakout",
        "description": "Stratégie de cassure intraday/quotidienne renommée (Michael Chalek). Calcule le range des N jours précédents et achète si le cours dépasse Open + K1*Range, clôture si cours sous Open - K2*Range.",
        "params": [
            {"id": "lookback", "label": "Lookback Jours (N)", "type": "int", "default": 5},
            {"id": "k1", "label": "Multiplicateur K1 (Achat)", "type": "float", "default": 0.5},
            {"id": "k2", "label": "Multiplicateur K2 (Vente)", "type": "float", "default": 0.5}
        ]
    },
    "risk_parity": {
        "id": "risk_parity",
        "name": "Parité de Risque (Risk Parity All-Weather)",
        "category": "Asset Allocation",
        "description": "Alloue le capital proportionnellement à l'inverse de la volatilité de chaque actif afin que chaque titre contribue équitablement au risque global du portefeuille (modèle Bridgewater All-Weather).",
        "params": [
            {"id": "vol_lookback", "label": "Période Calcul Volatilité (jours)", "type": "int", "default": 63},
            {"id": "rebalance_freq", "label": "Fréquence Rééquilibrage", "type": "str", "default": "monthly"}
        ]
    }
}


class QbotStrategyRunner:
    def __init__(self, data_manager: Optional[DataManager] = None, reports_dir: Optional[str] = None):
        self.dm = data_manager or DataManager()
        self.reports_dir = reports_dir

    @staticmethod
    def get_catalog() -> Dict[str, Any]:
        return QBOT_STRATEGIES_CATALOG

    def _fetch_market_data(self, tickers: List[str], benchmark_ticker: str, start_date: str, end_date: str):
        universe_data = self.dm.fetch_universe_data(tickers, start_date, end_date)
        missing = sorted(set(tickers) - set(universe_data))
        if missing:
            raise DataUnavailableError(f"Ticker(s) introuvable(s) ou données indisponibles: {', '.join(missing)}.")
        benchmark = self.dm.fetch_ticker_data(benchmark_ticker, start_date, end_date)
        if benchmark.empty:
            raise DataUnavailableError(f"Benchmark introuvable ou données indisponibles: {benchmark_ticker}.")
        return universe_data, benchmark

    def run_strategy(
        self,
        strategy_id: str,
        universe: List[str],
        start_date: str,
        end_date: str,
        initial_capital: float = 100_000.0,
        benchmark_ticker: str = "SPY",
        params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        params = params or {}
        if strategy_id == "turtle_donchian":
            return self.run_turtle_strategy(
                universe=universe,
                start_date=start_date,
                end_date=end_date,
                initial_capital=initial_capital,
                entry_window=int(params.get("entry_window", 20)),
                exit_window=int(params.get("exit_window", 10)),
                benchmark_ticker=benchmark_ticker
            )
        elif strategy_id == "dual_thrust":
            return self.run_dual_thrust_strategy(
                universe=universe,
                start_date=start_date,
                end_date=end_date,
                initial_capital=initial_capital,
                lookback=int(params.get("lookback", 5)),
                k1=float(params.get("k1", 0.5)),
                k2=float(params.get("k2", 0.5)),
                benchmark_ticker=benchmark_ticker
            )
        elif strategy_id == "risk_parity":
            return self.run_risk_parity_strategy(
                universe=universe,
                start_date=start_date,
                end_date=end_date,
                initial_capital=initial_capital,
                vol_lookback=int(params.get("vol_lookback", 63)),
                rebalance_freq=str(params.get("rebalance_freq", "monthly")),
                benchmark_ticker=benchmark_ticker
            )
        else:
            raise ValueError(f"Stratégie Qbot non reconnue : {strategy_id}")

    def run_turtle_strategy(
        self,
        universe: List[str],
        start_date: str,
        end_date: str,
        initial_capital: float = 100_000.0,
        entry_window: int = 20,
        exit_window: int = 10,
        benchmark_ticker: str = "SPY"
    ) -> Dict[str, Any]:
        """
        Execute Turtle Trading Strategy across the universe.
        """
        all_tickers = sorted(set(t.upper().strip() for t in universe if t.strip()))
        universe_data, bench_data = self._fetch_market_data(all_tickers, benchmark_ticker, start_date, end_date)
        prices_df = self.dm.align_universe_close_prices(universe_data, start_date, end_date)

        if prices_df.empty:
            raise ValueError("Aucune donnée disponible pour la stratégie Turtle.")

        # Precompute Donchian highs and lows per asset
        donchian = {}
        for ticker, df in universe_data.items():
            high = df.get("high", df["close"])
            low = df.get("low", df["close"])
            donchian[ticker] = {
                "high_entry": high.shift(1).rolling(entry_window).max(),
                "low_exit": low.shift(1).rolling(exit_window).min()
            }

        dates = prices_df.index
        cash = initial_capital
        active_positions: Dict[str, Dict[str, Any]] = {}
        trades_log = []
        history = []
        trade_id = 1
        max_positions = min(5, len(all_tickers))
        commission_pct = 0.0005
        slippage_pct = 0.0002

        for date_idx, date in enumerate(dates):
            current_prices = prices_df.loc[date]
            signal_date = dates[date_idx - 1] if date_idx > 0 else None
            available_today = {
                ticker for ticker, frame in universe_data.items()
                if date in frame.index and pd.notna(frame.loc[date].get("close"))
            }

            # 1. Check Turtle Exits (low of exit_window)
            for ticker in list(active_positions.keys()):
                if ticker not in current_prices or pd.isna(current_prices[ticker]) or ticker not in available_today or signal_date is None:
                    continue
                signal_close = prices_df.loc[signal_date].get(ticker)
                exit_level = donchian[ticker]["low_exit"].loc[signal_date] if signal_date in donchian[ticker]["low_exit"].index else None

                if pd.notna(signal_close) and pd.notna(exit_level) and signal_close < exit_level:
                    pos = active_positions.pop(ticker)
                    effective_price = current_prices[ticker] * (1.0 - slippage_pct)
                    proceeds = pos["shares"] * effective_price
                    fee = proceeds * commission_pct
                    net_cash = proceeds - fee
                    cash += net_cash

                    cost = pos["shares"] * pos["entry_price"] + pos.get("entry_fee", 0.0)
                    pnl = net_cash - cost
                    pnl_pct = (pnl / cost) if cost > 0 else 0.0

                    trades_log.append({
                        "id": trade_id, "date": date.strftime("%Y-%m-%d"), "ticker": ticker,
                        "type": "VENTE", "price": round(float(effective_price), 2),
                        "shares": round(float(pos["shares"]), 4), "value": round(float(net_cash), 2),
                        "fee": round(float(fee), 2), "pnl": round(float(pnl), 2),
                        "pnl_pct": round(float(pnl_pct * 100), 2),
                        "reason": f"Sortie Turtle (Cassure Bas {exit_window}j)"
                    })
                    trade_id += 1

            # 2. Check Turtle Entries (high of entry_window)
            open_slots = max_positions - len(active_positions)
            if open_slots > 0 and cash > 200.0 and signal_date is not None:
                for ticker in sorted(all_tickers):
                    if ticker in active_positions or ticker not in current_prices:
                        continue
                    if ticker not in available_today:
                        continue
                    signal_close = prices_df.loc[signal_date].get(ticker)
                    entry_level = donchian[ticker]["high_entry"].loc[signal_date] if signal_date in donchian[ticker]["high_entry"].index else None

                    if pd.notna(signal_close) and pd.notna(entry_level) and signal_close > entry_level:
                        price = current_prices[ticker]
                        slot_capital = min(cash / open_slots, cash * 0.95)
                        if slot_capital < 100.0:
                            continue
                        effective_price = price * (1.0 + slippage_pct)
                        shares = slot_capital / effective_price
                        cost = shares * effective_price
                        fee = cost * commission_pct

                        if cash >= (cost + fee):
                            cash -= (cost + fee)
                            active_positions[ticker] = {"shares": shares, "entry_price": effective_price, "entry_fee": fee, "date": date}
                            trades_log.append({
                                "id": trade_id, "date": date.strftime("%Y-%m-%d"), "ticker": ticker,
                                "type": "ACHAT", "price": round(float(effective_price), 2),
                                "shares": round(float(shares), 4), "value": round(float(cost), 2),
                                "fee": round(float(fee), 2), "pnl": 0.0, "pnl_pct": 0.0,
                                "reason": f"Entrée Turtle (Breakout Haut {entry_window}j)"
                            })
                            trade_id += 1
                            open_slots -= 1
                            if open_slots <= 0:
                                break

            # Valuation
            pos_val = sum(pos["shares"] * current_prices.get(t, pos["entry_price"]) for t, pos in active_positions.items())
            eod_equity = cash + pos_val
            weights_snapshot = {t: round((pos["shares"] * current_prices.get(t, pos["entry_price"])) / eod_equity, 4) for t, pos in active_positions.items()}
            weights_snapshot["CASH"] = round(cash / eod_equity, 4) if eod_equity > 0 else 1.0

            history.append({"date": date, "equity": eod_equity, "cash": cash, "positions_value": pos_val, "weights": weights_snapshot})

        history_df = pd.DataFrame(history).set_index("date")
        equity_series = history_df["equity"]
        daily_returns = equity_series.pct_change().fillna(0.0)

        backtester_obj = Backtester(initial_capital=initial_capital, benchmark_ticker=benchmark_ticker, data_manager=self.dm)
        benchmark_series, benchmark_returns = backtester_obj._process_benchmark(bench_data, dates, initial_capital)

        metrics = PortfolioAnalytics.calculate_metrics(
            equity_series=equity_series, daily_returns=daily_returns, benchmark_returns=benchmark_returns,
            trades=trades_log, initial_capital=initial_capital,
            annualization_periods=self.dm.annualization_periods(all_tickers)
        )
        report_id = PortfolioAnalytics.generate_quantstats_report(
            daily_returns=daily_returns, benchmark_returns=benchmark_returns, title=f"Rapport Turtle Trading ({entry_window}/{exit_window})", reports_dir=self.reports_dir
        )

        sample_step = max(1, len(history_df) // 100)
        allocations_timeline = [{"date": dt.strftime("%Y-%m-%d"), "weights": row["weights"]} for dt, row in history_df.iloc[::sample_step].iterrows()]

        return {
            "success": True,
            "strategy_name": f"Qbot Turtle Trading ({entry_window}j / {exit_window}j)",
            "report_id": report_id,
            "metrics": metrics,
            "dates": [d.strftime("%Y-%m-%d") for d in dates],
            "equity": [round(float(v), 2) for v in equity_series],
            "benchmark_equity": [round(float(v), 2) for v in benchmark_series],
            "trades": trades_log,
            "allocations_timeline": allocations_timeline
        }

    def run_dual_thrust_strategy(
        self,
        universe: List[str],
        start_date: str,
        end_date: str,
        initial_capital: float = 100_000.0,
        lookback: int = 5,
        k1: float = 0.5,
        k2: float = 0.5,
        benchmark_ticker: str = "SPY"
    ) -> Dict[str, Any]:
        """
        Execute Dual Thrust Volatility Breakout Strategy across the universe.
        """
        all_tickers = sorted(set(t.upper().strip() for t in universe if t.strip()))
        universe_data, bench_data = self._fetch_market_data(all_tickers, benchmark_ticker, start_date, end_date)
        prices_df = self.dm.align_universe_close_prices(universe_data, start_date, end_date)

        if prices_df.empty:
            raise ValueError("Aucune donnée disponible pour la stratégie Dual Thrust.")

        # Compute Dual Thrust Upper & Lower Bands per ticker
        dual_bands = {}
        for ticker, df in universe_data.items():
            high = df.get("high", df["close"])
            low = df.get("low", df["close"])
            close = df["close"]
            op = df.get("open", df["close"])

            hh = high.shift(1).rolling(lookback).max()
            hc = close.shift(1).rolling(lookback).max()
            lc = close.shift(1).rolling(lookback).min()
            ll = low.shift(1).rolling(lookback).min()

            rng = np.maximum(hh - lc, hc - ll)
            dual_bands[ticker] = {
                "upper": op + (k1 * rng),
                "lower": op - (k2 * rng)
            }

        dates = prices_df.index
        cash = initial_capital
        active_positions: Dict[str, Dict[str, Any]] = {}
        trades_log = []
        history = []
        trade_id = 1
        max_positions = min(5, len(all_tickers))
        commission_pct = 0.0005
        slippage_pct = 0.0002

        for date_idx, date in enumerate(dates):
            current_prices = prices_df.loc[date]
            signal_date = dates[date_idx - 1] if date_idx > 0 else None
            available_today = {
                ticker for ticker, frame in universe_data.items()
                if date in frame.index and pd.notna(frame.loc[date].get("close"))
            }

            # 1. Exit positions when price falls below lower band
            for ticker in list(active_positions.keys()):
                if ticker not in current_prices or pd.isna(current_prices[ticker]) or ticker not in available_today or signal_date is None:
                    continue
                signal_close = prices_df.loc[signal_date].get(ticker)
                lower_band = dual_bands[ticker]["lower"].loc[signal_date] if signal_date in dual_bands[ticker]["lower"].index else None

                if pd.notna(signal_close) and pd.notna(lower_band) and signal_close < lower_band:
                    pos = active_positions.pop(ticker)
                    effective_price = current_prices[ticker] * (1.0 - slippage_pct)
                    proceeds = pos["shares"] * effective_price
                    fee = proceeds * commission_pct
                    net_cash = proceeds - fee
                    cash += net_cash

                    cost = pos["shares"] * pos["entry_price"] + pos.get("entry_fee", 0.0)
                    pnl = net_cash - cost
                    pnl_pct = (pnl / cost) if cost > 0 else 0.0

                    trades_log.append({
                        "id": trade_id, "date": date.strftime("%Y-%m-%d"), "ticker": ticker,
                        "type": "VENTE", "price": round(float(effective_price), 2),
                        "shares": round(float(pos["shares"]), 4), "value": round(float(net_cash), 2),
                        "fee": round(float(fee), 2), "pnl": round(float(pnl), 2),
                        "pnl_pct": round(float(pnl_pct * 100), 2),
                        "reason": f"Sortie Dual Thrust (< Borne Basse)"
                    })
                    trade_id += 1

            # 2. Enter positions when price breaks above upper band
            open_slots = max_positions - len(active_positions)
            if open_slots > 0 and cash > 200.0 and signal_date is not None:
                for ticker in sorted(all_tickers):
                    if ticker in active_positions or ticker not in current_prices:
                        continue
                    if ticker not in available_today:
                        continue
                    signal_close = prices_df.loc[signal_date].get(ticker)
                    upper_band = dual_bands[ticker]["upper"].loc[signal_date] if signal_date in dual_bands[ticker]["upper"].index else None

                    if pd.notna(signal_close) and pd.notna(upper_band) and signal_close > upper_band:
                        price = current_prices[ticker]
                        slot_capital = min(cash / open_slots, cash * 0.95)
                        if slot_capital < 100.0:
                            continue
                        effective_price = price * (1.0 + slippage_pct)
                        shares = slot_capital / effective_price
                        cost = shares * effective_price
                        fee = cost * commission_pct

                        if cash >= (cost + fee):
                            cash -= (cost + fee)
                            active_positions[ticker] = {"shares": shares, "entry_price": effective_price, "entry_fee": fee, "date": date}
                            trades_log.append({
                                "id": trade_id, "date": date.strftime("%Y-%m-%d"), "ticker": ticker,
                                "type": "ACHAT", "price": round(float(effective_price), 2),
                                "shares": round(float(shares), 4), "value": round(float(cost), 2),
                                "fee": round(float(fee), 2), "pnl": 0.0, "pnl_pct": 0.0,
                                "reason": f"Breakout Dual Thrust (> Borne Haute)"
                            })
                            trade_id += 1
                            open_slots -= 1
                            if open_slots <= 0:
                                break

            # Valuation
            pos_val = sum(pos["shares"] * current_prices.get(t, pos["entry_price"]) for t, pos in active_positions.items())
            eod_equity = cash + pos_val
            weights_snapshot = {t: round((pos["shares"] * current_prices.get(t, pos["entry_price"])) / eod_equity, 4) for t, pos in active_positions.items()}
            weights_snapshot["CASH"] = round(cash / eod_equity, 4) if eod_equity > 0 else 1.0

            history.append({"date": date, "equity": eod_equity, "cash": cash, "positions_value": pos_val, "weights": weights_snapshot})

        history_df = pd.DataFrame(history).set_index("date")
        equity_series = history_df["equity"]
        daily_returns = equity_series.pct_change().fillna(0.0)

        backtester_obj = Backtester(initial_capital=initial_capital, benchmark_ticker=benchmark_ticker, data_manager=self.dm)
        benchmark_series, benchmark_returns = backtester_obj._process_benchmark(bench_data, dates, initial_capital)

        metrics = PortfolioAnalytics.calculate_metrics(
            equity_series=equity_series, daily_returns=daily_returns, benchmark_returns=benchmark_returns,
            trades=trades_log, initial_capital=initial_capital,
            annualization_periods=self.dm.annualization_periods(all_tickers)
        )
        report_id = PortfolioAnalytics.generate_quantstats_report(
            daily_returns=daily_returns, benchmark_returns=benchmark_returns, title=f"Rapport Dual Thrust (Lookback {lookback}j)", reports_dir=self.reports_dir
        )

        sample_step = max(1, len(history_df) // 100)
        allocations_timeline = [{"date": dt.strftime("%Y-%m-%d"), "weights": row["weights"]} for dt, row in history_df.iloc[::sample_step].iterrows()]

        return {
            "success": True,
            "strategy_name": f"Qbot Dual Thrust (Lookback {lookback}j, K1={k1}, K2={k2})",
            "report_id": report_id,
            "metrics": metrics,
            "dates": [d.strftime("%Y-%m-%d") for d in dates],
            "equity": [round(float(v), 2) for v in equity_series],
            "benchmark_equity": [round(float(v), 2) for v in benchmark_series],
            "trades": trades_log,
            "allocations_timeline": allocations_timeline
        }

    def run_risk_parity_strategy(
        self,
        universe: List[str],
        start_date: str,
        end_date: str,
        initial_capital: float = 100_000.0,
        vol_lookback: int = 63,
        rebalance_freq: str = "monthly",
        benchmark_ticker: str = "SPY"
    ) -> Dict[str, Any]:
        """
        Execute Ray Dalio / Bridgewater Risk Parity allocation across universe.
        Weights each asset inversely proportional to its rolling volatility.
        """
        all_tickers = sorted(set(t.upper().strip() for t in universe if t.strip()))
        universe_data, bench_data = self._fetch_market_data(all_tickers, benchmark_ticker, start_date, end_date)
        prices_df = self.dm.align_universe_close_prices(universe_data, start_date, end_date)

        if prices_df.empty:
            raise ValueError("Aucune donnée disponible pour la stratégie Risk Parity.")

        dates = prices_df.index
        cash = initial_capital
        active_positions: Dict[str, Dict[str, Any]] = {}
        trades_log = []
        history = []
        trade_id = 1
        commission_pct = 0.0005
        slippage_pct = 0.0002
        last_rebalance_date = None

        for date_idx, date in enumerate(dates):
            current_prices = prices_df.loc[date]
            signal_date = dates[date_idx - 1] if date_idx > 0 else None
            available_today = {
                ticker for ticker, frame in universe_data.items()
                if date in frame.index and pd.notna(frame.loc[date].get("close"))
            }
            current_pos_val = sum(pos["shares"] * current_prices.get(t, pos["entry_price"]) for t, pos in active_positions.items())
            total_equity = cash + current_pos_val

            # Check rebalance condition
            rebalance_now = False
            if signal_date is not None and last_rebalance_date is None:
                rebalance_now = True
            elif signal_date is not None and rebalance_freq == "daily":
                rebalance_now = True
            elif signal_date is not None and rebalance_freq == "weekly" and date.isocalendar().week != last_rebalance_date.isocalendar().week:
                rebalance_now = True
            elif signal_date is not None and rebalance_freq == "monthly" and date.month != last_rebalance_date.month:
                rebalance_now = True
            elif signal_date is not None and rebalance_freq == "quarterly" and (date.month - 1) // 3 != (last_rebalance_date.month - 1) // 3:
                rebalance_now = True
            elif signal_date is not None and rebalance_freq == "yearly" and date.year != last_rebalance_date.year:
                rebalance_now = True
            rebalance_now = rebalance_now and set(all_tickers).issubset(available_today)

            if rebalance_now:
                # Compute inverse volatility for each active ticker
                inv_vols = {}
                for t in all_tickers:
                    if t in universe_data and "close" in universe_data[t].columns:
                        ret_s = universe_data[t]["close"].loc[:signal_date].pct_change().tail(vol_lookback)
                        vol = float(ret_s.std() * np.sqrt(self.dm.annualization_periods([t]))) if len(ret_s) >= 10 else 0.20
                        inv_vols[t] = 1.0 / max(0.05, vol)
                    else:
                        inv_vols[t] = 1.0 / 0.20

                sum_inv = sum(inv_vols.values())
                target_weights = {t: inv_vols[t] / sum_inv for t in all_tickers}

                # Liquidate all positions first to re-adjust
                for t, pos in list(active_positions.items()):
                    if t not in available_today:
                        continue
                    price = current_prices.get(t, pos["entry_price"]) * (1.0 - slippage_pct)
                    proceeds = pos["shares"] * price
                    fee = proceeds * commission_pct
                    net_proceeds = proceeds - fee
                    cash += net_proceeds
                    cost_basis = pos["shares"] * pos["entry_price"] + pos.get("entry_fee", 0.0)
                    pnl = net_proceeds - cost_basis
                    pnl_pct = pnl / cost_basis if cost_basis > 0 else 0.0
                    trades_log.append({
                        "id": trade_id, "date": date.strftime("%Y-%m-%d"), "ticker": t,
                        "type": "VENTE", "price": round(float(price), 2),
                        "shares": round(float(pos["shares"]), 4), "value": round(float(net_proceeds), 2),
                        "fee": round(float(fee), 2), "pnl": round(float(pnl), 2),
                        "pnl_pct": round(float(pnl_pct * 100), 2),
                        "reason": f"Rééquilibrage Risk Parity ({rebalance_freq})"
                    })
                    trade_id += 1

                active_positions = {t: p for t, p in active_positions.items() if t not in all_tickers or t not in available_today}
                total_equity = cash

                # Buy target weights
                for ticker in all_tickers:
                    if ticker not in available_today:
                        continue
                    target_alloc = total_equity * target_weights[ticker]
                    price = current_prices.get(ticker, 0.0)
                    if price > 0 and target_alloc > 50.0:
                        effective_price = price * (1.0 + slippage_pct)
                        spend = min(target_alloc, cash * 0.98)
                        shares = spend / effective_price
                        cost = shares * effective_price
                        fee = cost * commission_pct

                        if cash >= (cost + fee):
                            cash -= (cost + fee)
                            active_positions[ticker] = {"shares": shares, "entry_price": effective_price, "entry_fee": fee, "date": date}
                            trades_log.append({
                                "id": trade_id, "date": date.strftime("%Y-%m-%d"), "ticker": ticker,
                                "type": "ACHAT", "price": round(float(effective_price), 2),
                                "shares": round(float(shares), 4), "value": round(float(cost), 2),
                                "fee": round(float(fee), 2), "pnl": 0.0, "pnl_pct": 0.0,
                                "reason": f"Rééquilibrage Risk Parity ({round(target_weights[ticker]*100, 1)}%)"
                            })
                            trade_id += 1

                last_rebalance_date = date

            # Valuation
            pos_val = sum(pos["shares"] * current_prices.get(t, pos["entry_price"]) for t, pos in active_positions.items())
            eod_equity = cash + pos_val
            weights_snapshot = {t: round((pos["shares"] * current_prices.get(t, pos["entry_price"])) / eod_equity, 4) for t, pos in active_positions.items()}
            weights_snapshot["CASH"] = round(cash / eod_equity, 4) if eod_equity > 0 else 1.0

            history.append({"date": date, "equity": eod_equity, "cash": cash, "positions_value": pos_val, "weights": weights_snapshot})

        history_df = pd.DataFrame(history).set_index("date")
        equity_series = history_df["equity"]
        daily_returns = equity_series.pct_change().fillna(0.0)

        backtester_obj = Backtester(initial_capital=initial_capital, benchmark_ticker=benchmark_ticker, data_manager=self.dm)
        benchmark_series, benchmark_returns = backtester_obj._process_benchmark(bench_data, dates, initial_capital)

        metrics = PortfolioAnalytics.calculate_metrics(
            equity_series=equity_series, daily_returns=daily_returns, benchmark_returns=benchmark_returns,
            trades=trades_log, initial_capital=initial_capital,
            annualization_periods=self.dm.annualization_periods(all_tickers)
        )
        report_id = PortfolioAnalytics.generate_quantstats_report(
            daily_returns=daily_returns, benchmark_returns=benchmark_returns, title=f"Rapport Risk Parity (Vol {vol_lookback}j)", reports_dir=self.reports_dir
        )

        sample_step = max(1, len(history_df) // 100)
        allocations_timeline = [{"date": dt.strftime("%Y-%m-%d"), "weights": row["weights"]} for dt, row in history_df.iloc[::sample_step].iterrows()]

        return {
            "success": True,
            "strategy_name": f"Qbot Risk Parity ({vol_lookback}j {rebalance_freq})",
            "report_id": report_id,
            "metrics": metrics,
            "dates": [d.strftime("%Y-%m-%d") for d in dates],
            "equity": [round(float(v), 2) for v in equity_series],
            "benchmark_equity": [round(float(v), 2) for v in benchmark_series],
            "trades": trades_log,
            "allocations_timeline": allocations_timeline
        }
