"""
Backtester Engine module.
Simulates multi-asset portfolio execution with transaction costs, slippage, trade auditing,
and position tracking for both Fixed and Dynamic Strategies.
"""

import pandas as pd
import logging
from typing import Dict, List, Any, Optional, Tuple

from .strategy import BaseStrategy, FixedPortfolioStrategy, DynamicRuleStrategy
from .data_manager import DataManager

logger = logging.getLogger(__name__)


class Backtester:
    def __init__(
        self,
        initial_capital: float = 100_000.0,
        commission_pct: float = 0.0005,  # 0.05% per trade
        slippage_pct: float = 0.0002,    # 0.02% slippage
        benchmark_ticker: str = "SPY",
        data_manager: Optional[DataManager] = None
    ):
        self.initial_capital = float(initial_capital)
        self.commission_pct = float(commission_pct)
        self.slippage_pct = float(slippage_pct)
        self.benchmark_ticker = benchmark_ticker.upper().strip()
        self.data_mgr = data_manager or DataManager()

    @staticmethod
    def _normalized_universe(universe_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        normalized = {}
        for ticker, frame in universe_data.items():
            if frame is None or frame.empty:
                continue
            df = frame.copy()
            df.columns = [str(column).lower() for column in df.columns]
            df.index = pd.to_datetime(df.index)
            if getattr(df.index, "tz", None) is not None:
                df.index = df.index.tz_localize(None)
            df = df.loc[~df.index.duplicated(keep="last")].sort_index()
            normalized[ticker.upper()] = df
        return normalized

    @staticmethod
    def _available_tickers(universe_data: Dict[str, pd.DataFrame], date: pd.Timestamp) -> set:
        return {
            ticker for ticker, frame in universe_data.items()
            if date in frame.index and pd.notna(frame.loc[date].get("close"))
        }

    @staticmethod
    def _bar_value(frame: pd.DataFrame, date: pd.Timestamp, column: str, fallback: float) -> float:
        if date not in frame.index or column not in frame.columns:
            return float(fallback)
        value = frame.loc[date, column]
        return float(value) if pd.notna(value) else float(fallback)

    def run_fixed_backtest(
        self,
        strategy: FixedPortfolioStrategy,
        universe_data: Dict[str, pd.DataFrame],
        start_date: str,
        end_date: str,
        benchmark_data: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        Backtest a Fixed Allocation Portfolio with periodic rebalancing.
        """
        universe_data = self._normalized_universe(universe_data)
        prices_df = self.data_mgr.align_universe_close_prices(universe_data, start_date, end_date)
        if prices_df.empty:
            raise ValueError("Aucune donnée de prix disponible pour les actifs sélectionnés.")

        tickers = [t for t in strategy.target_weights.keys() if t in prices_df.columns]
        if not tickers:
            raise ValueError("Aucun des actifs cibles n'a de cotations disponibles.")

        prices_df = prices_df[tickers].dropna()
        dates = prices_df.index

        cash = self.initial_capital
        holdings = {t: 0.0 for t in tickers}
        trades_log = []
        history = []
        trade_id = 1

        prev_date = None

        for date in dates:
            current_prices = prices_df.loc[date]
            available_today = self._available_tickers(universe_data, date)
            # Calculate current portfolio market value before rebalancing
            current_positions_value = sum(holdings[t] * current_prices[t] for t in tickers)
            total_equity = cash + current_positions_value

            # Check if rebalancing is triggered
            if strategy.should_rebalance(date, prev_date):
                target_allocations = strategy.target_weights
                for t in tickers:
                    if t not in available_today:
                        continue
                    target_pct = target_allocations.get(t, 0.0)
                    target_dollars = total_equity * target_pct
                    current_dollars = holdings[t] * current_prices[t]
                    diff_dollars = target_dollars - current_dollars

                    price = current_prices[t]
                    if price <= 0:
                        continue

                    # Buy or Sell
                    if diff_dollars > 10.0:  # Buy
                        effective_price = price * (1.0 + self.slippage_pct)
                        # Size the order after reserving its entry commission.
                        shares_to_buy = diff_dollars / (effective_price * (1.0 + self.commission_pct))
                        trade_cost = shares_to_buy * effective_price
                        fee = trade_cost * self.commission_pct

                        if cash >= (trade_cost + fee):
                            cash -= (trade_cost + fee)
                            holdings[t] += shares_to_buy
                            trades_log.append({
                                "id": trade_id,
                                "date": date.strftime("%Y-%m-%d"),
                                "ticker": t,
                                "type": "ACHAT",
                                "price": round(float(effective_price), 2),
                                "shares": round(float(shares_to_buy), 4),
                                "value": round(float(trade_cost), 2),
                                "fee": round(float(fee), 2),
                                "pnl": 0.0,
                                "pnl_pct": 0.0,
                                "reason": f"Rééquilibrage ({strategy.rebalance_freq})"
                            })
                            trade_id += 1

                    elif diff_dollars < -10.0:  # Sell
                        effective_price = price * (1.0 - self.slippage_pct)
                        shares_to_sell = min(holdings[t], abs(diff_dollars) / effective_price)
                        if shares_to_sell > 0:
                            trade_proceeds = shares_to_sell * effective_price
                            fee = trade_proceeds * self.commission_pct
                            cash += (trade_proceeds - fee)
                            holdings[t] -= shares_to_sell
                            trades_log.append({
                                "id": trade_id,
                                "date": date.strftime("%Y-%m-%d"),
                                "ticker": t,
                                "type": "VENTE",
                                "price": round(float(effective_price), 2),
                                "shares": round(float(shares_to_sell), 4),
                                "value": round(float(trade_proceeds), 2),
                                "fee": round(float(fee), 2),
                                "pnl": 0.0,
                                "pnl_pct": 0.0,
                                "reason": f"Rééquilibrage ({strategy.rebalance_freq})"
                            })
                            trade_id += 1

            # End of day valuation
            eod_positions_value = sum(holdings[t] * current_prices[t] for t in tickers)
            eod_equity = cash + eod_positions_value
            weights_snapshot = {t: round((holdings[t] * current_prices[t]) / eod_equity, 4) for t in tickers}
            weights_snapshot["CASH"] = round(cash / eod_equity, 4)

            history.append({
                "date": date,
                "equity": eod_equity,
                "cash": cash,
                "positions_value": eod_positions_value,
                "weights": weights_snapshot
            })
            prev_date = date

        # Build output DataFrame
        history_df = pd.DataFrame(history).set_index("date")
        equity_series = history_df["equity"]
        daily_returns = equity_series.pct_change().fillna(0.0)

        # Benchmark calculation
        benchmark_series, benchmark_returns = self._process_benchmark(
            benchmark_data, dates, self.initial_capital
        )

        return {
            "dates": [d.strftime("%Y-%m-%d") for d in dates],
            "equity": equity_series,
            "daily_returns": daily_returns,
            "benchmark_equity": benchmark_series,
            "benchmark_returns": benchmark_returns,
            "trades": trades_log,
            "history_df": history_df,
            "strategy_type": "fixed",
            "tickers": tickers
        }

    def run_dynamic_backtest(
        self,
        strategy: DynamicRuleStrategy,
        universe_data: Dict[str, pd.DataFrame],
        start_date: str,
        end_date: str,
        benchmark_data: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        Backtest a Dynamic Rule-Based Strategy across a universe of assets.
        Supports entry criteria, exit criteria, stop loss, take profit, and ranking.
        """
        universe_data = self._normalized_universe(universe_data)
        prices_df = self.data_mgr.align_universe_close_prices(universe_data, start_date, end_date)
        if prices_df.empty:
            raise ValueError("Aucune donnée de prix disponible pour l'univers sélectionné.")

        # Preload indicator cache
        strategy.preload_indicators(universe_data)

        dates = prices_df.index
        cash = self.initial_capital
        # Active positions: ticker -> {'shares': float, 'entry_price': float, 'entry_date': Timestamp}
        active_positions: Dict[str, Dict[str, Any]] = {}
        trades_log = []
        history = []
        trade_id = 1

        for date_idx, date in enumerate(dates):
            current_prices = prices_df.loc[date]
            signal_date = dates[date_idx - 1] if date_idx > 0 else None
            available_today = self._available_tickers(universe_data, date)

            # ----------------- 1. CHECK EXITS FOR HELD POSITIONS -----------------
            tickers_to_exit = []
            for ticker, pos in list(active_positions.items()):
                if ticker not in current_prices or pd.isna(current_prices[ticker]):
                    continue
                entry_price = pos["entry_price"]
                frame = universe_data.get(ticker)
                if ticker in available_today and frame is not None:
                    bar_open = self._bar_value(frame, date, "open", current_prices[ticker])
                    bar_high = self._bar_value(frame, date, "high", current_prices[ticker])
                    bar_low = self._bar_value(frame, date, "low", current_prices[ticker])
                    intraday_exit = strategy.check_intraday_exit(bar_open, bar_high, bar_low, entry_price)
                    if intraday_exit is not None:
                        tickers_to_exit.append((ticker, intraday_exit[1], intraday_exit[0]))
                        continue
                if signal_date is not None and ticker in available_today:
                    signal_close = prices_df.loc[signal_date].get(ticker)
                    if pd.notna(signal_close):
                        should_exit, reason = strategy.should_exit(ticker, signal_date, float(signal_close), entry_price)
                        if should_exit:
                            tickers_to_exit.append((ticker, reason, float(current_prices[ticker])))

            # Execute Exits
            for ticker, reason, fill_price in tickers_to_exit:
                pos = active_positions.pop(ticker)
                shares = pos["shares"]
                effective_price = fill_price * (1.0 - self.slippage_pct)
                gross_proceeds = shares * effective_price
                fee = gross_proceeds * self.commission_pct
                net_proceeds = gross_proceeds - fee

                cash += net_proceeds
                # Include the entry commission in realized trade P&L. The
                # equity curve already paid it when the position was opened.
                cost_basis = shares * pos["entry_price"] + pos.get("entry_fee", 0.0)
                pnl = net_proceeds - cost_basis
                pnl_pct = (pnl / cost_basis) if cost_basis > 0 else 0.0

                trades_log.append({
                    "id": trade_id,
                    "date": date.strftime("%Y-%m-%d"),
                    "ticker": ticker,
                    "type": "VENTE",
                    "price": round(float(effective_price), 2),
                    "shares": round(float(shares), 4),
                    "value": round(float(net_proceeds), 2),
                    "fee": round(float(fee), 2),
                    "pnl": round(float(pnl), 2),
                    "pnl_pct": round(float(pnl_pct * 100), 2),
                    "reason": reason
                })
                trade_id += 1

            # ----------------- 2. CHECK ENTRIES FOR AVAILABLE SLOTS -----------------
            open_slots = strategy.max_positions - len(active_positions)
            if open_slots > 0 and cash > 100.0 and signal_date is not None:
                candidates = []
                for ticker in strategy.universe:
                    if ticker in active_positions:
                        continue
                    if ticker not in current_prices or pd.isna(current_prices[ticker]) or ticker not in available_today:
                        continue
                    price = prices_df.loc[signal_date].get(ticker)
                    if pd.isna(price):
                        continue
                    if price <= 0:
                        continue

                    if strategy.should_enter(ticker, signal_date, float(price)):
                        score = strategy.get_ranking_score(ticker, signal_date)
                        candidates.append((ticker, score, float(current_prices[ticker])))

                if candidates:
                    # Sort candidates by score (lower score first, as formatted in strategy)
                    candidates.sort(key=lambda x: (x[1], x[0]))
                    selected = candidates[:open_slots]

                    # Target allocation per new slot
                    # Divide available cash evenly among new entries
                    allocation_per_slot = cash / len(selected)

                    for ticker, score, price in selected:
                        effective_price = price * (1.0 + self.slippage_pct)
                        target_capital = min(allocation_per_slot * 0.98, cash)  # small safety buffer for fees
                        if target_capital < 50.0:
                            continue

                        shares_to_buy = target_capital / effective_price
                        trade_cost = shares_to_buy * effective_price
                        fee = trade_cost * self.commission_pct

                        if cash >= (trade_cost + fee):
                            cash -= (trade_cost + fee)
                            active_positions[ticker] = {
                                "shares": shares_to_buy,
                                "entry_price": effective_price,
                                "entry_fee": fee,
                                "entry_date": date
                            }

                            trades_log.append({
                                "id": trade_id,
                                "date": date.strftime("%Y-%m-%d"),
                                "ticker": ticker,
                                "type": "ACHAT",
                                "price": round(float(effective_price), 2),
                                "shares": round(float(shares_to_buy), 4),
                                "value": round(float(trade_cost), 2),
                                "fee": round(float(fee), 2),
                                "pnl": 0.0,
                                "pnl_pct": 0.0,
                                "reason": "Signal Achat Critères"
                            })
                            trade_id += 1

            # ----------------- 3. DAILY VALUATION -----------------
            positions_val = sum(
                pos["shares"] * current_prices.get(ticker, pos["entry_price"])
                for ticker, pos in active_positions.items()
            )
            total_equity = cash + positions_val

            weights_snapshot = {}
            for ticker, pos in active_positions.items():
                mkt_val = pos["shares"] * current_prices.get(ticker, pos["entry_price"])
                weights_snapshot[ticker] = round(mkt_val / total_equity, 4) if total_equity > 0 else 0.0
            weights_snapshot["CASH"] = round(cash / total_equity, 4) if total_equity > 0 else 1.0

            history.append({
                "date": date,
                "equity": total_equity,
                "cash": cash,
                "positions_value": positions_val,
                "active_count": len(active_positions),
                "weights": weights_snapshot
            })

        history_df = pd.DataFrame(history).set_index("date")
        equity_series = history_df["equity"]
        daily_returns = equity_series.pct_change().fillna(0.0)

        # Benchmark calculation
        benchmark_series, benchmark_returns = self._process_benchmark(
            benchmark_data, dates, self.initial_capital
        )

        return {
            "dates": [d.strftime("%Y-%m-%d") for d in dates],
            "equity": equity_series,
            "daily_returns": daily_returns,
            "benchmark_equity": benchmark_series,
            "benchmark_returns": benchmark_returns,
            "trades": trades_log,
            "history_df": history_df,
            "strategy_type": "dynamic",
            "tickers": strategy.universe
        }

    def _process_benchmark(
        self,
        benchmark_data: Optional[pd.DataFrame],
        dates: pd.DatetimeIndex,
        initial_val: float
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Extract and align benchmark equity curve and daily returns.
        """
        if benchmark_data is not None and not benchmark_data.empty and "close" in benchmark_data.columns:
            bench_close = benchmark_data["close"].copy()
            bench_close.index = pd.to_datetime(bench_close.index)
            if getattr(bench_close.index, "tz", None) is not None:
                bench_close.index = bench_close.index.tz_localize(None)
            bench_close = bench_close.reindex(dates).ffill()
            bench_returns = bench_close.pct_change().fillna(0.0)
            cum_returns = (1.0 + bench_returns).cumprod()
            bench_equity = initial_val * cum_returns
            return bench_equity, bench_returns
        else:
            # Fallback flat benchmark if unavailable
            bench_equity = pd.Series(initial_val, index=dates)
            bench_returns = pd.Series(0.0, index=dates)
            return bench_equity, bench_returns
