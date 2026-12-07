"""
Multi-Strategy Solver and Combinatorial Parameter Optimizer.
Supports parameter optimization across multiple technical indicator families:
- RSI Mean Reversion Grid
- Moving Average Crossover Grid (SMA / EMA)
- MACD Trend & Momentum Grid
- Bollinger Bands Breakout / Reversion Grid
- Momentum ROC Leadership Grid
- Single-Asset & Universe Basket Ranking for ANY criterion.
Includes Train/Test Out-of-Sample chronological validation and overfitting detection.
"""

import itertools
import logging
import math
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional

from .data_manager import DataManager, DataUnavailableError
from .strategy import DynamicRuleStrategy
from .backtester import Backtester
from .analytics import PortfolioAnalytics

logger = logging.getLogger(__name__)


class StrategySolver:
    MAX_GRID_COMBINATIONS = 5000
    MINIMUM_CLOSED_TRADES = 2

    def __init__(self, data_manager: Optional[DataManager] = None):
        self.data_mgr = data_manager or DataManager()

    def _checked_product(self, *dimensions):
        size = math.prod(len(values) for values in dimensions)
        if size > self.MAX_GRID_COMBINATIONS:
            raise ValueError(
                f"La grille contient {size} combinaisons; la limite est {self.MAX_GRID_COMBINATIONS}. Réduisez les plages de paramètres."
            )
        return list(itertools.product(*dimensions))

    def _load_data(self, tickers: List[str], benchmark: str, start_date: str, end_date: str):
        universe_data = self.data_mgr.fetch_universe_data(tickers, start_date, end_date)
        missing = sorted(set(tickers) - set(universe_data))
        if missing:
            raise DataUnavailableError(f"Ticker(s) introuvable(s) ou données indisponibles: {', '.join(missing)}.")
        bench_data = self.data_mgr.fetch_ticker_data(benchmark, start_date, end_date)
        if bench_data.empty:
            raise DataUnavailableError(f"Benchmark introuvable ou données indisponibles: {benchmark}.")
        return universe_data, bench_data

    def _compute_chronological_split(self, start_date: str, end_date: str, train_ratio: float = 0.70) -> str:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        total_days = max(10, (end_dt - start_dt).days)
        train_days = int(total_days * train_ratio)
        split_dt = start_dt + timedelta(days=train_days)
        return split_dt.strftime("%Y-%m-%d")

    def _check_overfitting(self, train_metrics: Dict[str, Any], test_metrics: Dict[str, Any], objective: str) -> Dict[str, Any]:
        train_score = self._extract_score(train_metrics, objective)
        test_score = self._extract_score(test_metrics, objective)
        warning = False
        reason = ""

        if train_score > 0 and test_score < (train_score * 0.40):
            warning = True
            reason = f"Chute sévère du score hors-échantillon (Train: {train_score:.2f} vs Test: {test_score:.2f}, baisse > 60%). Risque critique d'overfitting."
        elif train_metrics.get("total_return_pct", 0) > 0 and test_metrics.get("total_return_pct", 0) < -5.0:
            warning = True
            reason = f"Divergence de rendement : Train positif ({train_metrics.get('total_return_pct'):.1f}%) mais Test négatif ({test_metrics.get('total_return_pct'):.1f}%)."
        elif test_metrics.get("max_drawdown_pct", 0) < (train_metrics.get("max_drawdown_pct", 0) * 1.7):
            warning = True
            reason = f"Max Drawdown hors-échantillon nettement supérieur au train ({test_metrics.get('max_drawdown_pct'):.1f}% vs {train_metrics.get('max_drawdown_pct'):.1f}%)."

        return {
            "overfitting_warning": warning,
            "warning_message": reason if warning else "Validation hors-échantillon cohérente.",
            "train_score": round(float(train_score), 2),
            "test_score": round(float(test_score), 2)
        }

    def run_multi_solver(
        self,
        strategy_type: str,
        universe: List[str],
        start_date: str,
        end_date: str,
        initial_capital: float = 100_000.0,
        train_ratio: float = 0.70,
        objective: str = "sharpe",
        benchmark_ticker: str = "SPY",
        params_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Master dispatch for multiple solver types with Out-of-Sample evaluation.
        """
        params_config = params_config or {}
        stype = strategy_type.lower()
        train_ratio = float(train_ratio)
        if not 0.50 <= train_ratio <= 0.90:
            raise ValueError("train_ratio doit être compris entre 0.50 et 0.90.")

        if stype == "rsi_grid":
            return self.solve_rsi_grid(
                universe=universe,
                start_date=start_date,
                end_date=end_date,
                initial_capital=initial_capital,
                train_ratio=train_ratio,
                rsi_periods=params_config.get("rsi_periods"),
                rsi_buy_thresholds=params_config.get("rsi_buy_thresholds"),
                rsi_sell_thresholds=params_config.get("rsi_sell_thresholds"),
                max_positions_list=params_config.get("max_positions_list"),
                objective=objective,
                benchmark_ticker=benchmark_ticker
            )
        elif stype == "ma_cross_grid":
            return self.solve_ma_cross_grid(
                universe=universe,
                start_date=start_date,
                end_date=end_date,
                initial_capital=initial_capital,
                train_ratio=train_ratio,
                fast_periods=params_config.get("fast_periods", [10, 20, 50]),
                slow_periods=params_config.get("slow_periods", [50, 100, 200]),
                ma_type=params_config.get("ma_type", "ema"),
                max_positions_list=params_config.get("max_positions_list", [2, 3, 5]),
                objective=objective,
                benchmark_ticker=benchmark_ticker
            )
        elif stype == "macd_grid":
            return self.solve_macd_grid(
                universe=universe,
                start_date=start_date,
                end_date=end_date,
                initial_capital=initial_capital,
                train_ratio=train_ratio,
                fast_list=params_config.get("fast_list", [8, 12]),
                slow_list=params_config.get("slow_list", [21, 26]),
                signal_list=params_config.get("signal_list", [5, 9]),
                max_positions_list=params_config.get("max_positions_list", [2, 3, 5]),
                objective=objective,
                benchmark_ticker=benchmark_ticker
            )
        elif stype == "bbands_grid":
            return self.solve_bbands_grid(
                universe=universe,
                start_date=start_date,
                end_date=end_date,
                initial_capital=initial_capital,
                train_ratio=train_ratio,
                periods=params_config.get("periods", [14, 20]),
                std_devs=params_config.get("std_devs", [1.5, 2.0, 2.5]),
                max_positions_list=params_config.get("max_positions_list", [2, 3]),
                objective=objective,
                benchmark_ticker=benchmark_ticker
            )
        elif stype == "momentum_roc_grid":
            return self.solve_momentum_roc_grid(
                universe=universe,
                start_date=start_date,
                end_date=end_date,
                initial_capital=initial_capital,
                train_ratio=train_ratio,
                roc_periods=params_config.get("roc_periods", [5, 12, 21]),
                roc_thresholds=params_config.get("roc_thresholds", [2.0, 5.0, 8.0]),
                max_positions_list=params_config.get("max_positions_list", [2, 3, 5]),
                objective=objective,
                benchmark_ticker=benchmark_ticker
            )
        elif stype == "best_assets":
            return self.solve_best_assets_for_criterion(
                candidate_universe=universe,
                start_date=start_date,
                end_date=end_date,
                train_ratio=train_ratio,
                criterion_type=params_config.get("criterion_type", "rsi"),
                criterion_params=params_config.get("criterion_params"),
                initial_capital=initial_capital,
                benchmark_ticker=benchmark_ticker,
                objective=objective,
            )
        else:
            raise ValueError(f"Type de Solver non reconnu: {strategy_type}")

    def solve_rsi_grid(
        self,
        universe: List[str],
        start_date: str,
        end_date: str,
        initial_capital: float = 100_000.0,
        train_ratio: float = 0.70,
        rsi_periods: Optional[List[int]] = None,
        rsi_buy_thresholds: Optional[List[float]] = None,
        rsi_sell_thresholds: Optional[List[float]] = None,
        max_positions_list: Optional[List[int]] = None,
        objective: str = "sharpe",
        benchmark_ticker: str = "SPY"
    ) -> Dict[str, Any]:
        """
        RSI Grid Search with In-Sample selection and Out-of-Sample verification.
        """
        rsi_periods = rsi_periods or [7, 14, 21]
        rsi_buy_thresholds = rsi_buy_thresholds or [25.0, 30.0, 35.0]
        rsi_sell_thresholds = rsi_sell_thresholds or [65.0, 70.0, 75.0]
        max_positions_list = max_positions_list or [2, 3, 5]

        split_date = self._compute_chronological_split(start_date, end_date, train_ratio)

        all_tickers = sorted(set(t.upper().strip() for t in universe if t.strip()))
        universe_data, bench_data = self._load_data(all_tickers, benchmark_ticker, start_date, end_date)

        combinations = self._checked_product(rsi_periods, rsi_buy_thresholds, rsi_sell_thresholds, max_positions_list)
        results = []
        backtester = Backtester(initial_capital=initial_capital, commission_pct=0.0005, slippage_pct=0.0002, benchmark_ticker=benchmark_ticker, data_manager=self.data_mgr)

        for period, buy_th, sell_th, max_pos in combinations:
            if buy_th >= sell_th:
                continue

            entry_rules = [{"indicator": "rsi", "output": "rsi", "params": {"period": period}, "operator": "<", "threshold": float(buy_th)}]
            exit_rules = [{"indicator": "rsi", "output": "rsi", "params": {"period": period}, "operator": ">", "threshold": float(sell_th)}]

            strategy = DynamicRuleStrategy(
                universe=all_tickers, max_positions=max_pos, entry_rules=entry_rules, exit_rules=exit_rules, ranking_metric="rsi_asc", rebalance_freq="daily"
            )

            # In-Sample (Train) evaluation
            train_metrics = self._evaluate_strategy(backtester, strategy, universe_data, start_date, split_date, bench_data, initial_capital)
            if train_metrics and train_metrics.get("closed_trades", 0) >= self.MINIMUM_CLOSED_TRADES:
                score = self._extract_score(train_metrics, objective)
                results.append({
                    "strategy_type": "rsi",
                    "params": {"rsi_period": period, "rsi_buy_threshold": buy_th, "rsi_sell_threshold": sell_th, "max_positions": max_pos},
                    "display_name": f"RSI({period}) Achat<{buy_th} Vente>{sell_th} (Max {max_pos})",
                    "score": round(float(score), 2),
                    "train_metrics": train_metrics,
                    **train_metrics
                })

        # Sort purely by In-Sample score
        results.sort(key=lambda x: x["score"], reverse=True)

        # Evaluate Out-of-Sample (Test) for top 10
        for item in results[:10]:
            p = item["params"]
            e_rules = [{"indicator": "rsi", "output": "rsi", "params": {"period": p["rsi_period"]}, "operator": "<", "threshold": float(p["rsi_buy_threshold"])}]
            x_rules = [{"indicator": "rsi", "output": "rsi", "params": {"period": p["rsi_period"]}, "operator": ">", "threshold": float(p["rsi_sell_threshold"])}]
            strat = DynamicRuleStrategy(universe=all_tickers, max_positions=p["max_positions"], entry_rules=e_rules, exit_rules=x_rules, ranking_metric="rsi_asc", rebalance_freq="daily")
            test_metrics = self._evaluate_strategy(backtester, strat, universe_data, split_date, end_date, bench_data, initial_capital)
            item["test_metrics"] = test_metrics or {}
            item["validation"] = self._check_overfitting(item["train_metrics"], item["test_metrics"], objective)

        best_combo = results[0] if results else None
        return {
            "solver_type": "rsi_grid",
            "total_tested": len(combinations),
            "valid_combinations_tested": len(results),
            "objective": objective,
            "train_ratio": train_ratio,
            "split_date": split_date,
            "train_period": {"start": start_date, "end": split_date},
            "test_period": {"start": split_date, "end": end_date},
            "best_combination": best_combo,
            "top_10": results[:10],
            "all_results": results
        }

    def solve_ma_cross_grid(
        self,
        universe: List[str],
        start_date: str,
        end_date: str,
        initial_capital: float = 100_000.0,
        train_ratio: float = 0.70,
        fast_periods: Optional[List[int]] = None,
        slow_periods: Optional[List[int]] = None,
        ma_type: str = "ema",
        max_positions_list: Optional[List[int]] = None,
        objective: str = "sharpe",
        benchmark_ticker: str = "SPY"
    ) -> Dict[str, Any]:
        fast_periods = fast_periods or [10, 20, 50]
        slow_periods = slow_periods or [50, 100, 200]
        max_positions_list = max_positions_list or [2, 3, 5]
        ma_ind = ma_type.lower() if ma_type.lower() in ["sma", "ema", "wma"] else "ema"

        split_date = self._compute_chronological_split(start_date, end_date, train_ratio)
        all_tickers = sorted(set(t.upper().strip() for t in universe if t.strip()))
        universe_data, bench_data = self._load_data(all_tickers, benchmark_ticker, start_date, end_date)

        combinations = self._checked_product(fast_periods, slow_periods, max_positions_list)
        results = []
        backtester = Backtester(initial_capital=initial_capital, commission_pct=0.0005, slippage_pct=0.0002, benchmark_ticker=benchmark_ticker, data_manager=self.data_mgr)

        for fast, slow, max_pos in combinations:
            if fast >= slow:
                continue

            entry_rules = [{"indicator": ma_ind, "output": ma_ind, "params": {"period": fast}, "operator": ">", "target_indicator": ma_ind, "target_output": ma_ind, "target_params": {"period": slow}}]
            exit_rules = [{"indicator": ma_ind, "output": ma_ind, "params": {"period": fast}, "operator": "<", "target_indicator": ma_ind, "target_output": ma_ind, "target_params": {"period": slow}}]

            strategy = DynamicRuleStrategy(
                universe=all_tickers, max_positions=max_pos, entry_rules=entry_rules, exit_rules=exit_rules, ranking_metric="roc_desc", rebalance_freq="daily"
            )

            train_metrics = self._evaluate_strategy(backtester, strategy, universe_data, start_date, split_date, bench_data, initial_capital)
            if train_metrics and train_metrics.get("closed_trades", 0) >= self.MINIMUM_CLOSED_TRADES:
                score = self._extract_score(train_metrics, objective)
                results.append({
                    "strategy_type": "ma_cross",
                    "params": {"ma_type": ma_ind.upper(), "fast_period": fast, "slow_period": slow, "max_positions": max_pos},
                    "display_name": f"{ma_ind.upper()}({fast}) > {ma_ind.upper()}({slow}) (Max {max_pos})",
                    "score": round(float(score), 2),
                    "train_metrics": train_metrics,
                    **train_metrics
                })

        results.sort(key=lambda x: x["score"], reverse=True)

        for item in results[:10]:
            p = item["params"]
            e_rules = [{"indicator": ma_ind, "output": ma_ind, "params": {"period": p["fast_period"]}, "operator": ">", "target_indicator": ma_ind, "target_output": ma_ind, "target_params": {"period": p["slow_period"]}}]
            x_rules = [{"indicator": ma_ind, "output": ma_ind, "params": {"period": p["fast_period"]}, "operator": "<", "target_indicator": ma_ind, "target_output": ma_ind, "target_params": {"period": p["slow_period"]}}]
            strat = DynamicRuleStrategy(universe=all_tickers, max_positions=p["max_positions"], entry_rules=e_rules, exit_rules=x_rules, ranking_metric="roc_desc", rebalance_freq="daily")
            test_metrics = self._evaluate_strategy(backtester, strat, universe_data, split_date, end_date, bench_data, initial_capital)
            item["test_metrics"] = test_metrics or {}
            item["validation"] = self._check_overfitting(item["train_metrics"], item["test_metrics"], objective)

        best_combo = results[0] if results else None
        return {
            "solver_type": "ma_cross_grid",
            "total_tested": len(combinations),
            "valid_combinations_tested": len(results),
            "objective": objective,
            "train_ratio": train_ratio,
            "split_date": split_date,
            "train_period": {"start": start_date, "end": split_date},
            "test_period": {"start": split_date, "end": end_date},
            "best_combination": best_combo,
            "top_10": results[:10],
            "all_results": results
        }

    def solve_macd_grid(
        self,
        universe: List[str],
        start_date: str,
        end_date: str,
        initial_capital: float = 100_000.0,
        train_ratio: float = 0.70,
        fast_list: Optional[List[int]] = None,
        slow_list: Optional[List[int]] = None,
        signal_list: Optional[List[int]] = None,
        max_positions_list: Optional[List[int]] = None,
        objective: str = "sharpe",
        benchmark_ticker: str = "SPY"
    ) -> Dict[str, Any]:
        fast_list = fast_list or [8, 12]
        slow_list = slow_list or [21, 26]
        signal_list = signal_list or [5, 9]
        max_positions_list = max_positions_list or [2, 3, 5]

        split_date = self._compute_chronological_split(start_date, end_date, train_ratio)
        all_tickers = sorted(set(t.upper().strip() for t in universe if t.strip()))
        universe_data, bench_data = self._load_data(all_tickers, benchmark_ticker, start_date, end_date)

        combinations = self._checked_product(fast_list, slow_list, signal_list, max_positions_list)
        results = []
        backtester = Backtester(initial_capital=initial_capital, commission_pct=0.0005, slippage_pct=0.0002, benchmark_ticker=benchmark_ticker, data_manager=self.data_mgr)

        for fast, slow, sig, max_pos in combinations:
            if fast >= slow:
                continue

            entry_rules = [{"indicator": "macd", "output": "macd_diff", "params": {"fast": fast, "slow": slow, "signal": sig}, "operator": ">", "threshold": 0.0}]
            exit_rules = [{"indicator": "macd", "output": "macd_diff", "params": {"fast": fast, "slow": slow, "signal": sig}, "operator": "<", "threshold": 0.0}]

            strategy = DynamicRuleStrategy(
                universe=all_tickers, max_positions=max_pos, entry_rules=entry_rules, exit_rules=exit_rules, ranking_metric="roc_desc", rebalance_freq="daily"
            )

            train_metrics = self._evaluate_strategy(backtester, strategy, universe_data, start_date, split_date, bench_data, initial_capital)
            if train_metrics and train_metrics.get("closed_trades", 0) >= self.MINIMUM_CLOSED_TRADES:
                score = self._extract_score(train_metrics, objective)
                results.append({
                    "strategy_type": "macd",
                    "params": {"fast": fast, "slow": slow, "signal": sig, "max_positions": max_pos},
                    "display_name": f"MACD({fast},{slow},{sig}) Bullish (Max {max_pos})",
                    "score": round(float(score), 2),
                    "train_metrics": train_metrics,
                    **train_metrics
                })

        results.sort(key=lambda x: x["score"], reverse=True)

        for item in results[:10]:
            p = item["params"]
            e_rules = [{"indicator": "macd", "output": "macd_diff", "params": {"fast": p["fast"], "slow": p["slow"], "signal": p["signal"]}, "operator": ">", "threshold": 0.0}]
            x_rules = [{"indicator": "macd", "output": "macd_diff", "params": {"fast": p["fast"], "slow": p["slow"], "signal": p["signal"]}, "operator": "<", "threshold": 0.0}]
            strat = DynamicRuleStrategy(universe=all_tickers, max_positions=p["max_positions"], entry_rules=e_rules, exit_rules=x_rules, ranking_metric="roc_desc", rebalance_freq="daily")
            test_metrics = self._evaluate_strategy(backtester, strat, universe_data, split_date, end_date, bench_data, initial_capital)
            item["test_metrics"] = test_metrics or {}
            item["validation"] = self._check_overfitting(item["train_metrics"], item["test_metrics"], objective)

        best_combo = results[0] if results else None
        return {
            "solver_type": "macd_grid",
            "total_tested": len(combinations),
            "valid_combinations_tested": len(results),
            "objective": objective,
            "train_ratio": train_ratio,
            "split_date": split_date,
            "train_period": {"start": start_date, "end": split_date},
            "test_period": {"start": split_date, "end": end_date},
            "best_combination": best_combo,
            "top_10": results[:10],
            "all_results": results
        }

    def solve_bbands_grid(
        self,
        universe: List[str],
        start_date: str,
        end_date: str,
        initial_capital: float = 100_000.0,
        train_ratio: float = 0.70,
        periods: Optional[List[int]] = None,
        std_devs: Optional[List[float]] = None,
        max_positions_list: Optional[List[int]] = None,
        objective: str = "sharpe",
        benchmark_ticker: str = "SPY"
    ) -> Dict[str, Any]:
        periods = periods or [14, 20]
        std_devs = std_devs or [1.5, 2.0, 2.5]
        max_positions_list = max_positions_list or [2, 3]

        split_date = self._compute_chronological_split(start_date, end_date, train_ratio)
        all_tickers = sorted(set(t.upper().strip() for t in universe if t.strip()))
        universe_data, bench_data = self._load_data(all_tickers, benchmark_ticker, start_date, end_date)

        combinations = self._checked_product(periods, std_devs, max_positions_list)
        results = []
        backtester = Backtester(initial_capital=initial_capital, commission_pct=0.0005, slippage_pct=0.0002, benchmark_ticker=benchmark_ticker, data_manager=self.data_mgr)

        for period, dev, max_pos in combinations:
            entry_rules = [{"indicator": "bbands", "output": "bb_pband", "params": {"period": period, "std_dev": dev}, "operator": "<", "threshold": 0.20}]
            exit_rules = [{"indicator": "bbands", "output": "bb_pband", "params": {"period": period, "std_dev": dev}, "operator": ">", "threshold": 0.80}]

            strategy = DynamicRuleStrategy(
                universe=all_tickers, max_positions=max_pos, entry_rules=entry_rules, exit_rules=exit_rules, ranking_metric="rsi_asc", rebalance_freq="daily"
            )

            train_metrics = self._evaluate_strategy(backtester, strategy, universe_data, start_date, split_date, bench_data, initial_capital)
            if train_metrics and train_metrics.get("closed_trades", 0) >= self.MINIMUM_CLOSED_TRADES:
                score = self._extract_score(train_metrics, objective)
                results.append({
                    "strategy_type": "bbands",
                    "params": {"period": period, "std_dev": dev, "max_positions": max_pos},
                    "display_name": f"BBands({period}, {dev}σ) %B Reversion (Max {max_pos})",
                    "score": round(float(score), 2),
                    "train_metrics": train_metrics,
                    **train_metrics
                })

        results.sort(key=lambda x: x["score"], reverse=True)

        for item in results[:10]:
            p = item["params"]
            e_rules = [{"indicator": "bbands", "output": "bb_pband", "params": {"period": p["period"], "std_dev": p["std_dev"]}, "operator": "<", "threshold": 0.20}]
            x_rules = [{"indicator": "bbands", "output": "bb_pband", "params": {"period": p["period"], "std_dev": p["std_dev"]}, "operator": ">", "threshold": 0.80}]
            strat = DynamicRuleStrategy(universe=all_tickers, max_positions=p["max_positions"], entry_rules=e_rules, exit_rules=x_rules, ranking_metric="rsi_asc", rebalance_freq="daily")
            test_metrics = self._evaluate_strategy(backtester, strat, universe_data, split_date, end_date, bench_data, initial_capital)
            item["test_metrics"] = test_metrics or {}
            item["validation"] = self._check_overfitting(item["train_metrics"], item["test_metrics"], objective)

        best_combo = results[0] if results else None
        return {
            "solver_type": "bbands_grid",
            "total_tested": len(combinations),
            "valid_combinations_tested": len(results),
            "objective": objective,
            "train_ratio": train_ratio,
            "split_date": split_date,
            "train_period": {"start": start_date, "end": split_date},
            "test_period": {"start": split_date, "end": end_date},
            "best_combination": best_combo,
            "top_10": results[:10],
            "all_results": results
        }

    def solve_momentum_roc_grid(
        self,
        universe: List[str],
        start_date: str,
        end_date: str,
        initial_capital: float = 100_000.0,
        train_ratio: float = 0.70,
        roc_periods: Optional[List[int]] = None,
        roc_thresholds: Optional[List[float]] = None,
        max_positions_list: Optional[List[int]] = None,
        objective: str = "sharpe",
        benchmark_ticker: str = "SPY"
    ) -> Dict[str, Any]:
        roc_periods = roc_periods or [5, 12, 21]
        roc_thresholds = roc_thresholds or [2.0, 5.0, 8.0]
        max_positions_list = max_positions_list or [2, 3, 5]

        split_date = self._compute_chronological_split(start_date, end_date, train_ratio)
        all_tickers = sorted(set(t.upper().strip() for t in universe if t.strip()))
        universe_data, bench_data = self._load_data(all_tickers, benchmark_ticker, start_date, end_date)

        combinations = self._checked_product(roc_periods, roc_thresholds, max_positions_list)
        results = []
        backtester = Backtester(initial_capital=initial_capital, commission_pct=0.0005, slippage_pct=0.0002, benchmark_ticker=benchmark_ticker, data_manager=self.data_mgr)

        for period, th, max_pos in combinations:
            entry_rules = [{"indicator": "roc", "output": "roc", "params": {"period": period}, "operator": ">", "threshold": float(th)}]
            exit_rules = [{"indicator": "roc", "output": "roc", "params": {"period": period}, "operator": "<", "threshold": 0.0}]

            strategy = DynamicRuleStrategy(
                universe=all_tickers, max_positions=max_pos, entry_rules=entry_rules, exit_rules=exit_rules, ranking_metric="roc_desc", rebalance_freq="daily"
            )

            train_metrics = self._evaluate_strategy(backtester, strategy, universe_data, start_date, split_date, bench_data, initial_capital)
            if train_metrics and train_metrics.get("closed_trades", 0) >= self.MINIMUM_CLOSED_TRADES:
                score = self._extract_score(train_metrics, objective)
                results.append({
                    "strategy_type": "momentum_roc",
                    "params": {"roc_period": period, "roc_threshold": th, "max_positions": max_pos},
                    "display_name": f"ROC({period}) > {th}% Momentum (Max {max_pos})",
                    "score": round(float(score), 2),
                    "train_metrics": train_metrics,
                    **train_metrics
                })

        results.sort(key=lambda x: x["score"], reverse=True)

        for item in results[:10]:
            p = item["params"]
            e_rules = [{"indicator": "roc", "output": "roc", "params": {"period": p["roc_period"]}, "operator": ">", "threshold": float(p["roc_threshold"])}]
            x_rules = [{"indicator": "roc", "output": "roc", "params": {"period": p["roc_period"]}, "operator": "<", "threshold": 0.0}]
            strat = DynamicRuleStrategy(universe=all_tickers, max_positions=p["max_positions"], entry_rules=e_rules, exit_rules=x_rules, ranking_metric="roc_desc", rebalance_freq="daily")
            test_metrics = self._evaluate_strategy(backtester, strat, universe_data, split_date, end_date, bench_data, initial_capital)
            item["test_metrics"] = test_metrics or {}
            item["validation"] = self._check_overfitting(item["train_metrics"], item["test_metrics"], objective)

        best_combo = results[0] if results else None
        return {
            "solver_type": "momentum_roc_grid",
            "total_tested": len(combinations),
            "valid_combinations_tested": len(results),
            "objective": objective,
            "train_ratio": train_ratio,
            "split_date": split_date,
            "train_period": {"start": start_date, "end": split_date},
            "test_period": {"start": split_date, "end": end_date},
            "best_combination": best_combo,
            "top_10": results[:10],
            "all_results": results
        }

    def solve_best_assets_for_criterion(
        self,
        candidate_universe: List[str],
        start_date: str,
        end_date: str,
        train_ratio: float = 0.70,
        criterion_type: str = "rsi",
        criterion_params: Optional[Dict[str, Any]] = None,
        initial_capital: float = 100_000.0,
        benchmark_ticker: str = "SPY",
        objective: str = "sharpe",
    ) -> Dict[str, Any]:
        split_date = self._compute_chronological_split(start_date, end_date, train_ratio)
        all_tickers = sorted(set(t.upper().strip() for t in candidate_universe if t.strip()))
        if len(all_tickers) > self.MAX_GRID_COMBINATIONS:
            raise ValueError(f"L'univers contient {len(all_tickers)} actifs; la limite est {self.MAX_GRID_COMBINATIONS}.")
        universe_data, bench_data = self._load_data(all_tickers, benchmark_ticker, start_date, end_date)

        criterion_params = criterion_params or {}
        backtester = Backtester(initial_capital=initial_capital, commission_pct=0.0005, slippage_pct=0.0002, benchmark_ticker=benchmark_ticker, data_manager=self.data_mgr)

        asset_scores = []
        for ticker in all_tickers:
            if ticker not in universe_data or universe_data[ticker].empty:
                continue

            single_asset_dict = {ticker: universe_data[ticker]}

            if criterion_type == "rsi":
                period = int(criterion_params.get("period", 14))
                buy_th = float(criterion_params.get("buy_threshold", 30.0))
                sell_th = float(criterion_params.get("sell_threshold", 70.0))
                entry_rules = [{"indicator": "rsi", "output": "rsi", "params": {"period": period}, "operator": "<", "threshold": buy_th}]
                exit_rules = [{"indicator": "rsi", "output": "rsi", "params": {"period": period}, "operator": ">", "threshold": sell_th}]
            elif criterion_type == "ma_cross":
                fast = int(criterion_params.get("fast_period", 20))
                slow = int(criterion_params.get("slow_period", 50))
                entry_rules = [{"indicator": "sma", "output": "sma", "params": {"period": fast}, "operator": ">", "target_indicator": "sma", "target_output": "sma", "target_params": {"period": slow}}]
                exit_rules = [{"indicator": "sma", "output": "sma", "params": {"period": fast}, "operator": "<", "target_indicator": "sma", "target_output": "sma", "target_params": {"period": slow}}]
            else:
                period = int(criterion_params.get("period", 14))
                th = float(criterion_params.get("threshold", 5.0))
                entry_rules = [{"indicator": "roc", "output": "roc", "params": {"period": period}, "operator": ">", "threshold": th}]
                exit_rules = [{"indicator": "roc", "output": "roc", "params": {"period": period}, "operator": "<", "threshold": 0.0}]

            strategy = DynamicRuleStrategy(universe=[ticker], max_positions=1, entry_rules=entry_rules, exit_rules=exit_rules, name=f"Single_{ticker}")
            train_metrics = self._evaluate_strategy(backtester, strategy, single_asset_dict, start_date, split_date, bench_data, initial_capital)
            if train_metrics and train_metrics.get("closed_trades", 0) >= self.MINIMUM_CLOSED_TRADES:
                asset_scores.append({
                    "ticker": ticker,
                    "score": round(float(self._extract_score(train_metrics, objective)), 2),
                    "sharpe_ratio": train_metrics.get("sharpe_ratio", 0.0),
                    "total_return_pct": train_metrics.get("total_return_pct", 0.0),
                    "cagr_pct": train_metrics.get("cagr_pct", 0.0),
                    "max_drawdown_pct": train_metrics.get("max_drawdown_pct", 0.0),
                    "win_rate_pct": train_metrics.get("win_rate_pct", 0.0),
                    "total_trades": train_metrics.get("total_trades", 0),
                    "profit_factor": train_metrics.get("profit_factor", 0.0),
                    "train_metrics": train_metrics,
                    **train_metrics
                })

        asset_scores.sort(key=lambda x: self._extract_score(x["train_metrics"], objective), reverse=True)

        for item in asset_scores[:10]:
            ticker = item["ticker"]
            single_asset_dict = {ticker: universe_data[ticker]}
            if criterion_type == "rsi":
                period = int(criterion_params.get("period", 14))
                buy_th = float(criterion_params.get("buy_threshold", 30.0))
                sell_th = float(criterion_params.get("sell_threshold", 70.0))
                entry_rules = [{"indicator": "rsi", "output": "rsi", "params": {"period": period}, "operator": "<", "threshold": buy_th}]
                exit_rules = [{"indicator": "rsi", "output": "rsi", "params": {"period": period}, "operator": ">", "threshold": sell_th}]
            elif criterion_type == "ma_cross":
                fast = int(criterion_params.get("fast_period", 20))
                slow = int(criterion_params.get("slow_period", 50))
                entry_rules = [{"indicator": "sma", "output": "sma", "params": {"period": fast}, "operator": ">", "target_indicator": "sma", "target_output": "sma", "target_params": {"period": slow}}]
                exit_rules = [{"indicator": "sma", "output": "sma", "params": {"period": fast}, "operator": "<", "target_indicator": "sma", "target_output": "sma", "target_params": {"period": slow}}]
            else:
                period = int(criterion_params.get("period", 14))
                th = float(criterion_params.get("threshold", 5.0))
                entry_rules = [{"indicator": "roc", "output": "roc", "params": {"period": period}, "operator": ">", "threshold": th}]
                exit_rules = [{"indicator": "roc", "output": "roc", "params": {"period": period}, "operator": "<", "threshold": 0.0}]

            strategy = DynamicRuleStrategy(universe=[ticker], max_positions=1, entry_rules=entry_rules, exit_rules=exit_rules, name=f"Single_{ticker}")
            test_metrics = self._evaluate_strategy(backtester, strategy, single_asset_dict, split_date, end_date, bench_data, initial_capital)
            item["test_metrics"] = test_metrics or {}
            item["validation"] = self._check_overfitting(item["train_metrics"], item["test_metrics"], objective)

        top5 = [a["ticker"] for a in asset_scores[:5]]

        return {
            "solver_type": "best_assets",
            "objective": objective,
            "total_assets_evaluated": len(asset_scores),
            "total_tested": len(all_tickers),
            "train_ratio": train_ratio,
            "split_date": split_date,
            "train_period": {"start": start_date, "end": split_date},
            "test_period": {"start": split_date, "end": end_date},
            "criterion_type": criterion_type,
            "ranked_assets": asset_scores,
            "best_basket_top5": top5,
            "top_10": asset_scores[:10]
        }

    def _evaluate_strategy(self, backtester, strategy, universe_data, start_date, end_date, bench_data, initial_capital, include_chart_data=True):
        try:
            bt_res = backtester.run_dynamic_backtest(
                strategy=strategy, universe_data=universe_data, start_date=start_date, end_date=end_date, benchmark_data=bench_data
            )
            metrics = PortfolioAnalytics.calculate_metrics(
                equity_series=bt_res["equity"], daily_returns=bt_res["daily_returns"], benchmark_returns=bt_res["benchmark_returns"], trades=bt_res["trades"], initial_capital=initial_capital,
                annualization_periods=self.data_mgr.annualization_periods(list(universe_data))
            )

            history_len = len(bt_res["equity"])
            step = max(1, history_len // 60)
            sampled_dates = [d.strftime("%Y-%m-%d") for d in bt_res["equity"].index[::step]]
            sampled_equity = [round(float(v), 2) for v in bt_res["equity"].iloc[::step]]
            sampled_bench = [round(float(v), 2) for v in bt_res["benchmark_equity"].iloc[::step]]

            assets_summary = {}
            for t in bt_res["trades"]:
                sym = t["ticker"]
                if sym not in assets_summary:
                    assets_summary[sym] = {"ticker": sym, "buys": 0, "sells": 0, "total_pnl": 0.0, "status": "DÉTENU"}
                if t["type"] == "ACHAT":
                    assets_summary[sym]["buys"] += 1
                    assets_summary[sym]["status"] = "DÉTENU"
                elif t["type"] == "VENTE":
                    assets_summary[sym]["sells"] += 1
                    assets_summary[sym]["total_pnl"] = round(assets_summary[sym]["total_pnl"] + t.get("pnl", 0.0), 2)
                    if assets_summary[sym]["sells"] >= assets_summary[sym]["buys"]:
                        assets_summary[sym]["status"] = "VENDU / CLÔTURÉ"

            return {
                "total_return_pct": metrics.get("total_return_pct", 0.0),
                "cagr_pct": metrics.get("cagr_pct", 0.0),
                "sharpe_ratio": metrics.get("sharpe_ratio", 0.0),
                "sortino_ratio": metrics.get("sortino_ratio", 0.0),
                "calmar_ratio": metrics.get("calmar_ratio", 0.0),
                "max_drawdown_pct": metrics.get("max_drawdown_pct", 0.0),
                "win_rate_pct": metrics.get("win_rate_pct", 0.0),
                "total_trades": metrics.get("total_trades", 0),
                "closed_trades": metrics.get("closed_trades", 0),
                "profit_factor": metrics.get("profit_factor", 0.0),
                "trades": bt_res["trades"][-80:],
                "assets_summary": list(assets_summary.values()),
                "sampled_dates": sampled_dates,
                "sampled_equity": sampled_equity,
                "sampled_bench": sampled_bench
            }
        except Exception as e:
            logger.debug(f"Evaluation error: {e}")
            return None

    def _extract_score(self, metrics: Dict[str, Any], objective: str) -> float:
        if objective == "sharpe":
            return metrics.get("sharpe_ratio", 0.0)
        elif objective == "return":
            return metrics.get("total_return_pct", 0.0)
        elif objective == "calmar":
            return metrics.get("calmar_ratio", 0.0)
        elif objective == "win_rate":
            return metrics.get("win_rate_pct", 0.0)
        return metrics.get("sharpe_ratio", 0.0)
