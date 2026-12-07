"""
Strategy module defining:
1. FixedPortfolioStrategy: Static allocations with periodic rebalancing (daily, weekly, monthly, quarterly, yearly).
2. DynamicRuleStrategy: Rule-based tactical allocation based on technical criteria (RSI, Moving Averages, Bollinger, etc.)
   over an asset universe with dynamic selection, ranking, and position management.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
from .indicators import TechnicalAnalysisEngine


@dataclass
class CriterionRule:
    indicator: str                # e.g., 'rsi', 'sma', 'ema', 'bbands'
    output: str                   # e.g., 'rsi', 'ema', 'bb_low'
    params: Dict[str, Any]        # e.g., {'period': 14}
    operator: str                 # '<', '<=', '>', '>=', '==', 'crosses_above', 'crosses_below'
    threshold: Optional[float] = None
    target_indicator: Optional[str] = None
    target_output: Optional[str] = None
    target_params: Optional[Dict[str, Any]] = None


class BaseStrategy:
    def __init__(self, name: str):
        self.name = name

    def generate_target_weights(self, date: pd.Timestamp, context: Dict[str, Any]) -> Dict[str, float]:
        raise NotImplementedError


class FixedPortfolioStrategy(BaseStrategy):
    """
    Fixed allocation strategy with configurable rebalancing intervals.
    """
    def __init__(
        self,
        weights: Dict[str, float],
        rebalance_freq: str = "monthly",  # 'never', 'daily', 'weekly', 'monthly', 'quarterly', 'yearly'
        name: str = "Portefeuille Fixe"
    ):
        super().__init__(name)
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("La somme des pondérations doit être supérieure à 0.")
        # Normalize weights to sum to 1.0
        self.target_weights = {k.upper(): v / total for k, v in weights.items()}
        self.rebalance_freq = rebalance_freq.lower()
        self.last_rebalance_date = None

    def should_rebalance(self, current_date: pd.Timestamp, prev_date: Optional[pd.Timestamp]) -> bool:
        if self.rebalance_freq == "never":
            return prev_date is None
        if self.rebalance_freq == "daily":
            return True
        if prev_date is None:
            return True

        if self.rebalance_freq == "weekly":
            return current_date.isocalendar().week != prev_date.isocalendar().week
        elif self.rebalance_freq == "monthly":
            return current_date.month != prev_date.month
        elif self.rebalance_freq == "quarterly":
            return (current_date.month - 1) // 3 != (prev_date.month - 1) // 3
        elif self.rebalance_freq == "yearly":
            return current_date.year != prev_date.year
        return False


class DynamicRuleStrategy(BaseStrategy):
    """
    Dynamic tactical universe rotation strategy driven by technical criteria.
    - Universe of N assets
    - Entry rules (e.g. RSI < 35, Price > SMA 50)
    - Exit rules (e.g. RSI > 70, Price < EMA 20)
    - Stop-loss & take-profit protections
    - Ranking algorithm to select top K assets when multiple qualify
    """
    def __init__(
        self,
        universe: List[str],
        max_positions: int = 3,
        entry_rules: Optional[List[Dict[str, Any]]] = None,
        exit_rules: Optional[List[Dict[str, Any]]] = None,
        ranking_metric: str = "rsi_asc",     # 'rsi_asc' (survendu), 'rsi_desc' (momentum), 'roc_desc', 'equal'
        rebalance_freq: str = "daily",       # 'daily', 'weekly', 'monthly'
        stop_loss_pct: Optional[float] = None,   # e.g., 0.07 for 7% stop loss
        take_profit_pct: Optional[float] = None, # e.g., 0.20 for 20% take profit
        name: str = "Portefeuille Dynamique (Indicateurs Techniques)"
    ):
        super().__init__(name)
        self.universe = [t.upper().strip() for t in universe if t.strip()]
        self.max_positions = max(1, int(max_positions))
        self.entry_rules = [CriterionRule(**r) if isinstance(r, dict) else r for r in (entry_rules or [])]
        self.exit_rules = [CriterionRule(**r) if isinstance(r, dict) else r for r in (exit_rules or [])]
        self.ranking_metric = ranking_metric
        self.rebalance_freq = rebalance_freq.lower()
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct

        # Precomputed indicator cache: {ticker: {cache_key: DataFrame}}
        self._indicators_cache: Dict[str, Dict[str, pd.DataFrame]] = {}

    def preload_indicators(self, universe_data: Dict[str, pd.DataFrame]):
        """
        Precompute all required indicators across all universe tickers to make backtesting and solver ultra fast.
        """
        engine = TechnicalAnalysisEngine()
        self._indicators_cache = {ticker: {} for ticker in universe_data}

        all_rules = self.entry_rules + self.exit_rules
        for ticker, df in universe_data.items():
            if df.empty or len(df) < 10:
                continue

            for rule in all_rules:
                key = f"{rule.indicator}_{sorted(rule.params.items())}"
                if key not in self._indicators_cache[ticker]:
                    self._indicators_cache[ticker][key] = engine.compute_indicator(df, rule.indicator, rule.params)

                if rule.target_indicator:
                    target_params = rule.target_params or {}
                    t_key = f"{rule.target_indicator}_{sorted(target_params.items())}"
                    if t_key not in self._indicators_cache[ticker]:
                        self._indicators_cache[ticker][t_key] = engine.compute_indicator(df, rule.target_indicator, target_params)

            # Precompute ranking indicators if needed
            if "rsi" in self.ranking_metric:
                rsi_key = f"rsi_{[('period', 14)]}"
                if rsi_key not in self._indicators_cache[ticker]:
                    self._indicators_cache[ticker][rsi_key] = engine.compute_indicator(df, "rsi", {"period": 14})
            if "roc" in self.ranking_metric:
                roc_key = f"roc_{[('period', 12)]}"
                if roc_key not in self._indicators_cache[ticker]:
                    self._indicators_cache[ticker][roc_key] = engine.compute_indicator(df, "roc", {"period": 12})

    def evaluate_rule_on_date(self, ticker: str, rule: CriterionRule, date: pd.Timestamp, current_price: float) -> bool:
        """
        Evaluate if a single rule is satisfied for a ticker on a specific date.
        """
        ticker_cache = self._indicators_cache.get(ticker)
        if not ticker_cache:
            return False

        key = f"{rule.indicator}_{sorted(rule.params.items())}"
        ind_df = ticker_cache.get(key)
        if ind_df is None or date not in ind_df.index:
            return False

        val_left = ind_df.loc[date, rule.output] if rule.output in ind_df.columns else None
        if val_left is None or pd.isna(val_left):
            return False

        if rule.target_indicator:
            t_key = f"{rule.target_indicator}_{sorted((rule.target_params or {}).items())}"
            t_df = ticker_cache.get(t_key)
            if t_df is None or date not in t_df.index:
                return False
            val_right = t_df.loc[date, rule.target_output]
        elif rule.threshold is not None:
            val_right = rule.threshold
        else:
            val_right = current_price

        if pd.isna(val_right):
            return False

        op = rule.operator
        if op == "<":
            return val_left < val_right
        elif op == "<=":
            return val_left <= val_right
        elif op == ">":
            return val_left > val_right
        elif op == ">=":
            return val_left >= val_right
        elif op == "==":
            return abs(val_left - val_right) < 1e-5

        return False

    def should_exit(self, ticker: str, date: pd.Timestamp, current_price: float, entry_price: float) -> Tuple[bool, str]:
        """
        Check if an active position in 'ticker' should be exited (Stop Loss, Take Profit, or Exit Rules).
        """
        # 1. Stop Loss check
        if self.stop_loss_pct is not None and entry_price > 0:
            pct_change = (current_price - entry_price) / entry_price
            if pct_change <= -abs(self.stop_loss_pct):
                return True, f"Stop Loss ({pct_change*100:.1f}%)"

        # 2. Take Profit check
        if self.take_profit_pct is not None and entry_price > 0:
            pct_change = (current_price - entry_price) / entry_price
            if pct_change >= abs(self.take_profit_pct):
                return True, f"Take Profit (+{pct_change*100:.1f}%)"

        # 3. Exit Rules
        for rule in self.exit_rules:
            if self.evaluate_rule_on_date(ticker, rule, date, current_price):
                return True, f"Signal Sortie ({rule.indicator.upper()} {rule.operator} {rule.threshold or ''})"

        return False, ""

    def check_intraday_exit(
        self,
        open_price: float,
        high_price: float,
        low_price: float,
        entry_price: float
    ) -> Optional[Tuple[float, str]]:
        """Return a stop/target fill from the current OHLC bar, if triggered.

        When a bar opens beyond a level, fill at the open to model the gap. If
        both stop and target are touched in one bar and intraday ordering is
        unknown, take the conservative stop-first outcome.
        """
        if entry_price <= 0:
            return None
        if self.stop_loss_pct is not None:
            stop = entry_price * (1.0 - abs(self.stop_loss_pct))
            if open_price <= stop:
                return float(open_price), "Stop Loss (gap à l'ouverture)"
            if low_price <= stop:
                return float(stop), "Stop Loss (plus bas intrajournalier)"
        if self.take_profit_pct is not None:
            target = entry_price * (1.0 + abs(self.take_profit_pct))
            if open_price >= target:
                return float(open_price), "Take Profit (gap à l'ouverture)"
            if high_price >= target:
                return float(target), "Take Profit (plus haut intrajournalier)"
        return None

    def should_enter(self, ticker: str, date: pd.Timestamp, current_price: float) -> bool:
        """
        Check if a ticker satisfies all entry criteria.
        """
        if not self.entry_rules:
            return True
        for rule in self.entry_rules:
            if not self.evaluate_rule_on_date(ticker, rule, date, current_price):
                return False
        return True

    def get_ranking_score(self, ticker: str, date: pd.Timestamp) -> float:
        """
        Compute sorting score for candidate assets on a given date.
        """
        ticker_cache = self._indicators_cache.get(ticker, {})
        if "rsi" in self.ranking_metric:
            rsi_key = f"rsi_{[('period', 14)]}"
            rsi_df = ticker_cache.get(rsi_key)
            if rsi_df is not None and date in rsi_df.index:
                val = rsi_df.loc[date, "rsi"]
                if not pd.isna(val):
                    # For rsi_asc (lowest RSI first), return val (lower is better)
                    return float(val) if self.ranking_metric == "rsi_asc" else -float(val)
        elif "roc" in self.ranking_metric:
            roc_key = f"roc_{[('period', 12)]}"
            roc_df = ticker_cache.get(roc_key)
            if roc_df is not None and date in roc_df.index:
                val = roc_df.loc[date, "roc"]
                if not pd.isna(val):
                    return -float(val)  # Higher ROC is better (sort ascending on negative)

        return 0.0
