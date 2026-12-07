import numpy as np
import pandas as pd

from backend.data_manager import DataManager
from backend.solver import StrategySolver


class SyntheticDataManager:
    def __init__(self, cache_dir):
        self.aligner = DataManager(cache_dir=str(cache_dir))
        dates = pd.date_range("2020-01-01", "2022-01-01", freq="B", inclusive="left")
        phase = np.arange(len(dates), dtype=float) * (2.0 * np.pi / 30.0)
        close = 100.0 + 15.0 * np.sin(phase) + 0.01 * np.arange(len(dates))
        self.frame = pd.DataFrame({
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 10000,
        }, index=dates)

    def fetch_universe_data(self, tickers, start_date, end_date):
        sliced = self.frame.loc[(self.frame.index >= start_date) & (self.frame.index < end_date)]
        return {ticker: sliced.copy() for ticker in tickers}

    def fetch_ticker_data(self, ticker, start_date, end_date):
        return self.fetch_universe_data([ticker], start_date, end_date)[ticker]

    def align_universe_close_prices(self, universe_data, start_date, end_date=None):
        return self.aligner.align_universe_close_prices(universe_data, start_date, end_date)

    @staticmethod
    def annualization_periods(tickers):
        return 252


def test_solver_selects_on_train_and_reports_test_metrics(tmp_path):
    solver = StrategySolver(data_manager=SyntheticDataManager(tmp_path / "cache"))
    result = solver.run_multi_solver(
        strategy_type="rsi_grid",
        universe=["MOCK1", "MOCK2"],
        start_date="2020-01-01",
        end_date="2022-01-01",
        train_ratio=0.70,
        objective="sharpe",
        benchmark_ticker="SPY",
        params_config={
            "rsi_periods": [5],
            "rsi_buy_thresholds": [40.0],
            "rsi_sell_thresholds": [60.0],
            "max_positions_list": [2],
        },
    )

    assert result["total_tested"] == 1
    assert result["train_ratio"] == 0.70
    assert result["train_period"]["end"] == result["test_period"]["start"]
    assert result["best_combination"] is not None
    best = result["best_combination"]
    assert best["closed_trades"] >= solver.MINIMUM_CLOSED_TRADES
    assert "train_metrics" in best and "test_metrics" in best
    assert "validation" in best and "overfitting_warning" in best["validation"]
    assert best["train_metrics"]["total_return_pct"] != best["test_metrics"]["total_return_pct"]
