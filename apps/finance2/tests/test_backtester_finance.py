import numpy as np
import pandas as pd
import pytest

from backend.backtester import Backtester
from backend.data_manager import DataManager
from backend.strategy import DynamicRuleStrategy, FixedPortfolioStrategy


def make_prices(values, dates=None, opens=None, highs=None, lows=None):
    if dates is None:
        dates = pd.date_range("2024-01-02", periods=len(values), freq="B")
    close = np.asarray(values, dtype=float)
    open_prices = np.asarray(opens if opens is not None else close, dtype=float)
    high = np.asarray(highs if highs is not None else np.maximum(open_prices, close) + 1, dtype=float)
    low = np.asarray(lows if lows is not None else np.minimum(open_prices, close) - 1, dtype=float)
    return pd.DataFrame({
        "open": open_prices,
        "high": high,
        "low": low,
        "close": close,
        "volume": 1000,
    }, index=dates)


def engine(tmp_path, commission=0.0):
    return Backtester(
        initial_capital=10_000,
        commission_pct=commission,
        slippage_pct=0.0,
        data_manager=DataManager(cache_dir=str(tmp_path / "cache")),
    )


def run_fixed(tmp_path, frame, commission=0.0):
    tester = engine(tmp_path, commission)
    return tester.run_fixed_backtest(
        strategy=FixedPortfolioStrategy({"MOCK": 1.0}, rebalance_freq="never"),
        universe_data={"MOCK": frame},
        start_date=frame.index[0].strftime("%Y-%m-%d"),
        end_date=(frame.index[-1] + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
    )


def test_buy_and_hold_return_matches_known_price_ratio(tmp_path):
    frame = make_prices([100, 108, 115, 125])
    result = run_fixed(tmp_path, frame)
    expected = frame["close"].iloc[-1] / frame["close"].iloc[0] - 1.0
    actual = result["equity"].iloc[-1] / 10_000 - 1.0
    assert actual == pytest.approx(expected)


def test_nonzero_entry_fees_reduce_buy_and_hold_return(tmp_path):
    frame = make_prices([100, 108, 115, 125])
    no_fee = run_fixed(tmp_path / "no_fee", frame, commission=0.0)
    with_fee = run_fixed(tmp_path / "with_fee", frame, commission=0.01)
    assert with_fee["equity"].iloc[-1] < no_fee["equity"].iloc[-1]


def test_closed_trade_pnl_includes_entry_and_exit_commissions(tmp_path):
    dates = pd.date_range("2024-01-02", periods=5, freq="B")
    frame = make_prices([100, 100, 110, 110, 110], dates=dates)
    strategy = DynamicRuleStrategy(universe=["MOCK"], max_positions=1)
    strategy.should_enter = lambda ticker, signal_date, price: signal_date == dates[0]
    strategy.should_exit = lambda ticker, signal_date, price, entry_price: (signal_date >= dates[2], "test exit")
    result = engine(tmp_path, commission=0.01).run_dynamic_backtest(
        strategy, {"MOCK": frame}, "2024-01-02", "2024-01-09"
    )
    sale = next(trade for trade in result["trades"] if trade["type"] == "VENTE")
    assert sale["pnl"] == pytest.approx(result["equity"].iloc[-1] - 10_000, abs=0.02)


def test_dynamic_signal_executes_next_bar_and_future_prices_do_not_change_past_decision(tmp_path):
    dates = pd.date_range("2024-01-02", periods=5, freq="B")
    original = make_prices([101, 102, 110, 120, 130], dates=dates)
    changed_future = make_prices([101, 102, 70, 150, 50], dates=dates)

    def execute(frame, folder):
        strategy = DynamicRuleStrategy(universe=["MOCK"], max_positions=1)
        strategy.should_enter = lambda ticker, signal_date, price: price > 100.5
        strategy.get_ranking_score = lambda ticker, signal_date: 0.0
        return engine(folder).run_dynamic_backtest(
            strategy,
            {"MOCK": frame},
            start_date="2024-01-02",
            end_date="2024-01-08",
        )

    first = execute(original, tmp_path / "first")
    second = execute(changed_future, tmp_path / "second")
    first_buy = next(trade for trade in first["trades"] if trade["type"] == "ACHAT")
    second_buy = next(trade for trade in second["trades"] if trade["type"] == "ACHAT")
    assert first_buy["date"] == "2024-01-03"
    assert second_buy["date"] == first_buy["date"]


def test_stop_loss_gap_fills_at_open_price(tmp_path):
    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    frame = make_prices(
        [100, 100, 82, 85], dates=dates,
        opens=[100, 100, 80, 84], highs=[101, 101, 83, 86], lows=[99, 99, 75, 83],
    )
    result = engine(tmp_path).run_dynamic_backtest(
        DynamicRuleStrategy(universe=["MOCK"], max_positions=1, stop_loss_pct=0.10),
        {"MOCK": frame},
        start_date="2024-01-02",
        end_date="2024-01-08",
    )
    exit_trade = next(trade for trade in result["trades"] if trade["type"] == "VENTE")
    assert exit_trade["date"] == "2024-01-04"
    assert exit_trade["price"] == 80.0
    assert "gap" in exit_trade["reason"]


def test_short_history_and_no_signal_produce_no_trades(tmp_path):
    frame = make_prices(np.linspace(100, 110, 12))
    strategy = DynamicRuleStrategy(
        universe=["MOCK"], max_positions=1,
        entry_rules=[{"indicator": "sma", "output": "sma", "params": {"period": 50}, "operator": ">", "threshold": 1.0}],
    )
    result = engine(tmp_path).run_dynamic_backtest(
        strategy, {"MOCK": frame}, "2024-01-02", "2024-01-19"
    )
    assert result["trades"] == []


def test_empty_or_all_nan_prices_fail_cleanly(tmp_path):
    tester = engine(tmp_path)
    strategy = FixedPortfolioStrategy({"MOCK": 1.0})
    with pytest.raises(ValueError, match="Aucune donnée"):
        tester.run_fixed_backtest(strategy, {}, "2024-01-02", "2024-01-10")

    frame = make_prices([np.nan, np.nan])
    with pytest.raises(ValueError, match="Aucune donnée"):
        run_fixed(tmp_path / "nan", frame)


def test_intraday_stop_uses_stop_level_when_not_gapped():
    strategy = DynamicRuleStrategy(universe=["MOCK"], stop_loss_pct=0.10)
    price, reason = strategy.check_intraday_exit(95, 101, 88, 100)
    assert price == pytest.approx(90.0)
    assert reason == "Stop Loss (plus bas intrajournalier)"
