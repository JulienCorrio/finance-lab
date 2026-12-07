import hashlib

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import analytics, server


PERIOD = {"start_date": "2021-01-01", "end_date": "2023-01-01"}
UNIVERSE = ["AAPL", "MSFT", "NVDA"]


def fixture_history(symbol, start, end):
    dates = pd.bdate_range(start, end, inclusive="left")
    days = np.arange(len(dates))
    phase = hashlib.sha256(symbol.encode()).digest()[0] % 11
    close = 80 + .045 * days + 6 * np.sin(days / 9 + phase) + 2 * np.cos(days / 4)
    return pd.DataFrame(
        {"open": close, "high": close * 1.01, "low": close * .99,
         "close": close, "volume": 8e5 + 2e4 * np.cos(days / 5)}, index=dates,
    )


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(server.data_manager, "fetch_ticker_data", fixture_history)
    monkeypatch.setattr(server, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(analytics, "REPORTS_DIR", tmp_path)
    return TestClient(server.app)


@pytest.mark.parametrize("endpoint", ["health", "universes", "indicators", "qbot/strategies/catalog"])
def test_catalogue_and_status(client, endpoint):
    response = client.get(f"/api/{endpoint}")
    assert response.status_code == 200 and response.json()


@pytest.mark.parametrize("mode", ["fixed", "dynamic"])
def test_simulation_and_report(client, mode):
    body = {"mode": mode, **PERIOD}
    if mode == "fixed":
        body["fixed_weights"] = {"AAPL": .6, "MSFT": .4}
    else:
        body.update(universe=UNIVERSE, entry_rules=[{
            "indicator": "rsi", "output": "rsi", "params": {"period": 14}, "operator": "<", "threshold": 35,
        }], exit_rules=[{"indicator": "rsi", "output": "rsi", "operator": ">", "threshold": 65}])
    response = client.post("/api/backtest/run", json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["metrics"]
    report = client.get(f"/api/report/{result['report_id']}")
    assert report.status_code == 200 and "<html" in report.text.lower()


@pytest.mark.parametrize(
    ("solver_type", "config"),
    [
        ("rsi_grid", {"rsi_periods": [14], "rsi_buy_thresholds": [35], "rsi_sell_thresholds": [65]}),
        ("ma_cross_grid", {"fast_periods": [5], "slow_periods": [20], "ma_type": "sma"}),
        ("macd_grid", {"fast_list": [8], "slow_list": [21], "signal_list": [7]}),
        ("bbands_grid", {"periods": [20], "std_devs": [2]}),
        ("momentum_roc_grid", {"roc_periods": [12], "roc_thresholds": [2]}),
        ("best_assets", {"criterion_type": "ma_cross", "criterion_params": {"fast_period": 5, "slow_period": 20}}),
    ],
)
def test_each_solver_family(client, solver_type, config):
    response = client.post("/api/solver/run", json={
        "solver_type": solver_type, "universe": UNIVERSE, "params_config": {**config, "max_positions_list": [2]},
        "objective": "return", **PERIOD,
    })
    assert response.status_code == 200, response.text
    result = response.json()["data"]
    assert result["solver_type"] == solver_type
    assert result["train_period"]["end"] == result["test_period"]["start"]
    assert result["objective"] == "return"


def test_screener(client):
    response = client.post("/api/qbot/screener", json={"tickers": [*UNIVERSE, "aapl"]})
    assert response.status_code == 200
    items = response.json()["data"]
    assert {row["ticker"] for row in items} == set(UNIVERSE)
    assert all(0 <= row["rsi"] <= 100 for row in items)


@pytest.mark.parametrize("allocation", ["equal", "risk_parity"])
def test_multifactor_allocations(client, allocation):
    response = client.post("/api/qbot/multifactor/run", json={
        "universe": UNIVERSE, "allocation_mode": allocation, "top_k": 2, **PERIOD,
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["metrics"] and result["report_id"]
    assert client.get(f"/api/report/{result['report_id']}").status_code == 200


@pytest.mark.parametrize("strategy", ["turtle_donchian", "dual_thrust", "risk_parity"])
def test_each_classic_qbot_strategy(client, strategy):
    response = client.post("/api/qbot/strategy/run", json={
        "strategy_id": strategy, "universe": UNIVERSE, **PERIOD,
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["metrics"] and result["report_id"]
    assert client.get(f"/api/report/{result['report_id']}").status_code == 200
