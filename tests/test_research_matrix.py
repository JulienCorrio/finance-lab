import io
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from zen_europe import server
from zen_europe import quant_bridge


@pytest.fixture
def client(monkeypatch):
    def prices(symbols, *args, **kwargs):
        frame = pd.DataFrame(
            {symbol: [90, 92, 91, 94] for symbol in symbols},
            index=pd.bdate_range("2024-01-02", periods=4),
        )
        frame.attrs.update(data_status="observed_market_data", data_source="Test")
        return frame

    monkeypatch.setattr(server, "fetch_cleaned_prices", prices)
    return TestClient(server.app)


@pytest.mark.parametrize("page", [
    "index", "activity", "backtest-v1", "brief", "cases", "case-asml", "case-lvmh", "case-sap",
    "factsheet", "integrations", "methodology", "monitor", "overview", "quant-lab", "research",
])
def test_each_research_page(client, page):
    assert client.get(f"/{page}.html").status_code == 200


@pytest.mark.parametrize("endpoint", [
    "archive/stats", "portfolio/summary", "market/brief", "market/monitor", "backtest/factors",
    "backtest/luck-test", "screener", "quant/macro-rates", "quant/optimization-catalog", "integrations/status",
    "kronos/install",
])
def test_research_reads(client, endpoint):
    response = client.get(f"/api/{endpoint}")
    assert response.status_code == 200, response.text
    assert isinstance(response.json(), (dict, list))


@pytest.mark.parametrize(("path", "column"), [
    ("/api/export/backtest-csv", "Strategy_Nav"),
    ("/api/export/backtest-quantstats-csv", "Category,Metric,Strategy,Benchmark"),
])
def test_backtest_exports(client, path, column):
    response = client.get(path, params={"start_year": 2022})
    assert response.status_code == 200
    assert "attachment" in response.headers["content-disposition"]
    assert column in response.text


def test_full_zip_excludes_wrong_valuation_for_unknown_listing(client, monkeypatch):
    monkeypatch.setattr(quant_bridge, "fetch_cleaned_prices", lambda *args, **kwargs: pd.DataFrame({"TEST":[1, 2]}))
    monkeypatch.setattr(quant_bridge, "optimize_portfolio_bridge", lambda *_args: {"weights": {}})
    monkeypatch.setattr(quant_bridge, "generate_full_quantstats_report", lambda *args, **kwargs: {"metrics": {}})
    monkeypatch.setattr(quant_bridge, "run_kronos_forecast_bridge", lambda *args, **kwargs: {"csv_data": "Date,Close"})
    response = client.get("/api/export/zip", params={"ticker": "AAPL", "exact": True})
    assert response.status_code == 200
    with ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {
            "prices_AAPL.csv", "portfolio_allocation_skfolio.json", "quantstats_AAPL.json", "kronos_forecast_AAPL.csv",
        }


def test_optimizer_uses_the_selected_method_and_rejects_an_incompatible_risk(client, monkeypatch):
    tickers = ["ASML.AS", "MC.PA", "SAP.DE"]
    rng = np.random.default_rng(42)
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(.0005, .012, (130, 3)), axis=0),
        index=pd.bdate_range("2023-01-02", periods=130), columns=tickers,
    )
    monkeypatch.setattr(quant_bridge, "fetch_cleaned_prices", lambda *args, **kwargs: prices)
    body = {"tickers": tickers, "engine": "Riskfolio-Lib", "method": "owa", "objective": "Minimiser le risque"}
    response = client.post("/api/quant/optimize", json={**body, "risk_measure": "CVaR / Expected Shortfall"})
    assert response.status_code == 200, response.text
    assert response.json()["method_used"] == "owa"
    response = client.post("/api/quant/optimize", json={**body, "risk_measure": "Variance"})
    assert response.status_code == 422
    assert "incompatible" in response.json()["detail"]
