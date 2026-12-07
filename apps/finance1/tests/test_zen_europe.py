"""Test Suite for Zen Europe Infrastructure and Models."""
import pytest
from starlette.testclient import TestClient
import pandas as pd
import numpy as np

from zen_europe.universe import (
    resolve_european_ticker,
    find_stock_info,
    get_european_universe,
    BENCHMARKS,
)
from zen_europe.database import get_archive_stats, store_prices_df, get_point_in_time_prices
from zen_europe.leak_detector import check_leak_invariance
from zen_europe.brief import generate_morning_brief
from zen_europe.paper_portfolio import get_paper_portfolio_summary
from zen_europe.backtest import (
    get_european_v1_backtest_results,
    get_factor_attribution_details,
    get_monte_carlo_luck_test,
)
from zen_europe.case_studies import list_case_studies, get_case_study
from zen_europe.server import app
from zen_europe import server


def test_universe_and_tickers():
    assert resolve_european_ticker("ASML") == "ASML.AS"
    assert resolve_european_ticker("LVMH") == "MC.PA"
    assert resolve_european_ticker("SAP") == "SAP.DE"
    assert resolve_european_ticker("CAC40") == "^FCHI"
    assert resolve_european_ticker("STOXX600") == "^STOXX"

    stock = find_stock_info("ASML.AS")
    assert stock is not None
    assert stock.country == "Netherlands"
    assert stock.sector == "Technology"

    universe = get_european_universe()
    assert len(universe) >= 20
    assert "^STOXX" in BENCHMARKS


def test_leak_detector_invariant():
    """Verify that a causal strategy passes the look-ahead leak detector."""
    # Dummy data
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "symbol": ["ASML.AS"] * 10,
        "close": [600 + i * 2 for i in range(10)]
    })

    def causal_strategy(data: pd.DataFrame, as_of: str):
        # Only reads prices up to as_of
        sub = data[data["date"] <= pd.to_datetime(as_of).date()]
        if sub.empty:
            return {"signal": "HOLD"}
        last_price = float(sub.iloc[-1]["close"])
        return {"signal": "BUY" if last_price > 605 else "HOLD"}

    test_dates = ["2024-01-03", "2024-01-06", "2024-01-09"]
    result = check_leak_invariance(causal_strategy, df, test_dates)
    assert result["all_passed"] is True
    assert result["status"] == "PASSED"


def test_morning_brief_generation():
    brief = generate_morning_brief()
    assert brief.advancers > 0
    assert brief.decliners > 0
    assert len(brief.volume_spikes) > 0
    assert len(brief.thematic_items) > 0
    assert "STOXX Europe 600" in brief.benchmark_name


def test_paper_portfolio():
    summary = get_paper_portfolio_summary()
    assert summary["initial_capital"] == 100_000.0
    assert summary["current_nav"] > 0
    assert summary["holdings_count"] >= 10
    assert len(summary["recent_trades"]) >= 10
    assert "Technology" in summary["sector_allocation"]


def test_backtest_metrics():
    res = get_european_v1_backtest_results()
    assert np.isfinite(res.strategy_cagr)
    assert res.strategy_max_drawdown < 0
    assert np.isfinite(res.sharpe_ratio)
    assert res.data_status == "synthetic_simulation"
    assert len(res.time_series_data["dates"]) > 50

    factors = get_factor_attribution_details()
    assert factors == []

    luck = get_monte_carlo_luck_test()
    assert 0.0 <= luck["percentile"] <= 100.0
    assert luck["trials_count"] == 500
    assert "ne mesure ni la compétence" in luck["summary"]


def test_case_studies():
    cases = list_case_studies()
    assert len(cases) >= 3
    asml = get_case_study("asml")
    assert asml is not None
    assert asml.target_price == 920.0
    assert asml.ticker == "ASML.AS"


def test_api_server_routes():
    client = TestClient(app)
    routes_to_test = [
        "/",
        "/overview.html",
        "/monitor.html",
        "/backtest-v1.html",
        "/research.html",
        "/brief.html",
        "/cases.html",
        "/quant-lab.html",
        "/integrations.html",
        "/api/market/brief",
        "/api/market/monitor",
        "/api/portfolio/summary",
        "/api/backtest/run",
        "/api/screener",
        "/api/stock/ASML.AS",
        "/api/integrations/status",
    ]
    for r in routes_to_test:
        resp = client.get(r)
        assert resp.status_code == 200, f"Failed route {r}"


def test_github_integration_boundaries():
    client = TestClient(app)
    status = client.get("/api/integrations/status")
    assert status.status_code == 200
    assert {"finance_toolkit", "finrl", "wealthfolio"}.issubset(status.json())

    # The read-only connector is deliberately restricted to localhost.
    remote = client.get("/api/integrations/wealthfolio", params={"base_url": "https://example.com"})
    assert remote.status_code == 422

    invalid_horizon = client.post("/api/integrations/finance/monte-carlo", json={"years": 6})
    assert invalid_horizon.status_code == 422

    invalid_finrl_run = client.post(
        "/api/integrations/finrl/research",
        json={"symbols": ["ASML.AS", "SAP.DE"], "timesteps": 200},
    )
    assert invalid_finrl_run.status_code == 422


def test_quant_optimization_endpoints():
    client = TestClient(app)
    
    # Test SKFolio optimization
    sk_payload = {
        "tickers": ["ASML.AS", "MC.PA", "SAP.DE"],
        "engine": "skfolio",
        "method": "MeanRisk",
        "objective": "Maximiser le ratio rendement/risque",
        "risk_measure": "Variance",
        "max_asset_weight": 0.60
    }
    resp = client.post("/api/quant/optimize", json=sk_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["engine"] == "skfolio"
    assert "weights" in data
    assert len(data["weights"]) == 3
    assert "correlation_matrix" in data

    # Test Riskfolio-Lib optimization
    rf_payload = {
        "tickers": ["ASML.AS", "MC.PA", "SAP.DE"],
        "engine": "Riskfolio-Lib",
        "method": "hierarchical",
        "objective": "Minimiser le risque",
        "risk_measure": "Écart-type / variance (MV)",
        "hierarchy_model": "HRP",
        "max_asset_weight": 0.60
    }
    resp = client.post("/api/quant/optimize", json=rf_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["engine"] == "Riskfolio-Lib"
    assert "weights" in data
    assert len(data["weights"]) == 3


def test_quantstats_and_kronos_endpoints():
    client = TestClient(app)

    # Test QuantStats metrics
    qs_payload = {
        "symbol": "ASML.AS",
        "benchmark": "^STOXX",
        "period": "1y"
    }
    resp = client.post("/api/quant/quantstats", json=qs_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "metrics" in data
    assert "cagr" in data["metrics"]
    assert "monthly_returns" in data
    assert "benchmark_correlation" in data

    # Test Kronos forecast
    kronos_payload = {
        "symbol": "ASML.AS",
        "horizon": 30,
        "context_length": 120,
        "seed": 42,
        "sample_count": 10
    }
    resp = client.post("/api/quant/kronos", json=kronos_payload)
    assert resp.status_code == 200
    k_data = resp.json()
    assert k_data["symbol"] == "ASML.AS"
    assert "forecast" in k_data
    assert len(k_data["forecast"]["dates"]) == 30
    assert "csv_data" in k_data

    # Test Kronos CSV export endpoint
    csv_resp = client.get("/api/export/kronos-csv?ticker=ASML.AS&horizon=30")
    assert csv_resp.status_code == 200
    assert "Date,Open,High,Low,Close" in csv_resp.text

    # Test QuantStats CSV export endpoint
    qs_csv_resp = client.get("/api/export/quantstats-csv?ticker=ASML.AS")
    assert qs_csv_resp.status_code == 200
    assert "Section,Metric,Value" in qs_csv_resp.text

    # Test Full ZIP export endpoint
    zip_resp = client.get("/api/export/zip?ticker=ASML.AS")
    assert zip_resp.status_code == 200
    assert zip_resp.headers["content-type"] == "application/zip"
    assert len(zip_resp.content) > 500


def test_report_uses_requested_period_and_never_uses_an_old_file(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "STATIC_DIR", tmp_path)
    (tmp_path / "quantstats_report.html").write_text("Ancien rapport", encoding="utf-8")
    def current_report(symbol, benchmark_symbol, period, *, exact_symbol):
        assert (symbol, benchmark_symbol, period) == ("SAP.DE", "^STOXX", "1y")
        assert exact_symbol is False
        return {"html_report_content": ""}
    monkeypatch.setattr(server, "generate_full_quantstats_report", current_report)
    response = TestClient(app).get("/api/quant/quantstats/html", params={"symbol": "SAP.DE", "period": "1y"})
    assert response.status_code == 503
    assert "Ancien rapport" not in response.text


def test_custom_backtest_and_dcf():
    client = TestClient(app)

    # 1. Test Custom Backtest: Min Volatility & Dividends Non-Reinvested
    payload_min_vol = {
        "start_year": 2020,
        "optimization_profile": "min_volatility",
        "reinvest_dividends": False,
        "survivorship_mode": "survivorship_free",
        "monte_carlo_sims": 200,
    }
    resp = client.post("/api/backtest/custom", json=payload_min_vol)
    assert resp.status_code == 200
    data = resp.json()
    assert "metrics" in data
    assert "strategy_cagr" in data["metrics"]
    assert "monte_carlo" in data
    assert "fan_chart" in data["monte_carlo"]
    assert "p5" in data["monte_carlo"]["fan_chart"]
    assert "p95" in data["monte_carlo"]["fan_chart"]
    assert "survivorship_impact" in data
    ts = data["time_series_data"]
    assert len({len(ts[key]) for key in ("dates", "strategy", "benchmark", "cac40", "drawdown")}) == 1
    import quantstats as qs
    strategy_returns = pd.Series(ts["strategy"], index=pd.to_datetime(ts["dates"])).pct_change().dropna()
    quantstats_cagr = float(qs.stats.cagr(strategy_returns)) * 100
    assert abs(quantstats_cagr - data["metrics"]["strategy_cagr"]) < 0.02

    # 2. Test Custom Backtest: Max Return & Dividends Reinvested
    payload_max_ret = {
        "start_year": 2018,
        "optimization_profile": "max_return",
        "reinvest_dividends": True,
        "survivorship_mode": "with_survivorship_bias",
        "monte_carlo_sims": 200,
    }
    resp_ret = client.post("/api/backtest/custom", json=payload_max_ret)
    assert resp_ret.status_code == 200
    data_ret = resp_ret.json()
    assert data_ret["parameters"]["reinvest_dividends"] is True
    assert data_ret["survivorship_impact"]["spread_pct"] > 0

    # 3. Test Backtest CSV Export
    bt_csv_resp = client.get("/api/export/backtest-csv?start_year=2020&optimization_profile=min_volatility")
    assert bt_csv_resp.status_code == 200
    assert "Date,Strategy_Nav,Benchmark_Nav" in bt_csv_resp.text

    # 4. Test DCF Valuation with OAT 10Y
    dcf_payload = {
        "ticker": "MC.PA",
        "sovereign_ref": "OAT_10Y_FR",
        "fcf_million": 14800.0,
        "growth_rate": 0.08,
        "terminal_growth": 0.02,
    }
    resp_dcf = client.post("/api/quant/dcf", json=dcf_payload)
    assert resp_dcf.status_code == 200
    dcf_data = resp_dcf.json()
    assert "dcf" in dcf_data
    assert "reverse_dcf" in dcf_data
    assert "implied_growth_5y_pct" in dcf_data["reverse_dcf"]
    assert "verdict" in dcf_data
    assert "safety_margin_pct" in dcf_data["verdict"]

    # 5. Test Macro Rates endpoint
    rates_resp = client.get("/api/quant/macro-rates")
    assert rates_resp.status_code == 200
    rates_data = rates_resp.json()
    assert "OAT_10Y_FR" in rates_data["sovereign_benchmarks"]
    assert "BUND_10Y_DE" in rates_data["sovereign_benchmarks"]
