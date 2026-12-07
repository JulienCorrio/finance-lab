import numpy as np
import pandas as pd
import pytest

from backend.indicators import INDICATORS_CATALOG, TechnicalAnalysisEngine
from portfolio_optimization import RISKFOLIO_HIERARCHICAL_MODELS, RISKFOLIO_METHODS, SKFOLIO_METHODS, run_portfolio_analysis


@pytest.fixture(scope="module")
def historical_prices():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2023-01-02", periods=320)
    close = 100.0 + np.cumsum(rng.normal(.12, 1.0, size=len(dates)))
    return pd.DataFrame({
        "open": close - .5, "high": close + 1, "low": close - 1, "close": close,
        "volume": rng.integers(10_000, 50_000, size=len(dates)),
    }, index=dates)


@pytest.mark.parametrize("name", INDICATORS_CATALOG)
def test_each_technical_indicator_returns_its_documented_columns(historical_prices, name):
    indicator = INDICATORS_CATALOG[name]
    params = {param["id"]: param["default"] for param in indicator["params"]}
    frame = TechnicalAnalysisEngine.compute_indicator(historical_prices, name, params)
    for output in indicator["outputs"]:
        values = frame[output["id"]].dropna()
        assert not values.empty
        assert np.isfinite(values).all()


portfolio_methods = (
    [("skfolio", method, "HRP") for method in SKFOLIO_METHODS.values()]
    + [("Riskfolio-Lib", method, "HRP") for method in RISKFOLIO_METHODS.values() if method != "hierarchical"]
    + [("Riskfolio-Lib", "hierarchical", method) for method in RISKFOLIO_HIERARCHICAL_MODELS.values()]
)


@pytest.mark.parametrize(("engine", "method", "hierarchy"), portfolio_methods)
def test_each_portfolio_engine_method(engine, method, hierarchy):
    rng = np.random.default_rng(33)
    samples = rng.normal(.0005, .012, size=(190, 5))
    samples[:, 1:] += .3 * samples[:, :1]
    frame = pd.DataFrame(samples, index=pd.bdate_range("2023-01-02", periods=len(samples)), columns=list("ABCDE"))
    result = run_portfolio_analysis(
        frame, engine=engine, method=method, hierarchy_model=hierarchy,
        objective="Minimiser le risque",
        risk_measure={
            "skfolio": "Variance",
            "Riskfolio-Lib": "CVaR / Expected Shortfall" if method == "owa" else "Écart-type / variance (MV)",
        }[engine],
        max_asset_weight=.60, annual_risk_free_rate=.01, frontier_points=0, wc_simulations=100,
    )
    assert result.weights.sum() == pytest.approx(1, abs=1e-4)
    assert np.isfinite(result.weights).all()
    assert (result.weights >= -1e-4).all() and (result.weights <= .6001).all()
    assert result.validation_start and result.validation_end
