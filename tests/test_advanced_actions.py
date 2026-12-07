import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

import kronos_forecast
import secure_credentials
from data_pipeline import MarketDataPipeline, MarketRate, ProviderResult

ROOT = Path(__file__).resolve().parents[1]


def test_advanced_actions_on_independent_price_series(monkeypatch):
    dates = pd.bdate_range("2022-01-03", periods=280)
    days = np.arange(len(dates))

    def history(_self, symbol, *_args):
        phase = hashlib.sha256(symbol.encode()).digest()[0] % 11
        close = 100 + .05 * days + 4 * np.sin(days / 9 + phase) + np.cos(days / (5 + phase))
        return ProviderResult("Test", pd.DataFrame(
            {"open": close, "high": close * 1.01, "low": close * .99,
             "close": close, "volume": 8e5 + 2e4 * np.cos(days / 5)}, index=dates,
        ), "fixture")

    def forecast(prices, _predictor, horizon, **kwargs):
        frame = prices.tail(horizon).copy()
        frame.index = pd.bdate_range("2024-01-02", periods=horizon)
        frame.attrs["calendar_note"] = "Calendrier de test"
        return frame

    st.cache_data.clear()
    st.cache_resource.clear()
    monkeypatch.setattr(secure_credentials, "load_credentials", lambda *_args: {})
    monkeypatch.setattr(MarketDataPipeline, "history", history)
    monkeypatch.setattr(MarketDataPipeline, "fundamentals", lambda *_args: {"currency": "USD", "company": "Test"})
    monkeypatch.setattr(MarketDataPipeline, "financial_statements", lambda *_args: {})
    monkeypatch.setattr(MarketDataPipeline, "risk_free_rate", staticmethod(
        lambda currency: MarketRate(.02, currency, "Test", dates[-1])
    ))
    monkeypatch.setattr(kronos_forecast, "load_predictor", lambda: (object(), "test"))
    monkeypatch.setattr(kronos_forecast, "forecast_ohlcv", forecast)

    app = AppTest.from_file(str(ROOT / "apps" / "finance1" / "app.py"), default_timeout=90).run()
    assert not app.exception

    app.button(key="stock_report_button").click().run()
    assert "QuantStats" in app.session_state["stock_report"][1]

    app.text_input(key="portfolio_weights").set_value("nan, 0.35, 0.25")
    app.button(key="portfolio_report_button").click().run()
    assert any("poids doivent être finis" in item.value for item in app.error)
    app.text_input(key="portfolio_weights").set_value("0.40, 0.35, 0.25")
    app.button(key="portfolio_report_button").click().run()
    assert len(app.session_state["portfolio_analysis"]["weights"]) == 3

    app.slider(key="portfolio_frontier_points").set_value(3)
    app.button(key="portfolio_optimize_button").click().run()
    assert len(app.session_state["portfolio_engine_analysis"].weights) == 3

    app.button(key="kronos_run").click().run()
    assert app.session_state["kronos_result"]["symbol"] == "AAPL"
    assert not app.exception
