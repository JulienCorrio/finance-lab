from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

import secure_credentials
from asset_search import AssetChoice, AssetSearchResult
from data_pipeline import DataUnavailableError, MarketDataPipeline, ProviderResult


ROOT = Path(__file__).resolve().parents[1]


def test_zen_archive_remains_available_without_market_prices(monkeypatch):
    def missing_history(*_args, **_kwargs):
        raise DataUnavailableError("Source de test hors ligne")

    st.cache_data.clear()
    monkeypatch.setattr(secure_credentials, "load_credentials", lambda *_args: {})
    monkeypatch.setattr(MarketDataPipeline, "history", missing_history)
    app = AppTest.from_file(str(ROOT / "app.py")).run()

    assert not app.exception
    assert any("Données indisponibles" in error.value for error in app.error)
    assert app.text_input(key="zen_repository_path")
    assert app.selectbox(key="zen_query_type")


def test_analysis_loads_with_a_fixed_price_series(monkeypatch):
    dates = pd.bdate_range("2022-01-03", periods=280)
    steps = np.arange(len(dates))
    close = 100 + 0.1 * steps + 4 * np.sin(steps / 10)
    prices = pd.DataFrame(
        {"open": close, "high": close * 1.01, "low": close * 0.99,
         "close": close, "volume": 1_000_000 + 2_000 * steps}, index=dates,
    )
    st.cache_data.clear()
    monkeypatch.setattr(secure_credentials, "load_credentials", lambda *_args: {})
    monkeypatch.setattr(MarketDataPipeline, "history", lambda *_args: ProviderResult("Test", prices, "fixture"))
    monkeypatch.setattr(MarketDataPipeline, "fundamentals", lambda *_args: {"currency": "USD", "company": "Test"})
    monkeypatch.setattr(MarketDataPipeline, "financial_statements", lambda *_args: {})
    monkeypatch.setattr(MarketDataPipeline, "risk_free_rate", staticmethod(lambda *_args: None))

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
    app.query_params["ticker"] = "MSFT"
    app.run()

    assert not app.exception
    assert any(tab.label == "Télécharger les données" for tab in app.tabs)
    assert app.session_state["ticker"] == "MSFT"
    assert app.text_input(key="portfolio_symbols").value == "MSFT, NVDA, AAPL"

    query = app.text_input(key="asset_query")
    query.set_value("   L’Oréal ")
    app.button(key="FormSubmitter:search_form-Rechercher").click().run()
    assert not app.exception
    assert app.session_state["ticker"] == "OR.PA"
    assert app.text_input(key="asset_query").value == "   L’Oréal "

    app.text_input(key="asset_query").set_value(" ")
    app.button(key="FormSubmitter:search_form-Rechercher").click().run()
    assert app.session_state["ticker"] == "OR.PA"
    assert any("Saisissez un nom" in item.value for item in app.warning)

    choices = (AssetChoice("AAPL", "Apple", "Nasdaq"), AssetChoice("APC.DE", "Apple", "Xetra"))
    monkeypatch.setattr("asset_search.search_assets", lambda *_args: AssetSearchResult(choices))
    app.text_input(key="asset_query").set_value("Apple")
    app.button(key="FormSubmitter:search_form-Rechercher").click().run()
    assert app.session_state["ticker"] == "OR.PA"
    app.selectbox(key="asset_pick").set_value(choices[1]).run()
    app.button(key="confirm_asset").click().run()
    assert not app.exception
    assert app.session_state["ticker"] == "APC.DE"
