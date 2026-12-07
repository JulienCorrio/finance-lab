import pandas as pd
import pytest
from fastapi.testclient import TestClient

import asset_search
from asset_search import AssetChoice, search_assets
from zen_europe import server
from zen_europe.universe import resolve_european_ticker


@pytest.mark.parametrize(
    ("query", "symbol"),
    [
        ("  Air Liquide ", "AI.PA"),
        ("L’Oréal", "OR.PA"),
        ("hermes", "RMS.PA"),
        ("Schneider Electric", "SU.PA"),
        ("bnP parIbas", "BNP.PA"),
        ("FR0000121014", "MC.PA"),
        ("su.pa", "SU.PA"),
        ("^gspc", "^GSPC"),
    ],
)
def test_known_asset_and_qualified_symbols_work_without_yahoo(monkeypatch, query, symbol):
    def offline(*_args, **_kwargs):
        pytest.fail("Une cotation connue doit être résolue sans requête externe.")

    monkeypatch.setattr(asset_search.yf, "Search", offline)
    result = search_assets(query)
    assert result.automatic
    assert result.matches[0].symbol == symbol


def test_deduplicates_results_and_keeps_distinct_listings(monkeypatch):
    class Quotes:
        quotes = [
            {"symbol": "KO", "longname": "The Coca-Cola Company", "exchange": "NYSE", "quoteType": "EQUITY"},
            {"symbol": "KO", "longname": "The Coca-Cola Company", "quoteType": "EQUITY"},
            {"symbol": "CCC3.DE", "longname": "The Coca-Cola Company", "exchange": "Xetra", "quoteType": "EQUITY"},
            {"symbol": "KO-FUND", "longname": "Coca-Cola ETF", "quoteType": "ETF"},
            {"symbol": "FFAI", "longname": "Faraday Future Intelligent Electric Inc.", "quoteType": "EQUITY"},
        ]

    monkeypatch.setattr(asset_search.yf, "Search", lambda *args, **kwargs: Quotes())
    matches = search_assets("Coca-Cola")
    assert not matches.automatic
    assert [asset.symbol for asset in matches.matches] == ["KO", "CCC3.DE"]
    assert search_assets("ko").matches == (AssetChoice("KO", "The Coca-Cola Company", "NYSE"),)
    assert resolve_european_ticker("KO") == "KO"


def test_suggests_a_correction_without_automatically_analyzing_it(monkeypatch):
    class Empty:
        quotes = []

    monkeypatch.setattr(asset_search.yf, "Search", lambda *args, **kwargs: Empty())
    result = search_assets("Schneidr Electric")
    assert not result.automatic
    assert result.matches[0].symbol == "SU.PA"
    assert not search_assets("zqqxz inconnu").matches


def test_same_short_symbol_can_identify_different_companies(monkeypatch):
    class Quotes:
        quotes = [{"symbol": "AIR", "longname": "AAR Corp.", "exchange": "NYSE", "quoteType": "EQUITY"}]

    monkeypatch.setattr(asset_search.yf, "Search", lambda *args, **kwargs: Quotes())
    result = search_assets("AIR")
    assert not result.automatic
    assert [asset.symbol for asset in result.matches] == ["AIR.PA", "AIR"]


def test_portal_search_and_price_lookup_preserve_the_selected_listing(monkeypatch):
    def history(symbols, period, *, exact_symbols):
        assert symbols == ["ASML"]
        assert exact_symbols is True
        prices = pd.DataFrame({"ASML": [100.0, 110.0]}, index=pd.bdate_range("2024-01-02", periods=2))
        prices.attrs["data_status"] = "observed_market_data"
        return prices

    monkeypatch.setattr(server, "fetch_cleaned_prices", history)
    client = TestClient(server.app)
    result = client.get("/api/stocks/search", params={"q": "Hermès"}).json()
    assert result["matches"][0]["symbol"] == "RMS.PA"
    result = client.get("/api/stock/ASML", params={"exact": "true"}).json()
    assert result["symbol"] == "ASML"
    assert result["price"] == 110.0
    assert result["currency"] == ""


def test_unknown_dcf_listing_does_not_inherit_the_asml_presets():
    response = TestClient(server.app).post("/api/quant/dcf", json={"ticker": "ASML", "exact": True})
    assert response.status_code == 422
    assert "Aucun scénario DCF" in response.json()["detail"]
