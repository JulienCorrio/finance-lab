from types import SimpleNamespace

import pandas as pd

from backend.data_manager import DataManager


def test_alignment_is_timezone_naive_end_exclusive_and_never_backfills(tmp_path):
    dates = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    frame = pd.DataFrame({"close": [10.0, 11.0, 12.0, 13.0]}, index=dates)
    aligned = DataManager(cache_dir=str(tmp_path / "cache")).align_universe_close_prices(
        {"MOCK": frame}, "2024-01-01", "2024-01-04"
    )
    assert aligned.index.tz is None
    assert list(aligned["MOCK"]) == [10.0, 11.0, 12.0]
    assert aligned.index.max() < pd.Timestamp("2024-01-04")


def test_stooq_uses_exclusive_end_date(monkeypatch, tmp_path):
    csv = "Date,Open,High,Low,Close,Volume\n2024-01-01,10,11,9,10,100\n2024-01-02,11,12,10,11,100\n2024-01-03,12,13,11,12,100\n"
    monkeypatch.setattr("backend.data_manager.requests.get", lambda *args, **kwargs: SimpleNamespace(status_code=200, text=csv))
    manager = DataManager(cache_dir=str(tmp_path / "cache"))
    result = manager._fetch_from_stooq("MOCK", "2024-01-01", "2024-01-03")
    assert list(result.index.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-01-02"]


def test_cache_key_includes_provider_and_corrupt_cache_is_replaced(monkeypatch, tmp_path):
    manager = DataManager(cache_dir=str(tmp_path / "cache"))
    dates = pd.date_range("2020-01-01", periods=8, freq="D")
    frame = pd.DataFrame({"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0, "volume": 100}, index=dates)
    calls = []

    def fetch(*args, **kwargs):
        calls.append(True)
        return frame.copy()

    monkeypatch.setattr(manager, "_fetch_from_yfinance", fetch)
    monkeypatch.setattr(manager, "_fetch_from_stooq", lambda *args, **kwargs: pd.DataFrame())
    yahoo_path = manager._get_cache_path("MOCK", "2020-01-01", "2020-01-10", "yfinance")
    stooq_path = manager._get_cache_path("MOCK", "2020-01-01", "2020-01-10", "stooq")
    assert yahoo_path != stooq_path

    manager.fetch_ticker_data("MOCK", "2020-01-01", "2020-01-10", source="yfinance")
    with open(yahoo_path, "wb") as cache_file:
        cache_file.write(b"not a parquet file")
    result = manager.fetch_ticker_data("MOCK", "2020-01-01", "2020-01-10", source="yfinance")

    assert len(calls) == 2
    assert not result.empty
    assert result.attrs["source"] == "yfinance"
