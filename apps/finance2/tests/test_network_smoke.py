import pytest
import pandas as pd

from backend.data_manager import DataManager


@pytest.mark.network
def test_yfinance_small_historical_request(tmp_path):
    manager = DataManager(cache_dir=str(tmp_path / "cache"))
    result = manager.fetch_ticker_data(
        "SPY", "2024-01-02", "2024-01-05", force_refresh=True, source="yfinance"
    )
    assert not result.empty
    assert result.index.max() < pd.Timestamp("2024-01-05")
