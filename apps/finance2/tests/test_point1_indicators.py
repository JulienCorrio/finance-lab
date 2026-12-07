import numpy as np
import pandas as pd

from backend.indicators import INDICATORS_CATALOG, TechnicalAnalysisEngine


def test_indicator_engine_uses_technical_indicator_catalog():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=100, freq="D")
    close = 100.0 + np.cumsum(rng.normal(0.1, 1.0, size=len(dates)))
    frame = pd.DataFrame({
        "open": close - 0.5,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
        "volume": rng.integers(1000, 50000, size=len(dates)),
    }, index=dates)

    engine = TechnicalAnalysisEngine()
    rsi = engine.compute_indicator(frame, "rsi", {"period": 14})
    bands = engine.compute_indicator(frame, "bbands", {"period": 20, "std_dev": 2.0})
    sma = engine.compute_indicator(frame, "sma", {"period": 20})

    assert "rsi" in rsi and rsi["rsi"].dropna().between(0, 100).all()
    assert {"bb_high", "bb_low"}.issubset(bands.columns)
    assert sma["sma"].notna().sum() == len(frame) - 19
    assert INDICATORS_CATALOG
