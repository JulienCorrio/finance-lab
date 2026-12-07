"""Look-Ahead Leak Detector for Strategy Validation.

Implements Zen's core validation principle:
Run the strategy as of date T against the full archive.
Run it again against an archive physically truncated at T.
Both outputs must be bit-for-bit identical. Any difference reveals look-ahead bias.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple
import pandas as pd


class LookAheadLeakError(RuntimeError):
    """Raised when a strategy or filter leaks future information."""


def check_leak_invariance(
    strategy_fn: Callable[[pd.DataFrame, str], Dict[str, Any]],
    full_dataset: pd.DataFrame,
    test_dates: List[str],
    date_col: str = "date",
) -> Dict[str, Any]:
    """Test whether strategy_fn outputs identical results when run on full data vs physically truncated data.

    Args:
        strategy_fn: A function taking (df, as_of_date) and returning a dict of decisions/rankings.
        full_dataset: Complete historical dataset.
        test_dates: Sample dates to evaluate.
        date_col: Name of the date column.

    Returns:
        Dict detailing passed status and any discrepancies found.
    """
    results: List[Dict[str, Any]] = []
    dataset = full_dataset.copy()
    dataset[date_col] = pd.to_datetime(dataset[date_col]).dt.date

    for dt_str in test_dates:
        t_date = pd.to_datetime(dt_str).date()

        # Run 1: Run against the full archive, passing T as parameter
        out_full = strategy_fn(dataset, dt_str)

        # Run 2: Physically truncate the archive at T
        truncated_data = dataset[dataset[date_col] <= t_date].copy()
        out_truncated = strategy_fn(truncated_data, dt_str)

        # Compare outputs
        is_identical = (out_full == out_truncated)
        diff = {} if is_identical else {"full": out_full, "truncated": out_truncated}

        results.append({
            "test_date": dt_str,
            "passed": is_identical,
            "discrepancy": diff,
        })

    all_passed = all(r["passed"] for r in results)
    return {
        "status": "PASSED" if all_passed else "FAILED",
        "all_passed": all_passed,
        "evaluations_count": len(test_dates),
        "details": results,
    }
