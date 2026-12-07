"""Execute one Finance Toolkit Monte Carlo job over standard input/output JSON."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    payload = json.load(sys.stdin)
    repository = Path(os.getenv("FINANCE_TOOLKIT_PATH", str(Path.home() / "Finance"))).expanduser()
    source = repository / "src"
    if not (source / "finance").is_dir():
        raise RuntimeError(f"Le package finance est absent sous {source}.")
    sys.path.insert(0, str(source))

    from finance.portfolio.simulation import geometric_brownian_motion

    prices = pd.Series(payload["prices"], dtype="float64")
    log_returns = np.log(prices).diff().dropna()
    drift = float(log_returns.mean() * 252)
    volatility = float(log_returns.std(ddof=1) * np.sqrt(252))
    years = int(payload["years"])
    frame = geometric_brownian_motion(
        float(prices.iloc[-1]),
        drift,
        volatility,
        years=years,
        steps=252 * years,
        paths=int(payload["paths"]),
        seed=int(payload["seed"]),
    )
    distribution = frame.to_numpy()
    percentiles = np.percentile(distribution, [5, 25, 50, 75, 95], axis=1).round(2)
    stride = max(1, len(frame.index) // 84)
    series = {
        "steps": [int(round(value * 252)) for value in frame.index[::stride]],
        "p5": percentiles[0, ::stride].tolist(),
        "p25": percentiles[1, ::stride].tolist(),
        "p50": percentiles[2, ::stride].tolist(),
        "p75": percentiles[3, ::stride].tolist(),
        "p95": percentiles[4, ::stride].tolist(),
    }
    if series["steps"][-1] != 252 * years:
        series["steps"].append(252 * years)
        for key, row in zip(("p5", "p25", "p50", "p75", "p95"), percentiles):
            series[key].append(float(row[-1]))
    result = {
        "method": "Finance Toolkit · mouvement brownien géométrique",
        "start_price": round(float(prices.iloc[-1]), 4),
        "annualized_drift_pct": round(drift * 100, 3),
        "annualized_volatility_pct": round(volatility * 100, 3),
        "years": years,
        "paths": int(payload["paths"]),
        "seed": int(payload["seed"]),
        "terminal_percentiles": {"p5": float(percentiles[0, -1]), "p25": float(percentiles[1, -1]), "p50": float(percentiles[2, -1]), "p75": float(percentiles[3, -1]), "p95": float(percentiles[4, -1])},
        "fan_chart": series,
    }
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
