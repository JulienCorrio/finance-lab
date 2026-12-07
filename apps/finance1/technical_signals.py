"""Technical indicators and transparent confluence signals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


VWAP_WINDOW = 20


def add_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """Add daily indicators; the rolling VWAP is a 20-session daily-bar proxy."""
    if "close" not in data or data.empty:
        raise ValueError("Une série de prix de clôture est nécessaire.")
    missing = {"high", "low", "volume"} - set(data.columns)
    if missing:
        raise ValueError("Colonnes nécessaires aux indicateurs absentes : " + ", ".join(sorted(missing)))

    out = data.copy()
    close = pd.to_numeric(out["close"], errors="coerce").astype(float)
    high = pd.to_numeric(out["high"], errors="coerce").astype(float)
    low = pd.to_numeric(out["low"], errors="coerce").astype(float)
    volume = pd.to_numeric(out["volume"], errors="coerce").astype(float).where(lambda values: values >= 0)

    delta = close.diff()
    gains = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    losses = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gains.div(losses.where(losses != 0))
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.mask((losses == 0) & (gains > 0), 100.0)
    rsi = rsi.mask((losses == 0) & (gains == 0), 50.0)
    out["rsi"] = rsi

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()

    out["sma20"] = close.rolling(20).mean()
    out["sma50"] = close.rolling(50).mean()
    rolling_std = close.rolling(20).std(ddof=0)
    out["bb_upper"] = out["sma20"] + 2 * rolling_std
    out["bb_lower"] = out["sma20"] - 2 * rolling_std

    previous_close = close.shift()
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1, skipna=False)
    out["atr"] = true_range.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    typical_price = (high + low + close) / 3
    valid_volume = volume.where(volume > 0)
    volume_sum = valid_volume.rolling(VWAP_WINDOW, min_periods=VWAP_WINDOW).sum()
    price_volume_sum = (typical_price * valid_volume).rolling(
        VWAP_WINDOW, min_periods=VWAP_WINDOW
    ).sum()
    out["vwap"] = price_volume_sum.div(volume_sum.where(volume_sum > 0))

    high9 = high.rolling(9).max()
    low9 = low.rolling(9).min()
    high26 = high.rolling(26).max()
    low26 = low.rolling(26).min()
    out["tenkan"] = (high9 + low9) / 2
    out["kijun"] = (high26 + low26) / 2
    out["senkou_a"] = ((out["tenkan"] + out["kijun"]) / 2).shift(26)
    out["senkou_b"] = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)

    out["wma20"] = close.rolling(20).apply(
        lambda values: np.dot(values, np.arange(1, 21)) / 210, raw=True
    )
    out["wma50"] = close.rolling(50).apply(
        lambda values: np.dot(values, np.arange(1, 51)) / 1275, raw=True
    )
    out["vma20"] = volume.rolling(20, min_periods=20).mean()
    out["vma50"] = volume.rolling(50, min_periods=50).mean()

    daily_change = close.pct_change(fill_method=None)
    signal_inputs = pd.DataFrame(
        {
            "long_term_trend": close > out["sma50"],
            "momentum": out["rsi"] >= 50,
            "volume_confirmation": (volume > out["vma20"]) & (daily_change > 0),
        },
        index=out.index,
    )
    signal_available = pd.DataFrame(
        {
            "long_term_trend": close.notna() & out["sma50"].notna(),
            "momentum": out["rsi"].notna(),
            "volume_confirmation": volume.notna() & out["vma20"].notna() & daily_change.notna(),
        },
        index=out.index,
    ).all(axis=1)
    out["signal_score"] = signal_inputs.astype(int).sum(axis=1).astype(float)
    out.loc[~signal_available, "signal_score"] = np.nan
    out["signal"] = np.select(
        [~signal_available, out["signal_score"] == 3, out["signal_score"] == 0],
        ["Données insuffisantes", "Confluence haussière", "Confluence baissière"],
        default="Neutre",
    )
    return out


def signal_backtest(
    data: pd.DataFrame,
    horizon: int = 5,
    fee_bps: float = 10.0,
    validation_fraction: float = 0.30,
    annual_short_borrow_rate: float = 0.03,
) -> pd.DataFrame:
    """Evaluate non-overlapping signals with a chronological holdout.

    A signal is observed at the close on ``start``; entry and exit use the
    following close and the close ``horizon`` sessions after entry. Fees are
    round-trip basis points. Bearish trades also pay the annualized borrow
    rate prorated over the holding period. Reported p-values are nominal and
    are not adjusted for testing multiple signals, samples, or horizons.
    """
    if horizon < 1:
        raise ValueError("L'horizon de backtest doit être d'au moins une séance.")
    if not {"close", "signal_score"}.issubset(data.columns):
        raise ValueError("Les colonnes close et signal_score sont requises pour le backtest.")
    if not np.isfinite(fee_bps) or not 0 <= fee_bps <= 1000:
        raise ValueError("Les frais aller-retour doivent être compris entre 0 et 1 000 points de base.")
    if not np.isfinite(validation_fraction) or not 0.1 <= validation_fraction <= 0.5:
        raise ValueError("La part hors-échantillon doit être comprise entre 10 % et 50 %.")
    if not np.isfinite(annual_short_borrow_rate) or not 0 <= annual_short_borrow_rate <= 5:
        raise ValueError("Le coût annuel d'emprunt short doit être compris entre 0 % et 500 %.")

    close = pd.to_numeric(data["close"], errors="coerce").astype(float)
    score = pd.to_numeric(data["signal_score"], errors="coerce")
    split_at = int(len(data) * (1.0 - validation_fraction))
    fee = fee_bps / 10_000.0
    borrow_cost = annual_short_borrow_rate * horizon / 252.0
    samples: dict[tuple[str, str], list[tuple[float, float]]] = {}
    all_market_returns: list[float] = []

    # Observe the signal at start, enter at start+1, and exit at end+1.
    # Sampling one holding period at a time avoids overlapping outcomes.
    for start in range(0, max(0, len(data) - horizon - 1), horizon):
        entry_index = start + 1
        exit_index = start + horizon + 1
        entry, exit_ = close.iloc[entry_index], close.iloc[exit_index]
        if not np.isfinite(entry) or not np.isfinite(exit_) or entry <= 0:
            continue
        market_return = float(exit_ / entry - 1.0)
        all_market_returns.append(market_return)
        current_score = score.iloc[start]
        if not np.isfinite(current_score):
            continue
        if current_score == 3:
            label, direction = "Confluence haussière", 1.0
        elif current_score == 0:
            label, direction = "Confluence baissière", -1.0
        else:
            continue
        if exit_index <= split_at:
            sample = "Période ancienne"
        elif entry_index >= split_at:
            sample = "Hors-échantillon"
        else:
            continue
        borrowing_cost = borrow_cost if direction < 0 else 0.0
        strategy_return = market_return * direction - fee - borrowing_cost
        samples.setdefault((label, sample), []).append((strategy_return, market_return))

    rows: list[dict[str, float | int | str]] = []
    for (label, sample), values in sorted(samples.items()):
        strategy = np.asarray([item[0] for item in values], dtype=float)
        market = np.asarray([item[1] for item in values], dtype=float)
        active = strategy - market
        count = len(strategy)
        if count > 1 and float(np.ptp(active)) > 1e-12:
            standard_error = float(stats.sem(active))
            critical = float(stats.t.ppf(0.975, count - 1))
            ci_low = float(active.mean() - critical * standard_error)
            ci_high = float(active.mean() + critical * standard_error)
            p_value = float(stats.ttest_1samp(active, popmean=0.0).pvalue)
        else:
            ci_low = ci_high = p_value = np.nan
        rows.append({
            "Signal": label,
            "Échantillon": sample,
            "Occurrences": count,
            "Taux de réussite": float((strategy > 0).mean()),
            "Rendement moyen directionnel": float(strategy.mean()),
            "Rendement moyen du titre": float(market.mean()),
            "Buy-and-hold correspondant": float(market.mean()),
            "Surperformance moyenne": float(active.mean()),
            "IC 95 % bas": ci_low,
            "IC 95 % haut": ci_high,
            "p-value": p_value,
        })
    rows.append({
        "Signal": "Référence : buy-and-hold",
        "Échantillon": "Toutes les périodes non chevauchantes",
        "Occurrences": len(all_market_returns),
        "Taux de réussite": float((np.asarray(all_market_returns) > 0).mean()) if all_market_returns else np.nan,
        "Rendement moyen directionnel": float(np.mean(all_market_returns)) if all_market_returns else np.nan,
        "Rendement moyen du titre": float(np.mean(all_market_returns)) if all_market_returns else np.nan,
        "Buy-and-hold correspondant": float(np.mean(all_market_returns)) if all_market_returns else np.nan,
        "Surperformance moyenne": 0.0 if all_market_returns else np.nan,
        "IC 95 % bas": np.nan,
        "IC 95 % haut": np.nan,
        "p-value": np.nan,
    })
    return pd.DataFrame(rows).set_index(["Signal", "Échantillon"])
