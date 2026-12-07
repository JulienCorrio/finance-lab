"""QuantStats reporting and daily portfolio-return preparation."""
from __future__ import annotations

import tempfile
from threading import Lock
from pathlib import Path

import numpy as np
import pandas as pd


def returns(prices: pd.Series) -> pd.Series:
    """Prepare a clean daily return series for QuantStats."""
    values = pd.to_numeric(prices, errors="coerce").astype(float)
    values = values.where(np.isfinite(values) & (values > 0))
    values = values[~values.index.duplicated(keep="last")].sort_index()
    result = values.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()
    result.name = prices.name or "Rendement"
    return result


def _normalize_local_dates(values_index: pd.Index) -> pd.DatetimeIndex:
    """Normalize each exchange timestamp to its local calendar date.

    Processing values one by one also handles object indexes containing
    timestamps from multiple time zones without converting their wall clock
    times through UTC.
    """
    if isinstance(values_index, pd.DatetimeIndex):
        index = values_index
        if index.tz is not None:
            index = index.tz_localize(None)
        return index.normalize()

    normalized = []
    for value in values_index:
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError, OverflowError):
            normalized.append(pd.NaT)
            continue
        if pd.isna(timestamp):
            normalized.append(pd.NaT)
            continue
        if timestamp.tz is not None:
            timestamp = timestamp.tz_localize(None)
        normalized.append(timestamp.normalize())
    return pd.DatetimeIndex(normalized)


def portfolio_returns(price_frames: dict[str, pd.Series], weights: dict[str, float]) -> pd.Series:
    """Build buy-and-hold returns; unlisted assets stay in cash until first priced."""
    if not price_frames or set(price_frames) != set(weights):
        raise ValueError("Chaque actif doit avoir un poids correspondant.")
    weight_values = np.asarray(list(weights.values()), dtype=float)
    if not np.isfinite(weight_values).all() or (weight_values < 0).any() or weight_values.sum() <= 0:
        raise ValueError("Les pondérations doivent être positives et leur somme supérieure à zéro.")
    normalized = {name: weight / float(weight_values.sum()) for name, weight in weights.items()}

    cleaned_prices: dict[str, pd.Series] = {}
    for name, series in price_frames.items():
        if normalized[name] == 0:
            continue
        values = pd.to_numeric(series, errors="coerce").astype(float)
        index = _normalize_local_dates(values.index)
        valid_index = ~index.isna()
        values = values.iloc[np.flatnonzero(valid_index)]
        index = index[valid_index]
        values.index = index
        values = values.where(np.isfinite(values) & (values > 0))
        values = values[~values.index.duplicated(keep="last")].sort_index().dropna()
        if values.empty:
            raise ValueError(f"Aucun cours valide n'est disponible pour {name}.")
        cleaned_prices[name] = values

    if not cleaned_prices:
        raise ValueError("Aucun actif avec un poids positif ne possède de cours valide.")

    prices = pd.concat(cleaned_prices, axis=1).sort_index()
    prices = prices.loc[prices.notna().any(axis=1)]
    if prices.empty:
        raise ValueError("Aucune date exploitable n'est disponible pour le portefeuille.")

    portfolio_values = pd.DataFrame(index=prices.index)
    cash_reserve = pd.Series(0.0, index=prices.index)
    for name, price_series in prices.items():
        first_date = price_series.first_valid_index()
        if first_date is None:
            continue
        initial_price = float(price_series.loc[first_date])
        allocation = normalized[name]
        shares = allocation / initial_price
        marked_prices = price_series.loc[first_date:].ffill()
        portfolio_values[name] = shares * marked_prices.reindex(prices.index).fillna(0.0)
        cash_reserve.loc[cash_reserve.index < first_date] += allocation

    wealth = portfolio_values.sum(axis=1) + cash_reserve
    if len(wealth) < 2 or not np.isfinite(wealth).all() or (wealth <= 0).any():
        raise ValueError("L'historique de valeur du portefeuille est insuffisant ou invalide.")
    result = wealth.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()
    if result.empty:
        raise ValueError("Aucun rendement de portefeuille n'a pu être calculé.")
    result.name = "Portefeuille buy-and-hold"
    return result


QUANTSTATS_PLOT_LOCK = Lock()


def quantstats_html_report(
    asset_returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    risk_free_rate: float = 0.0,
    title: str = "Rapport de performance",
    benchmark_title: str = "Indice de référence",
) -> str:
    """Generate a daily-return report; ``risk_free_rate`` is an annual decimal rate.

    QuantStats receives the annual rate together with ``periods_per_year=252`` and
    deannualizes it internally for the daily return calculations.
    """
    strategy = _clean_returns(asset_returns)
    if len(strategy) < 3:
        raise ValueError("QuantStats nécessite au moins trois rendements journaliers valides.")
    benchmark = _clean_returns(benchmark_returns) if benchmark_returns is not None else None
    if benchmark is not None and len(benchmark) < 3:
        benchmark = None
    if not np.isfinite(risk_free_rate) or risk_free_rate < -1:
        raise ValueError("Le taux sans risque annualisé est invalide.")

    try:
        import quantstats as qs
    except Exception as exc:
        raise RuntimeError(
            "QuantStats ne peut pas être chargé. Réinstallez les dépendances avec "
            "python -m pip install -r requirements.txt."
        ) from exc

    from matplotlib import pyplot as plt

    with QUANTSTATS_PLOT_LOCK, tempfile.TemporaryDirectory(prefix="local-quantstats-") as folder:
        report_path = Path(folder) / "rapport.html"
        try:
            qs.reports.html(
                returns=strategy,
                benchmark=benchmark,
                rf=float(risk_free_rate),  # QuantStats expects annualized rf when periods_per_year is set.
                title=title,
                output=str(report_path),
                compounded=True,
                periods_per_year=252,
                strategy_title=title,
                benchmark_title=benchmark_title,
            )
        finally:
            plt.close("all")
        if not report_path.is_file():
            raise RuntimeError("QuantStats n'a pas généré son rapport HTML.")
        return report_path.read_text(encoding="utf-8").replace('<body onload="save()">', '<body>')


def _clean_returns(values: pd.Series | None) -> pd.Series:
    if values is None:
        return pd.Series(dtype=float)
    result = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if not isinstance(result.index, pd.DatetimeIndex):
        result.index = pd.to_datetime(result.index, errors="coerce")
        result = result.loc[~result.index.isna()]
    result = result[~result.index.duplicated(keep="last")].sort_index()
    result.name = values.name or "Rendement"
    return result
