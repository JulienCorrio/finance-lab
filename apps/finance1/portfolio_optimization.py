"""Portfolio research workbench using skfolio and Riskfolio-Lib."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import warnings


class PortfolioOptimizationError(RuntimeError):
    """Raised when portfolio inputs or an optimizer cannot produce a valid result."""


OptimizerName = Literal["skfolio", "Riskfolio-Lib"]

OBJECTIVES: dict[str, str] = {
    "Minimiser le risque": "MINIMIZE_RISK",
    "Maximiser le rendement": "MAXIMIZE_RETURN",
    "Maximiser l'utilité": "MAXIMIZE_UTILITY",
    "Maximiser le ratio rendement/risque": "MAXIMIZE_RATIO",
}

SKFOLIO_METHODS: dict[str, str] = {
    "Moyenne-risque": "MeanRisk",
    "Parité de risque": "RiskBudgeting",
    "Parité hiérarchique (HRP)": "HierarchicalRiskParity",
    "Contribution égale au risque hiérarchique (HERC)": "HierarchicalEqualRiskContribution",
    "Diversification maximale": "MaximumDiversification",
    "CVaR robuste distributionnel": "DistributionallyRobustCVaR",
    "Décomposition de Schur": "SchurComplementary",
    "Pondération égale": "EqualWeighted",
    "Volatilité inverse": "InverseVolatility",
}

SKFOLIO_RISK_MEASURES: dict[str, str] = {
    "Variance": "VARIANCE",
    "Variance annualisée": "ANNUALIZED_VARIANCE",
    "Écart-type": "STANDARD_DEVIATION",
    "Écart-type annualisé": "ANNUALIZED_STANDARD_DEVIATION",
    "Semi-variance": "SEMI_VARIANCE",
    "Semi-variance annualisée": "ANNUALIZED_SEMI_VARIANCE",
    "Semi-déviation": "SEMI_DEVIATION",
    "Semi-déviation annualisée": "ANNUALIZED_SEMI_DEVIATION",
    "Écart absolu moyen": "MEAN_ABSOLUTE_DEVIATION",
    "CVaR / Expected Shortfall": "CVAR",
    "EVaR entropique": "EVAR",
    "Pire rendement observé": "WORST_REALIZATION",
    "Baisse maximale": "MAX_DRAWDOWN",
    "Baisse moyenne": "AVERAGE_DRAWDOWN",
    "CDaR": "CDAR",
    "EDaR entropique": "EDAR",
    "Premier moment inférieur": "FIRST_LOWER_PARTIAL_MOMENT",
    "Ulcer Index": "ULCER_INDEX",
    "Gini moyen": "GINI_MEAN_DIFFERENCE",
}

SKFOLIO_METHODS_WITH_RISK_MEASURE = {
    "MeanRisk", "RiskBudgeting", "HierarchicalRiskParity",
    "HierarchicalEqualRiskContribution",
}

RISKFOLIO_METHODS: dict[str, str] = {
    "Moyenne-risque classique": "classic",
    "Portefeuilles hiérarchiques": "hierarchical",
    "Parité de risque": "risk_parity",
    "Parité de risque relâchée": "relaxed_risk_parity",
    "Mesure de risque ordonnée (OWA)": "owa",
    "Moments d'ordre 1 à 4 (MVSK)": "mvsk",
    "Optimisation en pire cas": "worst_case",
}

RISKFOLIO_HIERARCHICAL_MODELS: dict[str, str] = {
    "HRP — parité hiérarchique": "HRP",
    "HERC — clustering avec parité de risque": "HERC",
    "HERC2 — pondération égale par cluster": "HERC2",
    "NCO — optimisation imbriquée": "NCO",
}

RISKFOLIO_RISK_MEASURES: dict[str, str] = {
    "Écart-type / variance (MV)": "MV",
    "Écart absolu moyen (MAD)": "MAD",
    "Semi-variance (MSV)": "MSV",
    "Premier moment inférieur (FLPM)": "FLPM",
    "Second moment inférieur (SLPM)": "SLPM",
    "CVaR / Expected Shortfall": "CVaR",
    "VaR relaxée (RLVaR)": "RLVaR",
    "Drawdown relaxé (RLDaR)": "RLDaR",
    "Tail Gini": "TG",
    "EVaR entropique": "EVaR",
    "Pire rendement observé (WR)": "WR",
    "Baisse maximale (MDD)": "MDD",
    "Baisse moyenne (ADD)": "ADD",
    "Baisse conditionnelle (CDaR)": "CDaR",
    "Baisse entropique (EDaR)": "EDaR",
    "Ulcer Index": "UCI",
    "Gini moyen (GMD)": "GMD",
    "Kurtosis (KT)": "KT",
    "Semi-kurtosis (SKT)": "SKT",
    "Moment pair d'ordre supérieur (EM)": "EM",
    "Moment semi-pair supérieur (ESM)": "ESM",
    "CVaR de plage (CVRG)": "CVRG",
    "Tail Gini de plage (TGRG)": "TGRG",
    "EVaR de plage (EVRG)": "EVRG",
    "RLVaR de plage (RVRG)": "RVRG",
    "Plage des rendements (RG)": "RG",
    "Volatilité (vol)": "vol",
    "Drawdown at Risk (DaR)": "DaR",
    "Drawdown relatif maximum (MDD_Rel)": "MDD_Rel",
    "Drawdown relatif moyen (ADD_Rel)": "ADD_Rel",
    "Drawdown relatif à risque (DaR_Rel)": "DaR_Rel",
    "Drawdown relatif conditionnel (CDaR_Rel)": "CDaR_Rel",
    "Drawdown relatif entropique (EDaR_Rel)": "EDaR_Rel",
    "Drawdown relatif relaxé (RLDaR_Rel)": "RLDaR_Rel",
    "Ulcer Index relatif (UCI_Rel)": "UCI_Rel",
}

RISKFOLIO_METHODS_WITH_RISK_MEASURE = {"classic", "hierarchical", "risk_parity", "owa"}
RISKFOLIO_OWA_RISK_MEASURES = {
    label: code for label, code in RISKFOLIO_RISK_MEASURES.items()
    if code in {"CVaR", "TG", "WR", "GMD", "CVRG", "TGRG", "RG"}
}

# Riskfolio-Lib 7.4.0 exposes VaR in its risk taxonomy, but the classic
# optimization dispatcher does not create a VaR expression for that code.
RISKFOLIO_OPTIMIZABLE_RISK_MEASURES = {
    label: code for label, code in RISKFOLIO_RISK_MEASURES.items()
    if code not in {"VaR", "vol", "DaR", "MDD_Rel", "ADD_Rel", "DaR_Rel", "CDaR_Rel", "EDaR_Rel", "RLDaR_Rel", "UCI_Rel"}
}
RISKFOLIO_HIERARCHICAL_RISK_MEASURES = {
    label: code for label, code in RISKFOLIO_RISK_MEASURES.items()
    if code not in {"VaR", "equal"}
}
RISKFOLIO_RISK_PARITY_MEASURES = {
    label: code for label, code in RISKFOLIO_OPTIMIZABLE_RISK_MEASURES.items()
    if code not in {"WR", "MDD", "ADD", "RG"}
}

RISKFOLIO_MEAN_METHODS: dict[str, str] = {
    "Historique": "hist",
    "Moyenne mobile exponentielle (ajustée)": "ewma1",
    "Moyenne mobile exponentielle (récursive)": "ewma2",
    "James–Stein": "JS",
    "Bayes–Stein": "BS",
    "BOP": "BOP",
}

RISKFOLIO_COV_METHODS: dict[str, str] = {
    "Historique": "hist",
    "Moyenne mobile exponentielle (ajustée)": "ewma1",
    "Moyenne mobile exponentielle (récursive)": "ewma2",
    "Ledoit–Wolf": "ledoit",
    "Oracle shrinkage (OAS)": "oas",
    "Covariance shrinkée": "shrunk",
    "Graphical Lasso": "gl",
    "j-LoGo": "jlogo",
    "Dénoyage fixe": "fixed",
    "Dénoyage spectral": "spectral",
    "Dénoyage shrinkage": "shrink",
    "Gerber 1": "gerber1",
    "Gerber 2": "gerber2",
}


@dataclass
class PortfolioAnalysis:
    """Complete result package for one optimizer run and a chronological holdout."""

    engine: str
    method: str
    objective: str
    risk_measure: str
    weights: pd.Series
    asset_returns: pd.DataFrame
    full_returns: pd.Series
    validation_weights: pd.Series | None
    validation_returns: pd.Series | None
    full_metrics: pd.Series | None = None
    validation_metrics: pd.Series | None = None
    full_portfolio: Any | None = None
    validation_portfolio: Any | None = None
    riskfolio_portfolio: Any | None = None
    frontier: pd.DataFrame | None = None
    frontier_weights: pd.DataFrame | None = None
    riskfolio_returns: pd.DataFrame | None = None
    riskfolio_measure: str | None = None
    frontier_note: str | None = None
    engine_notes: list[str] | None = None
    fit_start: str = ""
    fit_end: str = ""
    validation_start: str = ""
    validation_end: str = ""


def _validated_returns(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.shape[1] < 2:
        raise PortfolioOptimizationError("L'optimisation exige au moins deux actions.")
    if frame.shape[1] > 30:
        raise PortfolioOptimizationError("Limitez l'univers à 30 actions pour conserver une optimisation stable.")
    clean = frame.copy()
    clean.columns = [str(column).strip().upper() for column in clean.columns]
    if clean.columns.has_duplicates:
        raise PortfolioOptimizationError("Chaque ticker doit apparaître une seule fois.")
    if not isinstance(clean.index, pd.DatetimeIndex):
        clean.index = pd.to_datetime(clean.index, errors="coerce", utc=True)
    if isinstance(clean.index, pd.DatetimeIndex) and clean.index.tz is not None:
        clean.index = clean.index.tz_localize(None)
    clean = clean.loc[~clean.index.isna()]
    clean = clean.loc[~clean.index.duplicated(keep="last")].sort_index()
    clean = clean.apply(pd.to_numeric, errors="coerce")
    clean = clean.replace([np.inf, -np.inf], np.nan).dropna(how="all")
    counts = clean.count()
    variable = clean.nunique(dropna=True) > 1
    variable_counts = counts.loc[variable]
    if variable_counts.empty:
        raise PortfolioOptimizationError("Aucune série de rendements variable n'est disponible.")

    excluded_constant = [str(column) for column in clean.columns[~variable]]
    coverage_counts = {str(column): int(counts[column]) for column in clean.columns[variable]}
    clean = clean.loc[:, variable].dropna(how="any")
    if clean.shape[1] < 2:
        details = []
        if excluded_constant:
            details.append("rendements constants : " + ", ".join(excluded_constant))
        suffix = " (" + "; ".join(details) + ")" if details else ""
        raise PortfolioOptimizationError(
            "Moins de deux actions ont des rendements variables après le contrôle de couverture" + suffix + "."
        )
    if len(clean) < 60:
        detail = ", ".join(f"{name}: {count} observations" for name, count in coverage_counts.items())
        raise PortfolioOptimizationError(
            f"Les séries sélectionnées ne partagent que {len(clean)} séances. "
            "Le solveur exige au moins 60 séances communes ; retirez ou remplacez les séries récentes. "
            f"Couverture reçue : {detail}."
        )
    clean = clean.astype(float)
    notes = []
    if excluded_constant:
        notes.append("Actions exclues car leurs rendements sont constants : " + ", ".join(excluded_constant) + ".")
    clean.attrs["coverage_counts"] = coverage_counts
    clean.attrs["common_observations"] = int(len(clean))
    clean.attrs["data_quality_notes"] = notes
    return clean


def _daily_rate(annual_rate: float) -> float:
    if not np.isfinite(annual_rate) or annual_rate <= -1:
        raise PortfolioOptimizationError("Le taux sans risque annuel est invalide.")
    return float((1.0 + annual_rate) ** (1.0 / 252.0) - 1.0)


def _weights_from_array(values: Any, columns: pd.Index, max_weight: float, allow_short: bool) -> pd.Series:
    weights = pd.Series(np.asarray(values, dtype=float).reshape(-1), index=columns, name="Poids")
    if len(weights) != len(columns) or not np.isfinite(weights).all():
        raise PortfolioOptimizationError("L'optimiseur a renvoyé des pondérations invalides.")
    if not allow_short:
        weights = weights.clip(lower=0.0)
    total = float(weights.sum())
    if abs(total) < 1e-10:
        raise PortfolioOptimizationError("Les poids calculés ne permettent pas de former un portefeuille entièrement investi.")
    weights /= total
    if float(weights.abs().max()) > max_weight + 0.01:
        raise PortfolioOptimizationError("La solution dépasse le plafond de poids demandé.")
    return weights.sort_values(ascending=False)


def _skfolio_components() -> tuple[Any, Any, Any]:
    try:
        from skfolio import RiskMeasure
        from skfolio.optimization import (
            DistributionallyRobustCVaR,
            EqualWeighted,
            HierarchicalEqualRiskContribution,
            HierarchicalRiskParity,
            InverseVolatility,
            MaximumDiversification,
            MeanRisk,
            ObjectiveFunction,
            RiskBudgeting,
            SchurComplementary,
        )
    except ImportError as exc:
        raise PortfolioOptimizationError("skfolio n'est pas installé dans l'environnement du projet.") from exc
    return RiskMeasure, ObjectiveFunction, {
        "MeanRisk": MeanRisk,
        "RiskBudgeting": RiskBudgeting,
        "HierarchicalRiskParity": HierarchicalRiskParity,
        "HierarchicalEqualRiskContribution": HierarchicalEqualRiskContribution,
        "MaximumDiversification": MaximumDiversification,
        "DistributionallyRobustCVaR": DistributionallyRobustCVaR,
        "SchurComplementary": SchurComplementary,
        "EqualWeighted": EqualWeighted,
        "InverseVolatility": InverseVolatility,
    }


def _build_skfolio_model(
    *,
    method: str,
    risk_measure: str,
    objective: str,
    risk_aversion: float,
    max_asset_weight: float,
    allow_short: bool,
    risk_free_rate_daily: float,
    transaction_cost_bps: float,
    annual_management_fee: float,
    confidence: float,
    robustness_radius: float,
    schur_gamma: float,
    schur_keep_monotonic: bool,
) -> Any:
    risk_enum, objective_enum, classes = _skfolio_components()
    selected_class = classes[method]
    transaction_cost = max(0.0, float(transaction_cost_bps)) / 10000.0
    management_fee_daily = max(0.0, float(annual_management_fee)) / 252.0
    min_weight = -max_asset_weight if allow_short else 0.0
    portfolio_params = {
        "risk_free_rate": risk_free_rate_daily,
        "annualization_factor": 252,
        "compounded": True,
        "cvar_beta": confidence,
        "cdar_beta": confidence,
        "evar_beta": confidence,
        "edar_beta": confidence,
    }

    if method == "MeanRisk":
        risk_value = getattr(risk_enum, SKFOLIO_RISK_MEASURES[risk_measure])
        objective_value = getattr(objective_enum, OBJECTIVES[objective])
        return selected_class(
            objective_function=objective_value,
            risk_measure=risk_value,
            risk_aversion=float(risk_aversion),
            min_weights=min_weight,
            max_weights=float(max_asset_weight),
            risk_free_rate=risk_free_rate_daily,
            transaction_costs=transaction_cost,
            management_fees=management_fee_daily,
            cvar_beta=confidence,
            evar_beta=confidence,
            cdar_beta=confidence,
            edar_beta=confidence,
            portfolio_params=portfolio_params,
        )

    if method == "RiskBudgeting":
        risk_value = getattr(risk_enum, SKFOLIO_RISK_MEASURES[risk_measure])
        return selected_class(
            risk_measure=risk_value,
            min_weights=min_weight,
            max_weights=float(max_asset_weight),
            risk_free_rate=risk_free_rate_daily,
            transaction_costs=transaction_cost,
            management_fees=management_fee_daily,
            cvar_beta=confidence,
            evar_beta=confidence,
            cdar_beta=confidence,
            edar_beta=confidence,
            portfolio_params=portfolio_params,
        )

    if method in {"HierarchicalRiskParity", "HierarchicalEqualRiskContribution"}:
        risk_value = getattr(risk_enum, SKFOLIO_RISK_MEASURES[risk_measure])
        return selected_class(
            risk_measure=risk_value,
            min_weights=min_weight,
            max_weights=float(max_asset_weight),
            transaction_costs=transaction_cost,
            management_fees=management_fee_daily,
            portfolio_params=portfolio_params,
        )

    if method == "SchurComplementary":
        return selected_class(
            min_weights=min_weight,
            max_weights=float(max_asset_weight),
            transaction_costs=transaction_cost,
            management_fees=management_fee_daily,
            gamma=float(schur_gamma),
            keep_monotonic=bool(schur_keep_monotonic),
            portfolio_params=portfolio_params,
        )

    if method == "MaximumDiversification":
        return selected_class(
            min_weights=min_weight, max_weights=float(max_asset_weight),
            risk_free_rate=risk_free_rate_daily, transaction_costs=transaction_cost,
            management_fees=management_fee_daily, portfolio_params=portfolio_params,
        )

    if method == "DistributionallyRobustCVaR":
        return selected_class(
            risk_aversion=float(risk_aversion), cvar_beta=confidence,
            wasserstein_ball_radius=float(robustness_radius),
            min_weights=min_weight, max_weights=float(max_asset_weight),
            risk_free_rate=risk_free_rate_daily, portfolio_params=portfolio_params,
        )

    return selected_class(
        portfolio_params=portfolio_params,
        previous_weights=None,
    )


def _riskfolio_components() -> Any:
    try:
        import riskfolio as rp
    except ImportError as exc:
        raise PortfolioOptimizationError("Riskfolio-Lib n'est pas installé dans l'environnement du projet.") from exc
    return rp


def _riskfolio_fit(
    frame: pd.DataFrame,
    *,
    method: str,
    objective: str,
    risk_measure: str,
    max_asset_weight: float,
    risk_free_rate_daily: float,
    risk_aversion: float,
    confidence: float,
    mean_estimator: str,
    covariance_estimator: str,
    hierarchy_model: str,
    codependence: str,
    linkage: str,
    opt_k_method: str,
    cluster_count: int | None,
    max_clusters: int,
    bins_info: str | int,
    alpha_tail: float,
    gerber_threshold: float,
    leaf_order: bool,
    relaxed_version: str,
    wc_mean_set: str,
    wc_covariance_set: str,
    wc_box_method: str,
    wc_ellipsoid_method: str,
    wc_significance: float,
    wc_simulations: int,
    wc_window: int,
    wc_diagonal_covariance: bool,
    wc_mean_deviation: float,
    wc_covariance_deviation: float,
    wc_mean_distance: str,
    wc_covariance_distance: str,
    wc_seed: int,
    mvsk_aversion: tuple[float, float, float],
    mvsk_solver: str,
) -> tuple[pd.Series, Any | None]:
    rp = _riskfolio_components()
    measure = RISKFOLIO_RISK_MEASURES[risk_measure]
    objective_map = {
        "Minimiser le risque": "MinRisk",
        "Maximiser le rendement": "MaxRet",
        "Maximiser l'utilité": "Utility",
        "Maximiser le ratio rendement/risque": "Sharpe",
    }
    selected_objective = objective_map[objective]

    portfolio = rp.Portfolio(returns=frame)
    portfolio.sht = False
    portfolio.lowerlng = 0.0
    portfolio.upperlng = float(max_asset_weight)
    portfolio.alpha = max(0.001, min(0.5, 1.0 - confidence))
    kurtosis_measure = method == "mvsk" or measure in {"KT", "SKT", "EM", "ESM"}
    portfolio.assets_stats(
        method_mu=mean_estimator,
        method_cov=covariance_estimator,
        method_kurt="hist" if kurtosis_measure else None,
    )

    if method == "classic":
        raw = portfolio.optimization(
            model="Classic",
            rm=measure,
            obj=selected_objective,
            rf=risk_free_rate_daily,
            l=float(risk_aversion),
            hist=True,
        )
    elif method == "hierarchical":
        hierarchical = rp.HCPortfolio(returns=frame)
        hierarchical.w_min = 0.0
        hierarchical.w_max = float(max_asset_weight)
        raw = hierarchical.optimization(
            model=hierarchy_model,
            codependence=codependence,
            obj=selected_objective,
            rm=measure,
            rf=risk_free_rate_daily,
            l=float(risk_aversion),
            method_mu=mean_estimator,
            method_cov=covariance_estimator,
            linkage=linkage,
            opt_k_method=opt_k_method,
            k=cluster_count,
            max_k=min(int(max_clusters), frame.shape[1]),
            bins_info=bins_info,
            alpha_tail=float(alpha_tail),
            gs_threshold=float(gerber_threshold),
            leaf_order=bool(leaf_order),
        )
    elif method == "risk_parity":
        raw = portfolio.rp_optimization(
            model="Classic",
            rm=measure,
            rf=risk_free_rate_daily,
            hist=True,
        )
    elif method == "relaxed_risk_parity":
        raw = portfolio.rrp_optimization(
            model="Classic",
            version=relaxed_version,
            l=float(risk_aversion),
            hist=True,
        )
    elif method == "owa":
        alpha = max(0.001, min(0.5, 1.0 - confidence))
        owa_builders = {
            "CVaR": lambda: rp.owa_cvar(len(frame), alpha=alpha),
            "TG": lambda: rp.owa_tg(len(frame), alpha=alpha),
            "WR": lambda: rp.owa_wr(len(frame)),
            "GMD": lambda: rp.owa_gmd(len(frame)),
            "CVRG": lambda: rp.owa_cvrg(len(frame), alpha=alpha),
            "TGRG": lambda: rp.owa_tgrg(len(frame), alpha=alpha),
            "RG": lambda: rp.owa_rg(len(frame)),
        }
        if measure not in owa_builders:
            raise PortfolioOptimizationError("La mesure choisie n'est pas disponible pour l'optimisation OWA.")
        raw = portfolio.owa_optimization(
            obj=selected_objective,
            owa_w=owa_builders[measure](),
            rf=risk_free_rate_daily,
            l=float(risk_aversion),
        )
    elif method == "mvsk":
        raw = portfolio.mvsk_optimization(
            model="Classic",
            obj=selected_objective,
            rf=risk_free_rate_daily,
            l=[float(value) for value in mvsk_aversion],
            solvers=[mvsk_solver],
        )
    elif method == "worst_case":
        portfolio.wc_stats(
            box=wc_box_method,
            ellip=wc_ellipsoid_method,
            q=float(wc_significance),
            n_sim=int(wc_simulations),
            window=int(wc_window),
            diag=bool(wc_diagonal_covariance),
            dmu=float(wc_mean_deviation),
            dcov=float(wc_covariance_deviation),
            method_k_mu=wc_mean_distance,
            method_k_sigma=wc_covariance_distance,
            seed=int(wc_seed),
        )
        raw = portfolio.wc_optimization(
            obj=selected_objective,
            rf=risk_free_rate_daily,
            l=float(risk_aversion),
            Umu=None if wc_mean_set == "none" else wc_mean_set,
            Ucov=None if wc_covariance_set == "none" else wc_covariance_set,
        )
    else:
        raise PortfolioOptimizationError(f"Méthode Riskfolio-Lib inconnue : {method}.")

    if raw is None or getattr(raw, "empty", False):
        raise PortfolioOptimizationError("Riskfolio-Lib n'a pas trouvé de solution faisable.")
    values = raw.iloc[:, 0].reindex(frame.columns).to_numpy(dtype=float) if isinstance(raw, pd.DataFrame) else np.asarray(raw, dtype=float)
    weights = _weights_from_array(values, frame.columns, max_asset_weight, allow_short=False)
    return weights, portfolio


def _frontier_metrics(frame: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for label, row in weights.iterrows():
        series = frame[row.index].dot(row.astype(float))
        annual_return = float((1.0 + series).prod() ** (252.0 / max(len(series), 1)) - 1.0)
        annual_volatility = float(series.std(ddof=1) * np.sqrt(252.0))
        rows.append({
            "Portefeuille": str(label),
            "Rendement annualisé": annual_return,
            "Volatilité annualisée": annual_volatility,
            "Sharpe historique": annual_return / annual_volatility if annual_volatility > 1e-12 else np.nan,
        })
    return pd.DataFrame(rows).set_index("Portefeuille")


def _portfolio_return_series(portfolio: Any, name: str) -> pd.Series:
    """Normalize SKfolio's portfolio return container to a named Series."""
    values = portfolio.returns_df
    if isinstance(values, pd.DataFrame):
        if values.shape[1] == 0:
            raise PortfolioOptimizationError("SKfolio n'a renvoyé aucune observation de rendement.")
        series = values.iloc[:, 0].copy()
    else:
        series = pd.Series(values).copy()
    series = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    series.name = name
    return series


def _skfolio_frontier(
    frame: pd.DataFrame,
    *,
    risk_measure: str,
    max_asset_weight: float,
    allow_short: bool,
    risk_free_rate_daily: float,
    points: int,
    confidence: float,
    transaction_cost_bps: float,
    annual_management_fee: float,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, str | None]:
    if points < 3:
        return None, None, None
    risk_enum, objective_enum, classes = _skfolio_components()
    min_weight = -max_asset_weight if allow_short else 0.0
    try:
        model = classes["MeanRisk"](
            objective_function=objective_enum.MINIMIZE_RISK,
            risk_measure=getattr(risk_enum, SKFOLIO_RISK_MEASURES[risk_measure]),
            efficient_frontier_size=int(points),
            min_weights=min_weight,
            max_weights=max_asset_weight,
            risk_free_rate=risk_free_rate_daily,
            transaction_costs=max(0.0, transaction_cost_bps) / 10000.0,
            management_fees=max(0.0, annual_management_fee) / 252.0,
            cvar_beta=confidence,
            portfolio_params={"risk_free_rate": risk_free_rate_daily, "annualization_factor": 252, "compounded": True},
        )
        model.fit(frame)
        values = np.asarray(model.weights_, dtype=float)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        labels = [f"Portefeuille {index + 1}" for index in range(values.shape[0])]
        weight_frame = pd.DataFrame(values, index=labels, columns=frame.columns)
        return _frontier_metrics(frame, weight_frame), weight_frame, None
    except Exception as exc:
        return None, None, f"SKfolio n'a pas pu calculer cette frontière sur l'échantillon : {exc}"


def run_portfolio_analysis(
    frame: pd.DataFrame,
    *,
    engine: OptimizerName,
    method: str,
    objective: str,
    risk_measure: str,
    max_asset_weight: float = 0.60,
    allow_short: bool = False,
    annual_risk_free_rate: float = 0.04,
    risk_aversion: float = 2.0,
    confidence: float = 0.95,
    mean_estimator: str = "hist",
    covariance_estimator: str = "hist",
    hierarchy_model: str = "HRP",
    codependence: str = "pearson",
    linkage: str = "single",
    opt_k_method: str = "twodiff",
    cluster_count: int | None = None,
    max_clusters: int = 10,
    bins_info: str | int = "KN",
    alpha_tail: float = 0.05,
    gerber_threshold: float = 0.5,
    leaf_order: bool = True,
    relaxed_version: str = "A",
    transaction_cost_bps: float = 0.0,
    annual_management_fee: float = 0.0,
    robustness_radius: float = 0.02,
    schur_gamma: float = 0.5,
    schur_keep_monotonic: bool = True,
    wc_mean_set: str = "box",
    wc_covariance_set: str = "box",
    wc_box_method: str = "n",
    wc_ellipsoid_method: str = "n",
    wc_significance: float = 0.05,
    wc_simulations: int = 1000,
    wc_window: int = 3,
    wc_diagonal_covariance: bool = False,
    wc_mean_deviation: float = 0.10,
    wc_covariance_deviation: float = 0.10,
    wc_mean_distance: str = "normal",
    wc_covariance_distance: str = "normal",
    wc_seed: int = 0,
    mvsk_aversion: tuple[float, float, float] = (2.0, 3.0, 4.0),
    mvsk_solver: str = "SCS",
    frontier_points: int = 12,
    validation_fraction: float = 0.20,
) -> PortfolioAnalysis:
    """Optimize on full history and run an independent chronological holdout."""
    clean = _validated_returns(frame)
    if objective not in OBJECTIVES:
        raise PortfolioOptimizationError("Fonction objectif non reconnue.")
    if not np.isfinite(max_asset_weight) or max_asset_weight <= 0 or max_asset_weight > 1:
        raise PortfolioOptimizationError("Le poids maximal doit être supérieur à 0 % et inférieur ou égal à 100 %.")
    if max_asset_weight * clean.shape[1] < 1 - 1e-10:
        raise PortfolioOptimizationError(
            f"Le plafond choisi est trop bas pour investir 100 % du capital dans {clean.shape[1]} actifs."
        )
    if not 0.05 <= validation_fraction <= 0.40:
        raise PortfolioOptimizationError("La part de validation doit être comprise entre 5 % et 40 %.")
    if not np.isfinite(robustness_radius) or not 0.0 <= robustness_radius <= 1.0:
        raise PortfolioOptimizationError("Le rayon de robustesse doit être compris entre 0 et 1.")
    if not np.isfinite(schur_gamma) or not 0.0 <= schur_gamma <= 1.0:
        raise PortfolioOptimizationError("Le paramètre gamma de Schur doit être compris entre 0 et 1.")
    if len(mvsk_aversion) != 3 or not np.isfinite(mvsk_aversion).all() or min(mvsk_aversion) < 0:
        raise PortfolioOptimizationError("Le modèle MVSK exige trois coefficients d'aversion au risque positifs ou nuls.")
    if mvsk_solver not in {"SCS", "CLARABEL"}:
        raise PortfolioOptimizationError("Le solveur choisi pour MVSK n'est pas pris en charge dans l'application.")
    if wc_mean_set not in {"box", "ellip", "none"} or wc_covariance_set not in {"box", "ellip", "none"}:
        raise PortfolioOptimizationError("Le type d'ensemble d'incertitude Riskfolio-Lib est invalide.")
    if not 0.001 <= wc_significance <= 0.5:
        raise PortfolioOptimizationError("Le niveau de significativité doit être compris entre 0,1 % et 50 %.")
    if not 100 <= wc_simulations <= 20000:
        raise PortfolioOptimizationError("Le nombre de simulations doit être compris entre 100 et 20 000.")
    if wc_box_method not in {"s", "c", "m", "n", "d"} or wc_ellipsoid_method not in {"s", "c", "m", "n"}:
        raise PortfolioOptimizationError("La méthode de bootstrap du modèle pire cas est invalide.")
    if method == "hierarchical":
        if opt_k_method not in {"twodiff", "stdsil"}:
            raise PortfolioOptimizationError("La méthode de sélection du nombre de clusters est invalide.")
        if not np.isfinite(alpha_tail) or not 0.001 <= alpha_tail <= 0.5:
            raise PortfolioOptimizationError("Le seuil de dépendance de queue doit être compris entre 0,1 % et 50 %.")
        if not np.isfinite(gerber_threshold) or not 0.0 <= gerber_threshold <= 1.0:
            raise PortfolioOptimizationError("Le seuil Gerber doit être compris entre 0 et 1.")
        if not 2 <= max_clusters <= 30:
            raise PortfolioOptimizationError("Le nombre maximal de clusters doit être compris entre 2 et 30.")
        if cluster_count is not None and not 2 <= cluster_count <= clean.shape[1]:
            raise PortfolioOptimizationError("Le nombre manuel de clusters doit être compris entre 2 et le nombre d'actions.")
        if not (bins_info in {"KN", "FD", "SC", "HGR"} or isinstance(bins_info, int) and 2 <= bins_info <= 100):
            raise PortfolioOptimizationError("La méthode de discrétisation des clusters est invalide.")
    if engine == "Riskfolio-Lib" and method == "worst_case":
        if wc_mean_set == "none" and wc_covariance_set == "none":
            raise PortfolioOptimizationError("Activez au moins un ensemble d'incertitude pour le modèle en pire cas.")
        if not 1 < wc_window < len(clean) - clean.shape[1] + 1:
            raise PortfolioOptimizationError("La taille des blocs doit rester inférieure à la longueur utile de l'historique.")
    daily_rf = _daily_rate(float(annual_risk_free_rate))
    split = max(60, int(len(clean) * (1.0 - validation_fraction)))
    if len(clean) - split < 20:
        split = len(clean)
    train = clean.iloc[:split]
    validation = clean.iloc[split:] if split < len(clean) else clean.iloc[0:0]

    frontier: pd.DataFrame | None = None
    frontier_weights: pd.DataFrame | None = None
    frontier_note: str | None = None
    full_metrics: pd.Series | None = None
    validation_metrics: pd.Series | None = None
    full_portfolio: Any | None = None
    validation_portfolio: Any | None = None
    riskfolio_returns: pd.DataFrame | None = None
    riskfolio_measure: str | None = None
    riskfolio_portfolio: Any | None = None
    engine_notes: list[str] = list(clean.attrs.get("data_quality_notes", []))

    if engine == "skfolio":
        if method not in SKFOLIO_METHODS.values():
            raise PortfolioOptimizationError(f"Stratégie SKfolio inconnue : {method}.")
        if method != "MeanRisk" and allow_short:
            raise PortfolioOptimizationError("Le short n'est disponible qu'avec l'optimisation moyenne-risque.")

        try:
            full_model = _build_skfolio_model(
                method=method, risk_measure=risk_measure, objective=objective,
                risk_aversion=risk_aversion, max_asset_weight=max_asset_weight,
                allow_short=allow_short, risk_free_rate_daily=daily_rf,
                transaction_cost_bps=transaction_cost_bps,
                annual_management_fee=annual_management_fee, confidence=confidence,
                robustness_radius=robustness_radius,
                schur_gamma=schur_gamma, schur_keep_monotonic=schur_keep_monotonic,
            )
            full_model.fit(clean)
            weight_cap = 1.0 if method in {"EqualWeighted", "InverseVolatility"} else max_asset_weight
            weights = _weights_from_array(full_model.weights_, clean.columns, weight_cap, allow_short)
            full_portfolio = full_model.predict(clean)
            full_metrics = full_portfolio.summary(formatted=False)
        except PortfolioOptimizationError:
            raise
        except Exception as exc:
            raise PortfolioOptimizationError(f"SKfolio n'a pas pu optimiser ce portefeuille : {exc}") from exc

        validation_weights: pd.Series | None = None
        validation_returns: pd.Series | None = None
        if not validation.empty:
            try:
                validation_model = _build_skfolio_model(
                    method=method, risk_measure=risk_measure, objective=objective,
                    risk_aversion=risk_aversion, max_asset_weight=max_asset_weight,
                    allow_short=allow_short, risk_free_rate_daily=daily_rf,
                    transaction_cost_bps=transaction_cost_bps,
                    annual_management_fee=annual_management_fee, confidence=confidence,
                    robustness_radius=robustness_radius,
                    schur_gamma=schur_gamma, schur_keep_monotonic=schur_keep_monotonic,
                )
                validation_model.fit(train)
                validation_weights = _weights_from_array(
                    validation_model.weights_, clean.columns, weight_cap, allow_short
                )
                validation_portfolio = validation_model.predict(validation)
                validation_metrics = validation_portfolio.summary(formatted=False)
                validation_returns = _portfolio_return_series(
                    validation_portfolio, "Portefeuille hors échantillon"
                )
            except Exception as exc:
                frontier_note = f"La validation chronologique n'a pas pu être calculée : {exc}"

        if method == "MeanRisk" and frontier_points >= 3:
            frontier, frontier_weights, frontier_note = _skfolio_frontier(
                clean, risk_measure=risk_measure, max_asset_weight=max_asset_weight,
                allow_short=allow_short, risk_free_rate_daily=daily_rf,
                points=frontier_points, confidence=confidence,
                transaction_cost_bps=transaction_cost_bps,
                annual_management_fee=annual_management_fee,
            )
    elif engine == "Riskfolio-Lib":
        if method not in RISKFOLIO_METHODS.values():
            raise PortfolioOptimizationError(f"Méthode Riskfolio-Lib inconnue : {method}.")
        if method == "worst_case" and objective == "Maximiser le rendement":
            # Riskfolio-Lib's worst-case formulation can be unbounded for noisy
            # historical estimates when no user-defined return floor is supplied.
            raise PortfolioOptimizationError(
                "Le modèle en pire cas ne prend pas en charge ici le rendement maximal sans contrainte de rendement cible."
            )
        try:
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                weights, riskfolio_portfolio = _riskfolio_fit(
                    clean, method=method, objective=objective, risk_measure=risk_measure,
                    max_asset_weight=max_asset_weight, risk_free_rate_daily=daily_rf,
                    risk_aversion=risk_aversion, confidence=confidence,
                    mean_estimator=mean_estimator, covariance_estimator=covariance_estimator,
                    hierarchy_model=hierarchy_model, codependence=codependence,
                    linkage=linkage, opt_k_method=opt_k_method,
                    cluster_count=cluster_count, max_clusters=max_clusters,
                    bins_info=bins_info, alpha_tail=alpha_tail,
                    gerber_threshold=gerber_threshold, leaf_order=leaf_order,
                    relaxed_version=relaxed_version,
                    wc_mean_set=wc_mean_set, wc_covariance_set=wc_covariance_set,
                    wc_box_method=wc_box_method, wc_ellipsoid_method=wc_ellipsoid_method,
                    wc_significance=wc_significance, wc_simulations=wc_simulations,
                    wc_window=wc_window, wc_diagonal_covariance=wc_diagonal_covariance,
                    wc_mean_deviation=wc_mean_deviation,
                    wc_covariance_deviation=wc_covariance_deviation,
                    wc_mean_distance=wc_mean_distance,
                    wc_covariance_distance=wc_covariance_distance, wc_seed=wc_seed,
                    mvsk_aversion=mvsk_aversion, mvsk_solver=mvsk_solver,
                )
            engine_notes.extend(dict.fromkeys(str(item.message) for item in caught_warnings))
            riskfolio_returns = clean
            riskfolio_measure = RISKFOLIO_RISK_MEASURES[risk_measure]
            if method == "classic" and frontier_points >= 3:
                try:
                    raw_frontier = riskfolio_portfolio.efficient_frontier(
                        model="Classic", rm=riskfolio_measure,
                        points=int(frontier_points), rf=daily_rf, hist=True,
                    )
                    frontier_weights = raw_frontier.T.copy()
                    frontier_weights.index = [f"Portefeuille {i + 1}" for i in range(len(frontier_weights))]
                    frontier = _frontier_metrics(clean, frontier_weights)
                except Exception as exc:
                    frontier_note = f"Riskfolio-Lib n'a pas pu calculer cette frontière sur l'échantillon : {exc}"
        except PortfolioOptimizationError:
            raise
        except Exception as exc:
            raise PortfolioOptimizationError(f"Riskfolio-Lib n'a pas pu optimiser ce portefeuille : {exc}") from exc

        full_returns = clean.dot(weights.reindex(clean.columns)).rename("Portefeuille optimisé")
        validation_weights = None
        validation_returns = None
        if not validation.empty:
            try:
                with warnings.catch_warnings(record=True) as caught_warnings:
                    warnings.simplefilter("always")
                    validation_weights, _ = _riskfolio_fit(
                        train, method=method, objective=objective, risk_measure=risk_measure,
                        max_asset_weight=max_asset_weight, risk_free_rate_daily=daily_rf,
                        risk_aversion=risk_aversion, confidence=confidence,
                        mean_estimator=mean_estimator, covariance_estimator=covariance_estimator,
                        hierarchy_model=hierarchy_model, codependence=codependence,
                        linkage=linkage, opt_k_method=opt_k_method,
                        cluster_count=cluster_count, max_clusters=max_clusters,
                        bins_info=bins_info, alpha_tail=alpha_tail,
                        gerber_threshold=gerber_threshold, leaf_order=leaf_order,
                        relaxed_version=relaxed_version,
                        wc_mean_set=wc_mean_set, wc_covariance_set=wc_covariance_set,
                        wc_box_method=wc_box_method, wc_ellipsoid_method=wc_ellipsoid_method,
                        wc_significance=wc_significance, wc_simulations=wc_simulations,
                        wc_window=wc_window, wc_diagonal_covariance=wc_diagonal_covariance,
                        wc_mean_deviation=wc_mean_deviation,
                        wc_covariance_deviation=wc_covariance_deviation,
                        wc_mean_distance=wc_mean_distance,
                        wc_covariance_distance=wc_covariance_distance, wc_seed=wc_seed,
                        mvsk_aversion=mvsk_aversion, mvsk_solver=mvsk_solver,
                    )
                engine_notes.extend(dict.fromkeys(str(item.message) for item in caught_warnings))
                validation_returns = validation.dot(validation_weights.reindex(validation.columns))
                validation_returns.name = "Portefeuille hors échantillon"
            except Exception as exc:
                if frontier_note:
                    frontier_note += f" · Validation non calculée : {exc}"
                else:
                    frontier_note = f"La validation chronologique n'a pas pu être calculée : {exc}"
    else:
        raise PortfolioOptimizationError(f"Moteur d'optimisation inconnu : {engine}.")

    if engine == "skfolio":
        if full_portfolio is not None and hasattr(full_portfolio, "returns_df"):
            full_returns = _portfolio_return_series(full_portfolio, "Portefeuille optimisé")
        else:
            full_returns = clean.dot(weights.reindex(clean.columns)).rename("Portefeuille optimisé")

    return PortfolioAnalysis(
        engine=engine,
        method=method,
        objective=objective,
        risk_measure=risk_measure,
        weights=weights,
        full_returns=full_returns,
        validation_weights=validation_weights,
        validation_returns=validation_returns,
        full_metrics=full_metrics,
        validation_metrics=validation_metrics,
        full_portfolio=full_portfolio,
        validation_portfolio=validation_portfolio,
        riskfolio_portfolio=riskfolio_portfolio if engine == "Riskfolio-Lib" else None,
        asset_returns=clean,
        frontier=frontier,
        frontier_weights=frontier_weights,
        riskfolio_returns=riskfolio_returns,
        riskfolio_measure=riskfolio_measure,
        frontier_note=frontier_note,
        engine_notes=list(dict.fromkeys(engine_notes)),
        fit_start=clean.index.min().date().isoformat(),
        fit_end=clean.index.max().date().isoformat(),
        validation_start=validation.index.min().date().isoformat() if not validation.empty else "",
        validation_end=validation.index.max().date().isoformat() if not validation.empty else "",
    )


def optimize_portfolio(
    frame: pd.DataFrame,
    optimizer: OptimizerName,
    risk_measure: str = "Variance",
    max_asset_weight: float = 0.60,
    annual_risk_free_rate: float = 0.04,
) -> pd.Series:
    """Backward-compatible wrapper for minimum-risk optimization."""
    if optimizer == "skfolio":
        selected_measure = risk_measure if risk_measure in SKFOLIO_RISK_MEASURES else "Variance"
        selected_measure = "Variance" if selected_measure == "Variance" else selected_measure
        selected_engine_method = "MeanRisk"
    else:
        selected_measure = risk_measure if risk_measure in RISKFOLIO_RISK_MEASURES else "Écart-type / variance (MV)"
        selected_engine_method = "classic"
    return run_portfolio_analysis(
        frame,
        engine=optimizer,
        method=selected_engine_method,
        objective="Minimiser le risque",
        risk_measure=selected_measure,
        max_asset_weight=max_asset_weight,
        annual_risk_free_rate=annual_risk_free_rate,
        frontier_points=0,
    ).weights
