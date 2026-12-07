"""Interface locale d'analyse fondamentale, technique et quantitative."""
from __future__ import annotations

import io
from html import escape
import json
import os
import re
import zipfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from asset_search import MAX_ASSET_QUERY, AssetChoice, is_market_symbol, search_assets
from data_pipeline import (
    DataUnavailableError, FXRate, MarketDataPipeline, MarketRate, PROVIDERS,
    normalize_currency_code,
)
from kronos_forecast import KronosUnavailableError, forecast_ohlcv, load_predictor
from portfolio_optimization import (
    OBJECTIVES,
    RISKFOLIO_COV_METHODS,
    RISKFOLIO_HIERARCHICAL_MODELS,
    RISKFOLIO_HIERARCHICAL_RISK_MEASURES,
    RISKFOLIO_MEAN_METHODS,
    RISKFOLIO_METHODS,
    RISKFOLIO_METHODS_WITH_RISK_MEASURE,
    RISKFOLIO_OWA_RISK_MEASURES,
    RISKFOLIO_OPTIMIZABLE_RISK_MEASURES,
    RISKFOLIO_RISK_PARITY_MEASURES,
    SKFOLIO_METHODS,
    SKFOLIO_METHODS_WITH_RISK_MEASURE,
    SKFOLIO_RISK_MEASURES,
    PortfolioAnalysis,
    PortfolioOptimizationError,
    run_portfolio_analysis,
)
from quant_risk_engine import portfolio_returns, quantstats_html_report, returns
from provider_key_check import test_provider_key
from secure_credentials import (
    CredentialStoreError,
    backend_label as credential_backend_label,
    delete_credential,
    load_credentials,
    save_credential,
)
from technical_signals import add_indicators, signal_backtest
from valuation_models import (
    altman_z_score,
    beneish_m_score,
    cost_of_equity,
    dcf_valuation,
    dupont_five_factor,
    piotroski_f_score,
    reverse_dcf_growth,
    wacc,
)
from zen_integration import (
    ZEN_QUERY_TYPES,
    ZenIntegrationError,
    connect_zen_repository,
    query_zen_archive,
)


st.set_page_config(page_title="Local Quant Research", page_icon="◈", layout="wide")

chart_theme = go.layout.Template(pio.templates["plotly_dark"])
chart_theme.layout.update(
    paper_bgcolor="#1b201e",
    plot_bgcolor="#1b201e",
    font_color="#e8edea",
    colorway=["#54dfc3", "#aab4af", "#e8edea", "#74827b"],
    xaxis_gridcolor="#343c38",
    yaxis_gridcolor="#343c38",
)

portal_url = os.getenv("FINANCE1_PORTAL_URL", "http://127.0.0.1:8000").rstrip("/")
portal_home = portal_url or "/"
theme = (Path(__file__).with_name(".streamlit") / "research.css").read_text(encoding="utf-8")
st.markdown(f"<style>{theme}</style>", unsafe_allow_html=True)
st.markdown(
    '<div class="research-hero">'
    '<p class="research-label">Zen Europe</p>'
    '<h1>Analyse quantitative</h1>'
    '<p>Valorisation fondamentale, signaux techniques et risque de portefeuille.</p>'
    f'<a href="{escape(portal_home, quote=True)}" target="_self">Retour à l’espace Finance</a>'
    '</div>',
    unsafe_allow_html=True,
)


KEY_LABELS = (
    "Alpha Vantage", "Financial Modeling Prep", "Twelve Data", "Finnhub",
    "Polygon.io", "Marketstack", "Tiingo", "EODHD",
)
STATEMENT_LABELS = {
    "Total Revenue": "Chiffre d'affaires",
    "Operating Revenue": "Chiffre d'affaires opérationnel",
    "Cost Of Revenue": "Coût des ventes",
    "Gross Profit": "Résultat brut",
    "Operating Income": "Résultat opérationnel",
    "EBIT": "EBIT",
    "EBITDA": "EBITDA",
    "Pretax Income": "Résultat avant impôt",
    "Tax Provision": "Impôts sur le résultat",
    "Net Income": "Résultat net",
    "Net Income Common Stockholders": "Résultat net attribuable aux actionnaires",
    "Basic EPS": "Bénéfice par action (base)",
    "Diluted EPS": "Bénéfice par action (dilué)",
    "Basic Average Shares": "Nombre moyen d'actions (base)",
    "Diluted Average Shares": "Nombre moyen d'actions (dilué)",
    "Cash And Cash Equivalents": "Trésorerie et équivalents",
    "Cash Cash Equivalents And Short Term Investments": "Trésorerie et placements court terme",
    "Receivables": "Créances clients",
    "Current Assets": "Actifs courants",
    "Current Liabilities": "Passifs courants",
    "Total Assets": "Total des actifs",
    "Total Liabilities Net Minority Interest": "Total des passifs",
    "Total Liabilities": "Total des passifs",
    "Stockholders Equity": "Capitaux propres",
    "Total Equity Gross Minority Interest": "Capitaux propres (minoritaires inclus)",
    "Retained Earnings": "Résultats non distribués",
    "Total Debt": "Dette totale",
    "Long Term Debt": "Dette à long terme",
    "Operating Cash Flow": "Flux de trésorerie opérationnels",
    "Cash Flow From Continuing Operating Activities": "Flux opérationnels (activités poursuivies)",
    "Capital Expenditure": "Dépenses d'investissement (CAPEX)",
    "Free Cash Flow": "Flux de trésorerie disponible",
    "Depreciation And Amortization": "Dotations aux amortissements",
    "Depreciation Amortization Depletion": "Amortissements et dépréciations",
    "Interest Expense": "Charges d'intérêts",
    "Share Issued": "Actions émises",
    "Ordinary Shares Number": "Nombre d'actions ordinaires",
    "Common Stock Shares Outstanding": "Actions ordinaires en circulation",
}


def _key_tuple(keys: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((name, value) for name, value in keys.items() if value))


def _json_number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _export_json_safe(value: object) -> object:
    """Convert pandas and numpy values into strict JSON-compatible values."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    fields = getattr(value, "__dataclass_fields__", None)
    if isinstance(fields, dict):
        return {name: _export_json_safe(getattr(value, name)) for name in fields}
    if isinstance(value, dict):
        return {str(key): _export_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_export_json_safe(item) for item in value]
    if isinstance(value, pd.Series):
        return {str(key): _export_json_safe(item) for key, item in value.items()}
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, np.ndarray):
        return [_export_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _export_json_safe(value.item())
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, str):
        return value
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and missing:
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _export_json_bytes(value: object) -> bytes:
    return json.dumps(
        _export_json_safe(value), ensure_ascii=False, indent=2, allow_nan=False,
    ).encode("utf-8")


def _export_csv_bytes(frame: pd.DataFrame, index: bool = True) -> bytes:
    output = frame.copy()
    if index and output.index.name is None:
        output.index.name = "date" if isinstance(output.index, pd.DatetimeIndex) else ""
    return output.to_csv(index=index, date_format="%Y-%m-%d").encode("utf-8-sig")


def _convert_statement_for_export(frame: pd.DataFrame, factor: float) -> pd.DataFrame:
    converted = frame.copy()
    for column in converted.columns:
        converted[column] = pd.to_numeric(converted[column], errors="coerce") * factor
    return converted


def _statement_payload(
    table: pd.DataFrame,
    max_rows: int = 45,
    max_periods: int = 5,
    conversion_factor: float = 1.0,
) -> dict[str, object]:
    """Convert a compact slice of a financial statement into JSON-safe values."""
    if table.empty:
        return {"periods": [], "items": []}
    def period_order(column: object) -> int:
        parsed = pd.to_datetime(column, errors="coerce")
        return int(parsed.value) if not pd.isna(parsed) else -1

    ordered_columns = sorted(table.columns, key=period_order)[-max_periods:]
    frame = table.loc[:, ordered_columns].iloc[:max_rows].apply(pd.to_numeric, errors="coerce") * conversion_factor
    periods = []
    for column in frame.columns:
        parsed = pd.to_datetime(column, errors="coerce")
        periods.append(parsed.date().isoformat() if not pd.isna(parsed) else str(column))
    items = []
    for index, row in enumerate(frame.itertuples(index=True, name=None)):
        label = str(row[0])
        values = {}
        for period, value in zip(periods, row[1:]):
            number = _json_number(value)
            if number is not None:
                values[period] = number
        if values:
            items.append({"poste": label, "valeurs": values})
    return {"periods": periods, "items": items}


def _history_records(frame: pd.DataFrame, columns: list[str]) -> list[dict[str, object]]:
    available = [column for column in columns if column in frame.columns]
    records: list[dict[str, object]] = []
    for date_value, row in frame[available].iterrows():
        record: dict[str, object] = {"date": pd.Timestamp(date_value).date().isoformat()}
        for column in available:
            number = _json_number(row[column])
            if number is not None:
                record[column] = number
        records.append(record)
    return records


def _conditional_signal_history(frame: pd.DataFrame, current_score: object) -> list[dict[str, object]]:
    """Describe historical forward returns for the current signal family."""
    score = _json_number(current_score)
    if score is None:
        return []
    if score == 3:
        signal_label = "Confluence haussière"
    elif score == 0:
        signal_label = "Confluence baissière"
    else:
        return []
    output: list[dict[str, object]] = []
    for horizon in (5, 20, 60, 120):
        try:
            row = signal_backtest(frame, horizon).loc[(signal_label, "Hors-échantillon")]
        except (ValueError, KeyError):
            continue
        output.append({
            "signal": signal_label,
            "horizon_seances": horizon,
            "observations_historiques": int(row["Occurrences"]),
            "frequence_historique_reussite_directionnelle": _json_number(row["Taux de réussite"]),
            "rendement_directionnel_moyen_historique": _json_number(row["Rendement moyen directionnel"]),
            "rendement_moyen_du_titre": _json_number(row["Rendement moyen du titre"]),
            "surperformance_moyenne_vs_buy_and_hold": _json_number(row["Surperformance moyenne"]),
            "ic95_surperformance_bas": _json_number(row["IC 95 % bas"]),
            "ic95_surperformance_haut": _json_number(row["IC 95 % haut"]),
            "p_value": _json_number(row["p-value"]),
        })
    return output


def _dcf_scenario_payload(
    snapshot: dict[str, object] | None,
    market_price: float,
    bear_growth_shift: float,
    bear_discount_shift: float,
    bull_growth_shift: float,
    bull_discount_shift: float,
) -> dict[str, object]:
    scenarios: dict[str, object] = {"base": None, "baissier": None, "haussier": None}
    if not snapshot:
        return scenarios
    scenarios["base"] = {
        "valeur_par_action": snapshot["fair_value_per_share"],
        "hausse_baisse_vs_cours": snapshot["fair_value_per_share"] / market_price - 1 if market_price else None,
        "taux_actualisation": snapshot["discount_rate"],
        "croissances_annuelles": snapshot["growth_rates"],
        "part_valeur_terminal": snapshot["terminal_value_share"],
        "age_flux_de_base_ans": snapshot.get("base_age_years", 0.0),
        "date_evaluation": snapshot.get("valuation_date"),
        "periode_flux_de_base": snapshot.get("base_cash_flow_period"),
    }
    base_rates = snapshot["growth_rates"]
    terminal = snapshot["terminal_growth"]
    for name, growth_shift, discount_shift in (
        ("baissier", -bear_growth_shift, bear_discount_shift),
        ("haussier", bull_growth_shift, -bull_discount_shift),
    ):
        scenario_rates = [min(1.0, max(-0.5, rate + growth_shift)) for rate in base_rates]
        scenario_discount = max(snapshot["discount_rate"] + discount_shift, terminal + 0.005)
        try:
            result = dcf_valuation(
                snapshot["base_cash_flow"], scenario_rates, scenario_discount, terminal,
                snapshot["shares"], snapshot["cash"], snapshot["debt"], snapshot["method"],
                base_age_years=float(snapshot.get("base_age_years", 0.0)),
            )
            scenarios[name] = {
                "valeur_par_action": result.fair_value_per_share,
                "hausse_baisse_vs_cours": result.fair_value_per_share / market_price - 1 if market_price else None,
                "taux_actualisation": scenario_discount,
                "croissances_annuelles": scenario_rates,
                "part_valeur_terminal": result.terminal_value_share,
            }
        except ValueError as exc:
            scenarios[name] = {"indisponible": str(exc)}
    return scenarios


def _quantitative_summary(
    daily_returns: pd.Series,
    annual_risk_free_rate: float | None = None,
) -> dict[str, object]:
    """Summarize a return series without sending its full daily history."""
    values = pd.to_numeric(daily_returns, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return {"observations": 0}
    wealth = (1.0 + values).cumprod()
    daily_rf = (
        (1.0 + annual_risk_free_rate) ** (1.0 / 252.0) - 1.0
        if annual_risk_free_rate is not None and np.isfinite(annual_risk_free_rate) and annual_risk_free_rate > -1
        else 0.0
    )
    excess = values - daily_rf
    volatility = float(values.std(ddof=1) * np.sqrt(252)) if len(values) > 1 else None
    downside = np.minimum(excess.to_numpy(dtype=float), 0.0)
    downside_deviation = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252)) if len(values) else None
    var_95 = float(values.quantile(0.05))
    tail = values[values <= var_95]
    return {
        "observations": int(len(values)),
        "date_debut": pd.Timestamp(values.index.min()).date().isoformat() if isinstance(values.index, pd.DatetimeIndex) else None,
        "date_fin": pd.Timestamp(values.index.max()).date().isoformat() if isinstance(values.index, pd.DatetimeIndex) else None,
        "rendement_cumule": _json_number(wealth.iloc[-1] - 1.0),
        "rendement_annualise_estime": _json_number(wealth.iloc[-1] ** (252.0 / len(values)) - 1.0) if wealth.iloc[-1] > 0 else None,
        "volatilite_annualisee_252_seances": _json_number(volatility),
        "drawdown_maximum": _json_number((wealth / wealth.cummax() - 1.0).min()),
        "sharpe_annualise_252_seances": _json_number(excess.mean() / values.std(ddof=1) * np.sqrt(252)) if len(values) > 1 and values.std(ddof=1) > 0 else None,
        "sortino_annualise_252_seances": _json_number(excess.mean() * 252 / downside_deviation) if downside_deviation and downside_deviation > 0 else None,
        "VaR_historique_95_pourcent_quotidienne": _json_number(var_95),
        "CVaR_historique_95_pourcent_quotidienne": _json_number(tail.mean()) if not tail.empty else None,
        "meilleur_jour": _json_number(values.max()),
        "pire_jour": _json_number(values.min()),
        "asymetrie": _json_number(values.skew()) if len(values) > 2 else None,
        "exces_aplatissement": _json_number(values.kurt()) if len(values) > 3 else None,
        "taux_sans_risque_annuel_utilise": _json_number(annual_risk_free_rate),
        "convention_taux_sans_risque": "Annualisé, converti en taux quotidien composé sur 252 séances." if annual_risk_free_rate is not None else "Taux sans risque nul faute de taux associé à la devise.",
    }


def _stock_price_summary(
    frame: pd.DataFrame,
    currency_code: str,
    annual_risk_free_rate: float | None = None,
) -> dict[str, object]:
    if frame.empty or "close" not in frame:
        return {"donnees_manquantes": ["historique de clôture"]}
    close = pd.to_numeric(frame["close"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if close.empty:
        return {"donnees_manquantes": ["cours de clôture valides"]}
    daily = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()
    window_returns: dict[str, float | None] = {}
    for label, observations in (("1_mois", 21), ("3_mois", 63), ("6_mois", 126), ("1_an", 252)):
        window_returns[label] = (
            _json_number(close.iloc[-1] / close.iloc[-observations - 1] - 1)
            if len(close) > observations and close.iloc[-observations - 1] > 0 else None
        )
    indicators = (
        "rsi", "macd", "macd_signal", "atr", "sma20", "sma50", "bb_upper", "bb_lower",
        "vwap", "tenkan", "kijun", "senkou_a", "senkou_b", "wma20", "wma50",
        "vma20", "vma50", "signal_score",
    )
    latest = frame.iloc[-1]
    current_indicators = {
        name: _json_number(latest.get(name))
        for name in indicators if name in frame.columns
    }
    price = _json_number(latest.get("close"))
    distances = {}
    for name in ("sma20", "sma50", "bb_upper", "bb_lower", "vwap", "wma20", "wma50", "senkou_a", "senkou_b"):
        reference = _json_number(latest.get(name))
        if price is not None and reference not in (None, 0):
            distances[f"cours_vs_{name}"] = _json_number(price / reference - 1)
    volume_ratio = None
    latest_volume = _json_number(latest.get("volume"))
    vma20 = _json_number(latest.get("vma20"))
    if latest_volume is not None and vma20 not in (None, 0):
        volume_ratio = latest_volume / vma20
    return {
        "devise_cours": currency_code or "inconnue",
        "date_cours": pd.Timestamp(close.index[-1]).date().isoformat(),
        "cours_cloture": price,
        "rendements_cumules_par_horizon": window_returns,
        "statistiques_rendements_journaliers": _quantitative_summary(daily, annual_risk_free_rate),
        "indicateurs_techniques_derniere_seance": current_indicators,
        "ecarts_relatifs_cours_indicateurs": distances,
        "volume_sur_moyenne_20_seances": _json_number(volume_ratio),
        "signal": str(latest.get("signal", "Données insuffisantes")),
        "notes": [
            "Les indicateurs sont calculés sur les bougies OHLCV reçues; VWAP est une approximation glissante de 20 séances.",
            "SMA, RSI, MACD, Ichimoku et volume décrivent des dimensions liées et ne sont pas des preuves indépendantes.",
        ],
    }


def _statement_core_summary(
    income: pd.DataFrame,
    balance: pd.DataFrame,
    cashflow: pd.DataFrame,
    financial_assumptions: dict[str, object] | None = None,
) -> dict[str, object]:
    """Return latest source-dated statement values and ratios for one company."""
    fields = {
        "chiffre_affaires": (income, ("Total Revenue", "Operating Revenue")),
        "resultat_brut": (income, ("Gross Profit",)),
        "EBIT": (income, ("EBIT", "Operating Income")),
        "resultat_avant_impot": (income, ("Pretax Income", "Income Before Tax")),
        "impots": (income, ("Tax Provision", "Income Tax Expense")),
        "resultat_net": (income, ("Net Income", "Net Income Common Stockholders")),
        "EPS_dilue": (income, ("Diluted EPS", "Basic EPS")),
        "actifs_courants": (balance, ("Current Assets",)),
        "passifs_courants": (balance, ("Current Liabilities",)),
        "actifs_totaux": (balance, ("Total Assets",)),
        "passifs_totaux": (balance, ("Total Liabilities Net Minority Interest", "Total Liabilities")),
        "capitaux_propres": (balance, ("Stockholders Equity", "Total Equity Gross Minority Interest")),
        "dette_totale": (balance, ("Total Debt", "Long Term Debt")),
        "tresorerie": (balance, ("Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments")),
        "actions_en_circulation": (balance, ("Ordinary Shares Number", "Common Stock Shares Outstanding", "Share Issued")),
        "flux_operationnel": (cashflow, ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities")),
        "capex": (cashflow, ("Capital Expenditure", "Capital Expenditures")),
        "flux_de_tresorerie_libre": (cashflow, ("Free Cash Flow", "freeCashFlow")),
    }
    latest_values: dict[str, object] = {}
    for name, (table, aliases) in fields.items():
        series = _statement_series(table, aliases)
        if series.empty:
            continue
        date = pd.Timestamp(series.index[-1])
        latest_values[name] = {
            "valeur": _json_number(series.iloc[-1]),
            "periode": date.date().isoformat(),
        }

    def paired(
        table: pd.DataFrame, aliases: dict[str, tuple[str, ...]],
    ) -> tuple[dict[str, float], pd.Timestamp] | None:
        return _statement_snapshot(table, aliases)

    ratios: dict[str, object] = {}
    margin_snapshot = paired(income, {
        "revenue": ("Total Revenue", "Operating Revenue"),
        "net_income": ("Net Income", "Net Income Common Stockholders"),
        "ebit": ("EBIT", "Operating Income"),
    })
    if margin_snapshot:
        values, period = margin_snapshot
        ratios.update({
            "date": period.date().isoformat(),
            "marge_nette": _json_number(values["net_income"] / values["revenue"]) if values["revenue"] else None,
            "marge_operationnelle": _json_number(values["ebit"] / values["revenue"]) if values["revenue"] else None,
        })
    assets_equity = paired(balance, {
        "assets": ("Total Assets",),
        "equity": ("Stockholders Equity", "Total Equity Gross Minority Interest"),
    })
    if assets_equity:
        values, period = assets_equity
        income_net = _statement_snapshot(
            income, {"net_income": ("Net Income", "Net Income Common Stockholders")}, end_period=period,
        )
        if income_net and values["assets"] > 0:
            ratios["ROA"] = _json_number(income_net[0]["net_income"] / values["assets"])
        if income_net and values["equity"] != 0:
            ratios["ROE"] = _json_number(income_net[0]["net_income"] / values["equity"])
        ratios["date_bilan"] = period.date().isoformat()
    liquidity = paired(balance, {
        "current_assets": ("Current Assets",),
        "current_liabilities": ("Current Liabilities",),
    })
    if liquidity:
        values, period = liquidity
        ratios["ratio_courant"] = _json_number(values["current_assets"] / values["current_liabilities"]) if values["current_liabilities"] else None
        ratios["date_liquidite"] = period.date().isoformat()
    leverage = paired(balance, {
        "debt": ("Total Debt", "Long Term Debt"),
        "equity": ("Stockholders Equity", "Total Equity Gross Minority Interest"),
    })
    if leverage:
        values, period = leverage
        ratios["dette_sur_capitaux_propres"] = _json_number(values["debt"] / values["equity"]) if values["equity"] else None
        ratios["date_levier"] = period.date().isoformat()
    cash_quality = paired(cashflow, {
        "operating_cash_flow": ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities"),
        "free_cash_flow": ("Free Cash Flow", "freeCashFlow"),
    })
    if cash_quality:
        values, period = cash_quality
        ratios["flux_operationnel"] = _json_number(values["operating_cash_flow"])
        ratios["flux_de_tresorerie_libre"] = _json_number(values["free_cash_flow"])
        ratios["date_flux"] = period.date().isoformat()
    assumptions: dict[str, object] = {}
    for name, value in (financial_assumptions or {}).items():
        assumptions[name] = value.date().isoformat() if isinstance(value, pd.Timestamp) else _json_number(value) if isinstance(value, (int, float, np.number)) else value
    return {
        "postes_recents_des_etats": latest_values,
        "ratios_calcules_a_partir_des_etats": ratios,
        "hypotheses_derivees_des_etats": assumptions,
    }


def _piotroski_summary(
    income: pd.DataFrame, balance: pd.DataFrame, cashflow: pd.DataFrame,
) -> dict[str, object]:
    current, prior, current_period, prior_period, missing = _piotroski_statement_inputs(income, balance, cashflow)
    required_current = {"roa", "operating_cash_flow", "net_income", "leverage", "current_ratio", "shares", "gross_margin", "asset_turnover"}
    required_prior = required_current - {"net_income", "operating_cash_flow"}
    if required_current - set(current) or required_prior - set(prior):
        return {"score": None, "postes_manquants": sorted(set(missing or (required_current - set(current)) | (required_prior - set(prior))))}
    score = piotroski_f_score(current, prior)
    return {
        "score_sur_9": score["score"],
        "criteres": {name: value for name, value in score.items() if name != "score"},
        "periode_courante": current_period.date().isoformat() if current_period is not None else None,
        "periode_precedente": prior_period.date().isoformat() if prior_period is not None else None,
    }


def _accounting_scores_summary(
    income: pd.DataFrame,
    balance: pd.DataFrame,
    source_prices: pd.Series,
    shares_outstanding: object,
    quote_conversion_factor: float = 1.0,
    statement_conversion_factor: float = 1.0,
) -> dict[str, object]:
    output: dict[str, object] = {"DuPont": None, "Altman_Z_classique": None}
    income_snapshot = _statement_snapshot(income, {
        "net_income": ("Net Income", "Net Income Common Stockholders"),
        "pretax_income": ("Pretax Income", "Income Before Tax"),
        "ebit": ("EBIT", "Operating Income"),
        "revenue": ("Total Revenue", "Operating Revenue"),
    })
    assets_label = _statement_row_label(balance, ("Total Assets",))
    equity_label = _statement_row_label(balance, ("Stockholders Equity", "Total Equity Gross Minority Interest"))
    if income_snapshot and assets_label is not None and equity_label is not None:
        income_values, income_period = income_snapshot
        pair = pd.concat([
            _statement_row_values(balance, assets_label).rename("assets"),
            _statement_row_values(balance, equity_label).rename("equity"),
        ], axis=1).dropna()
        dates = pd.to_datetime(pair.index, errors="coerce")
        pair = pair.loc[~dates.isna()].copy()
        pair.index = pd.DatetimeIndex(dates[~dates.isna()])
        pair = pair.loc[pair.index <= income_period].sort_index(ascending=False)
        if len(pair) >= 2:
            try:
                factors = dupont_five_factor(
                    income_values["net_income"] * statement_conversion_factor,
                    income_values["pretax_income"] * statement_conversion_factor,
                    income_values["ebit"] * statement_conversion_factor,
                    income_values["revenue"] * statement_conversion_factor,
                    float(pair["assets"].iloc[:2].mean()) * statement_conversion_factor,
                    float(pair["equity"].iloc[:2].mean()) * statement_conversion_factor,
                )
                output["DuPont"] = {
                    "periode_resultat": income_period.date().isoformat(),
                    "periodes_bilans_moyennes": [pd.Timestamp(date).date().isoformat() for date in pair.index[:2]],
                    "facteurs": {name: _json_number(value) for name, value in factors.items()},
                }
            except ValueError:
                pass

    balance_snapshot = _statement_snapshot(balance, {
        "current_assets": ("Current Assets",),
        "current_liabilities": ("Current Liabilities",),
        "retained_earnings": ("Retained Earnings",),
        "total_liabilities": ("Total Liabilities Net Minority Interest", "Total Liabilities"),
        "total_assets": ("Total Assets",),
    })
    if balance_snapshot:
        values, balance_period = balance_snapshot
        aligned_income = _statement_snapshot(income, {
            "ebit": ("EBIT", "Operating Income"),
            "revenue": ("Total Revenue", "Operating Revenue"),
        }, end_period=balance_period)
        shares_series = _statement_series(balance, (
            "Ordinary Shares Number", "Common Stock Shares Outstanding", "Share Issued",
        ))
        historical_shares = _json_number(shares_series.loc[balance_period]) if balance_period in shares_series.index else _json_number(shares_outstanding)
        historical = pd.to_numeric(source_prices, errors="coerce").dropna()
        historical = historical.loc[pd.to_datetime(historical.index, errors="coerce") <= balance_period]
        historical_price = _json_number(historical.iloc[-1]) if not historical.empty else None
        historical_date = pd.Timestamp(historical.index[-1]) if not historical.empty else None
        if historical_date is not None and (balance_period - historical_date).days > 7:
            historical_price = None
        if aligned_income and historical_price and historical_shares and historical_shares > 0:
            try:
                income_values, income_period = aligned_income
                multiplier = statement_conversion_factor
                score = altman_z_score(
                    (values["current_assets"] - values["current_liabilities"]) * multiplier,
                    values["retained_earnings"] * multiplier,
                    income_values["ebit"] * multiplier,
                    historical_shares * historical_price * quote_conversion_factor,
                    values["total_liabilities"] * multiplier,
                    income_values["revenue"] * multiplier,
                    values["total_assets"] * multiplier,
                )
                output["Altman_Z_classique"] = {
                    "score": _json_number(score),
                    "date_bilan": balance_period.date().isoformat(),
                    "date_resultat": income_period.date().isoformat(),
                    "date_cours_historique": historical_date.date().isoformat(),
                    "actions_publiees": historical_shares,
                    "methode": "Capitalisation historique à la date du bilan, cours de moins de 7 jours et nombre d'actions publié.",
                }
            except ValueError:
                pass
    return output


def _series_metrics_summary(values: pd.Series, annual_risk_free_rate: float | None = None) -> dict[str, object]:
    """Accept a price series or return series and produce compact risk statistics."""
    series = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if series.empty:
        return {"observations": 0}
    # PortfolioAnalysis supplies returns; other callers pass the returns directly.
    return _quantitative_summary(series, annual_risk_free_rate)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_history(symbol: str, selected_period: str,
                  keys: tuple[tuple[str, str], ...], minimum_rows: int = 60,
                  timeout: int = 20, eodhd_default_exchange: str = "US") -> tuple[str, pd.DataFrame, str]:
    pipeline = MarketDataPipeline(
        dict(keys), timeout=timeout, minimum_history_rows=minimum_rows,
        eodhd_default_exchange=eodhd_default_exchange,
    )
    result = pipeline.history(symbol, selected_period, minimum_rows)
    return result.provider, result.frame, result.adjustment_basis


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fundamentals(symbol: str, keys: tuple[tuple[str, str], ...]) -> dict[str, object]:
    return MarketDataPipeline(dict(keys)).fundamentals(symbol)


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_statements(symbol: str, frequency: str,
                     keys: tuple[tuple[str, str], ...]) -> dict[str, pd.DataFrame]:
    return MarketDataPipeline(dict(keys)).financial_statements(symbol, frequency)


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_risk_free_rate(currency: str) -> MarketRate | None:
    return MarketDataPipeline.risk_free_rate(currency)


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_fx_rate(source_currency: str, target_currency: str) -> FXRate | None:
    return MarketDataPipeline.fx_rate(source_currency, target_currency)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_quantstats_report(asset_returns: pd.Series, benchmark_returns: pd.Series | None,
                           risk_free_rate: float, title: str,
                           benchmark_title: str = "Indice de référence") -> str:
    return quantstats_html_report(asset_returns, benchmark_returns, risk_free_rate, title, benchmark_title)


@st.cache_resource(show_spinner=False)
def fetch_kronos_predictor() -> tuple[object, str]:
    return load_predictor()


@st.cache_resource(show_spinner=False)
def fetch_zen_archive(repository_path: str):
    return connect_zen_repository(repository_path)


def _statement_row_label(table: pd.DataFrame, aliases: tuple[str, ...]) -> object | None:
    if table.empty:
        return None
    normalized_labels = [
        ("".join(character for character in str(label).casefold() if character.isalnum()), label)
        for label in table.index
    ]
    for alias in aliases:
        key = "".join(character for character in alias.casefold() if character.isalnum())
        for normalized, label in normalized_labels:
            if normalized == key and _statement_row_values(table, label).notna().any():
                return label
    return None


def _statement_row_values(table: pd.DataFrame, label: object) -> pd.Series:
    raw_values = table.loc[label]
    if isinstance(raw_values, pd.DataFrame):
        numeric_values = raw_values.apply(pd.to_numeric, errors="coerce")
        return numeric_values.bfill(axis=0).iloc[0]
    return pd.to_numeric(raw_values, errors="coerce")


def _statement_snapshot(
    table: pd.DataFrame,
    fields: dict[str, tuple[str, ...]],
    *,
    end_period: pd.Timestamp | None = None,
) -> tuple[dict[str, float], pd.Timestamp] | None:
    """Return the newest fiscal column with every requested accounting line present."""
    if table.empty or not fields:
        return None
    row_labels = {name: _statement_row_label(table, aliases) for name, aliases in fields.items()}
    if any(label is None for label in row_labels.values()):
        return None
    dated_columns = []
    for column in table.columns:
        period = pd.to_datetime(column, errors="coerce")
        if pd.notna(period) and (end_period is None or period <= end_period):
            dated_columns.append((pd.Timestamp(period), column))
    for period, column in sorted(dated_columns, key=lambda item: item[0], reverse=True):
        values: dict[str, float] = {}
        for name, label in row_labels.items():
            raw_value = table.loc[label, column]
            if isinstance(raw_value, pd.Series):
                candidates = pd.to_numeric(raw_value, errors="coerce").dropna()
                value = candidates.iloc[0] if not candidates.empty else np.nan
            else:
                value = pd.to_numeric(pd.Series([raw_value]), errors="coerce").iloc[0]
            if pd.isna(value) or not np.isfinite(value):
                break
            values[name] = float(value)
        if len(values) == len(fields):
            return values, period
    return None


def _statement_value(table: pd.DataFrame, aliases: tuple[str, ...]) -> float | None:
    snapshot = _statement_snapshot(table, {"value": aliases})
    return snapshot[0]["value"] if snapshot is not None else None


def _latest_statement_date(tables: tuple[pd.DataFrame, ...]) -> str:
    dates = [
        parsed
        for table in tables if not table.empty
        for parsed in pd.to_datetime(table.columns, errors="coerce")
        if not pd.isna(parsed)
    ]
    return max(dates).date().isoformat() if dates else "—"


def _display_name(label: object) -> str:
    raw = str(label)
    return STATEMENT_LABELS.get(raw, raw.replace("_", " "))


def _format_statement(table: pd.DataFrame) -> pd.DataFrame:
    frame = table.copy()
    frame.index = [_display_name(item) for item in frame.index]
    frame.columns = [pd.to_datetime(col, errors="coerce").strftime("%Y-%m-%d")
                     if not pd.isna(pd.to_datetime(col, errors="coerce")) else str(col)
                     for col in frame.columns]
    return frame


def _show_statement(
    title: str,
    frame: pd.DataFrame,
    conversion_factor: float = 1.0,
    source_currency: str | None = None,
    target_currency: str | None = None,
) -> None:
    st.markdown(f"**{title}**")
    if frame.empty:
        st.info("État financier non communiqué par les sources disponibles.")
        return
    display_frame = frame.copy()
    if conversion_factor != 1.0:
        display_frame = display_frame.apply(pd.to_numeric, errors="coerce") * conversion_factor
    if source_currency and target_currency:
        st.caption(
            f"Montants affichés en {target_currency} · états publiés en {source_currency} · "
            f"facteur appliqué : {conversion_factor:.8g}. Les ratios utilisent les données sources non converties."
        )
    styled = (
        _format_statement(display_frame).style
        .format("{:,.0f}", na_rep="—")
        .set_properties(**{"color": "#e8edea", "background-color": "#1b201e"})
        .set_table_styles([
            {"selector": "th", "props": [("background-color", "#252c29"), ("color", "#e8edea"),
                                            ("font-weight", "600"), ("text-align", "left")]},
            {"selector": "td", "props": [("border-bottom", "1px solid #343c38"), ("padding", "6px 10px")]},
        ])
    )
    st.dataframe(styled, width="stretch", height=min(560, 120 + 34 * len(frame)))


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        numeric = float(value)  # type: ignore[arg-type]
        return numeric if np.isfinite(numeric) else default
    except (TypeError, ValueError):
        return default


def _share_class_review(
    symbol: str,
    company: object,
    market_price: object,
    market_cap: object,
    shares: object,
) -> dict[str, object]:
    """Flag likely share-class or share-count mismatches without guessing a conversion."""
    name = str(company or "")
    class_name = re.search(r"\b(?:class|series)\s+([a-z])\b", name, flags=re.IGNORECASE)
    ticker_class = re.search(r"(?:-|\.)\s*([a-z])$", symbol, flags=re.IGNORECASE)
    price_value = _safe_float(market_price, np.nan)
    cap_value = _safe_float(market_cap, np.nan)
    share_value = _safe_float(shares, np.nan)
    implied_market_cap = price_value * share_value if price_value > 0 and share_value > 0 else np.nan
    ratio = cap_value / implied_market_cap if np.isfinite(cap_value) and implied_market_cap > 0 else np.nan
    mismatch = bool(np.isfinite(ratio) and not 0.8 <= ratio <= 1.2)
    labels: list[str] = []
    if class_name:
        labels.append(f"nom de classe détecté : {class_name.group(1).upper()}")
    elif ticker_class:
        labels.append(f"suffixe de classe possible : {ticker_class.group(1).upper()}")
    if mismatch:
        labels.append(f"capitalisation / cours × actions = {ratio:.2f}×")
    return {
        "needs_confirmation": bool(labels),
        "details": labels,
        "implied_market_cap": implied_market_cap,
        "market_cap_ratio": ratio,
    }


def _price_data_quality_findings(frame: pd.DataFrame) -> list[str]:
    """Flag conspicuous history issues without altering or imputing observations."""
    findings: list[str] = []
    if frame.empty:
        return findings
    dates = pd.DatetimeIndex(frame.index).sort_values()
    today = pd.Timestamp.now().normalize()
    latest = dates[-1].normalize()
    business_age = int(np.busday_count(latest.date(), today.date()))
    if business_age > 5:
        findings.append(f"Dernier cours daté du {latest.date()}, soit {business_age} jours ouvrés avant aujourd'hui.")
    gaps = dates.to_series().diff().dropna()
    long_gaps = gaps[gaps > pd.Timedelta(days=5)]
    if not long_gaps.empty:
        largest = long_gaps.max()
        findings.append(f"Trou d'historique supérieur à cinq jours calendaires détecté (maximum : {largest.days} jours).")
    if "close" in frame:
        daily = pd.to_numeric(frame["close"], errors="coerce").pct_change(fill_method=None)
        suspicious = daily[daily.abs() > 0.40]
        if not suspicious.empty:
            findings.append(
                f"{len(suspicious)} variation(s) journalière(s) supérieure(s) à 40 % ; vérifiez un split, une action exceptionnelle ou une erreur de source."
            )
    return findings


def _exchange_calendar(exchange: object) -> str | None:
    code = str(exchange or "").strip().casefold()
    calendars = {
        "nyq": "XNYS", "nys": "XNYS", "nyse": "XNYS", "xnys": "XNYS",
        "nasdaq": "XNAS", "nms": "XNAS", "ngm": "XNAS", "ncm": "XNAS", "xnas": "XNAS",
        "par": "XPAR", "paris": "XPAR", "xpar": "XPAR", "lse": "XLON", "london": "XLON", "xlon": "XLON",
        "tor": "XTSE", "tsx": "XTSE", "xtse": "XTSE", "ger": "XETR", "xetra": "XETR", "xetr": "XETR",
        "ams": "XAMS", "xams": "XAMS", "swx": "XSWX", "xswx": "XSWX",
        "hkg": "XHKG", "xkls": "XKLS", "tse": "XTKS", "xtks": "XTKS",
    }
    return calendars.get(code)


def _statement_series(table: pd.DataFrame, aliases: tuple[str, ...]) -> pd.Series:
    label = _statement_row_label(table, aliases)
    if label is None:
        return pd.Series(dtype=float)
    values = _statement_row_values(table, label)
    dates = pd.to_datetime(values.index, errors="coerce")
    clean = pd.Series(pd.to_numeric(values, errors="coerce").to_numpy(), index=dates)
    clean = clean.loc[~clean.index.isna()].dropna()
    return clean.groupby(level=0).first().sort_index()


def _piotroski_statement_inputs(
    income: pd.DataFrame,
    balance: pd.DataFrame,
    cashflow: pd.DataFrame,
) -> tuple[dict[str, float], dict[str, float], pd.Timestamp | None, pd.Timestamp | None, list[str]]:
    """Derive comparable Piotroski inputs from two matching annual statement periods."""
    income_rows = {
        "net_income": ("Net Income", "Net Income Common Stockholders"),
        "revenue": ("Total Revenue", "Operating Revenue"),
        "gross_profit": ("Gross Profit",),
    }
    balance_rows = {
        "assets": ("Total Assets",),
        "current_assets": ("Current Assets",),
        "current_liabilities": ("Current Liabilities",),
        "debt": ("Total Debt", "Long Term Debt"),
        "shares": ("Ordinary Shares Number", "Common Stock Shares Outstanding", "Basic Average Shares", "Share Issued"),
    }
    cash_rows = {"operating_cash_flow": ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities")}
    sources = {
        **{name: _statement_series(income, aliases) for name, aliases in income_rows.items()},
        **{name: _statement_series(balance, aliases) for name, aliases in balance_rows.items()},
        **{name: _statement_series(cashflow, aliases) for name, aliases in cash_rows.items()},
    }
    missing_series = [name for name, series in sources.items() if series.empty]
    date_sets = [set(series.index) for series in sources.values() if not series.empty]
    periods = sorted(set.intersection(*date_sets)) if not missing_series else []
    if len(periods) < 2:
        missing = missing_series or ["deux périodes annuelles comparables communes"]
        return {}, {}, None, None, missing

    prior_period, current_period = periods[-2], periods[-1]

    def ratios(period: pd.Timestamp) -> tuple[dict[str, float], list[str]]:
        raw = {name: float(series.loc[period]) for name, series in sources.items()}
        missing: list[str] = []
        values: dict[str, float] = {}
        if raw["assets"] > 0:
            values["roa"] = raw["net_income"] / raw["assets"]
            values["leverage"] = raw["debt"] / raw["assets"]
            values["asset_turnover"] = raw["revenue"] / raw["assets"]
        else:
            missing.extend(["roa", "leverage", "asset_turnover"])
        if raw["revenue"] != 0:
            values["gross_margin"] = raw["gross_profit"] / raw["revenue"]
        else:
            missing.append("gross_margin")
        if raw["current_liabilities"] != 0:
            values["current_ratio"] = raw["current_assets"] / raw["current_liabilities"]
        else:
            missing.append("current_ratio")
        if raw["shares"] > 0:
            values["shares"] = raw["shares"]
        else:
            missing.append("shares")
        values["operating_cash_flow"] = raw["operating_cash_flow"]
        values["net_income"] = raw["net_income"]
        return values, missing

    prior, prior_missing = ratios(prior_period)
    current, current_missing = ratios(current_period)
    missing = sorted(set(current_missing + [name for name in prior_missing if name != "operating_cash_flow"]))
    return current, prior, current_period, prior_period, missing


def _historical_growth(series: pd.Series) -> float | None:
    values = series.dropna().sort_index()
    if len(values) < 2:
        return None
    previous, current = float(values.iloc[-2]), float(values.iloc[-1])
    days = (pd.Timestamp(values.index[-1]) - pd.Timestamp(values.index[-2])).days
    if previous <= 0 or current <= 0 or days < 300:
        return None
    growth = (current / previous) ** (365.25 / days) - 1
    return float(growth) if np.isfinite(growth) else None


def _financial_assumptions(
    income: pd.DataFrame, balance: pd.DataFrame, cashflow: pd.DataFrame,
) -> dict[str, object]:
    assumptions: dict[str, object] = {
        "tax_rate": None, "tax_period": None, "debt_cost": None, "debt_period": None,
        "growth": None, "growth_source": None,
    }
    tax_snapshot = _statement_snapshot(
        income,
        {"pretax": ("Pretax Income", "Income Before Tax"), "tax": ("Tax Provision", "Income Tax Expense")},
    )
    if tax_snapshot is not None:
        values, period = tax_snapshot
        if values["pretax"] > 0:
            rate = values["tax"] / values["pretax"]
            if np.isfinite(rate) and 0 <= rate <= 0.60:
                assumptions["tax_rate"] = float(rate)
                assumptions["tax_period"] = period

    interest_snapshot = _statement_snapshot(income, {"interest": ("Interest Expense",)})
    debt_series = _statement_series(balance, ("Total Debt",))
    if debt_series.empty:
        long_term = _statement_series(balance, ("Long Term Debt",))
        short_term = _statement_series(balance, ("Short Term Debt",))
        if not long_term.empty:
            debt_series = long_term.add(short_term, fill_value=0)
    if interest_snapshot is not None and not debt_series.empty:
        interest_values, period = interest_snapshot
        available_debt = debt_series.loc[debt_series.index <= period].tail(2)
        average_debt = float(available_debt.mean()) if not available_debt.empty else 0.0
        if average_debt > 0:
            cost = abs(interest_values["interest"]) / average_debt
            if np.isfinite(cost) and 0 <= cost <= 0.30:
                assumptions["debt_cost"] = float(cost)
                assumptions["debt_period"] = period

    free_cash_flow = _statement_series(cashflow, ("Free Cash Flow", "freeCashFlow"))
    if free_cash_flow.empty:
        operating = _statement_series(cashflow, ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities"))
        capex = _statement_series(cashflow, ("Capital Expenditure", "Capital Expenditures"))
        if not operating.empty and not capex.empty:
            free_cash_flow = operating.add(capex, fill_value=np.nan)
    growth = _historical_growth(free_cash_flow)
    growth_source = "croissance annuelle historique du flux de trésorerie disponible"
    if growth is None:
        growth = _historical_growth(_statement_series(income, ("Total Revenue", "Operating Revenue")))
        growth_source = "croissance annuelle historique du chiffre d'affaires"
    if growth is not None:
        assumptions["growth"] = float(growth)
        assumptions["growth_source"] = growth_source
    return assumptions


st.session_state.setdefault("api_keys", {})
st.session_state.setdefault("credential_vault_loaded", False)
st.session_state.setdefault("credential_vault_ready", False)
st.session_state.setdefault("credential_vault_message", "")
st.session_state.setdefault("api_key_test_results", {})
if not st.session_state.credential_vault_loaded:
    try:
        session_keys = dict(st.session_state.api_keys)
        vault_keys = load_credentials(KEY_LABELS)
        migration_failures: list[str] = []
        for label, value in session_keys.items():
            if value and label not in vault_keys:
                try:
                    save_credential(label, value)
                    vault_keys[label] = value
                except CredentialStoreError:
                    migration_failures.append(label)
        st.session_state.api_keys.update(vault_keys)
        if migration_failures:
            st.session_state.credential_vault_message = (
                "Certaines clés de la session n'ont pas pu être copiées au trousseau : "
                + ", ".join(migration_failures)
                + ". Enregistrez-les à nouveau depuis cette page."
            )
        else:
            st.session_state.credential_vault_message = credential_backend_label()
            st.session_state.credential_vault_ready = True
    except CredentialStoreError as exc:
        st.session_state.credential_vault_message = str(exc)
    st.session_state.credential_vault_loaded = True
default_ticker = st.query_params.get("ticker", "AAPL").strip().upper()
if not is_market_symbol(default_ticker):
    default_ticker = "AAPL"
st.session_state.setdefault("ticker", default_ticker)
st.session_state.setdefault("settings_default_period", "5y")
st.session_state.setdefault("analysis_period", st.session_state.settings_default_period)
st.session_state.setdefault("settings_minimum_rows", 60)
st.session_state.setdefault("settings_timeout", 20)
st.session_state.setdefault("settings_eodhd_exchange", "US")
st.session_state.setdefault("settings_analysis_currency", "Auto (devise du titre)")
st.session_state.setdefault("settings_manual_fx_rate", None)
st.session_state.setdefault("settings_manual_fx_source", "USD")

search_controls = st.container()
overview, valuation_tab, technical_tab, risk_tab, portfolio_tab, kronos_tab, zen_tab, settings_tab, export_tab = st.tabs(
    ["Vue d'ensemble", "Fondamentale & DCF", "Analyse technique", "QuantStats", "Portefeuilles", "Prévision Kronos", "Zen Recherche (Europe & Inde)", "Réglages & données", "Télécharger les données"]
)

with settings_tab:
    st.subheader("Réglages des données")
    st.caption("Ces réglages s'appliquent à la session en cours. Les clés API sont gardées dans le trousseau sécurisé du système, jamais dans les fichiers du projet.")
    with st.form("data_settings_form"):
        setting_cols = st.columns(3)
        with setting_cols[0]:
            settings_default_period = st.selectbox(
                "Période d'analyse par défaut", ["1y", "2y", "5y", "10y", "max"],
                key="settings_default_period",
            )
            settings_minimum_rows = st.number_input(
                "Lignes de cours valides minimum", min_value=10, max_value=252,
                step=10, key="settings_minimum_rows",
                help="Une source qui renvoie moins de lignes valides est ignorée. 60 observations permettent de chauffer les indicateurs et les moteurs de portefeuille.",
            )
        with setting_cols[1]:
            settings_timeout = st.number_input(
                "Délai maximal par source (secondes)", min_value=3, max_value=120,
                step=1, key="settings_timeout",
            )
            settings_eodhd_exchange = st.text_input(
                "Suffixe de bourse EODHD par défaut", key="settings_eodhd_exchange",
                help="Utilisé seulement si le ticker ne contient pas déjà un suffixe. Exemples : US, PA, LSE, TO.",
            )
        with setting_cols[2]:
            settings_analysis_currency = st.selectbox(
                "Devise d'analyse", ["Auto (devise du titre)", "EUR", "USD", "GBP", "CHF", "JPY", "CAD", "AUD", "SEK", "NOK", "DKK", "PLN", "CNY"],
                key="settings_analysis_currency",
                help="Une conversion BCE est appliquée aux montants affichés et au DCF. Les états publiés restent consultables dans leur devise d'origine.",
            )
            settings_manual_fx_source = st.selectbox(
                "Devise source du taux manuel",
                ["USD", "EUR", "GBP", "CHF", "JPY", "CAD", "AUD", "SEK", "NOK", "DKK", "PLN", "CNY"],
                key="settings_manual_fx_source",
                help="Le taux manuel ne s'applique que si la devise source détectée et la devise d'analyse correspondent à cette paire.",
            )
            settings_manual_fx_rate = st.number_input(
                "Taux manuel (1 devise source → devise d'analyse)", value=None,
                min_value=0.000001, max_value=1_000_000.0, step=0.01, format="%.6f",
                key="settings_manual_fx_rate",
                help="Facultatif : utilisé seulement si aucune conversion BCE n'est disponible, ou pour remplacer le taux BCE.",
            )
        save_data_settings = st.form_submit_button("Enregistrer les réglages de données")
    if save_data_settings:
        st.session_state.analysis_period = settings_default_period
        st.toast("Réglages de données enregistrés pour cette session.")
        st.rerun()

    st.divider()
    st.subheader("Clés des fournisseurs")
    if st.session_state.credential_vault_ready:
        st.success(f"Trousseau sécurisé actif : {st.session_state.credential_vault_message}. Les clés restent disponibles après fermeture de l'application.")
    else:
        st.warning("La persistance sécurisée n'est pas confirmée pour toutes les clés. Les clés concernées restent dans la session en cours ; elles ne seront pas écrites en clair dans un fichier.")
        st.caption(st.session_state.credential_vault_message)
    st.caption("Les fournisseurs sans clé restent actifs. Un champ masqué laissé vide conserve la clé existante.")
    existing_keys = dict(st.session_state.get("api_keys", {}))
    with st.form("api_keys_form", clear_on_submit=True):
        key_cols = st.columns(2)
        entered_keys: dict[str, str] = {}
        clear_keys: dict[str, bool] = {}
        for index, label in enumerate(KEY_LABELS):
            with key_cols[index % 2]:
                entered_keys[label] = st.text_input(
                    label, type="password", key=f"api_key_entry_{index}",
                    placeholder="Déjà configurée : saisir une nouvelle clé pour la remplacer"
                    if existing_keys.get(label) else "Clé facultative",
                )
                clear_keys[label] = st.checkbox(
                    f"Supprimer la clé {label}", value=False, key=f"api_key_clear_{index}",
                    disabled=not bool(existing_keys.get(label)),
                )
        apply_keys = st.form_submit_button("Enregistrer les clés API")
    if apply_keys:
        updated_keys = dict(existing_keys)
        saved_count = 0
        failed_changes: list[str] = []
        for label, value in entered_keys.items():
            if clear_keys[label]:
                try:
                    if st.session_state.credential_vault_ready:
                        delete_credential(label)
                    updated_keys.pop(label, None)
                    st.session_state.api_key_test_results.pop(label, None)
                except CredentialStoreError:
                    failed_changes.append(label)
            elif value.strip():
                updated_keys[label] = value.strip()
                st.session_state.api_key_test_results.pop(label, None)
                try:
                    save_credential(label, value.strip())
                    saved_count += 1
                    st.session_state.credential_vault_ready = True
                    st.session_state.credential_vault_message = credential_backend_label()
                except CredentialStoreError:
                    failed_changes.append(label)
                st.session_state.api_key_test_results[label] = test_provider_key(
                    label, value.strip(), timeout=min(8, int(st.session_state.settings_timeout)),
                )
        st.session_state.api_keys = updated_keys
        st.cache_data.clear()
        if failed_changes:
            st.session_state.credential_vault_ready = False
            st.session_state.credential_vault_message = (
                "Échec d'enregistrement sécurisé pour : " + ", ".join(failed_changes)
                + ". Ces clés restent en mémoire pour cette session."
            )
        elif saved_count:
            st.toast("Clés enregistrées dans le trousseau sécurisé.")
        else:
            st.toast("Clés API mises à jour.")
        st.rerun()
    active_keys = sorted(label for label, value in existing_keys.items() if value)
    st.caption("Clés enregistrées : " + (", ".join(active_keys) if active_keys else "aucune"))
    st.markdown("**Tester une clé enregistrée**")
    st.caption("Toute clé nouvellement saisie est testée à l'enregistrement. Le bouton Tester refait une petite requête de lecture. « Réponse reçue » confirme seulement le point de contrôle utilisé ; les autres produits, symboles ou forfaits peuvent refuser l'accès. Les fournisseurs qui imposent une clé dans l'URL peuvent l'exposer à des journaux réseau ; les fournisseurs qui acceptent un en-tête sont appelés avec cet en-tête.")
    status_labels = {
        "accepted": "Réponse reçue", "invalid": "Refusée", "limited": "Accès limité",
        "unknown": "Non confirmé", "error": "Erreur de connexion", "missing": "Non configurée",
    }
    test_columns = st.columns(2)
    for index, label in enumerate(KEY_LABELS):
        with test_columns[index % 2]:
            test_col, status_col = st.columns([1, 2])
            with test_col:
                test_clicked = st.button("Tester", key=f"test_api_key_{index}", disabled=not bool(existing_keys.get(label)))
            if test_clicked:
                st.session_state.api_key_test_results[label] = test_provider_key(label, existing_keys.get(label, ""))
            test_result = st.session_state.api_key_test_results.get(label)
            with status_col:
                if test_result:
                    st.caption(f"{label} · {status_labels.get(test_result['status'], 'Non confirmé')}")
                else:
                    st.caption(f"{label} · à vérifier" if existing_keys.get(label) else f"{label} · non configurée")
            if test_result:
                st.caption(test_result["message"])
    with st.expander("Sources de marché prises en charge"):
        st.write(" · ".join(PROVIDERS))
    st.info("Les contrôles de qualité des cours, devises, classes de titres et états reçus apparaissent plus bas après le chargement des données.")


with zen_tab:
    zen_sub_europe, zen_sub_india = st.tabs(["◈ Zen Marché Européen", "🇮🇳 Archive Indienne NSE"])

    with zen_sub_europe:
        st.subheader("Recherche européenne")
        st.write("Explorez les actions européennes, le portefeuille papier et les simulations dans le portail Zen Europe.")
        st.link_button("Voir les connecteurs", f"{portal_url}/integrations.html")

    with zen_sub_india:
        st.subheader("Recherche point-in-time des actions indiennes")
        st.caption(
            "Cette page se connecte en lecture seule à l'archive locale de Zen. Elle expose ses recherches "
            "fondamentales, dépôts NSE, cours et historiques de marché sans mélanger ces données à celles "
            "des fournisseurs habituels de l'application."
        )
        st.info(
            "Clonez le dépôt [mnshah3/zen](https://github.com/mnshah3/zen) sur votre ordinateur, installez ses dépendances "
            "dans son propre environnement et exécutez `python -m jobs.rebuild_db` dans ce dossier. "
            "Saisissez ensuite le chemin de sa racine ci-dessous. "
            "La base doit se trouver dans `data/zen.duckdb`."
        )

        with st.form("zen_research_form"):
            zen_path = st.text_input(
                "Chemin local du dépôt Zen",
                value=os.getenv("ZEN_REPOSITORY_PATH", ""),
                placeholder="/chemin/vers/zen",
                key="zen_repository_path",
            )
            control_cols = st.columns(3)
            with control_cols[0]:
                zen_query_type = st.selectbox("Données à consulter", ZEN_QUERY_TYPES, key="zen_query_type")
                zen_symbol = st.text_input(
                    "Symbole NSE",
                    placeholder="RELIANCE",
                    key="zen_symbol",
                    help="Utilisez le symbole NSE sans suffixe, par exemple RELIANCE ou TCS.",
                )
            with control_cols[1]:
                zen_use_as_of = st.checkbox(
                    "Limiter aux informations connues à une date historique",
                    value=False,
                    key="zen_use_as_of",
                )
                zen_as_of = st.date_input(
                    "Date d'arrêté",
                    value=pd.Timestamp.now().date(),
                    key="zen_as_of",
                    help="Utilisée si la case de date historique est activée.",
                )
                zen_periods = st.number_input(
                    "Nombre de périodes financières",
                    min_value=1,
                    max_value=20,
                    value=8,
                    key="zen_periods",
                )
            with control_cols[2]:
                zen_today = pd.Timestamp.now().date()
                zen_start = st.date_input(
                    "Début des cours ou dépôts",
                    value=(pd.Timestamp.now() - pd.Timedelta(days=365)).date(),
                    key="zen_start_date",
                )
                zen_end = st.date_input("Fin des cours ou dépôts", value=zen_today, key="zen_end_date")
                zen_years = st.number_input(
                    "Années d'historique P/E",
                    min_value=1,
                    max_value=10,
                    value=5,
                    key="zen_years",
                )
            zen_submitted = st.form_submit_button("Vérifier l'archive et consulter", type="primary")

        if zen_submitted:
            st.session_state.zen_last_result = None
            st.session_state.zen_last_error = None
            try:
                zen_archive = fetch_zen_archive(zen_path)
                if zen_query_type in {"Cours quotidiens", "Dépôts NSE"} and zen_end < zen_start:
                    raise ZenIntegrationError("La date de fin doit être postérieure à la date de début.")
                zen_payload = query_zen_archive(
                    zen_archive,
                    zen_query_type,
                    symbol=zen_symbol,
                    as_of=zen_as_of if zen_use_as_of else None,
                    start=zen_start,
                    end=zen_end,
                    periods=int(zen_periods),
                    years=int(zen_years),
                )
                st.session_state.zen_last_result = {
                    "query_type": zen_query_type,
                    "symbol": zen_symbol.strip().upper(),
                    "as_of": zen_as_of.isoformat() if zen_use_as_of else None,
                    "coverage": zen_archive.coverage,
                    "tables": zen_archive.tables,
                    "database": str(zen_archive.database),
                    "payload": zen_payload,
                }
            except ZenIntegrationError as exc:
                st.session_state.zen_last_error = str(exc)
            except Exception as exc:
                st.session_state.zen_last_error = f"La connexion Zen a échoué : {exc}"

        if st.session_state.get("zen_last_error"):
            st.error(st.session_state.zen_last_error)

        zen_result = st.session_state.get("zen_last_result")
        if zen_result:
            st.success("Archive connectée. La base DuckDB est consultée en lecture seule.")
            zen_metrics = st.columns(4)
            zen_coverage = zen_result["coverage"]
            zen_metrics[0].metric("Premier cours", zen_coverage["premier_cours"] or "—")
            zen_metrics[1].metric("Dernier cours", zen_coverage["dernier_cours"] or "—")
            zen_metrics[2].metric("Séances", f"{zen_coverage['séances']:,}")
            zen_metrics[3].metric("Sociétés", f"{zen_coverage['sociétés']:,}")
            st.caption(
                f"Résultat : {zen_result['query_type']} · symbole : {zen_result['symbol'] or 'marché entier'} · "
                f"date d'arrêté : {zen_result['as_of'] or 'dernière information disponible dans l’archive'} · "
                f"tables détectées : {', '.join(zen_result['tables'])} · archive : {zen_result['database']}"
            )
            zen_payload = zen_result["payload"]
            zen_tables: list[tuple[str, pd.DataFrame]] = []
            if isinstance(zen_payload, list) and (not zen_payload or all(isinstance(item, dict) for item in zen_payload)):
                zen_tables.append(("Résultats", pd.DataFrame(zen_payload)))
            elif isinstance(zen_payload, dict):
                for key, value in zen_payload.items():
                    if isinstance(value, list) and (not value or all(isinstance(item, dict) for item in value)):
                        zen_tables.append((str(key), pd.DataFrame(value)))
                zen_summary = {
                    key: value for key, value in zen_payload.items()
                    if not isinstance(value, list)
                }
                if zen_summary:
                    st.json(zen_summary)
            if zen_tables:
                for table_index, (table_name, table_frame) in enumerate(zen_tables):
                    st.markdown(f"**{table_name.replace('_', ' ').capitalize()}**")
                    if table_frame.empty:
                        st.info("Aucune ligne disponible pour cette recherche et cette date.")
                        continue
                    if table_name == "rows" and {"date", "close"}.issubset(table_frame.columns):
                        chart_dates = pd.to_datetime(table_frame["date"], errors="coerce")
                        chart_values = pd.to_numeric(table_frame["close"], errors="coerce")
                        chart = pd.DataFrame({"Clôture NSE": chart_values.to_numpy()}, index=chart_dates)
                        st.line_chart(chart.dropna(), height=260)
                    st.dataframe(table_frame, width="stretch", hide_index=True)
                    st.download_button(
                        f"Télécharger {table_name.replace('_', ' ')} en CSV",
                        table_frame.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"zen_{zen_result['query_type'].lower().replace(' ', '_')}_{table_index + 1}.csv",
                        mime="text/csv",
                        key=f"zen_csv_{table_index}_{zen_result['query_type']}",
                    )
            elif not isinstance(zen_payload, dict):
                st.json(zen_payload)
            elif not zen_tables:
                st.json(zen_payload)
            st.download_button(
                "Télécharger le résultat complet en JSON",
                json.dumps(zen_payload, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
                file_name=f"zen_{zen_result['query_type'].lower().replace(' ', '_')}.json",
                mime="application/json",
                key=f"zen_json_{zen_result['query_type']}",
            )
            st.caption(
                "Les cours Zen sont rapportés tels que négociés et ne sont pas ajustés des divisions ou attributions d'actions. "
                "Les sorties de ce module restent séparées de l'analyse des autres marchés."
            )

with st.sidebar:
    st.header("Paramètres")
    st.caption("Clés API et réglages de données : onglet « Réglages & données ».")
    api_keys = st.session_state.get("api_keys", {})


def select_asset(asset: AssetChoice) -> None:
    st.session_state.ticker = asset.symbol
    st.session_state.active_asset_name = asset.name
    st.session_state.asset_candidates = ()


st.session_state.setdefault("asset_query", st.session_state.ticker)
with search_controls:
    with st.form("search_form", clear_on_submit=False):
        search_col, period_col, submit_col = st.columns([4, 2, 1.55], vertical_alignment="bottom")
        with search_col:
            search_query = st.text_input(
                "Nom de société, ticker ou ISIN",
                key="asset_query",
                placeholder="Air Liquide, AAPL, FR0000121014",
                max_chars=MAX_ASSET_QUERY,
            )
        with period_col:
            period = st.selectbox("Période d'analyse", ["1y", "2y", "5y", "10y", "max"], key="analysis_period")
        with submit_col:
            submitted = st.form_submit_button("Rechercher", type="primary")
    if submitted:
        st.session_state.asset_search_error = ""
        st.session_state.asset_candidates = ()
        st.session_state.pop("asset_pick", None)
        if not search_query.strip():
            st.session_state.asset_search_error = "Saisissez un nom de société, un ticker ou un code ISIN."
        else:
            with st.spinner("Recherche de la cotation…"):
                result = search_assets(search_query)
            if result.automatic:
                select_asset(result.matches[0])
            elif result.matches:
                st.session_state.asset_candidates = result.matches
            elif result.provider_unavailable:
                st.session_state.asset_search_error = "La recherche externe est indisponible. Réessayez ou saisissez le ticker exact."
            else:
                st.session_state.asset_search_error = "Aucun actif trouvé. Vérifiez le nom, le ticker ou le code ISIN."

    if error := st.session_state.get("asset_search_error"):
        st.warning(error)
    if candidates := st.session_state.get("asset_candidates"):
        choice = st.selectbox(
            "Cotation à analyser", candidates, format_func=lambda asset: asset.label,
            index=None, placeholder="Sélectionnez le symbole et la place boursière", key="asset_pick",
        )
        if st.button("Analyser cette cotation", key="confirm_asset", disabled=choice is None):
            select_asset(choice)
            st.rerun()
    symbol = st.session_state.ticker
    asset_name = st.session_state.get("active_asset_name", symbol)
    st.caption(f"Analyse de {asset_name} · {symbol}" if asset_name != symbol else f"Analyse de {symbol}")

keys = _key_tuple(api_keys)
try:
    with st.spinner(f"Récupération des données de {symbol}…"):
        provider, prices, adjustment_basis = fetch_history(
            symbol, period, keys, int(st.session_state.settings_minimum_rows),
            int(st.session_state.settings_timeout), st.session_state.settings_eodhd_exchange,
        )
except (DataUnavailableError, ValueError) as exc:
    st.error(f"Données indisponibles : {exc}")
    st.info("Vérifiez le ticker, la connexion et les réglages de l'onglet « Réglages & données ». Les sources avec clé sont utilisées après Yahoo Finance.")
    with settings_tab:
        st.error("Aucun historique n'a satisfait le minimum demandé. Les diagnostics de données ne peuvent pas être affichés avant la réception d'un historique valide.")
    for tab in (overview, valuation_tab, technical_tab, risk_tab, portfolio_tab, kronos_tab, export_tab):
        with tab:
            st.info("Chargez un historique valide pour utiliser cette analyse.")
    st.stop()

source_data = add_indicators(prices)
fundamentals = fetch_fundamentals(symbol, keys)
annual_statements = fetch_statements(symbol, "annual", keys)
income = annual_statements.get("income", pd.DataFrame())
balance = annual_statements.get("balance", pd.DataFrame())
cashflow = annual_statements.get("cashflow", pd.DataFrame())
source_currency_raw = str(fundamentals.get("currency") or "")
if source_currency_raw:
    source_currency, quote_unit_factor = normalize_currency_code(source_currency_raw)
else:
    source_currency, quote_unit_factor = "Devise locale", 1.0
requested_currency = st.session_state.settings_analysis_currency
analysis_currency = source_currency if requested_currency.startswith("Auto") else requested_currency
fx_result: FXRate | None = None
fx_factor = 1.0
currency_conversion_issue: str | None = None
manual_fx_note: str | None = None
manual_fx_applied = False
manual_fx_rate = st.session_state.get("settings_manual_fx_rate")
manual_fx_source = st.session_state.get("settings_manual_fx_source", "USD")
if analysis_currency != source_currency:
    manual_pair_matches = (
        not requested_currency.startswith("Auto")
        and manual_fx_source == source_currency
        and requested_currency == analysis_currency
    )
    if manual_pair_matches and manual_fx_rate is not None and _safe_float(manual_fx_rate, 0.0) > 0:
        fx_factor = float(manual_fx_rate)
        manual_fx_applied = True
    else:
        fx_result = fetch_fx_rate(source_currency, analysis_currency)
        if fx_result is not None:
            fx_factor = fx_result.rate
            if manual_fx_rate is not None and _safe_float(manual_fx_rate, 0.0) > 0:
                manual_fx_note = (
                    f"Le taux manuel {manual_fx_source} → {requested_currency} n'a pas été appliqué à "
                    f"{source_currency} → {analysis_currency} ; le taux BCE est utilisé."
                )
        else:
            currency_conversion_issue = (
                f"Aucun taux BCE récent n'est disponible pour {source_currency} → {analysis_currency}. "
                f"Saisissez un taux manuel explicitement associé à {source_currency} → {analysis_currency} "
                "ou choisissez la devise de cotation."
            )
            analysis_currency = source_currency
quote_conversion_factor = quote_unit_factor * fx_factor

statement_currency_raw = str(fundamentals.get("financial_currency") or "").strip()
if statement_currency_raw:
    statement_currency, statement_unit_factor = normalize_currency_code(statement_currency_raw)
else:
    statement_currency, statement_unit_factor = "", 1.0
statement_currency_label = statement_currency or "inconnue"
statement_fx_result: FXRate | None = None
statement_conversion_issue: str | None = None
manual_statement_fx_applied = False
if not statement_currency:
    statement_conversion_factor: float | None = None
    statement_conversion_issue = (
        "La devise de publication des états n'est pas fournie par la source. "
        "Les montants restent dans la table reçue et ne sont pas injectés dans le DCF."
    )
elif statement_currency == analysis_currency:
    statement_conversion_factor: float | None = statement_unit_factor
elif (
    manual_fx_rate is not None
    and _safe_float(manual_fx_rate, 0.0) > 0
    and manual_fx_source == statement_currency
    and not requested_currency.startswith("Auto")
    and requested_currency == analysis_currency
):
    statement_conversion_factor = float(manual_fx_rate) * statement_unit_factor
    manual_statement_fx_applied = True
else:
    statement_fx_result = fetch_fx_rate(statement_currency, analysis_currency)
    if statement_fx_result is not None:
        statement_conversion_factor = statement_fx_result.rate * statement_unit_factor
    else:
        statement_conversion_factor = None
        statement_conversion_issue = (
            f"Aucun taux de conversion récent n'est disponible pour les états "
            f"{statement_currency} → {analysis_currency}. Les états sont affichés dans leur devise publiée "
            "et les montants correspondants ne sont pas injectés automatiquement dans le DCF."
        )
if (
    manual_fx_rate is not None
    and _safe_float(manual_fx_rate, 0.0) > 0
    and not manual_fx_applied
    and not manual_statement_fx_applied
    and not manual_fx_note
):
    manual_fx_note = (
        f"Le taux manuel configuré pour {manual_fx_source} → {requested_currency} n'a pas été appliqué : "
        "la paire ne correspond pas à une conversion nécessaire pour les données chargées."
    )
data = source_data.copy()
price_columns = [
    "open", "high", "low", "close", "sma20", "sma50", "bb_upper", "bb_lower",
    "macd", "macd_signal", "atr", "vwap", "tenkan", "kijun", "senkou_a", "senkou_b",
    "wma20", "wma50",
]
if quote_conversion_factor != 1.0:
    for column in price_columns:
        if column in data:
            data[column] = data[column] * quote_conversion_factor
last = data.iloc[-1]
previous = data.iloc[-2]
change = last.close / previous.close - 1 if previous.close else np.nan
currency = analysis_currency
raw_market_price = _safe_float(fundamentals.get("price"), float(source_data.close.iloc[-1])) or float(source_data.close.iloc[-1])
market_price = raw_market_price * quote_conversion_factor
shares_outstanding = fundamentals.get("shares")
raw_market_cap = fundamentals.get("market_cap")
market_cap = _safe_float(raw_market_cap, np.nan) * fx_factor if raw_market_cap is not None else None
share_class_review = _share_class_review(
    symbol, fundamentals.get("company", symbol), raw_market_price * quote_unit_factor,
    raw_market_cap, shares_outstanding,
)

reported_fcf_snapshot = _statement_snapshot(cashflow, {"fcf": ("Free Cash Flow", "freeCashFlow")})
reported_fcf = reported_fcf_snapshot[0]["fcf"] if reported_fcf_snapshot is not None else None
reported_fcf_period = reported_fcf_snapshot[1] if reported_fcf_snapshot is not None else None
if reported_fcf is None:
    cashflow_components = _statement_snapshot(
        cashflow,
        {
            "operating_cash_flow": ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities"),
            "capital_expenditure": ("Capital Expenditure", "Capital Expenditures"),
        },
    )
    if cashflow_components is not None:
        component_values, reported_fcf_period = cashflow_components
        reported_fcf = component_values["operating_cash_flow"] + component_values["capital_expenditure"]
revenue_latest = _statement_value(income, ("Total Revenue", "Operating Revenue"))
net_income_latest = _statement_value(income, ("Net Income", "Net Income Common Stockholders"))
ebit_latest = _statement_value(income, ("EBIT", "Operating Income"))
capital_structure_snapshot = _statement_snapshot(
    balance,
    {
        "debt": ("Total Debt", "Long Term Debt"),
        "cash": ("Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"),
    },
)
capital_structure_period: pd.Timestamp | None = None
if capital_structure_snapshot is not None:
    capital_structure_values, capital_structure_period = capital_structure_snapshot
    debt_latest = capital_structure_values["debt"]
    cash_latest = capital_structure_values["cash"]
else:
    debt_latest = _statement_value(balance, ("Total Debt", "Long Term Debt"))
    cash_latest = _statement_value(balance, ("Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"))
if debt_latest is None:
    profile_debt = _safe_float(fundamentals.get("total_debt"), np.nan)
    debt_latest = profile_debt * quote_conversion_factor if np.isfinite(profile_debt) else None
if cash_latest is None:
    profile_cash = _safe_float(fundamentals.get("cash"), np.nan)
    cash_latest = profile_cash * quote_conversion_factor if np.isfinite(profile_cash) else None

statement_multiplier = statement_conversion_factor
reported_fcf = float(reported_fcf) * statement_multiplier if reported_fcf is not None and statement_multiplier is not None else None
revenue_latest = float(revenue_latest) * statement_multiplier if revenue_latest is not None and statement_multiplier is not None else None
net_income_latest = float(net_income_latest) * statement_multiplier if net_income_latest is not None and statement_multiplier is not None else None
ebit_latest = float(ebit_latest) * statement_multiplier if ebit_latest is not None and statement_multiplier is not None else None
debt_latest = float(debt_latest) * statement_multiplier if debt_latest is not None and statement_multiplier is not None else None
cash_latest = float(cash_latest) * statement_multiplier if cash_latest is not None and statement_multiplier is not None else None
financial_assumptions = _financial_assumptions(income, balance, cashflow)
st.session_state["dcf_analysis_summary"] = None

st.caption(
    f"**{symbol}** · Source de cours : {provider} · Historique jusqu'au {data.index[-1].date()} · "
    f"Ajustement des cours : {adjustment_basis} · Données indicatives, non garanties"
)
with st.expander("Journal des sources et alertes de qualité"):
    source_rows = [
        {"Donnée": "Cours OHLCV", "Source": provider, "Date reçue": str(data.index[-1].date()), "Devise": f"{source_currency_raw or source_currency} → {currency}", "Traitement": adjustment_basis},
        {"Donnée": "Indicateurs techniques et confluence", "Source": provider, "Date reçue": str(data.index[-1].date()), "Devise": f"{source_currency_raw or source_currency} → {currency}", "Traitement": "Calculés localement à partir de l'historique OHLCV indiqué ci-dessus"},
        {"Donnée": "Profil / cotation", "Source": "Yahoo Finance", "Date reçue": "non fournie par le profil", "Devise": f"{source_currency_raw or source_currency} → {currency}", "Traitement": "Conversion d'unité et de change affichée"},
        {"Donnée": "États financiers", "Source": "Yahoo Finance, complété par FMP si configuré", "Date reçue": _latest_statement_date((income, balance, cashflow)), "Devise": f"{statement_currency_label} → {currency}" if statement_conversion_factor is not None else statement_currency_label, "Traitement": "Conversion appliquée une seule fois" if statement_conversion_factor is not None else "Montants sources conservés"},
        {"Donnée": "Ratios et hypothèses financières", "Source": "Calcul local à partir des états Yahoo Finance / FMP", "Date reçue": _latest_statement_date((income, balance, cashflow)), "Devise": statement_currency_label, "Traitement": "Ratios calculés sur les montants sources ; flux du DCF convertis séparément si un taux est disponible"},
    ]
    if fx_result is not None:
        source_rows.append({"Donnée": "Change cotation → analyse", "Source": fx_result.source, "Date reçue": str(fx_result.observed_on.date()), "Devise": f"{source_currency}/{currency}", "Traitement": f"Taux {fx_result.rate:.6f}"})
    elif manual_fx_applied:
        source_rows.append({"Donnée": "Change cotation → analyse", "Source": "Taux saisi par l'utilisateur", "Date reçue": "date non fournie", "Devise": f"{source_currency}/{currency}", "Traitement": f"Taux {fx_factor:.6f}"})
    if statement_fx_result is not None:
        source_rows.append({"Donnée": "Change états → analyse", "Source": statement_fx_result.source, "Date reçue": str(statement_fx_result.observed_on.date()), "Devise": f"{statement_currency}/{currency}", "Traitement": f"Taux {statement_fx_result.rate:.6f}"})
    elif manual_statement_fx_applied:
        source_rows.append({"Donnée": "Change états → analyse", "Source": "Taux saisi par l'utilisateur", "Date reçue": "date non fournie", "Devise": f"{statement_currency}/{currency}", "Traitement": f"Taux {_safe_float(manual_fx_rate):.6f}"})
    st.dataframe(pd.DataFrame(source_rows), width="stretch", hide_index=True)
    quality_findings = _price_data_quality_findings(prices)
    if quality_findings:
        for finding in quality_findings:
            st.warning(finding)
    else:
        st.success("Aucune anomalie évidente de fraîcheur, de trou long ou de variation journalière supérieure à 40 % n'a été détectée.")
if fx_result is not None:
    st.caption(
        f"Devise d'analyse : {currency} · Conversion {fx_result.source_currency} → {fx_result.target_currency} "
        f"au taux {fx_result.rate:.6f}, référence BCE du {fx_result.observed_on.date()}."
    )
elif manual_fx_applied:
    st.caption(f"Conversion manuelle utilisée : 1 {source_currency} = {fx_factor:.6f} {currency}.")
if quote_unit_factor != 1.0:
    st.caption(f"Cotation reçue en {source_currency_raw} : conversion d'unité appliquée ({quote_unit_factor:g} {source_currency} par unité reçue).")
if statement_fx_result is not None:
    st.caption(
        f"États convertis de {statement_currency} vers {currency} au taux {statement_fx_result.rate:.6f}, "
        f"référence BCE du {statement_fx_result.observed_on.date()}."
    )
if manual_fx_note:
    st.warning(manual_fx_note)
if currency_conversion_issue:
    st.warning(currency_conversion_issue)
if statement_conversion_issue:
    st.warning(statement_conversion_issue)
metric_cols = st.columns(4)
metric_cols[0].metric("Dernier cours", f"{last.close:,.2f} {currency}", f"{change:+.2%}")
metric_cols[1].metric("Performance période", f"{(last.close / data.close.iloc[0] - 1):+.2%}")
metric_cols[2].metric("RSI 14", f"{last.rsi:.1f}" if pd.notna(last.rsi) else "—")
metric_cols[3].metric("Signal de confluence", str(last.signal))

with overview:
    chart = go.Figure(go.Candlestick(
        x=data.index, open=data.open, high=data.high, low=data.low, close=data.close, name=symbol
    ))
    chart.add_trace(go.Scatter(x=data.index, y=data.sma20, name="Moyenne 20j", line={"color": "#aab4af", "width": 1.5}))
    chart.update_layout(height=490, margin={"l": 10, "r": 10, "t": 25, "b": 10},
                        xaxis_rangeslider_visible=False, template=chart_theme, legend_orientation="h")
    st.plotly_chart(chart, width="stretch")
    profile_left, profile_right = st.columns([1, 1])
    with profile_left:
        st.subheader("Profil de marché")
        profile_metrics = st.columns(2)
        profile_metrics[0].metric("Cours de marché", f"{market_price:,.2f} {currency}")
        profile_metrics[1].metric(
            "Actions en circulation",
            f"{_safe_float(shares_outstanding):,.0f}" if shares_outstanding else "Non communiqué",
        )
        profile_metrics[0].metric("Capitalisation", f"{_safe_float(market_cap):,.0f} {currency}" if market_cap else "Non communiquée")
        profile_metrics[1].metric("Bêta", f"{_safe_float(fundamentals.get('beta')):.2f}" if fundamentals.get("beta") else "Non communiqué")
        st.write(f"**Entreprise :** {fundamentals.get('company', symbol)}")
        st.write(f"**Secteur / industrie :** {fundamentals.get('sector', '—')} / {fundamentals.get('industry', '—')}")
        st.write(f"**Marché :** {fundamentals.get('exchange', '—')} · **Devise :** {currency}")
    with profile_right:
        st.subheader("Données fondamentales récentes")
        facts = [
            ("Chiffre d'affaires annuel", revenue_latest),
            ("Résultat net annuel", net_income_latest),
            ("EBIT annuel", ebit_latest),
            ("Flux de trésorerie disponible", reported_fcf),
            ("Dette totale", debt_latest),
            ("Trésorerie au bilan", cash_latest),
        ]
        fact_cols = st.columns(2)
        for index, (label, value) in enumerate(facts):
            fact_cols[index % 2].metric(label, f"{value:,.0f} {currency}" if value is not None else "Non communiqué")
        st.caption("Les lignes proviennent du dernier exercice annuel disponible ; leur date est visible dans les états financiers.")
    st.subheader("Historique de marché")
    recent = data[["close", "volume", "rsi", "macd", "atr"]].tail(8).copy()
    recent.index = recent.index.strftime("%Y-%m-%d")
    st.dataframe(recent.style.format({"close": "{:,.2f}", "volume": "{:,.0f}", "rsi": "{:.1f}", "macd": "{:.3f}", "atr": "{:.3f}"}, na_rep="—"), width="stretch")

with valuation_tab:
    st.subheader("États financiers publiés")
    frequency_label = st.radio("Périodicité", ["Annuel", "Trimestriel"], horizontal=True)
    selected_frequency = "annual" if frequency_label == "Annuel" else "quarterly"
    statements = annual_statements if selected_frequency == "annual" else fetch_statements(symbol, "quarterly", keys)
    statement_tabs = st.tabs(["Compte de résultat", "Bilan", "Flux de trésorerie"])
    for statement_tab, name, title in zip(
        statement_tabs,
        ("income", "balance", "cashflow"),
        ("Compte de résultat", "Bilan", "Flux de trésorerie"),
    ):
        with statement_tab:
            frame = statements.get(name, pd.DataFrame())
            _show_statement(
                title,
                frame,
                conversion_factor=statement_conversion_factor or 1.0,
                source_currency=statement_currency_label,
                target_currency=currency if statement_conversion_factor is not None else statement_currency_label,
            )
            if statement_conversion_issue:
                st.warning("Conversion indisponible : les montants du tableau restent dans leur devise publiée.")
            if not frame.empty:
                valid_dates = pd.to_datetime(frame.columns, errors="coerce").dropna()
                if len(valid_dates):
                    st.caption(
                        f"{len(valid_dates)} périodes disponibles · du {valid_dates.min().date()} "
                        f"au {valid_dates.max().date()} · source : Yahoo Finance, complétée par FMP si une clé API est configurée."
                    )
    st.caption(
        "La profondeur dépend de la source et du niveau d'accès du fournisseur. Yahoo Finance peut ne renvoyer que quelques exercices ; "
        "une clé FMP peut compléter l'historique, dans les limites de l'abonnement. Les libellés absents ne sont pas estimés."
    )

    st.divider()
    st.subheader("Valorisation DCF — hypothèses visibles et modifiables")
    st.caption(
        "Les hypothèses d'impôt, de coût de la dette et de croissance sont préremplies à partir des états disponibles. "
        "Les données manquantes restent vides et doivent être renseignées explicitement."
    )
    st.info(
        f"Devise de cotation : {source_currency} · devise des états : {statement_currency_label} · devise d'analyse : {currency}. "
        "Les montants des états affichés et réutilisés dans le DCF sont convertis une fois vers la devise d'analyse."
    )
    if share_class_review["needs_confirmation"]:
        st.warning(
            "Vérifiez la classe cotée et le nombre d'actions. "
            + "; ".join(share_class_review["details"])
            + ". L'application ne transforme pas automatiquement une classe A en classe B."
        )
    method_col, flow_col, shares_col = st.columns(3)
    with method_col:
        method = st.selectbox(
            "Approche", ["FCFF", "FCFE"],
            help="FCFF (flux avant financement) actualisé au WACC ; FCFE (flux après financement) actualisé au coût des capitaux propres.",
        )
    with flow_col:
        has_reported_fcfe = reported_fcf is not None and np.isfinite(reported_fcf)
        default_flow = float(reported_fcf) if method == "FCFE" and has_reported_fcfe else 0.0
        flow_label = f"Flux de trésorerie annuel de base — {method}"
        flow_help = (
            "Les états financiers fournissent un flux proche du FCFE (flux opérationnel + investissements)."
            if method == "FCFE" and has_reported_fcfe
            else "Le flux fourni par Yahoo/FMP est proche du FCFE. Il n'est pas réutilisé comme FCFF : saisissez un flux avant financement."
            if method == "FCFF"
            else "Aucun flux FCFE exploitable n'est disponible : saisissez une valeur vérifiée."
        )
        base_fcf = st.number_input(
            flow_label,
            value=default_flow,
            step=max(abs(default_flow) * .05, 1.0),
            format="%.2f",
            help=flow_help,
            key=f"dcf_base_cash_flow_{symbol}_{method}",
        )
        if reported_fcf_period is not None and has_reported_fcfe and method == "FCFE":
            st.caption(f"Flux de référence du dernier exercice disponible : {reported_fcf_period.date()}.")
        if method == "FCFF":
            fcff_flow_confirmed = st.checkbox(
                "Je confirme que le flux saisi est un FCFF avant financement",
                value=False,
                key=f"dcf_fcff_confirmed_{symbol}",
            )
        else:
            fcff_flow_confirmed = True
    with shares_col:
        base_shares = st.number_input(
            "Actions de référence publiées",
            value=max(_safe_float(shares_outstanding), 0.0), min_value=0.0,
            step=max(_safe_float(shares_outstanding) * .01, 1.0), format="%.0f",
            key=f"dcf_shares_{symbol}",
            help="Valeur publiée par le fournisseur. Vérifiez si elle correspond à l'ensemble de l'entreprise ou à la classe cotée.",
        )
        share_ratio = st.number_input(
            "Actions de référence par titre coté",
            value=1.0, min_value=0.001, max_value=10000.0, step=0.1, format="%.3f",
            key=f"dcf_share_ratio_{symbol}",
            help=(
                "Pour un ADR représentant 2 actions ordinaires, saisissez 2 : le DCF utilisera le nombre d'ADR équivalent. "
                "Ce ratio doit venir d'une source vérifiée. Pour des classes aux droits économiques différents, "
                "saisissez directement le nombre d'actions de la classe cotée."
            ),
        )
        dcf_shares = base_shares / share_ratio
        st.caption(f"Titres cotés équivalents utilisés dans le DCF : {dcf_shares:,.0f}.")
        provider_shares = _safe_float(shares_outstanding, np.nan)
        shares_were_edited = not np.isfinite(provider_shares) or not np.isclose(base_shares, provider_shares)
        share_confirmation_key = f"dcf_share_class_confirmed_{symbol}_{base_shares:.0f}_{share_ratio:.3f}"
        share_count_confirmed = st.checkbox(
            "Confirmer le nombre d'actions et le ratio de conversion",
            value=(not bool(share_class_review["needs_confirmation"]) and share_ratio == 1.0 and not shares_were_edited),
            key=share_confirmation_key,
        )

    risk_free_observation = fetch_risk_free_rate(currency)
    risk_free = risk_free_observation.annual_rate if risk_free_observation is not None else None
    derived_tax_rate = financial_assumptions["tax_rate"]
    derived_debt_cost = financial_assumptions["debt_cost"]
    derived_growth = financial_assumptions["growth"]
    growth_default = min(1.0, max(-0.5, float(derived_growth))) if derived_growth is not None else 0.0
    assumption_cols = st.columns(4)
    with assumption_cols[0]:
        rf = st.number_input(
            "Taux sans risque annuel", value=risk_free, min_value=-0.10, max_value=1.0,
            step=.0025, format="%.3f", key=f"dcf_rf_{symbol}_{currency}",
            help="Le taux est recherché dans la devise d'analyse : FRED DGS10 pour USD, courbe souveraine AAA BCE à 10 ans pour EUR. Sinon, saisissez une hypothèse explicite.",
        )
        if risk_free_observation is None:
            st.warning(f"Aucun taux souverain récent trouvé pour {currency}. Renseignez le taux sans risque avant le calcul.")
        else:
            st.caption(f"{risk_free_observation.source} · observation du {risk_free_observation.observed_on.date()}.")
        beta_observed = _safe_float(fundamentals.get("beta"), np.nan)
        beta_regression = st.session_state.get(f"dcf_regression_beta_{symbol}")
        beta_default = beta_observed if np.isfinite(beta_observed) else (
            float(beta_regression["value"]) if isinstance(beta_regression, dict) else None
        )
        beta = st.number_input(
            "Bêta observé ou estimé", value=beta_default, min_value=-5.0, max_value=5.0, step=.05,
            help="Aucune valeur de repli n'est imposée. Utilisez le bêta du fournisseur, une régression ci-dessous ou une hypothèse saisie.",
            key=f"dcf_beta_{symbol}",
        )
        if np.isfinite(beta_observed):
            st.caption("Bêta fourni par le profil de marché.")
        else:
            benchmark_defaults = {
                "USD": "SPY", "EUR": "^STOXX50E", "GBP": "^FTSE", "CHF": "^SSMI",
                "JPY": "^N225", "CAD": "^GSPTSE", "AUD": "^AXJO",
            }
            beta_benchmark = st.text_input(
                "Indice pour la régression bêta",
                value=benchmark_defaults.get(currency, "SPY"),
                key=f"dcf_beta_benchmark_{symbol}",
            )
            if st.button("Estimer le bêta par régression", key=f"dcf_beta_regress_{symbol}"):
                try:
                    _, benchmark_prices, _ = fetch_history(
                        beta_benchmark.strip().upper(), period, keys,
                        int(st.session_state.settings_minimum_rows), int(st.session_state.settings_timeout),
                        st.session_state.settings_eodhd_exchange,
                    )
                    aligned_beta = pd.concat(
                        [returns(source_data["close"]).rename("action"), returns(benchmark_prices["close"]).rename("indice")],
                        axis=1,
                    ).dropna()
                    if len(aligned_beta) < 60 or aligned_beta["indice"].var(ddof=1) <= 0:
                        raise ValueError("Il faut au moins 60 rendements communs et une variance d'indice positive.")
                    estimated_beta = float(aligned_beta["action"].cov(aligned_beta["indice"]) / aligned_beta["indice"].var(ddof=1))
                    beta_regression = {
                        "value": estimated_beta,
                        "benchmark": beta_benchmark.strip().upper(),
                        "observations": len(aligned_beta),
                        "start": aligned_beta.index.min().date().isoformat(),
                        "end": aligned_beta.index.max().date().isoformat(),
                    }
                    st.session_state[f"dcf_regression_beta_{symbol}"] = beta_regression
                    st.rerun()
                except Exception as exc:
                    st.warning(f"Régression indisponible : {exc}")
            if isinstance(beta_regression, dict):
                st.caption(
                    f"Bêta OLS {beta_regression['value']:.2f} contre {beta_regression['benchmark']} · "
                    f"{beta_regression['observations']} rendements · {beta_regression['start']} à {beta_regression['end']}."
                )
    with assumption_cols[1]:
        market_premium = st.number_input(
            "Prime de risque marché (saisie requise)", value=None, min_value=0.0, max_value=0.50,
            step=.0025, format="%.3f", key=f"dcf_market_premium_{currency}",
            help="C'est une hypothèse de marché, elle ne se déduit pas des états de l'entreprise. Aucun chiffre par défaut n'est appliqué.",
        )
        debt_cost = st.number_input(
            "Coût de la dette avant impôt", value=derived_debt_cost, min_value=0.0, max_value=.30,
            step=.005, format="%.3f", key=f"dcf_debt_cost_{symbol}",
            help="Estimation calculée comme intérêts annuels / dette moyenne à partir des états comparables. Si elle manque, saisissez-la explicitement.",
        )
        if derived_debt_cost is not None:
            st.caption(f"Déduit des charges d'intérêts et de la dette au {financial_assumptions['debt_period'].date()}.")
        else:
            st.caption("Aucune estimation fiable trouvée dans les états ; le champ doit être renseigné pour le FCFF.")
    with assumption_cols[2]:
        debt_default = max(float(debt_latest), 0.0) if debt_latest is not None else 0.0
        cash_default = max(float(cash_latest), 0.0) if cash_latest is not None else 0.0
        debt = st.number_input(
            "Dette totale", value=debt_default, min_value=0.0, step=1_000_000.0, format="%.0f",
            key=f"dcf_debt_{symbol}",
        )
        cash = st.number_input(
            "Trésorerie et équivalents", value=cash_default, min_value=0.0, step=1_000_000.0, format="%.0f",
            key=f"dcf_cash_{symbol}",
        )
        capital_structure_confirmed = st.checkbox(
            "Confirmer les montants de dette et de trésorerie",
            value=capital_structure_snapshot is not None and statement_conversion_factor is not None,
            help="Si les montants ne proviennent pas de la même date de bilan ou manquent, les zéros affichés sont des champs à compléter, pas une estimation.",
            key=f"dcf_capital_structure_confirmed_{symbol}",
        )
        if capital_structure_period is not None:
            st.caption(f"Dette et trésorerie extraites du bilan au {capital_structure_period.date()}.")
        elif method == "FCFF":
            st.caption("Dette et trésorerie doivent être vérifiées et confirmées avant d'utiliser le FCFF.")
    with assumption_cols[3]:
        default_equity_value = _safe_float(market_cap) or market_price * _safe_float(shares_outstanding)
        equity_value = st.number_input(
            "Valeur des capitaux propres (devise d'analyse)", value=max(default_equity_value, 0.0), min_value=0.0,
            step=1_000_000.0, format="%.0f", key=f"dcf_equity_{symbol}",
        )
        equity_basis_confirmed = st.checkbox(
            "Confirmer que cette valeur couvre la classe cotée analysée",
            value=not bool(share_class_review["needs_confirmation"]),
            key=f"dcf_equity_basis_confirmed_{symbol}",
        )
        tax_rate = st.number_input(
            "Taux d'impôt effectif", value=derived_tax_rate, min_value=0.0, max_value=.60,
            step=.01, format="%.2f", key=f"dcf_tax_rate_{symbol}",
            help="Prérempli avec provisions pour impôts / résultat avant impôt du dernier exercice bénéficiaire. Sinon, saisissez une valeur confirmée.",
        )
        if derived_tax_rate is not None:
            st.caption(f"Calculé à partir du résultat avant impôt et des impôts du {financial_assumptions['tax_period'].date()}.")
        else:
            st.caption("Taux effectif non calculable à partir des postes reçus ; renseignez-le avant le FCFF.")

    st.markdown("**Croissance annuelle projetée**")
    if derived_growth is not None:
        st.caption(f"Croissance par défaut : {growth_default:.1%}, dérivée du {financial_assumptions['growth_source']}. Ajustez chaque année selon vos hypothèses.")
    else:
        st.caption("Historique comparable insuffisant. Les taux affichés à 0 % sont seulement des champs de saisie et doivent être confirmés.")
    growth_columns = st.columns(5)
    growth_rates = [growth_columns[i].slider(f"Année {i + 1}", -0.5, 1.0, growth_default, 0.01, key=f"dcf_growth_{symbol}_{i}") for i in range(5)]
    growth_assumption_confirmed = st.checkbox(
        "Confirmer les hypothèses de croissance explicites",
        value=derived_growth is not None,
        key=f"dcf_growth_confirmed_{symbol}",
        help="Confirmez même si vous choisissez 0 %. La croissance terminale doit également être saisie séparément.",
    )
    terminal_growth = st.number_input(
        "Croissance terminale (saisie requise)", value=None, min_value=0.0, max_value=.06,
        step=.0025, format="%.3f", key=f"dcf_terminal_growth_{symbol}",
    )

    discount_rate: float | None = None
    cost_equity: float | None = None
    try:
        if rf is None:
            st.info("Renseignez le taux sans risque de la devise d'analyse avant le calcul.")
        elif beta is None:
            st.info("Renseignez un bêta observé, estimez-le par régression ou saisissez une hypothèse.")
        elif market_premium is None:
            st.info("Renseignez explicitement la prime de risque marché ; aucune valeur fixe n'est appliquée.")
        elif terminal_growth is None:
            st.info("Renseignez explicitement la croissance terminale.")
        else:
            cost_equity = cost_of_equity(float(rf), beta, float(market_premium))
            if method == "FCFE":
                discount_rate = cost_equity
            elif debt_cost is None or tax_rate is None:
                st.warning("Le FCFF exige un coût de dette et un taux d'impôt confirmé ou calculé à partir des états.")
            elif equity_value + debt > 0:
                discount_rate = wacc(cost_equity, float(debt_cost), debt, equity_value, float(tax_rate))
            else:
                st.warning("Saisissez une valeur des capitaux propres ou une capitalisation pour calculer le WACC.")
        if discount_rate is not None:
            st.write(f"**Coût des capitaux propres (CAPM) :** {cost_equity:.2%} · **{ 'WACC' if method == 'FCFF' else 'Taux FCFE'} :** {discount_rate:.2%}")
            if discount_rate - terminal_growth < .01:
                st.warning("L'écart entre le taux d'actualisation et la croissance terminale est inférieur à 1 point : la valeur terminale est très sensible.")
        if base_shares <= 0 or dcf_shares <= 0:
            st.info("Le nombre d'actions n'est pas disponible : renseignez-le pour obtenir une valeur par action.")
        elif not share_count_confirmed:
            st.info("Confirmez le nombre d'actions associé à la classe cotée avant d'afficher une valeur par action.")
        elif not equity_basis_confirmed:
            st.info("Vérifiez la valeur des capitaux propres afin qu'elle corresponde à la classe cotée analysée.")
        elif base_fcf == 0:
            st.info("Le flux de trésorerie de base est nul ou absent : renseignez-le pour lancer la valorisation.")
        elif method == "FCFF" and not fcff_flow_confirmed:
            st.info("Confirmez que le flux saisi est un FCFF avant financement pour éviter de traiter un FCFE comme un FCFF.")
        elif method == "FCFF" and not capital_structure_confirmed:
            st.info("Les données de dette et de trésorerie ne sont pas toutes disponibles. Complétez ou confirmez ces montants avant le calcul FCFF.")
        elif not growth_assumption_confirmed:
            st.info("Confirmez les taux de croissance annuels avant de calculer le DCF.")
        elif discount_rate is not None:
            base_age_years = 0.0
            if method == "FCFE" and reported_fcf_period is not None and has_reported_fcfe:
                base_age_years = max(0.0, (pd.Timestamp.now().normalize() - reported_fcf_period.normalize()).days / 365.25)
                base_age_years = min(base_age_years, 5.0)
            result = dcf_valuation(
                base_fcf, growth_rates, discount_rate, terminal_growth, dcf_shares, cash, debt, method,
                base_age_years=base_age_years,
            )
            upside = result.fair_value_per_share / market_price - 1 if market_price > 0 else np.nan
            st.session_state["dcf_analysis_summary"] = {
                "symbol": symbol,
                "method": method,
                "base_cash_flow": float(base_fcf),
                "base_age_years": float(base_age_years),
                "growth_rates": [float(value) for value in growth_rates],
                "discount_rate": float(discount_rate),
                "terminal_growth": float(terminal_growth),
                "shares": float(dcf_shares),
                "cash": float(cash) if cash is not None else None,
                "debt": float(debt) if debt is not None else None,
                "fair_value_per_share": float(result.fair_value_per_share),
                "enterprise_value": float(result.enterprise_value) if result.enterprise_value is not None else None,
                "equity_value": float(result.equity_value),
                "terminal_value_share": float(result.terminal_value_share),
                "present_value_explicit": float(result.present_value_explicit),
                "present_value_terminal": float(result.present_value_terminal),
                "market_price": float(market_price),
                "currency": currency,
                "valuation_date": pd.Timestamp.now().date().isoformat(),
                "base_cash_flow_period": reported_fcf_period.date().isoformat() if reported_fcf_period is not None else None,
            }
            value_cols = st.columns(5)
            value_cols[0].metric("Valeur estimée par action", f"{result.fair_value_per_share:,.2f} {currency}", f"{upside:+.1%} vs cours" if np.isfinite(upside) else None)
            value_cols[1].metric("Valeur des capitaux propres", f"{result.equity_value:,.0f} {currency}")
            value_cols[2].metric("Valeur d'entreprise", f"{result.enterprise_value:,.0f} {currency}" if result.enterprise_value is not None else "—")
            value_cols[3].metric("Valeur terminale non actualisée", f"{result.terminal_value:,.0f} {currency}")
            value_cols[4].metric("Part de la valeur terminale", f"{result.terminal_value_share:.1%}")
            if result.terminal_value_share >= 0.80:
                st.error("La valeur terminale dépasse 80 % de la valeur actuelle : le résultat dépend fortement des hypothèses à long terme.")
            elif result.terminal_value_share >= 0.75:
                st.warning("La valeur terminale dépasse 75 % de la valeur actuelle. Examinez la grille de sensibilité ci-dessous.")
            if base_age_years > 0:
                st.caption(
                    f"Le flux de base est daté du {reported_fcf_period.date()} et a {base_age_years:.2f} ans. "
                    "Il est ramené à la date d'évaluation par la croissance annuelle de la première année, puis les flux sont actualisés depuis aujourd'hui en convention mid-year."
                )
            projection_rows = []
            for year, (flow, rate) in enumerate(zip(result.projected_cash_flows, growth_rates), start=1):
                discount_time = year - 0.5
                projection_rows.append({"Année": str(year), "Croissance": rate, "Flux projeté": flow,
                                        "Temps d'actualisation": discount_time,
                                        "Facteur d'actualisation": 1 / (1 + discount_rate) ** discount_time,
                                        "Valeur actuelle": flow / (1 + discount_rate) ** discount_time})
            terminal_time = len(result.projected_cash_flows) - 0.5
            terminal_pv = result.present_value_terminal
            projection_rows.append({"Année": "Valeur terminale", "Croissance": terminal_growth,
                                    "Flux projeté": result.projected_cash_flows[-1] * (1 + terminal_growth),
                                    "Temps d'actualisation": terminal_time,
                                    "Facteur d'actualisation": 1 / (1 + discount_rate) ** terminal_time,
                                    "Valeur actuelle": terminal_pv})
            projection = pd.DataFrame(projection_rows).set_index("Année")
            st.markdown("**Tableau des flux projetés et actualisés avec convention mid-year**")
            st.dataframe(projection.style.format({"Croissance": "{:.1%}", "Flux projeté": "{:,.0f}",
                                                  "Temps d'actualisation": "{:.1f}",
                                                  "Facteur d'actualisation": "{:.3f}", "Valeur actuelle": "{:,.0f}"}), width="stretch")
            sensitivity_discount_rates = sorted({
                max(terminal_growth + 0.005, discount_rate - 0.02),
                discount_rate,
                discount_rate + 0.02,
            })
            sensitivity_terminal_rates = sorted({
                max(0.0, terminal_growth - 0.01),
                terminal_growth,
                min(0.06, terminal_growth + 0.01),
            })
            sensitivity_rows = []
            for sensitivity_rate in sensitivity_discount_rates:
                for sensitivity_terminal in sensitivity_terminal_rates:
                    if sensitivity_rate <= sensitivity_terminal:
                        continue
                    sensitivity_result = dcf_valuation(
                        base_fcf, growth_rates, sensitivity_rate, sensitivity_terminal,
                        dcf_shares, cash, debt, method, base_age_years=base_age_years,
                    )
                    sensitivity_rows.append({
                        "Taux d'actualisation": sensitivity_rate,
                        "Croissance terminale": sensitivity_terminal,
                        "Valeur par action": sensitivity_result.fair_value_per_share,
                        "Part valeur terminale": sensitivity_result.terminal_value_share,
                    })
            st.markdown("**Sensibilité DCF — taux d'actualisation × croissance terminale**")
            st.dataframe(
                pd.DataFrame(sensitivity_rows).style.format({
                    "Taux d'actualisation": "{:.1%}",
                    "Croissance terminale": "{:.1%}",
                    "Valeur par action": f"{{:,.2f}} {currency}",
                    "Part valeur terminale": "{:.1%}",
                }),
                width="stretch",
                hide_index=True,
            )
            bridge = pd.DataFrame([
                ("Valeur actuelle des flux explicites", result.present_value_explicit),
                ("Valeur actuelle de la valeur terminale", terminal_pv),
                ("Trésorerie ajoutée", cash if method == "FCFF" else 0),
                ("Dette déduite", -debt if method == "FCFF" else 0),
                ("Valeur des capitaux propres", result.equity_value),
                ("Actions de référence publiées", base_shares),
                ("Actions de référence par titre coté", share_ratio),
                ("Titres cotés équivalents au DCF", dcf_shares),
                ("Valeur estimée par action", result.fair_value_per_share),
            ], columns=["Composante", "Montant"])
            st.markdown("**Pont de valorisation**")
            st.dataframe(bridge.style.format({"Montant": "{:,.2f}"}), width="stretch", hide_index=True)
            try:
                implied = reverse_dcf_growth(
                    market_price, base_fcf, discount_rate, terminal_growth,
                    len(growth_rates), dcf_shares, cash, debt, method,
                    base_age_years=base_age_years,
                )
                st.info(f"Croissance annuelle constante implicite dans le cours actuel : **{implied:.1%}**. Le résultat dépend des hypothèses de taux, de flux et de valeur terminale.")
            except ValueError as exc:
                st.caption(f"Reverse DCF non résolu dans la plage numérique du modèle : {exc}")
    except ValueError as exc:
        st.warning(f"DCF impossible avec ces hypothèses : {exc}")

    st.divider()
    st.subheader("Ratios fondamentaux calculés à partir des états")
    income_snapshot = _statement_snapshot(
        income,
        {
            "net_income": ("Net Income", "Net Income Common Stockholders"),
            "pretax_income": ("Pretax Income", "Income Before Tax"),
            "ebit": ("EBIT", "Operating Income"),
            "revenue": ("Total Revenue", "Operating Revenue"),
        },
    )
    if income_snapshot is not None:
        income_values, income_period = income_snapshot
        net_income = income_values["net_income"]
        pretax = income_values["pretax_income"]
        ebit = income_values["ebit"]
        revenue = income_values["revenue"]
    else:
        income_period = None
        net_income = pretax = ebit = revenue = None

    assets_label = _statement_row_label(balance, ("Total Assets",))
    equity_label = _statement_row_label(balance, ("Stockholders Equity", "Total Equity Gross Minority Interest"))
    if assets_label is not None and equity_label is not None:
        balance_pair = pd.concat(
            [
                _statement_row_values(balance, assets_label).rename("assets"),
                _statement_row_values(balance, equity_label).rename("equity"),
            ],
            axis=1,
        ).dropna()
        balance_dates = pd.to_datetime(balance_pair.index, errors="coerce")
        valid_balance_dates = ~balance_dates.isna()
        balance_pair = balance_pair.loc[valid_balance_dates].copy()
        balance_pair.index = pd.DatetimeIndex(balance_dates[valid_balance_dates])
        if income_period is not None:
            balance_pair = balance_pair.loc[balance_pair.index <= income_period]
        balance_pair = balance_pair.sort_index(ascending=False)
    else:
        balance_pair = pd.DataFrame(columns=["assets", "equity"])
    average_assets = float(balance_pair["assets"].iloc[:2].mean()) if len(balance_pair) >= 2 else 0.0
    average_equity = float(balance_pair["equity"].iloc[:2].mean()) if len(balance_pair) >= 2 else 0.0
    auto_col, account_col = st.columns([1, 1])
    with auto_col:
        st.markdown("**DuPont à cinq facteurs**")
        if all(value is not None for value in (net_income, pretax, ebit, revenue)) and average_assets and average_equity:
            try:
                dupont = dupont_five_factor(float(net_income), float(pretax), float(ebit), float(revenue), average_assets, average_equity)
                labels = {"charge_fiscale": "Charge fiscale", "charge_interets": "Charge d'intérêts",
                          "marge_operationnelle": "Marge opérationnelle", "rotation_actifs": "Rotation des actifs",
                          "levier_financier": "Levier financier", "roe": "ROE décomposé"}
                multiple_factors = {"rotation_actifs", "levier_financier"}
                table = pd.DataFrame([
                    {
                        "Facteur": labels[name],
                        "Valeur": f"{value:.2f}x" if name in multiple_factors else f"{value:.2%}",
                    }
                    for name, value in dupont.items()
                ])
                st.dataframe(table, width="stretch", hide_index=True)
                st.caption(
                    f"Résultat de l'exercice clos {income_period.date()} ; actifs et capitaux propres moyens calculés sur deux bilans antérieurs ou égaux à cette date."
                )
            except ValueError as exc:
                st.caption(f"DuPont non calculable : {exc}")
        else:
            st.info("DuPont exige un compte de résultat cohérent et deux bilans comparables. Les chiffres disponibles restent visibles dans les états ci-dessus.")
    with account_col:
        st.markdown("**Altman Z classique**")
        altman_balance = _statement_snapshot(
            balance,
            {
                "current_assets": ("Current Assets",),
                "current_liabilities": ("Current Liabilities",),
                "retained_earnings": ("Retained Earnings",),
                "total_liabilities": ("Total Liabilities Net Minority Interest", "Total Liabilities"),
                "total_assets": ("Total Assets",),
            },
            end_period=income_period,
        )
        if altman_balance is not None:
            balance_values, balance_period = altman_balance
            aligned_income = _statement_snapshot(
                income,
                {"ebit": ("EBIT", "Operating Income"), "revenue": ("Total Revenue", "Operating Revenue")},
                end_period=balance_period,
            )
            if aligned_income is not None and aligned_income[1] != balance_period:
                aligned_income = None
            shares_series = _statement_series(balance, ("Ordinary Shares Number", "Common Stock Shares Outstanding"))
            historical_shares = float(shares_series.loc[balance_period]) if balance_period in shares_series.index else None
            historical_prices = source_data.close.loc[source_data.index <= balance_period].dropna()
            historical_price = float(historical_prices.iloc[-1]) if not historical_prices.empty else None
            historical_price_date = historical_prices.index[-1] if not historical_prices.empty else None
            if historical_price_date is not None and (balance_period - historical_price_date).days > 7:
                historical_price = None
        else:
            balance_period = None
            aligned_income = None
            balance_values = {}
            historical_shares = historical_price = historical_price_date = None
        if altman_balance is not None and aligned_income is not None and historical_shares and historical_price and statement_multiplier is not None:
            try:
                aligned_values, aligned_income_period = aligned_income
                balance_values = {
                    name: value * statement_multiplier for name, value in balance_values.items()
                }
                aligned_values = {
                    name: value * statement_multiplier for name, value in aligned_values.items()
                }
                historical_price *= quote_conversion_factor
                market_equity_at_period = historical_shares * historical_price
                score = altman_z_score(
                    balance_values["current_assets"] - balance_values["current_liabilities"],
                    balance_values["retained_earnings"], aligned_values["ebit"], market_equity_at_period,
                    balance_values["total_liabilities"], aligned_values["revenue"], balance_values["total_assets"],
                )
                st.metric("Score Z", f"{score:.2f}")
                st.caption(
                    f"Version classique · bilan et résultat au {balance_period.date()} · "
                    f"cours du {historical_price_date.date()} × {historical_shares:,.0f} actions à la date du bilan. "
                    "Interprétation limitée pour les institutions financières et certains marchés."
                )
            except ValueError as exc:
                st.caption(f"Altman non calculable : {exc}")
        else:
            st.info(
                "Altman exige les postes d'un même exercice, un cours historique proche de la date du bilan et le nombre d'actions publié pour cette date. "
                "La capitalisation actuelle n'est pas utilisée pour un bilan ancien."
            )
            if statement_conversion_issue:
                st.caption("Le score attend une conversion cohérente des états vers la devise d'analyse ; il n'est pas calculé.")

    with st.expander("Scores comptables comparatifs"):
        st.caption("Le F-Score est calculé à partir des états comparatifs reçus dès que les postes nécessaires sont disponibles.")
        automatic_current, automatic_prior, piotroski_period, prior_piotroski_period, missing_piotroski = _piotroski_statement_inputs(
            income, balance, cashflow,
        )
        required_current = {
            "roa", "operating_cash_flow", "net_income", "leverage", "current_ratio",
            "shares", "gross_margin", "asset_turnover",
        }
        required_prior = required_current - {"net_income", "operating_cash_flow"}
        missing_current = sorted(required_current - set(automatic_current))
        missing_prior = sorted(required_prior - set(automatic_prior))
        if not missing_current and not missing_prior:
            piotroski_result = piotroski_f_score(automatic_current, automatic_prior)
            st.metric("Piotroski F-Score automatique", f"{piotroski_result['score']}/9")
            piotroski_labels = {
                "profitabilite_nette": "ROA positif", "flux_operationnel": "Flux opérationnel positif",
                "amelioration_roa": "ROA en hausse", "qualite_flux": "Flux opérationnel > résultat net",
                "baisse_levier": "Levier en baisse", "amelioration_liquidite": "Ratio courant en hausse",
                "absence_dilution": "Pas de dilution", "amelioration_marge": "Marge brute en hausse",
                "amelioration_rotation": "Rotation des actifs en hausse",
            }
            piotroski_table = pd.DataFrame([
                {"Critère": piotroski_labels[name], "Point": value}
                for name, value in piotroski_result.items() if name != "score"
            ])
            st.dataframe(piotroski_table, width="stretch", hide_index=True)
            st.caption(f"Comparaison des exercices {prior_piotroski_period.date()} et {piotroski_period.date()} · calcul automatique à partir des postes publiés.")
        else:
            st.info("Le calcul automatique est incomplet : " + ", ".join(missing_piotroski or missing_current + missing_prior) + ".")
            st.markdown("**Compléter manuellement les champs manquants**")
            p1, p2 = st.columns(2)
            manual_current = {
                    "roa": p1.number_input("ROA courant", value=float(automatic_current.get("roa", 0.0)), key=f"p_cur_{symbol}_roa"),
                    "operating_cash_flow": p1.number_input("Flux opérationnel courant", value=float(automatic_current.get("operating_cash_flow", 0.0)), key=f"p_cur_{symbol}_cfo"),
                    "net_income": p1.number_input("Résultat net courant", value=float(automatic_current.get("net_income", 0.0)), key=f"p_cur_{symbol}_ni"),
                    "leverage": p1.number_input("Levier courant", value=float(automatic_current.get("leverage", 0.0)), key=f"p_cur_{symbol}_lev"),
                    "current_ratio": p1.number_input("Ratio courant", value=float(automatic_current.get("current_ratio", 0.0)), key=f"p_cur_{symbol}_cr"),
                    "shares": p1.number_input("Actions courantes", value=float(automatic_current.get("shares", 0.0)), key=f"p_cur_{symbol}_sh"),
                    "gross_margin": p1.number_input("Marge brute courante", value=float(automatic_current.get("gross_margin", 0.0)), key=f"p_cur_{symbol}_gm"),
                    "asset_turnover": p1.number_input("Rotation des actifs courante", value=float(automatic_current.get("asset_turnover", 0.0)), key=f"p_cur_{symbol}_at"),
            }
            manual_prior = {
                    "roa": p2.number_input("ROA précédent", value=float(automatic_prior.get("roa", 0.0)), key=f"p_pr_{symbol}_roa"),
                    "leverage": p2.number_input("Levier précédent", value=float(automatic_prior.get("leverage", 0.0)), key=f"p_pr_{symbol}_lev"),
                    "current_ratio": p2.number_input("Ratio courant précédent", value=float(automatic_prior.get("current_ratio", 0.0)), key=f"p_pr_{symbol}_cr"),
                    "shares": p2.number_input("Actions précédentes", value=float(automatic_prior.get("shares", 0.0)), key=f"p_pr_{symbol}_sh"),
                    "gross_margin": p2.number_input("Marge brute précédente", value=float(automatic_prior.get("gross_margin", 0.0)), key=f"p_pr_{symbol}_gm"),
                    "asset_turnover": p2.number_input("Rotation des actifs précédente", value=float(automatic_prior.get("asset_turnover", 0.0)), key=f"p_pr_{symbol}_at"),
            }
            piotroski_confirmed = st.checkbox(
                "Je confirme les données comparatives manuelles",
                value=False, key=f"piotroski_confirmed_{symbol}",
            )
            if st.button("Calculer le score complété", key=f"piotroski_manual_button_{symbol}"):
                if not piotroski_confirmed:
                    st.info("Cochez la confirmation après avoir vérifié les données saisies.")
                else:
                    try:
                        st.json(piotroski_f_score(manual_current, manual_prior))
                    except ValueError as exc:
                        st.warning(str(exc))
        st.markdown("**Beneish M-Score** · saisie des huit ratios comparatifs")
        beneish_names = ("dsri", "gmi", "aqi", "sgi", "depi", "sgai", "tata", "lvgi")
        beneish_cols = st.columns(4)
        beneish_values = {
            name: beneish_cols[index % 4].number_input(name.upper(), value=0.0 if name == "tata" else 1.0,
                                                       key=f"beneish_{symbol}_{name}")
            for index, name in enumerate(beneish_names)
        }
        beneish_confirmed = st.checkbox(
            "Je confirme avoir remplacé les valeurs initiales par les ratios calculés",
            value=False,
            key=f"beneish_confirmed_{symbol}",
        )
        if st.button("Calculer Beneish M-Score"):
            if not beneish_confirmed:
                st.info("Saisissez les ratios comparatifs puis cochez la confirmation avant le calcul.")
            else:
                try:
                    score_m = beneish_m_score(beneish_values)
                    st.metric("Beneish M-Score", f"{score_m:.3f}")
                    st.caption("Le seuil de dépistage usuel est −1,78 ; le score est un indicateur de risque, pas une preuve de manipulation.")
                except ValueError as exc:
                    st.warning(str(exc))

with technical_tab:
    st.subheader("Indicateurs techniques")
    selected = st.multiselect("Indicateurs", ["SMA20", "SMA50", "Bollinger", "VWAP", "Ichimoku", "WMA20", "WMA50", "VMA20", "VMA50"], default=["SMA20", "SMA50", "Bollinger", "VWAP"])
    fig = go.Figure(go.Candlestick(x=data.index, open=data.open, high=data.high, low=data.low, close=data.close, name="Cours"))
    if "SMA20" in selected:
        fig.add_trace(go.Scatter(x=data.index, y=data.sma20, name="SMA 20"))
    if "SMA50" in selected:
        fig.add_trace(go.Scatter(x=data.index, y=data.sma50, name="SMA 50"))
    if "Bollinger" in selected:
        fig.add_trace(go.Scatter(x=data.index, y=data.bb_upper, name="Bollinger haute", line={"dash": "dot"}))
        fig.add_trace(go.Scatter(x=data.index, y=data.bb_lower, name="Bollinger basse", line={"dash": "dot"}, fill="tonexty", fillcolor="rgba(100,120,160,.08)"))
    if "VWAP" in selected:
        fig.add_trace(go.Scatter(x=data.index, y=data.vwap, name="VWAP glissant 20 séances"))
    if "WMA20" in selected:
        fig.add_trace(go.Scatter(x=data.index, y=data.wma20, name="WMA 20"))
    if "WMA50" in selected:
        fig.add_trace(go.Scatter(x=data.index, y=data.wma50, name="WMA 50"))
    if "VMA20" in selected:
        fig.add_trace(go.Scatter(x=data.index, y=data.vma20, name="Volume MA 20"))
    if "VMA50" in selected:
        fig.add_trace(go.Scatter(x=data.index, y=data.vma50, name="Volume MA 50"))
    if "Ichimoku" in selected:
        fig.add_trace(go.Scatter(x=data.index, y=data.senkou_a, name="Ichimoku A"))
        fig.add_trace(go.Scatter(x=data.index, y=data.senkou_b, name="Ichimoku B", fill="tonexty", fillcolor="rgba(80,160,120,.10)"))
    fig.update_layout(height=520, template=chart_theme, xaxis_rangeslider_visible=False, legend_orientation="h")
    st.plotly_chart(fig, width="stretch")
    st.subheader("MACD et volatilité")
    sub = go.Figure()
    sub.add_trace(go.Scatter(x=data.index, y=data.macd, name="MACD"))
    sub.add_trace(go.Scatter(x=data.index, y=data.macd_signal, name="Signal"))
    st.plotly_chart(sub, width="stretch")
    if pd.notna(last.signal_score):
        st.write(
            f"Confluence la plus récente : **{last.signal}** (score {int(last.signal_score)}/3). "
            "Le score combine tendance SMA50, RSI et confirmation par volume. Ces critères peuvent être corrélés et ne sont pas trois preuves indépendantes."
        )
    else:
        st.write(
            f"Confluence la plus récente : **{last.signal}**. Les indicateurs requis ne sont pas tous disponibles, "
            "notamment pendant la période de chauffe ou si le volume manque."
        )
    st.divider()
    st.subheader("Backtest historique de la confluence")
    backtest_controls = st.columns(4)
    with backtest_controls[0]:
        backtest_horizon = st.selectbox(
            "Durée d'une position (séances)", [5, 20, 60, 120], index=0,
            key="technical_backtest_horizon",
        )
    with backtest_controls[1]:
        backtest_fee_bps = st.number_input(
            "Frais aller-retour (points de base)", min_value=0.0, max_value=1000.0,
            value=10.0, step=1.0, key="technical_backtest_fee_bps",
        )
    with backtest_controls[2]:
        backtest_borrow_rate = st.number_input(
            "Emprunt short annualisé (%)", min_value=0.0, max_value=500.0,
            value=3.0, step=0.5, key="technical_backtest_borrow_rate",
            help="Hypothèse de coût d'emprunt appliquée aux positions baissières, proratisée sur 252 séances.",
        ) / 100
    with backtest_controls[3]:
        backtest_validation = st.slider(
            "Part hors-échantillon", min_value=10, max_value=50, value=30, step=5,
            format="%d %%", key="technical_backtest_validation",
        ) / 100
    try:
        backtest = signal_backtest(
            data, int(backtest_horizon), float(backtest_fee_bps), float(backtest_validation),
            annual_short_borrow_rate=float(backtest_borrow_rate),
        )
        st.dataframe(
            backtest.style.format({
                "Taux de réussite": "{:.1%}",
                "Rendement moyen directionnel": "{:+.2%}",
                "Rendement moyen du titre": "{:+.2%}",
                "Buy-and-hold correspondant": "{:+.2%}",
                "Surperformance moyenne": "{:+.2%}",
                "IC 95 % bas": "{:+.2%}",
                "IC 95 % haut": "{:+.2%}",
                "p-value": "{:.3f}",
            }, na_rep="—"),
            width="stretch",
        )
        st.caption(
            "Le signal est observé à la clôture, l'entrée se fait à la clôture suivante et la sortie après l'horizon choisi. "
            "La table déduit les frais aller-retour et le coût d'emprunt short saisi ; glissement, fiscalité et contraintes d'exécution ne sont pas modélisés. "
            "Les intervalles et p-values sont nominaux : aucune correction des tests multiples entre signaux, échantillons et horizons n'est appliquée."
        )
    except ValueError as exc:
        st.info(f"Backtest indisponible : {exc}")

with risk_tab:
    st.subheader("Analyse quantitative par QuantStats")
    st.caption(
        "Le rapport utilise les rendements journaliers locaux. Le taux sans risque est donc choisi dans la devise de cotation ; "
        "un taux de change actuel ne convertit pas l'historique des rendements."
    )
    benchmark_defaults = {
        "USD": "SPY", "EUR": "^STOXX", "GBP": "^FTSE", "CHF": "^SSMI",
        "JPY": "^N225", "CAD": "^GSPTSE", "AUD": "^AXJO",
    }
    benchmark_symbol = st.text_input(
        "Ticker de référence (facultatif)",
        value=benchmark_defaults.get(source_currency, "^STOXX" if source_currency == "EUR" else "SPY"),
        key="quantstats_benchmark",
    )
    risk_free_observation = fetch_risk_free_rate(source_currency)
    fallback_rf = 0.0312 if source_currency == "EUR" else 0.0425
    risk_free_default = risk_free_observation.annual_rate if risk_free_observation is not None else fallback_rf
    rf_rate = st.number_input(
        "Taux sans risque annuel (saisi en annuel)",
        value=float(risk_free_default), min_value=-0.10, max_value=1.0,
        step=.005, format="%.3f", key=f"quantstats_rf_{source_currency}",
        help="QuantStats reçoit un taux annuel dans la devise des rendements et le convertit pour 252 périodes quotidiennes.",
    )
    if risk_free_observation is None:
        st.caption(f"Taux sans risque par défaut appliqué : {fallback_rf*100:.2f}% (OAT / Bund en EUR, Trésor en USD).")
    else:
        st.caption(f"{risk_free_observation.source} · observation du {risk_free_observation.observed_on.date()} · taux annuel en {source_currency}.")
    benchmark = benchmark_symbol.strip().upper()
    report_settings = (symbol, period, benchmark, rf_rate, source_currency, len(data), data.index[-1], data.close.iloc[-1])
    if st.button("Générer le rapport de l’action", key="stock_report_button", disabled=rf_rate is None):
        st.session_state.pop("stock_report", None)
        benchmark_returns = None
        benchmark_note = ""
        if benchmark and benchmark != symbol:
            try:
                benchmark_profile = fetch_fundamentals(benchmark, keys)
                benchmark_currency, _ = normalize_currency_code(benchmark_profile.get("currency"))
                if benchmark_currency and benchmark_currency != source_currency:
                    benchmark_note = (
                        f"L’indice {benchmark} est coté en {benchmark_currency}, et l’action en {source_currency}. "
                        "Les rendements sont exprimés dans leur devise de cotation."
                    )
                _, benchmark_data, _ = fetch_history(
                    benchmark, period, keys,
                    int(st.session_state.settings_minimum_rows), int(st.session_state.settings_timeout),
                    st.session_state.settings_eodhd_exchange,
                )
                benchmark_returns = returns(benchmark_data.close)
            except Exception:
                benchmark_note = "L’indice de référence est indisponible. Le rapport porte sur l’action seule."
        try:
            with st.spinner("Génération du rapport QuantStats…"):
                report_html = fetch_quantstats_report(
                    returns(data.close), benchmark_returns, rf_rate,
                    title=f"{symbol} — performance historique", benchmark_title=benchmark or "Benchmark",
                )
            st.session_state.stock_report = (report_settings, report_html, benchmark_note)
        except Exception as exc:
            st.error(f"Le rapport QuantStats n'a pas pu être généré : {exc}")
    if rf_rate is None:
        st.info("Saisissez le taux annuel pour activer le rapport.")
    if (saved_report := st.session_state.get("stock_report")) and saved_report[0] == report_settings:
        if saved_report[2]:
            st.caption(saved_report[2])
        st.iframe(saved_report[1], height=1850, alt="Rapport complet QuantStats")

with portfolio_tab:
    st.subheader("Analyse de portefeuille par QuantStats")
    st.caption("Saisissez des actions et leurs poids. QuantStats produit ensuite le rapport complet sur la série de rendements du portefeuille.")
    default_portfolio = list(dict.fromkeys((symbol, "MSFT", "NVDA", "AAPL")))[:3]
    symbols_text = st.text_input("Tickers séparés par des virgules", value=", ".join(default_portfolio), key="portfolio_symbols")
    weights_text = st.text_input("Poids correspondants (décimaux ou pourcentages)", value="0.40, 0.35, 0.25", key="portfolio_weights")
    portfolio_currency = st.selectbox(
        "Devise de référence pour le taux sans risque du portefeuille",
        ["EUR", "USD", "GBP", "CHF", "JPY", "CAD", "AUD", "SEK", "NOK", "DKK", "PLN", "CNY"],
        index=["EUR", "USD", "GBP", "CHF", "JPY", "CAD", "AUD", "SEK", "NOK", "DKK", "PLN", "CNY"].index(currency)
        if currency in {"EUR", "USD", "GBP", "CHF", "JPY", "CAD", "AUD", "SEK", "NOK", "DKK", "PLN", "CNY"} else 0,
        key="portfolio_reference_currency",
    )
    portfolio_rf_observation = fetch_risk_free_rate(portfolio_currency)
    portfolio_rf_rate = st.number_input(
        "Taux sans risque annuel du portefeuille",
        value=portfolio_rf_observation.annual_rate if portfolio_rf_observation else None,
        min_value=-0.10, max_value=1.0, step=.005, format="%.3f",
        key=f"portfolio_rf_{portfolio_currency}",
        help="L'entrée est annuelle. USD utilise FRED, EUR la courbe BCE ; les autres devises exigent une saisie.",
    )
    if portfolio_rf_observation:
        st.caption(f"{portfolio_rf_observation.source} · observation du {portfolio_rf_observation.observed_on.date()}.")
    st.warning(
        "Les rendements des titres restent exprimés dans la devise locale de chaque cotation. "
        "Pour un portefeuille multi-devises, les variations de change historiques ne sont pas ajoutées ; privilégiez des actifs dans une même devise pour interpréter les métriques."
    )
    if st.button("Générer le rapport du portefeuille", type="primary", key="portfolio_report_button"):
        try:
            if portfolio_rf_rate is None:
                raise ValueError("Renseignez le taux sans risque annuel dans la devise du portefeuille.")
            symbols = [item.strip().upper() for item in symbols_text.split(",") if item.strip()]
            weight_tokens = [item.strip() for item in weights_text.split(",") if item.strip()]
            raw_weights = [float(item.replace("%", "")) for item in weight_tokens]
            if not symbols:
                raise ValueError("Saisissez au moins un ticker.")
            if len(symbols) != len(raw_weights):
                raise ValueError("Le nombre de poids doit correspondre au nombre de tickers.")
            if len(set(symbols)) != len(symbols):
                raise ValueError("Chaque ticker doit apparaître une seule fois.")
            percent_tokens = ["%" in token for token in weight_tokens]
            if any(percent_tokens) and not all(percent_tokens):
                raise ValueError("Utilisez soit des poids tous en décimales, soit des poids tous en pourcentages.")
            weights = {name: value / 100 if all(percent_tokens) else value for name, value in zip(symbols, raw_weights)}
            if any(not np.isfinite(value) or value < 0 for value in weights.values()) or sum(weights.values()) <= 0:
                raise ValueError("Les poids doivent être finis, positifs ou nuls, et leur somme supérieure à zéro.")
            with st.spinner("Chargement des cours et génération du rapport…"):
                frames = {
                    name: fetch_history(
                        name, period, keys, int(st.session_state.settings_minimum_rows),
                        int(st.session_state.settings_timeout), st.session_state.settings_eodhd_exchange,
                    )[1].close
                    for name in symbols
                }
                portfolio = portfolio_returns(frames, weights)
                report_html = fetch_quantstats_report(
                    portfolio, None, float(portfolio_rf_rate),
                    title="Portefeuille hypothétique — buy-and-hold sans frais",
                )
            normalized = {name: value / sum(weights.values()) for name, value in weights.items()}
            st.session_state.portfolio_analysis = {
                "weights": normalized,
                "returns": portfolio,
                "html": report_html,
                "start": portfolio.index.min().date().isoformat(),
                "end": portfolio.index.max().date().isoformat(),
                "observations": len(portfolio),
                "annual_risk_free_rate": float(portfolio_rf_rate),
                "risk_free_currency": portfolio_currency,
            }
        except Exception as exc:
            st.error(f"Analyse du portefeuille impossible : {exc}")
    saved_analysis = st.session_state.get("portfolio_analysis")
    if saved_analysis:
        holdings = pd.DataFrame({"Ticker": list(saved_analysis["weights"]), "Poids": list(saved_analysis["weights"].values())})
        st.markdown("**Pondérations du portefeuille analysé**")
        st.dataframe(holdings.style.format({"Poids": "{:.1%}"}), width="stretch", hide_index=True)
        st.caption(
            f"Période observée : {saved_analysis['start']} – {saved_analysis['end']} · "
            f"{saved_analysis['observations']:,} rendements. Les pondérations sont achetées au départ puis dérivent avec les cours, sans frais ni rééquilibrage quotidien. "
            "La part d'un titre non encore coté reste en trésorerie jusqu'à son premier cours disponible."
        )
        st.iframe(saved_analysis["html"], height=1850, alt="Rapport QuantStats du portefeuille")

    st.divider()
    st.subheader("Laboratoire de construction et de risque")
    st.caption(
        "Les stratégies ci-dessous appellent les moteurs SKfolio et Riskfolio-Lib. "
        "Leur objectif est de rendre leurs méthodes, contraintes, mesures de risque, diagnostics et graphiques accessibles depuis l'interface."
    )

    opt_symbols_preview = [item.strip().upper() for item in symbols_text.split(",") if item.strip()]
    portfolio_series_policy = st.selectbox(
        "Gestion des séries courtes",
        ["Garder tous les titres et utiliser les dates communes", "Exclure les titres sous un minimum d'observations"],
        key="portfolio_short_series_policy",
        help="Le seuil se règle en séances observées, sans pourcentage de couverture arbitraire.",
    )
    portfolio_minimum_observations = st.number_input(
        "Minimum d'observations pour conserver un titre",
        min_value=60, max_value=1000, step=20,
        value=max(60, int(st.session_state.settings_minimum_rows)),
        key="portfolio_minimum_observations",
        disabled=portfolio_series_policy.startswith("Garder"),
    )
    engine_label = st.selectbox(
        "Bibliothèque de portefeuille", ["SKfolio", "Riskfolio-Lib"], key="portfolio_optimizer"
    )
    selected_engine = "skfolio" if engine_label == "SKfolio" else "Riskfolio-Lib"
    available_methods = SKFOLIO_METHODS if selected_engine == "skfolio" else RISKFOLIO_METHODS
    selected_method_label = st.selectbox(
        "Stratégie de construction", list(available_methods), key="portfolio_method"
    )
    selected_method = available_methods[selected_method_label]

    common_controls = st.columns([1.4, 1.25, 1.0, 1.0])
    if selected_engine == "skfolio":
        risk_options = SKFOLIO_RISK_MEASURES
    elif selected_method == "owa":
        risk_options = RISKFOLIO_OWA_RISK_MEASURES
    elif selected_method == "risk_parity":
        risk_options = RISKFOLIO_RISK_PARITY_MEASURES
    elif selected_method == "hierarchical":
        risk_options = RISKFOLIO_HIERARCHICAL_RISK_MEASURES
    else:
        risk_options = RISKFOLIO_OPTIMIZABLE_RISK_MEASURES
    risk_measure_supported = (
        selected_method in SKFOLIO_METHODS_WITH_RISK_MEASURE
        if selected_engine == "skfolio"
        else selected_method in RISKFOLIO_METHODS_WITH_RISK_MEASURE
    )
    default_risk = "CVaR / Expected Shortfall" if "CVaR / Expected Shortfall" in risk_options else next(iter(risk_options))
    if not risk_measure_supported:
        if selected_engine == "skfolio" and selected_method == "DistributionallyRobustCVaR":
            selected_risk_measure = "CVaR / Expected Shortfall"
            risk_measure_note = "Le modèle robuste utilise le CVaR par construction."
        else:
            selected_risk_measure = "Variance" if selected_engine == "skfolio" else "Écart-type / variance (MV)"
            risk_measure_note = "Cette stratégie ne prend pas de mesure de risque en paramètre."
    with common_controls[0]:
        if risk_measure_supported:
            selected_risk_measure = st.selectbox(
                "Mesure de risque", list(risk_options), index=list(risk_options).index(default_risk),
                key="portfolio_risk_measure",
            )
        else:
            st.text_input("Mesure de risque", value="Intégrée à la stratégie", disabled=True)
            st.caption(risk_measure_note)
    objective_supported = selected_method in {"MeanRisk", "classic", "hierarchical", "worst_case", "owa", "mvsk"}
    objective_options = list(OBJECTIVES)
    if selected_engine == "Riskfolio-Lib" and selected_method == "worst_case":
        objective_options = [item for item in objective_options if item != "Maximiser le rendement"]
    with common_controls[1]:
        selected_objective = st.selectbox(
            "Objectif", objective_options, key="portfolio_objective",
            disabled=not objective_supported,
            help="La parité de risque et les variantes de parité définissent elles-mêmes leur objectif.",
        )
    asset_count = max(2, len(set(opt_symbols_preview)))
    cap_floor = min(100, max(5, int(np.ceil(100 / asset_count))))
    with common_controls[2]:
        max_asset_weight = st.slider(
            "Poids maximal par action", min_value=cap_floor, max_value=100,
            value=max(cap_floor, min(60, 100)), step=1, format="%d%%",
            key="portfolio_max_weight",
        ) / 100.0
    with common_controls[3]:
        confidence_percent = st.select_slider(
            "Confiance VaR / CVaR", options=[90, 95, 97, 99], value=95,
            format_func=lambda value: f"{value} %", key="portfolio_confidence",
        )

    with st.expander("Hypothèses et paramètres avancés", expanded=False):
        advanced_left, advanced_mid, advanced_right = st.columns(3)
        allow_short = False
        if selected_engine == "skfolio" and selected_method == "MeanRisk":
            with advanced_left:
                allow_short = st.checkbox(
                    "Autoriser les positions vendeuses", value=False, key="portfolio_allow_short",
                    help="Le portefeuille reste à budget net de 100 % ; les poids négatifs sont possibles dans les limites définies.",
                )
        elif selected_engine == "Riskfolio-Lib":
            with advanced_left:
                st.caption("Les méthodes Riskfolio-Lib affichées sont utilisées en long-only dans cette interface.")
        with advanced_left:
            risk_aversion = st.slider(
                "Aversion au risque", min_value=1, max_value=10, value=2,
                key="portfolio_risk_aversion",
                help="Utilisée par les objectifs d'utilité, les méthodes de parité relâchée et les moments supérieurs.",
            )
            validation_percent = st.slider(
                "Part chronologique de validation", min_value=10, max_value=40, value=20,
                format="%d%%", key="portfolio_validation_fraction",
                help="Les poids sont ajustés sur la partie ancienne, puis appliqués à la période la plus récente.",
            )
        transaction_cost_bps = 0.0
        annual_management_fee = 0.0
        mean_estimator = "hist"
        covariance_estimator = "hist"
        hierarchy_model = "HRP"
        codependence = "pearson"
        linkage = "single"
        opt_k_method = "twodiff"
        cluster_count = None
        max_clusters = min(10, asset_count)
        bins_info = "KN"
        alpha_tail = 0.05
        gerber_threshold = 0.5
        leaf_order = True
        relaxed_version = "A"
        robustness_radius = 0.02
        schur_gamma = 0.5
        schur_keep_monotonic = True
        wc_mean_set = "box"
        wc_covariance_set = "box"
        wc_box_method = "n"
        wc_ellipsoid_method = "n"
        wc_significance = 0.05
        wc_simulations = 1000
        wc_window = 3
        wc_diagonal_covariance = False
        wc_mean_deviation = 0.10
        wc_covariance_deviation = 0.10
        wc_mean_distance = "normal"
        wc_covariance_distance = "normal"
        wc_seed = 0
        mvsk_aversion = (float(risk_aversion), 3.0, 4.0)
        mvsk_solver = "SCS"
        if selected_engine == "Riskfolio-Lib":
            with advanced_mid:
                selected_mean = st.selectbox(
                    "Estimateur de rendement moyen", list(RISKFOLIO_MEAN_METHODS),
                    key="portfolio_mean_estimator",
                )
                selected_covariance = st.selectbox(
                    "Estimateur de covariance", list(RISKFOLIO_COV_METHODS),
                    key="portfolio_covariance_estimator",
                )
                mean_estimator = RISKFOLIO_MEAN_METHODS[selected_mean]
                covariance_estimator = RISKFOLIO_COV_METHODS[selected_covariance]
            if selected_method == "hierarchical":
                with advanced_right:
                    selected_hierarchy = st.selectbox(
                        "Algorithme hiérarchique", list(RISKFOLIO_HIERARCHICAL_MODELS),
                        key="portfolio_hierarchy_model",
                    )
                    hierarchy_model = RISKFOLIO_HIERARCHICAL_MODELS[selected_hierarchy]
                    codependence_options = {
                        "Pearson": "pearson", "Spearman": "spearman", "Kendall": "kendall",
                        "Gerber 1": "gerber1", "Gerber 2": "gerber2",
                        "Pearson absolu": "abs_pearson", "Spearman absolu": "abs_spearman",
                        "Kendall absolu": "abs_kendall", "Corrélation de distance": "distance",
                        "Information mutuelle": "mutual_info", "Dépendance de queue": "tail",
                    }
                    codependence = st.selectbox(
                        "Mesure de dépendance", list(codependence_options), key="portfolio_codependence",
                    )
                    codependence = codependence_options[codependence]
                    linkage_options = {
                        "Liaison simple": "single", "Liaison complète": "complete",
                        "Liaison moyenne": "average", "Liaison pondérée": "weighted",
                        "Centroïde": "centroid", "Médiane": "median", "Ward": "ward",
                        "DBHT": "DBHT",
                    }
                    linkage = st.selectbox(
                        "Méthode de clustering", list(linkage_options), key="portfolio_linkage"
                    )
                    linkage = linkage_options[linkage]
                    cluster_mode = st.selectbox(
                        "Nombre de clusters", ["Détermination automatique", "Fixer un nombre"],
                        key="portfolio_cluster_mode",
                    )
                    max_clusters = st.slider(
                        "Nombre maximal de clusters", min_value=2, max_value=min(30, asset_count),
                        value=min(10, asset_count), key="portfolio_max_clusters",
                    )
                    if cluster_mode == "Fixer un nombre":
                        cluster_count = st.slider(
                            "Nombre de clusters imposé", min_value=2, max_value=asset_count,
                            value=min(3, asset_count), key="portfolio_cluster_count",
                        )
                    else:
                        cluster_methods = {
                            "Écart de dispersion (twodiff)": "twodiff",
                            "Silhouette standardisé": "stdsil",
                        }
                        cluster_method_label = st.selectbox(
                            "Règle de sélection automatique", list(cluster_methods),
                            key="portfolio_opt_k_method",
                        )
                        opt_k_method = cluster_methods[cluster_method_label]
                    bin_options = {
                        "Knuth (KN)": "KN", "Freedman–Diaconis (FD)": "FD",
                        "Scott (SC)": "SC", "Hacine–Gharbi–Ravier (HGR)": "HGR",
                        "Nombre personnalisé": "custom",
                    }
                    bin_method_label = st.selectbox(
                        "Discrétisation de l'information mutuelle", list(bin_options),
                        key="portfolio_bins_info",
                    )
                    bins_info = bin_options[bin_method_label]
                    if bins_info == "custom":
                        bins_info = st.number_input(
                            "Nombre de classes", min_value=2, max_value=100, value=10, step=1,
                            key="portfolio_custom_bins",
                        )
                    alpha_tail = st.slider(
                        "Seuil de dépendance de queue", min_value=1, max_value=20, value=5,
                        format="%d%%", key="portfolio_alpha_tail",
                    ) / 100.0
                    gerber_threshold = st.slider(
                        "Seuil Gerber", min_value=5, max_value=100, value=50,
                        format="%d%%", key="portfolio_gerber_threshold",
                    ) / 100.0
                    leaf_order = st.checkbox(
                        "Ordonner les feuilles du dendrogramme", value=True,
                        key="portfolio_leaf_order",
                    )
            elif selected_method == "relaxed_risk_parity":
                with advanced_right:
                    relaxed_version = st.selectbox(
                        "Version du modèle relâché", ["A", "B", "C"], key="portfolio_relaxed_version",
                        help="La version C inclut une pénalisation contrôlée par l'aversion au risque.",
                    )
            elif selected_method == "worst_case":
                with advanced_right:
                    st.caption(
                        "La formulation robuste utilise les ensembles d'incertitude et l'estimation de moments configurés ci-dessous."
                    )
            elif selected_method == "mvsk":
                with advanced_right:
                    mvsk_skew_aversion = st.number_input(
                        "Aversion à l'asymétrie", min_value=0.0, max_value=20.0, value=3.0,
                        step=0.5, key="portfolio_mvsk_skew_aversion",
                    )
                    mvsk_kurtosis_aversion = st.number_input(
                        "Aversion à la kurtosis", min_value=0.0, max_value=20.0, value=4.0,
                        step=0.5, key="portfolio_mvsk_kurtosis_aversion",
                    )
                    mvsk_aversion = (
                        float(risk_aversion), float(mvsk_skew_aversion), float(mvsk_kurtosis_aversion)
                    )
                    st.caption("Solveur semidéfini SCS, recommandé par Riskfolio-Lib pour cette méthode.")
        else:
            with advanced_mid:
                transaction_cost_bps = st.number_input(
                    "Coût de transaction (points de base)", min_value=0.0, max_value=100.0,
                    value=5.0, step=1.0, key="portfolio_transaction_cost_bps",
                    help="Appliqué par SKfolio aux opérations de rééquilibrage du portefeuille simulé.",
                )
                annual_management_fee = st.number_input(
                    "Frais de gestion annuels", min_value=0.0, max_value=0.10,
                    value=0.0, step=0.0025, format="%.3f", key="portfolio_management_fee",
                )
            with advanced_right:
                st.caption(
                    f"Taux sans risque annualisé transmis au modèle : "
                    f"{portfolio_rf_rate:.2%}" if portfolio_rf_rate is not None
                    else "Renseignez le taux sans risque dans la devise de référence du portefeuille."
                )
                st.caption("Les calculs utilisent les rendements journaliers et un facteur d'annualisation de 252 séances.")
                if selected_method == "DistributionallyRobustCVaR":
                    robustness_radius = st.slider(
                        "Rayon Wasserstein", min_value=0.001, max_value=0.10, value=0.02,
                        step=0.001, format="%.3f", key="portfolio_robustness_radius",
                        help="Étendue de l'incertitude autour de la distribution empirique des rendements journaliers.",
                    )
                elif selected_method == "SchurComplementary":
                    schur_gamma = st.slider(
                        "Paramètre gamma de Schur", min_value=0.0, max_value=1.0, value=0.5,
                        step=0.05, key="portfolio_schur_gamma",
                        help="Contrôle la part d'information hiérarchique utilisée par la décomposition de Schur.",
                    )
                    schur_keep_monotonic = st.checkbox(
                        "Préserver l'ordre monotone du clustering", value=True,
                        key="portfolio_schur_monotonic",
                    )

        if selected_engine == "Riskfolio-Lib" and selected_method == "worst_case":
            st.markdown("**Paramètres du modèle en pire cas**")
            wc_columns = st.columns(4)
            uncertainty_options = {"Boîte": "box", "Ellipsoïde": "ellip", "Aucun": "none"}
            with wc_columns[0]:
                wc_mean_label = st.selectbox(
                    "Incertitude sur le rendement moyen", list(uncertainty_options),
                    key="portfolio_wc_mean_set",
                )
                wc_mean_set = uncertainty_options[wc_mean_label]
                wc_covariance_label = st.selectbox(
                    "Incertitude sur la covariance", list(uncertainty_options),
                    key="portfolio_wc_covariance_set",
                )
                wc_covariance_set = uncertainty_options[wc_covariance_label]
            with wc_columns[1]:
                box_methods = {
                    "Normale": "n", "Bootstrap stationnaire": "s", "Bootstrap circulaire": "c",
                    "Bootstrap mobile": "m", "Méthode delta": "d",
                }
                box_method_label = st.selectbox(
                    "Estimation de la boîte", list(box_methods), key="portfolio_wc_box_method",
                )
                wc_box_method = box_methods[box_method_label]
                ellipsoid_methods = {
                    "Normale": "n", "Bootstrap stationnaire": "s",
                    "Bootstrap circulaire": "c", "Bootstrap mobile": "m",
                }
                ellipsoid_method_label = st.selectbox(
                    "Estimation de l'ellipsoïde", list(ellipsoid_methods),
                    key="portfolio_wc_ellipsoid_method",
                )
                wc_ellipsoid_method = ellipsoid_methods[ellipsoid_method_label]
            with wc_columns[2]:
                wc_significance = st.slider(
                    "Niveau de significativité", min_value=1, max_value=20, value=5,
                    format="%d%%", key="portfolio_wc_significance",
                ) / 100.0
                wc_simulations = st.select_slider(
                    "Simulations de bootstrap", options=[500, 1000, 3000, 5000], value=1000,
                    key="portfolio_wc_simulations",
                )
                wc_window = st.number_input(
                    "Taille des blocs", min_value=2, max_value=20, value=3, step=1,
                    key="portfolio_wc_window",
                )
            with wc_columns[3]:
                wc_diagonal_covariance = st.checkbox(
                    "Erreur de covariance diagonale", value=False, key="portfolio_wc_diagonal",
                    help="Ne conserve que la diagonale des matrices d'erreur de covariance.",
                )
                wc_mean_deviation = st.number_input(
                    "Écart du rendement moyen", min_value=0.0, max_value=0.5, value=0.10,
                    step=0.01, key="portfolio_wc_mean_deviation",
                )
                wc_covariance_deviation = st.number_input(
                    "Écart de covariance", min_value=0.0, max_value=0.5, value=0.10,
                    step=0.01, key="portfolio_wc_covariance_deviation",
                )
                wc_seed = st.number_input(
                    "Graine aléatoire", min_value=0, max_value=2147483647, value=0, step=1,
                    key="portfolio_wc_seed",
                )
            distance_options = {"Normale": "normal", "Distribution libre": "general"}
            wc_distance_columns = st.columns(2)
            with wc_distance_columns[0]:
                wc_mean_distance_label = st.selectbox(
                    "Distance ellipsoïdale du rendement moyen", list(distance_options),
                    key="portfolio_wc_mean_distance",
                )
                wc_mean_distance = distance_options[wc_mean_distance_label]
            with wc_distance_columns[1]:
                wc_covariance_distance_label = st.selectbox(
                    "Distance ellipsoïdale de la covariance", list(distance_options),
                    key="portfolio_wc_covariance_distance",
                )

        supports_frontier = (
            (selected_engine == "skfolio" and selected_method == "MeanRisk")
            or (selected_engine == "Riskfolio-Lib" and selected_method == "classic")
        )
        if supports_frontier:
            frontier_points = st.slider(
                "Nombre de portefeuilles sur la frontière efficiente", min_value=3, max_value=24,
                value=12, key="portfolio_frontier_points",
            )
        else:
            frontier_points = 0
            st.caption("La frontière efficiente est calculée pour les méthodes moyenne-risque compatibles.")

    st.caption(
        "L'optimisation complète sert à estimer les pondérations actuelles. La validation chronologique réajuste les poids sur la période ancienne et les applique à la période récente, sans mélange des dates."
    )
    if st.button("Lancer l'analyse complète", type="primary", key="portfolio_optimize_button"):
        try:
            if portfolio_rf_rate is None:
                raise ValueError("Renseignez le taux sans risque annuel dans la devise de référence du portefeuille.")
            opt_symbols = [item.strip().upper() for item in symbols_text.split(",") if item.strip()]
            if len(opt_symbols) < 2:
                raise ValueError("Saisissez au moins deux tickers dans le champ du portefeuille.")
            if len(set(opt_symbols)) != len(opt_symbols):
                raise ValueError("Chaque ticker doit apparaître une seule fois.")
            if len(opt_symbols) > 30:
                raise ValueError("Limitez l'univers à 30 actions pour conserver une optimisation stable.")
            with st.spinner(f"Chargement des cours et analyse complète avec {engine_label}…"):
                market_data_results = {
                    name: fetch_history(
                        name, period, keys, int(st.session_state.settings_minimum_rows),
                        int(st.session_state.settings_timeout), st.session_state.settings_eodhd_exchange,
                    )
                    for name in opt_symbols
                }
                market_currency_codes = {
                    name: normalize_currency_code(
                        fetch_fundamentals(name, keys).get("currency")
                    )[0]
                    for name in opt_symbols
                }
                returns_frame = pd.concat(
                    {name: returns(result[1].close) for name, result in market_data_results.items()}, axis=1
                ).replace([np.inf, -np.inf], np.nan)
                coverage_counts = returns_frame.count().to_dict()
                excluded_short_series: list[str] = []
                if portfolio_series_policy.startswith("Exclure"):
                    excluded_short_series = [
                        str(name) for name, count in coverage_counts.items()
                        if count < int(portfolio_minimum_observations)
                    ]
                    returns_frame = returns_frame.drop(columns=excluded_short_series, errors="ignore")
                    if returns_frame.shape[1] < 2:
                        raise ValueError(
                            "Après l'exclusion des séries sous le seuil choisi, il reste moins de deux titres."
                        )
                returns_frame = returns_frame.dropna(how="any")
                analysis = run_portfolio_analysis(
                    returns_frame,
                    engine=selected_engine,
                    method=selected_method,
                    objective=selected_objective,
                    risk_measure=selected_risk_measure,
                    max_asset_weight=max_asset_weight,
                    allow_short=allow_short,
                    annual_risk_free_rate=float(portfolio_rf_rate),
                    risk_aversion=float(risk_aversion),
                    confidence=confidence_percent / 100.0,
                    mean_estimator=mean_estimator,
                    covariance_estimator=covariance_estimator,
                    hierarchy_model=hierarchy_model,
                    codependence=codependence,
                    linkage=linkage,
                    opt_k_method=opt_k_method,
                    cluster_count=int(cluster_count) if cluster_count is not None else None,
                    max_clusters=int(max_clusters),
                    bins_info=int(bins_info) if isinstance(bins_info, float) else bins_info,
                    alpha_tail=float(alpha_tail),
                    gerber_threshold=float(gerber_threshold),
                    leaf_order=bool(leaf_order),
                    relaxed_version=relaxed_version,
                    transaction_cost_bps=float(transaction_cost_bps),
                    annual_management_fee=float(annual_management_fee),
                    robustness_radius=float(robustness_radius),
                    schur_gamma=float(schur_gamma),
                    schur_keep_monotonic=bool(schur_keep_monotonic),
                    wc_mean_set=wc_mean_set,
                    wc_covariance_set=wc_covariance_set,
                    wc_box_method=wc_box_method,
                    wc_ellipsoid_method=wc_ellipsoid_method,
                    wc_significance=float(wc_significance),
                    wc_simulations=int(wc_simulations),
                    wc_window=int(wc_window),
                    wc_diagonal_covariance=bool(wc_diagonal_covariance),
                    wc_mean_deviation=float(wc_mean_deviation),
                    wc_covariance_deviation=float(wc_covariance_deviation),
                    wc_mean_distance=wc_mean_distance,
                    wc_covariance_distance=wc_covariance_distance,
                    wc_seed=int(wc_seed),
                    mvsk_aversion=mvsk_aversion,
                    mvsk_solver=mvsk_solver,
                    frontier_points=int(frontier_points),
                    validation_fraction=validation_percent / 100.0,
                )
                st.session_state.portfolio_engine_analysis = analysis
                st.session_state.portfolio_engine_config = {
                    "symbols": opt_symbols,
                    "period": period,
                    "strategy_label": selected_method_label,
                    "objective": selected_objective,
                    "risk_measure": selected_risk_measure if risk_measure_supported else risk_measure_note,
                    "max_asset_weight": float(max_asset_weight),
                    "allow_short": bool(allow_short),
                    "risk_aversion": float(risk_aversion),
                    "confidence": confidence_percent / 100.0,
                    "validation_fraction": validation_percent / 100.0,
                    "annual_risk_free_rate": float(portfolio_rf_rate),
                    "risk_free_currency": portfolio_currency,
                    "short_series_policy": portfolio_series_policy,
                    "minimum_observations_per_title": int(portfolio_minimum_observations),
                    "excluded_short_series": excluded_short_series,
                    "coverage_counts": {str(name): int(count) for name, count in coverage_counts.items()},
                    "data_sources": {
                        name: {
                            "provider": result[0],
                            "adjustment": result[2],
                            "currency": market_currency_codes.get(name) or "inconnue",
                        }
                        for name, result in market_data_results.items()
                    },
                    "transaction_cost_bps": float(transaction_cost_bps),
                    "annual_management_fee": float(annual_management_fee),
                    "frontier_points": int(frontier_points),
                    "initial_capital": float(st.session_state.get("portfolio_initial_capital", 10000.0)),
                    "mean_estimator": mean_estimator,
                    "covariance_estimator": covariance_estimator,
                    "hierarchy_model": hierarchy_model,
                    "codependence": codependence,
                    "linkage": linkage,
                    "opt_k_method": opt_k_method,
                    "cluster_count": int(cluster_count) if cluster_count is not None else None,
                    "max_clusters": int(max_clusters),
                    "bins_info": int(bins_info) if isinstance(bins_info, float) else bins_info,
                    "alpha_tail": float(alpha_tail),
                    "gerber_threshold": float(gerber_threshold),
                    "leaf_order": bool(leaf_order),
                    "relaxed_version": relaxed_version,
                    "robustness_radius": float(robustness_radius),
                    "schur_gamma": float(schur_gamma),
                    "schur_keep_monotonic": bool(schur_keep_monotonic),
                    "wc_mean_set": wc_mean_set,
                    "wc_covariance_set": wc_covariance_set,
                    "wc_box_method": wc_box_method,
                    "wc_ellipsoid_method": wc_ellipsoid_method,
                    "wc_significance": float(wc_significance),
                    "wc_simulations": int(wc_simulations),
                    "wc_window": int(wc_window),
                    "wc_diagonal_covariance": bool(wc_diagonal_covariance),
                    "wc_mean_deviation": float(wc_mean_deviation),
                    "wc_covariance_deviation": float(wc_covariance_deviation),
                    "wc_mean_distance": wc_mean_distance,
                    "wc_covariance_distance": wc_covariance_distance,
                    "wc_seed": int(wc_seed),
                    "mvsk_aversion": mvsk_aversion,
                    "mvsk_solver": mvsk_solver,
                }
        except (PortfolioOptimizationError, ValueError) as exc:
            st.error(f"Analyse impossible : {exc}")
        except Exception as exc:
            st.error(f"Impossible de préparer l'univers ou le rapport : {exc}")

    analysis = st.session_state.get("portfolio_engine_analysis")
    if isinstance(analysis, PortfolioAnalysis):
        config = st.session_state.get("portfolio_engine_config", {})
        engine_title = "SKfolio" if analysis.engine == "skfolio" else "Riskfolio-Lib"
        method_labels = SKFOLIO_METHODS if analysis.engine == "skfolio" else RISKFOLIO_METHODS
        method_title = next((label for label, code in method_labels.items() if code == analysis.method), analysis.method)
        objective_used = (
            analysis.method == "MeanRisk"
            or analysis.method in {"classic", "hierarchical", "worst_case", "owa", "mvsk"}
        )
        result_title = f"**{engine_title} · {method_title} · {analysis.risk_measure}**"
        if not (
            analysis.method in SKFOLIO_METHODS_WITH_RISK_MEASURE
            if analysis.engine == "skfolio"
            else analysis.method in RISKFOLIO_METHODS_WITH_RISK_MEASURE
        ):
            result_title = f"**{engine_title} · {method_title}**"
        if objective_used:
            result_title += f" · {analysis.objective}"
        st.markdown(result_title)
        st.caption(
            f"Échantillon complet : {analysis.fit_start} – {analysis.fit_end} · "
            f"{len(analysis.asset_returns):,} rendements communs. "
            "Les résultats historiques complets sont descriptifs et ne constituent pas une validation prédictive."
        )
        st.caption(
            f"Taux sans risque : {config.get('annual_risk_free_rate', float('nan')):.2%} "
            f"en {config.get('risk_free_currency', 'devise inconnue')} · "
            f"gestion des séries courtes : {config.get('short_series_policy', 'non précisée')}."
        )
        if config.get("excluded_short_series"):
            st.warning(
                "Titres retirés car leur historique était sous le seuil choisi : "
                + ", ".join(config["excluded_short_series"])
                + "."
            )
        source_table = [
            {
                "Ticker": ticker,
                "Source": details.get("provider", "—"),
                "Base d'ajustement": details.get("adjustment", "—"),
                "Devise": details.get("currency", "—"),
                "Observations": config.get("coverage_counts", {}).get(ticker, "—"),
            }
            for ticker, details in config.get("data_sources", {}).items()
        ]
        if source_table:
            with st.expander("Sources de prix par titre"):
                st.dataframe(pd.DataFrame(source_table), width="stretch", hide_index=True)
            portfolio_source_currencies = {
                details.get("currency") for details in config.get("data_sources", {}).values()
                if details.get("currency") not in {None, "inconnue"}
            }
            if len(portfolio_source_currencies) > 1:
                st.warning(
                    "Les cotations du portefeuille utilisent plusieurs devises ("
                    + ", ".join(sorted(portfolio_source_currencies))
                    + "). Les rendements ne sont pas corrigés des variations de change."
                )
        parameter_labels = {
            "strategy_label": "Stratégie",
            "objective": "Objectif",
            "risk_measure": "Mesure de risque",
            "max_asset_weight": "Poids maximal par action",
            "allow_short": "Ventes à découvert autorisées",
            "risk_aversion": "Aversion au risque",
            "confidence": "Niveau de confiance",
            "validation_fraction": "Part de validation chronologique",
            "annual_risk_free_rate": "Taux sans risque annuel",
            "transaction_cost_bps": "Coûts de transaction (points de base)",
            "annual_management_fee": "Frais de gestion annuels",
            "mean_estimator": "Estimateur de rendement moyen",
            "covariance_estimator": "Estimateur de covariance",
            "hierarchy_model": "Modèle hiérarchique",
            "codependence": "Mesure de dépendance",
            "linkage": "Méthode de clustering",
            "opt_k_method": "Règle de sélection automatique des clusters",
            "cluster_count": "Nombre de clusters imposé",
            "max_clusters": "Nombre maximal de clusters",
            "bins_info": "Discrétisation de l'information mutuelle",
            "alpha_tail": "Seuil de dépendance de queue",
            "gerber_threshold": "Seuil Gerber",
            "leaf_order": "Ordre des feuilles du dendrogramme",
            "relaxed_version": "Version de parité relâchée",
            "robustness_radius": "Rayon Wasserstein",
            "schur_gamma": "Paramètre gamma de Schur",
            "schur_keep_monotonic": "Ordre monotone du clustering",
            "wc_mean_set": "Ensemble d'incertitude du rendement moyen",
            "wc_covariance_set": "Ensemble d'incertitude de la covariance",
            "wc_box_method": "Estimation de la boîte d'incertitude",
            "wc_ellipsoid_method": "Estimation de l'ellipsoïde",
            "wc_significance": "Significativité du modèle pire cas",
            "wc_simulations": "Simulations de bootstrap",
            "wc_window": "Taille des blocs bootstrap",
            "wc_diagonal_covariance": "Erreur de covariance diagonale",
            "wc_mean_deviation": "Écart de rendement moyen",
            "wc_covariance_deviation": "Écart de covariance",
            "wc_mean_distance": "Distance sur le rendement moyen",
            "wc_covariance_distance": "Distance sur la covariance",
            "wc_seed": "Graine aléatoire",
            "mvsk_aversion": "Aversion variance / asymétrie / kurtosis",
            "mvsk_solver": "Solveur MVSK",
            "frontier_points": "Portefeuilles sur la frontière efficiente",
        }
        parameter_value_labels = {
            "mean_estimator": {code: label for label, code in RISKFOLIO_MEAN_METHODS.items()},
            "covariance_estimator": {code: label for label, code in RISKFOLIO_COV_METHODS.items()},
            "hierarchy_model": {code: label for label, code in RISKFOLIO_HIERARCHICAL_MODELS.items()},
            "codependence": {
                "pearson": "Pearson", "spearman": "Spearman", "kendall": "Kendall",
                "gerber1": "Gerber 1", "gerber2": "Gerber 2",
                "abs_pearson": "Pearson absolu", "abs_spearman": "Spearman absolu",
                "abs_kendall": "Kendall absolu", "distance": "Corrélation de distance",
                "mutual_info": "Information mutuelle", "tail": "Dépendance de queue",
            },
            "linkage": {
                "single": "Liaison simple", "complete": "Liaison complète", "average": "Liaison moyenne",
                "weighted": "Liaison pondérée", "centroid": "Centroïde", "median": "Médiane",
                "ward": "Ward", "DBHT": "DBHT",
            },
            "opt_k_method": {"twodiff": "Écart de dispersion (twodiff)", "stdsil": "Silhouette standardisé"},
            "wc_mean_set": {"box": "Boîte", "ellip": "Ellipsoïde", "none": "Aucun"},
            "wc_covariance_set": {"box": "Boîte", "ellip": "Ellipsoïde", "none": "Aucun"},
            "wc_box_method": {"n": "Normale", "s": "Bootstrap stationnaire", "c": "Bootstrap circulaire", "m": "Bootstrap mobile", "d": "Méthode delta"},
            "wc_ellipsoid_method": {"n": "Normale", "s": "Bootstrap stationnaire", "c": "Bootstrap circulaire", "m": "Bootstrap mobile"},
            "wc_mean_distance": {"normal": "Normale", "general": "Distribution libre"},
            "wc_covariance_distance": {"normal": "Normale", "general": "Distribution libre"},
        }
        with st.expander("Hypothèses effectivement appliquées", expanded=False):
            parameter_rows = []
            for setting, label in parameter_labels.items():
                value = config.get(setting)
                if value is None or value == "":
                    continue
                if setting in {"max_asset_weight", "confidence", "validation_fraction", "annual_risk_free_rate", "annual_management_fee", "wc_significance", "alpha_tail", "gerber_threshold"}:
                    rendered = f"{float(value):.2%}"
                elif setting in {"transaction_cost_bps", "wc_mean_deviation", "wc_covariance_deviation", "robustness_radius", "schur_gamma"}:
                    rendered = f"{float(value):.3f}"
                elif isinstance(value, bool):
                    rendered = "Oui" if value else "Non"
                elif setting == "bins_info":
                    rendered = str(value)
                else:
                    rendered = parameter_value_labels.get(setting, {}).get(value, str(value))
                parameter_rows.append({"Paramètre": label, "Valeur": rendered})
            st.dataframe(pd.DataFrame(parameter_rows), width="stretch", hide_index=True)
        if analysis.engine_notes:
            with st.expander("Avertissements du solveur", expanded=True):
                for engine_note in analysis.engine_notes:
                    st.warning(engine_note)
        if analysis.engine == "skfolio" and analysis.method in {"EqualWeighted", "InverseVolatility"}:
            st.info("Cette méthode de référence génère directement ses poids et ne contraint pas le plafond de pondération choisi.")
        if analysis.engine == "Riskfolio-Lib" and analysis.method == "worst_case":
            st.info("Le modèle pire cas de Riskfolio-Lib optimise ici une formulation robuste moyenne-variance ; les autres mesures restent visibles dans les diagnostics historiques.")

        allocated_capital = st.number_input(
            "Capital hypothétique à répartir", min_value=100.0, max_value=1000000000.0,
            value=float(config.get("initial_capital", 10000.0)), step=1000.0,
            key="portfolio_initial_capital",
        )
        weights_table = analysis.weights.rename_axis("Action").rename("Poids").to_frame()
        weights_table["Allocation théorique"] = weights_table["Poids"] * allocated_capital
        weights_table = weights_table.sort_values("Poids", ascending=False)
        metric_columns = st.columns(4)
        metric_columns[0].metric("Actions", f"{len(analysis.weights)}")
        metric_columns[1].metric("Capital investi net", f"{analysis.weights.sum():.1%}")
        metric_columns[2].metric("Exposition brute", f"{analysis.weights.abs().sum():.1%}")
        metric_columns[3].metric("Concentration max.", f"{analysis.weights.abs().max():.1%}")
        st.dataframe(
            weights_table.style.format({"Poids": "{:.2%}", "Allocation théorique": "{:,.2f}"}),
            width="stretch",
        )
        st.download_button(
            "Télécharger les pondérations CSV",
            data=weights_table.to_csv().encode("utf-8-sig"),
            file_name="ponderations_portefeuille.csv",
            mime="text/csv",
            key="portfolio_weights_download",
        )

        allocation_tab, risk_report_tab, frontier_tab, validation_tab, data_tab = st.tabs(
            ["Allocation & performance", "Risques & rapports", "Frontière efficiente", "Validation chronologique", "Données & corrélations"]
        )
        with allocation_tab:
            allocation_col, performance_col = st.columns([1, 1.5])
            with allocation_col:
                allocation_chart = go.Figure(go.Bar(
                    x=analysis.weights.index,
                    y=analysis.weights.values,
                    marker_color=["#aab4af" if value < 0 else "#54dfc3" for value in analysis.weights.values],
                    text=[f"{value:.1%}" for value in analysis.weights.values],
                    textposition="outside",
                    name="Poids cible",
                ))
                allocation_chart.update_layout(
                    title="Pondérations optimisées", yaxis_title="Poids", template=chart_theme,
                    height=420, margin={"l": 10, "r": 10, "t": 55, "b": 10},
                )
                st.plotly_chart(allocation_chart, width="stretch")
            with performance_col:
                wealth = (1.0 + analysis.full_returns).cumprod()
                portfolio_chart = go.Figure(go.Scatter(
                    x=wealth.index, y=wealth, mode="lines", name="Portefeuille optimisé",
                    line={"color": "#54dfc3", "width": 2.5},
                ))
                equal_weight_returns = analysis.asset_returns.mean(axis=1)
                portfolio_chart.add_trace(go.Scatter(
                    x=equal_weight_returns.index,
                    y=(1.0 + equal_weight_returns).cumprod(),
                    mode="lines", name="Équipondéré (comparatif)",
                    line={"color": "#aab4af", "width": 1.6, "dash": "dot"},
                ))
                portfolio_chart.update_layout(
                    title="Croissance historique de 1 unité", yaxis_title="Valeur cumulée",
                    template=chart_theme, height=420,
                    margin={"l": 10, "r": 10, "t": 55, "b": 10}, legend_orientation="h",
                )
                st.plotly_chart(portfolio_chart, width="stretch")
            drawdown = wealth / wealth.cummax() - 1.0
            drawdown_chart = go.Figure(go.Scatter(
                x=drawdown.index, y=drawdown, fill="tozeroy", mode="lines",
                name="Baisse depuis le sommet", line={"color": "#aab4af"},
            ))
            drawdown_chart.update_layout(
                title="Épisodes de baisse historiques", yaxis_tickformat=".0%",
                template=chart_theme, height=300, margin={"l": 10, "r": 10, "t": 50, "b": 10},
            )
            st.plotly_chart(drawdown_chart, width="stretch")
        with risk_report_tab:
            if analysis.engine == "skfolio" and analysis.full_metrics is not None:
                st.markdown("**Mesures calculées par le portefeuille SKfolio**")
                metric_table = analysis.full_metrics.rename("Valeur").to_frame()
                st.dataframe(metric_table, width="stretch")
                metrics_csv = metric_table.to_csv().encode("utf-8-sig")
                st.download_button(
                    "Télécharger toutes les mesures SKfolio (CSV)", metrics_csv,
                    file_name="mesures_skfolio.csv", mime="text/csv", key="skfolio_metrics_download",
                )
                st.markdown("**Graphiques natifs SKfolio**")
                try:
                    skfolio_plots = [
                        ("Composition", lambda: analysis.full_portfolio.plot_composition()),
                        ("Croissance cumulée", lambda: analysis.full_portfolio.plot_cumulative_returns()),
                        ("Baisses", lambda: analysis.full_portfolio.plot_drawdowns()),
                        ("Rendements", lambda: analysis.full_portfolio.plot_returns()),
                        ("Distribution des rendements", lambda: analysis.full_portfolio.plot_returns_distribution()),
                        ("Ratio de Sharpe glissant (63 séances)", lambda: analysis.full_portfolio.plot_rolling_measure(window=63)),
                    ]
                    native_columns = st.columns(2)
                    for plot_index, (plot_title, draw_plot) in enumerate(skfolio_plots):
                        with native_columns[plot_index % 2]:
                            st.markdown(f"**{plot_title}**")
                            st.plotly_chart(draw_plot(), width="stretch")
                except Exception as exc:
                    st.info(f"Les graphiques natifs SKfolio sont indisponibles pour ce portefeuille : {exc}")
                with st.expander("Rapport HTML complet QuantStats", expanded=False):
                    try:
                        risk_report = fetch_quantstats_report(
                            analysis.full_returns, None, float(config.get("annual_risk_free_rate", 0.04)),
                            title=f"Portefeuille optimisé — SKfolio — {analysis.method}",
                        )
                        st.iframe(risk_report, height=1650, tab_index=0)
                    except Exception as exc:
                        st.warning(f"Le rapport QuantStats n'a pas pu être généré : {exc}")
            else:
                st.markdown("**Rapport de performance complet**")
                try:
                    risk_report = fetch_quantstats_report(
                        analysis.full_returns, None, float(config.get("annual_risk_free_rate", 0.04)),
                        title=f"Portefeuille optimisé — {analysis.engine} — {analysis.method}",
                    )
                    st.iframe(risk_report, height=1650, tab_index=0)
                except Exception as exc:
                    st.error(f"Le rapport de performance n'a pas pu être généré : {exc}")

            if analysis.engine == "Riskfolio-Lib" and analysis.riskfolio_returns is not None:
                st.markdown("**Graphiques natifs Riskfolio-Lib**")
                try:
                    import matplotlib.pyplot as plt
                    import riskfolio as rp

                    native_weights = analysis.weights.reindex(
                        analysis.riskfolio_returns.columns
                    ).to_frame("Poids")
                    native_alpha = (
                        float(analysis.riskfolio_portfolio.alpha)
                        if analysis.riskfolio_portfolio is not None else 0.05
                    )
                    native_rf = (1.0 + float(config.get("annual_risk_free_rate", 0.04))) ** (1.0 / 252.0) - 1.0
                    native_rm = analysis.riskfolio_measure or "MV"
                    riskfolio_tabs = st.tabs(["Allocation & statistiques", "Risque & distributions", "Dépendances"])

                    def render_riskfolio_charts(
                        chart_specs: list[tuple[str, Any]],
                        *,
                        columns_count: int = 2,
                    ) -> None:
                        chart_columns = st.columns(columns_count)
                        for chart_index, (chart_title, draw_chart) in enumerate(chart_specs):
                            with chart_columns[chart_index % columns_count]:
                                st.markdown(f"**{chart_title}**")
                                try:
                                    chart_axis = draw_chart()
                                    chart_figure = chart_axis.get_figure() if hasattr(chart_axis, "get_figure") else chart_axis
                                    st.pyplot(chart_figure, clear_figure=True)
                                    plt.close(chart_figure)
                                except Exception as chart_error:
                                    st.warning(f"{chart_title} indisponible pour cette combinaison : {chart_error}")

                    with riskfolio_tabs[0]:
                        render_riskfolio_charts([
                            ("Répartition du capital", lambda: rp.plot_pie(native_weights, title="Répartition du capital")),
                            ("Pondérations par action", lambda: rp.plot_bar(native_weights, title="Pondérations par action")),
                            ("Séries de rendement des actifs", lambda: rp.plot_series(analysis.riskfolio_returns, native_weights)),
                            ("Tableau statistique natif Riskfolio-Lib", lambda: rp.plot_table(
                                analysis.riskfolio_returns, native_weights, alpha=native_alpha, MAR=native_rf,
                            )),
                        ])
                    with riskfolio_tabs[1]:
                        render_riskfolio_charts([
                            ("Contribution au risque", lambda: rp.plot_risk_con(
                                native_weights, analysis.riskfolio_returns, rm=native_rm,
                                alpha=native_alpha, rf=native_rf,
                            )),
                            ("Distribution des rendements", lambda: rp.plot_hist(
                                analysis.riskfolio_returns, native_weights, alpha=native_alpha,
                            )),
                            ("Étendue des rendements", lambda: rp.plot_range(
                                analysis.riskfolio_returns, native_weights, alpha=native_alpha,
                            )),
                            ("Drawdown natif", lambda: rp.plot_drawdown(
                                analysis.riskfolio_returns, native_weights, alpha=native_alpha,
                            )),
                        ])
                    with riskfolio_tabs[2]:
                        if analysis.asset_returns.shape[1] < 4:
                            st.info("Les vues de réseau et de clustering nécessitent au moins quatre actions dans l'univers.")
                        else:
                            dependency_args = {
                                "codependence": config.get("codependence", "pearson"),
                                "linkage": config.get("linkage", "single"),
                                "opt_k_method": config.get("opt_k_method", "twodiff"),
                                "k": config.get("cluster_count"),
                                "max_k": min(config.get("max_clusters", 10), analysis.asset_returns.shape[1]),
                                "bins_info": config.get("bins_info", "KN"),
                                "alpha_tail": config.get("alpha_tail", 0.05),
                                "gs_threshold": config.get("gerber_threshold", 0.5),
                                "leaf_order": config.get("leaf_order", True),
                            }
                            render_riskfolio_charts([
                                ("Réseau de dépendance", lambda: rp.plot_network(
                                    analysis.asset_returns, **dependency_args,
                                )),
                                ("Réseau avec allocations", lambda: rp.plot_network_allocation(
                                    analysis.asset_returns, native_weights,
                                    codependence=dependency_args["codependence"],
                                    linkage=dependency_args["linkage"],
                                    bins_info=dependency_args["bins_info"],
                                    alpha_tail=dependency_args["alpha_tail"],
                                    gs_threshold=dependency_args["gs_threshold"],
                                    leaf_order=dependency_args["leaf_order"],
                                )),
                                ("Dendrogramme", lambda: rp.plot_dendrogram(
                                    analysis.asset_returns, **dependency_args,
                                )),
                                ("Clustering hiérarchique", lambda: rp.plot_clusters(
                                    analysis.asset_returns, **dependency_args,
                                )),
                                ("Clustering en réseau", lambda: rp.plot_clusters_network(
                                    analysis.asset_returns, **dependency_args,
                                )),
                            ])
                except ImportError as exc:
                    st.warning(f"Les graphiques natifs Riskfolio-Lib ne sont pas disponibles : {exc}")

        with frontier_tab:
            if analysis.frontier is not None and not analysis.frontier.empty:
                frontier_plot = go.Figure()
                frontier_plot.add_trace(go.Scatter(
                    x=analysis.frontier["Volatilité annualisée"],
                    y=analysis.frontier["Rendement annualisé"],
                    mode="lines+markers+text",
                    text=analysis.frontier.index,
                    textposition="top center",
                    marker={"size": 8, "color": "#54dfc3"},
                    line={"color": "#54dfc3", "width": 2},
                    name="Frontière efficiente",
                ))
                frontier_plot.update_layout(
                    title="Frontière efficiente annualisée", xaxis_title="Volatilité annualisée",
                    yaxis_title="Rendement annualisé composé", yaxis_tickformat=".0%",
                    template=chart_theme, height=460,
                )
                st.plotly_chart(frontier_plot, width="stretch")
                st.dataframe(analysis.frontier.style.format({
                    "Rendement annualisé": "{:.2%}",
                    "Volatilité annualisée": "{:.2%}",
                    "Sharpe historique": "{:.3f}",
                }), width="stretch")
                if analysis.engine == "Riskfolio-Lib" and analysis.frontier_weights is not None:
                    try:
                        import matplotlib.pyplot as plt
                        import riskfolio as rp

                        native_axis = rp.plot_frontier(
                            w_frontier=analysis.frontier_weights.T,
                            returns=analysis.asset_returns,
                            mu=analysis.riskfolio_portfolio.mu,
                            cov=analysis.riskfolio_portfolio.cov,
                            rm=analysis.riskfolio_measure or "MV",
                            alpha=float(analysis.riskfolio_portfolio.alpha) if analysis.riskfolio_portfolio is not None else 0.05,
                            rf=(1.0 + float(config.get("annual_risk_free_rate", 0.04))) ** (1.0 / 252.0) - 1.0,
                            w=analysis.weights.reindex(analysis.asset_returns.columns).to_frame("Poids"),
                        )
                        native_figure = native_axis.get_figure()
                        st.pyplot(native_figure, clear_figure=True)
                        plt.close(native_figure)
                    except Exception as exc:
                        st.info(f"La visualisation native Riskfolio-Lib de la frontière est indisponible : {exc}")
                st.download_button(
                    "Télécharger les résultats de frontière (CSV)",
                    data=analysis.frontier.to_csv().encode("utf-8-sig"),
                    file_name="frontiere_efficiente.csv", mime="text/csv", key="frontier_download",
                )
            elif analysis.frontier_note:
                st.info(analysis.frontier_note)
            else:
                st.info("Cette stratégie ne produit pas de frontière efficiente. Choisissez une méthode moyenne-risque pour afficher ce diagnostic.")
        with validation_tab:
            if analysis.validation_returns is None or analysis.validation_returns.empty:
                st.info("La série est trop courte pour former une période de validation distincte d'au moins 20 séances.")
            else:
                st.caption(
                    f"Poids estimés du {analysis.fit_start} au {analysis.validation_start} ; "
                    f"performance mesurée du {analysis.validation_start} au {analysis.validation_end}. "
                    "La période récente n'entre pas dans l'ajustement des poids de validation."
                )
                if analysis.validation_weights is not None:
                    validation_weights_table = analysis.validation_weights.rename_axis("Action").rename("Poids").to_frame()
                    st.dataframe(validation_weights_table.style.format({"Poids": "{:.2%}"}), width="stretch")
                validation_wealth = (1.0 + analysis.validation_returns).cumprod()
                validation_chart = go.Figure(go.Scatter(
                    x=validation_wealth.index, y=validation_wealth, mode="lines",
                    line={"color": "#54dfc3", "width": 2.5}, name="Validation hors échantillon",
                ))
                validation_chart.update_layout(
                    title="Croissance de 1 unité — période non utilisée pour l'ajustement",
                    yaxis_title="Valeur cumulée", template=chart_theme, height=390,
                )
                st.plotly_chart(validation_chart, width="stretch")
                if analysis.validation_metrics is not None:
                    st.markdown("**Mesures hors échantillon calculées par SKfolio**")
                    st.dataframe(analysis.validation_metrics.rename("Valeur").to_frame(), width="stretch")
                try:
                    validation_report = fetch_quantstats_report(
                        analysis.validation_returns, None,
                        float(config.get("annual_risk_free_rate", 0.04)),
                        title="Validation chronologique hors échantillon",
                    )
                    st.iframe(validation_report, height=1500, tab_index=0)
                except Exception as exc:
                    st.warning(f"Le rapport hors échantillon n'a pas pu être généré : {exc}")
        with data_tab:
            st.markdown("**Historique des rendements communs**")
            st.dataframe(analysis.asset_returns.tail(30).style.format("{:.2%}"), width="stretch")
            correlation = analysis.asset_returns.corr()
            correlation_chart = go.Figure(go.Heatmap(
                z=correlation.values, x=correlation.columns, y=correlation.index,
                zmin=-1, zmax=1, colorscale="RdBu", text=correlation.round(2).values,
                texttemplate="%{text}", colorbar_title="Corrélation",
            ))
            correlation_chart.update_layout(
                title="Matrice de corrélation des rendements", template=chart_theme, height=470,
            )
            st.plotly_chart(correlation_chart, width="stretch")
            st.download_button(
                "Télécharger les rendements utilisés (CSV)",
                data=analysis.asset_returns.to_csv().encode("utf-8-sig"),
                file_name="rendements_actifs.csv", mime="text/csv", key="returns_download",
            )
        if analysis.frontier_note:
            st.caption(analysis.frontier_note)

with kronos_tab:
    st.subheader("Prévision de chandeliers avec Kronos-mini")
    st.caption(
        "Kronos est un modèle de séries financières expérimental. Il projette des chandeliers OHLCV "
        "à partir de l'historique, sans garantir la performance ni la rentabilité."
    )
    kronos_root = Path(__file__).resolve().parent / "vendor" / "Kronos" / "model"
    if not kronos_root.is_dir():
        st.info(
            "Le modèle est facultatif et n'est pas encore installé. Après l'installation principale, "
            "activez l'environnement du projet et lancez « python apps/finance1/install_kronos.py » depuis la racine. "
            "Le premier calcul télécharge les poids du modèle depuis Hugging Face."
        )
    forecast_col, context_col = st.columns([1, 2])
    with forecast_col:
        forecast_horizon = st.selectbox(
            "Horizon de prévision (séances)", [20, 60, 120], index=0, key="kronos_horizon"
        )
        kronos_sample_count = st.number_input(
            "Tirages agrégés", min_value=1, max_value=100, value=20, step=1,
            key="kronos_sample_count",
            help="Kronos agrège les tirages pour réduire la dépendance à un seul chemin simulé.",
        )
        kronos_seed = st.number_input(
            "Graine de répétabilité", min_value=0, max_value=2_147_483_647, value=42, step=1,
            key="kronos_seed",
        )
        run_forecast = st.button("Calculer la prévision", type="primary", key="kronos_run")
    with context_col:
        st.caption(
            "L'application utilise Kronos-mini et jusqu'à 400 séances OHLCV récentes. Les prochaines dates suivent le calendrier reconnu de la place ; "
            "si ce calendrier est indisponible, les jours ouvrés génériques sont utilisés. Le code et les poids sont épinglés ; la graine fixe les tirages, "
            "mais certains accélérateurs matériels peuvent encore produire de petites différences."
        )
    if run_forecast:
        try:
            with st.spinner("Chargement du modèle puis calcul des chandeliers projetés…"):
                predictor, compute_device = fetch_kronos_predictor()
                forecast = forecast_ohlcv(
                    source_data, predictor, int(forecast_horizon),
                    seed=int(kronos_seed), sample_count=int(kronos_sample_count),
                    calendar_name=_exchange_calendar(fundamentals.get("exchange")),
                )
                if quote_conversion_factor != 1.0:
                    for column in ("open", "high", "low", "close"):
                        if column in forecast:
                            forecast[column] = forecast[column] * quote_conversion_factor
            st.session_state.kronos_result = {
                "forecast": forecast,
                "horizon": int(forecast_horizon),
                "seed": int(kronos_seed),
                "sample_count": int(kronos_sample_count),
                "device": compute_device,
                "symbol": symbol,
                "calendar_note": forecast.attrs.get("calendar_note", "calendrier non précisé"),
            }
        except (KronosUnavailableError, ValueError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Prévision Kronos impossible : {exc}")

    saved_forecast = st.session_state.get("kronos_result")
    if saved_forecast and saved_forecast["symbol"] == symbol:
        forecast = saved_forecast["forecast"]
        last_close = float(data.close.iloc[-1])
        forecast_close = pd.to_numeric(forecast["close"], errors="coerce").dropna()
        end_close = float(forecast_close.iloc[-1])
        projected_change = end_close / last_close - 1 if last_close else np.nan
        st.metric(
            "Clôture projetée à l'horizon", f"{end_close:,.2f} {currency}",
            f"{projected_change:+.2%} vs dernier cours",
        )
        forecast_fig = go.Figure()
        forecast_fig.add_trace(go.Scatter(
            x=data.index[-120:], y=data.close.iloc[-120:], name="Clôtures observées",
            line={"color": "#54dfc3", "width": 2},
        ))
        forecast_fig.add_trace(go.Scatter(
            x=forecast.index, y=forecast.close, name="Clôtures projetées",
            line={"color": "#aab4af", "width": 2, "dash": "dash"},
        ))
        if "high" in forecast and "low" in forecast:
            forecast_fig.add_trace(go.Scatter(
                x=forecast.index, y=forecast.high, name="Plus haut projeté", mode="lines",
                line={"color": "rgba(210,123,37,.25)", "width": 1},
            ))
            forecast_fig.add_trace(go.Scatter(
                x=forecast.index, y=forecast.low, name="Plus bas projeté", mode="lines",
                line={"color": "rgba(210,123,37,.25)", "width": 1}, fill="tonexty",
                fillcolor="rgba(210,123,37,.10)",
            ))
        forecast_fig.update_layout(
            height=480, template=chart_theme, margin={"l": 10, "r": 10, "t": 25, "b": 10},
            legend_orientation="h", yaxis_title=f"Cours ({currency})",
        )
        st.plotly_chart(forecast_fig, width="stretch")
        forecast_table = forecast.copy()
        forecast_table.index = forecast_table.index.strftime("%Y-%m-%d")
        numeric_columns = forecast_table.select_dtypes(include="number").columns
        st.dataframe(
            forecast_table.style.format({column: "{:,.2f}" for column in numeric_columns}, na_rep="—"),
            width="stretch",
        )
        st.caption(
            f"Modèle : Kronos-mini · calcul : {saved_forecast['device']} · horizon : {saved_forecast['horizon']} séances · "
            f"{saved_forecast['sample_count']} tirages · graine {saved_forecast['seed']}. "
            f"Dates futures : {saved_forecast.get('calendar_note', 'calendrier non précisé')}. "
            "Les prévisions sont incertaines et sensibles aux données et au régime de marché."
        )
    elif saved_forecast:
        st.caption("La prévision sauvegardée correspond à un autre ticker. Lancez un nouveau calcul pour l'action sélectionnée.")


with settings_tab:
    st.divider()
    st.subheader("Vérification des données reçues")
    st.caption("Cette vue décrit les valeurs réellement chargées pour le ticker sélectionné ; elle ne valide pas séparément les clés des fournisseurs non utilisés.")
    received_cols = st.columns(4)
    received_cols[0].metric("Ticker", symbol)
    received_cols[1].metric("Source des cours", provider)
    received_cols[2].metric("Lignes OHLC valides", f"{len(prices):,}")
    received_cols[3].metric("Devise source", source_currency_raw or source_currency)
    st.write(
        f"**Période reçue :** {prices.index.min().date()} – {prices.index.max().date()} · "
        f"**Ajustement :** {adjustment_basis} · **Devise d'analyse :** {currency}"
    )
    if fx_result is not None:
        st.caption(f"Taux de conversion appliqué : {fx_result.rate:.6f} · source : {fx_result.source} · date : {fx_result.observed_on.date()}.")
    elif manual_fx_applied:
        st.caption(f"Taux manuel appliqué : 1 {source_currency} = {fx_factor:.6f} {currency}.")
    quality = pd.DataFrame({
        "Champ": prices.columns,
        "Valeurs manquantes": [int(prices[column].isna().sum()) for column in prices.columns],
        "Couverture": [float(prices[column].notna().mean()) for column in prices.columns],
    }).set_index("Champ")
    st.markdown("**Qualité de l'historique reçu**")
    st.dataframe(quality.style.format({"Couverture": "{:.1%}"}), width="stretch")
    st.markdown("**Dernières lignes source (avant conversion de devise)**")
    st.dataframe(prices.tail(8).style.format({"open": "{:,.3f}", "high": "{:,.3f}", "low": "{:,.3f}", "close": "{:,.3f}", "volume": "{:,.0f}"}, na_rep="—"), width="stretch")

    st.markdown("**Profil et cohérence de la classe cotée**")
    profile_check = pd.DataFrame([
        ("Nom fourni", fundamentals.get("company", symbol)),
        ("Bourse / place", fundamentals.get("exchange", "—")),
        ("Devise de cotation reçue", source_currency_raw or source_currency),
        ("Cours de référence reçu", f"{raw_market_price:,.4f} {source_currency_raw or source_currency}"),
        ("Actions en circulation", f"{_safe_float(shares_outstanding):,.0f}" if shares_outstanding else "Non communiqué"),
        ("Capitalisation reçue (devise principale)", f"{_safe_float(raw_market_cap):,.0f} {source_currency}" if raw_market_cap else "Non communiquée"),
        ("Capitalisation implicite cours normalisé × actions", f"{share_class_review['implied_market_cap']:,.0f} {source_currency}" if np.isfinite(_safe_float(share_class_review["implied_market_cap"], np.nan)) else "Non calculable"),
    ], columns=["Contrôle", "Valeur"])
    st.dataframe(profile_check, width="stretch", hide_index=True)
    if share_class_review["needs_confirmation"]:
        st.warning("Vérification manuelle recommandée : " + "; ".join(share_class_review["details"]) + ".")
    else:
        st.success("Aucun écart simple entre capitalisation, cours et nombre d'actions n'a été détecté. Vérifiez tout de même le périmètre de la classe cotée.")

    statement_rows = []
    for name, label, table in (
        ("income", "Compte de résultat", income),
        ("balance", "Bilan", balance),
        ("cashflow", "Flux de trésorerie", cashflow),
    ):
        dates = pd.to_datetime(table.columns, errors="coerce").dropna() if not table.empty else pd.DatetimeIndex([])
        statement_rows.append({
            "État": label,
            "Source(s)": "Yahoo Finance, complété par FMP si configuré",
            "Lignes reçues": int(len(table)),
            "Périodes reçues": int(len(dates)),
            "Plus ancienne période": dates.min().date().isoformat() if len(dates) else "—",
            "Plus récente période": dates.max().date().isoformat() if len(dates) else "—",
            "Devise des tables": statement_currency_label,
        })
    st.markdown("**Couverture des états financiers reçus**")
    st.dataframe(pd.DataFrame(statement_rows), width="stretch", hide_index=True)

    derived_rows = [
        ("Taux d'impôt effectif", f"{financial_assumptions['tax_rate']:.1%}" if financial_assumptions["tax_rate"] is not None else "Non calculable"),
        ("Coût de la dette", f"{financial_assumptions['debt_cost']:.1%}" if financial_assumptions["debt_cost"] is not None else "Non calculable"),
        ("Croissance historique de départ", f"{financial_assumptions['growth']:.1%}" if financial_assumptions["growth"] is not None else "Historique insuffisant"),
        ("Source de la croissance", str(financial_assumptions["growth_source"] or "—")),
    ]
    st.markdown("**Hypothèses dérivées des états**")
    st.dataframe(pd.DataFrame(derived_rows, columns=["Calcul", "Valeur"]), width="stretch", hide_index=True)
    if st.button("Actualiser les données et refaire les contrôles", key="refresh_data_controls"):
        fetch_history.clear()
        fetch_fundamentals.clear()
        fetch_statements.clear()
        fetch_risk_free_rate.clear()
        fetch_fx_rate.clear()
        st.rerun()

with export_tab:
    st.subheader("Télécharger les données")
    st.caption(
        "Téléchargez une archive ZIP contenant les résultats calculés et les séries disponibles. "
        "Les tableaux sont fournis en CSV et les paramètres en JSON. Les clés API ne sont jamais exportées."
    )
    export_mode = st.radio(
        "Contenu de l’archive",
        ["Tout télécharger", "Choisir les catégories"],
        horizontal=True,
        key="data_export_mode",
    )
    export_categories = ["Quantitatif", "Fondamental", "Technique", "Portefeuille"]
    if export_mode == "Tout télécharger":
        selected_export_categories = export_categories
    else:
        selected_export_categories = st.multiselect(
            "Catégories à inclure",
            export_categories,
            default=export_categories,
            key="data_export_categories",
        )
    include_quarterly = False
    if "Fondamental" in selected_export_categories:
        include_quarterly = st.checkbox(
            "Inclure aussi les états financiers trimestriels",
            value=True,
            key="export_include_quarterly",
        )

    if not selected_export_categories:
        st.info("Choisissez au moins une catégorie pour préparer l’archive.")
    else:
        archive_files: dict[str, bytes] = {}
        export_notes: list[str] = []
        as_of = pd.Timestamp.now().date().isoformat()
        annual_rf = (
            getattr(risk_free_observation, "annual_rate", None)
            if risk_free_observation is not None else None
        )

        if "Technique" in selected_export_categories:
            archive_files["technique/cours_et_indicateurs_analyse.csv"] = _export_csv_bytes(data)
            archive_files["technique/cours_et_indicateurs_source.csv"] = _export_csv_bytes(source_data)
            backtest_frames = []
            for horizon in (5, 20, 60, 120):
                try:
                    result = signal_backtest(source_data, horizon).reset_index()
                    result["horizon_seances"] = horizon
                    backtest_frames.append(result)
                except (ValueError, KeyError):
                    continue
            if backtest_frames:
                archive_files["technique/backtest_signaux.csv"] = _export_csv_bytes(
                    pd.concat(backtest_frames, ignore_index=True), index=False,
                )
            current_signal_history = _conditional_signal_history(
                source_data, source_data.iloc[-1].get("signal_score") if not source_data.empty else None,
            )
            archive_files["technique/frequences_historiques_signal.json"] = _export_json_bytes(current_signal_history)
            saved_forecast = st.session_state.get("kronos_result")
            if isinstance(saved_forecast, dict) and saved_forecast.get("symbol") == symbol:
                forecast_frame = saved_forecast.get("forecast")
                if isinstance(forecast_frame, pd.DataFrame) and not forecast_frame.empty:
                    archive_files["technique/prevision_kronos.csv"] = _export_csv_bytes(forecast_frame)
                archive_files["technique/prevision_kronos.json"] = _export_json_bytes({
                    key: value for key, value in saved_forecast.items() if key != "forecast"
                })
            export_notes.append(
                "Les séries techniques contiennent les cours reçus et les indicateurs calculés. "
                "Le backtest historique utilise 10 points de base de frais aller-retour et 3 % de coût d'emprunt short annualisé ; "
                "ses p-values nominales ne sont pas corrigées pour les tests multiples et ne décrivent pas une probabilité future."
            )

        if "Quantitatif" in selected_export_categories:
            close_series = pd.to_numeric(data.get("close", pd.Series(dtype=float)), errors="coerce")
            daily_returns = close_series.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()
            returns_frame = daily_returns.rename("rendement_journalier").to_frame()
            returns_frame.index.name = "date"
            archive_files["quantitatif/rendements_journaliers.csv"] = _export_csv_bytes(returns_frame)
            archive_files["quantitatif/indicateurs_de_risque.json"] = _export_json_bytes(
                _quantitative_summary(daily_returns, annual_rf)
            )
            archive_files["quantitatif/resume_cours_et_indicateurs.json"] = _export_json_bytes(
                _stock_price_summary(data, currency, annual_rf)
            )

        quarterly_statements: dict[str, pd.DataFrame] = {}
        if "Fondamental" in selected_export_categories:
            if include_quarterly:
                try:
                    quarterly_statements = (
                        statements if selected_frequency == "quarterly"
                        else fetch_statements(symbol, "quarterly", keys)
                    )
                except Exception:
                    export_notes.append("Les états trimestriels n’ont pas pu être récupérés pendant la création de l’archive.")
            statement_factor = _json_number(statement_conversion_factor)
            statement_sources = {
                "compte_resultat": annual_statements.get("income", pd.DataFrame()),
                "bilan": annual_statements.get("balance", pd.DataFrame()),
                "flux_tresorerie": annual_statements.get("cashflow", pd.DataFrame()),
            }
            for name, frame in statement_sources.items():
                archive_files[f"fondamental/{name}_annuel_source.csv"] = _export_csv_bytes(frame)
                if statement_factor is not None:
                    archive_files[f"fondamental/{name}_annuel_devise_analyse.csv"] = _export_csv_bytes(
                        _convert_statement_for_export(frame, statement_factor)
                    )
            for name, frame in (
                ("compte_resultat", quarterly_statements.get("income", pd.DataFrame())),
                ("bilan", quarterly_statements.get("balance", pd.DataFrame())),
                ("flux_tresorerie", quarterly_statements.get("cashflow", pd.DataFrame())),
            ):
                archive_files[f"fondamental/{name}_trimestriel_source.csv"] = _export_csv_bytes(frame)
                if statement_factor is not None:
                    archive_files[f"fondamental/{name}_trimestriel_devise_analyse.csv"] = _export_csv_bytes(
                        _convert_statement_for_export(frame, statement_factor)
                    )

            dcf_snapshot = st.session_state.get("dcf_analysis_summary")
            if not isinstance(dcf_snapshot, dict) or dcf_snapshot.get("symbol") != symbol:
                dcf_snapshot = None
            dcf_scenarios = _dcf_scenario_payload(
                dcf_snapshot, market_price, 0.03, 0.01, 0.03, 0.01,
            )
            accounting_scores = _accounting_scores_summary(
                income, balance, source_data["close"], shares_outstanding,
                quote_conversion_factor, statement_conversion_factor or 1.0,
            )
            beneish_summary: dict[str, object] = {"statut": "Non calculé"}
            if st.session_state.get(f"beneish_confirmed_{symbol}"):
                beneish_values = {
                    name: _json_number(st.session_state.get(f"beneish_{symbol}_{name}"))
                    for name in ("dsri", "gmi", "aqi", "sgi", "depi", "sgai", "tata", "lvgi")
                }
                if all(value is not None for value in beneish_values.values()):
                    try:
                        beneish_summary = {
                            "score": _json_number(beneish_m_score(beneish_values)),
                            "ratios": beneish_values,
                            "source": "Ratios saisis et confirmés dans l’onglet fondamental",
                        }
                    except ValueError as exc:
                        beneish_summary = {"indisponible": str(exc)}
            fundamental_summary = {
                "identification": {
                    "ticker": symbol,
                    "entreprise": fundamentals.get("company", symbol),
                    "secteur": fundamentals.get("sector"),
                    "industrie": fundamentals.get("industry"),
                    "bourse": fundamentals.get("exchange"),
                    "date_export": as_of,
                },
                "profil_marche_fourni": {
                    name: fundamentals.get(name)
                    for name in (
                        "company", "sector", "industry", "exchange", "currency", "financial_currency",
                        "price", "market_cap", "shares", "beta", "trailing_pe", "forward_pe",
                        "price_to_book", "dividend_yield", "fifty_two_week_low", "fifty_two_week_high",
                    )
                },
                "hypotheses_financieres_calculees": financial_assumptions,
                "scores_comptables": {
                    "Piotroski": _piotroski_summary(income, balance, cashflow),
                    "Altman_et_DuPont": accounting_scores,
                    "Beneish": beneish_summary,
                },
                "diagnostic_classe_action": share_class_review,
                "valorisation_DCF_enregistree": dcf_snapshot,
                "scenarios_DCF_de_sensibilite": dcf_scenarios,
                "devises_et_conversions": {
                    "devise_cotation_recue": source_currency_raw or source_currency,
                    "devise_analyse": currency,
                    "devise_etats_recue": statement_currency_label,
                    "facteur_conversion_cours": quote_conversion_factor,
                    "facteur_conversion_etats": statement_conversion_factor,
                    "conversion_manuelle_cours": bool(manual_fx_applied),
                    "conversion_manuelle_etats": bool(manual_statement_fx_applied),
                    "taux_change_cours": fx_result,
                    "taux_change_etats": statement_fx_result,
                },
                "sources": {"cours": provider, "ajustement": adjustment_basis},
            }
            archive_files["fondamental/synthese_fondamentale.json"] = _export_json_bytes(fundamental_summary)
            archive_files["fondamental/etats_financiers_lus.txt"] = (
                "Les fichiers *_source.csv contiennent les montants tels que reçus. "
                "Les fichiers *_devise_analyse.csv appliquent le facteur de conversion indiqué dans synthese_fondamentale.json.\n"
            ).encode("utf-8")

        if "Portefeuille" in selected_export_categories:
            optimized = st.session_state.get("portfolio_engine_analysis")
            optimized_config = st.session_state.get("portfolio_engine_config", {})
            if isinstance(optimized, PortfolioAnalysis):
                weights = pd.Series(optimized.weights, dtype=float).rename("poids")
                weights.index.name = "ticker"
                archive_files["portefeuille/poids_optimises.csv"] = _export_csv_bytes(weights.to_frame())
                asset_returns = optimized.asset_returns.copy()
                asset_returns.index.name = "date"
                archive_files["portefeuille/rendements_actifs.csv"] = _export_csv_bytes(asset_returns)
                if not asset_returns.empty:
                    archive_files["portefeuille/correlations_actifs.csv"] = _export_csv_bytes(
                        asset_returns.corr(min_periods=3),
                    )
                for name, values in (
                    ("rendements_portefeuille_complets.csv", optimized.full_returns),
                    ("rendements_validation.csv", optimized.validation_returns),
                ):
                    if isinstance(values, pd.Series) and not values.empty:
                        frame = values.rename("rendement").to_frame()
                        frame.index.name = "date"
                        archive_files[f"portefeuille/{name}"] = _export_csv_bytes(frame)
                archive_files["portefeuille/resultats_optimisation.json"] = _export_json_bytes({
                    "moteur": optimized.engine,
                    "methode": optimized.method,
                    "mesure_de_risque": optimized.risk_measure,
                    "objectif": optimized.objective,
                    "debut_echantillon": optimized.fit_start,
                    "fin_echantillon": optimized.fit_end,
                    "debut_validation": optimized.validation_start,
                    "fin_validation": optimized.validation_end,
                    "mesures_echantillon_complet": optimized.full_metrics,
                    "mesures_validation": optimized.validation_metrics,
                    "configuration": optimized_config,
                })
            saved_portfolio = st.session_state.get("portfolio_analysis")
            if isinstance(saved_portfolio, dict) and saved_portfolio.get("weights"):
                manual_weights = pd.Series(saved_portfolio["weights"], dtype=float).rename("poids")
                manual_weights.index.name = "ticker"
                archive_files["portefeuille/poids_quantstats.csv"] = _export_csv_bytes(manual_weights.to_frame())
                portfolio_returns_series = saved_portfolio.get("returns")
                if isinstance(portfolio_returns_series, pd.Series) and not portfolio_returns_series.empty:
                    manual_returns = portfolio_returns_series.rename("rendement").to_frame()
                    manual_returns.index.name = "date"
                    archive_files["portefeuille/rendements_quantstats.csv"] = _export_csv_bytes(manual_returns)
                report_html = saved_portfolio.get("html")
                if isinstance(report_html, str) and report_html:
                    archive_files["portefeuille/rapport_quantstats.html"] = report_html.encode("utf-8")
                archive_files["portefeuille/configuration_quantstats.json"] = _export_json_bytes({
                    key: value for key, value in saved_portfolio.items() if key not in {"html", "returns"}
                })
            if not any(name.startswith("portefeuille/") for name in archive_files):
                archive_files["portefeuille/indisponible.txt"] = (
                    "Aucun résultat de portefeuille n’a encore été calculé dans cette session.\n"
                ).encode("utf-8")

        archive_files["LIRE_EN_PREMIER.txt"] = (
            f"Export de {symbol} · {as_of}\n"
            "Archive de données quantitatives, fondamentales, techniques et de portefeuille.\n"
            "Les CSV conservent les dates et les valeurs reçues. Les métadonnées précisent les devises et conversions disponibles.\n"
            "Les résultats historiques et scénarios sont descriptifs et ne constituent pas une prévision ni un conseil financier.\n"
            + ("\nNotes :\n- " + "\n- ".join(export_notes) if export_notes else "")
        ).encode("utf-8")

        archive_buffer = io.BytesIO()
        with zipfile.ZipFile(archive_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for filename, contents in archive_files.items():
                archive.writestr(filename, contents)
        st.download_button(
            "Télécharger l’archive des données (.zip)",
            data=archive_buffer.getvalue(),
            file_name=f"{symbol.lower()}_donnees_{as_of}.zip",
            mime="application/zip",
            type="primary",
            key="download_analysis_data_archive",
        )
        st.caption(f"L’archive contient {len(archive_files)} fichier(s) dans les catégories sélectionnées.")

