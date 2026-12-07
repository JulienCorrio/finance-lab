"""Equity valuation and accounting quality models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class DCFResult:
    method: str
    enterprise_value: float | None
    equity_value: float
    fair_value_per_share: float
    projected_cash_flows: tuple[float, ...]
    terminal_value: float
    present_value_explicit: float
    present_value_terminal: float
    terminal_value_share: float


def cost_of_equity(risk_free: float, beta: float, market_premium: float) -> float:
    return risk_free + beta * market_premium


def wacc(cost_equity: float, cost_debt: float, debt: float, equity: float, tax_rate: float) -> float:
    total = debt + equity
    if total <= 0 or min(debt, equity) < 0:
        raise ValueError("Les montants de dette et de capitaux propres doivent être positifs.")
    return equity / total * cost_equity + debt / total * cost_debt * (1 - tax_rate)


def dcf_valuation(base_cash_flow: float, growth_rates: list[float], discount_rate: float,
                  terminal_growth: float, shares: float, cash: float | None = None,
                  debt: float | None = None, method: str = "FCFF",
                  base_age_years: float = 0.0) -> DCFResult:
    method_code = method.upper()
    if method_code not in {"FCFF", "FCFE"}:
        raise ValueError("La méthode doit être FCFF ou FCFE.")
    if not growth_rates or not np.isfinite(shares) or shares <= 0:
        raise ValueError("Il faut des années de projection et un nombre d'actions positif.")
    if not np.isfinite(base_cash_flow) or base_cash_flow <= 0:
        raise ValueError("Le flux de base doit être positif et vérifié pour un DCF Gordon standard.")
    if not np.isfinite(base_age_years) or not 0 <= base_age_years <= 5:
        raise ValueError("L'âge du flux de base doit être compris entre 0 et 5 ans.")
    if not np.isfinite(discount_rate) or not np.isfinite(terminal_growth) or discount_rate <= terminal_growth:
        raise ValueError("Le taux d'actualisation doit être supérieur à la croissance terminale.")
    if discount_rate <= -1 or terminal_growth <= -1 or any(
        not np.isfinite(growth) or growth <= -1 for growth in growth_rates
    ):
        raise ValueError("Les taux de croissance et d'actualisation doivent être finis et supérieurs à -100 %.")
    if method_code == "FCFF":
        if cash is None or debt is None or not np.isfinite(cash) or not np.isfinite(debt):
            raise ValueError("Le FCFF exige des valeurs confirmées de trésorerie et de dette.")
        if cash < 0 or debt < 0:
            raise ValueError("La trésorerie et la dette doivent être positives ou nulles.")

    flows: list[float] = []
    # Bring an older reported cash-flow baseline forward to the valuation date
    # using the first explicit forecast growth rate, then start annual forecasts
    # from that date. The annual discount timeline is therefore anchored today.
    current = base_cash_flow * (1 + growth_rates[0]) ** base_age_years
    for growth in growth_rates:
        current *= 1 + growth; flows.append(current)
    # Mid-year convention: annual operating cash flows are received evenly
    # through each year, so the first forecast is discounted at t=0.5.
    discounted = sum(cf / (1 + discount_rate) ** (i + 0.5) for i, cf in enumerate(flows))
    terminal = flows[-1] * (1 + terminal_growth) / (discount_rate - terminal_growth)
    pv_terminal = terminal / (1 + discount_rate) ** (len(flows) - 0.5)
    present_value = discounted + pv_terminal
    if method_code == "FCFF":
        ev: float | None = present_value
        equity_value = present_value + float(cash) - float(debt)
    else:
        ev = None
        equity_value = present_value
    return DCFResult(
        method_code,
        ev,
        equity_value,
        equity_value / shares,
        tuple(flows),
        terminal,
        discounted,
        pv_terminal,
        pv_terminal / present_value if present_value else 0.0,
    )


def reverse_dcf_growth(price: float, base_cash_flow: float, discount_rate: float,
                       terminal_growth: float, years: int, shares: float,
                       cash: float | None = None, debt: float | None = None,
                       method: str = "FCFF", base_age_years: float = 0.0) -> float:
    """Solve for a constant annual FCF growth rate consistent with market price."""
    method_code = method.upper()
    if method_code not in {"FCFF", "FCFE"}:
        raise ValueError("La méthode doit être FCFF ou FCFE.")
    if (
        not np.isfinite(price) or not np.isfinite(base_cash_flow) or base_cash_flow <= 0
        or not np.isfinite(discount_rate) or not np.isfinite(terminal_growth)
        or price <= 0 or years < 1 or not np.isfinite(shares) or shares <= 0
        or discount_rate <= terminal_growth or discount_rate <= -1 or terminal_growth <= -1
        or not np.isfinite(base_age_years) or not 0 <= base_age_years <= 5
    ):
        raise ValueError("Paramètres Reverse DCF invalides.")
    if method_code == "FCFF":
        if cash is None or debt is None or not np.isfinite(cash) or not np.isfinite(debt):
            raise ValueError("Le Reverse DCF FCFF exige des valeurs confirmées de trésorerie et de dette.")
        if cash < 0 or debt < 0:
            raise ValueError("La trésorerie et la dette doivent être positives ou nulles.")
    target = price * shares
    def gap(growth: float) -> float:
        current_base = base_cash_flow * (1 + growth) ** base_age_years
        flows = [current_base * (1 + growth) ** i for i in range(1, years + 1)]
        tv = flows[-1] * (1 + terminal_growth) / (discount_rate - terminal_growth)
        equity_adjustment = float(cash) - float(debt) if method_code == "FCFF" else 0.0
        pv_flows = sum(cf / (1 + discount_rate) ** (i + 0.5) for i, cf in enumerate(flows))
        pv_terminal = tv / (1 + discount_rate) ** (years - 0.5)
        return pv_flows + pv_terminal + equity_adjustment - target
    low, high = -0.95, 2.0
    if gap(low) * gap(high) > 0:
        raise ValueError("Aucune croissance implicite trouvée dans l'intervalle -95 % à 200 %.")
    return float(brentq(gap, low, high))


def dupont_five_factor(net_income: float, pretax_income: float, ebit: float,
                       revenue: float, average_assets: float, average_equity: float) -> dict[str, float]:
    values = (net_income, pretax_income, ebit, revenue, average_assets, average_equity)
    if any(not np.isfinite(value) for value in values):
        raise ValueError("Les valeurs de DuPont doivent être finies.")
    if revenue <= 0 or average_assets <= 0 or average_equity <= 0:
        raise ValueError("Le chiffre d'affaires, les actifs moyens et les capitaux propres moyens doivent être positifs.")
    denominator_floor = max(abs(revenue), 1.0) * 1e-8
    if ebit <= denominator_floor:
        raise ValueError("L'EBIT doit être nettement positif pour interpréter la décomposition DuPont.")
    if abs(pretax_income) <= max(abs(ebit), 1.0) * 1e-8:
        raise ValueError("Le résultat avant impôt est trop proche de zéro pour une décomposition DuPont stable.")
    parts = {"charge_fiscale":net_income/pretax_income, "charge_interets":pretax_income/ebit,
             "marge_operationnelle":ebit/revenue, "rotation_actifs":revenue/average_assets,
             "levier_financier":average_assets/average_equity}
    parts["roe"] = float(np.prod(list(parts.values())))
    return parts


def altman_z_score(working_capital: float, retained_earnings: float, ebit: float,
                   market_equity: float, total_liabilities: float, revenue: float,
                   total_assets: float) -> float:
    if total_assets <= 0 or total_liabilities <= 0:
        raise ValueError("Actifs et passifs totaux doivent être positifs.")
    return (1.2*working_capital/total_assets + 1.4*retained_earnings/total_assets +
            3.3*ebit/total_assets + 0.6*market_equity/total_liabilities + 1.0*revenue/total_assets)


def piotroski_f_score(current: Mapping[str, float], prior: Mapping[str, float]) -> dict[str, int | float]:
    required_current = {
        "roa", "operating_cash_flow", "net_income", "leverage", "current_ratio",
        "shares", "gross_margin", "asset_turnover",
    }
    required_prior = required_current - {"net_income", "operating_cash_flow"}
    missing_current = sorted(required_current - set(current))
    missing_prior = sorted(required_prior - set(prior))
    if missing_current or missing_prior:
        missing = []
        if missing_current:
            missing.append("courant: " + ", ".join(missing_current))
        if missing_prior:
            missing.append("précédent: " + ", ".join(missing_prior))
        raise ValueError("Entrées Piotroski manquantes (" + "; ".join(missing) + ").")
    values = [float(current[name]) for name in required_current] + [float(prior[name]) for name in required_prior]
    if not np.isfinite(values).all():
        raise ValueError("Toutes les entrées Piotroski doivent être des valeurs finies.")
    checks = {
        "profitabilite_nette": current["roa"] > 0,
        "flux_operationnel": current["operating_cash_flow"] > 0,
        "amelioration_roa": current["roa"] > prior["roa"],
        "qualite_flux": current["operating_cash_flow"] > current["net_income"],
        "baisse_levier": current["leverage"] < prior["leverage"],
        "amelioration_liquidite": current["current_ratio"] > prior["current_ratio"],
        "absence_dilution": current["shares"] <= prior["shares"],
        "amelioration_marge": current["gross_margin"] > prior["gross_margin"],
        "amelioration_rotation": current["asset_turnover"] > prior["asset_turnover"],
    }
    return {**{k:int(v) for k,v in checks.items()}, "score":sum(checks.values())}


def beneish_m_score(variables: Mapping[str, float]) -> float:
    """Compute Beneish M score from the eight published ratios; lower than -1.78 is typical screening cutoff."""
    names = ("dsri","gmi","aqi","sgi","depi","sgai","tata","lvgi")
    missing = [name for name in names if name not in variables]
    if missing: raise ValueError("Ratios Beneish manquants : " + ", ".join(missing))
    v = variables
    if any(not np.isfinite(float(v[name])) for name in names):
        raise ValueError("Toutes les entrées Beneish doivent être des valeurs finies.")
    return float(-4.84 + .920*v["dsri"] + .528*v["gmi"] + .404*v["aqi"] + .892*v["sgi"] + .115*v["depi"] - .172*v["sgai"] + 4.679*v["tata"] - .327*v["lvgi"])
