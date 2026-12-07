"""Valuation Case Studies for European Blue Chips.

Rigorous valuation cases with explicit forecasts vs realized outcomes,
mirroring Zen's standard of public accountability and evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class CaseStudy:
    id: str
    ticker: str
    name: str
    sector: str
    date_published: str
    target_date: str
    target_price: float
    fair_value_at_call: float
    market_price_at_call: float
    current_price: float
    currency: str
    thesis_summary: str
    outcome_summary: str
    forecast_eps: float
    realized_eps: float
    key_drivers: List[str]
    risks_identified: List[str]
    dcf_assumptions: Dict[str, Any]


CASE_STUDIES: Dict[str, CaseStudy] = {
    "asml": CaseStudy(
        id="asml",
        ticker="ASML.AS",
        name="ASML Holding N.V.",
        sector="Semiconductors / Technology",
        date_published="15 Oct 2024",
        target_date="Dec 2026",
        target_price=920.0,
        fair_value_at_call=885.0,
        market_price_at_call=645.0,
        current_price=672.0,
        currency="EUR",
        thesis_summary="Near-monopoly in Extreme Ultraviolet (EUV) and pioneering High-NA EUV systems required for sub-2nm nodes. Revenue growth propelled by AI accelerators, advanced packaging and multi-year backlog from TSMC, Samsung, and Intel.",
        outcome_summary="Short-term order intake volatility caused market overreaction in Q3 2024, creating an attractive risk/reward window. Gross margins remained resilient at 51.5% and 2025/2026 secular fab expansions remain intact.",
        forecast_eps=28.50,
        realized_eps=21.20,
        key_drivers=[
            "High-NA EUV tool shipments (EXE:5000/EXE:5200) commanding > €350m ASP per unit.",
            "Surge in AI-driven datacenter demand requiring leading-edge logic and High Bandwidth Memory (HBM).",
            "Installed Base Management recurring high-margin service revenue expanding >12% CAGR.",
        ],
        risks_identified=[
            "Geopolitical export curbs on advanced DUV systems to China.",
            "Capex delays from foundry customers digesting previous capacity additions.",
        ],
        dcf_assumptions={
            "wacc": "8.2%",
            "terminal_growth": "3.0%",
            "forecast_horizon": "5 Years",
            "terminal_value_share": "64.2%",
        },
    ),
    "lvmh": CaseStudy(
        id="lvmh",
        ticker="MC.PA",
        name="LVMH Moët Hennessy Louis Vuitton",
        sector="Luxury Goods / Consumer Discretionary",
        date_published="20 Jun 2024",
        target_date="Jun 2026",
        target_price=780.0,
        fair_value_at_call=740.0,
        market_price_at_call=610.0,
        current_price=612.0,
        currency="EUR",
        thesis_summary="Unrivaled luxury brand portfolio spanning Louis Vuitton, Dior, Tiffany, and Sephora. Enduring pricing power, vertical integration and aspirational brand equity buffering cyclical macroeconomic slowdowns.",
        outcome_summary="Normalization of post-COVID revenge spending and subdued consumer sentiment in mainland China dampened short-term organic fashion sales. Operating margins compressed modestly to 25.6% but free cash flow generation remained robust above €8.5bn.",
        forecast_eps=32.40,
        realized_eps=27.80,
        key_drivers=[
            "Unrivaled brand desirability allowing above-inflation retail price increases.",
            "Diversification across Fashion & Leather, Watches & Jewelry, Perfumes, and Selective Retailing.",
            "Generational wealth transfer and ultra-high-net-worth client expansion globally.",
        ],
        risks_identified=[
            "Chinese real estate and consumer spending headwinds reducing discretionary travel spend.",
            "Foreign exchange headwinds from a weakening US Dollar and Japanese Yen.",
        ],
        dcf_assumptions={
            "wacc": "7.8%",
            "terminal_growth": "2.5%",
            "forecast_horizon": "5 Years",
            "terminal_value_share": "58.1%",
        },
    ),
    "sap": CaseStudy(
        id="sap",
        ticker="SAP.DE",
        name="SAP SE",
        sector="Enterprise Software / Cloud",
        date_published="12 Jan 2024",
        target_date="Dec 2025",
        target_price=230.0,
        fair_value_at_call=210.0,
        market_price_at_call=142.0,
        current_price=218.0,
        currency="EUR",
        thesis_summary="Aggressive migration of mission-critical on-premise ERP customers to S/4HANA Cloud (RISE with SAP). High switching costs, expanding Annual Recurring Revenue (ARR), and restructuring to integrate Business AI.",
        outcome_summary="Exceptional execution: Cloud backlog accelerated >27% YoY, non-IFRS operating profit expanded >25%, driving a multiple re-rating and meeting our €210 fair value target 14 months ahead of schedule.",
        forecast_eps=5.80,
        realized_eps=6.15,
        key_drivers=[
            "S/4HANA Cloud ARR expansion with net revenue retention above 110%.",
            "Margin expansion from legacy maintenance runoff and automated cloud operations.",
            "Embedded generative AI agents monetized through premium cloud subscriptions.",
        ],
        risks_identified=[
            "Cloud migration complexity for large multinational bespoke installations.",
            "Competition from pure-play SaaS platforms in edge enterprise workflows.",
        ],
        dcf_assumptions={
            "wacc": "8.0%",
            "terminal_growth": "2.8%",
            "forecast_horizon": "5 Years",
            "terminal_value_share": "61.5%",
        },
    ),
}


def get_case_study(case_id: str) -> Optional[CaseStudy]:
    return CASE_STUDIES.get(case_id.lower())


def list_case_studies() -> List[CaseStudy]:
    return list(CASE_STUDIES.values())
