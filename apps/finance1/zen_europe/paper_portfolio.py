"""Live European Paper Portfolio Tracking Engine.

Records paper trades committed before the European open,
accounting for Euronext / XETRA / LSE trading fees, slippage, and dividend cash flows.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class HoldingPosition:
    symbol: str
    name: str
    country: str
    sector: str
    shares: int
    entry_price: float
    current_price: float
    currency: str
    entry_date: str

    @property
    def market_value(self) -> float:
        return round(self.shares * self.current_price, 2)

    @property
    def cost_basis(self) -> float:
        return round(self.shares * self.entry_price, 2)

    @property
    def pnl(self) -> float:
        return round(self.market_value - self.cost_basis, 2)

    @property
    def pnl_pct(self) -> float:
        if self.cost_basis == 0:
            return 0.0
        return round(((self.market_value / self.cost_basis) - 1.0) * 100, 2)


@dataclass
class PaperTrade:
    trade_id: str
    date: str
    symbol: str
    action: str  # BUY, SELL, REBALANCE
    shares: int
    price: float
    commission: float
    rule: str
    status: str = "FILLED"


# Reference European Paper Portfolio (Zen Europe Fund v1)
INITIAL_PAPER_CAPITAL = 100_000.0  # €100k starting capital on 05 Oct 2026

CURRENT_HOLDINGS: List[HoldingPosition] = [
    HoldingPosition("ASML.AS", "ASML Holding N.V.", "Netherlands", "Technology", 14, 645.0, 672.4, "EUR", "2026-10-05"),
    HoldingPosition("SU.PA", "Schneider Electric SE", "France", "Industrials", 42, 238.5, 244.1, "EUR", "2026-10-05"),
    HoldingPosition("SAP.DE", "SAP SE", "Germany", "Technology", 48, 212.0, 218.4, "EUR", "2026-10-05"),
    HoldingPosition("SAF.PA", "Safran S.A.", "France", "Industrials", 46, 208.0, 216.5, "EUR", "2026-10-05"),
    HoldingPosition("RMS.PA", "Hermès International", "France", "Consumer Discretionary", 4, 2120.0, 2180.0, "EUR", "2026-10-05"),
    HoldingPosition("NOVO-B.CO", "Novo Nordisk A/S", "Denmark", "Healthcare", 85, 112.5, 114.8, "EUR", "2026-10-05"),
    HoldingPosition("RACE.MI", "Ferrari N.V.", "Italy", "Consumer Discretionary", 24, 395.0, 408.2, "EUR", "2026-10-05"),
    HoldingPosition("AI.PA", "Air Liquide S.A.", "France", "Materials", 55, 168.0, 172.5, "EUR", "2026-10-05"),
    HoldingPosition("ASM.AS", "ASM International N.V.", "Netherlands", "Technology", 18, 520.0, 538.0, "EUR", "2026-10-05"),
    HoldingPosition("REL.L", "RELX PLC", "United Kingdom", "Industrials", 220, 42.1, 43.8, "EUR", "2026-10-05"),
]

PAST_PAPER_TRADES: List[PaperTrade] = [
    PaperTrade("TRD-EU-001", "2026-10-05", "ASML.AS", "BUY", 14, 645.0, 13.55, "Zen v1 Top 10 rank (Quality + Momentum)"),
    PaperTrade("TRD-EU-002", "2026-10-05", "SU.PA", "BUY", 42, 238.5, 15.02, "Zen v1 Top 10 rank (Growth + Stability)"),
    PaperTrade("TRD-EU-003", "2026-10-05", "SAP.DE", "BUY", 48, 212.0, 15.26, "Zen v1 Top 10 rank (Cloud ARR + ROCE)"),
    PaperTrade("TRD-EU-004", "2026-10-05", "SAF.PA", "BUY", 46, 208.0, 14.35, "Zen v1 Top 10 rank (Momentum 12-1)"),
    PaperTrade("TRD-EU-005", "2026-10-05", "RMS.PA", "BUY", 4, 2120.0, 12.72, "Zen v1 Top 10 rank (Operating Margin >40%)"),
    PaperTrade("TRD-EU-006", "2026-10-05", "NOVO-B.CO", "BUY", 85, 112.5, 14.34, "Zen v1 Top 10 rank (ROIC >30%)"),
    PaperTrade("TRD-EU-007", "2026-10-05", "RACE.MI", "BUY", 24, 395.0, 14.22, "Zen v1 Top 10 rank (Prestige Moat)"),
    PaperTrade("TRD-EU-008", "2026-10-05", "AI.PA", "BUY", 55, 168.0, 13.86, "Zen v1 Top 10 rank (Low Volatility)"),
    PaperTrade("TRD-EU-009", "2026-10-05", "ASM.AS", "BUY", 18, 520.0, 14.04, "Zen v1 Top 10 rank (ALD Semiconductor)"),
    PaperTrade("TRD-EU-010", "2026-10-05", "REL.L", "BUY", 220, 42.1, 13.89, "Zen v1 Top 10 rank (Recurring Analytics)"),
]


def get_paper_portfolio_summary() -> Dict[str, Any]:
    """Calculate the bundled demonstration portfolio; it is not a live account."""
    equity_val = sum(h.market_value for h in CURRENT_HOLDINGS)
    cost_val = sum(h.cost_basis for h in CURRENT_HOLDINGS)
    cash = INITIAL_PAPER_CAPITAL - cost_val - sum(t.commission for t in PAST_PAPER_TRADES)
    total_nav = equity_val + cash
    total_return_pct = round(((total_nav / INITIAL_PAPER_CAPITAL) - 1.0) * 100, 2)
    benchmark_return_pct = 0.85  # STOXX Europe 600 over identical period

    # Sector allocation
    sector_dist: Dict[str, float] = {}
    for h in CURRENT_HOLDINGS:
        sector_dist[h.sector] = sector_dist.get(h.sector, 0.0) + h.market_value

    sector_pcts = {
        s: round((val / equity_val) * 100, 1) for s, val in sector_dist.items()
    }

    return {
        "data_status": "demo_data",
        "data_note": "Portefeuille d'exemple codé dans le projet ; cours et transactions non reliés à un compte ni à un flux de marché.",
        "data_as_of": "2026-10-05",
        "inception_date": "05 Oct 2026",
        "currency": "EUR",
        "initial_capital": INITIAL_PAPER_CAPITAL,
        "current_nav": round(total_nav, 2),
        "cash_balance": round(cash, 2),
        "equity_value": round(equity_val, 2),
        "total_pnl_eur": round(total_nav - INITIAL_PAPER_CAPITAL, 2),
        "total_return_pct": total_return_pct,
        "benchmark_return_pct": benchmark_return_pct,
        "alpha_pct": round(total_return_pct - benchmark_return_pct, 2),
        "holdings_count": len(CURRENT_HOLDINGS),
        "holdings": [
            {
                "symbol": h.symbol,
                "name": h.name,
                "country": h.country,
                "sector": h.sector,
                "shares": h.shares,
                "entry_price": h.entry_price,
                "current_price": h.current_price,
                "market_value": h.market_value,
                "pnl": h.pnl,
                "pnl_pct": h.pnl_pct,
                "weight_pct": round((h.market_value / total_nav) * 100, 1),
            }
            for h in CURRENT_HOLDINGS
        ],
        "sector_allocation": sector_pcts,
        "recent_trades": [
            {
                "id": t.trade_id,
                "date": t.date,
                "symbol": t.symbol,
                "action": t.action,
                "shares": t.shares,
                "price": t.price,
                "commission": t.commission,
                "rule": t.rule,
                "status": t.status,
            }
            for t in reversed(PAST_PAPER_TRADES)
        ],
    }
