"""Serve research, advanced analysis and simulations from one local server."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT / "apps" / "finance1"
SIMULATIONS = ROOT / "apps" / "finance2"


def create_app() -> FastAPI:
    for location in (RESEARCH, SIMULATIONS):
        if str(location) not in sys.path:
            sys.path.insert(0, str(location))

    from asset_search import search_assets
    from backend import analytics as simulation_analytics
    from backend.server import app as simulation_app
    from quant_risk_engine import QUANTSTATS_PLOT_LOCK
    from zen_europe.server import app as research_app

    def simulation_search(query: str) -> list[dict[str, str]]:
        return [
            {"symbol": asset.symbol, "name": asset.name, "exchange": asset.exchange, "type": "Cotation"}
            for asset in search_assets(query).matches
        ]

    simulation_app.state.search_assets = simulation_search
    simulation_analytics.REPORT_PLOT_LOCK = QUANTSTATS_PLOT_LOCK
    os.environ["FINANCE1_PORTAL_URL"] = "/"
    os.environ["FINANCE1_ADVANCED_URL"] = "/analyse/"
    dashboard = st.App(RESEARCH / "app.py")
    app = FastAPI(title="Finance Lab", lifespan=dashboard.lifespan(), docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    app.mount("/workspace-assets", StaticFiles(directory=ROOT / "workspace_assets"), name="workspace-assets")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(ROOT / "workspace_assets" / "index.html")

    @app.get("/advanced", include_in_schema=False)
    def advanced(request: Request):
        suffix = f"?{request.url.query}" if request.url.query else ""
        return RedirectResponse(f"/analyse/{suffix}")

    @app.get("/api/workspace/health")
    def health():
        return {"status": "ok"}

    app.mount("/analyse", dashboard)
    app.mount("/simulations", simulation_app)
    app.mount("/", research_app)
    return app
