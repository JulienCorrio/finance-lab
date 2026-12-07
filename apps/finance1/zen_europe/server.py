"""FastAPI Web Server for Zen European Equities & Quant Lab.

Serves the Zen Europe portal and connects the Finance 1 quantitative models.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
import pandas as pd
import numpy as np

# Ensure root directory is accessible
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from asset_search import MAX_ASSET_QUERY, is_market_symbol, search_assets
from portfolio_optimization import (
    PortfolioOptimizationError,
    RISKFOLIO_HIERARCHICAL_MODELS,
    RISKFOLIO_METHODS,
    RISKFOLIO_METHODS_WITH_RISK_MEASURE,
    SKFOLIO_METHODS,
    SKFOLIO_METHODS_WITH_RISK_MEASURE,
)
from zen_europe.universe import (
    EUROPEAN_CORE_UNIVERSE,
    find_stock_info,
    get_european_universe,
    resolve_european_ticker,
)
from zen_europe.brief import generate_morning_brief
from zen_europe.paper_portfolio import get_paper_portfolio_summary
from zen_europe.backtest import (
    get_european_v1_backtest_results,
    get_factor_attribution_details,
    get_monte_carlo_luck_test,
    run_custom_backtest,
)
from zen_europe.case_studies import list_case_studies, get_case_study
from zen_europe.database import get_archive_stats, get_point_in_time_prices
from zen_europe.quant_bridge import run_stock_valuation, run_technical_analysis, generate_quantstats_summary
from github_integrations import (
    check_wealthfolio_service,
    get_integration_status,
    run_finrl_portfolio_research,
    run_finance_toolkit_monte_carlo,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Zen Europe · Investment Research Infrastructure",
    description="European equity research, point-in-time backtesting, morning briefs and quant lab.",
    version="1.0.0",
)

_kronos_install_lock = Lock()
_kronos_install_process: subprocess.Popen | None = None

# Mount static files
app.mount("/css", StaticFiles(directory=STATIC_DIR / "css"), name="css")
app.mount("/js", StaticFiles(directory=STATIC_DIR / "js"), name="js")


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon():
    return Response(status_code=204)


# Page Routes
@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/index.html")
def serve_index_html():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/advanced", include_in_schema=False)
def advanced_analysis(request: Request):
    destination = os.getenv("FINANCE1_ADVANCED_URL", "http://127.0.0.1:8501")
    ticker = request.query_params.get("ticker", "").strip()
    if ticker:
        destination += "?" + urlencode({"ticker": ticker})
    return RedirectResponse(destination)

@app.get("/overview.html")
def serve_overview():
    return FileResponse(STATIC_DIR / "overview.html")

@app.get("/backtest-v1.html")
def serve_backtest():
    return FileResponse(STATIC_DIR / "backtest-v1.html")

@app.get("/research.html")
def serve_research():
    return FileResponse(STATIC_DIR / "research.html")

@app.get("/brief.html")
def serve_brief():
    return FileResponse(STATIC_DIR / "brief.html")

@app.get("/monitor.html")
def serve_monitor():
    return FileResponse(STATIC_DIR / "monitor.html")

@app.get("/cases.html")
def serve_cases():
    return FileResponse(STATIC_DIR / "cases.html")

@app.get("/case-asml.html")
def serve_case_asml():
    return FileResponse(STATIC_DIR / "case-asml.html")

@app.get("/case-lvmh.html")
def serve_case_lvmh():
    return FileResponse(STATIC_DIR / "case-lvmh.html")

@app.get("/case-sap.html")
def serve_case_sap():
    return FileResponse(STATIC_DIR / "case-sap.html")

@app.get("/methodology.html")
def serve_methodology():
    return FileResponse(STATIC_DIR / "methodology.html")

@app.get("/activity.html")
def serve_activity():
    return FileResponse(STATIC_DIR / "activity.html")

@app.get("/factsheet.html")
def serve_factsheet():
    return FileResponse(STATIC_DIR / "factsheet.html")

@app.get("/quant-lab.html")
def serve_quant_lab():
    return FileResponse(STATIC_DIR / "quant-lab.html")

@app.get("/integrations.html")
def serve_integrations():
    return FileResponse(STATIC_DIR / "integrations.html")


# REST API Endpoints
@app.get("/api/market/brief")
def api_market_brief():
    """Return latest European pre-market brief."""
    return generate_morning_brief()


@app.get("/api/market/monitor")
def api_market_monitor(
    symbols: str = Query(
        default="ASML.AS,SAP.DE,SU.PA,SAF.PA,MC.PA,RMS.PA,NOVO-B.CO,AI.PA,TTE.PA,RACE.MI"
    ),
):
    """Return the most recent available daily closes, without presenting demo data as quotes."""
    requested = list(dict.fromkeys(
        resolve_european_ticker(item.strip()) for item in symbols.split(",") if item.strip()
    ))
    if not requested or len(requested) > 20:
        raise HTTPException(status_code=422, detail="Entrez entre 1 et 20 tickers séparés par des virgules.")

    try:
        prices = fetch_cleaned_prices(requested, period="5d")
    except Exception as exc:
        raise HTTPException(status_code=503, detail="La source de cours est indisponible.") from exc

    data_status = prices.attrs.get("data_status", "unknown")
    data_source = prices.attrs.get("data_source", "Source non confirmée")
    observed = data_status == "observed_market_data"
    rows = []
    for symbol in requested:
        info = find_stock_info(symbol)
        row = {
            "symbol": symbol,
            "name": info.name if info else symbol,
            "currency": info.currency if info else None,
            "price": None,
            "change_pct": None,
            "as_of": None,
            "data_status": data_status,
        }
        if observed and symbol in prices.columns:
            series = pd.to_numeric(prices[symbol], errors="coerce").dropna()
            if not series.empty:
                row["price"] = round(float(series.iloc[-1]), 4)
                row["as_of"] = pd.Timestamp(series.index[-1]).isoformat()
                if len(series) > 1 and float(series.iloc[-2]) != 0:
                    row["change_pct"] = round(
                        (float(series.iloc[-1]) / float(series.iloc[-2]) - 1) * 100, 2
                    )
        rows.append(row)

    return {
        "data_status": data_status,
        "data_source": data_source,
        "as_of": max((row["as_of"] for row in rows if row["as_of"]), default=None),
        "rows": rows,
        "note": (
            "Derniers cours de clôture reçus de Yahoo Finance ; cotations susceptibles d’être différées."
            if observed else
            "Aucune cotation réelle n’a été reçue. Les valeurs synthétiques de secours sont masquées."
        ),
    }


@app.get("/api/portfolio/summary")
def api_portfolio_summary():
    """Return live paper portfolio status, holdings and trades."""
    return get_paper_portfolio_summary()


@app.get("/api/backtest/run")
def api_backtest_run():
    """Return Zen v1 European walk-forward backtest results."""
    return get_european_v1_backtest_results()


@app.get("/api/backtest/factors")
def api_backtest_factors():
    """Return Carhart 4-factor and Quality attribution."""
    return get_factor_attribution_details()


@app.get("/api/backtest/luck-test")
def api_luck_test():
    """Return Monte Carlo 500-portfolio luck test distribution."""
    return get_monte_carlo_luck_test()


@app.get("/api/screener")
def api_screener():
    """Return the European universe with the latest observed daily close when available."""
    stocks = get_european_universe()
    symbols = [stock.symbol for stock in stocks]
    prices = fetch_cleaned_prices(symbols, period="5d")
    data_status = prices.attrs.get("data_status", "unknown")
    data_source = prices.attrs.get("data_source", "Source non confirmée")
    observed = data_status == "observed_market_data"
    results = []
    for stk in stocks:
        price = None
        change_pct = None
        if observed and stk.symbol in prices.columns:
            series = pd.to_numeric(prices[stk.symbol], errors="coerce").dropna()
            if not series.empty:
                price = round(float(series.iloc[-1]), 4)
                if len(series) > 1 and float(series.iloc[-2]) != 0:
                    change_pct = round((float(series.iloc[-1]) / float(series.iloc[-2]) - 1) * 100, 2)
        results.append({
            "symbol": stk.symbol,
            "name": stk.name,
            "country": stk.country,
            "sector": stk.sector,
            "currency": stk.currency,
            "price": price,
            "change_pct": change_pct,
            "data_status": data_status,
            "data_source": data_source,
        })
    return results


@app.get("/api/stocks/search")
def api_stock_search(q: str = Query(min_length=1, max_length=MAX_ASSET_QUERY)):
    return search_assets(q)


@app.get("/api/stock/{ticker:path}")
def api_stock_detail(ticker: str, exact: bool = False):
    """Retrieve full company profile, multiples, and price history."""
    resolved = ticker.strip().upper() if exact else resolve_european_ticker(ticker)
    if not is_market_symbol(resolved):
        raise HTTPException(status_code=422, detail="Symbole invalide. Recherchez le nom ou le code ISIN de la société.")
    info = next((stock for stock in EUROPEAN_CORE_UNIVERSE if stock.symbol == resolved), None)
    
    # Defaults if ticker not pre-indexed
    name = info.name if info else resolved
    exchange = info.exchange if info else ""
    country = info.country if info else ""
    sector = info.sector if info else ""
    isin = info.isin if info else ""

    prices = fetch_cleaned_prices([resolved], period="6mo", exact_symbols=True)
    series = pd.to_numeric(prices.get(resolved, pd.Series(dtype=float)), errors="coerce").dropna()
    observed = prices.attrs.get("data_status") == "observed_market_data" and not series.empty
    currency = info.currency if info else ""
    if observed:
        price = round(float(series.iloc[-1]), 4)
        change_pct = round((float(series.iloc[-1]) / float(series.iloc[-2]) - 1) * 100, 2) if len(series) > 1 and float(series.iloc[-2]) else None
        price_history = {
            "dates": [pd.Timestamp(value).strftime("%Y-%m-%d") for value in series.index],
            "prices": [round(float(value), 4) for value in series.values],
        }
        data_note = (
            f"Cours de clôture historiques fournis par {prices.attrs.get('data_source', 'la source de marché')}. "
            "Les ratios financiers ne sont pas vérifiés et restent indisponibles dans cette fiche."
        )
    else:
        price = None
        change_pct = None
        price_history = {"dates": [], "prices": []}
        data_note = "Aucune cotation réelle n’a été reçue. Les prix de secours synthétiques sont masqués ; les ratios financiers ne sont pas vérifiés."

    return {
        "symbol": resolved,
        "data_status": "observed_market_data" if observed else prices.attrs.get("data_status", "unknown"),
        "data_source": prices.attrs.get("data_source", "Source non confirmée"),
        "data_note": data_note,
        "name": name,
        "exchange": exchange,
        "country": country,
        "sector": sector,
        "isin": isin,
        "currency": currency,
        "has_dcf_preset": resolved in EUROPEAN_STOCK_FUNDAMENTALS,
        "price": price,
        "change_pct": change_pct,
        "pe": None,
        "ev_ebitda": None,
        "operating_margin": None,
        "roce": None,
        "debt_equity": None,
        "price_history": price_history,
    }


from pydantic import BaseModel, Field
from fastapi.responses import HTMLResponse, StreamingResponse
from zen_europe.quant_bridge import (
    run_stock_valuation,
    run_technical_analysis,
    generate_quantstats_summary,
    optimize_portfolio_bridge,
    optimization_risk_options,
    generate_full_quantstats_report,
    fetch_cleaned_prices,
    run_kronos_forecast_bridge,
    create_full_export_zip,
    SOVEREIGN_BENCHMARKS,
    EUROPEAN_STOCK_FUNDAMENTALS,
)


class CustomBacktestRequest(BaseModel):
    start_year: int = 2019
    optimization_profile: str = "max_sharpe"
    reinvest_dividends: bool = True
    survivorship_mode: str = "survivorship_free"
    monte_carlo_sims: int = 500
    transaction_cost_bps: float = 25.0


class DCFValuationRequest(BaseModel):
    ticker: str = "ASML.AS"
    exact: bool = False
    fcf_million: Optional[float] = None
    growth_rate: Optional[float] = None
    terminal_growth: Optional[float] = None
    sovereign_ref: Optional[str] = None
    custom_rf_rate: Optional[float] = None
    beta: Optional[float] = None
    shares_million: Optional[float] = None
    cash_million: Optional[float] = None
    debt_million: Optional[float] = None
    forecast_years: int = 5


class PortfolioOptimizeRequest(BaseModel):
    tickers: List[str] = ["ASML.AS", "MC.PA", "SAP.DE", "SU.PA", "SAF.PA"]
    engine: str = "skfolio"
    method: str = "MeanRisk"
    objective: str = "Maximiser le ratio rendement/risque"
    risk_measure: str | None = None
    hierarchy_model: str = "HRP"
    max_asset_weight: float = 0.50


class QuantStatsRequest(BaseModel):
    symbol: str = "ASML.AS"
    exact: bool = False
    benchmark: str = "^STOXX"
    period: str = "2y"


class KronosRequest(BaseModel):
    symbol: str = "ASML.AS"
    exact: bool = False
    horizon: int = Field(default=60, ge=1, le=120)
    context_length: int = Field(default=400, ge=120, le=2048)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    sample_count: int = Field(default=20, ge=1, le=100)


class FinanceMonteCarloRequest(BaseModel):
    symbol: str = "ASML.AS"
    exact: bool = False
    period: str = "2y"
    years: int = 1
    paths: int = 1000
    seed: int = 42


class FinRLResearchRequest(BaseModel):
    symbols: List[str] = ["ASML.AS", "SAP.DE", "SU.PA"]
    period: str = "5y"
    timesteps: int = 2000
    transaction_cost_bps: float = 10.0
    seed: int = 42


@app.get("/api/integrations/status")
def api_integrations_status():
    """Report source and runtime readiness for the three user-selected GitHub projects."""
    return get_integration_status()


@app.get("/api/integrations/wealthfolio")
def api_wealthfolio_status(base_url: str = "http://127.0.0.1:8088"):
    """Check the local Wealthfolio health endpoint without reading portfolio data."""
    try:
        return check_wealthfolio_service(base_url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/integrations/finance/monte-carlo")
def api_finance_toolkit_monte_carlo(req: FinanceMonteCarloRequest):
    """Run the Finance Toolkit GBM simulator over the selected asset's price history."""
    if req.years < 1 or req.years > 5:
        raise HTTPException(status_code=422, detail="L'horizon doit être compris entre 1 et 5 ans.")
    if req.paths < 100 or req.paths > 5000:
        raise HTTPException(status_code=422, detail="Le nombre de trajectoires doit être compris entre 100 et 5 000.")
    if req.period not in {"1y", "2y", "5y", "10y", "max"}:
        raise HTTPException(status_code=422, detail="Période non prise en charge.")
    try:
        symbol = req.symbol.strip().upper() if req.exact else resolve_european_ticker(req.symbol)
        prices = fetch_cleaned_prices([symbol], period=req.period, exact_symbols=True)
        series = pd.to_numeric(prices.iloc[:, 0], errors="coerce").dropna()
        return run_finance_toolkit_monte_carlo(
            symbol,
            series,
            years=req.years,
            paths=req.paths,
            seed=req.seed,
            period=req.period,
            data_status=prices.attrs.get("data_status", "unknown"),
            data_source=prices.attrs.get("data_source", "Source inconnue"),
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/integrations/finrl/research")
def api_finrl_research(req: FinRLResearchRequest):
    """Train the cloned FinRL PPO agent and evaluate it on a later holdout window."""
    if req.period not in {"2y", "5y", "10y", "max"}:
        raise HTTPException(status_code=422, detail="Période non prise en charge.")
    if len(req.symbols) < 2 or len(req.symbols) > 8:
        raise HTTPException(status_code=422, detail="Sélectionnez entre 2 et 8 actifs.")
    if req.timesteps < 500 or req.timesteps > 5000:
        raise HTTPException(status_code=422, detail="L'entraînement doit contenir entre 500 et 5 000 pas.")
    if req.transaction_cost_bps < 0 or req.transaction_cost_bps > 100:
        raise HTTPException(status_code=422, detail="Le coût doit être compris entre 0 et 100 points de base.")
    symbols = list(dict.fromkeys(resolve_european_ticker(symbol) for symbol in req.symbols))
    if len(symbols) < 2:
        raise HTTPException(status_code=422, detail="Entrez au moins deux tickers différents.")
    try:
        prices = fetch_cleaned_prices(symbols, period=req.period)
        return run_finrl_portfolio_research(
            symbols,
            prices,
            timesteps=req.timesteps,
            transaction_cost_bps=req.transaction_cost_bps,
            seed=req.seed,
            data_status=prices.attrs.get("data_status", "unknown"),
            data_source=prices.attrs.get("data_source", "Source inconnue"),
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/backtest/custom")
def api_backtest_custom(req: CustomBacktestRequest):
    """Execute dynamic, configurable walk-forward backtest."""
    return run_custom_backtest(
        start_year=req.start_year,
        optimization_profile=req.optimization_profile,
        reinvest_dividends=req.reinvest_dividends,
        survivorship_mode=req.survivorship_mode,
        monte_carlo_sims=req.monte_carlo_sims,
        transaction_cost_bps=req.transaction_cost_bps,
    )


@app.post("/api/quant/dcf")
def api_quant_dcf(req: DCFValuationRequest):
    """Execute DCF and Reverse DCF using European sovereign rates."""
    try:
        return run_stock_valuation(
            ticker=req.ticker,
            fcf_million=req.fcf_million,
            growth_rate=req.growth_rate,
            terminal_growth=req.terminal_growth,
            sovereign_ref=req.sovereign_ref,
            custom_rf_rate=req.custom_rf_rate,
            beta=req.beta,
            shares_million=req.shares_million,
            cash_million=req.cash_million,
            debt_million=req.debt_million,
            forecast_years=req.forecast_years,
            exact_symbol=req.exact,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/quant/macro-rates")
def api_quant_macro_rates():
    """Return available European sovereign benchmark rates and stock presets."""
    return {
        "sovereign_benchmarks": SOVEREIGN_BENCHMARKS,
        "stock_presets": list(EUROPEAN_STOCK_FUNDAMENTALS.keys()),
    }


@app.post("/api/quant/optimize")
def api_quant_optimize(req: PortfolioOptimizeRequest):
    """Run portfolio optimization using SKFolio or Riskfolio-Lib."""
    try:
        return optimize_portfolio_bridge(
            tickers=req.tickers,
            engine=req.engine,
            method=req.method,
            objective=req.objective,
            risk_measure=req.risk_measure,
            hierarchy_model=req.hierarchy_model,
            max_asset_weight=req.max_asset_weight,
        )
    except PortfolioOptimizationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/quant/optimization-catalog")
def api_optimization_catalog():
    engines = {
        "skfolio": (SKFOLIO_METHODS, SKFOLIO_METHODS_WITH_RISK_MEASURE),
        "Riskfolio-Lib": (RISKFOLIO_METHODS, RISKFOLIO_METHODS_WITH_RISK_MEASURE),
    }
    return {
        "engines": {
            engine: [
                {"label": label, "id": method, "risk_measures": optimization_risk_options(engine, method),
                 "select_risk": method in selectable}
                for label, method in methods.items()
            ]
            for engine, (methods, selectable) in engines.items()
        },
        "hierarchy_models": RISKFOLIO_HIERARCHICAL_MODELS,
    }


@app.post("/api/quant/quantstats")
def api_quant_quantstats(req: QuantStatsRequest):
    """Calculate complete QuantStats metrics, monthly heatmap, and correlation."""
    return generate_full_quantstats_report(
        symbol=req.symbol,
        benchmark_symbol=req.benchmark,
        period=req.period,
        exact_symbol=req.exact,
    )


@app.get("/api/quant/quantstats/html")
def api_quantstats_html(symbol: str = "ASML.AS", benchmark: str = "^STOXX", period: str = "2y", exact: bool = False):
    """Serve the complete interactive HTML tear sheet generated by QuantStats."""
    report = generate_full_quantstats_report(symbol=symbol, benchmark_symbol=benchmark, period=period, exact_symbol=exact)
    if report.get("html_report_content"):
        return HTMLResponse(content=report["html_report_content"])
    return HTMLResponse(content="<h1>Rapport QuantStats indisponible pour cette analyse.</h1>", status_code=503)


@app.get("/api/backtest/quantstats/html")
def api_backtest_quantstats_html(
    start_year: int = 2019,
    optimization_profile: str = "max_sharpe",
    reinvest_dividends: bool = True,
    survivorship_mode: str = "survivorship_free",
    transaction_cost_bps: float = 25.0,
):
    """Serve the complete interactive HTML tear sheet generated by QuantStats for the backtest."""
    res = run_custom_backtest(
        start_year=start_year,
        optimization_profile=optimization_profile,
        reinvest_dividends=reinvest_dividends,
        survivorship_mode=survivorship_mode,
        transaction_cost_bps=transaction_cost_bps,
    )
    if "quantstats" in res and res["quantstats"].get("html_report_content"):
        return HTMLResponse(content=res["quantstats"]["html_report_content"])
    return HTMLResponse(content="<h1>Rapport QuantStats indisponible pour ce backtest.</h1>", status_code=503)


@app.get("/api/export/backtest-quantstats-csv")
def api_export_backtest_quantstats_csv(
    start_year: int = 2019,
    optimization_profile: str = "max_sharpe",
    reinvest_dividends: bool = True,
    survivorship_mode: str = "survivorship_free",
    transaction_cost_bps: float = 25.0,
):
    """Download QuantStats backtest metrics in CSV format."""
    res = run_custom_backtest(
        start_year=start_year,
        optimization_profile=optimization_profile,
        reinvest_dividends=reinvest_dividends,
        survivorship_mode=survivorship_mode,
        transaction_cost_bps=transaction_cost_bps,
    )
    qs_rep = res.get("quantstats", {})
    rows = ["Category,Metric,Strategy,Benchmark"]
    for cat, items in qs_rep.get("categorized_metrics", {}).items():
        for it in items:
            m = it["metric"].replace('"', '""')
            s = it["strategy"].replace('"', '""')
            b = it["benchmark"].replace('"', '""')
            rows.append(f'"{cat}","{m}","{s}","{b}"')
    
    rows.append("")
    rows.append("Year,Jan,Feb,Mar,Apr,May,Jun,Jul,Aug,Sep,Oct,Nov,Dec,EOY")
    for row in qs_rep.get("monthly_matrix", []):
        months_str = ",".join(str(m) for m in row["months"])
        rows.append(f"{row['year']},{months_str},{row['eoy']}")

    csv_bytes = "\n".join(rows).encode("utf-8")
    filename = f"zen_europe_backtest_quantstats_{start_year}_{optimization_profile}.csv"
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.post("/api/quant/kronos")
def api_quant_kronos(req: KronosRequest):
    """Run Kronos candlestick forecasting model."""
    return run_kronos_forecast_bridge(
        symbol=req.symbol,
        horizon=req.horizon,
        context_length=req.context_length,
        seed=req.seed,
        sample_count=req.sample_count,
        exact_symbol=req.exact,
    )


@app.get("/api/kronos/install")
def api_kronos_install_status():
    if _kronos_install_process is None:
        return {"status": "idle", "message": ""}
    status = _kronos_install_process.poll()
    if status is None:
        return {"status": "running", "message": "Installation de Kronos en cours…"}
    if status == 0:
        return {"status": "ready", "message": "Kronos est installé. Vous pouvez lancer le calcul."}
    return {"status": "failed", "message": "Installation en échec. Consultez .cache/kronos-install.log."}


@app.post("/api/kronos/install")
def api_kronos_install(request: Request):
    """Run at most one installer and keep its diagnostic log on disk."""
    origin = request.headers.get("origin")
    if origin and origin != str(request.base_url).rstrip("/"):
        raise HTTPException(status_code=403, detail="Ouvrez l’installation depuis le portail local.")
    global _kronos_install_process
    with _kronos_install_lock:
        if _kronos_install_process is not None and _kronos_install_process.poll() is None:
            return api_kronos_install_status()
        try:
            logs = ROOT_DIR / ".cache"
            logs.mkdir(exist_ok=True)
            with (logs / "kronos-install.log").open("w", encoding="utf-8") as output:
                _kronos_install_process = subprocess.Popen(
                    [sys.executable, str(ROOT_DIR / "install_kronos.py")],
                    cwd=ROOT_DIR, stdout=output, stderr=subprocess.STDOUT,
                )
        except OSError as error:
            raise HTTPException(status_code=500, detail="Impossible de lancer l’installation de Kronos.") from error
        return api_kronos_install_status()


@app.get("/api/export/zip")
def api_export_zip(ticker: str = "ASML.AS", exact: bool = False):
    """Download full ZIP archive bundling prices, portfolio weights, QuantStats, and Kronos forecasts."""
    zip_buf = create_full_export_zip(ticker, exact_symbol=exact)
    filename = f"zen_europe_export_{ticker.replace('.', '_')}.zip"
    return StreamingResponse(
        zip_buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.get("/api/export/kronos-csv")
def api_export_kronos_csv(ticker: str = "ASML.AS", horizon: int = Query(default=60, ge=1, le=120), exact: bool = False):
    """Download Kronos candlestick forecast in CSV format."""
    res = run_kronos_forecast_bridge(symbol=ticker, horizon=horizon, exact_symbol=exact)
    csv_bytes = res["csv_data"].encode("utf-8")
    filename = f"kronos_forecast_{ticker.replace('.', '_')}_{horizon}d.csv"
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.get("/api/export/quantstats-csv")
def api_export_quantstats_csv(ticker: str = "ASML.AS", benchmark: str = "^STOXX", exact: bool = False):
    """Download QuantStats metrics and monthly performance in CSV format."""
    res = generate_full_quantstats_report(symbol=ticker, benchmark_symbol=benchmark, exact_symbol=exact)
    rows = ["Section,Metric,Value"]
    rows.append(f"Verdict,Status,{res['verdict']['badge']}")
    rows.append(f"Verdict,Score,{res['verdict']['score']}/100")
    for k, v in res["metrics"].items():
        rows.append(f"Performance_Risk,{k},{v}")
    
    rows.append("")
    rows.append("Year,Jan,Feb,Mar,Apr,May,Jun,Jul,Aug,Sep,Oct,Nov,Dec,EOY")
    for row in res["monthly_matrix"]:
        months_str = ",".join(str(m) for m in row["months"])
        rows.append(f"{row['year']},{months_str},{row['eoy']}")

    csv_bytes = "\n".join(rows).encode("utf-8")
    filename = f"quantstats_report_{ticker.replace('.', '_')}.csv"
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.get("/api/export/backtest-csv")
def api_export_backtest_csv(
    start_year: int = 2019,
    optimization_profile: str = "max_sharpe",
    reinvest_dividends: bool = True,
    survivorship_mode: str = "survivorship_free",
    transaction_cost_bps: float = 25.0,
):
    """Download custom backtest time series and equity curves in CSV format."""
    res = run_custom_backtest(
        start_year=start_year,
        optimization_profile=optimization_profile,
        reinvest_dividends=reinvest_dividends,
        survivorship_mode=survivorship_mode,
        transaction_cost_bps=transaction_cost_bps,
    )
    ts = res["time_series_data"]
    rows = ["Date,Strategy_Nav,Benchmark_Nav,CAC40_Nav,Drawdown_Pct"]
    for d, s, b, c, dd in zip(ts["dates"], ts["strategy"], ts["benchmark"], ts["cac40"], ts["drawdown"]):
        rows.append(f"{d},{s},{b},{c},{dd}")
    csv_bytes = "\n".join(rows).encode("utf-8")
    filename = f"zen_europe_backtest_{optimization_profile}_{start_year}.csv"
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.get("/api/archive/stats")
def api_archive_stats():
    """Return local DuckDB archive statistics."""
    return get_archive_stats()



def main():
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"\n◈ Starting Zen Europe Portal on http://{host}:{port}\n")
    uvicorn.run("zen_europe.server:app", host=host, port=port, reload=True)


if __name__ == "__main__":
    main()
