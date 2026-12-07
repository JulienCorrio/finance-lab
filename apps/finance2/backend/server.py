"""
FastAPI Server for the Quantitative Backtesting and Optimization Platform.
Provides REST APIs for backtesting, strategy optimization/solving, asset search,
indicator catalog, and serves the web application and enhanced QuantStats tear sheets.
"""

import os
import logging
import asyncio
import math
import re
import matplotlib
matplotlib.use("Agg")  # Ensure headless mode across all threads
from typing import Dict, List, Any, Optional
from datetime import date, datetime

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator, model_validator

from .data_manager import DataManager, DataRateLimitError, DataUnavailableError, PREDEFINED_UNIVERSES, SURVIVORSHIP_BIAS_DISCLAIMER
from .indicators import INDICATORS_CATALOG
from .strategy import FixedPortfolioStrategy, DynamicRuleStrategy
from .backtester import Backtester
from .analytics import PortfolioAnalytics, REPORTS_DIR
from .solver import StrategySolver
from .qbot_mfm import QbotMultiFactorModel
from .qbot_screener import QbotScreener
from .qbot_strategies import QbotStrategyRunner, QBOT_STRATEGIES_CATALOG

logger = logging.getLogger(__name__)

app = FastAPI(
    title="QuantBacktest Pro",
    description="Plateforme de Backtesting Quantitatif Multi-Actifs & Moteur de Stratégies par Indicateurs Techniques / QuantStats",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[f"http://{host}:{port}" for port in (8000, 8001) for host in ("localhost", "127.0.0.1")],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

INDICATOR_PARAM_TYPES = {
    param["id"]: param["type"]
    for indicator in INDICATORS_CATALOG.values()
    for param in indicator["params"]
}
INDICATOR_PARAM_TYPES["window"] = "int"

data_manager = DataManager()
solver = StrategySolver(data_manager=data_manager)
qbot_screener = QbotScreener(data_manager=data_manager)
qbot_strategy_runner = QbotStrategyRunner(data_manager=data_manager)

STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ==================== PYDANTIC MODELS ====================

class RuleItem(BaseModel):
    indicator: str = Field(min_length=1, max_length=40)
    output: str = Field(min_length=1, max_length=40)
    params: Dict[str, Any] = Field(default_factory=dict)
    operator: str = Field(pattern=r"^(<|<=|>|>=|==)$")
    threshold: Optional[float] = None
    target_indicator: Optional[str] = None
    target_output: Optional[str] = None
    target_params: Optional[Dict[str, Any]] = None

    @field_validator("params", "target_params")
    @classmethod
    def validate_indicator_params(cls, value):
        if value is None:
            return value
        if len(value) > 10 or set(value) - INDICATOR_PARAM_TYPES.keys():
            raise ValueError("Paramètre d'indicateur inconnu ou trop nombreux.")
        for key, item in value.items():
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                raise ValueError(f"Le paramètre {key} doit être un nombre fini.")
            if INDICATOR_PARAM_TYPES[key] == "int" and (int(item) != item or not 1 <= item <= 500):
                raise ValueError(f"Le paramètre {key} doit être un entier entre 1 et 500.")
            if INDICATOR_PARAM_TYPES[key] == "float":
                ranges = [
                    (p["min"], p["max"])
                    for indicator in INDICATORS_CATALOG.values()
                    for p in indicator["params"] if p["id"] == key
                ]
                if key in {"std_dev", "multiplier"}:
                    if not 0 < item <= 20:
                        raise ValueError(f"Le paramètre {key} doit être supérieur à zéro et inférieur ou égal à 20.")
                elif not min(low for low, _ in ranges) <= item <= max(high for _, high in ranges):
                    raise ValueError(f"Le paramètre {key} est hors des limites du catalogue.")
        return value

    @field_validator("threshold")
    @classmethod
    def validate_threshold(cls, value):
        if value is not None and not math.isfinite(float(value)):
            raise ValueError("Le seuil doit être un nombre fini.")
        return value

    @model_validator(mode="after")
    def validate_catalog_outputs(self):
        indicator = self.indicator
        if indicator not in INDICATORS_CATALOG:
            raise ValueError(f"Indicateur inconnu: {indicator}.")
        valid_outputs = {item["id"] for item in INDICATORS_CATALOG[indicator].get("outputs", [])}
        if self.output not in valid_outputs:
            raise ValueError(f"Sortie inconnue pour l'indicateur {indicator}.")
        target = self.target_indicator
        if target:
            if target not in INDICATORS_CATALOG:
                raise ValueError(f"Indicateur cible inconnu: {target}.")
            target_outputs = {item["id"] for item in INDICATORS_CATALOG[target].get("outputs", [])}
            if self.target_output not in target_outputs:
                raise ValueError(f"Sortie inconnue pour l'indicateur cible {target}.")
        return self


class BacktestRequest(BaseModel):
    mode: str = Field("dynamic", pattern="^(fixed|dynamic)$", description="'fixed' or 'dynamic'")
    start_date: str = Field("2015-01-01", pattern=r"^\d{4}-\d{2}-\d{2}$")
    end_date: Optional[str] = None
    initial_capital: float = Field(100_000.0, gt=0, le=1_000_000_000_000)
    benchmark: str = Field("SPY", min_length=1, max_length=20)
    commission_pct: float = Field(0.0005, ge=0, le=0.05)
    slippage_pct: float = Field(0.0002, ge=0, le=0.05)

    # Fixed portfolio fields
    fixed_weights: Optional[Dict[str, float]] = None
    rebalance_freq: Optional[str] = Field("monthly", pattern="^(never|daily|weekly|monthly|quarterly|yearly)$")

    # Dynamic portfolio fields
    universe: Optional[List[str]] = None
    max_positions: Optional[int] = Field(3, ge=1, le=100)
    entry_rules: Optional[List[RuleItem]] = None
    exit_rules: Optional[List[RuleItem]] = None
    ranking_metric: Optional[str] = Field("rsi_asc", pattern="^(rsi_asc|rsi_desc|roc_desc|equal)$")
    stop_loss_pct: Optional[float] = Field(None, gt=0, le=1)
    take_profit_pct: Optional[float] = Field(None, gt=0, le=10)

    @field_validator("start_date", "end_date")
    @classmethod
    def validate_dates(cls, value):
        return _validate_date(value)

    @field_validator("benchmark")
    @classmethod
    def validate_benchmark(cls, value):
        return _validate_ticker(value)

    @field_validator("universe")
    @classmethod
    def validate_universe(cls, value):
        return _validate_tickers(value)

    @field_validator("fixed_weights")
    @classmethod
    def validate_weights(cls, value):
        if value is not None:
            if not value or any(not math.isfinite(float(weight)) or float(weight) < 0 for weight in value.values()):
                raise ValueError("Les pondérations doivent être positives et finies.")
            if sum(float(weight) for weight in value.values()) <= 0:
                raise ValueError("La somme des pondérations doit être supérieure à zéro.")
            if len(value) > 100:
                raise ValueError("Le portefeuille ne peut pas dépasser 100 actifs.")
            weights = {_validate_ticker(ticker): float(weight) for ticker, weight in value.items()}
            if len(weights) != len(value):
                raise ValueError("Un même symbole ne peut pas avoir plusieurs pondérations.")
            return weights
        return value

    @field_validator("entry_rules", "exit_rules")
    @classmethod
    def validate_rule_count(cls, value):
        if value is not None and len(value) > 50:
            raise ValueError("Une stratégie ne peut pas contenir plus de 50 règles par type.")
        return value

    @model_validator(mode="after")
    def validate_period(self):
        _validate_period({"start_date": self.start_date, "end_date": self.end_date})
        return self


class SolverRequest(BaseModel):
    solver_type: str = Field("rsi_grid", pattern="^(rsi_grid|ma_cross_grid|macd_grid|bbands_grid|momentum_roc_grid|best_assets)$")
    universe: List[str] = Field(min_length=1, max_length=100)
    start_date: str = Field("2015-01-01", pattern=r"^\d{4}-\d{2}-\d{2}$")
    end_date: Optional[str] = None
    initial_capital: float = Field(100_000.0, gt=0, le=1_000_000_000_000)
    train_ratio: float = Field(0.70, ge=0.50, le=0.90)
    benchmark: str = Field("SPY", min_length=1, max_length=20)
    objective: str = Field("sharpe", pattern="^(sharpe|return|calmar|win_rate)$")
    params_config: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("start_date", "end_date")
    @classmethod
    def validate_dates(cls, value):
        return _validate_date(value)

    @field_validator("universe")
    @classmethod
    def validate_universe(cls, value):
        return _validate_tickers(value)

    @field_validator("benchmark")
    @classmethod
    def validate_benchmark(cls, value):
        return _validate_ticker(value)

    @field_validator("params_config")
    @classmethod
    def validate_params_config(cls, value):
        int_keys = {"rsi_periods", "fast_periods", "slow_periods", "fast_list", "slow_list", "signal_list", "periods", "roc_periods", "max_positions_list"}
        float_keys = {"rsi_buy_thresholds", "rsi_sell_thresholds", "std_devs", "roc_thresholds"}
        allowed_keys = int_keys | float_keys | {"ma_type", "criterion_type", "criterion_params"}
        if set(value) - allowed_keys:
            raise ValueError("La configuration contient des paramètres Solver inconnus.")
        for key, items in value.items():
            if key == "ma_type" and items not in {"sma", "ema", "wma"}:
                raise ValueError("ma_type doit être sma, ema ou wma.")
            if key in int_keys:
                if not isinstance(items, list) or not 1 <= len(items) <= 100:
                    raise ValueError(f"{key} doit contenir entre 1 et 100 valeurs.")
                upper = 100 if key == "max_positions_list" else 500
                if any(isinstance(item, bool) or not isinstance(item, int) or not 1 <= item <= upper for item in items):
                    raise ValueError(f"Les valeurs de {key} doivent être des entiers compris entre 1 et {upper}.")
            if key in float_keys:
                if not isinstance(items, list) or not 1 <= len(items) <= 100:
                    raise ValueError(f"{key} doit contenir entre 1 et 100 valeurs.")
                if any(not isinstance(item, (int, float)) or not math.isfinite(float(item)) or abs(float(item)) > 1000 for item in items):
                    raise ValueError(f"Les valeurs de {key} doivent être finies et comprises entre -1000 et 1000.")
                if key in {"rsi_buy_thresholds", "rsi_sell_thresholds"} and any(not 0 <= float(item) <= 100 for item in items):
                    raise ValueError(f"Les valeurs de {key} doivent être comprises entre 0 et 100.")
                if key == "std_devs" and any(not 0 < float(item) <= 10 for item in items):
                    raise ValueError("std_devs doit contenir des valeurs comprises entre 0 et 10.")
            if key == "criterion_type" and items not in {"rsi", "ma_cross", "roc"}:
                raise ValueError("criterion_type doit être rsi, ma_cross ou roc.")
            if key == "criterion_params":
                allowed_criterion_keys = {"period", "buy_threshold", "sell_threshold", "fast_period", "slow_period", "threshold"}
                if not isinstance(items, dict) or len(items) > 10 or set(items) - allowed_criterion_keys:
                    raise ValueError("criterion_params contient un paramètre inconnu ou plus de 10 valeurs.")
                for param, item in items.items():
                    if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                        raise ValueError(f"criterion_params.{param} doit être un nombre fini.")
                    if param.endswith("period") and (int(item) != item or not 1 <= item <= 500):
                        raise ValueError(f"criterion_params.{param} doit être un entier entre 1 et 500.")
                    if param.endswith("threshold") and abs(float(item)) > 1000:
                        raise ValueError(f"criterion_params.{param} est hors bornes.")
        return value

    @model_validator(mode="after")
    def validate_period(self):
        _validate_period({"start_date": self.start_date, "end_date": self.end_date})
        return self


class QbotScreenerRequest(BaseModel):
    tickers: List[str] = Field(min_length=1, max_length=100)
    lookback_days: int = Field(365, ge=1, le=5000)

    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, value):
        return _validate_tickers(value)


class QbotMultiFactorRequest(BaseModel):
    universe: List[str] = Field(min_length=1, max_length=100)
    start_date: str = Field("2015-01-01", pattern=r"^\d{4}-\d{2}-\d{2}$")
    end_date: Optional[str] = None
    initial_capital: float = Field(100_000.0, gt=0, le=1_000_000_000_000)
    benchmark: str = Field("SPY", min_length=1, max_length=20)
    top_k: int = Field(5, ge=1, le=100)
    rebalance_freq: str = Field("monthly", pattern="^(weekly|monthly)$")
    allocation_mode: str = Field("equal", pattern="^(equal|risk_parity)$")
    factor_weights: Optional[Dict[str, float]] = None

    @field_validator("start_date", "end_date")
    @classmethod
    def validate_dates(cls, value):
        return _validate_date(value)

    @field_validator("universe")
    @classmethod
    def validate_universe(cls, value):
        return _validate_tickers(value)

    @field_validator("benchmark")
    @classmethod
    def validate_benchmark(cls, value):
        return _validate_ticker(value)

    @field_validator("factor_weights")
    @classmethod
    def validate_factor_weights(cls, value):
        allowed = set(QbotMultiFactorModel.DEFAULT_WEIGHTS)
        if value is not None:
            if set(value) - allowed or any(not math.isfinite(float(weight)) or float(weight) < 0 for weight in value.values()):
                raise ValueError("Les poids factoriels doivent être connus, positifs et finis.")
            if sum(float(weight) for weight in value.values()) <= 0:
                raise ValueError("La somme des poids factoriels doit être supérieure à zéro.")
        return value

    @model_validator(mode="after")
    def validate_period(self):
        _validate_period({"start_date": self.start_date, "end_date": self.end_date})
        return self


class QbotClassicStrategyRequest(BaseModel):
    strategy_id: str = Field("turtle_donchian", pattern="^(turtle_donchian|dual_thrust|risk_parity)$")
    universe: List[str] = Field(min_length=1, max_length=100)
    start_date: str = Field("2015-01-01", pattern=r"^\d{4}-\d{2}-\d{2}$")
    end_date: Optional[str] = None
    initial_capital: float = Field(100_000.0, gt=0, le=1_000_000_000_000)
    benchmark: str = Field("SPY", min_length=1, max_length=20)
    params: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("start_date", "end_date")
    @classmethod
    def validate_dates(cls, value):
        return _validate_date(value)

    @field_validator("universe")
    @classmethod
    def validate_universe(cls, value):
        return _validate_tickers(value)

    @field_validator("benchmark")
    @classmethod
    def validate_benchmark(cls, value):
        return _validate_ticker(value)

    @field_validator("params")
    @classmethod
    def validate_strategy_params(cls, value):
        limits = {"entry_window": (2, 500), "exit_window": (2, 500), "lookback": (2, 252), "vol_lookback": (5, 504)}
        for key, (minimum, maximum) in limits.items():
            if key in value and (isinstance(value[key], bool) or not isinstance(value[key], int) or not minimum <= value[key] <= maximum):
                raise ValueError(f"{key} doit être compris entre {minimum} et {maximum}.")
        for key in ("k1", "k2"):
            if key in value and (not isinstance(value[key], (int, float)) or not math.isfinite(float(value[key])) or not 0 <= float(value[key]) <= 10):
                raise ValueError(f"{key} doit être compris entre 0 et 10.")
        if "rebalance_freq" in value and value["rebalance_freq"] not in {"daily", "weekly", "monthly", "quarterly", "yearly"}:
            raise ValueError("rebalance_freq n'est pas reconnu.")
        return value

    @model_validator(mode="after")
    def validate_period(self):
        _validate_period({"start_date": self.start_date, "end_date": self.end_date})
        return self


def _validate_date(value):
    if value is None:
        return value
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        raise ValueError("Les dates doivent respecter le format AAAA-MM-JJ.")
    if parsed > date.today():
        raise ValueError("Les dates futures ne sont pas prises en charge.")
    return value


def _validate_period(values):
    start = values.get("start_date")
    end = values.get("end_date") or date.today().isoformat()
    if start and datetime.strptime(end, "%Y-%m-%d") <= datetime.strptime(start, "%Y-%m-%d"):
        raise ValueError("end_date est une borne exclusive et doit être postérieure à start_date.")
    return values


def _validate_ticker(value):
    value = value.strip().upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.^=_/-]{0,19}", value):
        raise ValueError(f"Ticker invalide: {value!r}.")
    return value


def _validate_tickers(values):
    if not values or len(values) > 100:
        raise ValueError("Fournissez entre 1 et 100 tickers.")
    return list(dict.fromkeys(_validate_ticker(value) for value in values))


# ==================== API ENDPOINTS ====================

@app.get("/api/health")
def health_check():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


@app.get("/api/universes")
def get_universes():
    return {
        "disclaimer": SURVIVORSHIP_BIAS_DISCLAIMER,
        "survivorship_bias_warning": True,
        "universes": PREDEFINED_UNIVERSES
    }


@app.get("/api/indicators")
def get_indicators():
    return INDICATORS_CATALOG


def _raise_data_error(error: Exception):
    if isinstance(error, HTTPException):
        raise error
    if isinstance(error, DataRateLimitError) or "rate limit" in str(error).lower() or "too many requests" in str(error).lower():
        raise HTTPException(status_code=429, detail="Le fournisseur de données limite temporairement les requêtes. Réessayez plus tard.")
    if isinstance(error, DataUnavailableError):
        raise HTTPException(status_code=404, detail=str(error))
    if isinstance(error, ValueError):
        raise HTTPException(status_code=422, detail=str(error))


@app.get("/api/tickers/search")
def search_tickers(query: str = Query(..., min_length=1)):
    """
    Search and auto-resolve any ticker, company name, crypto, ETF, or ISIN code.
    """
    search = getattr(app.state, "search_assets", data_manager.search_assets)
    results = search(query)
    return {"query": query, "results": results}


@app.post("/api/backtest/run")
def run_backtest(req: BacktestRequest):
    try:
        end_date = req.end_date or datetime.now().strftime("%Y-%m-%d")
        start_date = req.start_date

        bench_ticker = (req.benchmark or "SPY").strip().upper()
        bench_data = data_manager.fetch_ticker_data(bench_ticker, start_date, end_date)
        if bench_data.empty:
            raise HTTPException(status_code=404, detail=f"Benchmark introuvable ou données indisponibles: {bench_ticker}.")

        backtester = Backtester(
            initial_capital=req.initial_capital,
            commission_pct=req.commission_pct,
            slippage_pct=req.slippage_pct,
            benchmark_ticker=bench_ticker,
            data_manager=data_manager
        )

        if req.mode == "fixed":
            if not req.fixed_weights:
                raise HTTPException(status_code=400, detail="Veuillez spécifier la liste des actifs et pondérations.")

            tickers = list(req.fixed_weights.keys())
            universe_data = data_manager.fetch_universe_data(tickers, start_date, end_date)
            missing = sorted(set(tickers) - set(universe_data))
            if missing:
                raise HTTPException(status_code=404, detail=f"Ticker(s) introuvable(s) ou données indisponibles: {', '.join(missing)}.")

            strategy = FixedPortfolioStrategy(
                weights=req.fixed_weights,
                rebalance_freq=req.rebalance_freq or "monthly",
                name="Portefeuille Fixe"
            )

            bt_res = backtester.run_fixed_backtest(
                strategy=strategy,
                universe_data=universe_data,
                start_date=start_date,
                end_date=end_date,
                benchmark_data=bench_data
            )

        elif req.mode == "dynamic":
            tickers = req.universe or ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN"]
            universe_data = data_manager.fetch_universe_data(tickers, start_date, end_date)
            missing = sorted(set(tickers) - set(universe_data))
            if missing:
                raise HTTPException(status_code=404, detail=f"Ticker(s) introuvable(s) ou données indisponibles: {', '.join(missing)}.")

            entry_rules = [r.model_dump() for r in req.entry_rules] if req.entry_rules else []
            exit_rules = [r.model_dump() for r in req.exit_rules] if req.exit_rules else []

            strategy = DynamicRuleStrategy(
                universe=tickers,
                max_positions=req.max_positions or 3,
                entry_rules=entry_rules,
                exit_rules=exit_rules,
                ranking_metric=req.ranking_metric or "rsi_asc",
                stop_loss_pct=req.stop_loss_pct,
                take_profit_pct=req.take_profit_pct,
                name="Portefeuille Dynamique (Indicateurs Techniques)"
            )

            bt_res = backtester.run_dynamic_backtest(
                strategy=strategy,
                universe_data=universe_data,
                start_date=start_date,
                end_date=end_date,
                benchmark_data=bench_data
            )
        else:
            raise HTTPException(status_code=400, detail="Mode non supporté. Choisissez 'fixed' ou 'dynamic'.")

        # Compute analytics & metrics
        metrics = PortfolioAnalytics.calculate_metrics(
            equity_series=bt_res["equity"],
            daily_returns=bt_res["daily_returns"],
            benchmark_returns=bt_res["benchmark_returns"],
            trades=bt_res["trades"],
            initial_capital=req.initial_capital,
            annualization_periods=data_manager.annualization_periods(tickers)
        )

        # Generate enhanced QuantStats HTML report
        report_title = f"Rapport QuantStats - {('Portefeuille Fixe' if req.mode == 'fixed' else 'Stratégie Dynamique')}"
        report_id = PortfolioAnalytics.generate_quantstats_report(
            daily_returns=bt_res["daily_returns"],
            benchmark_returns=bt_res["benchmark_returns"],
            title=report_title
        )

        # Extract allocation histories (sample max 120 points for chart smoothness)
        history_df = bt_res["history_df"]
        sample_step = max(1, len(history_df) // 120)
        sampled_history = history_df.iloc[::sample_step]

        allocations_timeline = []
        for dt, row in sampled_history.iterrows():
            allocations_timeline.append({
                "date": dt.strftime("%Y-%m-%d"),
                "weights": row["weights"]
            })

        return {
            "success": True,
            "report_id": report_id,
            "metrics": metrics,
            "dates": bt_res["dates"],
            "equity": [round(float(v), 2) for v in bt_res["equity"]],
            "benchmark_equity": [round(float(v), 2) for v in bt_res["benchmark_equity"]],
            "trades": bt_res["trades"],
            "allocations_timeline": allocations_timeline,
            "survivorship_bias_warning": SURVIVORSHIP_BIAS_DISCLAIMER,
            "warnings": data_manager.portfolio_warnings(tickers, universe_data)
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Backtest error: {e}", exc_info=True)
        _raise_data_error(e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/solver/run")
async def run_solver(req: SolverRequest):
    try:
        end_date = req.end_date or datetime.now().strftime("%Y-%m-%d")
        start_date = req.start_date

        res = await asyncio.wait_for(
            asyncio.to_thread(
                solver.run_multi_solver,
                strategy_type=req.solver_type,
                universe=req.universe,
                start_date=start_date,
                end_date=end_date,
                initial_capital=req.initial_capital,
                train_ratio=req.train_ratio,
                objective=req.objective,
                benchmark_ticker=req.benchmark,
                params_config=req.params_config
            ),
            timeout=180
        )
        warnings = data_manager.portfolio_warnings(req.universe)
        best = res.get("best_combination")
        if best and best.get("validation", {}).get("overfitting_warning"):
            warnings.append(best["validation"].get("warning_message", "Risque d'overfitting détecté."))
        return {"success": True, "data": res, "warnings": warnings}

    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Le solveur dépasse le délai de 180 secondes. Réduisez la grille ou l'univers.")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Solver error: {e}", exc_info=True)
        _raise_data_error(e)
        raise HTTPException(status_code=500, detail=str(e))


# ==================== QBOT INSTITUTIONAL MODULES ====================

@app.get("/api/qbot/strategies/catalog")
def get_qbot_strategies():
    """
    Returns catalog of Qbot classic quantitative strategies.
    """
    return QbotStrategyRunner.get_catalog()


@app.post("/api/qbot/screener")
def run_qbot_screener(req: QbotScreenerRequest):
    """
    Executes Qbot InvesTool cross-sectional screening and alpha scoring.
    """
    try:
        if not req.tickers:
            raise HTTPException(status_code=400, detail="Veuillez fournir au moins un actif à analyser.")
        results = qbot_screener.screen_universe(req.tickers, lookback_days=req.lookback_days or 365)
        return {"success": True, "count": len(results), "data": results, "survivorship_bias_warning": SURVIVORSHIP_BIAS_DISCLAIMER}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Qbot screener error: {e}", exc_info=True)
        _raise_data_error(e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/qbot/multifactor/run")
def run_qbot_multifactor(req: QbotMultiFactorRequest):
    """
    Backtests Qbot Multi-Factor Alpha Model (momentum, trend spread, low vol, money flow, mean rev).
    """
    try:
        end_date = req.end_date or datetime.now().strftime("%Y-%m-%d")
        mfm = QbotMultiFactorModel(factor_weights=req.factor_weights, data_manager=data_manager)
        res = mfm.run_qbot_multifactor_backtest(
            universe=req.universe,
            start_date=req.start_date,
            end_date=end_date,
            initial_capital=req.initial_capital,
            top_k=req.top_k or 5,
            rebalance_freq=req.rebalance_freq or "monthly",
            allocation_mode=req.allocation_mode or "equal",
            benchmark_ticker=req.benchmark or "SPY"
        )
        res["warnings"] = data_manager.portfolio_warnings(req.universe)
        return res
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Qbot multi-factor backtest error: {e}", exc_info=True)
        _raise_data_error(e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/qbot/strategy/run")
def run_qbot_strategy(req: QbotClassicStrategyRequest):
    """
    Runs classic quantitative strategy from Qbot suite (Turtle, Dual Thrust, Risk Parity).
    """
    try:
        end_date = req.end_date or datetime.now().strftime("%Y-%m-%d")
        res = qbot_strategy_runner.run_strategy(
            strategy_id=req.strategy_id,
            universe=req.universe,
            start_date=req.start_date,
            end_date=end_date,
            initial_capital=req.initial_capital,
            benchmark_ticker=req.benchmark or "SPY",
            params=req.params or {}
        )
        res["warnings"] = data_manager.portfolio_warnings(req.universe)
        return res
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Qbot classic strategy error: {e}", exc_info=True)
        _raise_data_error(e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/report/{report_id}")
def get_report(report_id: str):
    if not re.fullmatch(r"[A-Za-z0-9]+", report_id):
        raise HTTPException(status_code=422, detail="Identifiant de rapport invalide.")
    report_file = os.path.join(REPORTS_DIR, f"report_{report_id}.html")
    if not os.path.exists(report_file):
        raise HTTPException(status_code=404, detail="Rapport non trouvé.")
    return FileResponse(report_file, media_type="text/html")


@app.get("/", response_class=HTMLResponse)
def get_index():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>QuantBacktest Pro - Chargement en cours...</h1>"
