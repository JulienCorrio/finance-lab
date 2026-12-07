from html.parser import HTMLParser
import errno
from pathlib import Path
import socket

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from backend.analytics import PortfolioAnalytics
from backend.data_manager import DataManager
from backend.indicators import INDICATORS_CATALOG
from backend.qbot_screener import QbotScreener
from backend.server import (
    BacktestRequest,
    QbotClassicStrategyRequest,
    RuleItem,
    SolverRequest,
    app,
    get_report,
)
from backend.solver import StrategySolver
from run import main as run_application


ROOT = Path(__file__).resolve().parents[1]


def test_api_models_reject_invalid_dates_tickers_and_parameter_bounds():
    BacktestRequest(start_date="2020-01-01", end_date="2020-02-01", universe=["aapl"])
    with pytest.raises(ValidationError):
        BacktestRequest(start_date="2020-02-01", end_date="2020-01-01")
    with pytest.raises(ValidationError):
        BacktestRequest(universe=["<script>"])
    with pytest.raises(ValidationError):
        SolverRequest(universe=["SPY"], train_ratio=0.95)
    with pytest.raises(ValidationError):
        SolverRequest(universe=["SPY"], params_config={"rsi_periods": [0]})
    with pytest.raises(ValidationError):
        QbotClassicStrategyRequest(universe=["SPY"], strategy_id="dual_thrust", params={"lookback": 999})


def test_catalogue_defaults_are_accepted_by_the_simulator():
    for key, indicator in INDICATORS_CATALOG.items():
        RuleItem(
            indicator=key,
            output=indicator["outputs"][0]["id"],
            params={param["id"]: param["default"] for param in indicator["params"]},
            operator=">",
            threshold=0,
        )


def test_duplicate_tickers_are_normalized_without_overwriting_weights():
    assert BacktestRequest(universe=[" aapl", "AAPL", "MSFT"]).universe == ["AAPL", "MSFT"]
    with pytest.raises(ValidationError, match="plusieurs pondérations"):
        BacktestRequest(mode="fixed", fixed_weights={"aapl": 0.6, "AAPL": 0.4})


def test_screener_rsi_is_finite_with_no_losing_or_winning_days(monkeypatch, tmp_path):
    manager = DataManager(cache_dir=tmp_path)
    dates = pd.bdate_range("2024-01-01", periods=30)
    frames = {
        "UP": pd.DataFrame({"close": np.arange(30, 60)}, index=dates),
        "DOWN": pd.DataFrame({"close": np.arange(60, 30, -1)}, index=dates),
        "FLAT": pd.DataFrame({"close": 60}, index=dates),
    }
    monkeypatch.setattr(manager, "fetch_universe_data", lambda *_: frames)
    result = QbotScreener(manager).screen_universe(list(frames))
    assert {row["ticker"]: row["rsi"] for row in result} == {"UP": 100.0, "DOWN": 0.0, "FLAT": 50.0}


def test_report_id_rejects_path_traversal():
    with pytest.raises(HTTPException) as exc:
        get_report("../secrets")
    assert exc.value.status_code == 422


def test_cors_is_limited_to_localhost_origins():
    cors = next(middleware for middleware in app.user_middleware if middleware.cls.__name__ == "CORSMiddleware")
    assert set(cors.kwargs["allow_origins"]) == {
        f"http://{host}:{port}" for port in (8000, 8001) for host in ("localhost", "127.0.0.1")
    }


def test_solver_grid_limit_is_enforced_before_evaluation(tmp_path):
    solver = StrategySolver(data_manager=DataManager(cache_dir=str(tmp_path / "cache")))
    with pytest.raises(ValueError, match="limite est 5000"):
        solver._checked_product(list(range(71)), list(range(71)))


def test_annualization_and_portfolio_warnings_are_explicit():
    assert DataManager.annualization_periods(["BTC-USD", "ETH-USD"]) == 365
    assert DataManager.annualization_periods(["AAPL", "BTC-USD"]) == 252
    warnings = DataManager.portfolio_warnings(["AAPL", "MC.PA", "BTC-USD"])
    assert any("biais du survivant" in warning.lower() for warning in warnings)
    assert any("conversion fx" in warning.lower() for warning in warnings)
    assert any("annualisé sur 252" in warning.lower() for warning in warnings)


class DocumentParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.html_open = 0
        self.html_close = 0

    def handle_starttag(self, tag, attrs):
        if tag == "html":
            self.html_open += 1

    def handle_endtag(self, tag):
        if tag == "html":
            self.html_close += 1


def test_report_is_written_to_requested_folder_and_is_valid_html(monkeypatch, tmp_path):
    def write_report(returns, benchmark, output, title, download_filename):
        Path(output).write_text("<!doctype html><html><head></head><body><h1>Report</h1></body></html>", encoding="utf-8")

    monkeypatch.setattr("backend.analytics.qs.reports.html", write_report)
    dates = pd.date_range("2024-01-01", periods=20, freq="B")
    returns = pd.Series(np.linspace(-0.01, 0.01, len(dates)), index=dates)
    report_id = PortfolioAnalytics.generate_quantstats_report(
        returns, returns * 0, title="Synthetic report", reports_dir=str(tmp_path / "reports")
    )

    path = tmp_path / "reports" / f"report_{report_id}.html"
    content = path.read_text(encoding="utf-8")
    parser = DocumentParser()
    parser.feed(content)
    assert path.stat().st_size > 0
    assert parser.html_open == 1 and parser.html_close == 1
    assert "<body>" in content and "Report" in content


def test_project_docs_and_frontend_security_contracts():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    start = (ROOT.parents[1] / "demarrer.command").read_text(encoding="utf-8")
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")

    assert "/Users/juliencorrio/" not in readme
    assert "indicateurs techniques" in readme.lower()
    assert "pas un conseil en investissement" in readme.lower()
    assert "composition actuelle" in html.lower()
    assert 'id="solver-train-ratio"' in html
    assert "train_ratio: trainRatioPercent / 100" in js
    assert 'href="./static/ui.css"' in html
    assert 'src="./static/vendor/plotly.min.js"' in html
    assert "function escapeHtml" in js
    assert "${escapeHtml(item.name)}" in js
    assert 'exec .venv/bin/python lancer.py "$@"' in start
    assert "sys.version_info[:2]" in start
    assert ".gemini/antigravity" not in start
    assert "ipython" not in requirements and "jinja2" not in requirements
    assert "data_cache/" in gitignore and "reports/" in gitignore
    assert license_text.startswith("MIT License")
    assert not (ROOT / "start_command").exists()
    assert not (ROOT / "start_command.command").exists()


def test_network_smoke_is_explicitly_marked_and_disabled_by_default():
    config = (ROOT / "pytest.ini").read_text(encoding="utf-8")
    assert "not network" in config
    assert "network:" in config


def test_run_script_reports_an_occupied_port(monkeypatch, capsys):
    port = 8123

    class OccupiedPortProbe:
        def bind(self, address):
            raise OSError(errno.EADDRINUSE, "address already in use")

        def close(self):
            pass

    monkeypatch.setattr("run.socket.socket", lambda *args, **kwargs: OccupiedPortProbe())
    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.setenv("PORT", str(port))
    assert run_application() == 1
    assert "déjà utilisé" in capsys.readouterr().out
