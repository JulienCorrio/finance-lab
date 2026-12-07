"""Small, explicit adapters for the locally cloned finance repositories."""
from __future__ import annotations

import importlib.util
import ipaddress
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent


def _repository_path(env_name: str, candidates: list[Path], marker: Path) -> Path | None:
    configured = os.getenv(env_name, "").strip()
    choices = [Path(configured).expanduser()] if configured else []
    choices.extend(candidates)
    for candidate in choices:
        if (candidate / marker).exists():
            return candidate.resolve()
    return None


def get_integration_status() -> dict[str, Any]:
    """Report the availability of each clone without pretending a clone is a running service."""
    home = Path.home()
    finance = _repository_path(
        "FINANCE_TOOLKIT_PATH",
        [home / "Finance", ROOT_DIR / "vendor" / "Finance"],
        Path("src/finance"),
    )
    finrl = _repository_path(
        "FINRL_REPOSITORY_PATH",
        [home / "Finance" / "FinRL", ROOT_DIR / "vendor" / "FinRL"],
        Path("finrl"),
    )
    wealthfolio = _repository_path(
        "WEALTHFOLIO_REPOSITORY_PATH",
        [home / "Finance" / "FinRL" / "wealthfolio", ROOT_DIR / "vendor" / "wealthfolio"],
        Path("apps/frontend"),
    )

    toolkit_python = Path(os.getenv("FINANCE_TOOLKIT_PYTHON", "")).expanduser() if os.getenv("FINANCE_TOOLKIT_PYTHON") else ROOT_DIR / ".venv-finance-toolkit" / "bin" / "python"
    toolkit_ready = bool(finance and toolkit_python.is_file())

    finrl_python = Path(os.getenv("FINRL_PYTHON", "")).expanduser() if os.getenv("FINRL_PYTHON") else ROOT_DIR / ".venv-finrl" / "bin" / "python"
    finrl_modules = {
        "PyTorch": "torch",
        "Gymnasium": "gymnasium",
        "Stable-Baselines3": "stable_baselines3",
        "StockStats": "stockstats",
    }
    missing_finrl = list(finrl_modules)
    if finrl_python.is_file():
        try:
            probe = subprocess.run(
                [str(finrl_python), "-c", "import importlib.util,json; print(json.dumps({m: importlib.util.find_spec(m) is not None for m in ['torch','gymnasium','stable_baselines3','stockstats']}))"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if probe.returncode == 0:
                available = json.loads(probe.stdout.strip().splitlines()[-1])
                missing_finrl = [label for label, module in finrl_modules.items() if not available.get(module, False)]
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, IndexError):
            pass
    else:
        # A shared runtime is accepted for users who installed the dependencies
        # in the main Finance 1 environment.
        missing_finrl = [label for label, module in finrl_modules.items() if importlib.util.find_spec(module) is None]

    wealthfolio_url = os.getenv("WEALTHFOLIO_URL", "http://127.0.0.1:8088").rstrip("/")
    return {
        "finance_toolkit": {
            "repository_found": finance is not None,
            "runtime_ready": toolkit_ready,
            "python_requirement": ">=3.12",
            "runtime_version": "3.12 worker ready" if toolkit_ready else "Runtime Python 3.12 absent",
            "capability": "Monte Carlo géométrique de type GBM à partir de rendements observés",
        },
        "finrl": {
            "repository_found": finrl is not None,
            "runtime_ready": finrl is not None and not missing_finrl,
            "python_path": str(finrl_python) if finrl_python.is_file() else (sys.executable if not missing_finrl else None),
            "missing_dependencies": missing_finrl,
            "capability": "Entraînement et évaluation d'agents de recherche RL (aucune exécution de trading)",
        },
        "wealthfolio": {
            "repository_found": wealthfolio is not None,
            "service_url": wealthfolio_url,
            "runtime_ready": False,
            "integration_ready": wealthfolio is not None,
            "capability": "Connexion en lecture seule à une instance Web Wealthfolio ou import de ses exports",
        },
    }


def run_finrl_portfolio_research(
    symbols: list[str],
    prices: pd.DataFrame,
    *,
    timesteps: int = 2000,
    transaction_cost_bps: float = 10.0,
    seed: int = 42,
    data_status: str = "unknown",
    data_source: str = "Source inconnue",
) -> dict[str, Any]:
    """Run the locally cloned FinRL PPO agent on an observed-price holdout."""
    status = get_integration_status()["finrl"]
    if not status["repository_found"]:
        raise RuntimeError("Dépôt FinRL introuvable. Configurez FINRL_REPOSITORY_PATH.")
    if not status["runtime_ready"]:
        missing = ", ".join(status["missing_dependencies"])
        raise RuntimeError(
            f"L'environnement FinRL n'est pas prêt{': ' + missing if missing else ''}. "
            "Lancez setup-finrl.command puis redémarrez Finance 1."
        )
    if data_status != "observed_market_data":
        raise RuntimeError("FinRL exige des cours observés. La source actuelle ne fournit que des données de démonstration.")

    missing_symbols = [symbol for symbol in symbols if symbol not in prices.columns]
    if missing_symbols:
        raise ValueError("Aucun historique reçu pour : " + ", ".join(missing_symbols))
    clean = prices.loc[:, symbols].apply(pd.to_numeric, errors="coerce").replace([float("inf"), float("-inf")], float("nan")).dropna(how="any")
    if len(clean) < 220 or len(symbols) < 2:
        raise ValueError("Sélectionnez au moins deux actifs disposant de 220 séances alignées.")
    payload = {
        "symbols": symbols,
        "dates": [date.strftime("%Y-%m-%d") for date in clean.index],
        "prices": [[float(value) for value in row] for row in clean.to_numpy()],
        "timesteps": int(timesteps),
        "transaction_cost_bps": float(transaction_cost_bps),
        "seed": int(seed),
    }
    python_path = Path(os.getenv("FINRL_PYTHON", "")).expanduser() if os.getenv("FINRL_PYTHON") else ROOT_DIR / ".venv-finrl" / "bin" / "python"
    if not python_path.is_file():
        python_path = Path(sys.executable)
    finrl_path = _repository_path(
        "FINRL_REPOSITORY_PATH",
        [Path.home() / "Finance" / "FinRL", ROOT_DIR / "vendor" / "FinRL"],
        Path("finrl/agents/stablebaselines3/models.py"),
    )
    if finrl_path is None:
        raise RuntimeError("Code source de l'agent FinRL introuvable.")
    worker = ROOT_DIR / "finrl_worker.py"
    env = os.environ.copy()
    env["FINRL_REPOSITORY_PATH"] = str(finrl_path)
    env["MPLCONFIGDIR"] = str(ROOT_DIR / ".cache" / "matplotlib-finrl")
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    try:
        completed = subprocess.run(
            [str(python_path), str(worker)],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=180,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("L'entraînement PPO FinRL a dépassé 180 secondes.") from exc
    if completed.returncode:
        detail = completed.stderr.strip().splitlines()[-1:] or ["Erreur du worker FinRL"]
        raise RuntimeError(detail[0])
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Le worker FinRL a renvoyé une réponse illisible.") from exc
    result.update({
        "data_status": data_status,
        "data_source": data_source,
        "data_note": "Agent entraîné sur la première fenêtre chronologique et évalué sur la période de test séparée. Simulation de recherche uniquement ; aucune transaction réelle.",
        "transaction_cost_bps": float(transaction_cost_bps),
        "seed": int(seed),
    })
    return result


def run_finance_toolkit_monte_carlo(
    symbol: str,
    prices: pd.Series,
    *,
    years: int = 1,
    paths: int = 1000,
    seed: int = 42,
    period: str = "2y",
    data_status: str = "unknown",
    data_source: str = "Source inconnue",
) -> dict[str, Any]:
    """Run the upstream Finance Toolkit simulation in its declared Python 3.12 runtime."""
    status = get_integration_status()["finance_toolkit"]
    if not status["repository_found"]:
        raise RuntimeError("Dépôt Finance Toolkit introuvable. Configurez FINANCE_TOOLKIT_PATH.")
    if not status["runtime_ready"]:
        raise RuntimeError("Le worker Finance Toolkit Python 3.12 n'est pas installé.")

    clean_prices = pd.to_numeric(prices, errors="coerce").dropna()
    if len(clean_prices) < 31 or (clean_prices <= 0).any():
        raise ValueError("Il faut au moins 31 cours de clôture strictement positifs.")
    payload = {
        "symbol": symbol,
        "prices": [float(value) for value in clean_prices.tail(756)],
        "years": years,
        "paths": paths,
        "seed": seed,
    }
    python_path = Path(os.getenv("FINANCE_TOOLKIT_PYTHON", "")).expanduser() if os.getenv("FINANCE_TOOLKIT_PYTHON") else ROOT_DIR / ".venv-finance-toolkit" / "bin" / "python"
    worker = ROOT_DIR / "finance_toolkit_worker.py"
    try:
        completed = subprocess.run(
            [str(python_path), str(worker)],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=45,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Le calcul Monte Carlo Finance Toolkit a dépassé 45 secondes.") from exc
    if completed.returncode:
        detail = completed.stderr.strip().splitlines()[-1:] or ["Erreur du worker Finance Toolkit"]
        raise RuntimeError(detail[0])
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Le worker Finance Toolkit a renvoyé une réponse illisible.") from exc
    result.update({
        "symbol": symbol,
        "period": period,
        "data_status": data_status,
        "data_source": data_source,
        "data_note": (
            "Simulation construite sur un historique retourné par Yahoo Finance. Ce n'est pas une prévision."
            if data_status == "observed_market_data"
            else "Les cours d'entrée sont synthétiques (mode hors ligne) ; la projection ne décrit pas un actif réel."
        ),
    })
    return result


def check_wealthfolio_service(base_url: str) -> dict[str, Any]:
    """Check only a local Wealthfolio web server; no credentials or portfolio records are fetched."""
    parsed = urlparse(base_url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Saisissez une adresse HTTP(S) locale valide, par exemple http://127.0.0.1:8088.")
    try:
        address = ipaddress.ip_address(parsed.hostname)
        is_loopback = address.is_loopback
    except ValueError:
        is_loopback = parsed.hostname.lower() == "localhost"
    if not is_loopback:
        raise ValueError("Pour cette connexion locale, l'adresse doit pointer vers localhost ou 127.0.0.1.")
    health_url = f"{parsed.scheme}://{parsed.netloc}/api/v1/health/status"
    try:
        request = Request(health_url, headers={"Accept": "application/json"}, method="GET")
        with urlopen(request, timeout=2.5) as response:
            body = response.read(64_000).decode("utf-8", errors="replace")
            return {"connected": 200 <= response.status < 300, "http_status": response.status, "health_url": health_url, "message": "Réponse du contrôle de santé Wealthfolio reçue.", "body": _safe_health_body(body)}
    except HTTPError as exc:
        return {"connected": False, "http_status": exc.code, "health_url": health_url, "message": "Le service répond, mais le contrôle de santé a été refusé ou requiert une authentification."}
    except (URLError, TimeoutError, OSError) as exc:
        return {"connected": False, "http_status": None, "health_url": health_url, "message": f"Wealthfolio n'est pas joignable sur cette adresse ({exc})."}


def _safe_health_body(body: str) -> Any:
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return {"message": "Réponse non JSON"}
    if isinstance(parsed, dict):
        return {key: value for key, value in parsed.items() if key in {"status", "healthy", "is_stale", "issues_count"}}
    return {"message": "Réponse reçue"}
