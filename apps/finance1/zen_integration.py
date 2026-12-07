"""Read-only connector for a locally cloned Zen Indian-equities archive."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ZEN_QUERY_TYPES = (
    "Synthèse fondamentale",
    "Résultats trimestriels",
    "Bilan détaillé",
    "Flux de trésorerie",
    "Résultats bancaires",
    "Cours quotidiens",
    "Dépôts NSE",
    "Actionnariat",
    "Actions sur capital",
    "Historique P/E",
    "Calendrier des résultats",
    "Marché à une date",
)

_ZEN_WORKER = """
import importlib
import json
import sys
from pathlib import Path

request = json.load(sys.stdin)
root = Path(request["root"])
sys.path.insert(0, str(root))
api = importlib.import_module("zen.research_api")
api.DB = Path(request["database"])
result = getattr(api, request["method"])(*request.get("args", []), **request.get("kwargs", {}))
print("ZEN_RESULT:" + json.dumps(result, ensure_ascii=False, default=str))
"""


class ZenIntegrationError(RuntimeError):
    """Raised when the local Zen repository or archive is unavailable."""


@dataclass(frozen=True)
class ZenArchive:
    root: Path
    database: Path
    tables: tuple[str, ...]
    coverage: dict[str, Any]


def connect_zen_repository(repository_path: str | Path) -> ZenArchive:
    """Inspect Zen's local DuckDB archive without importing or executing its code."""
    root = Path(repository_path).expanduser().resolve()
    api_file = root / "zen" / "research_api.py"
    database = root / "data" / "zen.duckdb"
    if not root.is_dir() or not api_file.is_file():
        raise ZenIntegrationError(
            "Choisissez le dossier racine du dépôt Zen cloné ; il doit contenir zen/research_api.py."
        )
    if not database.is_file():
        raise ZenIntegrationError(
            "L'archive data/zen.duckdb n'existe pas encore. Dans le dépôt Zen, installez ses dépendances "
            "puis exécutez `python -m jobs.rebuild_db` pour la reconstruire depuis les fichiers Parquet."
        )

    try:
        import duckdb
    except ImportError as exc:
        raise ZenIntegrationError(
            "Le connecteur Zen nécessite DuckDB. Réinstallez les dépendances du projet Finance."
        ) from exc

    try:
        connection = duckdb.connect(str(database), read_only=True)
        try:
            tables = tuple(
                row[0]
                for row in connection.execute(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'main' ORDER BY table_name"
                ).fetchall()
            )
            if "prices" not in tables:
                raise ZenIntegrationError("L'archive Zen ne contient pas la table de cours `prices`.")
            first, last, sessions, symbols = connection.execute(
                "SELECT min(date), max(date), count(DISTINCT date), count(DISTINCT symbol) FROM prices"
            ).fetchone()
        finally:
            connection.close()
    except ZenIntegrationError:
        raise
    except Exception as exc:
        raise ZenIntegrationError(f"Impossible de lire l'archive Zen en lecture seule : {exc}") from exc

    def _iso(value: Any) -> str | None:
        return value.isoformat() if value is not None else None

    coverage = {
        "premier_cours": _iso(first),
        "dernier_cours": _iso(last),
        "séances": int(sessions or 0),
        "sociétés": int(symbols or 0),
    }
    return ZenArchive(root, database, tables, coverage)


def _repository_python(root: Path) -> Path:
    candidates = (
        root / ".venv" / "bin" / "python",
        root / ".venv" / "Scripts" / "python.exe",
    )
    return next((candidate for candidate in candidates if candidate.is_file()), Path(sys.executable))


def query_zen_archive(
    archive: ZenArchive,
    query_type: str,
    symbol: str = "",
    as_of: Any = None,
    start: Any = None,
    end: Any = None,
    periods: int = 8,
    years: int = 5,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Run one Zen research query while keeping its own repository as the working directory."""
    if query_type not in ZEN_QUERY_TYPES:
        raise ZenIntegrationError("Type de recherche Zen inconnu.")
    ticker = (symbol or "").strip().upper()
    if query_type != "Marché à une date" and not ticker:
        raise ZenIntegrationError("Saisissez un symbole NSE, par exemple RELIANCE ou TCS.")

    def _date_text(value: Any) -> str | None:
        if value is None:
            return None
        return value.isoformat() if hasattr(value, "isoformat") else str(value)

    as_of_text = _date_text(as_of)
    start_text = _date_text(start)
    end_text = _date_text(end)
    count = max(1, min(int(periods), 20))
    years = max(1, min(int(years), 10))

    if query_type == "Synthèse fondamentale":
        method, args, kwargs = "fundamentals", [ticker, as_of_text], {}
    elif query_type == "Résultats trimestriels":
        method, args, kwargs = "quarterly_results", [ticker, as_of_text], {"quarters": count}
    elif query_type == "Bilan détaillé":
        method, args, kwargs = "balance_sheet", [ticker, as_of_text], {"periods": count}
    elif query_type == "Flux de trésorerie":
        method, args, kwargs = "cash_flow", [ticker, as_of_text], {"periods": count}
    elif query_type == "Résultats bancaires":
        method, args, kwargs = "bank_results", [ticker, as_of_text], {"quarters": count}
    elif query_type == "Cours quotidiens":
        method, args, kwargs = "price_history", [ticker, start_text, end_text], {}
    elif query_type == "Dépôts NSE":
        method, args, kwargs = "filings", [ticker], {"since": start_text, "until": end_text, "limit": 100}
    elif query_type == "Actionnariat":
        method, args, kwargs = "shareholding", [ticker, as_of_text], {"periods": count}
    elif query_type == "Actions sur capital":
        method, args, kwargs = "corporate_actions", [ticker, as_of_text], {}
    elif query_type == "Historique P/E":
        method, args, kwargs = "pe_history", [ticker, as_of_text], {"years": years}
    elif query_type == "Calendrier des résultats":
        method, args, kwargs = "upcoming_results", [ticker, as_of_text], {"days": 30}
    else:
        method, args, kwargs = "market_on", [as_of_text], {}

    request = {
        "root": str(archive.root),
        "database": str(archive.database),
        "method": method,
        "args": args,
        "kwargs": kwargs,
    }
    child_environment = {
        key: value for key, value in os.environ.items()
        if key in {"PATH", "SYSTEMROOT", "WINDIR", "TMP", "TEMP", "TMPDIR", "LANG", "LC_ALL"}
    }
    try:
        completed = subprocess.run(
            [str(_repository_python(archive.root)), "-c", _ZEN_WORKER],
            input=json.dumps(request, ensure_ascii=False),
            capture_output=True,
            text=True,
            cwd=archive.root,
            env=child_environment,
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ZenIntegrationError("La requête Zen a dépassé la limite de deux minutes.") from exc
    except OSError as exc:
        raise ZenIntegrationError(f"Impossible de démarrer l'environnement Python de Zen : {exc}") from exc

    if completed.returncode != 0:
        details = (completed.stderr or completed.stdout).strip()[-1200:]
        raise ZenIntegrationError(f"La requête Zen a échoué : {details or 'erreur sans détail'}")
    result_line = next(
        (line[len("ZEN_RESULT:"):] for line in reversed(completed.stdout.splitlines()) if line.startswith("ZEN_RESULT:")),
        None,
    )
    if result_line is None:
        raise ZenIntegrationError("L'API Zen n'a pas renvoyé de résultat lisible.")
    try:
        return json.loads(result_line)
    except json.JSONDecodeError as exc:
        raise ZenIntegrationError("Le résultat renvoyé par l'API Zen n'est pas un JSON valide.") from exc
