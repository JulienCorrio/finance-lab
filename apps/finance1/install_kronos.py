"""Install the optional Kronos source and inference dependencies locally."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
REPOSITORY_URL = "https://github.com/shiyu-coder/Kronos.git"
REPOSITORY_REVISION = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
VENDOR_ROOT = PROJECT_ROOT / "vendor"
KRONOS_ROOT = VENDOR_ROOT / "Kronos"


def _distribution_name(requirement_line: str) -> str | None:
    match = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement_line)
    if not match:
        return None
    return re.sub(r"[-_.]+", "-", match.group(1)).casefold()


def _logical_requirement_lines(lines: list[str]) -> list[str]:
    entries: list[str] = []
    pending: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        continues = stripped.endswith("\\")
        pending.append(stripped[:-1].rstrip() if continues else stripped)
        if not continues:
            entries.append(" ".join(pending))
            pending = []
    if pending:
        entries.append(" ".join(pending))
    return entries


def _locked_constraint_lines(lines: list[str]) -> list[str]:
    """Keep version pins from a compiled lock while omitting pip hash options."""
    constraints = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("--hash="):
            continue
        if stripped.endswith("\\"):
            stripped = stripped[:-1].rstrip()
        if stripped.startswith("-"):
            continue
        constraints.append(stripped)
    return constraints


def main() -> int:
    if sys.version_info < (3, 10):
        print("Kronos nécessite Python 3.10 ou plus récent. Relancez d'abord le projet avec Python 3.10+.")
        return 1
    git = shutil.which("git")
    if not git:
        print("Git est nécessaire pour récupérer Kronos. Installez Git, puis relancez ce script.")
        return 1
    VENDOR_ROOT.mkdir(exist_ok=True)
    if KRONOS_ROOT.exists() and not (KRONOS_ROOT / ".git").is_dir():
        print("Le dossier vendor/Kronos existe sans historique Git. Renommez-le avant de réinstaller Kronos.")
        return 1
    if not KRONOS_ROOT.exists():
        try:
            subprocess.run([git, "clone", "--filter=blob:none", REPOSITORY_URL, str(KRONOS_ROOT)], check=True)
        except subprocess.CalledProcessError as exc:
            print(f"Impossible de récupérer le dépôt Kronos : {exc}")
            return 1
    try:
        status = subprocess.run(
            [git, "-C", str(KRONOS_ROOT), "status", "--porcelain"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        empty_checkout = not any(item.name != ".git" for item in KRONOS_ROOT.iterdir())
        if status and not empty_checkout:
            print("Le dépôt vendor/Kronos contient des modifications locales. Enregistrez-les ou retirez-les avant de changer de version.")
            return 1
        subprocess.run([git, "-C", str(KRONOS_ROOT), "fetch", "--depth", "1", "origin", REPOSITORY_REVISION], check=True)
        checkout = [git, "-C", str(KRONOS_ROOT), "checkout", "--detach"]
        if empty_checkout and not any(item.name != ".git" for item in KRONOS_ROOT.iterdir()):
            checkout.append("--force")
        subprocess.run([*checkout, REPOSITORY_REVISION], check=True)
    except subprocess.CalledProcessError as exc:
        print(f"Impossible d'installer la révision Kronos épinglée ({REPOSITORY_REVISION}) : {exc}")
        return 1
    if not (KRONOS_ROOT / "model").is_dir():
        print("La révision Kronos épinglée ne contient pas le module model attendu.")
        return 1
    requirements = KRONOS_ROOT / "requirements.txt"
    if not requirements.is_file():
        print("Le fichier requirements.txt n'a pas été trouvé dans le dépôt Kronos récupéré.")
        return 1

    # Keep every project-locked dependency unchanged. Install only Kronos'
    # additional dependencies (notably PyTorch) from its pinned source.
    project_lock = PROJECT_ROOT.parents[1] / "requirements.lock"
    if not project_lock.is_file():
        project_lock = PROJECT_ROOT / "requirements-lock.txt"
    if not project_lock.is_file():
        project_lock = PROJECT_ROOT / "requirements.txt"
    locked_names = {
        name
        for line in project_lock.read_text(encoding="utf-8").splitlines()
        if (name := _distribution_name(line)) is not None
    }
    kronos_lines = _logical_requirement_lines(requirements.read_text(encoding="utf-8").splitlines())
    additional_lines = [
        line for line in kronos_lines
        if line.startswith("-") or _distribution_name(line) not in locked_names
    ]
    try:
        if additional_lines:
            with tempfile.TemporaryDirectory(prefix="kronos-install-") as temporary_directory:
                temporary_root = Path(temporary_directory)
                compatible_requirements = temporary_root / "requirements.txt"
                compatible_constraints = temporary_root / "constraints.txt"
                compatible_requirements.write_text("\n".join(additional_lines) + "\n", encoding="utf-8")
                compatible_constraints.write_text(
                    "\n".join(_locked_constraint_lines(project_lock.read_text(encoding="utf-8").splitlines())) + "\n",
                    encoding="utf-8",
                )
                subprocess.run(
                    [
                        sys.executable, "-m", "pip", "install", "-r", str(compatible_requirements),
                        "-c", str(compatible_constraints),
                    ],
                    check=True,
                )
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    except subprocess.CalledProcessError as exc:
        print(
            "Installation de Kronos ou vérification des dépendances impossible. "
            "pip check a détecté une incompatibilité ou pip n'a pas pu installer les dépendances."
        )
        return 1

    print(
        f"Kronos est installé à la révision {REPOSITORY_REVISION}. "
        "Les versions du modèle et du tokenizer sont épinglées dans l'application."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
