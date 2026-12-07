#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv est requis pour préparer le worker Python 3.12 de Finance Toolkit."
  echo "Installez uv puis relancez ce fichier. L'application principale utilise déjà son environnement .venv."
  read -r -n 1 -p "Appuyez sur une touche pour fermer."
  printf '\n'
  exit 1
fi

finance_repo=${FINANCE_TOOLKIT_PATH:-"$HOME/Finance"}
if [[ ! -d "$finance_repo/src/finance" ]]; then
  echo "Dépôt Finance Toolkit introuvable : $finance_repo/src/finance"
  echo "Définissez FINANCE_TOOLKIT_PATH avec la racine du clone, puis relancez."
  read -r -n 1 -p "Appuyez sur une touche pour fermer."
  printf '\n'
  exit 1
fi

mkdir -p .runtime/python .cache/uv
export UV_PYTHON_INSTALL_DIR="$PWD/.runtime/python"
export UV_CACHE_DIR="$PWD/.cache/uv"
uv python install 3.12
python_path=$(uv python find --managed-python --resolve-links 3.12)
uv venv --python "$python_path" .venv-finance-toolkit
uv pip install --python .venv-finance-toolkit/bin/python --cache-dir .cache/uv "numpy>=2.0,<3" "pandas>=2.2,<4"
echo "Finance Toolkit est prêt. Relancez start-mac.command pour ouvrir la plateforme."
read -r -n 1 -p "Appuyez sur une touche pour fermer."
printf '\n'
