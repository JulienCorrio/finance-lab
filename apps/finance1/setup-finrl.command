#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

FINRL_SOURCE="${FINRL_REPOSITORY_PATH:-$HOME/Finance/FinRL}"
FINRL_ENV="${FINRL_PYTHON:-$PWD/.venv-finrl/bin/python}"
export MPLCONFIGDIR="$PWD/.cache/matplotlib-finrl"
mkdir -p "$MPLCONFIGDIR"

if [[ ! -f "$FINRL_SOURCE/finrl/agents/stablebaselines3/models.py" ]]; then
  printf 'Dépôt FinRL introuvable : %s\n' "$FINRL_SOURCE"
  printf 'Définissez FINRL_REPOSITORY_PATH vers la copie locale de FinRL.\n'
  exit 1
fi

if [[ ! -x "$FINRL_ENV" ]]; then
  if [[ -x ../../.venv/bin/python ]]; then
    ../../.venv/bin/python -m venv .venv-finrl
  elif [[ -x .venv/bin/python ]]; then
    .venv/bin/python -m venv .venv-finrl
  else
    printf 'Préparez d’abord l’environnement Finance 1 avec start-mac.command.\n'
    exit 1
  fi
  FINRL_ENV="$PWD/.venv-finrl/bin/python"
fi

check_finrl() {
  FINRL_REPOSITORY_PATH="$FINRL_SOURCE" "$FINRL_ENV" -c \
    'import sys,types; from pathlib import Path; root=Path(sys.argv[1]).resolve(); sys.path.insert(0,str(root)); pkg=types.ModuleType("finrl"); pkg.__path__=[str(root/"finrl")]; pkg.__file__=str(root/"finrl"/"__init__.py"); sys.modules["finrl"]=pkg; from finrl.agents.stablebaselines3.models import DRLAgent; import torch, gymnasium, stable_baselines3, stockstats; print("FinRL prêt :", torch.__version__, stable_baselines3.__version__)' \
    "$FINRL_SOURCE"
}

if ! check_finrl; then
  printf 'Installation de l’environnement de recherche FinRL isolé…\n'
  "$FINRL_ENV" -m pip install --disable-pip-version-check --cache-dir .cache/pip-finrl \
    'numpy>=1.24,<2' 'pandas>=2.0,<3' 'matplotlib>=3.8,<4' \
    'scikit-learn>=1.3,<2' 'yfinance>=0.2,<1' 'stockstats>=0.6,<1' \
    'gymnasium>=0.29,<1' 'torch>=2.3,<3' \
    'stable-baselines3>=2.4,<3' 'sb3-contrib>=2.4,<3'
  check_finrl
fi
