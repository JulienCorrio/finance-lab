#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
    for candidate in python3.11 python3.12 python3; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] not in {(3, 11), (3, 12)})'; then
            "$candidate" -m venv .venv
            break
        fi
    done
fi

if [[ ! -x .venv/bin/python ]]; then
    echo "Installez Python 3.11 ou 3.12, puis relancez Finance Lab."
    exit 1
fi

if ! .venv/bin/python -c 'from pathlib import Path; import hashlib, sys; marker = Path(".venv/finance-lab.lock"); digest = hashlib.sha256(Path("requirements.lock").read_bytes()).hexdigest(); sys.exit(0 if marker.is_file() and marker.read_text() == digest else 1)'; then
    .venv/bin/python -m pip install --require-hashes -r requirements.lock
    .venv/bin/python -c 'from pathlib import Path; import hashlib; Path(".venv/finance-lab.lock").write_text(hashlib.sha256(Path("requirements.lock").read_bytes()).hexdigest())'
fi

exec .venv/bin/python lancer.py "$@"
