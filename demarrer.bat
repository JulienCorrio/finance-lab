@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv
  if errorlevel 1 py -3.12 -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
  echo Installez Python 3.11 ou 3.12, puis relancez Finance Lab.
  exit /b 1
)
".venv\Scripts\python.exe" -c "from pathlib import Path; import hashlib, sys; marker = Path('.venv/finance-lab.lock'); digest = hashlib.sha256(Path('requirements.lock').read_bytes()).hexdigest(); sys.exit(0 if marker.is_file() and marker.read_text() == digest else 1)"
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install --require-hashes -r requirements.lock
  if errorlevel 1 exit /b 1
  ".venv\Scripts\python.exe" -c "from pathlib import Path; import hashlib; Path('.venv/finance-lab.lock').write_text(hashlib.sha256(Path('requirements.lock').read_bytes()).hexdigest())"
)
".venv\Scripts\python.exe" lancer.py %*
