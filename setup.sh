#!/usr/bin/env bash
# One-time setup: Python venv with the pipeline packages and OSRM (pip wheel, no root or docker).
#   ./setup.sh                      (uses python3.12, or set PYTHON=/path/to/python3.12)
set -euo pipefail
cd "$(dirname "$0")"
# write nothing outside this folder: pip cache and temp files stay here
export PIP_CACHE_DIR="$PWD/.pip-cache" TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR"
PYTHON="${PYTHON:-$(command -v python3.12 || command -v python3)}"
"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 12), "needs Python >= 3.12 (osrm-bindings wheel)"'
"$PYTHON" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt
.venv/bin/python -c "import osrm, h3, pandas, scipy, gurobipy; print('setup ok:', 'pandas', pandas.__version__, '| h3', h3.__version__, '| gurobipy', gurobipy.__version__)"
rm -rf "$TMPDIR" .pip-cache
