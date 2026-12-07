#!/usr/bin/env bash
# Full pipeline for one day: prep -> candidates -> OSRM -> solve_day.sh (greedy replays, MILPs, comparison).
# Needs an OSRM server with the Bangalore map at $OSRM_URL (start one with ../osrm/start.sh).
#
#   ./run_day.sh "../data/raw/2025-08-01/*.parquet" ../work/2025-08-01
#   OSRM_URL=http://127.0.0.1:5055 PROCS=48 ./run_day.sh "/data/2025-08-01/*.parquet" /work/2025-08-01
set -euo pipefail
IN="$1"; case "$IN" in /*) ;; *) IN="$PWD/$IN" ;; esac
WORK="$(realpath -m "$2")"
cd "$(dirname "$0")"
PY="${PY:-$( [ -x ../.venv/bin/python ] && echo ../.venv/bin/python || echo python3 )}"
export OSRM_URL="${OSRM_URL:-http://127.0.0.1:5000}"
PROCS="${PROCS:-12}"

curl -sf -m 5 "$OSRM_URL/route/v1/driving/77.59,12.97;77.62,12.93?overview=false" >/dev/null \
  || { echo "OSRM is not answering at $OSRM_URL"; exit 1; }

$PY prep_day.py --inputs "$IN" --out "$WORK"
$PY candidates.py --work "$WORK"
$PY osrm_eval.py --work "$WORK" --procs "$PROCS"
./solve_day.sh "$WORK"
