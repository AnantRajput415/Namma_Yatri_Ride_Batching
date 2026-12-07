#!/usr/bin/env bash
# Every step after OSRM for one day: greedy replays -> offline and online MILPs -> comparison.csv; with EXTRAS=1
# also the opt-in and proximity-ring analyses. Needs candidates_osrm.parquet, rides.parquet and solo.parquet in
# the work folder (made by run_day.sh); no OSRM.
#
#   ./solve_day.sh ../work/2025-08-01
#   SOLVER=highs ./solve_day.sh ../work/2025-08-01                      (no Gurobi licence)
#   EXTRAS=1 SOLVER_THREADS=8 ./solve_day.sh ../work/2025-08-01
set -euo pipefail
WORK="$(realpath "$1")"
cd "$(dirname "$0")"
PY="${PY:-$( [ -x ../.venv/bin/python ] && echo ../.venv/bin/python || echo python3 )}"
S=(--solver "${SOLVER:-gurobi}" --threads "${SOLVER_THREADS:-0}")

$PY greedy.py --work "$WORK"
$PY solve_milp.py --work "$WORK" --mode offline --obj vkt "${S[@]}"
[ "${SKIP_OPT_COUNT:-0}" = 1 ] || $PY solve_milp.py --work "$WORK" --mode offline --obj count "${S[@]}"
for obj in vkt count; do
  for d in 15 30 60; do $PY solve_milp.py --work "$WORK" --mode online --delta "$d" --obj "$obj" "${S[@]}"; done
done
$PY evaluate.py --work "$WORK"
if [ "${EXTRAS:-0}" = 1 ]; then
  $PY optin.py --work "$WORK" "${S[@]}"
  $PY ring_check.py --work "$WORK" --opt "${S[@]}"
fi
