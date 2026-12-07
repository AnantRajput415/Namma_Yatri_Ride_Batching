#!/usr/bin/env bash
# Run run_day.sh for every day folder (each day independent), skip days already finished, then
# combine everything into one week table.
#
#   ./run_week.sh <data root> <work root> [day ...]      (no days given = every folder in <data root>)
#   JOBS=3 PROCS=32 ./run_week.sh /path/to/days /path/to/work
#
# JOBS = days run in parallel (default 1). Total OSRM client processes = JOBS x PROCS. SOLVER, SOLVER_THREADS
# and EXTRAS are passed on to solve_day.sh.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-$( [ -x ../.venv/bin/python ] && echo ../.venv/bin/python || echo python3 )}"
DATA="$(realpath "$1")"; WORK="$(realpath -m "$2")"; shift 2
if [ $# -gt 0 ]; then DAYS=("$@"); else mapfile -t DAYS < <(ls "$DATA"); fi
JOBS="${JOBS:-1}"
mkdir -p "$WORK"

run_one() {
  local d="$1"
  if [ -f "$WORK/$d/comparison.csv" ]; then echo "[$d] already done, skipping"; return 0; fi
  mkdir -p "$WORK/$d"
  echo "[$d] start $(date '+%F %T')"
  if ./run_day.sh "$DATA/$d/*.parquet" "$WORK/$d" > "$WORK/$d/run.log" 2>&1; then
    echo "[$d] done  $(date '+%F %T')"
  else
    echo "[$d] FAILED - see $WORK/$d/run.log"
  fi
}

for d in "${DAYS[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n || true; done
  run_one "$d" &
done
wait
$PY week_summary.py --work "$WORK"
