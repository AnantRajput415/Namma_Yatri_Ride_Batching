#!/usr/bin/env bash
# Re-run every step after OSRM (solve_day.sh) on days that already went through prep -> candidates -> OSRM, e.g.
# with another solver. The old day folders are only read: their inputs are symlinked into a new work root and
# every output is written there. No OSRM needed.
#
#   ./rerun_solvers.sh <old work root> <new work root> [day ...]      (no days given = every 20*/ folder)
#   JOBS=4 SOLVER_THREADS=8 EXTRAS=1 nice -n 10 ./rerun_solvers.sh ../work ../work_gurobi
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-$( [ -x ../.venv/bin/python ] && echo ../.venv/bin/python || echo python3 )}"
SRC="$(realpath "$1")"; OUT="$(realpath -m "$2")"; shift 2
if [ $# -gt 0 ]; then DAYS=("$@"); else mapfile -t DAYS < <(cd "$SRC" && ls -d 20*/ | tr -d /); fi
JOBS="${JOBS:-1}"
[ "$SRC" != "$OUT" ] || { echo "new work root must differ from the old one"; exit 1; }
mkdir -p "$OUT"
INPUTS=(candidates_osrm.parquet rides.parquet solo.parquet candidates_report.json osrm_report.json prep_report.json)

finished() { [ -f "$1/comparison.csv" ] && { [ "${EXTRAS:-0}" != 1 ] || [ -f "$1/ring_check.csv" ]; }; }

run_one() {
  local d="$1" s="$SRC/$1" o="$OUT/$1" f
  if finished "$o"; then echo "[$d] already done, skipping"; return 0; fi
  for f in candidates_osrm.parquet rides.parquet solo.parquet; do
    if [ ! -f "$s/$f" ]; then echo "[$d] FAILED - $s/$f missing"; return 0; fi
  done
  mkdir -p "$o"
  for f in "${INPUTS[@]}"; do
    if [ -f "$s/$f" ]; then ln -sfn "$s/$f" "$o/$f"; fi
  done
  echo "[$d] start $(date '+%F %T')"
  if ./solve_day.sh "$o" > "$o/run.log" 2>&1; then echo "[$d] done  $(date '+%F %T')"; else echo "[$d] FAILED - see $o/run.log"; fi
}

for d in "${DAYS[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n || true; done
  run_one "$d" &
done
wait
$PY week_summary.py --work "$OUT"
