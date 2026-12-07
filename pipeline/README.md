# NY Pool: greedy vs MILP

Compares the team's NY Pool greedy matcher (notebook v2.18, not included here) with optimal matchings (MILP) on
the same candidate pairs, so any gap comes from the decision rule, not from different inputs.

## Model

For every pair of host ride `a` (on trip) and waiting ride `b` (driver on the way to pickup) that
passes the notebook's filters at one of b's 15-s tries (host within 2 H3 rings of b's pickup,
direction < 90°, path similarity > 0.01, both detours ≤ 30% by OSRM):

    max  Σ w_ab · x_ab                 w = km saved (directA + directB − pooled path)  or 1
    s.t. Σ_{pairs touching r} x ≤ 1    for every ride r      (2 riders per vehicle)
         x_ab ∈ {0,1}

This is a maximum-weight matching on a general (non-bipartite) graph, solved as a MILP with **Gurobi**
(`gurobipy`). Each offline day is one MILP with hundreds of thousands of binary variables, solved to proven
optimality (MIP gap 0) in under 2 minutes for km and under 20 minutes for pairs. `--solver highs` switches to
HiGHS through SciPy, which needs no licence; it then splits offline days above 300,000 edges into rolling
120-minute windows (within ~0.6% of the optimum, as in the first 14-day run).

Methods compared (`evaluate.py`):

| name | what it is |
|---|---|
| `g0` | notebook greedy: best-similarity host only, notebook detour rule |
| `g0b` | same, but either stop order (ABAB/ABBA) may pass |
| `gfirst`, `gvkt` | check hosts until one passes / pick the host saving most km |
| `rh15/30/60_count` | online MILP: every 15/30/60 s, the most pairs among the pairs seen in that batch |
| `rh15/30/60_vkt` | online MILP: every 15/30/60 s, the most km saved among the pairs seen in that batch |
| `opt_count`, `opt_vkt` | offline MILP with hindsight: the most pairs / the most km saved (upper bounds) |

## Run

Needs an OSRM server with the Bangalore map at `$OSRM_URL` (default `http://127.0.0.1:5000`; `../osrm/start.sh`
starts one), the packages of `../requirements.txt` (`../setup.sh` puts them in `../.venv`, which the scripts use)
and a Gurobi licence (`export GRB_LICENSE_FILE=/path/to/gurobi.lic`), or `SOLVER=highs`.

    ./run_day.sh "../data/raw/2025-08-01/*.parquet" ../work/2025-08-01
    JOBS=3 ./run_week.sh ../data/raw ../work                     # every day folder, n days in parallel
    EXTRAS=1 ./solve_day.sh ../work/2025-08-01                   # every step after OSRM, + opt-in and ring
    JOBS=7 EXTRAS=1 ./rerun_solvers.sh ../work ../work_new       # re-solve finished days into a new work root
    python summarize.py --work ../work --out ../results           # summary tables

Steps (each also runs on its own): `prep_day.py` (clean, merge part files, 15-s thinning, ride
table) → `candidates.py` (sweep-line, all candidates) → `osrm_eval.py` (one 4×4 OSRM table per
candidate, parallel, resumable) → `solve_day.sh`: `greedy.py` → `solve_milp.py` (2 offline + 6 online)
→ `evaluate.py` (writes `comparison.csv`). `week_summary.py` combines days; `summarize.py` writes every
summary table. Extra analyses: `optin.py` (share of riders willing to pool), `ring_check.py` (proximity
ring 0/1/2), `check_oracle.py` (table vs the notebook's route check), `per_file_check.py` (notebook's
file-by-file sweep).

Settings read from the environment: `SOLVER` (gurobi/highs), `SOLVER_THREADS` (offline MILP threads,
0 = solver default), `EXTRAS=1` (opt-in and ring), `SKIP_OPT_COUNT=1`, `JOBS`, `PROCS` (OSRM clients per day).


## Data notes

- Timestamps are UTC; IST = UTC + 5:30. A day folder runs 05:30–05:30 IST.
- Each part file holds a random slice of the whole day's rides (each ride in exactly one file), so
  all part files of a day are merged before the sweep. The notebook swept file by file, which is why
  it reported ~25% pooled instead of ~80%.
- A day folder must contain all its part files; a partial folder means fewer active rides, so fewer
  pooling partners.
- All completed rides are treated as willing to pool, as in the notebook (`optin.py` relaxes this).
