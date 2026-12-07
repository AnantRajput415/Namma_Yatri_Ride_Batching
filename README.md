# Ride pooling: greedy vs. optimal matching (MILP)

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

M.Tech capstone project at IISc (CiSTUP), Bengaluru. **How many ride-hailing trips could share a vehicle en route,
and how close does a simple greedy matcher come to the best possible matching?**

En-route pooling: a rider B who is waiting for a vehicle is matched with a nearby vehicle that already carries a rider
A going the same way, if neither rider's trip becomes more than 30% longer. This repository replays the team's greedy
matcher on two weeks of real city-wide trips and compares it with mixed-integer programs (MILPs) solved with
**Gurobi** on exactly the same candidate pairs, so any gap comes from the decision rule, not from different inputs.

**Data.** The trip data was provided for this capstone by Namma Yatri and is confidential. This repository contains
no trip data and no ride-level output, and the results below are given as percentages only. This is a student
project; it is not affiliated with or endorsed by Namma Yatri.

## Results

Two weeks of trips, every rider assumed willing to pool:

| method | rides pooled | km saved, share of all solo km | share of the best possible km saving |
|---|---|---|---|
| greedy, as in the team's matcher (`g0`) | 81.1% | 14.5% | 57.1% |
| online MILP, most pairs, re-solved every 30 s (`rh30_count`) | 83.3% | 13.8% | 54.3% |
| online MILP, most km saved, re-solved every 30 s (`rh30_vkt`) | 79.6% | 16.3% | 64.2% |
| offline MILP with hindsight, most pairs (`opt_count`) | 92.6% | 10.4% | 40.9% |
| offline MILP with hindsight, most km saved (`opt_vkt`) | 76.3% | 25.4% | 100% |

* **A data-handling bug, found first.** Each day arrives as many part files, each a random slice of the day's rides.
  The team's notebook swept them one file at a time, which hid about 95% of the candidate partners. Merging the files
  raised pooled rides from 28% to 81% on the same day.
* The greedy pools 81.1% of rides (87.5% of the 92.6% maximum) but realises only 57% of the km savings that the same
  candidate pairs allow.
* Re-optimising every 30 s with the same information helps: with km weights it saves 12.4% more km than the greedy;
  with pair weights it pools 2.3 points more rides, closing a fifth of the gap to the maximum.
* Opt-in matters more than the algorithm: with 20% of riders willing to pool, the greedy pools 54.8% of them and saves
  1.9% of all solo km (the optimum: 2.9%).

**Solver.** Each offline day is one maximum-weight matching on a general graph, written as a MILP with hundreds of
thousands of binary variables. Gurobi 13 solves every day to proven optimality (MIP gap 0), in under 2 minutes for
km and under 20 minutes for pairs. Without a Gurobi licence, `--solver highs` uses HiGHS (through SciPy) with rolling
time windows on large days, within about 0.7% of the optimum.

## How it works

One day at a time ([`pipeline/README.md`](pipeline/README.md) has the model):

1. `prep_day.py`: merge all part files of the day, clean GPS pings, thin them to one per 15 s, build the ride table.
2. `candidates.py`: sweep-line over time. At each 15-s retry of a waiting ride B, the candidate hosts are rides A
   within 2 H3 rings (resolution 9) of B's pickup, heading within 90°, with path similarity > 0.01.
3. `osrm_eval.py`: one 4×4 OSRM distance table per candidate; feasible if both detours are ≤ 30% in either stop order.
4. `greedy.py`: the team's greedy (`g0`: best-similarity host only) and three variants.
5. `solve_milp.py`: maximum-weight matching (each ride in at most one pair) with Gurobi, offline with hindsight and
   online every 15/30/60 s, for two objectives: km saved and number of pairs.
6. `evaluate.py` writes the day's `comparison.csv`; `summarize.py` builds the summary tables.

Steps 4–6 are `solve_day.sh`; `optin.py` (share of riders willing to pool) and `ring_check.py` (proximity ring)
reuse the same outputs. On a shared 224-thread server, 7 days in parallel take about 2.5 h from raw data (OSRM is
the slow step); re-solving 14 days from the stored candidates takes under an hour.

## Repository layout

```
├── pipeline/       the steps above; run_day.sh (one day), run_week.sh (many days), solve_day.sh (steps after OSRM),
│                   rerun_solvers.sh (re-solve finished days), summarize.py (summary tables)
├── osrm/           start/stop scripts for the routing server and get_map.sh for the Bengaluru map
├── tests/          unit tests on small synthetic graphs (no data or licence needed)
├── setup.sh        one-time Python environment (.venv) with requirements.txt
└── requirements.txt
```

## Running it

**Environment** (Python ≥ 3.12):

```bash
./setup.sh                    # .venv with requirements.txt: OSRM v26.10 (osrm-bindings), Gurobi (gurobipy), ...
source .venv/bin/activate
```

**Solver licence.** Real days need a full Gurobi licence, e.g. a free
[academic licence](https://www.gurobi.com/academia/academic-program-and-licenses/):
`export GRB_LICENSE_FILE=/path/to/gurobi.lic`. Without one, add `SOLVER=highs` to the commands below (or
`--solver highs` to the Python scripts).

**Input data (not included).** One folder per day, `data/raw/<day>/part-*.parquet`, holding *all* part files of that
day; a partial day silently lowers pooling. The files hold GPS pings (ride id, UTC timestamp, latitude, longitude,
ride status) and each ride's trip start and end; `PING_COLS` and `RIDE_COLS` in `pipeline/prep_day.py` list the
columns.

**Road network** ([`osrm/README.md`](osrm/README.md)):

```bash
osrm/get_map.sh                         # needs osmium-tool
PORT=5055 THREADS=16 osrm/start.sh      # builds the routing files on first start (~2 min)
export OSRM_URL=http://127.0.0.1:5055
```

**Run:**

```bash
cd pipeline
./run_day.sh "../data/raw/<day>/*.parquet" ../work/<day>               # one day, ~4 GB RAM
JOBS=3 PROCS=32 EXTRAS=1 ./run_week.sh ../data/raw ../work             # every day folder, + opt-in and ring
python summarize.py --work ../work --out ../results                    # summary tables
JOBS=7 EXTRAS=1 ./rerun_solvers.sh ../work ../work_new                 # re-solve finished days (no OSRM)
```

A stopped run can be started again: a day with `comparison.csv` is skipped and the OSRM step resumes where it stopped.

| setting | meaning | on a shared 224-thread server |
|---|---|---|
| `THREADS` | OSRM server threads (`osrm/start.sh`) | 32 |
| `JOBS` | days processed in parallel | 3 with OSRM, 7 for re-solves |
| `PROCS` | OSRM client processes per day | 32 (so `JOBS × PROCS` ≈ 100) |
| `SOLVER`, `SOLVER_THREADS` | `gurobi` (default) or `highs`; threads per offline MILP | `gurobi`, 8 |
| `EXTRAS=1` | also run `optin.py` and `ring_check.py` | optional |
| `SKIP_OPT_COUNT=1` | skip the most-pairs offline MILP (the slowest MILP) | optional |

**Tests** need neither data nor a licence (gurobipy's bundled licence covers their small models):

```bash
pip install pytest && pytest tests
```

## Assumptions and limitations

* Every completed ride counts as willing to pool; the opt-in analysis relaxes this.
* Two riders per vehicle at most.
* km saved leaves out the drive B's own driver would have made to the pickup, so it is conservative.
* The offline MILPs use hindsight: they are upper bounds, not policies. The online MILPs are the realistic comparison.
* The retry is effectively ~26 s rather than 15 s (15-s thinning interacts with a `<=` in the retry check); kept
  as is, because it is how the greedy behaves.
* About 11% of the greedy's pairs save negative km.

## Credits

Capstone team: Yakshith Maddineni, Vidhi Sonkar, Anant Rajput, Rahul Dev Sharma and Ashish Kumar Verma (M.Tech,
IISc), supervised by Prof. Vijay Kovvali, Centre for infrastructure, Sustainable Transportation and Urban Planning
(CiSTUP), IISc. The greedy matcher follows the team's NY Pool design (notebook v2.18, not included here); the pipeline,
the MILPs and the opt-in analysis in this repository are by Anant Rajput. Map data © OpenStreetMap contributors
(ODbL).
