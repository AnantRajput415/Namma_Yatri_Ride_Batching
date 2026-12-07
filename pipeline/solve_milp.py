"""Pairwise pooling MILP (max-weight matching) over the shared candidate set.

    x_ab in {0,1} for every feasible (host a, waiting ride b) pair
    max  sum_ab w_ab x_ab          w = km saved (--obj vkt) or 1 (--obj count)
    s.t. sum_{pairs touching r} x <= 1   for every ride r   (at most 2 riders per vehicle)

  --mode offline   hindsight optimum over the whole day, plus the LP relaxation as an upper bound
  --mode online    every --delta seconds, match the pairs revealed in the last delta seconds among
                   rides still unpooled and still available (a realistic batch dispatcher)

Solvers: Gurobi through gurobipy (default; needs a licence, e.g. GRB_LICENSE_FILE=/path/gurobi.lic) solves
each offline day as one MILP. --solver highs uses HiGHS through SciPy and needs no licence; it splits
offline days above 300,000 edges into rolling 120-min windows, which stay within ~0.6% of the optimum.

    python solve_milp.py --work ../work/pilot --mode offline --obj vkt
    python solve_milp.py --work ../work/pilot --mode online --delta 30 --obj count
    python solve_milp.py --work ../work/pilot --mode offline --solver highs
"""
import argparse
import json
import os
import time
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from common import SCORE_COLS, as_pairs, score

SOLVERS = ("gurobi", "highs")
MIP_GAP = {"gurobi": 0.0, "highs": 1e-5}   # relative optimality gap: Gurobi proves optimality
TIME_LIMIT_S = {"offline": 3600, "online": 600}
MONOLITHIC_MAX_EDGES = {"gurobi": 50_000_000, "highs": 300_000}
WIN_MIN, STEP_MIN = 120, 90     # rolling windows for offline days too large to solve at once


class Solve(NamedTuple):
    x: np.ndarray | None        # chosen pairs (bool); None for an LP
    objective: float
    bound: float                # best upper bound the solver proved (the objective itself for an LP)
    status: str                 # "optimal", "time_limit", ...
    seconds: float


def incidence(pairs):
    nodes, inv = np.unique(pairs, return_inverse=True)
    inv = inv.reshape(-1, 2)
    m = len(pairs)
    A = csr_matrix((np.ones(2 * m), (inv.ravel(), np.repeat(np.arange(m), 2))), shape=(len(nodes), m))
    return A


# ─── Gurobi ──────────────────────────────────────────────────────
_GRB_ENV = None
_GRB_STATUS = {2: "optimal", 3: "infeasible", 5: "unbounded", 7: "iteration_limit", 9: "time_limit",
               11: "interrupted", 13: "suboptimal"}


def _gurobi_env():
    """One environment per process, so a WLS licence opens a single session for all solves."""
    global _GRB_ENV
    if _GRB_ENV is None:
        import gurobipy as gp
        _GRB_ENV = gp.Env(empty=True)
        _GRB_ENV.setParam("OutputFlag", 0)
        _GRB_ENV.start()
    return _GRB_ENV


def _gurobi(A, w, integral, time_limit, threads):
    import gurobipy as gp
    from gurobipy import GRB
    with gp.Model(env=_gurobi_env()) as m:
        m.Params.TimeLimit = time_limit
        m.Params.Threads = threads
        m.Params.MIPGap = MIP_GAP["gurobi"]
        x = m.addMVar(A.shape[1], lb=0.0, ub=1.0, vtype=GRB.BINARY if integral else GRB.CONTINUOUS)
        m.addMConstr(A, x, GRB.LESS_EQUAL, np.ones(A.shape[0]))
        m.setObjective(w @ x, GRB.MAXIMIZE)
        m.optimize()
        status = _GRB_STATUS.get(m.Status, f"gurobi_status_{m.Status}")
        if not integral:
            obj = m.ObjVal if m.Status == GRB.OPTIMAL else np.nan
            return None, obj, obj, status
        chosen = x.X > 0.5 if m.SolCount else np.zeros(A.shape[1], bool)
        return chosen, None, m.ObjBound, status


# ─── HiGHS (SciPy) ───────────────────────────────────────────────
_MILP_STATUS = {0: "optimal", 1: "time_limit", 2: "infeasible", 3: "unbounded"}
_LP_STATUS = {0: "optimal", 1: "iteration_limit", 2: "infeasible", 3: "unbounded"}


def _highs(A, w, integral, time_limit):
    from scipy.optimize import Bounds, LinearConstraint, linprog, milp
    if integral:
        res = milp(c=-w, constraints=LinearConstraint(A, -np.inf, 1), bounds=Bounds(0, 1),
                   integrality=np.ones(len(w)), options={"time_limit": time_limit, "mip_rel_gap": MIP_GAP["highs"]})
        x = np.round(res.x).astype(bool) if res.x is not None else np.zeros(len(w), bool)
        bound = -res.mip_dual_bound if getattr(res, "mip_dual_bound", None) is not None else np.nan
        return x, None, bound, _MILP_STATUS.get(res.status, f"highs_status_{res.status}")
    res = linprog(-w, A_ub=A, b_ub=np.ones(A.shape[0]), bounds=(0, 1), method="highs-ipm",
                  options={"time_limit": time_limit})
    obj = float(-res.fun) if res.fun is not None else np.nan
    return None, obj, obj, _LP_STATUS.get(res.status, f"highs_status_{res.status}")


def solve_matching(pairs, w, integral=True, solver="gurobi", time_limit=600, threads=0):
    """Max-weight matching on the pairs (rows of ride ids) with weights w. threads=0: solver default."""
    if len(pairs) == 0:
        return Solve(np.zeros(0, bool) if integral else None, 0.0, 0.0, "optimal", 0.0)
    A = incidence(pairs)
    t0 = time.time()
    if solver == "gurobi":
        x, obj, bound, status = _gurobi(A, w, integral, time_limit, threads)
    elif solver == "highs":
        x, obj, bound, status = _highs(A, w, integral, time_limit)
    else:
        raise ValueError(f"unknown solver {solver!r}")
    seconds = time.time() - t0
    if x is not None:
        assert (A @ x.astype(float) <= 1).all(), "a ride was matched twice"
        obj = float(w[x].sum())
    return Solve(x, float(obj), float(bound), status, seconds)


def solver_version(solver):
    if solver == "gurobi":
        import gurobipy as gp
        return "Gurobi " + ".".join(map(str, gp.gurobi.version()))
    import scipy
    return f"HiGHS (SciPy {scipy.__version__})"


def weights(sc, obj):
    return sc.vkt_saved_m.to_numpy() / 1000.0 if obj == "vkt" else np.ones(len(sc))


def gap_pct(bound, value):
    """(bound - value) / bound in %; rounding noise around a proven optimum prints as 0, not -0."""
    return round((bound - value) / bound * 100, 4) + 0.0 if bound and np.isfinite(bound) else None


def offline(sc, obj, rep, solver="gurobi", threads=0):
    w_all = weights(sc, obj)
    sc = sc.assign(w=w_all)
    if obj == "vkt":
        sc = sc[sc.w > 0]
    best = sc.sort_values("w", ascending=False, kind="stable").drop_duplicates(["a", "b"]).reset_index(drop=True)
    pairs, w, t = best[["a", "b"]].to_numpy(), best.w.to_numpy(), best.t.to_numpy()
    rep["edges"] = len(best)
    limit = TIME_LIMIT_S["offline"]
    lp = solve_matching(pairs, w, integral=False, solver=solver, time_limit=limit, threads=threads)
    rep.update(lp_bound=lp.objective, lp_status=lp.status, lp_seconds=round(lp.seconds, 1))
    if len(best) <= MONOLITHIC_MAX_EDGES[solver]:
        s = solve_matching(pairs, w, solver=solver, time_limit=limit, threads=threads)
        rep.update(solve="monolithic", milp_status=s.status, milp_seconds=round(s.seconds, 1), milp_bound=s.bound)
        chosen = np.flatnonzero(s.x)
    else:
        used, chosen, start, worst, statuses = set(), [], t.min(), 0.0, set()
        win, step = WIN_MIN * 60e9, STEP_MIN * 60e9
        while start <= t.max():
            sel = np.flatnonzero((t >= start) & (t < start + win))
            sel = [k for k in sel if pairs[k, 0] not in used and pairs[k, 1] not in used]
            if sel:
                sel = np.array(sel)
                s = solve_matching(pairs[sel], w[sel], solver=solver, time_limit=TIME_LIMIT_S["online"],
                                   threads=threads)
                worst = max(worst, s.seconds)
                statuses.add(s.status)
                for k in sel[s.x & (t[sel] < start + step)]:
                    chosen.append(k); used.update(pairs[k])
            start += step
        rep.update(solve=f"rolling {WIN_MIN}/{STEP_MIN} min", slowest_window_s=round(worst, 1),
                   milp_status=",".join(sorted(statuses)))
        chosen = np.array(chosen, dtype=np.int64)
    out = best.iloc[chosen]
    rep["objective"] = float(out.w.sum())
    rep["gap_to_lp_bound_pct"] = gap_pct(rep["lp_bound"], rep["objective"])
    if "milp_bound" in rep:
        rep["gap_to_milp_bound_pct"] = gap_pct(rep["milp_bound"], rep["objective"])
    return out


def online(sc, obj, delta_s, rides, rep, solver="gurobi"):
    sc = sc.assign(w=weights(sc, obj))
    if obj == "vkt":
        sc = sc[sc.w > 0]
    sc = sc.sort_values("t", kind="stable").reset_index(drop=True)
    t = sc.t.to_numpy()
    b_start = rides.trip_start_time.to_numpy()[sc.b.to_numpy()]
    a_end = rides.trip_end_time.to_numpy()[sc.a.to_numpy()]
    d = int(delta_s * 1e9)
    pooled, chosen, solves, sec_total, not_optimal = set(), [], 0, 0.0, 0
    lo = 0
    T = t[0] + d
    while lo < len(t):
        hi = np.searchsorted(t, T, side="right")
        if hi > lo:
            idx = np.arange(lo, hi)
            keep = (b_start[idx] > T) & (a_end[idx] > T)
            idx = idx[keep]
            if len(idx):
                win = sc.iloc[idx]
                win = win[~win.a.isin(pooled) & ~win.b.isin(pooled)]
                win = win.sort_values("t", ascending=False, kind="stable").drop_duplicates(["a", "b"])
                if len(win):
                    s = solve_matching(win[["a", "b"]].to_numpy(), win.w.to_numpy(), solver=solver,
                                       time_limit=TIME_LIMIT_S["online"], threads=1)
                    solves += 1; sec_total += s.seconds; not_optimal += s.status != "optimal"
                    for k in win.index[s.x]:
                        chosen.append(k); pooled.add(sc.a[k]); pooled.add(sc.b[k])
            lo = hi
        T += d
    rep.update(delta_s=delta_s, solves=solves, solves_not_optimal=not_optimal, solve_seconds=round(sec_total, 1))
    out = sc.loc[chosen]
    rep["objective"] = float(out.w.sum())
    return out


def add_solver_args(ap):
    ap.add_argument("--solver", choices=SOLVERS, default=os.environ.get("SOLVER", "gurobi"),
                    help="MILP solver (default: $SOLVER or gurobi)")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SOLVER_THREADS", 0)),
                    help="solver threads for the offline MILPs (default: $SOLVER_THREADS or 0 = solver default)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--mode", choices=["offline", "online"], default="offline")
    ap.add_argument("--obj", choices=["vkt", "count"], default="vkt")
    ap.add_argument("--rule", choices=["both", "asis"], default="both")
    ap.add_argument("--delta", type=float, default=30.0)
    add_solver_args(ap)
    args = ap.parse_args()
    t0 = time.time()
    cand = pd.read_parquet(os.path.join(args.work, "candidates_osrm.parquet"), columns=SCORE_COLS)
    sc = score(cand, args.rule)
    sc = sc[sc.feasible].reset_index(drop=True)
    del cand
    rep = dict(mode=args.mode, obj=args.obj, rule=args.rule, solver=solver_version(args.solver),
               feasible_rows=len(sc))
    if args.mode == "offline":
        out = offline(sc, args.obj, rep, args.solver, args.threads)
        name = f"opt_{args.obj}" + ("" if args.rule == "both" else "_asis")
    else:
        rides = pd.read_parquet(os.path.join(args.work, "rides.parquet"),
                                columns=["ride", "trip_start_time", "trip_end_time"]).set_index("ride").sort_index()
        out = online(sc, args.obj, args.delta, rides, rep, args.solver)
        name = f"rh{int(args.delta)}_{args.obj}" + ("" if args.rule == "both" else "_asis")
    out = as_pairs(out, name)
    out.to_parquet(os.path.join(args.work, f"pairs_{name}.parquet"), index=False)
    rep.update(pairs=len(out), seconds=round(time.time() - t0, 1))
    with open(os.path.join(args.work, f"milp_{name}.json"), "w") as f:
        json.dump(rep, f, indent=2, default=float)
    print(name, json.dumps(rep, default=float), flush=True)


if __name__ == "__main__":
    main()
