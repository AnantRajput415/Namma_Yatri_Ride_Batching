"""The matching MILP against brute force, and the offline/online/greedy rules on small synthetic days."""
import itertools

import numpy as np
import pandas as pd
import pytest

import solve_milp
from _gurobi import GUROBI
from greedy import replay
from solve_milp import incidence, offline, online, solve_matching

S = 1_000_000_000      # one second in ns, the unit of the pipeline's timestamps


def brute_force(pairs, w):
    best = 0.0
    for k in range(1, len(pairs) + 1):
        for sub in itertools.combinations(range(len(pairs)), k):
            rides = [r for i in sub for r in pairs[i]]
            if len(rides) == len(set(rides)):
                best = max(best, float(w[list(sub)].sum()))
    return best


def is_matching(pairs):
    rides = np.asarray(pairs).ravel()
    return len(rides) == len(np.unique(rides))


def test_incidence():
    A = incidence(np.array([[7, 3], [3, 9]])).toarray()
    assert A.tolist() == [[1, 1], [1, 0], [0, 1]]           # rows: rides 3, 7, 9; columns: pairs


@pytest.mark.parametrize("seed", range(12))
def test_matches_brute_force(solver, seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 9))
    edges = [e for e in itertools.combinations(range(n), 2) if rng.random() < 0.5][:12]
    if not edges:
        pytest.skip("empty graph")
    pairs, w = np.array(edges), np.round(rng.uniform(-1, 5, len(edges)), 3)
    s = solve_matching(pairs, w, solver=solver)
    assert s.status == "optimal"
    assert is_matching(pairs[s.x])
    assert s.objective == pytest.approx(brute_force(pairs, w), abs=1e-9)
    assert s.bound >= s.objective - 1e-6


def test_odd_cycle_needs_integers(solver):
    """On a triangle the LP relaxation takes every edge at 1/2: bound 1.5, but only one pair fits."""
    pairs, w = np.array([[0, 1], [1, 2], [0, 2]]), np.ones(3)
    assert solve_matching(pairs, w, integral=False, solver=solver).objective == pytest.approx(1.5)
    s = solve_matching(pairs, w, solver=solver)
    assert s.objective == 1 and s.x.sum() == 1


def test_empty(solver):
    s = solve_matching(np.zeros((0, 2), int), np.zeros(0), solver=solver)
    assert s.objective == 0 and len(s.x) == 0


# ─── the worked example of the docs: hosts A1, A2 on trip; guests B1, B2, B3 waiting ─────────────
A1, A2, B1, B2, B3 = range(5)
TOY = pd.DataFrame(dict(            # one row per candidate (try of guest b at time t, host a)
    try_id=[0, 0, 1, 2], t=np.array([0, 0, 10, 50]) * S, a=[A1, A2, A1, A2], b=[B1, B1, B2, B3],
    sim=[0.9, 0.4, 0.8, 0.7], feasible=True, vkt_saved_m=[1000.0, 2500.0, 3000.0, 4000.0]))
TOY_RIDES = pd.DataFrame(dict(trip_start_time=[-100 * S] * 2 + [1000 * S] * 3,
                              trip_end_time=[1000 * S] * 5)).rename_axis("ride")


def km(p):
    return p.vkt_saved_m.sum() / 1000


def test_toy_greedy():
    assert km(TOY.iloc[replay(TOY, "top1")]) == 5.0          # B1-A1 (best similarity), then B3-A2


def test_toy_online(solver):
    assert km(online(TOY, "vkt", 30.0, TOY_RIDES, {}, solver)) == 5.5    # B1-A2 + B2-A1 in the first 30 s


def test_toy_online_guest_already_left(solver):
    """B1's own trip starts at 20 s, before the first batch closes at 30 s, so B1 can no longer be pooled."""
    rides = TOY_RIDES.copy()
    rides.loc[B1, "trip_start_time"] = 20 * S
    p = online(TOY, "vkt", 30.0, rides, {}, solver)
    assert B1 not in set(p.b) and km(p) == 7.0                          # B2-A1 at 30 s, B3-A2 at 60 s


def test_toy_offline(solver):
    assert km(offline(TOY, "vkt", {}, solver)) == 7.0                    # B2-A1 + B3-A2 with hindsight


# ─── a random synthetic day ──────────────────────────────────────
def synthetic_day(seed=0, rides=60, rows=400):
    rng = np.random.default_rng(seed)
    start = np.sort(rng.integers(0, 3600, rides)) * S
    rides_df = pd.DataFrame(dict(trip_start_time=start, trip_end_time=start + rng.integers(300, 1800, rides) * S))
    a, b = rng.integers(0, rides, rows), rng.integers(0, rides, rows)
    keep = a != b
    a, b = a[keep], b[keep]
    t = np.maximum(rides_df.trip_start_time.to_numpy()[b] - rng.integers(10, 300, len(b)) * S, 0)
    sc = pd.DataFrame(dict(t=t, a=a, b=b, vkt_saved_m=rng.normal(1500, 1500, len(b)).astype(np.float32)))
    return sc.sort_values("t", kind="stable").reset_index(drop=True), rides_df.rename_axis("ride")


@pytest.mark.parametrize("obj", ["vkt", "count"])
def test_synthetic_day(solver, obj):
    sc, rides = synthetic_day()
    rep_off, rep_on = {}, {}
    off = offline(sc, obj, rep_off, solver)
    on = online(sc, obj, 30.0, rides, rep_on, solver)
    for p in (off, on):
        assert is_matching(p[["a", "b"]].to_numpy())
        if obj == "vkt":
            assert (p.vkt_saved_m > 0).all()                       # the km objective never takes a losing pair
    assert rep_off["objective"] >= rep_on["objective"] - 1e-6        # hindsight is never worse
    assert rep_off["gap_to_lp_bound_pct"] >= -1e-6
    assert rep_on["solves_not_optimal"] == 0


@pytest.mark.skipif(not GUROBI, reason="gurobipy or licence missing")
@pytest.mark.parametrize("obj", ["vkt", "count"])
def test_solvers_agree_offline(obj):
    sc, _ = synthetic_day(seed=3)
    objs = []
    for s in ("gurobi", "highs"):
        rep = {}
        offline(sc, obj, rep, s)
        objs.append(rep["objective"])
    assert objs[0] == pytest.approx(objs[1], rel=1e-5)


def test_highs_rolling_windows(monkeypatch):
    """Large offline days fall back to rolling windows with HiGHS; the result must still be a matching."""
    monkeypatch.setitem(solve_milp.MONOLITHIC_MAX_EDGES, "highs", 10)
    monkeypatch.setattr(solve_milp, "WIN_MIN", 20)
    monkeypatch.setattr(solve_milp, "STEP_MIN", 15)
    sc, _ = synthetic_day(seed=1)
    rep = {}
    out = offline(sc, "vkt", rep, "highs")
    assert rep["solve"] == "rolling 20/15 min"
    assert is_matching(out[["a", "b"]].to_numpy())
    assert rep["objective"] <= rep["lp_bound"] + 1e-6
