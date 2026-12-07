"""Opt-in sensitivity: only a random share of riders accept pooling.

A pair is allowed only if both rides opted in. Uses the existing candidates (no new OSRM calls) and
reports, per opt-in rate, how many rides are pooled by the notebook greedy (g0), the online MILP
(30 s batches) and the offline optimum (km objective).

    python optin.py --work ../work/2025-08-01                 # rates 10/20/30/50%, 3 random draws each
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from common import SCORE_COLS, score
from greedy import replay
from solve_milp import add_solver_args, offline, online


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--rates", default="0.1,0.2,0.3,0.5", help="opt-in shares (100%% is the day's comparison.csv)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--opt-seeds", type=int, default=3, help="seeds that also get the offline MILP")
    add_solver_args(ap)
    args = ap.parse_args()

    rides = pd.read_parquet(os.path.join(args.work, "rides.parquet"),
                            columns=["ride", "poolable", "trip_start_time", "trip_end_time"]).set_index("ride").sort_index()
    solo = pd.read_parquet(os.path.join(args.work, "solo.parquet"))
    poolable = rides.poolable.to_numpy()
    n_pool, solo_km = int(poolable.sum()), solo.solo_m.astype(float).sum() / 1000

    cand = pd.read_parquet(os.path.join(args.work, "candidates_osrm.parquet"), columns=SCORE_COLS)
    order = np.lexsort((cand.a.to_numpy(), -cand.sim.to_numpy(), cand.try_id.to_numpy(), cand.t.to_numpy()))
    cand = cand.take(order).reset_index(drop=True)
    del order
    score(cand, "asis")
    g0 = cand[["try_id", "a", "b", "feasible", "vkt_saved_m"]].copy()   # notebook rule
    score(cand, "both")
    feas = cand[cand.feasible].reset_index(drop=True)                    # MILP inputs
    del cand
    a_all, b_all = g0.a.to_numpy(), g0.b.to_numpy()
    fa, fb = feas.a.to_numpy(), feas.b.to_numpy()

    rows = []
    for rate in [float(x) for x in args.rates.split(",")]:
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            willing = poolable & (rng.random(len(poolable)) < rate)
            n_w = int(willing.sum())
            res = dict(rate=rate, seed=seed, willing=n_w)

            c = g0[willing[a_all] & willing[b_all]].reset_index(drop=True)
            p = c.iloc[replay(c, "top1")]
            res.update(g0_pairs=len(p), g0_km=p.vkt_saved_m.astype(float).sum() / 1000)

            sc = feas[willing[fa] & willing[fb]].reset_index(drop=True)
            p = online(sc, "vkt", 30.0, rides, {}, args.solver)
            res.update(rh30_pairs=len(p), rh30_km=p.vkt_saved_m.astype(float).sum() / 1000)
            if seed < args.opt_seeds:
                p = offline(sc, "vkt", {}, args.solver, args.threads)
                res.update(opt_pairs=len(p), opt_km=p.vkt_saved_m.astype(float).sum() / 1000)
            rows.append(res)
            print(json.dumps(res), flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.work, "optin_raw.csv"), index=False)
    agg = df.groupby("rate").mean(numeric_only=True)
    out = pd.DataFrame({
        "willing_rides": agg.willing,
        "g0_pooled_pct_of_willing": 200 * agg.g0_pairs / agg.willing,
        "g0_pooled_pct_of_all": 200 * agg.g0_pairs / n_pool,
        "g0_km_saved": agg.g0_km,
        "g0_km_saved_pct_all": 100 * agg.g0_km / solo_km,
        "rh30_pooled_pct_of_willing": 200 * agg.rh30_pairs / agg.willing,
        "rh30_km_saved": agg.rh30_km,
        "opt_pooled_pct_of_willing": 200 * agg.opt_pairs / agg.willing,
        "opt_km_saved": agg.opt_km,
    })
    out.to_csv(os.path.join(args.work, "optin.csv"))
    pd.set_option("display.width", 250)
    print(f"\npoolable rides={n_pool:,}  total solo km={solo_km:,.0f}  (means over {args.seeds} seeds; opt over {args.opt_seeds})")
    print(out.round(1).to_string())


if __name__ == "__main__":
    main()
