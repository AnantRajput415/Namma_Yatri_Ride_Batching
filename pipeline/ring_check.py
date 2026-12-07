"""Effect of the proximity ring (condition C3) on pooling.

Candidates were generated with hosts up to 2 rings from B's pickup cell. A smaller ring is the same
candidate set restricted to hosts within that many rings, so no new sweep or OSRM calls are needed.

    python ring_check.py --work ../work/2025-08-01 --opt      # rings 0 and 1 (ring 2 is the day's comparison.csv)
"""
import argparse
import os

import numpy as np
import pandas as pd
import h3.api.basic_int as h3i

from common import H3_RES, SCORE_COLS, score
from greedy import replay
from solve_milp import add_solver_args, offline, online


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--rings", default="0,1")
    ap.add_argument("--opt", action="store_true", help="also solve the offline MILP per ring")
    add_solver_args(ap)
    args = ap.parse_args()

    rides = pd.read_parquet(os.path.join(args.work, "rides.parquet"),
                            columns=["ride", "poolable", "start_hex", "trip_start_time", "trip_end_time"])
    rides = rides.set_index("ride").sort_index()
    n_valid = int(rides.poolable.sum())
    solo_km = pd.read_parquet(os.path.join(args.work, "solo.parquet")).solo_m.astype(float).sum() / 1000

    cand = pd.read_parquet(os.path.join(args.work, "candidates_osrm.parquet"), columns=SCORE_COLS + ["a_lat", "a_lon"])
    order = np.lexsort((cand.a.to_numpy(), -cand.sim.to_numpy(), cand.try_id.to_numpy(), cand.t.to_numpy()))
    cand = cand.take(order).reset_index(drop=True)
    del order
    b_hex = rides.start_hex.to_numpy()[cand.b.to_numpy()]
    ring = np.fromiter((h3i.grid_distance(h3i.latlng_to_cell(float(la), float(lo), H3_RES), int(h))
                        for la, lo, h in zip(cand.a_lat.to_numpy(), cand.a_lon.to_numpy(), b_hex)),
                       dtype=np.int8, count=len(cand))
    cand = cand.drop(columns=["a_lat", "a_lon"])
    score(cand, "asis")
    g0 = cand[["try_id", "a", "b", "feasible", "vkt_saved_m", "d01", "detA"]].assign(ring=ring)
    score(cand, "both")
    feas = cand[cand.feasible].assign(ring=ring[cand.feasible.to_numpy()]).reset_index(drop=True)
    del cand

    rows = []
    for k in [int(x) for x in args.rings.split(",")]:
        c = g0[g0.ring <= k].reset_index(drop=True)
        p = c.iloc[replay(c, "top1")]
        sc = feas[feas.ring <= k].reset_index(drop=True)
        rh = online(sc, "vkt", 30.0, rides, {}, args.solver)
        row = dict(ring=k, candidates=len(c), g0_pairs=len(p), g0_pooled_pct=200 * len(p) / n_valid,
                   g0_km_saved=p.vkt_saved_m.astype(float).sum() / 1000,
                   g0_km_saved_pct_all=100 * p.vkt_saved_m.astype(float).sum() / 1000 / solo_km,
                   g0_pickup_m_p50=float(p.d01.median()), g0_detA_p50=float(p.detA.median()),
                   rh30_pooled_pct=200 * len(rh) / n_valid, rh30_km_saved=rh.vkt_saved_m.astype(float).sum() / 1000)
        if args.opt:
            o = offline(sc, "vkt", {}, args.solver, args.threads)
            row.update(opt_km_saved=o.vkt_saved_m.astype(float).sum() / 1000)
        rows.append(row)
        print(row, flush=True)
    pd.set_option("display.width", 250)
    out = pd.DataFrame(rows).set_index("ring")
    out.to_csv(os.path.join(args.work, "ring_check.csv"))
    print(f"\nvalid rides={n_valid:,}  total solo km={solo_km:,.0f}")
    print(out.round(1).to_string())


if __name__ == "__main__":
    main()
