"""Compare the pipeline's table-based detour check with the notebook's route-with-waypoints check.

    python check_oracle.py --work ../work/pilot --n 3000
"""
import argparse
import os

import numpy as np
import pandas as pd

from common import DETOUR_MAX, osrm_route_legs


def notebook_check(A_curr, B_curr, A_end, B_end):
    """nypool2.18.check_osrm_detour, returning (feasible, order, directA, directB, path)."""
    legs1 = osrm_route_legs([A_curr, B_curr, A_end, B_end])
    legs2 = osrm_route_legs([A_curr, B_curr, B_end, A_end])
    legsA = osrm_route_legs([A_curr, A_end])
    legsB = osrm_route_legs([B_curr, B_end])
    if not legs1 or not legs2 or not legsA or not legsB or legsA[0] <= 0 or legsB[0] <= 0:
        return False, None, np.nan, np.nan, np.nan
    dA, dB = legsA[0], legsB[0]
    d1, d2 = sum(legs1), sum(legs2)
    if d1 < d2:
        detA = (legs1[0] + legs1[1] - dA) / dA * 100
        detB = (legs1[1] + legs1[2] - dB) / dB * 100
        return detA <= DETOUR_MAX and detB <= DETOUR_MAX, "ABAB", dA, dB, d1
    detA = (legs2[0] + legs2[1] + legs2[2] - dA) / dA * 100
    return detA <= DETOUR_MAX, "ABBA", dA, dB, d2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--n", type=int, default=3000)
    args = ap.parse_args()
    rides = pd.read_parquet(os.path.join(args.work, "rides.parquet")).set_index("ride")
    cand = pd.read_parquet(os.path.join(args.work, "candidates_osrm.parquet"))
    s = cand.sample(min(args.n, len(cand)), random_state=0)
    res = []
    for r in s.itertuples():
        ra, rb = rides.loc[r.a], rides.loc[r.b]
        res.append(notebook_check((r.a_lat, r.a_lon), (rb.trip_start_lat, rb.trip_start_lon),
                                  (ra.trip_end_lat, ra.trip_end_lon), (rb.trip_end_lat, rb.trip_end_lon)))
    nb = pd.DataFrame(res, columns=["nb_ok", "nb_order", "nb_dA", "nb_dB", "nb_path"], index=s.index)
    s = s.join(nb)
    path_tab = np.where(s.asis_abab, s.abab_dist, s.abba_dist)
    print(f"sample={len(s):,}")
    print(f"feasibility agrees (notebook route vs table, same rule): {(s.nb_ok == s.asis_ok).mean()*100:.1f}%")
    print(f"  route says feasible, table says not: {((s.nb_ok) & (~s.asis_ok)).sum()}   "
          f"table says feasible, route not: {((~s.nb_ok) & (s.asis_ok)).sum()}")
    print(f"chosen order agrees: {(s.nb_order == np.where(s.asis_abab, 'ABAB', 'ABBA')).mean()*100:.1f}%")
    for lab, x, y in [("direct A", s.nb_dA, s.d02), ("direct B", s.nb_dB, s.d13), ("pooled path", s.nb_path, path_tab)]:
        rel = (x - y) / y * 100
        print(f"{lab:12s}: route - table  median {np.nanmedian(rel):+.2f}%   P90 |diff| {np.nanpercentile(np.abs(rel), 90):.2f}%")


if __name__ == "__main__":
    main()
