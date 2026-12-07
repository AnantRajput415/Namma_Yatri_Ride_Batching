"""Replay the NY Pool greedy (nypool2.18) on the shared candidate set, plus simple variants.

Tries are processed in time order. At each try of waiting ride B (skipped once B is pooled), only
hosts not yet pooled are considered.

  g0      notebook: best-similarity host only, notebook detour rule (shorter order, then check)
  g0b     best-similarity host only, either stop order may pass
  gfirst  hosts in similarity order, take the first that passes (either order)
  gvkt    among hosts that pass (either order), take the one saving the most distance

    python greedy.py --work ../work/pilot
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from common import SCORE_COLS, as_pairs, score

VARIANTS = {"g0": ("asis", "top1"), "g0b": ("both", "top1"), "gfirst": ("both", "first"), "gvkt": ("both", "vkt")}


def replay(c, how):
    """c: scored candidates sorted by (t, try_id, -sim, a). Returns row indices of chosen candidates."""
    try_id = c.try_id.to_numpy()
    a, b = c.a.to_numpy(), c.b.to_numpy()
    feas, vkt = c.feasible.to_numpy(), c.vkt_saved_m.to_numpy()
    bounds = np.flatnonzero(np.r_[True, try_id[1:] != try_id[:-1], True])
    pooled, chosen = set(), []
    for s, e in zip(bounds[:-1], bounds[1:]):
        if b[s] in pooled:
            continue
        rows = [k for k in range(s, e) if a[k] not in pooled]
        if not rows:
            continue
        if how == "top1":
            pick = rows[0] if feas[rows[0]] else None
        elif how == "first":
            pick = next((k for k in rows if feas[k]), None)
        else:
            ok = [k for k in rows if feas[k]]
            pick = max(ok, key=lambda k: vkt[k]) if ok else None
        if pick is not None:
            pooled.add(a[pick]); pooled.add(b[pick])
            chosen.append(pick)
    return np.array(chosen, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    args = ap.parse_args()
    cand = pd.read_parquet(os.path.join(args.work, "candidates_osrm.parquet"), columns=SCORE_COLS)
    order = np.lexsort((cand.a.to_numpy(), -cand.sim.to_numpy(), cand.try_id.to_numpy(), cand.t.to_numpy()))
    cand = cand.take(order).reset_index(drop=True)
    del order
    for name in args.variants.split(","):
        rule, how = VARIANTS[name]
        t0 = time.time()
        sc = score(cand, rule)
        idx = replay(sc, how)
        out = as_pairs(sc.iloc[idx], name)
        out.to_parquet(os.path.join(args.work, f"pairs_{name}.parquet"), index=False)
        print(f"{name:7s} rule={rule:4s} pick={how:5s} pairs={len(out):,}  "
              f"km saved={out.vkt_saved_m.sum()/1000:,.0f}  ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
