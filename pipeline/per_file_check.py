"""Reconcile the notebook's ~25% pooled with the combined-stream replay.

nypool2.18 swept each part file on its own, so a waiting ride only saw hosts stored in the same
file. Each file holds a random slice of the whole day's rides, not a time slice. This replays the
notebook greedy (g0) twice on the same candidates: once restricted to same-file pairs (what the
notebook did) and once on the combined stream.

    python per_file_check.py --work ../work/2025-08-01 --inputs "../data/raw/2025-08-01/*.parquet"
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from common import SCORE_COLS, score
from greedy import replay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--inputs", required=True)
    args = ap.parse_args()

    rid_file = {}
    for k, fp in enumerate(sorted(glob.glob(args.inputs))):
        for r in pd.read_parquet(fp, columns=["rid"]).rid.unique():
            rid_file.setdefault(r, k)
    rides = pd.read_parquet(os.path.join(args.work, "rides.parquet"), columns=["ride", "rid", "poolable"])
    rides = rides.set_index("ride").sort_index()
    file_of = rides.rid.map(rid_file).to_numpy()
    n_pool = int(rides.poolable.sum())

    cand = pd.read_parquet(os.path.join(args.work, "candidates_osrm.parquet"), columns=SCORE_COLS)
    order = np.lexsort((cand.a.to_numpy(), -cand.sim.to_numpy(), cand.try_id.to_numpy(), cand.t.to_numpy()))
    cand = score(cand.take(order).reset_index(drop=True), "asis")
    same = file_of[cand.a.to_numpy()] == file_of[cand.b.to_numpy()]

    rows = []
    for label, c in [("same file only (notebook)", cand[same].reset_index(drop=True)), ("combined stream", cand)]:
        p = c.iloc[replay(c, "top1")]
        direct = (p.d02.astype(float) + p.d13.astype(float)).sum()
        saved = p.vkt_saved_m.astype(float).sum()
        rows.append(dict(sweep=label, candidates=len(c), pairs=len(p), pooled_pct=200 * len(p) / n_pool,
                         km_saved=saved / 1000, vkt_saved_pct_of_pooled=100 * saved / direct))
    print(f"files={len(set(rid_file.values()))}  poolable rides={n_pool:,}  "
          f"same-file share of candidates={same.mean()*100:.1f}%")
    print(pd.DataFrame(rows).set_index("sweep").round(2).to_string())


if __name__ == "__main__":
    main()
