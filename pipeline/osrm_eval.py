"""Evaluate every candidate with one OSRM 4x4 table (A position, B pickup, A drop, B drop) in parallel,
plus each ride's solo distance. Greedy replay and MILP both read the result, so they share one oracle.

Built for a full day on a laptop: workers are forked before data is loaded, duplicate queries are
removed with numpy, and results go chunk by chunk to a memmap so an interrupted run resumes.

    python osrm_eval.py --work ../work/pilot --procs 12
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from common import DETOUR_MAX, detour_both_orders, osrm_table

CHUNK = 2000


def _pairs(job):
    k, X = job
    out = np.full((len(X), 6), np.nan, np.float32)
    for i, r in enumerate(X):
        D = osrm_table([(r[0], r[1]), (r[2], r[3]), (r[4], r[5]), (r[6], r[7])])
        if D is not None:
            out[i] = (D[0, 1], D[0, 2], D[1, 2], D[1, 3], D[2, 3], D[3, 2])
    return k, out


def _solo(job):
    k, X = job
    out = np.full(len(X), np.nan, np.float32)
    for i, r in enumerate(X):
        D = osrm_table([(r[0], r[1]), (r[2], r[3])])
        if D is not None:
            out[i] = D[0, 1]
    return k, out


def run_resumable(pool, fn, n, make_chunk, path, ncol, label):
    """Fill a (n, ncol) float32 memmap at `path`, skipping chunks already marked done."""
    shape = (n, ncol) if ncol > 1 else (n,)
    done_path = path + ".done.npy"
    nchunks = (n + CHUNK - 1) // CHUNK
    resume = os.path.exists(path) and os.path.exists(done_path)
    if resume and np.load(path, mmap_mode="r").shape != shape:
        resume = False  # candidates changed since the last run
    out = np.lib.format.open_memmap(path, mode="r+" if resume else "w+", dtype=np.float32, shape=shape)
    done = np.load(done_path) if resume else np.zeros(nchunks, bool)
    todo = [k for k in range(nchunks) if not done[k]]
    if len(todo) < nchunks:
        print(f"  {label}: resuming, {nchunks - len(todo)}/{nchunks} chunks already done", flush=True)
    t0, finished = time.time(), 0
    for s in range(0, len(todo), 200):  # bounded batches keep the task queue small
        jobs = ((k, make_chunk(k * CHUNK, min((k + 1) * CHUNK, n))) for k in todo[s:s + 200])
        for k, res in pool.imap_unordered(fn, jobs):
            out[k * CHUNK:k * CHUNK + len(res)] = res
            done[k] = True
            finished += 1
            if finished % 50 == 0 or finished == len(todo):
                out.flush()
                np.save(done_path, done)
                rows = finished * CHUNK
                print(f"  {label}: {min(int(done.sum()) * CHUNK, n):,}/{n:,}  {rows/(time.time()-t0):.0f}/s",
                      flush=True)
    out.flush()
    np.save(done_path, done)
    return np.asarray(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--procs", type=int, default=12)
    args = ap.parse_args()
    t0 = time.time()
    pool = Pool(args.procs)  # fork while this process is still small

    rides = pd.read_parquet(os.path.join(args.work, "rides.parquet"),
                            columns=["ride", "trip_start_lat", "trip_start_lon", "trip_end_lat", "trip_end_lon",
                                     "poolable"]).set_index("ride").sort_index()
    s_lat, s_lon = rides.trip_start_lat.to_numpy(), rides.trip_start_lon.to_numpy()
    e_lat, e_lon = rides.trip_end_lat.to_numpy(), rides.trip_end_lon.to_numpy()
    tab = pq.read_table(os.path.join(args.work, "candidates.parquet"))
    a, b = tab["a"].to_numpy(), tab["b"].to_numpy()
    a_lat, a_lon = tab["a_lat"].to_numpy(), tab["a_lon"].to_numpy()

    # identical (a, b, A position) rows need only one OSRM call
    key = np.empty(len(a), dtype=[("a", "<i4"), ("b", "<i4"), ("la", "<f4"), ("lo", "<f4")])
    key["a"], key["b"], key["la"], key["lo"] = a, b, a_lat, a_lon
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    del key
    ua, ub, ula, ulo = a[first], b[first], a_lat[first], a_lon[first]
    print(f"candidates={len(a):,}  unique OSRM queries={len(first):,}", flush=True)

    def pair_chunk(lo, hi):
        i, j = ua[lo:hi], ub[lo:hi]
        return np.column_stack([ula[lo:hi], ulo[lo:hi], s_lat[j], s_lon[j], e_lat[i], e_lon[i], e_lat[j], e_lon[j]])

    D6 = run_resumable(pool, _pairs, len(first), pair_chunk, os.path.join(args.work, "osrm_pairs.npy"), 6, "pairs")

    pr = np.flatnonzero(rides.poolable.to_numpy())
    solo = run_resumable(pool, _solo, len(pr),
                         lambda lo, hi: np.column_stack([s_lat[pr[lo:hi]], s_lon[pr[lo:hi]],
                                                         e_lat[pr[lo:hi]], e_lon[pr[lo:hi]]]),
                         os.path.join(args.work, "osrm_solo.npy"), 1, "solo")
    pool.close()
    pd.DataFrame({"ride": pr.astype(np.int32), "solo_m": solo}).to_parquet(os.path.join(args.work, "solo.parquet"),
                                                                           index=False)

    # ─── expand to every candidate row and score both stop orders ─
    cols = {c: tab[c].to_numpy() for c in tab.column_names}
    del tab
    for j, c in enumerate(["d01", "d02", "d12", "d13", "d23", "d32"]):
        cols[c] = D6[inv, j]
    D = np.empty((4, 4), dtype=object)
    D[0, 1], D[0, 2], D[1, 2] = cols["d01"], cols["d02"], cols["d12"]
    D[1, 3], D[2, 3], D[3, 2] = cols["d13"], cols["d23"], cols["d32"]
    m = detour_both_orders(D)
    ok = ((cols["d02"] > 0) & (cols["d13"] > 0) & np.isfinite(cols["d01"]) & np.isfinite(cols["d12"]) &
          np.isfinite(cols["d23"]) & np.isfinite(cols["d32"]))
    for c in ["abab", "abba", "abab_detA", "abab_detB", "abba_detA"]:
        cols[c if c.endswith(("A", "B")) else c + "_dist"] = m[c].astype(np.float32)
    cols["abab_ok"] = ok & (m["abab_detA"] <= DETOUR_MAX) & (m["abab_detB"] <= DETOUR_MAX)
    cols["abba_ok"] = ok & (m["abba_detA"] <= DETOUR_MAX)
    # notebook rule: take the shorter order, then test its detours
    cols["asis_abab"] = m["abab"] < m["abba"]
    cols["asis_ok"] = np.where(cols["asis_abab"], cols["abab_ok"], cols["abba_ok"])
    del m, D
    pq.write_table(pa.table(cols), os.path.join(args.work, "candidates_osrm.parquet"))

    either = cols["abab_ok"] | cols["abba_ok"]
    pairs_of = lambda mask: int(np.unique(cols["a"][mask].astype(np.int64) << 32 | cols["b"][mask]).size)
    rep = dict(candidates=len(a), osrm_queries=len(first), unroutable=int((~ok).sum()),
               feasible_asis=int(cols["asis_ok"].sum()), feasible_either_order=int(either.sum()),
               pairs_feasible_asis=pairs_of(cols["asis_ok"]), pairs_feasible_either=pairs_of(either),
               solo_rides=len(pr), seconds=round(time.time() - t0, 1))
    with open(os.path.join(args.work, "osrm_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
