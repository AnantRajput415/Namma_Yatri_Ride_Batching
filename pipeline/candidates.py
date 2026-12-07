"""Sweep-line over time-sorted pings that records every pooling candidate the greedy could consider.

Same mechanics as nypool2.18: active rides (ON_RIDE) indexed by current H3 cell and evicted at
trip_end_time; a waiting ride B (ON_PICKUP) is tried at most every RETRY_S seconds against active
rides within K_NEIGHBOR rings of its pickup cell, filtered by direction (< 90 deg) and path
similarity (> SIM_MIN). The greedy keeps only the best candidate; here all of them are written, so
the greedy replay and the MILP share one candidate set.

    python candidates.py --work ../work/pilot
"""
import argparse
import heapq
from array import array
import json
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from common import (DIR_THRESHOLD, K_NEIGHBOR, RETRY_S, SIM_MIN, bearing, bearing_diff, dilate, disk,
                    path_similarity)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    t0 = time.time()

    pings = pd.read_parquet(os.path.join(args.work, "pings.parquet"))
    rides = pd.read_parquet(os.path.join(args.work, "rides.parquet")).set_index("ride").sort_index()
    assert (rides.index.values == np.arange(len(rides))).all(), "ride codes must be 0..N-1"

    ts, ride, st, hexa = (pings[c].to_numpy() for c in ("ts", "ride", "st", "hex"))
    lat, lon = pings.lat.to_numpy(dtype=float), pings.lon.to_numpy(dtype=float)
    poolable = rides.poolable.to_numpy()
    end_ns = rides.trip_end_time.to_numpy()
    s_lat, s_lon = rides.trip_start_lat.to_numpy(), rides.trip_start_lon.to_numpy()
    e_lat, e_lon = rides.trip_end_lat.to_numpy(), rides.trip_end_lon.to_numpy()
    start_hex = rides.start_hex.to_numpy()
    journey = [list(v) for v in rides.journey_hexes]
    retry_ns = RETRY_S * 1_000_000_000

    first_idx = {}   # ride -> {hex: first index in journey}
    b_cache = {}     # ride -> (remaining path from pickup, dilated set, bearing)

    def b_side(b):
        v = b_cache.get(b)
        if v is None:
            j = journey[b]
            k = j.index(start_hex[b]) if start_hex[b] in j else 0
            rem = j[k:]
            v = (rem, dilate(rem), bearing(s_lat[b], s_lon[b], e_lat[b], e_lon[b]))
            b_cache[b] = v
        return v

    def a_rem(a, h):
        m = first_idx.get(a)
        if m is None:
            m = {}
            for k, x in enumerate(journey[a]):
                m.setdefault(x, k)
            first_idx[a] = m
        return journey[a][m.get(h, 0):]

    active = {}                    # ride -> [lat, lon, hex]
    hex_index = defaultdict(set)   # hex -> active rides currently in it
    heap, seq = [], 0
    tried = {}
    T_id, T_t, T_b, T_n = array("q"), array("q"), array("i"), array("i")                     # tries
    C_try, C_a, C_lat, C_lon, C_sim = array("q"), array("i"), array("f"), array("f"), array("f")  # candidates
    peak_active = 0

    for i in range(len(ts)):
        c = int(ride[i])
        if not poolable[c]:
            continue
        t = int(ts[i])
        while heap and heap[0][0] <= t:
            _, _, ev = heapq.heappop(heap)
            rec = active.pop(ev, None)
            if rec is not None:
                s = hex_index[rec[2]]
                s.discard(ev)
                if not s:
                    del hex_index[rec[2]]

        rec = active.get(c)
        if rec is not None:            # update position of an active ride
            h = int(hexa[i])
            if rec[2] != h:
                s = hex_index[rec[2]]
                s.discard(c)
                if not s:
                    del hex_index[rec[2]]
                hex_index[h].add(c)
                rec[2] = h
            rec[0], rec[1] = lat[i], lon[i]
            continue

        if st[i] == 0:                 # waiting ride: try to pool
            last = tried.get(c)
            if last is not None and t - last <= retry_ns:
                continue
            tried[c] = t
            neigh = []
            for h in disk(int(start_hex[c]), K_NEIGHBOR):
                s = hex_index.get(h)
                if s:
                    neigh.extend(s)
            tid = len(T_id)
            T_id.append(tid); T_t.append(t); T_b.append(c); T_n.append(len(neigh))
            if not neigh:
                continue
            rem_b, dil_b, bear_b = b_side(c)
            for a in sorted(neigh):
                la, lo, h = active[a]
                if bearing_diff(bearing(la, lo, e_lat[a], e_lon[a]), bear_b) >= DIR_THRESHOLD:
                    continue
                sim = path_similarity(a_rem(a, h), rem_b, dil_b)
                if sim > SIM_MIN:
                    C_try.append(tid); C_a.append(a); C_lat.append(la); C_lon.append(lo); C_sim.append(sim)
        else:                          # ride starts: becomes a host candidate
            h = int(hexa[i])
            active[c] = [lat[i], lon[i], h]
            hex_index[h].add(c)
            seq += 1
            heapq.heappush(heap, (int(end_ns[c]), seq, c))
            if len(active) > peak_active:
                peak_active = len(active)

    tries = pd.DataFrame({"try_id": np.frombuffer(T_id, np.int64), "t": np.frombuffer(T_t, np.int64),
                          "b": np.frombuffer(T_b, np.int32), "n_neigh": np.frombuffer(T_n, np.int32)})
    cand = pd.DataFrame({"try_id": np.frombuffer(C_try, np.int64), "a": np.frombuffer(C_a, np.int32),
                         "a_lat": np.frombuffer(C_lat, np.float32), "a_lon": np.frombuffer(C_lon, np.float32),
                         "sim": np.frombuffer(C_sim, np.float32)})
    cand = cand.merge(tries[["try_id", "t", "b"]], on="try_id")
    tries.to_parquet(os.path.join(args.work, "tries.parquet"), index=False)
    cand.to_parquet(os.path.join(args.work, "candidates.parquet"), index=False)
    rep = dict(tries=len(tries), tries_with_neighbours=int((tries.n_neigh > 0).sum()),
               candidates=len(cand), unique_pairs=int(cand[["a", "b"]].drop_duplicates().shape[0]),
               waiting_rides_with_candidate=int(cand.b.nunique()), peak_active=peak_active,
               seconds=round(time.time() - t0, 1))
    with open(os.path.join(args.work, "candidates_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
