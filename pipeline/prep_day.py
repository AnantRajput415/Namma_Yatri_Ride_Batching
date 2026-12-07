"""Preprocess one day of ride-hailing GPS ping files into a time-sorted ping table and a ride table.

Handles lat/lon stored as strings, duplicate pings within and across part files, pickup/ride
status ties at the same timestamp, GPS spikes, 15-s thinning, journey hexes and ride flags.
Timestamps stay in UTC (as in the raw data); IST = UTC + 5:30.

    python prep_day.py --inputs "../data/pilot/final_df.parquet" --out ../work/pilot
    python prep_day.py --inputs "../data/raw/2025-08-01/*.parquet" --out ../work/2025-08-01
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import h3.api.basic_int as h3i

from common import H3_RES, haversine_km, in_bbox

PING_COLS = ["rid", "ts", "lat", "lon", "rideStatus"]
RIDE_COLS = ["rid", "driver_id", "trip_start_lat", "trip_start_lon", "trip_end_lat", "trip_end_lon",
             "trip_start_time", "trip_end_time", "traveled_distance"]
SPIKE_KMH = 120.0
MERGE_EVERY = 10  # files between incremental cross-file dedupes (caps RAM)


def dedupe(p):
    """Drop duplicate (ride, ts); when a timestamp is logged as both statuses keep ON_RIDE."""
    p = p.sort_values(["ride", "ts", "st"], kind="stable")
    return p[~p.duplicated(["ride", "ts"], keep="last")]


def thin(p, thin_s):
    """Keep the last ping per (ride, status, thin_s bucket) plus the first ping of each phase."""
    if thin_s <= 0:
        return p
    p = p.sort_values(["ride", "st", "ts"], kind="stable")
    b = p.ts.values // np.int64(thin_s * 1_000_000_000)
    key = pd.DataFrame({"ride": p.ride.values, "st": p.st.values, "b": b})
    keep = ~key.duplicated(keep="last").values | ~key[["ride", "st"]].duplicated(keep="first").values
    return p[keep]


def drop_spikes(p):
    """Drop isolated GPS spikes: pings reached and left at > SPIKE_KMH."""
    p = p.sort_values(["ride", "ts"], kind="stable")
    r, t = p.ride.values, p.ts.values
    la, lo = p.lat.values.astype(float), p.lon.values.astype(float)
    same = r[1:] == r[:-1]
    d = haversine_km(la[:-1], lo[:-1], la[1:], lo[1:])
    dt_h = (t[1:] - t[:-1]) / 3.6e12
    v = np.where(same & (dt_h > 0), d / np.maximum(dt_h, 1e-12), 0.0)
    spike = (np.r_[0.0, v] > SPIKE_KMH) & (np.r_[v, 0.0] > SPIKE_KMH)
    return p[~spike], int(spike.sum())


def process_file(fp, gmap, thin_s, stats):
    cols = [c for c in PING_COLS + RIDE_COLS if c in pq.ParquetFile(fp).schema_arrow.names]
    df = pd.read_parquet(fp, columns=list(dict.fromkeys(cols)))
    stats["raw_rows"] += len(df)
    lat = pd.to_numeric(df["lat"], errors="coerce").to_numpy(dtype=float)
    lon = pd.to_numeric(df["lon"], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(lat) & np.isfinite(lon) & in_bbox(lat, lon)
    stats["bad_coord_rows"] += int((~ok).sum())

    inv, uniq = pd.factorize(df["rid"])
    gcode = np.fromiter((gmap.setdefault(u, len(gmap)) for u in uniq), dtype=np.int32, count=len(uniq))
    p = pd.DataFrame({
        "ride": gcode[inv],
        "ts": df["ts"].to_numpy(dtype="datetime64[ns]").view("int64"),
        "lat": lat.astype(np.float32),
        "lon": lon.astype(np.float32),
        "st": (df["rideStatus"].to_numpy() == "ON_RIDE").astype(np.int8),
    })[ok]
    n0 = len(p)
    p = dedupe(p)
    stats["dup_rows_in_file"] += n0 - len(p)
    p, nspk = drop_spikes(p)
    stats["spike_rows"] += nspk

    # journey hexes from every (unthinned) ping, first time each hex is seen
    p["hex"] = np.fromiter((h3i.latlng_to_cell(a, b, H3_RES) for a, b in zip(p.lat.values.astype(float),
                                                                             p.lon.values.astype(float))),
                           dtype=np.int64, count=len(p))
    hexfirst = p[~p.duplicated(["ride", "hex"], keep="first")][["ride", "hex", "ts"]]

    phase = p.groupby(["ride", "st"]).ts.agg(["min", "max"]).reset_index()

    rides = df.loc[~df["rid"].duplicated(), [c for c in RIDE_COLS if c in df.columns]].copy()
    rides.insert(0, "ride", rides["rid"].map(gmap).astype(np.int32))
    return thin(p, thin_s), hexfirst, phase, rides


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help="glob of parquet files for one day")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thin", type=float, default=15.0, help="seconds; 0 keeps every ping")
    args = ap.parse_args()

    files = sorted(glob.glob(args.inputs))
    if not files:
        raise SystemExit(f"no files match {args.inputs}")
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    stats = dict(files=len(files), raw_rows=0, bad_coord_rows=0, dup_rows_in_file=0, spike_rows=0)
    gmap = {}
    P, H, PH, R = [], [], [], []
    for i, fp in enumerate(files, 1):
        p, h, ph, r = process_file(fp, gmap, args.thin, stats)
        P.append(p); H.append(h); PH.append(ph); R.append(r)
        if i % MERGE_EVERY == 0 and i < len(files):
            P = [dedupe(pd.concat(P, ignore_index=True))]
            H = [pd.concat(H).groupby(["ride", "hex"], as_index=False).ts.min()]
            PH = [pd.concat(PH).groupby(["ride", "st"], as_index=False).agg({"min": "min", "max": "max"})]
            R = [pd.concat(R).drop_duplicates("ride")]
        print(f"  [{i}/{len(files)}] {os.path.basename(fp)}  rides so far={len(gmap):,}  {time.time()-t0:.0f}s", flush=True)

    # ─── cross-file merge ─────────────────────────────────────────
    pings = pd.concat(P, ignore_index=True)
    n_before = len(pings)
    pings = thin(dedupe(pings), args.thin)
    stats["dup_rows_across_files"] = n_before - len(pings)
    pings = pings.sort_values(["ts", "ride"], kind="stable").reset_index(drop=True)
    hexfirst = pd.concat(H).groupby(["ride", "hex"], as_index=False).ts.min()
    phase = pd.concat(PH).groupby(["ride", "st"], as_index=False).agg({"min": "min", "max": "max"})
    rides_all = pd.concat(R, ignore_index=True)
    ride_cols = [c for c in RIDE_COLS if c in rides_all.columns and c != "rid"]
    conflicts = int((rides_all.groupby("ride")[ride_cols].nunique(dropna=False) > 1).any(axis=1).sum())
    stats["ride_field_conflicts_across_files"] = conflicts
    rides = rides_all.drop_duplicates("ride").set_index("ride").sort_index()

    # ─── ride table ──────────────────────────────────────────────
    for st, name in [(0, "pick"), (1, "ride")]:
        ph = phase[phase.st == st].set_index("ride")
        rides[f"t_{name}0"] = ph["min"].reindex(rides.index)
        rides[f"t_{name}1"] = ph["max"].reindex(rides.index)
    for c in ["trip_start_time", "trip_end_time"]:
        rides[c] = rides[c].to_numpy(dtype="datetime64[ns]").view("int64")
    if "traveled_distance" not in rides.columns:
        rides["traveled_distance"] = np.nan

    jh = hexfirst.sort_values(["ride", "ts"]).groupby("ride").hex.agg(list)
    rides["journey_hexes"] = jh.reindex(rides.index)
    rides["journey_hexes"] = rides["journey_hexes"].apply(lambda v: v if isinstance(v, list) else [])
    rides["n_hex"] = rides["journey_hexes"].str.len()
    rides["start_hex"] = [h3i.latlng_to_cell(a, b, H3_RES) for a, b in zip(rides.trip_start_lat, rides.trip_start_lon)]
    rides["end_hex"] = [h3i.latlng_to_cell(a, b, H3_RES) for a, b in zip(rides.trip_end_lat, rides.trip_end_lon)]

    data_t0, data_t1 = int(pings.ts.min()), int(pings.ts.max())
    dur_min = (rides.trip_end_time - rides.trip_start_time) / 6e10
    crow_km = haversine_km(rides.trip_start_lat, rides.trip_start_lon, rides.trip_end_lat, rides.trip_end_lon)
    rides["solo_crow_km"] = crow_km
    rides["degenerate"] = ((dur_min <= 0) | (dur_min > 180) | (crow_km < 0.1) |
                           (rides.traveled_distance.fillna(1) <= 0)).to_numpy()
    rides["partial"] = (rides.t_pick0.isna() | rides.t_ride0.isna() |
                        (rides.trip_end_time > data_t1 + 60_000_000_000) |
                        (rides.t_pick0 < data_t0 + 60_000_000_000)).to_numpy()
    rides["outside"] = ~(in_bbox(rides.trip_start_lat, rides.trip_start_lon) &
                         in_bbox(rides.trip_end_lat, rides.trip_end_lon)).to_numpy()
    rides["poolable"] = ~(rides.degenerate | rides.partial | rides.outside)

    # ─── write ───────────────────────────────────────────────────
    pings.to_parquet(os.path.join(args.out, "pings.parquet"), index=False)
    rides.reset_index().to_parquet(os.path.join(args.out, "rides.parquet"), index=False)
    stats.update(
        rides=len(rides), poolable=int(rides.poolable.sum()), degenerate=int(rides.degenerate.sum()),
        partial=int(rides.partial.sum()), outside=int(rides.outside.sum()),
        pings_out=len(pings), thin_s=args.thin,
        utc_window=[str(pd.Timestamp(data_t0)), str(pd.Timestamp(data_t1))],
        ist_window=[str(pd.Timestamp(data_t0) + pd.Timedelta(minutes=330)),
                    str(pd.Timestamp(data_t1) + pd.Timedelta(minutes=330))],
        seconds=round(time.time() - t0, 1),
    )
    with open(os.path.join(args.out, "prep_report.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
