"""Compare every pairs_*.parquet in a work dir on the same metrics.

    python evaluate.py --work ../work/pilot
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

ORDER = ["g0", "g0b", "gfirst", "gvkt", "rh15_count", "rh30_count", "rh60_count", "rh15_vkt", "rh30_vkt", "rh60_vkt",
         "opt_count", "opt_vkt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    solo = pd.read_parquet(os.path.join(args.work, "solo.parquet"))
    n_poolable, solo_km = len(solo), solo.solo_m.astype(float).sum() / 1000
    rows, hourly = [], {}
    for fp in sorted(glob.glob(os.path.join(args.work, "pairs_*.parquet"))):
        p = pd.read_parquet(fp)
        name = p.method.iloc[0] if len(p) else os.path.basename(fp)[6:-8]
        saved = p.vkt_saved_m.astype(float).sum() / 1000
        rows.append(dict(
            method=name, pairs=len(p), pooled_rides=2 * len(p),
            pooled_pct=200 * len(p) / n_poolable,
            km_saved=saved, km_saved_pct_all=100 * saved / solo_km,
            km_per_pair=saved / max(len(p), 1),
            detA_p50=p.detA.median(), detA_p90=p.detA.quantile(.9),
            detB_p50=p.detB.median(), detB_p90=p.detB.quantile(.9),
            pickup_m_p50=p.d01.median(), abba_pct=100 * (p.order == "ABBA").mean(),
        ))
        ist_h = ((p.t.to_numpy() + 19_800_000_000_000) // 3_600_000_000_000) % 24 if len(p) else []
        hourly[name] = pd.Series(ist_h).value_counts()
    res = pd.DataFrame(rows).astype({k: float for k in rows[0] if k not in ("method", "pairs", "pooled_rides")})
    res["rank"] = res.method.map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    res = res.sort_values(["rank", "method"]).drop(columns="rank").set_index("method")
    if "opt_vkt" in res.index:
        res["gap_km_vs_opt_pct"] = 100 * (1 - res.km_saved / res.loc["opt_vkt", "km_saved"])
    if "opt_count" in res.index:
        res["gap_pairs_vs_opt_pct"] = 100 * (1 - res.pairs / res.loc["opt_count", "pairs"])
    pd.set_option("display.width", 250)
    print(f"poolable rides={n_poolable:,}   total solo distance={solo_km:,.0f} km\n")
    print(res.round(1).to_string())
    hr = pd.DataFrame(hourly).fillna(0).astype(int).sort_index()
    hr.index.name = "IST hour"
    print("\npairs by IST hour of match\n" + hr[[c for c in res.index if c in hr.columns]].to_string())
    res.to_csv(os.path.join(args.work, "comparison.csv"))


if __name__ == "__main__":
    main()
