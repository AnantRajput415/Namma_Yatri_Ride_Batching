"""Build a results/ folder from a finished work root (every day through solve_day.sh, EXTRAS=1).

Copies each day's small reports to <out>/per_day/<day>/ (no ride-level data) and writes the tables in
<out>/summary/: week_summary.csv, week_pooled_pct_by_day.csv, summary_by_group.csv, report_per_day.csv and, if the
opt-in and ring analyses were run, optin_by_day.csv, week_optin.csv, ring_by_day.csv, week_ring.csv.

    python summarize.py --work ../work --out ../results
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np
import pandas as pd

from week_summary import combine, load_days

WEEK1 = [f"2025-08-0{d}" for d in range(1, 8)]
WEEK2 = ["2025-07-30", "2025-07-31"] + [f"2025-08-{d:02d}" for d in range(8, 13)]
OUTAGE = ["2025-08-03", "2025-08-04", "2025-08-05"]       # days with gaps in the source data, left out of the "complete days" tables
COPY = ["comparison.csv", "prep_report.json", "candidates_report.json", "osrm_report.json", "optin.csv",
        "optin_raw.csv", "ring_check.csv"]


def groups(days):
    out = [(f"all {len(days)} days", days)]
    complete = [d for d in days if d not in OUTAGE]
    if len(complete) < len(days):
        out.append((f"{len(complete)} complete days", complete))
    for name, g in [("week 1 (Aug 1-7)", WEEK1), ("week 2 (Jul 30-31, Aug 8-12)", WEEK2)]:
        if set(g) <= set(days) and len(g) < len(days):
            out.append((name, g))
    return out


def by_group(df, days):
    rows = []
    for name, g in groups(days):
        w, _ = combine(df[df.day.isin(g)])
        r = dict(group=name, days=len(g), rides=w.valid_rides.iloc[0], solo_km=w.solo_km.iloc[0])
        for m, lab in [("g0", "g0"), ("rh30_count", "rh30_count"), ("rh30_vkt", "rh30"), ("opt_vkt", "opt"),
                       ("opt_count", "opt_count")]:
            if m in w.index:
                r[f"{lab}_pooled_%"] = w.loc[m, "pooled_pct"]
                r[f"{lab}_km"] = w.loc[m, "km_saved"]
                r[f"{lab}_km_%solo"] = w.loc[m, "km_saved_pct_all"]
        for lab in ["g0", "rh30_count", "rh30"]:
            if f"{lab}_km" in r and "opt_km" in r:
                r[f"{lab}_share_opt_km_%"] = 100 * r[f"{lab}_km"] / r["opt_km"]
        rows.append(r)
    return pd.DataFrame(rows)


def per_day_report(work, df, days):
    rows = []
    for d in days:
        j = lambda f: json.load(open(os.path.join(work, d, f)))
        c = df[df.day == d].set_index("method")
        cand, osrm = j("candidates_report.json"), j("osrm_report.json")
        r = dict(day=d, rides=int(c.valid_rides.iloc[0]), solo_km=round(float(c.solo_km.iloc[0]), 2),
                 candidates=cand["candidates"], feasible_pairs=osrm["pairs_feasible_either"],
                 unroutable_pct=100 * osrm["unroutable"] / osrm["candidates"])
        for m, lab in [("g0", "g0"), ("rh30_count", "rh30_count"), ("rh30_vkt", "rh30"), ("opt_vkt", "opt"),
                       ("opt_count", "opt_count")]:
            if m not in c.index:
                continue
            r[f"{lab}_pairs"] = int(c.loc[m, "pairs"])
            r[f"{lab}_pooled"] = c.loc[m, "pooled_pct"]
            r[f"{lab}_km"] = c.loc[m, "km_saved"]
            r[f"{lab}_km_pct"] = c.loc[m, "km_saved_pct_all"]
        r["g0_share_opt"] = 100 * r["g0_km"] / r["opt_km"]
        r["rh30_share_opt"] = 100 * r["rh30_km"] / r["opt_km"]
        for m in ["opt_vkt", "opt_count"]:
            mj = j(f"milp_{m}.json")
            r[f"{m}_edges"] = mj["edges"]
            r[f"{m}_solve"] = mj["solve"]
            r[f"{m}_status"] = mj.get("milp_status")
            r[f"{m}_gap_lp"] = mj["gap_to_lp_bound_pct"]
            r[f"{m}_gap_milp"] = mj.get("gap_to_milp_bound_pct")
            r[f"{m}_seconds"] = mj["seconds"]
            r[f"{m}_solver"] = mj.get("solver", "HiGHS")
        rows.append(r)
    return pd.DataFrame(rows)


def optin_tables(work, df, days):
    rows = []
    for d in days:
        o = pd.read_csv(os.path.join(work, d, "optin.csv"))
        c = df[df.day == d].set_index("method")
        valid, solo = c.valid_rides.iloc[0], c.solo_km.iloc[0]
        for _, x in o.iterrows():
            rows.append(dict(rate=x.rate, day=d, valid=valid, solo_km=solo, willing_rides=x.willing_rides,
                             g0_pairs=x.g0_pooled_pct_of_willing * x.willing_rides / 200, g0_km=x.g0_km_saved,
                             rh30_pairs=x.rh30_pooled_pct_of_willing * x.willing_rides / 200, rh30_km=x.rh30_km_saved,
                             opt_pairs=x.opt_pooled_pct_of_willing * x.willing_rides / 200, opt_km=x.opt_km_saved))
        rows.append(dict(rate=1.0, day=d, valid=valid, solo_km=solo, willing_rides=valid,
                         g0_pairs=c.loc["g0", "pairs"], g0_km=c.loc["g0", "km_saved"],
                         rh30_pairs=c.loc["rh30_vkt", "pairs"], rh30_km=c.loc["rh30_vkt", "km_saved"],
                         opt_pairs=c.loc["opt_vkt", "pairs"], opt_km=c.loc["opt_vkt", "km_saved"]))
    raw = pd.DataFrame(rows)

    def fmt(t):
        return pd.DataFrame({
            "willing_rides": t.willing_rides,
            "g0_pooled_%willing": 200 * t.g0_pairs / t.willing_rides, "g0_pooled_%all": 200 * t.g0_pairs / t.valid,
            "g0_km": t.g0_km, "g0_km_%solo": 100 * t.g0_km / t.solo_km,
            "rh30_pooled_%willing": 200 * t.rh30_pairs / t.willing_rides, "rh30_km": t.rh30_km,
            "opt_pooled_%willing": 200 * t.opt_pairs / t.willing_rides, "opt_km": t.opt_km,
            "opt_km_%solo": 100 * t.opt_km / t.solo_km,
            "g0_share_of_opt_km_%": 100 * t.g0_km / t.opt_km, "rh30_share_of_opt_km_%": 100 * t.rh30_km / t.opt_km})

    by_day = fmt(raw.sort_values(["rate", "day"]).set_index(["rate", "day"]))
    week = fmt(raw.drop(columns="day").groupby("rate").sum())
    return by_day, week


def ring_tables(work, df, days):
    rows = []
    for d in days:
        r = pd.read_csv(os.path.join(work, d, "ring_check.csv"))
        c = df[df.day == d].set_index("method")
        valid, solo = c.valid_rides.iloc[0], c.solo_km.iloc[0]
        for _, x in r.iterrows():
            rows.append(dict(ring=int(x.ring), day=d, valid=valid, solo_km=solo, candidates=x.candidates,
                             g0_pairs=x.g0_pairs, g0_km=x.g0_km_saved, pickup=x.g0_pickup_m_p50,
                             rh30_pairs=x.rh30_pooled_pct * valid / 200, rh30_km=x.rh30_km_saved, opt_km=x.opt_km_saved))
        cand = json.load(open(os.path.join(work, d, "candidates_report.json")))["candidates"]
        rows.append(dict(ring=2, day=d, valid=valid, solo_km=solo, candidates=cand,
                         g0_pairs=c.loc["g0", "pairs"], g0_km=c.loc["g0", "km_saved"], pickup=c.loc["g0", "pickup_m_p50"],
                         rh30_pairs=c.loc["rh30_vkt", "pairs"], rh30_km=c.loc["rh30_vkt", "km_saved"],
                         opt_km=c.loc["opt_vkt", "km_saved"]))
    raw = pd.DataFrame(rows)

    def fmt(t, pickup):
        return pd.DataFrame({
            "candidates": t.candidates, "g0_pooled_%": 200 * t.g0_pairs / t.valid, "g0_km": t.g0_km,
            "g0_km_%solo": 100 * t.g0_km / t.solo_km, "g0_pickup_m_p50(day-median)": pickup,
            "rh30_pooled_%": 200 * t.rh30_pairs / t.valid, "rh30_km": t.rh30_km, "opt_km": t.opt_km,
            "opt_km_%solo": 100 * t.opt_km / t.solo_km, "g0_share_of_opt_km_%": 100 * t.g0_km / t.opt_km})

    t = raw.sort_values(["ring", "day"]).set_index(["ring", "day"])
    by_day = fmt(t, t.pickup)
    g = raw.drop(columns="day").groupby("ring")
    week = fmt(g.sum(), g.pickup.median())
    return by_day, week


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True, help="results folder to write (per_day/ and summary/)")
    args = ap.parse_args()
    df = load_days(args.work)
    days = sorted(df.day.unique())
    S = os.path.join(args.out, "summary")
    os.makedirs(S, exist_ok=True)

    for d in days:
        dst = os.path.join(args.out, "per_day", d)
        os.makedirs(dst, exist_ok=True)
        for f in COPY + [os.path.basename(p) for p in glob.glob(os.path.join(args.work, d, "milp_*.json"))]:
            if os.path.exists(os.path.join(args.work, d, f)):
                shutil.copyfile(os.path.join(args.work, d, f), os.path.join(dst, f))

    week, per_day = combine(df)
    week.to_csv(os.path.join(S, "week_summary.csv"))
    per_day.to_csv(os.path.join(S, "week_pooled_pct_by_day.csv"))
    by_group(df, days).to_csv(os.path.join(S, "summary_by_group.csv"), index=False)
    per_day_report(args.work, df, days).to_csv(os.path.join(S, "report_per_day.csv"), index=False)
    written = ["week_summary.csv", "week_pooled_pct_by_day.csv", "summary_by_group.csv", "report_per_day.csv"]
    if all(os.path.exists(os.path.join(args.work, d, "optin.csv")) for d in days):
        by_day, wk = optin_tables(args.work, df, days)
        by_day.to_csv(os.path.join(S, "optin_by_day.csv"))
        wk.to_csv(os.path.join(S, "week_optin.csv"))
        written += ["optin_by_day.csv", "week_optin.csv"]
    if all(os.path.exists(os.path.join(args.work, d, "ring_check.csv")) for d in days):
        by_day, wk = ring_tables(args.work, df, days)
        by_day.to_csv(os.path.join(S, "ring_by_day.csv"))
        wk.to_csv(os.path.join(S, "week_ring.csv"))
        written += ["ring_by_day.csv", "week_ring.csv"]

    pd.set_option("display.width", 250)
    print(f"{len(days)} days -> {args.out}/per_day/ and summary/: {', '.join(written)}\n")
    print(week.round(1).to_string())
    print("\n" + by_group(df, days).set_index("group").round(1).T.to_string())


if __name__ == "__main__":
    np.seterr(divide="ignore", invalid="ignore")
    main()
