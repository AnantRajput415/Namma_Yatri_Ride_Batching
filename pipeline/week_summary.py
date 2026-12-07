"""Combine the per-day comparison.csv files of a work root into one table.

    python week_summary.py --work work                                  # every day -> week_summary.csv
    python week_summary.py --work work --tag week2 --days 2025-07-30 2025-07-31 2025-08-08 2025-08-09 \
        2025-08-10 2025-08-11 2025-08-12                                # -> week_summary_week2.csv
"""
import argparse
import glob
import os

import pandas as pd

from evaluate import ORDER


def load_days(work, days=None):
    """The comparison.csv rows of every day folder under work (or only `days`), with valid rides and solo km."""
    rows = []
    for fp in sorted(glob.glob(os.path.join(work, "*", "comparison.csv"))):
        day_dir = os.path.dirname(fp)
        if days and os.path.basename(day_dir) not in days:
            continue
        c = pd.read_csv(fp, index_col=0).reset_index()
        solo = pd.read_parquet(os.path.join(day_dir, "solo.parquet"))
        c["day"] = os.path.basename(day_dir)
        c["valid_rides"] = len(solo)
        c["solo_km"] = solo.solo_m.astype(float).sum() / 1000
        rows.append(c)
    if not rows:
        raise SystemExit(f"no */comparison.csv under {work}")
    if days and len(rows) < len(days):
        print(f"WARNING: {len(days) - len(rows)} of the requested days have no comparison.csv yet")
    return pd.concat(rows, ignore_index=True)


def combine(df):
    """Totals per method over the days in df, and rides pooled (%) per day and method."""
    week = df.groupby("method").agg(days=("day", "nunique"), pairs=("pairs", "sum"),
                                    pooled_rides=("pooled_rides", "sum"), km_saved=("km_saved", "sum"),
                                    valid_rides=("valid_rides", "sum"), solo_km=("solo_km", "sum"))
    week["pooled_pct"] = 100 * week.pooled_rides / week.valid_rides
    week["km_saved_pct_all"] = 100 * week.km_saved / week.solo_km
    if "opt_vkt" in week.index:
        week["share_of_opt_km_pct"] = 100 * week.km_saved / week.loc["opt_vkt", "km_saved"]
    order = [m for m in ORDER if m in week.index]
    week = week.loc[order + [m for m in week.index if m not in order]]
    per_day = df.pivot(index="day", columns="method", values="pooled_pct")[[m for m in order if m in df.method.unique()]]
    return week, per_day


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--days", nargs="*", help="only these day folders (default: all)")
    ap.add_argument("--tag", default="", help="suffix for the output file names")
    args = ap.parse_args()
    df = load_days(args.work, args.days)
    week, per_day = combine(df)

    pd.set_option("display.width", 250)
    print(f"days: {', '.join(sorted(df.day.unique()))}\n")
    print("whole period\n" + week.round(1).to_string())
    print("\nrides pooled (%) by day\n" + per_day.round(1).to_string())
    tag = f"_{args.tag}" if args.tag else ""
    week.to_csv(os.path.join(args.work, f"week_summary{tag}.csv"))
    per_day.to_csv(os.path.join(args.work, f"week_pooled_pct_by_day{tag}.csv"))


if __name__ == "__main__":
    main()
