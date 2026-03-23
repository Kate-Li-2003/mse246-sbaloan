#!/usr/bin/env python3
"""
prepare_macro_data.py
=====================
Reads manually-downloaded FRED CSVs from macroeconomic_covariates/,
harmonises them to a monthly panel (forward-filling lower-frequency
series), and saves macro_data.parquet to the target output directory.

Frequency handling:
  UNRATE   monthly  → use as-is
  BAA10Y   monthly  → use as-is
  GDP      quarterly → resample to month-start, ffill
  CERP     quarterly → resample to month-start, ffill  (col: BOGZ1FL075035503Q)
  PRIME    irregular → resample to month-start, ffill

Derived features computed:
  gdp_growth_yoy   : real GDP YoY % change (quarterly ffill → monthly)
  cre_growth_yoy   : CRE price index YoY % change

Run:
  source .venv/bin/activate
  python prepare_macro_data.py --macro-dir macroeconomic_covariates \
                               --out-dir   results_extended_macro
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd


def load_series(path: str, col_rename: str, start: str = "1990-01-01",
                end: str = "2024-12-31") -> pd.Series:
    df = pd.read_csv(path, parse_dates=["observation_date"], index_col="observation_date")
    df.index.name = "date"
    # rename the first (and only) data column
    df.columns = [col_rename]
    s = df[col_rename].loc[start:end]
    s = pd.to_numeric(s, errors="coerce")
    return s


def harmonise_to_monthly(series_dict: dict, start: str = "1990-01-01",
                          end: str = "2024-12-31") -> pd.DataFrame:
    """
    Resample every series to month-start frequency, forward-fill gaps,
    then concatenate into a single DataFrame.
    """
    monthly_index = pd.date_range(start=start, end=end, freq="MS")
    frames = []
    for name, s in series_dict.items():
        # Reindex to monthly, forward-fill (handles quarterly and irregular)
        s_monthly = s.reindex(monthly_index.union(s.index)).sort_index()
        s_monthly = s_monthly.ffill()            # carry forward last known value
        s_monthly = s_monthly.reindex(monthly_index)  # keep only month-start dates
        s_monthly.name = name
        frames.append(s_monthly)
        n_missing = s_monthly.isna().sum()
        print(f"  {name:30s}: {len(s):4d} raw obs → {len(s_monthly):4d} monthly "
              f"({n_missing} NaN after ffill)")

    macro = pd.concat(frames, axis=1)
    return macro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--macro-dir", default="macroeconomic_covariates",
                    help="Folder containing the downloaded FRED CSVs")
    ap.add_argument("--out-dir",   default="results_extended_macro",
                    help="Where to write macro_data.parquet")
    ap.add_argument("--start",     default="1990-01-01")
    ap.add_argument("--end",       default="2024-12-31")
    args = ap.parse_args()

    macro_dir = args.macro_dir
    if not os.path.isdir(macro_dir):
        print(f"ERROR: {macro_dir} not found.")
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading FRED series...")
    series = {}

    # ── Monthly series ────────────────────────────────────────────────────────
    unrate_path = os.path.join(macro_dir, "UNRATE.csv")
    if os.path.exists(unrate_path):
        series["national_unemployment"] = load_series(
            unrate_path, "national_unemployment", args.start, args.end)

    baa_path = os.path.join(macro_dir, "BAA10Y.csv")
    if os.path.exists(baa_path):
        series["baa_10y_spread"] = load_series(
            baa_path, "baa_10y_spread", args.start, args.end)

    # ── Irregular (event-driven) series ───────────────────────────────────────
    prime_path = os.path.join(macro_dir, "PRIME.csv")
    if os.path.exists(prime_path):
        series["prime_rate"] = load_series(
            prime_path, "prime_rate", args.start, args.end)

    # ── Quarterly series ──────────────────────────────────────────────────────
    gdp_path = os.path.join(macro_dir, "GDP.csv")
    if os.path.exists(gdp_path):
        series["real_gdp"] = load_series(
            gdp_path, "real_gdp", args.start, args.end)

    # CERP column is named BOGZ1FL075035503Q in the downloaded file
    cerp_path = os.path.join(macro_dir, "CERP.csv")
    if os.path.exists(cerp_path):
        df_cerp = pd.read_csv(cerp_path, parse_dates=["observation_date"],
                               index_col="observation_date")
        df_cerp.index.name = "date"
        df_cerp.columns = ["cre_price_index"]
        s_cerp = df_cerp["cre_price_index"].loc[args.start:args.end]
        s_cerp = pd.to_numeric(s_cerp, errors="coerce")
        series["cre_price_index"] = s_cerp

    if not series:
        print("No CSV files found in", macro_dir)
        sys.exit(1)

    # ── Harmonise to monthly panel ────────────────────────────────────────────
    print("\nHarmonising to monthly frequency...")
    macro = harmonise_to_monthly(series, args.start, args.end)

    # ── Derived features ──────────────────────────────────────────────────────
    # GDP: year-over-year % change (computed before monthly interpolation
    # inflates observations — use the quarterly rhythm via 12-period shift
    # on the monthly-ffilled series → equivalent to comparing same quarter YoY)
    if "real_gdp" in macro.columns:
        macro["gdp_growth_yoy"] = macro["real_gdp"].pct_change(12) * 100
        print(f"  {'gdp_growth_yoy':30s}: derived (12-month % change of real_gdp)")

    if "cre_price_index" in macro.columns:
        macro["cre_growth_yoy"] = macro["cre_price_index"].pct_change(12) * 100
        print(f"  {'cre_growth_yoy':30s}: derived (12-month % change of cre_price_index)")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\nFinal macro panel: {len(macro)} rows × {macro.shape[1]} columns")
    print(f"Date range: {macro.index[0].date()} → {macro.index[-1].date()}")
    print(f"Columns: {list(macro.columns)}")
    print("\nFirst few rows:")
    print(macro.head(3).to_string())
    print("\nNaN counts per column:")
    print(macro.isna().sum().to_string())

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = os.path.join(args.out_dir, "macro_data.parquet")
    macro.to_parquet(out_path)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
