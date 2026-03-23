#!/usr/bin/env python3
"""
prepare_zip_features.py
=======================
Cleans and merges zip-code-level time-varying features from:
  1. Zillow ZHVI         — monthly house price index  (zip × month)
  2. IRS Statistics of Income (SOI) 2011-2014 — annual AGI, wages, returns (zip × year)
  3. Census ACS 2011-2014 — annual demographic / economic stats  (zcta × year)

Outputs:
  zip_data_raw/zip_features_panel.parquet   — zip5 × year × month panel (forward-filled)

Data files expected in zip_data_raw/:
  zillow_zhvi_zip.csv
  irs_soi_11.csv  irs_soi_12.csv  irs_soi_13.csv  irs_soi_14.csv
  acs_zcta_2011.csv  acs_zcta_2012.csv  acs_zcta_2013.csv  acs_zcta_2014.csv

Optional (manual download required):
  bls_qcew/   — county-level quarterly employment files from BLS
  hud_vacancy/ — HUD USPS vacancy quarterly files (requires free API key)

Run:
  python3.9 prepare_zip_features.py --data-dir zip_data_raw --out-dir zip_data_raw
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def zero_pad_zip(series: pd.Series) -> pd.Series:
    """Convert numeric or string ZIP codes to zero-padded 5-char strings."""
    return series.astype(str).str.strip().str.zfill(5)


def expand_annual_to_monthly(df: pd.DataFrame, year_col: str,
                              start_month: int = 1, end_month: int = 12) -> pd.DataFrame:
    """
    Given a df with a year column, replicate each row for every month
    in [start_month, end_month]. Returns df with added 'month' column.
    """
    frames = []
    for m in range(start_month, end_month + 1):
        tmp = df.copy()
        tmp["month"] = m
        frames.append(tmp)
    return pd.concat(frames, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Zillow ZHVI
# ─────────────────────────────────────────────────────────────────────────────

def load_zillow(path: str, start_year: int = 2000, end_year: int = 2024) -> pd.DataFrame:
    print("Loading Zillow ZHVI...")
    df = pd.read_csv(path, dtype={"RegionName": str})

    # Keep only zip-code rows (RegionType == 'zip')
    if "RegionType" in df.columns:
        df = df[df["RegionType"] == "zip"].copy()

    df["zip5"] = zero_pad_zip(df["RegionName"])

    # Identify date columns — filter to requested year range before melt (saves memory)
    all_date_cols = [c for c in df.columns if c[:4].isdigit() and "-" in c]
    date_cols = [c for c in all_date_cols
                 if start_year <= int(c[:4]) <= end_year]
    id_cols = ["zip5"]
    print(f"  Filtering to {len(date_cols)} date columns ({start_year}-{end_year})")

    # Melt to long format
    long = df[id_cols + date_cols].melt(
        id_vars=id_cols, var_name="date_str", value_name="zhvi"
    )
    long["date"] = pd.to_datetime(long["date_str"], errors="coerce")
    long = long.dropna(subset=["date"])
    long["year"] = long["date"].dt.year
    long["month"] = long["date"].dt.month
    long = long[(long["year"] >= start_year) & (long["year"] <= end_year)]

    # Average in case of rare duplicates
    zhvi = (long.groupby(["zip5", "year", "month"])["zhvi"]
               .mean().reset_index())
    zhvi["zhvi"] = pd.to_numeric(zhvi["zhvi"], errors="coerce")

    # Compute YoY % change per zip (12-month lag)
    zhvi = zhvi.sort_values(["zip5", "year", "month"])
    zhvi["zhvi_yoy"] = zhvi.groupby("zip5")["zhvi"].pct_change(12) * 100

    print(f"  Zillow: {zhvi['zip5'].nunique():,} zips, "
          f"{zhvi['year'].min()}-{zhvi['year'].max()}, "
          f"{len(zhvi):,} rows")
    return zhvi[["zip5", "year", "month", "zhvi", "zhvi_yoy"]]


# ─────────────────────────────────────────────────────────────────────────────
# 2. IRS Statistics of Income (SOI)
# ─────────────────────────────────────────────────────────────────────────────

IRS_KEEP_COLS = {
    "ZIPCODE": "zip5_raw",
    "N1":      "irs_num_returns",    # total returns filed
    "A00100":  "irs_total_agi",      # total AGI ($thousands)
    "A00200":  "irs_wages",          # total wages ($thousands)
    "A00900":  "irs_business_inc",   # business/professional income ($thousands)
    "N00200":  "irs_n_wage_returns", # returns with wages
}

def load_irs_soi(data_dir: str) -> pd.DataFrame:
    print("Loading IRS SOI 2011-2014...")
    frames = []
    year_map = {11: 2011, 12: 2012, 13: 2013, 14: 2014}

    for suffix, year in year_map.items():
        path = os.path.join(data_dir, f"irs_soi_{suffix:02d}.csv")
        if not os.path.exists(path):
            print(f"  WARNING: {path} not found, skipping")
            continue

        df = pd.read_csv(path, dtype=str, low_memory=False)
        df.columns = df.columns.str.strip().str.upper()  # normalize to UPPER

        # Keep columns that exist (IRS_KEEP_COLS already uses UPPER keys)
        keep = {k: v for k, v in IRS_KEEP_COLS.items() if k in df.columns}
        df = df[list(keep.keys())].rename(columns=keep)

        # Numeric conversion
        for c in list(keep.values()):
            if c != "zip5_raw":
                df[c] = pd.to_numeric(df[c], errors="coerce")

        df["zip5"] = zero_pad_zip(df["zip5_raw"])
        df["year"] = year
        df = df.drop(columns=["zip5_raw"])

        # agi_stub: IRS files use stubs 1-5 (income brackets), no all-total row.
        # Sum numeric columns across all stubs per zip to get zip-level totals.
        agg_cols = [c for c in df.columns if c not in ["zip5", "year"]]
        df = df.groupby(["zip5", "year"])[agg_cols].sum(min_count=1).reset_index()

        # Drop state/national aggregates (zip = 00000 or 99999)
        df = df[~df["zip5"].isin(["00000", "99999"])]

        # Derived: average AGI per return
        if "irs_num_returns" in df.columns and "irs_total_agi" in df.columns:
            df["irs_avg_agi"] = df["irs_total_agi"] / df["irs_num_returns"].replace(0, np.nan)

        frames.append(df)

    if not frames:
        print("  No IRS SOI files found.")
        return pd.DataFrame()

    irs = pd.concat(frames, ignore_index=True)

    # Expand annual → monthly
    irs = expand_annual_to_monthly(irs, "year")

    print(f"  IRS SOI: {irs['zip5'].nunique():,} zips, "
          f"{irs['year'].min()}-{irs['year'].max()}, {len(irs):,} rows (annual→monthly)")
    return irs


# ─────────────────────────────────────────────────────────────────────────────
# 3. Census ACS
# ─────────────────────────────────────────────────────────────────────────────

def load_acs(data_dir: str) -> pd.DataFrame:
    print("Loading Census ACS 2011-2014...")
    frames = []

    for year in range(2011, 2015):
        path = os.path.join(data_dir, f"acs_zcta_{year}.csv")
        if not os.path.exists(path):
            print(f"  WARNING: {path} not found, skipping")
            continue

        df = pd.read_csv(path, dtype={"zcta": str}, low_memory=False)
        df.columns = df.columns.str.strip()

        # Numeric conversion for all non-zcta columns
        for c in df.columns:
            if c != "zcta":
                df[c] = pd.to_numeric(df[c], errors="coerce")

        df["zip5"] = zero_pad_zip(df["zcta"])
        df["year"] = year
        df = df.drop(columns=["zcta"])

        # Derived rates
        if "labor_force" in df.columns and "unemployed" in df.columns:
            df["acs_unemployment_rate"] = (
                df["unemployed"] / df["labor_force"].replace(0, np.nan) * 100
            )
        if "total_pop" in df.columns and "below_poverty" in df.columns:
            df["acs_poverty_rate"] = (
                df["below_poverty"] / df["total_pop"].replace(0, np.nan) * 100
            )
        if "total_housing_units" in df.columns and "vacant_units" in df.columns:
            df["acs_vacancy_rate"] = (
                df["vacant_units"] / df["total_housing_units"].replace(0, np.nan) * 100
            )
        elif "vacant_units" in df.columns and "total_pop" in df.columns:
            # 2011 fallback: per capita vacancy proxy
            df["acs_vacancy_rate"] = np.nan  # not comparable; leave NaN

        if "total_pop" in df.columns and "bachelors_degree" in df.columns:
            df["acs_bachelors_rate"] = (
                df["bachelors_degree"] / df["total_pop"].replace(0, np.nan) * 100
            )

        # Rename base columns for clarity
        rename_map = {
            "median_hh_income": "acs_median_hh_income",
            "total_pop": "acs_total_pop",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

        # Drop raw intermediate columns to save space
        drop_cols = [c for c in ["labor_force", "employed", "unemployed",
                                  "below_poverty", "total_housing_units",
                                  "vacant_units", "bachelors_degree"]
                     if c in df.columns]
        df = df.drop(columns=drop_cols)

        frames.append(df)

    if not frames:
        print("  No ACS files found.")
        return pd.DataFrame()

    acs = pd.concat(frames, ignore_index=True)

    # Expand annual → monthly
    acs = expand_annual_to_monthly(acs, "year")

    print(f"  ACS: {acs['zip5'].nunique():,} ZCTAs, "
          f"{acs['year'].min()}-{acs['year'].max()}, {len(acs):,} rows (annual→monthly)")
    return acs


# ─────────────────────────────────────────────────────────────────────────────
# 4. BLS QCEW (optional — needs manual download)
# ─────────────────────────────────────────────────────────────────────────────

def load_bls_qcew(data_dir: str) -> pd.DataFrame:
    """
    Loads BLS QCEW county-level quarterly employment data if present.
    Expected layout: zip_data_raw/bls_qcew/<year>/county_<year>_<qtr>.csv
    Each file has columns: area_fips, own_code, industry_code, agglvl_code,
                            size_code, year, qtr, disclosure_code,
                            annual_avg_estabs, annual_avg_emplvl, total_annual_wages, ...

    Requires a HUD ZIP→county crosswalk at: zip_data_raw/hud_zip_county.csv
    Columns: zip, county (FIPS), res_ratio (residential address share)
    """
    qcew_dir = os.path.join(data_dir, "bls_qcew")
    if not os.path.isdir(qcew_dir):
        return pd.DataFrame()

    crosswalk_path = os.path.join(data_dir, "hud_zip_county.csv")
    if not os.path.exists(crosswalk_path):
        print("  BLS QCEW: found data dir but missing HUD ZIP→county crosswalk "
              f"({crosswalk_path}). Skipping.")
        return pd.DataFrame()

    print("Loading BLS QCEW (county-level quarterly)...")
    xwalk = pd.read_csv(crosswalk_path, dtype=str)
    xwalk.columns = xwalk.columns.str.lower()
    xwalk["zip5"] = zero_pad_zip(xwalk["zip"])
    xwalk["county_fips"] = xwalk["county"].str.zfill(5)
    if "res_ratio" in xwalk.columns:
        xwalk["res_ratio"] = pd.to_numeric(xwalk["res_ratio"], errors="coerce")
    else:
        xwalk["res_ratio"] = 1.0

    frames = []
    for fname in sorted(os.listdir(qcew_dir)):
        if not fname.endswith(".csv"):
            continue
        df = pd.read_csv(os.path.join(qcew_dir, fname), dtype=str, low_memory=False)
        df.columns = df.columns.str.lower().str.strip()

        # Keep only county-level private-sector totals (own=5, industry=10, agglvl=74)
        mask = (df.get("own_code", "").astype(str) == "5") & \
               (df.get("industry_code", "").astype(str) == "10") & \
               (df.get("agglvl_code", "").astype(str) == "74")
        df = df[mask].copy()

        numeric_cols = ["year", "qtr", "annual_avg_emplvl", "total_annual_wages",
                        "annual_avg_estabs"]
        for c in numeric_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        if "area_fips" in df.columns:
            df["county_fips"] = df["area_fips"].astype(str).str.zfill(5)
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    qcew = pd.concat(frames, ignore_index=True)

    # Quarter → months (Q1=Jan-Mar, Q2=Apr-Jun, Q3=Jul-Sep, Q4=Oct-Dec)
    qcew["start_month"] = (qcew["qtr"] - 1) * 3 + 1
    qtr_long = []
    for offset in range(3):
        tmp = qcew.copy()
        tmp["month"] = tmp["start_month"] + offset
        qtr_long.append(tmp)
    qcew = pd.concat(qtr_long, ignore_index=True)
    qcew["year"] = qcew["year"].astype(int)
    qcew["month"] = qcew["month"].astype(int)

    # Merge with crosswalk → zip level (weight by res_ratio)
    merged = qcew.merge(xwalk[["zip5", "county_fips", "res_ratio"]],
                        on="county_fips", how="inner")

    zip_qcew = (merged.groupby(["zip5", "year", "month"])
                .apply(lambda g: pd.Series({
                    "bls_avg_employment": np.average(
                        g["annual_avg_emplvl"].fillna(0),
                        weights=g["res_ratio"].fillna(1)),
                    "bls_avg_wages": np.average(
                        g["total_annual_wages"].fillna(0),
                        weights=g["res_ratio"].fillna(1)),
                }))
                .reset_index())

    print(f"  BLS QCEW: {zip_qcew['zip5'].nunique():,} zips merged from county level")
    return zip_qcew


# ─────────────────────────────────────────────────────────────────────────────
# 5. HUD Vacancy (optional — needs manual download)
# ─────────────────────────────────────────────────────────────────────────────

def load_hud_vacancy(data_dir: str) -> pd.DataFrame:
    """
    Loads HUD USPS quarterly vacancy data if present.
    Expected layout: zip_data_raw/hud_vacancy/hud_vacancy_<YYYY>Q<Q>.csv
    Columns: zip, total_units, vacant_total, vacant_res, ...

    Download from: https://www.huduser.gov/portal/datasets/usps_crosswalk.html
    (Tab-delimited quarterly files — free, no account needed)
    """
    hud_dir = os.path.join(data_dir, "hud_vacancy")
    if not os.path.isdir(hud_dir):
        return pd.DataFrame()

    print("Loading HUD Vacancy data...")
    frames = []
    for fname in sorted(os.listdir(hud_dir)):
        if not (fname.endswith(".csv") or fname.endswith(".txt")):
            continue
        # Try to parse year/quarter from filename: hud_vacancy_2012Q1.csv
        parts = fname.replace(".csv", "").replace(".txt", "").split("_")
        year, qtr = None, None
        for p in parts:
            if len(p) == 6 and p[:4].isdigit() and p[4] == "Q":
                year = int(p[:4])
                qtr = int(p[5])

        sep = "\t" if fname.endswith(".txt") else ","
        df = pd.read_csv(os.path.join(hud_dir, fname), sep=sep,
                         dtype=str, low_memory=False)
        df.columns = df.columns.str.lower().str.strip()

        if "zip" not in df.columns:
            continue
        df["zip5"] = zero_pad_zip(df["zip"])

        for c in ["total_units", "vacant_total", "vacant_res"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        if "total_units" in df.columns and "vacant_total" in df.columns:
            df["hud_vacancy_rate"] = (
                df["vacant_total"] / df["total_units"].replace(0, np.nan) * 100
            )

        if year is not None:
            df["year"] = year
            df["qtr"] = qtr
            # Expand quarter → 3 months
            start_month = (qtr - 1) * 3 + 1
            for m in range(start_month, start_month + 3):
                tmp = df[["zip5", "year", "hud_vacancy_rate"]].copy()
                tmp["month"] = m
                frames.append(tmp)

    if not frames:
        return pd.DataFrame()

    hud = (pd.concat(frames, ignore_index=True)
             .groupby(["zip5", "year", "month"])["hud_vacancy_rate"]
             .mean().reset_index())
    print(f"  HUD Vacancy: {hud['zip5'].nunique():,} zips")
    return hud


# ─────────────────────────────────────────────────────────────────────────────
# 6. Merge all sources into zip × year × month panel
# ─────────────────────────────────────────────────────────────────────────────

def build_panel(sources: list, start_year: int = 2000, end_year: int = 2024) -> pd.DataFrame:
    """
    Left-join all sources onto a base Zillow panel (largest coverage).
    Sources is a list of DataFrames, each with columns [zip5, year, month, ...].
    """
    print("\nMerging all sources into zip × year × month panel...")

    # Build base from union of all zip×year×month keys
    all_keys = set()
    for df in sources:
        if df is not None and len(df) > 0:
            keys = df[["zip5", "year", "month"]].drop_duplicates()
            all_keys.update(map(tuple, keys.values))

    base = pd.DataFrame(list(all_keys), columns=["zip5", "year", "month"])
    base = base[(base["year"] >= start_year) & (base["year"] <= end_year)]
    base = base.sort_values(["zip5", "year", "month"]).reset_index(drop=True)

    result = base.copy()
    for df in sources:
        if df is None or len(df) == 0:
            continue
        # Identify feature columns (not the key columns)
        feat_cols = [c for c in df.columns if c not in ["zip5", "year", "month"]]
        result = result.merge(df[["zip5", "year", "month"] + feat_cols],
                              on=["zip5", "year", "month"], how="left")

    n_feat = len([c for c in result.columns if c not in ["zip5", "year", "month"]])
    print(f"  Panel: {result['zip5'].nunique():,} unique zips, "
          f"{len(result):,} rows, {n_feat} features")
    nan_pct = result.drop(columns=["zip5", "year", "month"]).isna().mean() * 100
    print("  NaN % per feature:")
    for col, pct in nan_pct.items():
        print(f"    {col:35s}: {pct:5.1f}%")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="zip_data_raw",
                    help="Directory containing the downloaded zip-level CSV files")
    ap.add_argument("--out-dir",  default="zip_data_raw",
                    help="Where to write zip_features_panel.parquet")
    ap.add_argument("--start-year", type=int, default=2000)
    ap.add_argument("--end-year",   type=int, default=2024)
    args = ap.parse_args()

    if not os.path.isdir(args.data_dir):
        print(f"ERROR: {args.data_dir} not found.")
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)

    sources = []

    # --- Zillow ZHVI ---
    zhvi_path = os.path.join(args.data_dir, "zillow_zhvi_zip.csv")
    if os.path.exists(zhvi_path):
        zhvi_df = load_zillow(zhvi_path, args.start_year, args.end_year)
        sources.append(zhvi_df)
    else:
        print("WARNING: zillow_zhvi_zip.csv not found — skipping Zillow features")

    # --- IRS SOI ---
    irs_df = load_irs_soi(args.data_dir)
    if len(irs_df) > 0:
        sources.append(irs_df)

    # --- Census ACS ---
    acs_df = load_acs(args.data_dir)
    if len(acs_df) > 0:
        sources.append(acs_df)

    # --- BLS QCEW (optional) ---
    bls_df = load_bls_qcew(args.data_dir)
    if len(bls_df) > 0:
        sources.append(bls_df)
    else:
        print("  BLS QCEW: not available (see download instructions below)")

    # --- HUD Vacancy (optional) ---
    hud_df = load_hud_vacancy(args.data_dir)
    if len(hud_df) > 0:
        sources.append(hud_df)
    else:
        print("  HUD Vacancy: not available (see download instructions below)")

    if not sources:
        print("No data sources loaded. Exiting.")
        sys.exit(1)

    # --- Merge ---
    panel = build_panel(sources, args.start_year, args.end_year)

    # --- Save ---
    out_path = os.path.join(args.out_dir, "zip_features_panel.parquet")
    panel.to_parquet(out_path, index=False)
    print(f"\nSaved: {out_path}  ({os.path.getsize(out_path)/1e6:.1f} MB)")

    # --- Instructions for missing sources ---
    print("""
─────────────────────────────────────────────────────────────────────
MANUAL DOWNLOADS REQUIRED FOR COMPLETE ZIP-LEVEL COVERAGE
─────────────────────────────────────────────────────────────────────

1. BLS QCEW (Quarterly Census of Employment and Wages)
   - Go to: https://www.bls.gov/cew/downloadable-data-files.htm
   - Under "CSV Single Files by Area" → download county-level quarterly files
     for the years you need (2000-2014 recommended).
   - Place CSVs in:  zip_data_raw/bls_qcew/
   - Also download HUD ZIP→County crosswalk:
     https://www.huduser.gov/portal/datasets/usps_crosswalk.html
     → "ZIP-COUNTY" → save as zip_data_raw/hud_zip_county.csv
     (columns needed: zip, county, res_ratio)

2. HUD USPS Vacancy Data
   - Go to: https://www.huduser.gov/portal/datasets/usps_crosswalk.html
   - Click "USPS Vacancy Data" → download quarterly ZIP-level vacancy files
     (free, no login required for the raw files)
   - Place files in:  zip_data_raw/hud_vacancy/
   - Filename format expected: hud_vacancy_<YYYY>Q<Q>.csv

   OR use the API (requires free registration):
   https://www.huduser.gov/portal/dataset/uspszip-api.html

After placing files in the correct directories, re-run:
  python3.9 prepare_zip_features.py
─────────────────────────────────────────────────────────────────────
""")


if __name__ == "__main__":
    main()
