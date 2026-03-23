#!/usr/bin/env python3
"""
fetch_fred_data.py
==================
Downloads macro time-series from FRED using direct CSV URLs (no API key,
no pandas_datareader dependency). Saves results as macro_data.parquet.

Run:
  python fetch_fred_data.py --out-dir results_extended_macro
"""

import argparse
import io
import os
import time

import numpy as np
import pandas as pd
import requests

SERIES = {
    "UNRATE":          "national_unemployment",
    "PRIME":           "prime_rate",
    "BAA10Y":          "baa_10y_spread",
    "GDPC1":           "real_gdp",
    "COMREPUSQ159N":   "cre_price_index",
}

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


def fetch_series(series_id: str, start: str = "1990-01-01", end: str = "2024-12-31") -> pd.Series:
    url = FRED_CSV.format(series=series_id)
    print(f"  GET {url}")
    r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), parse_dates=["DATE"], index_col="DATE")
    df = df.replace(".", np.nan)
    df = df.astype(float)
    s = df.iloc[:, 0]
    s = s.loc[start:end]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results_extended_macro")
    ap.add_argument("--start",   default="1990-01-01")
    ap.add_argument("--end",     default="2024-12-31")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    frames = []
    for code, name in SERIES.items():
        try:
            s = fetch_series(code, args.start, args.end)
            s.name = name
            frames.append(s)
            print(f"    {code} ({name}): {len(s)} obs, "
                  f"{s.index[0].date()} → {s.index[-1].date()}")
            time.sleep(0.3)  # be polite to FRED
        except Exception as ex:
            print(f"    {code} ({name}): FAILED — {ex}")

    if not frames:
        print("No data downloaded.")
        return

    macro = pd.concat(frames, axis=1)
    macro = macro.resample("MS").last().ffill()

    if "real_gdp" in macro.columns:
        macro["gdp_growth_yoy"] = macro["real_gdp"].pct_change(4) * 100
    if "cre_price_index" in macro.columns:
        macro["cre_growth_yoy"] = macro["cre_price_index"].pct_change(4) * 100

    macro.index.name = "date"
    print(f"\nMacro panel: {len(macro)} monthly rows × {macro.shape[1]} columns")
    print(f"Columns: {list(macro.columns)}")

    out = os.path.join(args.out_dir, "macro_data.parquet")
    macro.to_parquet(out)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
