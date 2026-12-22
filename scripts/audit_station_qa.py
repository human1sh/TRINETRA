#!/usr/bin/env python3
"""Real CPCB station data-quality, missingness, flatline & outlier audit for TRINETRA.

Scans `data/cpcb/processed/trinetra_hourly_2019_2025.parquet` and reports:
  - Total rows, stations, date span
  - Per-column missingness (%)
  - Per-station PM2.5 missingness, flatline run fraction (>= 6 identical consecutive hrs),
    and extreme outlier rate (> 999 ug/m^3 or < 0)
  - Worst 10 stations flagged for maintenance/QA review

Saves: outputs/trinetra/reports/station_qa_audit.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parquet_path = ROOT / "data" / "cpcb" / "processed" / "trinetra_hourly_2019_2025.parquet"
    df = pd.read_parquet(parquet_path)

    # Identify key columns flexibly
    st_col = next((c for c in ("station_id", "station", "station_name") if c in df.columns), None)
    pm_col = next((c for c in ("pm25", "PM2.5", "pm2_5") if c in df.columns), None)
    ts_col = next((c for c in ("timestamp", "datetime", "date") if c in df.columns), None)
    if pm_col is None or st_col is None:
        raise ValueError(f"Expected station and pm25 columns, got: {list(df.columns)[:20]}")

    col_missing = {
        c: round(float(df[c].isna().mean() * 100.0), 2)
        for c in df.columns
        if df[c].isna().any()
    }

    station_rows = []
    if ts_col is not None:
        df = df.sort_values([st_col, ts_col])
    for sid, g in df.groupby(st_col, sort=False):
        s = g[pm_col]
        miss_pct = float(s.isna().mean() * 100.0)
        vals = s.to_numpy(dtype=np.float64)
        fin = np.isfinite(vals)
        n_fin = int(fin.sum())
        outliers = int(((vals[fin] < 0.0) | (vals[fin] > 999.0)).sum()) if n_fin else 0
        # Flatline: >= 6 consecutive identical finite readings
        flat_hrs = 0
        if n_fin >= 6:
            eq = (vals[1:] == vals[:-1]) & fin[1:] & fin[:-1]
            # Count points inside runs of length >= 5 diffs (6 hrs)
            run = 0
            for flag in eq:
                if flag:
                    run += 1
                    if run == 5:
                        flat_hrs += 6
                    elif run > 5:
                        flat_hrs += 1
                else:
                    run = 0
        station_rows.append(
            {
                "station": str(sid),
                "n_rows": int(len(g)),
                "pm25_missing_pct": round(miss_pct, 2),
                "flatline_6h_pct": round(100.0 * flat_hrs / max(1, n_fin), 2),
                "outlier_pct": round(100.0 * outliers / max(1, n_fin), 3),
                "pm25_median": round(float(np.nanmedian(vals)), 2) if n_fin else None,
            }
        )

    flagged = sorted(
        station_rows,
        key=lambda r: (r["flatline_6h_pct"] + r["pm25_missing_pct"] + 5.0 * r["outlier_pct"]),
        reverse=True,
    )
    payload = {
        "source": str(parquet_path.relative_to(ROOT)),
        "total_rows": int(len(df)),
        "n_stations": int(len(station_rows)),
        "columns_with_missing": col_missing,
        "global_pm25_missing_pct": round(float(df[pm_col].isna().mean() * 100.0), 2),
        "median_station_flatline_6h_pct": round(float(np.median([r["flatline_6h_pct"] for r in station_rows])), 2),
        "stations_with_gt1pct_flatlines": int(sum(1 for r in station_rows if r["flatline_6h_pct"] > 1.0)),
        "stations_with_outliers": int(sum(1 for r in station_rows if r["outlier_pct"] > 0.0)),
        "top10_qa_flagged_stations": flagged[:10],
    }
    out_path = ROOT / "outputs" / "trinetra" / "reports" / "station_qa_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
