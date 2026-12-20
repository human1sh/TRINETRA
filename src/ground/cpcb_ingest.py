"""Self-contained all-India CPCB CAAQM 2019-2025 ingestor (HTTP Range Parquet pushdown).

Source: Vonter/india-cpcb-aqi GitHub Releases (official CPCB CAAQM 15-min repository mirror).
Uses Parquet row-group min/max statistics on (State, City) plus column pruning to fetch only
configured Indian urban clusters over HTTP Range requests, then aggregates to hourly IST
with physical plausibility QA/QC bounds.
"""

from __future__ import annotations

import io
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from src.trinetra_config import resolve_path

RAW_TO_CANONICAL_COLUMNS: dict[str, str] = {
    "Station ID": "station_id",
    "State": "state",
    "City": "city",
    "Station Name": "station_name",
    "Timestamp": "timestamp_utc",
    "PM2.5 (µg/m³)": "pm25",
    "PM10 (µg/m³)": "pm10",
    "NO2 (µg/m³)": "no2",
    "SO2 (µg/m³)": "so2",
    "CO (mg/m³)": "co",
    "Ozone (µg/m³)": "ozone",
    "AT (°C)": "at",
    "RH (%)": "rh",
    "WS (m/s)": "ws",
    "WD (deg)": "wd",
    "SR (W/mt2)": "sr",
}

NUMERIC_COLS: list[str] = [
    "pm25", "pm10", "no2", "so2", "co", "ozone", "at", "rh", "ws", "wd", "sr",
]


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP Range requests with retries."""

    def __init__(self, url: str, size: int, timeout: int = 45, max_retries: int = 4) -> None:
        self.url = url
        self.size = size
        self.pos = 0
        self.timeout = timeout
        self.max_retries = max_retries
        self.bytes_read = 0
        self.requests_count = 0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "TRINETRA/2.0"})

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.pos + n - 1, self.size - 1)
        if self.pos > end:
            return b""

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={self.pos}-{end}"},
                    timeout=self.timeout,
                )
                if resp.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status_code} for range {self.pos}-{end}")
                data = resp.content
                self.pos += len(data)
                self.bytes_read += len(data)
                self.requests_count += 1
                return data
            except Exception as exc:  # pragma: no cover
                last_err = exc
                time.sleep(min(2.0 ** attempt, 8.0))
        raise RuntimeError(f"HTTP range read failed after {self.max_retries} attempts: {last_err}")

    def close(self) -> None:
        self.session.close()
        super().close()


def _build_cluster_lookup(cfg: dict[str, Any]) -> tuple[dict[str, set[str]], dict[str, str]]:
    """Build state -> cities map and city -> cluster label map from config."""
    state_to_cities: dict[str, set[str]] = {}
    city_to_cluster: dict[str, str] = {}
    for cluster_name, spec in cfg["data"]["region_clusters"].items():
        if "state_cities" in spec:
            for st, cities in spec["state_cities"].items():
                state_to_cities.setdefault(st, set()).update(cities)
                for c in cities:
                    city_to_cluster[c] = cluster_name
        else:
            st = spec["state"]
            cities = spec["cities"]
            state_to_cities.setdefault(st, set()).update(cities)
            for c in cities:
                city_to_cluster[c] = cluster_name
    return state_to_cities, city_to_cluster


def _select_matching_row_groups(
    pf: pq.ParquetFile,
    state_to_cities: dict[str, set[str]],
) -> list[int]:
    """Use Parquet row-group min/max statistics on State/City to prune irrelevant row groups."""
    schema_names = pf.schema_arrow.names
    state_idx = schema_names.index("State") if "State" in schema_names else None
    city_idx = schema_names.index("City") if "City" in schema_names else None
    target_states = set(state_to_cities.keys())
    target_cities = {c for cs in state_to_cities.values() for c in cs}

    matched: list[int] = []
    for rg_i in range(pf.metadata.num_row_groups):
        rg = pf.metadata.row_group(rg_i)
        keep = True
        if state_idx is not None:
            stats = rg.column(state_idx).statistics
            if stats is not None and stats.has_min_max:
                mn, mx = str(stats.min).strip(), str(stats.max).strip()
                if not any(mn <= st <= mx for st in target_states):
                    keep = False
        if keep and city_idx is not None:
            stats = rg.column(city_idx).statistics
            if stats is not None and stats.has_min_max:
                mn, mx = str(stats.min).strip(), str(stats.max).strip()
                if not any(mn <= ct <= mx for ct in target_cities):
                    keep = False
        if keep:
            matched.append(rg_i)
    return matched


def aggregate_subhourly_to_hourly(
    raw_df: pd.DataFrame,
    tz_name: str,
    min_subhourly_obs: int,
    bounds: dict[str, list[float]],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply physical plausibility bounds and aggregate 15-min readings to hourly IST."""
    df = raw_df.copy()
    glitch_counts: dict[str, int] = {}
    for col in NUMERIC_COLS:
        if col not in df.columns:
            df[col] = np.nan
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if col in bounds:
            lo, hi = float(bounds[col][0]), float(bounds[col][1])
            bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
            glitch_counts[col] = int(bad.sum())
            df.loc[bad, col] = np.nan

    ts = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
    df = df.loc[ts.notna()].copy()
    df["timestamp_ist"] = ts.loc[ts.notna()].dt.tz_convert(tz_name).dt.floor("h")

    group_cols = ["cluster", "state", "city", "station_id", "station_name", "timestamp_ist"]
    agg_dict: dict[str, Any] = {c: "mean" for c in NUMERIC_COLS}
    agg_dict["timestamp_utc"] = "count"

    hourly = df.groupby(group_cols, observed=True, as_index=False).agg(agg_dict)
    hourly = hourly.rename(columns={"timestamp_utc": "n_subhourly"})
    hourly = hourly.loc[hourly["n_subhourly"] >= min_subhourly_obs].reset_index(drop=True)

    dt_ist = hourly["timestamp_ist"]
    hourly["year"] = dt_ist.dt.year.astype(np.int16)
    hourly["month"] = dt_ist.dt.month.astype(np.int8)
    hourly["day"] = dt_ist.dt.day.astype(np.int8)
    hourly["hour"] = dt_ist.dt.hour.astype(np.int8)
    hourly["dayofweek"] = dt_ist.dt.dayofweek.astype(np.int8)
    hourly["dayofyear"] = dt_ist.dt.dayofyear.astype(np.int16)
    return hourly, glitch_counts


def ingest_year(cfg: dict[str, Any], year: int, force: bool = False) -> tuple[Path, dict[str, Any]]:
    """Ingest one year of CPCB CAAQM data (or reuse cached hourly parquet)."""
    raw_dir = resolve_path(cfg, cfg["paths"]["cpcb_raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / f"cpcb_hourly_{year}.parquet"
    meta_path = raw_dir / f"cpcb_hourly_{year}.meta.json"

    existing_df: pd.DataFrame | None = None
    existing_clusters: set[str] = set()
    if not force and out_path.exists() and meta_path.exists():
        existing_df = pd.read_parquet(out_path)
        existing_clusters = set(existing_df["cluster"].astype(str).unique().tolist())
        desired_clusters = set(cfg["data"]["region_clusters"].keys())
        if desired_clusters.issubset(existing_clusters):
            with meta_path.open("r", encoding="utf-8") as fh:
                meta = json.load(fh)
            meta["from_cache"] = True
            return out_path, meta

    t0 = time.perf_counter()
    url = cfg["data"]["base_url"].format(year=year)
    head = requests.head(url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    final_url = head.url
    remote_size = int(head.headers["Content-Length"])

    # Only download clusters missing from cache (or all if force=True)
    if existing_df is not None and not force:
        missing_cfg = {
            "data": {
                "region_clusters": {
                    k: v for k, v in cfg["data"]["region_clusters"].items() if k not in existing_clusters
                }
            }
        }
        state_to_cities, city_to_cluster = _build_cluster_lookup(missing_cfg)
    else:
        state_to_cities, city_to_cluster = _build_cluster_lookup(cfg)
    target_pairs = {(st, ct) for st, cts in state_to_cities.items() for ct in cts}

    http_file = HTTPRangeFile(final_url, remote_size)
    try:
        pf = pq.ParquetFile(http_file)
        available_cols = [c for c in RAW_TO_CANONICAL_COLUMNS if c in pf.schema_arrow.names]
        matched_rgs = _select_matching_row_groups(pf, state_to_cities)

        frames: list[pd.DataFrame] = []
        raw_rows_scanned = 0
        raw_rows_matched = 0

        for rg_idx in matched_rgs:
            df_rg = pf.read_row_group(rg_idx, columns=available_cols).to_pandas()
            raw_rows_scanned += len(df_rg)
            df_rg["State"] = df_rg["State"].astype(str).str.strip()
            df_rg["City"] = df_rg["City"].astype(str).str.strip()
            mask = [p in target_pairs for p in zip(df_rg["State"], df_rg["City"])]
            sub = df_rg.loc[mask].copy()
            if sub.empty:
                continue
            raw_rows_matched += len(sub)
            sub = sub.rename(columns={k: v for k, v in RAW_TO_CANONICAL_COLUMNS.items() if k in sub.columns})
            sub["cluster"] = sub["city"].map(city_to_cluster)
            frames.append(sub)

        bytes_downloaded = http_file.bytes_read
        http_requests = http_file.requests_count
        total_rgs = pf.metadata.num_row_groups
    finally:
        http_file.close()

    if frames:
        raw_df = pd.concat(frames, ignore_index=True)
        hourly_df, glitch_counts = aggregate_subhourly_to_hourly(
            raw_df,
            tz_name=cfg["data"]["timezone"],
            min_subhourly_obs=int(cfg["data"]["min_subhourly_obs"]),
            bounds=cfg["data"]["bounds"],
        )
        hourly_df = hourly_df.loc[hourly_df["year"] == year].reset_index(drop=True)
    else:
        hourly_df = pd.DataFrame()
        glitch_counts = {}

    if existing_df is not None and not force:
        hourly_df = pd.concat([existing_df, hourly_df], ignore_index=True)
        hourly_df = hourly_df.drop_duplicates(subset=["station_id", "timestamp_ist"]).reset_index(drop=True)

    hourly_df.to_parquet(out_path, index=False, compression="snappy")
    elapsed_sec = round(time.perf_counter() - t0, 2)

    year_meta = {
        "year": year,
        "source_url": url,
        "remote_file_mb": round(remote_size / 1e6, 2),
        "downloaded_mb": round(bytes_downloaded / 1e6, 2),
        "savings_pct": round(100.0 * (1.0 - bytes_downloaded / max(remote_size, 1)), 2),
        "http_requests": http_requests,
        "row_groups_matched": len(matched_rgs),
        "row_groups_total": total_rgs,
        "raw_rows_scanned": raw_rows_scanned,
        "raw_rows_matched": raw_rows_matched,
        "hourly_rows": len(hourly_df),
        "unique_stations": int(hourly_df["station_id"].nunique()) if not hourly_df.empty else 0,
        "glitch_counts_masked": glitch_counts,
        "elapsed_sec": elapsed_sec,
        "from_cache": False,
        "ingested_at_utc": datetime.now(UTC).isoformat(),
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(year_meta, fh, indent=2)
    return out_path, year_meta


def ingest_all_years(
    cfg: dict[str, Any],
    years: list[int] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Build the unified 2019-2025 hourly CPCB panel and write ingestion manifest."""
    target_years = years if years is not None else [int(y) for y in cfg["data"]["years"]]
    processed_dir = resolve_path(cfg, cfg["paths"]["cpcb_processed_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    yearly_frames: list[pd.DataFrame] = []
    yearly_summaries: list[dict[str, Any]] = []

    for yr in target_years:
        path, meta = ingest_year(cfg, yr, force=force)
        yearly_summaries.append(meta)
        yearly_frames.append(pd.read_parquet(path))
        status = "cached" if meta["from_cache"] else f"downloaded {meta['downloaded_mb']} MB"
        print(f"[cpcb-ingest] {yr}: {meta['hourly_rows']:,} rows, {meta['unique_stations']} stations ({status})")

    unified = pd.concat(yearly_frames, ignore_index=True)
    unified = unified.drop_duplicates(subset=["station_id", "timestamp_ist"]).sort_values(
        ["cluster", "station_id", "timestamp_ist"]
    ).reset_index(drop=True)

    unified_path = processed_dir / "trinetra_hourly_2019_2025.parquet"
    unified.to_parquet(unified_path, index=False, compression="snappy")

    manifest = {
        "source_name": cfg["data"]["source_name"],
        "years": target_years,
        "unified_parquet": str(unified_path),
        "total_hourly_rows": int(len(unified)),
        "unique_stations": int(unified["station_id"].nunique()),
        "rows_by_cluster": {str(k): int(v) for k, v in unified["cluster"].value_counts().items()},
        "total_remote_mb": round(sum(float(m.get("remote_file_mb", 0.0)) for m in yearly_summaries), 2),
        "total_downloaded_mb": round(sum(float(m.get("downloaded_mb", 0.0)) for m in yearly_summaries), 2),
        "yearly_summaries": yearly_summaries,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    with (reports_dir / "cpcb_ingestion_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest
