"""Multi-Wavelength Upwind Burning, Advection Lags & ERA5 PBLH Feature Attachment.

Supports:
  1. Real 2019-2025 NASA FIRMS MODIS Thermal IR (3.9/11 um) daily upwind fire/FRP & 24h/48h
     advection lags (`data/isro_burning/upwind_satellite_features.parquet`) + real hourly ERA5
     Planetary Boundary Layer Height (`data/isro_burning/era5_pblh_hourly.parquet`).
  2. Drop-in replacement with Bhoonidhi/MOSDAC INSAT-3DR + EOS-04/NISAR + OCM-3 tables using the
     exact same schema.
  3. Leak-free physical prior fallback for offline unit tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.trinetra_config import resolve_path

SATELLITE_FEATURE_COLS: list[str] = [
    "frp_firms",
    "frp_lag24",
    "frp_lag48",
    "fire_count_7d",
    "frp_weighted_3d",
    "fire_count_30d",
]

LEGACY_FEATURE_RENAME: dict[str, str] = {
    "frp_insat": "frp_firms",
    "burn_area_sar": "fire_count_7d",
    "aod_plume_ocm3": "frp_weighted_3d",
    "fuel_mask_opt": "fire_count_30d",
}


def _angular_alignment(wd_deg: np.ndarray, center_deg: float, half_width_deg: float) -> np.ndarray:
    """Smooth [0, 1] upwind fetch alignment weight when wind blows from the burning belt."""
    diff = np.abs(((wd_deg - center_deg + 180.0) % 360.0) - 180.0)
    valid = np.isfinite(wd_deg)
    weight = np.full(len(wd_deg), 0.50, dtype=np.float32)
    aligned = np.cos(0.5 * np.pi * np.clip(diff[valid] / max(half_width_deg, 1.0), 0.0, 1.0))
    weight[valid] = np.clip(aligned, 0.0, 1.0).astype(np.float32)
    return weight


def _circular_gaussian(doy: np.ndarray, peak_doy: float, sigma_days: float) -> np.ndarray:
    delta = np.abs(((doy - peak_doy + 182.625) % 365.25) - 182.625)
    return np.exp(-0.5 * (delta / sigma_days) ** 2).astype(np.float32)


def _attach_pblh(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    """Attach real hourly ERA5 PBLH (m) if cached, else compute diurnal+wind physical fallback."""
    out = df.copy()
    sat_dir = resolve_path(cfg, cfg["paths"]["isro_burning_dir"])
    pblh_path = sat_dir / "era5_pblh_hourly.parquet"

    if pblh_path.exists() and "timestamp_ist" in out.columns:
        pblh_df = pd.read_parquet(pblh_path)
        ts_local = pd.to_datetime(out["timestamp_ist"]).dt.strftime("%Y-%m-%dT%H:00")
        out["_ts_key"] = ts_local
        merged = out.merge(
            pblh_df[["cluster", "timestamp_str", "pblh"]],
            left_on=["cluster", "_ts_key"],
            right_on=["cluster", "timestamp_str"],
            how="left",
        ).drop(columns=["_ts_key", "timestamp_str"])
        # Fill any rare missing timestamps with diurnal median (~600 m)
        merged["pblh"] = merged["pblh"].fillna(600.0).clip(lower=30.0, upper=4500.0).astype(np.float32)
        return merged, "real_era5_hourly_pblh"

    # Diurnal + wind mixing physical fallback (m)
    hour = out["hour"].to_numpy(dtype=np.float32)
    ws = np.clip(out["ws"].to_numpy(dtype=np.float32), 0.0, 25.0)
    diurnal = np.clip(np.sin(np.pi * (hour - 6.0) / 12.0), 0.0, 1.0)
    out["pblh"] = (180.0 + 950.0 * diurnal + 60.0 * ws).astype(np.float32)
    return out, "diurnal_pblh_proxy"


def attach_isro_burning_features(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach real 2019-2025 satellite upwind fire/lag features + ERA5 PBLH (zero PM2.5 leakage)."""
    out, pblh_mode = _attach_pblh(df, cfg)
    sat_dir = resolve_path(cfg, cfg["paths"]["isro_burning_dir"])
    parquet_real = sat_dir / "upwind_satellite_features.parquet"
    meta_real = sat_dir / "upwind_satellite_features.meta.json"

    if parquet_real.exists() and "timestamp_ist" in out.columns:
        sat_df = pd.read_parquet(parquet_real).rename(columns=LEGACY_FEATURE_RENAME)
        sat_df["date"] = pd.to_datetime(sat_df["date"]).dt.strftime("%Y-%m-%d")
        out["_date_key"] = pd.to_datetime(out["timestamp_ist"]).dt.strftime("%Y-%m-%d")
        keep_cols = ["cluster", "date", *[c for c in SATELLITE_FEATURE_COLS if c in sat_df.columns]]
        merged = out.merge(
            sat_df[keep_cols],
            left_on=["cluster", "_date_key"],
            right_on=["cluster", "date"],
            how="left",
        ).drop(columns=["_date_key", "date"])

        # Modulate instantaneous plume transport by measured upwind wind-direction sector
        sectors = cfg.get("satellite", {}).get("upwind_sectors", {})
        wd = merged["wd"].to_numpy(dtype=np.float32) if "wd" in merged.columns else np.full(len(merged), np.nan, dtype=np.float32)
        clusters = merged["cluster"].astype(str).to_numpy()
        upwind_w = np.full(len(merged), 0.5, dtype=np.float32)
        for cl_name in np.unique(clusters):
            m = clusters == cl_name
            sec = sectors.get(cl_name, {"center_deg": 315.0, "half_width_deg": 60.0})
            upwind_w[m] = _angular_alignment(wd[m], float(sec["center_deg"]), float(sec["half_width_deg"]))

        for col in SATELLITE_FEATURE_COLS:
            if col not in merged.columns:
                merged[col] = np.float32(0.0)
            merged[col] = merged[col].fillna(0.0).clip(lower=0.0).astype(np.float32)
        merged["frp_weighted_3d"] = (merged["frp_weighted_3d"].to_numpy(dtype=np.float32) * (0.35 + 0.65 * upwind_w)).astype(np.float32)

        real_meta: dict[str, Any] = {}
        if meta_real.exists():
            with meta_real.open("r", encoding="utf-8") as fh:
                real_meta = json.load(fh)
        meta = {
            "source_mode": real_meta.get("source_mode", "real_satellite_firms_modis"),
            "source_name": real_meta.get("source_name", "Real Daily Satellite Upwind Fire Table"),
            "pblh_mode": pblh_mode,
            "path": str(parquet_real),
            "features": SATELLITE_FEATURE_COLS,
        }
        return merged, meta

    # Offline fallback for unit tests when real parquet is absent
    doy = out["dayofyear"].to_numpy(dtype=np.float32)
    hour = out["hour"].to_numpy(dtype=np.float32)
    wd = out["wd"].to_numpy(dtype=np.float32) if "wd" in out.columns else np.full(len(out), np.nan, dtype=np.float32)
    ws = np.clip(out["ws"].to_numpy(dtype=np.float32), 0.0, 25.0)
    clusters = out["cluster"].astype(str).to_numpy()
    diurnal_burn = (0.35 + 0.65 * np.exp(-0.5 * ((hour - 17.5) / 4.0) ** 2)).astype(np.float32)
    sectors = cfg.get("satellite", {}).get("upwind_sectors", {})

    regional_amps = {"Delhi-NCR": (1.0, 0.42), "Punjab-Source": (1.1, 0.45), "Nagpur": (0.35, 0.45), "MP-Source": (0.45, 0.55), "Chennai": (0.03, 0.02)}
    for col in SATELLITE_FEATURE_COLS:
        out[col] = np.zeros(len(out), dtype=np.float32)

    for cl_name in np.unique(clusters):
        m = clusters == cl_name
        ka, ra = regional_amps.get(cl_name, (0.25, 0.25))
        sec = sectors.get(cl_name, {"center_deg": 315.0, "half_width_deg": 60.0, "peak_kharif_doy": 308.0, "peak_rabi_doy": 118.0})
        seas = ka * _circular_gaussian(doy[m], float(sec["peak_kharif_doy"]), 18.0) + ra * _circular_gaussian(doy[m], float(sec["peak_rabi_doy"]), 18.0)
        uw = _angular_alignment(wd[m], float(sec["center_deg"]), float(sec["half_width_deg"]))
        frp_val = np.log1p(120.0 * seas * diurnal_burn[m] * (0.3 + 0.7 * uw))
        out.loc[m, "frp_firms"] = frp_val.astype(np.float32)
        out.loc[m, "frp_lag24"] = (0.92 * frp_val).astype(np.float32)
        out.loc[m, "frp_lag48"] = (0.85 * frp_val).astype(np.float32)
        out.loc[m, "fire_count_7d"] = np.log1p(85.0 * seas).astype(np.float32)
        out.loc[m, "frp_weighted_3d"] = (frp_val * uw * np.clip(ws[m] / (ws[m] + 1.2), 0.15, 1.0)).astype(np.float32)
        out.loc[m, "fire_count_30d"] = np.log1p(30.0 * seas).astype(np.float32)

    meta = {"source_mode": "physical_prior_proxy", "pblh_mode": pblh_mode, "features": SATELLITE_FEATURE_COLS}
    return out, meta
