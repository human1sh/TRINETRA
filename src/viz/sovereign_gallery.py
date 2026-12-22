"""Comprehensive Sovereign ISRO & Multi-City Publication Figure Gallery (Figures 10-19).

Generates:
  10_isro_insat3dr_india_multiwavelength.png : Real MOSDAC INSAT-3DR HDF5 (VIS, SWIR, MIR 3.9um, TIR1 10.8um)
  11_isro_bhoonidhi_nagpur_stack.png         : Real Bhoonidhi 5-Sensor Sovereign Stack over Nagpur
  12_isro_bhoonidhi_delhi_stack.png          : Real Bhoonidhi 5-Sensor Sovereign Stack over Delhi-NCR
  13_isro_real_liss3_topic15_mosaic.png      : Real ISRO Resourcesat-2 LISS-III (topic15/) radiometric norm
  14_all_cities_wind_roses.png               : 5-City Directional PM2.5 Pollution Wind Roses
  15_all_cities_seasonal_pblh.png            : 5-City Monthly PM2.5 vs. Real ERA5 PBLH Curves
  16_nagpur_executive_pitch.png              : 4-Panel Nagpur Pitch Brief (NCAP, MP->Nagpur lag, 2025 CI, Wind Rose)
  17_delhi_conformal_episode.png             : 2025 Delhi-NCR Oct-Nov Parali Episode + 90% Split Conformal Band
  18_punjab_source_satellite_map.png         : Dedicated Punjab-Source VIIRS + FIRMS Thermal IR Map
  19_mp_source_satellite_map.png             : Dedicated MP-Source VIIRS + FIRMS Thermal IR Map
"""

from __future__ import annotations

import glob
import io
import json
from pathlib import Path
from typing import Any

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import requests
from PIL import Image
from rasterio.enums import Resampling

from src.eval.attribution import load_saved_trinetra_pinn
from src.fusion.pinn import predict_torch_batched
from src.ground.features import LeakFreePreprocessor
from src.ground.splits import build_temporal_split, load_modeling_panel
from src.radiometric import pif_linear_regression
from src.trinetra_config import resolve_path
from src.viz.satellite_maps import fetch_gibs_true_color


def _norm_img(arr: np.ndarray, p_lo: float = 2.0, p_hi: float = 98.0) -> np.ndarray:
    a = arr.astype(np.float32)
    valid = a[np.isfinite(a) & (a > 0)]
    if valid.size == 0:
        return np.zeros_like(a)
    lo, hi = np.percentile(valid, [p_lo, p_hi])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def plot_insat3dr_hdf5_panel(cfg: dict[str, Any]) -> str | None:
    """Plot real MOSDAC INSAT-3DR multi-wavelength bands (VIS, SWIR, MIR 3.9um, TIR1 10.8um) over India."""
    mosdac_dir = resolve_path(cfg, "data/isro_sovereign/mosdac_insat3dr")
    figs_dir = resolve_path(cfg, cfg["paths"]["figures_dir"])
    figs_dir.mkdir(parents=True, exist_ok=True)
    h5_files = sorted(mosdac_dir.glob("*.h5"))
    if not h5_files:
        return None

    # Use first available granule (Nov 2024 Kharif or Apr 2025 Nagpur)
    h5_path = h5_files[0]
    with h5py.File(h5_path, "r") as hf:
        keys = set(hf.keys())
        # INSAT-3DR L1B standard datasets: IMG_VIS, IMG_SWIR, IMG_MIR, IMG_TIR1
        def _read_band(name: str) -> np.ndarray | None:
            if name not in keys:
                return None
            raw = hf[name][0] if hf[name].ndim == 3 else hf[name][:]
            arr = np.asarray(raw, dtype=np.float32)
            # Crop central Indian subcontinent window from full-disk Mercator/Geo grid
            h, w = arr.shape
            r0, r1 = int(h * 0.14), int(h * 0.56)
            c0, c1 = int(w * 0.30), int(w * 0.72)
            return arr[r0:r1, c0:c1]

        vis = _read_band("IMG_VIS")
        swir = _read_band("IMG_SWIR")
        mir = _read_band("IMG_MIR")
        tir1 = _read_band("IMG_TIR1")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.0))
    panels = [
        (axes[0, 0], vis, "gray", "1. INSAT-3DR Visible (0.55–0.75 µm)\nClouds, smog & continental reflectance"),
        (axes[0, 1], swir, "cividis", "2. INSAT-3DR SWIR (1.55–1.70 µm)\nMoisture, bare soil & haze separation"),
        (axes[1, 0], mir, "inferno", "3. INSAT-3DR Mid-Wave IR — MIR (3.8–4.0 µm)\nSensitive to active fire heat day & night"),
        (axes[1, 1], tir1, "magma_r", "4. INSAT-3DR Thermal IR — TIR1 (10.3–11.3 µm)\nLand surface temperature & storm tops"),
    ]
    for ax, arr, cmap, title in panels:
        if arr is not None:
            ax.imshow(_norm_img(arr), cmap=cmap)
        else:
            ax.set_facecolor("#111827")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    fig.suptitle(
        f"100% Sovereign ISRO MOSDAC — Real INSAT-3DR Full-Disk Multi-Wavelength Granule\nFile: {h5_path.name}",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path = figs_dir / "10_isro_insat3dr_india_multiwavelength.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"[gallery] Saved {out_path.name}")

    # Figure 20: Side-by-side Sovereign ISRO INSAT-3DR Seasonal Comparison (Nov 2024 vs Apr 2025)
    if len(h5_files) >= 2:
        nov_p = next((p for p in h5_files if "2024_11_18" in p.name), h5_files[0])
        apr_p = next((p for p in h5_files if "2025_04_24" in p.name), h5_files[1])

        def _extract_vis_and_diff(hp: Path) -> tuple[np.ndarray, np.ndarray]:
            with h5py.File(hp, "r") as hf:
                v = np.asarray(hf["IMG_VIS"][0], dtype=np.float32)
                m = np.asarray(hf["IMG_MIR"][0], dtype=np.float32)
                t = np.asarray(hf["IMG_TIR1"][0], dtype=np.float32)
            h, w = v.shape
            sl = (slice(int(h * 0.14), int(h * 0.56)), slice(int(w * 0.30), int(w * 0.72)))
            # MIR - TIR1 highlights active thermal anomalies & hot dry surfaces through smoke
            diff = _norm_img(m[sl]) - _norm_img(t[sl])
            return _norm_img(v[sl]), diff

        v_nov, d_nov = _extract_vis_and_diff(nov_p)
        v_apr, d_apr = _extract_vis_and_diff(apr_p)

        fig2, ax2 = plt.subplots(2, 2, figsize=(12.5, 10.0))
        ax2[0, 0].imshow(v_nov, cmap="gray")
        ax2[0, 0].set_title("Nov 18, 2024 — INSAT-3DR Visible\nDense Kharif Parali Smog Across IGP", fontsize=10, fontweight="bold")
        ax2[0, 0].axis("off")

        ax2[0, 1].imshow(v_apr, cmap="gray")
        ax2[0, 1].set_title("Apr 24, 2025 — INSAT-3DR Visible\nClear Dry Central India (Nagpur / MP Fire Peak)", fontsize=10, fontweight="bold")
        ax2[0, 1].axis("off")

        ax2[1, 0].imshow(d_nov, cmap="RdYlBu_r", vmin=-0.45, vmax=0.45)
        ax2[1, 0].set_title("Nov 18, 2024 — INSAT-3DR Thermal Anomaly (MIR − TIR1)\nNorth India Smog-Trapped Thermal Contrast", fontsize=10, fontweight="bold")
        ax2[1, 0].axis("off")

        ax2[1, 1].imshow(d_apr, cmap="RdYlBu_r", vmin=-0.45, vmax=0.45)
        ax2[1, 1].set_title("Apr 24, 2025 — INSAT-3DR Thermal Anomaly (MIR − TIR1)\nIntense Central India / Vidarbha Pre-Monsoon Heat & Fires", fontsize=10, fontweight="bold")
        ax2[1, 1].axis("off")

        fig2.suptitle(
            "100% Sovereign ISRO MOSDAC INSAT-3DR — Seasonal Contrast (Nov Kharif IGP vs. Apr Rabi/Nagpur)",
            fontsize=11.8,
            fontweight="bold",
        )
        fig2.tight_layout(rect=[0, 0, 1, 0.96])
        p20 = figs_dir / "20_isro_insat3dr_nov_vs_apr_thermal.png"
        fig2.savefig(p20, dpi=160)
        plt.close(fig2)
        print(f"[gallery] Saved {p20.name}")

    return str(out_path)


def plot_bhoonidhi_city_stacks(cfg: dict[str, Any]) -> list[str]:
    """Plot real Bhoonidhi 5-sensor sovereign ISRO stacks for Nagpur and Delhi-NCR."""
    bdir = resolve_path(cfg, "data/isro_sovereign/bhoonidhi")
    mpath = bdir / "bhoonidhi_manifest.json"
    figs_dir = resolve_path(cfg, cfg["paths"]["figures_dir"])
    figs_dir.mkdir(parents=True, exist_ok=True)
    if not mpath.exists():
        return []

    catalog = json.loads(mpath.read_text(encoding="utf-8"))
    sensor_titles = [
        ("ResourceSat-2A_LISS3_L2", "Resourcesat-2A LISS-III\nOptical + SWIR (23.5 m)"),
        ("EOS-04_SAR-MRS_L2B", "EOS-04 (RISAT-1A)\nC-Band SAR (5.6 cm)"),
        ("NISAR_SSAR_GCOV", "NISAR S-Band SAR\n(9.4 cm Canopy-Penetrating)"),
        ("EOS-06_OCM-LAC_AOD_8day_500m", "EOS-06 OCM-3\nAerosol Optical Depth (500 m)"),
        ("CartoSat-1_PAN_CartoDEM_30m", "Cartosat-1 CartoDEM\nElevation Prior (30 m)"),
    ]

    generated: list[str] = []
    for city, fname in [("Nagpur", "11_isro_bhoonidhi_nagpur_stack.png"), ("Delhi-NCR", "12_isro_bhoonidhi_delhi_stack.png")]:
        c_entries = catalog.get("cities", {}).get(city, {})
        avail = [(col, title, c_entries[col]) for col, title in sensor_titles if col in c_entries and c_entries[col].get("thumbnail_path")]
        if not avail:
            continue
        fig, axes = plt.subplots(1, len(avail), figsize=(3.6 * len(avail), 4.6))
        if len(avail) == 1:
            axes = [axes]
        for ax, (col, title, meta) in zip(axes, avail):
            tp = Path(meta["thumbnail_path"])
            if tp.exists():
                img = np.asarray(Image.open(tp).convert("RGB"))
                ax.imshow(img)
            ax.set_title(f"{title}\n({str(meta.get('datetime',''))[:10]})", fontsize=8.8, fontweight="bold")
            ax.axis("off")
        fig.suptitle(
            f"100% Sovereign ISRO Bhoonidhi 5-Sensor Stack — {city}",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.90])
        out_path = figs_dir / fname
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
        generated.append(str(out_path))
        print(f"[gallery] Saved {out_path.name}")
    return generated


def plot_real_topic15_liss3(cfg: dict[str, Any]) -> str | None:
    """Render real multi-season ISRO Resourcesat-2 LISS-III radiometric normalization from topic15/."""
    figs_dir = resolve_path(cfg, cfg["paths"]["figures_dir"])
    figs_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted(glob.glob(str(resolve_path(cfg, "topic15/*.img"))))
    if len(imgs) < 2:
        return None

    # Pick two different dates (e.g. Feb 2019 vs May 2018 or Dec 2022)
    ref_p = imgs[0]
    tgt_p = next((p for p in imgs if "18May18" in p or "01Dec22" in p), imgs[-1])

    def _read_preview(path: str, size: int = 512) -> np.ndarray:
        with rasterio.open(path) as ds:
            # LISS-III bands: B2(G), B3(R), B4(NIR) -> False Color Composite [NIR, R, G]
            bands = [3, 2, 1] if ds.count >= 3 else [1, 1, 1]
            arr = ds.read(bands, out_shape=(3, size, size), resampling=Resampling.bilinear).astype(np.float32)
        arr = np.transpose(arr, (1, 2, 0))
        return _norm_img(arr)

    ref = _read_preview(ref_p)
    tgt = _read_preview(tgt_p)
    mask = (ref.sum(axis=-1) > 0.05) & (tgt.sum(axis=-1) > 0.05)
    normed_chw = pif_linear_regression(
        np.transpose(tgt, (2, 0, 1)),
        np.transpose(ref, (2, 0, 1)),
        mask,
    )
    normed = np.clip(np.transpose(normed_chw, (1, 2, 0)), 0.0, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    axes[0].imshow(ref)
    axes[0].set_title(f"Reference ISRO LISS-III\n{Path(ref_p).name[:28]}", fontsize=9.2, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(tgt)
    axes[1].set_title(f"Target Season ISRO LISS-III (Raw)\n{Path(tgt_p).name[:28]}", fontsize=9.2, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(normed)
    axes[2].set_title("PIF Radiometrically Normalized\n(Aligned to Reference Reflectance)", fontsize=9.2, fontweight="bold")
    axes[2].axis("off")

    fig.suptitle("100% Real ISRO Resourcesat-2 LISS-III Multi-Season Radiometric Normalization (topic15/)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out_path = figs_dir / "13_isro_real_liss3_topic15_mosaic.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"[gallery] Saved {out_path.name}")
    return str(out_path)


def plot_all_cities_diagnostics(cfg: dict[str, Any]) -> list[str]:
    """Generate wind roses, monthly PM2.5 vs PBLH, Nagpur Executive Pitch, and Delhi 2025 Conformal Episode."""
    processed_path = resolve_path(cfg, cfg["paths"]["cpcb_processed_dir"]) / "trinetra_hourly_2019_2025.parquet"
    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    figs_dir = resolve_path(cfg, cfg["paths"]["figures_dir"])
    figs_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    panel, _ = load_modeling_panel(str(processed_path), cfg)
    clusters = ["Nagpur", "Delhi-NCR", "Punjab-Source", "MP-Source", "Chennai"]
    clusters = [c for c in clusters if c in set(panel["cluster"].astype(str).unique())]

    # 14. 5-City Directional PM2.5 Pollution Wind Roses
    fig = plt.figure(figsize=(15.5, 3.8))
    bins = np.linspace(0.0, 360.0, 17)
    theta = np.deg2rad(0.5 * (bins[:-1] + bins[1:]))
    width = np.deg2rad(360.0 / 16.0) * 0.88
    for idx, cl in enumerate(clusters):
        ax = fig.add_subplot(1, len(clusters), idx + 1, projection="polar")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        sub = panel.loc[(panel["cluster"] == cl) & panel["wd"].notna() & panel["pm25"].notna()]
        wd_vals = sub["wd"].to_numpy(dtype=np.float32) % 360.0
        pm_vals = sub["pm25"].to_numpy(dtype=np.float32)
        sector_means = []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (wd_vals >= b0) & (wd_vals < b1)
            sector_means.append(float(pm_vals[m].mean()) if m.sum() > 20 else 0.0)
        vals = np.asarray(sector_means)
        colors = plt.cm.inferno_r(np.clip(vals / max(vals.max(), 1.0), 0.15, 0.95))
        ax.bar(theta, vals, width=width, color=colors, edgecolor="black", linewidth=0.4, alpha=0.9)
        ax.set_title(f"{cl}\n(Peak: {vals.max():.0f} µg/m³)", fontsize=9.5, fontweight="bold", pad=10)
        ax.tick_params(labelsize=7.5)
    fig.suptitle("Directional PM2.5 Pollution Wind Roses — All 5 TRINETRA Indian Clusters (2019–2025 CPCB)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p14 = figs_dir / "14_all_cities_wind_roses.png"
    fig.savefig(p14, dpi=160)
    plt.close(fig)
    generated.append(str(p14))
    print(f"[gallery] Saved {p14.name}")

    # 15. 5-City Monthly PM2.5 vs. Real ERA5 Boundary Layer Height (PBLH)
    fig, axes = plt.subplots(1, len(clusters), figsize=(16.0, 3.6), sharex=True)
    months = np.arange(1, 13)
    for ax, cl in zip(axes, clusters):
        sub = panel.loc[panel["cluster"] == cl]
        m_pm = sub.groupby("month")["pm25"].mean().reindex(months)
        m_pblh = sub.groupby("month")["pblh"].mean().reindex(months)
        ax.plot(months, m_pm, "-o", color="#e45756", linewidth=2.0, markersize=4, label="PM2.5 (µg/m³)")
        ax.axhline(40.0, color="green", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_title(cl, fontsize=10, fontweight="bold")
        ax.set_xticks([1, 4, 7, 10, 12])
        ax.set_xticklabels(["Jan", "Apr", "Jul", "Oct", "Dec"], fontsize=8)
        ax.grid(alpha=0.25)
        ax2 = ax.twinx()
        ax2.plot(months, m_pblh, "--s", color="#1f77b4", linewidth=1.6, markersize=3.5, alpha=0.85, label="ERA5 PBLH (m)")
        ax2.tick_params(axis="y", labelcolor="#1f77b4", labelsize=7.5)
        if cl == clusters[0]:
            ax.set_ylabel("PM2.5 (µg/m³)", color="#e45756", fontsize=9)
        if cl == clusters[-1]:
            ax2.set_ylabel("ERA5 PBLH (m)", color="#1f77b4", fontsize=9)
    fig.suptitle("Monthly PM2.5 (Red) vs. Real ERA5 Boundary Layer Height (Blue) — Inversion Lid Effect Across India", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    p15 = figs_dir / "15_all_cities_seasonal_pblh.png"
    fig.savefig(p15, dpi=160)
    plt.close(fig)
    generated.append(str(p15))
    print(f"[gallery] Saved {p15.name}")

    # Load model + attribution JSON for Nagpur Pitch & Delhi Conformal Episode
    attr = json.loads((reports_dir / "attribution_summary.json").read_text(encoding="utf-8"))
    split = build_temporal_split(panel, cfg)
    prep = LeakFreePreprocessor.fit(split.train)
    model = load_saved_trinetra_pinn(models_dir / "trinetra_pinn_best.pt")

    # 16. Nagpur Executive Pitch (4-panel)
    fig = plt.figure(figsize=(13.5, 9.2))
    # (a) Nagpur NCAP vs NAAQS & Seasonal Attribution
    ax1 = fig.add_subplot(2, 2, 1)
    nag_s = attr["clusters"]["Nagpur"]["seasons"]
    s_keys = ["annual", "kharif_parali_oct_nov", "rabi_stubble_apr_may"]
    s_lbls = ["Annual 2025", "Oct–Nov (Kharif)", "Apr–May (Rabi/Forest)"]
    obs_v = [nag_s[k]["observed_pm25_ugm3"] for k in s_keys]
    burn_v = [nag_s[k]["upwind_burning_phys_ugm3"] for k in s_keys]
    x = np.arange(3)
    ax1.bar(x - 0.18, obs_v, 0.34, label="Observed PM2.5", color="#4c78a8")
    ax1.bar(x + 0.18, burn_v, 0.34, label="Upwind Burning Attribution", color="#e45756")
    ax1.axhline(40.0, color="green", linestyle="--", lw=1.4, label="India NAAQS (40 µg/m³)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(s_lbls, fontsize=8.5)
    ax1.set_ylabel("PM2.5 (µg/m³)")
    ax1.set_title("1. Nagpur NCAP Compliance Gap & Burning Burden", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    # (b) MP-Source -> Nagpur CPCB Transport Lag Curve
    ax2 = fig.add_subplot(2, 2, 2)
    lag_info = attr["source_receptor_lag_validation"].get("MP-Source_to_Nagpur", {}).get("lag_correlations", {})
    if lag_info:
        lags = [int(k.replace("lag_", "").replace("h", "")) for k in lag_info]
        corrs = list(lag_info.values())
        ax2.plot(lags, corrs, "-o", color="#ff7f0e", lw=2.2, markersize=6)
        best_i = int(np.argmax(corrs))
        ax2.scatter([lags[best_i]], [corrs[best_i]], color="red", s=90, zorder=5, label=f"Peak Lag: {lags[best_i]}h (r={corrs[best_i]:.2f})")
    ax2.set_xlabel("Transport Lag from Bhopal/Indore (hours)")
    ax2.set_ylabel("Pearson r (CPCB PM2.5)")
    ax2.set_title("2. Verified Upwind Transport Lag: MP-Source -> Nagpur", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.3)

    # (c) Nagpur Apr-May 2025 Daily Episode Actual vs PINN + 90% Split Conformal Band
    ax3 = fig.add_subplot(2, 2, 3)
    nag_te = split.test.loc[(split.test["cluster"] == "Nagpur") & (split.test["month"].isin([4, 5]))].copy()
    if not nag_te.empty:
        nag_te["pred"] = predict_torch_batched(model, prep.transform_raw(nag_te))
        nag_te["date"] = pd.to_datetime(nag_te["timestamp_ist"]).dt.date
        daily = nag_te.groupby("date").agg(obs=("pm25", "mean"), pred=("pred", "mean")).reset_index()
        q_nag = float(attr["clusters"]["Nagpur"]["conformal_90_halfwidth_ugm3"])
        ax3.fill_between(daily["date"], np.maximum(0, daily["pred"] - q_nag), daily["pred"] + q_nag, color="#1f77b4", alpha=0.20, label=f"90% Conformal Band (±{q_nag:.1f})")
        ax3.plot(daily["date"], daily["obs"], color="black", lw=1.6, label="Observed CPCB PM2.5")
        ax3.plot(daily["date"], daily["pred"], color="#1f77b4", lw=1.8, linestyle="--", label="TRINETRA-PINN")
    ax3.set_title("3. Nagpur Spring 2025 Forecast + 90% Split Conformal UQ", fontsize=10, fontweight="bold")
    ax3.set_ylabel("Daily PM2.5 (µg/m³)")
    ax3.tick_params(axis="x", rotation=25, labelsize=8)
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)

    # (d) Nagpur Wind Rose
    ax4 = fig.add_subplot(2, 2, 4, projection="polar")
    ax4.set_theta_zero_location("N")
    ax4.set_theta_direction(-1)
    sub_n = panel.loc[(panel["cluster"] == "Nagpur") & panel["wd"].notna()]
    wd_n = sub_n["wd"].to_numpy(dtype=np.float32) % 360.0
    pm_n = sub_n["pm25"].to_numpy(dtype=np.float32)
    s_n = np.asarray([float(pm_n[(wd_n >= b0) & (wd_n < b1)].mean()) if ((wd_n >= b0) & (wd_n < b1)).sum() > 20 else 0.0 for b0, b1 in zip(bins[:-1], bins[1:])])
    ax4.bar(theta, s_n, width=width, color=plt.cm.inferno_r(np.clip(s_n / max(s_n.max(), 1.0), 0.15, 0.95)), edgecolor="black", lw=0.4)
    ax4.set_title("4. Nagpur Directional PM2.5 Rose\n(Highest loading from N/NW & E corridors)", fontsize=9.8, fontweight="bold", pad=12)

    fig.suptitle("TRINETRA Executive Airshed Brief — Nagpur (NMC / MPCB / NEERI Pitch)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p16 = figs_dir / "16_nagpur_executive_pitch.png"
    fig.savefig(p16, dpi=160)
    plt.close(fig)
    generated.append(str(p16))
    print(f"[gallery] Saved {p16.name}")

    # 17. Delhi-NCR Oct-Nov 2025 Peak Parali Conformal Episode + Real FIRMS FRP Bars
    del_te = split.test.loc[(split.test["cluster"] == "Delhi-NCR") & (split.test["month"].isin([10, 11]))].copy()
    if not del_te.empty:
        del_te["pred"] = predict_torch_batched(model, prep.transform_raw(del_te))
        del_te["date"] = pd.to_datetime(del_te["timestamp_ist"]).dt.date
        daily = del_te.groupby("date").agg(obs=("pm25", "mean"), pred=("pred", "mean"), frp=("frp_firms", "mean")).reset_index()
        q_del = float(attr["clusters"]["Delhi-NCR"]["conformal_90_halfwidth_ugm3"])

        fig, ax = plt.subplots(figsize=(12.5, 4.8))
        ax.fill_between(daily["date"], np.maximum(0, daily["pred"] - q_del), daily["pred"] + q_del, color="#1f77b4", alpha=0.18, label=f"90% Split Conformal Band (±{q_del:.1f} µg/m³)")
        ax.plot(daily["date"], daily["obs"], color="black", lw=2.0, label="Observed CPCB PM2.5 (Delhi-NCR)")
        ax.plot(daily["date"], daily["pred"], color="#1f77b4", lw=2.0, linestyle="--", label="TRINETRA-PINN Forecast")
        ax.axhline(250.0, color="crimson", linestyle=":", lw=1.4, label="GRAP-IV Severe Threshold (250 µg/m³)")
        ax.set_ylabel("Daily PM2.5 (µg/m³)")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(alpha=0.25)

        ax_r = ax.twinx()
        ax_r.bar(daily["date"], daily["frp"], color="#ff7f0e", alpha=0.30, width=0.7, label="Real Upwind FIRMS log(1+FRP)")
        ax_r.set_ylabel("Upwind Punjab/Haryana FIRMS log(1+FRP)", color="#ff7f0e")

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5)
        ax.set_title("2025 Delhi-NCR Oct–Nov Peak Parali Episode — Actual vs. TRINETRA-PINN + 90% Conformal UQ + Real FIRMS Fires", fontsize=11, fontweight="bold")
        fig.tight_layout()
        p17 = figs_dir / "17_delhi_conformal_episode.png"
        fig.savefig(p17, dpi=160)
        plt.close(fig)
        generated.append(str(p17))
        print(f"[gallery] Saved {p17.name}")

    return generated


def plot_source_city_satellite_maps(cfg: dict[str, Any]) -> list[str]:
    """Generate dedicated real VIIRS + FIRMS satellite maps for Punjab-Source and MP-Source."""
    figs_dir = resolve_path(cfg, cfg["paths"]["figures_dir"])
    figs_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    scenarios = [
        (
            "18_punjab_source_satellite_map.png",
            "Punjab-Source Core Parali Belt (Amritsar · Ludhiana · Patiala) — Real VIIRS + FIRMS",
            (29.5, 32.3, 73.8, 76.9),
            "2024-11-18",
            2024,
            [("Amritsar", 31.63, 74.87), ("Ludhiana", 30.90, 75.85), ("Patiala", 30.34, 76.39)],
        ),
        (
            "19_mp_source_satellite_map.png",
            "MP-Source Stubble & Forest-Fire Belt (Bhopal · Indore) — Real VIIRS + FIRMS",
            (21.8, 25.0, 75.0, 79.3),
            "2025-04-24",
            2025,
            [("Bhopal", 23.26, 77.41), ("Indore", 22.72, 75.86)],
        ),
    ]

    for fname, title, bbox, date_str, yr, cities in scenarios:
        lat0, lat1, lon0, lon1 = bbox
        img = fetch_gibs_true_color(bbox, date_str, layer="VIIRS_SNPP_CorrectedReflectance_TrueColor")
        url = cfg["satellite"]["firms_url_template"].format(year=yr)
        r = requests.get(url, timeout=45)
        df = pd.read_csv(io.BytesIO(r.content), usecols=["latitude", "longitude", "acq_date", "frp", "confidence"])
        df = df.loc[df["confidence"] >= 30]
        dt_s = pd.to_datetime(df["acq_date"])
        t0 = pd.Timestamp(date_str)
        f = df.loc[
            (dt_s >= t0 - pd.Timedelta(days=1))
            & (dt_s <= t0 + pd.Timedelta(days=1))
            & (df["latitude"] >= lat0) & (df["latitude"] <= lat1)
            & (df["longitude"] >= lon0) & (df["longitude"] <= lon1)
        ]

        fig, ax = plt.subplots(figsize=(9.0, 6.8))
        if img is not None:
            ax.imshow(img, extent=[lon0, lon1, lat0, lat1], origin="upper", aspect="auto")
        if not f.empty:
            sc = ax.scatter(f["longitude"], f["latitude"], c=np.clip(f["frp"], 5, 200), cmap="hot", s=24, alpha=0.88, edgecolors="black", linewidths=0.3)
            fig.colorbar(sc, ax=ax, fraction=0.036, pad=0.02, label="Fire Radiative Power (MW)")
        for cname, clat, clon in cities:
            ax.scatter([clon], [clat], s=110, marker="*", color="#00e5ff", edgecolors="black", lw=0.8, zorder=6)
            ax.text(clon + 0.06, clat + 0.05, cname, color="white", fontsize=9, fontweight="bold", bbox=dict(facecolor="black", alpha=0.65, pad=1.8, edgecolor="none"), zorder=7)
        ax.set_xlim(lon0, lon1)
        ax.set_ylim(lat0, lat1)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_title(f"{title}\nDate: {date_str} | Real FIRMS Detections (±1d): {len(f):,}", fontsize=10.5, fontweight="bold")
        fig.tight_layout()
        out_p = figs_dir / fname
        fig.savefig(out_p, dpi=160)
        plt.close(fig)
        generated.append(str(out_p))
        print(f"[gallery] Saved {out_p.name} ({len(f):,} fires)")
    return generated


def generate_sovereign_gallery(cfg: dict[str, Any]) -> list[str]:
    """Run all sovereign ISRO + multi-city diagnostic & Nagpur pitch figure generators."""
    out: list[str] = []
    p10 = plot_insat3dr_hdf5_panel(cfg)
    if p10:
        out.append(p10)
    out.extend(plot_bhoonidhi_city_stacks(cfg))
    p13 = plot_real_topic15_liss3(cfg)
    if p13:
        out.append(p13)
    out.extend(plot_all_cities_diagnostics(cfg))
    out.extend(plot_source_city_satellite_maps(cfg))
    return out
