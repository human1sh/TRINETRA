"""Real Satellite Imagery (NASA GIBS MODIS/VIIRS True Color) + FIRMS Thermal Hotspot Overlays.

Fetches real true-color satellite imagery via NASA GIBS open WMS (no API key required) for
peak burning days over:
  1. Punjab -> Delhi-NCR (Oct-Nov Kharif parali smoke corridor)
  2. MP / Vidarbha -> Nagpur (Apr-May Rabi stubble & forest-fire corridor)
  3. Chennai Coastal Control (clean baseline comparison)

Overlays real NASA FIRMS Thermal IR active fire detections (colored by Fire Radiative Power, MW),
upwind fetch boxes, and city receptor markers.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import requests
from PIL import Image

from src.trinetra_config import resolve_path

GIBS_WMS_URL = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"


def fetch_gibs_true_color(
    bbox: tuple[float, float, float, float],
    date_str: str,
    width: int = 960,
    height: int = 720,
    layer: str = "VIIRS_SNPP_CorrectedReflectance_TrueColor",
) -> np.ndarray | None:
    """Fetch a georeferenced RGB satellite image from NASA GIBS WMS for (lat_min, lat_max, lon_min, lon_max)."""
    lat_min, lat_max, lon_min, lon_max = bbox
    params = {
        "SERVICE": "WMS",
        "VERSION": "1.1.1",
        "REQUEST": "GetMap",
        "LAYERS": layer,
        "STYLES": "",
        "FORMAT": "image/jpeg",
        "SRS": "EPSG:4326",
        "BBOX": f"{lon_min},{lat_min},{lon_max},{lat_max}",
        "WIDTH": str(width),
        "HEIGHT": str(height),
        "TIME": date_str,
    }
    try:
        resp = requests.get(GIBS_WMS_URL, params=params, timeout=30)
        resp.raise_for_status()
        if "image" not in resp.headers.get("Content-Type", ""):
            return None
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        return np.asarray(img)
    except Exception:
        return None


def _pick_peak_fire_date(firms_df: pd.DataFrame, bbox: tuple[float, float, float, float], months: list[int]) -> str:
    """Find the 2024/2025 date with the highest real FIRMS FRP inside bbox during target months."""
    lat_min, lat_max, lon_min, lon_max = bbox
    m = (
        (firms_df["latitude"] >= lat_min)
        & (firms_df["latitude"] <= lat_max)
        & (firms_df["longitude"] >= lon_min)
        & (firms_df["longitude"] <= lon_max)
        & (firms_df["month"].isin(months))
    )
    sub = firms_df.loc[m]
    if sub.empty:
        return "2024-11-05"
    daily = sub.groupby("acq_date")["frp"].sum()
    return str(daily.idxmax())


def generate_satellite_fire_maps(cfg: dict[str, Any]) -> list[str]:
    """Generate 3 real satellite-imagery + FIRMS Thermal IR hotspot visualizations."""
    figs_dir = resolve_path(cfg, cfg["paths"]["figures_dir"])
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Load real 2024 & 2025 NASA FIRMS India fire detections directly from NASA open CSV
    frames: list[pd.DataFrame] = []
    for yr in (2024, 2025):
        url = cfg["satellite"]["firms_url_template"].format(year=yr)
        try:
            resp = requests.get(url, timeout=45)
            resp.raise_for_status()
            df_y = pd.read_csv(
                io.BytesIO(resp.content),
                usecols=["latitude", "longitude", "acq_date", "frp", "confidence"],
            )
            df_y = df_y.loc[df_y["confidence"] >= 30].copy()
            df_y["month"] = pd.to_datetime(df_y["acq_date"]).dt.month
            frames.append(df_y)
        except Exception:
            continue

    if not frames:
        return []
    firms_df = pd.concat(frames, ignore_index=True)

    scenarios = [
        {
            "filename": "04_satellite_parali_punjab_delhi.png",
            "title": "Punjab Parali -> Delhi-NCR Smoke Corridor (Real MODIS True Color + FIRMS Thermal IR)",
            "view_bbox": (27.8, 32.8, 73.2, 78.2),
            "upwind_box": tuple(cfg["satellite"]["upwind_boxes"]["Delhi-NCR"]),
            "months": [10, 11],
            "cities": [
                ("Delhi-NCR (Receptor)", 28.61, 77.21, "#00e5ff"),
                ("Ludhiana (Source)", 30.90, 75.85, "#ffea00"),
                ("Patiala", 30.34, 76.39, "#ffea00"),
                ("Amritsar", 31.63, 74.87, "#ffea00"),
            ],
            "arrow": ((75.3, 31.1), (77.0, 28.8), "NW Synoptic Advection"),
        },
        {
            "filename": "05_satellite_mp_nagpur_fires.png",
            "title": "Central India (MP/Vidarbha -> Nagpur) Stubble & Forest Fires (MODIS + FIRMS Thermal IR)",
            "view_bbox": (20.2, 25.4, 75.0, 81.8),
            "upwind_box": tuple(cfg["satellite"]["upwind_boxes"]["Nagpur"]),
            "months": [4, 5],
            "cities": [
                ("Nagpur (Receptor)", 21.15, 79.09, "#00e5ff"),
                ("Bhopal (Source)", 23.26, 77.41, "#ffea00"),
                ("Indore", 22.72, 75.86, "#ffea00"),
            ],
            "arrow": ((77.6, 23.5), (79.0, 21.35), "N/NW Transport"),
        },
        {
            "filename": "06_satellite_chennai_control.png",
            "title": "Chennai Coastal Negative Control (Real MODIS True Color + FIRMS Thermal IR)",
            "view_bbox": (11.5, 14.8, 78.2, 81.2),
            "upwind_box": tuple(cfg["satellite"]["upwind_boxes"]["Chennai"]),
            "months": [10, 11],
            "cities": [
                ("Chennai (Control)", 13.08, 80.27, "#00e5ff"),
            ],
            "arrow": None,
        },
    ]

    generated: list[str] = []
    for sc in scenarios:
        date_str = _pick_peak_fire_date(firms_df, sc["upwind_box"], sc["months"])
        img = None
        for day_shift in (0, 1, -1, 2):
            cand_date = (pd.Timestamp(date_str) + pd.Timedelta(days=day_shift)).strftime("%Y-%m-%d")
            for layer in (
                "VIIRS_SNPP_CorrectedReflectance_TrueColor",
                "MODIS_Aqua_CorrectedReflectance_TrueColor",
                "MODIS_Terra_CorrectedReflectance_TrueColor",
            ):
                cand = fetch_gibs_true_color(sc["view_bbox"], cand_date, layer=layer)
                if cand is not None and float((cand.mean(axis=-1) < 3).mean()) < 0.08:
                    img = cand
                    break
            if img is not None:
                break

        lat_min, lat_max, lon_min, lon_max = sc["view_bbox"]
        # Select fires within +-1 day around peak date inside view bbox
        target_dt = pd.Timestamp(date_str)
        dt_series = pd.to_datetime(firms_df["acq_date"])
        f_mask = (
            (dt_series >= target_dt - pd.Timedelta(days=1))
            & (dt_series <= target_dt + pd.Timedelta(days=1))
            & (firms_df["latitude"] >= lat_min)
            & (firms_df["latitude"] <= lat_max)
            & (firms_df["longitude"] >= lon_min)
            & (firms_df["longitude"] <= lon_max)
        )
        fires = firms_df.loc[f_mask]

        fig, ax = plt.subplots(figsize=(9.5, 7.2))
        if img is not None:
            ax.imshow(img, extent=[lon_min, lon_max, lat_min, lat_max], origin="upper", aspect="auto")
        else:
            ax.set_facecolor("#111827")

        # Draw upwind fetch box
        u_lat_min, u_lat_max, u_lon_min, u_lon_max = sc["upwind_box"]
        rect = patches.Rectangle(
            (u_lon_min, u_lat_min),
            u_lon_max - u_lon_min,
            u_lat_max - u_lat_min,
            linewidth=1.8,
            edgecolor="#00e5ff",
            facecolor="none",
            linestyle="--",
            label="Upwind Fetch Box",
        )
        ax.add_patch(rect)

        # Plot real FIRMS thermal hotspots
        if not fires.empty:
            sc_pts = ax.scatter(
                fires["longitude"],
                fires["latitude"],
                c=np.clip(fires["frp"], 5.0, 200.0),
                cmap="hot",
                s=np.clip(fires["frp"] * 0.45, 14.0, 90.0),
                alpha=0.85,
                edgecolors="black",
                linewidths=0.35,
                zorder=4,
                label=f"FIRMS Thermal Fires ({len(fires):,} pts, ±1d)",
            )
            cbar = fig.colorbar(sc_pts, ax=ax, fraction=0.036, pad=0.02)
            cbar.set_label("Fire Radiative Power (MW)", fontsize=9)

        # Plot city markers
        for name, clat, clon, col in sc["cities"]:
            ax.scatter([clon], [clat], s=95, marker="*", color=col, edgecolors="black", linewidths=0.8, zorder=6)
            ax.text(
                clon + 0.08,
                clat + 0.06,
                name,
                color="white",
                fontsize=8.5,
                fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.65, pad=1.8, edgecolor="none"),
                zorder=7,
            )

        if sc["arrow"] is not None:
            (x0, y0), (x1, y1), lbl = sc["arrow"]
            ax.annotate(
                "",
                xy=(x1, y1),
                xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color="#00e5ff", lw=2.2),
                zorder=5,
            )
            ax.text(
                0.5 * (x0 + x1) + 0.12,
                0.5 * (y0 + y1),
                lbl,
                color="#00e5ff",
                fontsize=8.5,
                fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.6, pad=1.5, edgecolor="none"),
                zorder=6,
            )

        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_title(f"{sc['title']}\nDate: {date_str} | Real FIRMS Detections (±1d): {len(fires):,}", fontsize=10.5, fontweight="bold")
        ax.legend(loc="lower left", fontsize=8.5, facecolor="black", labelcolor="white", framealpha=0.7)
        fig.tight_layout()
        out_path = figs_dir / sc["filename"]
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
        generated.append(str(out_path))
        print(f"[satellite-map] Saved {out_path.name} (date={date_str}, fires={len(fires):,})")

    extra = generate_four_wavelength_panels(cfg, firms_df=firms_df)
    generated.extend(extra)
    net_map = generate_india_sensor_map(cfg)
    if net_map is not None:
        generated.append(net_map)
    return generated


def generate_four_wavelength_panels(
    cfg: dict[str, Any],
    firms_df: pd.DataFrame | None = None,
) -> list[str]:
    """Generate 2x2 4-wavelength satellite comparison (Punjab->Delhi) + ISRO C-band SAR/Optical figure."""
    figs_dir = resolve_path(cfg, cfg["paths"]["figures_dir"])
    figs_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    bbox = (27.8, 32.8, 73.2, 78.2)
    lat_min, lat_max, lon_min, lon_max = bbox
    date_str = "2024-11-18"

    def _get_png(layer: str) -> np.ndarray | None:
        params = {
            "SERVICE": "WMS",
            "VERSION": "1.1.1",
            "REQUEST": "GetMap",
            "LAYERS": layer,
            "STYLES": "",
            "FORMAT": "image/png",
            "SRS": "EPSG:4326",
            "BBOX": f"{lon_min},{lat_min},{lon_max},{lat_max}",
            "WIDTH": "640",
            "HEIGHT": "480",
            "TIME": date_str,
        }
        try:
            r = requests.get(GIBS_WMS_URL, params=params, timeout=30)
            r.raise_for_status()
            return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGBA"))
        except Exception:
            return None

    img_vis = _get_png("VIIRS_SNPP_CorrectedReflectance_TrueColor")
    img_swir = _get_png("VIIRS_SNPP_CorrectedReflectance_BandsM11-I2-I1")
    img_tir = _get_png("MODIS_Terra_Brightness_Temp_Band31_Day")
    img_aod = _get_png("OMPS_Aerosol_Index")

    fires_day = pd.DataFrame()
    if firms_df is not None and not firms_df.empty:
        dt_s = pd.to_datetime(firms_df["acq_date"])
        t0 = pd.Timestamp(date_str)
        m = (
            (dt_s >= t0 - pd.Timedelta(days=1))
            & (dt_s <= t0 + pd.Timedelta(days=1))
            & (firms_df["latitude"] >= lat_min)
            & (firms_df["latitude"] <= lat_max)
            & (firms_df["longitude"] >= lon_min)
            & (firms_df["longitude"] <= lon_max)
        )
        fires_day = firms_df.loc[m]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0))
    panels = [
        (axes[0, 0], img_vis, None, "1. Visible Optical (0.45–0.68 µm)\nBlinded by thick white-grey parali smog"),
        (axes[0, 1], img_swir, None, "2. Shortwave IR — SWIR (1.6–2.2 µm)\nCuts light haze; separates harvested soil & smoke"),
        (axes[1, 0], img_tir, "fires", "3. Thermal IR (11 µm LWIR + 3.9 µm FIRMS Fires)\nSees active fire heat straight through smog"),
        (axes[1, 1], img_vis, img_aod, "4. Aerosol / Smoke Plume Index (UV-VNIR)\nTracks dense smoke plume advecting into Delhi-NCR"),
    ]
    for ax, base_img, overlay, title in panels:
        if base_img is not None:
            ax.imshow(base_img, extent=[lon_min, lon_max, lat_min, lat_max], origin="upper", aspect="auto")
        else:
            ax.set_facecolor("#111827")
        if isinstance(overlay, np.ndarray):
            ax.imshow(overlay, extent=[lon_min, lon_max, lat_min, lat_max], origin="upper", aspect="auto", alpha=0.68)
        elif overlay == "fires" and not fires_day.empty:
            ax.scatter(
                fires_day["longitude"],
                fires_day["latitude"],
                c=np.clip(fires_day["frp"], 5.0, 200.0),
                cmap="hot",
                s=16,
                alpha=0.9,
                edgecolors="black",
                linewidths=0.25,
            )
        ax.scatter([77.21, 75.85], [28.61, 30.90], s=70, marker="*", color="#00e5ff", edgecolors="black", linewidths=0.7, zorder=5)
        ax.text(77.28, 28.65, "Delhi-NCR", color="white", fontsize=8, fontweight="bold", bbox=dict(facecolor="black", alpha=0.65, pad=1.2, edgecolor="none"))
        ax.text(75.92, 30.94, "Ludhiana", color="white", fontsize=8, fontweight="bold", bbox=dict(facecolor="black", alpha=0.65, pad=1.2, edgecolor="none"))
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Longitude (°E)", fontsize=8.5)
        ax.set_ylabel("Latitude (°N)", fontsize=8.5)

    fig.suptitle(
        f"TRINETRA Multi-Wavelength Convergence — Punjab -> Delhi-NCR Peak Smog ({date_str})",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out4 = figs_dir / "07_four_wavelength_punjab_delhi.png"
    fig.savefig(out4, dpi=160)
    plt.close(fig)
    generated.append(str(out4))
    print(f"[satellite-map] Saved {out4.name}")

    # 5th wavelength regime: C-Band SAR (EOS-04, 5.6 cm) vs Optical LISS-III & RadNormUNet Mosaic
    import rasterio

    isro_dir = resolve_path(cfg, cfg["paths"]["isro_sample_dir"]) / "godavari_delta"
    opt_p = isro_dir / "LISS3_ref_winter.tif"
    sar_p = isro_dir / "EOS04_sar_monsoon.tif"
    mos_p = resolve_path(cfg, "outputs/isro/mosaic_godavari_delta__LISS4_tgt_summer.tif")
    if opt_p.exists() and sar_p.exists():
        fig2, ax2 = plt.subplots(1, 3 if mos_p.exists() else 2, figsize=(13.5, 4.4))
        with rasterio.open(opt_p) as ds:
            rgb = np.transpose(ds.read([1, 2, 3]).astype(np.float32), (1, 2, 0))
            rgb = np.clip((rgb - np.percentile(rgb, 2)) / max(np.percentile(rgb, 98) - np.percentile(rgb, 2), 1e-5), 0, 1)
        ax2[0].imshow(rgb)
        ax2[0].set_title("Optical LISS-III (0.52–0.86 µm)\nSurface geometry, crops & water", fontsize=9.5, fontweight="bold")
        ax2[0].axis("off")

        with rasterio.open(sar_p) as ds:
            sar = ds.read(1).astype(np.float32)
            sar_db = np.clip((sar - np.percentile(sar, 2)) / max(np.percentile(sar, 98) - np.percentile(sar, 2), 1e-5), 0, 1)
        ax2[1].imshow(sar_db, cmap="gray")
        ax2[1].set_title("C-Band SAR EOS-04 (5.6 cm Radar)\nAll-weather, through-smoke & cloud", fontsize=9.5, fontweight="bold")
        ax2[1].axis("off")

        if mos_p.exists():
            with rasterio.open(mos_p) as ds:
                mos = np.transpose(ds.read([1, 2, 3]).astype(np.float32), (1, 2, 0))
                mos = np.clip((mos - np.percentile(mos, 2)) / max(np.percentile(mos, 98) - np.percentile(mos, 2), 1e-5), 0, 1)
            ax2[2].imshow(mos)
            ax2[2].set_title("Co-Registered + RadNormUNet Mosaic\nSeamless radiometric normalization", fontsize=9.5, fontweight="bold")
            ax2[2].axis("off")

        fig2.suptitle("TRINETRA Radar + Optical Co-Registration & Seamless Mosaicking (ISRO EOS-04 + Resourcesat)", fontsize=11.5, fontweight="bold")
        fig2.tight_layout()
        out5 = figs_dir / "08_isro_sar_optical_coregistration.png"
        fig2.savefig(out5, dpi=160)
        plt.close(fig2)
        generated.append(str(out5))
        print(f"[satellite-map] Saved {out5.name}")

    return generated


def generate_india_sensor_map(cfg: dict[str, Any]) -> str | None:
    """Plot all 83 CPCB CAAQM ground stations across 13 Indian cities + upwind satellite fetch boxes."""
    figs_dir = resolve_path(cfg, cfg["paths"]["figures_dir"])
    figs_dir.mkdir(parents=True, exist_ok=True)
    processed_path = resolve_path(cfg, cfg["paths"]["cpcb_processed_dir"]) / "trinetra_hourly_2019_2025.parquet"
    if not processed_path.exists():
        return None

    df = pd.read_parquet(processed_path, columns=["cluster", "city", "station_id"])
    counts = df.drop_duplicates("station_id").groupby(["cluster", "city"]).size().reset_index(name="n_stations")

    city_coords: dict[str, tuple[float, float]] = {
        "Delhi": (28.6139, 77.2090),
        "Faridabad": (28.4089, 77.3178),
        "Ghaziabad": (28.6692, 77.4538),
        "Greater Noida": (28.4744, 77.5040),
        "Gurugram": (28.4595, 77.0266),
        "Noida": (28.5355, 77.3910),
        "Amritsar": (31.6340, 74.8723),
        "Ludhiana": (30.9010, 75.8573),
        "Patiala": (30.3398, 76.3869),
        "Bhopal": (23.2599, 77.4126),
        "Indore": (22.7196, 75.8577),
        "Nagpur": (21.1458, 79.0882),
        "Chennai": (13.0827, 80.2707),
    }

    india_bbox = (6.5, 36.5, 67.5, 97.5)
    lat_min, lat_max, lon_min, lon_max = india_bbox
    bg = fetch_gibs_true_color(
        india_bbox,
        "2024-11-18",
        width=960,
        height=960,
        layer="BlueMarble_ShadedRelief_Bathymetry",
    )

    fig, ax = plt.subplots(figsize=(9.5, 9.8))
    if bg is not None:
        ax.imshow(bg, extent=[lon_min, lon_max, lat_min, lat_max], origin="upper", aspect="auto")
    else:
        ax.set_facecolor("#0f172a")

    # Upwind satellite fetch boxes
    box_styles = {
        "Delhi-NCR": ("#ff5252", "Punjab–Haryana Parali Fetch Box"),
        "Nagpur": ("#ffb300", "MP–Vidarbha Stubble/Forest Fetch Box"),
        "Chennai": ("#00e676", "Tamil Nadu Coastal Control Box"),
    }
    for cl, (col, lbl) in box_styles.items():
        b_lat0, b_lat1, b_lon0, b_lon1 = cfg["satellite"]["upwind_boxes"][cl]
        rect = patches.Rectangle(
            (b_lon0, b_lat0),
            b_lon1 - b_lon0,
            b_lat1 - b_lat0,
            linewidth=2.0,
            edgecolor=col,
            facecolor=col,
            alpha=0.14,
            linestyle="--",
            zorder=3,
        )
        ax.add_patch(rect)
        rect_edge = patches.Rectangle(
            (b_lon0, b_lat0),
            b_lon1 - b_lon0,
            b_lat1 - b_lat0,
            linewidth=1.8,
            edgecolor=col,
            facecolor="none",
            linestyle="--",
            label=lbl,
            zorder=4,
        )
        ax.add_patch(rect_edge)

    role_style = {
        "Delhi-NCR": ("#ff5252", "*", "Receptor Cluster: Delhi-NCR (58 stations)"),
        "Nagpur": ("#ff9100", "*", "Receptor Cluster: Nagpur (4 stations)"),
        "Punjab-Source": ("#ffea00", "^", "Upwind Source: Punjab (3 stations)"),
        "MP-Source": ("#ffd740", "^", "Upwind Source: Madhya Pradesh (9 stations)"),
        "Chennai": ("#00e676", "D", "Coastal Control: Chennai (9 stations)"),
    }
    plotted_clusters: set[str] = set()
    for _, row in counts.iterrows():
        cl = str(row["cluster"])
        city = str(row["city"])
        n_st = int(row["n_stations"])
        if city not in city_coords:
            continue
        clat, clon = city_coords[city]
        col, marker, lbl = role_style.get(cl, ("#00e5ff", "o", cl))
        ax.scatter(
            [clon],
            [clat],
            s=80 + 11 * n_st,
            marker=marker,
            color=col,
            edgecolors="black",
            linewidths=0.9,
            zorder=6,
            label=lbl if cl not in plotted_clusters else None,
        )
        plotted_clusters.add(cl)

    # Clean non-overlapping city/cluster callouts
    callouts = [
        ("Punjab-Source (3)\nAmritsar · Ludhiana · Patiala", 31.1, 75.5, (69.0, 32.8), "#ffea00"),
        ("Delhi-NCR (58 stations)\nDelhi 40 · Gurugram 4 · Noida 4\nFaridabad 4 · Ghaziabad 4 · Gr.Noida 2", 28.61, 77.21, (81.5, 29.8), "#ff5252"),
        ("MP-Source (9)\nIndore 6 · Bhopal 3", 23.0, 76.7, (68.8, 22.8), "#ffd740"),
        ("Nagpur (4 stations)", 21.15, 79.09, (82.5, 20.6), "#ff9100"),
        ("Chennai Control (9 stations)", 13.08, 80.27, (82.5, 13.5), "#00e676"),
    ]
    for text, lat, lon, (tx, ty), col in callouts:
        ax.annotate(
            text,
            xy=(lon, lat),
            xytext=(tx, ty),
            color="white",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(facecolor="#0b1320", edgecolor=col, alpha=0.88, boxstyle="round,pad=0.35", lw=1.2),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.4),
            zorder=8,
        )

    # Synoptic transport arrows
    ax.annotate("", xy=(77.1, 28.8), xytext=(75.7, 30.8), arrowprops=dict(arrowstyle="->", color="#00e5ff", lw=2.2), zorder=7)
    ax.annotate("", xy=(79.0, 21.3), xytext=(77.5, 23.1), arrowprops=dict(arrowstyle="->", color="#00e5ff", lw=2.2), zorder=7)

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_xlabel("Longitude (°E)", fontsize=10)
    ax.set_ylabel("Latitude (°N)", fontsize=10)
    ax.set_title(
        "TRINETRA Pan-India Ground-to-Space Network\n83 CPCB CAAQM Stations (13 Cities, 4.68M Hours) + Upwind Satellite Fetch Boxes",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(loc="lower left", fontsize=8.0, facecolor="#0b1320", labelcolor="white", framealpha=0.88)
    fig.tight_layout()
    out_path = figs_dir / "09_india_sensor_network_map.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"[satellite-map] Saved {out_path.name}")
    return str(out_path)
