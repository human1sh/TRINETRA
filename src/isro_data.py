"""ISRO Bhoonidhi/Bhuvan multi-sensor ingestion, metadata parsing, and common-grid resampling.

Supports Indian Remote Sensing (IRS) GeoTIFFs downloaded from Bhoonidhi / Bhuvan:
  - Resourcesat-2 / 2A LISS-III (23.5 m, multispectral)
  - Resourcesat-2 / 2A LISS-IV  (5.8 m, multispectral)
  - Resourcesat-2 / 2A AWiFS    (56.0 m, multispectral)
  - EOS-04 / RISAT-1A           (18-33 m, C-band SAR)
  - CartoDEM                    (30 m, optional topography)

Also provides a physically motivated synthetic ISRO multi-temporal / multi-resolution /
cross-modal generator so the entire pipeline can be verified end-to-end before downloading
real scenes from Bhoonidhi.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject

SENSOR_DEFAULT_GSD = {
    "LISS4": 5.8,
    "LISS-IV": 5.8,
    "LISS3": 23.5,
    "LISS-III": 23.5,
    "AWIFS": 56.0,
    "EOS04": 18.0,
    "RISAT": 18.0,
    "CARTODEM": 30.0,
}


@dataclass
class ISROScene:
    scene_id: str
    region: str
    sensor: str          # LISS3, LISS4, AWIFS, EOS04
    modality: str        # "optical" or "sar"
    role: str            # "reference" or "target"
    split: str           # "train", "val", or "test"
    path: str            # GeoTIFF path
    acquisition_date: str  # YYYY-MM-DD
    sun_elevation_deg: float
    gsd_m: float
    season: str = ""
    terrain: str = ""

    @property
    def day_of_year(self) -> int:
        try:
            return datetime.strptime(self.acquisition_date, "%Y-%m-%d").timetuple().tm_yday
        except ValueError:
            return 180

    def meta_vector(self, ref_scene: "ISROScene | None" = None) -> np.ndarray:
        """4-element temporal/solar/spatial feature vector in roughly [-1, 1]:
        [sin(2pi*doy/365.25), cos(2pi*doy/365.25), sin(sun_elev), log10(gsd / ref_gsd)]
        """
        ang = 2.0 * np.pi * self.day_of_year / 365.25
        sun_sin = float(np.sin(np.deg2rad(np.clip(self.sun_elevation_deg, 5.0, 90.0))))
        ref_gsd = ref_scene.gsd_m if ref_scene is not None else 23.5
        log_gsd = float(np.clip(np.log10(max(self.gsd_m, 0.5) / max(ref_gsd, 0.5)), -1.5, 1.5))
        return np.array([np.sin(ang), np.cos(ang), sun_sin, log_gsd], dtype=np.float32)


def parse_band_meta(meta_path: str | os.PathLike) -> dict:
    """Parse ISRO Bhoonidhi/Bhuvan BAND_META.txt key=value file."""
    meta: dict[str, str] = {}
    if not os.path.exists(meta_path):
        return meta
    with open(meta_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip().strip('"')
    out: dict = {}
    # DateOfPass formats: 15-FEB-2023 or 2023-02-15
    raw_date = meta.get("DateOfPass") or meta.get("AcquisitionDate") or ""
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            out["acquisition_date"] = datetime.strptime(raw_date, fmt).strftime("%Y-%m-%d")
            break
        except ValueError:
            continue
    for k in ("SunElevationAtCenter", "SunElevation"):
        if k in meta:
            try:
                out["sun_elevation_deg"] = float(meta[k])
                break
            except ValueError:
                pass
    sensor_raw = (meta.get("Sensor") or meta.get("SENSOR") or "").upper()
    if sensor_raw:
        out["sensor"] = re.sub(r"[^A-Z0-9]", "", sensor_raw)
    return out


def discover_isro_scenes(data_dir: str | os.PathLike) -> list[ISROScene]:
    """Discover ISRO scenes from a manifest.json or standard region/scene folder layout.

    Expected layouts:
      1) <data_dir>/manifest.json  (explicit list of scene dicts — recommended for Bhoonidhi)
      2) <data_dir>/<region>/*.tif (with optional sibling BAND_META.txt)
    """
    root = Path(data_dir)
    manifest = root / "manifest.json"
    if manifest.exists():
        raw = json.loads(manifest.read_text(encoding="utf-8"))
        scenes: list[ISROScene] = []
        for item in raw:
            p = Path(item["path"])
            if not p.is_absolute():
                p = root / p
            scenes.append(ISROScene(
                scene_id=item["scene_id"],
                region=item["region"],
                sensor=item["sensor"],
                modality=item.get("modality", "sar" if "EOS04" in item["sensor"].upper() or "RISAT" in item["sensor"].upper() else "optical"),
                role=item.get("role", "target"),
                split=item.get("split", "train"),
                path=str(p),
                acquisition_date=item.get("acquisition_date", "2024-01-15"),
                sun_elevation_deg=float(item.get("sun_elevation_deg", 55.0)),
                gsd_m=float(item.get("gsd_m", SENSOR_DEFAULT_GSD.get(item["sensor"].upper(), 23.5))),
                season=item.get("season", ""),
                terrain=item.get("terrain", ""),
            ))
        return scenes

    scenes = []
    for tif in sorted(root.rglob("*.tif")):
        region = tif.parent.name
        meta = parse_band_meta(tif.parent / "BAND_META.txt")
        stem = tif.stem.upper()
        sensor = meta.get("sensor", "LISS3")
        for key in SENSOR_DEFAULT_GSD:
            if key in stem:
                sensor = key
                break
        modality = "sar" if ("EOS04" in sensor or "RISAT" in sensor or "SAR" in stem) else "optical"
        role = "reference" if "REF" in stem else "target"
        split = "test" if "TEST" in region.upper() else ("val" if "VAL" in region.upper() else "train")
        scenes.append(ISROScene(
            scene_id=tif.stem,
            region=region,
            sensor=sensor,
            modality=modality,
            role=role,
            split=split,
            path=str(tif),
            acquisition_date=meta.get("acquisition_date", "2024-01-15"),
            sun_elevation_deg=float(meta.get("sun_elevation_deg", 55.0)),
            gsd_m=float(SENSOR_DEFAULT_GSD.get(sensor, 23.5)),
        ))
    return scenes


def compute_common_grid(paths: Iterable[str], target_gsd: float | None = None, target_crs: str | None = None):
    """Compute a north-up common CRS, Affine transform, and (H, W) covering the union of rasters."""
    paths = list(paths)
    if not paths:
        raise ValueError("No raster paths provided")
    with rasterio.open(paths[0]) as src0:
        crs = CRS.from_user_input(target_crs) if target_crs else src0.crs
        gsd = float(target_gsd) if target_gsd is not None else float(abs(src0.transform.a))

    minx, miny, maxx, maxy = np.inf, np.inf, -np.inf, -np.inf
    for p in paths:
        with rasterio.open(p) as src:
            if src.crs == crs:
                b = src.bounds
            else:
                from rasterio.warp import transform_bounds
                b = rasterio.coords.BoundingBox(*transform_bounds(src.crs, crs, *src.bounds))
            minx, miny = min(minx, b.left), min(miny, b.bottom)
            maxx, maxy = max(maxx, b.right), max(maxy, b.top)

    width = int(np.ceil((maxx - minx) / gsd))
    height = int(np.ceil((maxy - miny) / gsd))
    transform = Affine(gsd, 0.0, minx, 0.0, -gsd, maxy)
    return crs, transform, height, width


def read_on_grid(path: str, dst_crs, dst_transform: Affine, height: int, width: int,
                 bands: int = 3, is_sar: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Reproject a GeoTIFF onto the common grid and return (array [C,H,W] float32 in [0,1], valid_mask [H,W] bool)."""
    with rasterio.open(path) as src:
        n_src = min(src.count, 1 if is_sar else bands)
        dst = np.full((n_src, height, width), np.nan, dtype=np.float32)
        src_nodata = src.nodata if src.nodata is not None else 0.0
        for b in range(n_src):
            reproject(
                source=rasterio.band(src, b + 1),
                destination=dst[b],
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src_nodata,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        dtype = src.dtypes[0]

    valid = np.isfinite(dst).all(axis=0) & (np.nan_to_num(dst, nan=0.0).sum(axis=0) > 0)
    # Normalize numeric range to [0, 1] consistently by bit-depth
    if dtype == "uint8":
        scale = 255.0
    elif dtype == "uint16":
        max_v = float(np.nanpercentile(dst[:, valid], 99.8)) if valid.any() else 1.0
        scale = 1023.0 if max_v <= 1024.0 else (4095.0 if max_v <= 4096.0 else 65535.0)
    else:
        max_v = float(np.nanmax(dst[:, valid])) if valid.any() else 1.0
        scale = 1.0 if max_v <= 1.5 else max_v

    arr = np.clip(np.nan_to_num(dst, nan=0.0) / max(scale, 1e-6), 0.0, 1.0).astype(np.float32)
    if not is_sar and arr.shape[0] < bands:
        arr = np.repeat(arr[:1], bands, axis=0)
    return arr, valid


def write_geotiff(path: str, arr: np.ndarray, crs, transform: Affine, nodata: float = 0.0,
                  as_uint8: bool = False) -> str:
    """Save a (C, H, W) array to a georeferenced GeoTIFF."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if arr.ndim == 2:
        arr = arr[None]
    c, h, w = arr.shape
    if as_uint8:
        data = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        dtype = "uint8"
    else:
        data = arr.astype(np.float32)
        dtype = "float32"
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=c,
        dtype=dtype, crs=crs, transform=transform, nodata=nodata, compress="lzw",
    ) as dst:
        dst.write(data)
    return path


# ----------------------------------------------------------------------------- synthetic ISRO benchmark generator
def _make_base_terrain(h: int, w: int, terrain: str, rng: np.random.Generator) -> np.ndarray:
    """Create a realistic 3-band (R, G, NIR/B) synthetic Indian landscape in [0.05, 0.92]."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Multi-scale natural texture (roads, fields, topography)
    base = np.zeros((h, w), dtype=np.float32)
    for freq, amp in [(1 / 96.0, 0.45), (1 / 42.0, 0.30), (1 / 17.0, 0.15), (1 / 7.0, 0.10)]:
        ph1, ph2 = rng.uniform(0, 2 * np.pi, 2)
        base += amp * (0.5 + 0.5 * np.sin(2 * np.pi * (xx * freq + ph1)) * np.cos(2 * np.pi * (yy * freq + ph2)))
    noise = cv2.GaussianBlur(rng.normal(0.0, 0.12, (h, w)).astype(np.float32), (0, 0), 3.0)
    base = np.clip(base + noise, 0.0, 1.0)

    # Add sharp structural features (agricultural parcels, river channel, urban grid)
    img = np.zeros((3, h, w), dtype=np.float32)
    if terrain == "desert":
        # Thar desert dunes + oasis/canal
        img[0] = 0.55 + 0.25 * base
        img[1] = 0.44 + 0.20 * base
        img[2] = 0.30 + 0.14 * base
        canal = np.abs((yy - 0.5 * h) - 25.0 * np.sin(xx / 45.0)) < 7.0
        img[:, canal] = np.array([[0.12], [0.22], [0.34]], dtype=np.float32)
    elif terrain == "mountain":
        # Himalayan ridges + snow caps + valley forest
        elev = np.clip(0.6 * base + 0.4 * (yy / h), 0.0, 1.0)
        snow = elev > 0.72
        img[0] = 0.22 + 0.30 * elev
        img[1] = 0.30 + 0.26 * elev
        img[2] = 0.20 + 0.28 * elev
        img[:, snow] = np.array([[0.82], [0.85], [0.90]], dtype=np.float32)
    elif terrain == "delta":
        # River delta / water + dense cropland parcels
        img[0] = 0.20 + 0.24 * base
        img[1] = 0.34 + 0.30 * base
        img[2] = 0.18 + 0.20 * base
        river = np.abs((xx - 0.52 * w) - 35.0 * np.sin(yy / 50.0)) < 18.0
        img[:, river] = np.array([[0.08], [0.16], [0.28]], dtype=np.float32)
    else:
        # Deccan urban + farmland checkerboard
        img[0] = 0.30 + 0.28 * base
        img[1] = 0.32 + 0.26 * base
        img[2] = 0.24 + 0.22 * base
        for r0 in range(20, h - 20, 44):
            for c0 in range(20, w - 20, 52):
                if rng.random() < 0.45:
                    tint = rng.uniform(0.75, 1.25, size=(3, 1, 1)).astype(np.float32)
                    img[:, r0:r0 + 28, c0:c0 + 36] = np.clip(img[:, r0:r0 + 28, c0:c0 + 36] * tint, 0.06, 0.90)

    # Crisp roads/boundaries for geometric registration anchors
    for k in range(3):
        y0 = int((k + 1) * h / 4)
        img[:, y0:y0 + 2, :] = np.clip(img[:, y0:y0 + 2, :] + 0.18, 0.05, 0.95)
    for k in range(3):
        x0 = int((k + 1) * w / 4)
        img[:, :, x0:x0 + 2] = np.clip(img[:, :, x0:x0 + 2] + 0.15, 0.05, 0.95)
    return np.clip(img, 0.05, 0.94)


def _apply_radiometric_shift(img: np.ndarray, gain: np.ndarray, bias: np.ndarray,
                             gamma: float, haze_grad: float, blur_sigma: float,
                             rng: np.random.Generator) -> np.ndarray:
    """Simulate seasonal illumination, atmospheric haze gradient, gamma, and sensor PSF."""
    _, h, w = img.shape
    ramp = np.linspace(0.0, haze_grad, w, dtype=np.float32)[None, None, :]
    out = np.power(np.clip(img, 1e-4, 1.0), gamma) * gain[:, None, None] + bias[:, None, None] + ramp
    if blur_sigma > 0.2:
        for b in range(out.shape[0]):
            out[b] = cv2.GaussianBlur(out[b], (0, 0), blur_sigma)
    out += rng.normal(0.0, 0.008, out.shape).astype(np.float32)
    return np.clip(out, 0.02, 0.98)


def _simulate_eos04_sar(opt: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate C-band EOS-04 SAR backscatter from optical structure (with contrast reversal & speckle)."""
    lum = 0.3 * opt[0] + 0.59 * opt[1] + 0.11 * opt[2]
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    edges = np.hypot(gx, gy)
    # Water is dark in SAR, urban edges are bright, vegetation is medium (partial contrast reversal)
    sar_clean = np.clip(0.75 * (1.0 - lum) + 1.2 * edges, 0.05, 0.95)
    speckle = rng.gamma(shape=4.0, scale=0.25, size=sar_clean.shape).astype(np.float32)
    return np.clip(sar_clean * speckle, 0.02, 0.98)[None]


def generate_synthetic_isro_dataset(out_dir: str | os.PathLike, seed: int = 42,
                                    grid_size: int = 256) -> list[ISROScene]:
    """Generate a multi-region, multi-season, multi-resolution synthetic ISRO dataset (GeoTIFF + manifest).

    Regions:
      - rajasthan_desert  (train) — Thar Desert: LISS-III ref + LISS-III summer + AWiFS winter + EOS-04 SAR
      - deccan_urban      (train) — Pune/Deccan: LISS-III ref + LISS-IV monsoon + AWiFS summer + EOS-04 SAR
      - himalaya_mountain (val)   — Uttarakhand: LISS-III ref + LISS-III winter + AWiFS spring
      - godavari_delta    (test)  — Coastal/Delta (unseen): LISS-III ref + LISS-IV post-monsoon + AWiFS winter + EOS-04 SAR
    """
    rng = np.random.default_rng(seed)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    crs = CRS.from_epsg(32643)  # UTM 43N (Central/West India)
    base_gsd = 23.5

    region_specs = [
        ("rajasthan_desert", "train", "desert", 300000.0, 2950000.0, [
            ("LISS3_ref_winter", "LISS3", "optical", "reference", "2024-01-18", 46.0, 23.5, "winter", (0, 0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 1.0, 0.0, 0.0),
            ("LISS3_tgt_summer", "LISS3", "optical", "target", "2024-05-22", 71.0, 23.5, "summer", (4, -3), (1.18, 1.12, 1.05), (0.06, 0.04, 0.03), 0.88, 0.05, 0.3),
            ("AWIFS_tgt_monsoon", "AWIFS", "optical", "target", "2024-08-14", 66.0, 56.0, "monsoon", (-3, 2), (0.82, 0.90, 0.86), (-0.03, 0.02, 0.04), 1.14, 0.07, 1.1),
            ("EOS04_sar_summer", "EOS04", "sar", "target", "2024-05-25", 0.0, 18.0, "summer", (5, -4), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 1.0, 0.0, 0.0),
        ]),
        ("deccan_urban", "train", "urban", 380000.0, 2050000.0, [
            ("LISS3_ref_postmon", "LISS3", "optical", "reference", "2024-11-05", 54.0, 23.5, "post-monsoon", (0, 0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 1.0, 0.0, 0.0),
            ("LISS4_tgt_summer", "LISS4", "optical", "target", "2024-04-12", 68.0, 5.8, "summer", (-4, 3), (1.15, 1.08, 1.02), (0.05, 0.03, 0.02), 0.90, 0.04, 0.0),
            ("AWIFS_tgt_winter", "AWIFS", "optical", "target", "2024-01-28", 49.0, 56.0, "winter", (3, 4), (0.84, 0.88, 0.92), (-0.02, -0.01, 0.03), 1.12, 0.06, 1.0),
            ("EOS04_sar_winter", "EOS04", "sar", "target", "2024-02-02", 0.0, 18.0, "winter", (-5, 3), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 1.0, 0.0, 0.0),
        ]),
        ("himalaya_mountain", "val", "mountain", 450000.0, 3360000.0, [
            ("LISS3_ref_autumn", "LISS3", "optical", "reference", "2024-10-19", 50.0, 23.5, "autumn", (0, 0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 1.0, 0.0, 0.0),
            ("LISS3_tgt_winter", "LISS3", "optical", "target", "2024-01-10", 36.0, 23.5, "winter", (3, -2), (0.85, 0.89, 0.96), (0.04, 0.05, 0.07), 1.10, 0.05, 0.3),
            ("AWIFS_tgt_spring", "AWIFS", "optical", "target", "2024-04-20", 64.0, 56.0, "spring", (-2, 3), (1.14, 1.10, 1.04), (0.03, 0.02, 0.01), 0.92, 0.05, 1.0),
        ]),
        ("godavari_delta", "test", "delta", 520000.0, 1850000.0, [
            ("LISS3_ref_winter", "LISS3", "optical", "reference", "2024-02-11", 53.0, 23.5, "winter", (0, 0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 1.0, 0.0, 0.0),
            ("LISS4_tgt_summer", "LISS4", "optical", "target", "2024-05-15", 73.0, 5.8, "summer", (4, 3), (1.16, 1.09, 1.03), (0.05, 0.04, 0.02), 0.89, 0.05, 0.0),
            ("AWIFS_tgt_monsoon", "AWIFS", "optical", "target", "2024-08-22", 67.0, 56.0, "monsoon", (-3, -4), (0.83, 0.91, 0.88), (-0.02, 0.03, 0.05), 1.13, 0.06, 1.0),
            ("EOS04_sar_monsoon", "EOS04", "sar", "target", "2024-08-24", 0.0, 18.0, "monsoon", (4, -3), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 1.0, 0.0, 0.0),
        ]),
    ]

    manifest_items = []
    # Full canvas is (grid_size, int(grid_size * 1.45)) so ref (left) and target (right) overlap ~55%
    canvas_w = int(grid_size * 1.45)
    canvas_h = grid_size
    tile_w = grid_size
    right_col0 = canvas_w - tile_w

    for region, split, terrain, x0, y0, tiles in region_specs:
        rdir = root / region
        rdir.mkdir(parents=True, exist_ok=True)
        canvas = _make_base_terrain(canvas_h, canvas_w, terrain, rng)

        for (sid, sensor, modality, role, date_s, sun_el, gsd_m, season,
             (dx_px, dy_px), gain, bias, gamma, haze, blur_sig) in tiles:
            # Reference covers left [0 : tile_w]; Target covers right [right_col0 : canvas_w]
            if role == "reference":
                col_start = 0
                patch = canvas[:, :, col_start:col_start + tile_w].copy()
            else:
                col_start = right_col0
                patch = canvas[:, :, col_start:col_start + tile_w].copy()
                if modality == "optical":
                    patch = _apply_radiometric_shift(
                        patch, np.array(gain, dtype=np.float32), np.array(bias, dtype=np.float32),
                        gamma, haze, blur_sig, rng,
                    )
                else:
                    patch = _simulate_eos04_sar(patch, rng)

            # Simulate residual georeferencing error by shifting the raster's Affine origin by (dx_px, dy_px)
            # (so pixel content is displaced relative to its declared map coordinates)
            tile_x0 = x0 + (col_start - dx_px) * base_gsd
            tile_y0 = y0 + dy_px * base_gsd

            # Resample to native sensor GSD so multi-resolution ingestion is genuinely exercised
            scale_factor = base_gsd / gsd_m
            out_h = max(32, int(round(canvas_h * scale_factor)))
            out_w = max(32, int(round(tile_w * scale_factor)))
            actual_gsd_x = (tile_w * base_gsd) / out_w
            actual_gsd_y = (canvas_h * base_gsd) / out_h
            resized = np.stack([
                cv2.resize(patch[b], (out_w, out_h), interpolation=cv2.INTER_AREA if scale_factor < 1 else cv2.INTER_LINEAR)
                for b in range(patch.shape[0])
            ])
            t = Affine(actual_gsd_x, 0.0, tile_x0, 0.0, -actual_gsd_y, tile_y0)
            tif_path = rdir / f"{sid}.tif"
            write_geotiff(str(tif_path), resized, crs, t, nodata=0.0, as_uint8=True)

            # Also write ISRO-style BAND_META.txt for the first reference scene
            if role == "reference":
                (rdir / "BAND_META.txt").write_text(
                    f"SatID=RESOURCESAT-2A\nSensor={sensor}\nDateOfPass={date_s}\nSunElevationAtCenter={sun_el}\n",
                    encoding="utf-8",
                )

            manifest_items.append({
                "scene_id": f"{region}__{sid}",
                "region": region,
                "sensor": sensor,
                "modality": modality,
                "role": role,
                "split": split,
                "path": f"{region}/{sid}.tif",
                "acquisition_date": date_s,
                "sun_elevation_deg": sun_el,
                "gsd_m": gsd_m,
                "season": season,
                "terrain": terrain,
                "true_shift_m": [float(dx_px * base_gsd), float(dy_px * base_gsd)],
            })

    (root / "manifest.json").write_text(json.dumps(manifest_items, indent=2), encoding="utf-8")
    return discover_isro_scenes(root)
