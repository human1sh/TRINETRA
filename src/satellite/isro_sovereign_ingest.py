"""100% Sovereign ISRO Data Ingestor (Bhoonidhi STAC API + MOSDAC INSAT-3DR HDF5).

Authenticates using local `.env` credentials (`BHOONIDHI_USER`, `BHOONIDHI_PASS`,
`MOSDAC_USER`, `MOSDAC_PASS`) via official ISRO APIs:
  1. MOSDAC (`mosdac.gov.in/download_api`): Downloads real `INSAT-3DR` (`3RIMG_L1B_STD`)
     full-disk multi-wavelength HDF5 granules (VIS, SWIR, MIR 3.9 um, TIR1 10.8 um, TIR2 12 um)
     for peak Kharif parali (Nov 2024) and peak Central India/Nagpur fire season (Apr 2025).
  2. Bhoonidhi (`bhoonidhi-api.nrsc.gov.in`): Queries and downloads real ISRO quicklooks &
     STAC metadata across Nagpur, Delhi-NCR, Punjab, MP, and Chennai for:
       - ResourceSat-2A_LISS3_L2 (Optical + SWIR)
       - EOS-04_SAR-MRS_L2B (C-band SAR 5.6 cm)
       - NISAR_SSAR_GCOV (S-band SAR 9.4 cm)
       - EOS-06_OCM-LAC_AOD_8day_500m (500 m Aerosol Optical Depth)
       - CartoSat-1_PAN_CartoDEM_30m (Terrain DEM)
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from src.trinetra_config import PROJECT_ROOT, resolve_path


def load_dotenv_secrets(env_path: Path | None = None) -> dict[str, str]:
    """Read KEY=VALUE pairs from local .env without logging secret values."""
    p = env_path if env_path is not None else (PROJECT_ROOT / ".env")
    env: dict[str, str] = {}
    if not p.exists():
        return env
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def get_bhoonidhi_token(env: dict[str, str]) -> str:
    resp = requests.post(
        "https://bhoonidhi-api.nrsc.gov.in/auth/token",
        json={
            "userId": env["BHOONIDHI_USER"],
            "password": env["BHOONIDHI_PASS"],
            "grant_type": "password",
        },
        timeout=20,
    )
    resp.raise_for_status()
    return str(resp.json()["access_token"])


def get_mosdac_token(env: dict[str, str]) -> str:
    resp = requests.post(
        "https://mosdac.gov.in/download_api/gettoken",
        json={"username": env["MOSDAC_USER"], "password": env["MOSDAC_PASS"]},
        timeout=20,
    )
    resp.raise_for_status()
    return str(resp.json()["access_token"])


def download_mosdac_insat3dr_granules(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Download 2 real INSAT-3DR L1B HDF5 granules (Nov 2024 Kharif & Apr 2025 Nagpur/MP fire peak)."""
    env = load_dotenv_secrets()
    out_dir = resolve_path(cfg, "data/isro_sovereign/mosdac_insat3dr")
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("kharif_parali_2024_11_18", "3RIMG_L1C_ASIA_MER", "2024-11-18", "0845"),
        ("rabi_nagpur_2025_04_24", "3RIMG_L1C_ASIA_MER", "2025-04-24", "0845"),
    ]

    token = get_mosdac_token(env)
    manifest: dict[str, Any] = {"dataset": "INSAT-3DR 3RIMG_L1C_ASIA_MER (Asia-Mercator Multi-Wavelength)", "granules": {}}

    for label, ds_id, date_str, pref_hhmm in targets:
        rs = requests.get(
            "https://mosdac.gov.in/apios/datasets.json",
            params={"datasetId": ds_id, "startTime": date_str, "endTime": date_str, "count": 48},
            timeout=25,
        )
        rs.raise_for_status()
        entries = rs.json().get("entries", [])
        if not entries:
            print(f"[mosdac] No {ds_id} entries found for {date_str}")
            continue

        chosen = next((e for e in entries if f"_{pref_hhmm}_" in str(e.get("identifier", ""))), entries[len(entries) // 2])
        granule_id = str(chosen["id"])
        ident = str(chosen["identifier"])
        out_path = out_dir / f"{label}__{ident}"

        print(f"[mosdac] Downloading real INSAT-3DR HDF5 ({ds_id}): {ident} (id={granule_id}) ...")
        subprocess.run(
            [
                "curl",
                "-sS",
                "-L",
                "-C",
                "-",
                "--retry",
                "8",
                "--retry-delay",
                "5",
                "-H",
                f"Authorization: Bearer {token}",
                "-o",
                str(out_path),
                f"https://mosdac.gov.in/download_api/download?id={granule_id}",
            ],
            check=True,
        )

        size_mb = round(out_path.stat().st_size / 1e6, 2)
        manifest["granules"][label] = {
            "dataset_id": ds_id,
            "date": date_str,
            "id": granule_id,
            "identifier": ident,
            "path": str(out_path),
            "size_mb": size_mb,
            "from_cache": False,
        }
        print(f"[mosdac] Saved {out_path.name} ({size_mb} MB)")

    manifest["created_at_utc"] = datetime.now(UTC).isoformat()
    with (out_dir / "mosdac_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def download_bhoonidhi_sovereign_catalog(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Query Bhoonidhi STAC for real ISRO 5-sensor stack over Nagpur + Delhi + Punjab + MP + Chennai."""
    env = load_dotenv_secrets()
    out_dir = resolve_path(cfg, "data/isro_sovereign/bhoonidhi")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "bhoonidhi_manifest.json"

    if not force and manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    token = get_bhoonidhi_token(env)
    hdr = {"Authorization": f"Bearer {token}", "Accept": "application/json"}

    cities_bbox = {
        "Nagpur": "78.5,20.7,79.6,21.6",
        "Delhi-NCR": "76.7,28.2,77.7,29.0",
        "Punjab-Source": "74.5,30.2,76.5,31.8",
        "MP-Source": "75.5,22.4,78.0,23.8",
        "Chennai": "79.8,12.7,80.5,13.4",
    }
    collections = [
        "ResourceSat-2A_LISS3_L2",
        "EOS-04_SAR-MRS_L2B",
        "NISAR_SSAR_GCOV",
        "EOS-06_OCM-LAC_AOD_8day_500m",
        "CartoSat-1_PAN_CartoDEM_30m",
    ]

    catalog: dict[str, Any] = {"cities": {}, "created_at_utc": datetime.now(UTC).isoformat()}
    for city, bbox in cities_bbox.items():
        city_dir = out_dir / city.lower().replace("-", "_")
        city_dir.mkdir(parents=True, exist_ok=True)
        catalog["cities"][city] = {}

        for col in collections:
            try:
                r = requests.get(
                    f"https://bhoonidhi-api.nrsc.gov.in/data/collections/{col}/items",
                    headers=hdr,
                    params={"bbox": bbox, "limit": 3},
                    timeout=25,
                )
                if r.status_code != 200:
                    continue
                feats = r.json().get("features", [])
                if not feats:
                    continue
                f0 = feats[0]
                item_id = str(f0.get("id", "unknown"))
                dt = str(f0.get("properties", {}).get("datetime", ""))
                thumb_url = f0.get("assets", {}).get("thumbnail", {}).get("href", "")
                meta_url = f0.get("assets", {}).get("metadata", {}).get("href", "")

                thumb_path = city_dir / f"{col}__{item_id}.jpg"
                if thumb_url and (force or not thumb_path.exists()):
                    rt = requests.get(thumb_url, timeout=25)
                    if rt.status_code == 200 and len(rt.content) > 1000:
                        thumb_path.write_bytes(rt.content)

                catalog["cities"][city][col] = {
                    "item_id": item_id,
                    "datetime": dt,
                    "bbox": f0.get("bbox"),
                    "thumbnail_path": str(thumb_path) if thumb_path.exists() else None,
                    "metadata_url": meta_url,
                    "n_available": len(feats),
                }
                print(f"[bhoonidhi] {city:13s} | {col:29s} | {item_id[:36]} ({dt[:10]})")
            except Exception as exc:
                print(f"[bhoonidhi] WARN {city} {col}: {exc}")

    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(catalog, fh, indent=2)
    return catalog
