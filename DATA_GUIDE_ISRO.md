# ISRO Bhoonidhi / Bhuvan Data Collection Guide

This guide explains how to replace the synthetic sample scenes in `data/isro_sample/` with **100% real ISRO satellite data** from [Bhoonidhi](https://bhoonidhi.nrsc.gov.in/) and [Bhuvan](https://bhuvan.nrsc.gov.in/) (all freely downloadable under India's open geospatial data policy for resolutions ≥ 5 m).

---

## 1. Recommended ISRO Sensors (Free Open Data Tier)

| Sensor | Satellite | Native GSD | Bands | Role in Consolidated Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| **AWiFS** | Resourcesat-2 / 2A | ~56 m | G, R, NIR, SWIR | Coarse multi-temporal optical (tests 50 m end of Topic-15) |
| **LISS-III** | Resourcesat-2 / 2A | ~23.5 m | G, R, NIR, SWIR | Reference mosaic grid & primary multi-season tiles |
| **LISS-IV** | Resourcesat-2 / 2A | ~5.8 m | G, R, NIR | High-resolution optical (tests ~10× multi-resolution span) |
| **EOS-04 (RISAT-1A)** | EOS-04 | ~18–33 m | C-band SAR (HH/HV) | Cross-modal SAR-to-optical co-registration & cloud-resilient anchor |
| **CartoDEM** *(optional)* | Cartosat-1 | ~30 m | Elevation | Topographic context for Himalayan / Western Ghats AOIs |

---

## 2. Recommended Diverse Indian AOIs (Satisfies Topic-15 Terrain & Seasonal Coverage)

Download **overlapping adjacent or multi-temporal passes** (at least 1 reference scene + 2 target scenes from different seasons/sensors) for **4 distinct Indian biomes**:

1. **`rajasthan_desert` (Train)** — Jaisalmer / Bikaner (Thar Desert: bright sand, canals, strong seasonal sun-angle shifts).
2. **`deccan_urban` (Train)** — Pune / Western Ghats fringe (urban grid, reservoirs, monsoon vs. dry season contrast).
3. **`himalaya_mountain` (Validation)** — Dehradun / Garhwal Himalayas (steep topography, snow cover, shadow variations).
4. **`godavari_delta` (Held-Out Test)** — Godavari / Krishna River Delta, Andhra Pradesh (water bodies, dense irrigated croplands, coastal humidity/haze).

For each AOI, aim for:
- **1 Reference Tile:** `LISS-III` (clear winter/post-monsoon pass, < 10% cloud cover)
- **1 Multi-Temporal Target:** `LISS-III` or `LISS-IV` from a different season (summer or monsoon) overlapping the reference by ~30–60%
- **1 Multi-Resolution Target:** `AWiFS` (56 m) covering the same AOI
- **1 Cross-Modal SAR Tile:** `EOS-04` (MRS/CRS GeoTIFF) overlapping the same AOI

---

## 3. Step-by-Step Download on Bhoonidhi

1. Register / log in at [https://bhoonidhi.nrsc.gov.in/](https://bhoonidhi.nrsc.gov.in/).
2. Open **Browse & Order** -> draw a bounding box over one of the AOIs above.
3. Filter by **Satellite / Sensor**:
   - `Resourcesat-2` / `Resourcesat-2A` -> `LISS-III`, `LISS-IV`, `AWiFS`
   - `EOS-04` -> `MRS` or `CRS` (Analysis Ready Data / GeoTIFF)
4. Filter by **Date Range** (pick two distinct seasons, e.g. Jan–Feb vs. May–Jun or Oct–Nov) and **Cloud Cover < 15%**.
5. Add matching granules to your cart and download the GeoTIFF bundles (keep each scene's `BAND_META.txt` if provided).
6. If your LISS-III/AWiFS download comes as separate single-band files (`BAND2.tif`, `BAND3.tif`, `BAND4.tif`), stack them into a 3-band False-Color Composite (`NIR, Red, Green` or `Red, Green, Blue`) using GDAL or `rasterio`:
   ```bash
   gdal_merge.py -separate -o LISS3_ref_winter.tif BAND4.tif BAND3.tif BAND2.tif
   ```

---

## 4. Folder Layout & `manifest.json`

Place your downloaded GeoTIFFs inside `data/isro_bhoonidhi/`:

```text
data/isro_bhoonidhi/
├── manifest.json
├── rajasthan_desert/
│   ├── LISS3_ref_winter.tif
│   ├── LISS3_tgt_summer.tif
│   ├── AWIFS_tgt_monsoon.tif
│   └── EOS04_sar_summer.tif
├── deccan_urban/
│   └── ...
├── himalaya_mountain/
│   └── ...
└── godavari_delta/
    └── ...
```

Create `data/isro_bhoonidhi/manifest.json` (use `data/isro_sample/manifest.json` as a template):

```json
[
  {
    "scene_id": "godavari_delta__LISS3_ref_winter",
    "region": "godavari_delta",
    "sensor": "LISS3",
    "modality": "optical",
    "role": "reference",
    "split": "test",
    "path": "godavari_delta/LISS3_ref_winter.tif",
    "acquisition_date": "2024-02-11",
    "sun_elevation_deg": 53.0,
    "gsd_m": 23.5,
    "season": "winter",
    "terrain": "delta"
  }
]
```

*(Note: `sun_elevation_deg` and `acquisition_date` are printed inside each Bhoonidhi scene's `BAND_META.txt`.)*

---

## 5. Run the Consolidated Pipeline on Real ISRO Data

```bash
python -m src.isro_pipeline \
    --data-dir data/isro_bhoonidhi \
    --out-dir outputs/isro_real \
    --fig-dir results/isro_real \
    --epochs 40 \
    --target-gsd 23.5
```

Then inspect the mosaics, metrics, registration shifts, and INT8 benchmark in the interactive dashboard:

```bash
ISRO_RESULTS=outputs/isro_real streamlit run src/app.py
```
