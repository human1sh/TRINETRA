# TRINETRA — Multi-Wavelength Space-to-Ground EO & Physics-Regularized Air-Quality PINN

[![CI](https://github.com/human1sh/TRINETRA/actions/workflows/ci.yml/badge.svg)](https://github.com/human1sh/TRINETRA/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/) [![Case Study](https://img.shields.io/badge/Case%20Study-human1sh.github.io-d4953a.svg)](https://human1sh.github.io/projects/trinetra/) [![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688.svg)](https://fastapi.tiangolo.com/) [![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-FP32%20%2F%20INT8-005CED.svg)](https://onnxruntime.ai/)

**TRINETRA** is a unified, self-contained **Space-to-Ground Earth Observation & Scientific Machine Learning (SciML)** system that couples:
1. **Real Multi-Wavelength Satellite Fire, Plume & Co-Registration Pipeline:**
   - **Real 2019–2025 Active Fires:** NASA FIRMS MODIS Collection 6.1 Thermal IR (`3.9 / 11 µm`) India fire detections aggregated over upwind fetch boxes into fire radiative power (FRP), fire count, and **24h & 48h synoptic advection lags** (`frp_firms`, `frp_lag24`, `frp_lag48`, `fire_count_7d`, `frp_weighted_3d`, `fire_count_30d`). All six features are derived from NASA FIRMS fire counts and FRP (not SAR, OCM-3, or optical imagery).
   - **Real Satellite Imagery Visualizations:** Gap-free NASA GIBS `VIIRS` / `MODIS` True Color satellite maps overlaid with real FIRMS Thermal IR hotspots over **Punjab → Delhi-NCR**, **MP/Vidarbha → Nagpur**, and **Chennai**.
   - **ISRO Multi-Sensor Co-Registration & Radiometric Mosaicking (`src/isro_pipeline.py`):** Oriented-gradient masked NCC (`EOS-04` C-band SAR ↔ Optical) and `RadNormUNet` for `Resourcesat-2/2A` (`AWiFS`, `LISS-III`, `LISS-IV`).
2. **Per-Cluster Space-to-Ground Atmospheric Dispersion PINN (Integrated `PRAVAAH`):**
   - Trained on **4.68M real hourly CPCB CAAQM records across 83 stations** (2019–2025) spanning **5 Indian regimes**: **Delhi-NCR** (Receptor · IGP), **Punjab-Source** (Ludhiana/Patiala/Amritsar), **Nagpur** (Receptor · Central Plateau), **MP-Source** (Bhopal/Indore), and **Chennai** (Coastal Control), coupled with **real hourly ERA5 Planetary Boundary Layer Height (`PBLH`)**.
   - Enforces per-cluster background/ventilation physics ($C_{\text{bg},c}$, $v_{0,c}$), ERA5 boundary-layer dilution, strictly non-negative upwind burning weights ($w_{\text{sat}} \ge 0$), hybrid log+linear Huber loss, autograd wind-dilution monotonicity ($\partial \widehat{\text{PM}}_{2.5}/\partial v_{\text{wind}} \le 0$), and **distribution-free 90% Split Conformal Prediction Intervals**.
3. **Edge-Ready ONNX FP32/INT8 Deployment:** Exports `TrinetraPravaahPINN` and `RadNormUNet` to ONNX Runtime with automated latency benchmarking and quantization-drift guardrails.

---

## Architecture

$$\widehat{\text{PM}}_{2.5}(x) = \underbrace{\left[C_{\text{bg},c} + \frac{\text{softplus}\!\left(w_{\text{loc}}^\top x_{\text{loc}} + w_{\text{sat}}^\top x_{\text{sat}} + b\right) + 1}{(v_{\text{wind}} + v_{0,c})\,(1 + \beta_{\text{pblh}} \cdot \text{PBLH}_{\text{km}})}\right] \cdot \left[1 + \alpha_{\text{RH}} \max\!\left(0, \tfrac{\text{RH}}{100} - 0.5\right)^2\right]}_{\text{Per-Cluster Algebraic Box-Model Backbone } (>0,\; w_{\text{sat}} \ge 0,\; \partial/\partial v_{\text{wind}} < 0)} \cdot \exp\!\left(1.2 \cdot \tanh(\text{MLP}_{\text{res}}(x))\right)$$

Trained with hybrid log-space + linear Huber loss plus the exact autograd wind-dilution penalty $\lambda_{\text{mono}} \cdot \mathbb{E}\!\left[\text{ReLU}\!\left(\partial \widehat{\text{PM}}_{2.5} / \partial v_{\text{wind}}\right)^2\right]$.

---

## Verified Benchmark Results (Real 2019–2025 CPCB + Real FIRMS + Real ERA5 PBLH, 3 Seeds)

### 0. Matched 25-Feature Attribution Ablation (`outputs/trinetra/reports/pinn_attribution_ablation.json`, lead comparison)
On identical `OOD 2025` split (`170k` train / `100k` test, `seed=42`, same 25 features), **gradient boosting (`HistGBR`) beats both the `PINN` and `MLP` on MAE and $R^2$**, and zeroing the 6 FIRMS fire features moves MAE by only `0.03–0.31 µg/m³`. Lead with **physical consistency (`0.00%` wind-dilution violations)** and **adaptive 90% split conformal intervals**, not raw MAE superiority.

| Model (25 matched features) | With Fire MAE / $R^2$ | No Fire MAE / $R^2$ | Smoke MAE (with / no fire) | Monsoon $R^2$ (with / no fire) |
| :--- | ---: | ---: | ---: | ---: |
| **`HistGBR` (matched)** | **`29.99 / 0.6605`** | `30.02 / 0.6660` | `39.21 / 38.01` | `0.2865 / 0.2635` |
| `PINN` | `31.37 / 0.6432` | `31.68 / 0.6361` | `40.47 / 40.37` | `0.2716 / 0.2778` |
| `MLP` (matched) | `31.83 / 0.6550` | `31.98 / 0.6568` | `41.36 / 39.06` | `0.2110 / 0.2046` |

#### Seasonal 90% Conformal Coverage & Smoke-Day Satellite Lift (`pinn_seasonal_conformal.json`, `seasonal_smoke_breakdown.json`)
| Season (`n`) | PINN MAE / $R^2$ | Seasonal `q90` (±µg/m³) | Coverage |
| :--- | :---: | :---: | :---: |
| **Winter** (`25,328`) | `49.55 / 0.5378` | `±115.2` | `90.7%` |
| **Pre-Monsoon** (`25,669`) | `25.47 / 0.3414` | `±58.3` | `91.7%` |
| **Monsoon** (`32,292`) | `13.12 / 0.2716` | **`±31.3`** | `93.0%` |
| **Post-Monsoon** (`16,711`) | `48.17 / 0.5311` | `±124.0` | `91.3%` |

- **Where fire features actually help (`FRP ≥ 6.28` smoke days, `n=14,806`):** `HistGBR` improves **`MAE 50.89 → 47.38` (`R² 0.432 → 0.504`, `+0.072`)** on smoke days, vs. nearly flat on non-smoke days (`38.66 → 38.50`).
- **Operational GRAP-IV Alert Metrics (`onnx_benchmark_summary.json`, INT8 passed guardrail):** **`Precision = 0.5739`**, **`Recall = 0.4459`**, **`F1 = 0.5019`** (`0.00%` negative predictions).
- **Real CPCB Station Data-Quality Audit (`scripts/audit_station_qa.py` → `station_qa_audit.json`, `4.68M` rows / `83` stations):** global `PM2.5` missingness **`15.42%`** (`at: 46.65%`, `ws/rh/wd: ~27.4%`), **`5` stations** with `>1%` stuck-sensor `6h` flatlines (worst: `site_5856` `4.21%`, `site_5395` `3.93%`, `site_5393` `2.94%`), **`15` stations** with physical outliers (`<0` or `>999 µg/m³`), and worst missingness at `site_5618` (`83.01%`).

### 1. Predictive Accuracy vs. Physical Consistency (Full Multi-Seed Runs)

| Split | Model | $R^2$ ↑ | MAE ($\mu\text{g/m}^3$) ↓ | GRAP-IV F1 ↑ | Wind-Dilution Violations (%) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Temporal OOD (2025)** *(505.7k hrs, 69 stations)* | `HistGBR` | `0.6078 ± 0.0012` | `31.60` | `0.4773` | `9.03%` |
| | `UnconstrainedMLP` | `0.6143 ± 0.0033` | `29.68` | `0.3964` | `16.46%` |
| | `SpaceGroundBox` *(pure physics)* | `0.4552 ± 0.0012` | `35.14` | `0.1010` | `0.00%` |
| | `TrinetraPINN (λ=0)` | `0.6117 ± 0.0026` | `29.81` | `0.4378` | `18.81%` |
| | **`TrinetraPINN (λ=5, severity-weighted)`** | **`0.6005 ± 0.0102`** *(best `0.6133`)* | **`31.13`** | **`0.5062` (best)** | **`3.32%` (5.0× ↓ vs MLP)** |
| | **`TrinetraHardMonoPINN` (architectural, `WS` masked)** | `0.5998` | **`30.63` (best vs HistGBR)** | `0.4631` | **`0.00%` (guaranteed)** |
| **Spatial Held-Out** *(729.2k hrs, 15 unseen stations)* | `HistGBR` | `0.6358 ± 0.0017` | `31.58` | `0.4816` | `5.46%` |
| | `UnconstrainedMLP` | `0.5987 ± 0.0036` | `31.42` | `0.3002` | `12.38%` |
| | `TrinetraPINN (λ=0)` | `0.6055 ± 0.0088` | `31.08` | `0.3710` | `18.32%` |
| | **`TrinetraPINN (λ=5, severity-weighted)`** | **`0.6194 ± 0.0050`** *(best `0.6265`)* | **`31.65`** | **`0.4769`** | **`3.77%` (3.3× ↓ vs MLP)** |
| | **`TrinetraHardMonoPINN` (architectural, `WS` masked)** | `0.6085` | `32.23` | **`0.4892` (best)** | **`0.00%` (guaranteed)** |

### 1b. Satellite Cloud-Dropout Robustness & Adaptive Conformal SLAs (`scripts/eval_hard_mono_and_dropout.py`)
- **All-weather cloud-dropout audit** (zeroing all 6 satellite fire/plume features at inference):
  - **Temporal OOD (2025):** `R² 0.5998 → 0.5485` (`−0.0513`), `MAE +1.17 µg/m³`, `GRAP-IV F1 0.4631 → 0.3834` (**`+0.080` F1 lift from EO**).
  - **Spatial Held-Out:** `R² 0.6085 → 0.5403` (`−0.0682`), `MAE +1.33 µg/m³`, `GRAP-IV F1 0.4892 → 0.3594` (**`+0.130` F1 lift from EO on unseen stations**).
- **Adaptive per-cluster 90% Split Conformal UQ** vs. global `±76.09 µg/m³` band (Temporal 2025, `90.34%` overall coverage): cuts half-width **`−60.3%` on Chennai (`±30.19`)**, **`−56.9%` on Nagpur (`±32.76`)**, **`−53.3%` on MP-Source (`±35.53`)**, **`−47.5%` on Punjab-Source (`±39.98`)**, while keeping Delhi-NCR honestly wide (`±93.01`, `90.29%` cov).

![Hard-Monotonic PINN & Adaptive Conformal SLAs](outputs/trinetra/figures/21_hard_mono_dropout_and_adaptive_uq.png)

### 1c. Feature Ablation, `INSAT-3DR` Numeric Stats, Ensemble & Lead-Time Forecasting (`scripts/eval_v3_upgrades.py`)
- **4-Stage Feature Ablation (Temporal OOD 2025):** `Ground-only` (`R² 0.6008 / MAE 32.21`) → `+ERA5 PBLH` (`0.6035 / 32.00`) → `+Satellite Fire/Plume` (`0.6033 / 31.76`) → **`Full` (`0.6042 / 31.64`, monotonic MAE drop `−0.58 µg/m³`)**.
- **3-Seed `HardMonoPINN` Ensemble (Spatial Held-Out):** **`R² = 0.6154`** (up from `0.6085` single seed), **`MAE = 31.76 µg/m³`**, **`0.00%` wind-dilution & negative violations**.
- **Lead-Time Forecasting (`>502k` hrs/horizon, Temporal 2025):** **`+0h` `R² 0.6074 / MAE 31.50 / F1 0.475`** · **`+24h` `R² 0.5521 / MAE 33.57 / F1 0.358`** · **`+48h` `R² 0.5264 / MAE 34.34 / F1 0.101`**.
- **Real `MOSDAC INSAT-3DR` (`3RIMG_L1C_ASIA_MER`) `MIR−TIR1` Numeric Extraction:** `Nov 18, 2024` (`2.81M` valid px, `p50=257.0`, `p99.5=335.0`, **`17,238` extreme hotspot px**) vs. `Apr 24, 2025` (`2.80M` valid px, `p50=204.0`, `p99.5=290.0`, **`15,421` extreme hotspot px**).
- **Per-Cluster API Conformal Widths:** `src/deploy/api.py` now maps each request's cluster one-hot vector directly to its calibrated 90% half-width (`±30.19` Chennai, `±32.76` Nagpur, `±35.53` MP-Source, `±39.98` Punjab-Source, `±93.01` Delhi-NCR).

![Feature Ablation & Lead-Time Forecasting](outputs/trinetra/figures/22_v3_ablation_and_forecast_skill.png)

### 2. Learned Physics & Real-Satellite Scientific Findings
* **Synoptic Transport Lags Dominate Instantaneous Fires:** Across both Temporal and Spatial splits on real NASA FIRMS data, the PINN learned **`frp_lag48` (`2.20`) > `frp_lag24` (`2.01`) > `fire_count_7d` (`1.81`) > `fire_count_30d` (`1.53`) > `frp_firms` (`1.33`) > `frp_weighted_3d` (`0.94`)**, confirming multi-day upwind smoke transport.
* **Learned Per-Cluster Basin Physics:** `Delhi-NCR` learned the highest background floor (`C_bg = 22.95 µg/m³`) and lowest mixing velocity (`v0 = 0.96 m/s`), while coastal `Chennai` learned the lowest floor (`15.34 µg/m³`) and higher ventilation (`1.59–2.23 m/s`), with ERA5 boundary-layer dilution `beta_pblh = 0.345 / km`.
* **Ground-Truth Source → Receptor Transport Lags:** Direct 6-hourly CPCB cross-correlation jumps sharply when shifting upwind source states forward in time — **`Punjab-Source → Delhi-NCR` (Oct–Nov): `0h r=0.51 → 6h peak r=0.704` (`daily r=0.759`)**, and **`MP-Source → Nagpur` (Apr–May): `0h r=0.30 → 6h peak r=0.418` (`daily r=0.461`)**.

### 3. 2025 Counterfactual Upwind Burning Attribution & 90% Split Conformal UQ

| Cluster | Observed Annual $\text{PM}_{2.5}$ | Conformal 90% Coverage (Target 90%) | Oct–Nov (Kharif *Parali*) Burning Share | Apr–May (Rabi / Forest) Burning Share | Mean Oct–Nov / Apr–May PBLH |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Delhi-NCR** *(Receptor · IGP)* | `96.47 µg/m³` (`2.41×` NAAQS) | **`91.06%`** (`±89.4`) | **`14.35%`** (`+10.48` [90% CI `10.35–10.51`] phys / `+25.81` full µg/m³) | `15.57%` | `453 m` / `933 m` |
| **Punjab-Source** *(Ludhiana/Patiala/Amritsar)* | `46.09 µg/m³` | **`94.00%`** (`±40.1`) | **`17.44%`** (`+9.31` phys µg/m³) | **`18.36%`** | `347 m` / `800 m` |
| **Nagpur** *(Receptor · Plateau)* | `45.38 µg/m³` | **`91.56%`** (`±32.1`) | `7.41%` | **`17.22%`** (`+6.34` phys / `+20.14` full µg/m³) | `483 m` / `989 m` |
| **MP-Source** *(Bhopal/Indore)* | `36.67 µg/m³` | **`90.99%`** (`±36.1`) | `9.54%` | **`19.91%`** (`+8.90` phys µg/m³) | `468 m` / `1091 m` |
| **Chennai** *(Coastal Control)* | `30.88 µg/m³` (`0.77×` NAAQS) | **`88.93%`** (`±30.2`) | **`1.14%`** (`+0.36` µg/m³) | `8.08%` | `536 m` / `650 m` |

### 4. CPU Edge Deployment (`ONNX Runtime`, batch = 256, `opset = 17`)

| Runtime | Artifact Size | p50 Latency | Throughput | Temporal 2025 $R^2$ | Guardrail |
| :--- | ---: | ---: | ---: | ---: | :--- |
| PyTorch FP32 | `40.08 KB` | `0.389 ms` | `658.7k samples/s` | `0.6133` | Baseline |
| **ONNX FP32** | `41.61 KB` | **`0.273 ms` (1.43×)** | **`939.2k samples/s`** | `0.6133` | Max abs diff `2.1e-4` |
| **ONNX INT8** | **`29.47 KB`** | **`0.326 ms` (1.19×)** | `786.1k samples/s` | **`0.6137`** | **PASS** ($\Delta R^2=+0.0004$, $\Delta\text{MAE}=+0.006$) |

---

## Reanalysis After Fire-Feature Renames (`scripts/eval_reanalysis_after_rename.py`)
Saved to `outputs/trinetra/reports/reanalysis_after_rename.json`.
- **High collinearity confirmed:** All 6 fire features derive from the same NASA FIRMS daily table. `frp_weighted_3d` correlates at `r = 0.949` with `frp_firms` and `r = 0.921` with `fire_count_7d`; `fire_count_7d` correlates at `r = 0.841–0.921` with every other fire feature.
- **Temporal OOD 2025 comparison (`n_train = 200k`, `n_test = 100k` real CPCB + ERA5 + FIRMS rows):**

| Feature Set | `Ridge` MAE / `R²` | `HistGradientBoosting` MAE / `R²` | `MLP (Huber)` MAE / `R²` |
| :--- | :---: | :---: | :---: |
| `cluster_mean` baseline | `60.30` / `0.0783` | — | — |
| `met + PBLH` only (no fire) | `54.12` / `0.2843` | `40.47` / `0.4617` | **`38.73` / `0.4828`** |
| **Pruned 3 fire (`frp_firms`, `frp_lag48`, `fire_count_30d`)** | `51.21` / `0.3135` | **`39.81` / `0.4629`** | `39.95` / `0.4312` |
| All 6 fire features (redundant) | `50.89` / `0.3187` | `40.19` / `0.4446` *(worse)* | `38.77` / `0.4552` |

- **Honest takeaways:** Dropping the 3 redundant fire features improves `HGB` (`−0.38 µg/m³` MAE, `+0.0183` `R²`), while on pooled full-year data a compact neural `MLP (Huber)` scores best on `met + PBLH` alone (`38.73 / 0.4828`). **The pooled average hides a sharp seasonal split** (below): fire features deliver massive gains during **post-monsoon *parali* burning (`−12.06 µg/m³` HGB MAE)** and **hurt during winter** (`+6.08 µg/m³`). Zero wind-direction monotonicity violations are a **built-in structural constraint**, not a learned discovery.

### Season & Smoke-Day Breakdown (`scripts/eval_seasonal_smoke_split.py`, Temporal OOD 2025)
| Slice | `n` rows | `HGB` (`met+PBLH` → `+3 fire`) | `MLP` (`met+PBLH` → `+3 fire`) |
| :--- | ---: | :---: | :---: |
| **Smoke days** *(top-25% nonzero `frp_firms`)* | `14,806` | `50.89` → **`47.38`** (`−3.51`) | `50.65` → `50.78` (`+0.13`) |
| Non-smoke days | `85,194` | `38.66` → `38.50` (`−0.16`) | **`36.65`** → `38.06` (`+1.41`) |
| **Post-monsoon (*parali* season)** | `16,711` | `65.13` → **`53.07`** (**`−12.06`!**) | `66.64` → **`61.93`** (**`−4.71`!**) |
| **Winter** *(no crop burning; PBLH trapping)* | `25,328` | **`66.10`** → `72.18` (`+6.08` worse) | **`59.69`** → `68.43` (`+8.74` worse) |
| Pre-monsoon | `25,669` | `31.30` → `31.31` (`+0.01`) | `29.45` → `30.12` (`+0.67`) |
| Monsoon | `32,292` | `14.90` → `14.33` (`−0.57`) | `15.21` → `14.04` (`−1.17`) |

- **Defensible claim:** Strong meteorology + PBLH prediction overall, with FIRMS fire features producing large gains **specifically during post-monsoon *parali* burning** (`−12.06 µg/m³` HGB, `−4.71 µg/m³` MLP) while hurting winter non-burning days — plus guaranteed wind-direction monotonicity by construction.

### Real `TrinetraPravaahPINN` Season × Smoke-Day & Seasonal 90% Conformal Calibration (`scripts/eval_pinn_seasonal_conformal.py`)
*Full 25-feature PINN (includes `NO2/SO2/CO/O3` co-pollutants + cluster indicators + box-model backbone; exact same `200k / 100k` Temporal OOD 2025 split):*

| Slice | `n` rows | `PINN` MAE (`µg/m³`) | `PINN` `R²` | Seasonal `q90` Half-Width | Empirical Coverage (Target `90%`) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **Pooled (all 2025)** | `100,000` | **`31.37`** | **`0.6432`** | `±82.6` *(global)* | **`91.5%`** |
| **Smoke days** | `14,806` | `40.47` | `0.5603` | — | — |
| Non-smoke days | `85,194` | `29.79` | `0.6572` | — | — |
| **Winter** | `25,328` | `49.55` | `0.5378` | `±115.2` | **`90.7%`** |
| **Pre-monsoon** | `25,669` | `25.47` | `0.3414` | `±58.3` | **`91.7%`** |
| **Monsoon** | `32,292` | `13.12` | `0.2716` | `±31.3` | **`93.0%`** |
| **Post-monsoon (*parali*)** | `16,711` | `48.17` | `0.5311` | `±124.0` | **`91.3%`** |

*(Note: PINN uses co-pollutants + cluster indicators in addition to `met+PBLH+fire`, so the `31.37` vs `38.73–39.81` gap reflects those extra channels — tested directly in the matched 2×2 ablation below.)*

### 2×2 Attribution Ablation: Architecture × Fire Features (`scripts/eval_pinn_attribution_ablation.py` → `docs/reports/pinn_attribution_ablation.json`)
Identical 2025 temporal OOD split (`170k train / 100k test`, `seed=42`), exact same 25 `FEATURE_NAMES`, matched `[64, 64, 32]` hidden dims for MLP, and L1-loss `HGB`:

| Model | Condition (`n_feat`) | MAE (µg/m³) | R² | Smoke MAE | Non-smoke MAE | Monsoon R² |
|---|---|---:|---:|---:|---:|---:|
| **`HGB` (matched)** | `with_fire` (`25`) | **`29.99`** | `0.6605` | `39.21` | **`28.39`** | **`0.2865`** |
| **`HGB` (matched)** | `no_fire` (`19`) | **`30.02`** | **`0.6660`** | **`38.01`** | `28.63` | `0.2635` |
| `MLP` (matched) | `with_fire` (`25`) | `31.83` | `0.6550` | `41.36` | `30.17` | `0.2110` |
| `MLP` (matched) | `no_fire` (`19`) | `31.98` | `0.6568` | `39.06` | `30.75` | `0.2046` |
| `TrinetraPravaahPINN` | `with_fire` (`25`) | `31.37` | `0.6432` | `40.47` | `29.79` | `0.2716` |
| `TrinetraPravaahPINN` | `no_fire` (`19`) | `31.68` | `0.6361` | `40.37` | `30.17` | `0.2778` |

- **What this settles:** (1) The earlier `31.37` vs `38.73–39.81` gap came from the **19 gas/calendar/cluster features**, not the PINN architecture — matched **`HGB` beats `PINN`** (`MAE 29.99` vs `31.37`, `R² 0.6605` vs `0.6432`), while `PINN` narrowly edges matched `MLP` on MAE (`31.37` vs `31.83`) and monsoon R² (`0.2716` vs `0.2110`). (2) **The 6 fire features add minimal pooled gain (`−0.03` to `−0.31 µg/m³` MAE)** and slightly *hurt* smoke-day MAE across all three models (`HGB 38.01 → 39.21`, `MLP 39.06 → 41.36`, `PINN 40.37 → 40.47`).

---

## Production Serving & CI (`src/deploy/api.py`, `Dockerfile`)

Minimal FastAPI service wrapping the **`29.47 KB` INT8 ONNX** `TrinetraPravaahPINN` model (`/health` + `/predict` with strict 25-feature validation, returning `pm25_ugm3`, `p10_ugm3`, `p90_ugm3`, `grap_tier`, and `dominant_driver`):

```bash
docker build -t trinetra-api .
docker run -p 8000:8000 -v $(pwd)/outputs/trinetra/models:/app/models:ro trinetra-api
# POST /predict {"features": [[...25 floats...]]}
```

## Quickstart

```bash
pip install -r requirements.txt
pytest -q

# Run Space-to-Ground TRINETRA pipeline (FIRMS + ERA5 + CPCB -> benchmark -> attribution/UQ -> ONNX -> figures + satellite maps)
python3 main.py trinetra

# Run ISRO multi-sensor co-registration & RadNormUNet mosaic pipeline
python3 main.py isro

# Launch interactive Streamlit dashboard (sovereign ISRO imagery, Nagpur pitch, all-cities diagnostics, benchmark, ONNX)
python3 main.py app

# Download sovereign ISRO Bhoonidhi 5-sensor stacks + MOSDAC INSAT-3DR HDF5s & render figures 10-19
python3 main.py sovereign
```

---

## Complete 20-Figure Publication Gallery (`outputs/trinetra/figures/`)

* **Core Benchmarks & Edge Deployment:** `01_benchmark_accuracy_vs_physics.png`, `02_burning_attribution_by_city.png`, `03_onnx_edge_deployment.png`
* **Pan-India Network & Multi-Wavelength Satellite Maps:** `04_satellite_parali_punjab_delhi.png`, `05_satellite_mp_nagpur_fires.png`, `06_satellite_chennai_control.png`, `07_four_wavelength_punjab_delhi.png`, `08_isro_sar_optical_coregistration.png`, `09_india_sensor_network_map.png`
* **100% Sovereign ISRO Imagery (MOSDAC + Bhoonidhi + Local LISS-III):**
  * `10_isro_insat3dr_india_multiwavelength.png` — Real MOSDAC `INSAT-3DR` (`3RIMG_L1C_ASIA_MER` HDF5: `VIS`, `SWIR`, `MIR 3.9 µm`, `TIR1 10.8 µm`)
  * `20_isro_insat3dr_nov_vs_apr_thermal.png` — Real MOSDAC `INSAT-3DR` seasonal contrast (`Nov 18, 2024` IGP smog vs. `Apr 24, 2025` Central India/Nagpur thermal anomaly)
  * `11_isro_bhoonidhi_nagpur_stack.png` & `12_isro_bhoonidhi_delhi_stack.png` — Real Bhoonidhi 5-sensor stacks (`Resourcesat-2A LISS-III`, `EOS-04 C-band SAR`, `NISAR S-band SAR`, `EOS-06 OCM-3 500 m AOD`, `CartoDEM 30 m`)
  * `13_isro_real_liss3_topic15_mosaic.png` — Real ISRO `Resourcesat-2 LISS-III` multi-season radiometric normalization (`topic15/`)
* **All-Cities Diagnostics & Nagpur Executive Pitch:**
  * `14_all_cities_wind_roses.png` — 5-city directional PM2.5 pollution wind roses
  * `15_all_cities_seasonal_pblh.png` — 5-city monthly PM2.5 vs. real ERA5 boundary-layer height
  * `16_nagpur_executive_pitch.png` — 4-panel Nagpur NMC/MPCB/NEERI pitch (NCAP gap, 12h MP→Nagpur lag, Spring 2025 conformal forecast, wind rose)
  * `17_delhi_conformal_episode.png` — 2025 Delhi-NCR Oct–Nov peak *parali* episode + 90% conformal UQ + real FIRMS FRP
  * `18_punjab_source_satellite_map.png` & `19_mp_source_satellite_map.png` — Dedicated source-belt satellite fire maps

---

## What a Hiring Team Can Reuse Tomorrow
- **Deployable API & Model:** `src/deploy/api.py` (FastAPI with per-cluster 90% split conformal widths) and `ONNX INT8` `TrinetraPravaahPINN` (`29.5 KB`, `p50=0.326 ms`, guardrail passed: `+0.006 µg/m³` MAE drift).
- **Verified Audits & Reports:** `outputs/trinetra/reports/pinn_attribution_ablation.json` (matched 25-feature `HistGBR` lead), `pinn_seasonal_conformal.json`, `seasonal_smoke_breakdown.json`, `onnx_benchmark_summary.json`, and `station_qa_audit.json` (`4.68M` rows / `83` stations).
