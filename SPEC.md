# Project Specification: TRINETRA (Unified Multi-Wavelength ISRO EO + PRAVAAH Air-Quality PINN)

## 1. Objective & Scope
- **Goal**: Build a single, self-contained **Space-to-Ground Multi-Wavelength Burning-to-Pollution Intelligence System** inside `13_TRINETRA` that fuses **4-wavelength sovereign ISRO satellite observations** (Optical `LISS/AWiFS/OCM-3` + Thermal IR `INSAT-3DR/3DS` + C-band SAR `EOS-04` + S/L-band SAR `NISAR` + `CartoDEM`) with **all-India CPCB CAAQM ground-station air quality data** (`PRAVAAH` physics-regularized wind-dilution PINN) to detect upwind biomass/stubble/forest/coal burning through smoke/clouds and attribute its downwind `PM2.5` impact across India.
- **Success Criteria**:
  - **Satellite Stage (Preserved & Extended)**: Existing ISRO co-registration (`EOS-04` ↔ Optical) and `RadNormUNet` radiometric normalization pass all existing unit tests; new multi-wavelength burn/plume feature extractor outputs calibrated daily/hourly upwind emission indices (`FRP_insat`, `burn_area_sar`, `aod_plume_ocm3`, `fuel_mask_optical`).
  - **Space-to-Ground PINN Stage (Integrated PRAVAAH)**:
    - Outperforms or matches `HistGBR` and unconstrained `MLP` on strict temporal OOD (`train <= 2023`, `val = 2024`, `test = 2025`) and held-out station spatial splits across **Delhi-NCR** (Punjab/Haryana *parali*), **Nagpur** (Central India/MP stubble & forest fires), and **Chennai** (clean coastal negative control), with extensible pan-India CPCB cluster config.
    - Reduces physical wind-dilution violations ($\partial \widehat{\text{PM}}_{2.5}/\partial v_{\text{wind}} > 0$) by $\ge 4\times$ vs. unconstrained MLP, with `0.00%` negative predictions.
    - Demonstrates statistically significant upwind burning attribution during Oct–Nov (Delhi-NCR) and Apr–May (Nagpur/Delhi-NCR) while remaining near zero in Chennai.
  - **Edge Deployment**: Exports both `RadNormUNet` and `TrinetraPravaahPINN` to **ONNX FP32 & INT8** with explicit accuracy-drift guardrails ($|\Delta R^2| \le 0.005$, $|\Delta \text{MAE}| \le 0.5\;\mu\text{g/m}^3$).
- **Non-Goals**:
  - Do not modify or delete the standalone `9_PRAVAAH` repository; `13_TRINETRA` is 100% self-contained with zero cross-folder runtime imports.
  - Do not require manual Bhoonidhi/MOSDAC login to run CI/tests: provide deterministic synthetic/cached satellite-feature fallbacks alongside real Bhoonidhi/MOSDAC loaders.

## 2. Architecture & Data Flow
- **Inputs / Data**:
  1. **Ground Truth (All-India CPCB CAAQM, 2019–2025)**: Ingested via HTTP Range Parquet predicate pushdown from `Vonter/india-cpcb-aqi` (`pm25`, `pm10`, `ws`, `rh`, `at`, `sr`, `no2`, `so2`, `co`, `ozone`; configurable `region_clusters` defaulting to `Delhi-NCR`, `Nagpur`, `Chennai`, extensible to Punjab/MP/Jharkhand/Assam/Uttarakhand).
  2. **4-Wavelength ISRO Satellite Stack**:
     - `Resourcesat-2/2A` (`AWiFS 56 m` / `LISS-III 23.5 m` / `LISS-IV 5.8 m`): pre-burn crop/fuel mask & co-registered mosaics.
     - `EOS-06 OCM-3` (`360 m`, 13-band VNIR): regional smoke/aerosol plume optical depth (`aod_plume_ocm3`).
     - `INSAT-3DR / 3DS` (`MIR 3.9 µm`, `TIR 11 µm`, 15–30 min): day/night upwind active fire radiative power (`frp_insat`).
     - `EOS-04` (C-band `5.6 cm`) + `NISAR` (S/L-band `9.4–23.8 cm`): through-smog/cloud burned-parcel change index (`burn_area_sar`).
     - `CartoDEM 30 m`: basin topography & upwind transport corridor prior.
- **Core Logic / Equations**:
  1. **Multi-Wavelength Upwind Emission Index**: Co-register and radiometrically normalize satellite tiles (`src/registration.py`, `src/norm_unet.py`), then aggregate wind-advected upwind satellite features $x_{\text{sat}}(t) = [\text{FRP}_{\text{INSAT}}, \text{BurnArea}_{\text{SAR}}, \text{AOD}_{\text{OCM3}}, \text{FuelMask}_{\text{Opt}}]$ along the dominant upwind fetch cone for each city airshed.
  2. **Coupled Space-to-Ground Box-Model PINN (`TrinetraPravaahPINN`)**:
     $$\widehat{\text{PM}}_{2.5}(x) = \underbrace{\left[\frac{\text{softplus}\!\left(w_{\text{loc}}^\top x_{\text{loc}} + w_{\text{sat}}^\top x_{\text{sat}} + b\right) + 1}{v_{\text{wind}} + v_0}\right] \cdot \left[1 + \alpha_{\text{RH}} \max\!\left(0, \tfrac{\text{RH}}{100} - 0.5\right)^2\right]}_{\text{Algebraic Ventilation-Dilution Backbone } (>0,\; \partial/\partial v_{\text{wind}} < 0)} \cdot \exp\!\left(s \cdot \tanh(\text{MLP}_{\text{res}}(x))\right)$$
     where $w_{\text{sat}} \ge 0$ (enforced via `softplus`) ensures upwind burning/plume signals monotonically increase source loading.
  3. **Physics-Regularized Loss**:
     $$\mathcal{L} = \mathcal{L}_{\text{Huber}}(\widehat{\text{PM}}_{2.5}, \text{PM}_{2.5}) + \lambda_{\text{mono}} \cdot \mathbb{E}\!\left[\text{ReLU}\!\left(\frac{\partial \widehat{\text{PM}}_{2.5}}{\partial v_{\text{wind}}}\right)^2\right]$$
  4. **Counterfactual Attribution**: Decompose predicted $\text{PM}_{2.5}$ into (a) meteorology/wind effect, (b) local urban emissions ($x_{\text{loc}}$), and (c) upwind satellite-detected burning ($x_{\text{sat}}$) for NCAP & GRAP-IV audits.
- **Outputs**:
  - `outputs/models/`: Trained `RadNormUNet` & `TrinetraPravaahPINN` checkpoints + `ONNX FP32/INT8` artifacts.
  - `outputs/reports/`: JSON benchmark summary (5-seed temporal OOD + spatial held-out + upwind attribution + ONNX latency/drift).
  - `outputs/figures/`: Publication-ready diagnostic figures (multi-wavelength fusion, wind-dilution monotonicity, Delhi/Nagpur/Chennai burning attribution).
  - Unified CLI (`python3 main.py ...`) and Streamlit dashboard (`src/app.py`).

## 3. File Map & Verification
- `configs/trinetra.yaml`: Unified config (CPCB clusters, ISRO sensor paths/fallbacks, splits, PINN hyperparameters, ONNX guardrails).
- `src/isro_data.py`, `src/registration.py`, `src/norm_unet.py`, `src/radiometric.py`, `src/mosaic.py`, `src/isro_pipeline.py`: Existing ISRO multi-sensor co-registration, radiometric normalization, and mosaicking modules (preserved).
- `src/satellite/burning_features.py`: 4-wavelength upwind burning & plume feature extractor (`INSAT-3DR` + `EOS-04`/`NISAR` + `OCM-3` + `LISS/AWiFS` + deterministic offline fallback).
- `src/ground/cpcb_ingest.py`: Self-contained all-India CPCB CAAQM HTTP-Range Parquet ingestor & QA/QC auditor (integrated from `PRAVAAH`).
- `src/ground/features.py` & `src/ground/splits.py`: Temporal/meteorological feature engineering, space-to-ground join, and temporal/spatial OOD splits.
- `src/fusion/pinn.py` & `src/fusion/baselines.py`: `TrinetraPravaahPINN` (coupled box-model + autograd wind-dilution penalty + non-negative satellite source weights) and `HistGBR` / unconstrained `MLP` baselines.
- `src/eval/benchmark.py` & `src/eval/attribution.py`: 5-seed temporal/spatial benchmark, meteorology-normalized NCAP audit, and upwind burning attribution report.
- `src/deploy/onnx_bench.py`: Unified ONNX FP32/INT8 export, CPU latency benchmark, and accuracy-drift guardrail.
- `main.py`: Unified CLI entrypoint (`isro`, `ingest`, `benchmark`, `attribution`, `export`, `all`).
- `tests/test_trinetra_fusion.py` (+ existing `tests/`): Automated verification via `pytest -q`.
