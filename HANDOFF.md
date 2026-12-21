# Session Handoff Checkpoint — `13_TRINETRA` (God-Tier Space-Startup Sprint)

## Current State
- **Repo Root**: `/home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/2_EO_Civil/13_TRINETRA/`
- **Latest Verified Commit**: **`4546ca1`** (`main`, clean working tree) — FastAPI ONNX INT8 serving endpoint (`src/deploy/api.py`), `Dockerfile`, GitHub Actions CI, `4.68M` CPCB rows + NASA FIRMS + ERA5 PBLH + sovereign ISRO imagery.
- **Current Headline Benchmarks**:
  - Temporal OOD (2025, `505.7k` hrs): `TrinetraPINN (λ=5)` `R² = 0.6005 ± 0.0102` (best `0.6133`), `GRAP-IV F1 = 0.5062` (best), `3.32%` wind-dilution violations (vs `HistGBR` `R² = 0.6078`, `9.03%`).
  - Spatial Held-Out (`729.2k` hrs, 15 unseen stations): `TrinetraPINN (λ=5)` `R² = 0.6194 ± 0.0050` (best `0.6265`), `3.77%` violations (**trails `HistGBR` `R² = 0.6358`**).
  - Edge ONNX INT8: `29.47 KB`, `0.326 ms` p50 (`786.1k samples/s`), `ΔR² = +0.0004`.

## Ordered God-Tier Upgrades (Fresh Thread, Reference `@13_TRINETRA/HANDOFF.md`)
1. **Beat `HistGBR` on Spatial `R²` (`> 0.636`) + Hard `0.00%` Physics**: Replace static `MLP_res` with a lightweight temporal sequence block (1D-TCN / GRU over 48h synoptic lags) and enforce **architectural wind-dilution monotonicity** (`0.00%` violations instead of `3.3–3.8%`).
2. **Real Sovereign Feature Ablation**: Extract numeric features from existing local MOSDAC `INSAT-3DR` HDF5s (`MIR 3.9 µm − TIR1 10.8 µm` anomaly) and `OCM-3` AOD into a table: `Ground-only` → `+FIRMS` → `+ERA5 PBLH` → `+INSAT-3DR/OCM-3`.
3. **Adaptive Conformal SLAs + `+24h/+48h` GRAP-IV Alerts**: Replace constant `±89.4 µg/m³` Delhi-NCR bands with normalized/heteroscedastic split conformal intervals, plus cloud-dropout degradation test (`FIRMS`/`OCM-3` masked for 48h).
4. **Enrich `/predict` Contract + Sync Website**: Return point estimate + `P10/P50/P90` + GRAP-IV tier + dominant attribution driver (`local` vs `upwind burning` vs `PBLH inversion`); update `human1sh.github.io/projects/trinetra/index.html` and push.

## Constraints
- `.env` is gitignored — never print or commit.
- Redirect verbose training/test logs (`cmd > run.log 2>&1`) and inspect tails only.
