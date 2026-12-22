"""Counterfactual Burning Attribution, Split Conformal 90% UQ, and Source-Receptor Lag Validation."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.fusion.pinn import TrinetraPravaahPINN, predict_torch_batched
from src.ground.features import LeakFreePreprocessor, SAT_SOURCE_INDICES, WS_IDX
from src.ground.splits import build_temporal_split, load_modeling_panel
from src.trinetra_config import resolve_path


def load_saved_trinetra_pinn(ckpt_path: Path) -> TrinetraPravaahPINN:
    """Reconstruct TrinetraPravaahPINN from a saved checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = TrinetraPravaahPINN(
        feat_mean=torch.from_numpy(np.asarray(ckpt["feat_mean"], dtype=np.float32)),
        feat_std=torch.from_numpy(np.asarray(ckpt["feat_std"], dtype=np.float32)),
        hidden_dims=list(ckpt["hidden_dims"]),
        dropout=float(ckpt["dropout"]),
        residual_bound=float(ckpt["residual_bound"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def _seasonal_mask(df: pd.DataFrame, season: str) -> np.ndarray:
    m = df["month"].to_numpy()
    if season == "annual":
        return np.ones(len(df), dtype=bool)
    if season == "kharif_parali_oct_nov":
        return (m == 10) | (m == 11)
    if season == "rabi_stubble_apr_may":
        return (m == 4) | (m == 5)
    raise ValueError(f"Unknown season: {season}")


def _compute_source_receptor_lags(panel: pd.DataFrame) -> dict[str, Any]:
    """Validate ground-truth CPCB PM2.5 transport lag (6-hourly & daily bins) from source to receptor."""
    pairs = [
        ("Punjab-Source", "Delhi-NCR", [10, 11], "Oct-Nov Kharif Parali"),
        ("MP-Source", "Nagpur", [4, 5], "Apr-May Rabi/Forest Fires"),
    ]
    out: dict[str, Any] = {}
    available = set(panel["cluster"].astype(str).unique())

    for src_cl, rec_cl, months, label in pairs:
        if src_cl not in available or rec_cl not in available:
            continue
        sub = panel.loc[panel["month"].isin(months) & panel["cluster"].isin([src_cl, rec_cl])].copy()
        sub["ts_6h"] = pd.to_datetime(sub["timestamp_ist"]).dt.floor("6h")
        sub["date_d"] = pd.to_datetime(sub["timestamp_ist"]).dt.floor("D")

        piv6 = sub.groupby(["ts_6h", "cluster"], observed=True)["pm25"].mean().unstack("cluster").sort_index()
        pivd = sub.groupby(["date_d", "cluster"], observed=True)["pm25"].mean().unstack("cluster").sort_index()
        if src_cl not in piv6.columns or rec_cl not in piv6.columns:
            continue

        # Reindex to regular 6-hourly & daily grids so shift(k) equals exact k*6h or k days
        piv6 = piv6.reindex(pd.date_range(piv6.index.min(), piv6.index.max(), freq="6h"))
        pivd = pivd.reindex(pd.date_range(pivd.index.min(), pivd.index.max(), freq="D"))

        lag_corrs_6h: dict[str, float] = {}
        best_lag_h = 0
        best_r_h = -1.0
        for step in (0, 1, 2, 3, 4, 6, 8):
            lag_h = step * 6
            s_shift = piv6[src_cl].shift(step)
            valid = s_shift.notna() & piv6[rec_cl].notna()
            if valid.sum() < 40:
                continue
            r = float(np.corrcoef(s_shift[valid], piv6[rec_cl][valid])[0, 1])
            lag_corrs_6h[f"lag_{lag_h}h"] = round(r, 4)
            if r > best_r_h:
                best_r_h = r
                best_lag_h = lag_h

        lag_corrs_daily: dict[str, float] = {}
        best_lag_d = 0
        best_r_d = -1.0
        for lag_d in (0, 1, 2, 3):
            s_shift = pivd[src_cl].shift(lag_d)
            valid = s_shift.notna() & pivd[rec_cl].notna()
            if valid.sum() < 25:
                continue
            r = float(np.corrcoef(s_shift[valid], pivd[rec_cl][valid])[0, 1])
            lag_corrs_daily[f"lag_{lag_d}d"] = round(r, 4)
            if r > best_r_d:
                best_r_d = r
                best_lag_d = lag_d

        out[f"{src_cl}_to_{rec_cl}"] = {
            "season": label,
            "best_lag_hours": best_lag_h,
            "peak_pearson_r": round(best_r_h, 4),
            "lag_correlations": lag_corrs_6h,
            "best_lag_days": best_lag_d,
            "peak_daily_r": round(best_r_d, 4),
            "daily_lag_correlations": lag_corrs_daily,
        }
    return out


def _bootstrap_ci90(arr: np.ndarray, n_boot: int = 200, seed: int = 42) -> list[float]:
    if len(arr) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    sample = arr if len(arr) <= 10_000 else rng.choice(arr, size=10_000, replace=False)
    means = np.empty(n_boot, dtype=np.float64)
    n = len(sample)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = float(sample[idx].mean())
    lo, hi = np.percentile(means, [5.0, 95.0])
    return [round(float(lo), 2), round(float(hi), 2)]


def run_attribution_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    """Decompose 2025 PM2.5 with split conformal 90% UQ and source-receptor lag validation."""
    processed_dir = resolve_path(cfg, cfg["paths"]["cpcb_processed_dir"])
    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    panel, sat_meta = load_modeling_panel(str(processed_dir / "trinetra_hourly_2019_2025.parquet"), cfg)
    split = build_temporal_split(panel, cfg)
    prep = LeakFreePreprocessor.fit(split.train)
    model = load_saved_trinetra_pinn(models_dir / "trinetra_pinn_best.pt")

    target_col = cfg["data"]["target_col"]
    alpha = float(cfg.get("conformal", {}).get("alpha", 0.10))

    # Split Conformal Calibration on 2024 validation set (per-cluster quantile)
    x_val = prep.transform_raw(split.val)
    y_val = split.val[target_col].to_numpy(dtype=np.float64)
    yp_val = predict_torch_batched(model, x_val).astype(np.float64)
    val_res = np.abs(y_val - yp_val)
    val_clusters = split.val["cluster"].astype(str).to_numpy()
    global_q = float(np.quantile(val_res, 1.0 - alpha))
    conformal_q_by_cluster: dict[str, float] = {}
    for cl in sorted(np.unique(val_clusters)):
        r_cl = val_res[val_clusters == cl]
        n_c = len(r_cl)
        q_level = min(1.0, np.ceil((n_c + 1) * (1.0 - alpha)) / max(n_c, 1))
        conformal_q_by_cluster[str(cl)] = round(float(np.quantile(r_cl, q_level)), 2)

    df_test = split.test.copy()
    x_test = prep.transform_raw(df_test)
    y_obs = df_test[target_col].to_numpy(dtype=np.float64)
    y_pred_full = predict_torch_batched(model, x_test).astype(np.float64)

    # Zero-burning counterfactual (set all 6 satellite burning/lag/scar/plume features to 0)
    x_no_burn = x_test.copy()
    x_no_burn[:, SAT_SOURCE_INDICES] = 0.0
    y_pred_no_burn = predict_torch_batched(model, x_no_burn).astype(np.float64)
    with torch.no_grad():
        y_phys_full = predict_torch_batched(model.backbone, x_test).astype(np.float64)
        y_phys_no_burn = predict_torch_batched(model.backbone, x_no_burn).astype(np.float64)

    # Meteorology-normalized counterfactual (replace 2025 wind speed with 2019-2024 climatology)
    hist_df = panel.loc[panel["year"] < int(cfg["splits"]["temporal_test_year"])]
    rng = np.random.default_rng(int(cfg["project"]["seed"]))
    x_clim_ws = x_test.copy()
    clusters_test = df_test["cluster"].astype(str).to_numpy()
    for cl in sorted(np.unique(clusters_test)):
        m_te = clusters_test == cl
        hist_ws = hist_df.loc[hist_df["cluster"] == cl, "ws"].dropna().to_numpy(dtype=np.float32)
        if len(hist_ws) > 0:
            x_clim_ws[m_te, WS_IDX] = rng.choice(hist_ws, size=int(m_te.sum()), replace=True)
    y_pred_clim = predict_torch_batched(model, x_clim_ws).astype(np.float64)

    grap_iv = float(cfg["physics"]["grap_iv_severe_pm25"])
    naaqs = float(cfg["physics"]["naaqs_annual_pm25"])

    results_by_cluster: dict[str, Any] = {}
    for cl in sorted(np.unique(clusters_test)):
        cl_mask = clusters_test == cl
        q_cl = conformal_q_by_cluster.get(str(cl), global_q)
        lo_pi = np.maximum(0.0, y_pred_full[cl_mask] - q_cl)
        hi_pi = y_pred_full[cl_mask] + q_cl
        emp_cov = float(100.0 * np.mean((y_obs[cl_mask] >= lo_pi) & (y_obs[cl_mask] <= hi_pi)))

        cl_entry: dict[str, Any] = {
            "n_hours_2025": int(cl_mask.sum()),
            "grap_iv_severe_hours": int((y_obs[cl_mask] > grap_iv).sum()),
            "naaqs_ratio": round(float(y_obs[cl_mask].mean() / naaqs), 2),
            "conformal_90_halfwidth_ugm3": round(float(q_cl), 2),
            "conformal_90_empirical_coverage_pct": round(emp_cov, 2),
            "seasons": {},
        }
        for season in ("annual", "kharif_parali_oct_nov", "rabi_stubble_apr_may"):
            sm = cl_mask & _seasonal_mask(df_test, season)
            if not sm.any():
                continue
            obs_mean = float(y_obs[sm].mean())
            full_mean = float(y_pred_full[sm].mean())
            clim_mean = float(y_pred_clim[sm].mean())
            weather_effect = full_mean - clim_mean
            met_norm_pm25 = obs_mean - weather_effect

            burn_arr_phys = np.maximum(0.0, y_phys_full[sm] - y_phys_no_burn[sm])
            burn_arr_full = np.maximum(0.0, y_pred_full[sm] - y_pred_no_burn[sm])
            burn_delta_phys = float(burn_arr_phys.mean())
            burn_delta_full = float(burn_arr_full.mean())
            burn_share_pct = 100.0 * burn_delta_phys / max(float(y_phys_full[sm].mean()), 1e-6)

            cl_entry["seasons"][season] = {
                "n_hours": int(sm.sum()),
                "observed_pm25_ugm3": round(obs_mean, 2),
                "weather_effect_ugm3": round(weather_effect, 2),
                "met_normalized_pm25_ugm3": round(met_norm_pm25, 2),
                "upwind_burning_phys_ugm3": round(burn_delta_phys, 2),
                "upwind_burning_phys_ci90": _bootstrap_ci90(burn_arr_phys),
                "upwind_burning_full_ugm3": round(burn_delta_full, 2),
                "upwind_burning_share_pct": round(burn_share_pct, 2),
                "mean_frp_firms": round(float(df_test.loc[sm, "frp_firms"].mean()), 2),
                "mean_fire_count_7d": round(float(df_test.loc[sm, "fire_count_7d"].mean()), 2),
                "mean_pblh_m": round(float(df_test.loc[sm, "pblh"].mean()), 1),
            }
        results_by_cluster[str(cl)] = cl_entry

    summary = {
        "project": cfg["project"]["name"],
        "test_year": int(cfg["splits"]["temporal_test_year"]),
        "conformal_target_coverage_pct": round(100.0 * (1.0 - alpha), 1),
        "satellite_feature_provenance": sat_meta,
        "physical_params": model.backbone.physical_params_dict(),
        "source_receptor_lag_validation": _compute_source_receptor_lags(panel),
        "clusters": results_by_cluster,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    out_path = reports_dir / "attribution_summary.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary
