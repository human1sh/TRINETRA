#!/usr/bin/env python3
"""Diagnostic ablation for TRINETRA +0h / +24h / +48h lead-time GRAP-IV collapse.

Compares on identical Temporal OOD 2025 splits:
  1. Persistence baseline: y_hat(t+h) = y(t)
  2. HistGradientBoostingRegressor (no tuning, same config as eval_v3_upgrades.py)
  3. Quantifies GRAP-IV precision, recall, F1, true vs. predicted exceedance rate,
     and conditional bias on true severe episodes (PM2.5 >= 450 ug/m^3).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.trinetra_config import load_config
from src.ground.features import LeakFreePreprocessor
from src.ground.splits import load_modeling_panel, sample_cluster_balanced_train

OUT_JSON = ROOT / "outputs" / "trinetra" / "reports" / "h48_diagnostic.json"


def grap_metrics(y_true: np.ndarray, y_pred: np.ndarray, thr: float) -> dict:
    yt = y_true >= thr
    yp = y_pred >= thr
    tp = int(np.sum(yt & yp))
    fp = int(np.sum(~yt & yp))
    fn = int(np.sum(yt & ~yp))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    sev_bias = float(np.mean(y_pred[yt] - y_true[yt])) if yt.any() else None
    sev_pred_p90 = float(np.percentile(y_pred[yt], 90)) if yt.any() else None
    return {
        "n_test": int(len(y_true)),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "true_grap_count": int(yt.sum()),
        "pred_grap_count": int(yp.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "grap_precision": round(prec, 4),
        "grap_recall": round(rec, 4),
        "grap_f1": round(f1, 4),
        "pred_max": round(float(np.max(y_pred)), 1),
        "severe_episode_bias_ugm3": round(sev_bias, 2) if sev_bias is not None else None,
        "severe_episode_pred_p90_ugm3": round(sev_pred_p90, 2) if sev_pred_p90 is not None else None,
    }


def main() -> None:
    cfg = load_config()
    grap_iv = float(cfg["physics"]["grap_iv_severe_pm25"])
    target_col = cfg["data"]["target_col"]
    parquet_path = ROOT / "data" / "cpcb" / "processed" / "trinetra_hourly_2019_2025.parquet"
    panel, _ = load_modeling_panel(str(parquet_path), cfg)
    df = panel.sort_values(["station_id", "timestamp_ist"]).copy()

    results = []
    for h in [0, 24, 48]:
        tmp = df.copy()
        if h > 0:
            tmp["y_future"] = tmp.groupby("station_id")[target_col].shift(-h)
            tmp = tmp.dropna(subset=["y_future"])
            y_col = "y_future"
        else:
            y_col = target_col

        tr = tmp[tmp["timestamp_ist"] < "2024-01-01"]
        te = tmp[tmp["timestamp_ist"] >= "2025-01-01"]
        y_te = te[y_col].to_numpy(dtype=np.float32)

        # 1. Persistence baseline: y_hat(t+h) = y(t)
        y_pers = te[target_col].to_numpy(dtype=np.float32)
        pers_ev = grap_metrics(y_te, y_pers, grap_iv)

        # 2. HistGBR (same protocol as eval_v3_upgrades.py)
        prep = LeakFreePreprocessor.fit(tr)
        tr_sub = sample_cluster_balanced_train(tr, 100_000, seed=42)
        x_tr = prep.transform_raw(tr_sub)
        y_tr = tr_sub[y_col].to_numpy(dtype=np.float32)
        x_te = prep.transform_raw(te)

        m = HistGradientBoostingRegressor(max_iter=100, max_depth=7, learning_rate=0.07, random_state=42)
        m.fit(x_tr, y_tr)
        preds = np.clip(m.predict(x_te), 0.0, None)
        gbr_ev = grap_metrics(y_te, preds, grap_iv)

        results.append(
            {
                "horizon_h": h,
                "persistence_baseline": pers_ev,
                "hist_gbr": gbr_ev,
            }
        )

    payload = {
        "schema_version": "1.0",
        "data_mode": "REAL_CPCB_TEMPORAL_OOD_2025",
        "grap_iv_threshold_ugm3": grap_iv,
        "diagnosis": (
            "Measures whether +48h GRAP-IV F1 collapse is driven by regression-to-the-mean "
            "under MSE loss (severe-episode under-prediction -> low recall & pred_grap_count) "
            "versus true meteorological decorrelation relative to naive persistence."
        ),
        "horizons": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
