#!/usr/bin/env python3
"""TRINETRA +48h Classifier Attribution Ablation & Probability Calibration.

Compares on identical Temporal OOD 2025 splits (val 2024 threshold tuning):
  1. AR-only (pm25_lag0, lag6, lag24, roll24)
  2. Met + Fire only (25 base features, zero AR lags)
  3. Full (Met + Fire + AR) + Platt (sigmoid) probability calibration (Brier score + F1)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ground.features import LeakFreePreprocessor
from src.ground.splits import load_modeling_panel
from src.trinetra_config import load_config

OUT_JSON = ROOT / "outputs" / "trinetra" / "reports" / "h48_ablation_and_cal.json"


def tune_thr(y_val, p_val):
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.08, 0.70, 32):
        yp = p_val >= t
        yt = y_val == 1
        tp = int(np.sum(yt & yp))
        fp = int(np.sum(~yt & yp))
        fn = int(np.sum(yt & ~yp))
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f:
            best_f, best_t = f1, float(t)
    return best_t


def score_set(y, p, thr):
    yp = p >= thr
    yt = y == 1
    tp = int(np.sum(yt & yp))
    fp = int(np.sum(~yt & yp))
    fn = int(np.sum(yt & ~yp))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "threshold": round(thr, 3),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
    }


def main() -> None:
    cfg = load_config()
    grap_iv = float(cfg["physics"]["grap_iv_severe_pm25"])
    target_col = cfg["data"]["target_col"]
    parquet_path = ROOT / "data" / "cpcb" / "processed" / "trinetra_hourly_2019_2025.parquet"
    panel, _ = load_modeling_panel(str(parquet_path), cfg)
    df = panel.sort_values(["station_id", "timestamp_ist"]).copy()

    g = df.groupby("station_id")[target_col]
    df["pm25_lag0"] = df[target_col].astype(np.float32)
    df["pm25_lag6"] = g.shift(6).astype(np.float32)
    df["pm25_lag24"] = g.shift(24).astype(np.float32)
    df["pm25_roll24"] = g.transform(lambda s: s.rolling(24, min_periods=1).mean()).astype(np.float32)
    ar_cols = ["pm25_lag0", "pm25_lag6", "pm25_lag24", "pm25_roll24"]

    df["y_future"] = df.groupby("station_id")[target_col].shift(-48)
    df = df.dropna(subset=["y_future"] + ar_cols)
    df["y_bin"] = (df["y_future"] >= grap_iv).astype(np.int8)

    tr = df[df["timestamp_ist"] < "2024-01-01"]
    va = df[(df["timestamp_ist"] >= "2024-01-01") & (df["timestamp_ist"] < "2025-01-01")]
    te = df[df["timestamp_ist"] >= "2025-01-01"]

    rng = np.random.default_rng(42)
    tr_sub = tr.iloc[rng.choice(len(tr), size=min(250_000, len(tr)), replace=False)]

    prep = LeakFreePreprocessor.fit(tr)
    xb_tr, xb_va, xb_te = prep.transform_raw(tr_sub), prep.transform_raw(va), prep.transform_raw(te)
    xa_tr = tr_sub[ar_cols].to_numpy(dtype=np.float32)
    xa_va = va[ar_cols].to_numpy(dtype=np.float32)
    xa_te = te[ar_cols].to_numpy(dtype=np.float32)
    y_tr = tr_sub["y_bin"].to_numpy(dtype=np.int8)
    y_va = va["y_bin"].to_numpy(dtype=np.int8)
    y_te = te["y_bin"].to_numpy(dtype=np.int8)

    modes = [
        ("ar_only", xa_tr, xa_va, xa_te),
        ("met_fire_only", xb_tr, xb_va, xb_te),
        ("full_met_fire_plus_ar", np.hstack([xb_tr, xa_tr]), np.hstack([xb_va, xa_va]), np.hstack([xb_te, xa_te])),
    ]

    out = {"schema_version": "1.0", "data_mode": "REAL_CPCB_TEMPORAL_OOD_2025", "horizon_h": 48, "ablation": {}}
    for name, xtr, xva, xte in modes:
        clf = HistGradientBoostingClassifier(max_iter=150, max_depth=6, learning_rate=0.06, random_state=42)
        clf.fit(xtr, y_tr)
        pva = clf.predict_proba(xva)[:, 1]
        pte = clf.predict_proba(xte)[:, 1]
        thr = tune_thr(y_va, pva)
        entry = {"uncalibrated": score_set(y_te, pte, thr)}

        if name == "full_met_fire_plus_ar":
            # Platt (sigmoid) calibration fit strictly on val 2024 logits
            eps = 1e-6
            zva = np.log(np.clip(pva, eps, 1 - eps) / np.clip(1 - pva, eps, 1 - eps)).reshape(-1, 1)
            zte = np.log(np.clip(pte, eps, 1 - eps) / np.clip(1 - pte, eps, 1 - eps)).reshape(-1, 1)
            platt = LogisticRegression(C=1.0)
            platt.fit(zva, y_va)
            pva_c = platt.predict_proba(zva)[:, 1]
            pte_c = platt.predict_proba(zte)[:, 1]
            thr_c = tune_thr(y_va, pva_c)
            entry["platt_calibrated"] = score_set(y_te, pte_c, thr_c)

        out["ablation"][name] = entry

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
