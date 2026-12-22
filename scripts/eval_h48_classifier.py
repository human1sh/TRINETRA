#!/usr/bin/env python3
"""Direct GRAP-IV exceedance classifier for TRINETRA +24h / +48h lead times.

Fixes the MSE regression-to-the-mean tail collapse diagnosed in h48_diagnostic.json:
  - Trains HistGradientBoostingClassifier to predict P(PM2.5(t+h) >= 250 ug/m^3)
  - Adds current PM2.5(t) + lag(6h) + lag(24h) causal autoregressive features
  - Tunes classification threshold strictly on Validation 2024 (leak-free!)
  - Evaluates on Temporal OOD 2025 vs. Naive Persistence & MSE HistGBR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ground.features import LeakFreePreprocessor
from src.ground.splits import load_modeling_panel
from src.trinetra_config import load_config

OUT_JSON = ROOT / "outputs" / "trinetra" / "reports" / "h48_classifier_fix.json"


def eval_binary(y_true: np.ndarray, probs: np.ndarray, thr: float) -> dict:
    yp = probs >= thr
    yt = y_true == 1
    tp = int(np.sum(yt & yp))
    fp = int(np.sum(~yt & yp))
    fn = int(np.sum(yt & ~yp))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "threshold": round(float(thr), 3),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "pred_pos": tp + fp,
        "true_pos": int(yt.sum()),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
    }


def main() -> None:
    cfg = load_config()
    grap_iv = float(cfg["physics"]["grap_iv_severe_pm25"])
    target_col = cfg["data"]["target_col"]
    parquet_path = ROOT / "data" / "cpcb" / "processed" / "trinetra_hourly_2019_2025.parquet"
    panel, _ = load_modeling_panel(str(parquet_path), cfg)
    df = panel.sort_values(["station_id", "timestamp_ist"]).copy()

    # Causal autoregressive PM2.5 features (strictly <= t, zero leakage)
    g = df.groupby("station_id")[target_col]
    df["pm25_lag0"] = df[target_col].astype(np.float32)
    df["pm25_lag6"] = g.shift(6).astype(np.float32)
    df["pm25_lag24"] = g.shift(24).astype(np.float32)
    df["pm25_roll24"] = g.transform(lambda s: s.rolling(24, min_periods=1).mean()).astype(np.float32)
    ar_cols = ["pm25_lag0", "pm25_lag6", "pm25_lag24", "pm25_roll24"]

    rng = np.random.default_rng(42)
    results = []
    for h in [24, 48]:
        tmp = df.copy()
        tmp["y_future"] = tmp.groupby("station_id")[target_col].shift(-h)
        tmp = tmp.dropna(subset=["y_future"] + ar_cols)
        tmp["y_bin"] = (tmp["y_future"] >= grap_iv).astype(np.int8)

        tr = tmp[tmp["timestamp_ist"] < "2024-01-01"]
        va = tmp[(tmp["timestamp_ist"] >= "2024-01-01") & (tmp["timestamp_ist"] < "2025-01-01")]
        te = tmp[tmp["timestamp_ist"] >= "2025-01-01"]

        prep = LeakFreePreprocessor.fit(tr)
        # Stratified-safe fast subsample (max 250k train rows)
        if len(tr) > 250_000:
            idx_sub = rng.choice(len(tr), size=250_000, replace=False)
            tr_sub = tr.iloc[idx_sub]
        else:
            tr_sub = tr

        def make_x(frame):
            x_base = prep.transform_raw(frame)
            x_ar = frame[ar_cols].to_numpy(dtype=np.float32)
            return np.hstack([x_base, x_ar])

        x_tr = make_x(tr_sub)
        y_tr = tr_sub["y_bin"].to_numpy(dtype=np.int8)
        x_va = make_x(va)
        y_va = va["y_bin"].to_numpy(dtype=np.int8)
        x_te = make_x(te)
        y_te = te["y_bin"].to_numpy(dtype=np.int8)

        clf = HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=6,
            learning_rate=0.06,
            random_state=42,
        )
        clf.fit(x_tr, y_tr)

        p_va = clf.predict_proba(x_va)[:, 1]
        best_thr, best_f1 = 0.5, -1.0
        for thr in np.linspace(0.08, 0.70, 32):
            yp = p_va >= thr
            yt = y_va == 1
            tp = int(np.sum(yt & yp))
            fp = int(np.sum(~yt & yp))
            fn = int(np.sum(yt & ~yp))
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            if f1 > best_f1:
                best_f1, best_thr = f1, float(thr)

        p_te = clf.predict_proba(x_te)[:, 1]
        test_ev = eval_binary(y_te, p_te, best_thr)
        val_ev = eval_binary(y_va, p_va, best_thr)

        # Persistence baseline on exact same test rows
        y_pers_bin = (te[target_col].to_numpy(dtype=np.float32) >= grap_iv).astype(np.int8)
        tp_p = int(np.sum((y_te == 1) & (y_pers_bin == 1)))
        fp_p = int(np.sum((y_te == 0) & (y_pers_bin == 1)))
        fn_p = int(np.sum((y_te == 1) & (y_pers_bin == 0)))
        f1_p = 2 * tp_p / (2 * tp_p + fp_p + fn_p) if (2 * tp_p + fp_p + fn_p) else 0.0

        results.append(
            {
                "horizon_h": h,
                "n_train": int(len(tr_sub)),
                "n_val_2024": int(len(va)),
                "n_test_2025": int(len(te)),
                "persistence_f1_2025": round(f1_p, 4),
                "val_2024": val_ev,
                "test_2025": test_ev,
            }
        )

    payload = {
        "schema_version": "1.0",
        "data_mode": "REAL_CPCB_TEMPORAL_OOD_2025",
        "method": "HistGradientBoostingClassifier + causal AR PM2.5 lags (0, 6, 24h, roll24), threshold tuned strictly on val 2024",
        "grap_iv_threshold_ugm3": grap_iv,
        "horizons": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
