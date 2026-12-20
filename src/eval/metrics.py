"""Evaluation metrics and physical wind-dilution constraint verification for TRINETRA."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, precision_score, r2_score, recall_score

from src.ground.features import WS_IDX


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    grap_iv_threshold: float = 250.0,
) -> dict[str, float]:
    """Compute regression metrics, GRAP-IV severe-episode classification metrics, and non-negativity."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    r2 = float(r2_score(yt, yp))
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))

    true_sev = (yt > grap_iv_threshold).astype(np.int32)
    pred_sev = (yp > grap_iv_threshold).astype(np.int32)
    if true_sev.sum() > 0:
        sev_f1 = float(f1_score(true_sev, pred_sev, zero_division=0))
        sev_rec = float(recall_score(true_sev, pred_sev, zero_division=0))
        sev_prec = float(precision_score(true_sev, pred_sev, zero_division=0))
    else:
        sev_f1 = sev_rec = sev_prec = 0.0

    neg_pct = float(100.0 * np.mean(yp < 0.0))
    return {
        "r2": round(r2, 4),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "grap_iv_f1": round(sev_f1, 4),
        "grap_iv_recall": round(sev_rec, 4),
        "grap_iv_precision": round(sev_prec, 4),
        "neg_violation_pct": round(neg_pct, 4),
    }


def compute_monotonicity_violation_rate(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x_eval: np.ndarray,
    delta_ws: float = 0.5,
    sample_size: int = 25_000,
    seed: int = 42,
    tol: float = 1e-4,
) -> float:
    """Measure % of test points violating d(PM2.5)/d(v_wind) <= 0 under a +delta_ws perturbation."""
    n = len(x_eval)
    if n > sample_size:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=sample_size, replace=False)
        x_base = x_eval[idx].copy()
    else:
        x_base = x_eval.copy()

    x_plus = x_base.copy()
    x_plus[:, WS_IDX] = x_plus[:, WS_IDX] + float(delta_ws)

    y_base = np.asarray(predict_fn(x_base), dtype=np.float64)
    y_plus = np.asarray(predict_fn(x_plus), dtype=np.float64)

    violations = (y_plus - y_base) > tol
    return round(float(100.0 * np.mean(violations)), 4)


def evaluate_by_cluster(
    df_eval: pd.DataFrame,
    y_pred: np.ndarray,
    target_col: str = "pm25",
    grap_iv_threshold: float = 250.0,
) -> dict[str, dict[str, float]]:
    """Compute evaluation metrics separately per urban cluster."""
    out: dict[str, dict[str, float]] = {}
    y_true_all = df_eval[target_col].to_numpy(dtype=np.float64)
    clusters = df_eval["cluster"].astype(str).to_numpy()
    for cl in sorted(np.unique(clusters)):
        mask = clusters == cl
        out[str(cl)] = evaluate_predictions(
            y_true_all[mask], y_pred[mask], grap_iv_threshold=grap_iv_threshold
        )
        out[str(cl)]["n_rows"] = int(mask.sum())
    return out
