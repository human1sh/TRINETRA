"""TRINETRA Seasonal & Smoke-vs-Non-Smoke Error Breakdown (Temporal OOD 2025).

Directly tests whether FIRMS fire features improve PM2.5 prediction on
high-fire smoke days (where fire signal actually matters) versus non-smoke days,
and breaks down MAE / R^2 by season (Winter, Pre-Monsoon, Monsoon, Post-Monsoon).

Saves: outputs/trinetra/reports/seasonal_smoke_breakdown.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.satellite.burning_features import attach_isro_burning_features  # noqa: E402


def _season(month: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "pre_monsoon"
    if month in (6, 7, 8, 9):
        return "monsoon"
    return "post_monsoon"


def _fit_mlp(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    torch.manual_seed(42)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-5)
    Xt = torch.from_numpy((X_tr - mu) / sd)
    yt = torch.from_numpy(y_tr)
    Xv = torch.from_numpy((X_te - mu) / sd)
    net = nn.Sequential(
        nn.Linear(X_tr.shape[1], 64), nn.SiLU(),
        nn.Linear(64, 64), nn.SiLU(),
        nn.Linear(64, 32), nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.HuberLoss(delta=25.0)
    net.train()
    for _ in range(10):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 2048):
            idx = perm[i : i + 2048]
            opt.zero_grad()
            loss = loss_fn(net(Xt[idx]).squeeze(-1), yt[idx])
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return net(Xv).squeeze(-1).numpy()


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "trinetra.yaml").read_text(encoding="utf-8"))
    cfg["_project_root"] = str(ROOT)

    df = pd.read_parquet(ROOT / "data" / "cpcb" / "processed" / "trinetra_hourly_2019_2025.parquet")
    df = df.dropna(subset=["pm25", "at", "rh", "ws"]).copy()
    tr = df[df["year"] < 2025].sample(n=min(200_000, int((df["year"] < 2025).sum())), random_state=42)
    te = df[df["year"] == 2025].sample(n=min(100_000, int((df["year"] == 2025).sum())), random_state=42)
    both, _ = attach_isro_burning_features(pd.concat([tr, te], ignore_index=True), cfg)
    tr = both.iloc[: len(tr)].copy()
    te = both.iloc[len(tr) :].copy()

    met_cols = ["at", "rh", "ws", "hour", "dayofyear", "pblh"]
    fire_pruned = ["frp_firms", "frp_lag48", "fire_count_30d"]
    y_tr = tr["pm25"].to_numpy(dtype=np.float32)
    y_te = te["pm25"].to_numpy(dtype=np.float32)

    preds = {}
    for tag, cols in [("met_pblh_only", met_cols), ("met_pblh_plus_3fire", met_cols + fire_pruned)]:
        X_tr = tr[cols].fillna(0.0).to_numpy(dtype=np.float32)
        X_te = te[cols].fillna(0.0).to_numpy(dtype=np.float32)
        hgb = HistGradientBoostingRegressor(max_iter=200, max_depth=6, random_state=42).fit(X_tr, y_tr)
        preds[f"hgb_{tag}"] = hgb.predict(X_te)
        preds[f"mlp_{tag}"] = _fit_mlp(X_tr, y_tr, X_te)

    # Define smoke days: top quartile of frp_firms (> 0 and >= p75 of nonzero)
    frp_te = te["frp_firms"].to_numpy(dtype=np.float32)
    nz = frp_te[frp_te > 0]
    smoke_thr = float(np.percentile(nz, 75)) if nz.size else 1.0
    smoke_mask = frp_te >= smoke_thr
    seasons = te["month"].astype(int).map(_season).to_numpy()

    def _slice_metrics(mask: np.ndarray) -> dict[str, dict[str, float]]:
        out = {}
        yt = y_te[mask]
        for k, p in preds.items():
            yp = p[mask]
            out[k] = {
                "mae": round(float(mean_absolute_error(yt, yp)), 2),
                "r2": round(float(r2_score(yt, yp)), 4),
            }
        return out

    report = {
        "smoke_threshold_frp_firms_p75_nonzero": round(smoke_thr, 3),
        "smoke_vs_nonsmoke": {
            "smoke_days": {"n": int(smoke_mask.sum()), "metrics": _slice_metrics(smoke_mask)},
            "non_smoke_days": {"n": int((~smoke_mask).sum()), "metrics": _slice_metrics(~smoke_mask)},
        },
        "by_season": {
            s: {"n": int((seasons == s).sum()), "metrics": _slice_metrics(seasons == s)}
            for s in ("winter", "pre_monsoon", "monsoon", "post_monsoon")
            if int((seasons == s).sum()) > 0
        },
    }
    out_path = ROOT / "outputs" / "trinetra" / "reports" / "seasonal_smoke_breakdown.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== SMOKE vs NON-SMOKE (Temporal OOD 2025) ===")
    for k, blk in report["smoke_vs_nonsmoke"].items():
        m = blk["metrics"]
        print(f"  {k:15s} (n={blk['n']:6d}) | HGB met={m['hgb_met_pblh_only']['mae']:.2f} vs +3f={m['hgb_met_pblh_plus_3fire']['mae']:.2f} | MLP met={m['mlp_met_pblh_only']['mae']:.2f} vs +3f={m['mlp_met_pblh_plus_3fire']['mae']:.2f}")
    print("=== BY SEASON (Temporal OOD 2025) ===")
    for s, blk in report["by_season"].items():
        m = blk["metrics"]
        print(f"  {s:13s} (n={blk['n']:6d}) | HGB met={m['hgb_met_pblh_only']['mae']:.2f} vs +3f={m['hgb_met_pblh_plus_3fire']['mae']:.2f} | MLP met={m['mlp_met_pblh_only']['mae']:.2f} vs +3f={m['mlp_met_pblh_plus_3fire']['mae']:.2f}")


if __name__ == "__main__":
    main()
