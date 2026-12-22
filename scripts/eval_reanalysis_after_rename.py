"""TRINETRA Reanalysis After Fire-Feature Renames.

Computes:
1. Pearson collinearity matrix among the 6 FIRMS-derived fire features
   (using honest names: frp_firms, frp_lag24, frp_lag48, fire_count_7d,
    frp_weighted_3d, fire_count_30d).
2. Temporal OOD (train 2019-2024, test 2025) baseline comparison on real CPCB
   + ERA5 PBLH + FIRMS data (subsampled deterministically for fast CPU run):
   - Cluster-mean baseline
   - Ridge (Linear)
   - HistGradientBoosting (Tree)
   comparing: (a) No fire features, (b) Pruned 3 fire features, (c) All 6 fire features.

Saves: outputs/trinetra/reports/reanalysis_after_rename.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.satellite.burning_features import LEGACY_FEATURE_RENAME, attach_isro_burning_features  # noqa: E402


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "trinetra.yaml").read_text(encoding="utf-8"))
    cfg["_project_root"] = str(ROOT)
    fire_all = ["frp_firms", "frp_lag24", "frp_lag48", "fire_count_7d", "frp_weighted_3d", "fire_count_30d"]
    fire_pruned = ["frp_firms", "frp_lag48", "fire_count_30d"]

    # 1. Collinearity on full FIRMS daily table
    sat = pd.read_parquet(ROOT / "data" / "isro_burning" / "upwind_satellite_features.parquet").rename(
        columns=LEGACY_FEATURE_RENAME
    )
    corr = sat[fire_all].corr().round(3).to_dict()

    # 2. Temporal OOD comparison on real CPCB hourly records (deterministic 200k train / 100k test sample)
    df = pd.read_parquet(ROOT / "data" / "cpcb" / "processed" / "trinetra_hourly_2019_2025.parquet")
    df = df.dropna(subset=["pm25", "at", "rh", "ws"]).copy()
    tr_full = df[df["year"] < 2025]
    te_full = df[df["year"] == 2025]
    tr = tr_full.sample(n=min(200_000, len(tr_full)), random_state=42)
    te = te_full.sample(n=min(100_000, len(te_full)), random_state=42)
    both = pd.concat([tr, te], ignore_index=True)
    both, _ = attach_isro_burning_features(both, cfg)
    tr = both.iloc[: len(tr)].copy()
    te = both.iloc[len(tr) :].copy()

    met_cols = ["at", "rh", "ws", "hour", "dayofyear", "pblh"]
    y_tr = tr["pm25"].to_numpy(dtype=np.float32)
    y_te = te["pm25"].to_numpy(dtype=np.float32)

    # Cluster-mean baseline
    cl_mean = tr.groupby("cluster")["pm25"].mean().to_dict()
    y_cl = te["cluster"].map(cl_mean).fillna(float(y_tr.mean())).to_numpy(dtype=np.float32)
    results = {
        "cluster_mean_baseline": {
            "mae": round(float(mean_absolute_error(y_te, y_cl)), 3),
            "r2": round(float(r2_score(y_te, y_cl)), 4),
        }
    }

    for tag, fcols in [("met_pblh_only", []), ("pruned_3_fire", fire_pruned), ("all_6_fire", fire_all)]:
        cols = met_cols + fcols
        X_tr = tr[cols].fillna(0.0).to_numpy(dtype=np.float32)
        X_te = te[cols].fillna(0.0).to_numpy(dtype=np.float32)

        ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        ridge.fit(X_tr, y_tr)
        p_ridge = ridge.predict(X_te)

        hgb = HistGradientBoostingRegressor(max_iter=200, max_depth=6, random_state=42)
        hgb.fit(X_tr, y_tr)
        p_hgb = hgb.predict(X_te)

        # Compact PyTorch MLP/Residual network on the EXACT same split (200k train / 100k test)
        import torch
        import torch.nn as nn
        torch.manual_seed(42)
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-5)
        Xt = torch.from_numpy((X_tr - mu) / sd)
        yt = torch.from_numpy(y_tr)
        Xv = torch.from_numpy((X_te - mu) / sd)
        net = nn.Sequential(
            nn.Linear(len(cols), 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, 32), nn.SiLU(),
            nn.Linear(32, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        loss_fn = nn.HuberLoss(delta=25.0)
        bs = 2048
        net.train()
        for _ in range(10):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                loss = loss_fn(net(Xt[idx]).squeeze(-1), yt[idx])
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            p_nn = net(Xv).squeeze(-1).numpy()

        results[tag] = {
            "n_features": len(cols),
            "ridge_mae": round(float(mean_absolute_error(y_te, p_ridge)), 3),
            "ridge_r2": round(float(r2_score(y_te, p_ridge)), 4),
            "hgb_mae": round(float(mean_absolute_error(y_te, p_hgb)), 3),
            "hgb_r2": round(float(r2_score(y_te, p_hgb)), 4),
            "mlp_huber_mae": round(float(mean_absolute_error(y_te, p_nn)), 3),
            "mlp_huber_r2": round(float(r2_score(y_te, p_nn)), 4),
        }

    payload = {
        "fire_feature_cols_all": fire_all,
        "fire_feature_cols_pruned": fire_pruned,
        "collinearity_pearson": corr,
        "temporal_ood_2025_sample": {
            "n_train": len(tr),
            "n_test": len(te),
            "metrics": results,
        },
    }
    out_path = ROOT / "outputs" / "trinetra" / "reports" / "reanalysis_after_rename.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== TEMPORAL OOD 2025 (n_train=200k, n_test=100k) ===")
    print(f"  cluster_mean   | MAE={results['cluster_mean_baseline']['mae']:.2f}  R2={results['cluster_mean_baseline']['r2']:.4f}")
    for tag in ("met_pblh_only", "pruned_3_fire", "all_6_fire"):
        r = results[tag]
        print(
            f"  {tag:14s} | Ridge {r['ridge_mae']:.2f}/{r['ridge_r2']:.4f}"
            f" | HGB {r['hgb_mae']:.2f}/{r['hgb_r2']:.4f}"
            f" | MLP(Huber) {r['mlp_huber_mae']:.2f}/{r['mlp_huber_r2']:.4f}"
        )


if __name__ == "__main__":
    main()
