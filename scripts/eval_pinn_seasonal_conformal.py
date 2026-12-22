"""TRINETRA Real TrinetraPravaahPINN Season × Smoke-Day + Seasonal Conformal Eval.

Runs the ACTUAL TrinetraPravaahPINN (box-model backbone + residual MLP) on the
exact same Temporal OOD 2025 split (200k train / 100k test) as Ridge/HGB/MLP,
and computes split-conformal 90% prediction interval coverage & width BY SEASON.

Saves: outputs/trinetra/reports/pinn_seasonal_conformal.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.fusion.pinn import TrinetraPravaahPINN, hybrid_pm25_loss  # noqa: E402
from src.ground.features import FEATURE_NAMES, add_engineered_features  # noqa: E402
from src.satellite.burning_features import attach_isro_burning_features  # noqa: E402


def _season(m: int) -> str:
    if m in (12, 1, 2):
        return "winter"
    if m in (3, 4, 5):
        return "pre_monsoon"
    if m in (6, 7, 8, 9):
        return "monsoon"
    return "post_monsoon"


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    cfg = yaml.safe_load((ROOT / "configs" / "trinetra.yaml").read_text(encoding="utf-8"))
    cfg["_project_root"] = str(ROOT)

    df = pd.read_parquet(ROOT / "data" / "cpcb" / "processed" / "trinetra_hourly_2019_2025.parquet")
    df = df.dropna(subset=["pm25", "at", "rh", "ws"]).copy()
    tr_all = df[df["year"] < 2025].sample(n=min(200_000, int((df["year"] < 2025).sum())), random_state=42)
    te = df[df["year"] == 2025].sample(n=min(100_000, int((df["year"] == 2025).sum())), random_state=42)
    both, _ = attach_isro_burning_features(pd.concat([tr_all, te], ignore_index=True), cfg)
    both = add_engineered_features(both)
    tr_all = both.iloc[: len(tr_all)].copy()
    te = both.iloc[len(tr_all) :].copy()

    use_cols = FEATURE_NAMES
    X_all = tr_all[use_cols].fillna(0.0).to_numpy(dtype=np.float32)
    y_all = tr_all["pm25"].to_numpy(dtype=np.float32)
    X_te = te[use_cols].fillna(0.0).to_numpy(dtype=np.float32)
    y_te = te["pm25"].to_numpy(dtype=np.float32)

    # 85/15 split inside train for split-conformal calibration
    n_cal = int(0.15 * len(X_all))
    X_tr, y_tr = X_all[:-n_cal], y_all[:-n_cal]
    X_cal, y_cal = X_all[-n_cal:], y_all[-n_cal:]
    cal_seasons = tr_all["month"].iloc[-n_cal:].astype(int).map(_season).to_numpy()
    te_seasons = te["month"].astype(int).map(_season).to_numpy()

    mu = torch.from_numpy(X_tr.mean(axis=0))
    sd = torch.from_numpy(np.maximum(X_tr.std(axis=0), 1e-5))
    model = TrinetraPravaahPINN(feat_mean=mu, feat_std=sd, hidden_dims=[64, 64, 32], dropout=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    Xt = torch.from_numpy(X_tr)
    yt = torch.from_numpy(y_tr)
    model.train()
    for _ in range(10):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 2048):
            idx = perm[i : i + 2048]
            opt.zero_grad()
            pred = model(Xt[idx])
            loss = hybrid_pm25_loss(pred, yt[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        p_cal = model(torch.from_numpy(X_cal)).numpy()
        p_te = model(torch.from_numpy(X_te)).numpy()

    # Global & seasonal split-conformal 90% half-widths
    abs_cal = np.abs(y_cal - p_cal)
    q90_global = float(np.quantile(abs_cal, 0.90))
    pooled = {
        "mae": round(float(mean_absolute_error(y_te, p_te)), 2),
        "r2": round(float(r2_score(y_te, p_te)), 4),
        "conformal_90_global_q": round(q90_global, 1),
        "conformal_90_global_coverage_pct": round(100.0 * float(np.mean(np.abs(y_te - p_te) <= q90_global)), 1),
    }

    frp_te = te["frp_firms"].to_numpy(dtype=np.float32)
    nz = frp_te[frp_te > 0]
    smoke_thr = float(np.percentile(nz, 75)) if nz.size else 1.0
    smoke_m = frp_te >= smoke_thr

    by_season = {}
    for s in ("winter", "pre_monsoon", "monsoon", "post_monsoon"):
        ms_c = cal_seasons == s
        ms_t = te_seasons == s
        if not np.any(ms_t):
            continue
        qs = float(np.quantile(abs_cal[ms_c], 0.90)) if np.any(ms_c) else q90_global
        cov = 100.0 * float(np.mean(np.abs(y_te[ms_t] - p_te[ms_t]) <= qs))
        by_season[s] = {
            "n": int(ms_t.sum()),
            "mae": round(float(mean_absolute_error(y_te[ms_t], p_te[ms_t])), 2),
            "r2": round(float(r2_score(y_te[ms_t], p_te[ms_t])), 4),
            "seasonal_q90_ugm3": round(qs, 1),
            "seasonal_coverage_pct": round(cov, 1),
        }

    smoke_split = {}
    for tag, m in (("smoke_days", smoke_m), ("non_smoke_days", ~smoke_m)):
        smoke_split[tag] = {
            "n": int(m.sum()),
            "mae": round(float(mean_absolute_error(y_te[m], p_te[m])), 2),
            "r2": round(float(r2_score(y_te[m], p_te[m])), 4),
        }

    report = {"pooled": pooled, "smoke_vs_nonsmoke": smoke_split, "by_season_conformal": by_season}
    out_path = ROOT / "outputs" / "trinetra" / "reports" / "pinn_seasonal_conformal.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== REAL TrinetraPravaahPINN (OOD 2025, 200k/100k) ===")
    print(f"  POOLED: MAE={pooled['mae']:.2f} R2={pooled['r2']:.4f} | q90=±{pooled['conformal_90_global_q']:.1f} cov={pooled['conformal_90_global_coverage_pct']:.1f}%")
    for tag, b in smoke_split.items():
        print(f"  {tag:14s}: n={b['n']:6d} MAE={b['mae']:.2f} R2={b['r2']:.4f}")
    for s, b in by_season.items():
        print(f"  {s:13s}: n={b['n']:6d} MAE={b['mae']:.2f} R2={b['r2']:.4f} | q90=±{b['seasonal_q90_ugm3']:.1f} cov={b['seasonal_coverage_pct']:.1f}%")


if __name__ == "__main__":
    main()
