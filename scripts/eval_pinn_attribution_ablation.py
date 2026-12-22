"""TRINETRA 2x2 Attribution Ablation (Architecture x Fire Features).

Answers the exact attribution question on the identical 2025 temporal OOD split
(200k train / 100k test, exact same 25 FEATURE_NAMES):
  1. Does TrinetraPravaahPINN beat HGB and MLP with the SAME 25 inputs & width?
  2. How much skill comes from the 6 fire-derived features vs met/gas/calendar/cluster?

Fire columns zeroed in `no_fire`:
  frp_firms, frp_lag24, frp_lag48, fire_count_7d, frp_weighted_3d, fire_count_30d

Saves:
  - outputs/trinetra/reports/pinn_attribution_ablation.json
  - docs/reports/pinn_attribution_ablation.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.fusion.pinn import TrinetraPravaahPINN, hybrid_pm25_loss  # noqa: E402
from src.ground.features import FEATURE_NAMES, add_engineered_features  # noqa: E402
from src.satellite.burning_features import attach_isro_burning_features  # noqa: E402

FIRE_COLS = [
    "frp_firms",
    "frp_lag24",
    "frp_lag48",
    "fire_count_7d",
    "frp_weighted_3d",
    "fire_count_30d",
]


def _metrics(y: np.ndarray, p: np.ndarray, smoke_m: np.ndarray, monsoon_m: np.ndarray) -> dict:
    return {
        "mae": round(float(mean_absolute_error(y, p)), 2),
        "r2": round(float(r2_score(y, p)), 4),
        "smoke_mae": round(float(mean_absolute_error(y[smoke_m], p[smoke_m])), 2),
        "nonsmoke_mae": round(float(mean_absolute_error(y[~smoke_m], p[~smoke_m])), 2),
        "monsoon_r2": round(float(r2_score(y[monsoon_m], p[monsoon_m])), 4),
    }


def _train_pinn(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, epochs: int = 10) -> np.ndarray:
    torch.manual_seed(42)
    mu = torch.from_numpy(X_tr.mean(axis=0))
    sd = torch.from_numpy(np.maximum(X_tr.std(axis=0), 1e-5))
    model = TrinetraPravaahPINN(feat_mean=mu, feat_std=sd, hidden_dims=[64, 64, 32], dropout=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    Xt = torch.from_numpy(X_tr)
    yt = torch.from_numpy(y_tr)
    model.train()
    for _ in range(epochs):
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
        return model(torch.from_numpy(X_te)).numpy()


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

    # Use exact same 85/15 train split as eval_pinn_seasonal_conformal.py (170k train)
    n_cal = int(0.15 * len(tr_all))
    tr_sub = tr_all.iloc[:-n_cal]

    X_tr_full = tr_sub[FEATURE_NAMES].fillna(0.0).to_numpy(dtype=np.float32)
    y_tr = tr_sub["pm25"].to_numpy(dtype=np.float32)
    X_te_full = te[FEATURE_NAMES].fillna(0.0).to_numpy(dtype=np.float32)
    y_te = te["pm25"].to_numpy(dtype=np.float32)

    fire_idx = [FEATURE_NAMES.index(c) for c in FIRE_COLS]
    nonfire_idx = [i for i in range(len(FEATURE_NAMES)) if i not in fire_idx]

    frp_te = te["frp_firms"].to_numpy(dtype=np.float32)
    nz = frp_te[frp_te > 0]
    smoke_thr = float(np.percentile(nz, 75)) if nz.size else 1.0
    smoke_m = frp_te >= smoke_thr
    monsoon_m = te["month"].astype(int).isin([6, 7, 8, 9]).to_numpy()

    results = {}
    for cond in ("with_fire", "no_fire"):
        X_tr_p = X_tr_full.copy()
        X_te_p = X_te_full.copy()
        if cond == "no_fire":
            X_tr_p[:, fire_idx] = 0.0
            X_te_p[:, fire_idx] = 0.0
            X_tr_b = X_tr_full[:, nonfire_idx]
            X_te_b = X_te_full[:, nonfire_idx]
        else:
            X_tr_b = X_tr_full
            X_te_b = X_te_full

        # 1. HGB (matched inputs, L1 loss to optimize MAE directly)
        hgb = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_depth=8,
            max_iter=300,
            learning_rate=0.05,
            random_state=42,
        )
        hgb.fit(X_tr_b, y_tr)
        p_hgb = hgb.predict(X_te_b)

        # 2. Plain MLP (matched inputs & exact same [64, 64, 32] hidden dims as PINN)
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr_b)
        X_te_s = sc.transform(X_te_b)
        mlp = MLPRegressor(
            hidden_layer_sizes=(64, 64, 32),
            batch_size=2048,
            learning_rate_init=3e-3,
            alpha=1e-4,
            max_iter=15,
            random_state=42,
        )
        mlp.fit(X_tr_s, y_tr)
        p_mlp = mlp.predict(X_te_s)

        # 3. Real TrinetraPravaahPINN (exact same 25-col layout; fire zeroed for no_fire)
        p_pinn = _train_pinn(X_tr_p, y_tr, X_te_p, epochs=10)

        results[cond] = {
            "hgb_matched": _metrics(y_te, p_hgb, smoke_m, monsoon_m),
            "mlp_matched": _metrics(y_te, p_mlp, smoke_m, monsoon_m),
            "pinn": _metrics(y_te, p_pinn, smoke_m, monsoon_m),
        }
        print(f"=== {cond} (n_feat={X_tr_b.shape[1]}) ===")
        for name, m in results[cond].items():
            print(
                f"  {name:12s}: MAE={m['mae']:.2f} R2={m['r2']:.4f} | "
                f"smoke={m['smoke_mae']:.2f} nonsmoke={m['nonsmoke_mae']:.2f} monsoon_R2={m['monsoon_r2']:.4f}"
            )

    payload = {
        "split": "OOD 2025 (170k train / 100k test, seed=42), matched 25 FEATURE_NAMES",
        "fire_cols_zeroed": FIRE_COLS,
        "results": results,
    }
    for rel in ("outputs/trinetra/reports/pinn_attribution_ablation.json", "docs/reports/pinn_attribution_ablation.json"):
        p = ROOT / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Saved attribution ablation JSON.")


if __name__ == "__main__":
    main()
