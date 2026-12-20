"""Multi-seed Temporal OOD & Spatial Held-Out Station Benchmark for TRINETRA."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.eval.metrics import (
    compute_monotonicity_violation_rate,
    evaluate_by_cluster,
    evaluate_predictions,
)
from src.fusion.baselines import UnconstrainedMLP, fit_hist_gbr
from src.fusion.pinn import (
    SpaceGroundBoxModel,
    TrinetraPravaahPINN,
    predict_torch_batched,
    train_torch_model,
)
from src.ground.features import LeakFreePreprocessor
from src.ground.splits import (
    DataSplit,
    build_spatial_split,
    build_temporal_split,
    load_modeling_panel,
    sample_cluster_balanced_train,
)
from src.trinetra_config import resolve_path


def _aggregate_seed_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ["r2", "mae", "rmse", "grap_iv_f1", "neg_violation_pct", "wind_mono_violation_pct"]
    agg: dict[str, Any] = {"n_seeds": len(runs)}
    for k in keys:
        vals = [float(r[k]) for r in runs if k in r]
        agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        agg[f"{k}_std"] = round(float(np.std(vals)), 4)
    return agg


def _run_split_benchmark(
    split: DataSplit,
    cfg: dict[str, Any],
    seeds: list[int],
    save_best_path: Path | None = None,
) -> dict[str, Any]:
    target_col = cfg["data"]["target_col"]
    grap_iv = float(cfg["physics"]["grap_iv_severe_pm25"])
    mcfg = cfg["model"]
    max_train_rows = int(mcfg.get("max_train_rows", 160_000))
    hidden_dims = list(mcfg["hidden_dims"])
    dropout = float(mcfg["dropout"])
    res_bound = float(mcfg["residual_scale_init"])
    epochs = int(mcfg["epochs"])
    batch_size = int(mcfg["batch_size"])
    lr = float(mcfg["lr"])
    wd = float(mcfg["weight_decay"])
    patience = int(mcfg["patience"])
    default_lam = float(mcfg["default_lam_mono"])
    log_loss_weight = float(mcfg.get("log_loss_weight", 0.45))
    sev_alpha = float(mcfg.get("severity_weight_alpha", 1.5))
    sev_thresh = float(mcfg.get("severity_threshold_ugm3", 180.0))
    val_eval_subsample = int(mcfg.get("val_eval_subsample", 50_000))

    prep = LeakFreePreprocessor.fit(split.train)
    x_val = prep.transform_raw(split.val)
    y_val = split.val[target_col].to_numpy(dtype=np.float32)
    x_test = prep.transform_raw(split.test)
    y_test = split.test[target_col].to_numpy(dtype=np.float32)

    feat_mean_t = torch.from_numpy(prep.mean_)
    feat_std_t = torch.from_numpy(prep.std_)

    per_model_runs: dict[str, list[dict[str, Any]]] = {
        "HistGBR": [],
        "UnconstrainedMLP": [],
        "SpaceGroundBox": [],
        "TrinetraPINN_lam0": [],
        f"TrinetraPINN_lam{int(default_lam)}": [],
    }
    best_pinn_r2 = -1e9
    best_pinn_cluster: dict[str, Any] = {}
    best_pinn_params: dict[str, Any] = {}

    for seed in seeds:
        tr_sub = sample_cluster_balanced_train(split.train, max_rows=max_train_rows, seed=seed)
        x_tr = prep.transform_raw(tr_sub)
        y_tr = tr_sub[target_col].to_numpy(dtype=np.float32)

        # 1. HistGBR
        gbr = fit_hist_gbr(x_tr, y_tr, seed=seed)
        yp_gbr = gbr.predict(x_test).astype(np.float32)
        m_gbr = evaluate_predictions(y_test, yp_gbr, grap_iv_threshold=grap_iv)
        m_gbr["wind_mono_violation_pct"] = compute_monotonicity_violation_rate(
            lambda x: gbr.predict(x), x_test, seed=seed
        )
        per_model_runs["HistGBR"].append(m_gbr)

        # 2. UnconstrainedMLP
        mlp = UnconstrainedMLP(feat_mean_t, feat_std_t, hidden_dims=hidden_dims, dropout=dropout)
        train_torch_model(
            mlp, x_tr, y_tr, x_val, y_val,
            epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=wd,
            patience=patience, lam_mono=0.0, log_loss_weight=0.0,
            val_eval_subsample=val_eval_subsample, seed=seed,
        )
        yp_mlp = predict_torch_batched(mlp, x_test)
        m_mlp = evaluate_predictions(y_test, yp_mlp, grap_iv_threshold=grap_iv)
        m_mlp["wind_mono_violation_pct"] = compute_monotonicity_violation_rate(
            lambda x, m=mlp: predict_torch_batched(m, x), x_test, seed=seed
        )
        per_model_runs["UnconstrainedMLP"].append(m_mlp)

        # 3. Pure SpaceGroundBoxModel
        box = SpaceGroundBoxModel(feat_mean_t, feat_std_t)
        train_torch_model(
            box, x_tr, y_tr, x_val, y_val,
            epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=0.0,
            patience=patience, lam_mono=0.0, log_loss_weight=log_loss_weight,
            val_eval_subsample=val_eval_subsample, seed=seed,
        )
        yp_box = predict_torch_batched(box, x_test)
        m_box = evaluate_predictions(y_test, yp_box, grap_iv_threshold=grap_iv)
        m_box["wind_mono_violation_pct"] = compute_monotonicity_violation_rate(
            lambda x, m=box: predict_torch_batched(m, x), x_test, seed=seed
        )
        per_model_runs["SpaceGroundBox"].append(m_box)

        # 4 & 5. TrinetraPravaahPINN (lam=0 ablation vs lam=default_lam)
        for lam in (0.0, default_lam):
            key = "TrinetraPINN_lam0" if lam == 0.0 else f"TrinetraPINN_lam{int(default_lam)}"
            pinn = TrinetraPravaahPINN(
                feat_mean_t, feat_std_t,
                hidden_dims=hidden_dims, dropout=dropout, residual_bound=res_bound,
            )
            train_torch_model(
                pinn, x_tr, y_tr, x_val, y_val,
                epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=wd,
                patience=patience, lam_mono=lam, log_loss_weight=log_loss_weight,
                severity_alpha=sev_alpha if lam > 0 else 0.0,
                severity_threshold=sev_thresh,
                val_eval_subsample=val_eval_subsample, seed=seed,
            )
            yp_pinn = predict_torch_batched(pinn, x_test)
            m_pinn = evaluate_predictions(y_test, yp_pinn, grap_iv_threshold=grap_iv)
            m_pinn["wind_mono_violation_pct"] = compute_monotonicity_violation_rate(
                lambda x, m=pinn: predict_torch_batched(m, x), x_test, seed=seed
            )
            per_model_runs[key].append(m_pinn)

            if lam == default_lam and m_pinn["r2"] > best_pinn_r2:
                best_pinn_r2 = m_pinn["r2"]
                best_pinn_cluster = evaluate_by_cluster(split.test, yp_pinn, target_col=target_col, grap_iv_threshold=grap_iv)
                best_pinn_params = pinn.backbone.physical_params_dict()
                if save_best_path is not None:
                    save_best_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "state_dict": pinn.state_dict(),
                            "feat_mean": prep.mean_,
                            "feat_std": prep.std_,
                            "hidden_dims": hidden_dims,
                            "dropout": dropout,
                            "residual_bound": res_bound,
                            "lam_mono": lam,
                            "seed": seed,
                            "physical_params": best_pinn_params,
                        },
                        save_best_path,
                    )

        print(
            f"[benchmark:{split.name}] seed={seed} | "
            f"HistGBR R2={m_gbr['r2']:.4f} mono={m_gbr['wind_mono_violation_pct']:.2f}% | "
            f"MLP R2={m_mlp['r2']:.4f} mono={m_mlp['wind_mono_violation_pct']:.2f}% | "
            f"TRINETRA-PINN R2={per_model_runs[f'TrinetraPINN_lam{int(default_lam)}'][-1]['r2']:.4f} "
            f"mono={per_model_runs[f'TrinetraPINN_lam{int(default_lam)}'][-1]['wind_mono_violation_pct']:.2f}%"
        )

    return {
        "split_metadata": split.metadata,
        "models": {k: _aggregate_seed_runs(v) for k, v in per_model_runs.items()},
        "best_pinn_by_cluster": best_pinn_cluster,
        "best_pinn_physical_params": best_pinn_params,
    }


def run_benchmark(cfg: dict[str, Any], seeds: list[int] | None = None) -> dict[str, Any]:
    """Run Temporal OOD + Spatial Held-Out Station benchmarks and write JSON summary."""
    t0 = time.perf_counter()
    processed_dir = resolve_path(cfg, cfg["paths"]["cpcb_processed_dir"])
    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = processed_dir / "trinetra_hourly_2019_2025.parquet"
    panel, sat_meta = load_modeling_panel(str(parquet_path), cfg)

    run_seeds = seeds if seeds is not None else [int(s) for s in cfg["project"]["seeds"]]

    temporal_split = build_temporal_split(panel, cfg)
    temporal_res = _run_split_benchmark(
        temporal_split,
        cfg,
        seeds=run_seeds,
        save_best_path=models_dir / "trinetra_pinn_best.pt",
    )

    spatial_split = build_spatial_split(panel, cfg, seed=int(cfg["project"]["seed"]))
    spatial_res = _run_split_benchmark(
        spatial_split,
        cfg,
        seeds=run_seeds,
        save_best_path=None,
    )

    summary = {
        "project": cfg["project"]["name"],
        "satellite_feature_provenance": sat_meta,
        "seeds": run_seeds,
        "temporal_ood": temporal_res,
        "spatial_heldout": spatial_res,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    out_path = reports_dir / "benchmark_summary.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary
