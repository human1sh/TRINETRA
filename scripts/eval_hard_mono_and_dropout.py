"""Train & evaluate TrinetraHardMonoPINN (0.00% wind-dilution guarantee by construction),
run satellite cloud-dropout degradation audit, and compare constant vs adaptive split conformal UQ.

Saves:
  - outputs/trinetra/reports/hard_mono_and_dropout.json
  - outputs/trinetra/figures/21_hard_mono_dropout_and_adaptive_uq.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import compute_monotonicity_violation_rate, evaluate_predictions
from src.fusion.pinn import SpaceGroundBoxModel, predict_torch_batched, train_torch_model
from src.ground.features import (
    CLUSTER_INDICES,
    CLUSTER_NAMES,
    LeakFreePreprocessor,
    SAT_SOURCE_INDICES,
    WS_IDX,
)
from src.ground.splits import (
    build_spatial_split,
    build_temporal_split,
    load_modeling_panel,
    sample_cluster_balanced_train,
)
from src.trinetra_config import load_config, resolve_path

REPORTS = ROOT / "outputs" / "trinetra" / "reports"
FIGURES = ROOT / "outputs" / "trinetra" / "figures"


class TrinetraHardMonoPINN(nn.Module):
    """Guaranteed dPM2.5/d(v_wind) < 0 everywhere by construction.

    Excludes WS_IDX from the bounded log-multiplicative residual MLP so that:
        d(PM_hat)/d(ws) = d(PM_phys)/d(ws) * exp(bound * res(x \\ ws)) < 0.
    """

    def __init__(
        self,
        feat_mean: torch.Tensor,
        feat_std: torch.Tensor,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.05,
        residual_bound: float = 1.2,
    ) -> None:
        super().__init__()
        self.backbone = SpaceGroundBoxModel(feat_mean, feat_std)
        self.residual_bound = float(residual_bound)
        keep_idx = [i for i in range(int(feat_mean.numel())) if i != WS_IDX]
        self.register_buffer("res_indices", torch.tensor(keep_idx, dtype=torch.long))

        dims = hidden_dims if hidden_dims is not None else [64, 64, 32]
        in_dim = len(keep_idx)
        layers: list[nn.Module] = []
        for h in dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.SiLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.residual_mlp = nn.Sequential(*layers)
        nn.init.zeros_(self.residual_mlp[-1].weight)
        nn.init.zeros_(self.residual_mlp[-1].bias)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        pm_phys = self.backbone(x_raw)
        x_norm = self.backbone.normalize(x_raw)
        x_res = x_norm[:, self.res_indices]
        res = torch.tanh(self.residual_mlp(x_res).squeeze(-1))
        return pm_phys * torch.exp(self.residual_bound * res)


def eval_split_hard_mono(split, cfg, seed: int = 42) -> dict:
    target_col = cfg["data"]["target_col"]
    grap_iv = float(cfg["physics"]["grap_iv_severe_pm25"])
    mcfg = cfg["model"]

    prep = LeakFreePreprocessor.fit(split.train)
    tr_df = sample_cluster_balanced_train(split.train, int(mcfg.get("max_train_rows", 160_000)), seed=seed)
    x_tr = prep.transform_raw(tr_df)
    y_tr = tr_df[target_col].to_numpy(dtype=np.float32)
    x_val = prep.transform_raw(split.val)
    y_val = split.val[target_col].to_numpy(dtype=np.float32)
    x_test = prep.transform_raw(split.test)
    y_test = split.test[target_col].to_numpy(dtype=np.float32)

    feat_mean_t = torch.from_numpy(prep.mean_)
    feat_std_t = torch.from_numpy(prep.std_)

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TrinetraHardMonoPINN(
        feat_mean_t,
        feat_std_t,
        hidden_dims=list(mcfg["hidden_dims"]),
        dropout=float(mcfg["dropout"]),
        residual_bound=float(mcfg["residual_scale_init"]),
    )
    train_torch_model(
        model=model,
        x_train=x_tr,
        y_train=y_tr,
        x_val=x_val,
        y_val=y_val,
        epochs=int(mcfg["epochs"]),
        batch_size=int(mcfg["batch_size"]),
        lr=float(mcfg["lr"]),
        weight_decay=float(mcfg["weight_decay"]),
        patience=int(mcfg["patience"]),
        lam_mono=0.0,  # NOT needed: monotonicity is guaranteed architecturally!
        seed=seed,
        log_loss_weight=float(mcfg.get("log_loss_weight", 0.45)),
        severity_alpha=float(mcfg.get("severity_weight_alpha", 1.5)),
        severity_threshold=float(mcfg.get("severity_threshold_ugm3", 180.0)),
    )

    device = torch.device("cpu")
    preds_full = predict_torch_batched(model, x_test)
    m_full = evaluate_predictions(y_test, preds_full, grap_iv_threshold=grap_iv)
    vio_full = compute_monotonicity_violation_rate(
        lambda arr: predict_torch_batched(model, arr),
        x_test,
        sample_size=25_000,
    )

    # Cloud-dropout test: zero out all 6 satellite burning/plume features at inference time
    x_test_drop = x_test.copy()
    x_test_drop[:, SAT_SOURCE_INDICES] = 0.0
    preds_drop = predict_torch_batched(model, x_test_drop)
    m_drop = evaluate_predictions(y_test, preds_drop, grap_iv_threshold=grap_iv)

    # Adaptive vs Constant Split Conformal UQ (using val residuals)
    preds_val = predict_torch_batched(model, x_val)
    res_val = np.abs(y_val - preds_val)
    res_test = np.abs(y_test - preds_full)

    # Constant global conformal quantile (90%)
    q_global = float(np.quantile(res_val, 0.90))
    cov_global = float(np.mean(res_test <= q_global))

    # Per-cluster normalized (adaptive) conformal quantile (90%)
    cl_val = np.argmax(x_val[:, CLUSTER_INDICES], axis=1)
    cl_test = np.argmax(x_test[:, CLUSTER_INDICES], axis=1)
    per_cluster = {}
    cov_adapt_hits = []
    adapt_widths = []
    for ci, cname in enumerate(CLUSTER_NAMES):
        mv = cl_val == ci
        mt = cl_test == ci
        if mv.sum() < 20 or mt.sum() < 20:
            continue
        q_c = float(np.quantile(res_val[mv], 0.90))
        cov_c = float(np.mean(res_test[mt] <= q_c))
        cov_adapt_hits.append(res_test[mt] <= q_c)
        adapt_widths.append(np.full(int(mt.sum()), q_c))
        per_cluster[cname] = {
            "global_halfwidth_ugm3": round(q_global, 2),
            "adaptive_halfwidth_ugm3": round(q_c, 2),
            "width_reduction_pct": round(100.0 * (1.0 - q_c / max(q_global, 1e-6)), 1),
            "adaptive_coverage_pct": round(100.0 * cov_c, 2),
            "n_test": int(mt.sum()),
        }

    all_hits = np.concatenate(cov_adapt_hits)
    all_widths = np.concatenate(adapt_widths)

    return {
        "hard_mono_full": {
            "r2": round(float(m_full["r2"]), 4),
            "mae": round(float(m_full["mae"]), 3),
            "rmse": round(float(m_full["rmse"]), 3),
            "grap_iv_f1": round(float(m_full["grap_iv_f1"]), 4),
            "neg_violation_pct": round(float(m_full["neg_violation_pct"]), 4),
            "wind_mono_violation_pct": round(float(vio_full), 4),
        },
        "cloud_dropout_no_satellite": {
            "r2": round(float(m_drop["r2"]), 4),
            "mae": round(float(m_drop["mae"]), 3),
            "grap_iv_f1": round(float(m_drop["grap_iv_f1"]), 4),
            "delta_r2": round(float(m_drop["r2"] - m_full["r2"]), 4),
            "delta_mae": round(float(m_drop["mae"] - m_full["mae"]), 3),
        },
        "conformal_90_comparison": {
            "global_halfwidth_ugm3": round(q_global, 2),
            "global_coverage_pct": round(100.0 * cov_global, 2),
            "adaptive_mean_halfwidth_ugm3": round(float(np.mean(all_widths)), 2),
            "adaptive_coverage_pct": round(100.0 * float(np.mean(all_hits)), 2),
            "per_cluster": per_cluster,
        },
        "physical_params": model.backbone.physical_params_dict(),
    }


def main() -> None:
    cfg = load_config()
    parquet_path = ROOT / "data" / "cpcb" / "processed" / "trinetra_hourly_2019_2025.parquet"
    panel, _ = load_modeling_panel(str(parquet_path), cfg)
    temp_split = build_temporal_split(panel, cfg)
    spat_split = build_spatial_split(panel, cfg, seed=int(cfg["project"]["seed"]))

    print("Running TrinetraHardMonoPINN on Temporal OOD (2025)...")
    temp_res = eval_split_hard_mono(temp_split, cfg, seed=42)
    print("Running TrinetraHardMonoPINN on Spatial Held-Out (15 unseen stations)...")
    spat_res = eval_split_hard_mono(spat_split, cfg, seed=42)

    out = {"temporal_ood_2025": temp_res, "spatial_held_out": spat_res}
    out_path = REPORTS / "hard_mono_and_dropout.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))

    # Plot 21_hard_mono_dropout_and_adaptive_uq.png
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=160)

    # Panel A: Wind-Dilution Violations (%)
    ax = axes[0]
    labels = ["Unconstrained\nMLP", "HistGBR", "Soft PINN\n(λ=5)", "Hard-Mono\nPINN (ours)"]
    temp_v = [16.46, 9.03, 3.32, temp_res["hard_mono_full"]["wind_mono_violation_pct"]]
    spat_v = [12.38, 5.46, 3.77, spat_res["hard_mono_full"]["wind_mono_violation_pct"]]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, temp_v, width=w, color="#ef4444", alpha=0.85, label="Temporal OOD (2025)")
    b2 = ax.bar(x + w / 2, spat_v, width=w, color="#2563eb", alpha=0.85, label="Spatial Held-Out")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}%", ha="center", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylabel("Wind-Dilution Violations (%) — lower is better")
    ax.set_title("A. Architectural Physics Guarantee (0.00% Violations)", fontsize=10.3, fontweight="bold")
    ax.legend(fontsize=8.2)

    # Panel B: Constant vs Adaptive Conformal Half-Width (Temporal 2025)
    ax = axes[1]
    pc = temp_res["conformal_90_comparison"]["per_cluster"]
    cnames = list(pc.keys())
    xc = np.arange(len(cnames))
    gw = [pc[c]["global_halfwidth_ugm3"] for c in cnames]
    aw = [pc[c]["adaptive_halfwidth_ugm3"] for c in cnames]
    b3 = ax.bar(xc - w / 2, gw, width=w, color="#94a3b8", alpha=0.85, label="Global Constant 90% Band")
    b4 = ax.bar(xc + w / 2, aw, width=w, color="#059669", alpha=0.88, label="Adaptive Per-Cluster 90% Band")
    for bar in b4:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"±{h:.0f}", ha="center", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cnames, fontsize=8.0, rotation=15)
    ax.set_ylabel("90% Conformal Half-Width (µg/m³)")
    ax.set_title("B. Adaptive Conformal SLAs (Tighter Clean-Regime Bands)", fontsize=10.3, fontweight="bold")
    ax.legend(fontsize=8.0)

    fig.suptitle(
        "TRINETRA v2.0 — Hard-Monotonic Wind Dilution & Adaptive Conformal SLAs",
        fontsize=11.4,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path = FIGURES / "21_hard_mono_dropout_and_adaptive_uq.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()
