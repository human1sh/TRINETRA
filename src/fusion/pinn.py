"""Coupled Space-to-Ground Multi-Wavelength PINN with Per-Cluster Physics, ERA5 PBLH & Log-Space Loss.

Upgrades:
  1. Per-cluster physical background floor C_bg[c] and ventilation velocity v0[c]
     (handles coastal Chennai sea-breeze vs. landlocked Delhi-NCR winter inversions).
  2. Real ERA5 Planetary Boundary Layer Height (PBLH) inside the ventilation denominator:
         ventilation = 1 / ((ws + v0[c]) * (1 + beta_pblh * pblh_km))
  3. Strictly non-negative weights w_sat = softplus(w_sat_raw) >= 0 on all 6 real satellite
     upwind fire/lag/scar/plume features (zero-burning counterfactual = 0).
  4. Hybrid log-space + linear Huber loss to balance coastal low-PM2.5 R^2 and GRAP-IV peaks.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.ground.features import (
    CLUSTER_INDICES,
    CLUSTER_NAMES,
    LOCAL_SOURCE_INDICES,
    PBLH_IDX,
    RH_IDX,
    SAT_SOURCE_INDICES,
    WS_IDX,
)
from src.satellite.burning_features import SATELLITE_FEATURE_COLS


class SpaceGroundBoxModel(nn.Module):
    """Per-cluster algebraic box-model ventilation backbone with ERA5 PBLH & non-negative satellite terms."""

    def __init__(self, feat_mean: torch.Tensor, feat_std: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("feat_mean", feat_mean.clone().detach().float())
        self.register_buffer("feat_std", feat_std.clone().detach().float())
        self.register_buffer("local_indices", torch.tensor(LOCAL_SOURCE_INDICES, dtype=torch.long))
        self.register_buffer("cluster_indices", torch.tensor(CLUSTER_INDICES, dtype=torch.long))
        self.register_buffer("sat_indices", torch.tensor(SAT_SOURCE_INDICES, dtype=torch.long))

        sat_scale = torch.clamp(feat_std[SAT_SOURCE_INDICES].clone().detach().float(), min=1e-3)
        self.register_buffer("sat_scale", sat_scale)

        n_clusters = len(CLUSTER_INDICES)
        # Per-cluster background PM2.5 floor (initialized ~15-25 ug/m^3) & mixing velocity v0
        self.c_bg_cluster_raw = nn.Parameter(torch.full((n_clusters,), 15.0))
        self.v0_cluster_raw = nn.Parameter(torch.full((n_clusters,), 0.5))
        self.beta_pblh_raw = nn.Parameter(torch.tensor(0.3))
        self.alpha_rh_raw = nn.Parameter(torch.tensor(-0.5))

        self.local_source_linear = nn.Linear(len(LOCAL_SOURCE_INDICES), 1)
        nn.init.zeros_(self.local_source_linear.weight)
        nn.init.constant_(self.local_source_linear.bias, 50.0)

        self.sat_weights_raw = nn.Parameter(torch.full((len(SAT_SOURCE_INDICES),), -1.0))

    @property
    def c_bg_cluster(self) -> torch.Tensor:
        return F.softplus(self.c_bg_cluster_raw)

    @property
    def v0_cluster(self) -> torch.Tensor:
        return F.softplus(self.v0_cluster_raw) + 0.15

    @property
    def beta_pblh(self) -> torch.Tensor:
        return F.softplus(self.beta_pblh_raw)

    @property
    def alpha_rh(self) -> torch.Tensor:
        return F.softplus(self.alpha_rh_raw)

    @property
    def sat_weights(self) -> torch.Tensor:
        return F.softplus(self.sat_weights_raw)

    def normalize(self, x_raw: torch.Tensor) -> torch.Tensor:
        return (x_raw - self.feat_mean) / self.feat_std

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        ws = torch.clamp(x_raw[:, WS_IDX], min=0.0)
        rh = torch.clamp(x_raw[:, RH_IDX], min=0.0, max=100.0)
        pblh_km = torch.clamp(x_raw[:, PBLH_IDX], min=30.0, max=4500.0) / 1000.0

        # Per-cluster C_bg and v0 via one-hot cluster weights (100% ONNX-safe)
        cl_onehot = torch.clamp(x_raw[:, self.cluster_indices], min=0.0, max=1.0)
        cl_sum = torch.clamp(cl_onehot.sum(dim=-1, keepdim=True), min=1e-6)
        cl_w = cl_onehot / cl_sum
        c_bg = torch.matmul(cl_w, self.c_bg_cluster)
        v0 = torch.matmul(cl_w, self.v0_cluster)

        x_norm = self.normalize(x_raw)
        x_loc = x_norm[:, self.local_indices]
        x_sat_pos = torch.clamp(x_raw[:, self.sat_indices], min=0.0) / self.sat_scale

        q_local = self.local_source_linear(x_loc).squeeze(-1)
        q_sat = torch.matmul(x_sat_pos, self.sat_weights)
        q_total = F.softplus(q_local + q_sat) + 1.0

        ventilation = 1.0 / ((ws + v0) * (1.0 + self.beta_pblh * pblh_km))
        rh_excess = F.relu(rh / 100.0 - 0.5)
        f_rh = 1.0 + self.alpha_rh * (rh_excess ** 2)

        return (c_bg + q_total * ventilation) * f_rh

    def physical_params_dict(self) -> dict[str, Any]:
        c_bg_vals = self.c_bg_cluster.detach().cpu().numpy().tolist()
        v0_vals = self.v0_cluster.detach().cpu().numpy().tolist()
        w_sat = self.sat_weights.detach().cpu().numpy().tolist()
        return {
            "c_bg_by_cluster_ugm3": {c: round(float(v), 3) for c, v in zip(CLUSTER_NAMES, c_bg_vals)},
            "v0_by_cluster_m_s": {c: round(float(v), 4) for c, v in zip(CLUSTER_NAMES, v0_vals)},
            "beta_pblh_per_km": round(float(self.beta_pblh.detach().cpu().item()), 4),
            "alpha_rh": round(float(self.alpha_rh.detach().cpu().item()), 4),
            "sat_weights": {name: round(float(val), 4) for name, val in zip(SATELLITE_FEATURE_COLS, w_sat)},
        }


class TrinetraPravaahPINN(nn.Module):
    """Per-Cluster Box-Model + ERA5 PBLH Backbone + Bounded Log-Multiplicative Residual MLP."""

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

        dims = hidden_dims if hidden_dims is not None else [64, 64, 32]
        in_dim = int(feat_mean.numel())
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
        res = torch.tanh(self.residual_mlp(x_norm).squeeze(-1))
        return pm_phys * torch.exp(self.residual_bound * res)


def hybrid_pm25_loss(
    y_hat: torch.Tensor,
    y_true: torch.Tensor,
    log_weight: float = 0.45,
    severity_alpha: float = 1.5,
    severity_threshold: float = 180.0,
) -> torch.Tensor:
    """Severity-weighted hybrid log-space + linear Huber loss (lifts coastal R^2 AND GRAP-IV recall)."""
    lin_elem = F.huber_loss(y_hat, y_true, delta=25.0, reduction="none")
    if severity_alpha > 0.0:
        w = 1.0 + severity_alpha * torch.sigmoid((y_true - severity_threshold) / 35.0)
    else:
        w = torch.ones_like(y_true)
    lin_loss = torch.mean(w * lin_elem)
    if log_weight <= 0.0:
        return lin_loss
    y_hat_pos = torch.clamp(y_hat, min=0.0)
    y_true_pos = torch.clamp(y_true, min=0.0)
    log_elem = F.huber_loss(torch.log1p(y_hat_pos), torch.log1p(y_true_pos), delta=0.5, reduction="none")
    log_loss = torch.mean(w * log_elem)
    return (1.0 - log_weight) * lin_loss + log_weight * (35.0 * log_loss)


def compute_wind_monotonicity_penalty(
    model: nn.Module,
    x_raw: torch.Tensor,
    margin: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute forward prediction and exact autograd wind-dilution penalty ReLU(dPM2.5/dv_wind)^2."""
    x_req = x_raw.detach().clone().requires_grad_(True)
    y_hat = model(x_req)
    grad_x = torch.autograd.grad(
        outputs=y_hat.sum(),
        inputs=x_req,
        create_graph=True,
        retain_graph=True,
    )[0]
    dpm_dws = grad_x[:, WS_IDX]
    mono_loss = torch.mean(F.relu(dpm_dws + margin) ** 2)
    return y_hat, mono_loss


def build_optimizer_param_groups(
    model: nn.Module,
    lr_nn: float,
    lr_phys: float | None = None,
    weight_decay: float = 1e-4,
) -> list[dict[str, Any]]:
    phys_lr = lr_phys if lr_phys is not None else lr_nn * 3.0
    phys_params: list[nn.Parameter] = []
    nn_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("residual_mlp.", "net.")):
            nn_params.append(param)
        else:
            phys_params.append(param)
    groups: list[dict[str, Any]] = []
    if phys_params:
        groups.append({"params": phys_params, "lr": phys_lr, "weight_decay": 0.0})
    if nn_params:
        groups.append({"params": nn_params, "lr": lr_nn, "weight_decay": weight_decay})
    return groups


def predict_torch_batched(
    model: nn.Module,
    x_raw: np.ndarray,
    batch_size: int = 8192,
) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(x_raw), batch_size):
            xb = torch.from_numpy(x_raw[i : i + batch_size].astype(np.float32))
            preds.append(model(xb).cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)


def train_torch_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    epochs: int = 16,
    batch_size: int = 2048,
    lr: float = 2.5e-3,
    lr_phys: float | None = None,
    weight_decay: float = 1e-4,
    patience: int = 5,
    lam_mono: float = 0.0,
    log_loss_weight: float = 0.45,
    severity_alpha: float = 1.5,
    severity_threshold: float = 180.0,
    val_eval_subsample: int = 50_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Box, MLP, or TrinetraPravaahPINN with hybrid log+linear loss and autograd wind penalty."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_ds = TensorDataset(
        torch.from_numpy(x_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.float32)),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    # Deterministic validation subsample for fast epoch early stopping (final test uses 100% of rows)
    if len(x_val) > val_eval_subsample:
        rng = np.random.default_rng(seed)
        v_idx = rng.choice(len(x_val), size=val_eval_subsample, replace=False)
        x_val_sub = x_val[v_idx]
        y_val_sub = y_val[v_idx]
    else:
        x_val_sub = x_val
        y_val_sub = y_val
    y_val_t = torch.from_numpy(y_val_sub.astype(np.float32))

    optimizer = torch.optim.AdamW(
        build_optimizer_param_groups(model, lr_nn=lr, lr_phys=lr_phys, weight_decay=weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_mono_sum = 0.0
        n_samples = 0

        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if lam_mono > 0.0:
                y_hat, mono_pen = compute_wind_monotonicity_penalty(model, xb)
                data_loss = hybrid_pm25_loss(
                    y_hat, yb, log_weight=log_loss_weight,
                    severity_alpha=severity_alpha, severity_threshold=severity_threshold,
                )
                loss = data_loss + lam_mono * mono_pen
                tr_mono_sum += float(mono_pen.detach().item()) * len(xb)
            else:
                y_hat = model(xb)
                loss = hybrid_pm25_loss(
                    y_hat, yb, log_weight=log_loss_weight,
                    severity_alpha=severity_alpha, severity_threshold=severity_threshold,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            tr_loss_sum += float(loss.detach().item()) * len(xb)
            n_samples += len(xb)

        model.eval()
        with torch.no_grad():
            val_preds = predict_torch_batched(model, x_val_sub, batch_size=8192)
            val_loss = float(
                hybrid_pm25_loss(
                    torch.from_numpy(val_preds), y_val_t, log_weight=log_loss_weight,
                    severity_alpha=severity_alpha, severity_threshold=severity_threshold,
                ).item()
            )

        scheduler.step(val_loss)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss_sum / max(n_samples, 1), 4),
                "train_mono_pen": round(tr_mono_sum / max(n_samples, 1), 6),
                "val_loss": round(val_loss, 4),
            }
        )

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return {
        "best_val_loss": round(best_val, 4),
        "epochs_trained": len(history),
        "history": history,
    }
