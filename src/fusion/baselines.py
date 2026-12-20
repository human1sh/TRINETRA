"""Unconstrained MLP and HistGradientBoostingRegressor baselines for TRINETRA."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn


class UnconstrainedMLP(nn.Module):
    """Standard data-driven MLP with identical hidden capacity to TrinetraPravaahPINN."""

    def __init__(
        self,
        feat_mean: torch.Tensor,
        feat_std: torch.Tensor,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.register_buffer("feat_mean", feat_mean.clone().detach().float())
        self.register_buffer("feat_std", feat_std.clone().detach().float())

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
        self.net = nn.Sequential(*layers)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        x_norm = (x_raw - self.feat_mean) / self.feat_std
        return self.net(x_norm).squeeze(-1)


def fit_hist_gbr(
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
) -> HistGradientBoostingRegressor:
    """Fit a strong tabular gradient-boosted trees baseline."""
    model = HistGradientBoostingRegressor(
        max_iter=200,
        max_depth=8,
        learning_rate=0.06,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=seed,
    )
    model.fit(x_train, y_train)
    return model
