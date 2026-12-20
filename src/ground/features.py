"""Unified 25-feature Space-to-Ground feature engineering and leak-free preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.satellite.burning_features import SATELLITE_FEATURE_COLS

METEO_COLS = ["ws", "rh", "pblh", "at", "sr"]
COPOLL_COLS = ["no2", "so2", "co", "ozone"]
TIME_COLS = ["hour_sin", "hour_cos", "doy_sin", "doy_cos", "is_weekend"]
CLUSTER_NAMES = ["Delhi-NCR", "Nagpur", "Chennai", "Punjab-Source", "MP-Source"]
CLUSTER_COLS = [
    "cluster_delhi",
    "cluster_nagpur",
    "cluster_chennai",
    "cluster_punjab",
    "cluster_mp",
]

# Canonical 25-feature vector order:
#   0: ws (m/s, wind speed — used directly by dispersion backbone & autograd)
#   1: rh (%, relative humidity — used directly by hygroscopic factor)
#   2: pblh (m, ERA5 Planetary Boundary Layer Height — used directly by ventilation denominator)
#   3..8: at, sr, no2, so2, co, ozone
#   9..13: diurnal & seasonal cyclic features
#   14..18: 5 Indian urban cluster indicators (used for per-cluster C_bg & v0)
#   19..24: 6 satellite upwind burning + 24h/48h advection lag features
FEATURE_NAMES: list[str] = [*METEO_COLS, *COPOLL_COLS, *TIME_COLS, *CLUSTER_COLS, *SATELLITE_FEATURE_COLS]
WS_IDX = 0
RH_IDX = 1
PBLH_IDX = 2
LOCAL_SOURCE_INDICES: list[int] = list(range(3, 19))
CLUSTER_INDICES: list[int] = list(range(14, 19))
SAT_SOURCE_INDICES: list[int] = list(range(19, 25))


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add diurnal/seasonal cyclic encodings and 5-cluster indicator columns."""
    out = df.copy()
    hour = out["hour"].to_numpy(dtype=np.float32)
    doy = out["dayofyear"].to_numpy(dtype=np.float32)

    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)
    out["is_weekend"] = (out["dayofweek"].to_numpy() >= 5).astype(np.float32)

    for cname, col in zip(CLUSTER_NAMES, CLUSTER_COLS):
        out[col] = (out["cluster"] == cname).astype(np.float32)

    if "pblh" not in out.columns:
        out["pblh"] = np.float32(600.0)
    for col in SATELLITE_FEATURE_COLS:
        if col not in out.columns:
            out[col] = np.float32(0.0)
    return out


@dataclass
class LeakFreePreprocessor:
    """Fits imputation medians and standardization stats strictly on the training split."""

    impute_cols: list[str]
    cluster_medians: dict[str, dict[str, float]]
    global_medians: dict[str, float]
    mean_: np.ndarray
    std_: np.ndarray

    @classmethod
    def fit(cls, train_df: pd.DataFrame) -> LeakFreePreprocessor:
        impute_cols = [c for c in [*METEO_COLS, *COPOLL_COLS, *SATELLITE_FEATURE_COLS] if c != "ws"]
        global_medians = {
            c: float(np.nanmedian(train_df[c].to_numpy(dtype=np.float64)))
            if np.isfinite(train_df[c].to_numpy(dtype=np.float64)).any()
            else 0.0
            for c in impute_cols
        }
        cluster_medians: dict[str, dict[str, float]] = {}
        for cluster, grp in train_df.groupby("cluster", observed=True):
            cluster_medians[str(cluster)] = {}
            for c in impute_cols:
                vals = grp[c].dropna()
                cluster_medians[str(cluster)][c] = (
                    float(vals.median()) if not vals.empty else global_medians[c]
                )

        x_train = cls._impute_to_matrix(train_df, impute_cols, cluster_medians, global_medians)
        mean_ = x_train.mean(axis=0).astype(np.float32)
        std_ = x_train.std(axis=0).astype(np.float32)
        std_ = np.where(std_ < 1e-6, 1.0, std_).astype(np.float32)
        return cls(
            impute_cols=impute_cols,
            cluster_medians=cluster_medians,
            global_medians=global_medians,
            mean_=mean_,
            std_=std_,
        )

    @staticmethod
    def _impute_to_matrix(
        df: pd.DataFrame,
        impute_cols: list[str],
        cluster_medians: dict[str, dict[str, float]],
        global_medians: dict[str, float],
    ) -> np.ndarray:
        work = df[FEATURE_NAMES].copy()
        clusters = df["cluster"].astype(str).to_numpy()
        for c in impute_cols:
            arr = work[c].to_numpy(dtype=np.float32, copy=True)
            na_mask = ~np.isfinite(arr)
            if na_mask.any():
                for cl, med_map in cluster_medians.items():
                    m = na_mask & (clusters == cl)
                    if m.any():
                        arr[m] = med_map.get(c, global_medians[c])
                still_na = ~np.isfinite(arr)
                if still_na.any():
                    arr[still_na] = global_medians[c]
            work[c] = arr
        return work.to_numpy(dtype=np.float32)

    def transform_raw(self, df: pd.DataFrame) -> np.ndarray:
        """Return imputed feature matrix in physical units (N, 25)."""
        return self._impute_to_matrix(df, self.impute_cols, self.cluster_medians, self.global_medians)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": FEATURE_NAMES,
            "impute_cols": self.impute_cols,
            "cluster_medians": self.cluster_medians,
            "global_medians": self.global_medians,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
        }
