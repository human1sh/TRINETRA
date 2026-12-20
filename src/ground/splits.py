"""Leak-free temporal OOD and held-out station spatial splitting for TRINETRA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.ground.features import add_engineered_features
from src.satellite.burning_features import attach_isro_burning_features


@dataclass
class DataSplit:
    """Container for leak-free train, validation, and test DataFrames."""

    name: str
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    metadata: dict[str, Any]


def load_modeling_panel(parquet_path: str, cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load unified hourly CPCB parquet, attach 4-wavelength ISRO features, and add engineered columns."""
    df = pd.read_parquet(parquet_path)
    target_col = cfg["data"]["target_col"]
    min_rows = int(cfg["data"]["min_station_valid_rows"])

    valid = df.loc[df[target_col].notna() & df["ws"].notna()].copy()
    counts = valid.groupby("station_id").size()
    eligible_ids = set(counts[counts >= min_rows].index.tolist())
    panel = valid.loc[valid["station_id"].isin(eligible_ids)].copy()
    panel, sat_meta = attach_isro_burning_features(panel, cfg)
    panel = add_engineered_features(panel).reset_index(drop=True)
    return panel, sat_meta


def build_temporal_split(panel: pd.DataFrame, cfg: dict[str, Any]) -> DataSplit:
    """Strict temporal OOD split: train <= 2023, val == 2024, test == 2025."""
    tr_end = int(cfg["splits"]["temporal_train_end_year"])
    val_yr = int(cfg["splits"]["temporal_val_year"])
    te_yr = int(cfg["splits"]["temporal_test_year"])

    train = panel.loc[panel["year"] <= tr_end].reset_index(drop=True)
    val = panel.loc[panel["year"] == val_yr].reset_index(drop=True)
    test = panel.loc[panel["year"] == te_yr].reset_index(drop=True)

    assert int(train["year"].max()) < int(val["year"].min()) < int(test["year"].min()), (
        "Temporal leakage detected in split years!"
    )

    meta = {
        "split_type": "temporal_ood",
        "train_years": sorted(int(y) for y in train["year"].unique()),
        "val_years": sorted(int(y) for y in val["year"].unique()),
        "test_years": sorted(int(y) for y in test["year"].unique()),
        "rows": {"train": int(len(train)), "val": int(len(val)), "test": int(len(test))},
        "stations": {
            "train": int(train["station_id"].nunique()),
            "val": int(val["station_id"].nunique()),
            "test": int(test["station_id"].nunique()),
        },
    }
    return DataSplit(name="temporal_ood", train=train, val=val, test=test, metadata=meta)


def build_spatial_split(panel: pd.DataFrame, cfg: dict[str, Any], seed: int = 42) -> DataSplit:
    """Held-out station spatial split stratified by urban cluster (zero station overlap)."""
    rng = np.random.default_rng(seed)
    val_frac = float(cfg["splits"]["spatial_val_fraction"])
    test_frac = float(cfg["splits"]["spatial_test_fraction"])

    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []

    for _, grp in panel.groupby("cluster", observed=True):
        sids = sorted(grp["station_id"].unique().tolist())
        rng.shuffle(sids)
        n = len(sids)
        n_test = max(1, round(n * test_frac)) if n >= 3 else 0
        n_val = max(1, round(n * val_frac)) if n >= 4 else 0
        n_train = n - n_test - n_val
        if n_train < 1:
            n_train = 1
            n_val = max(0, n - n_train - n_test)

        test_ids.extend(sids[:n_test])
        val_ids.extend(sids[n_test : n_test + n_val])
        train_ids.extend(sids[n_test + n_val :])

    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)

    train = panel.loc[panel["station_id"].isin(train_ids)].reset_index(drop=True)
    val = panel.loc[panel["station_id"].isin(val_ids)].reset_index(drop=True)
    test = panel.loc[panel["station_id"].isin(test_ids)].reset_index(drop=True)

    meta = {
        "split_type": "spatial_heldout_station",
        "train_stations": sorted(train_ids),
        "val_stations": sorted(val_ids),
        "test_stations": sorted(test_ids),
        "rows": {"train": int(len(train)), "val": int(len(val)), "test": int(len(test))},
        "stations": {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)},
    }
    return DataSplit(name="spatial_heldout", train=train, val=val, test=test, metadata=meta)


def sample_cluster_balanced_train(
    train_df: pd.DataFrame,
    max_rows: int = 160_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Keep 100% of Chennai & Nagpur train rows and deterministically subsample Delhi-NCR to budget."""
    if len(train_df) <= max_rows:
        return train_df

    non_delhi = train_df.loc[train_df["cluster"] != "Delhi-NCR"]
    delhi = train_df.loc[train_df["cluster"] == "Delhi-NCR"]
    delhi_budget = max(10_000, max_rows - len(non_delhi))
    if len(delhi) > delhi_budget:
        delhi = delhi.sample(n=delhi_budget, random_state=seed)

    combined = pd.concat([non_delhi, delhi], ignore_index=True)
    return combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)
