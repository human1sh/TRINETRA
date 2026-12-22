"""Unit tests for TRINETRA unified Space-to-Ground multi-wavelength fusion pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

from src.eval.metrics import compute_monotonicity_violation_rate, evaluate_predictions
from src.fusion.pinn import (
    SpaceGroundBoxModel,
    TrinetraPravaahPINN,
    compute_wind_monotonicity_penalty,
    predict_torch_batched,
    train_torch_model,
)
from src.ground.features import (
    FEATURE_NAMES,
    LeakFreePreprocessor,
    SAT_SOURCE_INDICES,
    WS_IDX,
    add_engineered_features,
)
from src.satellite.burning_features import SATELLITE_FEATURE_COLS, attach_isro_burning_features
from src.trinetra_config import load_config


def _make_synthetic_panel(n_per_cluster: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    for cl, base_pm, wd_mean in [("Delhi-NCR", 110.0, 315.0), ("Nagpur", 48.0, 350.0), ("Chennai", 28.0, 120.0)]:
        for i in range(n_per_cluster):
            month = 11 if i % 2 == 0 else 7
            doy = 308 if month == 11 else 195
            hour = 18 if i % 2 == 0 else 10
            ws = float(rng.uniform(0.5, 6.0))
            rh = float(rng.uniform(30.0, 90.0))
            wd = float((wd_mean + rng.normal(0, 15.0)) % 360.0)
            pm25 = max(5.0, base_pm / (ws + 0.6) * (1.4 if month == 11 and cl == "Delhi-NCR" else 1.0) + rng.normal(0, 4.0))
            rows.append(
                {
                    "station_id": f"{cl[:3]}_{i % 3}",
                    "cluster": cl,
                    "timestamp_ist": pd.Timestamp(f"2024-{month:02d}-05 {hour:02d}:00:00+05:30"),
                    "year": 2024,
                    "month": month,
                    "day": 5,
                    "hour": hour,
                    "dayofweek": i % 7,
                    "dayofyear": doy,
                    "pm25": pm25,
                    "ws": ws,
                    "wd": wd,
                    "rh": rh,
                    "at": float(rng.uniform(15.0, 38.0)),
                    "sr": float(rng.uniform(0.0, 600.0)),
                    "no2": float(rng.uniform(10.0, 80.0)),
                    "so2": float(rng.uniform(4.0, 30.0)),
                    "co": float(rng.uniform(0.2, 2.5)),
                    "ozone": float(rng.uniform(10.0, 70.0)),
                }
            )
    return pd.DataFrame(rows)


def test_isro_burning_features_seasonality_and_control() -> None:
    cfg = load_config()
    df = _make_synthetic_panel(120)
    enriched, meta = attach_isro_burning_features(df, cfg)

    assert meta["source_mode"] in ("physical_prior_proxy", "real_isro_table", "real_satellite_firms_modis")
    for col in SATELLITE_FEATURE_COLS:
        assert col in enriched.columns
        assert (enriched[col] >= 0.0).all()

    # Delhi-NCR Nov NW-wind parali signal must strongly exceed Chennai coastal control
    delhi_nov = enriched.loc[(enriched["cluster"] == "Delhi-NCR") & (enriched["month"] == 11), "frp_firms"].mean()
    chennai_nov = enriched.loc[(enriched["cluster"] == "Chennai") & (enriched["month"] == 11), "frp_firms"].mean()
    assert delhi_nov > 2.0 * chennai_nov


def test_box_model_exact_positivity_wind_monotonicity_and_burning_monotonicity() -> None:
    cfg = load_config()
    df, _ = attach_isro_burning_features(_make_synthetic_panel(100), cfg)
    df = add_engineered_features(df)
    prep = LeakFreePreprocessor.fit(df)
    x_raw = prep.transform_raw(df)
    assert x_raw.shape[1] == len(FEATURE_NAMES) == 25
    assert np.isfinite(x_raw).all()

    box = SpaceGroundBoxModel(torch.from_numpy(prep.mean_), torch.from_numpy(prep.std_))
    box.eval()

    x_t = torch.from_numpy(x_raw)
    y_full = box(x_t).detach().numpy()
    assert (y_full > 0.0).all()

    # Exact wind-dilution monotonicity: 0.0% violations
    mono_viol = compute_monotonicity_violation_rate(lambda x: predict_torch_batched(box, x), x_raw)
    assert mono_viol == 0.0

    # Zero-burning counterfactual must be <= full prediction (because w_sat >= 0)
    x_no_burn = x_raw.copy()
    x_no_burn[:, SAT_SOURCE_INDICES] = 0.0
    y_no_burn = box(torch.from_numpy(x_no_burn)).detach().numpy()
    assert np.all(y_full >= y_no_burn - 1e-5)


def test_trinetra_pinn_training_autograd_and_onnx_parity(tmp_path: Path) -> None:
    cfg = load_config()
    df, _ = attach_isro_burning_features(_make_synthetic_panel(120), cfg)
    df = add_engineered_features(df)
    prep = LeakFreePreprocessor.fit(df)
    x_raw = prep.transform_raw(df)
    y = df["pm25"].to_numpy(dtype=np.float32)

    pinn = TrinetraPravaahPINN(
        torch.from_numpy(prep.mean_),
        torch.from_numpy(prep.std_),
        hidden_dims=[32, 16],
        dropout=0.0,
    )
    y_hat, mono_pen = compute_wind_monotonicity_penalty(pinn, torch.from_numpy(x_raw[:32]))
    assert y_hat.shape == (32,)
    assert float(mono_pen.item()) >= 0.0

    hist = train_torch_model(
        pinn, x_raw[:240], y[:240], x_raw[240:], y[240:],
        epochs=5, batch_size=64, lr=3e-3, lam_mono=5.0, seed=42,
    )
    assert hist["epochs_trained"] >= 1

    yp_pt = predict_torch_batched(pinn, x_raw[240:])
    metrics = evaluate_predictions(y[240:], yp_pt)
    assert metrics["neg_violation_pct"] == 0.0

    # ONNX export & numerical parity
    onnx_path = tmp_path / "trinetra_test.onnx"
    torch.onnx.export(
        pinn,
        torch.from_numpy(x_raw[:16]),
        str(onnx_path),
        input_names=["features"],
        output_names=["pm25_pred"],
        dynamic_axes={"features": {0: "batch"}, "pm25_pred": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    yp_ort = sess.run(None, {"features": x_raw[240:].astype(np.float32)})[0]
    assert np.max(np.abs(yp_pt - yp_ort)) < 1e-3
