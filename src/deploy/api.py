"""FastAPI production serving endpoint for TRINETRA ONNX INT8 PM2.5 PINN."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "outputs" / "trinetra" / "models" / "trinetra_pinn_int8.onnx"
MODEL_PATH = Path(os.environ.get("TRINETRA_ONNX_PATH", str(DEFAULT_MODEL)))
EXPECTED_FEATURES = 25

app = FastAPI(
    title="TRINETRA Air-Quality PINN API",
    version="1.0.0",
    description="CPU edge serving for the 29.47 KB INT8 ONNX TrinetraPravaahPINN model.",
)

_session: ort.InferenceSession | None = None


def _get_session() -> ort.InferenceSession:
    global _session
    if _session is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail=f"ONNX model not found at {MODEL_PATH}")
        _session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return _session


class PredictRequest(BaseModel):
    features: List[List[float]] = Field(..., description="Batch of normalized 25-feature vectors.")


class PredictResponse(BaseModel):
    pm25_ugm3: List[float]
    p10_ugm3: List[float]
    p90_ugm3: List[float]
    grap_tier: List[str]
    dominant_driver: List[str]
    n_samples: int
    model: str


# Per-cluster 90% adaptive split-conformal half-widths (ug/m^3) from Temporal OOD 2025 calibration
_DEFAULT_HALFWIDTH = 36.0
_CLUSTER_HALFWIDTHS = {
    "Delhi-NCR": 93.01,
    "Nagpur": 32.76,
    "Chennai": 30.19,
    "Punjab-Source": 39.98,
    "MP-Source": 35.53,
}
_CLUSTER_ORDER = ["Delhi-NCR", "Nagpur", "Chennai", "Punjab-Source", "MP-Source"]
# Cluster one-hot indices in raw 25-feature vector
_CLUSTER_OH_SLICE = slice(14, 19)


def _cluster_halfwidth(row: np.ndarray) -> tuple[str, float]:
    oh = row[_CLUSTER_OH_SLICE]
    if float(np.max(oh)) > 0.5:
        idx = int(np.argmax(oh))
        name = _CLUSTER_ORDER[idx]
        return name, _CLUSTER_HALFWIDTHS[name]
    return "unknown", _DEFAULT_HALFWIDTH


def _grap_tier(pm: float) -> str:
    if pm <= 30.0:
        return "Good"
    if pm <= 60.0:
        return "Satisfactory"
    if pm <= 90.0:
        return "Moderate"
    if pm <= 120.0:
        return "Poor"
    if pm <= 250.0:
        return "Very Poor"
    if pm <= 450.0:
        return "Severe (GRAP-III/IV)"
    return "Severe+ (GRAP-IV)"


def _dominant_driver(row: np.ndarray) -> str:
    # Heuristic attribution from raw feature indices (wind speed=0, PBLH=7, satellite fire lags at tail)
    if float(np.max(np.abs(row[19:25]))) > 0.5:
        return "upwind_burning"
    if float(row[7]) > 0.0 and float(row[7]) < 500.0:
        return "pblh_inversion"
    return "local_baseline"


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "model_present": MODEL_PATH.exists(), "model": MODEL_PATH.name, "n_features": EXPECTED_FEATURES}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    arr = np.asarray(req.features, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != EXPECTED_FEATURES or arr.shape[0] == 0:
        raise HTTPException(status_code=422, detail=f"Expected non-empty (batch, {EXPECTED_FEATURES}) array.")
    sess = _get_session()
    inp_name = sess.get_inputs()[0].name
    preds = sess.run(None, {inp_name: arr})[0].reshape(-1)
    pm_vals = [round(float(v), 3) for v in preds]
    hws = [_cluster_halfwidth(arr[i])[1] for i in range(len(pm_vals))]
    return PredictResponse(
        pm25_ugm3=pm_vals,
        p10_ugm3=[round(max(0.0, v - hw), 3) for v, hw in zip(pm_vals, hws)],
        p90_ugm3=[round(v + hw, 3) for v, hw in zip(pm_vals, hws)],
        grap_tier=[_grap_tier(v) for v in pm_vals],
        dominant_driver=[_dominant_driver(arr[i]) for i in range(len(pm_vals))],
        n_samples=int(len(pm_vals)),
        model=MODEL_PATH.name,
    )
