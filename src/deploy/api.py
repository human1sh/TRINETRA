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
    n_samples: int
    model: str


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
    return PredictResponse(
        pm25_ugm3=[round(float(v), 3) for v in preds],
        n_samples=int(len(preds)),
        model=MODEL_PATH.name,
    )
