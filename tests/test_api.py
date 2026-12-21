"""Smoke tests for TRINETRA FastAPI serving endpoint."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.deploy.api import EXPECTED_FEATURES, MODEL_PATH, app


def test_health_endpoint() -> None:
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["n_features"] == EXPECTED_FEATURES


def test_predict_validation_rejects_bad_shape() -> None:
    client = TestClient(app)
    r = client.post("/predict", json={"features": [[1.0, 2.0]]})
    assert r.status_code == 422


def test_predict_endpoint_returns_positive_pm25() -> None:
    if not MODEL_PATH.exists():
        return
    client = TestClient(app)
    payload = {"features": [[0.2] * EXPECTED_FEATURES, [0.5] * EXPECTED_FEATURES]}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["n_samples"] == 2
    assert len(body["pm25_ugm3"]) == 2
    assert len(body["p10_ugm3"]) == 2
    assert len(body["p90_ugm3"]) == 2
    assert len(body["grap_tier"]) == 2
    assert len(body["dominant_driver"]) == 2
    assert all(v >= 0.0 for v in body["pm25_ugm3"])
    assert all(lo <= pm <= hi for lo, pm, hi in zip(body["p10_ugm3"], body["pm25_ugm3"], body["p90_ugm3"]))
