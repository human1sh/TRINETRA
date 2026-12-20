"""ONNX Runtime FP32 & INT8 export, CPU latency benchmark, and accuracy-drift guardrail for TRINETRA."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from src.eval.attribution import load_saved_trinetra_pinn
from src.eval.metrics import evaluate_predictions
from src.fusion.pinn import predict_torch_batched
from src.ground.features import LeakFreePreprocessor
from src.ground.splits import build_temporal_split, load_modeling_panel
from src.trinetra_config import resolve_path


def _bench_fn(fn: Any, x_batch: np.ndarray, warmup: int, runs: int) -> dict[str, float]:
    for _ in range(warmup):
        fn(x_batch)
    lat_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(x_batch)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(lat_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    throughput = float(len(x_batch) / (p50 / 1000.0))
    return {
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "mean_ms": round(float(arr.mean()), 4),
        "throughput_samples_per_sec": round(throughput, 1),
    }


def _ort_predict_batched(sess: ort.InferenceSession, x_raw: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    inp_name = sess.get_inputs()[0].name
    out: list[np.ndarray] = []
    for i in range(0, len(x_raw), batch_size):
        xb = x_raw[i : i + batch_size].astype(np.float32)
        out.append(sess.run(None, {inp_name: xb})[0])
    return np.concatenate(out, axis=0).astype(np.float32)


def export_and_benchmark_onnx(cfg: dict[str, Any]) -> dict[str, Any]:
    """Export trained TrinetraPravaahPINN to ONNX FP32 & INT8, benchmark CPU latency, and check drift."""
    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    processed_dir = resolve_path(cfg, cfg["paths"]["cpcb_processed_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = models_dir / "trinetra_pinn_best.pt"
    model = load_saved_trinetra_pinn(ckpt_path)

    panel, _ = load_modeling_panel(str(processed_dir / "trinetra_hourly_2019_2025.parquet"), cfg)
    split = build_temporal_split(panel, cfg)
    prep = LeakFreePreprocessor.fit(split.train)
    x_test = prep.transform_raw(split.test)
    y_test = split.test[cfg["data"]["target_col"]].to_numpy(dtype=np.float32)

    opset = int(cfg["onnx"]["opset"])
    batch_size = int(cfg["onnx"]["batch_size"])
    warmup = int(cfg["onnx"]["warmup_runs"])
    runs = int(cfg["onnx"]["benchmark_runs"])
    grap_iv = float(cfg["physics"]["grap_iv_severe_pm25"])

    fp32_path = models_dir / "trinetra_pinn_fp32.onnx"
    int8_path = models_dir / "trinetra_pinn_int8.onnx"

    dummy = torch.from_numpy(x_test[:batch_size].astype(np.float32))
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        input_names=["features"],
        output_names=["pm25_pred"],
        dynamic_axes={"features": {0: "batch"}, "pm25_pred": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(fp32_path)))

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    fp32_sess = ort.InferenceSession(str(fp32_path), sess_opts, providers=["CPUExecutionProvider"])
    int8_sess = ort.InferenceSession(str(int8_path), sess_opts, providers=["CPUExecutionProvider"])

    # Accuracy & quantization drift verification
    yp_pt = predict_torch_batched(model, x_test)
    yp_fp32 = _ort_predict_batched(fp32_sess, x_test)
    yp_int8 = _ort_predict_batched(int8_sess, x_test)

    m_pt = evaluate_predictions(y_test, yp_pt, grap_iv_threshold=grap_iv)
    m_fp32 = evaluate_predictions(y_test, yp_fp32, grap_iv_threshold=grap_iv)
    m_int8 = evaluate_predictions(y_test, yp_int8, grap_iv_threshold=grap_iv)

    r2_drift = round(float(m_int8["r2"] - m_fp32["r2"]), 4)
    mae_drift = round(float(m_int8["mae"] - m_fp32["mae"]), 3)
    guardrail_passed = (
        abs(r2_drift) <= float(cfg["onnx"]["max_r2_drift"])
        and abs(mae_drift) <= float(cfg["onnx"]["max_mae_drift_ugm3"])
    )

    x_bench = x_test[:batch_size].astype(np.float32)
    x_bench_t = torch.from_numpy(x_bench)
    inp_name_fp32 = fp32_sess.get_inputs()[0].name
    inp_name_int8 = int8_sess.get_inputs()[0].name

    with torch.no_grad():
        lat_pt = _bench_fn(lambda _: model(x_bench_t), x_bench, warmup, runs)
    lat_fp32 = _bench_fn(lambda xb: fp32_sess.run(None, {inp_name_fp32: xb}), x_bench, warmup, runs)
    lat_int8 = _bench_fn(lambda xb: int8_sess.run(None, {inp_name_int8: xb}), x_bench, warmup, runs)

    summary = {
        "batch_size": batch_size,
        "opset": opset,
        "model_sizes_kb": {
            "pytorch_ckpt": round(ckpt_path.stat().st_size / 1024.0, 2),
            "onnx_fp32": round(fp32_path.stat().st_size / 1024.0, 2),
            "onnx_int8": round(int8_path.stat().st_size / 1024.0, 2),
        },
        "latency": {
            "pytorch_fp32": lat_pt,
            "onnx_fp32": lat_fp32,
            "onnx_int8": lat_int8,
            "fp32_speedup_vs_pytorch": round(lat_pt["p50_ms"] / max(lat_fp32["p50_ms"], 1e-6), 2),
            "int8_speedup_vs_pytorch": round(lat_pt["p50_ms"] / max(lat_int8["p50_ms"], 1e-6), 2),
        },
        "metrics": {
            "pytorch_fp32": m_pt,
            "onnx_fp32": m_fp32,
            "onnx_int8": m_int8,
        },
        "quantization_drift": {
            "r2_drift_int8_vs_fp32": r2_drift,
            "mae_drift_ugm3": mae_drift,
            "max_abs_fp32_vs_pytorch": round(float(np.max(np.abs(yp_fp32 - yp_pt))), 5),
            "guardrail_passed": guardrail_passed,
        },
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    out_path = reports_dir / "onnx_benchmark_summary.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary
