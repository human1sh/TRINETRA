"""Generate publication-ready TRINETRA diagnostic figures from JSON reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.trinetra_config import resolve_path


def generate_trinetra_figures(cfg: dict[str, Any]) -> list[str]:
    """Generate benchmark, upwind burning attribution, and ONNX edge deployment figures."""
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    figs_dir = resolve_path(cfg, cfg["paths"]["figures_dir"])
    figs_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    bench_path = reports_dir / "benchmark_summary.json"
    if bench_path.exists():
        with bench_path.open("r", encoding="utf-8") as fh:
            bench = json.load(fh)
        generated.append(str(_plot_benchmark(bench, figs_dir / "01_benchmark_accuracy_vs_physics.png")))

    attr_path = reports_dir / "attribution_summary.json"
    if attr_path.exists():
        with attr_path.open("r", encoding="utf-8") as fh:
            attr = json.load(fh)
        generated.append(str(_plot_attribution(attr, figs_dir / "02_burning_attribution_by_city.png")))

    onnx_path = reports_dir / "onnx_benchmark_summary.json"
    if onnx_path.exists():
        with onnx_path.open("r", encoding="utf-8") as fh:
            onnx_rep = json.load(fh)
        generated.append(str(_plot_onnx(onnx_rep, figs_dir / "03_onnx_edge_deployment.png")))

    return generated


def _plot_benchmark(bench: dict[str, Any], out_path: Path) -> Path:
    models = list(bench["temporal_ood"]["models"].keys())
    x = np.arange(len(models))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for split_idx, (split_key, label, color) in enumerate(
        [("temporal_ood", "Temporal OOD (2025)", "#1f77b4"), ("spatial_heldout", "Spatial Held-Out", "#ff7f0e")]
    ):
        offset = (split_idx - 0.5) * width
        r2s = [bench[split_key]["models"][m]["r2_mean"] for m in models]
        r2_err = [bench[split_key]["models"][m]["r2_std"] for m in models]
        monos = [bench[split_key]["models"][m]["wind_mono_violation_pct_mean"] for m in models]

        axes[0].bar(x + offset, r2s, width, yerr=r2_err, label=label, color=color, alpha=0.88, capsize=3)
        axes[1].bar(x + offset, monos, width, label=label, color=color, alpha=0.88)

    axes[0].set_title("Predictive Accuracy (R² ↑)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=20, ha="right", fontsize=9)
    axes[0].set_ylabel("R²")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Wind-Dilution Physics Violations (% ↓)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=20, ha="right", fontsize=9)
    axes[1].set_ylabel("Violations (%)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()

    fig.suptitle("TRINETRA Space-to-Ground PINN vs. ML Baselines (Real 2019–2025 CPCB + 4-Wavelength Prior)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _plot_attribution(attr: dict[str, Any], out_path: Path) -> Path:
    clusters = sorted(attr["clusters"].keys())
    seasons = ["annual", "kharif_parali_oct_nov", "rabi_stubble_apr_may"]
    season_labels = ["Annual 2025", "Oct–Nov (Kharif Parali)", "Apr–May (Rabi Stubble)"]
    colors = ["#4c78a8", "#e45756", "#f58518"]

    x = np.arange(len(clusters))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for i, (s_key, s_lbl, col) in enumerate(zip(seasons, season_labels, colors)):
        obs_vals = [attr["clusters"][c]["seasons"].get(s_key, {}).get("observed_pm25_ugm3", 0.0) for c in clusters]
        burn_vals = [attr["clusters"][c]["seasons"].get(s_key, {}).get("upwind_burning_phys_ugm3", 0.0) for c in clusters]
        offset = (i - 1) * width
        axes[0].bar(x + offset, obs_vals, width, label=s_lbl, color=col, alpha=0.88)
        axes[1].bar(x + offset, burn_vals, width, label=s_lbl, color=col, alpha=0.88)

    axes[0].axhline(40.0, color="green", linestyle="--", linewidth=1.2, label="NAAQS Annual (40 µg/m³)")
    axes[0].set_title("Observed 2025 PM2.5 by Season")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(clusters)
    axes[0].set_ylabel("PM2.5 (µg/m³)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Upwind Satellite-Attributed Burning ΔPM2.5")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(clusters)
    axes[1].set_ylabel("Attributed ΔPM2.5 (µg/m³)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("TRINETRA 2025 Counterfactual Burning Attribution (Delhi-NCR vs. Nagpur vs. Chennai Control)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _plot_onnx(onnx_rep: dict[str, Any], out_path: Path) -> Path:
    runtimes = ["PyTorch FP32", "ONNX FP32", "ONNX INT8"]
    lats = [
        onnx_rep["latency"]["pytorch_fp32"]["p50_ms"],
        onnx_rep["latency"]["onnx_fp32"]["p50_ms"],
        onnx_rep["latency"]["onnx_int8"]["p50_ms"],
    ]
    sizes = [
        onnx_rep["model_sizes_kb"]["pytorch_ckpt"],
        onnx_rep["model_sizes_kb"]["onnx_fp32"],
        onnx_rep["model_sizes_kb"]["onnx_int8"],
    ]
    colors = ["#7f7f7f", "#1f77b4", "#2ca02c"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].bar(runtimes, lats, color=colors, alpha=0.9)
    axes[0].set_title(f"CPU p50 Latency (batch={onnx_rep['batch_size']})")
    axes[0].set_ylabel("Latency (ms ↓)")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(runtimes, sizes, color=colors, alpha=0.9)
    axes[1].set_title("Artifact Size (KB ↓)")
    axes[1].set_ylabel("Size (KB)")
    axes[1].grid(axis="y", alpha=0.3)

    drift = onnx_rep["quantization_drift"]
    status = "PASS" if drift["guardrail_passed"] else "FAIL"
    fig.suptitle(
        f"TRINETRA Edge Deployment — ONNX INT8 Guardrail: {status} (ΔR²={drift['r2_drift_int8_vs_fp32']:+.4f}, ΔMAE={drift['mae_drift_ugm3']:+.3f} µg/m³)",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
