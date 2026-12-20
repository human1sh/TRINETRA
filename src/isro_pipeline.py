"""Consolidated End-to-End ISRO Pipeline (GEOSAR Alignment + Topic-15 Radiometric Normalization & Mosaicking).

Run:
    python -m src.isro_pipeline --data-dir data/isro_sample --out-dir outputs/isro --epochs 25
    python -m src.isro_pipeline --data-dir data/isro_bhoonidhi --out-dir outputs/isro_real --epochs 40
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .isro_data import (
    ISROScene,
    compute_common_grid,
    discover_isro_scenes,
    generate_synthetic_isro_dataset,
    read_on_grid,
    write_geotiff,
)
from .mosaic import (
    align_tile_to_reference,
    blend_mosaic_feather,
    blend_mosaic_hard,
    contrast_enhance_mosaic,
)
from .norm_unet import (
    IN_CHANNELS,
    RadNormUNet,
    RadiometricLoss,
    build_norm_input,
    compute_overlap_stats,
    infer_full_image,
)
from .radiometric import (
    histogram_match_overlap,
    pif_linear_regression,
    radiometric_metrics,
    seamline_jump,
)


def _latency_ms(onnx_path: str | Path, sample: np.ndarray, warmup: int = 3, runs: int = 20) -> tuple[float, float]:
    """Measure median and p90 ONNX Runtime CPU inference latency in milliseconds."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    x = sample[None, ...].astype(np.float32) if sample.ndim == 3 else sample.astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {inp_name: x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {inp_name: x})
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times)), float(np.percentile(times, 90))


def _model_size_mb(path: str | Path) -> float:
    p = Path(path)
    total = p.stat().st_size if p.exists() else 0
    sidecar = p.with_suffix(p.suffix + ".data")
    if sidecar.exists():
        total += sidecar.stat().st_size
    return round(total / (1024.0 * 1024.0), 4)


def _extract_patches(inp: np.ndarray, ref: np.ndarray, overlap: np.ndarray,
                     patch_size: int = 128, stride: int = 64, min_valid: float = 0.5):
    """Extract (inp_patch, ref_patch, mask_patch) tuples over overlapping regions."""
    _, h, w = inp.shape
    xs, ys, ms = [], [], []
    r_stops = list(range(0, max(1, h - patch_size + 1), stride))
    c_stops = list(range(0, max(1, w - patch_size + 1), stride))
    if r_stops[-1] != max(0, h - patch_size):
        r_stops.append(max(0, h - patch_size))
    if c_stops[-1] != max(0, w - patch_size):
        c_stops.append(max(0, w - patch_size))
    for r in r_stops:
        for c in c_stops:
            m = overlap[r:r + patch_size, c:c + patch_size]
            if m.shape != (patch_size, patch_size) or m.mean() < min_valid:
                continue
            xs.append(inp[:, r:r + patch_size, c:c + patch_size])
            ys.append(ref[:, r:r + patch_size, c:c + patch_size])
            ms.append(m.astype(np.float32)[None])
    return xs, ys, ms


def _export_shift_geopackage(shift_rows: list[dict], out_path: str) -> None:
    """Export pre-mosaic geometric alignment vectors to a GeoPackage."""
    if not shift_rows:
        return
    try:
        import geopandas as gpd
        from shapely.geometry import LineString
    except ImportError:
        return
    geoms = [
        LineString([(r["cx_m"], r["cy_m"]), (r["cx_m"] + r["dx_m"], r["cy_m"] + r["dy_m"])])
        for r in shift_rows
    ]
    gdf = gpd.GeoDataFrame(shift_rows, geometry=geoms, crs=shift_rows[0]["crs"])
    gdf.to_file(out_path, driver="GPKG")


def train_radnorm_unet(train_data: tuple[np.ndarray, np.ndarray, np.ndarray],
                       val_data: tuple[np.ndarray, np.ndarray, np.ndarray],
                       epochs: int = 25, batch_size: int = 8, lr: float = 1e-3,
                       seed: int = 0) -> tuple[RadNormUNet, list[dict]]:
    """Train RadNormUNet with CosineAnnealingLR and best-validation checkpointing."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tx, ty, tm = train_data
    vx, vy, vm = val_data

    # Simple flip/90-deg augmentation on training patches
    aug_x = np.concatenate([tx, tx[:, :, :, ::-1], tx[:, :, ::-1, :]], axis=0).copy()
    aug_y = np.concatenate([ty, ty[:, :, :, ::-1], ty[:, :, ::-1, :]], axis=0).copy()
    aug_m = np.concatenate([tm, tm[:, :, :, ::-1], tm[:, :, ::-1, :]], axis=0).copy()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(aug_x), torch.from_numpy(aug_y), torch.from_numpy(aug_m)),
        batch_size=min(batch_size, len(aug_x)), shuffle=True,
    )
    val_x = torch.from_numpy(vx).to(device)
    val_y = torch.from_numpy(vy).to(device)
    val_m = torch.from_numpy(vm).to(device)

    model = RadNormUNet(in_channels=IN_CHANNELS, out_channels=3, base_ch=24).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    crit = RadiometricLoss()

    best_val = float("inf")
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        tr_losses = []
        for bx, by, bm in train_loader:
            bx, by, bm = bx.to(device), by.to(device), bm.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by, bm)
            loss.backward()
            opt.step()
            tr_losses.append(float(loss.item()))
        sched.step()

        model.eval()
        with torch.no_grad():
            vl = float(crit(model(val_x), val_y, val_m).item())
        tr_mean = float(np.mean(tr_losses))
        history.append({"epoch": ep, "train_loss": round(tr_mean, 5), "val_loss": round(vl, 5)})
        if vl < best_val:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model.cpu().eval(), history


def benchmark_trained_onnx(model: RadNormUNet, calib_patches: list[np.ndarray],
                           test_x: np.ndarray, test_y: np.ndarray, test_m: np.ndarray,
                           out_dir: str) -> dict:
    """Export trained RadNormUNet to FP32 & static INT8 ONNX and measure latency + real PSNR/SSIM drift."""
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    os.makedirs(out_dir, exist_ok=True)
    fp32_path = os.path.join(out_dir, "radnorm_fp32.onnx")
    int8_path = os.path.join(out_dir, "radnorm_int8.onnx")

    patch_h, patch_w = calib_patches[0].shape[2], calib_patches[0].shape[3]
    dummy = torch.zeros(1, IN_CHANNELS, patch_h, patch_w, dtype=torch.float32)
    torch.onnx.export(
        model.cpu().eval(), dummy, fp32_path,
        input_names=["norm_input"], output_names=["normalized_rgb"],
        opset_version=18,
    )

    class _Reader(CalibrationDataReader):
        def __init__(self, arrays):
            self._it = iter([{"norm_input": a} for a in arrays])

        def get_next(self):
            return next(self._it, None)

    quantize_static(
        fp32_path, int8_path, _Reader(calib_patches),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )

    x0 = calib_patches[0]
    f_med, f_p90 = _latency_ms(fp32_path, x0, warmup=3, runs=20)
    i_med, i_p90 = _latency_ms(int8_path, x0, warmup=3, runs=20)

    sf = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
    sq = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])

    fp32_psnr, int8_psnr, fp32_ssim, int8_ssim, mae_drift = [], [], [], [], []
    for i in range(len(test_x)):
        inp = test_x[i:i + 1].astype(np.float32)
        ref = test_y[i]
        m = test_m[i, 0] > 0.5
        pf = np.clip(sf.run(None, {"norm_input": inp})[0][0], 0.0, 1.0)
        pq = np.clip(sq.run(None, {"norm_input": inp})[0][0], 0.0, 1.0)
        mf = radiometric_metrics(pf, ref, m)
        mq = radiometric_metrics(pq, ref, m)
        fp32_psnr.append(mf["psnr"])
        int8_psnr.append(mq["psnr"])
        fp32_ssim.append(mf["ssim"])
        int8_ssim.append(mq["ssim"])
        mae_drift.append(float(np.abs(pf[:, m] - pq[:, m]).mean()))

    bench = {
        "device": "CPU (ONNX Runtime CPUExecutionProvider), this machine only",
        "input_shape": list(x0.shape),
        "fp32_median_ms": round(f_med, 2),
        "fp32_p90_ms": round(f_p90, 2),
        "int8_median_ms": round(i_med, 2),
        "int8_p90_ms": round(i_p90, 2),
        "speedup_fp32_over_int8": round(f_med / max(i_med, 1e-6), 2),
        "fp32_size_mb": _model_size_mb(fp32_path),
        "int8_size_mb": _model_size_mb(int8_path),
        "fp32_test_psnr_db": round(float(np.mean(fp32_psnr)), 2),
        "int8_test_psnr_db": round(float(np.mean(int8_psnr)), 2),
        "psnr_drop_db": round(float(np.mean(fp32_psnr) - np.mean(int8_psnr)), 3),
        "fp32_test_ssim": round(float(np.mean(fp32_ssim)), 4),
        "int8_test_ssim": round(float(np.mean(int8_ssim)), 4),
        "mean_abs_pixel_drift": round(float(np.mean(mae_drift)), 5),
        "n_calibration_patches": len(calib_patches),
    }
    with open(os.path.join(out_dir, "benchmark_isro.json"), "w", encoding="utf-8") as f:
        json.dump(bench, f, indent=2)
    return bench


def _save_mosaic_figure(raw_mosaic: np.ndarray, pif_mosaic: np.ndarray, dl_mosaic: np.ndarray,
                        title: str, out_png: str) -> None:
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
    panels = [
        ("Raw Unnormalized Mosaic (Hard Seam)", raw_mosaic),
        ("PIF Linear Baseline (Feathered)", pif_mosaic),
        ("Hybrid PIF + RadNormUNet (Seamless)", dl_mosaic),
    ]
    for ax, (label, img) in zip(axes, panels):
        rgb = np.clip(np.transpose(img[:3], (1, 2, 0)), 0.0, 1.0)
        ax.imshow(rgb)
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def run_isro_pipeline(data_dir: str = "data/isro_sample", out_dir: str = "outputs/isro",
                      fig_dir: str = "results/isro", epochs: int = 25,
                      patch_size: int = 128, target_gsd: float = 23.5,
                      auto_generate: bool = True) -> dict:
    """Execute the full consolidated ISRO pipeline end-to-end."""
    t_start = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    if auto_generate and not (Path(data_dir) / "manifest.json").exists() and not list(Path(data_dir).glob("**/*.tif")):
        print(f"[ISRO] Generating synthetic multi-temporal/multi-resolution ISRO dataset at {data_dir} ...")
        generate_synthetic_isro_dataset(data_dir)

    scenes = discover_isro_scenes(data_dir)
    if not scenes:
        raise RuntimeError(f"No ISRO scenes found in {data_dir}")

    by_region: dict[str, list[ISROScene]] = defaultdict(list)
    for sc in scenes:
        by_region[sc.region].append(sc)

    # Stage 1 & 2: Common-grid ingestion + pre-mosaic geometric registration
    shift_rows = []
    aligned_pairs = []  # optical pairs for radiometric normalization

    for region, r_scenes in sorted(by_region.items()):
        refs = [s for s in r_scenes if s.role == "reference" and s.modality == "optical"]
        if not refs:
            refs = [s for s in r_scenes if s.modality == "optical"][:1]
        ref_sc = refs[0]
        tgts = [s for s in r_scenes if s.scene_id != ref_sc.scene_id]

        crs, transform, h, w = compute_common_grid([s.path for s in r_scenes], target_gsd=target_gsd)
        ref_arr, ref_mask = read_on_grid(ref_sc.path, crs, transform, h, w, bands=3, is_sar=False)
        cx_m = transform.c + (w / 2.0) * transform.a
        cy_m = transform.f + (h / 2.0) * transform.e

        for tgt_sc in tgts:
            is_sar = tgt_sc.modality == "sar"
            tgt_arr, tgt_mask = read_on_grid(tgt_sc.path, crs, transform, h, w, bands=1 if is_sar else 3, is_sar=is_sar)
            warped, warped_mask, info = align_tile_to_reference(
                ref_arr, ref_mask, tgt_arr, tgt_mask, tgt_is_sar=is_sar, max_shift_px=24,
            )
            shift_rows.append({
                "region": region,
                "split": tgt_sc.split,
                "ref_scene": ref_sc.scene_id,
                "tgt_scene": tgt_sc.scene_id,
                "sensor": tgt_sc.sensor,
                "modality": tgt_sc.modality,
                "gsd_m": tgt_sc.gsd_m,
                "season": tgt_sc.season,
                "dx_px": info["dx_px"],
                "dy_px": info["dy_px"],
                "dx_m": round(info["dx_px"] * target_gsd, 2),
                "dy_m": round(info["dy_px"] * target_gsd, 2),
                "shift_m": round(info["shift_px"] * target_gsd, 2),
                "ncc": info["ncc"],
                "psr": info["psr"],
                "success": info["success"],
                "cx_m": cx_m,
                "cy_m": cy_m,
                "crs": crs.to_string(),
            })

            if not is_sar:
                overlap = ref_mask & warped_mask
                ref_mean, ref_std = compute_overlap_stats(ref_arr, overlap)
                src_mean, src_std = compute_overlap_stats(warped, overlap)
                pif_arr = pif_linear_regression(warped, ref_arr, overlap, warped_mask)
                meta_vec = tgt_sc.meta_vector(ref_sc)
                inp = build_norm_input(pif_arr, ref_mean, ref_std, src_mean, src_std, meta_vec, raw_src=warped)
                aligned_pairs.append({
                    "region": region,
                    "split": tgt_sc.split,
                    "ref_scene": ref_sc,
                    "tgt_scene": tgt_sc,
                    "crs": crs,
                    "transform": transform,
                    "ref_arr": ref_arr,
                    "ref_mask": ref_mask,
                    "tgt_arr": warped,
                    "tgt_mask": warped_mask,
                    "pif_arr": pif_arr,
                    "overlap": overlap,
                    "inp": inp,
                })

    shifts_df = pd.DataFrame(shift_rows)
    shifts_df.to_csv(os.path.join(out_dir, "registration_shifts.csv"), index=False)
    _export_shift_geopackage(shift_rows, os.path.join(out_dir, "displacements.gpkg"))

    # Stage 3: Patch extraction & Train/Val/Test split by region (unseen cross-validation)
    split_buckets = {"train": ([], [], []), "val": ([], [], []), "test": ([], [], [])}
    for pair in aligned_pairs:
        sp = pair["split"] if pair["split"] in split_buckets else "train"
        px, py, pm = _extract_patches(pair["inp"], pair["ref_arr"], pair["overlap"], patch_size=patch_size, stride=patch_size // 2)
        split_buckets[sp][0].extend(px)
        split_buckets[sp][1].extend(py)
        split_buckets[sp][2].extend(pm)

    # Graceful fallback if user only provided train scenes
    if not split_buckets["val"][0]:
        split_buckets["val"] = split_buckets["train"]
    if not split_buckets["test"][0]:
        split_buckets["test"] = split_buckets["val"]

    train_data = tuple(np.stack(arr) for arr in split_buckets["train"])
    val_data = tuple(np.stack(arr) for arr in split_buckets["val"])
    test_data = tuple(np.stack(arr) for arr in split_buckets["test"])

    print(f"[ISRO] Training RadNormUNet on {len(train_data[0])} train patches, {len(val_data[0])} val patches ...")
    model, history = train_radnorm_unet(train_data, val_data, epochs=epochs)
    torch.save(model.state_dict(), os.path.join(out_dir, "radnorm_unet.pt"))
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "training_history.csv"), index=False)

    # Stage 4: Evaluation across all methods + Seamless Mosaic Creation on held-out test (and val) pairs
    eval_pairs = [p for p in aligned_pairs if p["split"] == "test"] or aligned_pairs[-2:]
    metric_rows = []
    saved_examples = {}

    for pair in eval_pairs:
        ref, ref_m = pair["ref_arr"], pair["ref_mask"]
        tgt, tgt_m = pair["tgt_arr"], pair["tgt_mask"]
        ov = pair["overlap"]
        sc = pair["tgt_scene"]

        preds = {
            "identity": tgt,
            "histogram_match": histogram_match_overlap(tgt, ref, ov, tgt_m),
            "pif_regression": pair["pif_arr"],
            "hybrid_pif_unet": infer_full_image(model, pair["inp"]),
        }

        mosaics_hard = {}
        mosaics_feath = {}
        for name, pred in preds.items():
            m = radiometric_metrics(pred, ref, ov)
            mh, vh, seam_h = blend_mosaic_hard(ref, ref_m, pred, tgt_m)
            mf, vf, seam_f = blend_mosaic_feather(ref, ref_m, pred, tgt_m)
            mosaics_hard[name] = mh
            mosaics_feath[name] = mf
            metric_rows.append({
                "region": pair["region"],
                "scene_id": sc.scene_id,
                "sensor": sc.sensor,
                "gsd_m": sc.gsd_m,
                "season": sc.season,
                "method": name,
                **m,
                "hard_seam_jump": seamline_jump(mh, seam_h),
                "feathered_seam_jump": seamline_jump(mf, seam_f),
            })

        # Save contrast-enhanced seamless mosaic GeoTIFF + comparison figure
        dl_mosaic_enh = contrast_enhance_mosaic(mosaics_feath["hybrid_pif_unet"], ref_m | tgt_m)
        tif_out = os.path.join(out_dir, f"mosaic_{sc.scene_id}.tif")
        write_geotiff(tif_out, dl_mosaic_enh, pair["crs"], pair["transform"], nodata=0.0, as_uint8=True)

        png_out = os.path.join(fig_dir, f"mosaic_compare_{sc.scene_id}.png")
        _save_mosaic_figure(
            mosaics_hard["identity"],
            mosaics_feath["pif_regression"],
            mosaics_feath["hybrid_pif_unet"],
            f"{pair['region']} | {sc.sensor} ({sc.gsd_m} m, {sc.season}) -> LISS-III Reference",
            png_out,
        )
        saved_examples[f"{sc.scene_id}__raw"] = (np.clip(mosaics_hard["identity"], 0, 1) * 255).astype(np.uint8)
        saved_examples[f"{sc.scene_id}__pif"] = (np.clip(mosaics_feath["pif_regression"], 0, 1) * 255).astype(np.uint8)
        saved_examples[f"{sc.scene_id}__dl"] = (np.clip(mosaics_feath["hybrid_pif_unet"], 0, 1) * 255).astype(np.uint8)

    per_scene_df = pd.DataFrame(metric_rows)
    per_scene_df.to_csv(os.path.join(out_dir, "radiometric_per_scene.csv"), index=False)
    summary_df = (
        per_scene_df.groupby("method", as_index=False)[
            ["rmse", "mae", "psnr", "ssim", "sam_deg", "hist_emd", "hard_seam_jump", "feathered_seam_jump"]
        ]
        .mean()
        .sort_values("rmse")
    )
    summary_df.to_csv(os.path.join(out_dir, "radiometric_summary.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, "mosaic_examples.npz"), **saved_examples)

    # Stage 5: ONNX FP32 vs INT8 Benchmark on the TRAINED RadNormUNet
    calib_patches = [train_data[0][i:i + 1].astype(np.float32) for i in range(min(16, len(train_data[0])))]
    bench = benchmark_trained_onnx(model, calib_patches, test_data[0], test_data[1], test_data[2], out_dir)

    elapsed = round(time.perf_counter() - t_start, 2)
    print(f"\n[ISRO] Completed end-to-end pipeline in {elapsed}s")
    print("\n=== Pre-Mosaic Geometric Alignment (Optical + EOS-04 SAR) ===")
    print(shifts_df[["region", "sensor", "modality", "shift_m", "ncc", "success"]].to_string(index=False))
    print("\n=== Held-Out Test Radiometric Normalization Summary ===")
    print(summary_df.to_string(index=False))
    print("\n=== Trained RadNormUNet ONNX FP32 vs INT8 Benchmark ===")
    print(json.dumps(bench, indent=2))
    return {"summary": summary_df, "shifts": shifts_df, "benchmark": bench}


def main() -> None:
    ap = argparse.ArgumentParser(description="Consolidated ISRO EO Pipeline (Co-Registration + Radiometric Normalization + Seamless Mosaic + INT8 Edge Benchmark)")
    ap.add_argument("--data-dir", default="data/isro_sample", help="ISRO dataset directory (Bhoonidhi manifest or auto-generated sample)")
    ap.add_argument("--out-dir", default="outputs/isro")
    ap.add_argument("--fig-dir", default="results/isro")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patch-size", type=int, default=128)
    ap.add_argument("--target-gsd", type=float, default=23.5, help="Common mosaic grid GSD in metres (default: LISS-III 23.5 m)")
    ap.add_argument("--generate-only", action="store_true", help="Only generate synthetic ISRO dataset and exit")
    args = ap.parse_args()

    if args.generate_only:
        generate_synthetic_isro_dataset(args.data_dir)
        print(f"Generated synthetic ISRO dataset in {args.data_dir}")
        return

    run_isro_pipeline(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        fig_dir=args.fig_dir,
        epochs=args.epochs,
        patch_size=args.patch_size,
        target_gsd=args.target_gsd,
    )


if __name__ == "__main__":
    main()
