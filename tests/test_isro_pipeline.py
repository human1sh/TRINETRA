"""Unit and integration tests for the Consolidated ISRO EO Pipeline."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from src.isro_data import (
    compute_common_grid,
    discover_isro_scenes,
    generate_synthetic_isro_dataset,
    parse_band_meta,
    read_on_grid,
)
from src.isro_pipeline import run_isro_pipeline
from src.mosaic import align_tile_to_reference, blend_mosaic_feather, blend_mosaic_hard
from src.norm_unet import (
    IN_CHANNELS,
    RadNormUNet,
    RadiometricLoss,
    build_norm_input,
    compute_overlap_stats,
    infer_full_image,
)
from src.radiometric import (
    histogram_match_overlap,
    pif_linear_regression,
    radiometric_metrics,
    seamline_jump,
)


def test_parse_band_meta(tmp_path: Path):
    meta_file = tmp_path / "BAND_META.txt"
    meta_file.write_text(
        "SatID=RESOURCESAT-2A\nSensor=LISS-III\nDateOfPass=15-FEB-2024\nSunElevationAtCenter=52.4\n",
        encoding="utf-8",
    )
    m = parse_band_meta(meta_file)
    assert m["acquisition_date"] == "2024-02-15"
    assert abs(m["sun_elevation_deg"] - 52.4) < 1e-6
    assert m["sensor"] == "LISSIII"


def test_synthetic_isro_generation_and_resampling(tmp_path: Path):
    scenes = generate_synthetic_isro_dataset(tmp_path / "isro", seed=7, grid_size=128)
    assert len(scenes) >= 10
    sensors = {s.sensor for s in scenes}
    assert {"LISS3", "LISS4", "AWIFS", "EOS04"}.issubset(sensors)

    # Verify multi-resolution resampling onto a common UTM grid
    reg_scenes = [s for s in scenes if s.region == "godavari_delta"]
    crs, transform, h, w = compute_common_grid([s.path for s in reg_scenes], target_gsd=23.5)
    assert crs.to_epsg() == 32643
    ref = [s for s in reg_scenes if s.role == "reference"][0]
    tgt = [s for s in reg_scenes if s.sensor == "AWIFS"][0]
    arr_r, m_r = read_on_grid(ref.path, crs, transform, h, w, bands=3)
    arr_t, m_t = read_on_grid(tgt.path, crs, transform, h, w, bands=3)
    assert arr_r.shape == arr_t.shape == (3, h, w)
    assert (m_r & m_t).sum() > 1000


def test_radiometric_baselines_reduce_error():
    rng = np.random.default_rng(0)
    ref = rng.uniform(0.15, 0.75, size=(3, 96, 96)).astype(np.float32)
    # Apply linear gain + bias shift
    src = np.clip(ref * 0.75 + 0.14, 0.0, 1.0).astype(np.float32)
    mask = np.ones((96, 96), dtype=bool)

    m_raw = radiometric_metrics(src, ref, mask)
    pif = pif_linear_regression(src, ref, mask)
    hm = histogram_match_overlap(src, ref, mask)
    m_pif = radiometric_metrics(pif, ref, mask)
    m_hm = radiometric_metrics(hm, ref, mask)

    assert m_pif["rmse"] < m_raw["rmse"] * 0.1
    assert m_hm["rmse"] < m_raw["rmse"] * 0.2
    assert m_pif["psnr"] > m_raw["psnr"] + 15.0


def test_radnorm_unet_forward_loss_and_padding():
    model = RadNormUNet(in_channels=IN_CHANNELS, out_channels=3, base_ch=16)
    src = np.random.rand(3, 66, 70).astype(np.float32)
    rm, rs = compute_overlap_stats(src, np.ones((66, 70), bool))
    inp = build_norm_input(src, rm, rs, rm, rs, np.array([0.5, -0.5, 0.8, 0.0], dtype=np.float32))
    out = infer_full_image(model, inp)
    assert out.shape == (3, 66, 70)
    assert out.min() >= 0.0 and out.max() <= 1.0

    # Zero-initialized residual head means initial output == src
    assert np.allclose(out, src, atol=1e-5)

    crit = RadiometricLoss()
    x = torch.rand(2, IN_CHANNELS, 64, 64)
    y = torch.rand(2, 3, 64, 64)
    m = torch.ones(2, 1, 64, 64)
    loss = crit(model(x), y, m)
    loss.backward()
    assert torch.isfinite(loss)


def test_pre_mosaic_alignment_and_blending():
    yy, xx = np.mgrid[0:128, 0:160].astype(np.float32)
    canvas = np.stack([
        0.5 + 0.3 * np.sin(xx / 8.0) * np.cos(yy / 9.0),
        0.4 + 0.3 * np.cos(xx / 11.0) * np.sin(yy / 7.0),
        0.3 + 0.2 * np.sin((xx + yy) / 10.0),
    ]).astype(np.float32)
    ref = np.zeros((3, 128, 160), dtype=np.float32)
    tgt = np.zeros((3, 128, 160), dtype=np.float32)
    ref[:, :, :110] = canvas[:, :, :110]
    ref_m = np.zeros((128, 160), bool)
    ref_m[:, :110] = True

    # Target shifted by +3 px in x
    tgt[:, :, 53:160] = canvas[:, :, 50:157]
    tgt_m = np.zeros((128, 160), bool)
    tgt_m[:, 53:160] = True

    warped, w_mask, info = align_tile_to_reference(ref, ref_m, tgt, tgt_m, max_shift_px=12)
    assert info["success"]
    assert abs(info["dx_px"] - (-3.0)) < 1.5

    mh, vh, sh = blend_mosaic_hard(ref, ref_m, warped, w_mask)
    mf, vf, sf = blend_mosaic_feather(ref, ref_m, warped, w_mask)
    assert vh[:, :-4].all() and vf[:, :-4].all()
    assert seamline_jump(mf, sf) <= seamline_jump(mh, sh) + 1e-3


def test_end_to_end_isro_pipeline_smoke(tmp_path: Path):
    data_dir = tmp_path / "isro_data"
    out_dir = tmp_path / "out"
    fig_dir = tmp_path / "figs"
    generate_synthetic_isro_dataset(data_dir, seed=11, grid_size=128)
    res = run_isro_pipeline(
        data_dir=str(data_dir),
        out_dir=str(out_dir),
        fig_dir=str(fig_dir),
        epochs=3,
        patch_size=64,
        auto_generate=False,
    )
    assert os.path.exists(out_dir / "radiometric_summary.csv")
    assert os.path.exists(out_dir / "registration_shifts.csv")
    assert os.path.exists(out_dir / "benchmark_isro.json")
    assert os.path.exists(out_dir / "radnorm_fp32.onnx")
    assert os.path.exists(out_dir / "radnorm_int8.onnx")
    assert "hybrid_pif_unet" in set(res["summary"]["method"])
