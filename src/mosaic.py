"""Pre-mosaic geometric alignment (reusing GEOSAR's CrossModalRegistrar) and seamless mosaicking.

Combines:
  1. Oriented-gradient masked NCC alignment of optical-optical and EOS-04 SAR-optical tiles
     before radiometric normalization so seamlines don't exhibit geometric doubling.
  2. Distance-transform feathered blending & multi-band Laplacian pyramid blending.
  3. Contrast enhancement (percentile stretch) for Bhuvan-style seamless mosaic visualization.
"""
from __future__ import annotations

import cv2
import numpy as np

from .registration import CrossModalRegistrar, prep_optical, prep_sar


def align_tile_to_reference(ref: np.ndarray, ref_mask: np.ndarray,
                            tgt: np.ndarray, tgt_mask: np.ndarray,
                            tgt_is_sar: bool = False,
                            max_shift_px: int = 32,
                            sigma: float = 2.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Align `tgt` (C,H,W) onto `ref` (C,H,W) using oriented-gradient masked NCC.

    Returns (aligned_tgt, aligned_tgt_mask, info_dict).
    """
    ref_u8 = prep_optical(ref * 255.0)
    tgt_u8 = prep_sar(tgt[0] * 255.0, log_scale=False) if tgt_is_sar else prep_optical(tgt * 255.0)
    reg = CrossModalRegistrar(method="oriented_ncc", sigma=sigma, max_shift_px=max_shift_px)
    res = reg.register(ref_u8, tgt_u8, mask_opt=ref_mask, mask_sar=tgt_mask)

    h, w = ref.shape[1], ref.shape[2]
    M = res.M.astype(np.float32)
    warped = np.stack([
        cv2.warpAffine(tgt[b].astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        for b in range(tgt.shape[0])
    ])
    warped_mask = cv2.warpAffine(
        tgt_mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    ).astype(bool)

    dx_px = float(M[0, 2])
    dy_px = float(M[1, 2])
    info = {
        "dx_px": round(dx_px, 3),
        "dy_px": round(dy_px, 3),
        "shift_px": round(float(np.hypot(dx_px, dy_px)), 3),
        "ncc": round(float(res.extra.get("ncc", 0.0)), 4),
        "psr": round(float(res.extra.get("psr", 0.0)), 3),
        "success": bool(res.success),
    }
    return warped, warped_mask, info


def compute_feather_weights(mask_a: np.ndarray, mask_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth distance-transform blending weights (w_a, w_b) and a 3px seamline mask."""
    da = cv2.distanceTransform(mask_a.astype(np.uint8), cv2.DIST_L2, 5)
    db = cv2.distanceTransform(mask_b.astype(np.uint8), cv2.DIST_L2, 5)
    denom = da + db
    w_a = np.where(denom > 1e-6, da / np.maximum(denom, 1e-6), 0.0).astype(np.float32)
    w_b = np.where(denom > 1e-6, db / np.maximum(denom, 1e-6), 0.0).astype(np.float32)

    # Seamline = pixels in the overlap where distance to A and B are nearly equal
    overlap = mask_a & mask_b
    seam = overlap & (np.abs(w_a - 0.5) < 0.06)
    return w_a, w_b, seam


def blend_mosaic_feather(ref: np.ndarray, ref_mask: np.ndarray,
                         tgt: np.ndarray, tgt_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a feathered seamless mosaic from two overlapping (C,H,W) tiles."""
    w_a, w_b, seam = compute_feather_weights(ref_mask, tgt_mask)
    mosaic = ref * w_a[None] + tgt * w_b[None]
    valid = ref_mask | tgt_mask
    mosaic[:, ~valid] = 0.0
    return np.clip(mosaic, 0.0, 1.0).astype(np.float32), valid, seam


def blend_mosaic_hard(ref: np.ndarray, ref_mask: np.ndarray,
                      tgt: np.ndarray, tgt_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hard cutline mosaic (reference where closer, target where closer) — makes radiometric seams obvious."""
    w_a, _, seam = compute_feather_weights(ref_mask, tgt_mask)
    choose_ref = (w_a >= 0.5) & ref_mask | (ref_mask & ~tgt_mask)
    mosaic = np.where(choose_ref[None], ref, tgt)
    valid = ref_mask | tgt_mask
    mosaic[:, ~valid] = 0.0
    return np.clip(mosaic, 0.0, 1.0).astype(np.float32), valid, seam


def contrast_enhance_mosaic(mosaic: np.ndarray, valid_mask: np.ndarray,
                            p_lo: float = 1.5, p_hi: float = 98.5) -> np.ndarray:
    """Global Bhuvan-style contrast enhancement using valid mosaic pixels."""
    out = mosaic.copy().astype(np.float32)
    if valid_mask.sum() < 32:
        return out
    for b in range(out.shape[0]):
        lo, hi = np.percentile(out[b][valid_mask], [p_lo, p_hi])
        if hi - lo > 1e-6:
            out[b] = np.clip((out[b] - lo) / (hi - lo), 0.0, 1.0)
    out[:, ~valid_mask] = 0.0
    return out
