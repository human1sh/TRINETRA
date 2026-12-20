"""Classical radiometric normalization baselines and remote-sensing evaluation metrics.

Baselines (fit ONLY on overlapping valid pixels between target and reference):
  - identity         : raw unnormalized target tile
  - histogram_match  : per-band empirical CDF / quantile matching
  - pif_regression   : Pseudo-Invariant Features (PIF) robust linear regression (Canty/Schott style)

Metrics (evaluated on valid overlap pixels and mosaic seamlines):
  - RMSE, MAE, PSNR
  - SSIM (windowed structural similarity)
  - SAM  (Spectral Angle Mapper, degrees — standard EO spectral fidelity metric)
  - Hist-EMD (1D Wasserstein distance between band distributions)
  - Seam-Jump (mean absolute gradient discontinuity across mosaic seamline)
"""
from __future__ import annotations

import cv2
import numpy as np


# ----------------------------------------------------------------------------- classical baselines
def histogram_match_overlap(src: np.ndarray, ref: np.ndarray, overlap_mask: np.ndarray,
                            src_mask: np.ndarray | None = None) -> np.ndarray:
    """Match each band's empirical CDF of `src` to `ref` using overlapping pixels."""
    out = src.copy().astype(np.float32)
    valid_src = np.ones(src.shape[1:], bool) if src_mask is None else src_mask
    if overlap_mask.sum() < 32:
        return out
    q = np.linspace(0.0, 1.0, 256)
    for b in range(src.shape[0]):
        s_ov = src[b][overlap_mask]
        r_ov = ref[b][overlap_mask]
        s_q = np.quantile(s_ov, q)
        r_q = np.quantile(r_ov, q)
        # Ensure strictly non-decreasing knots for interpolation
        s_q_unique, idx = np.unique(s_q, return_index=True)
        r_q_unique = r_q[idx]
        if len(s_q_unique) < 2:
            continue
        mapped = np.interp(src[b][valid_src], s_q_unique, r_q_unique)
        out[b][valid_src] = np.clip(mapped, 0.0, 1.0)
    return out


def pif_linear_regression(src: np.ndarray, ref: np.ndarray, overlap_mask: np.ndarray,
                          src_mask: np.ndarray | None = None, n_iters: int = 3,
                          mad_thresh: float = 2.0) -> np.ndarray:
    """Pseudo-Invariant Features (PIF) iterative robust linear normalization.

    Iteratively rejects seasonal/changed pixels (high absolute residual in MAD units)
    and fits per-band linear gain + offset on pseudo-invariant pixels.
    """
    out = src.copy().astype(np.float32)
    valid_src = np.ones(src.shape[1:], bool) if src_mask is None else src_mask
    if overlap_mask.sum() < 32:
        return out

    # Start with all overlap pixels as PIF candidates
    ys, xs = np.where(overlap_mask)
    s_mat = src[:, ys, xs]  # (C, N)
    r_mat = ref[:, ys, xs]  # (C, N)
    inliers = np.ones(len(ys), dtype=bool)

    gains = np.ones(src.shape[0], dtype=np.float32)
    biases = np.zeros(src.shape[0], dtype=np.float32)

    for _ in range(n_iters):
        if inliers.sum() < 24:
            break
        residuals = np.zeros(len(ys), dtype=np.float32)
        for b in range(src.shape[0]):
            x = s_mat[b, inliers]
            y = r_mat[b, inliers]
            xm, ym = x.mean(), y.mean()
            var = float(np.mean((x - xm) ** 2))
            g = float(np.mean((x - xm) * (y - ym)) / (var + 1e-8))
            g = float(np.clip(g, 0.25, 4.0))
            o = float(ym - g * xm)
            gains[b], biases[b] = g, o
            residuals += np.abs(r_mat[b] - (g * s_mat[b] + o))
        med = float(np.median(residuals[inliers]))
        mad = float(np.median(np.abs(residuals[inliers] - med))) + 1e-6
        new_inliers = residuals <= (med + mad_thresh * 1.4826 * mad)
        if new_inliers.sum() < 24:
            break
        inliers = new_inliers

    for b in range(src.shape[0]):
        out[b][valid_src] = np.clip(gains[b] * src[b][valid_src] + biases[b], 0.0, 1.0)
    return out


# ----------------------------------------------------------------------------- evaluation metrics
def _ssim_2d(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    mu_a = cv2.GaussianBlur(a32, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b32, (11, 11), 1.5)
    sig_a2 = np.maximum(cv2.GaussianBlur(a32 * a32, (11, 11), 1.5) - mu_a * mu_a, 0.0)
    sig_b2 = np.maximum(cv2.GaussianBlur(b32 * b32, (11, 11), 1.5) - mu_b * mu_b, 0.0)
    sig_ab = cv2.GaussianBlur(a32 * b32, (11, 11), 1.5) - mu_a * mu_b
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (sig_a2 + sig_b2 + c2))
    # Erode mask slightly so boundary blur doesn't bias SSIM
    m = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if m.sum() < 16:
        m = mask
    return float(np.mean(ssim_map[m]))


def spectral_angle_deg(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> float:
    """Mean Spectral Angle Mapper (SAM) in degrees over valid pixels (lower is better)."""
    p = pred[:, mask].astype(np.float64)
    r = ref[:, mask].astype(np.float64)
    dot = np.sum(p * r, axis=0)
    denom = np.linalg.norm(p, axis=0) * np.linalg.norm(r, axis=0) + 1e-12
    cos_ang = np.clip(dot / denom, -1.0, 1.0)
    return float(np.degrees(np.mean(np.arccos(cos_ang))))


def histogram_emd(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray, bins: int = 64) -> float:
    """Mean per-band 1D Wasserstein / Earth Mover's Distance between histograms in [0, 1]."""
    emds = []
    for b in range(pred.shape[0]):
        hp, _ = np.histogram(pred[b][mask], bins=bins, range=(0.0, 1.0), density=False)
        hr, _ = np.histogram(ref[b][mask], bins=bins, range=(0.0, 1.0), density=False)
        cp = np.cumsum(hp) / max(hp.sum(), 1)
        cr = np.cumsum(hr) / max(hr.sum(), 1)
        emds.append(float(np.mean(np.abs(cp - cr))))
    return float(np.mean(emds))


def radiometric_metrics(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Compute full suite of quantitative radiometric consistency metrics on valid overlap pixels."""
    if mask.sum() < 16:
        return {"rmse": np.nan, "mae": np.nan, "psnr": np.nan, "ssim": np.nan, "sam_deg": np.nan, "hist_emd": np.nan}
    diff = pred[:, mask] - ref[:, mask]
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(diff)))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-10)))
    ssim = float(np.mean([_ssim_2d(pred[b], ref[b], mask) for b in range(pred.shape[0])]))
    sam = spectral_angle_deg(pred, ref, mask)
    emd = histogram_emd(pred, ref, mask)
    return {
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "psnr": round(psnr, 2),
        "ssim": round(ssim, 4),
        "sam_deg": round(sam, 3),
        "hist_emd": round(emd, 5),
    }


def seamline_jump(mosaic: np.ndarray, seam_mask: np.ndarray) -> float:
    """Mean absolute gradient magnitude along the mosaic seamline (lower = more seamless)."""
    if seam_mask.sum() < 4:
        return 0.0
    jumps = []
    for b in range(mosaic.shape[0]):
        gx = np.abs(cv2.Sobel(mosaic[b].astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(mosaic[b].astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
        jumps.append(float(np.mean(np.hypot(gx, gy)[seam_mask])))
    return round(float(np.mean(jumps)), 5)
