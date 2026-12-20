"""Lightweight Temporal-Spatial Radiometric Normalization U-Net (RadNormUNet).

Designed for:
  1. Multi-temporal, multi-resolution ISRO imagery (AWiFS / LISS-III / LISS-IV).
  2. Physics-informed conditioning: concatenates target bands with overlap radiometric
     cues (mean shift, std ratio) and temporal/solar/GSD metadata planes.
  3. Residual prediction (out = clamp(src + delta, 0, 1)) for fast, stable convergence.
  4. Clean ONNX opset-18 export & static INT8 QDQ quantization (no dynamic control flow).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IN_CHANNELS = 13  # 3 src + 3 mean_diff + 3 std_ratio + 4 meta (sin_doy, cos_doy, sun_elev, log_gsd)


def compute_overlap_stats(arr: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-band (mean, std) over valid overlap pixels."""
    if mask.sum() < 16:
        return np.full(arr.shape[0], 0.5, dtype=np.float32), np.full(arr.shape[0], 0.15, dtype=np.float32)
    vals = arr[:, mask]
    return vals.mean(axis=1).astype(np.float32), np.maximum(vals.std(axis=1), 1e-3).astype(np.float32)


def build_norm_input(src: np.ndarray, ref_mean: np.ndarray, ref_std: np.ndarray,
                     src_mean: np.ndarray, src_std: np.ndarray,
                     meta_vec: np.ndarray,
                     raw_src: np.ndarray | None = None) -> np.ndarray:
    """Build (13, H, W) float32 tensor for Hybrid PIF-Anchored RadNormUNet.

    Channels:
      0..2  : `src` (PIF-anchored base image; residual skip adds directly to this)
      3..5  : `src - raw_src` if `raw_src` is given (local PIF adjustment map), else `ref_mean - src_mean`
      6..8  : `ref_std / src_std` broadcast (global contrast-ratio cue)
      9..12 : `meta_vec` broadcast (sin_doy, cos_doy, sun_elev, log_gsd_ratio)
    """
    _, h, w = src.shape
    if raw_src is not None:
        shift_cue = (src - raw_src).astype(np.float32)
    else:
        shift_cue = np.broadcast_to((ref_mean - src_mean)[:, None, None], (3, h, w))
    std_ratio = np.broadcast_to(np.clip(ref_std / np.maximum(src_std, 1e-3), 0.25, 4.0)[:, None, None], (3, h, w))
    meta_planes = np.broadcast_to(meta_vec.astype(np.float32)[:, None, None], (4, h, w))
    return np.concatenate([src.astype(np.float32), shift_cue, std_ratio, meta_planes], axis=0).astype(np.float32)


class RadNormUNet(nn.Module):
    """Compact residual U-Net for radiometric normalization across time & spatial resolution."""

    def __init__(self, in_channels: int = IN_CHANNELS, out_channels: int = 3, base_ch: int = 24):
        super().__init__()

        def block(i: int, o: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o),
                nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o),
                nn.ReLU(inplace=True),
            )

        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.enc1 = block(in_channels, c1)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = block(c1, c2)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = block(c2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = block(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = block(c1 * 2, c1)
        self.head = nn.Conv2d(c1, out_channels, 1)

        # Initialize final layer near zero so the network starts close to identity
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        src = x[:, :3]
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        delta = self.head(d1)
        return torch.clamp(src + delta, 0.0, 1.0)


class RadiometricLoss(nn.Module):
    """Composite remote-sensing loss: Masked L1 + Edge Gradient L1 + Spectral Cosine Loss."""

    def __init__(self, w_l1: float = 1.0, w_grad: float = 0.25, w_sam: float = 0.2):
        super().__init__()
        self.w_l1 = w_l1
        self.w_grad = w_grad
        self.w_sam = w_sam

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # mask: (B, 1, H, W) float in {0, 1}
        denom = mask.sum().clamp_min(1.0) * pred.shape[1]
        l1 = (torch.abs(pred - target) * mask).sum() / denom

        # Spatial gradient preservation (keeps roads/fields/rivers crisp across resolutions)
        dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
        mx = mask[:, :, :, 1:] * mask[:, :, :, :-1]
        dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
        my = mask[:, :, 1:, :] * mask[:, :, :-1, :]
        grad_loss = (
            (torch.abs(dx_p - dx_t) * mx).sum() / (mx.sum().clamp_min(1.0) * pred.shape[1])
            + (torch.abs(dy_p - dy_t) * my).sum() / (my.sum().clamp_min(1.0) * pred.shape[1])
        )

        # Spectral angle / cosine similarity loss
        cos_sim = F.cosine_similarity(pred + 1e-4, target + 1e-4, dim=1, eps=1e-6).unsqueeze(1)
        sam_loss = ((1.0 - cos_sim) * mask).sum() / mask.sum().clamp_min(1.0)

        return self.w_l1 * l1 + self.w_grad * grad_loss + self.w_sam * sam_loss


def infer_full_image(model: RadNormUNet, inp: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Run RadNormUNet on an arbitrary (13, H, W) image by padding H, W to multiples of 4."""
    _, h, w = inp.shape
    pad_h = (4 - h % 4) % 4
    pad_w = (4 - w % 4) % 4
    padded = np.pad(inp, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    x = torch.from_numpy(padded[None]).to(device)
    model.eval()
    with torch.no_grad():
        y = model(x)[0].cpu().numpy()
    return y[:, :h, :w].astype(np.float32)
