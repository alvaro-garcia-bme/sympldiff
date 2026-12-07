# -*- coding: utf-8 -*-
"""Similarity Losses for 3D Deformable Medical Image Registration.

Implements:
- LNCCLoss3D: 3D Local Normalized Cross-Correlation using separable box convolutions.
- MINDLoss3D: Modality-Invariant Neighborhood Descriptor for cross-vendor & cross-contrast invariance.
"""

from typing import Tuple, Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


class LNCCLoss3D(nn.Module):
    """Fast 3D Local Normalized Cross-Correlation (LNCC) Loss.

    Computes local cross-correlation inside sliding cubical windows of size (win_size)^3.
    Returns 1.0 - mean(LNCC) in range [0, 2].
    """

    def __init__(self, win_size: int = 9, eps: float = 1e-5):
        super().__init__()
        self.win_size = int(win_size)
        self.eps = eps
        # Construct 3D averaging kernel
        kernel = torch.ones(1, 1, self.win_size, self.win_size, self.win_size) / (self.win_size ** 3)
        self.register_buffer("kernel", kernel)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Args: y_pred: (B, 1, D, H, W), y_true: (B, 1, D, H, W)"""
        with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
            y_p = y_pred.float()
            y_t = y_true.float()
            pad = self.win_size // 2
            kernel = self.kernel.to(dtype=y_p.dtype, device=y_p.device)

            # Local means
            u_pred = F.conv3d(y_p, kernel, padding=pad)
            u_true = F.conv3d(y_t, kernel, padding=pad)

            # Cross terms
            cross = F.conv3d(y_p * y_t, kernel, padding=pad) - u_pred * u_true
            var_pred = torch.clamp(F.conv3d(y_p * y_p, kernel, padding=pad) - u_pred * u_pred, min=0.0)
            var_true = torch.clamp(F.conv3d(y_t * y_t, kernel, padding=pad) - u_true * u_true, min=0.0)

            # Scale-invariant local normalized cross-correlation over active tissue windows
            denom = torch.sqrt(var_pred * var_true + 1e-12) + self.eps
            cc = torch.clamp(cross, min=0.0) / denom
            lncc = torch.clamp(cc * cc, min=0.0, max=1.0)

            active = (var_true > 1e-5) | (var_pred > 1e-5)
            if torch.any(active):
                return 1.0 - torch.mean(lncc[active])
            return 1.0 - torch.mean(lncc)


class MultiScaleLNCCLoss3D(nn.Module):
    """Multi-scale 3D LNCC Loss combining fine cortical windows and meso-scale subcortical windows."""

    def __init__(
        self,
        win_sizes: Sequence[int] = (5, 9),
        weights: Optional[Sequence[float]] = None,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.win_sizes = tuple(int(w) for w in win_sizes)
        if weights is None:
            weights = [1.0 / len(self.win_sizes)] * len(self.win_sizes)
        w_sum = sum(weights)
        self.weights = tuple(float(w) / w_sum for w in weights)
        self.losses = nn.ModuleList([LNCCLoss3D(win_size=w, eps=eps) for w in self.win_sizes])

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        total = y_pred.new_tensor(0.0, dtype=torch.float32)
        for w, loss_fn in zip(self.weights, self.losses):
            total = total + w * loss_fn(y_pred, y_true)
        return total


class MINDLoss3D(nn.Module):
    """Modality-Invariant Neighborhood Descriptor (MIND) Loss.

    Extracts multi-directional local self-similarity representations invariant to
    scanner hardware, RF coil profile, and T1/T2/FLAIR contrast shifts.
    """

    def __init__(self, radius: int = 2, dilation: int = 2, eps: float = 1e-5):
        super().__init__()
        self.radius = radius
        self.dilation = dilation
        self.eps = eps

        # Define 6-neighborhood 3D offsets (+/- x, +/- y, +/- z)
        self.offsets = [
            (dilation, 0, 0), (-dilation, 0, 0),
            (0, dilation, 0), (0, -dilation, 0),
            (0, 0, dilation), (0, 0, -dilation)
        ]

    def _shift_3d(self, x: torch.Tensor, shift: Tuple[int, int, int]) -> torch.Tensor:
        dz, dy, dx = shift
        D, H, W = x.shape[-3:]
        if abs(dz) >= D or abs(dy) >= H or abs(dx) >= W:
            return torch.roll(x, shifts=(dz, dy, dx), dims=(-3, -2, -1))
        pad = (
            max(0, dx), max(0, -dx),
            max(0, dy), max(0, -dy),
            max(0, dz), max(0, -dz),
        )
        xp = F.pad(x, pad, mode="replicate")
        z0 = max(0, -dz)
        y0 = max(0, -dy)
        x0 = max(0, -dx)
        return xp[..., z0:z0 + D, y0:y0 + H, x0:x0 + W]

    def _compute_descriptor(self, img: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = img.shape
        diffs = []
        # Compute patch distances along each neighbor offset
        for offset in self.offsets:
            shifted = self._shift_3d(img, offset)
            sq_diff = (img - shifted) ** 2
            # Smooth patch difference with 3x3x3 average filter
            smoothed_diff = F.avg_pool3d(sq_diff, kernel_size=3, stride=1, padding=1)
            diffs.append(smoothed_diff)

        # Stack into descriptor: (B, 6, D, H, W)
        D_p = torch.cat(diffs, dim=1)

        # Variance estimation for normalization
        V = torch.mean(D_p, dim=1, keepdim=True) + self.eps
        # Exponential local self-similarity descriptor
        mind_desc = torch.exp(-D_p / V)
        return mind_desc

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
            desc_pred = self._compute_descriptor(y_pred.float())
            desc_true = self._compute_descriptor(y_true.float())
            # L1 distance between normalized descriptors
            return torch.mean(torch.abs(desc_pred - desc_true))
