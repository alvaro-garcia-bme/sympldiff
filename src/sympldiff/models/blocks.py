# -*- coding: utf-8 -*-
"""Building blocks for SymplNet3D Multi-Scale Architecture.

Implements:
- Conv3DBlock & Residual3DBlock with GroupNorm
- SpatialPyramidPooling3D (SPP) for global/local multi-scale receptive fields
- HamiltonianCoeffHead predicting Sobolev stream potential coefficients
- MoserDensityHead predicting strictly positive local volumetric density factors
"""

from typing import Tuple, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv3DBlock(nn.Module):
    """Convolution 3D block with GroupNorm and LeakyReLU activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        num_groups: int = 8
    ):
        super().__init__()
        # Ensure num_groups divides out_channels
        groups = min(num_groups, out_channels)
        while out_channels % groups != 0 and groups > 1:
            groups -= 1

        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )
        self.norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels)
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class Residual3DBlock(nn.Module):
    """Residual 3D block with dual convolutions and identity shortcut."""

    def __init__(
        self,
        channels: int,
        num_groups: int = 8
    ):
        super().__init__()
        self.conv1 = Conv3DBlock(channels, channels, kernel_size=3, padding=1, num_groups=num_groups)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        groups = min(num_groups, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        self.norm = nn.GroupNorm(num_groups=groups, num_channels=channels)
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.norm(self.conv2(out))
        return self.act(out + residual)


class SpatialPyramidPooling3D(nn.Module):
    """Multi-scale spatial pooling capturing both global cranial alignment and local gyral anatomy."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool_sizes: Tuple[int, ...] = (1, 2, 4)
    ):
        super().__init__()
        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool3d(output_size=(sz, sz, sz)),
                nn.Conv3d(in_channels, in_channels // len(pool_sizes), kernel_size=1, bias=False),
                nn.LeakyReLU(negative_slope=0.2, inplace=True)
            )
            for sz in pool_sizes
        ])
        total_channels = in_channels + (in_channels // len(pool_sizes)) * len(pool_sizes)
        self.project = Conv3DBlock(total_channels, out_channels, kernel_size=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[2:]
        branches = [x]
        for stage in self.stages:
            pooled = stage(x)
            upsampled = F.interpolate(pooled, size=size, mode="trilinear", align_corners=True)
            branches.append(upsampled)
        out = torch.cat(branches, dim=1)
        return self.project(out)


class HamiltonianCoeffHead(nn.Module):
    """Predicts continuous Hamiltonian stream potential coefficients from feature representations."""

    def __init__(
        self,
        in_channels: int,
        steps: int = 4,
        num_freqs: int = 2,
        hidden_dim: int = 128,
        pool_size: int = 2,
        proj_channels: Optional[int] = None
    ):
        super().__init__()
        self.steps = steps
        self.num_freqs = num_freqs
        self.pool_size = int(pool_size)
        self.total_coeffs = steps * 6 * num_freqs * num_freqs * 4

        if proj_channels is not None and proj_channels != in_channels:
            self.proj = Conv3DBlock(in_channels, proj_channels, kernel_size=1, padding=0)
            feat_ch = proj_channels
        else:
            self.proj = nn.Identity()
            feat_ch = in_channels

        self.pool = nn.AdaptiveAvgPool3d((self.pool_size, self.pool_size, self.pool_size))
        flat_dim = feat_ch * (self.pool_size ** 3)
        self.fc = nn.Sequential(
            nn.Linear(flat_dim, hidden_dim),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(hidden_dim, self.total_coeffs)
        )
        # Near-identity initialization with small non-zero weights so encoder receives gradients at step 0
        nn.init.normal_(self.fc[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.fc[-1].bias)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B = feat.shape[0]
        feat = self.proj(feat)
        pooled = self.pool(feat).reshape(B, -1)
        coeffs_flat = self.fc(pooled)
        # Reshape to (B, steps, 6, num_freqs, num_freqs, 4)
        coeffs = coeffs_flat.view(B, self.steps, 6, self.num_freqs, self.num_freqs, 4)
        return coeffs


class MoserCoeffHead(nn.Module):
    """Predicts continuous Mobius-Dacorogna density potential coefficients for compressible diffeomorphisms."""

    def __init__(
        self,
        in_channels: int,
        num_freqs: int = 2,
        hidden_dim: int = 128,
        pool_size: int = 2,
        proj_channels: Optional[int] = None
    ):
        super().__init__()
        self.num_freqs = num_freqs
        self.pool_size = int(pool_size)
        self.total_coeffs = 3 * num_freqs * num_freqs * 4

        if proj_channels is not None and proj_channels != in_channels:
            self.proj = Conv3DBlock(in_channels, proj_channels, kernel_size=1, padding=0)
            feat_ch = proj_channels
        else:
            self.proj = nn.Identity()
            feat_ch = in_channels

        self.pool = nn.AdaptiveAvgPool3d((self.pool_size, self.pool_size, self.pool_size))
        flat_dim = feat_ch * (self.pool_size ** 3)
        self.fc = nn.Sequential(
            nn.Linear(flat_dim, hidden_dim),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(hidden_dim, self.total_coeffs)
        )
        nn.init.normal_(self.fc[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.fc[-1].bias)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B = feat.shape[0]
        feat = self.proj(feat)
        pooled = self.pool(feat).reshape(B, -1)
        coeffs_flat = self.fc(pooled)
        return coeffs_flat.view(B, 3, self.num_freqs, self.num_freqs, 4)


class MoserDensityHead(nn.Module):
    """Predicts scalar density field rho(x,y,z) > 0 for Moser compressible volume matching."""

    def __init__(
        self,
        in_channels: int,
        max_log_dilation: float = 0.5
    ):
        super().__init__()
        self.max_log_dilation = max_log_dilation
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv3d(16, 1, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, feat: torch.Tensor, target_shape: Tuple[int, int, int]) -> torch.Tensor:
        """Returns density field rho with strictly positive values (exp of bounded tanh)."""
        raw = self.conv(feat)
        if raw.shape[2:] != target_shape:
            raw = F.interpolate(raw, size=target_shape, mode="trilinear", align_corners=True)
        # Bounded between exp(-max) and exp(+max) -> strictly positive!
        log_rho = raw * self.max_log_dilation
        rho = torch.exp(log_rho)
        return rho
