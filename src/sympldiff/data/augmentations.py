# -*- coding: utf-8 -*-
"""Adversarial Scanner Augmentations for 3D Deformable Medical Imaging.

Implements realistic multi-center physics-based scanner artifacts:
- 3D Polynomial & Gaussian RF Bias Field Inhomogeneity
- K-Space Phase-Encoding Motion Ghosting & RF Spikes (FFT)
- Vendor Contrast Jitter, Non-linear Gamma, and Rician Noise
"""

from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RandomRFBiasField(nn.Module):
    """Simulates multi-channel RF coil sensitivity bias field inhomogeneity."""

    def __init__(
        self,
        magnitude_range: Tuple[float, float] = (0.1, 0.4),
        order: int = 3,
        p: float = 0.8
    ):
        super().__init__()
        self.magnitude_range = magnitude_range
        self.order = order
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x: (B, C, D, H, W) or (B, D, H, W)"""
        if torch.rand(1).item() > self.p:
            return x

        orig_ndim = x.ndim
        if orig_ndim == 4:
            x = x.unsqueeze(1)

        B, C, D, H, W = x.shape
        device = x.device
        dtype = x.dtype

        # Generate low-resolution random smooth coefficients and trilinear upsample
        low_res = max(4, min(self.order + 1, 8))
        mag = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(*self.magnitude_range)
        noise_coarse = torch.randn(B, 1, low_res, low_res, low_res, device=device, dtype=dtype) * mag

        # Upsample smoothly to full volume dimensions
        smooth_field = F.interpolate(
            noise_coarse,
            size=(D, H, W),
            mode="trilinear",
            align_corners=True
        )
        bias_field = torch.exp(smooth_field)

        out = x * bias_field
        if orig_ndim == 4:
            out = out.squeeze(1)
        return out


class RandomKSpaceMotionGhosting(nn.Module):
    """Simulates subject movement and periodic k-space phase errors during acquisition."""

    def __init__(
        self,
        num_ghosts: int = 4,
        intensity_range: Tuple[float, float] = (0.05, 0.25),
        p: float = 0.5
    ):
        super().__init__()
        self.num_ghosts = num_ghosts
        self.intensity_range = intensity_range
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return x

        orig_ndim = x.ndim
        if orig_ndim == 4:
            x = x.unsqueeze(1)

        B, C, D, H, W = x.shape
        device = x.device

        # Perform 3D Fast Fourier Transform
        kspace = torch.fft.fftn(x, dim=(-3, -2, -1))

        # Modulate phase along phase encoding dimension (H)
        alpha = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(*self.intensity_range)
        n = self.num_ghosts
        phase_mod = 1.0 + alpha * torch.sin(2.0 * np.pi * torch.arange(H, device=device).view(1, 1, 1, -1, 1) / n)

        kspace_ghosted = kspace * phase_mod.to(kspace.dtype)

        # Inverse FFT back to spatial domain
        reconstructed = torch.fft.ifftn(kspace_ghosted, dim=(-3, -2, -1)).real
        reconstructed = torch.clamp(reconstructed, min=0.0)

        if orig_ndim == 4:
            reconstructed = reconstructed.squeeze(1)
        return reconstructed


class RandomKSpaceSpike(nn.Module):
    """Simulates hardware RF coil discharge / k-space single-frequency spike artifacts."""

    def __init__(
        self,
        spike_intensity: Tuple[float, float] = (5.0, 20.0),
        p: float = 0.3
    ):
        super().__init__()
        self.spike_intensity = spike_intensity
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return x

        orig_ndim = x.ndim
        if orig_ndim == 4:
            x = x.unsqueeze(1)

        B, C, D, H, W = x.shape
        device = x.device

        kspace = torch.fft.fftn(x, dim=(-3, -2, -1))
        # Insert discrete spike in k-space
        for b in range(B):
            kd = torch.randint(1, D - 1, (1,)).item()
            kh = torch.randint(1, H - 1, (1,)).item()
            kw = torch.randint(1, W - 1, (1,)).item()
            mag = float(torch.empty(1).uniform_(*self.spike_intensity).item()) * float(torch.mean(torch.abs(kspace[b])))
            kspace[b, :, kd, kh, kw] += mag * (1.0 + 1.0j)

        reconstructed = torch.fft.ifftn(kspace, dim=(-3, -2, -1)).real
        reconstructed = torch.clamp(reconstructed, min=0.0)

        if orig_ndim == 4:
            reconstructed = reconstructed.squeeze(1)
        return reconstructed


class RandomVendorContrastJitter(nn.Module):
    """Simulates scanner vendor T1w pulse sequence variation (TE/TR contrast, non-linear gamma)."""

    def __init__(
        self,
        gamma_range: Tuple[float, float] = (0.75, 1.35),
        noise_std_range: Tuple[float, float] = (0.005, 0.03),
        p: float = 0.7
    ):
        super().__init__()
        self.gamma_range = gamma_range
        self.noise_std_range = noise_std_range
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return x

        device = x.device
        dtype = x.dtype
        gamma = float(torch.empty(1, device=device).uniform_(*self.gamma_range).item())
        x_norm = torch.clamp(x, min=0.0)
        max_val = float(torch.max(x_norm).item())
        if max_val > 1e-6:
            x_norm = (x_norm / max_val) ** gamma * max_val

        noise_std = float(torch.empty(1, device=device).uniform_(*self.noise_std_range).item())
        # Rician noise simulation: sqrt((x + N1)^2 + N2^2)
        n1 = torch.randn_like(x_norm) * noise_std
        n2 = torch.randn_like(x_norm) * noise_std
        x_noisy = torch.sqrt((x_norm + n1) ** 2 + n2 ** 2)

        return x_noisy


class RandomContrastInversion(nn.Module):
    """Simulates multimodal contrast flips (e.g. T1 -> T2/FLAIR-like appearance) for contrast invariance."""

    def __init__(self, p: float = 0.35):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return x
        x_c = torch.clamp(torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0), min=0.0, max=1.0)
        mask = (x_c > 0.05).float()
        # Invert foreground intensities and add non-linear inflection to simulate T2/FLAIR contrast
        x_inv = torch.clamp(1.0 - x_c, min=0.0, max=1.0) * mask
        gamma = float(torch.empty(1, device=x.device).uniform_(0.8, 1.4).item())
        x_out = torch.clamp(torch.nan_to_num(x_inv ** gamma, nan=0.0), min=0.0, max=1.0) * mask
        return x_out


class RandomThickSliceAnisotropy(nn.Module):
    """Simulates clinical hospital thick-slice acquisitions (e.g. 2mm - 5mm anisotropic clinical slices)."""

    def __init__(self, p: float = 0.40, max_downsample: int = 4):
        super().__init__()
        self.p = p
        self.max_downsample = max_downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return x

        orig_ndim = x.ndim
        if orig_ndim == 4:
            x = x.unsqueeze(1)

        B, C, D, H, W = x.shape
        # Choose a random axis (D, H, or W) for thick-slice acquisition
        axis = int(torch.randint(0, 3, (1,)).item())
        down_factor = int(torch.randint(2, self.max_downsample + 1, (1,)).item())

        orig_size = (D, H, W)
        down_size = list(orig_size)
        down_size[axis] = max(8, orig_size[axis] // down_factor)

        # Downsample along target axis then upsample back with trilinear interpolation
        x_low = F.interpolate(x, size=down_size, mode="trilinear", align_corners=True)
        x_restored = F.interpolate(x_low, size=orig_size, mode="trilinear", align_corners=True)

        if orig_ndim == 4:
            x_restored = x_restored.squeeze(1)
        return x_restored


class RandomAffineJitter(nn.Module):
    """Simulates patient head placement tilt (rotation up to +/-12 deg, translation up to +/-8 voxels)."""

    def __init__(self, p: float = 0.35, max_angle_deg: float = 12.0, max_trans: float = 0.08):
        super().__init__()
        self.p = p
        self.max_angle_rad = max_angle_deg * np.pi / 180.0
        self.max_trans = max_trans

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return x

        orig_ndim = x.ndim
        if orig_ndim == 4:
            x = x.unsqueeze(1)

        B, C, D, H, W = x.shape
        device = x.device
        dtype = x.dtype

        # Build random 3D affine matrix for each batch item
        theta = torch.eye(3, 4, device=device, dtype=dtype).unsqueeze(0).repeat(B, 1, 1)
        for b in range(B):
            ang = float(torch.empty(1, device=device).uniform_(-self.max_angle_rad, self.max_angle_rad).item())
            c, s = np.cos(ang), np.sin(ang)
            # Random axis rotation
            axis = int(torch.randint(0, 3, (1,)).item())
            if axis == 0:  # Z-axis
                R = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], device=device, dtype=dtype)
            elif axis == 1:  # Y-axis
                R = torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], device=device, dtype=dtype)
            else:  # X-axis
                R = torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]], device=device, dtype=dtype)
            tx = float(torch.empty(1, device=device).uniform_(-self.max_trans, self.max_trans).item())
            ty = float(torch.empty(1, device=device).uniform_(-self.max_trans, self.max_trans).item())
            tz = float(torch.empty(1, device=device).uniform_(-self.max_trans, self.max_trans).item())
            theta[b, :3, :3] = R
            theta[b, :, 3] = torch.tensor([tx, ty, tz], device=device, dtype=dtype)

        grid = F.affine_grid(theta, x.shape, align_corners=True)
        out = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)

        if orig_ndim == 4:
            out = out.squeeze(1)
        return out


class AdversarialClinicalAugmentation(nn.Module):
    """Unified composable pipeline of clinical scanner distortions."""

    def __init__(
        self,
        bias_p: float = 0.75,
        ghost_p: float = 0.5,
        spike_p: float = 0.25,
        contrast_p: float = 0.7,
        invert_p: float = 0.35,
        thick_slice_p: float = 0.40,
        affine_p: float = 0.35,
    ):
        super().__init__()
        self.bias_field = RandomRFBiasField(p=bias_p)
        self.ghosting = RandomKSpaceMotionGhosting(p=ghost_p)
        self.spikes = RandomKSpaceSpike(p=spike_p)
        self.contrast = RandomVendorContrastJitter(p=contrast_p)
        self.invert = RandomContrastInversion(p=invert_p)
        self.thick_slice = RandomThickSliceAnisotropy(p=thick_slice_p)
        self.affine = RandomAffineJitter(p=affine_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bias_field(x)
        x = self.ghosting(x)
        x = self.spikes(x)
        x = self.contrast(x)
        x = self.invert(x)
        x = self.thick_slice(x)
        x = self.affine(x)
        return torch.clamp(torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0), min=0.0, max=1.0)


UniversalClinicalAugmentation = AdversarialClinicalAugmentation


class SynthContrastFromAseg3D(nn.Module):
    """SynthMorph-style arbitrary MRI contrast synthesizer conditioned on anatomical segmentations.

    Generates completely random contrast appearances (T1/T2/FLAIR/PD/7T/CT-like) from real
    FreeSurfer or cortical label maps so registration models learn pure anatomical geometry
    with strict modality invariance.
    """

    def __init__(
        self,
        bg_signal_p: float = 0.15,
        bias_p: float = 0.65,
        thick_slice_p: float = 0.30,
        noise_std_range: Tuple[float, float] = (0.01, 0.05),
    ):
        super().__init__()
        self.bg_signal_p = float(bg_signal_p)
        self.noise_std_range = noise_std_range
        self.bias_field = RandomRFBiasField(p=bias_p)
        self.thick_slice = RandomThickSliceAnisotropy(p=thick_slice_p, max_downsample=3)

    @torch.no_grad()
    def forward(
        self,
        seg: torch.Tensor,
        fallback_vol: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Args: seg: (B, 1, D, H, W) integer segmentation tensor."""
        device = seg.device
        B = seg.shape[0]
        outs = []

        for b in range(B):
            s_b = seg[b, 0].long()
            uniq, inv = torch.unique(s_b, return_inverse=True)
            pos_count = int((uniq > 0).sum().item())
            if pos_count < 2:
                if fallback_vol is not None:
                    outs.append(fallback_vol[b:b + 1].float())
                else:
                    outs.append(torch.zeros((1, 1, *s_b.shape), device=device, dtype=torch.float32))
                continue

            lut_mu = torch.empty(len(uniq), device=device, dtype=torch.float32).uniform_(0.14, 0.96)
            lut_std = torch.empty(len(uniq), device=device, dtype=torch.float32).uniform_(
                self.noise_std_range[0], self.noise_std_range[1]
            )
            bg_idx = (uniq <= 0)
            if torch.any(bg_idx):
                if torch.rand(1, device=device).item() < self.bg_signal_p:
                    lut_mu[bg_idx] = float(torch.empty(1, device=device).uniform_(0.02, 0.12).item())
                    lut_std[bg_idx] = float(torch.empty(1, device=device).uniform_(0.005, 0.025).item())
                else:
                    lut_mu[bg_idx] = 0.0
                    lut_std[bg_idx] = 0.0

            mu_map = lut_mu[inv]
            std_map = lut_std[inv]
            synth = mu_map + torch.randn_like(mu_map) * std_map
            if not torch.any(bg_idx) or torch.all(lut_mu[bg_idx] == 0.0):
                synth = synth * (s_b > 0).float()

            synth = synth.unsqueeze(0).unsqueeze(0)
            synth = self.bias_field(synth)
            synth = self.thick_slice(synth)
            synth = torch.clamp(torch.nan_to_num(synth, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            vmax = float(torch.max(synth).item())
            if vmax > 1e-5:
                synth = synth / vmax
            outs.append(synth)

        return torch.cat(outs, dim=0)
