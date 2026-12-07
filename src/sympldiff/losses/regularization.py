# -*- coding: utf-8 -*-
"""Regularization and Anatomical Losses for SymplNet Foundation Training.

Implements:
- InverseConsistencyLoss: Exact Lie-algebraic loop closure (T_AB o T_BA = Identity)
- AnatomicalDiceLoss: Multi-class subcortical & cortical Dice loss
- HamiltonianSobolevLoss: H^2 Sobolev smoothness energy on stream potential spectrum
- CompositeFoundationLoss: Unified weighted loss engine for multi-cohort foundation training
"""

from typing import Tuple, List, Optional, Dict, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .similarity import LNCCLoss3D, MultiScaleLNCCLoss3D, MINDLoss3D


class InverseConsistencyLoss(nn.Module):
    """Measures deviation of forward and backward composite maps from the identity mapping.

    ||Phi_AB(Phi_BA(x)) - x||^2 + ||Phi_BA(Phi_AB(x)) - x||^2
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        grid_fwd: torch.Tensor,
        grid_inv: torch.Tensor
    ) -> torch.Tensor:
        """Args: grid_fwd: (B, D, H, W, 3), grid_inv: (B, D, H, W, 3) in [-1, 1] range."""
        grid_fwd = torch.nan_to_num(grid_fwd.float(), nan=0.0)
        grid_inv = torch.nan_to_num(grid_inv.float(), nan=0.0)
        B, D, H, W, _ = grid_fwd.shape
        device = grid_fwd.device
        dtype = grid_fwd.dtype

        gz = torch.linspace(-1.0, 1.0, D, device=device, dtype=dtype)
        gy = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
        gx = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
        Z, Y, X = torch.meshgrid(gz, gy, gx, indexing="ij")
        id_grid = torch.stack([X, Y, Z], dim=-1).unsqueeze(0).expand(B, -1, -1, -1, -1)

        # Resample grid_fwd using grid_inv
        # (grid_fwd is treated as 3-channel volume (B, 3, D, H, W))
        fwd_vol = grid_fwd.permute(0, 4, 1, 2, 3)
        composed_fwd_inv = F.grid_sample(
            fwd_vol, grid_inv, mode="bilinear", padding_mode="border", align_corners=True
        ).permute(0, 2, 3, 4, 1)

        inv_vol = grid_inv.permute(0, 4, 1, 2, 3)
        composed_inv_fwd = F.grid_sample(
            inv_vol, grid_fwd, mode="bilinear", padding_mode="border", align_corners=True
        ).permute(0, 2, 3, 4, 1)

        loss_loop = F.mse_loss(composed_fwd_inv, id_grid) + F.mse_loss(composed_inv_fwd, id_grid)
        return torch.nan_to_num(loss_loop, nan=0.0)


class AnatomicalDiceLoss(nn.Module):
    """Multi-Class Soft Dice Loss over subcortical & cortical anatomical structures."""

    def __init__(self, num_classes: Optional[int] = None, ignore_background: bool = True, eps: float = 1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_background = ignore_background
        self.eps = eps

    def forward(self, pred_seg: torch.Tensor, target_seg: torch.Tensor) -> torch.Tensor:
        """Args: pred_seg: (B, num_classes, D, H, W) soft probabilities or (B, 1, D, H, W) one-hot/integer

        target_seg: (B, 1, D, H, W) integer labels or (B, num_classes, D, H, W) one-hot
        """
        # If integer label maps, convert to one-hot
        if pred_seg.ndim == 5 and pred_seg.shape[1] == 1:
            classes = torch.unique(target_seg).long()
            if self.ignore_background:
                classes = classes[classes != 0]
            if len(classes) == 0:
                return torch.tensor(0.0, device=pred_seg.device, dtype=pred_seg.dtype)

            dice_total = torch.tensor(0.0, device=pred_seg.device, dtype=pred_seg.dtype)
            for c in classes:
                p_c = (pred_seg == c).float()
                t_c = (target_seg == c).float()
                inter = torch.sum(p_c * t_c)
                denom = torch.sum(p_c) + torch.sum(t_c)
                dice_total = dice_total + (2.0 * inter + self.eps) / (denom + self.eps)
            return 1.0 - (dice_total / len(classes))

        # Soft multi-channel probability maps
        pred_f = pred_seg.float()
        start_c = 1 if self.ignore_background else 0
        dice_sum = pred_f.new_tensor(0.0)
        valid_classes = 0
        n_classes = pred_f.shape[1]

        for c in range(start_c, n_classes):
            p_c = pred_f[:, c]
            t_c = (target_seg[:, c] if target_seg.ndim == pred_f.ndim else (target_seg[:, 0] == c)).float()
            t_sum = torch.sum(t_c, dim=(-3, -2, -1))
            present = t_sum > 0
            if torch.any(present):
                inter = torch.sum(p_c * t_c, dim=(-3, -2, -1))
                denom = torch.sum(p_c, dim=(-3, -2, -1)) + t_sum
                dice = (2.0 * inter[present] + self.eps) / (denom[present] + self.eps)
                dice_sum = dice_sum + torch.mean(dice)
                valid_classes += 1

        if valid_classes == 0:
            return pred_f.new_tensor(0.0)
        return 1.0 - (dice_sum / valid_classes)


class HamiltonianSobolevLoss(nn.Module):
    """H^2 Sobolev norm penalizing high-frequency harmonic energy of Hamiltonian stream coefficients."""

    def __init__(self, freqs: Tuple[int, ...] = (1, 2)):
        super().__init__()
        self.freqs = tuple(int(f) for f in freqs)
        pi = np.pi
        weights = torch.zeros(len(self.freqs), len(self.freqs), dtype=torch.float32)
        for i, fx in enumerate(self.freqs):
            for j, fy in enumerate(self.freqs):
                k2 = (pi ** 2) * (fx ** 2 + fy ** 2)
                weights[i, j] = 1.0 + k2 + (k2 ** 2)
        # Normalize by mean spectral weight so regularization stays O(1) across bandwidth choices
        weights = weights / torch.clamp(torch.mean(weights), min=1.0)
        self.register_buffer("spec_weights", weights)

    def forward(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Args: coeffs: (B, steps, 6, N_freq, N_freq, 4) or (B, ..., N_freq, N_freq, 4)"""
        c_f = coeffs.float()
        w = self.spec_weights.to(device=c_f.device, dtype=c_f.dtype)
        c2 = torch.mean(c_f * c_f, dim=-1)  # (..., N_freq, N_freq)
        return torch.mean(c2 * w)


class CompositeFoundationLoss(nn.Module):
    """Multi-Objective Foundation Loss Formulation for Clinical 3D Deformable Registration."""

    def __init__(
        self,
        weight_lncc: float = 1.0,
        weight_mind: float = 0.25,
        weight_inverse: float = 0.5,
        weight_dice: float = 0.5,
        weight_sobolev: float = 0.05,
        lncc_win_size: Union[int, Tuple[int, ...]] = 9,
        freqs: Tuple[int, ...] = (1, 2),
        dice_ignore_background: bool = True
    ):
        super().__init__()
        self.w_lncc = weight_lncc
        self.w_mind = weight_mind
        self.w_inv = weight_inverse
        self.w_dice = weight_dice
        self.w_sobolev = weight_sobolev

        if isinstance(lncc_win_size, (tuple, list)):
            self.loss_lncc = MultiScaleLNCCLoss3D(win_sizes=tuple(int(w) for w in lncc_win_size))
        else:
            self.loss_lncc = LNCCLoss3D(win_size=int(lncc_win_size))
        self.loss_mind = MINDLoss3D()
        self.loss_inv = InverseConsistencyLoss()
        self.loss_dice = AnatomicalDiceLoss(ignore_background=dice_ignore_background)
        self.loss_sobolev = HamiltonianSobolevLoss(freqs=freqs)

    def forward(
        self,
        warped: torch.Tensor,
        fixed: torch.Tensor,
        coeffs: torch.Tensor,
        grid_fwd: Optional[torch.Tensor] = None,
        grid_inv: Optional[torch.Tensor] = None,
        warped_seg: Optional[torch.Tensor] = None,
        fixed_seg: Optional[torch.Tensor] = None,
        density_coeffs: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        loss_dict = {}

        # 1. Unsupervised Similarity: LNCC
        loss_lncc = self.loss_lncc(warped, fixed)
        loss_dict["lncc"] = loss_lncc
        total_loss = self.w_lncc * loss_lncc

        # 2. Modality-Invariant Descriptor (MIND)
        if self.w_mind > 0:
            loss_mind = self.loss_mind(warped, fixed)
            loss_dict["mind"] = loss_mind
            total_loss = total_loss + self.w_mind * loss_mind

        # 3. Exact Lie Inverse Consistency
        if self.w_inv > 0 and grid_fwd is not None and grid_inv is not None:
            loss_inv = self.loss_inv(grid_fwd, grid_inv)
            loss_dict["inverse"] = loss_inv
            total_loss = total_loss + self.w_inv * loss_inv

        # 4. Anatomical Segmentation Dice
        if self.w_dice > 0 and warped_seg is not None and fixed_seg is not None:
            loss_dice = self.loss_dice(warped_seg, fixed_seg)
            loss_dict["dice"] = loss_dice
            total_loss = total_loss + self.w_dice * loss_dice

        # 5. Hamiltonian Sobolev Smoothness
        if self.w_sobolev > 0:
            loss_sobolev = self.loss_sobolev(coeffs)
            if density_coeffs is not None:
                loss_sobolev = loss_sobolev + self.loss_sobolev(density_coeffs)
            loss_dict["sobolev"] = loss_sobolev
            total_loss = total_loss + self.w_sobolev * loss_sobolev

        loss_dict["total"] = total_loss
        return loss_dict
