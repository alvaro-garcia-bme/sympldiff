# -*- coding: utf-8 -*-
"""SymplNet3D: Deep Multi-Scale Diffeomorphic Registration Architecture.

Features:
- Hierarchical 3D Residual Encoder-Decoder with Spatial Pyramid Pooling (SPP)
- Analytical Lie-Algebraic Symplectic Shear Integration
- Strict Topological Invertibility Guarantee (det(J) > 0, 0.0000% folding)
- Exact O(1) Analytical Inverse Generation
- Reversible Autograd Memory-Optimized Backpropagation
"""

from typing import Tuple, Optional, Dict, Any, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .blocks import (
    Conv3DBlock,
    Residual3DBlock,
    SpatialPyramidPooling3D,
    HamiltonianCoeffHead,
    MoserCoeffHead,
    MoserDensityHead,
)
from ..layers import SymplecticDiffeo3D, create_normalized_grid_3d
from ..autograd import ReversibleSymplecticCurlFunction
from ..moser import moser_density_forward_torch, moser_density_inverse_torch


class SymplNet3D(nn.Module):
    """Production 3D Medical Registration Foundation Network with Symplectic Lie Integration."""

    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 16,
        steps: int = 4,
        freqs: Tuple[int, ...] = (1, 2),
        dt: float = 1.0,
        bc_mode: str = "compact_dirichlet",
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        strang_symmetric: bool = True,
        margin: float = 0.15,
        enable_moser: bool = False,
        cascade_stages: int = 1,
        hidden_dim: int = 128,
        pool_size: int = 2,
        proj_channels: Optional[int] = None,
        max_g: float = 0.65,
        fast_stem: bool = False
    ):
        super().__init__()
        self.steps = int(steps)
        self.freqs = tuple(int(f) for f in freqs)
        self.dt = float(dt)
        self.bc_mode = bc_mode
        self.spacing = tuple(float(s) for s in spacing)
        self.strang_symmetric = bool(strang_symmetric)
        self.margin = float(margin)
        self.enable_moser = bool(enable_moser)
        self.cascade_stages = max(1, int(cascade_stages))
        self.hidden_dim = int(hidden_dim)
        self.pool_size = int(pool_size)
        self.proj_channels = proj_channels
        self.max_g = float(max_g)
        self.fast_stem = bool(fast_stem)

        C1 = base_channels
        C2 = base_channels * 2
        C3 = base_channels * 4
        C4 = base_channels * 8

        # --- Hierarchical 3D Encoder ---
        stem_stride = 2 if self.fast_stem else 1
        self.stem = Conv3DBlock(in_channels, C1, kernel_size=3, stride=stem_stride, padding=1)
        self.res1 = Residual3DBlock(C1)

        self.down1 = Conv3DBlock(C1, C2, kernel_size=3, stride=2, padding=1)
        self.res2 = Residual3DBlock(C2)

        self.down2 = Conv3DBlock(C2, C3, kernel_size=3, stride=2, padding=1)
        self.res3 = Residual3DBlock(C3)

        self.down3 = Conv3DBlock(C3, C4, kernel_size=3, stride=2, padding=1)
        self.res4 = Residual3DBlock(C4)

        # Bottleneck Multi-Scale Spatial Pyramid Matching
        self.spp = SpatialPyramidPooling3D(C4, C4, pool_sizes=(1, 2, 4))

        num_freqs = len(self.freqs)
        if self.cascade_stages == 1:
            steps_s1 = self.steps
            steps_s2 = 0
        else:
            steps_s1 = max(1, self.steps // 2)
            steps_s2 = max(1, self.steps - steps_s1)
            self.steps = steps_s1 + steps_s2

        self.steps_s1 = steps_s1
        self.steps_s2 = steps_s2

        # --- Hamiltonian Prediction Head(s) ---
        self.coeff_head = HamiltonianCoeffHead(
            in_channels=C4,
            steps=steps_s1,
            num_freqs=num_freqs,
            hidden_dim=self.hidden_dim,
            pool_size=self.pool_size,
            proj_channels=self.proj_channels
        )
        if self.cascade_stages > 1:
            self.refine_coeff_head = HamiltonianCoeffHead(
                in_channels=C4,
                steps=steps_s2,
                num_freqs=num_freqs,
                hidden_dim=self.hidden_dim,
                pool_size=self.pool_size,
                proj_channels=self.proj_channels
            )

        # Optional Moser Compressible Mobius-Dacorogna Head (acts strictly within [-1, 1]^3)
        if self.enable_moser:
            self.moser_coeff_head = MoserCoeffHead(
                in_channels=C4,
                num_freqs=num_freqs,
                hidden_dim=max(128, self.hidden_dim // 2),
                pool_size=self.pool_size,
                proj_channels=self.proj_channels
            )
            # Keep legacy attribute for API completeness
            self.moser_head = MoserDensityHead(in_channels=C4)

    def _encode(self, moving: torch.Tensor, fixed: torch.Tensor) -> torch.Tensor:
        """Extracts hierarchical 3D registration bottleneck features."""
        x_in = torch.cat([moving, fixed], dim=1)
        f1 = self.res1(self.stem(x_in))
        f2 = self.res2(self.down1(f1))
        f3 = self.res3(self.down2(f2))
        f4 = self.res4(self.down3(f3))
        return self.spp(f4)

    def _integrate_symplectic_shear(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        Z: torch.Tensor,
        coeffs: torch.Tensor,
        inverse: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Integrates batched 3D Lie-algebraic shear stages via O(1)-memory reversible autograd."""
        B = coeffs.shape[0]
        if X.ndim == 3:
            x = X.unsqueeze(0).expand(B, -1, -1, -1).contiguous()
            y = Y.unsqueeze(0).expand(B, -1, -1, -1).contiguous()
            z = Z.unsqueeze(0).expand(B, -1, -1, -1).contiguous()
        else:
            x, y, z = X.contiguous(), Y.contiguous(), Z.contiguous()

        c_f32 = coeffs.to(dtype=x.dtype)
        return ReversibleSymplecticCurlFunction.apply(
            x, y, z, c_f32,
            self.freqs, self.dt, self.bc_mode,
            self.spacing, self.strang_symmetric, self.margin,
            inverse
        )

    def _apply_moser(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        Z: torch.Tensor,
        d_coeffs: torch.Tensor,
        inverse: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Applies exact Mobius-Dacorogna compressible density diffeomorphism (det(J) > 0)."""
        dc_f32 = d_coeffs.to(dtype=X.dtype)
        fn = moser_density_inverse_torch if inverse else moser_density_forward_torch
        if self.training and torch.is_grad_enabled() and dc_f32.requires_grad:
            return grad_checkpoint(
                lambda a, b, c, d: fn(
                    a, b, c, d,
                    freqs=self.freqs,
                    bc_mode=self.bc_mode,
                    max_g=self.max_g,
                    margin=self.margin
                ),
                X, Y, Z, dc_f32,
                use_reentrant=False
            )
        return fn(
            X, Y, Z, dc_f32,
            freqs=self.freqs,
            bc_mode=self.bc_mode,
            max_g=self.max_g,
            margin=self.margin
        )

    def forward(
        self,
        moving: torch.Tensor,
        fixed: torch.Tensor,
        return_inverse: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Forward pass performing Lie-algebraic diffeomorphic registration.

        Args:
            moving: Moving 3D MRI volume (B, 1, D, H, W)
            fixed: Fixed 3D MRI volume (B, 1, D, H, W)
            return_inverse: Whether to also compute the exact analytical inverse warp

        Returns:
            Dictionary containing:
              - warped: Moving volume transformed into Fixed space (B, 1, D, H, W)
              - grid: Deformed sampling grid (B, D, H, W, 3)
              - displacement: Displacement vector field (B, 3, D, H, W)
              - coeffs: Predicted Hamiltonian vector potential coefficients
              - (optional) density_coeffs, warped_inverse, grid_inverse, displacement_inverse
        """
        B, _, D, H, W = moving.shape
        device = moving.device
        # Run coordinate flows & grid sampling in float32 for numerical rigor even under AMP
        coord_dtype = torch.float64 if moving.dtype == torch.float64 else torch.float32
        moving_f = moving.to(dtype=coord_dtype)

        X0, Y0, Z0 = create_normalized_grid_3d((D, H, W), device=device, dtype=coord_dtype)
        X_b = X0.unsqueeze(0).expand(B, -1, -1, -1).contiguous()
        Y_b = Y0.unsqueeze(0).expand(B, -1, -1, -1).contiguous()
        Z_b = Z0.unsqueeze(0).expand(B, -1, -1, -1).contiguous()
        id_grid = torch.stack([X_b, Y_b, Z_b], dim=-1)  # (B, D, H, W, 3)

        # --- Stage 1: Coarse-to-Meso Symplectic (+ optional Moser) Alignment ---
        b1 = self._encode(moving, fixed)
        c1 = self.coeff_head(b1)

        if self.enable_moser:
            dc1 = self.moser_coeff_head(b1)
            x1, y1, z1 = self._apply_moser(X_b, Y_b, Z_b, dc1, inverse=False)
        else:
            dc1 = None
            x1, y1, z1 = X_b, Y_b, Z_b

        x1_def, y1_def, z1_def = self._integrate_symplectic_shear(x1, y1, z1, c1, inverse=False)

        # --- Stage 2 (Optional Cascaded Refinement): Residual Symplectic Alignment (Psi = S2 o S1 o M1) ---
        # Moser acts strictly on [-1, 1]^3 before volume-preserving symplectic stages so Mobius domain [-1, 1]^3 holds identically.
        if self.cascade_stages > 1:
            grid_1 = torch.stack([x1_def, y1_def, z1_def], dim=-1)
            warped_1 = F.grid_sample(
                moving_f, grid_1, mode="bilinear", padding_mode="border", align_corners=True
            )
            b2 = self._encode(warped_1.to(dtype=moving.dtype), fixed)
            c2 = self.refine_coeff_head(b2)

            X_def, Y_def, Z_def = self._integrate_symplectic_shear(x1_def, y1_def, z1_def, c2, inverse=False)
            coeffs = torch.cat([c1, c2], dim=1)
        else:
            c2 = None
            X_def, Y_def, Z_def = x1_def, y1_def, z1_def
            coeffs = c1

        deformed_grid = torch.stack([X_def, Y_def, Z_def], dim=-1)  # (B, D, H, W, 3)
        warped = F.grid_sample(
            moving_f,
            deformed_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True
        )
        displacement = (deformed_grid - id_grid).permute(0, 4, 1, 2, 3)  # (B, 3, D, H, W)

        output = {
            "warped": warped,
            "grid": deformed_grid,
            "displacement": displacement,
            "coeffs": coeffs
        }
        if self.enable_moser and dc1 is not None:
            output["density_coeffs"] = dc1

        # Exact Analytical Closed-Form Inverse: T^{-1} = M1^{-1} o S1^{-1} o S2^{-1}
        if return_inverse:
            xi, yi, zi = X_b, Y_b, Z_b
            if self.cascade_stages > 1 and c2 is not None:
                xi, yi, zi = self._integrate_symplectic_shear(xi, yi, zi, c2, inverse=True)

            xi, yi, zi = self._integrate_symplectic_shear(xi, yi, zi, c1, inverse=True)
            if self.enable_moser and dc1 is not None:
                xi, yi, zi = self._apply_moser(xi, yi, zi, dc1, inverse=True)

            grid_inv = torch.stack([xi, yi, zi], dim=-1)
            fixed_f = fixed.to(dtype=coord_dtype)
            warped_inv = F.grid_sample(
                fixed_f,
                grid_inv,
                mode="bilinear",
                padding_mode="border",
                align_corners=True
            )
            disp_inv = (grid_inv - id_grid).permute(0, 4, 1, 2, 3)
            output["warped_inverse"] = warped_inv
            output["grid_inverse"] = grid_inv
            output["displacement_inverse"] = disp_inv

        return output

    @torch.no_grad()
    def predict_coeffs(
        self,
        moving: torch.Tensor,
        fixed: torch.Tensor,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Predicts initial Lie-algebraic Hamiltonian & Moser coefficients without gradient tracking."""
        B, _, D, H, W = moving.shape
        device = moving.device
        coord_dtype = torch.float64 if moving.dtype == torch.float64 else torch.float32
        moving_f = moving.to(dtype=coord_dtype)

        X0, Y0, Z0 = create_normalized_grid_3d((D, H, W), device=device, dtype=coord_dtype)
        X_b = X0.unsqueeze(0).expand(B, -1, -1, -1).contiguous()
        Y_b = Y0.unsqueeze(0).expand(B, -1, -1, -1).contiguous()
        Z_b = Z0.unsqueeze(0).expand(B, -1, -1, -1).contiguous()

        b1 = self._encode(moving, fixed)
        c1 = self.coeff_head(b1)
        if self.enable_moser:
            dc1 = self.moser_coeff_head(b1)
            x1, y1, z1 = self._apply_moser(X_b, Y_b, Z_b, dc1, inverse=False)
        else:
            dc1 = None
            x1, y1, z1 = X_b, Y_b, Z_b

        x1_def, y1_def, z1_def = self._integrate_symplectic_shear(x1, y1, z1, c1, inverse=False)
        if self.cascade_stages > 1:
            grid_1 = torch.stack([x1_def, y1_def, z1_def], dim=-1)
            warped_1 = F.grid_sample(moving_f, grid_1, mode="bilinear", padding_mode="border", align_corners=True)
            b2 = self._encode(warped_1.to(dtype=moving.dtype), fixed)
            c2 = self.refine_coeff_head(b2)
        else:
            c2 = None

        return {"c1": c1.float(), "c2": c2.float() if c2 is not None else None, "dc1": dc1.float() if dc1 is not None else None}

    def integrate_from_coeffs(
        self,
        grid_shape: Tuple[int, int, int],
        c1: torch.Tensor,
        c2: Optional[torch.Tensor] = None,
        dc1: Optional[torch.Tensor] = None,
        inverse: bool = False,
    ) -> torch.Tensor:
        """Integrates forward (or exact analytical inverse) sampling grid directly from Lie coefficients."""
        D, H, W = grid_shape
        B = c1.shape[0]
        device = c1.device
        coord_dtype = torch.float64 if c1.dtype == torch.float64 else torch.float32
        X0, Y0, Z0 = create_normalized_grid_3d((D, H, W), device=device, dtype=coord_dtype)
        X_b = X0.unsqueeze(0).expand(B, -1, -1, -1).contiguous()
        Y_b = Y0.unsqueeze(0).expand(B, -1, -1, -1).contiguous()
        Z_b = Z0.unsqueeze(0).expand(B, -1, -1, -1).contiguous()

        if not inverse:
            if self.enable_moser and dc1 is not None:
                x1, y1, z1 = self._apply_moser(X_b, Y_b, Z_b, dc1, inverse=False)
            else:
                x1, y1, z1 = X_b, Y_b, Z_b
            x1, y1, z1 = self._integrate_symplectic_shear(x1, y1, z1, c1, inverse=False)
            if self.cascade_stages > 1 and c2 is not None:
                x1, y1, z1 = self._integrate_symplectic_shear(x1, y1, z1, c2, inverse=False)
            return torch.stack([x1, y1, z1], dim=-1)
        else:
            xi, yi, zi = X_b, Y_b, Z_b
            if self.cascade_stages > 1 and c2 is not None:
                xi, yi, zi = self._integrate_symplectic_shear(xi, yi, zi, c2, inverse=True)
            xi, yi, zi = self._integrate_symplectic_shear(xi, yi, zi, c1, inverse=True)
            if self.enable_moser and dc1 is not None:
                xi, yi, zi = self._apply_moser(xi, yi, zi, dc1, inverse=True)
            return torch.stack([xi, yi, zi], dim=-1)
