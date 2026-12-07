# -*- coding: utf-8 -*-
"""Comprehensive Test Suite for SymplNet Foundation Model and Clinical Pipeline."""

import pytest
import numpy as np
import torch
import nibabel as nib
from pathlib import Path
import tempfile

import sympldiff as sd
from sympldiff.models import SymplNet3D
from sympldiff.losses import (
    LNCCLoss3D,
    MINDLoss3D,
    InverseConsistencyLoss,
    AnatomicalDiceLoss,
    HamiltonianSobolevLoss,
    CompositeFoundationLoss,
)
from sympldiff.data import (
    preprocess_clinical_mri,
    conformal_resample_3d,
    adaptive_zscore_standardize,
    compute_morphological_brain_mask,
    AdversarialClinicalAugmentation,
    SyntheticClinicalBrainDataset,
    generate_synthetic_3d_brain,
)
from sympldiff.metrics import (
    compute_finite_difference_jacobian_det_3d,
    compute_folding_percentage,
)


def test_synthetic_brain_generator():
    """Verifies multi-compartment anatomical brain phantom generation."""
    img, seg = generate_synthetic_3d_brain(shape=(32, 32, 32), atrophy_factor=0.2, seed=42)
    assert img.shape == (32, 32, 32)
    assert seg.shape == (32, 32, 32)
    assert np.min(img) >= 0.0
    assert np.max(img) <= 1.0
    # Check classes (0: bg, 1: csf, 2: gm, 3: wm)
    classes = set(np.unique(seg))
    assert 1 in classes and 2 in classes and 3 in classes


def test_clinical_preprocessing_and_qc():
    """Verifies conformal resampling, adaptive z-score, cranial masking, and QC reporting."""
    raw_img, _ = generate_synthetic_3d_brain(shape=(40, 48, 40), seed=123)
    norm_vol, mask, qc = preprocess_clinical_mri(
        volume=raw_img,
        current_spacing=(1.2, 1.0, 1.2),
        target_spacing=(1.0, 1.0, 1.0),
        target_shape=(32, 32, 32),
        apply_skull_strip=True,
        patient_id="test_sub_01"
    )
    assert norm_vol.shape == (32, 32, 32)
    assert mask.shape == (32, 32, 32)
    assert qc.patient_id == "test_sub_01"
    assert qc.has_nans is False
    assert qc.status in ("PASS", "WARN")


def test_adversarial_augmentations():
    """Verifies RF bias field, k-space ghosting, spikes, and contrast jitter."""
    aug = AdversarialClinicalAugmentation(bias_p=1.0, ghost_p=1.0, spike_p=1.0, contrast_p=1.0)
    x = torch.rand(2, 1, 16, 16, 16)
    out = aug(x)
    assert out.shape == (2, 1, 16, 16, 16)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


def test_symplnet3d_forward_backward():
    """Verifies SymplNet3D forward pass, displacement generation, and end-to-end backprop."""
    model = SymplNet3D(base_channels=8, steps=2, freqs=(1, 2))
    moving = torch.rand(2, 1, 16, 16, 16, requires_grad=True)
    fixed = torch.rand(2, 1, 16, 16, 16)

    out = model(moving, fixed, return_inverse=True)
    assert out["warped"].shape == (2, 1, 16, 16, 16)
    assert out["displacement"].shape == (2, 3, 16, 16, 16)
    assert out["grid"].shape == (2, 16, 16, 16, 3)
    assert out["warped_inverse"].shape == (2, 1, 16, 16, 16)
    assert out["coeffs"].shape == (2, 2, 6, 2, 2, 4)

    loss = out["warped"].sum()
    loss.backward()
    assert moving.grad is not None


def test_symplnet3d_strict_zero_folding_guarantee():
    """Strictly validates the fundamental theorem: zero singular folding (det(J) > 0)."""
    torch.manual_seed(42)
    model = SymplNet3D(base_channels=8, steps=3, freqs=(1, 2))
    # Perturb coefficients to simulate large anatomical deformations
    torch.nn.init.normal_(model.coeff_head.fc[-1].weight, std=0.08)
    torch.nn.init.normal_(model.coeff_head.fc[-1].bias, std=0.08)

    moving = torch.rand(1, 1, 24, 24, 24)
    fixed = torch.rand(1, 1, 24, 24, 24)

    with torch.no_grad():
        out = model(moving, fixed)
        grid_np = out["grid"][0].cpu().numpy()

    # Coordinates: Axis 0=Z, Axis 1=Y, Axis 2=X
    Z_def = grid_np[..., 2]
    Y_def = grid_np[..., 1]
    X_def = grid_np[..., 0]
    D, H, W = Z_def.shape
    spacing = (2.0 / (D - 1), 2.0 / (H - 1), 2.0 / (W - 1))

    det_J = compute_finite_difference_jacobian_det_3d(Z_def, Y_def, X_def, spacing)
    folding_pct = compute_folding_percentage(det_J)
    min_det = float(np.min(det_J))

    assert min_det > 0.0, f"Singular folding detected! Minimum det(J)={min_det}"
    assert folding_pct == 0.0, f"Folding percentage non-zero: {folding_pct}%"


def test_composite_foundation_loss():
    """Verifies LNCC, MIND, Inverse-Consistency, and Sobolev losses."""
    loss_fn = CompositeFoundationLoss(
        weight_lncc=1.0,
        weight_mind=0.2,
        weight_inverse=0.5,
        weight_dice=0.5,
        weight_sobolev=0.01
    )
    warped = torch.rand(2, 1, 16, 16, 16, requires_grad=True)
    fixed = torch.rand(2, 1, 16, 16, 16)
    coeffs = torch.randn(2, 2, 6, 2, 2, 4, requires_grad=True)
    grid_fwd = torch.rand(2, 16, 16, 16, 3)
    grid_inv = torch.rand(2, 16, 16, 16, 3)

    losses = loss_fn(warped, fixed, coeffs, grid_fwd, grid_inv)
    assert "lncc" in losses
    assert "mind" in losses
    assert "inverse" in losses
    assert "sobolev" in losses
    assert "total" in losses

    losses["total"].backward()
    assert warped.grad is not None
    assert coeffs.grad is not None


def test_high_level_api_register():
    """Verifies sd.register() one-liner with NIfTI files on disk."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        m_path = tmp_path / "moving.nii.gz"
        f_path = tmp_path / "fixed.nii.gz"
        out_path = tmp_path / "warped.nii.gz"
        disp_path = tmp_path / "disp.nii.gz"

        m_vol, _ = generate_synthetic_3d_brain(shape=(32, 32, 32), seed=1)
        f_vol, _ = generate_synthetic_3d_brain(shape=(32, 32, 32), seed=2)

        nib.save(nib.Nifti1Image(m_vol, np.eye(4)), str(m_path))
        nib.save(nib.Nifti1Image(f_vol, np.eye(4)), str(f_path))

        # Register using high-level API
        warped, disp = sd.register(
            moving=m_path,
            fixed=f_path,
            device="cpu",
            target_shape=(32, 32, 32),
            output_path=out_path,
            field_path=disp_path
        )

        assert warped.shape == (32, 32, 32)
        assert disp.shape == (3, 32, 32, 32)
        assert out_path.exists()
        assert disp_path.exists()


def test_symplnet3d_moser_cascaded_invertibility_and_zero_folding():
    """Verifies Moser-coupled cascaded SymplNet3D has exact zero folding, exact inverse, and active gradients."""
    torch.manual_seed(7)
    model = SymplNet3D(
        base_channels=8,
        steps=4,
        freqs=(1, 2, 3),
        enable_moser=True,
        cascade_stages=2,
        hidden_dim=64,
        pool_size=2,
        proj_channels=16,
    ).double()

    for head in [model.coeff_head, model.refine_coeff_head, model.moser_coeff_head]:
        torch.nn.init.normal_(head.fc[-1].weight, std=0.02)
        torch.nn.init.normal_(head.fc[-1].bias, std=0.02)

    m_np, m_seg_np = generate_synthetic_3d_brain(shape=(20, 20, 20), atrophy_factor=0.1, seed=11)
    f_np, f_seg_np = generate_synthetic_3d_brain(shape=(20, 20, 20), atrophy_factor=0.6, seed=12)
    moving = torch.from_numpy(m_np).double().unsqueeze(0).unsqueeze(0)
    fixed = torch.from_numpy(f_np).double().unsqueeze(0).unsqueeze(0)

    out = model(moving, fixed, return_inverse=True)
    assert out["coeffs"].shape == (1, 4, 6, 3, 3, 4)
    assert out["density_coeffs"].shape == (1, 3, 3, 3, 4)

    # 1. Zero folding & compressible det(J) variation check
    grid_np = out["grid"][0].detach().numpy()
    D, H, W = grid_np.shape[:3]
    spacing = (2.0 / (D - 1), 2.0 / (H - 1), 2.0 / (W - 1))
    det_J = compute_finite_difference_jacobian_det_3d(
        grid_np[..., 2], grid_np[..., 1], grid_np[..., 0], spacing
    )
    assert float(np.min(det_J)) > 0.0
    assert compute_folding_percentage(det_J) == 0.0
    assert float(np.max(det_J) - np.min(det_J)) > 1e-2

    # 2. Exact closed-form compositional inverse recovery of deformed coordinates
    c1 = out["coeffs"][:, :model.steps_s1]
    c2 = out["coeffs"][:, model.steps_s1:]
    dc1 = out["density_coeffs"]
    xi, yi, zi = grid_np[..., 0], grid_np[..., 1], grid_np[..., 2]
    t_x = torch.from_numpy(xi).unsqueeze(0).double()
    t_y = torch.from_numpy(yi).unsqueeze(0).double()
    t_z = torch.from_numpy(zi).unsqueeze(0).double()
    with torch.no_grad():
        t_x, t_y, t_z = model._integrate_symplectic_shear(t_x, t_y, t_z, c2, inverse=True)
        t_x, t_y, t_z = model._integrate_symplectic_shear(t_x, t_y, t_z, c1, inverse=True)
        t_x, t_y, t_z = model._apply_moser(t_x, t_y, t_z, dc1, inverse=True)

    X0, Y0, Z0 = sd.create_normalized_grid_3d((D, H, W), dtype=torch.float64)
    inv_err = max(
        torch.max(torch.abs(t_x[0] - X0)).item(),
        torch.max(torch.abs(t_y[0] - Y0)).item(),
        torch.max(torch.abs(t_z[0] - Z0)).item(),
    )
    assert inv_err < 1e-12

    # 3. End-to-end gradient flow into both Moser, Symplectic, and CNN stem
    loss_fn = CompositeFoundationLoss(freqs=(1, 2, 3))
    losses = loss_fn(
        out["warped"], fixed, out["coeffs"], out["grid"], out["grid_inverse"],
        density_coeffs=out["density_coeffs"]
    )
    losses["total"].backward()
    assert model.stem.conv.weight.grad is not None
    assert model.coeff_head.fc[-1].weight.grad is not None
    assert model.moser_coeff_head.fc[-1].weight.grad is not None
    assert float(model.stem.conv.weight.grad.abs().sum().item()) > 0.0


def test_batched_reversible_autograd_equivalence():
    """Verifies batched ReversibleSymplecticCurlFunction matches unrolled backward to < 1e-12."""
    from sympldiff.autograd import ReversibleSymplecticCurlFunction
    from sympldiff.operators import eval_sobolev_stream_2d_torch

    torch.manual_seed(99)
    dtype = torch.float64
    u = torch.linspace(-0.7, 0.7, 6, dtype=dtype)
    Z, Y, X = torch.meshgrid(u, u, u, indexing="ij")
    Xb = X.unsqueeze(0).expand(2, -1, -1, -1).clone()
    Yb = Y.unsqueeze(0).expand(2, -1, -1, -1).clone()
    Zb = Z.unsqueeze(0).expand(2, -1, -1, -1).clone()

    coeffs_rev = (torch.randn(2, 2, 6, 3, 3, 4, dtype=dtype) * 0.08).requires_grad_(True)
    coeffs_ref = coeffs_rev.detach().clone().requires_grad_(True)
    freqs = (1, 2, 3)

    xr, yr, zr = ReversibleSymplecticCurlFunction.apply(
        Xb, Yb, Zb, coeffs_rev, freqs, 1.0, "compact_dirichlet", (1.0, 1.0, 1.0), True, 0.15, False
    )
    (xr ** 2 + yr ** 2 + zr ** 2).sum().backward()

    # Unrolled reference per batch element
    x, y, z = Xb.clone(), Yb.clone(), Zb.clone()
    schedule = [(s, 0.5) for s in range(6)] + [(s, 0.5) for s in reversed(range(6))]
    for step in range(2):
        for s_idx, dt_s in schedule:
            c_s = coeffs_ref[:, step, s_idx]
            if s_idx == 0:
                y = y + dt_s * eval_sobolev_stream_2d_torch(x, z, c_s, freqs, "compact_dirichlet", 1.0, 0.15)
            elif s_idx == 1:
                z = z + dt_s * eval_sobolev_stream_2d_torch(x, y, c_s, freqs, "compact_dirichlet", 1.0, 0.15)
            elif s_idx == 2:
                z = z + dt_s * eval_sobolev_stream_2d_torch(y, x, c_s, freqs, "compact_dirichlet", 1.0, 0.15)
            elif s_idx == 3:
                x = x + dt_s * eval_sobolev_stream_2d_torch(y, z, c_s, freqs, "compact_dirichlet", 1.0, 0.15)
            elif s_idx == 4:
                x = x + dt_s * eval_sobolev_stream_2d_torch(z, y, c_s, freqs, "compact_dirichlet", 1.0, 0.15)
            elif s_idx == 5:
                y = y + dt_s * eval_sobolev_stream_2d_torch(z, x, c_s, freqs, "compact_dirichlet", 1.0, 0.15)
    (x ** 2 + y ** 2 + z ** 2).sum().backward()

    assert torch.max(torch.abs(xr - x)).item() < 1e-13
    assert torch.max(torch.abs(coeffs_rev.grad - coeffs_ref.grad)).item() < 1e-12


def test_symplnet3d_fast_stem_non_strang_foundation_config():
    """Verifies fast_stem=True + strang_symmetric=False foundation topology preserves zero folding & invertibility."""
    torch.manual_seed(17)
    model = SymplNet3D(
        base_channels=8,
        steps=2,
        freqs=(1, 2, 3, 4),
        strang_symmetric=False,
        fast_stem=True,
        enable_moser=True,
        cascade_stages=2,
        hidden_dim=64,
        pool_size=2,
        proj_channels=16,
    ).double()
    for head in [model.coeff_head, model.refine_coeff_head, model.moser_coeff_head]:
        torch.nn.init.normal_(head.fc[-1].weight, std=0.02)
        torch.nn.init.normal_(head.fc[-1].bias, std=0.02)

    m_np, _ = generate_synthetic_3d_brain(shape=(24, 24, 24), atrophy_factor=0.1, seed=3)
    f_np, _ = generate_synthetic_3d_brain(shape=(24, 24, 24), atrophy_factor=0.5, seed=4)
    moving = torch.from_numpy(m_np).double()[None, None]
    fixed = torch.from_numpy(f_np).double()[None, None]

    out = model(moving, fixed, return_inverse=True)
    assert out["coeffs"].shape == (1, 2, 6, 4, 4, 4)

    grid_np = out["grid"][0].detach().numpy()
    sp = (2.0 / 23.0,) * 3
    det_J = compute_finite_difference_jacobian_det_3d(grid_np[..., 2], grid_np[..., 1], grid_np[..., 0], sp)
    assert float(np.min(det_J)) > 0.0
    assert compute_folding_percentage(det_J) == 0.0

    # Exact closed-form inverse check
    c1 = out["coeffs"][:, :model.steps_s1]
    c2 = out["coeffs"][:, model.steps_s1:]
    dc1 = out["density_coeffs"]
    tx = torch.from_numpy(grid_np[..., 0]).unsqueeze(0).double()
    ty = torch.from_numpy(grid_np[..., 1]).unsqueeze(0).double()
    tz = torch.from_numpy(grid_np[..., 2]).unsqueeze(0).double()
    with torch.no_grad():
        tx, ty, tz = model._integrate_symplectic_shear(tx, ty, tz, c2, inverse=True)
        tx, ty, tz = model._integrate_symplectic_shear(tx, ty, tz, c1, inverse=True)
        tx, ty, tz = model._apply_moser(tx, ty, tz, dc1, inverse=True)
    X0, Y0, Z0 = sd.create_normalized_grid_3d((24, 24, 24), dtype=torch.float64)
    inv_err = max(
        torch.max(torch.abs(tx[0] - X0)).item(),
        torch.max(torch.abs(ty[0] - Y0)).item(),
        torch.max(torch.abs(tz[0] - Z0)).item(),
    )
    assert inv_err < 1e-12

    out["warped"].sum().backward()
    assert model.stem.conv.weight.grad is not None
