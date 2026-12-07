# -*- coding: utf-8 -*-
"""Comprehensive Production, Universalization & Edge-Case Verification Suite for sympldiff."""

import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
import nibabel as nib
import pytest

import sympldiff as sd
from sympldiff.losses import MultiScaleLNCCLoss3D, CompositeFoundationLoss
from sympldiff.data import (
    SynthContrastFromAseg3D,
    conform_brain_to_canonical_grid,
    generate_synthetic_3d_brain,
)
from sympldiff.metrics import compute_finite_difference_jacobian_det_3d, compute_folding_percentage


def test_multiscale_lncc_and_composite_loss():
    """Verifies MultiScaleLNCCLoss3D and tuple-configured CompositeFoundationLoss gradients."""
    ms_lncc = MultiScaleLNCCLoss3D(win_sizes=(5, 9), weights=(0.45, 0.55))
    loss_fn = CompositeFoundationLoss(
        weight_lncc=1.0,
        weight_mind=0.25,
        weight_inverse=0.3,
        weight_dice=0.0,
        weight_sobolev=0.01,
        lncc_win_size=(5, 9),
        freqs=(1, 2),
    )

    x = torch.rand(1, 1, 20, 20, 20, requires_grad=True)
    y = torch.rand(1, 1, 20, 20, 20)
    coeffs = torch.randn(1, 2, 6, 2, 2, 4, requires_grad=True)

    val_ms = ms_lncc(x, y)
    assert torch.isfinite(val_ms) and 0.0 <= float(val_ms.item()) <= 1.01

    out = loss_fn(warped=x, fixed=y, coeffs=coeffs)
    assert torch.isfinite(out["total"])
    out["total"].backward()
    assert x.grad is not None and torch.all(torch.isfinite(x.grad))
    assert coeffs.grad is not None and torch.all(torch.isfinite(coeffs.grad))


def test_synth_contrast_from_aseg3d():
    """Verifies SynthContrastFromAseg3D generates finite arbitrary modalities in [0, 1]."""
    _, seg = generate_synthetic_3d_brain(shape=(32, 32, 32), seed=42)
    seg_t = torch.from_numpy(seg).long().unsqueeze(0).unsqueeze(0)
    synth_fn = SynthContrastFromAseg3D(bg_signal_p=0.5, bias_p=1.0, thick_slice_p=0.5)

    v1 = synth_fn(seg_t)
    v2 = synth_fn(seg_t)
    assert v1.shape == (1, 1, 32, 32, 32)
    assert torch.all(torch.isfinite(v1))
    assert 0.0 <= float(v1.min()) and float(v1.max()) <= 1.0
    # Two independent draws should synthesize distinct contrasts
    assert float(torch.mean(torch.abs(v1 - v2)).item()) > 0.01

    # Fallback when segmentation is all zero
    empty_seg = torch.zeros_like(seg_t)
    fb = torch.full_like(v1, 0.33)
    v_fb = synth_fn(empty_seg, fallback_vol=fb)
    assert torch.allclose(v_fb, fb)


def test_conform_transform_roundtrip_exact():
    """Verifies conform_brain_to_canonical_grid returns consistent affine coordinate metadata."""
    vol, seg = generate_synthetic_3d_brain(shape=(40, 48, 36), seed=10)
    v_prep, seg_prep, tf = conform_brain_to_canonical_grid(
        vol, current_spacing=(1.0, 1.0, 1.0), target_shape=(32, 32, 32), seg=seg, return_transform=True
    )
    assert v_prep.shape == (32, 32, 32)
    assert seg_prep.shape == (32, 32, 32)
    assert tf["native_shape"] == (40, 48, 36)
    assert tf["target_shape"] == (32, 32, 32)
    ax, ay, az = tf["scale_xyz"]
    assert ax > 0.0 and ay > 0.0 and az > 0.0


def test_auto_skull_strip_heuristic():
    """Verifies auto skull-strip activates on non-zero raw scans and preserves pre-stripped scans."""
    vol, _ = generate_synthetic_3d_brain(shape=(32, 32, 32), seed=5)
    # Pre-stripped scan (dark borders & zero background)
    _, tf_clean = conform_brain_to_canonical_grid(
        vol, target_shape=(32, 32, 32), apply_skull_strip="auto", return_transform=True
    )
    assert tf_clean["skull_stripped"] is False

    # Simulated unstripped raw scan (bright outer skull/neck signal & noisy air)
    raw_head = vol.copy() + 0.25
    raw_head[0:3, :, :] = 0.8
    raw_head[:, 0:2, :] = 0.7
    _, tf_raw = conform_brain_to_canonical_grid(
        raw_head, target_shape=(32, 32, 32), apply_skull_strip="auto", return_transform=True
    )
    assert tf_raw["skull_stripped"] is True


def test_native_space_asymmetric_nifti_registration():
    """Verifies different shapes, non-identity affines, exact fixed native grid output & seg propagation."""
    m_vol, m_seg = generate_synthetic_3d_brain(shape=(36, 44, 32), atrophy_factor=0.1, seed=21)
    f_vol, f_seg = generate_synthetic_3d_brain(shape=(40, 36, 48), atrophy_factor=0.5, seed=22)

    # Distinct LPI vs RAS affines with non-isotropic voxel sizes
    aff_m = np.diag([-1.1, -1.0, 1.2, 1.0])
    aff_f = np.diag([1.0, 1.2, 1.0, 1.0])
    aff_f[:3, 3] = [10.0, -5.0, 3.0]

    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        mp, msp = tp / "m.nii.gz", tp / "m_seg.nii.gz"
        fp = tp / "f.nii.gz"
        op, fp_out, sp_out = tp / "warped.nii.gz", tp / "disp.nii.gz", tp / "warped_seg.nii.gz"

        nib.save(nib.Nifti1Image(m_vol, aff_m), str(mp))
        nib.save(nib.Nifti1Image(m_seg.astype(np.int16), aff_m), str(msp))
        nib.save(nib.Nifti1Image(f_vol, aff_f), str(fp))

        # Use small fast untrained model so test completes quickly on CPU
        net = sd.SymplNet3D(base_channels=8, steps=2, freqs=(1, 2), enable_moser=True, fast_stem=True)
        details = sd.register(
            moving=mp,
            fixed=fp,
            model=net,
            pretrained=False,
            device="cpu",
            target_shape=(24, 24, 24),
            return_native_space=True,
            moving_seg=msp,
            output_seg_path=sp_out,
            output_path=op,
            field_path=fp_out,
            return_details=True,
        )

        warped = details["warped"]
        disp = details["displacement"]
        w_seg = details["warped_seg"]

        assert warped.shape == (40, 36, 48)
        assert disp.shape == (3, 40, 36, 48)
        assert w_seg.shape == (40, 36, 48)
        # Integer labels strictly preserved
        assert set(np.unique(w_seg).tolist()).issubset(set(np.unique(m_seg).tolist()))

        # Saved NIfTI headers & shapes match fixed image
        saved_img = nib.load(str(op))
        assert saved_img.shape == (40, 36, 48)
        assert np.allclose(saved_img.affine, aff_f, atol=1e-4)
        assert Path(sp_out).exists() and Path(fp_out).exists()

        # Verify native-space deformation has zero singular folding
        D, H, W = warped.shape
        gz, gy, gx = np.linspace(-1.0, 1.0, D), np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W)
        Z, Y, X = np.meshgrid(gz, gy, gx, indexing="ij")
        sp = (2.0 / (D - 1), 2.0 / (H - 1), 2.0 / (W - 1))
        det_j = compute_finite_difference_jacobian_det_3d(Z + disp[2], Y + disp[1], X + disp[0], sp)
        assert float(np.min(det_j)) > 0.0
        assert compute_folding_percentage(det_j) == 0.0


def test_apply_deformation_helper():
    """Verifies standalone sd.apply_deformation handles volumes and integer label maps."""
    vol, seg = generate_synthetic_3d_brain(shape=(28, 28, 28), seed=9)
    zero_disp = np.zeros((3, 28, 28, 28), dtype=np.float32)

    w_vol = sd.apply_deformation(vol, zero_disp, mode="bilinear", device="cpu")
    w_seg = sd.apply_deformation(seg, zero_disp, mode="nearest", device="cpu")
    assert np.allclose(w_vol, vol, atol=1e-4)
    assert np.array_equal(w_seg, seg)


def test_corrupt_and_atypical_inputs_resilience():
    """Fuzz-tests NaN/Inf, integer dtypes, 5D torch tensors, and all-zero empty volumes."""
    net = sd.SymplNet3D(base_channels=8, steps=2, freqs=(1, 2), enable_moser=True, fast_stem=True)

    # 1. NaN / Inf + float64
    m = np.random.RandomState(1).rand(24, 24, 24).astype(np.float64)
    f = np.random.RandomState(2).rand(24, 24, 24).astype(np.float64)
    m[0, 0, 0] = np.nan
    m[1, 1, 1] = np.inf
    f[2, 2, 2] = -np.inf
    w, d = sd.register(m, f, model=net, pretrained=False, device="cpu", target_shape=(20, 20, 20))
    assert np.all(np.isfinite(w)) and np.all(np.isfinite(d))

    # 2. uint8 and 5D torch Tensor
    m_u8 = (np.random.RandomState(3).rand(24, 24, 24) * 255).astype(np.uint8)
    f_5d = torch.rand(1, 1, 24, 24, 24)
    w2, d2 = sd.register(m_u8, f_5d, model=net, pretrained=False, device="cpu", target_shape=(20, 20, 20))
    assert w2.shape == (24, 24, 24) and d2.shape == (3, 24, 24, 24)

    # 3. Empty all-zero volume (must not crash or produce NaN)
    zeros = np.zeros((24, 24, 24), dtype=np.float32)
    w3, d3 = sd.register(zeros, zeros, model=net, pretrained=False, device="cpu", target_shape=(20, 20, 20))
    assert np.all(np.isfinite(w3)) and np.allclose(d3, 0.0, atol=1e-2)


def test_test_time_lie_refinement_tta():
    """Verifies refine_steps > 0 optimizes alignment inside the diffeomorphic Lie group with zero folding."""
    m_np, _ = generate_synthetic_3d_brain(shape=(24, 24, 24), atrophy_factor=0.05, seed=31)
    f_np, _ = generate_synthetic_3d_brain(shape=(24, 24, 24), atrophy_factor=0.65, seed=32)

    net = sd.SymplNet3D(base_channels=8, steps=2, freqs=(1, 2), enable_moser=True, fast_stem=True)
    details = sd.register(
        moving=m_np,
        fixed=f_np,
        model=net,
        pretrained=False,
        device="cpu",
        target_shape=(24, 24, 24),
        refine_steps=4,
        return_details=True,
    )
    disp = details["displacement"]
    D, H, W = m_np.shape
    gz, gy, gx = np.linspace(-1.0, 1.0, D), np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W)
    Z, Y, X = np.meshgrid(gz, gy, gx, indexing="ij")
    sp = (2.0 / (D - 1), 2.0 / (H - 1), 2.0 / (W - 1))
    det_j = compute_finite_difference_jacobian_det_3d(Z + disp[2], Y + disp[1], X + disp[0], sp)
    assert float(np.min(det_j)) > 0.0
    assert compute_folding_percentage(det_j) == 0.0
    assert "displacement_inverse_canonical" in details


def test_cli_end_to_end_invocation(monkeypatch):
    """Verifies sympldiff CLI entrypoint handles full flags and writes NIfTI outputs."""
    from sympldiff.cli import main as cli_main

    m_vol, m_seg = generate_synthetic_3d_brain(shape=(32, 32, 32), seed=101)
    f_vol, _ = generate_synthetic_3d_brain(shape=(32, 32, 32), seed=102)

    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        mp, msp, fp = tp / "m.nii.gz", tp / "mseg.nii.gz", tp / "f.nii.gz"
        op, op_seg, fld = tp / "out.nii.gz", tp / "out_seg.nii.gz", tp / "field.nii.gz"
        nib.save(nib.Nifti1Image(m_vol, np.eye(4)), str(mp))
        nib.save(nib.Nifti1Image(m_seg.astype(np.int16), np.eye(4)), str(msp))
        nib.save(nib.Nifti1Image(f_vol, np.eye(4)), str(fp))

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "sympldiff-register",
                str(mp),
                str(fp),
                "-o", str(op),
                "--field", str(fld),
                "--moving-seg", str(msp),
                "--output-seg", str(op_seg),
                "--device", "cpu",
                "--shape", "32", "32", "32",
                "--skull-strip", "auto",
            ],
        )
        with pytest.raises(SystemExit) as exc:
            cli_main()
        assert exc.value.code == 0
        assert op.exists() and op_seg.exists() and fld.exists()


def test_otsu_3d_threshold_and_morphological_mask():
    """Verifies exact Otsu 3D threshold separates bimodal tissue intensities cleanly."""
    from sympldiff.data import compute_otsu_threshold_3d, compute_morphological_brain_mask

    rng = np.random.RandomState(123)
    bg = rng.normal(0.10, 0.02, size=5000).clip(0.01, 0.25)
    fg = rng.normal(0.78, 0.05, size=5000).clip(0.55, 1.0)
    vals = np.concatenate([bg, fg])
    t = compute_otsu_threshold_3d(vals)
    assert 0.25 < t < 0.60

    vol, _ = generate_synthetic_3d_brain(shape=(32, 32, 32), seed=8)
    mask = compute_morphological_brain_mask(vol)
    assert mask.shape == vol.shape and mask.dtype == bool
    assert 0.05 < float(np.mean(mask)) < 0.85


def test_rigid_principal_axes_rotation_and_translation_recovery():
    """Verifies align_rigid_principal_axes_3d recovers 3D rotation + translation with SO(3) det=+1."""
    import torch.nn.functional as F
    from sympldiff.data import align_rigid_principal_axes_3d

    # Create asymmetric 3D phantom so orientation is unambiguous
    f = np.zeros((40, 40, 40), dtype=np.float32)
    f[10:30, 12:28, 14:26] = 0.7
    f[12:18, 14:22, 16:24] = 1.0
    f[22:28, 20:26, 15:21] = 0.45

    # Rotate 18 degrees around Z and shift
    ang = np.deg2rad(18.0)
    c, s = float(np.cos(ang)), float(np.sin(ang))
    theta_fwd = torch.tensor([[[c, -s, 0.0, 0.12], [s, c, 0.0, -0.10], [0.0, 0.0, 1.0, 0.05]]], dtype=torch.float32)
    f_t = torch.from_numpy(f).unsqueeze(0).unsqueeze(0)
    grid = F.affine_grid(theta_fwd, f_t.shape, align_corners=True)
    m = F.grid_sample(f_t, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0].numpy()

    def ncc(a, b):
        az = a.ravel() - float(np.mean(a))
        bz = b.ravel() - float(np.mean(b))
        return float(np.dot(az, bz) / ((np.linalg.norm(az) * np.linalg.norm(bz)) + 1e-8))

    ncc_before = ncc(m, f)
    m_aligned, theta_rec = align_rigid_principal_axes_3d(m, f, refine_angles=True)
    ncc_after = ncc(m_aligned, f)
    assert ncc_after > ncc_before + 0.15
    assert abs(float(np.linalg.det(theta_rec[:3, :3])) - 1.0) < 1e-4


def test_warp_segmentation_and_native_return_inverse():
    """Verifies sd.warp_segmentation and sd.register(return_inverse=True) in asymmetric native grids."""
    m_vol, m_seg = generate_synthetic_3d_brain(shape=(36, 40, 32), atrophy_factor=0.1, seed=51)
    f_vol, _ = generate_synthetic_3d_brain(shape=(32, 36, 40), atrophy_factor=0.5, seed=52)
    net = sd.SymplNet3D(base_channels=8, steps=2, freqs=(1, 2), enable_moser=True, fast_stem=True)

    warped, disp, disp_inv = sd.register(
        m_vol, f_vol, model=net, pretrained=False, device="cpu",
        target_shape=(24, 24, 24), return_native_space=True, return_inverse=True, prealign="rigid",
    )
    assert warped.shape == (32, 36, 40)
    assert disp.shape == (3, 32, 36, 40)
    assert disp_inv.shape == (3, 36, 40, 32)

    w_seg = sd.warp_segmentation(m_seg, disp, device="cpu")
    assert w_seg.shape == (32, 36, 40)
    assert set(np.unique(w_seg).tolist()).issubset(set(np.unique(m_seg).tolist()))

    for arr_d, shp in [(disp, (32, 36, 40)), (disp_inv, (36, 40, 32))]:
        D, H, W = shp
        gz, gy, gx = np.linspace(-1.0, 1.0, D), np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W)
        Z, Y, X = np.meshgrid(gz, gy, gx, indexing="ij")
        sp = (2.0 / (D - 1), 2.0 / (H - 1), 2.0 / (W - 1))
        det_j = compute_finite_difference_jacobian_det_3d(Z + arr_d[2], Y + arr_d[1], X + arr_d[0], sp)
        assert float(np.min(det_j)) > 0.0
        assert compute_folding_percentage(det_j) == 0.0


def test_mode_accurate_and_bfloat16_float16_inputs():
    """Verifies mode='accurate' preset and bfloat16/float16 tensor sanitization."""
    net = sd.SymplNet3D(base_channels=8, steps=2, freqs=(1, 2), enable_moser=True, fast_stem=True)
    m_np, _ = generate_synthetic_3d_brain(shape=(24, 24, 24), atrophy_factor=0.1, seed=61)
    f_np, _ = generate_synthetic_3d_brain(shape=(24, 24, 24), atrophy_factor=0.4, seed=62)

    m_bf16 = torch.from_numpy(m_np).to(dtype=torch.bfloat16).unsqueeze(0).unsqueeze(0)
    f_f16 = torch.from_numpy(f_np).to(dtype=torch.float16).unsqueeze(0).unsqueeze(0)
    w, d = sd.register(m_bf16, f_f16, model=net, pretrained=False, device="cpu", target_shape=(20, 20, 20), mode="accurate")
    assert w.shape == (24, 24, 24) and np.all(np.isfinite(w)) and np.all(np.isfinite(d))


def test_cli_subcommand_register_dispatch(monkeypatch):
    """Verifies `sympldiff register ...` subcommand dispatch with --prealign and --mode flags."""
    from sympldiff.cli import dispatch_main

    m_vol, _ = generate_synthetic_3d_brain(shape=(28, 28, 28), seed=71)
    f_vol, _ = generate_synthetic_3d_brain(shape=(28, 28, 28), seed=72)
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        mp, fp, op = tp / "m.nii.gz", tp / "f.nii.gz", tp / "out.nii.gz"
        nib.save(nib.Nifti1Image(m_vol, np.eye(4)), str(mp))
        nib.save(nib.Nifti1Image(f_vol, np.eye(4)), str(fp))
        monkeypatch.setattr(
            sys, "argv",
            ["sympldiff", "register", str(mp), str(fp), "-o", str(op), "--device", "cpu", "--shape", "28", "28", "28", "--prealign", "rigid", "--mode", "fast"],
        )
        with pytest.raises(SystemExit) as exc:
            dispatch_main()
        assert exc.value.code == 0 and op.exists()


def test_native_rigid_tilt_diffeo_composition_zero_folding():
    """Verifies 15-deg rotated NIfTI brain maintains strict det(J) > 0 across full native grid."""
    import torch.nn.functional as F

    f_vol, _ = generate_synthetic_3d_brain(shape=(36, 36, 36), atrophy_factor=0.3, seed=81)
    ang = np.deg2rad(15.0)
    c, s = float(np.cos(ang)), float(np.sin(ang))
    th = torch.tensor([[[1.0, 0.0, 0.0, 0.05], [0.0, c, -s, -0.04], [0.0, s, c, 0.03]]], dtype=torch.float32)
    ft = torch.from_numpy(f_vol).unsqueeze(0).unsqueeze(0)
    m_vol = F.grid_sample(ft, F.affine_grid(th, ft.shape, align_corners=True), mode="bilinear", align_corners=True)[0, 0].numpy()

    net = sd.SymplNet3D(base_channels=8, steps=2, freqs=(1, 2), enable_moser=True, fast_stem=True)
    w, disp = sd.register(m_vol, f_vol, model=net, pretrained=False, device="cpu", target_shape=(28, 28, 28), prealign="rigid")
    D, H, W = w.shape
    gz, gy, gx = np.linspace(-1.0, 1.0, D), np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W)
    Z, Y, X = np.meshgrid(gz, gy, gx, indexing="ij")
    det_j = compute_finite_difference_jacobian_det_3d(Z + disp[2], Y + disp[1], X + disp[0], (2 / (D - 1), 2 / (H - 1), 2 / (W - 1)))
    assert float(np.min(det_j)) > 0.0
    assert compute_folding_percentage(det_j) == 0.0


def test_tta_thick_slice_and_rician_zero_folding():
    """Verifies refine_steps=15 trust-region TTA preserves det(J) > 0 and 0.0% folding under noise & thick-slice."""
    import torch.nn.functional as F

    rng = np.random.RandomState(99)
    m_clean, _ = generate_synthetic_3d_brain(shape=(32, 32, 32), atrophy_factor=0.1, seed=91)
    f_clean, _ = generate_synthetic_3d_brain(shape=(32, 32, 32), atrophy_factor=0.5, seed=92)

    # Simulate 4x thick-slice aliasing + RF bias + Rician noise
    m_t = torch.from_numpy(m_clean).unsqueeze(0).unsqueeze(0)
    m_down = F.avg_pool3d(m_t, kernel_size=(4, 1, 1), stride=(4, 1, 1))
    m_thick = F.interpolate(m_down, size=(32, 32, 32), mode="trilinear", align_corners=True)[0, 0].numpy()
    gz = np.linspace(-1.0, 1.0, 32)[:, None, None]
    rf = (1.0 + 0.35 * gz).astype(np.float32)
    n1 = rng.normal(0.0, 0.08, size=m_thick.shape).astype(np.float32)
    n2 = rng.normal(0.0, 0.08, size=m_thick.shape).astype(np.float32)
    m_corrupt = np.sqrt((m_thick * rf + n1) ** 2 + n2 ** 2).astype(np.float32)

    net = sd.SymplNet3D(base_channels=8, steps=2, freqs=(1, 2), enable_moser=True, fast_stem=True)
    w, disp = sd.register(
        m_corrupt,
        f_clean,
        model=net,
        pretrained=False,
        device="cpu",
        target_shape=(32, 32, 32),
        prealign="com",
        refine_steps=15,
    )
    assert np.all(np.isfinite(w)) and np.all(np.isfinite(disp))
    D, H, W = w.shape
    gz_a, gy_a, gx_a = np.linspace(-1.0, 1.0, D), np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W)
    Z, Y, X = np.meshgrid(gz_a, gy_a, gx_a, indexing="ij")
    det_j = compute_finite_difference_jacobian_det_3d(Z + disp[2], Y + disp[1], X + disp[0], (2 / (D - 1), 2 / (H - 1), 2 / (W - 1)))
    assert float(np.min(det_j)) > 0.0
    assert compute_folding_percentage(det_j) == 0.0


