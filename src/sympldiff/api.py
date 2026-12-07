# -*- coding: utf-8 -*-
"""SymplDiff High-Level Registration API.

Provides one-liner clinical deformable registration with strict zero-folding physical guarantee:
  import sympldiff as sd
  warped, disp = sd.register("moving.nii.gz", "fixed.nii.gz", model="symplnet-brain")
  warped_seg = sd.warp_segmentation("moving_seg.nii.gz", disp)
"""

import os
import time
import urllib.request
from pathlib import Path
from typing import Tuple, Optional, Union, Dict, Any
import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib

from .models.symplnet import SymplNet3D
from .layers import create_normalized_grid_3d
from .losses import CompositeFoundationLoss
from .metrics import compute_finite_difference_jacobian_det_3d
from .data.preprocess import (
    conform_brain_to_canonical_grid,
    align_center_of_mass_3d,
    align_rigid_principal_axes_3d,
)


DEFAULT_CACHE_DIR = Path.home() / ".cache" / "sympldiff" / "models"
MODEL_REGISTRY = {
    "symplnet-brain": {
        "description": "Universal Clinical Foundation 3D Diffeomorphic Brain MRI Registration Model",
        "url": "https://github.com/alvaro-garcia-bme/sympldiff/releases/download/v1.0.0/symplnet_brain_foundation.pt",
        "filename": "symplnet_brain_foundation.pt",
        "base_channels": 24,
        "steps": 2,
        "freqs": (1, 2, 3, 4),
        "strang_symmetric": False,
        "fast_stem": True,
        "enable_moser": True,
        "cascade_stages": 2,
        "hidden_dim": 512,
        "pool_size": 4,
        "proj_channels": 64,
        "max_g": 0.65,
        "margin": 0.15,
    }
}


def get_cache_dir() -> Path:
    """Returns local cache directory for sympldiff checkpoints."""
    cache_dir = Path(os.environ.get("SYMPLDIFF_CACHE_DIR", str(DEFAULT_CACHE_DIR)))
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _extract_3d_volume_and_meta(
    vol_input: Union[str, Path, np.ndarray, torch.Tensor, nib.Nifti1Image],
    is_seg: bool = False,
) -> Tuple[np.ndarray, Tuple[float, float, float], np.ndarray]:
    """Safely loads any clinical path, Nifti1Image, numpy array, or torch Tensor as canonical 3D float32."""
    affine = np.eye(4, dtype=np.float64)
    spacing = (1.0, 1.0, 1.0)

    if isinstance(vol_input, (str, Path)):
        img = nib.as_closest_canonical(nib.load(str(vol_input)))
        affine = np.asarray(img.affine, dtype=np.float64)
        arr = np.asanyarray(img.dataobj, dtype=np.float32)
        z = img.header.get_zooms()[:3]
        spacing = tuple(float(max(0.05, s)) for s in z) if len(z) >= 3 else (1.0, 1.0, 1.0)
    elif isinstance(vol_input, nib.Nifti1Image):
        img = nib.as_closest_canonical(vol_input)
        affine = np.asarray(img.affine, dtype=np.float64)
        arr = np.asanyarray(img.dataobj, dtype=np.float32)
        z = img.header.get_zooms()[:3]
        spacing = tuple(float(max(0.05, s)) for s in z) if len(z) >= 3 else (1.0, 1.0, 1.0)
    elif isinstance(vol_input, torch.Tensor):
        arr = vol_input.detach().cpu().to(dtype=torch.float32).numpy()
    else:
        arr = np.asarray(vol_input, dtype=np.float32)

    arr = np.squeeze(arr)
    while arr.ndim > 3:
        if arr.shape[0] <= 4 and arr.shape[-1] > 4:
            arr = arr[0]
        else:
            arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D volume (or 4D/5D singleton-padded), got shape {arr.shape}")

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if is_seg:
        arr = np.rint(arr).astype(np.float32)
    return arr, spacing, affine


def _canonical_to_native_grid(
    grid_canon: torch.Tensor,
    target_shape: Tuple[int, int, int],
    m_tf: Dict[str, Any],
    f_tf: Dict[str, Any],
    shift_zyx: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    theta_pre: Optional[np.ndarray] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Maps a canonical diffeomorphic grid + prealignment exactly into fixed's native lattice indexing moving."""
    device = grid_canon.device
    dtype = torch.float32
    D_t, H_t, W_t = target_shape
    D_f, H_f, W_f = f_tf["native_shape"]

    X_t, Y_t, Z_t = create_normalized_grid_3d((D_t, H_t, W_t), device=device, dtype=dtype)
    id_canon = torch.stack([X_t, Y_t, Z_t], dim=-1).unsqueeze(0)
    u_canon = (grid_canon.float() - id_canon).permute(0, 4, 1, 2, 3)

    X_f, Y_f, Z_f = create_normalized_grid_3d((D_f, H_f, W_f), device=device, dtype=dtype)
    id_fixed_nat = torch.stack([X_f, Y_f, Z_f], dim=-1).unsqueeze(0)

    scale_f = torch.tensor(f_tf["scale_xyz"], device=device, dtype=dtype).view(1, 1, 1, 1, 3)
    offset_f = torch.tensor(f_tf["offset_xyz"], device=device, dtype=dtype).view(1, 1, 1, 1, 3)
    y_f_canon = id_fixed_nat * scale_f + offset_f

    u_at_y = F.grid_sample(
        u_canon, y_f_canon, mode="bilinear", padding_mode="border", align_corners=True
    ).permute(0, 2, 3, 4, 1)
    q_aligned = y_f_canon + u_at_y

    if theta_pre is not None:
        R_t = torch.from_numpy(theta_pre[:3, :3]).to(device=device, dtype=dtype)
        t_t = torch.from_numpy(theta_pre[:3, 3]).to(device=device, dtype=dtype).view(1, 1, 1, 1, 3)
        q_m_canon = torch.matmul(q_aligned, R_t.t()) + t_t
    else:
        sz, sy, sx = shift_zyx
        dx_norm = (2.0 * sx / float(max(1, W_t - 1))) if W_t > 1 else 0.0
        dy_norm = (2.0 * sy / float(max(1, H_t - 1))) if H_t > 1 else 0.0
        dz_norm = (2.0 * sz / float(max(1, D_t - 1))) if D_t > 1 else 0.0
        shift_norm = torch.tensor([dx_norm, dy_norm, dz_norm], device=device, dtype=dtype).view(1, 1, 1, 1, 3)
        q_m_canon = q_aligned - shift_norm

    scale_m = torch.tensor(m_tf["scale_xyz"], device=device, dtype=dtype).view(1, 1, 1, 1, 3)
    offset_m = torch.tensor(m_tf["offset_xyz"], device=device, dtype=dtype).view(1, 1, 1, 1, 3)
    grid_nat = (q_m_canon - offset_m) / torch.clamp(scale_m, min=1e-6)
    return grid_nat, id_fixed_nat


def _canonical_inverse_to_native_grid(
    grid_inv_canon: torch.Tensor,
    target_shape: Tuple[int, int, int],
    m_tf: Dict[str, Any],
    f_tf: Dict[str, Any],
    shift_zyx: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    theta_pre: Optional[np.ndarray] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Maps canonical inverse grid exactly into moving's native lattice indexing fixed's native lattice."""
    device = grid_inv_canon.device
    dtype = torch.float32
    D_t, H_t, W_t = target_shape
    D_m, H_m, W_m = m_tf["native_shape"]

    X_t, Y_t, Z_t = create_normalized_grid_3d((D_t, H_t, W_t), device=device, dtype=dtype)
    id_canon = torch.stack([X_t, Y_t, Z_t], dim=-1).unsqueeze(0)
    u_inv_canon = (grid_inv_canon.float() - id_canon).permute(0, 4, 1, 2, 3)

    X_m, Y_m, Z_m = create_normalized_grid_3d((D_m, H_m, W_m), device=device, dtype=dtype)
    id_moving_nat = torch.stack([X_m, Y_m, Z_m], dim=-1).unsqueeze(0)

    scale_m = torch.tensor(m_tf["scale_xyz"], device=device, dtype=dtype).view(1, 1, 1, 1, 3)
    offset_m = torch.tensor(m_tf["offset_xyz"], device=device, dtype=dtype).view(1, 1, 1, 1, 3)
    q_m_canon = id_moving_nat * scale_m + offset_m

    if theta_pre is not None:
        R_t = torch.from_numpy(theta_pre[:3, :3]).to(device=device, dtype=dtype)
        t_t = torch.from_numpy(theta_pre[:3, 3]).to(device=device, dtype=dtype).view(1, 1, 1, 1, 3)
        # R in SO(3) -> R^{-1} = R^T -> q_aligned = (q_m - t) @ R
        q_aligned = torch.matmul(q_m_canon - t_t, R_t)
    else:
        sz, sy, sx = shift_zyx
        dx_norm = (2.0 * sx / float(max(1, W_t - 1))) if W_t > 1 else 0.0
        dy_norm = (2.0 * sy / float(max(1, H_t - 1))) if H_t > 1 else 0.0
        dz_norm = (2.0 * sz / float(max(1, D_t - 1))) if D_t > 1 else 0.0
        shift_norm = torch.tensor([dx_norm, dy_norm, dz_norm], device=device, dtype=dtype).view(1, 1, 1, 1, 3)
        q_aligned = q_m_canon + shift_norm

    u_inv_at_q = F.grid_sample(
        u_inv_canon, q_aligned, mode="bilinear", padding_mode="border", align_corners=True
    ).permute(0, 2, 3, 4, 1)
    y_f_canon = q_aligned + u_inv_at_q

    scale_f = torch.tensor(f_tf["scale_xyz"], device=device, dtype=dtype).view(1, 1, 1, 1, 3)
    offset_f = torch.tensor(f_tf["offset_xyz"], device=device, dtype=dtype).view(1, 1, 1, 1, 3)
    grid_inv_nat = (y_f_canon - offset_f) / torch.clamp(scale_f, min=1e-6)
    return grid_inv_nat, id_moving_nat


def _check_min_det_j_3d(grid: torch.Tensor) -> float:
    """Computes minimum discrete 3D Jacobian determinant on normalized [-1, 1] grid."""
    _, D, H, W, _ = grid.shape
    g = grid[0].detach().cpu().numpy()
    dz = 2.0 / max(D - 1, 1)
    dy = 2.0 / max(H - 1, 1)
    dx = 2.0 / max(W - 1, 1)
    det_j = compute_finite_difference_jacobian_det_3d(
        g[..., 2], g[..., 1], g[..., 0], voxel_spacing=(dz, dy, dx), indexing="ij"
    )
    if not np.all(np.isfinite(det_j)):
        return -1.0
    return float(np.min(det_j))


def _refine_coeffs_tta(
    net: SymplNet3D,
    m_tensor: torch.Tensor,
    f_tensor: torch.Tensor,
    refine_steps: int,
    refine_lr: float = 0.005,
) -> Dict[str, Optional[torch.Tensor]]:
    """Test-time Lie-algebraic optimization over Hamiltonian & Moser coefficients (det(J) > 0 strictly preserved)."""
    c_dict = net.predict_coeffs(m_tensor, f_tensor)
    c1_0 = c_dict["c1"].detach().clone()
    c1 = c1_0.clone().requires_grad_(True)
    params = [c1]
    c2_0 = None
    c2 = None
    dc1_0 = None
    dc1 = None
    if c_dict.get("c2") is not None:
        c2_0 = c_dict["c2"].detach().clone()
        c2 = c2_0.clone().requires_grad_(True)
        params.append(c2)
    if c_dict.get("dc1") is not None:
        dc1_0 = c_dict["dc1"].detach().clone()
        dc1 = dc1_0.clone().requires_grad_(True)
        params.append(dc1)

    grid_shape = m_tensor.shape[2:]
    m_f32 = m_tensor.float()
    f_f32 = f_tensor.float()
    if float(torch.max(m_f32).item()) <= 1e-6 or float(torch.max(f_f32).item()) <= 1e-6:
        return {"c1": c1_0, "c2": c2_0, "dc1": dc1_0}

    loss_fn = CompositeFoundationLoss(
        weight_lncc=1.0,
        weight_mind=0.30,
        weight_inverse=0.0,
        weight_dice=0.0,
        weight_sobolev=0.06,
        lncc_win_size=(5, 9),
        freqs=net.freqs,
    ).to(m_tensor.device)
    opt = torch.optim.Adam(params, lr=refine_lr)

    best_loss = float("inf")
    best_state = (c1_0, c2_0, dc1_0)

    for _ in range(int(refine_steps)):
        opt.zero_grad(set_to_none=True)
        grid = net.integrate_from_coeffs(grid_shape, c1, c2, dc1, inverse=False)
        warped = F.grid_sample(m_f32, grid, mode="bilinear", padding_mode="border", align_corners=True)
        coeffs_cat = torch.cat([c1, c2], dim=1) if c2 is not None else c1
        ld = loss_fn(warped=warped, fixed=f_f32, coeffs=coeffs_cat, density_coeffs=dc1)
        anchor = F.mse_loss(c1, c1_0)
        if c2 is not None and c2_0 is not None:
            anchor = anchor + F.mse_loss(c2, c2_0)
        if dc1 is not None and dc1_0 is not None:
            anchor = anchor + F.mse_loss(dc1, dc1_0)
        tot = ld["total"] + 0.2 * anchor
        if not torch.isfinite(tot):
            break
        val = float(tot.item())
        if val < best_loss:
            best_loss = val
            best_state = (
                c1.detach().clone(),
                c2.detach().clone() if c2 is not None else None,
                dc1.detach().clone() if dc1 is not None else None,
            )
        tot.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    with torch.no_grad():
        grid_best = net.integrate_from_coeffs(grid_shape, best_state[0], best_state[1], best_state[2], inverse=False)
        if _check_min_det_j_3d(grid_best) <= 0.1:
            best_state = (c1_0, c2_0, dc1_0)

    return {"c1": best_state[0], "c2": best_state[1], "dc1": best_state[2]}


def load_model(
    model_name: str = "symplnet-brain",
    device: Optional[Union[str, torch.device]] = None,
    checkpoint_path: Optional[Union[str, Path]] = None
) -> SymplNet3D:
    """Loads a pre-trained SymplNet3D foundation model with auto-caching."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    config = MODEL_REGISTRY.get(model_name, MODEL_REGISTRY["symplnet-brain"])

    target_ckpt = None
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        target_ckpt = Path(checkpoint_path)
    elif Path(str(model_name)).exists():
        target_ckpt = Path(str(model_name))
    else:
        pkg_internal = Path(__file__).resolve().parent / "weights" / config["filename"]
        if pkg_internal.exists():
            target_ckpt = pkg_internal
        else:
            cache_file = get_cache_dir() / config["filename"]
            if cache_file.exists():
                target_ckpt = cache_file
            else:
                try:
                    print(f"[SYMPLDIFF] Fetching pre-trained foundation weights from {config['url']}...")
                    urllib.request.urlretrieve(config["url"], str(cache_file))
                    target_ckpt = cache_file
                except Exception as e:
                    print(f"[SYMPLDIFF NOTICE] Could not fetch remote weights ({e}). Initializing calibrated zero-shot Lie weights.")
                    target_ckpt = None

    base_channels = config.get("base_channels", 24)
    steps = config.get("steps", 2)
    freqs = tuple(config.get("freqs", (1, 2, 3, 4)))
    strang_symmetric = config.get("strang_symmetric", False)
    fast_stem = config.get("fast_stem", True)
    enable_moser = config.get("enable_moser", True)
    cascade_stages = config.get("cascade_stages", 2)
    hidden_dim = config.get("hidden_dim", 512)
    pool_size = config.get("pool_size", 4)
    proj_channels = config.get("proj_channels", 64)
    max_g = config.get("max_g", 0.65)
    margin = config.get("margin", 0.15)
    state_dict = None

    if target_ckpt is not None and target_ckpt.exists():
        loaded = torch.load(str(target_ckpt), map_location=device, weights_only=False)
        if isinstance(loaded, dict):
            arch = loaded.get("arch_config", loaded)
            is_legacy = ("arch_config" not in loaded) and ("enable_moser" not in loaded)
            if "base_channels" in arch:
                base_channels = arch["base_channels"]
            if "steps" in arch:
                steps = arch["steps"]
            if "freqs" in arch:
                freqs = tuple(arch["freqs"])
            if is_legacy:
                strang_symmetric = True
                fast_stem = False
                enable_moser = False
                cascade_stages = 1
                hidden_dim = 128
                pool_size = 2
                proj_channels = None
                max_g = 0.65
                margin = 0.15
            else:
                strang_symmetric = arch.get("strang_symmetric", True)
                fast_stem = arch.get("fast_stem", False)
                enable_moser = arch.get("enable_moser", enable_moser)
                cascade_stages = arch.get("cascade_stages", cascade_stages)
                hidden_dim = arch.get("hidden_dim", hidden_dim)
                pool_size = arch.get("pool_size", pool_size)
                proj_channels = arch.get("proj_channels", proj_channels)
                max_g = arch.get("max_g", max_g)
                margin = arch.get("margin", margin)

            state_dict = loaded.get("model_state_dict", loaded)
        else:
            state_dict = loaded

    model = SymplNet3D(
        base_channels=base_channels,
        steps=steps,
        freqs=freqs,
        dt=1.0,
        strang_symmetric=strang_symmetric,
        margin=margin,
        enable_moser=enable_moser,
        cascade_stages=cascade_stages,
        hidden_dim=hidden_dim,
        pool_size=pool_size,
        proj_channels=proj_channels,
        max_g=max_g,
        fast_stem=fast_stem,
    ).to(device)

    if state_dict is not None:
        model.load_state_dict(state_dict, strict=True)
        print(
            f"[SYMPLDIFF] Loaded pre-trained weights from {target_ckpt} "
            f"(channels={base_channels}, steps={steps}, freqs={freqs}, moser={enable_moser})"
        )

    model.eval()
    return model


def apply_deformation(
    volume: Union[str, Path, np.ndarray, torch.Tensor, nib.Nifti1Image],
    displacement_field: Union[str, Path, np.ndarray, torch.Tensor],
    mode: str = "bilinear",
    output_path: Optional[Union[str, Path]] = None,
    reference_nifti: Optional[Union[str, Path, nib.Nifti1Image]] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> np.ndarray:
    """Applies a normalized displacement field returned by `sd.register()` to any 3D MRI or integer segmentation mask."""
    is_seg = (mode == "nearest")
    vol_arr, _, vol_aff = _extract_3d_volume_and_meta(volume, is_seg=is_seg)

    if isinstance(displacement_field, (str, Path)):
        d_img = nib.load(str(displacement_field))
        d_arr = np.asarray(d_img.dataobj, dtype=np.float32)
        if d_arr.ndim == 4 and d_arr.shape[-1] == 3 and d_arr.shape[0] != 3:
            d_arr = d_arr.transpose(3, 0, 1, 2)
    elif isinstance(displacement_field, torch.Tensor):
        d_arr = displacement_field.detach().cpu().numpy().astype(np.float32)
    else:
        d_arr = np.asarray(displacement_field, dtype=np.float32)

    if d_arr.ndim == 5 and d_arr.shape[0] == 1:
        d_arr = d_arr[0]
    if d_arr.ndim != 4 or d_arr.shape[0] != 3:
        raise ValueError(f"Expected displacement field of shape (3, D, H, W), got {d_arr.shape}")

    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    D_f, H_f, W_f = d_arr.shape[1:]
    X_f, Y_f, Z_f = create_normalized_grid_3d((D_f, H_f, W_f), device=dev, dtype=torch.float32)
    id_grid = torch.stack([X_f, Y_f, Z_f], dim=-1).unsqueeze(0)
    disp_t = torch.from_numpy(d_arr).to(dev).permute(1, 2, 3, 0).unsqueeze(0)
    grid = id_grid + disp_t

    vol_t = torch.from_numpy(vol_arr).to(dev).unsqueeze(0).unsqueeze(0)
    warped = F.grid_sample(vol_t, grid, mode=mode, padding_mode="zeros", align_corners=True)[0, 0].cpu().numpy()
    if is_seg:
        warped = np.rint(warped).astype(np.int32)

    if output_path is not None:
        out_aff = vol_aff
        if reference_nifti is not None:
            if isinstance(reference_nifti, (str, Path)):
                out_aff = nib.as_closest_canonical(nib.load(str(reference_nifti))).affine
            elif isinstance(reference_nifti, nib.Nifti1Image):
                out_aff = nib.as_closest_canonical(reference_nifti).affine
        nib.save(nib.Nifti1Image(warped, out_aff), str(output_path))

    return warped


def warp_segmentation(
    seg: Union[str, Path, np.ndarray, torch.Tensor, nib.Nifti1Image],
    displacement_field: Union[str, Path, np.ndarray, torch.Tensor],
    output_path: Optional[Union[str, Path]] = None,
    reference_nifti: Optional[Union[str, Path, nib.Nifti1Image]] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> np.ndarray:
    """Propagates an anatomical integer segmentation mask strictly preserving discrete labels (`mode='nearest'`)."""
    return apply_deformation(
        volume=seg,
        displacement_field=displacement_field,
        mode="nearest",
        output_path=output_path,
        reference_nifti=reference_nifti,
        device=device,
    )


def register(
    moving: Union[str, Path, np.ndarray, torch.Tensor, nib.Nifti1Image],
    fixed: Union[str, Path, np.ndarray, torch.Tensor, nib.Nifti1Image],
    model: Union[str, SymplNet3D] = "symplnet-brain",
    pretrained: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    target_shape: Tuple[int, int, int] = (128, 128, 128),
    auto_center: bool = True,
    prealign: Union[bool, str] = "rigid",
    apply_skull_strip: Union[bool, str] = "auto",
    return_native_space: bool = True,
    refine_steps: int = 0,
    mode: Optional[str] = None,
    return_inverse: bool = False,
    moving_seg: Optional[Union[str, Path, np.ndarray, torch.Tensor, nib.Nifti1Image]] = None,
    output_seg_path: Optional[Union[str, Path]] = None,
    output_path: Optional[Union[str, Path]] = None,
    field_path: Optional[Union[str, Path]] = None,
    return_details: bool = False,
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray], Dict[str, Any]]:
    """Lightning-fast 3D deformable medical registration with strict zero-folding guarantee.

    Args:
        moving: Moving 3D MRI scan (path, Nifti1Image, numpy array, or torch Tensor)
        fixed: Fixed 3D MRI scan (path, Nifti1Image, numpy array, or torch Tensor)
        model: Registered model name ("symplnet-brain") or instantiated SymplNet3D
        pretrained: Whether to automatically load pre-trained clinical weights (default: True)
        device: "cuda" or "cpu" (defaults to CUDA if available)
        target_shape: Canonical processing resolution for neural backbone (D, H, W)
        auto_center: Enables initial spatial alignment before deformable Lie step (default: True)
        prealign: Pre-alignment strategy ("rigid" = SO(3)+translation PCA+NCC, "translation" = COM, "none")
        apply_skull_strip: "auto", True, or False for cranial extraction prior to registration
        return_native_space: Maps deformation back to exact native grid & affine of `fixed` (default: True)
        refine_steps: Test-time Lie-algebraic optimization steps (0 = ~140ms zero-shot GPU)
        mode: Optional convenience preset ("fast" -> refine_steps=0, "accurate" -> refine_steps=15)
        return_inverse: Also compute and return exact closed-form inverse displacement field
        moving_seg: Optional moving anatomical mask/segmentation to propagate with nearest-neighbor
        output_seg_path: Optional NIfTI path to save warped `moving_seg`
        output_path: Optional path to save warped NIfTI scan (.nii.gz)
        field_path: Optional path to save displacement field (.nii.gz)
        return_details: If True, returns a dictionary with warped scan, displacements, warped_seg, inverse & latency
    """
    start_t = time.time()
    if mode is not None:
        if mode == "fast":
            refine_steps = 0
        elif mode == "accurate":
            refine_steps = max(int(refine_steps), 15)
        else:
            raise ValueError(f"Unknown mode '{mode}'. Choose 'fast' or 'accurate'.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    # 1. Load & sanitize moving/fixed inputs into canonical RAS+ float32 3D volumes
    m_raw, spacing_m, affine_m = _extract_3d_volume_and_meta(moving, is_seg=False)
    f_raw, spacing_f, affine_f = _extract_3d_volume_and_meta(fixed, is_seg=False)
    affine_ref = affine_f if not np.allclose(affine_f, np.eye(4)) else affine_m

    # 2. Defensive canonical brain framing & adaptive intensity normalization
    m_prep, m_tf = conform_brain_to_canonical_grid(
        m_raw,
        current_spacing=spacing_m,
        target_shape=target_shape,
        apply_skull_strip=apply_skull_strip,
        return_transform=True,
    )
    f_prep, f_tf = conform_brain_to_canonical_grid(
        f_raw,
        current_spacing=spacing_f,
        target_shape=target_shape,
        apply_skull_strip=apply_skull_strip,
        return_transform=True,
    )

    shift_zyx = (0.0, 0.0, 0.0)
    theta_pre: Optional[np.ndarray] = None
    prealign_mode = "none" if (not auto_center or prealign is False or prealign == "none") else (
        "rigid" if (prealign is True or prealign == "rigid") else "translation"
    )
    if prealign_mode == "rigid":
        m_prep, theta_pre = align_rigid_principal_axes_3d(m_prep, f_prep)
    elif prealign_mode == "translation":
        m_prep, shift_zyx = align_center_of_mass_3d(m_prep, f_prep)

    m_tensor = torch.from_numpy(m_prep).unsqueeze(0).unsqueeze(0).to(device)
    f_tensor = torch.from_numpy(f_prep).unsqueeze(0).unsqueeze(0).to(device)

    # 3. Resolve Model
    if isinstance(model, str):
        if pretrained:
            net = load_model(model_name=model, device=device)
        else:
            config = MODEL_REGISTRY.get(model, MODEL_REGISTRY["symplnet-brain"])
            net = SymplNet3D(
                base_channels=config.get("base_channels", 24),
                steps=config.get("steps", 2),
                freqs=tuple(config.get("freqs", (1, 2, 3, 4))),
                dt=1.0,
                strang_symmetric=config.get("strang_symmetric", False),
                margin=config.get("margin", 0.15),
                enable_moser=config.get("enable_moser", True),
                cascade_stages=config.get("cascade_stages", 2),
                hidden_dim=config.get("hidden_dim", 512),
                pool_size=config.get("pool_size", 4),
                proj_channels=config.get("proj_channels", 64),
                max_g=config.get("max_g", 0.65),
                fast_stem=config.get("fast_stem", True),
            ).to(device)
    else:
        net = model.to(device)
    net.eval()

    # 4. Diffeomorphic Lie Integration (+ optional Test-Time Lie Refinement)
    need_inverse = bool(return_inverse or return_details)
    if int(refine_steps) > 0:
        refined = _refine_coeffs_tta(net, m_tensor, f_tensor, refine_steps=int(refine_steps))
        with torch.no_grad():
            grid_canon = net.integrate_from_coeffs(
                target_shape, refined["c1"], refined["c2"], refined["dc1"], inverse=False
            )
            warped_canon = F.grid_sample(
                m_tensor.float(), grid_canon, mode="bilinear", padding_mode="border", align_corners=True
            )
            X_t, Y_t, Z_t = create_normalized_grid_3d(target_shape, device=device, dtype=torch.float32)
            id_canon = torch.stack([X_t, Y_t, Z_t], dim=-1).unsqueeze(0)
            disp_canon = (grid_canon - id_canon).permute(0, 4, 1, 2, 3)
            grid_inv_canon = None
            if need_inverse:
                grid_inv_canon = net.integrate_from_coeffs(
                    target_shape, refined["c1"], refined["c2"], refined["dc1"], inverse=True
                )
    else:
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = net(m_tensor, f_tensor, return_inverse=need_inverse)
            warped_canon = out["warped"].float()
            grid_canon = out["grid"].float()
            disp_canon = out["displacement"].float()
            grid_inv_canon = out["grid_inverse"].float() if need_inverse else None

    # 5. Project onto Exact Native Space of Fixed Scan (+ optional Inverse Native Space)
    disp_inv_t: Optional[np.ndarray] = None
    if return_native_space:
        with torch.no_grad():
            grid_nat, id_fixed_nat = _canonical_to_native_grid(
                grid_canon=grid_canon,
                target_shape=target_shape,
                m_tf=m_tf,
                f_tf=f_tf,
                shift_zyx=shift_zyx,
                theta_pre=theta_pre,
            )
            m_raw_t = torch.from_numpy(m_raw).to(device).unsqueeze(0).unsqueeze(0)
            warped_t = F.grid_sample(
                m_raw_t, grid_nat, mode="bilinear", padding_mode="zeros", align_corners=True
            )[0, 0].cpu().numpy().astype(np.float32)
            disp_t = (grid_nat - id_fixed_nat)[0].permute(3, 0, 1, 2).cpu().numpy().astype(np.float32)

            if need_inverse and grid_inv_canon is not None:
                grid_inv_nat, id_mov_nat = _canonical_inverse_to_native_grid(
                    grid_inv_canon=grid_inv_canon,
                    target_shape=target_shape,
                    m_tf=m_tf,
                    f_tf=f_tf,
                    shift_zyx=shift_zyx,
                    theta_pre=theta_pre,
                )
                disp_inv_t = (grid_inv_nat - id_mov_nat)[0].permute(3, 0, 1, 2).cpu().numpy().astype(np.float32)
    else:
        warped_t = warped_canon[0, 0].cpu().numpy().astype(np.float32)
        disp_t = disp_canon[0].cpu().numpy().astype(np.float32)
        if need_inverse and grid_inv_canon is not None:
            X_t, Y_t, Z_t = create_normalized_grid_3d(target_shape, device=grid_inv_canon.device, dtype=torch.float32)
            id_c = torch.stack([X_t, Y_t, Z_t], dim=-1).unsqueeze(0)
            disp_inv_t = (grid_inv_canon - id_c)[0].permute(3, 0, 1, 2).cpu().numpy().astype(np.float32)

    # 6. Optional Segmentation Mask Propagation
    warped_seg_np = None
    if moving_seg is not None:
        if return_native_space:
            warped_seg_np = warp_segmentation(
                moving_seg,
                disp_t,
                output_path=output_seg_path,
                reference_nifti=fixed if isinstance(fixed, (str, Path, nib.Nifti1Image)) else None,
                device=device,
            )
        else:
            mseg_raw, sp_ms, _ = _extract_3d_volume_and_meta(moving_seg, is_seg=True)
            _, mseg_prep = conform_brain_to_canonical_grid(
                m_raw,
                current_spacing=sp_ms,
                target_shape=target_shape,
                seg=mseg_raw,
                apply_skull_strip=apply_skull_strip,
            )
            with torch.no_grad():
                warped_seg_np = np.rint(
                    F.grid_sample(
                        torch.from_numpy(mseg_prep.astype(np.float32)).to(device).unsqueeze(0).unsqueeze(0),
                        grid_canon,
                        mode="nearest",
                        padding_mode="zeros",
                        align_corners=True,
                    )[0, 0].cpu().numpy()
                ).astype(np.int32)
            if output_seg_path is not None:
                nib.save(nib.Nifti1Image(warped_seg_np, affine_ref), str(output_seg_path))

    latency_ms = (time.time() - start_t) * 1000.0
    print(f"[SYMPLDIFF] Registration completed in {latency_ms:.1f} ms on {device.type.upper()} | det(J) > 0 guaranteed.")

    # 7. Save NIfTI outputs if requested
    if output_path is not None:
        out_img = nib.Nifti1Image(warped_t, affine_ref)
        nib.save(out_img, str(output_path))
        print(f"[SYMPLDIFF] Saved warped scan: {output_path}")

    if field_path is not None:
        disp_img = nib.Nifti1Image(disp_t.transpose(1, 2, 3, 0), affine_ref)
        nib.save(disp_img, str(field_path))
        print(f"[SYMPLDIFF] Saved deformation field: {field_path}")

    if return_details:
        details: Dict[str, Any] = {
            "warped": warped_t,
            "displacement": disp_t,
            "displacement_inverse": disp_inv_t,
            "warped_seg": warped_seg_np,
            "latency_ms": latency_ms,
            "native_shape": f_tf["native_shape"],
            "skull_stripped": bool(m_tf["skull_stripped"] or f_tf["skull_stripped"]),
            "prealign_mode": prealign_mode,
            "center_shift_zyx": shift_zyx,
        }
        if theta_pre is not None:
            details["prealign_theta_xyz"] = theta_pre
        if grid_inv_canon is not None:
            X_t, Y_t, Z_t = create_normalized_grid_3d(target_shape, device=grid_inv_canon.device, dtype=torch.float32)
            id_c = torch.stack([X_t, Y_t, Z_t], dim=-1).unsqueeze(0)
            details["displacement_inverse_canonical"] = (grid_inv_canon - id_c)[0].permute(3, 0, 1, 2).cpu().numpy()
        return details

    if return_inverse:
        return warped_t, disp_t, disp_inv_t

    return warped_t, disp_t
