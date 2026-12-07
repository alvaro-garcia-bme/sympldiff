# -*- coding: utf-8 -*-
"""Defensive Preprocessing and Quality Control Pipeline for 3D Neuroimaging.

Provides conformal isotropic voxel resampling, adaptive z-score standardization
with robust percentile clipping (1% - 99%), automatic cranial extraction,
and strict clinical quality control (QC) metrics.
"""

from dataclasses import dataclass, asdict
from typing import Tuple, Optional, Union, Dict, Any, List
import numpy as np
import scipy.ndimage as ndi


@dataclass
class QualityControlMetrics:
    """Quantitative Quality Control (QC) report for a processed 3D MRI scan."""
    patient_id: str
    original_shape: Tuple[int, ...]
    resampled_shape: Tuple[int, ...]
    voxel_spacing: Tuple[float, float, float]
    brain_volume_voxels: int
    brain_volume_fraction: float
    snr_estimate: float
    cnr_estimate: float
    intensity_min: float
    intensity_max: float
    intensity_p1: float
    intensity_p99: float
    has_nans: bool
    status: str  # "PASS", "WARN", "FAIL"
    warnings: list

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def robust_percentile_clip(
    volume: np.ndarray,
    p_low: float = 1.0,
    p_high: float = 99.0
) -> Tuple[np.ndarray, float, float]:
    """Clips intensities to robust percentile bounds [p_low, p_high]."""
    nonzero_mask = volume > 0.0
    if not np.any(nonzero_mask):
        nonzero_mask = np.ones_like(volume, dtype=bool)

    val_low = float(np.percentile(volume[nonzero_mask], p_low))
    val_high = float(np.percentile(volume[nonzero_mask], p_high))

    if val_high <= val_low:
        val_high = val_low + 1e-5

    clipped = np.clip(volume, val_low, val_high)
    return clipped, val_low, val_high


def adaptive_zscore_standardize(
    volume: np.ndarray,
    mask: Optional[np.ndarray] = None,
    p_low: float = 1.0,
    p_high: float = 99.0,
    target_range: Tuple[float, float] = (0.0, 1.0)
) -> np.ndarray:
    """Standardizes intensities via percentile clipping and adaptive foreground normalization."""
    clipped, _, _ = robust_percentile_clip(volume, p_low=p_low, p_high=p_high)

    if mask is None:
        mask = clipped > np.min(clipped)

    fg_values = clipped[mask]
    if len(fg_values) == 0:
        return np.zeros_like(clipped, dtype=np.float32)

    mean_val = float(np.mean(fg_values))
    std_val = float(np.std(fg_values))
    if std_val < 1e-8:
        std_val = 1.0

    z_scored = np.zeros_like(clipped, dtype=np.float32)
    z_scored[mask] = (fg_values - mean_val) / std_val

    # Rescale foreground to target range (e.g. [0, 1])
    z_min = float(np.min(z_scored[mask]))
    z_max = float(np.max(z_scored[mask]))
    if z_max > z_min:
        norm_vol = np.zeros_like(clipped, dtype=np.float32)
        target_min, target_max = target_range
        norm_vol[mask] = target_min + (z_scored[mask] - z_min) / (z_max - z_min) * (target_max - target_min)
        return norm_vol
    return z_scored


def compute_otsu_threshold_3d(values: np.ndarray, nbins: int = 256) -> float:
    """Computes exact optimal Otsu bimodal threshold for 1D/3D positive foreground intensities."""
    flat = np.asarray(values, dtype=np.float32).ravel()
    if flat.size < 8:
        return float(np.mean(flat)) if flat.size > 0 else 0.0
    v_min, v_max = float(np.min(flat)), float(np.max(flat))
    if v_max <= v_min + 1e-8:
        return v_min

    hist, bin_edges = np.histogram(flat, bins=nbins, range=(v_min, v_max))
    hist = hist.astype(np.float64)
    total = np.sum(hist)
    if total <= 0:
        return v_min

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w1 = np.cumsum(hist)
    w2 = total - w1
    sum_all = np.sum(hist * bin_centers)
    sum1 = np.cumsum(hist * bin_centers)

    valid = (w1 > 0) & (w2 > 0)
    if not np.any(valid):
        return float(np.percentile(flat, 20.0))

    mu1 = np.zeros_like(w1)
    mu2 = np.zeros_like(w2)
    mu1[valid] = sum1[valid] / w1[valid]
    mu2[valid] = (sum_all - sum1[valid]) / w2[valid]
    between_var = np.where(valid, w1 * w2 * ((mu1 - mu2) ** 2), -1.0)
    max_bv = float(np.max(between_var))
    best_idxs = np.flatnonzero(between_var >= max_bv - 1e-12 * max(1.0, abs(max_bv)))
    return float(np.mean(bin_centers[best_idxs]))


def compute_morphological_brain_mask(
    volume: np.ndarray,
    opening_radius: int = 2,
    closing_radius: int = 3
) -> np.ndarray:
    """Computes a robust 3D cranial brain mask using Otsu thresholding and morphological filtering."""
    pos = volume[volume > 0]
    if len(pos) == 0:
        return np.zeros_like(volume, dtype=bool)

    otsu_t = compute_otsu_threshold_3d(pos)
    p15_t = float(np.percentile(pos, 15.0))
    thresh = min(otsu_t, float(np.percentile(pos, 45.0)))
    thresh = max(thresh, p15_t * 0.5)
    initial_mask = volume > thresh

    # Morphological opening to disconnect extraneous tissue (skull, neck, eyes)
    struct_open = ndi.generate_binary_structure(3, 1)
    opened = ndi.binary_opening(initial_mask, structure=struct_open, iterations=opening_radius)

    # Extract largest connected 3D component (the brain)
    labels, num_features = ndi.label(opened)
    if num_features == 0:
        return initial_mask

    counts = np.bincount(labels.ravel())
    counts[0] = 0  # ignore background
    largest_label = np.argmax(counts)
    brain_core = (labels == largest_label)

    # Morphological closing and hole filling to restore cortical boundaries
    struct_close = ndi.generate_binary_structure(3, 2)
    closed = ndi.binary_closing(brain_core, structure=struct_close, iterations=closing_radius)
    brain_mask = ndi.binary_fill_holes(closed)

    return brain_mask.astype(bool)


def conformal_resample_3d(
    volume: np.ndarray,
    current_spacing: Tuple[float, float, float],
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    target_shape: Optional[Tuple[int, int, int]] = None,
    order: int = 1
) -> np.ndarray:
    """Resamples a 3D volume to isotropic voxel spacing (e.g. 1.0 mm^3) and optional canonical grid."""
    zoom_factors = [
        current_spacing[i] / target_spacing[i] for i in range(3)
    ]
    resampled = ndi.zoom(volume, zoom_factors, order=order, mode="nearest")

    if target_shape is not None:
        resampled = crop_or_pad_3d(resampled, target_shape=target_shape)

    return resampled.astype(np.float32)


def crop_or_pad_3d(
    volume: np.ndarray,
    target_shape: Tuple[int, int, int],
    pad_value: float = 0.0
) -> np.ndarray:
    """Crops or zero-pads a 3D volume symmetrically to match target_shape."""
    cur_shape = volume.shape
    out = np.full(target_shape, pad_value, dtype=volume.dtype)

    src_slices = []
    dst_slices = []

    for c, t in zip(cur_shape, target_shape):
        if c >= t:
            # Crop
            start_c = (c - t) // 2
            src_slices.append(slice(start_c, start_c + t))
            dst_slices.append(slice(0, t))
        else:
            # Pad
            start_t = (t - c) // 2
            src_slices.append(slice(0, c))
            dst_slices.append(slice(start_t, start_t + c))

    out[tuple(dst_slices)] = volume[tuple(src_slices)]
    return out


def evaluate_quality_control(
    volume: np.ndarray,
    mask: np.ndarray,
    patient_id: str = "anon",
    original_shape: Optional[Tuple[int, ...]] = None,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> QualityControlMetrics:
    """Computes automated quality control metrics and validates clinical scan integrity."""
    has_nans = bool(np.isnan(volume).any() or np.isinf(volume).any())
    warnings = []

    if has_nans:
        warnings.append("Volume contains NaN or Inf values.")

    total_voxels = volume.size
    brain_voxels = int(np.sum(mask))
    brain_fraction = float(brain_voxels / total_voxels) if total_voxels > 0 else 0.0

    if brain_fraction < 0.02:
        warnings.append(f"Brain fraction suspiciously low ({brain_fraction:.4f}). Potential skull-strip failure.")
    elif brain_fraction > 0.70:
        warnings.append(f"Brain fraction suspiciously high ({brain_fraction:.4f}). Extra-cranial tissue present.")

    fg_values = volume[mask] if brain_voxels > 0 else volume[volume > 0]
    bg_values = volume[~mask] if brain_voxels > 0 else volume[volume <= 0]

    fg_mean = float(np.mean(fg_values)) if len(fg_values) > 0 else 0.0
    fg_std = float(np.std(fg_values)) if len(fg_values) > 0 else 1.0
    bg_std = float(np.std(bg_values)) if len(bg_values) > 0 else 1.0

    snr = float(fg_mean / (bg_std + 1e-6))
    cnr = float(abs(fg_mean - float(np.mean(bg_values) if len(bg_values) > 0 else 0.0)) / (bg_std + 1e-6))

    if snr < 2.0:
        warnings.append(f"Low SNR detected ({snr:.2f}). High scanner noise.")

    p1, p99 = float(np.percentile(volume, 1)), float(np.percentile(volume, 99))
    min_val, max_val = float(np.min(volume)), float(np.max(volume))

    status = "FAIL" if has_nans or brain_fraction < 0.01 else ("WARN" if warnings else "PASS")

    return QualityControlMetrics(
        patient_id=patient_id,
        original_shape=original_shape or volume.shape,
        resampled_shape=volume.shape,
        voxel_spacing=spacing,
        brain_volume_voxels=brain_voxels,
        brain_volume_fraction=brain_fraction,
        snr_estimate=snr,
        cnr_estimate=cnr,
        intensity_min=min_val,
        intensity_max=max_val,
        intensity_p1=p1,
        intensity_p99=p99,
        has_nans=has_nans,
        status=status,
        warnings=warnings
    )


def preprocess_clinical_mri(
    volume: np.ndarray,
    current_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    target_shape: Optional[Tuple[int, int, int]] = (128, 128, 128),
    apply_skull_strip: bool = True,
    patient_id: str = "patient"
) -> Tuple[np.ndarray, np.ndarray, QualityControlMetrics]:
    """End-to-end preprocessing pipeline for clinical 3D MRI scans."""
    orig_shape = volume.shape

    # 1. Conformal resampling
    if current_spacing != target_spacing or target_shape is not None:
        resampled = conformal_resample_3d(
            volume,
            current_spacing=current_spacing,
            target_spacing=target_spacing,
            target_shape=target_shape,
            order=1
        )
    else:
        resampled = volume.astype(np.float32)

    # 2. Cranial extraction / skull-stripping
    if apply_skull_strip:
        mask = compute_morphological_brain_mask(resampled)
    else:
        mask = resampled > float(np.percentile(resampled, 10.0))

    # 3. Defensive percentile clipping and adaptive z-score standardization
    normalized = adaptive_zscore_standardize(
        resampled,
        mask=mask,
        p_low=1.0,
        p_high=99.0,
        target_range=(0.0, 1.0)
    )

    # 4. Zero out extra-cranial voxels if skull-stripped
    if apply_skull_strip:
        normalized = normalized * mask.astype(np.float32)

    # 5. Quality Control validation
    qc = evaluate_quality_control(
        volume=normalized,
        mask=mask,
        patient_id=patient_id,
        original_shape=orig_shape,
        spacing=target_spacing
    )

    return normalized, mask, qc


def _should_auto_skull_strip(vol: np.ndarray) -> bool:
    """Heuristically detects unstripped raw head MRI scans (neck, skull, scalp, non-zero air)."""
    vmax = float(np.max(vol))
    if vmax <= 1e-8:
        return False
    zero_frac = float(np.mean(vol <= 0.01 * vmax))
    # Pre-stripped scans typically have >45% near-zero background and dark outer borders
    border_slices = np.concatenate([
        vol[0, :, :].ravel(), vol[-1, :, :].ravel(),
        vol[:, 0, :].ravel(), vol[:, -1, :].ravel(),
        vol[:, :, 0].ravel(), vol[:, :, -1].ravel(),
    ])
    border_active = float(np.mean(border_slices > 0.12 * vmax))
    return (zero_frac < 0.30) or (border_active > 0.12)


def conform_brain_to_canonical_grid(
    volume: np.ndarray,
    current_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    target_shape: Tuple[int, int, int] = (128, 128, 128),
    seg: Optional[np.ndarray] = None,
    margin_fraction: float = 0.14,
    apply_skull_strip: Union[bool, str] = False,
    return_transform: bool = False,
) -> Union[np.ndarray, Tuple[Any, ...]]:
    """Conforms any 3D MRI (and optional integer segmentation) to an isotropic, centered canonical FOV.

    Unlike naive center-cropping, this preserves full cortical & cerebellar anatomy from arbitrary
    FOVs (e.g. 91x109x91, 176x208x176, 256^3, 512^3) and frames the brain safely inside the
    compact_dirichlet deformable region [-0.85, 0.85]^3. When return_transform=True, also returns
    the exact affine coordinate mapping between native and canonical normalized grids.
    """
    import torch
    import torch.nn.functional as F

    vol = np.nan_to_num(np.asarray(volume, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    native_shape = tuple(int(s) for s in vol.shape)
    sp = tuple(float(max(0.1, s)) for s in current_spacing[:3])

    # 1. Resample to 1mm isotropic physical geometry first if anisotropic or non-1mm
    t_vol = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)
    if seg is not None:
        seg_arr = np.asarray(seg, dtype=np.float32)
        t_seg = torch.from_numpy(seg_arr).unsqueeze(0).unsqueeze(0)
    else:
        t_seg = None

    if any(abs(s - 1.0) > 0.05 for s in sp):
        iso_shape = tuple(max(8, int(round(sh * s))) for sh, s in zip(vol.shape, sp))
        t_vol = F.interpolate(t_vol, size=iso_shape, mode="trilinear", align_corners=True)
        if t_seg is not None:
            t_seg = F.interpolate(t_seg, size=iso_shape, mode="nearest")

    vol_iso = t_vol[0, 0].numpy()
    seg_iso = t_seg[0, 0].numpy() if t_seg is not None else None
    iso_shape = tuple(int(s) for s in vol_iso.shape)

    do_strip = _should_auto_skull_strip(vol_iso) if apply_skull_strip == "auto" else bool(apply_skull_strip)

    # Optional morphological skull strip for raw unstripped cohorts (e.g., CoRR/OASIS-2/raw clinical)
    if do_strip:
        if max(vol_iso.shape) > 112:
            ds_shape = tuple(max(32, min(96, s)) for s in vol_iso.shape)
            t_small = F.interpolate(t_vol, size=ds_shape, mode="trilinear", align_corners=True)
            mask_small = compute_morphological_brain_mask(t_small[0, 0].numpy())
            t_mask_hi = F.interpolate(
                torch.from_numpy(mask_small.astype(np.float32)).unsqueeze(0).unsqueeze(0),
                size=vol_iso.shape,
                mode="trilinear",
                align_corners=True,
            )
            mask = t_mask_hi[0, 0].numpy() > 0.5
        else:
            mask = compute_morphological_brain_mask(vol_iso)
        mask_frac = float(np.mean(mask))
        if 0.03 <= mask_frac <= 0.70:
            vol_iso = vol_iso * mask.astype(np.float32)
        else:
            max_v = float(np.max(vol_iso))
            mask = (vol_iso > max(1e-6, 0.02 * max_v)) if max_v > 0 else np.ones_like(vol_iso, dtype=bool)
    else:
        max_v = float(np.max(vol_iso))
        mask = (vol_iso > max(1e-6, 0.02 * max_v)) if max_v > 0 else np.ones_like(vol_iso, dtype=bool)
        if seg_iso is not None and np.any(seg_iso > 0):
            mask = mask | (seg_iso > 0)

    # 2. Extract foreground bounding cube so full brain sits cleanly inside [-0.72, 0.72]^3
    coords = np.argwhere(mask)
    D, H, W = vol_iso.shape
    a_zyx = (1.0, 1.0, 1.0)
    b_zyx = (0.0, 0.0, 0.0)
    cube_side = max(D, H, W)
    cube_start = (0, 0, 0)

    if len(coords) > 64:
        z0, y0, x0 = coords.min(axis=0)
        z1, y1, x1 = coords.max(axis=0) + 1
        span = int(max(z1 - z0, y1 - y0, x1 - x0))
        cube_side = max(16, int(np.ceil(span / max(0.3, 1.0 - 2.0 * margin_fraction))))
        cz, cy, cx = (z0 + z1) // 2, (y0 + y1) // 2, (x0 + x1) // 2

        sz0, sy0, sx0 = cz - cube_side // 2, cy - cube_side // 2, cx - cube_side // 2
        cube_start = (int(sz0), int(sy0), int(sx0))

        cube_vol = np.zeros((cube_side, cube_side, cube_side), dtype=np.float32)
        src_z0, dst_z0 = max(0, sz0), max(0, -sz0)
        src_z1 = min(D, sz0 + cube_side)
        src_y0, dst_y0 = max(0, sy0), max(0, -sy0)
        src_y1 = min(H, sy0 + cube_side)
        src_x0, dst_x0 = max(0, sx0), max(0, -sx0)
        src_x1 = min(W, sx0 + cube_side)

        dz, dy, dx = src_z1 - src_z0, src_y1 - src_y0, src_x1 - src_x0
        if dz > 0 and dy > 0 and dx > 0:
            cube_vol[dst_z0:dst_z0 + dz, dst_y0:dst_y0 + dy, dst_x0:dst_x0 + dx] = vol_iso[
                src_z0:src_z1, src_y0:src_y1, src_x0:src_x1
            ]
            t_cube = torch.from_numpy(cube_vol).unsqueeze(0).unsqueeze(0)
            if seg_iso is not None:
                cube_seg = np.zeros((cube_side, cube_side, cube_side), dtype=np.float32)
                cube_seg[dst_z0:dst_z0 + dz, dst_y0:dst_y0 + dy, dst_x0:dst_x0 + dx] = seg_iso[
                    src_z0:src_z1, src_y0:src_y1, src_x0:src_x1
                ]
                t_cseg = torch.from_numpy(cube_seg).unsqueeze(0).unsqueeze(0)
            else:
                t_cseg = None

            Lm1 = float(max(1, cube_side - 1))
            a_zyx = tuple((float(M - 1) / Lm1) if M > 1 else 1.0 for M in (D, H, W))
            b_zyx = tuple((float(M - 2 * s0 - cube_side) / Lm1) for M, s0 in zip((D, H, W), cube_start))
        else:
            t_cube = t_vol
            t_cseg = t_seg
    else:
        t_cube = t_vol
        t_cseg = t_seg

    # 3. Resample canonical brain cube to target_shape and normalize intensities to [0, 1]
    out_vol = F.interpolate(t_cube, size=target_shape, mode="trilinear", align_corners=True)[0, 0].numpy()
    nz = out_vol[out_vol > 0.0]
    if len(nz) > 10:
        p1, p99 = np.percentile(nz, [1.0, 99.0])
        if p99 > p1:
            fg = out_vol > 0.0
            clipped = np.clip(out_vol[fg], p1, p99)
            norm = np.zeros_like(out_vol, dtype=np.float32)
            norm[fg] = (clipped - p1) / (p99 - p1)
            out_vol = norm

    transform_info = {
        "native_shape": native_shape,
        "iso_shape": iso_shape,
        "target_shape": tuple(int(s) for s in target_shape),
        "cube_start_zyx": cube_start,
        "cube_side": int(cube_side),
        # Grid order is (X, Y, Z) -> reverse of (Z, Y, X)
        "scale_xyz": (a_zyx[2], a_zyx[1], a_zyx[0]),
        "offset_xyz": (b_zyx[2], b_zyx[1], b_zyx[0]),
        "skull_stripped": bool(do_strip),
    }

    if t_cseg is not None:
        out_seg = F.interpolate(t_cseg, size=target_shape, mode="nearest")[0, 0].numpy().astype(np.int32)
        if return_transform:
            return out_vol.astype(np.float32), out_seg, transform_info
        return out_vol.astype(np.float32), out_seg
    if return_transform:
        return out_vol.astype(np.float32), transform_info
    return out_vol.astype(np.float32)


def align_center_of_mass_3d(
    moving: np.ndarray,
    fixed: np.ndarray
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Rigidly shifts moving volume so its foreground center of mass matches fixed volume.

    Args:
        moving: 3D moving MRI volume
        fixed: 3D fixed MRI volume

    Returns:
        shifted_moving: Moving volume translated to match fixed center of mass
        shift_vector: (shift_z, shift_y, shift_x) in voxels
    """
    m_mask = moving > 0.05
    f_mask = fixed > 0.05
    if not np.any(m_mask) or not np.any(f_mask):
        return moving.copy(), (0.0, 0.0, 0.0)

    m_com = ndi.center_of_mass(m_mask.astype(np.float32))
    f_com = ndi.center_of_mass(f_mask.astype(np.float32))
    shift = np.array(f_com) - np.array(m_com)

    shifted = ndi.shift(moving, shift, order=1, mode="nearest")
    return shifted.astype(np.float32), tuple(float(s) for s in shift)


def _rot_matrix_axis_angle(axis: int, rad: float) -> np.ndarray:
    c, s = float(np.cos(rad)), float(np.sin(rad))
    if axis == 0:  # X
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)
    elif axis == 1:  # Y
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def align_rigid_principal_axes_3d(
    moving: np.ndarray,
    fixed: np.ndarray,
    refine_angles: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast 3D rigid (SO(3) + translation) pre-alignment using Center-of-Mass, PCA principal axes, and NCC search.

    Works completely in normalized [-1, 1]^3 (X, Y, Z) coordinates so the resulting (3, 4) transform
    composes analytically with `SymplNet3D` diffeomorphisms while preserving det(J) > 0 strictly.
    If moving is already well-aligned (identity wins), returns `(moving.copy(), I_3|0)` with zero blur.

    Returns:
        aligned_moving: Rigidly pre-aligned 3D moving volume
        theta_xyz: (3, 4) float32 transform mapping fixed normalized [-1, 1]^3 -> moving normalized [-1, 1]^3
    """
    import torch
    import torch.nn.functional as F

    id_theta = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    m_fg = moving > 0.05
    f_fg = fixed > 0.05
    if int(np.sum(m_fg)) < 32 or int(np.sum(f_fg)) < 32:
        return moving.astype(np.float32).copy(), id_theta

    # Downsample to 32^3 for <10ms multi-candidate NCC scoring
    m_t = torch.from_numpy(moving.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    f_t = torch.from_numpy(fixed.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    s_shape = (32, 32, 32)
    m_s = F.interpolate(m_t, size=s_shape, mode="trilinear", align_corners=True)
    f_s = F.interpolate(f_t, size=s_shape, mode="trilinear", align_corners=True)

    m_s_np = m_s[0, 0].numpy()
    f_s_np = f_s[0, 0].numpy()

    def _com_and_pca_xyz(vol_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        D, H, W = vol_np.shape
        gz, gy, gx = np.linspace(-1.0, 1.0, D), np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W)
        Z, Y, X = np.meshgrid(gz, gy, gx, indexing="ij")
        w = np.clip(vol_np - 0.03, 0.0, None)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-6:
            return np.zeros(3, dtype=np.float32), np.eye(3, dtype=np.float32)
        cx = float(np.sum(w * X) / w_sum)
        cy = float(np.sum(w * Y) / w_sum)
        cz = float(np.sum(w * Z) / w_sum)
        com = np.array([cx, cy, cz], dtype=np.float32)
        pts = np.stack([(X - cx).ravel(), (Y - cy).ravel(), (Z - cz).ravel()], axis=0)
        cov = (pts * w.ravel()[None, :]) @ pts.T / w_sum
        eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
        # Sort descending eigenvalue and enforce right-handed SO(3) det=+1
        order = np.argsort(eigvals)[::-1]
        V = eigvecs[:, order].astype(np.float32)
        if np.linalg.det(V) < 0:
            V[:, 2] *= -1.0
        return com, V

    c_m, V_m = _com_and_pca_xyz(m_s_np)
    c_f, V_f = _com_and_pca_xyz(f_s_np)

    # Generate right-handed candidate rotations (Identity + 4 sign-resolved PCA alignments)
    cand_Rs: List[np.ndarray] = [np.eye(3, dtype=np.float32)]
    for s1 in (1.0, -1.0):
        for s2 in (1.0, -1.0):
            D_s = np.diag([s1, s2, s1 * s2]).astype(np.float32)
            R_k = (V_m @ D_s @ V_f.T).astype(np.float32)
            if np.linalg.det(R_k) < 0:
                R_k[:, 2] *= -1.0
            cand_Rs.append(R_k)

    f_vec = f_s_np.ravel()
    f_zero = f_vec - float(np.mean(f_vec))
    f_norm = float(np.linalg.norm(f_zero)) + 1e-8

    def _score_theta(theta_mat: np.ndarray) -> float:
        th_t = torch.from_numpy(theta_mat).unsqueeze(0)
        g = F.affine_grid(th_t, m_s.shape, align_corners=True)
        w_s = F.grid_sample(m_s, g, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0].numpy().ravel()
        w_zero = w_s - float(np.mean(w_s))
        w_norm = float(np.linalg.norm(w_zero)) + 1e-8
        return float(np.dot(w_zero, f_zero) / (w_norm * f_norm))

    def _make_theta(R_mat: np.ndarray, t_m: np.ndarray, t_f: np.ndarray) -> np.ndarray:
        th = np.zeros((3, 4), dtype=np.float32)
        th[:3, :3] = R_mat
        th[:3, 3] = t_m - (R_mat @ t_f)
        return th

    id_score = _score_theta(id_theta)
    best_R = np.eye(3, dtype=np.float32)
    best_theta = _make_theta(best_R, c_m, c_f)
    best_score = _score_theta(best_theta)

    for R_k in cand_Rs:
        th_k = _make_theta(R_k, c_m, c_f)
        sc = _score_theta(th_k)
        if sc > best_score:
            best_score = sc
            best_R = R_k
            best_theta = th_k

    # Fast local angular refinement around best candidate
    if refine_angles:
        for step_deg in (12.0, 5.0, 2.0):
            rad = step_deg * np.pi / 180.0
            improved = True
            while improved:
                improved = False
                for ax in (0, 1, 2):
                    for sgn in (-1.0, 1.0):
                        R_try = _rot_matrix_axis_angle(ax, sgn * rad) @ best_R
                        th_try = _make_theta(R_try, c_m, c_f)
                        sc = _score_theta(th_try)
                        if sc > best_score + 1e-4:
                            best_score = sc
                            best_R = R_try
                            best_theta = th_try
                            improved = True

    # Preserve exact zero-blur on already-aligned scans
    rot_angle_cos = float(np.clip((np.trace(best_R) - 1.0) * 0.5, -1.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(rot_angle_cos)))
    trans_norm = float(np.linalg.norm(best_theta[:, 3]))
    if (id_score >= best_score - 0.004) and angle_deg < 3.0 and trans_norm < 0.03:
        return moving.astype(np.float32).copy(), id_theta

    th_full = torch.from_numpy(best_theta).unsqueeze(0)
    grid_full = F.affine_grid(th_full, m_t.shape, align_corners=True)
    aligned = F.grid_sample(m_t, grid_full, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0].numpy()
    return aligned.astype(np.float32), best_theta
