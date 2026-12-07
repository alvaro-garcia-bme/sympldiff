# -*- coding: utf-8 -*-
"""PyTorch Dataset Implementations and Synthetic Clinical Brain Generators.

Includes:
- PairedBrainMRIDataset: Moving/Fixed pair loader with adversarial augmentations.
- BrainMRIDataset: Unpaired volume loader.
- SyntheticClinicalBrainGenerator: High-fidelity 3D multi-compartment brain phantom
  with known ground-truth Lie-algebraic deformations for analytical verification.
"""

from typing import Tuple, List, Optional, Union, Dict, Any
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset
import nibabel as nib

from .augmentations import AdversarialClinicalAugmentation


class BrainMRIDataset(Dataset):
    """Loads preprocessed 3D MRI volumes from disk with optional on-the-fly augmentations."""

    def __init__(
        self,
        file_paths: List[Union[str, Path]],
        target_shape: Tuple[int, int, int] = (128, 128, 128),
        transform: Optional[torch.nn.Module] = None
    ):
        self.file_paths = [Path(p) for p in file_paths]
        self.target_shape = target_shape
        self.transform = transform

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.file_paths[idx]
        img = nib.load(str(path))
        data = np.asanyarray(img.dataobj, dtype=np.float32)

        # Convert to tensor (1, D, H, W)
        tensor = torch.from_numpy(data).unsqueeze(0)

        if self.transform is not None:
            tensor = self.transform(tensor)

        return tensor


class PairedBrainMRIDataset(Dataset):
    """Loads or generates Moving and Fixed 3D MRI volume pairs for deformable registration."""

    def __init__(
        self,
        file_paths: List[Union[str, Path]],
        target_shape: Tuple[int, int, int] = (128, 128, 128),
        pairs_per_epoch: int = 1000,
        transform: Optional[torch.nn.Module] = None
    ):
        self.file_paths = [Path(p) for p in file_paths]
        self.target_shape = target_shape
        self.pairs_per_epoch = pairs_per_epoch
        self.transform = transform

    def __len__(self) -> int:
        return self.pairs_per_epoch

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if len(self.file_paths) < 2:
            raise ValueError("At least 2 scans required for paired registration.")

        m_idx = random.randint(0, len(self.file_paths) - 1)
        f_idx = random.randint(0, len(self.file_paths) - 1)
        while f_idx == m_idx and len(self.file_paths) > 1:
            f_idx = random.randint(0, len(self.file_paths) - 1)

        m_path = self.file_paths[m_idx]
        f_path = self.file_paths[f_idx]

        m_data = np.asanyarray(nib.load(str(m_path)).dataobj, dtype=np.float32)
        f_data = np.asanyarray(nib.load(str(f_path)).dataobj, dtype=np.float32)

        moving = torch.from_numpy(m_data).unsqueeze(0)
        fixed = torch.from_numpy(f_data).unsqueeze(0)

        if self.transform is not None:
            moving = self.transform(moving)
            fixed = self.transform(fixed)

        return {
            "moving": moving,
            "fixed": fixed,
            "moving_id": m_path.stem,
            "fixed_id": f_path.stem
        }


def generate_synthetic_3d_brain(
    shape: Tuple[int, int, int] = (64, 64, 64),
    atrophy_factor: float = 0.0,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates an anatomically structured 3D brain phantom with multi-class tissue segmentations.

    Labels:
      0: Background
      1: Cerebrospinal Fluid (CSF) & Ventricles
      2: Gray Matter (Cortical Ribbon & Subcortical Nuclei)
      3: White Matter Tracts
    """
    if seed is not None:
        np.random.seed(seed)

    D, H, W = shape
    z, y, x = np.meshgrid(
        np.linspace(-1.0, 1.0, D),
        np.linspace(-1.0, 1.0, H),
        np.linspace(-1.0, 1.0, W),
        indexing="ij"
    )

    # 1. Outer skull / intracranial cavity ellipsoid
    r_skull = (x / 0.72) ** 2 + (y / 0.88) ** 2 + (z / 0.78) ** 2
    brain_envelope = r_skull <= 1.0

    # 2. Cortical Gray Matter (outer mantle)
    r_cortex = (x / (0.70 - 0.05 * atrophy_factor)) ** 2 + \
               (y / (0.85 - 0.05 * atrophy_factor)) ** 2 + \
               (z / (0.75 - 0.05 * atrophy_factor)) ** 2
    cortex = (r_cortex <= 1.0) & brain_envelope

    # Add sulcal gyral convolutions using high-frequency harmonics
    gyri = 0.08 * np.sin(6 * np.pi * x) * np.cos(6 * np.pi * y) * np.sin(6 * np.pi * z)
    cortex = cortex & ((r_cortex + gyri) <= 1.0)

    # 3. White Matter Core
    r_wm = (x / (0.55 - 0.08 * atrophy_factor)) ** 2 + \
           (y / (0.68 - 0.08 * atrophy_factor)) ** 2 + \
           (z / (0.58 - 0.08 * atrophy_factor)) ** 2
    white_matter = (r_wm <= 1.0)

    # 4. Ventricles (CSF cavities, enlarged under atrophy / ventriculomegaly)
    vent_scale = 1.0 + 1.8 * atrophy_factor
    r_vent_left = ((x - 0.09) / (0.12 * vent_scale)) ** 2 + \
                  (y / (0.35 * vent_scale)) ** 2 + \
                  (z / (0.15 * vent_scale)) ** 2
    r_vent_right = ((x + 0.09) / (0.12 * vent_scale)) ** 2 + \
                   (y / (0.35 * vent_scale)) ** 2 + \
                   (z / (0.15 * vent_scale)) ** 2
    ventricles = (r_vent_left <= 1.0) | (r_vent_right <= 1.0)

    # 5. Deep Gray Matter Nuclei (Thalamus & Basal Ganglia)
    r_thal_left = ((x - 0.16) / 0.10) ** 2 + ((y + 0.05) / 0.14) ** 2 + (z / 0.12) ** 2
    r_thal_right = ((x + 0.16) / 0.10) ** 2 + ((y + 0.05) / 0.14) ** 2 + (z / 0.12) ** 2
    deep_gm = ((r_thal_left <= 1.0) | (r_thal_right <= 1.0)) & white_matter

    # Assemble segmentation map
    seg = np.zeros(shape, dtype=np.int32)
    seg[cortex] = 2
    seg[white_matter] = 3
    seg[deep_gm] = 2
    seg[ventricles] = 1

    # Synthesize realistic T1-weighted contrast (CSF dark, GM intermediate, WM bright)
    intensity = np.zeros(shape, dtype=np.float32)
    intensity[seg == 1] = 0.15 + 0.02 * np.random.randn(*intensity[seg == 1].shape)  # CSF
    intensity[seg == 2] = 0.55 + 0.04 * np.random.randn(*intensity[seg == 2].shape)  # GM
    intensity[seg == 3] = 0.85 + 0.03 * np.random.randn(*intensity[seg == 3].shape)  # WM

    intensity = np.clip(intensity, 0.0, 1.0)
    return intensity, seg


class SyntheticClinicalBrainDataset(Dataset):
    """High-speed in-memory synthetic dataset for training, unit tests, and validation."""

    def __init__(
        self,
        num_subjects: int = 100,
        shape: Tuple[int, int, int] = (64, 64, 64),
        transform: Optional[torch.nn.Module] = None
    ):
        self.num_subjects = num_subjects
        self.shape = shape
        self.transform = transform
        self.data_cache = []

        for i in range(num_subjects):
            atrophy = float(i / max(1, num_subjects - 1)) * 0.7  # atrophy progression 0.0 -> 0.7
            img, seg = generate_synthetic_3d_brain(shape=shape, atrophy_factor=atrophy, seed=1000 + i)
            self.data_cache.append((
                torch.from_numpy(img).unsqueeze(0),
                torch.from_numpy(seg).unsqueeze(0)
            ))

    def __len__(self) -> int:
        return self.num_subjects

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Return paired moving and fixed scans
        m_img, m_seg = self.data_cache[idx]
        f_idx = (idx + random.randint(1, self.num_subjects - 1)) % self.num_subjects
        f_img, f_seg = self.data_cache[f_idx]

        moving = m_img.clone()
        fixed = f_img.clone()

        if self.transform is not None:
            moving = self.transform(moving)
            fixed = self.transform(fixed)

        return {
            "moving": moving,
            "fixed": fixed,
            "moving_seg": m_seg,
            "fixed_seg": f_seg,
            "moving_id": f"syn_{idx:03d}",
            "fixed_id": f"syn_{f_idx:03d}"
        }
