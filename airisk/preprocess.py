"""Network input: CT resampled to 1.5 x 1.5 x 3.0 mm, HU clipped to [-125, 275] and standardized per volume, plus the
binary GTVp/GTVn mask on the same grid; patches of 48 x 256 x 256 voxels."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from torch import Tensor

from airisk.augment import TrainAugmentConfig, apply_train_augment
from airisk.config import CROP_JITTER, HU_WINDOW, TARGET_SPACING
from airisk.orientation import resolve_flip_z


def hn_ct_normalize(image: np.ndarray, hu_window: tuple[float, float] = HU_WINDOW) -> np.ndarray:
    """Clip to the head and neck window, then per-volume zero mean / unit variance."""
    out = image.astype(np.float32, copy=True)
    np.clip(out, hu_window[0], hu_window[1], out=out)
    mean = float(out.mean())
    std = float(out.std())
    if std < 1e-8:
        std = 1.0
    out -= mean
    out /= std
    return out


def _resample_sitk(
    sitk_img: sitk.Image,
    spacing_zyx: tuple[float, float, float],
    target_spacing: tuple[float, float, float],
    *,
    interpolator: int = sitk.sitkLinear,
) -> sitk.Image:
    zoom = [s / t for s, t in zip(spacing_zyx, target_spacing)]
    if all(abs(z - 1.0) < 1e-3 for z in zoom):
        return sitk_img
    original_size = sitk_img.GetSize()
    spacing_xyz = spacing_zyx[::-1]
    target_spacing_xyz = target_spacing[::-1]
    new_size = [max(1, int(round(original_size[i] * spacing_xyz[i] / target_spacing_xyz[i]))) for i in range(3)]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing[::-1])
    resampler.SetSize(new_size)
    resampler.SetInterpolator(interpolator)
    resampler.SetOutputOrigin(sitk_img.GetOrigin())
    resampler.SetOutputDirection(sitk_img.GetDirection())
    return resampler.Execute(sitk_img)


def load_ct_sitk(ct_path: str | Path, target_spacing: tuple[float, float, float] = TARGET_SPACING) -> sitk.Image:
    """Load the CT and resample it (linear) to target_spacing."""
    sitk_img = sitk.ReadImage(str(ct_path))
    spacing_xyz = sitk_img.GetSpacing()
    spacing_zyx = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
    return _resample_sitk(sitk_img, spacing_zyx, target_spacing, interpolator=sitk.sitkLinear)


def load_seg_mask(seg_path: str | Path, ct_reference_sitk: sitk.Image) -> np.ndarray:
    """Binary mask (GTVp or GTVn) resampled (nearest neighbour) to the grid of the resampled CT."""
    seg_sitk = sitk.ReadImage(str(seg_path))
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ct_reference_sitk)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    aligned = resampler.Execute(seg_sitk)
    return (sitk.GetArrayFromImage(aligned) >= 1).astype(np.float32)


def flip_volume_z(volume: np.ndarray) -> np.ndarray:
    """Reverse the z axis of [Z,Y,X] or [C,Z,Y,X]."""
    return np.flip(volume, axis=volume.ndim - 3).copy()


def load_volumes(
    ct_path: str | Path,
    seg_path: str | Path,
    *,
    cohort: str | None = None,
    patient_id: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resampled, normalized CT [Z,Y,X] and binary mask [Z,Y,X] on the same grid."""
    if not Path(seg_path).exists():
        raise FileNotFoundError(f"segmentation not found: {seg_path} (scripts/segment_nnunet.py)")
    ct_sitk = load_ct_sitk(ct_path)
    ct = hn_ct_normalize(sitk.GetArrayFromImage(ct_sitk))
    seg_mask = load_seg_mask(seg_path, ct_sitk)
    if resolve_flip_z(cohort, patient_id):
        ct, seg_mask = flip_volume_z(ct), flip_volume_z(seg_mask)
    return ct, seg_mask


def pad_volume_to_min_shape(image: np.ndarray, patch_size: tuple[int, int, int]) -> np.ndarray:
    """Zero-pad [Z,Y,X] symmetrically to at least patch_size."""
    pad = []
    for dim, target in zip(image.shape, patch_size):
        extra = max(0, target - dim)
        pad.extend([extra // 2, extra - extra // 2])
    if any(p > 0 for p in pad):
        image = np.pad(image, [(pad[i], pad[i + 1]) for i in range(0, 6, 2)], mode="constant")
    return image


def _axis_start(max_start: int, *, training: bool, crop_jitter: int) -> int:
    if max_start <= 0:
        return 0
    start = max_start // 2
    if training and crop_jitter > 0:
        offset = int(np.random.randint(-crop_jitter, crop_jitter + 1))
        start = int(np.clip(start + offset, 0, max_start))
    return start


def crop_starts(
    shape: tuple[int, int, int],
    patch_size: tuple[int, int, int],
    *,
    training: bool,
    crop_jitter: int = CROP_JITTER,
) -> tuple[int, int, int]:
    """Start of the central patch; in training shifted by up to +-crop_jitter voxels per axis."""
    padded_shape = tuple(max(s, p) for s, p in zip(shape, patch_size))
    return tuple(_axis_start(padded_shape[a] - patch_size[a], training=training, crop_jitter=crop_jitter)
                 for a in range(3))


def extract_patch(volume: np.ndarray, start_zyx: tuple[int, int, int], patch_size: tuple[int, int, int]) -> np.ndarray:
    z, y, x = start_zyx
    dz, dy, dx = patch_size
    return volume[..., z : z + dz, y : y + dy, x : x + dx]


def central_patch(
    volume: np.ndarray,
    patch_size: tuple[int, int, int],
    *,
    training: bool,
    crop_jitter: int = CROP_JITTER,
) -> np.ndarray:
    """volume [C,Z,Y,X] -> patch [C, *patch_size] (same crop for all channels; mask binarized)."""
    padded = np.stack([pad_volume_to_min_shape(volume[i], patch_size) for i in range(volume.shape[0])], axis=0)
    starts = crop_starts(padded.shape[1:], patch_size, training=training, crop_jitter=crop_jitter)
    patch = extract_patch(padded, starts, patch_size).astype(np.float32)
    patch[1:] = (patch[1:] >= 0.5).astype(np.float32)
    return patch


def get_z_sliding_starts(shape: tuple[int, int, int], patch_size: tuple[int, int, int], z_stride: int) -> list[int]:
    z_dim, z_patch = shape[0], patch_size[0]
    if z_dim <= z_patch:
        return [0]
    positions = list(range(0, z_dim - z_patch + 1, z_stride))
    if positions[-1] != z_dim - z_patch:
        positions.append(z_dim - z_patch)
    return positions


def get_xy_center_start(shape: tuple[int, int, int], patch_size: tuple[int, int, int]) -> tuple[int, int]:
    return tuple(max(shape[a] - patch_size[a], 0) // 2 for a in (1, 2))


def load_full_volume_channels(
    ct_path: str | Path,
    seg_path: str | Path,
    *,
    cohort: str | None = None,
    patient_id: str | None = None,
) -> np.ndarray:
    """[2, Z, Y, X]: normalized CT and binary mask."""
    ct, seg_mask = load_volumes(ct_path, seg_path, cohort=cohort, patient_id=patient_id)
    return np.stack([ct, seg_mask], axis=0)


def load_ct_patch(
    ct_path: str | Path,
    seg_path: str | Path,
    patch_size: tuple[int, int, int],
    *,
    training: bool,
    crop_jitter: int = CROP_JITTER,
    augment: TrainAugmentConfig | None = None,
    cohort: str | None = None,
    patient_id: str | None = None,
) -> np.ndarray:
    """One patch [2, *patch_size]: central (validation) or central +- jitter and augmented (training)."""
    volume = load_full_volume_channels(ct_path, seg_path, cohort=cohort, patient_id=patient_id)
    patch = central_patch(volume, patch_size, training=training, crop_jitter=crop_jitter)
    if training and augment is not None:
        patch = apply_train_augment(patch, augment)
    return patch


def to_tensor(image: np.ndarray) -> Tensor:
    return torch.from_numpy(np.ascontiguousarray(image)).float()
