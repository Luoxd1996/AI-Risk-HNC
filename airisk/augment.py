"""Training-time augmentation of a CT + mask patch [C, Z, Y, X] (augment=nnunet_ct of the published model).

nnU-Net default probabilities: mirroring in y and x, in-plane rotation, isotropic scaling, brightness, contrast,
gamma, Gaussian noise and blur, simulated low resolution. No elastic deformation and no z mirroring (head and neck
orientation). Spatial transforms apply to all channels (mask: nearest neighbour, binarized); intensity transforms to
the CT channel only, after hn_ct_normalize.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, rotate as nd_rotate, zoom as nd_zoom


@dataclass(frozen=True)
class TrainAugmentConfig:
    p_intensity_block: float = 1.0
    p_multiplicative: float = 0.15
    multiplicative_range: tuple[float, float] = (0.75, 1.25)
    p_additive: float = 0.0
    additive_range: float = 0.25
    p_contrast: float = 0.15
    contrast_range: tuple[float, float] = (0.75, 1.25)
    p_gamma: float = 0.3
    gamma_range: tuple[float, float] = (0.7, 1.5)
    p_gaussian_noise: float = 0.1
    noise_std_range: tuple[float, float] = (0.0, 0.1)
    p_gaussian_blur: float = 0.2
    blur_sigma_range: tuple[float, float] = (0.5, 1.0)
    p_flip_y: float = 0.5
    p_flip_x: float = 0.5
    p_rotate: float = 0.2
    max_rotate_deg: float = 10.0
    p_scale: float = 0.2
    scale_range: tuple[float, float] = (0.85, 1.15)
    p_low_res: float = 0.25
    low_res_scale_range: tuple[float, float] = (0.5, 1.0)


NNUNET_CT_CONFIG = TrainAugmentConfig()


def resolve_augment_config(mode: str | None) -> TrainAugmentConfig | None:
    if not mode or mode == "none":
        return None
    if mode == "nnunet_ct":
        return NNUNET_CT_CONFIG
    raise ValueError(f"Unknown augment mode: {mode!r} (use none or nnunet_ct)")


def _gamma(ct: np.ndarray, cfg: TrainAugmentConfig, rng: np.random.Generator) -> np.ndarray:
    lo, hi = float(ct.min()), float(ct.max())
    if hi - lo < 1e-6:
        return ct
    norm = (ct - lo) / (hi - lo)
    gamma = rng.uniform(*cfg.gamma_range)
    if rng.random() < 0.5:
        gamma = 1.0 / gamma
    return np.power(norm, gamma, dtype=np.float32) * (hi - lo) + lo


def _gaussian_noise(ct: np.ndarray, cfg: TrainAugmentConfig, rng: np.random.Generator) -> np.ndarray:
    std = rng.uniform(*cfg.noise_std_range)
    if std <= 0:
        return ct
    return ct + rng.normal(0.0, std, size=ct.shape).astype(np.float32)


def _crop_or_pad(arr: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if arr.shape == shape:
        return arr.astype(np.float32, copy=False)
    out = np.zeros(shape, dtype=np.float32)
    src, dst = [], []
    for a, t in zip(arr.shape, shape):
        if a >= t:
            start = (a - t) // 2
            src.append(slice(start, start + t))
            dst.append(slice(0, t))
        else:
            start = (t - a) // 2
            src.append(slice(0, a))
            dst.append(slice(start, start + a))
    out[tuple(dst)] = np.asarray(arr[tuple(src)], dtype=np.float32)
    return out


def _resize_spatial(arr: np.ndarray, shape: tuple[int, ...], order: int) -> np.ndarray:
    if arr.shape == shape:
        return arr.astype(np.float32, copy=False)
    factors = tuple(t / s for t, s in zip(shape, arr.shape))
    zoomed = nd_zoom(arr, factors, order=order, mode="nearest", prefilter=order > 0)
    return _crop_or_pad(np.asarray(zoomed, dtype=np.float32), shape)


def _isotropic_scale(volume: np.ndarray, factor: float) -> np.ndarray:
    """Zoom all channels (CT linear, mask nearest + binarized), then crop/pad back to the patch size."""
    if abs(factor - 1.0) < 1e-3:
        return volume
    c, z, y, x = volume.shape
    target = tuple(max(1, int(round(s * factor))) for s in (z, y, x))
    out = np.empty_like(volume, dtype=np.float32)
    for ch in range(c):
        out[ch] = _crop_or_pad(_resize_spatial(volume[ch], target, order=1 if ch == 0 else 0), (z, y, x))
        if ch > 0:
            out[ch] = (out[ch] >= 0.5).astype(np.float32)
    return out


def _simulate_low_res(ct: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 0.999:
        return ct
    down_shape = tuple(max(1, int(round(s * scale))) for s in ct.shape)
    return _resize_spatial(_resize_spatial(ct, down_shape, order=1), ct.shape, order=1)


def _intensity_augment(ct: np.ndarray, cfg: TrainAugmentConfig, rng: np.random.Generator) -> np.ndarray:
    if rng.random() >= cfg.p_intensity_block:
        return ct
    out = ct
    if rng.random() < cfg.p_multiplicative:
        out = out * rng.uniform(*cfg.multiplicative_range)
    if rng.random() < cfg.p_additive:
        out = out + rng.uniform(-cfg.additive_range, cfg.additive_range)
    if rng.random() < cfg.p_contrast:
        contrast = rng.uniform(*cfg.contrast_range)
        mean = float(out.mean())
        out = mean + contrast * (out - mean)
    if rng.random() < cfg.p_gamma:
        out = _gamma(out, cfg, rng)
    if rng.random() < cfg.p_gaussian_noise:
        out = _gaussian_noise(out, cfg, rng)
    if rng.random() < cfg.p_gaussian_blur:
        out = gaussian_filter(out, sigma=rng.uniform(*cfg.blur_sigma_range), mode="nearest").astype(
            np.float32, copy=False)
    return out


def _rotate_yx_slices(volume: np.ndarray, angle_deg: float) -> np.ndarray:
    c, z, _, _ = volume.shape
    out = np.empty_like(volume)
    for ch in range(c):
        order = 1 if ch == 0 else 0
        for zi in range(z):
            out[ch, zi] = nd_rotate(volume[ch, zi], angle=angle_deg, axes=(0, 1), reshape=False, order=order,
                                    mode="nearest", prefilter=order > 0)
    if c > 1:
        out[1:] = (out[1:] >= 0.5).astype(volume.dtype)
    return out


def apply_train_augment(
    patch: np.ndarray,
    cfg: TrainAugmentConfig,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Augment a patch [C, Z, Y, X]; returns a new array."""
    if patch.ndim != 4:
        raise ValueError(f"Expected [C,Z,Y,X], got shape {patch.shape}")
    rng = rng or np.random.default_rng()
    out = np.array(patch, copy=True)

    if cfg.p_flip_y > 0 and rng.random() < cfg.p_flip_y:
        out = np.flip(out, axis=2).copy()
    if cfg.p_flip_x > 0 and rng.random() < cfg.p_flip_x:
        out = np.flip(out, axis=3).copy()
    if cfg.p_rotate > 0 and rng.random() < cfg.p_rotate:
        angle = rng.uniform(-cfg.max_rotate_deg, cfg.max_rotate_deg)
        if abs(angle) > 1e-3:
            out = _rotate_yx_slices(out, angle)
    if cfg.p_scale > 0 and rng.random() < cfg.p_scale:
        out = _isotropic_scale(out, float(rng.uniform(*cfg.scale_range)))

    out[0] = _intensity_augment(out[0], cfg, rng)
    if cfg.p_low_res > 0 and rng.random() < cfg.p_low_res:
        out[0] = _simulate_low_res(out[0], float(rng.uniform(*cfg.low_res_scale_range)))
    return out.astype(np.float32, copy=False)
