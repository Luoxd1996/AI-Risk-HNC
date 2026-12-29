"""Head and neck crop of the planning CT (and of its nnU-Net segmentation), as done for the paper.

1. TotalSegmentator (roi_subset, preset of the paper: cervical vertebrae C1-C7, thyroid gland, esophagus, trachea,
   common carotid arteries; --robust_crop) on the full CT.
2. z range: from 20 mm above the cranial end of C1 to 30 mm below the caudal end of C7 (C2 / C6 with one vertebral
   height when C1 / C7 is missing or implausible); ranges shorter than 60 slices are widened symmetrically to 60.
3. The CT and the segmentation (made on the full CT, nearest-neighbour aligned to the CT grid) are cut to that z range
   (the full axial field of view is kept) and stored in RAS orientation (nibabel as_closest_canonical).
The bounds and crop functions are those of the original preprocessing scripts, unchanged.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine
from nibabel.processing import resample_from_to

ROI_CLASSES = (
    "thyroid_gland",
    "esophagus",
    "trachea",
    "common_carotid_artery_right",
    "common_carotid_artery_left",
    *(f"vertebrae_C{i}" for i in range(7, 0, -1)),  # C7..C1
)
SUPERIOR_MM = 20.0  # above C1
INFERIOR_MM = 30.0  # below C7
MIN_SLICES = 60

ALL_CERVICAL_STEMS = tuple(f"vertebrae_C{i}" for i in range(1, 8))
DEFAULT_C1_BODY_MM = 24.0  # median C1 height in the data (~12 slices x 2 mm)
DEFAULT_C7_BODY_MM = 30.0  # median C7 height (~15 slices x 2 mm)
MAX_VERTEBRA_BODY_MM = 35.0  # upper limit when a vertebra mask is stretched along k
MAX_C7_ANCHOR_SLICES = 22  # a longer C7 mask is unreliable: use the most caudal end of C2-C7


def _resample_seg_to_ct(ct_img: nib.Nifti1Image, seg_img: nib.Nifti1Image) -> nib.Nifti1Image:
    if ct_img.shape == seg_img.shape and np.allclose(ct_img.affine, seg_img.affine, atol=1e-3):
        return seg_img
    return resample_from_to(seg_img, ct_img, order=0)


def _find_seg(seg_dir: Path, stem: str) -> Path | None:
    for name in (f"{stem}.nii.gz", f"{stem}.nii", f"{stem.lower()}.nii.gz", f"{stem.lower()}.nii"):
        p = seg_dir / name
        if p.is_file():
            return p
    return None


def _k_range_from_stem(ct_img: nib.Nifti1Image, seg_dir: Path, stem: str) -> tuple[int, int] | None:
    path = _find_seg(seg_dir, stem)
    if path is None:
        return None
    seg = _resample_seg_to_ct(ct_img, nib.load(str(path)))
    ijks = np.column_stack(np.where(np.asarray(seg.dataobj) != 0))
    if ijks.size == 0:
        return None
    k_min = int(ijks[:, 2].min())
    k_max = int(ijks[:, 2].max())
    return k_min, k_max


def _spacing_k_mm(affine: np.ndarray) -> float:
    return float(np.linalg.norm(affine.astype(np.float64)[:3, 2]))


def _vert_extent_mm(k_range: tuple[int, int], sk: float) -> float:
    return float(k_range[1] - k_range[0] + 1) * sk


def _clamp_vert_body_mm(mm: float, *, default_mm: float = DEFAULT_C1_BODY_MM) -> float:
    if mm < 2.0:
        return default_mm
    return min(max(mm, 2.0), MAX_VERTEBRA_BODY_MM)


def _estimate_c1_height_mm(c1: tuple[int, int] | None, sk: float) -> float:
    """Height of C1 (typical value when C1 is missing; not the C2 mask height)."""
    if c1 is not None:
        return _clamp_vert_body_mm(_vert_extent_mm(c1, sk), default_mm=DEFAULT_C1_BODY_MM)
    return DEFAULT_C1_BODY_MM


def _estimate_c7_height_mm(c7: tuple[int, int] | None, sk: float) -> float:
    if c7 is not None:
        return _clamp_vert_body_mm(_vert_extent_mm(c7, sk), default_mm=DEFAULT_C7_BODY_MM)
    return DEFAULT_C7_BODY_MM


def _head_at_high_k(
    c1: tuple[int, int] | None,
    c2: tuple[int, int] | None,
    c6: tuple[int, int] | None,
    c7: tuple[int, int] | None,
) -> bool:
    """True: the head is toward higher k (as in most scans)."""
    if c1 is not None and c7 is not None:
        return c1[1] > c7[0]
    if c2 is not None and c7 is not None:
        return c2[1] > c7[0]
    if c2 is not None and c6 is not None:
        return c2[1] > c6[0]
    return True


def _head_k(r: tuple[int, int], head_high_k: bool) -> int:
    return r[1] if head_high_k else r[0]


def _foot_k(r: tuple[int, int], head_high_k: bool) -> int:
    return r[0] if head_high_k else r[1]


def _c7_anchor_ok(
    c6: tuple[int, int] | None,
    c7: tuple[int, int],
    *,
    head_high_k: bool,
) -> bool:
    """Whether the C7 mask can anchor the caudal bound (rejects a spurious C7 cranial to C6)."""
    if c6 is None:
        return True
    if head_high_k:
        return c7[0] <= c6[0]
    return c7[1] >= c6[1]


def _most_inferior_foot_k(
    ranges: dict[str, tuple[int, int] | None],
    *,
    head_high_k: bool,
) -> int | None:
    """Most caudal end among C2-C7 (lowest or highest k depending on head direction)."""
    feet: list[int] = []
    for stem in (
        "vertebrae_C2",
        "vertebrae_C3",
        "vertebrae_C4",
        "vertebrae_C5",
        "vertebrae_C6",
        "vertebrae_C7",
    ):
        r = ranges.get(stem)
        if r is not None:
            feet.append(_foot_k(r, head_high_k))
    if not feet:
        return None
    return min(feet) if head_high_k else max(feet)


def _most_superior_head_k(
    ranges: dict[str, tuple[int, int] | None],
    *,
    head_high_k: bool,
) -> int | None:
    heads: list[int] = []
    for stem in ("vertebrae_C2", "vertebrae_C3"):
        r = ranges.get(stem)
        if r is not None:
            heads.append(_head_k(r, head_high_k))
    if not heads:
        return None
    return max(heads) if head_high_k else min(heads)


def _c7_reliable(c6: tuple[int, int] | None, c7: tuple[int, int], *, head_high_k: bool) -> bool:
    if not _c7_anchor_ok(c6, c7, head_high_k=head_high_k):
        return False
    return (c7[1] - c7[0] + 1) <= MAX_C7_ANCHOR_SLICES


def _world_z_at_k(affine: np.ndarray, k: int) -> float:
    xyz = apply_affine(affine, np.array([[0.5, 0.5, k + 0.5]], dtype=np.float64))
    return float(xyz[0, 2])


def _load_vertebra_ranges(
    ct_img: nib.Nifti1Image, seg_dir: Path
) -> dict[str, tuple[int, int] | None]:
    return {stem: _k_range_from_stem(ct_img, seg_dir, stem) for stem in ALL_CERVICAL_STEMS}


def resolve_z_crop_bounds(
    ct_img: nib.Nifti1Image,
    seg_dir: Path,
    *,
    superior_mm: float,
    inferior_mm: float,
) -> tuple[dict, str]:
    """
    Cranial bound: C1 + superior_mm; caudal bound: C7 - inferior_mm (k_max / k_min of C1 / C7 when the head is
    toward higher k). Missing C1 -> C2 plus one C1 height; missing C7 -> C6 plus one C7 height; an implausible C7
    (cranial to C6) -> C6. Scans with the head toward lower k are handled by swapping the ends.
    """
    nk = int(ct_img.shape[2])
    sk = _spacing_k_mm(ct_img.affine)
    ranges = _load_vertebra_ranges(ct_img, seg_dir)

    rec: dict = {
        "k_bottom": "",
        "k_top": "",
        "z_bottom_mm": "",
        "z_top_mm": "",
        "k_c7_min": "",
        "k_c1_max": "",
        "superior_stem": "",
        "inferior_stem": "",
        "k_superior_max": "",
        "k_inferior_min": "",
    }

    c1 = ranges.get("vertebrae_C1")
    c2 = ranges.get("vertebrae_C2")
    c3 = ranges.get("vertebrae_C3")
    c6 = ranges.get("vertebrae_C6")
    c7 = ranges.get("vertebrae_C7")
    head_high_k = _head_at_high_k(c1, c2, c6, c7)

    if c7 is not None:
        rec["k_c7_min"] = c7[0]
    if c1 is not None:
        rec["k_c1_max"] = c1[1]

    c1_usable = c1 is not None and (
        c7 is None
        or (head_high_k and c1[1] > c7[0])
        or (not head_high_k and c1[0] < c7[1])
    )

    sup_fb = False
    if c1_usable:
        head_k = _head_k(c1, head_high_k)
        sup_mm_total = float(superior_mm)
        sup_stem = "C1"
    elif c2 is not None:
        head_k = _most_superior_head_k(ranges, head_high_k=head_high_k) or _head_k(c2, head_high_k)
        sup_mm_total = float(superior_mm) + _estimate_c1_height_mm(
            c1 if c1 is not None and not c1_usable else None, sk
        )
        sup_stem, sup_fb = "C2", True
    elif c3 is not None:
        head_k = _head_k(c3, head_high_k)
        sup_mm_total = float(superior_mm) + DEFAULT_C1_BODY_MM + 20.0
        sup_stem, sup_fb = "C3", True
    else:
        return rec, "no_superior"

    inf_fb = False
    foot_pool = _most_inferior_foot_k(ranges, head_high_k=head_high_k)
    if c7 is not None and _c7_reliable(c6, c7, head_high_k=head_high_k):
        foot_k = _foot_k(c7, head_high_k)
        inf_mm_total = float(inferior_mm)
        inf_stem = "C7"
    elif foot_pool is not None:
        foot_k = foot_pool
        inf_mm_total = float(inferior_mm)
        if c7 is None:
            inf_mm_total += _estimate_c7_height_mm(None, sk)
            inf_stem, inf_fb = "C6", True
        else:
            inf_stem, inf_fb = "C7", True
    else:
        return rec, "no_inferior"

    rec["superior_stem"] = sup_stem
    rec["inferior_stem"] = inf_stem
    rec["k_superior_max"] = head_k if head_high_k else (c1[1] if c1 else head_k)
    rec["k_inferior_min"] = foot_k if head_high_k else (c7[0] if c7 else foot_k)

    extra_sup = int(np.ceil(sup_mm_total / sk)) if sup_mm_total > 0 else 0
    extra_inf = int(np.ceil(inf_mm_total / sk)) if inf_mm_total > 0 else 0

    if head_high_k:
        k_bottom = max(0, foot_k - extra_inf)
        k_top = min(nk - 1, head_k + extra_sup)
    else:
        k_bottom = max(0, head_k - extra_sup)
        k_top = min(nk - 1, foot_k + extra_inf)

    if k_bottom > k_top:
        return rec, "invalid_range"

    rec["k_bottom"] = k_bottom
    rec["k_top"] = k_top
    rec["z_bottom_mm"] = round(_world_z_at_k(ct_img.affine, k_bottom), 2)
    rec["z_top_mm"] = round(_world_z_at_k(ct_img.affine, k_top), 2)

    if not sup_fb and not inf_fb:
        return rec, "ok"
    return rec, "ok_fallback"


def expand_k_range(
    k_bottom: int,
    k_top: int,
    nk: int,
    *,
    min_k: int,
) -> tuple[int, int, bool]:
    """Widen [k_bottom, k_top] symmetrically to at least min_k slices (or the whole volume). Returns (k0, k1, changed)."""
    k0, k1 = int(k_bottom), int(k_top)
    if nk < 1:
        raise ValueError(f"invalid nk={nk}")
    k0 = max(0, min(k0, nk - 1))
    k1 = max(0, min(k1, nk - 1))
    if k0 > k1:
        k0, k1 = k1, k0

    span = k1 - k0 + 1
    if span >= min_k:
        return k0, k1, False

    need = min_k - span
    add_lo = need // 2
    add_hi = need - add_lo
    k0 -= add_lo
    k1 += add_hi

    if k0 < 0:
        k1 += -k0
        k0 = 0
    if k1 > nk - 1:
        k0 -= k1 - (nk - 1)
        k1 = nk - 1
    k0 = max(0, k0)
    k1 = min(nk - 1, k1)

    if k1 - k0 + 1 < min_k:
        k0, k1 = 0, nk - 1

    return k0, k1, (k0 != int(k_bottom) or k1 != int(k_top))


def _crop_affine_z(affine: np.ndarray, k0: int) -> np.ndarray:
    tv = np.eye(4, dtype=np.float64)
    tv[2, 3] = float(k0)
    return affine.astype(np.float64) @ tv


def _flip_k_head_first(data: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flip k so that slice 0 is the cranial (C1) end (undone by the final RAS reorientation)."""
    nk = int(data.shape[2])
    if nk <= 1:
        return data, affine
    flipped = np.asanyarray(data[:, :, ::-1])
    flip = np.eye(4, dtype=np.float64)
    flip[2, 2] = -1.0
    flip[2, 3] = float(nk - 1)
    return flipped, affine @ flip


def _align_pred_to_ct(ct_img: nib.Nifti1Image, pred_path: Path) -> nib.Nifti1Image:
    pred_img = nib.load(str(pred_path))
    if ct_img.shape == pred_img.shape and np.allclose(ct_img.affine, pred_img.affine, atol=1e-3):
        return pred_img
    return resample_from_to(pred_img, ct_img, order=0)


def _crop_volume_z(
    img: nib.Nifti1Image,
    k_bottom: int,
    k_top: int,
    *,
    flip_k: bool = True,
) -> nib.Nifti1Image:
    data = np.asarray(img.dataobj)
    if data.ndim != 3:
        raise ValueError(f"expected 3D volume, got shape {data.shape}")
    nk = data.shape[2]
    k0 = max(0, int(k_bottom))
    k1 = min(nk - 1, int(k_top))
    if k0 > k1:
        raise ValueError(f"invalid k range [{k0}, {k1}] for nk={nk}")
    cropped = np.asanyarray(data[:, :, k0 : k1 + 1])
    aff = _crop_affine_z(img.affine, k0)
    if flip_k:
        cropped, aff = _flip_k_head_first(cropped, aff)
    hdr = img.header.copy()
    hdr.set_data_dtype(cropped.dtype)
    return nib.Nifti1Image(cropped, aff, hdr)


def run_totalsegmentator(ct_path: Path, out_dir: Path, *, device: str = "gpu", ts_binary: str = "TotalSegmentator",
                         fast: bool = False, robust_crop: bool = True, quiet: bool = False) -> None:
    """TotalSegmentator roi_subset of the paper -> out_dir/<class>.nii.gz (quiet: no console output only)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [ts_binary, "-i", str(ct_path), "-o", str(out_dir), "--roi_subset", *ROI_CLASSES, "--device", device]
    if fast:
        cmd.append("--fast")
    if robust_crop:
        cmd.append("--robust_crop")
    if quiet:
        cmd.append("--quiet")
    subprocess.run(cmd, check=True)


def z_crop_bounds(ct_img: nib.Nifti1Image, seg_dir: Path, *, superior_mm: float = SUPERIOR_MM,
                  inferior_mm: float = INFERIOR_MM, min_slices: int = MIN_SLICES) -> dict:
    """Bounds record (k_bottom, k_top inclusive, voxel index of ct_img) and status (ok / ok_fallback / failure)."""
    rec, status = resolve_z_crop_bounds(ct_img, seg_dir, superior_mm=superior_mm, inferior_mm=inferior_mm)
    rec["status"] = status
    if status in ("ok", "ok_fallback"):
        k0, k1, changed = expand_k_range(rec["k_bottom"], rec["k_top"], int(ct_img.shape[2]), min_k=min_slices)
        rec.update(k_bottom=k0, k_top=k1, widened_to_min=changed)
    return rec


def crop_case(ct_path: Path, pred_path: Path, k_bottom: int, k_top: int, out_ct: Path, out_pred: Path) -> None:
    """z crop of the CT and of its segmentation, saved in RAS orientation."""
    ct_img = nib.load(str(ct_path))
    nk = int(ct_img.shape[2])
    k_bottom, k_top = max(0, min(int(k_bottom), nk - 1)), max(0, min(int(k_top), nk - 1))
    ct_crop = _crop_volume_z(ct_img, k_bottom, k_top)
    pred_crop = _crop_volume_z(_align_pred_to_ct(ct_img, pred_path), k_bottom, k_top)
    out_ct.parent.mkdir(parents=True, exist_ok=True)
    out_pred.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.as_closest_canonical(ct_crop), str(out_ct))
    nib.save(nib.as_closest_canonical(pred_crop), str(out_pred))
