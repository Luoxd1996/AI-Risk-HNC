"""Preprocessing step 1 (MDACC, trials): set everything outside the body to air (-1024 HU).

Body mask: TotalSegmentator task "body" (body_trunc + body_extremities). Inside the body the HU values are unchanged
(get_fdata, i.e. with the NIfTI slope/intercept); outside they are set to -1024 (patient couch, immobilization mask
parts and other objects outside the body). Output: float32 NIfTI with the same grid and name. RADCURE was used without
this step.

python scripts/preprocess/body_airfill.py -i nifti/HNSCC -o airfill/HNSCC [--device gpu] [--skip-existing]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

AIR_HU = -1024.0


def body_airfill(ct_path: Path, out_path: Path, device: str = "gpu") -> None:
    from totalsegmentator.python_api import totalsegmentator

    seg_img = totalsegmentator(str(ct_path), output=None, task="body", ml=True, fast=False, quiet=True,
                               skip_saving=True, device=device)
    ct_img = nib.load(str(ct_path))
    if not (ct_img.shape == seg_img.shape and np.allclose(ct_img.affine, seg_img.affine, atol=1e-3)):
        seg_img = resample_from_to(seg_img, ct_img, order=0)
    mask = np.asanyarray(seg_img.dataobj) > 0

    data = ct_img.get_fdata(dtype=np.float64)
    out = np.full(data.shape, AIR_HU, dtype=np.float32)
    out[mask] = data[mask].astype(np.float32, copy=False)
    hdr = ct_img.header.copy()
    hdr.set_data_dtype(np.float32)
    hdr.set_slope_inter(1.0, 0.0)
    nib.save(nib.Nifti1Image(out, ct_img.affine, hdr), str(out_path))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-i", "--input-dir", type=Path, required=True, help="CT NIfTI files (*.nii.gz)")
    ap.add_argument("-o", "--output-dir", type=Path, required=True)
    ap.add_argument("--device", default="gpu", help="gpu | cpu | gpu:0")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in a.input_dir.glob("*.nii.gz") if not p.name.endswith("_pred.nii.gz"))
    for i, fp in enumerate(files, 1):
        out = a.output_dir / fp.name
        if a.skip_existing and out.is_file():
            continue
        print(f"[{i}/{len(files)}] {fp.name}", flush=True)
        body_airfill(fp, out, device=a.device)
    print(f"done -> {a.output_dir}")


if __name__ == "__main__":
    main()
