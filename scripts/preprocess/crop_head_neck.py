"""Preprocessing step 3: head and neck crop of the CT and of its segmentation (airisk/hn_crop.py).

For every CT: TotalSegmentator (cervical vertebrae and neck structures) on the full CT of --localize-dir, z range from
20 mm above C1 to 30 mm below C7 (at least 60 slices), z crop of the CT (--ct-dir) and of the nnU-Net segmentation of
the full CT (--pred-dir, <case>_pred.nii.gz), RAS orientation. Writes <out>/<case>.nii.gz, <out>/<case>_pred.nii.gz
and <out>/crop_bounds.csv.

MDACC (as in the paper):
python scripts/preprocess/crop_head_neck.py --localize-dir nifti/HNSCC --ct-dir airfill/HNSCC \
    --pred-dir seg_full/HNSCC --work-dir work/HNSCC --out $AIRISK_DATA/HNSCC
RADCURE (no air fill): --localize-dir nifti/RADCURE --ct-dir nifti/RADCURE --pred-dir seg_full/RADCURE ...
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import nibabel as nib
import pandas as pd

from airisk.hn_crop import crop_case, run_totalsegmentator, z_crop_bounds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ct-dir", type=Path, required=True, help="full CTs to crop (air-filled for MDACC)")
    ap.add_argument("--pred-dir", type=Path, required=True, help="nnU-Net segmentations of the full CTs")
    ap.add_argument("--localize-dir", type=Path, help="CTs for TotalSegmentator (default --ct-dir; paper: original CT)")
    ap.add_argument("--work-dir", type=Path, required=True, help="TotalSegmentator outputs, one folder per case")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="gpu", help="TotalSegmentator --device (gpu, cpu, gpu:1)")
    ap.add_argument("--ts-binary", default=shutil.which("TotalSegmentator") or "TotalSegmentator")
    a = ap.parse_args()
    loc_dir = a.localize_dir or a.ct_dir

    rows = []
    cts = sorted(p for p in a.ct_dir.glob("*.nii.gz") if not p.name.endswith("_pred.nii.gz"))
    for i, ct in enumerate(cts, 1):
        case = ct.name[:-7]
        seg_dir = a.work_dir / case / "totalseg_roi_subset"
        if not (seg_dir / "vertebrae_C2.nii.gz").exists():
            run_totalsegmentator(loc_dir / ct.name, seg_dir, device=a.device, ts_binary=a.ts_binary)
        rec = {"case_id": case, **z_crop_bounds(nib.load(str(loc_dir / ct.name)), seg_dir)}
        if rec["status"] in ("ok", "ok_fallback"):
            crop_case(ct, a.pred_dir / f"{case}_pred.nii.gz", rec["k_bottom"], rec["k_top"],
                      a.out / ct.name, a.out / f"{case}_pred.nii.gz")
        rows.append(rec)
        print(f"[{i}/{len(cts)}] {case}: {rec['status']} k {rec['k_bottom']}-{rec['k_top']}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out / "crop_bounds.csv", index=False)
    bad = [r["case_id"] for r in rows if r["status"] not in ("ok", "ok_fallback")]
    print(f"{len(rows) - len(bad)} cropped, {len(bad)} failed {bad[:5]} -> {a.out}")


if __name__ == "__main__":
    main()
