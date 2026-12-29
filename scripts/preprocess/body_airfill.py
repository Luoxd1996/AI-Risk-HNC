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

from airisk.airfill import body_airfill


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
