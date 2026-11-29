"""Step 3: scan-level manifest, the input table of training and prediction.

Columns: cohort, split, patient_id, scan_id, image_path, seg_path, event, time
  split    train / val (development cohort) or external (any cohort to score)
  event    1 = progression or death, 0 = censored; time = PFS in years (only used to report C-index / HR; put 0 if
           unknown)
Scans are matched to patients by --scans (patient_id, scan_id, ct_file) or, without it, by the file name prefix
(<patient_id>_*.nii.gz); each CT needs its segmentation <case>_pred.nii.gz (scripts/segment_nnunet.py), in the same
folder or in --segs.

MDACC (tutorial):
python scripts/make_manifest.py --cohort hnscc --split external --images data/images/HNSCC \
    --scans data/mdacc/mdacc_scans.csv --outcomes data/mdacc/mdacc_pfs.csv --out manifests/mdacc.csv
RADCURE (training): --cohort radcure --split-file data/radcure/radcure_split.csv
    --outcomes <AIRISK_DATA>/radcure_all_pfs_corrected.csv --id-col pt_id --event-col pfs --time-col pfs_years
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="external", help="split for all rows (ignored with --split-file)")
    ap.add_argument("--split-file", type=Path, help="patient_id, split")
    ap.add_argument("--segs", type=Path, help="folder of <case>_pred.nii.gz (default: --images)")
    ap.add_argument("--scans", type=Path, help="patient_id, scan_id, ct_file")
    ap.add_argument("--outcomes", type=Path, help="patient-level outcomes")
    ap.add_argument("--id-col", default="patient_id")
    ap.add_argument("--event-col", default="event")
    ap.add_argument("--time-col", default="pfs_years")
    a = ap.parse_args()

    if a.scans:
        s = pd.read_csv(a.scans, dtype={"patient_id": str})
    else:
        rows = []
        for p in sorted(a.images.glob("*.nii.gz")):
            if p.name.endswith("_pred.nii.gz"):
                continue
            pid = p.name[:-7].split("_")[0]
            rows.append({"patient_id": pid, "ct_file": p.name})
        s = pd.DataFrame(rows)
        s["scan_id"] = s.patient_id + "__" + s.groupby("patient_id").cumcount().astype(str)
    s["image_path"] = [str((a.images / f).resolve()) for f in s.ct_file]
    segs = (a.segs or a.images).resolve()
    s["seg_path"] = [str(segs / (f[:-7] + "_pred.nii.gz")) for f in s.ct_file]
    miss = [p for p in list(s.image_path) + list(s.seg_path) if not Path(p).exists()]
    if miss:
        raise SystemExit(f"{len(miss)} files missing, e.g. {miss[:3]}")
    if a.outcomes:
        o = pd.read_csv(a.outcomes, dtype={a.id_col: str}).rename(
            columns={a.id_col: "patient_id", a.event_col: "event", a.time_col: "time"})[["patient_id", "event", "time"]]
        s = s.merge(o, on="patient_id", how="inner")
    else:
        s["event"], s["time"] = 0, 0.0
    if a.split_file:
        sp = pd.read_csv(a.split_file, dtype={"patient_id": str})
        s = s.merge(sp[["patient_id", "split"]], on="patient_id", how="inner")
    else:
        s["split"] = a.split
    s["cohort"] = a.cohort
    cols = ["cohort", "split", "patient_id", "scan_id", "image_path", "seg_path", "event", "time"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    s[cols].to_csv(a.out, index=False)
    print(f"{s.patient_id.nunique()} patients, {len(s)} scans -> {a.out}")


if __name__ == "__main__":
    main()
