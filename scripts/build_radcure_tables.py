"""RADCURE training tables from the public TCIA clinical file (RADCURE_Clinical_v04_20241219.xlsx).

python scripts/build_radcure_tables.py --xlsx RADCURE_Clinical_v04_20241219.xlsx [--out $AIRISK_DATA]
-> radcure_all_pfs_corrected.csv   composite PFS per patient (airisk/radcure_pfs.py); outcomes of the manifest
   radcure_all_pfs_excluded.csv    patients excluded from the PFS table, with the reason
   radcure_sampling_clinical.csv   pt_id, primary_site, hpv_p16, pack_years: groups of the weighted training sampler
                                   (HPV-positive OPC with <= 10 pack-years x2.0, other HPV-positive OPC x1.5, others x1.0)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from airisk.radcure_pfs import apply_radcure_pfs_correction, build_radcure_pfs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--xlsx", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("AIRISK_DATA", "data/images")))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    raw, excluded = build_radcure_pfs(a.xlsx)
    pfs = apply_radcure_pfs_correction(raw)
    pfs.to_csv(a.out / "radcure_all_pfs_corrected.csv", index=False)
    excluded.to_csv(a.out / "radcure_all_pfs_excluded.csv", index=False)
    print(f"PFS: {len(pfs)} patients, {int(pfs.pfs.sum())} events; {len(excluded)} excluded")

    x = pd.read_excel(a.xlsx, dtype={"patient_id": str})
    t = pd.DataFrame({"pt_id": x["patient_id"], "primary_site": x["Ds Site"],
                      "hpv_p16": x["HPV"].map({"Yes, positive": "Positive", "Yes, Negative": "Negative"}),
                      "pack_years": pd.to_numeric(x["Smoking PY"], errors="coerce")})
    t.to_csv(a.out / "radcure_sampling_clinical.csv", index=False)
    print(f"sampling table: {len(t)} patients -> {a.out}")


if __name__ == "__main__":
    main()
