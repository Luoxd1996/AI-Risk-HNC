"""Hugging Face example: tumor segmentation only, or segmentation + AI-Risk, with the models of
https://huggingface.co/luoxd96/AI-Risk-HNC and the example data of
https://huggingface.co/datasets/luoxd96/AI-Risk-HNC-MDACC (public MDACC planning CTs, TCIA HNSCC).

Before the first run
  1. request access on https://huggingface.co/luoxd96/AI-Risk-HNC (the authors approve requests);
  2. log in with a token of the approved account: hf auth login
  3. pip install git+https://github.com/Luoxd1996/AI-Risk-HNC.git   (after a CUDA build of PyTorch)

python examples/huggingface_example.py segment   # 1. segmentation only: GTVp/GTVn of a full planning CT
python examples/huggingface_example.py predict   # 2. segmentation + AI-Risk of the three full planning CTs
python examples/huggingface_example.py mdacc     # 3. MDACC validation of the paper from the processed data
Options: --out (default outputs/huggingface_example), --device, --model / --data (repo ids or local copies).

Your own CT: any NIfTI in Hounsfield units, e.g.
    from airisk import AIRiskPipeline
    pipe = AIRiskPipeline.from_pretrained("luoxd96/AI-Risk-HNC")
    pipe.segment("my_ct.nii.gz", "my_ct_gtv.nii.gz")   # GTVp = 1, GTVn = 2
    print(pipe.predict("my_ct.nii.gz"))                # network score, GTVp/GTVn mL, AI-Risk, risk group
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from airisk import AIRiskPipeline

MODEL = "luoxd96/AI-Risk-HNC"
DATA = "luoxd96/AI-Risk-HNC-MDACC"


def example_data(data: str, patterns: list[str] | None) -> Path:
    if Path(data).is_dir():
        return Path(data)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(data, repo_type="dataset", allow_patterns=patterns))


def segment(pipe: AIRiskPipeline, data: Path, out: Path) -> None:
    """Segmentation only (air outside the body + nnU-Net on the full CT)."""
    ct = sorted((data / "full_ct_examples").glob("*.nii.gz"))[0]
    mask = pipe.segment(ct, out / ct.name.replace(".nii.gz", "_gtv.nii.gz"))
    im = nib.load(str(mask))
    a, ml = np.asarray(im.dataobj), float(np.prod(im.header.get_zooms()[:3])) / 1000
    print(f"{ct.name}: GTVp {(a == 1).sum() * ml:.1f} mL, GTVn {(a == 2).sum() * ml:.1f} mL -> {mask}")


def predict(pipe: AIRiskPipeline, data: Path, out: Path) -> None:
    """Segmentation + AI-Risk of the full CTs; intermediate files (crop, segmentation) in out/<case>/."""
    rows = []
    for ct in sorted((data / "full_ct_examples").glob("*.nii.gz")):
        r = pipe.predict(ct, out_dir=out / ct.name.replace(".nii.gz", ""))
        rows.append(r)
        print(f"{r['case_id']}: GTVp {r['gtvp_ml']:.1f} mL, GTVn {r['gtvn_ml']:.1f} mL, "
              f"AI-Risk {r['ai_risk']:.3f} ({r['risk_group']} risk)")
    pd.DataFrame(rows).to_csv(out / "full_ct_examples_ai_risk.csv", index=False)
    exp = pd.read_csv(data / "expected" / "full_ct_examples.csv")
    print("\nexpected (TotalSegmentator 2.13, nnU-Net 2.7.0):")
    print(exp[["case_id", "gtvp_ml", "gtvn_ml", "ai_risk", "risk_group"]].round(3).to_string(index=False))


def mdacc(pipe: AIRiskPipeline, data: Path, out: Path) -> None:
    """AI-Risk of the 205 MDACC patients from the processed data of the paper; C-index and HR."""
    from airisk.ai_risk import evaluate

    scans = pd.read_csv(data / "mdacc_scans.csv")
    per_ct = []
    for i, r in enumerate(scans.itertuples(), 1):
        crop = data / "processed" / "HNSCC" / r.ct_file
        per_ct.append({"patient_id": r.patient_id, **pipe.predict_preprocessed(
            crop, crop.with_name(r.ct_file.replace(".nii.gz", "_pred.nii.gz")))})
        if i % 50 == 0 or i == len(scans):
            print(f"  {i}/{len(scans)} CTs", flush=True)
    per_ct = pd.DataFrame(per_ct)
    patients = pd.DataFrame([{"patient_id": k, **pipe.patient_level(g.to_dict("records"))}
                             for k, g in per_ct.groupby("patient_id", sort=False)])
    patients.to_csv(out / "mdacc_ai_risk.csv", index=False)
    m = evaluate(patients, pd.read_csv(data / "mdacc_pfs.csv"))
    print(f"{m['n']} patients, {m['events']} events, {m['n_high']} high risk; C-index {m['c_index']:.3f}; "
          f"HR high v low {m['hr_high_v_low']:.2f} (95% CI, {m['hr_lo']:.2f} to {m['hr_hi']:.2f})")
    print("paper: 205 patients, 88 events, 84 high risk; C-index 0.691; HR 2.80 (95% CI, 1.82 to 4.31)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("example", choices=["segment", "predict", "mdacc"])
    ap.add_argument("--out", type=Path, default=Path("outputs/huggingface_example"))
    ap.add_argument("--device", default=None, help="cuda, cuda:1 or cpu (default: cuda if available)")
    ap.add_argument("--model", default=MODEL, help="model repo id or local copy")
    ap.add_argument("--data", default=DATA, help="dataset repo id or local copy")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pipe = AIRiskPipeline.from_pretrained(a.model, device=a.device, segmentation_only=a.example == "segment")
    if a.example == "mdacc":
        mdacc(pipe, example_data(a.data, None), a.out)
    else:
        data = example_data(a.data, ["full_ct_examples/*", "expected/*"])
        (segment if a.example == "segment" else predict)(pipe, data, a.out)


if __name__ == "__main__":
    main()
