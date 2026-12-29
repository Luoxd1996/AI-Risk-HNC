"""Command line of the Hugging Face pipeline (airisk.hub).

airisk segment ct.nii.gz -o gtv.nii.gz                     # GTVp (1) / GTVn (2) of the full CT
airisk segment cts/ -o masks/                              # every <case>.nii.gz of a folder -> <case>_pred.nii.gz
airisk predict ct.nii.gz -o results/                       # segmentation + AI-Risk -> results/ai_risk.csv
airisk predict cts/ -o results/ --keep                     # keep the intermediate files per case
airisk predict crops/ -o results/ --preprocessed           # head and neck crops <case>.nii.gz + <case>_pred.nii.gz

Options: --model (Hugging Face repo id or local folder; default luoxd96/AI-Risk-HNC), --device, --no-airfill.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from airisk.hub import HF_REPO, AIRiskPipeline, case_name


def _cts(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.glob("*.nii*") if not case_name(p).endswith("_pred"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="airisk", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("segment", "predict"):
        s = sub.add_parser(name)
        s.add_argument("input", type=Path, help="CT NIfTI file or folder of CTs")
        s.add_argument("-o", "--output", type=Path, required=True,
                       help="segment: mask file (one CT) or folder; predict: output folder")
        s.add_argument("--model", default=HF_REPO, help="Hugging Face repo id or local model folder")
        s.add_argument("--device", default=None, help="cuda, cuda:1 or cpu (default: cuda if available)")
        s.add_argument("--no-airfill", action="store_true", help="skip the air fill outside the body (RADCURE)")
    p = sub.choices["predict"]
    p.add_argument("--preprocessed", action="store_true", help="inputs are head and neck crops with <case>_pred")
    p.add_argument("--keep", action="store_true", help="keep the intermediate files in <output>/<case>/")
    a = ap.parse_args(argv)

    pipe = AIRiskPipeline.from_pretrained(a.model, device=a.device, segmentation_only=a.command == "segment")
    cts = _cts(a.input)
    if not cts:
        raise SystemExit(f"no NIfTI files in {a.input}")
    if a.command == "segment":
        for i, ct in enumerate(cts, 1):
            out = a.output if (a.input.is_file() and a.output.suffix == ".gz") else a.output / f"{case_name(ct)}_pred.nii.gz"
            pipe.segment(ct, out, airfill=not a.no_airfill)
            print(f"[{i}/{len(cts)}] {ct.name} -> {out}", flush=True)
        return
    a.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, ct in enumerate(cts, 1):
        if a.preprocessed:
            seg = ct.with_name(f"{case_name(ct)}_pred.nii.gz")
            r = {"case_id": case_name(ct), **pipe.predict_preprocessed(ct, seg)}
        else:
            r = pipe.predict(ct, out_dir=a.output / case_name(ct) if a.keep else None, airfill=not a.no_airfill)
        rows.append(r)
        print(f"[{i}/{len(cts)}] {r['case_id']}: AI-Risk {r['ai_risk']:.3f} ({r['risk_group']} risk)", flush=True)
        pd.DataFrame(rows).to_csv(a.output / "ai_risk.csv", index=False)
    print(f"{len(rows)} CTs -> {a.output / 'ai_risk.csv'}")


if __name__ == "__main__":
    main()
