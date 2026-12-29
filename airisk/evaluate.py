"""Step 5: network score per CT scan and per patient (mean over scans).

python -m airisk.evaluate --manifest manifests/mdacc.csv --cohort hnscc --out-dir outputs/mdacc
  -> <cohort>_risk_scores.csv (per CT), <cohort>_patient_risk_scores.csv (per patient), <cohort>_metrics.csv
Default inference (external cohorts): xy centre, z sliding windows. --center-crop: one central patch (RADCURE in the
paper; with --split val / train).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from airisk.config import CHECKPOINT, INFERENCE_BATCH_SIZE, PLANS_JSON, SLIDE_Z_STRIDE
from airisk.inference import evaluate_manifest
from airisk.model import NnUNetCoxSurvival, build_survival_model


def load_model(checkpoint: Path, plans: Path, device: torch.device) -> NnUNetCoxSurvival:
    model = build_survival_model(plans, input_channels=2).to(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    return model.eval()


def aggregate_patient_predictions(scan_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for patient_id, group in scan_df.groupby("patient_id", sort=False):
        rows.append({
            "cohort": group["cohort"].iloc[0],
            "patient_id": patient_id,
            "risk_score": group["risk_score"].mean(),
            "n_scans": len(group),
            "event": group["event"].iloc[0],
            "time": group["time"].iloc[0],
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cohort", help="rows of this cohort only; also the output file prefix")
    ap.add_argument("--split", choices=["train", "val", "external"], help="rows of this split only")
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    ap.add_argument("--plans", type=Path, default=PLANS_JSON)
    ap.add_argument("--center-crop", action="store_true", help="one central patch instead of z sliding windows")
    ap.add_argument("--z-stride", type=int, default=SLIDE_Z_STRIDE)
    ap.add_argument("--inference-batch-size", type=int, default=INFERENCE_BATCH_SIZE)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    if not a.checkpoint.exists():
        raise SystemExit(f"{a.checkpoint} not found: the network is on Hugging Face (access on request): "
                         "hf download luoxd96/AI-Risk-HNC --local-dir models")
    model = load_model(a.checkpoint, a.plans, torch.device(a.device))
    name = a.cohort or "all"
    print(f"Evaluating cohort: {name} ({'central patch' if a.center_crop else 'z sliding, xy center'})...", flush=True)
    result = evaluate_manifest(model, a.manifest, torch.device(a.device), split=a.split, cohort=a.cohort,
                               z_stride=a.z_stride, inference_batch_size=a.inference_batch_size,
                               center_crop=a.center_crop)
    scan_df = pd.DataFrame(result.pop("predictions"))
    patient_df = aggregate_patient_predictions(scan_df)
    print(f"  {name}: C-index={result['c_index']:.4f} ({result['n_patients']} pts, {result['n_events']} events)",
          flush=True)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"cohort": name, **result}]).to_csv(a.out_dir / f"{name}_metrics.csv", index=False)
    scan_df.to_csv(a.out_dir / f"{name}_risk_scores.csv", index=False)
    patient_df.to_csv(a.out_dir / f"{name}_patient_risk_scores.csv", index=False)
    print(f"Saved {name} scores to {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
