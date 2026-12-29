"""Step 2: segment the primary tumor (GTVp, label 1) and lymph nodes (GTVn, label 2) with the pretrained nnU-Net v2
model (3d_fullres, fold 0), nnU-Net defaults (tile step 0.5, Gaussian weighting, mirroring test-time augmentation).

The model folder (nnUNetTrainer__nnUNetPlans__3d_fullres, with plans.json, dataset.json and fold_0/) is in the
Hugging Face model repository (access on request; also on MSHub, https://github.com/Luoxd1996/MSHub):
hf download luoxd96/AI-Risk-HNC --include "segmentation/*" --local-dir models

python scripts/segment_nnunet.py --model models/segmentation/nnUNetTrainer__nnUNetPlans__3d_fullres \
    --input airfill/HNSCC --output seg_full/HNSCC [--checkpoint checkpoint_final.pth] [--device cuda]
-> <case>_pred.nii.gz for every <case>.nii.gz, next to the CT by default.
Run it on the full CT (after scripts/preprocess/body_airfill.py), before the head and neck crop
(scripts/preprocess/crop_head_neck.py cuts the CT and this segmentation together), as in the paper.
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, required=True, help="nnU-Net trained model folder (3d_fullres)")
    ap.add_argument("--input", type=Path, required=True, help="folder of full CTs <case>.nii.gz (air-filled for MDACC)")
    ap.add_argument("--output", type=Path, help="folder for the masks (default: --input)")
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    out = a.output or a.input
    out.mkdir(parents=True, exist_ok=True)
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    cts = sorted(p for p in a.input.glob("*.nii.gz") if not p.name.endswith("_pred.nii.gz"))
    todo = [p for p in cts if a.overwrite or not (out / (p.name[:-7] + "_pred.nii.gz")).exists()]
    print(f"{len(cts)} CT scans, {len(todo)} to segment")
    if not todo:
        return
    pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                           perform_everything_on_device=a.device.startswith("cuda"), device=torch.device(a.device),
                           verbose=False, verbose_preprocessing=False, allow_tqdm=True)
    pred.initialize_from_trained_model_folder(str(a.model), use_folds=(0,), checkpoint_name=a.checkpoint)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pred.predict_from_files([[str(p)] for p in todo], [str(tmp / p.name[:-7]) for p in todo],
                                save_probabilities=False, overwrite=True, num_processes_preprocessing=2,
                                num_processes_segmentation_export=2)
        for p in todo:
            shutil.move(str(tmp / p.name), str(out / (p.name[:-7] + "_pred.nii.gz")))
    print("done")


if __name__ == "__main__":
    main()
