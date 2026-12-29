"""Paths and fixed settings of AI-Risk.

Data locations come from environment variables (defaults relative to the repository):
  AIRISK_DATA      folder with the preprocessed head and neck CT crops (<case>.nii.gz) and their nnU-Net
                   segmentations (<case>_pred.nii.gz), one subfolder per cohort, and the RADCURE tables
                   (scripts/build_radcure_tables.py); default <repo>/data/images
  AIRISK_OUTPUT    outputs (default <repo>/outputs)
The model settings below are those of the released model.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CROP_DATA = Path(os.environ.get("AIRISK_DATA", REPO / "data" / "images"))
OUTPUT_DIR = Path(os.environ.get("AIRISK_OUTPUT", REPO / "outputs"))

PLANS_JSON = REPO / "configs" / "nnunet_plans.json"  # encoder architecture (nnU-Net 3d_fullres plans)
CHECKPOINT = REPO / "models" / "ai_risk_network" / "ai_risk_network_epoch100.pth"  # released network, from Hugging Face:
# hf download luoxd96/AI-Risk-HNC --local-dir models   (access on request; airisk.hub downloads it automatically)
DEFAULT_OUTPUT_DIR = OUTPUT_DIR / "ai_risk_network"  # training output

# Optional: CT scans stored upside down along z (columns cohort, patient_id, apply_z_flip_at_load); flipped at load.
Z_FLIP_TABLE = CROP_DATA / "z_flip_list.csv"

# Model input: CT (HU clipped, standardized per volume) + binary GTVp/GTVn mask, resampled to TARGET_SPACING
PATCH_SIZE = (48, 256, 256)  # z, y, x voxels
TARGET_SPACING = (3.0, 1.5, 1.5)  # z, y, x mm
HU_WINDOW = (-125.0, 275.0)
CROP_JITTER = 30  # training: random shift of the central patch, voxels per axis

# Inference. External cohorts: xy centre + z sliding windows (stride 24 slices), mean score per CT (default).
# RADCURE training/validation scores of the paper: one central patch (airisk.evaluate --center-crop), as in the
# validation during training; the AI-Risk standardization (configs/ai_risk_model.json) uses the RADCURE training
# scores and the cutoff the RADCURE validation scores of that mode.
SLIDE_Z_STRIDE = PATCH_SIZE[0] // 2
INFERENCE_BATCH_SIZE = 1

# Training (scripts/train.sh)
RANDOM_SEED = 42
DEFAULT_BATCH_SIZE = 12  # per GPU
DEFAULT_VAL_BATCH_SIZE = 12
DEFAULT_EPOCHS = 100
DEFAULT_SAVE_EVERY = 10
DEFAULT_LR = 1e-4
DEFAULT_WEIGHT_DECAY = 1e-5
NUM_WORKERS = 4
