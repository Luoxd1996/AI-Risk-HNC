#!/usr/bin/env bash
# Step 4: train the 3D Deep Cox network on RADCURE training (n = 2,600), select nothing on validation (the published
# model is the final epoch, 100). Settings of the published model (logs/training/train_config.json); 7 GPUs, 12
# scans per GPU.
#   bash scripts/train.sh [NGPU] [GPU_IDS]       e.g. bash scripts/train.sh 7 0,1,2,3,4,5,6
set -euo pipefail
NGPU="${1:-7}"
export CUDA_VISIBLE_DEVICES="${2:-0,1,2,3,4,5,6}"
MANIFEST="${MANIFEST:-manifests/radcure_train_val.csv}"
OUT_DIR="${OUT_DIR:-outputs/ai_risk_network}"
python -m torch.distributed.run --nproc_per_node="$NGPU" --master_port="${PORT:-29512}" -m airisk.train \
  --manifest "$MANIFEST" --output-dir "$OUT_DIR" \
  --plans configs/nnunet_plans.json \
  --epochs 100 --save-every 10 --batch-size 12 --val-batch-size 12 \
  --lr 1e-4 --weight-decay 1e-5 --seed 42 --ties breslow \
  --crop-jitter 30 --augment nnunet_ct --sample-strategy balanced \
  --num-workers 4 --val-num-workers 2
