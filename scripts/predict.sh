#!/usr/bin/env bash
# Steps 5-6: network score per CT scan, then AI-Risk and risk group per patient.
#   bash scripts/predict.sh <manifest.csv> <cohort> <out_dir> [outcomes.csv]
# e.g. bash scripts/predict.sh manifests/mdacc.csv hnscc outputs/mdacc data/mdacc/mdacc_pfs.csv
# Default inference = external cohorts in the paper (xy centre, z sliding windows). To reproduce the RADCURE
# scores of the paper: EVAL_ARGS="--center-crop --split val" bash scripts/predict.sh <manifest> radcure <out_dir>
set -euo pipefail
MANIFEST="$1"; COHORT="$2"; OUT="$3"; OUTCOMES="${4:-}"
CKPT="${CKPT:-models/ai_risk_network/ai_risk_network_epoch100.pth}"   # from Hugging Face: hf download luoxd96/AI-Risk-HNC --local-dir models
python -m airisk.evaluate --manifest "$MANIFEST" --checkpoint "$CKPT" --plans configs/nnunet_plans.json \
  --cohort "$COHORT" --out-dir "$OUT" --inference-batch-size 1 --device "${DEVICE:-cuda}" ${EVAL_ARGS:-}
EXTRA=()
if [ -n "$OUTCOMES" ]; then EXTRA+=(--outcomes "$OUTCOMES"); fi
python -m airisk.ai_risk --scan-scores "$OUT/${COHORT}_risk_scores.csv" --manifest "$MANIFEST" \
  --out "$OUT/${COHORT}_ai_risk.csv" ${EXTRA[@]+"${EXTRA[@]}"}
