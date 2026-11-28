#!/bin/bash
# =============================================================================
# Phase B confirmation (experiments/PLAN.md, run B5): a pretraining mixture at the size of the baseline.
# Pretrains a d12 with the settings of runs/baseline.sh, where only the mixture changes, then runs the best
# post-training recipes of Phase A on it through runs/sft_sweep.sh. Compare with the same variants on d12_baseline.
#
#   bash runs/confirm_mixture.sh                                         # the B4 mixture; variants A10, A15, A16
#   MIXTURE=configs/mixtures/web_math.json TAG=d12_web_math bash runs/confirm_mixture.sh
#   SKIP_PRETRAIN=1 VARIANTS="A19 A20" bash runs/confirm_mixture.sh      # more variants on the same base
#
# Needs the sources of configs/data/team.json, built, and the tokenizer.
# Check the epoch counters at the end of the pretraining log: a source above 1 has been repeated.
# Results: results/sft_sweep_<TAG>/ (pretrain.log, then one set of files per variant).
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
MIXTURE="${MIXTURE:-configs/mixtures/web_math_code.json}"
TAG="${TAG:-d12_web_math_code}"
VARIANTS="${VARIANTS:-A10 A15 A16}"
WANDB_RUN="${WANDB_RUN:-dummy}"
OUT="results/sft_sweep_${TAG}"
mkdir -p "$OUT"
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "${SKIP_PRETRAIN:-}" ]; then
  echo "=== pretraining $TAG on $MIXTURE (d12, 2520 steps of 512 x 1024 tokens, as in runs/baseline.sh)"
  $LAUNCH scripts.base_train $SEP --depth=12 --max-seq-len=1024 --window-pattern=L --mixture="$MIXTURE" \
      --num-iterations=2520 --device-batch-size=32 --model-tag="$TAG" --run="$WANDB_RUN" \
      2>&1 | tee "$OUT/pretrain.log"
fi

BASE_TAG="$TAG" ONLY="$VARIANTS" bash runs/sft_sweep.sh
