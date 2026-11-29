#!/bin/bash
# =============================================================================
# Phase C of experiments/PLAN.md: a candidate for the final run. Pretrains one model of a given depth and length, then
# runs post-training variants of Phase A on it through runs/sft_sweep.sh, so that the candidate is compared with the
# d12 base models on the mean of several runs.
#
#   bash runs/candidate.sh                                        # C1: d14, 12 tokens per parameter, FineWeb alone
#   DEPTH=12 STEPS=5500 TAG=d12_long bash runs/candidate.sh       # another size or length
#   SKIP_PRETRAIN=1 VARIANTS="A16" bash runs/candidate.sh         # more variants on the same base
#
# The defaults are run C1. `python -m scripts.plan_budget --depth 14 --tokens-per-param 12 --sft-steps 245` gives its
# compute: 3759 pretraining steps of 512 x 1024 tokens, 2.246e18 FLOPs (74.9% of B), and 79.7% of B with the SFT of
# A10 and the calculator pass.
# Needs the sources of configs/data/team.json, built (fineweb6 for the default mixture), and the tokenizer.
# Check the epoch counters at the end of the pretraining log: a source above 1 has been repeated.
# Results: results/sft_sweep_<TAG>/ (pretrain.log, then one set of files per variant).
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
DEPTH="${DEPTH:-14}"
STEPS="${STEPS:-3759}"
MIXTURE="${MIXTURE:-configs/mixtures/web6.json}"
TAG="${TAG:-d${DEPTH}_web}"
# Four runs of the best recipe of Phase A: the SFT of A10 (A10, A25, A27, A29), each followed by the calculator pass.
VARIANTS="${VARIANTS:-A10 A15 A25 A26 A27 A28 A29 A30}"
WANDB_RUN="${WANDB_RUN:-dummy}"
OUT="results/sft_sweep_${TAG}"
mkdir -p "$OUT"
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "${SKIP_PRETRAIN:-}" ]; then
  echo "=== pretraining $TAG on $MIXTURE (d$DEPTH, $STEPS steps of 512 x 1024 tokens)"
  $LAUNCH scripts.base_train $SEP --depth="$DEPTH" --max-seq-len=1024 --window-pattern=L --mixture="$MIXTURE" \
      --num-iterations="$STEPS" --batch-size=512 --device-batch-size=32 --model-tag="$TAG" --run="$WANDB_RUN" \
      2>&1 | tee "$OUT/pretrain.log"
fi
BASE_TAG="$TAG" ONLY="$VARIANTS" bash runs/sft_sweep.sh
