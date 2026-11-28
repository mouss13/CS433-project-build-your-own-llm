#!/bin/bash
# =============================================================================
# Phase B of experiments/PLAN.md: pretraining data mixtures at small scale (runs B1-B4).
# Each mixture: pretrain a small model -> the same SFT -> official evaluation (outputs saved).
# Meant for the course cluster. At 12 tokens/param a d8 costs 1.5e17 FLOPs (5.1% of B), a d6 4.7e16 (1.6%).
# Compare the SFT validation bpb printed at the end of each SFT log (same SFT data for every mixture, so it is
# comparable and much less noisy than accuracy at this size) as well as the per-subset accuracy.
#
#   bash runs/proxy_pretrain.sh                              # d8, every mixture
#   DEPTH=6 ONLY="B1 B2" bash runs/proxy_pretrain.sh         # cheaper, some mixtures
#
# Needs the pretraining and SFT sources of configs/data/team.json, built, and the tokenizer.
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
DEPTH="${DEPTH:-8}"
BATCH="${BATCH:-256}"
# 12 tokens/param at 256 sequences of 1024 tokens per step (python -m scripts.plan_budget --depth D --tokens-per-param 12)
case "$DEPTH" in
  6) DEFAULT_ITERS=1062 ;;
  8) DEFAULT_ITERS=1920 ;;
  *) DEFAULT_ITERS="" ;;
esac
ITERS="${ITERS:-$DEFAULT_ITERS}"
[ -n "$ITERS" ] || { echo "set ITERS for depth $DEPTH (see python -m scripts.plan_budget --depth $DEPTH)"; exit 1; }
# The same SFT for every mixture: the mixture of A10, the best of Phase A (experiments/A_sft_sweep).
SFT_MIXTURE="${SFT_MIXTURE:-gsm8k:8,mbpp:8,tinygsm_all:0.15,metamathqa:1,magicoder:1}"
ONLY="${ONLY:-}"
WANDB_RUN="${WANDB_RUN:-dummy}"
OUT="results/proxy_d${DEPTH}"
mkdir -p "$OUT"
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# id | name | pretraining mixture | hypothesis
MIXTURES=(
  "B1|baseline|configs/mixtures/baseline.json|reference: web text only"
  "B2|web_math|configs/mixtures/web_math.json|30% FineMath improves the math subsets"
  "B3|web_code|configs/mixtures/web_code.json|20% CodeParrot improves the code subsets"
  "B4|web_math_code|configs/mixtures/web_math_code.json|both domains together beat either alone"
)

for m in "${MIXTURES[@]}"; do
  IFS='|' read -r id name mixture hypothesis <<< "$m"
  if [ -n "$ONLY" ] && [[ " $ONLY " != *" $id "* && " $ONLY " != *" $name "* ]]; then continue; fi
  tag="d${DEPTH}_${name}"
  echo "=== $id $name (d$DEPTH, $ITERS steps of $BATCH x 1024 tokens): $hypothesis"
  $LAUNCH scripts.base_train $SEP --depth="$DEPTH" --max-seq-len=1024 --window-pattern=L --mixture="$mixture" \
      --num-iterations="$ITERS" --batch-size="$BATCH" --model-tag="$tag" --run="$WANDB_RUN" \
      2>&1 | tee "$OUT/$id-$name.pretrain.log"
  $LAUNCH scripts.chat_sft $SEP --model-tag="$tag" --mixture="$SFT_MIXTURE" --val-every=-1 --run="$WANDB_RUN" \
      2>&1 | tee "$OUT/$id-$name.sft.log"
  $LAUNCH scripts.evaluate $SEP --model "sft:$tag" --output "$OUT/$id-$name.json" \
      --save-outputs "$OUT/$id-$name.outputs.jsonl" 2>&1 | tee "$OUT/$id-$name.eval.log"
  python -m analysis.error_analysis --model "sft:$tag" --outputs "$OUT/$id-$name.outputs.jsonl" \
      --summary "$OUT/$id-$name.analysis.json" > "$OUT/$id-$name.analysis.txt" 2>&1 \
      || echo "error analysis failed, see $OUT/$id-$name.analysis.txt"
done

python -m analysis.summarize_results "$OUT"
grep -H "Minimum validation bpb" "$OUT"/*.sft.log || true
