#!/bin/bash
# =============================================================================
# Phase A of experiments/PLAN.md: SFT mixture ablations on ONE base checkpoint (runs A1-A8).
# Each variant: chat_sft from the same base -> official evaluation (outputs saved) -> error analysis.
# Meant for the course cluster. Log every run in experiments/LOG.md (its FLOPs are in its ledger).
#
#   BASE_TAG=d12_baseline bash runs/sft_sweep.sh          # every variant
#   ONLY="A2 A3" bash runs/sft_sweep.sh                   # some of them, by id or by name
#   NPROC=4 bash runs/sft_sweep.sh                        # 4 GPUs on one node
#
# Needs the base checkpoint $BASE_TAG and the SFT sources of configs/data/team.json, built
# (python -m scripts.prepare_data --config configs/data/team.json).
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
BASE_TAG="${BASE_TAG:-d12_baseline}"
ONLY="${ONLY:-}"
WANDB_RUN="${WANDB_RUN:-dummy}"
OUT="results/sft_sweep_${BASE_TAG}"
mkdir -p "$OUT"
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# id | name | SFT mixture | hypothesis. A3 is the reference that A4-A7 each change in exactly one way.
VARIANTS=(
  "A1|base_rerun|gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1|the baseline mixture again: run-to-run noise"
  "A2|no_chat|gsm8k:4,mbpp:8,tinygsm:1|general chat does not help the math and code scores"
  "A3|less_chat|gsm8k:4,mbpp:8,tinygsm:1,smoltalk:0.25|a quarter of the chat is enough to keep the answer format"
  "A4|gsm8k_x8|gsm8k:8,mbpp:8,tinygsm:1,smoltalk:0.25|more calculator-annotated problems spread calculator use to bare arithmetic"
  "A5|metamath|gsm8k:4,mbpp:8,tinygsm:1,smoltalk:0.25,metamathqa:1|more math reasoning data lifts gsm8k_easy"
  "A6|tinygsm_more|gsm8k:4,mbpp:8,tinygsm_all:0.15,smoltalk:0.25|five times more python_math-style data lifts python_math"
  "A7|magicoder|gsm8k:4,mbpp:8,tinygsm:1,smoltalk:0.25,magicoder:1|general Python instruction data lifts mbpp_easy"
  "A8|math_code_all|gsm8k:8,mbpp:8,tinygsm_all:0.15,smoltalk:0.25,metamathqa:1,magicoder:1|the gains of A4-A7 add up"
)

for v in "${VARIANTS[@]}"; do
  IFS='|' read -r id name mixture hypothesis <<< "$v"
  if [ -n "$ONLY" ] && [[ " $ONLY " != *" $id "* && " $ONLY " != *" $name "* ]]; then continue; fi
  tag="${BASE_TAG}_${name}"
  echo "=== $id $name: $hypothesis"
  $LAUNCH scripts.chat_sft $SEP --model-tag="$BASE_TAG" --output-tag="$tag" --mixture="$mixture" \
      --val-every=-1 --run="$WANDB_RUN" 2>&1 | tee "$OUT/$id-$name.sft.log"
  $LAUNCH scripts.evaluate $SEP --model "sft:$tag" --output "$OUT/$id-$name.json" \
      --save-outputs "$OUT/$id-$name.outputs.jsonl" 2>&1 | tee "$OUT/$id-$name.eval.log"
  python -m analysis.error_analysis --model "sft:$tag" --outputs "$OUT/$id-$name.outputs.jsonl" \
      --summary "$OUT/$id-$name.analysis.json" > "$OUT/$id-$name.analysis.txt" 2>&1 \
      || echo "error analysis failed, see $OUT/$id-$name.analysis.txt"
done

python -m analysis.summarize_results "$OUT"
