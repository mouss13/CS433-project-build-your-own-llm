#!/bin/bash
# =============================================================================
# Run A9 of experiments/PLAN.md: the fixed RL stage on one SFT checkpoint, then evaluation and error analysis.
# Meant for the course cluster. 1e7 math + 1e7 code tokens cost 2.1e16 FLOPs (0.7% of B), about 1 A100-hour.
#
#   SFT_TAG=d12_baseline_less_chat bash runs/rl_test.sh
#   SFT_TAG=d12_baseline_less_chat MATH_TOKENS=1e7 CODE_TOKENS=0 bash runs/rl_test.sh     # math only
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
SFT_TAG="${SFT_TAG:?set SFT_TAG to the tag of the SFT checkpoint to start from}"
SFT_STEP="${SFT_STEP:-}"                    # empty = the last step of that SFT run
MATH_TOKENS="${MATH_TOKENS:-1e7}"
CODE_TOKENS="${CODE_TOKENS:-1e7}"
RL_TAG="${RL_TAG:-${SFT_TAG}_rl_m${MATH_TOKENS}_c${CODE_TOKENS}}"
WANDB_RUN="${WANDB_RUN:-dummy}"
OUT=results/rl
mkdir -p "$OUT"
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

python -m scripts.prepare_data --rl         # the fixed RL problems (an unchanged build is not redone)
$LAUNCH scripts.chat_rl $SEP --model-tag="$SFT_TAG" ${SFT_STEP:+--model-step="$SFT_STEP"} --output-tag="$RL_TAG" \
    --math-tokens="$MATH_TOKENS" --code-tokens="$CODE_TOKENS" --run="$WANDB_RUN" 2>&1 | tee "$OUT/$RL_TAG.rl.log"
$LAUNCH scripts.evaluate $SEP --model "rl:$RL_TAG" --output "$OUT/$RL_TAG.json" \
    --save-outputs "$OUT/$RL_TAG.outputs.jsonl" 2>&1 | tee "$OUT/$RL_TAG.eval.log"
python -m analysis.error_analysis --model "rl:$RL_TAG" --outputs "$OUT/$RL_TAG.outputs.jsonl" \
    --summary "$OUT/$RL_TAG.analysis.json" > "$OUT/$RL_TAG.analysis.txt" 2>&1 \
    || echo "error analysis failed, see $OUT/$RL_TAG.analysis.txt"
python -m analysis.summarize_results "$OUT"
