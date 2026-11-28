#!/bin/bash
# =============================================================================
# Evaluate several saved steps of one checkpoint series with the official evaluation, then the error analysis.
# No training. Used to see how the scores move during a run, for example across the checkpoints that
# scripts/chat_rl.py saves every 100 steps.
#
#   MODEL=rl:d12_baseline_math_code_all_rl_m1e7_c1e7 STEPS="100 200 300 400 494" bash runs/eval_checkpoints.sh
#   MODEL=sft:d12_baseline_math_code_all STEPS=239 OUT=results/checkpoints/a8 bash runs/eval_checkpoints.sh
#
# Use the same number of GPUs for every step of a series: scores move by a problem or two with the batch shape.
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
MODEL="${MODEL:?set MODEL to a model spec without a step, for example rl:<tag> or sft:<tag>}"
STEPS="${STEPS:?set STEPS to the steps to evaluate, for example \"100 200 300\"}"
OUT="${OUT:-results/checkpoints/${MODEL//:/_}}"
mkdir -p "$OUT"
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

for s in $STEPS; do
    name="step_$(printf '%06d' "$s")"
    echo "=== $MODEL step $s"
    $LAUNCH scripts.evaluate $SEP --model "$MODEL:$s" --output "$OUT/$name.json" \
        --save-outputs "$OUT/$name.outputs.jsonl" 2>&1 | tee "$OUT/$name.eval.log"
    python -m analysis.error_analysis --model "$MODEL:$s" --outputs "$OUT/$name.outputs.jsonl" \
        --summary "$OUT/$name.analysis.json" > "$OUT/$name.analysis.txt" 2>&1 \
        || echo "error analysis failed, see $OUT/$name.analysis.txt"
done
python -m analysis.summarize_results "$OUT"
