#!/bin/bash
# =============================================================================
# Round 7 of experiments/PLAN.md: variants of the second SFT pass on first-pass checkpoints that already exist.
# For each checkpoint of FIRSTS and each variant: chat_sft from the checkpoint with a new optimizer -> official
# evaluation (outputs saved) -> error analysis. The default pass is `gsm8k:4,mbpp:8,tinygsm:1`, 21 steps, at
# --init-lr-frac=0.8. Every variant lowers its learning rate, and one also doubles its length.
#
#   LABEL=C2 FIRSTS="d12_rehearsal_sft1 d12_rehearsal_sft2" bash runs/pass_variants.sh
#   ONLY="lr02" LABEL=C2 FIRSTS="d12_rehearsal_sft1" bash runs/pass_variants.sh     # some variants, by name
#   NPROC=4 LABEL=... FIRSTS=... bash runs/pass_variants.sh                         # 4 GPUs on one node
#
# Needs the checkpoints of FIRSTS in $NANOCHAT_BASE_DIR/chatsft_checkpoints and the SFT sources gsm8k, mbpp and
# tinygsm, built. The checkpoint of a variant is deleted once it is evaluated, because a pass is redone in seconds;
# set KEEP=1 to keep it.
# Results: results/pass_variants/<LABEL>/<checkpoint>_<variant>.* (the ledger of each run has its FLOPs).
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
FIRSTS="${FIRSTS:?set FIRSTS to the tags of the first-pass SFT checkpoints}"
LABEL="${LABEL:?set LABEL to a name for this group of checkpoints}"
ONLY="${ONLY:-}"
WANDB_RUN="${WANDB_RUN:-dummy}"
OUT="results/pass_variants/$LABEL"
mkdir -p "$OUT"
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# name | SFT mixture | extra arguments for scripts/chat_sft.py | hypothesis
VARIANTS=(
  "lr02|gsm8k:4,mbpp:8,tinygsm:1|--init-lr-frac=0.2|a quarter of the learning rate, as in A16: the pass keeps GSM8K and python_math and still adds calculator calls"
  "lr04|gsm8k:4,mbpp:8,tinygsm:1|--init-lr-frac=0.4|half the learning rate, as in A19: between lr02 and the default pass"
  "long_lr02|gsm8k:8,mbpp:16,tinygsm:2|--init-lr-frac=0.2|twice the steps at a quarter of the learning rate: as much training as lr04, in smaller steps"
)

for first in $FIRSTS; do
  [ -d "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$first" ] || { echo "no checkpoint $first in $NANOCHAT_BASE_DIR/chatsft_checkpoints"; exit 1; }
done
for first in $FIRSTS; do
  for v in "${VARIANTS[@]}"; do
    IFS='|' read -r name mixture extra hypothesis <<< "$v"
    if [ -n "$ONLY" ] && [[ " $ONLY " != *" $name "* ]]; then continue; fi
    tag="${first}_$name"
    echo "=== $LABEL $tag [$mixture $extra]: $hypothesis"
    $LAUNCH scripts.chat_sft $SEP --source=sft --model-tag="$first" --load-optimizer=0 --output-tag="$tag" \
        --mixture="$mixture" $extra --val-every=-1 --run="$WANDB_RUN" 2>&1 | tee "$OUT/$tag.sft.log"
    $LAUNCH scripts.evaluate $SEP --model "sft:$tag" --output "$OUT/$tag.json" \
        --save-outputs "$OUT/$tag.outputs.jsonl" 2>&1 | tee "$OUT/$tag.eval.log"
    python -m analysis.error_analysis --model "sft:$tag" --outputs "$OUT/$tag.outputs.jsonl" \
        --summary "$OUT/$tag.analysis.json" > "$OUT/$tag.analysis.txt" 2>&1 \
        || echo "error analysis failed, see $OUT/$tag.analysis.txt"
    [ -n "${KEEP:-}" ] || rm -rf "${NANOCHAT_BASE_DIR:?}/chatsft_checkpoints/$tag"
  done
done

python -m analysis.summarize_results "$OUT" || echo "summary failed"
