#!/bin/bash
# =============================================================================
# Round 8 of experiments/PLAN.md: the SFT settings of runs/experiment.sh on this branch, on base models that exist
# already, next to the settings of the submission of 2 Dec. Two things changed in the runner: the first pass reads
# MetaMathQA without its backward questions (source metamathqa_fwd), and the second pass has 12 or 16 passes over
# GSM8K instead of 4, at half the default learning rate. This script trains the combinations on the same base
# models, so that each change is measured apart:
#
#                                    second pass, gsm8k:4       gsm8k:12               gsm8k:16
#   first pass, all of MetaMathQA    the `lr04` runs we have    part 3: <old>_g12      -
#   first pass, metamathqa_fwd       part 2: <new>_g4           part 1: <new>_g12      part 1: <new>_g16
#
#   part 1   for each base model, LINEAGES first passes on metamathqa_fwd (<base>_fwd<i>), each followed by the
#            passes g12 and g16: the lineages of runs/experiment.sh on this branch, with its commands
#   part 2   from the same new first passes, the pass with gsm8k:4 (the `lr04` pass of the submission)
#   part 3   from the first passes that exist (<base>_sft<i>, all of MetaMathQA), the pass g12
#
#   NPROC=4 BASES="d12_final_b1 d12_final_b2" bash runs/paired_sft.sh
#   PARTS="1" ...                                   # some parts only
#
# Every second pass starts from its first-pass checkpoint with a new optimizer, at --init-lr-frac=0.4.
# Needs in $NANOCHAT_BASE_DIR: the base checkpoints of BASES with their optimizer states (the first pass of
# runs/experiment.sh starts from them), the first-pass checkpoints <base>_sft<i>, the tokenizer and the built SFT
# sources of configs/data/experiment.json. slurm/paired.sh prepares such a folder on Kuma.
# Every checkpoint gets the official evaluation. Results: $OUT/<checkpoint tag>.json, with the saved answers and
# the logs next to it; the ledger of each result has its FLOPs. A checkpoint that has its result is not trained
# again, so the script can be run a second time after a stop.
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:?set NANOCHAT_BASE_DIR to the folder that holds the base models}"
NPROC="${NPROC:-1}"
BASES="${BASES:?set BASES to the tags of the base checkpoints}"
LINEAGES="${LINEAGES:-4}"
PARTS="${PARTS:-1 2 3}"
OUT="${OUT:-results/paired_sft}"
WANDB_RUN="${WANDB_RUN:-dummy}"
CKPT="$NANOCHAT_BASE_DIR/chatsft_checkpoints"
mkdir -p "$OUT"
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# the first pass of runs/experiment.sh on this branch
FIRST_MIXTURE="gsm8k:8,mbpp:8,tinygsm_all:0.15,metamathqa_fwd:1,magicoder:1"

for b in $BASES; do
  ls "$NANOCHAT_BASE_DIR/base_checkpoints/$b"/model_*.pt > /dev/null 2>&1 || { echo "no base checkpoint $b in $NANOCHAT_BASE_DIR/base_checkpoints"; exit 1; }
done

FAILED=()

evaluate() {   # evaluate <checkpoint tag>
  $LAUNCH scripts.evaluate $SEP --model "sft:$1" --output "$OUT/$1.json" --save-outputs "$OUT/$1.outputs.jsonl" \
      2>&1 | tee "$OUT/$1.eval.log"
}

first() {      # first <base tag> <new tag>: the first pass on metamathqa_fwd, then its evaluation
  [ ! -f "$OUT/$2.json" ] || { echo "=== $2: evaluated already"; return 0; }
  echo "=== $2 [$(date '+%T')]: first pass from $1 on $FIRST_MIXTURE"
  $LAUNCH scripts.chat_sft $SEP --source=base --model-tag="$1" --output-tag="$2" \
      --mixture="$FIRST_MIXTURE" --val-every=-1 --run="$WANDB_RUN" 2>&1 | tee "$OUT/$2.sft.log" || return 1
  evaluate "$2" || return 1
  rm -f "$CKPT/$2"/optim_*    # the second passes start with a new optimizer
}

second() {     # second <first-pass tag> <passes over GSM8K>: the second pass at half the learning rate, then its evaluation
  local tag="${1}_g$2"
  [ ! -f "$OUT/$tag.json" ] || { echo "=== $tag: evaluated already"; return 0; }
  ls "$CKPT/$1"/model_*.pt > /dev/null 2>&1 || { echo "=== $tag: no first-pass checkpoint $1"; return 1; }
  echo "=== $tag [$(date '+%T')]: second pass from $1 on gsm8k:$2,mbpp:8,tinygsm:1"
  $LAUNCH scripts.chat_sft $SEP --source=sft --model-tag="$1" --load-optimizer=0 --output-tag="$tag" \
      --mixture="gsm8k:$2,mbpp:8,tinygsm:1" --init-lr-frac=0.4 \
      --val-every=-1 --run="$WANDB_RUN" 2>&1 | tee "$OUT/$tag.sft.log" || return 1
  evaluate "$tag" || return 1
  rm -f "$CKPT/$tag"/optim_*
}

has_part() { [[ " $PARTS " == *" $1 "* ]]; }

# Part 1: the lineages of the runner of this branch
if has_part 1; then
  for b in $BASES; do
    for i in $(seq 1 "$LINEAGES"); do
      new="${b}_fwd$i"
      first "$b" "$new" || { FAILED+=("$new"); continue; }
      for g in 12 16; do second "$new" "$g" || FAILED+=("${new}_g$g"); done
    done
  done
fi

# Part 2: the new first pass with the second pass of the submission
if has_part 2; then
  for b in $BASES; do
    for i in $(seq 1 "$LINEAGES"); do second "${b}_fwd$i" 4 || FAILED+=("${b}_fwd${i}_g4"); done
  done
fi

# Part 3: the first pass of the submission with the new second pass
if has_part 3; then
  for b in $BASES; do
    for i in $(seq 1 "$LINEAGES"); do second "${b}_sft$i" 12 || FAILED+=("${b}_sft${i}_g12"); done
  done
fi

python -m analysis.summarize_results "$OUT" || echo "summary failed"
if [ "${#FAILED[@]}" -gt 0 ]; then echo "FAILED: ${FAILED[*]}"; exit 1; fi
echo "all the runs of parts $PARTS are evaluated"
