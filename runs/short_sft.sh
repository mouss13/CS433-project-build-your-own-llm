#!/bin/bash
# =============================================================================
# Round 9 of experiments/PLAN.md: solutions of the length the evaluation asks for, on base models that exist.
# The evaluation holds the easy part of each task (one calculation, at most two steps, one operation), and most
# solutions of the SFT sources are longer. Three selections of the catalog (my_filters.py, built from
# configs/data/team.json) keep the short ones:
#
#   gsm8k_short   GSM8K rows with one or two calculator calls (34% of the rows)
#   gsm8k_one     GSM8K rows with one calculator call (5%)
#   tinygsm_one   TinyGSM rows whose program has one arithmetic operation (18%)
#
# Second passes, each from a first-pass checkpoint that has its `g12` pass already (<model>_fwd<i>), with the
# settings of `g12` (new optimizer, --init-lr-frac=0.4) and about as many rows:
#
#   g12   gsm8k:12,mbpp:8,tinygsm:1                              the pass of the submission (not run here)
#   s     gsm8k_short:35,mbpp:8,tinygsm:1                        short GSM8K rows
#   st    gsm8k_short:35,mbpp:8,tinygsm_one:0.175                and one-operation TinyGSM rows
#   s1t   gsm8k_one:110,gsm8k_short:17,mbpp:8,tinygsm_one:0.175  and more than half of the GSM8K rows with one call
# Round 10, as s with a larger share of one-call problems among its GSM8K rows (16% in s):
#   o58   gsm8k_one:110,gsm8k_short:17,mbpp:8,tinygsm:1          58%
#   o83   gsm8k_one:176,gsm8k_short:7,mbpp:8,tinygsm:1           83%
#   o100  gsm8k_one:220,mbpp:8,tinygsm:1                         100%
#
# First pass `one`: the first pass of runs/experiment.sh with tinygsm_one:1 in place of tinygsm_all:0.15, NEW_LINEAGES
# times from each base model (<model>_one<i>), each followed by the pass `st`.
#
#   NPROC=4 MODELS="F3 F4 F5 F6" bash runs/short_sft.sh
#   PARTS="s" ...                                   # some parts only (s, st, s1t, o58, o83, o100, one)
#
# Needs in $NANOCHAT_BASE_DIR: the base checkpoints <model> with their optimizer states, the first-pass checkpoints
# <model>_fwd<i>, the tokenizer and the built SFT sources. slurm/short.sh prepares such a folder on Kuma.
# Every checkpoint gets the official evaluation. Results: $OUT/<checkpoint tag>.json, with the saved answers and
# the logs next to it; the ledger of each result has its FLOPs. A checkpoint that has its result is not trained
# again, so the script can be run a second time after a stop.
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:?set NANOCHAT_BASE_DIR to the folder that holds the base models}"
NPROC="${NPROC:-1}"
MODELS="${MODELS:-F3 F4 F5 F6}"
LINEAGES="${LINEAGES:-4}"            # first passes that exist for each model
NEW_LINEAGES="${NEW_LINEAGES:-2}"    # new first passes for each model (part `one`)
PARTS="${PARTS:-s st s1t one}"
OUT="${OUT:-results/short_sft}"
WANDB_RUN="${WANDB_RUN:-dummy}"
CKPT="$NANOCHAT_BASE_DIR/chatsft_checkpoints"
mkdir -p "$OUT"
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

mixture() {    # mixture <name of a second pass>
  case "$1" in
    s)   echo "gsm8k_short:35,mbpp:8,tinygsm:1" ;;
    st)  echo "gsm8k_short:35,mbpp:8,tinygsm_one:0.175" ;;
    s1t) echo "gsm8k_one:110,gsm8k_short:17,mbpp:8,tinygsm_one:0.175" ;;
    o58) echo "gsm8k_one:110,gsm8k_short:17,mbpp:8,tinygsm:1" ;;
    o83) echo "gsm8k_one:176,gsm8k_short:7,mbpp:8,tinygsm:1" ;;
    o100) echo "gsm8k_one:220,mbpp:8,tinygsm:1" ;;
    *)   echo "unknown second pass: $1" >&2; return 1 ;;
  esac
}
# the first pass of runs/experiment.sh, with the one-operation rows of TinyGSM in place of its first 15%
FIRST_ONE="gsm8k:8,mbpp:8,tinygsm_one:1,metamathqa_fwd:1,magicoder:1"

has_part() { [[ " $PARTS " == *" $1 "* ]]; }

for m in $MODELS; do
  for i in $(seq 1 "$LINEAGES"); do
    ls "$CKPT/${m}_fwd$i"/model_*.pt > /dev/null 2>&1 || { echo "no first-pass checkpoint ${m}_fwd$i in $CKPT"; exit 1; }
  done
  if has_part one; then
    ls "$NANOCHAT_BASE_DIR/base_checkpoints/$m"/model_*.pt > /dev/null 2>&1 || { echo "no base checkpoint $m"; exit 1; }
  fi
done

FAILED=()

evaluate() {   # evaluate <checkpoint tag>
  $LAUNCH scripts.evaluate $SEP --model "sft:$1" --output "$OUT/$1.json" --save-outputs "$OUT/$1.outputs.jsonl" \
      2>&1 | tee "$OUT/$1.eval.log"
}

first() {      # first <base tag> <new tag>: the first pass with tinygsm_one, then its evaluation
  [ ! -f "$OUT/$2.json" ] || { echo "=== $2: evaluated already"; return 0; }
  echo "=== $2 [$(date '+%T')]: first pass from $1 on $FIRST_ONE"
  $LAUNCH scripts.chat_sft $SEP --source=base --model-tag="$1" --output-tag="$2" \
      --mixture="$FIRST_ONE" --val-every=-1 --run="$WANDB_RUN" 2>&1 | tee "$OUT/$2.sft.log" || return 1
  evaluate "$2" || return 1
  rm -f "$CKPT/$2"/optim_*    # the second passes start with a new optimizer
}

second() {     # second <first-pass tag> <name of the pass>: the second pass at half the learning rate, then its evaluation
  local tag="${1}_$2" mix
  mix=$(mixture "$2") || return 1
  [ ! -f "$OUT/$tag.json" ] || { echo "=== $tag: evaluated already"; return 0; }
  ls "$CKPT/$1"/model_*.pt > /dev/null 2>&1 || { echo "=== $tag: no first-pass checkpoint $1"; return 1; }
  echo "=== $tag [$(date '+%T')]: second pass from $1 on $mix"
  $LAUNCH scripts.chat_sft $SEP --source=sft --model-tag="$1" --load-optimizer=0 --output-tag="$tag" \
      --mixture="$mix" --init-lr-frac=0.4 \
      --val-every=-1 --run="$WANDB_RUN" 2>&1 | tee "$OUT/$tag.sft.log" || return 1
  evaluate "$tag" || return 1
  rm -f "$CKPT/$tag"/optim_*
}

# The second passes from the first passes that exist: one pass after the other, so that a stopped run has
# whole comparisons.
for p in s st s1t o58 o83 o100; do
  has_part "$p" || continue
  for m in $MODELS; do
    for i in $(seq 1 "$LINEAGES"); do second "${m}_fwd$i" "$p" || FAILED+=("${m}_fwd${i}_$p"); done
  done
done

# The new first pass, then the pass `st`
if has_part one; then
  for m in $MODELS; do
    for i in $(seq 1 "$NEW_LINEAGES"); do
      new="${m}_one$i"
      first "$m" "$new" || { FAILED+=("$new"); continue; }
      second "$new" st || FAILED+=("${new}_st")
    done
  done
fi

python -m analysis.summarize_results "$OUT" || echo "summary failed"
if [ "${#FAILED[@]}" -gt 0 ]; then echo "FAILED: ${FAILED[*]}"; exit 1; fi
echo "all the runs of parts $PARTS are evaluated"
