#!/bin/bash
# =============================================================================
# Round 11 of experiments/PLAN.md: the rest of the budget, and weight averages. Two parts (PART):
#
#   soup   Uniform weight averages (scripts/soup.py) of the second-pass checkpoints of models that exist. For each
#          model of MODELS: <model>_soup_s (its LINEAGES `s` checkpoints), <model>_soup_st (its `st` checkpoints) and
#          <model>_soup_all (both). The components are <model>_l<i>_s and <model>_l<i>_st in chatsft_checkpoints
#          (slurm/round11.sh links the checkpoints of F3 to F8 under these names).
#   base   One pretraining run of another recipe on the mixture of runs/experiment.sh, then LINEAGES lineages as in
#          runs/experiment.sh (the first pass, then `s` and `st` from its checkpoint), then the three soups:
#            NAME=L DEPTH=12 STEPS=5540   the d12, 2.2 times longer (26 tokens per scaling parameter instead of 12)
#            NAME=W DEPTH=14 STEPS=3759   a d14, 12 tokens per scaling parameter as the d12 of the baseline
#          Both pretraining runs cost 74.9% of B (the d14 is the one of experiments/C1_d14_candidate/, on the mixture).
#
#   NPROC=4 PART=base NAME=L DEPTH=12 STEPS=5540 OUT=results/r11_long bash runs/round11.sh
#   NPROC=1 PART=soup MODELS="F3 F4 F5 F6 F7 F8" OUT=results/r11_soup bash runs/round11.sh
#
# Needs in $NANOCHAT_BASE_DIR: the built data and the tokenizer (and, for PART=soup, the component checkpoints).
# Every checkpoint gets the official evaluation: $OUT/<tag>.json, the saved answers and the logs next to it. A
# checkpoint that has its result is not trained again, so the script can be run a second time after a stop.
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:?set NANOCHAT_BASE_DIR}"
NPROC="${NPROC:-1}"
PART="${PART:?PART=soup or PART=base}"
LINEAGES="${LINEAGES:-4}"
OUT="${OUT:?set OUT}"
WANDB_RUN="${WANDB_RUN:-dummy}"
CKPT="$NANOCHAT_BASE_DIR/chatsft_checkpoints"
mkdir -p "$OUT"
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
FIRST_MIX="gsm8k:8,mbpp:8,tinygsm_all:0.15,metamathqa_fwd:1,magicoder:1"     # as in runs/experiment.sh
mixture() {
  case "$1" in
    s)  echo "gsm8k_short:35,mbpp:8,tinygsm:1" ;;
    st) echo "gsm8k_short:35,mbpp:8,tinygsm_one:0.175" ;;
    *)  echo "unknown second pass: $1" >&2; return 1 ;;
  esac
}
FAILED=()

evaluate() {   # evaluate <checkpoint tag>
  $LAUNCH scripts.evaluate $SEP --model "sft:$1" --output "$OUT/$1.json" --save-outputs "$OUT/$1.outputs.jsonl" \
      2>&1 | tee "$OUT/$1.eval.log"
}

soup() {       # soup <model> <s|st|all>: the average of the lineages' second-pass checkpoints, then its evaluation
  local tag="${1}_soup_$2" i comps=()
  [ ! -f "$OUT/$tag.json" ] || { echo "=== $tag: evaluated already"; return 0; }
  for i in $(seq 1 "$LINEAGES"); do
    case "$2" in
      s|st) comps+=("sft:${1}_l${i}_$2") ;;
      all)  comps+=("sft:${1}_l${i}_s" "sft:${1}_l${i}_st") ;;
    esac
  done
  if [ ! -f "$CKPT/$tag/model_000000.pt" ]; then
    rm -rf "${CKPT:?}/$tag"    # a soup that stopped half-written
    echo "=== $tag [$(date '+%T')]: average of ${comps[*]}"
    python -m scripts.soup --models "${comps[@]}" --output-tag "$tag" 2>&1 | tee "$OUT/$tag.soup.log" || return 1
  fi
  evaluate "$tag"
}

case "$PART" in
  soup)
    MODELS="${MODELS:?set MODELS}"
    for m in $MODELS; do
      for i in $(seq 1 "$LINEAGES"); do
        for p in s st; do
          ls "$CKPT/${m}_l${i}_$p"/model_*.pt > /dev/null 2>&1 || { echo "no checkpoint ${m}_l${i}_$p in $CKPT"; exit 1; }
        done
      done
    done
    for k in s st all; do
      for m in $MODELS; do soup "$m" "$k" || FAILED+=("${m}_soup_$k"); done
    done
    ;;
  base)
    NAME="${NAME:?set NAME}"; DEPTH="${DEPTH:?set DEPTH}"; STEPS="${STEPS:?set STEPS}"
    if ! ls "$NANOCHAT_BASE_DIR/base_checkpoints/$NAME"/model_*.pt > /dev/null 2>&1; then
      echo "=== $NAME [$(date '+%T')]: pretraining d$DEPTH, $STEPS steps of 512 x 1,024 tokens on web_math_code"
      $LAUNCH scripts.base_train $SEP \
          --depth="$DEPTH" --max-seq-len=1024 --window-pattern=L \
          --mixture=configs/mixtures/web_math_code.json \
          --num-iterations="$STEPS" \
          --device-batch-size=32 \
          --model-tag="$NAME" --run="$WANDB_RUN" 2>&1 | tee "$OUT/$NAME.pretrain.log"
    fi
    for i in $(seq 1 "$LINEAGES"); do
      FIRST="${NAME}_l$i"
      if [ ! -f "$OUT/$FIRST.json" ]; then
        echo "=== $FIRST [$(date '+%T')]: first pass from $NAME"
        $LAUNCH scripts.chat_sft $SEP --source=base --model-tag="$NAME" --output-tag="$FIRST" \
            --mixture="$FIRST_MIX" --val-every=-1 --run="$WANDB_RUN" 2>&1 | tee "$OUT/$FIRST.sft.log" \
            || { FAILED+=("$FIRST"); continue; }
        evaluate "$FIRST" || { FAILED+=("$FIRST"); continue; }
      fi
      for p in s st; do
        SECOND="${FIRST}_$p"
        [ ! -f "$OUT/$SECOND.json" ] || continue
        echo "=== $SECOND [$(date '+%T')]: second pass from $FIRST"
        { $LAUNCH scripts.chat_sft $SEP --source=sft --model-tag="$FIRST" --load-optimizer=0 --output-tag="$SECOND" \
              --mixture="$(mixture "$p")" --init-lr-frac=0.4 \
              --val-every=-1 --run="$WANDB_RUN" 2>&1 | tee "$OUT/$SECOND.sft.log" && evaluate "$SECOND"; } \
            || FAILED+=("$SECOND")
        rm -f "$CKPT/$SECOND"/optim_*
      done
      rm -f "$CKPT/$FIRST"/optim_*
    done
    for k in s st all; do soup "$NAME" "$k" || FAILED+=("${NAME}_soup_$k"); done
    ;;
  *)
    echo "unknown part: $PART (soup or base)"; exit 1 ;;
esac

python -m analysis.summarize_results "$OUT" || echo "summary failed"
if [ "${#FAILED[@]}" -gt 0 ]; then echo "FAILED: ${FAILED[*]}"; exit 1; fi
echo "part $PART: every checkpoint is evaluated"
