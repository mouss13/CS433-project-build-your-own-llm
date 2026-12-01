#!/bin/bash
# =============================================================================
# Round 7 (experiments/PLAN.md) on Kuma: a second pretraining run of the two other pretraining recipes, and variants
# of the second SFT pass on every first-pass checkpoint. From the repository root on the login node:
#
#   bash slurm/round7.sh            # submits three jobs of 4 GPUs
#
#   1. passvar: runs/pass_variants.sh on the first-pass checkpoints of C2, C3, C4, E2 and B5
#   2. mix_r2:  B6, a second d12 on FineWeb, FineMath and CodeParrot (runs/confirm_mixture.sh) with four lineages,
#               then the pass variants on its four first passes
#   3. d14_r2:  C5, a second d14 on FineWeb (runs/candidate.sh) with four lineages, then the pass variants
#
# The two new models are trained in $DIR on the scratch disk, which links to the data and the tokenizer of the team
# folder. Each job calls this script again with the name of its part (passes, mix or d14).
# Results: results/pass_variants/<label>/, results/sft_sweep_d12_web_math_code_r2/, results/sft_sweep_d14_web_r2/.
#
# The jobs write nothing in the team folder. The first submission (30 Nov) stopped there on `Disk quota exceeded`,
# after both pretraining runs and the variants on C3 and C4. So the job logs go to $LOGS, and a model of the team
# folder is read through a base dir of links in $DIR, where the checkpoint of a variant is written. The rerun of the
# parts that were missing:
#
#   SKIP_PRETRAIN=1 PASS_GROUPS="C2 E2 B5" bash slurm/round7.sh
# =============================================================================
set -euo pipefail
TEAM="${TEAM:-/work/cs-433/team_oghali}"
DIR="${DIR:-/scratch/$USER/round7}"
LOGS="${LOGS:-/scratch/$USER/logs}"
PASS_GROUPS="${PASS_GROUPS:-C2 C3 C4 E2 B5}"         # the pretraining runs whose first passes get the variants
PASS_GROUPS="${PASS_GROUPS//,/ }"                    # commas are accepted too
LINEAGES="A10 A15 A25 A26 A27 A28 A29 A30"           # four first passes, each followed by the default pass
firsts() { echo "$1_all_no_chat $1_all_no_chat_r3 $1_all_no_chat_r4 $1_all_no_chat_r5"; }

# linked <base dir> <label> <first-pass tags>: makes a base dir in $DIR that reads <base dir> and prints its path.
# The data, the tokenizer, the base checkpoints and the first-pass checkpoints are links. What a job adds is written
# in $DIR.
linked() {
  local dst="$DIR/linked_$2" e
  mkdir -p "$dst/chatsft_checkpoints"
  for e in data task_data tokenizer base_checkpoints; do [ -e "$dst/$e" ] || ln -s "$1/$e" "$dst/$e"; done
  for e in $3; do [ -e "$dst/chatsft_checkpoints/$e" ] || ln -s "$1/chatsft_checkpoints/$e" "$dst/chatsft_checkpoints/$e"; done
  echo "$dst"
}

case "${1:-submit}" in
  passes)
    # One group of checkpoints per pretraining run. A group that fails does not stop the others.
    failed=""
    group() {   # group <base dir> <label> <first-pass tags>
      [[ " $PASS_GROUPS " == *" $2 "* ]] || return 0
      local base="$1"
      [[ "$1" != "$TEAM"/* ]] || base=$(linked "$1" "$2" "$3")
      NANOCHAT_BASE_DIR="$base" LABEL="$2" FIRSTS="$3" bash runs/pass_variants.sh || failed="$failed $2"
    }
    group "$TEAM/rehearsal" C2 "$(echo d12_rehearsal_sft{1,2,3,4})"
    group "/scratch/$USER/rehearsal2" C3 "$(echo d12_reh2_b1_sft{1,2,3,4})"
    group "/scratch/$USER/rehearsal2" C4 "$(echo d12_reh2_b2_sft{1,2,3,4})"
    group "$TEAM/nanochat" E2 "$(echo d12_baseline_all_no_chat{,_r2,_r3,_r4,_r5})"
    group "$TEAM/nanochat" B5 "$(firsts d12_web_math_code)"
    [ -z "$failed" ] || { echo "failed groups:$failed"; exit 1; }
    ;;
  mix)
    # SKIP_PRETRAIN=1 (read by the run script) reuses the pretrained model of an earlier job.
    export NANOCHAT_BASE_DIR="$DIR"
    MIXTURE=configs/mixtures/web_math_code.json TAG=d12_web_math_code_r2 VARIANTS="$LINEAGES" bash runs/confirm_mixture.sh
    LABEL=B6 FIRSTS="$(firsts d12_web_math_code_r2)" bash runs/pass_variants.sh
    ;;
  d14)
    export NANOCHAT_BASE_DIR="$DIR"
    TAG=d14_web_r2 VARIANTS="$LINEAGES" bash runs/candidate.sh
    LABEL=C5 FIRSTS="$(firsts d14_web_r2)" bash runs/pass_variants.sh
    ;;
  submit)
    mkdir -p "$DIR" "$LOGS"
    for e in data task_data tokenizer; do [ -e "$DIR/$e" ] || ln -s "$TEAM/nanochat/$e" "$DIR/$e"; done
    for t in d12_web_math_code_r2 d14_web_r2; do
      if [ -z "${SKIP_PRETRAIN:-}" ]; then
        [ ! -e "$DIR/base_checkpoints/$t" ] || { echo "$DIR/base_checkpoints/$t exists already: set SKIP_PRETRAIN=1 to reuse it"; exit 1; }
      else
        ls "$DIR/base_checkpoints/$t"/model_*.pt > /dev/null 2>&1 || { echo "SKIP_PRETRAIN is set, but $DIR/base_checkpoints/$t has no model"; exit 1; }
      fi
    done
    OPTS="--gres=gpu:4 --cpus-per-task=32 --output=$LOGS/%x-%j.out"
    # The two settings are given to each job on its command line, so that its log shows them.
    RUN=(slurm/run.sbatch env "SKIP_PRETRAIN=${SKIP_PRETRAIN:-}" "PASS_GROUPS=${PASS_GROUPS// /,}" bash slurm/round7.sh)
    p=$(sbatch --parsable -J passvar --time=04:00:00 $OPTS "${RUN[@]}" passes 2>/dev/null)
    m=$(sbatch --parsable -J mix_r2 --time=03:00:00 $OPTS "${RUN[@]}" mix 2>/dev/null)
    d=$(sbatch --parsable -J d14_r2 --time=05:00:00 $OPTS "${RUN[@]}" d14 2>/dev/null)
    echo "passvar: job $p | mix_r2: job $m | d14_r2: job $d | logs in $LOGS"
    squeue -j "$p,$m,$d" -o "%.10i %.12j %.9T %.20S %R"
    ;;
  *)
    echo "unknown part: $1 (passes, mix, d14, or nothing to submit the three jobs)"; exit 1
    ;;
esac
