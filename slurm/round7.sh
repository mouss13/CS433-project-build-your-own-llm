#!/bin/bash
# =============================================================================
# Round 7 (experiments/PLAN.md) on Kuma: a second pretraining run of the two other pretraining recipes, and variants
# of the second SFT pass on every first-pass checkpoint. From the repository root on the login node:
#
#   bash slurm/round7.sh            # submits three jobs of 4 GPUs; the account runs them one after the other
#
#   1. passvar: runs/pass_variants.sh on the first-pass checkpoints of C2, C3, C4, E2 and B5
#   2. mix_r2:  B6, a second d12 on FineWeb, FineMath and CodeParrot (runs/confirm_mixture.sh) with four lineages,
#               then the pass variants on its four first passes
#   3. d14_r2:  C5, a second d14 on FineWeb (runs/candidate.sh) with four lineages, then the pass variants
#
# The two new models are trained in $DIR on the scratch disk, which links to the data and the tokenizer of the team
# folder. Each job calls this script again with the name of its part (passes, mix or d14).
# Results: results/pass_variants/<label>/, results/sft_sweep_d12_web_math_code_r2/, results/sft_sweep_d14_web_r2/.
# =============================================================================
set -euo pipefail
TEAM="${TEAM:-/work/cs-433/team_oghali}"
DIR="${DIR:-/scratch/$USER/round7}"
LINEAGES="A10 A15 A25 A26 A27 A28 A29 A30"           # four first passes, each followed by the default pass
firsts() { echo "$1_all_no_chat $1_all_no_chat_r3 $1_all_no_chat_r4 $1_all_no_chat_r5"; }

case "${1:-submit}" in
  passes)
    # One group of checkpoints per pretraining run. A group that fails does not stop the others.
    failed=""
    group() { NANOCHAT_BASE_DIR="$1" LABEL="$2" FIRSTS="$3" bash runs/pass_variants.sh || failed="$failed $2"; }
    group "$TEAM/rehearsal" C2 "$(echo d12_rehearsal_sft{1,2,3,4})"
    group "/scratch/$USER/rehearsal2" C3 "$(echo d12_reh2_b1_sft{1,2,3,4})"
    group "/scratch/$USER/rehearsal2" C4 "$(echo d12_reh2_b2_sft{1,2,3,4})"
    group "$TEAM/nanochat" E2 "$(echo d12_baseline_all_no_chat{,_r2,_r3,_r4,_r5})"
    group "$TEAM/nanochat" B5 "$(firsts d12_web_math_code)"
    [ -z "$failed" ] || { echo "failed groups:$failed"; exit 1; }
    ;;
  mix)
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
    mkdir -p "$DIR"
    for e in data task_data tokenizer; do [ -e "$DIR/$e" ] || ln -s "$TEAM/nanochat/$e" "$DIR/$e"; done
    for t in d12_web_math_code_r2 d14_web_r2; do
      [ ! -e "$DIR/base_checkpoints/$t" ] || { echo "$DIR/base_checkpoints/$t exists already: not submitting"; exit 1; }
    done
    OPTS="--gres=gpu:4 --cpus-per-task=32"
    p=$(sbatch --parsable -J passvar --time=04:00:00 $OPTS slurm/run.sbatch bash slurm/round7.sh passes 2>/dev/null)
    m=$(sbatch --parsable -J mix_r2 --time=03:00:00 $OPTS slurm/run.sbatch bash slurm/round7.sh mix 2>/dev/null)
    d=$(sbatch --parsable -J d14_r2 --time=05:00:00 $OPTS slurm/run.sbatch bash slurm/round7.sh d14 2>/dev/null)
    echo "passvar: job $p | mix_r2: job $m | d14_r2: job $d"
    squeue -j "$p,$m,$d" -o "%.10i %.12j %.9T %.20S %R"
    ;;
  *)
    echo "unknown part: $1 (passes, mix, d14, or nothing to submit the three jobs)"; exit 1
    ;;
esac
