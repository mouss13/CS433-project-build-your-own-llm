#!/bin/bash
# =============================================================================
# Rounds 9 and 10 (experiments/PLAN.md) on Kuma: runs/short_sft.sh on the four d12 that have first passes on metamathqa_fwd.
# From the repository root on the login node:
#
#   bash slurm/short.sh setup     # makes the folder of the run and builds the three new SFT sources in it
#   bash slurm/short.sh           # setup if needed, then submits two jobs:
#                                 #   short      runs/short_sft.sh, 4 GPUs, about 2 h 30 min
#                                 #   short_ana  the error analysis of every evaluated checkpoint, 1 GPU, after it
#   PARTS="o58 o83 o100" OUT=results/short_one AFTER=<job id> bash slurm/short.sh
#                                 # round 10: other passes, another results folder, started after that job ends
#
# The folder of the run ($DIR) reads the finished runs through links, under the names of the report:
#   F3, F4   the base models of the second final run ($RUN2); their first passes F3_fwd<i>, F4_fwd<i> are those of
#            the paired test of round 8 ($PAIRED)
#   F5, F6   the base models of the third final run ($RUN3); their first passes are its <base>_sft<i>
# and the tokenizer and the built SFT sources of $RUN3. Nothing is written in these folders: the task downloads are
# copied, the sources gsm8k_short, gsm8k_one and tinygsm_one are built in $DIR by the standard pipeline from that
# copy (configs/data/team.json), and every new checkpoint is written in $DIR.
# Results: results/short_sft/. Job logs: $LOGS.
# =============================================================================
set -euo pipefail
RUN2="${RUN2:-/scratch/$USER/final3}"
PAIRED="${PAIRED:-/scratch/$USER/paired}"
RUN3="${RUN3:-/scratch/$USER/final4}"
DIR="${DIR:-/scratch/$USER/round9}"
LOGS="${LOGS:-/scratch/$USER/logs}"
MODELS="${MODELS:-F3 F4 F5 F6}"
LINEAGES="${LINEAGES:-4}"
NEW_LINEAGES="${NEW_LINEAGES:-2}"
OUT="${OUT:-results/short_sft}"
GPUS="${GPUS:-4}"
PY="${PY:-.venv/bin/python}"
NEW_SOURCES="gsm8k_short,gsm8k_one,tinygsm_one"

link() { [ -e "$2" ] || ln -s "$1" "$2"; }    # link <target> <name>

setup() {
  local m i s base first
  mkdir -p "$DIR/data/sft" "$DIR/chatsft_checkpoints" "$DIR/base_checkpoints" "$LOGS"
  link "$RUN3/tokenizer" "$DIR/tokenizer"
  [ -e "$DIR/task_data" ] || cp -r "$RUN3/task_data" "$DIR/task_data"
  for s in "$RUN3"/data/sft/*/; do s="${s%/}"; link "$s" "$DIR/data/sft/$(basename "$s")"; done
  for m in $MODELS; do
    case "$m" in
      F3) base="$RUN2/base_checkpoints/d12_final_b1"; first="$PAIRED/chatsft_checkpoints/d12_final_b1_fwd" ;;
      F4) base="$RUN2/base_checkpoints/d12_final_b2"; first="$PAIRED/chatsft_checkpoints/d12_final_b2_fwd" ;;
      F5) base="$RUN3/base_checkpoints/d12_final_b1"; first="$RUN3/chatsft_checkpoints/d12_final_b1_sft" ;;
      F6) base="$RUN3/base_checkpoints/d12_final_b2"; first="$RUN3/chatsft_checkpoints/d12_final_b2_sft" ;;
      *)  echo "unknown model: $m (F3, F4, F5 or F6)"; exit 1 ;;
    esac
    ls "$base"/model_*.pt > /dev/null 2>&1 || { echo "no model in $base"; exit 1; }
    ls "$base"/optim_*.pt > /dev/null 2>&1 || { echo "no optimizer state in $base"; exit 1; }
    link "$base" "$DIR/base_checkpoints/$m"
    for i in $(seq 1 "$LINEAGES"); do
      ls "$first$i"/model_*.pt > /dev/null 2>&1 || { echo "no model in $first$i"; exit 1; }
      link "$first$i" "$DIR/chatsft_checkpoints/${m}_fwd$i"
    done
  done
  # the new sources, built by the standard pipeline; a build that is up to date is not redone
  NANOCHAT_BASE_DIR="$DIR" OMP_NUM_THREADS=1 "$PY" -m scripts.prepare_data --config configs/data/team.json \
      --only "$NEW_SOURCES" --num-workers "${WORKERS:-4}"
  "$PY" - "$DIR" "$NEW_SOURCES" <<'EOF'
import json, sys
for name in sys.argv[2].split(","):
    with open(f"{sys.argv[1]}/data/sft/{name}/manifest.json", encoding="utf-8") as f:
        m = json.load(f)
    print(f"{name}: {m.get('counts')} | fingerprint {str(m.get('fingerprint'))[:12]}")
EOF
  echo "folder of the run: $DIR (reads $RUN2, $PAIRED and $RUN3)"
}

case "${1:-submit}" in
  setup)
    setup
    ;;
  submit)
    [ ! -e "$OUT" ] || { echo "$OUT exists already"; exit 1; }
    setup
    # The settings are given to each job on its command line, so that its log shows them.
    run=$(sbatch --parsable -J short --time=06:00:00 ${AFTER:+--dependency=afterany:$AFTER} --gres="gpu:$GPUS" --cpus-per-task=$((8 * GPUS)) \
        --output="$LOGS/%x-%j.out" slurm/run.sbatch env "NANOCHAT_BASE_DIR=$DIR" "MODELS=$MODELS" "LINEAGES=$LINEAGES" \
        "NEW_LINEAGES=$NEW_LINEAGES" "OUT=$OUT" "PARTS=${PARTS:-s st s1t one}" bash runs/short_sft.sh 2>/dev/null)
    # afterany: a run that stopped on one checkpoint still gets the analysis of the others
    ana=$(sbatch --parsable -J short_ana --time=02:00:00 --dependency="afterany:$run" --output="$LOGS/%x-%j.out" \
        slurm/run.sbatch env "NANOCHAT_BASE_DIR=$DIR" "OUT=$OUT" bash -c \
        'for f in "$OUT"/*.outputs.jsonl; do
           n=$(basename "$f" .outputs.jsonl)
           python -m analysis.error_analysis --model "sft:$n" --outputs "$f" --summary "$OUT/$n.analysis.json" \
               > "$OUT/$n.analysis.txt" 2>&1 || echo "error analysis failed: $n"
         done' 2>/dev/null)
    echo "short: job $run | short_ana: job $ana | logs in $LOGS"
    squeue -j "$run,$ana" -o "%.10i %.12j %.9T %.20S %R"
    ;;
  *)
    echo "unknown part: $1 (setup, or nothing to submit the two jobs)"; exit 1
    ;;
esac
