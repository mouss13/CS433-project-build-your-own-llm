#!/bin/bash
# =============================================================================
# Round 8 (experiments/PLAN.md) on Kuma: runs/paired_sft.sh on the two base models of the second final run
# (experiments/F3_final_run2/), which are on the scratch disk. From the repository root on the login node:
#
#   bash slurm/paired.sh setup     # makes the folder of the run and builds the new SFT source in it (a few minutes)
#   bash slurm/paired.sh           # setup if needed, then submits two jobs:
#                                  #   paired    runs/paired_sft.sh, 4 GPUs, about 2 h 30 min
#                                  #   pair_ana  the error analysis of every evaluated checkpoint, 1 GPU, after it
#
# The folder of the run ($DIR) reads the finished run ($SRC) through links: its tokenizer, its base checkpoints,
# its first-pass checkpoints and its built SFT sources. Nothing is written in $SRC: the task downloads are copied,
# the source metamathqa_fwd is built in $DIR by the standard pipeline from that copy, and every new checkpoint is
# written in $DIR. The build of metamathqa_fwd is compared with the record of our builds
# (configs/data/experiment_fingerprints.json); setup stops if they differ.
# Results: results/paired_sft/. Job logs: $LOGS.
# =============================================================================
set -euo pipefail
SRC="${SRC:-/scratch/$USER/final3}"
DIR="${DIR:-/scratch/$USER/paired}"
LOGS="${LOGS:-/scratch/$USER/logs}"
BASES="${BASES:-d12_final_b1 d12_final_b2}"
LINEAGES="${LINEAGES:-4}"
OUT="${OUT:-results/paired_sft}"
GPUS="${GPUS:-4}"
PY="${PY:-.venv/bin/python}"

setup() {
  local b i s
  for b in $BASES; do
    ls "$SRC/base_checkpoints/$b"/model_*.pt > /dev/null 2>&1 || { echo "no model in $SRC/base_checkpoints/$b"; exit 1; }
    ls "$SRC/base_checkpoints/$b"/optim_*.pt > /dev/null 2>&1 || { echo "no optimizer state in $SRC/base_checkpoints/$b"; exit 1; }
    for i in $(seq 1 "$LINEAGES"); do
      ls "$SRC/chatsft_checkpoints/${b}_sft$i"/model_*.pt > /dev/null 2>&1 || { echo "no model in $SRC/chatsft_checkpoints/${b}_sft$i"; exit 1; }
    done
  done
  mkdir -p "$DIR/data/sft" "$DIR/chatsft_checkpoints" "$LOGS"
  for s in tokenizer base_checkpoints; do [ -e "$DIR/$s" ] || ln -s "$SRC/$s" "$DIR/$s"; done
  [ -e "$DIR/task_data" ] || cp -r "$SRC/task_data" "$DIR/task_data"
  for s in "$SRC"/data/sft/*/; do
    s="${s%/}"; [ -e "$DIR/data/sft/$(basename "$s")" ] || ln -s "$s" "$DIR/data/sft/$(basename "$s")"
  done
  for b in $BASES; do
    for i in $(seq 1 "$LINEAGES"); do
      [ -e "$DIR/chatsft_checkpoints/${b}_sft$i" ] || ln -s "$SRC/chatsft_checkpoints/${b}_sft$i" "$DIR/chatsft_checkpoints/${b}_sft$i"
    done
  done
  # the new source, built by the standard pipeline; a build that is up to date is not redone
  NANOCHAT_BASE_DIR="$DIR" OMP_NUM_THREADS=1 "$PY" -m scripts.prepare_data --config configs/data/experiment.json \
      --only metamathqa_fwd --num-workers "${WORKERS:-4}"
  NANOCHAT_BASE_DIR="$DIR" "$PY" - <<'EOF'
import json
from scripts.check_data import check_source
with open("configs/data/experiment_fingerprints.json", encoding="utf-8") as f:
    expected = json.load(f)["sources"]["sft/metamathqa_fwd"]
state = check_source("sft", "metamathqa_fwd", expected, rebuild=None, max_rebuilds=0)
raise SystemExit(0 if state == "ok" else 1)
EOF
  echo "folder of the run: $DIR (reads $SRC)"
}

case "${1:-submit}" in
  setup)
    setup
    ;;
  submit)
    [ ! -e "$OUT" ] || { echo "$OUT exists already"; exit 1; }
    setup
    export NANOCHAT_BASE_DIR="$DIR" OUT
    # The settings are given to each job on its command line, so that its log shows them.
    run=$(sbatch --parsable -J paired --time=04:30:00 --gres="gpu:$GPUS" --cpus-per-task=$((8 * GPUS)) \
        --output="$LOGS/%x-%j.out" slurm/run.sbatch env "NANOCHAT_BASE_DIR=$DIR" "BASES=$BASES" "LINEAGES=$LINEAGES" \
        "OUT=$OUT" "PARTS=${PARTS:-1 2 3}" bash runs/paired_sft.sh 2>/dev/null)
    # afterany: a run that stopped on one checkpoint still gets the analysis of the others
    ana=$(sbatch --parsable -J pair_ana --time=01:30:00 --dependency="afterany:$run" --output="$LOGS/%x-%j.out" \
        slurm/run.sbatch env "NANOCHAT_BASE_DIR=$DIR" "OUT=$OUT" bash -c \
        'for f in "$OUT"/*.outputs.jsonl; do
           n=$(basename "$f" .outputs.jsonl)
           python -m analysis.error_analysis --model "sft:$n" --outputs "$f" --summary "$OUT/$n.analysis.json" \
               > "$OUT/$n.analysis.txt" 2>&1 || echo "error analysis failed: $n"
         done' 2>/dev/null)
    echo "paired: job $run | pair_ana: job $ana | logs in $LOGS"
    squeue -j "$run,$ana" -o "%.10i %.12j %.9T %.20S %R"
    ;;
  *)
    echo "unknown part: $1 (setup, or nothing to submit the two jobs)"; exit 1
    ;;
esac
