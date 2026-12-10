#!/bin/bash
# =============================================================================
# Round 11 (experiments/PLAN.md) on Kuma: runs/round11.sh. From the repository root on the login node:
#
#   bash slurm/round11.sh setup     # makes the folder of the round, with links to what it reads
#   bash slurm/round11.sh           # setup if needed, then submits three jobs and their error analyses:
#                                   #   r11_soup   the soups of F3 to F8, 1 GPU, about 1 h 30 min
#                                   #   r11_long   pretraining L (d12, 5,540 steps) and its lineages, 4 GPUs, about 2 h 30 min
#                                   #   r11_wide   pretraining W (d14, 3,759 steps) and its lineages, 4 GPUs, about 2 h 45 min
#
# The folder of the round ($DIR) reads, through links: the tokenizer and the built data of the fourth final run
# ($RUN4: the sources and fingerprints of the submission), the second-pass checkpoints of F3 to F6 (test of round 9,
# $R9) and those of F7 and F8 ($RUN4), under the names <model>_l<i>_s and <model>_l<i>_st. Nothing is written in
# these folders; the new checkpoints go to $DIR. Results: results/r11_soup, results/r11_long, results/r11_wide.
# =============================================================================
set -euo pipefail
RUN4="${RUN4:-/scratch/$USER/final5}"
R9="${R9:-/scratch/$USER/round9}"
DIR="${DIR:-/scratch/$USER/round11}"
LOGS="${LOGS:-/scratch/$USER/logs}"
LINEAGES=4

link() { [ -e "$2" ] || ln -s "$1" "$2"; }    # link <target> <name>

setup() {
  local m i p src s
  mkdir -p "$DIR/data/sft" "$DIR/chatsft_checkpoints" "$DIR/base_checkpoints" "$LOGS"
  link "$RUN4/tokenizer" "$DIR/tokenizer"
  for s in fineweb finemath codeparrot; do link "$RUN4/data/$s" "$DIR/data/$s"; done
  for s in "$RUN4"/data/sft/*/; do s="${s%/}"; link "$s" "$DIR/data/sft/$(basename "$s")"; done
  for m in F3 F4 F5 F6 F7 F8; do
    for i in $(seq 1 "$LINEAGES"); do
      for p in s st; do
        case "$m" in
          F7) src="$RUN4/chatsft_checkpoints/d12_final_b1_sft${i}_$p" ;;
          F8) src="$RUN4/chatsft_checkpoints/d12_final_b2_sft${i}_$p" ;;
          *)  src="$R9/chatsft_checkpoints/${m}_fwd${i}_$p" ;;
        esac
        ls "$src"/model_*.pt > /dev/null 2>&1 || { echo "no model in $src"; exit 1; }
        link "$src" "$DIR/chatsft_checkpoints/${m}_l${i}_$p"
      done
    done
  done
  echo "folder of the round: $DIR (reads $RUN4 and $R9)"
}

analysis() {   # analysis <job id> <results folder>: the error analysis of every evaluated checkpoint, after the job
  sbatch --parsable -J r11_ana --time=02:00:00 --dependency="afterany:$1" --output="$LOGS/%x-%j.out" \
      slurm/run.sbatch env "NANOCHAT_BASE_DIR=$DIR" "OUT=$2" bash -c \
      'for f in "$OUT"/*.outputs.jsonl; do
         n=$(basename "$f" .outputs.jsonl)
         [ -f "$OUT/$n.analysis.json" ] && continue
         python -m analysis.error_analysis --model "sft:$n" --outputs "$f" --summary "$OUT/$n.analysis.json" \
             > "$OUT/$n.analysis.txt" 2>&1 || echo "error analysis failed: $n"
       done' 2>/dev/null
}

case "${1:-submit}" in
  setup)
    setup ;;
  submit)
    for o in results/r11_soup results/r11_long results/r11_wide; do [ ! -e "$o" ] || { echo "$o exists already"; exit 1; }; done
    setup
    # The settings are given to each job on its command line, so that its log shows them.
    soup=$(sbatch --parsable -J r11_soup --time=04:00:00 --gres=gpu:1 --cpus-per-task=8 --output="$LOGS/%x-%j.out" \
        slurm/run.sbatch env "NANOCHAT_BASE_DIR=$DIR" PART=soup "MODELS=F3 F4 F5 F6 F7 F8" "LINEAGES=$LINEAGES" \
        OUT=results/r11_soup bash runs/round11.sh 2>/dev/null)
    long=$(sbatch --parsable -J r11_long --time=06:00:00 --gres=gpu:4 --cpus-per-task=32 --output="$LOGS/%x-%j.out" \
        slurm/run.sbatch env "NANOCHAT_BASE_DIR=$DIR" PART=base NAME=L DEPTH=12 STEPS=5540 "LINEAGES=$LINEAGES" \
        OUT=results/r11_long bash runs/round11.sh 2>/dev/null)
    wide=$(sbatch --parsable -J r11_wide --time=06:00:00 --gres=gpu:4 --cpus-per-task=32 --output="$LOGS/%x-%j.out" \
        slurm/run.sbatch env "NANOCHAT_BASE_DIR=$DIR" PART=base NAME=W DEPTH=14 STEPS=3759 "LINEAGES=$LINEAGES" \
        OUT=results/r11_wide bash runs/round11.sh 2>/dev/null)
    a1=$(analysis "$soup" results/r11_soup); a2=$(analysis "$long" results/r11_long); a3=$(analysis "$wide" results/r11_wide)
    echo "r11_soup: $soup | r11_long: $long | r11_wide: $wide | analyses: $a1 $a2 $a3 | logs in $LOGS"
    squeue -j "$soup,$long,$wide,$a1,$a2,$a3" -o "%.10i %.12j %.9T %.20S %R"
    ;;
  *)
    echo "unknown part: $1 (setup, or nothing to submit the jobs)"; exit 1 ;;
esac
