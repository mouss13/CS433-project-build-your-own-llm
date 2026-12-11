#!/bin/bash
# =============================================================================
# Submit a run of the final pipeline on Kuma, from the repository root on the login node: runs/experiment.sh on an
# empty NANOCHAT_BASE_DIR, as README §9 asks before a submission. It serves for the rehearsals and for the final run.
#   1. reh_data: the data command of runs/experiment.sh and its check against the record of our builds; 1 GPU,
#      8 CPUs. It runs first so that 4 GPUs are not held during the downloads. The check is strict here: if a source
#      still differs after its rebuilds, the job fails and the two other jobs are cancelled. runs/experiment.sh runs
#      the two commands again and finds the data built.
#   2. rehearsal: runs/experiment.sh, after the data job
#   3. reh_ana: the error analysis of every evaluated checkpoint, after the rehearsal; 1 GPU
#
#   bash slurm/rehearsal.sh            # 4 GPUs: about 2 h 45 min with two pretraining runs
#   DIR=/scratch/$USER/final TAG=d12_final OUT=results/final SUBMISSION=submission_final bash slurm/rehearsal.sh
#   GPUS=1 TIME=12:00:00 DIR=...                # on one GPU: about 8 h with two pretraining runs
#
# Results: results/rehearsal/. Packaged model: submission_rehearsal/. DIR, TAG, OUT and SUBMISSION change the folder
# of the run, the tag of its base checkpoints and the two output folders. GPUS and TIME change the GPUs and the time
# limit of the main job; NPROC follows the GPUs (slurm/run.sbatch). The folder of the run, the raw downloads
# and the job logs are on /scratch by default: /work is shared by the whole course, and a job stops when its quota
# is full. Files on /scratch are deleted after 30 days, so copy what must be kept.
# =============================================================================
set -euo pipefail
GPUS="${GPUS:-4}"
export NANOCHAT_BASE_DIR="${DIR:-/scratch/$USER/rehearsal}"
export TAG="${TAG:-d12_rehearsal}" OUT="${OUT:-results/rehearsal}" SUBMISSION="${SUBMISSION:-submission_rehearsal}"
LOGS="${LOGS:-/scratch/$USER/logs}"
RAW="/scratch/$USER/$(basename "$NANOCHAT_BASE_DIR")_raw"
for p in "$NANOCHAT_BASE_DIR" "$RAW" "$OUT" "$SUBMISSION"; do
  [ ! -e "$p" ] || { echo "$p exists: the run starts from nothing"; exit 1; }
done
mkdir -p "$NANOCHAT_BASE_DIR" "$RAW" "$LOGS"
ln -s "$RAW" "$NANOCHAT_BASE_DIR/raw"
LOG="--output=$LOGS/%x-%j.out"

data=$(sbatch --parsable -J reh_data --time=02:30:00 "$LOG" slurm/run.sbatch bash -c \
    'python -m scripts.prepare_data --config configs/data/experiment.json --num-workers 8 &&
     python -m scripts.check_data --config configs/data/experiment.json --expected configs/data/experiment_fingerprints.json \
         --num-workers 8 --strict' 2>/dev/null)
main=$(sbatch --parsable -J rehearsal --time="${TIME:-04:00:00}" "$LOG" --dependency="afterok:$data" --kill-on-invalid-dep=yes \
    --gres="gpu:$GPUS" --cpus-per-task=$((8 * GPUS)) slurm/run.sbatch bash runs/experiment.sh 2>/dev/null)
# The outputs of a checkpoint are named after it: <name>.outputs.jsonl belongs to the checkpoint ${TAG}_<name>.
ana=$(sbatch --parsable -J reh_ana --time=01:00:00 "$LOG" --dependency="afterok:$main" --kill-on-invalid-dep=yes slurm/run.sbatch bash -c \
    'for f in "$OUT"/*.outputs.jsonl; do
       n=$(basename "$f" .outputs.jsonl)
       python -m analysis.error_analysis --model "sft:${TAG}_$n" --outputs "$f" --summary "$OUT/$n.analysis.json" \
           > "$OUT/$n.analysis.txt" 2>&1 || echo "error analysis failed: $n"
     done' 2>/dev/null)
echo "reh_data: job $data | rehearsal: job $main | reh_ana: job $ana | logs in $LOGS"
squeue -j "$data,$main,$ana" -o "%.10i %.12j %.9T %.20S %R"
