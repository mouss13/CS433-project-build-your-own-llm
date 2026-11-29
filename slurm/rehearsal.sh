#!/bin/bash
# =============================================================================
# Submit a rehearsal of the final pipeline on Kuma, from the repository root on the login node: runs/experiment.sh
# on an empty NANOCHAT_BASE_DIR, as README §9 asks before a submission.
#   1. reh_data: the data command of runs/experiment.sh; 1 GPU, 8 CPUs. It runs first so that 4 GPUs are not held
#      during the downloads. runs/experiment.sh runs the command again and finds the data built.
#   2. rehearsal: runs/experiment.sh, after the data job
#   3. reh_ana: the error analysis of every evaluated checkpoint, after the rehearsal; 1 GPU
#
#   bash slurm/rehearsal.sh            # 4 GPUs for the rehearsal: about 2.5 hours with two pretraining runs
#   DIR=/scratch/$USER/rehearsal2 TAG=d12_reh2 OUT=results/rehearsal2 SUBMISSION=submission_rehearsal2 bash slurm/rehearsal.sh
#
# Results: results/rehearsal/. Packaged model: submission_rehearsal/. DIR, TAG, OUT and SUBMISSION change the folder
# of the run, the tag of its base checkpoints and the two output folders. A rehearsal whose checkpoints need not be
# kept can use a folder on /scratch, which leaves /work to the course.
# =============================================================================
set -euo pipefail
GPUS="${GPUS:-4}"
export NANOCHAT_BASE_DIR="${DIR:-/work/cs-433/team_oghali/rehearsal}"
export TAG="${TAG:-d12_rehearsal}" OUT="${OUT:-results/rehearsal}" SUBMISSION="${SUBMISSION:-submission_rehearsal}"
# Raw downloads go to the scratch disk, as for the team folder (slurm/README.md): /work is shared by the whole course.
RAW="/scratch/$USER/$(basename "$NANOCHAT_BASE_DIR")_raw"
for p in "$NANOCHAT_BASE_DIR" "$RAW" "$OUT" "$SUBMISSION"; do
  [ ! -e "$p" ] || { echo "$p exists: the rehearsal starts from nothing"; exit 1; }
done
mkdir -p "$NANOCHAT_BASE_DIR" "$RAW"
ln -s "$RAW" "$NANOCHAT_BASE_DIR/raw"

data=$(sbatch --parsable -J reh_data --time=01:30:00 slurm/run.sbatch \
    python -m scripts.prepare_data --config configs/data/experiment.json --num-workers 8 2>/dev/null)
main=$(sbatch --parsable -J rehearsal --time=05:00:00 --dependency="afterok:$data" --kill-on-invalid-dep=yes \
    --gres="gpu:$GPUS" --cpus-per-task=$((8 * GPUS)) slurm/run.sbatch bash runs/experiment.sh 2>/dev/null)
# The outputs of a checkpoint are named after it: <name>.outputs.jsonl belongs to the checkpoint ${TAG}_<name>.
ana=$(sbatch --parsable -J reh_ana --time=01:30:00 --dependency="afterok:$main" --kill-on-invalid-dep=yes slurm/run.sbatch bash -c \
    'for f in "$OUT"/*.outputs.jsonl; do
       n=$(basename "$f" .outputs.jsonl)
       python -m analysis.error_analysis --model "sft:${TAG}_$n" --outputs "$f" --summary "$OUT/$n.analysis.json" \
           > "$OUT/$n.analysis.txt" 2>&1 || echo "error analysis failed: $n"
     done' 2>/dev/null)
echo "reh_data: job $data | rehearsal: job $main | reh_ana: job $ana"
squeue -j "$data,$main,$ana" -o "%.10i %.12j %.9T %.20S %R"
