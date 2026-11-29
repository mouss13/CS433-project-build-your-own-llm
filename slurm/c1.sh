#!/bin/bash
# =============================================================================
# Submit run C1 (experiments/PLAN.md, Phase C) on Kuma, from the repository root on the login node: a d14 at 12 tokens
# per parameter on FineWeb alone, then four runs of the best post-training recipe.
#   1. data_c1: builds fineweb6, the 6-file FineWeb source of configs/data/team.json; 1 GPU, 8 CPUs
#   2. c1_d14: runs/candidate.sh, after the data job: pretrains d14_web, then the SFT variants A10, A15 and A25-A30
#
#   bash slurm/c1.sh            # 4 GPUs for c1_d14: about 1.5 hours of pretraining and 45 minutes of post-training
#
# Results: results/sft_sweep_d14_web/.
# =============================================================================
set -euo pipefail
GPUS="${GPUS:-4}"
OPTS="--gres=gpu:$GPUS --cpus-per-task=$((8 * GPUS))"
data=$(sbatch --parsable -J data_c1 --time=01:30:00 slurm/run.sbatch \
    python -m scripts.prepare_data --config configs/data/team.json --only fineweb6 --num-workers 8 2>/dev/null)
c1=$(sbatch --parsable -J c1_d14 --time="${TIME:-04:00:00}" --dependency="afterok:$data" $OPTS slurm/run.sbatch \
    bash runs/candidate.sh 2>/dev/null)
echo "data_c1: job $data | c1_d14: job $c1"
squeue -j "$data,$c1" -o "%.10i %.12j %.9T %.20S %R"
