#!/bin/bash
# =============================================================================
# Submit round 5 (experiments/PLAN.md) on Kuma, from the repository root on the login node: three more repeats of
# the recipe of A15 (the SFT of A10, then the calculator pass) on each of the two d12 base models.
#   1. rep_e2: SFT variants A25-A30 on d12_baseline (100% FineWeb)
#   2. rep_b5: the same variants on d12_web_math_code (the B4 mixture)
#
#   bash slurm/round5.sh            # 4 GPUs per job
#   GPUS=1 bash slurm/round5.sh     # 1 GPU per job: easier to schedule, about 4 times slower
#
# Needs both base checkpoints. Results: results/sft_sweep_<base>/A25-* to A30-*.
# =============================================================================
set -euo pipefail
GPUS="${GPUS:-4}"
OPTS="--gres=gpu:$GPUS --cpus-per-task=$((8 * GPUS))"
ONLY="A25 A26 A27 A28 A29 A30"
e2=$(sbatch --parsable -J rep_e2 --time=03:00:00 $OPTS slurm/run.sbatch \
    env "ONLY=$ONLY" bash runs/sft_sweep.sh 2>/dev/null)
b5=$(sbatch --parsable -J rep_b5 --time=03:00:00 $OPTS slurm/run.sbatch \
    env BASE_TAG=d12_web_math_code "ONLY=$ONLY" bash runs/sft_sweep.sh 2>/dev/null)
echo "rep_e2: job $e2 | rep_b5: job $b5"
squeue -j "$e2,$b5" -o "%.10i %.12j %.9T %.20S %R"
