#!/bin/bash
# =============================================================================
# Submit stage 1 of experiments/PLAN.md on Kuma, from the repository root on the login node:
#   1. the baseline, rebuilt on the cluster (runs/baseline.sh): base model d12_baseline + its SFT + evaluation
#   2. the SFT mixture sweep A1-A8 on that base model (runs/sft_sweep.sh), started only if the baseline succeeds
# The RL test (A9) is submitted by hand afterwards, on the best variant:
#   sbatch -J rl_test slurm/run.sbatch env SFT_TAG=d12_baseline_<variant> bash runs/rl_test.sh
#
#   bash slurm/stage1.sh            # 4 GPUs per job (the per-user maximum)
#   GPUS=1 bash slurm/stage1.sh     # 1 GPU per job: easier to schedule, about 4 times slower
# =============================================================================
set -euo pipefail
GPUS="${GPUS:-4}"
OPTS="--gres=gpu:$GPUS --cpus-per-task=$((8 * GPUS))"
base=$(sbatch --parsable -J baseline --time=08:00:00 $OPTS slurm/run.sbatch bash runs/baseline.sh)
sweep=$(sbatch --parsable -J sft_sweep --time=08:00:00 $OPTS --dependency=afterok:"$base" slurm/run.sbatch bash runs/sft_sweep.sh)
echo "baseline: job $base | sft_sweep: job $sweep (starts when the baseline has succeeded)"
squeue -j "$base,$sweep" -o "%.10i %.12j %.9T %.20S %R"
