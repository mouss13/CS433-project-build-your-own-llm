#!/bin/bash
# =============================================================================
# Submit round 4 of Phase A and the confirmation of Phase B (experiments/PLAN.md) on Kuma, from the repository
# root on the login node.
#   1. data_round4: rebuilds FineMath and CodeParrot with more files (configs/data/team.json); 1 GPU, 8 CPUs
#   2. sft_round4:  SFT variants A19-A24 on the base model d12_baseline (runs/sft_sweep.sh)
#   3. b5_d12:      B5, a d12 pretrained on the B4 mixture, then the post-training of A10, A15 and A16
#                   (runs/confirm_mixture.sh). Starts only after job 1 has succeeded.
#
#   bash slurm/round4.sh            # 4 GPUs for jobs 2 and 3
#   GPUS=1 bash slurm/round4.sh     # 1 GPU per job: easier to schedule, about 4 times slower
#
# Needs the SFT checkpoint of A10 (d12_baseline_all_no_chat) for job 2.
# =============================================================================
set -euo pipefail
GPUS="${GPUS:-4}"
OPTS="--gres=gpu:$GPUS --cpus-per-task=$((8 * GPUS))"
data=$(sbatch --parsable -J data_round4 --time=01:00:00 slurm/run.sbatch \
    python -m scripts.prepare_data --config configs/data/team.json --only finemath,codeparrot 2>/dev/null)
sft=$(sbatch --parsable -J sft_round4 --time=01:00:00 $OPTS slurm/run.sbatch \
    env "ONLY=A19 A20 A21 A22 A23 A24" bash runs/sft_sweep.sh 2>/dev/null)
b5=$(sbatch --parsable -J b5_d12 --time=02:00:00 --dependency="afterok:$data" $OPTS slurm/run.sbatch \
    bash runs/confirm_mixture.sh 2>/dev/null)
echo "data_round4: job $data | sft_round4: job $sft | b5_d12: job $b5"
squeue -j "$data,$sft,$b5" -o "%.10i %.12j %.9T %.20S %R"
