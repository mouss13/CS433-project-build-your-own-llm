#!/bin/bash
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=/work/cs-433/team_oghali/logs/%x-%j.out
# =============================================================================
# Generic job wrapper for the SCITAS Kuma cluster: sets up the environment, then runs the command it is given.
# Submit from the repository root. Options on the sbatch command line override the defaults above.
#
#   sbatch -J baseline slurm/run.sbatch bash runs/baseline.sh                                   # 1 GPU
#   sbatch -J baseline --gres=gpu:4 --cpus-per-task=32 slurm/run.sbatch bash runs/baseline.sh   # 4 GPUs, one node
#   sbatch -J eval --time=00:30:00 slurm/run.sbatch python -m scripts.evaluate --model sft:d12_baseline
#
# NPROC (read by the runs/*.sh scripts) follows the number of GPUs of the job. See slurm/README.md for the limits.
# =============================================================================
set -uo pipefail
TEAM="${TEAM:-/work/cs-433/team_oghali}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$TEAM/nanochat}"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export HF_HOME="/scratch/$USER/hf-cache" UV_CACHE_DIR="/scratch/$USER/uv-cache" UV_LINK_MODE=copy
export NPROC="${NPROC:-${SLURM_GPUS_ON_NODE:-1}}"
cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
source .venv/bin/activate

echo "[$(date '+%F %T')] job ${SLURM_JOB_ID:-?} on $(hostname): $NPROC x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) | commit $(git rev-parse --short HEAD) | $*"
"$@"
status=$?
echo "[$(date '+%F %T')] finished with exit code $status"
exit $status
