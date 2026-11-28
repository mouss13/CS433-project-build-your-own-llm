#!/bin/bash
# =============================================================================
# Submit round 3 of Phase A and all of Phase B (experiments/PLAN.md) on Kuma, from the repository root on the
# login node. Three independent jobs; with 4 GPUs each they run one after the other (4 GPUs per user at most).
#   1. sft_round3: SFT variants A13-A16 on the base model d12_baseline (runs/sft_sweep.sh)
#   2. rl_round3:  the RL stage on A10, short (A17: 2e6 math + 2e6 code tokens) and math only (A18: 2e6 math tokens)
#   3. proxy_d8:   pretraining mixtures B1-B4 on d8 proxies, each followed by the SFT of A10 (runs/proxy_pretrain.sh)
#
#   bash slurm/round3.sh            # 4 GPUs per job
#   GPUS=1 bash slurm/round3.sh     # 1 GPU per job: easier to schedule, about 4 times slower
#
# Needs the SFT checkpoint of A10 (d12_baseline_all_no_chat) for job 2.
# =============================================================================
set -euo pipefail
GPUS="${GPUS:-4}"
OPTS="--gres=gpu:$GPUS --cpus-per-task=$((8 * GPUS))"
A10=d12_baseline_all_no_chat
sft=$(sbatch --parsable -J sft_round3 --time=02:00:00 $OPTS slurm/run.sbatch env "ONLY=A13 A14 A15 A16" bash runs/sft_sweep.sh 2>/dev/null)
rl=$(sbatch --parsable -J rl_round3 --time=03:00:00 $OPTS slurm/run.sbatch bash -c \
    "SFT_TAG=$A10 MATH_TOKENS=2e6 CODE_TOKENS=2e6 bash runs/rl_test.sh; SFT_TAG=$A10 MATH_TOKENS=2e6 CODE_TOKENS=0 bash runs/rl_test.sh" 2>/dev/null)
proxy=$(sbatch --parsable -J proxy_d8 --time=04:00:00 $OPTS slurm/run.sbatch bash runs/proxy_pretrain.sh 2>/dev/null)
echo "sft_round3: job $sft | rl_round3: job $rl | proxy_d8: job $proxy"
squeue -j "$sft,$rl,$proxy" -o "%.10i %.12j %.9T %.20S %R"
