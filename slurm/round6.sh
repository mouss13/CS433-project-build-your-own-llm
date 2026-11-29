#!/bin/bash
# =============================================================================
# Submit round 6 (experiments/PLAN.md) on Kuma, from the repository root on the login node: two variants of the
# calculator pass on every first-pass checkpoint of the two d12 base models.
#   1. pass_e2: SFT variants A31-A40 on d12_baseline (five first-pass checkpoints)
#   2. pass_b5: the same on d12_web_math_code, without A32 and A37 (that base has no second first pass)
#
#   bash slurm/round6.sh            # 4 GPUs per job
#   GPUS=1 bash slurm/round6.sh     # 1 GPU per job: easier to schedule, about 4 times slower
#
# Needs the first-pass checkpoints <base>_all_no_chat, _r2 (d12_baseline only), _r3, _r4 and _r5.
# Results: results/sft_sweep_<base>/A31-* to A40-*.
# =============================================================================
set -euo pipefail
GPUS="${GPUS:-4}"
if [ "$GPUS" -ge 4 ]; then TIME="${TIME:-01:00:00}"; else TIME="${TIME:-03:00:00}"; fi
OPTS="--gres=gpu:$GPUS --cpus-per-task=$((8 * GPUS)) --time=$TIME"
e2=$(sbatch --parsable -J pass_e2 $OPTS slurm/run.sbatch \
    env "ONLY=A31 A32 A33 A34 A35 A36 A37 A38 A39 A40" bash runs/sft_sweep.sh 2>/dev/null)
b5=$(sbatch --parsable -J pass_b5 $OPTS slurm/run.sbatch \
    env BASE_TAG=d12_web_math_code "ONLY=A31 A33 A34 A35 A36 A38 A39 A40" bash runs/sft_sweep.sh 2>/dev/null)
echo "pass_e2: job $e2 | pass_b5: job $b5"
squeue -j "$e2,$b5" -o "%.10i %.12j %.9T %.20S %R"
