#!/bin/bash
#SBATCH --job-name=setup
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/work/cs-433/team_oghali/logs/%x-%j.out
# First job on the cluster: build every data source of configs/data/team.json, train the tokenizer, build the RL
# problems, then run 40 pretraining steps of the baseline model to measure the speed of an L40S.
set -uo pipefail
TEAM=/work/cs-433/team_oghali
export NANOCHAT_BASE_DIR=$TEAM/nanochat OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 HF_HOME=/scratch/$USER/hf-cache
cd "$HOME/CS433-project-build-your-own-llm" || exit 1
source .venv/bin/activate
log() { echo "[$(date '+%F %T')] $*"; }

log "node $(hostname) | GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1) | $(nproc) cores"
log "internet from the compute node: $(curl -sI --max-time 15 https://huggingface.co | head -n 1 | tr -d '\r')"

log "1/4 data build (configs/data/team.json)"
python -m scripts.prepare_data --config configs/data/team.json --num-workers 8 || { log "data build FAILED"; exit 1; }
log "2/4 tokenizer"
python -m scripts.tok_train || { log "tokenizer FAILED"; exit 1; }
log "3/4 RL problems"
python -m scripts.prepare_data --rl || log "RL problems FAILED (continuing)"
log "4/4 speed test: d12 baseline settings, 40 steps"
python -m scripts.base_train --depth=12 --max-seq-len=1024 --window-pattern=L --mixture=configs/mixtures/baseline.json \
    --num-iterations=40 --device-batch-size=32 --model-tag=bench_d12 || log "speed test FAILED"
rm -rf "$NANOCHAT_BASE_DIR/base_checkpoints/bench_d12"
log "disk: $(du -sh "$NANOCHAT_BASE_DIR" | cut -f1) in the team folder, $(du -sh /scratch/"$USER"/nanochat_raw | cut -f1) of raw downloads on scratch"
log "tokenizer checksum: $(cat "$NANOCHAT_BASE_DIR"/tokenizer/* 2>/dev/null | md5sum | cut -d' ' -f1)"
log "done"
