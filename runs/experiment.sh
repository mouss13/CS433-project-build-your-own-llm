#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: our EXPERIMENT RUNNER. It rebuilds the submitted model from scratch, end to end.
#
#   tokenizer (FineWeb)
#   ->  BASES times:  pretrain a d12 on FineWeb, as the baseline (1.02e18 FLOPs, 34.1% of B)
#       ->  LINEAGES times, from that base model:
#             SFT on math and code data, without general chat (9.1e16 FLOPs)     ->  evaluation on the validation suite
#             a short second SFT pass that brings back the calculator (8.5e15)   ->  evaluation on the validation suite
#   ->  the checkpoint with the best validation score is packaged as the submission
#
# Why two pretraining runs: training on GPUs is not deterministic, so two runs of the same pretraining command give
# two different models. On the two we had, the best checkpoint of one scored 6 points above the best of the other:
# the second SFT pass raises the score on one and lowers it on the other (experiments/C2_rehearsal/).
# Why several lineages: two runs of the same SFT command differ by a few points (standard deviation 2.3 over five
# runs, experiments/A_sft_sweep/). The validation suite may be used to select a checkpoint (README §4.3 and §8).
#
# Compute: the budget counts the lineage of the submitted checkpoint. Its ledger holds 37.1% of B if it comes from a
# first pass and 37.4% if it comes from a second pass. The whole script trains BASES x (34.1% + LINEAGES x 3.3%) of
# B: 94.7% with the defaults, so everything it trains fits in B as well.
# On 4 L40S: one pretraining 41 min, one lineage under 10 min, about 2.5 hours in all.
#
#   bash runs/experiment.sh                       # 1 GPU
#   NPROC=4 bash runs/experiment.sh               # 4 GPUs on one node
#   BASES=1 LINEAGES=1 bash runs/experiment.sh    # one pretraining run and one SFT lineage
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d12_final}"                  # base checkpoints: ${TAG}_b<b>; SFT checkpoints: ${TAG}_b<b>_sft<i> and ..._sft<i>_calc
BASES="${BASES:-2}"                      # pretraining runs of the same command
LINEAGES="${LINEAGES:-4}"                # SFT lineages trained from each base checkpoint
OUT="${OUT:-results/experiment}"         # evaluation results and the record of the selection
SUBMISSION="${SUBMISSION:-submission}"   # the packaged submission
mkdir -p "$NANOCHAT_BASE_DIR" "$OUT"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
set +u; source .venv/bin/activate; set -u

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# -----------------------------------------------------------------------------
# Step 1: data, built with the standard pipeline, see configs/data/experiment.json.
# Pretraining: FineWeb web text, 4 files, as the baseline. SFT: GSM8K-train, MBPP (non-test splits), TinyGSM (its
# first 21K problems as `tinygsm`, all 679K as `tinygsm_all`), MetaMathQA and Magicoder. No general chat.
python -m scripts.prepare_data --config configs/data/experiment.json

# Step 2: tokenizer (fixed, the same for every team)
python -m scripts.tok_train

RESULTS=()
for b in $(seq 1 "$BASES"); do
  BASE="${TAG}_b$b"

  # ---------------------------------------------------------------------------
  # Step 3: pretraining, with the command of the baseline: d12 (110M scaling params), context 1024, 12 tokens/param.
  # The seed is fixed in the code: the BASES runs differ only because training on GPUs is not deterministic.
  $LAUNCH scripts.base_train $SEP \
      --depth=12 --max-seq-len=1024 --window-pattern=L \
      --mixture=configs/mixtures/baseline.json \
      --num-iterations=2520 \
      --device-batch-size=32 \
      --model-tag="$BASE" --run="$WANDB_RUN"

  # ---------------------------------------------------------------------------
  # Step 4: SFT, LINEAGES times from this base checkpoint, and step 5: evaluation of every checkpoint.
  for i in $(seq 1 "$LINEAGES"); do
    FIRST="${BASE}_sft$i"; SECOND="${FIRST}_calc"; NAME="b${b}_sft$i"

    # First pass (A10 of experiments/A_sft_sweep/): 8 passes over GSM8K and MBPP, the first 15% of TinyGSM,
    # MetaMathQA and Magicoder once. 224 steps.
    $LAUNCH scripts.chat_sft $SEP --source=base --model-tag="$BASE" --output-tag="$FIRST" \
        --mixture="gsm8k:8,mbpp:8,tinygsm_all:0.15,metamathqa:1,magicoder:1" \
        --val-every=-1 --run="$WANDB_RUN"
    $LAUNCH scripts.evaluate $SEP --model "sft:$FIRST" --output "$OUT/$NAME.json" --save-outputs "$OUT/$NAME.outputs.jsonl"

    # Second pass (A15): 21 steps on the SFT mixture of the baseline without its chat data, with a new optimizer.
    # After the first pass the model calls the calculator on under 10% of bare arithmetic questions. This pass
    # brings the calls back on some base models, at the price of some python_math and GSM8K; on others it lowers
    # the score. Both checkpoints are evaluated, and the selection below keeps the better one.
    $LAUNCH scripts.chat_sft $SEP --source=sft --model-tag="$FIRST" --load-optimizer=0 --output-tag="$SECOND" \
        --mixture="gsm8k:4,mbpp:8,tinygsm:1" \
        --val-every=-1 --run="$WANDB_RUN"
    $LAUNCH scripts.evaluate $SEP --model "sft:$SECOND" --output "$OUT/${NAME}_calc.json" --save-outputs "$OUT/${NAME}_calc.outputs.jsonl"

    RESULTS+=("$OUT/$NAME.json" "$OUT/${NAME}_calc.json")
    # the optimizer states are not read again (1.2 GB per checkpoint)
    rm -f "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$FIRST"/optim_* "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$SECOND"/optim_*
  done
done

# -----------------------------------------------------------------------------
# Step 6: checkpoint selection on the validation suite: the best final score among the 2 x BASES x LINEAGES checkpoints
BEST=$(python -m scripts.select_checkpoint "${RESULTS[@]}" --summary "$OUT/selection.json")
echo "Selected checkpoint: $BEST"

# Step 7: packaging, then the evaluation the graders run (one GPU, default settings)
python -m scripts.make_submission --model "$BEST" --runner runs/experiment.sh \
    --data-card configs/data/experiment_card.json --out "$SUBMISSION"
python -m scripts.evaluate --submission "$SUBMISSION" --output "$OUT/submission.json"
