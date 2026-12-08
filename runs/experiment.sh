#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: our EXPERIMENT RUNNER. It rebuilds the submitted model from scratch, end to end.
#
#   tokenizer (FineWeb)
#   ->  BASES times:  pretrain a d12 on web text, math pages and Python code (1.02e18 FLOPs, 34.1% of B)
#       ->  LINEAGES times, from that base model:
#             SFT on math and code data, without general chat (7.1e16 FLOPs)     ->  evaluation on the validation suite
#             from that checkpoint, two short second passes at half the learning rate that bring back the calculator:
#               12 passes over GSM8K (1.7e16)                                    ->  evaluation on the validation suite
#               16 passes over GSM8K (2.1e16)                                    ->  evaluation on the validation suite
#   ->  the checkpoint with the best validation score is packaged as the submission
#
# Why this pretraining mixture: after the first SFT pass, the two d12 we pretrained on it score above each of the
# four d12 we pretrained on web text alone (experiments/B6_C5_round7/).
# Why two pretraining runs: training on GPUs is not deterministic, so two runs of the same pretraining command give
# two different models, and the best checkpoint of one can score several points above the best of the other
# (experiments/C2_rehearsal/, experiments/C3_rehearsal2/).
# Why MetaMathQA without its backward questions (source metamathqa_fwd, my_filters.py:metamath_forward): a third of
# MetaMathQA asks for "the value of unknown variable x", and every answer opens with "To solve this problem, we need
# to determine the value of x". After a first pass on all of MetaMathQA, 150 of the 200 arithmetic answers copy it.
# Why these second passes: at the default learning rate the second pass raises the score on some pretraining runs and
# lowers it on others; at half of it the gain is steadier (experiments/B6_C5_round7/). More GSM8K in the second pass
# teaches the calculator on bare arithmetic. After the filtered first pass, on one local base (runs on one RTX 6000,
# not in experiments/), the half-LR pass scored on average 25.5 with gsm8k:4 (2 first passes), 28.9 with gsm8k:8,
# 30.5 with gsm8k:12 and 29.2 with gsm8k:16 (4 first passes each); the previous settings (full MetaMathQA, gsm8k:4)
# scored 22.4, and full MetaMathQA with gsm8k:8, 12 or 16 scored 24.4 to 26.2.
# Why several lineages: two runs of the same SFT command differ by a few points (standard deviation 2.3 over five
# runs, experiments/A_sft_sweep/). The validation suite may be used to select a checkpoint (README §4.3 and §8).
#
# Compute: the budget counts the lineage of the submitted checkpoint. Its ledger holds 36.4% of B if it comes from a
# first pass, 37.0% from the gsm8k:12 pass and 37.1% from the gsm8k:16 pass. The whole script trains
# BASES x (34.1% + LINEAGES x 3.6%) of B: 97.0% with the defaults, so everything it trains fits in B as well.
# On 4 L40S: one pretraining 41 min, one lineage about 10 min, about 2 h 45 min in all.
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
TAG="${TAG:-d12_final}"                  # base checkpoints: ${TAG}_b<b>; SFT checkpoints: ${TAG}_b<b>_sft<i>, ..._sft<i>_g12 and ..._sft<i>_g16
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
# Pretraining: FineWeb web text (4 files, as the baseline), FineMath math pages (16 files) and CodeParrot Python
# files (10 files). SFT: GSM8K-train, MBPP (non-test splits), TinyGSM (its first 21K problems as `tinygsm`, all 679K
# as `tinygsm_all`), MetaMathQA without its backward questions (`metamathqa_fwd`) and Magicoder. No general chat.
python -m scripts.prepare_data --config configs/data/experiment.json
# The built data must be the data of our experiments: two builds of a source should have the same fingerprint. On a
# disk with large blocks the standard pipeline can read a stale document back from its temporary file: on the
# scratch disk of our cluster, one CodeParrot document of 470,278 holds text of another one (scripts/check_data.py
# tells how). The check compares every source with the record of our builds. A source that has the same counts and
# another fingerprint is built again by the standard pipeline in a temporary folder on the local disk.
python -m scripts.check_data --config configs/data/experiment.json --expected configs/data/experiment_fingerprints.json

# Step 2: tokenizer (fixed, the same for every team: it is trained on FineWeb alone)
python -m scripts.tok_train

RESULTS=()
for b in $(seq 1 "$BASES"); do
  BASE="${TAG}_b$b"

  # ---------------------------------------------------------------------------
  # Step 3: pretraining, with the settings of the baseline: d12 (110M scaling params), context 1024, 12 tokens/param.
  # Only the data changes: half of the tokens are web text, 30% math pages and 20% Python code
  # (configs/mixtures/web_math_code.json). No source is read twice.
  # The seed is fixed in the code: the BASES runs differ only because training on GPUs is not deterministic.
  $LAUNCH scripts.base_train $SEP \
      --depth=12 --max-seq-len=1024 --window-pattern=L \
      --mixture=configs/mixtures/web_math_code.json \
      --num-iterations=2520 \
      --device-batch-size=32 \
      --model-tag="$BASE" --run="$WANDB_RUN"

  # ---------------------------------------------------------------------------
  # Step 4: SFT, LINEAGES times from this base checkpoint, and step 5: evaluation of every checkpoint.
  for i in $(seq 1 "$LINEAGES"); do
    FIRST="${BASE}_sft$i"; NAME="b${b}_sft$i"

    # First pass (A10 of experiments/A_sft_sweep/): 8 passes over GSM8K and MBPP, the first 15% of TinyGSM,
    # MetaMathQA without its backward questions and Magicoder once. 175 steps.
    $LAUNCH scripts.chat_sft $SEP --source=base --model-tag="$BASE" --output-tag="$FIRST" \
        --mixture="gsm8k:8,mbpp:8,tinygsm_all:0.15,metamathqa_fwd:1,magicoder:1" \
        --val-every=-1 --run="$WANDB_RUN"
    $LAUNCH scripts.evaluate $SEP --model "sft:$FIRST" --output "$OUT/$NAME.json" --save-outputs "$OUT/$NAME.outputs.jsonl"
    RESULTS+=("$OUT/$NAME.json")

    # Second pass, run twice from the first-pass checkpoint, each time with a new optimizer, at half the default
    # learning rate (--init-lr-frac=0.4; the default is 0.8): the SFT mixture of the baseline without its chat data,
    # with 12 (`g12`, about 41 steps) or 16 (`g16`, about 51 steps) passes over GSM8K.
    # After the first pass the model calls the calculator on under 10% of bare arithmetic questions. The GSM8K
    # solutions of the second pass bring the calls back; arithmetic rises with their number (on our local runs 27%
    # with gsm8k:4, 43% with gsm8k:12). gsm8k:24 scored lower (one run).
    # The three checkpoints of the lineage are evaluated, and the selection below keeps the best of all.
    for PASS in g12 g16; do
      SECOND="${FIRST}_$PASS"
      $LAUNCH scripts.chat_sft $SEP --source=sft --model-tag="$FIRST" --load-optimizer=0 --output-tag="$SECOND" \
          --mixture="gsm8k:${PASS#g},mbpp:8,tinygsm:1" --init-lr-frac=0.4 \
          --val-every=-1 --run="$WANDB_RUN"
      $LAUNCH scripts.evaluate $SEP --model "sft:$SECOND" --output "$OUT/${NAME}_$PASS.json" --save-outputs "$OUT/${NAME}_$PASS.outputs.jsonl"
      RESULTS+=("$OUT/${NAME}_$PASS.json")
      rm -f "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$SECOND"/optim_*
    done
    # the optimizer states are not read again (1.2 GB per checkpoint)
    rm -f "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$FIRST"/optim_*
  done
done

# -----------------------------------------------------------------------------
# Step 6: checkpoint selection on the validation suite: the best final score among the 3 x BASES x LINEAGES checkpoints
BEST=$(python -m scripts.select_checkpoint "${RESULTS[@]}" --summary "$OUT/selection.json")
echo "Selected checkpoint: $BEST"

# Step 7: packaging, then the evaluation the graders run (one GPU, default settings)
python -m scripts.make_submission --model "$BEST" --runner runs/experiment.sh \
    --data-card configs/data/experiment_card.json --out "$SUBMISSION"
python -m scripts.evaluate --submission "$SUBMISSION" --output "$OUT/submission.json"
