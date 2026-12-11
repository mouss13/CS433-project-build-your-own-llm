#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: our EXPERIMENT RUNNER. It rebuilds the submitted model from scratch, end to end.
#
#   tokenizer (FineWeb)
#   ->  BASES times:  pretrain a d12 on web text, math pages and Python code (1.02e18 FLOPs, 34.1% of B)
#       ->  LINEAGES times, from that base model:
#             SFT on math and code data, without general chat (7.1e16 FLOPs)     ->  evaluation on the validation suite
#             from that checkpoint, two short second passes at half the learning rate, on short solutions:
#               GSM8K problems of one or two steps (1.3e16)                      ->  evaluation on the validation suite
#               the same, with one-operation TinyGSM programs (1.3e16)           ->  evaluation on the validation suite
#       ->  the average of the weights of the 2 x LINEAGES second-pass checkpoints (no training)  ->  evaluation
#   ->  the checkpoint with the best validation score is packaged as the submission
#
# Why this pretraining mixture: after the first SFT pass, the two d12 we pretrained on it score above each of the
# four d12 we pretrained on web text alone (experiments/B6_C5_round7/).
# Why two pretraining runs: training on GPUs is not deterministic, so two runs of the same pretraining command give
# two different models, and the best checkpoint of one can score several points above the best of the other
# (experiments/C2_rehearsal/, experiments/C3_rehearsal2/).
# Why MetaMathQA without its backward questions (source metamathqa_fwd, my_filters.py:metamath_forward): a third of
# MetaMathQA asks for "the value of unknown variable x", and half of these answers open with "To solve this problem,
# we need to determine the value of x". After a first pass on all of MetaMathQA, 150 of the 200 arithmetic answers
# copy it.
# Why these second passes: at the default learning rate the second pass raises the score on some pretraining runs and
# lowers it on others; at half of it the gain is steadier (experiments/B6_C5_round7/). The GSM8K solutions of the
# second pass teach the calculator on bare arithmetic. The evaluation holds the easy part of each task: one
# calculation, problems of at most two steps, programs with one operation. Two thirds of the GSM8K solutions have
# three steps or more, and a model trained on all of them goes on after the step that answers the question: a third
# of its arithmetic answers are wrong although the first calculator call returned the reference. The second passes
# read the GSM8K problems with one or two calculator calls (source gsm8k_short, my_filters.py:gsm8k_short); one of
# them also reads TinyGSM programs with one operation (tinygsm_one, my_filters.py:tinygsm_one_step). On the 16
# first-pass checkpoints of four pretrained models, they score 2.4 and 1.3 points above the pass with every GSM8K
# problem, which this script ran before (experiments/F3_F6_round9/, round 9 of experiments/PLAN.md).
# Why several lineages: two runs of the same SFT command differ by a few points (standard deviation 2.3 over five
# runs, experiments/A_sft_sweep/). The validation suite may be used to select a checkpoint (README §4.3 and §8).
# Why the weight average: the lineages of a base model start from the same weights, and on six pretrained d12 the
# uniform average of their eight second-pass checkpoints scored 2.2 points above the mean of the eight, above it on
# all six (experiments/F3_F8_round11/, round 11 of experiments/PLAN.md). On the longer d12 and the d14 of the same
# round it was 1.09 below that mean and level with it: one more candidate, not a sure gain. Averaging trains nothing;
# the ledger of the average holds the stages of every checkpoint averaged, each once (scripts/soup.py), so its
# C_total counts the pretraining and every SFT run that went into it.
#
# Compute: the budget counts the lineage of the submitted checkpoint. Its ledger holds 36.4% of B if it comes from a
# first pass, 36.9% from a second pass and 47.0% from the average (with the default LINEAGES). The whole script trains
# BASES x (34.1% + LINEAGES x 3.2%) of B: 93.9% with the defaults, so everything it trains fits in B as well.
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
TAG="${TAG:-d12_final}"                  # base checkpoints: ${TAG}_b<b>; SFT checkpoints: ${TAG}_b<b>_sft<i>, ..._sft<i>_s,
                                         # ..._sft<i>_st and the average ${TAG}_b<b>_soup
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
# files (10 files). SFT: GSM8K-train (and, as `gsm8k_short`, its problems with one or two calculator calls), MBPP
# (non-test splits), TinyGSM (its first 21K problems as `tinygsm`, all 679K as `tinygsm_all`, its 120K programs with
# one operation as `tinygsm_one`), MetaMathQA without its backward questions (`metamathqa_fwd`) and Magicoder.
# No general chat.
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
    # learning rate (--init-lr-frac=0.4; the default is 0.8), on short solutions:
    #   s    the GSM8K problems with one or two calculator calls 35 times (as many rows as 12 passes over GSM8K),
    #        MBPP 8 times and the first 21K problems of TinyGSM once. About 34 steps.
    #   st   the same, with the first 17.5% of the TinyGSM programs that have one operation (21K programs) in the
    #        place of the first 21K problems of TinyGSM. About 32 steps.
    # After the first pass the model calls the calculator in a quarter of its answers to bare arithmetic questions.
    # The GSM8K solutions of the second pass bring the calls back, and the short ones have the length that the
    # evaluation asks for.
    # The three checkpoints of the lineage are evaluated, and the selection below keeps the best of all.
    for PASS in s st; do
      if [ "$PASS" = s ]; then MIXTURE="gsm8k_short:35,mbpp:8,tinygsm:1"; else MIXTURE="gsm8k_short:35,mbpp:8,tinygsm_one:0.175"; fi
      SECOND="${FIRST}_$PASS"
      $LAUNCH scripts.chat_sft $SEP --source=sft --model-tag="$FIRST" --load-optimizer=0 --output-tag="$SECOND" \
          --mixture="$MIXTURE" --init-lr-frac=0.4 \
          --val-every=-1 --run="$WANDB_RUN"
      $LAUNCH scripts.evaluate $SEP --model "sft:$SECOND" --output "$OUT/${NAME}_$PASS.json" --save-outputs "$OUT/${NAME}_$PASS.outputs.jsonl"
      RESULTS+=("$OUT/${NAME}_$PASS.json")
      rm -f "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$SECOND"/optim_*
    done
    # the optimizer states are not read again (1.2 GB per checkpoint)
    rm -f "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$FIRST"/optim_*
  done

  # ---------------------------------------------------------------------------
  # Step 5b: the uniform average of the weights of the 2 x LINEAGES second-pass checkpoints of this base model.
  SOUP="${BASE}_soup"; COMPONENTS=()
  for i in $(seq 1 "$LINEAGES"); do COMPONENTS+=("sft:${BASE}_sft${i}_s" "sft:${BASE}_sft${i}_st"); done
  python -m scripts.soup --models "${COMPONENTS[@]}" --output-tag "$SOUP"
  $LAUNCH scripts.evaluate $SEP --model "sft:$SOUP" --output "$OUT/b${b}_soup.json" --save-outputs "$OUT/b${b}_soup.outputs.jsonl"
  RESULTS+=("$OUT/b${b}_soup.json")
done

# -----------------------------------------------------------------------------
# Step 6: checkpoint selection on the validation suite: the best final score among the (3 x LINEAGES + 1) x BASES
# checkpoints
BEST=$(python -m scripts.select_checkpoint "${RESULTS[@]}" --summary "$OUT/selection.json")
echo "Selected checkpoint: $BEST"

# Step 7: packaging, then the evaluation the graders run (one GPU, default settings)
python -m scripts.make_submission --model "$BEST" --runner runs/experiment.sh \
    --data-card configs/data/experiment_card.json --out "$SUBMISSION"
python -m scripts.evaluate --submission "$SUBMISSION" --output "$OUT/submission.json"
