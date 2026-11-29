#!/bin/bash
# =============================================================================
# Phase A of experiments/PLAN.md: SFT mixture ablations on ONE base checkpoint.
# Each variant: chat_sft -> official evaluation (outputs saved) -> error analysis.
# Meant for the course cluster. Log every run in experiments/LOG.md (its FLOPs are in its ledger).
#
#   BASE_TAG=d12_baseline bash runs/sft_sweep.sh          # every variant
#   ONLY="A10 A11 A12" bash runs/sft_sweep.sh             # some of them, by id or by name
#   NPROC=4 bash runs/sft_sweep.sh                        # 4 GPUs on one node
#
# Needs the base checkpoint $BASE_TAG and the SFT sources of configs/data/team.json, built
# (python -m scripts.prepare_data --config configs/data/team.json).
# Optimizer states of the SFT checkpoints are deleted (1.2 GB each); set KEEP_OPTIM=1 to keep them.
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
BASE_TAG="${BASE_TAG:-d12_baseline}"
ONLY="${ONLY:-}"
WANDB_RUN="${WANDB_RUN:-dummy}"
OUT="results/sft_sweep_${BASE_TAG}"
mkdir -p "$OUT"
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# id | name | SFT mixture | hypothesis | (optional) name of an earlier variant to continue from: a second SFT pass
#    | (optional) extra arguments for scripts/chat_sft.py
# Round 1 (A1-A8): A3 is the reference that A4-A7 each change in exactly one way.
# Round 2 (A10-A12): built on A8, the best of round 1, to bring back calculator use on bare arithmetic.
# Round 3 (A13-A16): built on A10, the best of round 2. A13 and A14 raise the TinyGSM share. A15 and A16 repeat
#    the calculator pass of A12 on A10, at the default learning rate and at a quarter of it.
# Round 4 (A19-A24): A19 and A20 run the calculator pass at learning rates between A16 and A15. A21-A24 are
#    repeats that measure the run-to-run noise: A10 again (A21), the passes of A15 and A16 on that repeat
#    (A22, A23), and the pass of A15 again on the first A10 checkpoint (A24).
# Round 5 (A25-A30): three more repeats of the recipe of A15: the SFT of A10 (A25, A27, A29), each followed by
#    the calculator pass (A26, A28, A30). Run on d12_baseline and on d12_web_math_code (BASE_TAG), to compare
#    the two base models on several runs each.
# Round 6 (A31-A40): two variants of the calculator pass on every first-pass checkpoint (r1 = A10, r2 = A21,
#    r3 = A25, r4 = A27, r5 = A29). Each changes one thing in the pass of A15: A31-A35 double its length at
#    the same proportions, A36-A40 keep its 21 steps and raise the share of GSM8K rows from 54% to 75%. Each
#    is compared with the pass of A15 on the same checkpoint. d12_web_math_code has no r2: leave out A32, A37.
VARIANTS=(
  "A1|base_rerun|gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1|the baseline mixture again: run-to-run noise"
  "A2|no_chat|gsm8k:4,mbpp:8,tinygsm:1|general chat does not help the math and code scores"
  "A3|less_chat|gsm8k:4,mbpp:8,tinygsm:1,smoltalk:0.25|a quarter of the chat is enough to keep the answer format"
  "A4|gsm8k_x8|gsm8k:8,mbpp:8,tinygsm:1,smoltalk:0.25|more calculator-annotated problems spread calculator use to bare arithmetic"
  "A5|metamath|gsm8k:4,mbpp:8,tinygsm:1,smoltalk:0.25,metamathqa:1|more math reasoning data lifts gsm8k_easy"
  "A6|tinygsm_more|gsm8k:4,mbpp:8,tinygsm_all:0.15,smoltalk:0.25|five times more python_math-style data lifts python_math"
  "A7|magicoder|gsm8k:4,mbpp:8,tinygsm:1,smoltalk:0.25,magicoder:1|general Python instruction data lifts mbpp_easy"
  "A8|math_code_all|gsm8k:8,mbpp:8,tinygsm_all:0.15,smoltalk:0.25,metamathqa:1,magicoder:1|the gains of A4-A7 add up"
  "A10|all_no_chat|gsm8k:8,mbpp:8,tinygsm_all:0.15,metamathqa:1,magicoder:1|A8 without chat: the calculator comes back on bare arithmetic"
  "A11|all_gsm8k_x16|gsm8k:16,mbpp:8,tinygsm_all:0.15,smoltalk:0.25,metamathqa:1,magicoder:1|more calculator-annotated GSM8K offsets the calculator-free style of MetaMathQA"
  "A12|all_then_calc|gsm8k:4,mbpp:8,tinygsm:1|a short calculator-heavy pass after A8 adds the arithmetic of A2 to the scores of A8|math_code_all"
  "A13|nochat_tinygsm30|gsm8k:8,mbpp:8,tinygsm_all:0.3,metamathqa:1,magicoder:1|twice the TinyGSM share of A10 lifts python_math further"
  "A14|nochat_tinygsm50|gsm8k:8,mbpp:8,tinygsm_all:0.5,metamathqa:1,magicoder:1|the gain continues at more than three times the share"
  "A15|nochat_then_calc|gsm8k:4,mbpp:8,tinygsm:1|the calculator pass of A12 has the same effect on A10|all_no_chat"
  "A16|nochat_then_calc_lowlr|gsm8k:4,mbpp:8,tinygsm:1|at a quarter of the learning rate the calculator comes back and python_math holds|all_no_chat|--init-lr-frac=0.2"
  "A19|nochat_then_calc_lr04|gsm8k:4,mbpp:8,tinygsm:1|a learning rate between A16 and A15 brings the calculator back and keeps more of python_math|all_no_chat|--init-lr-frac=0.4"
  "A20|nochat_then_calc_lr06|gsm8k:4,mbpp:8,tinygsm:1|same, closer to A15|all_no_chat|--init-lr-frac=0.6"
  "A21|all_no_chat_r2|gsm8k:8,mbpp:8,tinygsm_all:0.15,metamathqa:1,magicoder:1|repeat of A10: run-to-run noise of the first pass"
  "A22|nochat_then_calc_r2|gsm8k:4,mbpp:8,tinygsm:1|repeat of A15 on the repeat of A10: noise of the whole recipe|all_no_chat_r2"
  "A23|nochat_then_calc_lowlr_r2|gsm8k:4,mbpp:8,tinygsm:1|repeat of A16 on the repeat of A10|all_no_chat_r2|--init-lr-frac=0.2"
  "A24|nochat_then_calc_r3|gsm8k:4,mbpp:8,tinygsm:1|repeat of A15 on the same A10 checkpoint: noise of the pass alone|all_no_chat"
  "A25|all_no_chat_r3|gsm8k:8,mbpp:8,tinygsm_all:0.15,metamathqa:1,magicoder:1|repeat of A10: one more first pass on this base model"
  "A26|r3_then_calc|gsm8k:4,mbpp:8,tinygsm:1|the pass of A15 on A25: one more run of the whole recipe|all_no_chat_r3"
  "A27|all_no_chat_r4|gsm8k:8,mbpp:8,tinygsm_all:0.15,metamathqa:1,magicoder:1|repeat of A10: one more first pass on this base model"
  "A28|r4_then_calc|gsm8k:4,mbpp:8,tinygsm:1|the pass of A15 on A27: one more run of the whole recipe|all_no_chat_r4"
  "A29|all_no_chat_r5|gsm8k:8,mbpp:8,tinygsm_all:0.15,metamathqa:1,magicoder:1|repeat of A10: one more first pass on this base model"
  "A30|r5_then_calc|gsm8k:4,mbpp:8,tinygsm:1|the pass of A15 on A29: one more run of the whole recipe|all_no_chat_r5"
  "A31|r1_then_long|gsm8k:8,mbpp:16,tinygsm:2|the pass of A15 at twice the length: more calculator use on bare arithmetic|all_no_chat"
  "A32|r2_then_long|gsm8k:8,mbpp:16,tinygsm:2|the pass of A15 at twice the length: more calculator use on bare arithmetic|all_no_chat_r2"
  "A33|r3_then_long|gsm8k:8,mbpp:16,tinygsm:2|the pass of A15 at twice the length: more calculator use on bare arithmetic|all_no_chat_r3"
  "A34|r4_then_long|gsm8k:8,mbpp:16,tinygsm:2|the pass of A15 at twice the length: more calculator use on bare arithmetic|all_no_chat_r4"
  "A35|r5_then_long|gsm8k:8,mbpp:16,tinygsm:2|the pass of A15 at twice the length: more calculator use on bare arithmetic|all_no_chat_r5"
  "A36|r1_then_gsm|gsm8k:6,mbpp:8,tinygsm:0.5|the pass of A15 at the same length with 75% of GSM8K rows: more calculator use on bare arithmetic|all_no_chat|--num-iterations=21"
  "A37|r2_then_gsm|gsm8k:6,mbpp:8,tinygsm:0.5|the pass of A15 at the same length with 75% of GSM8K rows: more calculator use on bare arithmetic|all_no_chat_r2|--num-iterations=21"
  "A38|r3_then_gsm|gsm8k:6,mbpp:8,tinygsm:0.5|the pass of A15 at the same length with 75% of GSM8K rows: more calculator use on bare arithmetic|all_no_chat_r3|--num-iterations=21"
  "A39|r4_then_gsm|gsm8k:6,mbpp:8,tinygsm:0.5|the pass of A15 at the same length with 75% of GSM8K rows: more calculator use on bare arithmetic|all_no_chat_r4|--num-iterations=21"
  "A40|r5_then_gsm|gsm8k:6,mbpp:8,tinygsm:0.5|the pass of A15 at the same length with 75% of GSM8K rows: more calculator use on bare arithmetic|all_no_chat_r5|--num-iterations=21"
)

for v in "${VARIANTS[@]}"; do
  IFS='|' read -r id name mixture hypothesis from extra <<< "$v"
  if [ -n "$ONLY" ] && [[ " $ONLY " != *" $id "* && " $ONLY " != *" $name "* ]]; then continue; fi
  tag="${BASE_TAG}_${name}"
  if [ -n "${from:-}" ]; then
    SRC="--source=sft --model-tag=${BASE_TAG}_${from} --load-optimizer=0"   # second pass, fresh optimizer
  else
    SRC="--source=base --model-tag=$BASE_TAG"
  fi
  echo "=== $id $name${from:+ (after $from)}${extra:+ [$extra]}: $hypothesis"
  $LAUNCH scripts.chat_sft $SEP $SRC --output-tag="$tag" --mixture="$mixture" ${extra:-} \
      --val-every=-1 --run="$WANDB_RUN" 2>&1 | tee "$OUT/$id-$name.sft.log"
  $LAUNCH scripts.evaluate $SEP --model "sft:$tag" --output "$OUT/$id-$name.json" \
      --save-outputs "$OUT/$id-$name.outputs.jsonl" 2>&1 | tee "$OUT/$id-$name.eval.log"
  python -m analysis.error_analysis --model "sft:$tag" --outputs "$OUT/$id-$name.outputs.jsonl" \
      --summary "$OUT/$id-$name.analysis.json" > "$OUT/$id-$name.analysis.txt" 2>&1 \
      || echo "error analysis failed, see $OUT/$id-$name.analysis.txt"
  [ -n "${KEEP_OPTIM:-}" ] || rm -f "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag"/optim_*
done

python -m analysis.summarize_results "$OUT"
