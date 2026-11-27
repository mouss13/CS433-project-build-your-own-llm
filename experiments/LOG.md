# Experiment log

One row per run, exploratory runs included. The report must give the total exploration compute and the decision
procedure (PDF §5). FLOPs come from the checkpoint ledger printed by `scripts/evaluate.py`, or use
`python -m analysis.summarize_results <dir>`.

**Scores:** accuracy in % on the validation suite, with n = 200 / 147 / 200 / 91 problems. One problem moves the
final score by 0.13 to 0.27 points.

| ID | Date | Where | What changed (hypothesis) | Arith | GSM8K | PyMath | MBPP | Final | C_total (of B) | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| E0 | 2026-11-22 | RTX 3060 Ti, local | Baseline reproduction with `runs/baseline.sh` settings (device batch 4) | 0.5 | 2.7 | 16.0 | 2.2 | 5.35 | 1.057e18 (35.2%) | Final SFT step 85. Best step 75 scored 6.05. README runs: 8.87 and 5.95. [Details](E0_baseline_local/) |
| E1 | 2026-11-27 | Kuma, 1 L40S | Cluster setup: data build, tokenizer, RL problems, and a 40-step speed test of the d12 baseline | – | – | – | – | – | 1.623e16 (0.5%) | 157K tokens/s, 3.33 s per step. Tokenizer and data fingerprints identical to E0. [Details](E1_cluster_setup/) |

**Exploration compute so far:** 1.073e18 FLOPs (E0 + E1).

**Conventions:**
- IDs follow [`PLAN.md`](PLAN.md): A* for post-training, B* for pretraining mixtures, C* for final-run candidates,
  and E* for anything else.
- Put the evaluation summaries, outputs and error analysis of a run in `experiments/<ID>_<name>/`.
- Do not commit checkpoints.
