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
| E2 | 2026-11-28 | Kuma, 4 L40S | Baseline rebuilt on the cluster with `runs/baseline.sh` | 3.5 | 4.1 | 22.5 | 0.0 | 7.52 | 1.056e+18 (35.2%) | Pretraining 41 min, best validation bpb 1.007. Base model of every A run. [Details](E2_cluster_baseline/) |
| A1 | 2026-11-28 | Kuma, 4 L40S | The baseline SFT mixture again on E2's base (run-to-run noise) | 1.0 | 4.8 | 20.0 | 0.0 | 6.44 | 1.056e+18 (35.2%) | 84 SFT steps. Calculator on 2.5% of arithmetic questions. [Details](A_sft_sweep/) |
| A2 | 2026-11-28 | Kuma, 4 L40S | No SmolTalk: gsm8k:4, mbpp:8, tinygsm:1 | 19.5 | 1.4 | 2.5 | 0.0 | 5.84 | 1.031e+18 (34.4%) | 21 SFT steps. Calculator on 65% of arithmetic questions; python_math collapses. [Details](A_sft_sweep/) |
| A3 | 2026-11-28 | Kuma, 4 L40S | A quarter of SmolTalk: A2 + smoltalk:0.25 (reference for A4-A7) | 6.5 | 2.7 | 8.0 | 0.0 | 4.31 | 1.037e+18 (34.6%) | 37 SFT steps. Calculator on 34.5% of arithmetic questions. [Details](A_sft_sweep/) |
| A4 | 2026-11-28 | Kuma, 4 L40S | A3 with gsm8k:8 (more calculator-annotated problems) | 3.5 | 4.8 | 5.0 | 0.0 | 3.32 | 1.041e+18 (34.7%) | 47 SFT steps. [Details](A_sft_sweep/) |
| A5 | 2026-11-28 | Kuma, 4 L40S | A3 + metamathqa:1 (more math reasoning data) | 2.5 | 14.3 | 29.0 | 1.1 | 11.72 | 1.080e+18 (36.0%) | 141 SFT steps. Calculator on only 11% of GSM8K problems. [Details](A_sft_sweep/) |
| A6 | 2026-11-28 | Kuma, 4 L40S | A3 with tinygsm_all:0.15 instead of tinygsm (5x more python_math-style data) | 4.0 | 4.8 | 31.5 | 0.0 | 10.07 | 1.053e+18 (35.1%) | 75 SFT steps. [Details](A_sft_sweep/) |
| A7 | 2026-11-28 | Kuma, 4 L40S | A3 + magicoder:1 (general Python instruction data) | 3.0 | 6.8 | 23.0 | 1.1 | 8.48 | 1.058e+18 (35.3%) | 87 SFT steps. [Details](A_sft_sweep/) |
| A8 | 2026-11-28 | Kuma, 4 L40S | A4 + A5 + A6 + A7 together | 3.0 | 16.3 | 44.5 | 3.3 | 16.78 | 1.119e+18 (37.3%) | 239 SFT steps. Best of round 1. Calculator on only 5% of GSM8K problems. [Details](A_sft_sweep/) |
| A9 | 2026-11-28 | Kuma, 4 L40S | The fixed RL stage on A8: 1e7 math + 1e7 code tokens (`runs/rl_test.sh`) | 8.5 | 15.0 | 38.5 | 0.0 | 15.49 | 1.146e+18 (38.2%) | 494 RL steps, 62 min. Below A8 (16.78): the training reward falls after step 100, and MBPP programs stop being valid Python. On one GPU, step 100 scored 17.82 against 17.10 for A8. [Details](A9_rl_test/) |
| A10 | 2026-11-28 | Kuma, 4 L40S | A8 without SmolTalk | 5.5 | 21.8 | 58.0 | 2.2 | 21.87 | 1.113e+18 (37.1%) | 224 SFT steps. Best so far. Arithmetic answers loop 18% of the time, against 67.5% for A8. [Details](A_sft_sweep/) |
| A11 | 2026-11-28 | Kuma, 4 L40S | A8 with gsm8k:16 (twice the GSM8K epochs) | 3.5 | 18.4 | 45.5 | 0.0 | 16.84 | 1.127e+18 (37.6%) | 259 SFT steps. Same score as A8; the calculator stays off. [Details](A_sft_sweep/) |
| A12 | 2026-11-28 | Kuma, 4 L40S | A second SFT pass on A8 with the A2 mixture (new optimizer) | 12.0 | 17.0 | 27.5 | 2.2 | 14.68 | 1.128e+18 (37.6%) | 239 + 21 SFT steps. Calculator back on 52% of arithmetic questions, but python_math falls to 27.5%. [Details](A_sft_sweep/) |
| A13 | 2026-11-28 | Kuma, 4 L40S | A10 with tinygsm_all:0.3 (twice the TinyGSM share) | 5.0 | 19.0 | 54.0 | 2.2 | 20.06 | 1.133e+18 (37.8%) | 272 SFT steps. No gain over A10: python_math 54.0% against 58.0%. [Details](A_sft_sweep/) |
| A14 | 2026-11-28 | Kuma, 4 L40S | A10 with tinygsm_all:0.5 | 4.5 | 23.8 | 53.0 | 1.1 | 20.60 | 1.159e+18 (38.6%) | 337 SFT steps. No gain over A10 either. [Details](A_sft_sweep/) |
| A15 | 2026-11-28 | Kuma, 4 L40S | A second SFT pass on A10 with the A2 mixture (new optimizer, default learning rate) | 40.5 | 16.3 | 46.0 | 2.2 | 26.26 | 1.122e+18 (37.4%) | 224 + 21 SFT steps. Best so far. Calculator on 93% of arithmetic questions, and arithmetic at 40.5%; python_math loses 12 points and GSM8K 5.5. [Details](A_sft_sweep/) |
| A16 | 2026-11-28 | Kuma, 4 L40S | A15 with `--init-lr-frac=0.2` (a quarter of the learning rate) | 14.0 | 23.8 | 54.5 | 5.5 | 24.45 | 1.122e+18 (37.4%) | 224 + 21 SFT steps. Calculator on 24.5% of arithmetic questions; python_math and GSM8K hold. [Details](A_sft_sweep/) |
| A17 | 2026-11-28 | Kuma, 4 L40S | The fixed RL stage on A10: 2e6 math + 2e6 code tokens (`runs/rl_test.sh`) | 6.0 | 23.1 | 54.5 | 1.1 | 21.18 | 1.118e+18 (37.3%) | 81 RL steps. No gain over A10 (21.87); the training reward stays flat. [Details](A17_rl_on_A10/) |
| A18 | 2026-11-28 | Kuma, 4 L40S | The fixed RL stage on A10: 2e6 math tokens, no code | 6.0 | 20.4 | 53.5 | 1.1 | 20.25 | 1.116e+18 (37.2%) | 41 RL steps. No gain over A10. [Details](A17_rl_on_A10/) |
| B1 | 2026-11-28 | Kuma, 4 L40S | d8 proxy pretrained on 100% FineWeb, then the SFT of A10 (`runs/proxy_pretrain.sh`) | 2.5 | 22.4 | 45.5 | 0.0 | 17.61 | 1.874e+17 (6.2%) | 1,920 pretraining steps, 447 SFT steps. SFT validation bpb 0.2534. [Details](B_pretrain_mixtures/) |
| B2 | 2026-11-28 | Kuma, 4 L40S | d8 proxy pretrained on 70% FineWeb, 30% FineMath, then the SFT of A10 (`runs/proxy_pretrain.sh`) | 3.5 | 15.6 | 53.5 | 0.0 | 18.16 | 1.874e+17 (6.2%) | 1,920 pretraining steps, 447 SFT steps. SFT validation bpb 0.2488. [Details](B_pretrain_mixtures/) |
| B3 | 2026-11-28 | Kuma, 4 L40S | d8 proxy pretrained on 80% FineWeb, 20% CodeParrot, then the SFT of A10 (`runs/proxy_pretrain.sh`) | 4.5 | 15.0 | 38.0 | 1.1 | 14.64 | 1.874e+17 (6.2%) | 1,920 pretraining steps, 447 SFT steps. SFT validation bpb 0.2506. [Details](B_pretrain_mixtures/) |
| B4 | 2026-11-28 | Kuma, 4 L40S | d8 proxy pretrained on 50% FineWeb, 30% FineMath, 20% CodeParrot, then the SFT of A10 (`runs/proxy_pretrain.sh`) | 6.0 | 18.4 | 52.0 | 1.1 | 19.37 | 1.874e+17 (6.2%) | 1,920 pretraining steps, 447 SFT steps. SFT validation bpb 0.2454. [Details](B_pretrain_mixtures/) |
| A19 | 2026-11-28 | Kuma, 4 L40S | A15 with `--init-lr-frac=0.4` | 19.0 | 15.0 | 53.5 | 1.1 | 22.14 | 1.122e+18 (37.4%) | 224 + 21 SFT steps. Calculator on 45.0% of arithmetic questions. 0.3 points above A10. [Details](A_sft_sweep/) |
| A20 | 2026-11-28 | Kuma, 4 L40S | A15 with `--init-lr-frac=0.6` | 28.0 | 19.7 | 48.5 | 2.2 | 24.61 | 1.122e+18 (37.4%) | 224 + 21 SFT steps. Calculator on 83.0% of arithmetic questions. [Details](A_sft_sweep/) |
| A21 | 2026-11-28 | Kuma, 4 L40S | Repeat of A10: the same base, mixture, settings and seed, a new SFT run | 7.0 | 15.6 | 51.5 | 2.2 | 19.09 | 1.113e+18 (37.1%) | 224 SFT steps. 2.8 points below A10 with almost the same validation bpb (0.2341 against 0.2339): the run-to-run noise of the first pass. [Details](A_sft_sweep/) |
| A22 | 2026-11-28 | Kuma, 4 L40S | The pass of A15 on A21 | 28.0 | 18.4 | 39.0 | 1.1 | 21.62 | 1.122e+18 (37.4%) | 224 + 21 SFT steps. 4.6 points below A15: the noise of the whole recipe. [Details](A_sft_sweep/) |
| A23 | 2026-11-28 | Kuma, 4 L40S | The pass of A16 (`--init-lr-frac=0.2`) on A21 | 18.0 | 17.7 | 53.0 | 2.2 | 22.72 | 1.122e+18 (37.4%) | 224 + 21 SFT steps. 1.7 points below A16. [Details](A_sft_sweep/) |
| A24 | 2026-11-28 | Kuma, 4 L40S | The pass of A15 again, on the same checkpoint of A10 | 45.0 | 15.0 | 46.0 | 2.2 | 27.04 | 1.122e+18 (37.4%) | 224 + 21 SFT steps. 0.8 points above A15: the noise of the pass alone. Highest score so far. [Details](A_sft_sweep/) |
| B5-A10 | 2026-11-28 | Kuma, 4 L40S | d12 pretrained on 50% FineWeb, 30% FineMath, 20% CodeParrot with the settings of E2 (`runs/confirm_mixture.sh`), then the SFT of A10 | 4.0 | 29.3 | 49.5 | 3.3 | 21.51 | 1.113e+18 (37.1%) | 2,520 pretraining steps, 224 SFT steps. SFT validation bpb 0.2185, against 0.2339 on E2. The score is inside the two runs on E2 (19.09 and 21.87). [Details](B_pretrain_mixtures/) |
| B5-A15 | 2026-11-28 | Kuma, 4 L40S | B5-A10, then the pass of A15 | 24.0 | 14.3 | 45.0 | 5.5 | 22.20 | 1.122e+18 (37.4%) | 224 + 21 SFT steps. At the low end of the three runs on E2 (21.62 to 27.04). Calculator on 70.5% of arithmetic questions. [Details](B_pretrain_mixtures/) |
| B5-A16 | 2026-11-28 | Kuma, 4 L40S | B5-A10, then the pass of A16 (`--init-lr-frac=0.2`) | 13.0 | 23.1 | 52.5 | 2.2 | 22.71 | 1.122e+18 (37.4%) | 224 + 21 SFT steps. At the low end of the two runs on E2 (22.72 and 24.45). [Details](B_pretrain_mixtures/) |

**Exploration compute so far:** 4.942e+18 FLOPs: E0 1.057e18, E1 1.623e16, E2 1.056e+18, 2.966e+17 for the SFT runs A1-A8, 2.045e+17 for the SFT runs A10-A12 (A12 counts only its second pass, 8.52e+15), 2.642e+16 for the RL run A9, 2.641e+17 for the SFT runs A13-A16 (A15 and A16 count only their second pass, 8.52e+15 each), 7.403e+15 for the RL runs A17 and A18, 7.495e+17 for the four d8 proxies B1-B4 (pretraining and SFT), 1.335e+17 for the SFT runs A19-A24 (A21 is a full first pass; the five others count only their second pass, 8.52e+15 each), and 1.130e+18 for B5 (a d12 pretraining of 1.022e+18, one first pass and two second passes). The A rows show the cost of each full lineage (E2's pretraining plus that run's SFT and RL), so the shared pretraining is counted once here. Evaluations cost no training FLOPs.

**Conventions:**
- IDs follow [`PLAN.md`](PLAN.md): A* for post-training, B* for pretraining mixtures, C* for final-run candidates,
  and E* for anything else.
- Put the evaluation summaries, outputs and error analysis of a run in `experiments/<ID>_<name>/`.
- Do not commit checkpoints.
