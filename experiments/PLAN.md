# Experiment plan

Deadline: **17 Dec 2026**. The grading (PDF §8) gives 30 points to methodology and 15 to analysis, as much as the
score itself (30). So the plan studies two levers with controlled, small-scale ablations first. Only then does it spend
the budget on one large run. Every run goes into [`LOG.md`](LOG.md): the report must give the total exploration compute.

Costs below come from `python -m scripts.plan_budget` (the course's calculator; B = 3e18 FLOPs). A100 times assume
the baseline's utilization, so small models will take somewhat longer.

## Where we start: E0, the baseline reproduced

Details: [`E0_baseline_local/`](E0_baseline_local/).

- **Scores:** 5.35 at the final SFT checkpoint and 6.05 at its best (step 75). The README reports 8.87 for one run
  and 5.95 for another, so we are within the run-to-run spread.
- **Arithmetic, 0.5%:** the model calls the calculator on 1% of bare "What is A op B?" questions, against 92% of
  GSM8K problems. 58% of its answers copy a number from the question, and 40% loop until the 512-token limit.
- **GSM8K easy, 2.7%:** the format is learned (calculator calls, a `####` line on 87% of answers), but the reasoning
  is wrong.
- **Python math, 16%:** always defines `solution()`, and 93% of programs are valid Python, but the logic is wrong.
- **MBPP easy, 2.2%:** only 68% of programs are valid Python.
- **SFT data:** 75% of the SFT tokens are SmolTalk chat, while the score is entirely math and code.
- **Noise:** one problem moves the final score by 0.13–0.27 points. A gap under about 1 point is a handful of
  problems.

## Lever 1: post-training data (Phase A, cheap)

- **Base model:** one d12 base checkpoint for every run, either E0's or the cluster rebuild of `runs/baseline.sh`.
- **Script:** [`runs/sft_sweep.sh`](../runs/sft_sweep.sh). It runs SFT, then the official evaluation with saved
  outputs, then [`analysis/error_analysis.py`](../analysis/error_analysis.py).
- **Design:** A3 is the reference, and A4–A7 each change it in exactly one way.

| ID | Variant | SFT mixture | Hypothesis | ≈ steps | ≈ C_SFT (of B) |
|---|---|---|---|---|---|
| A1 | base_rerun | gsm8k:4, mbpp:8, tinygsm:1, smoltalk:1 | the baseline mixture again: measures run-to-run noise | 85 | 3.4e16 (1.15%) |
| A2 | no_chat | gsm8k:4, mbpp:8, tinygsm:1 | general chat does not help the math and code scores | 21 | 0.9e16 (0.3%) |
| A3 | less_chat | A2 + smoltalk:0.25 | a quarter of the chat is enough to keep the answer format | 37 | 1.5e16 (0.5%) |
| A4 | gsm8k_x8 | A3 with gsm8k:8 | more calculator-annotated problems spread calculator use to bare arithmetic | 47 | 1.9e16 (0.6%) |
| A5 | metamath | A3 + metamathqa:1 | more math reasoning data lifts gsm8k_easy | 140 | 5.7e16 (1.9%) |
| A6 | tinygsm_more | A3 with tinygsm_all:0.15 instead of tinygsm | five times more python_math-style data lifts python_math | 75 | 3.0e16 (1.0%) |
| A7 | magicoder | A3 + magicoder:1 | general Python instruction data lifts mbpp_easy | 87 | 3.5e16 (1.2%) |
| A8 | math_code_all | A4 + A5 + A6 + A7 together | the gains add up | 240 | 9.7e16 (3.2%) |
| A9 | RL on the best of A1–A8 | `runs/rl_test.sh`, 1e7 math + 1e7 code tokens | RL rewards correct final answers and lifts both families | – | 2.1e16 (0.7%) |
| A10 | all_no_chat | A8 without smoltalk | without chat, the calculator comes back on bare arithmetic | 225 | 9.1e16 (3.0%) |
| A11 | all_gsm8k_x16 | A8 with gsm8k:16 | more calculator-annotated GSM8K offsets the calculator-free style of MetaMathQA | 260 | 1.1e17 (3.5%) |
| A12 | all_then_calc | a second pass on A8: gsm8k:4, mbpp:8, tinygsm:1 | a short calculator-heavy pass adds the arithmetic of A2 to the scores of A8 | 239 + 21 | 1.1e17 (3.5%) |
| A13 | nochat_tinygsm30 | A10 with tinygsm_all:0.3 | twice the TinyGSM share of A10 lifts python_math further | 271 | 1.1e17 (3.7%) |
| A14 | nochat_tinygsm50 | A10 with tinygsm_all:0.5 | the gain continues at more than three times the share | 333 | 1.4e17 (4.5%) |
| A15 | nochat_then_calc | a second pass on A10: gsm8k:4, mbpp:8, tinygsm:1 | the calculator pass of A12 has the same effect on A10 | 224 + 21 | 1.0e17 (3.3%) |
| A16 | nochat_then_calc_lowlr | A15 with `--init-lr-frac=0.2` | at a quarter of the learning rate the calculator comes back and python_math holds | 224 + 21 | 1.0e17 (3.3%) |
| A17 | RL on A10, short | `runs/rl_test.sh`, 2e6 math + 2e6 code tokens | a short run keeps the arithmetic gain of A9 without its damage | – | C_RL 5.3e15 (0.2%) |
| A18 | RL on A10, math only | `runs/rl_test.sh`, 2e6 math tokens, no code | RL helps arithmetic and hurts code, so math alone is a net gain | – | C_RL 2.6e15 (0.1%) |
| A19 | nochat_then_calc_lr04 | A15 with `--init-lr-frac=0.4` | a learning rate between A16 and A15 brings the calculator back and keeps more of python_math | 224 + 21 | 1.0e17 (3.3%) |
| A20 | nochat_then_calc_lr06 | A15 with `--init-lr-frac=0.6` | same, closer to A15 | 224 + 21 | 1.0e17 (3.3%) |
| A21 | all_no_chat_r2 | the mixture of A10 again | repeat of A10: run-to-run noise of the first pass | 224 | 9.1e16 (3.0%) |
| A22 | nochat_then_calc_r2 | the pass of A15 on A21 | repeat of the whole recipe of A15 | 224 + 21 | 1.0e17 (3.3%) |
| A23 | nochat_then_calc_lowlr_r2 | the pass of A16 on A21 | repeat of the whole recipe of A16 | 224 + 21 | 1.0e17 (3.3%) |
| A24 | nochat_then_calc_r3 | the pass of A15 again on A10 | repeat of the pass alone, from the same checkpoint | 224 + 21 | 1.0e17 (3.3%) |

- **Round 1 results (28 Nov):** A8 scored 16.78 against 7.52 for the baseline. See [`A_sft_sweep/`](A_sft_sweep/). A10-A12 are round 2, built on A8.
- **Round 2 results (28 Nov):** A10 (A8 without SmolTalk) scored 21.87, the best so far. A11 matched A8 and A12 fell to 14.68. RL on A8 (A9) ended at 15.49, below A8. See [`A_sft_sweep/`](A_sft_sweep/) and [`A9_rl_test/`](A9_rl_test/).
- **Round 3 results (28 Nov):** A13–A18 build on A10 ([`slurm/round3.sh`](../slurm/round3.sh), which also submits Phase B). A15 (A10, then the calculator pass) scored 26.26, the best so far, with arithmetic at 40.5%. A16, the same pass at a quarter of the learning rate, scored 24.45. More TinyGSM (A13, A14) and short RL runs on A10 (A17, A18) did not beat A10. See [`A_sft_sweep/`](A_sft_sweep/) and [`A17_rl_on_A10/`](A17_rl_on_A10/).
- **Round 4 results (28 Nov):** A19 and A20 ran the calculator pass at learning rates between A16 and A15, and A21–A24 repeated A10, A15 and A16 ([`slurm/round4.sh`](../slurm/round4.sh), which also submits B5). The repeat of A10 scored 19.09 against 21.87. The repeats of A15 scored 27.04 from the same first-pass checkpoint and 21.62 from the repeated first pass, so two runs of the same recipe differ by up to 5.4 points. The pass raised the score in all seven runs. The intermediate learning rates scored 22.14 and 24.61, which is inside that noise, so the pass stays at the default learning rate. See [`A_sft_sweep/`](A_sft_sweep/).
- **Step counts:** SFT makes one pass over its mixture. These counts are estimated from the measured token counts:
  43.7M tokens for the baseline mixture; 164M for all of TinyGSM; 52.8M for MetaMathQA; 25.8M for Magicoder.
- **Length confound:** because each SFT run is one pass over its own mixture, the variants also differ in length.
  `--num-iterations` can shorten a run to match another, but not lengthen it.
- **Metrics:** besides the 4 accuracies, track the calculator rate on arithmetic, the loop rate and the
  valid-Python rate (from the error analysis).

## Lever 2: pretraining data mixture (Phase B, small scale)

- **Setup:** d8 proxies at 12 tokens/param (1,920 steps × 256 × 1,024 tokens = 5.0e8 tokens; 1.5e17 FLOPs = 5.1% of B;
  ≈ 0.3 A100-hour each), then the same SFT, with the mixture of A10. Script: [`runs/proxy_pretrain.sh`](../runs/proxy_pretrain.sh).
  `DEPTH=6` costs a third of that (4.7e16, 1.6% of B).
- **Data:** the mixtures use the sources of [`configs/data/team.json`](../configs/data/team.json).

| ID | Mixture | Tokens | Hypothesis |
|---|---|---|---|
| B1 | `configs/mixtures/baseline.json` | 100% FineWeb | reference |
| B2 | `configs/mixtures/web_math.json` | 70% FineWeb, 30% FineMath | math pages improve the math subsets |
| B3 | `configs/mixtures/web_code.json` | 80% FineWeb, 20% CodeParrot | Python files improve the code subsets |
| B4 | `configs/mixtures/web_math_code.json` | 50 / 30 / 20 | both domains together beat either alone |
| B5 | `configs/mixtures/web_math_code.json`, at d12 | 50 / 30 / 20 | the lead of B4 holds at the size of the baseline |

**How to compare at this size:** accuracy will be close to zero and noisy, so also compare the SFT validation bpb at
the end of each SFT log. Every mixture gets the same SFT data, so that number is directly comparable. Then confirm the
winner one size up before the final run.

**Results (28 Nov):** the proxies scored far above zero: 17.61 (B1), 18.16 (B2), 14.64 (B3) and 19.37 (B4). B4 also has the lowest SFT validation bpb (0.2454 against 0.2534 for B1). B1, B2 and B4 are within the noise of single runs, so B4 still has to be confirmed one size up. See [`B_pretrain_mixtures/`](B_pretrain_mixtures/).

**Confirmation (28 Nov):** B5 pretrains a d12 on the B4 mixture with the settings of the baseline (2,520 steps of 512 × 1,024 tokens), then applies the post-training of A10, A15 and A16. Script: [`runs/confirm_mixture.sh`](../runs/confirm_mixture.sh). It is compared with the same recipes on E2. A d12 run takes 2.6 times more tokens than a d8 proxy, so FineMath and CodeParrot are first rebuilt with more files (16 and 10, instead of 5 and 4) so that neither runs out.

**Result of B5 (28 Nov):** with the SFT of A10, B5 scored 21.51, inside the two runs on E2 (19.09 and 21.87). With the passes of A15 and A16 it scored 22.20 and 22.71, at the low end of the runs on E2 (21.62 to 27.04, and 22.72 and 24.45). Its SFT validation bpb is lower (0.2185 against 0.2339 and 0.2341), and its MBPP answers are more often valid Python (84% against 64% to 78%). With one run per recipe on B5 and up to 5.4 points between two runs of one recipe on E2, the score does not separate the two mixtures. The mixture of the final run is still open. See [`B_pretrain_mixtures/`](B_pretrain_mixtures/).

**Repeats on both bases (29 Nov):** A25–A30 run the recipe of A15 three more times on each d12 base: the SFT of A10, then the calculator pass at the default learning rate ([`slurm/round5.sh`](../slurm/round5.sh)). With the runs already made, E2 then has five first passes and B5 has four, each followed by the calculator pass, so the two pretraining mixtures are compared on the mean and the spread of several runs instead of one run against a few. Cost: 9.94e+16 FLOPs per repeat, 5.96e+17 for the six. If no difference of several points shows, the mixture is chosen on the SFT validation loss.

**Result of the repeats (29 Nov):** before the pass, B5 is ahead: 21.05 against 19.40 on average (p = 0.095), with GSM8K at 26.5% against 18.0% and MBPP at 3.3% against 1.5%. After the pass, E2 is ahead: 23.85 against 22.06 (p = 0.24), because the pass adds 4.45 points on E2 and 1.01 on B5. On B5 arithmetic reaches 22.4% against 34.1%, and the GSM8K lead disappears. The rule above is not applied: the SFT validation loss is lower on B5 in every run, and the score after the pass is not higher there. The mixture stays open, and the choice now depends on the calculator pass. See [`B_pretrain_mixtures/`](B_pretrain_mixtures/).

**Tuning the calculator pass (29 Nov):** A31–A40 try two variants of the pass on the nine first-pass checkpoints, five on E2 and four on B5 ([`slurm/round6.sh`](../slurm/round6.sh)). Each changes one thing in the default pass (`gsm8k:4,mbpp:8,tinygsm:1`, 21 steps, 54% of the rows from GSM8K). `long` keeps the proportions and doubles the length (`gsm8k:8,mbpp:16,tinygsm:2`). `gsm` keeps the 21 steps and raises the GSM8K share to 75% (`gsm8k:6,mbpp:8,tinygsm:0.5` with `--num-iterations=21`), so TinyGSM falls from 40% to 19%. Both are expected to raise calculator use on bare arithmetic, which stays at 63–71.5% on B5 after the default pass, and to cost points on python_math. Each variant is compared with the default pass on the same checkpoint, because the pass alone adds less noise (0.8 points between A15 and A24) than the first pass (standard deviation 1.5); on the first E2 checkpoint the default is the mean of A15 and A24. Rule set before the runs: a variant replaces the default pass if its mean difference in final score over the nine checkpoints is positive with p < 0.05 in an exact sign-flip test on the nine differences. Otherwise the default pass stays. Cost: 1.70e+16 FLOPs per `long` pass and 8.52e+15 per `gsm` pass, 2.30e+17 for the 18 runs.

**Result of the tuning (29 Nov):** neither variant replaces the default pass. Over the nine checkpoints, `long` is 2.39 points below it (p = 0.012, higher in one pair of nine) and `gsm` is 3.83 below (p = 0.004, higher in none). `long` loses 6.1 points of arithmetic and 3.1 of GSM8K. `gsm` loses 14.6 points of python_math and 3.3 of GSM8K, and its gain on arithmetic (+2.4) is inside the noise. On B5 arithmetic stays between 21% and 23% with the three passes, so no pass was found that brings B5 above E2. Working choice for Phase C: FineWeb alone, the SFT of A10 and the default pass (23.93 on average over five checkpoints). See [`A_sft_sweep/`](A_sft_sweep/) and [`B_pretrain_mixtures/`](B_pretrain_mixtures/).

## Phase C: the final run

Model size against tokens when the whole budget goes to pretraining (`plan_budget --sweep`):

| Depth | Scaling params | Pretraining tokens for all of B | Tokens/param |
|---|---|---|---|
| d10 | 70.1M | 5.96e9 | 85.0 |
| d12 | 110.1M | 3.83e9 | 34.8 |
| d14 | 164.2M | 2.59e9 | 15.8 |
| d16 | 234.9M | 1.82e9 | 7.7 |

**Candidates:**
- d14 at 12 tokens/param: 2.30e18 = 76.6% of B with SFT, ≈ 3.7 A100-hours.
- d14 or d12 with `--fill`: 100% of B, ≈ 4.8 A100-hours.

Leave room for SFT and RL: A8 and A9 together cost about 4% of B.

**How we decide:** the data mixture comes from Phase B, and the post-training recipe from Phase A. If hours allow,
a small iso-FLOP comparison (d6 against d8 at equal FLOPs) informs size versus tokens.

**C1 (29 Nov):** the first candidate is a d14 at 12 tokens per parameter on FineWeb alone: 3,759 steps of 512 × 1,024 tokens, 2.246e+18 FLOPs (74.9% of B). It is followed by four runs of the best recipe of Phase A, the SFT of A10 and then the default calculator pass ([`runs/candidate.sh`](../runs/candidate.sh), [`slurm/c1.sh`](../slurm/c1.sh)). One such model costs 79.7% of B, against 37.4% for the same recipe on the d12. The run reads `fineweb6`, a 6-file build of FineWeb: the d12 baseline reads 69% of the 4 files of `fineweb`, and this run would need 103% of them. Rule set before the run: the final run uses the d14 if the mean final score of its four runs after the pass is at least 1.5 points above the mean of the five on E2 (23.93). 1.5 points is about one standard error of that difference, with the standard deviation of 2.3 measured on E2. Otherwise the final run stays at d12. The exact permutation test is reported in both cases. Cost: 2.246e+18 FLOPs for the pretraining and 1.46e+17 for each of the four post-training runs, 2.83e+18 in all. Only one d14 is pretrained, so the comparison cannot separate the model size from the noise of one pretraining run.

**Result of C1 (29 Nov):** the final run stays at d12. After the pass the four d14 runs average 17.83, against 23.93 on E2 and the 25.43 that the rule asks for (−6.10 points, p = 0.008; every d14 run is below every checkpoint of E2). With the SFT of A10 alone the d14 is ahead of E2 (21.35 against 19.40, p = 0.048), but the calculator pass lowers its score in all four lineages (−3.52 on average, against +4.53 on E2 and +1.01 on B5): arithmetic reaches 14.62% instead of 34.55%, and python_math loses 16.62 points. The gain of the pass depends on the base model, and the final run pretrains its own. Proposed for `runs/experiment.sh`: evaluate the checkpoint before the pass and the one after it, and keep the better one on the validation suite. See [`C1_d14_candidate/`](C1_d14_candidate/).

**Rehearsal of the final pipeline (29 Nov):** [`runs/experiment.sh`](../runs/experiment.sh) is run once from scratch on an empty `NANOCHAT_BASE_DIR` ([`slurm/rehearsal.sh`](../slurm/rehearsal.sh)). It builds the data and the tokenizer, pretrains the d12 of the baseline on FineWeb, trains four lineages from it (the SFT of A10, then the default calculator pass), evaluates the eight checkpoints on the validation suite and packages the one with the best score ([`scripts/select_checkpoint.py`](../scripts/select_checkpoint.py)). The submitted checkpoint costs 37.1% of B if it comes from a first pass and 37.4% from a second pass. The whole script trains 47.3% of B. Three things are read from the rehearsal, set before the run. (1) The pipeline: it must end with `OK, within budget` and without a data warning, and the rebuilt data must have the fingerprints of the team folder. (2) The pass on a second d12 pretrained on FineWeb: its change of the final score in the four lineages is compared with the five on E2 (+4.53 on average) by the exact permutation test. (3) The noise of a pretraining run: the four first passes, and the four lineages after the pass, are compared with those on E2 by the same test. The final run uses the script unchanged if (1) holds. The script chooses between the checkpoints before and after the pass in every run, so (2) and (3) go into the report and do not change the pipeline. Cost: 1.022e+18 FLOPs for the pretraining and 9.94e+16 for each lineage, 1.42e+18 in all.

**Result of the rehearsal (29 Nov):** (1) holds. The script ran from an empty folder to `OK, within budget` with no manual step and no data warning, and the rebuilt data and tokenizer are identical to those of the team folder. (2) On the new d12 the pass lowers the final score in all four lineages (−4.61 on average, against +4.53 on E2; p = 0.008). (3) The two d12 have the same score after the SFT of A10 (19.76 against 19.40, p = 0.675) with different subsets (GSM8K 27.4% against 18.0%, p = 0.008), and after the pass they are 8.78 points apart (15.15 against 23.93, p = 0.008). The script selected a checkpoint before the pass, which scores 20.51. The two pretraining runs used the same code, data, settings and seed, so the gain of the pass on E2 depends on the pretraining run and not only on the recipe, and the noise of a pretraining run is larger than the noise of the SFT runs that the earlier tests measured. The comparisons of E2 with B5 and with C1 each rest on one pretraining run per base: they do not rank the mixtures or the sizes. See [`C2_rehearsal/`](C2_rehearsal/).

**Open after the rehearsal (not decided):** what the final run pretrains. The script as it is gives the best of eight checkpoints of one d12 pretrained on FineWeb: 20.51 on the base of the rehearsal, and 26.65 if a base behaves like E2. Options: (a) keep the script; (b) pretrain two d12 in the script and choose among sixteen checkpoints, which trains 94.7% of B in all and so stays inside B even if every stage of the script is counted; (c) first pretrain more d12 to measure how often the pass helps, then choose. Running (b) once gives two more bases, which also answers (c) in part.

**Decision (29 Nov): option (b).** [`runs/experiment.sh`](../runs/experiment.sh) now pretrains the d12 on FineWeb twice (`BASES=2`), trains four lineages from each base and packages the best of the sixteen checkpoints. The two pretraining runs use the same command and the same seed, which is fixed in the code; they differ because training on GPUs is not deterministic, as E2 and C2 do. Reasons: the outcome of the script depends on its pretraining run (20.51 on C2, 26.65 for the best checkpoint of E2), the graders run the script again, and the recipe left 62.6% of B unused. The lineage of the submitted checkpoint still costs 37.1% or 37.4% of B. The whole script trains 94.7% of B, so everything it trains fits in B as well. Not chosen: a second base with another pretraining mixture or another size, because each of those has been pretrained once and cannot be ranked against the d12 on FineWeb.

**Second rehearsal (29 Nov):** the new script is run once from scratch on an empty folder on the scratch disk (`DIR=/scratch/$USER/rehearsal2 TAG=d12_reh2 OUT=results/rehearsal2 SUBMISSION=submission_rehearsal2 bash slurm/rehearsal.sh`). Three things are read from it, set before the run. (1) The pipeline: it must end with `OK, within budget` and without a data warning, the rebuilt data must have the fingerprints of the team folder, and the selected checkpoint must be the one with the best validation score of the sixteen. (2) The second pass on each new d12: the mean change of the final score over its four lineages, next to E2 (+4.53) and C2 (−4.61). With four d12 pretrained on FineWeb we report on how many the pass raises the mean; four runs do not make a rate, and no test decides anything here. (3) The spread between pretraining runs: for each of the four d12, the mean of the first passes and the best checkpoint, and for the script the best of sixteen next to the best of each base. The final run uses the script unchanged if (1) holds. (2) and (3) go into the report and do not change the script, which chooses among the checkpoints in every run. They can reopen the choice of the pretraining recipe only through a new comparison written here first, with more than one pretraining run per recipe. Cost: 2 × 1.022e+18 FLOPs for the pretraining runs and 8 × 9.94e+16 for the lineages, 2.840e+18 in all.

**Result of the second rehearsal (29 Nov):** (1) holds. The script ran from an empty folder to `OK, within budget` in 2 h 27 min on 4 L40S, with no manual step and no data warning. The rebuilt data and tokenizer are identical to those of the team folder. It packaged the checkpoint with the best validation score of the sixteen (19.79, a first pass on its second d12). (2) The pass lowers the final score on both new d12, in all eight lineages: −3.88 on average on the first (C3) and −5.54 on the second (C4). Of the four d12 pretrained on FineWeb, it raises the mean on one (E2, +4.53) and lowers it on three. (3) The first pass gives about the same score on the four d12: 19.40, 19.76, 18.95 and 18.63 for E2, C2, C3 and C4. After the pass, E2 averages 23.93 and the three later runs 15.15, 15.07 and 13.09. The best checkpoint of each base scores 26.65, 20.51, 19.57 and 19.79, and the best of the sixteen of the script is 19.79. By the rule above, the final run uses the script unchanged. See [`C3_rehearsal2/`](C3_rehearsal2/).

**Open after the second rehearsal (not decided):** whether to run the final now. (a) Run it with the script unchanged. The result to expect is the best first pass of two new d12, which was 20.51, 19.57 and 19.79 on C2, C3 and C4, unless one of its two bases behaves like E2 (26.65). (b) First compare the pretraining recipes with the pretraining run as the unit, as the rule above asks. The first pass averages 21.05 on B5 (math and code in pretraining) and 21.35 on C1 (d14), above each of the four d12 on FineWeb (18.63 to 19.76), but each alternative has one pretraining run. A second run of each with four lineages costs 1.420e+18 and 2.831e+18 FLOPs. Either recipe fits a script that trains less than B in all: two d12 on the mixture of B5 (94.7% of B) or one d14 with four lineages (94.4%). (c) Test other second passes on the twelve first-pass checkpoints of C2, C3 and C4, which are on disk: the default pass was chosen on E2 alone (rounds 3 to 6), and one pass costs 8.52e+15 FLOPs. For (b) and (c), the comparison and its rule are written here before any run.

**Decision (30 Nov): (b) and (c), as round 7, before the final run.**

**Round 7 (submitted 30 Nov).** Two questions. The runs, the measures and the rules are set here before any job is submitted, and the unit of every comparison is the pretraining run.

*Question 1: the pretraining recipe.* Runs: a second pretraining run of the d12 on the mixture of B5 (B6, `d12_web_math_code_r2`) and of the d14 of C1 (C5, `d14_web_r2`), with the commands of the first runs, each followed by four lineages (the SFT of A10, then the default pass). Measure: for each pretraining run, the mean of its four first passes. It is 19.40, 19.76, 18.95 and 18.63 on the four d12 on FineWeb, 21.05 on B5 and 21.35 on C1. Rule: a recipe qualifies if its second run is also above all four d12 on FineWeb, that is above 19.76. This bar is weak. The first runs were seen above the four before the rule was written, so the new evidence is one run per recipe, and under no difference a new run lies above four others with probability 1/5. With two runs against four, an exact test cannot give less than a one-sided p of 1/15. We accept the bar because a wrong switch costs little: under no difference the scripts have the same expected score. If no recipe qualifies, the final script keeps the d12 on FineWeb. If one qualifies, the final script uses it. If both qualify, we compare what each script would package, among the first passes and the default passes: for the mixture, whose script pretrains two d12, the higher of the best checkpoints of B5 (23.64) and B6; for the d14, whose script has compute for one pretraining run, the mean of the best checkpoints of C1 (22.27) and C5. The d14 is chosen only if its value is at least 1 point higher, because its script has no second pretraining run to fall back on.

*Question 2: the second pass.* Why: on C2, C3 and C4 the default pass makes 33.5% to 63.0% of the arithmetic answers loop and costs 10 to 18 points of python_math. On E2 the same pass at a quarter of the learning rate kept GSM8K and python_math and added 2.58 and 3.64 points to its first pass (A16, A23). Hypothesis: at a lower learning rate the pass keeps what the first pass learned and still adds calculator calls, on every pretraining run. Runs ([`runs/pass_variants.sh`](../runs/pass_variants.sh)): three variants of the default pass, each from a first-pass checkpoint with a new optimizer: `lr02` (`--init-lr-frac=0.2`, the pass of A16), `lr04` (0.4, the pass of A19) and `long_lr02` (twice the steps at 0.2). They run on every first-pass checkpoint we have: four each on C2, C3 and C4, five on E2, four on B5, and the four of each new run. The first passes of C1 were deleted. Measure: for each pretraining run and each variant, the mean over the lineages of the final score after the variant minus the final score of the first pass. Rule, applied to the pretraining runs of the recipe that question 1 keeps (E2, C2, C3 and C4 for the d12 on FineWeb; B5 and B6 for the mixture; C5 for the d14): a variant is adopted if this mean is positive on every one of them, and among the adopted variants we take the one with the highest mean over these runs. If a variant is adopted, the final script runs it next to the default pass on every lineage and chooses among all the checkpoints: the default pass stays because it is the best pass on E2, and a pass costs 0.28% of B on a d12. If none is adopted, the script keeps the default pass alone. In every case the whole script trains less than B.

Cost: 1.420e+18 FLOPs for B6, 2.831e+18 for C5 and about 1.1e+18 for the pass variants (3.4e+16 per d12 checkpoint). About 7 hours on 4 L40S, in three jobs ([`slurm/round7.sh`](../slurm/round7.sh)). After the round, the final script is changed as the two rules say and run once from scratch on an empty folder. If that run ends as the second rehearsal did (its point (1)), its package is the submission.

**First submission of round 7 (30 Nov, jobs 5153067 to 5153069) and rerun (1 Dec).** The three jobs stopped on the disk quota of the team folder (`Disk quota exceeded`), not on the code. What finished: the two pretraining runs (B6: validation bpb 0.9805 on its mixture, 40.5 minutes; C5: 0.9684, 88.9 minutes; both logs are complete and both checkpoints load) and the three variants on the eight first passes of C3 and C4 (24 runs). What did not: the variants on C2, E2 and B5, where the first checkpoint could not be saved in the team folder, and the lineages of B6 and C5, whose scripts stopped after the pretraining because the job log could not be written. The rerun does the missing parts with the same commands: `SKIP_PRETRAIN=1 PASS_GROUPS="C2 E2 B5" bash slurm/round7.sh`. It reuses the two pretrained models, and its jobs write their logs and the variant checkpoints on the scratch disk. We saw the results of C3 and C4 before the rerun. The runs, the measures and the rules above are unchanged.

**Result of round 7 (1 Dec).** The rerun finished without an error (jobs 5161139 to 5161141). [`analysis/round7.py`](../analysis/round7.py) prints the two measures from the files of [`B6_C5_round7/`](B6_C5_round7/) and applies the two rules.

*Question 1.* The four first passes of B6 average 20.90 (B5: 21.05) and those of C5 20.14 (C1: 21.35). The bar is 19.76. Both second runs are above the bar, so both recipes qualify. Among the first passes and the default passes, the script of the mixture would package 23.83 (the higher of 23.64 on B5 and 23.83 on B6) and the script of the d14 21.90 (the mean of 22.27 on C1 and 21.53 on C5). The d14 is not 1 point higher, so the final script pretrains the d12 on the mixture of B5. What this supports is limited, as the plan says: after the first pass, both runs of the mixture are above all four d12 on FineWeb, which has a one-sided p of 1/15 under no difference. The round does not rank the mixture against the d14.

*Question 2.* Mean change of the final score against the first pass, for `lr02` / `lr04` / `long_lr02`: E2 +2.80 / +3.19 / +3.55 (default +4.53); C2 +0.72 / +1.96 / +2.40 (default −4.61); C3 +2.13 / +4.34 / +4.22 (default −3.88); C4 +2.21 / +1.58 / +4.00 (default −5.54); B5 +1.37 / +3.39 / +2.46 (default +1.01); B6 +1.87 / +2.37 / +2.43 (default +0.45); C5 +1.11 / +1.27 / +1.05 (default −0.17). Every variant raises the mean score on every pretraining run. On C2, C3 and C4, where the default pass lowers the score, it makes 44.8% of the arithmetic answers loop and brings python_math from 46.8% to 31.8%. With `lr04` the figures are 7.9% and 47.2%, and with `long_lr02` 8.9% and 48.8%, while arithmetic goes from 4.2% to 20.1% and 18.9%. GSM8K still falls, by less: from 24.0% to 17.3% with `lr04` and 21.0% with `long_lr02`, against 12.6% with the default pass. So the hypothesis holds in part: at a lower learning rate the pass no longer makes the model loop, keeps python_math and still adds calculator calls, and it costs less GSM8K. On E2 the default pass stays the best pass (+4.53, against +3.55 for the best variant). Rule, on the two runs of the recipe kept: the means are +1.37 and +1.87 for `lr02`, +3.39 and +2.37 for `lr04`, +2.46 and +2.43 for `long_lr02`. All three are positive on both runs, and `lr04` has the highest mean over the two (+2.88, against +2.44 for `long_lr02` and +1.62 for `lr02`), so `lr04` is adopted. Its margin over `long_lr02` is small next to the spread between pretraining runs, and on the four d12 on FineWeb `long_lr02` is ahead (+3.54 against +2.77): the rule picks `lr04`, and we do not claim that it is the better of the two.

**Decision (1 Dec): the final script.** By the two rules, [`runs/experiment.sh`](../runs/experiment.sh) pretrains two d12 on the mixture of B5 ([`configs/mixtures/web_math_code.json`](../configs/mixtures/web_math_code.json)), trains four first passes from each, and from every first pass trains the default pass and `lr04`. It evaluates the 24 checkpoints and packages the one with the best validation score. A checkpoint costs 37.1% of B after the first pass and 37.4% after either second pass, and the whole script trains 96.9% of B. On B5 and B6, the best of the twelve checkpoints of these three kinds scores 25.39 and 26.05. These are scores on the validation suite, which the script also uses to choose among 24 checkpoints, so the score on the test set should be lower. The script is run once from scratch on an empty folder; if that run ends as the second rehearsal did (its point (1)), its package is the submission.

**Result of the final run (2 Dec): one check of point (1) fails, so the script is run a second time.** The script ran once from scratch (jobs 5166562 to 5166564, 2 h 30 min on 4 L40S). It ended `OK, within budget` with no manual step and no data warning, and packaged the best of its 24 checkpoints: `d12_final_b2_sft2_lr04`, 24.08 on validation at 37.4% of B (23.41 when the package is evaluated on one GPU). Eight of the nine rebuilt sources and the tokenizer are identical to those of the team folder. The ninth is not: the rebuilt CodeParrot has fingerprint `00fd9e700dc9` instead of `e67c4bd81119`, with the same counts. One document of 470,278 differs: row 86,195 of `train/part_00001.parquet`, the first document written for the seventh input file. It holds text from the middle of a document of the sixth input file. The cause is in `nanochat/datapipe.py`, a fixed file: `_Spill` empties its temporary file after each input file of a pretraining source and keeps its buffered reader, so the first document read back afterwards can come from the old buffer of the reader. Python sizes that buffer on the block size of the disk (the next paragraph but one corrects what this paragraph first said about it). Neither pretraining run read that document (both read CodeParrot up to row group 104 of its first file), so the weights are those a clean build gives. The package, though, lists the fingerprint of this build, and the graders rebuild every source and compare the fingerprints (README §4.5). By the rule above, this package is not the submission. The run counts as exploration (2.908e+18 FLOPs trained). Its results are in [`F1_final_run/`](F1_final_run/): on the two new d12 (F1 and F2) the first pass averages 21.78 and 22.10, the default pass lowers the score in all eight lineages (−5.02 and −3.05 on average) and `lr04` raises it in six (+0.80 and +0.55).

**Rule for the second final run, written before it:** the same script with one addition. After the data command, [`scripts/check_data.py`](../scripts/check_data.py) compares the fingerprint of every built source with the record of our builds ([`configs/data/experiment_fingerprints.json`](../configs/data/experiment_fingerprints.json): the nine sources of the team folder) and rebuilds, with the standard pipeline, a source that has the same counts and another fingerprint. No training command changes. The script is run once from scratch on an empty folder. If that run ends as the second rehearsal did (its point (1), with the nine sources identical to those of the team folder), its package is the submission, whether its score is above or below 24.08: we do not choose between the two runs by their score.

**The second run stopped at its data step (2 Dec), and what that showed.** The data job (5169919) built the nine sources on the scratch disk, and the check found CodeParrot with fingerprint `00fd9e700dc9` again. Its two rebuilds gave the same fingerprint, so the job failed and the two other jobs were cancelled: nothing was trained. Four builds on the scratch disk now agree. The differing document is therefore not a rare event, which is what we wrote first: we had estimated one build in 70, then 80, from a buffer of 256 KiB, a block size that we had read on a folder and not on a file. A replay of the pipeline's temporary file with the pipeline's own class and shuffle ([`analysis/replay_spill.py`](../analysis/replay_spill.py), output in [`F1_final_run/`](F1_final_run/)) reproduces it. With the temporary file on the scratch disk, where a new file has blocks of 4 MiB, the same document comes back with the text of another one. On a local disk (4 KiB), or on the scratch disk with a reader buffer of 8 KiB, no document does, and the files are those of the team folder, which was built on the course disk (2 MiB). So the fingerprint of a pretraining source built from several input files depends on the disk it is built on. **Change to the check, made before the run is submitted again:** a source that differs is built again by the standard pipeline in a temporary folder on the local disk of the node, and that build replaces the other one. The rule for the second final run is unchanged: the script is run once from scratch on an empty folder, and its package is the submission whatever its score. We report the dependence on the disk to the course staff, since it can change the fingerprints that the graders compare.

**Result of the second final run (2 Dec): its package is the submission.** The script ran once from scratch at commit `b3b5f50` (jobs 5172298 to 5172300, 2 h 32 min on 4 L40S). The data job built the nine sources on the scratch disk, and the check found CodeParrot with fingerprint `00fd9e700dc9` once more, the fifth build of five on that disk. It built the source again in a temporary folder on the local disk of the node, where a file has blocks of 4 KiB, and that build has the fingerprint of the record, `e67c4bd81119`. The nine sources and the tokenizer are then identical to those of the team folder. The script ended `OK, within budget` with no manual step and no data warning, and packaged the best of its 24 checkpoints: `d12_final_b1_sft1_lr04` (F3-sft1_lr04, an `lr04` second pass), 27.88 on validation at 37.4% of B (27.37 when the package is evaluated on one GPU). The four conditions of point (1) hold, so by the rule written before the run this package is the submission. The first run had packaged 24.08: the rule did not let us choose between the two by their score. Results in [`F3_final_run2/`](F3_final_run2/): on the two new d12 (F3 and F4) the first pass averages 21.22 and 21.52, the default pass changes the score by −1.07 and +0.94 on average (up in four of the eight lineages) and `lr04` by +4.11 and +4.08 (up in all eight).

**Round 8 (8 Dec): new SFT settings, proposed after the submission.** Georgi read the answers of the first-pass checkpoints: on bare arithmetic questions they copy the answer template of the backward questions of MetaMathQA ("To solve this problem, we need to determine the value of x, which represents ..."). We counted it on the cluster, in the full completions that the error analysis regenerated for the 24 checkpoints of the second final run: 1,536 of the 1,600 arithmetic answers of the eight first passes open with "To solve this problem" (96.0%), 751 after `lr04` (46.9%) and 236 after the default pass (14.8%). The submitted checkpoint, F3-sft1_lr04, still shows the template in 173 of its 200 arithmetic answers. The branch `ghrusanov/sft-recipe` changes two things in [`runs/experiment.sh`](../runs/experiment.sh). (1) The first pass reads MetaMathQA without its backward questions: the source `metamathqa_fwd` is `metamathqa` with a selection filter on the text of the question ([`my_filters.py`](../my_filters.py)), which drops 80,000 of the 240,000 rows. No model is involved, so C_data stays 0. The first pass goes from 224 to 175 steps. (2) The second pass is trained with 12 and with 16 passes over GSM8K (`g12`, `g16`), both at half the learning rate, in place of the default pass and `lr04`, which have 4. A checkpoint then costs 36.4% of B after the first pass and 37.0% or 37.1% after a second pass, and the whole script trains 97.0% of B. On one d12 that Georgi pretrained on another machine (one RTX 6000), these settings scored 30.5 on average over four first passes, against 22.4 for the settings of the submission. Those figures are Georgi's: the result files are not in the repository yet, and nothing of the branch had run on the cluster. Two runs follow. Their measures and the rule are set here before any job is submitted.

*Paired test* ([`runs/paired_sft.sh`](../runs/paired_sft.sh), [`slurm/paired.sh`](../slurm/paired.sh)). On the two base models of the second final run (F3 and F4, on the scratch disk): four new first passes on `metamathqa_fwd` from each, each followed by the second pass with 12, with 16 and with 4 passes over GSM8K; and the second pass with 12 from the four first passes of each base that exist. With the `lr04` results we have, this gives the four combinations of the first pass (all of MetaMathQA, or filtered) and the second pass (4 or 12 passes over GSM8K, at half the learning rate) on the same two pretraining runs, with four lineages each. Measure: for each base and each combination, the mean final score of its four lineages. Hypothesis: the settings of the branch (filtered, 12) are above those of the submission (all, 4: 25.33 on F3 and 25.61 on F4) on both bases, and each change alone is above them too. We report the difference on each base and the exact permutation test over the lineages of that base. Two pretraining runs do not make a test with the run as the unit.

*Full run.* The script of the branch, once from scratch on an empty folder (`DIR=/scratch/$USER/final4 TAG=d12_final OUT=results/final4 SUBMISSION=submission_final4 bash slurm/rehearsal.sh`). Before the jobs are submitted, `metamathqa_fwd` is built once on the cluster and compared with the record, which holds Georgi's build of it.

*Rule.* The package of the full run replaces the submission of 2 Dec if three things hold. (a) The run ends as point (1) of the second rehearsal asks: `OK, within budget`, no manual step, no data warning, every built source identical to the record, and the packaged checkpoint is the one with the best validation score of the 24. (b) The package, evaluated on one GPU, scores above 27.37, the score of the current package evaluated the same way. (c) In the paired test, on both F3 and F4, the better of `g12` and `g16` after the filtered first pass has a mean above the `lr04` mean of that base. Otherwise the submission of 2 Dec stays, and the round is reported as an experiment. On 2 Dec we did not choose between two packages by their score, and here (b) does. The two runs of 2 Dec came from one script and differed by noise alone, so the higher score was not evidence of a better model. Here the settings differ, and the validation suite may be used to choose between settings. The bar of (b) is the best of the 48 checkpoints of two runs, so under no difference between the settings one new run passes it with probability about 1/3. (c) is there so that such a run does not replace the submission when the settings do not help on the models we can compare them on. If the package replaces the submission, the script is not run again for a higher score.

Cost: about 1.07e+18 FLOPs for the paired test (8 first passes of 7.1e+16, 32 second passes of 8.5e+15 to 2.1e+16) and 2.91e+18 for the full run; about 2 h 30 min and 4 h on 4 L40S.

**What gets submitted:** the final pipeline is `runs/experiment.sh`, a copy of `runs/baseline.sh`. The submitted
model must come from running that script.

## Cluster time estimate

| Phase | Runs | ≈ A100-hours |
|---|---|---|
| Data build and tokenizer | CPU job | 0 |
| Second baseline, `runs/baseline.sh` (also gives the pretraining noise) | 1 | 1.7 |
| A1–A8: SFT sweep | 8 × (2–9 min SFT + 1 min evaluation + error analysis) | 1 |
| A9: RL | 1–2 | 1–2 |
| B1–B4: d8 proxies | 4 × (0.3–0.5 h + SFT + evaluation) | 2 |
| Confirmation one size up | 2 | 1–2 |
| Final run, SFT and RL | 1 | 5–6 |
| **Total** | | **≈ 12–15** |

The course gave access to the SCITAS Kuma cluster on 27 Nov: L40S GPUs, up to 4 at once, at no cost to the team. One L40S
runs at 0.71 of the A100 speed (E1), so multiply the hours above by 1.4 for one GPU, or divide by about 3 with
four. See [`slurm/README.md`](../slurm/README.md).

## First day on the cluster

1. Clone the team repo, run `uv sync --extra gpu`, and point `NANOCHAT_BASE_DIR` at the cluster's scratch disk.
2. In a CPU job, build the data and the tokenizer:
   - `python -m scripts.prepare_data --config configs/data/team.json`
   - `python -m scripts.tok_train`
   - `python -m scripts.prepare_data --rl`
3. Get the base model: run `bash runs/baseline.sh` (1.7 A100-hours, and a second baseline sample). The alternative is
   to upload E0's base checkpoint and tokenizer (about 2 GB from the local machine).
4. Run `BASE_TAG=d12_baseline bash runs/sft_sweep.sh`, then `runs/rl_test.sh` on the best variant.
5. Run `bash runs/proxy_pretrain.sh`.
6. After every run, add a row to `LOG.md`.

## Rules to keep in mind (README §8, PDF)

- Only catalog datasets, built by the standard pipeline.
- No data of our own: no templated arithmetic, nothing written or rewritten by a model, and no saved outputs of our
  own models.
- The validation suite is for evaluation, checkpoint selection and hyperparameters only, never for training.
- C_total ≤ 3e18 (+5%) for the lineage of the submitted model.
- Do not modify the fixed files (README §7).

## Before submitting (PDF §5.4)

- `runs/experiment.sh` rebuilds the submitted model from scratch, with no manual steps, and uses `NPROC`.
- `python -m scripts.evaluate --submission submission/` prints "OK, within budget".
- `make_submission` prints no data warnings, and the data card notes are filled in.
- The report has the compute table: C_pretrain, C_SFT and C_RL with their shares of B, C_data, the RL math and code
  tokens, and the exploration compute.
- The README has a team section. The commit is tagged.
