# C1: a d14 candidate for the final run (29 Nov 2026)

- **Question:** the best recipe of Phase A uses 37.4% of B on the d12 of the baseline. Does a larger model,
  pretrained with as many tokens per parameter, score higher with the same recipe?
- **Setup:** a d14 (14 layers, width 896, 164.2M scaling parameters against 110.1M for the d12) pretrained on FineWeb
  alone with the settings of the baseline E2: 3,759 steps of 512 × 1,024 tokens, 1.97e9 tokens (12 tokens per
  parameter, as for the d12), 2.246e18 FLOPs (74.9% of B).
- **Data:** `fineweb6`, a 6-file build of FineWeb with 6,264,401 training documents
  ([`configs/data/team.json`](../../configs/data/team.json)). The 4-file build of the other runs would have run out
  before the end. The run stays in its first pass over the data: `epoch: fineweb6=1` up to the last step.
- **Post-training:** four lineages of the best recipe of Phase A, with the variants already run on E2 and on B5: the
  SFT of A10 (A10, A25, A27 and A29: 224 steps, 1.338e17 FLOPs), then the default calculator pass (A15, A26, A28
  and A30: 21 steps, 1.255e16 FLOPs).
- **Rule set before the run** ([`PLAN.md`](../PLAN.md)): the final run uses the d14 if the mean final score of its
  four runs after the pass is at least 1.5 points above the mean of the five on E2 (23.93), which makes 25.43.
  Otherwise it stays at d12.
- **Cost:** 2.831e18 FLOPs of exploration compute: 2.246e18 for the pretraining and 1.464e17 for each lineage.
  One lineage costs 79.3% of B after the SFT of A10 and 79.7% after the pass, against 37.1% and 37.4% on the d12.
- **Jobs:** 33 minutes for the data build, then 2 h 12 min on 4 L40S GPUs, of which 88.1 minutes for the pretraining.
- **Scripts:** [`runs/candidate.sh`](../../runs/candidate.sh) and [`slurm/c1.sh`](../../slurm/c1.sh).
- **Files here:** `C1-d14_web.pretrain.txt` keeps the settings, the validation lines and a few training steps of the
  pretraining log. For each variant, `C1-<variant>.json` is the official evaluation,
  `C1-<variant>.analysis.{json,txt}` the error analysis and `C1-<variant>.sft.txt` the settings and validation lines
  of the SFT log.
- **Statistics:** [`analysis/compare_groups.py`](../../analysis/compare_groups.py) prints the means, the standard
  deviations and the tests against E2, and [`analysis/compare_paired.py`](../../analysis/compare_paired.py) the
  change with the pass:

  ```bash
  A=experiments/A_sft_sweep; C=experiments/C1_d14_candidate
  # the first passes, the lineages after the pass, then the change with the pass on the d14
  python -m analysis.compare_groups --a E2 $A/{A10,A21,A25,A27,A29}-*.json --b C1 $C/C1-{A10,A25,A27,A29}-*.json
  python -m analysis.compare_groups --a E2 $A/A15-nochat_then_calc.json,$A/A24-nochat_then_calc_r3.json \
                                           $A/{A22,A26,A28,A30}-*.json --b C1 $C/C1-{A15,A26,A28,A30}-*.json
  python -m analysis.compare_paired --reference $C/C1-{A10,A25,A27,A29}-*.json --variant $C/C1-{A15,A26,A28,A30}-*.json
  ```

  For B5, replace the files of E2 with `experiments/B_pretrain_mixtures/B5-{A10,A25,A27,A29}-*.json` and
  `experiments/B_pretrain_mixtures/B5-{A15,A26,A28,A30}-*.json`.

## Scores (official evaluation, accuracy in %)

| Run | Post-training | Arith | GSM8K easy | Python math | MBPP easy | Final | C_total |
|---|---|---|---|---|---|---|---|
| C1-A10 all_no_chat | SFT of A10 | 7.0 | 23.8 | 54.5 | 2.2 | 21.88 | 79.3% |
| C1-A15 nochat_then_calc | C1-A10, then the default pass | 16.5 | 17.0 | 40.5 | 3.3 | 19.33 | 79.7% |
| C1-A25 all_no_chat_r3 | SFT of A10, second run | 4.5 | 25.2 | 53.5 | 4.4 | 21.89 | 79.3% |
| C1-A26 r3_then_calc | C1-A25, then the default pass | 18.0 | 14.3 | 37.0 | 2.2 | 17.87 | 79.7% |
| C1-A27 all_no_chat_r4 | SFT of A10, third run | 6.5 | 24.5 | 57.0 | 1.1 | 22.27 | 79.3% |
| C1-A28 r4_then_calc | C1-A27, then the default pass | 11.0 | 13.6 | 37.5 | 3.3 | 16.35 | 79.7% |
| C1-A29 all_no_chat_r5 | SFT of A10, fourth run | 4.0 | 20.4 | 52.0 | 1.1 | 19.38 | 79.3% |
| C1-A30 r5_then_calc | C1-A29, then the default pass | 13.0 | 20.4 | 35.5 | 2.2 | 17.78 | 79.7% |

Mean over the lineages of each base. E2 is the d12 of the baseline, pretrained on FineWeb alone, and its runs are in
[`../A_sft_sweep/`](../A_sft_sweep/). B5 is the d12 pretrained on FineWeb, FineMath and CodeParrot, and its runs are
in [`../B_pretrain_mixtures/`](../B_pretrain_mixtures/). On the checkpoint of A10 on E2, the score after the pass is
the mean of A15 and A24, as in round 6.

| Base | Stage | Lineages | Arith | GSM8K easy | Python math | MBPP easy | Final | sd of the final score |
|---|---|---|---|---|---|---|---|---|
| E2: d12, FineWeb | SFT of A10 | 5 | 5.70 | 17.96 | 52.40 | 1.54 | 19.40 | 1.53 |
| B5: d12, FineWeb with math and code | SFT of A10 | 4 | 5.12 | 26.53 | 49.25 | 3.30 | 21.05 | 0.35 |
| C1: d14, FineWeb | SFT of A10 | 4 | 5.50 | 23.47 | 54.25 | 2.20 | 21.35 | 1.33 |
| E2: d12, FineWeb | After the default pass | 5 | 34.55 | 16.87 | 43.20 | 1.10 | 23.93 | 2.30 |
| B5: d12, FineWeb with math and code | After the default pass | 4 | 22.38 | 15.99 | 45.75 | 4.12 | 22.06 | 1.66 |
| C1: d14, FineWeb | After the default pass | 4 | 14.62 | 16.33 | 37.62 | 2.75 | 17.83 | 1.22 |

C1 against each d12 base. p is the p-value of the exact two-sided permutation test, over the 126 splits for E2 and
the 70 splits for B5. Twenty tests are shown, with no correction for multiple tests.

| Stage | Measure | C1 | E2 | C1 − E2 | p | B5 | C1 − B5 | p |
|---|---|---|---|---|---|---|---|---|
| SFT of A10 | Final | 21.35 | 19.40 | +1.95 | 0.048 | 21.05 | +0.30 | 0.686 |
| SFT of A10 | Arithmetic | 5.50 | 5.70 | −0.20 | 0.905 | 5.12 | +0.38 | 0.771 |
| SFT of A10 | GSM8K easy | 23.47 | 17.96 | +5.51 | 0.048 | 26.53 | −3.06 | 0.057 |
| SFT of A10 | Python math | 54.25 | 52.40 | +1.85 | 0.413 | 49.25 | +5.00 | 0.029 |
| SFT of A10 | MBPP easy | 2.20 | 1.54 | +0.66 | 0.643 | 3.30 | −1.10 | 0.400 |
| After the default pass | Final | 17.83 | 23.93 | −6.10 | 0.008 | 22.06 | −4.23 | 0.029 |
| After the default pass | Arithmetic | 14.62 | 34.55 | −19.92 | 0.008 | 22.38 | −7.75 | 0.057 |
| After the default pass | GSM8K easy | 16.33 | 16.87 | −0.54 | 0.810 | 15.99 | +0.34 | 0.943 |
| After the default pass | Python math | 37.62 | 43.20 | −5.58 | 0.079 | 45.75 | −8.12 | 0.029 |
| After the default pass | MBPP easy | 2.75 | 1.10 | +1.65 | 0.032 | 4.12 | −1.37 | 0.486 |

Change with the pass, in points: the final score lineage by lineage, then the mean change of the final score and of
each subset.

| Base | Final, lineage by lineage | Final | Arith | GSM8K easy | Python math | MBPP easy |
|---|---|---|---|---|---|---|
| E2 | +4.78, +2.53, +3.89, +4.48, +6.98 | +4.53 | +28.85 | −1.09 | −9.20 | −0.44 |
| B5 | +0.68, +2.50, +1.87, −1.02 | +1.01 | +17.25 | −10.54 | −3.50 | +0.82 |
| C1 | −2.55, −4.02, −5.92, −1.60 | −3.52 | +9.12 | −7.14 | −16.62 | +0.55 |

## Error analysis after the pass

One value per run; E2 has six, with A15 and A24 on its first checkpoint. The rates come from the error analysis, whose
math completions are regenerated on one GPU.

| Measure | E2 | B5 | C1 |
|---|---|---|---|
| Calculator on arithmetic | 93.0%, 92.5%, 81.5%, 76.5%, 81.5%, 85.0% | 70.5%, 71.5%, 63.0%, 66.5% | 73.5%, 86.0%, 80.5%, 78.5% |
| Right answers among the calculator calls on arithmetic | 43.0%, 48.6%, 32.5%, 38.6%, 42.9%, 40.6% | 34.0%, 30.8%, 33.3%, 28.6% | 22.4%, 18.0%, 13.7%, 17.2% |
| Calculator on GSM8K | 96.6%, 95.2%, 96.6%, 96.6%, 97.3%, 98.6% | 95.2%, 96.6%, 98.0%, 97.3% | 97.3%, 98.0%, 97.3%, 97.3% |
| Right answers among the calculator calls on GSM8K | 14.8%, 15.7%, 16.9%, 22.5%, 14.7%, 17.9% | 16.4%, 16.2%, 20.1%, 15.4% | 18.9%, 14.6%, 12.6%, 20.3% |
| Valid Python on python_math | 97.5%, 98.5%, 97.5%, 96.0%, 95.5%, 97.0% | 98.0%, 98.0%, 98.0%, 98.0% | 92.5%, 96.0%, 96.0%, 95.5% |
| Valid Python on MBPP | 69.2%, 63.7%, 64.8%, 61.5%, 64.8%, 67.0% | 84.6%, 85.7%, 80.2%, 74.7% | 71.4%, 68.1%, 71.4%, 81.3% |

## Losses

Each pretraining loss is measured on the validation documents of its own pretraining data, so the three are not on
the same text. The SFT losses are on the same held-out rows for the three bases.

| Measure | E2 | B5 | C1 |
|---|---|---|---|
| Pretraining validation bpb at the end | 1.007 | 0.980 | 0.968 |
| SFT held-out bpb before the SFT of A10 | 1.0620 | 0.5424 | 0.9934 |
| SFT held-out bpb after the SFT of A10 | 0.2339 to 0.2343 | 0.2184 to 0.2187 | 0.2236 to 0.2241 |
| Held-out bpb of the pass mixture after the pass | 0.2576 to 0.2711 (A26, A28, A30) | 0.2589 to 0.2663 | 0.2518 to 0.2535 |

## Findings

1. **By the rule, the final run stays at d12.** After the pass the four d14 runs average 17.83, against 23.93 on
   E2 and the 25.43 that the rule asks for. Every d14 run (16.35 to 19.33) is below every checkpoint of E2
   (21.62 to 26.65). The difference is −6.10 points (p = 0.008, the smallest value this test gives with four
   and five runs). The d14 is also below B5 (22.06, p = 0.029).
2. **Before the pass the d14 is ahead of E2 and level with B5.** With the SFT of A10 alone it averages 21.35,
   against 19.40 on E2 (+1.95, p = 0.048) and 21.05 on B5 (p = 0.69). The lead on E2 comes from GSM8K
   (23.47% against 17.96%, p = 0.048). Python_math (+1.85) and arithmetic (−0.20) do not differ
   beyond the noise. With ten tests per comparison and no correction, p = 0.048 is weak evidence.
3. **The pass lowers the score of the d14 in all four lineages** (−2.55, −4.02, −5.92 and −1.60 points,
   −3.52 on average). On E2 it raises it in all five (+2.53 to +6.98, +4.53 on average), and on B5 in three
   of four (+1.01 on average). With four pairs the sign-flip test cannot give less than p = 0.125, but no change
   on the d14 overlaps with a change on E2.
4. **On the d14 the pass buys less arithmetic and costs more python_math.** Arithmetic rises by 9.12 points to
   14.62%, against +28.85 points to 34.55% on E2 and +17.25 to 22.38% on B5. Python_math falls by 16.62
   points to 37.62%, against −9.20 on E2 and −3.50 on B5. GSM8K falls by 7.14 points, between E2
   (−1.09) and B5 (−10.54).
5. **The d14 calls the calculator as often as E2, and its calls are right less than half as often.** After the pass
   it calls it on 73.5% to 86.0% of arithmetic questions (76.5% to 93.0% on E2). The answer is then right in
   13.7% to 22.4% of the calls (17.8% on average over the runs), against 32.5% to 48.6% on E2 (41.0%) and 28.6% to 34.0%
   on B5 (31.7%). On GSM8K the three bases behave alike: the calculator is called on 95% to 99% of the
   problems and the answer is right in 12% to 23% of the calls. The pass teaches the d14 when to call the calculator.
   What it loses is in what it computes on bare arithmetic questions.
6. **The losses favour the d14, and the score after the pass does not.** Its pretraining loss ends at 0.968 bpb,
   against 1.007 for E2. After the SFT of A10 its held-out loss (0.2236 to 0.2241) is between that of B5
   (0.2184 to 0.2187) and that of E2 (0.2339 to 0.2343). After the pass it is the lowest of the three bases
   (0.2518 to 0.2535), and the d14 has the lowest score. As in findings 19 and 29 of
   [`../A_sft_sweep/`](../A_sft_sweep/), the held-out loss does not rank the runs.
7. **Without the pass the d14 is not ahead either.** Its better stage, the SFT of A10 alone (21.35), is 2.58 points
   below E2 with the pass (p = 0.127), for 79.3% of B against 37.4%.

## Limits

- **One d14 was pretrained.** Its four runs share that base, as the five runs on E2 share one. The tests compare two
  base checkpoints with the noise of their SFT runs. They cannot separate the model size from the noise of one
  pretraining run.
- **The pass was chosen on E2** (rounds 3 to 6). Its length, its mixture and its learning rate were not tuned for
  the d14.
- **Both sizes were pretrained at 12 tokens per parameter.** A d12 pretrained on more tokens was not tried.

## Decision after C1

- **The final run stays at d12:** FineWeb alone with the settings of E2, the SFT of A10 and the default pass. On E2
  this recipe averages 23.93 over five checkpoints, for 37.4% of B.
- **The gain of the pass depends on the base model.** The same 21 steps on the same rows change the final score by
  +4.53 points on E2, +1.01 on B5 and −3.52 on the d14. The final run pretrains its own d12, and the gain measured
  on E2 has not been checked on a second d12 pretrained on FineWeb. Proposed for `runs/experiment.sh`: evaluate the
  checkpoint before the pass and the one after it, and keep the better one on the validation suite. The rules allow
  the validation suite for checkpoint selection.
- **The recipe leaves 62.6% of B unused.** A larger model with as many tokens per parameter does not turn that
  compute into a higher score. A d12 pretrained on more tokens is the use of it that has not been tried.

## Note after the rehearsal (29 Nov)

The rehearsal of the final pipeline pretrained a second d12 on FineWeb with the recipe of E2
([`../C2_rehearsal/`](../C2_rehearsal/)). After the pass it averages 15.15, below the d14 (17.83, p = 0.057), and the
pass lowers its score in all four lineages, as on the d14. So findings 1, 3 and 7 compare the d14 with one
checkpoint, E2, whose gain from the pass a second run of the same pretraining does not show. They do not show that a
d14 is worse than a d12. With the SFT of A10 alone the d14 averages 21.35, against 19.40 and 19.76 on the two d12
(p = 0.041 against their nine runs together, which still counts two pretraining runs against one). The rule was
applied as it was written, and the decision it gave is open again in [`PLAN.md`](../PLAN.md).
