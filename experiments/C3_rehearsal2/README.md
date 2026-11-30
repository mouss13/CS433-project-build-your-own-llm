# C3 and C4: second rehearsal, with two pretraining runs in the script (29 Nov 2026)

- **Questions**, set before the run in [`PLAN.md`](../PLAN.md): (1) does [`runs/experiment.sh`](../../runs/experiment.sh),
  which now pretrains two d12, rebuild a submission from an empty folder within budget, and package the best of its
  sixteen checkpoints? (2) Does the calculator pass raise the score on each new d12? (3) How far apart do the
  pretraining runs of one recipe land?
- **Setup:** [`slurm/rehearsal.sh`](../../slurm/rehearsal.sh) runs the script unchanged (commit `12fd87e`) on an empty
  `NANOCHAT_BASE_DIR` on the scratch disk. The script builds the seven sources of
  [`configs/data/experiment.json`](../../configs/data/experiment.json) and trains the tokenizer. Then, twice, it
  pretrains the d12 of the baseline on FineWeb (2,520 steps) and trains four lineages from it: the SFT of A10
  (224 steps), then the default calculator pass (21 steps). It evaluates the sixteen checkpoints, packages the one
  with the best validation score and evaluates the package.
- **Names:** C3 is the first d12 of the script (`d12_reh2_b1` on the cluster, results `b1_*`) and C4 the second
  (`d12_reh2_b2`, `b2_*`). With E2 and C2 they are four pretraining runs of one recipe: the same code, settings, seed
  and data. See [`../C2_rehearsal/`](../C2_rehearsal/) for how that was checked.
- **Cost:** 2.840e18 FLOPs of exploration compute: 1.022e18 for each pretraining run and 9.940e16 for each
  lineage. A checkpoint costs 37.1% of B before the pass and 37.4% after it. The whole script trains
  94.7% of B.
- **Jobs:** 48 minutes for the data build, then 2 h 27 min on 4 L40S GPUs for the script, of which 40.9 and 41.0
  minutes for the two pretraining runs, then 10 minutes for the error analyses.
- **Files here:** `C3-d12_reh2_b1.pretrain.txt` and `C4-d12_reh2_b2.pretrain.txt` keep the settings, the validation
  lines and the last training step of the two pretraining logs. For each checkpoint, `<base>-<name>.json` is the
  official evaluation, `<base>-<name>.analysis.{json,txt}` the error analysis and `<base>-<name>.sft.txt` the
  settings and validation lines of the SFT log. `selection.json` is the choice of
  [`scripts/select_checkpoint.py`](../../scripts/select_checkpoint.py) among the sixteen, `package_eval.json` the
  evaluation of the package, and `package/` the data card, the data manifest and the index that the package holds
  next to the model. The data card still has a placeholder for the team name.
- **Statistics:** [`analysis/compare_groups.py`](../../analysis/compare_groups.py) prints the means, the standard
  deviations and the tests, and [`analysis/compare_paired.py`](../../analysis/compare_paired.py) the change with the
  pass:

  ```bash
  A=experiments/A_sft_sweep; R=experiments/C3_rehearsal2
  # one new d12 against E2: the first passes, then the lineages after the pass (the same with C4)
  python -m analysis.compare_groups --a E2 $A/{A10,A21,A25,A27,A29}-*.json --b C3 $R/C3-sft{1,2,3,4}.json
  python -m analysis.compare_groups --a E2 $A/A15-nochat_then_calc.json,$A/A24-nochat_then_calc_r3.json \
                                           $A/{A22,A26,A28,A30}-*.json --b C3 $R/C3-sft{1,2,3,4}_calc.json
  # the change with the pass on one d12
  python -m analysis.compare_paired --reference $R/C3-sft{1,2,3,4}.json --variant $R/C3-sft{1,2,3,4}_calc.json
  ```

## The pipeline (point 1)

- **It ran to the end without a manual step.** The last lines of the job are the evaluation of the package:
  `status: OK, within budget`.
- **No data warning.** The data manifest of the package lists the six sources in the lineage of the selected
  checkpoint and no problem (`"problems": []`).
- **The rebuilt data is the data of the team folder.** The seven sources have the same fingerprints and the same
  counts as in [`../C2_rehearsal/`](../C2_rehearsal/), and the tokenizer files are identical (same MD5).
- **The two pretraining runs repeat that of E2 in cost and in data:** 1.022e18 FLOPs each, and the data loader ends
  at the same file and row group.
- **The script packaged the best of its sixteen checkpoints:** `sft:d12_reh2_b2_sft3` (C4-sft3), 19.79, for
  37.1% of B. It is a checkpoint from before the pass. The package evaluated on one GPU scores 19.24: four
  fewer right answers of 638 (one in arithmetic, one in GSM8K, two in python_math). The evaluations of the script
  run on four GPUs, and the first rehearsal showed the same kind of gap (20.51 and 20.13).

## Scores (official evaluation, accuracy in %)

| Run | Post-training | Arith | GSM8K easy | Python math | MBPP easy | Final | C_total |
|---|---|---|---|---|---|---|---|
| C3-sft1 | SFT of A10 | 3.0 | 21.8 | 50.0 | 0.0 | 18.69 | 37.1% |
| C3-sft1_calc | C3-sft1, then the default pass | 7.0 | 13.6 | 26.0 | 0.0 | 11.65 | 37.4% |
| C3-sft2 | SFT of A10, run 2 | 2.5 | 21.8 | 49.0 | 1.1 | 18.59 | 37.1% |
| C3-sft2_calc | C3-sft2, then the default pass | 15.0 | 13.6 | 32.5 | 0.0 | 15.28 | 37.4% |
| C3-sft3 | SFT of A10, run 3 | 5.0 | 25.2 | 47.0 | 1.1 | 19.57 | 37.1% |
| C3-sft3_calc | C3-sft3, then the default pass | 19.0 | 15.6 | 31.5 | 1.1 | 16.81 | 37.4% |
| C3-sft4 | SFT of A10, run 4 | 3.5 | 21.1 | 49.0 | 2.2 | 18.95 | 37.1% |
| C3-sft4_calc | C3-sft4, then the default pass | 18.0 | 13.6 | 33.5 | 1.1 | 16.55 | 37.4% |
| C4-sft1 | SFT of A10 | 7.0 | 22.4 | 42.0 | 0.0 | 17.86 | 37.1% |
| C4-sft1_calc | C4-sft1, then the default pass | 19.5 | 8.8 | 30.0 | 1.1 | 14.86 | 37.4% |
| C4-sft2 | SFT of A10, run 2 | 7.0 | 24.5 | 43.0 | 1.1 | 18.90 | 37.1% |
| C4-sft2_calc | C4-sft2, then the default pass | 17.0 | 7.5 | 24.5 | 0.0 | 12.25 | 37.4% |
| C4-sft3 | SFT of A10, run 3 | 5.0 | 22.4 | 49.5 | 2.2 | 19.79 | 37.1% |
| C4-sft3_calc | C4-sft3, then the default pass | 9.5 | 12.9 | 28.0 | 1.1 | 12.88 | 37.4% |
| C4-sft4 | SFT of A10, run 4 | 3.5 | 19.7 | 46.5 | 2.2 | 17.98 | 37.1% |
| C4-sft4_calc | C4-sft4, then the default pass | 7.5 | 10.9 | 30.0 | 1.1 | 12.37 | 37.4% |

## The four d12 pretrained on FineWeb (points 2 and 3)

Final score. One recipe, four pretraining runs. On E2, the score after the pass on its first checkpoint is the mean
of A15 and A24. The best checkpoint is the best among the first passes and the default passes of the base, which is
what a script with that base alone would package.

| d12 pretrained on FineWeb | Lineages | SFT of A10: mean (sd) | After the pass: mean (sd) | Change, lineage by lineage | Mean change | Best checkpoint |
|---|---|---|---|---|---|---|
| E2: first run | 5 | 19.40 (1.53) | 23.93 (2.30) | +4.78, +2.53, +3.89, +4.48, +6.98 | +4.53 | 26.65 |
| C2: second run (first rehearsal) | 4 | 19.76 (0.74) | 15.15 (1.22) | −5.11, −4.52, −2.54, −6.27 | −4.61 | 20.51 |
| C3: third run (this rehearsal) | 4 | 18.95 (0.44) | 15.07 (2.38) | −7.04, −3.32, −2.76, −2.40 | −3.88 | 19.57 |
| C4: fourth run (this rehearsal) | 4 | 18.63 (0.90) | 13.09 (1.21) | −3.00, −6.65, −6.91, −5.61 | −5.54 | 19.79 |

Mean over the lineages of each base, with the two other bases: B5 is the d12 pretrained on FineWeb, FineMath and
CodeParrot ([`../B_pretrain_mixtures/`](../B_pretrain_mixtures/)) and C1 the d14 pretrained on FineWeb
([`../C1_d14_candidate/`](../C1_d14_candidate/)).

| Base | Stage | Arith | GSM8K easy | Python math | MBPP easy | Final |
|---|---|---|---|---|---|---|
| E2: d12, FineWeb | SFT of A10 | 5.7 | 18.0 | 52.4 | 1.5 | 19.40 |
| C2: d12, FineWeb | SFT of A10 | 3.6 | 27.4 | 46.4 | 1.6 | 19.76 |
| C3: d12, FineWeb | SFT of A10 | 3.5 | 22.4 | 48.8 | 1.1 | 18.95 |
| C4: d12, FineWeb | SFT of A10 | 5.6 | 22.3 | 45.2 | 1.4 | 18.63 |
| B5: d12, FineWeb with math and code | SFT of A10 | 5.1 | 26.5 | 49.2 | 3.3 | 21.05 |
| C1: d14, FineWeb | SFT of A10 | 5.5 | 23.5 | 54.2 | 2.2 | 21.35 |
| E2: d12, FineWeb | After the default pass | 34.5 | 16.9 | 43.2 | 1.1 | 23.93 |
| C2: d12, FineWeb | After the default pass | 9.6 | 13.8 | 36.4 | 0.8 | 15.15 |
| C3: d12, FineWeb | After the default pass | 14.8 | 14.1 | 30.9 | 0.5 | 15.07 |
| C4: d12, FineWeb | After the default pass | 13.4 | 10.0 | 28.1 | 0.8 | 13.09 |
| B5: d12, FineWeb with math and code | After the default pass | 22.4 | 16.0 | 45.8 | 4.1 | 22.06 |
| C1: d14, FineWeb | After the default pass | 14.6 | 16.3 | 37.6 | 2.7 | 17.83 |

Differences of the final score between the four d12, with the p-value of the exact two-sided permutation test (126
splits with E2, where the smallest possible p is 0.008; 70 splits otherwise, smallest p 0.029). The eighteen tests are
descriptive: nothing was to be decided by them, and they are not corrected for multiple tests.

| Pair | SFT of A10 | p | After the pass | p | Change with the pass | p |
|---|---|---|---|---|---|---|
| E2 − C2 | −0.36 | 0.675 | +8.78 | 0.008 | +9.14 | 0.008 |
| E2 − C3 | +0.45 | 0.667 | +8.86 | 0.008 | +8.41 | 0.008 |
| E2 − C4 | +0.77 | 0.460 | +10.84 | 0.008 | +10.07 | 0.008 |
| C2 − C3 | +0.81 | 0.114 | +0.08 | 0.914 | −0.73 | 0.600 |
| C2 − C4 | +1.13 | 0.114 | +2.06 | 0.086 | +0.93 | 0.429 |
| C3 − C4 | +0.32 | 0.600 | +1.98 | 0.229 | +1.67 | 0.343 |

## Error analysis

One value per run; after the pass E2 has six, with A15 and A24 on its first checkpoint. The rates come from the
error analysis, whose math completions are regenerated on one GPU.

| Measure | E2 | C2 | C3 | C4 |
|---|---|---|---|---|
| Before the pass: calculator on arithmetic | 8.0%, 9.5%, 8.5%, 4.0%, 6.5% | 1.5%, 2.0%, 1.0%, 1.0% | 1.0%, 0.0%, 3.0%, 1.0% | 11.0%, 3.5%, 5.0%, 6.5% |
| Before the pass: arithmetic answers that loop | 18.0%, 13.0%, 12.0%, 20.0%, 8.0% | 6.0%, 11.5%, 11.5%, 7.0% | 15.5%, 29.0%, 15.5%, 19.0% | 25.0%, 13.0%, 23.0%, 27.0% |
| Before the pass: calculator on GSM8K | 7.5%, 9.5%, 10.2%, 10.9%, 11.6% | 8.2%, 8.2%, 10.2%, 8.2% | 6.8%, 4.1%, 6.8%, 7.5% | 6.1%, 4.1%, 7.5%, 5.4% |
| After the pass: calculator on arithmetic | 93.0%, 92.5%, 81.5%, 76.5%, 81.5%, 85.0% | 49.5%, 51.5%, 47.5%, 40.0% | 21.0%, 32.0%, 38.5%, 34.5% | 63.5%, 57.0%, 36.0%, 64.0% |
| After the pass: right answers among the calculator calls on arithmetic | 43.0%, 48.6%, 32.5%, 38.6%, 42.9%, 40.6% | 15.2%, 13.6%, 22.1%, 15.0% | 33.3%, 45.3%, 50.6%, 52.2% | 29.9%, 30.7%, 26.4%, 9.4% |
| After the pass: arithmetic answers that loop | 6.0%, 9.0%, 19.5%, 18.0%, 13.0%, 18.5% | 37.0%, 37.5%, 33.5%, 44.5% | 63.0%, 45.5%, 46.0%, 54.0% | 42.5%, 45.0%, 47.0%, 42.0% |
| After the pass: calculator on GSM8K | 96.6%, 95.2%, 96.6%, 96.6%, 97.3%, 98.6% | 91.8%, 95.9%, 97.3%, 95.2% | 94.6%, 94.6%, 95.9%, 95.2% | 92.5%, 97.3%, 96.6%, 96.6% |
| After the pass: right answers among the calculator calls on GSM8K | 14.8%, 15.7%, 16.9%, 22.5%, 14.7%, 17.9% | 11.1%, 14.9%, 15.4%, 12.9% | 12.9%, 15.1%, 14.9%, 14.3% | 9.6%, 8.4%, 14.1%, 12.7% |

## Losses

The pretraining losses are on the same validation documents, and the SFT losses on the same held-out rows.

| Measure | E2 | C2 | C3 | C4 |
|---|---|---|---|---|
| Pretraining validation bpb at the end | 1.0066 | 1.0065 | 1.0065 | 1.0065 |
| SFT held-out bpb before the SFT of A10 | 1.0620 | 1.0673 | 1.0736 | 1.0724 |
| SFT held-out bpb after the SFT of A10 | 0.2339 to 0.2343 | 0.2346 to 0.2347 | 0.2334 to 0.2338 | 0.2341 to 0.2347 |
| Held-out bpb of the pass mixture after the pass | 0.2576 to 0.2711 (A26, A28, A30) | 0.2582 to 0.2590 | 0.2562 to 0.2650 | 0.2589 to 0.2637 |

## Findings

1. **The script with two pretraining runs does what the submission needs** (point 1). It rebuilt the data, the
   tokenizer, two base models and sixteen checkpoints from an empty folder, and packaged the best one within budget
   with no data warning.
2. **The pass lowers the score on both new d12, in all eight lineages** (point 2): −3.88 on average on C3 and
   −5.54 on C4. Of the four d12 pretrained on FineWeb, the pass raises the mean on one (E2, +4.53) and lowers it
   on three (−4.61, −3.88, −5.54). By lineage it raises the score in 5 of 5 on E2 and in 0 of 12 on the
   three later runs.
3. **The first pass gives about the same score on every pretraining run** (point 3): 19.40, 19.76, 18.95 and 18.63 on the
   four d12. The standard deviation of these four means is 0.49, and the standard deviation over the lineages of
   one base is 0.44 to 1.53: the pretraining run adds little to the noise of the final score at this stage. No two
   d12 differ (p from 0.114 to 0.675), and the 17 runs span 17.65 to 21.87. The subsets differ more (finding 6).
4. **After the pass the three later runs agree with each other and not with E2:** 15.15, 15.07 and 13.09, against
   23.93. Their best checkpoints are 20.51, 19.57 and 19.79, against 26.65. No difference between two of
   the three later runs has p below 0.05 at any stage.
5. **On the three later runs the pass fails in the same way.** After it, 33.5% to 63.0% of the arithmetic
   answers loop (6.0% to 19.5% on E2), and the model calls the calculator on 21.0% to 64.0% of the
   arithmetic questions (76.5% to 93.0% on E2). On GSM8K it moves from written solutions to calculator
   solutions (91.8% to 97.3% of the problems), which are right in 8.4% to 15.4% of the calls,
   and accuracy falls by 8.3 to 13.6 points. Python_math falls by 10.0 to 17.9 points
   (9.2 on E2). Arithmetic gains 6.0 to 11.2 points, against 28.9 on E2.
6. **E2 differs from the three later runs before the pass as well.** After the SFT of A10 it has the lowest GSM8K
   accuracy of the four (18.0%, against 27.4%, 22.4%, 22.3%) and the highest python_math accuracy
   (52.4%, against 46.4%, 48.8%, 45.2%), for the same final score.
7. **The losses do not tell the four runs apart.** Pretraining ends at 1.0066, 1.0065, 1.0065 and
   1.0065 bpb, and the SFT of A10 between 0.2334 and 0.2347 on the three later runs (0.2339 to 0.2343
   on E2).
8. **Choosing the checkpoint inside the script decided the outcome again.** Had the script always applied the pass,
   it would have packaged a checkpoint of 11.65 to 16.81. It packaged 19.79.
9. **Observation made after the run: the two other recipes are above all four d12 on FineWeb at the first pass.**
   The first pass averages 21.05 on B5 and 21.35 on C1, against 18.63 to 19.76 on the four d12. From the
   four means (19.18 on average, standard deviation 0.49), a fifth run of the recipe would fall in 17.42 to
   20.95 with 95% probability, if the means are normal. B5 is just above this range and C1 is 0.41 above it.
   Each of them is one pretraining run, and this comparison was not planned.

## Limits

- **Four pretraining runs of the d12 on FineWeb do not make a rate.** The pass helped on one of four. The exact 95%
  interval for the share of runs on which it helps is 0.6% to 81%.
- **The score of the selected checkpoint is optimistic.** It is the best of sixteen on the 638 validation problems.
  The mean of the eight first passes of C3 and C4 is 18.79.
- **B5 and C1 are still single pretraining runs**, so finding 9 does not rank the recipes.
- **Eighteen descriptive tests without correction** in the table above. With four pairs, the sign-flip test on the
  change with the pass on one base cannot give less than p = 0.125.

## What this changes

- **By the rule set before the run, the script is ready:** (1) holds, and the final run uses it unchanged.
- **The score to expect from the final run is about 20.** The best first pass was 20.51, 19.57 and 19.79 on the
  three later runs. A score near 26.65 needs one of its two d12 to behave like E2, which one run of four did.
- **Not decided:** whether to run the final now, or first to compare the pretraining recipes with more than one
  pretraining run each, or to test other second passes on the three later runs. [`PLAN.md`](../PLAN.md) lists the
  options. A new comparison is written there before any run.
