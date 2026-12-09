# F5 and F6: the final run of round 8, the run of the submission of 8 Dec 2026

> **Update of 9 Dec:** the package of this run was the submission until round 9. The final run of round 9
> ([`../F7_final_run4/`](../F7_final_run4/)) replaced it, by a rule written before that run, and this run now counts
> as exploration. The text below is the one of 8 Dec.

- **Question**, set before the run in [`PLAN.md`](../PLAN.md): the script of the branch, with the new SFT settings,
  is run once from scratch on an empty folder. Its package replaces the submission of 2 Dec if (a) the run ends
  cleanly, (b) the package scores above 27.37 on one GPU, the score of the package of 2 Dec, and (c) the paired
  test on F3 and F4 finds the new settings above the old ones on both.
- **Answer: yes.** The three conditions hold. The package of this run is the submission: `sft:d12_final_b1_sft3_g12`
  (F5-sft3_g12, a `g12` second pass), 29.04 on validation, 27.78 when the package is evaluated on one GPU,
  36.99% of B.
- **Setup:** [`slurm/rehearsal.sh`](../../slurm/rehearsal.sh) runs [`runs/experiment.sh`](../../runs/experiment.sh) at
  commit `ead7e8a` on an empty `NANOCHAT_BASE_DIR` on the scratch disk. Twice, a d12 pretrained on the mixture of B5
  (web 50%, math 30%, code 20%; 2,520 steps, the command of the two earlier final runs), and four lineages from it:
  the first pass of A10 with `metamathqa_fwd` in the place of `metamathqa`, then from that checkpoint two second
  passes at half the default learning rate, with 12 (`g12`) and with 16 (`g16`) passes over GSM8K. 24 checkpoints
  evaluated, the best one packaged.
- **Names:** F5 is the first d12 of the script (`d12_final_b1` on the cluster, results `b1_*`) and F6 the second
  (`d12_final_b2`, `b2_*`). With B5, B6 and F1 to F4 they are eight pretraining runs of one command.
- **Cost:** 2.908e18 FLOPs, 96.9% of B: 1.022e18 for each pretraining run and 1.079e17 for each lineage
  (7.060e16 for the first pass, 1.663e16 for `g12` and 2.069e16 for `g16`). A checkpoint costs
  36.4% of B after the first pass, 37.0% after `g12` and 37.1% after `g16`. This
  run trains the submission, so it is not counted in the exploration compute.
- **Jobs** (5233480 to 5233482): 1 h 12 min for the data build and its check, then 2 h 29 min on 4 L40S GPUs
  for the script, of which 40.8 and 40.9 minutes for the two pretraining runs, then 12 minutes for
  the error analyses. The log of the script has 9,000 lines, none of them an error.
- **Files here:** as in [`../F3_final_run2/`](../F3_final_run2/). `F5-d12_final_b1.pretrain.txt` and
  `F6-d12_final_b2.pretrain.txt` keep the settings, the validation lines and a few training steps of the two
  pretraining logs. For each checkpoint, `<base>-<name>.json` is the official evaluation,
  `<base>-<name>.analysis.{json,txt}` the error analysis and `<base>-<name>.sft.txt` the settings and validation
  lines of the SFT log. `selection.json` is the choice among the 24, `package_eval.json` the evaluation of the
  package, `package/` the data card, the data manifest and the index that the package holds next to the model, and
  `data_check.txt` the lines of the data job about the builds and the check.

## The three conditions

- **(a) The run ended cleanly.** The script ran to the end without a manual step; its last lines are the evaluation
  of the package: `status: OK, within budget`, C_total 1.1096e18 FLOPs,
  36.99% of B. The data manifest of the package lists the nine sources in the lineage of
  the selected checkpoint and no problem (`"problems": []`), and the nine have the fingerprints of
  [`configs/data/experiment_fingerprints.json`](../../configs/data/experiment_fingerprints.json). The tokenizer files
  are those of the second final run (same MD5). The script packaged the best of its 24 checkpoints:
  `sft:d12_final_b1_sft3_g12` (F5-sft3_g12), 29.04.
- **(b) The package scores 27.78 on one GPU**, above 27.37. Against the evaluation of the script on four
  GPUs: 7 fewer right answers of 638 (4 fewer in arithmetic, 2 fewer in GSM8K, 1 more in python_math, 2 fewer in MBPP). The earlier runs showed the same kind of gap (27.88 and 27.37, 24.08 and 23.41).
- **(c) The paired test agrees** ([`../F3_F4_round8/`](../F3_F4_round8/)): the better of `g12` and `g16` averages
  28.45 on F3 and 29.01 on F4, against 25.33 and 25.61 for the settings of 2 Dec.

## The data check

`data_check.txt` holds the lines of the data job.

- **The build on the scratch disk differed once more.** Eight sources came out with the fingerprints of the record,
  `metamathqa_fwd` among them (`a8634883a4a0`, the build of Georgi's machine and of the paired test). CodeParrot
  came out with `00fd9e700dc9`, as in every build on that disk, with the same counts.
- **The rebuild on the local disk is the build of the record.** The check built CodeParrot again with the standard
  pipeline in a temporary folder on the local disk of the node (blocks of 4,096 bytes): fingerprint `e67c4bd81119`.
  One rebuild was enough. The cause is in [`../F1_final_run/`](../F1_final_run/).

## Scores (official evaluation, accuracy in %)

| Run | Post-training | Arith | GSM8K easy | Python math | MBPP easy | Final | C_total |
|---|---|---|---|---|---|---|---|
| F5-sft1 | Filtered first pass | 10.0 | 21.8 | 51.0 | 3.3 | 21.52 | 36.4% |
| F5-sft1_g12 | F5-sft1, then `g12` | 42.0 | 21.8 | 50.0 | 1.1 | 28.72 | 37.0% |
| F5-sft1_g16 | F5-sft1, then `g16` | 36.0 | 21.8 | 50.0 | 1.1 | 27.22 | 37.1% |
| F5-sft2 | Filtered first pass, run 2 | 13.5 | 22.4 | 50.0 | 0.0 | 21.49 | 36.4% |
| F5-sft2_g12 | F5-sft2, then `g12` | 37.0 | 17.0 | 50.0 | 1.1 | 26.28 | 37.0% |
| F5-sft2_g16 | F5-sft2, then `g16` | 36.0 | 21.1 | 48.5 | 2.2 | 26.95 | 37.1% |
| F5-sft3 | Filtered first pass, run 3 | 11.5 | 23.1 | 53.0 | 4.4 | 23.01 | 36.4% |
| F5-sft3_g12 | F5-sft3, then `g12` | 43.0 | 21.8 | 47.0 | 4.4 | 29.04 | 37.0% |
| F5-sft3_g16 | F5-sft3, then `g16` | 35.0 | 21.1 | 52.0 | 3.3 | 27.85 | 37.1% |
| F5-sft4 | Filtered first pass, run 4 | 9.5 | 19.7 | 54.5 | 1.1 | 21.21 | 36.4% |
| F5-sft4_g12 | F5-sft4, then `g12` | 37.0 | 19.7 | 51.0 | 4.4 | 28.03 | 37.0% |
| F5-sft4_g16 | F5-sft4, then `g16` | 39.5 | 19.0 | 52.5 | 1.1 | 28.04 | 37.1% |
| F6-sft1 | Filtered first pass | 9.0 | 21.8 | 50.0 | 3.3 | 21.02 | 36.4% |
| F6-sft1_g12 | F6-sft1, then `g12` | 25.0 | 17.7 | 51.5 | 0.0 | 23.55 | 37.0% |
| F6-sft1_g16 | F6-sft1, then `g16` | 27.5 | 21.8 | 55.0 | 3.3 | 26.89 | 37.1% |
| F6-sft2 | Filtered first pass, run 2 | 12.0 | 23.8 | 49.0 | 1.1 | 21.48 | 36.4% |
| F6-sft2_g12 | F6-sft2, then `g12` | 29.0 | 16.3 | 52.5 | 1.1 | 24.73 | 37.0% |
| F6-sft2_g16 | F6-sft2, then `g16` | 31.0 | 19.0 | 50.5 | 1.1 | 25.41 | 37.1% |
| F6-sft3 | Filtered first pass, run 3 | 10.5 | 19.7 | 48.5 | 1.1 | 19.96 | 36.4% |
| F6-sft3_g12 | F6-sft3, then `g12` | 24.0 | 19.0 | 49.5 | 2.2 | 23.69 | 37.0% |
| F6-sft3_g16 | F6-sft3, then `g16` | 24.0 | 18.4 | 51.0 | 4.4 | 24.44 | 37.1% |
| F6-sft4 | Filtered first pass, run 4 | 11.5 | 21.8 | 45.5 | 2.2 | 20.24 | 36.4% |
| F6-sft4_g12 | F6-sft4, then `g12` | 29.0 | 17.7 | 53.5 | 2.2 | 25.60 | 37.0% |
| F6-sft4_g16 | F6-sft4, then `g16` | 20.5 | 21.1 | 53.0 | 3.3 | 24.47 | 37.1% |

## The two d12

Final score. The best checkpoint is the best of the twelve of the base.

| d12 | First pass: mean (sd) | `g12`: mean (sd) | Change, lineage by lineage | Mean | `g16`: mean (sd) | Change, lineage by lineage | Mean | Best checkpoint |
|---|---|---|---|---|---|---|---|---|
| F5 | 21.80 (0.81) | 28.02 (1.23) | +7.20, +4.79, +6.03, +6.82 | +6.21 | 27.51 (0.51) | +5.70, +5.46, +4.84, +6.83 | +5.71 | 29.04 |
| F6 | 20.67 (0.70) | 24.39 (0.96) | +2.53, +3.25, +3.73, +5.35 | +3.72 | 25.30 (1.15) | +5.88, +3.93, +4.48, +4.23 | +4.63 | 26.89 |

Mean over the four lineages, subset by subset:

| d12 | Stage | Arith | GSM8K easy | Python math | MBPP easy | Final |
|---|---|---|---|---|---|---|
| F5 | First pass, filtered | 11.1 | 21.8 | 52.1 | 2.2 | 21.80 |
| F5 | `g12` second pass | 39.8 | 20.1 | 49.5 | 2.7 | 28.02 |
| F5 | `g16` second pass | 36.6 | 20.7 | 50.8 | 1.9 | 27.51 |
| F6 | First pass, filtered | 10.8 | 21.8 | 48.2 | 1.9 | 20.67 |
| F6 | `g12` second pass | 26.8 | 17.7 | 51.8 | 1.4 | 24.39 |
| F6 | `g16` second pass | 25.8 | 20.1 | 52.4 | 3.0 | 25.30 |

## Error analysis

The first column counts the 800 arithmetic answers of the four lineages; the rates are means over the four. They
come from the error analysis, whose math completions are regenerated on one GPU.

| d12 | Stage | Opens with "To solve this problem" | Calculator on arithmetic | Right among those calls | Arithmetic answers that loop | Calculator on GSM8K | Right among those calls |
|---|---|---|---|---|---|---|---|
| F5 | First pass, filtered | 11 of 800 | 22.9% | 36.3% | 8.0% | 6.6% | 5.0% |
| F5 | `g12` second pass | 0 of 800 | 82.8% | 46.3% | 2.1% | 96.8% | 18.8% |
| F5 | `g16` second pass | 0 of 800 | 85.2% | 42.3% | 1.6% | 98.1% | 21.0% |
| F6 | First pass, filtered | 0 of 800 | 32.1% | 27.0% | 9.0% | 5.6% | 5.0% |
| F6 | `g12` second pass | 0 of 800 | 92.1% | 28.9% | 3.6% | 96.3% | 17.8% |
| F6 | `g16` second pass | 0 of 800 | 94.2% | 26.7% | 3.5% | 98.0% | 19.6% |

## The four d12 that have these settings

F3 and F4 are the d12 of the second final run, with the SFT of the paired test. The last column is the best of the
twelve checkpoints that the script of 2 Dec trained from the same d12.

| Pretraining run | Run of the script | First pass, mean | `g12`, mean | `g16`, mean | Best of its `g12` and `g16` checkpoints | Best with the settings of 2 Dec |
|---|---|---|---|---|---|---|
| F3 | second final run (2 Dec), SFT redone in the paired test | 22.68 | 28.45 | 27.70 | 29.04 | 27.88 |
| F4 | second final run (2 Dec), SFT redone in the paired test | 20.92 | 27.29 | 29.01 | 31.00 | 27.42 |
| F5 | final run of round 8 | 21.80 | 28.02 | 27.51 | 29.04 | not trained |
| F6 | final run of round 8 | 20.67 | 24.39 | 25.30 | 26.89 | not trained |

## Findings

- **Both second passes raise the score in all 16 lineages** (table of the two d12 above).
- **F6 is the lowest of the four d12 that have these settings**: 24.39 after `g12` and 25.30 after `g16`, against
  27.29 to 28.45 and 27.51 to 29.01 on the three others. After the first pass it is close to them (20.67 against
  20.92 to 22.68).
- **The difference is in arithmetic, and in the calls that are right.** After `g12`, arithmetic is at 26.8% on F6
  and 39.8% on F5. F6 calls the calculator more often on arithmetic questions (92.1% against 82.8%), and fewer of
  its calls are right (28.9% against 46.3%). The other subsets are within 2.5 points.
- **The pretraining loss does not tell the two apart**: validation bpb 0.9804 for F5 and 0.9806 for F6 (0.9805
  and 0.9804 for F3 and F4).
- **The selected checkpoint does not use the template.** None of the 200 arithmetic answers of F5-sft3_g12 opens
  with "To solve this problem" (173 for the checkpoint packaged on 2 Dec), and 169 call the calculator (116). In
  this run the template opens 11 of the 1,600 arithmetic answers of the first passes and none after a second pass.
- **On the d12 of 2 Dec the same settings select higher**: the best `g12` or `g16` checkpoint scores 29.04 on F3
  and 31.00 on F4, where the script of 2 Dec selected 27.88 and 27.42. Those checkpoints come from the paired
  test, not from one run of the script from scratch, so they are not a submission.

## Limits

- **The score of the selected checkpoint is optimistic.** It is the best of 24 on the 638 validation problems. The
  mean of the eight `g12` checkpoints of this run is 26.20 and that of the eight `g16`
  26.41.
- **Condition (b) compares two best-of-24 scores**, one from each script. Alone it would be weak evidence; the rule
  asks for the paired test as well.
- **The script was run once with these settings.** Its two d12 differ by 3.63
  points after `g12`: another run can select a lower or a higher checkpoint.

## What this changes

- **The package of this run is the submission**, by the rule written before the run. The package of 2 Dec
  ([`../F3_final_run2/`](../F3_final_run2/)) is replaced, and its run now counts as exploration.
- **The script is not run again** for a higher score.
- **The report** takes the numbers of this run ([`report/make_assets.py`](../../report/make_assets.py)).
