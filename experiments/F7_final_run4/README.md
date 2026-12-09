# F7 and F8: the final run of round 9, the run of the submission (9 Dec 2026)

- **Question**, set before the run in [`PLAN.md`](../PLAN.md) (rule (c) of round 9): the final script with the
  second passes `s` and `st`, which qualified in the test of round 9, is run once from scratch on an empty folder.
  Its package replaces the submission of round 8 if the run ends cleanly and the package, evaluated on one GPU,
  scores above 27.78.
- **Answer: yes.** The package of this run is the submission: `sft:d12_final_b2_sft3_s` (F8-sft3_s, an `s` second pass),
  35.35 on validation, 35.31 when the package is evaluated on one GPU, 36.88% of B.
- **Setup:** [`slurm/rehearsal.sh`](../../slurm/rehearsal.sh) runs [`runs/experiment.sh`](../../runs/experiment.sh) at
  commit `ffcccda` on an empty `NANOCHAT_BASE_DIR` on the scratch disk. Twice, a d12 pretrained on the mixture of B5
  (web 50%, math 30%, code 20%; 2,520 steps, the command of the three earlier final runs), and four lineages from
  it: the first pass of round 8 (with `metamathqa_fwd`), then from that checkpoint two second passes at half the
  default learning rate: `s` (`gsm8k_short:35,mbpp:8,tinygsm:1`, the GSM8K problems with one or two calculator
  calls) and `st` (`gsm8k_short:35,mbpp:8,tinygsm_one:0.175`, the same with one-operation TinyGSM programs).
  24 checkpoints evaluated, the best one packaged.
- **Names:** F7 is the first d12 of the script (`d12_final_b1` on the cluster, results `b1_*`) and F8 the second
  (`d12_final_b2`, `b2_*`). With B5, B6 and F1 to F6 they are ten pretraining runs of one command.
- **Cost:** 2.817e18 FLOPs, 93.9% of B: 1.022e18 for each pretraining run and 9.656e16 for each lineage
  (7.060e16 for the first pass, 1.339e16 for `s` and 1.258e16 for `st`). A checkpoint costs
  36.4% of B after the first pass and 36.9% after a second pass. This run trains the submission, so it is
  not counted in the exploration compute.
- **Jobs** (5240774 to 5240776): 1 h 04 min for the data build and its check, then 2 h 28 min on 4 L40S GPUs
  for the script, of which 40.7 and 40.6 minutes for the two pretraining runs, then 12 minutes for
  the error analyses. The log of the script has 8,792 lines, none of them an error.
- **Files here:** as in [`../F5_final_run3/`](../F5_final_run3/). `F7-d12_final_b1.pretrain.txt` and
  `F8-d12_final_b2.pretrain.txt` keep the settings, the validation lines and a few training steps of the two
  pretraining logs. For each checkpoint, `<base>-<name>.json` is the official evaluation,
  `<base>-<name>.analysis.{json,txt}` the error analysis and `<base>-<name>.sft.txt` the settings and validation
  lines of the SFT log. `selection.json` is the choice among the 24, `package_eval.json` the evaluation of the
  package, `package/` the data card, the data manifest and the index that the package holds next to the model,
  `data_check.txt` the lines of the data job about the builds and the check, and `answer_length.{json,txt}` the
  counts of [`analysis/answer_length.py`](../../analysis/answer_length.py) on the saved answers.

## The rule

- **The run ended cleanly.** The script ran to the end without a manual step; its last lines are the evaluation of
  the package: `status: OK, within budget`, C_total 1.1064e18 FLOPs,
  36.88% of B. The data manifest of the package lists the ten sources in the lineage of the
  selected checkpoint and no problem (`"problems": []`), and the ten have the fingerprints of
  [`configs/data/experiment_fingerprints.json`](../../configs/data/experiment_fingerprints.json). The eleventh source
  of the record, `tinygsm_one`, is read by the pass `st` only. The tokenizer files are those of the earlier final
  runs (same MD5). The script packaged the best of its 24 checkpoints: `sft:d12_final_b2_sft3_s` (F8-sft3_s),
  35.35. The runner in the package is `runs/experiment.sh` of the commit, byte for byte.
- **The package scores 35.31 on one GPU**, above 27.78. Against the evaluation of the script on four GPUs:
  the same number of right answers of 638 (2 fewer in arithmetic, 1 fewer in GSM8K, 3 more in python_math).
- **The test of round 9 is what changed the script** ([`../F3_F6_round9/`](../F3_F6_round9/)): on 16 first-pass
  checkpoints of four pretrained models, `s` is +2.37 above the second pass of round 8 and `st` +1.31.

## The data check

`data_check.txt` holds the lines of the data job.

- **The build on the scratch disk differed once more for CodeParrot only.** Ten sources came out with the
  fingerprints of the record, the two new ones among them (`gsm8k_short` `ec5e8a079505`, `tinygsm_one`
  `49d1a2b6f306`). CodeParrot came out with `00fd9e700dc9`, as in every build on that disk, with the same counts.
- **The rebuild on the local disk is the build of the record.** The check built CodeParrot again with the standard
  pipeline in a temporary folder on the local disk of the node (blocks of 4,096 bytes): fingerprint `e67c4bd81119`.
  One rebuild was enough. The cause is in [`../F1_final_run/`](../F1_final_run/). The course staff confirmed on
  8 December that this is the fingerprint to keep.

## Scores (official evaluation, accuracy in %)

| Run | Post-training | Arith | GSM8K easy | Python math | MBPP easy | Final | C_total |
|---|---|---|---|---|---|---|---|
| F7-sft1 | First pass | 7.0 | 19.0 | 57.5 | 3.3 | 21.71 | 36.4% |
| F7-sft1_s | F7-sft1, then `s` | 29.0 | 21.8 | 56.5 | 2.2 | 27.37 | 36.9% |
| F7-sft1_st | F7-sft1, then `st` | 32.0 | 25.9 | 55.5 | 2.2 | 28.89 | 36.9% |
| F7-sft2 | First pass, run 2 | 5.5 | 19.0 | 53.0 | 3.3 | 20.21 | 36.4% |
| F7-sft2_s | F7-sft2, then `s` | 27.5 | 21.8 | 56.0 | 2.2 | 26.87 | 36.9% |
| F7-sft2_st | F7-sft2, then `st` | 33.0 | 25.2 | 56.5 | 2.2 | 29.22 | 36.9% |
| F7-sft3 | First pass, run 3 | 8.5 | 19.0 | 50.5 | 2.2 | 20.06 | 36.4% |
| F7-sft3_s | F7-sft3, then `s` | 36.5 | 25.2 | 60.5 | 2.2 | 31.09 | 36.9% |
| F7-sft3_st | F7-sft3, then `st` | 28.0 | 21.8 | 56.5 | 1.1 | 26.84 | 36.9% |
| F7-sft4 | First pass, run 4 | 9.5 | 21.8 | 51.0 | 1.1 | 20.84 | 36.4% |
| F7-sft4_s | F7-sft4, then `s` | 33.5 | 19.7 | 56.0 | 1.1 | 27.58 | 36.9% |
| F7-sft4_st | F7-sft4, then `st` | 34.0 | 21.1 | 59.5 | 3.3 | 29.47 | 36.9% |
| F8-sft1 | First pass | 7.0 | 19.7 | 43.0 | 4.4 | 18.53 | 36.4% |
| F8-sft1_s | F8-sft1, then `s` | 51.0 | 29.9 | 50.0 | 4.4 | 33.83 | 36.9% |
| F8-sft1_st | F8-sft1, then `st` | 37.5 | 21.8 | 52.5 | 1.1 | 28.22 | 36.9% |
| F8-sft2 | First pass, run 2 | 11.0 | 16.3 | 46.5 | 2.2 | 19.01 | 36.4% |
| F8-sft2_s | F8-sft2, then `s` | 55.0 | 17.0 | 50.0 | 2.2 | 31.05 | 36.9% |
| F8-sft2_st | F8-sft2, then `st` | 46.5 | 21.8 | 54.5 | 5.5 | 32.07 | 36.9% |
| F8-sft3 | First pass, run 3 | 6.5 | 20.4 | 51.0 | 4.4 | 20.58 | 36.4% |
| F8-sft3_s | F8-sft3, then `s` | 66.0 | 20.4 | 49.5 | 5.5 | 35.35 | 36.9% |
| F8-sft3_st | F8-sft3, then `st` | 40.5 | 20.4 | 52.5 | 4.4 | 29.45 | 36.9% |
| F8-sft4 | First pass, run 4 | 8.0 | 20.4 | 50.0 | 1.1 | 19.88 | 36.4% |
| F8-sft4_s | F8-sft4, then `s` | 56.5 | 21.1 | 48.0 | 3.3 | 32.22 | 36.9% |
| F8-sft4_st | F8-sft4, then `st` | 38.5 | 19.0 | 54.5 | 2.2 | 28.56 | 36.9% |

## The two d12

Final score. The best checkpoint is the best of the twelve of the base.

| d12 | First pass: mean (sd) | `s`: mean (sd) | Change, lineage by lineage | Mean | `st`: mean (sd) | Change, lineage by lineage | Mean | Best checkpoint |
|---|---|---|---|---|---|---|---|---|
| F7 | 20.71 (0.75) | 28.23 (1.93) | +5.66, +6.66, +11.03, +6.74 | +7.52 | 28.60 (1.20) | +7.18, +9.01, +6.78, +8.63 | +7.90 | 31.09 |
| F8 | 19.50 (0.91) | 33.11 (1.88) | +15.30, +12.05, +14.77, +12.34 | +13.62 | 29.57 (1.74) | +9.69, +13.06, +8.88, +8.68 | +10.08 | 35.35 |

Mean over the four lineages, subset by subset:

| d12 | Stage | Arith | GSM8K easy | Python math | MBPP easy | Final |
|---|---|---|---|---|---|---|
| F7 | First pass | 7.6 | 19.7 | 53.0 | 2.5 | 20.71 |
| F7 | `s` second pass | 31.6 | 22.1 | 57.2 | 1.9 | 28.23 |
| F7 | `st` second pass | 31.8 | 23.5 | 57.0 | 2.2 | 28.60 |
| F8 | First pass | 8.1 | 19.2 | 47.6 | 3.0 | 19.50 |
| F8 | `s` second pass | 57.1 | 22.1 | 49.4 | 3.8 | 33.11 |
| F8 | `st` second pass | 40.8 | 20.7 | 53.5 | 3.3 | 29.57 |

## The length of the answers

Counts of [`analysis/answer_length.py`](../../analysis/answer_length.py) on the saved answers of the eight
checkpoints of each stage; the columns are those of [`../F3_F6_round9/`](../F3_F6_round9/README.md).

| Checkpoints | Arithmetic: right | Wrong after a right first call | No call | One call (right) | Two calls (right) | gsm8k_easy: three calls or more | Two calls (right) | python_math: one operation (right) |
|---|---|---|---|---|---|---|---|---|
| First pass (8) | 8.6% | 6.6% | 85.2% | 2.6% (68.3%) | 6.6% (18.9%) | 3.9% | 1.7% (10.0%) | 84.6% (59.0%) |
| `s` (8) | 44.6% | 19.2% | 15.1% | 47.1% (69.9%) | 34.2% (27.1%) | 18.2% | 65.2% (30.0%) | 82.2% (63.8%) |
| `st` (8) | 35.9% | 29.8% | 11.8% | 36.1% (58.2%) | 47.6% (27.2%) | 17.3% | 70.2% (28.5%) | 94.8% (58.3%) |

## The six d12 that have these second passes

F3 to F6 got them in the test of round 9, from first passes of earlier runs.

| Pretraining run | Where its SFT ran | First pass, mean | `s`, mean | `st`, mean | Arithmetic after `s` | Best `s` or `st` checkpoint |
|---|---|---|---|---|---|---|
| F3 | second final run (2 Dec); test of round 9 | 22.68 | 31.38 | 29.46 | 55.8% | 32.23 |
| F4 | second final run (2 Dec); test of round 9 | 20.92 | 29.39 | 28.53 | 41.0% | 31.83 |
| F5 | final run of round 8; test of round 9 | 21.80 | 29.01 | 28.34 | 36.5% | 30.18 |
| F6 | final run of round 8; test of round 9 | 20.67 | 27.84 | 27.06 | 31.5% | 29.77 |
| F7 | final run of round 9 (this run) | 20.71 | 28.23 | 28.60 | 31.6% | 31.09 |
| F8 | final run of round 9 (this run) | 19.50 | 33.11 | 29.57 | 57.1% | 35.35 |

## Findings

- **The selected checkpoint comes from the second d12.** With `s`, F8 averages 33.11 and F7 28.23; the
  six best checkpoints of the run are the four `s` lineages of F8, one `st` lineage of F8 and one `s` lineage of
  F7. The two d12 come from the same pretraining command and end at validation losses of 0.9804 and 0.9808
  bits per byte.
- **F8 is ahead on arithmetic and behind on python_math.** After `s`, arithmetic is 31.6% on F7 and
  57.1% on F8, python_math 57.2% and 49.4%, and gsm8k_easy 22.1% and
  22.1%. The selected checkpoint calls the calculator on 85.5% of the arithmetic questions and
  is right in 75.4% of those answers. Of the six d12 that have `s`, two (F3 and F8) are above 55% on
  arithmetic and four are between 31% and 41%.
- **`s` and `st` trade places between the two d12.** On F7, `st` is +0.38 against `s`; on F8,
  −3.54. The test of round 9 had `s` ahead of `st` by 1.06 over four models.
- **Both passes raise every first pass**: by +10.57 (`s`) and
  +8.99 (`st`) on average over the eight lineages.

## Limits

- **The score of the selected checkpoint is optimistic.** It is the best of 24 on the 638 validation problems. The
  mean of the eight `s` checkpoints of this run is 30.67, that of the eight `st` 29.09, and
  that of the four `s` lineages of F8 33.11.
- **The script was run once with these settings.** Its two d12 differ by 4.89 points after `s`:
  another run can select a lower or a higher checkpoint. Over the six d12 that have `s`, its mean goes from
  27.84 to 33.11.
- **The rule compares two best-of-24 scores**, one from each script; the paired test of round 9 is the evidence
  that the new second passes are better.

## What this changes

- **The package of this run is the submission**, by the rule written before the run. The package of round 8
  ([`../F5_final_run3/`](../F5_final_run3/)) is replaced, and its run now counts as exploration.
- **The script is not run again** for a higher score; the test of round 10
  ([`../F3_F6_round10/`](../F3_F6_round10/)) found no better second pass.
- **The report** takes the numbers of this run ([`report/make_assets.py`](../../report/make_assets.py)).
