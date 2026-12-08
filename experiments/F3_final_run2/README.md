# F3 and F4: the second final run, the run of the submission of 2 Dec 2026

> **Update of 8 Dec:** the package of this run was the submission until round 8. The final run of round 8
> ([`../F5_final_run3/`](../F5_final_run3/)) replaced it, by a rule written before that run, and this run now counts
> as exploration. The text below is the one of 2 Dec.

- **Question**, set before the run in [`PLAN.md`](../PLAN.md): the final script, with a check of the built data and no
  other change, is run once from scratch on an empty folder. If the run ends as the second rehearsal did (the script
  runs to `OK, within budget` with no manual step and no data warning, the rebuilt data and tokenizer are identical
  to those of the team folder, and the best checkpoint is packaged), its package is the submission, whether its
  score is above or below that of the first final run (24.08).
- **Answer: yes.** The four conditions hold. The package of this run is the submission: `sft:d12_final_b1_sft1_lr04`
  (F3-sft1_lr04, an `lr04` second pass), 27.88 on validation, 27.37 when the package is evaluated on one GPU,
  37.39% of B.
- **Setup:** [`slurm/rehearsal.sh`](../../slurm/rehearsal.sh) runs [`runs/experiment.sh`](../../runs/experiment.sh) at
  commit `b3b5f50` on an empty `NANOCHAT_BASE_DIR` on the scratch disk. The training commands are those of the first
  final run ([`../F1_final_run/`](../F1_final_run/)): twice, a d12 pretrained on the mixture of B5 (web 50%, math
  30%, code 20%; 2,520 steps), four lineages from it (the SFT of A10, then from that checkpoint the default second
  pass and `lr04`, the same pass at half its learning rate), 24 checkpoints evaluated, the best one packaged. The
  one addition is the data check after the data build ([`scripts/check_data.py`](../../scripts/check_data.py)).
- **Names:** F3 is the first d12 of the script (`d12_final_b1` on the cluster, results `b1_*`) and F4 the second
  (`d12_final_b2`, `b2_*`). With B5, B6, F1 and F2 they are six pretraining runs of one command.
- **Cost:** 2.908e18 FLOPs, 96.9% of B: 1.022e18 for each pretraining run and 1.079e17 for each lineage
  (9.088e16 for the first pass and 8.520e15 for each second pass). A checkpoint costs 37.1% of B after the
  first pass and 37.4% after either second pass. This run trains the submission, so it is not counted in
  the exploration compute.
- **Jobs** (5172298 to 5172300): 1 h 02 min for the data build and its check, then 2 h 32 min on 4 L40S GPUs
  for the script, of which 40.8 and 40.7 minutes for the two pretraining runs, then 13 minutes for
  the error analyses. The log of the script has 9,000 lines, none of them an error.
- **An earlier submission of this run stopped at its data step** (jobs 5169919 to 5169921, commit `f0ef626`). The
  first version of the check rebuilt a differing source in place, on the scratch disk. CodeParrot came back with
  the same differing fingerprint twice, the check failed, and the two other jobs were cancelled: nothing was
  trained. That is how we learned that the document depends on the disk and not on chance
  ([`../F1_final_run/`](../F1_final_run/), `spill_replay.txt`). The check was changed to rebuild on the local disk
  (commit `b3b5f50`) and the run was submitted again.
- **Files here:** as in [`../F1_final_run/`](../F1_final_run/). `F3-d12_final_b1.pretrain.txt` and
  `F4-d12_final_b2.pretrain.txt` keep the settings, the validation lines and a few training steps of the two
  pretraining logs. For each checkpoint, `<base>-<name>.json` is the official evaluation,
  `<base>-<name>.analysis.{json,txt}` the error analysis and `<base>-<name>.sft.txt` the settings and validation
  lines of the SFT log. `selection.json` is the choice among the 24, `package_eval.json` the evaluation of the
  package, `package/` the data card, the data manifest and the index that the package holds next to the model, and
  `data_check.txt` the lines of the data job about the builds and the check.

## The four conditions

- **The script ran to the end without a manual step.** The last lines of the job are the evaluation of the package:
  `status: OK, within budget`, C_total 1.1218e18 FLOPs, 37.39% of B.
- **No data warning.** The data manifest of the package lists the nine sources in the lineage of the selected
  checkpoint and no problem (`"problems": []`).
- **The script packaged the best of its 24 checkpoints:** `sft:d12_final_b1_sft1_lr04` (F3-sft1_lr04), 27.88.
  The package evaluated on one GPU scores 27.37:
  3 fewer right answers of 638 (2 more in arithmetic, 3 fewer in GSM8K, 2 fewer in python_math).
  The evaluations of the script run on four GPUs, and the earlier runs showed the same kind of gap (20.51 and
  20.13, 19.79 and 19.24, 24.08 and 23.41).
- **The rebuilt data is identical to the data of the team folder.** The nine sources of the package have the
  fingerprints of [`configs/data/experiment_fingerprints.json`](../../configs/data/experiment_fingerprints.json), and
  the tokenizer files are identical (same MD5).

## The data check

`data_check.txt` holds the lines of the data job.

- **The build on the scratch disk differed again.** Eight sources came out with the fingerprints of the record.
  CodeParrot came out with `00fd9e700dc9`, as in the four earlier builds on that disk, with the same counts.
- **The rebuild on the local disk is the build of the record.** The check built CodeParrot again with the standard
  pipeline in a temporary folder on the local disk of the node, where a file has blocks of 4,096 bytes. That build
  has fingerprint `e67c4bd81119`, the one of the team folder, which was built on the course disk. It replaced the
  other one before the tokenizer and the pretraining. One rebuild was enough.
- **What the graders will find** depends on the disk of their rebuild: `e67c4bd81119` on a disk with small blocks,
  and possibly another fingerprint on a disk with large ones. This is to be reported to the course staff.

## Scores (official evaluation, accuracy in %)

| Run | Post-training | Arith | GSM8K easy | Python math | MBPP easy | Final | C_total |
|---|---|---|---|---|---|---|---|
| F3-sft1 | SFT of A10 | 3.0 | 23.8 | 50.5 | 2.2 | 19.88 | 37.1% |
| F3-sft1_calc | F3-sft1, then the default pass | 34.5 | 12.9 | 35.5 | 1.1 | 21.01 | 37.4% |
| F3-sft1_lr04 | F3-sft1, then `lr04` | 27.5 | 23.1 | 56.5 | 4.4 | 27.88 | 37.4% |
| F3-sft2 | SFT of A10, run 2 | 2.0 | 27.9 | 51.5 | 4.4 | 21.45 | 37.1% |
| F3-sft2_calc | F3-sft2, then the default pass | 31.5 | 12.9 | 29.0 | 1.1 | 18.63 | 37.4% |
| F3-sft2_lr04 | F3-sft2, then `lr04` | 13.5 | 20.4 | 53.5 | 6.6 | 23.50 | 37.4% |
| F3-sft3 | SFT of A10, run 3 | 4.5 | 25.9 | 50.5 | 4.4 | 21.31 | 37.1% |
| F3-sft3_calc | F3-sft3, then the default pass | 34.5 | 12.2 | 30.0 | 3.3 | 20.01 | 37.4% |
| F3-sft3_lr04 | F3-sft3, then `lr04` | 17.5 | 15.6 | 54.5 | 7.7 | 23.83 | 37.4% |
| F3-sft4 | SFT of A10, run 4 | 5.0 | 30.6 | 49.0 | 4.4 | 22.25 | 37.1% |
| F3-sft4_calc | F3-sft4, then the default pass | 32.5 | 17.7 | 32.5 | 1.1 | 20.95 | 37.4% |
| F3-sft4_lr04 | F3-sft4, then `lr04` | 25.5 | 19.0 | 55.5 | 4.4 | 26.11 | 37.4% |
| F4-sft1 | SFT of A10 | 5.0 | 25.9 | 49.0 | 2.2 | 20.51 | 37.1% |
| F4-sft1_calc | F4-sft1, then the default pass | 23.0 | 17.7 | 43.5 | 1.1 | 21.32 | 37.4% |
| F4-sft1_lr04 | F4-sft1, then `lr04` | 33.0 | 25.2 | 51.5 | 0.0 | 27.42 | 37.4% |
| F4-sft2 | SFT of A10, run 2 | 5.0 | 27.2 | 50.0 | 4.4 | 21.65 | 37.1% |
| F4-sft2_calc | F4-sft2, then the default pass | 36.0 | 17.7 | 42.0 | 2.2 | 24.47 | 37.4% |
| F4-sft2_lr04 | F4-sft2, then `lr04` | 26.0 | 23.1 | 53.0 | 1.1 | 25.81 | 37.4% |
| F4-sft3 | SFT of A10, run 3 | 5.0 | 29.9 | 51.0 | 2.2 | 22.03 | 37.1% |
| F4-sft3_calc | F4-sft3, then the default pass | 21.0 | 19.0 | 40.5 | 1.1 | 20.41 | 37.4% |
| F4-sft3_lr04 | F4-sft3, then `lr04` | 22.5 | 19.7 | 54.5 | 3.3 | 25.01 | 37.4% |
| F4-sft4 | SFT of A10, run 4 | 4.5 | 27.2 | 51.5 | 4.4 | 21.90 | 37.1% |
| F4-sft4_calc | F4-sft4, then the default pass | 23.0 | 19.0 | 47.0 | 5.5 | 23.64 | 37.4% |
| F4-sft4_lr04 | F4-sft4, then `lr04` | 24.0 | 19.7 | 52.0 | 1.1 | 24.21 | 37.4% |

## The two d12

Final score. The best checkpoint is the best of the twelve of the base.

| d12 | First pass: mean (sd) | Default pass: mean (sd) | Change, lineage by lineage | Mean | `lr04`: mean (sd) | Change, lineage by lineage | Mean | Best checkpoint |
|---|---|---|---|---|---|---|---|---|
| F3 | 21.22 (0.99) | 20.15 (1.11) | +1.13, −2.82, −1.30, −1.31 | −1.07 | 25.33 (2.06) | +8.00, +2.05, +2.52, +3.86 | +4.11 | 27.88 |
| F4 | 21.52 (0.69) | 22.46 (1.91) | +0.81, +2.82, −1.62, +1.73 | +0.94 | 25.61 (1.37) | +6.91, +4.16, +2.97, +2.31 | +4.08 | 27.42 |

Mean over the four lineages, subset by subset:

| d12 | Stage | Arith | GSM8K easy | Python math | MBPP easy | Final |
|---|---|---|---|---|---|---|
| F3 | First pass (SFT of A10) | 3.6 | 27.0 | 50.4 | 3.8 | 21.22 |
| F3 | Default second pass | 33.2 | 13.9 | 31.8 | 1.6 | 20.15 |
| F3 | `lr04` second pass | 21.0 | 19.6 | 55.0 | 5.8 | 25.33 |
| F4 | First pass (SFT of A10) | 4.9 | 27.6 | 50.4 | 3.3 | 21.52 |
| F4 | Default second pass | 25.8 | 18.4 | 43.2 | 2.5 | 22.46 |
| F4 | `lr04` second pass | 26.4 | 21.9 | 52.8 | 1.4 | 25.61 |

## Error analysis

Mean over the four lineages. The rates come from the error analysis, whose math completions are regenerated on one
GPU.

| d12 | Stage | Calculator on arithmetic | Right among those calls | Arithmetic answers that loop | Calculator on GSM8K | Right among those calls |
|---|---|---|---|---|---|---|
| F3 | First pass (SFT of A10) | 0.2% | 100.0% | 27.0% | 5.4% | 12.3% |
| F3 | Default second pass | 88.8% | 37.3% | 12.5% | 96.1% | 14.0% |
| F3 | `lr04` second pass | 49.4% | 41.8% | 8.9% | 87.6% | 18.7% |
| F4 | First pass (SFT of A10) | 1.0% | 25.0% | 19.0% | 7.8% | 9.0% |
| F4 | Default second pass | 65.0% | 39.0% | 19.2% | 96.4% | 18.7% |
| F4 | `lr04` second pass | 43.0% | 55.3% | 3.4% | 79.1% | 22.1% |

## The ten d12

One row per pretraining run. The values of E2 to F2 are those of [`../F1_final_run/`](../F1_final_run/).

| Pretraining run | Recipe | First pass, mean | Change with the default pass | Change with `lr04` |
|---|---|---|---|---|
| E2 | d12 on FineWeb | 19.40 | +4.53 | +3.19 |
| C2 | d12 on FineWeb | 19.76 | −4.61 | +1.96 |
| C3 | d12 on FineWeb | 18.95 | −3.88 | +4.34 |
| C4 | d12 on FineWeb | 18.63 | −5.54 | +1.58 |
| B5 | d12 on the mixture | 21.05 | +1.01 | +3.39 |
| B6 | d12 on the mixture | 20.90 | +0.45 | +2.37 |
| F1 | d12 on the mixture | 21.78 | −5.02 | +0.80 |
| F2 | d12 on the mixture | 22.10 | −3.05 | +0.55 |
| F3 | d12 on the mixture | 21.22 | −1.07 | +4.11 |
| F4 | d12 on the mixture | 21.52 | +0.94 | +4.08 |

## Findings

1. **The pipeline works end to end, and this time every check passes.** The script rebuilt nine sources, the
   tokenizer, two base models and 24 checkpoints from an empty folder, selected the best one and packaged it within
   budget. The data check found the differing CodeParrot build, replaced it, and the nine sources are those of the
   record.
2. **The first pass is again higher on the mixture than on FineWeb.** It averages 21.22 on F3 and 21.52 on F4. The
   six d12 pretrained on the mixture give 21.05, 20.90, 21.78, 22.10, 21.22 and 21.52, the four pretrained on
   FineWeb 19.40, 19.76, 18.95 and 18.63: every one of the first group is above every one of the second. With the
   pretraining run as the unit, that is 1 split of 210 (exact permutation test, p = 0.0048).
3. **`lr04` raises the score in all eight lineages:** +4.11 on average on F3 and +4.08 on F4 (+2.05 to +8.00). On
   F1 and F2, the two d12 of the first final run, it gave +0.80 and +0.55. Its mean change is positive on each of
   the ten d12 (+0.55 to +4.34). Over the 16 lineages of the four d12 pretrained after `lr04` was chosen, the mean
   change is +2.39 and 14 are up (sign-flip test, p = 0.0004, with the lineages counted as independent).
4. **The size of the gain changes from one pretraining run to the next** as much as the gain itself: 0.55 to 4.11
   over four runs of one command. The two d12 of one run of the script are close to each other (+0.80 and +0.55,
   then +4.11 and +4.08). Two pairs do not tell whether that is chance. The two runs have the same commands and the
   same data: the one CodeParrot document that differs is in a file that the pretraining does not reach.
5. **The default second pass still goes both ways:** −1.07 on F3 (up in one lineage of four) and +0.94 on F4 (up in
   three). Over the ten d12 it raises the mean on four and lowers it on six.
6. **The two passes move the subsets as before.** Both bring calculator calls back on arithmetic (+29.6 and +20.9
   points with the default pass, +17.4 and +21.5 with `lr04`) and both lower GSM8K (−13.1 and −9.2, against −7.5 and
   −5.6), where most answers become calculator solutions and fewer of those are right. The default pass costs 18.6
   and 7.1 points of python_math; with `lr04` python_math rises by 4.6 and 2.4. With `lr04` 8.9% and 3.4% of the
   arithmetic answers loop, against 12.5% and 19.2% with the default pass and 27.0% and 19.0% before either.
7. **Two runs of one script package scores 3.8 points apart:** 24.08 in the first final run and 27.88 in this one.
   The means of the eight `lr04` checkpoints are 22.62 and 25.47, and those of the eight first passes 21.94 and
   21.37. A new run of the script from scratch should be expected anywhere in that range, not at 27.88. The rule
   set before the run did not let us choose between the two runs by their score.
8. **One and four GPUs differ again by a few answers.** The package scores 27.37 on one GPU against 27.88 in the
   selection, which ran on four: a net 3 right answers of 638.

## Limits

- **The score of the selected checkpoint is optimistic.** It is the best of 24 on the 638 validation problems. The
  mean of the eight `lr04` checkpoints of this run is 25.47 and that of the eight first passes 21.37.
- **The models of the two final runs were not pretrained to compare recipes.** They joined the comparison of the
  mixture with FineWeb after the rule of round 7 had been applied.
- **The test of `lr04` on the four models of the final runs** counts 16 lineages as independent. They come from four
  pretraining runs.

## What this changes

- **The package of this run is the submission**, by the rule written before the run.
- **The report** takes the numbers of this run ([`report/make_assets.py`](../../report/make_assets.py)).
