# F9 and F10: the fifth run of the final script, with the weight averages (12 Dec 2026)

- **Question**, set before the run in [`PLAN.md`](../PLAN.md) (rule (c) of round 11): the final script with the
  average of the eight second-pass checkpoints of each pretrained model among its candidates (Step 5b, commit
  `39c0b1c`) runs once from scratch on an empty folder. Its package replaces the submission of round 9 if the run
  ends cleanly and the package, evaluated on one GPU, scores above 35.31.
- **Answer: no, the submission stays.** The run ended cleanly and selected `sft:d12_final_b2_sft3_st` (F10-sft3_st, a second
  pass `st`), 34.38; its package scores 34.38 on one GPU, under 35.31. The two averages scored
  29.46 (F9) and 31.23 (F10): above the mean of their eight checkpoints by 2.00 and
  1.20 points, as in round 11, and above the best of them on F9 (28.62), not on F10
  (34.38). By the rule, the script is not run again. `runs/experiment.sh` is again the script of the
  submission (the version of commit `15228af`, byte for byte the runner in its package); the version with the
  averages is at commit `39c0b1c`.
- **Setup:** [`slurm/rehearsal.sh`](../../slurm/rehearsal.sh) (`GPUS=1 TIME=12:00:00 DIR=/scratch/$USER/final6
  TAG=d12_final OUT=results/final6 SUBMISSION=submission_final6`) runs [`runs/experiment.sh`](../../runs/experiment.sh)
  at commit `39c0b1c` on an empty `NANOCHAT_BASE_DIR` on the scratch disk, on one L40S: jobs of four GPUs waited for
  hours that week. NPROC follows the GPUs of the job, and the training batch is the same with more gradient
  accumulation steps. As in the fourth run: twice, a d12 pretrained on the mixture of B5 (2,520 steps), and four
  lineages from each (the first pass, then `s` and `st` from it); new, the average of the eight second-pass
  checkpoints of each model ([`scripts/soup.py`](../../scripts/soup.py)). 26 checkpoints evaluated, the best one
  packaged.
- **Names:** F9 is the first d12 of the run (`d12_final_b1` on the cluster, results `b1_*`) and F10 the second
  (`d12_final_b2`, `b2_*`); `F9-soup_all` and `F10-soup_all` are their averages (`b1_soup`, `b2_soup`). With B5,
  B6 and F1 to F8 they are twelve pretraining runs of one command.
- **Cost:** 2.824e+18 FLOPs, 94.1% of B, counted as exploration because this run did not train
  the submission: 1.022e18 for each pretraining run and 9.737e+16 for each lineage (7.100e16 for the first pass,
  1.379e16 for `s` and 1.258e16 for `st`; on one GPU these passes take 175, 34 and 31 steps, against 174, 33 and 31
  on four). The averages train nothing; the ledger of each holds the pretraining and the eight lineages' SFT runs,
  47.1% of B.
- **Jobs** (5276578 to 5276580): 1 h 03 min for the data build and its check, then 7 h 31 min on one L40S for the
  script (143 and 144 minutes for the two pretraining runs), then 12 minutes for the error analyses, whose job
  waited for a GPU of the course until 13:48 on 12 Dec. The log of the script has 8,848 lines, none of them an
  error.
- **Files here:** as in [`../F7_final_run4/`](../F7_final_run4/): for each checkpoint, `<base>-<name>.json` is the
  official evaluation, `<base>-<name>.analysis.{json,txt}` the error
  analysis and `<base>-<name>.sft.txt` the settings and validation lines of the SFT log; `F9-d12_final_b1.pretrain.txt` and `F10-d12_final_b2.pretrain.txt`
  keep those of the pretraining logs, and `F9-soup_all.soup.txt` and `F10-soup_all.soup.txt` the lines of the log on
  the two averages. `selection.json` is the choice among the 26, `package_eval.json` the evaluation of the package,
  `package/` the data card, the data manifest and the index of the package, `data_check.txt` the lines of the data
  job, and `answer_length.{json,txt}` the counts of [`analysis/answer_length.py`](../../analysis/answer_length.py)
  on the saved answers of the 24 checkpoints of the lineages (the two averages aside).

## The rule

- **The run ended cleanly.** The script ran to the end without a manual step; its last lines are the evaluation of
  the package: `status: OK, within budget`, C_total 1.1060e+18 FLOPs,
  36.87% of B. The data manifest of the package lists the 10 sources
  in the lineage of the selected checkpoint and no problem, and they have the fingerprints of
  [`configs/data/experiment_fingerprints.json`](../../configs/data/experiment_fingerprints.json); as in every build on
  the scratch disk, CodeParrot came out as `00fd9e700dc9` and was rebuilt once on the local disk of the node as
  `e67c4bd81119` (`data_check.txt`). The tokenizer files are those of the fourth run (same MD5). The runner in the
  package is `runs/experiment.sh` of commit `39c0b1c`, byte for byte.
- **The package scores 34.38 on one GPU, under 35.31.** The submission of round 9 stays.

## Scores (official evaluation, accuracy in %)

| Run | Post-training | Arith | GSM8K easy | Python math | MBPP easy | Final | C_total |
|---|---|---|---|---|---|---|---|
| F9-sft1 | First pass | 4.5 | 19.7 | 51.5 | 1.1 | 19.21 | 36.4% |
| F9-sft1_s | F9-sft1, then `s` | 27.5 | 25.9 | 54.5 | 3.3 | 27.79 | 36.9% |
| F9-sft1_st | F9-sft1, then `st` | 30.5 | 20.4 | 60.0 | 2.2 | 28.28 | 36.9% |
| F9-sft2 | First pass, run 2 | 5.5 | 23.8 | 51.0 | 4.4 | 21.18 | 36.4% |
| F9-sft2_s | F9-sft2, then `s` | 27.0 | 19.0 | 54.5 | 3.3 | 25.96 | 36.9% |
| F9-sft2_st | F9-sft2, then `st` | 27.0 | 23.1 | 58.5 | 0.0 | 27.16 | 36.9% |
| F9-sft3 | First pass, run 3 | 5.0 | 23.1 | 49.5 | 2.2 | 19.96 | 36.4% |
| F9-sft3_s | F9-sft3, then `s` | 29.5 | 23.8 | 51.5 | 4.4 | 27.30 | 36.9% |
| F9-sft3_st | F9-sft3, then `st` | 28.5 | 15.6 | 58.0 | 4.4 | 26.64 | 36.9% |
| F9-sft4 | First pass, run 4 | 5.5 | 19.7 | 50.5 | 4.4 | 20.03 | 36.4% |
| F9-sft4_s | F9-sft4, then `s` | 29.5 | 23.1 | 57.0 | 2.2 | 27.96 | 36.9% |
| F9-sft4_st | F9-sft4, then `st` | 31.5 | 17.7 | 62.0 | 3.3 | 28.62 | 36.9% |
| F9-soup_all | Average of the eight second passes of F9 | 28.5 | 22.4 | 62.5 | 4.4 | 29.46 | 47.1% |
| F10-sft1 | First pass | 15.0 | 23.1 | 54.0 | 2.2 | 23.58 | 36.4% |
| F10-sft1_s | F10-sft1, then `s` | 36.0 | 23.8 | 58.0 | 4.4 | 30.55 | 36.9% |
| F10-sft1_st | F10-sft1, then `st` | 37.5 | 16.3 | 61.0 | 5.5 | 30.08 | 36.9% |
| F10-sft2 | First pass, run 2 | 10.5 | 21.8 | 51.5 | 3.3 | 21.77 | 36.4% |
| F10-sft2_s | F10-sft2, then `s` | 39.0 | 19.7 | 54.0 | 1.1 | 28.46 | 36.9% |
| F10-sft2_st | F10-sft2, then `st` | 43.5 | 24.5 | 56.5 | 0.0 | 31.12 | 36.9% |
| F10-sft3 | First pass, run 3 | 17.5 | 26.5 | 50.0 | 2.2 | 24.06 | 36.4% |
| F10-sft3_s | F10-sft3, then `s` | 35.0 | 17.0 | 52.0 | 3.3 | 26.83 | 36.9% |
| F10-sft3_st | F10-sft3, then `st` | 53.0 | 19.7 | 61.5 | 3.3 | 34.38 | 36.9% |
| F10-sft4 | First pass, run 4 | 16.5 | 21.1 | 55.5 | 1.1 | 23.55 | 36.4% |
| F10-sft4_s | F10-sft4, then `s` | 26.5 | 20.4 | 55.5 | 1.1 | 25.88 | 36.9% |
| F10-sft4_st | F10-sft4, then `st` | 47.0 | 22.4 | 60.0 | 2.2 | 32.91 | 36.9% |
| F10-soup_all | Average of the eight second passes of F10 | 39.5 | 20.4 | 59.5 | 5.5 | 31.23 | 47.1% |

Means over the four lineages: first pass 20.09 (F9) and 23.24 (F10), `s` 27.25
and 27.93, `st` 27.67 and 32.12. In the fourth run (F7 and F8, four
GPUs): 20.71 and 19.50, 28.23 and 33.11, 28.60 and 29.57.

## The length of the answers

Counts of [`analysis/answer_length.py`](../../analysis/answer_length.py) on the saved answers of the eight
checkpoints of each stage; the columns are those of [`../F7_final_run4/`](../F7_final_run4/README.md). The two
averages are left out: their error analyses are `F9-soup_all.analysis.txt` and `F10-soup_all.analysis.txt`.

| Checkpoints | Arithmetic: right | Wrong after a right first call | No call | One call (right) | Two calls (right) | gsm8k_easy: three calls or more | Two calls (right) | python_math: one operation (right) |
|---|---|---|---|---|---|---|---|---|
| First pass (8) | 10.0% | 10.1% | 79.2% | 4.3% (62.3%) | 11.1% (27.1%) | 3.1% | 1.7% (40.0%) | 80.8% (61.1%) |
| `s` (8) | 31.2% | 34.4% | 15.3% | 29.5% (52.8%) | 45.9% (27.9%) | 19.9% | 66.8% (28.0%) | 81.4% (65.0%) |
| `st` (8) | 37.3% | 35.2% | 8.8% | 32.5% (58.7%) | 49.9% (29.7%) | 18.4% | 67.9% (25.9%) | 95.8% (62.1%) |

## Findings

- **The averages behave as in round 11.** On F9 and F10 the average of all eight second passes is
  +2.00 and +1.20 against the mean of its components (round 11: +1.22 to +3.90 on six d12,
  -1.09 on L, +0.02 on W). On F9 it is above the best component, as on F3 and F5; on F10 the best `st` checkpoint
  is 3.16 points above it. Over the eight d12 of the script, the average is above the mean
  of its components on all eight and above the best on three.
- **Two runs of one command, again far apart.** The best checkpoint of this run is 34.38, the best of the fourth
  run 35.35: the averages added two candidates, and the selection kept a single checkpoint both times.
- **The selected checkpoint calls the calculator more often than the one of the submission, and is right less
  often when it does.** F10-sft3_st calls it on 95.5% of the arithmetic questions and is right in
  55.5% of those answers; F8-sft3_s, the checkpoint of the submission, on 85.5% and in 75.4%.
  After the second passes of this run, 34.8% of the arithmetic answers are wrong although
  the first call of the calculator returned the right number (fourth run: 19.2% after `s`, 29.8% after `st`).
- **Validation loss on one GPU.** The two pretraining runs end at 0.9694 and 0.9693 bits per byte,
  against 0.9804 and 0.9808 for F7 and F8 on four GPUs with the same command. The loss at step 0 differs too
  (3.708185 against 3.653822), so the validation loss is not compared between runs on one and on four GPUs. L and
  W of round 11 ran on one GPU (step 0: 3.708185 for L): their 0.9345 and 0.9279 compare with these two runs.
