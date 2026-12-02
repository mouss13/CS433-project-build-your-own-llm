# F1 and F2: the first final run (1 and 2 Dec 2026)

- **Question**, set before the run in [`PLAN.md`](../PLAN.md): the final script is run once from scratch on an empty
  folder. If the run ends as the second rehearsal did (the script runs to `OK, within budget` with no manual step and
  no data warning, the rebuilt data and tokenizer are identical to those of the team folder, and the best checkpoint
  is packaged), its package is the submission.
- **Answer: no.** Three of the four conditions hold. The fourth does not: one of the nine rebuilt sources, CodeParrot,
  differs from our earlier build by one document of 470,278. The package is not submitted, the run counts as
  exploration, and the script is run a second time with a check of the built data (see the end of this page).
- **Setup:** [`slurm/rehearsal.sh`](../../slurm/rehearsal.sh) runs [`runs/experiment.sh`](../../runs/experiment.sh) at
  commit `20cce16` on an empty `NANOCHAT_BASE_DIR` on the scratch disk. The script builds the nine sources of
  [`configs/data/experiment.json`](../../configs/data/experiment.json) and trains the tokenizer. Then, twice, it
  pretrains the d12 of the baseline on the mixture of B5 (web 50%, math 30%, code 20%; 2,520 steps) and trains four
  lineages from it: the SFT of A10 (224 steps), then from that checkpoint the default second pass and the same pass
  at half its learning rate, `lr04` (21 steps each). It evaluates the 24 checkpoints, packages the one with the best
  validation score and evaluates the package.
- **Names:** F1 is the first d12 of the script (`d12_final_b1` on the cluster, results `b1_*`) and F2 the second
  (`d12_final_b2`, `b2_*`). With B5 and B6 they are four pretraining runs of one command.
- **Cost:** 2.908e18 FLOPs, 96.9% of B: 1.022e18 for each pretraining run and 1.079e17 for each lineage
  (9.088e16 for the first pass and 8.520e15 for each second pass). A checkpoint costs 37.1% of B after the
  first pass and 37.4% after either second pass.
- **Jobs** (5166562 to 5166564): 1 h 00 min for the data build, then 2 h 30 min on 4 L40S GPUs for the script, of
  which 40.7 and 40.6 minutes for the two pretraining runs, then 14 minutes for the error analyses. The log of the
  script has 8,987 lines, none of them an error.
- **Files here:** `F1-d12_final_b1.pretrain.txt` and `F2-d12_final_b2.pretrain.txt` keep the settings, the validation
  lines and a few training steps of the two pretraining logs. For each checkpoint, `<base>-<name>.json` is the
  official evaluation, `<base>-<name>.analysis.{json,txt}` the error analysis and `<base>-<name>.sft.txt` the
  settings and validation lines of the SFT log. `selection.json` is the choice of
  [`scripts/select_checkpoint.py`](../../scripts/select_checkpoint.py) among the 24, `package_eval.json` the
  evaluation of the package, and `package/` the data card, the data manifest and the index that the package holds
  next to the model. `codeparrot_builds.txt` is the comparison of the two CodeParrot builds, and
  `spill_replay.txt` the replay of the pipeline's temporary file on two disks.
- **Statistics:** [`analysis/compare_paired.py`](../../analysis/compare_paired.py) gives the change with a second
  pass, subset by subset:

  ```bash
  R=experiments/F1_final_run
  python -m analysis.compare_paired --reference $R/F1-sft{1,2,3,4}.json --variant $R/F1-sft{1,2,3,4}_lr04.json
  ```

## The four conditions

- **The script ran to the end without a manual step.** The last lines of the job are the evaluation of the package:
  `status: OK, within budget`, C_total 1.1218e18 FLOPs, 37.39% of B.
- **No data warning.** The data manifest of the package lists the nine sources in the lineage of the selected
  checkpoint and no problem (`"problems": []`).
- **The script packaged the best of its 24 checkpoints:** `sft:d12_final_b2_sft2_lr04` (F2-sft2_lr04), 24.08.
  The package evaluated on one GPU scores 23.41: five fewer right answers of 638 (one more in arithmetic, one
  fewer in GSM8K, five fewer in python_math). The evaluations of the script run on four GPUs, and both rehearsals
  showed the same kind of gap (20.51 and 20.13, 19.79 and 19.24).
- **The rebuilt data is not all identical to the data of the team folder.** Eight sources have the fingerprints of
  our earlier builds, and the tokenizer files are identical (same MD5). CodeParrot has fingerprint `00fd9e700dc9`
  instead of `e67c4bd81119`.

## The CodeParrot document

[`analysis/compare_builds.py`](../../analysis/compare_builds.py) compares the two builds document by document; its
output is in `codeparrot_builds.txt`. Build A is the one of the team folder (28 Nov), build B the one of this run.

- **Same inputs, same counts.** The two manifests have the same spec, the same ten input files, the same counts
  (477,028 rows, 4,750 duplicates, none contaminated, 470,278 training documents and 2,000 validation documents) and
  the same number of training characters.
- **One document differs.** Three of the four output files hold the same documents. In `train/part_00001.parquet`
  one of 200,000 documents differs: row 86,195, which is training row 286,195, the first document written for the
  seventh input file.
- **The document of build B is a piece of another document.** In build A the row holds a Python file from its first
  line. In build B it holds 5,151 bytes, the length of that file, that start in the middle of a line. This text is,
  whole, inside four near-identical documents of build A, one of them in the sixth input file. The document of
  build A is nowhere in build B.
- **Cause.** In [`nanochat/datapipe.py`](../../nanochat/datapipe.py), a fixed file, the kept documents of an input
  file wait in a temporary file (`_Spill`) and are read back in shuffled order. After each input file of a
  pretraining source the temporary file is emptied and written again from its start, through the writer. The reader
  is another file object, opened once and kept, and it is not reset. If the first document read back after that lies
  inside the window that the reader still has in its buffer, the reader returns the old bytes: text of the previous
  input file at the same position. The length is right, the content is not.
- **It depends on the disk, and on a given disk it always happens.** Python sizes the buffer of a file on the block
  size of its disk. A new file has blocks of 4 MiB on the scratch disk of the cluster and of 2 MiB on the course
  disk (both GPFS), against 4 KiB on the local disk of a node. The four builds of CodeParrot on the scratch disk
  (this run, and three in the data job of the second run) have the fingerprint `00fd9e700dc9`. The build of the
  team folder, on the course disk, has `e67c4bd81119`.
- **Replay.** [`analysis/replay_spill.py`](../../analysis/replay_spill.py) passes the documents of the ten raw files
  through the pipeline's own `_Spill` class, with the pipeline's shuffle, and hashes what comes back
  (`spill_replay.txt`). With the temporary file on the scratch disk it gives the files of build B, and one document
  read back with another text: training row 286,195. With the temporary file on a local disk (with Python's buffer
  for that disk, or with 256 KiB), or on the scratch disk with a reader buffer of 8 KiB, it gives the files of build
  A and no such document. The larger the buffer, the more often a first read lands in it: with 4 MiB and temporary
  files of about 490 MB, about once in 120 changes of input file for CodeParrot. The SFT sources are not exposed:
  their temporary file is never emptied.
- **What we first wrote was wrong on one point.** We took the differing document for a rare event (about one build
  in 80), from a block size of 256 KiB that we had read on a folder. The data job of the second run showed that it
  comes back at every build on this disk.
- **Effect on the model: none.** Each pretraining run reads CodeParrot from its start up to row group 104 of the first
  training file, and the document is in the second file. The weights are those a clean build gives.
- **Effect on the submission.** The package lists the fingerprint of build B for CodeParrot. The graders rebuild
  every source and compare the fingerprints (README §4.5), and a rebuild on a disk
  with small blocks gives the fingerprint of build A.

## Scores (official evaluation, accuracy in %)

| Run | Post-training | Arith | GSM8K easy | Python math | MBPP easy | Final | C_total |
|---|---|---|---|---|---|---|---|
| F1-sft1 | SFT of A10 | 1.5 | 27.2 | 53.0 | 4.4 | 21.53 | 37.1% |
| F1-sft1_calc | F1-sft1, then the default pass | 27.0 | 10.9 | 42.0 | 2.2 | 20.52 | 37.4% |
| F1-sft1_lr04 | F1-sft1, then `lr04` | 14.5 | 22.4 | 56.0 | 1.1 | 23.51 | 37.4% |
| F1-sft2 | SFT of A10, run 2 | 1.0 | 34.0 | 53.0 | 3.3 | 22.83 | 37.1% |
| F1-sft2_calc | F1-sft2, then the default pass | 16.5 | 10.2 | 35.0 | 2.2 | 15.98 | 37.4% |
| F1-sft2_lr04 | F1-sft2, then `lr04` | 17.5 | 16.3 | 54.0 | 5.5 | 23.33 | 37.4% |
| F1-sft3 | SFT of A10, run 3 | 0.5 | 25.2 | 52.5 | 5.5 | 20.92 | 37.1% |
| F1-sft3_calc | F1-sft3, then the default pass | 22.5 | 12.2 | 23.5 | 2.2 | 15.11 | 37.4% |
| F1-sft3_lr04 | F1-sft3, then `lr04` | 12.5 | 18.4 | 51.5 | 1.1 | 20.87 | 37.4% |
| F1-sft4 | SFT of A10, run 4 | 4.5 | 28.6 | 51.0 | 3.3 | 21.84 | 37.1% |
| F1-sft4_calc | F1-sft4, then the default pass | 12.0 | 11.6 | 36.0 | 2.2 | 15.44 | 37.4% |
| F1-sft4_lr04 | F1-sft4, then `lr04` | 5.0 | 22.4 | 57.5 | 5.5 | 22.61 | 37.4% |
| F2-sft1 | SFT of A10 | 2.5 | 27.9 | 52.0 | 2.2 | 21.15 | 37.1% |
| F2-sft1_calc | F2-sft1, then the default pass | 7.0 | 15.6 | 50.5 | 3.3 | 19.11 | 37.4% |
| F2-sft1_lr04 | F2-sft1, then `lr04` | 9.0 | 19.0 | 57.5 | 4.4 | 22.49 | 37.4% |
| F2-sft2 | SFT of A10, run 2 | 4.5 | 30.6 | 54.5 | 5.5 | 23.78 | 37.1% |
| F2-sft2_calc | F2-sft2, then the default pass | 15.0 | 19.7 | 46.0 | 3.3 | 21.01 | 37.4% |
| F2-sft2_lr04 | F2-sft2, then `lr04` | 16.5 | 20.4 | 55.0 | 4.4 | 24.08 | 37.4% |
| F2-sft3 | SFT of A10, run 3 | 4.0 | 29.9 | 49.0 | 1.1 | 21.01 | 37.1% |
| F2-sft3_calc | F2-sft3, then the default pass | 9.5 | 18.4 | 44.5 | 1.1 | 18.37 | 37.4% |
| F2-sft3_lr04 | F2-sft3, then `lr04` | 11.0 | 18.4 | 56.0 | 4.4 | 22.44 | 37.4% |
| F2-sft4 | SFT of A10, run 4 | 3.0 | 32.7 | 51.0 | 3.3 | 22.49 | 37.1% |
| F2-sft4_calc | F2-sft4, then the default pass | 5.5 | 15.0 | 45.0 | 5.5 | 17.74 | 37.4% |
| F2-sft4_lr04 | F2-sft4, then `lr04` | 9.0 | 19.0 | 54.0 | 4.4 | 21.61 | 37.4% |

## The two d12

Final score. The best checkpoint is the best of the twelve of the base.

| d12 | First pass: mean (sd) | Default pass: mean (sd) | Change, lineage by lineage | Mean | `lr04`: mean (sd) | Change, lineage by lineage | Mean | Best checkpoint |
|---|---|---|---|---|---|---|---|---|
| F1 | 21.78 (0.80) | 16.76 (2.53) | −1.01, −6.85, −5.81, −6.40 | −5.02 | 22.58 (1.21) | +1.99, +0.50, −0.05, +0.77 | +0.80 | 23.51 |
| F2 | 22.10 (1.30) | 19.06 (1.42) | −2.04, −2.77, −2.64, −4.75 | −3.05 | 22.65 (1.03) | +1.34, +0.30, +1.43, −0.88 | +0.55 | 24.08 |

Mean over the four lineages, subset by subset:

| d12 | Stage | Arith | GSM8K easy | Python math | MBPP easy | Final |
|---|---|---|---|---|---|---|
| F1 | First pass (SFT of A10) | 1.9 | 28.7 | 52.4 | 4.1 | 21.78 |
| F1 | Default second pass | 19.5 | 11.2 | 34.1 | 2.2 | 16.76 |
| F1 | `lr04` second pass | 12.4 | 19.9 | 54.8 | 3.3 | 22.58 |
| F2 | First pass (SFT of A10) | 3.5 | 30.3 | 51.6 | 3.0 | 22.10 |
| F2 | Default second pass | 9.2 | 17.2 | 46.5 | 3.3 | 19.06 |
| F2 | `lr04` second pass | 11.4 | 19.2 | 55.6 | 4.4 | 22.65 |

## Error analysis

Mean over the four lineages. The rates come from the error analysis, whose math completions are regenerated on one
GPU.

| d12 | Stage | Calculator on arithmetic | Right among those calls | Arithmetic answers that loop | Calculator on GSM8K | Right among those calls |
|---|---|---|---|---|---|---|
| F1 | First pass (SFT of A10) | 0.0% | n/a | 13.6% | 4.8% | 9.8% |
| F1 | Default second pass | 63.9% | 30.9% | 24.0% | 96.6% | 12.2% |
| F1 | `lr04` second pass | 40.1% | 29.7% | 16.0% | 84.5% | 21.1% |
| F2 | First pass (SFT of A10) | 0.0% | n/a | 12.8% | 5.4% | 21.3% |
| F2 | Default second pass | 18.2% | 41.5% | 25.4% | 97.4% | 18.2% |
| F2 | `lr04` second pass | 23.0% | 40.3% | 6.8% | 82.1% | 18.4% |

## The eight d12 so far

One row per pretraining run, with the unit of the rules of round 7. The values of E2 to B6 are those of
[`../B6_C5_round7/`](../B6_C5_round7/).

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

## Findings

1. **The pipeline works end to end, and one check failed.** The script rebuilt nine sources, the tokenizer, two base
   models and 24 checkpoints from an empty folder, selected the best one and packaged it within budget. The check of
   the rebuilt data found one document that differs, and by the rule set before the run that is enough to set the
   package aside.
2. **The first pass is again higher on the mixture than on FineWeb.** It averages 21.78 on F1 and 22.10 on F2.
   The four d12 pretrained on the mixture give 21.05, 20.90, 21.78 and 22.10, the four pretrained on FineWeb
   19.40, 19.76, 18.95 and 18.63: every one of the first group is above every one of the second.
3. **The default second pass lowers the score in all eight lineages:** −5.02 on average on F1 and −3.05 on
   F2. On B5 and B6, the two earlier runs of this pretraining command, it raised the mean (+1.01 and +0.45).
   Over the eight d12 it raises the mean on three and lowers it on five. Its effect is not a property of the
   pretraining recipe: it changes from one pretraining run to the next.
4. **`lr04` raises the mean on both d12, by less than before:** +0.80 on F1 and +0.55 on F2, in six of
   eight lineages, against +3.39 and +2.37 on B5 and B6. Its mean change is positive on each of the eight d12
   (+0.55 to +4.34). With four lineages, the sign-flip test on one d12 cannot give less than p = 0.125
   (here 0.250 and 0.375).
5. **The two passes fail and succeed on the same subsets as in round 7.** Both bring calculator calls back on
   arithmetic and both move GSM8K from written solutions to calculator solutions, which are less often right. The
   default pass also makes 24.0% and 25.4% of the arithmetic answers loop and costs
   18.2 and 5.1 points of python_math; with `lr04` the figures are 16.0% and
   6.8%, and python_math moves by +2.4 and +4.0.
6. **The selected checkpoint scores less than the plan's figure.** On B5 and B6 the best of the twelve checkpoints
   of these three kinds scored 25.39 and 26.05; here 23.51 and 24.08. The plan had said that those
   were scores on the suite that also chooses the checkpoint.

## Limits

- **The score of the selected checkpoint is optimistic.** It is the best of 24 on the 638 validation problems. The
  mean of the eight `lr04` checkpoints is 22.62 and that of the eight first passes 21.94.
- **The cause of the differing document is shown by a replay of the pipeline's temporary file**, with the pipeline's
  own class and shuffle. We have not read the code of Python's buffered reader for the exact condition.
- **Two more pretraining runs do not make a rate** for the default pass: three of eight.

## What this changes

- **The package of this run is not the submission**, by the rule written before the run.
- **The script gets a check of the built data** ([`scripts/check_data.py`](../../scripts/check_data.py)): it compares
  the fingerprint of every built source with the record of our builds. A source that has the same counts and
  another fingerprint is built again by the standard pipeline in a temporary folder on the local disk of the node,
  and that build replaces the other one. No training command changes.
- **The script is run a second time from scratch.** Its package is the submission whether its score is above or below
  24.08: we do not choose between the two runs by their score ([`PLAN.md`](../PLAN.md)).
