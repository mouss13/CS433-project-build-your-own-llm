# Round 8: the paired test of the new SFT settings on F3 and F4 (8 Dec 2026)

- **Question**, set before the run in [`PLAN.md`](../PLAN.md): on the two d12 of the second final run, are the SFT
  settings of the branch `ghrusanov/sft-recipe` (first pass on MetaMathQA without its backward questions, second
  pass with 12 or 16 passes over GSM8K) above the settings of the submission of 2 Dec (all of MetaMathQA, 4
  passes), and is each of the two changes above them alone?
- **Answer: yes for the settings and for the filter, no for the passes over GSM8K alone.** Over the two d12 the
  settings of the branch gain +2.40 (`g12`) and +2.89 (`g16`), and they are above the
  settings of 2 Dec on each d12. The filter alone is above them on each d12 (+2.08 over the two, a
  difference that is not conclusive alone). Twelve passes alone are above them on F3 and below on F4.
- **Setup:** [`slurm/paired.sh`](../../slurm/paired.sh) runs [`runs/paired_sft.sh`](../../runs/paired_sft.sh) at
  commit `ead7e8a` on the two base checkpoints of the second final run ([`../F3_final_run2/`](../F3_final_run2/)),
  kept on the scratch disk. From each: four first passes with `metamathqa_fwd` in the place of `metamathqa`, and
  from each of them the second pass at half the default learning rate (`--init-lr-frac=0.4`) with 4, 12 and 16
  passes over GSM8K (`gsm8k:<n>,mbpp:8,tinygsm:1`). From each of the four first passes of 2 Dec: the second pass
  with 12. The pass with 4 from those is `lr04` of 2 Dec. `metamathqa_fwd` was built on the cluster before the
  jobs and has the fingerprint of the record (`a8634883a4a0`): 240,000 rows, 80,000 dropped by the filter
  [`my_filters.py`](../../my_filters.py), 154,071 training rows.
- **Names:** `<base>-fwd<i>` is a filtered first pass, `<base>-fwd<i>_g4`, `_g12` and `_g16` its second passes, and
  `<base>-sft<i>_g12` the second pass with 12 from the first pass `<base>-sft<i>` of 2 Dec.
- **Cost:** 1.065e18 FLOPs of exploration: 7.060e16 for a filtered first pass (174 steps; 9.088e16
  and 224 steps on all of MetaMathQA), and 8.520e15, 1.663e16 and 2.069e16 for a second pass
  with 4, 12 and 16 passes (21, 41 and 51 steps).
- **Jobs** (5233478 and 5233479): 1 h 27 min on 4 L40S GPUs for the 40 trainings and evaluations, then
  19 minutes on one GPU for the error analyses. No error line in the log.
- **Files here:** for each checkpoint, `<name>.json` is the official evaluation, `<name>.analysis.{json,txt}` the
  error analysis and `<name>.sft.txt` the settings and validation lines of the SFT log. `template_counts.json`
  counts the answer template in the arithmetic answers of the 88 checkpoints of the second final run and of
  round 8.

## Scores (official evaluation, accuracy in %)

| Run | Post-training | Arith | GSM8K easy | Python math | MBPP easy | Final | C_total |
|---|---|---|---|---|---|---|---|
| F3-fwd1 | Filtered first pass | 14.0 | 20.4 | 51.5 | 3.3 | 22.30 | 36.4% |
| F3-fwd1_g4 | F3-fwd1, then 4 passes over GSM8K | 39.0 | 17.0 | 53.5 | 4.4 | 28.48 | 36.7% |
| F3-fwd1_g12 | F3-fwd1, then `g12` | 48.5 | 15.6 | 46.5 | 5.5 | 29.04 | 37.0% |
| F3-fwd1_g16 | F3-fwd1, then `g16` | 37.5 | 19.7 | 48.0 | 1.1 | 26.58 | 37.1% |
| F3-fwd2 | Filtered first pass, run 2 | 16.5 | 23.8 | 49.5 | 1.1 | 22.73 | 36.4% |
| F3-fwd2_g4 | F3-fwd2, then 4 passes over GSM8K | 48.0 | 20.4 | 54.0 | 1.1 | 30.88 | 36.7% |
| F3-fwd2_g12 | F3-fwd2, then `g12` | 48.0 | 14.3 | 51.0 | 2.2 | 28.87 | 37.0% |
| F3-fwd2_g16 | F3-fwd2, then `g16` | 41.0 | 20.4 | 52.5 | 1.1 | 28.75 | 37.1% |
| F3-fwd3 | Filtered first pass, run 3 | 17.0 | 22.4 | 52.0 | 5.5 | 24.24 | 36.4% |
| F3-fwd3_g4 | F3-fwd3, then 4 passes over GSM8K | 46.5 | 17.0 | 46.0 | 4.4 | 28.48 | 36.7% |
| F3-fwd3_g12 | F3-fwd3, then `g12` | 44.0 | 15.6 | 47.5 | 4.4 | 27.89 | 37.0% |
| F3-fwd3_g16 | F3-fwd3, then `g16` | 40.5 | 13.6 | 53.5 | 1.1 | 27.18 | 37.1% |
| F3-fwd4 | Filtered first pass, run 4 | 12.0 | 25.2 | 47.5 | 1.1 | 21.44 | 36.4% |
| F3-fwd4_g4 | F3-fwd4, then 4 passes over GSM8K | 35.5 | 15.0 | 49.0 | 5.5 | 26.24 | 36.7% |
| F3-fwd4_g12 | F3-fwd4, then `g12` | 41.0 | 17.7 | 49.0 | 4.4 | 28.02 | 37.0% |
| F3-fwd4_g16 | F3-fwd4, then `g16` | 38.5 | 18.4 | 53.0 | 3.3 | 28.29 | 37.1% |
| F3-sft1_g12 | F3-sft1 (all of MetaMathQA), then `g12` | 32.0 | 21.8 | 55.0 | 4.4 | 28.29 | 37.7% |
| F3-sft2_g12 | F3-sft2 (all of MetaMathQA), then `g12` | 27.5 | 17.0 | 54.0 | 2.2 | 25.18 | 37.7% |
| F3-sft3_g12 | F3-sft3 (all of MetaMathQA), then `g12` | 35.5 | 19.0 | 53.0 | 3.3 | 27.71 | 37.7% |
| F3-sft4_g12 | F3-sft4 (all of MetaMathQA), then `g12` | 36.0 | 17.7 | 57.0 | 4.4 | 28.77 | 37.7% |
| F4-fwd1 | Filtered first pass | 15.0 | 17.0 | 50.5 | 1.1 | 20.90 | 36.4% |
| F4-fwd1_g4 | F4-fwd1, then 4 passes over GSM8K | 29.0 | 12.9 | 44.5 | 1.1 | 21.88 | 36.7% |
| F4-fwd1_g12 | F4-fwd1, then `g12` | 36.5 | 23.8 | 45.0 | 2.2 | 26.88 | 37.0% |
| F4-fwd1_g16 | F4-fwd1, then `g16` | 42.0 | 18.4 | 45.0 | 1.1 | 26.62 | 37.1% |
| F4-fwd2 | Filtered first pass, run 2 | 10.0 | 21.8 | 51.0 | 1.1 | 20.97 | 36.4% |
| F4-fwd2_g4 | F4-fwd2, then 4 passes over GSM8K | 39.5 | 19.7 | 54.0 | 0.0 | 28.31 | 36.7% |
| F4-fwd2_g12 | F4-fwd2, then `g12` | 42.5 | 17.0 | 45.5 | 2.2 | 26.80 | 37.0% |
| F4-fwd2_g16 | F4-fwd2, then `g16` | 49.5 | 21.8 | 47.5 | 1.1 | 29.97 | 37.1% |
| F4-fwd3 | Filtered first pass, run 3 | 7.5 | 20.4 | 55.0 | 1.1 | 21.00 | 36.4% |
| F4-fwd3_g4 | F4-fwd3, then 4 passes over GSM8K | 32.0 | 23.8 | 57.0 | 3.3 | 29.03 | 36.7% |
| F4-fwd3_g12 | F4-fwd3, then `g12` | 43.5 | 18.4 | 49.5 | 2.2 | 28.39 | 37.0% |
| F4-fwd3_g16 | F4-fwd3, then `g16` | 42.5 | 21.1 | 47.0 | 3.3 | 28.47 | 37.1% |
| F4-fwd4 | Filtered first pass, run 4 | 8.0 | 21.1 | 52.0 | 2.2 | 20.82 | 36.4% |
| F4-fwd4_g4 | F4-fwd4, then 4 passes over GSM8K | 28.0 | 19.7 | 58.5 | 2.2 | 27.11 | 36.7% |
| F4-fwd4_g12 | F4-fwd4, then `g12` | 44.0 | 17.7 | 44.5 | 2.2 | 27.10 | 37.0% |
| F4-fwd4_g16 | F4-fwd4, then `g16` | 46.5 | 23.8 | 51.5 | 2.2 | 31.00 | 37.1% |
| F4-sft1_g12 | F4-sft1 (all of MetaMathQA), then `g12` | 38.5 | 19.0 | 48.5 | 2.2 | 27.06 | 37.7% |
| F4-sft2_g12 | F4-sft2 (all of MetaMathQA), then `g12` | 22.5 | 22.4 | 50.5 | 1.1 | 24.14 | 37.7% |
| F4-sft3_g12 | F4-sft3 (all of MetaMathQA), then `g12` | 28.5 | 18.4 | 44.0 | 1.1 | 22.99 | 37.7% |
| F4-sft4_g12 | F4-sft4 (all of MetaMathQA), then `g12` | 27.5 | 21.8 | 44.0 | 2.2 | 23.87 | 37.7% |

## The five combinations

Mean final score of the four lineages of a base. "Against `lr04`" is the difference with the settings of the
submission of 2 Dec. p: exact two-sided permutation test over the 70 splits of the eight lineages of a base (its
smallest value is 0.029); over both bases, over the 4,900 splits that exchange lineages within a base. The test
over both bases was not in the plan.

| First pass | Passes over GSM8K in the second pass | F3: mean (sd) | Against `lr04` | p | F4: mean (sd) | Against `lr04` | p | Both: mean | Against `lr04` | p |
|---|---|---|---|---|---|---|---|---|---|---|
| All of MetaMathQA | 4 (`lr04`, the submission of 2 Dec) | 25.33 (2.06) | | | 25.61 (1.37) | | | 25.47 | | |
| Filtered | 4 | 28.52 (1.89) | +3.19 | 0.057 | 26.58 (3.23) | +0.97 | 0.629 | 27.55 | +2.08 | 0.089 |
| All of MetaMathQA | 12 | 27.49 (1.60) | +2.16 | 0.200 | 24.51 (1.77) | −1.10 | 0.371 | 26.00 | +0.53 | 0.571 |
| Filtered | 12 | 28.45 (0.58) | +3.12 | 0.029 | 27.29 (0.74) | +1.68 | 0.114 | 27.87 | +2.40 | 0.004 |
| Filtered | 16 | 27.70 (1.00) | +2.37 | 0.114 | 29.01 (1.91) | +3.40 | 0.057 | 28.36 | +2.89 | 0.005 |

Among the filtered runs: `g12` against 4 passes −0.06 on F3 and +0.71 on F4
(over both +0.32, p = 0.770); `g16` against 4 passes −0.82 and
+2.43 (over both +0.81, p = 0.527); `g16` against `g12`
−0.75 and +1.72 (over both +0.48, p = 0.476).

Mean over the eight lineages of the two bases, subset by subset:

| Stage | Arith | GSM8K easy | Python math | MBPP easy | Final |
|---|---|---|---|---|---|
| First pass, all of MetaMathQA | 4.2 | 27.3 | 50.4 | 3.6 | 21.37 |
| All of MetaMathQA, then the default pass | 29.5 | 16.2 | 37.5 | 2.1 | 21.30 |
| All of MetaMathQA, then 4 passes over GSM8K (`lr04`) | 23.7 | 20.7 | 53.9 | 3.6 | 25.47 |
| All of MetaMathQA, then 12 passes | 31.0 | 19.6 | 50.8 | 2.6 | 26.00 |
| First pass, filtered | 12.5 | 21.5 | 51.1 | 2.1 | 21.80 |
| Filtered, then 4 passes | 37.2 | 18.2 | 52.1 | 2.7 | 27.55 |
| Filtered, then 12 passes (`g12`) | 43.5 | 17.5 | 47.3 | 3.2 | 27.87 |
| Filtered, then 16 passes (`g16`) | 42.2 | 19.6 | 49.8 | 1.8 | 28.36 |

## Error analysis

Over the eight lineages of the two bases. The first column counts the 1,600 arithmetic answers; the rates are means
over the checkpoints. They come from the error analysis, whose math completions are regenerated on one GPU.

| Stage | Opens with "To solve this problem" | Calculator on arithmetic | Right among those calls | Arithmetic answers that loop | Calculator on GSM8K | Right among those calls |
|---|---|---|---|---|---|---|
| First pass, all of MetaMathQA | 1,536 of 1,600 | 0.6% | 62.5% | 23.0% | 6.6% | 10.7% |
| All of MetaMathQA, then the default pass | 236 of 1,600 | 76.9% | 38.1% | 15.9% | 96.3% | 16.3% |
| All of MetaMathQA, then 4 passes over GSM8K (`lr04`) | 751 of 1,600 | 46.2% | 48.6% | 6.1% | 83.3% | 20.4% |
| All of MetaMathQA, then 12 passes | 335 of 1,600 | 55.0% | 55.1% | 2.4% | 96.9% | 20.4% |
| First pass, filtered | 0 of 1,600 | 19.7% | 46.5% | 10.4% | 4.3% | 11.0% |
| Filtered, then 4 passes | 1 of 1,600 | 69.4% | 50.1% | 2.4% | 81.7% | 18.4% |
| Filtered, then 12 passes (`g12`) | 4 of 1,600 | 81.8% | 51.5% | 1.9% | 95.3% | 18.5% |
| Filtered, then 16 passes (`g16`) | 4 of 1,600 | 86.7% | 48.0% | 2.4% | 96.3% | 20.6% |

## Findings

- **The settings of the branch are above those of 2 Dec on both d12.** `g12`: +3.12 on F3 (p = 0.029) and +1.68 on
  F4 (p = 0.114). `g16`: +2.37 (p = 0.114) and +3.40 (p = 0.057). Over both bases: +2.40 and +2.89 (p = 0.004 and
  0.005). This is about a third of the difference measured on the d12 of the other machine (30.5 against 22.4).
- **The filter removes the template.** "To solve this problem" opens 1,536 of the 1,600 arithmetic answers of the
  first passes on all of MetaMathQA, and none after the filtered first pass. Once the first pass has learned it, a
  second pass does not remove it: 751 answers after `lr04` and 335 after 12 passes.
- **Where the template comes from.** Counted on 8 Dec in the `metamathqa` built for the second final run
  (233,709 rows after deduplication): the answer opens with "To solve this problem," in 39,646 of the 79,138
  backward questions (those with "unknown variable" in the question) and in 1 of the 154,571 other rows. Half
  of the dropped rows carry the template, not all of them as the data card and the comment of
  [`my_filters.py`](../../my_filters.py) say. These two texts are left as the final run used them.
- **The gain is on arithmetic, and python_math and GSM8K give a part of it back.** `g12` against `lr04`, over the
  two bases: arithmetic 23.7% to 43.5%, python_math 53.9% to 47.3%, GSM8K 20.7% to 17.5%, MBPP 3.6% to 3.2%. On
  each base the rise of arithmetic and the fall of python_math have the smallest p the test can give (0.029).
- **With the filter the model calls the calculator more often, not better.** After the filtered first pass and a
  second pass it calls it on 69% to 87% of arithmetic questions (46% after `lr04`). A call is right about half of
  the time in every pass at half the learning rate (48% to 55%).
- **Most of the gain is there with the filter alone**: +2.08 over both bases with 4 passes (+3.19 on F3, +0.97 on
  F4). That difference alone is not conclusive (p = 0.089); one of its eight runs scores 21.88.
- **More passes over GSM8K are not separated from 4.** After the filtered first pass, 12 passes give +0.32 and 16
  give +0.81 (p = 0.770 and 0.527), with opposite signs on F3 and F4. They raise arithmetic (37.2% to 43.5% and
  42.2%) and lower python_math (52.1% to 47.3% and 49.8%). Without the filter, 12 passes are above 4 on F3 (+2.16)
  and below on F4 (−1.10).
- **The filtered first pass alone scores as the unfiltered one** (21.80 against 21.37): arithmetic rises (4.2% to
  12.5%) and GSM8K falls (27.3% to 21.5%). The dropped rows are the types GSM_SV and GSM_FOBAR of MetaMathQA, which
  are built from GSM8K problems, so the filter also removes training text close to that subset.

## Limits

- **Two pretraining runs.** The test of a base exchanges SFT lineages of that base; it says nothing of a third
  pretraining run. [`../F5_final_run3/`](../F5_final_run3/) adds two, without the settings of 2 Dec next to them.
- **The settings of 2 Dec were not run again.** Their eight lineages are those of 2 Dec, trained from the same two
  base checkpoints with the same code, six days earlier and in another job.
- **Many comparisons.** The table holds twelve tests on 48 checkpoints. The plan named the comparison of the
  settings of the branch with those of 2 Dec, and of each change alone.
- **The figures of the other machine are not checked.** The d12 that Georgi pretrained and its runs are not in the
  repository.

## What this changes

- **Condition (c) of the rule of round 8 holds**: the better of `g12` and `g16` averages 28.45 on F3 and
  29.01 on F4, above 25.33 and 25.61.
- **The final script keeps `g12` and `g16`**, as the branch wrote it: its run was submitted with this test, before
  any result, and the test does not choose between 4, 12 and 16 passes.
