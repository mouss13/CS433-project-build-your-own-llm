# Round 9: second passes on solutions of the length the evaluation asks for (8 Dec 2026)

- **Question**, set before the runs in [`PLAN.md`](../PLAN.md): the evaluation holds the easy part of each task (one
  calculation, word problems of at most two steps, programs with one operation), and most solutions of the SFT
  sources are longer. Does a second pass on the short solutions only score above `g12`, the second pass of the
  submission of round 8, which reads every GSM8K problem twelve times?
- **Answer: yes, by about two points, and not through the mechanism we expected.** Over the 16 first-pass
  checkpoints of four pretrained models, `s` is +2.37 above `g12` (14 pairs of 16, p < 0.001) and `st`
  +1.31 (12 of 16, p = 0.012); both are above `g12` on each of the four models. The gain is on gsm8k_easy
  and python_math. The arithmetic answers did not get shorter.
- **Setup:** [`slurm/short.sh`](../../slurm/short.sh) runs [`runs/short_sft.sh`](../../runs/short_sft.sh) at commit
  `47f7ef9` on the four d12 that have first passes on `metamathqa_fwd`: F3 and F4 (four first passes each, from the
  paired test of round 8) and F5 and F6 (four each, from the final run of round 8). From each of these 16
  checkpoints, three second passes with the settings of `g12` (new optimizer, `--init-lr-frac=0.4`) and about as
  many rows. From each of the four base models, two new first passes `one`, each followed by `st`.
- **Sources:** three selection filters in [`my_filters.py`](../../my_filters.py), none with a model (C_data = 0),
  built by the standard pipeline from `configs/data/team.json`. `gsm8k_short`: the GSM8K problems whose solution
  has one or two calculator calls (2,451 of 7,100 training rows). `gsm8k_one`: one call (384 rows). `tinygsm_one`:
  the TinyGSM programs with one arithmetic operation (119,907 of 679,132 rows).
- **Names:** `<base>-fwd<i>_s`, `_st` and `_s1t` are the second passes from the first pass `<base>-fwd<i>`; for F5
  and F6 that first pass is `<base>-sft<i>` of [`../F5_final_run3/`](../F5_final_run3/). `<base>-one<i>` is a new
  first pass and `<base>-one<i>_st` its second pass.
- **Cost:** 1.259e18 FLOPs of exploration: 1.339e16 for `s` (33 steps), 1.258e16 for `st` and for `s1t`
  (31 steps), and 6.776e16 for a first pass `one` (167 steps).
- **Jobs** (5239204 and 5239205): 1 h 54 min on 4 L40S GPUs for the 64 trainings and evaluations, then
  33 minutes on one GPU for the error analyses. No error line in the log.
- **Files here:** for each checkpoint, `<name>.json` is the official evaluation, `<name>.analysis.{json,txt}` the
  error analysis and `<name>.sft.txt` the settings and validation lines of the SFT log.
  `answer_length_F5_final_run3.{json,txt}` are the counts that started the round, on the saved answers of the
  final run of round 8 ([`analysis/answer_length.py`](../../analysis/answer_length.py)); `answer_length_test.{json,txt}`
  the same counts on the 64 checkpoints of this test, and `answer_length_g12.{json,txt}` on the `g12` pass of the
  same 16 first passes.

## The second passes

Mean final score of the four lineages of a model, with the standard deviation.

| Second pass | Mixture | F3 | F4 | F5 | F6 | Mean of the four |
|---|---|---|---|---|---|---|
| `g12` (round 8) | `gsm8k:12,mbpp:8,tinygsm:1` | 28.45 (0.58) | 27.29 (0.74) | 28.02 (1.23) | 24.39 (0.96) | 27.04 |
| `s` | `gsm8k_short:35,mbpp:8,tinygsm:1` | 31.38 (0.59) | 29.39 (1.10) | 29.01 (0.92) | 27.84 (1.42) | 29.40 |
| `st` | `gsm8k_short:35,mbpp:8,tinygsm_one:0.175` | 29.46 (2.04) | 28.53 (2.41) | 28.34 (1.92) | 27.06 (1.85) | 28.35 |
| `s1t` | `gsm8k_one:110,gsm8k_short:17,mbpp:8,tinygsm_one:0.175` | 30.76 (2.16) | 26.50 (0.87) | 29.87 (0.40) | 28.20 (0.87) | 28.83 |

Paired differences over the 16 first-pass checkpoints: mean, pairs where the first pass named is higher, and the
p-value of the exact two-sided sign-flip test ([`analysis/compare_paired.py`](../../analysis/compare_paired.py)).

| Comparison | Final | Arithmetic | GSM8K easy | Python math | MBPP easy |
|---|---|---|---|---|---|
| `s` against `g12` | +2.37 (14/16, < 0.001) | +2.81 (9/16, 0.194) | +2.34 (11/16, 0.017) | +3.28 (12/16, 0.014) | +1.03 (10/16, 0.155) |
| `st` against `g12` | +1.31 (12/16, 0.012) | −1.22 (6/16, 0.563) | +1.79 (11/16, 0.048) | +4.81 (16/16, < 0.001) | −0.14 (6/16, 0.878) |
| `s1t` against `g12` | +1.79 (13/16, 0.004) | +3.22 (11/16, 0.075) | +2.08 (12/16, 0.031) | +1.53 (11/16, 0.048) | +0.34 (6/16, 0.610) |
| `st` against `s` | −1.06 (7/16, 0.106) | −4.03 (4/16, 0.099) | −0.55 (5/16, 0.386) | +1.53 (10/16, 0.210) | −1.17 (5/16, 0.105) |
| `s1t` against `st` | +0.48 (8/16, 0.409) | +4.44 (11/16, 0.022) | +0.30 (7/16, 0.727) | −3.28 (2/16, 0.001) | +0.48 (10/16, 0.496) |

Mean over the 16 checkpoints, subset by subset:

| Second pass | Arithmetic | GSM8K easy | Python math | MBPP easy | Final |
|---|---|---|---|---|---|
| First pass | 11.7 | 21.6 | 50.7 | 2.1 | 21.52 |
| `g12` (round 8) | 38.4 | 18.2 | 49.0 | 2.6 | 27.04 |
| `s` | 41.2 | 20.5 | 52.2 | 3.6 | 29.40 |
| `st` | 37.2 | 20.0 | 53.8 | 2.5 | 28.35 |
| `s1t` | 41.6 | 20.3 | 50.5 | 3.0 | 28.83 |

## The first pass `one`

The first pass of the final script reads the first 15% of TinyGSM (102K problems of any length). `one` reads its
120K programs with one operation instead. Two runs from each base model, each followed by `st`; the columns
"current" are the four first passes that exist.

| d12 | First pass: current (4 runs) | `one` (2 runs) | python_math: current | `one` | After `st`: current (4) | `one` (2) | Arithmetic after `st`: current | `one` | gsm8k_easy after `st`: current | `one` |
|---|---|---|---|---|---|---|---|---|---|---|
| F3 | 22.68 | 25.65 | 50.1 | 55.5 | 29.46 | 27.95 | 43.5 | 41.0 | 19.6 | 15.0 |
| F4 | 20.92 | 20.38 | 52.1 | 51.8 | 28.53 | 29.39 | 39.2 | 36.2 | 20.6 | 23.5 |
| F5 | 21.80 | 22.02 | 52.1 | 56.0 | 28.34 | 27.50 | 34.2 | 30.5 | 21.6 | 21.1 |
| F6 | 20.67 | 23.33 | 48.2 | 52.8 | 27.06 | 26.27 | 31.6 | 29.8 | 18.2 | 16.3 |

## The length of the answers

Counts of [`analysis/answer_length.py`](../../analysis/answer_length.py). The math answers are the completions that
the error analysis regenerates on one GPU, so their accuracies differ a little from the official ones; the programs
are those of the official evaluation. Arithmetic: 200 answers per checkpoint, by the number of calculator calls;
"wrong after a right first call" are the answers whose first call returned the reference and whose final answer is
wrong. gsm8k_easy: share of the 147 answers per checkpoint. python_math: share of the 200 programs per checkpoint
that have one arithmetic operation.

| Checkpoints | Arithmetic: right | Wrong after a right first call | No call | One call (right) | Two calls (right) | gsm8k_easy: three calls or more | Two calls (right) | python_math: one operation (right) |
|---|---|---|---|---|---|---|---|---|
| `g12` (16) | 38.0% | 27.4% | 15.4% | 42.7% (69.1%) | 31.1% (15.6%) | 40.3% | 47.7% (30.6%) | 80.3% (59.4%) |
| `s` (16) | 41.6% | 34.2% | 10.0% | 37.6% (69.0%) | 45.0% (28.5%) | 18.0% | 65.2% (26.7%) | 82.9% (61.5%) |
| `st` (16) | 36.7% | 36.0% | 10.9% | 34.6% (65.9%) | 48.6% (24.2%) | 13.9% | 71.9% (26.0%) | 96.9% (55.5%) |
| `s1t` (16) | 41.5% | 30.3% | 11.9% | 41.9% (66.3%) | 39.9% (27.7%) | 16.6% | 68.8% (26.2%) | 95.8% (52.7%) |
| First pass `one` (8) | 16.1% | 13.2% | 72.1% | 9.1% (74.5%) | 11.4% (24.6%) | 3.8% | 2.7% (25.0%) | 99.3% (54.4%) |
| `one`, then `st` (8) | 34.6% | 28.7% | 18.6% | 37.1% (58.6%) | 40.1% (26.4%) | 16.9% | 70.3% (23.8%) | 99.2% (55.9%) |

## Findings

- **`s` and `st` qualify; `s1t` does not.** The rule asks for a mean above `g12` on each of the four models and
  p < 0.05 over the 16 pairs. `s1t` is +1.79 over the pairs (p = 0.004) but 0.79
  points below `g12` on F4.
- **The gain of `s` is on gsm8k_easy and python_math.** +2.34 on gsm8k_easy (p = 0.017) and
  +3.28 on python_math (p = 0.014), which we had not predicted. Its gain on arithmetic,
  +2.81, is not separated from zero (p = 0.194; from −9.0 to
  +17.0 over the pairs).
- **The pass did not shorten the arithmetic answers.** After `s`, 37.6% of them have one call
  (42.7% after `g12`) and 45.0% have two (31.1%): 84% of the rows of `gsm8k_short` have two
  calls. 34.2% of the answers are wrong after a right first call (27.4% after `g12`). On gsm8k_easy the
  answers with three calls or more go from 949 to 423 of 2,352.
- **One-operation TinyGSM programs help python_math and cost arithmetic.** `st` is above `g12` on python_math in
  16 of 16 pairs (+4.81), but it is not clearly above `s` there
  (+1.53, p = 0.210) and it is below `s` on arithmetic
  (−4.03, p = 0.099).
- **More one-call problems move points from python_math to arithmetic.** `s1t` against `st`:
  +4.44 on arithmetic (p = 0.022), +0.30 on gsm8k_easy,
  −3.28 on python_math (p = 0.001). Round 10
  ([`../F3_F6_round10/`](../F3_F6_round10/)) tests the dose of one-call problems alone.
- **The gain of the first pass `one` does not carry through the second pass.** After it python_math and the final
  score are higher on three of the four models (F4 is the exception both times). After `st`, python_math is still
  higher on the four models, but arithmetic is lower on the four, and the final score is above the current first
  pass followed by `st` on F4 only.

## Limits

- **Four pretraining runs.** The tests pair second passes run from the same first-pass checkpoint; they count the
  noise of the SFT and say little about a fifth pretraining run.
- **`g12` was not run again.** Its 16 checkpoints are those of round 8, trained from the same first passes with the
  same code, in earlier jobs.
- **Three second passes and two first passes compared on 638 problems.** This adds to what the validation suite has
  been used for; the tests on the subsets are not corrected for their number.
- **`one` has two lineages per model**, against four for the current first pass.

## What this changes

- **The final script takes `s` and `st`** in the place of `g12` and `g16` (rule (a)), and keeps its first pass
  (rule (b)).
- **The changed script ran once from scratch** (rule (c)): [`../F7_final_run4/`](../F7_final_run4/). Its package is
  the submission.
