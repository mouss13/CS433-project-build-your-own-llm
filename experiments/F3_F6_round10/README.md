# Round 10: how many one-call problems in the second pass (9 Dec 2026)

- **Question**, set before the runs in [`PLAN.md`](../PLAN.md): after `s`, the second pass of round 9, a third of
  the arithmetic answers are still wrong after a right first calculator call, and only 16% of the GSM8K rows of
  `s` have one call. Does a larger share of one-call problems in the pass raise the score?
- **Answer: no.** No pass qualifies. With 58% of one-call problems the score is level with `s`
  (+0.36, p = 0.579); with 83% it is lower (−1.71, p < 0.001); with 100% it falls by 4.99
  points (p < 0.001).
- **Setup:** [`slurm/short.sh`](../../slurm/short.sh) runs [`runs/short_sft.sh`](../../runs/short_sft.sh) with
  `PARTS="o58 o83 o100"` at commit `ffcccda`, on the 16 first-pass checkpoints of round 9
  ([`../F3_F6_round9/`](../F3_F6_round9/)). Three second passes from each, with the settings and the code rows of
  `s` and about as many GSM8K rows (84,000), of which a larger share has one calculator call. With `s` this gives
  four doses on the same checkpoints.
- **Names:** `<base>-fwd<i>_o58`, `_o83` and `_o100`, from the first pass `<base>-fwd<i>` (for F5 and F6,
  `<base>-sft<i>` of [`../F5_final_run3/`](../F5_final_run3/)).
- **Cost:** 6.751e17 FLOPs of exploration: 1.379e16 for `o58` (34 steps) and 1.420e16 for `o83` and for
  `o100` (35 steps).
- **Jobs** (5240851 and 5240852): 1 h 15 min on 4 L40S GPUs for the 48 trainings and evaluations, then
  21 minutes on one GPU for the error analyses. No error line in the log.
- **Files here:** for each checkpoint, `<name>.json` is the official evaluation, `<name>.analysis.{json,txt}` the
  error analysis and `<name>.sft.txt` the settings and validation lines of the SFT log. `answer_length.{json,txt}`
  are the counts of [`analysis/answer_length.py`](../../analysis/answer_length.py) on the saved answers of the 48
  checkpoints.

## The four doses

Mean final score of the four lineages of a model, with the standard deviation. The row of `s` is the test of
round 9.

| Second pass | Mixture | One-call share of its GSM8K rows | F3 | F4 | F5 | F6 | Mean of the four |
|---|---|---|---|---|---|---|---|
| `s` (round 9) | `gsm8k_short:35,mbpp:8,tinygsm:1` | 16% | 31.38 (0.59) | 29.39 (1.10) | 29.01 (0.92) | 27.84 (1.42) | 29.40 |
| `o58` | `gsm8k_one:110,gsm8k_short:17,mbpp:8,tinygsm:1` | 58% | 32.78 (1.21) | 28.24 (0.92) | 27.68 (1.21) | 30.36 (1.72) | 29.76 |
| `o83` | `gsm8k_one:176,gsm8k_short:7,mbpp:8,tinygsm:1` | 83% | 28.88 (1.55) | 27.44 (2.37) | 27.19 (1.29) | 27.26 (0.94) | 27.69 |
| `o100` | `gsm8k_one:220,mbpp:8,tinygsm:1` | 100% | 21.90 (1.41) | 27.56 (1.61) | 22.50 (0.72) | 25.69 (1.27) | 24.41 |

Paired differences with `s` over the 16 first-pass checkpoints: mean, pairs where the new pass is higher, and the
p-value of the exact two-sided sign-flip test ([`analysis/compare_paired.py`](../../analysis/compare_paired.py)).

| Comparison | Final | Arithmetic | GSM8K easy | Python math | MBPP easy |
|---|---|---|---|---|---|
| `o58` against `s` | +0.36 (8/16, 0.579) | +3.25 (11/16, 0.189) | +0.72 (8/16, 0.539) | −1.84 (8/16, 0.186) | −0.69 (2/16, 0.158) |
| `o83` against `s` | −1.71 (2/16, < 0.001) | −3.56 (7/16, 0.096) | −0.26 (7/16, 0.817) | −1.72 (3/16, 0.018) | −1.30 (4/16, 0.063) |
| `o100` against `s` | −4.99 (1/16, < 0.001) | −14.09 (4/16, 0.003) | −4.46 (2/16, < 0.001) | −1.12 (5/16, 0.258) | −0.27 (5/16, 0.723) |

Mean over the 16 checkpoints, subset by subset:

| Second pass | Arithmetic | GSM8K easy | Python math | MBPP easy | Final |
|---|---|---|---|---|---|
| `s` (round 9) | 41.2 | 20.5 | 52.2 | 3.6 | 29.40 |
| `o58` | 44.4 | 21.3 | 50.4 | 3.0 | 29.76 |
| `o83` | 37.6 | 20.3 | 50.5 | 2.3 | 27.69 |
| `o100` | 27.1 | 16.1 | 51.1 | 3.4 | 24.41 |

## The length of the answers

The columns are those of [`../F3_F6_round9/`](../F3_F6_round9/README.md): 3,200 arithmetic answers, 2,352
gsm8k_easy answers and 3,200 python_math programs for each pass.

| Checkpoints | Arithmetic: right | Wrong after a right first call | No call | One call (right) | Two calls (right) | gsm8k_easy: three calls or more | Two calls (right) | python_math: one operation (right) |
|---|---|---|---|---|---|---|---|---|
| `s` (16%) | 41.6% | 34.2% | 10.0% | 37.6% (69.0%) | 45.0% (28.5%) | 18.0% | 65.2% (26.7%) | 82.9% (61.5%) |
| `o58` | 43.9% | 27.0% | 14.0% | 44.3% (70.6%) | 35.9% (28.3%) | 18.8% | 65.2% (27.0%) | 79.4% (61.8%) |
| `o83` | 37.9% | 31.4% | 13.5% | 40.2% (62.3%) | 38.3% (24.8%) | 19.3% | 62.4% (26.4%) | 79.5% (61.9%) |
| `o100` | 27.3% | 9.6% | 36.3% | 51.0% (44.4%) | 11.7% (23.1%) | 4.4% | 38.1% (23.4%) | 81.0% (61.6%) |

## Findings

- **No pass qualifies.** The rule asks for a mean above `s` on each of the four models and p < 0.05 over the 16
  pairs. `o58` is above `s` on F3 and F6 (+1.40 and +2.52) and below it on F4 and F5
  (−1.15 and −1.33); `o83` and `o100` are below it on the four models.
- **The arithmetic answers do not follow the dose (H5 does not hold).** The share of answers with one call goes
  from 37.6% (`s`) to 44.3%, 40.2% and 51.0%, and arithmetic by
  +3.25 (p = 0.189), −3.56 and −14.09
  (p = 0.003).
- **With one-call problems only, the model stops calling.** After `o100`, 36.3% of the arithmetic answers
  make no call (10.0% after `s`), and an answer with one call is right in 44.4% of the cases
  (69.0% after `s`). The pass reads 384 problems 220 times.
- **gsm8k_easy falls at the highest dose only (H6).** +0.72, −0.26 and
  −4.46 (p < 0.001). After `o100`, 45.2% of its answers have one call
  (11.7% after `s`), right in 13.1% of the cases.
- **The code subsets move little (H7).** python_math: −1.84 (p = 0.186),
  −1.72 (p = 0.018) and −1.12 (p = 0.258);
  mbpp_easy: −0.69, −1.30 and −0.27.
- **At 58% the late stops fall and the calls get worse.** After `o58`, 27.0% of the arithmetic answers are
  wrong after a right first call (34.2% after `s`), and 29.1% are wrong with no call or after a wrong
  first call (24.2%). The two changes nearly cancel.

## Limits

- **`s` was not run again.** Its 16 checkpoints are those of the test of round 9, trained from the same first
  passes with the same code, in an earlier job.
- **The doses repeat few problems many times.** `gsm8k_one` has 384 training rows; the passes read them 110, 176
  and 220 times. The test cannot tell a larger share of one-call problems from more repetitions of the same ones.
- **Three more passes compared on the same 638 problems.**

## What this changes

- **Nothing in the final script.** `st` stays next to `s`, and the script is not run again.
- **The report** gives the arithmetic answers that are wrong after a right first call as the main error left.
