# G1: SFT data and second pass, on one local GPU

63 evaluated runs, 5–8 December, on one RTX 6000 Ada (at most 10 GB of its memory; the cluster was busy).
They changed only the SFT data and the second pass. The result is the change of `runs/experiment.sh` on the branch `ghrusanov/sft-recipe`, which the team tested on the cluster as round 8 of [`experiments/PLAN.md`](../PLAN.md).

## Setup

- **Base model:** `d12_local_b1`, pretrained locally with the pretraining command of `runs/experiment.sh`
  (d12, `configs/mixtures/web_math_code.json`, 2,520 steps; val bpb 0.970). All runs start from it, so their scores
  compare with each other, not with the cluster runs.
- **Evaluation:** `scripts.evaluate` on the full validation suite, official settings.
- **Files:** `<run>.json` is the evaluation result of each run (scores and FLOP ledger). `runs.tsv` lists every
  run with its four subset scores, its share of B, its status and what it changed.
- **Run names:** `L1` uses the team's SFT settings. `L2`, `L2b`, `L2c`, `L2d` are four repeats of the first pass
  with the filtered MetaMathQA (`metamathqa_fwd`). A suffix names the second pass: `g12` = `gsm8k:12,mbpp:8,tinygsm:1`,
  `lr04` = `--init-lr-frac=0.4`.
- **Decision rule:** keep a change only if it gains at least 1 point on a repeat run as well. Two runs of the same
  command differ by up to 5 points, and the validation suite cannot separate gaps under about 3–4 points.

## Results

| SFT settings | Runs | Final score | Arithmetic | GSM8K | Python math | MBPP |
|---|---|---|---|---|---|---|
| Team settings: full MetaMathQA, second pass `gsm8k:4` at half LR | 1 | 22.4 | 15.0 | 17.7 | 53.5 | 3.3 |
| Full MetaMathQA, second pass `gsm8k:8`, `12` or `16` at half LR | 3 | 24.4–26.2 | 18.5–30.5 | 16–22 | 52–55 | 3–7 |
| Filtered MetaMathQA, second pass `gsm8k:4` at half LR | 2 | 25.5 | 27.0 | 18.0 | 52.8 | 4.4 |
| Filtered MetaMathQA, second pass `gsm8k:8` at half LR | 4 | 28.8 | 35.4 | 20.9 | 55.2 | 3.9 |
| **Filtered MetaMathQA, second pass `gsm8k:12` at half LR** | **4** | **30.4** | **43.0** | **20.9** | **54.0** | **3.9** |
| Filtered MetaMathQA, second pass `gsm8k:16` at half LR | 4 | 29.2 | 35.9 | 18.9 | 56.0 | 6.1 |

Scores are the mean over the runs (one per first pass).

**What changed the score:**
1. **Filtered MetaMathQA** (`my_filters.py:metamath_forward`). A third of MetaMathQA asks for "the value of unknown
   variable x", and every answer starts "To solve this problem, we need to determine the value of x". After the team's
   first pass, 150 of the 200 arithmetic answers copy that opening with an invented story instead of computing.
2. **More GSM8K in the second pass.** GSM8K solutions compute with the calculator tool; with 12 passes instead of 4
   the model calls it on bare arithmetic questions.

Neither change works alone (about 26 each); together they give 30.4.

**Tried and dropped:** the default learning rate in the second pass (12–17.5), learning rates 0.25, 0.3, 0.5 and 0.6,
`gsm8k:10`, `14` and `24`, GSM8K problems with at most two calculator calls, more TinyGSM or none, more MBPP,
TinyGSM without rounding, keeping MetaMathQA's FOBAR questions, and averaging the weights of two checkpoints.

## Compute

Every run lineage costs 36.4–37.4% of B. All exploration here: 2.36e18 FLOPs (0.79 B), of which 1.02e18 for the
local pretraining and 1.34e18 for the SFT runs; evaluation is not counted. These runs are in [`experiments/LOG.md`](../LOG.md) (rows `G1-…`) and in its exploration total.
