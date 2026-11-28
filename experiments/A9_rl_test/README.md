# A9: the RL stage on A8 (28 Nov 2026)

- **Setup:** the fixed RL stage (`scripts/chat_rl.py`) starts from A8 (`d12_baseline_math_code_all`, SFT step 239) and
  uses 1e7 math tokens and 1e7 code tokens. That is 494 steps, 62 minutes on 4 L40S GPUs, and C_RL = 2.64e16 FLOPs
  (0.88% of B).
- **Scripts:** [`runs/rl_test.sh`](../../runs/rl_test.sh) for the run, and
  [`runs/eval_checkpoints.sh`](../../runs/eval_checkpoints.sh) for the scores along the run.
- **Files here:**
  - `A9-rl_on_A8.json`: the official evaluation of the last step (4 GPUs), with its error analysis in
    `A9-rl_on_A8.analysis.{json,txt}`.
  - `A9-rl_on_A8.rl.log`: the mean reward of every RL step.
  - `checkpoints/`: the official evaluation and error analysis of the starting point and of RL steps 100 to 494
    (1 GPU).

## Result

| Model | Arith | GSM8K easy | Python math | MBPP easy | Final | C_total |
|---|---|---|---|---|---|---|
| A8, the starting point | 3.0 | 16.3 | 44.5 | 3.3 | 16.78 | 37.3% |
| A9 = A8 + RL | 8.5 | 15.0 | 38.5 | 0.0 | 15.49 | 38.2% |

RL costs 1.3 points here. Arithmetic gains 11 problems, while python_math loses 12, MBPP 3 and GSM8K 2.

## The training reward falls during the run

Mean reward over windows of 50 steps. Steps alternate between a math batch and a code batch.

| Steps | Math | Code |
|---|---|---|
| 1–50 | 0.535 | 0.252 |
| 51–100 | 0.556 | 0.272 |
| 101–150 | 0.452 | 0.219 |
| 151–200 | 0.303 | 0.142 |
| 201–250 | 0.186 | 0.127 |
| 251–300 | 0.149 | 0.151 |
| 301–350 | 0.204 | 0.158 |
| 351–400 | 0.197 | 0.145 |
| 401–450 | 0.246 | 0.146 |
| 451–494 | 0.256 | 0.145 |

The reward holds for the first 100 steps. It then falls by more than half between steps 100 and 250, and only the
math reward recovers a little.

## Scores along the run (official evaluation on one GPU)

`chat_rl` saves a checkpoint every 100 steps. Job `rl_series` evaluated each of them, and the starting point again.

| Checkpoint | RL tokens per family | Arith | GSM8K easy | Python math | MBPP easy | Final |
|---|---|---|---|---|---|---|
| A8, SFT step 239 | 0 | 3.0 | 17.7 | 45.5 | 2.2 | 17.10 |
| RL step 100 | 2.5e6 | **10.5** | 17.7 | 42.0 | 1.1 | **17.82** |
| RL step 200 | 4.7e6 | 6.5 | 15.0 | 38.0 | 0.0 | 14.87 |
| RL step 300 | 6.6e6 | 6.5 | 8.2 | 40.0 | 0.0 | 13.67 |
| RL step 400 | 8.3e6 | 8.0 | 12.9 | 40.0 | 0.0 | 15.23 |
| RL step 494 | 1.0e7 | 7.0 | 13.6 | 39.5 | 0.0 | 15.03 |

**Evaluation noise:** these six rows come from one GPU, and the two rows of the first table from four. The same
checkpoint differs by 0.3 to 0.5 points between the two settings (A8: 17.10 and 16.78; step 494: 15.03 and 15.49).

## Error analysis along the run

| Checkpoint | Calculator on arithmetic | Arithmetic answers that loop | Calculator on GSM8K | GSM8K answers with `####` | GSM8K answers that loop | Valid Python: python_math | Valid Python: mbpp |
|---|---|---|---|---|---|---|---|
| A8, SFT step 239 | 0.5% | 67.5% | 5.4% | 98.0% | 2.7% | 96.0% | 79.1% |
| RL step 100 | 8.0% | 55.0% | 18.4% | 93.9% | 4.8% | 96.5% | 54.9% |
| RL step 200 | 5.0% | 67.5% | 19.7% | 65.3% | 20.4% | 88.5% | 14.3% |
| RL step 300 | 8.0% | 58.0% | 33.3% | 46.9% | 12.2% | 90.0% | 13.2% |
| RL step 400 | 15.0% | 47.5% | 27.9% | 61.9% | 6.1% | 88.0% | 19.8% |
| RL step 494 | 12.0% | 49.5% | 22.4% | 68.0% | 4.8% | 89.0% | 18.7% |

## Findings

1. **RL with 1e7 + 1e7 tokens lowers the score of A8,** from 16.78 to 15.49.
2. **The damage happens between steps 100 and 300.** At step 100 (2.5e6 tokens per family) the score is 17.82
   against 17.10 at the start, a difference within the noise. After that, MBPP programs stop being valid Python
   (79% at the start, 14% at step 200), and GSM8K answers lose their `####` line (98% at the start, 47% at step 300).
3. **Arithmetic is the one subset that RL improves:** from 3.0% to between 6.5% and 10.5% at every checkpoint. The
   calculator comes back in part, on 5–15% of arithmetic questions and 18–33% of GSM8K problems.
4. **Code suffers most.** python_math loses 3.5 to 7.5 points at every checkpoint, and MBPP falls to zero from
   step 200.

**Caveat:** the RL learning rate decays linearly with the tokens used. A run with a smaller budget is therefore not
the same as the first steps of this one: its learning rate falls faster.

## What to try next (not run)

- **A short RL run on A10,** with about 2e6 tokens per family, so that the learning rate reaches zero before the
  damage starts.
- **Math only** (`CODE_TOKENS=0`), since RL helps arithmetic and hurts code.
- **Checkpoint selection:** evaluate the saved RL steps with `runs/eval_checkpoints.sh` and keep the best one.
