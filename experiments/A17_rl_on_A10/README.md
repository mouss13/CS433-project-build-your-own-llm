# A17 and A18: short RL runs on A10 (28 Nov 2026)

- **Setup:** the fixed RL stage (`scripts/chat_rl.py`) starts from A10 (`d12_baseline_all_no_chat`, SFT step 224),
  the best SFT model when these runs were submitted. In A9, RL on A8 held for 100 steps and then did damage (see
  [`../A9_rl_test/`](../A9_rl_test/)), so both runs here are short:
  - **A17:** 2e6 math tokens + 2e6 code tokens. 81 steps, C_RL = 4.95e15 FLOPs (0.17% of B).
  - **A18:** 2e6 math tokens, no code. 41 steps, C_RL = 2.45e15 FLOPs (0.08% of B).
- **Job:** both runs and their evaluations took 17 minutes on 4 L40S GPUs.
- **Scripts:** [`runs/rl_test.sh`](../../runs/rl_test.sh), submitted by [`slurm/round3.sh`](../../slurm/round3.sh).
- **RL problems:** GSM8K for the math batches; TinyGSM and MBPP for the code batches.
- **Files here:** `A17-rl_on_A10.*` and `A18-rl_math_on_A10.*`. For each run, `.json` is the official evaluation,
  `.analysis.{json,txt}` is the error analysis, and `.rl.log` has the mean reward of every RL step.

## Result

| Model | RL tokens (math + code) | RL steps | Arith | GSM8K easy | Python math | MBPP easy | Final | C_total |
|---|---|---|---|---|---|---|---|---|
| A10, the starting point | 0 | – | 5.5 | 21.8 | 58.0 | 2.2 | 21.87 | 37.1% |
| A17 = A10 + RL | 2e6 + 2e6 | 81 | 6.0 | 23.1 | 54.5 | 1.1 | 21.18 | 37.3% |
| A18 = A10 + RL, math only | 2e6 + 0 | 41 | 6.0 | 20.4 | 53.5 | 1.1 | 20.25 | 37.2% |

Neither run beats A10. A17 is 0.7 points below it and A18 is 1.6 points below. The largest change on a subset is
python_math, with 7 and 9 fewer problems solved out of 200. Each run was done once, so these gaps are within the noise.

## Training reward

Mean reward by window of 25 steps. In A17, steps alternate between a math batch and a code batch.

| Steps | A17 math | A17 code | A18 math |
|---|---|---|---|
| 1–25 | 0.518 | 0.271 | 0.544 |
| 26–50 | 0.593 | 0.279 | 0.564 (steps 26–41) |
| 51–75 | 0.583 | 0.274 | – |
| 76–81 | 0.539 | 0.240 | – |

The reward stays flat. It does not fall as it did in A9 after step 100, and it does not rise.

## Error analysis

| Model | Calculator on arithmetic | Arithmetic answers that loop | Calculator on GSM8K | GSM8K answers with `####` | GSM8K answers that loop | Valid Python: python_math | Valid Python: mbpp |
|---|---|---|---|---|---|---|---|
| A10, the starting point | 8.0% | 18.0% | 7.5% | 99.3% | 0.7% | 99.0% | 78.0% |
| A17 = A10 + RL | 11.0% | 26.5% | 10.2% | 100.0% | 0.0% | 99.5% | 64.8% |
| A18 = A10 + RL, math only | 9.0% | 19.0% | 8.2% | 100.0% | 0.7% | 99.0% | 71.4% |

## Findings

1. **A short RL run does no damage, and brings no gain.** GSM8K answers keep their `####` line, python_math programs
   stay valid, and the scores stay within the noise of A10.
2. **The arithmetic gain of A9 does not appear here.** In A9, arithmetic rose from 3.0% to 10.5% in the first 100
   steps on A8. On A10 it moves by one problem (5.5% to 6.0%), and the calculator rate barely changes (8% to 9–11%).
3. **MBPP programs lose validity even in a short run.** Valid Python falls from 78.0% to 64.8% with code batches
   (A17) and to 71.4% without them (A18). A9 showed the same direction, more strongly (79% to 55% at step 100).
4. **None of the three RL runs (A9, A17, A18) improved on its starting point beyond the noise.** The post-training
   gains so far all come from the SFT data and the SFT schedule (see [`../A_sft_sweep/`](../A_sft_sweep/)).

**Caveats:** each run was done once. RL was not tried on A15, the model with the calculator pass, which became the
best SFT model in the same round.
