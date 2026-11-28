# Phase A, round 1: SFT mixture sweep on the cluster baseline (28 Nov 2026)

- **Setup:** every variant fine-tunes the same base model, E2 (`d12_baseline`, rebuilt on Kuma), so only the SFT data
  changes. Each job used 4 L40S GPUs. The whole sweep took 28 minutes.
- **Script:** [`runs/sft_sweep.sh`](../../runs/sft_sweep.sh).
- **Files here:** `<id>-<name>.json` is the official evaluation, and `<id>-<name>.analysis.{json,txt}` is the error
  analysis.

## Scores (official evaluation, accuracy in %)

| Run | SFT mixture | SFT steps | Arith | GSM8K easy | Python math | MBPP easy | Final | C_total |
|---|---|---|---|---|---|---|---|---|
| E2 baseline | gsm8k:4, mbpp:8, tinygsm:1, smoltalk:1 | 84 | 3.5 | 4.1 | 22.5 | 0.0 | 7.52 | 35.2% |
| A1 base_rerun | same as E2 | 84 | 1.0 | 4.8 | 20.0 | 0.0 | 6.44 | 35.2% |
| A2 no_chat | gsm8k:4, mbpp:8, tinygsm:1 | 21 | **19.5** | 1.4 | 2.5 | 0.0 | 5.84 | 34.4% |
| A3 less_chat | A2 + smoltalk:0.25 | 37 | 6.5 | 2.7 | 8.0 | 0.0 | 4.31 | 34.6% |
| A4 gsm8k_x8 | A3 with gsm8k:8 | 47 | 3.5 | 4.8 | 5.0 | 0.0 | 3.32 | 34.7% |
| A5 metamath | A3 + metamathqa:1 | 141 | 2.5 | 14.3 | 29.0 | 1.1 | 11.72 | 36.0% |
| A6 tinygsm_more | A3 with tinygsm_all:0.15 | 75 | 4.0 | 4.8 | 31.5 | 0.0 | 10.07 | 35.1% |
| A7 magicoder | A3 + magicoder:1 | 87 | 3.0 | 6.8 | 23.0 | 1.1 | 8.48 | 35.3% |
| **A8 math_code_all** | A4 + A5 + A6 + A7 | 239 | 3.0 | **16.3** | **44.5** | **3.3** | **16.78** | 37.3% |

**Noise:** the baseline recipe has been run five times: 8.87 and 5.95 (README), 5.35 (E0), 7.52 (E2) and 6.44 (A1,
the same base as E2 with a new SFT run). A8 is far outside that range.

## Error analysis (math completions regenerated on one GPU)

| Run | Calculator on arithmetic | Arithmetic answers that loop | Calculator on GSM8K | GSM8K answers with `####` | GSM8K answers that loop | Valid Python: python_math | Valid Python: mbpp |
|---|---|---|---|---|---|---|---|
| A1 base_rerun | 2.5% | 39.0% | 89.8% | 73.5% | 23.1% | 91.5% | 78.0% |
| A2 no_chat | **65.0%** | 92.5% | 87.8% | 83.0% | 29.3% | 77.0% | 27.5% |
| A3 less_chat | 34.5% | 83.5% | 93.2% | 76.2% | 32.7% | 86.0% | 60.4% |
| A4 gsm8k_x8 | 16.0% | 93.0% | 95.2% | 91.2% | 7.5% | 90.5% | 57.1% |
| A5 metamath | 4.5% | 74.5% | 10.9% | 97.3% | 3.4% | 97.5% | 74.7% |
| A6 tinygsm_more | 11.5% | 87.5% | 95.2% | 83.0% | 19.0% | 98.0% | 52.7% |
| A7 magicoder | 6.0% | 76.5% | 94.6% | 84.4% | 14.3% | 93.0% | 60.4% |
| A8 math_code_all | 0.5% | 67.5% | 5.4% | 98.0% | 2.7% | 96.0% | 79.1% |

The accuracies in the analysis files differ from the official ones by one or two problems. The completions were
regenerated on one GPU, while the official run used four, and bf16 numerics depend on the batch shape.

## Findings

1. **More math and code data in SFT works, and the gains add up.** MetaMathQA takes GSM8K easy from about 4% to 14%
   (A5). Five times more TinyGSM takes python_math from about 22% to 31% (A6). A8 combines them and reaches 16.78,
   more than twice the baseline.
2. **Chat data suppresses calculator use on bare arithmetic.** The calculator is called on 65% of arithmetic
   questions with no SmolTalk (A2), 34.5% with a quarter of it (A3), and 2.5% with all of it (A1). A2 reaches 19.5% on
   arithmetic, by far the best.
3. **MetaMathQA switches the calculator off.** With it, the calculator is called on 5–11% of GSM8K problems, against
   about 90% without. Its solutions do the arithmetic in the text. GSM8K accuracy still rises, and loops nearly
   disappear there, but arithmetic stays near 3%.
4. **Short SFT runs hurt code.** A2, A3 and A4 have 21 to 47 steps, and python_math falls to 2.5–8%. In these three,
   the effect of the mixture is confounded with the length of the run.
5. **Arithmetic answers still loop** in 67–93% of cases, in every variant.

## Round 2

A10, A11 and A12 in `runs/sft_sweep.sh` build on A8 to bring the calculator back on arithmetic. A9 is the RL test
on A8.
