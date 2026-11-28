# Phase A: SFT mixture sweep on the cluster baseline (28 Nov 2026)

- **Setup:** every variant fine-tunes the same base model, E2 (`d12_baseline`, rebuilt on Kuma), so only the SFT data
  changes. Each job used 4 L40S GPUs. Round 1 (A1–A8) took 28 minutes, round 2 (A10–A12) took 15 and round 3 (A13–A16) took 19.
- **Script:** [`runs/sft_sweep.sh`](../../runs/sft_sweep.sh).
- **Files here:** `<id>-<name>.json` is the official evaluation, and `<id>-<name>.analysis.{json,txt}` is the error
  analysis.
- **RL tests:** see [`../A9_rl_test/`](../A9_rl_test/) (A9, on A8) and [`../A17_rl_on_A10/`](../A17_rl_on_A10/) (A17 and A18, on A10).

## Scores (official evaluation, accuracy in %)

| Run | SFT mixture | SFT steps | Arith | GSM8K easy | Python math | MBPP easy | Final | C_total |
|---|---|---|---|---|---|---|---|---|
| E2 baseline | gsm8k:4, mbpp:8, tinygsm:1, smoltalk:1 | 84 | 3.5 | 4.1 | 22.5 | 0.0 | 7.52 | 35.2% |
| A1 base_rerun | same as E2 | 84 | 1.0 | 4.8 | 20.0 | 0.0 | 6.44 | 35.2% |
| A2 no_chat | gsm8k:4, mbpp:8, tinygsm:1 | 21 | 19.5 | 1.4 | 2.5 | 0.0 | 5.84 | 34.4% |
| A3 less_chat | A2 + smoltalk:0.25 | 37 | 6.5 | 2.7 | 8.0 | 0.0 | 4.31 | 34.6% |
| A4 gsm8k_x8 | A3 with gsm8k:8 | 47 | 3.5 | 4.8 | 5.0 | 0.0 | 3.32 | 34.7% |
| A5 metamath | A3 + metamathqa:1 | 141 | 2.5 | 14.3 | 29.0 | 1.1 | 11.72 | 36.0% |
| A6 tinygsm_more | A3 with tinygsm_all:0.15 | 75 | 4.0 | 4.8 | 31.5 | 0.0 | 10.07 | 35.1% |
| A7 magicoder | A3 + magicoder:1 | 87 | 3.0 | 6.8 | 23.0 | 1.1 | 8.48 | 35.3% |
| A8 math_code_all | A4 + A5 + A6 + A7 | 239 | 3.0 | 16.3 | 44.5 | 3.3 | 16.78 | 37.3% |
| A10 all_no_chat | A8 without smoltalk | 224 | 5.5 | 21.8 | **58.0** | 2.2 | 21.87 | 37.1% |
| A11 all_gsm8k_x16 | A8 with gsm8k:16 | 259 | 3.5 | 18.4 | 45.5 | 0.0 | 16.84 | 37.6% |
| A12 all_then_calc | A8, then a second pass on the A2 mixture | 239 + 21 | 12.0 | 17.0 | 27.5 | 2.2 | 14.68 | 37.6% |
| A13 nochat_tinygsm30 | A10 with tinygsm_all:0.3 | 272 | 5.0 | 19.0 | 54.0 | 2.2 | 20.06 | 37.8% |
| A14 nochat_tinygsm50 | A10 with tinygsm_all:0.5 | 337 | 4.5 | **23.8** | 53.0 | 1.1 | 20.60 | 38.6% |
| **A15 nochat_then_calc** | A10, then a second pass on the A2 mixture | 224 + 21 | **40.5** | 16.3 | 46.0 | 2.2 | **26.26** | 37.4% |
| A16 nochat_then_calc_lowlr | A15 with `--init-lr-frac=0.2` | 224 + 21 | 14.0 | **23.8** | 54.5 | **5.5** | 24.45 | 37.4% |

**Noise:** the baseline recipe has been run five times: 8.87 and 5.95 (README), 5.35 (E0), 7.52 (E2) and 6.44 (A1,
the same base as E2 with a new SFT run). A8, A10, A15 and A16 are far outside that range. Every variant was run once, so a gap
of a point or two between two variants is not a result.

## Error analysis (math completions regenerated on one GPU)

| Run | Calculator on arithmetic | Arithmetic answers that loop | Calculator on GSM8K | GSM8K answers with `####` | GSM8K answers that loop | Valid Python: python_math | Valid Python: mbpp |
|---|---|---|---|---|---|---|---|
| A1 base_rerun | 2.5% | 39.0% | 89.8% | 73.5% | 23.1% | 91.5% | 78.0% |
| A2 no_chat | 65.0% | 92.5% | 87.8% | 83.0% | 29.3% | 77.0% | 27.5% |
| A3 less_chat | 34.5% | 83.5% | 93.2% | 76.2% | 32.7% | 86.0% | 60.4% |
| A4 gsm8k_x8 | 16.0% | 93.0% | 95.2% | 91.2% | 7.5% | 90.5% | 57.1% |
| A5 metamath | 4.5% | 74.5% | 10.9% | 97.3% | 3.4% | 97.5% | 74.7% |
| A6 tinygsm_more | 11.5% | 87.5% | 95.2% | 83.0% | 19.0% | 98.0% | 52.7% |
| A7 magicoder | 6.0% | 76.5% | 94.6% | 84.4% | 14.3% | 93.0% | 60.4% |
| A8 math_code_all | 0.5% | 67.5% | 5.4% | 98.0% | 2.7% | 96.0% | 79.1% |
| A10 all_no_chat | 8.0% | 18.0% | 7.5% | 99.3% | 0.7% | 99.0% | 78.0% |
| A11 all_gsm8k_x16 | 0.5% | 66.0% | 7.5% | 98.6% | 2.0% | 96.5% | 71.4% |
| A12 all_then_calc | 52.0% | 33.5% | 93.2% | 88.4% | 11.6% | 92.5% | 73.6% |
| A13 nochat_tinygsm30 | 3.5% | 15.0% | 8.8% | 100.0% | 0.7% | 99.0% | 74.7% |
| A14 nochat_tinygsm50 | 3.0% | 16.5% | 6.1% | 99.3% | 0.7% | 97.5% | 72.5% |
| A15 nochat_then_calc | **93.0%** | **6.0%** | 96.6% | 98.0% | 3.4% | 97.5% | 69.2% |
| A16 nochat_then_calc_lowlr | 24.5% | 13.0% | 65.3% | 98.0% | 4.1% | 99.5% | 73.6% |

The accuracies in the analysis files differ from the official ones by one to three problems. The completions were
regenerated on one GPU, while the official run used four, and bf16 numerics depend on the batch shape.

## Findings of round 1 (A1–A8)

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

## Findings of round 2 (A10–A12, all built on A8)

6. **Removing SmolTalk from the full mixture is the best change so far.** A10 scores 21.87 against 16.78 for A8. GSM8K
   easy rises from 16.3% to 21.8% (8 more problems) and python_math from 44.5% to 58.0% (27 more problems). Arithmetic
   answers loop in 18% of cases instead of 67.5%. The run is also 15 steps shorter, so it costs less.
7. **Removing chat is not enough to bring the calculator back.** A10 calls it on 8% of arithmetic questions, against
   65% for A2, which has no chat either. In round 1, every source added to A3 lowered that rate, from 34.5% to between
   4.5% and 16% (A4–A7). So any added data dilutes the habit, not chat alone. Arithmetic stays at 5.5%.
8. **More GSM8K epochs do not bring it back either.** A11 doubles the GSM8K epochs of A8 and scores the same (16.84
   against 16.78). The calculator is still called on only 7.5% of GSM8K problems.
9. **A short second pass brings the calculator back, at the expense of code.** A12 continues A8 for 21 steps on the A2
   mixture. The calculator is then called on 52% of arithmetic questions and 93% of GSM8K problems. Arithmetic rises
   from 3.0% to 12.0% and GSM8K holds (17.0%), but python_math falls from 44.5% to 27.5%, so the total drops to 14.68.
   The pass used a new optimizer and the default learning rate. What the model saw last decides the calculator
   habit, and 21 steps are enough to change it.

## Findings of round 3 (A13–A16, all built on A10)

10. **More TinyGSM does not help further.** A13 doubles the TinyGSM share of A10, and A14 more than triples it. They
    score 20.06 and 20.60 against 21.87, with python_math at 54.0% and 53.0% against 58.0%. These gaps are within the
    noise, so python_math has stopped improving with more TinyGSM, while the SFT gets longer (272 and 337 steps
    against 224).
11. **The calculator pass works on A10: A15 is the best run so far, at 26.26.** It is the 21-step pass of A12 (the A2
    mixture, a new optimizer, the default learning rate), applied to A10. The calculator is called on 93% of
    arithmetic questions, against 8% before, and arithmetic rises from 5.5% to 40.5% (81 problems instead of 11).
    Arithmetic answers loop in 6% of cases. The price is 24 problems of python_math (58.0% to 46.0%) and 8 of GSM8K
    (21.8% to 16.3%). On A8, which had SmolTalk in its first pass, the same pass brought the calculator back on only
    52% of arithmetic questions and cost 17 points of python_math (A12).
12. **A quarter of the learning rate gives a milder version of the same trade.** In A16 the calculator is called on
    24.5% of arithmetic questions and 65.3% of GSM8K problems. Arithmetic reaches 14.0%. GSM8K (23.8%) and MBPP
    (5.5%, 5 problems) are slightly above A10, and python_math (54.5%) is 7 problems below it, all within the noise.
    A16 scores 24.45. The learning rate of the pass sets how far the model moves toward the calculator, so a value
    between 0.2 and 0.8 may give a better balance.
13. **When the calculator is called on a bare arithmetic question, the answer is right less than half of the time**
    (43% in both A15 and A16). The model often wraps the question in an invented word problem and computes something
    else: for "What is 126 plus 390?", A15 computes `390-126`. In the SFT data, calculator calls appear only inside
    GSM8K word problems, never after a bare arithmetic question.
14. **On GSM8K, the calculator style is not better than working in the text.** A15 calls the calculator on 96.6% of
    GSM8K problems and solves 16.3% of them. A10 calls it on 7.5% and solves 21.8%. The gain of the pass is all in
    arithmetic.

## Candidates for round 4 (not run)

- **Learning rates between A16 and A15** (`--init-lr-frac` of 0.4 and 0.6), to keep more of python_math and GSM8K
  while the calculator comes back on arithmetic.
- **Repeats of A10, A15 and A16** with new SFT runs. Every variant was run once, and the choice between these three
  rests on gaps of 2 to 4 points.
- **The calculator pass on a model pretrained with math and code** (Phase B, [`../B_pretrain_mixtures/`](../B_pretrain_mixtures/)).
