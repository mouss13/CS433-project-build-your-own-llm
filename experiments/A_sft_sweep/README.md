# Phase A: SFT mixture sweep on the cluster baseline (28–29 Nov 2026)

- **Setup:** every variant fine-tunes the same base model, E2 (`d12_baseline`, rebuilt on Kuma), so only the SFT data
  changes. Each job used 4 L40S GPUs. Round 1 (A1–A8) took 28 minutes, round 2 (A10–A12) took 15, round 3 (A13–A16) took 19, round 4 (A19–A24) took 17 and round 5 (A25–A30) took 23.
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
| A15 nochat_then_calc | A10, then a second pass on the A2 mixture | 224 + 21 | 40.5 | 16.3 | 46.0 | 2.2 | 26.26 | 37.4% |
| A16 nochat_then_calc_lowlr | A15 with `--init-lr-frac=0.2` | 224 + 21 | 14.0 | **23.8** | 54.5 | **5.5** | 24.45 | 37.4% |
| A19 nochat_then_calc_lr04 | A15 with `--init-lr-frac=0.4` | 224 + 21 | 19.0 | 15.0 | 53.5 | 1.1 | 22.14 | 37.4% |
| A20 nochat_then_calc_lr06 | A15 with `--init-lr-frac=0.6` | 224 + 21 | 28.0 | 19.7 | 48.5 | 2.2 | 24.61 | 37.4% |
| A21 all_no_chat_r2 | repeat of A10 | 224 | 7.0 | 15.6 | 51.5 | 2.2 | 19.09 | 37.1% |
| A22 nochat_then_calc_r2 | the pass of A15 on A21 | 224 + 21 | 28.0 | 18.4 | 39.0 | 1.1 | 21.62 | 37.4% |
| A23 nochat_then_calc_lowlr_r2 | the pass of A16 on A21 | 224 + 21 | 18.0 | 17.7 | 53.0 | 2.2 | 22.72 | 37.4% |
| A24 nochat_then_calc_r3 | the pass of A15 again on A10 | 224 + 21 | **45.0** | 15.0 | 46.0 | 2.2 | **27.04** | 37.4% |
| A25 all_no_chat_r3 | repeat of A10 | 224 | 4.5 | 21.1 | 50.5 | 1.1 | 19.30 | 37.1% |
| A26 r3_then_calc | the pass of A15 on A25 | 224 + 21 | 31.5 | 19.7 | 41.5 | 0.0 | 23.18 | 37.4% |
| A27 all_no_chat_r4 | repeat of A10 | 224 | 4.0 | 17.0 | 48.5 | 1.1 | 17.65 | 37.1% |
| A28 r4_then_calc | the pass of A15 on A27 | 224 + 21 | 35.5 | 12.9 | 39.0 | 1.1 | 22.13 | 37.4% |
| A29 all_no_chat_r5 | repeat of A10 | 224 | 7.5 | 14.3 | 53.5 | 1.1 | 19.10 | 37.1% |
| A30 r5_then_calc | the pass of A15 on A29 | 224 + 21 | 35.0 | 17.7 | 50.5 | 1.1 | 26.07 | 37.4% |

**Noise:** the baseline recipe has been run five times: 8.87 and 5.95 (README), 5.35 (E0), 7.52 (E2) and 6.44 (A1,
the same base as E2 with a new SFT run). A8, A10, A15 and A16 are far outside that range. Round 4 repeated A10, A15 and A16
(A21–A24): two runs of the same recipe differ by up to 5.4 points, so a gap of a few points between two single runs is
not a result (findings 15 and 16). Round 5 added three lineages (A25–A30): over five runs, the recipe of A10 has a
standard deviation of 1.53 points and the recipe of A15 one of 2.19 (findings 20 and 21).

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
| A15 nochat_then_calc | 93.0% | 6.0% | 96.6% | 98.0% | 3.4% | 97.5% | 69.2% |
| A16 nochat_then_calc_lowlr | 24.5% | 13.0% | 65.3% | 98.0% | 4.1% | 99.5% | 73.6% |
| A19 nochat_then_calc_lr04 | 45.0% | 9.5% | 77.6% | 99.3% | 2.0% | 97.0% | 68.1% |
| A20 nochat_then_calc_lr06 | 83.0% | 5.5% | 95.2% | 98.0% | 4.1% | 96.5% | 58.2% |
| A21 all_no_chat_r2 | 9.5% | 13.0% | 9.5% | 98.0% | 3.4% | 99.5% | 72.5% |
| A22 nochat_then_calc_r2 | 81.5% | 19.5% | 96.6% | 98.0% | 3.4% | 97.5% | 64.8% |
| A23 nochat_then_calc_lowlr_r2 | 31.0% | 12.5% | 62.6% | 95.9% | 2.7% | 100.0% | 71.4% |
| A24 nochat_then_calc_r3 | 92.5% | 9.0% | 95.2% | 97.3% | 3.4% | 98.5% | 63.7% |
| A25 all_no_chat_r3 | 8.5% | 12.0% | 10.2% | 97.3% | 3.4% | 99.0% | 72.5% |
| A26 r3_then_calc | 76.5% | 18.0% | 96.6% | 99.3% | 4.1% | 96.0% | 61.5% |
| A27 all_no_chat_r4 | 4.0% | 20.0% | 10.9% | 98.0% | 2.0% | 99.0% | 76.9% |
| A28 r4_then_calc | 81.5% | 13.0% | 97.3% | 96.6% | 6.1% | 95.5% | 64.8% |
| A29 all_no_chat_r5 | 6.5% | 8.0% | 11.6% | 99.3% | 2.7% | 98.5% | 76.9% |
| A30 r5_then_calc | 85.0% | 18.5% | 98.6% | 99.3% | 2.7% | 97.0% | 67.0% |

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

## Findings of round 4 (A19–A24)

Round 4 has two parts. A19 and A20 run the calculator pass of A15 at `--init-lr-frac` 0.4 and 0.6, between A16 (0.2)
and A15 (the default, 0.8). A21–A24 repeat earlier runs with nothing changed: A21 is A10 again, A22 and A23 apply the
passes of A15 and A16 to A21, and A24 applies the pass of A15 again to the checkpoint of A10.

Final score by first-pass checkpoint and by learning rate of the pass:

| First pass | No pass | 0.2 | 0.4 | 0.6 | 0.8 (default) |
|---|---|---|---|---|---|
| A10 | 21.87 | 24.45 (A16) | 22.14 (A19) | 24.61 (A20) | 26.26 (A15), 27.04 (A24) |
| A21, the repeat of A10 | 19.09 | 22.72 (A23) | – | – | 21.62 (A22) |

15. **Two runs of the same recipe differ by several points.** A21 uses the same base model, data, settings and seed
    as A10. Its training loss is identical at step 1 and differs from step 2, so training on the GPUs is not
    deterministic. The final validation bpb is almost the same (0.2341 against 0.2339), but the score is 19.09
    against 21.87: A21 solves 9 fewer GSM8K problems and 13 fewer python_math problems. Of the 638 problems, 47 are
    solved only by A10 and 28 only by A21. With the pass on top, the two lineages differ by 4.6 points at the default
    learning rate (A15 and A22) and by 1.7 points at 0.2 (A16 and A23).
16. **The pass itself adds little noise.** A24 repeats the pass of A15 from the same checkpoint and scores 27.04
    against 26.26. These two models disagree on 45 problems (19 solved only by A15, 26 only by A24). A15 and A22,
    which start from two different first passes, disagree on 149. In this pair of lineages, most of the difference
    comes from the first pass.
17. **The pass raised the score in all seven runs**, by 0.3 to 5.2 points over its starting checkpoint (table above).
    The gain is in arithmetic every time: 14.0% to 45.0% after the pass, against 5.5% and 7.0% before.
18. **The learning rate of the pass sets how often the calculator is called. Round 4 does not show a better value
    than the default.** On the checkpoint of A10:

    | `--init-lr-frac` | Calculator on arithmetic | Arithmetic | Python math | Final |
    |---|---|---|---|---|
    | 0.2 (A16) | 24.5% | 14.0 | 54.5 | 24.45 |
    | 0.4 (A19) | 45.0% | 19.0 | 53.5 | 22.14 |
    | 0.6 (A20) | 83.0% | 28.0 | 48.5 | 24.61 |
    | 0.8 (A15, A24) | 93.0%, 92.5% | 40.5, 45.0 | 46.0, 46.0 | 26.26, 27.04 |

    Calculator use and arithmetic rise with the learning rate, and python_math falls. The final scores at 0.2, 0.4
    and 0.6 are about 2 to 5 points below those at the default, which is within the noise of finding 15 for single
    runs. On A21, the pass at 0.2 (22.72) is 1.1 points above the pass at the default (21.62).
19. **The validation loss does not show what the pass does.** The held-out bpb of the pass mixture rises during
    every pass, from 0.263 or 0.264 to between 0.267 and 0.304, while the score rises. On the checkpoint of A10 it
    rises most at the lower learning rates (0.303 at 0.2 and 0.304 at 0.4, against 0.288 at 0.6 and 0.270 at the
    default), where the gain on arithmetic is smallest. The pass has to be judged on the scores of the validation
    suite.

## What round 4 changes

- **Single runs cannot rank variants that are a few points apart.** This also applies to the earlier rounds: the
  order of A10, A13 and A14, and the order of A15 and A16, are not established. The effects that are larger than the
  noise are the step from the baseline recipe (5 to 9) to A8 and A10 (17 to 22), and the effect of the calculator
  pass on arithmetic.
- **The recipe kept for now** is the mixture of A10, then the pass at the default learning rate. It has the two
  highest scores (26.26 and 27.04) and the largest effect on arithmetic. Its third run (21.62) is below both runs at
  0.2, so this choice rests on few runs.
- **A comparison between two base models needs several SFT runs per base**, which matters for B5
  ([`../B_pretrain_mixtures/`](../B_pretrain_mixtures/)). One first pass takes 3.4 minutes of training on 4 GPUs and
  adds 3.0% of the budget to the exploration compute.
- **Arithmetic remains the largest gap.** With the calculator called on 93% of questions, 40.5% and 45.0% are solved
  (A15, A24). Among the calculator calls on arithmetic, 32.5% to 51.6% give the right answer in the five passes of
  round 4 (finding 13).

## Findings of round 5 (A25–A30)

Round 5 runs the recipe of A15 three more times: A25, A27 and A29 are the SFT of A10 again, and A26, A28 and A30
apply the calculator pass at the default learning rate to each of them. The same six runs were made on the base model
B5, and the comparison of the two bases is in [`../B_pretrain_mixtures/`](../B_pretrain_mixtures/). E2 now has five
lineages, where a lineage is one first pass and the pass that follows it:

| First pass | Final | Validation bpb | Calculator pass | Final | Gain |
|---|---|---|---|---|---|
| A10 | 21.87 | 0.2339 | A15 | 26.26 | +4.39 |
| A21 | 19.09 | 0.2341 | A22 | 21.62 | +2.53 |
| A25 | 19.30 | 0.2339 | A26 | 23.18 | +3.88 |
| A27 | 17.65 | 0.2342 | A28 | 22.13 | +4.48 |
| A29 | 19.10 | 0.2343 | A30 | 26.07 | +6.97 |
| Mean (standard deviation) | 19.40 (1.53) | | | 23.85 (2.19) | +4.45 (1.61) |

A24, the second run of the pass on the checkpoint of A10 (27.04), is left out of the means so that each first pass
counts once.

20. **The SFT of A10 scores 19.40 on average over five runs, and A10 itself was the highest of the five.** The runs
    span 17.65 to 21.87, with a standard deviation of 1.53. Rounds 2 and 3 compared single runs of other mixtures
    with the 21.87 of A10. A13 and A14 (more TinyGSM, 20.06 and 20.60) are inside the range of the five runs, so they
    do not show that more TinyGSM helps or hurts. A8 (the same mixture with SmolTalk, 16.78) is below all five, by
    0.9 to 5.1 points, and was run once.
21. **The calculator pass adds 4.45 points on average.** It raised the score in all five lineages, by 2.53 to 6.97
    points. On average arithmetic goes from 5.7% to 34.1%, python_math from 52.4% to 43.2% and GSM8K from 18.0% to
    17.0%. The recipe of A15 scores 23.85 on average, with a standard deviation of 2.19. Its first two scores (26.26,
    and 27.04 for A24) came from the best of the five first passes.
22. **The validation loss is the same in the five first passes and the score is not.** The validation bpb is between
    0.2339 and 0.2343, and the scores span 4.2 points. Of the 638 problems, 398 are solved by none of the five first
    passes, 64 by all five, and 176 by one to four of them.
23. **Correction to finding 19: the held-out bpb of the pass mixture does not rise in every pass.** In round 5 it
    rises in A26 (0.2632 to 0.2655) and in A30 (0.2640 to 0.2711), and it falls in A28 (0.2634 to 0.2576). A30 has
    the highest value at the end and the highest score of the three (26.07), and A28 has the lowest value and the
    lowest score (22.13). The conclusion of finding 19 holds: this loss does not show what the pass does.

## What round 5 changes

- **Expect about 24 from this recipe on E2, not 26 or 27.** The two highest scores so far (26.26 and 27.04) both
  started from the best of the five first passes.
- **The pass is confirmed on E2:** it gains 2.5 to 7.0 points in five lineages out of five. Its learning rate is
  still open: the two lineages at 0.2 (A16 and A23) score 24.45 and 22.72, inside the range at the default.
- **The comparison with the base model B5** is in [`../B_pretrain_mixtures/`](../B_pretrain_mixtures/): the mixture
  with math and code is ahead before the pass and behind after it, and neither gap is larger than the noise.
- **Arithmetic is still the largest gap:** 28.0% to 40.5% after the pass on E2.
