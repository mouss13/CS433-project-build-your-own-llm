# Phase B: pretraining mixtures on d8 proxies (28 Nov 2026)

- **Setup:** four d8 models (8 layers, width 512) are pretrained from scratch with the same settings, and only the
  data mixture changes. Each run has 1,920 steps of 256 × 1,024 tokens: 5.03e8 tokens and 1.52e17 FLOPs (5.1% of B).
- **SFT:** the same for all four, with the mixture of A10 (`gsm8k:8, mbpp:8, tinygsm_all:0.15, metamathqa:1,
  magicoder:1`). It takes 447 steps and 3.54e16 FLOPs. The batch is half that of the d12 runs, so the same data takes
  twice as many steps as in A10.
- **Cost:** 1.87e17 FLOPs per lineage (6.2% of B).
- **Job:** 50 minutes on 4 L40S GPUs for the four lineages. A pretraining run takes 7.7 minutes and an SFT run 1.7.
- **Script:** [`runs/proxy_pretrain.sh`](../../runs/proxy_pretrain.sh), with the mixtures of
  [`configs/mixtures/`](../../configs/mixtures/).
- **Files here:** `<id>-<name>.json` is the official evaluation, and `<id>-<name>.analysis.{json,txt}` is the error
  analysis. `<id>-<name>.pretrain.txt` and `<id>-<name>.sft.txt` keep the settings and validation lines of the two
  training logs.

## Scores (official evaluation, accuracy in %)

| Run | Pretraining mixture (tokens) | Arith | GSM8K easy | Python math | MBPP easy | Final | SFT validation bpb | C_total |
|---|---|---|---|---|---|---|---|---|
| B1 baseline | 100% FineWeb | 2.5 | **22.4** | 45.5 | 0.0 | 17.61 | 0.2534 | 6.2% |
| B2 web_math | 70% FineWeb, 30% FineMath | 3.5 | 15.6 | **53.5** | 0.0 | 18.16 | 0.2488 | 6.2% |
| B3 web_code | 80% FineWeb, 20% CodeParrot | 4.5 | 15.0 | 38.0 | 1.1 | 14.64 | 0.2506 | 6.2% |
| B4 web_math_code | 50% FineWeb, 30% FineMath, 20% CodeParrot | **6.0** | 18.4 | 52.0 | 1.1 | **19.37** | **0.2454** | 6.2% |
| A10, for reference (d12, 100% FineWeb, same SFT data) | | 5.5 | 21.8 | 58.0 | 2.2 | 21.87 | – | 37.1% |

## Validation loss

| Run | Pretraining bpb at the end (own mixture) | SFT bpb before SFT | SFT bpb after SFT |
|---|---|---|---|
| B1 baseline | 1.1103 | 1.2163 | 0.2534 |
| B2 web_math | 1.1020 | 0.8407 | 0.2488 |
| B3 web_code | 1.1102 | 0.8263 | 0.2506 |
| B4 web_math_code | 1.0912 | 0.6543 | 0.2454 |

- **The pretraining bpb is not comparable across runs.** Each run measures it on the validation split of its own
  mixture.
- **The SFT bpb is comparable.** All four runs measure it on the same 1,896 held-out rows of the SFT mixture.

## Error analysis (math completions regenerated on one GPU)

| Run | Calculator on arithmetic | Arithmetic answers that loop | Calculator on GSM8K | GSM8K answers with `####` | GSM8K answers that loop | Valid Python: python_math | Valid Python: mbpp |
|---|---|---|---|---|---|---|---|
| B1 baseline | 1.0% | 30.0% | 10.2% | 98.6% | 3.4% | 98.5% | 71.4% |
| B2 web_math | 5.0% | 17.5% | 10.9% | 98.0% | 2.0% | 99.0% | 83.5% |
| B3 web_code | 6.0% | 30.0% | 10.2% | 97.3% | 4.1% | 95.0% | 73.6% |
| B4 web_math_code | 1.0% | 29.0% | 10.2% | 97.3% | 2.0% | 97.0% | 79.1% |

## Findings

1. **A d8 proxy with the SFT of A10 scores 14.6 to 19.4.** The plan expected scores close to zero at this size. B1
   has the same pretraining source and the same SFT data as A10, with a pretraining 6.7 times cheaper (1.52e17
   against 1.02e18 FLOPs), and scores 17.61 against 21.87. For comparison, changing only the SFT mixture on the d12 base moved the score from 7.52 (baseline)
   to 21.87 (A10). In this range, the SFT data matters more than the pretraining compute.
2. **Math and code in pretraining lower the SFT validation loss.** All three mixtures end below B1, and B4 is the
   lowest (0.2454 against 0.2534, 3% lower). Before SFT the gap is much larger (0.65 against 1.22), because these
   models have already seen math and code. SFT closes most of it.
3. **B4 has the highest score, but B1, B2 and B4 are within 1.8 points.** That is inside the noise of single runs.
   Against B1, B4 solves 13 more python_math problems and 7 more arithmetic questions, and 6 fewer GSM8K problems.
   B2 shows the same pattern: 16 more on python_math and 10 fewer on GSM8K.
4. **B3 (web and code) is the lowest, at 14.64.** It solves 15 fewer python_math problems and 11 fewer GSM8K
   problems than B1, although its SFT validation loss is lower. B4 has the same share of code and shows no such
   drop on python_math. With one run per mixture, we cannot tell a real effect of code from noise.
5. **GSM8K easy is best with web text only.** B1 solves 33 problems, and the three other mixtures solve 22 to 27.
   This is the one pattern shared by all three mixtures.
6. **No source ran out.** Every source is still in its first pass at the end of pretraining. A longer run must check
   this again in the `epoch:` field of the pretraining log, because a source that runs out starts over.
7. **The calculator is almost never called on bare arithmetic** (1–6% of questions), as in A10. These proxies do not
   include the calculator pass of A15.

## Decision after the d8 proxies

B4 is ahead on both measures, by a small margin. The evidence is not strong enough at this size to commit the final
run to it. The next step is to confirm it one size up: a d12 pretrained on the B4 mixture with the settings of the
baseline, then the same post-training as the best A runs (the SFT of A10, then the calculator pass of A15), compared
with the same recipe on E2.

## Confirmation at d12: B5 (28 Nov 2026)

- **Setup:** a d12 pretrained on the B4 mixture with the settings of the baseline E2: 2,520 steps of 512 × 1,024
  tokens, 1.32e9 tokens, 1.02e18 FLOPs. Then the post-training of A10, A15 and A16, as on E2.
- **Data:** FineMath and CodeParrot were rebuilt with 16 and 10 files (1,672,864 and 470,278 documents) instead of 5
  and 4. No source ran out: all three are in their first pass at every step of the pretraining log.
- **Cost:** 1.13e18 FLOPs of exploration compute. Each lineage costs the same as on E2 (37.1% of B with the SFT of
  A10, 37.4% with a pass).
- **Job:** 53 minutes on 4 L40S GPUs, of which 40.8 for the pretraining.
- **Script:** [`runs/confirm_mixture.sh`](../../runs/confirm_mixture.sh).
- **Files here:** `B5-d12_web_math_code.pretrain.txt`, and `B5-<variant>.{json,analysis.json,analysis.txt,sft.txt}`
  for the three post-training variants.

Scores (official evaluation, accuracy in %). The runs on E2 are in [`../A_sft_sweep/`](../A_sft_sweep/): E2 has
100% FineWeb in pretraining, and its recipes were run two or three times.

| Post-training | Base | Arith | GSM8K easy | Python math | MBPP easy | Final |
|---|---|---|---|---|---|---|
| SFT of A10 | E2 (A10, A21) | 5.5, 7.0 | 21.8, 15.6 | 58.0, 51.5 | 2.2, 2.2 | 21.87, 19.09 |
| SFT of A10 | B5 | 4.0 | 29.3 | 49.5 | 3.3 | 21.51 |
| then the pass of A15 | E2 (A15, A24, A22) | 40.5, 45.0, 28.0 | 16.3, 15.0, 18.4 | 46.0, 46.0, 39.0 | 2.2, 2.2, 1.1 | 26.26, 27.04, 21.62 |
| then the pass of A15 | B5 | 24.0 | 14.3 | 45.0 | 5.5 | 22.20 |
| then the pass of A16 | E2 (A16, A23) | 14.0, 18.0 | 23.8, 17.7 | 54.5, 53.0 | 5.5, 2.2 | 24.45, 22.72 |
| then the pass of A16 | B5 | 13.0 | 23.1 | 52.5 | 2.2 | 22.71 |

| Measure | E2 | B5 |
|---|---|---|
| SFT validation bpb before the SFT of A10 | 1.0620 | 0.5424 |
| SFT validation bpb after the SFT of A10 | 0.2339, 0.2341 | 0.2185 |
| Valid Python on mbpp | 63.7% to 78.0% (seven runs) | 83.5%, 84.6%, 84.6% |
| mbpp answers that define the expected function | 93.4% to 95.6% (seven runs) | 97.8% (three runs) |
| Calculator on arithmetic after the pass of A15 | 93.0%, 92.5%, 81.5% | 70.5% |
| Calculator on arithmetic after the pass of A16 | 24.5%, 31.0% | 34.5% |

8. **At d12 the mixture does not change the final score beyond the noise.** With the SFT of A10, B5 scores 21.51,
   inside the two runs on E2 (19.09 and 21.87). With the passes, B5 scores 22.20 and 22.71, at the low end of the
   runs on E2 (21.62 to 27.04 for the pass of A15, 22.72 and 24.45 for the pass of A16). Two runs of one recipe on E2
   differ by up to 5.4 points, so one run per recipe on B5 cannot show a gain or a loss of a few points.
9. **The SFT validation loss is lower on B5, and that gap is not noise.** After the SFT of A10 it is 0.2185, against
   0.2339 and 0.2341 for the two runs on E2. The gap between the bases (0.015) is 75 times the gap between the two
   E2 runs (0.0002). The loss separates the two bases and the score does not. In the sweep, the two E2 runs with
   almost the same loss are 2.8 points apart (finding 15 there), so a lower loss is not yet a higher score.
10. **Code in pretraining shows in the form of the code answers, not in the MBPP score.** MBPP answers on B5 are
    valid Python in 84% of cases, against 64% to 78% on E2, and they define the expected function more often. B5
    solves 3, 5 and 2 MBPP problems out of 91, and the E2 runs solve 1 to 5.
11. **GSM8K with the SFT of A10 is the highest of all runs (29.3%, 43 problems)**, against 32 and 23 problems for
    the two runs on E2. At d8 the pattern was the reverse: the proxy with web text only had the best GSM8K (finding
    5). With one run on B5, this is not established.
12. **The pass of A15 moves B5 less.** The calculator is then called on 70.5% of arithmetic questions, against 81.5%
    to 93.0% on E2, and arithmetic reaches 24.0%, against 28.0% to 45.0%. This is one run.

## Decision after B5

The score does not choose between the two mixtures. The SFT validation loss and the form of the code answers favour
the mixture with math and code, and the calculator pass may work less well on it. The choice for the final run stays
open until the recipes are repeated on B5, as they were on E2.
