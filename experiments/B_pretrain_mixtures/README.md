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

## Repeats on both bases: round 5 (29 Nov 2026)

- **Setup:** the recipe of A15 was run three more times on each d12 base (variants A25–A30 of
  `runs/sft_sweep.sh`): the SFT of A10 (A25, A27, A29), each followed by the calculator pass at the default learning
  rate (A26, A28, A30). With the earlier runs, E2 has five lineages and B5 has four, where a lineage is one first
  pass and the pass that follows it. A24, a second run of the pass on the checkpoint of A10, is left out so that
  each first pass counts once.
- **Cost:** 9.94e16 FLOPs per lineage, 5.96e17 for the six.
- **Jobs:** one per base, 23 and 22 minutes on 4 L40S GPUs.
- **Script:** [`slurm/round5.sh`](../../slurm/round5.sh).
- **Files here:** `B5-A25-…` to `B5-A30-…`, with the same four files per variant as for B5 above. The runs on E2 are
  in [`../A_sft_sweep/`](../A_sft_sweep/).
- **Statistics:** [`analysis/compare_groups.py`](../../analysis/compare_groups.py) prints the means, the standard
  deviations and the tests of the second table below:

  ```bash
  # the first passes, then the lineages after the calculator pass
  python -m analysis.compare_groups --a E2 experiments/A_sft_sweep/{A10,A21,A25,A27,A29}-*.json \
                                    --b B5 experiments/B_pretrain_mixtures/B5-{A10,A25,A27,A29}-*.json
  python -m analysis.compare_groups --a E2 experiments/A_sft_sweep/{A15,A22,A26,A28,A30}-*.json \
                                    --b B5 experiments/B_pretrain_mixtures/B5-{A15,A26,A28,A30}-*.json
  ```

Final score of every lineage (official evaluation, %):

| Base | First pass | SFT of A10 | Calculator pass | After the pass | Gain |
|---|---|---|---|---|---|
| E2 | A10 | 21.87 | A15 | 26.26 | +4.39 |
| E2 | A21 | 19.09 | A22 | 21.62 | +2.53 |
| E2 | A25 | 19.30 | A26 | 23.18 | +3.88 |
| E2 | A27 | 17.65 | A28 | 22.13 | +4.48 |
| E2 | A29 | 19.10 | A30 | 26.07 | +6.97 |
| B5 | B5-A10 | 21.51 | B5-A15 | 22.20 | +0.69 |
| B5 | B5-A25 | 21.14 | B5-A26 | 23.64 | +2.50 |
| B5 | B5-A27 | 20.79 | B5-A28 | 22.66 | +1.87 |
| B5 | B5-A29 | 20.76 | B5-A30 | 19.74 | −1.02 |

Mean ± standard deviation over the lineages (accuracy in %). The last column is the p-value of an exact two-sided
permutation test on the difference of the means, over the 126 ways to split the nine runs into five and four. Ten
tests are shown, with no correction for multiple tests.

| Stage | Measure | E2 (5 runs) | B5 (4 runs) | B5 − E2 | p |
|---|---|---|---|---|---|
| SFT of A10 | Final | 19.40 ± 1.53 | 21.05 ± 0.35 | +1.65 | 0.095 |
| SFT of A10 | Arithmetic | 5.70 ± 1.52 | 5.12 ± 0.85 | −0.58 | 0.508 |
| SFT of A10 | GSM8K easy | 17.96 ± 3.32 | 26.53 ± 1.84 | +8.57 | 0.016 |
| SFT of A10 | Python math | 52.40 ± 3.61 | 49.25 ± 0.87 | −3.15 | 0.143 |
| SFT of A10 | MBPP easy | 1.54 ± 0.60 | 3.30 ± 0.90 | +1.76 | 0.024 |
| After the pass | Final | 23.85 ± 2.19 | 22.06 ± 1.66 | −1.79 | 0.238 |
| After the pass | Arithmetic | 34.10 ± 4.68 | 22.38 ± 2.93 | −11.73 | 0.016 |
| After the pass | GSM8K easy | 17.01 ± 2.59 | 15.99 ± 2.51 | −1.02 | 0.627 |
| After the pass | Python math | 43.20 ± 4.98 | 45.75 ± 2.90 | +2.55 | 0.413 |
| After the pass | MBPP easy | 1.10 ± 0.78 | 4.12 ± 2.89 | +3.02 | 0.071 |

One value per lineage, in the order of the first table. The calculator rates come from the error analysis, whose
math completions are regenerated on one GPU.

| Measure | E2 (five lineages) | B5 (four lineages) |
|---|---|---|
| SFT validation bpb after the SFT of A10 | 0.2339, 0.2341, 0.2339, 0.2342, 0.2343 | 0.2185, 0.2187, 0.2186, 0.2184 |
| GSM8K problems solved before the pass (of 147) | 32, 23, 31, 25, 21 | 43, 37, 38, 38 |
| GSM8K problems solved after the pass | 24, 27, 29, 19, 26 | 21, 22, 29, 22 |
| Calculator on GSM8K before the pass | 7.5%, 9.5%, 10.2%, 10.9%, 11.6% | 6.1%, 6.8%, 8.8%, 6.1% |
| Calculator on GSM8K after the pass | 96.6%, 96.6%, 96.6%, 97.3%, 98.6% | 95.2%, 96.6%, 98.0%, 97.3% |
| Calculator on arithmetic after the pass | 93.0%, 81.5%, 76.5%, 81.5%, 85.0% | 70.5%, 71.5%, 63.0%, 66.5% |
| Right answers among the calculator calls on arithmetic, after the pass | 43.0%, 32.5%, 38.6%, 42.9%, 40.6% | 34.0%, 30.8%, 33.3%, 28.6% |
| MBPP problems solved before the pass (of 91) | 2, 2, 1, 1, 1 | 3, 4, 3, 2 |
| MBPP problems solved after the pass | 2, 1, 0, 1, 1 | 5, 6, 4, 0 |
| Valid Python on mbpp before the pass | 78.0%, 72.5%, 72.5%, 76.9%, 76.9% | 83.5%, 86.8%, 82.4%, 85.7% |
| Valid Python on mbpp after the pass | 69.2%, 64.8%, 61.5%, 64.8%, 67.0% | 84.6%, 85.7%, 80.2%, 74.7% |

13. **Before the pass, the mixture with math and code is 1.65 points ahead (21.05 against 19.40, p = 0.095).** The
    lead is in GSM8K and MBPP. Every first pass on B5 solves more GSM8K problems than every first pass on E2: 37 to
    43 of 147 against 21 to 32 (26.5% against 18.0% on average, p = 0.016). MBPP is at 2 to 4 problems of 91 against
    1 or 2 (p = 0.024). Python_math is 3.15 points lower on B5 (p = 0.14) and arithmetic is the same. This confirms
    finding 11, which rested on one run, and it is the reverse of the d8 proxies (finding 5).
14. **The calculator pass adds 4.45 points on E2 and 1.01 on B5, so after the pass E2 is 1.79 points ahead (23.85
    against 22.06, p = 0.24).** The pass raises the score in all five lineages on E2, by 2.53 to 6.97 points. On B5
    it raises it in three lineages of four, by 0.69 to 2.50, and lowers it by 1.02 in the fourth. The same test on
    the gains of the two bases gives p = 0.016.
15. **Arithmetic after the pass is lower on B5 in every run: 18.0% to 24.0%, against 28.0% to 40.5% on E2
    (p = 0.016).** Both parts of the mechanism are weaker. The calculator is called on 63.0% to 71.5% of arithmetic
    questions, against 76.5% to 93.0%. When it is called, the answer is right in 28.6% to 34.0% of cases, against
    32.5% to 43.0%.
16. **The pass removes the GSM8K lead of B5.** GSM8K falls from 26.5% to 16.0% on B5, and from 18.0% to 17.0% on E2.
    Before the pass, both bases call the calculator on 6% to 12% of GSM8K problems, and after it on 95% to 99%. The
    lead of B5 was in answers written without the calculator, and the pass replaces that way of answering on both
    bases.
17. **The SFT validation loss is lower on B5 in every run, and it does not predict the score after the pass.** After
    the SFT of A10 it is 0.2184 to 0.2187 on B5 and 0.2339 to 0.2343 on E2. The base with the lower loss scores
    higher before the pass and lower after it.
18. **Before the pass, scores vary less between runs on B5.** The standard deviation of the final score is 0.35 over
    four runs, against 1.53 over five on E2. After the pass the two are close (1.66 and 2.19). These are estimates
    from few runs.
19. **MBPP stays higher on B5**, before the pass (3.3% against 1.5%) and after it (4.1% against 1.1%, p = 0.071).
    Its first-pass answers are valid Python in 82.4% to 86.8% of cases, against 72.5% to 78.0%. One problem is 1.1%
    of this subset, so these are differences of two or three problems.

## Decision after the repeats

- **The score still does not choose a mixture.** With the whole recipe, FineWeb alone is 1.79 points ahead
  (p = 0.24). Without the pass, the mixture with math and code is 1.65 points ahead (p = 0.095). Both gaps are
  smaller than the range of one recipe on one base (17.65 to 21.87 for the first passes on E2).
- **The mixture changes where the points come from.** Math and code in pretraining add GSM8K and MBPP problems
  before the pass. The pass then gains less arithmetic on that base and removes its GSM8K lead.
- **The rule of [`PLAN.md`](../PLAN.md) is not applied.** It was written before these runs: without a difference of
  several points, choose the mixture on the SFT validation loss. That loss is lower on B5 in every run, and the
  score after the pass is not higher there (finding 17), so it is not a sound basis for the choice.
- **What would settle it** is the calculator pass on B5. If B5 reached the arithmetic of E2 after the pass (34.1%
  instead of 22.4%) with its other subsets unchanged, its mean would be 25.0, above the 23.85 of E2. No pass tuned
  for B5 has been tried: the learning rate and the length of the pass were chosen on E2.
- **Until then**, the recipe with the highest mean is FineWeb alone, the SFT of A10 and the pass at the default
  learning rate: 23.85 over five lineages.

## Two variants of the calculator pass on both bases: round 6 (29 Nov 2026)

- **Setup:** two variants of the calculator pass were run on the nine first-pass checkpoints, five on E2 and four on
  B5 (variants A31–A40 of `runs/sft_sweep.sh`; B5 has no second first pass, so A32 and A37 exist on E2 only). `long`
  is the default pass at twice the length (`gsm8k:8,mbpp:16,tinygsm:2`, 42 steps). `gsm` keeps the 21 steps and takes
  75% of its rows from GSM8K instead of 54% (`gsm8k:6,mbpp:8,tinygsm:0.5`). The definitions, the rule set before the
  runs and the test over the nine checkpoints are in [`../A_sft_sweep/`](../A_sft_sweep/) (findings 24 to 29).
- **Cost:** 1.70e16 FLOPs per `long` pass and 8.52e15 per `gsm` pass: 1.02e17 for the eight runs on B5 and
  2.30e17 for the 18.
- **Jobs:** one per base, 22 minutes on E2 and 18 on B5, on 4 L40S GPUs.
- **Script:** [`slurm/round6.sh`](../../slurm/round6.sh).
- **Files here:** `B5-A31-…` to `B5-A40-…`, with the same four files per variant as for B5 above.

Final score by checkpoint on B5 (official evaluation, %):

| First pass | No pass | Default pass | `long` | `gsm` |
|---|---|---|---|---|
| B5-A10 | 21.51 | 22.20 (B5-A15) | 20.72 (B5-A31) | 13.31 (B5-A36) |
| B5-A25 | 21.14 | 23.64 (B5-A26) | 22.38 (B5-A33) | 19.60 (B5-A38) |
| B5-A27 | 20.79 | 22.66 (B5-A28) | 23.20 (B5-A34) | 19.90 (B5-A39) |
| B5-A29 | 20.76 | 19.74 (B5-A30) | 17.75 (B5-A35) | 14.90 (B5-A40) |
| Mean | 21.05 | 22.06 | 21.01 | 16.92 |

Mean by base and pass (accuracy in %). On E2 the default pass on the checkpoint of A10 is the mean of A15 and A24, so
its mean is 23.93 here against 23.85 in the section above, where A24 is left out.

| Base | Pass | Arithmetic | GSM8K easy | Python math | MBPP easy | Final |
|---|---|---|---|---|---|---|
| E2 | None | 5.70 | 17.96 | 52.40 | 1.54 | 19.40 |
| E2 | Default | 34.55 | 16.87 | 43.20 | 1.10 | 23.93 |
| E2 | `long` | 24.40 | 12.93 | 42.80 | 1.76 | 20.47 |
| E2 | `gsm` | 38.20 | 13.33 | 30.60 | 2.42 | 21.14 |
| B5 | None | 5.12 | 26.53 | 49.25 | 3.30 | 21.05 |
| B5 | Default | 22.38 | 15.99 | 45.75 | 4.12 | 22.06 |
| B5 | `long` | 21.38 | 13.95 | 47.62 | 1.10 | 21.01 |
| B5 | `gsm` | 23.12 | 12.93 | 28.62 | 3.02 | 16.92 |

The two bases under each pass. The last column is the p-value of the exact two-sided permutation test over the 126
splits, as in the section above.

| Pass | Measure | E2 (5 checkpoints) | B5 (4 checkpoints) | B5 − E2 | p |
|---|---|---|---|---|---|
| Default | Final | 23.93 | 22.06 | −1.87 | 0.238 |
| Default | Arithmetic | 34.55 | 22.38 | −12.17 | 0.016 |
| `long` | Final | 20.47 | 21.01 | +0.54 | 0.714 |
| `long` | Arithmetic | 24.40 | 21.38 | −3.03 | 0.429 |
| `gsm` | Final | 21.14 | 16.92 | −4.21 | 0.008 |
| `gsm` | Arithmetic | 38.20 | 23.12 | −15.08 | 0.008 |

One value per checkpoint of B5, in the order of the first table. The rates come from the error analysis, whose math
completions are regenerated on one GPU.

| Measure | Default pass | `long` | `gsm` |
|---|---|---|---|
| Calculator on arithmetic | 70.5%, 71.5%, 63.0%, 66.5% | 47.5%, 77.0%, 62.0%, 69.0% | 87.5%, 81.5%, 87.0%, 79.5% |
| Right answers among the calculator calls on arithmetic | 34.0%, 30.8%, 33.3%, 28.6% | 33.7%, 30.5%, 40.3%, 21.7% | 25.1%, 30.1%, 31.0%, 27.7% |
| Arithmetic problems solved (of 200) | 48, 47, 48, 36 | 36, 49, 53, 33 | 40, 51, 54, 40 |
| Valid Python on python_math | 98.0%, 98.0%, 98.0%, 98.0% | 100.0%, 97.5%, 100.0%, 97.5% | 86.0%, 93.5%, 98.0%, 90.5% |
| Held-out bpb of the pass mixture at the end | 0.2598, 0.2610, 0.2589, 0.2663 | 0.3035, 0.3055, 0.3025, 0.3077 | 0.2814, 0.2759, 0.2716, 0.2843 |

20. **On B5 too, neither variant is better than the default pass.** `long` is 1.05 points below it on average. It
    is above it on one checkpoint of four, by 0.54 points. `gsm` is 5.13 points below and is above it on none.
    With four pairs the sign-flip test cannot give less than p = 0.125, so the test is made over the nine checkpoints
    of both bases (finding 24 of [`../A_sft_sweep/`](../A_sft_sweep/)).
21. **No pass raises arithmetic on B5.** It is at 22.38% with the default pass, 21.38% with `long` and 23.12% with
    `gsm`, against 34.55%, 24.40% and 38.20% on E2. With `gsm` the calculator is called on 79.5% to 87.5% of
    arithmetic questions on B5, as often as on E2 with the default pass (76.5% to 93.0%). The answer is then right
    in 25.1% to 31.0% of the calls, against 32.5% to 48.6% on E2. The gap of B5 on arithmetic is in what the model
    computes once it calls the calculator, and more calls do not close it.
22. **The `gsm` pass costs B5 more than E2:** 16.92 against 21.14 (p = 0.008). Python_math loses 17.12 points
    on B5 and 12.60 on E2. The held-out bpb of the pass mixture ends at 0.2716 to 0.2843 on B5 and at 0.2638
    to 0.2669 on E2, for the same 21 steps on the same rows.
23. **With `long` the two bases are level** (21.01 and 20.47, p = 0.71). E2 loses most of the lead on arithmetic
    that it has with the default pass (24.40% against 21.38%, p = 0.43).

## Decision after round 6

- **The default pass stays on both bases** (the rule of [`PLAN.md`](../PLAN.md), applied in finding 24 of
  [`../A_sft_sweep/`](../A_sft_sweep/)).
- **No pass was found that brings B5 above E2.** The decision after the repeats left one question open: whether a
  pass tuned for B5 would bring its arithmetic to the level of E2. Three passes at the default learning rate have now
  been run on B5 (the default, `long` and `gsm`), and arithmetic stays between 21% and 23%. At a lower learning rate
  it was at 13.0% (B5-A16). The best mean on B5 is still the default pass (22.06), against 23.93 on E2
  (p = 0.24).
- **B5 without the pass is not an alternative.** Every checkpoint of E2 with the default pass (21.62 to 26.65)
  scores above every first pass on B5 (20.76 to 21.51, p = 0.040).
- **Working choice for the final run: FineWeb alone.** With the whole recipe it has the higher mean, nothing tried
  brings the mixture with math and code above it, and it is the pretraining data of the baseline, so the final
  pipeline changes one stage less. The difference between the two bases is still inside the noise: this is the
  choice of the simpler option, not a measured loss for the mixture.
- **What the mixture with math and code does better stays true:** before the pass it solves more GSM8K problems
  (26.5% against 18.0%, p = 0.016) and more MBPP problems (finding 13).
