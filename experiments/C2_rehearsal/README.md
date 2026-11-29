# C2: rehearsal of the final pipeline (29 Nov 2026)

- **Questions**, set before the run in [`PLAN.md`](../PLAN.md): (1) does [`runs/experiment.sh`](../../runs/experiment.sh)
  rebuild a submission from an empty folder, with no manual step? (2) Does the calculator pass raise the score on a
  second d12 pretrained on FineWeb, as it does on E2? (3) How far apart are two pretraining runs of one recipe?
- **Setup:** [`slurm/rehearsal.sh`](../../slurm/rehearsal.sh) runs the script unchanged on an empty
  `NANOCHAT_BASE_DIR`. The script builds the seven sources of
  [`configs/data/experiment.json`](../../configs/data/experiment.json), trains the tokenizer, pretrains the d12 of the
  baseline on FineWeb (2,520 steps, 1.022e18 FLOPs), trains four lineages (the SFT of A10, 224 steps, then the
  default calculator pass, 21 steps), evaluates the eight checkpoints, packages the one with the best validation
  score and evaluates the package.
- **The same recipe as E2.** No commit of the team touches the model or the training scripts, so both runs used the
  same code. The two base checkpoints record the same settings, key by key, and the same position of the data loader
  at the end. The seed is fixed in the code (42). The data has the same fingerprint. What differs is the run:
  training on GPUs is not deterministic.
- **Cost:** 1.420e18 FLOPs of exploration compute: 1.022e18 for the pretraining and 9.940e16 for each
  lineage, the same as on E2 to the FLOP. A checkpoint costs 37.1% of B before the pass and 37.4% after it.
  The whole script trains 47.3% of B.
- **Jobs:** 31 minutes for the data build, then 1 h 12 min on 4 L40S GPUs for the script, of which 40.9 minutes
  for the pretraining, then 5 minutes for the error analyses. Before them, a 79-second job ran the selection and
  packaging steps on the checkpoint of A15 (26.04 from the package, on one GPU).
- **Files here:** `C2-d12_rehearsal.pretrain.txt` keeps the settings, the validation lines and the last training step
  of the pretraining log. For each checkpoint, `C2-<name>.json` is the official evaluation,
  `C2-<name>.analysis.{json,txt}` the error analysis and `C2-<name>.sft.txt` the settings and validation lines of the
  SFT log. `selection.json` is the choice of [`scripts/select_checkpoint.py`](../../scripts/select_checkpoint.py),
  `package_eval.json` the evaluation of the package, and `package/` the data card, the data manifest and the index
  that the package holds next to the model. The data card still has a placeholder for the team name.
- **Statistics:** [`analysis/compare_groups.py`](../../analysis/compare_groups.py) prints the means, the standard
  deviations and the tests against E2, and [`analysis/compare_paired.py`](../../analysis/compare_paired.py) the
  change with the pass:

  ```bash
  A=experiments/A_sft_sweep; R=experiments/C2_rehearsal
  # the first passes, the lineages after the pass, then the change with the pass on the new d12
  python -m analysis.compare_groups --a E2 $A/{A10,A21,A25,A27,A29}-*.json --b C2 $R/C2-sft{1,2,3,4}.json
  python -m analysis.compare_groups --a E2 $A/A15-nochat_then_calc.json,$A/A24-nochat_then_calc_r3.json \
                                           $A/{A22,A26,A28,A30}-*.json --b C2 $R/C2-sft{1,2,3,4}_calc.json
  python -m analysis.compare_paired --reference $R/C2-sft{1,2,3,4}.json --variant $R/C2-sft{1,2,3,4}_calc.json
  ```

  The test on the change with the pass is the same permutation test on the differences after − before, one per
  lineage. `report/make_assets.py` computes it.

## The pipeline (question 1)

- **It ran to the end without a manual step.** The last lines of the job are the evaluation of the package:
  `status: OK, within budget`.
- **No data warning.** The data manifest of the package lists the six sources in the lineage of the selected
  checkpoint and no problem (`"problems": []`). The 21,000-problem build of TinyGSM is used by the pass only, so it is
  not in the lineage of a checkpoint from before the pass.
- **The rebuilt data is the data of the team folder.** The seven sources have the same fingerprints and the same
  counts, and the tokenizer files are identical (same MD5).

| Source | Training documents | Fingerprint |
|---|---|---|
| `fineweb` | 4,182,360 | `3ffcc40e161c` |
| `gsm8k` | 7,100 | `041b5f20507a` |
| `mbpp` | 446 | `b141a30b4cec` |
| `tinygsm` | 21,000 | `43de51a8a38a` |
| `tinygsm_all` | 679,132 | `f7253d358440` |
| `metamathqa` | 233,209 | `1fdb072cdec5` |
| `magicoder` | 37,784 | `bd343186f6f0` |

- **The pretraining repeats that of E2 in cost and in data:** 1.022e18 FLOPs, the data loader ends at the same file
  and row group, and the run stays in its first pass over FineWeb.
- **The selection chose a checkpoint from before the pass:** `sft:d12_rehearsal_sft1`, 20.51, for 37.1% of B. The
  package evaluated on one GPU scores 20.13: three arithmetic answers of 200 differ (1.5% against 3.0%). The
  evaluations of the script run on four GPUs. The checkpoint of A15 shows the same gap: 26.26 on four GPUs and
  26.04 from its package on one.

## Scores (official evaluation, accuracy in %)

| Run | Post-training | Arith | GSM8K easy | Python math | MBPP easy | Final | C_total |
|---|---|---|---|---|---|---|---|
| C2-sft1 | SFT of A10 | 3.0 | 29.9 | 48.0 | 1.1 | 20.51 | 37.1% |
| C2-sft1_calc | C2-sft1, then the default pass | 9.0 | 13.6 | 39.0 | 0.0 | 15.40 | 37.4% |
| C2-sft2 | SFT of A10, run 2 | 5.0 | 23.8 | 46.0 | 1.1 | 18.98 | 37.1% |
| C2-sft2_calc | C2-sft2, then the default pass | 9.5 | 12.2 | 35.0 | 1.1 | 14.46 | 37.4% |
| C2-sft3 | SFT of A10, run 3 | 3.0 | 28.6 | 44.5 | 1.1 | 19.29 | 37.1% |
| C2-sft3_calc | C2-sft3, then the default pass | 13.0 | 16.3 | 35.5 | 2.2 | 16.76 | 37.4% |
| C2-sft4 | SFT of A10, run 4 | 3.5 | 27.2 | 47.0 | 3.3 | 20.25 | 37.1% |
| C2-sft4_calc | C2-sft4, then the default pass | 7.0 | 12.9 | 36.0 | 0.0 | 13.98 | 37.4% |

Mean over the lineages of each base. E2 is the d12 of the baseline, and its runs are in
[`../A_sft_sweep/`](../A_sft_sweep/). B5 is the d12 pretrained on FineWeb, FineMath and CodeParrot
([`../B_pretrain_mixtures/`](../B_pretrain_mixtures/)), and C1 the d14 pretrained on FineWeb
([`../C1_d14_candidate/`](../C1_d14_candidate/)). On the checkpoint of A10 on E2, the score after the pass is the
mean of A15 and A24.

| Base | Stage | Lineages | Arith | GSM8K easy | Python math | MBPP easy | Final | sd of the final score |
|---|---|---|---|---|---|---|---|---|
| E2: d12, FineWeb | SFT of A10 | 5 | 5.70 | 17.96 | 52.40 | 1.54 | 19.40 | 1.53 |
| C2: d12, FineWeb, second pretraining run | SFT of A10 | 4 | 3.62 | 27.38 | 46.38 | 1.65 | 19.76 | 0.74 |
| B5: d12, FineWeb with math and code | SFT of A10 | 4 | 5.12 | 26.53 | 49.25 | 3.30 | 21.05 | 0.35 |
| C1: d14, FineWeb | SFT of A10 | 4 | 5.50 | 23.47 | 54.25 | 2.20 | 21.35 | 1.33 |
| E2: d12, FineWeb | After the default pass | 5 | 34.55 | 16.87 | 43.20 | 1.10 | 23.93 | 2.30 |
| C2: d12, FineWeb, second pretraining run | After the default pass | 4 | 9.62 | 13.78 | 36.38 | 0.82 | 15.15 | 1.22 |
| B5: d12, FineWeb with math and code | After the default pass | 4 | 22.38 | 15.99 | 45.75 | 4.12 | 22.06 | 1.66 |
| C1: d14, FineWeb | After the default pass | 4 | 14.62 | 16.33 | 37.62 | 2.75 | 17.83 | 1.22 |

C2 against E2. p is the p-value of the exact two-sided permutation test over the 126 splits. Fifteen tests are
shown, with no correction for multiple tests; 0.008 is the smallest value the test can give with four and five runs.

| Stage | Measure | C2 | E2 | C2 − E2 | p |
|---|---|---|---|---|---|
| SFT of A10 | Final | 19.76 | 19.40 | +0.36 | 0.675 |
| SFT of A10 | Arithmetic | 3.62 | 5.70 | −2.08 | 0.063 |
| SFT of A10 | GSM8K easy | 27.38 | 17.96 | +9.42 | 0.008 |
| SFT of A10 | Python math | 46.38 | 52.40 | −6.02 | 0.016 |
| SFT of A10 | MBPP easy | 1.65 | 1.54 | +0.11 | 1.000 |
| After the default pass | Final | 15.15 | 23.93 | −8.78 | 0.008 |
| After the default pass | Arithmetic | 9.62 | 34.55 | −24.92 | 0.008 |
| After the default pass | GSM8K easy | 13.78 | 16.87 | −3.10 | 0.103 |
| After the default pass | Python math | 36.38 | 43.20 | −6.83 | 0.048 |
| After the default pass | MBPP easy | 0.82 | 1.10 | −0.27 | 0.683 |
| Change with the pass | Final | −4.61 | +4.53 | −9.14 | 0.008 |
| Change with the pass | Arithmetic | +6.00 | +28.85 | −22.85 | 0.008 |
| Change with the pass | GSM8K easy | −13.61 | −1.09 | −12.52 | 0.008 |
| Change with the pass | Python math | −10.00 | −9.20 | −0.80 | 0.825 |
| Change with the pass | MBPP easy | −0.82 | −0.44 | −0.38 | 0.802 |

C2 against the two other bases, final score (70 splits, smallest possible p = 0.029).

| Stage | C2 | B5 | C2 − B5 | p | C1 | C2 − C1 | p |
|---|---|---|---|---|---|---|---|
| SFT of A10 | 19.76 | 21.05 | −1.29 | 0.029 | 21.35 | −1.60 | 0.086 |
| After the default pass | 15.15 | 22.06 | −6.91 | 0.029 | 17.83 | −2.68 | 0.057 |

Change with the pass on the four bases, in points: the final score lineage by lineage, then the mean change of the
final score and of each subset. The last column is the best checkpoint of the base among the first passes and the
default passes, which is what the script would have packaged.

| Base | Final, lineage by lineage | Final | Arith | GSM8K easy | Python math | MBPP easy | Best checkpoint |
|---|---|---|---|---|---|---|---|
| E2 | +4.78, +2.53, +3.89, +4.48, +6.98 | +4.53 | +28.85 | −1.09 | −9.20 | −0.44 | 26.65 |
| C2 | −5.11, −4.52, −2.54, −6.27 | −4.61 | +6.00 | −13.61 | −10.00 | −0.82 | 20.51 |
| B5 | +0.68, +2.50, +1.87, −1.02 | +1.01 | +17.25 | −10.54 | −3.50 | +0.82 | 23.64 |
| C1 | −2.55, −4.02, −5.92, −1.60 | −3.52 | +9.12 | −7.14 | −16.62 | +0.55 | 22.27 |

## Error analysis

One value per run; after the pass E2 has six, with A15 and A24 on its first checkpoint. The rates come from the
error analysis, whose math completions are regenerated on one GPU.

| Measure | E2 | C2 | B5 | C1 |
|---|---|---|---|---|
| Before the pass: calculator on arithmetic | 8.0%, 9.5%, 8.5%, 4.0%, 6.5% | 1.5%, 2.0%, 1.0%, 1.0% | 2.0%, 0.5%, 0.0%, 2.5% | 19.0%, 9.0%, 11.0%, 12.0% |
| Before the pass: calculator on GSM8K | 7.5%, 9.5%, 10.2%, 10.9%, 11.6% | 8.2%, 8.2%, 10.2%, 8.2% | 6.1%, 6.8%, 8.8%, 6.1% | 6.1%, 6.8%, 5.4%, 6.8% |
| After the pass: calculator on arithmetic | 93.0%, 92.5%, 81.5%, 76.5%, 81.5%, 85.0% | 49.5%, 51.5%, 47.5%, 40.0% | 70.5%, 71.5%, 63.0%, 66.5% | 73.5%, 86.0%, 80.5%, 78.5% |
| After the pass: right answers among the calculator calls on arithmetic | 43.0%, 48.6%, 32.5%, 38.6%, 42.9%, 40.6% | 15.2%, 13.6%, 22.1%, 15.0% | 34.0%, 30.8%, 33.3%, 28.6% | 22.4%, 18.0%, 13.7%, 17.2% |
| After the pass: arithmetic answers that loop | 6.0%, 9.0%, 19.5%, 18.0%, 13.0%, 18.5% | 37.0%, 37.5%, 33.5%, 44.5% | 13.0%, 11.5%, 21.0%, 8.5% | 18.5%, 14.0%, 26.5%, 16.5% |
| After the pass: calculator on GSM8K | 96.6%, 95.2%, 96.6%, 96.6%, 97.3%, 98.6% | 91.8%, 95.9%, 97.3%, 95.2% | 95.2%, 96.6%, 98.0%, 97.3% | 97.3%, 98.0%, 97.3%, 97.3% |
| After the pass: right answers among the calculator calls on GSM8K | 14.8%, 15.7%, 16.9%, 22.5%, 14.7%, 17.9% | 11.1%, 14.9%, 15.4%, 12.9% | 16.4%, 16.2%, 20.1%, 15.4% | 18.9%, 14.6%, 12.6%, 20.3% |

## Losses

The pretraining losses are on the same validation documents, and the SFT losses on the same held-out rows. The
value of E2 at the end of pretraining is the one in its checkpoint (`LOG.md` gives it as 1.007).

| Measure | E2 | C2 |
|---|---|---|
| Pretraining validation bpb at the end | 1.0066 | 1.0065 |
| SFT held-out bpb before the SFT of A10 | 1.0620 | 1.0673 |
| SFT held-out bpb after the SFT of A10 | 0.2339 to 0.2343 | 0.2346 to 0.2347 |
| Held-out bpb of the pass mixture after the pass | 0.2576 to 0.2711 (A26, A28, A30) | 0.2582 to 0.2590 |

## Findings

1. **The script does what the submission needs** (question 1). It rebuilt the data, the tokenizer, the base model and
   eight checkpoints from an empty folder, and packaged one within budget with no data warning.
2. **On the new d12 the pass lowers the score in all four lineages** (question 2): −5.11, −4.52, −2.54 and
   −6.27 points, −4.61 on average. On E2 it raises it in all five (+4.53 on average). The difference between the two
   bases is −9.14 points (p = 0.008). With four pairs the sign-flip test on C2 alone cannot give less than
   p = 0.125.
3. **After the SFT of A10 the two d12 have the same score and different strengths** (question 3). The final score is
   19.76 against 19.40 (p = 0.675). The new base solves 27.4% of GSM8K against 18.0% (+9.42, p = 0.008)
   and 46.4% of python_math against 52.4% (−6.02, p = 0.016).
4. **After the pass they are 8.78 points apart:** 15.15 against 23.93 (p = 0.008). Every run on C2 (13.98 to
   16.76) is below every checkpoint of E2 (21.62 to 26.65). Within a base, the standard deviation over the lineages
   is 1.22 on C2 and 2.30 on E2.
5. **On C2 the pass teaches the calculator half as well and costs GSM8K.** After it, the model calls the calculator on
   40.0% to 51.5% of arithmetic questions (76.5% to 93.0% on E2), the answer is right in 13.6% to 22.1% of the
   calls (32.5% to 48.6% on E2), and 33.5% to 44.5% of the arithmetic answers loop (6.0% to 19.5% on E2).
   Arithmetic reaches 9.6% instead of 34.5%. On GSM8K the pass moves the model from written solutions (calculator
   on 8.2% to 10.2% of problems) to calculator solutions (91.8% to 97.3%), which are right in 11.1% to 15.4% of
   the calls: accuracy falls from 27.4% to 13.8%. The pass does the same on E2, where there was less to lose
   (18.0% to 16.9%).
6. **Among the four bases, E2 is the exception.** After the SFT of A10 it has the lowest GSM8K accuracy (18.0%,
   against 27.4% on C2, 26.5% on B5 and 23.5% on C1), and it is the only base on which the pass clearly raises the
   score (+4.53, against −4.61, +1.01 and −3.52). The recipe was tuned on E2 in rounds 1 to 6.
7. **The noise of a pretraining run is larger than the noise that the earlier tests measured.** Those tests compare
   lineages on two base checkpoints, so their p-values count the noise of the SFT runs only. Two runs of one
   pretraining recipe now differ as much as the bases that were compared:
   - *Math and code in pretraining (B5).* B5 solved more GSM8K than E2 before the pass (26.5% against 18.0%,
     p = 0.016), which was read as an effect of the mixture. C2 has no math in pretraining and solves 27.4%
     (p = 0.66 against B5).
   - *Model size (C1).* After the pass every d14 run was below every checkpoint of E2 (p = 0.008). The second d12 is
     below the d14 (15.15 against 17.83, p = 0.057).
8. **The SFT of A10 is the part of the recipe that holds on every base.** Its mean is 19.40, 19.76, 21.05 and
   21.35 on the four bases, and its 17 runs span 17.65 to 22.27. The baseline SFT scores 7.52 on E2. The d14 is
   1.80 points above the nine runs of the two d12 on FineWeb (p = 0.041), with one d14 against two d12.
9. **The losses do not tell the two d12 apart.** They end pretraining at 1.0065 and 1.0066 bpb, and the SFT of A10
   at 0.2346 to 0.2347 and 0.2339 to 0.2343.
10. **Choosing the checkpoint inside the script was worth it.** On C2 the script packaged a checkpoint from before
    the pass (20.51). Had it always applied the pass, as the recipe stood before C1, it would have packaged a
    checkpoint of 13.98 to 16.76.

## Limits

- **Two pretraining runs of the d12 on FineWeb.** They show that two runs can differ this much. They do not say how
  often the pass helps: one base of two, or one of four if B5 and C1 are counted.
- **Each of the other two bases is still a single run.** Nothing here ranks FineWeb alone against the mixture, or
  the d12 against the d14.
- **The score of the selected checkpoint is optimistic.** It is the best of eight on the 638 validation problems.
  The mean of the four first passes on C2 is 19.76.
- **Nineteen tests without correction** in the two tables above.

## What this changes

- **By the rule set before the run, the script is ready:** (1) holds.
- **The score to expect from the final run is not the 23.93 of E2.** The script pretrains its own d12. On the two
  we have, its outcome is 20.51 (C2) or 26.65 (the best checkpoint of E2). The graders run the script again, so
  the report has to give this spread and not one number.
- **Two earlier decisions rested on the gain of the pass on E2** and are open again: FineWeb alone for the pretraining
  data (round 6), and the d12 for the model size (C1). Before the pass both alternatives were ahead of E2
  (21.05 and 21.35 against 19.40), and C2 is not (19.76).
- **Not decided.** [`PLAN.md`](../PLAN.md) lists the options. One of them uses the compute that the recipe leaves
  unused: pretrain two d12 in the script and choose among sixteen checkpoints. The script would train
  94.7% of B in all, so it stays inside B even if every stage it runs is counted.
