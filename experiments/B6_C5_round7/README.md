# Round 7: the pretraining recipe and the second pass (30 Nov and 1 Dec 2026)

- **Questions**, with their runs, measures and rules set in [`PLAN.md`](../PLAN.md) before any job: (1) do the two
  alternatives to the d12 on FineWeb, each seen once, stay ahead on a second pretraining run? (2) Does the second SFT
  pass help on every pretraining run when its learning rate is lower? The unit of both rules is the pretraining run.
- **Runs of question 1:** B6 is a second d12 pretrained on the mixture of B5 (web 50%, math 30%, code 20%), and C5 a
  second d14 pretrained on FineWeb, with the commands of B5 and C1. Each is followed by four lineages: the SFT of A10,
  then the default pass.
- **Runs of question 2** ([`runs/pass_variants.sh`](../../runs/pass_variants.sh)): three variants of the second pass on
  every first-pass checkpoint we had, 87 runs on 7 pretraining runs. The default pass is
  `gsm8k:4,mbpp:8,tinygsm:1` (21 steps) at `--init-lr-frac=0.8`. `lr02` and `lr04` run it at 0.2 and 0.4, and
  `long_lr02` runs twice the steps at 0.2. C1 has no variant: its first passes were deleted before the round.
- **Cost:** 5.330e+18 FLOPs of exploration compute: 1.420e+18 for B6, 2.831e+18 for C5 and
  1.078e+18 for the variants (8.520e+15 for 21 steps and 1.704e+16 for 42 steps on a d12).
- **Jobs** ([`slurm/round7.sh`](../../slurm/round7.sh), `jobs.txt`): the first submission (30 Nov) stopped on the disk
  quota of the course folder after the two pretraining runs (40.5 and 88.9 minutes on 4 L40S) and the variants on C3
  and C4. The rerun (1 Dec) did the rest: 1 h 20 min for the variants on C2, E2 and B5, 54 min for the
  lineages and variants of B6, 1 h 09 min for those of C5. No error line in the three logs.
- **Files here:** `B6-d12_web_math_code_r2.pretrain.txt` and `C5-d14_web_r2.pretrain.txt` keep the settings, the
  validation lines and a few training steps of the pretraining logs. `B6-<variant>.*` and `C5-<variant>.*` are the
  lineages, named as in [`../B_pretrain_mixtures/`](../B_pretrain_mixtures/). `variants/<run>-<lineage>_<variant>.*`
  are the runs of question 2: the lineage is the name of the first pass in its own folder (`A10` to `A29` on E2, B5,
  B6 and C5, `sft1` to `sft4` on C2, C3 and C4). For each run, `.json` is the official evaluation,
  `.analysis.{json,txt}` the error analysis and `.sft.txt` the settings, the validation lines and the first and last
  step of the SFT log.
- **Both measures and both rules:** `python -m analysis.round7` ([`analysis/round7.py`](../../analysis/round7.py)).
  The change with one variant on one pretraining run, subset by subset:

  ```bash
  R=experiments/B6_C5_round7; C=experiments/C3_rehearsal2
  python -m analysis.compare_paired --reference $C/C3-sft{1,2,3,4}.json --variant $R/variants/C3-sft{1,2,3,4}_lr04.json
  ```

## Question 1: the pretraining recipe

| Run | Recipe | First passes | Mean | SD | Best checkpoint (first and default passes) |
|---|---|---|---|---|---|
| E2 | d12 on FineWeb | 21.87 19.09 19.30 17.65 19.10 | 19.40 | 1.53 | 27.04 |
| C2 | d12 on FineWeb | 20.51 18.98 19.29 20.25 | 19.76 | 0.74 | 20.51 |
| C3 | d12 on FineWeb | 18.69 18.59 19.57 18.95 | 18.95 | 0.44 | 19.57 |
| C4 | d12 on FineWeb | 17.86 18.90 19.79 17.98 | 18.63 | 0.90 | 19.79 |
| B5 | d12 on the mixture of B5 | 21.51 21.14 20.79 20.76 | 21.05 | 0.35 | 23.64 |
| B6 | d12 on the mixture of B5 | 19.89 22.25 20.58 20.88 | 20.90 | 0.99 | 23.83 |
| C1 | d14 on FineWeb | 21.88 21.89 22.27 19.38 | 21.35 | 1.33 | 22.27 |
| C5 | d14 on FineWeb | 19.99 20.88 20.32 19.36 | 20.14 | 0.64 | 21.53 |

The bar is 19.76, the highest mean of the four d12 on FineWeb. Both second runs are above the bar, so both recipes qualify. Among the first passes and the default passes, the script of the mixture would package 23.83 (the higher of 23.64 on B5 and 23.83 on B6) and the script of the d14 21.90 (the mean of 22.27 on C1 and 21.53 on C5). The d14 is not 1 point higher, so the final script pretrains the d12 on the mixture of B5.

Two runs of the mixture above four runs on FineWeb is the strongest result that six runs can give (one-sided
p = 1/15), and the rule was written after the first run of each alternative had been seen. We read it as: the mixture
is not worse than FineWeb alone after the first pass, and probably a little better: the two runs of the mixture
average 20.98 and the four on FineWeb 19.18.

## Question 2: the second pass

Mean change of the final score against the first pass, over the lineages of each pretraining run. In brackets, the
number of lineages where the variant scores above its first pass.

| Run | Recipe | Default pass | `lr02` | `lr04` | `long_lr02` |
|---|---|---|---|---|---|
| E2 | d12 on FineWeb | +4.53 | +2.80 (5/5) | +3.19 (4/5) | +3.55 (5/5) |
| C2 | d12 on FineWeb | −4.61 | +0.72 (4/4) | +1.96 (4/4) | +2.40 (4/4) |
| C3 | d12 on FineWeb | −3.88 | +2.13 (4/4) | +4.34 (4/4) | +4.22 (4/4) |
| C4 | d12 on FineWeb | −5.54 | +2.21 (4/4) | +1.58 (3/4) | +4.00 (4/4) |
| B5 | d12 on the mixture of B5 | +1.01 | +1.37 (4/4) | +3.39 (4/4) | +2.46 (4/4) |
| B6 | d12 on the mixture of B5 | +0.45 | +1.87 (4/4) | +2.37 (3/4) | +2.43 (3/4) |
| C5 | d14 on FineWeb | −0.17 | +1.11 (3/4) | +1.27 (3/4) | +1.05 (4/4) |
| C1 | d14 on FineWeb | −3.52 | not run | not run | not run |

Every variant raises the mean score on every pretraining run. The default pass raises the mean on E2, B5 and B6 and lowers it on C2, C3, C4, C1 and C5.

Rule, on B5 and B6: all three variants are positive on both, and `lr04` has the highest mean
(+2.88, against +2.44 for `long_lr02` and +1.62 for `lr02`), so the
final script runs `lr04` next to the default pass on every lineage. On the four d12 on FineWeb the order of the two
is the other way (+3.54 for `long_lr02`, +2.77 for `lr04`), so the round does not
separate them.

Means over the lineages of each run, in %. The last column is the share of arithmetic answers that loop.

| Run | Pass | Arith | GSM8K | PyMath | MBPP | Final | Arithmetic loops |
|---|---|---|---|---|---|---|---|
| E2 | first pass | 5.7 | 18.0 | 52.4 | 1.5 | 19.40 | 14.2 |
| E2 | default pass | 34.5 | 16.9 | 43.2 | 1.1 | 23.93 | 15.3 |
| E2 | `lr02` | 14.8 | 18.9 | 51.8 | 3.3 | 22.20 | 10.4 |
| E2 | `lr04` | 18.8 | 17.7 | 52.1 | 1.8 | 22.59 | 7.6 |
| E2 | `long_lr02` | 15.8 | 20.5 | 53.9 | 1.5 | 22.95 | 9.7 |
| C2 | first pass | 3.6 | 27.4 | 46.4 | 1.6 | 19.76 | 9.0 |
| C2 | default pass | 9.6 | 13.8 | 36.4 | 0.8 | 15.15 | 38.1 |
| C2 | `lr02` | 12.9 | 19.9 | 45.0 | 4.1 | 20.47 | 6.1 |
| C2 | `lr04` | 21.2 | 16.7 | 46.5 | 2.5 | 21.72 | 9.0 |
| C2 | `long_lr02` | 17.1 | 21.6 | 48.0 | 1.9 | 22.16 | 5.6 |
| C3 | first pass | 3.5 | 22.4 | 48.8 | 1.1 | 18.95 | 19.8 |
| C3 | default pass | 14.8 | 14.1 | 30.9 | 0.5 | 15.07 | 52.1 |
| C3 | `lr02` | 13.0 | 20.4 | 49.2 | 1.6 | 21.08 | 11.4 |
| C3 | `lr04` | 22.8 | 19.2 | 49.2 | 1.9 | 23.29 | 6.0 |
| C3 | `long_lr02` | 18.2 | 21.6 | 51.8 | 1.1 | 23.17 | 11.8 |
| C4 | first pass | 5.6 | 22.3 | 45.2 | 1.4 | 18.63 | 22.0 |
| C4 | default pass | 13.4 | 10.0 | 28.1 | 0.8 | 13.09 | 44.1 |
| C4 | `lr02` | 15.2 | 19.6 | 46.4 | 2.2 | 20.85 | 12.4 |
| C4 | `lr04` | 16.4 | 16.0 | 45.8 | 2.7 | 20.21 | 8.8 |
| C4 | `long_lr02` | 21.4 | 19.9 | 46.5 | 2.7 | 22.63 | 9.4 |
| B5 | first pass | 5.1 | 26.5 | 49.2 | 3.3 | 21.05 | 14.2 |
| B5 | default pass | 22.4 | 16.0 | 45.8 | 4.1 | 22.06 | 13.5 |
| B5 | `lr02` | 12.1 | 20.6 | 53.1 | 3.8 | 22.42 | 5.1 |
| B5 | `lr04` | 18.2 | 21.3 | 53.9 | 4.4 | 24.44 | 4.8 |
| B5 | `long_lr02` | 17.4 | 20.6 | 52.5 | 3.6 | 23.51 | 4.5 |
| B6 | first pass | 3.9 | 24.8 | 51.9 | 3.0 | 20.90 | 16.9 |
| B6 | default pass | 20.2 | 18.4 | 44.9 | 1.9 | 21.35 | 9.0 |
| B6 | `lr02` | 10.2 | 25.7 | 53.5 | 1.6 | 22.77 | 12.8 |
| B6 | `lr04` | 13.1 | 23.8 | 53.1 | 3.0 | 23.27 | 7.4 |
| B6 | `long_lr02` | 13.1 | 24.7 | 52.2 | 3.3 | 23.33 | 7.4 |
| C5 | first pass | 2.5 | 22.4 | 53.1 | 2.5 | 20.14 | 10.9 |
| C5 | default pass | 13.9 | 18.4 | 46.2 | 1.4 | 19.97 | 11.0 |
| C5 | `lr02` | 4.5 | 21.6 | 55.9 | 3.0 | 21.25 | 13.0 |
| C5 | `lr04` | 6.8 | 20.9 | 55.5 | 2.5 | 21.41 | 15.5 |
| C5 | `long_lr02` | 9.2 | 20.6 | 53.0 | 1.9 | 21.19 | 6.2 |

On E2, B5 and B6 the default pass gives the highest arithmetic accuracy. On C2, C3 and C4 it makes the model loop on
arithmetic and lose python_math and GSM8K. The variants loop less and keep python_math; GSM8K still falls on most
runs, by less than with the default pass.
