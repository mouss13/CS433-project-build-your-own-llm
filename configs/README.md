# Configs

The configs that our runner [`runs/experiment.sh`](../runs/experiment.sh) reads are in bold. The others come from
the starter kit or from our earlier rounds.

## `data/`: which data sources to build (README §5.1)

| File | What it is |
|---|---|
| **[`experiment.json`](data/experiment.json)** | The data of our runner: the pretraining sources (FineWeb, FineMath, CodeParrot) and the SFT sources, including the three selections of [`my_filters.py`](../my_filters.py) (`metamathqa_fwd`, `gsm8k_short`, `tinygsm_one`). |
| **[`experiment_fingerprints.json`](data/experiment_fingerprints.json)** | The fingerprints and counts of our builds of these sources. [`scripts/check_data.py`](../scripts/check_data.py) checks every new build against it. |
| **[`experiment_card.json`](data/experiment_card.json)** | The notes of the data card: how the submitted model used each source (`make_submission --data-card`). |
| [`team.json`](data/team.json) | The sources of the exploration rounds (A, B and C in [`experiments/`](../experiments/README.md)). |
| [`baseline.json`](data/baseline.json), [`example_math_code.json`](data/example_math_code.json), [`smoke.json`](data/smoke.json) | The starter kit's examples. |

## `mixtures/`: the share of each source in pretraining (README §5.3)

| File | Mixture | Used by |
|---|---|---|
| **[`web_math_code.json`](mixtures/web_math_code.json)** | 50% FineWeb, 30% FineMath, 20% CodeParrot | our runner (and B4, B5, B6) |
| [`web_math.json`](mixtures/web_math.json) | 70% FineWeb, 30% FineMath | B2 |
| [`web_code.json`](mixtures/web_code.json) | 80% FineWeb, 20% CodeParrot | B3 |
| [`web6.json`](mixtures/web6.json) | FineWeb alone, from a 6-file build, so that a longer run does not repeat data | C1, C5 |
| [`baseline.json`](mixtures/baseline.json) | FineWeb alone (starter kit) | the baseline, B1 |
| [`example_math_code.json`](mixtures/example_math_code.json) | the starter kit's example | – |

## `plans/`

[`example.json`](plans/example.json): the starter kit's example for `scripts/plan_budget.py`.
