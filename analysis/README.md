# Analysis tools

Our tools for reading the results. They are not part of the training pipeline, and none of them trains a model.
Run them from the repository root, as `python -m analysis.<tool> --help`. The top of each file explains what it
measures and gives an example.

| Tool | What it does | Needs a GPU |
|---|---|---|
| [`summarize_results.py`](summarize_results.py) | One row per evaluation result in a folder: the score of each subset, the final score, the FLOPs. | no |
| [`error_analysis.py`](error_analysis.py) | Why a model fails: calculator use, answers copied from the question, loops, truncated answers, invalid Python. It writes the `<run>.analysis.*` files of `experiments/`. | yes, for the math answers |
| [`compare_groups.py`](compare_groups.py) | Compares two groups of runs (for example, the lineages of two pretrained models) with an exact permutation test. | no |
| [`compare_paired.py`](compare_paired.py) | Compares a variant with a reference on the same starting checkpoints, with an exact sign-flip test. | no |
| [`answer_length.py`](answer_length.py) | How long the answers are, and how long the solutions of the SFT sources are (rounds 9 and 10). | no |
| [`round7.py`](round7.py), [`round11.py`](round11.py) | Print the measures of rounds 7 and 11 from `experiments/` and apply the rules that [`PLAN.md`](../experiments/PLAN.md) set for them. | no |
| [`compare_builds.py`](compare_builds.py), [`replay_spill.py`](replay_spill.py) | Find why two builds of one data source differ, and replay the pipeline's temporary file to prove the cause ([`F1_final_run/`](../experiments/F1_final_run/)). | no |

The report's script [`report/make_assets.py`](../report/make_assets.py) uses the two tests of `compare_groups.py`
and `compare_paired.py`.
