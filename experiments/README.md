# Experiments: every run and its result

Everything we trained and evaluated, from the first baseline (22 Nov) to the last run (12 Dec): 582 evaluated
runs and 4.055e19 FLOPs of exploration (13.5 times B). Start with this page, then go to the folder of the
question you want to look at.

- [`PLAN.md`](PLAN.md) holds the question of every round and the rule of its decision, written **before** the runs.
- [`LOG.md`](LOG.md) has one row per run, with its scores and its FLOPs.
- Each folder below holds one round. Its `README.md` states the question, the setup, the answer and the files.

## The rounds, in order

Scores are the final score of the validation suite in %: the mean of the four subsets (arithmetic, gsm8k_easy,
python_math, mbpp_easy).

| Folder | Date | Question | Answer |
|---|---|---|---|
| [`E0_baseline_local/`](E0_baseline_local/) | 22 Nov | Does the baseline of the starter kit reproduce on a local GPU? | Yes: 5.35 (the starter kit reports 8.87 and 5.95). |
| [`E1_cluster_setup/`](E1_cluster_setup/) | 27 Nov | Setup of the cluster: data, tokenizer, speed. | 157K tokens/s on one L40S. |
| [`E2_cluster_baseline/`](E2_cluster_baseline/) | 28 Nov | The baseline on the cluster. | 7.52. Its base model is the start of every `A` run. |
| [`A_sft_sweep/`](A_sft_sweep/) | 28–29 Nov | Which SFT data? | No general chat and every math and code source: 21.87 (A10). A second short pass on calculator problems: 26.26 (A15). Five repeats of one command have a standard deviation of 1.5 to 2.2 points. |
| [`A9_rl_test/`](A9_rl_test/), [`A17_rl_on_A10/`](A17_rl_on_A10/) | 28 Nov | Does the fixed RL stage help? | No: 15.49 after RL against 16.78 before (A9), 21.18 against 21.87 (A17). |
| [`B_pretrain_mixtures/`](B_pretrain_mixtures/) | 28–29 Nov | Which pretraining data? | On small d8 models, 50% web, 30% math, 20% code is best (B4). On the d12 (B5), the first SFT pass averages 21.05 against 19.40 on web text alone. |
| [`C1_d14_candidate/`](C1_d14_candidate/) | 29 Nov | Does a larger model (d14, 74.9% of B) score higher? | No: 6.10 points below the d12 after the second pass. |
| [`C2_rehearsal/`](C2_rehearsal/), [`C3_rehearsal2/`](C3_rehearsal2/) | 29 Nov | Does `runs/experiment.sh` run end to end? How far apart are two pretraining runs of one command? | Yes. Several points apart after the second pass, so the runner pretrains two models and keeps the best checkpoint. |
| [`B6_C5_round7/`](B6_C5_round7/) | 30 Nov–1 Dec | Does the mixture stay ahead on a second pretraining run? Is the second pass steadier at a lower learning rate? | Yes to both: the runner takes the mixture and the second pass at half the learning rate. |
| [`F1_final_run/`](F1_final_run/) | 1–2 Dec | First run of the final script from scratch. | Not submitted: one CodeParrot document of 470,278 differs from our earlier build (see "Data fingerprints" in the main README). |
| [`F3_final_run2/`](F3_final_run2/) | 2 Dec | Second run, with a check of the built data. | Submitted on 2 Dec: package 27.37. |
| [`G1_local_sft/`](G1_local_sft/) | 5–8 Dec | SFT data, on one local GPU. | MetaMathQA without its backward questions, and more GSM8K in the second pass: 22.4 to 30.4 on a local d12. |
| [`F3_F4_round8/`](F3_F4_round8/) | 8 Dec | Do the settings of G1 hold on the cluster's models? | Yes: +2.40 and +2.89 points; most of it comes from the MetaMathQA filter. |
| [`F5_final_run3/`](F5_final_run3/) | 8 Dec | The final script with the settings of round 8. | Submitted on 8 Dec: package 27.78. |
| [`F3_F6_round9/`](F3_F6_round9/) | 8 Dec | A second pass on short solutions only (one or two calculator calls)? | Yes: `s` +2.37 (p < 0.001) and `st` +1.31 (p = 0.012) over the pass of round 8. |
| [`F7_final_run4/`](F7_final_run4/) | 9 Dec | The final script with the passes `s` and `st`. | **The submission:** package 35.31. Also holds its data card and data manifest. |
| [`F3_F6_round10/`](F3_F6_round10/) | 9 Dec | More one-call problems in the second pass? | No: level at 58%, lower at 83% and 100%. |
| [`F3_F8_round11/`](F3_F8_round11/) | 10–11 Dec | Averaging the weights of the second-pass checkpoints? A longer d12 or a d14 at 74.9% of B? | Averages: +2.23 above the mean of their components. Larger pretraining: no. |
| [`F9_final_run5/`](F9_final_run5/) | 12 Dec | The final script with the weight averages. | 34.38, under 35.31: the submission stays. |

## How the folders are named

- The letter is the phase: **E** setup and baseline, **A** SFT data, **B** pretraining data, **C** larger models
  and rehearsals of the runner, **F** final runs and the rounds tested on their models, **G** runs on a local GPU.
- A final run pretrains two models, so F1 and F2 come from the first final run, F3 and F4 from the second, and so
  on up to F9 and F10. `F3_F6_round9` is round 9, run on the models F3 to F6.

## The files of a run

| File | What it holds |
|---|---|
| `<run>.json` | The official evaluation (`scripts/evaluate.py --output`): the score of each subset and the compute ledger. |
| `<run>.analysis.txt`, `.analysis.json` | The error analysis ([`analysis/error_analysis.py`](../analysis/error_analysis.py)): calculator use, loops, invalid Python, … |
| `<run>.sft.txt`, `.pretrain.txt` | The settings and the key lines of the training log. |
| `selection.json` | For a final run: the score of every checkpoint and the one the runner chose. |
| `package/` | For a final run: the data card, the data manifest and `submission.json` of its package. |

One table of a folder: `python -m analysis.summarize_results experiments/<folder>`. The numbers, tables and figures
of the report: `python report/make_assets.py`.
