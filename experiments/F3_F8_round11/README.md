# Round 11: weight averages, and the rest of the budget (10–11 Dec 2026)

- **Questions**, set before the runs in [`PLAN.md`](../PLAN.md): (a) does the uniform average of the weights of
  the second-pass checkpoints of one pretrained model (a "model soup") score above the mean of those checkpoints?
  (b) The lineage of the submitted checkpoint uses 36.9% of B. Does one pretraining run at 74.9% of B, a d12
  trained 2.2 times longer (L) or a d14 (W), beat the better of the two d12 of a run of the script?
- **Answers.** (a) **Yes for the average of all eight second-pass checkpoints (`all`)**: above the mean of its
  components on 6 of 6 d12, by 2.23 points on average; the averages of the four `s` (+0.92) and of the four `st`
  (4 of 6) do not qualify. Out of that sample, on L and W, `all` is 1.09 below and level with the mean (+0.02).
  (b) **No.** Both pretrain to a lower validation bpb than the d12 of the script (0.9345 and 0.9279 against 0.980),
  and W has the highest first-pass mean of any pretraining run (25.56), but after the second pass `s` the means are
  29.45 (L) and 27.01 (W), under the bar of 32.17. (c) By (a), `runs/experiment.sh` adds the average `all` of each
  base model to its candidates (commit `39c0b1c`), and runs once from scratch: its package scores 34.38 on one
  GPU, under 35.31, so the submission stays ([`../F9_final_run5/`](../F9_final_run5/)).
- **Setup:** [`slurm/round11.sh`](../../slurm/round11.sh) runs [`runs/round11.sh`](../../runs/round11.sh) at
  commit `fd2a7d3`. `PART=soup`: for each of F3 to F8, [`scripts/soup.py`](../../scripts/soup.py) averages the
  four `s`, the four `st` and all eight second-pass checkpoints (those of [`../F3_F6_round9/`](../F3_F6_round9/) for
  F3 to F6 and of [`../F7_final_run4/`](../F7_final_run4/) for F7 and F8), and each average is evaluated.
  `PART=base`: one pretraining run with the command of the script (mixture `web_math_code`, sequences of 1,024
  tokens) at another depth and length, then four lineages as in the script (the first pass, then `s` and `st`
  from it), then the three averages. The built data and the tokenizer are those of the fourth run of the script.
- **Averages.** The average of a list of checkpoints of one pretrained model is the mean of each weight, in double
  precision, cast back to the type of the checkpoint. Its ledger holds every stage of its components once (the
  pretraining once, every SFT run that went into it), so its C_total counts all the training behind it, and
  averaging adds no FLOPs. `scripts/soup.py` refuses checkpoints of different pretraining runs.
- **Names:** `<model>_soup_<kind>` for F3 to F8 (kind `s`, `st` or `all`); `L` and `W` for the pretraining runs,
  `<L|W>_l<i>` for the first pass of lineage i, `_s` and `_st` for its second passes, `<L|W>_soup_<kind>` for their
  averages. The rows of [`../LOG.md`](../LOG.md) are named `F3-soup_all`, `L-l1`, `L-l1_s`, and so on.
- **Cost:** 5.457e18 FLOPs of exploration: L 2.637e18 (a pretraining of 2.248e18 for 5,540 steps and four lineages
  at 9.737e16) and W 2.819e18 (2.246e18 for 3,759 steps and four lineages at 1.434e17). The 24 averages train
  nothing. An average `all` holds 47.0% of B on a d12 of the script, 87.9% on L and 94.0% on W.
- **Jobs:** the averages of F3 to F8 (job 5265614, 17 min on one L40S, 10 Dec), L (5272725, 6 h 40 min on one
  L40S) and W (5272726, 7 h 03 min on one L40S, 11 Dec), and their error analyses (5265617, 5272727, 5272728).
  L and W were first submitted as 4-GPU jobs (5265615 and 5265616), then cancelled before they started and
  submitted again on one GPU each: the QOS of the course gives a user 4 GPUs at a time, and in this week 1-GPU jobs
  started while 4-GPU jobs waited for hours. NPROC follows the GPUs of the job: the batch of a step is the same,
  with more gradient accumulation. No error line in the logs.
- **Files here:** for each checkpoint, `<name>.json` is the official evaluation and `<name>.analysis.{json,txt}`
  the error analysis; `<name>.soup.txt` is the log of an average (its components and its ledger),
  `<name>.sft.txt` the settings and validation lines of an SFT log, and `L.pretrain.txt` and `W.pretrain.txt`
  excerpts of the pretraining logs (parameters, FLOPs, the validation bpb every 250 steps, one step in 500).
  [`analysis/round11.py`](../../analysis/round11.py) prints every measure below and applies the rules.

## (a) The averages of F3 to F8

Final score of each average, and its difference with the mean of its components. The components are the four
lineages of each model after `s` and after `st`.

| Model | `s`: average (mean of 4) | `st`: average (mean of 4) | `all`: average (mean of 8) | `all` against the best component |
|---|---|---|---|---|
| F3 | 33.05 (+1.67) | 30.97 (+1.51) | **34.32** (+3.90) | +2.10 |
| F4 | 29.87 (+0.48) | 31.30 (+2.76) | 31.47 (+2.51) | −0.36 |
| F5 | 30.04 (+1.03) | 29.76 (+1.42) | 30.49 (+1.82) | +0.31 |
| F6 | 28.43 (+0.59) | 26.59 (−0.47) | 28.68 (+1.22) | −1.09 |
| F7 | 29.34 (+1.11) | 28.00 (−0.60) | 30.40 (+1.98) | −0.69 |
| F8 | 33.77 (+0.65) | 31.12 (+1.54) | 33.29 (+1.95) | −2.06 |
| Above the mean | 6 of 6, +0.92 | 4 of 6, +1.03 | **6 of 6, +2.23** | 2 of 6 |
| Rule (a) | no | no | **qualifies** | |

The average is a steadier checkpoint than a single lineage, not a better one than the best: it beats the best of
its eight components on two models only, and the best single checkpoint of all, F8-sft3_s (35.35, the
submission), stays above every average.

## (b) L and W

Mean of the four lineages (standard deviation over the four in brackets for the first pass and `s`).

| Model | Pretraining | Validation bpb | First pass | `s` | `st` | Best checkpoint | Average `all` |
|---|---|---|---|---|---|---|---|
| L | d12, 5,540 steps, 26 tokens per parameter | 0.9345 | 22.31 (0.38) | 29.45 (0.65) | 30.23 | 31.80 | 28.75 (−1.09) |
| W | d14, 3,759 steps, 12 tokens per parameter | 0.9279 | 25.56 (1.33) | 27.01 (2.08) | 28.78 | 31.05 | 27.91 (+0.02) |
| d12 of the script (6 runs) | d12, 2,520 steps, 12 tokens per parameter | 0.980 (F7, F8) | 19.50 to 22.68 | 27.84 to 33.11 | 27.06 to 29.57 | 35.35 | 28.68 to 34.32 |

- **Better pretraining, not a better score.** Both runs end their pretraining well below the d12 of the script,
  and W is the best model we have after the first pass. The second pass `s` adds +7.1 on L, close to the six d12
  (+7.2 to +13.6), but only +1.4 on W, and its four `s` lineages span 24.62 to 29.63.
- **The second pass brings the calculator back less on W.** After `s`, W calls the calculator on 52.5% to 55.5% of
  the bare arithmetic questions, against 75.5% to 97.0% on the 24 `s` checkpoints of the six d12 and 81.5% to
  89.5% on L, and its arithmetic accuracy is 23.0% on average against 33.6% for L. Its first pass is already
  better at arithmetic (13.4% against 6.4%) and on MBPP. On L the gain of `s` is all in arithmetic (6.4% to 33.6%;
  GSM8K, Python math and MBPP move by at most 2 points).
- **Data.** The plan expected that L would read no source twice. The built FineWeb (the shards of
  `configs/data/experiment.json`, about 1.45B tokens, half of the 2.9B tokens of L) ran out at the last step: the
  epoch counter shows 2 at step 5,539 of 5,540, so L read at most one batch twice.
- **One run per recipe.** A single pretraining run of each recipe cannot separate a recipe from a lucky or unlucky
  run: the six d12 of the script span 27.84 to 33.11 after `s`. The bar of rule (b) asks one point above the mean
  of the better d12 of three runs of the script, and neither L nor W reaches the mean of the six d12 (29.83) after
  `s`.

## (c) The script

The weight average `all` of each base model becomes a candidate of the selection of `runs/experiment.sh` (Step
5b; 26 candidates instead of 24, no new FLOPs). The script runs once from scratch on an empty folder
(`GPUS=1 TIME=12:00:00 DIR=/scratch/$USER/final6 TAG=d12_final OUT=results/final6 SUBMISSION=submission_final6 bash
slurm/rehearsal.sh`, jobs 5276578 to 5276580). Its package replaces the submission only if it scores above 35.31
on one GPU.

**Result (12 Dec):** the run ended cleanly and selected F10-sft3_st, 34.38; its package scores 34.38 on one GPU, so
the submission stays. On its two d12 (F9, F10) the averages score 29.46 and 31.23,
+2.00 and +1.20 against the mean of their components. Its two pretraining runs, on one GPU
like L and W, end at a validation bpb of 0.9694 and 0.9693: the 0.980 of F7 and F8 above was
measured on four GPUs, where the loss at step 0 differs as well. Details in
[`../F9_final_run5/`](../F9_final_run5/).
