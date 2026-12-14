# Run scripts

**To rebuild our submission you need one script: [`experiment.sh`](experiment.sh).** Run it from the repository
root:

```bash
NPROC=4 bash runs/experiment.sh              # 4 GPUs (NPROC=1, the default, for one)
BASES=1 LINEAGES=1 bash runs/experiment.sh   # a smaller run: one pretrained model and one SFT lineage
```

Its header explains every step and every choice. It must stay byte for byte the copy in the package of the
submission, so we do not edit it.

| Script | What it does |
|---|---|
| [`experiment.sh`](experiment.sh) | **Our runner.** Rebuilds the submitted model from scratch: data, tokenizer, two pretraining runs, four SFT lineages on each, evaluation, selection of the best checkpoint, packaging. |
| [`baseline.sh`](baseline.sh) | The baseline of the starter kit. |
| [`smoke_cpu.sh`](smoke_cpu.sh) | The starter kit's test of the whole pipeline on a tiny model, on CPU or GPU, in about 10 minutes. Run it first after an install. |

## Scripts of the past rounds

They are kept unchanged so that every number of the report can be reproduced from this commit. Each one says at
its top how to run it and what it needs (built data, base checkpoints). The results are in the folder of the
round in [`experiments/`](../experiments/README.md).

| Script | What it does | Results |
|---|---|---|
| [`sft_sweep.sh`](sft_sweep.sh) | SFT mixture variants on one base model (A1 to A40) | [`A_sft_sweep/`](../experiments/A_sft_sweep/) |
| [`rl_test.sh`](rl_test.sh) | The fixed RL stage on one SFT checkpoint | [`A9_rl_test/`](../experiments/A9_rl_test/), [`A17_rl_on_A10/`](../experiments/A17_rl_on_A10/) |
| [`eval_checkpoints.sh`](eval_checkpoints.sh) | Evaluates several saved steps of one training run | [`A9_rl_test/`](../experiments/A9_rl_test/) |
| [`proxy_pretrain.sh`](proxy_pretrain.sh) | Pretraining mixtures on small d8 models (B1 to B4) | [`B_pretrain_mixtures/`](../experiments/B_pretrain_mixtures/) |
| [`confirm_mixture.sh`](confirm_mixture.sh) | One pretraining mixture on the d12 of the baseline (B5, B6) | [`B_pretrain_mixtures/`](../experiments/B_pretrain_mixtures/), [`B6_C5_round7/`](../experiments/B6_C5_round7/) |
| [`candidate.sh`](candidate.sh) | A larger model (C1, C5: a d14) | [`C1_d14_candidate/`](../experiments/C1_d14_candidate/), [`B6_C5_round7/`](../experiments/B6_C5_round7/) |
| [`pass_variants.sh`](pass_variants.sh) | Variants of the second SFT pass on first-pass checkpoints (round 7) | [`B6_C5_round7/`](../experiments/B6_C5_round7/) |
| [`paired_sft.sh`](paired_sft.sh) | New against old SFT settings on the same base models (round 8) | [`F3_F4_round8/`](../experiments/F3_F4_round8/) |
| [`short_sft.sh`](short_sft.sh) | Second passes on short solutions (rounds 9 and 10) | [`F3_F6_round9/`](../experiments/F3_F6_round9/), [`F3_F6_round10/`](../experiments/F3_F6_round10/) |
| [`round11.sh`](round11.sh) | Weight averages; a longer d12 and a d14 (round 11) | [`F3_F8_round11/`](../experiments/F3_F8_round11/) |

On the cluster, these scripts were submitted by the jobs of [`slurm/`](../slurm/README.md).
