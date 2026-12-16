# Running on the SCITAS Kuma cluster

Access was opened to the course on 27 Nov 2026. Everything below was checked on that day.

## Access and limits

- **Login:** `ssh <gaspar>@kuma.hpc.epfl.ch`, from the EPFL network or through the VPN.
- **Job options:** `--account=cs-433 --qos=academic`, plus a partition. There is no default partition.
- **GPUs:** partition `l40s` (NVIDIA L40S, 48 GB, 8 per node). The `h100` partition refuses the academic QOS.
  `mig12gb` and `mig24gb` are small slices of an H100, good for debugging.
- **Per-student limits:** 4 GPUs at once, 8 CPU cores per L40S, 5.9 GB of RAM per core, 1 day per job. The default
  time limit is 5 minutes, so always set `--time`.
  The QOS lists 4 GPUs per student, but on 29 Nov two 4-GPU jobs of one student ran at the same time (round 5).
- **Cost:** `sbatch` reports CHF 0.00 for jobs on the course account.
- **Internet:** the compute nodes can reach Hugging Face, PyPI and GitHub, so data builds run inside jobs.

## Storage

| Path | Use | Notes |
|---|---|---|
| `/work/cs-433/team_oghali/` | Team folder: `nanochat/` (data, tokenizer, checkpoints), `logs/`, `results/` | `/work/cs-433` is 1 TB shared by the whole course, so keep it lean |
| `/scratch/<gaspar>/` | Raw downloads, package caches | Private. Files older than 30 days are deleted |
| `/home/<gaspar>/` | The repository clone and its `.venv` | |

`NANOCHAT_BASE_DIR` is `/work/cs-433/team_oghali/nanochat`. Its `raw/` folder is a link to the scratch disk.

## Measured speed (d12 baseline, one L40S, device batch 32)

- 157K tokens/s, 3.33 s per step of 524,288 tokens, 15.9 GB of GPU memory.
- That is 0.71 of the README's A100 and 5.3 times the RTX 3060 Ti used for E0.
- The baseline pretraining (2,520 steps) takes about 2.3 hours on one GPU.

## How to run

All jobs go through [`run.sbatch`](run.sbatch), a wrapper that sets the environment and runs the command it is given.
Submit from the repository root:

```bash
sbatch -J baseline slurm/run.sbatch bash runs/baseline.sh                                   # 1 GPU
sbatch -J baseline --gres=gpu:4 --cpus-per-task=32 slurm/run.sbatch bash runs/baseline.sh   # 4 GPUs
bash slurm/stage1.sh                                                                        # baseline, then the SFT sweep
squeue -u $USER                                                                             # what is queued or running
tail -f /work/cs-433/team_oghali/logs/<name>-<jobid>.out                                    # follow a job
scancel <jobid>                                                                             # stop a job
```

[`setup.sbatch`](setup.sbatch) is the one-off job that built the data, the tokenizer and the RL problems (40 minutes).

## The files

| File | What it does | Results |
|---|---|---|
| [`run.sbatch`](run.sbatch) | The wrapper of every job: sets the environment, then runs the command it is given. | – |
| [`rehearsal.sh`](rehearsal.sh) | Runs [`runs/experiment.sh`](../runs/experiment.sh) from scratch on an empty folder: the rehearsals and every final run. | `C2`, `C3`, `F1`, `F3`, `F5`, `F7`, `F9` |
| [`setup.sbatch`](setup.sbatch) | The first job: data, tokenizer, RL problems and a speed test. | [`E1_cluster_setup/`](../experiments/E1_cluster_setup/) |
| [`stage1.sh`](stage1.sh) | The baseline, then the first SFT sweep (A1 to A8). | `E2`, [`A_sft_sweep/`](../experiments/A_sft_sweep/) |
| [`round3.sh`](round3.sh) to [`round6.sh`](round6.sh) | Rounds 3 to 6: SFT variants, RL, pretraining mixtures, repeats. | [`A_sft_sweep/`](../experiments/A_sft_sweep/), [`A17_rl_on_A10/`](../experiments/A17_rl_on_A10/), [`B_pretrain_mixtures/`](../experiments/B_pretrain_mixtures/) |
| [`c1.sh`](c1.sh) | The d14 candidate. | [`C1_d14_candidate/`](../experiments/C1_d14_candidate/) |
| [`round7.sh`](round7.sh) | Round 7. | [`B6_C5_round7/`](../experiments/B6_C5_round7/) |
| [`paired.sh`](paired.sh) | Round 8. | [`F3_F4_round8/`](../experiments/F3_F4_round8/) |
| [`short.sh`](short.sh) | Rounds 9 and 10. | [`F3_F6_round9/`](../experiments/F3_F6_round9/), [`F3_F6_round10/`](../experiments/F3_F6_round10/) |
| [`round11.sh`](round11.sh) | Round 11. | [`F3_F8_round11/`](../experiments/F3_F8_round11/) |

The folders of the results are described in [`experiments/README.md`](../experiments/README.md).

## First-time setup of a clone

```bash
export UV_CACHE_DIR=/scratch/$USER/uv-cache UV_LINK_MODE=copy
uv sync --extra gpu
```
