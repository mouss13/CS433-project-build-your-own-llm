# E1: cluster setup and speed test (27 Nov 2026)

One job on Kuma (1 L40S, 8 cores, 40 minutes): [`slurm/setup.sbatch`](../../slurm/setup.sbatch).

| Stage | Time |
|---|---|
| Data build, every source of `configs/data/team.json` | 34 min |
| Tokenizer | 1 min |
| RL problems | 1 min |
| Speed test: d12 baseline settings, 40 steps | 4 min |

## Speed test

- 157K tokens/s on one L40S, 3.33 s per step of 524,288 tokens, 15.9 GB of GPU memory at device batch 32.
- That is 0.71 of the README's A100 (99 min for 2,520 steps) and 5.3 times the RTX 3060 Ti of E0.
- The 40 steps cost 1.623e16 FLOPs (0.5% of B). The checkpoint was deleted: this is exploration compute only.

## Same data as E0

- The tokenizer files are byte-identical to the ones trained locally for E0 (same MD5 sums).
- Every source built in both places has the same fingerprint. The full list is in [`data_builds.txt`](data_builds.txt).

## Sources new in this build

| Source | Kept for training | Duplicates removed | Removed by decontamination |
|---|---|---|---|
| `finemath` (5 shards) | 521,398 documents | 0 | 2 |
| `codeparrot` (4 shards) | 191,265 documents | 1,485 | 0 |

Disk use: 12 GB in the team folder, and 11 GB of raw downloads on the scratch disk.
