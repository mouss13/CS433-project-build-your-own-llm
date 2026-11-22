# E0: the baseline, reproduced on a local GPU (22 Nov 2026)

Settings of `runs/baseline.sh` on one RTX 3060 Ti (8 GB) under WSL. These are the only differences:

- Device batch size 4. The total batch is the same, through gradient accumulation.
- PyTorch SDPA attention instead of Flash Attention 3. With the baseline's full attention, this is the same
  computation.
- Evaluation batch size 64.
- No scoring during SFT (`--val-every=-1`). Every saved SFT checkpoint was scored afterwards with the official
  `scripts/evaluate.py`.

| SFT step | Arith | GSM8K easy | Python math | MBPP easy | Final |
|---|---|---|---|---|---|
| 25 | 3.0 | 2.7 | 1.0 | 0.0 | 1.68 |
| 50 | 4.5 | 6.1 | 11.5 | 0.0 | 5.53 |
| 75 | 1.0 | 4.1 | 18.0 | 1.1 | **6.05** |
| 85 (final) | 0.5 | 2.7 | 16.0 | 2.2 | 5.35 |
| README run | 2.0 | 7.5 | 26.0 | 0.0 | 8.87 |

**Compute:** C_pretrain 1.022e18 (34.08%), C_SFT 3.449e16 (1.15%), C_total 1.057e18 (35.23% of B), identical to the
README.

**Wall clock:**
- Data build: 1 h 28 min.
- Tokenizer: 1 min.
- Pretraining: 12.3 h at 29–31K tokens/s. Best validation bpb 1.015.
- SFT: 23 min. Validation bpb 0.434.
- Evaluation: about 4.5 min per checkpoint.

## Files

- `d12_baseline_sft{25,50,75,85}.json`: official evaluation summaries, with scores and the budget report.
- `d12_baseline_sft85_outputs.jsonl`: per-problem outputs of the official run for the final checkpoint. Math keeps
  only `#### <answer>`; code keeps the extracted program.
- `d12_baseline_sft85_raw_math.jsonl`: the full math completions of the final checkpoint, regenerated with the
  official settings. Their verdicts match the official run on 347/347 problems.
- `error_analysis.txt` and `error_analysis.json`: output of
  `python -m analysis.error_analysis --model sft:d12_baseline:85 --outputs d12_baseline_sft85_outputs.jsonl --raw d12_baseline_sft85_raw_math.jsonl`.
- `sft_token_stats.txt`: token counts of every SFT source, and the shares of the baseline SFT mixture.
- `data_builds.txt`: what the pipeline kept and removed for every source built: duplicates and decontamination.
  This covers the extra SFT sources and the RL problems.
- `progress.log`: the timeline of the run.

A summary page with example answers is shared separately with the team.
