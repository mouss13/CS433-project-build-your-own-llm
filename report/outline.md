# Report outline (4 pages + unlimited appendix)

This file holds the structure, the numbers we already have, and the tables and figures we plan. The text goes into
the course's report template when we start writing.

**Required by the PDF:**
- a compute table: C_pretrain, C_SFT and C_RL with their shares of B, the declared C_data, and the RL math and code
  tokens;
- the ablations and the decision procedure that led to the final setup;
- the total exploration compute;
- the data card;
- a decontamination analysis.

## 1. Introduction (≈ 0.3 page)
- The task: the best math + code score under 3e18 training FLOPs. Models are trained from scratch, and the tokenizer
  and inference are fixed.
- The two levers we study (post-training data, pretraining mixture) and the question asked of each.
- The main result: final score and share of B.

## 2. Setup (≈ 0.4 page)
- The baseline recipe (d12, 1.32B FineWeb tokens, 85 SFT steps) and its compute table.
- Evaluation: the 4 subsets and the noise level. One problem is worth 0.13 to 0.27 points. Two README baseline runs
  scored 8.87 and 5.95, and our reproduction 5.35.
- The protocol: one change at a time, small scale first, and a decision rule for gaps within noise.

## 3. Baseline analysis (≈ 0.6 page)
- Table: per-subset scores per SFT checkpoint (E0).
- Error analysis:
  - arithmetic: calculator calls on 1% of questions against 92% on GSM8K; 58% of answers copy a number; 40% loop;
  - GSM8K: the format is right, the reasoning is wrong;
  - code: the structure is right, the logic is wrong; 32% of MBPP programs are invalid Python.
- SFT token shares: 75% of SFT tokens are chat.

## 4. Lever 1: post-training data (≈ 0.8 page)
- Table: A1–A9, with the mixture, C_SFT, per-subset scores, calculator rate on arithmetic and loop rate.
- Figure: final score per variant, with the noise band from A1 against E0.

## 5. Lever 2: pretraining mixture (≈ 0.8 page)
- Table and figure: B1–B4 proxies, with SFT validation bpb and per-subset scores.
- Does the ranking hold one size up?

## 6. Final model (≈ 0.6 page)
- The size and token choice (`plan_budget --sweep`), the final recipe, the compute table, validation scores and the
  checkpoint selection.

## 7. Discussion (≈ 0.4 page)
- What worked and what failed, and why.
- Trade-offs: model size against data, and the budget across stages.
- Limitations.
- The decontamination analysis.

## Appendix
- The full experiment log with exploration compute.
- The data card.
- Error analysis of the final model.
- Hyperparameters and reproduction commands.

## Numbers already available

**Baseline compute:**

| Stage | FLOPs | Share of B |
|---|---|---|
| C_pretrain | 1.022e18 | 34.08% |
| C_SFT | 3.449e16 | 1.15% |
| C_RL | 0 | 0% |
| C_total | 1.057e18 | 35.23% |

**Decontamination:** items removed by the pipeline, from `experiments/E0_baseline_local/data_builds.txt`.
- FineWeb: 0 of 4.18M documents.
- SFT sources:

  | GSM8K | MBPP | TinyGSM (21K) | SmolTalk (46K) | TinyGSM (all) | MetaMathQA | Magicoder |
  |---|---|---|---|---|---|---|
  | 0 | 5 | 1 | 5 | 1 | 0 | 0 |

- RL problems: GSM8K 2, TinyGSM 55, MBPP 32. These are also filtered by `nanochat/rl_exclude.json`.

**Scores and error analysis:** see `experiments/E0_baseline_local/`.

## Candidate references (check each before citing)

- **Scaling:**
  - Hoffmann et al. 2022, *Training Compute-Optimal Large Language Models* (Chinchilla).
  - Sardana et al. 2024, *Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws*.
- **Small models and data:**
  - Liu et al. 2023, *TinyGSM*.
  - Gunasekar et al. 2023, *Textbooks Are All You Need*.
  - Xie et al. 2023, *DoReMi*.
- **Datasets:**
  - Cobbe et al. 2021 (GSM8K) and Austin et al. 2021 (MBPP).
  - Yu et al. 2023 (MetaMath) and Wei et al. 2023 (Magicoder).
  - Penedo et al. 2024 (FineWeb) and Allal et al. 2025 (SmolLM2: FineMath, SmolTalk).
- **Tool use and RL:**
  - Schick et al. 2023 (Toolformer).
  - Shao et al. 2024 (DeepSeekMath, GRPO).
- **Code base:** Karpathy, nanochat (GitHub).
