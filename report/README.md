# Report

The report of the project: at most 4 pages, plus an appendix, in the course's template (IEEEtran, two columns).

| File | What it is |
|---|---|
| `report.tex` | The text. |
| `references.bib` | The references. All but three are those of the project handout. |
| `make_assets.py` | Writes `generated/` and `figures/` from the result files in `experiments/`. |
| `generated/numbers.tex` | The numbers quoted in the text, as LaTeX commands (`\EtwoPassMean`, ...). |
| `generated/tab_*.tex` | The tables. |
| `figures/*.pdf` | The figures. |

## Status: tenth draft, 12 Dec 2026

- **Base: the team's revision.** The team compiles a revision of the fifth draft (the wording of a teammate, 4.5
  pages on Overleaf on 11 Dec, with the numbers of 2 Dec). The tenth draft keeps its structure and wording and
  brings it up to date: the submission of 9 Dec (fourth run), rounds 8 to 11 in Section 5, the current appendix,
  and the ethics section. The main text has about 2,560 words (the revision had about 2,840 and one more figure in
  the main text: `fig_recipe` is now in Appendix A). It has not been compiled since. `check.py` verifies what can
  be verified without a LaTeX engine.
- **Compile it with the whole archive**, not with the `generated/` files of 2 Dec: the revision used three numbers
  that no longer exist (`\SubKind`, `\SubFirstMean`, `\SubHalfMean`), and every number of the submission changed.
- **What to cut next if it still runs over**, in this order. Each item is also in the appendix or in
  `experiments/`:
  1. Figure 2 (`fig_pass`) to Appendix A: Table 2 has the same values.
  2. The paragraph "Small proxy models" of Section 4 (the four runs are in the table of Appendix A).
  3. The last sentence of "Short solutions" (round 10) and the sentence on calculator calls of the d14 in
     "Round 11".
  4. Last, Table 3 (compute) to Appendix B. The handout asks for the compute table in the report, so keep it in the
     main text if there is any other way.
- **Pending:** the fifth run of the script, with the weight averages: by the rule of round 11 its package replaces
  the submission only if it scores above 35.31 on one GPU; the last sentence of "Round 11" waits for it.
- **The appendix on the use of AI tools** (Appendix F) is written, in the short form the team chose.
- **What changed since the ninth draft.** The ninth draft cut the eighth (about 3,150 words) to about 2,770 and
  added round 11; the tenth starts again from the team's revision instead, with the same content.
- **What changed since the eighth draft.** Round 11 (`experiments/F3_F8_round11/`): the weight averages of the
  second-pass checkpoints (`scripts/soup.py`), which qualified, and one larger pretraining run instead of two (a
  d12 trained 2.2 times longer, a d14, both on the mixture), which did not. Section 5 has one paragraph on it, the
  abstract, the introduction, the discussion and the limits follow; Appendix A has the names and the rows of the
  round, Appendix B its cost (exploration 3.77e19 FLOPs, 556 runs), Appendix D its rules, Appendix E its
  commands. The section "Ethical risks" now treats one risk in depth, the compute of the search and the shared
  GPUs, with the energy reported by the cluster's scheduler (160.7 GPU-hours, 145 kWh). Two references were added
  (model soups, the energy of NLP). The fifth run of the script, with the averages, is pending: by the rule of the
  round its package replaces the submission only if it scores above 35.31 on one GPU.
- **The appendix on the use of AI tools** (Appendix F) is written, in the short form the team chose.
- **What changed since the seventh draft.** The submission is the package of the fourth run of the final script
  (rounds 9 and 10, `experiments/F7_final_run4/`): 35.35 selected, 35.31 on one GPU, against 29.04 and 27.78 for
  the third run. Section 5 now tells the answer template in one paragraph (its table moved to Appendix A) and adds
  the second passes on short solutions (`experiments/F3_F6_round9/`, `experiments/F3_F6_round10/`, Table 4) and the
  fourth run. The abstract, the introduction, the discussion, the limits, the compute table (the passes `s` and
  `st`), the exploration table (2.99e19 FLOPs, 445 runs), the data card (`gsm8k_short`, `tinygsm_one`), the list
  of rules and the reproduction steps follow. Appendix A has two new tables: every stage of rounds 9 and 10, and
  the length of the answers.
- **What changed since the sixth draft.** A teammate revised the fifth draft; what that revision added is merged
  here, after a check against the result files: the comparison of size and data (abstract, introduction, end of
  "A larger model"), the paragraph "The rest of the budget" of Section 5, two more untested settings in the
  limits, and `adjustbox` around the four tables of the main text, so that none is wider than its column. Its
  rewording of the other sentences is not merged: that revision starts from the submission of 2 Dec, and it is
  200 words longer.
- **What changed since the fifth draft.** The submission was then the package of the third run of the final script
  (round 8, `experiments/F5_final_run3/`). Section 5 now tells the three runs: two with the first settings, the
  answer template found in their answers, the paired test of the new settings on two pretrained models
  (`experiments/F3_F4_round8/`), and the third run. The abstract, the introduction, the discussion, the compute
  table, the data card and the list of rules follow. To make room, the figure of the SFT recipes moved to
  Appendix A, and three paragraphs of Sections 2 to 4 were shortened; their numbers are in the appendix.
- **All results are in.** The report covers sixteen pretrained models: four d12 on FineWeb, ten on the mixture
  with math and code (eight of them from the four runs of the final script), two d14. No number waits for a result.
- **Georgi's local runs (G1) are in the repository since 10 Dec** (`experiments/G1_local_sft/`): Appendix B
  counts them in the exploration total and gives their result, and Appendix A points to their table.
- **The statements of the text that depend on the results are asserted in `make_assets.py`:** if a result file
  changes and breaks one, the script stops and the sentence has to be rewritten.
- **To check:** the `wei2024magicoder` entry of `references.bib`, the only one that is not in the handout.

## Build

On Overleaf: upload this folder and compile `report.tex` (pdfLaTeX, with BibTeX). With a local TeX distribution:

```bash
cd report && latexmk -pdf report.tex
```

After new results are added to `experiments/`, rebuild the numbers, tables and figures from the repository root,
then check the text against them:

```bash
uv run --no-project --with matplotlib python report/make_assets.py
python report/check.py
```

Numbers that are not in the result files (wall-clock times, counts of the data builds, rates read from a single
error analysis) are typed in `report.tex`. Their sources are in comments next to them and in the READMEs of
`experiments/`.

## Hand-in (answers of our TA, 8 Dec)

- The report is uploaded as a PDF on the course portal (mlcourse.epfl.ch), with a git link to the last commit of
  the repository. The repository holds the submission folder, or a script in `runs/` or `scripts/` that downloads
  it if it is too large for GitHub (ours is: the weights are a file of 793 MB). A public repository is preferred.
- The template is the one of Project 1. The references and the ethics statement do not count in the 4 pages, and
  the handout allows an unlimited appendix. The ethics statement is the unnumbered section after the references.
  The handout of this option does not ask for one: check the general guidelines of Project 2 for its expected form.
- A runner that trains two models and keeps the best checkpoint is accepted, as long as all of it happens in
  `runs/experiment.sh` and no fixed file (README §7) is modified. None is: `git diff --name-status upstream/main`
  lists `README.md` as the only changed file of the template.
- The CodeParrot fingerprint to keep is the one of the builds outside the scratch disk (`e67c4bd81119…`), with the
  disk of the build named in the README or the report. Both name it.
