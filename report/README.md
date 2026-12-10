# Report

The report of the project: at most 4 pages, plus an appendix, in the course's template (IEEEtran, two columns).

| File | What it is |
|---|---|
| `report.tex` | The text. |
| `references.bib` | The references. All but one are those of the project handout. |
| `make_assets.py` | Writes `generated/` and `figures/` from the result files in `experiments/`. |
| `generated/numbers.tex` | The numbers quoted in the text, as LaTeX commands (`\EtwoPassMean`, ...). |
| `generated/tab_*.tex` | The tables. |
| `figures/*.pdf` | The figures. |

## Status: eighth draft, for the submission of 9 Dec 2026

- **Not compiled yet.** No LaTeX engine was available where the draft was written. `check.py` verifies what can be
  verified without one: every command, citation, label and file used by `report.tex` exists, and braces and
  environments are balanced. **The page count is not known.** The main text has about 3,150 words and 155 generated
  numbers, two wide tables (twelve rows each), two narrow tables and one figure. It may run over four pages, so
  expect to cut at the first compilation.
- **What to cut first if it runs over**, in this order. Each item is also in the appendix or in `experiments/`, so
  nothing is lost:
  1. The paragraph "Small proxies" of Section 4 (the four runs are in the table of Appendix A).
  2. The paragraph "Two runs with the first settings" of Section 5, down to its last sentence (the rule is in
     Appendix D).
  3. The first three sentences of the paragraph "A larger model" of Section 4 (the runs of the d14 and the rule
     are in Appendix D). Keep its last two sentences, the comparison of size and data.
  4. The last sentence of the paragraph "Short solutions" (the shares of one-call problems, round 10) and the last
     three rows of Table 4: the detail table of Appendix A holds them.
  5. The paragraph "What did not help" of Section 3, down to one sentence (Table 1 and Appendix D hold the
     numbers).
  6. Last, Table 3 (compute) to Appendix B, next to the exploration table. The handout asks for the compute table
     in the report, so keep it in the main text if there is any other way; Section 5 already gives the three
     shares in words (the submission, the lineage of a checkpoint, the whole script).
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
- **One thing is not in the repository:** the runs of the d12 that was pretrained on another machine to try the
  SFT settings of round 8. Appendix B says so, and its exploration total leaves them out. If their result files
  are added, count them in `experiments/LOG.md` and in `exploration()` of `make_assets.py`.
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
