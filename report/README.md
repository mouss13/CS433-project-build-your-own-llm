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

## Status: second draft (29 Nov 2026)

- **Not compiled yet.** No LaTeX engine was available where the draft was written. `check.py` verifies what can be
  verified without one: every command, citation, label and file used by `report.tex` exists, and braces and
  environments are balanced. The page count is not known: the main text has about 2,250 words, two wide tables, one
  narrow table and two figures, which should come close to four pages with the references. Check the length at the
  first compilation.
- **Revised after the rehearsal (C2).** The first draft concluded that the second SFT pass is part of the recipe
  and that the d14 is worse than the d12. The rehearsal pretrained the d12 a second time and the pass lowers its
  score, so the draft now reports four pretrained models, says what holds on all of them (the first SFT pass) and
  what does not (the second pass), and no longer ranks the pretraining mixtures or the model sizes.
- **Not decided yet:** what the final run pretrains (`experiments/PLAN.md`, "Open after the rehearsal"). Sections 5
  and 6 follow the runner as it is now and may change with that decision.
- **Waiting for results:** the place marked `\pending{...}` in Section 5 (the final run). Appendix B does not count
  the final run yet.
- **To fill in:** the names of the two other team members (`\author`), and the team name in
  `configs/data/experiment_card.json`.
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
error analysis) are typed in `report.tex`. Their sources are the READMEs of `experiments/`.
