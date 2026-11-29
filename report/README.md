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

## Status: first draft (29 Nov 2026)

- **Not compiled yet.** No LaTeX engine was available where the draft was written. `check.py` verifies what can be
  verified without one: every command, citation, label and file used by `report.tex` exists, and braces and
  environments are balanced. The page count is not known: the main text has about 2,050 words, two wide tables, one
  narrow table and two figures, which should come to about three and a half pages with the references.
- **Waiting for results:** the three places marked `\pending{...}` in Section 5 (the rehearsal of
  `runs/experiment.sh` and the final run). Appendix B does not count these two runs yet.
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
