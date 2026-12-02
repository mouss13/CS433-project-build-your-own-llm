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

## Status: fifth draft, with all results (2 Dec 2026)

- **Not compiled yet.** No LaTeX engine was available where the draft was written. `check.py` verifies what can be
  verified without one: every command, citation, label and file used by `report.tex` exists, and braces and
  environments are balanced. The page count is not known: the main text has about 2,650 words and 120 generated
  numbers, two wide tables (one of twelve rows), one narrow table and two figures, which is close to four pages
  with the references and may run over. Check the length at the first compilation. If it runs over, the first
  candidates to shorten are the paragraphs "Tuning the second pass" and "The loss is not a guide" of Section 3 and
  the paragraph on the larger model in Section 4, whose content is also in the appendix or in `experiments/`.
- **All results are in.** The report covers twelve pretrained models: four d12 on FineWeb, six on the mixture with
  math and code (four of them from the two runs of the final script), two d14. It reports the mixture against
  FineWeb with the pretraining run as the unit, the second pass at half its learning rate (chosen on seven models,
  then tested on the four models of the final script), the final script with its 24 checkpoints and its two runs,
  and the document of CodeParrot that depends on the disk of the build. No number waits for a result any more.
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
error analysis) are typed in `report.tex`. Their sources are the READMEs of `experiments/`.
