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

## Status: fourth draft (2 Dec 2026)

- **Not compiled yet.** No LaTeX engine was available where the draft was written. `check.py` verifies what can be
  verified without one: every command, citation, label and file used by `report.tex` exists, and braces and
  environments are balanced. The page count is not known: the main text has about 2,570 words and 110 generated
  numbers, two wide tables, one narrow table and two figures, which should come close to four pages with the
  references. Check the length at the first compilation. If it runs over, the first candidates to shorten are the
  paragraphs "Tuning the second pass" and "The loss is not a guide" of Section 3 and the paragraph on the larger
  model in Section 4, whose content is also in the appendix or in `experiments/`.
- **Revised after round 7 and the first run of the final script.** The third draft reported six pretrained models
  and did not rank the pretraining recipes. There are now ten: four d12 on FineWeb, four on the mixture with math
  and code, two d14. The draft reports the mixture against FineWeb with the pretraining run as the unit, the second
  pass at half its learning rate (chosen on seven models, then tested on the two models of the final script), the
  final script with its 24 checkpoints, and the document of CodeParrot that depends on the disk of the build.
- **Waiting for results:** the second run of the final script, whose package is the submission. Its numbers are
  the commands `\Sub...` of `generated/numbers.tex`, which print a red placeholder until the folder
  `experiments/F3_final_run2/` exists. `make_assets.py` then adds its two models (F3, F4) to the tables, the
  figure and the tests. The statements of the text that depend on the results are asserted in `make_assets.py`: if
  the new models break one, the script stops and the sentence has to be rewritten.
- **To fill in:** the names of the two other team members (`\author`).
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
