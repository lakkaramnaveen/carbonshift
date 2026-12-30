# LaTeX paper drafts

- `sigmetrics/main.tex`: `acmart` (acmsmall, POMACS, anonymous review) skeleton of the full paper
  *Your Data Centre Is Already a Battery* (F21-F24, F29), with formal statements and a proof
  appendix (homogeneity, sinusoidal water-filling, virtual-battery equivalence, power-mean law).
  Sections marked TODO are to be ported from `scripts/build_workshop_battery.py`.

Build with `latexmk -pdf main.tex` on a machine with TeX Live (`acmart` is part of it). It compiles
cleanly as of 2026-11-29 (14 pages, no undefined references; BibTeX warns 64 times about missing pages/publishers;
needs texlive-fonts-extra for the Libertine fonts);
the compiled draft is `sigmetrics/main.pdf`. Vector figures: `scripts/build_workshop_battery.py --figures-only`,
`scripts/{storage_competition,idle,abatement,attribution,provenance,patience}_experiments.py --plot-only`.
Regenerate the bibliography with `python scripts/build_bib.py`; it appends `sigmetrics/refs_hand.bib` verbatim, so add hand-written entries there, not to `refs.bib`.

- `hotcarbon/patience.tex`: `acmart` (sigconf, anonymous review) workshop draft *Who Pays for Patience? Flexibility Is Priced by Capacity, and the Discount Is the Emission* (F61 + F62, two pages plus references), sharing `sigmetrics/refs.bib`, `sigmetrics/fig_patience_price.pdf` (from `scripts/patience_price_experiments.py`) and `sigmetrics/fig_rebound.pdf` (from `scripts/rebound_experiments.py`). Build with `latexmk -pdf patience.tex` inside `paper/hotcarbon/`.
- `hotcarbon/timescale.tex`: `acmart` (sigconf, anonymous review) workshop draft *A Clean Region Is Clean for the Load It Already Has: The Carbon Margin Has a Timescale* (F70, two pages plus references), sharing `sigmetrics/refs.bib` and `sigmetrics/fig_timescale.pdf` (from `scripts/timescale_experiments.py`). Build with `latexmk -pdf timescale.tex` inside `paper/hotcarbon/`.
