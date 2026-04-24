# Heterogeneity of Insulin Resistance Surrogates in Non-Diabetic Adults

Code accompanying the paper of the same title. Analyses use data from the Human
Phenotype Project (HPP) and Personalized Nutrition Project 3 (PNP3) cohorts.

This release contains the analysis and figure-generation code only. Raw
participant data, cohort-assembly scripts, and the data-loading modules are
not distributed.

## Layout

- `src/` — shared helpers: IR-surrogate computation (`features.py`), statistics
  (`stats.py`), plotting style (`plotting.py`), column/cluster definitions
  (`config.py`).
- `scripts/s02_describe.py` … `s09_cgm_discordance.py` — per-step analyses
  (cohort-description, correlations, CGM×IR, VAT prediction, PNP3 validation,
  discordance groups, NMR metabolomics, CGM discordance).
- `scripts/figures/` — one script per main and supplementary figure, plus
  `tables.py`.

## Installation

```bash
uv sync
```

## Running

**Analysis scripts** (`s02`–`s09`) read a cohort parquet produced by an
upstream cohort-assembly step that is not included. They are provided for
methodological transparency.

**Figure and table scripts** read summary CSVs from `output/viz_data/` and
`output/tables/`. Those summaries are not distributed in this initial
release; once added, each figure is regenerable with e.g.:

```bash
uv run python scripts/figures/fig1_ir_landscape.py
uv run python scripts/figures/tables.py
```

## Data availability

See the paper's data-availability statement for the terms under which HPP
and PNP3 data can be accessed.

## Citation

Citation details will be added upon publication.

## License

MIT — see [`LICENSE`](LICENSE).
