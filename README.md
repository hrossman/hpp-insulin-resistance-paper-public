# Heterogeneity of Insulin Resistance Surrogates in Thousands of Adults Without Diabetes

This repository contains the Python and R analysis workflow for the revised manuscript, the synthetic data generator and the [original submission code](https://github.com/hrossman/hpp-insulin-resistance-paper-public/tree/0bc7fb52d73fa317830d04d19a3ee5cb0a6c3431).

**Start with the revised workflow below.** It generates 1,200 invented records, applies the example filters, calculates the glucose metrics and produces 22 numbered example tables and eight figures. No credentials or study files are needed. The example results have no clinical interpretation.

## Download the synthetic dataset

The [v1.0.0 release](https://github.com/hrossman/hpp-insulin-resistance-paper-public/releases/tag/v1.0.0) includes two CSV files with the artificial inputs before filtering and calculation of derived variables.

| File | Rows | Role |
| --- | ---: | --- |
| [synthetic_A.csv](https://github.com/hrossman/hpp-insulin-resistance-paper-public/releases/download/v1.0.0/synthetic_A.csv) | 1,000 | Primary example |
| [synthetic_B.csv](https://github.com/hrossman/hpp-insulin-resistance-paper-public/releases/download/v1.0.0/synthetic_B.csv) | 200 | Comparison example |

Only the input structure is modeled. Each column uses a small, predefined set of values. No study records, distributions or correlations were used to generate them. All identifiers start with `SYNTHETIC_`. The analysis recreates the same inputs in memory with seed 42 and generates the additional artificial glucose traces, metabolomics and follow-up examples locally. There is no need to import the CSVs or supply any other files.

## Run from a fresh checkout

Use Python 3.12 with uv and a separate R environment. The tested runtime is R 4.5.3 with **iglu 4.2.2** and **rGV 0.0.6**. To install the two R packages and their dependencies into a dedicated user library, run the optional setup command with `--install` once. Package installation needs internet access.

```bash
git clone https://github.com/hrossman/hpp-insulin-resistance-paper-public.git
cd hpp-insulin-resistance-paper-public
Rscript --vanilla setup_r.R --install
Rscript --vanilla setup_r.R
uv run --python 3.12 python -m unittest -q test_synthetic test_revision
uv run --python 3.12 python synthetic_demo.py --out ../demo-output --revised-only --jobs 4
```

To regenerate the two downloadable CSVs separately, run `uv run --python 3.12 python -m src.synthetic --out ../synthetic-csv`. This command checks the identifiers, labels and allowed values before it writes either file.

If Rscript is outside your PATH, pass its absolute path with `--rscript` or set `RSCRIPT`. On Windows the R calculations run serially. Pick a new output folder for each run. The program refuses existing destinations and destinations inside the checkout, including symlinks resolving there.

- The default seed is 42. The quick run executes the same analyses with 25 resamples or perturbations per check. These small draws are only for testing.
- Add `--full-bootstrap` to use 1,000 conditional prediction or correlation resamples, 500 matched-pair draws, 200 DXA perturbations per scenario and 2,000 follow-up change resamples. The R metric calculations and fitted model settings are identical in the two modes.
- Omit `--revised-only` to run the historical Python example as well. The standalone `check_revision.py` command runs the revised example only.
- The root `verified.json` is written only after every selected stage and its output checks pass. It records the seed, versions, files and coverage. An interrupted run may leave partial files. Start again with a fresh destination.

## How the test records are made

[The generator](src/synthetic.py) takes only a seed. It creates 1,000 primary and 200 comparison rows before example filters. The two groups have disjoint `SYNTHETIC_` identifiers. Only the column names, types, linking keys and analytical rules reflect the workflow. No record, fitted distribution, covariance, missingness rate, fitted predictor, empirical target or tracing is used to generate the inputs.

Most numeric fields independently shuffle repeated integers 2 through 9. Five small grids exercise age bins, BMI and HbA1c cutoffs, positive waist-based formulas and VAT residual tails. Separate artificial keys test missingness, shuffled joins and specimen QC. Simple grids deliberately give implausible values. Chance associations and mathematical relationships from shared formulas, selection and matching can occur.

[The CGM generator](revision/cgm.py) uses a fixed calendar in 2000, quarter-hour ticks and independent draws from 50, 100, 150 and 200. Known controls include a four-tick cycle with zero hourly change, duplicates, an out-of-range reading, missing intervals, short wears and a post-intervention reading. All clinical, metabolomic and follow-up examples are invented. Units and constants such as the repeat-scan precision parameters belong to the analysis methods.

## Find the outputs

The [revised workflow](revision/workflow.py) writes to `revised/`. It implements the analysis methods on fabricated tables and glucose traces. It starts after source-system retrieval. It cannot reconstruct consent, source linkage, vendor preprocessing, the study populations or manuscript estimates. The numbered outputs are analysis examples with their own layouts. Literature summaries, manuscript prose and the graphical abstract are outside this test.

| Files in the revised run | What they exercise |
|---|---|
| Tables 1–2, S1a–c and S6 | Selection counts, modality overlap, glycemic categories and age/sex distributions |
| S2a–b and S11 | Closest pre-intervention panels, HOMA-IR, exact-sex matching without replacement, 81 association cells and a joint bootstrap over fixed pairs |
| S3 and S4a–c | Shared grids, MAGE, MODD and CONGA agreement, fold-local classification and the rGV substitution comparisons |
| S5, S8a–b and S9 | Repeat-scan perturbation, descriptive residual groups, clinical profiles and CGM effect sizes |
| S7a–c | Identical-fold CGM models, comparison models using mean glucose, and routine anthropometric models |
| S10a–b | NMR specimen and analyte QC, fold-specific completeness, component exclusion, prediction and group contrasts |
| Figures 1–4 and S1–S4 | Revised plots in both PDF and PNG with visible synthetic labels |
| Additional CSVs | Timing and gap checks, signed AUCs, alternate seeds, eligibility-first matching, held-out importance, first reports, sparse-event checks and follow-up change models |

The revised code discards the historical input summary tokens before analysis. It calculates the nine harmonized CGM measures from artificial traces. [R](revision/metrics.R) runs iglu moving-average MAGE and rGV MAGE, MODD and 24-hour CONGA. Python validates one-to-one keys and compares the two elapsed-day implementations at numerical tolerance. Different MAGE definitions are compared directly. Missing packages, invalid R outputs or failed joins stop the run. The 60-minute MAG calculation requires all five intervening grid points including the endpoints.

[Prediction](revision/models.py) uses training-fold reference fits, imputation and scaling. [Descriptive profiles](revision/clinical.py) use the full artificial reference. [Matching](revision/comparison.py) keeps the eligibility-first analysis separate from the primary fixed matches. [Follow-up](revision/followup.py) separates baseline eligibility from event ascertainment, checks 90-day entry and suppresses adjusted fits for sparse events. Its synthetic event calendar tests the statistical code without recreating medical records.

The separate `submitted/` folder preserves the [submitted Python analysis](https://github.com/hrossman/hpp-insulin-resistance-paper-public/tree/0bc7fb52d73fa317830d04d19a3ee5cb0a6c3431) example with local inputs and synthetic labels. It uses arbitrary summary tokens and the older numbering of four main and ten supplementary figures. Use `revised/` for the current methods.

## Repository boundary

The Git history contains source, tests, project metadata and instructions. Only the two fully synthetic CSVs are distributed as release assets. The ignore rules allow only named files. Keep all generated records, grids, tables, models, figures, dependencies, credentials and archives outside version control. Never put participant records, study outputs or credentials in this repository or its releases. Inspect staged content and earlier revisions as well as filenames before sharing.

## License

The code is distributed under the [MIT License](LICENSE).
