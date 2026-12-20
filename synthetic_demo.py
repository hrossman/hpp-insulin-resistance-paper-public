"""Run the paper repository's analysis and plotting stages on invented inputs."""

import argparse
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from scripts import (
    s02_describe,
    s03_correlations,
    s04_cgm_ir,
    s05_prediction,
    s06_validation,
    s07_discordance,
    s08_metabolomics,
    s09_cgm_discordance,
)
from scripts.figures import (
    fig1_ir_landscape,
    fig2_cgm_associations,
    fig3_discordance,
    fig4_metabolomics,
    fig_supplementary,
    tables,
)
from src import config, synthetic

NOTICE = "SYNTHETIC TEST DATA. These outputs have no empirical interpretation."


def verify_outputs(root: Path) -> None:
    """Fail on missing panels, empty results, unscored rows or skipped join paths."""
    expected = [f"fig{i}" for i in range(1, 5)] + [f"fig_s{i}" for i in range(1, 11)]
    for name in expected:
        for suffix in ("png", "pdf"):
            path = root / "figures" / f"{name}.{suffix}"
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"Missing figure: {path}")
    for name in (
        "table1",
        "table2",
        "table_s5_fdr_correlations",
        "table_sx_pnp3_vs_matched_hpp",
        "vat_clinical_models",
    ):
        table = pd.read_csv(root / "tables" / f"{name}.csv")
        if table.empty or not table["synthetic_test_data"].all():
            raise RuntimeError(f"Missing test data in {name}")
    for name in (
        "fig2c_shap_values",
        "fig2d_matched_replication",
        "fig4a_metabolomics_r2",
        "fig4b_metabolomics_shap",
        "fig5c_cgm_model_auc",
    ):
        if pd.read_csv(root / "viz_data" / f"{name}.csv").empty:
            raise RuntimeError(f"Empty analysis output: {name}")

    for group in (
        "bmi_normal",
        "bmi_overweight",
        "bmi_obese",
        "hba1c_normal",
        "hba1c_prediabetes",
    ):
        heatmap = pd.read_csv(
            root / "viz_data" / f"fig_s4_full_cgm_ir_subgroup_{group}.csv"
        )
        if heatmap.empty or not np.isfinite(heatmap["rho"]).all():
            raise RuntimeError(
                f"Missing or undefined subgroup correlations for {group}"
            )
    ablation = pd.read_csv(root / "supplementary/cgm_only_vat_prediction.csv")
    if len(ablation) != 2 or not ablation["synthetic_test_data"].all():
        raise RuntimeError(
            "Expected the synthetic model comparison inside the run directory"
        )
    primary = pd.read_parquet(root / "data/hpp_cohort.parquet")
    predictions = pd.read_csv(root / "data/vat_prediction_results.csv")
    if (
        len(predictions) != len(primary)
        or predictions.cv_fold.nunique() != config.N_FOLDS
        or not np.isfinite(predictions[["gbr_predicted", "linear_predicted"]])
        .all()
        .all()
    ):
        raise RuntimeError("Incomplete out-of-fold predictions")
    groups = pd.read_csv(root / "data/discordance_groups.csv")
    if not groups.participant_id.is_unique or set(groups.participant_id) != set(
        primary.participant_id
    ):
        raise RuntimeError("Unexpected residual group keys")
    for axis in ("group_vat_bmi", "group_vat_hba1c"):
        if groups[axis].nunique() != 3:
            raise RuntimeError(f"Missing residual groups for {axis}")


def run_submitted(root: Path, seed: int, n_boot: int) -> None:
    # No existing input directory, credential setup, archives, or source data loaders.
    root = synthetic.new_output(root)
    (root / "SYNTHETIC_ONLY").write_text(NOTICE + "\n")
    print(NOTICE)
    synthetic.write_inputs(root / "data", seed)
    s02_describe.run(root)
    s03_correlations.run(root, n_boot=n_boot)
    s04_cgm_ir.run(root)
    s05_prediction.run(root)
    s06_validation.run(root)
    s07_discordance.run(root)
    s08_metabolomics.run(root)
    s09_cgm_discordance.run(root, n_boot=n_boot)

    tables.run(root)
    for module in (
        fig1_ir_landscape,
        fig2_cgm_associations,
        fig3_discordance,
        fig4_metabolomics,
        fig_supplementary,
    ):
        module.run(root)
    verify_outputs(root)
    manifest = {
        "notice": NOTICE,
        "seed": seed,
        "bootstrap_draws": n_boot,
        "packages": {
            package: version(package)
            for package in (
                "numpy",
                "scipy",
                "pandas",
                "pyarrow",
                "scikit-learn",
                "shap",
                "matplotlib",
            )
        },
        "fixture_rows": [synthetic.PRIMARY_ROWS, synthetic.COMPARISON_ROWS],
        "figures": sorted(p.name for p in (root / "figures").glob("*.pdf")),
        "tables": sorted(p.name for p in (root / "tables").glob("*.csv")),
    }
    (root / "verified.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Verified synthetic workflow in {root}")


def run(root, seed, full, rscript, jobs, submitted=True):
    """Run fresh synthetic inputs only. Write the completion file last."""
    from revision import cgm, workflow

    if not 1 <= jobs <= 8:
        raise ValueError("Choose 1 to 8 R workers")
    versions = cgm.check_r(rscript)
    root = synthetic.new_output(root)
    (root / "SYNTHETIC_ONLY").write_text(NOTICE + "\n")
    print(NOTICE, versions, flush=True)
    revised = workflow.run(root / "revised", seed, full, rscript, jobs, versions)
    if submitted:
        run_submitted(root / "submitted", seed, 1000 if full else 25)
    manifest = {
        "notice": NOTICE,
        "seed": seed,
        "revised": revised,
        "submitted_example": submitted,
        "python": sys.version.split()[0],
        "packages": {
            p: version(p)
            for p in (
                "numpy",
                "scipy",
                "pandas",
                "pyarrow",
                "scikit-learn",
                "statsmodels",
                "shap",
                "matplotlib",
                "seaborn",
                "joblib",
            )
        },
    }
    (root / "verified.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"All selected stages verified in {root}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("../demo-output"), help="New directory only"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--full-bootstrap",
        action="store_true",
        help="Use reference resampling counts, instead of 25",
    )
    parser.add_argument(
        "--rscript", default=os.getenv("RSCRIPT", "Rscript"), help="Path to Rscript"
    )
    parser.add_argument(
        "--jobs", type=int, default=2, help="Parallel R workers (1 to 8)"
    )
    parser.add_argument(
        "--revised-only", action="store_true", help="Skip the older submitted example"
    )
    args = parser.parse_args()
    config.PUB_DPI = 100
    run(
        args.out,
        args.seed,
        args.full_bootstrap,
        args.rscript,
        args.jobs,
        not args.revised_only,
    )
