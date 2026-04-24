"""s04_cgm_ir: CGM × IR correlation viz_data (main + subgroups + full S3/S4).

Rendering lives in ``scripts/figures/fig2_cgm_associations.py`` (main heatmap)
and ``scripts/figures/fig_supplementary.py`` (S3 full heatmap, S4 subgroups).

Outputs:
    output/viz_data/fig2a_cgm_ir_heatmap.csv
    output/viz_data/fig2a_cgm_ir_subgroup_*.csv          (subgroup, 10-CGM)
    output/viz_data/fig_s3_full_cgm_ir_heatmap.csv       (all 29 IGLU)
    output/viz_data/fig_s4_full_cgm_ir_subgroup_*.csv    (subgroup, all 29)
"""

import argparse
from pathlib import Path

import pandas as pd

from src import config
from src.stats import pairwise_spearman
from src.plotting import save_viz_data, ensure_output_dirs


def compute_cgm_ir_correlations(df: pd.DataFrame,
                                 cgm_cols: list[str] | None = None,
                                 ir_cols: list[str] | None = None) -> pd.DataFrame:
    """Compute Spearman correlations between CGM and IR measures."""
    if cgm_cols is None:
        cgm_cols = [c for c in config.FIGURE2_CGM if c in df.columns]
    if ir_cols is None:
        ir_cols = [c for c in config.IR_MEASURES if c in df.columns]

    result = pairwise_spearman(df, cgm_cols, ir_cols)
    return result.rename(columns={"col_a": "cgm_metric", "col_b": "ir_measure"})


# ── Runner ────────────────────────────────────────────────────────────────────

def run(output_dir: str = "output"):
    ensure_output_dirs(output_dir)
    data_dir = Path(output_dir) / "data"

    print("Loading HPP cohort...")
    df = pd.read_parquet(data_dir / "hpp_cohort.parquet")

    # Main heatmap viz_data
    print("Computing CGM x IR correlations (Fig 2A)...")
    corr_df = compute_cgm_ir_correlations(df)
    save_viz_data(corr_df, "fig2a_cgm_ir_heatmap", output_dir)

    # Full CGM viz_data for Supplementary S3 (all 29 IGLU metrics)
    print("Computing FULL CGM x IR correlations (Supp S3, all 29 metrics)...")
    all_cgm_cols = [c for c in config.ALL_IGLU if c in df.columns]
    full_corr = compute_cgm_ir_correlations(df, cgm_cols=all_cgm_cols)
    save_viz_data(full_corr, "fig_s3_full_cgm_ir_heatmap", output_dir)
    print(f"  {len(all_cgm_cols)} CGM metrics × {full_corr['ir_measure'].nunique()} IR measures")

    # Subgroup viz_data (10-CGM main + 29-CGM full for S4)
    subgroups = {
        "bmi_normal": ("bmi", lambda x: x < 25),
        "bmi_overweight": ("bmi", lambda x: (x >= 25) & (x < 30)),
        "bmi_obese": ("bmi", lambda x: x >= 30),
        "hba1c_normal": ("bt_hba1c", lambda x: x < 5.7),
        "hba1c_prediabetes": ("bt_hba1c", lambda x: (x >= 5.7) & (x < 6.5)),
    }

    for name, (col, mask_fn) in subgroups.items():
        if col not in df.columns:
            continue
        subset = df[mask_fn(df[col])]
        if len(subset) < 50:
            continue
        print(f"  Subgroup {name}: N = {len(subset):,}")
        sub_corr = compute_cgm_ir_correlations(subset)
        save_viz_data(sub_corr, f"fig2a_cgm_ir_subgroup_{name}", output_dir)
        sub_full = compute_cgm_ir_correlations(subset, cgm_cols=all_cgm_cols)
        save_viz_data(sub_full, f"fig_s4_full_cgm_ir_subgroup_{name}", output_dir)

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    run(output_dir=args.output_dir)
