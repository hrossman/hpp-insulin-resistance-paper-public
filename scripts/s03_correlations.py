"""s03_correlations: IR inter-correlations and clinical domain correlations.

Computes the Fig 1B inter-correlation matrix and the Fig 1C clinical × IR
domain correlations as viz_data. Rendering lives in
``scripts/figures/fig1_ir_landscape.py``.

Outputs:
    output/viz_data/fig1b_intercorrelation.csv
    output/viz_data/fig1c_domain_correlations.csv
    output/tables/table_s5_fdr_correlations.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from src import config
from src.stats import bootstrap_spearman_ci, fdr_correction
from src.plotting import save_viz_data, save_table, ensure_output_dirs


def compute_intercorrelation(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Spearman inter-correlation matrix for IR measures."""
    cols = [c for c in config.INTERCORR_IR_MEASURES if c in df.columns]
    return df[cols].corr(method="spearman")


def compute_domain_correlations(df: pd.DataFrame, *, n_boot: int = 1000) -> pd.DataFrame:
    """Compute Spearman correlations between clinical variables and IR measures."""
    ir_measures = config.FOREST_IR_MEASURES
    ir_cols = [c for c in ir_measures if c in df.columns]

    all_rows = []
    for domain_name, domain_info in config.CLINICAL_DOMAINS.items():
        for clin_col, clin_label in domain_info["vars"].items():
            if clin_col not in df.columns:
                continue
            source = domain_info["source_labels"].get(clin_col, "")
            for ir_col in ir_cols:
                if ir_col not in df.columns:
                    continue
                rho, ci_lo, ci_hi, pval = bootstrap_spearman_ci(df[clin_col], df[ir_col], n_boot=n_boot)
                n = df[[clin_col, ir_col]].dropna().shape[0]
                all_rows.append({
                    "Domain": domain_name,
                    "Clinical Var": clin_label,
                    "Clinical Column": clin_col,
                    "Data Source": source,
                    "IR Column": ir_col,
                    "IR Label": config.IR_MEASURES.get(ir_col, {}).get("label", ir_col),
                    "rho": rho, "ci_low": ci_lo, "ci_high": ci_hi,
                    "pvalue": pval, "n": n,
                })

    result = pd.DataFrame(all_rows)

    # FDR correction
    if len(result) > 0 and "pvalue" in result.columns:
        reject, qvals = fdr_correction(result["pvalue"].values)
        result["qvalue"] = qvals
        result["significant"] = reject

    return result


# ── Runner ────────────────────────────────────────────────────────────────────

def run(output_dir: str = "output", *, n_boot: int = 1000):
    ensure_output_dirs(output_dir)
    data_dir = Path(output_dir) / "data"

    print("Loading HPP cohort...")
    df = pd.read_parquet(data_dir / "hpp_cohort.parquet")

    print("Computing IR inter-correlations (Fig 1B)...")
    corr = compute_intercorrelation(df)
    save_viz_data(corr.reset_index().rename(columns={"index": "measure"}),
                  "fig1b_intercorrelation", output_dir)

    print("Computing clinical domain correlations (Fig 1C)...")
    domain_corrs = compute_domain_correlations(df, n_boot=n_boot)
    save_viz_data(domain_corrs, "fig1c_domain_correlations", output_dir)
    save_table(domain_corrs, "table_s5_fdr_correlations", output_dir)

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    run(output_dir=args.output_dir)
