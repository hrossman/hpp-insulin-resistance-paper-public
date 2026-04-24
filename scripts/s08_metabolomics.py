"""s08_metabolomics: NMR metabolomics -> IR prediction and discordance discrimination.

Implements Smadar note 6: name most discriminative metabolites, add supp table.

Rendering of Fig 4A/B/C lives in ``scripts/figures/fig4_metabolomics.py``;
this script only saves the underlying viz_data and supplementary tables.

Outputs:
    output/viz_data/fig4a_metabolomics_r2.csv
    output/viz_data/fig4b_metabolomics_shap.csv
    output/viz_data/fig4c_metabolomics_discordance_{group_col}.csv
    output/supplementary/table_sx_discriminative_metabolites.csv
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.ensemble import GradientBoostingRegressor

from src import config
# from src.loading import hpp  # loader excluded from public release
from src.stats import fdr_correction, cv_predict, median_impute, compute_r2, kruskal_feature_test
from src.plotting import (save_viz_data, save_supplementary,
                          ensure_output_dirs)


METABOLOMICS_TARGETS = [
    "total_scan_vat_mass", "mets_ir", "tyg_index", "tyg_bmi_index", "bt_hba1c",
    "tg_hdl_ratio", "waist_circumference", "attenuation_db_cm_mhz", "ag_ratio",
]


def load_nightingale_features(hpp_df):
    """Load Nightingale metabolomics and merge with cohort."""
    nightingale = hpp.load_nightingale()
    if nightingale.empty:
        return pd.DataFrame(), []

    # Merge with cohort
    merged = hpp_df.merge(nightingale, on="participant_id", how="inner")

    # Identify metabolomics feature columns (numeric, not from cohort)
    cohort_cols = set(hpp_df.columns)
    met_cols = [c for c in nightingale.columns
                if c != "participant_id" and c not in cohort_cols
                and merged[c].dtype in ("float64", "int64")]

    # Filter to >= 80% completeness
    met_cols = [c for c in met_cols if merged[c].notna().mean() >= 0.8]
    print(f"  {len(met_cols)} metabolomics features with >= 80% completeness")

    return merged, met_cols


def predict_ir_from_metabolomics(merged, met_cols):
    """GBR prediction of each IR target from NMR metabolomics.

    Returns (results_df, trained_models_dict) where models can be reused for SHAP.
    """
    results = []
    trained_models = {}

    for target in METABOLOMICS_TARGETS:
        if target not in merged.columns:
            continue

        mask = merged[[target] + met_cols].dropna(subset=[target])
        X = median_impute(mask[met_cols].values.copy())
        y = mask[target].values

        preds, fold_metrics, final_model, _ = cv_predict(
            X, y, GradientBoostingRegressor, config.GBR_PARAMS, n_folds=config.N_FOLDS)

        r2 = compute_r2(y, preds)
        rho, _ = sp_stats.spearmanr(y[~np.isnan(preds)], preds[~np.isnan(preds)])

        label = config.IR_MEASURES.get(target, {}).get("label", target)
        results.append({"target": target, "label": label, "r2": r2, "rho": rho, "n": len(y)})
        trained_models[target] = (final_model, X, y)
        print(f"    {label}: R\u00b2 = {r2:.3f}, \u03c1 = {rho:.3f} (N={len(y)})")

    return pd.DataFrame(results), trained_models


def compute_shap_top_features(trained_models, met_cols):
    """Compute SHAP importance reusing models from predict_ir_from_metabolomics."""
    all_shap_rows = []

    for target, (model, X, y) in trained_models.items():
        try:
            import shap
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X)
            importance = np.abs(shap_vals).mean(axis=0)
        except Exception:
            importance = model.feature_importances_

        target_label = config.IR_MEASURES.get(target, {}).get("label", target)
        for i, col in enumerate(met_cols):
            all_shap_rows.append({
                "target": target, "target_label": target_label,
                "metabolite": col, "mean_abs_shap": importance[i],
            })

    return pd.DataFrame(all_shap_rows)


def discriminate_discordance(merged, met_cols, discordance_groups, group_col):
    """Test whether metabolites discriminate discordance groups (Smadar note 6)."""
    merged_with_groups = merged.merge(
        discordance_groups[["participant_id", group_col]],
        on="participant_id", how="inner",
    )
    merged_with_groups = merged_with_groups.dropna(subset=[group_col])

    if merged_with_groups[group_col].nunique() < 2:
        return pd.DataFrame()

    result = kruskal_feature_test(merged_with_groups, group_col, met_cols, fdr=True)
    return result.sort_values("pvalue") if len(result) > 0 else result


# ── Runner ────────────────────────────────────────────────────────────────────

def run(output_dir: str = "output"):
    ensure_output_dirs(output_dir)
    data_dir = Path(output_dir) / "data"

    print("Loading HPP cohort...")
    hpp_df = pd.read_parquet(data_dir / "hpp_cohort.parquet")

    print("Loading Nightingale metabolomics...")
    merged, met_cols = load_nightingale_features(hpp_df)
    if merged.empty:
        print("  No metabolomics data available. Skipping.")
        return

    print(f"  Merged: {len(merged)} participants, {len(met_cols)} metabolomics features")

    # ── Imputation statistics ───────────────────────────────────────────────
    met_matrix = merged[met_cols]
    total_cells = met_matrix.shape[0] * met_matrix.shape[1]
    nan_per_feature = met_matrix.isna().sum()
    total_nan = nan_per_feature.sum()
    pct_missing = 100 * total_nan / total_cells if total_cells else 0
    print(f"\n  Imputation stats: {total_nan:,} missing values out of "
          f"{total_cells:,} cells ({pct_missing:.2f}%)")
    print(f"    Features with any missing: {(nan_per_feature > 0).sum()} / {len(met_cols)}")

    impute_stats = pd.DataFrame({
        "metabolite": met_cols,
        "n_total": met_matrix.shape[0],
        "n_missing": nan_per_feature.values,
        "pct_missing": (100 * nan_per_feature / met_matrix.shape[0]).values.round(2),
    }).sort_values("n_missing", ascending=False)
    impute_stats_summary = pd.DataFrame([{
        "n_participants": met_matrix.shape[0],
        "n_metabolites": len(met_cols),
        "total_cells": total_cells,
        "total_missing": int(total_nan),
        "pct_missing": round(pct_missing, 2),
        "features_with_missing": int((nan_per_feature > 0).sum()),
    }])
    save_supplementary(impute_stats, "metabolomics_imputation_stats", output_dir)
    save_supplementary(impute_stats_summary, "metabolomics_imputation_summary", output_dir)

    # Predict IR from metabolomics
    print("\nPredicting IR from metabolomics...")
    pred_results, trained_models = predict_ir_from_metabolomics(merged, met_cols)
    save_viz_data(pred_results, "fig4a_metabolomics_r2", output_dir)

    # Save metabolomics models
    models_dir = Path(output_dir) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for target, (model, _, _) in trained_models.items():
        joblib.dump(model, models_dir / f"nmr_{target}_gbr.joblib")
    print(f"\n  NMR models saved to {models_dir}/")

    # SHAP importance (reuses trained models)
    print("\nComputing SHAP feature importance...")
    shap_df = compute_shap_top_features(trained_models, met_cols)
    save_viz_data(shap_df, "fig4b_metabolomics_shap", output_dir)

    # Top metabolites per target (Smadar note 6)
    top_mets = (shap_df.groupby("target")
                .apply(lambda x: x.nlargest(10, "mean_abs_shap"), include_groups=False)
                .reset_index(drop=True))
    save_supplementary(top_mets, "table_sx_discriminative_metabolites", output_dir)
    print(f"\n  Top discriminative metabolites saved ({len(top_mets)} entries)")

    # Discordance discrimination
    disc_path = data_dir / "discordance_groups.csv"
    if disc_path.exists():
        print("\nTesting metabolomics discordance discrimination...")
        disc_groups = pd.read_csv(disc_path)

        for group_col in ["group_vat_bmi", "group_vat_hba1c"]:
            if group_col not in disc_groups.columns:
                continue
            disc_result = discriminate_discordance(merged, met_cols, disc_groups, group_col)
            if not disc_result.empty:
                n_sig = disc_result["significant"].sum() if "significant" in disc_result.columns else 0
                print(f"    {group_col}: {n_sig}/{len(disc_result)} metabolites FDR-significant")
                save_viz_data(disc_result, f"fig4c_metabolomics_discordance_{group_col}", output_dir)

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    run(output_dir=args.output_dir)
