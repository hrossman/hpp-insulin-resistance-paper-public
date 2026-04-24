"""s05_prediction: CGM -> VAT and Clinical -> VAT prediction models.

Saves the prediction viz_data + SHAP values that ``fig2_cgm_associations.py``
and ``fig_supplementary.py`` consume.

Outputs:
    output/viz_data/fig2b_cgm_vat_scatter.csv
    output/viz_data/fig2c_shap_values.csv
    output/viz_data/fig2c_shap_features.csv
    output/data/vat_prediction_results.csv
    output/data/vat_clinical_prediction.csv
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from src import config
from src.stats import cv_predict, median_impute
from src.plotting import save_viz_data, save_table, ensure_output_dirs


def run_cgm_vat_prediction(df: pd.DataFrame):
    """CGM -> VAT mass prediction with GBR and linear models.

    Also runs a demographics-free ablation (CGM features only, no sex/age)
    so that the "CGM as a sensor" claim has a fair readout that doesn't
    piggy-back on the ~2× sex difference in VAT (item: CGM-only R²
    without sex/age in notes/Notes_17_04_18:00).
    """
    target = "total_scan_vat_mass"
    feature_cols = [c for c in config.ALL_IGLU + ["is_female", "age_years"] if c in df.columns]

    mask = df[[target] + feature_cols].dropna()
    print(f"  CGM prediction: N = {len(mask):,}, {len(feature_cols)} features")

    X = median_impute(mask[feature_cols].values.copy())
    y = mask[target].values

    # GBR
    gbr_preds, gbr_metrics, gbr_model, gbr_folds = cv_predict(X, y, GradientBoostingRegressor, config.GBR_PARAMS)
    gbr_r2 = np.mean([m["r2"] for m in gbr_metrics])
    gbr_rho = np.mean([m["rho"] for m in gbr_metrics])
    print(f"  GBR CV R\u00b2 = {gbr_r2:.3f}, \u03c1 = {gbr_rho:.3f}")

    # Linear
    lr_preds, lr_metrics, _, _ = cv_predict(X, y, LinearRegression, {})
    lr_r2 = np.mean([m["r2"] for m in lr_metrics])
    lr_rho = np.mean([m["rho"] for m in lr_metrics])
    print(f"  Linear CV R\u00b2 = {lr_r2:.3f}, \u03c1 = {lr_rho:.3f}")

    # CGM-only ablation: drop sex and age, keep just the 29 IGLU features.
    cgm_only_cols = [c for c in config.ALL_IGLU if c in mask.columns]
    if cgm_only_cols:
        X_cgm = median_impute(mask[cgm_only_cols].values.copy())
        gbr_cgm_preds, gbr_cgm_metrics, _, _ = cv_predict(
            X_cgm, y, GradientBoostingRegressor, config.GBR_PARAMS)
        cgm_only_r2 = float(np.mean([m["r2"] for m in gbr_cgm_metrics]))
        cgm_only_rho = float(np.mean([m["rho"] for m in gbr_cgm_metrics]))
        print(f"  CGM-only (no sex/age) GBR R\u00b2 = {cgm_only_r2:.3f}, "
              f"\u03c1 = {cgm_only_rho:.3f}")
    else:
        cgm_only_r2 = cgm_only_rho = float("nan")

    # Save the ablation as a one-row supplementary sheet so Results/Discussion
    # can reference a quantitative CGM-only number.
    from src.plotting import save_supplementary
    ablation = pd.DataFrame([{
        "model": "CGM features only (no sex/age)",
        "n": int(len(mask)),
        "n_features": len(cgm_only_cols),
        "gbr_r2": round(cgm_only_r2, 3),
        "gbr_rho": round(cgm_only_rho, 3),
    }, {
        "model": "CGM + sex + age",
        "n": int(len(mask)),
        "n_features": len(feature_cols),
        "gbr_r2": round(float(gbr_r2), 3),
        "gbr_rho": round(float(gbr_rho), 3),
    }])
    save_supplementary(ablation, "cgm_only_vat_prediction", "output")

    pids = mask["participant_id"].values if "participant_id" in mask.columns else np.arange(len(mask))
    results = pd.DataFrame({
        "participant_id": pids,
        "actual": y,
        "gbr_predicted": gbr_preds,
        "linear_predicted": lr_preds,
        "cv_fold": gbr_folds,
    })

    # SHAP (using the final model already trained by cv_predict)
    print("  Computing SHAP values...")
    try:
        import shap
        explainer = shap.TreeExplainer(gbr_model)
        shap_values = explainer.shap_values(X)
        shap_df = pd.DataFrame(shap_values, columns=feature_cols)
    except Exception as e:
        print(f"    SHAP failed: {e}")
        shap_df = pd.DataFrame()

    return results, shap_df, feature_cols, X, y, gbr_model


def run_clinical_vat_prediction(df: pd.DataFrame):
    """Clinical -> VAT prediction (anthropometric and circumference models).

    Per reviewer feedback 2026-04-15 #5: the former "clinic" model
    (sex/age/BP/BMI/weight/height + blood tests) is replaced by a purely
    anthropometric baseline. The "circumference" variant layers waist,
    hip, and waist-to-hip ratio on top.
    """
    target = "total_scan_vat_mass"
    models = {}

    for model_name, feature_list in [
        ("anthropometric", config.ANTHROPOMETRIC_MODEL_FEATURES),
        ("circumference", config.CIRCUMFERENCE_MODEL_FEATURES),
    ]:
        feat_cols = [c for c in feature_list if c in df.columns]
        # Keep all rows with VAT; only drop if ALL features are NaN
        # (matches old repo approach — impute remaining NaNs below)
        mask = df[df[target].notna()].copy()
        mask = mask.dropna(subset=feat_cols, how="all")
        # Impute missing feature values with column medians
        for col in feat_cols:
            if mask[col].isna().any():
                mask[col] = mask[col].fillna(mask[col].median())
        if len(mask) < 50:
            continue
        print(f"  {model_name} model: N = {len(mask):,}, {len(feat_cols)} features")

        X = mask[feat_cols].values
        y = mask[target].values

        gbr_preds, gbr_metrics, gbr_mdl, _ = cv_predict(X, y, GradientBoostingRegressor, config.GBR_PARAMS)
        r2 = np.mean([m["r2"] for m in gbr_metrics])
        rho = np.mean([m["rho"] for m in gbr_metrics])
        print(f"    GBR CV R\u00b2 = {r2:.3f}, \u03c1 = {rho:.3f}")

        lr_preds, lr_metrics, lr_mdl, _ = cv_predict(X, y, LinearRegression, {})
        lr_r2 = np.mean([m["r2"] for m in lr_metrics])
        lr_rho = np.mean([m["rho"] for m in lr_metrics])
        print(f"    Linear CV R\u00b2 = {lr_r2:.3f}, \u03c1 = {lr_rho:.3f}")

        models[model_name] = {
            "n": len(mask), "features": feat_cols,
            "gbr_r2": r2, "gbr_rho": rho,
            "linear_r2": lr_r2, "linear_rho": lr_rho,
            "gbr_model": gbr_mdl, "linear_model": lr_mdl,
        }

    return models


# ── Runner ────────────────────────────────────────────────────────────────────

def run(output_dir: str = "output"):
    ensure_output_dirs(output_dir)
    data_dir = Path(output_dir) / "data"

    print("Loading HPP cohort...")
    df = pd.read_parquet(data_dir / "hpp_cohort.parquet")

    models_dir = Path(output_dir) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # CGM -> VAT
    print("\nCGM -> VAT prediction...")
    results, shap_df, feat_cols, X, y, cgm_gbr_model = run_cgm_vat_prediction(df)
    results.to_csv(data_dir / "vat_prediction_results.csv", index=False)
    save_viz_data(results, "fig2b_cgm_vat_scatter", output_dir)

    if not shap_df.empty:
        save_viz_data(shap_df, "fig2c_shap_values", output_dir)
        # Save raw feature values so beeswarm can be reproduced from viz_data
        features_df = pd.DataFrame(X, columns=feat_cols)
        save_viz_data(features_df, "fig2c_shap_features", output_dir)

        # SHAP feature importance as percentages
        from src.plotting import save_supplementary
        mean_abs_shap = shap_df.abs().mean().sort_values(ascending=False)
        total_shap = mean_abs_shap.sum()
        shap_pct = pd.DataFrame({
            "feature": mean_abs_shap.index,
            "display_name": [config.FEATURE_DISPLAY_NAMES.get(f, f) for f in mean_abs_shap.index],
            "mean_abs_shap": mean_abs_shap.values.round(4),
            "pct_total": (100 * mean_abs_shap.values / total_shap).round(2),
        })
        save_supplementary(shap_pct, "shap_feature_percentages", output_dir)
        print("\n  SHAP feature importance (% of total):")
        for _, row in shap_pct.head(10).iterrows():
            print(f"    {row['display_name']:25s} {row['pct_total']:5.1f}%")

    # Clinical -> VAT
    print("\nClinical -> VAT prediction...")
    clinical_models = run_clinical_vat_prediction(df)

    summary_rows = [
        {"Model": name, "N": info["n"], "Features": len(info["features"]),
         "GBR R2": info["gbr_r2"], "GBR rho": info["gbr_rho"],
         "Linear R2": info["linear_r2"], "Linear rho": info["linear_rho"]}
        for name, info in clinical_models.items()
    ]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(data_dir / "vat_clinical_prediction.csv", index=False)
    save_table(summary, "vat_clinical_models", output_dir)
    print(f"\n  Clinical model summary:\n{summary.to_string(index=False)}")

    # ── Save models ──
    joblib.dump(cgm_gbr_model, models_dir / "cgm_vat_gbr.joblib")
    for name, info in clinical_models.items():
        joblib.dump(info["gbr_model"], models_dir / f"clinical_{name}_gbr.joblib")
        joblib.dump(info["linear_model"], models_dir / f"clinical_{name}_linear.joblib")
    print(f"\n  Models saved to {models_dir}/")

    # ── Seed manifest ──
    import sklearn, scipy
    manifest = {
        "random_state": 42,
        "n_folds": config.N_FOLDS,
        "gbr_params": config.GBR_PARAMS,
        "cgm_prediction_n": len(results),
        "cgm_feature_cols": feat_cols,
        "clinical_models": {
            name: {"n": info["n"], "n_features": len(info["features"]),
                   "gbr_r2": info["gbr_r2"], "linear_r2": info["linear_r2"]}
            for name, info in clinical_models.items()
        },
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "scipy": scipy.__version__,
        },
    }
    with open(data_dir / "s05_seed_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print("  Seed manifest saved.")

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    run(output_dir=args.output_dir)
