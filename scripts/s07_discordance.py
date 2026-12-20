"""s07_discordance: VAT vs BMI/HbA1c discordance via residual approach.

Primary method: Residual-based (Kuk et al. 2006, Obesity Research;
Janssen et al. 2004, Am J Clin Nutr). Regress VAT on BMI (or HbA1c)
separately by sex, classify individuals by ±1 SD of residuals.

Sensitivity: Clinical threshold approach (BMI < 25, HbA1c < 5.7, VAT tertiles).

Outputs:
    output/data/discordance_groups.csv
    output/viz_data/fig3a_vat_bmi.csv
    output/viz_data/fig3b_vat_hba1c.csv
    output/supplementary/discordance_sensitivity_thresholds.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src import config
from src.stats import kruskal_feature_test
from src.plotting import (save_viz_data, save_supplementary,
                          ensure_output_dirs)


# ── Radar chart data for figure scripts ─────────────────────────────────────

def compute_radar_data(df, group_col, feature_cols, output_dir, viz_name):
    """Compute z-scored group means for radar chart and save viz_data.

    Saves CSV with columns: variable, variable_label, group, z_mean, z_se, n
    """
    rows = []
    groups = sorted(df[group_col].dropna().unique())
    label_map = {**{c: info["label"] for c, info in config.IR_MEASURES.items()},
                 **config.RADAR_VARIABLES}
    for feat in feature_cols:
        if feat not in df.columns:
            continue
        all_vals = df[feat].dropna()
        full_mean, full_std = all_vals.mean(), all_vals.std()
        if full_std == 0 or len(all_vals) < 10:
            continue
        label = label_map.get(feat, feat)
        for group in groups:
            vals = df.loc[df[group_col] == group, feat].dropna()
            if len(vals) == 0:
                continue
            z_mean = (vals.mean() - full_mean) / full_std
            z_se = vals.std() / np.sqrt(len(vals)) / full_std
            rows.append({
                "variable": feat, "variable_label": label,
                "group": group, "z_mean": z_mean, "z_se": z_se, "n": len(vals),
            })
    result = pd.DataFrame(rows)
    save_viz_data(result, viz_name, output_dir)
    return result


# ── Primary: Residual-based discordance (Kuk 2006, Janssen 2004) ─────────────

def assign_residual_groups(df, regressor_col, group_labels, axis_label=None,
                           threshold=1.0):
    """Regress VAT on regressor_col by sex, classify by ±threshold SD residual.

    Parameters
    ----------
    df : DataFrame with total_scan_vat_mass, gender, and regressor_col.
    regressor_col : column to regress VAT on (e.g. "bmi", "bt_hba1c").
    group_labels : dict with "high", "expected", "low" → group name strings.
    axis_label : short name for output columns (default: regressor_col).
    threshold : SD cutoff for group assignment (default 1.0).

    Returns df with new columns:
        vat_{axis}_residual  (z-scored residual)
        group_vat_{axis}     (categorical group assignment)
    """
    axis = axis_label or regressor_col
    resid_col = f"vat_{axis}_residual"
    group_col = f"group_vat_{axis}"
    df = df.copy()
    df[resid_col] = np.nan
    # Object dtype so the upcoming string label assignments don't trigger pandas
    # FutureWarning about coercing strings into a float64 column.
    df[group_col] = pd.Series(pd.NA, index=df.index, dtype="object")

    reg_params = []  # store per-sex regression params for scatter plots
    for sex in ["m", "f"]:
        mask = (df["gender"].str.lower().str.startswith(sex)
                & df[regressor_col].notna()
                & df["total_scan_vat_mass"].notna())
        if mask.sum() < 30:
            continue
        X = df.loc[mask, [regressor_col]].values
        y = df.loc[mask, "total_scan_vat_mass"].values
        model = LinearRegression().fit(X, y)
        resid = y - model.predict(X)
        resid_z = resid / resid.std()

        df.loc[mask, resid_col] = resid_z
        idx = df.index[mask]
        df.loc[idx[resid_z > threshold], group_col] = group_labels["high"]
        df.loc[idx[(resid_z >= -threshold) & (resid_z <= threshold)], group_col] = group_labels["expected"]
        df.loc[idx[resid_z < -threshold], group_col] = group_labels["low"]

        reg_params.append({
            "sex": "Male" if sex == "m" else "Female",
            "slope": float(model.coef_[0]),
            "intercept": float(model.intercept_),
            "resid_sd": float(resid.std()),
        })

    df.attrs[f"_reg_params_{axis}"] = reg_params
    return df


# ── Sensitivity: Clinical threshold approach ─────────────────────────────────

def _assign_vat_tertile(df):
    """Assign sex-specific VAT tertiles (1=low, 2=mid, 3=high)."""
    df = df.copy()
    df["vat_tertile"] = np.nan
    for sex in ["Male", "Female"]:
        mask = df["gender"].str.lower().str.startswith(sex[0].lower())
        vals = df.loc[mask, "total_scan_vat_mass"]
        t1 = vals.quantile(1 / 3)
        t2 = vals.quantile(2 / 3)
        df.loc[mask & (vals <= t1), "vat_tertile"] = 1
        df.loc[mask & (vals > t1) & (vals <= t2), "vat_tertile"] = 2
        df.loc[mask & (vals > t2), "vat_tertile"] = 3
    return df


def _sensitivity_clinical_thresholds(df):
    """Clinical threshold discordance: BMI 18.5-25, HbA1c < 5.7, VAT tertiles."""
    df = _assign_vat_tertile(df)

    bmi_lo, bmi_hi = config.DISCORDANCE_THRESHOLDS["bmi_normal_range"]
    hba1c_thresh = config.DISCORDANCE_THRESHOLDS["hba1c_prediabetic_threshold"]

    normal_bmi = (df["bmi"] >= bmi_lo) & (df["bmi"] < bmi_hi)
    high_bmi = df["bmi"] >= 30
    high_vat = df["vat_tertile"] == 3
    low_vat = df["vat_tertile"] == 1
    normal_hba1c = df["bt_hba1c"] < hba1c_thresh
    prediabetic = df["bt_hba1c"] >= hba1c_thresh

    out = df[["participant_id"]].copy()

    out["thresh_group_vat_bmi"] = pd.Series(index=out.index, dtype="object")
    out.loc[normal_bmi & low_vat, "thresh_group_vat_bmi"] = "Concordant Low"
    out.loc[high_bmi & high_vat, "thresh_group_vat_bmi"] = "Concordant High"
    out.loc[normal_bmi & high_vat, "thresh_group_vat_bmi"] = "TOFI"
    out.loc[high_bmi & low_vat, "thresh_group_vat_bmi"] = "MHO"

    out["thresh_group_vat_hba1c"] = pd.Series(index=out.index, dtype="object")
    out.loc[normal_hba1c & low_vat, "thresh_group_vat_hba1c"] = "Concordant Low"
    out.loc[prediabetic & high_vat, "thresh_group_vat_hba1c"] = "Concordant High"
    out.loc[normal_hba1c & high_vat, "thresh_group_vat_hba1c"] = "Hidden IR"
    out.loc[prediabetic & low_vat, "thresh_group_vat_hba1c"] = "Glycemic Only"

    return out


# ── Shared comparison & plotting ─────────────────────────────────────────────

def compare_groups(df, group_col, feature_cols):
    """Compare features across discordance groups using Kruskal-Wallis."""
    return kruskal_feature_test(df, group_col, feature_cols, fdr=True)


def save_residual_scatter_data(df, regressor_col, group_col, axis_label,
                               output_dir):
    """Save per-participant scatter data + regression params for Fig 3A/B."""
    resid_col = f"vat_{axis_label}_residual"
    sub = df.dropna(subset=[regressor_col, "total_scan_vat_mass", group_col]).copy()

    scatter = sub[["participant_id", regressor_col, "total_scan_vat_mass",
                    resid_col, group_col, "gender"]].rename(columns={
        regressor_col: "regressor",
        "total_scan_vat_mass": "vat_mass",
        resid_col: "residual_z",
        group_col: "group",
    })
    scatter["sex"] = scatter["gender"].str.lower().str[0].map({"m": "Male", "f": "Female"})
    scatter = scatter.drop(columns=["gender", "participant_id"])

    # Append regression params as metadata rows (sex, slope, intercept, resid_sd)
    reg_params = df.attrs.get(f"_reg_params_{axis_label}", [])
    params_df = pd.DataFrame(reg_params)

    save_viz_data(scatter, f"fig3_scatter_vat_{axis_label}", output_dir)
    save_viz_data(params_df, f"fig3_scatter_vat_{axis_label}_params", output_dir)


# ── Runner ────────────────────────────────────────────────────────────────────

def run(output_dir="output"):
    ensure_output_dirs(output_dir)
    data_dir = Path(output_dir) / "data"

    print("Loading HPP cohort...")
    df = pd.read_parquet(data_dir / "hpp_cohort.parquet")
    df_valid = df.dropna(subset=["total_scan_vat_mass", "gender"])
    print(f"  N with VAT: {len(df_valid):,}")

    # ── Primary: Residual-based discordance ──────────────────────────────────
    print("\n── Primary: Residual-based discordance (Kuk 2006, Janssen 2004) ──")

    # VAT ~ BMI residuals
    # Group names per reviewer feedback 2026-04-15 #6: labels now directly
    # describe the construct (sign of the residual) rather than legacy
    # clinical shorthand ("Excess VAT" / "Expected VAT" / "Deficit VAT").
    print("\nVAT vs BMI (residual approach)...")
    df_valid = assign_residual_groups(
        df_valid, "bmi",
        {"high": "VAT Above BMI-Expected",
         "expected": "VAT BMI-Expected",
         "low": "VAT Below BMI-Expected"},
        axis_label="bmi",
    )
    print(f"  {df_valid['group_vat_bmi'].value_counts().to_dict()}")

    # VAT ~ HbA1c residuals
    print("VAT vs HbA1c (residual approach)...")
    df_valid = assign_residual_groups(
        df_valid, "bt_hba1c",
        {"high": "VAT Above HbA1c-Expected",
         "expected": "VAT HbA1c-Expected",
         "low": "VAT Below HbA1c-Expected"},
        axis_label="hba1c",
    )
    print(f"  {df_valid['group_vat_hba1c'].value_counts().to_dict()}")

    # Save scatter data for Figure 3A/B residual plots
    print("\nSaving residual scatter viz_data for Figure 3A/B...")
    save_residual_scatter_data(df_valid, "bmi", "group_vat_bmi", "bmi", output_dir)
    save_residual_scatter_data(df_valid, "bt_hba1c", "group_vat_hba1c", "hba1c", output_dir)

    # Save discordance groups
    group_cols = ["participant_id", "group_vat_bmi", "group_vat_hba1c",
                  "vat_bmi_residual", "vat_hba1c_residual"]
    df_valid[[c for c in group_cols if c in df_valid.columns]].to_csv(
        data_dir / "discordance_groups.csv", index=False)

    # ── Compare metabolic profiles ───────────────────────────────────────────
    # Per Figure_notes_15_04 #4: drop attenuation_db_cm_mhz from the Fig 3A/B
    # bar plots — its raw units differ
    # from those of the other features. Attenuation remains
    # in the z-scored small-multiples forest (Fig 3C/D) via RADAR_VARIABLES.
    compare_feats = [
        "mets_ir", "tyg_index", "tyg_bmi_index", "tg_hdl_ratio", "lap_index",
        "bt_triglycerides", "bt_hdl_cholesterol",
        "sbp", "dbp", "bt_alt", "bt_ggt",
        "total_scan_vat_mass", "bmi", "bt_hba1c",
        "imt_mean", "odi", "ahi",
    ]

    # VAT-BMI comparison
    print("\nComparing VAT-BMI residual discordant groups...")
    bmi_comp = compare_groups(df_valid, "group_vat_bmi", compare_feats)
    save_viz_data(bmi_comp, "fig3a_vat_bmi", output_dir)

    # VAT-HbA1c comparison
    print("Comparing VAT-HbA1c residual discordant groups...")
    hba1c_comp = compare_groups(df_valid, "group_vat_hba1c", compare_feats)
    save_viz_data(hba1c_comp, "fig3b_vat_hba1c", output_dir)

    # ── Radar chart data (for modular figure scripts) ──────────────────────
    radar_feats = [f for f in config.RADAR_VARIABLES if f in df_valid.columns]
    print("\nSaving radar chart viz_data...")
    compute_radar_data(df_valid, "group_vat_bmi", radar_feats,
                       output_dir, "fig3c_radar_vat_bmi")
    compute_radar_data(df_valid, "group_vat_hba1c", radar_feats,
                       output_dir, "fig3d_radar_vat_hba1c")

    # ── Sensitivity: Clinical thresholds ─────────────────────────────────────
    print("\n── Sensitivity: Clinical threshold approach ──")
    thresh_groups = _sensitivity_clinical_thresholds(df_valid)
    save_supplementary(thresh_groups, "discordance_sensitivity_thresholds", output_dir)
    for col in ["thresh_group_vat_bmi", "thresh_group_vat_hba1c"]:
        print(f"  {col}: {thresh_groups[col].value_counts().to_dict()}")

    # Per Figure_notes_15_04: also save a group-count summary (mirroring the
    # SD=2 summary) so Supplementary Table S6 can render a concise group
    # breakdown in full_paper.md rather than a row-level file.
    thresh_summary = []
    for axis, col in [("bmi", "thresh_group_vat_bmi"),
                       ("hba1c", "thresh_group_vat_hba1c")]:
        total = thresh_groups[col].notna().sum()
        for group, n in thresh_groups[col].value_counts().items():
            thresh_summary.append({
                "axis": axis, "group": group, "n": int(n),
                "pct": round(100 * n / total, 1) if total else 0.0,
            })
    thresh_summary_df = pd.DataFrame(thresh_summary)
    save_supplementary(thresh_summary_df, "discordance_sensitivity_thresholds_summary",
                       output_dir)

    # Save viz_data for Supplementary Figure S7 (clinical threshold sensitivity).
    # Per Figure_notes_15_04 #8: render as grouped bar plots in fig_supplementary.
    df_thresh = df_valid.merge(thresh_groups, on="participant_id", how="left")
    for col, viz_name in [
        ("thresh_group_vat_bmi", "fig_s7a_thresh_vat_bmi"),
        ("thresh_group_vat_hba1c", "fig_s7b_thresh_vat_hba1c"),
    ]:
        tdf = df_thresh.dropna(subset=[col])
        if len(tdf) >= 30:
            comp = compare_groups(tdf, col, compare_feats)
            save_viz_data(comp, viz_name, output_dir)

    # ── Cross-discordance ────────────────────────────────────────────────────
    cross = df_valid.dropna(subset=["group_vat_bmi", "group_vat_hba1c"])
    if len(cross) > 0:
        print(f"\nCross-discordance ({len(cross)} with both groups):")
        print(pd.crosstab(cross["group_vat_bmi"], cross["group_vat_hba1c"]))

    # ── Sensitivity: SD=2 residual discordance ──────────────────────────────
    print("\n── Sensitivity: SD=2 residual discordance ──")
    df_sd2 = df_valid.copy()

    df_sd2 = assign_residual_groups(
        df_sd2, "bmi",
        {"high": "VAT Above BMI-Expected",
         "expected": "VAT BMI-Expected",
         "low": "VAT Below BMI-Expected"},
        axis_label="bmi_sd2", threshold=2.0,
    )
    print(f"  VAT-BMI (SD=2): {df_sd2['group_vat_bmi_sd2'].value_counts().to_dict()}")

    df_sd2 = assign_residual_groups(
        df_sd2, "bt_hba1c",
        {"high": "VAT Above HbA1c-Expected",
         "expected": "VAT HbA1c-Expected",
         "low": "VAT Below HbA1c-Expected"},
        axis_label="hba1c_sd2", threshold=2.0,
    )
    print(f"  VAT-HbA1c (SD=2): {df_sd2['group_vat_hba1c_sd2'].value_counts().to_dict()}")

    sd2_summary = []
    for axis in ["bmi_sd2", "hba1c_sd2"]:
        col = f"group_vat_{axis}"
        for group, n in df_sd2[col].value_counts().items():
            sd2_summary.append({"axis": axis, "group": group, "n": n,
                                "pct": round(100 * n / df_sd2[col].notna().sum(), 1)})
    sd2_df = pd.DataFrame(sd2_summary)
    save_supplementary(sd2_df, "discordance_sensitivity_sd2", output_dir)

    # Compare SD=2 groups on metabolic features.
    # Per Figure_notes_15_04 #8: also save viz_data so fig_supplementary.py
    # can render Supplementary Figure S8 (±2 SD residual sensitivity).
    for axis, col in [("bmi_sd2", "group_vat_bmi_sd2"),
                       ("hba1c_sd2", "group_vat_hba1c_sd2")]:
        comp = compare_groups(df_sd2, col, compare_feats)
        if not comp.empty:
            save_supplementary(comp, f"discordance_sd2_comparison_{axis}", output_dir)
            save_viz_data(comp, f"fig_s8_{axis}", output_dir)

    # ── Screening-invisible analysis ────────────────────────────────────────
    print("\n── Screening-invisible analysis ──")
    # Among residual-discordant individuals, how many have normal BMI AND
    # normal HbA1c — i.e. would be invisible to conventional screening?
    bmi_normal_thresh = config.DISCORDANCE_THRESHOLDS["bmi_normal_range"][1]
    hba1c_normal_thresh = config.DISCORDANCE_THRESHOLDS["hba1c_prediabetic_threshold"]

    # Assign VAT tertiles for "high VAT" definition
    df_valid = _assign_vat_tertile(df_valid)

    screening_rows = []
    for group_col, group_name, axis_name in [
        ("group_vat_bmi", "VAT Above BMI-Expected", "VAT-BMI"),
        ("group_vat_hba1c", "VAT Above HbA1c-Expected", "VAT-HbA1c"),
    ]:
        discordant = df_valid[df_valid[group_col] == group_name].copy()
        n_total = len(discordant)
        if n_total == 0:
            continue

        normal_bmi = discordant["bmi"] < bmi_normal_thresh
        normal_hba1c = discordant["bt_hba1c"] < hba1c_normal_thresh
        high_vat = discordant["vat_tertile"] == 3

        n_normal_bmi = int(normal_bmi.sum())
        n_normal_hba1c = int(normal_hba1c.sum())
        invisible = discordant[normal_bmi & normal_hba1c]
        invisible_high_vat = discordant[normal_bmi & normal_hba1c & high_vat]

        # Per reviewer feedback 2026-04-15 #7: report per-criterion counts
        # (normal BMI alone, normal HbA1c alone) alongside the intersection
        # so the results paragraph in 05_discordance.md can cite them.
        print(f"  {axis_name} '{group_name}' (N={n_total}):")
        print(f"    Normal BMI (<{bmi_normal_thresh}):           "
              f"{n_normal_bmi} ({100*n_normal_bmi/n_total:.1f}%)")
        print(f"    Normal HbA1c (<{hba1c_normal_thresh}):       "
              f"{n_normal_hba1c} ({100*n_normal_hba1c/n_total:.1f}%)")
        print(f"    Both normal BMI + normal HbA1c:              "
              f"{len(invisible)} ({100*len(invisible)/n_total:.1f}%)")
        print(f"    Both normal + top VAT tertile:               "
              f"{len(invisible_high_vat)} ({100*len(invisible_high_vat)/n_total:.1f}%)")

        screening_rows.append({
            "axis": axis_name, "discordant_group": group_name,
            "n_discordant": n_total,
            "n_normal_bmi": n_normal_bmi,
            "pct_normal_bmi": round(100 * n_normal_bmi / n_total, 1),
            "n_normal_hba1c": n_normal_hba1c,
            "pct_normal_hba1c": round(100 * n_normal_hba1c / n_total, 1),
            "n_normal_bmi_and_hba1c": len(invisible),
            "pct_normal_bmi_and_hba1c": round(100 * len(invisible) / n_total, 1),
            "n_invisible_high_vat": len(invisible_high_vat),
            "pct_invisible_high_vat": round(100 * len(invisible_high_vat) / n_total, 1),
            "invisible_mean_age": round(invisible["age_years"].mean(), 1) if len(invisible) else None,
            "invisible_mean_bmi": round(invisible["bmi"].mean(), 1) if len(invisible) else None,
            "invisible_mean_hba1c": round(invisible["bt_hba1c"].mean(), 1) if len(invisible) else None,
            "invisible_mean_vat": round(invisible["total_scan_vat_mass"].mean(), 0) if len(invisible) else None,
        })

    screening_df = pd.DataFrame(screening_rows)
    save_supplementary(screening_df, "screening_invisible", output_dir)

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    run(output_dir=args.output_dir)
