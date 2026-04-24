"""s06_validation: PNP3 external validation, matched cohort, IR vs HOMA-IR.

Implements:
- CGM-IR correlation replication (full HPP vs PNP3)
- Matched HPP cohort (exact sex, NN on age/BMI/HbA1c) for PNP3 comparison
- CGM-IR replication in matched HPP vs PNP3
- IR surrogates vs HOMA-IR (PNP3) and vs VAT (matched HPP) — supplementary

Replication scatter rendering lives in ``scripts/figures/fig2_cgm_associations.py``;
this script saves the underlying viz_data and the supplementary IR-vs-reference
side-by-side panel.

Outputs:
    output/viz_data/fig2d_pnp3_replication.csv
    output/viz_data/fig2d_matched_replication.csv
    output/tables/table_sx_pnp3_vs_matched_hpp.csv
    output/supplementary/fig_sx_pnp3_ir_homa.csv
    output/supplementary/fig_sx_matched_hpp_ir_vat.csv
    output/supplementary/table_sx_correlation_pairs.csv
    output/panels/fig_sx_ir_homa_comparison.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.preprocessing import StandardScaler

from src import config
from src.stats import pairwise_spearman, format_pvalue
from src.plotting import (pub_style, save_fig, save_viz_data, save_table,
                          save_supplementary, ensure_output_dirs)


def compute_cohort_correlations(df, cgm_cols, ir_cols):
    """Compute all CGM x IR Spearman correlations for a cohort."""
    result = pairwise_spearman(df, cgm_cols, ir_cols)
    return result.rename(columns={"col_a": "cgm_metric", "col_b": "ir_measure"})


def compare_effect_sizes(hpp_corrs, pnp3_corrs):
    """Merge HPP and PNP3 correlations for replication analysis."""
    merged = hpp_corrs.merge(
        pnp3_corrs, on=["cgm_metric", "ir_measure"], suffixes=("_hpp", "_pnp3"),
    )
    merged["direction_aligned"] = np.sign(merged["rho_hpp"]) == np.sign(merged["rho_pnp3"])
    return merged


_CHARACTERISTIC_CONTINUOUS = [
    ("age_years", "Age (years)"),
    ("bmi", "BMI (kg/m\u00b2)"),
    ("waist_circumference", "Waist circumference (cm)"),
    ("bt_hba1c", "HbA1c (%)"),
    ("bt_glucose", "Fasting glucose (mg/dL)"),
    ("bt_triglycerides", "Triglycerides (mg/dL)"),
    ("bt_hdl_cholesterol", "HDL cholesterol (mg/dL)"),
    ("homa_ir", "HOMA-IR"),
    ("sbp", "Systolic BP (mmHg)"),
    ("dbp", "Diastolic BP (mmHg)"),
    ("total_scan_vat_mass", "DEXA VAT mass (g)"),
]


def _is_female_mask(df):
    """Return a boolean Series marking female participants."""
    if "gender" not in df.columns:
        return pd.Series(False, index=df.index)
    if df["gender"].dtype in ("int64", "float64"):
        return df["gender"] == 0
    return df["gender"].str.lower().str.startswith("f").fillna(False)


def build_cohort_characteristics(df):
    """Build population characteristics table for a single cohort."""
    rows = [{"Variable": "N", "Value": f"{len(df):,}"}]

    if "gender" in df.columns:
        female = _is_female_mask(df)
        n_f = int(female.sum())
        n_m = int((~female).sum())
        rows.append({"Variable": "Female", "Value": f"{n_f} ({100 * n_f / len(df):.1f}%)"})
        rows.append({"Variable": "Male",   "Value": f"{n_m} ({100 * n_m / len(df):.1f}%)"})

    for col, label in _CHARACTERISTIC_CONTINUOUS:
        if col not in df.columns:
            continue
        vals = df[col].dropna()
        if len(vals) == 0:
            continue
        rows.append({"Variable": label, "Value": f"{vals.mean():.1f} ({vals.std():.1f})"})

    if "bmi" in df.columns:
        bmi = df["bmi"].dropna()
        rows.append({"Variable": "BMI < 25 (normal)",
                     "Value": f"{(bmi < 25).sum()} ({100 * (bmi < 25).mean():.1f}%)"})
        rows.append({"Variable": "BMI 25-30 (overweight)",
                     "Value": f"{((bmi >= 25) & (bmi < 30)).sum()} "
                              f"({100 * ((bmi >= 25) & (bmi < 30)).mean():.1f}%)"})
        rows.append({"Variable": "BMI >= 30 (obese)",
                     "Value": f"{(bmi >= 30).sum()} ({100 * (bmi >= 30).mean():.1f}%)"})

    return pd.DataFrame(rows)


def build_pnp3_vs_matched_hpp(pnp3_df: pd.DataFrame,
                              matched_hpp_df: pd.DataFrame) -> pd.DataFrame:
    """Merged characteristics table for PNP3 vs matched HPP with p-values.

    Per reviewer feedback 2026-04-15 #3: replaces the previously separate
    ``table_sx_pnp3_characteristics.csv`` and
    ``table_sx_matched_hpp_characteristics.csv``. Continuous variables
    use Welch's t-test; categorical proportions (female, BMI bands)
    use χ² on a 2×k contingency table. P-values are formatted via
    :func:`src.stats.format_pvalue` (``<0.05`` vs 3 sig figs).
    """
    def _fmt_mean_sd(vals):
        vals = pd.Series(vals).dropna()
        if len(vals) == 0:
            return ""
        return f"{vals.mean():.1f} ({vals.std():.1f})"

    def _fmt_count_pct(mask, denom):
        n = int(mask.sum()) if denom else 0
        return f"{n} ({100 * n / denom:.1f}%)" if denom else "0"

    rows = [{
        "Variable": "N",
        "Matched HPP": f"{len(matched_hpp_df):,}",
        "PNP3": f"{len(pnp3_df):,}",
        "P-value": "",
    }]

    # Sex / female proportion (categorical).
    if "gender" in pnp3_df.columns and "gender" in matched_hpp_df.columns:
        fem_hpp = _is_female_mask(matched_hpp_df)
        fem_pnp3 = _is_female_mask(pnp3_df)
        n_fem_hpp, n_fem_pnp3 = int(fem_hpp.sum()), int(fem_pnp3.sum())
        n_hpp, n_pnp3 = len(matched_hpp_df), len(pnp3_df)
        table = np.array([[n_fem_hpp, n_hpp - n_fem_hpp],
                          [n_fem_pnp3, n_pnp3 - n_fem_pnp3]])
        try:
            _, p, _, _ = sp_stats.chi2_contingency(table)
        except ValueError:
            p = np.nan
        rows.append({
            "Variable": "Female",
            "Matched HPP": _fmt_count_pct(fem_hpp, n_hpp),
            "PNP3": _fmt_count_pct(fem_pnp3, n_pnp3),
            "P-value": format_pvalue(p),
        })

    # Continuous variables: Welch's t-test.
    for col, label in _CHARACTERISTIC_CONTINUOUS:
        if col not in pnp3_df.columns or col not in matched_hpp_df.columns:
            continue
        hpp_vals = matched_hpp_df[col].dropna()
        pnp3_vals = pnp3_df[col].dropna()
        if len(hpp_vals) == 0 and len(pnp3_vals) == 0:
            continue
        if len(hpp_vals) >= 3 and len(pnp3_vals) >= 3:
            _, p = sp_stats.ttest_ind(hpp_vals, pnp3_vals, equal_var=False)
        else:
            p = np.nan
        rows.append({
            "Variable": label,
            "Matched HPP": _fmt_mean_sd(hpp_vals),
            "PNP3": _fmt_mean_sd(pnp3_vals),
            "P-value": format_pvalue(p),
        })

    # BMI categorical bands.
    if "bmi" in pnp3_df.columns and "bmi" in matched_hpp_df.columns:
        bmi_hpp = matched_hpp_df["bmi"].dropna()
        bmi_pnp3 = pnp3_df["bmi"].dropna()
        n_hpp, n_pnp3 = len(bmi_hpp), len(bmi_pnp3)
        bands = [
            ("BMI < 25 (normal)",     bmi_hpp < 25,
             bmi_pnp3 < 25),
            ("BMI 25-30 (overweight)", (bmi_hpp >= 25) & (bmi_hpp < 30),
             (bmi_pnp3 >= 25) & (bmi_pnp3 < 30)),
            ("BMI >= 30 (obese)",     bmi_hpp >= 30,
             bmi_pnp3 >= 30),
        ]
        for label, mask_hpp, mask_pnp3 in bands:
            n_h, n_p = int(mask_hpp.sum()), int(mask_pnp3.sum())
            table = np.array([[n_h, n_hpp - n_h],
                              [n_p, n_pnp3 - n_p]])
            try:
                _, p, _, _ = sp_stats.chi2_contingency(table)
            except ValueError:
                p = np.nan
            rows.append({
                "Variable": label,
                "Matched HPP": _fmt_count_pct(mask_hpp, n_hpp),
                "PNP3": _fmt_count_pct(mask_pnp3, n_pnp3),
                "P-value": format_pvalue(p),
            })

    return pd.DataFrame(rows)


def compute_ir_reference_correlations(df, reference_col):
    """Compute IR surrogates vs a reference measure (HOMA-IR or VAT)."""
    ir_cols = [c for c in config.IR_MEASURES if c in df.columns and c != reference_col]
    rows = []
    for col in ir_cols:
        mask = df[[reference_col, col]].dropna()
        if len(mask) < 10:
            continue
        rho, p = sp_stats.spearmanr(mask[reference_col], mask[col])
        rows.append({
            "IR Measure": config.IR_MEASURES.get(col, {}).get("label", col),
            "Column": col, "rho": rho, "pvalue": p, "n": len(mask),
        })
    return pd.DataFrame(rows).sort_values("rho", ascending=False, key=abs)


# ── Matched cohort ───────────────────────────────────────────────────────────

def _smd(a: pd.Series, b: pd.Series) -> float:
    """Standardized mean difference with pooled SD; 0 if pool is degenerate."""
    a = pd.Series(a).dropna().astype(float)
    b = pd.Series(b).dropna().astype(float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    sd_pool = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    if sd_pool == 0 or np.isnan(sd_pool):
        return 0.0
    return abs(a.mean() - b.mean()) / sd_pool


def create_matched_cohort_11(hpp_df, pnp3_df, match_vars, caliper_sd=0.2):
    """1:1 greedy nearest-neighbor matching with caliper, exact on sex,
    standardized Euclidean distance on continuous variables, without
    replacement. PNP3 participants without a match inside the caliper
    are dropped — we prefer a smaller, truly-balanced pair than a
    larger but mis-matched one (item 6 in notes/Notes_17_04_18:00).

    Scaler is fitted on the combined (HPP ∪ PNP3) distribution so SDs
    reflect the joint spread. Caliper is expressed in per-variable SD
    and scaled by sqrt(#match_vars) to stay comparable to the usual
    0.2-SD psm rule across 1, 2, 3-variable matchings.

    Returns
    -------
    matched_hpp : DataFrame
        HPP participants retained (≤ len(pnp3)).
    matched_pnp3 : DataFrame
        PNP3 participants that found a match inside the caliper.
    diagnostics : DataFrame
        One row per matching variable with SMD before and after, plus
        a global N_matched row.
    """
    # We track matched rows by the original DataFrame index, which is unique
    # and always present regardless of whether the cohort uses participant_id
    # (HPP) or RegistrationCode (PNP3).
    matched_hpp_idx, matched_pnp3_idx = [], []

    for sex_key, sex_label in [("m", "Male"), ("f", "Female")]:
        pnp3_sex = pnp3_df[pnp3_df["gender"].str.lower().str.startswith(sex_key).fillna(False)]
        hpp_sex = hpp_df[hpp_df["gender"].str.lower().str.startswith(sex_key).fillna(False)]

        # Keep the original index so we can trace matches back to the
        # source DataFrames.
        pnp3_valid = pnp3_sex.dropna(subset=match_vars)
        hpp_valid = hpp_sex.dropna(subset=match_vars)
        pnp3_orig_idx = pnp3_valid.index.to_numpy()
        hpp_orig_idx = hpp_valid.index.to_numpy()

        if len(pnp3_valid) == 0 or len(hpp_valid) == 0:
            continue

        combined = pd.concat([pnp3_valid[match_vars], hpp_valid[match_vars]],
                             ignore_index=True)
        scaler = StandardScaler().fit(combined.values)
        hpp_scaled = scaler.transform(hpp_valid[match_vars].values)
        pnp3_scaled = scaler.transform(pnp3_valid[match_vars].values)

        caliper = caliper_sd * np.sqrt(len(match_vars))
        print(f"  {sex_label}: {len(pnp3_valid)} PNP3 to match, "
              f"{len(hpp_valid)} HPP available, caliper = {caliper:.3f} "
              f"(SD-scaled Euclidean)")

        available = set(range(len(hpp_valid)))
        for i in range(len(pnp3_valid)):
            if not available:
                break
            avail_list = sorted(available)
            dists = np.linalg.norm(hpp_scaled[avail_list] - pnp3_scaled[i], axis=1)
            j = int(np.argmin(dists))
            if dists[j] > caliper:
                continue
            hpp_pos = avail_list[j]
            matched_hpp_idx.append(hpp_orig_idx[hpp_pos])
            matched_pnp3_idx.append(pnp3_orig_idx[i])
            available.discard(hpp_pos)

    matched_hpp = hpp_df.loc[matched_hpp_idx].copy()
    matched_pnp3 = pnp3_df.loc[matched_pnp3_idx].copy()

    diag_rows = [{
        "variable": "N_matched",
        "smd_before": float(len(hpp_df)),
        "smd_after": float(len(matched_hpp)),
        "note": f"HPP unmatched pool = {len(hpp_df):,}; "
                f"PNP3 pool = {len(pnp3_df):,}; "
                f"matched pairs = {len(matched_hpp):,}",
    }]
    for v in match_vars:
        diag_rows.append({
            "variable": v,
            "smd_before": round(_smd(hpp_df[v], pnp3_df[v]), 3),
            "smd_after": round(_smd(matched_hpp[v], matched_pnp3[v]), 3),
            "note": "",
        })
    diagnostics = pd.DataFrame(diag_rows)

    return matched_hpp, matched_pnp3, diagnostics


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_ir_reference_comparison(pnp3_ir_homa, matched_hpp_ir_vat):
    """Supplementary: side-by-side IR surrogate correlations with reference measures."""
    pub_style()

    merged = pnp3_ir_homa[["Column", "IR Measure", "rho"]].rename(
        columns={"rho": "rho_homa"},
    ).merge(
        matched_hpp_ir_vat[["Column", "rho"]].rename(columns={"rho": "rho_vat"}),
        on="Column", how="inner",
    )
    if merged.empty:
        return None

    merged = merged.sort_values("rho_homa", ascending=True, key=abs)
    labels = merged["IR Measure"].values

    fig, ax = plt.subplots(figsize=(8, 5))
    y_pos = np.arange(len(merged))
    h = 0.35
    ax.barh(y_pos - h / 2, merged["rho_homa"].abs().values, h,
            label="PNP3 vs HOMA-IR", color="#4C72B0", alpha=0.8)
    ax.barh(y_pos + h / 2, merged["rho_vat"].abs().values, h,
            label="Matched HPP vs VAT", color="#DD8452", alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("|Spearman \u03c1|")
    ax.set_title("IR Surrogates: Correlation with Reference Measure")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


# ── Runner ────────────────────────────────────────────────────────────────────

def run(output_dir="output"):
    ensure_output_dirs(output_dir)
    data_dir = Path(output_dir) / "data"

    print("Loading cohorts...")
    hpp_df = pd.read_parquet(data_dir / "hpp_cohort.parquet")
    pnp3_df = pd.read_parquet(data_dir / "pnp3_cohort.parquet")

    cgm_cols = [c for c in config.ALL_IGLU if c in hpp_df.columns]
    hpp_ir_cols = [c for c in config.IR_MEASURES if c in hpp_df.columns]
    pnp3_ir_cols = [c for c in list(config.IR_MEASURES.keys()) + ["homa_ir"]
                    if c in pnp3_df.columns]

    # ── Full-cohort CGM-IR correlations ──────────────────────────────────────
    print("Computing HPP CGM-IR correlations...")
    hpp_corrs = compute_cohort_correlations(hpp_df, cgm_cols, hpp_ir_cols)

    pnp3_cgm_cols = [c for c in cgm_cols if c in pnp3_df.columns]
    print(f"Computing PNP3 CGM-IR correlations ({len(pnp3_cgm_cols)} CGM, "
          f"{len(pnp3_ir_cols)} IR)...")
    pnp3_corrs = compute_cohort_correlations(pnp3_df, pnp3_cgm_cols, pnp3_ir_cols)

    # Replication (full HPP) — kept as a transparency / sanity-check
    # supplementary table only; the primary replication narrative uses the
    # 1:1 caliper-matched subcohorts (see below) per notes/Notes_17_04_18:00
    # item 7.
    print("Comparing effect sizes (full HPP vs full PNP3, supplementary only)...")
    if pnp3_corrs.empty or hpp_corrs.empty:
        print("  No overlapping CGM-IR pairs.")
        merged = pd.DataFrame()
    else:
        merged = compare_effect_sizes(hpp_corrs, pnp3_corrs)
    if len(merged) > 0:
        r, _ = sp_stats.pearsonr(merged["rho_hpp"], merged["rho_pnp3"])
        aligned = merged["direction_aligned"].sum()
        print(f"  Full-cohort sanity check: {len(merged)} pairs, "
              f"Pearson r = {r:.3f}, direction aligned: {aligned}/{len(merged)}")

    save_supplementary(merged if len(merged) > 0 else pd.DataFrame(),
                       "table_sx_correlation_pairs", output_dir)

    # ── Matched cohort ───────────────────────────────────────────────────────
    # Per notes/Notes_17_04_18:00 item 6: replace 1:3 NN with 1:1 caliper
    # matching so the HPP and PNP3 comparison groups are balanced and
    # demographically comparable. PNP3 participants without a match inside
    # the 0.2-SD caliper are dropped from the replication analysis.
    match_vars = ["age_years", "bmi", "bt_hba1c"]
    print(f"\nCreating matched HPP cohort (exact sex, 1:1 caliper on {match_vars})...")
    matched_hpp, matched_pnp3, match_diag = create_matched_cohort_11(
        hpp_df, pnp3_df, match_vars, caliper_sd=0.2)
    print(f"  Matched HPP: N = {len(matched_hpp)}; "
          f"Matched PNP3: N = {len(matched_pnp3)}")
    print("\n  Matching diagnostics (SMD before vs. after):")
    print(match_diag.to_string(index=False))
    save_supplementary(match_diag, "matching_diagnostics", output_dir)

    # Per reviewer feedback 2026-04-15 #3: the previously-separate
    # matched-HPP and PNP3 characteristics tables are replaced by a single
    # merged table with per-variable p-values. We still compute the
    # single-cohort table for the terminal printout so the manual QC habit
    # is preserved, but it is no longer written to disk.
    matched_chars = build_cohort_characteristics(matched_hpp)
    print("\nMatched HPP characteristics:")
    print(matched_chars.to_string(index=False))

    # Matched HPP CGM-IR correlations — compared against matched PNP3 (not
    # full PNP3): once the HPP side is demographically constrained, the
    # fair comparator is the PNP3 subset that actually found HPP twins.
    matched_cgm_cols = [c for c in cgm_cols if c in matched_hpp.columns]
    matched_ir_cols = [c for c in hpp_ir_cols if c in matched_hpp.columns]
    print(f"\nComputing matched HPP CGM-IR correlations "
          f"({len(matched_cgm_cols)} CGM, {len(matched_ir_cols)} IR)...")
    matched_corrs = compute_cohort_correlations(
        matched_hpp, matched_cgm_cols, matched_ir_cols)

    matched_pnp3_cgm = [c for c in cgm_cols if c in matched_pnp3.columns]
    matched_pnp3_ir = [c for c in list(config.IR_MEASURES.keys()) + ["homa_ir"]
                       if c in matched_pnp3.columns]
    print(f"Computing matched PNP3 CGM-IR correlations "
          f"({len(matched_pnp3_cgm)} CGM, {len(matched_pnp3_ir)} IR)...")
    matched_pnp3_corrs = compute_cohort_correlations(
        matched_pnp3, matched_pnp3_cgm, matched_pnp3_ir)

    # Matched-to-matched replication (primary narrative).
    if not matched_pnp3_corrs.empty and not matched_corrs.empty:
        matched_merged = compare_effect_sizes(matched_corrs, matched_pnp3_corrs)
        if len(matched_merged) > 0:
            r, _ = sp_stats.pearsonr(
                matched_merged["rho_hpp"], matched_merged["rho_pnp3"])
            aligned = matched_merged["direction_aligned"].sum()
            print(f"  Matched-vs-matched: {len(matched_merged)} pairs, "
                  f"Pearson r = {r:.3f}, aligned: {aligned}/{len(matched_merged)}")
            save_viz_data(matched_merged, "fig2d_matched_replication", output_dir)

    # ── PNP3 characteristics ─────────────────────────────────────────────────
    print("\nPNP3 characteristics:")
    chars = build_cohort_characteristics(pnp3_df)
    print(chars.to_string(index=False))

    # ── Merged PNP3 vs matched HPP characteristics (Supp Table S1) ───────────
    # Primary reporting uses the matched PNP3 subset (same participants whose
    # correlations feed the replication scatter in Fig 2C) so the Table and
    # the replication analysis describe the same two cohorts.
    print("\nMerged matched-PNP3 vs matched-HPP characteristics (with p-values)...")
    merged_chars = build_pnp3_vs_matched_hpp(matched_pnp3, matched_hpp)
    save_table(merged_chars, "table_sx_pnp3_vs_matched_hpp", output_dir)
    print(merged_chars.to_string(index=False))

    # ── IR surrogates vs HOMA-IR (PNP3) ──────────────────────────────────────
    print("\nIR surrogates vs HOMA-IR (PNP3)...")
    if "homa_ir" in pnp3_df.columns:
        pnp3_ir_homa = compute_ir_reference_correlations(pnp3_df, "homa_ir")
        if not pnp3_ir_homa.empty:
            save_supplementary(pnp3_ir_homa, "fig_sx_pnp3_ir_homa", output_dir)
            print(pnp3_ir_homa.to_string(index=False))
        else:
            pnp3_ir_homa = pd.DataFrame()
    else:
        print("  HOMA-IR not available in PNP3.")
        pnp3_ir_homa = pd.DataFrame()

    # ── IR surrogates vs VAT (matched HPP) ───────────────────────────────────
    print("\nIR surrogates vs VAT (matched HPP)...")
    matched_ir_vat = compute_ir_reference_correlations(
        matched_hpp, "total_scan_vat_mass")
    if not matched_ir_vat.empty:
        save_supplementary(matched_ir_vat, "fig_sx_matched_hpp_ir_vat", output_dir)
        print(matched_ir_vat.to_string(index=False))

    # ── Supplementary figure: side-by-side comparison ────────────────────────
    if not pnp3_ir_homa.empty and not matched_ir_vat.empty:
        print("\nPlotting IR surrogate reference comparison...")
        fig = plot_ir_reference_comparison(pnp3_ir_homa, matched_ir_vat)
        if fig is not None:
            save_fig(fig, "fig_sx_ir_homa_comparison", output_dir)

    # ── Enhanced HOMA-IR validation analyses ─────────────────────────────────
    if "homa_ir" in pnp3_df.columns:
        from src.stats import cv_predict, median_impute, compute_r2
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.linear_model import LinearRegression

        pnp3_homa = pnp3_df[pnp3_df["homa_ir"].notna()].copy()
        print(f"\n── Enhanced HOMA-IR validation (N={len(pnp3_homa)}) ──")

        # Analysis 1: CGM → HOMA-IR prediction in PNP3
        print("\n1. CGM → HOMA-IR prediction (PNP3)...")
        pnp3_cgm_feats = [c for c in config.ALL_IGLU if c in pnp3_homa.columns]
        pnp3_homa_cgm = pnp3_homa.dropna(subset=pnp3_cgm_feats, how="all")
        if len(pnp3_homa_cgm) >= 30 and len(pnp3_cgm_feats) >= 5:
            X_cgm = median_impute(pnp3_homa_cgm[pnp3_cgm_feats].values.copy())
            y_homa = pnp3_homa_cgm["homa_ir"].values

            gbr_preds, gbr_metrics, _, _ = cv_predict(
                X_cgm, y_homa, GradientBoostingRegressor, config.GBR_PARAMS,
                n_folds=min(config.N_FOLDS, len(pnp3_homa_cgm) // 10))
            lr_preds, lr_metrics, _, _ = cv_predict(
                X_cgm, y_homa, LinearRegression, {},
                n_folds=min(config.N_FOLDS, len(pnp3_homa_cgm) // 10))

            gbr_r2 = compute_r2(y_homa, gbr_preds)
            gbr_rho, _ = sp_stats.spearmanr(y_homa[~np.isnan(gbr_preds)],
                                             gbr_preds[~np.isnan(gbr_preds)])
            lr_r2 = compute_r2(y_homa, lr_preds)
            lr_rho, _ = sp_stats.spearmanr(y_homa[~np.isnan(lr_preds)],
                                            lr_preds[~np.isnan(lr_preds)])

            cgm_homa_result = pd.DataFrame([{
                "model": "GBR", "n": len(pnp3_homa_cgm),
                "n_features": len(pnp3_cgm_feats),
                "r2": round(gbr_r2, 3), "rho": round(gbr_rho, 3),
            }, {
                "model": "Linear", "n": len(pnp3_homa_cgm),
                "n_features": len(pnp3_cgm_feats),
                "r2": round(lr_r2, 3), "rho": round(lr_rho, 3),
            }])
            save_supplementary(cgm_homa_result, "pnp3_cgm_homa_prediction", output_dir)
            print(f"  GBR: R² = {gbr_r2:.3f}, ρ = {gbr_rho:.3f}")
            print(f"  Linear: R² = {lr_r2:.3f}, ρ = {lr_rho:.3f}")
        else:
            print("  Insufficient data for CGM → HOMA-IR prediction.")

        # Analysis 2: Multivariable IR surrogates → HOMA-IR
        print("\n2. Multivariable IR surrogates → HOMA-IR (PNP3)...")
        ir_feat_cols = [c for c in config.IR_MEASURES if c in pnp3_homa.columns
                        and c != "total_scan_vat_mass"]  # exclude VAT (not in PNP3)
        pnp3_homa_ir = pnp3_homa.dropna(subset=ir_feat_cols, how="all")
        if len(pnp3_homa_ir) >= 30 and len(ir_feat_cols) >= 3:
            X_ir = median_impute(pnp3_homa_ir[ir_feat_cols].values.copy())
            y_homa = pnp3_homa_ir["homa_ir"].values

            gbr_preds, _, _, _ = cv_predict(
                X_ir, y_homa, GradientBoostingRegressor, config.GBR_PARAMS,
                n_folds=min(config.N_FOLDS, len(pnp3_homa_ir) // 10))
            lr_preds, _, _, _ = cv_predict(
                X_ir, y_homa, LinearRegression, {},
                n_folds=min(config.N_FOLDS, len(pnp3_homa_ir) // 10))

            gbr_r2 = compute_r2(y_homa, gbr_preds)
            gbr_rho, _ = sp_stats.spearmanr(y_homa[~np.isnan(gbr_preds)],
                                             gbr_preds[~np.isnan(gbr_preds)])
            lr_r2 = compute_r2(y_homa, lr_preds)
            lr_rho, _ = sp_stats.spearmanr(y_homa[~np.isnan(lr_preds)],
                                            lr_preds[~np.isnan(lr_preds)])

            multi_result = pd.DataFrame([{
                "model": "GBR", "n": len(pnp3_homa_ir),
                "features": ", ".join(ir_feat_cols),
                "n_features": len(ir_feat_cols),
                "r2": round(gbr_r2, 3), "rho": round(gbr_rho, 3),
            }, {
                "model": "Linear", "n": len(pnp3_homa_ir),
                "features": ", ".join(ir_feat_cols),
                "n_features": len(ir_feat_cols),
                "r2": round(lr_r2, 3), "rho": round(lr_rho, 3),
            }])
            save_supplementary(multi_result, "pnp3_multivariable_ir_homa", output_dir)
            print(f"  Combined {len(ir_feat_cols)} surrogates → HOMA-IR:")
            print(f"    GBR: R² = {gbr_r2:.3f}, ρ = {gbr_rho:.3f}")
            print(f"    Linear: R² = {lr_r2:.3f}, ρ = {lr_rho:.3f}")
        else:
            print("  Insufficient data for multivariable IR → HOMA-IR.")

        # Analysis 3: Rank concordance with published clamp correlations.
        # Skip measures without a published clamp ``r`` value (e.g. TyG-BMI
        # whose r is left as NaN/None pending a literature reference —
        # see reviewer feedback 2026-04-15 #4 TODO).
        print("\n3. Rank concordance: HOMA-IR vs published clamp correlations...")
        if not pnp3_ir_homa.empty:
            rank_rows = []
            for _, row in pnp3_ir_homa.iterrows():
                col = row["Column"]
                info = config.IR_CLAMP_CORRELATIONS.get(col, {})
                clamp_r = info.get("r")
                if clamp_r is None or (isinstance(clamp_r, float) and np.isnan(clamp_r)):
                    continue
                rank_rows.append({
                    "measure": row["IR Measure"], "column": col,
                    "homa_rho": abs(row["rho"]),
                    "clamp_r": clamp_r,
                })
            if len(rank_rows) >= 4:
                rank_df = pd.DataFrame(rank_rows)
                rank_rho, rank_p = sp_stats.spearmanr(
                    rank_df["homa_rho"], rank_df["clamp_r"])
                rank_df["homa_rank"] = rank_df["homa_rho"].rank(ascending=False).astype(int)
                rank_df["clamp_rank"] = rank_df["clamp_r"].rank(ascending=False).astype(int)
                rank_df = rank_df.sort_values("clamp_rank")
                save_supplementary(rank_df, "ir_rank_concordance", output_dir)
                print(f"  Spearman rank concordance: ρ = {rank_rho:.3f} (p = {rank_p:.3f})")
                print(rank_df[["measure", "clamp_rank", "homa_rank",
                               "clamp_r", "homa_rho"]].to_string(index=False))

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    run(output_dir=args.output_dir)
