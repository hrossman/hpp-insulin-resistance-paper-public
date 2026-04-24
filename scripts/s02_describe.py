"""s02_describe: Population tables, IR reference values, distribution viz_data.

Implements Smadar notes 2, 3, 10 (Table 1 format, Table 2 with CIs).

Outputs:
    output/tables/table1.csv                  - Population characteristics (sex-stratified)
    output/tables/table2.csv                  - IR definitions + reference values with 95% CI
    output/viz_data/fig1a_distributions.csv   - Underlying data for Fig 1A + Fig S5
    output/viz_data/fig_s2_age_sex_progression.csv
    output/viz_data/fig_s2_age_sex_percentiles.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.stats import sex_difference_test, format_pvalue
from src.plotting import save_viz_data, save_table, ensure_output_dirs


def _fmt_mean_sd(vals: pd.Series) -> str:
    """Mean ± SD formatting, uniform across variables and subgroups.

    Per reviewer feedback 2026-04-15: a previous skewness-branched IQR/SD
    mix produced different formats for the same variable between sexes;
    always use ``mean (SD)`` for every continuous measurement instead.
    """
    if len(vals) == 0:
        return ""
    return f"{vals.mean():.1f} ({vals.std():.1f})"


def _clip_macronutrient_percentages(df: pd.DataFrame) -> pd.DataFrame:
    """Clip pct_protein / pct_fat / pct_carbs to [0, 100].

    Raw logs contain sporadic extreme values (e.g. protein >> 100 % of
    kcal) that inflate the SD — notably the Male protein SD = 16.2 flagged
    by Table 2 QC. Clipping to physiologically sensible bounds keeps
    mean and SD interpretable without discarding rows.
    """
    df = df.copy()
    for col in ("pct_protein", "pct_fat", "pct_carbs"):
        if col in df.columns:
            df[col] = df[col].clip(lower=0, upper=100)
    return df


def build_table1(df: pd.DataFrame) -> pd.DataFrame:
    """Build Table 1: sex-stratified population characteristics."""
    df = _clip_macronutrient_percentages(df)
    males = df[df["gender"].str.lower().str.startswith("m")]
    females = df[df["gender"].str.lower().str.startswith("f")]

    rows = []
    rows.append({
        "Variable": "N",
        "Male": f"{len(males):,}", "Female": f"{len(females):,}",
        "All": f"{len(df):,}", "P-value": "",
    })

    for _category, variables in config.TABLE1_VARIABLES.items():
        for col, label in variables.items():
            if col not in df.columns:
                continue

            m_vals = males[col].dropna()
            f_vals = females[col].dropna()
            all_vals = df[col].dropna()

            _, p, _ = sex_difference_test(m_vals, f_vals)

            rows.append({
                "Variable": label,
                "Male": _fmt_mean_sd(m_vals),
                "Female": _fmt_mean_sd(f_vals),
                "All": _fmt_mean_sd(all_vals),
                "P-value": format_pvalue(p),
            })

    return pd.DataFrame(rows)


def build_table2(df: pd.DataFrame) -> pd.DataFrame:
    """Build Table 2: IR surrogate definitions + reference values with 95% CI."""
    males = df[df["gender"].str.lower().str.startswith("m")]
    females = df[df["gender"].str.lower().str.startswith("f")]

    rows = []
    for col, info in config.IR_CLAMP_CORRELATIONS.items():
        if col == "homa_ir":
            continue  # Not available in HPP
        if col not in df.columns:
            continue

        def _stats(vals):
            vals = vals.dropna()
            if len(vals) == 0:
                return "", ""
            m, s = vals.mean(), vals.std()
            se = s / np.sqrt(len(vals))
            ci_lo, ci_hi = m - 1.96 * se, m + 1.96 * se
            return f"{m:.2f} ({s:.2f})", f"[{ci_lo:.2f}, {ci_hi:.2f}]"

        all_stat, all_ci = _stats(df[col])
        m_stat, m_ci = _stats(males[col])
        f_stat, f_ci = _stats(females[col])

        rows.append({
            "Measure": config.IR_MEASURES.get(col, {}).get("label", col),
            "Formula": info["formula"],
            "Category": info["category"],
            "Clamp r": info["r"],
            "Reference": info["reference"],
            "All mean (SD)": all_stat,
            "All 95% CI": all_ci,
            "Male mean (SD)": m_stat,
            "Male 95% CI": m_ci,
            "Female mean (SD)": f_stat,
            "Female 95% CI": f_ci,
        })

    return pd.DataFrame(rows)


def save_distribution_viz_data(df: pd.DataFrame, output_dir: str) -> None:
    """Save Fig 1A + Fig S5 distribution viz_data in one CSV.

    Per Figure_notes_15_04 #1: the CSV bundles both the main Fig 1A measures
    and the supplementary measures (BMI, waist circumference, fasting glucose)
    so ``fig_supplementary.py`` renders Supplementary Figure S5 from the
    same source.
    """
    main_measures = [m for m in config.DISTRIBUTION_IR_MEASURES if m in df.columns]
    supp_measures = [m for m in config.SUPPLEMENTARY_DISTRIBUTION_MEASURES
                     if m in df.columns and m not in main_measures]

    frames = []
    for col in main_measures + supp_measures:
        vals = df[col].dropna()
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        label = config.IR_MEASURES.get(col, {}).get("label", col)
        frames.append(pd.DataFrame({"measure": col, "label": label, "value": vals.values}))

    save_viz_data(pd.concat(frames, ignore_index=True), "fig1a_distributions", output_dir)


def compute_age_sex_progression(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean +/- SE of IR surrogates by 5-year age bin, stratified by sex."""
    ir_cols = [c for c in config.IR_MEASURES if c in df.columns]
    tmp = df[["age_years", "gender"] + ir_cols].copy()
    bins = list(range(35, 80, 5))
    labels = [f"{lo}-{lo + 5}" for lo in bins[:-1]]
    tmp["age_bin"] = pd.cut(tmp["age_years"], bins=bins, labels=labels, right=False)
    tmp["sex"] = tmp["gender"].str.lower().str[0].map({"m": "Male", "f": "Female"})

    rows = []
    for col, info in config.IR_MEASURES.items():
        if col not in tmp.columns:
            continue
        for (age_bin, sex), grp in tmp.groupby(["age_bin", "sex"], observed=True):
            vals = grp[col].dropna()
            if len(vals) < 5:
                continue
            rows.append({
                "ir_measure": col, "ir_label": info["label"],
                "age_bin": str(age_bin), "sex": sex,
                "mean": vals.mean(), "se": vals.sem(), "n": len(vals),
            })
    return pd.DataFrame(rows)


def compute_age_sex_percentiles(df: pd.DataFrame) -> pd.DataFrame:
    """Compute LOWESS-smoothed percentile curves and Huber regression for IR surrogates.

    Returns a DataFrame with one row per (measure, sex, age_grid_point) with columns
    for each percentile (p3, p10, p50, p90, p97) and Huber regression parameters.
    """
    from statsmodels.nonparametric.smoothers_lowess import lowess
    from sklearn.linear_model import HuberRegressor

    ir_cols = [c for c in config.IR_MEASURES if c in df.columns]
    tmp = df[["age_years", "gender"] + ir_cols].copy()
    tmp["sex"] = tmp["gender"].str.lower().str[0].map({"m": "Male", "f": "Female"})

    age_grid = np.arange(35, 76, 0.5)
    quantile_levels = {"p3": 0.03, "p10": 0.10, "p50": 0.50, "p90": 0.90, "p97": 0.97}
    half_window = 2.5  # years each side for local quantile estimation

    rows = []
    for col, info in config.IR_MEASURES.items():
        if col not in tmp.columns:
            continue
        for sex in ["Male", "Female"]:
            sdf = tmp[(tmp["sex"] == sex) & tmp[col].notna()][["age_years", col]].copy()
            if len(sdf) < 50:
                continue

            # Huber robust regression
            huber = HuberRegressor()
            huber.fit(sdf[["age_years"]], sdf[col])
            h_intercept = float(huber.intercept_)
            h_slope = float(huber.coef_[0])

            # Local quantiles on age grid
            raw_quantiles = {k: [] for k in quantile_levels}
            for age_pt in age_grid:
                window = sdf[(sdf["age_years"] >= age_pt - half_window) &
                             (sdf["age_years"] <= age_pt + half_window)][col]
                if len(window) < 10:
                    for k in quantile_levels:
                        raw_quantiles[k].append(np.nan)
                else:
                    for k, q in quantile_levels.items():
                        raw_quantiles[k].append(window.quantile(q))

            # LOWESS smooth each percentile curve
            smooth_quantiles = {}
            for k, vals in raw_quantiles.items():
                mask = ~np.isnan(vals)
                if mask.sum() < 5:
                    smooth_quantiles[k] = np.full_like(age_grid, np.nan)
                    continue
                smoothed = lowess(np.array(vals)[mask], age_grid[mask], frac=0.3,
                                  return_sorted=False)
                full = np.full_like(age_grid, np.nan, dtype=float)
                full[mask] = smoothed
                smooth_quantiles[k] = full

            for i, age_pt in enumerate(age_grid):
                row = {
                    "ir_measure": col, "ir_label": info["label"],
                    "sex": sex, "age": float(age_pt),
                    "huber_intercept": h_intercept, "huber_slope": h_slope,
                }
                for k in quantile_levels:
                    row[k] = smooth_quantiles[k][i]
                rows.append(row)

    return pd.DataFrame(rows)


def compute_data_availability(df: pd.DataFrame) -> pd.DataFrame:
    """Count available (non-NA) participants per data modality."""
    modalities = {
        "CGM": [c for c in config.ALL_IGLU if c in df.columns][:1],
        "DEXA Body Composition": ["total_scan_vat_mass", "body_comp_total_fat_mass"],
        "Blood Tests": ["bt_hba1c", "bt_triglycerides", "bt_hdl_cholesterol"],
        "Blood Pressure": ["sbp", "dbp"],
        "Liver Ultrasound": ["attenuation_db_cm_mhz", "elasticity_kpa"],
        "Carotid Ultrasound": ["imt_mean"],
        "Fundus Imaging": ["average_width_mean", "fractal_dimension_mean"],
        "Sleep Monitoring": ["odi", "ahi"],
        "Nutrition (Diet Log)": ["calories", "pct_carbs"],
        "Anthropometry": ["bmi", "waist_circumference"],
    }
    rows = []
    n_total = len(df)
    for modality, rep_cols in modalities.items():
        cols_present = [c for c in rep_cols if c in df.columns]
        if not cols_present:
            rows.append({"Modality": modality, "N available": 0,
                         "% of cohort": 0.0, "Representative column": ""})
            continue
        col = cols_present[0]
        n_avail = int(df[col].notna().sum())
        rows.append({
            "Modality": modality, "N available": n_avail,
            "% of cohort": round(100 * n_avail / n_total, 1),
            "Representative column": col,
        })
    return pd.DataFrame(rows)


# ── Runner ────────────────────────────────────────────────────────────────────

def run(output_dir: str = "output"):
    ensure_output_dirs(output_dir)
    data_dir = Path(output_dir) / "data"

    print("Loading HPP cohort...")
    df = pd.read_parquet(data_dir / "hpp_cohort.parquet")
    print(f"  N = {len(df):,}")

    print("\nBuilding Table 1 (IR definitions + reference values)...")
    t1 = build_table2(df)
    save_table(t1, "table1", output_dir)

    print("Building Table 2 (population characteristics)...")
    t2 = build_table1(df)
    save_table(t2, "table2", output_dir)

    print("Saving IR distribution viz_data (Fig 1A + Fig S5)...")
    save_distribution_viz_data(df, output_dir)

    # ── Subgroup Ns ─────────────────────────────────────────────────────────
    from src.plotting import save_supplementary
    print("\nSubgroup counts:")
    n_all = len(df)
    bmi = df["bmi"].dropna()
    hba1c = df["bt_hba1c"].dropna()

    n_obese = int((bmi >= 30).sum())
    n_overweight = int(((bmi >= 25) & (bmi < 30)).sum())
    n_normal_bmi = int((bmi < 25).sum())
    n_prediabetes = int(((hba1c >= 5.7) & (hba1c < 6.5)).sum())
    n_normal_hba1c = int((hba1c < 5.7).sum())

    # Intersection requires both non-NaN
    both = df.dropna(subset=["bmi", "bt_hba1c"])
    n_obese_prediabetes = int(((both["bmi"] >= 30) & (both["bt_hba1c"] >= 5.7)).sum())

    subgroups = pd.DataFrame([
        {"subgroup": "BMI < 25 (normal)", "n": n_normal_bmi,
         "pct": round(100 * n_normal_bmi / len(bmi), 1)},
        {"subgroup": "BMI 25-30 (overweight)", "n": n_overweight,
         "pct": round(100 * n_overweight / len(bmi), 1)},
        {"subgroup": "BMI >= 30 (obese)", "n": n_obese,
         "pct": round(100 * n_obese / len(bmi), 1)},
        {"subgroup": "HbA1c < 5.7 (normal)", "n": n_normal_hba1c,
         "pct": round(100 * n_normal_hba1c / len(hba1c), 1)},
        {"subgroup": "HbA1c 5.7-6.5 (prediabetes)", "n": n_prediabetes,
         "pct": round(100 * n_prediabetes / len(hba1c), 1)},
        {"subgroup": "Obese + prediabetes", "n": n_obese_prediabetes,
         "pct": round(100 * n_obese_prediabetes / len(both), 1)},
    ])
    save_supplementary(subgroups, "subgroup_ns", output_dir)
    for _, row in subgroups.iterrows():
        print(f"  {row['subgroup']}: {row['n']:,} ({row['pct']}%)")

    # ── Age/sex IR progression (for supplementary figure) ──────────────────
    print("\nComputing age/sex IR progression...")
    age_sex = compute_age_sex_progression(df)
    save_viz_data(age_sex, "fig_s2_age_sex_progression", output_dir)
    print(f"  {len(age_sex)} rows ({age_sex['ir_measure'].nunique()} measures)")

    # ── Age/sex LOWESS percentile curves (for new S2 design) ─────────────
    print("\nComputing age/sex LOWESS percentile curves...")
    age_sex_pct = compute_age_sex_percentiles(df)
    save_viz_data(age_sex_pct, "fig_s2_age_sex_percentiles", output_dir)
    print(f"  {len(age_sex_pct)} rows ({age_sex_pct['ir_measure'].nunique()} measures)")

    # ── Data availability (supplementary table) ────────────────────────────
    print("Computing data availability...")
    avail = compute_data_availability(df)
    save_supplementary(avail, "table_s_data_availability", output_dir)
    for _, row in avail.iterrows():
        print(f"  {row['Modality']}: {row['N available']:,} ({row['% of cohort']}%)")

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    run(output_dir=args.output_dir)
