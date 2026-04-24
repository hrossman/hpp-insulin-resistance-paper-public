"""IR surrogate computation and derived clinical features."""

import numpy as np
import pandas as pd

from . import config


def compute_ir_surrogates(df: pd.DataFrame) -> pd.DataFrame:
    """Compute formula-based IR surrogates.

    Adds: mets_ir, tyg_index, tyg_bmi_index, lap_index, tg_hdl_ratio,
    homa_ir, egfr.
    """
    df = df.copy()

    fpg = df.get("bt_glucose")
    tg = df.get("bt_triglycerides")
    hdl = df.get("bt_hdl_cholesterol")
    bmi = df.get("bmi")
    wc = df.get("waist_circumference")
    is_female = (df["gender"].str.lower().str.startswith("f")
                 if "gender" in df.columns else pd.Series(False, index=df.index))

    # METS-IR: ln(2*FPG + TG) * BMI / ln(HDL)
    if fpg is not None and tg is not None and bmi is not None and hdl is not None:
        numer = 2 * fpg + tg
        safe = (numer > 0) & (hdl > 0)
        mets = np.full(len(df), np.nan)
        mets[safe] = np.log(numer[safe]) * bmi[safe] / np.log(hdl[safe])
        df["mets_ir"] = mets

    # TyG: ln(TG * FPG / 2)
    if tg is not None and fpg is not None:
        product = tg * fpg / 2
        safe = product > 0
        tyg = np.full(len(df), np.nan)
        tyg[safe] = np.log(product[safe])
        df["tyg_index"] = tyg

    # TyG-BMI: ln(TG * FPG / 2) * BMI  (Er et al., 2016)
    # Added per reviewer feedback 2026-04-15 #4.
    if tg is not None and fpg is not None and bmi is not None:
        product = tg * fpg / 2
        safe = product > 0
        tyg_bmi = np.full(len(df), np.nan)
        tyg_bmi[safe] = np.log(product[safe]) * bmi[safe]
        df["tyg_bmi_index"] = tyg_bmi

    # LAP: (WC - offset) * TG_mmol (sex-specific offset: F=58, M=65)
    if wc is not None and tg is not None:
        offset = np.where(is_female, 58, 65)
        tg_mmol = tg * config.TG_MGDL_TO_MMOLL
        df["lap_index"] = (wc - offset) * tg_mmol
        df.loc[df["lap_index"] < 0, "lap_index"] = np.nan

    # TG/HDL ratio
    if tg is not None and hdl is not None:
        df["tg_hdl_ratio"] = tg / hdl

    # HOMA-IR: (insulin * FPG) / 405
    insulin = df.get("bt_insulin_0min")
    if insulin is not None and fpg is not None:
        df["homa_ir"] = (insulin * fpg) / 405
    else:
        df["homa_ir"] = np.nan

    # eGFR (MDRD formula)
    cr = df.get("bt_creatinine")
    if cr is not None and "age_years" in df.columns:
        egfr = 175 * (cr ** -1.154) * (df["age_years"] ** -0.203)
        egfr = np.where(is_female, egfr * 0.742, egfr)
        df["egfr"] = egfr

    return df


def compute_derived_clinical(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived clinical features from raw measurements.

    Adds: ag_ratio, steatosis_grade, sbp, dbp, imt_mean, fundus averages, is_female.
    """
    df = df.copy()

    # Binary sex encoding
    if "gender" in df.columns:
        df["is_female"] = df["gender"].str.lower().str.startswith("f").astype(int)

    # DEXA fat percentages: raw values are proportions (0-1); convert to %
    for pct_col in ["body_comp_android_region_percent_fat",
                    "body_comp_gynoid_region_percent_fat"]:
        if pct_col in df.columns:
            col_max = df[pct_col].dropna().max()
            if col_max <= 1.0:  # still in proportion scale
                df[pct_col] = df[pct_col] * 100

    # A/G ratio (DEXA android/gynoid fat %)
    if "body_comp_android_region_percent_fat" in df.columns and "body_comp_gynoid_region_percent_fat" in df.columns:
        df["ag_ratio"] = (df["body_comp_android_region_percent_fat"]
                          / df["body_comp_gynoid_region_percent_fat"])

    # Steatosis grade (binned liver attenuation)
    if "attenuation_db_cm_mhz" in df.columns:
        att = df["attenuation_db_cm_mhz"]
        bins = [-np.inf, 0.63, 0.74, 0.83, np.inf]
        labels = ["S0", "S1", "S2", "S3"]
        df["steatosis_grade"] = pd.cut(att, bins=bins, labels=labels)

    # Averaged BP (reading 1 + reading 2)
    if "sbp_1" in df.columns:
        df["sbp"] = df[["sbp_1", "sbp_2"]].mean(axis=1) if "sbp_2" in df.columns else df["sbp_1"]
        df["dbp"] = df[["dbp_1", "dbp_2"]].mean(axis=1) if "dbp_2" in df.columns else df["dbp_1"]

    # Averaged carotid IMT
    if "imt_left" in df.columns and "imt_right" in df.columns:
        df["imt_mean"] = df[["imt_left", "imt_right"]].mean(axis=1)

    # Averaged fundus metrics
    for base in ["average_width", "fractal_dimension", "vessel_density"]:
        left, right = f"{base}_left", f"{base}_right"
        if left in df.columns and right in df.columns:
            df[f"{base}_mean"] = df[[left, right]].mean(axis=1)

    return df


def standardize_pnp3_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename PNP3 columns to HPP naming conventions."""
    df = df.rename(columns={k: v for k, v in config.PNP3_COLUMN_RENAME.items() if k in df.columns})

    # Standardize gender (PNP3 uses 0=Female, 1=Male)
    if "gender" in df.columns and df["gender"].dtype in ("int64", "float64"):
        df["gender"] = df["gender"].map({0: "Female", 1: "Male"})

    return df
