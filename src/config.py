"""Central configuration: constants, column lists, thresholds, model parameters."""

# ── Data version (change here to switch) ─────────────────────────────────────
DATA_VERSION = "v12"

# ── Unit conversions ──────────────────────────────────────────────────────────
TG_MGDL_TO_MMOLL = 1 / 88.57

# ── Exclusion criteria ────────────────────────────────────────────────────────
HBA1C_DIABETES_THRESHOLD = 6.5
DIABETES_ICD11_CODES = ["5A10", "5A11", "5A12", "5A14", "5A40"]
DIABETES_CONDITIONS = ["type 1 diabetes mellitus", "type 2 diabetes mellitus"]
DIABETES_ATC_PREFIX = "A10"
AGE_RANGE = (35, 75)

# ── IR measures (ranked by published clamp correlation) ───────────────────────
IR_MEASURES = {
    "total_scan_vat_mass":   {"label": "DEXA VAT Mass (g)",   "rank": 1,  "category": "Adiposity",  "cluster": "Adiposity"},
    "mets_ir":               {"label": "METS-IR",             "rank": 2,  "category": "Surrogate",  "cluster": "Lipid-derived"},
    "tyg_index":             {"label": "TyG Index",           "rank": 3,  "category": "Surrogate",  "cluster": "Lipid-derived"},
    "tyg_bmi_index":         {"label": "TyG-BMI Index",       "rank": 4,  "category": "Surrogate",  "cluster": "Lipid-derived"},
    "attenuation_db_cm_mhz": {"label": "Liver Attenuation",   "rank": 5,  "category": "Hepatic",    "cluster": "Hepatic"},
    "tg_hdl_ratio":          {"label": "TG/HDL Ratio",        "rank": 6,  "category": "Lipids",     "cluster": "Lipid-derived"},
    "waist_circumference":   {"label": "Waist Circumference", "rank": 7,  "category": "Adiposity",  "cluster": "Adiposity"},
    "bt_glucose":            {"label": "Fasting Glucose",     "rank": 8,  "category": "Standard",   "cluster": "Glycemic"},
    "lap_index":             {"label": "LAP Index",           "rank": 9,  "category": "Adiposity",  "cluster": "Adiposity"},
    "ag_ratio":              {"label": "DEXA A/G Ratio",      "rank": 10, "category": "Adiposity",  "cluster": "Adiposity"},
    "bt_hba1c":              {"label": "HbA1c (%)",           "rank": 11, "category": "Standard",   "cluster": "Glycemic"},
    "bmi":                   {"label": "BMI",                 "rank": 12, "category": "Adiposity",  "cluster": "Adiposity"},
}

# Cluster grouping for inter-correlation heatmap (Fig 1B).
# Ordered as Adiposity → Lipid-derived → Hepatic → Glycemic per the Results narrative.
IR_CLUSTER_ORDER = ["Adiposity", "Lipid-derived", "Hepatic", "Glycemic"]
IR_CLUSTER_COLORS = {
    "Adiposity":     "#D55E00",  # orange
    "Lipid-derived": "#009E73",  # green
    "Hepatic":       "#CC79A7",  # pink
    "Glycemic":      "#0072B2",  # blue
}


def clustered_ir_order(cols=None):
    """Return IR measure cols ordered by (cluster, rank).

    `cols` optionally restricts to a subset of measures; unknown cols are dropped.
    """
    pool = list(cols) if cols is not None else list(IR_MEASURES)
    cluster_index = {c: i for i, c in enumerate(IR_CLUSTER_ORDER)}
    return sorted(
        [c for c in pool if c in IR_MEASURES],
        key=lambda c: (cluster_index.get(IR_MEASURES[c]["cluster"], 99),
                       IR_MEASURES[c]["rank"]),
    )

# Clamp validation data (for Table 2)
IR_CLAMP_CORRELATIONS = {
    "homa_ir": {
        "r": 0.74, "reference": "Bonora et al., Diabetes Care 2000",
        "formula": "(FPI \u00d7 FPG) / 405", "category": "Gold Standard",
    },
    "total_scan_vat_mass": {
        "r": 0.76, "reference": "Abate et al., 1995; Bantle et al., 2019",
        "formula": "DEXA Visceral Fat Mass (g)", "category": "Adiposity",
    },
    "mets_ir": {
        "r": 0.67, "reference": "Bello-Chavolla et al., Diabetologia 2018",
        "formula": "ln(2\u00d7FPG + TG) \u00d7 BMI / ln(HDL)", "category": "Surrogate",
    },
    "tyg_index": {
        "r": 0.67, "reference": "Guerrero-Romero et al., JCEM 2010",
        "formula": "ln(TG \u00d7 FPG / 2)", "category": "Surrogate",
    },
    "tyg_bmi_index": {
        "r": None, "reference": "Er et al., 2016",
        "formula": "ln(TG \u00d7 FPG / 2) \u00d7 BMI", "category": "Surrogate",
    },
    "attenuation_db_cm_mhz": {
        "r": 0.62, "reference": "Seppala-Lindroos et al., 2002; Li et al., 2024",
        "formula": "Liver attenuation (dB/cm/MHz)", "category": "Hepatic",
    },
    "tg_hdl_ratio": {
        "r": 0.62, "reference": "McLaughlin et al., Ann Intern Med 2003",
        "formula": "TG / HDL", "category": "Lipids",
    },
    "waist_circumference": {
        "r": 0.58, "reference": "Pouliot et al., 1994; Andersson et al., 2014",
        "formula": "Waist circumference (cm)", "category": "Adiposity",
    },
    "bt_glucose": {
        "r": 0.50, "reference": "Bonora et al., Diabetes Care 2000",
        "formula": "Fasting glucose (mg/dL)", "category": "Standard",
    },
    "lap_index": {
        "r": 0.44, "reference": "Anoop et al., 2021",
        "formula": "(WC \u2212 offset) \u00d7 TG_mmol", "category": "Adiposity",
    },
    "ag_ratio": {
        "r": 0.49, "reference": "Bantle et al., 2019",
        "formula": "DEXA Android / Gynoid fat %", "category": "Adiposity",
    },
    "bt_hba1c": {
        "r": 0.40, "reference": "Muggeo et al., 2000",
        "formula": "HbA1c (%)", "category": "Standard",
    },
    "bmi": {
        "r": 0.43, "reference": "Bogardus et al., 1985",
        "formula": "Weight / Height\u00b2", "category": "Adiposity",
    },
}

def ir_label(col: str) -> str:
    """Get display label for an IR measure column name."""
    return IR_MEASURES.get(col, {}).get("label", col)


IR_LABELS = {col: info["label"] for col, info in IR_MEASURES.items()}

# ── IR measure subsets ────────────────────────────────────────────────────────
# Inter-correlation heatmap (Fig 1C) — GGT and lean mass already excluded
# from IR_MEASURES per Smadar note 1
INTERCORR_IR_MEASURES = list(IR_MEASURES.keys())

# Fig 1C x-axis: representative IR surrogates to correlate with clinical vars.
# NOTE: waist_circumference intentionally excluded here — it already appears as
# a clinical variable under Body Composition in CLINICAL_DOMAINS, and surfacing
# it on both axes produces a redundant self-reference (per note Figure_15_04_12_36).
FOREST_IR_MEASURES = [
    "total_scan_vat_mass",
    "mets_ir",
    "tyg_index",
    "tyg_bmi_index",
    "attenuation_db_cm_mhz",
    "tg_hdl_ratio",
    "ag_ratio",
]

# Distribution plots (Fig 1A) — drop waist_circumference, fasting glucose, BMI
# (per Figure_notes_15_04 #1: BMI moved to Supplementary Figure S5 alongside WC and glucose)
DISTRIBUTION_IR_MEASURES = [
    k for k in IR_MEASURES if k not in ("waist_circumference", "bt_glucose", "bmi")
]

# Distributions reserved for Supplementary Figure S5 (excluded from main Fig 1A)
SUPPLEMENTARY_DISTRIBUTION_MEASURES = ["bmi", "waist_circumference", "bt_glucose"]

# Units for distribution x-axis labels
IR_UNITS = {
    "total_scan_vat_mass": "g",
    "mets_ir": "",
    "tyg_index": "",
    "tyg_bmi_index": "",
    "attenuation_db_cm_mhz": "dB/cm/MHz",
    "tg_hdl_ratio": "",
    "waist_circumference": "cm",
    "bt_glucose": "mg/dL",
    "lap_index": "",
    "ag_ratio": "",
    "bt_hba1c": "%",
    "bmi": "kg/m²",
}

# Native reporting resolution of quantized measurements. Histograms use these
# as bin widths so each value fills a bar; otherwise uniform binning aliases
# into a picket fence.
IR_BIN_STEP = {"bt_hba1c": 0.1, "bt_glucose": 1.0}

# ── IR palette (colorblind-safe, covers all IR measures) ─────────────────────
FOREST_IR_PALETTE = {
    "total_scan_vat_mass":   "#D55E00",
    "mets_ir":               "#0072B2",
    "tyg_index":             "#009E73",
    "tyg_bmi_index":         "#117733",
    "attenuation_db_cm_mhz": "#CC79A7",
    "tg_hdl_ratio":          "#E69F00",
    "waist_circumference":   "#56B4E9",
    "ag_ratio":              "#F0E442",
    "bt_hba1c":              "#882255",
    "bmi":                   "#44AA99",
    "lap_index":             "#332288",
    "bt_glucose":            "#999933",
}

# ── Clinical domains for Fig 1C dot-matrix ───────────────────────────────────
# Smadar note 4: remove variables that also appear as IR surrogates
# (e.g., WC, BMI, VAT, attenuation, A/G ratio are IR surrogates - exclude from clinical vars)
CLINICAL_DOMAINS = {
    "Body Composition": {
        # Per Figure_notes_15_04 #2: add BMI and waist circumference to Body Composition
        # (neck circumference not collected in HPP, so omitted).
        "vars": {
            "body_comp_total_fat_mass": "Total Fat Mass",
            "body_comp_android_region_percent_fat": "Android Fat %",
            "bmi": "BMI",
            "waist_circumference": "Waist Circumference",
        },
        "source_labels": {
            "body_comp_total_fat_mass": "DEXA",
            "body_comp_android_region_percent_fat": "DEXA",
            "bmi": "Clinic",
            "waist_circumference": "Clinic",
        },
    },
    "Lipids": {
        "vars": {
            "bt_triglycerides": "Triglycerides",
            "bt_hdl_cholesterol": "HDL Cholesterol",
            "bt_ldl_cholesterol": "LDL Cholesterol",
            "bt_total_cholesterol": "Total Cholesterol",
        },
        "source_labels": {
            "bt_triglycerides": "BT", "bt_hdl_cholesterol": "BT",
            "bt_ldl_cholesterol": "BT", "bt_total_cholesterol": "BT",
        },
    },
    "Vascular": {
        "vars": {
            "sbp": "Systolic BP",
            "dbp": "Diastolic BP",
            "imt_mean": "Carotid IMT",
            "egfr": "eGFR",
            "average_width_mean": "Retinal Vessel Width",
            "fractal_dimension_mean": "Retinal Fractal Dim.",
            "vessel_density_mean": "Retinal Vessel Density",
        },
        "source_labels": {
            "sbp": "Clinic", "dbp": "Clinic", "imt_mean": "US",
            "egfr": "BT", "average_width_mean": "FI",
            "fractal_dimension_mean": "FI", "vessel_density_mean": "FI",
        },
    },
    "Hepatic": {
        "vars": {
            "bt_alt": "ALT",
            "bt_ast": "AST",
            "bt_ggt": "GGT",
            "elasticity_kpa": "Liver Elasticity",
            "viscosity_pa_s": "Liver Viscosity",
            "speed_of_sound_m_s": "Liver Speed of Sound",
        },
        "source_labels": {
            "bt_alt": "BT", "bt_ast": "BT", "bt_ggt": "BT",
            "elasticity_kpa": "US", "viscosity_pa_s": "US",
            "speed_of_sound_m_s": "US",
        },
    },
    "Sleep": {
        "vars": {
            "odi": "ODI",
            "ahi": "AHI",
            "rdi": "RDI",
            "sleep_efficiency": "Sleep Efficiency",
            "spo2_mean": "Mean SpO2",
        },
        "source_labels": {
            "odi": "SM", "ahi": "SM", "rdi": "SM",
            "sleep_efficiency": "SM", "spo2_mean": "SM",
        },
    },
    "Diet": {
        # Per Figure_notes_15_04 #2: dietary fiber removed.
        "vars": {
            "calories": "Calories",
            "pct_carbs": "Carbohydrate %",
            "pct_fat": "Lipid %",
            "pct_protein": "Protein %",
        },
        "source_labels": {
            "calories": "DL", "pct_carbs": "DL", "pct_fat": "DL",
            "pct_protein": "DL",
        },
    },
}

# ── IGLU feature groups ───────────────────────────────────────────────────────
IGLU_GROUPS = {
    "Central Tendency": ["iglu_mean", "iglu_median", "iglu_sd", "iglu_cv"],
    "Time-in-Range": [
        "iglu_in_range_70_180", "iglu_in_range_63_140",
        "iglu_above_140", "iglu_above_180", "iglu_below_70",
    ],
    "HbA1c Estimates": ["iglu_ea1c", "iglu_gmi"],
    "Variability": ["iglu_mage", "iglu_modd", "iglu_conga", "iglu_gvp", "iglu_mag", "iglu_sd_roc"],
    "Risk Indices": ["iglu_lbgi", "iglu_hbgi", "iglu_adrr", "iglu_hypo_index", "iglu_hyper_index", "iglu_igc"],
    "Composite": [
        "iglu_grade", "iglu_grade_eugly", "iglu_grade_hyper", "iglu_grade_hypo",
        "iglu_j_index", "iglu_auc",
    ],
}

ALL_IGLU = [col for cols in IGLU_GROUPS.values() for col in cols]

# 10 CGM metrics for main paper heatmap (Fig 2A)
FIGURE2_CGM = [
    "iglu_mean", "iglu_gmi",
    "iglu_in_range_70_180", "iglu_above_140",
    "iglu_cv", "iglu_mage", "iglu_modd",
    "iglu_lbgi", "iglu_hbgi", "iglu_conga",
]

FIGURE2_CGM_LABELS = {
    "iglu_mean": "Mean Glucose",
    "iglu_gmi": "GMI",
    "iglu_in_range_70_180": "TIR (70\u2013180)",
    "iglu_above_140": "Time >140 mg/dL",
    "iglu_cv": "CV%",
    "iglu_mage": "MAGE",
    "iglu_modd": "MODD",
    "iglu_lbgi": "LBGI",
    "iglu_hbgi": "HBGI",
    "iglu_conga": "CONGA",
}

FEATURE_DISPLAY_NAMES = {
    "iglu_mean": "Mean Glucose", "iglu_median": "Median Glucose",
    "iglu_sd": "Glucose SD", "iglu_cv": "Glucose CV%",
    "iglu_in_range_70_180": "TIR (70\u2013180)", "iglu_in_range_63_140": "TIR (63\u2013140)",
    "iglu_above_140": "Time >140 mg/dL", "iglu_above_180": "Time >180 mg/dL",
    "iglu_below_70": "Time <70 mg/dL",
    "iglu_ea1c": "Estimated A1c", "iglu_gmi": "GMI",
    "iglu_mage": "MAGE", "iglu_modd": "MODD", "iglu_conga": "CONGA",
    "iglu_gvp": "Glycemic Variability %", "iglu_mag": "MAG",
    "iglu_sd_roc": "SD Rate-of-Change",
    "iglu_lbgi": "LBGI", "iglu_hbgi": "HBGI", "iglu_adrr": "ADRR",
    "iglu_hypo_index": "Hypoglycemia Index", "iglu_hyper_index": "Hyperglycemia Index",
    "iglu_igc": "IGC", "iglu_grade": "GRADE",
    "iglu_grade_eugly": "GRADE Euglycemia", "iglu_grade_hyper": "GRADE Hyperglycemia",
    "iglu_grade_hypo": "GRADE Hypoglycemia",
    "iglu_j_index": "J-Index", "iglu_auc": "AUC",
    "is_female": "Sex (Female)", "age_years": "Age",
}

# ── Model parameters ──────────────────────────────────────────────────────────
GBR_PARAMS = dict(
    n_estimators=200, max_depth=4, learning_rate=0.1,
    subsample=0.8, random_state=42,
)
N_FOLDS = 5

# ── VAT prediction feature groups ────────────────────────────────────────────
# Anthropometric / routine-vitals model (no blood tests, no imaging, no
# circumferences beyond BMI). Renamed from CLINIC_MODEL_FEATURES per
# reviewer feedback 2026-04-15 #5: blood tests were removed because
# several of them are IR-adjacent inputs and their inclusion obscured
# the purely anthropometric baseline.
ANTHROPOMETRIC_MODEL_FEATURES = [
    "is_female", "age_years", "sbp", "dbp", "bmi", "weight", "height",
]

# Anthropometric + circumference measures (adds waist, hip, waist-to-hip).
CIRCUMFERENCE_MODEL_FEATURES = ANTHROPOMETRIC_MODEL_FEATURES + [
    "waist_circumference", "hip_circumference", "waist_to_hip_ratio",
]

# ── Discordance thresholds (Smadar note 5: clinical cutoffs) ─────────────────
DISCORDANCE_THRESHOLDS = {
    "bmi_normal_range": (18.5, 25.0),
    "bmi_overweight_threshold": 25.0,
    "hba1c_prediabetic_threshold": 5.7,
}

# ── Table 1 variables (Smadar note 2/10) ─────────────────────────────────────
TABLE1_VARIABLES = {
    "Demographics": {
        "age_years": "Age (years)",
    },
    "Anthropometric": {
        "bmi": "BMI (kg/m\u00b2)",
        "waist_circumference": "Waist circumference (cm)",
    },
    "Blood Pressure": {
        "sbp": "Sitting BP systolic (mmHg)",
        "dbp": "Sitting BP diastolic (mmHg)",
    },
    "Blood Tests": {
        "bt_hba1c": "HbA1c (%)",
        "bt_triglycerides": "Triglycerides (mg/dL)",
        "bt_hdl_cholesterol": "HDL cholesterol (mg/dL)",
        "bt_ldl_cholesterol": "LDL cholesterol (mg/dL)",
        "bt_total_cholesterol": "Total cholesterol (mg/dL)",
        "bt_alt": "ALT/GPT (U/L)",
        "bt_ast": "AST/GOT (U/L)",
        "bt_ggt": "GGT (U/L)",
        "egfr": "eGFR",
    },
    "DXA Scan": {
        "body_comp_android_region_percent_fat": "Android tissue fat percent (%)",
        "total_scan_vat_mass": "Scanned VAT mass (g)",
        "body_comp_total_fat_mass": "Total fat mass (g)",
    },
    "Fundus Imaging": {
        "average_width_mean": "Average width (pixels)",
        "fractal_dimension_mean": "Fractal dimension",
        "vessel_density_mean": "Vessel density",
    },
    "Ultrasound": {
        "speed_of_sound_m_s": "Liver sound speed (m/s)",
        "viscosity_pa_s": "Liver viscosity (Pa.s)",
        "elasticity_kpa": "Liver elasticity (kPa)",
        "attenuation_db_cm_mhz": "Liver attenuation (dB/cm/MHz)",
        "imt_mean": "Carotid - intima media thickness (mm)",
    },
    "Sleep Monitoring": {
        "odi": "ODI",
        "ahi": "AHI",
        "rdi": "RDI",
        "spo2_mean": "Mean oxygen saturation",
        "total_sleep_time": "Total sleep time (hr)",
        "total_wake_time": "Total wake time (hr)",
    },
    "Nutrition": {
        "pct_protein": "Median daily protein caloric intake (%)",
        "pct_fat": "Median daily lipid caloric intake (%)",
        "pct_carbs": "Median daily carbohydrate caloric intake (%)",
        "calories": "Median daily caloric intake (kcal)",
    },
}

# ── PNP3 column rename mapping ────────────────────────────────────────────────
PNP3_COLUMN_RENAME = {
    "bt__glucose": "bt_glucose", "bt__hba1c": "bt_hba1c",
    "bt__triglycerides": "bt_triglycerides",
    "bt__hdl_cholesterol": "bt_hdl_cholesterol",
    "bt__ldl_cholesterol": "bt_ldl_cholesterol",
    "bt__total_cholesterol": "bt_total_cholesterol",
    "bt__alt_gpt": "bt_alt", "bt__ggt": "bt_ggt", "bt__crp_hs": "bt_crp",
    "bt__insulin": "bt_insulin_0min",
    "bt__creatinine": "bt_creatinine",
    "bt__wbc": "wbc",
    "waist": "waist_circumference",
    "hips": "hip_circumference",
    "whr": "waist_to_hip_ratio",
    "sitting_blood_pressure_systolic": "sbp",
    "sitting_blood_pressure_diastolic": "dbp",
}

# ── Publication style ─────────────────────────────────────────────────────────
PUB_DPI = 300
PUB_FONT = "Arial"
PUB_FONT_FALLBACK = ["Arial", "Helvetica", "DejaVu Sans"]

# ── Discordance-profile variables (used by Fig 3C/D small-multiples) ────────
# Historically named "RADAR_VARIABLES" when panels C/D were drafted as radar
# charts; retained for compatibility. Per Figure_notes_15_04 #5: drop calculated
# IR surrogates (METS-IR, TyG, TG/HDL, LAP) so the panels show only directly
# measured clinical phenotypes; keep liver attenuation; add sleep (ODI, AHI)
# and renal (eGFR) parameters. ODI and eGFR are computed into viz_data but
# omitted from the Fig 3C/D plot itself (see config.ORGAN_GROUPS).
RADAR_VARIABLES = {
    "attenuation_db_cm_mhz": "Liver Attenuation",
    "bt_triglycerides": "Triglycerides",
    "bt_hdl_cholesterol": "HDL Cholesterol",
    "sbp": "Systolic BP",
    "dbp": "Diastolic BP",
    "bt_alt": "ALT",
    "bt_ggt": "GGT",
    "imt_mean": "Carotid IMT",
    "odi": "ODI",
    "ahi": "AHI",
    "egfr": "eGFR",
}

# ── Discordance group colors ─────────────────────────────────────────────────
# Residual-based labels renamed per feedback 2026-04-16 to describe the
# direction relative to expectation ("VAT Above/Below X-Expected" /
# "VAT X-Expected"). The clinical-threshold sensitivity keeps its
# established labels (Concordant High/Low, TOFI, MHO, Hidden IR,
# Glycemic Only) as those are established clinical phenotype terms.
DISCORDANCE_PALETTE = {
    # Residual-based (Figure 3 main, Supplementary Figure S8 SD=2)
    "VAT Above BMI-Expected":  "#D55E00",
    "VAT BMI-Expected":        "#0072B2",
    "VAT Below BMI-Expected":  "#009E73",
    "VAT Above HbA1c-Expected": "#D55E00",
    "VAT HbA1c-Expected":       "#0072B2",
    "VAT Below HbA1c-Expected": "#009E73",
    # Clinical-threshold sensitivity (Supplementary Figure S7)
    "Concordant High": "#D55E00",
    "Concordant Low": "#009E73",
    "TOFI": "#CC79A7",
    "MHO": "#56B4E9",
    "Hidden IR": "#D55E00",      # threshold-based VAT-HbA1c (normal HbA1c + high VAT)
    "Glycemic Only": "#009E73",  # threshold-based VAT-HbA1c (prediabetic + low VAT)
}

# ── Organ-system grouping for Fig 3C/D small-multiples forest ───────────────
# Ordered list of (organ label, [variables]) — preserves panel order and keeps
# organ-related features adjacent in the 3×3 small-multiples grid. Uses a
# subset of RADAR_VARIABLES: ODI is omitted because it duplicates AHI's signal,
# and eGFR is omitted because its effect size is negligible across all groups
# (|z| < 0.15). Both remain in viz_data for supplementary tables.
ORGAN_GROUPS = [
    ("Adipose / Lipid", ["attenuation_db_cm_mhz", "bt_triglycerides", "bt_hdl_cholesterol"]),
    ("Vascular",        ["sbp", "dbp", "imt_mean"]),
    ("Hepatic",         ["bt_alt", "bt_ggt"]),
    ("Sleep",           ["ahi"]),
]

# ── Sex colors ────────────────────────────────────────────────────────────────
SEX_PALETTE = {"Male": "#0072B2", "Female": "#D55E00"}

# ── NMR metabolite full names (Nightingale Health platform) ──────────────────
def metabolite_label(abbr: str) -> str:
    """Return human-readable label for a Nightingale NMR metabolite abbreviation."""
    return NMR_METABOLITE_LABELS.get(abbr, abbr.replace("_", " ").title())

NMR_METABOLITE_LABELS = {
    # Amino acids
    "ala": "Alanine", "gln": "Glutamine", "gly": "Glycine", "his": "Histidine",
    "ile": "Isoleucine", "leu": "Leucine", "val": "Valine", "phe": "Phenylalanine",
    "tyr": "Tyrosine", "total_bcaa": "Total BCAA",
    # Ketone bodies
    "acetate": "Acetate", "acetoacetate": "Acetoacetate", "acetone": "Acetone",
    "bohbutyrate": "3-Hydroxybutyrate", "citrate": "Citrate", "pyruvate": "Pyruvate",
    "lactate": "Lactate",
    # Glycolysis / inflammation
    "glucose": "Glucose", "glyca": "Glycoprotein Acetyls (GlycA)",
    "creatinine": "Creatinine", "albumin": "Albumin",
    # Apolipoproteins
    "apoa1": "Apolipoprotein A-I", "apob": "Apolipoprotein B",
    "apob_by_apoa1": "ApoB/ApoA-I Ratio",
    # Total lipids
    "total_c": "Total Cholesterol", "total_ce": "Total Cholesteryl Esters",
    "total_fc": "Total Free Cholesterol", "total_tg": "Total Triglycerides",
    "total_pl": "Total Phospholipids", "total_l": "Total Lipids",
    "total_p": "Total Particles", "total_fa": "Total Fatty Acids",
    "non_hdl_c": "Non-HDL Cholesterol", "remnant_c": "Remnant Cholesterol",
    "clinical_ldl_c": "Clinical LDL Cholesterol",
    "tg_by_pg": "TG/Phosphoglyceride Ratio",
    # Fatty acids
    "sfa": "Saturated FA", "sfa_pct": "Saturated FA %",
    "mufa": "Monounsaturated FA", "mufa_pct": "Monounsaturated FA %",
    "pufa": "Polyunsaturated FA", "pufa_pct": "Polyunsaturated FA %",
    "pufa_by_mufa": "PUFA/MUFA Ratio",
    "omega_3": "Omega-3 FA", "omega_3_pct": "Omega-3 FA %",
    "omega_6": "Omega-6 FA", "omega_6_pct": "Omega-6 FA %",
    "omega_6_by_omega_3": "Omega-6/Omega-3 Ratio",
    "la": "Linoleic Acid", "la_pct": "Linoleic Acid %",
    "dha": "DHA", "dha_pct": "DHA %",
    "unsaturation": "Degree of Unsaturation",
    # Phospholipids / sphingolipids
    "phosphatidylc": "Phosphatidylcholine",
    "phosphoglyc": "Phosphoglycerides",
    "sphingomyelins": "Sphingomyelins", "cholines": "Total Cholines",
    # HDL subfractions
    "hdl_c": "HDL Cholesterol", "hdl_ce": "HDL Cholesteryl Esters",
    "hdl_fc": "HDL Free Cholesterol", "hdl_tg": "HDL Triglycerides",
    "hdl_pl": "HDL Phospholipids", "hdl_l": "HDL Total Lipids",
    "hdl_p": "HDL Particles", "hdl_size": "HDL Size (nm)",
    # LDL subfractions
    "ldl_c": "LDL Cholesterol", "ldl_ce": "LDL Cholesteryl Esters",
    "ldl_fc": "LDL Free Cholesterol", "ldl_tg": "LDL Triglycerides",
    "ldl_pl": "LDL Phospholipids", "ldl_l": "LDL Total Lipids",
    "ldl_p": "LDL Particles", "ldl_size": "LDL Size (nm)",
    # VLDL subfractions
    "vldl_c": "VLDL Cholesterol", "vldl_ce": "VLDL Cholesteryl Esters",
    "vldl_fc": "VLDL Free Cholesterol", "vldl_tg": "VLDL Triglycerides",
    "vldl_pl": "VLDL Phospholipids", "vldl_l": "VLDL Total Lipids",
    "vldl_p": "VLDL Particles", "vldl_size": "VLDL Size (nm)",
    # IDL subfractions
    "idl_c": "IDL Cholesterol", "idl_ce": "IDL Cholesteryl Esters",
    "idl_fc": "IDL Free Cholesterol", "idl_tg": "IDL Triglycerides",
    "idl_pl": "IDL Phospholipids", "idl_l": "IDL Total Lipids",
    "idl_p": "IDL Particles",
    # Size-specific subfractions (prefixed s_, m_, l_, xl_, xs_, xxl_)
    **{f"{sz}_{lipo}_{comp}": f"{sz_label} {lipo_label} {comp_label}"
       for sz, sz_label in [("xs", "XS"), ("s", "Small"), ("m", "Medium"),
                            ("l", "Large"), ("xl", "XL"), ("xxl", "XXL")]
       for lipo, lipo_label in [("vldl", "VLDL"), ("ldl", "LDL"), ("hdl", "HDL")]
       for comp, comp_label in [("c", "Cholesterol"), ("ce", "Cholesteryl Esters"),
                                ("fc", "Free Cholesterol"), ("tg", "Triglycerides"),
                                ("pl", "Phospholipids"), ("l", "Total Lipids"),
                                ("p", "Particles")]},
    # Compositional *_pct labels read as "<component> % in <size> <lipoprotein>"
    # to make it clear the value is the lipid-composition fraction of the subfraction
    # (not a fraction of total plasma).
    **{f"{sz}_{lipo}_{comp}_pct": f"{comp_label} % in {sz_label} {lipo_label}"
       for sz, sz_label in [("xs", "XS"), ("s", "Small"), ("m", "Medium"),
                            ("l", "Large"), ("xl", "XL"), ("xxl", "XXL")]
       for lipo, lipo_label in [("vldl", "VLDL"), ("ldl", "LDL"), ("hdl", "HDL")]
       for comp, comp_label in [("c", "Cholesterol"), ("ce", "Cholesteryl Esters"),
                                ("fc", "Free Cholesterol"), ("tg", "TG"),
                                ("pl", "Phospholipids")]},
}
