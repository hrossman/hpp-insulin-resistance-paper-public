"""s09_cgm_discordance: CGM parameters across discordant VAT phenotypes.

Tests whether the 29 IGLU CGM-derived metrics discriminate between the
residual-based discordance groups defined in :mod:`scripts.s07_discordance`:

- VAT-BMI axis: VAT Above BMI-Expected / VAT BMI-Expected /
  VAT Below BMI-Expected
- VAT-HbA1c axis: VAT Above HbA1c-Expected / VAT HbA1c-Expected /
  VAT Below HbA1c-Expected

Three lines of evidence are produced:

1. Per-metric Kruskal-Wallis across the 3 groups (FDR-corrected) and
   per-contrast Cohen's d versus the Concordant reference group.
   Rendered as Figure 3E (curated 16-metric subset) and reported in full in
   Supplementary Table S11.
2. Per-metric AUC with 1000-iter stratified bootstrap 95% CIs for the
   four discordant-vs-Concordant binary contrasts. Rendered as Supp Fig S10A.
3. Two mini logistic-regression probes per "interesting" contrast
   (VAT Above HbA1c-Expected vs Expected, VAT Above BMI-Expected vs
   Concordant): a variability-only model (MAGE, CV, MODD, CONGA, GVP,
   LBGI, HBGI, ADRR) and the same model augmented with iglu_mean.
   Quantifies whether CGM carries signal beyond mean glycemia for
   detecting hidden visceral IR. Rendered as Supp Fig S10B.

Rendering lives in ``scripts/figures/fig3_discordance.py`` (Fig 3E) and
``scripts/figures/fig_supplementary.py`` (Supp S10), both of which import
helpers from ``scripts/figures/fig5_cgm_discordance.py``. This script only
saves viz_data and supplementary tables.

Outputs (viz_data filenames retain the historical ``fig5*`` prefix for
compatibility with the shared plotting helpers):
    output/viz_data/fig5a_cgm_effects.csv       # Cohen's d per metric × contrast
    output/viz_data/fig5b_cgm_auc.csv           # per-metric AUC + bootstrap CI
    output/viz_data/fig5c_cgm_model_auc.csv     # logistic-regression AUC
    output/supplementary/cgm_discordance_kruskal.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.stats import kruskal_feature_test
from src.plotting import ensure_output_dirs, save_supplementary, save_viz_data


# ── Config ───────────────────────────────────────────────────────────────────

# Variability metrics used for the "beyond mean glycemia" probe. These are
# ~orthogonal to mean glucose by construction — they quantify dispersion,
# excursions, and day-to-day variation rather than level.
VARIABILITY_METRICS = [
    "iglu_mage", "iglu_cv", "iglu_modd", "iglu_conga", "iglu_gvp",
    "iglu_lbgi", "iglu_hbgi", "iglu_adrr",
]

# Four discordant-vs-Concordant contrasts. The "positive" class is the
# discordant group; "reference" is the Concordant group on that axis.
CONTRASTS = [
    ("VAT-BMI",   "group_vat_bmi",   "VAT BMI-Expected",
     "VAT Above BMI-Expected",  "VAT Above BMI-Expected vs Expected"),
    ("VAT-BMI",   "group_vat_bmi",   "VAT BMI-Expected",
     "VAT Below BMI-Expected",  "VAT Below BMI-Expected vs Expected"),
    ("VAT-HbA1c", "group_vat_hba1c", "VAT HbA1c-Expected",
     "VAT Above HbA1c-Expected", "VAT Above HbA1c-Expected vs Expected"),
    ("VAT-HbA1c", "group_vat_hba1c", "VAT HbA1c-Expected",
     "VAT Below HbA1c-Expected", "VAT Below HbA1c-Expected vs Expected"),
]

BOOTSTRAP_ITERS = 1000
BOOTSTRAP_SEED = 42


# ── Helpers ──────────────────────────────────────────────────────────────────

def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Pooled-SD Cohen's d (mean_a - mean_b) / sd_pooled."""
    a = np.asarray(a, dtype=float); a = a[~np.isnan(a)]
    b = np.asarray(b, dtype=float); b = b[~np.isnan(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan
    sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) /
                 (len(a) + len(b) - 2))
    if sd == 0:
        return np.nan
    return (a.mean() - b.mean()) / sd


def _auc_with_bootstrap_ci(x: np.ndarray, y: np.ndarray, *,
                           n_boot: int = BOOTSTRAP_ITERS,
                           seed: int = BOOTSTRAP_SEED) -> tuple:
    """AUC + percentile bootstrap 95% CI (stratified resample)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    mask = ~np.isnan(x)
    x, y = x[mask], y[mask]
    if len(x) < 10 or len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan, int(mask.sum())
    try:
        auc = float(roc_auc_score(y, x))
    except ValueError:
        return np.nan, np.nan, np.nan, int(mask.sum())

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    boot_aucs = np.empty(n_boot)
    for i in range(n_boot):
        p = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        n = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([p, n])
        try:
            boot_aucs[i] = roc_auc_score(y[idx], x[idx])
        except ValueError:
            boot_aucs[i] = np.nan
    lo, hi = np.nanpercentile(boot_aucs, [2.5, 97.5])
    return auc, float(lo), float(hi), int(mask.sum())


def _cv_auc_with_bootstrap_ci(X: np.ndarray, y: np.ndarray, *,
                              n_boot: int = BOOTSTRAP_ITERS,
                              seed: int = BOOTSTRAP_SEED) -> tuple:
    """5-fold CV AUC on the out-of-fold probabilities, with bootstrap 95% CI.

    The logistic regression (after median imputation and z-scoring) is
    cross-validated once; the bootstrap is then applied to the resulting
    out-of-fold probabilities, which is the standard way to get a CI for a
    CV point estimate without re-fitting.
    """
    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  StandardScaler()),
        ("clf",    LogisticRegression(max_iter=5000)),
    ])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    probs = cross_val_predict(model, X, y, cv=skf, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(y, probs))

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    boot_aucs = np.empty(n_boot)
    for i in range(n_boot):
        p = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        n = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([p, n])
        try:
            boot_aucs[i] = roc_auc_score(y[idx], probs[idx])
        except ValueError:
            boot_aucs[i] = np.nan
    lo, hi = np.nanpercentile(boot_aucs, [2.5, 97.5])
    return auc, float(lo), float(hi)


# ── Analyses ─────────────────────────────────────────────────────────────────

def load_cgm_discordance_frame(data_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load cohort and discordance groups, merge, restrict to CGM-available."""
    cohort = pd.read_parquet(data_dir / "hpp_cohort.parquet")
    groups = pd.read_csv(data_dir / "discordance_groups.csv")
    df = cohort.merge(groups, on="participant_id", how="inner")
    df = df[df["iglu_mean"].notna()].copy()
    iglu_cols = [c for c in config.ALL_IGLU if c in df.columns]
    return df, iglu_cols


def compute_univariate_kruskal(df: pd.DataFrame, iglu_cols: list[str]) -> pd.DataFrame:
    """Per-axis Kruskal-Wallis across groups for all IGLU metrics (FDR)."""
    frames = []
    for axis, col in [("VAT-BMI", "group_vat_bmi"),
                      ("VAT-HbA1c", "group_vat_hba1c")]:
        sub = df.dropna(subset=[col])
        if sub.empty:
            continue
        res = kruskal_feature_test(sub, col, iglu_cols, fdr=True)
        res["axis"] = axis
        n_sig = int(res["significant"].sum()) if "significant" in res.columns else 0
        print(f"    {axis}: N={len(sub):,}, {n_sig}/{len(res)} IGLU metrics FDR-significant")
        frames.append(res)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def compute_effects(df: pd.DataFrame, iglu_cols: list[str],
                    kruskal_df: pd.DataFrame) -> pd.DataFrame:
    """Per-metric × per-contrast Cohen's d (discordant vs reference) + q-value.

    Output columns: axis, contrast, group, feature, cohens_d, qvalue, n_pos, n_neg.
    """
    q_lookup: dict[tuple[str, str], float] = {}
    if "qvalue" in kruskal_df.columns:
        for _, r in kruskal_df.iterrows():
            q_lookup[(r["axis"], r["feature"])] = r["qvalue"]

    rows = []
    for axis, col, ref, pos, label in CONTRASTS:
        sub = df.dropna(subset=[col])
        ref_vals = sub.loc[sub[col] == ref]
        pos_vals = sub.loc[sub[col] == pos]
        if ref_vals.empty or pos_vals.empty:
            continue
        for feat in iglu_cols:
            rows.append({
                "axis": axis, "contrast": label,
                "group": pos, "reference": ref, "feature": feat,
                "cohens_d": _cohens_d(pos_vals[feat], ref_vals[feat]),
                "qvalue": q_lookup.get((axis, feat), np.nan),
                "n_pos": int(pos_vals[feat].notna().sum()),
                "n_neg": int(ref_vals[feat].notna().sum()),
            })
    return pd.DataFrame(rows)


def compute_per_metric_auc(df: pd.DataFrame, iglu_cols: list[str], *,
                           n_boot: int = BOOTSTRAP_ITERS) -> pd.DataFrame:
    """Per-metric AUC (+ bootstrap 95% CI) for each discordant-vs-Expected contrast."""
    rows = []
    for axis, col, ref, pos, label in CONTRASTS:
        sub = df[df[col].isin([ref, pos])].copy()
        y = (sub[col] == pos).astype(int).values
        for feat in iglu_cols:
            auc, lo, hi, n = _auc_with_bootstrap_ci(sub[feat].values, y, n_boot=n_boot)
            rows.append({
                "axis": axis, "contrast": label,
                "group": pos, "reference": ref, "feature": feat,
                "auc": auc, "ci_low": lo, "ci_high": hi,
                "n_total": n,
                "n_pos": int((y == 1).sum()),
                "n_neg": int((y == 0).sum()),
            })
    return pd.DataFrame(rows)


def compute_model_auc(df: pd.DataFrame, *, n_boot: int = BOOTSTRAP_ITERS) -> pd.DataFrame:
    """Logistic-regression AUC (variability vs variability+mean) per contrast.

    For each of the four contrasts, fit two models with 5-fold CV:
    - Model A: VARIABILITY_METRICS (MAGE, CV, MODD, CONGA, GVP, LBGI, HBGI, ADRR).
    - Model B: Model A + iglu_mean.

    Reports bootstrap 95% CI for both AUCs on the OOF probabilities.
    """
    rows = []
    for axis, col, ref, pos, label in CONTRASTS:
        sub = df[df[col].isin([ref, pos])].copy()
        y = (sub[col] == pos).astype(int).values
        if len(y) < 20 or y.sum() < 10 or (len(y) - y.sum()) < 10:
            continue

        X_a = sub[VARIABILITY_METRICS].values
        auc_a, lo_a, hi_a = _cv_auc_with_bootstrap_ci(X_a, y, n_boot=n_boot)

        X_b = sub[VARIABILITY_METRICS + ["iglu_mean"]].values
        auc_b, lo_b, hi_b = _cv_auc_with_bootstrap_ci(X_b, y, n_boot=n_boot)

        rows.append({
            "axis": axis, "contrast": label,
            "group": pos, "reference": ref,
            "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
            "model_a_auc": auc_a, "model_a_ci_low": lo_a, "model_a_ci_high": hi_a,
            "model_b_auc": auc_b, "model_b_ci_low": lo_b, "model_b_ci_high": hi_b,
            "delta_auc": auc_b - auc_a,
        })
        print(f"    {label} (N+={int(y.sum())}, N-={int((1-y).sum())}): "
              f"Model A (variability) AUC={auc_a:.3f} [{lo_a:.3f}, {hi_a:.3f}], "
              f"Model B (+ mean) AUC={auc_b:.3f} [{lo_b:.3f}, {hi_b:.3f}], "
              f"ΔAUC={auc_b - auc_a:+.3f}")
    return pd.DataFrame(rows)


# ── Runner ────────────────────────────────────────────────────────────────────

def run(output_dir: str = "output", *, n_boot: int = BOOTSTRAP_ITERS) -> None:
    ensure_output_dirs(output_dir)
    data_dir = Path(output_dir) / "data"

    print("Loading cohort + discordance groups...")
    df, iglu_cols = load_cgm_discordance_frame(data_dir)
    print(f"  Merged+CGM: {len(df):,} participants; {len(iglu_cols)} IGLU metrics")
    print(f"  VAT-BMI counts:   {df['group_vat_bmi'].value_counts().to_dict()}")
    print(f"  VAT-HbA1c counts: {df['group_vat_hba1c'].value_counts().to_dict()}")

    print("\nUnivariate Kruskal-Wallis per IGLU metric...")
    kruskal_df = compute_univariate_kruskal(df, iglu_cols)
    save_supplementary(kruskal_df, "cgm_discordance_kruskal", output_dir)

    print("\nPer-metric Cohen's d vs Expected...")
    effects_df = compute_effects(df, iglu_cols, kruskal_df)
    save_viz_data(effects_df, "fig5a_cgm_effects", output_dir)

    print(f"\nPer-metric AUC with bootstrap 95% CIs ({n_boot} iter)...")
    auc_df = compute_per_metric_auc(df, iglu_cols, n_boot=n_boot)
    save_viz_data(auc_df, "fig5b_cgm_auc", output_dir)

    print("\nLogistic-regression AUC probes (variability vs variability+mean)...")
    model_df = compute_model_auc(df, n_boot=n_boot)
    save_viz_data(model_df, "fig5c_cgm_model_auc", output_dir)

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    run(output_dir=args.output_dir)
