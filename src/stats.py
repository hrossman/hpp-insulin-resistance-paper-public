"""Statistical utilities: bootstrap CI, FDR correction, sex-difference tests."""

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


def bootstrap_spearman_ci(x, y, n_boot: int = 1000, ci: float = 0.95,
                          seed: int = 42) -> tuple[float, float, float, float]:
    """Compute Spearman rho with bootstrap confidence interval.

    Returns (rho, ci_low, ci_high, p_value).
    """
    rng = np.random.default_rng(seed)
    mask = pd.notna(x) & pd.notna(y)
    x_clean = np.asarray(x)[mask]
    y_clean = np.asarray(y)[mask]
    if len(x_clean) < 10:
        return np.nan, np.nan, np.nan, np.nan

    rho, p_value = sp_stats.spearmanr(x_clean, y_clean)
    boot_rhos = np.empty(n_boot)
    n = len(x_clean)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_rhos[i], _ = sp_stats.spearmanr(x_clean[idx], y_clean[idx])

    alpha = (1 - ci) / 2
    ci_low = np.nanpercentile(boot_rhos, alpha * 100)
    ci_high = np.nanpercentile(boot_rhos, (1 - alpha) * 100)
    return rho, ci_low, ci_high, p_value


def fdr_correction(pvalues, alpha: float = 0.05, method: str = "fdr_bh"):
    """Apply Benjamini-Hochberg FDR correction.

    Returns (reject, qvalues) arrays.
    """
    from statsmodels.stats.multitest import multipletests

    pvals = np.asarray(pvalues, dtype=float)
    valid = ~np.isnan(pvals)
    reject_out = np.full(len(pvals), False)
    qvals_out = np.full(len(pvals), np.nan)

    if valid.sum() == 0:
        return reject_out, qvals_out

    reject, pvals_corr, _, _ = multipletests(pvals[valid], alpha=alpha, method=method)
    reject_out[valid] = reject
    qvals_out[valid] = pvals_corr
    return reject_out, qvals_out


def pairwise_spearman(df: pd.DataFrame, cols_a: list[str], cols_b: list[str],
                      min_n: int = 10) -> pd.DataFrame:
    """Compute Spearman correlations for all (a, b) pairs."""
    rows = []
    for a in cols_a:
        if a not in df.columns:
            continue
        for b in cols_b:
            if b not in df.columns:
                continue
            mask = df[[a, b]].dropna()
            if len(mask) < min_n:
                continue
            rho, p = sp_stats.spearmanr(mask[a], mask[b])
            rows.append({"col_a": a, "col_b": b, "rho": rho, "pvalue": p, "n": len(mask)})
    return pd.DataFrame(rows)


def median_impute(X: np.ndarray) -> np.ndarray:
    """Replace NaNs with column medians in-place. Returns X."""
    for j in range(X.shape[1]):
        col_med = np.nanmedian(X[:, j])
        X[np.isnan(X[:, j]), j] = col_med
    return X


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute R-squared."""
    mask = ~np.isnan(y_pred)
    ss_res = np.sum((y_true[mask] - y_pred[mask]) ** 2)
    ss_tot = np.sum((y_true[mask] - y_true[mask].mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


def cv_predict(X, y, model_cls, model_kwargs, n_folds: int = 5):
    """Cross-validated prediction.

    Returns (predictions, per-fold metrics, final model, fold_ids) where
    fold_ids[i] is the fold index in which sample i was in the test set.
    """
    from sklearn.model_selection import KFold

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    preds = np.full(len(y), np.nan)
    fold_ids = np.full(len(y), -1, dtype=int)
    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
        model = model_cls(**model_kwargs)
        model.fit(X[train_idx], y[train_idx])
        y_pred = model.predict(X[test_idx])
        preds[test_idx] = y_pred
        fold_ids[test_idx] = fold
        fold_metrics.append({
            "fold": fold,
            "r2": compute_r2(y[test_idx], y_pred),
            "rho": float(sp_stats.spearmanr(y[test_idx], y_pred)[0]),
        })

    # Train final model on full data (for SHAP etc.)
    final_model = model_cls(**model_kwargs)
    final_model.fit(X, y)
    return preds, fold_metrics, final_model, fold_ids


def kruskal_feature_test(df: pd.DataFrame, group_col: str,
                         feature_cols: list[str], fdr: bool = True) -> pd.DataFrame:
    """Kruskal-Wallis test per feature across groups. Optionally applies FDR."""
    groups = df[group_col].dropna().unique()
    rows = []
    for feat in feature_cols:
        if feat not in df.columns:
            continue
        group_data = [df.loc[df[group_col] == g, feat].dropna() for g in groups]
        group_data = [g for g in group_data if len(g) >= 3]
        if len(group_data) < 2:
            continue
        h, p = sp_stats.kruskal(*group_data)
        row = {"feature": feat, "H_statistic": h, "pvalue": p}
        for g in groups:
            vals = df.loc[df[group_col] == g, feat].dropna()
            row[f"{g}_mean"] = vals.mean() if len(vals) > 0 else np.nan
            row[f"{g}_n"] = len(vals)
        rows.append(row)

    result = pd.DataFrame(rows)
    if fdr and len(result) > 0 and "pvalue" in result.columns:
        reject, qvals = fdr_correction(result["pvalue"].values)
        result["qvalue"] = qvals
        result["significant"] = reject
    return result


def format_pvalue(p: float) -> str:
    """Report p-values as '<0.05' when significant, else 3 sig figs.

    Shared formatter used by Table 1 (scripts/s02_describe.py) and the
    merged PNP3 vs matched-HPP supplementary table
    (scripts/s06_validation.py). Per reviewer feedback 2026-04-15
    items 1 and 3.
    """
    if np.isnan(p):
        return ""
    if p < 0.05:
        return "<0.05"
    return f"{p:.3g}"


def sex_difference_test(male_vals, female_vals):
    """Test for sex differences.

    Uses Mann-Whitney U if |skewness| > 2, else Welch's t-test.
    Returns (statistic, p_value, test_name).
    """
    m = pd.Series(male_vals).dropna()
    f = pd.Series(female_vals).dropna()

    if len(m) < 3 or len(f) < 3:
        return np.nan, np.nan, "insufficient_data"

    if abs(m.skew()) > 2 or abs(f.skew()) > 2:
        stat, p = sp_stats.mannwhitneyu(m, f, alternative="two-sided")
        return stat, p, "Mann-Whitney U"
    else:
        stat, p = sp_stats.ttest_ind(m, f, equal_var=False)
        return stat, p, "Welch's t-test"
