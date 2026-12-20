"""Fold-local revised comparisons. The archive's production I/O is intentionally absent."""

import re

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold

from src import config

from .cgm import ALTERNATE, METRICS, VARIANTS
from .common import AXES, KEY, VAT, interval, pipe, residual

DEM = ["age_years", "is_female"]
VAR = ["mage_iglu", "cv", "modd", "conga24", "gvp"]
KINDS = ("linear", "ridge", "gbr")
SIZE = ["bmi", "waist_circumference"]


def alt(cols):
    return [ALTERNATE.get(x, x) for x in cols]


def folds(d, seed=42):
    if not d[KEY].is_unique:
        raise ValueError("Participant reuse across folds")
    return KFold(5, shuffle=True, random_state=seed).split(d)


def regress(d, target, sets, kind, *, seed=42, nmr=False, clinical=False, explain=()):
    """Reuse the exact same folds within each comparison, including the rGV arm."""
    y = d[target].to_numpy()
    predictions = {}
    importance = {}
    panels = {}
    sizes = {}
    for name, cols in sets.items():
        if target in cols or KEY in cols:
            raise ValueError("Outcome or ID among predictors")
        pred = np.full(len(d), np.nan)
        sizes[name] = []
        imp = []
        values = []
        for tr, te in folds(d, seed):
            used = (
                [k for k in cols if d.iloc[tr][k].notna().mean() >= 0.8]
                if nmr
                else cols
            )
            if not used:
                raise ValueError("Empty training predictor set")
            sizes[name].append(len(used))
            estimator = {
                "linear": LinearRegression(),
                "ridge": Ridge(alpha=10 if nmr or clinical else 1),
                "gbr": GradientBoostingRegressor(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.1,
                    subsample=0.8,
                    random_state=42,
                ),
            }[kind]
            fit = pipe(estimator).fit(d.iloc[tr][used], y[tr])
            pred[te] = fit.predict(d.iloc[te][used])
            if name not in explain:
                continue
            if kind != "gbr":
                imp.append(dict(zip(used, abs(fit[-1].coef_))))
            else:
                sample = te[:256]
                x = fit[:-1].transform(d.iloc[sample][used])
                sv = shap.TreeExplainer(fit[-1]).shap_values(x)
                imp.append(dict(zip(used, np.abs(sv).mean(axis=0))))
                if name == "all_cgm_demographics":
                    values.append((x, sv))
                if name == "rgv_demographics":
                    perm = permutation_importance(
                        fit,
                        d.iloc[te][used],
                        y[te],
                        n_repeats=3,
                        random_state=42,
                        scoring="r2",
                    )
                    values.append(perm.importances_mean)
        if not np.isfinite(pred).all():
            raise ValueError("Missing out-of-fold scores")
        predictions[name] = pred
        if imp:
            importance[name] = pd.DataFrame(imp).mean()
        if values:
            panels[name] = (
                np.mean(values, axis=0)
                if name == "rgv_demographics"
                else tuple(np.vstack(part) for part in zip(*values))
            )
    return predictions, importance, panels, sizes


def classify(d, axis, seed=42):
    ys = np.full(len(d), np.nan)
    base = ["mean", *DEM]
    sets = {
        "mean_demographics": base,
        "plus_variability": base + VAR,
        "plus_rGV_variability": base + alt(VAR),
    }
    ps = {k: np.full(len(d), np.nan) for k in sets}
    for tr, te in folds(d, seed):
        train = d.iloc[tr]
        test = d.iloc[te]
        zt = residual(train, train, axis)
        ze = residual(train, test, axis)
        keep = zt >= -1
        valid = ze >= -1
        ys[te[valid]] = (ze[valid] > 1).astype(int)
        for name, cols in sets.items():
            model = pipe(LogisticRegression(max_iter=5000))
            model.fit(train.loc[keep, cols], (zt[keep] > 1).astype(int))
            ps[name][te[valid]] = model.predict_proba(test.loc[valid, cols])[:, 1]
    good = np.isfinite(ys)
    return good, ys[good], {k: v[good] for k, v in ps.items()}


def cgm_models(report, primary, m):
    """Cross-implementation, gap and first-day checks on the common eligible pool."""
    ids = set.intersection(*(set(m.loc[m.variant.eq(v), KEY]) for v in VARIANTS))
    frame = m[m[KEY].isin(ids)].merge(primary, on=KEY, validate="many_to_one")
    main = frame[frame.variant.eq("primary")].sort_values(KEY).reset_index(drop=True)
    rows = []
    agreement = []
    for left, right in ALTERNATE.items():
        err = abs(main[left] - main[right])
        agreement.append(
            {
                "metric": left,
                "alternate": right,
                "n": len(main),
                "rho": main[left].corr(main[right], method="spearman"),
                "median_absolute_difference": err.median(),
                "max_absolute_difference": err.max(),
            }
        )
    report.table("implementation_agreement", agreement)
    for v, sub in frame.groupby("variant"):
        for x in METRICS + list(ALTERNATE.values()) + ["mag15"]:
            for target in config.IR_MEASURES:
                pair = sub[[x, target]].dropna()
                rows.append(
                    {
                        "variant": v,
                        "metric": x,
                        "target": target,
                        "n": len(pair),
                        "rho": spearmanr(pair[x], pair[target]).statistic,
                    }
                )
    correlations = report.table("all_cgm_correlations", rows)
    report.table(
        "S4b",
        correlations[
            (correlations.variant == "primary")
            & (correlations.target == VAT)
            & correlations.metric.isin(METRICS)
        ],
    )
    common = ["mean", *DEM, *SIZE]
    regular = {
        "demographics": DEM,
        "mean_demographics": ["mean", *DEM],
        "all_cgm_demographics": METRICS + DEM,
        "mean_demographics_BMI_waist": common,
        "all_cgm_demographics_BMI_waist": METRICS + DEM + SIZE,
    }
    extra = {
        "BMI_waist_plus_dispersion": common + ["sd", "cv"],
        "BMI_waist_plus_temporal": common + ["mage_iglu", "modd", "conga24"],
        "BMI_waist_plus_rate_change": common + ["gvp", "mag60", "sd_roc"],
        "rgv_demographics": alt(METRICS) + DEM,
    }
    comparator = {
        "age_sex_BMI": DEM + ["bmi"],
        "age_sex_BMI_waist": DEM + SIZE,
        "age_sex_BMI_CGM": METRICS + DEM + ["bmi"],
        "age_sex_BMI_waist_CGM": METRICS + DEM + SIZE,
        "age_sex_waist_CGM": METRICS + DEM + ["waist_circumference"],
    }
    regressions = []
    comparisons = []
    classifications = []
    signed = []
    splits = []
    implementation = []
    ranks = {}
    explanation = {}
    increments = []
    for v in VARIANTS:
        d = (
            frame[frame.variant.eq(v)]
            .sort_values(KEY)
            .dropna(subset=DEM + SIZE + [VAT])
            .reset_index(drop=True)
        )
        print("CGM models", v, len(d), flush=True)
        y = d[VAT].to_numpy()
        for kind in KINDS if v == "primary" else ("ridge",):
            sets = regular | extra | comparator if v == "primary" else regular
            ps, imp, panels, _ = regress(
                d,
                VAT,
                sets,
                kind,
                explain=("all_cgm_demographics", "rgv_demographics")
                if v == "primary"
                else (),
            )
            subset = {k: ps[k] for k in sets if k not in comparator}
            regressions.extend(
                dict(variant=v, model=kind, **r)
                for r in interval(y, subset, r2_score, report.draws())
            )
            sets2 = {
                k: ps[k]
                for k in (
                    "mean_demographics_BMI_waist",
                    "all_cgm_demographics_BMI_waist",
                )
            }
            increments.extend(
                dict(variant=v, model=kind, **r)
                for r in interval(y, sets2, r2_score, report.draws())
            )
            if v == "primary":
                comparisons.extend(
                    dict(model=kind, **r)
                    for r in interval(
                        y,
                        {k: ps[k] for k in comparator},
                        r2_score,
                        report.draws(),
                        base="age_sex_BMI_waist",
                    )
                )
                ranks[kind] = imp["all_cgm_demographics"]
                if kind == "gbr":
                    implementation.extend(
                        dict(measure="VAT_R2", **r)
                        for r in interval(
                            y,
                            {
                                k: ps[k]
                                for k in ("all_cgm_demographics", "rgv_demographics")
                            },
                            r2_score,
                            report.draws(),
                        )
                    )
                    explanation = {
                        "shap": panels["all_cgm_demographics"],
                        "columns": METRICS + DEM,
                        "observed": y,
                        "predicted": ps["all_cgm_demographics"],
                    }
                    report.table(
                        "rgv_importance",
                        pd.DataFrame(
                            {
                                "metric": alt(METRICS) + DEM,
                                "heldout_permutation_loss": panels["rgv_demographics"],
                                "mean_abs_shap": imp["rgv_demographics"].values,
                            }
                        ),
                    )
        for axis in AXES:
            b = d.dropna(subset=[axis]).reset_index(drop=True)
            mask, yc, scores = classify(b, axis)
            summary = interval(yc, scores, roc_auc_score, report.draws())
            classifications.extend(
                dict(variant=v, axis=axis, above=int(yc.sum()), **r) for r in summary
            )
            if v == "primary":
                if axis == "bt_hba1c":
                    implementation.extend(
                        dict(measure="HbA1c_AUC", **r) for r in summary
                    )
                for metric in METRICS:
                    raw = b.loc[mask, metric].to_numpy()
                    result = interval(yc, {metric: raw}, roc_auc_score, report.draws())[
                        0
                    ]
                    signed.append(dict(axis=axis, above=int(yc.sum()), **result))
        if v == "primary":
            for seed in (7, 20261014):
                scores = regress(
                    d, VAT, {k: regular[k] for k in sets2}, "ridge", seed=seed
                )[0]
                _, yc, pc = classify(b, "bt_hba1c", seed)
                splits.append(
                    {
                        "seed": seed,
                        "n": len(yc),
                        **{k: r2_score(y, s) for k, s in scores.items()},
                        **{k: roc_auc_score(yc, s) for k, s in pc.items()},
                    }
                )
    report.table("split_checks", splits)
    report.table("S7a", comparisons)
    reg = report.table("regression_variants", regressions)
    report.table("S7b", reg[(reg.variant == "primary") & reg.inputs.isin(regular)])
    report.table("increment_beyond_mean_and_size", increments)
    cls = report.table("classification_variants", classifications)
    report.table("S4a", cls[(cls.axis == "bt_hba1c") & (cls.variant == "primary")])
    report.table("S4c", implementation)
    report.table("signed_auc", signed)
    feature_ranks = pd.DataFrame(ranks).rename(columns={"gbr": "heldout_shap"})
    report.table("feature_ranks", feature_ranks.rename_axis("input").reset_index())
    report.table(
        "rank_correlations",
        feature_ranks.corr(method="spearman").rename_axis("model").reset_index(),
    )
    return main, explanation


def nmr_models(report, primary, nmr):
    """Run specimen, analyte and fold-specific quality gates before prediction."""
    n = nmr.rename(
        columns={"toy_00": "Glucose", "toy_01": "Total_TG", "toy_02": "GlycA"}
    ).copy()
    features = list(n.columns.drop(KEY))
    flags = [
        "Medium_ethanol",
        "High_ethanol",
        "Isopropyl_alcohol",
        "High_lactate",
        "Low_protein",
    ]
    n[flags] = 0
    n.loc[0, "High_lactate"] = 1
    n["batch"] = "TEST"
    for k in features:
        n[k + "_tag"] = np.nan
    n.loc[1, "GlycA_tag"] = 1
    n = pd.concat([n, n.tail(1)], ignore_index=True)
    n = n[~n.duplicated(KEY, keep=False)].copy()
    n = n.loc[~n[flags].eq(1).any(axis=1)].copy()
    for k in features:
        n[k] = n[k].where(n[k + "_tag"].isna())
    if len(n) != len(nmr) - 2 or pd.notna(n.loc[1, "GlycA"]):
        raise ValueError("NMR specimen or analyte QC failed")
    nonlipid = [
        k
        for k in features
        if k != "Glucose"
        and not re.search(
            "VLDL|LDL|HDL|IDL|^Total_[CTPLF]|^Remnant|^Clinical_|^non_|Apo|_FA|Omega|PUFA|MUFA|SFA|^LA$|^DHA$|Unsaturation|Phosph|Cholin|Sphingo|TG_by",
            k,
        )
    ]
    a = primary.merge(n[[KEY] + features], on=KEY, validate="one_to_one")
    sets = {
        "demographics_bmi": DEM + ["bmi"],
        "NMR_all": features,
        "NMR_component_excluded": nonlipid,
        "NMR_plus_demographics_bmi": features + DEM + ["bmi"],
    }
    rows = []
    for target in [VAT, "tyg_index", "mets_ir", "tg_hdl_ratio", "ag_ratio"]:
        print("Metabolomics", target, flush=True)
        d = a.dropna(subset=[target, *DEM, "bmi"]).reset_index(drop=True)
        for kind in ("ridge", "gbr"):
            explain = ["NMR_all"] if kind == "gbr" and target == VAT else []
            ps, imp, _, sizes = regress(
                d, target, sets, kind, nmr=True, explain=explain
            )
            if explain:
                report.table(
                    "vat_nmr_shap",
                    imp["NMR_all"]
                    .rename("mean_abs_shap")
                    .sort_values(ascending=False)
                    .rename_axis("biomarker")
                    .reset_index(),
                )
            for rec in interval(d[target].to_numpy(), ps, r2_score, report.draws()):
                k = rec["inputs"]
                rows.append(
                    dict(
                        target=target,
                        model=kind,
                        min_features=min(sizes[k]),
                        max_features=max(sizes[k]),
                        **rec,
                    )
                )
    report.table("S10a", rows)
    return a, features


def clinical_models(report, primary):
    d = primary.dropna(subset=DEM + SIZE + [VAT]).reset_index(drop=True)
    # Keep the archived revision order even when two columns encode the same
    # information. Tree split ties can depend on feature position.
    routine = DEM + ["bmi", "height", "weight", "sbp", "dbp"]
    sets = {
        "age_sex": DEM,
        "BMI_age_sex": DEM + ["bmi"],
        "waist_age_sex": DEM + ["waist_circumference"],
        "source_anthropometry": routine,
        "source_circumferences": routine
        + ["waist_circumference", "hip_circumference", "waist_to_hip_ratio"],
    }
    rows = []
    for kind in ("ridge", "gbr"):
        ps = regress(d, VAT, sets, kind, clinical=True)[0]
        rows.extend(
            dict(model=kind, **r)
            for r in interval(d[VAT].to_numpy(), ps, r2_score, report.draws())
        )
    report.table("S7c", rows)
