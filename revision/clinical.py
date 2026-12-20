"""Descriptive cohort, panel timing, residual profiles and DXA precision checks."""

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, kruskal

from src import config

from .cgm import METRICS
from .common import AXES, GROUPS, KEY, VAT, group, residual

PROFILE = [
    "attenuation_db_cm_mhz",
    "bt_triglycerides",
    "bt_hdl_cholesterol",
    "sbp",
    "dbp",
    "imt_mean",
    "bt_alt",
    "bt_ggt",
    "ahi",
]
IR = list(config.IR_MEASURES)


def blood_selection(report, d, rng):
    """Apply panel-level timing and completeness rules to fabricated test dates."""
    tests = ["bt_hba1c", "bt_glucose", "bt_triglycerides", "bt_hdl_cholesterol"]
    full = d[[KEY] + tests].assign(lag=rng.choice([-300, -60, 10, 270], size=len(d)))
    early = full.copy()
    early["lag"] = -20
    early["bt_hba1c"] = rng.permutation(early.bt_hba1c)
    early["bt_triglycerides"] = np.nan
    late = full.copy()
    late["lag"] = 5
    late["bt_hba1c"] = rng.permutation(late.bt_hba1c)
    late["bt_glucose"] = np.nan
    panels = pd.concat([full, early, late, full.head(3)], ignore_index=True)
    panels = panels.groupby([KEY, "lag"], as_index=False)[tests].median()
    panels["complete"] = panels[tests].notna().sum(axis=1)
    panels["distance"] = abs(panels.lag)
    reference = d[[KEY, VAT, "is_female", "age_years", "bt_hba1c"]].copy()
    reference["base"] = group(residual(reference, reference, "bt_hba1c"))
    checks = []
    for window, rule, pre in (
        (365, "complete", False),
        (365, "nearest", False),
        (180, "nearest", False),
        (90, "nearest", False),
        (365, "nearest", True),
        (90, "nearest", True),
    ):
        sample = panels.loc[
            (panels.distance <= window) & ((panels.lag <= 0) if pre else True)
        ]
        cols = (
            [KEY] + (["complete"] if rule == "complete" else []) + ["distance", "lag"]
        )
        sample = sample.sort_values(
            cols, ascending=[k != "complete" for k in cols]
        ).drop_duplicates(KEY)
        a = reference.drop(columns="bt_hba1c").merge(
            sample, on=KEY, validate="one_to_one"
        )
        z = residual(a, a, "bt_hba1c")
        if rule == "complete" and (group(z) != a.base).any():
            raise ValueError("Completeness selection failed")
        checks.append(
            {
                "window": window,
                "rule": rule,
                "pre_only": pre,
                "n": len(a),
                "median_lag": a.lag.median(),
                "rho": a.bt_hba1c.corr(a[VAT], method="spearman"),
                "high": sum(z > 1),
                "switch_fraction": np.mean(group(z) != a.base),
            }
        )
    report.table("blood_timing", checks)


def describe(report, a, b, nmr, main, flow):
    rows = []
    for label, d in [("A", a), ("B", b)]:
        x = d.bt_hba1c
        y = d.bt_glucose
        both = x.notna() & y.notna()
        high_a = x.between(5.7, 6.5, inclusive="left")
        high_g = y.between(100, 126, inclusive="left")
        rows.append(
            {
                "cohort": label,
                "n": len(d),
                "hba1c": x.count(),
                "glucose": y.count(),
                "both": both.sum(),
                "hba1c_range": high_a.sum(),
                "glucose_range": high_g.sum(),
                "either": (high_a | high_g).sum(),
                "neither": (both & ~high_a & ~high_g & (x < 6.5) & (y < 126)).sum(),
                "unresolved": ((~both) & ~high_a & ~high_g).sum(),
            }
        )
    report.table("glycemic_categories", rows)
    avail = pd.DataFrame(
        {
            k: a[cols].notna().any(axis=1)
            for k, cols in {
                "DXA": [VAT],
                "anthropometry": ["bmi", "waist_circumference"],
                "HbA1c": ["bt_hba1c"],
                "glucose": ["bt_glucose"],
                "lipids": ["bt_triglycerides", "bt_hdl_cholesterol"],
                "blood_pressure": ["sbp", "dbp"],
                "liver": ["attenuation_db_cm_mhz", "elasticity_kpa"],
                "carotid": ["imt_mean"],
                "sleep": ["ahi", "spo2_mean"],
            }.items()
        }
    )
    avail["CGM_common"] = a[KEY].isin(main[KEY])
    avail["NMR_before_QC"] = a[KEY].isin(nmr[KEY])
    report.table("S1b", avail.sum().rename_axis("modality").reset_index(name="n"))
    mat = avail.astype(int)
    report.table("S1c", (mat.T @ mat).rename_axis("modality").reset_index())
    table1 = []
    table2 = []
    age = []
    for sex, d in [("All", a), *a.groupby("gender")]:
        for k in list(
            dict.fromkeys(IR + ["age_years"] + PROFILE + ["height", "weight"])
        ):
            x = d[k].dropna()
            row = {
                "sex": sex,
                "measure": k,
                "n": len(x),
                "mean": x.mean(),
                "sd": x.std(),
                "median": x.median(),
                "q25": x.quantile(0.25),
                "q75": x.quantile(0.75),
                "p05": x.quantile(0.05),
                "p95": x.quantile(0.95),
            }
            if k in IR:
                table1.append(row)
            table2.append(row)
        if sex == "All":
            continue
        for lo in range(35, 75, 5):
            z = d[d.age_years.between(lo, lo + 5, inclusive="left")]
            for k in IR:
                x = z[k].dropna()
                if len(x) >= 20:
                    age.append(
                        {
                            "sex": sex,
                            "measure": k,
                            "age_lower": lo,
                            "age_upper": lo + 5,
                            "n": len(x),
                            "q25": x.quantile(0.25),
                            "median": x.median(),
                            "q75": x.quantile(0.75),
                            "p05": x.quantile(0.05),
                            "p95": x.quantile(0.95),
                        }
                    )
    report.table("Table1", table1)
    report.table("Table2", table2)
    by_age = report.table("age_bins", age)
    report.table("S6", by_age[by_age.measure.eq(VAT)])
    pairs = report.tables["matched_checks"].iloc[0]
    rows = [{"step": r["step"], "n": r["n_remaining"]} for r in flow]
    for label, n in [
        ("A after range screen", len(a)),
        ("A common CGM", len(main)),
        ("B after range screen", len(b)),
        ("HOMA available", b.homa_ir.count()),
        ("Matched", pairs.matched),
        ("Both eligible", pairs.both_eligible),
        ("NMR after QC", report.tables["S10a"].n.max()),
    ]:
        rows.append({"step": label, "n": n})
    report.table("S1a", rows)
    corr = a[IR].corr(method="spearman")
    report.table("intercorrelations", corr.rename_axis("measure").reset_index())
    domains = list(
        dict.fromkeys(
            [k for d in config.CLINICAL_DOMAINS.values() for k in d["vars"] if k in a]
        )
    )
    rows = []
    for k in domains:
        for y in IR:
            if k == y:
                continue
            complete = a[[k, y]].dropna()
            rows.append(
                {
                    "clinical": k,
                    "measure": y,
                    "n": len(complete),
                    "rho": complete[k].corr(complete[y], method="spearman"),
                }
            )
    report.table("clinical_correlations", rows)


def profiles(report, a, main, nmr, features):
    cgm_rows = []
    nmr_rows = []
    labels = {}
    counts = []
    for axis, key in zip(AXES, ("S8a", "S8b")):
        d = a.dropna(subset=[axis, VAT, "is_female", "age_years"]).copy()
        d["z"] = residual(d, d, axis)
        d["group"] = group(d.z)
        labels[axis] = d
        normal = d.bmi.between(18.5, 25, inclusive="left") & (d.bt_hba1c < 5.7)
        counts.append(
            dict(
                axis=axis,
                n=len(d),
                normal_both=normal.sum(),
                above_normal_both=(normal & (d.z > 1)).sum(),
                **d.group.value_counts().to_dict(),
            )
        )
        rows = []
        for k in PROFILE:
            x = d[k]
            mu = x.mean()
            sd = x.std()
            samples = [x[d.group == g].dropna() for g in GROUPS]
            p = kruskal(*samples).pvalue
            for g, s in zip(GROUPS, samples):
                rows.append(
                    {
                        "measure": k,
                        "group": g,
                        "n": len(s),
                        "raw_mean": s.mean(),
                        "z_mean": (s.mean() - mu) / sd,
                        "z_se": s.std() / np.sqrt(len(s)) / sd,
                        "p": p,
                    }
                )
        q = false_discovery_control([r["p"] for r in rows[::3]])
        for i, row in enumerate(rows):
            row["q"] = q[i // 3]
        report.table(key, rows)
        # Descriptive effects use the full-sample reference, unlike the classifier.
        c = main.merge(d[[KEY, "group"]], on=KEY, validate="one_to_one")
        for k in METRICS:
            y = c.loc[c.group == "expected", k].dropna()
            for g in ["above", "below"]:
                x = c.loc[c.group == g, k].dropna()
                pooled = np.sqrt(
                    ((len(x) - 1) * x.var() + (len(y) - 1) * y.var())
                    / (len(x) + len(y) - 2)
                )
                cgm_rows.append(
                    {
                        "axis": axis,
                        "contrast": g,
                        "metric": k,
                        "n_group": len(x),
                        "n_expected": len(y),
                        "d": (x.mean() - y.mean()) / pooled,
                    }
                )
        n = nmr.dropna(subset=[axis, VAT, "age_years", "is_female"]).copy()
        n["group"] = group(residual(n, n, axis))
        rows = []
        for k in features:
            x, y, z = [n.loc[n.group == g, k].dropna() for g in GROUPS]
            if min(map(len, [x, y, z])) < 5:
                continue
            scale = np.sqrt((x.var() + y.var()) / 2)
            rows.append(
                {
                    "axis": axis,
                    "biomarker": k,
                    "n_above": len(x),
                    "n_expected": len(y),
                    "n_below": len(z),
                    "standardized_difference": (x.mean() - y.mean()) / scale,
                    "p": kruskal(x, y, z).pvalue,
                }
            )
        for row, q in zip(rows, false_discovery_control([r["p"] for r in rows])):
            nmr_rows.append(dict(row, q=q))
    report.table("residual_counts", counts)
    report.table("S9", cgm_rows)
    nr = report.table("nmr_profiles", nmr_rows)
    report.table("S10b", nr[nr.axis == "bt_hba1c"].sort_values("q").head(10))
    return labels


def measurement_error(report, d):
    d = d.dropna(subset=[VAT, "bmi", "age_years", "is_female"]).copy()
    z = residual(d, d, "bmi")
    masks = {
        "all": np.ones(len(d), bool),
        "normal_bmi": d.bmi.between(18.5, 25, inclusive="left").to_numpy(),
    }

    def stats(other, mask):
        return [
            np.mean(group(z[mask]) != group(other[mask])),
            np.mean(other[mask & (z > 1)] > 1),
        ]

    defs = []
    for model in ["linear", "linear_age", "spline_age"]:
        z2 = residual(d, d, "bmi", model)
        for label, mask in masks.items():
            switch, retained = stats(z2, mask)
            defs.append(
                {
                    "model": model,
                    "stratum": label,
                    "n": mask.sum(),
                    "switch": switch,
                    "retained": retained,
                }
            )
    report.table("reference_checks", defs)
    rng = np.random.default_rng(20261014)
    y = d[VAT].to_numpy()
    rows = []
    # External repeat-scan precision parameters from the analysis protocol.
    sd = np.where(d.bmi < 25, 32.9, np.where(d.bmi < 30, 33.5, 51.0))
    for cv in [None, 0.05, 0.1, 0.2]:
        draws = {k: [] for k in masks}
        for _ in range(report.draws(200)):
            if cv is None:
                yy = np.maximum(y + rng.normal(0, sd), 1e-6)
            else:
                sigma = np.sqrt(np.log1p(cv**2))
                yy = y * rng.lognormal(-(sigma**2) / 2, sigma, len(y))
            frame = d.assign(total_scan_vat_mass=yy)
            zz = residual(frame, frame, "bmi")
            for label, mask in masks.items():
                draws[label].append(stats(zz, mask))
        for label, values in draws.items():
            switch, retained = np.mean(values, axis=0)
            rows.append(
                {
                    "scenario": "repeat_scan" if cv is None else f"cv_{cv}",
                    "stratum": label,
                    "n": masks[label].sum(),
                    "switch": switch,
                    "retained": retained,
                }
            )
    report.table("S5", rows)
