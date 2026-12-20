"""Single synthetic-only entry point for the revised analyses."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.synthetic import make_inputs

from . import cgm, clinical, comparison, followup, models
from .common import KEY, NOTICE, Report

EXPECTED = [
    "Table1",
    "Table2",
    "S1a",
    "S1b",
    "S1c",
    "S2a",
    "S2b",
    "S3",
    "S4a",
    "S4b",
    "S4c",
    "S5",
    "S6",
    "S7a",
    "S7b",
    "S7c",
    "S8a",
    "S8b",
    "S9",
    "S10a",
    "S10b",
    "S11",
]
FIGS = ["Figure" + k for k in ("1", "2", "3", "4", "S1", "S2", "S3", "S4")]


def methods(report, versions):
    report.table(
        "S3",
        [
            {"stage": k, "detail": v}
            for k, v in {
                **versions,
                "Source": "Fabricated 15-minute ticks in UTC",
                "Screen": "Exclude the entire selected wear for any finite value outside 40–300 before duplicate collapse",
                "Comparison": "Last eligible pre-intervention connection, at least 96 readings, trim outer calendar days",
                "Grid": "Median duplicates, linear interpolation between endpoints at most 45 minutes apart, no extrapolation",
                "Wear": "At least 70% coverage and at least 10 elapsed days",
                "Variants": "Common eligible sets across primary, maximum gap 15 minutes and skip first 24 hours",
                "MAGE": "iglu moving average 5/32, direction avg, both gap limits set per variant",
                "Alternate": "rGV MAGE weighted by contiguous segment length (minimum 10 ticks), MODD, CONGA at 24 h",
                "Hourly MAG": "Mean absolute 60-minute change across complete five-tick windows",
                "Other": "Mean, sample SD, CV, elapsed 24-hour MODD and CONGA, GVP, SD of 15-minute rate of change",
                "Bootstrap": f"Fixed out-of-fold resamples {report.draws()}, fixed pairs {report.draws(500)}, change models {report.draws(2000)}",
                "Scan draws": str(report.draws(200)),
            }.items()
        ],
    )


def analyze(report, a, b, nmr, flow, m, excluded, seed):
    rngs = np.random.default_rng(seed + 31).spawn(4)
    # The legacy demonstration uses generated summary tokens. No such token is
    # allowed into any revised analysis. All revised CGM fields come from traces.
    a = a.drop(columns=a.filter(regex="^iglu_").columns)
    b = b.drop(columns=b.filter(regex="^iglu_").columns)
    candidates = a[KEY].iloc[: cgm.A_TRACES]
    primary = a[~a[KEY].isin(excluded)].copy()
    p = comparison.baseline(b[~b[KEY].isin(excluded)].copy(), rngs[0])
    comparison.homa(report, p)
    comparison.compare(report, primary, p, m, candidates)
    clinical.blood_selection(report, primary, rngs[1])
    clinical.measurement_error(report, primary)
    followup.diagnosis(report, a, excluded, rngs[2])
    followup.change_models(report, primary, rngs[3])
    main, explanation = models.cgm_models(report, primary, m)
    models.clinical_models(report, primary)
    n, features = models.nmr_models(report, primary, nmr)
    labels = clinical.profiles(report, primary, main, n, features)
    clinical.describe(report, primary, p, nmr, main, flow)
    return primary, labels, explanation


def verify(root):
    root = Path(root)
    for name in FIGS:
        for ext in ("pdf", "png"):
            if (root / "figures" / f"{name}.{ext}").stat().st_size < 1000:
                raise ValueError(name)
    tables = {p.stem: pd.read_csv(p) for p in (root / "tables").glob("*.csv")}
    for name in EXPECTED:
        frame = tables[name]
        if frame.empty or not frame.synthetic_test_data.all():
            raise ValueError(name)
        if not np.isfinite(frame.select_dtypes("number")).all().all():
            raise ValueError(f"Non-finite value in {name}")
    for name, n in {
        "S11": 81,
        "S9": 36,
        "S8a": 27,
        "S8b": 27,
        "S10a": 40,
        "S7a": 15,
        "S7b": 15,
        "S7c": 10,
        "S4a": 3,
        "S4b": 9,
        "S4c": 5,
        "signed_auc": 18,
        "classification_variants": 18,
        "followup_changes": 12,
        "implementation_agreement": 3,
    }.items():
        if len(tables[name]) != n:
            raise ValueError(name)
    if (
        set(tables["S11"].metric) != set(cgm.METRICS)
        or tables["S11"].duplicated(["metric", "surrogate"]).any()
    ):
        raise ValueError("Wrong CGM metric set or duplicate pairs")
    pattern = tables["S11"].rho_a.corr(tables["S11"].rho_b)
    np.testing.assert_allclose(
        pattern, tables["matched_checks"].iloc[0].hourly_pattern_r
    )
    alternative = tables["S4c"]
    if set(alternative.inputs) != {
        "all_cgm_demographics",
        "rgv_demographics",
        "mean_demographics",
        "plus_variability",
        "plus_rGV_variability",
    }:
        raise ValueError("Missing rGV comparisons")
    if not set(tables["S4a"].n) == set(
        alternative.loc[alternative.measure == "HbA1c_AUC", "n"]
    ):
        raise ValueError("Different classification samples")
    for _, row in tables["S4a"].iterrows():
        other = alternative.loc[
            (alternative.measure == "HbA1c_AUC") & (alternative.inputs == row.inputs)
        ]
        np.testing.assert_allclose(row.estimate, other.estimate.item())
    primary_r2 = (
        tables["S7b"]
        .query("inputs=='all_cgm_demographics' and model=='gbr'")
        .estimate.item()
    )
    np.testing.assert_allclose(
        primary_r2,
        alternative.loc[
            alternative.inputs == "all_cgm_demographics", "estimate"
        ].item(),
    )
    pair_count = tables["matched_checks"].iloc[0].both_eligible
    if (
        not (tables["S11"][["n_a", "n_b"]] == pair_count).all().all()
        or not (tables["S2a"][["n_a", "n_b"]] == pair_count).all().all()
    ):
        raise ValueError("Unmatched association or balance sample")
    np.testing.assert_array_equal(
        np.diag(tables["S1c"].iloc[:, 1:-1].to_numpy()), tables["S1b"].n
    )
    for frame in [
        tables["S7a"],
        tables["S7b"],
        tables["S4b"],
        tables["S4c"].query("measure == 'VAT_R2'"),
    ]:
        if set(frame.n) != set(tables["S4b"].n):
            raise ValueError("Mismatched VAT sample")
    checks = tables["followup"]
    bmi = checks.query(
        "endpoint=='composite' and definition=='report' and axis=='bmi' and comparison in ['above','below']"
    )
    if (
        len(bmi) != 2
        or not bmi.status.eq("estimated").all()
        or not np.isfinite(bmi.hr).all()
    ):
        raise ValueError("Missing follow-up contrasts")
    if (
        not tables["first_reports"].n.sum()
        == checks.query(
            "endpoint=='composite' and definition=='report' and comparison=='per_SD_age_decades_is_female'"
        ).events.item()
    ):
        raise ValueError("First report counts disagree")
    if checks.loc[checks.status == "sparse", "hr"].notna().any():
        raise ValueError("Sparse event gate")
    r = pd.read_csv(root / "intermediate/r_metrics.csv")
    if not r.id.str.startswith("SYNTHETIC_").all():
        raise ValueError("Invalid test keys")
    qc = pd.read_csv(root / "intermediate/grid_qc.csv")
    cgm.combine_r(qc, r)
    return {
        "r_grids": len(r),
        "artificial_traces_scored": int(r.id.nunique()),
        "summary_tables": len(tables),
        "manuscript_tables": EXPECTED,
        "figures": FIGS,
    }


def run(root, seed, full, rscript, jobs, versions):
    report = Report(root, full)
    methods(report, versions)
    a, b, nmr, flow = make_inputs(seed)
    m, excluded = cgm.calculate(a, b, seed + 105, report.data, rscript, jobs)
    outputs = analyze(report, a, b, nmr, flow, m, excluded, seed)
    from .figures import render

    render(report, *outputs)
    summary = verify(root)
    manifest = {
        "notice": NOTICE,
        "seed": seed,
        "full_bootstrap": full,
        "R_runtime": versions,
        **summary,
    }
    (root / "verified.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Verified revised synthetic workflow", flush=True)
    return manifest
