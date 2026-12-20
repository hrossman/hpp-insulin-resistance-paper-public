"""Pre-intervention HOMA-IR, fixed matches and the eligibility-first check."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scripts.s06_validation import create_matched_cohort_11
from src.features import compute_ir_surrogates

from .cgm import METRICS
from .common import KEY, VAT

MATCH = ["age_years", "bmi", "bt_hba1c"]
TARGETS = [
    "bmi",
    "waist_circumference",
    "bt_glucose",
    "bt_hba1c",
    "mets_ir",
    "tyg_index",
    "tyg_bmi_index",
    "lap_index",
    "tg_hdl_ratio",
]


def baseline(p, rng):
    """Median same-date ties followed by the closest panel on or before T0."""
    base = p[[KEY, "gender", "age_years", "is_female"]].copy()
    for panel, cols in [
        (
            "blood",
            [
                "bt_insulin_0min",
                "bt_glucose",
                "bt_hba1c",
                "bt_triglycerides",
                "bt_hdl_cholesterol",
            ],
        ),
        ("body", ["bmi", "waist_circumference"]),
    ]:
        recent = p[[KEY] + cols].assign(lag=rng.choice([10, 20, 110], size=len(p)))
        later = recent.assign(lag=-1)
        later[cols] = 2
        records = pd.concat(
            [recent, recent.head(2), recent.assign(lag=300), later], ignore_index=True
        )
        valid = (
            records[records.lag >= 0]
            .groupby([KEY, "lag"], as_index=False)[cols]
            .median()
        )
        selected = valid.sort_values("lag", kind="stable").drop_duplicates(KEY)
        base = base.merge(
            selected.rename(columns={"lag": panel + "_lag"}), validate="one_to_one"
        )
    return compute_ir_surrogates(base)


def homa(report, p):
    rows = []
    # Preserve the archived HOMA loop order for the seeded bootstrap.
    # The association grid uses a separate display order.
    order = ["bt_glucose", "bt_hba1c", "bmi", "waist_circumference", *TARGETS[4:]]
    rng = np.random.default_rng(20260926)
    for scope, d in [
        ("baseline", p),
        ("within90", p[(p.blood_lag <= 90) & (p.body_lag <= 90)]),
    ]:
        for k in order:
            x = d[[k, "homa_ir"]].dropna().to_numpy()
            x = x[(x[:, 1] > 0) & np.isfinite(x[:, 0])]
            if len(x) < 20:
                raise ValueError("Sparse HOMA comparison")
            rho, pval = spearmanr(*x.T)
            bs = [
                spearmanr(*x[rng.integers(len(x), size=len(x))].T).statistic
                for _ in range(report.draws())
            ]
            lo, hi = np.quantile(bs, [0.025, 0.975])
            rows.append(
                {
                    "scope": scope,
                    "measure": k,
                    "n": len(x),
                    "rho": rho,
                    "lower": lo,
                    "upper": hi,
                    "p": pval,
                }
            )
    summary = report.table("homa_timing", rows)
    report.table("S2b", summary[summary.scope == "baseline"])


def match(h, p):
    hh, pp, _ = create_matched_cohort_11(
        h.sort_values(KEY).reset_index(drop=True),
        p.sort_values(KEY).reset_index(drop=True),
        MATCH,
        caliper_sd=0.2,
    )
    if (
        not hh[KEY].is_unique
        or not pp[KEY].is_unique
        or not np.array_equal(hh.gender, pp.gender)
    ):
        raise ValueError("Incorrect matched pairs")
    return pd.DataFrame({"a": hh[KEY].to_numpy(), "b": pp[KEY].to_numpy()})


def balance(a, b):
    rows = []
    for k in MATCH + [
        "waist_circumference",
        "bt_glucose",
        "bt_triglycerides",
        "bt_hdl_cholesterol",
    ]:
        x = a[k].dropna()
        y = b[k].dropna()
        pooled = np.sqrt((x.var() + y.var()) / 2)
        rows.append(
            {
                "measure": k,
                "n_a": len(x),
                "n_b": len(y),
                "median_a": x.median(),
                "median_b": y.median(),
                "smd": (x.mean() - y.mean()) / pooled if pooled else np.nan,
            }
        )
    return rows


def pattern(a, b, metrics):
    panels = []
    for d in (a, b):
        corr = d[metrics + TARGETS].corr(method="spearman").loc[metrics, TARGETS]
        panels.append(corr.to_numpy().ravel())
    left, right = panels
    keep = np.isfinite(left) & np.isfinite(right)
    rho = np.corrcoef(left[keep], right[keep])[0, 1]
    return rho, left, right


def compare(report, primary, p, m, candidates):
    h = primary[primary[KEY].isin(candidates)].dropna(subset=MATCH + [VAT, "gender"])
    p = p.dropna(subset=MATCH + ["gender"])
    first = m[m.variant.eq("primary")]
    a = h.merge(first, on=KEY, validate="one_to_one").set_index(KEY, drop=False)
    b = p.merge(first, on=KEY, validate="one_to_one").set_index(KEY, drop=False)
    rows = []
    report.table("balance_unmatched", balance(h, p))
    for mode in ("fixed", "eligible_first"):
        pairs = (
            match(h, p)
            if mode == "fixed"
            else match(a.reset_index(drop=True), b.reset_index(drop=True))
        )
        valid = pairs[pairs.a.isin(a.index) & pairs.b.isin(b.index)]
        aa = a.loc[valid.a]
        bb = b.loc[valid.b]
        if len(aa) < 20:
            raise ValueError("Not enough joint wear pairs to test correlations")
        pattern_r, ra, rb = pattern(aa, bb, METRICS)
        if not np.isfinite([ra, rb]).all():
            raise ValueError("Incomplete association grid")
        # Draw matched pairs, keeping all 81 cells together.
        rng = np.random.default_rng(20261014)
        draws = []
        for _ in range(report.draws(500)):
            ix = rng.integers(len(aa), size=len(aa))
            draws.append(pattern(aa.iloc[ix], bb.iloc[ix], METRICS)[0])
        lo, hi = np.quantile(draws, [0.025, 0.975])
        rows.append(
            {
                "matching": mode,
                "matched": len(pairs),
                "both_eligible": len(valid),
                "hourly_pattern_r": pattern_r,
                "lower": lo,
                "upper": hi,
                "direction_agreement": np.mean(np.sign(ra) == np.sign(rb)),
            }
        )
        report.table(
            "S2a" if mode == "fixed" else "balance_eligible_first", balance(aa, bb)
        )
        if mode == "fixed":
            tab = []
            for i, x in enumerate(METRICS):
                for j, y in enumerate(TARGETS):
                    ix = i * len(TARGETS) + j
                    tab.append(
                        {
                            "metric": x,
                            "surrogate": y,
                            "n_a": aa[[x, y]].dropna().shape[0],
                            "rho_a": ra[ix],
                            "n_b": bb[[x, y]].dropna().shape[0],
                            "rho_b": rb[ix],
                        }
                    )
            report.table("S11", tab)
    report.table("matched_checks", rows)
