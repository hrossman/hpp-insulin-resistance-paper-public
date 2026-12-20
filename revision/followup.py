"""Artificial event-time checks with a separate, baseline-only risk set."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.duration.hazard_regression import PHReg

from src.synthetic import shuffled

from .common import KEY, VAT, group, residual

CODES = {
    "diabetes": ("5A11", "5A14"),
    "prediabetes": ("5A40",),
    "fatty_liver": ("DB92",),
    "hyperlipidemia": ("5C80",),
}
LANDMARK = 90


def make_events(d, rng):
    """Invent separate report dates, pre-index flags and last completed visits."""
    base = d[[KEY, VAT, "age_years", "is_female", "bmi", "bt_hba1c"]].copy()
    base["age_decades"] = base.age_years / 10
    base["baseline_a10"] = False
    base["last"] = rng.choice([1400, 1600, 1800, 2000], size=len(d))
    # Few pre-index A1c measurements exercise the sparse-event branch.
    base.loc[rng.permutation(base.index)[len(base) // 16 :], "bt_hba1c"] = np.nan
    base.loc[base.index[3], "baseline_a10"] = True
    base.loc[base.index[4], "bt_hba1c"] = 8
    base.loc[base.index[5], "last"] = 70
    cases = rng.permutation(base[KEY].to_numpy())[::2]
    reports = pd.DataFrame(
        {
            KEY: cases,
            "code": rng.choice(["5A11", "5A14", "5A40", "DB92", "5C80"], len(cases)),
            "day": rng.choice([400, 500, 600, 700, 800, 900, 1000], size=len(cases)),
            "known_onset": rng.choice([True, False], len(cases)),
        }
    )
    controls = pd.DataFrame(
        {
            KEY: base[KEY].iloc[6:9].to_numpy(),
            "code": ["5A11", "5A40", "DB92"],
            "day": [-10, -1, LANDMARK],
            "known_onset": True,
        }
    )
    # An uncertain first report must censor the strict analysis, even if repeated.
    later = reports.head(8).assign(day=1200, known_onset=True)
    reports.loc[0, "known_onset"] = False
    return base, pd.concat([reports, controls, later], ignore_index=True)


def baseline_frame(base, reports):
    prevalent = reports.loc[
        (reports.day <= 0)
        & reports.code.str.startswith(("5A10", "5A11", "5A12", "5A14")),
        KEY,
    ]
    c = base[
        ~base[KEY].isin(prevalent) & ~base.baseline_a10 & ~base.bt_hba1c.ge(6.5)
    ].copy()
    c["vat_z"] = residual(c, c, "bmi")
    return c


def risk_set(base, reports, prefixes, strict=False):
    r = reports[reports.code.str.startswith(prefixes)]
    excluded = set(r.loc[r.day <= LANDMARK, KEY])
    risk = base[~base[KEY].isin(excluded) & (base["last"] > LANDMARK)]
    first = r[r.day > LANDMARK].sort_values("day", kind="stable").drop_duplicates(KEY)
    risk = risk.merge(first, on=KEY, how="left", validate="one_to_one")
    risk["event"] = (
        risk.day.notna() & (risk.known_onset.eq(True) if strict else True)
    ).astype(int)
    risk["duration"] = risk.day.fillna(risk["last"])
    if (risk.duration <= LANDMARK).any() or (risk.duration > risk["last"]).any():
        raise ValueError("Event outside time at risk")
    risk["group"] = group(risk.vat_z)
    return risk


def estimate(z, cols, threshold=True):
    """Only compute adjusted estimates when the prespecified event gate passes."""
    meta = {
        "n": len(z),
        "events": int(z.event.sum()),
        "median_years": z.duration.median() / 365.25,
    }
    if threshold and ("contrast" in cols):
        counts = z.groupby("contrast").event.sum().reindex([0, 1], fill_value=0)
        meta.update(
            group_events=counts.loc[1],
            expected_events=counts.loc[0],
            group_n=int(z.contrast.sum()),
            expected_n=int((1 - z.contrast).sum()),
        )
        if min(counts) < 5:
            return dict(meta, status="sparse")
    if meta["events"] < 20:
        return dict(meta, status="sparse")
    model = PHReg(
        z.duration,
        z[cols],
        status=z.event,
        entry=np.full(len(z), LANDMARK, dtype=float),
        ties="efron",
    ).fit()
    lo, hi = np.exp(model.conf_int()[0])
    if not np.isfinite([*model.params, lo, hi]).all():
        raise ValueError("Unstable survival fit")
    sr = model.schoenfeld_residuals[:, 0]
    keep = np.isfinite(sr)
    ph = spearmanr(sr[keep], np.log(z.duration.to_numpy()[keep]))
    return dict(
        meta,
        status="estimated",
        hr=np.exp(model.params[0]),
        lower=lo,
        upper=hi,
        p=model.pvalues[0],
        schoenfeld_logtime_rho=ph.statistic,
        ph_p=ph.pvalue,
    )


def contrasts(d, axis):
    for g in ("above", "below"):
        z = d[d.group.isin([g, "expected"])].copy()
        z["contrast"] = z.group.eq(g).astype(float)
        yield dict(
            axis=axis,
            comparison=g,
            **estimate(z, ["contrast", "age_decades", "is_female", "bmi"]),
        )


def diagnosis(report, d, excluded, rng):
    base, reports = make_events(d, rng)
    # Fit the BMI reference before applying the subsequent range audit.
    ref = baseline_frame(base, reports)
    ref = ref[~ref[KEY].isin(excluded)]
    rows = []
    families = {"composite": sum(CODES.values(), ()), **CODES}
    for endpoint, prefixes in families.items():
        for strict in (False, True):
            analysis = risk_set(ref, reports, prefixes, strict)
            for adjust in (
                ["age_decades", "is_female"],
                ["age_decades", "is_female", "bmi"],
            ):
                rows.append(
                    dict(
                        endpoint=endpoint,
                        definition="strict" if strict else "report",
                        axis="bmi",
                        comparison="per_SD_" + "_".join(adjust),
                        **estimate(analysis, ["vat_z", *adjust]),
                    )
                )
            if strict:
                continue
            rows.extend(
                dict(endpoint=endpoint, definition="report", **r)
                for r in contrasts(analysis, "bmi")
            )
            if endpoint == "composite":
                counts = analysis.loc[analysis.event == 1, "code"].value_counts()
                report.table(
                    "first_reports", counts.rename_axis("code").reset_index(name="n")
                )
                subset = analysis.dropna(subset=["bt_hba1c"]).copy()
                subset["group"] = group(residual(subset, subset, "bt_hba1c"))
                rows.extend(
                    dict(endpoint=endpoint, definition="report", **r)
                    for r in contrasts(subset, "bt_hba1c")
                )
    report.table("followup", rows)


def change_models(report, d, rng):
    """Run each window separately, with independently shuffled follow-up measures."""
    d = d.copy()
    d["group"] = group(residual(d, d, "bmi"))
    rows = []
    for years in (2, 4):
        lag = 365 * years + rng.choice([-70, -30, 10, 50, 90], len(d))
        d["years"] = lag / 365.25
        d["lag"] = lag
        for k in ("bmi", VAT, "bt_hba1c"):
            d["followup"] = shuffled(rng, len(d))
            adjust = (
                [k]
                + (["bmi"] if k != "bmi" else [])
                + ["age_years", "is_female", "lag" if k == "bt_hba1c" else "years"]
            )
            for g in ("above", "below"):
                z = d[d.group.isin([g, "expected"])].dropna(
                    subset=adjust + ["followup"]
                )
                X = np.column_stack(
                    [np.ones(len(z)), z.group.eq(g).astype(float), z[adjust]]
                )
                y = z.followup.to_numpy()
                if np.linalg.matrix_rank(X) != X.shape[1]:
                    raise ValueError("Singular change design")
                coef = np.linalg.lstsq(X, y, rcond=None)[0][1]
                bootstrap = np.random.default_rng(20261027)
                draws = []
                for _ in range(report.draws(2000)):
                    ix = bootstrap.integers(len(z), size=len(z))
                    draws.append(np.linalg.lstsq(X[ix], y[ix], rcond=None)[0][1])
                lo, hi = np.quantile(draws, [0.025, 0.975])
                rows.append(
                    {
                        "years": years,
                        "contrast": g,
                        "outcome": k,
                        "n": len(z),
                        "coefficient": coef,
                        "lower": lo,
                        "upper": hi,
                    }
                )
    report.table("followup_changes", rows)
