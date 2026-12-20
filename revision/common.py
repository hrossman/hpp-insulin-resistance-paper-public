"""Shared definitions for the artificial revision run."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

VAT = "total_scan_vat_mass"
AXES = ("bmi", "bt_hba1c")
GROUPS = ("above", "expected", "below")
KEY = "participant_id"
NOTICE = "SYNTHETIC TEST DATA  /  NO STUDY ESTIMATES"


@dataclass
class Report:
    root: Path
    full: bool = False
    tables: dict = field(default_factory=dict)
    figures: list = field(default_factory=list)

    def __post_init__(self):
        self.root.mkdir()
        for sub in ("tables", "figures", "intermediate"):
            (self.root / sub).mkdir()
        (self.root / "SYNTHETIC_ONLY").write_text(NOTICE + "\n")

    @property
    def data(self):
        return self.root / "intermediate"

    def draws(self, reference=1000):
        return reference if self.full else 25

    def table(self, name, rows):
        df = pd.DataFrame(rows)
        if (
            df.empty
            or name in self.tables
            or {KEY, "id", "RegistrationCode"}.intersection(df)
        ):
            raise ValueError(f"Invalid or duplicate summary table {name}")
        df.assign(synthetic_test_data=True).to_csv(
            self.root / "tables" / f"{name}.csv", index=False
        )
        self.tables[name] = df
        return df

    def figure(self, name, fig):
        from matplotlib import pyplot as plt

        if name in self.figures or not fig.axes:
            raise ValueError(name)
        fig.text(
            0.5,
            -0.025,
            NOTICE,
            ha="center",
            color="#963340",
            fontsize=11,
            weight="bold",
        )
        for ext in ("png", "pdf"):
            fig.savefig(
                self.root / "figures" / f"{name}.{ext}", dpi=130, bbox_inches="tight"
            )
        plt.close(fig)
        self.figures.append(name)


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def residual(train, test, axis, kind="linear"):
    """Fit and standardize only in the reference rows, separately by sex."""
    out = np.full(len(test), np.nan)
    for sex in (0, 1):
        ref = train[train.is_female == sex]
        mask = test.is_female.to_numpy() == sex
        if not mask.any():
            continue
        cols = [axis] + (["age_years"] if kind != "linear" else [])
        model = (
            make_pipeline(
                SplineTransformer(n_knots=4, degree=3, include_bias=False),
                Ridge(alpha=1),
            )
            if kind == "spline_age"
            else LinearRegression()
        )
        model.fit(ref[cols], ref[VAT])
        scale = np.std(ref[VAT] - model.predict(ref[cols]), ddof=0)
        if not scale > 0:
            raise ValueError("Degenerate training reference")
        out[mask] = (test.loc[mask, VAT] - model.predict(test.loc[mask, cols])) / scale
    if not np.isfinite(out).all():
        raise ValueError("Incomplete residual reference")
    return out


def group(z):
    return np.select([z > 1, z < -1], ["above", "below"], "expected")


def interval(y, pred, metric, n_boot, base=None):
    """Paired resampling conditional on the same out-of-fold predictions."""
    rng = np.random.default_rng(20260926)
    names = list(pred)
    base = base or names[0]
    scores = np.array([metric(y, pred[k]) for k in names])
    samples = []
    for _ in range(n_boot):
        ix = rng.integers(len(y), size=len(y))
        if metric == roc_auc_score and len(np.unique(y[ix])) < 2:
            continue
        samples.append([metric(y[ix], pred[k][ix]) for k in names])
    if not samples or not np.isfinite(samples).all() or not np.isfinite(scores).all():
        raise ValueError("Invalid bootstrap estimate")
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    ref = names.index(base)
    samples = np.asarray(samples)
    dlow, dhigh = np.quantile(samples - samples[:, [ref]], [0.025, 0.975], axis=0)
    return [
        {
            "inputs": k,
            "n": len(y),
            "estimate": scores[j],
            "lower": low[j],
            "upper": high[j],
            "reference": base,
            "delta": scores[j] - scores[ref],
            "delta_lower": dlow[j],
            "delta_upper": dhigh[j],
        }
        for j, k in enumerate(names)
    ]
