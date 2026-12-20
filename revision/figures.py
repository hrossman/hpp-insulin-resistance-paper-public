"""Figure-level workflow checks. Only generated records reach these functions."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from sklearn.metrics import r2_score

from scripts.figures._style import plot_ir_histograms
from src import config

from .cgm import METRICS
from .clinical import IR, PROFILE
from .common import AXES, VAT

BLUE = "#1E3A8A"
GREEN = "#14766F"
ORANGE = "#BD5022"
COLORS = {"above": ORANGE, "expected": BLUE, "below": GREEN}
NAMES = {
    VAT: "VAT",
    "mets_ir": "METS-IR",
    "tyg_index": "TyG",
    "tyg_bmi_index": "TyG-BMI",
    "ag_ratio": "A/G ratio",
    "attenuation_db_cm_mhz": "Liver attenuation",
    "tg_hdl_ratio": "TG/HDL",
    "waist_circumference": "Waist",
    "bt_glucose": "Glucose",
    "lap_index": "LAP",
    "bt_hba1c": "HbA1c",
    "bmi": "BMI",
    "age_years": "Age",
    "is_female": "Sex",
    "mag60": "MAG 60 min",
    "mage_iglu": "MAGE",
    "sd_roc": "SD of rate",
    "conga24": "CONGA 24 h",
    "bt_alt": "ALT",
    "bt_ggt": "GGT",
    "bt_triglycerides": "Triglycerides",
    "bt_hdl_cholesterol": "HDL",
    "imt_mean": "Carotid IMT",
    "sbp": "SBP",
    "dbp": "DBP",
    "ahi": "AHI",
    "odi": "ODI",
    "rdi": "RDI",
    "bt_ldl_cholesterol": "LDL",
    "bt_ast": "AST",
    "bt_total_cholesterol": "Total cholesterol",
    "body_comp_android_region_percent_fat": "Android fat (%)",
    "body_comp_total_fat_mass": "Total fat",
    "egfr": "eGFR",
    "spo2_mean": "Mean SpO₂",
}
for d in config.CLINICAL_DOMAINS.values():
    for name in d["vars"]:
        NAMES.setdefault(name, name.replace("_", " ").title())


def label(k):
    return NAMES.get(k, k if " " in k else k.upper())


def new(title, shape):
    fig = plt.figure(figsize=shape, layout="constrained")
    fig.suptitle(title, fontsize=15, weight="bold", color=BLUE)
    return fig


def matrix(ax, frame, title, dots=False):
    x = frame.to_numpy()
    vmax = max(0.01, np.nanmax(np.abs(x)))
    if dots:
        yy, xx = np.indices(x.shape)
        im = ax.scatter(
            xx.ravel(),
            yy.ravel(),
            c=x.ravel(),
            s=125 * abs(x.ravel()) / vmax,
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
        )
        ax.set_ylim(len(frame) - 0.4, -0.6)
        ax.set_xlim(-0.55, len(frame.columns) - 0.45)
    else:
        im = ax.imshow(
            x, cmap="RdBu_r", norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto"
        )
        for (i, j), value in np.ndenumerate(x):
            if np.isfinite(value):
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if abs(value) > 0.63 * vmax else "#10223D",
                )
    ax.set_yticks(range(len(frame)), [label(k) for k in frame.index], fontsize=9)
    ax.set_xticks(
        range(len(frame.columns)),
        [label(k) for k in frame.columns],
        rotation=40,
        ha="right",
        fontsize=9,
    )
    ax.set_title(title, loc="left")
    ax.figure.colorbar(im, ax=ax, shrink=0.62, aspect=18)


def landscape(report, a):
    table = report.tables
    fig = new(
        f"1    Surrogate distributions and correlations   ·   {len(a)} artificial rows",
        (14, 14),
    )
    grid = fig.add_gridspec(2, 2, height_ratios=[0.8, 1.4])
    hist = grid[0, :].subgridspec(3, 3)
    axes = [fig.add_subplot(hist[i, j]) for i in range(3) for j in range(3)]
    values = a[IR].melt(var_name="measure")
    plot_ir_histograms(axes, values, config.DISTRIBUTION_IR_MEASURES)
    axes[0].set_title("A    Distributions", loc="left")
    ir = (
        table["intercorrelations"]
        .set_index("measure")
        .drop(index="bt_hba1c", columns="bt_hba1c")
    )
    matrix(
        fig.add_subplot(grid[1, 0]),
        ir.mask(np.triu(np.ones(ir.shape, dtype=bool))),
        "B    Spearman correlations",
    )
    domains = table["clinical_correlations"].pivot(
        index="clinical", columns="measure", values="rho"
    )
    matrix(
        fig.add_subplot(grid[1, 1]),
        domains,
        "C    Clinical correlations   ·   area shows |ρ|",
        True,
    )
    report.figure("Figure1", fig)
    fig = new(
        "S2    Additional artificial inputs   ·   dashed lines show medians", (12, 3)
    )
    plot_ir_histograms(
        fig.subplots(1, 3), values, config.SUPPLEMENTARY_DISTRIBUTION_MEASURES
    )
    report.figure("FigureS2", fig)
    fig = new(
        "S3    Artificial age bins   ·   median and 5th–95th percentiles   ·   at least 20 per bin",
        (12, 8),
    )
    age = table["age_bins"]
    for ax, k in zip(fig.subplots(3, 3).flat, config.DISTRIBUTION_IR_MEASURES):
        for sex, color, marker in [("Female", ORANGE, "o"), ("Male", BLUE, "s")]:
            d = age[(age.measure == k) & (age.sex == sex)]
            x = d.age_lower + 2.5
            ax.fill_between(x, d.p05, d.p95, color=color, alpha=0.12)
            ax.plot(x, d["median"], marker=marker, color=color, label=sex, ms=4)
        ax.set_title(label(k))
        ax.set_xlabel("Age bin midpoint (years)")
    fig.axes[0].legend(loc="best", fontsize=8)
    report.figure("FigureS3", fig)


def glucose(report, e):
    t = report.tables
    a = t["all_cgm_correlations"]
    c = a[(a.variant == "primary") & a.metric.isin(METRICS)]
    panel = c.pivot(index="metric", columns="target", values="rho").loc[METRICS, IR]
    fig = new("2    Artificial CGM associations and held-out predictions", (13, 10))
    grid = fig.add_gridspec(2, 2)
    matrix(
        fig.add_subplot(grid[0, :]),
        panel,
        f"A    Spearman correlations   ·   n = {c.n.max()}",
    )
    ax = fig.add_subplot(grid[1, 0])
    x, sh = e["shap"]
    order = np.argsort(np.abs(sh).mean(axis=0))
    rng = np.random.default_rng(42)
    ax.axvline(0, color="#9ca7bc", lw=1)
    for i, k in enumerate(order):
        im = ax.scatter(
            sh[:, k],
            i + rng.uniform(-0.28, 0.28, len(x)),
            c=x[:, k],
            s=7,
            alpha=0.72,
            vmin=-2,
            vmax=2,
            cmap="RdBu_r",
            linewidths=0,
        )
    ax.set_yticks(range(len(order)), [label(e["columns"][k]) for k in order])
    ax.set_title(f"B    Held-out SHAP   ·   n = {len(x)}", loc="left")
    ax.set_xlabel("SHAP contribution to predicted VAT (g)")
    fig.colorbar(im, ax=ax, shrink=0.66, label="Standardized feature")
    ax = fig.add_subplot(grid[1, 1])
    d = t["S11"]
    p = t["matched_checks"].iloc[0]
    ax.scatter(d.rho_a, d.rho_b, c=GREEN, s=25, alpha=0.8)
    lim = max(d.rho_a.abs().max(), d.rho_b.abs().max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], ls="--", lw=1, color="gray")
    ax.set(
        xlim=(-lim, lim),
        ylim=(-lim, lim),
        xlabel="Artificial cohort A  ·  Spearman ρ",
        ylabel="Artificial cohort B  ·  Spearman ρ",
    )
    ax.set_title(
        f"C    {len(d)} associations   ·   {int(p.both_eligible)} matched pairs\n"
        f"r = {p.hourly_pattern_r:.2f}   ·   pair bootstrap 95% interval {p.lower:.2f} to {p.upper:.2f}",
        loc="left",
    )
    report.figure("Figure2", fig)
    y = e["observed"]
    pred = e["predicted"]
    fig = new(
        f"S4    Held-out VAT predictions   ·   n = {len(y)}   ·   R² = {r2_score(y, pred):.3f}",
        (7, 5),
    )
    ax = fig.subplots()
    ax.scatter(y, pred, c=BLUE, s=16, alpha=0.5)
    ax.plot([y.min(), y.max()], [y.min(), y.max()], ls="--", lw=1, color="gray")
    ax.set(xlabel="Artificial VAT (g)", ylabel="Predicted VAT (g)")
    report.figure("FigureS4", fig)


def residuals(report, frames):
    t = report.tables
    fig = new(
        "3    Descriptive residual groups from the full artificial cohort", (13, 13)
    )
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 1.35, 1])
    limits = []
    for j, (k, table) in enumerate(zip(AXES, ["S8a", "S8b"])):
        d = frames[k]
        ax = fig.add_subplot(grid[0, j])
        ax.axhspan(-1, 1, color="#edf1fa")
        ax.axhline(0, color="gray", lw=0.8)
        for g, color in COLORS.items():
            v = d[d.group == g]
            ax.scatter(
                v[k], v.z, c=color, s=13, alpha=0.5, label=f"{g.title()} ({len(v)})"
            )
        ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.02))
        ax.set_title(f"{'AB'[j]}    {label(k)} reference", loc="left")
        ax.set(xlabel=label(k), ylabel="VAT residual (SD)", ylim=(-3.7, 4.5))
        ax = fig.add_subplot(grid[1, j])
        ax.axvline(0, color="gray", lw=0.8)
        for delta, (g, color) in zip([-0.21, 0, 0.21], COLORS.items()):
            s = t[table].query("group == @g").set_index("measure").loc[PROFILE]
            ax.errorbar(
                s.z_mean,
                np.arange(len(s)) + delta,
                xerr=s.z_se,
                fmt="o",
                ms=4,
                color=color,
            )
        ax.set_yticks(np.arange(len(s)), [label(name) for name in PROFILE])
        ax.invert_yaxis()
        ax.set_title(f"{'CD'[j]}    Clinical profiles by {label(k)} group", loc="left")
        ax.set_xlabel("Standardized group mean ± SE")
        limits.append(ax)
    extent = max(abs(v) for ax in limits for v in ax.get_xlim())
    for ax in limits:
        ax.set_xlim(-extent, extent)
    c = t["S9"].copy()
    c["comparison"] = [label(k) + " " + g for k, g in zip(c.axis, c.contrast)]
    panel = c.pivot(index="comparison", columns="metric", values="d")[METRICS]
    panel.index = panel.index.str.replace("BT_HBA1C", "HbA1c")
    matrix(
        fig.add_subplot(grid[2, :]),
        panel,
        "E    Cohen’s d relative to the expected group   ·   area shows |d|",
        True,
    )
    report.figure("Figure3", fig)


def metabolites(report):
    t = report.tables
    fit = t["S10a"].query("model=='gbr' and inputs=='NMR_all'").sort_values("estimate")
    fig = new("4    Artificial metabolomics features", (12, 10))
    grid = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(grid[0, 0])
    pos = np.arange(len(fit))
    ax.hlines(pos, fit.lower, fit.upper, color=BLUE)
    ax.scatter(fit.estimate, pos, c=BLUE)
    ax.axvline(0, color="gray", lw=1)
    ax.set_yticks(pos, [label(k) for k in fit.target])
    ax.set_title(f"A    Boosting   ·   n = {fit.n.max()}", loc="left")
    ax.set_xlabel("Out-of-fold R²   ·   conditional 95% intervals")
    ax = fig.add_subplot(grid[0, 1])
    top = t["vat_nmr_shap"].head(15).iloc[::-1]
    ax.barh(top.biomarker, top.mean_abs_shap, color=GREEN)
    ax.set_title("B    Held-out VAT contributions", loc="left")
    ax.set_xlabel("Mean absolute SHAP (g)")
    ax = fig.add_subplot(grid[1, :])
    profiles = t["nmr_profiles"]
    names = profiles.groupby("biomarker").q.min().nsmallest(12).index
    for i, (axis, color) in enumerate(zip(AXES, [ORANGE, BLUE])):
        values = profiles[profiles.axis == axis].set_index("biomarker").loc[names]
        ax.barh(
            np.arange(len(names)) + (i - 0.5) * 0.36,
            values.standardized_difference,
            height=0.35,
            color=color,
            label=label(axis),
        )
    ax.set_yticks(np.arange(len(names)), names)
    ax.axvline(0, color="gray", lw=1)
    ax.set_title(
        "C    Above vs expected   ·   smallest adjusted p values across axes",
        loc="left",
    )
    ax.set_xlabel("Standardized difference")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    report.figure("Figure4", fig)


def render(report, a, labels, explanation):
    with plt.rc_context(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    ):
        landscape(report, a)
        glucose(report, explanation)
        residuals(report, labels)
        metabolites(report)
        fig = new(
            "S1    Artificial input counts and overlapping analysis subsets", (10, 5)
        )
        ax = fig.subplots()
        s = report.tables["S1a"]
        x = np.arange(len(s))
        bars = ax.barh(x, s.n, color=[BLUE if i < 4 else GREEN for i in x], height=0.65)
        ax.bar_label(bars, padding=4)
        ax.set_yticks(x, s.step)
        ax.set_xlim(0, s.n.max() * 1.13)
        ax.invert_yaxis()
        ax.set_xlabel("Records or matched pairs   ·   subsets are not additive")
        report.figure("FigureS1", fig)
