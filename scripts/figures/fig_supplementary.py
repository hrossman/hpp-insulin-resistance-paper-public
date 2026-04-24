"""Supplementary Figures S1-S8.

  S1: Exclusion flowchart
  S2: Age/sex-related progression of IR surrogates
  S3: Full CGM x IR association heatmap
  S4: Subgroup CGM-IR heatmaps (obesity status, HbA1c)
  S5: Additional IR surrogate distributions (BMI, WC, fasting glucose)
  S6: CGM → VAT prediction scatter (moved from main Fig 2B)
  S7: Discordance sensitivity analysis (clinical thresholds)
  S8: Discordance sensitivity analysis (±2 SD residual threshold)

Old S5/S6 (metabolomics R² and SHAP) removed per Figure_notes_15_04 #7 —
these duplicated Figure 4A/B content.

Reads from viz_data CSVs — no raw data access required.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

from scripts.figures._style import (
    setup_style, load_viz_data, save_panel, save_figure, label_panel,
    load_panel_image, plot_cgm_ir_heatmap, plot_ir_histograms, config,
)
from scripts.figures.fig2_cgm_associations import plot_vat_scatter
from scripts.figures.fig3_discordance import render_discordance_small_multiples


# ── S1: Exclusion Flowchart ──────────────────────────────────────────────────

# Map raw exclusion-step text from the pipeline to concise display labels.
# Two views: "kept" labels go in the main pipeline boxes (describe the cohort
# *after* the step), "excluded" labels go in the side callouts (describe what
# was removed).
_KEPT_LABEL = {
    "CGM participants at baseline": "CGM sub-cohort at baseline\n(complete IGLU metrics)",
    "Exclude HbA1c >= 6.5%": "Non-diabetic by HbA1c",
    "Exclude diabetes diagnosis (self-reported or ICD-11)": "No diabetes diagnosis",
    "Exclude diabetes medications (ATC A10)": "Off diabetes medications",
    "Restrict age 40-70 years": "Age 40\u201370 years",
    "Restrict age 35-75 years": "Age 35\u201375 years",
}
_EXCLUSION_LABEL = {
    "Exclude HbA1c >= 6.5%": "HbA1c \u2265 6.5%",
    "Exclude diabetes diagnosis (self-reported or ICD-11)":
        "Diabetes diagnosis\n(self-reported or ICD-11)",
    "Exclude diabetes medications (ATC A10)":
        "Diabetes medications\n(ATC A10)",
    "Restrict age 40-70 years": "Outside age 40\u201370 years",
    "Restrict age 35-75 years": "Outside age 35\u201375 years",
}


def plot_exclusion_flow(ax, data_dir: Path):
    """Render a CONSORT-style cohort selection flowchart.

    Layout: main pipeline of "kept" boxes down the left column, exclusion
    callouts branching off to the right between steps. Pass-through QC steps
    (n_excluded == 0 after the first box) are collapsed since they add no
    information.
    """
    from matplotlib.patches import FancyBboxPatch

    flow_path = data_dir / "exclusion_flow.json"
    if not flow_path.exists():
        ax.text(0.5, 0.5, "exclusion_flow.json not found",
                ha="center", va="center", transform=ax.transAxes)
        return

    with open(flow_path) as f:
        flow = json.load(f)

    raw_steps = flow.get("hpp", [])
    if not raw_steps:
        ax.text(0.5, 0.5, "No HPP exclusion data",
                ha="center", va="center", transform=ax.transAxes)
        return

    # Collapse no-op QC checks: keep first step (baseline), then drop any
    # subsequent step with zero exclusions (its N already shown in prior box).
    steps = [raw_steps[0]] + [s for s in raw_steps[1:] if s["n_excluded"] > 0]
    n_steps = len(steps)

    baseline_n = raw_steps[0]["n_remaining"]
    final_n = raw_steps[-1]["n_remaining"]
    total_excluded = baseline_n - final_n
    pct_retained = final_n / baseline_n * 100

    # ── Palette (cohesive with paper's minimal grey aesthetic) ───────────────
    MAIN_FILL = "#EEF2F7"
    MAIN_EDGE = "#6B7280"
    FINAL_FILL = "#E5F1EC"
    FINAL_EDGE = "#2E7F64"
    EXCL_FILL = "#FBF3E1"
    EXCL_EDGE = "#B08348"
    ARROW_COLOR = "#6B7280"
    TEXT_PRIMARY = "#2A2E37"
    TEXT_SECONDARY = "#525252"
    TEXT_MUTED = "#6B7280"

    # ── Geometry ─────────────────────────────────────────────────────────────
    main_x, main_w = 3.0, 5.2     # main column center, width
    excl_x, excl_w = 8.0, 3.7     # exclusion column center, width
    box_h = 0.95                   # main box height
    excl_h = 0.78                  # exclusion box height
    y_step = 1.55                  # vertical spacing between main boxes

    ax.set_xlim(0, 10.5)
    ax.set_ylim(-(n_steps - 1) * y_step - 1.5, 1.1)
    ax.axis("off")

    def _box(x_center, y_center, w, h, *, fill, edge, lw=1.0,
             rounding=0.10, linestyle="-"):
        patch = FancyBboxPatch(
            (x_center - w / 2, y_center - h / 2), w, h,
            boxstyle=f"round,pad=0.015,rounding_size={rounding}",
            facecolor=fill, edgecolor=edge, linewidth=lw,
            linestyle=linestyle, zorder=2,
        )
        ax.add_patch(patch)

    # ── Draw each step ───────────────────────────────────────────────────────
    for i, step in enumerate(steps):
        y = -i * y_step
        n = step["n_remaining"]
        is_first = (i == 0)
        is_final = (i == n_steps - 1)

        kept_label = _KEPT_LABEL.get(step["step"], step["step"])

        # Main pipeline box — final cohort gets accent treatment
        if is_final:
            _box(main_x, y, main_w, box_h,
                 fill=FINAL_FILL, edge=FINAL_EDGE, lw=1.6, rounding=0.12)
            ax.text(main_x, y + 0.20, "FINAL ANALYTIC COHORT",
                    ha="center", va="center",
                    fontsize=8.5, fontweight="bold",
                    color=FINAL_EDGE, zorder=3)
            ax.text(main_x, y - 0.04, kept_label,
                    ha="center", va="center",
                    fontsize=9, color=TEXT_SECONDARY, zorder=3)
            ax.text(main_x, y - 0.30, f"N = {n:,}",
                    ha="center", va="center",
                    fontsize=15, fontweight="bold",
                    color=FINAL_EDGE, zorder=3)
        else:
            _box(main_x, y, main_w, box_h,
                 fill=MAIN_FILL, edge=MAIN_EDGE, lw=0.9)
            # Center the label and N together inside the box
            ax.text(main_x, y + 0.18, kept_label,
                    ha="center", va="center",
                    fontsize=9.5, color=TEXT_SECONDARY, zorder=3)
            ax.text(main_x, y - 0.22, f"N = {n:,}",
                    ha="center", va="center",
                    fontsize=13, fontweight="bold",
                    color=TEXT_PRIMARY, zorder=3)

        # ── Connectors to next box + exclusion callout ───────────────────────
        if not is_final:
            next_step = steps[i + 1]
            next_y = -(i + 1) * y_step

            top_of_next = next_y + box_h / 2
            bot_of_this = y - box_h / 2
            mid_y = (top_of_next + bot_of_this) / 2

            # Vertical arrow between main boxes
            ax.annotate(
                "",
                xy=(main_x, top_of_next + 0.02),
                xytext=(main_x, bot_of_this - 0.02),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.45,head_width=0.28",
                    color=ARROW_COLOR, lw=1.2,
                    shrinkA=0, shrinkB=0,
                ),
                zorder=1,
            )

            # Side branch to exclusion callout (perpendicular off vertical arrow)
            n_excluded = next_step["n_excluded"]
            pct_step = n_excluded / steps[i]["n_remaining"] * 100
            excl_reason = _EXCLUSION_LABEL.get(next_step["step"],
                                               next_step["step"])

            ax.annotate(
                "",
                xy=(excl_x - excl_w / 2 - 0.02, mid_y),
                xytext=(main_x + main_w / 2 - 0.02, mid_y),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.35,head_width=0.22",
                    color=ARROW_COLOR, lw=0.9,
                    shrinkA=0, shrinkB=0,
                ),
                zorder=1,
            )

            _box(excl_x, mid_y, excl_w, excl_h,
                 fill=EXCL_FILL, edge=EXCL_EDGE, lw=0.8,
                 rounding=0.08, linestyle=(0, (3.5, 1.8)))
            ax.text(excl_x, mid_y + 0.16,
                    f"Excluded  n = {n_excluded:,}  ({pct_step:.1f}%)",
                    ha="center", va="center",
                    fontsize=8.5, fontweight="bold",
                    color=EXCL_EDGE, zorder=3)
            ax.text(excl_x, mid_y - 0.14, excl_reason,
                    ha="center", va="center",
                    fontsize=8, color=TEXT_SECONDARY, zorder=3)

    # ── Bottom summary banner ────────────────────────────────────────────────
    summary_y = -(n_steps - 1) * y_step - 1.05
    ax.text(
        main_x, summary_y,
        f"Total excluded: {total_excluded:,} of {baseline_n:,}  "
        f"({100 - pct_retained:.1f}%)   \u2022   Retention {pct_retained:.1f}%",
        ha="center", va="center",
        fontsize=9, style="italic", color=TEXT_MUTED, zorder=3,
    )

    # Title (kept on the axes so layout stays centered with the diagram)
    ax.set_title("Cohort Selection Flowchart",
                 fontsize=13, fontweight="bold",
                 color=TEXT_PRIMARY, pad=12, loc="center")


# ── S2: Age/Sex IR Progression (LOWESS percentiles + Huber regression) ──────

PERCENTILE_LEVELS = ["p3", "p10", "p50", "p90", "p97"]
PERCENTILE_STYLES = {
    "p3": {"ls": ":", "lw": 0.8}, "p10": {"ls": "--", "lw": 0.8},
    "p50": {"ls": "-", "lw": 1.2},
    "p90": {"ls": "--", "lw": 0.8}, "p97": {"ls": ":", "lw": 0.8},
}


def plot_age_sex_percentiles(fig, viz_data: pd.DataFrame):
    """LOWESS percentile curves + Huber regression by sex for each IR surrogate."""
    measures = viz_data["ir_measure"].unique()
    ncols = 3
    nrows = (len(measures) + ncols - 1) // ncols
    gs = GridSpec(nrows, ncols, figure=fig, hspace=0.50, wspace=0.35)

    for i, measure in enumerate(measures):
        r, c = divmod(i, ncols)
        ax = fig.add_subplot(gs[r, c])
        mdf = viz_data[viz_data["ir_measure"] == measure]
        label = mdf["ir_label"].iloc[0] if len(mdf) > 0 else measure

        for sex in ["Male", "Female"]:
            sdf = mdf[mdf["sex"] == sex].sort_values("age").dropna(subset=["p50"])
            if sdf.empty:
                continue
            color = config.SEX_PALETTE.get(sex, "#333")
            ages = sdf["age"].values

            # Percentile curves (dotted/dashed black)
            for pct in PERCENTILE_LEVELS:
                style = PERCENTILE_STYLES[pct]
                ax.plot(ages, sdf[pct].values, color=color, alpha=0.5, **style)

            # Fill between p10-p90 for visual context
            ax.fill_between(ages, sdf["p10"].values, sdf["p90"].values,
                            alpha=0.08, color=color)

            # Huber robust regression line (solid)
            h_int = sdf["huber_intercept"].iloc[0]
            h_slope = sdf["huber_slope"].iloc[0]
            huber_y = h_int + h_slope * ages
            ax.plot(ages, huber_y, color=color, linewidth=1.5,
                    label=f"{sex}: y = {h_int:.1f} + {h_slope:.2f}x")

        ax.set_title(label, fontsize=9, fontweight="bold")
        ax.set_xlabel("Age (years)", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=5, loc="best")

    for j in range(len(measures), nrows * ncols):
        r, c = divmod(j, ncols)
        fig.add_subplot(gs[r, c]).set_visible(False)


# ── S5: Additional IR distributions (BMI, WC, fasting glucose) ───────────────

def plot_supplementary_distributions(fig, dist_data: pd.DataFrame):
    """Histograms for IR measures excluded from main Fig 1A.

    Uses the same publication-minimal style as Fig 1A (via shared helper),
    so the two panels stay visually consistent.
    """
    supp = dist_data[
        dist_data["measure"].isin(config.SUPPLEMENTARY_DISTRIBUTION_MEASURES)
    ]
    if supp.empty:
        return False
    order = [m for m in config.SUPPLEMENTARY_DISTRIBUTION_MEASURES
             if m in supp["measure"].values]
    if not order:
        return False
    axes = fig.subplots(1, len(order))
    axes = np.atleast_1d(axes)
    plot_ir_histograms(axes, supp, order)
    return True


# ── S7/S8 small-multiples helper ─────────────────────────────────────────────

def _render_sensitivity_pair(*, output_dir: str,
                             bmi_data: pd.DataFrame, hba1c_data: pd.DataFrame,
                             bmi_groups: list[str], hba1c_groups: list[str],
                             bmi_suptitle: str, hba1c_suptitle: str,
                             panel_a_name: str, panel_b_name: str,
                             composed_name: str, composed_suptitle: str,
                             skip_message: str):
    """Render a pair of discordance sensitivity panels as small-multiples grids
    and compose them side-by-side — mirrors Fig 3A/B visual style.
    """
    if bmi_data.empty and hba1c_data.empty:
        print(skip_message)
        return

    if not bmi_data.empty:
        fig_a = render_discordance_small_multiples(
            bmi_data, groups=bmi_groups, suptitle=bmi_suptitle,
        )
        save_panel(fig_a, panel_a_name, output_dir)

    if not hba1c_data.empty:
        fig_b = render_discordance_small_multiples(
            hba1c_data, groups=hba1c_groups, suptitle=hba1c_suptitle,
        )
        save_panel(fig_b, panel_b_name, output_dir)

    # Re-apply pub_style for the composed figure (image composition, style-agnostic)
    setup_style()

    panels_dir = Path(output_dir) / "panels"
    fig = plt.figure(figsize=(24, 9))
    gs = GridSpec(1, 2, figure=fig, wspace=0.1)
    for name, lbl, col in [(panel_a_name, "A", 0), (panel_b_name, "B", 1)]:
        ax = fig.add_subplot(gs[0, col])
        img = load_panel_image(panels_dir, name)
        if img is not None:
            ax.imshow(img)
            label_panel(ax, lbl)
        ax.axis("off")
    fig.suptitle(composed_suptitle, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout(pad=1.0)
    save_figure(fig, composed_name, output_dir)


# ── Runner ───────────────────────────────────────────────────────────────────

def run(output_dir: str = "output"):
    setup_style()
    data_dir = Path(output_dir) / "data"

    # S1: Exclusion flowchart
    print("  Fig S1: Exclusion flowchart...")
    fig_s1, ax_s1 = plt.subplots(figsize=(10, 8.5))
    plot_exclusion_flow(ax_s1, data_dir)
    fig_s1.tight_layout()
    save_figure(fig_s1, "fig_s1", output_dir)

    # S2: Age/sex percentile progression
    print("  Fig S2: Age/sex IR percentile progression...")
    age_sex_pct = load_viz_data("fig_s2_age_sex_percentiles", output_dir)
    if age_sex_pct.empty:
        # Fall back to old data if percentiles not yet computed
        age_sex_pct = load_viz_data("fig_s2_age_sex_progression", output_dir)
    if not age_sex_pct.empty and "p50" in age_sex_pct.columns:
        n_measures = age_sex_pct["ir_measure"].nunique()
        ncols = 3
        nrows = (n_measures + ncols - 1) // ncols
        fig_s2 = plt.figure(figsize=(5 * ncols, 4 * nrows))
        plot_age_sex_percentiles(fig_s2, age_sex_pct)
        fig_s2.suptitle("Age and Sex-Related Progression of IR Surrogates",
                        fontsize=13, fontweight="bold", y=1.01)
        save_figure(fig_s2, "fig_s2", output_dir)
    else:
        print("    Skipped — percentile data not available (run s02_describe to generate)")

    # S3: Full CGM heatmap (all 29 IGLU metrics)
    print("  Fig S3: Full CGM x IR heatmap (all 29 metrics)...")
    cgm_full = load_viz_data("fig_s3_full_cgm_ir_heatmap", output_dir)
    if cgm_full.empty:
        cgm_full = load_viz_data("fig2a_cgm_ir_heatmap", output_dir)
    if not cgm_full.empty:
        n_cgm = cgm_full["cgm_metric"].nunique()
        fig_s3, ax_s3 = plt.subplots(figsize=(12, max(8, n_cgm * 0.4)))
        plot_cgm_ir_heatmap(
            ax_s3, cgm_full,
            title=f"Full CGM \u00d7 IR Associations ({n_cgm} metrics)",
            cgm_order_list=config.ALL_IGLU,
            annot_fontsize=5,
        )
        fig_s3.tight_layout()
        save_figure(fig_s3, "fig_s3", output_dir)

    # S4: Subgroup heatmaps (full 29 CGM metrics)
    print("  Fig S4: Subgroup CGM-IR heatmaps (all metrics)...")
    subgroups = [
        ("bmi_normal", "BMI < 25"),
        ("bmi_overweight", "BMI 25\u201330"),
        ("bmi_obese", "BMI \u2265 30"),
        ("hba1c_normal", "HbA1c < 5.7%"),
        ("hba1c_prediabetes", "HbA1c 5.7\u20136.5%"),
    ]
    fig_s4 = plt.figure(figsize=(18, 20))
    gs = GridSpec(2, 3, figure=fig_s4, hspace=0.4, wspace=0.35)
    for idx, (name, title) in enumerate(subgroups):
        r, c = divmod(idx, 3)
        ax = fig_s4.add_subplot(gs[r, c])
        # Try full CGM data first, fall back to 10-metric version
        data = load_viz_data(f"fig_s4_full_cgm_ir_subgroup_{name}", output_dir)
        if data.empty:
            data = load_viz_data(f"fig2a_cgm_ir_subgroup_{name}", output_dir)
        if data.empty:
            ax.text(0.5, 0.5, f"{title}: No data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9)
            continue
        plot_cgm_ir_heatmap(ax, data, annotate_n=False, annot_fontsize=4,
                            show_cbar=False, title=title,
                            cgm_order_list=config.ALL_IGLU)
    # Hide unused cell
    fig_s4.add_subplot(gs[1, 2]).set_visible(False)
    fig_s4.suptitle("CGM\u2013IR Associations by Subgroup",
                    fontsize=13, fontweight="bold", y=1.01)
    save_figure(fig_s4, "fig_s4", output_dir)

    # S5: Additional IR distributions (BMI, WC, fasting glucose)
    print("  Fig S5: Additional IR distributions...")
    dist_data = load_viz_data("fig1a_distributions", output_dir)
    available = set(dist_data["measure"].unique()) if not dist_data.empty else set()
    present = [m for m in config.SUPPLEMENTARY_DISTRIBUTION_MEASURES
               if m in available]
    if present:
        # Panel dimensions mirror Fig 1A so the two figures sit as a visual
        # set; suptitle needs the extra top margin.
        fig_s5 = plt.figure(figsize=(3.6 * len(present), 3.0))
        if plot_supplementary_distributions(fig_s5, dist_data):
            fig_s5.suptitle("Additional IR Surrogate Distributions",
                            fontsize=12, fontweight="bold", y=0.98)
            fig_s5.subplots_adjust(
                left=0.04, right=0.99, top=0.86, bottom=0.18,
                wspace=0.22,
            )
            save_figure(fig_s5, "fig_s5", output_dir)
        else:
            plt.close(fig_s5)

    # S6: CGM → VAT prediction scatter (moved from Figure 2B)
    print("  Fig S6: CGM \u2192 VAT prediction scatter...")
    scatter = load_viz_data("fig2b_cgm_vat_scatter", output_dir)
    if not scatter.empty:
        fig_s6, ax_s6 = plt.subplots(figsize=(7, 7))
        plot_vat_scatter(ax_s6, scatter)
        fig_s6.tight_layout()
        save_figure(fig_s6, "fig_s6", output_dir)
    else:
        print("    Skipped — CGM-VAT scatter viz_data not available")

    # S7: Discordance sensitivity (clinical thresholds) — small-multiples
    print("  Fig S7: Discordance \u2014 clinical-threshold sensitivity...")
    s7_bmi = load_viz_data("fig_s7a_thresh_vat_bmi", output_dir)
    s7_hba1c = load_viz_data("fig_s7b_thresh_vat_hba1c", output_dir)
    _render_sensitivity_pair(
        output_dir=output_dir,
        bmi_data=s7_bmi, hba1c_data=s7_hba1c,
        bmi_groups=["Concordant High", "TOFI", "Concordant Low", "MHO"],
        hba1c_groups=["Concordant High", "Hidden IR", "Concordant Low",
                      "Glycemic Only"],
        bmi_suptitle="Clinical Threshold: VAT vs BMI",
        hba1c_suptitle="Clinical Threshold: VAT vs HbA1c",
        panel_a_name="fig_s7a_thresh_vat_bmi",
        panel_b_name="fig_s7b_thresh_vat_hba1c",
        composed_name="fig_s7",
        composed_suptitle="Discordance Sensitivity Analysis: Clinical Thresholds",
        skip_message="    Skipped \u2014 no threshold viz_data (rerun s07_discordance.py)",
    )

    # S8: Discordance sensitivity (\u00b12 SD residual) — small-multiples
    print("  Fig S8: Discordance \u2014 \u00b12 SD residual sensitivity...")
    s8_bmi = load_viz_data("fig_s8_bmi_sd2", output_dir)
    s8_hba1c = load_viz_data("fig_s8_hba1c_sd2", output_dir)
    _render_sensitivity_pair(
        output_dir=output_dir,
        bmi_data=s8_bmi, hba1c_data=s8_hba1c,
        bmi_groups=["VAT BMI-Expected",
                    "VAT Above BMI-Expected",
                    "VAT Below BMI-Expected"],
        hba1c_groups=["VAT HbA1c-Expected",
                      "VAT Above HbA1c-Expected"],
        bmi_suptitle="\u00b12 SD Threshold: VAT vs BMI",
        hba1c_suptitle="\u00b12 SD Threshold: VAT vs HbA1c",
        panel_a_name="fig_s8a_sd2_vat_bmi",
        panel_b_name="fig_s8b_sd2_vat_hba1c",
        composed_name="fig_s8",
        composed_suptitle="Discordance Sensitivity Analysis: \u00b12 SD Residual Threshold",
        skip_message="    Skipped \u2014 no SD=2 viz_data (rerun s07_discordance.py)",
    )

    # S9: Old Figure 3 A/B — discordance group metabolic profiles (bars)
    print("  Fig S9: Discordance group metabolic profiles (small-multiples bars)...")
    from scripts.figures.fig3_discordance import render_discordance_small_multiples
    bmi_data = load_viz_data("fig3a_vat_bmi", output_dir)
    hba1c_data = load_viz_data("fig3b_vat_hba1c", output_dir)
    if not bmi_data.empty or not hba1c_data.empty:
        panels_dir = Path(output_dir) / "panels"
        if not bmi_data.empty:
            from src.plotting import minimal_style
            minimal_style()
            fig_s9a = render_discordance_small_multiples(
                bmi_data,
                groups=["VAT BMI-Expected",
                        "VAT Above BMI-Expected",
                        "VAT Below BMI-Expected"],
                suptitle="VAT vs BMI \u2014 Metabolic Profile by Group",
            )
            save_panel(fig_s9a, "fig_s9a_bars_vat_bmi", output_dir)
        if not hba1c_data.empty:
            from src.plotting import minimal_style
            minimal_style()
            fig_s9b = render_discordance_small_multiples(
                hba1c_data,
                groups=["VAT HbA1c-Expected",
                        "VAT Above HbA1c-Expected",
                        "VAT Below HbA1c-Expected"],
                suptitle="VAT vs HbA1c \u2014 Metabolic Profile by Group",
            )
            save_panel(fig_s9b, "fig_s9b_bars_vat_hba1c", output_dir)

        setup_style()
        fig_s9 = plt.figure(figsize=(18, 9))
        gs_s9 = GridSpec(1, 2, figure=fig_s9, wspace=0.1)
        for i, (name, lbl) in enumerate([
            ("fig_s9a_bars_vat_bmi", "A"),
            ("fig_s9b_bars_vat_hba1c", "B"),
        ]):
            ax = fig_s9.add_subplot(gs_s9[0, i])
            img = load_panel_image(panels_dir, name)
            if img is not None:
                ax.imshow(img); label_panel(ax, lbl)
            ax.axis("off")
        fig_s9.tight_layout(pad=1.0)
        save_figure(fig_s9, "fig_s9", output_dir)
    else:
        print("    Skipped \u2014 no bar viz_data")

    # S10: CGM AUC bars + variability-vs-mean logistic-model AUC comparison
    # (complements Fig 3E; both share the fig5_cgm_discordance plotting helpers)
    print("  Fig S10: CGM discrimination details (AUC bars + model comparison)...")
    from scripts.figures.fig5_cgm_discordance import plot_auc_top, plot_model_auc
    auc_df = load_viz_data("fig5b_cgm_auc", output_dir)
    model_df = load_viz_data("fig5c_cgm_model_auc", output_dir)
    if not auc_df.empty or not model_df.empty:
        from src.plotting import minimal_style
        panels_dir = Path(output_dir) / "panels"
        if not auc_df.empty:
            minimal_style()
            fig_s10a, ax_s10a = plt.subplots(figsize=(6.5, 8.5))
            plot_auc_top(ax_s10a, auc_df)
            fig_s10a.tight_layout()
            save_panel(fig_s10a, "fig_s10a_cgm_auc", output_dir)
        if not model_df.empty:
            minimal_style()
            fig_s10b, ax_s10b = plt.subplots(figsize=(6.5, 5.5))
            plot_model_auc(ax_s10b, model_df)
            fig_s10b.tight_layout()
            save_panel(fig_s10b, "fig_s10b_cgm_model", output_dir)

        setup_style()
        fig_s10 = plt.figure(figsize=(14, 9))
        gs_s10 = GridSpec(1, 2, figure=fig_s10, wspace=0.15)
        for i, (name, lbl) in enumerate([
            ("fig_s10a_cgm_auc", "A"),
            ("fig_s10b_cgm_model", "B"),
        ]):
            ax = fig_s10.add_subplot(gs_s10[0, i])
            img = load_panel_image(panels_dir, name)
            if img is not None:
                ax.imshow(img); label_panel(ax, lbl)
            ax.axis("off")
        fig_s10.tight_layout(pad=1.0)
        save_figure(fig_s10, "fig_s10", output_dir)
    else:
        print("    Skipped \u2014 no CGM AUC viz_data")

    print("Supplementary figures complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    run(output_dir=args.output_dir)
