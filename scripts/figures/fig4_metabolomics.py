"""Figure 4: Metabolomics — IR Prediction, SHAP Importance, and Discordance.

Panels (2-row layout: A|B top, C full-width bottom):
  (A) NMR metabolomics → IR prediction R² across all IR surrogates.
  (B) Top metabolite SHAP importance, averaged across IR targets.
  (C) Top NMR metabolites discriminating discordant VAT subphenotypes on both
      VAT-BMI and VAT-HbA1c axes (relocated here from the previous Fig 3F).

Reads from viz_data CSVs — no raw data access required.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.plotting import minimal_style, minimal_hbars, minimal_grouped_bars

from scripts.figures._layouts import LAYOUTS, compose
from scripts.figures._style import (
    setup_style, load_viz_data, save_panel, config,
)


# ── Panel A: Metabolomics R² ────────────────────────────────────────────────

def plot_metabolomics_r2(ax, viz_data: pd.DataFrame):
    """Horizontal bar chart of metabolomics → IR prediction R², IR targets.

    Single accent color (Fordham-style). All value labels are anchored to a
    single right-hand "value column" so short/near-zero bars (e.g. Liver
    Attenuation) never crowd the y-axis tick text. HbA1c is excluded from the
    panel — its near-zero R² is discussed in the results text instead.
    """
    viz_data = viz_data[viz_data["target"] != "bt_hba1c"].copy()
    viz_data = viz_data.sort_values("r2", ascending=True)

    bars = minimal_hbars(
        ax,
        labels=viz_data["label"].tolist(),
        values=viz_data["r2"].tolist(),
        color="#D55E00",
        edgecolor="black", linewidth=1.0,
        annotate=False,
        xlabel="Cross-validated R\u00b2",
        title="NMR Metabolomics \u2192 IR Prediction",
        pad_frac=0.18,
    )

    # Aligned value column just inside the right edge of the plot — constant x
    # for every bar, so the 0.01 Liver Attenuation label sits well clear of the
    # "Liver Attenuation" y-tick label and longer bars don't have their labels
    # drift past them.
    xmax = ax.get_xlim()[1]
    label_x = xmax - (xmax - ax.get_xlim()[0]) * 0.01
    for bar, val in zip(bars, viz_data["r2"].tolist()):
        y = bar.get_y() + bar.get_height() / 2
        ax.text(label_x, y, f"{val:.2f}",
                ha="right", va="center",
                fontsize=9, color="#525252")


# ── Panel B: Metabolomics SHAP importance ────────────────────────────────────

def plot_metabolomics_shap(ax, viz_data: pd.DataFrame, top_n: int = 15):
    """Horizontal bar chart of top SHAP metabolites with a single-hue gradient.

    The darker the orange, the higher the rank — adds visual hierarchy on top
    of the length cue without introducing a second color dimension.
    """
    from matplotlib.colors import LinearSegmentedColormap

    avg_imp = (viz_data.groupby("metabolite")["mean_abs_shap"]
               .mean().sort_values(ascending=False).head(top_n)
               .sort_values(ascending=True))

    labels = [config.metabolite_label(m) for m in avg_imp.index]

    # Sequential single-hue palette (light → deep orange), matched to
    # FOREST_IR_PALETTE's "#D55E00" so it ties in with the rest of the paper.
    accent_cmap = LinearSegmentedColormap.from_list(
        "shap_accent", ["#F8C9A4", "#E88747", "#D55E00", "#8B3A00"],
    )
    vals = avg_imp.values.astype(float)
    vmin, vmax = float(vals.min()), float(vals.max())
    denom = (vmax - vmin) or 1.0
    normed = (vals - vmin) / denom
    colors = [accent_cmap(t) for t in normed]

    minimal_hbars(
        ax,
        labels=labels,
        values=avg_imp.values.tolist(),
        colors=colors,
        edgecolor="black", linewidth=0.9,
        annotate=True, annotate_fmt="{:.1f}", annotate_fontsize=9,
        annotate_offset=0.015,
        xlabel="Mean |SHAP| (across IR targets)",
        title="Top NMR Metabolite Predictors",
        pad_frac=0.12,
    )


# ── Panel C: Metabolomics discordance discrimination ─────────────────────────

def plot_metabolomics_discordance(ax, viz_data_bmi: pd.DataFrame,
                                  viz_data_hba1c: pd.DataFrame):
    """Horizontal grouped bar chart of top discriminating metabolites.

    Annotations turned off — with two bars per feature of very different
    magnitudes (e.g. VAT-BMI ≈ 108 vs VAT-HbA1c ≈ 52), the shorter bar's
    label falls inside the longer bar visually. The x-axis already conveys
    the value. Legend sits below the plot so it never overlaps data.
    """
    frames = []
    for df, label in [(viz_data_bmi, "VAT\u2013BMI"), (viz_data_hba1c, "VAT\u2013HbA1c")]:
        if df.empty:
            continue
        tmp = df.copy()
        tmp["axis"] = label
        frames.append(tmp)

    if not frames:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return

    combined = pd.concat(frames, ignore_index=True)
    if "qvalue" not in combined.columns:
        ax.text(0.5, 0.5, "No q-values", ha="center", va="center", transform=ax.transAxes)
        return

    combined["neg_log_q"] = -np.log10(combined["qvalue"].clip(lower=1e-300))
    avg_sig = combined.groupby("feature")["neg_log_q"].mean().nlargest(15)
    top_feats = avg_sig.index.tolist()

    top_data = combined[combined["feature"].isin(top_feats)]
    pivot = top_data.pivot_table(index="feature", columns="axis",
                                  values="neg_log_q", aggfunc="mean")
    # Largest values at top of chart (reverse for bottom-up plotting)
    pivot = pivot.reindex(top_feats[::-1])

    palette = {"VAT\u2013BMI": "#D55E00", "VAT\u2013HbA1c": "#0072B2"}
    labels = [config.metabolite_label(f) for f in pivot.index]
    group_data = {col: pivot[col].fillna(0).values.tolist()
                  for col in pivot.columns}

    minimal_grouped_bars(
        ax, labels, group_data,
        palette=palette,
        edgecolor="black", linewidth=0.9,
        annotate=False,
        xlabel=r"$-\log_{10}$(q-value)",
        title="Metabolomics: Discordance Discrimination",
        orientation="horizontal", legend=False,
    )
    # External legend below plot so it never overlaps data bars.
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=palette[g], edgecolor="black", linewidth=0.9,
                     alpha=0.95, label=g) for g in group_data.keys()]
    ax.legend(handles=handles, loc="upper center",
              bbox_to_anchor=(0.5, -0.10), ncol=len(handles),
              frameon=False, fontsize=9)


# ── Compose ──────────────────────────────────────────────────────────────────

def run(output_dir: str = "output"):
    metab_r2 = load_viz_data("fig4a_metabolomics_r2", output_dir)
    metab_shap = load_viz_data("fig4b_metabolomics_shap", output_dir)
    metab_disc_bmi = load_viz_data(
        "fig4c_metabolomics_discordance_group_vat_bmi", output_dir)
    metab_disc_hba1c = load_viz_data(
        "fig4c_metabolomics_discordance_group_vat_hba1c", output_dir)

    if metab_r2.empty and metab_shap.empty:
        print("  No viz_data available for Figure 4. Skipping.")
        return

    minimal_style()

    # Panel A: Metabolomics R²
    if not metab_r2.empty:
        fig_a, ax_a = plt.subplots(figsize=(8, 5))
        plot_metabolomics_r2(ax_a, metab_r2)
        fig_a.tight_layout()
        save_panel(fig_a, "fig4a_metabolomics_r2", output_dir)

    # Panel B: Metabolomics SHAP
    if not metab_shap.empty:
        fig_b, ax_b = plt.subplots(figsize=(8, 6))
        plot_metabolomics_shap(ax_b, metab_shap)
        fig_b.tight_layout()
        save_panel(fig_b, "fig4b_metabolomics_shap", output_dir)

    # Panel C: NMR discordance discrimination (relocated from Fig 3F).
    # Wider canvas than A/B since it runs the full width of the composed figure.
    if not metab_disc_bmi.empty or not metab_disc_hba1c.empty:
        fig_c, ax_c = plt.subplots(figsize=(14, 6))
        plot_metabolomics_discordance(ax_c, metab_disc_bmi, metab_disc_hba1c)
        fig_c.tight_layout()
        save_panel(fig_c, "fig4c_metab_discordance", output_dir)

    # Re-apply pub_style for composition
    setup_style()

    # Compose per LAYOUTS["fig4"]: A | B top, C spans full-width bottom.
    compose(LAYOUTS["fig4"], output_dir=output_dir)

    print("Figure 4 complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    run(output_dir=args.output_dir)
