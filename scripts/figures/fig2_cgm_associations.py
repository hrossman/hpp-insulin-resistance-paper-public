"""Figure 2: CGM Associations with IR Measures.

Panels:
  (A) CGM x IR heatmap
  (B) CGM -> VAT scatter (GBR prediction)
  (C) SHAP beeswarm
  (D) PNP3 replication scatter

Reads from viz_data CSVs — no raw data access required.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from scripts.figures._layouts import LAYOUTS, compose
from scripts.figures._style import (
    setup_style, load_viz_data, save_panel, plot_cgm_ir_heatmap, config,
)


# ── Panel B: VAT Scatter ────────────────────────────────────────────────────

def plot_vat_scatter(ax, viz_data: pd.DataFrame):
    """Plot CGM -> VAT prediction scatter (Fordham-minimal style).

    Dense cloud (~5k points) drawn as tiny rasterized dots; identity line
    (y = x) is the prediction-quality reference. N / R² / ρ card sits in the
    upper-left whitespace where the cloud is thinnest.
    """
    from src.plotting import minimal_scatter
    from src.stats import compute_r2

    actual = viz_data["actual"].values
    predicted = viz_data["gbr_predicted"].values

    r2 = compute_r2(actual, predicted)
    rho, _ = sp_stats.spearmanr(actual, predicted)
    n = len(viz_data)

    # DEXA VAT orange — matches the DEXA VAT Mass panel in Fig 1A for a
    # coherent "VAT is the throughline" palette across the figure set.
    color = config.FOREST_IR_PALETTE.get("total_scan_vat_mass", "#D55E00")

    stat = f"N = {n:,}\nR\u00b2 = {r2:.3f}\n\u03c1 = {rho:.3f}"

    minimal_scatter(
        ax, actual, predicted,
        color=color,
        identity_line=True,
        equal_aspect=True,
        xlabel="Actual VAT Mass (g)",
        ylabel="Predicted VAT Mass (g)",
        stat_text=stat, stat_loc="upper left",
    )


# ── Panel C: SHAP Beeswarm ──────────────────────────────────────────────────

def plot_shap_beeswarm(shap_data: pd.DataFrame, features_data: pd.DataFrame):
    """Plot SHAP beeswarm. Returns the figure created by SHAP."""
    try:
        import shap
        display_names = {c: config.FEATURE_DISPLAY_NAMES.get(c, c) for c in shap_data.columns}
        shap_renamed = shap_data.rename(columns=display_names)
        X_df = pd.DataFrame(features_data.values,
                            columns=[display_names.get(c, c) for c in features_data.columns])
        fig, ax = plt.subplots(figsize=(8, 10))
        plt.sca(ax)
        shap.summary_plot(shap_renamed.values, X_df, show=False, max_display=10)
        return plt.gcf()
    except Exception:
        fig, ax = plt.subplots(figsize=(8, 10))
        ax.text(0.5, 0.5, "SHAP plot unavailable", ha="center", va="center",
                transform=ax.transAxes, fontsize=10)
        return fig


# ── Panel D: Replication Scatter ─────────────────────────────────────────────

def plot_replication(ax, viz_data: pd.DataFrame):
    """Plot HPP vs PNP3 effect-size replication scatter (Fordham-minimal style).

    Sparse set (~230 pairs) in signed-ρ space → larger edged dots, thin zero
    crosshair (sign agreement is load-bearing here), soft-grey y=x reference.
    Axes are kept square so the identity line is visually meaningful.
    """
    from src.plotting import minimal_scatter

    r, _ = sp_stats.pearsonr(viz_data["rho_hpp"], viz_data["rho_pnp3"])
    n = len(viz_data)
    stat = f"Pearson r = {r:.3f}\n{n:,} pairs"

    minimal_scatter(
        ax, viz_data["rho_hpp"], viz_data["rho_pnp3"],
        color=config.FOREST_IR_PALETTE.get("mets_ir", "#0072B2"),
        identity_line=True,
        crosshair=True,
        equal_aspect=True,
        xlim=(-0.5, 0.5), ylim=(-0.5, 0.5),
        xlabel="HPP Spearman \u03c1",
        ylabel="PNP3 Spearman \u03c1",
        stat_text=stat, stat_loc="upper left",
    )


# ── Compose ──────────────────────────────────────────────────────────────────

def run(output_dir: str = "output"):
    setup_style()

    heatmap_data = load_viz_data("fig2a_cgm_ir_heatmap", output_dir)
    scatter_data = load_viz_data("fig2b_cgm_vat_scatter", output_dir)
    shap_data = load_viz_data("fig2c_shap_values", output_dir)
    features_data = load_viz_data("fig2c_shap_features", output_dir)
    replication_data = load_viz_data("fig2d_matched_replication", output_dir)

    # Panel A: CGM heatmap
    if not heatmap_data.empty:
        fig_a, ax_a = plt.subplots(figsize=(12, 6))
        plot_cgm_ir_heatmap(ax_a, heatmap_data, title="CGM Metrics \u00d7 IR Measures")
        fig_a.tight_layout()
        save_panel(fig_a, "fig2a_cgm_ir_heatmap", output_dir)

    # Panel B: VAT scatter
    if not scatter_data.empty:
        fig_b, ax_b = plt.subplots(figsize=(6, 6))
        plot_vat_scatter(ax_b, scatter_data)
        fig_b.tight_layout()
        save_panel(fig_b, "fig2b_cgm_vat_scatter", output_dir)

    # Panel C: SHAP beeswarm
    if not shap_data.empty and not features_data.empty:
        fig_c = plot_shap_beeswarm(shap_data, features_data)
        fig_c.tight_layout()
        save_panel(fig_c, "fig2c_shap_beeswarm", output_dir)

    # Panel D: Replication
    if not replication_data.empty:
        fig_d, ax_d = plt.subplots(figsize=(6, 6))
        plot_replication(ax_d, replication_data)
        fig_d.tight_layout()
        save_panel(fig_d, "fig2d_pnp3_replication", output_dir)

    # Compose per LAYOUTS["fig2"]: A hero on top, B+C beneath.
    # Per Figure_notes_15_04 #3: CGM→VAT scatter (formerly Panel B) is now
    # Supplementary Figure S6; the standalone panel still renders above and
    # is picked up by fig_supplementary.py.
    compose(LAYOUTS["fig2"], output_dir=output_dir)

    print("Figure 2 complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    run(output_dir=args.output_dir)
