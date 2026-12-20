"""Figure 1: IR Surrogates Landscape and Correlations with Clinical Parameters.

Panels:
  (A) Distributions of IR surrogate measures
  (B) Spearman inter-correlation heatmap
  (C) Dot-matrix of clinical × IR-surrogate correlations, grouped by domain
      (size = |ρ|, color = ρ, IR surrogates on a shared x-axis).

Reads from viz_data CSVs — no raw data access required.
"""

import argparse
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
import seaborn as sns

from scripts.figures._layouts import LAYOUTS, compose
from scripts.figures._style import (
    setup_style, load_viz_data, save_panel, plot_ir_histograms, config,
)


# ── Panel B: Inter-correlation Heatmap ───────────────────────────────────────

def plot_intercorrelation(ax, viz_data: pd.DataFrame):
    """Plot Spearman inter-correlation heatmap (minimal style, lower triangle).

    Measures are ordered by cluster (Adiposity, Lipid-derived, Hepatic, Glycemic)
    and then by display order within cluster. Colored strips next to the axis labels
    and cluster-boundary lines make the within-cluster blocks along the diagonal
    legible at a glance.
    """
    from matplotlib.patches import Patch, Rectangle

    from src.plotting import (
        minimal_heatmap, add_minimal_cbar, mask_heatmap_upper_triangle,
    )

    corr = viz_data.set_index("measure")
    corr.index.name = None

    # Reorder by cluster \u2192 rank before renaming for display.
    ordered_cols = config.clustered_ir_order(corr.index)
    corr = corr.loc[ordered_cols, ordered_cols]
    clusters = [config.IR_MEASURES[c]["cluster"] for c in ordered_cols]

    corr = corr.rename(index=config.IR_LABELS, columns=config.IR_LABELS)
    corr = corr.apply(pd.to_numeric, errors="coerce")
    # Mask upper triangle AND diagonal (k=0)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=0)

    mappable = minimal_heatmap(
        ax, corr,
        vmin=-1, vmax=1, center=0,
        annot=True, fmt=".2f",
        annot_fontsize=7,
        mask=mask, square=True,
        title="IR Surrogate Inter-correlations (Spearman \u03c1)",
        xtick_rotation=45, xtick_fontsize=8, ytick_fontsize=8,
        frame=False,
    )
    mask_heatmap_upper_triangle(ax, n=corr.shape[0])

    n = corr.shape[0]

    # Cluster boundary lines across the lower triangle \u2014 soft separator at each
    # transition along the diagonal.
    boundaries = [i for i in range(1, n) if clusters[i] != clusters[i - 1]]
    for b in boundaries:
        ax.plot([0, b], [b, b], color="#444444", linewidth=0.9, zorder=5)
        ax.plot([b, b], [b, n], color="#444444", linewidth=0.9, zorder=5)

    # Cluster color strips \u2014 drawn just outside the heatmap, in the gutter
    # between the cells and the tick labels. We widen xlim/ylim to reserve
    # space, push the tick labels further out with labelpad so they sit
    # beyond the strips, and fill the reserved gutter with colored rectangles.
    gutter = 0.35   # strip thickness in data units
    gap = 0.12      # gap between heatmap cells and strip
    ax.set_xlim(-(gutter + gap), n)
    ax.set_ylim(n + gutter + gap, 0)   # y is inverted (row 0 on top)

    # Push labels out past the strip.
    label_pad_pts = 18  # points \u2014 fits a 0.35 data-unit strip at our scale
    ax.tick_params(axis="x", pad=label_pad_pts)
    ax.tick_params(axis="y", pad=label_pad_pts)

    for i, cluster in enumerate(clusters):
        color = config.IR_CLUSTER_COLORS[cluster]
        # Left strip (next to y-axis labels)
        ax.add_patch(Rectangle(
            (-(gutter + gap), i), gutter, 1,
            facecolor=color, edgecolor="none", zorder=6,
        ))
        # Bottom strip (below x-axis)
        ax.add_patch(Rectangle(
            (i, n + gap), 1, gutter,
            facecolor=color, edgecolor="none", zorder=6,
        ))

    # Cluster legend \u2014 placed in the empty upper-triangle region.
    legend_handles = [
        Patch(facecolor=config.IR_CLUSTER_COLORS[c], edgecolor="none", label=c)
        for c in config.IR_CLUSTER_ORDER
        if c in set(clusters)
    ]
    leg = ax.legend(
        handles=legend_handles,
        title="Cluster",
        loc="upper right",
        bbox_to_anchor=(0.995, 0.995),
        bbox_transform=ax.transAxes,
        frameon=False,
        fontsize=9,
        title_fontsize=10,
    )
    leg.set_zorder(30)  # above the upper-triangle white mask (zorder=20)

    add_minimal_cbar(ax.figure, mappable, ax,
                     label="Spearman \u03c1", shrink=0.55,
                     ticks=[-1, -0.5, 0, 0.5, 1])


# ── Panel C: Clinical × IR dot-matrix, grouped by domain ─────────────────────

# Size legend values (|ρ|) — used for both the plotted dots and the legend key.
_DOTPLOT_SIZE_LEGEND = (0.2, 0.4, 0.6, 0.8)
_DOTPLOT_SIZE_MIN = 25      # marker area at |ρ|→0
_DOTPLOT_SIZE_MAX = 470     # marker area at |ρ|=1
_DOTPLOT_VMIN = -0.8
_DOTPLOT_VMAX = 0.8
_DOTPLOT_CMAP = "RdBu_r"


def _rho_to_size(r: float) -> float:
    """Linear map |ρ|∈[0,1] → marker area (scatter ``s`` units)."""
    return _DOTPLOT_SIZE_MIN + (_DOTPLOT_SIZE_MAX - _DOTPLOT_SIZE_MIN) * min(abs(r), 1.0)


def plot_domain_dotplot(axes, viz_data: pd.DataFrame):
    """Dot-matrix variant of the clinical-domain correlation panel.

    Each subplot is one clinical domain; within a subplot, clinical variables
    populate the y-axis and IR surrogates share the x-axis across panels.
    Dot size encodes |Spearman ρ|; dot color encodes signed ρ on a diverging
    palette. Self-correlations (same column on both axes) are masked.
    """
    ir_measures = [c for c in config.FOREST_IR_MEASURES
                   if c in viz_data["IR Column"].unique()]
    n_ir = len(ir_measures)
    ir_labels = [config.ir_label(ir) for ir in ir_measures]

    cmap = plt.get_cmap(_DOTPLOT_CMAP)
    norm = mcolors.Normalize(vmin=_DOTPLOT_VMIN, vmax=_DOTPLOT_VMAX)

    domains = list(config.CLINICAL_DOMAINS.keys())

    for idx, domain_label in enumerate(domains):
        if idx >= len(axes):
            break
        ax = axes[idx]
        ddf = viz_data[viz_data["Domain"] == domain_label]

        if ddf.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=11, color="gray")
            ax.set_axis_off()
            continue

        # Order vars by strongest median |ρ| first (top of panel after invert).
        var_medians = ddf.groupby("Clinical Var")["rho"].apply(lambda x: x.abs().median())
        clin_vars = var_medians.sort_values(ascending=False).index.tolist()
        n_vars = len(clin_vars)

        pivot_rho = ddf.pivot_table(index="Clinical Var", columns="IR Column",
                                    values="rho", aggfunc="first")
        pivot_rho = pivot_rho.reindex(index=clin_vars, columns=ir_measures)
        var_to_col = dict(zip(ddf["Clinical Var"], ddf["Clinical Column"]))
        col_to_src = dict(zip(ddf["Clinical Var"], ddf.get("Data Source", "")))

        # Alternating row shading for readability
        for i in range(n_vars):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, facecolor="#f5f5f5",
                           edgecolor="none", zorder=0)

        # Dots
        for i, var in enumerate(clin_vars):
            clin_col = var_to_col.get(var)
            for j, ir_col in enumerate(ir_measures):
                if clin_col == ir_col:
                    continue  # mask self-correlation
                rho = pivot_rho.loc[var, ir_col]
                if pd.isna(rho):
                    continue
                ax.scatter(
                    j, i,
                    s=_rho_to_size(rho),
                    color=cmap(norm(rho)),
                    edgecolor="#333333",
                    linewidth=0.5,
                    zorder=3,
                )

        # Y axis: clinical variables (with source tag)
        display_labels = [
            f"{v} [{col_to_src.get(v, '')}]" if col_to_src.get(v) else v
            for v in clin_vars
        ]
        ax.set_yticks(range(n_vars))
        ax.set_yticklabels(display_labels, fontsize=11)
        ax.set_ylim(-0.5, n_vars - 0.5)
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0, pad=2)

        # X axis: IR surrogates — labelled only on the bottom row of the grid
        ax.set_xticks(range(n_ir))
        ax.set_xlim(-0.5, n_ir - 0.5)
        if not ax.get_subplotspec().is_last_row():
            ax.tick_params(axis="x", labelbottom=False, bottom=False)
        else:
            ax.set_xticklabels(ir_labels, rotation=35, ha="right", fontsize=12)
            ax.tick_params(axis="x", length=0, pad=2)

        # Domain title (panel header)
        ax.set_title(domain_label, loc="left", fontsize=13,
                     fontweight="bold", pad=6)

        # Subtle spines
        for spine in ax.spines.values():
            spine.set_color("#cccccc")
            spine.set_linewidth(0.6)
        ax.set_axisbelow(True)

    for j in range(len(domains), len(axes)):
        axes[j].set_visible(False)

    return cmap, norm


def _add_dotplot_legends(fig, cmap, norm):
    """Add a horizontal colorbar (ρ) and a horizontal |ρ|-size key, side by side
    in a strip below the main grid."""
    # Left: horizontal colorbar — signed ρ
    cbar_ax = fig.add_axes([0.14, 0.045, 0.28, 0.022])
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal", extend="both")
    cbar.ax.tick_params(labelsize=10)
    cbar.set_ticks([-0.8, -0.4, 0, 0.4, 0.8])
    fig.text(0.28, 0.10, "Spearman \u03c1", fontsize=12, fontweight="bold",
             ha="center", va="center")

    # Right: horizontal size key — |ρ| dots at shared y, numeric labels below
    leg_ax = fig.add_axes([0.52, 0.0, 0.44, 0.10])
    leg_ax.set_axis_off()
    leg_ax.set_xlim(0, 1)
    leg_ax.set_ylim(0, 1)
    leg_ax.text(0.5, 0.92, "Dot size  |\u03c1|", fontsize=12,
                fontweight="bold", ha="center", va="center")
    x_positions = np.linspace(0.10, 0.90, len(_DOTPLOT_SIZE_LEGEND))
    for x, r in zip(x_positions, _DOTPLOT_SIZE_LEGEND):
        leg_ax.scatter(x, 0.55, s=_rho_to_size(r),
                       color="#888888", edgecolor="#333333", linewidth=0.5)
        leg_ax.text(x, 0.12, f"{r:.1f}", fontsize=11, ha="center", va="center")


# ── Compose ──────────────────────────────────────────────────────────────────

def run(output_dir: str = "output"):
    setup_style()

    dist_data = load_viz_data("fig1a_distributions", output_dir)
    corr_data = load_viz_data("fig1b_intercorrelation", output_dir)
    forest_data = load_viz_data("fig1c_domain_correlations", output_dir)

    if dist_data.empty and corr_data.empty and forest_data.empty:
        print("  No viz_data available for Figure 1. Skipping.")
        return

    # Panel A: Distributions
    if not dist_data.empty:
        measures_present = [m for m in config.DISTRIBUTION_IR_MEASURES
                            if m in dist_data["measure"].unique()]
        if not measures_present:
            measures_present = list(dist_data["measure"].unique())
        n_measures = len(measures_present)
        ncols_a = 3  # 3x3 grid per Notes16_04 item 1
        nrows_a = (n_measures + ncols_a - 1) // ncols_a
        panel_w, panel_h = 3.25, 2.6
        fig_a, axes_a = plt.subplots(
            nrows_a, ncols_a,
            figsize=(panel_w * ncols_a, panel_h * nrows_a),
        )
        plot_ir_histograms(
            np.atleast_2d(axes_a).flatten(), dist_data, measures_present,
        )
        fig_a.subplots_adjust(
            left=0.04, right=0.99, top=0.96, bottom=0.12,
            wspace=0.22, hspace=0.50,
        )
        save_panel(fig_a, "fig1a_distributions", output_dir)

    # Panel B: Intercorrelation
    if not corr_data.empty:
        fig_b, ax_b = plt.subplots(figsize=(10, 9))
        plot_intercorrelation(ax_b, corr_data)
        fig_b.tight_layout()
        save_panel(fig_b, "fig1b_intercorrelation", output_dir)

    # Panel C: Dot-matrix of clinical × IR correlations in a 2×3 domain grid.
    if not forest_data.empty:
        domains = list(config.CLINICAL_DOMAINS.keys())
        n_rows, n_cols = 2, 3

        fig_c = plt.figure(figsize=(17, 11))
        gs_c = GridSpec(
            n_rows, n_cols, figure=fig_c,
            hspace=0.45, wspace=0.55,
            left=0.07, right=0.985, top=0.915, bottom=0.28,
        )
        dot_axes = [
            fig_c.add_subplot(gs_c[i // n_cols, i % n_cols])
            for i in range(len(domains))
        ]
        cmap, norm = plot_domain_dotplot(dot_axes, forest_data)
        _add_dotplot_legends(fig_c, cmap, norm)

        fig_c.suptitle(
            "Spearman Correlations with IR Measures by Clinical Domain",
            fontsize=14, fontweight="bold", y=0.965,
        )
        save_panel(fig_c, "fig1c_dotplot", output_dir)

    # Compose per LAYOUTS["fig1"] — edit scripts/figures/_layouts.py to change
    # panel placement, grid ratios, or figure size.
    compose(LAYOUTS["fig1"], output_dir=output_dir)

    print("Figure 1 complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    run(output_dir=args.output_dir)
