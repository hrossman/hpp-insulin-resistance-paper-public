"""Figure 3: Discordance between VAT-based and Conventional IR Classification.

Panels (5-panel layout):
  (A) Standardized-residual scatter: VAT residual (z) vs BMI
  (B) Standardized-residual scatter: VAT residual (z) vs HbA1c
  (C) Clinical profile forest: VAT-BMI groups (z-scored)
  (D) Clinical profile forest: VAT-HbA1c groups (z-scored)
  (E) CGM effect-size dot matrix (Cohen's d, 16-metric curated subset)

NMR discordance discrimination previously shown here (Fig 3F) now lives in
Fig 4 Panel C.

Reads from viz_data CSVs — no raw data access required.
"""

import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.figures._layouts import LAYOUTS, compose
from scripts.figures._style import (
    setup_style, load_viz_data, save_panel, config,
)
from src.plotting import minimal_style, minimal_diverging_cmap, MINIMAL_TEXT_COLOR


# ── Panel A/B: Discordance bar plots ────────────────────────────────────────

# Per Figure_notes_15_04 #4: attenuation is also dropped from the bar plots
# (its raw mean ~0.4 looks like zero alongside features with means 30-160).
# Attenuation remains in the z-scored small-multiples forest (panels C/D).
DISCORDANCE_DROP_FEATURES = {"total_scan_vat_mass", "attenuation_db_cm_mhz"}


# Curated 16-metric IGLU grouping for Fig 3E. Reclassifies SD and CV as
# Variability (they are dispersion metrics, not central-tendency), and drops
# metrics the reader does not need to see alongside the discordance groups —
# median/time<70/eA1c/GVP/MAG/SD-of-ROC/hypo-index/hyper-index/IGC plus the
# GRADE sub-decompositions and AUC. The full 29-metric view is preserved in
# config.IGLU_GROUPS for the supplementary.
FIG3E_IGLU_GROUPS = {
    "Central Tendency": ["iglu_mean"],
    "Time-in-Range":    ["iglu_in_range_70_180", "iglu_in_range_63_140",
                         "iglu_above_140", "iglu_above_180"],
    "HbA1c Estimates":  ["iglu_gmi"],
    "Variability":      ["iglu_mage", "iglu_modd", "iglu_conga",
                         "iglu_sd", "iglu_cv"],
    "Risk Indices":     ["iglu_lbgi", "iglu_hbgi", "iglu_adrr"],
    "Composite":        ["iglu_grade", "iglu_j_index"],
}


# Label map for bar-plot tile titles (pools IR / radar / generic display names)
_DISCORDANCE_LABEL_MAP = {
    **config.IR_LABELS, **config.RADAR_VARIABLES,
    **getattr(config, "FEATURE_DISPLAY_NAMES", {}),
    "odi": "ODI", "ahi": "AHI",
}


def plot_discordance_bars(ax, viz_data: pd.DataFrame, title: str):
    """Single-axis grouped bar plot (used by supplementary S7/S8 sensitivity figs).

    Fig 3 A/B use render_discordance_small_multiples instead — this single-axis
    variant is kept for contexts where a compact grouped bar makes sense.
    """
    from src.plotting import minimal_grouped_bars

    viz_data = viz_data[~viz_data["feature"].isin(DISCORDANCE_DROP_FEATURES)]
    mean_cols = [c for c in viz_data.columns if c.endswith("_mean")]
    groups = [c.replace("_mean", "") for c in mean_cols]
    if not groups:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes)
        return

    features = viz_data["feature"].tolist()[:12]
    feat_labels = [_DISCORDANCE_LABEL_MAP.get(f, f) for f in features]

    group_data = {}
    group_ns = {}
    for g in groups:
        group_data[g] = viz_data.loc[viz_data["feature"].isin(features),
                                     f"{g}_mean"].values.tolist()
        n_col = f"{g}_n"
        if n_col in viz_data.columns:
            group_ns[g] = int(viz_data[n_col].iloc[0])

    minimal_grouped_bars(
        ax, feat_labels, group_data,
        palette=config.DISCORDANCE_PALETTE,
        group_ns=group_ns,
        ylabel="Group Mean", title=title,
        rotate_x=45, legend=True, legend_loc="upper right",
    )


def render_discordance_small_multiples(viz_data: pd.DataFrame, *,
                                        groups: list[str],
                                        suptitle: str):
    """Render Fig 3A/B as a minimal small-multiples grid (one tile per feature).

    Each metabolic feature gets its own y-axis so features with wildly different
    scales (DEXA VAT Mass ~800 vs TyG ~8) all stay legible.

    Returns a matplotlib Figure — caller saves via save_panel.
    """
    from src.plotting import minimal_style, minimal_small_multiples

    minimal_style()
    features = [f for f in viz_data["feature"].tolist()
                if f not in DISCORDANCE_DROP_FEATURES]
    fig, _ = minimal_small_multiples(
        features=features,
        viz_df=viz_data,
        groups=groups,
        palette=config.DISCORDANCE_PALETTE,
        label_map=_DISCORDANCE_LABEL_MAP,
        ncols=5,
        panel_size=(2.4, 2.2),
        suptitle=suptitle,
        annotate=True,
        annotate_fmt="{:.2f}",
    )
    return fig


# ── Panel C/D: Small-multiples forest (matches Fig 3A/B layout) ─────────────

def _shared_xlim(*viz_dfs: pd.DataFrame, pad_frac: float = 0.15) -> tuple[float, float]:
    """Symmetric x-range covering max |z|+SE across all provided panels.

    Used so every mini-panel in 3C/3D shares the same z-score x-axis — features
    are directly comparable both within a panel and across panels.
    """
    frames = [df for df in viz_dfs if not df.empty]
    if not frames:
        return (-1.0, 1.0)
    combined = pd.concat(frames, ignore_index=True)
    vmax = float((combined["z_mean"].abs() + combined["z_se"]).max())
    vmax = max(vmax * (1 + pad_frac), 0.5)
    return (-vmax, vmax)


def plot_discordance_forest_small_multiples(
    viz_data: pd.DataFrame,
    *,
    groups: list[str],
    palette: dict,
    suptitle: str,
    xlim: tuple[float, float],
    ncols: int = 3,
    panel_size: tuple[float, float] = (3.0, 1.3),
) -> plt.Figure:
    """Fig 3A/B-style small-multiples grid, but with forest dots + SE whiskers.

    One mini-panel per feature. Each tile draws one colored dot per group with
    a horizontal SE whisker; groups are stacked vertically. All tiles share
    the same x-axis z-score range for direct cross-feature comparison. Group
    names + N are carried by a single legend at the top; per-tile y-ticks are
    hidden to keep the grid clean.

    Parameters
    ----------
    viz_data : DataFrame with columns variable, variable_label, group, z_mean,
               z_se, n (one row per (variable, group) pair).
    groups : list[str] — group display order, top → bottom within each tile.
    palette : dict mapping group name → color.
    suptitle : figure-level title rendered above the shared legend.
    xlim : shared x-axis range (pass the result of _shared_xlim so 3C and 3D
           use identical z-axes).
    ncols : grid columns (default 4 → 3 rows × 4 cols = 12 cells for 11 features).
    panel_size : (width_in, height_in) per tile.

    Returns
    -------
    plt.Figure
    """
    from matplotlib.lines import Line2D

    if viz_data.empty:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes)
        return fig

    # Feature order from ORGAN_GROUPS — keeps related features adjacent in the
    # grid even though organ boundaries aren't explicitly drawn.
    available = set(viz_data["variable"].unique())
    features: list[str] = []
    for _, feats in config.ORGAN_GROUPS:
        features.extend([f for f in feats if f in available])

    var_label_map = dict(zip(viz_data["variable"], viz_data["variable_label"]))

    # Group lookup: group → {feature: (z, se, n)}
    group_lookup: dict[str, dict[str, tuple[float, float, int]]] = {}
    for g in groups:
        gdf = viz_data[viz_data["group"] == g]
        group_lookup[g] = {
            row["variable"]: (row["z_mean"], row["z_se"], int(row["n"]))
            for _, row in gdf.iterrows()
        }

    n_panels = len(features)
    nrows = (n_panels + ncols - 1) // ncols
    fig_w = ncols * panel_size[0]
    fig_h = nrows * panel_size[1] + 1.1  # reserve top band for legend+suptitle
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h),
                             squeeze=False, sharex=True)

    for idx, feat in enumerate(features):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        ax.axvline(0, color="#cccccc", linewidth=0.6, zorder=1)

        for gi, g in enumerate(groups):
            z, se, _ = group_lookup[g].get(feat, (np.nan, np.nan, 0))
            if np.isnan(z):
                continue
            ax.errorbar([z], [gi], xerr=[se], fmt="o",
                        color=palette[g], markersize=6,
                        markeredgecolor="white", markeredgewidth=0.8,
                        capsize=2.5, elinewidth=1.0, zorder=3)
            # z-value annotation beside the dot
            x_text = z + se + (xlim[1] - xlim[0]) * 0.015
            ax.text(x_text, gi, f"{z:+.2f}", fontsize=6.5,
                    color=MINIMAL_TEXT_COLOR, va="center", ha="left")

        ax.set_title(var_label_map.get(feat, feat),
                     fontsize=9, pad=3, color=MINIMAL_TEXT_COLOR)
        ax.set_yticks(np.arange(len(groups)))
        ax.set_yticklabels([""] * len(groups))  # legend carries group names
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=7, colors=MINIMAL_TEXT_COLOR)
        ax.set_xlim(xlim)
        ax.set_ylim(-0.5, len(groups) - 0.5)
        ax.invert_yaxis()

        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_edgecolor(MINIMAL_TEXT_COLOR)
        ax.spines["bottom"].set_linewidth(0.8)

    # Hide unused tiles
    for j in range(n_panels, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r, c].set_axis_off()

    # Shared legend at the top
    handles = []
    for g in groups:
        n = next(iter(group_lookup[g].values()))[2] if group_lookup[g] else 0
        handles.append(Line2D([0], [0], marker="o", color=palette[g],
                              linestyle="None", markersize=7,
                              label=f"{g} (N={n:,})"))
    fig.legend(handles=handles, loc="upper center", ncol=len(groups),
               bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=10)

    fig.suptitle(suptitle, fontsize=12, fontweight="bold",
                 color=MINIMAL_TEXT_COLOR, y=1.05)
    fig.supxlabel("z-score (group mean)", fontsize=9,
                  color=MINIMAL_TEXT_COLOR, y=0.01)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))

    return fig


# ── Panel A/B: Residual scatter (VAT vs regressor) ─────────────────────────

def plot_residual_scatter(ax, scatter_data: pd.DataFrame,
                          params_data: pd.DataFrame, *,
                          xlabel: str, title: str):
    """Standardized-residual scatter with ±1/±2 SD classification bands.

    y-axis is the standardized residual of VAT on the regressor (sex-specific
    regression from s07_discordance). Horizontal line at 0 is the regression
    fit; shaded bands at ±1 SD (inner) and ±2 SD (outer) mark the
    classification thresholds directly. params_data is unused here but kept
    in the signature for backward compatibility.
    """
    del params_data  # unused in residual view

    if scatter_data.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes)
        return

    palette = config.DISCORDANCE_PALETTE
    groups = scatter_data["group"].unique()

    x_min = float(scatter_data["regressor"].min())
    x_max = float(scatter_data["regressor"].max())
    pad = 0.02 * (x_max - x_min)
    xlo, xhi = x_min - pad, x_max + pad

    # Bands (behind points). ±2 SD is wider + lighter; ±1 SD is narrower + darker.
    ax.axhspan(-2, 2, facecolor="#888888", alpha=0.06, zorder=1)
    ax.axhspan(-1, 1, facecolor="#888888", alpha=0.12, zorder=1)
    ax.axhline(0, color="#333333", linewidth=1.2, linestyle="--",
               alpha=0.7, zorder=2)
    ax.axhline(1, color="#666666", linewidth=0.6, linestyle=":", zorder=2)
    ax.axhline(-1, color="#666666", linewidth=0.6, linestyle=":", zorder=2)
    ax.axhline(2, color="#666666", linewidth=0.6, linestyle=":", zorder=2)
    ax.axhline(-2, color="#666666", linewidth=0.6, linestyle=":", zorder=2)

    # Scatter points
    group_order = [g for g in palette if g in set(groups)]
    for g in group_order:
        mask = scatter_data["group"] == g
        n = int(mask.sum())
        ax.scatter(
            scatter_data.loc[mask, "regressor"],
            scatter_data.loc[mask, "residual_z"],
            s=6, alpha=0.35, color=palette.get(g, "#999"),
            edgecolor="none", label=f"{g} (N={n:,})", zorder=3,
        )

    # SD band legend annotations (empty handles for legend)
    ax.fill_between([], [], [], alpha=0.12, color="#888888", label="\u00b11 SD")
    ax.fill_between([], [], [], alpha=0.06, color="#888888", label="\u00b12 SD")

    ax.set_xlim(xlo, xhi)
    ax.set_ylim(-4, 4)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("VAT Standardized Residual (z)", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=7, loc="upper left", frameon=True, framealpha=0.9,
              markerscale=2.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)


# ── Compose ──────────────────────────────────────────────────────────────────

def run(output_dir: str = "output"):
    setup_style()

    # Load all viz_data
    scatter_bmi = load_viz_data("fig3_scatter_vat_bmi", output_dir)
    scatter_bmi_params = load_viz_data("fig3_scatter_vat_bmi_params", output_dir)
    scatter_hba1c = load_viz_data("fig3_scatter_vat_hba1c", output_dir)
    scatter_hba1c_params = load_viz_data("fig3_scatter_vat_hba1c_params", output_dir)
    radar_bmi = load_viz_data("fig3c_radar_vat_bmi", output_dir)
    radar_hba1c = load_viz_data("fig3d_radar_vat_hba1c", output_dir)

    # Panel A: Residual scatter VAT vs BMI.
    # Aspect wider than tall (figsize 9×4.5 → aspect 2.0) so row 0 of the
    # composed figure sits visibly shorter than the C/D and E rows below.
    if not scatter_bmi.empty:
        fig_a, ax_a = plt.subplots(figsize=(9, 4.5))
        plot_residual_scatter(ax_a, scatter_bmi, scatter_bmi_params,
                              xlabel="BMI (kg/m\u00b2)",
                              title="VAT vs BMI: Residual Classification")
        fig_a.tight_layout()
        save_panel(fig_a, "fig3a_scatter_vat_bmi", output_dir)

    # Panel B: Residual scatter VAT vs HbA1c.
    if not scatter_hba1c.empty:
        fig_b, ax_b = plt.subplots(figsize=(9, 4.5))
        plot_residual_scatter(ax_b, scatter_hba1c, scatter_hba1c_params,
                              xlabel="HbA1c (%)",
                              title="VAT vs HbA1c: Residual Classification")
        fig_b.tight_layout()
        save_panel(fig_b, "fig3b_scatter_vat_hba1c", output_dir)

    # Panels C/D: small-multiples forest.
    minimal_style()
    xlim = _shared_xlim(radar_bmi, radar_hba1c)

    GROUPS_BMI = ["VAT Above BMI-Expected",
                  "VAT BMI-Expected",
                  "VAT Below BMI-Expected"]
    GROUPS_HBA1C = ["VAT Above HbA1c-Expected",
                    "VAT HbA1c-Expected",
                    "VAT Below HbA1c-Expected"]

    if not radar_bmi.empty:
        fig_c = plot_discordance_forest_small_multiples(
            radar_bmi, groups=GROUPS_BMI,
            palette=config.DISCORDANCE_PALETTE,
            suptitle="Clinical Profile: VAT-BMI Discordance", xlim=xlim,
        )
        save_panel(fig_c, "fig3c_dotplot_vat_bmi", output_dir)

    if not radar_hba1c.empty:
        fig_d = plot_discordance_forest_small_multiples(
            radar_hba1c, groups=GROUPS_HBA1C,
            palette=config.DISCORDANCE_PALETTE,
            suptitle="Clinical Profile: VAT-HbA1c Discordance", xlim=xlim,
        )
        save_panel(fig_d, "fig3d_dotplot_vat_hba1c", output_dir)

    # Panel E: CGM effect-size dot matrix (curated 16-metric subset)
    from scripts.figures.fig5_cgm_discordance import plot_effect_matrix
    effects_df = load_viz_data("fig5a_cgm_effects", output_dir)
    if not effects_df.empty:
        minimal_style()
        # Narrower + shorter canvas now that we're displaying 13 rows instead of 29.
        fig_e, ax_e = plt.subplots(figsize=(8.5, 6.2))
        plot_effect_matrix(ax_e, effects_df, groups=FIG3E_IGLU_GROUPS)
        fig_e.tight_layout()
        save_panel(fig_e, "fig3e_cgm_effect_matrix", output_dir)

    # Re-apply pub_style for composed figure
    setup_style()

    # Compose per LAYOUTS["fig3"]: 3 rows × 2 cols, E spans bottom.
    compose(LAYOUTS["fig3"], output_dir=output_dir)

    print("Figure 3 complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    run(output_dir=args.output_dir)
