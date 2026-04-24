"""Shared CGM-discordance plotting library (no standalone main figure).

The three panels originally composed into a "Figure 5" are now distributed
across the paper:
  - ``plot_effect_matrix``    — Cohen's d dot matrix. Used by Fig 3E (curated
                                16-metric subset) via fig3_discordance.py.
  - ``plot_auc_top``          — top-discriminator AUC bars per contrast.
                                Used by Supplementary Figure S10A via
                                fig_supplementary.py.
  - ``plot_model_auc``        — variability-only vs variability+mean logistic
                                model AUC comparison. Used by Supplementary
                                Figure S10B via fig_supplementary.py.

The module's ``run()`` is intentionally a no-op kept for backward-compatible
invocation by ``run.py``. Reads from viz_data CSVs written by
``scripts/s09_cgm_discordance.py`` — no raw data access required.
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from src import config
from src.plotting import (MINIMAL_TEXT_COLOR, add_minimal_cbar,
                          minimal_hbars, minimal_style, style_minimal_axis)

from scripts.figures._style import (config as _cfg, label_panel,
                                    load_panel_image, load_viz_data,
                                    save_figure, save_panel, setup_style)


# ── Palettes / labels ───────────────────────────────────────────────────────

CONTRAST_ORDER = [
    "VAT Above BMI-Expected vs Expected",
    "VAT Below BMI-Expected vs Expected",
    "VAT Above HbA1c-Expected vs Expected",
    "VAT Below HbA1c-Expected vs Expected",
]

# Short tick label for each contrast
CONTRAST_SHORT = {
    "VAT Above BMI-Expected vs Expected":   "VAT Above BMI-Expected",
    "VAT Below BMI-Expected vs Expected":   "VAT Below BMI-Expected",
    "VAT Above HbA1c-Expected vs Expected": "VAT Above HbA1c-Expected",
    "VAT Below HbA1c-Expected vs Expected": "VAT Below HbA1c-Expected",
}

# Colour for each axis pair (matches paper palette: orange VAT-BMI, blue VAT-HbA1c)
AXIS_COLOR = {"VAT-BMI": "#D55E00", "VAT-HbA1c": "#0072B2"}

# Pretty labels for ALL 29 IGLU metrics. Extends config.FIGURE2_CGM_LABELS (10 curated)
# with concise names for the remaining 19 so the Figure 5A dot-matrix stays readable.
IGLU_ALL_LABELS: dict[str, str] = {
    **config.FIGURE2_CGM_LABELS,
    # Central Tendency
    "iglu_median": "Median Glucose",
    "iglu_sd": "SD",
    # Time-in-Range
    "iglu_in_range_63_140": "TIR (63\u2013140)",
    "iglu_above_180": "Time >180 mg/dL",
    "iglu_above_250": "Time >250 mg/dL",
    "iglu_below_70": "Time <70 mg/dL",
    "iglu_below_54": "Time <54 mg/dL",
    # HbA1c Estimates
    "iglu_ea1c": "eA1c",
    # Variability
    "iglu_gvp": "GVP",
    "iglu_mag": "MAG",
    "iglu_sd_roc": "SD of ROC",
    "iglu_sdw": "SDw",
    "iglu_sdb": "SDb",
    "iglu_sdbdm": "SDbdm",
    "iglu_sddm": "SDdm",
    "iglu_sdhhmm": "SDhhmm",
    "iglu_sdwsh": "SDwsh",
    "iglu_cv_measures_mean": "CV Measures (mean)",
    "iglu_cv_measures_sd": "CV Measures (SD)",
    # Risk Indices
    "iglu_adrr": "ADRR",
    "iglu_hypo_index": "Hypo Index",
    "iglu_hyper_index": "Hyper Index",
    "iglu_igc": "IGC",
    # Composite
    "iglu_grade": "GRADE",
    "iglu_grade_eugly": "GRADE Eugly",
    "iglu_grade_hyper": "GRADE Hyper",
    "iglu_grade_hypo": "GRADE Hypo",
    "iglu_j_index": "J-Index",
    "iglu_auc": "AUC (CGM)",
    "iglu_m_value": "M-Value",
}


def _iglu_label(col: str) -> str:
    return IGLU_ALL_LABELS.get(col, col.replace("iglu_", "").replace("_", " ").title())


# ── Panel A: effect-size dot matrix ─────────────────────────────────────────

def plot_effect_matrix(ax: plt.Axes, effects_df: pd.DataFrame,
                       groups: dict | None = None) -> None:
    """Dot-matrix of Cohen's d across IGLU metrics × 4 contrasts.

    - Rows grouped by ``groups`` (default ``config.IGLU_GROUPS``: central
      tendency / time-in-range / HbA1c estimate / variability / risk /
      composite). Figures that want a reduced/reorganized metric set pass
      a custom ``groups`` dict — e.g. Fig 3E uses a 16-metric subset with
      SD and CV regrouped under Variability.
    - Dot area ∝ |d|; colour = signed d (RdBu_r). Star overlay for q < 0.05
      from the per-axis Kruskal-Wallis.
    """
    groups = groups if groups is not None else config.IGLU_GROUPS
    # Row order: groups order, restricted to features present in effects_df.
    present = set(effects_df["feature"].unique())
    row_features: list[str] = []
    group_starts: list[tuple[str, int]] = []  # (group_name, first_row_index)
    for grp_name, cols in groups.items():
        group_cols = [c for c in cols if c in present]
        if not group_cols:
            continue
        group_starts.append((grp_name, len(row_features)))
        row_features.extend(group_cols)
    row_labels = [_iglu_label(f) for f in row_features]

    d_mat = (effects_df.pivot(index="feature", columns="contrast", values="cohens_d")
             .reindex(row_features, columns=CONTRAST_ORDER))
    q_mat = (effects_df.pivot(index="feature", columns="contrast", values="qvalue")
             .reindex(row_features, columns=CONTRAST_ORDER))

    # Symmetric colour scale at the 98th percentile of |d|
    vmax = float(np.nanpercentile(np.abs(d_mat.values), 98))
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 0.5
    cmap = plt.get_cmap("RdBu_r")
    norm = mpl.colors.Normalize(vmin=-vmax, vmax=vmax)

    for i, feat in enumerate(row_features):
        for j, contrast in enumerate(CONTRAST_ORDER):
            d = d_mat.iloc[i, j]
            q = q_mat.iloc[i, j]
            if pd.isna(d):
                continue
            size = 40 + 420 * min(abs(d), vmax) / vmax
            ax.scatter(j, i, s=size, color=cmap(norm(d)),
                       edgecolors="black", linewidths=0.4, zorder=3)
            if pd.notna(q) and q < 0.05:
                colour = "white" if abs(d) > 0.55 * vmax else MINIMAL_TEXT_COLOR
                ax.text(j, i, "*", ha="center", va="center",
                        fontsize=10, fontweight="bold", color=colour, zorder=4)

    # Soft horizontal separators between IGLU groups, plus a right-edge label
    for _, start in group_starts[1:]:
        ax.axhline(start - 0.5, color="#d0d0d0", linewidth=0.8, zorder=1)

    x_right = len(CONTRAST_ORDER) - 0.35
    for (grp_name, start), (_, next_start) in zip(
        group_starts, group_starts[1:] + [("", len(row_features))]
    ):
        mid = (start + next_start - 1) / 2
        ax.text(x_right, mid, grp_name, ha="left", va="center", fontsize=8,
                color=MINIMAL_TEXT_COLOR, style="italic", clip_on=False)

    ax.set_xticks(range(len(CONTRAST_ORDER)))
    ax.set_xticklabels([CONTRAST_SHORT[c] for c in CONTRAST_ORDER],
                       rotation=35, ha="right", fontsize=9,
                       color=MINIMAL_TEXT_COLOR)
    ax.set_yticks(range(len(row_features)))
    ax.set_yticklabels(row_labels, fontsize=8, color=MINIMAL_TEXT_COLOR)
    ax.set_xlim(-0.5, len(CONTRAST_ORDER) + 1.6)  # extra room for right-edge group labels
    ax.set_ylim(-0.5, len(row_features) - 0.5)
    ax.invert_yaxis()
    style_minimal_axis(ax, keep_spines=())
    ax.grid(True, which="major", axis="both", alpha=0.12, linewidth=0.4, zorder=0)
    ax.set_title("Effect size vs Expected (Cohen's d; * q<0.05)",
                 fontsize=11, fontweight="bold", color=MINIMAL_TEXT_COLOR, pad=8)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    add_minimal_cbar(ax.figure, sm, ax, label="Cohen's d", shrink=0.5, pad=0.02,
                     ticks=[-round(vmax, 1), 0, round(vmax, 1)])


# ── Panel B: top-discriminator AUC per contrast ─────────────────────────────

def plot_auc_top(ax: plt.Axes, auc_df: pd.DataFrame, *,
                 top_n: int = 6) -> None:
    """Top-N AUC per contrast, stacked in one panel with a shared x-axis.

    Dot = AUC, whisker = 95% bootstrap CI, grouped by contrast. Colour encodes
    axis (orange VAT-BMI, blue VAT-HbA1c). Dashed reference line at AUC=0.5.
    """
    auc_df = auc_df.copy()
    auc_df["abs_delta"] = (auc_df["auc"] - 0.5).abs()

    # Pick top_n per contrast by |AUC - 0.5|
    rows: list[pd.Series] = []
    for contrast in CONTRAST_ORDER:
        sub = auc_df[auc_df["contrast"] == contrast]
        rows.append(sub.nlargest(top_n, "abs_delta"))
    picked = pd.concat(rows, ignore_index=True)

    # Y position: contrast block + within-block order (highest |delta| at top)
    y_positions: list[float] = []
    y_labels: list[str] = []
    y_colors: list[str] = []
    y_bounds: list[tuple[float, float]] = []
    block_centres: dict[str, float] = {}

    y = 0.0
    for contrast in CONTRAST_ORDER:
        sub = (picked[picked["contrast"] == contrast]
               .sort_values("abs_delta", ascending=True))
        if sub.empty:
            continue
        block_start = y
        axis_name = sub["axis"].iloc[0]
        colour = AXIS_COLOR.get(axis_name, "#444444")
        for _, row in sub.iterrows():
            y_positions.append(y)
            y_labels.append(_iglu_label(row["feature"]))
            y_colors.append(colour)
            y_bounds.append((row["ci_low"], row["ci_high"]))
            y += 1.0
        block_centres[contrast] = (block_start + y - 1) / 2
        y += 0.8  # spacer between contrast blocks

    picked_sorted = pd.concat(
        [(picked[picked["contrast"] == c]
          .sort_values("abs_delta", ascending=True))
         for c in CONTRAST_ORDER if (picked["contrast"] == c).any()],
        ignore_index=True,
    )

    style_minimal_axis(ax, keep_spines=("left", "bottom"))
    ax.axvline(0.5, color="#999999", linestyle="--", linewidth=0.8, zorder=1)

    for y_pos, (lo, hi), col, auc in zip(y_positions, y_bounds, y_colors, picked_sorted["auc"]):
        ax.plot([lo, hi], [y_pos, y_pos], color=col, linewidth=1.6, zorder=2)
        ax.scatter([auc], [y_pos], s=45, color=col,
                   edgecolor="black", linewidths=0.5, zorder=3)

    # Annotate each point with its AUC value just to the right of the CI whisker
    x_max_data = picked_sorted[["auc", "ci_high"]].max().max()
    annot_x_offset = 0.012
    for y_pos, auc, (lo, hi) in zip(y_positions, picked_sorted["auc"], y_bounds):
        ax.text(hi + annot_x_offset, y_pos, f"{auc:.2f}",
                ha="left", va="center", fontsize=8, color=MINIMAL_TEXT_COLOR)

    # Right-side block annotations (contrast names at block centres)
    for contrast, y_mid in block_centres.items():
        axis_name = picked.loc[picked["contrast"] == contrast, "axis"].iloc[0]
        colour = AXIS_COLOR.get(axis_name, "#444444")
        ax.text(1.02, y_mid, CONTRAST_SHORT[contrast],
                transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=9, fontweight="bold", color=colour)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=8, color=MINIMAL_TEXT_COLOR)
    ax.set_xlabel("AUC (95% bootstrap CI)", fontsize=10,
                  color=MINIMAL_TEXT_COLOR, labelpad=4)
    ax.set_xlim(min(0.35, picked_sorted["ci_low"].min() - 0.02),
                max(0.70, x_max_data + 0.06))
    ax.set_ylim(-0.8, max(y_positions) + 0.8)
    ax.invert_yaxis()
    ax.set_title(f"Top {top_n} CGM metric discriminators per contrast",
                 fontsize=11, fontweight="bold", color=MINIMAL_TEXT_COLOR, pad=8)


# ── Panel C: logistic model AUC (variability only vs + mean) ────────────────

def plot_model_auc(ax: plt.Axes, model_df: pd.DataFrame) -> None:
    """Model-AUC paired comparison per contrast.

    Two horizontal bars per contrast: variability-only (darker) and variability
    + iglu_mean (lighter). Whiskers show bootstrap 95% CI on OOF probabilities.
    Highlights the two discordant-high contrasts of interest (VAT-BMI
    VAT Above BMI-Expected, VAT Above HbA1c-Expected) plus the matching low
    contrasts.
    """
    style_minimal_axis(ax, keep_spines=("left", "bottom"))
    ax.axvline(0.5, color="#999999", linestyle="--", linewidth=0.8, zorder=1)

    model_df = (model_df.set_index("contrast")
                .reindex([c for c in CONTRAST_ORDER if c in model_df["contrast"].values])
                .reset_index())
    if model_df.empty:
        ax.text(0.5, 0.5, "No model data", ha="center", va="center",
                transform=ax.transAxes)
        return

    n_contrasts = len(model_df)
    block_height = 1.0
    bar_height = 0.38
    y_centres = np.arange(n_contrasts) * 1.4  # extra space between blocks

    for i, (_, row) in enumerate(model_df.iterrows()):
        axis_name = row["axis"]
        base_color = AXIS_COLOR.get(axis_name, "#444444")
        light = mpl.colors.to_rgba(base_color, alpha=0.45)

        y0 = y_centres[i]
        # Variability + mean (top bar, lighter)
        ax.barh(y0 - 0.22, row["model_b_auc"], height=bar_height, left=0,
                color=light, edgecolor="black", linewidth=0.7, zorder=2,
                label="Variability + mean" if i == 0 else None)
        ax.plot([row["model_b_ci_low"], row["model_b_ci_high"]],
                [y0 - 0.22, y0 - 0.22], color="black", linewidth=1.0, zorder=3)
        ax.text(row["model_b_auc"] + 0.005, y0 - 0.22,
                f"{row['model_b_auc']:.2f}", ha="left", va="center", fontsize=8,
                color=MINIMAL_TEXT_COLOR)

        # Variability only (bottom bar, darker)
        ax.barh(y0 + 0.22, row["model_a_auc"], height=bar_height, left=0,
                color=base_color, edgecolor="black", linewidth=0.7, zorder=2,
                label="Variability only" if i == 0 else None)
        ax.plot([row["model_a_ci_low"], row["model_a_ci_high"]],
                [y0 + 0.22, y0 + 0.22], color="black", linewidth=1.0, zorder=3)
        ax.text(row["model_a_auc"] + 0.005, y0 + 0.22,
                f"{row['model_a_auc']:.2f}", ha="left", va="center", fontsize=8,
                color=MINIMAL_TEXT_COLOR)

    block_labels = [
        f"{CONTRAST_SHORT[c]}\n(N+={int(n_pos):,}, N-={int(n_neg):,})"
        for c, n_pos, n_neg in zip(model_df["contrast"],
                                   model_df["n_pos"], model_df["n_neg"])
    ]
    ax.set_yticks(y_centres)
    ax.set_yticklabels(block_labels, fontsize=8.5, color=MINIMAL_TEXT_COLOR)
    ax.invert_yaxis()

    xmax = float(model_df[["model_a_ci_high", "model_b_ci_high"]].max().max())
    ax.set_xlim(min(0.35, float(model_df[["model_a_ci_low", "model_b_ci_low"]].min().min()) - 0.02),
                max(0.75, xmax + 0.08))
    ax.set_xlabel("AUC (5-fold CV, 95% bootstrap CI)", fontsize=10,
                  color=MINIMAL_TEXT_COLOR, labelpad=4)
    ax.set_title("CGM beyond mean glycemia: variability alone vs +mean",
                 fontsize=11, fontweight="bold", color=MINIMAL_TEXT_COLOR, pad=8)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)


# ── Compose ──────────────────────────────────────────────────────────────────

def run(output_dir: str = "output") -> None:
    """Figure 5 eliminated as a main figure per Notes16_04.

    Panel A moved to Figure 3E; panels B+C moved to Supplementary S10.
    This function now only renders individual panels for import by other scripts.
    """
    print("  Figure 5 eliminated \u2014 panels moved to Fig 3E and Supp S10.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    run(output_dir=args.output_dir)
