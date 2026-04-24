"""Shared style, palette, and plotting utilities for figure scripts.

Delegates to src/plotting for styling and saving. Adds figure-specific helpers.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config
from src.plotting import (
    pub_style as setup_style,
    save_fig as save_panel,
    save_composed_figure as save_figure,
    save_viz_data,
    label_panel,
)


# ── I/O helpers ──────────────────────────────────────────────────────────────

def load_viz_data(name: str, output_dir: str = "output") -> pd.DataFrame:
    """Load a viz_data CSV by name."""
    path = Path(output_dir) / "viz_data" / f"{name}.csv"
    if not path.exists():
        print(f"  WARNING: {path} not found")
        return pd.DataFrame()
    return pd.read_csv(path)


def load_panel_image(panels_dir: Path, name: str):
    """Load a pre-rendered panel PNG for composition."""
    import matplotlib.image as mpimg
    path = panels_dir / f"{name}.png"
    if path.exists():
        return mpimg.imread(str(path))
    print(f"    WARNING: {name}.png not found")
    return None


# ── Shared IR-surrogate histogram grid (Fig 1A + Fig S5) ─────────────────────

def plot_ir_histograms(axes, viz_data: pd.DataFrame, measures: list[str]) -> None:
    """Render publication-minimal IR surrogate histograms into ``axes``.

    Style choices:
      - No y-axis — density values aren't comparable across measures and the
        spine would only add visual noise. Shape is what matters.
      - Tails clipped to 0.5-99.5 percentile so shape dominates, not outliers.
      - x-label = "Variable (unit)" as the primary panel identifier
        (no title — it'd be redundant).
      - Dashed median line, "n = ..." annotation top-right.
      - Measures quantized at a coarse native step (see ``config.IR_BIN_STEP``)
        use aligned bins so each value fills a bar; others use uniform 30 bins.

    Parameters
    ----------
    axes : iterable of matplotlib Axes (one per measure; extras are hidden)
    viz_data : DataFrame with columns ``measure``, ``value`` (``label`` ignored —
        authoritative labels come from ``config.ir_label``)
    measures : ordered list of measure keys to render
    """
    from matplotlib.ticker import MaxNLocator

    from src.plotting import style_minimal_axis, MINIMAL_TEXT_COLOR

    for i, measure in enumerate(measures):
        if i >= len(axes):
            break
        ax = axes[i]
        vals = viz_data.loc[viz_data["measure"] == measure, "value"].dropna()
        if vals.empty:
            ax.set_visible(False)
            continue

        name = config.ir_label(measure).split(" (")[0]
        unit = config.IR_UNITS.get(measure, "")
        color = config.FOREST_IR_PALETTE.get(measure, "#4C72B0")

        lo, hi = float(vals.quantile(0.005)), float(vals.quantile(0.995))
        clipped = vals[(vals >= lo) & (vals <= hi)]

        if measure in config.IR_BIN_STEP:
            step = config.IR_BIN_STEP[measure]
            start = np.floor(lo / step) * step - step / 2
            stop = np.ceil(hi / step) * step + step
            bins = np.arange(start, stop, step)
        else:
            bins = 30

        ax.hist(
            clipped, bins=bins, density=True,
            color=color, alpha=0.85,
            edgecolor="white", linewidth=0.4,
        )

        ax.axvline(
            float(vals.median()), color=MINIMAL_TEXT_COLOR, linestyle="--",
            linewidth=0.8, alpha=0.55, zorder=5,
        )

        ax.text(
            0.97, 0.93, f"n = {len(vals):,}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=7.5, color=MINIMAL_TEXT_COLOR,
        )

        style_minimal_axis(ax, keep_spines=("bottom",))
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.set_yticks([])
        ax.set_ylabel("")

        xlabel = f"{name} ({unit})" if unit else name
        ax.set_xlabel(xlabel, fontsize=10, fontweight="bold",
                      color=MINIMAL_TEXT_COLOR, labelpad=4)

        ax.tick_params(axis="x", labelsize=8)
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))

    for j in range(len(measures), len(axes)):
        axes[j].set_visible(False)


# ── Shared heatmap ───────────────────────────────────────────────────────────

def plot_cgm_ir_heatmap(ax, corr_df: pd.DataFrame, *,
                        annotate_n: bool = True, annot_fontsize: int = 6,
                        show_cbar: bool = True, title: str = "",
                        cgm_order_list: list | None = None,
                        cgm_label_map: dict | None = None):
    """Shared CGM x IR correlation heatmap.

    Parameters
    ----------
    corr_df : DataFrame with columns cgm_metric, ir_measure, rho, n (optional)
    annotate_n : if True, show rho + N in cells; otherwise rho only
    annot_fontsize : annotation font size
    show_cbar : whether to show colorbar
    title : axes title
    cgm_order_list : optional ordering of CGM metrics; defaults to config.FIGURE2_CGM
    cgm_label_map : optional label map; defaults to config.FIGURE2_CGM_LABELS
    """
    pivot = corr_df.pivot(index="cgm_metric", columns="ir_measure", values="rho")

    cgm_order_ref = cgm_order_list or config.FIGURE2_CGM
    cgm_labels = cgm_label_map or config.FIGURE2_CGM_LABELS
    # Fall back to FEATURE_DISPLAY_NAMES for any missing labels
    all_labels = {**config.FEATURE_DISPLAY_NAMES, **cgm_labels}

    cgm_order = [c for c in cgm_order_ref if c in pivot.index]

    ir_order = [c for c in config.IR_MEASURES if c in pivot.columns]
    pivot = pivot.reindex(index=cgm_order, columns=ir_order)
    pivot = pivot.rename(index=all_labels, columns=config.IR_LABELS)

    if annotate_n and "n" in corr_df.columns:
        n_pivot = corr_df.pivot(index="cgm_metric", columns="ir_measure", values="n")
        n_pivot = n_pivot.reindex(index=cgm_order, columns=ir_order)
        n_pivot = n_pivot.rename(index=all_labels, columns=config.IR_LABELS)
        annot = pivot.copy().astype(str)
        for i in range(len(pivot)):
            for j in range(len(pivot.columns)):
                r = pivot.iloc[i, j]
                n = n_pivot.iloc[i, j]
                annot.iloc[i, j] = f"{r:.3f}\n({int(n):,})" if pd.notna(r) else ""
        fmt = ""
    else:
        annot = True
        fmt = ".2f"

    from src.plotting import minimal_heatmap, add_minimal_cbar

    mappable = minimal_heatmap(
        ax, pivot,
        vmin=-0.3, vmax=0.3, center=0,
        annot=annot, fmt=fmt,
        annot_fontsize=annot_fontsize,
        title=title or "CGM Metrics \u00d7 IR Measures (Spearman \u03c1)",
        xlabel="IR Measure", ylabel="CGM Metric",
        xtick_rotation=45, xtick_fontsize=8, ytick_fontsize=8,
        frame=True, frame_linewidth=1.0,
    )
    if show_cbar:
        add_minimal_cbar(ax.figure, mappable, ax,
                        label="Spearman \u03c1", shrink=0.7,
                        ticks=[-0.3, -0.15, 0, 0.15, 0.3])


