"""Shared plotting utilities with viz data separation."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config


def pub_style():
    """Set publication-quality plot style."""
    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": config.PUB_DPI,
        "figure.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": config.PUB_FONT_FALLBACK,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _mark_demo(fig, output_dir):
    if (Path(output_dir) / "SYNTHETIC_ONLY").is_file():
        fig.text(0.5, -0.02, "SYNTHETIC TEST DATA  /  NO STUDY ESTIMATES",
                 ha="center", va="top", fontsize=10, color="#8a3041")


def save_fig(fig: plt.Figure, name: str, output_dir: str = "output"):
    """Save figure as both PDF and PNG to output/panels/."""
    panels_dir = Path(output_dir) / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    _mark_demo(fig, output_dir)
    fig.savefig(panels_dir / f"{name}.pdf", bbox_inches="tight", dpi=config.PUB_DPI)
    fig.savefig(panels_dir / f"{name}.png", bbox_inches="tight", dpi=config.PUB_DPI)
    plt.close(fig)
    print(f"  Saved panel: {name}.pdf/.png")


def save_viz_data(df: pd.DataFrame, name: str, output_dir: str = "output"):
    """Save underlying figure data as CSV to output/viz_data/."""
    viz_dir = Path(output_dir) / "viz_data"
    viz_dir.mkdir(parents=True, exist_ok=True)
    path = viz_dir / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"  Saved viz data: {name}.csv ({len(df)} rows)")


def _write_result_csv(df, path):
    if (path.parent.parent / "SYNTHETIC_ONLY").is_file():
        df = df.assign(synthetic_test_data=True)
    df.to_csv(path, index=False)


def save_table(df: pd.DataFrame, name: str, output_dir: str = "output"):
    """Save table as CSV to output/tables/."""
    tables_dir = Path(output_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    path = tables_dir / f"{name}.csv"
    _write_result_csv(df, path)
    print(f"  Saved table: {name}.csv ({len(df)} rows)")


def save_supplementary(df: pd.DataFrame, name: str, output_dir: str = "output"):
    """Save supplementary table as CSV."""
    supp_dir = Path(output_dir) / "supplementary"
    supp_dir.mkdir(parents=True, exist_ok=True)
    path = supp_dir / f"{name}.csv"
    _write_result_csv(df, path)
    print(f"  Saved supplementary: {name}.csv ({len(df)} rows)")


def save_composed_figure(fig: plt.Figure, name: str, output_dir: str = "output"):
    """Save composed multi-panel figure as PDF+PNG to output/figures/."""
    figures_dir = Path(output_dir) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    _mark_demo(fig, output_dir)
    fig.savefig(figures_dir / f"{name}.pdf", bbox_inches="tight", dpi=config.PUB_DPI)
    fig.savefig(figures_dir / f"{name}.png", bbox_inches="tight", dpi=config.PUB_DPI)
    plt.close(fig)
    print(f"  Saved figure: {name}.pdf/.png")


def label_panel(ax: plt.Axes, label: str, x: float = -0.12, y: float = 1.05,
                fontsize: int = 16):
    """Add bold panel label (A, B, C, ...) to an axes."""
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=fontsize, fontweight="bold", va="top")


def ensure_output_dirs(output_dir: str = "output"):
    """Create all output subdirectories."""
    base = Path(output_dir)
    for sub in ["data", "figures", "panels", "tables", "viz_data", "supplementary"]:
        (base / sub).mkdir(parents=True, exist_ok=True)


# ── Minimal publication style (Fordham-inspired) ────────────────────────────
#
# A clean, journal-friendly aesthetic with no gridlines, soft dark-grey text
# (#525252), and outlined bars. Use these helpers when you want to escape
# the seaborn whitegrid look that pub_style() applies.
#
# Typical usage:
#     minimal_style()                              # once, at top of script
#     fig, axes = minimal_small_multiples(...)     # for grouped-bar grids
#     # OR
#     fig, ax = plt.subplots()
#     minimal_grouped_bars(ax, categories, group_data, ...)

MINIMAL_TEXT_COLOR = "#525252"


def minimal_style():
    """Apply Fordham-inspired minimal publication style globally.

    Differs from pub_style() in three ways:
      1. No seaborn whitegrid theme — plain matplotlib defaults.
      2. No gridlines.
      3. Soft dark-grey text/spines (#525252) instead of pure black.

    Call once at the top of a figure script; can coexist with later per-axes
    customization.
    """
    import matplotlib as mpl
    mpl.rcdefaults()
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": config.PUB_DPI,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": config.PUB_FONT_FALLBACK,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MINIMAL_TEXT_COLOR,
        "axes.linewidth": 0.8,
        "axes.labelcolor": MINIMAL_TEXT_COLOR,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": MINIMAL_TEXT_COLOR,
        "axes.grid": False,
        "text.color": MINIMAL_TEXT_COLOR,
        "xtick.color": MINIMAL_TEXT_COLOR,
        "ytick.color": MINIMAL_TEXT_COLOR,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 9,
    })


def style_minimal_axis(ax, *, keep_spines=("left", "bottom"), grid=False,
                       text_color: str = MINIMAL_TEXT_COLOR):
    """Apply minimal styling to a single axes (use when minimal_style() is too global).

    Parameters
    ----------
    ax : matplotlib Axes
    keep_spines : tuple of spine names to keep visible (others hidden)
    grid : whether to show gridlines
    text_color : color for spines, ticks, and labels
    """
    for side, spine in ax.spines.items():
        if side in keep_spines:
            spine.set_visible(True)
            spine.set_edgecolor(text_color)
            spine.set_linewidth(0.8)
        else:
            spine.set_visible(False)
    ax.tick_params(axis="both", colors=text_color, direction="out")
    ax.xaxis.label.set_color(text_color)
    ax.yaxis.label.set_color(text_color)
    if ax.get_title():
        ax.title.set_color(text_color)
    ax.grid(grid)


def add_value_labels(ax, bars, *, fmt: str = "{:.2f}", offset: float = 0.01,
                     fontsize: int = 8, color: str | None = None,
                     above: bool = True, orientation: str = "vertical"):
    """Annotate bar heights/widths with their values.

    Parameters
    ----------
    ax : matplotlib Axes
    bars : a BarContainer or iterable of Rectangles (e.g., result of ax.bar())
    fmt : Python format string for the value (e.g., "{:.2f}", "{:,.0f}")
    offset : fraction of axis range to offset the label from the bar end
    fontsize : label font size
    color : label color (defaults to MINIMAL_TEXT_COLOR)
    above : if True, place labels above the bar end; if False, just inside
    orientation : "vertical" (bars rise from baseline) or "horizontal"
    """
    color = color or MINIMAL_TEXT_COLOR
    if orientation == "vertical":
        y_min, y_max = ax.get_ylim()
        pad = (y_max - y_min) * offset
        for b in bars:
            h = b.get_height()
            x = b.get_x() + b.get_width() / 2
            y = h + pad if above and h >= 0 else h - pad
            va = "bottom" if (above and h >= 0) else "top"
            ax.text(x, y, fmt.format(h), ha="center", va=va,
                    fontsize=fontsize, color=color, clip_on=False)
    else:  # horizontal
        x_min, x_max = ax.get_xlim()
        pad = (x_max - x_min) * offset
        for b in bars:
            w = b.get_width()
            y = b.get_y() + b.get_height() / 2
            x = w + pad if above and w >= 0 else w - pad
            ha = "left" if (above and w >= 0) else "right"
            ax.text(x, y, fmt.format(w), ha=ha, va="center",
                    fontsize=fontsize, color=color, clip_on=False)


def minimal_grouped_bars(ax, categories: list, group_data: dict, *,
                         palette: dict | None = None,
                         group_ns: dict | None = None,
                         edgecolor: str = "black", linewidth: float = 1.0,
                         bar_alpha: float = 0.95,
                         annotate: bool = False, annotate_fmt: str = "{:.2f}",
                         annotate_fontsize: int = 8,
                         xlabel: str | None = None, ylabel: str | None = None,
                         title: str | None = None,
                         rotate_x: float = 0, legend: bool = True,
                         legend_loc: str = "best",
                         orientation: str = "vertical"):
    """Draw a single-axis grouped bar plot in Fordham-minimal style.

    Parameters
    ----------
    ax : matplotlib Axes
    categories : list of category labels (length = K); placed on x-axis for
                 vertical orientation, y-axis for horizontal
    group_data : {group_name: list_of_values}  (each list has length K)
    palette : {group_name: color}
    group_ns : optional {group_name: N} — appended to legend as "(N=...)"
    edgecolor, linewidth : bar outline (Fordham signature)
    bar_alpha : fill alpha
    annotate : if True, add value labels at bar ends
    annotate_fmt : format string for value labels
    rotate_x : x-tick label rotation (vertical orientation only)
    orientation : "vertical" (default) or "horizontal"
    """
    style_minimal_axis(ax, keep_spines=("left", "bottom"))

    groups = list(group_data.keys())
    n_groups = len(groups)
    if n_groups == 0:
        return

    K = len(categories)
    pos = np.arange(K)
    width = 0.8 / n_groups

    all_bars = []
    for i, g in enumerate(groups):
        color = (palette or {}).get(g, "#999999")
        n = (group_ns or {}).get(g)
        label = f"{g} (N={n:,})" if n is not None else g
        offset = i * width - 0.4 + width / 2
        if orientation == "horizontal":
            bars = ax.barh(pos + offset, group_data[g], width,
                           label=label, color=color, alpha=bar_alpha,
                           edgecolor=edgecolor, linewidth=linewidth)
        else:
            bars = ax.bar(pos + offset, group_data[g], width,
                          label=label, color=color, alpha=bar_alpha,
                          edgecolor=edgecolor, linewidth=linewidth)
        all_bars.append(bars)
        if annotate:
            add_value_labels(ax, bars, fmt=annotate_fmt,
                             fontsize=annotate_fontsize, above=True,
                             orientation=orientation)

    if orientation == "horizontal":
        ax.set_yticks(pos)
        ax.set_yticklabels(categories)
    else:
        ax.set_xticks(pos)
        if rotate_x:
            ax.set_xticklabels(categories, rotation=rotate_x,
                               ha="right" if rotate_x else "center")
        else:
            ax.set_xticklabels(categories)

    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if legend and n_groups > 1:
        ax.legend(loc=legend_loc)


def minimal_hbars(ax, labels: list, values, *,
                  colors: list | None = None,
                  color: str = "#4C72B0",
                  edgecolor: str = "black", linewidth: float = 0.8,
                  bar_alpha: float = 0.95, bar_height: float = 0.7,
                  annotate: bool = True, annotate_fmt: str = "{:.2f}",
                  annotate_fontsize: int = 8,
                  annotate_offset: float = 0.01,
                  show_zero_line: bool = True, zero_color: str = "#999999",
                  xlabel: str | None = None, ylabel: str | None = None,
                  title: str | None = None, pad_frac: float = 0.15):
    """Draw a single-group horizontal bar chart in Fordham-minimal style.

    Parameters
    ----------
    ax : matplotlib Axes
    labels : y-axis labels (length = K), bottom-to-top ordering
    values : bar lengths (length = K)
    colors : optional per-bar color list; overrides `color` if provided
    color : single color used when `colors` is None
    edgecolor, linewidth : bar outline (Fordham signature)
    bar_alpha : fill alpha
    bar_height : matplotlib barh `height` (default 0.7 for soft gaps)
    annotate : if True, label values at bar ends
    annotate_fmt : format string for labels
    annotate_offset : fraction of x-axis range between each bar end and its
                      value label (default 0.01 ≈ 1% of axis range). Raise
                      this when very short bars would otherwise crowd the
                      long y-axis tick labels to the left of the spine.
    show_zero_line : draw a thin vertical line at x=0
    pad_frac : fraction of data range reserved to the right for annotations

    Returns
    -------
    BarContainer : the rectangles drawn
    """
    style_minimal_axis(ax, keep_spines=("left", "bottom"))

    y = np.arange(len(labels))
    vals_arr = np.asarray(values, dtype=float)
    if colors is None:
        colors = [color] * len(labels)

    bars = ax.barh(y, vals_arr, color=colors, alpha=bar_alpha,
                   edgecolor=edgecolor, linewidth=linewidth,
                   height=bar_height)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)

    if show_zero_line:
        ax.axvline(0, color=zero_color, linewidth=0.5, zorder=0)

    # Pad x-limits so annotations don't clip
    if np.any(~np.isnan(vals_arr)):
        vmin = min(0.0, float(np.nanmin(vals_arr)))
        vmax = max(0.0, float(np.nanmax(vals_arr)))
        span = vmax - vmin
        pad = span * pad_frac if span > 0 else max(abs(vmax) * 0.2, 1.0)
        ax.set_xlim(vmin, vmax + pad)

    if annotate:
        add_value_labels(ax, bars, fmt=annotate_fmt,
                         fontsize=annotate_fontsize, above=True,
                         offset=annotate_offset,
                         orientation="horizontal")

    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)

    return bars


def minimal_small_multiples(features: list, viz_df: pd.DataFrame, groups: list, *,
                            value_col_suffix: str = "_mean",
                            n_col_suffix: str = "_n",
                            palette: dict | None = None,
                            label_map: dict | None = None,
                            ncols: int = 4, panel_size: tuple = (2.4, 2.2),
                            suptitle: str | None = None,
                            suptitle_fontsize: int = 13,
                            edgecolor: str = "black", linewidth: float = 1.0,
                            bar_alpha: float = 0.95,
                            annotate: bool = True, annotate_fmt: str = "{:.2f}",
                            annotate_fontsize: int = 7,
                            tile_title_fontsize: int = 9,
                            tile_xtick_fontsize: int = 7,
                            tile_ytick_fontsize: int = 7,
                            shared_legend: bool = True,
                            legend_ncol: int | None = None):
    """Grid of small bar plots — one subplot per feature, len(groups) bars per subplot.

    Each subplot gets its own y-axis scale, so features with vastly different
    magnitudes can be compared without one drowning out the others.

    Parameters
    ----------
    features : list of feature column-name stems present in `viz_df`
    viz_df : DataFrame with rows indexed by feature and columns
             "{group}{value_col_suffix}" + optionally "{group}{n_col_suffix}"
             (matches the layout written by s07_discordance.compare_groups)
    groups : list of group names; their column suffixes must be present in viz_df
    value_col_suffix, n_col_suffix : suffixes to assemble column names
    palette : {group_name: color}
    label_map : {feature_name: pretty_label}
    ncols : columns in the grid (rows derived from len(features))
    panel_size : (width_in, height_in) per tile
    suptitle : optional figure-level title
    annotate, annotate_fmt : value labels above each bar
    shared_legend : single legend at top of figure (True) or per-tile (False)
    legend_ncol : columns in the shared legend (defaults to len(groups))

    Returns
    -------
    (fig, axes_array)
    """
    palette = palette or {}
    label_map = label_map or {}

    # Resolve N per group (from the first feature row that has the columns)
    group_ns: dict = {}
    for g in groups:
        n_col = f"{g}{n_col_suffix}"
        if n_col in viz_df.columns:
            non_na = viz_df[n_col].dropna()
            if len(non_na) > 0:
                group_ns[g] = int(non_na.iloc[0])

    n_panels = len(features)
    if n_panels == 0:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.text(0.5, 0.5, "No features", ha="center", va="center",
                transform=ax.transAxes)
        return fig, np.array([ax])

    nrows = (n_panels + ncols - 1) // ncols
    fig_w = ncols * panel_size[0]
    fig_h = nrows * panel_size[1] + (1.0 if shared_legend else 0)
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h),
                             squeeze=False)

    # Index viz_df by feature for easy lookup
    if "feature" in viz_df.columns:
        viz_indexed = viz_df.set_index("feature")
    else:
        viz_indexed = viz_df

    for idx, feat in enumerate(features):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        if feat not in viz_indexed.index:
            ax.text(0.5, 0.5, f"{feat}: no data",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=8, color=MINIMAL_TEXT_COLOR)
            ax.set_axis_off()
            continue
        row = viz_indexed.loc[feat]
        values = [row.get(f"{g}{value_col_suffix}", np.nan) for g in groups]

        style_minimal_axis(ax, keep_spines=("left", "bottom"))
        x = np.arange(len(groups))
        colors = [palette.get(g, "#999999") for g in groups]
        bars = ax.bar(x, values, color=colors, alpha=bar_alpha,
                      edgecolor=edgecolor, linewidth=linewidth, width=0.7)

        ax.set_xticks(x)
        ax.set_xticklabels([""] * len(groups))  # legend carries group names
        ax.tick_params(axis="x", length=0, labelsize=tile_xtick_fontsize)
        ax.tick_params(axis="y", labelsize=tile_ytick_fontsize)

        # Pad y-limits so annotations don't clip
        if any(pd.notna(v) for v in values):
            vmin = min(0, np.nanmin(values))
            vmax = np.nanmax(values)
            pad = (vmax - vmin) * 0.18 if vmax > vmin else max(abs(vmax) * 0.2, 1)
            ax.set_ylim(vmin, vmax + pad)

        if annotate:
            add_value_labels(ax, bars, fmt=annotate_fmt,
                             fontsize=annotate_fontsize, above=True)

        ax.set_title(label_map.get(feat, feat),
                     fontsize=tile_title_fontsize, pad=4)

    # Hide unused tiles
    for j in range(n_panels, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r, c].set_axis_off()

    if shared_legend:
        from matplotlib.patches import Patch
        handles = [
            Patch(facecolor=palette.get(g, "#999999"), edgecolor=edgecolor,
                  linewidth=linewidth, alpha=bar_alpha,
                  label=f"{g} (N={group_ns[g]:,})" if g in group_ns else g)
            for g in groups
        ]
        fig.legend(handles=handles, loc="upper center",
                   ncol=legend_ncol or len(groups),
                   bbox_to_anchor=(0.5, 1.0), frameon=False,
                   fontsize=10)

    if suptitle:
        fig.suptitle(suptitle, fontsize=suptitle_fontsize,
                     fontweight="bold", color=MINIMAL_TEXT_COLOR,
                     y=1.04 if shared_legend else 1.01)

    fig.tight_layout(rect=(0, 0, 1, 0.96 if shared_legend else 1.0))
    return fig, axes


# ── Minimal heatmap helpers (Fordham-inspired) ───────────────────────────────
#
# Use these for publication-quality correlation heatmaps. They differ from
# raw sns.heatmap by:
#   - Soft grey cell borders (matches MINIMAL_TEXT_COLOR) instead of white
#   - Slight alpha for softer fill
#   - Bold outer Rectangle frame for visual containment (Fordham signature)
#   - Internal cbar disabled by default — use add_minimal_cbar for cleaner
#     external colorbars (or keep cbar=True for a one-call solution)
#   - Annotations rendered in soft text color, not pure black
#
# Pair with minimal_style() at script start.

MINIMAL_HEATMAP_LINECOLOR = MINIMAL_TEXT_COLOR


def minimal_diverging_cmap():
    """Soft diverging colormap suitable for centered correlation data.

    Defaults to seaborn's `vlag` (publication-friendly red-grey-blue). Use
    in place of `RdBu_r` for a less saturated look.
    """
    return sns.color_palette("vlag", as_cmap=True)


def add_minimal_cbar(fig, mappable, ax, *, label: str | None = None,
                     shrink: float = 0.6, pad: float = 0.02,
                     fontsize: int = 8, ticks=None,
                     orientation: str = "vertical"):
    """Attach a clean external colorbar to a heatmap.

    Thinner, less prominent than seaborn's default — matches minimal aesthetic.
    """
    cbar = fig.colorbar(mappable, ax=ax, shrink=shrink, pad=pad,
                        orientation=orientation)
    cbar.outline.set_linewidth(0.5)
    cbar.outline.set_edgecolor(MINIMAL_TEXT_COLOR)
    cbar.ax.tick_params(labelsize=fontsize, color=MINIMAL_TEXT_COLOR,
                        length=2, width=0.5)
    for t in cbar.ax.get_yticklabels() + cbar.ax.get_xticklabels():
        t.set_color(MINIMAL_TEXT_COLOR)
    if ticks is not None:
        cbar.set_ticks(ticks)
    if label:
        cbar.set_label(label, fontsize=fontsize + 1,
                       color=MINIMAL_TEXT_COLOR)
    return cbar


def minimal_heatmap(ax, matrix, *,
                    cmap=None, vmin=None, vmax=None, center=None,
                    annot=None, fmt: str = ".2f",
                    linewidths: float = 0.4, linecolor: str | None = None,
                    alpha: float = 0.92,
                    annot_fontsize: int = 7, annot_color: str | None = None,
                    cbar: bool = False, cbar_kws: dict | None = None,
                    mask=None, square: bool = False,
                    frame: bool = True, frame_linewidth: float = 1.2,
                    frame_color: str = "black",
                    xtick_rotation: float = 45, ytick_rotation: float = 0,
                    xtick_fontsize: int = 8, ytick_fontsize: int = 8,
                    title: str | None = None,
                    xlabel: str | None = None, ylabel: str | None = None):
    """Draw a publication-quality heatmap in Fordham-inspired minimal style.

    Parameters
    ----------
    ax : matplotlib Axes
    matrix : 2D array or DataFrame; if DataFrame, index/columns become tick labels
    cmap : colormap (default: minimal_diverging_cmap() — soft vlag)
    vmin, vmax, center : passed through to sns.heatmap
    annot : True for default float annotation, or a 2D array of strings (use fmt="")
    fmt : format string ("" when annot is a 2D string array, e.g. "0.42\\n(N=731)")
    linewidths, linecolor : cell border thickness and color (default: soft grey)
    alpha : fill alpha for slight softening (Fordham signature)
    cbar : if True, attach default seaborn cbar; usually False — call
           add_minimal_cbar afterwards for a cleaner external colorbar
    mask : boolean array same shape as matrix; True cells are not drawn
    square : enforce square cells
    frame : draw heavy outer Rectangle around the matrix (Fordham frame)
    title, xlabel, ylabel : optional labels (rendered in soft text color)

    Returns
    -------
    The QuadMesh mappable, suitable for passing to add_minimal_cbar.
    """
    if cmap is None:
        cmap = minimal_diverging_cmap()
    if linecolor is None:
        linecolor = MINIMAL_HEATMAP_LINECOLOR
    if annot_color is None:
        annot_color = MINIMAL_TEXT_COLOR

    annot_kws = {"fontsize": annot_fontsize, "color": annot_color}
    cbar_kws = cbar_kws or {}

    sns.heatmap(
        matrix, ax=ax,
        cmap=cmap, vmin=vmin, vmax=vmax, center=center,
        annot=annot, fmt=fmt,
        linewidths=linewidths, linecolor=linecolor,
        cbar=cbar, cbar_kws=cbar_kws,
        mask=mask, square=square,
        annot_kws=annot_kws,
        alpha=alpha,
    )

    # Soft tick label styling
    ax.tick_params(axis="x", labelsize=xtick_fontsize,
                   colors=MINIMAL_TEXT_COLOR, length=0)
    ax.tick_params(axis="y", labelsize=ytick_fontsize,
                   colors=MINIMAL_TEXT_COLOR, length=0)
    if xtick_rotation:
        plt.setp(ax.get_xticklabels(), rotation=xtick_rotation,
                 ha="right", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=ytick_rotation, va="center")

    # Hide native spines (frame is drawn separately if requested)
    for spine in ax.spines.values():
        spine.set_visible(False)

    if frame:
        from matplotlib.patches import Rectangle
        if hasattr(matrix, "shape"):
            nrows, ncols = matrix.shape
        else:
            nrows = len(matrix)
            ncols = len(matrix[0]) if nrows else 0
        rect = Rectangle((0, 0), ncols, nrows, fill=False,
                         edgecolor=frame_color, linewidth=frame_linewidth,
                         zorder=10, clip_on=False)
        ax.add_patch(rect)

    if title:
        ax.set_title(title, fontsize=11, fontweight="bold",
                     color=MINIMAL_TEXT_COLOR, pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=MINIMAL_TEXT_COLOR)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=MINIMAL_TEXT_COLOR)

    return ax.collections[0] if ax.collections else None


# ── Minimal scatter plot ─────────────────────────────────────────────────────
#
# Publication-quality scatter in the same Fordham-minimal idiom as the bar,
# heatmap, and histogram helpers. Use for:
#   - prediction plots (observed vs predicted; `identity_line=True`)
#   - effect-size replication (ρ vs ρ across cohorts; add `crosshair=True`)
#
# Auto-selects marker size/alpha/edge color based on N so the same call works
# for sparse and dense scatters. Override any kwarg to taste.

_SCATTER_AUTOSIZE = [
    # (n_max, size, alpha, edgecolor, rasterize)
    (300,       22, 0.75, "white",  False),
    (2_000,     14, 0.55, "none",   False),
    (float("inf"),  6, 0.25, "none",  True),
]


def minimal_scatter(ax, x, y, *,
                    color: str = "#4C72B0",
                    alpha: float | None = None,
                    size: float | None = None,
                    edgecolor: str | None = None,
                    edge_linewidth: float = 0.35,
                    rasterized: bool | None = None,
                    identity_line: bool = False,
                    identity_color: str = "#BBBBBB",
                    identity_linewidth: float = 0.9,
                    identity_linestyle: str = "--",
                    crosshair: bool = False,
                    crosshair_color: str = "#DCDCDC",
                    crosshair_linewidth: float = 0.6,
                    xlabel: str | None = None, ylabel: str | None = None,
                    axis_label_fontsize: int = 10,
                    xlim: tuple | None = None, ylim: tuple | None = None,
                    n_ticks: int = 5,
                    stat_text: str | None = None,
                    stat_loc: str = "upper left",
                    stat_fontsize: int = 8,
                    stat_bbox: bool = True,
                    title: str | None = None,
                    title_fontsize: int = 10,
                    equal_aspect: bool = False):
    """Draw a publication-quality scatter in Fordham-minimal style.

    Auto-tunes marker size / alpha / edges / rasterization based on point count
    so the same call gives sensible output for sparse effect-size plots
    (larger, white-edged dots) and dense prediction clouds (tiny rasterized
    dots). Any auto value can be overridden explicitly.

    Parameters
    ----------
    ax : matplotlib Axes
    x, y : 1-D arrays of data
    color : dot color (single color — use plt.scatter directly for per-point)
    alpha, size, edgecolor, rasterized : auto by N if None (see table above)
    identity_line : if True, draw a soft-grey dashed y=x line (via ax.axline,
        so it spans the full current axis bounds)
    crosshair : if True, draw faint thin lines at x=0 and y=0 (for effect-size
        replication plots where signed agreement matters)
    stat_text : optional multi-line string (use ``\\n``) drawn in a corner
        with a subtle white bbox so it reads over dots
    stat_loc : one of 'upper left', 'upper right', 'lower left', 'lower right'
    equal_aspect : force a square box and equal x/y limits — standard for
        prediction and replication plots, where a 45° reference line is
        only meaningful when the axes are commensurate
    title : optional axes title (soft-grey, bold); often omitted in favor of
        the ``stat_text`` card and the figure-level panel label

    Returns the PathCollection from ``ax.scatter`` (e.g., for adding a
    colorbar when ``color`` is actually a numeric array).
    """
    from matplotlib.ticker import MaxNLocator

    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n = int(np.sum(~(np.isnan(x_arr) | np.isnan(y_arr))))

    # Auto-tune marker params based on N
    for n_max, s_auto, a_auto, ec_auto, rast_auto in _SCATTER_AUTOSIZE:
        if n <= n_max:
            break
    if size is None:
        size = s_auto
    if alpha is None:
        alpha = a_auto
    if edgecolor is None:
        edgecolor = ec_auto
    if rasterized is None:
        rasterized = rast_auto

    style_minimal_axis(ax, keep_spines=("left", "bottom"))

    # Background: crosshair (zorder 1), then identity (zorder 2)
    if crosshair:
        ax.axhline(0, color=crosshair_color,
                   linewidth=crosshair_linewidth, zorder=1)
        ax.axvline(0, color=crosshair_color,
                   linewidth=crosshair_linewidth, zorder=1)
    if identity_line:
        ax.axline((0, 0), slope=1,
                  color=identity_color,
                  linewidth=identity_linewidth,
                  linestyle=identity_linestyle, zorder=2)

    # Foreground dots
    lw = edge_linewidth if edgecolor != "none" else 0
    pc = ax.scatter(x_arr, y_arr, s=size, c=color,
                    alpha=alpha,
                    linewidths=lw, edgecolors=edgecolor,
                    rasterized=rasterized, zorder=3)

    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    if equal_aspect:
        lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
        hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")

    ax.xaxis.set_major_locator(MaxNLocator(nbins=n_ticks))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=n_ticks))

    if xlabel:
        ax.set_xlabel(xlabel, fontsize=axis_label_fontsize, fontweight="bold",
                      color=MINIMAL_TEXT_COLOR, labelpad=4)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=axis_label_fontsize, fontweight="bold",
                      color=MINIMAL_TEXT_COLOR, labelpad=4)

    if title:
        ax.set_title(title, fontsize=title_fontsize, fontweight="bold",
                     color=MINIMAL_TEXT_COLOR, pad=8)

    if stat_text:
        loc_map = {
            "upper left":  (0.03, 0.97, "left",  "top"),
            "upper right": (0.97, 0.97, "right", "top"),
            "lower left":  (0.03, 0.03, "left",  "bottom"),
            "lower right": (0.97, 0.03, "right", "bottom"),
        }
        tx, ty, ha, va = loc_map.get(stat_loc, loc_map["upper left"])
        bbox = (dict(facecolor="white", edgecolor="none", alpha=0.8, pad=2.5)
                if stat_bbox else None)
        ax.text(tx, ty, stat_text, transform=ax.transAxes,
                ha=ha, va=va, fontsize=stat_fontsize,
                color=MINIMAL_TEXT_COLOR, bbox=bbox, zorder=10)

    return pc


def mask_heatmap_upper_triangle(ax, n: int, *, color: str = "white",
                                zorder: int = 20):
    """Cover the upper triangle (j >= i) of an n x n heatmap with a clean
    polygon, hiding seaborn's gridlines that bleed through masked cells.

    Use after a triangular sns.heatmap (mask=np.triu(..., k=0)) when you
    want zero visible decoration in the upper-right area.
    """
    from matplotlib.patches import Polygon
    verts = [(0, 0), (n, 0), (n, n)]
    for i in range(n - 1, -1, -1):
        verts.append((i, i + 1))
        verts.append((i, i))
    poly = Polygon(verts, closed=True, facecolor=color,
                   edgecolor="none", zorder=zorder, clip_on=False)
    ax.add_patch(poly)
