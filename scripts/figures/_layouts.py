"""Composed main-figure layouts.

Each entry in ``LAYOUTS`` describes how per-panel PNGs in ``output/panels/`` are
assembled into a composed figure under ``output/figures/``. GridSpec row/col
ratios are derived from every panel's own PNG aspect ratio so each imshow cell
matches exactly — no letterbox whitespace.

To adjust a figure later:
  - re-order or re-position panels     → edit ``panels`` tuple list
  - swap the grid shape                → edit ``grid_shape`` + ratio function
  - resize the whole figure            → tune ``width_unit_in``
  - tighten/loosen inter-panel spacing → tune ``wspace`` / ``hspace``
  - move the A/B/C labels              → tune ``label_x`` / ``label_y``

Adding a new figure:
  1. Write a ``_ratios_figX(aspects)`` function that returns
     ``(width_ratios, height_ratios)`` consistent with every panel's
     ``width/height`` (keyed by panel label).
  2. Add a ``FigureLayout`` entry to ``LAYOUTS``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image


# ── Layout spec ──────────────────────────────────────────────────────────────

@dataclass
class FigureLayout:
    """One composed figure's layout."""

    name: str
    """Output filename stem (e.g. ``fig1`` → ``output/figures/fig1.{pdf,png}``)."""

    panels: list[tuple[str, str, tuple]]
    """List of ``(panel_png_stem, label, gs_slice)``.

    ``panel_png_stem`` is the basename (no extension) under ``output/panels/``;
    ``label`` is the A/B/C/... panel tag; ``gs_slice`` is a ``GridSpec``
    indexing tuple — e.g. ``(0, slice(None))`` for "row 0, all columns".
    """

    grid_shape: tuple[int, int]
    """``(n_rows, n_cols)``."""

    compute_ratios: Callable[[dict[str, float]], tuple[list[float], list[float]]]
    """Takes ``{label: panel_aspect}`` and returns
    ``(width_ratios, height_ratios)`` such that every cell's width/height
    equals its panel's aspect.
    """

    width_unit_in: float = 6.0
    """Inches-per-ratio-unit. Overall figsize = (sum(w)*u, sum(h)*u)."""

    wspace: float = 0.03
    hspace: float = 0.05

    # Panel label placement (axes coordinates; bbox_inches='tight' picks them up).
    label_x: float = -0.015
    label_y: float = 1.0
    label_fontsize: int = 20


# ── Per-figure ratio solvers ─────────────────────────────────────────────────
# Constraints: for each panel at grid span (rows, cols) with native aspect a_p,
# we need sum(w[cols]) / sum(h[rows]) == a_p. Solving per-figure gives
# explicit, readable formulas rather than a generic (and fragile) lstsq.


def _ratios_fig1(a: dict[str, float]) -> tuple[list[float], list[float]]:
    """2×2: A top-left, B top-right (share row height); C spans bottom."""
    w0 = 1.0
    w1 = a["B"] / a["A"]
    h0 = w0 / a["A"]
    h1 = (w0 + w1) / a["C"]
    return [w0, w1], [h0, h1]


def _ratios_fig2(a: dict[str, float]) -> tuple[list[float], list[float]]:
    """2×2: A spans top row (hero); B bottom-left; C bottom-right."""
    w = [a["B"], a["C"]]
    h = [(a["B"] + a["C"]) / a["A"], 1.0]
    return w, h


def _ratios_fig3(a: dict[str, float]) -> tuple[list[float], list[float]]:
    """3×2: A|B, C|D, then E spans the bottom row."""
    w = [1.0, 1.0]  # symmetric: A/B and C/D are matched-pair panels
    h0 = 2.0 / (a["A"] + a["B"])
    h1 = 2.0 / (a["C"] + a["D"])
    h2 = 2.0 / a["E"]
    return w, [h0, h1, h2]


def _ratios_fig4(a: dict[str, float]) -> tuple[list[float], list[float]]:
    """2×2: A top-left, B top-right (share row height), C spans bottom."""
    w0 = 1.0
    w1 = a["B"] / a["A"]
    h0 = w0 / a["A"]
    h1 = (w0 + w1) / a["C"]
    return [w0, w1], [h0, h1]


# ── Layout registry ──────────────────────────────────────────────────────────

LAYOUTS: dict[str, FigureLayout] = {
    "fig1": FigureLayout(
        name="fig1",
        panels=[
            ("fig1a_distributions",    "A", (0, 0)),
            ("fig1b_intercorrelation", "B", (0, 1)),
            ("fig1c_dotplot",          "C", (1, slice(None))),
        ],
        grid_shape=(2, 2),
        compute_ratios=_ratios_fig1,
        width_unit_in=7.0,
    ),
    "fig2": FigureLayout(
        name="fig2",
        panels=[
            ("fig2a_cgm_ir_heatmap",   "A", (0, slice(None))),
            ("fig2c_shap_beeswarm",    "B", (1, 0)),
            ("fig2d_pnp3_replication", "C", (1, 1)),
        ],
        grid_shape=(2, 2),
        compute_ratios=_ratios_fig2,
        width_unit_in=6.0,
    ),
    "fig3": FigureLayout(
        name="fig3",
        panels=[
            ("fig3a_scatter_vat_bmi",    "A", (0, 0)),
            ("fig3b_scatter_vat_hba1c",  "B", (0, 1)),
            ("fig3c_dotplot_vat_bmi",    "C", (1, 0)),
            ("fig3d_dotplot_vat_hba1c",  "D", (1, 1)),
            ("fig3e_cgm_effect_matrix",  "E", (2, slice(None))),
        ],
        grid_shape=(3, 2),
        compute_ratios=_ratios_fig3,
        width_unit_in=6.0,
    ),
    "fig4": FigureLayout(
        name="fig4",
        panels=[
            ("fig4a_metabolomics_r2",    "A", (0, 0)),
            ("fig4b_metabolomics_shap",  "B", (0, 1)),
            ("fig4c_metab_discordance",  "C", (1, slice(None))),
        ],
        grid_shape=(2, 2),
        compute_ratios=_ratios_fig4,
        width_unit_in=7.0,
    ),
}


# ── Composition ──────────────────────────────────────────────────────────────

def _panel_aspect(panels_dir: Path, stem: str) -> float:
    path = panels_dir / f"{stem}.png"
    with Image.open(path) as img:
        return img.width / img.height


def compose(layout: FigureLayout, output_dir: str = "output") -> Path | None:
    """Compose one figure's panels per ``layout`` and save to output/figures/.

    Opens each panel PNG to get its native aspect, computes grid ratios that
    make every cell exactly match its panel, then renders the composed figure
    with tight bbox. Returns the saved PDF path (or ``None`` if a panel is
    missing).
    """
    from scripts.figures._style import (
        load_panel_image, label_panel, save_figure,
    )

    panels_dir = Path(output_dir) / "panels"
    missing = [stem for stem, _, _ in layout.panels
               if not (panels_dir / f"{stem}.png").exists()]
    if missing:
        print(f"  [{layout.name}] missing panels, skipping compose: {missing}")
        return None

    aspects = {label: _panel_aspect(panels_dir, stem)
               for stem, label, _ in layout.panels}
    w_ratios, h_ratios = layout.compute_ratios(aspects)

    total_w = sum(w_ratios) * layout.width_unit_in
    total_h = sum(h_ratios) * layout.width_unit_in
    fig = plt.figure(figsize=(total_w, total_h))
    gs = GridSpec(
        layout.grid_shape[0], layout.grid_shape[1],
        figure=fig,
        width_ratios=w_ratios, height_ratios=h_ratios,
        wspace=layout.wspace, hspace=layout.hspace,
        left=0.01, right=0.99, top=0.99, bottom=0.01,
    )

    for stem, lbl, gs_slice in layout.panels:
        ax = fig.add_subplot(gs[gs_slice])
        img = load_panel_image(panels_dir, stem)
        if img is not None:
            ax.imshow(img)
            label_panel(ax, lbl,
                        x=layout.label_x, y=layout.label_y,
                        fontsize=layout.label_fontsize)
        ax.axis("off")

    save_figure(fig, layout.name, output_dir)
    return Path(output_dir) / "figures" / f"{layout.name}.pdf"


def compose_all(output_dir: str = "output") -> None:
    """Recompose every registered main figure from existing panel PNGs."""
    for layout in LAYOUTS.values():
        compose(layout, output_dir=output_dir)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Recompose main figures from existing panel PNGs."
    )
    parser.add_argument("--output-dir", default="output")
    parser.add_argument(
        "--figure", choices=list(LAYOUTS),
        help="Recompose only this figure (default: all).",
    )
    args = parser.parse_args()

    if args.figure:
        compose(LAYOUTS[args.figure], output_dir=args.output_dir)
    else:
        compose_all(output_dir=args.output_dir)
