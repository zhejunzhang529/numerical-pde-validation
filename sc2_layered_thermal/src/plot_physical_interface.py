#!/usr/bin/env python3
"""Draw the SC2 physical domain and aligned interface discretisation.

The diagram is generated from the same unit-square, two-layer model used by
``run_validation.py``.  It is a descriptive figure only: no numerical solve
or result file is read.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "sc2_layered_thermal/results"


def draw_domain(axis: plt.Axes) -> None:
    """Draw the unit square, layers, boundaries, and coordinate directions."""
    axis.add_patch(Rectangle((0, 0), 1, 0.5, facecolor="#dce6f1", edgecolor="none"))
    axis.add_patch(Rectangle((0, 0.5), 1, 0.5, facecolor="#f1e5cc", edgecolor="none"))
    axis.plot([0, 1], [0.5, 0.5], color="#222222", linewidth=1.0)
    axis.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="#222222", linewidth=1.0)

    axis.text(0.50, 0.73, r"$k_+=4$", ha="center", va="center", fontsize=10)
    axis.text(0.50, 0.27, r"$k_-=1$", ha="center", va="center", fontsize=10)
    axis.text(0.52, 0.51, r"$z=1/2$", ha="left", va="bottom", fontsize=9)
    axis.text(0.50, 1.045, r"$T=1+0.25\cos(\pi x)$", ha="center", va="bottom", fontsize=9.5)
    axis.text(0.50, -0.065, r"$T=0$", ha="center", va="top", fontsize=9.5)
    axis.text(-0.055, 0.50, "adiabatic", rotation=90, ha="right", va="center", fontsize=8.5)
    axis.text(1.055, 0.50, "adiabatic", rotation=90, ha="left", va="center", fontsize=8.5)
    axis.annotate(r"$q_{\rm down}$", xy=(0.88, 0.68), xytext=(0.88, 0.88),
                  ha="center", va="bottom", fontsize=9,
                  arrowprops={"arrowstyle": "-|>", "linewidth": 0.9, "color": "#333333"})
    axis.text(0.50, 0.955, "", ha="center")
    axis.annotate("$x$", xy=(1.08, -0.015), xytext=(0.90, -0.015),
                  arrowprops={"arrowstyle": "-|>", "linewidth": 0.8},
                  ha="center", va="center", fontsize=9)
    axis.annotate("$z$", xy=(-0.03, 1.08), xytext=(-0.03, 0.88),
                  arrowprops={"arrowstyle": "-|>", "linewidth": 0.8},
                  ha="center", va="center", fontsize=9)
    axis.set_xlim(-0.13, 1.13)
    axis.set_ylim(-0.12, 1.12)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_title("(a) Physical domain", fontsize=11, pad=7)


def draw_interface(axis: plt.Axes) -> None:
    """Draw two neighbouring cells and their serial half-cell resistances."""
    # Two cell-centred control volumes separated by the material face.
    axis.add_patch(Rectangle((0.30, 0.50), 0.40, 0.34, facecolor="#f1e5cc",
                             edgecolor="#333333", linewidth=0.9))
    axis.add_patch(Rectangle((0.30, 0.16), 0.40, 0.34, facecolor="#dce6f1",
                             edgecolor="#333333", linewidth=0.9))
    axis.plot([0.30, 0.70], [0.50, 0.50], color="#111111", linewidth=1.4)
    axis.text(0.72, 0.505, "interface", ha="left", va="center", fontsize=8.5)
    axis.scatter([0.50, 0.50], [0.685, 0.315], s=18, color="#222222", zorder=3)
    axis.text(0.53, 0.685, r"$T_+$", ha="left", va="center", fontsize=9.5)
    axis.text(0.53, 0.315, r"$T_-$", ha="left", va="center", fontsize=9.5)
    axis.text(0.34, 0.76, r"$k_+=4$", ha="left", va="center", fontsize=9)
    axis.text(0.34, 0.24, r"$k_-=1$", ha="left", va="center", fontsize=9)

    axis.annotate(r"$q_{\rm down}$", xy=(0.07, 0.32), xytext=(0.07, 0.70),
                  ha="center", va="center", fontsize=9,
                  arrowprops={"arrowstyle": "-|>", "linewidth": 0.9, "color": "#333333"})
    axis.annotate("", xy=(0.42, 0.50), xytext=(0.42, 0.685),
                  arrowprops={"arrowstyle": "<->", "linewidth": 0.8, "color": "#555555"})
    axis.text(0.20, 0.59, r"$d_+=h/2$", ha="center", va="center", fontsize=8.5)
    axis.annotate("", xy=(0.42, 0.315), xytext=(0.42, 0.50),
                  arrowprops={"arrowstyle": "<->", "linewidth": 0.8, "color": "#555555"})
    axis.text(0.20, 0.405, r"$d_-=h/2$", ha="center", va="center", fontsize=8.5)
    axis.text(0.50, 0.935, r"$R_+=d_+/k_+$", ha="center", va="center", fontsize=9)
    axis.text(0.50, 0.065, r"$R_-=d_-/k_-$", ha="center", va="center", fontsize=9)
    axis.text(0.50, 0.995, r"$R_f=R_-+R_+$", ha="center", va="bottom", fontsize=9)
    axis.set_xlim(0.03, 0.97)
    axis.set_ylim(0.00, 1.04)
    axis.axis("off")
    axis.set_title("(b) Interface control volumes", fontsize=10, pad=7)


def main() -> None:
    """Write the reproducible vector and raster versions of Figure 1."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 10,
        "axes.titlesize": 11,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.50),
                             gridspec_kw={"width_ratios": [1.0, 1.08]})
    draw_domain(axes[0])
    draw_interface(axes[1])
    fig.subplots_adjust(left=0.03, right=0.98, bottom=0.05, top=0.84, wspace=0.10)
    for suffix, kwargs in [("svg", {}), ("pdf", {}), ("png", {"dpi": 220})]:
        fig.savefig(RESULTS / f"physical_interface_scheme.{suffix}",
                    bbox_inches="tight", pad_inches=0.06, **kwargs)
    plt.close(fig)
    print("wrote physical_interface_scheme.{svg,pdf,png}")


if __name__ == "__main__":
    main()
