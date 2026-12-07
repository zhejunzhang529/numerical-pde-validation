#!/usr/bin/env python3
"""Plot the saved SC2 finite-volume validation results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullFormatter, NullLocator


def save_both(fig: plt.Figure, directory: Path, stem: str) -> None:
    fig.savefig(directory / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(directory / f"{stem}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def thermal_model_schematic(directory: Path) -> None:
    fig, axis = plt.subplots(figsize=(8.8, 3.0), constrained_layout=True)
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 5)
    axis.axis("off")
    axis.add_patch(Rectangle((1.8, 0.8), 5.6, 1.6, facecolor="#5B8FF9", alpha=0.75, edgecolor="#234A7A", linewidth=1.2))
    axis.add_patch(Rectangle((1.8, 2.4), 5.6, 1.6, facecolor="#F6BD16", alpha=0.75, edgecolor="#8A6500", linewidth=1.2))
    axis.text(4.6, 1.6, "bottom layer: k=1", ha="center", va="center", fontsize=11)
    axis.text(4.6, 3.2, "top layer: k=4", ha="center", va="center", fontsize=11)
    axis.plot([1.8, 7.4], [2.4, 2.4], color="#202020", linewidth=2)
    axis.text(7.65, 2.55, "aligned interface", va="center", fontsize=9)
    axis.text(7.65, 2.18, "T and normal flux continuous", va="center", fontsize=9)
    axis.annotate(r"$T=1+0.25\cos(\pi x)$", xy=(4.6, 4.0), xytext=(4.6, 4.65), ha="center", va="center", fontsize=10, arrowprops={"arrowstyle": "-[", "lw": 1.2, "color": "#333333"})
    axis.annotate(r"$T=0$", xy=(4.6, 0.8), xytext=(4.6, 0.25), ha="center", va="center", fontsize=10, arrowprops={"arrowstyle": "-[", "lw": 1.2, "color": "#333333"})
    for y in [1.3, 3.5]:
        axis.annotate("", xy=(8.2, y - 0.28), xytext=(8.2, y + 0.28), arrowprops={"arrowstyle": "->", "color": "#C23B22", "lw": 1.2})
    axis.text(8.55, 1.15, "downward-positive signed flux:\n" + r"$q_{\mathrm{down}}=k\,\frac{dT}{dz}$" + "\nnegative = local upward flow", va="center", fontsize=9, color="#9E2E1D")
    axis.text(0.3, 2.4, "side walls:\nzero flux", ha="center", va="center", fontsize=9)
    save_both(fig, directory, "thermal_model_schematic")


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    output_dir = root / "sc2_layered_thermal/results"
    data = json.loads((output_dir / "validation.json").read_text())
    rows = data["grid_results"]
    thermal_model_schematic(output_dir)

    finest = [row for row in rows if row["nx"] == max(item["nx"] for item in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    for axis, row in zip(axes, finest):
        n = int(row["nx"])
        nx = n
        nz = int(row["nz_each"])
        x = np.asarray(row["x_centers"]).reshape(2 * nz, nx)
        z = np.asarray(row["z_centers"]).reshape(2 * nz, nx)
        t = np.asarray(row["temperature"]).reshape(2 * nz, nx)
        image = axis.pcolormesh(x, z, t, shading="nearest")
        axis.set_title(f"Temperature, {row['method']} interface")
        axis.set_xlabel("x")
        axis.set_ylabel("z")
        fig.colorbar(image, ax=axis, label="T")
    save_both(fig, output_dir, "temperature_fields_finest")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), constrained_layout=True)
    for method in ["harmonic", "arithmetic"]:
        method_rows = sorted((row for row in rows if row["method"] == method), key=lambda row: row["nx"])
        x = [row["nx"] for row in method_rows]
        axes[0].loglog(x, [row["temperature_l2_cell_center"] for row in method_rows], "o-", label=f"{method}, T L2")
        axes[0].loglog(x, [row["interface_downward_heat_flux_l2_relative_error"] for row in method_rows], "s--", label=rf"{method}, interface $q_{{\mathrm{{down}}}}$")
        axes[1].plot(x, [row["bottom_mean_downward_heat_flux_relative_error"] for row in method_rows], "o-", label=method)
    axes[0].set_xlabel("nx (nz per layer = nx/2)")
    axes[0].set_ylabel("relative/error norm")
    axes[0].set_title("Grid refinement")
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("nx")
    axes[1].set_ylabel(r"bottom-mean signed $q_{\mathrm{down}}$: relative error")
    axes[1].set_title("Bottom cross-section mean flux")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()
    save_both(fig, output_dir, "grid_errors")

    # Two individual, equal-height panels for the one-page A4 report.
    with plt.rc_context({"font.size": 11, "axes.titlesize": 12, "legend.fontsize": 9}):
        row = next(row for row in finest if row["method"] == "harmonic")
        nx, nz = int(row["nx"]), 2 * int(row["nz_each"])
        fig, axis = plt.subplots(figsize=(4.5, 3.9), constrained_layout=True)
        image = axis.pcolormesh(
            np.asarray(row["x_centers"]).reshape(nz, nx),
            np.asarray(row["z_centers"]).reshape(nz, nx),
            np.asarray(row["temperature"]).reshape(nz, nx), shading="nearest",
        )
        axis.axhline(0.5, color="white", linestyle="--", linewidth=1)
        axis.set(title="Harmonic interface, 64 x 64", xlabel="x", ylabel="z")
        axis.set_aspect("equal")
        fig.colorbar(image, ax=axis, label="Temperature T")
        save_both(fig, output_dir, "temperature_representative")

        fig, axis = plt.subplots(figsize=(4.5, 3.9), constrained_layout=True)
        for method, color in [("harmonic", "#4477AA"), ("arithmetic", "#CC6677")]:
            method_rows = sorted((row for row in rows if row["method"] == method), key=lambda row: row["nx"])
            x = [row["nx"] for row in method_rows]
            axis.loglog(x, [row["temperature_l2_cell_center"] for row in method_rows],
                        "o-", color=color, label=f"{method}: T L2 error")
            axis.loglog(x, [row["interface_downward_heat_flux_l2_relative_error"] for row in method_rows],
                        "s--", color=color, label=rf"{method}: interface $q_{{\mathrm{{down}}}}$ rel. $L^2$")
        axis.set_xticks([16, 32, 64], labels=["16", "32", "64"])
        axis.xaxis.set_minor_locator(NullLocator())
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.set(title="Grid convergence", xlabel="Cells per direction n", ylabel="Temperature / relative flux error")
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(loc="center right", framealpha=0.9)
        save_both(fig, output_dir, "grid_convergence_review")

    print(json.dumps({"output_dir": str(output_dir), "figures": ["thermal_model_schematic", "temperature_fields_finest", "grid_errors", "temperature_representative", "grid_convergence_review"]}, indent=2))


if __name__ == "__main__":
    main()
