#!/usr/bin/env python3
"""Create compact SC1 flow and evidence figures from saved benchmark JSON."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch


COLORS = {"cg": "#4477AA", "jacobi_pcg": "#CC6677", "line_pcg": "#228833"}
LABELS = {"cg": "CG", "jacobi_pcg": "Jacobi-PCG", "line_pcg": "line-PCG"}


def save_both(fig: plt.Figure, directory: Path, stem: str) -> None:
    fig.savefig(directory / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(directory / f"{stem}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def solver_flow(directory: Path) -> None:
    fig, axis = plt.subplots(figsize=(11.2, 3.0))
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 3)
    axis.axis("off")
    boxes = [
        (0.2, "fixed 144-mode\nRHS b", "#E8EEF7"),
        (2.55, "matrix-free\nfive-point A", "#E8EEF7"),
        (4.9, "preconditioner\nI, Jacobi, or line", "#FCE8D5"),
        (7.25, "CG / PCG\niteration", "#E8EEF7"),
        (9.6, "true residual\nand timing", "#E8EEF7"),
    ]
    for x, label, color in boxes:
        patch = FancyBboxPatch((x, 1.0), 1.8, 1.0, boxstyle="round,pad=0.04", facecolor=color, edgecolor="#315A8A", linewidth=1.2)
        axis.add_patch(patch)
        axis.text(x + 0.9, 1.5, label, ha="center", va="center", fontsize=9.5)
    for left in [2.0, 4.35, 6.7, 9.05]:
        axis.annotate("", xy=(left + 0.58, 1.5), xytext=(left, 1.5), arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1.2})
    axis.text(0.2, 2.55, "SC1: structure-matched solver and implementation comparison", fontsize=11, weight="bold")
    axis.text(5.9, 0.35, "algorithmic comparison: same tolerance     parallel comparison: same solver", fontsize=9, ha="center")
    save_both(fig, directory, "solver_flow")


def evidence(directory: Path) -> None:
    root = directory.parent.parent
    data = json.loads((root / "results/openmp_benchmark.json").read_text())
    cases = data["cases"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), constrained_layout=True)
    for solver in ["cg", "jacobi_pcg", "line_pcg"]:
        rows = sorted((case for case in cases if case["n"] == 256), key=lambda case: case["epsilon"], reverse=True)
        axes[0].plot([row["epsilon"] for row in rows], [row["runs"][0]["benchmark"]["solvers"][solver]["iterations"] for row in rows], "o-", color=COLORS[solver], label=LABELS[solver])
    axes[0].set_xscale("log")
    axes[0].invert_xaxis()
    axes[0].set_xlabel(r"anisotropy parameter $\varepsilon$")
    axes[0].set_ylabel("iterations to stopping tolerance")
    axes[0].set_title("Spectral/algorithmic effect, n=256")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    case = next(row for row in cases if row["n"] == 256 and abs(row["epsilon"] - 0.01) < 1e-12)
    runs = case["runs"]
    thread_map = {run["threads"]: run for run in runs if run["implementation"] == "openmp_cpp"}
    threads = sorted(thread_map)
    for solver in ["cg", "jacobi_pcg", "line_pcg"]:
        times = [thread_map[t]["benchmark"]["solvers"][solver]["median_total_seconds"] for t in threads]
        axes[1].plot(threads, times, "o-", color=COLORS[solver], label=LABELS[solver])
    serial = next(run for run in runs if run["implementation"] == "serial_cpp")
    for solver in ["cg", "jacobi_pcg", "line_pcg"]:
        value = serial["benchmark"]["solvers"][solver]["median_total_seconds"]
        axes[1].axhline(value, color=COLORS[solver], linestyle=":", linewidth=0.9, alpha=0.7)
    axes[1].set_xlabel("OpenMP threads")
    axes[1].set_ylabel("total time (s)")
    axes[1].set_title(r"Same-solver parallel timing, $n=256$, $\varepsilon=10^{-2}$")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    save_both(fig, directory, "sc1_algorithm_parallel_evidence")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    directory = root / "results"
    solver_flow(directory / "final_figures")
    evidence(directory / "final_figures")
    print(json.dumps({"figures": ["solver_flow", "sc1_algorithm_parallel_evidence"]}, indent=2))


if __name__ == "__main__":
    main()
