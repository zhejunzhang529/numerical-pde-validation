#!/usr/bin/env python3
"""Redraw SC1 epsilon and formal timing figures from saved JSON only."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "results/final_figures"
COLORS = {"none": "#355C7D", "cg": "#355C7D", "jacobi": "#C06C84", "jacobi_pcg": "#C06C84", "line_x": "#2A9D8F", "line_pcg": "#2A9D8F"}
LABELS = {"none": "CG", "cg": "CG", "jacobi": "Jacobi-PCG", "jacobi_pcg": "Jacobi-PCG", "line_x": "line-PCG", "line_pcg": "line-PCG"}
STYLES = {"none": ("-", "o"), "jacobi": ("--", "s"), "line_x": ("-.", "^"), "jacobi_pcg": ("--", "s"), "line_pcg": ("-.", "^")}


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGURES / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def load() -> tuple[dict, dict]:
    return (
        json.loads((ROOT / "results/sc1_epsilon_sweep.json").read_text()),
        json.loads((ROOT / "results/openmp_benchmark.json").read_text()),
    )


def epsilon_panel(axis, sweep: dict) -> None:
    rows = sweep["rows"]
    for solver in ["none", "jacobi", "line_x"]:
        subset = sorted((row for row in rows if row["preconditioner"] == solver), key=lambda row: row["epsilon"])
        linestyle, marker = STYLES[solver]
        axis.plot(
            [row["epsilon"] for row in subset],
            [row["cg_iterations"] for row in subset],
            color=COLORS[solver],
            linestyle=linestyle,
            marker=marker,
            markersize=5,
            linewidth=1.4,
            label=LABELS[solver],
        )
    epsilons = sorted({row["epsilon"] for row in rows})
    axis.set_xscale("log")
    axis.set_xticks(epsilons)
    axis.set_xticklabels([r"$10^{-4}$", r"$2\times10^{-4}$", r"$5\times10^{-4}$", r"$10^{-3}$", r"$2\times10^{-3}$", r"$5\times10^{-3}$", r"$10^{-2}$"])
    axis.set_xlabel(r"anisotropy parameter $\varepsilon$")
    axis.set_ylabel("iterations to stopping threshold")
    axis.set_title("Anisotropy sweep ($n=128$)")
    axis.grid(True, color="#D9DEE5", linewidth=0.6, alpha=0.8)
    axis.legend(frameon=False, fontsize=8)


def timing_panel(axis, benchmark: dict) -> None:
    case = next(row for row in benchmark["cases"] if row["n"] == 256 and abs(row["epsilon"] - 0.01) < 1e-12)
    openmp_runs = {run["threads"]: run for run in case["runs"] if run["implementation"] == "openmp_cpp"}
    threads = sorted(openmp_runs)
    for solver in ["cg", "jacobi_pcg", "line_pcg"]:
        values = [openmp_runs[thread]["benchmark"]["solvers"][solver]["median_total_seconds"] for thread in threads]
        errors = [openmp_runs[thread]["benchmark"]["solvers"][solver]["std_solve_seconds"] for thread in threads]
        axis.errorbar(
            threads,
            values,
            yerr=errors,
            color=COLORS[solver],
            linestyle="-",
            marker="o",
            markersize=4,
            linewidth=1.3,
            capsize=2,
            label=LABELS[solver],
        )
        serial = next(run for run in case["runs"] if run["implementation"] == "serial_cpp")
        serial_value = serial["benchmark"]["solvers"][solver]["median_total_seconds"]
        axis.axhline(serial_value, color=COLORS[solver], linestyle=":", linewidth=0.8, alpha=0.8)
    axis.set_xlabel("OpenMP threads")
    axis.set_ylabel("total time (s)")
    axis.set_title(r"Formal C++ timing ($n=256$, $\varepsilon=10^{-2}$)")
    axis.set_xticks(threads)
    axis.grid(True, color="#D9DEE5", linewidth=0.6, alpha=0.8)
    axis.legend(frameon=False, fontsize=8)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    sweep, benchmark = load()

    fig, axis = plt.subplots(figsize=(7.2, 4.4))
    epsilon_panel(axis, sweep)
    fig.tight_layout()
    save(fig, "sc1_epsilon_sweep")

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), constrained_layout=True)
    epsilon_panel(axes[0], sweep)
    timing_panel(axes[1], benchmark)
    axes[0].text(-0.12, 1.04, "(a)", transform=axes[0].transAxes, fontsize=10, weight="bold")
    axes[1].text(-0.12, 1.04, "(b)", transform=axes[1].transAxes, fontsize=10, weight="bold")
    save(fig, "sc1_epsilon_and_openmp_evidence")
    print("Redrew saved-result figures: sc1_epsilon_sweep and sc1_epsilon_and_openmp_evidence")


if __name__ == "__main__":
    main()
