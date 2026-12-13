#!/usr/bin/env python3
"""Generate final SC review figures from saved JSON results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SOLVERS = ["cg", "jacobi_pcg", "line_pcg"]
LABELS = {"cg": "CG", "jacobi_pcg": "Jacobi-PCG", "line_pcg": "line-PCG"}
COLORS = {"cg": "#4477AA", "jacobi_pcg": "#CC6677", "line_pcg": "#228833"}


def epsilon_math_label(epsilon: float) -> str:
    """Format an anisotropy value as a mathtext power of ten."""
    exponent = int(round(np.log10(epsilon)))
    return rf"$\varepsilon=10^{{{exponent}}}$"


def style(axis: plt.Axes) -> None:
    axis.grid(alpha=0.25, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def load(root: Path, name: str) -> dict:
    return json.loads((root / name).read_text())


def parameter_effect(data: dict, output: Path) -> None:
    cases = data["cases"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)
    for axis, n in zip(axes, [128, 256]):
        selected = sorted((case for case in cases if case["n"] == n), key=lambda case: case["epsilon"], reverse=True)
        eps = [case["epsilon"] for case in selected]
        for solver in SOLVERS:
            values = [case["runs"][0]["benchmark"]["solvers"][solver]["iterations"] for case in selected]
            axis.plot(eps, values, marker="o", color=COLORS[solver], label=LABELS[solver])
        axis.set_xscale("log")
        axis.set_xlabel(r"anisotropy parameter $\varepsilon$")
        axis.set_ylabel("iterations to true-residual stopping test")
        axis.set_title(rf"$n={n}$: algorithmic effect of line structure")
        axis.invert_xaxis()
        style(axis)
    axes[0].legend(frameon=False)
    fig.suptitle("Fixed-seed 144-mode RHS: solver iterations across $\\varepsilon$\niteration differences are algorithmic, not OpenMP speedups", fontsize=12)
    fig.savefig(output, format="svg")
    fig.savefig(output.with_suffix(".png"), dpi=160)
    plt.close(fig)


def openmp_figures(data: dict, time_output: Path, speedup_output: Path) -> dict:
    time_figure, time_axes = plt.subplots(2, 2, figsize=(11.5, 7.5), constrained_layout=False)
    speed_figure, speed_axes = plt.subplots(2, 2, figsize=(11.5, 7.5), constrained_layout=False)
    thread_counts = data["config"]["thread_counts"]
    plot_data = {"source": "results/openmp_benchmark.json", "cases": []}
    for case, time_axis, speed_axis in zip(data["cases"], time_axes.flat, speed_axes.flat):
        serial = next(run for run in case["runs"] if run["label"] == "serial_cpp")
        openmp = [run for run in case["runs"] if run["implementation"] == "openmp_cpp"]
        one = next(run for run in openmp if run["threads"] == 1)
        case_plot = {"tag": case["tag"], "thread_counts": thread_counts, "solvers": {}}
        for solver in SOLVERS:
            times = [run["benchmark"]["solvers"][solver]["median_total_seconds"] for run in openmp]
            errors = [run["benchmark"]["solvers"][solver]["std_solve_seconds"] for run in openmp]
            serial_time = serial["benchmark"]["solvers"][solver]["median_total_seconds"]
            one_time = one["benchmark"]["solvers"][solver]["median_total_seconds"]
            case_plot["solvers"][solver] = {
                "total_time_seconds": times,
                "timing_sd_seconds": errors,
                "speedup_vs_serial": [serial_time / value for value in times],
                "speedup_vs_openmp1": [one_time / value for value in times],
            }
            time_axis.errorbar(thread_counts, times, yerr=errors, marker="o", capsize=2, color=COLORS[solver], label=LABELS[solver])
            speed_axis.plot(thread_counts, [serial_time / time for time in times], marker="o", color=COLORS[solver], label=f"{LABELS[solver]} / serial")
            speed_axis.plot(thread_counts, [one_time / time for time in times], marker="x", linestyle="--", color=COLORS[solver], alpha=0.75, label=f"{LABELS[solver]} / OpenMP-1")
        title = rf"$n={case['n']}$, {epsilon_math_label(case['epsilon'])}"
        time_axis.set_title(title)
        time_axis.set_xlabel("OpenMP threads")
        time_axis.set_ylabel("total solver time (s)")
        time_axis.set_xticks(thread_counts)
        style(time_axis)
        speed_axis.set_title(title)
        speed_axis.set_xlabel("OpenMP threads")
        speed_axis.set_ylabel("speedup")
        speed_axis.axhline(1.0, color="#555555", linewidth=0.8, linestyle=":")
        speed_axis.set_xticks(thread_counts)
        style(speed_axis)
        plot_data["cases"].append(case_plot)
    handles, labels = time_axes.flat[0].get_legend_handles_labels()
    time_figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.965))
    handles, labels = speed_axes.flat[0].get_legend_handles_labels()
    speed_figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.965))
    time_figure.suptitle("C++ matrix-free solver total time versus OpenMP threads\nerror bars are within-configuration timing SD; setup is included in total", fontsize=12, y=0.995)
    speed_figure.suptitle("OpenMP speedup relative to serial C++ and OpenMP-1\ninput/output excluded; serial and OpenMP are not different algorithms", fontsize=12, y=0.995)
    time_figure.subplots_adjust(top=0.80, bottom=0.09, left=0.08, right=0.98, hspace=0.38, wspace=0.24)
    speed_figure.subplots_adjust(top=0.80, bottom=0.09, left=0.08, right=0.98, hspace=0.38, wspace=0.24)
    time_figure.savefig(time_output, format="svg")
    time_figure.savefig(time_output.with_suffix(".png"), dpi=160)
    speed_figure.savefig(speedup_output, format="svg")
    speed_figure.savefig(speedup_output.with_suffix(".png"), dpi=160)
    plt.close(time_figure)
    plt.close(speed_figure)
    return plot_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/final_figures")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    benchmark = load(root, "results/openmp_benchmark.json")
    parameter_effect(benchmark, output_dir / "sc_preconditioner_parameter_effect.svg")
    plot_data = openmp_figures(benchmark, output_dir / "sc_openmp_time_vs_threads.svg", output_dir / "sc_openmp_speedup_vs_threads.svg")
    (output_dir / "sc_openmp_plot_data.json").write_text(json.dumps(plot_data, indent=2) + "\n")
    print(json.dumps({"input": str(root / "results/openmp_benchmark.json"), "outputs": sorted(str(path) for path in output_dir.glob("*.svg"))}, indent=2))


if __name__ == "__main__":
    main()
