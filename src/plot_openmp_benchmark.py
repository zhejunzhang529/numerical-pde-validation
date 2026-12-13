#!/usr/bin/env python3
"""Plot time and speedup against OpenMP thread count."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SOLVERS = ["cg", "jacobi_pcg", "line_pcg"]
LABELS = {"cg": "CG", "jacobi_pcg": "Jacobi-PCG", "line_pcg": "line-PCG"}
COLORS = {"cg": "tab:blue", "jacobi_pcg": "tab:orange", "line_pcg": "tab:green"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/openmp_benchmark.json")
    parser.add_argument("--time-output", default="results/openmp_time_vs_threads.png")
    parser.add_argument("--speedup-output", default="results/openmp_speedup_vs_threads.png")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / args.input).read_text())
    thread_counts = data["config"]["thread_counts"]

    time_figure, time_axes = plt.subplots(2, 2, figsize=(12, 8))
    speed_figure, speed_axes = plt.subplots(2, 2, figsize=(12, 8))
    for case, time_axis, speed_axis in zip(data["cases"], time_axes.flat, speed_axes.flat):
        runs = case["runs"]
        serial = next(run for run in runs if run["label"] == "serial_cpp")
        openmp_runs = [run for run in runs if run["implementation"] == "openmp_cpp"]
        time_axis.axhline(
            serial["benchmark"]["solvers"]["cg"]["median_total_seconds"],
            color="0.75",
            linewidth=0.8,
            linestyle=":",
            label="serial CG reference",
        )
        for solver in SOLVERS:
            times = [run["benchmark"]["solvers"][solver]["median_total_seconds"] for run in openmp_runs]
            errors = [run["benchmark"]["solvers"][solver]["std_solve_seconds"] for run in openmp_runs]
            time_axis.errorbar(
                thread_counts,
                times,
                yerr=errors,
                marker="o",
                capsize=2,
                color=COLORS[solver],
                label=LABELS[solver],
            )
            serial_time = serial["benchmark"]["solvers"][solver]["median_total_seconds"]
            openmp_one = next(run for run in openmp_runs if run["threads"] == 1)
            one_time = openmp_one["benchmark"]["solvers"][solver]["median_total_seconds"]
            relative_serial = [serial_time / value for value in times]
            relative_one = [one_time / value for value in times]
            speed_axis.plot(
                thread_counts,
                relative_serial,
                marker="o",
                color=COLORS[solver],
                label=f"{LABELS[solver]} / serial",
            )
            speed_axis.plot(
                thread_counts,
                relative_one,
                marker="x",
                linestyle="--",
                color=COLORS[solver],
                alpha=0.75,
                label=f"{LABELS[solver]} / OpenMP-1",
            )
        title = f"n={case['n']}, epsilon={case['epsilon']:.4g}"
        time_axis.set_title(title)
        time_axis.set_xlabel("OpenMP threads")
        time_axis.set_ylabel("total time (s)")
        time_axis.set_xticks(thread_counts)
        time_axis.grid(alpha=0.25)
        speed_axis.set_title(title)
        speed_axis.set_xlabel("OpenMP threads")
        speed_axis.set_ylabel("speedup")
        speed_axis.axhline(1.0, color="0.4", linewidth=0.8, linestyle=":")
        speed_axis.set_xticks(thread_counts)
        speed_axis.grid(alpha=0.25)
    time_figure.suptitle("C++ matrix-free solver time versus OpenMP threads", y=0.995)
    speed_figure.suptitle("OpenMP speedup: serial and one-thread OpenMP references", y=0.995)
    time_handles, time_labels = time_axes.flat[0].get_legend_handles_labels()
    speed_handles, speed_labels = speed_axes.flat[0].get_legend_handles_labels()
    time_figure.legend(time_handles, time_labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.96))
    speed_figure.legend(speed_handles, speed_labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.96))
    time_figure.subplots_adjust(top=0.82, hspace=0.35, wspace=0.25)
    speed_figure.subplots_adjust(top=0.82, hspace=0.35, wspace=0.25)
    time_figure.savefig(root / args.time_output, dpi=160)
    speed_figure.savefig(root / args.speedup_output, dpi=160)
    print(json.dumps({"time": str(root / args.time_output), "speedup": str(root / args.speedup_output)}))


if __name__ == "__main__":
    main()
