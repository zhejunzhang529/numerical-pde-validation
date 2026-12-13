#!/usr/bin/env python3
"""Analyse saved SC1 V2 records and draw six reproducible evidence figures.

This script reads JSON already present in the V2 formal tree and the independent
n=1024 extension tree. It never invokes a solver. The four qualifying n=1024
pilot records are included through the extension reuse manifest and are marked
``reused`` in the merged algorithm-scan table.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EPS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
THREADS = [1, 2, 4, 6, 8, 12]
COLORS = {
    "cg": "#1f77b4", "jacobi_pcg": "#7f7f7f", "line_pcg": "#d95f02",
}
SOLVER_LABEL = {"cg": "CG", "jacobi_pcg": "Jacobi-PCG", "line_pcg": "line-PCG"}
REP_STYLE = {"csr": "#4c78a8", "matrix_free": "#f58518"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def schedule_index(phase: str, root: Path) -> dict[str, dict]:
    path = root / phase / "schedule.json"
    if not path.exists():
        return {}
    data = read_json(path)
    records = data if isinstance(data, list) else data.get("records", [])
    result = {}
    for item in records:
        if "output" in item:
            result[item["output"]] = item
    return result


def phase_schedule(phase: str, root: Path) -> dict[str, dict]:
    return schedule_index(phase, root)


def record_rows(path: Path, phase: str, source_kind: str,
                schedule: dict[str, dict] | None = None) -> list[dict]:
    data = read_json(path)
    rel = str(path.relative_to(ROOT))
    context = (schedule or {}).get(rel, {})
    rows = []
    for solver, solver_data in data.get("solvers", {}).items():
        representative = solver_data.get("representative", {})
        timed = solver_data.get("timed_results", [])
        if not timed:
            continue
        first = timed[0].get("result", representative)
        setup = (
            float(solver_data.get("operator_setup_seconds", 0.0))
            + float(solver_data.get("preconditioner_setup_seconds", 0.0))
            + float(solver_data.get("workspace_setup_seconds", 0.0))
        )
        rows.append({
            "phase": phase,
            "source_kind": source_kind,
            "source_file": rel,
            "n": int(data["n"]),
            "epsilon": float(data["epsilon"]),
            "solver": solver,
            "representation": data.get("representation", context.get("representation")),
            "variant": data.get("variant", context.get("variant")),
            "implementation": context.get("implementation", "serial_cpp"),
            "requested_threads": int(data.get("requested_threads", context.get("threads", 1))),
            "actual_team_size": int(first.get("actual_team_size", data.get("requested_threads", 1))),
            "iterations": int(first.get("iterations", representative.get("iterations", -1))),
            "converged": bool(first.get("converged", False)),
            "true_relative_residual": float(first.get("true_relative_residual", math.nan)),
            "final_true_relative_residual": float(first.get("final_true_relative_residual", first.get("true_relative_residual", math.nan))),
            "rejected_candidate_count": int(first.get("rejected_candidate_count", 0)),
            "operator_setup_seconds": float(solver_data.get("operator_setup_seconds", 0.0)),
            "preconditioner_setup_seconds": float(solver_data.get("preconditioner_setup_seconds", 0.0)),
            "workspace_setup_seconds": float(solver_data.get("workspace_setup_seconds", 0.0)),
            "setup_seconds": setup,
            "median_solve_seconds": float(solver_data.get("median_solve_seconds", math.nan)),
            "median_total_seconds": float(solver_data.get("median_total_with_operator_seconds", solver_data.get("median_total_with_setup_seconds", math.nan))),
            "population_sd_solve_seconds": float(solver_data.get("population_std_solve_seconds", math.nan)),
            "timed_repeat_count": len(timed),
            "chain_label": context.get("chain_label", ""),
            "timing_scope": data.get("timing_scope", ""),
        })
    return rows


def repeat_rows(path: Path, phase: str, source_kind: str,
                schedule: dict[str, dict] | None = None) -> list[dict]:
    data = read_json(path)
    rel = str(path.relative_to(ROOT))
    context = (schedule or {}).get(rel, {})
    rows = []
    for solver, solver_data in data.get("solvers", {}).items():
        setup = (
            float(solver_data.get("operator_setup_seconds", 0.0))
            + float(solver_data.get("preconditioner_setup_seconds", 0.0))
            + float(solver_data.get("workspace_setup_seconds", 0.0))
        )
        for timed in solver_data.get("timed_results", []):
            result = timed.get("result", {})
            solve = float(timed.get("time_seconds", math.nan))
            rows.append({
                "phase": phase,
                "source_kind": source_kind,
                "source_file": rel,
                "n": int(data["n"]),
                "epsilon": float(data["epsilon"]),
                "solver": solver,
                "representation": data.get("representation", context.get("representation")),
                "variant": data.get("variant", context.get("variant")),
                "implementation": context.get("implementation", "serial_cpp"),
                "threads": int(result.get("requested_threads", data.get("requested_threads", context.get("threads", 1)))),
                "actual_team_size": int(result.get("actual_team_size", data.get("requested_threads", 1))),
                "repeat_index": int(timed.get("repeat_index", -1)),
                "solve_seconds": solve,
                "total_seconds": solve + setup,
                "iterations": int(result.get("iterations", -1)),
                "true_relative_residual": float(result.get("true_relative_residual", math.nan)),
                "converged": bool(result.get("converged", False)),
                "rejected_candidate_count": int(result.get("rejected_candidate_count", 0)),
                "setup_seconds": setup,
                "chain_label": context.get("chain_label", ""),
            })
    return rows


def load_phase_rows(phase: str, root: Path, source_kind: str = "formal") -> list[dict]:
    schedule = phase_schedule(phase, root)
    return [row for p in sorted((root / phase / "records").glob("*.json"))
            for row in record_rows(p, phase, source_kind, schedule)]


def load_phase_repeats(phase: str, root: Path, source_kind: str = "formal") -> list[dict]:
    schedule = phase_schedule(phase, root)
    return [row for p in sorted((root / phase / "records").glob("*.json"))
            for row in repeat_rows(p, phase, source_kind, schedule)]


def save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def summary_stats(group: pd.DataFrame, value: str) -> dict:
    values = group[value].to_numpy(dtype=float)
    return {
        "count": int(values.size),
        "median": float(np.median(values)),
        "q1": float(np.quantile(values, 0.25)),
        "q3": float(np.quantile(values, 0.75)),
        "iqr": float(np.quantile(values, 0.75) - np.quantile(values, 0.25)),
        "population_sd": float(np.std(values, ddof=0)),
    }


def save_figure(fig: plt.Figure, prefix: Path) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def figure_a(scan: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), sharex=True)
    for ax, solver in zip(axes, ["cg", "jacobi_pcg", "line_pcg"]):
        sub = scan[scan.solver == solver]
        for n, color in zip([128, 256, 512, 1024], ["#1b9e77", "#7570b3", "#e7298a", "#66a61e"]):
            vals = sub[sub.n == n].sort_values("epsilon")
            if vals.empty:
                continue
            ok = vals[vals.converged]
            bad = vals[~vals.converged]
            ax.plot(ok.epsilon, ok.iterations, marker="o", lw=1.7, color=color, label=f"n={n}")
            if not bad.empty:
                ax.scatter(bad.epsilon, bad.iterations, marker="x", s=48, color=color, label=f"n={n} failed")
        ax.set_xscale("log")
        ax.set_title(SOLVER_LABEL[solver])
        ax.set_xlabel(r"$\varepsilon$")
        ax.grid(True, which="major", alpha=0.25)
    axes[0].set_ylabel("Iterations to verified solution")
    axes[-1].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Algorithmic convergence across anisotropy and grid size", y=1.02)
    fig.tight_layout()
    save_figure(fig, out / "figure_A_algorithm_convergence")


def aggregate_repeats(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for key, group in df.groupby(keys, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(keys, key))
        for value in ["solve_seconds", "total_seconds"]:
            stats = summary_stats(group, value)
            for name, val in stats.items():
                row[f"{value}_{name}"] = val
        row["iterations_median"] = float(np.median(group.iterations))
        row["iterations_min"] = int(group.iterations.min())
        row["iterations_max"] = int(group.iterations.max())
        row["true_relative_residual_max"] = float(group.true_relative_residual.max())
        row["all_converged"] = bool(group.converged.all())
        row["repeat_count"] = int(len(group))
        rows.append(row)
    return pd.DataFrame(rows)


def figure_b(timing: pd.DataFrame, out: Path) -> None:
    agg = aggregate_repeats(timing, ["n", "epsilon", "solver"])
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2), sharex=True)
    for ax, metric, title in zip(axes, ["total_seconds", "solve_seconds"], ["Total time", "Solve-only time"]):
        for n, color in [(256, "#1b9e77"), (512, "#d95f02")]:
            for solver, ls in [("cg", "-"), ("line_pcg", "--")]:
                sub = agg[(agg.n == n) & (agg.solver == solver)].sort_values("epsilon")
                if sub.empty:
                    continue
                ax.errorbar(sub.epsilon, sub[f"{metric}_median"],
                            yerr=[sub[f"{metric}_median"] - sub[f"{metric}_q1"],
                                  sub[f"{metric}_q3"] - sub[f"{metric}_median"]],
                            color=color, ls=ls, marker="o", capsize=3,
                            label=f"n={n}, {SOLVER_LABEL[solver]}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\varepsilon$")
        ax.set_title(title)
        ax.grid(True, which="major", alpha=0.25)
    axes[0].set_ylabel("seconds; median with IQR")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle("Time to a verified solution (seven repeats; IQR bars)", y=1.02)
    fig.tight_layout()
    save_figure(fig, out / "figure_B_verified_solution_time")
    agg.to_csv(out / "figure_B_algorithm_timing_summary.csv", index=False)


def figure_c(rep: pd.DataFrame, out: Path) -> None:
    agg = aggregate_repeats(rep, ["n", "epsilon", "representation", "variant", "solver"])
    configs = [
        ("csr", "baseline", "cg", "CSR CG"),
        ("csr", "baseline", "line_pcg", "CSR line-PCG"),
        ("matrix_free", "baseline", "cg", "MF CG"),
        ("matrix_free", "baseline", "line_pcg", "MF line-PCG"),
        ("matrix_free", "reduced_copy", "line_pcg", "MF line-PCG reduced-copy"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.3), sharey=False)
    plot_eps = [1e-4, 1e-2, 1.0]
    x = np.arange(len(plot_eps))
    width = 0.15
    for ax, n in zip(axes, [256, 512]):
        for idx, (representation, variant, solver, label) in enumerate(configs):
            sub = agg[(agg.n == n) & (agg.representation == representation) &
                      (agg.variant == variant) & (agg.solver == solver)].set_index("epsilon")
            y = [sub.loc[e, "total_seconds_median"] if e in sub.index else np.nan for e in plot_eps]
            ax.bar(x + (idx - 2) * width, y, width=width, label=label,
                   color=REP_STYLE[representation], alpha=0.45 + idx * 0.1,
                   edgecolor="#333333", linewidth=0.4)
        ax.set_title(f"n={n}")
        ax.set_xticks(x, [f"{e:g}" for e in plot_eps])
        ax.set_yscale("log")
        ax.set_xlabel(r"$\varepsilon$")
        ax.grid(True, axis="y", alpha=0.25)
    axes[0].set_ylabel("Total seconds; median of seven repeats")
    axes[-1].legend(frameon=False, fontsize=7, loc="best")
    fig.suptitle("Operator representation and reduced-copy comparison", y=1.02)
    fig.tight_layout()
    save_figure(fig, out / "figure_C_operator_representation")
    agg.to_csv(out / "figure_C_operator_representation_summary.csv", index=False)


def figure_d(scaling: pd.DataFrame, out: Path) -> None:
    agg = aggregate_repeats(scaling, ["n", "epsilon", "threads", "implementation"])
    rows = []
    for (n, eps), group in agg.groupby(["n", "epsilon"]):
        omp = group[group.implementation.str.startswith("openmp_")].copy()
        if omp.empty or not (omp.threads == 1).any():
            continue
        base = omp[omp.threads == 1].iloc[0]["total_seconds_median"]
        for _, row in omp.iterrows():
            speedup = base / row.total_seconds_median
            rows.append({**row.to_dict(), "speedup": speedup, "efficiency": speedup / row.threads})
    speed = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True)
    for col, eps in enumerate([1e-4, 1e-2]):
        for n, color in zip([128, 256, 512, 1024], ["#1b9e77", "#7570b3", "#d95f02", "#e7298a"]):
            sub = speed[(speed.epsilon == eps) & (speed.n == n)].sort_values("threads")
            if sub.empty: continue
            axes[0, col].plot(sub.threads, sub.speedup, marker="o", lw=1.5, color=color, label=f"n={n}")
            axes[1, col].plot(sub.threads, sub.efficiency, marker="o", lw=1.5, color=color, label=f"n={n}")
        axes[0, col].plot(THREADS, THREADS, "k--", lw=1, label="ideal" if col == 1 else None)
        axes[1, col].axhline(1.0, color="k", ls="--", lw=1, label="ideal" if col == 1 else None)
        axes[0, col].set_title(rf"$\varepsilon={eps:g}$")
        for row in [0, 1]:
            axes[row, col].set_xticks(THREADS)
            axes[row, col].grid(True, alpha=0.25)
            axes[row, col].set_xlabel("OpenMP threads")
    axes[0, 0].set_ylabel(r"$S(p)=T_{OMP1}/T_{OMPp}$")
    axes[1, 0].set_ylabel(r"$E(p)=S(p)/p$")
    axes[0, 1].legend(frameon=False, fontsize=8)
    fig.suptitle("Strong scaling of matrix-free reduced-copy line-PCG", y=0.995)
    fig.tight_layout()
    save_figure(fig, out / "figure_D_openmp_strong_scaling")
    speed.to_csv(out / "figure_D_openmp_scaling_summary.csv", index=False)
    solve = aggregate_repeats(scaling, ["n", "epsilon", "threads", "implementation"])
    solve.to_csv(out / "figure_D_openmp_scaling_total_summary.csv", index=False)


def profiling_table(root: Path) -> pd.DataFrame:
    rows = []
    phase = "profiling"
    schedule = phase_schedule(phase, root)
    for p in sorted((root / phase / "records").glob("*.json")):
        data = read_json(p)
        rel = str(p.relative_to(ROOT))
        context = schedule.get(rel, {})
        for solver, solver_data in data.get("solvers", {}).items():
            result = solver_data["timed_results"][0]["result"]
            metrics = result.get("metrics", {})
            solve = float(solver_data["timed_results"][0].get("time_seconds", math.nan))
            module_values = {
                "operator": float(metrics.get("operator_apply_seconds", 0.0)),
                "preconditioner": float(metrics.get("preconditioner_apply_seconds", 0.0)),
                "dot_reduction": float(metrics.get("dot_reduction_seconds", 0.0)),
                "vector_updates": float(metrics.get("vector_update_seconds", 0.0)),
                "true_residual_verification": float(metrics.get("true_residual_verification_seconds", 0.0)),
            }
            unclassified = solve - sum(module_values.values())
            rows.append({
                "n": int(data["n"]), "epsilon": float(data["epsilon"]),
                "threads": int(context.get("threads", data.get("requested_threads", 1))),
                "profile": bool(context.get("profile_state", False)),
                "solver": solver, "solve_seconds": solve,
                **module_values, "unclassified": unclassified,
                "source_file": rel,
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        for col in ["operator", "preconditioner", "dot_reduction", "vector_updates", "true_residual_verification", "unclassified"]:
            df[f"{col}_share"] = df[col] / df.solve_seconds
    return df


def figure_e(profile: pd.DataFrame, out: Path) -> None:
    on = profile[profile.profile].copy()
    on["label"] = on.apply(lambda r: f"n{int(r.n)}\n{r.threads}T", axis=1)
    categories = ["operator", "preconditioner", "dot_reduction", "vector_updates", "true_residual_verification", "unclassified"]
    labels = ["operator", "preconditioner", "dot/reduction", "vector updates", "true residual", "unclassified"]
    colors = ["#4c78a8", "#f58518", "#e45756", "#72b7b2", "#54a24b", "#bdbdbd"]
    fig, ax = plt.subplots(figsize=(13.0, 5.2))
    x = np.arange(len(on))
    bottom = np.zeros(len(on))
    for category, label, color in zip(categories, labels, colors):
        values = on[category].to_numpy()
        ax.bar(x, values, bottom=bottom, color=color, label=label, width=0.75)
        bottom += values
    ax.set_xticks(x, on.label, fontsize=8)
    ax.set_ylabel("seconds within complete solve")
    ax.set_title("Profiling breakdown; denominator is complete solve time")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    save_figure(fig, out / "figure_E_profiling_breakdown")
    profile.to_csv(out / "figure_E_profiling_absolute_and_shares.csv", index=False)


def figure_f(cumulative: pd.DataFrame, out: Path) -> None:
    agg = aggregate_repeats(cumulative, ["n", "epsilon", "chain_label"])
    labels = ["A_csr_cg_serial", "B_csr_line_serial", "C_mf_line_serial",
              "D_mf_line_reduced_serial", "E_mf_line_reduced_omp1",
              "F_mf_line_reduced_omp4", "G_mf_line_reduced_omp12"]
    display_labels = ["A", "B", "C", "D", "E", "F", "G"]
    agg["order"] = agg.chain_label.map({label: i for i, label in enumerate(labels)})
    agg = agg.sort_values(["epsilon", "order"])
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    for eps, color in [(1e-4, "#1b9e77"), (1e-2, "#d95f02")]:
        sub = agg[agg.epsilon == eps].sort_values("order")
        if sub.empty: continue
        x = sub.order.to_numpy()
        total = sub.total_seconds_median.to_numpy()
        axes[0].plot(x, total, marker="o", lw=1.7, color=color, label=rf"$\varepsilon={eps:g}$")
        axes[1].plot(x, total[0] / total, marker="o", lw=1.7, color=color, label=rf"$\varepsilon={eps:g}$")
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[0].set_ylabel("Total seconds; median of seven repeats")
    axes[1].set_ylabel("Cumulative speedup from A")
    for ax in axes:
        ax.set_xticks(range(len(labels)), display_labels)
        ax.grid(True, axis="y", alpha=0.25)
        ax.set_xlabel("chain stage")
        ax.legend(frameon=False)
    axes[0].set_title("Measured total by optimisation stage")
    axes[1].set_title("Cumulative gain; OMP-4 and OMP-12 are alternatives")
    fig.suptitle("Cumulative optimisation chain at n=512", y=1.02)
    fig.tight_layout()
    save_figure(fig, out / "figure_F_cumulative_optimisation")
    agg.to_csv(out / "figure_F_cumulative_summary.csv", index=False)


def theoretical_cost_table(out: Path) -> None:
    rows = [
        {"component": "CSR SpMV (interior row; no row-pointer reuse)", "flops_per_interior_point": 10, "logical_bytes_per_point": 116, "arithmetic_intensity_flops_per_byte": 10 / 116, "notes": "Five values, five int32 column indices, five input-vector reads, one output write and two int32 row-pointer reads; N=n^2 algebraic rows."},
        {"component": "CSR SpMV (interior row; shared endpoint pointer ideal)", "flops_per_interior_point": 10, "logical_bytes_per_point": 112, "arithmetic_intensity_flops_per_byte": 10 / 112, "notes": "Ideal logical reuse of one adjacent row-pointer endpoint; not a measurement of cache or DRAM reuse."},
        {"component": "matrix-free stencil (interior point)", "flops_per_interior_point": 8, "logical_bytes_per_point": 48, "arithmetic_intensity_flops_per_byte": 8 / 48, "notes": "One diagonal product, four neighbour subtractions including epsilon scaling, and the final inv_h2 multiply; five input doubles and one output double."},
        {"component": "dot/reduction (same vector)", "flops_per_interior_point": 2, "logical_bytes_per_point": 8, "arithmetic_intensity_flops_per_byte": 2 / 8, "notes": "One vector stream; reduction and synchronisation are not isolated by hardware counters."},
        {"component": "dot/reduction (distinct vectors)", "flops_per_interior_point": 2, "logical_bytes_per_point": 16, "arithmetic_intensity_flops_per_byte": 2 / 16, "notes": "Two logical vector streams; actual cache/DRAM traffic is not measured."},
        {"component": "vector update", "flops_per_interior_point": 2, "logical_bytes_per_point": 24, "arithmetic_intensity_flops_per_byte": 2 / 24, "notes": "Two vector reads and one updated-vector write; no allocation or write-allocate traffic assumed."},
        {"component": "line Thomas apply (reduced-copy, n=512)", "flops_per_interior_point": 5 - 4 / 512, "logical_bytes_per_point": 64 - 32 / 512, "arithmetic_intensity_flops_per_byte": (5 - 4 / 512) / (64 - 32 / 512), "notes": "Source-level forward/back substitution estimate under the stated coefficient-read assumptions."},
        {"component": "line Thomas apply (baseline copy overhead, n=512)", "flops_per_interior_point": 5 - 4 / 512, "logical_bytes_per_point": 80 - 32 / 512, "arithmetic_intensity_flops_per_byte": (5 - 4 / 512) / (80 - 32 / 512), "notes": "Reduced-copy estimate plus one logical input read and one output write; no heap allocation assumed."},
    ]
    pd.DataFrame(rows).to_csv(out / "theoretical_cost_model.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sc1_hpc_formal_v2_analysis.json")
    args = parser.parse_args()
    config = read_json(ROOT / args.config)
    out = ROOT / config["output_root"]
    figures = out / "figures"
    out.mkdir(parents=True, exist_ok=True)

    formal = ROOT / config["formal_root"]
    extension = ROOT / config["extension_root"]

    original_scan = load_phase_rows("algorithm_scan", formal)
    ext_schedule = {}
    ext_schedule_path = extension / "schedule.json"
    if ext_schedule_path.exists():
        ext_data = read_json(ext_schedule_path)
        ext_schedule = {item["output"]: item for item in ext_data.get("new_records", []) if "output" in item}
    extension_new = [row for p in sorted((extension / "records").glob("*.json"))
                     for row in record_rows(p, "algorithm_scan_extension", "new", ext_schedule)]
    reused = []
    reuse_manifest = read_json(extension / "schedule.json")
    for item in reuse_manifest.get("reused_records", []):
        p = ROOT / item["source"]
        reused.extend(record_rows(p, "algorithm_scan_extension", "reused", phase_schedule("n1024_pilot", formal)))
    scan = pd.DataFrame(original_scan + extension_new + reused)
    scan = scan.sort_values(["n", "epsilon", "solver", "source_kind"])
    save_table(scan, out / "algorithm_scan_complete.csv")

    timing = pd.DataFrame(load_phase_repeats("algorithm_timing", formal))
    representation = pd.DataFrame(load_phase_repeats("representation", formal))
    scaling = pd.DataFrame(load_phase_repeats("scaling", formal))
    cumulative = pd.DataFrame(load_phase_repeats("cumulative_chain", formal))
    for name, df in [("algorithm_timing_repeats.csv", timing), ("representation_repeats.csv", representation), ("scaling_repeats.csv", scaling), ("cumulative_repeats.csv", cumulative)]:
        save_table(df, out / name)
    profile = profiling_table(formal)
    save_table(profile, out / "profiling_breakdown.csv")

    rejection_rows = []
    for _, row in pd.concat([scan], ignore_index=True).iterrows():
        if row.rejected_candidate_count:
            rejection_rows.append(row.to_dict())
    for df in [timing, representation, scaling, cumulative]:
        for _, row in df[df.rejected_candidate_count > 0].iterrows():
            rejection_rows.append(row.to_dict())
    save_table(pd.DataFrame(rejection_rows), out / "rejected_candidates.csv")

    figure_a(scan, figures)
    figure_b(timing, figures)
    figure_c(representation, figures)
    figure_d(scaling, figures)
    figure_e(profile, figures)
    figure_f(cumulative, figures)
    theoretical_cost_table(out)

    audit = read_json(formal / "audit.json")
    ext_prov = read_json(extension / "provenance.json")
    summary = {
        "script": "src/analyze_sc1_hpc_formal_v2.py",
        "config": args.config,
        "solver_execution": False,
        "formal_audit": audit,
        "extension_provenance": ext_prov,
        "algorithm_scan_complete_records": int(len(scan)),
        "algorithm_scan_expected_records": 60,
        "algorithm_scan_new_records": int(sum(scan.source_kind == "new")),
        "algorithm_scan_reused_records": int(sum(scan.source_kind == "reused")),
        "rejected_candidates_in_complete_scan": int((scan.rejected_candidate_count > 0).sum()),
        "analysis_outputs": sorted(str(p.relative_to(ROOT)) for p in out.rglob("*") if p.is_file()),
        "cost_model_scope": "Analytic operation/access estimates only; no measured bandwidth or hardware counters.",
    }
    (out / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ["algorithm_scan_complete_records", "algorithm_scan_new_records", "algorithm_scan_reused_records", "rejected_candidates_in_complete_scan"]}, indent=2))


if __name__ == "__main__":
    main()
