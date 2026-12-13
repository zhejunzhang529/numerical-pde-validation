"""Generate the SC1 HPC candidate figures and theory tables from saved CSVs.

The script performs no solver calls. It reads the saved V2 analysis tables,
computes medians, IQRs, speedups, cumulative ratios and a source-level
operation/access model, then writes candidate-only outputs below the configured
output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EPS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
THREADS = [1, 2, 4, 6, 8, 12]
COLORS = {
    "cg": "#1f4e79",
    "jacobi_pcg": "#6b7280",
    "line_pcg": "#c45a2a",
    "operator": "#4e79a7",
    "preconditioner": "#e15759",
    "dot_reduction": "#59a14f",
    "vector_updates": "#f28e2b",
    "true_residual_verification": "#b07aa1",
    "unclassified": "#9d9d9d",
}
plt.rcParams.update({
    "font.family": "DejaVu Serif",
    # The PDF embeds each figure at slightly below its native width.  These
    # values keep the effective axis/tick/legend text close to 8--10 pt.
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.color": "#d9dee7",
    "grid.linewidth": 0.55,
    "grid.alpha": 0.75,
})


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_figure(fig: plt.Figure, out: Path, stem: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    # Keep a small outer pad so rotated axis labels survive tight bounding-box
    # export in both the standalone review figures and the embedded report.
    save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.08}
    fig.savefig(out / f"{stem}.svg", **save_kwargs)
    fig.savefig(out / f"{stem}.pdf", **save_kwargs)
    fig.savefig(out / f"{stem}.png", dpi=220, **save_kwargs)
    plt.close(fig)


def epsilon_axis(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ax.set_xticks(EPS)
    ax.set_xticklabels([r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1$"])
    ax.set_xlabel(r"anisotropy $\varepsilon$")


def quantiles(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(["n", "epsilon", "solver"]):
        vals = group[value].astype(float)
        rows.append({
            "n": int(keys[0]), "epsilon": float(keys[1]), "solver": keys[2],
            "median": vals.median(), "q25": vals.quantile(0.25),
            "q75": vals.quantile(0.75), "count": len(vals),
        })
    return pd.DataFrame(rows)


def figure_1(scan: pd.DataFrame, timing: pd.DataFrame, out: Path) -> None:
    scan = scan[(scan.n == 512) & scan.epsilon.isin(EPS)]
    timing = timing[(timing.n == 512) & timing.epsilon.isin(EPS)]
    timing = timing[(timing.representation == "matrix_free") &
                    (timing.variant == "baseline") &
                    (timing.implementation == "serial_cpp")]
    tg = quantiles(timing, "total_seconds")
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 1.65))
    # The long vertical labels need a little more canvas on the left so that
    # they remain intact in the standalone tight-bbox export.
    fig.subplots_adjust(left=0.19, right=0.985, bottom=0.28, top=0.84, wspace=0.30)
    cg = scan[scan.solver == "cg"].sort_values("epsilon")
    line = scan[scan.solver == "line_pcg"].sort_values("epsilon")
    axes[0].plot(cg.epsilon, cg.iterations, marker="o", ms=4.2, lw=1.6,
                 color=COLORS["cg"], label="CG / Jacobi-PCG")
    axes[0].plot(line.epsilon, line.iterations, marker="s", ms=3.9, lw=1.6,
                 ls="--", color=COLORS["line_pcg"], label="Line-PCG")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Iterations", labelpad=2)
    axes[0].set_title("(a) Convergence")
    epsilon_axis(axes[0])
    axes[0].legend(frameon=False, loc="best")
    for solver in ["cg", "line_pcg"]:
        d = tg[tg.solver == solver].sort_values("epsilon")
        axes[1].errorbar(d.epsilon, d["median"],
                         yerr=[d["median"] - d.q25, d.q75 - d["median"]],
                         marker="o" if solver == "cg" else "s", ms=4.2,
                         ls="-" if solver == "cg" else "--", lw=1.6,
                         capsize=2.0, color=COLORS[solver],
                         label="CG" if solver == "cg" else "Line-PCG")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Total time (s)", labelpad=2)
    axes[1].set_title("(b) Time to verified solution")
    epsilon_axis(axes[1])
    axes[1].legend(frameon=False, loc="best")
    save_figure(fig, out, "figure_1_algorithm_and_time")

    convergence_summary = scan.copy()
    convergence_summary["display_group"] = np.where(
        convergence_summary.solver.isin(["cg", "jacobi_pcg"]),
        "CG / Jacobi-PCG", "Line-PCG")
    convergence_summary.to_csv(out / "figure_1_convergence_summary.csv", index=False)
    timing_summary = tg.copy()
    timing_summary.to_csv(out / "figure_1_timing_summary.csv", index=False)


def figure_2(scaling: pd.DataFrame, out: Path) -> None:
    d = scaling[(scaling.epsilon == 1e-2) & (scaling.n.isin([128, 256, 512, 1024])) &
                (scaling.solver == "line_pcg") &
                (scaling.representation == "matrix_free") &
                (scaling.variant == "reduced_copy") &
                (scaling.implementation.str.startswith("openmp_"))]
    rows = []
    for n, group in d.groupby("n"):
        med = group.groupby("threads").total_seconds.median()
        base = float(med.loc[1])
        for p, t in med.items():
            rows.append({"n": int(n), "threads": int(p), "total_median_seconds": float(t),
                         "speedup_openmp1": base / float(t),
                         "efficiency": base / float(t) / int(p)})
    summary = pd.DataFrame(rows).sort_values(["n", "threads"])
    summary.to_csv(out / "figure_2_openmp_scaling.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 1.70))
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.28, top=0.74, wspace=0.28)
    palette = {128: "#0072B2", 256: "#E69F00", 512: "#009E73", 1024: "#D55E00"}
    markers = {128: "o", 256: "s", 512: "^", 1024: "D"}
    handles = []
    for n in [128, 256, 512, 1024]:
        g = summary[summary.n == n]
        line0, = axes[0].plot(g.threads, g.speedup_openmp1, marker=markers[n], ms=4.2,
                              lw=1.5, color=palette[n], label=rf"$n={n}$")
        axes[1].plot(g.threads, g.efficiency, marker=markers[n], ms=4.2,
                     lw=1.5, color=palette[n], label=rf"$n={n}$")
        handles.append(line0)
    ideal0, = axes[0].plot(THREADS, THREADS, "--", color="#777777", lw=1.0, label="ideal")
    ideal1 = axes[1].axhline(1.0, ls="--", color="#777777", lw=1.0, label="ideal")
    handles.append(ideal0)
    axes[0].set_title("(a) Strong scaling")
    axes[0].set_ylabel(r"Speedup, $S(p)$")
    axes[1].set_title("(b) Parallel efficiency")
    axes[1].set_ylabel(r"Efficiency, $E(p)$")
    for ax in axes:
        ax.set_xlabel("OpenMP threads")
        ax.set_xticks(THREADS)
        ax.set_ylim(bottom=0)
    fig.legend(handles, [h.get_label() for h in handles], frameon=False,
               ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               handlelength=2.0, columnspacing=1.0)
    save_figure(fig, out, "figure_2_openmp_scaling")


def figure_e(profiling: pd.DataFrame, out: Path) -> None:
    d = profiling[profiling.profile].copy()
    modules = ["operator", "preconditioner", "dot_reduction", "vector_updates",
               "true_residual_verification", "unclassified"]
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.5), constrained_layout=True)
    for ax, (keys, group) in zip(axes.flat, d.groupby(["n", "epsilon"], sort=True)):
        group = group.sort_values("threads")
        bottom = np.zeros(len(group))
        labels = [str(int(x)) for x in group.threads]
        for module in modules:
            vals = group[f"{module}_share"].to_numpy()
            ax.bar(labels, vals, bottom=bottom, color=COLORS[module], label=module.replace("_", " "))
            bottom += vals
        ax.set_ylim(0, 1)
        ax.set_title(f"n={int(keys[0])}, $\\varepsilon$={keys[1]:g}")
        ax.set_xlabel("threads")
        ax.set_ylabel("share of complete solve")
        ax.yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    save_figure(fig, out, "figure_E_profiling_shares")
    d.to_csv(out / "figure_E_profiling_share_data.csv", index=False)

    abs_rows = []
    for _, r in d.iterrows():
        for module in modules:
            abs_rows.append({"n": int(r.n), "epsilon": float(r.epsilon), "threads": int(r.threads),
                             "module": module, "seconds": float(r[module])})
    abs_data = pd.DataFrame(abs_rows)
    abs_data.to_csv(out / "figure_E_profiling_absolute.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.0, 3.6), constrained_layout=True)
    for (n, eps), group in abs_data.groupby(["n", "epsilon"], sort=True):
        label = f"n={int(n)}, eps={eps:g}"
        total = d[(d.n == n) & (d.epsilon == eps)].sort_values("threads").solve_seconds.to_numpy()
        ax.plot([int(t) for t in sorted(group.threads.unique())], total, marker="o", lw=1.5, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("threads")
    ax.set_ylabel("complete solve time (s)")
    ax.set_title("Profiling cases: absolute solve time")
    ax.legend(frameon=False, ncol=2)
    save_figure(fig, out, "figure_E_profiling_absolute")


def figure_c(representation: pd.DataFrame, out: Path) -> None:
    d = representation[(representation.n == 512) & (representation.epsilon == 1e-4)]
    d = d[d.solver.isin(["cg", "line_pcg"])]
    summary = d.groupby(["solver", "representation", "variant"], as_index=False).total_seconds.median()
    summary["label"] = summary.apply(lambda r: {
        ("cg", "csr", "baseline"): "CSR CG",
        ("cg", "matrix_free", "baseline"): "Matrix-free CG",
        ("line_pcg", "csr", "baseline"): "CSR line-PCG",
        ("line_pcg", "matrix_free", "baseline"): "Matrix-free line-PCG",
        ("line_pcg", "matrix_free", "reduced_copy"): "Reduced-copy line-PCG",
    }.get((r.solver, r.representation, r.variant), f"{r.representation} {r.solver}"), axis=1)
    summary.to_csv(out / "figure_C_representation_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.5, 3.5), constrained_layout=True)
    summary = summary.sort_values(["solver", "representation", "variant"])
    colors = ["#2f5597" if s == "cg" else "#c45a2a" for s in summary.solver]
    ax.bar(np.arange(len(summary)), summary.total_seconds, color=colors)
    ax.set_xticks(np.arange(len(summary)))
    ax.set_xticklabels(summary.label, rotation=25, ha="right")
    ax.set_ylabel("total time (s), median")
    ax.set_title("Representation and reduced-copy comparison: n=512, $\\varepsilon=10^{-4}$")
    save_figure(fig, out, "figure_C_representation_clean")


def figure_f(cumulative: pd.DataFrame, out: Path) -> None:
    labels = ["CSR CG\nserial", "CSR line-PCG", "Matrix-free\nline-PCG",
              "Reduced-copy\nserial", "OpenMP-1", "OpenMP-4", "OpenMP-12"]
    chain_labels = ["A_csr_cg_serial", "B_csr_line_serial", "C_mf_line_serial",
                    "D_mf_line_reduced_serial", "E_mf_line_reduced_omp1",
                    "F_mf_line_reduced_omp4", "G_mf_line_reduced_omp12"]
    rows = []
    for eps, group in cumulative.groupby("epsilon"):
        med = group.groupby("chain_label").total_seconds.median()
        base = float(med[chain_labels[0]])
        for label, chain in zip(labels, chain_labels):
            t = float(med[chain])
            rows.append({"epsilon": float(eps), "chain_label": chain, "display_label": label.replace("\n", " "),
                         "median_total_seconds": t, "cumulative_speedup_vs_csr_cg": base / t})
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "figure_F_cumulative_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.0, 3.6), constrained_layout=True)
    x = np.arange(len(chain_labels))
    for eps, group in summary.groupby("epsilon"):
        group = group.set_index("chain_label").loc[chain_labels]
        ax.plot(x, group.median_total_seconds, marker="o", lw=1.7, label=f"$\\varepsilon$={eps:g}")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("total time (s), median")
    ax.set_title("Cumulative optimisation chain; OpenMP-4 and OpenMP-12 are alternatives")
    ax.legend(frameon=False)
    save_figure(fig, out, "figure_F_cumulative_clean")


def cumulative_table_fragment(cumulative: pd.DataFrame, out: Path) -> None:
    """Generate the report table from full-precision cumulative records."""
    chain_labels = [
        ("CSR CG", "A_csr_cg_serial"),
        ("CSR line", "B_csr_line_serial"),
        ("MF line", "C_mf_line_serial"),
        ("Reduced", "D_mf_line_reduced_serial"),
        ("OMP-1", "E_mf_line_reduced_omp1"),
        ("OMP-4", "F_mf_line_reduced_omp4"),
        ("OMP-12", "G_mf_line_reduced_omp12"),
    ]
    rows = []
    for eps, group in cumulative.groupby("epsilon"):
        med = group.groupby("chain_label").total_seconds.median()
        base = float(med["A_csr_cg_serial"])
        rows.append((float(eps), [base / float(med[chain]) for _, chain in chain_labels]))
    rows.sort()
    def eps_tex(value: float) -> str:
        if value == 1e-4:
            return r"$10^{-4}$"
        if value == 1e-2:
            return r"$10^{-2}$"
        return rf"${value:g}$"
    lines = [
        r"\begin{center}",
        r"\captionof{table}{Cumulative speedup relative to serial CSR CG at $n=512$.}",
        r"\fontsize{8.5pt}{10pt}\selectfont",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"$\varepsilon$ & CSR CG & CSR line & MF line & Reduced & OMP-1 & OMP-4 & OMP-12\\",
        r"\midrule",
    ]
    for eps, values in rows:
        lines.append(eps_tex(eps) + " & " + " & ".join(f"{v:.2f}" for v in values) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    (out / "table_1_cumulative_speedup.tex").write_text("\n".join(lines) + "\n")


def cost_model(out: Path) -> None:
    n = 512.0
    rows = [
        {
            "component": "CSR SpMV (interior row; no row-pointer reuse)", "flops_per_interior_point": 10,
            "logical_loads_per_point": "5 input-vector values",
            "logical_stores_per_point": "1 output value",
            "coefficient_or_index_accesses_per_point": "5 double values + 5 int32 column indices + 2 int32 row-pointer reads",
            "logical_bytes_per_point": 116,
            "arithmetic_intensity_flops_per_byte": 10 / 116,
            "assumptions": "N=n^2 algebraic rows; five nonzeros; 5 products plus 5 accumulations; double=8 B and int32=4 B; both row-pointer reads charged to each row.",
            "potential_reuse": "Adjacent rows share an endpoint pointer in an ideal logical-reuse model; values, indices and input entries may also be reused by cache; not measured.",
            "limitations": "Logical accesses are not DRAM traffic; boundary rows have fewer nonzeros.",
        },
        {
            "component": "CSR SpMV (interior row; shared endpoint pointer)", "flops_per_interior_point": 10,
            "logical_loads_per_point": "5 input-vector values",
            "logical_stores_per_point": "1 output value",
            "coefficient_or_index_accesses_per_point": "5 double values + 5 int32 column indices + 1 effective int32 row-pointer read",
            "logical_bytes_per_point": 112,
            "arithmetic_intensity_flops_per_byte": 10 / 112,
            "assumptions": "Same five-nonzero interior row; adjacent CSR rows share one endpoint pointer in the ideal logical model, reducing two int32 reads to one effective read per row.",
            "potential_reuse": "This is an access-count lower estimate, not a cache or DRAM measurement.",
            "limitations": "Boundary rows and actual CSR implementation behaviour differ from the ideal shared-pointer count.",
        },
        {
            "component": "Matrix-free five-point stencil (interior point)", "flops_per_interior_point": 8,
            "logical_loads_per_point": "5 input-vector values",
            "logical_stores_per_point": "1 output value",
            "coefficient_or_index_accesses_per_point": "No coefficient/index arrays; scalar constants assumed register-resident",
            "logical_bytes_per_point": 48,
            "arithmetic_intensity_flops_per_byte": 8 / 48,
            "assumptions": "One diagonal multiply, two horizontal subtractions, two epsilon-scaled vertical subtractions and one h^-2 multiply; FMA convention counts each multiply-add as two FLOPs.",
            "potential_reuse": "Neighbour values can be reused across adjacent stencil points; not measured.",
            "limitations": "Boundary branches and compiler fusion are not represented by one interior-point count.",
        },
        {
            "component": "Dot: r dot r",
            "flops_per_interior_point": 2,
            "logical_loads_per_point": "1 vector value",
            "logical_stores_per_point": "Reduction state only; no per-point store",
            "coefficient_or_index_accesses_per_point": "None",
            "logical_bytes_per_point": 8,
            "arithmetic_intensity_flops_per_byte": 2 / 8,
            "assumptions": "The same vector is read once; reduction state and final scalar are excluded from per-point bytes.",
            "potential_reuse": "Partial sums may stay in registers or local reduction storage.",
            "limitations": "Reduction synchronisation is not isolated by hardware counters.",
        },
        {
            "component": "Dot: a dot b (distinct vectors)", "flops_per_interior_point": 2,
            "logical_loads_per_point": "2 vector values",
            "logical_stores_per_point": "Reduction state only; no per-point store",
            "coefficient_or_index_accesses_per_point": "None",
            "logical_bytes_per_point": 16,
            "arithmetic_intensity_flops_per_byte": 2 / 16,
            "assumptions": "Two distinct vector streams; source-level multiply plus accumulation.",
            "potential_reuse": "Input streams may be cache-resident; not measured.",
            "limitations": "Reduction overhead and memory hierarchy are not represented by the logical count.",
        },
        {
            "component": "Vector update", "flops_per_interior_point": 2,
            "logical_loads_per_point": "left and right vector values",
            "logical_stores_per_point": "1 updated left value",
            "coefficient_or_index_accesses_per_point": "Scalar alpha assumed register-resident",
            "logical_bytes_per_point": 24,
            "arithmetic_intensity_flops_per_byte": 2 / 24,
            "assumptions": "One multiply and one add/subtract, matching vector_update.",
            "potential_reuse": "Vector streams may be cached; no fusion is assumed.",
            "limitations": "Does not include allocation or write-allocate traffic.",
        },
        {
            "component": "Line Thomas apply (reduced-copy, n=512)", "flops_per_interior_point": 5 - 4 / n,
            "logical_loads_per_point": 4 - 3 / n,
            "logical_stores_per_point": 2 - 1 / n,
            "coefficient_or_index_accesses_per_point": 2 - 1 / n + 1 / n,
            "logical_bytes_per_point": 64 - 32 / n,
            "arithmetic_intensity_flops_per_byte": (5 - 4 / n) / (64 - 32 / n),
            "assumptions": "Forward/back substitution source count: 5n-4 FLOPs per line; inverse pivots and upper primes loaded once per use; off reused as a scalar.",
            "potential_reuse": "Line coefficients are reused across rows; output dependencies are sequential within a line.",
            "limitations": "Numeric values use n=512; cache, vectorisation and thread scheduling are unmeasured.",
        },
        {
            "component": "Line Thomas apply (baseline copy overhead, n=512)", "flops_per_interior_point": 5 - 4 / n,
            "logical_loads_per_point": 5 - 3 / n,
            "logical_stores_per_point": 3 - 1 / n,
            "coefficient_or_index_accesses_per_point": 2 - 1 / n + 1 / n,
            "logical_bytes_per_point": 80 - 32 / n,
            "arithmetic_intensity_flops_per_byte": (5 - 4 / n) / (80 - 32 / n),
            "assumptions": "Reduced-copy row is augmented by one input load and one output store for the explicit baseline copy.",
            "potential_reuse": "The copy may be affected by cache and compiler behaviour; no allocation is assumed.",
            "limitations": "This is a logical extra-stream estimate, not a measured allocation or DRAM cost.",
        },
    ]
    pd.DataFrame(rows).to_csv(out / "theoretical_cost_model_candidate.csv", index=False)


def candidate_summary(scan: pd.DataFrame, timing: pd.DataFrame, scaling: pd.DataFrame,
                      profiling: pd.DataFrame, representation: pd.DataFrame,
                      cumulative: pd.DataFrame, out: Path) -> None:
    """Write an auditable scalar summary alongside the derived figures.

    All values are recomputed from the saved analysis tables.  This file is
    intentionally separate from the formal result records and contains no
    solver output.
    """
    def median_row(frame: pd.DataFrame, **keys: object) -> float:
        mask = np.ones(len(frame), dtype=bool)
        for key, value in keys.items():
            mask &= frame[key].to_numpy() == value
        return float(frame.loc[mask, "total_seconds"].median())

    serial_t = median_row(
        timing, n=512, epsilon=1e-4, solver="cg",
        representation="matrix_free", variant="baseline", implementation="serial_cpp")
    line_t = median_row(
        timing, n=512, epsilon=1e-4, solver="line_pcg",
        representation="matrix_free", variant="baseline", implementation="serial_cpp")
    serial_iso_t = median_row(
        timing, n=512, epsilon=1.0, solver="cg",
        representation="matrix_free", variant="baseline", implementation="serial_cpp")
    line_iso_t = median_row(
        timing, n=512, epsilon=1.0, solver="line_pcg",
        representation="matrix_free", variant="baseline", implementation="serial_cpp")

    prof = profiling[(profiling.n == 512) & (profiling.epsilon == 1e-2) &
                     (profiling.threads.isin([1, 12]))].copy()
    prof_shares = {
        str(int(row.threads)): {
            "preconditioner": float(row.preconditioner_share),
            "dot_reduction": float(row.dot_reduction_share),
            "denominator": "complete solve seconds",
        }
        for row in prof.itertuples()
    }

    rep = representation[(representation.n == 512) & (representation.epsilon == 1e-4) &
                         (representation.solver == "line_pcg") &
                         (representation.representation == "matrix_free")]
    rep_medians = {
        str(row.variant): float(row.total_seconds)
        for row in rep.groupby("variant")["total_seconds"].median().reset_index().itertuples()
    }

    cumulative_rows = []
    for eps, group in cumulative.groupby("epsilon"):
        med = group.groupby("chain_label").total_seconds.median()
        base = float(med["A_csr_cg_serial"])
        cumulative_rows.append({
            "epsilon": float(eps),
            "speedup_vs_serial_csr_cg": {
                label: base / float(med[label]) for label in [
                    "A_csr_cg_serial", "B_csr_line_serial", "C_mf_line_serial",
                    "D_mf_line_reduced_serial", "E_mf_line_reduced_omp1",
                    "F_mf_line_reduced_omp4", "G_mf_line_reduced_omp12",
                ]
            },
        })

    payload = {
        "scope": "saved-result analysis only; no solver execution or new timing",
        "formal_source_sha256": "0479154917601995822f28595cd28aa7d6afd5e5fcc435de1060ce8afb4f18cb",
        "algorithm_timing": {
            "n": 512,
            "epsilon_1e-4": {
                "cg_median_seconds": serial_t,
                "line_pcg_median_seconds": line_t,
                "cg_over_line_pcg": serial_t / line_t,
            },
            "epsilon_1": {
                "cg_median_seconds": serial_iso_t,
                "line_pcg_median_seconds": line_iso_t,
                "cg_over_line_pcg": serial_iso_t / line_iso_t,
            },
        },
        "profiling_shares": prof_shares,
        "representation_medians_seconds": rep_medians,
        "cumulative_speedups": cumulative_rows,
    }
    (out / "candidate_summary.json").write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sc1_hpc_candidate.json")
    args = ap.parse_args()
    config_path = Path(args.config)
    config = json.loads(config_path.read_text())
    root = config_path.parent.parent
    analysis = root / config["analysis_root"]
    out = root / config["output_root"]
    out.mkdir(parents=True, exist_ok=True)
    figures = out / "figures"
    scan = pd.read_csv(analysis / "algorithm_scan_complete.csv")
    timing = pd.read_csv(analysis / "algorithm_timing_repeats.csv")
    scaling = pd.read_csv(analysis / "scaling_repeats.csv")
    profiling = pd.read_csv(analysis / "profiling_breakdown.csv")
    representation = pd.read_csv(analysis / "representation_repeats.csv")
    cumulative = pd.read_csv(analysis / "cumulative_repeats.csv")
    figure_1(scan, timing, figures)
    figure_2(scaling, figures)
    figure_c(representation, figures)
    figure_e(profiling, figures)
    figure_f(cumulative, figures)
    cumulative_table_fragment(cumulative, out)
    cost_model(out)
    candidate_summary(scan, timing, scaling, profiling, representation, cumulative, out)
    source_files = [analysis / p for p in [
        "algorithm_scan_complete.csv", "algorithm_timing_repeats.csv", "scaling_repeats.csv",
        "profiling_breakdown.csv", "representation_repeats.csv", "cumulative_repeats.csv",
    ]]
    (out / "source_manifest.json").write_text(json.dumps({
        "script": "src/generate_sc1_hpc_candidate.py",
        "config": str(config_path),
        "solver_execution": False,
        "source_sha256": {str(p.relative_to(root)): sha256(p) for p in source_files},
        "formal_source_sha256": config["formal_source_sha256"],
        "outputs": sorted(str(p.relative_to(root)) for p in out.rglob("*") if p.is_file()),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
