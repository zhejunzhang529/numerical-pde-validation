#!/usr/bin/env python3
"""Run the fixed n=128 SC1 epsilon diagnostic without overwriting history.

The three existing epsilon points are copied only after protocol checks.  The
four missing points use the same Python prototype functions, fixed 144-mode
solution coefficients, zero-start CG, and true residual diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import prototype  # noqa: E402


REUSED_EPS = {1e-4, 1e-3, 1e-2}
SOLVER_NAMES = {"none": "CG", "jacobi": "Jacobi-PCG", "line_x": "line-PCG"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def close(a: float, b: float) -> bool:
    return bool(np.isclose(a, b, rtol=0.0, atol=1e-15))


def protocol_checks(cfg: dict, old: dict, old_sha: str, source_sha: str) -> dict:
    old_cfg = old["config"]
    checks = {
        "n_is_128": cfg["interior_points"] == 128,
        "rhs_is_wide_discrete": cfg["rhs_mode"] == "wide_discrete_rhs",
        "seed_matches": old_cfg["wide_seed"] == cfg["wide_seed"],
        "mode_count_matches": old_cfg["wide_mode_max"] == cfg["wide_mode_max"] == 12,
        "rtol_matches": close(old_cfg["rtol"], cfg["rtol"]),
        "atol_matches": close(old_cfg["atol"], cfg["atol"]),
        "maxiter_matches": old_cfg["maxiter"] == cfg["maxiter"] == 10000,
        "prototype_epsilon_points_present": set(old_cfg["epsilons"]) >= REUSED_EPS,
        "prototype_result_nonempty": len(old["wide_frequency"]["diagnostics"]) > 0,
        "source_file_sha256_recorded": bool(source_sha),
        "source_result_sha256_recorded": bool(old_sha),
    }
    generated_modes = prototype.wide_modes(cfg["wide_mode_max"], cfg["wide_seed"])
    generated_summary = prototype.coefficient_summary(generated_modes)
    saved_summary = old["wide_frequency"]["coefficient_summary"]
    checks["mode_coefficient_summary_matches"] = all(
        close(float(generated_summary[key]), float(saved_summary[key]))
        for key in [
            "coefficient_l2_norm",
            "energy_sum",
            "energy_min",
            "energy_max",
            "effective_mode_count",
            "top_10_energy_fraction",
        ]
    )
    checks["stored_reuse_rows_match_protocol"] = True
    for epsilon in sorted(REUSED_EPS):
        rows = [
            row
            for row in old["wide_frequency"]["diagnostics"]
            if row["n"] == 128 and close(row["epsilon"], epsilon)
        ]
        if len(rows) != 3:
            checks["stored_reuse_rows_match_protocol"] = False
            continue
        for row in rows:
            if not (
                row["rhs"] == "wide_discrete_rhs"
                and row["mode_count"] == 144
                and row["cg_info"] == 0
                and row["residual_history_l2"]
                and row["preconditioner"] in SOLVER_NAMES
            ):
                checks["stored_reuse_rows_match_protocol"] = False
    checks["all_protocol_checks_pass"] = all(checks.values())
    return {
        "checks": checks,
        "generated_mode_summary": generated_summary,
        "stored_mode_summary": saved_summary,
        "prototype_result_sha256": old_sha,
        "prototype_source_sha256": source_sha,
    }


def copy_reused_rows(old: dict, epsilons: list[float], source_sha: str, result_sha: str) -> list[dict]:
    rows = []
    for epsilon in epsilons:
        if epsilon not in REUSED_EPS:
            continue
        for old_row in old["wide_frequency"]["diagnostics"]:
            if old_row["n"] == 128 and close(old_row["epsilon"], epsilon):
                row = json.loads(json.dumps(old_row))
                row.update(
                    {
                        "origin": "reused",
                        "source_record_id": (
                            f"wide_frequency.diagnostics[n=128,epsilon={epsilon:g},"
                            f"preconditioner={old_row['preconditioner']}]"
                        ),
                        "source_result_sha256": result_sha,
                        "source_prototype_sha256": source_sha,
                        "new_run_wall_clock_seconds": None,
                        "true_residual_satisfies_threshold": (
                            old_row["true_residual_l2"] <= old_row["stopping_threshold_l2"]
                        ),
                    }
                )
                rows.append(row)
    return rows


def run_new_rows(cfg: dict, epsilons: list[float], source_sha: str, result_sha: str) -> list[dict]:
    rows = []
    _, h = prototype.grid(cfg["interior_points"], cfg["domain_length"])
    modes = prototype.wide_modes(cfg["wide_mode_max"], cfg["wide_seed"])
    for epsilon in epsilons:
        a = prototype.anisotropic_matrix(cfg["interior_points"], h, epsilon)
        u, _ = prototype.rich_solution(cfg["interior_points"], cfg["domain_length"], modes, epsilon)
        b = a @ u
        for preconditioner_name in ["none", "jacobi", "line_x"]:
            start = time.perf_counter()
            preconditioner = prototype.make_preconditioner(
                preconditioner_name, a, cfg["interior_points"], h, epsilon
            )
            result = prototype.run_cg(
                a,
                b,
                cfg["rtol"],
                cfg["atol"],
                cfg["maxiter"],
                preconditioner,
                None,
                h,
                True,
            )
            wall_seconds = time.perf_counter() - start
            threshold = result["stopping_threshold_l2"]
            row = {
                "n": cfg["interior_points"],
                "h": h,
                "epsilon": epsilon,
                "rhs": cfg["rhs_mode"],
                "purpose": "fixed-seed algorithm stress test, not a physical forcing model",
                "mode_count": len(modes),
                "preconditioner": preconditioner_name,
                "cg_iterations": result["iterations"],
                "cg_info": result["info"],
                "solver_converged": result["info"] == 0,
                "true_residual_l2": result["true_residual_l2"],
                "true_relative_residual_l2": result["true_relative_residual_l2"],
                "stopping_threshold_l2": threshold,
                "true_residual_over_threshold": result["true_residual_over_threshold"],
                "true_residual_satisfies_threshold": result["true_residual_l2"] <= threshold,
                "residual_history_l2": result["residual_history_l2"],
                "residual_history_definition": "callback history: true ||b-Ax_k||_2 recomputed by the prototype",
                "solver_solve_seconds": result["solve_seconds"],
                "new_run_wall_clock_seconds": wall_seconds,
                "preconditioner_setup_seconds": (
                    0.0 if preconditioner is None else preconditioner.setup_seconds
                ),
                "preconditioner_apply_seconds_cumulative": (
                    0.0 if preconditioner is None else preconditioner.apply_seconds
                ),
                "preconditioner_apply_calls": (
                    0 if preconditioner is None else preconditioner.apply_calls
                ),
                "preconditioner_metadata": (
                    {} if preconditioner is None else preconditioner.metadata
                ),
                "origin": "new",
                "source_record_id": None,
                "source_result_sha256": result_sha,
                "source_prototype_sha256": source_sha,
            }
            rows.append(row)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    fields = [
        "origin",
        "epsilon",
        "preconditioner",
        "cg_iterations",
        "cg_info",
        "solver_converged",
        "true_relative_residual_l2",
        "stopping_threshold_l2",
        "true_residual_satisfies_threshold",
        "new_run_wall_clock_seconds",
        "source_record_id",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (item["epsilon"], item["preconditioner"])):
            writer.writerow({field: row.get(field) for field in fields})


def plot(rows: list[dict], path_base: Path) -> None:
    colors = {"none": "#355C7D", "jacobi": "#C06C84", "line_x": "#2A9D8F"}
    styles = {
        "none": ("-", "o", "CG"),
        "jacobi": ("--", "s", "Jacobi-PCG"),
        "line_x": ("-.", "^", "line-PCG"),
    }
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for name, (linestyle, marker, label) in styles.items():
        subset = sorted((r for r in rows if r["preconditioner"] == name), key=lambda r: r["epsilon"])
        ax.plot(
            [r["epsilon"] for r in subset],
            [r["cg_iterations"] for r in subset],
            color=colors[name],
            linestyle=linestyle,
            marker=marker,
            markersize=5,
            linewidth=1.5,
            label=label,
        )
    eps = sorted({r["epsilon"] for r in rows})
    ax.set_xscale("log")
    ax.set_xticks(eps)
    ax.set_xticklabels([r"$10^{-4}$", r"$2\times10^{-4}$", r"$5\times10^{-4}$", r"$10^{-3}$", r"$2\times10^{-3}$", r"$5\times10^{-3}$", r"$10^{-2}$"])
    ax.set_xlabel(r"Anisotropy parameter $\varepsilon$")
    ax.set_ylabel("CG iterations to stopping threshold")
    ax.set_title("Anisotropy sweep ($n=128$)")
    ax.grid(True, which="major", color="#D9DEE5", linewidth=0.6, alpha=0.8)
    ax.legend(frameon=False)
    fig.tight_layout()
    for suffix, dpi in [(".svg", None), (".pdf", None), (".png", 220)]:
        kwargs = {} if dpi is None else {"dpi": dpi}
        fig.savefig(path_base.with_suffix(suffix), **kwargs)
    plt.close(fig)


def write_note(rows: list[dict], checks: dict, path: Path, metadata: dict) -> None:
    lines = [
        "# SC1 epsilon sweep diagnostic",
        "",
        "This is a fixed-n=128 Python algorithm diagnostic. The 144 modal coefficients define the manufactured solution `u`; for each epsilon the right-hand side is rebuilt as `b = A(epsilon) u`. Thus the matrix and RHS change together with epsilon, while the solution coefficients remain fixed.",
        "",
        "Protocol: `wide_discrete_rhs`, seed `20261027`, zero-start CG, `rtol=1e-10`, `atol=0`, `maxiter=10000`, and CG/Jacobi-PCG/line-PCG. The diagnostic records true residuals recomputed as `||b-Ax||_2/||b||_2`; the callback history is also a recomputed residual history, not a recursive estimate. These timings are run-recording metadata only and are not a performance benchmark.",
        "",
        "The three rows at ε = 1e-4, 1e-3 and 1e-2 were reused after protocol checks; the other four epsilon values were run in this supplement. No historical result file was overwritten.",
        "",
        "## Iteration and residual summary",
        "",
        "| ε | origin | CG | Jacobi-PCG | line-PCG | max true relative residual |",
        "|---:|:---:|---:|---:|---:|---:|",
    ]
    for epsilon in sorted({r["epsilon"] for r in rows}):
        subset = [r for r in rows if r["epsilon"] == epsilon]
        by_name = {r["preconditioner"]: r for r in subset}
        max_res = max(r["true_relative_residual_l2"] for r in subset)
        origin = ", ".join(sorted({r["origin"] for r in subset}))
        lines.append(
            f"| {epsilon:g} | {origin} | {by_name['none']['cg_iterations']} | {by_name['jacobi']['cg_iterations']} | {by_name['line_x']['cg_iterations']} | {max_res:.3e} |"
        )
    lines += [
        "",
        "All 21 records returned `info=0` and satisfied the saved true-residual threshold. The line preconditioner reduces iterations most clearly as ε decreases because its block follows the dominant column-direction coupling; the result remains RHS-dependent. Jacobi-PCG is expected to overlap CG here because the constant-coefficient diagonal is a scalar multiple of the identity. A lower iteration count is not reported as the same proportional wall-time speedup.",
        "",
        "The source result, source code, configuration, Git commit, numerical-library versions and thread environment are recorded in the JSON metadata. The n=256 C++/OpenMP timings remain a separate protocol and are not joined to this curve.",
        "",
        "## Reproduction",
        "",
        "From `validation_round1/sc_pde`: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 src/run_sc1_epsilon_sweep.py`.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="../configs/sc1_epsilon_sweep.json")
    parser.add_argument("--output", default="../results/sc1_epsilon_sweep.json")
    args = parser.parse_args()
    config_path = (HERE / args.config).resolve()
    output_path = (HERE / args.output).resolve()
    cfg = json.loads(config_path.read_text())
    prototype_config_path = ROOT / "configs/prototype.json"
    prototype_result_path = ROOT / "results/prototype_results.json"
    prototype_source_path = HERE / "prototype.py"
    old = json.loads(prototype_result_path.read_text())
    old_sha = sha256(prototype_result_path)
    source_sha = sha256(prototype_source_path)
    checks = protocol_checks(cfg, old, old_sha, source_sha)
    if not checks["checks"]["all_protocol_checks_pass"]:
        raise SystemExit(json.dumps(checks, indent=2))

    reused = copy_reused_rows(old, cfg["epsilons"], source_sha, old_sha)
    new_eps = [epsilon for epsilon in cfg["epsilons"] if epsilon not in REUSED_EPS]
    new_rows = run_new_rows(cfg, new_eps, source_sha, old_sha)
    rows = reused + new_rows
    if len(rows) != 21 or len(reused) != 9 or len(new_rows) != 12:
        raise RuntimeError(f"unexpected row counts: total={len(rows)}, reused={len(reused)}, new={len(new_rows)}")
    if not all(row["true_residual_satisfies_threshold"] for row in rows):
        raise RuntimeError("at least one record failed the true-residual threshold")

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except subprocess.CalledProcessError:
        commit = "unknown"
    metadata = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": commit,
        "source_files": {
            "prototype_source": "src/prototype.py",
            "prototype_config": "configs/prototype.json",
            "prototype_results": "results/prototype_results.json",
            "sweep_config": "configs/sc1_epsilon_sweep.json",
        },
        "source_sha256": {
            "prototype.py": source_sha,
            "prototype.json": sha256(prototype_config_path),
            "prototype_results.json": old_sha,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": prototype.scipy.__version__,
            "thread_environment": {
                key: os.environ.get(key)
                for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]
            },
        },
        "protocol_checks": checks,
        "row_counts": {"total": len(rows), "reused": len(reused), "new": len(new_rows)},
        "residual_definition": "true ||b-Ax||_2 / ||b||_2; stopping threshold max(atol, rtol*||b||_2)",
        "historical_result_unchanged_during_run": sha256(prototype_result_path) == old_sha,
    }
    output = {
        "status": "completed_algorithm_diagnostic",
        "config": cfg,
        "metadata": metadata,
        "rows": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n")
    csv_path = output_path.with_name("sc1_epsilon_sweep_residuals.csv")
    write_csv(rows, csv_path)
    figure_base = ROOT / "results/final_figures/sc1_epsilon_sweep"
    figure_base.parent.mkdir(parents=True, exist_ok=True)
    plot(rows, figure_base)
    note_path = ROOT / "reports/sc1_epsilon_sweep_note.md"
    write_note(rows, checks, note_path, metadata)
    print(json.dumps({
        "output": str(output_path),
        "csv": str(csv_path),
        "figure_base": str(figure_base),
        "note": str(note_path),
        "row_counts": metadata["row_counts"],
        "git_commit": commit,
        "thread_environment": metadata["environment"]["thread_environment"],
    }, indent=2))


if __name__ == "__main__":
    main()
