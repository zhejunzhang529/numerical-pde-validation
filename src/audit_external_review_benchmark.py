#!/usr/bin/env python3
"""Audit the limited post-review n=256 timing supplement."""

from __future__ import annotations

import json
from pathlib import Path


SOLVERS = ("cg", "jacobi_pcg", "line_pcg")


def close(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "results/external_review_benchmark.json").read_text())
    config = data["config"]
    checks: dict[str, object] = {
        "status_is_supplement": data["status"] == "external_review_postaudit_supplement",
        "scope_is_n256_only": [case["n"] for case in data["cases"]] == [256, 256],
        "scope_is_two_epsilons": [case["epsilon"] for case in data["cases"]] == [0.01, 0.0001],
        "scope_is_serial_openmp1_openmp4": all(
            [run["label"] for run in case["runs"]] == ["serial_cpp", "openmp_1t", "openmp_4t"]
            for case in data["cases"]
        ),
        "original_not_replaced_by_output_path": data["result_note"].startswith("Supplemental"),
    }
    run_checks = []
    speedup_checks = []
    for case in data["cases"]:
        serial = next(run for run in case["runs"] if run["label"] == "serial_cpp")
        openmp1 = next(run for run in case["runs"] if run["label"] == "openmp_1t")
        openmp4 = next(run for run in case["runs"] if run["label"] == "openmp_4t")
        for solver in SOLVERS:
            entries = []
            for run in case["runs"]:
                item = run["benchmark"]["solvers"][solver]
                timed = item.get("timed_solve_results", [])
                entries.append({
                    "run": run["label"],
                    "timed_count": len(timed),
                    "all_converged": all(row["converged"] for row in timed),
                    "iterations": sorted(set(row["iterations"] for row in timed)),
                    "max_true_relative_residual": max(row["true_relative_residual"] for row in timed),
                    "residuals_within_rtol": all(row["true_relative_residual"] <= config["rtol"] * 1.01 for row in timed),
                    "total_recomputes": close(item["median_total_seconds"], item["preconditioner_setup_seconds"] + item["median_solve_seconds"]),
                })
            run_checks.append({"case": case["tag"], "solver": solver, "runs": entries})
            serial_time = serial["benchmark"]["solvers"][solver]["median_total_seconds"]
            openmp1_time = openmp1["benchmark"]["solvers"][solver]["median_total_seconds"]
            openmp4_time = openmp4["benchmark"]["solvers"][solver]["median_total_seconds"]
            speedup_checks.append({
                "case": case["tag"],
                "solver": solver,
                "speedup_serial_over_openmp1": serial_time / openmp1_time,
                "speedup_serial_over_openmp4": serial_time / openmp4_time,
                "speedup_openmp1_over_openmp4": openmp1_time / openmp4_time,
            })
    checks["all_timed_results_saved_and_valid"] = all(
        row["timed_count"] == config["repeats"]
        and row["all_converged"]
        and row["residuals_within_rtol"]
        and row["total_recomputes"]
        for group in run_checks
        for row in group["runs"]
    )
    total_timed_executions = sum(
        row["timed_count"]
        for group in run_checks
        for row in group["runs"]
    )
    executions_per_solver = {
        solver: sum(
            row["timed_count"]
            for group in run_checks
            if group["solver"] == solver
            for row in group["runs"]
        )
        for solver in SOLVERS
    }
    checks["timed_execution_count_is_126"] = total_timed_executions == 126
    checks["timed_execution_count_per_solver_is_42"] = all(
        count == 42 for count in executions_per_solver.values()
    )
    checks["all_required_checks_pass"] = all(checks.values())
    audit = {
        "status": "external_review_benchmark_audit",
        "source_result": "results/external_review_benchmark.json",
        "checks": checks,
        "timed_execution_counts": {
            "total": total_timed_executions,
            "per_solver": executions_per_solver,
            "definition": "2 epsilon cases x 3 run labels x 7 timed repeats; each solver therefore contributes 42 executions",
        },
        "run_checks": run_checks,
        "independently_recomputed_speedups": speedup_checks,
        "interpretation": "The supplement records 126 timed solver executions in total, 42 for each solver. Speedups are defined as T_serial/T_OpenMP and T_OpenMP-1/T_OpenMP; the saved timing values are not replaced or selected among the original full thread scan.",
    }
    (root / "results/external_review_benchmark_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"all_required_checks_pass": checks["all_required_checks_pass"], "output": "results/external_review_benchmark_audit.json"}, indent=2))


if __name__ == "__main__":
    main()
