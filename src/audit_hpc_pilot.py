#!/usr/bin/env python3
"""Audit the bounded SC1 HPC pilot without rerunning any solver."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    summary_path = ROOT / "results/sc1_hpc_pilot/summary.json"
    summary = json.loads(summary_path.read_text())
    checks: dict[str, object] = {}
    checks["record_count"] = len(summary["records"]) == 24
    checks["all_subprocesses_completed"] = all(
        record["run"]["status"] == "completed" for record in summary["records"]
    )
    outputs = [
        json.loads((ROOT / record["output"]).read_text())
        for record in summary["records"]
    ]
    checks["all_output_files_present"] = len(outputs) == 24
    checks["all_representative_solves_converged"] = all(
        item["representative"]["converged"]
        for output in outputs
        for item in output["solvers"].values()
    )
    checks["all_true_residuals_within_rtol"] = all(
        item["representative"]["true_relative_residual"] <= summary["config"]["rtol"]
        for output in outputs
        for item in output["solvers"].values()
    )
    scaling = [record for record in summary["records"] if record["group"] == "openmp_n512"]
    checks["scaling_labels_complete"] = {
        record["label"] for record in scaling
    } == {"serial_cpp", "openmp_1t", "openmp_4t", "openmp_12t"}
    checks["scaling_has_three_repeats"] = all(
        len(json.loads((ROOT / record["output"]).read_text())["solvers"]["line_pcg"]["repeat_times_seconds"]) == 3
        for record in scaling
    )
    profiles = {
        (record["epsilon"], record["threads"], record["instrumentation"]):
        json.loads((ROOT / record["output"]).read_text())["solvers"]["line_pcg"]
        for record in summary["records"]
        if record["group"] == "profiling"
    }
    checks["profiling_pairs_complete"] = len(profiles) == 8
    perturbations = {}
    profiling_checks = []
    for epsilon in (0.0001, 1.0):
        for threads in (1, 4):
            off = profiles[(epsilon, threads, False)]
            on = profiles[(epsilon, threads, True)]
            off_time = off["median_solve_seconds"]
            on_time = on["median_solve_seconds"]
            perturbations[f"eps{epsilon:g}_threads{threads}"] = {
                "off_seconds": off_time,
                "on_seconds": on_time,
                "ratio_on_over_off": on_time / off_time,
            }
            metrics = on["representative"]["metrics"]
            categories = [
                "operator_apply_seconds",
                "preconditioner_apply_seconds",
                "dot_reduction_seconds",
                "vector_update_seconds",
            ]
            classified = sum(metrics[name] for name in categories)
            profiling_checks.append(
                classified <= on_time * 1.05
                and all(metrics[name] >= 0.0 for name in categories)
                and all(
                    metrics[name.replace("_seconds", "_calls")] > 0
                    for name in categories
                )
            )
    checks["profiling_boundaries_nonnegative"] = all(profiling_checks)
    checks["all_checks_pass"] = all(
        value if isinstance(value, bool) else True
        for value in checks.values()
    )
    source_files = [
        ROOT / "src/hpc_unified.cpp",
        ROOT / "src/run_hpc_pilot.py",
        ROOT / "src/verify_hpc_pilot.py",
        ROOT / "configs/sc1_hpc_pilot.json",
    ]
    report = {
        "status": "sc1_hpc_pilot_audit",
        "source_result": str(summary_path.relative_to(ROOT)),
        "current_git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "working_tree_status": subprocess.run(
            ["git", "status", "--short"], cwd=ROOT, text=True,
            capture_output=True, check=True
        ).stdout.splitlines(),
        "checks": checks,
        "profiling_perturbations": perturbations,
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256(path) for path in source_files
        },
        "note": "No solver or benchmark was rerun by this audit.",
    }
    output_path = ROOT / "results/sc1_hpc_pilot/audit.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if checks["all_checks_pass"] else 1)


if __name__ == "__main__":
    main()
