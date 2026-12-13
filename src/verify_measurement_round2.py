#!/usr/bin/env python3
"""Run small-grid correctness checks for both representations and variants."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cpp_verify import read_case  # noqa: E402
from prototype import (  # noqa: E402
    anisotropic_matrix,
    make_jacobi_preconditioner,
    make_line_preconditioner,
)


def run_one(executable: str, case_path: Path, output_path: Path, representation: str,
            variant: str, threads: int | None, profile: bool = False) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
    command = [
        executable, str(case_path), str(output_path),
        "--representation", representation,
        "--solver", "all",
        "--variant", variant,
        "--profile", "1" if profile else "0",
        "--include-actions", "--include-solution",
    ]
    completed = subprocess.run(command, cwd=ROOT, env=env, check=False,
                               capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"correctness command failed: {command}\n{completed.stderr}")
    return json.loads(output_path.read_text())


def check_output(case: dict, output: dict, action_tolerance: float = 1e-12) -> dict:
    n = case["n"]
    h = 1.0 / (n + 1)
    matrix = anisotropic_matrix(n, h, case["epsilon"])
    expected_action = np.asarray(matrix @ case["probe"])
    expected_jacobi = case["probe"] / ((2.0 + 2.0 * case["epsilon"]) / (h * h))
    expected_line = make_line_preconditioner(n, h, case["epsilon"]).apply(case["probe"])
    actions = output["actions"]
    action_errors = {
        "matrix_free_vs_reference": float(np.max(np.abs(np.asarray(actions["matrix_free"]) - expected_action))),
        "csr_vs_reference": float(np.max(np.abs(np.asarray(actions["csr"]) - expected_action))),
        "jacobi_vs_reference": float(np.max(np.abs(np.asarray(actions["jacobi"]) - expected_jacobi))),
        "line_vs_reference": float(np.max(np.abs(np.asarray(actions["line"]) - expected_line))),
    }
    solver_checks = {}
    for name, payload in output["solvers"].items():
        item = payload["representative"]
        solution = np.asarray(item["solution"])
        true_residual = float(np.linalg.norm(case["b"] - matrix @ solution) / np.linalg.norm(case["b"]))
        preconditioner = {
            "cg": None,
            "jacobi_pcg": make_jacobi_preconditioner(matrix),
            "line_pcg": make_line_preconditioner(n, h, case["epsilon"]),
        }[name]
        reference, info = spla.cg(
            matrix, case["b"],
            M=None if preconditioner is None else preconditioner.operator,
            rtol=case["rtol"], atol=case["atol"], maxiter=case["maxiter"],
        )
        solver_checks[name] = {
            "python_info": int(info),
            "converged": bool(item["converged"]),
            "true_residual_satisfies": bool(item["true_residual_satisfies"]),
            "iterations": int(item["iterations"]),
            "requested_threads": int(item["requested_threads"]),
            "actual_team_size": int(item["actual_team_size"]),
            "cpp_true_relative_residual": float(item["true_relative_residual"]),
            "recomputed_true_relative_residual": true_residual,
            "solution_max_abs_vs_known_u": float(np.max(np.abs(solution - case["u_reference"]))),
            "solution_max_abs_vs_python": float(np.max(np.abs(solution - reference))),
        }
    actions_pass = all(value <= action_tolerance for value in action_errors.values())
    solvers_pass = all(
        item["converged"] and item["true_residual_satisfies"] and item["python_info"] == 0
        and item["recomputed_true_relative_residual"] <= case["rtol"]
        and item["solution_max_abs_vs_known_u"] < 1e-7
        and item["solution_max_abs_vs_python"] < 1e-7
        for item in solver_checks.values()
    )
    return {"actions_pass": actions_pass, "action_errors": action_errors,
            "solvers_pass": solvers_pass, "solver_checks": solver_checks,
            "passed": actions_pass and solvers_pass}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", required=True)
    parser.add_argument("--openmp", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root_output = Path(args.output)
    if not root_output.is_absolute():
        root_output = ROOT / root_output
    root_output = root_output.resolve()
    root_output.parent.mkdir(parents=True, exist_ok=True)
    cases_dir = root_output.parent / "cases"
    records = []
    for n in (3, 8, 16):
        for epsilon in (1e-4, 0.1, 1.0):
            case_path = cases_dir / f"n{n}_eps{epsilon:.0e}.txt"
            subprocess.run([
                sys.executable, str(ROOT / "src/cpp_export_case.py"),
                "--n", str(n), "--epsilon", str(epsilon), "--rhs-mode", "wide_144",
                "--output", str(case_path.relative_to(ROOT)),
            ], cwd=ROOT, check=True)
            case = read_case(case_path)
            for representation in ("matrix_free", "csr"):
                for variant in ("baseline", "reduced_copy"):
                    for label, executable, threads in (
                        ("serial", args.serial, None),
                        ("openmp", args.openmp, 2),
                    ):
                        out_path = root_output.parent / "runs" / (
                            f"n{n}_eps{epsilon:.0e}_{representation}_{variant}_{label}.json"
                        )
                        output = run_one(executable, case_path, out_path,
                                         representation, variant, threads, False)
                        check = check_output(case, output)
                        records.append({
                            "n": n, "epsilon": epsilon, "representation": representation,
                            "variant": variant, "implementation": label,
                            "threads": threads, "case": str(case_path),
                            "output": str(out_path), "check": check,
                            "actual_team_sizes": sorted({
                                item["actual_team_size"]
                                for item in check["solver_checks"].values()
                            }),
                        })
                        if not check["passed"]:
                            raise SystemExit(json.dumps(records[-1], indent=2))
    profile_toggle_records = []
    profile_toggle_pass = True
    for epsilon in (1e-4, 1.0):
        n = 3
        case_path = cases_dir / f"n{n}_eps{epsilon:.0e}.txt"
        case = read_case(case_path)
        for representation in ("matrix_free", "csr"):
            for variant in ("baseline", "reduced_copy"):
                for label, executable, threads in (("serial", args.serial, None), ("openmp", args.openmp, 2)):
                    outputs = {}
                    checks = {}
                    for profile in (False, True):
                        out_path = root_output.parent / "profile_toggle_runs" / (
                            f"n{n}_eps{epsilon:.0e}_{representation}_{variant}_{label}_profile{int(profile)}.json"
                        )
                        outputs[profile] = run_one(executable, case_path, out_path,
                                                   representation, variant, threads, profile)
                        checks[profile] = check_output(case, outputs[profile])
                    solution_differences = {
                        name: float(np.max(np.abs(
                            np.asarray(outputs[False]["solvers"][name]["representative"]["solution"])
                            - np.asarray(outputs[True]["solvers"][name]["representative"]["solution"])
                        )))
                        for name in outputs[False]["solvers"]
                    }
                    pair_pass = (
                        all(checks[state]["passed"] for state in (False, True))
                        and outputs[False]["solvers"]["cg"]["representative"]["metrics"]["enabled"] is False
                        and outputs[True]["solvers"]["cg"]["representative"]["metrics"]["enabled"] is True
                        and all(value < 1e-12 for value in solution_differences.values())
                    )
                    profile_toggle_records.append({
                        "n": n, "epsilon": epsilon, "representation": representation,
                        "variant": variant, "implementation": label, "threads": threads,
                        "checks_profile_off": checks[False], "checks_profile_on": checks[True],
                        "solution_max_abs_profile_off_vs_on": solution_differences,
                        "passed": pair_pass,
                    })
                    profile_toggle_pass = profile_toggle_pass and pair_pass
    report = {"status": "sc1_hpc_measurement_round2_correctness",
              "case_count": 9, "run_count": len(records), "records": records,
              "profile_toggle_case_count": 2, "profile_toggle_run_count": len(profile_toggle_records) * 2,
              "profile_toggle_records": profile_toggle_records,
              "all_checks_pass": all(record["check"]["passed"] for record in records) and profile_toggle_pass}
    root_output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["all_checks_pass"] else 1)


if __name__ == "__main__":
    main()
