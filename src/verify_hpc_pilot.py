#!/usr/bin/env python3
"""Check unified CSR/matrix-free actions and solutions on a small case."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

from cpp_verify import read_case
from prototype import anisotropic_matrix, make_jacobi_preconditioner, make_line_preconditioner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    case_path = Path(args.case)
    report_path = Path(args.output)
    case = read_case(case_path)
    outputs = {}
    for representation in ("matrix_free", "csr"):
        path = report_path.with_name(f"{report_path.stem}_{representation}.json")
        subprocess.run(
            [
                args.executable,
                str(case_path),
                str(path),
                "--representation",
                representation,
                "--solver",
                "all",
                "--include-actions",
            ],
            check=True,
        )
        outputs[representation] = json.loads(path.read_text())

    n = case["n"]
    h = case["length"] / (n + 1)
    matrix = anisotropic_matrix(n, h, case["epsilon"])
    expected_action = np.asarray(matrix @ case["probe"])
    mf_action = np.asarray(outputs["matrix_free"]["actions"]["matrix_free"])
    csr_action = np.asarray(outputs["csr"]["actions"]["csr"])
    expected_jacobi = case["probe"] / ((2.0 + 2.0 * case["epsilon"]) / (h * h))
    expected_line = make_line_preconditioner(n, h, case["epsilon"]).apply(case["probe"])
    jacobi_action = np.asarray(outputs["csr"]["actions"]["jacobi"])
    line_action = np.asarray(outputs["csr"]["actions"]["line"])
    action_checks = {
        "matrix_free_vs_python_max_abs": float(np.max(np.abs(mf_action - expected_action))),
        "csr_vs_python_max_abs": float(np.max(np.abs(csr_action - expected_action))),
        "csr_vs_matrix_free_max_abs": float(np.max(np.abs(csr_action - mf_action))),
        "jacobi_vs_python_max_abs": float(np.max(np.abs(jacobi_action - expected_jacobi))),
        "line_vs_python_max_abs": float(np.max(np.abs(line_action - expected_line))),
    }

    solver_checks = {}
    for representation, output in outputs.items():
        solver_checks[representation] = {}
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
                matrix,
                case["b"],
                M=None if preconditioner is None else preconditioner.operator,
                rtol=case["rtol"],
                atol=case["atol"],
                maxiter=case["maxiter"],
            )
            solver_checks[representation][name] = {
                "python_info": int(info),
                "iterations": int(item["iterations"]),
                "converged": bool(item["converged"]),
                "true_relative_residual_recomputed": true_residual,
                "solution_max_abs_vs_python": float(np.max(np.abs(solution - reference))),
            }

    checks = {
        "actions_pass": all(value < 1e-12 for value in action_checks.values()),
        "residuals_pass": all(
            item["converged"] and item["true_relative_residual_recomputed"] <= case["rtol"]
            for group in solver_checks.values()
            for item in group.values()
        ),
        "reference_solution_pass": all(
            item["python_info"] == 0 and item["solution_max_abs_vs_python"] < 1e-7
            for group in solver_checks.values()
            for item in group.values()
        ),
    }
    report = {
        "status": "sc1_hpc_unified_correctness",
        "case": str(case_path),
        "checks": checks,
        "action_checks": action_checks,
        "solver_checks": solver_checks,
        "iteration_counts_need_not_match": True,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
