#!/usr/bin/env python3
"""Compare the C++ serial port with the Python reference on one saved case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

from prototype import anisotropic_matrix, grid, make_jacobi_preconditioner, make_line_preconditioner


def read_case(path: Path) -> dict:
    tokens = path.read_text().split()
    if tokens[0] != "SC_CPP_CASE_V1":
        raise ValueError("unsupported case")
    result = {}
    index = 1
    while index < len(tokens):
        key = tokens[index]
        index += 1
        if key == "end":
            break
        if key in {"n", "maxiter"}:
            result[key] = int(tokens[index])
            index += 1
        elif key in {"length", "epsilon", "rtol", "atol"}:
            result[key] = float(tokens[index])
            index += 1
        elif key == "rhs_name":
            result[key] = tokens[index]
            index += 1
        elif key in {"b", "probe", "u_reference"}:
            result[key] = np.asarray(tokens[index:index + result["n"] ** 2], dtype=float)
            index += result["n"] ** 2
        else:
            raise ValueError(f"unknown case key {key}")
    return result


def read_result(path: Path, n: int) -> dict:
    result = {"solvers": {}}
    current = None
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        key = parts[0]
        if key in {"SC_CPP_RESULT_V1", "end"}:
            continue
        if key == "solver":
            current = {}
            result["solvers"][parts[1]] = current
        elif key == "end_solver":
            current = None
        elif key in {"A_probe", "Jacobi_inverse_probe", "Line_inverse_probe"}:
            result[key] = np.asarray(parts[1:], dtype=float)
        elif key == "x":
            if current is None:
                raise ValueError("solution vector outside solver")
            current[key] = np.asarray(parts[1:], dtype=float)
        elif key in {"n", "iterations", "converged"}:
            destination = result if current is None else current
            destination[key] = int(parts[1])
        elif key in {"epsilon", "recurrent_relative_residual", "true_relative_residual", "stopping_threshold_l2"}:
            destination = result if current is None else current
            destination[key] = float(parts[1])
        elif key in {"representation", "dof_order", "line_preconditioner"}:
            result[key] = " ".join(parts[1:])
        else:
            raise ValueError(f"unknown result key {key}")
    if any(len(result[key]) != n * n for key in ["A_probe", "Jacobi_inverse_probe", "Line_inverse_probe"]):
        raise ValueError("incomplete action vector")
    return result


def max_abs(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(left - right)))


def relative_max_abs(left: np.ndarray, right: np.ndarray) -> float:
    scale = max(1.0, float(np.max(np.abs(right))))
    return max_abs(left, right) / scale


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="results/cpp_serial_case.txt")
    parser.add_argument("--result", default="results/cpp_serial_result.txt")
    parser.add_argument("--report", default="results/cpp_serial_verification.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    case_path = root / args.case
    result_path = root / args.result
    report_path = root / args.report
    case = read_case(case_path)
    result = read_result(result_path, case["n"])
    _, h = grid(case["n"], case["length"])
    matrix = anisotropic_matrix(case["n"], h, case["epsilon"])
    expected_matrix_probe = np.asarray(matrix @ case["probe"])
    expected_jacobi_probe = case["probe"] / ((2.0 + 2.0 * case["epsilon"]) / (h * h))
    line = make_line_preconditioner(case["n"], h, case["epsilon"])
    expected_line_probe = line.apply(case["probe"])
    checks = {
        "matrix_action_max_abs": max_abs(result["A_probe"], expected_matrix_probe),
        "matrix_action_relative_max_abs": relative_max_abs(result["A_probe"], expected_matrix_probe),
        "jacobi_inverse_action_max_abs": max_abs(result["Jacobi_inverse_probe"], expected_jacobi_probe),
        "jacobi_inverse_action_relative_max_abs": relative_max_abs(result["Jacobi_inverse_probe"], expected_jacobi_probe),
        "line_inverse_action_max_abs": max_abs(result["Line_inverse_probe"], expected_line_probe),
        "line_inverse_action_relative_max_abs": relative_max_abs(result["Line_inverse_probe"], expected_line_probe),
        "representation_is_explicitly_matrix_free": result.get("representation") == "matrix_free_five_point_stencil",
        "dof_order_is_row_major": result.get("dof_order") == "row_major_k=row*n+column",
    }
    solver_checks = {}
    python_preconditioners = {
        "cg": None,
        "jacobi_pcg": make_jacobi_preconditioner(matrix),
        "line_pcg": make_line_preconditioner(case["n"], h, case["epsilon"]),
    }
    for name, solver in result["solvers"].items():
        true_residual = np.asarray(case["b"] - matrix @ solver["x"])
        reference_error = max_abs(solver["x"], case["u_reference"])
        python_solution, python_info = spla.cg(
            matrix,
            case["b"],
            M=None if python_preconditioners[name] is None else python_preconditioners[name].operator,
            rtol=case["rtol"],
            atol=case["atol"],
            maxiter=case["maxiter"],
        )
        solver_checks[name] = {
            "solution_max_abs_vs_known_u": reference_error,
            "solution_max_abs_vs_python_scipy": max_abs(solver["x"], python_solution),
            "python_scipy_info": int(python_info),
            "true_relative_residual_recomputed_python": float(np.linalg.norm(true_residual) / np.linalg.norm(case["b"])),
            "true_relative_residual_reported_cpp": solver["true_relative_residual"],
            "true_residual_abs_difference": float(
                abs(np.linalg.norm(true_residual) / np.linalg.norm(case["b"]) - solver["true_relative_residual"])
            ),
            "iterations": solver["iterations"],
            "converged": bool(solver["converged"]),
        }
    checks["solver_checks"] = solver_checks
    checks["all_action_checks_pass"] = bool(
        checks["matrix_action_relative_max_abs"] < 1e-13
        and checks["jacobi_inverse_action_relative_max_abs"] < 1e-13
        and checks["line_inverse_action_relative_max_abs"] < 1e-13
        and checks["representation_is_explicitly_matrix_free"]
        and checks["dof_order_is_row_major"]
    )
    checks["all_solver_checks_pass"] = bool(
        all(item["solution_max_abs_vs_known_u"] < 1e-7 for item in solver_checks.values())
        and all(item["solution_max_abs_vs_python_scipy"] < 1e-7 for item in solver_checks.values())
        and all(item["true_residual_abs_difference"] < 1e-12 for item in solver_checks.values())
        and all(item["converged"] for item in solver_checks.values())
    )
    checks["passed"] = checks["all_action_checks_pass"] and checks["all_solver_checks_pass"]
    report = {
        "status": "serial_correctness_validation",
        "case": str(case_path),
        "result": str(result_path),
        "rhs": case["rhs_name"],
        "n": case["n"],
        "epsilon": case["epsilon"],
        "checks": checks,
        "timing": "not collected; correctness stage only",
    }
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if checks["passed"] else 1)


if __name__ == "__main__":
    main()
