#!/usr/bin/env python3
"""Generate common RHS files and run C++/Python serial benchmarks."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path


def command_output(command: list[str], root: Path) -> str:
    completed = subprocess.run(command, cwd=root, text=True, capture_output=True, check=True)
    return completed.stdout.strip()


def run(command: list[str], root: Path) -> None:
    subprocess.run(command, cwd=root, check=True)


def parse_cpp_benchmark(path: Path) -> dict:
    result = {"solvers": {}}
    current = None
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        key = parts[0]
        if key in {"SC_CPP_BENCHMARK_V1", "end"}:
            continue
        if key == "solver":
            current = {}
            result["solvers"][parts[1]] = current
        elif key == "end_solver":
            current = None
        elif key == "repeat_times_seconds":
            current["repeat_times_seconds"] = [float(value) for value in parts[1:]]
        elif key == "timed_converged":
            current["timed_converged"] = [bool(int(value)) for value in parts[1:]]
        elif key == "timed_iterations":
            current["timed_iterations"] = [int(value) for value in parts[1:]]
        elif key == "timed_true_relative_residual":
            current["timed_true_relative_residual"] = [float(value) for value in parts[1:]]
        elif key in {"n", "warmup", "repeats", "iterations", "converged"}:
            destination = result if current is None else current
            destination[key] = int(parts[1])
        elif key in {
            "epsilon",
            "operator_setup_seconds",
            "jacobi_setup_seconds",
            "line_setup_seconds",
            "preconditioner_setup_seconds",
            "median_solve_seconds",
            "std_solve_seconds",
            "median_total_seconds",
            "true_relative_residual",
            "stopping_threshold_l2",
        }:
            destination = result if current is None else current
            destination[key] = float(parts[1])
        elif key in {"representation", "dof_order", "timing_scope"}:
            result[key] = " ".join(parts[1:])
        else:
            raise ValueError(f"unknown benchmark key: {key}")
    return result


def attach_timed_results(parsed: dict) -> dict:
    for solver in parsed["solvers"].values():
        solver["timed_solve_results"] = [
            {
                "converged": converged,
                "iterations": iterations,
                "true_relative_residual": residual,
            }
            for converged, iterations, residual in zip(
                solver.get("timed_converged", []),
                solver.get("timed_iterations", []),
                solver.get("timed_true_relative_residual", []),
            )
        ]
        solver.pop("timed_converged", None)
        solver.pop("timed_iterations", None)
        solver.pop("timed_true_relative_residual", None)
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/serial_benchmark.json")
    parser.add_argument("--executable", default="build/cpp_serial")
    parser.add_argument("--output", default="results/serial_benchmark.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / args.config).read_text())
    case_dir = root / "results/cpp_benchmark_cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in [int(value) for value in config["interior_points"]]:
        for epsilon in [float(value) for value in config["epsilons"]]:
            epsilon_tag = f"{epsilon:.0e}".replace("+", "")
            tag = f"n{n}_eps{epsilon_tag}"
            case_path = case_dir / f"{tag}.txt"
            cpp_path = case_dir / f"{tag}_cpp.txt"
            python_path = case_dir / f"{tag}_python.json"
            run(
                [
                    sys.executable,
                    "src/cpp_export_case.py",
                    "--n",
                    str(n),
                    "--epsilon",
                    f"{epsilon:.17g}",
                    "--rhs-mode",
                    config["rhs_mode"],
                    "--output",
                    str(case_path.relative_to(root)),
                ],
                root,
            )
            run(
                [str(root / args.executable), str(case_path), str(cpp_path), "--benchmark"],
                root,
            )
            run(
                [
                    sys.executable,
                    "src/python_sparse_benchmark.py",
                    "--case",
                    str(case_path.relative_to(root)),
                    "--output",
                    str(python_path.relative_to(root)),
                    "--warmup",
                    str(config["warmup"]),
                    "--repeats",
                    str(config["repeats"]),
                ],
                root,
            )
            cpp = attach_timed_results(parse_cpp_benchmark(cpp_path))
            python_result = json.loads(python_path.read_text())
            comparisons = {}
            for solver in ["cg", "jacobi_pcg", "line_pcg"]:
                python_name = {"cg": "none", "jacobi_pcg": "jacobi", "line_pcg": "line_x"}[solver]
                cpp_solver = cpp["solvers"][solver]
                python_solver = python_result["solvers"][python_name]
                comparisons[solver] = {
                    "iteration_difference_cpp_minus_python": cpp_solver["iterations"] - python_solver["iterations"],
                    "true_relative_residual_abs_difference": abs(
                        cpp_solver["true_relative_residual"] - python_solver["true_relative_residual"]
                    ),
                    "cpp_median_solve_seconds": cpp_solver["median_solve_seconds"],
                    "python_median_solve_seconds": python_solver["median_solve_seconds"],
                    "cpp_median_total_seconds": cpp_solver["median_total_seconds"],
                    "python_median_total_seconds": python_solver["median_total_seconds"],
                }
            rows.append(
                {
                    "tag": tag,
                    "n": n,
                    "epsilon": epsilon,
                    "rhs_file": str(case_path.relative_to(root)),
                    "cpp_result_file": str(cpp_path.relative_to(root)),
                    "python_result_file": str(python_path.relative_to(root)),
                    "cpp": cpp,
                    "python": python_result,
                    "comparisons": comparisons,
                }
            )

    compiler_version = command_output(["c++", "--version"], root)
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    benchmark = {
        "status": "formal_serial_benchmark",
        "config": config,
        "compiler": {
            "command": "c++ -std=c++17 -O2 -Wall -Wextra -pedantic src/cpp_serial.cpp -o build/cpp_serial",
            "version": compiler_version,
            "optimization": "-O2",
            "standard": "C++17",
        },
        "platform": platform.platform(),
        "representations": {
            "cpp": "matrix-free five-point stencil; no sparse matrix storage; row-major k=row*n+column",
            "python": "SciPy CSR matrix A plus LinearOperator preconditioners",
            "fairness": "same saved RHS file, zero initial vector, rtol/atol/maxiter, warm-up and repeat counts; I/O excluded from solve timers",
        },
        "timing_definition": config["timing_scope"],
        "solver_name_mapping": {"cg": "none", "jacobi_pcg": "jacobi", "line_pcg": "line_x"},
        "cases": rows,
    }
    output_path.write_text(json.dumps(benchmark, indent=2))
    print(json.dumps({"output": str(output_path), "cases": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
