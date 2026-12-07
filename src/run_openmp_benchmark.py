#!/usr/bin/env python3
"""Run matched serial and OpenMP C++ benchmarks on the same RHS files."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def run(command: list[str], root: Path, env: dict[str, str] | None = None) -> None:
    subprocess.run(command, cwd=root, env=env, check=True)


def command_output(command: list[str], root: Path) -> str:
    return subprocess.run(command, cwd=root, text=True, capture_output=True, check=True).stdout.strip()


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


def benchmark_env(threads: int | None) -> dict[str, str]:
    env = dict(os.environ)
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
        env["OMP_PROC_BIND"] = "close"
        env["OMP_PLACES"] = "cores"
    return env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/openmp_benchmark.json")
    parser.add_argument("--serial-executable", default="build/cpp_serial")
    parser.add_argument("--openmp-executable", default="build/cpp_serial_openmp")
    parser.add_argument("--output", default="results/openmp_benchmark.json")
    parser.add_argument("--case-dir", default="results/openmp_benchmark_cases")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / args.config).read_text())
    case_dir = root / args.case_dir
    case_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    thread_counts = [int(value) for value in config["thread_counts"]]

    for n in [int(value) for value in config["interior_points"]]:
        for epsilon in [float(value) for value in config["epsilons"]]:
            epsilon_tag = f"{epsilon:.0e}".replace("+", "")
            tag = f"n{n}_eps{epsilon_tag}"
            case_path = case_dir / f"{tag}.txt"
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
            runs: list[dict] = []
            specifications = [("serial_cpp", root / args.serial_executable, None)]
            specifications.extend(
                (f"openmp_{threads}t", root / args.openmp_executable, threads)
                for threads in thread_counts
            )
            for label, executable, threads in specifications:
                output_path = case_dir / f"{tag}_{label}.txt"
                run(
                    [str(executable), str(case_path), str(output_path), "--benchmark"],
                    root,
                    env=benchmark_env(threads),
                )
                parsed = attach_timed_results(parse_cpp_benchmark(output_path))
                runs.append(
                    {
                        "label": label,
                        "implementation": "serial_cpp" if threads is None else "openmp_cpp",
                        "threads": 1 if threads is None else threads,
                        "environment": {
                            "OMP_NUM_THREADS": None if threads is None else str(threads),
                            "OMP_PROC_BIND": None if threads is None else "close",
                            "OMP_PLACES": None if threads is None else "cores",
                        },
                        "result_file": str(output_path.relative_to(root)),
                        "benchmark": parsed,
                    }
                )

            serial = next(row for row in runs if row["label"] == "serial_cpp")["benchmark"]
            for row in runs:
                row["speedup_vs_serial"] = {}
                for solver, serial_solver in serial["solvers"].items():
                    solver_result = row["benchmark"]["solvers"][solver]
                    row["speedup_vs_serial"][solver] = {
                        "solve": serial_solver["median_solve_seconds"] / solver_result["median_solve_seconds"],
                        "total": serial_solver["median_total_seconds"] / solver_result["median_total_seconds"],
                    }
            rows.append(
                {
                    "tag": tag,
                    "n": n,
                    "epsilon": epsilon,
                    "rhs_file": str(case_path.relative_to(root)),
                    "rhs_purpose": config["rhs_purpose"],
                    "runs": runs,
                }
            )

    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "status": config.get("result_status", "formal_openmp_thread_benchmark"),
        "config": config,
        "compiler": {
            "command_serial": "clang++ -std=c++17 -O2 -Wall -Wextra -pedantic src/cpp_serial.cpp -o build/cpp_serial",
            "command_openmp": "clang++ -std=c++17 -O2 -Wall -Wextra -pedantic -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include -L/opt/homebrew/opt/libomp/lib -Wl,-rpath,/opt/homebrew/opt/libomp/lib src/cpp_serial.cpp -lomp -o build/cpp_serial_openmp",
            "version": command_output(["/usr/bin/clang++", "--version"], root),
            "libomp_prefix": "/opt/homebrew/opt/libomp",
        },
        "platform": platform.platform(),
        "representations": {
            "cpp": "matrix-free five-point stencil; no sparse matrix storage; row-major k=row*n+column",
            "fairness": "same saved RHS, source, flags, tolerance, initial vector, warm-up and repeat counts; input/output excluded from solve timing",
        },
        "timing_note": "The current benchmark reports preconditioner setup and solver total time; individual preconditioner-apply time is not separately instrumented.",
        "result_note": config.get("result_note", ""),
        "cases": rows,
    }
    output_path.write_text(json.dumps(result, indent=2))
    print(json.dumps({"output": str(output_path), "cases": len(rows), "runs_per_case": 1 + len(thread_counts)}, indent=2))


if __name__ == "__main__":
    main()
