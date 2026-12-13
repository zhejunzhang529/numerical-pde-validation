#!/usr/bin/env python3
"""Benchmark the Python/SciPy CSR reference on one exported RHS file."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from cpp_verify import read_case
from prototype import (
    anisotropic_matrix,
    grid,
    make_preconditioner,
    run_cg,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    case = read_case(root / args.case)
    _, h = grid(case["n"], case["length"])
    operator_start = time.perf_counter()
    matrix = anisotropic_matrix(case["n"], h, case["epsilon"])
    operator_setup_seconds = time.perf_counter() - operator_start
    output = {
        "status": "python_sparse_benchmark",
        "representation": "scipy_csr",
        "case": args.case,
        "n": case["n"],
        "epsilon": case["epsilon"],
        "rtol": case["rtol"],
        "atol": case["atol"],
        "maxiter": case["maxiter"],
        "warmup": int(args.warmup),
        "repeats": int(args.repeats),
        "operator_setup_seconds": operator_setup_seconds,
        "timing_scope": "solver only; input/output excluded; preconditioner setup reported separately; total is setup plus median solve",
        "solvers": {},
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
    }
    for name in ["none", "jacobi", "line_x"]:
        setup_start = time.perf_counter()
        preconditioner = make_preconditioner(name, matrix, case["n"], h, case["epsilon"])
        setup_seconds = time.perf_counter() - setup_start
        diagnostic = run_cg(
            matrix,
            case["b"],
            case["rtol"],
            case["atol"],
            case["maxiter"],
            preconditioner,
            None,
            h,
            record_history=True,
        )
        if preconditioner is not None:
            preconditioner.reset_metrics()
        for _ in range(int(args.warmup)):
            run_cg(matrix, case["b"], case["rtol"], case["atol"], case["maxiter"], preconditioner, None, h, False)
        solve_times = []
        application_times = []
        for _ in range(int(args.repeats)):
            if preconditioner is not None:
                preconditioner.reset_metrics()
            start = time.perf_counter()
            result = run_cg(
                matrix,
                case["b"],
                case["rtol"],
                case["atol"],
                case["maxiter"],
                preconditioner,
                None,
                h,
                record_history=False,
            )
            solve_times.append(time.perf_counter() - start)
            application_times.append(0.0 if preconditioner is None else preconditioner.apply_seconds)
        output["solvers"][name] = {
            "preconditioner_setup_seconds": setup_seconds,
            "repeat_times_seconds": solve_times,
            "median_solve_seconds": statistics.median(solve_times),
            "std_solve_seconds": statistics.pstdev(solve_times),
            "median_application_seconds": statistics.median(application_times),
            "median_total_seconds": setup_seconds + statistics.median(solve_times),
            "iterations": diagnostic["iterations"],
            "converged": diagnostic["info"] == 0,
            "true_relative_residual": diagnostic["true_relative_residual_l2"],
            "stopping_threshold_l2": diagnostic["stopping_threshold_l2"],
            "preconditioner_metadata": {} if preconditioner is None else preconditioner.metadata,
        }
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
