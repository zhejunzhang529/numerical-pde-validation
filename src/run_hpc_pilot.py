#!/usr/bin/env python3
"""Run the bounded SC1 HPC pilot into an independent results directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str], timeout: int | None = None, env: dict[str, str] | None = None) -> dict:
    start = time.perf_counter()
    try:
        completed = subprocess.run(
            command, cwd=ROOT, env=env, capture_output=True, text=True,
            timeout=timeout, check=True,
        )
        return {
            "status": "completed",
            "returncode": completed.returncode,
            "elapsed_seconds": time.perf_counter() - start,
            "stdout": completed.stdout[-4000:],
            "stderr": completed.stderr[-4000:],
        }
    except subprocess.TimeoutExpired as error:
        return {
            "status": "timeout",
            "returncode": None,
            "elapsed_seconds": time.perf_counter() - start,
            "stdout": str(error.stdout or "")[-4000:],
            "stderr": str(error.stderr or "")[-4000:],
        }
    except subprocess.CalledProcessError as error:
        return {
            "status": "failed",
            "returncode": error.returncode,
            "elapsed_seconds": time.perf_counter() - start,
            "stdout": (error.stdout or "")[-4000:],
            "stderr": (error.stderr or "")[-4000:],
        }


def export_case(n: int, epsilon: float, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    return run(
        [
            sys.executable,
            "src/cpp_export_case.py",
            "--n",
            str(n),
            "--epsilon",
            f"{epsilon:.17g}",
            "--rhs-mode",
            "wide_144",
            "--output",
            str(path.relative_to(ROOT)),
        ]
    )


def run_solver(
    executable: Path,
    case: Path,
    output: Path,
    representation: str,
    solver: str,
    warmup: int = 0,
    repeats: int = 1,
    profile: bool = False,
    threads: int | None = None,
    timeout: int | None = None,
) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if threads is not None:
        env.update(
            {
                "OMP_NUM_THREADS": str(threads),
                "OMP_PROC_BIND": "close",
                "OMP_PLACES": "cores",
            }
        )
    return run(
        [
            str(executable),
            str(case),
            str(output),
            "--representation",
            representation,
            "--solver",
            solver,
            "--warmup",
            str(warmup),
            "--repeats",
            str(repeats),
            "--profile",
            "1" if profile else "0",
        ],
        timeout=timeout,
        env=env,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sc1_hpc_pilot.json")
    parser.add_argument("--output", default="results/sc1_hpc_pilot/summary.json")
    parser.add_argument("--case-dir", default="results/sc1_hpc_pilot/cases")
    parser.add_argument("--serial-executable", default="build/sc1_hpc_serial")
    parser.add_argument("--openmp-executable", default="build/sc1_hpc_openmp")
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text())
    case_dir = ROOT / args.case_dir
    output_path = ROOT / args.output
    case_dir.mkdir(parents=True, exist_ok=True)
    serial = ROOT / args.serial_executable
    openmp = ROOT / args.openmp_executable
    records: list[dict] = []

    for epsilon in config["pilot_cases"]["matrix_free_serial_n256"]["epsilons"]:
        case = case_dir / f"n256_eps{epsilon:.0e}.txt"
        export_record = export_case(256, epsilon, case)
        output = case_dir / f"n256_eps{epsilon:.0e}_matrix_free_serial.json"
        solve_record = run_solver(
            serial, case, output, "matrix_free", "all",
            timeout=config["timeout_seconds"]["n256"],
        )
        records.append(
            {
                "group": "matrix_free_serial_n256",
                "n": 256,
                "epsilon": epsilon,
                "case": str(case.relative_to(ROOT)),
                "output": str(output.relative_to(ROOT)),
                "export": export_record,
                "run": solve_record,
            }
        )

    for epsilon in config["pilot_cases"]["representation_n512"]["epsilons"]:
        case = case_dir / f"n512_eps{epsilon:.0e}.txt"
        export_record = export_case(512, epsilon, case)
        for representation in ("matrix_free", "csr"):
            for solver in ("cg", "line_pcg"):
                output = case_dir / f"n512_eps{epsilon:.0e}_{representation}_{solver}.json"
                solve_record = run_solver(
                    serial, case, output, representation, solver,
                    timeout=config["timeout_seconds"]["n512"],
                )
                records.append(
                    {
                        "group": "representation_n512",
                        "n": 512,
                        "epsilon": epsilon,
                        "representation": representation,
                        "solver": solver,
                        "case": str(case.relative_to(ROOT)),
                        "output": str(output.relative_to(ROOT)),
                        "export": export_record,
                        "run": solve_record,
                    }
                )

    epsilon = config["pilot_cases"]["openmp_n512"]["epsilon"]
    case = case_dir / f"n512_eps{epsilon:.0e}_scaling.txt"
    export_record = export_case(512, epsilon, case)
    for label, executable, threads in [
        ("serial_cpp", serial, None),
        ("openmp_1t", openmp, 1),
        ("openmp_4t", openmp, 4),
        ("openmp_12t", openmp, 12),
    ]:
        output = case_dir / f"n512_eps{epsilon:.0e}_{label}_line.json"
        solve_record = run_solver(
            executable,
            case,
            output,
            "matrix_free",
            "line_pcg",
            warmup=1,
            repeats=3,
            threads=threads,
            timeout=config["timeout_seconds"]["n512"],
        )
        records.append(
            {
                "group": "openmp_n512",
                "n": 512,
                "epsilon": epsilon,
                "label": label,
                "threads": 1 if threads is None else threads,
                "case": str(case.relative_to(ROOT)),
                "output": str(output.relative_to(ROOT)),
                "export": export_record,
                "run": solve_record,
            }
        )

    for epsilon in config["pilot_cases"]["profiling"]["epsilons"]:
        case = case_dir / f"n512_eps{epsilon:.0e}_profiling.txt"
        export_record = export_case(512, epsilon, case)
        for threads in config["pilot_cases"]["profiling"]["threads"]:
            for enabled in (False, True):
                output = case_dir / f"n512_eps{epsilon:.0e}_t{threads}_profile{int(enabled)}.json"
                solve_record = run_solver(
                    openmp,
                    case,
                    output,
                    "matrix_free",
                    "line_pcg",
                    threads=threads,
                    profile=enabled,
                    timeout=config["timeout_seconds"]["n512"],
                )
                records.append(
                    {
                        "group": "profiling",
                        "n": 512,
                        "epsilon": epsilon,
                        "threads": threads,
                        "instrumentation": enabled,
                        "case": str(case.relative_to(ROOT)),
                        "output": str(output.relative_to(ROOT)),
                        "export": export_record,
                        "run": solve_record,
                    }
                )

    result = {
        "status": "sc1_hpc_pilot_completed",
        "config": config,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "platform": platform.platform(),
        "compiler_flags": {
            "serial": "clang++ -std=c++17 -O2 -Wall -Wextra -pedantic src/hpc_unified.cpp -o build/sc1_hpc_serial",
            "openmp": "clang++ -std=c++17 -O2 -Wall -Wextra -pedantic -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include -L/opt/homebrew/opt/libomp/lib -Wl,-rpath,/opt/homebrew/opt/libomp/lib src/hpc_unified.cpp -lomp -o build/sc1_hpc_openmp",
        },
        "records": records,
        "result_boundary": "pilot only; not formal benchmark; input generation and I/O excluded from solve timing",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(output_path), "records": len(records)}, indent=2))


if __name__ == "__main__":
    main()
