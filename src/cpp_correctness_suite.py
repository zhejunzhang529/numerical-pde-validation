#!/usr/bin/env python3
"""Run the C++/Python correctness comparison over grids and anisotropies."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run(command: list[str], root: Path) -> None:
    completed = subprocess.run(command, cwd=root, text=True, capture_output=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {' '.join(command)}\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cpp_correctness.json")
    parser.add_argument("--executable", default="build/cpp_serial")
    parser.add_argument("--case-dir", default="results/cpp_correctness_cases")
    parser.add_argument("--output", default="results/cpp_correctness_suite.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / args.config).read_text())
    case_dir = root / args.case_dir
    case_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in [int(value) for value in config["interior_points"]]:
        for epsilon in [float(value) for value in config["epsilons"]]:
            epsilon_tag = f"{epsilon:.0e}".replace("+", "")
            tag = f"n{n}_eps{epsilon_tag}"
            case_path = case_dir / f"{tag}.txt"
            result_path = case_dir / f"{tag}_result.txt"
            report_path = case_dir / f"{tag}_verification.json"
            u_seed = 20261027 + n * 100 + int(round(epsilon * 1000000))
            run(
                [
                    sys.executable,
                    "src/cpp_export_case.py",
                    "--n",
                    str(n),
                    "--epsilon",
                    f"{epsilon:.17g}",
                    "--u-seed",
                    str(u_seed),
                    "--rhs-mode",
                    "random",
                    "--output",
                    str(case_path.relative_to(root)),
                ],
                root,
            )
            run(
                [
                    str(root / args.executable),
                    str(case_path),
                    str(result_path),
                ],
                root,
            )
            run(
                [
                    sys.executable,
                    "src/cpp_verify.py",
                    "--case",
                    str(case_path.relative_to(root)),
                    "--result",
                    str(result_path.relative_to(root)),
                    "--report",
                    str(report_path.relative_to(root)),
                ],
                root,
            )
            report = json.loads(report_path.read_text())
            rows.append(
                {
                    "tag": tag,
                    "n": n,
                    "epsilon": epsilon,
                    "rhs": report["rhs"],
                    "passed": report["checks"]["passed"],
                    "checks": report["checks"],
                }
            )

    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suite = {
        "status": "cpp_serial_correctness_suite",
        "config": config,
        "executable": str(root / args.executable),
        "representation": "matrix_free_five_point_stencil",
        "python_reference": "SciPy CSR matrix and LinearOperator preconditioners",
        "timing": "not collected in correctness suite",
        "cases": rows,
        "all_passed": all(row["passed"] for row in rows),
    }
    output_path.write_text(json.dumps(suite, indent=2))
    print(json.dumps(suite, indent=2))
    raise SystemExit(0 if suite["all_passed"] else 1)


if __name__ == "__main__":
    main()
