#!/usr/bin/env python3
"""Audit row counts, figure assets and source hashes for saved V2 analysis."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_rows(path: Path) -> int:
    with path.open(newline="") as handle:
        return max(0, sum(1 for _ in csv.reader(handle)) - 1)


def main() -> None:
    parser = __import__("argparse").ArgumentParser()
    parser.add_argument("--root", default="results/sc1_hpc_formal_v2_analysis")
    parser.add_argument("--output", default="results/sc1_hpc_formal_v2_analysis/audit.json")
    args = parser.parse_args()
    root = ROOT / args.root
    figures = root / "figures"
    expected_csv = {
        "algorithm_scan_complete.csv": 60,
        "algorithm_timing_repeats.csv": 140,
        "representation_repeats.csv": 210,
        "scaling_repeats.csv": 441,
        "profiling_breakdown.csv": 24,
        "cumulative_repeats.csv": 98,
    }
    csv_checks = {}
    failures = []
    for name, expected in expected_csv.items():
        path = root / name
        actual = csv_rows(path) if path.exists() else -1
        csv_checks[name] = {"expected_rows": expected, "actual_rows": actual, "passed": actual == expected}
        if actual != expected:
            failures.append(name)
    figure_groups = [
        "figure_A_algorithm_convergence",
        "figure_B_verified_solution_time",
        "figure_C_operator_representation",
        "figure_D_openmp_strong_scaling",
        "figure_E_profiling_breakdown",
        "figure_F_cumulative_optimisation",
    ]
    figure_checks = {}
    for stem in figure_groups:
        files = {suffix: (figures / f"{stem}.{suffix}").exists() for suffix in ["svg", "pdf", "png"]}
        figure_checks[stem] = files
        if not all(files.values()):
            failures.append(stem)
    summary = json.loads((root / "analysis_summary.json").read_text())
    source = ROOT / "src/hpc_unified.cpp"
    audit = {
        "status": "sc1_hpc_formal_v2_analysis_audit",
        "solver_execution": False,
        "csv_checks": csv_checks,
        "figure_checks": figure_checks,
        "algorithm_scan_records": summary["algorithm_scan_complete_records"],
        "source_sha256": sha256(source),
        "analysis_script": "src/analyze_sc1_hpc_formal_v2.py",
        "failure_paths": failures,
        "all_checks_pass": not failures and summary["algorithm_scan_complete_records"] == 60,
    }
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"all_checks_pass": audit["all_checks_pass"], "output": str(output)}, indent=2))
    raise SystemExit(0 if audit["all_checks_pass"] else 1)


if __name__ == "__main__":
    main()
