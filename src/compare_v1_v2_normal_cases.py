#!/usr/bin/env python3
"""Compare saved V1 and current V2 results on a few already-generated cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ("results/sc1_hpc_formal/cases/n128_eps1e-04.txt", "cg"),
    ("results/sc1_hpc_formal/cases/n256_eps1e-02.txt", "line_pcg"),
    ("results/sc1_hpc_formal/cases/n512_eps1e-02.txt", "line_pcg"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run(executable: str, case: Path, output: Path, solver: str) -> int:
    command = [executable, str(case), str(output), "--representation", "matrix_free",
               "--solver", solver, "--variant", "baseline", "--warmup", "0",
               "--repeats", "1", "--profile", "0", "--include-solution"]
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1", required=True)
    parser.add_argument("--v2", required=True)
    parser.add_argument("--output-dir", default="results/sc1_residual_gap_diagnostic/normal_cases")
    args = parser.parse_args()
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (case_name, solver) in enumerate(CASES):
        case = ROOT / case_name
        v1_path = out_dir / f"case{index}_v1.json"
        v2_path = out_dir / f"case{index}_v2.json"
        v1_rc = run(args.v1, case, v1_path, solver)
        v2_rc = run(args.v2, case, v2_path, solver)
        v1 = json.loads(v1_path.read_text())["solvers"][solver]["timed_results"][0]["result"]
        v2 = json.loads(v2_path.read_text())["solvers"][solver]["timed_results"][0]["result"]
        rows.append({
            "case": case_name, "case_sha256": sha256(case), "solver": solver,
            "v1_returncode": v1_rc, "v2_returncode": v2_rc,
            "v1": {key: v1.get(key) for key in ("iterations", "converged", "true_residual_satisfies", "true_relative_residual")},
            "v2": {key: v2.get(key) for key in ("iterations", "converged", "true_residual_satisfies", "true_relative_residual", "final_recursive_relative_residual", "candidate_check_count", "rejected_candidate_count", "accepted_iteration", "termination_reason")},
            "solution_max_abs_v1_vs_v2": max(
                abs(a - b) for a, b in zip(v1["solution"], v2["solution"])
            ),
        })
    report = {"status": "sc1_v1_v2_normal_case_comparison", "cases": rows,
              "all_v1_pass": all(row["v1_returncode"] == 0 and row["v1"]["converged"] for row in rows),
              "all_v2_pass": all(row["v2_returncode"] == 0 and row["v2"]["converged"] for row in rows)}
    (out_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["all_v1_pass"] and report["all_v2_pass"] else 1)


if __name__ == "__main__":
    main()
