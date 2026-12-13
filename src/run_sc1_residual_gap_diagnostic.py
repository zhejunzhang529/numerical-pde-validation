#!/usr/bin/env python3
"""Run one saved V1/V2 comparison on the original formal failure case."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command: list[str], output: Path, *, diagnostic: bool) -> dict:
    full = command[:]
    if diagnostic:
        full += ["--diagnostic", "--diagnostic-interval", "128", "--include-solution"]
    start = time.perf_counter()
    completed = subprocess.run(full, cwd=ROOT, capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - start
    return {
        "command": full,
        "returncode": completed.returncode,
        "wall_seconds": elapsed,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "output": str(output.relative_to(ROOT)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1", required=True)
    parser.add_argument("--v2", required=True)
    parser.add_argument("--case", default="results/sc1_hpc_formal/cases/n512_eps1e-01.txt")
    parser.add_argument("--output-dir", default="results/sc1_residual_gap_diagnostic/failure_case")
    args = parser.parse_args()

    case = ROOT / args.case
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    v1_output = output_dir / "v1_failure.json"
    v2_output = output_dir / "v2_diagnostic.json"
    base = ["{exe}", str(case), "{out}", "--representation", "matrix_free",
            "--solver", "cg", "--variant", "baseline", "--warmup", "0",
            "--repeats", "1", "--profile", "0"]
    v1_command = [args.v1 if x == "{exe}" else str(v1_output) if x == "{out}" else x for x in base]
    v2_command = [args.v2 if x == "{exe}" else str(v2_output) if x == "{out}" else x for x in base]
    v1 = run(v1_command, v1_output, diagnostic=False)
    v2 = run(v2_command, v2_output, diagnostic=True)
    summary = {
        "status": "sc1_residual_gap_diagnostic",
        "input_case": str(case.relative_to(ROOT)),
        "input_sha256": sha256(case),
        "v1": v1,
        "v2": v2,
        "expected_input_sha256": "f391a9af18a602eb1c86ded1ae61bc7409f8f22aacc38d49d22d957e39df9eef",
        "diagnostic_interval": 128,
        "v1_is_expected_to_fail": True,
        "v2_is_expected_to_pass": True,
    }
    (output_dir / "provenance.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if v1["returncode"] == 0 or v2["returncode"] != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
