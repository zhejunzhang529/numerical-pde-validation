#!/usr/bin/env python3
"""Run only the missing n=1024 V2 algorithm-convergence cases.

The four qualifying n=1024 pilot records are referenced in the extension
manifest and are never rerun. New cases use the existing V2 executable,
matrix-free serial baseline, wide-144 manufactured RHS, zero initial guess,
and one non-repeated solve per missing solver/epsilon pair.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def epsilon_tag(value: float) -> str:
    return f"{value:.0e}"


def run_one(executable: Path, case: Path, output: Path, log: Path,
            solver: str, timeout: float) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(executable.resolve()), str(case.resolve()), str(output.resolve()),
        "--representation", "matrix_free", "--solver", solver,
        "--variant", "baseline", "--warmup", "0", "--repeats", "1",
        "--profile", "0",
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    started = time.perf_counter()
    timed_out = False
    try:
        completed = subprocess.run(
            ["/usr/bin/time", "-l", *command], cwd=ROOT, env=env,
            capture_output=True, text=True, timeout=timeout, check=False,
        )
        wrapper_returncode = completed.returncode
        stdout, stderr = completed.stdout, completed.stderr
    except subprocess.TimeoutExpired as error:
        wrapper_returncode = 124
        timed_out = True
        stdout = error.stdout or ""
        stderr = (error.stderr or "") + f"\nTimeout after {timeout} seconds\n"
    driver_seconds = time.perf_counter() - started
    log.write_text(stdout + "\n--- stderr and /usr/bin/time -l ---\n" + stderr)
    max_rss_bytes = None
    for line in stderr.splitlines():
        if "maximum resident set size" in line:
            try:
                max_rss_bytes = int(line.rsplit(None, 1)[-1]) * 1024
            except ValueError:
                pass
    solver_output_pass = False
    if output.exists():
        try:
            payload = json.loads(output.read_text())
            solver_output_pass = all(
                item.get("all_timed_repeats_pass") is True
                for item in payload.get("solvers", {}).values()
            ) and bool(payload.get("solvers"))
        except (OSError, ValueError):
            solver_output_pass = False
    return {
        "command": command,
        "wrapper": "/usr/bin/time -l",
        "requested_threads": 1,
        "wrapper_returncode": wrapper_returncode,
        "returncode": 0 if solver_output_pass else wrapper_returncode,
        "solver_output_pass": solver_output_pass,
        "timed_out": timed_out,
        "driver_wall_seconds": driver_seconds,
        "max_rss_bytes": max_rss_bytes,
        "output": str(output.relative_to(ROOT)),
        "log": str(log.relative_to(ROOT)),
    }


def export_case(case: Path, epsilon: float) -> None:
    if case.exists():
        return
    case.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "python3", str(ROOT / "src/cpp_export_case.py"),
        "--n", "1024", "--epsilon", str(epsilon),
        "--rhs-mode", "wide_144", "--output", str(case.relative_to(ROOT)),
    ], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sc1_hpc_formal_v2_extension.json")
    parser.add_argument("--output", default="results/sc1_hpc_formal_v2_extension")
    parser.add_argument("--serial", default="build/sc1_hpc_v2_serial")
    args = parser.parse_args()

    config_path = ROOT / args.config
    output_root = ROOT / args.output
    config = json.loads(config_path.read_text())
    cases_dir = output_root / "cases"
    records_dir = output_root / "records"
    records_dir.mkdir(parents=True, exist_ok=True)

    reused = []
    for item in config["reused_records"]:
        source = ROOT / item["source"]
        source_payload = json.loads(source.read_text())
        source_provenance = json.loads((ROOT / "results/sc1_hpc_formal_v2/n1024_pilot/provenance.json").read_text())
        reused.append({
            **item,
            "source_sha256": sha256(source),
            "source_provenance_sha256": source_provenance["source_sha256"],
            "source_config_sha256": source_provenance["config_sha256"],
            "record_status": source_payload.get("status"),
            "true_residual_verified": all(
                result.get("true_residual_satisfies") is True
                for solver_data in source_payload.get("solvers", {}).values()
                for result in [solver_data["timed_results"][0]["result"]]
            ),
        })

    new_entries = []
    reused_keys = {(float(item["epsilon"]), item["solver"])
                   for item in config["reused_records"]}
    for epsilon in config["epsilons"]:
        case = cases_dir / f"n1024_eps{epsilon_tag(epsilon)}.txt"
        export_case(case, epsilon)
        for solver in config["solvers"]:
            if (float(epsilon), solver) in reused_keys:
                continue
            new_entries.append({
                "n": 1024, "epsilon": epsilon, "case": str(case),
                "representation": "matrix_free", "variant": "baseline",
                "solver": solver, "implementation": "serial_cpp",
                "threads": 1,
            })

    run_records = []
    for index, entry in enumerate(new_entries):
        tag = f"order{index:02d}_n1024_eps{epsilon_tag(entry['epsilon'])}_{entry['solver']}_matrix_free_baseline_serial_cpp"
        output = records_dir / f"{tag}.json"
        log = records_dir / f"{tag}.log"
        metadata = run_one(ROOT / args.serial, ROOT / entry["case"], output,
                           log, entry["solver"], float(config["timeout_seconds"]))
        metadata.update(entry)
        metadata.update({"phase": "algorithm_scan_extension",
                         "order_index": index, "warmup": 0, "repeats": 1,
                         "profile": False})
        run_records.append(metadata)
        if metadata["returncode"] != 0 or metadata["timed_out"]:
            break

    schedule = {
        "phase": "algorithm_scan_extension",
        "requested_new_records": len(new_entries),
        "completed_new_records": len(run_records),
        "reused_records": reused,
        "new_records": run_records,
    }
    (output_root / "schedule.json").write_text(json.dumps(schedule, indent=2) + "\n")
    provenance = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": sha256(ROOT / "src/hpc_unified.cpp"),
        "config_sha256": sha256(config_path),
        "phase": "algorithm_scan_extension",
        "protocol_version": config["protocol_version"],
        "reused_record_count": len(reused),
        "new_record_count": len(run_records),
        "timeout_seconds": config["timeout_seconds"],
        "compile_commands": {
            "serial": "/usr/bin/clang++ -std=c++17 -O2 -Wall -Wextra -pedantic src/hpc_unified.cpp -o build/sc1_hpc_v2_serial",
        },
    }
    (output_root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    failed = [item for item in run_records if item["returncode"] != 0 or item["timed_out"]]
    print(json.dumps({"phase": "algorithm_scan_extension",
                      "requested_new_records": len(new_entries),
                      "completed_new_records": len(run_records),
                      "reused_records": len(reused),
                      "failed": len(failed),
                      "output": str(output_root)}, indent=2))
    raise SystemExit(1 if failed or len(run_records) != len(new_entries) else 0)


if __name__ == "__main__":
    main()
