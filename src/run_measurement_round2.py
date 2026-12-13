#!/usr/bin/env python3
"""Run the bounded SC1 baseline/variant timing and profiling pilot.

All outputs are written below results/sc1_measurement_round2.  The driver
launches one timed repeat per process so the variant and implementation order
can be balanced explicitly and every raw JSON record is retained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_command(command: list[str], output_path: Path, log_path: Path,
                threads: int | None, timeout: float) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
    start = time.perf_counter()
    timed_out = False
    try:
        completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                                   text=True, timeout=timeout, check=False)
        return_code = completed.returncode
        stdout, stderr = completed.stdout, completed.stderr
    except subprocess.TimeoutExpired as error:
        timed_out = True
        return_code = 124
        stdout = error.stdout or ""
        stderr = (error.stderr or "") + f"\nTimeout after {timeout} seconds\n"
    driver_seconds = time.perf_counter() - start
    log_path.write_text(stdout + "\n--- stderr ---\n" + stderr)
    return {
        "command": command,
        "threads_environment": threads,
        "returncode": return_code,
        "timed_out": timed_out,
        "driver_wall_seconds": driver_seconds,
        "output": str(output_path),
        "log": str(log_path),
    }


def export_case(case_path: Path, n: int, epsilon: float) -> None:
    case_path.parent.mkdir(parents=True, exist_ok=True)
    relative = case_path.relative_to(ROOT)
    subprocess.run([
        sys.executable, str(ROOT / "src/cpp_export_case.py"),
        "--n", str(n), "--epsilon", str(epsilon), "--rhs-mode", "wide_144",
        "--output", str(relative),
    ], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", required=True)
    parser.add_argument("--openmp", required=True)
    parser.add_argument("--config", default="configs/sc1_hpc_measurement_round2.json")
    parser.add_argument("--output", default="results/sc1_measurement_round2")
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()
    config_path = ROOT / args.config
    config = json.loads(config_path.read_text())
    output_root = ROOT / args.output
    output_root.mkdir(parents=True, exist_ok=True)
    cases_dir = output_root / "cases"
    timed_dir = output_root / "timed_runs"
    profile_dir = output_root / "profiling_runs"
    epsilons = config["timed"]["epsilons"]
    for epsilon in epsilons:
        export_case(cases_dir / f"n512_eps{epsilon:.0e}.txt", 512, epsilon)
    for epsilon in config["profiling"]["epsilons"]:
        export_case(cases_dir / f"n512_eps{epsilon:.0e}_profiling.txt", 512, epsilon)

    implementations = [
        ("serial_cpp", args.serial, None),
        ("openmp_1", args.openmp, 1),
        ("openmp_4", args.openmp, 4),
        ("openmp_12", args.openmp, 12),
    ]
    variants = config["timed"]["variants"]
    timed_records = []
    order_index = 0
    for epsilon in epsilons:
        case_path = cases_dir / f"n512_eps{epsilon:.0e}.txt"
        entries = [(variant, label, executable, threads)
                   for variant in variants
                   for label, executable, threads in implementations]
        for repetition in range(config["timed"]["timed_repeats_per_configuration"]):
            sequence = entries if repetition % 2 == 0 else list(reversed(entries))
            for variant, label, executable, threads in sequence:
                stem = f"order{order_index:03d}_{case_path.stem}_{variant}_{label}"
                output_path = timed_dir / f"{stem}.json"
                log_path = timed_dir / f"{stem}.log"
                command = [
                    executable, str(case_path), str(output_path),
                    "--representation", "matrix_free", "--solver", "line_pcg",
                    "--variant", variant, "--warmup", "1", "--repeats", "1",
                    "--profile", "0",
                ]
                record = run_command(command, output_path, log_path, threads, args.timeout)
                record.update({"order_index": order_index, "epsilon": epsilon,
                               "variant": variant, "implementation": label,
                               "threads": threads, "repetition": repetition,
                               "case": str(case_path)})
                timed_records.append(record)
                order_index += 1

    profile_records = []
    profile_order = 0
    profile_entries = [
        (variant, f"openmp_{threads}", args.openmp, threads)
        for variant in config["profiling"]["variants"]
        for threads in config["profiling"]["threads"]
    ]
    for epsilon in config["profiling"]["epsilons"]:
        case_path = cases_dir / f"n512_eps{epsilon:.0e}_profiling.txt"
        for repetition in range(config["profiling"]["paired_repeats"]):
            for variant, label, executable, threads in profile_entries:
                states = [0, 1] if repetition % 2 == 0 else [1, 0]
                for profile_state in states:
                    state_label = f"profile_{profile_state}"
                    stem = f"order{profile_order:03d}_{case_path.stem}_{variant}_{label}_{state_label}"
                    output_path = profile_dir / f"{stem}.json"
                    log_path = profile_dir / f"{stem}.log"
                    command = [
                        executable, str(case_path), str(output_path),
                        "--representation", "matrix_free", "--solver", "line_pcg",
                        "--variant", variant, "--warmup", "0", "--repeats", "1",
                        "--profile", str(profile_state),
                    ]
                    record = run_command(command, output_path, log_path, threads, args.timeout)
                    record.update({"order_index": profile_order, "epsilon": epsilon,
                                   "variant": variant, "implementation": label,
                                   "threads": threads, "repetition": repetition,
                                   "profile": bool(profile_state), "case": str(case_path)})
                    profile_records.append(record)
                    profile_order += 1

    provenance = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": sha256(ROOT / "src/hpc_unified.cpp"),
        "config_sha256": sha256(config_path),
        "serial_executable": str(Path(args.serial).resolve()),
        "openmp_executable": str(Path(args.openmp).resolve()),
        "compiler_command_recorded_in": "reports/sc1_measurement_round2_note.md",
        "timed_record_count": len(timed_records),
        "profiling_record_count": len(profile_records),
        "timing_scope": config["timing_boundaries"],
    }
    (output_root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (output_root / "timed_schedule.json").write_text(json.dumps(timed_records, indent=2) + "\n")
    (output_root / "profiling_schedule.json").write_text(json.dumps(profile_records, indent=2) + "\n")
    summary = {
        "status": "sc1_hpc_measurement_round2_raw_runs",
        "config": str(config_path),
        "provenance": provenance,
        "timed_schedule": str(output_root / "timed_schedule.json"),
        "profiling_schedule": str(output_root / "profiling_schedule.json"),
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    failed = [record for record in timed_records + profile_records if record["returncode"] != 0]
    print(json.dumps({"timed_records": len(timed_records), "profiling_records": len(profile_records),
                      "failed_processes": len(failed), "output": str(output_root)}, indent=2))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
