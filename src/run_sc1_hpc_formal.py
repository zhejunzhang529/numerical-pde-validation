#!/usr/bin/env python3
"""Execute the staged SC1 formal HPC protocol in an independent result tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def epsilon_tag(value: float) -> str:
    return f"{value:.0e}"


def run_command(command: list[str], output_path: Path, log_path: Path,
                requested_threads: int, timeout: float) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(requested_threads)
    wrapped = ["/usr/bin/time", "-l"] + command
    start = time.perf_counter()
    timed_out = False
    try:
        completed = subprocess.run(wrapped, cwd=ROOT, env=env, capture_output=True,
                                   text=True, timeout=timeout, check=False)
        returncode = completed.returncode
        stdout, stderr = completed.stdout, completed.stderr
    except subprocess.TimeoutExpired as error:
        returncode = 124
        timed_out = True
        stdout = error.stdout or ""
        stderr = (error.stderr or "") + f"\nTimeout after {timeout} seconds\n"
    driver_seconds = time.perf_counter() - start
    log_path.write_text(stdout + "\n--- stderr and /usr/bin/time -l ---\n" + stderr)
    match = re.search(r"maximum resident set size \(kbytes\):\s+(\d+)", stderr)
    max_rss_bytes = int(match.group(1)) * 1024 if match else None
    solver_output_pass = False
    if output_path.exists():
        try:
            output_json = json.loads(output_path.read_text())
            solver_output_pass = all(
                payload.get("all_timed_repeats_pass") is True
                for payload in output_json.get("solvers", {}).values()
            ) and bool(output_json.get("solvers"))
        except (OSError, ValueError):
            solver_output_pass = False
    return {
        "command": command,
        "wrapper": "/usr/bin/time -l",
        "requested_threads": requested_threads,
        "returncode": 0 if solver_output_pass else returncode,
        "wrapper_returncode": returncode,
        "solver_output_pass": solver_output_pass,
        "timed_out": timed_out,
        "driver_wall_seconds": driver_seconds,
        "max_rss_bytes": max_rss_bytes,
        "output": str(output_path.relative_to(ROOT)),
        "log": str(log_path.relative_to(ROOT)),
    }


def ensure_case(cases_dir: Path, n: int, epsilon: float) -> Path:
    path = cases_dir / f"n{n}_eps{epsilon_tag(epsilon)}.txt"
    if not path.exists():
        subprocess.run([
            sys.executable, str(ROOT / "src/cpp_export_case.py"),
            "--n", str(n), "--epsilon", str(epsilon), "--rhs-mode", "wide_144",
            "--output", str(path.relative_to(ROOT)),
        ], cwd=ROOT, check=True)
    return path


def execute_entries(config: dict, phase: str, entries: list[dict],
                    serial: str, openmp: str, timeout: float,
                    warmup: int, repeats: int, output_root: Path,
                    profile: bool = False) -> list[dict]:
    phase_root = output_root / phase
    record_root = phase_root / "records"
    records = []
    for index, entry in enumerate(entries):
        executable = serial if entry["implementation"] == "serial_cpp" else openmp
        threads = int(entry.get("threads", 1))
        case_path = Path(entry["case"])
        label = (
            f"order{index:03d}_n{entry['n']}_eps{epsilon_tag(entry['epsilon'])}_"
            f"{entry['representation']}_{entry['solver']}_{entry['variant']}_"
            f"{entry['implementation']}_profile{int(entry.get('profile_state', profile))}"
        )
        out = record_root / f"{label}.json"
        log = record_root / f"{label}.log"
        command = [
            executable, str(case_path), str(out),
            "--representation", entry["representation"],
            "--solver", entry["solver"],
            "--variant", entry["variant"],
            "--warmup", str(warmup), "--repeats", str(repeats),
                    "--profile", "1" if entry.get("profile_state", profile) else "0",
        ]
        record = run_command(command, out, log, threads, timeout)
        record.update(entry)
        record.update({"order_index": index, "phase": phase,
                       "warmup": warmup, "repeats": repeats,
                       "profile": bool(entry.get("profile_state", profile))})
        records.append(record)
        if record["returncode"] != 0:
            # Preserve the failure record and stop this phase without silently
            # changing tolerance, RHS or maximum iterations.
            break
    (phase_root / "schedule.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


def case_entries(cases_dir: Path, n_values: list[int], eps_values: list[float],
                 representation: str, variant: str, solvers: list[str],
                 implementations: list[str]) -> list[dict]:
    entries = []
    for n in n_values:
        for epsilon in eps_values:
            case = ensure_case(cases_dir, n, epsilon)
            for solver in solvers:
                for implementation in implementations:
                    threads = 1 if implementation == "serial_cpp" else int(implementation.split("_")[-1])
                    entries.append({"n": n, "epsilon": epsilon, "case": str(case),
                                    "representation": representation, "variant": variant,
                                    "solver": solver, "implementation": implementation,
                                    "threads": threads})
    return entries


def build_entries(config: dict, phase: str, cases_dir: Path) -> tuple[list[dict], int, int, float]:
    if phase == "algorithm_scan":
        spec = config["algorithm_scan"]
        return case_entries(cases_dir, spec["n"], spec["epsilons"], spec["representation"], spec["variant"], spec["solvers"], spec["implementations"]), spec["warmup"], spec["repeats"], 180.0
    if phase == "n1024_pilot":
        spec = config["n1024_pilot"]
        entries = []
        for item in spec["cases"]:
            case = ensure_case(cases_dir, spec["n"], item["epsilon"])
            entries.append({"n": spec["n"], "epsilon": item["epsilon"], "case": str(case),
                            "representation": spec["representation"], "variant": spec["variant"],
                            "solver": item["solver"], "implementation": "serial_cpp", "threads": 1})
        return entries, spec["warmup"], spec["repeats"], spec["timeout_seconds"]
    if phase == "algorithm_timing":
        spec = config["algorithm_timing"]
        entries = case_entries(cases_dir, spec["n"], spec["epsilons"], spec["representation"], spec["variant"], spec["solvers"], ["serial_cpp"])
        return entries, spec["warmup"], spec["repeats"], 120.0
    if phase == "representation":
        spec = config["representation"]
        entries = []
        for n in spec["n"]:
            for epsilon in spec["epsilons"]:
                case = ensure_case(cases_dir, n, epsilon)
                for item in spec["cases"]:
                    entries.append({"n": n, "epsilon": epsilon, "case": str(case),
                                    "representation": item["representation"], "variant": item["variant"],
                                    "solver": item["solver"], "implementation": "serial_cpp", "threads": 1})
        return entries, spec["warmup"], spec["repeats"], 120.0
    if phase == "scaling":
        spec = config["scaling"]
        entries = []
        eps_grid = list(spec["epsilons"])
        for n in spec["n"]:
            for epsilon in eps_grid:
                case = ensure_case(cases_dir, n, epsilon)
                entries.append({"n": n, "epsilon": epsilon, "case": str(case),
                                "representation": spec["representation"], "variant": spec["variant"],
                                "solver": spec["solver"], "implementation": "serial_cpp", "threads": 1})
                for threads in spec["threads"]:
                    entries.append({"n": n, "epsilon": epsilon, "case": str(case),
                                    "representation": spec["representation"], "variant": spec["variant"],
                                    "solver": spec["solver"], "implementation": f"openmp_{threads}", "threads": threads})
        if spec.get("extra_isotropic"):
            n = spec["extra_isotropic"]["n"]; epsilon = spec["extra_isotropic"]["epsilon"]
            case = ensure_case(cases_dir, n, epsilon)
            entries.append({"n": n, "epsilon": epsilon, "case": str(case), "representation": spec["representation"], "variant": spec["variant"], "solver": spec["solver"], "implementation": "serial_cpp", "threads": 1})
            for threads in spec["threads"]:
                entries.append({"n": n, "epsilon": epsilon, "case": str(case), "representation": spec["representation"], "variant": spec["variant"], "solver": spec["solver"], "implementation": f"openmp_{threads}", "threads": threads})
        return entries, spec["warmup"], spec["repeats"], 300.0
    if phase == "profiling":
        spec = config["profiling"]
        entries = []
        for n in spec["n"]:
            for epsilon in spec["epsilons"]:
                case = ensure_case(cases_dir, n, epsilon)
                for threads in spec["threads"]:
                    for profile in (False, True):
                        entries.append({"n": n, "epsilon": epsilon, "case": str(case), "representation": spec["representation"], "variant": spec["variant"], "solver": spec["solver"], "implementation": f"openmp_{threads}", "threads": threads, "profile_state": profile})
        return entries, 0, 1, 300.0
    if phase == "cumulative_chain":
        spec = config["cumulative_chain"]
        entries = []
        for n in spec["n"]:
            for epsilon in spec["epsilons"]:
                case = ensure_case(cases_dir, n, epsilon)
                for step in spec["steps"]:
                    implementation = step["implementation"]
                    threads = int(step.get("threads", 1))
                    entries.append({
                        "n": n, "epsilon": epsilon, "case": str(case),
                        "representation": step["representation"],
                        "variant": step["variant"], "solver": step["solver"],
                        "implementation": implementation, "threads": threads,
                        "chain_label": step["label"],
                    })
        return entries, spec["warmup"], spec["repeats"], 300.0
    raise ValueError(f"unknown phase {phase}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["algorithm_scan", "n1024_pilot", "algorithm_timing", "representation", "scaling", "profiling", "cumulative_chain"], required=True)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--openmp", required=True)
    parser.add_argument("--config", default="configs/sc1_hpc_formal.json")
    parser.add_argument("--output", default="results/sc1_hpc_formal")
    args = parser.parse_args()
    config_path = ROOT / args.config
    config = json.loads(config_path.read_text())
    output_root = ROOT / args.output
    cases_dir = output_root / "cases"
    entries, warmup, repeats, timeout = build_entries(config, args.phase, cases_dir)
    records = execute_entries(config, args.phase, entries, args.serial, args.openmp, timeout,
                              warmup, repeats, output_root, False)
    provenance = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": sha256(ROOT / "src/hpc_unified.cpp"),
        "config_sha256": sha256(config_path),
        "serial_executable": str(Path(args.serial).resolve()),
        "openmp_executable": str(Path(args.openmp).resolve()),
        "phase": args.phase, "requested_entry_count": len(entries),
        "record_count": len(records), "timeout_seconds": timeout,
        "warmup": warmup, "repeats": repeats,
        "compile_commands": {
            "serial": "/usr/bin/clang++ -std=c++17 -O2 -Wall -Wextra -pedantic src/hpc_unified.cpp -o build/sc1_hpc_formal_serial",
            "openmp": "/usr/bin/clang++ -std=c++17 -O2 -Wall -Wextra -pedantic -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include -L/opt/homebrew/opt/libomp/lib -Wl,-rpath,/opt/homebrew/opt/libomp/lib src/hpc_unified.cpp -lomp -o build/sc1_hpc_formal_openmp",
        },
    }
    phase_root = output_root / args.phase
    (phase_root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    failed = [record for record in records if record["returncode"] != 0 or record["timed_out"]]
    print(json.dumps({"phase": args.phase, "requested": len(entries), "completed": len(records), "failed": len(failed), "output": str(phase_root), "provenance": provenance}, indent=2))
    raise SystemExit(1 if failed or len(records) != len(entries) else 0)


if __name__ == "__main__":
    main()
