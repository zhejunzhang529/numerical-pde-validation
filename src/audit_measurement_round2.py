#!/usr/bin/env python3
"""Audit every round-2 timed repeat and summarize paired profiling data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, pstdev


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize(values: list[float]) -> dict:
    return {"count": len(values), "median_seconds": median(values),
            "mean_seconds": mean(values),
            "population_sd_seconds": pstdev(values) if len(values) > 1 else 0.0,
            "samples_seconds": values}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", default="results/sc1_measurement_round2/audit.json")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output_path = (root / args.output).resolve()
    round_root = root / "results/sc1_measurement_round2"
    timed_schedule = json.loads((round_root / "timed_schedule.json").read_text())
    profile_schedule = json.loads((round_root / "profiling_schedule.json").read_text())

    timed_groups: dict[tuple, list[dict]] = defaultdict(list)
    timed_checks = []
    for record in timed_schedule:
        json_path = root / record["output"]
        item = json.loads(json_path.read_text())
        solver = item["solvers"]["line_pcg"]
        timed_results = solver.get("timed_results", [])
        valid_shape = len(timed_results) == 1
        timed = timed_results[0] if valid_shape else {}
        result = timed.get("result", {})
        pass_record = (
            record["returncode"] == 0 and not record["timed_out"] and valid_shape
            and solver.get("all_timed_repeats_pass") is True
            and result.get("converged") is True
            and result.get("true_residual_satisfies") is True
            and math.isfinite(float(result.get("true_relative_residual", math.nan)))
            and float(result["true_relative_residual"]) <= 1e-10
            and float(timed.get("time_seconds", math.nan)) > 0.0
        )
        key = (record["epsilon"], record["variant"], record["implementation"], record["threads"])
        timed_groups[key].append({
            "repetition": record["repetition"],
            "order_index": record["order_index"],
            "time_seconds": float(timed.get("time_seconds", math.nan)),
            "iterations": result.get("iterations"),
            "converged": result.get("converged"),
            "true_residual": result.get("true_relative_residual"),
            "stopping_threshold_l2": result.get("stopping_threshold_l2"),
            "passed": pass_record,
        })
        timed_checks.append({"record": record, "json": str(json_path), "passed": pass_record,
                             "iterations": result.get("iterations"),
                             "true_residual": result.get("true_relative_residual")})

    timing_summary = []
    for key, entries in sorted(timed_groups.items(), key=lambda pair: tuple(str(x) for x in pair[0])):
        epsilon, variant, implementation, threads = key
        values = [entry["time_seconds"] for entry in sorted(entries, key=lambda x: x["repetition"])]
        timing_summary.append({
            "epsilon": epsilon, "variant": variant, "implementation": implementation,
            "threads": threads, "iterations": sorted({entry["iterations"] for entry in entries}),
            "all_repeats_count": len(entries),
            "all_repeats_pass": all(entry["passed"] for entry in entries),
            "timing": summarize(values),
            "records": entries,
        })

    by_pair = {}
    for row in timing_summary:
        by_pair[(row["epsilon"], row["variant"], row["implementation"], row["threads"])] = row
    timing_pairs = []
    for epsilon in sorted({row["epsilon"] for row in timing_summary}):
        for implementation in sorted({row["implementation"] for row in timing_summary}):
            threads_values = {row["threads"] for row in timing_summary if row["implementation"] == implementation}
            for threads in sorted(threads_values, key=lambda x: -1 if x is None else x):
                baseline = by_pair[(epsilon, "baseline", implementation, threads)]
                variant = by_pair[(epsilon, "reduced_copy", implementation, threads)]
                base_samples = [entry["time_seconds"] for entry in sorted(baseline["records"], key=lambda x: x["repetition"])]
                var_samples = [entry["time_seconds"] for entry in sorted(variant["records"], key=lambda x: x["repetition"])]
                differences = [v - b for b, v in zip(base_samples, var_samples)]
                timing_pairs.append({
                    "epsilon": epsilon, "implementation": implementation, "threads": threads,
                    "baseline_median_seconds": baseline["timing"]["median_seconds"],
                    "variant_median_seconds": variant["timing"]["median_seconds"],
                    "variant_minus_baseline_samples_seconds": differences,
                    "paired_mean_difference_seconds": mean(differences),
                    "paired_population_sd_difference_seconds": pstdev(differences),
                    "paired_mean_relative_difference": mean(
                        [(v - b) / b for b, v in zip(base_samples, var_samples)]
                    ),
                })

    profile_groups: dict[tuple, list[dict]] = defaultdict(list)
    profile_checks = []
    categories = ["operator_apply_seconds", "preconditioner_apply_seconds",
                  "dot_reduction_seconds", "vector_update_seconds"]
    for record in profile_schedule:
        json_path = root / record["output"]
        item = json.loads(json_path.read_text())
        solver = item["solvers"]["line_pcg"]
        timed = solver["timed_results"][0]
        result = timed["result"]
        metrics = result["metrics"]
        full_time = float(timed["time_seconds"])
        category_sum = sum(float(metrics[name]) for name in categories)
        unclassified = full_time - category_sum if record["profile"] else None
        valid = (
            record["returncode"] == 0 and not record["timed_out"]
            and result.get("converged") is True
            and result.get("true_residual_satisfies") is True
            and float(result["true_relative_residual"]) <= 1e-10
        )
        key = (record["epsilon"], record["variant"], record["threads"], record["repetition"])
        profile_groups[key].append({
            "profile": record["profile"], "time_seconds": full_time,
            "metrics": metrics, "category_sum_seconds": category_sum,
            "unclassified_seconds": unclassified, "passed": valid,
        })
        profile_checks.append({"record": record, "json": str(json_path), "passed": valid,
                               "true_residual": result.get("true_relative_residual")})

    profile_pairs = []
    profile_shares = []
    for key, entries in sorted(profile_groups.items(), key=lambda pair: tuple(str(x) for x in pair[0])):
        epsilon, variant, threads, repetition = key
        states = {entry["profile"]: entry for entry in entries}
        if set(states) != {False, True}:
            continue
        off, on = states[False], states[True]
        profile_pairs.append({
            "epsilon": epsilon, "variant": variant, "threads": threads,
            "repetition": repetition, "profile_off_seconds": off["time_seconds"],
            "profile_on_seconds": on["time_seconds"],
            "on_minus_off_seconds": on["time_seconds"] - off["time_seconds"],
            "relative_difference": (on["time_seconds"] - off["time_seconds"]) / off["time_seconds"],
        })
        if on["time_seconds"] > 0:
            shares = {name: float(on["metrics"][name]) / on["time_seconds"] for name in categories}
            shares["unclassified"] = float(on["unclassified_seconds"]) / on["time_seconds"]
            shares.update({"epsilon": epsilon, "variant": variant, "threads": threads,
                           "repetition": repetition, "share_sum": sum(shares.values()),
                           "full_solve_seconds": on["time_seconds"]})
            profile_shares.append(shares)

    perturbation_summary = []
    perturbation_groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in profile_pairs:
        perturbation_groups[(row["epsilon"], row["variant"], row["threads"])].append(row)
    for key, rows in sorted(perturbation_groups.items(), key=lambda pair: tuple(str(x) for x in pair[0])):
        values = [row["on_minus_off_seconds"] for row in rows]
        relative = [row["relative_difference"] for row in rows]
        perturbation_summary.append({
            "epsilon": key[0], "variant": key[1], "threads": key[2],
            "paired_repeats": len(rows), "on_minus_off_seconds": summarize(values),
            "relative_difference": summarize(relative),
        })

    compiler = subprocess.run(["/usr/bin/clang++", "--version"], cwd=root,
                              capture_output=True, text=True, check=False)
    openmp_binary = root / "build/sc1_hpc_measurement_openmp"
    otool = subprocess.run(["/usr/bin/otool", "-L", str(openmp_binary)], cwd=root,
                            capture_output=True, text=True, check=False)
    report = {
        "status": "sc1_hpc_measurement_round2_audit",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "source_sha256": sha256(root / "src/hpc_unified.cpp"),
        "config_sha256": sha256(root / "configs/sc1_hpc_measurement_round2.json"),
        "compiler": compiler.stdout.strip(),
        "openmp_binary_libraries": otool.stdout.strip(),
        "compile_commands": {
            "serial": "/usr/bin/clang++ -std=c++17 -O2 -Wall -Wextra -pedantic src/hpc_unified.cpp -o build/sc1_hpc_measurement_serial",
            "openmp": "/usr/bin/clang++ -std=c++17 -O2 -Wall -Wextra -pedantic -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include -L/opt/homebrew/opt/libomp/lib -Wl,-rpath,/opt/homebrew/opt/libomp/lib src/hpc_unified.cpp -lomp -o build/sc1_hpc_measurement_openmp",
        },
        "timed": {
            "raw_record_count": len(timed_schedule),
            "group_count": len(timing_summary),
            "all_records_pass": all(item["passed"] for item in timed_checks),
            "all_groups_have_seven": all(row["all_repeats_count"] == 7 for row in timing_summary),
            "summary": timing_summary,
            "variant_pairs": timing_pairs,
        },
        "profiling": {
            "raw_record_count": len(profile_schedule),
            "paired_count": len(profile_pairs),
            "all_records_pass": all(item["passed"] for item in profile_checks),
            "share_rows": profile_shares,
            "share_sum_max_abs_error": max((abs(row["share_sum"] - 1.0) for row in profile_shares), default=math.nan),
            "paired_perturbation": profile_pairs,
            "perturbation_summary": perturbation_summary,
            "denominator": "full solve wall time including workspace reset, iterations and final true residual verification",
            "unclassified_label": "unclassified remainder; not measured synchronization time",
        },
        "checks": {
            "all_timed_repeats_pass": all(item["passed"] for item in timed_checks),
            "all_timed_groups_have_seven_repeats": all(row["all_repeats_count"] == 7 for row in timing_summary),
            "all_profiling_repeats_pass": all(item["passed"] for item in profile_checks),
            "all_profile_pairs_present": len(profile_pairs) == 40,
            "profile_shares_sum_to_one": all(abs(row["share_sum"] - 1.0) < 1e-9 for row in profile_shares),
        },
    }
    report["checks"]["passed"] = all(report["checks"].values())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": report["checks"]["passed"], "output": str(output_path),
                      "timed": len(timed_schedule), "profiling": len(profile_schedule)}, indent=2))
    raise SystemExit(0 if report["checks"]["passed"] else 1)


if __name__ == "__main__":
    main()
