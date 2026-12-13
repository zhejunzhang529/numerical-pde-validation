#!/usr/bin/env python3
"""Audit saved V2 correctness records without rerunning a solver."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def solver_v2_ok(item: dict) -> bool:
    required = {
        "termination_reason", "stopping_protocol_version", "candidate_check_count",
        "rejected_candidate_count", "true_residual_verification_count",
        "final_recursive_relative_residual", "final_true_relative_residual",
    }
    if not required <= item.keys():
        return False
    if item["stopping_protocol_version"] != "V2_candidate_true_residual":
        return False
    if item["true_residual_verification_count"] < 1:
        return False
    return bool(item["converged"] and item["true_residual_satisfies"])


def check_run(path: Path) -> tuple[bool, dict]:
    data = json.loads(path.read_text())
    checks = []
    for payload in data.get("solvers", {}).values():
        checks.extend(solver_v2_ok(entry["result"]) for entry in payload.get("timed_results", []))
    return bool(data.get("status") == "sc1_hpc_formal_v2" and checks and all(checks)), {
        "path": str(path), "status": data.get("status"), "solver_records": len(checks), "passed": bool(checks and all(checks)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    runs = sorted((root / "runs").glob("*.json"))
    toggles = sorted((root / "profile_toggle_runs").glob("*.json"))
    run_checks = [check_run(path) for path in runs]
    toggle_checks = [check_run(path) for path in toggles]
    profile_off_metrics_zero = True
    profile_on_metrics_enabled = True
    for path in toggles:
        data = json.loads(path.read_text())
        for payload in data["solvers"].values():
            metrics = payload["representative"]["metrics"]
            state = path.stem.endswith("profile1")
            profile_off_metrics_zero &= state or (not metrics["enabled"] and metrics["true_residual_verification_calls"] == 0)
            profile_on_metrics_enabled &= (not state) or (metrics["enabled"] and metrics["true_residual_verification_calls"] >= 1)
    report = {
        "status": "sc1_hpc_formal_v2_correctness_audit",
        "stopping_protocol_version": "V2_candidate_true_residual",
        "run_count": len(runs),
        "profile_toggle_count": len(toggles),
        "all_saved_runs_v2_and_converged": bool(run_checks) and all(ok for ok, _ in run_checks),
        "all_profile_toggle_runs_v2_and_converged": bool(toggle_checks) and all(ok for ok, _ in toggle_checks),
        "profile_off_module_timers_bypassed": profile_off_metrics_zero,
        "profile_on_true_verification_measured": profile_on_metrics_enabled,
        "run_checks": [detail for _, detail in run_checks],
        "profile_toggle_checks": [detail for _, detail in toggle_checks],
    }
    report["all_checks_pass"] = all(report[key] for key in (
        "all_saved_runs_v2_and_converged", "all_profile_toggle_runs_v2_and_converged",
        "profile_off_module_timers_bypassed", "profile_on_true_verification_measured"))
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["all_checks_pass"] else 1)


if __name__ == "__main__":
    main()
