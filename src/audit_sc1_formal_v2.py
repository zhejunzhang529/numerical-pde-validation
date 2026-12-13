#!/usr/bin/env python3
"""Audit all saved SC1 V2 formal records and every timed repeat."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


EXPECTED = {
    "algorithm_scan": 45,
    "n1024_pilot": 4,
    "algorithm_timing": 20,
    "representation": 30,
    "scaling": 63,
    "profiling": 24,
    "cumulative_chain": 14,
}


def finite(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def audit_output(path: Path) -> tuple[bool, int, list[str]]:
    raw = path.read_text()
    errors: list[str] = []
    if "NaN" in raw or "Infinity" in raw:
        errors.append("non-finite JSON token")
    data = json.loads(raw)
    if data.get("status") != "sc1_hpc_formal_v2":
        errors.append(f"status={data.get('status')}")
    if data.get("protocol_version") != "V2_candidate_true_residual":
        errors.append("wrong protocol version")
    repeats = 0
    for name, payload in data.get("solvers", {}).items():
        if payload.get("all_timed_repeats_pass") is not True:
            errors.append(f"{name}: timed repeats did not all pass")
        for timed in payload.get("timed_results", []):
            repeats += 1
            result = timed.get("result", {})
            if not (result.get("converged") is True and result.get("true_residual_satisfies") is True):
                errors.append(f"{name} repeat {timed.get('repeat_index')}: not converged")
            if result.get("stopping_protocol_version") != "V2_candidate_true_residual":
                errors.append(f"{name}: missing V2 result field")
            if not finite(result.get("true_relative_residual")):
                errors.append(f"{name}: non-finite true residual")
            if not finite(result.get("final_recursive_relative_residual")):
                errors.append(f"{name}: non-finite recursive residual")
            if not isinstance(result.get("true_residual_verification_count"), int) or result["true_residual_verification_count"] < 1:
                errors.append(f"{name}: invalid verification count")
    return not errors, repeats, errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    phase_reports = {}
    all_ok = True
    total_records = 0
    total_repeats = 0
    for phase, expected in EXPECTED.items():
        phase_root = root / phase
        schedule_path = phase_root / "schedule.json"
        records = json.loads(schedule_path.read_text()) if schedule_path.exists() else []
        phase_errors: list[str] = []
        if len(records) != expected:
            phase_errors.append(f"schedule count {len(records)} != {expected}")
        phase_repeats = 0
        for record in records:
            if record.get("returncode") != 0 or record.get("timed_out"):
                phase_errors.append(f"failed wrapper record order={record.get('order_index')}")
            output = root.parent.parent / record["output"]
            ok, repeats, errors = audit_output(output)
            phase_repeats += repeats
            phase_errors.extend(f"{output}: {error}" for error in errors)
            if not ok:
                all_ok = False
        total_records += len(records)
        total_repeats += phase_repeats
        phase_reports[phase] = {"expected_records": expected, "records": len(records), "timed_repeats": phase_repeats, "errors": phase_errors, "passed": not phase_errors}
        all_ok &= not phase_errors
    report = {
        "status": "sc1_hpc_formal_v2_audit",
        "protocol_version": "V2_candidate_true_residual",
        "phase_reports": phase_reports,
        "total_records": total_records,
        "total_timed_repeats": total_repeats,
        "all_timed_repeats_audited": all_ok,
        "all_checks_pass": all_ok and total_records == sum(EXPECTED.values()),
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["all_checks_pass"] else 1)


if __name__ == "__main__":
    main()
