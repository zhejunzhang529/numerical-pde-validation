#!/usr/bin/env python3
"""Audit the independent n=1024 algorithm-scan extension."""

from __future__ import annotations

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


def main() -> None:
    parser = __import__("argparse").ArgumentParser()
    parser.add_argument("--config", default="configs/sc1_hpc_formal_v2_extension.json")
    parser.add_argument("--root", default="results/sc1_hpc_formal_v2_extension")
    parser.add_argument("--output", default="results/sc1_hpc_formal_v2_extension/audit.json")
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text())
    root = ROOT / args.root
    schedule = json.loads((root / "schedule.json").read_text())
    failures = []
    new_records = sorted((root / "records").glob("*.json"))
    expected_keys = {(float(eps), solver) for eps in config["epsilons"] for solver in config["solvers"]}
    actual_keys = set()
    new_checks = []
    for path in new_records:
        data = json.loads(path.read_text())
        solver_names = list(data.get("solvers", {}))
        solver = solver_names[0] if len(solver_names) == 1 else "invalid"
        result = data.get("solvers", {}).get(solver, {}).get("timed_results", [{}])[0].get("result", {})
        key = (float(data.get("epsilon", -1)), solver)
        actual_keys.add(key)
        ok = (
            data.get("status") == "sc1_hpc_formal_v2"
            and data.get("n") == 1024
            and data.get("representation") == "matrix_free"
            and data.get("variant") == "baseline"
            and len(solver_names) == 1
            and len(data["solvers"][solver].get("timed_results", [])) == 1
            and result.get("converged") is True
            and result.get("true_residual_satisfies") is True
            and float(result.get("final_true_relative_residual", float("inf"))) <= config["rtol"]
        )
        if not ok:
            failures.append(str(path.relative_to(ROOT)))
        new_checks.append({"path": str(path.relative_to(ROOT)), "key": [data.get("epsilon"), solver], "passed": ok})

    reuse_checks = []
    for item in config["reused_records"]:
        path = ROOT / item["source"]
        data = json.loads(path.read_text())
        solver = item["solver"]
        result = data["solvers"][solver]["timed_results"][0]["result"]
        ok = (
            path.exists()
            and data.get("n") == 1024
            and float(data.get("epsilon")) == float(item["epsilon"])
            and result.get("converged") is True
            and result.get("true_residual_satisfies") is True
            and float(result.get("final_true_relative_residual", float("inf"))) <= config["rtol"]
        )
        if not ok:
            failures.append(str(path.relative_to(ROOT)))
        reuse_checks.append({
            "source": item["source"], "source_sha256": sha256(path),
            "epsilon": item["epsilon"], "solver": solver, "passed": ok,
        })

    audit = {
        "status": "sc1_hpc_formal_v2_extension_audit",
        "config": args.config,
        "source_protocol": config["protocol_version"],
        "expected_complete_algorithm_grid": len(expected_keys),
        "new_record_count": len(new_records),
        "reused_record_count": len(reuse_checks),
        "new_keys_unique": len(actual_keys) == len(new_records),
        "new_keys_are_non_reused": actual_keys.isdisjoint({(float(x["epsilon"]), x["solver"]) for x in config["reused_records"]}),
        "new_checks": new_checks,
        "reuse_checks": reuse_checks,
        "failure_paths": failures,
        "all_checks_pass": not failures and len(new_records) == 11 and len(reuse_checks) == 4 and actual_keys.isdisjoint({(float(x["epsilon"]), x["solver"]) for x in config["reused_records"]}),
    }
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"all_checks_pass": audit["all_checks_pass"], "new": len(new_records), "reused": len(reuse_checks), "output": str(output)}, indent=2))
    raise SystemExit(0 if audit["all_checks_pass"] else 1)


if __name__ == "__main__":
    main()
