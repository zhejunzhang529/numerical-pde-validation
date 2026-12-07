#!/usr/bin/env python3
"""Run the independent SC2 n=128 and n=256 grid extension.

The finite-volume assembly and analytic reference are imported from
``run_validation.solve_fv``.  This driver adds provenance, timing, matrix-size
metadata, and a compact error-only record without modifying the original
three-grid result.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy


ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from run_validation import solve_fv  # noqa: E402


CONFIG_PATH = ROOT / "sc2_layered_thermal/configs/grid_extension.json"
ORIGINAL_CONFIG_PATH = ROOT / "sc2_layered_thermal/config.json"
ORIGINAL_RESULT_PATH = ROOT / "sc2_layered_thermal/results/validation.json"
OUTPUT_PATH = ROOT / "sc2_layered_thermal/results/grid_extension.json"
PROGRESS_PATH = ROOT / "sc2_layered_thermal/results/grid_extension_in_progress.json"


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    """Return the current repository commit used to launch the run."""
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def matrix_nnz(n: int) -> int:
    """Return the exact nonzero count of the assembled five-point matrix.

    The existing solver has n rows and n columns of cells for these square
    cases.  The diagonal contributes n^2 entries and each of the 2n(n-1)
    horizontal and 2n(n-1) vertical neighbour links contributes two stored
    off-diagonal entries.
    """
    return 5 * n * n - 4 * n


def compact_row(row: dict, *, elapsed: float, warnings_seen: list[str]) -> dict:
    """Keep scalar validation evidence and attach extension-run metadata."""
    n = int(row["nx"])
    scalar_keys = [
        "nx",
        "nz_each",
        "dx",
        "dz_bottom",
        "dz_top",
        "method",
        "temperature_l2_cell_center",
        "temperature_linf_cell_center",
        "bottom_mean_downward_heat_flux",
        "exact_cross_section_mean_downward_heat_flux",
        "bottom_mean_downward_heat_flux_relative_error",
        "interface_downward_heat_flux_l2_relative_error",
        "global_heat_balance_relative_error",
        "linear_system_relative_residual",
        "interface_temperature_jump_max",
    ]
    result = {key: row[key] for key in scalar_keys}
    result.update(
        {
            "case_status": "complete",
            "unknowns": n * n,
            "matrix_shape": [n * n, n * n],
            "matrix_nnz": matrix_nnz(n),
            "solver": "scipy.sparse.linalg.spsolve",
            "dtype": "numpy.float64 / scipy sparse float64",
            "total_case_wall_clock_seconds": elapsed,
            "timing_boundary": "solve_fv: assembly, spsolve, diagnostics and true residual; excludes JSON serialization",
            "peak_memory_bytes": None,
            "peak_memory_status": "not measured",
            "warnings": warnings_seen,
        }
    )
    return result


def finite_scalars(row: dict) -> bool:
    """Check that all recorded numeric scalar values are finite."""
    for key, value in row.items():
        if isinstance(value, (int, float)) and not np.isfinite(value):
            return False
    return True


def observed_order(coarse: float, fine: float, *, cutoff: float = 1e-12) -> dict:
    """Compute p from actual h ratios, or mark roundoff-dominated values."""
    if coarse <= cutoff or fine <= cutoff:
        return {"value": None, "status": "not reported: error is at or near roundoff cutoff"}
    return {
        "value": float(np.log(coarse / fine) / np.log(2.0)),
        "status": "computed from saved errors and h=1/n",
    }


def build_orders(rows: list[dict]) -> list[dict]:
    """Compute all adjacent-grid orders for the three requested metrics."""
    metrics = [
        "temperature_l2_cell_center",
        "temperature_linf_cell_center",
        "interface_downward_heat_flux_l2_relative_error",
        "bottom_mean_downward_heat_flux_relative_error",
    ]
    output = []
    for method in ["harmonic", "arithmetic"]:
        method_rows = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: row["nx"],
        )
        for coarse, fine in zip(method_rows, method_rows[1:]):
            item = {
                "method": method,
                "from_nx": coarse["nx"],
                "to_nx": fine["nx"],
                "h_coarse": coarse["dx"],
                "h_fine": fine["dx"],
            }
            for metric in metrics:
                item[metric + "_order"] = observed_order(
                    coarse[metric], fine[metric]
                )
            output.append(item)
    return output


def write_json(path: Path, data: dict) -> None:
    """Write a UTF-8 JSON record with stable indentation."""
    path.write_text(json.dumps(data, indent=2) + "\n")


def main() -> None:
    """Run four cases and save the independent extension evidence."""
    config = json.loads(CONFIG_PATH.read_text())
    original = json.loads(ORIGINAL_RESULT_PATH.read_text())
    original_rows = original["grid_results"]
    old_by_key = {(row["method"], row["nx"]): row for row in original_rows}
    source_commit = git_commit()
    source_hashes = {
        "run_validation.py": sha256_file(SRC_DIR / "run_validation.py"),
        "grid_extension.json": sha256_file(CONFIG_PATH),
        "original_config.json": sha256_file(ORIGINAL_CONFIG_PATH),
        "original_validation.json": sha256_file(ORIGINAL_RESULT_PATH),
    }

    reused = []
    for method in config["interface_average_methods"]:
        for n, _ in [[16, 8], [32, 16], [64, 32]]:
            source = old_by_key[(method, n)]
            reused.append(
                {
                    "method": method,
                    "nx": n,
                    "nz_each": source["nz_each"],
                    "dx": source["dx"],
                    "dz_bottom": source["dz_bottom"],
                    "dz_top": source["dz_top"],
                    "temperature_l2_cell_center": source["temperature_l2_cell_center"],
                    "temperature_linf_cell_center": source["temperature_linf_cell_center"],
                    "bottom_mean_downward_heat_flux": source["bottom_mean_downward_heat_flux"],
                    "exact_cross_section_mean_downward_heat_flux": source["exact_cross_section_mean_downward_heat_flux"],
                    "bottom_mean_downward_heat_flux_relative_error": source["bottom_mean_downward_heat_flux_relative_error"],
                    "interface_downward_heat_flux_l2_relative_error": source["interface_downward_heat_flux_l2_relative_error"],
                    "global_heat_balance_relative_error": source["global_heat_balance_relative_error"],
                    "linear_system_relative_residual": source["linear_system_relative_residual"],
                    "interface_temperature_jump_max": source["interface_temperature_jump_max"],
                    "case_status": "reused",
                    "source_record_id": f"validation.json:grid_results[{method},n={n}]",
                    "source_validation_sha256": source_hashes["original_validation.json"],
                    "timing_status": "not available in source record",
                    "total_case_wall_clock_seconds": None,
                    "peak_memory_bytes": None,
                }
            )

    new_rows = []
    progress = {
        "status": "in_progress",
        "config": config,
        "source_commit_at_run": source_commit,
        "source_hashes": source_hashes,
        "reused_rows": reused,
        "new_rows": new_rows,
    }
    write_json(PROGRESS_PATH, progress)

    for method in config["interface_average_methods"]:
        for n, nz_each in config["grids"]:
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                row = solve_fv(int(n), int(nz_each), config, method)
            elapsed = time.perf_counter() - start
            warning_text = [str(item.message) for item in caught]
            compact = compact_row(row, elapsed=elapsed, warnings_seen=warning_text)
            if not finite_scalars(compact):
                compact["case_status"] = "nonfinite"
            new_rows.append(compact)
            progress["new_rows"] = new_rows
            write_json(PROGRESS_PATH, progress)
            if warning_text or compact["case_status"] != "complete":
                raise RuntimeError(f"Stopping after issue in {method}, n={n}: {warning_text}")

    all_rows = sorted(reused + new_rows, key=lambda row: (row["method"], row["nx"]))
    output = {
        "status": "sc2_grid_extension_complete",
        "purpose": "SC2 grid-convergence extension; six rows reused and four rows newly solved",
        "model": "same continuous two-layer problem as validation.json",
        "q_down_convention": "signed q_down=k*dT/dz, positive downward",
        "config": config,
        "source_commit_at_run": source_commit,
        "source_hashes": source_hashes,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
        "timing_note": "New-case total wall time includes assembly, direct solve, diagnostics and true residual; JSON writing is excluded. Reused rows have no timing record.",
        "peak_memory_note": "Peak memory was not measured; matrix_nnz is structural metadata, not a peak-memory measurement.",
        "reused_rows": reused,
        "new_rows": new_rows,
        "all_rows": all_rows,
        "observed_orders": build_orders(all_rows),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(OUTPUT_PATH, output)
    PROGRESS_PATH.unlink(missing_ok=True)
    print(json.dumps({
        "output": str(OUTPUT_PATH),
        "new_cases": len(new_rows),
        "total_rows": len(all_rows),
        "new_total_seconds": sum(row["total_case_wall_clock_seconds"] for row in new_rows),
    }, indent=2))


if __name__ == "__main__":
    main()
