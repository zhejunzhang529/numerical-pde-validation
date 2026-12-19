#!/usr/bin/env python3
"""Check the uniform-mode mean-flux formula against saved SC2 rows.

This is a read-only analysis of ``grid_extension.json``.  It does not assemble
or solve a new finite-volume system.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "sc2_layered_thermal/results"
INPUT = RESULTS / "grid_extension.json"


def main() -> None:
    """Write a scalar comparison of the exact uniform-mode prediction."""
    data = json.loads(INPUT.read_text())
    rows = sorted(data["all_rows"], key=lambda row: (row["method"], row["nx"]))
    out = []
    for row in rows:
        n = int(row["nx"])
        h = 1.0 / n
        arithmetic_prediction = 9.0 * h / (25.0 - 9.0 * h)
        observed = float(row["bottom_mean_downward_heat_flux_relative_error"])
        prediction = 0.0 if row["method"] == "harmonic" else arithmetic_prediction
        out.append({
            "method": row["method"],
            "n": n,
            "h": h,
            "observed_relative_error": observed,
            "uniform_mode_prediction": prediction,
            "absolute_difference": abs(observed - prediction),
        })
    with (RESULTS / "mean_flux_derivation_check.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)

    max_arithmetic = max(
        row["absolute_difference"] for row in out if row["method"] == "arithmetic"
    )
    max_harmonic = max(
        row["absolute_difference"] for row in out if row["method"] == "harmonic"
    )
    lines = [
        "# Mean-flux derivation check",
        "",
        "This file is derived from the saved `grid_extension.json`; no new PDE solve was run.",
        "",
        "For `k_- = 1`, `k_+ = 4`, and `h=1/n`, the uniform mode has",
        "`R_exact = 5/8`, `R_harmonic = 5/8`, and",
        "`R_arithmetic = 5/8 - 9h/40`.  Therefore the arithmetic relative",
        "mean-flux error is `9h/(25-9h)`.  The harmonic prediction is zero in",
        "exact arithmetic; its saved residual is roundoff-level.",
        "",
        f"Maximum absolute difference, arithmetic rows: `{max_arithmetic:.3e}`.",
        f"Maximum absolute difference, harmonic rows versus zero: `{max_harmonic:.3e}`.",
        "",
        "The result is a uniform-mode statement for this aligned geometry.  It does not",
        "assign the same order to the nonuniform temperature or local interface-flux errors.",
    ]
    (RESULTS / "mean_flux_derivation_check.md").write_text("\n".join(lines) + "\n")
    print("wrote mean_flux_derivation_check.csv and mean_flux_derivation_check.md")


if __name__ == "__main__":
    main()
