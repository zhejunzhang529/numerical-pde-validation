#!/usr/bin/env python3
"""Correct saved flux names/metadata only; never assemble or solve a system."""

import json
import shutil
from pathlib import Path


RENAMES = {
    "mean_downward_heat_flux_magnitude": "bottom_mean_downward_heat_flux",
    "exact_mean_downward_heat_flux_magnitude": "exact_cross_section_mean_downward_heat_flux",
    "mean_downward_heat_flux_magnitude_relative_error": "bottom_mean_downward_heat_flux_relative_error",
    "interface_downward_heat_flux_magnitude_l2_relative_error": "interface_downward_heat_flux_l2_relative_error",
    "interface_downward_heat_flux_magnitude_order": "interface_downward_heat_flux_order",
    "uniform_mean_downward_heat_flux_magnitude": "uniform_cross_section_mean_downward_heat_flux",
    "interface_downward_heat_flux_magnitude_range": "interface_downward_heat_flux_range",
}


def rename_fields(value):
    if isinstance(value, dict):
        return {RENAMES.get(key, key): rename_fields(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rename_fields(item) for item in value]
    return value


def numeric_leaves(value):
    if isinstance(value, dict):
        return [number for item in value.values() for number in numeric_leaves(item)]
    if isinstance(value, list):
        return [number for item in value for number in numeric_leaves(item)]
    return [value] if isinstance(value, (int, float)) else []


def main():
    directory = Path(__file__).resolve().parents[1] / "results"
    path = directory / "validation.json"
    snapshot = directory / "validation_legacy_magnitude_names.json"
    if not snapshot.exists():
        shutil.copyfile(path, snapshot)
    before = json.loads(path.read_text())
    corrected = rename_fields(before)
    corrected["analytic_solution"]["uniform_cross_section_mean_downward_heat_flux"] = (
        "(T_top_mean-T_b)/(h1/k1+h2/k2), signed downward-positive; q_z=-q_down"
    )
    corrected["finite_volume"]["top_and_bottom"] = (
        "half-cell Dirichlet face conductance; signed q_down=k*dT/dz is "
        "downward-positive and can be negative locally"
    )
    assert numeric_leaves(before) == numeric_leaves(corrected)
    path.write_text(json.dumps(corrected, indent=2) + "\n")
    print("Metadata correction only: every numeric leaf preserved; no solve executed.")


if __name__ == "__main__":
    main()
