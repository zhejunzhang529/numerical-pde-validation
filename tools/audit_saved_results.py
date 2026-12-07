#!/usr/bin/env python3
"""Read-only audit for the saved SC publication results."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Validate the included SC1 and SC2 result scopes and finite scalars."""
    sc1 = json.loads((ROOT / "results/sc1_epsilon_sweep.json").read_text())
    sweep = sc1["rows"]
    assert len(sweep) == 21
    assert sum(row["origin"] == "reused" for row in sweep) == 9
    assert sum(row["origin"] == "new" for row in sweep) == 12
    assert all(row["cg_info"] == 0 for row in sweep)
    assert all(row["true_residual_satisfies_threshold"] for row in sweep)

    sc2 = json.loads((ROOT / "sc2_layered_thermal/results/grid_extension.json").read_text())
    assert len(sc2["reused_rows"]) == 6
    assert len(sc2["new_rows"]) == 4
    assert len(sc2["all_rows"]) == 10
    assert all(row["case_status"] == "complete" for row in sc2["new_rows"])
    assert all(row["linear_system_relative_residual"] < 1e-10 for row in sc2["new_rows"])
    assert all(row["global_heat_balance_relative_error"] < 1e-10 for row in sc2["new_rows"])
    print("saved SC1 and SC2 result audit: PASS")


if __name__ == "__main__":
    main()
