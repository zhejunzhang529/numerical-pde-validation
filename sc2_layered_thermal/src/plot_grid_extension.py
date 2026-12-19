#!/usr/bin/env python3
"""Plot and tabulate the saved SC2 five-grid extension evidence."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "sc2_layered_thermal/results"
INPUT = RESULTS / "grid_extension.json"


def save_figure(fig: plt.Figure, stem: str) -> None:
    """Save one figure as SVG, PDF, and PNG without changing the data."""
    fig.savefig(RESULTS / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(RESULTS / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(RESULTS / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_tables(data: dict) -> None:
    """Write compact scalar tables from the saved JSON record."""
    rows = data["all_rows"]
    fields = [
        "method",
        "nx",
        "nz_each",
        "dx",
        "dz_bottom",
        "temperature_l2_cell_center",
        "temperature_linf_cell_center",
        "interface_downward_heat_flux_l2_relative_error",
        "bottom_mean_downward_heat_flux_relative_error",
        "global_heat_balance_relative_error",
        "linear_system_relative_residual",
        "case_status",
        "total_case_wall_clock_seconds",
        "unknowns",
        "matrix_nnz",
    ]
    with (RESULTS / "grid_extension_table.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {field: (row.get(field) if row.get(field) is not None else "NA") for field in fields}
            for row in rows
        )

    order_fields = [
        "method",
        "from_nx",
        "to_nx",
        "h_coarse",
        "h_fine",
        "temperature_l2_cell_center_order",
        "temperature_linf_cell_center_order",
        "interface_downward_heat_flux_l2_relative_error_order",
        "bottom_mean_downward_heat_flux_relative_error_order",
    ]
    with (RESULTS / "grid_extension_orders.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=order_fields, lineterminator="\n")
        writer.writeheader()
        for row in data["observed_orders"]:
            flat = {
                field: (
                    row.get(field, {}).get("value")
                    if isinstance(row.get(field), dict)
                    else row.get(field)
                )
                for field in order_fields
            }
            flat = {field: (value if value is not None else "NA") for field, value in flat.items()}
            writer.writerow(flat)


def add_reference(axis, anchor_error: float, exponent: int, label: str) -> None:
    """Add a fixed-offset slope reference anchored at the n=16 point."""
    x = np.array([16.0, 256.0])
    # Fixed offsets keep the theoretical lines readable without fitting them
    # to the measured curve: O(h^2) is 0.65 times its anchor and O(h) is 1.35.
    offset = 0.65 if exponent == 2 else 1.35
    y = offset * anchor_error * (x / 16.0) ** (-exponent)
    axis.loglog(x, y, color="#666666", linestyle=":" if exponent == 2 else "--", linewidth=1.1, label=label)


def main() -> None:
    """Generate the independent two-panel five-grid convergence figure."""
    data = json.loads(INPUT.read_text())
    rows = data["all_rows"]
    write_tables(data)
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })
    n_values = [16, 32, 64, 128, 256]
    styles = {
        "harmonic": {"color": "#4477AA", "marker": "o", "linestyle": "-"},
        "arithmetic": {"color": "#CC6677", "marker": "s", "linestyle": "--"},
    }
    metrics = [
        ("temperature_l2_cell_center", "Temperature RMS error"),
        ("interface_downward_heat_flux_l2_relative_error", "Interface flux error"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.75), constrained_layout=False)
    for axis, (metric, ylabel) in zip(axes, metrics):
        for method in ["harmonic", "arithmetic"]:
            method_rows = sorted((row for row in rows if row["method"] == method), key=lambda row: row["nx"])
            axis.loglog(
                [row["nx"] for row in method_rows],
                [row[metric] for row in method_rows],
                label=method,
                **styles[method],
                linewidth=1.7,
                markersize=5,
            )
        harmonic16 = next(row[metric] for row in rows if row["method"] == "harmonic" and row["nx"] == 16)
        arithmetic16 = next(row[metric] for row in rows if row["method"] == "arithmetic" and row["nx"] == 16)
        add_reference(axis, harmonic16, 2, r"$O(h^2)$ reference")
        add_reference(axis, arithmetic16, 1, r"$O(h)$ reference")
        axis.set_xticks(n_values, labels=[str(n) for n in n_values])
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.set_xlabel("Cells per direction, $n$")
        axis.set_ylabel(ylabel)
        axis.grid(True, which="major", alpha=0.28)
    axes[0].set_title("(a) Cell-centre temperature")
    axes[1].set_title("(b) Local interface flux")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.98),
               ncol=4, columnspacing=1.4, fontsize=10.5, frameon=False)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.18, top=0.70, wspace=0.24)
    save_figure(fig, "grid_extension_convergence")
    print(json.dumps({
        "input": str(INPUT),
        "outputs": [
            "grid_extension_convergence.svg",
            "grid_extension_convergence.pdf",
            "grid_extension_convergence.png",
            "grid_extension_table.csv",
            "grid_extension_orders.csv",
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
