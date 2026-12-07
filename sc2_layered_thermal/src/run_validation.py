#!/usr/bin/env python3
"""Finite-volume validation for a two-layer steady thermal model."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def exact_coefficients(config: dict) -> tuple[float, float]:
    """Return coefficients for the nonuniform cosine mode in both layers."""
    h1 = float(config["height_bottom"])
    h2 = float(config["height_top"])
    k1 = float(config["conductivity_bottom"])
    k2 = float(config["conductivity_top"])
    lam = float(config["top_cosine_mode"]) * math.pi / float(config["length_x"])
    amp = float(config["top_cosine_amplitude"])
    s1, c1 = math.sinh(lam * h1), math.cosh(lam * h1)
    s2, c2 = math.sinh(lam * h2), math.cosh(lam * h2)
    matrix = np.array([[s1, -s2], [k1 * c1, k2 * c2]], dtype=float)
    rhs = np.array([amp * c2, -k2 * amp * s2], dtype=float)
    return tuple(np.linalg.solve(matrix, rhs))


def exact_temperature(x: np.ndarray, z: np.ndarray, config: dict) -> np.ndarray:
    """Evaluate the matched uniform-plus-cosine analytic temperature field."""
    lx = float(config["length_x"])
    h1 = float(config["height_bottom"])
    h2 = float(config["height_top"])
    k1 = float(config["conductivity_bottom"])
    k2 = float(config["conductivity_top"])
    tb = float(config["bottom_temperature"])
    tt = float(config["top_mean_temperature"])
    amp = float(config["top_cosine_amplitude"])
    mode = float(config["top_cosine_mode"])
    lam = mode * math.pi / lx
    resistance = h1 / k1 + h2 / k2
    delta = tt - tb
    base = np.where(
        z <= h1,
        tb + delta * (z / k1) / resistance,
        tb + delta * (h1 / k1 + (z - h1) / k2) / resistance,
    )
    a, b = exact_coefficients(config)
    perturb = np.where(
        z <= h1,
        a * np.sinh(lam * z),
        amp * np.cosh(lam * (h1 + h2 - z)) + b * np.sinh(lam * (h1 + h2 - z)),
    )
    return base + perturb * np.cos(lam * x)


def exact_downward_heat_flux(x: np.ndarray, z: np.ndarray, config: dict) -> np.ndarray:
    """Return the signed, downward-positive component q_down = k*dT/dz.

    For upward coordinate z, the Fourier component is q_z = -k*dT/dz.
    Negative q_down denotes local upward flow; the top-boundary cosine mode
    produces such a reversal. Interface and cross-section means remain positive.
    """
    lx = float(config["length_x"])
    h1 = float(config["height_bottom"])
    h2 = float(config["height_top"])
    k1 = float(config["conductivity_bottom"])
    k2 = float(config["conductivity_top"])
    tb = float(config["bottom_temperature"])
    tt = float(config["top_mean_temperature"])
    mode = float(config["top_cosine_mode"])
    lam = mode * math.pi / lx
    resistance = h1 / k1 + h2 / k2
    uniform = (tt - tb) / resistance
    a, b = exact_coefficients(config)
    layer_k = np.where(z <= h1, k1, k2)
    derivative = np.where(
        z <= h1,
        a * lam * np.cosh(lam * z),
        -lam * (float(config["top_cosine_amplitude"]) * np.sinh(lam * (h1 + h2 - z)) + b * np.cosh(lam * (h1 + h2 - z))),
    )
    return uniform + layer_k * derivative * np.cos(lam * x)


def interface_conductivity(k1: float, k2: float, d1: float, d2: float, method: str) -> float:
    """Return harmonic half-cell or arithmetic interface conductivity."""
    if method == "harmonic":
        return (d1 + d2) / (d1 / k1 + d2 / k2)
    if method == "arithmetic":
        return 0.5 * (k1 + k2)
    raise ValueError(method)


def solve_fv(nx: int, nz_each: int, config: dict, method: str) -> dict:
    """Assemble and solve the aligned cell-centred finite-volume system.

    Returns temperature norms, signed heat-flux errors, residuals, and heat
    balance diagnostics for the requested interface averaging rule.
    """
    lx = float(config["length_x"])
    h1 = float(config["height_bottom"])
    h2 = float(config["height_top"])
    k1 = float(config["conductivity_bottom"])
    k2 = float(config["conductivity_top"])
    tb = float(config["bottom_temperature"])
    tt = float(config["top_mean_temperature"])
    amp = float(config["top_cosine_amplitude"])
    mode = float(config["top_cosine_mode"])
    dx = lx / nx
    dz1, dz2 = h1 / nz_each, h2 / nz_each
    total = nx * 2 * nz_each
    matrix = sp.lil_matrix((total, total), dtype=float)
    rhs = np.zeros(total, dtype=float)

    def index(row: int, col: int) -> int:
        return row * nx + col

    def conductivity(row: int) -> float:
        return k1 if row < nz_each else k2

    def cell_dz(row: int) -> float:
        return dz1 if row < nz_each else dz2

    for row in range(2 * nz_each):
        dz = cell_dz(row)
        k = conductivity(row)
        for col in range(nx):
            i = index(row, col)
            if col > 0:
                conductance = k * dz / dx
                matrix[i, i] += conductance
                matrix[i, index(row, col - 1)] -= conductance
            if col + 1 < nx:
                conductance = k * dz / dx
                matrix[i, i] += conductance
                matrix[i, index(row, col + 1)] -= conductance
            if row > 0:
                if row == nz_each:
                    k_face = interface_conductivity(k1, k2, dz1 / 2, dz2 / 2, method)
                    distance = dz1 / 2 + dz2 / 2
                else:
                    k_face = k
                    distance = dz
                conductance = k_face * dx / distance
                matrix[i, i] += conductance
                matrix[i, index(row - 1, col)] -= conductance
            else:
                conductance = k * dx / (dz / 2)
                matrix[i, i] += conductance
                rhs[i] += conductance * tb
            if row + 1 < 2 * nz_each:
                if row + 1 == nz_each:
                    k_face = interface_conductivity(k1, k2, dz1 / 2, dz2 / 2, method)
                    distance = dz1 / 2 + dz2 / 2
                else:
                    k_face = k
                    distance = dz
                conductance = k_face * dx / distance
                matrix[i, i] += conductance
                matrix[i, index(row + 1, col)] -= conductance
            else:
                conductance = k * dx / (dz / 2)
                top_x = (col + 0.5) * dx
                top_temperature = tt + amp * math.cos(mode * math.pi * top_x / lx)
                matrix[i, i] += conductance
                rhs[i] += conductance * top_temperature

    matrix = matrix.tocsr()
    solution = spla.spsolve(matrix, rhs)
    x = np.tile((np.arange(nx) + 0.5) * dx, 2 * nz_each)
    z = np.repeat(np.concatenate([(np.arange(nz_each) + 0.5) * dz1, h1 + (np.arange(nz_each) + 0.5) * dz2]), nx)
    exact = exact_temperature(x, z, config)
    error = solution - exact
    l2 = float(np.sqrt(np.mean(error * error)))
    linf = float(np.max(np.abs(error)))
    interface_row_bottom = nz_each - 1
    interface_row_top = nz_each
    interface_distance = dz1 / 2 + dz2 / 2
    k_face = interface_conductivity(k1, k2, dz1 / 2, dz2 / 2, method)
    interface_downward_q = k_face * (solution[interface_row_top * nx:(interface_row_top + 1) * nx] - solution[interface_row_bottom * nx:(interface_row_bottom + 1) * nx]) / interface_distance
    interface_x = (np.arange(nx) + 0.5) * dx
    exact_interface_q = exact_downward_heat_flux(interface_x, np.full(nx, h1), config)
    bottom_downward_q = k1 * (solution[:nx] - tb) / (dz1 / 2)
    top_boundary = tt + amp * np.cos(mode * math.pi * interface_x / lx)
    top_downward_q = k2 * (top_boundary - solution[-nx:]) / (dz2 / 2)
    # Equal-width bottom faces: this mean is (1/Lx) integral q_down(x, 0) dx.
    mean_downward_q = float(np.mean(bottom_downward_q))
    exact_mean_downward_q = (tt - tb) / (h1 / k1 + h2 / k2)
    balance = float(abs(np.sum(bottom_downward_q) * dx - np.sum(top_downward_q) * dx) / max(1.0, abs(np.sum(bottom_downward_q) * dx)))
    residual = matrix @ solution - rhs
    return {
        "nx": nx,
        "nz_each": nz_each,
        "dx": dx,
        "dz_bottom": dz1,
        "dz_top": dz2,
        "method": method,
        "temperature_l2_cell_center": l2,
        "temperature_linf_cell_center": linf,
        "bottom_mean_downward_heat_flux": mean_downward_q,
        "exact_cross_section_mean_downward_heat_flux": exact_mean_downward_q,
        "bottom_mean_downward_heat_flux_relative_error": abs(mean_downward_q - exact_mean_downward_q) / abs(exact_mean_downward_q),
        "interface_downward_heat_flux_l2_relative_error": float(np.linalg.norm(interface_downward_q - exact_interface_q) / np.linalg.norm(exact_interface_q)),
        "global_heat_balance_relative_error": balance,
        "linear_system_relative_residual": float(np.linalg.norm(residual) / np.linalg.norm(rhs)),
        "interface_temperature_jump_max": float(np.max(np.abs(solution[interface_row_top * nx:(interface_row_top + 1) * nx] - solution[interface_row_bottom * nx:(interface_row_bottom + 1) * nx]))),
        "temperature": solution.tolist(),
        "x_centers": x.tolist(),
        "z_centers": z.tolist(),
    }


def observed_order(coarse: float, fine: float) -> float | None:
    """Compute the observed order when both errors are positive."""
    return None if coarse <= 0 or fine <= 0 else float(math.log(coarse / fine, 2.0))


def main() -> None:
    """Run the configured validation grids and write the JSON evidence."""
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "sc2_layered_thermal/config.json").read_text())
    results = []
    for method in config["interface_average_methods"]:
        for nx, nz_each in config["grids"]:
            results.append(solve_fv(int(nx), int(nz_each), config, method))
    orders = []
    for method in config["interface_average_methods"]:
        rows = [row for row in results if row["method"] == method]
        rows.sort(key=lambda row: row["nx"])
        for coarse, fine in zip(rows, rows[1:]):
            orders.append({
                "method": method,
                "from_nx": coarse["nx"],
                "to_nx": fine["nx"],
                "temperature_l2_order": observed_order(coarse["temperature_l2_cell_center"], fine["temperature_l2_cell_center"]),
                "temperature_linf_order": observed_order(coarse["temperature_linf_cell_center"], fine["temperature_linf_cell_center"]),
                "interface_downward_heat_flux_order": observed_order(coarse["interface_downward_heat_flux_l2_relative_error"], fine["interface_downward_heat_flux_l2_relative_error"]),
            })
    a, b = exact_coefficients(config)
    interface_x = np.linspace(0.0, float(config["length_x"]), 17)
    interface_t = exact_temperature(interface_x, np.full_like(interface_x, float(config["height_bottom"])), config)
    interface_downward_q = exact_downward_heat_flux(interface_x, np.full_like(interface_x, float(config["height_bottom"])), config)
    output = {
        "status": "sc2_layered_thermal_validation_complete",
        "model": "2-D steady conduction in two aligned layers; side Neumann, bottom Dirichlet, top nonuniform Dirichlet",
        "physical_interpretation": "conductivity contrast is illustrative; this is not a real-material experiment",
        "analytic_solution": {
            "uniform_component": "T_b + (T_top_mean-T_b) R(z)/(h1/k1+h2/k2)",
            "uniform_cross_section_mean_downward_heat_flux": "(T_top_mean-T_b)/(h1/k1+h2/k2), signed downward-positive; q_z=-q_down",
            "cosine_component": "piecewise sinh/cosh mode matched by temperature and k*dT/dz continuity at the interface",
            "bottom_cosine_coefficient": a,
            "top_sinh_coefficient": b,
            "interface_temperature_range": [float(interface_t.min()), float(interface_t.max())],
            "interface_downward_heat_flux_range": [float(interface_downward_q.min()), float(interface_downward_q.max())],
        },
        "finite_volume": {
            "interface_harmonic": "effective conductivity over the two half-cell resistances",
            "interface_arithmetic": "arithmetic mean conductivity over the same center-to-center distance",
            "side_boundaries": "zero normal flux; no side conductance added",
            "top_and_bottom": "half-cell Dirichlet face conductance; signed q_down=k*dT/dz is downward-positive and can be negative locally",
        },
        "config": config,
        "grid_results": results,
        "observed_orders": orders,
    }
    output_path = root / "sc2_layered_thermal/results/validation.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(output_path), "orders": orders}, indent=2))


if __name__ == "__main__":
    main()
