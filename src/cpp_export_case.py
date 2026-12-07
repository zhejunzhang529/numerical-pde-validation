#!/usr/bin/env python3
"""Export one fixed Python-generated RHS/probe case for the C++ serial port."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from prototype import anisotropic_matrix, grid, rich_solution, wide_modes


def write_vector(handle, name: str, vector: np.ndarray) -> None:
    handle.write(name)
    handle.write(" " + " ".join(f"{float(value):.17g}" for value in vector))
    handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--u-seed", type=int, default=20261027)
    parser.add_argument("--rhs-mode", choices=["wide_144", "random"], default="wide_144")
    parser.add_argument("--output", default="results/cpp_serial_case.txt")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / args.output
    n = int(args.n)
    length = 1.0
    epsilon = float(args.epsilon)
    rtol = 1e-10
    atol = 0.0
    maxiter = 10000
    wide_seed = 20261027
    if args.rhs_mode == "wide_144":
        modes = wide_modes(12, wide_seed)
        u_reference, _ = rich_solution(n, length, modes, epsilon)
        rhs_name = f"wide_discrete_rhs_seed_{wide_seed}"
    else:
        u_rng = np.random.default_rng(int(args.u_seed))
        u_reference = u_rng.standard_normal(n * n)
        u_reference /= np.linalg.norm(u_reference)
        rhs_name = f"random_solution_seed_{int(args.u_seed)}"
    _, h = grid(n, length)
    a = anisotropic_matrix(n, h, epsilon)
    b = np.asarray(a @ u_reference, dtype=float)
    probe = np.zeros(n * n, dtype=float)
    boundary_values = [
        (0, 0, 1.0),
        (0, n - 1, -2.0),
        (n - 1, 0, 3.0),
        (n - 1, n - 1, -4.0),
        (0, n // 2, 5.0),
        (n - 1, n // 2, -6.0),
        (n // 2, 0, 7.0),
        (n // 2, n - 1, -8.0),
        (n // 2, n // 2, 9.0),
    ]
    for row, column, value in boundary_values:
        probe[row * n + column] = value

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        handle.write("SC_CPP_CASE_V1\n")
        handle.write(f"n {n}\n")
        handle.write(f"length {length:.17g}\n")
        handle.write(f"epsilon {epsilon:.17g}\n")
        handle.write(f"rtol {rtol:.17g}\n")
        handle.write(f"atol {atol:.17g}\n")
        handle.write(f"maxiter {maxiter}\n")
        handle.write(f"rhs_name {rhs_name}\n")
        write_vector(handle, "b", b)
        write_vector(handle, "probe", probe)
        write_vector(handle, "u_reference", u_reference)
        handle.write("end\n")
    print(output)


if __name__ == "__main__":
    main()
