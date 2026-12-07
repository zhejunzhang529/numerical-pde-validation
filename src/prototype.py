#!/usr/bin/env python3
"""Second-round serial validation for the anisotropic diffusion prototype.

The experiment separates four questions:

1. Why does a one-mode manufactured right-hand side make zero-start CG
   converge in one step?
2. Why can a five-mode right-hand side take more than five iterations in
   floating-point arithmetic, despite the exact-arithmetic Krylov bound?
3. Does a fixed-seed wide-frequency right-hand side stress the solvers and
   preconditioners more realistically? This is an algorithm stress test, not
   a physical forcing model.
4. Does the line preconditioner reuse its factorisation, and how do setup,
   application, and solve costs compare under repeated timing?
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def load_config(path: Path) -> dict:
    """Load the JSON experiment configuration."""
    return json.loads(path.read_text())


def grid(n: int, length: float) -> tuple[np.ndarray, float]:
    """Return interior coordinates and the Dirichlet grid spacing."""
    h = length / (n + 1)
    x = np.arange(1, n + 1, dtype=float) * h
    return x, h


def one_dimensional_operator(n: int, h: float) -> sp.csr_matrix:
    """Assemble the one-dimensional scaled second-difference matrix."""
    return sp.diags(
        [-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format="csr",
    ) / (h * h)


def anisotropic_matrix(n: int, h: float, epsilon: float) -> sp.csr_matrix:
    """Assemble A=I kron T plus epsilon kron(T,I) in CSR form."""
    t = one_dimensional_operator(n, h)
    identity = sp.eye(n, format="csr")
    return (sp.kron(identity, t, format="csr") + epsilon * sp.kron(t, identity, format="csr")).tocsr()


def sine_mode(n: int, length: float, p: int, q: int) -> np.ndarray:
    """Return one row-major discrete sine eigenvector."""
    x, _ = grid(n, length)
    xx, yy = np.meshgrid(x, x, indexing="xy")
    return (np.sin(p * math.pi * xx / length) * np.sin(q * math.pi * yy / length)).ravel()


def rich_solution(
    n: int, length: float, modes: list[list[float]], epsilon: float
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a continuous sine-mode solution and its analytic RHS."""
    x, _ = grid(n, length)
    xx, yy = np.meshgrid(x, x, indexing="xy")
    u = np.zeros_like(xx)
    f_coefficients = np.zeros_like(xx)
    for p, q, amplitude in modes:
        p_i, q_i = int(p), int(q)
        mode = np.sin(p_i * math.pi * xx / length) * np.sin(q_i * math.pi * yy / length)
        u += amplitude * mode
        f_coefficients += amplitude * (math.pi / length) ** 2 * (p_i * p_i + epsilon * q_i * q_i) * mode
    return u.ravel(), f_coefficients.ravel()


def wide_modes(max_mode: int, seed: int) -> list[list[float]]:
    """Generate globally normalized random coefficients for a mode square."""
    rng = np.random.default_rng(seed)
    coefficients = rng.standard_normal((max_mode, max_mode))
    coefficients /= np.linalg.norm(coefficients)
    return [
        [p, q, float(coefficients[p - 1, q - 1])]
        for p in range(1, max_mode + 1)
        for q in range(1, max_mode + 1)
    ]


def equal_energy_modes(max_mode: int, seed: int) -> list[list[float]]:
    """Use the same mode count as wide_modes but equal coefficient energy."""
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(max_mode, max_mode))
    coefficient = 1.0 / math.sqrt(max_mode * max_mode)
    return [
        [p, q, float(signs[p - 1, q - 1] * coefficient)]
        for p in range(1, max_mode + 1)
        for q in range(1, max_mode + 1)
    ]


def coefficient_summary(modes: list[list[float]]) -> dict:
    """Summarize mode count and coefficient-energy concentration."""
    coefficients = np.asarray([coefficient for _, _, coefficient in modes], dtype=float)
    energy = coefficients * coefficients
    energy_fraction = energy / energy.sum()
    sorted_energy = np.sort(energy_fraction)[::-1]
    return {
        "mode_count": int(len(coefficients)),
        "coefficient_l2_norm": float(np.linalg.norm(coefficients)),
        "energy_sum": float(energy.sum()),
        "energy_min": float(energy_fraction.min()),
        "energy_max": float(energy_fraction.max()),
        "effective_mode_count": float(1.0 / np.sum(energy_fraction * energy_fraction)),
        "top_10_energy_fraction": float(sorted_energy[: min(10, len(sorted_energy))].sum()),
    }


def rhs_modes_from_solution_modes(n: int, h: float, epsilon: float, modes: list[list[float]]) -> list[list[float]]:
    """Map solution-mode coefficients to discrete RHS coefficients."""
    return [
        [p, q, discrete_mode_eigenvalue(n, h, epsilon, int(p), int(q)) * coefficient]
        for p, q, coefficient in modes
    ]


def full_spectrum_modes(n: int, seed: int) -> list[list[float]]:
    """Generate normalized coefficients covering every discrete sine mode."""
    rng = np.random.default_rng(seed)
    coefficients = rng.standard_normal((n, n))
    coefficients /= np.linalg.norm(coefficients)
    return [
        [p, q, float(coefficients[p - 1, q - 1])]
        for p in range(1, n + 1)
        for q in range(1, n + 1)
    ]


def full_spectrum_solution(n: int, length: float, epsilon: float, seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Construct a fixed-seed random combination of every discrete sine mode.

    The matrix products avoid a Python loop over n^2 modes while retaining all
    n^2 spectral coefficients. The returned continuous RHS is diagnostic only;
    the performance test forms b=A u so that the discrete solution is known.
    """
    x, _ = grid(n, length)
    mode_numbers = np.arange(1, n + 1, dtype=float)
    sine_basis = np.sin(np.pi * np.outer(x, mode_numbers) / length)
    modes = full_spectrum_modes(n, seed)
    coefficients = np.asarray([coefficient for _, _, coefficient in modes], dtype=float).reshape(n, n)
    u_grid = sine_basis @ coefficients @ sine_basis.T
    continuous_eigenvalues = (np.pi / length) ** 2 * (
        mode_numbers[:, None] ** 2 + epsilon * mode_numbers[None, :] ** 2
    )
    f_grid = sine_basis @ (continuous_eigenvalues * coefficients) @ sine_basis.T
    return u_grid.ravel(), f_grid.ravel(), {
        **coefficient_summary(modes),
        "seed": int(seed),
        "generation": "standard_normal coefficients followed by global L2 normalization",
    }


def discrete_mode_eigenvalue(n: int, h: float, epsilon: float, p: int, q: int) -> float:
    """Evaluate the weighted-sum eigenvalue for row-major mode (p,q)."""
    mu_p = 4.0 / (h * h) * math.sin(p * math.pi / (2 * (n + 1))) ** 2
    mu_q = 4.0 / (h * h) * math.sin(q * math.pi / (2 * (n + 1))) ** 2
    return mu_p + epsilon * mu_q


def mode_spectrum(n: int, h: float, epsilon: float, modes: list[list[float]]) -> list[float]:
    """Return eigenvalues associated with a list of sine modes."""
    return [discrete_mode_eigenvalue(n, h, epsilon, int(p), int(q)) for p, q, _ in modes]


def count_distinct(values: list[float]) -> int:
    """Count eigenvalues distinct up to the configured floating tolerance."""
    if not values:
        return 0
    ordered = sorted(values)
    distinct = 1
    for previous, current in zip(ordered, ordered[1:]):
        if not math.isclose(previous, current, rel_tol=1e-12, abs_tol=1e-12):
            distinct += 1
    return distinct


def discrete_condition_number(n: int, h: float) -> float:
    """Return the unpreconditioned condition number for the equal-grid model."""
    mu_min = 4.0 / (h * h) * math.sin(math.pi / (2 * (n + 1))) ** 2
    mu_max = 4.0 / (h * h) * math.sin(n * math.pi / (2 * (n + 1))) ** 2
    return mu_max / mu_min


def l2_h(error: np.ndarray, h: float) -> float:
    """Compute the mesh-weighted discrete L2 norm."""
    return float(h * np.linalg.norm(error))


def linf(error: np.ndarray) -> float:
    """Compute the maximum absolute error norm."""
    return float(np.max(np.abs(error)))


class InstrumentedPreconditioner:
    """LinearOperator wrapper with setup/application accounting."""

    def __init__(self, name: str, shape: tuple[int, int], apply_function, setup_seconds: float, metadata: dict):
        self.name = name
        self.setup_seconds = setup_seconds
        self.metadata = metadata
        self.apply_function = apply_function
        self.apply_seconds = 0.0
        self.apply_calls = 0
        self.operator = spla.LinearOperator(shape, matvec=self.apply, dtype=float)

    def apply(self, vector: np.ndarray) -> np.ndarray:
        """Apply the wrapped preconditioner and accumulate diagnostics."""
        start = time.perf_counter()
        result = self.apply_function(vector)
        self.apply_seconds += time.perf_counter() - start
        self.apply_calls += 1
        return result

    def reset_metrics(self) -> None:
        """Clear application time and call counters before a timed solve."""
        self.apply_seconds = 0.0
        self.apply_calls = 0


def make_jacobi_preconditioner(a: sp.csr_matrix) -> InstrumentedPreconditioner:
    """Create the inverse-diagonal Jacobi preconditioner."""
    start = time.perf_counter()
    inv_diag = 1.0 / a.diagonal()
    setup = time.perf_counter() - start
    return InstrumentedPreconditioner(
        "jacobi",
        a.shape,
        lambda vector: inv_diag * vector,
        setup,
        {
            "factorisation_reused": True,
            "factorisation_count": 1,
            "python_loop": False,
            "description": "diagonal inverse application",
        },
    )


def make_line_preconditioner(n: int, h: float, epsilon: float) -> InstrumentedPreconditioner:
    """Build one tridiagonal line factorisation and reuse it for all lines."""
    start = time.perf_counter()
    diagonal = (2.0 + 2.0 * epsilon) / (h * h)
    off = -1.0 / (h * h)
    inverse_pivot = np.empty(n, dtype=float)
    upper_prime = np.empty(max(n - 1, 0), dtype=float)
    inverse_pivot[0] = 1.0 / diagonal
    if n > 1:
        upper_prime[0] = off * inverse_pivot[0]
    for column in range(1, n):
        denominator = diagonal - off * upper_prime[column - 1]
        inverse_pivot[column] = 1.0 / denominator
        if column < n - 1:
            upper_prime[column] = off * inverse_pivot[column]
    setup = time.perf_counter() - start

    def apply(vector: np.ndarray) -> np.ndarray:
        # Rows are independent x-lines. All lines are handled as a matrix;
        # there is no Python loop that calls a solver once per line.
        rhs = np.asarray(vector).reshape(n, n).copy()
        rhs[:, 0] *= inverse_pivot[0]
        for column in range(1, n):
            rhs[:, column] = (rhs[:, column] - off * rhs[:, column - 1]) * inverse_pivot[column]
        for column in range(n - 2, -1, -1):
            rhs[:, column] -= upper_prime[column] * rhs[:, column + 1]
        return rhs.ravel()

    return InstrumentedPreconditioner(
        "line_x",
        (n * n, n * n),
        apply,
        setup,
        {
            "factorisation_reused": True,
            "factorisation_count": 1,
            "python_loop": "column-wise vectorised Thomas sweeps; no per-line solve_banded call",
            "line_block_spd": True,
            "matrix": "M = I kron (T + 2*epsilon/h^2 I)",
            "is_direct_A_block_diagonal": True,
        },
    )


def make_preconditioner(name: str, a: sp.csr_matrix, n: int, h: float, epsilon: float):
    """Dispatch the configured preconditioner implementation."""
    if name == "none":
        return None
    if name == "jacobi":
        return make_jacobi_preconditioner(a)
    if name == "line_x":
        return make_line_preconditioner(n, h, epsilon)
    raise ValueError(f"Unknown preconditioner: {name}")


def run_cg(
    a: sp.csr_matrix,
    b: np.ndarray,
    rtol: float,
    atol: float,
    maxiter: int,
    preconditioner,
    x_ref: np.ndarray | None,
    h: float,
    record_history: bool,
) -> dict:
    """Run CG/PCG and optionally retain callback residual and error diagnostics."""
    residuals: list[float] = []

    def callback(xk: np.ndarray) -> None:
        residuals.append(float(np.linalg.norm(b - a @ xk)))

    start = time.perf_counter()
    x, info = spla.cg(
        a,
        b,
        M=None if preconditioner is None else preconditioner.operator,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
        callback=callback if record_history else None,
    )
    solve_seconds = time.perf_counter() - start
    true_residual = float(np.linalg.norm(b - a @ x))
    b_norm = float(np.linalg.norm(b))
    threshold = max(atol, rtol * float(np.linalg.norm(b)))
    result = {
        "info": int(info),
        "iterations": int(len(residuals)) if record_history else None,
        "solve_seconds": solve_seconds,
        "true_residual_l2": true_residual,
        "true_residual_l2_h": h * true_residual,
        "true_relative_residual_l2": true_residual / b_norm if b_norm else 0.0,
        "stopping_threshold_l2": threshold,
        "true_residual_over_threshold": true_residual / threshold if threshold else None,
        "residual_history_l2": residuals,
    }
    if x_ref is not None:
        result["algebraic_l2_h"] = l2_h(x - x_ref, h)
        result["solution"] = x
    return result


def run_jacobi_iteration(a: sp.csr_matrix, b: np.ndarray, rtol: float, maxiter: int, h: float) -> dict:
    """Run stationary Jacobi and recompute the true residual each step."""
    diagonal = a.diagonal()
    remainder = a - sp.diags(diagonal, format="csr")
    x = np.zeros_like(b)
    initial = float(np.linalg.norm(b))
    residuals = []
    start = time.perf_counter()
    for iteration in range(1, maxiter + 1):
        x = (b - remainder @ x) / diagonal
        residual = float(np.linalg.norm(b - a @ x))
        residuals.append(residual)
        if residual <= rtol * initial:
            break
    elapsed = time.perf_counter() - start
    threshold = rtol * initial
    return {
        "iterations": int(iteration),
        "converged": bool(residuals[-1] <= threshold),
        "time_seconds": elapsed,
        "true_residual_l2": residuals[-1],
        "true_residual_l2_h": h * residuals[-1],
        "stopping_threshold_l2": threshold,
        "residual_history_l2": residuals,
    }


def finite_mode_record(
    n: int,
    h: float,
    epsilon: float,
    modes: list[list[float]],
    rhs_name: str,
    b: np.ndarray,
    u_cont: np.ndarray,
    x_ref: np.ndarray,
    a: sp.csr_matrix,
    cfg: dict,
) -> list[dict]:
    """Record finite-mode diagnostics for all three preconditioner choices."""
    eigenvalues = mode_spectrum(n, h, epsilon, modes)
    distinct = count_distinct(eigenvalues)
    records = []
    for preconditioner_name in ["none", "jacobi", "line_x"]:
        preconditioner = make_preconditioner(preconditioner_name, a, n, h, epsilon)
        result = run_cg(
            a,
            b,
            cfg["rtol"],
            cfg["atol"],
            cfg["maxiter"],
            preconditioner,
            x_ref,
            h,
            record_history=True,
        )
        records.append(
            {
                "n": n,
                "h": h,
                "epsilon": epsilon,
                "rhs": rhs_name,
                "preconditioner": preconditioner_name,
                "purpose": "finite-mode convergence diagnostic",
                "mode_count": len(modes),
                "distinct_eigenvalue_count": distinct,
                "exact_arithmetic_iteration_upper_bound": distinct,
                "mode_eigenvalues": eigenvalues,
                "cg_iterations": result["iterations"],
                "cg_info": result["info"],
                "solve_seconds": result["solve_seconds"],
                "true_residual_l2": result["true_residual_l2"],
                "true_residual_l2_h": result["true_residual_l2_h"],
                "stopping_threshold_l2": result["stopping_threshold_l2"],
                "true_residual_over_threshold": result["true_residual_over_threshold"],
                "algebraic_l2_h": result["algebraic_l2_h"],
                "discretisation_l2_h": l2_h(x_ref - u_cont, h),
                "discretisation_linf": linf(x_ref - u_cont),
                "total_l2_h": l2_h(result["solution"] - u_cont, h),
                "residual_history_l2": result["residual_history_l2"],
                "preconditioner_setup_seconds": 0.0 if preconditioner is None else preconditioner.setup_seconds,
                "preconditioner_apply_seconds": 0.0 if preconditioner is None else preconditioner.apply_seconds,
                "preconditioner_apply_calls": 0 if preconditioner is None else preconditioner.apply_calls,
                "preconditioner_metadata": {} if preconditioner is None else preconditioner.metadata,
            }
        )
    return records


def timed_spectral_solver(
    n: int,
    h: float,
    epsilon: float,
    a: sp.csr_matrix,
    b: np.ndarray,
    rhs_name: str,
    mode_count: int,
    purpose: str,
    cfg: dict,
) -> tuple[list[dict], list[dict]]:
    """Return separate diagnostic records and callback-free timing records."""
    diagnostics = []
    timings = []
    for preconditioner_name in ["none", "jacobi", "line_x"]:
        preconditioner = make_preconditioner(preconditioner_name, a, n, h, epsilon)
        diagnostic = run_cg(
            a,
            b,
            cfg["rtol"],
            cfg["atol"],
            cfg["maxiter"],
            preconditioner,
            None,
            h,
            record_history=True,
        )
        diagnostics.append({
            "n": n,
            "h": h,
            "epsilon": epsilon,
            "rhs": rhs_name,
            "purpose": purpose,
            "mode_count": mode_count,
            "preconditioner": preconditioner_name,
            "cg_iterations": diagnostic["iterations"],
            "cg_info": diagnostic["info"],
            "true_residual_l2": diagnostic["true_residual_l2"],
            "true_relative_residual_l2": diagnostic["true_relative_residual_l2"],
            "stopping_threshold_l2": diagnostic["stopping_threshold_l2"],
            "true_residual_over_threshold": diagnostic["true_residual_over_threshold"],
            "residual_history_l2": diagnostic["residual_history_l2"],
            "preconditioner_setup_seconds": 0.0 if preconditioner is None else preconditioner.setup_seconds,
            "diagnostic_apply_seconds_cumulative": 0.0 if preconditioner is None else preconditioner.apply_seconds,
            "diagnostic_apply_calls": 0 if preconditioner is None else preconditioner.apply_calls,
            "preconditioner_metadata": {} if preconditioner is None else preconditioner.metadata,
        })
        # Do not include callback or diagnostic apply work in the formal timing.
        if preconditioner is not None:
            preconditioner.reset_metrics()
        for _ in range(int(cfg["timing_warmup"])):
            run_cg(a, b, cfg["rtol"], cfg["atol"], cfg["maxiter"], preconditioner, None, h, False)
        times = []
        application_times = []
        application_calls = []
        for _ in range(int(cfg["timing_repeats"])):
            if preconditioner is not None:
                preconditioner.reset_metrics()
            result = run_cg(a, b, cfg["rtol"], cfg["atol"], cfg["maxiter"], preconditioner, None, h, False)
            times.append(result["solve_seconds"])
            application_times.append(0.0 if preconditioner is None else preconditioner.apply_seconds)
            application_calls.append(0 if preconditioner is None else preconditioner.apply_calls)
        median_time = statistics.median(times)
        diagnostic_summary = {
            "cg_iterations": diagnostic["iterations"],
            "true_residual_l2": diagnostic["true_residual_l2"],
            "true_relative_residual_l2": diagnostic["true_relative_residual_l2"],
            "stopping_threshold_l2": diagnostic["stopping_threshold_l2"],
            "source": "separate callback-enabled diagnostic run; not included in timing",
        }
        timings.append(
            {
                "n": n,
                "h": h,
                "epsilon": epsilon,
                "rhs": rhs_name,
                "purpose": purpose,
                "mode_count": mode_count,
                "preconditioner": preconditioner_name,
                "solver_diagnostic": diagnostic_summary,
                "repeat_times_seconds": times,
                "median_solve_seconds": median_time,
                "min_solve_seconds": min(times),
                "max_solve_seconds": max(times),
                "std_solve_seconds": statistics.pstdev(times),
                "iqr_solve_seconds": float(np.percentile(times, 75) - np.percentile(times, 25)),
                "setup_seconds": 0.0 if preconditioner is None else preconditioner.setup_seconds,
                "median_application_seconds": statistics.median(application_times),
                "application_calls_per_run": int(statistics.median(application_calls)),
                "median_total_cost_seconds": (0.0 if preconditioner is None else preconditioner.setup_seconds) + median_time,
                "application_time_scope": "cumulative across all preconditioner applications in one timed solve",
                "setup_time_scope": "one construction/factorisation before the repeated solves",
                "total_time_scope": "setup_seconds plus median_solve_seconds",
                "preconditioner_metadata": {} if preconditioner is None else preconditioner.metadata,
            }
        )
    return diagnostics, timings


def run() -> None:
    """Execute manufactured-solution, stress-RHS, and timing experiments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="../configs/prototype.json")
    parser.add_argument("--output", default="../results/prototype_results.json")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    config_path = (here / args.config).resolve()
    output_path = (here / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config_path)
    length = float(cfg["domain_length"])
    diagnostic_ns = [int(n) for n in cfg["diagnostic_interior_points"]]
    timing_ns = [int(n) for n in cfg["timing_interior_points"]]
    epsilons = [float(e) for e in cfg["epsilons"]]
    timing_epsilons = [float(e) for e in cfg["timing_epsilons"]]
    finite_modes = cfg["finite_modes"]
    wide_mode_list = wide_modes(int(cfg["wide_mode_max"]), int(cfg["wide_seed"]))
    equal_energy_mode_list = equal_energy_modes(int(cfg["wide_mode_max"]), int(cfg["equal_energy_seed"]))
    single_p, single_q, _ = cfg["single_mode"]

    results: dict = {
        "config": cfg,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "derivation": {
            "domain": "(0,1)^2",
            "pde": "-div(diag(1, epsilon) grad u) = f",
            "boundary": "u=0 on boundary",
            "dof_order": "C-order flattening of array[row, column], k=row*n+column; contiguous lines vary column",
            "kronecker_order": "A = kron(I,T) + epsilon*kron(T,I); with row-major k=row*n+column, kron(I,T) acts within each contiguous row block along column/x",
            "sine_mode_axes": "v_pq(row,column)=sin(p*pi*column*h)sin(q*pi*row*h); p is the contiguous column/x mode and q is the row/y mode",
            "line_preconditioner_matrix": "M = kron(I, T + 2*epsilon/h^2 I), the exact block diagonal of A",
            "line_preconditioner_notation": "not the incomplete kron(I,T) matrix; the transverse diagonal shift is included",
            "discrete_eigenvector": "sin(p*pi*i*h)*sin(q*pi*j*h)",
            "discrete_eigenvalue": "4/h^2*sin^2(p*pi/(2*(n+1))) + epsilon*4/h^2*sin^2(q*pi/(2*(n+1)))",
            "cg_one_step": "zero-start CG sees b proportional to one eigenvector, so alpha=1/lambda",
            "five_mode_bound": "exact arithmetic CG needs at most the number of distinct eigenvalues in the RHS invariant subspace",
            "finite_precision_explanation": "loss of A-conjugacy and residual-gap effects can require extra iterations to meet the true residual stopping test",
            "condition_number_scope": "equal grid spacing, square grid, constant diagonal anisotropy, homogeneous Dirichlet",
            "condition_number_formula": "kappa(A)=sin^2(n*pi/(2*(n+1)))/sin^2(pi/(2*(n+1))), independent of epsilon",
            "line_preconditioned_spectrum": "With A=I kron T + epsilon T kron I and M=I kron (T + 2*epsilon/h^2 I), theta_pq=(mu_p+epsilon*mu_q)/(mu_p+2*epsilon/h^2)",
            "line_preconditioned_condition_number": "kappa_M=(1+epsilon*kappa_T)/(1+epsilon) for n>=2 under this ordering",
            "line_preconditioned_scope": "constant coefficients, equal spacing, homogeneous Dirichlet, line block aligned with the coefficient-1 direction",
            "line_preconditioner_is_direct_A_block_diagonal": True,
            "error_separation": "discretisation=x_ref-u_exact; algebraic=x_iter-x_ref",
            "norms": "L2_h=h*||e||2; Linf=max(abs(e)); residual is recomputed from b-Ax",
        },
        "single_mode": [],
        "grid_convergence": [],
        "finite_mode_solver": [],
        "wide_frequency": {
            "seed": int(cfg["wide_seed"]),
            "mode_max": int(cfg["wide_mode_max"]),
            "mode_count": len(wide_mode_list),
            "purpose": "algorithm stress test, not a physical forcing model",
            "coefficient_quantity": "u spectral coefficients; b coefficients are recorded separately",
            "coefficient_normalization": "global L2 normalization of u coefficients",
            "coefficient_summary": coefficient_summary(wide_mode_list),
            "diagnostics": [],
            "timings": [],
        },
        "equal_energy_wide": {
            "seed": int(cfg["equal_energy_seed"]),
            "mode_max": int(cfg["wide_mode_max"]),
            "mode_count": len(equal_energy_mode_list),
            "purpose": "same mode count with equal coefficient energy; separates energy distribution from mode count",
            "coefficient_quantity": "u spectral coefficients; b coefficients are recorded separately",
            "coefficient_normalization": "equal coefficient magnitude with global L2 norm 1",
            "coefficient_summary": coefficient_summary(equal_energy_mode_list),
            "diagnostics": [],
            "timings": [],
        },
        "full_spectrum": {
            "seed": int(cfg["full_spectrum_seed"]),
            "purpose": "algorithm stress test covering every discrete sine mode; not a physical forcing model",
            "coefficient_generation": "standard_normal coefficients followed by global L2 normalization for each grid",
            "coefficient_summary_by_grid": [],
            "diagnostics": [],
            "timings": [],
        },
        "spectral_energy": [],
        "condition_numbers": [],
        "jacobi_iteration": [],
    }

    for n in diagnostic_ns:
        _, h = grid(n, length)
        u_exact = sine_mode(n, length, int(single_p), int(single_q))
        for epsilon in epsilons:
            a = anisotropic_matrix(n, h, epsilon)
            continuous_lambda = (math.pi / length) ** 2 * (int(single_p) ** 2 + epsilon * int(single_q) ** 2)
            discrete_lambda = discrete_mode_eigenvalue(n, h, epsilon, int(single_p), int(single_q))
            b = continuous_lambda * u_exact
            x_ref = (continuous_lambda / discrete_lambda) * u_exact
            result = run_cg(a, b, cfg["rtol"], cfg["atol"], cfg["maxiter"], None, x_ref, h, True)
            actual_alpha = float(np.dot(result["solution"], b) / np.dot(b, b))
            results["single_mode"].append(
                {
                    "n": n,
                    "h": h,
                    "epsilon": epsilon,
                    "continuous_lambda": continuous_lambda,
                    "discrete_lambda": discrete_lambda,
                    "theoretical_cg_alpha": 1.0 / discrete_lambda,
                    "actual_cg_alpha": actual_alpha,
                    "discrete_eigenvector_residual_l2": float(np.linalg.norm(a @ u_exact - discrete_lambda * u_exact)),
                    "cg_iterations": result["iterations"],
                    "cg_info": result["info"],
                    "true_residual_l2": result["true_residual_l2"],
                    "stopping_threshold_l2": result["stopping_threshold_l2"],
                    "discretisation_l2_h": l2_h(x_ref - u_exact, h),
                    "discretisation_linf": linf(x_ref - u_exact),
                    "algebraic_l2_h": result["algebraic_l2_h"],
                }
            )

    for epsilon in epsilons:
        rows = sorted([r for r in results["single_mode"] if r["epsilon"] == epsilon], key=lambda r: r["n"])
        for previous, current in zip(rows, rows[1:]):
            current["observed_order_l2_h"] = math.log(previous["discretisation_l2_h"] / current["discretisation_l2_h"]) / math.log(previous["h"] / current["h"])
            current["observed_order_linf"] = math.log(previous["discretisation_linf"] / current["discretisation_linf"]) / math.log(previous["h"] / current["h"])
        results["grid_convergence"].append({"epsilon": epsilon, "rows": rows})

    for n in diagnostic_ns:
        _, h = grid(n, length)
        for epsilon in epsilons:
            a = anisotropic_matrix(n, h, epsilon)
            u_finite, f_finite = rich_solution(n, length, finite_modes, epsilon)
            b_discrete = a @ u_finite
            x_ref_cont = spla.spsolve(a, f_finite)
            results["finite_mode_solver"].extend(
                finite_mode_record(n, h, epsilon, finite_modes, "five_mode_continuous_rhs", f_finite, u_finite, x_ref_cont, a, cfg)
            )
            results["finite_mode_solver"].extend(
                finite_mode_record(n, h, epsilon, finite_modes, "five_mode_discrete_rhs", b_discrete, u_finite, u_finite, a, cfg)
            )
            jacobi = run_jacobi_iteration(a, f_finite, cfg["rtol"], cfg["jacobi_maxiter"], h)
            results["jacobi_iteration"].append({"n": n, "h": h, "epsilon": epsilon, **jacobi})

    for n in timing_ns:
        _, h = grid(n, length)
        for epsilon in timing_epsilons:
            a = anisotropic_matrix(n, h, epsilon)
            u_wide, _ = rich_solution(n, length, wide_mode_list, epsilon)
            b_wide = a @ u_wide
            diagnostics, timings = timed_spectral_solver(
                n,
                h,
                epsilon,
                a,
                b_wide,
                "wide_discrete_rhs",
                len(wide_mode_list),
                "fixed-seed algorithm stress test, not a physical forcing model",
                cfg,
            )
            results["wide_frequency"]["diagnostics"].extend(diagnostics)
            results["wide_frequency"]["timings"].extend(timings)

            results["spectral_energy"].append({
                "rhs": "wide_random_144",
                "quantity_u": "solution u spectral coefficients",
                "quantity_b": "right-hand-side b=Au spectral coefficients",
                "n": n,
                "epsilon": epsilon,
                "u": coefficient_summary(wide_mode_list),
                "b": coefficient_summary(rhs_modes_from_solution_modes(n, h, epsilon, wide_mode_list)),
            })

            u_equal, _ = rich_solution(n, length, equal_energy_mode_list, epsilon)
            b_equal = a @ u_equal
            diagnostics, timings = timed_spectral_solver(
                n,
                h,
                epsilon,
                a,
                b_equal,
                "equal_energy_144_rhs",
                len(equal_energy_mode_list),
                "fixed-seed same-count stress test with equal coefficient energy",
                cfg,
            )
            results["equal_energy_wide"]["diagnostics"].extend(diagnostics)
            results["equal_energy_wide"]["timings"].extend(timings)

            results["spectral_energy"].append({
                "rhs": "equal_energy_144",
                "quantity_u": "solution u spectral coefficients",
                "quantity_b": "right-hand-side b=Au spectral coefficients",
                "n": n,
                "epsilon": epsilon,
                "u": coefficient_summary(equal_energy_mode_list),
                "b": coefficient_summary(rhs_modes_from_solution_modes(n, h, epsilon, equal_energy_mode_list)),
            })

            u_full, _, full_summary = full_spectrum_solution(n, length, epsilon, int(cfg["full_spectrum_seed"]))
            b_full = a @ u_full
            if not any(item["n"] == n for item in results["full_spectrum"]["coefficient_summary_by_grid"]):
                results["full_spectrum"]["coefficient_summary_by_grid"].append({"n": n, "quantity": "u", **full_summary})
            full_modes = full_spectrum_modes(n, int(cfg["full_spectrum_seed"]))
            results["spectral_energy"].append({
                "rhs": "full_spectrum",
                "quantity_u": "solution u spectral coefficients",
                "quantity_b": "right-hand-side b=Au spectral coefficients",
                "n": n,
                "epsilon": epsilon,
                "u": coefficient_summary(full_modes),
                "b": coefficient_summary(rhs_modes_from_solution_modes(n, h, epsilon, full_modes)),
            })
            diagnostics, timings = timed_spectral_solver(
                n,
                h,
                epsilon,
                a,
                b_full,
                "full_discrete_spectrum_rhs",
                n * n,
                "fixed-seed algorithm stress test covering the full discrete spectrum",
                cfg,
            )
            results["full_spectrum"]["diagnostics"].extend(diagnostics)
            results["full_spectrum"]["timings"].extend(timings)

    for n in diagnostic_ns:
        _, h = grid(n, length)
        for epsilon in epsilons:
            kappa_t = discrete_condition_number(n, h)
            mu_min = 4.0 / (h * h) * math.sin(math.pi / (2 * (n + 1))) ** 2
            mu_max = 4.0 / (h * h) * math.sin(n * math.pi / (2 * (n + 1))) ** 2
            line_min = (mu_min + epsilon * mu_min) / (mu_min + 2.0 * epsilon / (h * h))
            line_max = (mu_min + epsilon * mu_max) / (mu_min + 2.0 * epsilon / (h * h))
            results["condition_numbers"].append(
                {
                    "n": n,
                    "h": h,
                    "epsilon": epsilon,
                    "formula_condition_number": kappa_t,
                    "line_preconditioned_min_spectrum": line_min,
                    "line_preconditioned_max_spectrum": line_max,
                    "line_preconditioned_condition_number": line_max / line_min,
                }
            )

    output_path.write_text(json.dumps(results, indent=2))
    print(json.dumps({
        "output": str(output_path),
        "single_mode_rows": len(results["single_mode"]),
        "finite_mode_rows": len(results["finite_mode_solver"]),
        "wide_timing_rows": len(results["wide_frequency"]["timings"]),
        "equal_energy_timing_rows": len(results["equal_energy_wide"]["timings"]),
        "full_spectrum_timing_rows": len(results["full_spectrum"]["timings"]),
        "condition_rows": len(results["condition_numbers"]),
    }, indent=2))


if __name__ == "__main__":
    run()
