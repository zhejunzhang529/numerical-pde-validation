# Post-review SC timing supplement

This is a separate correctness/timing supplement. The original full thread
scan remains in `results/openmp_benchmark.json` and is not replaced.

Scope: (n=256), epsilon (0.01) and (10^{-4}), the same fixed-seed 144-mode
RHS generation, serial C++, OpenMP-1 and OpenMP-4, one warm-up and seven timed
repeats. Every timed solve now records `converged`, `iterations` and a freshly
recomputed `true_relative_residual`; the C++ benchmark checks these fields
after timing.

| epsilon | solver | serial total (s) | OpenMP-1 total (s) | OpenMP-4 total (s) | timed iterations | maximum timed true relative residual | Speedup: serial / OpenMP-4 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.01 | CG | 0.398670 | 0.412487 | 0.245052 | 1400 | 9.24e-11 | 1.627 |
| 0.01 | Jacobi-PCG | 0.402068 | 0.415306 | 0.248977 | 1400 | 9.31e-11 | 1.615 |
| 0.01 | line-PCG | 0.083202 | 0.084608 | 0.039012 | 141 | 9.34e-11 | 2.133 |
| 1e-4 | CG | 0.185759 | 0.191863 | 0.113847 | 651 | 9.40e-11 | 1.632 |
| 1e-4 | Jacobi-PCG | 0.187794 | 0.194509 | 0.116221 | 651 | 9.35e-11 | 1.616 |
| 1e-4 | line-PCG | 0.006789 | 0.006943 | 0.003217 | 11 | 1.43e-11 | 2.110 |

Across 126 timed solver executions, each solver contributes 42 executions; all
passed the (10^{-10}) relative residual check.
The final-column speedup is `T_serial / T_OpenMP-4`, not its reciprocal. The
audit also recomputes `T_serial / T_OpenMP-1` and `T_OpenMP-1 / T_OpenMP-4` from
the same saved times. The supplement is descriptive and does not select a
replacement best thread or alter the original result.
