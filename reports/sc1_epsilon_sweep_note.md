# SC1 epsilon sweep diagnostic

This is a fixed-n=128 Python algorithm diagnostic. The 144 modal coefficients define the manufactured solution `u`; for each epsilon the right-hand side is rebuilt as `b = A(epsilon) u`. Thus the matrix and RHS change together with epsilon, while the solution coefficients remain fixed.

Protocol: `wide_discrete_rhs`, seed `20261027`, zero-start CG, `rtol=1e-10`, `atol=0`, `maxiter=10000`, and CG/Jacobi-PCG/line-PCG. The diagnostic records true residuals recomputed as `||b-Ax||_2/||b||_2`; the callback history is also a recomputed residual history, not a recursive estimate. These timings are run-recording metadata only and are not a performance benchmark.

The three rows at ε = 1e-4, 1e-3 and 1e-2 were reused after protocol checks; the other four epsilon values were run in this supplement. No historical result file was overwritten.

## Iteration and residual summary

| ε | origin | CG | Jacobi-PCG | line-PCG | max true relative residual |
|---:|:---:|---:|---:|---:|---:|
| 0.0001 | reused | 321 | 321 | 8 | 9.184e-11 |
| 0.0002 | new | 357 | 357 | 9 | 9.318e-11 |
| 0.0005 | new | 431 | 431 | 13 | 8.672e-11 |
| 0.001 | reused | 438 | 438 | 17 | 9.056e-11 |
| 0.002 | new | 527 | 527 | 25 | 8.025e-11 |
| 0.005 | new | 639 | 639 | 43 | 9.880e-11 |
| 0.01 | reused | 699 | 699 | 67 | 9.728e-11 |

All 21 records returned `info=0` and satisfied the saved true-residual threshold. The line preconditioner reduces iterations most clearly as ε decreases because its block follows the dominant column-direction coupling; the result remains RHS-dependent. Jacobi-PCG is expected to overlap CG here because the constant-coefficient diagonal is a scalar multiple of the identity. A lower iteration count is not reported as the same proportional wall-time speedup.

The source result, source code, configuration, Git commit, numerical-library versions and thread environment are recorded in the JSON metadata. The n=256 C++/OpenMP timings remain a separate protocol and are not joined to this curve.

## Reproduction

From a Git clone of this repository, with the runner's paths interpreted
relative to `src/`: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 src/run_sc1_epsilon_sweep.py --output ../results/repro_runs/sc1_epsilon_sweep.json`.
