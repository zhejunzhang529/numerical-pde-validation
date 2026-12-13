# SC1 HPC measurement round 2

This note records an independent measurement round based on source commit
`4247b47ad88e63d9980ff37df985904fc34cced0`. The original pilot under
`results/sc1_hpc_pilot/` was not overwritten.

## Measurement baseline

The unified C++ implementation now has two explicit execution paths. With
`profile=false`, operator application, preconditioner application, dot
products and vector updates call the arithmetic directly; only the outer
complete-solve timer remains. With `profile=true`, the same arithmetic is
wrapped by module timers. The small-grid checks below compare the two paths
through the resulting actions and solutions.

Only the selected operator is constructed for a normal run. Both operators
are constructed only with `--include-actions`, which is used by correctness
checks. Matrix-free construction is timed rather than reported as a fixed
zero. The solve boundary is the same for all variants: workspace reset,
iterations and final independently recomputed true residual verification;
input/output, operator setup, preconditioner setup and one-time workspace
allocation are outside this boundary.

Every timed repeat now stores its own time, iterations, convergence flag,
true relative residual and stopping threshold. A failed repeat makes the
executable return non-zero, and the audit checks all repeats rather than only
the representative record.

The tested `reduced_copy` variant keeps preallocated work vectors, removes
the unnecessary clearing of fully overwritten operator outputs, and forms
the line-preconditioner forward substitution directly from the input rather
than copying the whole input first. It does not assume that the old
`assign` calls necessarily allocated memory.

## Correctness

The independent runner tested `n=3, 8, 16`,
`epsilon=10^-4, 0.1, 1`, matrix-free and CSR representations, baseline and
reduced-copy variants, CG/Jacobi-PCG/line-PCG, and serial plus OpenMP with two
threads. This produced 72 checks. Operator and preconditioner actions,
solutions and independently recomputed residuals all passed. The largest
action discrepancy was `9.09e-13`; the largest solution discrepancy against
the known manufactured solution or SciPy reference was `7.82e-10`. The
largest difference between C++ and independently recomputed relative
residuals was `1.58e-16`. The correctness report is
`results/sc1_measurement_round2/correctness/report.json`.

## Bounded repeated timing

The timing cases are `n=512`, matrix-free line-PCG, `epsilon=10^-4` and
`epsilon=1`. Each of the 16 `(epsilon, variant, implementation)` groups has
seven timed repeats, one warm-up per invocation, and a balanced round-robin
order. The table reports median solve time and population standard deviation;
the paired difference is reduced-copy minus baseline for matched repetition
indices.

| epsilon | implementation | baseline seconds | reduced-copy seconds | paired difference | paired relative |
|---:|:---|---:|---:|---:|---:|
| 1e-4 | serial C++ | 0.034756 ± 0.000581 | 0.034076 ± 0.000012 | -0.001037 | -2.93% |
| 1e-4 | OpenMP-1 | 0.039520 ± 0.000708 | 0.038853 ± 0.000019 | -0.000950 | -2.36% |
| 1e-4 | OpenMP-4 | 0.013871 ± 0.000166 | 0.013018 ± 0.000299 | -0.000694 | -4.99% |
| 1e-4 | OpenMP-12 | 0.013255 ± 0.000191 | 0.012469 ± 0.000206 | -0.000885 | -6.60% |
| 1 | serial C++ | 2.663292 ± 0.061590 | 2.582543 ± 0.058282 | -0.085643 | -3.20% |
| 1 | OpenMP-1 | 3.022635 ± 0.055912 | 2.975902 ± 0.054364 | -0.030657 | -1.00% |
| 1 | OpenMP-4 | 0.998257 ± 0.004321 | 0.937561 ± 0.006855 | -0.058514 | -5.85% |
| 1 | OpenMP-12 | 0.933404 ± 0.012727 | 0.888953 ± 0.009219 | -0.048173 | -5.12% |

All 112 timed repeats passed the stopping rule. The iteration counts were
16 at `epsilon=10^-4` and 1192 at `epsilon=1` for both variants in these
cases. The observed variant is faster in every listed paired aggregate, but
this is a bounded two-epsilon pilot rather than a claim about all grids or
right-hand sides. The raw records and order are retained in
`results/sc1_measurement_round2/timed_runs/` and
`results/sc1_measurement_round2/timed_schedule.json`.

## Profiling and perturbation

Profiling used the same two epsilons, both variants, OpenMP-1 and OpenMP-4,
five paired profile-off/profile-on repetitions, for 80 raw executions. Module
shares use the complete solve wall time as denominator. The unclassified
remainder is the difference between that denominator and the four measured
module totals; it is not a measurement of synchronization. The vector-update
category also contains final residual-vector formation, which is part of the
stated solve boundary.

Representative mean shares were:

| epsilon | variant | threads | operator | preconditioner | dot/reduction | vector update | unclassified |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 1e-4 | baseline | 1 | 9.1% | 50.0% | 34.7% | 5.8% | 0.4% |
| 1e-4 | baseline | 4 | 11.6% | 44.8% | 33.4% | 9.3% | 1.0% |
| 1e-4 | reduced-copy | 1 | 8.9% | 51.0% | 33.8% | 5.9% | 0.4% |
| 1e-4 | reduced-copy | 4 | 9.2% | 44.5% | 35.7% | 9.6% | 1.1% |
| 1 | baseline | 1 | 9.0% | 53.0% | 32.0% | 6.0% | 0.0% |
| 1 | baseline | 4 | 11.4% | 47.3% | 31.5% | 9.7% | 0.0% |
| 1 | reduced-copy | 1 | 8.5% | 52.8% | 32.6% | 6.1% | 0.0% |
| 1 | reduced-copy | 4 | 9.3% | 46.5% | 33.6% | 10.5% | 0.0% |

The eight profile-off/on paired groups show small, variable perturbations;
for example, the mean relative differences range from about -5.0% to +2.1%
across these cases, with non-zero paired variation. These measurements are
diagnostic only and are not included in the timing comparison above. They
support treating preconditioner and reduction work as the largest measured
module categories in these cases, but do not establish a hardware-level
compute-bound, memory-bound, cache, bandwidth or core-scheduling cause.

## Provenance and next step

The complete machine-readable audit is
`results/sc1_measurement_round2/audit.json`; configuration is
`configs/sc1_hpc_measurement_round2.json`; the correctness and timing entry
points are `src/verify_measurement_round2.py` and
`src/run_measurement_round2.py`. The audit passed all 112 timed-repeat
checks, all 80 profiling-repeat checks, seven-repeat group checks and
profiling-share closure. The driver wall-time sum was approximately 227.3 s
for the timed runs and 92.4 s for profiling; this excludes any claim about
hardware peak memory.

The evidence supports retaining the reduced-copy variant for a subsequent,
carefully bounded study, while keeping the baseline as the comparison
reference. It does not justify a larger parameter scan yet. The next useful
step would be a pre-registered representative-size check at `n=512` followed
by a small `n=1024` pilot only if memory and timeout limits are first recorded;
no `n=1024` run was performed here.
