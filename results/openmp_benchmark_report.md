# OpenMP benchmark report

There are four `(n, epsilon)` configurations, not four independent random RHS
draws. Each configuration uses the same seed `20261027` to generate one
12x12=144 sine-mode coefficient set; its discrete `b=A u` vector differs with
the grid and anisotropy. The RHS is therefore a fixed wide-band algorithm
stress construction, not a physical forcing model. One warm-up and seven
timed repeats were used. `total` is
preconditioner setup plus median solve time; repeat-level times and standard
deviations are retained in `openmp_benchmark.json`.

Hardware/software: Apple arm64, AppleClang 15.0.0, C++17, `-O2`; `libomp`
23.1.4 from `/opt/homebrew/opt/libomp`; `OMP_PROC_BIND=close` and
`OMP_PLACES=cores`. The C++ representation is a matrix-free five-point
stencil with row-major `k=row*n+column`.

## n=128, epsilon=0.01

| run | CG total s / speedup | Jacobi total s / speedup | line total s / speedup | max true residual |
|---|---:|---:|---:|---:|
| serial | 0.053400 / 1.000 | 0.053440 / 1.000 | 0.010270 / 1.000 | 9.673e-11 |
| OpenMP 1 | 0.055532 / 0.962 | 0.054865 / 0.974 | 0.009724 / 1.056 | 9.671e-11 |
| OpenMP 2 | 0.062882 / 0.849 | 0.068331 / 0.782 | 0.009400 / 1.093 | 9.671e-11 |
| OpenMP 4 | 0.064108 / 0.833 | 0.069577 / 0.768 | 0.008377 / 1.226 | 9.669e-11 |
| OpenMP 6 | 0.116106 / 0.460 | 0.124784 / 0.428 | 0.013393 / 0.767 | 9.677e-11 |
| OpenMP 8 | 0.121809 / 0.438 | 0.133298 / 0.401 | 0.011205 / 0.917 | 9.671e-11 |
| OpenMP 12 | 0.138045 / 0.387 | 0.163679 / 0.326 | 0.016895 / 0.608 | 9.674e-11 |

## n=128, epsilon=0.0001

| run | CG total s / speedup | Jacobi total s / speedup | line total s / speedup | max true residual |
|---|---:|---:|---:|---:|
| serial | 0.024480 / 1.000 | 0.023416 / 1.000 | 0.001176 / 1.000 | 9.969e-11 |
| OpenMP 1 | 0.025673 / 0.954 | 0.024346 / 0.962 | 0.001223 / 0.962 | 9.969e-11 |
| OpenMP 2 | 0.028856 / 0.848 | 0.029753 / 0.787 | 0.001177 / 0.999 | 9.912e-11 |
| OpenMP 4 | 0.029543 / 0.829 | 0.030321 / 0.772 | 0.001068 / 1.101 | 9.953e-11 |
| OpenMP 6 | 0.052979 / 0.462 | 0.053676 / 0.436 | 0.001708 / 0.688 | 9.954e-11 |
| OpenMP 8 | 0.055436 / 0.442 | 0.057055 / 0.410 | 0.001803 / 0.652 | 9.968e-11 |
| OpenMP 12 | 0.093136 / 0.263 | 0.070891 / 0.330 | 0.002220 / 0.530 | 9.927e-11 |

## n=256, epsilon=0.01

| run | CG total s / speedup | Jacobi total s / speedup | line total s / speedup | max true residual |
|---|---:|---:|---:|---:|
| serial | 0.426410 / 1.000 | 0.427145 / 1.000 | 0.084826 / 1.000 | 9.321e-11 |
| OpenMP 1 | 0.442343 / 0.964 | 0.444755 / 0.960 | 0.087052 / 0.974 | 9.326e-11 |
| OpenMP 2 | 0.320137 / 1.332 | 0.327362 / 1.305 | 0.058415 / 1.452 | 9.312e-11 |
| OpenMP 4 | 0.242567 / 1.758 | 0.242598 / 1.761 | 0.038692 / 2.192 | 9.334e-11 |
| OpenMP 6 | 0.321981 / 1.324 | 0.333584 / 1.280 | 0.044028 / 1.927 | 9.322e-11 |
| OpenMP 8 | 0.340590 / 1.252 | 0.354095 / 1.206 | 0.048723 / 1.741 | 9.331e-11 |
| OpenMP 12 | 0.392887 / 1.085 | 0.411117 / 1.039 | 0.051116 / 1.659 | 9.327e-11 |

## n=256, epsilon=0.0001

| run | CG total s / speedup | Jacobi total s / speedup | line total s / speedup | max true residual |
|---|---:|---:|---:|---:|
| serial | 0.199057 / 1.000 | 0.200893 / 1.000 | 0.007259 / 1.000 | 9.395e-11 |
| OpenMP 1 | 0.205446 / 0.969 | 0.208852 / 0.962 | 0.007401 / 0.981 | 9.392e-11 |
| OpenMP 2 | 0.149546 / 1.331 | 0.152258 / 1.319 | 0.004776 / 1.520 | 9.389e-11 |
| OpenMP 4 | 0.113243 / 1.758 | 0.234193 / 0.858 | 0.003268 / 2.221 | 9.389e-11 |
| OpenMP 6 | 0.147722 / 1.348 | 0.156649 / 1.282 | 0.004129 / 1.758 | 9.392e-11 |
| OpenMP 8 | 0.169552 / 1.174 | 0.195212 / 1.029 | 0.004427 / 1.640 | 9.391e-11 |
| OpenMP 12 | 0.196427 / 1.013 | 0.187904 / 1.069 | 0.004219 / 1.721 | 9.391e-11 |

All runs converged. The OpenMP result is workload-dependent: n=128 is
dominated by parallel overhead, while n=256 shows useful but non-linear gains,
generally strongest near four threads. This is a fixed algorithm stress test,
not a general hardware or application-performance claim. Individual
preconditioner-application timing is not separately instrumented in the
current C++ benchmark.
