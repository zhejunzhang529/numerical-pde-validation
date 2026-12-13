# Spectral structure and implementation trade-offs in anisotropic diffusion

## 1. Research question

Anisotropic diffusion is a controlled problem for separating algorithmic convergence from implementation and parallel scaling. This study asks when a line-PCG preconditioner exploits the strong coupling direction, how that choice interacts with CSR and matrix-free operators, and how the resulting implementation scales with OpenMP threads. The manufactured right-hand side is deliberately wide-band: it is a solver stress test, not physical data.

## 2. Mathematical model and spectrum

The discrete operator is the constant-coefficient five-point discretisation of an anisotropic diffusion equation on a uniform square grid. With row-major ordering,

\[
A = I\otimes T + \varepsilon T\otimes I,
\]

where \(T\) is the one-dimensional Dirichlet operator. The line preconditioner used in the experiments is

\[
M = I\otimes\left(T+2\varepsilon h^{-2}I\right).
\]

Its inverse treats the principal line coupling directly, changing the eigenvalue distribution of \(M^{-1}A\). The diagonal of the uniform-grid operator is constant, so Jacobi is only a scalar scaling here; it does not improve the exact-arithmetic condition number. Spectral clustering explains why line-PCG can reduce iterations, but a particular RHS still determines the observed convergence trajectory.

## 3. Experimental protocol

The V2 protocol uses float64 arithmetic, a zero initial guess, the fixed 144-mode manufactured solution and seed 20261027, with rtol=1e-10, atol=0 and maxiter=10000. At each \(\varepsilon\), the same manufactured solution is used but \(b=A(\varepsilon)u\) is rebuilt. Every result records a recomputed true residual; V2 verifies a candidate before accepting it.

The completed algorithm-convergence grid contains 60 mathematical configurations: \(n=128,256,512,1024\), five values \(\varepsilon\in\{10^{-4},10^{-3},10^{-2},10^{-1},1\}\), and CG, Jacobi-PCG and line-PCG. The original 45 records and four qualifying n=1024 pilot records were reused for convergence evidence; only the remaining 11 n=1024 cases were run. They took 167.92 s and were not treated as repeated performance timings.

For timing studies, solve includes workspace reset, iterations, candidate and final true-residual verification, but excludes input/output and operator/preconditioner setup. Total is solve plus the recorded operator, preconditioner and workspace setup. Within a seven-repeat configuration the setup is shared, not independently remeasured seven times. Tables report medians, IQRs and population standard deviations. OpenMP speedup is
\[
S(p)=T_{\mathrm{OMP1}}/T_{\mathrm{OMP}p},\qquad E(p)=S(p)/p.
\]

## 4. Verified convergence and residual gap

The n=1024 iteration table is:

| \(\varepsilon\) | CG | Jacobi-PCG | line-PCG |
|---:|---:|---:|---:|
| 1e-4 | 2730 | 2730 | 29 |
| 1e-3 | 4076 | 4076 | 119 |
| 1e-2 | 5636 | 5636 | 565 |
| 1e-1 | 4841 | 4842 | 1449 |
| 1 | 3131 | 3132 | 2397 |

All 15 configurations converged with final true relative residual below the fixed threshold. Six of the 11 new runs rejected an initial recursive-residual candidate and accepted after one further iteration. Details are in results/sc1_hpc_formal_v2_analysis/rejected_candidates.csv. The complete 60-point scan contains eight rejected candidates because it also includes the previous n=512 and n=1024 pilot events.

The original V1 failure remains separately documented. At n=512, \(\varepsilon=0.1\), the recursive relative residual first crossed the threshold while the recomputed true residual was just above it. V2 rejected that candidate and accepted the next iterate. The measured residual-vector gap is evidence of finite-precision discrepancy, not proof that residual gap is the only possible failure mechanism.

## 5. Algorithmic trade-offs

At n=1024, \(\varepsilon=1e-4\), line-PCG requires 29 iterations versus 2730 for CG; at \(\varepsilon=1e-2\) the counts are 565 and 5636. Jacobi-PCG overlaps CG in this constant-diagonal setting. At \(\varepsilon=1\), line-PCG takes 2397 iterations versus 3131 for CG. These are iteration results for the fixed wide-band RHS, not a universal runtime law.

At n=512, CG and line-PCG have total medians 1.248099 s and 0.036487 s for \(\varepsilon=1e-4\). At \(\varepsilon=1\), they are 1.473111 s and 2.609185 s. The same preconditioner is therefore not uniformly faster across this parameter range.

## 6. Matrix representation

At n=512, \(\varepsilon=1e-4\), total medians are 1.774795 s for CSR CG, 1.267169 s for matrix-free CG, 0.037132 s for matrix-free line-PCG, and 0.037903 s for reduced-copy matrix-free line-PCG. This implementation-study comparison is 2.1% slower for Reduced-copy. In the separate cumulative measurements used for the report table, the corresponding baseline and Reduced medians are 0.03856179 s and 0.03791096 s, so Reduced is 1.7% faster there. Both measurements are retained; they are not interchangeable batches. CSR and matrix-free also change storage and implementation together, so their difference is not attributed to storage alone.

## 7. Profiling-guided optimisation

The profiling figure uses complete solve time as denominator. At n=512, \(\varepsilon=1e-4\), one-thread profiling assigns approximately 51.3% to the line preconditioner, 32.3% to dot/reduction, 8.3% to operator application, 5.8% to vector updates, 2.1% to true-residual verification and 0.2% to unclassified time. These are software module timings, not hardware counter measurements. They do not prove memory-bound, compute-bound, cache, bandwidth or heterogeneous-core causes.

The theoretical cost table in results/sc1_hpc_formal_v2_analysis/theoretical_cost_model.csv gives the corrected source-level estimates: an interior matrix-free stencil uses 8 FLOPs and 48 logical bytes; an interior CSR row uses 10 FLOPs and 116 logical bytes without row-pointer reuse, or 112 bytes in an ideal shared-endpoint model. It distinguishes logical vector/index traffic from actual DRAM traffic; the estimates are not measured bandwidth.

## 8. Strong scaling

For \(\varepsilon=10^{-2}\), total-time speedups relative to OpenMP-1 are approximately 0.43, 1.63, 3.45 and 4.73 at 12 threads for n=128, 256, 512 and 1024. The small-grid slowdown and larger-grid gains are retained without selecting a favourable case. Serial C++ is a separate baseline; it is not substituted for OpenMP-1 in S(p).

## 9. Cumulative optimisation gains

The cumulative chain records n=512 and \(\varepsilon=10^{-4},10^{-2}\): CSR CG serial, CSR line-PCG serial, matrix-free line-PCG serial, reduced-copy serial, OpenMP-1, OpenMP-4 and OpenMP-12. For \(\varepsilon=10^{-4}\), total median changes from 1.779948 s to 0.013294 s, a cumulative ratio of about 133.89. For \(\varepsilon=10^{-2}\), it changes from 3.725830 s to 0.207457 s, about 17.96. These are complete-chain ratios, not standalone OpenMP speedups; OpenMP-4 and OpenMP-12 are alternatives.

## 10. Limitations and conclusions

The evidence is limited to a constant-coefficient model, a fixed manufactured RHS family, one Apple arm64 machine and the recorded compiler/runtime configuration. The formal V2 audit covers 200 logical records and 962 timed executions; all saved timed results pass their true-residual checks. Peak RSS, memory bandwidth and hardware performance counters were not measured. The results support a conditional conclusion: line-PCG can substantially reduce iterations when its block structure matches the dominant coupling, while runtime benefit depends on \(\varepsilon\), grid size, representation and threading. They do not establish a universal preconditioner or scaling law.

All tables and figures are generated from saved JSON records by src/analyze_sc1_hpc_formal_v2.py; the original V1/V2 result directories are not overwritten.
