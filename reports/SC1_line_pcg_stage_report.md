# Preconditioning and OpenMP Scaling for Anisotropic Diffusion

[Code repository: GitHub](https://github.com/zhejunzhang529/numerical-pde-validation)

**Research Background.** The cost of solving anisotropic diffusion problems
depends on both iterative convergence and the cost of each iteration. This
study examines directional preconditioning, matrix representation and
shared-memory parallelism as separate parts of the time to a verified solution.

**Methodology.** The model is

$$
-\nabla\cdot(\operatorname{diag}(1,\varepsilon)\nabla u)=f
$$

on the unit square with homogeneous Dirichlet boundaries. With
`h=1/(n+1)` and `T=h^{-2}tridiag(-1,2,-1)`,

$$
A=I\otimes T+\varepsilon T\otimes I,\qquad
M=I\otimes(T+2\varepsilon h^{-2}I).
$$

`M` is the row-wise line block-Jacobi preconditioner; one tridiagonal
factorisation is prepared and reused. For fixed `n`, the preconditioned
eigenvalues cluster around unity as `epsilon` decreases. With
`mu_r=4h^{-2} sin^2(r pi/[2(n+1)])`,
`theta_pq=(mu_p+epsilon mu_q)/(mu_p+2 epsilon h^{-2})` are the eigenvalues
of `M^{-1}A`.

A fixed 144-mode manufactured solution was used, with
`b=A(epsilon)u` rebuilt for each epsilon. All solvers used double precision
and a zero initial guess; convergence required the explicitly recomputed
condition `||b-Ax||_2/||b||_2 <= 1e-10`.

**Results and Discussion.** Under strong anisotropy (`epsilon=1e-4`, `n=512`),
line-PCG uses 16 iterations and 0.0365 s, versus 1333 iterations and 1.25 s
for CG, a measured ratio of about 34.2 times. At `epsilon=1`, it still uses
fewer iterations (1192 versus 1554), but takes 2.61 s versus 1.47 s, so fewer
iterations do not ensure a wall-time gain. Figure 1 merges the coincident CG
and Jacobi-PCG convergence curves; the raw three-algorithm table remains in
`figure_1_convergence_summary.csv`.

CSR denotes the compressed sparse-row operator, MF the matrix-free stencil,
and Reduced the line apply with redundant copying and output initialisation
removed. Across six common serial line-PCG cases, MF is 1.16--1.46 times
faster than CSR; this combines representation and operator-implementation
changes rather than isolating a single hardware effect. Profiling identified
the line preconditioner as the largest single-thread cost, motivating Reduced.
Five of six serial comparisons showed lower median times. At `n=512` and
`epsilon=1e-4`, Reduced was 2.1 percent slower in the implementation study
but 1.7 percent faster in the separate measurements used for Table 1.

For `n=512`, `epsilon=1e-2`, the preconditioner share falls from 52.5 percent
at one thread to 31.7 percent at twelve, while dot/reduction rises from 32.6
percent to 40.4 percent of complete solve time. The 12-thread speedups are
0.43, 1.63, 3.45 and 4.73 for `n=128,256,512,1024`. These are measured module
shares, not hardware-bound diagnoses. The cumulative table is generated from
full-precision saved records by
`results/sc1_hpc_candidate/table_1_cumulative_speedup.tex`.

The evidence is limited to a constant-coefficient model, a fixed
manufactured-solution family, one Apple M3 Pro platform and the recorded
compiler/runtime. The theoretical arithmetic intensities are logical access
estimates, not measured DRAM traffic; peak RSS and hardware counters were not
recorded. The fixed 144-mode solution gives `b=A(epsilon)u` separately for each
epsilon, and implementations within a configuration share that `A` and `b`.
Figure 1(b) reports medians and IQRs of seven solve times, with the same
measured setup cost added to each time.

## References

Hestenes, M. R. and Stiefel, E. (1952), “Methods of conjugate gradients for
solving linear systems,” *Journal of Research of the National Bureau of
Standards*, 49, 409--436. DOI: 10.6028/jres.049.044.

Saad, Y. (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.

Williams, S., Waterman, A. and Patterson, D. (2009), “Roofline: an insightful
visual performance model for multicore architectures,” *Communications of the
ACM*, 52(4), 65--76. DOI: 10.1145/1498765.1498785.
