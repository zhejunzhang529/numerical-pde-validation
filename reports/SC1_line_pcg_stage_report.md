# Spectral structure and OpenMP scaling of line-PCG

[Code and saved results: GitHub](https://github.com/zhejunzhang529/numerical-pde-validation)

## Research Background

Solving an anisotropic diffusion equation efficiently requires more than adding
threads. Strong directional coupling can make an iterative method spend most
of its work resolving one set of grid lines. I compare CG with Jacobi-PCG and
line-PCG to test whether a preconditioner aligned with those lines changes
convergence, then measure the separate effect of OpenMP on the same solvers.

## Methodology

For
$-\nabla\cdot(\operatorname{diag}(1,\varepsilon)\nabla u)=f$ on the unit square
with homogeneous Dirichlet boundaries, $h=1/(n+1)$ and
$A=I\otimes T+\varepsilon T\otimes I$, where
$T=h^{-2}\operatorname{tridiag}(-1,2,-1)$. Let $i,j=1,\ldots,n$,
$x_i=ih$ and $y_j=jh$, with $i$ the contiguous column index and $j$ the row
index. The zero-based row-major storage index is
$k=(j-1)n+(i-1)$. The discrete sine modes are

\[
v^{(p,q)}_{j,i}=\sin(p\pi i h)\sin(q\pi j h),
\qquad \lambda_{pq}=\mu_p+\varepsilon\mu_q,
\]

where $\mu_r=4h^{-2}\sin^2(r\pi/[2(n+1)])$. This ordering is consistent with
$A=I\otimes T+\varepsilon T\otimes I$: the first term acts along $i$, and
the second along $j$. The implemented line block is
$M=I\otimes(T+2\varepsilon h^{-2}I)$, with one reused tridiagonal
factorisation; its shared-basis eigenvalues are
$\theta_{pq}=(\mu_p+\varepsilon\mu_q)/(\mu_p+2\varepsilon h^{-2})$.

Single-mode tests validate the stencil and the one-step zero-start CG result.
The main algorithm diagnostic fixes the 144 modal coefficients of a manufactured
solution $u$ and, for every $\varepsilon$, rebuilds $b=A(\varepsilon)u$.
Thus each solver sees the same $A$, $b$ and zero initial vector at that point;
the right-hand side is not held numerically constant across $\varepsilon$.
The seven-point sweep uses $n=128$, $\varepsilon\in\{10^{-4},2\times10^{-4},
5\times10^{-4},10^{-3},2\times10^{-3},5\times10^{-3},10^{-2}\}$ and
$\mathrm{rtol}=10^{-10}$. CG and Jacobi-PCG have overlapping iteration counts
in this constant-coefficient case. The separate timing panel is the formal
$n=256$, $\varepsilon=10^{-2}$ C++/OpenMP benchmark on an Apple M3 Pro.
Total time is setup plus median solve; error bars show the population standard
deviation of seven solve-time repeats.

## Results and Discussion

Across the seven-point $n=128$ sweep, line-PCG requires 8--67 iterations,
whereas CG and Jacobi-PCG require 321--699; all 21 true relative residuals
satisfy the $10^{-10}$ stopping threshold. The overlap of CG and Jacobi-PCG
is expected here: the constant-coefficient diagonal is a scalar multiple of
the identity, so Jacobi changes scaling without changing the exact-arithmetic
condition number. The line block retains the strong coupling direction,
and its preconditioned spectrum
$\theta_{pq}=(\mu_p+\varepsilon\mu_q)/(\mu_p+2\varepsilon h^{-2})$
becomes more concentrated as $\varepsilon$ decreases. This is an
RHS-dependent iteration result, not a claim that iteration reduction equals
the same wall-time speedup or that every RHS behaves identically.

The formal $n=256$, $\varepsilon=10^{-2}$ case separately gives 141 line-PCG
iterations versus 1400 for CG, with true relative residuals below
$9.34\times10^{-11}$. The saved $n=16$, $\varepsilon=10^{-2}$ residual history
and endpoint spectrum remain supplementary diagnostics rather than additional
points in the seven-point curve.

The change in spectrum and iteration count is the algorithmic benefit of line
preconditioning. The parallel benefit is measured separately for a fixed
solver: $S(p)=T_{\mathrm{OpenMP-1}}/T_{\mathrm{OpenMP-p}}$,
$E(p)=S(p)/p$, with $T_{\mathrm{serial}}/T_{\mathrm{OpenMP-p}}$ reported as
a separate serial baseline. At four threads, line-PCG has $S(4)=2.25$,
$E(4)=0.562$ and $T_{\mathrm{serial}}/T_4=2.19$; the corresponding CG values
are $1.82$, $0.456$ and $1.76$.

The study uses a constant-coefficient model, one Apple M3 Pro platform, four
timed configurations and a constructed spectral RHS. The Python reference is
CSR while the C++ implementation is matrix-free, so their absolute times are
not directly comparable; cache, bandwidth and core-scheduling explanations
were not separately measured.

References: Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM
(2003); SciPy, `sparse.linalg.cg` documentation. The derivation and
implementation are independent project work.
