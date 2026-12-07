# Finite-volume heat conduction across a layered interface

[Code and saved results: GitHub](https://github.com/zhejunzhang529/numerical-pde-validation)

## Research Background

A finite-volume solution can conserve heat and still predict the wrong
temperature field. I investigate this distinction in a two-layer conductor by
comparing harmonic and arithmetic averaging at the material interface.

## Methodology

The model is \(-\nabla\cdot(k(z)\nabla T)=0\) on the unit square. The
piecewise-constant conductivities are (k=1) in the lower half and (k=4)
in the upper half, with insulated side walls, (T=0) at the bottom, and
\(T=1+0.25\cos(\pi x)\) at the top. Ideal contact imposes continuous
temperature and normal heat flux; the interface is aligned with a cell face.

For half-cell distances (d_-) and (d_+), the serial face resistance is
\(R_f=d_-/k_-+d_+/k_+\), giving
\(k_h=(d_-+d_+)/R_f\); the arithmetic alternative is
\(k_a=(k_-+k_+)/2\). Both schemes use one face flux and conserve the assembled
balance, but only the harmonic value represents the two serial half-cell
resistances. The analytic reference combines a uniform component with a
matched hyperbolic cosine mode.

The signed component \(q_{\mathrm{down}}=k\,dT/dz\) is positive downwards;
near the top boundary it reaches about \(-1.3901\), while interface and
cross-section means remain positive. Temperature error is the cell-centre RMS
norm, local interface error is a signed relative (L^2) norm of
\(q_{\mathrm{down}}\), and mean-flux error compares the bottom-boundary mean
with the analytic cross-section mean.

## Results and Discussion

The five-grid study uses (n=16,32,64,128,256), (h=1/n), the same
continuous problem, and an interface coincident with a grid face. From
64\(\to\)128 and 128\(\to\)256, harmonic averaging gives temperature RMS
orders 1.9986 and 1.9996, and local interface-flux orders 1.9989 and 1.9997.
Arithmetic averaging gives the corresponding orders 1.0041, 1.0021 and 1.0040,
1.0020. The full temperature maximum-norm results and all ten scalar rows are
in [`grid_extension_table.csv`](../results/grid_extension_table.csv).

The harmonic bottom mean-flux errors at (n=128) and (n=256) are
\(4.36\times10^{-14}\) and \(3.52\times10^{-13}\), so no meaningful order is
assigned near roundoff. Arithmetic mean-flux orders are 1.0041 and 1.0020.
The near-roundoff mean-flux error is specific to this aligned configuration
and its uniform mode; local flux errors remain finite.

The four fine-grid systems have true linear-system residuals between
\(1.92\times10^{-15}\) and \(2.71\times10^{-15}\), with heat-balance errors
below \(2.5\times10^{-12}\). A small algebraic residual alone does not prove
small continuous-solution error. The conclusion is limited to this aligned
two-layer model, illustrative conductivities, one cosine mode and the tested
platform.

The main figure is [`grid_extension_convergence.svg`](../results/grid_extension_convergence.svg).
Its dotted (O(h^2)) and dashed (O(h)) lines are (C n^{-2}) and (C n^{-1})
slope references, anchored in each panel at fixed offsets of 0.65 times the
harmonic (n=16) error and 1.35 times the arithmetic (n=16) error. They are
not fits. The temperature field, original three-grid plot and broader error
plot remain available as supplementary figures.

## References

Eymard, Gallouët and Herbin, *Finite Volume Methods*, *Handbook of Numerical
Analysis* VII (2000), DOI 10.1016/S1570-8659(00)07005-8; Patankar, *Numerical
Heat Transfer and Fluid Flow* (1980).
