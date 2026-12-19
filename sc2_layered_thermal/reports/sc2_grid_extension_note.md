# SC2 five-grid validation

## Protocol and provenance

The study uses five aligned grids, `n=16,32,64,128,256`, with harmonic and
arithmetic interface averaging.  The continuous problem, cell-centre
finite-volume assembly, analytic reference, `float64` arithmetic and SciPy
`spsolve` are fixed.  Here `n` is the number of cells in each horizontal
direction, each layer has `n/2` vertical cells, and `h_x=h_z=1/n`.  The signed
convention is `q_down = k dT/dz`, positive downwards.

The source SHA-256 and row provenance are recorded in
`results/grid_extension.json`.  Case timing includes assembly, direct solve,
diagnostics and recomputation of the true linear-system residual, but excludes
JSON serialization.  Peak memory was not measured.

## Five-grid errors

The temperature RMS is the cell-centre root-mean-square error.  The interface
quantity is the relative (L^2) error of the signed local interface
`q_down`; the mean-flux column is the relative error of the equal-width bottom
boundary mean against the analytic cross-section mean.

For the uniform mode, the exact resistance is
`R_exact=1/2+1/8=5/8`.  With `d_-=d_+=h/2`, harmonic averaging gives
`R_h=5/8`, while arithmetic averaging gives
`R_a=5/8-9h/40`.  Thus the arithmetic mean-flux relative error is
`9h/(25-9h)=(9/25)h+O(h^2)`.  The saved five-grid comparison is in
`results/mean_flux_derivation_check.csv`.

| method | n | temperature RMS | temperature max | interface signed q_down rel. L2 | bottom mean-flux rel. error | true residual | heat balance | new-case time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| harmonic | 16 | 2.4473e-4 | 1.0036e-3 | 1.0886e-4 | 3.0531e-15 | 5.56e-16 | 1.44e-14 | reused |
| harmonic | 32 | 6.2146e-5 | 2.7613e-4 | 2.7536e-5 | 8.3267e-16 | 9.25e-16 | 2.16e-14 | reused |
| harmonic | 64 | 1.5597e-5 | 7.2178e-5 | 6.9043e-6 | 1.5266e-15 | 1.29e-15 | 2.62e-14 | reused |
| harmonic | 128 | 3.9032e-6 | 1.8436e-5 | 1.7273e-6 | 4.3576e-14 | 1.94e-15 | 4.24e-13 | 0.1901 |
| harmonic | 256 | 9.7603e-7 | 4.6576e-6 | 4.3191e-7 | 3.5222e-13 | 2.69e-15 | 2.49e-12 | 0.7390 |
| arithmetic | 16 | 7.7840e-3 | 2.0106e-2 | 2.3323e-2 | 2.3018e-2 | 6.36e-16 | 8.82e-15 | reused |
| arithmetic | 32 | 3.8511e-3 | 1.0297e-2 | 1.1532e-2 | 1.1378e-2 | 1.04e-15 | 2.58e-14 | reused |
| arithmetic | 64 | 1.9149e-3 | 5.2085e-3 | 5.7342e-3 | 5.6568e-3 | 1.32e-15 | 4.71e-14 | reused |
| arithmetic | 128 | 9.5477e-4 | 2.6191e-3 | 2.8592e-3 | 2.8204e-3 | 1.92e-15 | 3.48e-13 | 0.1809 |
| arithmetic | 256 | 4.7670e-4 | 1.3133e-3 | 1.4276e-3 | 1.4082e-3 | 2.71e-15 | 2.41e-12 | 0.7605 |

## Adjacent observed orders

Orders use the actual ratio (p=\log(E_h/E_{h/2})/\log(h/(h/2))).  The
64-to-128 and 128-to-256 intervals are:

| method | interval | temperature RMS | temperature max | interface signed q_down | bottom mean flux |
|---|---|---:|---:|---:|---:|
| harmonic | 64 to 128 | 1.9986 | 1.9691 | 1.9989 | not reported: roundoff-dominated |
| harmonic | 128 to 256 | 1.9996 | 1.9848 | 1.9997 | not reported: roundoff-dominated |
| arithmetic | 64 to 128 | 1.0041 | 0.9918 | 1.0040 | 1.0041 |
| arithmetic | 128 to 256 | 1.0021 | 0.9959 | 1.0020 | 1.0020 |

The harmonic temperature RMS and local interface-flux errors continue to show
approximately second-order behaviour over the five grids.  The arithmetic
errors remain approximately first order.  The harmonic bottom mean-flux error
is between (10^{-15}) and (10^{-13}), so an apparent order would mainly
describe floating-point cancellation rather than discretization.

The two-panel figure `results/grid_extension_convergence.svg` (also PDF and
PNG) shows the five measured grid points.  The `O(h^2)` and `O(h)` lines
are slope references anchored at the `n=16` error of the corresponding metric;
they are not fits and do not add data points.

## Algebraic accuracy and limits

The four fine-grid cases returned finite values without solver warnings.  Their
true linear-system residuals are (1.92\times10^{-15}) to
(2.71\times10^{-15}), and their global heat-balance errors are
(3.48\times10^{-13}) to (2.49\times10^{-12}).  These diagnostics are
small relative to the reported discretization errors, but a small residual
alone does not prove that the numerical solution has small error relative to
the continuous solution.

The near-roundoff mean-flux error is specific to this aligned configuration
and its uniform mode; local flux errors remain finite.  The result remains a
validation of this two-layer, aligned, illustrative-coefficient model rather
than a general claim for non-aligned interfaces, other material laws or other
boundary data.
