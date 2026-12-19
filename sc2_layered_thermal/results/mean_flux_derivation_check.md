# Mean-flux derivation check

This file is derived from the saved `grid_extension.json`; no new PDE solve was run.

For `k_- = 1`, `k_+ = 4`, and `h=1/n`, the uniform mode has
`R_exact = 5/8`, `R_harmonic = 5/8`, and
`R_arithmetic = 5/8 - 9h/40`.  Therefore the arithmetic relative
mean-flux error is `9h/(25-9h)`.  The harmonic prediction is zero in
exact arithmetic; its saved residual is roundoff-level.

Maximum absolute difference, arithmetic rows: `3.295e-13`.
Maximum absolute difference, harmonic rows versus zero: `3.522e-13`.

The result is a uniform-mode statement for this aligned geometry.  It does not
assign the same order to the nonuniform temperature or local interface-flux errors.
