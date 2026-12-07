# SC2 error definitions

- `temperature_l2_cell_center`: root mean square of the cell-centre temperature error against the analytic temperature, `sqrt(mean((T_h - T_exact)^2))`.
- `temperature_linf_cell_center`: maximum absolute cell-centre temperature error, `max(abs(T_h - T_exact))`.
- `interface_downward_heat_flux_l2_relative_error`: Euclidean norm of the local interface signed `q_down = k dT/dz` error divided by the Euclidean norm of the analytic interface signed component, sampled at interface face centres. With z upward, the Fourier component is `q_z=-q_down`; negative `q_down` means local upward flow.
- `bottom_mean_downward_heat_flux`: arithmetic mean of signed fluxes at the equal-width bottom faces, equivalent to `(1/Lx) integral q_down(x,0) dx`. It is not a domain-volume average or an average of absolute values.
- `exact_cross_section_mean_downward_heat_flux`: analytic cross-section mean, `(T_top_mean-T_b)/(h1/k1+h2/k2)`, independent of height because the cosine mode integrates to zero and the sides are insulated.
- `bottom_mean_downward_heat_flux_relative_error`: absolute error in the computed bottom-boundary mean divided by the absolute analytic cross-section mean.
- `global_heat_balance_relative_error`: absolute difference between the integrated signed bottom and top downward-positive components divided by `max(1, abs(integrated bottom flux))`. This measures conservation of the assembled solution, not agreement with the analytic Fourier field.
- `linear_system_relative_residual`: `||A T_h - b||_2 / ||b||_2` for the assembled finite-volume linear system.

Observed orders use the saved error values and the actual factor-two grid
ratios between `nx=16,32,64` with `nz_each=nx/2`. The original pre-sign-fix
numeric record is retained as `validation_original_upward_sign.json`.

The intermediate record with incorrect `magnitude` names is preserved as
`validation_legacy_magnitude_names.json`. `src/correct_flux_metadata.py` only
renames saved fields and corrects descriptions, checking every numeric leaf.
All variables are nondimensional. The analytic `q_down` reaches about -1.3901
near the top boundary; its interface values and cross-section mean remain
positive. No absolute value is taken before computing a mean flux.
