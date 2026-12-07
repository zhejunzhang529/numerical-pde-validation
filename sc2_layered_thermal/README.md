# SC2 layered thermal validation

This is an independent numerical sample, separate from the anisotropic solver
study. It solves a two-layer steady
conduction model `-div(k(z) grad T)=0` on the unit square, with insulated
sides, fixed bottom temperature, nonuniform top temperature, and ideal
interface continuity. Conductivities are illustrative.

Run from the SC repository:

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/cambridge_mpl \
  python3 sc2_layered_thermal/src/plot_results.py
MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/cambridge_mpl \
  python3 sc2_layered_thermal/src/plot_grid_extension.py
```

The first plotting command redraws figures from the original saved
`validation.json`; the second redraws the five-grid extension from
`results/grid_extension.json`. Neither command runs a solver. The independent
fine-grid runner is only for intentionally repeating the four fine-grid cases.
It records the Git revision with `git rev-parse HEAD`, so run it from a Git
clone; a ZIP extraction is for audit, redraw and report reading:

```bash
python3 sc2_layered_thermal/src/run_grid_extension.py
```

It writes only `results/grid_extension.json` and an in-progress record; it does
not overwrite `results/validation.json`.

`results/validation.json` contains the analytic coefficients, grid errors,
observed orders, heat-flux errors, linear-system residuals, and global heat
balance. `q_down = k dT/dz` is the signed component with downward positive;
the physical upward-coordinate Fourier component is `q_z = -k dT/dz`.
Near the top boundary `q_down` reaches about -1.3901, indicating local upward
flow. Interface flux and the cross-section mean remain positive. The stored
mean is computed on the bottom boundary, not as a domain-volume average or a
mean of absolute values. All quantities use nondimensional variables.
The interface is aligned with cell faces. The previous JSON with the incorrect
`upward` field names is preserved as
`results/validation_original_upward_sign.json`; its numerical values are not
reinterpreted as a new experiment. `results/temperature_fields_finest.svg`,
`results/grid_errors.svg`, and `results/thermal_model_schematic.svg` are
generated only from the corrected JSON. No external data or external project
code is required.

The intermediate `magnitude`-named JSON is also retained as
`results/validation_legacy_magnitude_names.json`. The current keys are defined
in `results/error_definitions.md`. The metadata-only correction command is
`python3 sc2_layered_thermal/src/correct_flux_metadata.py`; it preserves every
numeric value and never runs the solver. The five-grid extension used the
separate `run_grid_extension.py` entry point; the original
`run_validation.py` was not rerun and its saved result was not overwritten.

The report now uses `results/grid_extension_convergence.svg` as its main
five-grid convergence figure. It plots temperature RMS error and local
signed-interface-flux relative L2 error for n=16, 32, 64, 128 and 256. The
temperature field, original three-grid convergence plot and broader error plot
remain supplementary figures. The bottom-mean flux error remains documented
in the extension table and text.
The analytic reference combines the half-cell series resistance for the
uniform component with a matched hyperbolic mode for the top perturbation.
Because the interface is a cell face, the harmonic face conductance is
conservative and approximately second-order in this aligned case, while the
arithmetic alternative is approximately first-order for the reported error
metrics. The near-roundoff bottom mean is a special property of the uniform
mode, not a claim about every local flux. The finite-volume context is Eymard,
Gallouët and Herbin, *Finite Volume
Methods*, Handbook of Numerical Analysis VII (2000), DOI
10.1016/S1570-8659(00)07005-8; Patankar, *Numerical Heat Transfer and Fluid
Flow* (1980) is the heat-transfer reference for interface conductance.
