# Layered finite-volume heat conduction

This study solves a nondimensional two-layer steady conduction problem on the
unit square. The lower and upper layers have conductivities 1 and 4, the
interface is at `z=1/2`, the side walls are insulated, and the bottom and top
temperatures are `0` and `1 + 0.25*cos(pi*x)`. The interface is aligned with a
cell face. The signed convention is `q_down = k*dT/dz`, positive downwards;
local negative values therefore represent upward heat flow.

The main question is whether a conservative face flux is also accurate at a
conductivity jump. Harmonic averaging represents the two serial half-cell
resistances, while arithmetic averaging is a deliberately contrasting face
coefficient. The analytic solution combines a uniform mode with a matched
hyperbolic mode.

## Saved-result redraw

Run from the repository root in a temporary copy:

```bash
MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/sc2_mpl" \
  python3 sc2_layered_thermal/src/plot_physical_interface.py
MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/sc2_mpl" \
  python3 sc2_layered_thermal/src/plot_grid_extension.py
```

The scripts read `results/grid_extension.json` and write vector/raster figures
and scalar tables below `results/`. They do not solve the PDE. The report is
available at `reports/pdf/SC2_layered_thermal_stage_report.pdf` with its
Markdown source at `reports/SC2_layered_thermal_stage_report.md`.

## Metrics and limits

The temperature metric is the cell-centre RMS error. The local interface metric
is the relative Euclidean (`L2`) error of the signed interface `q_down`; the
mean-flux metric is the relative error of the equal-width bottom-face mean,
not a volume average or an average of absolute values. The assembled-system
residual and global heat-balance error are also retained. All variables are
nondimensional, peak memory was not measured, and the five-grid order evidence
is limited to this aligned geometry and these illustrative conductivities.

The numerical implementation and reproduction boundaries are described in the
root [REPRODUCE.md](../REPRODUCE.md).
