# Anisotropic diffusion solvers and layered-interface conduction

This repository contains two independent numerical studies.

## Research questions

1. **Spectral structure and OpenMP scaling of line-PCG.** A line
   preconditioner is compared with CG and Jacobi-PCG for a constant-coefficient
   anisotropic diffusion operator. The study separates algorithmic convergence
   from same-solver OpenMP timing.
2. **Finite-volume heat conduction across a layered interface.** Harmonic and
   arithmetic interface conductivities are compared in a two-layer steady
   conduction problem with an analytic reference solution.

## Reports

- [SC1 report PDF](reports/pdf/SC1_line_pcg_stage_report.pdf) and
  [Markdown source](reports/SC1_line_pcg_stage_report.md)
- [SC2 report PDF](reports/pdf/SC2_layered_thermal_stage_report.pdf) and
  [Markdown source](sc2_layered_thermal/reports/SC2_layered_thermal_stage_report.md)
- [SC1 Chinese explanation](reports/SC_stage_report_zh.md)
- [SC2 Chinese explanation](sc2_layered_thermal/reports/SC2_layered_thermal_stage_report_zh.md)

The repository URL is intentionally not recorded here until a real remote is
created. The PDF links can then be replaced with the verified public URL.

## Main saved results

SC1 contains a seven-point ($n=128$) anisotropy diagnostic and a separate
formal ($n=256$) C++/OpenMP timing experiment. The line preconditioner uses
the actual block ($M = I \otimes (T + 2\varepsilon h^{-2}I)$). The Python
diagnostic and C++ timing use different representations and are not one
performance curve.

SC2 contains five aligned grids, (n=16,32,64,128,256). For the reported
temperature and local interface-flux errors, harmonic averaging is about
second order and arithmetic averaging about first order over the finest
intervals. The harmonic mean-flux error is near roundoff in this aligned,
uniform-mode configuration and is not assigned an order.

## Quick Start

Run from this repository root. The following commands first make a temporary
copy, so derived figures and CSV files cannot overwrite the distributed
saved-result package:

```bash
SC_REPRO_ROOT=$(mktemp -d /tmp/sc_saved_results.XXXXXX)
cp -R . "$SC_REPRO_ROOT/repository"
cd "$SC_REPRO_ROOT/repository"
python3 tools/audit_saved_results.py
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/sc_plot_sc1 python3 src/plot_sc1_epsilon_sweep.py
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/sc_plot_sc2 python3 sc2_layered_thermal/src/plot_grid_extension.py
```

The audit reads the included JSON records. The plotting commands regenerate
derived SVG, PDF, PNG and CSV files only in the temporary copy. PDF
compilation and intentional solver reruns are documented in
[REPRODUCE.md](REPRODUCE.md).

## Reproducibility limits

The public candidate contains source code, configurations, saved scalar
results and figures, but no compiled binaries, virtual environment, raw RHS
archives or large external datasets. The saved-result analyses are directly
reproducible. Re-running the C++/OpenMP timing requires a local compiler and
OpenMP runtime; re-running the Python diagnostics requires the listed Python
dependencies. Exact historical generation provenance is stored in the result
metadata where available; a historical `pending_commit` field is not replaced
by the current commit.

The studies cover one constant-coefficient model, one Apple arm64 machine for
the timing evidence, and prescribed manufactured or analytic test data. They
do not establish MPI scaling, application-specific performance, or a general
claim for all anisotropy or layered-material problems.
