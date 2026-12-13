# OpenMP implementation status

The C++ matrix-free implementation contains conditional OpenMP regions; the
serial build remains unchanged when `_OPENMP` is not defined.

Implemented regions:

- grid-point stencil rows;
- Jacobi elementwise application;
- independent rows of the line preconditioner, with each Thomas sweep kept
  serial;
- CG/PCG vector updates and reduction operations.

## Toolchain

Homebrew was checked through `/opt/homebrew/bin/brew`. The only formulas
installed in this step were:

- `cmake 4.4.5`, required by the source build of `libomp` on this macOS 14
  configuration;
- `libomp 23.1.4`.

No unrelated formula was upgraded and no global shell or compiler configuration
was modified. The runtime is used through explicit project compile and runtime
paths under `/opt/homebrew/opt/libomp`.

The OpenMP executable was built with Apple clang 15.0.0 using C++17, `-O2`,
the project warnings, `-Xpreprocessor -fopenmp`, the explicit libomp include
and library paths, `-lomp`, and an executable rpath to the libomp library.

## Verification and benchmark

The OpenMP executable passed the independent eight-case correctness suite over
`n=3,8,32,64` and `epsilon=1,1e-4`. Matrix action, both preconditioner
actions, known-solution comparison, SciPy comparison, and recomputed true
relative residual checks passed.

The formal benchmark used fixed-seed 144-mode RHS files for `n=128,256` and
`epsilon=0.01,0.0001`, one warm-up and seven timed repeats. It compares serial
C++, OpenMP 1 thread, and OpenMP 2/4/6/8/12 threads. All runs converged.

The complete records are in `results/openmp_benchmark.json`; the summarized
comparison is in `results/openmp_benchmark_report.md`. The current C++ timing
reports preconditioner setup and total solver cost; individual preconditioner
application time is not separately instrumented.
