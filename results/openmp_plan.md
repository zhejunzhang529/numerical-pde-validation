# Minimal OpenMP plan — not installed or executed

The serial matrix-free benchmark is complete. This file records the smallest
next toolchain and experiment design; it is deliberately a plan-only result.

## Current state

The available compiler is Apple clang 15.0.0 at `/usr/bin/c++`. The local
inspection found no Homebrew `libomp` installation. No package was installed,
no OpenMP executable was built, and no thread-scaling result is reported.

## Minimal installation candidate

Retain the existing Apple clang frontend and install only the OpenMP runtime:

```bash
brew install libomp
OMP_PREFIX="$(brew --prefix libomp)"
c++ -std=c++17 -O2 -Wall -Wextra -pedantic \
  -Xpreprocessor -fopenmp \
  -I"$OMP_PREFIX/include" -L"$OMP_PREFIX/lib" -lomp \
  src/cpp_serial.cpp -o build/cpp_serial_openmp
```

These commands were not executed in this stage. The first post-install check
would be a tiny compile/run test plus a one-thread correctness comparison; a
successful compiler flag alone would not establish numerical correctness.

## Parallel regions

The first OpenMP version should parallelise only independent work already
present in the serial algorithm:

1. Matrix-free stencil output: parallelise the grid-point loop. Each output
   entry is independent and boundary branches remain unchanged.
2. Jacobi inverse: parallelise the elementwise scaling loop.
3. Line preconditioner: parallelise over rows. The forward and backward
   Thomas sweeps within one row remain serial because of their dependencies;
   the one factorisation remains shared and reused.
4. CG vector updates: parallelise independent elementwise updates and use
   OpenMP reductions for dot products and norms.

Preconditioner setup, file I/O, and the outer solver iteration control remain
serial in the first version. No new preconditioner or application problem is
introduced.

## Fair thread test

Use the same fixed-seed 144-mode RHS files, zero initial vector, tolerance,
maximum iterations, and matrix-free ordering as the serial benchmark. Test
`n=128,256`, `epsilon=0.01,0.0001`, and threads `1,2,4,6,8,12`. For each
thread count, use one warm-up and seven timed repeats. Record setup, median
solve, repeat standard deviation, total cost, iteration count, and an
independently recomputed true relative residual. Set and record
`OMP_NUM_THREADS`; use `OMP_PROC_BIND=close` and `OMP_PLACES=cores` if the
runtime supports them.

The fair comparison sequence is:

1. serial C++ (`-O2`) versus one-thread OpenMP C++;
2. OpenMP thread scaling at identical problem sizes;
3. only then compare the parallel matrix-free implementation with the Python
   CSR reference, explicitly labelling the representation difference.

One-thread numerical agreement and common stopping behaviour are completion
requirements before discussing speedup. Thread speedup is computed against
the serial C++ median solve time for the same case, not against Python.
