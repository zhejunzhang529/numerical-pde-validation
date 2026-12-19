# SC/HPC environment record

The recorded runs used macOS 14.4 on an Apple M3 Pro (arm64), Python 3.12.6, NumPy 2.5.0,
SciPy 1.18.0, Matplotlib 3.11.0 and pandas 3.0.3. The C++ compiler was Apple
Clang with `-std=c++17 -O2 -Wall -Wextra -pedantic`. OpenMP used Homebrew
`libomp` through project compiler flags; no system default compiler or global
shell configuration was changed. The original and supplement records contain
the compiler, flags, OpenMP runtime, thread counts, warm-up and repeat count.

The public package excludes the build directory and binaries. Read-only audits
and plots require only Python, NumPy, Matplotlib and the saved JSON files.
