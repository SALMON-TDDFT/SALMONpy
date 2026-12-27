# Synthetic ACE probes on 16 MPI ranks

Run from the repository root on one host with 16 MPI slots. Use Bash,
Python 3 with NumPy and mpi4py, GNU Fortran with real128, Open MPI,
ScaLAPACK, LAPACK (Accelerate on macOS) and shasum. The Python binding,
mpifort and mpirun must use the same MPI installation. Use normal Python
assertions. No solver, input deck or checkpoint is needed.

```bash
bash tools/check_ace_probes_mpi.sh "$results_dir" "$python_executable" "$checker"
```

Supply an existing results directory and absolute paths to the Python
interpreter and the workspace check_forbidden_eigensolvers.py. The latter
two default to python3 and the checkout's tools/check_forbidden_eigensolvers.py.
Each invocation creates a fresh result directory and a disposable build
directory under /tmp. The runner checks solver and generated sources before
compilation and all probe objects before linking. It stops on audit failure.
Use a fresh run after source changes because the generators extract code by
source markers. The result directory includes generated sources and executable
SHA256 records. Keep the logs outside Git.

| Output | Interpretation |
| --- | --- |
| diagnostics.csv | 100 comparisons of five factor diagnostics across two sizes and ten cases. Missing columns can yield infinite condition estimates. |
| metric.log | 45 panel comparisons and a final PASS. Checks collective counts, payloads and bitwise results. |
| drift.log | 152 spectrum observations and 256 TRD rows comparing serial and distributed reduction. |
| boundary.log | 640 threshold cases. Compare expected with raw, ray and shifted. Only shifted must agree throughout. |
| cost.log | 42 reconstruction measurements. Quadruple precision decisions run only at grid 4096, spatial 1 and order at most 256. Other rows measure reconstruction without that decision. |

The threshold sweep deliberately oversamples ratios near 1e-12. Raw and
Rayleigh disagreement counts can depend on the MPI and linear algebra
implementation. They do not estimate production failure rates. Timings
are machine dependent. The probes do not change production thresholds.
