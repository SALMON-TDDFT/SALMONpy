# Checked ACE diagnostics

The attached fast HSE checked step enables diagnostics only during its synchronous
RT call. A successful ACE build uses two deterministic complex probes indexed by
global orbital number. The probes do not advance the solver random stream.
The performance entry never enables them. Neither score controls acceptance.

For input orbitals U, exchange action W, factors F and probe matrix P, residual
is the Frobenius norm of dv F(Fᴴ UP) + WP divided by the norm of WP.
The explicit offdiag score compares FᴴFP with diag(FᴴF)P, relative to the latter.
The packed offdiag_fit score removes the best complex diagonal fit to the two
responses, relative to the norm of FᴴFP. It applies W and the metric factor
separately. The two scores have different scales. Neither estimates a condition
number or proves the absence of errors. A zero denominator gives an unavailable
diagnostic. High column correlation can coexist with correct reproduction.

Run `bash tools/check_ace_sketch_mpi.sh RESULTS_DIRECTORY [CHECKER]` from the
repository root with GNU Fortran, Open MPI, OpenBLAS and ScaLAPACK. The test
uses 16 ranks and synthetic matrices, without an RT solver. It counts complex
matrix SUM calls in a temporary communication module and exposes the private
packed diagnostic only in the test copy. The explicit packed reference and fault
injection run outside the measured construction calls. The adapter scope is
checked separately in tools/test_hse_performance_votes.py.

## Spectrum frequency

Each checked RT attempt that reaches the spectrum comparison writes an
`ACE spectrum` summary on each contributing owner. Sum the near counts
and divide by the sum of evaluated counts across the records of interest.
Count one spectrum per eigensolve, including rejected spectra, not every
eigenvalue or every MPI replica. Zero-action shortcuts do not solve a spectrum.
Attempts include failures and retried step numbers can repeat. Rank is local
to the attached group. The status is the local RT return code before agreement.

For finite endpoints and a positive maximum, the diagnostic band is
abs(min - 1e-12 max) <= 8 epsilon(binary64) max. The counter near_rejected
counts near spectra on the rejected side, including equality. Unavailable
counts nonfinite endpoints and nonpositive maxima separately. This empirical
band is not a change to acceptance and never triggers another eigensolve.
The performance route does not update, collect, or print counters.
