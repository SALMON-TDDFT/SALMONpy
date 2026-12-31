# Ground states from atomic structures

[日本語](DFT.md)

The ASE-independent `salmonpy.dft.DFT` takes atomic numbers, row-vector cells in
bohr and fractional positions. `salmonpy.ase.dft_from_atoms` copies an ASE structure
and converts angstrom to bohr without reordering atoms or changing the cell.

## Prepare and review a GS

Before calculation, propose structure, XC, potentials, electron/state counts,
grid/k sampling, SCF settings, resources and saved outputs for human confirmation.
See [the research workflow](RESEARCH_WORKFLOWS.en.md).
After **every new or changed GS**, save outputs and residual history, show a
residual plot and stop for human review, even if converged or part of an approved
series. GS creation and downstream bands/TDDFT are separate stages.

Use the [ASE GS-only example](ASE.en.md#ase-structure-to-gs-only-and-review).
Its Si settings are connection-test values, not accuracy defaults for another
material. Inputs and pseudopotentials must already be prepared; neither model
construction nor execution downloads them. See [explicit potential acquisition](PSEUDOPOTENTIALS.en.md).

The neutral ASE route infers electron count from pseudopotential valences when
omitted and checks explicit counts. Direct DFT construction requires an explicit
count. Atomic numbers are not valence counts. Scalar closed-shell inputs require
an even electron count and sufficient states. ASE initial charges and magnetic
moments are not imported. KY `_rps.dat` and norm-conserving UPF are supported;
PAW and ultrasoft potentials are not.

## Input and execution scope

`DFT` model support is broader than the separate-process `DFT.run` adapter.

| Route | Scope |
|---|---|
| `DFT.run` | Fixed-ion, fully periodic, unpolarized scalar PZ, Libxc-PZ, Libxc-PBE and TB-mBJ; one MPI rank |
| SOC model preparation | `spin_orbit=True`, fully relativistic NC-UPF for every species; execute through a supporting retained-GS library |
| HSE06/PBE0 | Explicitly capable `NativeGSBackend` session; not batch `DFT.run` |
| Molecular hybrid GS | Separate isolated retained-GS route; not batch `DFT.run` |

Libxc functionals require a Libxc-enabled calculation program. Use a compatible
verified executable; the wheel's supported operating systems do not certify an
additional solver executable. See the runtime task in `python -m salmonpy.manual`.

The executable must provide `gs_status.dat` (`SALMONPY_GS_V1`, Hartree) and
`gs_forces.dat` (`SALMONPY_FORCES_V1`, Hartree/bohr). Other calculation adapters
need their own capabilities. Arbitrary binary restart compatibility between builds
is not guaranteed. Treat forces as diagnostics, not reliable inputs for geometry
optimization or phonon generation; use a separately validated method such as QE.
See [Calculator interpretation](ASE_CALCULATOR.en.md).

## Settings and lifetime

- Fixed in the model: structure, potential bytes, electrons/states, grid, k mesh,
  XC and associated settings. Later edits to source files or Atoms do not mutate it.
- Per run: `SCFSettings`, executable, new directory, threads, timeout, initial guess
  and restart-output selection. Existing directories are not overwritten.
- SCF uses the solver's convergence flag; `iterations` is the solver update count,
  which can differ from the loop number at which convergence is recognized.

`ground-state.json` and `native/stdout.log` retain execution status and logs,
including failure information. Execution completion is distinct from convergence.

## Save and inspect without recomputing

`DFT.run` saves restart data by default. To inspect completed results without SCF:

```python
from salmonpy.dft import GroundStateResult

gs = GroundStateResult.open('SAVED_GS_DIRECTORY')
report = gs.write_scf_report('NEW_REVIEW_DIRECTORY')
print(report / 'residuals.csv')
print(report / 'residuals.png')  # Present when plotting succeeded.
```

Show the actual residual figure, final residual/threshold, conditions and paths.
If plotting fails or Matplotlib is absent, report the missing figure and retain
CSV; this does not authorize rerunning SCF. The user chooses reuse, continuation
with changed settings or termination.

Only after that review and confirmation of the next stage's parameters, use
`gs.band_initial_state(executable=engine)` for [bands](BANDS.en.md), or
`gs.tddft_initial_state(executable=engine, max_steps=..., threads=...)` for
[optical response](ASE.en.md#optical-response-from-saved-gs-after-human-review).
The returned initial state owns an independent snapshot. Crystal response uses
transverse velocity-gauge A/c driving by default. Closing the snapshot does not
delete the original GS or completed outputs.

## SCF nonconvergence and partial iteration

At terminal iteration-limit nonconvergence, `DFT.run` and `NativeGSSession.run`
warn and raise `SCFReviewRequired`. Saved output or the retained live state is
available as `exception.result`; `exception.report_directory` identifies residual
CSV, optional PNG and report.json. Failure to write a report does not discard
completed solver output or waive review.

```python
from salmonpy.errors import SCFReviewRequired

try:
    gs = model.run(engine, 'new-gs-output')
except SCFReviewRequired as review:
    gs = review.result
    print('Review SCF residuals:', review.report_directory)
    # End this stage. Do not start TDDFT or retry SCF here.
```

Only an explicit human decision to use an unconverged state justifies
`allow_unconverged=True` on the applicable later operation. Do not rerun SCF to
avoid this exception. Reading/reviewing saved results and preparing an explicit
warm start remain possible. Known unconverged GS also requires this decision for
`band_initial_state` and `tddft_initial_state`.

Intentional retained-state `run(..., steps=K)`/`continue_scf(steps=M)` pauses before
the total iteration cap are normal intermediate states, distinct from terminal
nonconvergence. Keep collective arguments consistent across the solver group.
These API conditions do not automatically enforce the research-agent rule to
review every new GS, including converged results.

## Warm start and preparation only

`model.run(engine, NEW_DIRECTORY, initial_guess=previous_gs)` reuses compatible
wavefunctions as an initial guess, restarting SCF rather than continuing its
mixing history. Cell, grid, k mesh, ordered species, electron/state counts, XC,
potential bytes/local channels and executable SHA must match; atomic positions
may change. The Python checks reject mismatches in these inputs and corrupt files before launch.
`DFT.run`, `prepare_dft`, and `runtime check-input` reject a complex checkpoint for a real-orbital GS before launch. For GS restarts that read wavefunctions, `runtime check-input --run-directory RUN_DIR` resolves relative paths from the solver working directory. The default is the current directory. The audit rejects restart paths that would be truncated by the native reader.
The original GS is not modified. Compare with fresh SCF for your system.

On a management node use `preparation.prepare_dft` to save inputs only. It never
continues automatically into execution. An explicit initial guess can stage its
three files with the same compatibility checks. See [preparation](PREPARATION.en.md).

## Omit restart arrays explicitly

For an energy/diagnostic-force-only calculation, pass `save_restart=False` to
`DFT.run`. The actual `restart_saved` value records whether the three restart
files exist. Bands, TDDFT initialization, warm start and GS archive export require
saved restart arrays. A solver that ignores this output choice produces a warning
and retains results; output selection is not an execution-failure verdict.

The `dft_si` example accepts `--no-restart` and `--max-iterations`. Inspect
`--help`, propose conditions and obtain confirmation first. A four-iteration
example is a connection check, not a converged GS.

## XC-specific routes

`DFT(..., xc='tbmbj', cval=None)` selects automatic c; a fixed c greater than
1e-10 can also be supplied, including through `dft_from_atoms` or a material
recipe. It is recorded and carried into warm-start checks and TDDFT input.
TB-mBJ is a model potential: energy/forces remain unvalidated diagnostic values,
with a warning rather than a forced stop. It is not an ASE optimization method.
The separate band runner does not support TB-mBJ. See `dft_tbmbj --help`.

`DFT(..., xc='hse06')` is used with a capable retained-GS session, full k mesh and
k-only MPI under the conditions in [retained GS](NATIVE_GS.en.md). That HSE input
disables preliminary PBE SCF and performs the requested HSE iterations. PBE0 and
screened parameters use [DFT configuration](DFT_CONFIG.en.md). Do not infer that
these model options enable the batch execution adapter.

## SOC and electronic temperature

`spin_orbit=True` requires fully relativistic NC-UPF for every element; scalar
potentials are not silently substituted. States count spinors and default to
twice the electron count when omitted. Specify positive temperature using either
`electronic_temperature_k=300` (K) or `electronic_temperature` (Hartree), not both.
Use a supporting retained-GS runtime for actual SOC SCF. This does not establish
SOC Calculator forces, bands or the combined `tddft_from_atoms` helper.
The [Ni example](NICKEL_SOC.en.md) describes its software-comparison scope;
it is not a material-convergence certificate.

## Mixing and magnetic convergence

`SCFSettings` exposes `mixing_method`, `mixing_rate`, `initial_wavefunction` and
`random_seed`, besides the iteration limit and tolerance. The default method is
Broyden with SALMON's coefficients (Broyden/Pulay 0.75, simple 0.5); explicit
coefficients override them.
Broyden uses `alpha_mb`, Pulay `beta_p`, simple methods `mixrate`; `simple_dm`
selects noncollinear density-matrix mixing. Downward adaptation is opt-in.

### Direct minimization of occupied orbitals

Select `SCFSettings(optimizer='direct_cg', tolerance=1e-6)` to run nonlinear
conjugate-gradient minimization for a fresh periodic PZ ground state on a CPU
with one MPI rank and all selected bands doubly occupied. Use `initial_density='pp'`
to start from pseudo-atomic densities when the pseudopotential supports them.
Leave density-mixing and initial SCF diagonalization settings unset.

The solver tests the RMS occupied-subspace orbital residual in Hartree against
`tolerance`, and checks for a total-energy change of at most 1e-8 Hartree.
`max_iterations` bounds the number of accepted steps. Results and reports use
the `orbital_rms` metric. The direct solver accepts nonmagnetic calculations
without SOC, explicit symmetry, electronic temperature, restart input, or timed
and interval checkpoints.

If residuals oscillate or stagnate, show the history and propose lower mixing
(e.g. 0.1) rather than only increasing iterations. Wait for approval of changed
settings. See [retained-state mixing](NATIVE_GS.en.md).

`SCFSettings.for_magnetic(max_iterations=4000)` explicitly selects tolerance
1e-5 and mixing 0.3, overridable with `tolerance=` and `mixing_rate=`; ordinary
`SCFSettings()` retains 1e-9 and SALMON's mixing coefficients.
SOC alone does not classify a system as magnetic. Inspect energy and moment as
well as residuals. The recorded Ni diagnostic used final zero-field mixing 0.15,
changes of 1e-5 Ha in energy and 1e-4 mu_B in moment components between
observations; that record depends on its input and sampling, is not a guide for
other materials and is not guaranteed physical accuracy. Agree criteria for the
target material with the user.
