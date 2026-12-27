# Grid and timestep diagnostics

For human-reviewed research, first run each GS separately, save it and its residual history, show the residual plot and stop for human review—even when converged or part of an approved series. Only then run response trials using the selected saved GS. The combined compute-GS evaluator cannot pause at this boundary and is not the research entry. Generic APIs remain available.

Use the grid → electronic timestep → k-sampling sequence. At the k stage, fix the chosen spatial grid and timestep, use the corresponding GS for each mesh, and keep excitation, propagation duration, analysis time window and spectral processing identical when overlaying the full current traces and spectra.

Nk adoption is strongly research-dependent. Beyond coarse screening, inspect the full current traces and spectra for the requested polarizations and supported components, relevant time/frequency range, peak positions, linewidths and weak structure. Keep windows, damping and normalization consistent. Do not infer sufficient Nk from a generic real-space grid rule, a scalar error or norm conservation. The human selects sufficient Nk and the scope/cost of further trials. For an approved finite full-series comparison, set `stop_when_converged=False` instead of ending evidence collection at the first numerical match. Do not add unapproved meshes.

## Prepare a new material and choose the trial sequence

1. Search [SALMON-inputs](https://github.com/SALMON-TDDFT/SALMON-inputs/tree/master/inputfiles) for the same material, then a justified similar material. Inspect input/README and record commit/path, XC, potentials, grid, k sampling, mixing and dt. These are starting conditions, not transferable convergence certificates. If no applicable example exists, test GS from scratch.
2. Obtain a structure from Materials Project or a supplied file, or build it with ASE. Verify phase, composition, cell, units and magnetic assumptions. Explicitly obtain compatible norm-conserving potentials from PseudoDojo or another documented source in the connected preparation environment; preserve XC, valence/semicore, relativity, version, rights and SHA256. Do not download during the compute job.
3. For the default periodic-material procedure, use even Nr and Nk in every scanned direction with SALMON's native shifted k sampling. Single-k vacuum directions require an explicit user-approved exception. Gamma-only software examples are not this convergence recipe.
4. Start near the smallest confirmed species cutoff radius divided by three; round Nr upward to even counts. Add **two points** per selected direction at each refinement and record actual L_i/Nr_i. Keep small even Nk fixed for grid/dt screening; compare k sampling separately using even meshes. Explicitly resolve MPI/grid multiples incompatible with +2 instead of silently changing the sequence.
5. Where applicable, screen a large supercell with a small crystal of the same material, preserving relevant chemistry/phase/PP/XC/SOC. Separately check target defects, surfaces, vacuum, magnetism, k sampling and observables. A bulk proxy does not certify the supercell or replace a molecule with an unrelated crystal.

For Nk convergence, first show the user the refinement directions, even-mesh series, fixed settings, observable, stopping guide and resources. Keep grid/dt, physical duration and excitation fixed, and obtain a matching independent GS/response for each mesh. Choose directions appropriate to the system, e.g. in-plane for a slab. Proceed when the compatible runtime, potentials, compute allocation and execution authorization are available. Otherwise prepare inputs/job instructions and identify what is missing. Present current/spectrum differences as plots for the user's final physical judgment. See the Nk comparison section below for the plan and execution interfaces.

**Plan selection**: `plan_grid_scan(..., refinement="count-increment", multiples=(2,2,2), refine_axes=(True,True,True))` constructs even counts with +2 refinements. Each selected direction stops once its actual spacing reaches `lower_spacing`; unselected counts remain fixed. Set these options in the external example's `grid_scan` object. `spacing-ratio` is a separate multiplicative-width policy. Material-specific GS/RT callbacks are still needed for execution; this is not an automatic end-to-end material calculation.


## Choose an entry point

For an AI workflow, retrieve `python -m salmonpy.manual --task convergence --lang en` before selecting a calculation.

- **Plan only**: `python -m salmonpy.examples.convergence_plan NEW_PLAN.json --input YOUR_CONFIG.json`. Replace the illustrative radius/hash with verified values. This never starts GS or time propagation.
- **Compare grids**: `run_current_grid_scan(plan, evaluate_grid)`. Supply a material-specific callback using a matching reviewed saved GS and independent timestep trials. This is not a universal real-material CLI.
- **Compare time steps**: `run_dt_scan(plan, state_factory)`, using independent supported A-driven states. The Si `salmonpy.examples.tddft_convergence` example below executes calculations. For research, select `gs_source.mode="saved"` with reviewed saved GS; `compute` runs GS and RT without a human-review pause. Check the compatible library, mpi4py and configured internal MPI decomposition, and run within a compute allocation.

Present current-comparison and electron-number plots. Norm preservation alone does not establish current convergence. K sampling remains a separate comparison.


`salmonpy.convergence` separates offline planning from execution. Python handles
inputs, trial dispatch and records. Finite-value checks, electron-number error
statistics and observable comparisons run in the bundled Fortran calculation routine. Import
and planning never compile, download or start a solver. An older Fortran/C library
without this ABI requires an explicit wheel update or calculation routine rebuild.

`plan_grid_scan(cell_angstrom, radii=..., material_id=...)` starts at the smallest
selected physical PP radius/3, with 0.1 angstrom as the default investigation limit.
It stops earlier once adjacent SCF-converged grids meet the declared tolerance. Finer limits
are allowed. Each species record requires radius_angstrom, an explicit definition
and pp_sha256. Inspect explicit UPF2 radius candidates with `salmonpy.pseudopotentials.cutoff_radius_candidates`; confirm and select the radius yourself. See [radius definitions](PSEUDOPOTENTIALS.en.md). Never substitute the radial table extent or mesh step. Existing ceiling-grid resolution reports
actual spacings and removes duplicate effective grids. Keep a small fixed k mesh.

Use `run_current_grid_scan(plan, evaluate)` for the primary grid decision.
For every grid, evaluate returns scf_converged and a dt_report from run_dt_scan.
Only a completed trial at norm_acceptable_dt_au is used. Compare adjacent grids
with the finer grid as reference. The default accepted error is **5% or less**:

    relative RMS = sqrt(sum((j_coarse-j_fine)**2)) / sqrt(sum(j_fine**2)) <=0.05

The sums cover common physical times and all three current components. This
relative L2/RMS metric avoids pointwise division at zero crossings. Different
dt values must have nested sample clocks; align by subsampling, never implicit
interpolation. A zero reference has no relative decision; only an explicit
positive absolute RMS tolerance enables an absolute-only decision.

Hold material, PP/XC, k mesh, excitation and physical duration fixed. A grid
without a norm-qualified dt is unresolved and excluded from comparison. SCF
nonconvergence warns and continues with provisional evidence. A confirmed
adjacent SCF-converged pair with error<=5% ends the scan before 0.1 angstrom if
possible. Set stop_when_converged=False for the full plan. No passing pair yields
None. K-point convergence is separate. Scalar energy comparison via run_grid_scan
remains supplementary; it is not the recommended current-based grid criterion.

```python
from salmonpy.convergence import run_current_grid_scan
# evaluate_grid uses the Fortran/C backend and returns
# {"scf_converged": bool, "dt_report": run_dt_scan_result}.
report = run_current_grid_scan(spatial, evaluate_grid, rtol=0.05, atol=0.0)
```

```python
from salmonpy.convergence import plan_dt_scan, run_dt_scan
plan = plan_dt_scan(material_id="silicon", duration_fs=3,
                    impulse=[1e-4,0,0], expected_electrons=8)
report = run_dt_scan(plan, lambda dt: initial.new_state(dt=dt),
                     atol=0.0, rtol=1e-5)
```

New explicitly built runtimes expose electron_number on process TDDFT states
and ordinary native/shared/heterogeneous-registry states. It is measured in Fortran
from occupied, k-weighted spin density and grid volume, not configured nelec.
run_dt_scan uses this property by default. A custom Fortran/C calculation implementation may instead
supply electron_number=callback. solver queries are collective: all internal MPI
ranks call in the same order. Queries are read-only, state-handle-specific and
measure restored density after restart. Supported configurations are crystalline
A-driven PZ/TB-mBJ/Libxc-PZ/PBE. This A/c scan does not declare HSE norm support. Isolated E-driven states do
expose measured electron_number, but require an E-driving/clock adapter rather
than passing them unchanged to run_dt_scan. Legacy runtimes still support ordinary calculations;
missing diagnostics fail explicitly rather than substituting an input count.
Updating the wheel alone does not update an existing solver binary.

```sh
python -m salmonpy.examples.tddft_convergence --write-input INPUT.json
python -m salmonpy.examples.tddft_convergence --input INPUT.json --prepare PLAN.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 mpiexec -n 2 python -m salmonpy.examples.tddft_convergence --input INPUT.json --run --build BUILD_JSON --output NEW_OUTPUT
```

The example retains GS in memory and explicitly disables GS restart output.
Each dt creates independent material state from the same GS. SCF nonconvergence
warns and continues with provisional evidence. This small low-k example does not
certify optical convergence. The solver's existing order-of-magnitude electron
count guard returns a recoverable numerical error in the recovery-capable API,
restoring the accepted state and ending only that trial. This is distinct from
exceeding the 1e-5 diagnostic target.

The grid and GS remain fixed. dt starts at 0.2 au and halves; the physical duration
is rounded up to a coarse step, then shared by every trial. The same weak jump
in A/c is applied at each endpoint; integrated E equals minus the impulse vector,
independent of dt. x/y/z and arbitrary vector polarizations are supported.

Primary accuracy evidence is the largest fractional electron loss. The default
relative target is **1/100000**. Gain and absolute errors are reported separately;
acceptance uses the maximum two-sided deviation. By default the initial measured
norm is the reference; expected_electrons instead checks against a known count.
Exceeding the target does not stop a trial. NaN/Inf, nonpositive norm or numerical
exceptions stop only that trial immediately; finer trials continue. Failed traces
are excluded from comparisons. Runtime/I/O failures and cleanup errors are distinct.
Invalid input/calculation implementation contracts propagate rather than masquerading as instability.

The report separates nonbreaking_dt_au from norm_acceptable_dt_au. These are
observations for the tested duration, not unconditional stability or physical
accuracy certificates. Optional current_atol/current_rtol compare adjacent finite
current traces at common physical times and report current_converged_dt_au.
These are independent diagnostic choices: a `current_converged_dt_au` candidate need not satisfy electron-number conservation. Inspect both `norm_within_tolerance` and current comparison on the corresponding trial rows. The 5% relative-RMS grid screen is not the optional dt comparison metric. Present failed trials, waveform comparisons and electron-number plots for human adoption rather than treating a selected value as a certificate.

Norm conservation alone cannot establish phase/current accuracy. No passing
criterion yields None. Check k-point convergence and production conditions separately.

Use `python -m salmonpy.examples.convergence_plan NEW_JSON` for a self-contained
offline planning example. Its explicit toy PP radius/hash are placeholders, not
validated silicon material data; it performs no electronic calculation.

The 5% relative-RMS current default is a grid-screening criterion, not a dielectric
or high-harmonic spectrum accuracy guarantee. Choose stricter `rtol`/`atol` and
check the target spectrum separately where required; the report records the
actual tolerances. The default numerical threshold is unchanged.


For coupled TDDFT/FDTD also compare currents, transferred work and six-face energy balance. See [the coupled timestep audit](COUPLED.en.md). Its explicit half-step interpolation is separate from the existing grid-scan API.


For coupled runs, use the time integral of J·E with the actual current supplied to FDTD as the primary absorption. See [the coupling guide](COUPLED.en.md) for the electronic dt=0.04 au, field dt=0.01/0.005/0.0025 au example and its scope. The difference between field work and electronic energy gain is a primary coupling-time-accuracy diagnostic. Physical charge current gives the same sign for both. Spatial, propagation and observation errors also contribute; refine electronic and optical steps separately over at least three levels and report observed orders together with electron-number loss.

## Plan and execute an Nk comparison

`plan_k_scan` records the even meshes, directions and fixed conditions presented to the user. It generates no k coordinates: use SALMON's native sampling in the actual calculation. Planning needs no solver or MPI.

```python
from salmonpy.convergence import plan_k_scan, run_current_k_scan
plan = plan_k_scan(
    [[2,2,2], [4,4,2], [6,6,2]], material_id="sample",
    directions=(True,True,False),
    fixed_settings={"grid": [16,16,16], "dt_au": 0.02,
                    "xc": "pz", "pp_sha256": confirmed_pp_hash},
)
# Execute only with the required environment and authorization:
# report = run_current_k_scan(plan, evaluate, rtol=user_current_tolerance, stop_when_converged=False)
```

`evaluate(trial)` returns `kmesh`, `fixed_settings`, `scf_converged` and a `run_dt_scan` `dt_report`. Report actual conditions, not unchecked copies of the plan. Adjacent comparisons require matching dt, impulse, duration and norm targets; a declared fixed `dt_au` is also checked. Unconverged SCF remains provisional; unresolved dt is excluded. Current tolerance is explicit and the existing Fortran routines perform comparisons. `selected_kmesh` is the coarser member of a numerically matching pair: a screening candidate, not an adopted Nk. A finite trace metric does not establish research-specific spectral convergence.

Use an explicit `single_k_axes=(False,False,True)` to keep a user-approved vacuum axis at one, outside refinement directions. Edit the external example's `k_scan` settings to choose meshes and fixed conditions. The planning example also writes the Nk plan without starting GS/RT. Material-specific execution callbacks and plots for final user assessment are still required.


**Implementation versus research procedure:** the generic `run_current_k_scan` API defaults to `stop_when_converged=True` and can stop at its first numerical match. This is a screening facility, not automatic scientific adoption of Nk. For an approved finite full-series research comparison, set the API option or example JSON `current_comparison.stop_when_converged` to false. The generic default and grid/dt criteria are unchanged. `write_convergence_report` also produces `current-spectra.png` (three-component linear/log overlays) and `current-spectra.npz` (complex spectra) for k reports. Set common `spectrum_window`, `spectrum_time_range_au` and `spectrum_frequency_range_au`; the external example maps these from `spectrum_options.window`, `time_range_au` and `frequency_range_au`, validated during preparation. Different time grids are not resampled. These are current signal spectra, not dielectric functions or conductivity; no per-curve peak normalization or background subtraction is applied.

## Connect the GS/TDDFT evaluator

For human-reviewed research, first run each GS separately, save it and its residual history, show the residual plot and stop for human review—even when converged or part of an approved series. Only then run response trials using the selected saved GS. The combined compute-GS evaluator cannot pause at this boundary and is not the research entry. Generic APIs remain available.

`gs_response_evaluator(session, calculation, dt_plan, ...)` constructs a comparison callback from an already open GS session and a DFT configuration. Construction starts no calculation. When `run_current_grid_scan` or `run_current_k_scan` calls it, with gs_source it opens the reviewed saved GS and computes independent TDDFT states for each dt without SCF. Existing Fortran routines perform propagation and current comparisons.

```python
from salmonpy.convergence import (
    gs_response_evaluator, plan_dt_scan, run_current_k_scan,
)
# saved_source is the reviewed saved-GS factory described below.
# session is already open through a compatible NativeGSBackend;
# calculation is the DFT input, k_plan the user-reviewed same-material plan.
dt_plan = plan_dt_scan(material_id="sample", duration_fs=3,
                       initial_dt=0.02, levels=1,
                       expected_electrons=calculation.electrons)
evaluate = gs_response_evaluator(
    session, calculation, dt_plan, gs_source=saved_source,
)
# Response only: run after human review of the saved GS and trial parameters.
# report = run_current_k_scan(k_plan, evaluate, rtol=chosen_current_tolerance)
```

Only the trial grid or k mesh is replaced; the original configuration is preserved. Created states/models/GS are closed after the trial, including errors after GS creation; the caller's session stays open. Nk comparisons use a single fixed dt; grid comparisons may use multiple dt levels. Continue from unconverged SCF only with explicit authorized provisional use via `allow_unconverged=True`; the report stays provisional.

Supported `fixed_settings` keys are `grid`, `kmesh`, `xc`, `pp_sha256`, `dt_au`, `duration_au` and `impulse_A_over_c`. A single potential uses one hash string; multiple potentials use a list in DFT order. Mismatched or unverified keys are reported before GS starts. Custom conditions/observations can use a custom evaluator.

Without gs_source, the generic API recomputes GS per trial and immediately runs response; this combined mode is not the human-reviewed research route. It does not silently discover or convert saved GS. Reuse compatible saved GS through a custom evaluator using the existing loaders. This does not add new HSE/SOC/molecular capabilities; the chosen GS-to-TDDFT implementation's restrictions still apply.

## Present comparison figures

```python
from salmonpy.convergence import write_convergence_report
# report comes from run_dt_scan, run_current_grid_scan or run_current_k_scan.
# Under MPI, call only on the reporting rank.
output = write_convergence_report(report, "NEW_FIGURE_DIRECTORY")
```

The writer saves three-component current overlays (`currents.png`), stored adjacent-trial errors (`current-errors.png`) and measured electron-number histories (`electron-number.png`). `report.json` preserves the original evidence, `trials.csv` lists trial settings/status/errors, and `summary.json` records plotting status and unknown values. Unmeasured or zero-reference relative errors remain null; broken trials never become zero-error points. Figures display stored statistics without rerunning a calculation or recomputing acceptance.
For k reports, the same saved currents also produce linear/log spectrum overlays and complex arrays with recorded common time/window/angular-frequency settings. Incompatible time grids or insufficient data remain explicit plotting gaps, without resampling or zero-valued replacement curves.


Matplotlib is needed only when drawing. Missing plotting dependencies or plotting failures warn while retaining JSON/CSV evidence. Existing output directories are not overwritten. Present figures together with conditions, provisional results and the requested observable; the user makes the final physical judgment.


## JSON-configured calculation example

`tddft_convergence` supports `mode="dt"`, `"grid"` or `"k"`. Export and edit its JSON before running. Geometry (cell in Bohr), potentials/hash, Nr/Nk, XC, SCF mixing/tolerance, MPI decomposition, impulse, duration, dt levels and comparison tolerances are external settings. Local PP paths are relative to the input JSON; `example_file` explicitly selects bundled Si data. No downloads or compilation occur.

`--prepare` writes a new plan file without importing MPI/calculation libraries or starting GS/RT. Only `--run --build ... --output ...` executes, using the declared five-factor MPI decomposition; choose thread environment settings appropriate to the job. The shown two-rank command matches the default JSON only. Run after review in the compute allocation, never automatically after preparation.

The Si template uses even 12³ Nr, 2³ Nk and a short 0.2 fs trace for connection testing, not physical convergence. Grid mode requires user-confirmed radius records; KY Si has no inferred radius. Nk mode fixes `dt_scan.initial_dt` and uses one dt trial; `levels` applies to dt/grid scans. Compute mode obtains an in-memory GS per grid/mesh; saved mode reads the explicitly mapped GS. No wavefunction, density or GS restart archives are collected by this example. Supported XC/MPI combinations remain those of the selected GS/TDDFT library.

The reporting rank writes figures and original evidence under NEW_OUTPUT/report. A plot failure is separate from calculation failure. Inspect all failed/provisional/unresolved trials rather than inferring success from file existence.

The optional dt current decision uses pointwise atol + rtol * abs(reference). This differs from the plotted peak-normalized maximum difference and may be strict near zero crossings. Inspect CSV decisions and the need for an absolute tolerance rather than adopting a dt from a small plotted statistic. Grid/Nk comparisons use their separate relative RMS criterion.

## Measured execution time and memory

Each dt trial's `resources.elapsed_seconds` includes state preparation, propagation, observations, comparisons and cleanup. The GS evaluator also reports `gs_elapsed_seconds` and total time through GS cleanup. `process_peak_rss_bytes` is the **process lifetime high-water RSS**, not trial-only incremental memory, current RSS or simultaneous job-wide peak; children are excluded. Unavailable probes produce null plus a reason, not zero memory or a failed numerical trial.

The example gathers rank-local records once at the end into `resources_by_rank`, never at every timestep. `resource_environment` records OS, library SHA, electron/state counts, decomposition and thread settings. Do not label the sum of per-rank peaks as a measured simultaneous job peak. Only the reporting rank saves figures/JSON/CSV.

These are anchors for planning under matching conditions. Other grids, meshes, XC or machines require explicit extrapolation or an unknown value; measurements do not transfer automatically. Recording these observations does not implement a predictive resource model or budget enforcement.

## Explicitly reuse a saved or retained GS

Pass a context-manager factory as `gs_source` to `gs_response_evaluator`. The evaluator then invokes no SCF and never silently falls back to SCF for a missing or incompatible source. The user chooses which saved state is appropriate.

```python
from contextlib import contextmanager, nullcontext
from salmonpy.convergence import gs_response_evaluator

# Borrow a retained GS without closing its owner:
evaluate = gs_response_evaluator(
    session, calculation, dt_plan,
    gs_source=lambda trial, expected: nullcontext(existing_gs),
)

@contextmanager
def saved_source(trial, expected):
    key = (tuple(expected.grid), tuple(expected.kmesh))
    directory = saved_directories[key]  # Missing entry is an error, not an SCF fallback.
    gs = session.load(directory, input_file="gs.inp", material_id=trial["material_id"])
    try:
        yield gs
    finally:
        gs.close()

# evaluate = gs_response_evaluator(session, calculation, dt_plan, gs_source=saved_source)
```

Existing `session.load` restrictions apply. Identity checks precede independent RT state creation: material ID, grid/mesh, cell/positions, XC, electrons/states and PP. A GS with a model uses that model; an imported GS uses captured input declarations and asset hashes, requiring f90nml. Electronic-temperature and symmetry declarations are included. Matching input is not proof of physical provenance for unlabelled binary records.

Different unit representations/assets or incomplete declarations that cannot establish identity here require an explicit custom evaluator, not implicit interpolation/conversion. Review unknown/unconverged GS before setting `allow_unconverged=True`; results stay provisional. Verification errors are agreed within the source GS communicator before collective state queries. Custom source factories remain responsible for their own collective admission and lifetime handling.

Resources record `evaluator_started_scf=False`, source preparation time, and null rather than zero SCF time. The CLI also selects compute/saved through gs_source.mode; it never discovers checkpoints automatically.

For ordinary DFT output, select its existing gs.inp via input_file="gs.inp"; do not write a new RT input into the original folder. Select the actual directory containing GS records/input/PP, rather than a symlink-only reference layout. In the real 16³, Nk=2³ Si check, two independent loads with session.run explicitly forbidden produced identical currents/norms/decisions. Original file SHA256 values remained unchanged; no new GS archives or wavefunction copies were created.

## Select saved GS in JSON

For this research workflow, use saved records after separate GS execution and residual-plot review. The generic `compute` mode performs GS and response together and must not be used to bypass that review:

```json
"gs_source": {
  "mode": "saved",
  "entries": [
    {
      "grid": [16, 16, 16],
      "kmesh": [2, 2, 2],
      "directory": "PATH_TO_ACTUAL_GS_DIRECTORY",
      "input_file": "gs.inp"
    }
  ]
}
```

Relative directories resolve against the input JSON. Declare a source for each grid/mesh; duplicate keys are rejected. Cell/positions/PP/XC and other identity checks occur on execution.

`--prepare` records the mapping and `missing_trial_sources` without opening GS data; `saved_data_opened` and `compatibility_checked` stay false. If no planned trial has a source, `--run` reports missing input before starting MPI. Partial coverage can proceed: a needed undeclared trial remains a runtime_failure, never a zero-error point, and comparisons do not bridge it. Missing future candidates alone do not block an earlier converged pair.

Missing/incompatible saved sources never trigger automatic SCF. Missing files or unverifiable declarations inside a selected directory follow the existing loader's input-error contract. The user chooses compute if recomputation is intended. Review unknown convergence before explicitly authorizing provisional use with allow_unconverged=true.

In the Si connection check, CLI and Python source routes produced identical currents, electron numbers and decisions without SCF or source-byte modification. This verifies the connection, not physical convergence.

## Plan admission and the meaning of diagnostics

Create grid/dt/Nk plans with `plan_grid_scan`, `plan_dt_scan` and `plan_k_scan`, or use the documented external-JSON preparation entry. Planning starts no calculation. Execution rejects a different plan schema before creating states or calling the evaluator. These entry points are not general validators of every nested field in a hand-edited dictionary carrying the correct schema name. Regenerate and inspect the plan after changing settings.

K-mesh comparisons check the evaluator's reported mesh, fixed settings, material, selected dt and current sample duration. This establishes consistency of declarations and comparison data. The evaluator/state factory implementation and saved evidence must also establish that the requested GS, waveform and time origin were actually used. Changing a comparison threshold does not prove physical convergence.

Exceeding the electron-number guide records a diagnostic rather than terminating a finite trial. Numerical breakdown stops that trial with its cause retained, separately from resource-measurement or cleanup failure. Keep unresolved/provisional/unconverged outcomes distinct from zero error, and present conditions and comparison plots to the user.
