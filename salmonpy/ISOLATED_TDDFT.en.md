# Isolated TDDFT: E input and named dipoles

TB-mBJ is prohibited for isolated atomic and molecular GS and TDDFT calculations, with automatic or fixed coefficients.

See [choosing excitation and radiation methods](DIPOLE_RADIATION.en.md). Spatial E/H driving and a dipole source for far-field observation are separate choices.

PZ, fixed ions, unpolarized scalar pseudopotentials and middlepoint propagation. Choose a separate molecular process or caller-owned molecular MPI ranks. Crystalline TDDFT/SBE remain A-driven. The response is a charge dipole, not a current density. Grid, dt and electronic-box convergence remain the user's responsibility.

## Observations and sources returned to FDTD

| Quantity | Meaning and units | Coupling use |
|---|---|---|
| `observables.dipole` | Total electronic plus ionic charge dipole, e·bohr | Use laboratory axes with `DipoleMap`; it is not current density and needs no charge-sign reversal |
| `observables.electronic_change` | Electronic charge-dipole change from the initial state, e·bohr | Fixed ionic terms cancel in differences; distinguish it from total dipole or density |
| `charge_density()` | Signed electronic charge density, e/bohr³ | Electrons are negative; fixed ions are excluded and cancel from differences used for polarization current |
| `orbital_magnetic_response()` | Spinless orbital magnetization distribution `M=-δ<E>/δH`, Gaussian atomic units | H=B in vacuum; it contains neither electric polarization current nor spin magnetization |

Dipole, density and orbital magnetization are observations of an accepted electronic step. Match a returned `step_index` to that electronic step and retain atomic-unit `time`. Do not identify these with an input-field midpoint or an FDTD half-step index.

`DipoleMap` divides charge dipoles by physical FDTD cell volumes to form polarization density P (e/bohr²), then differences endpoints to form interval-average current. Do not divide by the electronic-box volume. `GridFieldSeries.charge_current` supplies **electric polarization current** from signed density differences. When adding orbital response separately, add `c curl M` exactly once. `MolecularFieldTransfer.source_current()` already includes that magnetic current; do not add it again. Dipole approximation and spatial-distribution transfer use different sources and self-field treatments; see [choosing a connection](DIPOLE_RADIATION.en.md) and [spatial coupling](COUPLED.en.md).

## Near-field coordinates and E/H sample times

In `GridFieldSeries`, `center` is the path-integration center in TDDFT coordinates and `molecule_position` is the same point in FDTD coordinates. A TDDFT point r maps to `molecule_position + r - center`. This does not move/rotate the molecule or change atomic coordinates. `origin` gives the component-grid origins, separately from those two centers. Cover the entire integration path; no out-of-grid extrapolation is performed.

E/H supplied directly to `GridFieldSeries` share sample times. For raw Yee half-step H, supply left/right H and actual timestamps to `from_yee_arrays`/`from_yee_samples`; they require symmetric brackets about E times before averaging. Do not average an already time-centered H again. `from_yee_samples` also requires the same spatial positions as E: temporal averaging does not remove spatial staggering. Supply component-specific origins explicitly to `from_yee_arrays` for staggered arrays.

From a complete stored history, `window(step_index=n, dt=...)` prepares field frames n and n+1 for electronic update n−1→n. The current middlepoint propagation uses frame n; n+1 is prepared for the next update. Record both step indices rather than identifying a field-frame number with an electronic observation time.

## Choose a calculation

- **Excite a molecule with an FDTD near field**: start with [one-way excitation](#one-way-grid), the recommended entry point. Choose a single launch or a saved field history; molecular current is not returned to FDTD.
- **Excite a molecule with a uniform electric field**: use “Calculation program and initial state” below.
- The later bidirectional/self-vacuum sections describe a separate validation route and are not needed for one-way excitation.

<a id="one-way-grid"></a>
## One-way spatial FDTD E/H excitation

Use `python -m salmonpy.examples.molecular_grid_response WORKER VALIDATION BUNDLE input.inp FIELDS.npz NEW_OUTPUT`. This reads a saved FDTD history and evolves only the molecule. It does not start FDTD, return molecular current, subtract a self-vacuum reference or calculate radiation. Molecular back-action on the illuminating structure is neglected.

Prepare the existing GS bundle with matching `salmonpy-near-eh.dat` grid geometry and a worker validation record declaring `grid_eh` and `grid_stream`. FIELDS.npz contains `origin`, `spacing`, `times`, `E`, `H`, `molecule_position`, `center` and optional `time_origin`. E/H shape is `[frames,z,y,x,3]`; distinct Yee-component origins are preserved. Supply time-centered H from the FDTD component-field reader, not uncentered half-step H. Atomic units and vacuum at the molecule apply.

Frames are numbered 0..N+1 at constant dt. Molecular step n-1 -> n transfers frames n,n+1 (using n only). `history.window(step_index=n,dt=dt)` constructs that pair without fitting, spatial averaging or temporal interpolation. The Fortran worker performs spatial interpolation and the molecular path-integral coupling. Source `time_origin` is recorded as provenance; it does not recreate earlier molecular excitation.

Use `--stop-after 2 --direct-checkpoint NEW_CHECKPOINT`, then run the same command with a new output directory and `--resume-direct NEW_CHECKPOINT`. Restore requires the same full history, prepared geometry, dt, capacity and runtime. The saved state retains its staged fields; resumption starts at the next molecular step without replay. Inspect `restore_statistics` and `final_statistics` in the output metadata. Outputs include molecular step numbers, dipole, electronic change, electron number and, when available at every frame, internal energy. Availability is recorded. No auxiliary uniform-E archive is required.

### Half-steps and update numbers

This molecular entry requires `middlepoint`, not two ETRS propagations of dt/2. Molecular update n-1 -> n uses FDTD E(n) and H centered at that same field step. Frame n+1 is prefetched in the two-frame packet but is not used by the current update. Averaging frames n and n+1 would advance the drive by another half-step.

Use integer k = field time / (dt/2) to compare the clocks:

| Quantity | Half-step number k |
|---|---:|
| Old psi(n-1), old A, previous J, old raw H | 2n-1 |
| FDTD E(n), H(n) supplied to the molecule | 2n |
| New psi(n), new A, new J, new raw H | 2n+1 |
| Next prefetched FDTD E/H frame | 2n+2 |

A/J are shown for comparison with crystal A-to-J coupling. The molecular one-way entry returns no current to FDTD.

The raw H brackets are averaged to obtain molecular H(n). `component_fields()` returns this centered H; `sample_magnetic_field()` returns raw half-step H and is a different entry.

Electronic local time n*dt corresponds to field time (n+1/2)*dt. Initial psi(0) has k=1: the supplied GS is assigned that start time, without simulating field 0 -> field 1/2 first.

On the electronic local clock, step n has `electronic_local_half_step=2*n`. The same state has `electronic_field_half_step=2*n+1` on the FDTD clock. The AI catalog key `electronic_step_n_field_tick` names the latter, not the electronic local tick.

Output `time` is the electronic local clock. Use `electronic_field_time` to plot together with E/H, and `electronic_field_half_step` for exact integer comparisons. Do not silently reuse one time array for E and electronic response in spectral analysis. The MPI controller exposes the same numbering in `controller.clock`. At molecular 48/FDTD49, electronic k=97 while E has k=98; direct restart preserves this relation with zero restoration updates.

For a uniform E packet passed to `step_fields()`, use the midpoint of the next electronic interval: `state.time + state.dt/2`. The unlabeled `step(E)` consumes that midpoint value. Packet time is on the electronic local clock; do not insert the FDTD-clock timestamp unchanged. Unequal-dt interpolation/subcycling is not automatic.

### Use MPI inside the molecule

Python partitions field and molecular ranks, then supplies the molecular communicator to Fortran for orbital and spatial parallelism. Use a calculation library containing the molecular MPI entry, its build.json and an existing C2H2 bundle. This differs from the executable-plus-worker-validation interface. Obtain a matching library or explicitly build it using [runtime preparation](RUNTIME.en.md); import never builds it.

These commands start calculations: run within allocated compute resources, not as management-node input checks.

```sh
OMP_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.molecular_fdtd_mpi_response BUILD_RECORD EXISTING_C2H2_BUNDLE run-mpi --field-ranks 2 --molecule-ranks 2 --steps 96 --ld
```

Total MPI ranks equal field-ranks + molecule-ranks: four processes above, with no child process or nested launcher. Both groups advance in one job. Spatial component E/H drives the molecule; no molecular current or own-vacuum field is returned. Validated scope is the fixed LD/C2H2 geometry with one or two orbital-parallel molecular ranks, two spatial ranks along each of x/y/z, four spatial ranks in x/z, and one thread per rank. Mixed layouts with two orbital divisions and two/four spatial divisions are also verified. Multiple nodes, larger rank counts and other calculation conditions require additional validation.

Choose a shared output/work directory accessible to both groups. The field root writes each E/H input, the molecular root reads it once and broadcasts only within its group. There are no application-wide per-step gathers. The library and mpi4py must use the same MPI implementation. Molecular ranks are dedicated while running; do not concurrently perform another calculation or relative-path file work in those processes.

```sh
OMP_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.molecular_fdtd_mpi_response BUILD_RECORD EXISTING_C2H2_BUNDLE run-mpi-first --field-ranks 2 --molecule-ranks 2 --steps 96 --ld --stop-after 48
OMP_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.molecular_fdtd_mpi_response BUILD_RECORD EXISTING_C2H2_BUNDLE run-mpi-resumed --field-ranks 2 --molecule-ranks 2 --steps 96 --ld --resume run-mpi-first/checkpoint
```

This directly saves field/LD/molecule at molecular step 48 / field step 49. Keep capacity 96, inputs, binary, dt and thread settings for restart. Electronic payloads are rank-distinct. Input/binary/layout and file consistency are checked before loading. No elapsed evolution is replayed. The molecular orbital/spatial layout may change; retain the field decomposition.

Read response/arrays.npz and metadata in response/manifest.json. Molecular arrays use molecular_step; E/H uses field_step. Molecular n-1 -> n transfers field n,n+1 (using n only), so there is one additional field frame. Resumed histories already include the saved prefix; do not concatenate the previous job again. Check zero updates in restore_statistics and new updates in worker_statistics. Equal histories and ordinary streams were verified for this configuration, not physical optical convergence.

Use `--molecule-grid NX NY NZ` to choose the molecular spatial decomposition. The default `1 1 1` keeps orbital decomposition. Its product must divide `--molecule-ranks`; the remaining factor divides orbitals. This changes neither the molecular grid size nor the FDTD decomposition.

```sh
# Two field ranks plus two molecular spatial ranks along z.
OMP_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.molecular_fdtd_mpi_response BUILD_RECORD EXISTING_C2H2_BUNDLE run-space --field-ranks 2 --molecule-ranks 2 --molecule-grid 1 1 2 --steps 96 --ld
# Two field ranks plus four molecular spatial ranks in x/z.
OMP_NUM_THREADS=1 mpiexec -n 6 python -m salmonpy.examples.molecular_fdtd_mpi_response BUILD_RECORD EXISTING_C2H2_BUNDLE run-space4 --field-ranks 2 --molecule-ranks 4 --molecule-grid 2 1 2 --steps 96 --ld
```

For same-layout spatial restart, retain the same grid/rank arguments in both launches. Add `--stop-after 48` to the first launch, then use a fresh output directory and `--resume SAVED_OUTPUT/checkpoint`. Keep `--steps 96` in both. Spatial runs differ from an independent one-rank control by less than 4e-13 in the observations. Direct restart with two z ranks or four x/z ranks matches all continuous histories and four ordinary streams bit-exactly, with zero restoration updates. These are connection/restart checks, not physical-convergence evidence.

The same entry supports mixed orbital/spatial decomposition. With four molecular ranks, `--molecule-grid 1 1 2` gives two spatial times two orbital divisions. With eight molecular ranks, `--molecule-grid 2 1 2` gives four spatial times two orbital divisions. Including two field ranks, total MPI counts are six and ten respectively.

```sh
# Two field ranks + molecule with orbital2 x spatial2: six ranks total.
OMP_NUM_THREADS=1 mpiexec -n 6 python -m salmonpy.examples.molecular_fdtd_mpi_response BUILD_RECORD EXISTING_C2H2_BUNDLE run-mixed --field-ranks 2 --molecule-ranks 4 --molecule-grid 1 1 2 --steps 96 --ld --stop-after 48
OMP_NUM_THREADS=1 mpiexec -n 6 python -m salmonpy.examples.molecular_fdtd_mpi_response BUILD_RECORD EXISTING_C2H2_BUNDLE run-mixed-resumed --field-ranks 2 --molecule-ranks 4 --molecule-grid 1 1 2 --steps 96 --ld --resume run-mixed/checkpoint
```

Both mixed layouts ran96steps against the independent one-rank control for the same fixed C2H2 case. Dipole/electron-number differences are below 4e-13; FDTD E/H are exact. Direct restart from molecular 48/field 49 reproduces all continuous histories and four ordinary streams bit-exactly for both layouts, with zero restoration updates. Scope: one Mac, CPU PZ, fixed ions, spinless, one thread per rank. For a changed molecular layout, follow the procedure below.

To restart with a changed molecular layout, select the new molecular rank count and `--molecule-grid` in the resume command. This example saves one molecular rank and resumes with orbital 2 x spatial 2 (four molecular ranks); FDTD remains on two ranks:

```sh
OMP_NUM_THREADS=1 mpiexec -n 3 python -m salmonpy.examples.molecular_fdtd_mpi_response BUILD_RECORD EXISTING_C2H2_BUNDLE run-layout-first --field-ranks 2 --molecule-ranks 1 --steps 96 --ld --stop-after 48
OMP_NUM_THREADS=1 mpiexec -n 6 python -m salmonpy.examples.molecular_fdtd_mpi_response BUILD_RECORD EXISTING_C2H2_BUNDLE run-layout-resumed --field-ranks 2 --molecule-ranks 4 --molecule-grid 1 1 2 --steps 96 --ld --resume run-layout-first/checkpoint
```

Fortran copies saved wavefunctions, density and potential histories into the new owning regions. No SCF or elapsed time step is recomputed. New workers still initialize from the existing GS and prepare their calculation resources. Immediately after restoration, restore_statistics reports molecular 48/updates0. Changing MPI reduction order introduces roundoff; compare changed layouts with tolerances. Inputs, library, dt and capacity must remain the same.

The fixed C2H2 validation covers one molecular rank <-> four ranks with orbital 2 x spatial 2, and a same-count change from orbital 2 x spatial 2 to orbital 1 x spatial 4. Over 96steps, differences from continuous execution are below 1.3e-13 e bohr in dipole and 3.7e-13 in electron number. FDTD E/H and its two output files are exact; molecular ordinary streams match within tolerances. Same-layout restart remains bit-exact in all arrays and four ordinary files. Every changed-layout restoration adds zero updates. Scope: CPU PZ, fixed ions, spinless; multiple nodes and other physical settings require separate verification.

For component use, all molecular ranks call run_molecular_mpi(..., decomposition=(1, N_ob, NX, NY, NZ)); the field root drives MolecularMPIController. The former remains inside Fortran for the molecular lifetime, ending when the controller closes. N_ob is the orbital division count; molecular ranks equal N_ob*NX*NY*NZ. Supply the same decomposition to MolecularMPIController. Communicators and work directories remain caller-owned, and caller MPI survives return. This entry supports one lifetime per process. Controller save_direct_checkpoint()/restore_direct_checkpoint() directly save/load numerical state, including into a fresh molecular group with a different layout. It does not promise general recovery from process/MPI/deep numerical failure or whole-application rollback after a partly failed restore. End the job on such a failure and restart from a saved state. The controller exposes charge_density()/orbital_magnetic_response() without propagation. These readouts use SALMON's existing orbital/spatial parallel solver. Density is already summed across orbitals and must not be summed again; local density blocks are collected once from a representative spatial group. Nonlocal overlaps are summed within the spatial group before evaluating local magnetic derivatives, whose contributions are then reduced to the molecular root. Only the root writes results. Exports have been checked with one/two orbital ranks, two spatial ranks along each x/y/z axis, and orbital 2 × spatial 2 on four ranks. Unpartitioned results match the unchanged control. Libraries predating this support explicitly reject the requests. Failed requests or mismatched steps never read stale files. An I/O failure does not advance the electronic state; fix the output destination and repeat the query. Use the dedicated [coupling entry](COUPLED.en.md#molecular-mpi-feedback-and-combined-direct-restart) for molecular MPI feedback and protected combined restart. Standalone restore_direct_checkpoint() is distinct from combined restoration into an independent candidate group.

### Advance FDTD and the molecule in one launch

The same Python program can advance FDTD and molecular TDDFT in sequence; it need not write a field archive and start a separate response job. One-way means molecular current is not returned to FDTD.

```sh
OMP_NUM_THREADS=1 mpiexec -n 3 python -m salmonpy.examples.molecular_fdtd_response FIELD_BUILD WORKER VALIDATION EXISTING_C2H2_BUNDLE run-live --field-ranks 2 --steps 96 --ld
```

FIELD_BUILD is the FDTD shared-library build.json; WORKER and VALIDATION identify the molecular executable and its evidence. EXISTING_C2H2_BUNDLE supplies existing GS restart data, C/H potentials and input.inp. The example prepares the molecular input for the actual field patch, so no FIELDS.npz or `.dat` preparation is required. It does not run SCF, build or download anything.

This is a fixed connection example: a 40³ FDTD grid with 2 bohr spacing, an optional synthetic LD box, off-grid C2H2 position, 24³ field patch and dt = 0.003 au. The command is not an arbitrary nanostructure configuration interface. Use 1 or 2 field ranks plus one coordination rank. The three-rank command also starts one separate molecular worker process, requiring CPU resources for four processes in total. For `--field-ranks 1` use two MPI ranks. Spatially resolved component E/H enters the Fortran interpolation/path coupling; no own-vacuum FDTD is started.

```sh
OMP_NUM_THREADS=1 mpiexec -n 3 python -m salmonpy.examples.molecular_fdtd_response FIELD_BUILD WORKER VALIDATION EXISTING_C2H2_BUNDLE run-first --field-ranks 2 --steps 96 --ld --stop-after 48
OMP_NUM_THREADS=1 mpiexec -n 3 python -m salmonpy.examples.molecular_fdtd_response FIELD_BUILD WORKER VALIDATION EXISTING_C2H2_BUNDLE run-resumed --field-ranks 2 --steps 96 --ld --resume run-first/checkpoint
```

This saves field/LD/molecule at molecular step 48 / FDTD step 49 and exits. Resume with the same rank layout, inputs and capacity. `--save-step 48` instead saves and continues. This example creates one checkpoint directory per invocation, named `checkpoint` inside the output directory.

`summary.json` reports actual molecular/field indices, update counts, feedback and self-reference flags. In `history.npz`, observations[k] contains nine worker values at molecular step k: three electronic dipole changes, three total charge-dipole components, electron number, internal energy, energy-availability flag. total[j] is E/H at FDTD step j+1, explicitly labeled by field_step[j]. Step 0 is `EH` in `field-step-0.npz`. Resumed histories already include the saved prefix; do not concatenate the previous run again. Ordinary molecular streams are saved in molecule-streams. This fixture does not guarantee large-scale I/O efficiency or general MPI-failure recovery.

The following route is for an already-computed field history, when only the molecular response needs to be run.

### Prepare both inputs from the same field data

`molecule-input` is a prepared directory containing existing GS restart data, pseudopotentials and isolated RT input `rt.inp`. No GS is computed here. Replace `salmon` and `validation.json` with your validated executable and its record. Save the FDTD fields to `FIELDS.npz` with the following layout.

| Item | Shape and meaning |
|---|---|
| `E`, `H` | `[N+2,nz,ny,nx,3]`, atomic units, fixed grid geometry at every frame |
| `times` | `[N+2]`, atomic time, starting at 0 with constant dt; N>=1 is the number of molecular steps |
| `origin` | `[3]` for collocated fields or `[2,3,3]`=`[E/H,component,axis]` for Yee fields, bohr |
| `spacing` | `[3]`, Cartesian grid spacing, bohr |
| `molecule_position` | `[3]`, integration center in FDTD coordinates, bohr; need not coincide with a grid point |
| `center` | `[3]`, the same integration center in TDDFT coordinates, bohr |
| `time_origin` | Optional scalar, original source starting time in atomic units; not the restart step number |

For `field.component_fields(indices)`, the result is `[2,points,3]`. Order rectangular-patch indices by z,y,x with x fastest, then reshape to `[2,nz,ny,nx,3]`. Stack accepted-step samples and separate E/H. Record the component origins from `field.component_field_geometry()` plus the patch starting index times spacing. This reader already centers H at the integer field step. Do not replace distinct component origins with a single collocated origin. Read only accepted FDTD steps.

Run this preparation once to create the initialization file from the **same FIELDS.npz used for evolution**. It starts no solver. The `.dat` file is never overwritten; use a new preparation directory if it already exists.

```python
from pathlib import Path
import numpy as np
from salmonpy.near_field import GridFieldSeries

with np.load("FIELDS.npz", allow_pickle=False) as data:
    names = ("origin", "spacing", "times", "E", "H", "molecule_position", "center")
    history = GridFieldSeries(
        **{name: data[name] for name in names},
        time_origin=float(data["time_origin"]) if "time_origin" in data else 0.)
history.write(Path("molecule-input") / "salmonpy-near-eh.dat")
```

`prepare_grid_field.py` is a separate preparation example for samples with explicit point coordinates. Its input NPZ layout differs from the grid archive above; do not pass that NPZ directly to this response example. The code above supplies the two matching inputs.

### Run, save and resume

For a history supporting at least two molecular steps, use new output/checkpoint directory names. Both invocations use the same complete field history and initial bundle.

```sh
python -m salmonpy.examples.molecular_grid_response salmon validation.json molecule-input rt.inp FIELDS.npz result-1 --stop-after 2 --direct-checkpoint checkpoint-2
python -m salmonpy.examples.molecular_grid_response salmon validation.json molecule-input rt.inp FIELDS.npz result-2 --resume-direct checkpoint-2
```

For uninterrupted evolution, omit `--stop-after` and `--direct-checkpoint` and choose a different output directory. These commands start the molecule only, not an MPI FDTD calculation. This saved-field route uses PZ, fixed ions, unpolarized scalar pseudopotentials and one CPU rank.

### Read and join output segments

Each output directory contains numerical arrays in `arrays.npz` and run conditions/counters in `manifest.json` under `metadata`. The first resumed frame is the saved endpoint. Verify that endpoint matches, omit exactly one copy, then concatenate once at the end.

```python
import json
from pathlib import Path
import numpy as np

metadata = json.loads(Path("result-2/manifest.json").read_text())["metadata"]
print(metadata["restore_statistics"], metadata["final_statistics"])
with np.load("result-1/arrays.npz", allow_pickle=False) as first, \
        np.load("result-2/arrays.npz", allow_pickle=False) as second:
    for name in ("molecular_step", "time", "dipole", "electronic_change", "electron_number"):
        np.testing.assert_array_equal(first[name][-1], second[name][0])
    combined = {
        name: np.concatenate((first[name], second[name][1:]), axis=0)
        for name in ("molecular_step", "time", "dipole", "electronic_change", "electron_number")
    }
```

`restore_statistics["updates"]` counts new evolution calls immediately after restore (normally 0); `final_statistics["updates"]` counts updates in the receiving process. `internal_energy` exists only when every output frame in a segment provides it. Join it only if both segments provide it; never replace unavailable values with zero. Check `metadata["internal_energy_available"]`.

## Calculation program and initial state

```python
from salmonpy.isolated_tddft import load_isolated_runtime, IsolatedTDDFTInitialState

runtime = load_isolated_runtime('salmon', 'validation/report.json')
with IsolatedTDDFTInitialState.from_salmon(
        'existing-bundle', 'rt.inp', runtime=runtime,
        max_steps=100, threads=1, timeout=60) as initial:
    with initial.new_state(dt=.02) as state:
        saved = state.savepoint()
        frame = state.step([0., 0., 1.e-5])
        print(frame.time, frame.dipole, frame.electron_number)
        state.restore_savepoint(saved)  # same worker, no evolution calls
        state.release_savepoint(saved)
```

E/time use atomic units and dipoles use e*bohr. `dipole` includes ions and electrons; `electronic_change` is the electronic dipole change. Arrays are read-only. Initial E/time are zero. `new_state(position=...)` declares the field evaluation position (default zero, bohr), without moving or rotating atoms.

Loading checks a bounded local validation record and the executable SHA256. Current schema: `salmonpy.isolated-worker-validation/5`. E3 still returns nine numerical values, but evidence of same-process direct restoration with zero extra evolution calls and stale-token rejection is required. Revision 3 receipts are rejected. Loading never downloads, builds, runs validation, initializes MPI or starts a worker. A receipt is local evidence, not a signature or a substitute for eigensolver auditing.

`tools/test_isolated_worker.py EXECUTABLE EXISTING_REFERENCE NEW_VALIDATION` explicitly runs ordinary response and direct-restore validation, reusing the supplied GS without SCF. It is a development calculation tool. This does not announce a distributed runtime catalog: supply a locally validated calculation program.

The bundle needs an isolated RT input, `data_for_restart/info.bin`, `occupation.bin`, `wfn.bin` and relative pseudopotential assets. The loader owns an immutable initial copy; states own independent working copies/processes. Existing states survive closing their loader. No periodic-GS conversion or implicit isolated SCF is performed.

## Direct savepoint in the same worker

`savepoint()` retains both orbital buffers, density/potential histories, Poisson work state, dipole/field histories, energy and accepted index in Fortran and returns `IsolatedSavepoint`. One live token per state. `restore_savepoint(token)` restores the numerical state and output journal in the same process, without propagation. It keeps the token for repeated restoration. Explicitly call `release_savepoint(token)` when done; release alone preserves the current state.

Foreign, released or pre-restart tokens are rejected before restoration. Tokens are not a disk format. Release a live token before using replay `snapshot()/restore()` or `save_checkpoint()`. The caller owns these lifetimes; closing the state ends its savepoint too.

`worker_statistics()` explicitly queries PID, real evolution count `updates`, accepted index `step` and `direct_restores`. No application-wide communication is added to normal updates. Restore alone does not increment `updates`.

While a direct token is active, failures never start a replay worker. A temporary output-journal failure suspends updates (`usable=False`); explicitly finish restoration with the same token. Worker loss or an indeterminate restore is reported as unusable. Do not resume updates without checking usability. This is not arbitrary OS/MPI failure recovery.

Only the two audited principal output streams are currently supported. Unsupported spatial output modes reject savepoint creation only; ordinary E-driven calculations remain usable. The backup needs memory for an additional electronic state.

## Common field input and observations

```python
from salmonpy.field_input import FieldPacket, FieldValue
frame = state.step_fields(FieldPacket(E=FieldValue(
    [0., 0., 1.e-5], time=state.time+state.dt/2,
    position=(0.,0.,0.), unit='E:au')))
```

Run this inside a live state context. E time/position/units are checked; missing E differs from zero. A/H are not consumed and E is not implicitly reconstructed from A. Standalone `step(E)` retains the existing constant-interval E integrator order.

`frame.electron_number` is the actual Fortran density integral. Relative loss 1e-5 is an advisory diagnostic, not an automatic stop. `frame.internal_energy` is present only at fresh endpoints according to the existing energy cadence, otherwise `None`. Never silently add energy evaluations or subtract zero-field drift.

## Direct disk restart after process exit

```python
with model.new_state(dt=dt) as state:
    for E in first_fields:
        state.step(E)
    state.save_direct_checkpoint('new-electronic-checkpoint')
# The original worker has now exited. Reopen the same GS model/settings.
with model.new_state(dt=dt) as resumed:
    resumed.restore_direct_checkpoint('new-electronic-checkpoint')
    assert resumed.worker_statistics()['updates'] == 0
    for E in remaining_fields:
        frame = resumed.step(E)
```

`salmonpy.isolated-direct/1` stores the Fortran numerical buffers/histories,
Poisson and XC work state, accepted index, cached observations and output streams.
Per-file SHA256, model settings and executable identity are checked before loading.
The original GS bundle is supplied separately; it is loaded for initialization,
with no SCF and no replay of elapsed electronic steps. A fresh candidate process
is installed only after complete import and output reconnection. Failed imports
leave the current worker unchanged. Imported states never silently recover by
replay. One additional electronic state may coexist during restoration.

Use the same executable, GS/input, dt, capacity, position and thread settings.
This binary format has no cross-compiler or changed-layout portability claim.
Release live savepoints before disk operations. `max_bytes` optionally limits
bytes read, not resident memory. Saved directories are never overwritten.
Only the existing audited output modes are supported. The current worker receipt
revision 5 includes real process-exit restart proof; older receipts are rejected.

The response example accepts `--stop-after 7 --direct-checkpoint NEW_CHECKPOINT`.
A second invocation with the same E NPZ and settings can use
`--resume-direct NEW_CHECKPOINT`; it advances only the remaining samples.
These operations save the molecule only; a complete coupled-field restart must
also coordinate both FDTD states and the coupling clock.

## History persistence and replay (separate from direct restore)

`snapshot()/restore()` save and replay accepted E/observation history. They require the same initial model, dt, position, capacity, threads and binary. A candidate is checked before replacement, preserving the original if replay fails. Cost grows with history, with two workers coexisting during validation. Ordinary `step()` recovery without a live direct token also uses this history-replay mechanism.

```python
state.save_checkpoint('new-history-checkpoint')
resumed.restore_checkpoint('new-history-checkpoint', max_bytes=16*1024*1024)
```

The caller creates `resumed` with the same initial data/settings. `salmonpy.isolated-tddft-checkpoint/3` is a hashed Zarr v3-compatible history format containing E0, initial/current nine observations, E history and observation history. Supply the GS separately. `max_bytes` adds a file-reading budget, not an RSS limit. This is not a direct wavefunction checkpoint. Use the direct API above for numerical persistence after worker exit.

## Outputs and FDTD

`python -m salmonpy.examples.isolated_response EXECUTABLE VALIDATION_JSON BUNDLE RT_INPUT E_NPZ NEW_OUTPUT` writes a dipole archive from E[steps,3] and scalar dt in atomic units. `--checkpoint` explicitly saves replay history. Retain units/provenance and store results outside the source tree.

Use [Molecular/FDTD coupling](DIPOLE_RADIATION.en.md), `MolecularFeedback` and the complete `examples/molecular_feedback.py` for feedback. Cancellation uses `savepoint/restore_savepoint/release_savepoint` without electron-history recomputation. Own-vacuum subtraction also removes vacuum radiation reaction.

The short C2H2 PZ MPI 6 test uses 64 field intervals: normal execution needs 63 electronic updates; one rejected interval and retry needs 64. The PID stays constant within each run. Restore adds zero evolution calls and every accepted saved array/six-face record exactly matches the previous result. This is wiring validation, not converged optical accuracy.

## Near field from prescribed dipole sources

Select the SALMON input dipole sources with `from_salmon(..., native_near_field=True)`.
The default is disabled. The source settings are `num_dipole_source`,
`cood_dipole_source`, `vec_dipole_source` and `rad_dipole_source`.
A validation record for this executable must explicitly include near-field comparisons;
ordinary uniform-field evidence does not enable the feature.
Short C2H2 tests verified batch dipoles, independent states, live restoration and direct disk restart after process exit. These are software tests, not physical convergence checks.

The scope is PZ, fixed ions, scalar pseudopotentials and one rank.
At most two sources are supported, with a positive finite radius and `Acos2` or `Ecos2` pulses.
Source coordinates and radius follow the SALMON input unit system; Python `step(E)` remains in atomic units.
The input spatial profile and pulse envelopes are retained. `step(E)` supplies an **additional uniform field**.
Zero sources use the uniform-field path. Restoration requires matching source inputs and mode.

This exposes prescribed dipole sources, separately from general spatial E/H input.

## Spatial E/H near-field mode

`from_salmon(..., near_field=True)` couples spatial E/H to molecular electrons.
The current scope is **PZ, fixed ions, unpolarized scalar pseudopotentials, CPU, one rank**.
Magnetic coupling is orbital. Spin/SOC magnetic coupling and radiation feedback to FDTD are outside this interface.
The molecular region is vacuum: Gaussian atomic units give `B=H`.

### Direct FDTD grid input without an expansion

`GridFieldSeries` directly interpolates saved E/H and evaluates the electric path integral of
Takenaka, Taketsugu and Iwasa. No multipole degree or decay rate is selected. The current provider
uses a uniform 3D Cartesian grid with trilinear interpolation, splitting integration at component-grid
cell faces. Orbital magnetic coupling uses the same interpolated fields.

```python
from salmonpy.near_field import GridFieldSeries

# Collocated SampledField objects. H_left is at n-1/2, H_right at n+1/2.
grid = GridFieldSeries.from_yee_samples(
    E_samples, H_left, H_right,
    counts=(16, 17, 17), origin=(7., -15., -15.), spacing=(2., 2., 2.),
    molecule_position=(21.2, .7, .9), center=(0., 0., 0.), time_origin=.303)
grid.write('NEW_INPUT_BUNDLE/salmonpy-near-eh.dat')  # preparation only, reuse a saved GS

with IsolatedTDDFTInitialState.from_salmon(
        'NEW_INPUT_BUNDLE', 'rt.inp', runtime=runtime,
        max_steps=20, near_field=True) as initial:
    with initial.new_state(dt=.003) as state:
        for _ in range(7):
            state.step([0., 0., 0.])  # additional uniform E; grid fields come from prepared history
        state.save_direct_checkpoint('NEW_CHECKPOINT')
```

Coordinates/spacing are bohr, time is atomic time. Counts are sample-node counts, not the entire
FDTD simulation size. Origin is the first sample position. molecule_position is the FDTD position
of the integration center; center is that same point in TDDFT coordinates. Fortran maps
`FDTD position = molecule_position + (TDDFT position-center)`; neither position must be a grid node. Axes must share their orientation; rotations are not inferred.
The patch must cover the electronic box, stencil halo and nonlocal-projector paths, not just the atoms.
No extrapolation or implicit periodic wrapping occurs. The molecular region is vacuum with H=B.

If H is already centered at E times, use `from_samples(E_samples,H_samples,...)`.
Structured arrays use `GridFieldSeries(origin,spacing,times,E,H,...)`, with E/H shaped
`[time,z,y,x,component]`. Staggered spatial origins use `[E/H,component,axis]`; extract a common
patch with the same counts/spacing for all components. Structured half-step H arrays can use
`from_yee_arrays(...,H_left_times=...,H_right_times=...)`. Temporal centering, interpolation and
integration run in Fortran; missing H or endpoints are not inferred.

Input size scales with grid points times frames; extract only the needed local patch and time window.
Provide relative times starting at 0 with constant dt matching TDDFT and frames 0..max_steps+1. Update n reads
frames n and n+1 (using n only) and advances through `step(E_extra)`. Do not use the coefficient-only `step_near_field`.
The original field time is retained as time_origin in the input file; it does not reproduce prior molecular
exposure. Specify the initial electronic and illumination conditions. Direct checkpoints retain grid data,
coordinate mapping and electronic state; restore with the same model, dt and calculation program.

Use `python -m salmonpy.examples.prepare_grid_field --help` for preparation only; no solver is launched.
The executable requires direct-grid validation evidence. Orbital magnetic coupling is tested separately
from the original electric-only paper; spin coupling and feedback radiation are outside this endpoint.
Interpolation cannot reconstruct unresolved FDTD information; check field-grid and molecular convergence.

Analytic staggered affine fields/path integrals agree within about 2.1e-17 absolute error.
For a smooth field, spacing0.5/0.25/0.125bohr gives relative RMS E errors 6.60/1.46/0.328% and
potential errors 3.42/0.646/0.0901%. Actual saved LD/FDTD fields driving an off-grid C2H2 molecule
match continuous execution after a process-exit restart at step 7 through 20 for all nine observables
and output streams. These verify connection/restart, not physical convergence of a real nanostructure.

### Choose the expansion center during fitting

```python
from salmonpy.near_field import NearFieldSeries

# Matching-position/time SampledField objects: E:au/H:au, positions in bohr.
near = NearFieldSeries.from_samples(
    E_samples, H_samples, center=(0., 0., 0.), radius=8., lmax=1)
print(near.center, near.relative_residual)  # columns: E, H
near.write('GS_BUNDLE/salmonpy-near-eh.dat')  # preparation only; no TDDFT launch
```

An explicit molecular center is recommended. If omitted, Fortran chooses the sample centroid in the first fit;
if radius is omitted, it uses the farthest sample distance. Center and radius remain fixed for all frames and restarts.
Radius normalizes the basis; it does not improve the underlying FDTD resolution.

Each Cartesian E/H component includes real solid harmonics with radial terms.
`lmax` is the maximum total degree d. Terms are ordered d=0..lmax, then angular
l=d,d-2,..., then m=-l..l, multiplying `(r/radius)^d Y_lm`. Thus d=l+2k includes the
radial factors r^(2k). There are P=(lmax+1)(lmax+2)(lmax+3)/6 terms per component;
`E_coefficients`/`H_coefficients` have shape `[time,P,xyz]`.
Their units differ from the electric-potential-only coefficients. lmax=0 is uniform; lmax=1 includes field gradients,
thus electric quadrupole coupling. Uniform H produces orbital magnetic-dipole coupling.
Higher orders are available, but a finite expansion need not represent an arbitrary field exactly.
Residuals above the default 5% warn while still returning usable fits.

For Yee half-step H, call `NearFieldSeries.from_yee_samples(E_samples,H_left,H_right,...)`.
E is at n, H_left at n-1/2, H_right at n+1/2. The positions/times are checked and H is averaged in Fortran.
Supply both initial brackets explicitly; missing endpoints are not guessed or extrapolated.


Molecular positions and expansion centers are real coordinates; they need not coincide with FDTD grid points.
Fit surrounding E/H samples about the chosen center without moving the molecule to a grid point or
substituting a nearest-neighbor field. This is a one-way conversion of saved fields into TDDFT input.
The electric path-current map and checked FDTD injection are described below; the orbital magnetic return interface is described below.
Samples should cover the molecular electronic-density region. A single smooth expansion across a metal
interface, or extrapolation outside the sampled region, is not an accuracy guarantee.

The required order for tips and bow ties has not been established. Vary apex radius, gap, molecular
position and fitting region as well as order; check absolute and relative errors at held-out points.
The radial-complete finite basis spans all polynomials through the requested total degree.
It does not recover information unresolved by FDTD or enforce Maxwell consistency. Check residuals
at independent positions and the FDTD resolution before claiming molecular accuracy.


The earlier diagnostic compared the angular-only representation with complete polynomials.
The TDDFT input now includes radial terms through the same total degree. Small grid-point
residuals still do not establish between-grid or molecular-response accuracy. Insufficient sample
count or rank is rejected as unavailable, not treated as convergence. At degree8, P=165 independent
coefficients per component require at least 165 full-rank sample points. The V3 field file and V7
direct checkpoint identify this representation; older field files/checkpoints must be regenerated.

A connection test reused the C2H2 GS for 20 updates with nonzero quadratic radial E/H terms.
After saving update 7 and terminating the process, all nine observables for the remaining 13 updates
matched continuous execution exactly, with zero additional evolution during restoration.
Independent analytic fields of total degree2/4/6/8 gave off-sample E/H errors at most about 1.3e-15 au.
These verify representation and connection, not physical convergence for tips or bow ties.


### Fields with directional exponential decay

```python
near = NearFieldSeries.from_samples(
    E_samples, H_samples, center=(0., 0., 0.), radius=8., lmax=4,
    decay_vector=(0., 0., .25))  # inverse bohr; decay along positive z
near.write('GS_BUNDLE/salmonpy-near-eh.dat')  # preparation only
```

Each E/H component uses `exp(-decay_vector dot (r-center)) (|r-center|/radius)^d Y_lm`.
Radius normalizes the polynomial part; the decay vector stays in inverse bohr. The default
zero vector retains the polynomial representation. E and H share the vector, fixed across frames
and restarts along with center/radius/degree. Pass the same vector to `NearFieldFrame.from_samples`.
No automatic rate selection occurs. If a rate is selected using separate tuning points, retain
independent final validation points; the selected rate need not identify a unique physical decay length.
One factor is not a general tip/bow-tie field model, and grows in the opposite direction; evaluate
within the validated region covering the molecule.

Fortran separates field representation from molecular coupling integrals. Electric coupling integrates
E along the center-to-electron path; magnetic coupling integrates the path-parameter-weighted H.
Stable exponential moments avoid small-argument cancellation; magnetic projector phases use an
exponential-aware line quadrature. A common sampled-path integration entry is available for future
representations; this does not implement direct FDTD interpolation or two-way feedback.


Custom field representations can call `salmonpy.near_field.couple_path_samples(displacement, parameters, weights, E, H)`.
Displacement is in bohr; parameters run from 0 to 1; weights integrate that dimensionless parameter.
E/H are collocated `[points,3]` arrays on the path. Results are electron scalar potential energy and A/c.
The caller supplies field samples and quadrature nodes/weights and checks quadrature convergence.
This function does not advance TDDFT.

Preparation example: `python -m salmonpy.examples.fit_near_field --help`.
The execution example `examples/isolated_response.py` accepts `--near-field`.
Fitting, writing input and importing never launch TDDFT.

### Pass coefficients at each update

```python
with IsolatedTDDFTInitialState.from_salmon(
        'GS_BUNDLE', 'rt.inp', runtime=runtime, max_steps=80,
        near_field=True) as initial:
    with initial.new_state(dt=.003) as state:
        saved = state.savepoint()
        frame = state.step_near_field(near.frame(1), near.frame(2))
        state.restore_savepoint(saved)
        state.release_savepoint(saved)
        state.step_near_field(near.frame(1), near.frame(2))
        state.save_direct_checkpoint('NEW_CHECKPOINT')
```

Update n transfers frames n and n+1; the supported midpoint propagation uses n only.
Frames carry center, radius, order, time, step index and E/H coefficients.
`NearFieldFrame.from_samples(...,step_index=n,center=...,radius=...)` fits one spatial E/H frame;
your own code may also construct a `NearFieldFrame` directly from coefficients.
To revise a shared field frame already used by a preceding update, restore a savepoint from before that update.

For an unknown future field, use the initial frame's `write_live_input(path,max_steps=...,dt=...)`
and call `step_near_field` for every update. This held initial template is not a forecast.
Ordinary `step(E_extra)` uses the already supplied E/H history plus the additional uniform E argument.

Use live savepoints or direct disk checkpoints. E-only replay snapshots do not encode live spatial coefficients
and are not offered in near-field mode. The coefficient history, center, radius, magnetic arrays and nonlocal
phases are saved directly. Restoration does not repeat electronic evolution.

### Coupling and validation scope

For displacement r from the chosen center, Fortran evaluates
`V_e=r·integral_0^1 E(s r) ds` and `A/c=-r×integral_0^1 s H(s r) ds/c`.
V_e is the electron scalar energy. The symmetrized kinetic operator retains orbital magnetic coupling and A²;
nonlocal projectors use line-integral phases from their ion centers.
This is a prescribed classical-field [radial-gauge potential construction](https://arxiv.org/abs/physics/0204034).

Short C2H2 tests cover electric quadrupole/magnetic effects, live versus prescribed coefficients,
restoration to the initial state and direct restart after process exit. They do not establish material-response
convergence. Check expansion order, FDTD/electronic grids, dt and fit residuals for the target observable. Independently fitting E/H does not automatically enforce Maxwell consistency.
A field-free GS exposed to nonzero initial E/H evolves from that specified initial state;
preceding irradiation history or a field-dressed GS is not created automatically.

## Quasistatic electric-potential approximation of saved fields

`salmonpy.near_field.ElectricPotentialSeries` fits collocated E samples using real regular solid harmonics in Fortran.
**It approximates the scalar electric-potential component, rather than providing general near-field E/H coupling.**
It does not include H coupling, magnetic multipoles, radiation feedback or information unresolved by the FDTD grid.

```python
from salmonpy.near_field import ElectricPotentialSeries

# electric_samples: SampledField('E', times, positions, values, 'E:au')
# Positions are in bohr; align component locations and times first.
potential = ElectricPotentialSeries.from_samples(
    electric_samples, center=(0., 0., 0.), radius=8., lmax=2)
print(potential.relative_residual)
potential.write('GS_BUNDLE/salmonpy-ylm.dat')  # preparation only, no solver launch
```

An explicit `reference=vacuum_samples` subtracts matching-position/time vacuum samples with the same incident source;
subtraction also runs in Fortran. Relative residuals above the default 5% warn and remain available.
Near a zero field, also compare `electric_field(...)` with the original samples.
Increasing order does not generally restore missing magnetic or rotational field components.

The real basis uses the [NIST complex normalization](https://dlmf.nist.gov/14.30#E1):
positive m uses `sqrt(2)*(-1)^m*Re(Ylm)`; negative m uses the corresponding positive-order imaginary part with the same factor.
Order is l=1..lmax, then m=-l..l; lmax=1..8 is supported.
`V_e=sum(c_lm*(r/radius)^l*Y_lm)`, `E=grad(V_e)`; coefficients are Hartree.
The constant l=0 term is omitted. The regular expansion assumes no external charges inside the region.

Execution is a separate explicit operation and requires spherical-harmonic validation evidence for this executable.

```python
with IsolatedTDDFTInitialState.from_salmon(
        'GS_BUNDLE', 'rt.inp', runtime=runtime, max_steps=80,
        electric_potential=True) as initial:
    with initial.new_state(dt=.003) as state:
        for _ in range(40):
            state.step([0., 0., 0.])  # additional uniform E
        state.save_direct_checkpoint('NEW_CHECKPOINT')
```

Coefficient times start at zero with constant dt and cover indices 0..max_steps+1.
Update n transfers coefficients n and n+1; the supported midpoint propagation reads n only.
Use `restore_direct_checkpoint` with matching model, dt and executable.
For a selected FDTD time window, retain the original field step/time and the molecular time origin explicitly.
Starting a field-free GS at that window does not reproduce a molecule already exposed to its preceding history.

A 27-site 3D LD/FDTD saved-field test reached 80 molecular updates. Direct restart after process exit at update 40 matched
continuous execution exactly. Uniform-field harmonics matched the batch reference within about 4e-12 e*bohr.
However, the actual FDTD tests had large field-approximation residuals; these are not near-field physical-accuracy validations.
Use the spatial E/H near-field mode above when both electric and magnetic coupling are needed.

## Distributing charge response for spatial electric fields

`GridFieldSeries.charge_polarization` and `charge_current` implement the transpose of the electric path-integral operator in Fortran. They return polarization or interval-average current on the E-component grids. Input `charge_density` is **signed physical charge density**, e/bohr³, not positive electron number density. Electrons alone have negative charge density. Supply point quadrature volumes in bohr³ through `volume_elements`. Fixed ionic charges cancel from the current difference only for unchanged ionic positions, sample points and volumes.

```python
J = field_series.charge_current(
    molecular_positions, old_charge_density, new_charge_density,
    volume_elements=volumes, dt=dt)
P = field_series.charge_polarization(
    molecular_positions, new_charge_density, volume_elements=volumes)
```

Paths translate TDDFT coordinates relative to the expansion center to the FDTD molecule position and split at component-grid cell faces. Output shape is `[z,y,x,component]`; P has units e/bohr², J atomic units. Components use the input E grids. The spatial work identity is `dt*sum_grid(E*J*dV)=sum_molecule(delta_rho_charge*V_e*dv)`, where `V_e(r)=(r-R).integral(E(R+s*(r-R)),s=0..1)` is the electric path integral entering the electron Hamiltonian. This identity for supplied arrays does not establish temporal accuracy or full-domain energy balance.

This is an array-level calculation component, usable with charge densities supplied by custom code. Explicit worker-density acquisition and direct component-grid current injection are now available below. Live grid input and electric-only own-vacuum feedback are validated in the development driver below; a general production coordinator is not provided. Do not send this J through DipoleMap or the macro-site current entry: that would apply another interpolation. The separate orbital magnetization-current interface is described below; complete coupled charge-continuity validation remains open. Use `python -m salmonpy.examples.grid_electric_response --help` for saved-array preparation.

## Read TDDFT charge density and pass component currents

`state.charge_density()` explicitly reads the current accepted electronic charge density, without propagation, reinitialization or replay. Its owned, read-only `ChargeDensitySamples` contains `step_index`, `time`, `positions` in bohr, negative electronic `charge_density` in e/bohr³ and `volume_elements` in bohr³. Ions are excluded; fixed ions cancel from endpoint differences.

```python
old = state.charge_density()
state.step(E)
new = state.charge_density()
J = series.charge_current(new.positions, old.charge_density, new.charge_density,
                          volume_elements=new.volume_elements, dt=state.dt)
```

This is supported for validated molecular PZ, fixed-ion, single-rank executables. The public loader verifies the executable SHA256 and `charge_density` evidence. It is not automatic per-step output: each explicit request updates a binary transfer file inside the private worker directory. Account for this I/O at scale. Permanent density storage remains opt-in. Direct electronic checkpoints already contain density; readout after restoration uses that accepted step without evolution.

`field.advance_edges(indices,current)` directly consumes physical current density already placed on E components. `indices[N,3]` are zero-based global grid offsets; `current[N,3]` is in atomic units, without another volume or sign factor. Each field rank consumes only owned cells, so list lengths may differ. Duplicate rows add. This entry currently requires checked mode and retains the existing recovery gates and E->LD->H update. Do not add a second macro-site interpolation or pass a current defined on a different component grid.

`electric_edge_geometry()` returns global counts, origins[component,axis] in bohr and spacing. `electric_edges(indices)` explicitly reads E components and sums owned values within the field group only; no application-wide MPI communication is added. Current is averaged over the interval about to be advanced. A coupling scheme may require trial/rollback and an own-vacuum reference: these interfaces alone are not a self-consistent spatial feedback driver.

Real C2H2(18,432 samples) readout left observations bit-exact against an independent control; process-exit restart at electronic step 2 matched densities and observations exactly. Charge changes were converted in Fortran and radiated through one/two field ranks. Direct injection matched the existing deposition; NaN rejection, direct live rollback/retry and a separate-process direct field checkpoint continuation matched array controls. These are software connection tests, not physical convergence or complete spatial molecular feedback validation.

## Streamed grid input and explicit step numbers

A runtime with matching validation evidence accepts `state.step_grid_field(window,step_index=n)`. `window` is a two-frame GridFieldSeries with relative times `[0,dt]` and `time_origin=n*dt`. Its E/H frames represent FDTD steps **n,n+1**; the call advances molecular step **n-1 to n**. Origins, spacing, counts, molecule position and integration center must match the prepared input.

```python
window = GridFieldSeries(origin, spacing, [0., dt],
                         [E_n, E_next], [H_n, H_next],
                         molecule_position=position, center=center,
                         time_origin=n*dt)
state.step_grid_field(window, step_index=n)
```

Fortran validates the target step, fixed geometry/dt and every value before installing either frame. Wrong geometry, NaN/Infinity and incomplete transfers preserve numerical state. Electric-only input must cover electronic integration paths. Before first enabling H, stencil-halo and nonlocal projector paths must also fit; insufficient coverage rejects H while electric-only continuation remains available. Orbital magnetic input is supported; this does not add spin/SOC magnetic response.

Initialization requires salmonpy-near-eh.dat. For unknown future fields, prepare exactly three frames with the fixed geometry and use `write(path, streaming=True)`. A matching bounded-storage validation is required; see [Drive a molecule from nonuniform FDTD](#drive-a-molecule-from-nonuniform-fdtd). Each update replaces the required pair while retaining the accepted frame.

The existing isolated_response example accepts `--grid-series FIELDS.npz`. Supply origin, spacing, times, E, H, molecule_position and center with frames 0..N+1. E_NPZ retains N additional uniform-field vectors and dt. Use --direct-checkpoint / --resume-direct; E-only propagation replay cannot reconstruct spatial input. Step labels are local to this run. Recording a source-time origin does not recreate earlier illumination of the GS.

## Validated electric spatial feedback

The following bidirectional trial is a development path. Current recommended use is one-way excitation; this half-step audit does not validate the timing of its returned currents.

`tools/test_grid_feedback_mpi.py` combines public density readout, streamed input and direct current injection in a finite-scope validation driver. Total and own-source-only vacuum FDTD groups are separate. Fortran subtracts their fields and maps molecular charge changes to polarization current; only owning field ranks consume their current rows. Full grids are not broadcast to every application rank.

First hold FDTD once with zero current. Molecular update 0->1 consumes FDTD frames 1,2 and finishes at field 2. Update 95->96 consumes frames 96,97 and finishes at field 97. A trial field predicts the drive; restoring fields and injecting the response must yield a matching selected drive. Current support is placed in vacuum. These tests pass zero H to the molecule: this is **electric-only feedback**, not complete magnetic-return E/H coupling.

Off-grid C2H2 passed outer MPI 4/6 checks. The 192-molecular-step LD case produced an environment-return field difference about 4.0e-7 au; predictor/accepted selected-field disagreement was about 1.4e-17 au. Rejection/retry and process-exit restoration at molecular 96/field 97 matched continuous arrays and ordinary output streams bit-exactly, with 0extra evolution on restoration. This validates software connections, not physical convergence or arbitrary material layouts. Unexpected errors terminate this validation MPI job; it is not a general production recovery coordinator.

## Return spinless orbital magnetic response

The electric interaction remains in the length gauge: a uniform field gives the electron scalar potential `r·E`. With magnetic fields, the magnetic vector potential remains in the kinetic term `(p + A_mag/c)^2/2`, where `A_mag = -r × ∫₀¹ s B(R+s r) ds`. This does not switch the electric drive back to the velocity gauge. A uniform magnetic field gives `A_mag = B × r/2`; conversely `B = curl A_mag`. Recovering the supplied field through that identity requires a solenoidal field and allowance for interpolation error.

With matching executable-bound evidence, `state.orbital_magnetic_response()` reads the occupied-state orbital magnetization without propagation. Initial scope: spinless fixed-ion molecule, orthogonal cell, direct E/H grids and one electronic worker rank. Spin magnetization is excluded.

Fortran computes `M = -δ〈H〉/δB` from the actual applied Hamiltonian: local paramagnetic and diamagnetic terms and the derivative of the nonlocal projector path phases. Input H denotes vacuum B at the molecule. In Gaussian/atomic units the returned magnetic charge current is `j_M = c curl M`.

```python
previous_magnetic = state.orbital_magnetic_response()  # molecular step n-1
state.step_grid_field(window, step_index=n)
magnetic = state.orbital_magnetic_response()
# electric_current contains ONLY the density-derived electric polarization current
current = magnetic.total_current(electric_current, previous=previous_magnetic)
# Route these E-component samples to their owning field ranks, then advance_edges once.
```

`magnetization[z,y,x,3]` uses the supplied H-component grids. `current_density()` returns the instantaneous magnetic current alone. With `previous=...`, adjacent accepted magnetizations are averaged in Fortran to obtain the interval current. `total_current(...,previous=...)` adds that interval current once to the electric polarization current. Do not supply an already complete orbital current: that would double count the magnetic part.

Current conversion requires Yee origins: E shifted half a cell along its own component and H along the other two axes. Include padding around magnetization support and its circulating current; magnetization must vanish at positive patch faces. A truncated curl that would discard surface current is rejected. Off-grid molecule positions are supported. Spatial derivatives, path adjoints, interval averaging and current summation run in Fortran.

Magnetization is derived from saved wavefunctions and applied fields; no extra physical history is introduced. After direct restoration, read the previous response immediately, then combine with the next accepted response. C2H2 molecular steps 2->4 reproduce magnetization, interval currents and ordinary observables bit-exactly without restoration evolution.

`tools/test_orbital_magnetic_response.py` checks finite differences of the actual frozen-state Hamiltonian and direct restart. `tools/test_electric_edges_mpi.py response --response-history ...` injects the resulting electric/magnetic/combined currents into FDTD. These are connection checks. The default `test_grid_feedback_mpi.py` mode is electric-only; its `--orbital-magnetic` own-vacuum extension is described below. General failure recovery and physical convergence remain separate work.

## Bidirectional coupling with orbital magnetic response and an own-vacuum reference

`tools/test_grid_feedback_mpi.py --orbital-magnetic` connects direct E/H input and orbital magnetic-current return to both total and own-vacuum FDTD groups. Verified scope: spinless fixed-ion PZ C2H2, one electronic worker and one/two ranks in each field group. Both groups receive the same molecular current. Subtracting their E/H removes the vacuum self-field and retains the environment-scattered return. This policy does not include vacuum radiation reaction.

`field.component_field_geometry()` returns distinct E/H component origins. `field.component_fields(indices)` returns `[2,N,3]`: raw E and H averaged from adjacent half-step brackets at the same integer field step. Spatial staggering is preserved. Fortran retains the preceding raw H independently of observation buffers; rollback and disk checkpoints include it. A single owning-field-group reduction collects E/H; full grids are not replicated across all application ranks.

First hold both FDTD groups once with zero current. Molecular update n-1->n uses field frames n,n+1. A zero-current trial predicts frame n+1; Fortran obtains electric polarization current and the interval orbital magnetic current, and adds them exactly once. Restore both fields, inject the same combined current into each group's owned E components and accept only when the selected E/H matches the prediction.

The 192-molecular-step trial saves molecular 96/field 97, including both FDTD/LD states and the molecule. A fresh MPI launch restores them and reads the previous magnetization from the restored quantum state, without extra evolution. E/H, molecular observables and six ordinary streams matched continuous execution bit-exactly. Rejection/retry at step 64 and one/two field ranks per group also matched. Omit `--orbital-magnetic` for the existing electric-only case.

```sh
mpiexec -n 6 python tools/test_grid_feedback_mpi.py feedback \
  FIELD_BUILD E_WORKER VALIDATION_JSON EXISTING_GS NEW_OUTPUT \
  --orbital-magnetic --ld --field-ranks 2 --steps 192 --save-step 96
```

Resume with matching inputs, a new output directory and `--resume SAVED_OUTPUT/checkpoint`. The executable-bound receipt needs `grid_eh`, `grid_stream`, `charge_density` and `orbital_magnetic` evidence. Installed wheels place the tool in the package's `_runtime_source/tools/`. This uses a fixed validation geometry/source; it is not a general arbitrary-geometry or failure-atomic production coordinator. Unexpected MPI errors terminate the test job. Physical convergence, spin magnetization and vacuum radiation reaction remain separate work.


For the new one-molecule iterative API removing only self-longitudinal E, see the molecular feedback section in [COUPLED.en.md](COUPLED.en.md). It is distinct from the older full own-vacuum subtraction experiments above.

For field and source-history restart together, use `MolecularFeedbackStepper.save_checkpoint` in [the coupled workflow](COUPLED.en.md). An electronic-only checkpoint does not include that state.


`controller.savepoint()` retains the accepted electronic state and output lengths;
`restore_savepoint(token)` rolls back without propagation, and
`release_savepoint(token)` retires it. Only one live token is allowed. Tokens
from another owner or already released tokens are rejected. Failed output
recovery marks the state `usable=False`; close it rather than continuing.
These operations communicate only within the molecular group and add no
application-wide agreement collectives.


Two-way feedback also supports the checked orbital 2 × spatial-x2 layout,
`decomposition=(1, 2, 2, 1, 1)`, including same-layout combined restart and failure
retry. A normal field 1 + molecule 4 run needs five ranks; each independent restore
candidate adds four. See the [coupling guide](COUPLED.en.md#combining-orbital-and-spatial-divisions)
for candidate reservations and output-directory ownership.


The same iterative feedback also supports two field ranks, including a source
patch crossing their domain boundary. Only the field-group representative passes
the molecular controller and restore factory; other field ranks pass `None`.
All field ranks call the stepper and combined save/restore in the same order.
Field 2 + molecule 4 needs six ranks; each restore candidate adds four.
Same-partition restart and nonrepresentative-rank failure/retry matched continuous
execution in the short C2H2 test. See [dividing the field](COUPLED.en.md#dividing-the-field-across-ranks).


Combined iterative restart can also change the molecular orbital/spatial
partition while retaining the field partition. Prepare the receiving controller
and independent candidates for the new layout, then call `restore_checkpoint`.
The short C2H2/PZ validation covers 4→1, 4→2 and 1→4 molecular ranks with no
restoration propagation. See [molecular repartitioning](COUPLED.en.md#changing-the-molecular-mpi-decomposition-on-combined-restart).


For combined field repartitioning, see [the coupling guide](COUPLED.en.md#changing-the-fdtd-decomposition-on-combined-restart).
CPU/PlaneWave/PML/point-observation checks include vacuum, isotropic LD and
non-diagonal tensor LD with a molecule. Field and molecular divisions may change
together on the same physical grid. The coupled PlaneWave workflow does not support Impulse linear response or
online frequency-domain histories, even with the same field layout.
Ordinary time traces remain available for spectral post-processing.

### Check the tip field before driving a molecule

If uniform refinement is too large, [refine curved interfaces and the near-field region](FDTD_MATERIALS.en.md#refine-curved-interfaces-and-the-near-field-region). `prepare-local` and `run-local` explicitly use an electric sheet source and transverse periodic boundaries; check their own vacuum controls.

The source-distribution tool `tools/scan_tip_near_field.py` compares three grids by default
at fixed physical positions near a rounded ellipsoidal tip. It does not model
a triangular bow tie or certify molecular-response convergence. Fortran directly
interpolates the paired Yee components at 27 probes in an 8-bohr-wide box around
an off-grid molecular center. Matching vacuum controls distinguish total fields
from the structure-induced difference.

```sh
python tools/scan_tip_near_field.py prepare tip-plan.json
```

Specify a refinement series and timestep explicitly, for example:

```sh
python tools/scan_tip_near_field.py prepare refined-plan.json --counts 65 81 97 --dt 0.02 --steps 6000
```

The physical box span stays fixed. `--case` is a zero-based index into this series.
Use matching dt, step count and probe locations for all cases, with a vacuum control
for each. The physical duration is `dt*steps`. Check the field CFL condition when refining.

Preparation only validates the input and writes a plan; it starts no calculation.
On a compute node, explicitly supply the calculation-library build record as
`FIELD_BUILD_JSON`:

```sh
mpiexec -n 2 python tools/scan_tip_near_field.py run tip-plan.json study/tip-0 --case 0 --runtime FIELD_BUILD_JSON
mpiexec -n 2 python tools/scan_tip_near_field.py run tip-plan.json study/vacuum-0 --case 0 --runtime FIELD_BUILD_JSON --vacuum
```

One rank advances FDTD; the other is a passive zero-current point owner, not a
molecular TDDFT calculation. Repeat cases 1 and 2 into `tip-1`/`vacuum-1` and
`tip-2`/`vacuum-2`. Run the same tool with
`compare study comparison.json --kernels LD_LIBRARY` to obtain absolute RMS,
relative RMS and maximum absolute differences using the existing LD calculation
library. Comparison never launches a solver; existing output is not overwritten.

The default 5% is a field screening tolerance, not a substitute for current or
absorbed-energy convergence. PML is eight cells, so its physical thickness varies
with spacing; check boundary distance separately. Staircased curved interfaces
need not converge monotonically or at second order.


For this screening tool, add `--smoothing` to `prepare` to request the existing
LD interface approximation adjusted at the incident pulse's carrier frequency.
Supply `--kernels LD_LIBRARY` to `run` for that plan. Vacuum controls are unchanged.
Check `smoothing_applied` and `smoothing_reference_omega` in the run record.
This is not local mesh refinement. It is off by default and does not guarantee
improved broadband waveforms or metal near fields; check narrow-band response
and grid convergence separately.


### What a saved E/H endpoint verifies

`FDTDFieldStream` stores an E/H endpoint and its connection settings. Loading
checks the schema, endpoint SHA256/layout/dtype/finite values and the relation
between molecular and optical step numbers. Before use it also checks the
actual FDTD input identity, dt ratio and field step, rather than silently
reusing an endpoint from another optical calculation.

An endpoint alone does not restore FDTD or molecular internal state. Use the
`FDTDMolecularState` composite save/restore described below to resume the whole
calculation. Endpoint consistency is distinct from physical interpolation
accuracy or molecular-response convergence.

## Drive a molecule from nonuniform FDTD

`FDTDFieldStream` connects coordinate-grid FDTD E/H to the existing `step_grid_field` input.
The molecular position need not coincide with FDTD nodes. Component-specific Yee interpolation and molecular path integrals run in Fortran.
Hartree is retained; no molecular current or radiation is returned to FDTD.

Prepare `salmonpy-near-eh.dat` in the molecular input directory beforehand. Its Cartesian sampling patch must cover
the full electronic grid, derivative halo and nonlocal-pseudopotential paths, not only the atoms.
Keep origin, spacing, counts, molecular position and integration center fixed.
For streaming, prepare exactly three initial frames and call `GridFieldSeries.write(path, streaming=True)`.
The executable validation must declare `grid_stream.resident_frames=3` and `bounded_storage_exact=true`.
The molecule retains the accepted field and the next two frames. `molecule.grid_storage()` reports their count and frame numbers.
Increasing the update capacity does not increase the three-frame array. Staging candidates and savepoints require additional fixed-size storage.
For a prescribed complete waveform, use `write(path)`; that mode retains N+2 frames.

On the compute node, use prepared `field`, `molecule` and a matching collocated `GridFieldSeries` geometry template:

```python
from salmonpy.near_field import FDTDFieldStream
from salmonpy.examples.nonuniform_molecular_stream import advance
stream = FDTDFieldStream(template, optical_steps=2)
observations = advance(field, molecule, stream, steps=4)
```

Electronic dt is q times optical dt, with integer q. Prime after q optical updates to retain frame 1.
Molecular target n consumes frames n,n+1, following the existing molecular input numbering.
After target n, FDTD is at `field_step_origin+(n+1)*q`. Prepare at least
`field_step_origin+(N+1)*q` optical updates. For a warmed field, specify `field_step_origin`; never relabel old frames.

For MPI, construct `FDTDFieldStream(template, optical_steps=q, comm=comm, root=0)` and call `advance`
on all field ranks in the same order. Root alone supplies the molecule; other ranks pass None.
Field owners sample E/H; only root retains the endpoint sent to the molecule.
For internal molecular MPI, use `MolecularMPIController`. Its optional `grid_storage()` query reports frame numbers and count without propagation or extra per-update communication.
C2H2 checks cover two orbital ranks, two spatial-x ranks, and a 2-by-2 orbital/spatial split. All nine observables, including dipole, electron number and internal energy, match exactly between three-frame and full-waveform inputs, and after saving at update 3 and continuing five updates in new processes.
Rejected infinite staging values preserve frame bounds and update counters; retry with valid data matches the control.
Live nonuniform-FDTD streaming is also checked with two field ranks plus two molecular orbital ranks, and two field ranks plus four molecular orbital/spatial ranks.
With optical dt=0.0015 au, electronic dt=0.003 au and an off-grid molecule, the maximum difference from an independent prescribed-waveform calculation is about 2.5e-13.
After separately saving field, molecule and endpoint at electronic update 2 / optical update 6, new processes directly restore into fresh working directories. Only two remaining electronic and four optical updates are needed, and the result matches the uninterrupted run exactly. Electronic updates during restoration: zero.
Retry after a consumer rejection before staging is checked; this does not imply recovery from general MPI failures or deep numerical errors.

A rejected molecular update retains the accepted stream endpoint. Retry `stream.step(molecule, field)`
without advancing FDTD again. `advance` also stops at the required optical frame, so it can retry the same target.
Recovery of the molecular state itself follows that backend's checked-update/savepoint contract.

### Direct save and restart

Between accepted electronic updates, save all three independent states. Serial example:

```python
field.save_checkpoint("NEW_CHECKPOINT/field")
molecule.save_direct_checkpoint("NEW_CHECKPOINT/molecule")
stream.save_checkpoint("NEW_CHECKPOINT/stream")
# In a new process, directly restore field and molecule as well:
stream = FDTDFieldStream.from_checkpoint("NEW_CHECKPOINT/stream")
observations = advance(field, molecule, stream, steps=4)
```

Endpoint loading runs no calculation. Reattachment checks the FDTD input identity, dt and optical/electronic step numbers.
No old update is replayed to reconstruct the endpoint. MPI field/endpoint operations are collective;
the molecular owner handles its electronic state. This example restores the components individually; use FDTDMolecularState below for joint saving and protected restoration.

C2H2/PZ/fixed-ion checks use an off-grid position and two optical updates per electronic update.
Agreement with the identical prescribed E/H history is a software connection check, not physical optical convergence.

Here comm is the field-group communicator. Do not pass the entire application communicator when molecular workers occupy a separate rank group.

In this one-way calculation, molecular absorption does not attenuate the FDTD field.

The outer MPI E/H request, reply and molecular-result notification use three collectives per electronic update. FDTD halo/iterative reductions and molecular communication are counted separately.

### Use separate MPI groups for field and molecule

Within one job, split the field and molecular communicators. Molecular ranks call
`run_molecular_mpi`; only the field root creates `MolecularMPIController`.
All field ranks call `FDTDFieldStream(..., comm=field_comm)` and `advance` in the same order;
nonroot field ranks pass `None` as the molecule. Do not pass the whole-job communicator
to the stream: molecular ranks do not participate in FDTD aggregation.
The same `advance` helper accepts a single worker or an internal-MPI controller.

The source-distribution validation tool `tools/test_nonuniform_molecular_stream.py`
accepts `--grid 2 1 1 --bounded --molecular-build BUILD_JSON --molecular-decomposition 1 2 2 1 1`
for six ranks: two field plus four molecular ranks. This explicitly runs calculations;
prepare the existing GS, validated executable and MPI library, then run on compute nodes.
Use `--phase save` and `--phase resume` in separate launches. Resume creates a fresh molecular
working directory without overwriting the original outputs. Save at accepted steps; the common API below provides joint saving and protected restoration.

### Save and restore field, molecule and endpoint together

Use `FDTDMolecularState(field, molecule, stream)` as `CheckpointState.field`.
All field ranks call the common checkpoint API in the same order; only stream.root
supplies the molecule and molecular factory. Pause updates at an accepted step.
Mismatched optical/electronic step numbers reject saving.

```python
from salmonpy.near_field import FDTDMolecularState
from salmonpy.fdtd import FDTDState
from salmonpy.checkpointing import CheckpointState, execute_checkpoint, restore_checkpoint
comm = None  # serial; MPI uses the field communicator only
groups = [{"name": "coupled", "role": "field", "ranks": [0]}]
```

For serial use, set `groups=[{"name":"coupled", "role":"field", "ranks":[0]}]`:

```python
bundle = FDTDMolecularState(field, molecule, stream)
live = CheckpointState(field=bundle)
saved = execute_checkpoint(comm, groups, field=bundle.checkpoint_target("NEW_SAVE"))
target = bundle.checkpoint_target(
    "NEW_SAVE", field_factory=FDTDState.from_checkpoint,
    molecule_factory=lambda: model.new_state(dt=stream.dt, position=stream.molecule_position),
)
result = restore_checkpoint(comm, groups, live=live, field=target, saved=saved["compatibility"])
field, molecule, stream = live.field.field, live.field.molecule, live.field.stream
result["previous"]["field"].close()
```

Persist `saved["compatibility"]` as JSON for another launch and supply the same
record on every field rank. MPI uses `ranks=list(range(comm.size))` and a collective
field factory, for example `lambda path: MPIFDTDState.from_checkpoint(path, comm=comm, grid=field.grid)`.
The molecular factory creates a fresh state only; the adapter loads its direct checkpoint.
No electronic or optical updates reconstruct the saved state or endpoint.

Candidates are checked before publishing a single replacement through live.field.
On a handled staging failure, `AtomicRestoreError.original_preserved` is true;
the original three states remain unchanged. Failed candidates are closed, and a fresh
factory can retry. Close the previous bundle explicitly after successful publication.
New save directories only; fatal process/filesystem/MPI loss and factories sharing
mutable resources with originals are outside the guarantee.

An internal-MPI molecular factory requires an independent dedicated solver group
and fresh work directory. One lifetime per group requires another group for retry.
Two field plus four molecular ranks need ten total ranks while one candidate is present;
reserving two candidate groups for failure and retry requires fourteen total ranks.
The source validation tool accepts `--joint`; its internal-MPI resume test reserves
the original molecular group plus two candidate groups.

### Molecular replay-file admission

`salmonpy.isolated-tddft-checkpoint/3` is separate from the crystal replay format. It checks three-component E and nine-component molecular observations against their array layout, step/time, model/settings/executable identity, file bounds, hashes and finite values. A hash-consistent history containing NaN/Inf is rejected before creating a restoration worker.

Admission rejection retains the accepted state and permits retry with repaired files. Failed candidate replay also retains the original worker. These checks apply to replay restoration; they do not certify spatial E/H near-field states, MPI repartition or direct restoration without replay. Use the dedicated persistence entry points for those routes.

### Direct-file admission and restoration candidates

Loading `salmonpy.isolated-direct/1` checks model/settings/executable identity, step number, the layout and finite values of nine observations and E/observation histories, and file inventory/size/hashes. Only then is an independent candidate created. Numerical-state loading and output reconnection must complete before replacing the accepted state. Rejection during candidate loading or output reconnection retains the original worker and permits retry with a valid checkpoint.

The matching calculation program validates the binary numerical arrays. Checking this outer format does not certify arbitrary binaries, compilers, MPI layouts or physical validity.

### Molecular MPI archives and restoration targets

`MolecularMPIController.restore_direct_checkpoint` loads into a fresh group that has not propagated. Before sending load commands, the controller checks schema, input/executable identity, the saved five-axis decomposition and rank count, step, rank-owned numerical-file inventory/hashes and output filenames. Supported layout changes select the dedicated redistribution operation.

This function alone does not promise rollback of a group after a load failure. Do not continue updating a partly restored group; create a fresh one. To retain an active calculation during joint restoration, use the coupling checkpoint interface with a factory that creates an independent molecular group. Keep the original until all candidates succeed; close a failed candidate and retry with another fresh group. Controller-side archive admission alone does not certify arbitrary layouts or multi-node operation.

## Executable validation records and near-field capabilities

`load_isolated_runtime` binds the molecular executable hash to its base validation record. This applies to the separate-process executable entry, not the `build.json` used by the shared-library molecular MPI entry. Base evidence covers the current protocol, independence, persistence and bounded errors. Loading starts no calculation.

| Requested capability | Supplemental record |
|---|---|
| `native_near_field=True` | `native_near_field` |
| Spherical-harmonic scalar potential | `solid_field` |
| Expanded spatial E/H | `near_eh` |
| Direct-grid E/H | `grid_eh` |
| Streamed grid E/H | `grid_stream`; compact storage also needs evidence for three resident frames |
| Charge-density readout | `charge_density` |
| Orbital magnetic readout | `orbital_magnetic` |

Evidence must match the prepared E/H representation; expansion evidence cannot authorize direct-grid input. Supplemental records are checked inside the base record, and malformed known sections are rejected. A uniform-E base record need not contain every optional capability.

These records describe results from a trusted validation process. Their loader does not remeasure errors, authenticate evidence independently, or certify the user's molecular/near-field convergence. Correct records can be reloaded; review actual calculation and persistence evidence together with the requested conditions.

MolecularMPIController.clock generates a molecular-clock/1 report from the accepted step; it is not field input. step_grid_field checks the next molecular step n, its two field frames n,n+1 and dt before transfer. It neither silently shifts the input time nor changes solver state when the returned report is edited.

The one-way MPI sample molecular_fdtd_mpi_response uses one-way-molecular-mpi/1 restart metadata. Field rank count, LD selection, capacity and calculation library must remain unchanged; the molecular checkpoint reader checks supported molecular repartition. This sample returns no molecular current to FDTD and performs neither molecular radiation nor own-vacuum subtraction. Passing configuration admission does not guarantee rollback of all states after a failure partway through aggregate restoration.

FDTDMolecularState bundles coordinate-grid FDTD and a molecular one-way stream using fdtd-molecule-stream/1. Restoration checks stream settings and field/molecular step numbers. Restore factories must create independent states rather than return the original field or molecule. Candidate-preparation or counter-check failure preserves the original bundle. This differs from the dedicated MPI sample format one-way-molecular-mpi/1 and adds neither radiation nor feedback.

## Molecular B3LYP: uniform electric field and direct restart

Fixed-ion, spin-free B3LYP molecules can be driven by a uniform electric field.
Ordinary fourth-order Taylor propagation (`middlepoint`, `n_hamil=4`) is the baseline;
predictor–corrector is optional. Match the GS and RT functional. Use a validation
record bound to the executable and exact functional. A PZ record does not authorize
B3LYP; a B3LYP record does not validate spatial fields or internal MPI.

```python
from salmonpy.isolated_tddft import load_isolated_runtime, IsolatedTDDFTInitialState

runtime = load_isolated_runtime("/path/to/salmon", "/path/to/verification.json")
with IsolatedTDDFTInitialState.from_salmon(
    "saved-input-bundle", "rt.inp", runtime=runtime, max_steps=1000, threads=2
) as model:
    with model.new_state(dt=0.02) as state:
        result = state.step([1e-4, 0.0, 0.0])
        state.save_direct_checkpoint("new-checkpoint")
    with model.new_state(dt=0.02) as resumed:
        resumed.restore_direct_checkpoint("new-checkpoint")
        result = resumed.step([0.0, 0.0, 0.0])
```

Replace paths, fields, timestep and capacity with your conditions. Include
`data_for_restart/` and pseudopotentials in the input bundle. Restart with the same
input, executable, timestep and capacity, supplying fields from the next update.
Restoration performs no propagation replay; a new process still initializes.
`worker_statistics()['updates']` reports propagation updates after restore.
Results include dipoles, electron number and internal energy when available.
The numerical values above are not convergence recommendations.

## Internal MPI for molecular B3LYP

Fixed-ion, spin-free B3LYP molecules driven by a uniform electric field support
orbital MPI decomposition. The caller launches MPI and passes a molecular group
to `run_molecular_mpi`, with `MolecularMPIController` on the control rank. Do not
nest MPI launchers. Decomposition order is `(k, orbital, x, y, z)`; two electronic
ranks use `decomposition=(1, 2, 1, 1, 1)`. With one control rank the total is three.
Use the matching shared library's `build.json`, rather than a separate-process
executable or its validation record.

Match `xc='b3lyp'`, saved GS, isolated FT Coulomb and ordinary Taylor4 conditions.
The existing field interface requires an initialization field file and the two
frames passed to `step_grid_field`. For a uniform electric-field test, use spatially
constant E and zero H, or zero grid fields with `E_extra`. This does not validate
B3LYP spatial gradients or magnetic response.

Use `save_direct_checkpoint`, end the calculation, and call
`restore_direct_checkpoint` in a fresh group with identical input, library,
timestep, capacity and orbital layout. Continue from the next update and inspect
`worker_statistics()['updates']` for the restore propagation count. Spatial MPI and molecular-group restart with a changed decomposition are described below.

Each rank retains its local orbitals and ACE columns; exchange pairs are shared
within the molecular group. The orbital-only route retains full-source temporaries and full-grid FFT buffers.
Spatial decomposition uses the distributed FFT below. Initialization memory also remains. Total process memory is
not guaranteed to decrease in inverse proportion to the rank count.

## Spatial MPI and distributed FFT for molecular B3LYP

For a large molecular box with few orbitals, partition space instead of orbitals.
Use the same `run_molecular_mpi` / `MolecularMPIController` interface:

| Electronic layout | decomposition | Launcher ranks including one controller |
|---|---|---|
| Two z domains | `(1, 1, 1, 1, 2)` | 3 |
| Two y and two z domains | `(1, 1, 1, 2, 2)` | 5 |

The verified profile is fixed-ion, spin-free B3LYP under a uniform electric field,
with ordinary Taylor4, `method_poisson='ft'`, `yn_ffte='n'` and `yn_fftw='n'`.
The last two flags select the Hartree implementation; exchange selects its
separate distributed FFT from the spatial layout. Mixed orbital/spatial MPI is described below. Spatially varying fields, magnetic response and SOC are not certified for B3LYP here.

Data is redistributed between electronic domains and the zero-padded FFT slabs.
Orbitals and ACE factors retain local grid rows. Both complex FFT arrays and the
Coulomb coefficients are distributed across spatial ranks. The Hartree term and
the Coulomb coefficients are not changed by this partitioning.

Each doubled grid dimension must be divisible by the spatial rank count, contain
only prime factors 2, 3 and 5, and be at most 4096. These are implementation limits,
separate from available memory. Unsupported inputs are rejected at initialization;
grid counts are never silently changed. Recheck physical spacing and convergence
when selecting a different grid.

Direct restart uses a fresh molecular group. See the final section when changing its layout.
Save with `save_direct_checkpoint`, terminate, then use
`restore_direct_checkpoint` and continue from the next update. FFT workspaces are
prepared in the fresh group; electronic propagation history is not replayed.

In the short C₂H₂ comparison, per-electronic-rank peak RSS was about 237 MB with
one rank, 196–202 MB with two domains and 180–183 MB with four domains. These are
process-lifetime maxima, not a simultaneous job-wide peak. Restart candidates
also require memory. Initialization and auxiliary grid arrays prevent inverse-rank
scaling of total process memory.

## Combined orbital/spatial MPI for molecular B3LYP

Use the same interface and decomposition tuple to partition both axes:

| Electronic layout | decomposition | Launcher ranks including one controller |
|---|---|---|
| Two orbital × two z divisions | `(1, 2, 1, 1, 2)` | 5 |
| Two orbital × two y × two z divisions | `(1, 2, 1, 2, 2)` | 9 |
| Four orbital × two z divisions | `(1, 4, 1, 1, 2)` | 9 |

Exchange pairs are assigned to orbital groups and evaluated by distributed FFT
within each group. Contributions are reduced directly into the owning orbital
columns. Wavefunctions, ACE factors and retained source copies store only local
spatial rows and orbital columns. Unequal orbital ownership is supported.
Apply the preceding FFT grid conditions to the spatial rank count, not the total
electronic rank count.

Direct restart also supports the layout changes described below. Short C₂H₂
tests with four/eight electronic ranks produce bit-identical observations and
normal output streams after restart, with zero propagation replay. This covers
fixed ions, scalar B3LYP, uniform E and ordinary Taylor4. It does not validate SOC or spatially varying B3LYP fields.

For this small molecule, per-rank peak RSS was about 197–200 MB for orbital 2×space2
and 181–184 MB for orbital 2×space4, versus about 228 MB in the contemporaneous
one-rank run. Orbital 4×space2 used about 203–208 MB. Layout affects memory even
at the same total rank count. Spatial FFT buffers and initialization memory
remain, so increasing orbital divisions does not imply inverse-rank scaling of
total process memory.

## Molecular B3LYP direct restart with a changed MPI layout

Use molecular-group checkpoints from `MolecularMPIController.save_direct_checkpoint`.
Changed-layout restart is also verified for responses initialized from imported,
retained GS. In each new job, import the same immutable GS bundle on the target
group, start a fresh response on that group and restore the checkpoint. This
does not move a live GS handle between communicators.
The one-electronic-rank case uses this same entry and format. Keep physical inputs,
calculation library, dt and capacity identical; create a fresh molecular group
with the new `decomposition` and corresponding electronic rank count. Then call
`restore_direct_checkpoint` and continue from the next saved update.

For example, move `(1, 2, 1, 1, 2)` with four electronic ranks to
`(1, 2, 1, 2, 2)` with eight. Include the controller when choosing launcher ranks.
Tests cover 1↔4, 4↔8 ranks, z-to-x domain changes and transitions between
orbital 2×space4 and orbital 4×space2, including unequal orbital counts.

Wavefunctions, density and potentials, together with ACE factors and retained
source columns, are redistributed to the new ownership ranges. No interpolation
or elapsed propagation is performed. Fresh processes still initialize normally;
the import itself installs the saved exchange state without rebuilding it.
`worker_statistics()['updates']` should report zero propagation updates at restore.

MPI layout changes alter reduction order, so compare with tolerances. In the short
C₂H₂ tests, the largest observation difference from continuous execution using the
new layout was about 8.7e-14. Normal output files also pass numerical comparison;
byte equality is not required. Import holds a fresh state candidate plus one old
rank file at a time, and needs more memory/I/O than normal stepping.

This covers fixed-ion, scalar B3LYP with uniform E and ordinary ACE. The comparison
is for the molecular group, not a new validation of a joint FDTD/molecule restart.

## Selecting VWN3 or VWN5 explicitly

Select the functional in `&functional`: `xc='b3lyp'` is the standard choice,
`xc='b3lyp3'` selects VWN3 and `xc='b3lyp5'` selects VWN5.
For production calculations, prepare the GS with the selected functional and
preserve that input at restart. The separate-process interface also needs a
validation record matching that functional and executable.

Both variants were compared between one electronic rank and a four-rank
orbital 2 × spatial 2 layout, with fixed ions, unpolarized states, uniform E and
ordinary Taylor4. Same-layout restart reproduces observations and normal output
streams exactly. A 4→1 rank restart agrees within tolerance, with zero replay of
elapsed propagation. Retrying a valid checkpoint after a failed read also agrees.

This short connection test starts both variants from the same existing initial
orbitals. It does not establish functional-specific GS or optical convergence.
Agreement between VWN3 and VWN5 in this unpolarized case does not establish
equivalence for magnetic systems. SOC, spatially varying fields, magnetic
response and joint FDTD restart are outside this comparison.

## Transfer a retained molecular GS directly to electric-field response

`NativeGSState.run_molecular_mpi(...)` copies orbitals and occupations from a
GS held in memory, then evolves the copy under fields supplied by a
`MolecularMPIController` on a separate MPI rank. No intermediate GS bundle is
written or read. The original GS remains available after response completion.
The crystal `gs.tddft_model(...)` interface is A-driven; do not use it for molecules.

Before execution, prepare a new shared working directory and its
`salmonpy-near-eh.dat`. For uniform E, write zero E/H with `GridFieldSeries.write`
and supply each uniform field through controller
`step_grid_field(..., E_extra=E)`. Match the initialization file's dt and frame
count to the controller's dt and capacity. Do not copy GS files or old outputs
into this directory.

```python
# Electronic rank holding the GS; blocks until the response calculation closes.
gs.run_molecular_mpi(
    control_comm,
    controller_rank=controller_rank,
    work_directory=molecular_work,
)
```

The controller uses the existing `MolecularMPIController` with the same work
directory and `decomposition=layout`, where layout is
`(1, orbital_ranks, x_ranks, y_ranks, z_ranks)`, matching the GS group and backend. Set dt and capacity on the controller. Include the electronic
group plus the separate controller in the launcher allocation.
This entry does not launch processes, initialize/finalize MPI or change the
host's current directory.

The profile is fixed-ion, unpolarized B3LYP/VWN3/VWN5 with a matching calculation
library. Retained-GS transfer covers orbital, spatial and mixed MPI under uniform E.
Molecular SCF remains single-rank; existing GS import and response can use the
same distributed group. Moving a GS held on one rank into a different MPI group
is outside this entry's scope.
For direct molecular restart, import the same GS on the target group and start
a fresh response with matching inputs, library, dt and capacity, then call
`restore_direct_checkpoint(...)`. The group/decomposition may differ from the
saved response. Elapsed propagation is not replayed. The source identity binds
the input and GS-file hashes, material ID and library, independently of local
MPI ownership and floating-point reduction order.

### Hold existing GS across MPI ranks

Load and evolve on the same electronic group. The caller supplies a context whose
`solver_comm` size equals the product of the entries in `layout`.

```python
from salmonpy.native_gs import NativeGSBackend

backend = NativeGSBackend(build_record, shared_work_root,
                          decomposition=layout)
with backend.open(context) as session:
    with session.load(gs_bundle, input_file="input.inp", material_id="molecule") as gs:
        gs.run_molecular_mpi(control_comm, controller_rank=controller_rank,
                             work_directory=molecular_work)
```

Import reads existing GS data without SCF or modifying its wavefunction files.
Imported `info.converged` is `None`, meaning unknown: inspect provenance and SCF
residuals separately. References through links are accepted; cyclic references
and files changing during preparation are rejected.

Each rank holds its assigned orbitals. In the six-state C₂H₂ test, one rank holds
six orbitals, two ranks hold three each, and four ranks hold one or two each.
Density and grid work arrays remain replicated, so total memory need not scale
inversely with rank count. For direct restart through this entry, prepare a fresh
response from GS held in the target decomposition. Continuing SCF from an imported
read-only GS and directly restarting TDDFT are distinct operations.

Examples combine orbital and electronic real-space splits as follows. Include
the separate controller in addition to the electronic ranks below.

| Electronic split | layout | Electronic ranks |
|---|---|---:|
| x split 2 | `(1, 1, 2, 1, 1)` | 2 |
| y/z split 2 each | `(1, 1, 1, 2, 2)` | 4 |
| orbital 2 × z2 | `(1, 2, 1, 1, 2)` | 4 |
| orbital 2 × y2 × z2 | `(1, 2, 1, 2, 2)` | 8 |

The FFT grid requirements are the same as in the spatial-MPI/distributed-FFT
section above. Standard B3LYP was checked with x/y/z2, y×z4 and mixed4/8 ranks.
VWN3/VWN5 were checked with z2 and y×z4. Direct restart into a fresh response
with the same layout reproduces continuous observations and normal outputs exactly.

Spatial MPI also distributes grid values and exchange FFT arrays. Halo regions
and replicated metadata remain, so whole-process memory need not scale inversely
with rank count.

Retained-GS changed-layout checks cover electronic 1↔4, 4↔8, z→x, and
VWN3/VWN5 spatial 4→orbital 2. Compare against target-layout continuous runs
within tolerance rather than requiring bit equality across decompositions.
The manual driver `tools/test_molecular_memory_gs_mpi.py` accepts
`--resume-from PRIOR_OUTPUT --verify-read-retry` to test a prior run's saved
state and native read-error retry. Both runs must use the same source bundle,
material ID, library, dt, capacity and driving history. No old checkpoint
identity conversion is performed.

### Connect homogeneous LD/FDTD fields to a B3LYP molecule

Use `FDTDFieldStream` and `MolecularMPIController` to supply the electric field
from LD/FDTD to a B3LYP/VWN3/VWN5 molecule. The verified scope is spatially uniform
E, H=0, fixed ions, scalar orbitals and one-way coupling. Molecular current is not
returned to FDTD. This does not validate strongly varying near fields or magnetic
response with B3LYP.

The common `FDTDMolecularState` save/restore includes the field, LD, electronic
state and transfer endpoint. With two field ranks and two molecular orbital
ranks, optical dt=.0015 au and electronic dt=.003 au, save at electron step 2 /
optical step 6. A separate launch directly restores and computes only the remaining
two electronic/four optical updates. Independent prescribed-waveform response,
field arrays, all nine molecular observations and ordinary output files agree
with continuous execution. An injected failure after a candidate's electronic
load preserves the original field, step counters and observations; valid retry
agrees. Arbitrary MPI failure recovery is not implied.

The source manual test `tools/test_nonuniform_molecular_stream.py` accepts
`--uniform-electric --joint --bounded --grid 2 1 1
--molecular-build BUILD_JSON --molecular-decomposition 1 2 1 1 1`.
Supply `- -` for the unused worker/validation positional arguments in this MPI
library route. `--phase save` uses six ranks including an independent molecular
control; `--phase resume` uses eight including the original molecular group and
two restore candidates. Explicitly launch this manual test on computing resources;
it is not automatic execution on a management node. Physical convergence remains
separate.

#### Start the FDTD connection from retained GS

Within the same uniform-E, H=0 scope, each electronic group can load its GS with
public `NativeGSSession.load` and start the response through
`gs.run_molecular_mpi(...)`. Prepare only the initial E/H input in the response
directory; do not copy `data_for_restart` there. The field-side
`MolecularMPIController`, `FDTDFieldStream` and `FDTDMolecularState` APIs are unchanged.

B3LYP/VWN3/VWN5 fields and molecular observations exactly match the saved-GS-file
initialization route. Separate-launch joint restart, retry after an independent
candidate-load failure, and byte-identical ordinary output streams are checked.
Source GS arrays/metadata and live MPI resource counts are preserved. Close the
response before its GS and session when finished.

Add `--retained-gs` to the manual test above. Each new electronic group reads
the original GS, without a new GS calculation or replay of elapsed propagation.
This does not certify concurrent GS evolution or spatially varying B3LYP near fields.

### Supply an electric-field gradient to B3LYP

`MolecularMPIController.step_grid_field` also supplies spatial electric fields
to B3LYP. The first verified case uses fixed ions, scalar orbitals, H=0 and
`E(r,t)=t*(e0+G*r)` with a symmetric gradient matrix G. Here r is measured from
the molecular center. The Fortran path integral produces electron external
energy `t*(e0.r + r.G.r/2)` in the ordinary local potential. A/c remains zero;
this electric-only test does not exercise magnetic nonlocal phases. Hartree and
ordinary ACE exchange follow their existing paths.

C2H2/B3LYP tests place the center off the field sample grid. The same linear
field represented by 2^3 or 5^3 samples gives responses within 3.6e-15. This
checks field representation, not electronic-grid or general near-field convergence.
Electronic 1, orbital 2 and orbital 2×spatial 2 responses agree, including a direct
orbital 2→orbital 2×spatial 2 restart and retry after a truncated checkpoint is
rejected. Zero gradient reproduces the existing uniform-E drive within 1.4e-17.

The source tool `tools/test_molecular_timing_mpi.py grid` accepts
`--electric-gradient Gxx Gxy Gxz Gyx Gyy Gyz Gzx Gzy Gzz`, before multiplication
by time. Set sampling and molecular position through `--field-counts Nx Ny Nz`,
`--field-origin X Y Z`, `--field-extent Lx Ly Lz` and `--position X Y Z`.
The symmetric-matrix/H=0 condition belongs to this analytic audit option, not a
new restriction on general field inputs. Actual propagation remains in Fortran.

This evidence covers a prescribed electric gradient. Strongly nonlinear
nanostructure near fields, spatial H, bidirectional B3LYP feedback and explicit
VWN3/VWN5 gradient response need separate checks.

### Supply strongly varying E and H to B3LYP

`MolecularMPIController.step_grid_field` supplies spatial E/H to B3LYP. A
prescribed exponentially decaying evanescent field was checked for fixed-ion,
spin-free C2H2, including orbital magnetic response. E and H come from the same
analytic vacuum Maxwell solution, with decay length 2 bohr; neither is replaced
by a uniform field or a linear gradient. In the molecular vacuum B=H. This is
not a spin-Zeeman or SOC check.

Existing Fortran routines perform path integration, scalar-potential/A/c
construction, kinetic and nonlocal-projector coupling, ordinary ACE exchange,
propagation and direct persistence. Hartree is retained. Same-layout restart
loads saved magnetic coefficients directly. Changed-layout restart constructs
coefficients on the new owned domain from saved fields, without replaying
elapsed electronic propagation or repeating GS calculations.

Electronic 1, orbital 2 and orbital 2×spatial 2 controls, same-layout restart and
2→4-rank restart agree. A single truncated rank-owned file is collectively
rejected; the fresh state survives and correct retry agrees. Normal and resumed
trajectories agree. Inputs, measured errors and comparison
figures are recorded separately; arbitrary MPI failure recovery is not implied.

The source analytic-audit input is
`tools/demo_assets/molecular-evanescent-audit.json`. Set amplitude, inverse decay
length, frequency, phase, field axes, field sample grid, molecular position,dt
and step count there. Sample-node counts 49/97/193 are not electronic grid counts.

```sh
# Explicit launch on computing resources: one controller plus two orbital ranks.
mpiexec -n 3 python tools/test_molecular_nonlinear_mpi.py \
  BUILD_JSON EXISTING_C2H2_BUNDLE NEW_OUTPUT \
  tools/demo_assets/molecular-evanescent-audit.json \
  --field-counts 97 2 97 --decomposition 1 2 1 1 1
```

Add `--stop-after 3` to save and exit; use a new output directory and
`--resume SAVED_OUTPUT` in a later launch. For four electronic ranks, launch five
processes and pass `--decomposition 1 2 1 1 2`. `--no-magnetic` is a diagnostic
H-off control, not another complete Maxwell solution. `--verify-read-retry`
tests a damaged copy and valid retry. The specified existing GS is reused.

This eight-update campaign verifies analytic field transfer, interpolation,MPI
and direct restart. Physical spectra,electronic-grid/dt convergence,an actual
nanostructure-FDTD comparison and bidirectional coupling remain separate, as do
explicit VWN3/VWN5 campaigns with this same field.

Use `controller.orbital_magnetic_response()` to obtain orbital magnetization.
Save its array together with the returned origin and grid spacing. This query
does not advance time. The response is defined by the Hamiltonian derivative
with respect to H and excludes spin magnetization. Enable
`observe_orbital_magnetization` in the audit input to query the final accepted
update and save the array, geometry and step in `orbital-magnetization.npz`.

For multiple waveforms from one saved GS in one MPI job, see [molecular batches](PREPARATION.en.md#batch-molecular-e-responses-from-a-saved-gs). The adapter supports scalar PZ/B3LYP-family uniform-E responses.

With a matching calculation library, PZ also imports a retained GS through NativeGSSession.load and supplies it to run_molecular_mpi without SCF or per-response GS copies. The new PZ evidence covers uniform E and two orbital ranks, including independent/batch responses. It does not extend the B3LYP-family repartition/checkpoint validation described above.

For fresh scalar molecular SCF call
`NativeGSBackend.for_molecule(build, root, context, model)` collectively
and open the returned backend with that context. The largest compatible
orbital divisor wins, with remaining ranks assigned to space. The planning
budget uses half the detected host capacity divided by local ranks, taking
the minimum across ranks. Use `workspace_bytes_per_rank` to cap the estimate.
FFT, orbital and halo estimates guarantee neither peak RSS nor best timing.
Explicit `decomposition` overrides planning and remains subject to validation.
