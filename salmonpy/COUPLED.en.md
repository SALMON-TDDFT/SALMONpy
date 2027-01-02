# Couple electronic calculations and light propagation from Python (MPI, experimental)

[日本語](COUPLED.md)

Feed the current produced by electrons back into FDTD to calculate the interaction
between light and matter. Python advances both calculations one step at a time.

Split one MPI job into processes responsible for the electromagnetic field and
processes responsible for electronic states. Each material group's k-point,
orbital and real-space parallelism stays within that group. The field group also
manages the LD states. No additional `mpiexec` is started during the calculation.

A macro point is a location on the electromagnetic grid where a material response is calculated. Start with one material and one macro point per material group. To use the same
material at several points, continue to model sharing; to handle different
materials in one group, continue to model registration. The conditions are listed below.

Use `salmonpy.coupled.NativeEHField` for the field, `NativeTDDFTMaterialProvider`
and `NativeTDDFTBackend` for the electrons, and `CoupledStepper` to connect them.
These are API names. Use `TDDFTResponseBackend` or ordinary FDTD execution when
each calculation should run in a separate process.

## Find the instructions for your task

| Goal | Read |
|---|---|
| Try an electronic calculation coupled to FDTD | [Preparation](#preparation-and-resources) → [Example](#sample) |
| Build layers from material IDs, order and thickness | [Layer setup](#assemble-ordered-layers-before-launching-mpi) |
| Use the same material at several points | [TDDFT](SHARED_TDDFT.en.md) or [fast HSE](SHARED_HSE.en.md) |
| Use different materials in one MPI group | [TDDFT model registration](TDDFT_REGISTRY.en.md) or [HSE model registration](SHARED_HSE.en.md) |
| Save/restart or retain the previous state after failure | [Checkpoints](CHECKPOINTING.en.md) or [failed time steps](NATIVE_STEPPING.en.md) |

## Choose how many calculation states to create

Choose the electronic-calculation entry by the number of states and material inputs.
The names below are Python methods.

| Goal | Entry | State handling |
|---|---|---|
| Start with one material and one point | `backend.create_state(...)` | This method allows one initialization per process |
| Apply different pulses or use several points for the same material | `backend.open_model(...)` → `model.new_state(...)` | Create independent states from shared material inputs |
| Use different material inputs in one MPI group | `backend.open_registry(...)` → `registry.open_model(...)` | Retain inputs per model and call them sequentially in the same group |

Operate the states sequentially from the main thread; this does not enable concurrent
calls from multiple threads. Check each dedicated guide and calculation library for
supported functionals, symmetry and MPI decompositions. Each field process can initialize
one FDTD field successfully. Retrying failed initialization is possible only for errors the library can recover from.

## Choosing dimension and response model

Choose FDTD dimension from geometry, illumination and the requested observables. Using TDDFT imposes no one-dimensional preference or restriction. In 3D FDTD, place TDDFT points only where needed and use LD or other appropriate models elsewhere.

Cost depends on the number of independent TDDFT point states and each point's electronic grid, bands, k sampling and duration, rather than field dimension alone. Many TDDFT points can require substantial computation and memory; take this into account when estimating resources. One-dimensional propagation or layered structures are options when physically appropriate. Macro propagation dimension is distinct from microscopic electronic dimensionality.

SBE and user-written current solvers are also options, subject to their physical validity, independent point-state ownership and A/c-to-charge-current-density contract. Do not replace requested TDDFT or reduce the user's geometry to 1D merely because the field is three-dimensional. The ordinary mixed sample couples SBE to FDTD E/H updates; it does not automatically reduce dimension.

The current 40³-grid/two-TDDFT-point sample tests the connection; material convergence
and transversely uniform 1D multilayer implementations are separate questions.
Simply reducing transverse grid counts to one does not implement a 1D solver.

## Preparation and resources

First establish intent, total memory allowance and CPU concurrency. The standard
sample uses two field ranks plus two two-rank material groups: six ranks and two
electronic states. The sample was measured with one OpenMP/BLAS thread per rank; choose threads within the authorized CPU budget and count them in it. The mixed sample offers uncertain memory estimates and measurements; excess only warns. Measure a small GS before scaling.

Explicitly build a **shared library against the MPI managed by the calling program**. Portable serial runtimes
and the communication-only bridge cannot substitute for it. Nothing builds on import.
The current build route targets macOS/Linux and GNU-compatible compilers.

```sh
python tools/prepare_salmon_runtime.py NEW_SOURCE
python tools/build_embedded_tddft.py NEW_SOURCE NEW_BUILD --jobs 2 \
  --cmake-arg=-DCMAKE_Fortran_COMPILER=mpifort \
  --cmake-arg=-DCMAKE_C_COMPILER=mpicc \
  --cmake-arg=-DBLA_VENDOR=OpenBLAS \
  --cmake-arg=-DOPENMP_FLAGS=-fopenmp \
  --cmake-arg=-DCMAKE_BUILD_TYPE=Release \
  --cmake-arg='-DCMAKE_Fortran_FLAGS_RELEASE=-O2 -ffree-line-length-none -fallow-argument-mismatch'
```

Resolve compiler/BLAS locations for the calling program. The C wrapper must accept the selected
OpenMP flags too. The tool enables MPI/PIC, audits sources and objects for forbidden
eigensolvers, and records library SHA256, source hashes and commands in `build.json`.
Tools also ship under `salmonpy/_runtime_source/tools`; locate them with
`importlib.resources.files('salmonpy').joinpath('_runtime_source')`.

mpi4py and the library must use the same MPI. This calling program-specific library is not a
portable wheel runtime. Request a Libxc-enabled build explicitly if needed; current
inner-decomposition numerical validation covers PZ and TB-mBJ.

## Sample

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 6 python -m salmonpy.examples.mpi_coupled_tddft \
  NEW_BUILD/build.json GS_BUNDLE RT_INPUT NEW_OUTPUT
```

The self-contained `GS_BUNDLE` contains saved GS records, relative pseudopotentials
and the RT input named by `RT_INPUT`. Match GS functional/grid/settings. The loader
does not run DFT or convert restart formats. `NEW_OUTPUT` must be a new location on
a filesystem shared by all members of each group.

The sample uses a 40³ field grid and two adjacent electronic macro cells with an
artificial pulse. It is a connection example, not converged film optics. Using
`--field-ranks 1 --material-ranks 2` requires five total ranks. Inner decomposition
is `(k, orbital, x, y, z)` and its product must equal material-group size; choose
counts compatible with the actual k points, bands and real-space grid. The sample
splits orbitals.

Providers and response calculation implementations in `MaterialBinding` remain replaceable user objects.
Loading/preparing material data is separate from A-to-J physics. Return physical
**charge-current density**, avoiding double conversion of electronic-current sign.
Group collectives use the supplied `solver_comm`.

## One-rank Multiscale1D with distributed TDDFT

`CoupledStepper.from_multiscale(context, bindings, field=None)` connects a Python
`Multiscale1D` state to the same material groups. Construct the field state with
`model.new_state(dt=dt, steps=steps)` on the single field rank; pass `None` on
material ranks. All ranks call the factory and then `step()`. Material cells
1 through N map to `context.plan.point_ids` in that order. Two independent
material groups may prepare the same GS; each owns its own evolving state.
One field rank plus two two-rank material groups requires five MPI ranks.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 5 python -m salmonpy.examples.mpi_multiscale_tddft \
  NEW_BUILD/build.json GS_BUNDLE RT_INPUT NEW_OUTPUT --material-ranks 2 --steps 400
```

Use `--material-ranks 1` with three total ranks. The sample uses two material
cells, spacing 5 a.u., vacuum (300, 50), dt=0.02 a.u. and a z-polarized artificial
pulse. Its orbital decomposition must fit the supplied GS. `response.json`
contains endpoint A/j histories and time declarations, `field.npz` contains the
whole-grid A history including t=0, and `communication.json` contains measurements.
Outputs are not restart files. The sample does not build or prepare a GS.

The factory checks material-site A(0) before creating calculation states. A nonzero
value is rejected with its point/value: increase the left vacuum cells or delay
the incident pulse. Incident A in vacuum may be nonzero. Do not silently zero
material A(0) or substitute an initially illuminated GS. This first connection
supports only zero initial material A and one solver initialization per process.

The update remains previous j → Multiscale1D field step → new A → material step.
Initial feedback is zero. Both clocks are at n·dt (offset 0); the E/H half-step
adapter does not apply. `step()` returns point-ordered `A_over_c` and `J_charge`
on the field rank. Keep the original field state to read its `grid_A` and
`grid_E`; the latter retains its centered-difference time (n−1)·dt.
Each returned frame declares `E_time`: Multiscale1D's centered E is at
(n−1)·dt while A is at n·dt; FDTD updates of E and H reports E at n·dt. Do not align E and A
by array index alone. `coupled.response.initial_current` is a point-ID dictionary
of physical t=0 currents; a custom state that does not expose one gives `None`.
This observable is separate from zero initial field feedback. The sample records
it as `initial_current` in `response.json`.
Setup shares a compact byte representation of all points. Each rank builds and
caches the full dictionary on first access, without MPI communication. If the
dictionary is only needed for output, read it on the writing rank alone.

Close `coupled.response`, then `coupled.field` where present, then the Python
context. A failure after evolution invalidates the coupling; this is not a
cross-group atomic transaction or a restart checkpoint.

Call `coupled.response.communication_report()` collectively for per-rank
communication measurements. A distribution and current collection are measured
separately from material execution; these elapsed times can include waiting for
other ranks and must not be interpreted as pure network latency. A timing failure
is a measurement failure, not evidence of a failed calculation. Report unavailable
measurements explicitly. Single-calling program timings do not establish multi-node scaling.

Acceptance compares full-grid A and each material point's j against two-point
SALMON Weyl multiscale output, alongside serial-worker and rank-count parity.
A synthetic GS checks the interface/update order, not physical convergence.

## Field times and grid positions

The new scheme is `salmonpy.eh-centered-current/1`. It is a different discretization
from the Weyl multiscale path; bitwise equivalence between those schemes is not
claimed. FDTD updates of E and H ordering and incident-source evaluation times are retained.

| Quantity | Field clock |
|---|---|
| E after update n; solver saved E/H (H is time-averaged) | n·dt |
| New A and J; raw updated H | (n+1/2)·dt |
| Previous J consumed by E update | (n−1/2)·dt |

Electronic local time zero corresponds to field time dt/2. Initial E, H, A and
feedback J are zero. A nonzero computed initial GS current does not replace that
initial feedback. The sequence is previous J → FDTD updates of E and H update → A update →
TDDFT J update. `A_new = A_old − dt * S(E_n)`; crystal drive is always A/c.

This table is declared in `salmonpy.time/2` form (`NativeEHField.timing`: j in at
offset ½ with lag 1 and t=0 unused, A out at offset ½). `CoupledStepper` gathers
every point's matter declaration over MPI, places it on the electronic clock
(field clock + ½, `ELECTRONIC_CLOCK_OFFSET`) and rejects mismatches before the
first step; `stepper.timing` and `response.json` record both. See
[FIELDS.en.md](FIELDS.en.md).


With integer k counting dt/2, old A/psi/J/raw H have k=2n-1, E(n) and centered H(n) have k=2n, and new A/psi/J/raw H have k=2n+1. FDTD consumes previous J at 2n-1; midpoint TDDFT uses the mean of old/new A. Since A_new-A_old=-dt*S(E_n), both use the same midpoint2n.

Crystal TDDFT uses the same midpoint A for the kinetic operator and nonlocal projector phase during propagation, then switches both to endpoint A before current/energy evaluation. See [A and observation step numbers](SHARED_TDDFT.en.md#crystal-tddft-a-and-observation-step-numbers). The prescribed-A propagation is unchanged; observations previously evaluated at inconsistent A values are corrected.

Current molecular one-way E/H input uses the same electronic clock correspondence. A two-frame transfer does not mean two half-step propagations. See the [molecular step table](ISOLATED_TDDFT.en.md#half-steps-and-update-numbers).

S matches solver observation collocation: Ex averages edges `(i,j,k)` and
`(i−1,j,k)`; Ey/Ez use the corresponding previous y/z edge. Deposit J using S transpose,
half to each corresponding edge. Each macro point represents one uniform grid-cell
volume, so no extra volume multiplier applies. Each field rank adds only to edges it owns.

Coupled points stay at least ten cells from boundaries and clear of the incident
source plane/support and nonvacuum constitutive edges. The surrounding 3³ background
cells must be vacuum. LD may occupy other regions.


## Advance light more often than electrons

Set the same `sampling` value on every rank constructing `FieldSubcycledStepper`.
The default `dynamic` checks for field observers once per electronic step.
Fixed `electronic-endpoint` or `per-optical-step` sampling skips this check.
Passing a field callback with `electronic-endpoint` causes the detecting rank to
report the error and abort the MPI job in the standard unprotected performance path.

When the initial physical current is known, explicitly pass `initial_current=response.initial_current` on every rank. Supply one finite three-component current for every plan point ID. The first field update uses these values, without background subtraction or an invented preceding current. Omitting the argument starts with zero current. This argument is for fresh construction; use the checkpoint interface to restore saved states.

`CoupledStepper` is the equal-step interface. Use
`FieldSubcycledStepper(response, field, field_steps=m)` for m field updates per
electronic update. Set electronic step delta_t=response.dt and field step
Delta_t=field.dt with the explicit integer ratio delta_t=m*Delta_t. Field-local
LD advances at each field step; external electronic states advance at delta_t.

Each cycle advances the field m times, sends A, advances the electrons once, and receives the new charge current. Choose `current_policy`; omitting it selects linear extrapolation:

- `"hold-last-accepted"` (explicit comparison with held current): hold the last accepted current throughout the m optical updates. Its update and results are unchanged. The electronic origin is Delta_t/2, so accepted update n is at n*delta_t+Delta_t/2.
- `"linear-extrapolation"` (standard): supply `J_s = J_n + (J_n-J_{n-1})*(s+1/2)/m` for s=0,...,m-1 using only accepted currents. The first interval holds the initial feedback. This is explicit extrapolation, without iteration or an implicit solver.

```python
stepper = FieldSubcycledStepper(response, field, field_steps=m)
```

All ranks can call `stepper.run_until(stop, callbacks_at=plan, on_frame=record)` with an absolute electronic stop even after restart. The pure field-side `plan(n)` returns a pair of callbacks up to 256 updates ahead to batch dynamic sampling decisions. Field ranks call `record(frame)` after acceptance. Omit it to skip frame creation. Saving defaults to off. For periodic saves supply a collective `schedule` aligned to the starting step and `save(step)`. Check the returned step for a timed stop.


Extrapolation is the standard policy, not a guarantee of second-order accuracy for the complete coupled calculation. The Si/PZ optical-refinement current differences were approximately second order. Electronic-refinement work defects were near first order without predictor/corrector, and order 1.70 to 1.87 with it enabled. Check both timesteps for the intended use.

For the standard extrapolation policy, the electronic A/c is `A_e = A_field + Delta_t*(E_end-E_initial)/2`, equivalent to trapezoidal E integration. Accepted electronic update n is at n*delta_t, with origin zero. The field's internal A and E/H updates are unchanged. E at optical update l is at l*Delta_t and raw H is half a step displaced. Do not assign the same clock to electronic A_e and internal field A.
The kinetic operator and projector phase use the same midpoint A; observations use the same endpoint A. Electronic midpoint A is the mean of its two endpoints, not the entire optical history.

Fortran extrapolates currents locally on owning field ranks. A/j exchange remains once per electronic update; no application-wide collective is added to individual optical updates. All ranks call `step()` once per electronic update. Field callbacks `before_field_step`/`after_field_step` can observe actual optical updates; `stepper.field_current` is the injected current. Retain `field_step`, `electronic_step`, and timing's `scheme`, both steps, `electronic_time_origin_au`, and `current_policy`.

Without optical callbacks, Fortran advances the m field steps and integrates A on owning ranks, then exchanges A and E together once at the electronic endpoint, restricted to shared points in direct performance mode. If any field rank supplies `before_field_step` or `after_field_step`, every field rank retains per-optical-step E sampling. With standalone `step()`, field ranks agree on this routing once per electronic update. Error agreement and halo exchanges are separate communication. `field.point_sampling_counts()` reports point-value reduction counts. Block updates require `sp_eh_substeps` in the selected FDTD calculation library.

| A output | Meaning | Clock |
|---|---|---|
| `frame["A_electronic_over_c"]` | A/c actually supplied to the electronic Hamiltonian | n*electronic_dt (standard extrapolation) |
| `frame["A_field_integral_over_c"]`, `field.A`, `field.sample_fields()["A"]` | Right-endpoint E integral retained by the field | (field_step+½)*field_dt |

The standard-policy difference is `field_dt*(E-E_initial)/2`. Use `A_electronic_over_c` when reproducing the electronic drive in analysis. The field manifest distinguishes the integration, correction and clock of both values.

`export_history()` returns detached rank-local data including the accepted and preceding currents and initial E. Restore matching field/electronic states separately to the same counters, then call `restore_history(payload)` on all ranks. It performs no propagation. It requires the same MPI layout and policy. Scheduler history alone neither restores physical states nor guarantees atomic composite restoration. Use the common index below to bind history to the separately saved payload files.

This interface supports periodic A-driven matter. Molecular E/H driving,
noninteger ratios, coarser light steps, whole-cycle protected restore and disk
restart are not validated here. Do not continue a failed composite cycle or infer
the equal-step interface's restoration guarantees for this new schedule.

## Choose TDDFT + FDTD timesteps

Set the electronic timestep δt and field timestep Δt separately. `FieldSubcycledStepper` requires δt=mΔt: advance the field m times, then update the electrons once. The field step must satisfy the CFL condition for the Maxwell grid; the ratio alone does not determine a suitable step.

Use the same GS, grids, k points, pulse and final physical time for comparisons. First fix the electronic step and halve the field step; then vary the electronic step separately. Compare currents at matching physical times. Evaluate absorption with **Σ Δt V J·E**, using the actual current supplied to FDTD and E averaged before/after each field update. The difference `Delta E_el - W` between electronic energy gain and field work is a primary diagnostic of coupling time accuracy. With physical charge current J, the continuous relation has the positive sign `dE_el/dt = integral J dot E dV`. Spatial transfer, propagation and observation errors can also contribute: refine optical and electronic steps separately. Extrapolation alone does not certify second order; measure at least three levels.

A5% relative difference in current and absorption is an initial screening target. Tighten it for the intended application and check electron-number loss too. Field-step convergence does not establish convergence in electronic step, spatial grids or k sampling.

### Si comparison example

This comparison baseline explicitly uses held current (`current_policy="hold-last-accepted"`) without predictor/corrector, with electronic dt0.04 au, fourth-order Taylor propagation, a16³ electronic grid,2×2×2 k points and a40³ Maxwell grid with 20 bohr spacing. One FDTD point carries Si/PZ response. All cases reach 20 atomic time units.

| Field dt (au) | Field updates / electronic update | Absorption (Ha, including macro-point volume) |
|---|---:|---:|
| 0.01 | 4 | 7.27652472e-5 |
| 0.005 | 8 | 7.13166003e-5 |
| 0.0025 | 16 | 7.05918506e-5 |

Adjacent relative current RMS differences are 0.0231% and 0.0114%. Relative absorption differences are 2.03% and 1.03%, normalized by the finer result. This short, weakly driven example meets the 5% screening target; it does not prescribe steps for other materials, strong excitation or long runs.

### Midpoint evaluation of the self-consistent local potential

In the Si/PZ RT comparison, midpoint A alone gave near-first-order electronic convergence; time-centering the Hartree/XC local potential as well restored about second order. Check this when refinement stays near first order. That comparison used:

```fortran
&propagation
 propagator='middlepoint', n_hamil=4, yn_predictor_corrector='y'
/
```

With extrapolated currents, electronic dt=.04/.02/.01 au, field dt one quarter of each and a common 16 au endpoint, the current-difference order is 1.99 and energy-work defect orders are 1.70 and 1.87. At .01 au the defect is about 0.0033% of absorption; the adjacent relative current RMS difference is about 0.00079%. This was judged sufficient for the present time-accuracy target. The tiny adjacent absorption differences give order .65, so this does not certify uniform second-order convergence of all observables.
This test reads explicit Si/PZ RT inputs. Check configuration support separately for retained-GS conversion, other functionals and propagation methods. Spatial/k-point convergence and long-time accuracy are separate.

## Stored fields, outputs and limits

- One calculation state lifetime per process. No reinitialization, multiple states in
  one process or thread sharing. Two groups may evolve independent copies of the
  same GS. Start a fresh MPI job for another trial.
- Input, initial state, dt and decomposition are fixed at creation; only A or
  previous J varies per step.
- Calls temporarily switch the process working directory for legacy relative I/O
  and restore it afterward. Main thread only; do not perform concurrent relative
  file I/O in the same process.
- Advancing a field/material independently after coupling is rejected as lost
  synchronization. Coupled-step errors still invalidate the session. Standalone TDDFT numerical failures have the scoped recovery contract below.
- Collectively close response, field, then Python context. Fortran does not finalize
  MPI. solver hangs/failures require launcher timeouts; the sample aborts the job on error.
- Same-topology protected restart is documented below. Nonzero initial fields,
  impulse sources, rotations and unequal macro volumes remain unsupported.
  Use the separate explicit FieldSubcycledStepper for multiple light updates.

`response.json` stores point-ordered A/c, sampled E, previous/new charge currents
and both clocks. `salmonpy-coupled-field.json` records mapping, MPI decomposition,
library and completion status. Material working copies and solver output files remain available.
Select large spatial outputs and sampling intervals in the RT input. These JSON
files are not complete restart checkpoints.

Local regressions check original vacuum/LD FDTD parity, current injection at MPI
boundaries in all three directions, one/two field-rank parity and TDDFT A-history
replay. Physical grid/time/GS convergence and production scaling remain separate work.

## Different materials and time steps

Material states in one ResponseSession share an electronic exchange interval,
regardless of their material/grid/XC. Default CoupledStepper also requires that
field step and rejects mismatched dt. Explicitly choose FieldSubcycledStepper
only for finer light steps with electronic_dt=m*field_dt. Finer electrons and
noninteger ratios are not supported by this interface. No intermediate-A,
time-averaged or future-current prediction is applied automatically. The physical
electronic origin is field_dt/2, not electronic_dt/2.

## Toward mixed LD, SBE and TDDFT

`mpi_mixed_multiscale` couples LD and a synthetic SBE point to one 1D field:
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 3 python -m salmonpy.examples.mpi_mixed_multiscale NEW_OUTPUT
```
One field rank and two material ranks check nonzero responses and exact agreement with an independent serial schedule. Output includes point IDs10/20, material keys, A/c, charge current j and communication timing. Endpoint LD derives E from the A difference; it is not the FDTD updates of E and H semi-implicit LD scheme.

With four ranks, `--runtime RUNTIME --bundle GS_BUNDLE --input rt.inp` prepares a third managed serial TDDFT worker point. Four-rank,100-step three-way execution using the Si starter GS (PZ,16³ grid,2×2×2 k mesh) matches an independent serial calculation exactly. Supply a compatible GS/runtime explicitly. This validates the managed serial worker, not internally MPI-parallel TDDFT or converged optical properties. 

The final topology keeps many LD states local to FDTD ranks while electronic groups own SBE/TDDFT states. Do not copy the demonstration's one-LD-cell-per-rank layout into large production jobs. This is not real-material convergence or validated 3D mixed coupling.

## Field-local solver LD with SBE and internally parallel TDDFT

`mpi_mixed_native` uses one field rank holding two LD regions, one SBE rank and two ranks for one TDDFT point. Four outer ranks exercise orbital decomposition inside the TDDFT group.
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native BUILD_JSON SERIAL_RUNTIME GS_BUNDLE NEW_OUTPUT
```
Use three outer ranks with `--tddft-ranks 1`. `--without-ld` replaces LD regions with vacuum. BUILD_JSON is an explicit `tools/build_embedded_tddft.py` build for the MPI managed by the calling program; SERIAL_RUNTIME provides an independent response replay. Nothing builds or downloads implicitly.

LD retains FDTD updates of E and H coefficients, auxiliary variables and update order. Electronic points retain A/c drive and charge current j. Point10 is SBE,20 TDDFT; constitutive IDs1/2 belong to the field material grid. Electronic neighborhoods do not overlap LD. Field half-step clocks are distinct from electronic local time.

This tiny 40³/2-electronic-point 3D fixture is a connection regression; estimate TDDFT cost from independent point count and each electronic calculation. It does not establish large-scale LD performance, multiple distributed field ranks, whole-session restart or physical convergence. solver failures are not recoverable; the sample aborts its MPI job.

Validated:128 steps,1/2 internal TDDFT rank field/current comparison, serial response replay, vacuum-LD contrast, original LD-only parity and installed-wheel execution. 

### Parallelize the field group too

Two field ranks along y, one SBE rank and one TDDFT rank:
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native BUILD_JSON SERIAL_RUNTIME GS_BUNDLE NEW_OUTPUT --field-grid 1 2 1 --tddft-ranks 1 --compare REFERENCE_OUTPUT
```
REFERENCE_OUTPUT is the same sample with one field and one TDDFT rank (three outer ranks). Omit `--compare` to run independently. Comparison requires matching steps,dt,material configuration and point order, then checks A/c,E,j histories. Required outer ranks: `product(field-grid)+1+tddft-ranks`.

Two-way x/y/z field decompositions each matched the one-field-rank result exactly over 128 steps. The y/z layouts split both LD materials across both field blocks. Simultaneous two-field/two-TDDFT-group ranks require five ranks and were not tested within this four-core campaign. This is not a large-scale performance or memory-cap guarantee. 

## Assemble ordered layers before launching MPI

`salmonpy.layers.assemble_native_layers` accepts a `salmonpy.native-layers/1` layout and an explicit mapping from material IDs to LD models or `MaterialBinding` objects. Use existing configured material loaders/bindings for physical parameters and initial states; the layout references their IDs. Custom response calculation implementations use the same `MaterialBinding` contract.

```python
import json
from salmonpy.layers import assemble_native_layers

layout = json.loads(layout_path.read_text())
assembly = assemble_native_layers(
    layout, materials, grid=grid, dt=dt, steps=steps, source=source,
    field_grid=(1, 1, 1),
    ranks_per_point={"sbe-point": 1, "si-tddft": 2}, rank_budget=4,
)
report = assembly.record()
print(report["required_ranks"], report["layers"])
# Pass assembly.parallel_plan to ParallelContext.create, assembly.calculation
# and assembly.points to NativeEHField, and assembly.bindings to ResponseSession.
```

The variables above are explicitly prepared models, Grid, PlaneWave and calculation settings, not automatically downloaded assets. Planning starts no solver or MPI process. Launch exactly the reported rank count with the site's MPI launcher.

`examples/mixed_layers.json` provides an ordered SBE/Si/vacuum/Drude/Lorentz fixture. Lengths are explicitly Bohr. Each layer has a unique `id`, a `material_id` (null for vacuum), `thickness` and two `transverse_cells` counts. `axis` must match the source; `origin_cell` gives the first axial cell and transverse anchor. Thickness rounds upward by the axial grid spacing. The report preserves requested/actual thickness, exclusive cell bounds, material identity and ranks. Even transverse counts are anchored at `anchor-count//2`.

Every electronic grid cell gets its own state and MPI group; LD cells stay on field ranks. These are finite rectangular regions, not automatically homogenized infinite films. Increasing transverse area or thickness can greatly increase electronic ranks. The planner warns on an exceeded rank budget and preserves every point and the required rank count. Execution still requires that many MPI ranks. It rejects unknown IDs, incompatible calculation implementations, absorbing-boundary overlap and electronic points in an LD constitutive neighborhood. It inserts no implicit gap. The rank budget is not a memory limit (`memory_bytes` is unknown). Initial-state preparation, MPI startup and physical convergence remain explicit.

Run the installed fixture by adding `--layers PATH_TO_mixed_layers.json --rank-budget 4` to the four-rank `mpi_mixed_native` command above. The sample recognizes `sbe-point`, `si-tddft`, `drude` and `lorentz`; the public planner accepts arbitrary explicitly bound IDs. An SBE/LD-only layout needs no TDDFT runtime or GS; the sample's positional runtime/bundle arguments may then be unused placeholders. Pure LD uses FDTD directly.

### Independent points sharing one material

Read the packaged layout and increase the Si thickness from 2 to 4 Bohr to create two independent TDDFT points from the same initial state:

```python
import json
from pathlib import Path

layout = json.loads(Path("mixed_layers.json").read_text())
for layer in layout["layers"]:
    if layer["material_id"] == "si-tddft":
        layer["thickness"] = 4
Path("two_si_points.json").write_text(json.dumps(layout, indent=2))
```

Run `mpi_mixed_native` with four ranks and `--layers two_si_points.json --tddft-ranks 1 --rank-budget 4` (field 1 + SBE1 + two TDDFT groups of one rank). Material ID is shared; point IDs, MPI groups and evolving states are distinct. Increasing thickness also shifts subsequent layers; inspect reported cell bounds.

To repeat SBE instead, change the condition above to `sbe-point`. Both layouts were checked over 128 steps by independently replaying each point's distinct A/c history and comparing currents. This does not test multiple TDDFT called directly from Python states within one process.

### Replay restart for the coupled sample

`mpi_mixed_native --save-at 64` stops at step 64 and writes input fingerprints and A/E/current histories to `OUTPUT/checkpoint/`. Use the same total steps, layout, library, GS and MPI topology with a new output directory and `--resume PREVIOUS_OUTPUT/checkpoint`. Add `--compare CONTINUOUS_OUTPUT` to compare complete histories.

This reconstructs field, LD and electronic histories by rerunning their original schedule from initial conditions. Recorded A/E/current must match exactly before continuation. It requires the original assets and repeats the elapsed computation; it is not a direct internal-state dump. Scope is the supplied sample in the same environment/topology. General coupled-state archives remain unimplemented; see the direct sample restart below.

### Direct internal-state restart

On POSIX systems, `mpi_mixed_native` and `mixed_hse_models` keep the latest successful scheduled checkpoint, including saves at the time limit. After all ranks confirm success, the writer automatically removes the previous scheduled generation from this run. This leaves restart inputs, explicit saves, observations and other runs untouched. Keep the output directory exclusive during the run. If cleanup fails, the writer reports the cause on stderr and older files may remain.

**Changing MPI layout on restart** requires `--checkpoint-repartition` on every rank in both jobs, including scheduled saves. Use `--direct-save-at` and `--direct-resume` in `mpi_mixed_native` or `--save-at` and `--resume` in `mixed_hse_models`. Replay is incompatible. Set the field decomposition with `--field-grid PX PY PZ`. Keep material groups and point assignments fixed. Each backend must support the change. Single-Gamma Packed ACE rejects k-axis changes. Resume checkpoints written without this option on their original layout.

Repartitioning alone never requests a save. For a read-only restart specify `--confirm-checkpoint no --confirm-timed-checkpoint no`. For saves, confirm saving and elapsed-time triggers separately. The trigger time plus estimated save duration and safety margin must be strictly below the job limit.

Use `mpi_mixed_native --direct-save-at 64` to stop at 64 and save rank-local state in `OUTPUT/direct-checkpoint/`. Start a new output/job with the same inputs, library, GS and MPI topology and `--direct-resume PREVIOUS_OUTPUT/direct-checkpoint`. Keep the original total 128 steps. No propagation to the saved time is repeated. `--compare CONTINUOUS_OUTPUT` compares histories; `result.json` reports `restored_step` and `native_steps_this_job`.

Saved state includes solver E/H/PML, LD P/J/Q and old fields, electronic orbital buffers/density/potentials/Hartree/RT histories/A/current, SBE density matrix, and Python integrated A/lagged current/clocks. Initialization rebuilds static coefficients/resources before loading dynamic arrays. A completed file inventory with SHA256 checks is required; changed inputs/library/topology are rejected.

Scope is periodic middlepoint propagation with the same environment/decomposition: PZ, TB-mBJ (automatic/fixed cval), Libxc-PZ/PBE. Libxc requires an explicitly built compatible Fortran/C library. Generic custom-calculation implementation persistence, changed MPI partitions and other XC configurations require further implementation/validation; HSE has a separate entry below. Protected candidate restore is now the default and preserves originals on handled staging failures; the explicit unprotected route has no rollback guarantee. Allow storage and memory for full states.

Direct checkpoint format v2 validates XC names, derivative settings and input cval while retaining freshly initialized Libxc handles. Preserve runtime/checkpoint hashes. The sample RUNTIME argument also accepts an explicitly built/audited serial SALMON executable for reference validation; do not use an MPI binary as this child process. Use matching GS and RT functional inputs for each XC.

#### Internally parallel TB-mBJ/Libxc-PBE direct restart

Use matching-XC GS/RT bundles and four outer ranks: field 1,SBE1,TDDFT orbital ranks 2. Supply `--tddft-ranks 2 --rank-budget 4 --layers LAYOUT_JSON`. Run a continuous reference, a save job with `--direct-save-at 63`, and a fresh output/job with `--direct-resume SAVE_OUTPUT/direct-checkpoint --compare CONTINUOUS_OUTPUT`. Keep total steps 128.

For TB-mBJ (automatic coefficient/fixed cval1.2) and Libxc-PBE, the 65 resumed steps produced complete A/c,E,current histories bit-identical to continuous 128. This validates direct same-topology two-level MPI restart. Changing decomposition remains unsupported. Field 2+SBE1+TDDFT2 needs five ranks and remains outside this four-core campaign.

Checksum verification on direct restart is partitioned across ranks. Rank zero hashes the completed manifest. Each rank checks its assigned payloads. All checks must succeed before state restoration. Payloads must reside in one shared directory visible with identical contents to all ranks; different node-local copies are outside this contract. `result.json` records per-rank file/byte counts in `checkpoint_validation`. The stepper’s `checkpoint_validation` list contains all ranks on rank zero and just the local entry on each other rank. With MPI Gather, rank zero exposes a read-only view that generates entries on demand. Use list(coupled.checkpoint_validation) for an editable copy.

## HSE in outer MPI / FDTD coupling

`FastHSEMaterialProvider` / `FastHSEResponseBackend` connect a dedicated serial HSE worker to the existing A/c→charge-current j contract. FDTD keeps its solver MPI entry, LD stays on field ranks, and each HSE point's single-rank group owns an independent child process. This is outer MPI coupling, not internally parallel HSE. calling program cwd is unchanged; import starts no MPI, build or download.

```python
from salmonpy.fast_hse import FastHSEMaterialProvider, FastHSEResponseBackend
from salmonpy.material_response import MaterialBinding

binding = MaterialBinding(
    "hse-point",
    FastHSEMaterialProvider(bundle_directory, "rt.inp", max_steps=256),
    FastHSEResponseBackend(worker_build_json, existing_work_root, threads=1),
)
# Pass this binding to existing assemble_native_layers / ResponseSession.
```

Explicitly link the worker from an audited HSE build into a new external directory. Conventional HSE is not an engine option.

```sh
python tools/build_fast_hse_worker.py FAST_PR_BUILD_JSON NEW_WORKER_DIRECTORY
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 3 python -m salmonpy.examples.mpi_mixed_native FIELD_BUILD_JSON UNUSED_REFERENCE HSE_BUNDLE NEW_OUTPUT --fast-hse-build NEW_WORKER_DIRECTORY/build.json --layers PATH_TO_mixed_hse_layers.json --dt .001 --steps 256 --rank-budget 3
```

The packaged layout contains two LD materials,SBE,HSE. `UNUSED_REFERENCE` is an unused positional argument for this HSE-only example and may be a nonexistent placeholder; independent reference validation uses another identical worker. For two field ranks use `mpiexec -n 4 ... --field-grid 1 2 1 --rank-budget 4`. Each HSE group requires one rank. The child uses that group's CPU while its MPI caller waits. Budget extra CPUs explicitly before increasing OpenMP threads.

Supply an original GS/RT bundle with tddft_response,hse06 and an explicit fast propagator (hse_taylor4/hse_taylor4_full/hse_ptcn). Only selected dt/step capacity are overridden; other physics inputs remain. Use serial internal parallel settings and the fast engine's dense-k/fixed-occupation/full-support restrictions for learned modes. The zero-initial-field sample requires initial HSE current<=1e-12 au and subtracts no background current. The preparation tool generates a synthetic continuation fixture, not a converged material GS.

`--direct-save-at 127` captures field/PML/LD/SBE and worker internal state at one epoch. A new job uses `--direct-resume SAVE_OUTPUT/direct-checkpoint --compare CONTINUOUS_OUTPUT`. LOAD restores accepted step/current, with saved A/coupling histories checked. Only 129 remaining steps are propagated; no elapsed127-step reconstruction. Fresh static initialization and independent serial validation replay remain separate. Same worker,bundle,input,MPI topology and shared archive directory are required.

POSIX macOS/Linux worker uses /dev/stdin; measured here on Apple Silicon. Orbital/grid-parallel HSE, changed-topology restore,GPU,generic calculation implementation archives and continuation after solver failure remain unsupported.

Worker inputs must use atomic units (unit_system=au), no internal pulses: ae_shape1=none or explicit zero impulse, ae_shape2=none, trans_longi=tr. Double driving by an internal pulse and external FDTD A is rejected. State time is accepted step×dt.

## HSE with internal k-point MPI

`salmonpy.fast_hse_mpi.NativeFastHSEBackend` runs HSE collectively on an explicitly supplied material communicator. The calling program initializes MPI and retains ownership of finalization. Import does not load MPI or compile. Each group owns one point and one solver initialization per process, on the main thread. The call to the Fortran/C library temporarily changes the process working directory: do not use other threads that access relative paths.

Prepare a new explicit-routing source with `tools/prepare_hse_rt_state.py NEW_SOURCE --explicit-routing`, then explicitly build it with `tools/build_fast_hse_mpi.py PREPARED_SOURCE NEW_OUTPUT --jobs 2 --cmake-arg=...`. Use matching MPI managed by the calling program Fortran/C compilers, OpenBLAS/LAPACK, FFTW and optional Libxc paths as in the runtime build guide. This build requires MPI/HSE and rejects GPU, Poisson-FFTW, ScaLAPACK and EigenExa configurations. The validation record binds source and adapter hashes. Only the pinned HSE configuration is an engine option.

```python
from salmonpy.fast_hse import FastHSEMaterialProvider
from salmonpy.fast_hse_mpi import NativeFastHSEBackend
from salmonpy.material_response import MaterialBinding

binding = MaterialBinding("hse-point",
    FastHSEMaterialProvider(bundle_directory, "rt.inp", max_steps=256),
    NativeFastHSEBackend(mpi_build_json, existing_shared_work_root))
# Assign two ranks to this point with assemble_native_layers / ParallelPlan.
```

The default decomposition is k-only over the whole group, `nproc_ob=1,nproc_rgrid=1,1,1`; the group needs no more ranks than k points. The calculation implementation overrides `nproc_k` to the communicator size and overrides dt/step capacity explicitly. Use enough k points for the group. Other driving/fixed-occupation/full-support restrictions above remain. Full-k HSE06 ordinary/learned ACE can instead select `decomposition=(1,2,1,1,1)`; see [orbital MPI](SHARED_HSE.en.md#orbital-and-spatial-mpi) for its input and supported restart scope. Samples without this explicit layout continue to use k ownership. The sample requires a serial worker validation record too, for independent reference validation after the coupled run.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native FIELD_BUILD_JSON UNUSED_REFERENCE HSE_BUNDLE NEW_OUTPUT --fast-hse-build SERIAL_WORKER_BUILD_JSON --fast-hse-mpi-build MPI_BUILD_JSON --hse-ranks 2 --layers PATH_TO_mixed_hse_layers.json --dt .001 --steps 256 --rank-budget 4
```

This assigns field 1,SBE1,HSE2; both LD materials stay local to the field rank. Use three separate jobs with the same arguments: continuous, `--direct-save-at 127`, then `--direct-resume SAVE_OUTPUT/direct-checkpoint --compare CONTINUOUS_OUTPUT`. Rank-local HSE shards include group size/rank and k ranges; all shards are checked before committing numerical state. Fresh initialization recreates static exchange/FFT resources, not elapsed propagation. Restore requires the same binary, bundle, communicator topology and shared archive directory. Early invalid/truncated shards are rejected before numerical commit. Default protected restore preserves original states on handled staging failures. Explicit unprotected restore and unhandled solver failures have no retry guarantee.

Measured on Apple Silicon with a synthetic 8³ microscopic grid and 4×1×1 k mesh: Taylor/learned PT-CN, field 1+SBE1+HSE2, 256 steps at dt=.001, direct split 127. All A/c,E,j history arrays matched bit-for-bit after 129 resumed calls. Against independent serial HSE response, maximum HSE current differences were 4.07e-16 and 1.71e-16 au. These are connection/restart regressions, not material convergence or scaling certification. 

During layer planning, calculation implementations may declare `supported_group_sizes=(1,2)`: a nonempty tuple of unique positive integers. Unsupported rank counts are rejected before MPI or initial-state preparation. Fast HSE declares `(1,2)`. user-written calculation implementations without this optional declaration retain existing execution/decomposition checks. This is not certification of numerical/restart capabilities and ResponseSession also validates it and agrees declarations across all groups before preparing materials.

The direct completion manifest uses `salmonpy.native-direct/4`. Input, calculation-program identity, declared persistence capabilities and MPI group/point ownership are checked before restoration. The default requires the saved layout; request layout changes explicitly within the supported profiles below. Older formats are not translated. Existing `direct-state/1` coupling adapters declare their format, save/restore operations and group decomposition. The common layer checks those declarations and outer files; each backend validates and restores its own numerical payload. A snapshot method alone does not establish direct persistence support.

Capability and MPI compatibility checks use the common `salmonpy.checkpointing` API. See [CHECKPOINTING.en.md](CHECKPOINTING.en.md) for user-written calculation implementations and serial hosts. The current outer manifest is distinct from each backend numerical format.

solver mixed field/electronic/LD/SBE persistence also uses CheckpointTarget/execute_checkpoint. The current outer manifest and backend capability records are checked; callback failures stop subsequent slots, and completion-publication errors are agreed on all ranks.

The ordinary sample's `--direct-resume` defaults to protected restoration of field-local LD, SBE, solver TDDFT/HSE and Python clocks/currents after all groups prepare candidates. Old ABIs/direct-only targets are rejected before LOAD, without fallback. The ordinary example has no unprotected-restore option. See [CHECKPOINTING.en.md](CHECKPOINTING.en.md) for collective continuation/retry and failure exclusions.

`--memory-budget-gib 4` supplies an aggregate 4GiB advisory budget. Live/candidate coexistence is reported and excess never stops the run. See [MEMORY.en.md](MEMORY.en.md).

## Mixed sample identity and restart

`python -m salmonpy.examples.mpi_mixed_native` preserves `--run-id`, logical point IDs, material IDs, material-definition and initial-state SHA256 digests, MPI ownership, and the LD cell-material mapping. The default `mixed-example` is a fixture label; provide an explicit run ID for each experiment. Output and temporary directories are excluded from definition fingerprints.

The same identity appears in `identity.json`, normal-run `result.json`, and the `point-response` archive. Identified direct checkpoints use `salmonpy.native-direct/4`; replay checkpoints use `salmonpy.native-replay/2`. Numerical payload formats and update order are unchanged. Direct restore checks identity and MPI ownership before loading numerical state; save checks agreement across all ranks.

Old arguments, checkpoint schemas and missing-field defaults are not supported. Use the current API and checkpoint writer. The mixed example always records material and initial-state identities.

## TDDFT called directly from Python rejection before update (limited scope)

Newly prepared and built standard TDDFT called in the Python process exposes `sp_tddft_error_protocol() == 1`. Validation is collective on the attached material communicator:10 invalid/nonfinite input, stale A or missing input file;11 rank disagreement;12 unavailable lifecycle or repeated initialization;13 exhausted step capacity;14 pending separate state prepared for restoration. These codes return unanimously before numerical mutation. Initial input checking codes10/11 do not consume the lifetime; Python initialization can be retried with corrected input. Failed work directories remain for diagnosis.

Python maps only protocol-declared unanimous rejection to `InputError`. Old libraries, unknown codes or nonfinite results retain `RuntimeFailure`, with no inferred state guarantee. Every solver-group member must enter the same call. Invalid pointers, MPI/process failure, allocation errors, deep solver STOP and failures after numerical updates are outside this input checking-only contract; see the limited deep-recovery contract below. Actual initialization still consumes the one-process lifetime. Fast HSE and FDTD called directly from Python error contracts are unchanged.

This guarantee concerns an individual TDDFT state's pre-update rejection. A coupled session may already have advanced another component; it remains failed under the existing driver policy. This does not implement general coupled-step rollback.

## Choose grid size and parallel resources

Specify available memory and CPU resources, leaving headroom for the OS and other work. The memory budget is advisory; it neither changes the calculation size nor enforces a hard stop.

`mpi_mixed_native --field-shape 96 96 96` changes Maxwell grid counts: each axis must be even and >=40 and match its MPI decomposition. Default 40³ and 2-bohr spacing are unchanged. Enlarging the grid adds outer vacuum, so compare decompositions only at the same grid/input. Default material-point physical coordinates are preserved. Electronic GS grid/k sampling is unchanged: this is not a96³ TDDFT test. The 3D fixture tests interfaces. Choose dimension from geometry and estimate TDDFT cost from point count and per-point settings.

Field 2+SBE1+TDDFT2 uses `mpiexec -n 5 ... --field-grid 1 2 1 --tddft-ranks 2`. Field 12+SBE1+TDDFT2 uses `mpiexec -n 15 ... --field-grid 3 2 2 --field-shape 96 96 96 --tddft-ranks 2`. Replace `...` with the existing Python module invocation and BUILD,RUNTIME,GS,new-output arguments. Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.

Source-distribution tool `tools/test_mixed_scaling.py BUILD RUNTIME GS NEW_OUTPUT --rank-budget 18 --memory-budget-gib 48` uses the installed wheel and runs4/5/7/11/15 ranks sequentially twice on identical 96³ inputs. A/E/j histories are compared with the first case. Different grid shapes are rejected. Supply MPI-vendor-specific flags with `--launcher-arg`; avoid other heavy work during timing.

`coupled_loop_seconds_max` excludes initialization, output and serial reference replay. Communication metrics include waits, not pure link bandwidth; FDTD called directly from Python halo exchanges are not separately decomposed. Memory is the sum of per-rank peak RSS values, not simultaneous aggregate RSS or whole-system usage. Resource/timer measurement failures are distinct from calculation failures. These short repeats do not establish universal scalability or physical accuracy.

## Direct rollback after deep TDDFT numerical errors

New standard TDDFT called directly from Python exposes `sp_tddft_recovery_protocol() == 1` and retains a per-step numerical payload in memory. Collective checks cover propagated wavefunctions(20), density(21), Hartree field(22), XC potential/energy(23), current/total energy(24), and a protected propagator error(25). Every material-group rank agrees before returning. Errors restore accepted orbitals, densities, fields, propagation history, XC state, counters and original overlap flags without propagation replay. Failed attempts add no ordinary RT output records.

A state returned by Python `NativeTDDFTBackend` raises `NumericalError` from `advance(A_old,A_new)` only for protocol-declared unanimous recovery. Its `A` and `steps` remain accepted; correct the cause and retry from that time. No automatic pulse weakening or dt changes are applied. Old libraries and unknown errors retain conservative `RuntimeFailure` handling without inferred recovery.

Supported: periodic, unpolarized, fixed-ion middlepoint PZ, automatic/fixed TB-mBJ, Libxc-PZ/PBE. SOC,+U,jellium, ionic motion/force output, Gram–Schmidt, projection/unfold and microscopic Maxwell coupling are outside the protected configuration and return 15 before updating. Ordinary batch calculations retain their existing route; external checkpoint encoding is unchanged. Per-step copies/checks add memory and runtime overhead: leave resource headroom. Budgets remain warning-only.

This is a TDDFT-group guarantee, not automatic rollback of an entire mixed FDTD step whose other components may have advanced. MPI/process death, allocation failures, uncontrolled third-party STOP, deep initialization STOP and output-device failures are excluded. One-rank fault injection exists only in a separately compiled `SALMONPY_RECOVERY_TESTING` build; production builds export no injection entry.

## Deep numerical recovery for HSE

New libraries for `NativeFastHSEBackend` declare `sp_fast_hse_recovery_protocol() == 1`. The guarded configuration is periodic, unpolarized, fixed-ion HSE06 with Taylor4 / learned PT-CN and internal k-only MPI 1/2. Conventional HSE is not a fallback.

Each step backs up electronic arrays and ACE, factor/PT-CN histories, exchange caches and counters. FFT plans, MPI communicators and other owning resources are not copied. Collective checks cover finite orbitals, density, Hartree, XC and endpoints, plus handled ACE operator errors, PT-CN convergence/Gram/retraction checks and history updates. Handled failures directly restore accepted numerical state without replaying propagation or exchange history. A, clocks, current and energy remain unchanged; failed attempts append no ordinary RT records. Diagnostic logs may remain.

Only a declared protocol and unanimous known error permit Python to raise `NumericalError` and retry with corrected input at the same accepted time. Old libraries and unknown errors retain conservative `RuntimeFailure` behavior. Neither dt nor drive amplitude changes automatically. Per-step backups/checks add memory and runtime cost; budgets remain advisory.

The guarantee covers the HSE material group, not automatic rollback of an entire mixed step containing FDTD and other materials. Deep initialization, allocation failure, process/MPI termination, uncontrolled external STOP and output-device failure remain excluded. Do not infer recovery after an unhandled failure.

Run `tools/test_fast_hse_deep_recovery_mpi.py BUILD GS NEW_OUTPUT --steps 32 --fault-step 13` with two ranks, OMP/BLAS1 and an external timeout. `--split` uses two independent two-rank groups. `--overflow-A 1e100` stresses real PT-CN numerical divergence; it is not a scientific input. `--faults` requires a separate explicit `SALMONPY_RECOVERY_TESTING` build; production exports no injection entry point.  These small synthetic cases verify implementation, not converged physical accuracy.

## FDTD called directly from Python numerical recovery

New standard MPI managed by the calling program libraries declare `sp_eh_recovery_protocol() == 1`. `NativeEHField.advance` selects a checked entry and backs up field/PML, every field-local LD, deposited current and clock in memory. Collective gates check E after update (20), LD after update (21), H after update (22), and sampled fields/integrated A/ordinary observation arithmetic (23). Handled failures restore accepted state directly without propagation replay. A declared known recovery raises `NumericalError`, preserving Python A/E/clock/failed so the caller can correct input and retry. Failed attempts append no ordinary observation records; diagnostic/progress stdout may remain.

The guarded configuration is the existing FDTD updates of E and H plane-wave path with local LD. Dedicated linear response, ASE/ART and frequency-resolved observation are rejected before updating. Batch FDTD retains its old path. Old binaries without the checked entry and unknown failures remain conservative. Initialization, allocation, MPI/process termination, external STOP and output-device failure remain excluded. This protects the field group alone; it does not automatically roll back or retry a whole `CoupledStepper` / `ResponseSession` step. Budget for backup/check overhead; memory limits remain advisory.

Run `tools/test_eh_deep_recovery_mpi.py BUILD NEW_OUTPUT` with one/two ranks, OMP/BLAS1 and an external timeout. `--split` uses two independent two-rank groups. `--faults` requires a separate explicit `SALMONPY_RECOVERY_TESTING` build; production exports no injection entry. Overflow stress values are not scientific inputs.

## Explicit mixed-step protection

`CoupledStepper.step_protected(targets)` is an opt-in entry for complete calculation implementation-owned backup/rollback callbacks. See [STEPPING.en.md](STEPPING.en.md) and the six-rank `examples/mpi_protected_step.py`. Aggregate solver transaction/output protection is not inferred from individual solver recovery.

Audited solver aggregate protection uses the separate protocol and `--protect-steps` described in [NATIVE_STEPPING.en.md](NATIVE_STEPPING.en.md). Use `--hse-bundle` for distinct HSE initial data and `examples/mixed_tddft_hse_layers.json` for simultaneous TDDFT/HSE.

## HSE symmetry opt-in

NativeFastHSEBackend(...,allow_symmetry=True) is bounded to internal-k1/2,
Taylor/PT-CN with matching mode capability. The ordinary mixed sample explicitly selects --hse-symmetry
--hse-reference-bundle FULL_K_BUNDLE. Use --protect-steps/step_protected to roll
back the entire loop when InputError rejects a symmetry-breaking A. Direct/protected
resume and local two-LD/SBE/PBE-TDDFT/HSE mixtures are tested. Material/field/XC
compatibility and physical convergence remain separate; see the
[symmetry guide](FAST_HSE_SYMMETRY.en.md), including stable low-gradient evaluation and the original-case regression.

Reduced-k symmetry now supports two internal k ranks and same-partition direct resume with the separate solver k-MPI capability. Checkpoint repartitioning remains unsupported; see the symmetry guide.

### Warnings versus execution errors

Memory/rank budgets, recommended scale and physical-accuracy advice are advisory: they do not block executable work. Inputs and timesteps are not automatically changed. Unreadable/corrupt files, incompatible dimensions or actual MPI partitions, and known unsupported conditions that stop solver execution remain errors. Lack of validation alone is not a reason to refuse a calculation.

The HSE input checking checks warn on finite occupations outside the expected range or a sum inconsistent with the electron count, without clipping or renormalizing them. Startup checks the orbital byte length without adding a full finiteness scan of potentially huge wavefunction files at every initialization. This does not guarantee detection of NaN orbitals before solver startup. Legacy GS headers cannot authenticate physical GS identity.

SCF non-convergence is advisory. Finite saved states remain usable downstream; `GroundStateResult.converged=False` and saved residual/tolerance/iterations identify unconverged results.

Before HSE solver startup, input checking checks generated k meshes against retained symmetry, representative counts/weights, species pseudopotential references and GS header/occupation/orbital byte lengths. KY parsing accepts continuation records, unused trailing columns and implicit signed exponents, following solver list-directed input. Other recognized PP formats receive reference/readability checks; solver owns content parsing. Supported legacy GS records use solver-endian 4-byte markers/integers/logicals, binary64 occupations and one global real64/complex128 orbital stream. Arbitrary `file_kw`, unfolding and even Gamma endpoint meshes remain current HSE configuration limitations. The original GS producer rank count need not match the new solver group; this differs from direct RT checkpoint partition compatibility.

HSE receives Cartesian three-component A/c, including x/y/z and circular polarization, without a fixed-z requirement. Reduced-k states check the actual vector against retained symmetry before each update; use a matching full-k initial state when no suitable group exists. The corrected core also supports general-cell symmetry initialization. See the [symmetry guide](FAST_HSE_SYMMETRY.en.md).

### Use independent HSE states

Use [shared Python models](SHARED_HSE.en.md) for several calculations of one material,
and [model registration](SHARED_HSE.en.md) for different material inputs.
Set waveform, dt, capacity and output paths per state. Call in the same order
on every material-group rank. Concurrent threaded calls are unsupported.
Numerical restoration and text-output continuation follow the selected checkpoint interface.



## Performance mode for FDTD and embedded LD

After validating the input with the default mode, select the field mode explicitly at construction, identically on all field-group ranks. The choice is fixed for that object's lifetime.

```python
field = NativeEHField(
    context, calculation, build_record, work_directory,
    points=point_indices, grid=field_grid,
    execution_mode="performance",
)
A_next = field.advance(J_previous)  # physical charge-current density
```

Performance is the default. Set `execution_mode="checked"` for diagnostic runs. Performance mode skips per-update full-array finite scans, rank-consistency comparisons of A/J, validation-only MPI agreements, automatic full-state copies and automatic rollback. It also applies to spatially owned `advance_owned`. Integration of A runs in Fortran.

Setup input/MPI/type/timing checks, build-time prohibited-solver audits and validated-library SHA checks remain. Minimal local lifetime/pointer-bound checks, physical halo/sample communication, tensor-solver convergence/breakdown handling and requested ordinary outputs remain. The caller owns valid current values, units, ownership and matching collective order.

Invalid values may propagate, and solver breakdown may terminate the whole job. There is no automatic state-preservation or in-place retry guarantee. Make explicit checkpoints for restart. Explicitly requested protected steps, energy queries and checkpoint operations retain their own validation/copy costs; they are not silently disabled.

This setting applies to the FDTD field and its internal LD update. It does not yet disable SBE/TDDFT/fast-HSE matter checks or outer coupling-driver checks; it is not an unchecked switch for the entire mixed calculation. The manifest records execution_mode.

Development fixture `tools/test_diagonal_field_energy_mpi.py` accepts `--execution-mode performance`. Omit `--observe` when measuring without energy diagnostics. Final checkpoint/resource reporting belongs to the fixture, not the performance step. Explicitly rebuild the field library containing `sp_eh_step_performance`.

## TDDFT performance mode

`NativeTDDFTBackend(..., execution_mode="performance")` selects unchecked
updates for the caller-managed MPI route. The default is
`"performance"`; the backend and returned state's mode are read-only. Supported
verification profiles are periodic fixed-ion scalar PZ, TB-mBJ, Libxc-PZ/PBE
with transverse supplied A/c and middlepoint propagation. Single-state, shared-model and heterogeneous-registry routes are supported.
Process-isolated workers, fast HSE and molecules are not covered by this option.

Initialization, library SHA256 authentication and explicit checkpoints remain
checked. Normal updates omit Python endpoint/finite/clock agreement, directory
admission votes, Fortran argument agreement, full-state backups and recoverable
numerical scans. Physical solver communication and update order remain. Shape,
capacity and lifetime bounds remain local checks. Caller ranks must issue valid
matching operations; nonfinite values can propagate and native failures can end
the MPI job. A returned update error marks the Python state failed; it cannot be
retried under the checked-mode state-preservation promise.

Explicit norm queries, observation, protected operations and output retain their
checks and costs. The outer coupling driver and FDTD have independent settings.
The sample `mpi_coupled_tddft` accepts `--matter-execution-mode performance` to
select this TDDFT route only; its field/outer checks are retained. The C entry
`sp_tddft_step_performance(Aold,Anew,J_matter)` returns SALMON matter current;
Python changes the sign once to charge current. Aold is ABI-only in this route.

Small synthetic GS tests compare checked/performance/previous library for all
four XC profiles on 1/2 internal ranks. Current and measured electron-number
arrays agree exactly, including explicit in-memory restoration. They establish
neither real-material convergence nor general performance gains.

## Per-state modes in shared and registered TDDFT

`NativeTDDFTBackend(..., shared_model=True, execution_mode="performance")`
and `registry_model=True` set the default for states created by normal sessions.
For direct model use, `model.new_state(point_id, execution_mode="checked")` or
`"performance"` overrides that default per state. Omitting the keyword inherits
the model default. `registry.open_model(..., execution_mode=...)` can set each
registered model's default. Each created state's choice is read-only; sibling
states may use different modes. Shared registry reuse preserves each binding's
selected default instead of inheriting a previous binding's mode.

Performance state-token updates still check local handle generation/lifetime,
capacity and ABI bounds. They omit token/endpoint/model-selection diagnostic
votes, numerical scans and automatic backups. Required model/input/workspace
activation and physical solver communication remain. Checked-state operations
keep the previous collective validation. Explicit snapshots/restoration remain
checked and do not change the receiving state's mode. No automatic rollback or
retry guarantee is implied for performance failures.

Synthetic regression covers interleaved checked/performance states, independent
controls, PZ/TB-mBJ/Libxc-PZ/PBE, heterogeneous PZ↔TB-mBJ and Libxc-PZ↔PBE, and
1/2 internal ranks. This is not a real-material convergence or speed benchmark.

## HSE performance mode

`NativeFastHSEBackend(..., execution_mode="performance")` selects the
caller-managed MPI route; the default is `"performance"`. The choice
is fixed on each state. Single-state, shared-model and heterogeneous-registry
routes are supported. Serial subprocesses use the separate `FastHSEResponseBackend` option described below.

The performance update omits endpoint agreement, Python finite scans, electronic
and exchange-state backups, and numerical-recovery diagnostic votes/scans.
Initialization, library authentication, local lifetime/capacity/shape bounds,
explicit checkpoints and observations remain checked. Solver breakdown checks,
FFT/Hartree/exchange reductions and learning-readiness communication remain.
The mathematical compatibility of A with the retained symmetry little group
also remains: status 34 rejects that input before mutation and permits retry.
Other returned failures mark the Python state failed, without an automatic
rollback guarantee; unhandled native failures can end the job.

Learning endpoint collection stays before energy/output handling in both modes.
An owner-local scheduling flag separates this ordering from recovery diagnostics;
it is reset after each update and is not an execution-mode selector in shared
process globals. Taylor/PT-CN, full/reduced k and internal 1/2-rank synthetic
comparisons preserve current, energy and learning history, including explicit
in-memory restoration. These are not physical convergence or speed benchmarks.

`mpi_mixed_native --hse-execution-mode performance` requires an explicit
`--fast-hse-mpi-build`. It selects only HSE updates;
the field and outer coupling retain their independently selected checks.

## Modes of shared and registered fast-HSE states

A backend's `execution_mode` supplies its model default. Use
`model.new_state(point_id, execution_mode="checked")` or `"performance"`
to override per state; omit the keyword to inherit the model default.
`registry.open_model(..., execution_mode=...)` selects a registered model's
default. Session registry reuse preserves each material binding's chosen mode.
Siblings can mix checked/performance updates with separate electronic, exchange,
learning, A/current and output history. There is no process-global mode selector.

The performance handle update keeps local token generation/lifetime bounds and
the symmetry/A mathematical condition, while omitting diagnostic token votes
and automatic recovery copies. Physical activation of each model's input and
workspaces, solver communication and learning update order remain. Checked
siblings retain their full validation and recovery path. Explicit memory or disk
checkpoint operations retain checks/costs; restoring does not change the
receiving state's selected mode. Performance update failures still have no
automatic rollback guarantee.

`shared_fast_hse --execution-mode performance` demonstrates point-a in the
selected mode and point-b in checked mode, including a matching point-a restart.
With `--second-initial`, the same example uses two registered input models.
The usual `mpi_mixed_native --hse-execution-mode performance` also permits
shared HSE points; field/outer-coupling checks have independent settings.

## Periodic TDDFT in a separate process: performance mode

`TDDFTInitialState.new_state(..., execution_mode="performance")` and
`crystal.respond(initial, drive, execution_mode="performance")` select the
periodic A-driven worker mode. `TDDFTResponseBackend(execution_mode=...)` passes
the choice to each worker used by a response session; outer session/field checks
retain their own settings. Default is `"performance"`, fixed per state. Molecules
and fast-HSE subprocess workers are not covered by this option.

The child must accept `INIT_PERFORMANCE` and reply with
`SALMONPY_TDDFT_PERFORMANCE_V1`; an old binary is rejected, without fallback.
Mode is passed only in that child's environment, never installed in the Python
host environment, and does not select embedded-host behavior. Setup, executable
SHA256, protocol shape/sequence, capacity and explicit output checks remain.
The step omits Python/worker endpoint-current finite checks and automatic
reconstruction/replay after a worker failure. A failed performance worker is
closed; do not continue it under the checked-mode state-preservation promise.
Physical propagation, update order, requested electron-number output and solver
breakdown handling remain. No global collective is added.

Accepted history is retained for explicit `snapshot()` / `restore()` and output.
This worker's explicit restore still starts a candidate and **recalculates saved
history**; it is not direct wavefunction restoration. Snapshot validation and
replay-current comparison remain, and the receiving state's mode is preserved
even when restoring a snapshot made in the other mode. Finite/nonfinite output
validation still applies when explicitly snapshotting or saving results. Normal
GS copying/integrity rules are unchanged; this mode does not reduce startup I/O.

Examples `tddft_response` and `mpi_tddft` accept `--execution-mode performance`.
Use a matching explicitly built or distributed worker; import does not build it.

## Outer MPI performance mode

In performance mode with direct routing across multiple field ranks,
`CoupledStepper` and `FieldSubcycledStepper` store J and frame arrays in
`stepper.current_rows` order. These indices refer to `plan.point_ids`.
Shared owners receive identical currents. Empty owners retain shape `(0, 3)`.
When `current_rows is None`, frames keep the dense layout.

For global output, all field ranks call `stepper.gather_history(frames)` with
the same sequence of steps. The field leader receives frames in plan order,
using the A sender for each point exactly once. Pass local frames to the
checkpoint API. Normal steps skip the history gather. For coordinate FDTD with both
field and response in performance mode, field.A, field.E and field.volumes
follow owner order after setup. Only shared points exchange partial A and E
samples, which are summed in field rank order. Different reduction orders can
change roundoff. Volumes are fixed at setup. For NativeEHField with both modes
set to performance and direct routing enabled, field.A and field.E follow
owner order. The center owner samples both faces using its halo and sends
complete A/E values only to other owners of shared points. sample_fields()
returns local samples or an empty mapping for an empty owner. This requires
a library with sp_eh_sample_mask and sp_eh_local_substeps. Checked operation,
standalone updates and explicit H sampling retain their reductions.

Select `ResponseSession(..., execution_mode="performance")` or `CoupledStepper.from_multiscale(..., execution_mode="performance")` on every rank. The default is `"performance"`. Backend execution modes remain separate choices.

Array shape, ownership, step indices, and communication order remain checked. Ordinary integrated steps check local A/J values without error votes or status headers. `step_fields` still checks field contracts. Ordinary steps do not promise automatic rollback. Explicit `step_protected(targets)` retains backups, rollback, and its agreements in either mode.

Outer performance mode is also tested with actual E/H FDTD, built-in LD, and two TDDFT points: 3/6 ranks, 1/2 field partitions and 1/2 ranks per material group. All 96 steps of A/E/j match uninterrupted checked execution exactly after explicit protected rollback/retry in checked and performance modes. Existing synthetic initial orbitals test integration, not material convergence or speedup.

For HSE, select `NativeFastHSEBackend(..., execution_mode="performance")` independently of `ResponseSession(..., execution_mode="performance")`. Select `NativeEHField(..., execution_mode="performance")` separately for the field. Explicit `step_protected(targets)` retains internal backups of field, LD and HSE states for rollback/retry after a returned exception. It does not recover a terminated process or broken MPI. Reduced-k calculations still require the applied field to preserve the declared symmetry.

### A/E/H transport performance mode

For diagnostics, set `execution_mode="checked"` on the field, material and outer session. The `mpi_coupled_tddft`, `mpi_mixed_native` and `mixed_hse_models` examples accept `--audit` to select all three. Match recorded modes when using saved states.

During ordinary tiled coordinate FDTD performance updates, each rank checks its own status codes. On failure the detecting rank reports the field step and cause and requests MPI job termination. Numerical dot products, halo exchanges and port reductions remain active.

**Job termination.** Ordinary integrated coupling with a performance `ResponseSession` skips outer error votes. On a detected failure the reporting rank writes its rank, group, attempted step and cause to stderr and requests `MPI_Abort(1)` on the duplicated communicator spanning all participants. Do not expect to catch and retry a failed step. Separate solver checks, setup, standalone sessions, custom dispatch and explicit protected steps retain their own policies.

Pass `ResponseSession(..., field_contracts=contracts, execution_mode="performance")` to `PacketCoupledStepper`. This omits duplicate finite scans of transported A/E/H values while retaining shapes, units, positions and step-index contracts. Ordinary integrated performance steps omit the pre-H error vote. Explicit `step_protected(targets)` also restores field-adapter indices and failure flags. Custom-material `StepTarget` callbacks must cover their internal state and side effects.

Molecular performance mode also supports coordinated direct disk save/resume of total-field FDTD, own-vacuum reference FDTD and the molecule. Separate MPI jobs verify restored Fortran step indices and prohibit propagation during restore. See [molecular coupling](DIPOLE_RADIATION.en.md) for conditions and diagnostic output keys.

## Choosing process-isolated HSE

`FastHSEResponseBackend(..., execution_mode="performance")` selects a fixed per-state mode; the default is `"performance"`. Keep this route when the host needs isolation from Fortran process state, working-directory ownership or MPI/main-thread constraints. It uses one serial CPU child per material point. Prefer `NativeFastHSEBackend` for internal MPI or reduced-k symmetry. The serial process route already requires full k points: reduced inputs cannot initialize, and performance mode does not extend that physical scope.

Before any update, the worker must accept `MODE_PERFORMANCE` and reply `SALMONPY_HSE_PERFORMANCE 1`. Unsupported workers are closed and rejected, with no silent fallback. Build explicitly with `tools/build_fast_hse_worker.py`; never compile on import.

Performance mode omits per-step finite scans, old-A comparison and optional Fortran diagnostic backups through the existing `rt_step(..., checked=...)` interface. Initialization, executable SHA, reply structure/index, shapes, capacity, lifetime and explicit save/restore checks remain. Physical update and learning/output order are unchanged. Failed workers are retired without automatic respawn or history replay; no new operation terminates independent siblings or the caller, but continuation of the failed state is not guaranteed.

Direct restore retains the receiving mode and existing caller-owned checkpoint authentication/A-restoration contract. `mpi_mixed_native --hse-execution-mode performance` selects either the MPI HSE backend or the serial worker. The outer coupling mode remains a separate choice.


## Many-point measurements

Use the manual `tools/measure_mixed_performance.py` driver for paired checked/
performance measurements with real E/H + two LD materials + independent SBE and
shared-model TDDFT states. It runs nine MPI ranks immediately; use allocated
compute resources. Both modes use explicit protected updates at every step.
See MEMORY guides for the required fixture, measurement meanings and limitations.
The observation stride does not thin the every-step macro-point current comparison.


For a controlled field-observation test use `measure_mixed_performance.py --study
observation`: fixed 64 points/1024 steps,nine ranks,two repetitions of both modes
and strides 1/16. It runs jobs immediately. All point histories remain every-step;
compare sparse E/H by common step number,not row index. MEMORY guides explain
exclusive per-rank phases and participant-summed Python MPI call counts. These
measurements neither remove protected backups nor alter the coupled algorithm.


## Iterated molecular electric/orbital-magnetic feedback (experimental)

`MolecularFeedbackStepper` iterates endpoint fields and polarization within the same electronic interval. The [local-grid nanostructure/molecule example](FDTD_MATERIALS.en.md) is a different method: extrapolate past fields, advance the electrons once, then advance the field with that current. It does not iterate the same interval. That example also subtracts the entire direct-vacuum E/H self-field, whereas this section removes only the self-longitudinal electric field. Do not transfer accuracy, self-field or restoration claims between the two methods.

`MolecularFieldTransfer` and `MolecularFeedbackStepper` connect one molecular
state and one source patch to an existing E/H FDTD field. Hartree is retained;
only the self-longitudinal electric field of the actually injected polarization
is removed. Add the magnetic curl current once; do not subtract H. The built-in
map assumes mu=1, paired Yee components and aligned Cartesian axes, without spin.

The caller prepares and owns the field and direct-grid molecular state. Run the
following update on compute resources. This API does not prepare GS, download,
compile or initialize MPI. Density readout, orbital response and streamed-grid
runtime evidence are required. Match the initial E/H and geometry beforehand.

```python
from salmonpy.near_field import MolecularFieldTransfer
from salmonpy.coupled import MolecularFeedbackStepper

with MolecularFieldTransfer.from_field(
    field, fine_grid, start=source_start, cells=source_cells,
    dt=state.dt, optical_steps=10, magnetic=True,
) as transfer:
    coupling = MolecularFeedbackStepper.from_isolated(field, state, transfer)
    result = coupling.step()
    print(result["step_index"], result["converged"])
    print(result["interval"].work, result["work_gap"])
```

The reusable example is `salmonpy.examples.molecular_feedback.feedback_steps`.
Running that example module only prints its description. Dimensions, origins
and dt are fixed when the transfer plan is created; no molecular position is
rounded to an FDTD point. The source patch must contain the entire padded fine
grid. Direct Coulomb cost is quadratic in patch cell count: choose a compact
patch rather than the global FDTD domain. Large patches warn without a budget
stop. The optical dt is electronic dt / `optical_steps`.

H is read at integer optical steps by centering its half-step brackets. The
molecule receives H at the electronic interval endpoints. Configure endpoint
refinement with `max_iterations`, `mixing`, `atol`, `rtol`. Finite nonconvergence
warns and returns `converged=False`. The first four `interval.work` entries are
FDTD work, corrected-drive work, self-energy change, and their balance residual.
The remaining five are magnetic J.E, -M.deltaH, their difference, magnetic work
on the removed field, and the returned Faraday residual. `work_gap` separately
records actual-electronic versus injected-source work.

Custom code needs no inheritance. `sources()` returns fine-grid P and M;
`advance(E,H_left,H_right,next_step)` advances one electronic step. Supply
existing `StepTarget` callbacks for numerical states AND output effects.

```python
from salmonpy.stepping import StepTarget

targets = (
    StepTarget("field", field, save_field, restore_field, release_field),
    StepTarget("molecule", model, save_model, restore_model, release_model),
)
coupling = MolecularFeedbackStepper(
    field, transfer, sources=read_P_M, advance=advance_model, targets=targets,
)
```

A custom field/transfer may implement the same methods and timing/layout
contract. A `StepRecoveryError` with `original_preserved=True` permits retrying
`step()`; False requires disposing the affected owners. No outer MPI communicator
is created: callers maintain collective order in the owning field group.

Validated scope is short spinless fixed-ion PZ C2H2 with real FDTD, including a
noncubic 18x18x16 molecular grid and custom backends. Discrete charge/work
preservation does not restore unresolved spatial moments; verify source, grid
and time convergence. Durable combined restart is provided below. General simultaneous multi-molecule
scheduling remains work; molecular orbital MPI uses the dedicated entry below. Sequential
steppers sharing one field do not implement simultaneous molecular feedback.
Reconstructing a coupler mid-run is not a combined checkpoint restore.

### E/H component positions and material placement

Relative to `(i,j,k)`, Ex/Ey/Ez are at `(i+1/2,j,k)`, `(i,j+1/2,k)` and
`(i,j,k+1/2)`. Hx/Hy/Hz are at `(i,j+1/2,k+1/2)`, `(i+1/2,j,k+1/2)` and
`(i+1/2,j+1/2,k)`. Identical array indices do not mean identical physical positions.
Isotropic/diagonal LD stores each P/J with its corresponding E component.
Off-diagonal LD pairs averaging to material sites with return to E locations.
Crystal TDDFT/SBE averages surrounding E to a macro point to update A and returns
each current component with half weights to its two neighboring E locations.
Molecular deposition retains a source distribution on the separate E grids.
Here a source face is the same location as an original Yee E edge, viewed as a
face of the control volume around charge centers. H uses its own component
layout; E and H are not treated as spatially collocated.

### Source deposition and field return on a coarse grid

Distribute molecular polarization over neighboring FDTD faces by integration.
Charge weights are linear functions of distances between cell centers; face
weights are overlaps of the intervals joining neighboring charge centers.
Construct the coefficients once from origins and spacings and reuse them at each
step. Source deposition and field return are volume-weighted transposes. They
preserve the molecular dipole, discrete charge continuity, and the same J.E work.
Identical grids transfer the polarization unchanged to roundoff.

Leave at least `max(0, (FDTD spacing - molecular spacing)/2)` on every side of
the padded fine source box. This avoids clipping deposition support; enlarge
`start`/`cells` if needed. Do not round a molecular position to an FDTD grid point.
Recreate the transfer object when its geometry changes.

Fifteen compact-source cases (spacing ratios 0.5 through 8 and three origins)
reproduce dipoles and uniform E/H and preserve charge, work and magnetic curl to
roundoff. These properties do not reconstruct unresolved near-field variation
or higher moments. Check source width, grid and timestep convergence separately
for physical response.

### Save field, electrons and source history together

Call `coupling.save_checkpoint("checkpoint-002")` explicitly after accepting an
electronic step. Saving is not automatic. Use a new directory; existing saves
are never overwritten. With optical substeps, save at an accepted electronic
boundary, not inside an iteration.

```python
# Compute node; field and molecule are already prepared.
coupling = MolecularFeedbackStepper.from_isolated(field, state, transfer)
for _ in range(2):
    result = coupling.step()
coupling.save_checkpoint("checkpoint-002")
# The process may now exit.
```

In another process, initialize receiving field/molecular objects with matching
inputs, runtimes and MPI partition, then restore. Keep the original GS available;
this save neither copies GS nor performs SCF. **Do not repeat the optical warmup
or replay earlier electronic steps before restoring.**

```python
coupling = MolecularFeedbackStepper.from_isolated(field, state, transfer)
history = coupling.restore_checkpoint("checkpoint-002")
print(coupling.step_index, field.step_index)  # Check both step numbers.
result = coupling.step()                    # Continue with the next interval.
```

Payloads include FDTD fields/PML/present LD state and output streams,
electronic internal state/output streams, measured and previous P/M, actually
injected P/M, the fixed reference, and transfer internal state. Measured and
injected endpoints remain distinct when finite iteration errors separate them.
Both clocks and their initial optical-step offset are saved. Coefficients are
initialized from matching geometry; no past propagation or polarization
reconstruction is performed. Optional `history=records` must have one JSON
record per accepted electronic step and is returned on restore.

Restore checks configuration, geometry, runtimes, MPI partition, payload hashes
and step numbers, then loads independent candidates before publication.
A preparation failure preserves originals; `AtomicRestoreError.original_preserved`
permits retry. Candidate commit must be an I/O-free, computation-free ownership
switch. This is not an unconditional rollback guarantee for a broken commit
callback or arbitrary OS/MPI failure.

Custom owners pass `checkpoint_backends={"field": field_disk, "molecule": molecule_disk}`.
Each backend exposes JSON `identity`, `step_index`, `save(folder)` and `stage(folder)`;
the payload format is backend-owned. Stage leaves the original unchanged and
returns a candidate exposing `step_index`, `commit()` and `discard()`. Optional
`prepare_publish()` may stage reversible output replacement; `finish()` releases
retired resources. MPI callbacks must finish their owning-group protocol before
raising errors.

The `feedback_steps` sample accepts `resume`, and `checkpoint`/`checkpoint_at`
for save-and-exit. `steps` is the total final electronic index including restored
steps. Field and molecular MPI repartitioning use the conditions below. Simultaneous
multiple molecules remain separate work.


### Molecular MPI feedback and combined direct restart

All owning field ranks call `from_mpi` and subsequent step/save/restore operations
in the same order. Only field rank zero owns and passes the prepared
`MolecularMPIController` and `restore_factory`; other field ranks pass `None`.
Molecular parallelism uses SALMON's existing orbital/spatial decomposition; this
entry connects source readout and feedback, rather than implementing a new TDDFT
or Poisson solver. Feedback and combined restart have been checked with one/two orbital ranks,
two spatial ranks along x, and orbital 2 × spatial 2 on four molecular ranks. Source
transfer, self-longitudinal subtraction and optical substeps use the same
calculation routines. Rejected iterations restore the in-memory electron state
and actual observation-output prefixes to the accepted electronic step.

```python
coupling = MolecularFeedbackStepper.from_mpi(
    field, controller if field.context.is_leader else None, transfer,
    restore_factory=make_fresh_controller if field.context.is_leader else None,
)
result = coupling.step()
coupling.save_checkpoint(checkpoint_directory)
```

`make_fresh_controller()` must return an unadvanced controller on an **independent,
preassigned molecular MPI group**, with matching input, library, timestep,
capacity and molecular decomposition. Another wrapper around the active group
or working directory is not independent. No MPI launch or rank allocation takes
place here. One field rank plus two molecular ranks needs three ranks normally;
reserving one two-rank restore group makes five. For several prepared groups:

```python
available = iter(prepared_fresh_controllers)
def make_fresh_controller():
    return next(available)
```

Call `coupling.restore_checkpoint(checkpoint_directory)` to restore. Electron
payloads are read directly into the independent group; only after field and
source-history preparation succeeds does the original controller switch its
connection. Existing references to that controller stay valid. Its working directory changes
to the candidate directory: read subsequent molecular output from
`controller.directory`. The old directory is not overwritten. Preparation
failure closes the candidate and preserves original field/electrons/outputs/
source history. Retry only when `AtomicRestoreError.original_preserved=True`,
using another unused candidate group: each molecular process supports one
lifetime. Budget memory for original and candidate electron states plus the field
candidate. Without `restore_factory`, stepping and saving work but combined
restoration is unavailable.

The sample accepts `feedback_steps(..., molecular_mpi=True,
restore_factory=make_fresh_controller)`. Iteration backups stay in memory; only
explicit checkpoint calls write a restart bundle. Resume from the saved step
without repeating optical warmup or past electronic updates. Short C2H2 tests
match one/two molecular ranks to roundoff, and same-partition restart and failed
iteration retry match continuous execution bitwise. This does not establish
physical convergence or recovery from process termination/MPI failure.


For two spatial molecular ranks, pass e.g. `decomposition=(1, 1, 2, 1, 1)` to
both `run_molecular_mpi` and `MolecularMPIController`. The order is
`(k, orbital, x, y, z)`; use the same layout for restore candidates. Wavefunction
halo exchange uses SALMON's existing routine and the Hamiltonian's local ranges.
Nonlocal overlaps are summed within the spatial group before evaluating each
local magnetic derivative. Density is already summed over orbitals and is
collected once from one representative spatial group. Standalone density/M
exports have also been checked for two-rank partitions along x/y/z and
orbital 2 × spatial 2 on four ranks. Full feedback/restart spatial validation includes
the two-rank x partition and orbital 2 × spatial 2, with one/two owning field ranks. Molecular repartitioning is described below. Field repartitioning is described below; larger rank counts and multi-node
accuracy/scaling require separate checks.


### Combining orbital and spatial divisions

For example, `decomposition=(1, 2, 2, 1, 1)` assigns four molecular ranks:
two orbital divisions times two spatial divisions along x. Supply that same
layout to `run_molecular_mpi`, `MolecularMPIController` and each restore candidate.
This uses SALMON's existing solver parallelism, not a second TDDFT solver.

| Molecular decomposition | `decomposition` | Total ranks including field 1 |
|---|---|---:|
| Unpartitioned | `(1, 1, 1, 1, 1)` | 2 |
| Orbital 2 | `(1, 2, 1, 1, 1)` | 3 |
| Spatial x2 | `(1, 1, 2, 1, 1)` | 3 |
| Orbital 2 × spatial x2 | `(1, 2, 2, 1, 1)` | 5 |

Candidates are restore destinations for the same physical point, with independent
`solver_comm` and working directories. Each independent restore candidate also needs four ranks. Preserving the current
state while attempting one restore needs nine ranks in total; reserving two
candidate groups for a failed preparation followed by retry needs thirteen.
Stepping and saving alone need no candidate group. The saving job may omit
candidates and the receiving job may reserve them, keeping the field division
fixed. When changing the molecular decomposition as described below, prepare the
receiving controller and all candidates with the same new decomposition.

Short fixed-ion spinless C2H2/PZ tests differ from the spatial-only control by
at most about 7.1e-15. Save-and-exit at electronic 2/optical1220 followed by a new
MPI launch continuing to electronic 3/optical1230 reproduces P/M, injected sources,
E/H, work/history and actual observation files bitwise. Failed iteration retry
also matches. Failed restore preparation or candidate exhaustion preserves the
original field, all four electronic rank payloads, source history and output.
These are state-consistency checks, not physical convergence or multi-node/large-rank scaling evidence.


### Dividing the field across ranks

Construct `NativeEHField(..., grid=(2, 1, 1))` on both ranks of the field group.
Each rank creates the same source-patch geometry and transfer object, then calls
`MolecularFeedbackStepper.from_mpi`. Field rank zero supplies the molecular
controller and restore factory; other field ranks supply `None`. The
`feedback_steps` generator follows this same convention. All field ranks must
iterate it and call save/restore in the same order. Molecular service ranks run
`run_molecular_mpi` with their own solver communicator; do not call the field
stepper on those ranks.

Only the representative reads molecular density and computes the source P/M.
The participating field ranks receive the source arrays and a common endpoint
iteration decision; microscopic density and savepoint tokens are not broadcast.
FDTD consumes source samples in the domains that own the corresponding Yee
components. Handled local transfer/callback failures are agreed within the field
group before its next collective, so all field ranks roll back together. This
does not add an application-wide per-step collective.

With two field ranks and molecular `decomposition=(1, 2, 2, 1, 1)`, a normal
run needs six ranks. Reserving one independent four-rank restore group needs ten;
two groups allow a failed staged restore followed by retry, with fourteen ranks.
The electronic disk payload is written once by field rank zero. Field payloads,
source-transfer state and injection ledgers remain rank-owned. Field and molecular decompositions may change under the conditions below; each candidate must
match the receiving molecular decomposition. Unused candidate-group reservations
may also change.

A short off-grid C2H2/PZ test used a source patch crossing the field domain
boundary. One/two field ranks gave exactly identical P/M, injected current and
E/H. Save-and-exit at electronic 2/optical1220, followed by a fresh launch to
electronic 3/optical1230, also matched continuous execution exactly, including
work/history and ordinary electronic/field output files. Restoration performed
zero past updates. Injected failures on the nonrepresentative field rank, both
in an endpoint trial and after an electronic restore candidate was loaded,
preserved the accepted states; retry matched the continuous control. These are
short single-machine connection checks, not physical convergence or multi-node
scaling evidence.


### Changing the molecular MPI decomposition on combined restart

Use the same `restore_checkpoint` call with a receiving controller prepared for
the new molecular decomposition. For example, a saved `(1, 2, 2, 1, 1)` state
(four ranks) can resume as `(1, 1, 1, 1, 1)` (one rank), or conversely. The order
is `(k, orbital, x, y, z)` and isolated molecules use `k=1`. Prepare each
`restore_factory` candidate with the **receiving** decomposition, timestep,
capacity, molecular input and calculation library. A four-rank receiving state
needs a four-rank candidate even if the saved state used one rank.

For molecular-only repartitioning, retain the FDTD division; for changes to both
use the next section. The source patch, transfer library, iteration settings and
input/runtime identities remain unchanged. The stored
field state, polarization/magnetization and actual injection history are restored
directly. SALMON's existing reader redistributes the electronic payload without
repeating SCF or elapsed electronic/optical updates. Source and destination
checkpoints may have different numbers of electronic shards.

Short fixed-ion spinless C2H2/PZ checks cover molecular 4→1, 4→2 spatial ranks and
1→4 mixed orbital/spatial ranks with field 2 fixed. P/M, injected current and E/H
agree with independent continuous controls to roundoff (maximum source-current
difference below 7e-15 and E/H below 6e-16 in this test). Ordinary output is
compared numerically: changing reduction order need not preserve its final bits.
Restoration performs zero propagation updates. Preparation failures and retry
retain the same protected-restore guarantees; failed candidates are not reused.
The unchanged-partition case retains exact-restart behavior.

A custom backend may expose `checkpoint_compatible(saved_identity) -> bool`.
Without it, its identity must match exactly. An accepting backend remains
responsible for checking supported changes and for redistributing its own
payload inside `stage`. This callback does not permit a source-patch, transfer
or iteration-setting mismatch. MPI callbacks must complete their group protocol
before returning or raising. Changing the FDTD partition is described below; simultaneous molecules and
physical convergence remain separate work.


### Changing the FDTD decomposition on combined restart

Keep physical grid counts/spacing, geometry, materials, source and observation
points unchanged. Prepare the receiving field group and
`NativeEHField(..., grid=(NX, NY, NZ))` with its new division, plus a molecular
controller and independent restore candidates. All field ranks call
`coupling.restore_checkpoint(saved_directory)` in the same order. No elapsed
field/electronic updates or SCF are repeated. For simultaneous molecular changes,
prepare molecular candidates with the receiving molecular decomposition.

The checkpoint includes E/H components, split PML fields, the preceding H,
external current and LD polarization/current history. Fortran copies overlaps
between saved and receiving domains, preserving each Yee component's position.
This changes ownership on the same physical grid; it does not interpolate the
fields. Communication resources and fixed material coefficients belong to the
receiving initialization. Molecular transfer/injection history is loaded directly;
original states remain live until all restore candidates are prepared.

Current scope: CPU E/H, PlaneWave pulses, PML, ordinary point observations and
vacuum/isotropic/non-diagonal tensor LD. This coupling entry point accepts
PlaneWave only: Impulse linear response, ASE/ART and online frequency-domain
observations are unsupported, including same-layout restart. Save ordinary
time traces for spectral post-processing. Dedicated Impulse observations
belong to the separate batch FDTD workflow. Save with a supporting
calculation library, retaining input/runtime/transfer-library checks; this is
not a cross-version checkpoint conversion.

Short C2H2/PZ checks cover field 1↔2, including exact LD state, work/history and
actual observation files. Tensor LD also matches within roundoff for x2→y2.
A joint field 1/molecule 1→field 2/molecule 4 restart was checked. Restoration adds
zero propagation updates. NaN, truncated payloads, missing/overlapping domains
and rank-local read failures are rejected while original field/LD/output bytes
remain unchanged. Molecular-candidate/transfer preparation failures retain the
protected-restore rules. These checks do not establish physical convergence,
large-rank/multinode scaling or every boundary configuration.

A user field backend may validate supported identity changes through
`checkpoint_compatible(saved_identity)` and implement `stage_partitions(folders)`
to stage an independent candidate from all saved domains. Its candidate contract
matches `stage`. Existing user backends with string identities remain usable.

## Verify subcycled history and checkpoint files together

`salmonpy.checkpointing.save_checkpoint_bundle` binds each rank's
`export_history()` to existing field/electronic checkpoint files in one index.
`read_checkpoint_bundle` returns local history only after all file checks succeed.
Independently restore physical states, then call `restore_history`.
See [Checkpointing](CHECKPOINTING.en.md) for usage, same-layout requirements and
initial selection responsibilities. This does not add atomic composite restore.

<a id="subcycled-direct"></a>

## Save and resume a subcycled calculation together

With m optical updates per electronic update, save electronic step n and field
step m*n together. The bundle contains E/H, LD/PML, supported electronic state,
A, accepted and preceding currents and initial E. Saving occurs only when called.

```python
# All field/material ranks call at a successfully accepted step boundary.
if stepper.step_index == save_step:
    stepper.save_checkpoint("checkpoint-new", comm=world)

# In another job, construct stepper with matching inputs, capacity and MPI layout
# and a new output directory. Do not replay the elapsed step() calls.
restored_step = stepper.restore_checkpoint("checkpoint-new", comm=world)
for n in range(restored_step, total_electronic_steps):
    frame = stepper.step()
```

`world` is the caller's existing communicator including field and material groups.
Use a new checkpoint directory and identical model, inputs, calculation library,
capacity, MPI layout and current policy. Static resource setup and GS loading are
needed; SCF and propagation to the saved time are not repeated.

Before loading, all payload hashes, material/rank ownership and policy are checked.
Scheduler data and physical candidates are prepared before switching. Handled
candidate-read failures preserve the original states. Process loss or MPI failure
is not automatically recovered. Saving during an update or changing physical
inputs is outside this interface; field MPI repartition is an explicit option below. No per-step communication or propagation
ordering is changed.

After restoration, obtain material states again through `stepper.response.states`;
do not continue using earlier endpoint-state aliases.

The saved history is internal history needed for the next update, not automatic
stitching of all prior observation files. Retain output from the earlier job too.

Recorded checks use electronic dt=.04 au, optical dt=.01 au and 64 electronic
updates. FDTD with isotropic LD plus synthetic SBE (one/two field ranks), and
Si/PZ TDDFT (one field rank, two internal electronic ranks), resume at electronic 47/
field 188 and perform only 17/68 remaining updates. Currents and E/A match continuous
execution. Si orbitals, density, energy and electron number match as well. These
are persistence/connection checks, not material convergence.

The same timestep and rank layout also passed with TB-mBJ (automatic c), Libxc-PZ
and Libxc-PBE. A separate process restores electronic 47 / field 188 and runs
only the remaining 17 / 68 updates; currents, fields, active electronic arrays
and actual observation outputs match continuous execution. These checks reuse
existing PZ orbitals as a common initial condition, not an XC-equilibrated ground
state or a material-property reference. Use a GS prepared with the intended XC
for research calculations. Libxc needs a compatible calculation library. This
does not establish other settings or changed-MPI-layout support.

HSE also passed with learned Taylor/full k points and PT-CN/symmetry-reduced k
points, using one field and two internal electronic ranks. With electronic
dt=.01 au and optical dt=.0025 au, a separate process restores 47 / 188 and
executes only the remaining 17 / 68 updates. Currents, fields, actual energy
outputs, exchange operators and learning histories match continuous execution.
These HSE checks use existing small synthetic orbitals for software persistence;
they do not establish real-material accuracy or changed-MPI-layout support.

<a id="subcycled-repartition"></a>

### Change the field MPI layout in the next job

Specify `repartition=True` on both save and restore to retain additional field
tiles. This increases checkpoint disk usage. Keep cell counts, spacing, materials
and sources unchanged: only ownership of field subdomains changes.

```python
# Every participant calls after electronic n / field m*n is accepted.
stepper.save_checkpoint("checkpoint-new", comm=world, repartition=True)

# In the next job, construct a new stepper with different field ranks or axes.
# For this field-only example keep material groups, point IDs and internal layouts fixed.
# Use a new output directory.
n = stepper.restore_checkpoint("checkpoint-new", comm=world, repartition=True)
for step in range(n, total_electronic_steps):
    frame = stepper.step()
```

Fortran distributes stored field tiles into the receiving subdomains. Material
states map by group-local rank, allowing their outer rank numbers to move while
retaining material IDs and point-owning groups. Ordinary periodic unpolarized TDDFT can also change internal k/orbital/spatial ownership with a
compatible library, as described below. Full-mesh and symmetry-reduced HSE k-only repartition are also checked under the conditions below. SOC repartition remains outside this profile.
The library, inputs, timesteps, capacity and current policy must still match.
A library supporting field spatial checkpoints is required.

Checks cover field 1↔2 with SBE, PZ-TDDFT and learned-Taylor HSE, plus x→y splitting
with PZ. SBE has one material rank, TDDFT/HSE two internal ranks. Restoring at
47 / 188 and running only the remaining 17 / 68 updates matches destination-layout
continuous controls in owned E/H, LD/PML arrays, currents, histories and actual
outputs. A late candidate-stage failure preserves originals, and retry matches
normal continuation. Other settings and material convergence remain separate.

### Change internal electronic k/orbital/spatial MPI ownership

For ordinary periodic, unpolarized TDDFT, use `repartition=True` on save and restore
and construct the destination `NativeTDDFTBackend` with a new `decomposition`.
Its five entries are `(k ranks, orbital ranks, spatial x, spatial y, spatial z)`;
for example change `(2, 1, 1, 1, 1)` to `(1, 2, 1, 1, 1)`. This changes ownership,
not the physical k-point mesh, grid or state count.

```python
stepper.save_checkpoint("checkpoint-new", comm=world, repartition=True)

# In a new job, match Backend and ParallelPlan to the new internal rank layout,
# create stepper with the same inputs/capacity and a new output directory.
n = stepper.restore_checkpoint("checkpoint-new", comm=world, repartition=True)
for step in range(n, total_electronic_steps):
    frame = stepper.step()
```

Keep material groups, point IDs/order, GS/physical inputs, timesteps, capacity
and the calculation library fixed. Spatial ownership may also change: for example
`(1, 1, 1, 1, 1)` ↔ `(1, 1, 2, 1, 1)` or x splitting → y splitting.
The total rank count must match the new decomposition and group allocation. A
compatible electronic-repartition library is required. Import and restoration do
not implicitly download or build one.

Fortran redistributes orbitals, densities, potentials, current fields and
propagation histories using global grid indices. It retains the receiving MPI/FFT
resources while transferring reciprocal electron density used by energy and force
evaluation. The transfer itself calls no FFT or Poisson solve. The destination
still needs an initialized state with its new MPI resources; no SCF or elapsed
propagation is rerun. All candidates are prepared before publication;
no elapsed propagation is replayed. Missing/overlapping coverage and NaN/Inf
orbital values are rejected before replacing original states.

Checks cover PZ k1↔2, orbital 1↔2, k↔orbital and mixed k×orbital 4↔1; TB-mBJ and
Libxc-PBE k2→1; simultaneous field/electronic repartition; late-stage failure and
NaN/Inf rejection followed by successful retry. At electronic 47 / field 188,
only 17 /68 remaining updates run. Results match destination-layout continuous
controls within MPI summation roundoff. These are persistence checks, not physical
convergence studies.

PZ spatial 1↔2 and x→y splitting were also checked with one field rank. At
electronic 47 / field 188, only 17 /68 remaining updates run, including after an
injected candidate-stage failure and retry. Currents agree within 7.6e-18 a.u.,
physical orbital arrays within 1.6e-15, and recorded energy columns within
1.1e-13 Ha of continuous destination-layout controls. Original GS files are
unchanged. TB-mBJ with automatic c and Libxc-PBE also passed spatial 1↔2,
x→y and staged-failure/retry checks. Their maximum current differences were
6.2e-18 / 7.0e-18 a.u., orbital differences 3.6e-13 / 1.7e-15, and energy-output
differences 2.0e-13 / 1.1e-13 Ha, respectively.

Libxc-PZ also passed spatial 1↔2, x→y and k2×spatial 2 mixed4↔1 ownership
changes, including failure preservation and retry. Maximum differences were
8.4e-18 a.u. in current, 1.8e-15 in orbitals and 1.1e-13 Ha in energy-output
columns. The mixed case uses one field rank plus four electronic ranks.

These are software restart checks. TB-mBJ and Libxc-PBE also reuse the existing
PZ orbitals to compare persistence; they are not equilibrated GS or physical-property
checks for those functionals. Research calculations need a GS matching the chosen
XC. Other XC spatial layouts, larger rank counts and SOC require separate validation.

### Change HSE internal k-point MPI ownership

For CPU calculations, use `repartition=True` for both
save and restore to change internal HSE k ownership. Keep orbital/spatial ownership
at one. A supporting calculation library is required. Inputs, k mesh, timesteps,
capacity and current policy must match.

Orbitals, density, potentials, ACE factors, occupations, current caches and
factor/PT-CN learning histories transfer directly from the saved state. The target
retains its FFT resources and MPI communication ownership. No elapsed time steps
are replayed. Candidates become active only after all groups have prepared them.
Input/read/staging failures preserve accepted states for repair and retry;
failure in the final publication operation itself is outside this guarantee.

Learned-Taylor and PT-CN multirate checks cover internal 1↔2 ranks plus one field rank,
restoring electronic 47/field 188 and running only the remaining 17/68 updates.
A truncated file supplied to one electronic rank and an injected late staging
failure both preserve originals and allow retry. These are software persistence
checks. PT-CN also passes internal 1↔2 restart with eight full points represented
by four reduced points. Keep representatives, operations, weights and full-star
membership fixed; change only rank ownership. Stored phase caches transfer
directly and match destination-layout continuous caches bitwise. A bad
representative, weight or phase supplied to only one rank is rejected while
preserving accepted states for retry. Other symmetry settings, packed ACE,
changed orbital/spatial ownership and larger MPI groups need separate validation. Condition and FFT-count diagnostics
may retain a donor maximum after repartition; they are not physical observables.


### Change orbital rank counts for ordinary-ACE HSE

For ordinary ACE with `NativeFastHSEBackend(..., decomposition=(1,2,1,1,1))`,
set `repartition=True` for both multirate combined save and restore to restart directly with one/two orbital ranks.
Use full k points, fixed occupations, HSE06, `hse_taylor4`, `exx_factor_mode='off'`,
CPU exchange and an axis-aligned rectangular cell. Keep k and spatial ownership at one,
and retain inputs, timesteps and capacity. Learned ACE, reduced k points, PBE0 and spatial repartitioning are outside this scope.

Fortran redistributes orbital columns, ACE factors and caches while retaining target FFT/MPI resources.
Tests save at electronic 47/field 188 and run only the remaining 17/68 updates.
Compared with continuous execution, current differences are below 1.2e-18 au and energy-output differences below 1.1e-14 Ha.
A late staging failure preserves accepted state and output; retry agrees within the same tolerance.
These short software comparisons do not establish physical convergence, long-time stability or memory savings.

### Change orbital rank counts for learned-ACE HSE

For full-k, fixed-occupation HSE06 with `hse_taylor4`, CPU exchange and an axis-aligned rectangular cell,
combine `exx_factor_mode='learned'` with `decomposition=(1,2,1,1,1)` and a supporting library.
Keep the learning interval, warmup and teacher count unchanged.
Set `repartition=True` for both combined save and restore to move factor histories and coefficients directly between one/two orbital ranks.
Keep k/spatial ownership at one. This does not extend PT-CN, reduced k points, PBE0 or spatial ownership.

Checked-mode tests save at electronic 47/field 188, advance only the remaining 17/68 updates,
and agree with continuous execution within 1.5e-18 au in current and 1.1e-14 Ha in energy-output columns.
Same-layout restart matches checked numerical arrays and exchange state; late staging failure and a read failure
on only one electronic rank preserve original state/output and permit retry.
Performance mode, installed-wheel and larger calculations need separate checks.

### Multirate restart with PBE0 and screened PBE0

`FastHSEMaterialProvider` and `NativeFastHSEBackend` also accept `xc='pbe0'`.
Checks cover Taylor propagation for ordinary PBE0 and Taylor with learned exchange
for screened PBE0. Keep the screening-parameter file inside the input bundle and
select it with `pbe0_rsh_file`. Prepare the GS with matching functional, screening
parameters, structure and pseudopotentials; retain `data_for_restart/hybrid_gs.bin`.
A GS from a different functional is not a matching GS. A supporting calculation
library is required; the separate-process HSE worker does not support PBE0.

CPU, full-k, non-spinor checks cover joint restart with `repartition=True` and
internal k ownership1↔2, keeping orbital/spatial ownership at one. Restoring
electronic 47/field 188 executes only 17/68 remaining updates. Currents, E/A and
energy outputs match continuous runs. Late candidate failure and a read failure
on only one electronic rank preserve originals and allow retry. These are short
software-persistence checks from unconverged GS data, not material convergence
or support for PBE0 symmetry reduction, PT-CN. For the newer orbital/spatial restart scope, see [the HSE/PBE0 guide](SHARED_HSE.en.md).

## Checking physical quantities at setup

Crystal `couple`, `CoupledStepper`, `FieldSubcycledStepper` and A/E/H packet
connections compare the `salmonpy.time/2` unit, axes, sign convention, gauge and
spatial sampling before updates. Point vectors use `('xyz',)`; point IDs describe
batch order separately. Mismatches are not silently converted.

E/H returned to the molecule by `MolecularFeedbackStepper` are atomic-unit arrays
with axes `('z','y','x','xyz')` and spatial sampling `electronic-grid`. Optional
`drive_metadata` declares `unit`, `axes`, `convention`, `gauge` and
`spatial_sampling` for each selected E/H input and is checked during setup.
Only E is selected without magnetic response. E/H use `gauge-invariant`, a property
separate from the molecular Hamiltonian gauge. No time-update communication is added.

Layer preparation starts no calculation. It checks the format, units, axis agreement with the source, finite positive thickness, cell bounds, material IDs and rank settings. An invalid layout can be corrected and prepared again; editing the returned record does not change the prepared assembly. Exceeding the rank budget produces a warning without dropping points. These planning checks do not establish the numerical correctness or convergence of a user backend.

The ordinary mixed sample uses `salmonpy.native-tddft-materials/1` for per-material inputs. Relative `bundle` paths are resolved against the catalog JSON directory. Reading the catalog neither copies files nor starts a calculation; material providers check GS and input contents later. `input_file` is a relative path within the bundle, `decomposition` contains five positive integers, and `points_per_group` is a positive integer. The sample reserves `sbe-point`, `hse-point`, `drude` and `lorentz` in this catalog. This sample-specific reservation does not restrict material IDs in the general user-model interface.

Aggregate molecular restoration checks the complete.json format, electronic and optical step numbers, history length, coupling settings, file inventory and hashes before staging independent candidates. Nonfinite saved polarization or magnetization arrays are rejected before staging even when their file hashes match. Admission or candidate-preparation failures preserve the active state for a corrected retry. Failures during final publication do not carry that preservation guarantee. Custom backends must correctly implement independent candidates and their cleanup.

The `MolecularFeedback` route that retains separate total and self-vacuum-reference calculations uses `salmonpy.molecular-feedback-direct/1`. Restoration checks both FDTD steps n and molecular step n−1, calculation conditions, MPI layout, history and payloads before staging. This format is not interchangeable with the transfer-ledger checkpoint used by `MolecularFeedbackStepper`. Admission or independent-candidate preparation failure preserves the original state; this guarantee does not extend to final publication failure or failed candidate cleanup.

Before multirate updates, coupling checks fresh field and electronic states, matching point ownership and time-step ratio, and declared A-input/charge-current-j-output ports. A differently defined current is not connected by simply renaming it. Matching declarations do not prove the actual units or signs produced by a user model, or physical convergence. Failure in an observation callback does not imply automatic rollback of the complete update.

The molecular-drive/1 record from `select_molecular_field` describes a selected point electric field, not a spatial E/H input or state checkpoint. Own-source vacuum subtraction checks matching time/position and declarations for molecule source, footprint, sampling and source history. Matching declarations do not independently prove how the reference calculation was performed. This selection also removes vacuum radiation reaction; it is distinct from a coupling that removes only double-counted Hartree interactions.

For spatial molecular coupling, molecular-transfer/1 describes transfer settings such as the fine/coarse grids, molecular position, dt, optical substeps and calculation library. It is not the field history itself. Adoption checks all generated settings and requires a distinct live candidate before replacing transfer state. This differs from the molecular-drive/1 point-field selection record.

Mixed-identity/1 records material, point and placement identities for both direct restoration and replay. Run/point/material IDs, initial-state and definition digests, owner ranks and LD material-ID assignment must match. This compares records; it does not independently establish that caller-supplied digests correspond to actual inputs. Native-replay/2 is the sample format that reruns previous steps, so selecting it instead of direct persistence entails recomputation. Identity agreement alone does not validate the complete history archive.


### Restart learned ACE with unchanged or changed spatial ownership

`NativeFastHSEBackend(..., decomposition=(1,1,2,1,1), shared_model=True)` supports
two-rank spatial learned ACE with a matching library, fixed-occupation full-k HSE06/Taylor4.
Use `repartition=False` (the default) for the same layout, or `True` on both save
and restore for spatial 1↔2 or x→y changes. In a new MPI job retain the same physical
grid, initial GS bundle and total capacity; change only backend ownership. No earlier propagation is replayed; failed
restoration preserves state/output and permits retry. Mixed orbital/spatial
ownership is not included. Full-grid exchange scratch remains;
large-case capacity and speed need separate evaluation. See
[spatial HSE MPI](SHARED_HSE.en.md#orbital-and-spatial-mpi).

Hybrid-functional (HSE06/PBE0) ACE can use orbital times spatial owners (for example two times two, four electronic ranks), with same-layout direct restart. For the same layout omit `repartition` or set it to `False`; for a changed layout set it to `True` on both save and restore. Keep k ownership at one; direct restart can change among one/two/four electronic ranks or change the four-rank spatial axis. See [combined orbital/spatial ownership](SHARED_HSE.en.md#orbital-and-spatial-mpi) for conditions and calls.

A Mac installed wheel also agrees for checked/performance HSE electronic modes with same-layout and changed mixed-layout restart. The field stays checked; the failure guarantee covers explicit protected restoration and retry.

## Coordinate-grid CP materials coupled to crystal TDDFT

Short connection/restart checks with existing Si orbitals cover PZ, automatic-c TB-mBJ, Libxc-PZ/PBE and ordinary/learned-ACE HSE06. Ordinary XC and ordinary ACE were checked with one electronic rank. Do not treat the test time steps or initial orbitals as converged settings for a material.

Learned-ACE HSE06 uses full k points, fixed occupations, CPU exchange, an axis-aligned cell and Taylor4. Electronic layouts include serial, orbital2, spatial2 (x/y/z), and orbital2×spatial2 mixed4. Layout order is `(k, orbital, x, y, z)`; for example `NativeFastHSEBackend(..., decomposition=(1,2,2,1,1), shared_model=True)` means orbital2×spatial-x2. Specify it independently of field grid.

Explicit `repartition=True` at save/restore directly transfers the learned state among electronic1/2/4-rank layouts or mixed x→y/z while retaining two field ranks. Elapsed updates are not replayed. Failed candidate preparation/read leaves original state/output intact and permits retry with repaired saved data. This does not extend the preservation guarantee to failure of final publication itself.

Besides field-only1↔2 restart, simultaneous changes between field2/electronic mixed4 and field1/electronic1 were checked in both directions. Restart continues from update47 without replay; a candidate failure after37 accepted receiver updates preserves state/output and permits retry.

Electronic k ownership1↔2 was also checked with two field ranks and the same2×2×2 physical k mesh. Use `decomposition=(2,1,1,1,1)` for two k ranks. The learned state at update47 is redistributed directly; candidate or rank-local read failures preserve accepted state/output before retry. This does not change the physical k mesh.

PBE0/full-k Taylor and screened-PBE0/full-k learned Taylor were also checked with two field ranks and electronic k1↔2 direct restart, candidate-failure state/output retention and retry. Require a functional/screening-matching saved GS and `hybrid_gs.bin`; an RSH file must retain its GS contents. PBE0 orbital/spatial/mixed repartition is also checked through the source interface and the Mac installed wheel in checked/performance modes, including normal public Python preparation and work copies; see [the HSE/PBE0 guide](SHARED_HSE.en.md) for conditions and layouts. These are not material-convergence or large-scale capacity/speed validations.

For performance mode across field, electronics and outer coupling, select `CoordinateEHField(..., execution_mode="performance")`, `NativeFastHSEBackend(..., execution_mode="performance")` and `ResponseSession(..., execution_mode="performance")` together. Field mode defaults to `performance`. HSE06 learned ACE serial/k2/orbital2/spatial2/mixed4 and ordinary/screened PBE0 k1/k2 agree with checked runs. Direct restart includes the checked electronic changes and field1↔2, preserving accepted state/output after staged restore failure and allowing retry. The field performance path updates in place without a full-state backup or the outer per-update validation agreement. Setup, checkpoint, allocation/internal solver safety checks and necessary halo communication remain. A failed performance propagation step has no automatic rollback guarantee. Save/restore modes must match. A calculation library declaring coordinate-field performance protocol1 is required; no silent fallback is used. Timing or speedup is not established by these consistency tests.

`CoordinateEHField` connects an explicit-cell-face `FDTD` calculation to crystal
TDDFT through `FieldSubcycledStepper`. Place TiO₂ or other CP materials in the
field calculation. Direct contact is possible when all six E edges incident on each crystal point are outside PML and have background ID 0.
See [interface coordinates and edge checks](FDTD_MATERIALS.en.md#crystal-contact).

![TiO₂ ends at −5 bohr. Si at 0 uses the normal edge at −5 and five other edges.](yee-contact-en.png)

Use `grid=(px,py,pz)` for field spatial MPI; its product must match the field
subgroup size. Electronic MPI is independent and follows the chosen TDDFT backend.
Joint restart supports fixed layouts and changes to the field Cartesian decomposition.
This scope is also checked with an installed Mac/Python3.14 wheel. Select the modes described above explicitly; do not pass execution_mode to the separate standalone FDTD.new_state API.

```python
from salmonpy.coupled import CoordinateEHField, FieldSubcycledStepper
# context: agreed field/material ParallelContext
# calculation: explicit-cell-face FDTD with CurrentSource
# response: ResponseSession taking A/c and returning physical charge-current density
# Run on allocated resources after human approval of inputs/comparison plan.
field = None
if context.group.role == 'field':
    field = CoordinateEHField(context, calculation, NEW_FIELD_DIRECTORY,
                              points={10: (i, j, k)}, grid=FIELD_GRID)
coupled = FieldSubcycledStepper(response, field, field_steps=4)
# All groups call in matching order; electronic dt = 4 * optical dt.
# frame = coupled.step()
# coupled.save_checkpoint(NEW_CHECKPOINT, comm=world)
# coupled.restore_checkpoint(SAVED_CHECKPOINT, comm=world)
```

`points` contains zero-based primal-node indices, at `cell_faces[d][index]`.
Each E component is linearly interpolated from its two neighboring Yee edges.
The represented volume Ω is the product of the mean neighboring cell widths.
Injection uses the same interpolation weights multiplied by Ω/V_edge, giving
`Σ V_edge J_edge·E_edge = Σ Ω J_point·E_point`. Fortran performs the arithmetic.
On equal spacing, both directions use weights 1/2. Boundary-adjacent nodes,
PML support and support edges occupied by CP/LD materials are rejected.

`field.volumes` reports global represented volumes. Each `field.work_history` row is local to owned edges:
`[point work, Yee-grid work]` in Ha over one optical update. Both use the actual
injected interval current and `(E[l]+E[l+1])/2`. This checks spatial-transfer
work, not agreement with the electronic total-energy increase or the complete
CP-material energy balance by itself. Use the work-based budget below. Separate CP stored energy/heat remain unavailable and
`energy_balance_applicable=False` remains in force.

Joint checkpoints contain field, CP/LD, PML, electrons, A/E, current history and
work history. Restore directly with identical inputs and calculation-library bytes, without
replaying elapsed propagation. Field repartition uses the explicit option below. Candidate preparation
failure preserves the accepted state. This does not implement automatic rollback
of an incomplete optical/electronic interval. Existing uniform-grid calculations
continue to use `NativeEHField`.

### Spatial field MPI and explicit output

Each field rank owns cells plus one halo layer. At partition boundaries, the
Fortran port samples only owned E edges, using the same metric weights, and
injects current into necessary halo edges too. Local A accumulates throughout
the optical substeps; A/E are collected together at the electronic endpoint.
Per-optical-step callbacks require collection every optical update instead.
This counts sparse A/E collection, not the FDTD halo, material-solver or failure
communication that remains necessary.

In MPI performance mode the coordinate grid can batch 2–32 optical updates per electronic step in Fortran. Halo exchanges and numerical reductions still run at each optical update. Analysis histories retain their recording interval. Python receives the full grid at the electronic endpoint. Per-update observers, plane recording, protected updates, checked mode, other step ratios and libraries without the batch entry point use individual calls. Save checkpoints at accepted electronic boundaries.

`CoordinateEHField(..., analysis_interval_steps=1)` records every field step by default.
Use `None` to disable history recording and its scratch file, or a positive integer N to
sample multiples of N on the absolute field clock. All field ranks must agree.
`field.analysis_steps` identifies the sampled work values. Each value covers one
step, not the whole interval. The energy budget includes the segment origin.
Disabled diagnostics return empty arrays on field rank zero. Checkpoints retain
the latest state even between samples. Restart preserves the sampling phase.
A/J output and checkpoint schedules are independent.

Use `CoordinateEHField(..., diagnostic_interval_steps=8)` to evaluate grid energy, divergence
and balance at initialization and multiples of eight absolute optical steps. The default is 1.
Use the same positive integer on all field ranks and across restarts. Finite checks, E/H probe
updates and cumulative work and boundary losses continue every step. Raw detailed columns
hold the previous sample between evaluations. Diagnostic maxima cover evaluated steps only.
`gather_energy_balance()` returns only recorded diagnostic times and uses the first valid
row of a restart segment as its reference. To retain all diagnostics, set the recording
interval to 1 or a divisor of the diagnostic interval.

For animation, pass `plane_indices=((2, 4), (0, 12)), plane_interval_steps=10`
to `CoordinateEHField`. This records z index 4 then x index 12 at multiples
of 10 absolute field steps, independently of point histories and checkpoints.
Axes x,y,z are 0,1,2 and indices are zero-based. The default interval
`None` disables output and `1` records every step. Use a fresh output directory
on restart. After all field ranks finish `close()`, read the single shared
`planes.bin` as below. Write errors surface at close and incomplete files
are rejected. E/H are float64 with shape (3,z,y,x) minus the normal axis.
Native Yee component positions and times (E at n, H at n+1/2) are retained
without interpolation.

```python
from salmonpy.coupled import read_coordinate_planes
for step, te, th, axis, index, E, H, faces in read_coordinate_planes(directory / "planes.bin"):
    print(step, te, th, axis, index, E.shape, H.shape)
```

To animate Ex and Hy at z index 4, use Matplotlib and FFmpeg with libx264.
Choose x, y or z independently for each component and the normal. The first
pass verifies the file and fixes separate color scales across time. The second
renders native Yee positions and times without interpolation. Existing movies
are never overwritten. Use the original data for numerical analysis.

```sh
python -m salmonpy.plane_movie planes.bin fields.mp4 --axis z --index 4 --electric x --magnetic y --fps 12
```

Each file stores three electric-component material ID maps per slice once
(0 means vacuum) and the PML thickness on each side of each axis. Black lines
mark ID changes on the selected E grid and are repeated for reference on H.
Gray shows PML at each panel's slice position. Use
`salmonpy.coupled.read_coordinate_plane_geometry(path, axis, index)` for the
maps and thicknesses. Legacy files return `None` and display without overlays.
Joined segments must also match in material IDs and PML thicknesses.

List restart segments chronologically, followed by the output name. In Python
use `read_coordinate_planes([first, second])` or
`render([first, second], output, axis="z", index=4)`. MPI layouts may vary.
Coordinates, ordered slices, time step and recording interval must match.
Gaps, overlaps and reversed segments prevent publication. Empty segments
contribute no frames. Files alone cannot identify omitted leading or trailing
segments or unrelated runs with compatible grids and clocks.

```sh
python -m salmonpy.plane_movie run1/planes.bin run2/planes.bin run3/planes.bin joined.mp4 --axis z --index 4
```

Call `field.gather_fields()` and `field.gather_work()` explicitly on every field
rank. Only field rank zero receives the full field array and the global
point/grid work history. Full fields and unused global diagnostic streams are
not automatically collected at each optical update.

Checkpoints include each rank's local A/E, CP/LD, PML, halos and optical counter.
Restore candidates are detached until every solver group is ready, and the
caller's MPI remains alive. Small grids can have large halo overhead: parallel
execution alone does not guarantee lower per-rank memory or faster execution.

### Restart with a different field MPI decomposition

This coordinate-grid entry always saves the information needed for field
repartition. All groups pass `repartition=True` at restore; specifying it at save
is also supported. In the new job, retain
the physical grid, CP/LD materials, PML, point positions, source, time steps,
capacity and calculation-library bytes, but change the field subgroup size and
`FIELD_GRID`. Electronic settings must remain within the backend's supported
profile; this validation kept one electronic rank.

```python
# Saving job, all groups:
# coupled.save_checkpoint(NEW_CHECKPOINT, comm=world, repartition=True)
# New job: construct field/response/coupled with the new field group/FIELD_GRID.
# coupled.restore_checkpoint(SAVED_CHECKPOINT, comm=world, repartition=True)
```

Owned cells transport fields, CP/LD, PML and halos directly. No elapsed optical
or electronic propagation is replayed. The saved point-global A integral is
assigned to its new node owner; subsequent increments use the newly owned E
edges. Per-rank A is integration bookkeeping, not a physical Yee-grid A. Only
the point-global A enters TDDFT.

Restart-only images start a new diagnostic segment. When reading a legacy full-history image in all-step mode, past work remains on new field rank zero. Other ranks
have zero historical prefixes. Future work increments follow the new ownership.
`gather_work()` retains the global history. Do not interpret its historical
prefix as a new spatial attribution of past work.

Required source tiles are read one at a time into detached candidates. All
groups accept only after preparation succeeds. Read/integrity failures leave
the accepted live states intact and allow retry from the valid checkpoint.
Allow peak memory for the live state, candidate and a source tile. Changed-layout
results may include roundoff from a different floating-point summation order.

### Work-based energy balance including CP

`state.work_balance_history` accounts for the cumulative work transferred to materials,
for either CP or LD. With `MPIFDTDState`, only reporting rank zero reads the property;
no additional communication occurs. For crystal coupling, all field ranks explicitly
call `field.gather_energy_balance()` and only field rank zero receives the result.
No per-optical-update collection is added.

See `FDTDState.work_balance_history_columns` for column names. After `time_au`,
columns contain changes from the first row in field energy, material work, source
work, boundary work, their signed sum (all Ha), and a signed relative residual.
Positive work leaves the field. The relative residual divides the sum by the
largest absolute value among the initial field energy and the four changes.
Field energy uses the discrete E/H half-step convention. Boundary work includes
absorbing-boundary losses. Material work includes every CP/LD constitutive current;
source work includes prescribed sources and injected crystal TDDFT currents.
Do not add the injected-current work twice when also reporting electronic absorption.

Material work combines stored energy and dissipation. Do not label all of it heat
or classify a negative instantaneous work as evidence of activity. CP residues may
be signed; independent positive-oscillator energy formulas do not apply termwise.
The separate stored-energy/heat interface retains `energy_balance_applicable=False`
and its NaN columns for CP. Use the work-based budget instead of filling those
columns with zero. Separating CP stored energy from irreversible heat is not supported.

For existing numerical arrays, use `coordinate_work_balance(times, values)` with
`times` of shape `(N,)` in atomic time and `values` of shape `(N,4)` containing
`[field energy, cumulative material work, cumulative source work, cumulative boundary work]`
in Ha. Fortran evaluates it without creating a calculation state, advancing time
or communicating through MPI. A small budget residual does not establish physical
convergence or experimental agreement.

### Save history in owner-local intervals

With direct performance routing and non-None `current_rows`, all field ranks, including
empty owners, supply the same time sequence and a new shared directory name.
Material ranks skip the save. Here `output` is a Path to an existing shared directory.

```python
frames = []
for step in range(1, steps + 1):
    frame = stepper.step()
    if frame is not None:
        frames.append(frame)
        if len(frames) == 64 or step == steps:
            stepper.save_history_interval(output / f"history-{step:09d}", frames)
            frames.clear()
```

Only complete intervals contain `manifest.json`. In each `field-*.npz`, `rows` indexes
plan.point_ids and `point_ids` contains decimal strings. Columns are float64 arrays
(time, point, 3). Only the A sender writes a shared point. See frames in the manifest
for timing. Propagate exceptions to the outer failure handler on all field ranks.
Partial files remain. Use a fresh directory on a shared filesystem supporting hard links.
These intervals cannot be used as restart checkpoints.

Each NPZ column is written one frame at a time in blocks of up to 4,096 rows.
Release the caller's frames after a successful save.

At each save, field ranks compare their local row and route digests with the last
successful coverage check. They skip row exchange only when every rank has the
same validation generation and unchanged layout. Any change or missing cache
triggers collective revalidation. Times, columns, shapes and paths are checked
for every interval.

With at least eight field ranks, the writer groups 1 to 128 consecutive ranks per file.
The estimate uses the largest primary row count, frame and column counts, and point ID
width. The 64 MiB target may be exceeded because a single rank is never split.

Check each interval's manifest independently. For `salmonpy.field-history/2`, use
`width = manifest["ranks_per_file"]`. Field rank r writes members such as
`field-{r}/rows` and `field-{r}/J_charge` in `group-{r // width * width}.npz`.
With fewer than eight field ranks or a width of one, the per-rank
`salmonpy.field-history/1` format applies. Empty ranks have no members and
empty groups create no file.

When route diagnostics identify a peak owner whose isolation at least doubles the
remaining group width and the field size is at least four times the original width,
`salmonpy.field-history/3` stores rank h (`isolated_rank`) alone in `group-{h}.npz`.
Group the ranks on either side separately starting at 0 and h+1, respectively,
using `ranks_per_file`. Name each file after the first rank in its group.
Member names follow /2.

For large isolated owners, `salmonpy.field-history/4` divides rows nearly evenly
across up to eight files, targeting 16 MiB of array data per part. The owner
writes one file at a time. Read `group-{h}-part-{i}.npz` for i from zero
through `isolated_parts - 1` using each file's `field-{h}/rows`. Other groups follow /3.

When isolating several busy ranks reduces the file count, the writer can use
`salmonpy.field-history/5`. Its `isolated_groups` lists `[field_rank, part_count]`
pairs in ascending rank order. Use the /3 filename for a single part and the /4
filenames for multiple parts. Group each remaining contiguous range separately
in blocks of `ranks_per_file`, starting at the first rank in the range. Use each
member's `rows` to place points independently of file enumeration order.
Readers supporting only /1 through /4 need an update to read /5.

Keep the shared output directory mounted consistently across field ranks throughout the run.
All field ranks check the interval marker initially and on changes to the output parent
or ownership generation. Group leaders and split writers check subsequent intervals.
A mount change at the same path on a nonwriter may go undetected at save time.

### Screen coordinate field grids during initialization

Pass `grid=(px, py, pz), balance_grid=True` to `CoordinateEHField` on all field ranks.
The default is false. Field rank zero compares axis permutations and planar decompositions.
Selection requires a lower peak A/J message count or payload. Ownership includes one ghost cell.
The screen rejects increases in A sources, J destinations or J rows per material group,
shared peer pairs, periodic exchange axes or estimated face area. No step communication is added.
Inspect `field.grid_comparison` on field rank zero and `field.checkpoint_decomposition` on any
field rank. Use the saved decomposition for direct continuation. The screen does not predict
wall time or changes in floating-point summation order.
