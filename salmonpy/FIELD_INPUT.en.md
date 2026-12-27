# Common A, E and H input

The local field interface separates field data, required input ports and explicit
legacy adapters. Crystals still use A/c; LD uses E. A length-gauge model declares E.
A user model can require any declared subset of A, E and H. H is field intensity,
not B; neither a magnetic constitutive law nor an H-to-B conversion is inferred.
This interface does not by itself add isolated-system TDDFT or magnetic coupling
to any solver solver. MPI transport uses the explicit contracts and step_fields API below.

`FieldValue(value, time=..., position=..., unit=...)` owns an immutable real finite
3-vector and position. Time is always atomic time; position_unit defaults to bohr
and may be explicitly declared otherwise. Sampling defaults to point and supports
the existing TimeSpec sampling labels. `FieldPacket(A=None, E=None, H=None)` keeps
absence distinct from an explicit zero. Components can have different timestamps.

```python
from salmonpy.field_input import FieldValue, FieldPacket, FieldContract, FieldAdapter

# Existing crystal/SBE state, with declared A/c endpoint timing:
contract = FieldContract(state.timing, units={'A': 'A/c:au'},
                         position=(0., 0., 0.), gauge='velocity')
adapter = FieldAdapter(state, contract, legacy_quantity='A')
packet = FieldPacket(A=FieldValue([0., 0., 1.e-5], time=state.time+state.dt,
                                 position=(0., 0., 0.), unit='A/c:au'))
j = adapter.step_fields(packet)
```

For an E-driven state, supply a TimeSpec with InputPort('E'), unit E:au and
legacy_quantity='E'. Use gauge='length' for a declared length-gauge model, or
'phenomenological' for LD. The helper does not choose the gauge for a calculation implementation.
Velocity requires A/c, length requires E; a declaration is not verification of
calculation implementation physics. No A differentiation, H/B conversion or unit conversion occurs.
Legacy return values are preserved (LD returns P,J; SBE/TDDFT return current).
Legacy adapters require canonical atomic units and endpoint sampling with no
clock offset/input lag. Existing calculation implementation timing/dt/time, when exposed, must agree.
calculation states can still be called directly with step(A) or step(E).

## Multiport user models

Build a FieldContract from a TimeSpec whose input ports are A/E/H, an exact
quantity-to-unit mapping, a position and gauge='custom' (or the appropriate gauge).
Pass a state implementing step_fields(packet) to FieldAdapter without
legacy_quantity. Unit labels must match exactly and have no built-in conversion.
An H unit such as SI:A/m is a caller declaration; a user-written calculation code owns all physical
interpretation. The checker does not certify equations or units consistency across
quantities. The example records E/H separately, rather than adding unlike quantities.

At accepted index n, each required input time is
`t0 + (n + clock_offset + port.offset - port.lag)*dt`. Existing half-step offsets
can represent staggered H; time checks allow a small floating-point tolerance
(capped at dt*1e-3). Positions/position-unit and sampling must match exactly.
The interface represents fields already evaluated at one model position, not a raw
Yee-grid stencil: interpolate explicitly before handing off. It never moves values
between grid locations. At n=0 a port with uses_t0=False is not required.

Validation completes before stepping. Missing fields, bad shapes, complex/bool/
nonfinite values, wrong units/times/positions are rejected. Undeclared supplied
components are omitted from the packet delivered to a multiport calculation implementation. Selected
legacy vectors are writable copies; stored packet data remains immutable.

## State and failure ownership

FieldAdapter borrows the state and never closes it. step_index defaults to zero;
when attaching to an advanced state, explicitly supply its accepted index. Do not
advance/restore the calculation implementation separately while using the adapter; reconstruct it
with the correct index afterward. For both legacy and multiport calculation implementations, exposed timing/dt/time are checked before
and after stepping. Exposed time must equal t0+(accepted index+clock_offset)*dt.
calculation implementations omitting these attributes rely on the caller declaration; physics is still
the calculation implementation responsibility.
Validation failure leaves the adapter usable without invoking the calculation implementation.
A calculation implementation exception invalidates the adapter; no calculation implementation rollback is invented.
This is not an MPI or whole-coupled-step transaction.

```sh
python -m salmonpy.examples.field_inputs
```

The installed-wheel example verifies solver LD/direct equality and custom staggered
E/H delivery. Local solver SBE/direct parity is covered by tests. Isolated solver connection and MPI transport use separate APIs and validation described below.

## Experimental isolated solver E connection (source checkout)

The bundled standard runtime now has a separate validation-only
`SALMONPY_TDDFT_WORKER=E3` protocol: `INIT_E dt capacity E0`, `STEP_E Ex Ey Ez`,
and replies `SALMONPY_TDDFT_E_V3 step delta_dipole[3] total_dipole[3]`.
Values use atomic units; dipoles use e·bohr. The electronic dipole change and total
charge dipole match solver `rt.data` conventions. They are not current density.
Do not infer a dipole derivative or divide by the vacuum-cell volume implicitly.

This first validation covers isolated, fixed-ion, unpolarized PZ, scalar
pseudopotentials, one rank and midpoint propagation, with zero initial E. The
field passed at step n is the E used by solver `calcVbox` at index n. The batch
reference prepares that sample from -(A[n+1]-A[n])/dt; no hidden A reconstruction
occurs in the worker. AETRS, external dipole sources and magnetic coupling are not
supported. Periodic TDDFT continues to use the original A-only protocol.

Developer checks: `tools/test_isolated_reference.py` prepares a small C2H2 batch
reference; `tools/test_isolated_worker.py` compares the new executable, interleaves
two independent child processes through FieldAdapter, and checks replayed E
history. `tools/isolated_worker_driver.py` is a validation tool, not an installed
public loader or an atomic snapshot/restore API. A calculation implementation error closes its child.
The tests do not establish optical convergence or full solver reentrancy.

Use an explicitly built, source-audited executable; existing release runtimes do
not thereby gain E support. The public isolated loader and in-memory replay are now documented in
ISOLATED_TDDFT.en.md, requiring a local binary-bound validation record.
Disk replay is documented in ISOLATED_TDDFT.en.md; MPI packets are described below. Prebuilt catalog distribution remains pending. 

## Explicit MPI A/E/H transport

Construct `ResponseSession(..., field_contracts={point_id: contract, ...})` on
all ranks, then call `session.step_fields({point_id: FieldPacket(...), ...})`.
Only the field leader supplies the mapping; others pass None. Keys are integer
transport point IDs from the plan. Required ports, clocks, units, positions and
gauge agree before state creation. All inputs are checked before updates;
receivers reconstruct immutable packets and validate them again. calculation implementation states
implement step_fields and return three-component physical charge-current density
j at the explicitly declared integer/half-step time from zero. Declare exactly one j output with point sampling and
offset zero or one-half; any calculation implementation output declaration must match. FieldAdapter also checks declared calculation implementation timing. Undeclared ports are omitted.
The legacy step(A) remains available without contracts; modes cannot be mixed.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 3 python -m salmonpy.examples.mpi_field_inputs
```

The sample uses synthetic current models. An isolated TDDFT dipole is not a
current-density return value. No A/E conversion, temporal/spatial interpolation,
or dipole normalization is inferred: supply explicitly sampled fields matching
FieldContract. calculation implementation failure invalidates the session without whole-session
rollback. Reported field-value bytes exclude packet metadata and are not measured
network traffic. solver field/coupling drivers do not automatically use this API.

## Explicit time and space interpolation

`salmonpy.field_sampling.SampledField(quantity, times, positions, values, unit)`
retains immutable point samples with values[time,site,3].
`sample(time=..., position=..., weights=..., temporal='exact'|'linear')` returns
FieldValue. Supply nonnegative spatial weights summing to one and reproducing the
requested position. This validates a chosen stencil, not its physical suitability.
Exact sampling requires a stored timestamp; linear sampling requires bracketing
history. No extrapolation, nearest-time snapping, or unit conversion occurs.

`sample_packet(contract, step_index=..., histories=..., weights=..., temporal=...)`
uses each required port's own clock to construct FieldPacket. Histories and
weights are mappings keyed by required quantities. Only point sampling is
supported; interval averages are not relabeled. Required H needs an H history.

```sh
python -m salmonpy.examples.field_sampling
```

The example uses synthetic affine fields. A/E extraction is described below; the feedback driver supports only the schedules documented below. H extraction is described below.
Interpolation alone does not establish a self-consistent feedback scheme.

## Extract A/E samples from a coupled field

`NativeEHField.sample_fields()` and `MultiscaleField.sample_fields()` return
A/E SampledField objects after at least one successful step. This is a local
read without communication or updates. Samples are detached immutable copies;
rows follow field.point_ids and positions are in bohr. No H key is returned.

- FDTD updates of E and H: A at (n+1/2)dt, E at n*dt; registered macro-cell centers.
- Multiscale1D: A at n*dt, E at (n-1)dt; material-cell x, y=z=0.

Retain samples over time and concatenate times/values with identical quantity,
units and positions into SampledField for explicit interpolation. Initial,
closed or failed fields are rejected. mpi_coupled_tddft saves field_samples.npz
with A/E, A_time/E_time, positions and point_ids, in atomic point-sample units.
This is not H data or a wavefunction restart. solver H extraction is described below; packet feedback is available through the limited schedules below.

## Explicit collective solver H read

With an explicitly built H-enabled ABI, every field rank calls
`magnetic = field.sample_magnetic_field()`. After the first step it returns raw
H at (n+1/2)dt, spatially averaged to macro points, as SampledField. This differs
from solver observation-file H, which is temporally centered at n*dt.
Reading does not advance the field or depend on observation stride. Libraries
without sp_eh_sample_h reject collectively. Unlike local sample_fields(), this
method must not be called only by the field leader.
The coupling example's --sample-h adds H/H_time to field_samples.npz. This does
not enable magnetic material physics, H-to-B conversion or packet feedback.

## Explicit packet feedback driver

Construct PacketCoupledStepper(response, field) and call step() on every context
rank. The response needs field_contracts; field is supplied only on field ranks.
Mapped material positions are one-to-one and must match exactly in atomic units.

| Field | Input port timing | Returned j |
|---|---|---|
| NativeEHField | A/H offset 1/2, E offset 0; all lag 0 | offset 1/2 |
| MultiscaleField | A offset 0 lag 0, E offset 0 lag 1; no H | offset 0 |

TimeSpec t0/clock_offset are zero; dt matches and sampling is point. State-local
time remains n*dt; physical port/output time includes its offset/lag. Declared
calculation implementation output must agree. H capability, unavailable future samples and position
mismatch are checked before advancing. Initial feedback is explicitly zero.
Order is field(previous j), sample, material, next feedback. A runtime failure
invalidates response without global rollback. Results retain field_time,
current_time, per-component SampledField values, and J_charge.

```sh
mpiexec -n 3 python -m salmonpy.examples.mpi_packet_coupling NEW_OUTPUT
mpiexec -n 3 python -m salmonpy.examples.mpi_packet_coupling NEW_NATIVE --field native --build BUILD_JSON --ports eh
```

Models in this example are synthetic. Dipoles are not current density, and no
magnetic material/self-field physics is inferred. Legacy CoupledStepper remains.
The new driver requires explicit packet calculation implementations; it does not silently adapt
existing TDDFT/SBE providers. General interpolation/subcycling for this packet driver remain follow-up. For periodic A-only coupling with finer light updates, explicitly use [FieldSubcycledStepper](COUPLED.en.md).

### Existing A-driven bindings

Use `packetize_A_binding(binding, field_phase='endpoint')` from
`salmonpy.material_response` to explicitly wrap an existing A→j binding for
Multiscale1D. Select `field_phase='yee_half_step'` for FDTD updates of E and H coupling.
Supply the matching per-point `field_contracts` to `ResponseSession` as above.
The provider, material identity, execution/reduction policy and current sign are
preserved. Each state owns its accepted A history. Wrapped callbacks may implement
`step(A)` or `advance(A_old, A_new)` and must declare endpoint A/j timing.

This changes the declared physical port phase, not the worker's local clock or
numerical update sequence. Zero initial A is required; calculation implementations without an A
accessor must honor that initialization contract. Do not apply this mapping to
an absolute-time-dependent custom model without checking its interpretation.
`response.timing_records()` includes both original and mapped clocks. No E/H
conversion, interpolation, or dipole normalization occurs.

Run the existing sample with `--adapt-a` for the explicit adapter, or `--legacy`
for comparison. Add `--runtime RUNTIME --bundle GS_BUNDLE` to use two independent
managed TDDFT workers (the bundle must contain `rt.inp` and restart data).
Use three ranks, one thread per worker; this small regression is not a physical
convergence test. The solver route additionally requires `--field solver --build
BUILD_JSON`. Runtime loading/building remains explicit.

This adapter requires leader_only execution and one rank per material group.
Collective material calculation implementations are rejected before startup; field-side MPI is separate.

## Connecting an external FDTD program

Use the existing `FieldAdapter` between an external FDTD host and material states. Host callbacks own interpolation to material positions, unit conversion, Yee E/H half-step offsets and deposition of the returned current. The external solver keeps its own types, mesh and MPI partition. Connect `sample` and `deposit` below to that solver.

```python
# adapter = FieldAdapter(state, contract, legacy_quantity='A' or 'E')
def exchange_one_step(adapter, state, sample, deposit):
    n = adapter.step_index + 1
    packet = sample(n, adapter.contract)
    adapter.step_fields(packet)
    deposit(n, state.time, state.current)
```

`sample(n, contract)` returns a `FieldPacket` at the declared times, positions and units. `deposit` is the host function receiving current. LD step returns both P and j, so use `state.current` rather than treating its entire return value as current. Read `state.polarization` separately if needed. Crystals require A/c. If the external FDTD provides only E/H, converting E to A requires a separately specified gauge, integration history, initial value and sampling schedule; a single E sample is not A.

This example exchanges one material point only. The host defines Maxwell update order, substeps, MPI and charge/work-conserving interpolation/deposition. If deposit fails, the electronic state has already advanced. For whole-coupling retry, snapshot field, material and deposition history before advancing, restore all of them and recreate FieldAdapter at the restored step index. SALMONpy does not automatically capture external solver state.

## Integrating E into A/c for crystals

`ElectricToVectorPotential` sets scalar potential to zero and integrates local E using `E = -d(A/c)/dt`. It supplies a uniform-field/local crystal response; it does not transform wavefunctions or switch a Hamiltonian's gauge. Pass E directly to a length-gauge molecular model.

```python
from salmonpy.field_input import ElectricToVectorPotential, FieldValue, FieldPacket

convert = ElectricToVectorPotential(
    dt=optical_dt, sampling='endpoints', initial_A=(0., 0., 0.),
    initial_E=E_at_start, time0=start_time, position=material_position)
# Interpolate external FDTD E to the material position first.
e = FieldValue(E_next, time=start_time + optical_dt,
               position=material_position, unit='E:au')
a = convert.step(e)
# Submit when the next electronic endpoint has been reached:
# material_adapter.step_fields(FieldPacket(A=a))
```

For integer-step E use `sampling='endpoints'` and supply initial_E:
`Ac[n+1] = Ac[n] - dt*(E[n]+E[n+1])/2`.
For half-step E use `sampling='midpoint'`, without initial_E:
`Ac[n+1] = Ac[n] - dt*E[n+1/2]`.
Both return A/c at integer step n+1. H timing does not select the method.
Fortran performs the integration for all three components, including circular polarization.

Initial A/c defaults to zero; match the material state's initial A/c. Inputs use atomic units, positions use bohr, and each E must already be interpolated to the declared fixed position. When light takes smaller steps than electrons, integrate every optical step and supply the A/c at the matching electronic endpoint. Returning current to optical substeps is a separate coupling rule; this converter alone does not implement bidirectional multirate coupling.

`token = convert.snapshot()` and `convert.restore(token)` preserve A/c, previous E and step index in memory on the same converter. Restore the field and material states as well. The token is not a disk format surviving process exit. Invalid clocks, units, positions and numerical overflow leave this converter unchanged; external solver/material states are not automatically rolled back.

This is not a general spatial gauge transformation, magnetic-field reconstruction, unit conversion or interpolation. E history at one point cannot determine a general magnetic field or scalar potential. Use the spatial E/H interface when a uniform A/c approximation is inappropriate.

## Matching declarations

Keep `FieldContract.units` consistent with each input port's `unit`.
For a custom SI-valued H input, declare both `InputPort('H', unit='SI:A/m')`
and `units={'H': 'SI:A/m'}`. No conversion occurs. Point packets require
axes `('xyz',)` and spatial sampling `point`. The A gauge declaration must match
the Hamiltonian selection; E/H themselves use `gauge-invariant`.

PacketCoupledStepper checks the response declarations against the sample positions, times and units supplied by its field calculation. For example, Multiscale1D provides endpoint A and one-step-lagged E; unavailable endpoint E or H is not silently interpolated. Different position units, local clock origin, current metadata or already advanced states are rejected at setup. This interface passes fields evaluated at a single model position, rather than spatial E/H across a molecule.

## Local time integration versus spatial molecular fields

`ElectricToVectorPotential` integrates the E history at a material point with zero scalar potential. Initial A/c is an integration constant; endpoint sampling also requires initial E. This three-vector conversion alone does not represent a spatially varying molecular near field.

Use dedicated spatial inputs such as `GridFieldSeries` for molecular E/H. That route constructs an electronic scalar-potential term from E and spatial A/c with nonlocal-potential phases from H, assuming H=B in vacuum. Distinguish it from uniform-E driving. See [molecular coordinates and field timing](ISOLATED_TDDFT.en.md#near-field-coordinates-and-eh-sample-times).
