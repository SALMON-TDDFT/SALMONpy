# Two-level MPI response foundation (experimental)

[日本語](DISTRIBUTED.md)

Python splits the launched MPI job into solver groups. A material group owns one
or more stable macro-point IDs. Each point gets an independent response state.
The field group distributes prescribed A/c and receives physical charge-current
density in point-ID order. All values use atomic units; A and current correspond
to successive fixed-dt endpoints, with initial A=0. This is a response service,
**a prescribed-A service by itself**. Add the [solver coupling entries](COUPLED.en.md) for internally parallel TDDFT and E/H field stepping.

Install the optional `salmonpy[mpi]` dependency in an environment with a compatible
MPI installation. Ordinary import of SALMONpy/distributed does not import MPI,
compile code or start ranks. Start the Python job once with mpiexec or your
scheduler; each MPI rank runs Python and calls the same collective interface.

```sh
mpiexec -n 5 python -m salmonpy.examples.mpi_response NEW_JSON
```

The sample uses one field-role rank and two material groups of two ranks each,
with one macro point per material group (IDs 10 and 20) and different material coefficients. Its user-defined memory
law is synthetic; it is not a physical material model or FDTD calculation.

## User-supplied material preparation and response

`MaterialBinding(key, provider, backend)` separates the two replaceable objects.
Reuse the same binding instance for points using one material key. Provider
`identity` must identify its version **and configuration**, consistently on every
rank. `prepare(context)` returns provider-owned immutable initial data. It may
load any user format; no SALMON data structure is required. calculation implementation `identity`
has the same consistency requirement. calculation implementation implements:

- `execution`: `collective` (all group ranks execute) or `leader_only` (currently
  requires a one-rank material group).
- `reduction`: `sum` (one local contribution per rank) or `leader` (leader already
  holds the complete current; other ranks still return finite three-vectors).
  In unprotected performance mode with field-driven A, the material group reduces
  consecutive `sum` currents in blocks of up to 1,024 points. Callback order is
  unchanged. MPI summation order can affect rounding. Local values are checked
  per point and reduced values at the end of each block.
- `create_state(initial, point_id, dt, context)`: returns a fresh state with
  `step(A_new)` and `close()`. The response is a finite three-vector of
  **physical charge-current density**, not electron-number current or total current.
  Custom states exposing `advance(A_old, A_new)` are also accepted; the service owns the accepted A passed to them.

Callbacks receive `SolverContext`: only their solver communicator, group name and
point IDs. All members call the same points in the same order. Do not access
MPI_COMM_WORLD for calculation implementation collectives, initialize/finalize MPI, mutate shared
initial data, or return one mutable state for several points. State close is
collective within its group when the implementation requires it. A failing
prepare/create callback must collectively release its own partially constructed
resources before raising. The service releases previously completed states.

`ParallelPlan` validates exclusive rank/point ownership and exactly one field
group. `ParallelContext.create(world, plan)` collectively checks plan agreement
before Split. `ResponseSession(context, bindings, dt=...)` collectively prepares
states. Every rank calls `ResponseSession.step(A)`; only the field-group leader supplies a
float64-compatible `(number_of_points,3)` array, others pass None. Every field
rank receives J in `plan.point_ids` order; material ranks receive None.
Providers/calculation implementations must not change their identity/configuration while a session
is active. Contexts, communicators and states are not thread-shareable.

Invalid drive inputs are rejected before evolution. A calculation implementation step failure marks
the session unusable on every group; there is no cross-group rollback. Close the
session and restart from a known initial state. solver process failure or a user
callback deadlocking inside MPI requires launcher-level timeout/cancellation;
Python exception agreement cannot recover it. Close sessions and detach from calculation libraries
before closing ParallelContext. MPI finalization belongs to the Python job owner.

`LDMaterialProvider(model)` and `LDResponseBackend()` reuse the existing LD state.
They compute E_new=-(A_new-A_old)/dt and return physical J from LDState.step.
Their identity is `salmonpy.ld.a-endpoints/1`; this **does not implement the
semi-implicit legacy FDTD LD coefficients/Q coupling**. Do not substitute it into
that update schedule. The public TDDFTState/SBEState current is already charge
current j; do not negate it again. A raw J_matter observable needs one explicitly
declared conversion. The response service never guesses the meaning of user current.

## Fortran subgroup attachment

Build explicitly from a newly prepared external source, using the same MPI
installation as mpi4py (currently GNU-compatible mpifort, macOS/Linux):

```sh
python tools/prepare_salmon_runtime.py NEW_SOURCE
python tools/build_parallel_bridge.py NEW_SOURCE NEW_BRIDGE --fc mpifort
```

An installed wheel includes these tools under `salmonpy/_runtime_source/tools`;
locate the directory with Python's importlib.resources. Builds keep source/object
audits and write build.json, hashes and logs. The MPI bridge is calling program-specific and
is not bundled with a serial runtime or automatically compiled. Python and
Fortran must link a compatible MPI ABI; a runtime-name/initialized-state check is
an additional guard, not universal ABI certification.

Pass its library path and build.json SHA256 to
`NativeParallelContext(context, library, sha256)`, or use the sample's optional
`--bridge PATH --sha256 HASH`. The bridge accepts the process-local Fortran handle
from mpi4py, checks integer representation, and the SALMON communication module
duplicates the supplied subgroup. Default communication and barrier then use
that subgroup. Detach frees only the duplicate, never MPI itself. `info`, `sum`
and `barrier` expose attachment diagnostics; they are not solver entry points.
One solver attachment per process/library is currently allowed. The solver
MPI test also checks legacy comm_init/comm_finalize while attached.

Use [COUPLED.en.md](COUPLED.en.md) for field/electronic coupling and [NATIVE_GS.en.md](NATIVE_GS.en.md) for retained ground states. Same-material independent states are described in [SHARED_TDDFT.en.md](SHARED_TDDFT.en.md) and [SHARED_HSE.en.md](SHARED_HSE.en.md); different-input registration is in [TDDFT_REGISTRY.en.md](TDDFT_REGISTRY.en.md). Check each route for layout and restart support. One MPI attachment does not imply one electronic state. Batch FDTD and process-isolated TDDFT retain their route-specific execution conditions.

For a collective create_state callback, every group rank must either return successfully, or all must release partial resources and raise. Mixed success/failure across ranks is outside the callback contract. Context close is collective over all groups and checks that no group still has dependents before freeing the shared leader communicator.


## Process-isolated TDDFT adapter

`TDDFTMaterialProvider(bundle, input_file, runtime=managed_runtime, max_steps=...,
threads=1)` verifies the managed runtime's `tddft` and `single-rank` capabilities.
Its identity includes input-file contents, assets, binary checksum and worker
settings. Preparation lazily snapshots the bundle in each material group and
rejects changes since identity creation. Close the provider after session use;
already-created states own copies and survive provider closure. Each point gets
its own existing TDDFT worker, including wavefunctions, Hartree history and output
directory. No new propagation algorithm is introduced.

`TDDFTResponseBackend()` is `leader_only`: **each material group must have exactly
one MPI rank**. One group may own several points, processed sequentially. Every
point retains a separate resident serial subprocess and its memory/files. Budget
memory for every point and CPU threads for active workers; the MPI rank count is
not the count of all OS processes. This serial-worker calculation implementation does not provide
internal MPI; use the [separate solver calculation implementation](COUPLED.en.md) for that and E/H coupling. `TDDFTState` already
returns the physical charge-current density j = −J_native; the service does not negate again.
The supported XC/propagator scope is exactly that of the existing TDDFT worker.
It loads a prepared GS; it does not run DFT preparation automatically.

```sh
mpiexec -n 3 python -m salmonpy.examples.mpi_tddft RUNTIME GS_BUNDLE RT_INPUT NEW_JSON
```

The standard example keeps two independent electronic states across two one-rank material
groups. It supplies short synthetic A ramps, not a validated laser experiment.
Converge the GS, spatial grid, k points, bands and timestep for real calculations.
The example aborts its entire MPI job on an error to avoid stranded peer ranks.

Custom loaders returning an existing TDDFTInitialState must wrap it in `TDDFTPreparedState(initial, managed_runtime)`. The TDDFT calculation implementation independently rechecks serial-runtime capability and executable checksum before spawning. An unwrapped or mismatched initial state is rejected.

The basic example assigns one point per group; this is not a global limit. Explicit shared_model/points_per_group supports several independent same-material points in one group. Supported different-input placement uses registry_model/model_groups. Group members process points in the same collective order; rank count and point count differ. Process-isolated leader_only TDDFT groups remain single-rank, with a separate serial worker per point. LD-dominated runs keep many LD states on each spatial FDTD rank. Follow the selected route for restart, XC and SOC: this does not certify arbitrary combinations or concurrent threaded calls.

For one serial model contract, the explicit conformance checker and the point-MPI adapter, see [MATERIALS.en.md](MATERIALS.en.md).

For explicit identity propagation/output in MPI response sessions see
[MPI_IDENTITY.en.md](MPI_IDENTITY.en.md). `PointRun` remains serial. `PointState` disk save/restore is supported through
[point restart](POINT_CHECKPOINTS.en.md), which replays managed TDDFT history.
It is not direct restoration of the whole distributed session; use the
[restart-entry table](CHECKPOINTING.en.md) for coupled direct restart.

Before provider preparation, ResponseSession validates optional calculation implementation.supported_group_sizes: a nonempty tuple of unique positive integers. Declarations must agree across all groups; tuple order is irrelevant. Undeclared calculation implementations retain existing execution/reduction checks, without capability certification. The A-packet wrapper forwards the original declaration.


[Shared HSE multipoint placement and protected direct resume](SHARED_HSE.en.md#normal-mixed-mpi-sessions).

For opt-in standard TDDFT shared models and multipoint groups, see [SHARED_TDDFT.en.md](SHARED_TDDFT.en.md).


## Minimize outer collectives

Application-wide communication is limited to necessary setup, consistent failure
agreement and explicitly requested final aggregation. Runtime validation record reuse is
rank-local. The validation-only mpi_runtime_receipt example uses one setup bcast
and one final gather to rank 0, without allgather, health allreduce or Barrier.
The final gather itself shows caller MPI remains usable; reports are not copied
to every rank. The script terminates after reporting and never starts a solver.

NativeEHField.advance coalesces its Python wrapper's subgroup checks from six
collectives to two: (local input error, current values), then (solver status,
finite E, finite candidate A, integration error). Every member sees the same
records and decides identically. No reduction of solver physical communication
is claimed. Signed-zero equality, before-entry rejection, recoverable solver
rollback and commit-after-agreement are preserved. No numerical update changes.

Keep model-internal physical sums/halos and required failure decisions.
ResponseSession now scatters A rows only to their owning material leader, then
broadcasts those rows only within that material group. Field groups receive no
response-service input payload; singleton groups need no subgroup broadcast.
Field packets are similarly scattered as per-owner dictionaries, preserving
values, units, positions and clocks. J already gathers local owner contributions;
the callback and solver update order is unchanged. solver spatial return routing is described in COUPLED.en.md.

Root need not be first in plan order; point IDs and owning groups may interleave
and own different counts. Cached routing indexes restore global J order without
repeated per-step point searches. communication_report records received_A_rows_by_group;
logical_A_bytes_per_step is the logical dataset size, not measured network traffic.
No new world collective is added. Existing error/finite agreements are retained.

For checkpoint compatibility response._A retains a global-indexed shape: only
owned rows are current on material ranks, and only the field leader retains full
response-service A history. Nonowned/private rows are placeholders, not replicated
output. Use field-leader point archives for global observations. Old checkpoints
with full rows remain readable. solver field A/E and physical state data are not
replaced by placeholders. solver spatial J routing is described in COUPLED.en.md.
Adjacent outer input checking is also coalesced as described in COUPLED.en.md; full solver communication is not claimed optimal.


## Spatially owned FDTD called directly from Python current routing

With a matching runtime, CoupledStepper and PacketCoupledStepper query
`sp_eh_current_mask` once after field initialization. A point current is sent by
Scatterv to every field rank owning an edge touched by its transpose sample-map
deposit, rather than only the rank owning the point center. Boundary-crossing
points reach both sides; empty owners receive zero current entries. The three
components of an owned point travel together; this is not component-level compression.

The field leader retains globally ordered J for output and checkpoints. Other
field ranks retain the global array shape, but only owned rows are meaningful.
Use leader output for full-point analysis. A/E samples, edge weights, the
E→LD→H update order, collective failure decisions and restore guarantees are unchanged.

The new `sp_eh_step_owned` ABI accepts packed local point currents. The existing
`NativeEHField.advance(J)` still requires identical full-point J on every field
rank. Older runtimes without this ABI, Multiscale1D and standalone ResponseSession
keep replicated results. Build explicitly; importing or starting a calculation
does not rebuild a runtime automatically.

Checkpoint formats and MPI compatibility rules are unchanged. Full-row J saved
with the same compatible runtime and decomposition can resume by selecting the
owned rows. This does not bypass binary or MPI-layout compatibility checks.
The field manifest records `current_routing` and `current_rows_by_field_rank`;
explicit `communication_report()` rank records expose `received_current_rows`.
These are logical point counts, not measured network bytes.

With multiple field ranks and direct communication, field ranks 0, 8, 16, …
write the owner list. Multiple writers split the encoded JSON into contiguous
extents differing by at most one byte. A rank may send fragments to several
writers in blocks of up to 128 KiB. Each extent of at most 128 KiB is written
in one operation. Writers need read and write access to
the same temporary file on storage supporting concurrent disjoint writes and
same-directory replacement. Explicitly reading `field.manifest` on the leader
loads the owner list from the latest published file. Keep that file in place
and unchanged until access. Leader-based current scatter retains a packed table.

See COUPLED.en.md for status-bearing A/J transport, failure-only explanatory Bcast and current communication counts.

communication_report() emits measurements; it is not restart data or calculation input. Times include waiting and work in the measured regions; calls counts measured region invocations, not all MPI messages. Byte counts are logical arrays, not total network traffic. An unavailable clock yields None seconds rather than calculation failure. Editing the returned record does not change internal measurements. Report collection is itself collective; call it in matching order on participating ranks only when a report is needed.

For output on rank zero, call `communication_report(writer_only=True)` on every
participant in matching order with the same flag. Only rank zero of the original
communicator receives the report in plan group and solver rank order. Other ranks
return `None`. Omitting the flag retains the report on every rank.
Rank zero expands measurements in blocks of up to 128 ranks within each group. The final report still contains one record per rank.

On a uniform grid, `assemble_native_layers` exchanges A/J at every electronic
site. Set `observation_ids=(201, 1, 104)` to select FDTD probes in that order
or `observation_ids=()` to disable probes. Supply distinct one-based transport
IDs. Omitting the selection monitors all sites. The report includes explicit
selections in `observation_ids`. Select only the probes needed to limit output volume.

For regular layer assemblies, `calculation.observations` is a read-only sequence.
It derives each position on access from the grid and layer layout. The default
selection and explicit `range` objects retain compact ID ranges. Arbitrary lists
retain the selected IDs. Slices return tuples of the requested positions.
Both `tuple(calculation.observations)` and `dataclasses.asdict(calculation)`
materialize all selected positions.

For consecutive layer layouts averaging at least eight sites per layer, a
runtime with `sp_eh_init_layers` accepts six integers per layer. Other layouts
and older runtimes use the full grid index array. Both paths use the same
checkpoint index format.

More than 200 probes require a rebuilt native library with dynamic storage.
Python emits `&observation_storage` before `&maxwell` with positive dimensions
`probe_rows` and `energy_slots`. For handwritten inputs, provision both dimensions
to cover the requested indices. Without this declaration the legacy defaults
are 200 rows and 100 energy slots. Array element counts must fit the native
communication count. Coordinate grids retain their single probe.

Embedded uniform-grid runs with more than 200 grid-aligned probes write
`obs_group_<number>_rt.data` when plane diagnostics and legacy restart output
are disabled. The number is the field rank divided by 64, rounded down.
Empty groups create no file. Use a shared directory supporting 64-bit POSIX
positional writes. Each sample is ordered by field rank, then by probe ordinal.
Files retain a `.partial` suffix during writing and on early stop. Close checks
sample counts, file size, header, row boundaries and unwritten ranges before
publishing each file after all field ranks agree. All field ranks in the file group,
including those without probes, must be able to read the shared file.
They check contiguous ranges covering each row once, with row counts differing
by at most one. The first group rank also reads the header. Publication is per file.
Use only outputs from a run marked `completed`, since older files or a subset
of published groups can remain after failure. Rows contain
one-based probe ordinal, time, Ex, Ey, Ez, Hx, Hy and Hz. Map ordinals through
`observation_ids` for explicit selections. The header identifies the unit
system. Standalone runs retain per-probe files.

For coordinate grids, call this on every rank before `ParallelContext.create`
to select a decomposition and group independent cells. This example uses
eight ranks and point IDs 0 through 7.

```python
from salmonpy.coupled import CoordinateEHField

plan, selected_grid, report = CoordinateEHField.plan_layout(
    world, shape=shape, grid=(4, 1, 1), points=points, bindings=bindings,
    field_ranks=4, material_groups=4, ranks_per_group=1, points_per_group=2)
```

Use the same layout arguments everywhere. Only rank zero reads the point and
binding maps during selection and receives the comparison report. When all
points share one MaterialBinding instance, the planner compares contiguous,
striped and owner-paired groups. Mixed bindings, omitted bindings or an explicit
group_by_stripe keep membership fixed. Passing plan=existing_plan in place of
the regular layout arguments also selects only the grid. Create the context
with the returned plan and pass `grid=selected_grid, balance_grid=False` to
CoordinateEHField. Each field rank still needs its point map at field setup.
Existing contexts retain their original membership.

For uniform layouts with the field ranks first, skip the full group list with
`ParallelPlan.regular(field_ranks=16384, material_groups=155904, ranks_per_group=4, points_per_group=8)`.
The field group is named `field`. Material names start at `m0` and point IDs at 0.
Use `prefix`, `first_group`, `name_step` and `first_point` to change numbering.
Layer assembly uses this path when every electronic layer fills whole groups
of the same size and rank count without explicit model sharing. Bindings are retained by electronic layer.
Use `assembly.required_ranks`, `assembly.point_labels()` or
`assembly.record(include_points=False)` to avoid building full point records.
Each `assembly.record()` call generates a detached report including every point.

Plans with at least 16 groups can store sequentially numbered material groups
as one rule after checking every name, rank and point. Material rank and point
intervals must each have a fixed length and follow consecutively. The field
group can appear anywhere. Context creation pins the local group. Each read of
`plan.groups` expands the full tuple for compact plans. Use `context.group` in
loops and compare remote groups by value. `group.point_ids` returns a sorted
tuple. Use `dataclasses.asdict(group)` for dictionary conversion.

Regular rank sequences use compact storage. Reading `group.ranks` returns a tuple
in the original order. On large plans, explicitly accessing `session.bindings`
materializes and retains the complete dictionary. Ordinary updates use local
bindings only. Neither access requires MPI communication.

After direct A/J stepper setup, any rank can call `session.route_diagnostics()`
before the first update. This local query returns `None` without direct routes.
The communication report includes the same `route_diagnostics` entry.
Under `metrics`, `messages` counts A sends plus J receives per electronic step,
`payload_bytes` counts three doubles per row transferred, `owned_rows` counts J
destinations and `drive_rows` counts A sources. Each metric reports the peak
world rank (first in field order on ties), its fraction of the total
(`peak_share`), and ratios to the mean across all field ranks (`peak_over_mean`)
and across ranks with a positive value (`peak_over_active_mean`). Peak rank and
ratios are `None` for an all-zero metric. `empty_field_ranks` counts field ranks
without J rows. `extra_shared_rows` counts additional copies due to sharing.
These estimates exclude field grid work, intra-group exchanges and control traffic.

To avoid retaining the full list of rank dictionaries, call
`session.save_communication_report("communication.json")` in matching order on all ranks.
Only rank zero of the original communicator uses the path. It writes one rank at a time
in the `salmonpy.communication/1` JSON format and can hold its own block and the block
currently being received. Memory also depends on the length of error messages. The parent directory must exist and support hard links.
Existing files are never replaced. All ranks return `None` on success. On a write
failure the writer drains outstanding group sends before all ranks raise `RuntimeFailure`.
