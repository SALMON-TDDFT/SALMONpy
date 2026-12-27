# Create independent fast hybrid-functional calculations for the same material

[日本語](SHARED_HSE.md)

Use this when applying different light pulses to the same material, or placing
the same material at several macro points. Atomic structure and symmetry inputs
are shared; each calculation has its own wavefunctions, excitation history and
current history. Advancing one calculation does not change another.

Prepare the shared model with `NativeFastHSEBackend.open_model(initial, dt, context)`.
Use `model.new_state(...)` to start independent calculations from the original
ground state. Material-input checking/copying and MPI attachment occur once;
electronic initialization occurs on the first `new_state` call.

```python
from salmonpy.fast_hse import FastHSEMaterialProvider
from salmonpy.fast_hse_mpi import NativeFastHSEBackend

initial = FastHSEMaterialProvider(gs_directory, max_steps=100).prepare(context)
model = NativeFastHSEBackend(build_json, work_root).open_model(initial, .001, context)
states = []
try:
    with model:
        a = model.new_state('point-a')
        states.append(a)
        b = model.new_state('point-b', dt=.002, capacity=100)
        states.append(b)
        ja = a.step([0., 0., 1e-4])
        jb = b.step([1e-4, 0., 0.])
        # Use a distinct shared filename for each MPI rank.
        a.checkpoint(rank_checkpoint_path, False)
        restored = model.new_state('point-a')
        states.append(restored)
        restored.checkpoint(rank_checkpoint_path, True)
        j_next = restored.step([0., 0., 2e-4])
finally:
    for state in reversed(states):
        state.close()
    model.close()
```

`context` supplies `solver_comm` and `point_ids`; a caller-owned ParallelContext
can be used. All subgroup ranks call in the same order from the main thread.
The communicator must remain alive until every state/reference to a shared model is closed.
Input/library validation happens before the solver initialization is consumed; the
import itself loads no MPI or Fortran/C library and does not compile/download.

`new_state(point_id=None, *, dt=None, capacity=None)` defaults to the model's dt
and prepared maximum steps. Omitted point IDs get sequential integers. Explicit
string/integer IDs are retained on `state.point_id`; tokens are separate solver
identifiers. Each state owns A/current/clock/capacity, HSE histories and its own
output basename. `state.model_identity` identifies the common material snapshot.
Passing dt/capacity does not mutate the model or sibling states. The initial
source may be reused; keep the verified work copy unchanged.

The existing state methods `step(A)`, `advance(Aold,Anew)`, `checkpoint(path,False)`,
`checkpoint(path,True)` and `close()` retain their meanings. Direct load requires
a fresh state with matching dt/capacity and the same binary, GS/input and MPI
partition; it restores internal history without replaying accepted steps. The
calling program authenticates saved files/identity. Text logs start with the new state's
label; numeric restoration does not merge old text output. Ordinary protected
step journals select only that state's two streams, so rollback does not truncate
a sibling's output in the common directory.

`model.close()` prevents new creation; existing states can finish. It detaches
only after the last state closes. Closing all states while the model stays open
still permits fresh creation, without retaining a full hidden electronic state.
The model context manager does not close surviving states: always close them in
`finally`. A never-initialized closed model releases its unused Python reservation.
No MPI cleanup is triggered by Python garbage collection.

Scope of the legacy `open_model` route: one immutable **full-k or symmetry-reduced-k** model/process, default k-only MPI
(ranks ≤ k points) and CPU/main-thread rules; orbital and spatial ownership is described below. Legacy `create_state` remains single-lifetime;
choose it or `open_model` for a process. An explicitly rebuilt runtime must expose
both handle protocol 1 and model protocol 1. The explicit heterogeneous registry below
adds different-input models. Automatic rank reassignment and threaded entry remain separate. With context_mpi_protocol1, initialization children retire at owner close.
Unscoped/model children remain attachment-owned until detach; repeated creation
is not an unlimited resource guarantee.
Budgets and physical-convergence advice remain advisory; inputs are not changed.
A is Cartesian A/c in atomic units, j is charge-current density (minus SALMON
matter current), dt atomic time and energy Hartree. x/y/z/circular drive is allowed.

Run [examples/shared_fast_hse.py](examples/shared_fast_hse.py) explicitly under the
matching MPI, with a prepared full-k zero-internal-pulse GS bundle:

```sh
mpiexec -n 2 python shared_fast_hse.py BUILD_JSON GS NEW_OUTPUT
```

The sample advances two polarizations and verifies fresh direct resume. It checks
composition/restart, not material convergence. See [solver handles](NATIVE_HANDLES.en.md)
for the underlying C ABI and remaining source ownership boundaries.

Prepare an initial bundle containing the GS, pseudopotentials and inputs. Old real-time output files can conflict with protected output names during initialization. Preserve the original results and prepare only the required inputs in a new folder.

## Hybrid functionals covered

HSE06, PBE0 and screened PBE0 are hybrid functionals that share the same exact-exchange
and ACE machinery, so this guide treats them together. API names keep the historical
`fast_hse`/`HSE` prefix for all of them. Common procedures are written once; only the
differences below depend on the functional.

| Item | HSE06 | PBE0 | Screened PBE0 |
|---|---|---|---|
| Input | `xc='hse06'` | `xc='pbe0'` | `xc='pbe0'` with `pbe0_rsh_file` |
| Exact exchange | 25% short range, screened by `hse_omega` | 25% full range | 25% short range, alpha long range, range coefficient mu (from the record) |
| GS bundle | HSE06 GS | GS and `data_for_restart/hybrid_gs.bin` from the same functional and RSH record; never an HSE06 GS | same as PBE0 |
| Propagators | `hse_taylor4`, `hse_taylor4_full`, `hse_ptcn` | Taylor4 (`hse_taylor4`, `hse_taylor4_full`) | Taylor4 |
| ACE factor mode for orbital/spatial MPI | `off` or `learned` | `off` | `learned` (requires the record) |
| Γ-only orbital SCF/RT (packed ACE) | yes (factor `off`) | no | no |
| k-point symmetry | [symmetry guide](FAST_HSE_SYMMETRY.en.md) | not covered | not covered |
| Library capability checked | ACE/mixed/spatial protocols | PBE0 response and PBE0 parallel protocols | same as PBE0 |

GS preparation for PBE0 and screened PBE0 is in [DFT_CONFIG](DFT_CONFIG.en.md#preparing-hybrid-functional-inputs).

## Orbital and spatial MPI

Specify ownership as `decomposition=(k, orbital, x, y, z)`; the electronic group size is
their product. When omitted, every rank in the group owns k points (ranks ≤ k points).
Orbital, spatial (x/y/z) and orbital×spatial layouts are limited only by the states and
the grid:

```python
backend = NativeFastHSEBackend(
    build_json, work_root,
    decomposition=(1, 2, 2, 1, 1),   # orbital 2 × x 2; e.g. (1,2,1,1,1) or (1,1,2,1,1)
    shared_model=True,
)
```

Common conditions for every functional above:

- Full k mesh with k ownership one, fixed occupations (`temperature` and `temperature_k`
  omitted or negative), scalar unpolarized states, fixed ions and `hse_taylor4`.
- Axis-aligned rectangular cell, CPU exchange and `exx_pair_screening='off'`; the ACE
  factor mode follows the table.
- Each orbital rank owns at least one state; spatial ranks stay within the grid.
- The calculation library must declare the layout's capability before GS copying or MPI
  attachment; layouts beyond the old one/two-rank range need protocol 2. Unsupported
  libraries are rejected.
- All ranks of the owning group call in the same order. k-only, orbital-only or
  spatial-only groups are never enlarged automatically.
- Single states and shared models of the same material are supported. Reduced-k
  symmetry, heterogeneous registries, k×spatial and direct full-exchange propagation are
  separate routes.
- Keep GS, pseudopotential and coefficient files and subdirectories as regular files
  inside the input bundle; bundles containing symbolic links are rejected. Work
  directories are separate from the original GS.

Wavefunctions, density, ACE factors and three accepted learning-factor frames keep their
owned spatial rows and orbital columns. Small overlap/rotation matrices are reduced and
replicated within the electronic group, and no application-wide collective is added to
optical substeps. Exact-exchange refresh still uses full-grid/full-orbital scratch on
each rank, so measure peak memory and speed separately. The state's
`checkpoint_decomposition` retains the actual layout; matching checks do not certify
physical convergence or memory savings.

For learned ACE, keep the learning interval, warmup and teacher count unchanged across
restart. `execution_mode="performance"` may be selected when creating the electronic
state; select field, electronics and outer coupling modes together and keep the same mode
at save and restore. Explicit restore failures preserve state/output and allow retry;
automatic recovery from propagation errors is not guaranteed.

### Save and restart

Save the field, electronic states and learning history together. For the same layout
omit `repartition` or set it to `False`:

```python
coupled.save_checkpoint("NEW_CHECKPOINT", comm=world)
# In a separate MPI job prepare receivers with the same GS bundle, layout,
# conditions and total step capacity.
restored_step = coupled.restore_checkpoint("NEW_CHECKPOINT", comm=world)
```

To change the layout, set `repartition=True` on both save and restore, and prepare the
receivers from the same original GS bundle with the new backend `decomposition`:

```python
coupled.save_checkpoint("NEW_CHECKPOINT", comm=world, repartition=True)
# In a separate MPI job prepare the new layout from the same original GS bundle,
# physical grid and conditions.
restored_step = coupled.restore_checkpoint("NEW_CHECKPOINT", comm=world, repartition=True)
```

Keep k ownership one and retain the physical grid/cell/k mesh/XC/library,
electronic/field dt and ratio, learning settings and total step capacity. Do not replace
total capacity with the number of remaining updates, and do not edit the original GS
input merely to change ownership. Replicated densities must agree and are not summed again
across orbital owners; wavefunctions, reciprocal density, ACE factors and learning frames
move by spatial rows and orbital columns into the receiving tiles, while FFT/MPI resources
stay with the receiver. Restoration performs no interpolation, SCF, elapsed propagation
or retraining. Budget donor readback and simultaneous old/candidate state in memory and
I/O estimates.

### Validation records

These are short software comparisons, not physical convergence, large-scale memory or
speed evidence. Layouts not listed are accepted by the checks above but not yet compared.

- HSE06 orbital: one/two orbital ranks, ordinary and learned ACE, orbital 1↔2 direct
  restart and failed-restore retry; checked and performance modes agree in a Mac
  installed wheel.
- HSE06 spatial: x, y and z two-rank splits; a save at electronic 47/field 188 advances
  only the remaining 17/68 updates and matches continuous execution, including 1↔2 and
  x→y/z repartition. Candidate and single-rank I/O failures after 37 updates preserve the
  state; 12 cases per mode agree in a Mac installed wheel.
- HSE06 orbital×spatial: one, two (orbital or spatial) and four (2×2) electronic ranks,
  including four-rank x→y/z; 27 cases per mode agree in a Mac installed wheel, with
  byte-identical exchange/learning payloads across modes.
- PBE0 and screened PBE0: with nonuniform TiO₂ CP FDTD and two field ranks, direct restart
  covers electronic 1↔orbital 2, 1↔spatial 2, spatial x→y/z and 1↔2×2, restoring 47/188
  and running only 17/68. A Mac/Python 3.14 installed wheel agrees between checked and
  performance modes through the normal `FastHSEMaterialProvider` and
  `NativeFastHSEBackend(shared_model=True)` path (short unconverged Si comparison; no
  symmetry, SOC or PT-CN evidence).
- In all comparisons the FDTD side stayed in checked mode.

## Normal mixed MPI sessions

Opt in with `NativeFastHSEBackend(build_json, work_root, shared_model=True)`.
Pass `points_per_group={material_id: 2}` to `assemble_native_layers`; the
`ranks_per_point` value is the MPI width of each group. Every macropoint retains
its own state and ID. Points of the same material are grouped in encounter order,
including across separate layers. Omit the option to retain one point/group.
This is an explicit layout choice; budget warnings never change it automatically.
Known singleton TDDFT cannot share a group; user-written calculation implementations may provide their own
factory. Shared Fortran HSE calculation accepts full-k or an explicitly opted-in same-symmetry model.

`ResponseSession` optionally calls `backend.open_group(initial, dt, context)`
once per local binding. A returned factory supplies `new_state(point_id)` and
`close()`; `None` uses the existing `create_state` path. All subgroup ranks call
the same sequence. The session owns the factory, closes states before it, and
attempts cleanup of all created states even if one cleanup fails. Reusing a calculation implementation
object does not implicitly cache live sessions. User calculation implementations need no inheritance.

The installed normal sample supports `--hse-points-per-group 2`:

```sh
mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native \
  STANDARD_BUILD RUNTIME HSE_GS NEW_OUTPUT \
  --layers mixed_shared_hse_layers.json \
  --fast-hse-build SERIAL_HSE_BUILD --fast-hse-mpi-build MPI_HSE_BUILD \
  --hse-ranks 2 --hse-points-per-group 2 --steps 256 --dt .003 --protect-steps
```

Obtain the JSON with `importlib.resources.files('salmonpy.examples')`; use the
path to `mixed_shared_hse_layers.json`. It contains LD, SBE and two HSE points:
4 ranks with sharing, 6 without. `mixed_shared_tddft_hse_layers.json` adds PBE
(two internal ranks): 6 shared ranks or 8 separate ranks. Two field ranks need
one extra rank and `--field-grid 1 2 1`. Build explicitly and supply verified GS
bundles; the layouts do not download or manufacture a ground state.

Add `--direct-save-at 127`, then start a fresh job with
`--direct-resume SAVED_OUTPUT/direct-checkpoint` and the same layout/dt/steps.
Multi-binary groups use `salmonpy.native-direct/4` and per-rank, per-point files;
one-state filenames and schemas remain unchanged and versions 1–3 remain readable.
Resume requires the same binary, inputs and MPI topology. Protected restore stages
independent candidates: a later-point failure preserves field, LD, SBE and all
electronic originals and allows retry without replay. This is not process-crash
recovery or an interchangeable cross-calculation implementation archive format.

Local Taylor and PT-CN tests compared shared versus separate MPI groups, independent
serial responses, and continuous versus direct resumed currents/fields/energies.
See the repository validation record for scope; this is not material convergence.

## Shared reduced-k symmetry

Use `NativeFastHSEBackend(..., allow_symmetry=True, shared_model=True)` in normal
sessions, or `allow_symmetry=True` with explicit `open_model`. A current runtime
must expose `sp_fast_hse_shared_symmetry_protocol()==1`; full-k remains compatible
with earlier model-protocol 1 libraries. Every state uses the same immutable cell,
atoms, k mesh and retained operations. The density map is rebuilt synchronously
on construction; propagated wavefunctions, exchange maps/kernels and learned
histories are separate owners. Main-thread/collective ordering remains required.

For the normal mixed example add `--hse-symmetry --hse-reference-bundle FULL_GS`;
provide the reduced GS as the HSE bundle, and retain `--hse-points-per-group 2`.
The serial reference is full-k. For the explicit example add `--symmetry`; its two
drives are then along z (this still requires a group preserving z). Other drives
are allowed when the actual retained group preserves them; incompatible A is
rejected without modifying the accepted state. No projection or group conversion.
Taylor strict/learned and PT-CN off/learned were checked with internal MPI 1/2,
independent controls, full/reduced-k and direct fresh restart. Different symmetry
groups within one model/process and cross-topology restart remain unsupported.

The supplied 3D localized mixed fixture was verified for 128 steps (`--steps 128`,
`--direct-save-at 63`). At a longer 256-step run its local field ceased to preserve
the retained group after 145 steps, and input checking correctly rejected it while
protected stepping preserved the originals. A z-polarized source does not ensure
that every evolving local FDTD field stays along z. Use a symmetry-compatible
geometry/field or prepare full-k input for that calculation; do not discard small
components, rotate/project the drive or silently shorten a user's requested run.

A non-symmetric PBE point can generate components incompatible with the HSE
retained group even when the incident pulse is along z. The tested combined PBE
fixture is such a negative case; use full-k HSE for it. Full-k PBE/HSE mixtures
remain supported and were regression-tested with the new runtime.

## Per-context MPI initialization resources

A newly built runtime exposing `sp_fast_hse_context_mpi_protocol()==1` tags
communicators created during each synchronous state initialization with a unique
owner ID. `state.close()` releases its request caches, XC/exchange/FFT owners and
then those communicators. Other states and the calling program communicator stay live.
Registry slots are reused without reusing owner IDs during an attachment.
`sp_fast_hse_mpi_resources(int values[2])` reports live tracked children and registry
slots for explicit solver diagnostics (all subgroup ranks, main thread). It is
not an estimate of process memory or a general MPI resource count.

The shared density symmetry map uses MPI_COMM_SELF for the k-only, one-rank
r-space group so closing its last constructor does not invalidate siblings.
Other grid decompositions retain their supplied communicator. Unscoped children
remain attachment-owned; solver initialization crashes/allocation/MPI failures,
unrestricted configurations and concurrent entry remain outside this guarantee.
The explicit registry below additionally owns/swaps each model's density symmetry map.
Older runtimes still work in their documented scope but retain children until
detach. Rebuild explicitly for the new retirement behavior; never patch a binary.

## Different-input HSE models in one process

`backend.open_registry(context)` returns `NativeFastHSERegistry` on one existing
MPI managed by the calling program subgroup. `registry.open_model(initial, dt)` validates/copies each model
once; its first `new_state` registers input/unit/symmetry values. Subsequent states
start independently from that model's GS. The old `open_model` and `create_state`
routes remain unchanged. Choose a registry or one-initialization execution method for an attachment
lifetime; import never attaches/builds/downloads a solver runtime.

```python
backend = NativeFastHSEBackend(build_json, work_root, allow_symmetry=True)
with backend.open_registry(context) as registry:
    first = registry.open_model(initial_a, .001)
    second = registry.open_model(initial_b, .002)
    states = []
    try:
        a = first.new_state("material-a")
        states.append(a)
        b = second.new_state("material-b")
        states.append(b)
        ja = a.step([0., 0., 1e-4])
        jb = b.step([0., 0., -7e-5])
        a.checkpoint(rank_checkpoint_path, False)
        restored = first.new_state("restored-a")
        states.append(restored)
        restored.checkpoint(rank_checkpoint_path, True)
    finally:
        for state in reversed(states):
            state.close()
```

Inputs may have different cells, k representation, propagation/history
settings and symmetry tables. The existing Python provider still requires atomic
units (`unit_system=au`); owning unit tables does not lift that contract.
Each model owns its input values, unit tables,
complete symmetry workspace and density-symmetrization map. State selection restores
its model before step/checkpoint/transaction/close. Numerical/XC/exchange/FFT/MPI
owners remain per state; they are never copied as part of model selection.
All subgroup ranks select the same model and call on the main thread. The
process working directory is changed synchronously and restored by the adapter;
this is not thread-safe concurrent embedding.

Closing a model stops new states while existing states keep their model alive.
Closing the registry closes model factories; its solver attachment stays until
the last state closes. Close states explicitly, before calling program communicator/MPI
retirement. An idle model cannot release the registry's process reservation.
Collective model mismatch and work-directory failure are checked before solver
calls. General Fortran STOP/allocation/MPI/process failure recovery is unchanged.

Use a current explicitly built/audited runtime exposing
`sp_fast_hse_registry_protocol()==1`; old runtimes do not acquire this feature.
The public C registry ABI is in native_adapters/fast_hse_handles.h. C hosts supply
the selected model's working directory; positive state and negative model tokens
are opaque generation IDs. Same MPI subgroup/k-only MPI (ranks ≤ k points) applies throughout;
changed-topology restore and automatic heterogeneous registry wiring in ordinary
material-ID/rank-plan assembly are separate. Existing same-model assembly stays.

Run the existing example with `--second-initial OTHER_GS --symmetry` to use two
prepared models. `--symmetry` permits the actual supplied symmetry declarations;
every retained group still checks the real drive, including x/y/circular A.
No projection/clamping is performed. Validation uses existing/synthetic GS inputs,
not converged material property benchmarks. Resource advice remains warning-only.

## Ordinary heterogeneous layer assembly

Use `NativeFastHSEBackend(..., registry_model=True)` in each HSE MaterialBinding
and `assemble_native_layers(..., model_groups={"hse-models": ["hse-a", "hse-b"]})`.
Each material retains its own provider/initial GS and every macrocell its own state.
Equal inner rank counts, one matching library/work root and matching symmetry
permission are required within the HSE group. Standard TDDFT and HSE still use
separate solver groups. Default plans and `shared_model=True` remain unchanged.

`salmonpy.examples.mixed_hse_models` demonstrates ordinary solver layer assembly,
FDTD-local LD, SBE, two HSE input IDs and protected direct save/resume. Its
`materials` JSON uses the existing `salmonpy.native-tddft-materials/1` local input
schema; this example explicitly chooses HSE providers, rather than guessing a
calculation implementation from filenames. Use k-only decomposition, e.g. `[2,1,1,1,1]`, per material.
The packaged `mixed_hse_models_layers.json` fixes layer IDs/order/thickness;
`--layers` accepts another layout. `--separate` creates independent material
groups for comparison. This 40³/8³ small 3D fixture tests interfaces, not precision.

```sh
mpiexec -n 4 python -m salmonpy.examples.mixed_hse_models FIELD_BUILD HSE_BUILD MATERIALS_JSON NEW_OUTPUT
mpiexec -n 6 python -m salmonpy.examples.mixed_hse_models FIELD_BUILD HSE_BUILD MATERIALS_JSON NEW_OUTPUT --separate --compare GROUPED_OUTPUT
```

Use `--save-at 8` with total `--steps 32`; resume into a new output with
`--resume SAVED_OUTPUT/checkpoint --compare CONTINUOUS_OUTPUT`. Each material's
inner rank count and complete inputs must stay the same. Use a current runtime
with unique model output labels and collision-free symmetry input units.

The local-input template is `examples/mixed_hse_models_inputs.json`; replace bundle paths with your existing matching GS inputs.

## Per-call file resolution

With directory scope 2/3, legacy/shared/registered HSE calls use each work
folder as a solver file-resolution base without calling program chdir. Failure paths release
the scope. Older runtimes, including scope 1, retain the prior route. This shares
GS call-input checking/cleanup code and does not enable concurrent threaded execution.
The numerical direct-checkpoint layout is unchanged.

Shared/registered HSE states expose `state.timing_seconds` with optional timer protocol 1: completed rank-local total, initialization, density and Hartree intervals in seconds. Query collectively on the material communicator. Each handle excludes parked, sibling and calling program work; unfinished intervals are absent, so total may be zero. Timing is not a numerical checkpoint payload, and restore does not erase spent work. Only the new query needs a matching runtime; older runtimes retain ordinary operations. Singleton timing has a separate legacy timer protocol 1; threaded concurrency remains unsupported.

New runtimes also give the fixed-settings initialization guard an explicit model owner: one per registered model or same-material shared factory. Switching models no longer overwrites a process-wide guard. Only successful initialization commits it; failed creation preserves it. Validation predicates, C entry points and numerical checkpoint representation remain unchanged. The standalone legacy path retains its compatibility guard; this does not complete all shared-state isolation.

Reusing a closed model slot for a different material starts a fresh initialization guard for that slot, preserving every other live model.

Checkpoint array-size validation now uses call-local scratch, passed explicitly to each serializer. The existing state-derived bound, malformed-size checks and stream format remain unchanged. This does not add threaded concurrent solver execution.

HSE singleton runtimes with legacy timer protocol 1 isolate initialization (with or without symmetry), propagation and close timing from the calling program. `state.timing_seconds` returns the same four completed counters as shared states. Old runtimes retain ordinary calculations; only the query requires this capability. Timing is not numerical checkpoint data, and MPI/update order/lifetime restrictions remain unchanged.

Checkpoint history g, b and coeff now use scalar IEEE inquiries over every element, retaining the existing metadata checks, rejection and format. Finite/NaN/positive- and negative-infinity tests use synthetic history; they are not new real-electronic-state disk-restart or Fujitsu compiler evidence.

`model_settings` is required. Every caller owns its settings, including the single-state and worker paths; there is no implicit process-global fallback. Process selectors still do not permit threaded reentry.

`model_settings` is required. Every caller owns its settings, including the single-state and worker paths; there is no implicit process-global fallback. Process selectors still do not permit threaded reentry.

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

## Choosing process-isolated HSE

`FastHSEResponseBackend(..., execution_mode="performance")` selects a fixed per-state mode; the default is `"performance"`. Keep this route when the host needs isolation from Fortran process state, working-directory ownership or MPI/main-thread constraints. It uses one serial CPU child per material point. Prefer `NativeFastHSEBackend` for internal MPI or reduced-k symmetry. The serial process route already requires full k points: reduced inputs cannot initialize, and performance mode does not extend that physical scope.

Before any update, the worker must accept `MODE_PERFORMANCE` and reply `SALMONPY_HSE_PERFORMANCE 1`. Unsupported workers are closed and rejected, with no silent fallback. Build explicitly with `tools/build_fast_hse_worker.py`; never compile on import.

Performance mode omits per-step finite scans, old-A comparison and optional Fortran diagnostic backups through the existing `rt_step(..., checked=...)` interface. Initialization, executable SHA, reply structure/index, shapes, capacity, lifetime and explicit save/restore checks remain. Physical update and learning/output order are unchanged. Failed workers are retired without automatic respawn or history replay; no new operation terminates independent siblings or the caller, but continuation of the failed state is not guaranteed.

Direct restore retains the receiving mode and existing caller-owned checkpoint authentication/A-restoration contract. `mpi_mixed_native --hse-execution-mode performance` selects either the MPI HSE backend or the serial worker. The outer coupling mode remains a separate choice.
