# Standard TDDFT Python shared models

[日本語](SHARED_TDDFT.md)

`NativeTDDFTBackend.open_model(initial, dt, context)` returns a
`NativeTDDFTModel`. One model reads an immutable GS/input/PP bundle once and owns
one work copy and one solver attachment. `model.new_state(point_id)` creates an
independent electronic state from the original GS. States own wavefunctions,
density/XC, A/current/time, output streams and restore/protection payloads.
A point ID labels a state; it is not a solver handle or a material definition.

Use an explicitly built/verified runtime with standard handle/model protocol 1.
Imports do not build, download, initialize MPI or fetch inputs. Reusing an
unchanged validated runtime checks its recorded SHA256. The calling program owns MPI and
calls all subgroup operations collectively on the main thread. Keep the input
bundle/work files unchanged, with work_root outside the initial bundle.

```python
from salmonpy.embedded_tddft import NativeTDDFTBackend

# initial = provider.prepare(context), with verified local GS/PP/input files.
# context.solver_comm is the host's material subgroup communicator.
backend = NativeTDDFTBackend(build_record, work_root,
                            decomposition=(1, 2, 1, 1, 1))
model = backend.open_model(initial, dt=0.003, context=context)
a = model.new_state("film/0")
b = model.new_state("film/1")
try:
    ja = a.step([1e-4, 0.0, 0.0])
    jb = b.step([0.0, 1e-4, 0.0])
    # Rank-local filenames must differ between MPI ranks.
    path = checkpoint_root / f"a-rank-{context.solver_comm.rank}.bin"
    a.checkpoint(path)
    resumed = model.new_state("film/resumed")
    try:
        resumed.checkpoint(path, restore=True)
        # Same next A gives the same current; no accepted steps are replayed.
        ja2 = a.step([2e-4, 0.0, 0.0])
        jr2 = resumed.step([2e-4, 0.0, 0.0])
    finally:
        resumed.close()
finally:
    b.close()
    a.close()
    model.close()
```

`checkpoint_root` must exist; save refuses an existing file. Direct load requires
a fresh state, matching binary/inputs/dt/capacity/MPI partition and authenticated
files. Standalone solver files are calling program-managed, not portable archives; use the
normal mixed sample's aggregate checkpoint for provenance checks. Closing the
model prevents new states but lets live states finish. Close every state and model
explicitly before MPI managed by the calling program finalization; closing one sibling leaves others live.
An open idle model can create another state. This default API retains one model
lifetime per process. Use the [explicit registry](TDDFT_REGISTRY.en.md) for
sequential switching between different-input models; concurrent threads are unsupported.

The supported configuration is periodic, full-k (no symmetry reduction), unpolarized,
fixed-ion PZ, TB-mBJ (automatic/fixed c), Libxc-PZ or Libxc-PBE, transverse
middlepoint propagation. **dt, capacity, initial A=0, decomposition and immutable
material input are shared.** With this default shared-model entry, different materials use separate MPI groups.
To host different-input models sequentially in the same group, use the explicit
[model registry](TDDFT_REGISTRY.en.md); states within one shared model still have
the same immutable material input.
x/y/z and rotating A are accepted. A is Cartesian A/c, dt atomic time, and Python
returns charge-current density j in atomic units. The handle result already has
that sign; do not negate it again. RT text columns retain SALMON conventions.
Only per-owner RT/current and energy streams are supported here; optional global
analysis streams require the existing separate-state route. solver handle and
legacy initialization must not be mixed in one process. Initialization, allocation,
I/O and MPI failures do not gain a general recovery guarantee.

## Crystal TDDFT: A and observation step numbers

Write `a = A/c`. Electronic middlepoint update `n-1 → n` uses
`(a[n-1] + a[n])/2` in both the kinetic operator and the nonlocal
pseudopotential phase. After propagation, evaluate current and energy with
`a[n]` in both places. Changing only the kinetic A while retaining the midpoint
projector phase is inconsistent.

In the FDTD connection, E for this update is at field half-step number `2n`;
new A, the electronic state and current are at `2n+1`. Integrating E to A and
installing the same A in the Hamiltonian and projector phases are separate checks.

Ordinary-XC observations have been corrected to follow this rule. For fixed ions
and the same prescribed A history, the propagated wavefunctions are unchanged;
current and energy values are corrected. Feeding that corrected current back to
the field can also change later fields and electronic states in a self-consistent
calculation. This change does not alter molecular E driving or the update order
of Maxwell calculations using spatially varying A on the electronic grid.
Use the matching calculation library when directly resuming saved states.

## Ordinary multiple-point placement

Opt in to session ownership with `shared_model=True` and set
`assemble_native_layers(..., points_per_group={"si-tddft": 2})`. The material
binding's calculation implementation is this standard calculation implementation; `ranks_per_point["si-tddft"]` is the
size of each shared material group and must equal the decomposition product.
The planner keeps point IDs, layer order/thickness and LD regions unchanged;
it groups compatible electronic points instead of removing points. Default
one-point groups and `create_state` remain unchanged. ResponseSession uses
`open_group` to own/close each model and every state it returned.

The installed ordinary mixed sample has a two-point TDDFT layout:

```sh
mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native \
  STANDARD_BUILD SERIAL_RUNTIME INITIAL_BUNDLE NEW_OUTPUT \
  --layers mixed_shared_tddft_layers.json --tddft-ranks 2 \
  --tddft-points-per-group 2 --steps 128 --dt .003 --protect-steps
```

Copy the JSON from the installed `salmonpy/examples/` directory, or use its full
path. This uses field 1 + SBE1 + shared-TDDFT2 ranks, with two local LD materials.
Omit grouping to use six ranks (two independent TDDFT groups). The accompanying
`mixed_shared_tddft_hse_both_layers.json` also allocates two HSE points; choose
`--hse-points-per-group 2` and compatible HSE arguments to share both separately.
No cross-material model sharing is implied. Resource budgets warn instead of
stopping a computable calculation; actual rank-plan mismatch remains an error.

Use `--direct-save-at 63` and a fresh invocation's `--direct-resume CHECKPOINT`
with the same topology to save/restore field, LD, SBE and every TDDFT point without
history replay. Protected restoration stages all owners before publication and
retains original states on a handled staging failure. Each TDDFT state's current
metadata is validated before solver staging. Numeric restart does not merge old
text streams. See [coupled](COUPLED.en.md) and [distributed execution](DISTRIBUTED.en.md).

## Reproducible implementation checks

`tools/test_python_shared_tddft_mpi.py BUILD INITIAL_BUNDLE NEW_OUTPUT --size 2`
requires six MPI ranks (three groups). Two shared states follow distinct 3D A
waveforms against two independent legacy controls; fresh states load direct files
and continue, invalid NaN/Inf/complex A is rejected, and sibling/idle lifetimes
are checked. Add `--rgrid` for spatial instead of orbital MPI splitting.

Local checks cover PZ, Libxc-PZ/PBE and automatic/fixed TB-mBJ at MPI 1, orbital 2
and spatial 2. The ordinary LD/SBE/two-TDDFT mixture compares independent/shared
execution and direct resume, including a late rank-local restore failure/retry.
These small existing fixtures verify ownership and numerical parity, not
material convergence. No new GS data is collected and no Fortran calculation routines change.
See [solver C contract](STANDARD_HANDLES.en.md) for lower-level entry points.

## Different material inputs: current boundary and remaining work

Different TDDFT inputs can run in **separate MPI material groups**. Each group can
share multiple states of its own immutable material. Add `--tddft-materials FILE`
to the ordinary `mpi_mixed_native` sample with `--layers` to declare arbitrary
TDDFT material IDs, instead of only the built-in `si-tddft` ID. Example:

```json
{
  "schema": "salmonpy.native-tddft-materials/1",
  "materials": {
    "silicon-pbe": {
      "bundle": "./pbe-initial",
      "input_file": "rt.inp",
      "decomposition": [1, 2, 1, 1, 1],
      "points_per_group": 2
    },
    "silicon-tbmbj": {
      "bundle": "./tbmbj-initial",
      "decomposition": [1, 2, 1, 1, 1],
      "points_per_group": 2
    }
  }
}
```

Paths are relative to the catalog, or absolute local paths. Prepare complete
GS/PP/input bundles on a login/management machine and transfer them before a job;
no internet, downloads or compilation are required by the loader. Default input
is `rt.inp`, decomposition is `[1,1,1,1,1]`, width is 1. Width 1 uses a separate
legacy state; width>1 explicitly uses the shared configuration above. Decomposition is
(k, orbital, x, y, z); its product sets ranks per material group. Different IDs
never share a solver model, even if their input bytes happen to match. All groups
use the coupling dt; this does not introduce subcycling.

Layer `material_id` selects one catalog ID. The provided
`mixed_distinct_tddft_layers.json` places SBE1 + PBE2 + TB-mBJ2 points, a gap and
two local LD materials. With width 2/inner MPI 2, launch 6 ranks (field 1+SBE1+PBE2+
TB-mBJ2); width 1 requires 10. Copy `distinct_tddft_materials.json` alongside your
local bundles and edit references before use:

```sh
mpiexec -n 6 python -m salmonpy.examples.mpi_mixed_native \
  STANDARD_BUILD SERIAL_RUNTIME DEFAULT_INITIAL NEW_OUTPUT \
  --layers mixed_distinct_tddft_layers.json --tddft-materials materials.json \
  --steps 128 --dt .003 --protect-steps
```

The positional `DEFAULT_INITIAL` remains the compatibility fallback for the
built-in `si-tddft` or HSE ID. It is not read for custom IDs. A catalog entry for
`si-tddft` overrides that fallback; unused default flags/paths are not restart
conditions. Per-material input hashes, initial-state identity, MPI plan and memory
advice use each actual bundle. `sbe-point`, `hse-point`, `drude`, `lorentz` remain
reserved built-ins. A shared catalog can include unused declarations. Unknown
fields, duplicate keys and invalid decomposition reject before solver setup;
resource estimates stay advisory. The existing aggregate direct save/resume
and protected failure/retry work across all material groups.

**Same-process different-input models are available through the explicit registry.**
See [registration/switching](TDDFT_REGISTRY.en.md) and `examples/tddft_models.py`.
Inputs, initialized controls, optimization tables and XC scratch switch per model;
wavefunctions, clocks and checkpoint resources remain state-owned. Existing default
`open_model` and ordinary layout contracts are preserved.

Explicit model_groups now connects ordinary material-ID layouts to the registry.
Remaining work includes full GS contexts and specialized SOC/+U/DC resources. Attachment, timers
and synchronous compatibility views remain process infrastructure; concurrent
threads are unsupported. Existing Si fixtures with different cells, atom counts,
16³/8³ grids, k counts and five XC choices establish implementation parity, not
multi-element physical accuracy or convergence.

## Model-specific settings and independent states

Set the cell, atoms, grid, k points, pseudopotentials, XC, electron count and mixing
for each model. Reading inputs in sequence does not carry omitted values or atom
positions from the preceding model. Each state has independent orbitals, clock
and checkpoint state; a model can create fresh calculations from its initial state.
Relative input paths are resolved from that calculation's working directory.
Concurrent threaded calls are unsupported. See [model registration](TDDFT_REGISTRY.en.md)
for different-input calculations.

`state.timing_seconds` reports completed intervals in seconds. Query on every rank
in the material communicator. Timing is not checkpoint data; restoring does not
rewind spent computing time.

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


For the added noncollinear SOC path see [Ni integration validation](NICKEL_SOC.en.md). PZ/Libxc-PZ/PBE inputs are admitted; Ni Libxc-PBE with 1/2 internal MPI ranks validates independent states and direct restoration. SOC TB-mBJ/fast HSE are excluded.


SOC `checked` mode now recovers supported deep numerical failures; `performance` omits diagnostic checks and automatic backups. Ni PBE k-point MPI 1/2 verifies accepted-state/output preservation and retry. See [NICKEL_SOC.en.md](NICKEL_SOC.en.md).

CPU SOC supports k-point, orbital and spatial MPI. Spatial MPI requires an orthogonal cell and a supporting calculation library.
Checked mode preserves state and output on supported numerical failures; performance mode supports explicitly protected rollback.
See [NICKEL_SOC.en.md](NICKEL_SOC.en.md) for conditions and examples.
