# Material configuration → DFT → TDDFT

[日本語](DFT_CONFIG.md)

`builtin_material_registry()` explicitly includes calculation implementation `salmonpy.dft`, model
`dft`, adapter version `1`. This resolves local structure/potential references into
the existing DFT API, with no runtime launch, acquisition or compilation. ASE is
an optional dependency required for this resolver; LD/SBE registration stays usable
without it.

## Recipe

```json
{
  "schema": "salmonpy.materials/1",
  "materials": {
    "film": {"backend": "salmonpy.dft", "model": "dft", "parameters": {
      "structure": {"path": "structures/cell.xyz", "format": "extxyz", "index": 0},
      "pseudopotentials": [{"path": "pseudo/Si_rps.dat", "atomic_number": 14, "local_channel": 2}],
      "xc": "pz", "states": 32, "kmesh": [2,2,2],
      "grid": {"spacing": {"value": 0.4, "unit": "angstrom"}}
    }}
  }
}
```

Numbers illustrate the schema, not converged parameters. Structure, potentials,
XC, states, kmesh and grid are required. `index` defaults to 0. Optional `electrons`
must equal the neutral valence sum read from the chosen potentials. Grid is exactly
`{"counts":[16,16,16]}` or `{"spacing":{"value":0.4,"unit":"angstrom"}}`;
width also accepts three values and bohr. Width resolution uses STRUCTURE.en.md's
positive axis-aligned periodic-cell limits; explicit counts retain the existing
DFT geometry contract. No rank-dependent rounding. Unknown keys are rejected.

Paths must be local relative references staying inside base_directory. Structures
use explicit CIF/extxyz and preserve the supplied supercell, subject to CIF symmetry
expansion. Mixed/partial occupancy, charge/spin and nonperiodic ASE conditions are
rejected under existing adapter limits. Potentials use existing KY/NC-UPF parsing,
unique species mapping and neutral electron validation. This resolver additionally
requires the NC-UPF header element to match atomic_number. KY element metadata and
PP functional/XC provenance are **not certified**; choose verified compatible
potentials. Supported XC names include pz/libxc_pz/libxc_pbe and tbmbj for serial ground-state runs, not arbitrary Libxc functionals. For tbmbj, optional cval selects a fixed coefficient; omitted/null selects the automatic coefficient.

Resolved parameters retain source references, normalized settings, electrons,
`structure_record`, `grid_resolution` and `file_sha256`. Files are hashed around
loading and compared again at model creation. A changed file requires explicit
new resolution. Counts-only reports give counts; spacing reports also preserve
requested/actual widths. No large wavefunction data go into JSON.

## Execute and preserve identity

```python
from salmonpy.builtin_materials import builtin_material_registry, material_from_catalog
from salmonpy.config import load_materials
from salmonpy.dft import SCFSettings
from salmonpy.runtime import load_runtime

registry = builtin_material_registry()
catalog = load_materials("inputs/materials.json", registry=registry)
material = material_from_catalog(catalog, "film", base_directory="inputs")
engine = load_runtime("runtime", required=["dft", "tddft", "pz", "single-rank"])
gs = material.run(engine, "new-gs", scf=SCFSettings(max_iterations=300, tolerance=1e-9), threads=1)
with gs.tddft_initial_state(executable=engine, max_steps=100, threads=1) as initial:
    with initial.new_state(dt=0.02) as state:
        j = state.step([0.001, 0.0, 0.0])  # A/c in atomic units; charge current j
        identity = state.material_id, state.definition_digest
```

Runtime, SCF stopping controls, thread count, timeout and warm-start choice are run
arguments, separate from the fixed material definition. Select required runtime
features for your chosen XC (including Libxc when needed). Existing DFT checks,
convergence report and verified GS→TDDFT loader remain in use; the wrapper does
not relax feature/physics limits. The fundamental crystal path is transverse,
A/c-driven. Two new_state calls use the existing independent process workers.

`material.run` returns `ConfiguredGroundState`; `.result` is the original
GroundStateResult, and other properties are delegated. `initial_guess=previous_gs`
accepts either a configured result or the original result, unwrapping before the
existing warm-start compatibility checks. `.tddft_initial_state(...)` returns a
ConfiguredMaterial holding the original TDDFTInitialState; its context closes that
owner. Model contexts with no close method are no-ops. Use normal state contexts.

Material ID and definition digest persist in the live DFT→GS→TDDFT→state path.
`record()` on material/GS returns identity for explicit result metadata. The digest
identifies fixed material input, not SCF execution, GS bytes, pulse or dt. Existing
GS/TDDFT manifests carry their own data hashes. This is **not** a generic JSON
TDDFT calculation implementation or a loader selecting catalog.initial_states recipes. Disk identity
persistence, point/run IDs, MPI assignment and arbitrary saved-GS selection remain
separate work. Passing `.model` or `.result` to other APIs transfers responsibility
for preserving that identity to the caller.

## Offline Si example

```sh
python -m salmonpy.examples.configured_si RUNTIME_DIRECTORY NEW_OUTPUT_DIRECTORY
```

Uses the packaged Si starter, explicit local runtime and staged local structure/
potential files. It runs the short existing GS/TDDFT regression, checks interleaved
opposite-drive workers and an exact replay, compares against the starter's tolerated
reference, and records material ID and current outside the input bundle. One thread
per process, at most two TDDFT workers. Memory is not hard-limited. This is a short
connection check, not grid/k/time-converged optics. No network or runtime build.

Explicit ID selection of a pinned saved GS/1 is now available separately via
`tddft_from_catalog`; see [INITIAL_STATES.en.md](INITIAL_STATES.en.md).
Generic material construction itself does not select an initial state.

The separate [PointRun layer](POINT_RUNS.en.md) now carries serial point/run IDs
and saves result mappings. The limitations above still apply to automatic
propagation by the original API alone, MPI and restarts.

## Compute a GS and use it in the next calculation

`DFT.run()` uses a separate process. To retain a GS in the Python process, use
`NativeGSSession` in the [retained-GS guide](NATIVE_GS.en.md). That guide specifies XC, SOC, MPI and SCF checkpoint support.
An unconverged SCF result is retained for review. Inspect residuals before continuing to TDDFT.

Attach explicit symmetry with salmonpy.dft.SymmetryOperations via DFT.symmetry.
Operations are owned sym.dat assets; the default None preserves prior behavior.
See NATIVE_GS.en.md for reduced-k HSE SCF scope, examples and the corrected
Cartesian force basis after symmetry averaging.

### Serial TB-mBJ ground states

**TB-mBJ is prohibited for isolated atoms and molecules**, with either automatic or fixed `cval`. Use it only through the supported periodic routes. `DFT.molecule` rejects it during model construction; pre-submission `python -m salmonpy.runtime check-input` also rejects isolated TB-mBJ namelists. Passing the check never starts a calculation.

Use `DFT(..., xc="tbmbj", cval=None)` or `dft_from_atoms(..., xc="tbmbj", cval=1.2)`. Material JSON recipes accept xc and optional cval. None selects the automatic coefficient; a finite value greater than 1e-10 selects a fixed coefficient. The coefficient is retained in GS records, warm-start compatibility checks and TDDFT inputs. TB-mBJ is a model potential: total energies and forces are unvalidated diagnostics, with a warning rather than a run prohibition. ASE Calculator optimization and solver parallel SCF support are unchanged. Run `python -m salmonpy.examples.dft_tbmbj --help` for the serial example. Validation here covers synthetic solver XC evaluation and interface contracts, not real-material accuracy.


## Libxc global and range-separated hybrid GGAs

For fresh SCF use a case-insensitive Libxc name, e.g.
`DFT.molecule(..., xc="HYB_GGA_XC_BHANDHLYP")` or `DFT(..., xc="HYB_GGA_XC_PBE38")`.
SOC requires `spin_orbit=True` and fully relativistic UPFs.

In an open native GS session, `session.libxc_global_hybrids()` maps names to exact-exchange fractions in the linked Libxc. If enumeration symbols are unavailable, specify individual names. Runtime validation precedes SCF.

Use CPU, integer occupations, no symmetry reduction or initial-guess transfer. Molecules use orbital/spatial MPI up to the states and grid (scalar only; range-separated kernels: one rank). Solids require full multi-k meshes and k-only MPI. Scalar hybrids require positive axis-aligned cells. For periodic SOC set `states=electrons`. GS protocol 2 also accepts right-handed nonorthogonal cells.
Only combined 3D XC functionals with energy and first derivatives are eligible. Hybrid meta-GGA, continuation and propagation are unsupported via this interface. Use the existing `xc="hse06"` path for HSE06.

Molecular SOC hybrids, including VV10, are development-only. This release supports scalar molecular hybrids.

### Long-range correction

Set `xc="HYB_GGA_XC_CAM_B3LYP"` (19% short-range and 65% long-range exact exchange)
or `xc="HYB_GGA_XC_LC_BLYP"` (0% and 100%).
`session.libxc_range_separated_hybrids()` returns `omega` (bohr⁻¹), `short_range` and
`long_range` for each eligible erf or Yukawa hybrid with increasing exact exchange.
Yukawa entries include `kernel="yukawa"`. Examples include `HYB_GGA_XC_CAMY_B3LYP` and `HYB_GGA_XC_LCY_PBE`.
For Yukawa hybrids, molecules use (1−exp(−ωr))/r with limit ω at the origin.
Solids use 4π/(q²+ω²) at short range and multiply the spherical-cutoff Coulomb kernel
by ω²/(q²+ω²) at long range.
These calculations use Libxc defaults and PBE preparation. External RSH overrides are unsupported.

For erf hybrids, molecules add the smooth erf(ωr)/r term to the weighted free-space Coulomb operator.
Solids use a periodic erfc kernel for short range and a spherical-cutoff Coulomb kernel
times exp(−q²/4ω²) for long range. Finite-mesh results depend on the cutoff convention.
Check cell, grid and k-mesh convergence separately for real materials.

## Preparing hybrid-functional inputs

HSE06, PBE0 and screened PBE0 share one exact-exchange implementation; their differences are tabulated in [SHARED_HSE](SHARED_HSE.en.md#hybrid-functionals-covered). Select HSE06 with `DFT(..., xc="hse06")` (see [DFT](DFT.en.md)). Use `DFT(..., xc="pbe0")` for ordinary PBE0 input. To supply screening parameters from an existing local record:

```python
from dataclasses import replace
from salmonpy.dft import RSHParameters
from salmonpy.preparation import prepare_dft

# calculation is an existing DFT model with structure, pseudopotentials and grids
parameters = RSHParameters.from_file("Si-tf.rsh")
calculation = replace(calculation, xc="pbe0", rsh_parameters=parameters)
prepared = prepare_dft(calculation, "new-pbe0-input")
```

This only prepares inputs. The parameter bytes are copied into the model and staged as `pbe0.rsh`; later changes to the original file do not change the model. Their SHA256 is part of initial-guess/restart identity. The calculation program interprets and validates numerical coefficients during initialization.

Ordinary PBE0 uses 25% exact exchange. The screened variant uses 25% at short range and alpha at long range, with range coefficient mu in bohr⁻¹. Alpha and mu come from the record, rather than direct namelist entries. The HSE functional name is `hse06`.

This range-separated exchange form corresponds to the RS-DDH of Skone, Govoni and Galli, [Phys. Rev. B **93**, 235106 (2016)](https://doi.org/10.1103/PhysRevB.93.235106).
The mu-fitting model `epsilon^-1(q) = 1 - (1-alpha)*exp[-q^2/(4*mu^2)]` tends to one at large q (short distances), but the functional's short-range exact-exchange fraction remains 0.25. It differs from the full short-range exact exchange in Chen et al.'s DD-RSH-CAM, [Phys. Rev. Materials **2**, 073803 (2018)](https://doi.org/10.1103/PhysRevMaterials.2.073803). Do not equate the model used to fit mu with the functional's exchange fractions.


For periodic SOC PBE0 set `spin_orbit=True, xc='pbe0'` and explicitly set `states` equal to the electron count. Use fully relativistic UPFs, a right-handed cell (GS protocol 2 required outside positive axis-aligned cells), a full multi-k mesh, integer occupations, CPU k-only MPI and `simple_dm`. Only fresh SCF is supported. RSH, continuation and propagation below are scalar-only.

Preparation does not start a calculation. For SCF execution, use `NativeGSBackend` with a PBE0-capable calculation library and call `session.run(calculation, ...)`. The scalar path requires full multi-k meshes, k-only MPI, and occupations without temperature broadening. Reduced k points, orbital/spatial decomposition and initial-guess transfer are not included in this entry. Subprocess execution through `DFT.run(...)` is unsupported. There is no automatic download or build.

For a live PBE0/RSH SCF state, `snapshot()` and `restore(snapshot)` save and restore the iteration state in memory, including mixing history and exchange data. The snapshot belongs to the same live state. Restoring does not initialize SCF or execute SCF iterations. For disk restart, use the separate save_scf/restart methods below. See [retained SCF states](NATIVE_GS.en.md) for the shared methods.


### Continuing from a retained GS into TDDFT

Both ordinary and screened PBE0 can create independent A-driven electronic states from a retained GS.

```python
model = gs.tddft_model(dt=electron_dt, max_steps=number_of_steps)
state = model.new_state("point-a")
j = state.step(A_next)  # A/c in atomic units; returns charge-current density

# Each MPI rank uses a distinct file in an existing checkpoint directory.
checkpoint_file = checkpoint_directory / f"rank-{solver_comm.rank:08d}.bin"
state.checkpoint(checkpoint_file, False)
resumed = model.new_state("point-b")
resumed.checkpoint(checkpoint_file, True)
```

The caller supplies the timestep, capacity, field sample, directory and solver communicator. Closing the original GS does not invalidate the model's retained initial state. New states do not inherit another state's excitation.
Restore into an unadvanced state of the same model, timestep, capacity and MPI decomposition. Screening coefficients are checked before installation; propagation is not replayed.
The current entry covers scalar full-k meshes, k-only MPI and fourth-order Taylor propagation. A model retaining the GS seed is required. Self-contained TDDFT restart in a separate process and MPI repartition are outside this entry; SCF disk restart uses the separate methods below. Explicitly `close()` electronic states and models after use.


### Saving and restarting PBE0 SCF on disk

Save the SCF boundary including mixing history. Restore with the same material inputs, pseudopotentials, screening coefficients, SCF settings and calculation library. Use the same MPI decomposition by default; explicitly request k-point redistribution below when changing ranks.

```python
# Run on a compute node. checkpoint_directory must not exist yet.
gs = session.run(calculation, scf=scf_settings,
                 material_id="sample", steps=100)
gs.save_scf(checkpoint_directory)
gs.close()

# This may use the current session or a new session in a later job.
gs = session.run(calculation, scf=scf_settings,
                 material_id="sample", restart=checkpoint_directory)
gs.continue_scf(steps=100)
```

Loading does not advance SCF. Orbitals, density, mixing history and numerical exchange state are restored directly; `continue_scf` resumes iteration. This differs from reusing only orbitals as an initial guess.
Both ordinary and screened PBE0 use full-k meshes and k-only MPI in this entry, with the same decomposition by default, or explicit k-point redistribution as described below. Changed screening-file contents and corrupted rank files are rejected during authentication.
Retain the original material inputs and the pseudopotential/screening assets separately. An SCF checkpoint and a TDDFT electronic-state checkpoint are distinct filesets.


### Changing k-point MPI ranks for SCF restart

Ordinary and screened PBE0 can redistribute a checkpoint to a different number of k-point ranks. Open the calculation library on the target solver group with `decomposition=(solver_comm.size, 1, 1, 1, 1)`, then request redistribution explicitly:

```python
gs = session.run(calculation, scf=scf_settings, material_id="sample",
                 restart=checkpoint_directory, repartition=True)
gs.continue_scf(steps=100)
```

Keep the material inputs, k-point mesh, pseudopotentials, screening coefficients and calculation library unchanged. This changes ownership of k points, not the k-point sampling mesh.
Fortran redistributes orbitals, mixing history and numerical exchange state without SCF iterations during loading. Changes in MPI summation order can introduce roundoff differences on continuation.
This entry covers k-point redistribution for SCF only, not PBE0 orbital/spatial splitting or TDDFT repartition. All source-rank files must remain readable from the target job.

Joint multirate FDTD restart is a separate entry. With a matching certified PBE0/screening GS bundle, `FastHSEMaterialProvider` and `NativeFastHSEBackend` support full-k Taylor joint restart and internal k1↔2 redistribution. See the [coupling guide](COUPLED.en.md#subcycled-repartition).


## Selecting SOC and molecular hybrids

For SOC, prepare GS and TDDFT with matching SOC settings and fully relativistic pseudopotentials. The default number of spinor states is twice the electron count. Do not reinterpret a scalar GS as an SOC GS.

See the [Ni example](NICKEL_SOC.en.md) for the currently supported SOC response conditions. PZ/Libxc-PZ/PBE support does not imply support for TB-mBJ, hybrids or isolated molecules.

Use `DFT.molecule(..., xc='pbe0', spin_orbit=False)` for scalar molecular PBE0. PBE preparation precedes PBE0 with 25% exact exchange. Run a fresh fixed-ion SCF with integer occupations on one CPU MPI rank. RSH, initial guesses, continuation and time propagation are unsupported.

Use `DFT.molecule(...)` for molecular B3LYP. Cartesian positions and box lengths are in bohr; grid entries are point counts. The default is `xc='b3lyp'`; explicit `b3lyp3` (VWN3) and `b3lyp5` (VWN5) are also available. Orbitals are prepared with LDA before switching to the selected hybrid. Inspect preparatory and final-SCF residuals separately.

Molecular SOC hybrids, including VV10, are development-only. This release supports scalar molecular hybrids.

For closed-shell scalar states, OpenMP is supported. Run with a matching calculation library through `NativeGSBackend` and save with `state.save_scf(...)`. In a new process, use the same model and SCF settings with `session.run(..., restart=checkpoint)`, then `state.continue_scf(steps=...)` to perform only the additional iterations. MPI repartition is outside this SCF entry's scope. For molecular TDDFT and orbital/spatial MPI import of existing GS, see [molecular electric-field response](ISOLATED_TDDFT.en.md). Batch `DFT.run` uses a different entry point.

Use ordinary fourth-order Taylor propagation as the baseline; predictor-corrector is optional. Normal B3LYP inputs default to `n_hamil=4` and `yn_predictor_corrector='n'`. Only an explicitly selected predictor-corrector centers both local and exchange contributions at the same time. Judge its value by comparing timesteps and observables. Use the [molecular TDDFT guide](ISOLATED_TDDFT.en.md) for Python electric-field response and direct restart.

### External JSON molecular SCF example

```sh
python -m salmonpy.examples.molecular_scf --write-input molecule.json
# Place the pseudopotential files named in the JSON next to it.
python -m salmonpy.examples.molecular_scf new-inputs --input molecule.json
# Preparation stops here. Explicitly execute in the calculation environment.
python -m salmonpy.examples.molecular_scf new-scf --input molecule.json --run --build BUILD_JSON
python -m salmonpy.examples.molecular_scf new-resumed --input molecule.json --run --build BUILD_JSON --restart new-scf/checkpoint
```

Replace `BUILD_JSON` with the matching library build record. Edit numbers, positions_bohr, box_bohr, pseudopotentials, electrons, states, grid, SCF settings, steps (initial iteration budget), and continue_steps (additional iterations on resume) in the JSON. The C2H2 input demonstrates execution and restart, not physical convergence. A saved partial calculation is not a converged GS: inspect summary.json and the checkpoint's residual history and plot.


### Comparing isolated-system energies

FT and CG with multipole boundaries use different potential references and boundary conditions. Compare energy differences with the same solver, cell and pseudopotentials rather than equating raw absolute energies. Check grid/box convergence and consistency with forces separately.

For force diagnostics, plots comparing energy differences at several atomic displacement sizes, SCF residuals and grid dependence can help interpretation. These are evidence for user judgment, not a requirement to achieve force convergence before using GS or optical response. Forces may retain Egg-box effects after the SCF residual criterion is met.

On a real-space grid, translating a molecule relative to the grid can modulate its energy and forces (the Egg-box effect). Do not judge a force formula solely from tiny-displacement energy differences: also translate all atoms rigidly and refine the grid. In a finite box, report any remaining difference after a full-grid translation separately.

Remaining grid dependence in forces alone does not automatically invalidate GS or optical-response calculations. Present forces as diagnostics together with grid spacing, atomic registration, residuals and comparison plots. The user judges whether the evidence is sufficient for the research objective.


### Energy and core corrections with SOC

With SOC, the exchange-correlation potential is a spin matrix, and its double-counted energy contribution is removed using that same matrix. The nonlinear core correction (NLCC) force uses the spin-averaged potential. A change of spin-basis representation is distinct from physically rotating magnetization relative to a material to study SOC anisotropy.

For molecular B3LYP uniform-field response and direct restart, see [isolated TDDFT](ISOLATED_TDDFT.en.md). A functional-specific validation record is required.
