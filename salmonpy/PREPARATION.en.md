# Prepare inputs for offline compute nodes

[日本語](PREPARATION.md)

Run preparation on a workstation or management/login node where the facility
permits it. `prepare_inputs` collects explicitly selected **local files**,
validates material parameters through your registered resolver, and records an
integrity manifest. It never downloads, installs, builds or submits a job.

## Python calling program

```python
from salmonpy.preparation import prepare_inputs, verify_inputs

# recipe and registry follow CONFIG.en.md. A registered resolver must validate
# file references relative to the staged base_directory, not the original cwd.
bundle = prepare_inputs(
    recipe, "new-job-inputs", registry=registry, base_directory="downloaded",
    files={"structures/cell.cif": "my-supercell.cif"},
    provenance={"structures/cell.cif": {
        "source": "user-provided supercell", "license": "user-managed"}}
)
verify_inputs(bundle)
```

`files` maps portable relative destination paths to local source paths. Relative
source paths use `base_directory`; absolute source paths are allowed but are not
saved automatically. Parameters must use the destination paths. Include every
required structure, potential, initial-state and nested reference file explicitly.
Directories/symlinks, path traversal, reserved metadata names, case collisions
and existing destinations are rejected. Missing/nonregular sources are reported
together before callbacks/output creation. There is no recursive dependency scan.

`provenance` is optional JSON metadata per asset; absent metadata is marked unknown.
Record source/provider ID, version and license where available. Supplied metadata
is descriptive, not authenticated. Credential secrets do not belong in it.
The current package does not load CIF/ASE structures or resolve grid spacing
through this helper; use the explicit structure adapter linked below. A custom resolver may do so
explicitly under its own validated contract. Opaque parameters cannot be checked
for hidden file dependencies by this collector.

The result contains `materials.json` (recipe), `resolved.json` (immutable catalog
export), copied assets at the requested paths, and `manifest.json` with SHA256,
byte size and provenance for every other file. There are no file symlinks or
source machine paths inserted by the collector. Copying preserves contents,
not executable permissions or a full virtual environment. You may include wheel
and runtime archives explicitly; this does not resolve dependencies or certify
OS/Python/MPI compatibility. Follow [RUNTIME.en.md](RUNTIME.en.md).

The trusted resolver runs against the temporary staged directory. It must not
retain its temporary absolute path, use original source paths, modify staged
files, launch solvers, or acquire data. Only portable relative references and
resolved values should be returned. Resolver side effects are not sandboxed or
rolled back. The directory is published only after validation; failures clean
staging and never replace an existing destination.

## Transfer and verify

Copy the whole directory, preserving names. Record the SHA256 of `manifest.json`
separately when preparing it. On the compute node:

```sh
python -m salmonpy.preparation transferred-inputs --manifest-sha256 RECORDED_SHA256
```

The Python equivalent is `verify_inputs(directory, manifest_sha256=...)`.
Verification reads only local files and does not import or call registered
calculation implementations. It rejects missing/extra files or directories, symlinks, malformed
manifests and hash/size mismatches. It returns a detached manifest dictionary;
the CLI prints a short integrity-only summary. Omit `manifest_sha256` only when
an internal consistency check is enough. Hashes within a modified manifest cannot
authenticate its contents; keep the recorded manifest hash through a trusted path.
OS errors propagate; invalid content raises `InputError`.

Passing verification does not prove all scientific inputs/dependencies are
present, that the material is physically appropriate, or that a solver will run.
Load/validate with the chosen calculation implementation and test a small case on the target node.
Use a new directory for outputs: adding results inside the bundle deliberately
fails its exact-inventory check. No network blocking is imposed on arbitrary user
code; the verifier itself makes no network calls.

## Executable example

Create a local `coefficient.json` with `{"coefficient": 2.0}`, then run:

```sh
python -m salmonpy.examples.prepare_inputs coefficient.json new-inputs
python -m salmonpy.preparation new-inputs
```

This example has an explicit custom resolver and records a synthetic scalar
response file. It demonstrates staging and integrity, not a Si/DFT calculation.

For an explicitly registered structure/grid resolver see [STRUCTURE.en.md](STRUCTURE.en.md) and `examples.prepare_structure`. The generic collector does not automatically interpret structures.

## Separate code-and-input checker (optional)

The user may run this on a management/login node where facility policy permits:

```sh
python -m salmonpy.preparation input.json --code calculation.py --report check.json
```

For a staged input directory, use that directory instead of `input.json`, with
`--manifest-sha256 RECORDED_SHA256` if available. Python equivalent:
`check_job(code, inputs, manifest_sha256=None)`.

This command **only checks and exits**, even on success. It never imports or
executes the supplied calculation, follows its imports, invokes material plugins,
starts MPI, builds a runtime, launches a solver or submits a job. The report is a
new file; existing reports are preserved. Run your calculation separately through
your scheduler on allocated compute nodes. No prior report is required to run.
The mixed calculation sample has no `--input-check` option or checker pipeline.
The previous MPI preflight example was removed to avoid confusing a check with a
calculation. Ordinary calculation implementation validation and runtime error handling remain.

### Deliberately limited scope

- Python source: syntax/compilation only, with file hash. Compilation does not
  execute the compiled code or check installed imports.
- A JSON file: syntax, duplicate keys and finite JSON values only; no scientific
  parameter schema is inferred.
- A staged bundle: inventory, size and hashes through `verify_inputs`.

The report lists `checks`, `errors` and `not_checked`. Exit 0/status passed means
only these checks passed; it is **not permission to compute on a management
node**, a promise of successful execution, or a physical-validity certificate.
It does not prove that code uses the supplied input, discover computed paths,
validate arbitrary custom model combinations, certify solver namelist semantics,
verify runtime/MPI/GS compatibility, or establish convergence/memory capacity.
No automatic repair or execution follows a successful check. Invalid code and
input are reported independently; exit 2 indicates a detected problem.

Do not attempt to support every user-program combination in this checker.
Future scientific checks should name their exact supported schema/calculation implementation and
scope, with unknown combinations reported as unverified rather than forbidden.
Existing `preflight_inputs(..., registry=...)` is a separate explicitly trusted
resolver-based material check; `--code` deliberately does not combine with
`--resolve-builtins`, so arbitrary resolver code cannot run through this entry.


## Preparation-only FDTD on a management node

`prepare_fdtd(calculation, new_directory, mpi=None)` writes solver inputfile and
material assets to a new directory and stops. It needs no executable, creates no
subprocess, initializes no MPI, builds nothing, runs no solver and submits no job.
It returns a Path without an execution method; successful checks do not continue
automatically into a calculation.

```python
from salmonpy.preparation import prepare_fdtd
from salmonpy.fdtd import FDTDMPI
from salmonpy.examples.prepare_fdtd import calculation  # small LD connection fixture

folder = prepare_fdtd(calculation(), "fdtd-input", mpi=FDTDMPI((2, 1, 1)))
# Stop here. Transfer, submission and execution are separate actions.
```

```sh
python -m salmonpy.examples.prepare_fdtd NEW_DIRECTORY --mpi-grid 2 1 1
```

`salmonpy-prepared-fdtd.json` records prepared-not-run status, decomposition, rank
count and input hashes/sizes, without site-specific executable/launcher paths.
Existing directories are never overwritten. This is a solver SALMON input folder,
not the prepare_inputs material archive; verify_inputs does not accept this
format. It is not a physical convergence or runtime-compatibility certificate.

Transfer the folder if required and explicitly launch a matching audited SALMON
from the site's allocated batch job. Verify its recorded executable SHA256 at
startup rather than repeating source/object audits. Run in the input directory
and pass inputfile through stdin. For example, the launch portion of an allocated
Slurm job might use `srun --ntasks=2 "$SALMON_EXECUTABLE" < inputfile > stdout.log 2>&1`.
This is a site-specific illustration, not a management-node execution instruction
or automatic submission. Set queues, accounts, limits and threads according to
the site's rules in the job script.

## Site-specific launcher arguments

FDTDMPI defaults to rank_arguments=('-n','{ranks}'), preserving existing commands.
command(executable) only returns argv; it neither launches nor checks a binary.

```python
from salmonpy.fdtd import FDTDMPI
mpi = FDTDMPI((2, 1, 1), launcher=("site-launch",),
              rank_arguments=("--tasks={ranks}",))
argv = mpi.command("/site/salmon")  # preview only
# ('site-launch', '--tasks=2', '/site/salmon')
```

Use rank_arguments=() to append no rank-count arguments when the site obtains
counts from its allocation. The actual count must still match the input
decomposition. No arbitrary launcher semantics are inferred or certified. Only
{ranks} is substituted; other strings remain literal, without shell evaluation or
environment expansion. For jsrun, configure resource sets and tasks per set
consistently with MPI ranks according to site rules. Renaming the launcher alone
does not necessarily configure a different site's execution model.

SalmonExecutable.run remains the explicit child-process path from serial Python;
nested-launch protection inside MPI ranks stays enabled. For Python itself as a
caller-owned MPI application, use ParallelContext and solver in-process components
collectively as described in COUPLED.en.md. This addition does not unify the
separate DFT/TDDFT batch paths.


## Preparation-only DFT and TDDFT

`prepare_dft(model, new_directory, scf=None, save_restart=True, initial_guess=None)` writes the same
fresh DFT input, pseudopotentials and symmetry assets as the existing renderer,
then returns a Path. It starts no SCF or process. Default save_restart=True
retains normal GS saving/reuse in the future calculation; preparation itself
creates no GS. False disables restart output in that future run. Existing
DFT.run and warm-start numerics are unchanged. SCF nonconvergence retains results
and pauses downstream use for explicit residual review. Fresh inputs remain the
default; explicitly passing initial_guess stages its verified wavefunction seed.

```python
from salmonpy.preparation import prepare_dft
from salmonpy.dft import SCFSettings

folder = prepare_dft(model, "dft-input", scf=SCFSettings(max_iterations=300))
# model was created using DFT or the ASE bridge. Stop here.
```

`prepare_tddft(rt_input_file, new_directory, files=None)` preserves a supplied
solver RT input byte-for-byte and copies only explicitly listed local files. It
does not rewrite dt, waveform, gauge, parallel layout or directory_read_data.
It requires no executable/compute-node GS on the management node and does not
automatically discover, load or duplicate GS data.

```python
from salmonpy.preparation import prepare_tddft

folder = prepare_tddft("rt.inp", "tddft-input",
                       files={"pseudo1_rps.dat": "Si_rps.dat"})
# Existing GS references remain as supplied. Submission/execution is separate.
```

Match asset names to input references; dependencies are not inferred. Explicit
large files use streaming copies and hashes. If transferring GS files, select
and manage them explicitly. Resolve existing GS references on the compute node.
This helper does not certify input semantics, GS format/XC/grid/pseudopotential
compatibility, runtime capabilities, site layout or physical convergence.

The folders contain salmonpy-prepared-dft.json or salmonpy-prepared-tddft.json,
with prepared-not-run status and file hashes/sizes. These are not prepare_inputs
material archives. Existing directories are never overwritten.

```sh
python -m salmonpy.examples.prepare_electrons dft Si_rps.dat NEW_DIRECTORY
python -m salmonpy.examples.prepare_electrons tddft rt.inp NEW_DIRECTORY --asset pseudo1_rps.dat Si_rps.dat
```

Both examples stop after preparation, without run/submit continuation. The small
Si DFT fixture is not a convergence certificate. Explicitly launch a matching
audited SALMON in an allocated site job, passing gs.inp or rt.inp through stdin.
Verify the recorded executable SHA256 without repeating source/object startup
audits. HSE must use the HSE configuration; prepare_dft does not replace provenance
or capability checks or enable the existing DFT.run HSE batch path.

Python A→J workers are a separate execution mode: TDDFTInitialState.from_salmon
is a GS snapshot loader, and new_state starts a worker. Do not automatically
follow preparation with these when only management-node staging was requested.
Use the existing solver in-process path inside caller-owned MPI applications.

### Explicit wavefunction seed for preparation only

`prepare_dft(model, "new-prepared", initial_guess=previous_result)` shares the
existing DFT.run compatibility check and generates byte-identical warm-start
input. It copies only info.bin/occupation.bin/wfn.bin into initial_guess/, checks
the copied hashes before publication, and records required_executable_sha256
plus source-manifest provenance. The source GS stays unchanged; no executable
is loaded, no SCF starts and nothing is submitted. On the compute node, choose
the recorded executable SHA256 explicitly before a separate job launch.

Cell/grid/kmesh/species/PP/electron count/states/XC must match; ionic positions
may differ as in the existing warm start. This reuses wavefunctions, not mixing
history or an exact SCF checkpoint. Other seeds/backends and HSE live-state
initial-guess migration are separate work. The preparation example adds explicit
`--initial-guess GS_DIRECTORY`; its source must match that example's model.

## Acquire structure and potential sources

Acquire data on a connected workstation or facility-approved preparation node, never automatically during a compute job. First review applicable SALMON-inputs and SALMON-KNOWLEDGE evidence; choose the structure phase/cell/magnetism and PP XC/relativity/semicore explicitly.

For the current official Materials Project client, use Python >=3.12 in the preparation environment and `python -m pip install "salmonpy[materials-project]"`. A Python 3.10 compute environment can use the resulting local structure/PP files without mp-api. Set MP_API_KEY in the preparation environment; never paste it into chat, JSON, job scripts or shared records. Import never acquires data or installs dependencies.

```python
from salmonpy.structure import StructureInput
from salmonpy.pseudopotentials import candidates_for_elements
from salmonpy.preparation import prepare_material_sources, verify_material_sources

# Only after authorizing acquisition and selecting this exact ID/cell representation:
structure = StructureInput.from_materials_project(
    "mp-149", allow_download=True, conventional_cell=False,
)
# Offline alternative, no API key:
# structure = StructureInput.from_file("reviewed.cif", format="cif")
choices = candidates_for_elements(
    structure.atoms.get_chemical_symbols(), xc="PBE",
    relativity="scalar-relativistic",
)
print(choices)
bundle = prepare_material_sources(
    structure, "NEW_SOURCE_DIRECTORY", material_id="sample",
    xc="PBE", relativity="scalar-relativistic",
)
checked = verify_material_sources(bundle)
print(checked["manifest_sha256"])
```

False preserves the retrieved final cell; True explicitly requests the client's conventional-cell conversion. No silent orthogonalization or occupancy substitution occurs. Check how cell representation affects k-set symmetry and grid support.

After choosing potentials, call prepare_material_sources with a different new destination and e.g. selections={"Si": "pseudodojo-pbe-0.4-sr-standard-si"}, allow_download=True. With allow_download=False, selected files remain pending without network access. Missing candidates, unselected elements and pending downloads remain separate; no silent XC/SOC substitution. Candidate lookup searches the installed reference catalog, not the entire provider website. Missing does not mean a potential is unavailable from that provider. Out-of-catalog files use the existing explicit reference/download or local staging APIs.

Outputs include ASE-readable structure.extxyz, structure-source.json, candidates.json, selected PP/download records and material-sources.json with file hashes. MP sources also preserve source-structure.json (pymatgen representation), exact material ID, available DB/client version, structure hash and references, never credentials. Unknown rights metadata remains null; check source terms rather than invent permission.

After transfer, verify_material_sources(TRANSFERRED_DIRECTORY, manifest_sha256=RECORDED_HASH) checks declared files without acquisition/execution. Existing output directories are not overwritten and failed downloads publish no partial bundle. Prepared here means source records only: DFT_input_ready is false. Electron/state counts, magnetism, grid/Nk/dt and SCF settings are not adopted automatically.

Official references: [MP client setup](https://docs.materialsproject.org/downloading-data/using-the-api/getting-started), [structure by material ID](https://docs.materialsproject.org/downloading-data/using-the-api/examples), [PP selection/download](PSEUDOPOTENTIALS.en.md).

## Prepare and run many structures

For research that pauses after each new GS, select only one item, for example `run_structure_batch(..., item_ids=[chosen_id])`. Save the GS and residual data/plots, stop, and wait for human review before the next call. The generic batch continues its queue after item failures or a `review-required` record; that label is not a whole-queue human-approval pause. Do not automatically cancel independent calculations already running.


`prepare_structure_batch` stages inputs only; `verify_structure_batch` checks them
without running code. Transfer the bundle and explicitly call `run_structure_batch`
on an appropriate compute node. Item IDs distinguish structures; a material ID may
be shared by several items.

```python
from salmonpy.preparation import prepare_structure_batch, verify_structure_batch
items = {
    "original": {"material_id": "my-material", "structure": structure_a,
                 "conditions": conditions_a, "files": {"pseudo.upf": local_upf}},
    "displaced": {"material_id": "my-material", "structure": structure_b,
                  "conditions": conditions_b, "files": {"pseudo.upf": local_upf}},
}
bundle = prepare_structure_batch(items, "new-batch-inputs", structure_format="extxyz")
verified = verify_structure_batch(bundle)
```

Supply `StructureInput` objects and JSON conditions per item (XC, grid, Nk, dt,
parallel settings or custom backend parameters). This layer does not interpret
those conditions. `files` maps relative item-local names to existing local files.
Relative sources use `base_directory` (default current directory). List dependencies
explicitly: parameter paths are neither discovered nor rewritten; nothing downloads.
`extxyz` retains attributes supported by ASE. Choose `pymatgen-json` to preserve
pymatgen-specific properties and install pymatgen in preparation and execution
environments. Verification checks file SHA256/size; use the separately saved
`manifest_sha256` to anchor the manifest itself. Integrity is not physical validity.

Prepare from external JSON:

```sh
python -m salmonpy.examples.structure_batch --write-input my-batch.json
# Edit my-batch.json and provide its local structure files first.
python -m salmonpy.examples.structure_batch my-batch.json new-batch-inputs
```

`examples/inputs/structure_batch.json` is a format template. Provide your own local
structure files and settings; relative source paths use the JSON directory.
This command has no calculation-start option.

### Connect a calculation adapter

```python
from salmonpy.preparation import run_structure_batch
# Supply run_one yourself; this call starts the requested work.
report = run_structure_batch("new-batch-inputs", "new-batch-results", runner=run_one)
retry_ids = [item["id"] for item in report["items"] if item["outcome"] == "failed"]
if retry_ids:
    retry = run_structure_batch("new-batch-inputs", "new-retry-results",
                                runner=run_one, item_ids=retry_ids)
```

The callback signature is `run_one(structure, conditions, *, item_id, material_id,
input_directory, output_directory)`. Structure/settings are detached copies;
`input_directory` holds item-local assets and `output_directory` is a newly created
private output folder. Invoke DFT or another selected calculation API inside this
function. Do not modify inputs; the adapter must clean up its solver states and
child processes.

Return a mapping with `results` and optionally `convergence`, `cost`, `artifacts`,
`scientific_assessment`, `outcome`, as in the [research record](OUTPUTS.en.md#record-material-conditions-convergence-and-cost).
Artifact relative paths use the private output folder. Save arrays/figures through
the existing calculation output API and reference the files. For example, after
obtaining `gs` and a saved `scf_report` inside the callback:

```python
return {
    "results": {"energy": {"value": gs.energy_hartree, "unit": "hartree"}},
    "convergence": {"status": "SCF-converged", "grid_and_kmesh": "not-assessed"},
    "artifacts": {"gs_manifest": gs.directory / "ground-state.json",
                  "residual_report": scf_report / "report.json"},
}
```

Without `comm`, as in the example above, execution is sequential in one control
process. For concurrent cases, explicitly select the MPI group interface below.
MPI launch and scheduler submission are never automatic. Respect each backend's
parallel settings and the site's job policy. Reuse existing results
explicitly in the adapter. Default callback outcome is `completed`; if only
preparing/submitting an external job, return `outcome="prepared"` rather than
claiming its completion. Memory remains unknown unless reported. When no elapsed
time is supplied, record host wall time for item setup and callback execution.
Use the backend's resource controls and budget warnings where needed.

`batch-results.json` links the input manifest hash and each item record/hash.
Inputs and old outputs are never overwritten. Ordinary exceptions fail only that
item; later items continue. Unconverged SCF becomes `interrupted` with
`convergence.status="review-required"` and links to available residual reports;
that calculation is not resumed automatically. User interrupts are recorded and
re-raised. `finished` means enumeration finished, not that all items succeeded or
are physically valid. Exception messages are retained: custom adapters must avoid
putting secrets in them.

### Automatic saved-GS collection and custom codes

A runner may return `GroundStateResult` instead of a mapping. With a caller-prepared
`executable` and explicit per-item DFT/SCF settings:

```python
from salmonpy.ase import dft_from_atoms
from salmonpy.dft import Pseudopotential, SCFSettings

def run_one(structure, conditions, *, item_id, material_id, input_directory, output_directory):
    pseudos = tuple(
        Pseudopotential.from_file(input_directory / pp["file"],
                                 atomic_number=pp["atomic_number"], local_channel=pp["local_channel"])
        for pp in conditions["pseudopotentials"]
    )
    calculation = dft_from_atoms(structure.atoms, pseudopotentials=pseudos, **conditions["dft"])
    return calculation.run(executable, output_directory / "gs",
                           scf=SCFSettings(**conditions["scf"]),
                           threads=conditions["threads"], timeout=conditions["timeout"])
```

Stage potentials through `files` during preparation. This wrapper follows the DFT
entry's supported XC/parallel scope; it does not enable unsupported calculations.
The batch collects conditions, energy, SCF residuals and plots. An SCF review pause
retains saved results and evidence without automatic continuation into TDDFT.

Custom backends may return a result implementing
`research_record_data(*, report_directory=None)`. Return a research-record mapping;
optional `conditions` represents recorded settings and is kept alongside requested
settings. A supplied directory is a new diagnostic output destination; with `None`,
return existing information only. Returning the mapping directly works as well.
Collection errors are recorded; physical validity is never certified automatically.

A batch runner may also return an `OutputArchive` from TDDFT `finish()` or `save_arrays()` directly. This collects array indexes/units without new analysis or convergence decisions; see [output records](OUTPUTS.en.md).

### Inspect saved batch results

```python
from salmonpy.preparation import read_structure_batch_results

summary = read_structure_batch_results("saved-batch-results", verify=False)
print(summary["counts"])
for item in summary["report"]["items"]:
    print(item["id"], item["material_id"], item["outcome"])
# Explicitly include referenced evidence files when needed.
checked = read_structure_batch_results("saved-batch-results", verify=True)
```

Reading requires no ASE, solver or original prepared inputs. It starts no calculation, retry, MPI or scheduler query. `records` maps item IDs to research records; not-run/not-selected items have `None`. Counts summarize saved execution outcomes, not scientific passes. Inspect each record's `convergence` for review reasons.

Use `verify=False` for listing without reading large referenced arrays/figures. Record-file SHA256 and item/material/outcome bindings are always checked. `verify=True` additionally checks evidence existence/size/SHA256. An independently saved aggregate manifest hash may be supplied as `manifest_sha256`. Original input verification is a separate `verify_structure_batch` operation, not established by this reader.

Select failed item IDs from the saved report and explicitly call `run_structure_batch` into a new output directory when appropriate. Reading never retries jobs or changes SCF review conditions automatically.

## What post-transfer verification establishes

`verify_inputs()` compares the input bundle schema, inventory, file sizes and
SHA256. `verify_material_sources()` checks structure/pseudopotential candidate
or selection records and their referenced inventory, sizes and SHA256. Neither
verifier starts acquisition or a calculation. Pass a separately recorded
`manifest_sha256` to check the manifest identity as well.

Passing file checks does not certify pseudopotential suitability, converged
conditions or availability of all execution dependencies. Execute calculations
explicitly, separately from preparation and checking on a management node.

### What batch verification covers

Input verification checks duplicate item IDs, structure formats, inventoried file references and their SHA256/size. The caller-supplied `runner` owns the meaning and applicability of custom `conditions`. Successful verification does not automatically start execution. Supply a separately retained input manifest SHA256 explicitly when pinning that manifest.

Result loading checks schema, item IDs, outcomes and their research-record bindings. Even with `verify=False`, record-file hashes and item bindings are checked, while referenced figures and arrays are not verified. Success does not certify physical convergence or verify the original input bundle. User-code side effects and numerical validity are outside this reader's guarantees.


## Inspect declared files and structures independently

```sh
python -m salmonpy.preparation input.json --code calculation.py \
  --file waveform.dat --file-sha256 Si.upf RECORDED_SHA256 \
  --structure extxyz Si.extxyz --report NEW_CHECK.json
```

Paths are relative to the input JSON location, or inside the selected input
bundle. --file checks existence/size only, without reading large wavefunction
payloads. --file-sha256 reads only the declared file to compare its recorded
hash. Existing CIF/extxyz/pymatgen-json readers check ordered structures, species,
atom count, finite coordinates and periodic cell geometry. CIF symmetry expansion
follows the reader's convention. Expected counts can be checked explicitly:

```python
from salmonpy.preparation import check_job
report = check_job(
    None, "input.json", files={"Si.upf": "RECORDED_SHA256"},
    structures=[{"path": "Si.extxyz", "format": "extxyz", "expected_atoms": 2}],
)
```

--code is optional. Supplied Python is never imported/executed; dynamic references
and structures are not inferred by running user code. Custom structure formats
or unavailable optional readers are marked not-checked. Even status=passed can
include uninspected items: read not_checked and individual results. Source length
units, physical suitability and agreement with the intended calculation need
separate review.

Check a SALMON namelist against the selected executable before submitting:

```sh
python -m salmonpy.runtime check-input --executable SALMON_PATH \
  --sha256 RECORDED_BINARY_SHA256 --input gs.inp
```

This only inspects XC/compiled Libxc support and does not launch a solver. It is
not a validator for arbitrary custom backends.

## Run multiple cases inside one submitted MPI job

Prepare structures, material IDs and per-case settings with `prepare_structure_batch`.
Pass an existing caller communicator and `group_sizes` to `run_structure_batch`.
For example, 16 ranks with `[4, 4, 4, 4]` run four cases concurrently, each with
four internal ranks. Unequal group sizes are allowed. Prepared-order round-robin
queues are fixed; this is not work stealing between finished groups.

On the management node, explicitly run the separate check:

```sh
python -m salmonpy.examples.structure_batch_mpi run.json --check
```

Create its template with `--write-input run.json`. JSON specifies
`input_directory`, `manifest_sha256`, `group_sizes`, `item_ids` and `runner`.
The check inspects inventories, hashes, structure syntax and case assignments.
It never initializes MPI, imports the runner, calculates or submits a job.
Also run the chosen backend's input/runtime checks, including Libxc support.
Arbitrary custom settings, resource sufficiency and physical accuracy are not checked.

On allocated compute nodes, launch Python once with the facility launcher:

```sh
mpiexec -n 4 python -m salmonpy.examples.structure_batch_mpi run.json --run NEW_RESULTS
```

The editable submission example is `examples/jobs/structure_batch.slurm`.
Direct Python use:

```python
from mpi4py import MPI
from salmonpy.preparation import run_structure_batch

report = run_structure_batch(
    "prepared-structures", "new-results", runner=my_collective_runner,
    comm=MPI.COMM_WORLD, group_sizes=[2, 2],
)
# Caller rank zero receives the report; other ranks receive None.
```

All group ranks call
`runner(structure, conditions, *, comm, item_id, material_id, input_directory, output_directory)`.
Use the supplied `comm` for internal parallelism, never `MPI.COMM_WORLD`.
Only the group leader's return value is collected, using the existing research
record contract. Output directories differ between cases but are shared inside
each group; assign file writers explicitly. Close per-case states before returning.
Reusable group resources belong to the `runner_factory` context described below.

DFT/TDDFT runners must use communicator-aware retained-GS/electronic interfaces.
For example, pass this communicator as `context.solver_comm` to
`NativeGSBackend.open(context)`; `retained_gs.py` demonstrates the existing API.
Subprocess-based `DFT.run` is not the subgroup interface: do not start a nested
`mpiexec`. Consult each backend for supported XC/decompositions. This batch
validation does not newly establish all XC/decomposition combinations.

The included `ld_response` runner is a small working example. Per-item
`conditions` contains `ld` (model coefficients), `dt`, and `field_file`
(rows Ex,Ey,Ez in atomic units); stage that waveform in the item's `files`.
Geometry is recorded but does not enter this homogeneous LD model. It calculates
on the group leader only, so one-rank groups are preferable for real LD sweeps.
Replace the runner with `"my_package.jobs:run_case"` for custom calculations;
it is imported only during explicit `--run`.

Ordinary Python item errors are recorded and remaining cases continue. Read the
merged `batch-results.json` with `read_structure_batch_results`; aggregation
transfers no wavefunctions or numerical output arrays. The runner must provide
collective error handling and cleanup inside its solver. Process loss or a rank
stuck in an internal collective is not recoverable here; use site wall-clock
limits. Application-wide communication is limited to setup and final reporting,
not individual solver updates.

Full input hashing runs once on caller rank zero at setup; its verified inventory is distributed to the groups. It is not repeated for each rank or case. Keep staged inputs unchanged during execution.

### Keep one DFT session per group

Select `runner_factory` instead of `runner` to keep the calculation library open
once per group while creating/closing independent GS states for each case:

```json
{
  "input_directory": "prepared-structures",
  "manifest_sha256": null,
  "group_sizes": [2, 2],
  "item_ids": null,
  "runner_factory": "salmonpy.examples.structure_batch_mpi:dft_group",
  "runner_options": {"build_record": "build.json", "decomposition": "orbital"}
}
```

The build-record path is relative to this execution JSON. `"orbital"` assigns the
group ranks to orbitals; an explicit layout is `[k, orbital, x, y, z]`. Prefer
orbital parallelism, then consider spatial decomposition for larger domains or
additional parallelism. Each backend's decomposition restrictions still apply.
The built-in structure adapter is periodic ASE→DFT. Example per-case conditions
(these Si connection-test values are not converged optical settings):

```json
{
  "pseudopotentials": [{"path": "Si.upf", "atomic_number": 14, "local_channel": 0,
                       "sha256": "REPLACE_WITH_ACTUAL_SHA256"}],
  "dft_settings": {"states": 40, "grid": [32, 32, 32], "kmesh": [2, 2, 2], "xc": "libxc_pbe"},
  "scf": {"max_iterations": 1000, "mixing_rate": 0.1, "tolerance": 1e-9},
  "save_restart": true
}
```

Stage pseudopotentials in each item's `files`. Other `dft_from_atoms` options,
including grid spacing, can be provided in `dft_settings`. Run `--check` before
submission: the selected built-in DFT route additionally checks PP hashes,
structure/model/SCF construction, orbital counts/layouts and library identity /
compiled Libxc support. It does not load a library, initialize MPI or certify all
ABI/XC combinations.

Per-case records include energy, residuals and references to residual CSV/plots.
`save_restart=true` saves a direct SCF checkpoint and requests regular GS restart output where supported by the backend;
`false` omits both. Choose true for normal research that will reuse GS data.
Unconverged cases remain `review-required` / `interrupted` with a warning and
retained diagnostics; no automatic TDDFT continuation occurs. Other independent
cases may proceed. Review residual plots before using the unconverged result.

Custom `runner_factory(comm=group, work_directory=...)` returns a context manager
yielding a callable for the whole queue. All group ranks enter/exit it before the
private communicator is freed. Factories own collective initialization error
handling and cleanup, using only their group rather than global MPI.

## Run independent TDDFT responses from one saved GS in one job

Reuse a saved crystal GS for different polarizations, strengths or waveforms.
Each MPI group processes its queue with fresh electronic states, without repeating SCF.

```sh
python -m salmonpy.examples.prepare_tddft_batch --write-input prepare.json
# Edit GS path, recorded manifest SHA256, waveforms and library build record.
python -m salmonpy.examples.prepare_tddft_batch prepare.json NEW_CAMPAIGN
python -m salmonpy.examples.structure_batch_mpi NEW_CAMPAIGN/run.json --check
# Preparation/checking ends here. Explicitly run on a compute node:
mpiexec -n 4 python -m salmonpy.examples.structure_batch_mpi NEW_CAMPAIGN/run.json --run NEW_RESULTS
```

The template's `group_sizes: [2, 2]` runs two independent two-rank electronic groups.
Each entry of `cases` supplies a condition ID, `drive_file` and `dt`.
A waveform has four columns: time and the x/y/z components of A/c, all in atomic units.
Start at time zero with zero A/c and uniform sample spacing equal to `dt`.
Three-component waveforms also specify circular polarization.

`gs.directory` names a saved `GroundStateResult`; `manifest_sha256` is the retained
SHA256 of its `ground-state.json`. `runner_options.build_record` names the MPI
calculation-library build record. `decomposition: "orbital"` uses orbital parallelism;
an explicit decomposition is `[nproc_k, nproc_ob, nproc_rgrid_x, nproc_rgrid_y, nproc_rgrid_z]`.
All groups must be able to read the same GS path. Preparation collects structures
and waveforms without copying wavefunctions/density. Execution leaves the source GS unchanged.

This example supports periodic fixed-ion A/c-driven calculations. Use a separate
runner for E-driven molecules. A converged GS is the default; use an unconverged
one only after reviewing its residuals and explicitly setting `allow_unconverged_gs: true`.
A group retains at most one TDDFT model and creates a fresh state for every case.
Excitation and history from a preceding case are not carried over.

Outputs include time, input A/c, electric charge-current density and, with
`measure_electron_number: true`, measured electron number. Background current is retained.
Per-item research records and `batch-results.json` retain item/material IDs,
GS identity, execution settings and array references. List records with
`read_structure_batch_results` and read arrays with `OutputArchive`.
`--check` inspects files, structures, waveforms and compiled XC availability;
it does not certify every ABI/MPI arrangement or physical convergence.
After a short execution check, prepare grid/k/dt/duration comparisons and figures.

### Inspect saved batch results as figures

```sh
python -m salmonpy.examples.plot_tddft_batch --write-input plot.json
# Set batch_directory; optionally select item_ids and edit title/dpi.
python -m salmonpy.examples.plot_tddft_batch plot.json NEW_FIGURES
```

Requires Matplotlib. Plots saved x/y/z currents and electron number when recorded.
No original GS, input bundle, solver library or MPI is required; nothing is recomputed.
Background currents, units and time axes remain unchanged. Different recorded units
are rejected rather than silently converted for an overlay. Failed/unexecuted cases
and cases lacking required arrays are listed in report.json while available cases
are plotted. Missing electron-number histories are explicit. Completion counts or
figures do not establish physical convergence. Supply manifest_sha256 to pin the
saved batch identity. Existing figure directories are never overwritten.

## Batch molecular E responses from a saved GS

```sh
python -m salmonpy.examples.prepare_molecular_batch --write-input prepare-molecule.json
# Set GS folder/input name, calculation-library record and E waveforms.
python -m salmonpy.examples.prepare_molecular_batch prepare-molecule.json NEW_CAMPAIGN
python -m salmonpy.examples.structure_batch_mpi NEW_CAMPAIGN/run.json --check
# Explicit execution on compute nodes only:
mpiexec -n 6 python -m salmonpy.examples.structure_batch_mpi NEW_CAMPAIGN/run.json --run NEW_RESULTS
```

This adapter supports isolated fixed-ion scalar PZ/B3LYP/VWN3/VWN5 with uniform E or prepared grid E/H.
SOC uses separate interfaces. PZ requires a calculation-library record explicitly declaring retained-GS PZ response support; preparation rejects missing support. Single-lifetime file-worker restrictions are unchanged.
`group_sizes: [3, 3]` creates two groups, each with one controller and two electronic ranks.
`decomposition: "orbital"` distributes orbitals over the two electronic ranks.

For spatial parallelism, use `decomposition: [1, 1, 2, 1, 1]` and
`group_sizes: [3, 3]`. For two orbital ranks × two spatial ranks, use
`decomposition: [1, 2, 2, 1, 1]` and `group_sizes: [5, 5]` (ten ranks total).
Start with orbital parallelism; add spatial parallelism for a large domain or
when additional ranks are needed. These layouts agree with orbital-only
responses for C₂H₂ with PZ and B3LYP in short uniform-E and saved-near-field
E/H connection tests. Full-history layout comparisons, molecular SOC, physical
convergence and site performance require separate assessment.
An explicit five-integer layout also counts electronic ranks only, with k=1.

`gs.directory` contains existing input, pseudopotentials and data_for_restart;
`input_file` is its relative input filename. Preparation records a source-content
identity, checked before execution. No new SCF or GS copies are made. Each
response borrows independent seed values from the group's retained GS.
The user reviews source-GS convergence and physical settings. Waveforms have
four atomic-unit columns: time, E_x, E_y, E_z, with zero initial time/E and spacing dt.
Structure reading needs ASE and f90nml.

Export an external grid-E/H configuration template without starting a calculation:

```sh
python -m salmonpy.examples.prepare_molecular_batch --write-grid-input prepare-grid.json
```

Edit the saved-GS, calculation-library and field-file paths, and match dt to the
field interval. Exporting this template neither creates fields nor reads a GS.
Then use the same separate preparation, --check and MPI execution commands as
for uniform E above.

For spatially varying fields, replace a case's `drive_file` with `grid_file`:

```json
{"grid_file": "molecule-grid-eh.dat", "dt": 0.003}
```

Supply a complete `SALMONPY_NEAR_GRID_V1` history written by
`GridFieldSeries.write(...)`. It retains atomic-unit E/H, component-specific grid
origins, spacing, molecular position and path-integration center. H equals B in
the molecular vacuum region. Start at time zero with zero E/H and spacing dt.
N updates require frames 0 through N+1. Electronic step n−1→n receives frames
n,n+1 through the existing path-integral Hamiltonian interface. Center Yee H in
time when preparing the history; this batch performs no implicit resampling.

For saved FDTD data, follow [grid-history preparation](ISOLATED_TDDFT.en.md)
and retain grid origins, spacing, molecular position and the E/H time convention.
Several cases may reference the same grid_file; each receives an independent
electronic state. FDTD need not run again. If selecting a time segment, check
its initial-state/time correspondence rather than silently resetting the origin.

The input audit also checks molecule_position, the FDTD-coordinate integration
center corresponding to center in TDDFT coordinates, against every E/H component
grid. Component-specific origins and the solver's boundary-roundoff tolerance
are retained. An unambiguously outside center is rejected before calculation.
This does not certify coverage of the whole electronic grid, stencil halo or
nonlocal-projector paths; that scope stays in not_checked and must be considered
when preparing the field patch.

Preparation copies the field file into the input bundle. Only each controller
holds the complete history; it is not broadcast to every electronic rank. The
existing grid-frame interface transfers the requested pair. Responses record
`field_mode: "grid_eh"`, dipole and electron number, while the input bundle
retains the spatial E/H. No point E is substituted for a spatial field.
Uniform-E cases retain their E time series and use `field_mode: "uniform_e"`.
Choose exactly one field file per case. This does not automatically enable
molecular SOC or return molecular current to FDTD for bidirectional coupling.


Outputs are dipole, electronic dipole change and measured electron number;
background values are retained. Internal energy is included when reported valid
for every sample. A molecular dipole is not bulk current density.
Select `observable: "dipole"` in the plot_tddft_batch JSON to view saved results
without the original GS, solver or MPI.

`--check` inspects files, structures, waveforms and compiled Libxc availability,
not every ABI or site-MPI arrangement. Python input errors that return on all
ranks are recorded per case. Deep native failures that may leave a peer blocked
terminate the job: this dedicated-rank route does not guarantee continuation of
other cases after such a failure.

### A passing check is not execution approval

A `passed` check_job report means that the selected static checks found no errors. `not_checked` can remain; a custom format or unavailable reader is not automatically a failure. Review those omissions, runtime/Libxc capabilities and scientific settings separately. Completion of the checker never automatically launches or submits a calculation.
