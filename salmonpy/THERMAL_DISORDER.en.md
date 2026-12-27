# Thermally displaced structures (experimental)

Treat SALMON forces as diagnostic outputs, not as trusted inputs for geometry optimization or phonon generation. Use a separate method such as QE for relaxation and force constants, then pass the resulting structures to SALMONpy GS/optical-response calculations. Implementation checks, including NLCC records, do not certify force accuracy.

## Recorded verification scope

| Connection | Recorded conditions | Outside this check |
|---|---|---|
| QE → force-constant import | Si2³/4³ q meshes; all-q conversion differences below 4×10⁻⁶ THz. The approximately 0.229 THz acoustic-sum-rule change is reported separately | Real polar-material NAC, physical q/cutoff convergence |
| Displaced structures | Real-Si0/300 K generation/import and structure-only batch preparation | A thermal average from one structure; full reference gauge/sign equivalence of SDM |
| GS → xyz response → saved analysis | Pristine and 300 K harmonic 16-atom Si; converged SCF,128 updates per direction at dt=0.02 au, background current retained | Optics converged in duration, grid, k mesh and sample count |

Reuse these recorded connection checks rather than repeating them as onboarding. Plan the convergence needed for the user's material and observable separately.

## Choose the entry point from the data you already have

| Available data / purpose | Entry point | Read phonon data? |
|---|---|---|
| Generate structures from force constants | `PhononModel` → `harmonic_sample` | Yes |
| Use already-generated structure files in electronic calculations | `structure_batch` → DFT structure batches | No; ASE reads the structures |
| Compare a displaced structure with reference phonon covariance | `import_displaced_structure`, or `thermal_response` with `method="external"` | A reference model is required |

**For electronic calculations on existing snapshots, do not rerun QE or reload force constants.** Retain the temperature and generation conditions alongside the structure files. This route does not revalidate phonon frequencies or the thermal distribution.

### Prepare a batch from structure files alone

```sh
python -m salmonpy.examples.structure_batch --write-input snapshots.json
# Edit each item's structure, material ID, electronic settings and PP files.
python -m salmonpy.examples.structure_batch snapshots.json NEW_SNAPSHOT_INPUTS
python -m salmonpy.examples.structure_batch_mpi --write-input run.json
# Select the DFT runner_factory, calculation library and MPI group sizes.
python -m salmonpy.examples.structure_batch_mpi run.json --check
```

Use the [DFT group conditions](PREPARATION.en.md) for the settings layout. Give snapshots distinct item IDs while retaining the common material_id. Include pseudopotentials through each item's files mapping. Temperature, generator and generating-input hashes can be retained as an additional snapshot-source.json asset. Keep conditions in the DFT adapter's supported shape.

This route does not automatically compare the source phonon XC/pseudopotentials with the electronic settings. Compare known generation conditions and review differences; unknown conditions are not agreement. Use the reference-model route when those correspondence checks are needed.

These commands prepare and inspect structures/settings only: no phonopy, MPI, calculation library, GS calculation or submission is started. Explicitly invoke --run through the site's launcher for computation.

Distinguish saved GS formats. The DFT group adapter saves an SCF-state checkpoint when save_restart=true; it is not the process-based GS bundle containing ground-state.json. Follow [GS-state restart](NATIVE_GS.en.md): session.run(..., restart=...) restores a retained GS, and supported crystals connect through gs.tddft_model(...). Review SCF convergence before continuing. Do not pass one saved format directly to a loader expecting the other.

## Basic workflow: reuse phonon-generated snapshots

1. Obtain an equilibrium structure and phonon force constants with QE or another external method. Do not use SALMON forces.
2. Choose the temperature and sampling method, then generate displaced snapshots. Use `harmonic_sample` for harmonic samples or `import_displaced_structure` for externally generated snapshots.
3. Prepare a separate GS for each fixed snapshot and run TDDFT from that GS. A pristine control also needs its own GS with matching electronic settings.
4. Preserve and compare per-snapshot results and conditions. One snapshot is not a thermal ensemble average; examine sample count, temperature and supercell dependence as appropriate to the research question.

This is not ionic MD during TDDFT: atoms remain fixed in each electronic calculation. Experimental SDM optimization and ZG.x equivalence checks are not prerequisites for using harmonic samples or external snapshots.

Pass a generated/imported `displacement` to the shared preparation interface:

```python
from salmonpy.disordered_response import prepare_disordered_response

# Supply conditions selected for the material and available resources.
prepared = prepare_disordered_response(
    model, {"snapshot-001": displacement}, "new-optical-inputs",
    material_id=material_id, pseudopotentials=selected_potentials,
    dft_settings=reviewed_dft_settings, scf=selected_scf,
    dt_au=selected_dt, response_steps=selected_steps,
    impulse_A_over_c=selected_impulse,
)
```

This call prepares inputs only. It starts no QE, GS, TDDFT or job submission. Audit the inputs, then explicitly run calculations in the compute environment.

## Available interface

Generate harmonic Gaussian structures from nonpolar phonopy force constants.
ASE coordinates, cell and masses are preserved; coordinates are not wrapped.
Structure generation does not launch QE, a ground-state calculation or TDDFT.

```python
from salmonpy.thermal_disorder import PhononModel, harmonic_sample

# phonons is a phonopy object with checked convergence and acoustic sum rule.
model = PhononModel.from_phonopy(phonons, provenance={"source": "my force constants"})
displacement = harmonic_sample(model, temperature_k=300, quantum=True, seed=1234)
atoms = displacement.atoms
report = displacement.report
```

ASE and phonopy are optional dependencies. Use a matching wheel containing the
calculation library. `quantum=True` includes zero-point motion; `False` selects
the classical distribution. Temperature is in K, coordinates in angstrom,
masses in amu and force constants in eV/angstrom². Fortran computes amplitudes
and displacement tensors. This initial implementation diagonalizes all real
supercell modes; matrix memory grows quadratically with atom count.

`thermal_covariance_angstrom2` is the analytical per-atom thermal tensor;
`actual_second_moment_angstrom2` is the displacement outer product for this
one structure. A stochastic sample need not equal the ensemble average.
Compare multiple samples with statistical uncertainty. Reports preserve the
seed, NumPy version and force-constant SHA256. Random streams and eigenvector bases may change with NumPy or calculation-library versions. Returned structures are independent copies.
For external structures, preserve atom order: exchanging identical atoms
cannot be detected from species and positions alone.

## Checking modes

No silent acoustic-sum-rule correction is applied. Exactly three near-zero
modes must span rigid translations; only those modes are excluded. Other zero
or imaginary modes require inspection of structure and force constants.
Direct from_phonopy accepts bare FC only. For NAC, use from_qe with the
frequency/structure/unit checks below. Real polar-material validation remains separate.

## External structures

`import_displaced_structure(path, reference=model, source=...)` reads a structure
with source `program`, `version` and `inputs_sha256`. It checks cell, species
sequence and periodic boundaries and records actual displacement tensors.
It does not execute ZG.x or implement anharmonic SDM.

## Prepare QE input files

Run `python -m salmonpy.qe_phonons --input conditions.json --output new-qe-inputs`
to write relaxation, SCF, ph.x, an additional Gamma calculation and q2r inputs,
then exit. No QE process, submission or download starts. The public Python API is
`plan_qe_phonons(atoms, ..., directory=...)`; `--help` describes the CLI.
`verify_qe_phonon_plan("new-qe-inputs")` checks the staged files without running
anything. Keep its returned `manifest_sha256` separately and pass it back to also
pin the inventory itself. File identity is not convergence certification.

The external JSON uses `structure_file`, optional `structure_format`, and a
`pseudopotentials` mapping from symbols to `path` and pinned `sha256`. Relative
paths are resolved from the JSON directory. Also provide `xc`, `ecutwfc`,
`ecutrho`, `kpts`, `koffset`, `qgrid`, `supercell_matrix`, `tr2_ph`, `conv_thr`,
`electron_maxstep`, `mixing_beta`, `occupations` and `relax`. For relaxation,
`relax_settings` contains `forc_conv_thr`, `etot_conv_thr` and `nstep`; omit it
when `relax=false`. The q grid must match the diagonal supercell matrix.
Cutoffs and the SCF energy threshold are Ry; the force threshold is Ry/bohr.
`tr2_ph` retains QE's definition. Smearing requires explicit `smearing` and
`degauss` (Ry). Choose/converge these settings in QE; no physical cutoffs are
supplied by this preparer. The initial scope is neutral, nonmagnetic scalar
cells, fixed-cell atomic relaxation and PBE/PZ/PBEsol UPF metadata. Initial
charge/spin and unequal masses for one symbol are not silently discarded.

With `relax=true`, `scf.in` still contains the initial geometry: it is a template
that must be regenerated from the relaxation output. `step_order` records that
operation. The CLI remains preparation-only. Even explicit execution through q2r does not
complete frequency validation, so the prepared plan remains `execution_ready=false`.

For polar systems the plan preserves the original Gamma matrix, calculates a
separate Gamma matrix with `epsil=false` using `ph_gamma_no_born.in`, then replaces
the q2r Gamma input. Original Born charges/dielectric data must remain separate
for phonopy. Explicit execution preserves and replaces the Gamma files; NAC import and
all-commensurate-q frequency checks are explicit post-run operations below. `dielectric="none"` records an intention not to use NAC;
it does not suppress QE's own automatic dielectric calculation under `ldisp`.

## Explicitly execute QE

Call `run_qe_phonons(plan, pw=..., ph=..., q2r=..., executable_sha256=...,
launcher=["mpiexec", "-n", "4"], threads=1, timeout=3600, directory="new-qe-run")`
only after choosing resources and storage. `plan` accepts the preparation return
value or its directory. Supply caller-audited binary hashes under `pw`, `ph`,
and `q2r`; hash matching does not itself establish an eigensolver audit. For
serial execution use `launcher=[]`; site launcher arguments are caller-owned.
Do not invoke this subprocess driver from inside an MPI rank.

The runner reads relaxed coordinates from QE XML into an ASE structure and regenerates SCF before running
SCF, the phonon mesh, a no-Born Gamma calculation and q2r. It preserves the original
Gamma matrix before replacement. The prepared directory remains unchanged.
`result.atoms` returns the retained geometry; `result.report` reads `run.json`.
Each stage retains command/version/status/time/hashes and combined stdout/stderr.
Unconverged SCF or relaxation, failed exit, timeout and non-Gamma replacement stop
later stages. The raised error's `directory` points to retained partial outputs.

Final status is `q2r-completed-not-frequency-validated`. Call the import/check interface below for force constants, ASR/NAC and all-q
comparisons before building a thermal model. Synthetic tests cover errors and sequencing; real Si2³/4³ QE runs and all-q conversion checks are also recorded. These do not certify physical convergence.

## Import and compare every commensurate q point

Call `checked = read_qe_phonons(result, frequency_tolerance_thz=0.01)`, then
inspect `checked.report`. The tolerance is an example, not a universal value;
choose an absolute THz threshold. `checked.phonopy` returns an independent
phonopy object; `checked.to_model()` builds harmonic modes. Alternatively use
`PhononModel.from_qe(result, frequency_tolerance_thz=...)`. Import starts no QE,
GS or TDDFT process and does not modify retained outputs.

PH_Q2R FC are explicitly converted from Ry/bohr² to eV/angstrom². The adapter
checks ordered structure/cell/positions and q dimensions, expands PH stars
and time reversal for this nonmagnetic real-FC route, and compares every
supercell q point. QE Cartesian q in 2pi/alat is converted to fractional
reciprocal coordinates. Missing coverage or frequency differences above the
caller tolerance are rejected. A frequency-comparison error exposes its
`comparison` data (q points, frequencies, references and errors) for inspection.
Raw and post-ASR differences are reported
separately; phonopy applies ASR by default.

QE NAC-bearing q2r FC are rejected instead of corrected twice. With
`dielectric="auto"`, PH dielectric/Born data are attached separately; the Born
charge sum rule is applied with ASR and pre/post sums retained. Missing tensors
in auto mode are not silently omitted. Smearing alone is not used to infer
metallicity; explicitly choose none in preparation when NAC is not applicable. Preparation with
`dielectric="none"` omits NAC. On import, `nac="none"` explicitly disables it
without rerunning QE, and is recorded in the report. Explicit tensor input can
also attach NAC without changing retained outputs. Gamma uses TO conditions, so directional LO shifts
are not compared to a bare QE Gamma reference. The NAC treatment is for 3D
periodic cells; polar 2D systems and physical real-material validity need
separate assessment. NAC-aware commensurate dynamical matrices are transformed
back to real FC for the thermal model. Imaginary-frequency noise tolerance is
1e-4 THz; model construction also checks rigid-translation zero modes.

A custom `reference` adapter may supply fractional `qpoints`,
`frequencies_thz`, and `basis="bare-TO"`; `nac` supplies `born`/`dielectric`.
Caller tables are labelled separately from ASE-parsed PH output. Agreement
checks numerical consistency, not physical q/cutoff convergence. Real Si QE all-q checks are recorded. Real polar-material NAC and full SDM reference equivalence remain separate; neither is a prerequisite for using already-generated structures.

## Complete workflow and remaining interfaces

The intended workflow is QE relaxation → DFPT → q2r → phonopy → displaced
structures → GS → three impulse directions. QE and SALMON must use the same
NC-UPF bytes and XC. SALMON real-space forces are not the phonon source.

The preparation interface below stages pristine/displaced GS inputs and xyz
impulse requests. The separate explicit runner below executes scalar GS/TDDFT
sequentially; preparation still never starts it.
The experimental special displacement interface below is not a validated ZG.x replacement. Synthetic harmonic
checks are not Si/ZG.x or optical-response validation. Static displaced
structures target thermal averages within harmonic/adiabatic approximations;
lattice energy dissipation, anharmonicity and thermal expansion are not added.

References: [Zacharias and Giustino, PRResearch 2, 013357 (2020)](https://doi.org/10.1103/PhysRevResearch.2.013357),
[phonopy QE interface and NAC](https://phonopy.github.io/phonopy/qe.html).

## Special displacement: experimental local optimization

```python
from salmonpy.thermal_disorder import special_displacement
sdm = special_displacement(model, temperature_k=300, seed=1234,
                           restarts=4, max_sweeps=20)
print(sdm.report["omitted_self_inverse_trace_fraction"])
print(sdm.report["sample_to_b_tensor_relative_error"])
```

Use a 4×4×4 or larger supercell for initial SDM checks. Equation (2) of
Zacharias–Giustino uses one member of each non-self-inverse q pair (set B),
and omits q=−q+G (set A). A 2×2×2 primitive-cell mesh has no B pairs: the
interface rejects it and directs you to `harmonic_sample`. The 16-atom Si
smoke test therefore uses a harmonic sample, not a zero SDM displacement.
For other small/elongated cells, having B pairs alone does not establish accuracy.

The report gives B-only analytical and actual displacement tensors, the full
harmonic tensor and the omitted A trace fraction. Compare them before adopting
a structure. No rescaling hides the omitted variance. Classical T=0 produces
zero displacements; quantum T=0 retains zero-point motion.

Fortran converts phonopy's atomic phase to the periodic eigenvector convention,
fixes phases and aligns only degenerate subspaces by Procrustes SVD along a
lexicographic q order. Distinct frequencies are never mixed by that rotation;
branches remain frequency-sorted, without crossing tracking. The reported
frequency tolerance bounds what is treated as degenerate. Sign optimization
uses seeded local coordinate descent and multiple restarts, with a denominator
floor in Eq. (54); it is a regularized objective, not a global-minimum guarantee
or the exact cyclic-table initialization of ZG.x. Inspect initial/final objectives,
clamped components, seed and gauge diagnostics in `report`. Reproduction needs
the same dependencies, model and library. The model owns its phonopy inputs;
changing the caller's force constants does not change an existing model.
Supercell-only isotope changes require `harmonic_sample` instead.

Synthetic checks cover phase/degenerate gauge, independent objectives and small-cell rejection. Real Si4³ covariance diagnostics and externally generated ZG.x snapshot import are also recorded. Full SDM reference gauge/sign/objective equivalence and converged optical spectra remain unverified.

When comparing displacement variances across programs, distinguish their acoustic-sum-rule treatments. In the recorded Si case, ZG simple and crystal differ, while crystal agrees with the phonopy-side thermal diagonal within reference print precision. This does not establish equal snapshots or SDM phase/sign conventions. Do not attribute a thermal-preprocessing difference to sign-search error.


For external ZG.x validation, check the log for actual sign-search execution rather than relying on requested flags. QE7.6 disables sign optimization with `T_array`, so thermal-moment/import checks and optimization checks are separate. A successful single-temperature search does not establish equivalence across different phase conventions or objectives.

The paired-q displacement sum uses the real-part form of Eq. (2) in [Zacharias and Giustino](https://arxiv.org/pdf/1912.10929). Matching thermal moments alone does not fix eigenvector phases or determine the coordinates of an individual snapshot. Compare these conventions before expecting identical structures from another program.

Before adopting a displaced structure, compare per-atom mean-square displacements and the full tensor, including `xy`, `xz` and `yz`, with the thermal target. A search threshold is not an error bound for each component or for optical spectra. Choose sample count and supercell size from convergence of the intended observable.

Near-zero thermal components can receive large weights in the objective. Set `denominator_floor` explicitly when studying this sensitivity (default `1e-8`), and do not rank objective values obtained with different floors. A value of `1` weights all components on the same scale. It improved the recorded Si tensor residuals, but is not a universal recommendation. Keep the retained-q residual separate from the variance omitted with self-inverse q points.

Supercell dependence of displacement statistics and q-mesh convergence of the source DFPT force constants are separate checks. Interpolating the same force constants into a larger supercell adds no missing DFPT information. Before starting electronic calculations, structure generation alone can reveal cell dependence of omitted-mode contributions and displacement tensors.

## Prepare pristine/displaced optical inputs only

```sh
python -m salmonpy.examples.thermal_response --write-input thermal.json
# Edit all paths, checksums, sampling and numerical settings.
python -m salmonpy.examples.thermal_response thermal.json NEW_INPUT_DIRECTORY
```

The example reads completed QE results, checks every commensurate q frequency,
samples structures and calls `prepare_disordered_response`. It runs no QE,
SCF or TDDFT and submits no job. Relative paths refer to the JSON location.
The template illustrates the 16-atom harmonic route; its values are not certified
production settings. For SDM select `method="sdm"` with a sufficiently large
QE supercell and inspect the variance diagnostics above. Adapt states/grid/k mesh
to that cell. Choose/converge impulse size, duration and dt for the observable.

To control SDM through JSON, set each named sample's `method` to `"sdm"` and place the search settings in `parameters`. Replace the corresponding section, for example; these numbers illustrate the interface and are not adopted physical-accuracy settings.

```json
"sampling": {
  "sdm-300K": {
    "method": "sdm",
    "parameters": {
      "temperature_k": 300,
      "quantum": true,
      "seed": 1234,
      "restarts": 4,
      "max_sweeps": 20,
      "denominator_floor": 1e-8,
      "degeneracy_tolerance_thz": 1e-10
    }
  }
}
```

Use different sample names to prepare several search conditions in one JSON file. Missing required arguments, misspelled names and wrong-method keywords produce input errors before the phonon model is loaded. Numerical-value validation remains with the selected calculation API.
Each prepared structure's `conditions.json` contains `displacement_report`. Locate it through the `conditions` entry in `record.items` returned by `verify_disordered_response`; inspect `sample_to_b_tensor_relative_error`, `omitted_self_inverse_trace_fraction` and the displacement tensors. Reviewing diagnostics does not start GS automatically; execution is a separate explicit operation.

Python callers provide a `PhononModel`, a mapping of named `Displacement`
objects, `material_id`, `Pseudopotential` objects, explicit `dft_settings`,
`SCFSettings`, `dt_au`, `response_steps` and positive `impulse_A_over_c`.
The model provenance must contain phonon `xc` and
`pseudopotentials[symbol].sha256`. QE-checked imports already retain these.
External phonopy users must record them explicitly; this declaration is not
an authenticated physical provenance certificate. The preparer checks identical
NC-UPF bytes, scalar relativity, XC and displaced cell/species/order/masses.
Initial support is PZ/Libxc-PZ and Libxc-PBE. PBEsol and hybrid mismatches are
rejected rather than silently substituting another functional.

Each batch item contains one `gs/gs.inp` and pinned potential files, followed
by three response requests. Every direction starts independently from the same
structure's GS, with A/c initially zero and a constant endpoint value along the
chosen axis thereafter. The integrated electric impulse is minus that A/c
jump. This is a velocity-gauge convention, not a finite pulse or molecular
length-gauge mode. Reuse each GS for the three directions; do not carry an
excited state from x into y or z.

`verify_disordered_response(directory, manifest_sha256=...)` checks integrity
and request conventions without launching anything. Keep the returned manifest
hash separately before transfer. This is an existing `structure-batch/1`, so
`run_structure_batch` remains available for custom runners; the separate explicit
runner below supplies the built-in scalar GS/xyz path. No physical cost or
convergence status is inferred from preparation. Unconverged GS should retain diagnostics for
review before response calculations. For exact reproducibility, the prepared
GS input is authoritative; the extxyz structure is an inspection copy with the
writer's coordinate formatting, not an input to regenerate a byte-identical GS.

### Supply external snapshots through JSON

Use the following entry inside `sampling`. Multiple imported snapshots and harmonic samples can share one configuration.

```json
"snapshot-001": {
  "method": "external",
  "parameters": {
    "path": "snapshots/T300.extxyz",
    "sha256": "REPLACE_WITH_SNAPSHOT_SHA256",
    "source": {
      "program": "EXTERNAL_PHONON_PROGRAM",
      "version": "REPLACE_WITH_VERSION",
      "inputs_sha256": "REPLACE_WITH_GENERATING_INPUT_SHA256",
      "temperature_k": 300
    }
  }
}
```

`path` identifies a structure file readable by ASE. Relative paths refer to the JSON location; `sha256` pins the actual structure bytes. `source` records the generating program and `inputs_sha256` pins its generating inputs, distinct from the structure hash. Optional metadata such as temperature should reproduce the source conditions.

Missing files, mismatched hashes, unknown methods and missing required fields are rejected before publishing the input bundle. The existing `import_displaced_structure` checks cell/species order/periodic boundaries and computes displacement products in Fortran. Preserving source metadata does not certify the thermal distribution or temperature.


## Explicitly run GS and the three responses

Preparation remains separate. Only in the chosen compute environment:

```sh
python -m salmonpy.examples.thermal_response_run --write-input run.json
# Edit the prepared input path, saved manifest hash, audited executable/hash,
# thread budget and timeouts; this export itself starts nothing.
python -m salmonpy.examples.thermal_response_run run.json NEW_RESULT_DIRECTORY
```

The Python API is `run_disordered_response(inputs, outputs, executable=...,
threads=..., scf_timeout=..., response_timeout=..., existing_gs=...,
item_ids=..., manifest_sha256=...)`. Select an already built/audited
`SalmonExecutable`; this function does not build, download or choose one.
The hash checks unchanged bytes, not proof of a new executable's build audit.
The driver is sequential: one scalar DFT process at a time with the requested
threads, then one response worker at a time. It does not launch MPI groups or
provide a host-MPI workflow. Do not call it inside an MPI rank or on a management
node intended only for preparation.

Each structure runs one SCF, retains its GS restart, and reuses it for x/y/z.
`existing_gs={"pristine": "path/to/saved-GS"}` skips SCF for that item; others
still compute their own GS. The saved GS must match the physical model, pseudopotentials and executable
and retain restart data; SCF mixing/stopping settings may differ. Distinct structures are never assigned
the same excited state. Execution reconstructs full-precision DFT settings
stored in JSON and checks that they reproduce the prepared input bytes;
it does not use rounded extxyz coordinates to regenerate GS input.

An unconverged SCF retains GS data, residual history and available figures, and
marks that item's outcome `interrupted` for review before any response starts.
Other independent items may continue; nothing retries or reduces mixing behind
the user's back. A failed direction also retains partial outputs and fails that
item. Inspect `batch-results.json` and its per-item research records, not just
whether the process exited; the example exits2 if any selected item failed or
needs review. x/y/z archives, GS diagnostics and recorded costs/conditions remain
under the new result directory. Aggregate spectra/thermal averaging and choosing
physical convergence thresholds are separate analysis operations.

Mock tests cover sequencing/ownership; real pristine/harmonic 16-atom Si also completed converged GS and 128-step xyz responses through saved analysis. This is a connection check, not a converged physical spectrum or large-scale cost calibration.

### Separate GS and direction jobs

Set `stage="gs"` to compute/review the selected GS only. No TDDFT initial
condition or response state is opened. The per-item result records
`ground_state_directory`; retain that GS for subsequent jobs.

Set `stage="response"`, provide `existing_gs` for every selected item, and
choose e.g. `response_axes=["y"]`. No SCF is launched by this stage. Missing GS
selections, unknown/duplicate directions or an invalid stage are rejected before
creating the output directory. Distinct x/y/z jobs can read the same immutable
GS but must use distinct new result directories. They are not submitted or
executed concurrently by this sequential driver.

`stage="all"` (default) computes/reuses GS and runs the requested directions.
The separate execution JSON exposes `stage` and `response_axes`; preparation
continues to describe all three independent directions. An unselected direction
is absent, not a zero response. Inspect recorded `thermal_execution.stage` and
`thermal_execution.responses` before constructing an optical tensor.

## Collect jobs and inspect the dielectric tensor

```sh
python -m salmonpy.examples.thermal_response_collect --write-input collect.json
# Set the prepared-input path/pinned hash and the saved result directories.
python -m salmonpy.examples.thermal_response_collect collect.json NEW_COLLECTION
```

This only reads completed results and copies time, A/c and charge-current
histories into one output archive. It starts no electronic calculation. A run
may contain x only, for example. Available axes are explicit; missing axes are
not zero-filled. Duplicate axes are rejected, so choose one source per direction.
Sources must refer to the same prepared batch, requested material/conditions,
time grid and, for each structure, the same GS manifest. Mismatched units,
prescribed impulses, corrupt files and incompatible sources are rejected before
publishing the collection. Research/response/GS/input manifest hashes are recorded;
they are not authentication or physical validation. The copied arrays can be
analyzed after source locations become unavailable; optional source links remain
provenance references, not a requirement to rehash all old wavefunctions.

```python
from salmonpy.disordered_response import thermal_dielectric
result = thermal_dielectric("NEW_COLLECTION", "pristine", field_kind="total",
                            subtract_initial_current=False, window="none")
```

The item ID selects a structure, not just its material ID. Three independent
directions are required for this tensor entry point. Background current is retained by default in both raw data and analysis.
Only set subtract_initial_current=True when deliberately choosing subtraction;
this is not a routine preprocessing step.
The caller must identify the drive as total macroscopic E, not an incident or
external field in a self-consistent longitudinal calculation. The current scalar
transverse driver supplies prescribed A/c; this is not a general field-kind
inference for arbitrary data.

The existing Fortran backward difference gives E on time[1:]; current uses the
same endpoint indices. The existing compiled FFT and Fortran tensor conversion
then return epsilon[frequency,current-axis,field-axis]. This discrete finite-time
pairing is not a continuum-time accuracy certificate. Check dt and duration.
Use the returned valid mask: DC and insufficient/rank-deficient drives are not
finite dielectric values. Hann suppresses an impulse at the first sample;
window="none" is the starting choice here, not a spectral-convergence guarantee.
No time window, damping, long-wavelength correction or thermal average is chosen
silently. Strong-field data still require a linearity check before interpretation
as dielectric response. A displaced-structure spectrum is not automatically a
converged thermal ensemble.

Show the curves, not only numbers. For example, with optional Matplotlib:

```python
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 1, sharex=True)
for i, name in enumerate(("x", "y", "z")):
    mask = result.valid[:, i, i]
    axes[0].plot(result.omega[mask], result.values[mask, i, i].real, label=name)
    axes[1].plot(result.omega[mask], result.values[mask, i, i].imag, label=name)
axes[0].set_ylabel("Re epsilon")
axes[1].set_ylabel("Im epsilon")
axes[1].set_xlabel("Angular frequency (a.u.)")
axes[0].legend()
with open("NEW_SPECTRA.png", "xb") as output:
    fig.savefig(output, format="png", dpi=150)
plt.close(fig)
```

Off-diagonal components use the same axis order and need appropriate k-mesh and
symmetry checks; completing three jobs alone does not establish their accuracy.
Synthetic conductivity tensors, including background current and off-diagonal entries, check the conversion formulas. Short saved Si responses also exercise the analysis connection; they do not establish converged optical spectra.

Per-record convergence status and costs are copied into record_summaries.
Reused-GS costs may appear in several direction records; the collector does not
sum them or invent a total production cost.

## Save a spectrum with its provenance

```python
from salmonpy.disordered_response import save_thermal_dielectric
saved = save_thermal_dielectric(
    collection, "pristine", "NEW_SPECTRUM", field_kind="total")
```

Background current is retained by default. `epsilon` stores complex 3×3 tensors
at valid frequencies only; `omega` gives their angular frequencies in atomic units.
`omega_all`, `valid_frequency` and `frequency_indices` identify excluded frequencies.
Invalid DC or missing directions are not zero dielectric values. Existing output
directories are never overwritten.

Metadata retains analysis settings and the exact collection manifest text/SHA256,
linking material, GS, directional response, convergence and cost records. QE-derived
models also carry exact original plan/run JSON bytes and hashes, and force-constant
identities, for both pristine and displaced structures. External phonopy models are
not assigned fabricated QE provenance. Saved arrays and provenance remain readable
without the original folders; rechecking the original files still requires those
files. Hashes establish correspondence, not authorship or physical convergence.
This is an analysis archive, not a restart checkpoint or thermal ensemble average.

## Batch-job examples for compute nodes

On a login/management node, export execution JSON and SLURM scripts with the
commands below. Export starts neither a calculation nor submission, and refuses
to overwrite existing files.

```sh
python -m salmonpy.examples.qe_phonon_run --write-input qe-run.json
python -m salmonpy.examples.thermal_response_run --write-input gs-run.json
```

```python
from importlib.resources import files
from pathlib import Path
for name in ("qe_phonons", "thermal_response"):
    with Path(name + ".slurm").open("xb") as output:
        output.write(files("salmonpy.examples").joinpath("jobs/" + name + ".slurm").read_bytes())
```

Set the prepared plan path/pinned manifest SHA256 in `qe-run.json`, together
with caller-audited `pw.x`, `ph.x`, `q2r.x` paths and their recorded SHA256 values.
Relative paths are resolved from the JSON location. `launcher` is the complete
site-selected argument prefix. The bundled `["srun", "--ntasks", "2",
"--cpus-per-task", "1"]` is a SLURM example requiring all three programs to
support that MPI launch method. Use `[]` for serial execution or edit the prefix
for your site. `timeout` applies to each QE stage, not the whole allocation.

GS and direction jobs use the same `thermal_response.slurm`, with separate JSON
and new output directories. This particular runner uses one MPI rank per job;
structures/directions can be scheduled independently, but it does not expose
internal electronic MPI parallelism.

| Job | Main JSON settings | Before running |
|---|---|---|
| GS only | `stage="gs"`, e.g. `item_ids=["pristine"]` | Match inputs, potentials and executable |
| x only | `stage="response"`, `response_axes=["x"]`, `existing_gs` | Explicit saved GS for every selected ID |
| y/z | Same GS, `["y"]` / `["z"]` | Separate new output directory for each job |

Read `ground_state_directory` in each GS item's research record and enter it in
`existing_gs` for subsequent jobs. If SCF needs review, inspect its residuals
before deciding to continue. A finished batch job alone does not establish a
usable GS; inspect failed/review-pending outcomes. No subsequent job is submitted
automatically.

Nodes, CPUs, memory and walltime in these scripts are small examples, not resource
estimates. Add your site's partition/account/modules and match JSON `threads` and
`launcher` to the allocation. Pass `SALMONPY_PYTHON`, `RUN_CONFIG`, and `RUN_OUTPUT`
to the batch environment using the site's method; the output directory must be new.

**Only when ready to submit**, follow your site's procedure. For SLURM, submit
the edited `qe_phonons.slurm` with `sbatch`; for GS/response use `NEW_JOB/job.slurm` generated by the checked entry below. Do not
wrap the Python command in `srun` or `mpiexec`; QE's external launch is handled
by JSON `launcher`. For other schedulers, replace the header and run the same
single Python driver on the compute node.

Checks cover shell syntax, nonexecuting input export and argument delivery to
mock commands. Actual site submission and real QE execution have not been tested.

### Inspect before submission and prepare GS/response jobs

```sh
python -m salmonpy.examples.thermal_response_run gs-run.json --check
python -m salmonpy.examples.thermal_response_run gs-run.json --prepare-job NEW_JOB
```

Neither command runs calculations, starts MPI or submits jobs. They inspect the
prepared file inventory/structures, selected executable SHA256 and its compiled
Libxc enabled/disabled branch. If requested Libxc support is absent or unknown,
no submission files are written. A linked Libxc library alone does not establish
that the executable was compiled with Libxc enabled.

NEW_JOB contains execution.json, check.json and job.slurm. CPU threads match the
JSON, but review/edit memory, walltime, queue and environment for the site/scale.
Only afterward submit `sbatch NEW_JOB/job.slurm` yourself. Results go to
NEW_JOB/results. Relative references are resolved at preparation; prepare at paths
shared by management and compute nodes. GS contents, site MPI operation, physical
convergence and sufficient resources are not certified. The raw template is a
reference layout, not evidence that your selected input/runtime was inspected.
Execution-time checking is a backup for changes after inspection, not a substitute
for checking before waiting in a queue.

Fixed-cell QE relaxation reads high-precision fractional coordinates from
its data-file-schema.xml and keeps the original input cell. Rounded stdout cell
vectors are not reused as geometry. A separate retained XML/hash survives SCF
updates. Inspect raw conversion error separately from after_ASR differences,
which include correction of Gamma acoustic modes; widening a tolerance is not
physical convergence evidence.

### Keep audited and written job settings consistent

`thermal_response_run --prepare-job` checks one JSON snapshot read at the start of the operation and writes those settings to `NEW_JOB/execution.json`. Editing the original JSON during the operation does not replace them with uninspected settings. Input, executable and saved-GS paths must be JSON strings. If you later change settings, inspect the changed configuration again before submission.

`check.json` retains the SHA256 of the written `execution.json`. Preparation, inspection and job-file generation on the management node start no calculation or submission. Input/Libxc inspection does not certify site operation, saved-GS compatibility or physical convergence.
