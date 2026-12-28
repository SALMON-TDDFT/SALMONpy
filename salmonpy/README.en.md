# SALMONpy: material response, electronic dynamics and light propagation in Python

[Thin-film tutorial](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a11/tutorials/thin-film/README.en.md) · [Release notes](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a11/RELEASE_NOTES.md)

[Install the wheel and Si ZIP on Linux, Windows or macOS](WHEEL.en.md)

[日本語](README.md)

Already using SALMONpy? Go directly to [adding a feature to an existing calculation](examples/README.en.md#add-to-existing).

Use material response, electronic dynamics and light propagation independently
or through the documented coupling interfaces. Input preparation and analysis
can also be used on their own.
This is a development release and is not yet published on PyPI.

| How to use it | Calculations | Preparation |
|---|---|---|
| Calculate material response from Python | LD, SBE, pulses, geometry and analysis | Install a matching distribution wheel |
| Propagate light on explicit cell coordinates | Serial/spatial-MPI E/H, LD, reciprocal tensors and vacuum PML | Matching wheel; MPI also needs mpi4py; [instructions](FDTD_MATERIALS.en.md#run-an-fdtd-state-on-explicit-cell-coordinates) |
| Run SALMON in a separate process | DFT, TDDFT, FDTD and bands | Also install a compatible SALMON executable |
| Advance a calculation one step at a time from Python | Couple electronic calculations, FDTD and user-written code | Also prepare the shared library and MPI |

Start with the first row. For additional programs, follow the [installation guide](RUNTIME.en.md).
Prefer a matching prebuilt distribution; explicitly build the bundled sources only when needed.
A separate upstream SALMON checkout is not required.

## Build from the v0.1.0a11 source root

For an explicit source build on Ubuntu/Debian, use a fresh Python 3.10+ virtual environment.
The earlier a10 Git install was tested on Ubuntu 24.04 with Python 3.13 and gfortran 13.3.
Run from the extracted a11 source directory. This version retains the corrected Si current reference. This quickstart checks LD/SBE only.

```sh
sudo apt install gfortran libopenblas-dev pkg-config git
python -m pip install .
python -m salmonpy.quickstart
```

Alternatively, use a prebuilt wheel as follows.

## First calculation: two commands

Obtain a distribution wheel matching your OS, CPU and Python version (Python 3.10+).
SALMONpy is not yet on PyPI. Use the actual wheel filename below.
A prebuilt wheel requires no Fortran compiler.

```sh
python -m pip install --only-binary=:all: "PATH_TO_COMPATIBLE_WHEEL.whl"
python -m salmonpy.quickstart
```

`SALMONpy first calculations: PASS` means both calculations finished:
1000 Lorentz–Drude (LD) updates and 500 semiconductor Bloch equation (SBE) updates
for a synthetic two-band model. Each uses one thread. No additional inputs, MPI,
SALMON executable, plotting package or network access during calculation is needed.

The command prints a new output directory containing `summary.json`, both calculation
logs and SBE results. It normally takes seconds; package download/install time varies.
Use `--output NEW_DIRECTORY` to retain results in a chosen location. Existing directories
are never overwritten. These are installation checks, not converged material properties.
If a calculation fails, read its log; do not automatically compile or install other solvers.

Next, choose a task below or inspect the [examples](examples/README.en.md).
For ground-state and electronic calculations, continue with [DFT](DFT.md) and
[compatible calculation programs](RUNTIME.en.md). The [fixed Si starter](SI_INTRO.en.md) requires a matching platform ZIP. Choose the Linux, Windows or Apple Silicon ZIP in the installation guide above. See [explicit pseudopotential downloads](PSEUDOPOTENTIALS.en.md). For diagnosis only:
`python -m salmonpy.doctor --lang en --json`.

JSON inputs, saved reports and command output use UTF-8. When capturing output from Python on Windows, specify the reader encoding too, for example `subprocess.run(..., text=True, encoding="utf-8")`.

## Choose a task

A/c is the scaled vector potential, E is the electric field, and H is the magnetic field intensity.
A saved ground state (GS) is the electronic state prepared before time propagation.

| Task | Python entry | Requirements |
|---|---|---|
| Permittivity and E-driven P/J | `salmonpy.LorentzDrude` | Wheel |
| Crystalline A/c-to-j response with SBE | `salmonpy.sbe` | Wheel; band/transition data for real materials |
| Fields (j→A) coupled to matter: transverse / longitudinal / thin film / 1D propagation | `salmonpy.maxwell` | NumPy and a matter component; [FIELDS.en.md](FIELDS.en.md) |
| Pulses, geometry and analysis | `fields`, `geometry`, `analysis`, `outputs` | NumPy; Matplotlib for plots |
| Ground-state DFT and forces | `salmonpy.dft` | Compatible SALMONpy calculation program and pseudopotentials |
| Crystalline A/c-to-j response with TDDFT | `salmonpy.tddft` | Compatible SALMONpy calculation program and matching GS |
| Electromagnetic propagation | `salmonpy.fdtd` | Compatible SALMONpy calculation program |
| Band calculations and plots | `salmonpy.bands` | Compatible SALMONpy calculation program, ground state, Matplotlib |
| ASE structures, bands, energy/forces | `salmonpy.ase`, `salmonpy.ase_calculator` | Corresponding solver plus optional ASE dependencies |

Start with the [shared Python samples](examples/README.en.md). Optional packages:

```sh
python -m pip install "matplotlib>=3.6"
python -m pip install "ase>=3.26,<4" "f90nml>=1.4,<2"
```

Install only what your task needs. The SALMON **executable is not included** in the wheel; its sources are bundled for explicit builds.
Use its audited executable and recorded SHA256. Do not assume a standard SALMON
release contains the extra worker and state-management interfaces used here.

```sh
python -m salmonpy.doctor --lang en --executable PATH_TO_SALMON --sha256 VALIDATED_SHA256
```

`hash_matches` means file identity only, not compatible capabilities, restart
format or successful execution. Build requirements and historical platform
validation are in [PACKAGING.md](PACKAGING.md).

## Choosing a parallel workflow

The rank and point counts below describe the examples, not package-wide limits. Check the supported MPI layouts of each calculation component.
To combine LD, SBE and TDDFT in light-propagation calculations, start with [the mixed-calculation guide](COUPLED.en.md) and `salmonpy.examples.mpi_mixed_native`. It assembles material IDs, order, thickness and per-electronic-calculation rank settings. Prepare inputs separately and run calculations on compute nodes.

| Goal | Sample launch | Configuration of this sample |
|---|---|---|
| Light propagation through multiple LD materials | Serial Python, `fdtd_mpi_layers` | Existing spatial MPI FDTD; many local LD states per field rank |
| Your own internally parallel A-to-J model | `mpiexec -n 5`, `mpi_response` | Two material groups, each with two ranks and one material/point |
| Two TDDFT responses from a saved GS | `mpiexec -n 3`, `mpi_tddft` | Two one-rank material groups; independent serial worker per point |

See [materials and MPI FDTD](FDTD_MATERIALS.en.md), [response service](DISTRIBUTED.en.md),
and [commands and outputs](examples/README.en.md). The field role in the latter two
supplies prescribed A. For internal-MPI TDDFT and E/H coupling use the separate
[experimental solver coupling](COUPLED.en.md) and `mpi_coupled_tddft` sample
(two field ranks plus two two-rank material groups = six ranks).
Do not nest the batch FDTD launcher inside an MPI job.

## Units, state and supported scope

- Core APIs use atomic units. Frequencies are angular frequencies; do not pass
  eV or fs directly. Crystalline input is **A/c**, with E = −d(A/c)/dt.
- SBE/TDDFT return the electric (charge) current density j. SALMON's electronic matter current J = −j stays internal (`state.matter_current`).
  LD is E-driven and returns physical P and J, not FDTD's auxiliary Q.
- DFT cells have row vectors; SBE lattice vectors are columns. ASE uses Å and eV;
  the bridge performs explicit conversion.
- Models and initial states fix physical settings. Each `new_state` creates
  independent evolution; dt is fixed per state. Each `respond` starts afresh.
- The `salmonpy.dft`, `bands` and process-isolated `tddft` entries use one MPI rank.
  The separate `embedded_tddft` entry supplies internal MPI with the restrictions
  in [COUPLED.en.md](COUPLED.en.md).
- The batch DFT entry supports periodic, fixed-ion, unpolarized PZ, TB-mBJ,
  Libxc-PZ/PBE calculations. TB-mBJ is a model potential: total energy and forces
  are unvalidated diagnostics. Fast HSE uses the separate [GS library](NATIVE_GS.en.md).
- The periodic process-isolated TDDFT entry supports PZ, TB-mBJ and Libxc-PZ/PBE
  with midpoint propagation and a matching GS. Molecular E-driven calculations
  use a separate [fixed-ion PZ entry](ISOLATED_TDDFT.en.md).
- ASE Calculator: PZ/Libxc-PZ/Libxc-PBE with scalar KY/NC-UPF potentials; energy/forces, opt-in wavefunction warm start, no stress.
  Forces are diagnostic outputs, not trusted inputs for optimization or phonons.
  Use a separate method such as QE for relaxed structures and force constants.
- FDTD has a batch entry and a separate restricted E/H update and coupling entry
  in [COUPLED.en.md](COUPLED.en.md). Periodic boundaries are available where documented; do not infer oblique-incidence support.

## Budgets and failures

Before research calculations, decide the purpose, **total allowed memory** and
**total CPU concurrency**. Count all processes, threads and numerical libraries.
Detected hardware is not permission to use all resources. Memory advice is available for documented calculations; it warns rather than enforcing a hard limit. Start small and measure; resource
fit does not imply physical convergence. Large spatial outputs are opt-in.

Use new writable output directories; existing results are not overwritten. A
nonconverged GS pauses the workflow with a warning and residual history for user review.
Inspect `native/stdout.log` and the result manifest before continuing.
Output archives require an indexed arrays.npz and matching array names, shapes,
dtypes and finite values. verify=False skips hashes only, not structural checks.
Opening reads arrays one at a time, so allow memory for the largest array.
An output archive is not a restart checkpoint. Preserve complete GS directories
for reuse and do not edit their hashed solver files. Close TDDFT states with
`with`; send/response timeouts terminate or recover the worker as documented.

## Ask an AI assistant

```sh
python -m salmonpy.manual --lang en "I want to run TDDFT"
python -m salmonpy.doctor --lang en --json
```

The AI catalog finds procedures by task. Select `--lang en` for English guidance.
`sample_files` points to executable examples. The default command lists up to five matches with introductory guidance.
Select a task ID, then use `python -m salmonpy.manual --lang en --task TASK_ID` for its constraints, relevant guide section and section index. Read another section with `--section SECTION_ID` using an ID from that index; section text excludes child sections. Use `--full` only when the complete guide is needed. Search returns compact summaries by default; add `--all-fields` for `task_catalog` and every field, and use `--limit N` for more matches. In Python, call `search` and then `task_details`. Read the selected details before running a calculation. A missing translation is labeled with `translation_available=False` and the source language. Reuse known resource answers.

For source development, see [PACKAGING.md](PACKAGING.md); source-only build/test
commands require a checkout. Restart Python after rebuilding Fortran/C libraries.

Public desktop visualization: [SALMON_VR.en.md](SALMON_VR.en.md).

Choose field dimension from the physical geometry. TDDFT can occupy selected points in 3D FDTD, with LD or other appropriate models elsewhere. Estimate cost from the number of TDDFT points and each electronic calculation, rather than imposing a 1D preference; see [dimension and cost](COUPLED.en.md).

## Use SALMONpy from another Python program

See [public API and errors](API.en.md) and [in-memory snapshots](SNAPSHOTS.en.md).
LD, SBE and the four Python fields support fixed-dt snapshot/restore since 0.1.0a5.
For saving FDTD, TDDFT or MPI calculations to disk and restarting them, follow the [checkpoint guide](CHECKPOINTING.en.md).

Custom A-driven models can use one serial/MPI contract and an explicit conformance checker: [authoring guide](MATERIALS.en.md), `python -m salmonpy.examples.custom_material`.

See [LD.en.md](LD.en.md) for persistent LD state ownership and memory.

Source layout and implementation notes are in the [developer guide](../docs/development/README.md).

[Drive a molecule with nanostructure near fields and calculate structural feedback and radiation](FDTD_MATERIALS.en.md#calculate-a-nanostructure-and-molecule-on-a-locally-refined-grid).

### Optical-science research with an AI assistant

The research Skill guides method selection, saved-GS reuse, convergence checks and analysis.

For staged research, use the [five research workflows](RESEARCH_WORKFLOWS.en.md). The AI proposes numerical conditions before each important stage and waits for human confirmation. Every newly computed GS stops with saved data and residual plots before the user chooses what follows.
Export the instructions matching the installed SALMONpy version into a new directory. This only writes Skill files; it does not launch calculations, access the network, compile or overwrite an existing directory.

```sh
python -m salmonpy.skill export ~/.codex/skills/salmonpy-optics-research
```

After updating SALMONpy, move the existing Skill folder to a backup location, then export again to the same destination. Restore any needed local customizations from the backup.

For Codex, use the location above and invoke `$salmonpy-optics-research` in a new chat.
For Claude Code, export to `~/.claude/skills/salmonpy-optics-research` or the project's `.claude/skills/salmonpy-optics-research`, and invoke `/salmonpy-optics-research`.
For other assistants, check the product's installation and invocation instructions.
The Skill does not install SALMONpy or its calculation programs.

For example:

> $salmonpy-optics-research Compare currents for different pulses using my saved
> Si ground state. The budget is 4 GiB and 4 cores. First check whether the
> existing data can be reused.

On a management node, add: “Prepare inputs and the job script only; do not launch
the calculation.” Supply existing configuration and GS locations when known to
avoid repeating setup questions or calculations.

For external electronic programs, see [MDI preparation and Python interfaces](LMC.en.md). The preparation-only example starts no MPI or calculation.

Research that involves calculations goes through a research folder, created once per study. Creating it only writes files.

```sh
python -m salmonpy.research prepare NEW_RESEARCH_DIR --task research_optical_fdtd_workflow --purpose "RESEARCH QUESTION" --lang en
```

Choose `--task` from the five research Workflows (`research_gs_workflow`, `research_crystal_workflow`,
`research_optical_fdtd_workflow`, `research_mixed_workflow`, `research_molecular_workflow`).
This places the version-matched Skill, workflow guide, input template, editable
comparison/environment/progress Markdown notes and the research record `research.json`.
Existing destinations are refused. Numbers and relative paths remain unadopted
examples. The molecular input template drives a molecule with saved E/H in one
direction; it is not the full feedback demo. Preparation starts no audits, calculations
or submissions. Proposals, audits, the human's confirmation (`record-chat` with optional host evidence or terminal `accept`) and the
post-SCF stop then follow the folder's `README.md` and the Skill. Preparation is
neither execution approval nor physical acceptance. The former `skill prepare`
subcommand was merged into this command and has been removed.


### Supply research instructions at session start

Before planning research calculations, read the installed version's Skill body.
Without Hooks, read `additionalContext` from:

```sh
echo '{"hook_event_name":"SessionStart"}' | python -m salmonpy.skill hook --full
```

For a Hook-capable host, print project configuration using the intended Python environment:

```sh
python -m salmonpy.skill hook-config --host codex
python -m salmonpy.skill hook-config --host claude
```

Place configuration in the research folder actually opened by the AI (one created by
`research prepare`), not only in a separate worktree. Do not configure it in the SALMONpy
development repository or a source checkout; development sessions follow `AGENTS.md` and
read the body only when needed. If the same host also registers (installs) the Skill as a
product feature, use either the Hook or that registration, not both: the body would be
supplied twice, and different versions would mix conflicting instructions. Record the
received version and SHA256 under "Skill receipt" in the folder's `progress.md` and compare
them with the folder's `skill/SKILL.md`.
Add the corresponding `hooks.SessionStart` entry to project `.codex/hooks.json` (Codex)
or `.claude/settings.local.json` (Claude Code). Preserve existing settings and avoid duplicate registration.
In Codex, review and trust the definition with `/hooks`. Check support in your host version.
Configuration binds the absolute interpreter and package paths; regenerate it after moving or replacing the environment.
Session start, resume and compaction supply Skill text plus package version, SHA256 and reference path.
Claude Code saves a Hook string longer than 10,000 characters to a file and shows only a
leading preview. The Claude Code configuration (`hook`) therefore supplies the Skill core
(the mandatory stops, ending at the `salmonpy-skill-core-end` marker in
SKILL.md) in full within that cap, and tells the AI to read the rest from the receipt's source.
The Codex configuration sets `additionalContextLimit: 0` and runs `hook --full` for the whole body.
If the core exceeds the cap or the marker does not occur exactly once, no partial context is supplied.
This reads instructions only: no calculation, build, download or MPI initialization.
If the host replaces the body with a preview and a tool-results file, the AI must read that
complete file (all chunks if needed), or read the receipt's source directly. Head/tail excerpts
and matching hashes do not establish full reading. The receipt puts this instruction first.
Delivery is not proof of agent compliance or human approval. Propose calculation parameters for human review;
after every new SCF save GS and residual plots, then stop for human judgment.
If Hooks fail or are unsupported, read the body directly without waiting for Skill registration,
then follow the needed references and Workflow.

Specifications: [Codex Hooks](https://learn.chatgpt.com/docs/hooks) and
[Claude Code Hooks](https://code.claude.com/docs/en/hooks).

## Check before running

Choose the checks for your case. Use the prepared Si folder and the tutorial path from the source tree. Replace example paths and digests. The MPI example describes a separate local driver. Si and film run serially.

```sh
python -m salmonpy.check si intro --memory-budget-gib 4 --threads 1
python -m salmonpy.check runtime intro/runtime --required dft tddft --namelist intro/gs.inp
python -m salmonpy.check film intro/runtime tutorials/thin-film/film.json
python -m salmonpy.check materials materials.json
python -m salmonpy.check bundle prepared --manifest-sha256 TRUSTED_SHA256
python -m salmonpy.check job driver.py --inputs input.json
python -m salmonpy.check mpi 4 --cores 8 --threads 2 --blas 1 --cmd python driver.py
python -m salmonpy.check checkpoint saved --manifest-sha256 TRUSTED_SHA256 --resume plan.json
```

```python
from salmonpy.check import diagnose
report = diagnose("si", directory="intro", threads=1, memory_budget_gib=4)
print(report["decision"], report["errors"], report["warnings"])
```

Read the JSON decision. On `reject` (exit 1), correct the reported error using `hint` and check again. Review `warn` messages even on exit 0. An `allow` covers only the selected checks. Neither approval nor execution is implied. Invalid CLI syntax exits 2. The array sizes are partial estimates. Peak memory and physical convergence remain unknown.

The job check reads source statically. MPI checks the local CPU plan and optional Python command, without launching MPI. Runtime checks the installed manifest and optionally XC. Materials resolves built-in recipes and reports file hashes. To detect changes against a trusted baseline, use bundle with the independent SHA256 of manifest.json. For native-direct/4 use the independent SHA256 of complete.json. Without a plan only disk integrity and metadata are checked. A same-layout plan must independently specify signature, compatibility, identity, step, field_step and stop_step. Live restore checks and research approval still apply.

## Reproduce a run

Batch DFT and FDTD, the three Si examples and the film tutorial write a new `run-input.json` before starting the solver. Python and material JSON use the same resolved DFT namelist. For the film, see each film/vacuum subdirectory for the final namelist. Keep the inputs, pseudopotentials, driver, binaries and results alongside the record. A record alone cannot recreate these files.

The record includes resolved parameters, SALMONpy/Python/NumPy versions, the executable SHA256, identities from the runtime manifest when available, requested MPI and thread settings, and the checks performed. A bare executable can have a null package version. An MPI layout does not certify process placement. Check completion separately in the original result report.

Save a trusted SHA256 of the whole file separately. The command below checks the record only. Omitting the pin issues a warning. Internal checksums use compact sorted UTF-8 JSON and differ from the file digest. Recheck external assets before reuse.

```sh
python -m salmonpy.check record OUTPUT_DIR --sha256 TRUSTED_FILE_SHA256
```

```python
from salmonpy.run_record import read
record = read("OUTPUT_DIR", sha256="TRUSTED_FILE_SHA256")
print(record["resolved_input"], record["parallel"])
```
