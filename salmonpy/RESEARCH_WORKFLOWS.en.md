# Five workflows for optical-science research

The Skill selects a research route; the AI catalog locates current APIs, samples and audits. This guide explains what to propose, where to stop and what evidence lets the user choose the next step. It adds no approval mechanism to calculation APIs.

| Goal | AI task ID | Existing entrypoints |
|---|---|---|
| GS preparation and convergence | `research_gs_workflow` | `dft`, `convergence` |
| Crystal optical response from saved GS | `research_crystal_workflow` | `tddft`, `spectrum` |
| Optical fitting followed by FDTD | `research_optical_fdtd_workflow` | `optical_materials`, `fdtd_materials` |
| LD-dominant mixed electronic calculations | `research_mixed_workflow` | Representative sample 2-A: `mixed_fdtd_sample` |
| Nanostructure near field driving a molecule | `research_molecular_workflow` | Representative sample 2-B: `near_field_molecule_sample` |

<a id="hybrid-selection"></a>

## Choose hybrid exchange before sizing MPI

See [crystal templates for exchange](FAST_HSE_SYMMETRY.en.md).

1. Check which operations preserve the cell, atoms, occupations and spin, then the applied and local fields at every RT step. Record exclusions. Assess k-point reduction and reuse of equivalent real-space rows independently. Pure translations can preserve all k points. Never infer permission to reduce k from the crystal alone.
2. Check the installed GS and RT backends separately. For periodic multi-k systems consider compatible symmetry first, then k ranks, orbital and spatial layouts. For Γ-only and isolated systems check the dedicated route. Confirm representative counts and the actual subgroup size. Exchange column groups can reuse the k ranks.
3. On supported scalar learned Taylor4 routes (except item 6) use `exx_k_algorithm='auto'`. Forcing `pair` or `orbits` conflicts with scalar ACE history. Automatic selection does not supply symmetry operations. Verify the selected method, q count, FFT representatives and column groups in a synthetic initialization log.
4. Attach the actual `inputfile` or `gs.inp` with `propose --file` for static option and layout checks. A source `rt.inp` receives option checks only. The native adapters recheck after overrides. Custom launchers must separately bind the reviewed file to the launch. A static pass does not certify field symmetry, library capabilities, RSH coefficients or physical accuracy.
5. Preview final input with `python -m salmonpy._hybrid_preflight inputfile`. Attach the sibling `sym.dat` when using symmetry. Show both estimates from `checks.snapshot_files[].exchange_estimate` for time per exchange, aggregate payload and peak RSS per rank. The profile uses synthetic Si8 on 16 ranks. Other layouts are extrapolations. Never infer a choice from an unavailable estimate.
6. Honor valid explicit choices. When the slower prediction is at most 1.10 times the faster one, stop on `ask_user`, obtain a choice and re-audit. Use `DFT(exx_k_algorithm=...)` for GS or the final RT namelist. Native `reference` disables reuse, `orbits` requires symmetry and scalar `pair` requires symmetry off. Select `crystal_pair` explicitly for real-space FFT with crystal and Hermitian reuse (CPU scalar HSE06, integer occupations, k-only, factor off or learned Taylor4 RT with K=8 and no pair screening or short-range truncation). It falls back to `orbits` outside cubic isotropic grids, for wrapped k images or when the occupied projector breaks little-group symmetry. Never rewrite input from a recommendation. The default scalar k FFT uses one column group. The 16-rank Si8 estimate uses measured row-only and native crystal_pair timings where available. Check scope and extrapolated before comparing. Other layouts may use the historical three-group fit.

## Common procedure: propose, confirm, execute, review

Choose pseudopotentials, numerical starting points and experimental references for the actual material, structure and observable. Before reusing a sample or literature value, check that the structure, calculation settings and observable match, even for the same material.

For calculations and submissions follow “Research stages go through the harness” and “Mandatory stops” in the Skill (`python -m salmonpy.skill`). Use `python -m salmonpy.research` for each stage.

- Audit before display. `reject` blocks launch. Review `warn` and `not_checked` even on `passed`. Neither `allow` nor a warning grants permission. Require all safety evidence.
- Use the pinned Python and PYTHONPATH through launch. This local check verifies CPU limits and direct mpi4py module paths, not ABI compatibility. Before reservation verify imports on every target rank without running the driver. Use compute nodes only.

`python -m salmonpy.local_mpi -n 2 --cores 2 --check-only -- python -u calculation.py`

For starts, resumes and retries follow `status`. Recheck the reservation, confirmation, inputs, pins and applicable GS adoptions before launch. Only a bound batch job lacking thread metadata may reuse the saved thread digest. Require the same environment and evidence. Reject mismatches and missing required receipts.

- Direct mixed runs use `launch-mixed` once with reviewed `launch_argv`. It records `unknown` before spawn, then `started` and PID. `check-mixed-launch` only checks. Verify non-start before replacing an unbound legacy reservation.
- Scheduler reservations never use direct launch or `record-attempt`. Slurm requires RUNNING, successful queries and a start time without end time plus positive nodes and CPUs in RUNNING accounting. Never refund during query failures.
- Use `ingest-scheduler` for generic jobs. Recheck once only for an incomplete start receipt, then ask the operator. On `reconcile_attempt` stop polling. Never relaunch or release disputed slots.

**Recovery.** Follow the actor in `status.summary.next_actions`. Correct failed audits and re-inspect. For a live mixed step, consider retry only if `salmonpy.errors.failure_info(error)` reports `scope=coupled` and `recovery=retry_step` after collective rollback and cleanup. A single restored electronic state is insufficient. Stop on MPI failure or uncertain state.

At `review_restart` ask the researcher. A fresh start uses `retry` and applicable adopted GS. A checkpoint uses `resume`. For same-layout native-direct/4, use `salmonpy.research.review_checkpoint_resume` with the source request, proposal and manifest SHA256, independent signature, compatibility, identity, accepted electronic and field steps and target stop step. Verify provenance and live backend compatibility separately. Repartition requires its own checks. Neither route grants permission. Recheck confirmation and budget, then reserve once with a new request ID.

For a manual failed or unknown outcome, optionally pass `failure_info(error)["failure_class"]` to `record-attempt --failure-class`. The reported cause is unverified. For each case the latest completed or failed attempt in reservation order guides recovery. Unstarted releases do not count. Reconcile unknown outcomes first. History cannot establish live state preservation or grant execution permission.

For a same-layout mixed resume, copy the review result’s `checkpoint_resume` into a new proposal for the same case. Inspect and confirm again. In `launch_argv[case]["resume"]`, use the verified absolute path for `--direct-resume`, the original capacity for `--steps` and only for an earlier stop add `--direct-save-at` with the target step. Slurm requires `slurm.kind=resume` and a pinned executable accepting these arguments. The generic scheduler only simulates launch. Reservation and handoff recheck the checkpoint. Stop on mismatch and keep the source immutable throughout execution.

Each stage proposal states concretely:

- **Question and comparison:** observable, reference/control, varied and fixed conditions.
- **Parameters:** actual values, units, trial ranges, rationale and changes from known conditions. Keep unknowns explicit rather than executing invented choices.
- **Execution and cost:** input files, number of calculations, MPI/thread allocation, memory/time estimates and their basis. Separate measured, estimated and unknown cost.
- **Saved evidence:** outputs, comparison figures, error definitions, checkpoints and where this stage stops.

For the post-SCF report, `gs.write_scf_report('NEW_REVIEW_DIRECTORY')`, for example, writes the residual-history figure and CSV without repeating SCF. If plotting dependencies are missing, show the saved CSV and missing capability; do not claim a numeric table is a figure.

After execution, show actual plots, comparison conditions, errors, scope and cost, not numbers alone. The AI offers findings and next options; the user owns physical acceptance.

**Caution:** do not propose or use TB-mBJ for isolated atoms or molecules, with either automatic or fixed coefficients. Periodic support does not extend to isolated systems.

## Compare accuracy and computational cost

Compare an accuracy-oriented reference with a lower-cost candidate where relevant;
do not silently replace the requested physics. For each option state accuracy benefits
and risks, time/memory/communication/I/O benefits and costs, applicability, the
comparison figure needed, and whether the cost is measured, estimated or unknown.
If an option is unavailable or changes the question, explain why instead of inventing
a shortcut. Reuse accepted evidence; do not run every alternative just to fill a table.

| Route | Accuracy/cost alternatives to propose, with their limitations |
| --- | --- |
| GS and convergence | Reuse a compatible saved GS; screen a large supercell with a corresponding small crystal. More grid/k points can reduce discretization error but increase time and memory; small-cell results do not certify defects, vacuum or the final supercell. Symmetry reduction requires runtime support and compatibility with structure, spin and requested response components. |
| Crystal response and spectra | Compare electronic dt, k sampling and propagation length separately. A short pilot tests stability, not spectral linewidth/resolution or weak long-time signals; windows can reduce leakage but broaden peaks. Fewer empty states or changed XC/SOC can change the physics. Do not remove background current to improve agreement. |
| Optical fit and FDTD | Compare saved candidates, model families and pole counts over the intended band; fewer poles can reduce work but lose resonances or transparency. Check background permittivity, dt and actual CP allocation, not fit RMS alone. Compare all-fine and region-specific meshes; TMM is a possible control for compatible planar layers, not a replacement for arbitrary 3D near fields. |
| Mixed models | Compare placement/density of expensive electronic points and reuse of independent states from shared models, only where supported. LD/SBE substitution, fewer points or reduced dimensionality can miss nonlinearity, spatial variation or geometry. More MPI groups can increase concurrency while increasing simultaneous-state memory and communication; more ranks do not guarantee faster runs. |
| Molecular near fields | Compare one-way driving, separate radiation and supported feedback against the actual observable. One-way driving saves work but misses back-action; stronger feedback is not automatically needed for every question. Coarser field grids, smaller refined regions or lower spatial expansion order can miss gradients; interpolation cannot recover unresolved scales. Keep coverage and work/self-field checks. |
| Outputs and execution | Reuse compatible GS, checkpoints, illumination and approved results rather than replaying. Sparse observations/density frames save I/O but can alias or lose the requested dynamics; checkpoint frequency trades storage/time against recoverable work. Parallel layouts and performance mode have route-specific capacity/diagnostic costs: preserve required observations and explain lost checks before choosing. |

Present only relevant alternatives, their proposed parameters and uncertainties,
then let the human choose the accuracy/cost balance. A cost comparison is neither
permission to run new cases nor a physical acceptance test.

## Prepare a research folder

Create one research folder per study in a new directory. This only writes files.

```sh
python -m salmonpy.research prepare NEW_RESEARCH_DIR --task research_optical_fdtd_workflow --purpose "RESEARCH QUESTION" --lang en
```

Choose `--task` from the task IDs in the table above. This places the version-matched Skill, this workflow guide (`workflow.md`), an input template (`inputs/`) and editable Markdown notes; existing destinations are refused. Reuse the existing research folder for the same study. Preparation starts no audits, calculations or submissions. Template numbers and relative paths remain unadopted examples. The molecular template drives a molecule with saved E/H in one direction; it is not the full feedback demo.

## 1. GS preparation and convergence

Saved GS chat declarations use gs-chat-display and gs-record-chat separately from RUN.

**Start:** Check material, observable, structure and budget. For one material, call `info, archive = backend.run_archive(comm, model, path, scf=scf)` on every dedicated rank. Only root prints and receives the GS/2 archive.

**Optional direct minimization.** Pass the [eight-atom Si JSON preset](examples/inputs/dft_si_direct_cg.json) to `salmonpy.examples.dft_si` with `--input`. Use a fresh periodic PZ calculation with every band doubly occupied on one CPU MPI rank. Leave mixing options unset and review `orbital_rms` (Ha) and total energy.

Adapt an existing input first. Use `describe_gs_input` to report changes in geometry, potential hashes, grid, SCF and MPI layout. Example: the Si8 HSE06 sample `runtime/sources/solver/samples/hse_native/gs.inp` in the checkout pairs `../Si_rps.dat` with the bundled `exercise_04_bulkSi_gs/Si_rps.dat` and uses `nscf_init_no_diagonal=0`; keep sample-specific settings only after checking that they apply. For Γ, review k sampling and decomposition separately.

1. Search [SALMON-inputs](https://github.com/SALMON-TDDFT/SALMON-inputs/tree/master/inputfiles), [structure preparation](STRUCTURE.en.md), `material_sources` and `pseudopotentials` for same/similar-material conditions and provenance. Obtain ASE/pymatgen/Materials Project structures and potentials with the relevant access/download permission. Do not assume compute-node internet access.
2. **Before GS:** propose phase/cell/positions, boundaries, XC, potentials, SOC/spin/temperature, electron/state counts, spacing and resulting grid counts, k sampling, mixing/convergence/iteration limits, parallel layout and saved data. Do not rely on SALMON forces for geometry optimization or phonon generation; obtain any necessary relaxation from a separately validated method.
3. Show input audits and a structure figure, wait for confirmation and run **GS only**. Save and stop with residual plots. If residuals oscillate, propose mixing changes and wait again before continuing.
4. **Before convergence trials:** use the existing [convergence application](CONVERGENCE.en.md) to plan grid, electronic-dt and k tests. For sampled periodic-crystal directions, retain even meshes and SALMON's standard shift. Consider roughly one third of the potential radius as a spacing starting point; propose grid-count increments of two. Explain whether a small corresponding crystal can screen a large supercell; that does not certify the supercell's convergence.
5. Separate planning from execution. Each new grid/k GS also stops for review. Do not use a combined GS→TDDFT evaluator to bypass that stop. Propose the response-test scope/cost using reviewed GS before execution. Explain direction, purpose and cost of a detailed k scan; the user chooses whether resources justify it.


Use the grid → electronic timestep → k-sampling sequence. At the k stage, fix the chosen spatial grid and timestep, use the corresponding GS for each mesh, and keep excitation, propagation duration, analysis time window and spectral processing identical when overlaying the full current traces and spectra.

The human adopts Nk from the whole current traces/spectra and research objective. Especially beyond coarse screening, do not let a scalar error alone decide sufficiency. Compare supported components, frequency range, peaks, linewidths and weak structure; a real-space grid rule does not determine Nk. Propose the scope and cost before additional trials.

**Judgment figures:** structure/cell; residual and available energy iteration histories; current and difference curves; electron-number conservation; observable versus spacing/dt/k; cost. Distinguish numerical breakdown from physical nonconvergence.

**Discovery and samples:** `dft`, `convergence`, `runtime_job_validation`. `python -m salmonpy.examples.dft_si --write-input NEW_GS.json` and `python -m salmonpy.examples.convergence_plan --write-input NEW_SCAN.json` only export inputs. Read each example's `--help` and guide for actual execution arguments. The example name is the actual command. Select settings for the target system and research objective before using the exported input.

**Finish:** retain GS/conditions, convergence evidence and the user's decision. Do not automatically enter optical response.

## 2. Crystal optical response from saved GS

After session.run(restart=...), before RT, call salmonpy.examples.gs_restore_review.review_restore on all owners with the verified manifest info and justified energy_atol_ha and residual_atol. Keep model and SHA256 checks exact. Record rank observations, differences, limits and manifest digest. Stop together if ok is false. Do not continue SCF.

**Start:** reuse compatible saved GS that the user has chosen to use. A new waveform alone does not require GS recomputation. If a new GS is needed, return to workflow 1 and its post-SCF review. Starting from ASE also uses the [separated ASE procedure](ASE.en.md); do not bypass review with a combined GS/response helper.

1. Use `saved_gs_selection`, `tddft` and [initial states](INITIAL_STATES.en.md) to check material/XC/potentials/cell/grid/k compatibility with the chosen route.
2. **Before propagation:** propose the A/c waveform, intensity/amplitude and units, frequency, polarization/direction/phase, pulse length, electronic dt, total duration, observation stride, saved quantities and resources. State controls, electron-number and J·E-work diagnostics, and spectral-resolution needs. Do not subtract background current by default.
3. Show applicable audits, A/E waveforms and the output/comparison plan. Wait for confirmation, then run only the listed cases. Each waveform starts from an independent state of the same GS, without shared excitation history.
4. **Before analysis:** propose the time range, window, normalization/sign convention and optional corrections. If those exact analysis conditions were already confirmed, produce their figures without asking again.

**Judgment figures:** A/E/current; electron-number change; absorbed work; spectra and differences; comparisons under changed windows/durations/numerical conditions. Explain which tensor components the mesh/symmetry can support.

**Discovery and sample:** `tddft`, `spectrum`, `optical_trajectories`, `convergence`; `python -m salmonpy.examples.tddft_response --write-input NEW_RESPONSE.json`. That example runs several amplitudes: present the full list/count first rather than silently accepting all defaults.

**Finish:** show evidence; propose additional intensities, longer propagation or changed conditions as a subsequent stage.

## 3. Optical fitting followed by FDTD

To start with stored coefficients, use the [catalog-to-FDTD guide](OPTICAL_DATA.en.md#catalog-models-fdtd) and check the material ID, sample, polarization and pulse band.

**Start:** establish material, spectral band, importance of transparency, directional response, geometry and purpose. Preserve source conditions, attribution and redistribution terms.

1. Inspect `optical_materials`, `ld_fit` and [optical data](OPTICAL_DATA.en.md). Reading stored data/candidates is different from executing a fit.
2. **Before fitting:** use `plan_optical_fit` / `optical_fit_selection` to propose families. Review the actual material, cases, Drude choices, initial values and budgets, not just suggested_families. A plan change does not rewrite cases. Then propose band, units, scalar/tensor axes, model/order, background, weights/floors/constraints, initial values, starts, cost and output. Wait for confirmation. Also propose whether to use LD, a stored CP candidate or an FDTD approximation of a TL/CL reference. For stored CP candidates, inspect the list and select by explicit name with `material.cp_model(name)`. TL/CL references and FDTD approximations are distinct stages.
3. Show Re/Im versus data, transparent-region enlargement, band/UV residuals, time response, any added absorption and cost. **The user selects the candidate.** Neither global RMS nor optimizer termination automatically approves it.
4. **Before FDTD:** Compare all-fine and region-specific mesh candidates before extrapolating runtime; follow [coordinate-grid planning](FDTD_MATERIALS.en.md#run-an-fdtd-state-on-explicit-cell-coordinates). Include material/interfaces, vacuum, transitions and PML, cell counts, minimum-width dt and CP capacity. propose geometry/thickness, materials/axes, spacing/refined region, source/polarization, optical dt/duration, PML/periodic boundaries, detectors/outputs and parallel layout. Define vacuum/analytic/grid controls. Show geometry/mesh, waveform and audit results, then wait for confirmation.

**Incident field.** Check both faces of each transverse axis. With lateral PML/PEC or unknown illumination, verify the local waveform before coupling. Periodicity alone does not certify unit gain. For incident normalization remove matter and induced currents only. Keep the source, grid, boundaries, PML, time step, probe, sampling and window fixed. Compare amplitude, phase and spatial uniformity across the target. Use the measured peak max|ê·E_vac(t)| for linear polarization or the matched complex spectrum within the excited band. Record the trace, units, nominal scale and ratio. Repeat after changes. A source-off self field or structure-only background cannot supply this reference.
Include the background ε∞ in cost estimates. In coordinate-grid FDTD containing vacuum and a CP material, when an ε∞ < 1 material sets the limiting background, the optical-dt limit is √ε∞ times the vacuum CFL limit on the same grid. For the same duration and relative safety factor, the update count increases by about 1/√ε∞. The original Au candidate with ε∞ = 0.001 gives about 31.6 times as many updates. This is an update-count comparison, not a wall-time guarantee. Present pole-count/domain/parallel costs and the fit error of a separate ε∞ ≥ 1 candidate alongside it.

5. Compare R/T, J·E and energy accounting. Specify detection surfaces and full cross-section coverage for scattering/diffraction. Separate model, mesh and finite-time/window errors.

**Samples:** export `band_edge_fit` or `band_edge_rational` with `python -m salmonpy.examples.NAME --write-input NEW.json`. The latter includes an FDTD-validation option: set `parameters.fdtd.enabled=false` before candidate-selection review. Do not launch its combined defaults without approving that stage. After selection, reuse saved coefficients for FDTD rather than refitting unnecessarily. For preparation/execution separation see `coordinate_fdtd_state` and `fdtd_local_materials --help`.

**Finish:** retain candidate provenance/selection rationale, optical comparison figures, conditions and restart instructions.

## 4. LD-dominant mixed electronic calculations

Before launch, record the interface and crystal point separately. Check both E edges per axis for every point, including across MPI boundaries. Repeat after mesh changes. See [interface coordinates and edge checks](FDTD_MATERIALS.en.md#crystal-contact).

![TiO₂ ends at −5 bohr. Si at 0 uses the normal edge at −5 and five other edges.](yee-contact-en.png)

**Start:** read [representative sample 2-A](SAMPLE_MIXED_FDTD.en.md) and `mixed_fdtd_sample`. Establish LD regions and selected SBE/TDDFT/user-model points from the research purpose. Each electronic point owns an independent state.

For mixed harness runs, set GS proposal `conditions.material_id` and include every file under `data_for_restart/` as a `restart/<relative name>` artifact in the completion diagnostics before adoption. In the mixed proposal conditions, supply `layout`, an absolute `tddft_catalog` path and a `tddft_gs` map keyed by material ID. Each entry needs `directory` (absolute GS project path), `proposal_id`, `proposal_sha256`, `request_id`, `completion_id` and `manifest_sha256`. Pin the selected-only catalog and every bundle file with `--pin`. Without layers the standard sample uses `si-tddft`. Other custom inputs without layers must list `tddft_ids` (empty for none). Missing evidence blocks launch. Confirm execution separately from adoption.

Keep `launch_argv` at proposal level. Initial, resume and retry commands and per-case stages must share the same inventory. For the standard mixed driver use absolute paths for `--input` (identical snapshot bytes), `--layers` (pinned and equal to the reviewed layout) and `--tddft-materials` (reviewed catalog). For default Si put all four positional arguments before options and use the reviewed absolute BUNDLE path.

For fast HSE06, put `hse-point` in the layers, outside the standard catalog. Record `material_id="hse-point"` and `xc="hse06"` in the GS proposal conditions. Set mixed conditions `tddft_gs["hse-point"]` and absolute `hse_bundle` to the corresponding adoption record and directory. Without `--hse-bundle` the positional BUNDLE must match. For symmetry comparisons independently adopt the full-k GS with `hse_role="reference"` and set `hse_reference_gs` and absolute `hse_reference_bundle`. Pin every file in both bundles. Check physical equivalence separately.

1. **Before placement/execution:** propose material IDs/order/thickness/positions, point-to-model assignments, each saved GS, FDTD grid, electronic/optical dt and ratio, source, boundaries and observations. Do not silently alter the number of 3D TDDFT points.
2. Propose field ranks, each electronic group's internal MPI/threads, simultaneous-state count, memory including restore candidates, pilot/production durations and checkpoint policy. Prefer orbital electronic parallelism first; consider spatial splitting for large domains or additional parallelism. Distinguish this from many LD states owned locally by each field rank.
3. Show geometry/mesh, resource table and audits. Wait for the human's parameter confirmation, then run only a short connection pilot. Any new GS is a separate stage with its own post-SCF stop.
4. Plot per-point A/E/J, differences from independent calculations, energy accounting, state-independence and restart comparisons, and cost. Propose production conditions and wait again before execution.

**Sample:** `python -m salmonpy.examples.mpi_mixed_native --write-input NEW_MIXED.json`. Read [coupling](COUPLED.en.md) for layer/TDDFT JSON and rank assignment. Choose the rank layout and electronic inputs for the target geometry, problem size and available resources. Separate checked contracts from unknown custom-backend capabilities rather than banning custom code.

**Finish:** associate responses, fields, figures and checkpoints with inputs/resources. Changed placement or MPI layout is a new proposal.

### A/c and current observations

For both E/H grids use `mpi_mixed_native --aj-scratch DIR` (optional
`--aj-interval 128`). Choose fresh job-local scratch and a new destination
before audit. All ranks participate. Up to two ranks on rank zero's node split A/c and J.
The interval shrinks to target 65,536 rows per batch (minimum one step).
Attach after direct restore or set `replay_through` to the saved step during replay.
Both CSVs are ordered by absolute
electronic step and point ID, independent of material grouping. For custom drivers

```python
from salmonpy.aj_observations import CoupledObservations

obs = CoupledObservations(coupled, world, scratch, last=stop)
while coupled.step_index < stop:
    coupled.step()
    obs.record()
obs.finish()
```

The observer never projects vectors. J_raw defaults to the reduced backend
output. If a backend projects internally, supply `raw_current(response, point, reduced_J)`
to read a separately retained pre-projection vector. J is the accepted field feedback.
Use a fresh scratch per restart. Publish only after successful MPI exit.

For automatic transfer use a new empty job-specific scratch directory. In the
supervisor, wait for the entire MPI job before calling the following hook.
The supervisor updates `observations-job.json` from `pending` to `success`
only after exit zero and verification of both CSVs. Only `success` allows a
transfer retry to the same destination. Neither `failed` nor `unknown` can be reopened.
The copy is verified in a sibling staging directory. Existing destinations are refused.
A nonzero exit invalidates all pending receipts in the job-specific scratch directory.

```python
from salmonpy.aj_observations import publish_after_job

publish_after_job(scratch, new_destination, proc.wait())
```

```sh
python -m salmonpy.aj_observations "$LOCAL_AJ" "$NEW_DEST"
```

Both files are checked before and after copying for missing, repeated or unordered
steps, finite values, bitwise agreement with the recorded binary64 samples and
file SHA256 in a single pass per file at each check. Publication requires the same
open `observations-job.json` and unchanged success record. Keep the local
originals for retries and verify cloud sync separately.

**Operational responsibility.** The supervisor must report the actual exit code of the corresponding MPI job.
Operators must restrict write access to job scratch and the destination parent to prevent external edits,
deletions and rollbacks. Locks coordinate cooperating processes. A missing receipt can prevent recording
a failure, and an externally restored older receipt can escape detection on retry. If either is suspected,
stop publication and reconcile against independent job records.

### Staged validation of an external electronic solver

Pin the GS-producing and live runtimes (executable, dependencies and ABI evidence) using `external_runtime`, and the native GS files and conditions with `external_gs`. Bind their manifests and SHA256 values in the three external solver JSON documents and verify them with `research_external.verify_records`. Use `gs-record --archive-format external` in the GS-only Harness and stop for human adoption; use a separate mixed Harness proposal for coupling. Use `external_response.bind_external` and `coupling_energy` for common exchange and analysis.

`python -m salmonpy.examples.external_solver_sample --mock-harness NEW_STUDY` creates synthetic inventories, JSONs, a GS review packet, a separate coupling project, A/J observations and a SHA256-bound report. It records the official numerical regression as unexecuted and performs no real GS adoption or calculation.

1. Fix the official release, inputs, reference outputs, comparator/tolerances and executable/library/build SHA256 evidence. Record per-target regression verdicts, SCF, exit status and time-series differences. Investigate the earliest discrepancy; if unresolved, present it for user decision before a separate physical pilot.
2. Review the target GS, residuals, occupations, k points, basis and warnings; reuse the selected saved GS. Under strict zero A/E with feedback disabled, measure physical J0, residual-current maximum/RMS/mean/slope, occupations and applicable energy. Compare positive/half-amplitude/reversed weak drives at matched conditions, including full-time parallel/transverse components and output resolution. A single polarization only establishes that scope.
3. Check adapter A/c, physical charge-current sign/units, xyz, steps/timestamps, physical J0 and failure handling. Distinguish mock and actual observations. For independent prescribed/live equivalence feed the same A, GS and time step without feedback and compare J0 and every accepted endpoint J, max/RMS differences and final process status.
4. For the smallest useful bidirectional pilot, compare vacuum control, accepted A/J and solver output, field-only replay with accepted J, reflection/transmission and the energy budget. Field replay agreement and independent electronic prescribed/live equivalence are separate tests.
5. Record passed, failed, pending and inapplicable stages, fixed input/output, figures and SHA256 in the same notebook. Additional runs, physical convergence, MPI, restart and film extensions need their corresponding proposals and evidence.

### Energy accounting from saved coupled observations

Use a common physical time window and region, physical charge current and the actual collocated field-update samples. Express incident/reflected/transmitted fluence and signed J·E work in Hartree/bohr². Normalize R and T by the same incident fluence for closure; record vacuum-reference transmission separately. If field storage, lateral escape, absorbing-boundary losses or other outgoing terms are unknown, leave the complete field residual unavailable.

Compare electronic ETOT gain with work only when a compatible energy functional and energy definition are established. Scale per-cell energy changes by representative volume / microscopic cell volume / transverse area. TB-mBJ and other potential-only models have inapplicable electronic energy accounting; unknown definitions remain unknown. Continue the field/work diagnostics. In mixed systems report applicable points separately and compare the full electronic total only when every contributing point has compatible energies.

For saved uniform-1D observations use `salmonpy.coupling_energy` (`directional_fluence`, `wave_fluence`, `material_work`, `energy_balance`). Verify clock alignment and representative thickness before calling. Plot the finite-window flux deficit, cumulative work, compatible ETOT gain and differences; record the analysis interval, missing terms, figures, raw inputs and analysis-code SHA256 in the same session notebook. Signed finite-time work includes reversible storage. Any additional propagation or convergence trial is a separate proposal.

## 5. Nanostructure near field driving a molecule

**Start:** read [representative sample 2-B](SAMPLE_NEAR_FIELD_MOLECULE.en.md), `near_field_molecule_sample` and `local_molecular_feedback`. This demo uses source-side tools; do not invent an installed-wheel module. If those files are unavailable, stop at preparation.

1. **Before the field run:** propose structure/material, curvature/gaps, molecule position/orientation, local spacing/refined extent/outer domain, boundaries, source, optical dt/duration, ranks and cost. Do not assume the molecule lies on a grid point. Show geometry, mesh and molecule-placement figures for confirmation.
2. **Before molecular propagation:** propose the selected isolated GS, E/H transfer, electronic/optical dt, fitting center/region/order/residual when spatial fitting is used, observations/density output and resources. Distinguish spatial length-gauge E/H from crystal A/c driving. Every new GS stops with saved data and residual plots.
3. **The human chooses the connection:** distinguish one-way driving, separate radiation and the supported bidirectional return field. Explain return/self-field handling, reference runs and extra cost. Do not silently enable another mode. Run a short pilot with confirmed coupling conditions.
4. **Judgment figures:** E/H over the molecule, fields with/without the molecule, dipole/density change, spatial field error, returned field versus prediction error, electron number, work and restart differences. Far-field spectra and local near fields are different observations. Movies can supplement, not replace, static comparison plots.
5. Vary spacing, refined extent and electronic/optical dt separately according to the approved comparison plan. The user reviews figures before choosing production.

**Sample:** use the 2-B guide's external JSON and stages of `tools/demo_local_molecular_feedback_mpi.py`. Illumination, feedback and radiation are separate execution stages. Do not execute the guide's command block as a batch; run only the confirmed stage. Propose field and inner molecular MPI allocations separately.

**Finish:** retain fields, molecular response, figures, saved state and conditions, explaining unresolved near-field precision and interpretation.
