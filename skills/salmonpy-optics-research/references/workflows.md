# Choose a research route

Search the installed task catalog for the concepts below, then read the returned
task details. These are research decisions, not a version-independent API list.
For ordered stages and human parameter review, start with
[the five research workflows](research-workflows.md). These technical routes do
not authorize automatic downstream execution. Every new GS stops for review.

## Optical data and LD

For spectra or time response, establish frequency/wavelength range, units,
complex-response convention, background dielectric response, and tensor axes.
For experimental fitting, retain source, redistribution rights, uncertainty and
fit range. Inspect residuals and physical constraints; extrapolation is not
validated by a good in-range fit. An isotropic response can use a shared diagonal
component; do not invent off-diagonal data. Check model support before coupling.


For model selection, use optical_fit_selection: its plan-only output lists both proposed families and the actual material/cases, Drude choices, initial values, budgets and windows. Changing plan does not rewrite cases. Confirm the actual case list before --run; alternatives remain allowed.

## Prepare a material before convergence trials

1. Search [SALMON-inputs](https://github.com/SALMON-TDDFT/SALMON-inputs/tree/master/inputfiles)
   first for the same material, then chemically/structurally similar materials.
   Read its input and README; record commit, path, XC, PP, cell, real-space grid,
   k mesh, SCF mixing and time step. Explain why a similar material is relevant.
   Treat values as starting evidence, not transferable convergence guarantees.
   Also consult [SALMON-KNOWLEDGE](https://github.com/SALMON-TDDFT/SALMON-KNOWLEDGE)
   tutorials and troubleshooting. Record the exact commit and entry path, observable, SALMON
   version, PP/XC, machine, comparison plots and maintainer's judgment.
   For example, tutorial 007 records a MoS2 vacuum/grid/k investigation; tutorials 009
   and 012 record linear-response k ladders costing order 1e3 node-hours on
   Fugaku. These are historical resource anchors, not timing predictions for
   this user's hardware or adopted settings for a new calculation. Evidence
   recorded for SALMON v2.3.0 is not a SALMONpy reproduction certificate.
   Do not require Knowledge access for onboarding, copy its settings blindly,
   or replace the installed API instructions with another repository's workflow.
   If nothing applicable exists, plan a GS test from scratch.
2. Obtain the intended structure from Materials Project or a supplied structure
   file, or build it with ASE. ASE is a structure tool, not itself a materials
   database. Verify phase, cell, composition, magnetic/SOC assumptions and units.
   Select matching norm-conserving potentials from PseudoDojo or another
   documented compatible provider, preserving XC, valence/semicore, relativity,
   license, version and SHA256. Download explicitly in the connected preparation
   environment, with required permission/credentials; never during a compute job.
   Do not substitute another material, potential or phase silently.
   Use the installed material_sources task for exact APIs: StructureInput.from_materials_project
   acquires an explicit chosen ID only after authorization (MP_API_KEY in the
   preparation environment, never in chat/JSON). Current mp-api needs Python
   >=3.12 for acquisition; offline compute may remain Python3.10. Local ASE/CIF
   sources do not need the MP client. candidates_for_elements reports every
   element's local candidates/missing entries. prepare_material_sources saves
   source evidence and optionally only explicitly selected PP downloads;
   verify_material_sources checks transferred files, never starts calculation.
   A source bundle is not a complete DFT input or an adopted scientific model.
3. For the default periodic-material convergence procedure, use even Nr_i and
   even Nk_i in every scanned direction, retaining SALMON's native shifted
   k-point generation. Do not insert Gamma or substitute ASE's k-point generator.
   Reduced-dimensional/vacuum directions with a requested single k point need
   an explicit user-approved exception; do not silently turn 1 into 2 or vice versa.
   Existing Gamma-only software examples are not this convergence recipe.
   [SALMON-TS-014](https://github.com/SALMON-TDDFT/SALMON-KNOWLEDGE/blob/916338f03e2c04abdd3f71b0c76db26f0eb59998/troubleshooting/SALMON-TS-014-even-offset-k-mesh-gives-transverse-current-in-fcc.md) reports spurious transverse currents and
   off-diagonal optical components for diamond in an fcc primitive cell using
   native shifted even meshes. The tested kick-axis component remained usable
   with ordinary k convergence; this is not a universal unbiased-response claim.
   Preserve and label all computed components; do not present the affected
   transverse signal as established physical anisotropy or discard it silently.
   If off-diagonal response is needed, show the mesh/cell-symmetry issue and
   propose a suitable comparison to the user; do not silently insert Gamma.
4. Confirm a physical cutoff radius per species; start near min(radius)/3.
   Round each Nr_i upward to an even count. Refine by adding exactly two points
   in each selected direction, reporting actual L_i/Nr_i; do not replace this
   sequence with a multiplicative spacing sweep. Hold small even Nk fixed during
   grid screening, qualify dt per grid, then compare currents. Stop once the
   declared criterion is established; 0.1 angstrom is not a mandatory endpoint.
   For k convergence, first show the user the refinement directions, even-mesh
   candidates, fixed settings, observable, resource estimate and stopping criterion.
   If a compatible runtime, potentials, compute allocation and execution
   authorization are available, proceed with the comparisons rather than
   stopping at advice. If not, prepare the input series and job commands and
   identify the missing environment. Use plan_k_scan for the explicit candidate series and run_current_k_scan
   with a material-specific evaluator; neither supplies GS/RT automatically. A required MPI/grid multiple incompatible with +2
   must be reported; adjust the trial layout explicitly instead of silently
   changing the series.
Use the grid → electronic timestep → k-sampling sequence. At the k stage, fix the chosen spatial grid and timestep, use the corresponding GS for each mesh, and keep excitation, propagation duration, analysis time window and spectral processing identical when overlaying the full current traces and spectra.

   Nk adoption is a research decision, especially after initial screening. Show
   whole current traces and spectra, including the requested components, relevant
   frequency range, peaks/linewidths and weak features under identical analysis
   settings. Do not adopt selected_kmesh or a scalar tolerance as the final Nk.
   Use stop_when_converged=False for an approved finite full-series comparison;
   more meshes require the human to choose the scope and cost.
5. For a large supercell, first screen local grid/PP/time-step conditions in a
   small crystal of the same material when scientifically applicable. Preserve
   phase, chemistry, PP/XC and SOC as appropriate. Report what transfers and
   what remains to check in the target (defects, surfaces, vacuum, magnetism,
   k sampling and the requested observable). Never label a bulk proxy as a
   converged supercell or replace an isolated molecule by an unrelated crystal.

Use `plan_grid_scan(..., refinement='count-increment', multiples=(2,2,2),
refine_axes=(True,True,True))` for this +2 recipe. Selected directions stop
incrementing once their actual spacing reaches `lower_spacing`; unselected
counts stay fixed. The `convergence_plan` example selects this mode through
its external `grid_scan` JSON settings. Inspect the planned counts before
execution. `spacing-ratio` remains a separate multiplicative-width option,
not the +2 recipe. The scan evaluator still supplies material-specific GS/RT;
this is not an automatic end-to-end material calculation.

## Crystal electronic response

Reuse a compatible saved GS for a new TDDFT waveform. Use SBE when the user has
appropriate bands and transition data and accepts that model; it is not an
implicit substitute for TDDFT. Follow the installed A/c driving and charge-current
sign contracts, transverse/longitudinal choice, occupations, SOC and XC support.
Prepare required current, energy, spin or other observations before propagation.
Use a fresh state for each independent waveform.

## FDTD structures

Before cost estimates or longer runs, use `coordinate_fdtd_state` to compare all-fine and region-specific grids, including material interfaces, vacuum/near fields, transitions, PML and source/probe accuracy. Report counts, dt, CP storage and planned accuracy controls; await human confirmation.

Establish geometry, material assignment, illumination, boundaries and detectors.
Resolve curvature, gaps and near-field variation with the documented grid/local
refinement options, not wavelength alone. Confirm material tensor orientation,
interface treatment and PML compatibility for the selected mode. Choose flux
surfaces that capture the intended scattered/diffracted power. Compare grid and
refined-region size separately. Reuse a molecule-free reference when a difference
observable requires it; label the difference by its actual physical meaning.

## Molecules in spatial fields

Specify molecular position and orientation even when not on a field-grid point.
Discover the supported spatial E/H interpolation, expansion or path-integral
route and its fitting region/center. A uniform field is not a validation of a
strongly varying near field. Begin with the user's intended one-way or feedback
calculation; do not silently enable or disable feedback. For feedback, read the
current self-field/Hartree treatment, transferred sources, time-step sequence,
and restart contract before use. Do not assume point-dipole feedback captures all
spatial response or that every historical feedback route is currently supported.

## Mixed materials and MPI

Keep user material IDs throughout setup, observations and restart. Each material
has its own parameters and each point its own evolving state. Establish field
ranks, material groups, inner electronic parallelism and threads without exceeding
the authorized allocation. LD may be local to field ranks; do not require a
separate group per oscillator. Optical and electronic time steps may differ:
follow the documented update and current-exchange scheme, using step numbers.
Check restart compatibility before replacing any live state. For a custom model,
use its declared public driving/response and checkpoint contracts; absence from a
built-in model list does not make it invalid.

## External programs through MDI

Search the installed catalog for `lmc` and read LMC.md/LMC.en.md before connecting
an external executable. The packaged `salmonpy.examples.lmc_connection` writes
editable JSON and a resource/connection proposal only; it never initializes MPI
or starts a solver. Confirm the actual adapted engine and its agreed protocol
provider rather than assuming unmodified Elk/Octopus support or replacing checks
with unconditional acceptance. Propose the calculation and comparison figures,
wait for human confirmation, and end each new GS stage with saved reports and a
residual plot before asking for downstream adoption. MPI/MDI initialization and
site launch remain explicit caller operations. This first A/current route does
not stand in for molecular spatial E/H coupling or guarantee remote rollback.

## Existing results

Read outputs and their units/sample times before proposing a rerun. Choose the
window, duration, transform convention and normalization for the target spectrum.
Distinguish trajectory analysis from another electronic calculation. Preserve
analysis conditions and report missing data rather than manufacturing it.


### Several structures

Search the installed manual for `structure_batch`. Prepare item-specific structures,
material IDs, settings and local assets first; the JSON preparation example does not
run calculations. Explicitly invoke the runner only in the permitted compute environment.
Do not silently choose a scheduler, concurrency or physics settings. Each item returns
a research record with evidence, cost and unknowns. Inspect per-item outcomes rather
than treating a finished batch as scientific success. An unconverged SCF requires
residual review; do not automatically retry it with altered conditions. Rerun selected
failed items into a new output directory, preserving the original records.


For saved GS results, use `GroundStateResult.research_record_data` to collect
recorded settings, energy and SCF evidence without rerunning SCF. Request a new
report directory outside the GS for residual CSV/plots. A batch runner can return
that result object directly. Keep requested and recorded settings distinct; SCF
convergence does not establish grid/Nk convergence. Preserve unknown cost values
and distinguish batch-read/adapter time from original solver time. Never treat
TB-mBJ total energy as a validated energetic observable or infer force capability.


For TDDFT finish results or LD/SBE/FDTD arrays saved with save_arrays, return the
OutputArchive directly from a batch runner, or collect research_record_data.
Retain original current signs, units and sampling times. Archive completion is
not proof of physical-duration completion or convergence. Keep diagnostics as
recorded evidence and generate any new analysis/figures explicitly.


FDTDResult and BandRun also implement research_record_data and can be returned
directly from batch runners. This preserves original observation units/plane-file
references and band energies without new R/T, energy-budget or energy-reference
calculations. Explicitly generate any requested analysis/plots and attach them.


ASE Calculator/ASEBandRun results can also export research_record_data. Export
never triggers a new ASE calculation; use completed owned results and preserve
eV/eV-per-angstrom versus saved Hartree values. Force capability restrictions
remain in force. Editing Atoms alone does not update a completed result; after
a failed next calculation, inspect the failure rather than export stale data.
ASE band references come from the saved JSON files without an energy shift.


To inspect existing batches, use read_structure_batch_results(..., verify=False)
first for metadata listing without ASE/solvers or reading large arrays. Record
hashes and item/material bindings remain checked. Use verify=True when evidence
verification is needed. Original prepared inputs need not be present and are not
verified by this reader. Interpret per-item convergence/review evidence; counts
are not scientific passes. No implicit retry or parameter changes.


For candidate cost projections, use project_resources only with actual reference
measurements and reviewed explicit scaling factors/basis. Match a nonempty caller
profile (machine/model/material/XC/runtime as relevant) and ranks/threads; do not
invent grid/k scaling or speedup. Single-rank RSS is not aggregate peak memory.
Keep unknowns and predictions separate from measured cost records. Budgets warn,
never stop simulations or certify feasibility. The external JSON template starts
with unknown values and does not run a simulation.

For saved measured costs, use `salmonpy.memory.resource_reference_from_record`
or the resource-projection example's explicit `reference_record` option. Keep
unknown aggregate memory unknown; never substitute per-process RSS or adapter
time. Confirm profiles and rank/thread counts before projecting.

Before recommending a cost projection, compare repeated measurements under the
same timing scope. Report setup/allocation/I/O inclusion and variation, not only
the fastest run. Do not transfer a short standalone LD timing factor to DFT,
TDDFT or a different parallel layout. Timing agreement is not physical convergence.

## Thermal disorder (experimental)

The basic workflow is external phonons → displaced snapshots → a separate GS
per fixed structure → fixed-ion TDDFT. Use harmonic samples or imported snapshots
without requiring experimental SDM or ZG.x equivalence first. A snapshot is not
a trajectory during TDDFT or, by itself, a thermal ensemble average.

If atomic snapshot files already exist and only their electronic responses are
needed, use the general structure_batch/DFT route; do not require QE results,
force constants or phonopy just to read structures. Retain source/temperature
metadata as batch assets. This generic route does not automatically compare
phonon XC/pseudopotentials: review known source conditions and retain unknowns
as unknowns. The reference-model import route is for additional
phonon-covariance diagnostics. DFT-group SCF checkpoints and process-based
GS bundles are different formats: use the retained-GS restart interface for the
former before connecting its tddft_model; do not pass it as a GS/1 bundle.

Search the thermal_disorder task before using this route. The current interface
creates harmonic Gaussian structures from nonpolar phonopy force constants or
reads an external displaced structure; it launches no electronic calculation.
The `harmonic_sample` example is a 16-atom Si smoke test. Choose the actual
structure, force constants, supercell and sampling for the target material.
Experimental special_displacement
uses B pairs and a regularized local sign search; use a supercell whose q mesh has non-self-inverse pairs (the recorded Si check used 4³),
inspect omitted_self_inverse_trace_fraction and tensor errors, and do not equate it
with validated ZG.x results. A 2³ mesh has no B pairs and is rejected. QE input preparation
is available through `python -m salmonpy.qe_phonons --input CONDITIONS.json
--output NEW_DIRECTORY`; it exits without a calculation. A relaxation SCF input
is a template until regenerated from the relaxed geometry. Explicit Python
run_qe_phonons executes through q2r with caller-audited hashes and a caller-selected
launcher; it retains partial outputs and does not certify physical convergence.
read_qe_phonons checks FC units/structure and every commensurate q before/after
ASR, attaching NAC separately with Gamma TO. Obtain a caller-selected absolute
THz tolerance. Caller reference tables are distinct from parsed QE output.
Use salmonpy.examples.thermal_response to write/edit external JSON and prepare
one GS input per structure plus independent xyz impulse requests. The JSON
sampling method="external" reads an ASE-readable path pinned by sha256 and a
source record (program/version/inputs_sha256); relative paths use the JSON
location. It can be mixed with harmonic samples. Structure identity and source
metadata are distinct from a thermal-distribution certificate. Preparation
starts no electronic calculation. Reuse the prepared GS inputs (extxyz is for
inspection), and verify the batch after transfer. Only in the compute environment,
explicitly call run_disordered_response or the separate thermal_response_run sample;
reuse matched saved GS where available and inspect per-item SCF review outcomes
before treating response output as complete. This is sequential scalar execution,
not an MPI launch. Preparation never invokes it. Split jobs with stage="gs",
then stage="response" plus matched existing_gs and response_axes (for example ["y"]);
use different output directories. Missing directions are uncomputed, not zero.
Pipeline smoke tests do not establish convergence of the target thermal spectra. Polar-material NAC and full SDM reference
equivalence remain separate validation work; the GS/response scheduling
interfaces are implemented. Do not derive phonons from SALMON forces or describe
synthetic checks as physical validation. QE execution and GS/TDDFT runs
are explicit operations, separate from preparation and authorized for their
actual resources and saved outputs.


For saved thermal direction jobs, use collect_disordered_response or the
thermal_response_collect JSON example. This starts no solver and preserves
missing axes explicitly. Check source GS/input identities and outcome records.
thermal_dielectric requires all three directions, explicit total-field declaration
and retains background current by default. Subtract it only on explicit user choice. Start impulse analysis with window
none: Hann removes the first-sample kick. Show valid real/imaginary spectra and
current histories; leave physical acceptance to the user after amplitude, dt,
duration, k and grid comparisons. Neither a single displaced structure nor a
completed three-axis tensor is a converged thermal ensemble.


For facility jobs, use the site-edited templates and export instructions in
THERMAL_DISORDER.md / THERMAL_DISORDER.en.md. Writing JSON or scripts never
submits or executes. Run one serial Python driver in the batch allocation;
QE's external MPI prefix belongs in execution JSON, not around the Python
command. The thermal GS/direction runner currently uses one rank per job.
Match scheduler requests with threads, launcher and per-stage timeouts before
submission. Keep GS review separate from scheduler completion and use separate
new outputs for independent direction jobs. Adapt headers/environment to the
site; shell/mock tests are not facility validation.
Use save_thermal_dielectric to preserve analysis settings, valid frequencies
and the collection manifest alongside each spectrum. Retain background current
unless explicitly requested otherwise. Provenance hashes establish correspondence,
not external authenticity or physical convergence.

## Multiple materials or parameter cases in one MPI allocation

Prepare cases with explicit item/material IDs and per-case conditions. Run
the applicable [Python input audits](validation.md#run-python-input-audits-before-submission-or-execution)
before submission, including the MPI batch `--check` and the selected runtime
check when relevant. Passing checks never starts the calculation. The submitted application
calls `run_structure_batch(..., comm=world, group_sizes=[...])` once. Callbacks
use only the supplied subgroup communicator, release per-case states and return leader
research records. Never use subprocess `DFT.run` or nested launchers inside the
callback. Recommend one-rank groups for cheap LD models, orbital parallelism
first for electronic models. Sizes must fit the allocated ranks and OMP budget.
Fixed queues do not work-steal. Process crashes/hung solver collectives require
scheduler handling; item Python errors can be recorded while other cases proceed.

For the built-in periodic DFT group runner, use `runner_factory` rather than a
fresh session per case: electronic attachment has one process lifetime. The
factory keeps one session and closes independent GS states after collection.
Run the example's `--check` on the final configuration before submission. Select
`save_restart=true` for reusable GS output, or explicitly false to omit GS arrays.
The generic runner can continue independent cases, but these human-reviewed
research workflows require stopping after every new GS, converged or not. Use
one GS case per stage if the batch cannot pause, save/report it and obtain human
review before starting the next case or response. Do not cancel already-running
independent cases without permission.

For independent crystal responses from one saved GS, use
`python -m salmonpy.examples.prepare_tddft_batch --write-input prepare.json`.
Follow PREPARATION for preparation, `structure_batch_mpi --check`, then explicit
compute-node execution. Keep background current; each waveform receives a fresh
state. Reuse the existing GS without SCF or copies, and inspect current/norm plots
before making physical claims. Molecular E-driven responses use a separate runner.

For saved TDDFT batches, `plot_tddft_batch --write-input plot.json` provides
a figure-only workflow. Show the recorded current components and measured electron
number, list unavailable cases, and leave physical acceptance to the user. It does
not require the original GS, solver or MPI and performs no background subtraction.

For scalar PZ/B3LYP-family molecular uniform-E or prepared-grid E/H batches, use prepare_molecular_batch
and the common pre-submit --check. Count one controller per group in the total
rank budget; decompositions count electronic ranks only. Reuse a reviewed saved
GS without new SCF or copies. Plot dipole/electron number, not bulk current, and
state the dedicated-worker deep-error termination limit.

For PZ batches, require the explicitly PZ-capable calculation-library record;
let preparation/--check enforce it before submission. Do not infer this from
hybrid support or relax the file worker single-lifetime guard.

For a prepared molecular grid history, select grid_file instead of drive_file,
using GridFieldSeries.write's complete (non-streaming) format. Keep atomic units,
zero initial E/H, the molecular position/center and frames0..N+1 for N updates.
Run the same input-only --check before execution. The batch delegates spatial
coupling to the existing grid/path-integral interface; it does not synthesize
Maxwell-consistent fields or activate feedback. Present prescribed-field MPI
checks separately from actual nanostructure near-field validation.

Use prepare_molecular_batch --write-grid-input NEW.json for a grid-E/H batch
configuration template. It starts no calculation and supplies no field history;
edit the paths/dt to match the existing GS and prepared grid file, then prepare
and run the existing input-only --check before explicit execution.

Before preparing FDTD input, choose the solver route together with its observations.
For uniform-grid executable/shared-library routes, PlaneMonitor and
NativeEHField.sample_planes can collect full planes. Coordinate-grid
FDTDState/MPIFDTDState instead use explicit sample_fields calls; their standard
history has one probe, and they do not accept PlaneMonitor. CP is supported on
the coordinate-grid route but its full stored-energy/dissipation budget is not;
energy_balance_applicable is false and affected columns are NaN. R/T comparison
does not fill that gap. For transverse scattering/diffraction, plan complete
area-weighted flux sampling, not one-point inference. Retrieve fdtd_energy_balance
and coordinate_fdtd_state before committing to the diagnostic plan. sample_fields
and uniform-grid plane output already center H at E time; do not average it twice.

## Representative coupled samples

For 3D FDTD with field-local LD and selected crystalline SBE/TDDFT points, retrieve `python -m salmonpy.manual --task mixed_fdtd_sample --lang en`. For a nanostructure near field driving molecular TDDFT, retrieve `python -m salmonpy.manual --task near_field_molecule_sample --lang en`. Read the introduction and all guide sections, including scope, cost and restart status. These are different routes: do not transfer crystal A/c driving or checkpoint guarantees to the molecular demo. Use the installed guide's stated restart support; sample registration alone does not certify additional checkpoint capabilities. Discovery starts no calculation.


For the mixed crystal sample, export editable conditions with
`python -m salmonpy.examples.mpi_mixed_native --write-input NEW_CONDITIONS.json`.
This writes a file without initializing MPI or starting a solver. Edit the LD/SBE
coefficients, source and geometry, then follow the selected guide's input audits
and explicit compute-node invocation with `--input NEW_CONDITIONS.json`.
Do not confuse this JSON with the molecular demo's separate input files or infer
that exporting it validates runtime/GS compatibility. Read recorded costs as
measurements for their stated configuration, not estimates for a larger run.

Do not select a feedback route from the function name alone. MolecularFeedback
uses point E and an electric-dipole source with direct-vacuum subtraction.
feedback_steps constructs MolecularFeedbackStepper: spatial E/H, distributed
polarization/orbital magnetization, self-longitudinal E removal, within-interval
iteration. The local-grid demo uses spatial E/H but returns an electric dipole
and subtracts full direct-vacuum E/H without within-interval iteration. Their
update counts, checkpoint bundles and supported MPI layout changes differ.
Read the selected route's guide before preparing its states or restart input.

For spatial near-field excitation and far-field observation, choose the driving
field and radiation-source approximation separately. Retrieve
`python -m salmonpy.manual --task dipole_radiation --lang en` for that distinction.
A dipole source can provide a far-field approximation but does not retain the
molecule's full spatial current. Radiation injection does not by itself enable
back-action. Use only the selected route's documented feedback and restart
operations; show the comparison plots before asking for a physical judgment.

A checkpoint admission report only compares declared metadata and names-only
payload inventory; it does not verify the files exist or decode numerical state.
The chosen backend loader owns those checks. PointState disk checkpoints replay
managed TDDFT history and are not direct restart. For molecular restoration,
choose MolecularFeedback, MolecularFeedbackStepper/feedback_steps or the local-grid
demo explicitly: their bundles and supported partition changes differ. Use the
accepted-boundary and candidate-memory rules for that particular route.

Before a restart, retrieve `python -m salmonpy.manual --task checkpoint_compatibility --lang en`
and read the guide's restart-entry table. The common API's matching-topology check
is not a universal ban on backend-specific repartition. Conversely, documented
multirate or molecular-demo redistribution does not authorize arbitrary payload
conversion through common callbacks. Keep direct disk restart, replay and in-memory
snapshots distinct, and check accepted step counters after restoration.

Before combining field and electronic traces, inspect the selected route's
recorded clocks, step counters and driving quantity. Crystal models consume A/c;
spatial molecular driving consumes E/H in its documented vacuum convention
(B=H), with the scalar/vector potentials constructed by that route. Do not
substitute unscaled A, apply another factor of c, or treat H as B in an arbitrary
magnetic medium.

Clock offsets are route-specific: ordinary E/H crystal coupling and the molecular
one-way grid reader document a half-optical-step electronic-clock offset, while
standard linear-extrapolation multirate coupling records electronic origin zero.
The held-current comparison policy has a different origin. Read COUPLED or
ISOLATED_TDDFT for the selected entry and the actual output metadata; do not apply
these formulas to another molecular feedback driver. For multirate output,
A_electronic_over_c is the supplied drive and A_field_integral_over_c is the
field's internal integral. Do not substitute one for the other in analysis.
Use step numbers and recorded sample times to align plots and spectra; equal
array lengths do not establish equal physical sampling times.


For distributed response arrays, preserve plan.point_ids and the explicit user-ID
mapping. ResponseSession.step returns charge-current density, so do not flip its
sign again. In identified-session save_arrays, only the field leader supplies
output arguments but every context rank participates. Save time and step/unit/
field conventions explicitly, with point_axes for each point-dependent array.
open_point_arrays verifies integrity and declared identities/axes, not physical
interpretation. Those arrays are not a checkpoint. PointState supports replay
of managed TDDFT history, whereas a coupled direct bundle has its own restart
entry and layout rules. See MPI_IDENTITY and CHECKPOINTING before reusing data.
