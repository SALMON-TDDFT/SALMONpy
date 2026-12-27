# Validation and failure handling

Use current installed task details for available observations, exact APIs and
threshold controls. The following rules guide the scientific comparison, not a
mandatory campaign for every request. Reuse applicable prior convergence evidence.

## Forces and structural preparation

Treat SALMON forces as diagnostic outputs, not as trusted inputs for geometry optimization or phonon generation. Use a separate method such as QE for relaxation and force constants, then pass the resulting structures to SALMONpy GS/optical-response calculations. Implementation checks, including NLCC records, do not certify force accuracy. Do not infer trustworthy structural forces from passing software comparisons or a converged electronic density. This does not require blocking diagnostic force output.

## Keep software checks proportional to the change

Use short representative comparisons for interface wiring, independent states
and restart behavior. Do not automatically repeat full-duration calculations
for every XC or MPI layout merely because those combinations are available.
Long-time accumulation or a particular research observable can justify a separate
long run; choose it from the actual change and research purpose, not as a default
completion requirement. Reuse applicable evidence and report remaining scope.

## Run Python input audits before submission or execution

Use the calculation environment before submission. See the Skill's audit
section for decisions and the installed runtime guide or `--help` for options.

| Prepared input | Audit to run | What it checks |
|---|---|---|
| Python code and JSON, with explicit referenced files/structures | `python -m salmonpy.preparation input.json --code calculation.py --file waveform.dat --file-sha256 POTENTIAL.upf RECORDED_SHA256 --structure extxyz STRUCTURE.extxyz --report NEW_CHECK.json` | Python/JSON syntax, finite JSON values, declared file existence/size or requested hashes, supported structure readers |
| Collected offline input bundle | `python -m salmonpy.preparation INPUT_DIRECTORY --manifest-sha256 RECORDED_SHA256` | Its integrity manifest; not an arbitrary directory or a structure-batch manifest |
| SALMON namelist plus selected executable | `python -m salmonpy.runtime check-input --executable SALMON_PATH --sha256 RECORDED_BINARY_SHA256 --input gs.inp` | Executable identity and compiled Libxc support for the requested XC; not all functional/backend capabilities |
| Thermal GS/response execution JSON | `python -m salmonpy.examples.thermal_response_run run.json --check` | Prepared thermal input identity, selected items/stage/directions and compiled Libxc support |
| Multiple structure cases in one MPI job | `python -m salmonpy.examples.structure_batch_mpi run.json --check` | Batch assets/structures and rank assignment; selected built-in DFT checks PP/model/SCF and compiled Libxc; saved-GS TDDFT checks GS identity, geometry, waveform and compiled XC. No MPI initialization or library load |

Replace filenames/hashes with the actual prepared inputs and choose only the
applicable rows. Repeat file/structure options for explicit dependencies. Relative
references in the generic audit are based on the JSON's directory. `--file`
checks existence/size without reading payloads; `--file-sha256` reads only the
specified file. Omit `--code` when no Python source needs inspection; use the
`check_job` API's `expected_atoms` for an expected structure count. The checker
does not infer dependencies hidden in custom code or execute that code. Unknown
formats or unavailable optional readers remain `not-checked`.

Read `errors`, `warnings`, `not_checked` and each result even on `passed`.
Rerun affected checks after changes. Linking alone does not prove Libxc support.
For thermal jobs, `python -m salmonpy.examples.thermal_response_run run.json --prepare-job NEW_JOB`
checks and writes files only. Verify launcher, allocation and environment separately.

### Conditions not covered by an input audit

Keep the scientific comparison plan: required observable and controls, physical
units/conventions not checked by the selected API, reference geometry, both time
grids, sampling and figures. State which necessary compatibility condition is
unresolved instead of marking it passed. A generic audit does not certify saved-GS
compatibility, arbitrary backend settings, all gauges or coupled/restart routes.
Use documented input-only descriptors/checkers where available. Otherwise reserve
a short connection test for the permitted compute environment; do not advance a
state, restore a checkpoint or launch GS/MPI on a management node as a pretend
input check. `check_material` advances states and live-communicator checkpoint
checks communicate: they are not replacements for these input-only commands.

NaN/Inf, SCF residual behavior, measured electron-number drift, memory use,
energy/work balance and achieved spectral accuracy need computed evidence.
Prepare the required observations, retain runtime/final diagnostics and show
actual comparison plots to the user. Input audits do not replace these checks or
the user's physical judgment. Warnings/advisory targets are not universal stops;
keep the selected audited/performance behavior unchanged. New builds still
follow the applicable source/object audit policy; unchanged validated executables
use recorded identity checks.

## Existing convergence entry points

1. Discover the installed instructions with
   `python -m salmonpy.manual --task convergence --lang en`. Read returned
   sections before choosing a command; do not infer support from the summary.
2. For preparation only, use `plan_grid_scan` and `plan_dt_scan`, or
   `python -m salmonpy.examples.convergence_plan NEW_PLAN.json --input YOUR_CONFIG.json`.
   The example defaults contain an illustrative radius and all-zero hash: replace
   them with confirmed species radii, definitions and actual PP hashes. This
   writes a plan only and never establishes convergence or starts GS/RT.
3. For real grid trials, use `run_current_grid_scan(plan, evaluate_grid)`;
   a compatible open GS session and DFT configuration can be connected through
   `gs_response_evaluator(session, calculation, dt_plan)`. Construction is offline;
   without gs_source, invoking it computes a new GS and independent TDDFT trials.
   In the human-reviewed research workflows, do not invoke the new-GS branch:
   it cannot pause between SCF and TDDFT. Prepare the matching GS separately,
   stop for residual-plot review, then use the selected saved-GS branch only.
   With an explicit gs_source context-manager factory, it reuses a compatible GS
   and performs the TDDFT trials without SCF. Borrowing via nullcontext keeps the
   owner live. A missing/incompatible saved source never triggers implicit SCF.
   The evaluator obtains a compatible GS for each grid, then invokes run_dt_scan
   through the selected backend. The external-JSON CLI in step 4 exposes these
   compute/saved choices; it does not supply missing material data automatically.
   Reuse applicable GS data at the same grid;
   changing the grid needs a matching GS. Do not invent an implicit conversion.
4. Export conditions with `python -m salmonpy.examples.tddft_convergence
   --write-input INPUT.json`, then edit mode/material/PP/grid/k/SCF/dt/MPI.
   `--input INPUT.json --prepare PLAN.json` ends without MPI, GS or RT.
   Only `--input INPUT.json --run --build BUILD_JSON --output NEW_OUTPUT`
   performs GS/RT in the compute allocation. Its combined compute-GS mode must
   not bypass the post-SCF review: use planning plus separate GS preparation
   and the documented reviewed-saved-GS response route for these workflows.
   Match the site's launcher/ranks
   and declared decomposition; use reviewed thread settings. Grid mode needs
   confirmed radii. Nk mode holds initial_dt fixed. The bundled short Si case
   is a connection test, not converged material settings. Read installed guide
   and `--help`; do not start calculation automatically after preparation.
5. Use `write_convergence_report(report, NEW_DIRECTORY)` on the reporting rank
   to save current overlays, adjacent-error and measured-electron-number figures
   plus original JSON/CSV. It starts no calculation and does not recompute
   acceptance. Missing Matplotlib warns while retaining numerical evidence.
   Unknown/error trials remain explicit rather than zero-error points.
   Compare currents and measured electron-number drift; present plots and
   selected/unresolved steps to the user. Norm-only acceptance is not current
   convergence. Grid/time-step scans do not replace k sampling; keep k sampling
   as a separate planned comparison: show directions, even-mesh candidates, fixed
   settings, observable and stopping criterion; proceed when the environment and
   execution authorization are available. Otherwise prepare inputs/job instructions
   and report what is missing. Use plan_k_scan and run_current_k_scan with a material-specific GS/RT evaluator;
   planning is separate from execution.

For these human-reviewed workflows, use gs_source.mode='saved' only after
separate GS execution and residual-plot review. The generic example's 'compute'
mode cannot provide that intervening pause; do not select it for this procedure. Saved entries map grid/kmesh to an actual directory and input file;
preparation records missing entries without opening them. Do not silently fall
back to SCF. Partial coverage may produce unresolved trials; do not bridge them
or treat missing evidence as zero error. Review unknown convergence before
provisional use. See the installed convergence guide for the JSON fragment.

## Grid, time step and k sampling

Use the grid → electronic timestep → k-sampling sequence. At the k stage, fix the chosen spatial grid and timestep, use the corresponding GS for each mesh, and keep excitation, propagation duration, analysis time window and spectral processing identical when overlaying the full current traces and spectra.

K sampling needs its own research-specific assessment. Beyond coarse screening,
show full current and spectrum overlays over the relevant time/frequency range
and requested, supported components; retain discrepancies in weak features and
late-time response. Use the same windows, damping and normalization. A scalar
current error, conserved norm or selected_kmesh is not the adopted Nk. The human
judges sufficiency from these figures and the scientific objective; do not infer
it from a generic real-space grid rule. For an approved finite series, use
run_current_k_scan(..., stop_when_converged=False) to retain all agreed cases.
Do not extend the series or observation time without confirming the changed scope.

First follow [material preparation](workflows.md#prepare-a-material-before-convergence-trials). The requested periodic-material recipe uses even Nr/Nk and an explicit +2 grid-count series; select `plan_grid_scan(refinement='count-increment')`, not the multiplicative spacing-ratio mode.

For a new pseudopotential, a grid spacing near one third of its relevant cutoff
radius is a starting point. Record which radius and its source; the end of a
radial table is not that radius. Use few k points for initial grid screening.
At each grid use a suitable electronic time step, then compare current waveforms
at a common physical duration with the documented comparison method. The relative
RMS 5% default is screening, not a universal spectroscopy tolerance. The metric
is sqrt(sum(|j_coarse-j_fine|^2)/sum(|j_fine|^2)) over common sample times and
components, with the finer grid as reference, not a peak-normalized maximum error.
A zero reference needs an explicit absolute tolerance; do not divide by zero. Stop refining
when the target comparison converges; reaching 0.1 angstrom is not mandatory.

For an explicitly requested stability scan, a large candidate such as 0.2 atomic
time units can expose instability; do not force it into an ordinary calculation
with a known suitable step. Stop a NaN/Inf trial promptly and retain its cause.
Distinguish the largest nonbreaking step from an accurate step. Evaluate the measured
fractional electron-number loss [N(0)-N(t)]/N(0), with 1e-5 as a
screening guide. Also report increase and absolute drift in electrons; 1e-5 is
not an absolute electron-count tolerance. Never replace a missing measurement with input electron count.
If that backend lacks the observation, say so and use supported diagnostics.
Norm preservation alone does not establish current, phase, or spectral accuracy.

Then test k sampling and the requested observable. Spectra also need adequate
propagation duration, frequency resolution, window and field-strength checks.
Do not silently change SALMON's native k-point generation or add Gamma points.

Use recorded trial resources when planning a larger series. The convergence
application records GS/RT times and rank-local process lifetime peak RSS, with
one final MPI gather. A missing probe stays unknown. Per-process high-water RSS
is not a trial increment or simultaneous aggregate, and a historical anchor is
not a cross-machine forecast. Show assumptions and remaining unknowns; do not
silently impose a budget stop or change physical settings.

## Coupled calculations

Read the documented electric/magnetic Yee positions and step-number sequence.
For periodic A-driven multirate coupling, use the standard linear-extrapolation policy unless the comparison specifically needs held current. Standard adoption does not certify second order for the complete coupled calculation.
Keep electronic and optical time steps distinct. Compare equal physical times
while changing the relevant step; do not assume reducing one tests the other.
Use the actual current and electric field exchanged by the coupling for J dot E
absorbed work. Compare incident/reflected/transmitted flux, stored field energy,
material work and losses under that route's definitions. Boundary leakage,
scattering outside a detector, and inconsistent reference subtraction can mimic
an energy defect. Do not impose a universal balance formula on all geometries.
Where the XC model has a compatible energy functional and the energy definition is established, compare field work against electronic energy gain as a primary coupling-time-error diagnostic (same sign for physical charge current); spatial transfer and propagation errors can contribute too. For TB-mBJ and other potential-only models, electronic conservation is inapplicable even if an energy column is printed; keep the field-flux and signed-work diagnostics. For unknown energy definitions report the comparison as unknown. Follow the [saved-observation energy workflow](lmc-connection.md#diagnose-coupling-energy-from-saved-observations). Refine electronic and optical steps separately over at least three levels before claiming an order.
If electronic-step convergence stays near first order despite midpoint A, check midpoint treatment of the self-consistent Hartree/XC potential (predictor/corrector in the tested explicit-input Si/PZ route). Do not impose that setting on unrelated propagators or unsupported initialization routes.
[SALMON-TS-009](https://github.com/SALMON-TDDFT/SALMON-KNOWLEDGE/blob/916338f03e2c04abdd3f71b0c76db26f0eb59998/troubleshooting/SALMON-TS-009-multiscale-coarse-k-spurious-static-field.md) records a coarse-k Si thin-film example
where a normal completion and conserved electron number coexisted with a
spurious residual electric field and a negative electronic energy change.
Inspect post-pulse A drift, residual E/current and per-point electronic energy
change together with J dot E work, and compare denser k sampling under fixed
conditions. Check the incident pulse convention and whether it should leave
zero integrated E. A constant A offset alone is not a gauge-independent failure
criterion, and negative local energy/work alone is not proof of a numerical
artifact. Do not force A to zero, subtract a physical DC signal or reject a
valid calculation automatically. Explain the evidence and let the user judge.
For restart, compare the actual saved/read outputs as well as final state.

## Handle failures without unnecessary stops

- After every newly computed/changed GS, even if SCF converged or downstream
  response was originally requested, save the available GS/output and residual iteration history, then
  stop at that stage for user review. Show the residual-versus-iteration plot,
  final residual, threshold and saved paths. The user decides whether to use the
  state downstream or continue SCF; numerical nonconvergence is not lost data.
  Do not automatically start TDDFT/bands, enable allow_unconverged, loosen a
  threshold or rerun with changed mixing. If provisional use is explicitly chosen,
  use the saved result rather than repeating SCF just to bypass the review.
- Oscillating or stagnant SCF: explain the residual trend and advise on lower
  mixing (alpha_mb for Broyden, beta_p for Pulay), or additional iterations if
  residuals are still decreasing. Propose changes; let the user choose. Merely
  raising the iteration limit indefinitely is not a convergence strategy.
- NaN/Inf: stop that broken trial; do not continue producing physical claims.
  Input, file-access and unsupported-operation errors are not time-step instability.
- Resource estimate above budget: warn, explain assumptions and propose choices.
  Do not add a hard stop or silently reduce physics; respect actual user limits.
- RSS, plotting or optional diagnostics unavailable: report measurement/analysis
  failure separately from calculation status. Unknown memory usage is not zero.
- A retry needs an identified change or a documented recoverable error. Avoid
  repeating an unchanged failed run. Preserve the original state using the
  selected explicit restore/retry contract; do not promise automatic rollback
  in a performance mode that does not provide it.

## Saving and evidence

GS reuse, SCF continuation with mixing history, real-time restart and analysis
archives are different operations. Select the documented one, arrange outputs
before long work, and check MPI/restart compatibility before live-state changes.
Follow applicable data-storage authorization. Do not start another GS merely to
obtain metadata already available from saved inputs.
For a user backend, use the documented CheckpointCapability and callback/candidate
interfaces. Retain live states in CheckpointState and use an independent
stage_restore callback with restore_checkpoint when protected restoration is
needed. Do not imitate an internal adapter marker or assume a save/restore
method alone provides atomic rollback. Leave the payload format to that backend.

A successful short run proves that tested pipeline only. State the observable,
comparison, tolerance, tested resources and remaining uncertainty. Distinguish
software agreement from physical convergence and experimental validation.


## Figures for physical assessment

The user decides whether the numerical experiment answers the scientific question.
Provide evidence and an interpretation, not a blanket physical success/failure
label. A code failure, numerical breakdown, criterion exceedance and a physically
unexpected but finite result are different outcomes. Respect agreed criteria;
otherwise label suggested tolerances as suggestions and report uncertainty.

For physical assessment, pair numerical summaries with the relevant actual-data
figures. Select what answers the question rather than generating every plot:

- SCF: residual versus iteration, plus energy or magnetic moment when relevant.
  Mark changes in mixing/field settings and the stated stopping criterion.
- Grid/time-step/k convergence: overlay the target observable at common physical
  times/frequencies and show differences or errors. Plot measured electron-number
  drift versus time when available; a single final norm is insufficient evidence
  of the trajectory or spectral accuracy.
- Optical/LD comparison: show real and imaginary parts against reference data,
  with residuals where useful. Identify fit and evaluation bands, source/sample
  conditions, and optimizer termination separately from achieved fit error.
- FDTD energy/work: show exchanged J dot E work, relevant flux/storage/loss terms
  and the balance residual under the selected route's definitions. Use field and
  response time axes that actually correspond.
- Molecular/near-field response: show driving-field distribution and density or
  polarization changes relevant to the question. Compare molecule-free/reference
  results only where available and define the subtraction explicitly.

Label axes, units, time origin, component/polarization, reference and changed
conditions. Keep comparable color scales/normalizations or state differences;
show masks, missing intervals and zoomed residual scales honestly. Separate
measured/reference points from fitted curves. A small global RMS or an attractive
animation must not hide local discrepancies or imply convergence.

Give the actual deviations (absolute/relative where meaningful), their definitions,
criterion and its origin, tested parameter range, limitations and links to the
figures/data/settings. Preserve raw data and do not silently smooth or rescale it.
Use existing numerical routines for derived quantities and standard plotting
libraries for evidence figures, not generated illustrative curves. For sharing,
provide readable images and vector exports when useful. Missing plots/observables
remain identified gaps; optional plotting failure alone does not fail a completed
calculation and does not authorize another expensive calculation or installation.

For scalar LD fits use the standard `fit_lorentz_drude` entry. Show both
measured-point errors and between-sample curves, using its recorded interpolation
reference settings. Inspect transparent windows separately from whole-band RMS.
Interpolation is not independent experimental evidence, and selecting a fitting
method does not adopt every fitted coefficient set.

### Material-aware optical fit selection

Use `salmonpy.optical_fit.plan_optical_fit` (no calculation) before fitting. Ask for missing material class, intended band and edge presence; do not infer them from a chemical name or the sign of Re epsilon. Metals: Drude+CP versus Drude+LD. Edge-containing gapped materials: CL+Urbach versus TL; transparent-only bands: few Lorentz terms. These are proposals, not universal crystalline absorption laws. Combined Drude plus gap-edge fitting is not provided by this selection interface. Explicit alternatives remain allowed. Export `python -m salmonpy.examples.optical_fit_selection --write-input NEW.json`; without --run it only shows the plan. Inspect the displayed actual cases, not just suggested_families; changing plan does not rewrite cases. Confirm all cases and budgets before --run, then show comparison plots and ask the user to adopt. Do not treat interpolated shape references as new measurements, low RMS as a universal winner, or fitting as permission to start FDTD. Adopted catalog entries stay unchanged.

Read window errors from the neutral max_abs_imag_error with their sample counts. Empty windows are no_samples with null errors, not zero-loss evidence. Request a transparent-region split only with an explicit transparent_max_ev (eV); window names and the full-band endpoint do not define a transparency limit. Causal-conversion transparent_max_energy is a separate explicit atomic-unit setting. Review both sides' point counts before interpreting a zero or missing error.

For optical postprocessing, a Hann window erases an impulse present only at the first sample. Select `window="none"` explicitly for that input and inspect drive spectra and valid masks. Invalid bins are unknown, not transparency. Tensor extraction needs three independent drives; reciprocal LD fitting cannot reproduce a general Hall tensor. Review duration/window sensitivity before optional observation-only A4 correction and present raw/corrected plots for human adoption.

For restart-segment observations, use `analysis.read_table([before, after])` with ordered absolute-time files; matching rows are deduplicated, conflicts rejected and gaps retained. Inspect units and sample intervals before spectra. Do not close missing intervals by renumbering time; select and record a contiguous analysis interval explicitly.

For energy budgets, propose a common physical time interval and region before selecting work/port/field-storage traces. Check point IDs, order and volume weights explicitly; energy_balance cannot reconstruct those associations from scalar totals. Retain signed J dot E work, distinguish reversible storage from heat, and do not negate public charge currents again. Spectral windows do not alter unwindowed port fluences. Show the budget terms and residual before human interpretation.

For band diagrams, distinguish saved-data reading, optional plotting and new solver execution. Propose a path for the actual cell; the cubic-Si example is not universal and a line path is not a GS/RT integration mesh. Record the display reference_ev in eV while retaining Hartree eigenvalues. A path valence maximum does not establish the global VBM, metallic Fermi level or indirect gap. After a new SCF, save GS and residual plots and wait for human review before the band calculation.

For SOC observations, read OUTPUTS before comparing current, magnetization and spin current. Keep spin-polarization and flow axes distinct; retain native Pauli normalization, magnetization signs and header units rather than assuming mu_B or hbar/2. Weights are already applied. Spin Time is electronic n*dt with a possibly nonzero restart initial step; match physical times explicitly instead of aligning rows or optical half-step ticks. Present labeled component/time plots for human interpretation.

For molecular sources, use named charge dipole observations rather than transport-vector slices or crystal current conventions. Keep endpoint observations and midpoint interval currents distinct. Check FDTD cell volumes, coordinate axes and signed electronic density. For spatial electric/magnetic transfer, count c curl M once only; source_current already includes it. Present dipole/component-time plots and source/work diagnostics for the selected coupling approximation; do not infer a resolved microscopic current from a dipole trace.

For spatial molecular fields, distinguish the TDDFT integration center, its FDTD position and E/H component-grid origins; check r_FDTD=molecule_position+r_TDDFT-center and full path coverage. E/H time centering is separate from spatial interpolation; center raw Yee H once only. Local temporal E-to-A/c integration is not the spatial molecular gauge construction. Record field-frame and electronic-step indices separately.

For dt diagnostics, nonbreaking, norm-qualified and current-matching choices are independent. Check norm and current evidence together rather than interpreting current_converged_dt_au as a joint acceptance. Distinguish grid RMS screening from dt comparison, field subcycling and observation duration. Use gs_response_evaluator with explicit reviewed gs_source for research response trials; without it, combined compute-GS/RT does not provide the required human-review pause.

For structure/PP preparation, distinguish reading a nonorthogonal structure from the narrower axis-aligned grid_from_spacing helper and backend support. For the periodic-material convergence procedure, explicitly request even Nr. PP candidates search the installed catalog only: missing is not provider-wide unavailability. No implicit XC/SOC substitution, cell conversion or compute launch follows a prepared source bundle; use the existing structure exchange, batch and research-record interfaces for their separate purposes.

For human-reviewed new-GS batches, select one not-yet-started item per call and stop with saved GS/residual plots for human review. Generic batch queues can continue after a review-required item; that label is not a global pause. A passed static check can retain not_checked entries, and a job receipt is file-verification reuse, not input suitability or approval. Neither check automatically launches computation. Preserve custom-extension unknowns and existing independent running work.

## Research folder record

By default calculation stages go through a research folder as described in SKILL.md
"Research stages go through the harness"; stops are defined only in SKILL.md
"Mandatory stops". Retrieve manual task `research_preparation` for the record that
links Skill, task, explicit JSON/Python snapshots, comparison gaps and the existing
static audit. `research inspect` runs that static audit on the snapshots; run the
other applicable audits in this file before `display`. For chat confirmation follow the Skill (independent host receipt optional by plan) and use `record-chat` only for an actual reply.
Terminal fallback `accept` and GS adoption `gs-declare` are human-only. Noninteractive accept and every execute call are refused.
These declarations are not verified human identity or execution permission, and a
review packet is not proof of display, reading or human approval. The record does
not replace dedicated runtime, GS or structure audits; preserve its `not_checked` scope.

For k reports, write_convergence_report now also saves current-spectra.png (linear/log overlays) and current-spectra.npz. Use common spectrum_window, spectrum_time_range_au and spectrum_frequency_range_au. These are unnormalized current signal spectra, not dielectric functions; missing/incompatible traces remain explicit gaps.
