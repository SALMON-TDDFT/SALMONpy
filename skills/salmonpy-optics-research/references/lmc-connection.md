# Connect an external calculation program

Use this route when the user develops or supplies an external matter or field
program. Retrieve `python -m salmonpy.manual --task lmc --lang en` (or `ja`)
and read the installed guide. Ordinary SALMONpy users do not need to implement
an adapter. Do not start a new model or communication protocol.

## Prepare the connection proposal

1. Identify the actual executable/source version, provider version and files,
   required physical quantities, sampling, gauge, units, signs and step counters.
   State whether you modify the matter side or field side. Reuse the provider's
   authoritative guide/checklist; do not recreate normative rules in this Skill.
2. Use the installed `lmc_connection` preparation example to propose point IDs,
   material IDs, ranks and resources. It starts no MPI, SCF or propagation and
   is not proof that the executable implements the interface.
3. Map GS loading, initial J0, interval propagation, endpoint current,
   persistence and cleanup to actual functions. Separate physical wire A from
   SALMONpy response A/c. Retain Hartree/XC; do not subtract background current
   by default. Do not claim molecular/grid-patch support for the current point
   velocity-gauge adapter.
4. Present inputs, read-only audit results, observables, comparison plots,
   cost and stage endpoint. Obtain human confirmation before running the stage.
   After new SCF save GS/residual plots and stop. Reuse the adopted GS record
   and bind the current load report; do not request redundant GS adoption.

## Stage the external electronic solver validation

Plan each stage using the research harness and the existing mandatory stops.
A saved-data comparison is read-only; an executable launch, new GS, changed
condition or additional trial follows the proposal and review procedure.
Record the exact scope, case IDs, comparison definition, tolerances and rationale
before execution. Use the original official tolerances for official regression;
scientific validation tolerances are separately justified for the observable.

### Integrated entry points

Use the three editable JSON documents `external_solver.json`,
`external_validation.json` and `external_onepoint.json`. The solver document's
`records` object pins the live runtime manifest, GS-producing runtime manifest,
native GS manifest and GS conditions. Create these through
`salmonpy.external_runtime.record_runtime` and `salmonpy.external_gs.record_ground_state`;
`salmonpy.research_external.verify_records` checks the pinned files and identities.
The GS producer and adapted live runtime can be different fixed binaries.
The external GS is recorded in the GS-only Harness using `gs-record --archive-format external`;
inspect the review and wait for the operator's GS adoption for real runs. A mixed
research project can then propose the validated adapter and coupling conditions.
Use `external_response.bind_external` for A/J exchange and `coupling_energy` for
saved-observation energy accounting. Unknown ABI, missing dependency evidence,
and unperformed scientific tests remain explicit.

To exercise the full offline procedure, run:

```sh
python -m salmonpy.examples.external_solver_sample --mock-harness NEW_STUDY
```

This creates a fresh synthetic fixture, both pinned manifests, three JSONs,
separate GS and coupling research projects, an external GS review waiting for
adoption, a synthetic A/J response, and a SHA256-bound research report. The dummy
executable is a data file. The official numerical regression is marked unexecuted;
no actual GS adoption, solver, FDTD or MPI launch occurs. The separate synthetic
energy accounting fixture tests the diagnostic interface rather than validating
a physical energy budget. The source checkout also documents the record contracts in `docs/external-records.md`.

### 1. Official reference and reproducible executable

Identify official release/source archive and reference case, fixed inputs,
species/structure files, reference outputs, comparator and version/tolerances.
Record their SHA256 and exact executable/dependency/build identities, compiler,
BLAS/LAPACK ABI, resources and build differences. Read the original source
around ground-state loading, initial current, time propagation, field/current
evaluation and units before designing the adapter. Respect applicable build
audits. Run an official regression as published, if authorized, and report
SCF convergence, exit code, expected/actual sample count, per-file and per-axis
differences and unchanged official tolerances. Preserve failing evidence.
A reference mismatch is a separate unresolved result even if the process
exits normally. Locate the earliest discrepancy (GS, initialization or RT).
When comparing candidate fixes or numerical libraries, change one factor at a
time or use an explicit factorial comparison with a common fixed reference.
If official regression remains unresolved, explain the limitation and obtain
the user's decision before proposing an independent physical pilot; never
relabel the original regression as passed.

### 2. Independent GS, strict zero-field and weak-field response

Identify the material, cell and microscopic volume, XC, basis/cutoff, k-point
coordinates/weights/order and symmetry, occupations, empty states, GS and RT
settings. Generate a new GS only as a separately reviewed stage; after SCF
show residuals, energy, gap, k-point checks, any warnings and saved-state hashes,
and stop for review. Reuse the selected saved GS with a matching load report.

- Zero field: require the *total* physical A and E to be zero throughout with
  feedback disabled. Inspect raw J0 independently if the first printed current
  is a placeholder (for example an occupied momentum-matrix contraction with
  the actual k weights, charge sign and volume). Measure xyz residual maximum,
  RMS, mean, drift/slope and output resolution for all accepted times. Inspect
  charge/occupation, energy where applicable, induced potential and warnings.
  Keep the zero baseline and state identity; no silent J0 removal or forced
  symmetrization.
- Weak field: specify identical GS, k points, gauge, integrator/time step,
  total duration, outputs, polarization and drive shape. Use positive,
  half-amplitude and reversed drives and a saved matched zero baseline.
  Compare the full xyz time traces, parallel amplitude and transverse leakage,
  normalized L2/RMS/max errors for twice the half response and the reversed
  response against the original. Preserve raw traces and state how the baseline
  enters the analysis. Evaluate the drive scaling and zero-current resolution;
  check electron number and any energy diagnostic. A single polarized axis
  tests transverse leakage and reversal; rotated-axis equivalence needs actual
  rotated drives. Dielectric spectra additionally require a suitable observation
  window, frequency grid, drive spectrum and convergence evidence; keep
  short-time linearity results separate from dielectric/film predictions.
- Establish scientific tolerances from documented references, numerical
  resolution and the intended accuracy. Missing data or failed checks stay
  visible. Do not change the physics or tolerance solely to obtain a pass.

### 3. Adapter, protocol and prescribed-field equivalence

Use the existing `salmonpy.external_response` interface and material binding
where supported. Record the handshake, GS identity, initial A/J0,
step numbering/timestamps, physical A versus A/c, physical charge current
including its volume factor and sign, component order, gauge and ownership.
Mock successful and failing transitions (missing/malformed responses,
nonfinite values, incorrect step/time, timeout, abnormal exit and independent
point state). Record no accepted advance on malformed responses. Stop that
trial on failure and retain partial evidence. Use the independent protocol
checker below when its scope applies; report its results separately.

For the actual numerical equivalence stage, use the saved prescribed field
(no feedback), reconstruct the precise A waveform at the adapter's documented
endpoint or other sampling clock, and feed the same A from the same GS to the
live adapter. Match every accepted interval and all three components, starting
with a physically measured J0; compare terminal J and raw backend outputs,
maximum and RMS differences, state/occupation histories, actual completion
and process status. Record the exact A/J units, sign, timestamps, input hash
and executable/library identities for both routes. If binaries differ, isolate
adapter changes and document what is held fixed. Save comparison plots and
state the missing data/failed threshold. A planned experiment without output
is pending. Stream-vs-backend output agreement checks transport; replaying
accepted J in Maxwell checks field feedback. Neither establishes independent
prescribed-field electronic equivalence.

### 4. Short bidirectional coupling pilot

Use the smallest physical configuration suitable for the question, for
example a single macroscopic material point in a 1D field grid. Fix field
geometry, boundaries, point/cell volume, clocks, polarization, resources,
time-step ratio and stopping point. Establish a vacuum or other matching
field-only control and the numerical acceptance criteria before launching.
Verify that the actual field sent to the electronic solver is the accepted A,
the returned physical J is used in the next documented field update, J0
handling follows the actual update rule, and no accepted intervals are lost.
Compare live stream A/J with solver outputs, vacuum and feedback field histories,
and, where available, the field-only replay driven by the identical accepted J.
Check the final accepted count, completion/exit status, saved GS/input hashes
and occupation/charge warnings. Compare reflected/transmitted fields and signed
work using the [energy workflow](#diagnose-coupling-energy-from-saved-observations),
including XC applicability and incomplete residual terms.

In the final report distinguish official regression, scientific zero/weak-field
controls, protocol/mock tests, independent prescribed/live comparison and
bidirectional evidence. If the user selected a bidirectional pilot while an
earlier comparison was pending, preserve that decision and report the pending
stage explicitly. An actual one-point pilot covers only its fixed route,
geometry, time and model; further MPI, restart, full-film or convergence
studies need their own evidence and reviewed proposals.

### 5. Preserve evidence and handoff

Link the fixed input, comparator, build/source identities, run record, raw
arrays/logs and figures with SHA256 in the same session notebook. List stage
status (passed, failed, pending, partial or inapplicable), precise reasons,
accepted counts, condition differences, and scientific limitations. Separate
mock observations from actual output. Reuse saved files to verify the report
before requesting any repeat calculation.

## Run the independent checker explicitly

Obtain the specification provider's checker, final schemas and fixtures. They
are independently owned and not installed by SALMONpy. The first provided
fixture targets a separate reference Lorentz engine over MDI/TCP, not arbitrary
TDDFT, a field driver, MDI-MPI or cluster submission. Confirm the concrete target,
fixture, resource cost and scope before running. `ids` is read-only; `run`
launches the target and is an execution stage, not an input audit.

After resolving the actual paths, call the public wrapper:

```sh
python -m salmonpy.lmc conformance --checker CHECKER_PATH --target TARGET_JSON --out NEW_RESULT_JSON --python PYTHON_WITH_PYMDI
```

The wrapper uses the checker's default canonical specification and checks
`spec_canonical is True`, exit/status agreement and target hash/stage before
presenting a verdict. Never bypass those checks with `--allow-other-spec`.
The checker owns its three substitutions: `{port}`, `{workdir}`, `{python}`.
Use supplied fixtures; do not silently compute a new GS or launch nested MPI.
Draft 0.16 separates field delivery (EM-23) from retaining the received initial
field as the previous value in the first matter update (ED-59). Do not infer
ED-59 conformance when its result is untested.

## Present the checker result without redefining it

- Exit 0 / `conforms`: only the reported target/version/stage/test scope passed.
- Exit 1 / `fails`: show `verdict.failed_required`, IDs and linked evidence.
- Exit 2 / `incomplete`: show `verdict.untested_required` and missing coverage.
  Partial `--only` success cannot establish full-stage conformance.
- Exit 3: checker/input/execution error; preserve diagnostics and partial evidence.
  Missing, malformed or contradictory output is not success.

The report format is `lmc-conformance-result-1`. Use the provider's schema
and checker validation; do not duplicate its aggregation logic.
Keep reference self-tests separate from tests that actually connected the
specified target. Passing JSON examples is not evidence of target propagation.
Do not compare an arbitrary TDDFT current with the Lorentz analytic response.
Recommendations, optional features and inapplicability retain the specification's
conditions; an unsupported unused feature does not prohibit every calculation.

`conforms` is not physical convergence, research completion, human GS adoption
or execution permission. Present current/field overlays, differences, conserved
quantities, work/balance and cost for the selected use. The user decides physical
acceptance. Unfinished checker coverage is reported, not bypassed or relabelled.

## Extend only the demonstrated route

Compare prescribed-field independent and connected runs, then independent
states, MPI ownership, direct restart and candidate failures where supported.
Reuse existing evidence within its exact version/layout scope. A disconnected
INVALID engine is not an in-process rollback guarantee. Current public
SALMONpy combined restart has fixed host layout/build and uniform E/H field
limits; the installed LMC/checkpoint guides are authoritative for that route.
Use the site launcher outside Python. Do not modify existing production jobs.

Zero mandatory failures is necessary, not sufficient: report incomplete when required coverage is missing, even with an empty failed_required list. Do not hard-code reference pass counts. For a load fixture, list every referenced bundle/GS file in fixtures.files; staging uses the prepare document directory. Use provider schema checks and report per-ID evidence. A mock engine does not prove real TDDFT GS identity, current signs/times or complete restart. Do not start the checker as if it were preparation; confirm its target/resources before launching.


## Diagnose coupling energy from saved observations

This read-only stage uses saved arrays and logs; it requires no solver launch or
new GS. For an external-code connection, run it after prescribed-field equivalence
and a bidirectional pilot have produced the requisite observations. For mixed or
native models, use the same accounting conventions for comparable observations.

1. Identify the accepted trial, executable and input/GS references, XC name and
   energy definition. Check recorded hashes, point IDs, coordinates, component
   order, charge-current sign, A/c versus physical A, time units, and sample
   coverage. Preserve the actual discrete current used by the field update and
   its collocated electric field; endpoint output can have a different clock.
   Do not silently interpolate, subtract J0 or discard inconvenient intervals.
2. Select a common physical window and enclosing region. In atomic Gaussian
   units, integrate the incident, reflected and transmitted fluences per unit
   transverse area, using consistent reference and monitor definitions. Record
   the vacuum transmission reference separately; energy closure uses the same
   incident denominator for R and T. Include field-storage change, lateral flux,
   PML losses and other outgoing terms when applicable. For uniform 1D saved
   A/c and E, use `salmonpy.coupling_energy.directional_fluence` and
   `wave_fluence` only after checking their staggered-clock contract. For
   coordinate/other geometries use the documented port and field-work APIs
   (`fdtd.energy_balance`, `coordinate_work_balance`) as applicable.
3. Integrate signed J·E over the accepted field intervals and representative
   volumes, divided by transverse area. Use `material_work` for collocated
   arrays, with one duration per interval and volume/area per point. Include
   the initial interval according to the actual update rule. For per-cell
   electronic ETOT, subtract the initial value and weight each independent
   macro point by its representative volume divided by its microscopic cell
   volume and transverse area. Match endpoints and use Hartree/bohr² throughout.
4. Declare XC applicability explicitly before comparing ETOT. For a supported
   energy functional with compatible electronic energy and matched time/region,
   use `electronic_kind='functional'`; report missing energy as unavailable.
   TB-mBJ is a potential-only model (including fixed/automatic coefficients).
   Use `electronic_kind='potential_only'` and state the reason for this and other
   potential-only models; even a printed ETOT must not be used to assess
   electronic energy conservation. If the energy definition is uncertain, use
   `electronic_kind='unknown'` and record the uncertainty. For heterogeneous
   regions, evaluate applicable points separately; a total electronic comparison
   needs compatible energies for every contributing point. Retain raw printed
   energies as evidence when useful.
5. Call `salmonpy.coupling_energy.energy_balance(incident, reflected, transmitted,
   work, xc_name=..., electronic=..., electronic_kind=..., electronic_reason=...,
   field_change=..., other_outgoing=..., vacuum_transmitted=...)` with integrated
   quantities. Missing storage or other outgoing flux leaves the complete field
   budget residual unavailable. Report the finite-window flux deficit, signed
   work, their residual, optional complete field budget, and electronic-work
   difference/ratio only where applicable. Use a declared scientific tolerance
   if one exists; do not automatically interpret agreement as convergence.
6. Plot R/T and finite-window deficit, cumulative J·E and compatible ETOT changes
   with units and the analysis window; inspect post-pulse drift and residual field,
   occupation/electron-number histories and possible quadrature effects. Signed
   work includes reversible storage. Record results, figures, raw inputs and
   SHA256, analysis code and limitations in the same session notebook. A missing
   term remains unknown; further propagation or convergence trials need a
   separately proposed and reviewed stage.

For a saved single-point validation, reproduce previously reported fluences and
work independently from the saved A/E/J, then compare the compatible ETOT gain.
Exercise the potential-only reporting branch with the same numerical inputs
as a synthetic applicability check; identify it as such, without changing the
physical model or its saved run identity.
