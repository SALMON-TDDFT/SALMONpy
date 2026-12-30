# Five human-reviewed research workflows

Use this index for a new research task, rather than reading every technical guide.
For hybrids follow RESEARCH_WORKFLOWS (hybrid-selection). Show both exchange estimates, respect supported explicit settings and ask on a gap of 10% or less before launch.
These are research-agent procedures, not solver-enforced approval contracts.

| Purpose | Retrieve this task |
|---|---|
| Prepare GS and examine convergence | `research_gs_workflow` |
| Optical response using saved crystal GS | `research_crystal_workflow` |
| Optical-data fit, model selection, then FDTD | `research_optical_fdtd_workflow` |
| LD regions and selected electronic points (2-A) | `research_mixed_workflow` |
| Nanostructure field driving a molecule (2-B) | `research_molecular_workflow` |

Retrieve `python -m salmonpy.manual --task TASK_ID --lang en` (or `--lang ja`).
Use the selected section and the returned index for the common proposal/review
procedure. Do not guess section IDs. The task's advisory related_tasks identifies
existing APIs and sample guides; it is navigation, not a new execution engine.

For a stored optical material, list the catalog with
`python -m salmonpy.examples.optical_materials` and inspect the selected entry
with `--material ID --usage`. Follow the catalog-to-FDTD section of the
selected-language optical data guide. Before preparing a calculation, check
the source specimen, model band, separate FDTD benchmark range, polarization
route, and the time step for the actual mesh and background permittivity.
Start the fitting stage when the calculation requires new coefficients.

Run each calculation stage through the harness as in SKILL.md "Research stages
go through the harness", preparing the folder with a task ID above; stops and
confirmation are defined only in SKILL.md "Mandatory stops". The folder also
receives the Workflow guide, notes and an unadopted input template in `inputs/`;
read its README. Reuse a sample only after checking that its assumptions and
settings apply to the actual system and observable. For the optical FDTD task
the template is optical_fit_selection.json: inspect the proposed families and
actual cases separately; plan edits do not rewrite cases. The molecular template
is prescribed saved-E/H driving, not the full feedback demo. The former
`skill prepare` subcommand has been removed; use `research prepare`.

Workflow-specific pressure cases:

- A new intensity needs a proposed waveform/dt/duration/case list before propagation.
- A good fit does not select a model or approve its FDTD geometry automatically.
- Mixed runs need explicit point placement and field/inner-MPI/time-step proposals.
- Molecular runs need explicit mesh/coverage/position and one-way/feedback choice.
- A combined sample is not an instruction to run every stage. Disable unapproved
  downstream execution options (e.g. band_edge_rational's fdtd.enabled) or use
  separated documented APIs. Source-only tools remain source-only.

Reuse the specialist preparation instructions in workflows.md, the audit commands
in validation.md and figure/comparison guidance in comparison-plan.md. Present
physical evidence and recommendations; the user makes the scientific decision.

Before estimating or proposing longer/larger runs, follow the accuracy/cost alternatives table in the selected-language RESEARCH_WORKFLOWS guide. For relevant options report accuracy benefits/risks, resource benefits/costs, applicability, comparison figures and measured versus estimated cost. Human selection precedes new cases.

## Mixed GS

Follow the mixed section of RESEARCH_WORKFLOWS.en.md. Bind every TDDFT
material to its adopted GS in `conditions.tddft_gs`, including `hse-point`
outside the standard catalog. For symmetry comparisons bind the separately
adopted full-k reference in `hse_reference_gs`. Pin all bundle files.
Use the reviewed `launch_argv` for every start, resume and retry.

## Launch routes

Follow status. Never bypass a stop.
- Direct runs use `record-attempt` with observed state
  `started|not_started|completed|failed|unknown`. For mixed runs `launch-mixed`
  records start and PID. Check outputs before recording the outcome.
  `check-mixed-launch` only checks.
- Scheduler jobs use Slurm status or `ingest-scheduler`, never direct launch
  or `record-attempt`. Slurm requires RUNNING and successful queue and
  accounting queries. See the common workflow for timing and allocation checks.
  Recheck an incomplete start receipt once, then ask the operator.
  On `reconcile_attempt` stop polling. Never relaunch or release a disputed slot.

## Recovery

Follow `status.summary.next_actions`. For `review_restart` ask the researcher.
Only consider a live mixed-step retry after all owners rolled back and cleanup
succeeded (`failure_info` scope `coupled`, recovery `retry_step`). Stop on uncertainty.
For a new job use a fresh request and the confirmed `retry` (fresh inputs) or
`resume` (verified checkpoint) budget. See RESEARCH_WORKFLOWS for source checks.

## External electronic solver connection

For a user-supplied electronic solver, use the [staged connection workflow](lmc-connection.md#stage-the-external-electronic-solver-validation) alongside the relevant crystal/mixed research task. Preserve official regression verdicts, the reviewed GS, zero/weak-field controls, prescribed-field/live comparison and bidirectional pilot as distinct evidence. Reuse saved observations; explicitly record a pending comparison and any accepted deviation before proposing a further run. Record native GS and producer/live runtime inventories in the three external solver JSONs, and use the GS-only Harness for external GS review and the mixed Harness for the coupling stage. The offline `external_solver_sample --mock-harness NEW_STUDY` exercises the complete record and review path with synthetic data.

## Coupled energy diagnosis

For mixed, external-code and native field/matter pilots, follow the [saved-observation energy workflow](lmc-connection.md#diagnose-coupling-energy-from-saved-observations) before proposing production. Saved-data analysis may proceed without a new calculation stage. Record energy-functional applicability, incomplete budget terms and evidence in the same notebook.

## Session notebook

1. At session start, use the notebook path supplied by the human or the study's handoff.
   Run `python -m salmonpy.session_notes resume NOTE`. Read the calculation record,
   discussion, decisions, open ideas and handoff. Check the recorded SHA256 and size
   results for references and retained figures. Report missing or changed items.
   If several notebooks match, ask which study to resume. For a new notebook, run
   `python -m salmonpy.session_notes start --title TITLE --purpose PURPOSE` and
   preserve the printed path for the next handoff.
2. At each milestone, append to that same path with
   `python -m salmonpy.session_notes add NOTE CATEGORY --title TITLE`, passing
   the entry text on standard input. Record conditions and run identity, outcomes
   and their evidence, and the reasoning behind decisions. Identify actual runs,
   synthetic evaluations and untested hypotheses using `--basis`.
3. Record ideas as they arise using the `idea` category. Include the goal, proposed
   change and how to test it. Reuse the printed ID with `--idea-id` and use
   `--state` to record the later decision and its reason.
4. Use `report --session-note NOTE` on the research harness to append an evidence
   report. Use `session_notes attach NOTE FILE --title TITLE` for source files
   and add `--figure` to retain a copy of a supported image. Keep the notebook
   and its sibling `.assets` directory together.
5. At handoff, append confirmed results, unresolved questions and the next
   proposed action. Share the notebook path. Continue to consult harness status
   for confirmation and execution eligibility.

**Incident field.** Check both faces of each transverse axis. With lateral PML/PEC or unknown illumination, verify the local waveform before coupling. Periodicity alone does not certify unit gain. For incident normalization remove matter and induced currents only. Keep the source, grid, boundaries, PML, time step, probe, sampling and window fixed. Compare amplitude, phase and spatial uniformity across the target. Use the measured peak max|ê·E_vac(t)| for linear polarization or the matched complex spectrum within the excited band. Record the trace, units, nominal scale and ratio. Repeat after changes. A source-off self field or structure-only background cannot supply this reference.
