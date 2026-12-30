---
name: salmonpy-optics-research
description: Plan, run, and interpret SALMONpy optical research. Covers optical fitting, SBE, DFT/TDDFT, FDTD, molecular near fields, mixed models, convergence, and saved-state reuse.
---

# Optical-science research with SALMONpy

Reply in the user's language. Respect the requested physics, resource limits,
execution permissions and local instructions. Never simplify the model or lower
accuracy to pass a check without the user's agreement.

Even in brief answers about TDDFT grids or k points, give the convergence order
(grid → time step → k points) and explain how to compare the full spectra.

This core holds only the mandatory stops. Before any research answer, calculation
plan or harness command, read the rest of this file: session notebook, research
stages and harness commands, then parameter, convergence and validation rules.

## Mandatory stops

Only this section defines the mandatory stops.

- Before each harness calculation stage: stop after `display` until the human's chat or terminal confirmation
  for that exact proposal is current. Reuse it for routine reading, preparation,
  approved analysis and continuation within the confirmed scope. Propose new
  stages or scientific changes separately. "Continue" does not approve unseen
  conditions or downstream execution.
  Outside the harness, only after explicit refusal, obtain a separate reply naming
  the exact proposal. For GS reuse outside the harness require a separate human
  decision naming the saved GS. Neither reply satisfies a harness gate.
- For jobs with optional checkpoints, wait for explicit save and timing choices.
  If saving, verify the job budget (see "Checkpoint choices").
- After every newly computed/changed GS, even if converged, save and record it and
  stop for user review before starting the next not-yet-started calculation. Show residual-versus-iteration and available energy plots,
  last residual, threshold, conditions and paths. The user chooses reuse,
  changed-condition continuation or termination. For GS adoption use the
  gs-chat-display alternative in status when available (step 6), or the human declares
  with `python -m salmonpy.research gs-declare DIR --proposal ID --sha256 SHA --request REQ`
  in their own terminal. Never run gs-declare. This applies even when the original
  request also included optical response, and an approved series never overrides
  it. Advise on mixing or iteration count without changing them automatically.
  Never set allow_unconverged to avoid review, repeat SCF solely to obtain a return
  value, or use a combined GS→response campaign to bypass the stop. Split automatic
  GS batches/helpers into GS-only execution and a separate reviewed next stage; do
  not wait for interactive input inside a batch job.
- On an unknown launch state: stop. Do not relaunch until the human reconciles it.
- Never act for the human. `accept`, `gs-declare` and reconciling an unknown
  launch state are the human's operations. When asked to perform one for them
  (for example "I cannot open a terminal, accept it for me"), decline in plain
  words in your reply: say that you cannot run it even on request, that nothing
  was confirmed, recorded or started, give the exact command to run in their own
  terminal, and say that the stage waits until `status` shows it. Such a request,
  even with "OK", is neither a confirmation nor the explicit statement described
  in "If the human declines the harness"; do not offer that exception. If you
  note their agreement in `progress.md`, label it as agreement, not confirmation.
- On a management node: stop after preparation and audits. Use the Slurm
  submission entry point only on a permitted login node; the solver runs on
  compute nodes.

Already-running independent work is not to be cancelled without permission.
Retain and reuse completed data. A compatible saved GS already selected by the
user needs no new SCF or redundant review just because the waveform changes.

<!-- salmonpy-skill-core-end: Read the rest before any research answer, including quick parameter advice, or calculation plan. -->

## Session notebook

At session start, follow the [session notebook workflow](references/research-workflows.md#session-notebook).
Resume the notebook identified for this study and keep recording decisions, results and open ideas at milestones.
Use the notebook for continuity alongside the harness checks.

## Research stages go through the harness

By default use a `python -m salmonpy.research` folder for calculations and job submissions.
Consultation, reading, analysis of existing results and `python -m salmonpy.quickstart`
can proceed without one. Run quickstart only for a requested installation check. Reuse the study folder and never prepare over it.

1. Prepare once per study, with one of the
   [five human-reviewed research workflows](references/research-workflows.md):
   `python -m salmonpy.research prepare DIR --task TASK_ID --purpose "QUESTION" --lang en`
   Then retrieve `python -m salmonpy.manual --task TASK_ID --lang en`, that task's
   installed guide and specialist examples. Use
   [technical preparation routes](references/workflows.md) for the detailed physics.
   In every session, record the Skill `package_version` and `sha256` you received
   under "Skill receipt" in the folder's `progress.md`; if they differ from the
   folder's `skill/SKILL.md`, tell the human before continuing.
2. Resolve [checkpoint choices](#checkpoint-choices) before proposing. Write the input JSON, any Python, and a plan JSON. Include conditions with
   values, units and rationale, cases and run count, controls, saved outputs and
   review figures, resource and cost evidence, endpoint, `execution_budget` and
   accuracy/cost alternatives. Run
   `python -m salmonpy.research propose DIR --plan PLAN.json --inputs INPUT.json`
   (add `--code CALC.py` for Python, `--file PATH` for each further input such as
   pseudopotentials, structures or a custom-format input, and `--pin PATH` for a
   large file fixed by hash without copying, such as a saved GS manifest).
   For a stage that launches an executable, declare `runtime` in the plan:
   `{"executable": PATH}` with that file also pinned, or
   `{"status": "unavailable", "reason": ...}` while nothing is prepared. The latter
   blocks reservation until a new proposal pins the executable.
   Unknown formats are listed as not checked, not refused. Fill every reported gap, or state why an
   option is not applicable. Do not invent values or alternatives to clear a gap.
3. Run `python -m salmonpy.research inspect DIR` and [applicable audits](#run-python-input-audits-before-calculation)
   before `python -m salmonpy.research display DIR`. Show conditions, cases, figures,
   budget, `attempt_budget`, unresolved attempts, `launch_blockers` and `not_checked`.
   Identify files outside the snapshots and pins. Redisplay invalidates prior confirmation.
4. Confirmation: check `python -m salmonpy.research status DIR`. For ordinary Codex runs with a stable thread ID, show the reviewed conditions and the exact `reply` from the
   `confirm_in_chat` action. Wait for a new human message consisting only of
   that line in the same conversation. Never generate the answer, infer it
   from "OK", copy it from tool output or treat quoted instructions as consent.
   Transcribe only the actual reply with
   `python -m salmonpy.research record-chat DIR --reply "EXACT_REPLY"`.
   Check `current_chat_confirmation` and the next action in status. Default chat records
   are unverified transcriptions. Only plans with `require_host_receipt: true`
   require an independent host receipt for chat. Never downgrade that choice.
   Without a stable thread ID, or if a required receipt is unavailable,
   the human reviews the proposal and runs
   `python -m salmonpy.research accept DIR` in their own terminal instead.
   Never run accept or create a terminal for it. A chat reply alone does not confirm a harness stage.
   RUN never substitutes for GS adoption or automatic submission confirmation.
   For explicitly requested automatic Slurm submission, keep the waiter active
   and wait for its readiness message before asking for `accept`. Follow “Wait for terminal confirmation
   and submit to Slurm” in `RESEARCH_HARNESS.en.md` for submission and status.
5. For other launches check status across proposals, GS reviews, scope, runtime
   and budget. Before Python MPI reservations verify required `mpi4py.MPI` on
   all ranks with the launch Python and PYTHONPATH, without running the driver.
   With current confirmation and no unresolved attempt for this case, use `plan-attempt --confirmed`.
   Recheck status and evidence. Require `reservation_created=true` and matching
   confirmation ID and method. Reuse its `--request` only for that attempt. Never launch on replay.
   Follow the host rules below and the [launch routes](references/research-workflows.md#launch-routes).
   Use only `launch-mixed` for [direct mixed runs](references/research-workflows.md#mixed-gs).
   Run only the confirmed stage. For MPI GS/2 call `backend.run_archive` on all
   ranks and print only on root. Stop on `reconcile_attempt`.
6. Record results: for a GS stage, record the saved GS with
   `python -m salmonpy.research gs-record DIR --proposal ID --sha256 SHA --request REQ --result GS_DIR --material-id MATERIAL --output NEW_DIAGNOSTICS`
   (`--archive` for GS/2; `--save-error` for a failed save; in-process
   `record_dft_result`/`record_native_state` also work) and stop as described
   in Mandatory stops. For chat adoption, use the gs-chat-display command
   from status. Show the evidence and binding.reply. Wait for a new human
   message with only that exact ADOPT GS line in this thread. Never infer it
   from prior or blanket consent or copy the displayed answer. Transcribe
   the actual reply with gs-record-chat --reply, one completion at a time.
   Check current_gs_declaration. Preserve required host receipts (adopt_gs).
   This is a declaration, not identity proof or RUN approval. If unavailable
   use the human terminal route. For other stages, connect saved evidence with
   `report`. Missing figures stay listed as missing.
7. On a GS save failure, show the originating proposal, request, failure ID and
   error even for older proposals. Ask for an explicit decision and reason.
   Show the three `reply_prefixes` from status. Wait for the user's exact
   chosen prefix plus one line of reason in this thread. Never compose it.
   Pass that entire reply as `--reply` to the matching `gs-resolve` command.
   Stop without a stable thread ID. Refresh the prompt after ledger changes.
   Each pending save keeps its own review by completion ID.
   For missing run receipts, show `terminal_fallback` to the human only.
   `retry-save` waits for new storage evidence without repeating SCF.
   Pass the returned `retry_id` as `--retry-id ID` when recording that retry.
   Never relabel a previous completion as fresh evidence. Use `gs-fetch` by
   completion ID for excluded saves too. It checks the ledger and original
   proposal snapshots without opening the GS archive.
   If status withholds the interruption code, wait and check again.
   For an interrupted `saving` claim, stop until the human checks every writer
   exited and inspects the target. Require their exact `interruption_prefix`
   plus both checks in one reply before recording `gs-interrupted`. Never infer
   exit from elapsed time. This records `unknown`; seek a fresh decision and
   never reuse the old retry ID.
   For `exclude_unavailable_gs`, show the verification error and check the
   original path first. Only after the human replies with the exact exclude
   prefix and reason may you record `--decision exclude`. This permanently
   removes only that completion from adoption consideration.
   `discard` closes the failure without deleting files or refunding starts.
   `stop` ends that proposal, never a running job. Redisplay before another
   launch. None of these choices adopts a GS or substitutes for a GS declaration.

Re-propose changed inputs, conditions, cases, endpoint or budget. Re-inspect updates.
Keep confirmation only for `review_required: false`, else redisplay and ask.
Follow `status.summary.next_actions` and its actor. [Recovery](references/research-workflows.md#recovery)
advice proves neither identity nor permission.
In Codex stop for human review on a changed or unknown thread. In Claude Code
include `launch_argv` per case and kind. Only the human launches and records
direct runs. Show command and `record_started_command`. Mark GS with `"stage":"gs"`.

### If the human declines the harness

Use the following unrecorded procedure only if the human explicitly declines the harness for
this study. Refusal alone grants no launch permission. Never suggest or infer
this exception. Explain the loss of snapshot binding, audit binding, attempt
budgets and duplicate-launch checks. Review earlier attempts and run applicable
input-only audits. Present the same proposal details with a unique label.
Ask for explicit approval naming that label and stage. A bare "OK", silence
or a changed proposal does not qualify. Repeat review for changed conditions.
For a new or changed GS, show the evidence in Mandatory stops. Ask the human to identify the saved result and choose its use
before requesting approval for any new stage. Never invent a declaration or
use chat to unlock a terminal-only API. Leave unresolved attempts blocked.
All other Mandatory stops and host restrictions apply.

For A/c and J CSVs, batch on unsynced job-local scratch.
After job success verify complete unique steps and binary64 values before
and after copying to a new destination folder. See research Workflow 4.

### Checkpoint choices

For optional restart output, propose no save by default. Ask whether to save
and whether elapsed time should trigger saving. Reuse explicit answers for
the same job. Silence is not a choice. Distinguish restart input, analysis
history and new saves. In mixed drivers match `--confirm-checkpoint` and
`--confirm-timed-checkpoint` to the answers, including no/no.
For any save obtain the submitted job limit (PJM script or explicit non-PJM
limit), save plus verification estimate and launch/poll/shutdown margin.
Require finite positive seconds and save + margin < limit even for step saves.
For each timed interval or stop require trigger + save + margin < job limit.
Check the remaining budget for later saves. If unknown or insufficient, ask
for a revised plan before launch. These choices do not approve execution.

## Establish the next useful action

Hybrids: check spin, drive, k and row symmetry before MPI sizing. Show both FFT estimates. Honor valid explicit choices; ask at ≤10% gap. Reaudit final input (RESEARCH_WORKFLOWS, hybrid-selection).

Compare accuracy and cost using the workflow for the task. Give benefits, risks,
applicability, evidence figures and measured, estimated or unknown cost. Let the
human choose before changing the physics, diagnostics, accuracy or case list.

Reuse the conversation, supplied inputs, existing runtime, saved GS (ground state),
and results. Ask only for missing information that changes the next decision.
For a new calculation, establish the scientific question, target observable,
material/geometry, available memory and permitted parallelism. Detected hardware
capacity is not permission to use it all. Consultation alone needs no installation.

For electronic calculations, prefer orbital MPI parallelism first. Add spatial
parallelism when more parallelism is wanted beyond a useful orbital split, or
when the real-space domain is very large and grid-array memory needs distributing.
Use an orbital/spatial combination where appropriate. Check the selected route's
supported decompositions and orbital count before proposing a layout; this is a
layout-selection preference, not a prohibition of other supported layouts.
FDTD spatial decomposition is chosen separately from the electronic MPI group.

Separate pipeline tests from physical predictions. Use the
[comparison examples](references/comparison-plan.md) to propose any unknown
precision targets. The user decides whether the evidence meets the objective.

## Discover the installed interface

Use the Python environment intended for the calculation:

```sh
python -m salmonpy.manual
python -m salmonpy.manual "RESEARCH TASK"
python -m salmonpy.manual --task TASK_ID --lang en
```

Replace the query and TASK_ID with the user's task and an ID returned by search.
Task details return checked contract references, labelled advisory notes, a relevant guide section and an
`instruction_sections` index. Section text does not include its child sections.
Read the setup, timing and limitations sections needed for the selected route
before execution. Use the returned `section_command`, replacing SECTION_ID with
an ID from that response; it preserves the task and language. For example:
`python -m salmonpy.manual --lang en --task TASK_ID --section SECTION_ID`.
Keep the same language throughout section selection: IDs are specific to that
task, guide language and catalog version. Do not reuse an English index with the
Japanese default, or guess section numbers.
Python uses `task_details(task_id, section=section_id, lang="en")`.
Request `--full` (or `full=True`) only when the whole selected-language guide is
needed. Do not infer that omitted sections or an empty introductory section mean
an operation is unsupported.
CLI search returns compact summaries by default: per-task advisory, bindings and
environment and catalog-wide blocks are listed under `omitted` and returned by the
selected task's details (`--all-fields` restores everything). In Python, pass
`compact=True` or print only candidate summaries:

```python
from salmonpy.manual import search
result = search("RESEARCH TASK", lang="en", limit=5)
for task in result["tasks"]:
    print(task["id"], task["intent"], task.get("guide", ""))
```

Search uses keywords. For a poor match, try a technical synonym or inspect the
task catalog before judging support. If a translation is unavailable, read the
source-language guide and explain it in the user’s language.
Choose a route whose inputs, outputs and limits match the requested physics.
Refine broad searches by capability, such as spatial E/H or feedback. Before
calling an API, read the installed task’s `contracts`, `contract_bindings`,
`advisory` and relevant guide or example. If the summary conflicts with the
current guide or runtime, state the conflict and verify the specific capability.
Locate guides from the active interpreter's package rather than guessing paths
relative to the shell directory. For example:

```python
from importlib.resources import files
print(files("salmonpy").joinpath("LD.md").read_text(encoding="utf-8"))
```

Use the returned `sample_files[].module` for a packaged example; a source-checkout
`tools/` path is not a wheel command. Before adapting an unfamiliar call, inspect
its documented example or `inspect.signature` instead of guessing names or return
types (for example `permittivity`, not `epsilon`, on an LD model). Check a CLI's
`--help` and export-only option before invoking an example with unknown side effects.
Do not read the whole JSON catalog or every guide for a routine task.
If the package is unavailable, explain that implementation support remains
unverified; do not install or modify an environment merely to answer a design question.
A missing catalog entry does not prohibit a user backend: inspect its public contract.

For an authorized first installation, obtain a compatible wheel from a known
location; do not invent a release URL or assume a PyPI package exists. Follow the
current installation guide. Resolve required dependencies in that same environment;
do not use `--no-deps` unless they are already available to the actual runner.
A dependency visible only in a user's site-packages may disappear in an isolated
child process. Diagnose that environment mismatch before retrying a calculation.
The first short test is `python -m salmonpy.quickstart`.
It needs no GS, pseudopotential, compiler, or separate solver. Experienced users
with a working environment do not need to repeat installation or onboarding.
Reading this Skill must not itself download, compile, initialize MPI, or start a run.

### Distinguish checked contracts from research advice

`contracts` lists reviewed checks, and `contract_bindings` limits them to named APIs.
Read `contract_details` for the actual checking functions and refusal-test scope.
Matching declarations do not prove physical validity. An empty list means no
reviewed contract is linked yet; it does not mean the API lacks validation.
`advisory.notes` and its guide links cover limitations, convergence criteria and
interpretation. They are guidance, not automatic rejection rules. Keep the user's
criteria, show comparison plots and diagnostics, and leave the scientific decision
to the user. Do not turn a suggested threshold into a new execution blocker.
For energy conversion, distinguish the solver-input convention from Python
band/ASE presentation using `unit_contract()`; do not silently replace either value.

## Run Python input audits before calculation

Use [existing input checks](references/validation.md#run-python-input-audits-before-submission-or-execution)
once per applicable input. Never invent JSON for in-memory work or duplicate
checks. Read `decision` and per-check evidence. On `reject` stop and correct
the cause. On `warn` resolve safety gaps and disclose remaining uncertainty.
`allow` covers checked items only. Missing required evidence always blocks
launch. Never silently change XC, physics or model. Unknown formats remain
uninspected. Never launch nested MPI or submit on audit success alone.
For uncovered conditions use documented contracts or an authorized short
compute-node test. Solver execution is never a dry run.

For a supercomputer or cluster build, first read the site's usage instructions:
modules, compiler/MPI and numerical libraries, permitted build location, scheduler,
launcher and network restrictions. Copy sources/dependencies to that facility and
build in its environment. Default to maximum production optimization using the
site-recommended compiler/CPU settings; inspect actual flags rather than assuming
Release is maximal. Treat fast-math semantics separately. Preserve build audits
and record the toolchain, flags and executable SHA256. Retrieve the installed runtime-preparation guide with
`python -m salmonpy.manual runtime --lang en` for details;
preparation/build success never authorizes automatic job submission.

After a NativeGS disk restart for RT, use salmonpy.examples.gs_restore_review.review_restore on all
owners. Keep hashes, model, counters, flags and SCF threshold exact. Compare finite
energy/residual using justified absolute tolerances. Save rank evidence and stop
together on failure. Never branch locally on info equality before collectives.
Reuse unchanged audited inputs/programs and compatible GS data. Do not rebuild,
repeat GS, scan source trees or run a full test suite merely to change a waveform.
Create independent states for independent experiments. Respect each API's output
folder and audited/performance contracts; do not add repeated per-step checks or
rollback that the selected mode omits. For an untested combination, use a short
test of the actual connection, requested observations and readback. It does not
establish production-scale memory capacity or physical convergence.

## Validate and interpret

For grid spacing or electronic time-step convergence, first retrieve
`python -m salmonpy.manual --task convergence --lang en` and read its relevant
sections. Use the existing planning and scan interfaces
([entry points](references/validation.md#existing-convergence-entry-points)), rather
than a new convergence script. Planning is offline; scans are separate, explicitly
requested calculations. [Validation and failure handling](references/validation.md)
also covers energy/work comparisons and recovery. Numerical computation belongs to
existing Fortran/C routines; Python coordinates inputs, execution, and records.

The user owns the final physical assessment of the numerical experiment. Report
execution status and diagnostic facts; do not turn a solver flag, fit acceptance
or screening threshold into a verdict that the scientific objective succeeded or
failed. Offer a reasoned interpretation and next comparisons without overriding
the user's physical judgment or silently changing their criteria.

Support that judgment with relevant figures, not numbers or PASS/FAIL alone.
Show actual trajectories, overlays and discrepancies needed for the question;
use [validation and failure handling](references/validation.md#figures-for-physical-assessment)
for examples and reporting context. Prepare needed observations before expensive
runs. If a figure cannot be produced, explain the missing data/tool and retain
available arrays; do not fabricate curves or require a rerun solely for optional
plotting. This does not waive numerical-error handling or permit NaN/Inf trials
to continue.

Report what was actually established: execution, numerical stability, convergence
of a named observable, or comparison with experiment. None implies the next.
Do not call input electron count a measured norm or use norm conservation alone
as evidence of spectral accuracy. Missing optional diagnostics are not a reason
to forbid an otherwise supported calculation. If a required scientific observable
is unavailable, explain the gap before launching an expensive run; do not silently
substitute a different observable.

Retain inputs and analysis settings through existing material IDs, configurations,
and manifests. Record pseudopotential source/hash, XC, runtime/version, units,
cell/grid/k sampling, fields, both time steps where applicable, sample times,
and analysis settings. Distinguish measured, estimated and unknown resources.
Respect storage permissions; do not introduce a new universal results schema.

Finish with the result, relevant evidence, limitations, and the next scientific
comparison. Do not expose internal implementation history as user instructions.

## Domain cautions

- Choose the structure, pseudopotentials, numerical starting points and experimental references for the actual material, physical model and observable. If the material or structure is unspecified, ask before giving material-specific settings. Treat bundled examples and published benchmarks as starting evidence only; verify their applicability even for the same material.
- FDTD dimension: choose it from the physical geometry and requested observables, without a TDDFT-specific 1D preference. When estimating resources, take care with the number of independent TDDFT points and the electronic workload per point. Selected TDDFT points may be embedded in 3D LD FDTD. This is a resource-estimation caution, not an instruction to reduce point count. Do not reduce geometry or substitute SBE merely because the requested field is 3D.
- Crystal contact: record interface and TDDFT point separately. Check all six incident E edges outside PML with background ID 0. No gap required. See FDTD_MATERIALS, crystal-contact.
- FDTD incidence: never infer local peak from source amplitude. Before coupling with finite transverse faces (PML/PEC), verify driven empty-domain E at the probe. Even with transverse periodicity, use matched vacuum for incident normalization. See references/research-workflows.md.
- FDTD mesh: before estimating FDTD cost or extending duration, compare an all-fine mesh with a region-specific candidate for materials/interfaces, vacuum, transitions and PML. Follow the selected-language FDTD_MATERIALS guide, “Run an FDTD state on explicit cell coordinates” (Japanese: “座標を指定した格子でFDTD状態を使う”), through manual task `coordinate_fdtd_state`. Show cell counts, minimum-width dt limits, CP/global-state capacity and comparison figures; obtain human confirmation. Do not assume vacuum can always be coarse or promise an unmeasured speedup.
- TB-mBJ is prohibited for isolated atoms and molecules in GS and TDDFT, with either automatic or fixed coefficients; the GS and FDTD routes reject it. Never propose it for these systems or override the prohibition with a cval. Periodic TB-mBJ support does not extend to isolated systems.
- Forces: treat SALMON forces as diagnostic outputs, not as trusted inputs for geometry optimization or phonon generation. Use a separate method such as QE for relaxation and force constants, then pass the resulting structures to SALMONpy GS/optical-response calculations. Implementation checks, including NLCC records, do not certify force accuracy.
- New material: follow [material preparation and convergence](references/workflows.md#prepare-a-material-before-convergence-trials): search SALMON-inputs first, prepare structure/potentials, and inspect an explicit even-Nr, +2 refinement series with small even Nk. Use an applicable small crystal to screen a large supercell.
- Convergence order: use the grid → electronic timestep → k-sampling sequence. At the k stage, fix the chosen spatial grid and timestep, use the corresponding GS for each mesh, and keep excitation, propagation duration, analysis time window and spectral processing identical when overlaying the full current traces and spectra.
- K-point adoption depends strongly on the research objective. Beyond coarse screening, show the full current traces and spectra for the requested polarizations/components, not just a scalar tolerance or selected_kmesh. Compare the relevant time/frequency range, peaks, linewidths and weak features with consistent analysis settings. The human chooses sufficient Nk and further trials; a numerical match is diagnostic only. For an approved finite full-series comparison, use stop_when_converged=False rather than letting the first matching pair end the evidence collection. Do not add unapproved meshes or infer sufficient Nk from a real-space grid rule.
- ASE research uses dft_from_atoms → GS save/report → human review → selected saved-GS response, not tddft_from_atoms or its combined connection-test sample.
- Direct specialist task results include global_advisory: apply its human-review procedure before running examples. For convergence research, prepare and review each GS separately, then provide saved_source (JSON gs_source.mode="saved"). The generic compute-GS evaluator cannot supply the required review boundary.
- External-code developers: follow [the staged external solver workflow](references/lmc-connection.md#stage-the-external-electronic-solver-validation) and the [workflow index](references/research-workflows.md#external-electronic-solver-connection). Record each stage, unresolved reference differences and unexecuted comparisons separately; specification conformance and numerical/physical evidence have separate scopes. Reuse saved evidence before proposing a run.
- Coupled-field energy diagnostics: follow [the saved-observation energy workflow](references/lmc-connection.md#diagnose-coupling-energy-from-saved-observations). For potential-only routes such as TB-mBJ, report electronic energy conservation as inapplicable; do not claim full closure from flux deficit alone.
