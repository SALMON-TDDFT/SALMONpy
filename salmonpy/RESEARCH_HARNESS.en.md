# Collect research inputs, comparison plans and static audits

`python -m salmonpy.research` stores the installed Skill, comparison proposals,
explicit input snapshots and static audit results. It starts no calculation.
**Offline preparation, chat replies and terminal operator declarations are connected. Verified
host confirmation and execution adapters are not implemented.** `execute` returns
an error. Passing audits, review packets and manual declarations are not execution permission.

For calculation stages of research, this is the entry point. Follow "Research
stages go through the harness" in the Skill for the procedure and "Mandatory stops"
for stops and confirmations. This page specifies the commands and records.

## Prepare

Read the full installed Skill and the relevant Workflow first. Copying the Skill
is not evidence that an AI has read it.

```sh
python -m salmonpy.research prepare NEW_RESEARCH --task research_crystal_workflow --purpose "Observable and comparison question" --lang en
python -m salmonpy.manual --task research_crystal_workflow --lang en
```

Other Workflow tasks are `research_gs_workflow`, `research_optical_fdtd_workflow`,
`research_mixed_workflow` and `research_molecular_workflow`. Preparation supports
navigation to all five; it does not execute any of their calculation routes.
The research folder receives the Skill, the selected Workflow (`workflow.md`), a
procedure `README.md`, editable `comparison-plan.md`, `progress.md` and `site.md`,
an unadopted input template (`inputs/`) and the record `research.json`.
Use a new directory. Existing projects are not overwritten; reuse the existing
folder for the same study. The former `skill prepare` subcommand was merged into
this command and has been removed.

## Inputs and comparison plan

Prepare the actual JSON input and optional Python source, plus a separate JSON
comparison plan. This is a format illustration, not adopted numerical conditions:

```json
{
  "conditions": {"description": "Concrete material, grid, waveform and time-step settings"},
  "cases": ["comparison case identifier"],
  "resources": {"description": "Permitted parallelism, memory, duration and evidence"},
  "endpoint": "Saved outputs and stage endpoint",
  "comparison": {
    "accuracy": {
      "fixed_and_changed": "Fixed and changed conditions",
      "benefits": "Accuracy benefits",
      "risks": "Disadvantages and remaining error",
      "applicability": "Applicable conditions",
      "cost": {"kind": "unknown", "basis": "Missing measurements and how to obtain them", "source": "Evidence or unavailable"},
      "figures": [{"quantity": "observable", "x": "horizontal axis", "y": "vertical axis", "reference": "control"}],
      "criteria": {"status": "undecided", "description": "Criterion proposed for human judgment"}
    },
    "lower_cost": {
      "status": "not_applicable",
      "reason": "Specific reason a cheaper option would be unsuitable",
      "applicability": "Scope of that judgment",
      "uncertainty": "Remaining unknowns"
    }
  }
}
```

A normal lower-cost option uses the same fields as `accuracy`. Cost `kind` is
`measured`, `estimated` or `unknown`. Criterion `status` is `proposed`, `accepted`
or `undecided`; `accepted` is a supplied description, not a verified human decision.
Filling fields with boilerplate does not establish scientific correctness.
The current milestone has no human-confirmed comparison-waiver operation.

```sh
python -m salmonpy.research propose NEW_RESEARCH --plan comparison.json --inputs input.json --code calculation.py
python -m salmonpy.research inspect NEW_RESEARCH
python -m salmonpy.research display NEW_RESEARCH
python -m salmonpy.research status NEW_RESEARCH
```

For direct `plan-attempt` reservations, only the same Codex thread can receive
`launch_or_release` guidance after the other checks pass. The ledger stores a
SHA256 digest of `CODEX_THREAD_ID`. Missing or changed IDs and legacy reservations
require human reconciliation. Conversation IDs do not prove authorization.

For direct reservations made under Claude Code (`CLAUDECODE` set), a human
launches and records even a confirmed stage. Include the per-case, per-kind
argument list in the reviewed plan, for example
`"launch_argv":{"reference":{"initial":["/path/to/launcher","input.json"]}}`.
Only the human runs the `launch_and_record` action's `command`. Never repeat a
start. Stop if uncertain. If null, consult the reviewed procedure without
guessing. After observing the start, replace REF in `record_started_command`
with evidence. Record the outcome using the same request. Use `not_started`
only to cancel an unused reservation. After completion in a GS project,
continue to `gs-record` and stop for human review.

When present, `launch_argv` must map declared cases to attempt kinds
(`initial`, `resume`, `retry`) and then to arrays of printable strings with a
nonblank executable. Empty mappings are invalid. The confirmation summary
shows each command in full. Use the exact canonical absolute path of the pinned
`runtime.executable`. A direct match differs from an argument match for mpiexec,
mpiexec.hydra, mpirun, srun or orterun. Other commands show “Not verified”.
There is no PATH lookup or proof of what a launcher will execute. Changes to
pinned files still prevent confirmation.

Declare GS explicitly with `"stage":"gs"` or `"stages":["gs","response"]`
in the plan or its `conditions`. Only then do crystal proposals warn that
`gs-record` requires a separate `research_gs_workflow` project. Descriptions
mentioning saved GS inputs do not trigger this warning.

The `summary` in `status` is an advisory orientation derived from the records
(`advisory: true`). It returns the latest proposal ID, SHA256, audit status and
comparison gaps (`latest_proposal`), whether the shown packet is current
(`displayed_current`), the confirmation flag, unresolved attempts, each GS save
with its declaration flag (`gs_saves`), `attention` notes and `next_actions`
(`actor` `ai` or `human`, `action`, an example command and a reason). Unresolved
attempts and saved GS awaiting review come first; otherwise it names the first
missing record in propose → inspect → display → record-chat / accept → plan-attempt --confirmed order.
AI never performs a `human` action (`accept`, `gs-declare`, attempt
reconciliation). The summary checks and enforces nothing: each command decides
its own preconditions, and stops follow the Skill's "Mandatory stops". A relocated
copy only points back to the original folder. A reservation does not prompt launch until the current
packet is displayed and confirmed. The human reconciles reservations tied to an
older packet. `solver_started` reports whether the harness itself starts a solver.
Check the attempt ledger and actual launch evidence for external solver state.
GS recording, operator review of saved GS, and attempt reconciliation take precedence
over launch advice. Pending review of an earlier saved GS uses its original proposal
ID and SHA256. A review declaration grants neither adoption nor execution permission.

Omit `--code` if there is no Python source. `propose` copies only the explicitly
supplied files into a new hashed snapshot. Later edits to originals do
not modify it. Submit another proposal and inspect it for changes; older proposals
remain in the record.

Files other than the input JSON can be fixed in two ways, each repeatable:

```sh
python -m salmonpy.research propose NEW_RESEARCH --plan comparison.json --inputs input.json --file Si_rps.dat --file structure.cif --pin /scratch/gs/ground-state.json
```

- `--file PATH` copies a pseudopotential, structure, custom-format input or similar into the proposal's `files/` and records its hash. Duplicate names and hidden files are refused.
- `--pin PATH` fixes a large file by resolved path, size and SHA256 without copying. For a saved GS, pin its content manifest such as `ground-state.json` or `manifest.json`. Pins are rechecked by `inspect`, `display` and `accept`; a change fails the audit and refuses display, so propose again.

At least one of `--inputs`, `--code` or `--file` is required. A custom-format proposal
without `--inputs` proceeds to display and confirmation: `--file` contents are not
audited and are listed as not checked. The packet shows `files` and `pins`, and both
enter the case key, so files with different contents count as different cases.
Only listed files are fixed; other files the calculation reads are neither fixed nor checked.

#### Declare the executable in the plan

For a stage that launches SALMON or another executable, add `runtime` to the plan JSON.
Only two shapes are accepted; `propose` refuses any other and records nothing
(check: `research._check_runtime`).

- `{"executable": "/path/to/salmon"}`: pin the same file with `--pin`; an unpinned
  executable is refused. Because it is pinned, `display` and `plan-attempt` refuse
  once the file changes or disappears.
- `{"status": "unavailable", "reason": "not built yet; the human decides later"}`: records
  that nothing is prepared. The packet's `launch_blockers` contains
  `runtime_unavailable`, `plan-attempt` refuses to reserve, and the `status` summary
  names the human preparing the executable (`provide_runtime`) instead of confirmation.
  Once it exists, propose again with `runtime.executable` and `--pin`; the changed
  proposal needs fresh confirmation.

Plans without `runtime` behave as before and the executable is not checked. Audit the
executable separately (for example `python -m salmonpy.runtime check-input`).

`inspect` uses `preparation.check_job` for static syntax, direct MPI guards, explicit GS contexts
and finite JSON values. It does not audit dependencies, structures,
compiled features or saved-GS compatibility, and does not infer dynamic references.
Choose additional applicable audits from [input preparation](PREPARATION.en.md)
and the selected Workflow. Checker identity covers the Python implementation and
major/minor version, SALMONpy sources loaded before or after the check, and bundled
optical material and pseudopotential catalogs. Patch versions are excluded.
Reinspection reports differences in `reaudit.changes`. Equivalent targets, checks,
errors, unchecked items and guidance preserve the review packet and link changed
audits through `reaudit_links`. Substantive changes require a new review.
Existing evidence can still be reported with a stale audit status.

`display` detects missing comparison explanations, a failed/stale audit and changed
snapshots. It returns a review packet identifying the exact proposal and audit.
This is not host confirmation of screen display, full reading or human acceptance.
Read `not_checked` and present unresolved items to the human. Scientific convergence,
cost estimates and acceptance criteria are not automatically judged.

## Confirm an ordinary run in chat

In Codex with a stable thread ID, after `display` show the proposal and the exact
`reply` from the `confirm_in_chat` action in `status` → `summary.next_actions`.
Only if the human replies with that line alone in this conversation, transcribe
their actual message using `python -m salmonpy.research record-chat DIR --reply "EXACT_REPLY"`.
Redisplay and ask again for changed inputs, proposal, audit findings or attempts
while waiting. Redisplay invalidates both chat and terminal calculation confirmations. Check
`current_chat_confirmation` and next actions before `plan-attempt --confirmed`.
Only a new reservation returns `reservation_created=true`. Never launch on a replay.
Plain `plan-attempt` models counters only. Transcription cannot verify origin
or launch a solver. Use the terminal fallback below when requested. Automatic
Slurm submission requires terminal confirmation. GS review is separate from RUN.

### Chat declaration for one saved GS
Use gs-chat-display from the gs-declare action in status. Show conditions, residual plots, paths and binding.reply.
Wait for a fresh human message consisting only of that ADOPT GS line in this Codex thread.
Quote that actual reply in place of EXACT_REPLY in gs-record-chat. Never convert earlier blanket consent.
Redisplay after ledger changes. Check current_gs_declaration (terminal or chat), not identity or RT permission.
Plans requiring receipts need the independent adopt_gs event with the displayed binding. Otherwise use terminal fallback if chat is unavailable.
Keep legacy skill copies and records intact. Read current instructions and inspect the latest proposal again.
Report version/hash differences to the user and append the new receipt to progress.md. Do not re-run prepare.
For earlier proposals use research_gs_review.declaration_status with the original proposal_id,
proposal_sha256, request_id and completion_id. The summary lists only the latest proposal's GS saves.
Propose changed RT code separately and obtain a new run confirmation.

### Host receipt contract

By default chat is a transcription. It cannot prevent an agent from copying
the prompt without waiting for a user. To require independent evidence for chat,
set the top-level plan field `"require_host_receipt": true`. No publisher is
bundled. If required evidence is unavailable use the human terminal.
Both modes bind reservations to `confirmation_method` and `confirmation_id`;
neither a preview nor an old reservation can inherit another confirmation.
A trusted host must observe the actual human reply to that display, check its
thread and exact text, and publish an immutable UTF-8 JSON object containing
`origin="human"`, `kind="confirm_run"`, a unique nonempty `event_id` and
`binding` equal to the action's `receipt_binding`. Never issue from a tool claim.
The file name is the lowercase SHA256 of the binding encoded by Python
`json.dumps(binding, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2).encode("utf-8")`
plus `.json`. The reader requires a regular single-link file of at most 8192 bytes
in `/var/lib/salmonpy/chat-v1/<effective uid>` (macOS: `/private/var/lib/...`).
All components must be root-owned without group or other write access or symlinks.
Only use this on a trusted filesystem with no delegated write access. Root clients
are excluded. Keep the receipt unchanged while confirmation is needed.
The protected file establishes publisher provenance, not personal identity.
Local research records and an agent with unrestricted code or filesystem access
are outside this control. Outstanding attempts and pending GS work are checked
across proposals. Usage still counts only matching case keys.

## Resolve a failed GS save

Show the error and the original proposal, request and completion ID from
`resolve_gs_save` in status. Ask for an explicit choice and reason, including for old proposals.
`retry-save` awaits new `gs-record` evidence without starting SCF or saving.
`discard` closes the failure. `stop` ends that proposal and requires a new one.
No files are deleted, jobs cancelled, attempts refunded or GS adopted.
Redisplay and confirm before another start. Successful saves require GS review.

Show all three `reply_prefixes` from status. The human replies in the same conversation
with the chosen prefix followed by a single-line reason. Pass the entire reply as
one quoted argument and the exact reason separately. Never synthesize a reply.
A changed project generation requires a fresh prompt. Without a stable conversation ID, stop.
This transcription is advisory and separate from run receipts and terminal GS adoption.
Every saved result still awaiting review retains its own `gs-declare --completion` action
even after a later failure. Only the human may run it.
If a required run receipt is absent or invalid, show the human the `terminal_fallback`
command for their own terminal. Never run it on their behalf.

`python -m salmonpy.research gs-resolve DIR --proposal ID --sha256 SHA --request REQ --completion FAILURE_ID --decision DECISION --reason REASON --reply REPLY`

After `retry-save`, pass the returned `retry_id` to `gs-record` as `--retry-id ID`
or use the Python keyword `retry_id`. Replaying an old completion leaves the retry pending.
The ID binds evidence to a request without proving a physical write.

Native saves and DFT diagnostics claim the retry ID before writing, even across output paths.
A `saving` claim stays blocked after abrupt termination. For `unknown`, check the target and
verify that the writer stopped before seeking a new decision. Never reuse the ID.
An exact replay of an excluded completion returns `state=excluded`, `replayed=true` and
`eligible_for_adoption=false`. The original state remains in `recorded_state` and in the ledger.

Status withholds the interruption code and command while the writer guard is busy or unavailable.
After an interruption the human must check that all writer ranks stopped and inspect `target`.
Only after the human replies in this thread with the exact `interruption_prefix` from status
plus a single line describing both checks, pass the reply and reason separately to
`interruption_command`. Never invent a reply. Any active project writer holding the guard
blocks recovery. An unlocked guard alone cannot prove exit. The outcome becomes `unknown`.
No save, deletion or adoption occurs. Retrying requires a fresh human decision and new ID.

`python -m salmonpy.research gs-interrupted DIR --proposal ID --sha256 SHA --request REQ --completion FAILURE_ID --retry-id RETRY_ID --reason REASON --reply REPLY`

Retrieve existing evidence by ID even when the archive is missing or corrupt. This checks
the ledger, original proposal and input snapshots. Missing or changed snapshots block retrieval.
The command does not validate archive contents. Reserve `gs-record` for new evidence.

`python -m salmonpy.research gs-fetch DIR --proposal ID --sha256 SHA --request REQ --completion COMPLETION_ID`

For unavailable manifests or diagnostics, inspect the reason in `exclude_unavailable_gs`.
Check the original location first. To exclude this completion permanently, the human
replies with `reply_prefixes.exclude` plus a reason. Use `gs-resolve` with `--decision exclude`.
A fresh check rejects exclusion if the evidence now verifies. Exclusion keeps files,
records and attempt counts. Even if the files return, that completion remains ineligible.

## Record a declaration from the human operator's own terminal

An AI must not perform this operation for the human. The human runs:

```sh
python -m salmonpy.research accept NEW_RESEARCH
```

The command checks the snapshots and audit. It shows the purpose, cases and
endpoint, calculation settings and resources, launch blockers, uninspected items,
and alternatives in separate sections. Attempt history and verification hashes
are shown in the detailed review. A short summary of the cases, what confirmation
does, launch blockers and remaining attempts sits directly above the confirmation line.
Press Ctrl+C to cancel if changes are needed. Enter `CONFIRM PROPOSAL_ID PACKET_SHA256` using the
exact values shown. There is no confirmation-text argument, JSON or pipe input.
Noninteractive input/output is rejected. It waits without holding the project lock
and rechecks proposal, audit and presentation identity before recording anything.

A call from an AI tool's shell is refused even on a terminal. The check reads
environment variables that AI tools set in their shells (`CLAUDECODE`, `AI_AGENT`,
`CODEX_SANDBOX`, `CODEX_SANDBOX_NETWORK_DISABLED`); if any is non-empty, nothing
is recorded. A pseudo-terminal from `script` or `expect` inherits them, so that
route stops too. A human typing inside an AI tool (such as Claude Code's `!`) is
also refused; use your own terminal. `gs-declare` behaves the same. The variables
can be cleared, so this is a usability guard, not authentication.

A TTY is not identity verification: an AI can also create a PTY. Host restrictions
on AI tool calls have not been verified. Records explicitly say
`source=manual_operator_declaration`, `human_identity_verified=false` and
`execution_authorized=false`. `current_manual_confirmation=true` only identifies
a declaration matching the current packet. `human_approved` and
`approval_available` remain false. A new proposal invalidates its use as a current
declaration; the historical record remains.

The declaration does not authorize calculation launch, GS adoption, comparison
waivers or additional budgets. Verified host confirmation and execution control
remain separate future stages.

## Export a guard configuration proposal

These commands only print a configuration fragment. They do not edit settings,
start a host or certify that restrictions are active:

```sh
python -m salmonpy.research_host --host codex --print-config
python -m salmonpy.research_host --host claude --print-config
```

The fragment uses the current absolute Python path. Use `--python` to select a
durable installed environment rather than relying on a temporary one. Preserve
existing hooks and separately verify host trust and actual denial behaviour.

The guard inspects Bash request data, never executes its command, and returns an
explicit denial for recognized direct CLI (`accept`, `gs-declare`), simple
shell/env wrappers and literal Python API acceptance calls. It also inspects the
payload of wrappers that create a pseudo-terminal or run a command string
(`script`, `expect`, `unbuffer`, `tmux`, `screen`, `socat` and similar), literal
commands handed to Python `pty`, `pexpect`, `subprocess` or `os`, and commands behind
prefixes such as `nohup`, `timeout`, `nice`, `sudo` and `xargs`. Wrapper payloads are
matched conservatively by containing both `salmonpy.research` and `accept` or similar. Ordinary status/document searches are not blocked.
Opaque scripts and other tools remain uninspected. Silence delegates to existing
host policy; it is not permission.

Dynamic aliases/imports, commands assembled from variables, existing PTYs and all tool paths are not covered. Host
behaviour when the hook fails is unverified. This is not authentication or complete
execution enforcement. Exporting settings or testing a rule parser must not set
`host_tool_restrictions_verified=true`. An event named UserPromptSubmit alone is
not a verified human decision.

## Account for planned starts

`salmonpy.research_attempts` returns JSON-compatible accounting data. It does not
start/query processes, record human decisions or save files.

- `new_ledger(cases, resume_limit=0, retry_limit=0)` allows one initial start per
  case; resume/retry limits are separate totals across the entire ledger.
- `reserve_attempt(..., request_id=..., case_id=..., kind=...)` takes initial,
  resume or retry. The same request/scope does not consume another slot; an
  active or unknown attempt prevents a second request for that case.
- `transition_attempt(..., evidence=...)` records caller-supplied observations.
  Only an unstarted reservation can be released; observed starts cannot.
- `budget_usage(...)` includes reserved, observed and unknown starts.

A checkpoint continuation remains resume even after failure. The caller must
classify it and verify non-start evidence; an evidence string is not proof.
Returned records are detached from inputs. Standalone updates require caller-owned
locking and storage. Planning-only project integration is available below; actual
execution integration is not implemented. `execution_authorized` always remains false. A manual
declaration cannot turn this bookkeeping into execution permission.

### MPI resource diagnostics over SSH or Open OnDemand

```sh
python -m salmonpy.check mpi 4 --threads 2 --cores 8
python -m salmonpy.check mpi 4800 --threads 2 --context login
python -m salmonpy.check mpi 4800 --threads 2 --context allocated
```

The connection grants no allocation or permission. These read-only examples cover local, pre-submission and allocated contexts.
Local checks require `--cores` and reject excess demand. `salmonpy.local_mpi` is a single-host launcher.
Set `context` (`local`, `login`, `allocated`), `mpi_ranks`, `threads` and optionally `blas_threads` under `resources`.
Plans with `slurm` or `scheduler` default to `login`. Skip login-host capacity checks, prohibit direct execution and recheck on the compute node.
Batch checks warn on exceeding optional job-wide `--cores` or CPU slots, unknown capacity (`allocation_checked=false`) and combined OpenMP and BLAS threading.
Slurm defaults to one BLAS thread and requests `threads × blas_threads` CPUs per task. MPI workers also check placement.
For each of `memory_mib_per_node` and `walltime_seconds`, supply both `estimated_` and `limit_` prefixed keys in `resources` to warn on excess demand. This does not change the allocation.
Warnings neither authorize execution nor require renewed approval. Invalid thread counts, missing or conflicting job IDs after allocation and duplicate launches are rejected.

## Save a planning ledger with the research record

Optionally include `"execution_budget": {"resume_limit": 1, "retry_limit": 0}` in
the comparison proposal. These example values are not recommendations or adopted
conditions. Unspecified additional limits are zero. Changes need a new proposal
and audit. Negative, boolean, fractional and unknown budget fields are rejected
before review or reservation.

Optional `execution_scope[CASE_ID][initial|resume|retry]` is an allowlist.
Supply `launch_argv` and a rule such as `{"max_attempts":1,"after":["failed"],"evidence_required":{"exit_code":75,"restored":true}}`.
Initial starts require limit 1 and `after: []`. Continuations require the last consumed attempt
under this proposal to match `after`, with both case and overall budget remaining.
Reuse the current confirmation with `plan-attempt --confirmed`. Unlisted actions and cases are excluded.

Use `{}` for no checks. Failure requires a specific nonzero `exit_code`. Prose is insufficient.
The verifier hashes a JSON object with `proposal_sha256, case_id, kind, source_request` (null initially).
Write those fields and observed `checks` to `evidence-<SHA256>.json` in the project root.
After failure include the previous finish record with `request_id, exit_code` as `outcome`;
use its SHA256 as the previous terminal reference. Omit the failure-only exit code after success.
Hash sorted JSON with two-space indentation, UTF-8, unescaped non-ASCII and no trailing newline.
Use regular files up to 64 KiB. Matching verifies content only. A trusted verifier must control
these records. Stop on unknown or unverifiable outcomes. Receipts never authorize execution.

These operations are **planning only**: they do not launch or observe processes.
PROPOSAL_ID and PROPOSAL_SHA256 are the id/sha256 returned by propose; CASE_ID is
one of the plan's cases. New reservations require the latest audited proposal. Late records
use the original proposal and request ID.

```sh
python -m salmonpy.research plan-attempt RESEARCH_DIR --proposal PROPOSAL_ID --sha256 PROPOSAL_SHA256 --request REQUEST_ID --case CASE_ID --kind initial
python -m salmonpy.research attempt-plan RESEARCH_DIR --proposal PROPOSAL_ID --sha256 PROPOSAL_SHA256
```

The reservation rechecks audited snapshots and commits the proposal record,
ledger and generation under one lock in research.json. Repeating the same request
and scope does not charge again. A second unresolved request cannot own the same
case. The read-only attempt-plan operation returns persisted=false for an unsaved
preview. Relocated projects remain read-only.

`propose` and `status` list unresolved requests for matching cases in `unresolved_attempts`.
Both `display` and terminal `accept` show `attempt_history` with originating proposals
and `launch_blockers` for unresolved requests and legacy conflicts.
The displayed snapshot has its own `attempt_summary_sha256` outside `packet_sha256`.
Attempt transitions alone preserve the proposal review. Reservations recheck the
live ledger and remaining budget. An empty blocker list grants no permission.

Record what was observed after a manual launch, or a hypothetical failure, with
`record-attempt`. Put a log path, job ID or note in `--reference`. The record is
an operator report; a started/completed label here is not a verified process state:

```sh
python -m salmonpy.research record-attempt RESEARCH_DIR --proposal PROPOSAL_ID --sha256 PROPOSAL_SHA256 --request REQUEST_ID --state started --reference "job 12345"
python -m salmonpy.research record-attempt RESEARCH_DIR --proposal PROPOSAL_ID --sha256 PROPOSAL_SHA256 --request REQUEST_ID --state unknown --reference "hypothetical response loss"
```

The former name `simulate-attempt` has been removed; use `record-attempt`.

An unknown state keeps the planned reservation. A recorded not_started release
is not evidence that a real process never started. Actual execution needs a
separately verified confirmation/observation route. If a storage acknowledgement
is lost, query/retry the same request rather than issuing a new ID. A project permits one
initial reservation per case. Changes to descriptions, resources or limits retain
usage when input and code contents, conditions, endpoint and case ID are unchanged.
Resume and retry each have a separate limit across all cases in the proposal.
Matching attempts from earlier versions count unless confirmed as `not_started`.
The review packet shows limits, usage, remaining counts and usage by case in `attempt_budget`.
The `ledger` lists requests originating in
the selected proposal. The `usage` totals span all versions of its cases.
A read leaves v1 storage unchanged. The next save writes v2, preserving duplicate
initial or unresolved reservations and blocking new reservations for affected
cases with `legacy_conflict`.

Python entries are `research_attempts.reserve_planned_attempt`,
`record_planned_transition` (the former name `simulate_planned_transition` has been removed) and `planned_attempts`. Each binds an exact proposal
ID and SHA256, returning mode=planning_only, execution_authorized=false and
process_observations_verified=false.

## Scheduler trial receipts (stage 1)

`research_scheduler.prepare_attempt` binds an existing stub, frozen snapshots and a shared
trial directory to a reservation. It does not generate, submit or cancel jobs.
Job-side `begin(ticket, script)` exclusively creates `started/`, syncs the start receipt
and checks inputs and script. Only zero permits the stub to continue. Codes 80, 81,
82 and 83 indicate duplication, recording error, mismatch and cancellation respectively.
`finish` records exit status, save outcome, artifacts and any residual reference.

New trials exclusively publish `launch-claim.json` outside `started/`.
Direct Slurm submissions create `.launch-claim` separately from `.started`.
Before launch, the job also exclusively claims the reservation in the research ledger. Compute nodes need write access and shared locking. Losing both markers cannot release the claim. Slurm completion requires both receipts to match the ledger. Missing or inconsistent evidence, including legacy jobs without receipts, requires reconciliation as `unknown`. Later queries recheck completed jobs. A conflicting report such as failure or cancellation remains disputed even after another completion. A checking receipt alone is inconclusive even without an error log. Ledger write and final handoff errors stop the stub with code 81. Reconcile the actual start before any retry.

Slurm confirms launch permission with `.started/verified.json` after reading back the ledger and receipts. Conflicting queue and accounting reports or activity after release keep the attempt `unknown` and block replacement launches for the same case.
Slurm step, allocation and elapsed-time evidence survives later omissions and prevents release on cancellation. A running job may complete between queue and accounting queries if its identity and launch permission match.
All ten accounting fields are checked for jobs and steps. Missing IDs or counts, impossible dates and out-of-order timestamps leave a persistent dispute. A later cancellation alone cannot release the slot.
Identifiable unrelated rows are excluded. Unidentifiable malformed rows block release. Completion requires start and end times and positive node and CPU allocations.
Until the allocation is identified, the ledger keeps the latest step submission per job ID and cluster. Only steps submitted at or after the allocation count. Execution timestamps more than two minutes ahead of the query require reconciliation. Queue-only completion disputes a released slot but cannot certify success.
The ledger retains states from both queue and accounting queries. Activity after a terminal report, conflicting outcomes and relevant partial output after failure or timeout block launch, completion and slot release pending reconciliation.
An unterminated final line from a failed query cannot rule out the target job. STOPPED counts as execution. Unclassified and requeue states block launch and slot release pending reconciliation.
The ledger retains the last trusted state across query outages. The same transition rules apply within and between polls. STOPPED and SUSPENDED can return to RUNNING. A return from RUNNING to PENDING requires reconciliation.
COMPLETING and STAGE_OUT mark finalization. Returning to active execution is rejected. Queue cancellation alone is provisional. The last trusted state changes only after accounting and launch evidence checks pass.

Before launch, the harness rechecks settled attempts for the same case. It reads generic scheduler receipts and queries both prior Slurm submissions and the current Slurm job from the launch host. Launch is blocked if either `squeue` or `sacct` fails or neither returns a matching report. A start marker observed during cancellation remains disputed even if the marker disappears. The ledger retains evidence such as duplicate submissions even when a release request is rejected.

Only RUNNING permits Slurm launch. A RUNNING accounting record must have a start time, no end time and positive node and CPU counts. Query failures defer release of cancelled slots.
For generic scheduler reservations follow `ingest-scheduler` from status. Never launch directly or use `record-attempt` for those reservations. If receipt publication alone causes `unknown`, recheck once and ask the operator if still incomplete. For duplicates or conflicting accounting evidence, `reconcile_attempt` requires human review. Stop polling and do not relaunch or release the slot.

Generic jobs save the digest of the start receipt, including a per-launch nonce, and verify it by reading the ledger back before creating the start marker. A conflict before authorization blocks both launches. A later conflict blocks subsequent launches. Both leave the ledger in unknown state. This does not authorize execution. Only the original publisher can continue. Lost evidence blocks reacquisition and slot release even with the same job ID.
For generic jobs, `verified.json` is a provisional hard link. The launcher rechecks inputs and receipts after linking, then saves and reads back authorization in the ledger. Finish and import also check link identity. After successful readback, `authorized.json` links to the same receipt. Ledger state `started` consumes the reservation. Check `scheduler.execution` separately for workload entry.

Keep the trial-specific value returned by `token = record_execution(ticket)` in memory and pass it to `finish(ticket, execution_token=token, ...)`. The ledger and receipt store only its digest. If confirmation fails or the token is lost, stop for operator reconciliation without rerunning.

After `begin` returns zero, new generic stubs must call `record_execution(ticket)` once on entering the workload. The generated stub does so immediately after exclusively opening the counter. Stop on failure. Finish and import require entry bound to the start digest and job ID. Outstanding ledger disputes block acceptance. Old generated scripts without entry reporting cannot start new runs.

After reading the execution entry back from the ledger, the workload confirms it in `started/execution.json`. Missing confirmation leaves the attempt `unknown`. Investigate without fabricating a replacement. Historical generic records do not require evidence that was never collected.

The importer identifies the intermediate ledger-only format from the ticket and start evidence even before a finish arrives. It checks the finish against the job ID and start digest and preserves historical generic artifact references without interpreting them as file paths. It cannot waive confirmation on new trials. Once the importer observes `execution.json` for a pre-token ticket, it records that fact in the ledger. Subsequent loss sets the attempt to `unknown` even if the file later reappears. If the first observation cannot be saved and verified, the importer records the failure in the trial’s `handoff-error.json` to prevent ledger-only completion. Historical digests that were never stored cannot be checked. A newly detected dispute also triggers this independent stop if ledger persistence or verification fails. An incomplete start alone is transient. A second stop record lives at `.scheduler-stop-<ticket_sha256>.json` in the research folder. Even after the trial directory is restored, this record forces `unknown` and blocks launch, completion and slot release.

Artifact paths reserve the `.pending-*` prefix at every level regardless of case. After hashing the full set, the harness rechecks file identities, sizes, timestamps and link counts. Prevent external writes throughout verification because these checks cannot provide an atomic filesystem snapshot.

Close all outputs before reporting success. List unique paths relative to the trial directory in `artifacts`. Empty files, symbolic links, files with multiple hard links, parent traversal and harness records are rejected. Top-level management names are reserved regardless of case. Aliases of management files and directories are also rejected. The finish receipt including hashes is limited to 64 KiB. If oversized, bundle outputs and retry only the finish step with the same token. Size is checked before committing the outcome. Finish records SHA256 for each file and binds the entire finish receipt to the ledger. Keep outputs in place and unchanged for verification on every import. The synthetic stub requires exactly `counter` containing `once\n` including the newline. Generic verification establishes byte consistency only. Scientific validation remains separate.

**Operators control access.** From reservation through import, protect inputs, scripts, ledger, locks, trial records and parent directories with account isolation and permissions. Use read-only inputs where possible and restrict record writes to trusted processes. The harness serializes cooperating writers and detects discrepancies at inspection time. It cannot authenticate workload reports or prevent external changes by equally privileged processes or replacement after validation.

On the control host use `ingest(directory, request_id=...)`. Operators use the interactive
`manual_record` for `queued`, `ended` (verified termination without a finish receipt) or
`never_ran` (cancelled and verified never running). A job ID alone keeps the reservation.
Release requires both the operator's accounting reference and absence of both the start marker and launch claim.
A cancellation marker prevents the old stub from starting. Duplicate submissions and
conflicting IDs block new reservations as `unknown`. Evidence is unauthenticated.
Exclusive mkdir, hard links and directory sync remain unverified on site storage.

### Single-segment stub generation (stage 2)

`research_scheduler.generate_script(directory, shared_directory, proposal_id=…,
proposal_sha256=…, request_id=…, case_id=…, kind=…)` returns the absolute path and
SHA256 of `counter_job.py` for one reserved case in the current proposal. The request
identifies the segment and the proposal supplies the endpoint. Dependencies, arrays
and multiple segments are rejected. Generation rechecks pooled resume and retry
usage across revisions, counting this reservation once. Publication follows ledger
commit. Repeating a request never overwrites a modified script.

A `synthetic_counter` completion describes the counter stub alone. It checks frozen
inputs, does not use saved GS or run calculation code, and never submits jobs.

### Requeue prevention and request identification (stage 3)

Omit `scheduler` for a generic stub without site directives. The initial Slurm profile
uses the following proposal fields.

```json
{"scheduler": {"system": "slurm", "job_name_limit": 64, "no_requeue": true}}
```

The default requests `#SBATCH --no-requeue` immediately after the shebang. Set
`no_requeue` to false where unavailable. The generator's job name limit defaults
to 64 characters. Zero omits the name. IDs must start with an ASCII alphanumeric
and contain only ASCII alphanumerics or `._-` to be used as names. Long names use
a prefix. Reconciliation always uses the full ID.

The reservation's `scheduler.ticket.site` and the review packet's
`attempt_history[].scheduler.site` report the emitted name, request ID coverage
(full, partial, unsafe or unavailable), and requeue directive status.
A nonzero or malformed `SLURM_RESTART_COUNT` stops the stub with code 84 before
marker creation. The marker also protects runs without the variable.
`verified=false` means site enforcement, job name lookup and shared storage
exclusivity still require independent verification.

## Storage and scope

`research.json` is the committed current preparation record; `proposals/` holds
input snapshots and `skill/` holds instructions. Writes use POSIX file locking and
atomic replacement on a single host. On Windows, preparation rejects writes
before creating a research folder.
Session notebooks (`python -m salmonpy.session_notes`) also require POSIX file locking. Verify locking before using a shared
filesystem. A research folder is recognized by its
resolved path and directory inode; relocated or copied records are read-only. Host
name and device number are recorded for information only: a host name that changes
with the network, or a device number that differs between nodes of a shared
filesystem, does not make the folder read-only. Differences appear in `status`
`identity_notes`.
Local OneDrive storage is distinct from confirmed cloud synchronization.

A failed write can leave an unreferenced proposal directory. Do not treat entries
absent from `research.json` as committed proposals; retain the original record.
This record is not a solver checkpoint and cannot restore electronic state.
Actual execution/resume budgets, GS adoption and process start/end reconciliation
remain future work. Persisted planning ledgers are not actual launch records.

After any new SCF, retain GS and residual data/plots, exit and obtain human review
before downstream calculations. Offline preparation does not waive this procedure.

## Fixed process observation probe

`python -m salmonpy.research_process run NEW_DIR --request ID` starts only a fixed Python observer probe. It requires optional `psutil`; an environment that already supplies it needs no reinstall. It starts no scientific calculation, MPI or scheduler job and accepts no arbitrary command. An existing directory cannot be relaunched.

Use `python -m salmonpy.research_process inspect DIR` to query receipts. Child PID, creation time and body completion are separate from the exit code actually observed by the waiting parent. Body completion alone is not success; missing exit evidence never triggers a restart. A reused PID is not treated as the original child.

This is neither human approval nor a scientific execution record. Connection to planning records and execution permission remains separate; `research execute` stays disabled. Receipts do not prevent forgery by the same OS user.

### Associate observations with a plan

Pass the current proposal ID, SHA256 and reserved request ID to `research_observations.probe_context`, then pass its return value as `planning_context` to `research_process.run_probe`. After termination, call `record_probe_observation` with the same identifiers to store the fixed probe receipts in the preparation record.

This does not prove that the scientific plan was executed. The planning ledger is unchanged and execution remains unauthorized. New labels for stale proposals, unbound probes, missing parent exit evidence and replacement by a different probe are refused. Resending identical evidence does not duplicate the record. Scientific launch remains unavailable.

## Match host display and confirmation candidates

`research_review.record_host_presentation` records a claimed complete display matching the current packet prepared by `display`. `record_host_confirmation` checks that its reply identifies the same proposal, hash, conversation and explicit confirmation text. `review_status` rechecks the match against the current proposal. Stale proposals, other conversations, partial displays, general continuation messages and GS adoption used as execution confirmation are refused.

Inputs are normalized review candidates, not raw Codex or Claude hook formats. Even `origin="human"` is a caller claim. An exact match sets only `binding_matched=true`; `human_source_verified` and `execution_authorized` remain false. A raw `UserPromptSubmit`, an AI-written statement of consent or returning packet data is not an accepted human decision.

Independent receipt of actual host human-input and display events is not connected. Existing hooks are not changed. Successful matching is neither verified human approval nor successful scientific launch. `research execute` remains refused.

### Inspect native hook input

`research_host.inspect_host_event(host, event)` reads native prompt events and display fragments without computation. It never evaluates prompt text or claims verified rendering or human consent. A human-origin label on `UserPromptSubmit`, or `final=true` on `MessageDisplay`, is not converted into approval. Unknown events are returned as uninspected.

Available events depend on the installed host version. This reader neither configures nor enables hooks; fetching a conversation alone does not authenticate human origin. Proposal matching, receipt of human confirmation and permission to launch remain separate checks.

## Report existing results

`report` reads an existing research record created by `outputs.save_research_record` and associates its artifacts with planned comparison figures. Supply the exact record SHA256 and the selected proposal ID/SHA256. It performs no calculation, analysis-setting change, plotting or acceptance.

```sh
python -m salmonpy.research report RESEARCH_DIR --proposal PROPOSAL_ID --sha256 PROPOSAL_SHA256 --evidence RECORD.json --manifest-sha256 RECORD_SHA256
```

Omit `--figures` initially to inspect planned figure IDs and missing associations. With `--figures FIGURES.json`, supply a mapping such as `{"accuracy/0":"comparison_plot"}` from the actual figure ID to an artifact name in the research record. Do not invent IDs or claim missing figures exist. The Python entry is `research_report.report`.

Existing record readers verify artifact bytes. Associations are caller-supplied and do not verify figure meaning, rendering or correspondence of scientific conditions. An empty `missing_figures` list establishes neither physical acceptance nor human confirmation. Recorded conditions, numerical-result metadata, convergence, cost and assessment are preserved; the user assesses the figures.

Repeating an identical report does not duplicate it. A report write failure never restarts a calculation: retry reporting from saved results only. Workflow state, including any GS-review wait, and planning counters stay unchanged.

## GS save outcome and adoption wait

For a native external GS, record the pinned `external_gs` inventory using `gs-record --archive-format external`. Review the reported conditions, producer runtime, solver version and file hashes before human adoption. Pin the external solver JSONs and runtime inventories in a separate coupling project and associate saved observations with the existing `report` route. The offline `python -m salmonpy.examples.external_solver_sample --mock-harness NEW_STUDY` demonstrates these boundaries without real execution or adoption.

`research_gs.record_completion` records caller-supplied GS completion and save outcome for the original GS-only workflow proposal and reserved request. It neither starts nor continues SCF. For a saved GS, supply a GS/2 archive and exact manifest SHA256; the existing `GroundStateArchive.open` verifies its stored contents. Report a save failure explicitly with `save_error`. Such an error takes precedence even if an older valid archive remains at that location.

A verified save yields `gs_adoption_pending` regardless of convergence; a failed save yields `gs_save_failed`. Neither starts a response. Provide existing residual/plot evidence through `diagnostics_record` and its SHA256. Missing artifact names `residuals` and `residual_plot` are listed. Diagnostic failures do not erase the saved-GS record. Rendering and physical convergence are not certified.

`completion_status` reads the recording-time result without rescanning GS arrays; it is not a fresh integrity guarantee. `require_adopted_gs` refuses response entry until independent human adoption is connected. Convergence flags, terminal declarations, unverified host candidates and supplied approval JSON cannot enable it.

Both failed and successful save records are retained. Identical resends do not duplicate them. This does not recover vanished in-memory state, retry a save outside its owning process or rerun SCF. SCF launch remains unavailable; the entries below collect completed results or save an already retained state.

### Connect a completed DFT result

`research_gs.record_dft_result` accepts the existing `GroundStateResult` returned by `DFT.run`, or its `SCFReviewRequired` pause. It verifies the current DFT save format directly and reuses `research_record_data`/`write_scf_report` to collect conditions, saved files and residual CSV/figures. It performs no GS/2 conversion, wavefunction copy or SCF rerun.

Pass the completed result to `record_dft_result(PROJECT, result, output_directory=NEW_DIAGNOSTICS, material_id=MATERIAL, proposal_id=ID, proposal_sha256=SHA, request_id=REQUEST)`. Diagnostics must use a new directory outside the GS. An unconverged exception retains the usable result; no change to `allow_unconverged` is needed. Missing restart data or corrupt saves are save failures; diagnostic-only failure retains the saved GS and adoption wait.

This connects already completed ordinary DFT results. Internal-MPI states use the separate entry below; launching response after human adoption remains unavailable. For direct `record_completion` of this DFT save format, explicitly set `archive_format='dft-result'`; GS/2 remains its default.

### Record a GS save from the terminal (gs-record)

Record a GS that finished in a separate process, such as a site launcher, with `gs-record`. It performs no calculation, SCF rerun or save repair, and the record then waits for human adoption.

```sh
# DFT.run result directory (ground-state.json)
python -m salmonpy.research gs-record DIR --proposal ID --sha256 SHA --request REQ --result GS_DIR --material-id MATERIAL --output NEW_DIAGNOSTICS
# GS/2 archive (manifest.json)
python -m salmonpy.research gs-record DIR --proposal ID --sha256 SHA --request REQ --archive GS2_DIR --manifest-sha256 SHA --converged yes|no [--diagnostics RECORD --diagnostics-sha256 SHA]
# Failed save
python -m salmonpy.research gs-record DIR --proposal ID --sha256 SHA --request REQ --save-error "REASON" --converged yes|no
```

`--result` uses `research_gs.record_saved_result`: a result that verifies goes through `record_dft_result`, collecting conditions and residual CSV/figures. A result whose saved files fail verification is recorded as a save failure using the convergence flag in its own manifest, and no diagnostics directory is created. If the manifest is unreadable, nothing is recorded and the command exits with an error; state the failure with `--save-error`. `--archive` and `--save-error` pass straight to `record_completion`, with convergence stated by `--converged`. Options not used by the chosen form are errors. Unreserved requests are not recorded. Internal-MPI retained states use the Python `record_native_state`.


### Save a GS retained by an internal MPI group

Pass an already computed `NativeGSState`, or its retained `SCFReviewRequired`, to
`research_gs.record_native_state(PROJECT, state, output_directory=NEW_CHECKPOINT, proposal_id=ID, proposal_sha256=SHA, request_id=REQUEST)`.
Every owning solver rank calls with matching arguments. Use a new checkpoint directory outside the research control directory.
The entry calls `save_scf` exactly once and each rank verifies its own saved file through the existing checkpoint reader.
It reuses the residual CSV/figure written by `save_scf` without collecting them again. Only rank zero writes and returns the research record; workers return `None`.

There is no SCF/response launch, GS/2 conversion, automatic retry, state close or MPI finalization.
A successful save waits for adoption whether converged or not; a failed save is recorded separately.
Missing figures are listed without discarding saved GS. A research-record write failure is returned to every rank, preserving checkpoint files and the retained state.
Do not repeat SCF to retry saving. Explicit save retries require the same live owning process and a new caller-selected directory.

Beyond synthetic IO, the connection was tested on an existing real Si PZ state with four orbital MPI ranks and one thread each. With the same runtime, 16³ grid and 2×2×2 k mesh, save/reload performed no SCF iterations; every density, orbital, occupation, eigenvalue and residual-history element, energy and residual matched exactly. A save failure and a research-index failure after a real save preserved the live state; an explicit save retry also matched. This does not test a newly completed SCF run or certify other materials and decompositions.
Verified human adoption and response launch remain unavailable; saving never advances to the next calculation.


## Bind saved-GS review material and a claimed reply

`research_gs_review.prepare_review(PROJECT, proposal_id=ID, proposal_sha256=SHA, request_id=REQUEST)`
returns display data referencing the original proposal, latest successful GS completion, exact manifest and residual evidence.
A failed save cannot prepare an adoption packet. Manifest and diagnostic-file identities are checked again;
the full wavefunctions are not rescanned or recomputed (`archive_revalidated_on_read=False`).
Missing residual figures remain explicit. Preparing data proves neither display nor adoption.

The same module's `record_presentation`, `record_candidate` and `review_status` support host-adapter candidate matching;
pass the same proposal/request identifiers. A presentation contains `host`, `conversation_id`, `event_id`, `complete` and `packet`.
A candidate carries the same host/conversation, `reply_to` identifying that display, a different `event_id`,
`kind='adopt_gs'`, claimed `origin='human'`, `proposal_id`, `completion_id`, `packet_sha256` and `text`.
The exact phrase is `ADOPT GS COMPLETION_ID PACKET_SHA256`. This is an adapter-test record shape,
not a user approval-JSON interface.

Different GS, proposal, audit, residual evidence, host/conversation or reply targets are rejected.
A generic continue or an execution confirmation is not a GS-adoption candidate.
**Even exact matches remain `human_adopted=False` with response launch refused, because human provenance is unverified.**
Candidate storage changes neither adoption-wait state nor acceptance records. Independent host capture of human adoption is not implemented.


### Record a saved-GS operator declaration in your own terminal

AI and noninteractive callers may retrieve display data only:

```sh
python -m salmonpy.research gs-review RESEARCH_DIR --proposal PROPOSAL_ID --sha256 PROPOSAL_SHA256 --request REQUEST_ID
```

For an operator declaration, the human uses their own terminal:

```sh
python -m salmonpy.research gs-declare RESEARCH_DIR --proposal PROPOSAL_ID --sha256 PROPOSAL_SHA256 --request REQUEST_ID
```

Review the displayed GS conditions and residual CSV/figure paths, then enter the shown `DECLARE GS ...` phrase.
AI must not perform this operation for the user. Noninteractive input is rejected.
Changing the proposal, saved GS or residual evidence while waiting, or updating the display in another terminal, invalidates the pending declaration.
No project lock is held while reading input. Do not wait for this interaction inside a batch job.

This is an **operator declaration**, not human authentication. A TTY cannot prove a human's identity or that a figure was opened.
`research_gs_review.declaration_status` checks whether the declaration still matches the current saved GS.
Even a match leaves GS adoption pending, human provenance/tool restrictions unverified and response/automatic execution refused.
The record is separate from general proposal confirmation and host candidates.

The limited `research_host` guard rejects common AI shell/Python calls to this declaration entry.
Exporting its configuration does not activate a Hook. It does not claim to block arbitrary scripts, aliases or PTY bypasses.


### Multiline command inspection scope

Common << / <<- here-documents separate shell headers from their bodies. Quoted file data is not rejected merely for prose, quotes or documented call names. Code passed directly to Python stdin, or through a simple cat-to-Python pipe, uses the existing manual-call checker. Following commands, direct CLI calls and simple shell/env wrappers still reject manual GS declarations. Comments, continued lines and arithmetic shifts are not confused with document delimiters.

This is not a complete shell interpreter. Complex substitutions and dynamic scripts remain unverified; unsupported syntax may still be refused. Silence for an ordinary command delegates to the host policy and does not authorize execution.

Adjacent quoted and escaped shell segments are inspected as one argument. An apostrophe in multiline Python alone is not rejected, while a GS declaration invoked in that same form is rejected. This does not establish complete interpretation of arbitrary shell syntax or dynamic calls.


### Hook failures and timeouts

An explicit denial from a running checker differs from host behavior when the checker cannot start, crashes or times out. A Hook failure does not necessarily prevent tool execution, and a standalone timeout test does not verify host refusal. Check support in the installed host version; do not add unsupported failure-blocking options or treat the Hook alone as evidence of human adoption or execution permission.

A timed-out or crashed Hook can leave the call proceeding through normal execution. Distinguish an explicit denial from a missing Hook decision. Do not promote an unverified outcome into adoption or execution permission, or reroute a call that was explicitly denied.

Parser memory/recursion failures for recognized shell and Python inputs produce an explicit denial, as do JSON decoding resource exceptions. Multiline headers are inspected after one boundary scan instead of rescanning each growing prefix. This does not change host policy when the checker cannot start or reaches a host timeout.

## Wait for terminal confirmation and submit to Slurm

Use this when the user explicitly requests automatic submission and the
research folder, validated executable and Slurm commands are available on
the connected login host. Configure one case per proposal. Include the native
SALMON input and needed local data files with `propose --file`, pin the
validated executable with `--pin`, and declare `runtime.executable`.
Set `resources.mpi_ranks` and `resources.threads` and include the scheduler
settings in the reviewed plan, for example:

```json
{"slurm": {"input": "gs.inp", "time": "00:30:00", "partition": "compute", "account": "project"}}
```

Use the site's permitted account, partition and time limit. Set `slurm.mpi` in
the reviewed proposal when a specific MPI plugin is required. Otherwise, the site
default applies. The waiter retains `SLURM_CONF` and `SLURM_CONF_SERVER` for
connecting to Slurm and clears inherited Slurm command options.
The job uses `srun` to launch a private copy of the pinned executable after
checking it against the recorded SHA256. It reads the reviewed native input on
stdin. Use an executable whose shared libraries resolve from the staged
location. Relative input references resolve from the job directory.

After `inspect` and `display`, start the waiter in the active Codex session
on the connected host. After it prints “Ready for confirmation”, the operator
runs the displayed `accept` command from their own SSH terminal. The terminal review shows the current audit SHA256
and indicates that a waiting submission can proceed after confirmation. Use a
research directory owned by the operator and writable only by that account.
Keep the waiter in the active turn and poll its
process until it returns. A wait timeout does not submit anything.

```sh
python -m salmonpy.research_slurm wait-submit RESEARCH_DIR --validated-sha256 RECORDED_SHA256
python -m salmonpy.research_slurm status RESEARCH_DIR REQUEST_ID
```

The waiter binds to the displayed proposal, actual audit revision and attempt
summary. If they change, display the current packet and wait for a new terminal
declaration. The waiter verifies the executable hash and commits the reservation
before calling Slurm. It uses one named job per proposal, disables automatic
requeue and checks for an exclusive start marker before calling the solver.
A lost submission acknowledgement stays unresolved. Use the same request ID
to query Slurm before taking any further launch action. Use Slurm status to update scheduler-managed attempts. If the wait expires
before submission, any persisted reservation is recorded as not started. Restart
the waiter and obtain a fresh `accept` to submit the same proposal. A confirmed
failure to launch the `sbatch` client also leaves the request unsubmitted and
reports the error.

The status command reports the job ID and scheduler state and saves the recovered
ID and observed attempt state after matching the cluster, job name and submission
time. The first lookup allows two minutes of clock skew, and later lookups use
the saved scheduler timestamp. Locally discovered jobs continue to use local
queries. Conflicting matching records leave the attempt unresolved. A
cancellation is recorded as not started when accounting queried by job ID shows
zero allocated nodes and CPUs, zero elapsed seconds, no steps, and either an
unknown start or equal start and end times. The job directory must also have
no start marker. An inconclusive cancellation stays unresolved.
Scheduler completion is a job observation. Record and review GS results using
the normal GS workflow. This entry point currently supports Slurm with a POSIX
shared research filesystem and standard Slurm commands.

### Reusing a retained legacy GS/2 for a primary HSE point

For a historical text-conditions GS proposal with no restart diagnostics, add
`legacy_material_id` to the primary `tddft_gs["hse-point"]` reference. It must
match the retained export provenance. The normal current adoption, completion,
manifest and pin checks still apply. Only scalar, single-species, orthorhombic
HSE06 with a generated full unshifted-input k mesh and no symmetry reduction
is covered. The checker compares geometry, sampling, pseudopotential and local
channel, and derives native info, occupation and wavefunction digests from
the archive one k point at a time. This neither changes the GS nor authorizes RT.

For direct mixed runs, launch-mixed records started and the child PID when the reviewed command starts. Verify MPI initialization and outputs separately before recording the outcome. Leave unknown attempts for human reconciliation without relaunching.
