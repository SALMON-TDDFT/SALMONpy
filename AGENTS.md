# SALMONpy repository

For SALMONpy research requests, read the version-matched research Skill body before
choosing parameters or assembling calculations. Use `python -m salmonpy.skill hook --full`
with stdin `{"hook_event_name":"SessionStart"}`, or read
`skills/salmonpy-optics-research/SKILL.md` directly in a source checkout.
A default Hook supplies only the Skill core (mandatory stops); read the
rest of the source Skill before research. If Hook output is previewed, read the
complete tool-results file or the source Skill.
A receipt, matching hash or head/tail excerpts do not establish full reading.
Do not wait for host Skill installation. Follow its references and the appropriate
research Workflow; supplied context does not grant human approval for calculations.
Hook configuration is documented in salmonpy/README.en.md (README.en.md inside the package).


## Start with the current instructions

Read README.md for the repository overview, then salmonpy/AGENTS.md and
salmonpy/AI_USAGE.md before using or changing the public interfaces. Only for a requested
installation check with a wheel, use `python -m salmonpy.manual` and
`python -m salmonpy.quickstart`; no historical plan or solver build is required.

Current implementation scope is documented in the topic guides under salmonpy/.
Follow the user's current instructions and applicable AGENTS.md rules; confirm
supported conditions in the current topic guide and the implementation.

## Repository and source ownership

This repository is for independent SALMONpy distribution. Do not merge it into
SALMON upstream. The project lead authorized bundled solver sources on 2026-11-15.
This candidate is a standalone source snapshot.


The single maintained solver source lives in runtime/sources/solver; completed
changes are integrated there. Prior source manifests live in runtime/source-history. Runtime preparation verifies manifests and copies to a NEW
external directory; do not apply compatibility patches or modify fixed binaries.
HSE support is the fast PR profile only; comparison baselines are not supported engines.
Preserve shared-kernel byte equality between native/ and the maintained solver.
Retain original commits, file inventories, licensing and provenance.

Source portability policy (2026-12-07): run `python tools/check_source_portability.py`
before committing/building changed source. Keep free-form Fortran executable code
within 132 UTF-8 columns with portable continuation lines. Full comments and
preprocessor directives are outside this column check; OpenMP/OpenACC directive
lines are checked. Retain numerical tokens
and literals. Read/write owned text with an explicit encoding (UTF-8 for JSON,
inputs and user-facing reports; retain explicitly specified other formats).
CLI main functions call config._configure_cli_streams before parsing/printing;
imports and library API calls must not reconfigure host streams. Decode owned
UTF-8 child protocols explicitly; do not impose a locale on external programs.
These are development/build checks, not production-job startup audits.

Saving and reusing GS data is permitted within the requested calculation or
validation scope; this alone does not require separate permission.

Build kernels explicitly; never compile on import. Use new output directories
outside the repository. Run Python tests and the source-distribution-to-wheel
check after changing packaging or layout. Historical docs/plans and validation
records may reference the old full-SALMON layout; current instructions are in
README.md and runtime/README.md.

After changing bundled source layout/inventories, verify every manifest asset is
Git-tracked and prepare/build a Git-only export before considering the import
complete. Local ignored assets must not mask a broken clone. Preserve nested
upstream .gitignore bytes; force-stage only hash-verified manifest paths, never
an entire work directory. Heavy CI avoidance does not replace this check.

Source/distribution integrity CI policy (2026-11-20 review instruction): commits
touching runtime/sources/**, runtime/source-trees/**, packaging/** or pyproject.toml
must not use [skip ci]. Keep required inventory verification, Git-only export
preparation/build and GS-free C/Fortran ABI query checks enabled. Do not dispatch
additional heavy CI manually without need. Put new per-instance native state in
owned contexts/registry slots, not additional process-wide selector flags.

CI scope clarification (2026-11-20): automated CI covers source inventories,
tracked-only builds, packaging, synthetic kernel checks and host/API contracts.
Do not add real-material physical-observable reproduction, convergence campaigns,
measured optical tables or GS/TDDFT physics calculations to required CI. Keep
those as separately requested validation tools; any retained heavy workflow is
manual-only. This does not waive source/object eigensolver audits.


MPI communication policy (project lead, 2026-11-21): minimize application-wide
collectives. Use them for necessary setup, consistent failure decisions and
explicit final aggregation; do not add per-point/per-load global diagnostics.
Prefer owning solver groups and point-owner routing. Coalesce compatible status
and data agreements rather than removing finite checks, required physical
reductions or native rollback/retry guarantees. Final reports belong on the
reporting rank unless the caller explicitly needs replicated results. Avoid
barriers or extra MPI-health reductions when an existing operation proves liveness.

Machine-readable contract rule (project lead, 2026-12-04): a field in
the AI task catalog, a descriptor, or a versioned schema may state a constraint (unit,
physical quantity, sign convention, time placement, gauge, array axes,
preconditions, state mutation, MPI ownership) only if code checks it and rejects
a violation, and a test shows the rejection. Mark such fields as enforced and
name the checking function. Put judgment that code cannot check (convergence
criteria, applicability of approximations, interpretation) in the topic guides
or the research Skill, and mark any machine-readable pointer to it as advisory.
Do not add fields that look like guarantees when nothing enforces them. Follow
salmonpy.time/2 (TimeSpec and check_loop) as the reference pattern.

For edited Python, use four-space blocks and one statement per line. Expand
public records and multi-field dictionaries across lines with descriptive keys.
Keep numeric expression order unchanged while formatting; do not reformat the
whole repository or generated JSON as part of a targeted correction.

CI trigger policy (project lead, 2026-12-06): routine checks run on pull_request
only, never push/schedule/workflow_run or manual dispatch. Do not re-enable
push-triggered native/packaging CI. Keep the required source/ABI/packaging checks
inside PR workflows. Existing explicitly manual distribution/physical-validation
campaign definitions are separate; never launch them without a specific request.
