# SALMONpy development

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


Read AI_USAGE.md before using or extending these interfaces. Only for a requested installation check, install a
matching wheel and run `python -m salmonpy.quickstart`; no separate solver is needed.
LD/SBE and coordinate-grid FDTD (serial or caller-owned mpi4py) use the bundled calculation library.
DFT/TDDFT/bands and the separate uniform-grid FDTD/MPI interfaces require the
corresponding additional executable or shared library. Current supported
conditions belong to the topic guides, not dated implementation milestones.
Crystal TDDFT and SBE are driven by A/c; molecular length-gauge TDDFT is E-driven.
TB-mBJ is prohibited for isolated atoms and molecules, for both GS and TDDFT
and for automatic or fixed coefficients. Periodic support is not molecular support.

Start with `python -m salmonpy.manual` for the first calculation or `python -m salmonpy.manual QUERY` to find tasks, APIs, examples and constraints. Consult the registered SALMON-inputs repository for published input examples, checking version and required files.

`manual_catalog/` contains the AI-facing task catalog. Retrieve it through `python -m salmonpy.manual` or `salmonpy.manual.load()`. Human-facing documentation is separate; do not present JSON search results as the user manual.

For beginner workflows, apply the catalog beginner_intake before choosing calculation scale: ask only missing memory/CPU budgets and intent, then state measured/estimated/unknown capability limits.

This is the independent SALMONpy repository; do not create a PR or merge
into SALMON itself. Use README.en.md / README.md for English / Japanese onboarding.

This is a standalone SALMONpy layout. Bundled calculation routines live in native/. Complete SALMON sources are bundled in runtime/sources, with only fast-PR HSE supported. Full SALMON is an explicitly built runtime; see runtime/README.md in the source checkout.

For MPI-owned-by-caller coupling use [COUPLED.en.md](COUPLED.en.md).
Independent same-model states and explicit different-input model registration
are supported under the conditions in SHARED_TDDFT.md, TDDFT_REGISTRY.md and
SHARED_HSE.md. Sequential main-thread operation is not concurrent threaded execution.
Do not infer unrestricted initialization, restart or physical-model support.

New numerical work belongs in Fortran/C. Python owns inputs, scheduling, dispatch and records. Timestep diagnostics use measured electron-number conservation, default relative target1e-5; target exceedance is a reported diagnostic, not an automatic stop. Stop only the numerically broken trial.
