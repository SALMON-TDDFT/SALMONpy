# Research folder: {task}

SALMONpy: {package_version}

Preparation only. No calculation, download, compilation, MPI initialization or
job submission has been performed. Copied numbers are template examples, not
recommended or human-adopted values. Input paths remain relative examples;
replace them explicitly instead of assuming that copying resolves them.

{note_en}

Read `skill/SKILL.md` ("Research stages go through the harness" and
"Mandatory stops"), `workflow.md` and `comparison-plan.md`. Discover the
installed interface with:

```sh
python -m salmonpy.manual --task {task} --lang en
```

Each calculation stage goes through this folder:

1. Edit a copy of `inputs/{filename}` and write a plan JSON with the comparison,
   then `python -m salmonpy.research propose {directory} --plan PLAN.json --inputs INPUT.json`.
2. `python -m salmonpy.research inspect {directory}`, other applicable read-only
   audits, then `python -m salmonpy.research display {directory}`.
3. For ordinary Codex chat, present the proposal and the `confirm_in_chat` reply from `status`. Only after the human replies,
   transcribe it with `python -m salmonpy.research record-chat {directory} --reply "EXACT_REPLY"`.
   For terminal fallback the human runs `python -m salmonpy.research accept {directory}` in their own
   terminal. An AI never runs it.
4. Reserve with `plan-attempt --confirmed`, launch exactly the confirmed stage with the
   site launcher outside Python, and record the observed state with
   `python -m salmonpy.research record-attempt {directory} ...`.
5. After every new/changed SCF, record the saved GS with `python -m salmonpy.research
   gs-record {directory} ...` (see `--help`), then stop. The human records adoption
   with `gs-declare` or a separate exact ADOPT GS reply via gs-chat-display and gs-record-chat. Reuse an already adopted saved GS
   without unnecessary SCF or repeated adoption.

At the start of every session, record the received Skill version and SHA256 under
"Skill receipt" in `progress.md`. If you use a SessionStart Hook, configure it in this
folder only (SALMONpy README, "Supply research instructions at session start").

Also edit `site.md` and `progress.md`. Missing values remain unknown; this folder
supplies no solver or executable. Never interpret audit success or folder creation
as permission to run. These records are operator declarations, not a solver
execution lock or proof of human approval.
