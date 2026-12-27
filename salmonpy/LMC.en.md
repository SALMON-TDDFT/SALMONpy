# Connect an external electronic program to light propagation

An external material program can receive a field and return physical charge current to SALMONpy's electromagnetic calculation. Communication uses MDI. The first interface covers **A → charge current j** for periodic velocity-gauge calculations. Elk and Octopus need matching connection implementations; installing SALMONpy does not make their unmodified executables compatible.

## Prepare a proposal before execution

On a login or preparation machine:

```bash
python -m salmonpy.examples.lmc_connection --write-input connection.json
# Edit ranks, material/point IDs and dt in connection.json.
python -m salmonpy.examples.lmc_connection --input connection.json proposal.json
```

Both commands finish after writing inputs or a proposal. They do not initialize MPI, launch programs, compute a GS or propagate a response. Use new output filenames. Present illustrative dt and other values, comparison quantities/figures and resource requests to the user before adoption. This proposal does not certify engine compatibility or physical convergence.

## Connection workflow for external-code developers

When adding an interface to an external code, use the provider's integration
guide/checklist. Map GS loading, initial J0, one interval, endpoint current,
persistence and cleanup to real code paths. The connection Skill provides
navigation and existing tests; it does not duplicate the specification or checker.

Use the specification provider's `lmc_conform.py`, schemas and fixtures.
The independent checker is not bundled with SALMONpy; supply its location explicitly.
Unlike the preparation example, this operation launches the program in the target.
Confirm the actual target, conditions and resources before execution.

```bash
python -m salmonpy.lmc conformance --checker CHECKER_PATH --target TARGET_JSON --out NEW_RESULT_JSON --python PYTHON_WITH_PYMDI
```

The first target is a separate reference Lorentz engine over MDI/TCP. Fixtures
for actual TDDFT are not provided. There is no automatic switch to arbitrary
material programs, MDI-MPI or cluster submission. The checker's `ids` only lists
requirements. Its default specification is the canonical one; SALMONpy passes
no alternate-spec override.

The Python function `run_conformance(checker, target=..., output=..., python=...)`
returns `(exit_code, report)`. It refuses existing output before launch, then
checks `spec_canonical is True`, exit/status agreement, the requested target's
raw-JSON hash and stage. To inspect an existing report, use
`check_conformance_report(document, exit_code)`: this checks the format and
canonical/status boundary only, not full schema validity or target correctness.

Exit 0 / `conforms` applies only to the reported target/version/stage/test scope;
1 / `fails` reports mandatory failures; 2 / `incomplete` reports untested mandatory
requirements; 3 / `error` reports checker/input/execution errors. Missing, unreadable
or contradictory output is not success. The checker owns aggregation; SALMONpy
does not repeat it. Partial `--only` success and reference self-tests cannot
establish whole-target conformance. Present `failed_required` and
`untested_required` with their evidence/logs. Conformance is not physical
convergence, human GS adoption, research completion or next-stage permission.

Zero failures is necessary for conformance, but not sufficient. If `verdict.failed_required` is empty while `verdict.untested_required` remains, report `incomplete` as “no failures, incomplete coverage”; do not promote it to a pass. Do not require a fixed number of passed reference-engine tests: inspect the target, specification, stage, required-item results and verdict as coverage changes.

When a load fixture references a bundle or GS files, list those files in the provider target's `fixtures.files`. They are staged relative to the prepare document's directory; omissions are input errors before testing starts. A mock engine passing load checks does not validate a real TDDFT code's GS identity, endpoint current or direct restart. Use fixtures and independent evidence appropriate to that real code.

Initial-field ownership is separated in draft 0.16: EM-23 is the field-side
SETUP delivery obligation; ED-59 requires the matter side to retain the received
t0 field as the previous field for its first update, without replacing it by
zero. Consult the result for ED-59 test coverage; do not infer it is verified.

## Requirements

- A compatible SALMONpy wheel. FDTD and combined restart also require a compatible electromagnetic calculation library; see [runtime preparation](RUNTIME.en.md).
- `pymdi==1.4.40`, and mpi4py compatible with the site's MPI when using MPI. Optional dependencies are grouped as `salmonpy[lmc]`. SALMONpy is not on PyPI: obtain a matching wheel and explicitly install the required dependencies.
- The provider's agreed Codec, MDIChannel, schema/semantic validator and requested/actual-physics checks, supplied through `salmonpy.lmc.Protocol`. Independent distribution of the protocol/reference components is being arranged; SALMONpy alone does not supply an adapter for the external executable.
- A saved GS, preparation report and human adoption record. After a new GS, save it, present the residual plot and end the stage. Continue only after human review.

Ordinary LD/SBE use needs neither MDI nor MPI. Importing `salmonpy.lmc` initializes no MPI, starts no communication, downloads nothing and compiles nothing.

## Python interface

`Protocol` takes six callables supplied by the protocol implementation:

| Argument | Responsibility |
|---|---|
| `codec_factory` | Agreed JSON/array/status framing |
| `mdi_channel_factory` | Wrap a handle already accepted by the caller |
| `validate` | Structure and semantics of declarations, preparation, adoption, SETUP and manifests |
| `check_actual` | Compare preparation requests with actual GS conditions |
| `check_setup` | Check returned boundary, response and symmetry |
| `check_drive` | Check that supplied fields preserve the adopted symmetry |

SALMONpy does not introduce a second framing specification. Missing checks are rejected; arbitrary callbacks are not proof of scientific correctness. Use checks and evidence for the actual chosen engine.

Execution order:

1. Launch host and engine through the site's launcher. Do not nest MPI launchers inside Python.
2. For MPI transport, initialize caller-owned MPI before MDI. Use MDI's code-local communicator, rather than the full MPMD world.
3. Only program-local rank 0 accepts handles and calls `protocol.mdi_connection(mdi, handle, owner_comm=comm)`. This wrapper does not initialize anything, accept handles or send declarations.
4. Call `connection.declare(sites=N)`, then `prepare(request)`. For a new GS, save the report/figures and stop.
5. Load the same adopted GS, call `accept(review, reviewed=original_preparation)`, then `setup(request)`. Install J0 in the first field update.
6. Call `advance(A)` once per electronic interval. Call `finalize()` on exit. The caller remains responsible for MPI finalization.

A passed directly to `connection.advance` is the protocol's physical vector potential. SALMONpy response sessions use **A/c**; `LMCConnectionOwner` converts through existing Fortran routines. The result is physical charge current; no background current is subtracted. Declaration and SETUP check point/component mapping, units, gauge, c and time conventions. This route sends one endpoint field with shape `(1, N, 3)` and receives endpoint current `(N, 3)`. Distributed grid fields, magnetic driving and molecular length-gauge driving are outside this first interface.

## Combined field, matter and history restart

`ProgramRootBroker` and `BrokerResponsePhase` connect the handle-owning program root to material groups through the [response session](DISTRIBUTED.en.md). Each `LMCConnectionOwner` owns independent evolution. Point callbacks consume received data and do not perform hidden MDI exchanges.

- Endpoint only: `EndpointConnection.save_checkpoint(root, generation)` returns a descriptor. Call `restore_checkpoint(descriptor)` on a separate ACCEPTED client, never over an active READY client.
- Combined save: all host ranks call `save_coupled_checkpoint(stepper, comm=comm, connections=owners, storage_root=root, generation=g)`. Only program-local rank 0 supplies the `owners` mapping.
- Combined restore: call `restore_coupled_checkpoint(stepper, descriptor, comm=comm, connections=owners, storage_root=root)`. Open separate clients using the original review and new GS-load report. Install only after field, matter and extrapolation histories agree. Restore saved k/Jk and continue without replay.

The first combined strategy requires the same MPI layout, inputs/build, uniform-grid E/H FDTD and LMC response points throughout. Field-local LD/PML state is included. Keep the original shared GS assets, manifests, component files and supplied review records. Other SALMONpy restart formats have their own scope; see [checkpointing](CHECKPOINTING.en.md).

Handled candidate-check failures discard candidates and preserve the active state and output. An engine that fails during an update becomes INVALID; remote in-process rollback/retry is not promised. Start a new connection from a completed generation. Lost MPI processes and failure while installing an already prepared field state are outside ordinary checked-candidate preservation.

## Evidence boundary

Real MDI TCP and MPI transports have been tested with synthetic material engines. Combined persistence uses actual FDTD plus LD/PML and multiple MDI/TCP models with 3/4 host ranks (1/2 field ranks), restoring electronic boundary 37 / optical boundary 148. A separately launched host MPI job also matches uninterrupted execution. This is software consistency evidence, not validation of real-material accuracy, Elk/Octopus adapters, arbitrary layouts or every field solver.
