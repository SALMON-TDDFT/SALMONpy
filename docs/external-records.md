# External ground state and runtime records

The external-electron response interface can consume native ground-state formats
such as exciting `STATE.OUT`. The external records preserve the original files
and provide a pinned inventory for a research proposal, a review, or a subsequent
worker preparation. All APIs in `external_gs` and `external_runtime` are offline.
They read explicitly designated existing files and write a new JSON manifest;
there is no conversion, solver execution, dynamic loading, build or GS adoption.

## Record a runtime

```python
from salmonpy.external_runtime import record_runtime, inspect_runtime

runtime_sha = record_runtime(
    runtime_manifest_path,
    solver="exciting", version="sodium",
    executable=verified_executable,
    libraries={"BLAS": resolved_blas_file, "Fortran": resolved_fortran_library},
    abi={"status": "observed", "details": {"blas": "LP64", "fortran_integer_bits": 32}},
    abi_evidence={"abi-probe": saved_abi_probe_log},
    dependency_status="declared",
)
report = inspect_runtime(runtime_manifest_path, runtime_sha)
```

The example ABI fields are illustrative. Use the actual saved evidence from the
selected executable, including compiler, architecture, BLAS/LAPACK integer width,
Fortran complex ABI and MPI ABI when applicable. ABI evidence files are pinned in
the same inventory as the executable and libraries. Resolved paths, platform and
logical names are recorded. For missing evidence use `abi={"status":"unknown",
"reason": ...}`; for incomplete dependency enumeration use
`dependency_status="unknown", dependency_reason=...`. System shared caches or
unavailable library files must be described in that reason until independently
verified. A declared list may be empty for a documented static executable.

Verification reports each file status and host equality. It establishes the
recorded bytes at the time of inspection. ABI compatibility and actual dynamic
loader targets require independent observations; the report explicitly marks
those as unverified. Existing runtime loader diagnostics remain applicable.

## Record a saved external GS

```python
from salmonpy.external_gs import record_ground_state, inspect_ground_state

gs_sha = record_ground_state(
    gs_directory,
    solver="exciting", version="sodium", material_id="Si",
    conditions=gs_conditions,
    files={"STATE.OUT": "state", "input.xml": "input", "Si.xml": "species",
           "INFO.OUT": "diagnostic"},
    runtime_manifest_sha256=runtime_sha,
    convergence={"status": "converged", "basis": "saved INFO.OUT SCF observation"},
)
report = inspect_ground_state(gs_directory, gs_sha,
                              expected_conditions=gs_conditions,
                              expected_runtime_sha256=runtime_sha,
                              expected_solver="exciting")
```

The example names are solver-specific. Declare all restart files plus exact
original inputs, model/potential and species files as applicable. Conditions
should include cell, atomic coordinates, basis/cutoffs, k mesh and offsets,
occupations, functional and SCF limits. The conditions and convergence are
caller-supplied observations. Use an explicit convergence `unknown` with a
reason where required. `external-ground-state.json` is created beside the saved
files and cannot overwrite an existing manifest. Subsequent comparison is
relative to the chosen GS directory, so the record can travel with the GS archive.

The research harness accepts the inventory through `research_gs.record_completion`
with `archive_format="external"` (CLI `gs-record --archive-format external` and
`--archive ... --manifest-sha256 ... --converged yes|no`). Its convergence claim
must match the saved GS observation. A successful inventory enters the existing
human-adoption-pending state. The review includes external solver, conditions,
convergence, and the original runtime manifest digest. It grants no launch or
adoption permission.

## Prepare exciting live coupling

Pass the optional `runtime_manifest`, `runtime_manifest_sha256`, `gs_directory`,
`gs_manifest_sha256` and `gs_conditions` to `open_exciting_transport`. Before
opening logs or launching, it rechecks the recorded runtime files, host and
solver identity, declared dependencies and observed ABI evidence, and the GS
files, solver version, reported convergence, expected conditions and prepared
worker input hashes for saved state and species. The GS runtime digest identifies
the producer, which may differ from the live adapter executable. The existing
fixed `input_sha256` and executable hash are still required; the RT input can
legitimately differ from the GS input. Real worker preparation must follow the
existing research approval and eigensolver audit procedures. Other solver
adapters can use the same inventory APIs without assuming an exciting file layout.
