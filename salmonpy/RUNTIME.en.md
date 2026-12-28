# Prepare the calculation programs for DFT, TDDFT and FDTD

[Install the wheel and Si ZIP on Linux, Windows or macOS](WHEEL.en.md)

[日本語](RUNTIME.md)

The first LD/SBE test needs only a matching SALMONpy wheel:
`python -m salmonpy.quickstart`. Coordinate-grid FDTD states also use the matching
wheel calculation library; spatial MPI additionally needs compatible mpi4py/MPI.
DFT, TDDFT, bands, separate uniform-grid FDTD execution and electronic coupling
need their corresponding additional executable or shared library.

## Choose by how the program will be called

| Use | Required program | Guide |
|---|---|---|
| LD, SBE, pulses, geometry and analysis | SALMONpy wheel and task-specific extras | [First steps](README.en.md) |
| Serial/spatial-MPI coordinate-grid FDTD states | Matching wheel; compatible mpi4py/MPI for MPI | [FDTD conditions](FDTD_MATERIALS.en.md) |
| DFT/TDDFT/FDTD/bands in a separate process | Compatible executable | This page |
| Electronic and field calculations within one MPI job | Shared library built for the caller's MPI | [Coupling](COUPLED.en.md) |
| Fast-HSE ground states and propagation | Compatible fast-HSE calculation library | [Ground states](NATIVE_GS.en.md), [HSE](SHARED_HSE.en.md) |

Prefer a compatible binary distribution. Build explicitly when one is unavailable.
Importing or checking inputs never downloads, compiles, initializes MPI or starts a calculation.
Wheel compatibility does not establish compatibility of the additional calculation programs.

## Prepare programs on a supercomputer or cluster

First consult the site's user documentation: login and file transfer, modules,
recommended compilers and MPI, BLAS/LAPACK, Libxc and FFTW, permitted build nodes
and directories, job submission and launch commands, allocated resources, and
network access. Follow site rules for both building and calculation execution.

Copy the sources and required dependency files to the target facility and build
there with its compiler/MPI environment. Do not assume an executable built on a
local Mac can be transferred to the compute nodes. Stage dependencies beforehand
when the target cannot access the internet.

Use maximum optimization for production builds. Start from `Release`, select the
highest site-recommended optimization level and target-CPU settings, and inspect
and record the effective Fortran/C flags. The name `Release` alone does not prove
maximum optimization. Compiler options differ across sites; do not impose one
flag set everywhere. Treat fast-math settings that change NaN/Inf detection or
floating-point semantics separately from the optimization level. Keep lower-
optimization debugging builds separate from production builds.

Retain the required source/object audits for new builds, check required features,
and run a short functional test. Record the source revision, compiler,
dependencies, optimization flags and executable SHA256. For an unchanged,
validated executable, verify its recorded SHA256 when reusing it. Successful
input checks or builds must not automatically submit calculation jobs.

## Use an existing distribution

Check the OS, CPU, required features and compatibility with the installed Python package.
A standard SALMON executable need not contain SALMONpy's step/state interfaces.
Verify an installed distribution with:

```python
from salmonpy.runtime import load_runtime
engine = load_runtime('my-runtime', required=['tddft'])
```

Pass `engine` to the corresponding DFT/TDDFT/band `executable=` argument.
For Libxc-PZ/PBE, require `['tddft', 'libxc']`; do not replace it with a non-Libxc build.
Hashes and feature labels alone do not certify every input or the worker protocol.

Install from a trusted local catalog and its matching ZIP:

```sh
python -m salmonpy.runtime status --catalog downloaded/catalog.json --require tddft
python -m salmonpy.runtime install my-runtime --catalog downloaded/catalog.json --archive downloaded/RUNTIME_ZIP --require tddft
python -m salmonpy.runtime verify my-runtime --require tddft
```

Replace `RUNTIME_ZIP` with the actual calculation-program ZIP. The destination must be new.
The installer checks hashes, file inventory and ZIP paths. Hashes are not publisher signatures;
obtain the catalog from a trusted distributor. Public HTTPS catalogs are also supported.
For private assets, download through an authorized account before installing locally.

For Actions artifacts, unpack the outer ZIP and use the inner runtime ZIP plus `catalog.json`.
The dedicated `prepare` in the [Si starter](SI_INTRO.en.md) instead takes the outer ZIP.
For the Si starter, use a matching ZIP from its packaged distribution inventory. See [Si starter](SI_INTRO.en.md) for platform availability and obtaining the files.

## For developers preparing distributions

The manual **Runtime bundles and TDDFT integration** workflow, `scope=bundle`, builds
Linux x86_64 and Apple Silicon Mac configurations and checks relocation before uploading.
`scope=worker` is a shorter Linux-only check and does not produce distributions.
Configured jobs are not evidence of a passing run at a particular revision.
The ordinary wheel workflow checks the separate LD/SBE product. This full-runtime workflow
does not currently provide a Windows distribution.

## Build when a compatible binary is unavailable

Sources, inventories and audit tools are included in wheels. No upstream checkout is required.
Prepare the compilers, CMake, BLAS/LAPACK, and any required MPI/Libxc in the build environment.
The following example uses GNU Fortran/C and LP64 OpenBLAS; adapt compiler paths and library locations.

```sh
python -m salmonpy.runtime build NEW_BUILD --jobs 2 \
  --cmake-arg=-DCMAKE_Fortran_COMPILER=gfortran \
  --cmake-arg=-DCMAKE_C_COMPILER=gcc \
  --cmake-arg=-DBLA_VENDOR=OpenBLAS \
  --cmake-arg=-DOPENMP_FLAGS=-fopenmp \
  --cmake-arg=-DCMAKE_BUILD_TYPE=Release \
  --cmake-arg='-DCMAKE_Fortran_FLAGS_RELEASE=-O2 -ffree-line-length-none -fallow-argument-mismatch'
```

`--jobs` controls build concurrency, not calculation concurrency or a memory limit.
On macOS `/usr/bin/gcc` is usually Apple Clang; specify the actual GNU C compiler for this OpenMP example.
This guide does not establish a validated Windows full-solver build.

- Libxc: prepare its Fortran interface and add `--cmake-arg=-DUSE_LIBXC=ON` and `--cmake-arg=-DLIBXC_INSTALLDIR=LIBXC_PREFIX`.
- MPI: use the site's matching `mpifort` and `mpicc`, adding `--cmake-arg=-DUSE_MPI=ON`. Building MPI does not make a single-rank Python entry internally parallel.
- Fast HSE: add `--cmake-arg=-DUSE_HSE=ON`; the default is OFF. FFTW is required. The build can download a pinned FFTW if no installed copy is usable. Offline builds must provision it first and pass `--cmake-arg=-DFFTW_INSTALLDIR=FFTW_PREFIX`. See [details](../runtime/README.md).

Successful builds record `built-and-audited`, executable location and SHA256 in `build.json`.
Failures retain `build.log` and staged sources. Do not overwrite validated binaries.
A successful build/audit is not a material-convergence or all-features validation.

```python
import json
from pathlib import Path
from salmonpy.fdtd import SalmonExecutable
record = json.loads(Path('NEW_BUILD/build.json').read_text())
if record['status'] != 'built-and-audited':
    raise RuntimeError('runtime build did not complete')
engine = SalmonExecutable(record['executable'], record['sha256'])
```

The single maintained tree is `runtime/sources/solver`. State-ownership changes are already
integrated; do not apply historical extraction patches. Preserve the source and complete
application-object eigensolver audits during builds. Reusing an unchanged validated program
requires its recorded SHA256, not a new startup source/object audit.

## Compute nodes without internet access

1. Identify the target OS, CPU, Python, MPI and site modules.
2. Stage wheels, dependencies, calculation programs, inputs, structures, potentials and initial states on an authorized connected machine. Record provenance, licensing and hashes; keep credentials out of calculation inputs.
3. Transfer while preserving relative paths. Install local wheels with `pip --no-index --find-links`, and calculation programs with local catalog and ZIP files.
4. Run a small example within allocated compute resources. Successful management-node preparation or checking never automatically starts the calculation.

Resolve missing files before calculation; there is no implicit download or build.
Supply pseudopotentials as local files. GS/2 stores their references, SHA256 and provenance;
explicit acquisition is available through `salmonpy.pseudopotentials`; see [downloads](PSEUDOPOTENTIALS.en.md).
See [preparation-only operations](PREPARATION.en.md) and [structure files](STRUCTURE.en.md).

## Forces with NLCC potentials

NLCC forces require validation evidence tied to the binary and supported conditions.
Use `load_runtime(..., required=['nlcc-forces'])`, or
`load_validated_build(build_json, validation_json)` for a validated local build.
See [ASE Calculator](ASE_CALCULATOR.en.md) for verification and packaging instructions.
Implementation checks do not replace grid, k-point, SCF and force convergence studies.

## Reuse verification within one job

For many material points, explicitly reuse the initial complete verification:

```python
import secrets
from salmonpy.runtime import prepare_runtime_job, load_runtime
validation = prepare_runtime_job(
    'my-runtime', 'new-job-validation.json',
    job_id='CURRENT_JOB_ID', job_token=secrets.token_urlsafe(32),
    required=['tddft', 'single-rank'],
)
engine = load_runtime('my-runtime', required=['tddft', 'single-rank'], validation=validation)
print(engine.runtime_validation_report)
```

Neither call executes SALMON, initializes MPI, downloads or builds. Prepare once on the job leader
and distribute within that job. Never log or save the secret in inputs/checkpoints; create a new one
for the next job. Omitting `validation` uses complete verification on every load.
The metadata-based fast path is POSIX-specific; unsupported/unusable cases warn and use full verification.
For newly placed files, receipt preparation alone may wait about one second for
timestamps to settle. Uncertain clocks warn and fall back to full verification;
no wait is added to worker loads. Keep the bundle unchanged while using its receipt.
Every reused load still hashes the executable. It can skip rehashing ancillary files and scanning the tree,
but per-file metadata checks remain. This is not a security guarantee against malicious changes or
shared filesystems reporting unreliable change metadata.

For process-isolated TDDFT, pass `runtime_validation=validation` to both provider and backend.
Custom implementations need not participate. Shared-library loading is a separate operation.
The `mpi_runtime_receipt` example does not initialize MPI or run a calculation without explicit `--run`.
See [memory and measurement](MEMORY.en.md) and [MPI layout](DISTRIBUTED.en.md).

## State ownership and restart

| Goal | Current guide |
|---|---|
| Independent TDDFT states sharing one model | [SHARED_TDDFT.en.md](SHARED_TDDFT.en.md) |
| Different models used sequentially within one MPI group | [TDDFT_REGISTRY.en.md](TDDFT_REGISTRY.en.md) |
| Fast HSE and symmetry | [SHARED_HSE.en.md](SHARED_HSE.en.md), [FAST_HSE_SYMMETRY.en.md](FAST_HSE_SYMMETRY.en.md) |
| Ground states and interrupted SCF | [NATIVE_GS.en.md](NATIVE_GS.en.md) |
| Restart and failed-restore handling | [CHECKPOINTING.en.md](CHECKPOINTING.en.md) |
| External program calls | [API.en.md](API.en.md), [C_ABI.en.md](C_ABI.en.md) |

Sequential state switching is not concurrent threaded execution. Check each guide for supported
functionals, MPI partitions, formats and recoverable failures.

## CPU settings for launched calculations

When Python launches DFT, bands, FDTD or a TDDFT worker, `threads` sets the OpenMP thread count per process. Numerical libraries such as BLAS use one thread to avoid nested parallelism. With MPI, keep ranks × `threads` within the allocated CPU count. These settings apply only to launched child processes; the calling Python environment is unchanged. For calculations inside the calling process, configure its thread counts before starting it.

## Checking the installed combination

`python -m salmonpy.doctor` reports the SALMONpy version and the SHA256 of loadable bundled libraries. Keep this report when reproducing results or asking for help. If the bundled library version differs from the Python package, reinstall the same wheel or explicitly rebuild from source. Importing alone never builds or downloads anything.

Select separately supplied calculation programs by their interface, required features, supported platform and recorded hash. Matching version numbers alone do not establish supported calculation conditions or physical accuracy.

New solver ZIP filenames include a version and content identifier, and their catalogs record the whole-ZIP SHA256. Previously validated ZIPs retain their original filenames and hashes; use a registered artifact for the introductory example. A `.whl.sha256` supplied with a wheel identifies the complete wheel file.

On macOS 26 Apple Silicon, the SALMONpy 0.1.0a8 wheel was installed and tested under Python 3.10.22: LD/SBE quickstart, pulse/geometry/LD-fitting samples and two-rank MPI FDTD save/resume passed. This does not validate external DFT/TDDFT calculation programs or other operating systems.

Linux CPython 3.10 wheels were also installed in Debian 12 Docker environments
for ARM64 and x86_64 (emulated on this Mac). Both passed all 803 tests with extras,
quickstart, pulse/geometry/LD-fit samples and two-rank MPI FDTD direct restart.
This does not establish native x86 hardware performance, other Linux distribution
behavior or support for external DFT/TDDFT calculation programs.

## Catalogs, bundle checks and job receipts

Catalog inspection checks the catalog format and filters candidates by platform and features. It does not download or validate every candidate's files. Full `load_runtime` verification checks the selected bundle's platform, required features, executable inventory and file hashes. These checks are not publisher signatures or certification of physical accuracy.

An unusable job receipt warns and falls back to full bundle verification. This does not translate an older schema. Corruption or missing required features found by full verification still prevents using that bundle. Successful verification never starts a calculation.

### What NLCC validation records establish

Loading checks the executable, validated source and supported scope against XC/core-force test evidence and an application reference. The scope is the recorded CPU, unpolarized, NC-UPF and XC conditions. Test identities, rank/thread cases, evidence hashes and finite bounded errors are checked. An MPI-linked build additionally requires matching MPI evidence.

This checks consistency of records from a trusted validation process; it does not rerun forces or independently authenticate the reported measurements. Corrected matching records can be reloaded. Do not transfer a successful label to a different source or scope. Grid, k-point and SCF convergence for the user's material remain separate.


## Check XC support before submitting

```sh
python -m salmonpy.runtime check-input --executable SALMON_PATH \
  --sha256 RECORDED_BINARY_SHA256 --input gs.inp
```

For SALMON DFT/TDDFT/band namelists, compare the requested XC with the selected
executable's compiled Libxc enabled/disabled branch. No solver, MPI or submission
is started. Required Libxc with absent/unknown support is rejected; merely linking
a library is insufficient. Builtin PZ is not required to use Libxc. This does not
validate every functional ID, shared-library ABI, site MPI or physical convergence.
Thermal jobs have a [checked preparation entry](THERMAL_DISORDER.en.md#inspect-before-submission-and-prepare-gsresponse-jobs).

### Job receipts versus input checks

`prepare_runtime_job`/`load_runtime` verify files without initializing MPI or executing SALMON. Receipt reuse still rehashes the executable; only auxiliary-file verification is conditionally reused. An unusable receipt warns and falls back to full verification; actual corruption or missing required capabilities still rejects the bundle.

This does not replace pre-submission input checks, build-time forbidden-solver audits or human review of research settings. `check_job` and `runtime check-input` are separate explicit checks; a receipt alone establishes neither input suitability nor execution approval.
