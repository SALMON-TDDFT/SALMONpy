# Build and distribute SALMONpy wheels

Users with a matching wheel should start with [README.en.md](README.en.md).
This guide is for building the package and validating distributions.
LD/SBE libraries are included; the separate DFT/TDDFT/FDTD executable is not.
The corresponding solver sources are included for explicit builds described in [RUNTIME.en.md](RUNTIME.en.md).

## Supported wheel targets

CI targets Linux x86_64, Windows AMD64 and macOS arm64 (Apple Silicon).
Intel Macs are no longer supported. Previously published artifacts are unchanged.

## Historical wheel validation

The 2026-11-23 wheel CI
passed at `35a7f6c5`, merged into SALMONpy main as `82194785`.
All 20 CPython/OS wheels were built, repaired, installed and tested from one checked source archive.

| Platform | CPU | CPython | Scope |
|---|---|---|---|
| macOS 15 | arm64 | 3.10–3.14 | LD/SBE wheel and Python interface tests passed |
| macOS 15 | x86_64 | 3.10–3.14 | Same |
| Linux manylinux_2_28 | x86_64 | 3.10–3.14 | Same |
| Windows 2022 | AMD64 | 3.10–3.14 | Same |

The CI macOS deployment target is 15.0. Inspect the actual wheel tags and bundled dependency
requirements; successful CI is not a claim of support for every OS release or machine.
Linux arm64, Windows arm64, musl, free-threaded Python and PyPy are not in this matrix.
Wheel results do not validate full electronic/FDTD solvers, physical observables or site MPI.
The Linux source/host-contract CI
separately built the MPI library from tracked files and passed C/Fortran query and parser checks without GS calculations.

## Build from a source checkout

Use a Fortran/C compiler, CMake and Python with scikit-build-core.
The lightweight package links Accelerate on macOS and LP64 OpenBLAS on Linux/Windows.
The separately built GNU Fortran full solver uses its own documented BLAS configuration;
do not infer its compatibility from the smaller LD/SBE libraries.
Windows source builds need a matching compiler/binutils/LP64 OpenBLAS toolchain; CI uses MSYS2 UCRT64.

```sh
python -m pip install build
python tools/check_forbidden_eigensolvers.py --source-root native
python -m build
```

This builds an sdist and then its wheel. Set compiler paths through the build environment.
CMake retains configure, incremental source and application-object eigensolver checks;
do not bypass them. Source audits inspect only the current build source, not historical snapshots.
The compiler's object inspection tool must be available (`nm` in the GNU configuration).

## Bundle binary dependencies before redistribution

A locally built wheel may still reference libraries installed on the build machine.
Use delocate on macOS, auditwheel on Linux or delvewheel on Windows.
For Linux repair, install a compatible `patchelf` as well. The auditwheel used
in the 2026-12-03 check requires patchelf >= 0.14.5; Debian 12's 0.14.3 was too
old. In the isolated build environment, a binary install avoids that mismatch:

```sh
python -m pip install --only-binary=:all: auditwheel 'patchelf>=0.14.5'
```

Then run:

```sh
python tools/repair_ld_wheel.py dist/WHEEL_FILENAME.whl wheelhouse
python -m pip install --only-binary=:all: wheelhouse/WHEEL_FILENAME.whl
```

Replace the filename with an actual wheel. Keep compiler/BLAS dependency licenses with the package;
see `packaging/ld/licenses` and LICENSE.THIRD-PARTY. The repair tool checks ctypes-loaded dependencies,
refreshes installed-library SHA256 records after relocation, and updates wheel RECORD hashes.
CMake also writes checksums after its install-time binary changes: source installation does not
require repair merely to make hashes match. Repair is still needed for portable redistribution.
Hashes check integrity, not publisher authenticity.

## Verify the installed product outside the checkout

```sh
python -m salmonpy.quickstart
python "SOURCE_DIRECTORY/tools/test_installed_ld.py" "SOURCE_DIRECTORY" --suite full
```

Replace `SOURCE_DIRECTORY` with the source directory’s absolute path. Run from outside it using the target installed environment.
The runner rejects importing the source checkout. `--suite core` checks public APIs, LD/SBE,
manual/example availability and the first-use entry. `--suite full` runs the complete suite;
optional dependency checks are skipped only when the feature is not installed.
Install task-specific extras when validating them. Restart Python after replacing compiled libraries.
A missing numerical symbol such as `sp_convergence_check` means the library is not from the matching
source revision; rebuild explicitly or install a matching wheel. Do not add a Python numerical fallback
or silently skip required kernel tests.

The installed examples, manuals and task catalog are part of the wheel. These build/test helper
commands require the source distribution or checkout. None runs during ordinary import.

## Automatic and manual CI

Every pull request runs the shared static checks. Edits to ordinary docs end there.
Changes confined to listed research test modules and ordinary docs run the source
regression on all three platforms without building wheels. See `tools/ci_plan.py`.
Packaged resources, product code, structural changes and uncertain differences
retain the installed full suite, which already includes the research tests.
The coverage job checks that every selected job succeeded.

For distribution checks, `ld-wheels.yml` checks one sdist before all three OS jobs
build their 15 wheels from it. When only existing bundled solver Fortran files
and their inventory JSON files change, each OS builds the CPython 3.12 wheel
and runs the full suite. The native export and ABI checks remain mandatory.
Mixed, structural and unrecognized changes keep the complete matrix. The unrepaired wheel must pass the initial checks.
Each OS runs the full suite on CPython 3.12 with bands and plot extras, plus core
checks in a separate NumPy-only environment. Other Python versions run core checks.
A new run supersedes a stale run for the same PR.

`native-contract.yml` separately checks inventories, a tracked-only export, audited MPI build,
and GS-free C/Fortran query/parser contracts. Keep this required for source, inventory and packaging changes;
such commits must not use `[skip ci]`. This verifies a different product from LD/SBE wheels.
Real-material observable reproduction and convergence campaigns are not required automatic CI.

`runtime-bundles.yml` is manual: `scope=worker` is one Linux serial worker check;
`scope=bundle` performs broader integration and distribution. NLCC validation is also manual.
Do not launch physical campaigns for documentation/configuration edits. Input preparation never dispatches CI.

For configuration-only checks use actionlint and
`python tools/test_ci_configuration.py` (Python3.12+, PyYAML). Task records and canonical packaged Markdown guides are validated read-only by
`python tools/check_manual_catalog.py`. There is no generated guide-text copy.

## Availability and historical evidence

The package is a development release and has not been published on PyPI.
Actions artifacts and tagged releases are distinct; access follows repository permissions and artifact retention.
Do not advertise a download URL or runtime capability without checking the actual artifact/version.
The fixed 2026-11-14 Si runtime is historical and needs worker-protocol revalidation for the current Python package;
see [SI_INTRO.en.md](SI_INTRO.en.md). Its earlier numerical results do not certify later binaries.

Historical CI logs are excluded from this snapshot.
Their machine-specific compiler paths and old patch commands are not current installation instructions.
Current solver sources live in `runtime/sources/solver`; shared-kernel paths are recorded in `runtime/source.json`.
Fast HSE has additional FFTW dependencies; see [runtime/README.md](../runtime/README.md).

## Artifact identity

Use a new package version for changed published artifacts; do not replace files
under an existing release name. Local test wheels are not published releases.
The Python version, wheel METADATA version and installed calculation-library
`.version` record must agree; `tools/test_wheel_native_hash.py` checks this as
well as the installed binary hash, including after wheel repair. Keep whole-wheel
SHA256 records alongside distributed assets. The binary SHA256 can differ across
platforms or builds with the same source version; it is an identity, not a claim
of numerical equivalence. External solver compatibility remains feature/interface
based and is not inferred from package-version equality.

After dependency repair, the repair command checks the final wheel's package and
library versions and its installed-library hash before copying it to wheelhouse.
It also writes `WHEEL_FILENAME.whl.sha256`, the SHA256 of the complete wheel.
The existing wheel CI uploads both files; no additional build matrix is needed.
New separately packaged solver ZIPs include the packaging version and manifest
SHA256 in their names. Their catalogs retain the whole-ZIP SHA256 and record
`packaged_with`; this records origin, not an exact Python-version requirement.
Previously validated assets keep their original names and hashes.

## Python 3.10 local validation (2026-12-03)

SALMONpy 0.1.0a8 was built as a CPython 3.10 wheel, repaired and installed in
independent Python 3.10.22 environments on macOS 26 arm64. NumPy 2.2.6 alone ran
the LD/SBE quickstart and the full suite (802 tests, 45 skips, no failures).
With ASE 3.29.0, Matplotlib 3.10.9, SciPy 1.15.3, f90nml 1.5.0 and mpi4py 4.1.2,
the suite passed with one filesystem-dependent skip. Pulse/geometry/LD fitting
examples and two-rank MPI field checkpoint/retry checks also passed. These results
cover this Mac and bundled kernels; they do not validate external DFT/TDDFT
programs or other operating systems.

## Linux local validation (2026-12-03)

A CPython 3.10.22 wheel was built, audited, repaired and installed on Debian 12
ARM64 in local Docker, limited to four cores and 4 GiB. The repaired wheel is
tagged `manylinux_2_34_aarch64`. The minimal environment ran 803 tests with
44 optional skips; the ASE/plot/fit/MPI environment ran all 803 without skips
or failures. Quickstart, pulse/geometry/LD-fitting examples and two-rank MPI
direct restart/retry also passed. This uses no additional GitHub Actions run
and does not validate external DFT/TDDFT programs or a multi-node facility.

The matching x86_64 wheel was also built/repaired/installed in local Docker
x86 emulation on this Apple Silicon Mac: `manylinux_2_35_x86_64`, Python 3.10.22.
Its minimal suite passed 803 tests with 44 optional skips; the extras suite passed
all 803 with no skips. The same samples and two-rank MPI direct restart/retry passed.
Emulation validates execution here, not native x86 hardware performance or
other Linux distributions. No additional CI was dispatched.
