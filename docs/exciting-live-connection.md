# exciting sodium live A/J connection

This experimental adapter binds a separate, serial exciting RT-TDDFT worker to
an existing SALMONpy `MaterialBinding`. It uses the existing point routing and
physical-current feedback in `ResponseSession` and the coupled field stepper.
The worker may use OpenMP threads. Each independently evolving material point
owns its own worker and dedicated directory. No new inter-group MPI operation
is introduced.

## Optional source installation for Linux and WSL2

Use a SALMONpy source checkout. Obtain the [official sodium archive](https://www.exciting-code.org/home/about/exciting-sodium)
(sodium-230, SHA256 `ae0e6e608da211317cf8100a3a901f80be746acfe9b74be102138631a9a1c69a`).
No binary, automatic download or extra Python dependency is added to the wheel.
Use a new permanent prefix on a Linux filesystem, without spaces. On Windows
use a Linux Python and SALMONpy inside WSL2. Native Windows is unsupported.
WSL2 has not been tested. For HPC build on a CPU compatible with the workers
(upstream uses `-march=native`) and keep the full prefix at its original path.

Debian 12 prerequisites include Python 3.10+, CMake 3.25+, make, gcc, g++,
gfortran, binutils, patch, tar, gzip, xsltproc, libopenblas-dev and libfftw3-dev.
Use GNU compilers in a clean environment. FoX and Libxc 7 are built locally.
The solver uses OpenMP with MPI, ScaLAPACK, IDieL and spglib disabled.

```sh
python3 tools/install_exciting_sodium.py "$HOME/sodium-live" --archive ./exciting-sodium.tar.gz -j 4
# Save the printed manifest digest independently. Check it before each use.
python3 tools/install_exciting_sodium.py "$HOME/sodium-live" --verify "$SAVED_MANIFEST_SHA256"
```

Installation never starts a calculation. Keep the original archive, patched source,
build directory and logs. Use only a successful verified installation. Read
`executable` and `sha256` from the verified `sodium.json` for the transport
below. This build inventory does not replace an observed external runtime
manifest or human review of GS provenance. Rebuild into a new prefix after
toolchain or ABI changes. Do not copy Mac STATE files into a Linux calculation.

The two pinned patches implement the live protocol and the Si reference
local-orbital 1/r correction respectively. The installer also transcodes a
Latin-1 comment in sortnodes.f90 for UTF-8 audit. Apple's Accelerate ABI
changes do not apply to this OpenBLAS build.

### Distribution boundary

SALMONpy remains Apache-2.0. The worker is an independent executable using
text pipes. No exciting objects are linked into SALMONpy. The optional
worker patches are supplied under GPL-2.0-or-later with the upstream code.
Keep the upstream LICENSE, COPYING, attribution and dependency notices.
The installer retains the matching archive, changes and build scripts locally.
It does not grant clearance to redistribute binaries. Before separate binary
distribution provide complete corresponding source including build scripts,
dated modification notices and all applicable dependency licenses.
See [GPL v2 sections 2 and 3](https://www.gnu.org/licenses/old-licenses/gpl-2.0.html)
and [Apache compatibility guidance](https://apache.org/licenses/GPL-compatibility.html).

## Supported initial configuration

An unpatched sodium executable cannot speak this protocol.

Live operation is enabled by the child environment `EXCITING_SALMONPY_AJ=1`.
Use the saved GS, fresh RT propagation (`do="fromscratch"`), velocity gauge,
`fieldType="total"`, no predictor-corrector, fixed ions, `subtractJ0="false"`
and `saveState="false"`. The initial vector potential is zero. Use a zero
amplitude laser in the XML; live operation replaces the prescribed field at
subsequent endpoints. Set the worker's time step and endpoint to the requested
number of electronic intervals. Initially use the same AETRS integrator and
basis as the saved Si controls. The design accepts three Cartesian components;
no polarization projection or baseline subtraction is applied by SALMONpy.

## Quantities and interval order

SALMONpy passes its velocity-gauge `A/c` in atomic units. The worker reports
its own atomic-unit speed of light, which the adapter verifies and uses to
convert to exciting's `A`. For exciting's `rttddft_CurrentDensity`, the
paramagnetic current contains the negative momentum expectation divided by
the cell volume; the diamagnetic contribution is `-N_val A/(c Omega)`.
`total_components()` is therefore physical charge current density in atomic
units, with no additional sign or volume factor needed.

The worker independently evaluates J0 after GS-based RT initialization.
For each interval `n`, it receives its index and endpoints and the new A.
The existing propagator uses the retained Hamiltonian at the start (and the
previous Hamiltonian when required by that integrator). At the endpoint it
updates the paramagnetic current, places the received A in the diamagnetic
current and current Hamiltonian, and returns total J after the normal step
output. The next SALMONpy field update can use that J. The internal induced
vector-potential evolution is bypassed in live mode; polarization integrates the
accepted current by the trapezoidal rule. The prescribed-field path remains
available when the live environment flag is absent.

The text protocol on stdin/stdout uses decimal round-trip precision:

```text
EXCITING_AJ READY <dt> <c> <last_step> 1
EXCITING_AJ J0 <time=0> <Jx> <Jy> <Jz>
A <n> <t_start> <t_end> <Ax> <Ay> <Az>
EXCITING_AJ J <n> <t_start> <t_end> <Jx> <Jy> <Jz>
EXCITING_AJ DONE <last_step>
```

The host checks interval order, times and finite values, and it requires the
final completion frame and exit code zero before accepting the final response.
A missing, malformed, timed-out or nonfinite response closes the worker; its
state cannot be retried. The patch checks finite scalar inputs and outputs and
rejects mismatched interval indices and times before propagation. There is no
checkpoint or resume protocol in this initial interface.

## SALMONpy binding

After the executable and all dependencies have been pinned and the actual run
approved through the research workflow, provide a factory for each point. The
following is an API usage fragment, not an execution proposal.

```python
from salmonpy.exciting_live import bind_exciting, open_exciting_transport


def connect(point_id):
    return open_exciting_transport(
        executable=verified_executable,
        executable_sha256=verified_executable_sha256,
        directory=prepared_point_directories[point_id],
        input_sha256=fixed_input_hashes[point_id],
        threads=4,
    )


binding = bind_exciting(
    key="Si-exciting",
    identity=fixed_model_identity,
    transport_factory=connect,
    timeout=120.0,
)
bindings = {point_id: binding for point_id in prepared_point_directories}
```

Pass `bindings` to the existing `ResponseSession` at the matching electronic
`dt`. The input hashes must include `input.xml`, `STATE.OUT`, species XML and
all other files read by the worker. The identity should include the fixed
executable, saved GS and input digests. The factory checks provided hashes
before launching in the dedicated point directory. It collects stdout/stderr
in new logs and verifies process completion. It refuses to overwrite those
logs. Runtime library validation and preparation of the fixed input set
remain the responsibility of the reviewed research launch procedure.

## Validation boundary

The source patch and synthetic stream tests establish the interface contract.
A real run still requires rebuilding the diagnostic Accelerate executable and
comparing the same prescribed A at all endpoints, J0 and all J components,
then testing one-point feedback with the saved Si state. No interface test
establishes the converged dielectric function, the stability of a film or
multi-process exciting support.

## Linux validation scope

Debian 12 amd64 under emulation on Apple Silicon, GCC 12.2, Python 3.10:
source preparation, CMake build with an incremental radial correction,
object/archive audit, inventory verification and startup without input were
tested separately. Missing input.xml produced a diagnostic with status 0.
Require the stream completion marker as well as exit status. The GNU linker
reported an executable stack for mod_coulomb_potential.f90.o and readelf
confirmed RWE for libexcitingLib.so. Review before deployment on hardened
clusters. Do not disable host protections. No Linux Si physics or Windows
equivalence is claimed.
