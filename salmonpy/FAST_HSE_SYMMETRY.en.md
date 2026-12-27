# Use k-point symmetry in HSE calculations

Before choosing MPI ranks, check [hybrid symmetry and exchange options](RESEARCH_WORKFLOWS.en.md#hybrid-selection).

[日本語](FAST_HSE_SYMMETRY.md)

Group symmetry-equivalent k points to reduce computation. Among the hybrid functionals in [SHARED_HSE](SHARED_HSE.en.md#hybrid-functionals-covered), this route covers HSE06. Both the crystal and the driving field must preserve the retained symmetry.

## Supported conditions

- Periodic, fixed-ion, unpolarized HSE calculations on CPUs. This does not imply SOC or molecular support.
- k-point decomposition per electronic MPI group, with no more ranks than representative k points. One and two ranks are validated; larger groups are accepted but unvalidated.
- Taylor and PT-CN propagation: `hse_taylor4` supports factor off/strict/learned; `hse_ptcn` supports off/learned.
- A calculation library supporting symmetry, with a consistent GS, k-point and symmetry input bundle.
- Keep the same MPI decomposition for save/resume. Resuming does not replay accepted time steps.

## Enable it from Python

Symmetry is disabled by default. Enable it explicitly:

```python
from salmonpy.fast_hse_mpi import NativeFastHSEBackend

backend = NativeFastHSEBackend(build_record, work_root, allow_symmetry=True)
```

`build_record` identifies the compatible calculation library; `work_root` is a new working directory.
See [independent HSE states](SHARED_HSE.en.md) for creating multiple calculations from a GS.
There is no automatic switch to a symmetry-disabled calculation or conversion of a different GS.

## Field direction and symmetry

Supply Cartesian three-component A/c. x, y, z and circular polarization are supported, provided every retained symmetry operation leaves A/c unchanged at every step.
For example, C2z can preserve a z-directed field, and mirror-z can preserve an xy-plane field or circular polarization. Use only operations also compatible with the actual atoms and grid.
Direct standalone HSE state calls reject incompatible fields before updating.
In FDTD coupling, the material adapter projects A/c with the same symmetry projector as the current.
A subgroup retaining only [001] removes x and y, while pure translations preserve all components.
The field and observation history retain the original samples. Restart checks the electronic A/c against the projected sample.
Choose a subgroup that allows all physically relevant polarization changes. Full-k calculations are not restricted to z-directed fields.

## Input and save/resume

Protected coupled restore checks the staged Fortran step, A/c and current against the saved record
before publication. A mismatch discards the candidate. Direct restore stops on mismatch
after loading and cannot roll back. Rebuild older MPI libraries without the staged endpoint
query and older workers that omit A/c from the load reply.


Check `sym.dat` and the operations selected by `yn_symmetry`. Each operation in `sym.dat` has three rows of four real values. Input values are not filled in or rewritten.
Prepare the cell, atoms, grid and representative k-point weights as one consistent material description. General cells also require compatible grids and retained symmetry operations. Input units are atomic units.

The `mpi_mixed_native` verification sample accepts `--hse-symmetry`. It also needs an equivalent full-k GS for reference comparison, supplied with `--hse-reference-bundle FULL_K_BUNDLE`. Use `--hse-ranks 1` or `--hse-ranks 2`.
Save the field, LD, SBE and electronic states together at the same completed step. See [checkpointing](CHECKPOINTING.en.md).

## Check your results

Small tests compare full and reduced k points, independent states and resumed calculations. They do not establish physical convergence for arbitrary materials. Check k-point, grid-spacing and time-step convergence for your material and waveform.



### Single-host launch check

Use the same launcher for synthetic tests and production. This example assumes permission for 16 cores.

```sh
python -m salmonpy.local_mpi --cores 16 -n 12 --threads 1 --blas 1 --check-only
python -m salmonpy.local_mpi --cores 16 -n 12 --threads 1 --blas 1 -- python -m mpi4py driver.py
```

The check budgets local ranks × OpenMP × BLAS for nested execution. Thread settings apply
only to child processes. Memory capacity is informational. External MPI launchers must set
OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, VECLIB_MAXIMUM_THREADS and
BLIS_NUM_THREADS before startup. The native solver checks again before initialization.
SALMONPY_CPU_BUDGET can further restrict the per-host limit.

The budget checks declared thread counts. OpenMP builds of OpenBLAS may use
OMP_NUM_THREADS even when OPENBLAS_NUM_THREADS is 1. For custom multi-host
launchers verify the allocation on each host separately.

### Outer parallelism for dense ACE

For CPU HSE, pass a certified reentrant sequential LP64 pair in link order with
`-DSALMON_REENTRANT_SEQUENTIAL_LAPACK="/path/liblapack.a;/path/libblas.a"`.
This takes priority over generic discovery. Explicit vendor choices take
precedence. ScaLAPACK and EigenExa use their own selection paths. The builder
must verify concurrent use of both libraries. Undefined-symbol checks alone
cannot certify reentrancy.

Sequential builds require no vendor thread API. With pthread OpenBLAS or a
supported shared OpenMP runtime, dense ACE temporarily limits OpenBLAS to
one thread. Spatial reductions keep the k loop serial. The fast HSE MPI
library builder checks for mixed dynamic OpenMP runtimes on Linux and macOS.
Check static runtimes and libraries loaded later separately.

For optimized sequential OpenBLAS, pass the shared library path to
`tools/build_fast_hse_mpi.py --sequential-openblas` instead of the generic
CMake list. Build LP64 OpenBLAS including LAPACK with
`USE_THREAD=0 USE_LOCKING=1`. OpenMP, ILP64 and threaded builds limited
to one worker at runtime are rejected. The builder checks locking, sequential
operation and the ZGEMM and ZHEEV bindings. The ace_openblas entry in build.json
records the path, SHA256 and configuration. Keep that library available at runtime.

### Automatic outer parallelism

The default `salmonpy.local_mpi --threads auto` divides the smaller of physical
capacity, allocation and `--cores` by the local rank count, rounding down.
Slurm CPUs per task also cap the team. BLAS defaults to one thread.
Explicit `--blas` values above one restrict the outer team to one worker.
The launcher rejects two multi-threaded teams. Use `--threads 1` for the
previous single-worker default.

Explicit library selections take precedence. Otherwise the fast HSE builder
looks for locked sequential OpenBLAS under CMAKE_PREFIX_PATH and the Python
installation prefix, checking lib/openblas-serial, lib64, lib and the prefix
itself, in order. Use trusted prefixes only. Normal discovery follows if no
candidate qualifies.

Use the site launcher for scheduled multi-node jobs. The local launcher is for one host.
When the scheduler reports multiple nodes but no local rank count is available,
the solver checks per-task threads and binding, leaving rank placement to the scheduler.
Supply an explicit per-rank memory budget for automatic molecular layout selection in this case.

## Crystal templates for exchange

Look up an optical symbol or dataset ID. Omit the argument for all templates.
The last command uses a proposed conventional Si8 cell (origin choice 1, atoms at
0 and ¼ along the body diagonal). Use a new staging directory.

```sh
python -m salmonpy.crystal_symmetry list TiO2
python -m salmonpy.crystal_symmetry list si-aspnes-1983
python -m salmonpy.crystal_symmetry prepare diamond rt.inp sym.dat --mode translations
```

- Select the actual phase and origin. The [index](symmetry_data/index.json) lists Hall settings, operation counts and hashes from [spglib](https://spglib.readthedocs.io/en/latest/api/autodoc/spglib.spg.html) 2.8.0. Only fractional signed permutations are included. Hexagonal cells can retain fewer operations.
- For TiO₂ choose rutile or anatase according to structure. A film fit cannot establish crystal symmetry. SiN and ITO list ideal β-Si₃N₄ and In₂O₃ parent examples only. Leave symmetry off for unknown structures. Check dopants, magnetic order and SOC separately.
- Enable the proposed yn_symmetry explicitly. The translations mode retains all k points (four translations for Si8). For point operations use --mode retained with the input axis filter. The command checks closure, atomic species and positions, cell, grid and k mesh and refuses identity alone or an existing output. Check the actual field at every step, GS weights and library support before launch. LD/CP alone needs no sym.dat.

[Source layout and validation scope](../docs/development/README.md)
