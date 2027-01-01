# Custom FDTD materials and interfaces

[日本語](FDTD_MATERIALS.md)

Run `python -m salmonpy.examples.fdtd_layers MANAGED_RUNTIME NEW_DIRECTORY`
with a verified runtime v2. This one-process, one-thread example contains two
synthetic finite layers. It is not a converged infinite-film optical calculation.

Define each isotropic dispersive material with `LorentzDrude(plasma_frequency=...,
strength=[...], resonance=[...], damping=[...])`. All quantities use atomic units;
frequency and damping are angular frequencies. Each material may have its own
number of poles. A zero resonance describes a Drude pole. Use validated material
coefficients; explicit fitting is available in LD/OPTICAL_DATA, without a convergence guarantee.
For a constant isotropic medium use `Dielectric(epsilon=..., mu=..., conductivity=...)`.
See [LD conventions](README.en.md) before translating coefficients from another
code. The example coefficients are deliberately synthetic.

Pass the materials as a tuple to `FDTD`. Shape ID 1 refers to the first material,
ID 2 to the second; ID 0 is vacuum. Boxes and ellipsoids can be combined. If IDs
are renumbered, change both the tuple and shapes consistently. At overlapping
shape cells the last shape wins: this geometrical order is intentional. Material
IDs do not encode physical priority. Inspect the generated material-ID cube.
Keep material clear of the vacuum PML, and test grid/time convergence. Current
limits are 200 materials, 100 poles per LD material, and 1000 shapes.

`Geometry.material_ids()` is an `(nx,ny,nz)` preview sampled at cell centers.
For FDTD with explicit cell coordinates, `calculation.material_ids` has shape
`(3,nz,ny,nx)`, with Ex, Ey and Ez first. Shapes are sampled at each component's
position, so interface IDs can differ from the cell-center preview. Changing
array axis order alone does not convert the preview into electric-component IDs.

Assigning shapes and checking matter near PML or source planes are input
preparation operations. They do not advance fields or submit a job. Boundary
checks do not require generating a material-ID array for the entire domain.

The default interface rule is a deterministic staircase assignment, without averaging
unlike dispersive models:

- An electric-field edge between two nonvacuum cells takes the lower-coordinate
  cell's complete material model. If either cell is vacuum, retain the legacy
  vacuum-edge coefficients.
- A magnetic-field site takes the first nonvacuum cell in fixed spatial order.
  For Hx this is `(i,j,k)`, `(i,j+1,k)`, `(i,j,k+1)`, `(i,j+1,k+1)`; Hy and Hz
  use the corresponding transverse planes. A fully vacuum stencil stays vacuum.
- solver MPI initialization exchanges faces, edges and corners of the material
  grid. The existing E/H and LD time-update order remains unchanged.

This rule preserves the tested single-material/vacuum calculations. Results at
interfaces between unlike materials intentionally change from the old numeric-ID
priority. It does not assert subpixel accuracy, rotational invariance or improved
convergence order. At observation points the legacy printed material parameters
refer to adjacent **cells**, not effective interpolated E-edge coefficients.

Runtime v1 is rejected for multi-material runs. Obtain/build v2 explicitly; imports
never compile. `salmonpy-run.json` records `interface_assignment`. A new `run`
creates independent solver state. Recreate the calculation when changing material
parameters or timestep.

This batch interface supports LD and constant dielectric materials, including
reciprocal tensor models and transverse periodic boundaries on matching runtimes,
as described below. It does not directly accept arbitrary current callbacks,
raw tabulated response or TDDFT/SBE materials; use fitted LD models or the separate
electronic coupling interface. This does not imply oblique-incidence support. The Python batch launcher can also start the existing solver MPI FDTD with
`FDTDMPI`; see below. TDDFT/SBE A-to-J interfaces and the solver A-form multiscale path remain
separate capabilities.


<a id="crystal-contact"></a>

## Direct contact between a CP/LD region and a crystal TDDFT point

Define the interface in physical coordinates before assigning material IDs.
For a plane normal to x, Ex samples the midpoint between consecutive x nodes.
Ey and Ez sample the x node itself. Use actual face coordinates on a nonuniform grid.

Example in bohr with no gap. TiO₂ occupies −45 ≤ x < −5. The Si response
point is at 0 with adjacent nodes at −10 and +10. Its dual cell spans −5 to +5
along x. The left midpoint is the interface. The normal edge there belongs to Si.

| Component | TiO₂ samples | Edges coupled to Si (x coordinate) |
|---|---|---|
| Ex | −45, −35, −25, −15 | −5, +5 |
| Ey, Ez | −40, −30, −20, −10 | 0 on both sides of each axis |

![TiO₂ ends at −5 bohr. Si at 0 uses the normal edge at −5 and five other edges.](yee-contact-en.png)

Putting the same 40-bohr slab at [−40, 0) would assign Ex at −5 to TiO₂ too.
The example shifts the slab by 5 bohr. If the interface is fixed by the model,
align the grid and response point with it instead. Record both slab faces,
the response point, spacing and probe distances. This defines electromagnetic
coupling only and does not model electronic transfer across the junction.

Check all six incident edges outside PML before MPI launch, even for z polarization.
ID 0 means no background CP/LD response on that edge. It does not require an empty
cell between materials. For an interior point with zero-based indices use:

```python
def check_contact(ids, point):
    i, j, k = point
    _, nz, ny, nx = ids.shape
    if not (0 < i < nx and 0 < j < ny and 0 < k < nz):
        raise ValueError("expected an interior crystal point")
    for d in range(3):
        for offset in (-1, 0):
            edge = [i, j, k]
            edge[d] += offset
            x, y, z = edge
            if ids[d, z, y, x] != 0:
                raise ValueError(f"material overlap on E{'xyz'[d]} at {edge}")

check_contact(calculation.material_ids, (24, 2, 2))
```

Check PML separately. The point index depends on the grid origin.

## MPI FDTD with many local LD states

FDTD was already MPI-parallel in SALMON. This API selects its existing spatial
partition; it does not add a new Maxwell parallel algorithm. Each FDTD rank owns
its local field grid and LD P/J/Q histories, selecting coefficients by material
ID. Several LD materials and many LD cells can reside on one rank. No dedicated
MPI group is allocated per LD cell. solver implicit E/LD/H update order is kept;
the separate endpoint-A LD response-service adapter is not used here.

```python
from salmonpy.fdtd import FDTDMPI, SalmonExecutable
solver = SalmonExecutable.from_mpi_build("MPI_BUILD_DIRECTORY/build.json")
result = solver.run(calculation, "NEW_OUTPUT", mpi=FDTDMPI((2, 2, 1)), threads=1)
```

Run this from a fresh serial Python controller, not under mpiexec or initialized
mpi4py. FDTDMPI's three integers define the spatial process grid; their product is
the MPI rank count. `launcher=("mpiexec",)` can be replaced with an argument tuple
for the calling program launcher; there is no shell interpolation. Each rank needs at least
two cells per direction. MPI launching currently targets macOS/Linux.

Build explicitly using `python -m salmonpy.runtime build` with USE_MPI=ON and the
MPI managed by the calling program C/Fortran compilers. See RUNTIME.en.md; choose the build job count from
your memory/CPU budget. The successful build record binds MPI capability to the
binary hash. An older record without that capability requires a fresh build;
editing CMakeCache does not confer MPI capability. Portable serial runtime bundles
are not MPI builds. For externally audited builds outside this builder, the
low-level SalmonExecutable(..., mpi_enabled=True) is the caller's explicit
capability assertion, not automatic binary detection.

`salmonpy-run.json` records the launcher arguments, rank grid/count, threads and
completion/failure/cancellation. Timeout and interruption terminate the local
launcher process group; remote job cleanup still depends on the MPI/scheduler
launcher. Do not share one output directory between jobs. Threads is the OpenMP
setting; account for any separately configured BLAS threads in CPU planning.

```sh
python -m salmonpy.examples.fdtd_mpi_layers MPI_BUILD_JSON NEW_DIRECTORY --grid 2 2 1
```

This example uses three synthetic LD materials with 1, 2 and 3 poles. It prints
material-cell counts and leaves memory explicitly unmeasured. Production sizes
need resource planning and numerical convergence tests.

For electronic feedback into E/H, use the separate [solver coupling entry](COUPLED.en.md). Do not put TDDFT objects in the batch API material list.

## Transverse-periodic slabs

`Boundaries(('pml','pml','periodic','periodic','periodic','periodic'))` uses x PML and y/z periodic boundaries. Periodic faces must come in opposite pairs and use zero-phase wrapping. Coordinates and material-ID previews stay centered. Fortran field communication selects each axis independently without changing electronic periodicity. Existing vacuum-PML material checks remain. Use a runtime with this per-axis implementation rather than an older bundle.

`python -m salmonpy.examples.fdtd_periodic_slab RUNTIME NEW_OUTPUT` selects a dielectric; add `--ld` for LD. Explicit `tools/test_fdtd_periodic.py AUDITED_MPI_BUILD_JSON NEW_RESULTS` compares vacuum-normalized complex Fresnel transmission. The solver remains Fortran; Fourier sums and the analytic reference are evaluated in test-only C. On the 256×8×8 fixture with 1 and 2 ranks, maximum relative complex error over 3 frequencies was about 0.0554% for the dielectric and 0.0375% for LD. Transverse probes and MPI 1/2 results agree. This verifies the stated synthetic slab, not arbitrary materials/conditions. The common grid initializer still has a minimum-domain constraint on thin MPI decompositions; this example uses 8 transverse cells.

Set an LD instantaneous background with `LorentzDrude(..., epsilon_infinity=2.25)`; default 1 preserves prior results. Non-unit-background Impulse propagation continues, while legacy normalized spectra are omitted with a warning. See [LD.en.md](LD.en.md) for PlaneWave propagation, whole-domain CFL and pole P/J versus D conventions.

Fitted LD valid_frequency_range is retained. Out-of-band source carriers and broadband impulses warn without blocking propagation. Supply an E spectrum to LD.check_excitation for a fuller spectral-band check.

## Common isotropic tensor configuration

`model.tensor_config` / `config.tensor_config` returns LDTensorModelConfig with one independent
component, epsilon_ij=epsilon*delta_ij. `LorentzDrude.from_config(tensor)`, FDTD materials
and LDMaterialProvider accept it. This applies across modes, not only 3D E/H.
`permittivity_tensor(omega)` returns immutable complex(...,3,3) arrays; scalar APIs remain.
FDTD.tensor_materials and its run record expose the representation. FDTD called directly from Python now supports isotropic, diagonal and reciprocal off-diagonal tensors; standalone/MPI tensor material response is now implemented below.
See OPTICAL_DATA.en.md for oxide data, source assumptions and limits.

## Diagonal tensor FDTD and waveplates

FDTD accepts TensorLorentzDrude whose principal axes align with grid xyz.
Fortran derives each E/LD-current semi-implicit coefficient from that axis's
background and oscillator weights. P/J/Q update ordering and Yee interface
ownership are unchanged. Reciprocal off-diagonal propagation is also connected below; no component is silently zeroed.

The explicit input is media_type='ld-diagonal' plus salmonpy-ld-diagonal.dat.
When exporting input_text(), export input_assets() too. SalmonExecutable.run and
NativeEHField stage assets automatically; their identity is included by SHA256.
Obtain/build a matching runtime explicitly; old runtimes are rejected before use.
Scalar epsilon_em/f_ld contain first-axis compatibility values; the asset holds
all independent diagonal values. Isotropic input has no extra asset and retains
the prior input/arithmetic path.

```sh
# Preview only; passing this does not launch a calculation on a management node.
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON NEW_DIRECTORY --plate quarter
# Explicitly start inside an allocated compute job
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON NEW_DIRECTORY --plate quarter --run
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON OTHER_DIRECTORY --plate half --run
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON REFINED_DIRECTORY --spacing 4 --run
```

The sample is a synthetic lossless slab with n_x=1.5,n_y=2, not real-material
optical-accuracy validation. analysis.waveplate_diagnostic uses Fortran to extract
carrier phasors and normalized Stokes from an E trajectory containing the full
pulse/ringdown. Its reference is normal incidence on a vacuum-bounded plane slab
with equal in-phase transverse incident amplitudes, including Fresnel and multiple
reflections, not just geometrical retardance. S3=2 Im(Ex conj(Ey))/S0; phasors use
exp(+i omega t). One-frequency agreement is not a convergence certificate.
Nonunit/diagonal LD impulse calculations retain propagation and raw data while
omitting the legacy scalar optical normalization.

The reported phasor is a trapezoidal Fourier integral with units E(au)*time(au), not the pulse peak amplitude. Polarization uses its normalized ratios.

## Reciprocal off-diagonal FDTD called directly from Python

Pass TensorLorentzDrude with lab-frame symmetric SPD epsilon_infinity and PSD
pole strengths. Each pole keeps a scalar resonance/damping shared by its matrix
components. This is not antisymmetric magneto-optics. It applies to the FDTD updates of E and H
calculation implementation with 1D-like, 2D-like or 3D geometry; it does not add an anisotropic background
to the separate maxwell.py A-only field components. solver nonzero Bloch phase is
not implemented for the new tensor operator (Python FDTD does not expose it).

Full tensors use media_type='ld-tensor' and salmonpy-ld-tensor.dat, staged by both
batch and NativeEHField. Matching runtime capability and asset SHA256 are checked.
All six independent entries are retained. On staggered Yee edges, the material
operator uses paired edge-to-node means and transpose means, projected onto each
material's own edges. A diagonal-preconditioned conjugate-gradient solve couples
E; the same pole operator drives J before the existing P and Q updates. Numerical
work is Fortran. Diagonal/isotropic input retains the existing arithmetic path.

FDTD(..., tensor_rtol=1e-10, tensor_maxiter=200) controls this solve. A finite solve
that exhausts its budget warns and continues; inspect its residual and refine as
needed. Nonfinite arithmetic or nonpositive curvature rejects the trial, with
solver calling program state rollback permitting retry. PEC fixed edges stay excluded.
The full-tensor direct checkpoint binds the immutable tensor model and solver
settings; mismatches are rejected before committing. Old scalar/diagonal checkpoint
streams retain their format. This is not repartitionable field checkpointing.

```sh
# Preview only; no solver or output directory is started
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON NEW_DIRECTORY --angle-degrees 30
# Explicit run in allocated resources; incident principal-axis amplitudes are equal
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON NEW_DIRECTORY --angle-degrees 30 --run
```

waveplate_diagnostic(..., angle=pi/6) accepts lab E; its phasor and Stokes results
are in lab xy and its reported phase difference is in the principal axes. angle is
in radians; the sample CLI uses degrees. Complete the pulse/ringdown time window.
This is a synthetic Fresnel-slab validation, not real-material certification.

Local regression (not required CI):
```sh
mpiexec -n 2 python tools/test_eh_deep_recovery_mpi.py BUILD_JSON NEW_OUTPUT --baseline --resume-midpoint --tensor
```
This reuses the common solver recovery suite; it needs a source checkout and allocated resources.


## LD-only reference-frequency subpixel smoothing

Enable interface coefficient preparation explicitly:

```python
from salmonpy.subpixel import SubpixelSmoothing
from dataclasses import replace
smoothed = replace(calculation, smoothing=SubpixelSmoothing())
# PlaneWave: reference angular frequency comes from source.pulse.omega.
# Impulse has no carrier: specify SubpixelSmoothing(reference_omega=...).
```

This option is for FDTD called directly from Python (1D-like, 2D-like and 3D geometries) with
explicit LD materials. It never smooths SBE/TDDFT or user A-to-j constitutive
states. Interfaces must touch an LD phase; a constant dielectric may be its
other side. Without LD, or with unsupported magnetic/conductive background,
warn and retain the ordinary coefficients. solver response-point neighborhoods
are excluded from interface preparation. This does not smooth atomistic density
or change electronic current, its normalization or the Maxwell coupling protocol.

A dedicated Fortran module computes local planar fractions/normals for boxes
and ellipsoids and prepares passive tensor coefficients at the input carrier.
It preserves the original pole frequencies/damping, transforming each real
background and pole residue by frozen complex interface-field correctors.
The complex planar effective tensor matches at reference_omega, including normal
harmonic and tangential arithmetic response. No complex constant epsilon or
negative pole strength is introduced. No curl, ADE recurrence or E/J/P/Q/H update
order is replaced. The existing tensor solver handles the spatial coefficients.

This is a frequency-local dispersive approximation, NOT a claim of Meep's exact
implementation or second-order accuracy across an entire spectrum. Inspect
broadband response and grid/time convergence. Corners, distinct multiple
interfaces and singular reference mixtures retain local staircase coefficients
with warnings. LD interfaces with other LD materials are allowed independently
of their IDs. Source geometry overlap still follows last-shape precedence.
Vacuum PML/PEC treatment is retained; keep material away from PML.

The configuration is salmonpy-subpixel.dat (version 2), staged automatically by run()
and NativeEHField, bound to runtime/model/checkpoint identity. Export input_assets()
with input_text() when preparing a batch job. A matching audited solver runtime
is required. Missing/corrupt configurations are errors, not silent fallback. Summary
salmonpy-subpixel-summary.json reports reference, global oscillator slots,
excluded response points, mixed/fallback sample counts, matching error and a
conservative background time-step bound. Exceeding this bound warns and continues;
finite evolution still requires its own checks. If a summary cannot be written,
warn and keep calculating.

Allocation scales with all active material pole slots times local grid volume,
including cell-owned tensors; poles are not currently merged by equal rates.
Inspect the solver allocation estimate before using many distinct LD models.
Direct checkpoints include these coefficients and reject incompatible models;
MPI field repartitioning is not added by this option.

```sh
# Preview only: no calculation or output directory is started
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON NEW_DIRECTORY --subpixel --angle-degrees 30
# Explicit calculation inside allocated resources
python -m salmonpy.examples.fdtd_waveplate BUILD_JSON NEW_DIRECTORY --subpixel --angle-degrees 30 --run
```

The sample's zero-strength LD background is intentional: it tests interface
geometry and polarization independently of fitted-material accuracy. Use an
actual dispersive LD model for a dispersive experiment. Keep smoothing=None
(default) for the unchanged staircase path.


Use prepare_fdtd for input-only staging. FDTDMPI.rank_arguments and command support explicit site argv while preserving defaults and nested-launch rejection. See PREPARATION.en.md.

## Prepare local resolution without a wavelength-sized buffer

`salmonpy.geometry.plan_local_grid` prepares graded Cartesian coordinates from
physical outer/fine bounds and fine/coarse spacing targets. Choose the fine box
and spacing from curvature, gaps and the electronic box. No wavelength-sized
fine buffer is imposed.

```python
from salmonpy.geometry import plan_local_grid
plan = plan_local_grid(
    bounds=[[-512, -512, -512], [512, 512, 512]],
    fine_bounds=[[-208, -80, -80], [80, 80, 80]],
    fine_spacing=(4, 4, 4), coarse_spacing=(32, 32, 32),
    max_growth=1.1,
)
print(plan['cell_counts'], plan['vacuum_cfl_dt_au'])
assert plan['uniform_solver_namelist_ready'] is False
```

Lengths are bohr; time is atomic units. Fortran generates coordinates with exact
outer endpoints and adjusts the overall cell count instead of leaving a tiny
last cell. One target fine cell is added around the requested fine box to keep
its cells fine. This is a geometric provision, not a physical-convergence buffer.
`max_growth` bounds adjacent width ratios; setting it to 1 yields a uniform fine grid.

The result contains coordinates, widths, centers, realized growth and a vacuum
CFL diagnostic. `Grid.from_local_plan(plan)` preserves the coordinates for the serial `FDTD.new_state()`
interface below. Do not replace it with an average-spacing grid. The separate uniform-grid
executable does not accept these coordinates: `uniform_solver_namelist_ready=False`,
while `fdtd_state_ready=True`. The CFL bound is neither an automatically selected dt nor a
stability certificate for dispersive/tensor media. Source and vacuum PML are supported in the serial coordinate-state interface below.

```sh
python -m salmonpy.examples.local_fdtd_grid NEW_DIRECTORY --plot
```

The example writes JSON and an optional plot, then exits. It starts no MPI,
FDTD, DFT or TDDFT. Use `--input SETTINGS.json` to supply the function arguments
as JSON. Matplotlib is needed only for `--plot`; no compilation or download occurs.

A missing plotting dependency preserves the grid and emits a warning without
failing preparation. `report.json` separates preparation status from `preview_status`.


### Check vacuum propagation on a nonuniform grid

`salmonpy.convergence.run_vacuum_grid_check(plan, dt=0.005, steps=1000)`
explicitly advances 3-D E/H in periodic vacuum on the supplied coordinates.
Grid preparation never calls this calculation automatically. Run the example
where computation is permitted:

```sh
python -m salmonpy.examples.grid_propagation_check GRID.json NEW_DIRECTORY --dt 0.005 --steps 1000
```

Choose `dt` below the vacuum CFL bound. `mode_numbers` selects wave numbers and
`seed_axis` (0,1,2) selects the auxiliary curl seed, not an applied vector potential.
Results include discrete-energy drift, E/H divergence and probe histories.
E is at step n and stored H at n+1/2; reported probe H is time-centered at n.
Components retain distinct Yee spatial positions, returned in `component_positions`.
Discrete energy is for conservation checks and omits the common factor 1/(4*pi).

**This vacuum entry does not model materials; use the material entries below.
For vacuum current pulses and optional absorbing layers, see the sections below.
MPI and molecular coupling remain unsupported in this entry.** `uniform_solver_namelist_ready=False` remains. Vacuum success does not
certify stability with materials or near-field accuracy.


### Supply positive nondispersive permittivity

`run_dielectric_grid_check(plan, epsilon=4.0, dt=0.005, steps=1000)`
propagates a nonmagnetic periodic medium. Updates, electric displacement and
discrete energy are calculated in Fortran.

```python
from salmonpy.convergence import run_dielectric_grid_check
result = run_dielectric_grid_check(plan, epsilon=[2., 3., 4.], dt=0.005, steps=1000)
print(result['maximum_divergence_D'], result['max_relative_energy_drift'])
```

`epsilon` must be real and positive: an isotropic scalar, three spatially uniform
diagonal components, or an array shaped `(3,nz,ny,nx)` at the E-component Yee positions.
This is not a cell-centered material-ID array. No interface averaging or smoothing
is inferred. With Python zero-based indices, Ex is at `(x[i]+hx[i]/2,y[j],z[k])`,
Ey at `(x[i],y[j]+hy[j]/2,z[k])` and Ez at `(x[i],y[j],z[k]+hz[k]/2)`.
Array axes are component,z,y,x; component locations are distinct.

Initial D is a discrete curl, allowing divergence D to be checked across interfaces.
Input coefficients are copied. `cfl_dt_au` includes the minimum permittivity in a
conservative bound; the specified dt is checked against it. History column 8
(zero-based) reports divergence D; discrete energy includes epsilon weighting.

```sh
python -m salmonpy.examples.grid_propagation_check GRID.json NEW_DIRECTORY --dt 0.005 --epsilon '[2,3,4]'
```

Use `--epsilon-file EPSILON.json` for large coefficient arrays. Omitting epsilon
selects vacuum. This example explicitly computes; preparation never launches it.

This entry is limited to diagonal nondispersive checks; use `run_ld_grid_check`
below for LD, or `run_tensor_grid_check` for a full nondispersive tensor.
Optional source/PML settings follow the section below; keep a vacuum collar around the dielectric. MPI, molecular coupling and restart remain unsupported in this entry. `uniform_solver_namelist_ready=False` remains. Existing uniform-grid FDTD
capabilities are unaffected.


### Check LD dispersion and absorption on a nonuniform grid

`run_ld_grid_check` advances periodic E/H together with reciprocal LD, including off-diagonal poles.
This verification entry uses the wheel's calculation library; no separate FDTD
executable is needed.

```python
from salmonpy.ld import LorentzDrude
from salmonpy.convergence import run_ld_grid_check
metal = LorentzDrude(plasma_frequency=.7, strength=[.4,.6],
                     resonance=[0.,.4], damping=[.08,.08], epsilon_infinity=2.)
result = run_ld_grid_check(plan, materials=[metal], material_ids=1, dt=.005, steps=1000)
print(result['max_relative_energy_balance_error'])
print(result['material_history'][-1, :5])
```

Material1 selects `materials[0]`, material2 selects `materials[1]`;0 is vacuum.
`material_ids` is an integer scalar, three components, or an array shaped
`(3,nz,ny,nx)` at the separate E-component Yee positions. Do not reuse a
cell-centered ID map without placing it at these positions. Materials may have
different pole counts. Use existing `LDTensorModelConfig` for diagonal models.

Initial P/J are zero. Each step advances E, adds the material-current correction,
advances LD P/J, then advances H. E/P/J are stored at step n and H at n+1/2;
probe H is time-centered at n. D=epsilon_infinity*E+4*pi*P.

`material_history` columns are:0 discrete field energy,1 material energy,
2 cumulative dissipated heat,3 cumulative material work J.E,4 energy-balance
error,5..7 probe P,8..10 probe J. Column names are returned as well. These energies
and work use Gaussian atomic units. P/J components share their corresponding E
Yee positions. Work uses midpoint J/E across adjacent steps and component dual
volumes. With zero initial P/J, work equals material energy plus dissipated heat.

`max_relative_energy_balance_error` checks field+material+heat.
`max_relative_material_work_error` checks work-material-heat; both use initial
physical field energy as normalization. The main `history` energy column and
`initial_discrete_energy` omit the common factor 1/(4*pi). Use `material_history`
for comparison with physical work or absorbed energy.

```sh
python -m salmonpy.examples.grid_propagation_check GRID.json NEW_DIRECTORY --dt 0.005 --ld-demo
```

The demo coefficients are synthetic, not a validated material or convergence
reference. Optional sources and a vacuum PML collar are supported as described below. MPI,
molecular coupling and restart remain unsupported in this LD entry.
`uniform_solver_namelist_ready=False` remains. Existing uniform-grid FDTD scope is unchanged.


### Supply a rotated nondispersive tensor

`run_tensor_grid_check` advances periodic E/H with real symmetric positive-definite permittivity.

```python
from salmonpy.convergence import run_tensor_grid_check
epsilon = [[2.,0.,0.], [0.,6.5,-2.5], [0.,-2.5,6.5]]
result = run_tensor_grid_check(plan, epsilon=epsilon, dt=.005, steps=1000)
print(result['tensor_max_relative_residual'], result['adjoint_work_relative_error'])
```

This synthetic nondispersive example rotates principal values 4 and 9 by 45 degrees
in the y/z plane. Supply a constant 3x3 matrix or primal-node `(nz,ny,nx,3,3)`
matrices at `(x[i],y[j],z[k])` (zero-based, excluding duplicate periodic upper endpoints). Locations and axis order differ from the diagonal entry's `(3,nz,ny,nx)`.
Do not supply a frequency-dependent complex dielectric function as a static tensor.

Each E component is gathered from its two surrounding edges to a primal node,
weighted by E dual volumes. The return sends half to each adjacent edge; it is
the volume adjoint, preserving work between E and nodal representations.
Diagonal coefficients use the same volume averaging. Constant diagonal tensors
reduce to the diagonal entry's updates. Check interface and polarization accuracy
by refinement separately from energy conservation.

Adjust the E solve with `solve_rtol=1e-12` and `max_iterations=200`. Reaching the
iteration budget returns finite results with a warning rather than stopping.
`tensor_iteration_budget_hits` counts unsuccessful initial/E solves;
`tensor_max_relative_residual` reports the maximum true constitutive-equation residual.
Inspect residual, divergence D and energy diagnostics after a warning.
`adjoint_work_relative_error` compares work for a test source, normalized by the
sum of absolute nodal-quadrature terms. `gather_constant_error` and
`return_constant_error` measure constant-field preservation in each direction.

```sh
python -m salmonpy.examples.grid_propagation_check GRID.json NEW_DIRECTORY --dt 0.005 --tensor-demo
```

Use `--tensor-file TENSOR.json` for your matrix or field. Computation is explicit;
preparation never launches it. This entry checks a nondispersive background.
Sources and a vacuum PML collar are supported below; tensor support must stay inside the vacuum interior. MPI, molecules
and restart are not connected in this nondispersive tensor entry yet. `uniform_solver_namelist_ready=False` remains.


### Use off-diagonal LD poles

Pass a model built from existing `LDTensorModelConfig` to the same
`run_ld_grid_check`. Strengths are real symmetric positive-semidefinite matrices;
the background is real symmetric positive definite. Zero-strength directions
are supported without adding artificial small positive strengths.

```python
from salmonpy.ld import LorentzDrude, LDTensorModelConfig
from salmonpy.convergence import run_ld_grid_check
model = LorentzDrude.from_config(LDTensorModelConfig(
    plasma_frequency=.7,
    strength=[[[.5,.5,0.],[.5,.5,0.],[0.,0.,0.]]],
    resonance=[.4], damping=[.08],
    epsilon_infinity=[[2.,.3,0.],[.3,3.,.2],[0.,.2,4.]],
))
result = run_ld_grid_check(plan, materials=[model], material_ids=1, dt=.005, steps=1000)
print(result['tensor_factor_relative_error'], result['max_relative_material_work_error'])
```

ID layout and P/J Yee positions are unchanged. Each material gathers and returns
only through the edges it owns. Off-diagonal terms are not mixed into another
material, and ID ordering does not select a different rule. Refine the grid to
check material-interface accuracy separately.

Factorized vector oscillators and scalar interpolation-variance oscillators
both contribute to the positive material energy. Returned P/J are the physical
quantities projected back to the Yee grid. Work uses the actual coupled J and E
and is compared with material energy plus dissipated heat.
`tensor_factor_relative_error` reports the maximum relative strength
factorization/reconstruction error. E-solve settings/residual/iteration diagnostics
are shared with the nondispersive tensor entry. Finite iteration-budget
exhaustion warns and returns the result. Fully diagonal materials keep the
existing diagonal update.

```sh
python -m salmonpy.examples.grid_propagation_check GRID.json NEW_DIRECTORY --dt 0.005 --steps 20 --ld-tensor-demo
```

This is a synthetic periodic verification example, not validated optical data
or a near-field convergence certificate. Source/PML options are described below.
MPI, molecules and restart remain unsupported in this LD entry.

The example defaults to 20 steps for a short installation check. Set `--steps` explicitly for the physical duration you need.

### Prescribed electric-current pulse on the proposed grid

The vacuum check accepts an external current with a fixed spatial profile and a
time series. All values are in atomic units. `source_profile` is a triple or an
array `(3,nz,ny,nx)` at the corresponding E-component Yee edges, **not** at one
common cell center. `source_samples[n]` multiplies that profile during optical
update `E[n] -> E[n+1]` and represents `J[n+1/2]`. Supply exactly `steps` samples.
The initial source charge is zero; the continuity equation generates subsequent
charge. A longitudinal profile is allowed.

```python
import numpy as np
from salmonpy.convergence import run_vacuum_grid_check
# Explicitly run where computation is permitted, with an already prepared plan:
# result = run_vacuum_grid_check(plan, dt=.005, steps=20,
#     initial_amplitude=0., source_profile=[0.,1e-5,0.], source_samples=np.ones(20))
```

`initial_amplitude=0` starts without the built-in modal field; the default 1
retains it. Fortran computes midpoint work `W = sum(dt * volume * J * E_mid)`.
`injected_energy=-W`; it may decrease if the source extracts energy.
`source_history` lists cumulative external work, injected energy, energy balance without boundary work, total source charge and maximum Gauss-charge residual so far.
`source_charge_density` is the final charge at primal nodes, shaped `(nz,ny,nx)`.
The source-free field-energy invariant divided by `4*pi` is the physical energy
used in the balance. The reported relative error uses the largest of initial
energy, stored energy and absolute work over the run. The absolute source-balance error is in Hartree; `initial_energy` and the
ordinary `history` energy column retain their discrete-energy normalization.
`maximum_divergence_E` is raw divergence, which need not vanish with this charge.
Use `maximum_gauss_charge_error` to check Gauss's law.

For a saved pulse, use `--current-source PULSE.npz` in `grid_propagation_check`.
The NPZ requires `profile` and `samples`, with optional scalar
`initial_amplitude`. The example saves the input source and charge/work history.
Without `pml_thickness`, this entry retains **periodic** boundaries: a radiated
pulse can return through the opposite face. The optional vacuum absorber is
described below. Material coupling, MPI and restart are unavailable here; this
does not enable the normal FDTD solver on these coordinates.

### Absorbing layers for the vacuum check

Pass `pml_thickness=[[Lx_lower,Lx_upper],[Ly_lower,Ly_upper],[Lz_lower,Lz_upper]]`
in bohr to `run_vacuum_grid_check`. Each pair with either width positive selects
PEC outer faces on that axis and split-field PML in the positive-width layers.
An opposite zero-width face is bare PEC; an axis with two zero widths remains
periodic. The two layers must leave a nonempty interior.

```python
from salmonpy.convergence import run_vacuum_grid_check
# Explicitly run on a prepared plan, with a pulse placed inside the vacuum:
# result = run_vacuum_grid_check(plan, dt=.005, steps=len(samples),
#     initial_amplitude=0., source_profile=profile, source_samples=samples,
#     pml_thickness=[[64.,64.],[0.,0.],[0.,0.]])
```

Fortran evaluates the polynomial loss at the actual E and H positions, using
physical thickness and each derivative's primal/dual width. `pml_order=4` and
`pml_reflection=1e-7` are defaults. The latter is a **nominal continuum normal-
incidence round-trip amplitude target**, not the measured reflection of this
grid. Check thickness, grid spacing, pulse spectrum and boundary distance.
A source overlapping PML or its wall warns and continues; physical work/source
diagnostics in that region are not validated. Use an initially dark box and a
source inside the vacuum for reflection measurements. The built-in initial
modal field is not a PEC cavity eigenmode.

With active PML, source-history column `energy_balance_without_boundary_work` is the stored-energy change plus material heat and source work, in Hartree (vacuum: `Ufield[n]-Ufield[0]+W[n]`). It includes the artificial boundary loss
and is **not** a conservation error, dissipated material heat or a pass/fail
criterion. Use the complete `balance_history` budget below to measure conservation, including independently integrated boundary work.
`maximum_interior_gauss_charge_error` excludes PML and wall nodes. Ordinary
`maximum_divergence_E/H` still includes the artificial absorbing region.

The existing example accepts `--pml-thickness '[[64,64],[0,0],[0,0]]'` together
with `--current-source PULSE.npz`. Optional `--pml-order` and
`--pml-reflection` control the profile. The no-layer calculation is unchanged.
The vacuum entry remains vacuum-only. Material entries support material response inside a vacuum PML collar as described below. PML inside material, normal FDTD-state integration, MPI and direct restart remain separate work.

A finite PML box does not replace an isolated electrostatic Poisson solver.
Low-frequency/quasistatic fields and residual fields after a pulse need separate
boundary-distance and grid checks; finite fields or a small normal-incidence
reflection alone do not validate that limit.

### LD and tensor materials inside a vacuum absorbing layer

`run_dielectric_grid_check`, `run_tensor_grid_check` and `run_ld_grid_check`
accept `source_profile`, `source_samples`, `initial_amplitude`,
`pml_thickness`, `pml_order` and `pml_reflection` with the conventions above.
Without these settings, their periodic update is unchanged. A material ID whose
background is identity and whose pole gain is zero may occupy the layer: the
check tests constitutive contrast, not an ID number.

Keep actual material contrast outside PML and its wall. For nodal tensor fields,
both E edges used by each non-vacuum row must also lie outside the layer.
PML inside an anisotropic/dispersive material is unsupported and is rejected;
this implementation does not silently apply vacuum coefficients there. Use
E-edge LD IDs with 0 for the vacuum collar, or identity nodal tensors outside
the material. There is no hidden change of material placement when PML is selected.

For vacuum as well as material checks with source/PML settings, `balance_history` has seven columns, all energies in Hartree:

| Column | Meaning |
|---|---|
| field_energy | Discrete field energy divided by 4*pi |
| material_energy | Positive LD auxiliary energy; zero for nondispersive media |
| material_heat | Cumulative LD damping heat |
| source_work | External current work; injection is its negative |
| boundary_work | Independently integrated split-field PML work |
| energy_balance_error | Field + material + heat + source + boundary work minus initial stored energy |
| gauss_charge_error | Maximum charge/Gauss residual so far, in the vacuum interior when PML is active |

The last row excludes absorber/wall nodes when PML is active.
`max_absolute_energy_balance_error` and `max_relative_energy_balance_error`
refer to this full budget when `balance_history` is present. The relative
normalization is a measured peak stored energy or absolute work/heat, so an
initially dark box is valid. Material work is checked independently against
material energy plus material heat. `material_history` keeps P/J and material
quantities; its error column also refers to the full budget in this calculation.

Boundary work comes from electric split losses and two adjacent magnetic split
losses, not from subtracting the other budget columns. It is not material heat
and individual increments need not be positive. The source uses the final
corrected E after the coupled material solve. With active PML, tensor port
diagnostics use interior nodes; a globally constant field is not a valid PEC
boundary test. Raw whole-grid divergence can include artificial PML charge.

```python
from salmonpy.convergence import run_ld_grid_check
# ids is an E-edge map with vacuum around the material; source is in the interior:
# result = run_ld_grid_check(plan, materials=[model], material_ids=ids,
#     dt=.05, steps=len(samples), source_profile=profile, source_samples=samples,
#     initial_amplitude=0., pml_thickness=[[512.,512.],[0.,0.],[0.,0.]])
# print(result['max_relative_energy_balance_error'])
```

The existing example composes `--ld-demo` or `--ld-tensor-demo` with
`--material-ids IDS.npy`, `--current-source PULSE.npz` and `--pml-thickness`.
IDs must contain their explicit vacuum collar. For a nondispersive tensor, use
`--tensor-file` with a nodal matrix field and identity outside. Uniform non-vacuum
demo backgrounds do not automatically become finite slabs when PML is added.
`history.npz` includes `balance_history`.

In one synthetic pulse test,64-bohr coarse absorber cells gave a reflected-wave
difference about 3.7% relative to a matched large-domain reflected peak;
refining the absorbing cells to 32bohr reduced the tested differences below
5e-6. The source position, layer thickness and material thickness were held fixed.
This is evidence to check resolution, not a universal reflection tolerance.
Physical spectra, near fields, boundary distance and material-interface
convergence remain separate checks. The serial FDTD-state interface is described below. MPI and direct restart
are not enabled by these verification functions.


## Run an FDTD state on explicit cell coordinates

Use the [catalog guide for every model](OPTICAL_DATA.en.md#catalog-models-fdtd) to select the material ID, polarization and verified band.

Before estimating cost or extending the propagation time, compare an all-fine grid
with a region-specific candidate. Keep the same physical structure, domain, sources
and observation positions. Propose both candidates for human confirmation.

| Region | Resolution to justify |
| --- | --- |
| Material and interfaces | Optical wavelength in the material, layer thickness, curvature and gaps; preserve interface positions. |
| Vacuum | Resolve propagating waves and any evanescent/near field. Distance alone does not justify coarse cells. |
| Grid transitions | Change spacing gradually; test numerical reflection and dispersion against the fine-grid reference. A spacing ratio is not an impedance-matching guarantee. |
| PML, source and probes | Preserve physical absorber thickness and sufficient cells, source waveform and sampling accuracy; check reflection and boundaries separately. |

Use [the preparation-only grid planner](#prepare-local-resolution-without-a-wavelength-sized-buffer)
(`python -m salmonpy.examples.local_fdtd_grid NEW_DIRECTORY --plot`) to inspect
coordinates and cell counts. Choose fine/coarse widths independently by direction.
Coordinate planes extend across the domain; this is not block-local refinement.
For each candidate report Nx×Ny×Nz, minimum widths, optical dt, update count,
state/checkpoint/output capacity and a mesh figure. Changing distant cells does not
remove the global dt constraint from the minimum width in each direction and the
limiting material background. Check dispersive accuracy separately from CFL.

CP uses four float64 arrays of shape `(3,Nx,Ny,Nz,ncp,nm)`, including vacuum:
`96*Nx*Ny*Nz*ncp*nm` bytes, with the maximum pole count and all listed materials.
This is only CP auxiliary storage: add E/H, LD, PML, MPI halos, rollback/restore
candidates and outputs. It is not peak RSS. Fewer cells can reduce capacity but do
not imply a measured speedup. Calibrate a short run only after confirmation;
compare spectra/near fields and boundary reflection before accepting coarse cells.
Do this comparison before extrapolating a long-run wall time.

Use `FDTD(Geometry(Grid.from_local_plan(plan)), ...)` with LD, reciprocal tensors
and vacuum PML. The initial field is zero. `CurrentSource(profile, samples)` takes
`profile.shape == (3,nz,ny,nx)` and exactly `steps` samples. The current for optical
update n→n+1 is `J_d[n+1/2] = profile[d,k,j,i]*samples[n]`.
Component material IDs have the same shape:0 is vacuum and 1..N select `materials`.
Without explicit IDs, boxes and ellipsoids are sampled at each E-component Yee
position. Do not provide shapes and explicit IDs together.

```python
from salmonpy.fdtd import FDTD, CurrentSource, Boundaries
from salmonpy.geometry import Grid, Geometry
# plan comes from plan_local_grid; model is LorentzDrude or TensorLorentzDrude.
calculation = FDTD(
    Geometry(Grid.from_local_plan(plan)), (model,), dt=0.01, steps=len(samples),
    source=CurrentSource(profile, samples), material_ids=ids,
    boundaries=Boundaries(('pml','pml','periodic','periodic','periodic','periodic')),
    pml_thickness=((128,128),(0,0),(0,0)),
)
calculation.prepare('NEW_INPUT_DIRECTORY')  # Input only: no calculation.
# Explicitly run later, inside allocated computing resources:
loaded = FDTD.from_input('NEW_INPUT_DIRECTORY/fdtd.json')
with loaded.new_state() as state:
    for _ in range(loaded.steps):
        state.step()
    result = state.balance_history
```

`preparation.prepare_fdtd(calculation, directory)` stages the same input and hash
inventory. Neither preparation nor `from_input` initializes a field or MPI.
The JSON contains coordinates, material coefficients, temporal source samples and
physical PML thickness; component IDs and the source profile are separate array files. Do not pass it to `SalmonExecutable.run`.

The complete synthetic example separates preparation and execution:

```sh
python -m salmonpy.examples.fdtd_local_materials prepare NEW_INPUT_DIRECTORY
# Explicit execution where computation is allowed, for example inside a job:
python -m salmonpy.examples.fdtd_local_materials run NEW_INPUT_DIRECTORY/fdtd.json NEW_RESULTS
```

At `step_number=n`, E is at n and stored H at n+1/2. Probe H in `history` averages
the adjacent half steps to n. Components retain their distinct Yee positions:
E_d is centered along d and on face coordinates along the other axes; H_d has
the complementary placement. The probe selects the cell containing its requested
position; a point on a face selects the positive-side cell, clamped at the outer
face. `probe_index` is zero-based. Components are not interpolated to one position.
Currently there is one probe, recorded every update.

`fields_split` has shape (12,nz,ny,nx). `material_history` contains field energy,
material energy, heat, work, residual and probe P/J. `source_history` follows the
source diagnostic above; `balance_history` has the seven columns above.
Returned arrays are read-only independent copies. Each state owns its field,
material and PML history; closing another state has no effect. Updates continue
from stored arrays without replay. Checked updates copy a candidate state and
commit it only on success; budget additional state memory and copying time.
Performance mode, plane monitors and subpixel smoothing are not yet connected to this coordinate state.
Crystal TDDFT self-consistent coupling uses [CoordinateEHField](COUPLED.en.md#coordinate-grid-cp-materials-coupled-to-crystal-tddft),
with spatial field MPI and joint direct restart, including changed field decompositions. Real SBE coupling is not validated. Spatial MPI is described below; FDTDFieldStream provides one-way molecular driving. `Dielectric`
currently requires mu=1 and zero conductivity. PML must be paired on opposite
faces and separated from material contrast and tensor support by vacuum.

Eight 600-update cases compare isotropic/diagonal/off-diagonal LD and a
nondispersive tensor, with and without PML, against the batch verification entry.
Off-diagonal trajectories/fields are byte-identical; relative field differences
for isotropic/diagonal cases are below 4e-15. Independently scheduled states
finish with byte-identical fields. This comparison does not establish physical
convergence.



### Distinguish prepared input from saved state

Read prepared `fdtd.json` and its external array files with `FDTD.from_input()`.
The schema, input identity, material/source settings, array inventory/layout,
finite values and SHA256 are checked without starting time updates. After files
change, reload and verify them even if you restore their earlier contents.

A checkpoint's `checkpoint.json` and `state.bin` store a running state instead.
`FDTDState.from_checkpoint()` creates a new state; `restore_checkpoint()` replaces
an existing state only after a candidate loads successfully. Checks compare the
calculation library, input, dt, E/H/material step numbers, saved arrays and
observation history. The checkpoint's embedded `input.json` is not the prepared
`fdtd.json` envelope. Resume MPI states through `MPIFDTDState`, passing the
caller-owned communicator.

Handled input mismatches or corrupt data leave the accepted state available for
a corrected retry. These checks establish supported storage consistency, not
physical grid or timestep convergence.

## Critical-point (CP) materials

A critical-point (CP) material generalizes the Lorentz-Drude (LD) model with a numerator
that depends on frequency. In atomic Gaussian units with the exp(-i omega t) convention,

    eps(omega) = eps_inf + sum_k (a_k - i omega b_k) / (omega0_k^2 - omega^2 - i gamma_k omega)

`CPTerm(a, b, resonance, damping)` holds one term. `a` has units of energy^2, and `b`,
`resonance` (omega0) and `gamma` (damping) have units of energy; in atomic units all are
angular frequencies. `CriticalPoint(terms, epsilon_infinity=..., units='au'|'ev')` accepts
either atomic units or eV, and `CPModelConfig` is its immutable configuration. A zero
resonance describes a Drude term.

- LD is the special case `b = 0`, `a = f * omega_p^2`. `CriticalPoint.from_lorentz_drude(model)`
  converts a `LorentzDrude` model exactly, and FDTD results with `b = 0` agree with the LD path.
- `CriticalPoint.from_etchegoin(epsilon_infinity, drude=(wp, gamma), terms=[(A, W, G, phi), ...])`
  maps Etchegoin-Le Ru terms onto CP terms.
- `permittivity(omega)` returns the continuous-model permittivity.

Global passivity means `Im eps(omega) >= 0` at all frequencies. `passivity()` checks it in
native code in two parts. First, it scans a fixed log grid (1e-6 to 200 au, 40001 points)
plus a log tail from 200 to 1e8 au (2000 points); the minimum must be at least -1e-12.
Second, it applies an exact high-frequency rule. For omega > 0,

    Im eps(omega) = sum_k omega (a_k gamma_k - b_k omega0_k^2 + b_k omega^2) / |omega0_k^2 - omega^2 - i gamma_k omega|^2
                  ~ sum(b) / omega + sum(a gamma + b omega0^2 - b gamma^2) / omega^3,

so the rule requires `sum(b) >= 0`. When `sum(b)` is zero within rounding (64 machine
epsilons times `sum|b|`), the omega^-3 coefficient must be nonnegative (to 64 machine
epsilons of its own scale). The limit matters because the bilinear FDTD update maps every
frequency up to infinity into the discrete band. `passivity()` returns `min_imag`,
`at_frequency`, `grid`, `high_frequency` (`sum_b`, `next_coefficient`, `passive`) and the
overall `passive`. Construction rejects a non-passive model. `passivity_check=False` skips
the check only at construction: `FDTD`, `FDTDState` and `MPIFDTDState` always rerun it and
reject a non-passive model before any native session starts. Individual terms may have
`b < 0` or `a < 0`; only the sum has to be passive.

The discrete FDTD update is a bilinear (trapezoidal) map of the continuous model, so
passivity is preserved: the discrete susceptibility keeps `Im chi >= 0`. The sign of `b`
was verified against the analytic permittivity of a homogeneous medium. A 20 nm Au slab
agrees with the Fresnel formulas to about 1e-3 at a 2 nm grid (max |ΔT| = 1.04e-3 in the
550 au run). 

### Where CP can be used

`FDTDState` and `MPIFDTDState` accept CP materials alone or mixed with LD materials, with
save, resume and spatial MPI decomposition. Other paths reject CP with an `InputError` that
names `FDTDState`: the `FDTD.run` namelist path, subpixel smoothing, embedded/`NativeEHField`
coupling, `LDState`/`LDStateConfig`/`LorentzDrude.from_config`, and `LDTensorModelConfig`
and tensor materials. Phase 2 (namelist path, subpixel smoothing, point LD, anisotropic
CP, energy representation) is not implemented.

**The separate stored-energy/heat balance does not apply to CP.** `FDTDState.energy_balance_applicable` (and the
`MPIFDTDState` property) is `False` when any material is CP. The `energy_balance_error`
column of `material_history` and `balance_history`, and the
`energy_balance_without_boundary_work` column of `source_history`, are NaN in the serial
and MPI views and in `observations.npz`; all other columns remain finite. `material_energy`
and `material_heat` contain only the LD materials: CP stored energy and dissipation are not
included. Do not use these columns to judge the energy of a CP run.

### Work-based energy balance including CP

`state.work_balance_history` accounts for the cumulative work transferred to materials,
for either CP or LD. With `MPIFDTDState`, only reporting rank zero reads the property;
no additional communication occurs. For crystal coupling, all field ranks explicitly
call `field.gather_energy_balance()` and only field rank zero receives the result.
No per-optical-update collection is added.

See `FDTDState.work_balance_history_columns` for column names. After `time_au`,
columns contain changes from the first row in field energy, material work, source
work, boundary work, their signed sum (all Ha), and a signed relative residual.
Positive work leaves the field. The relative residual divides the sum by the
largest absolute value among the initial field energy and the four changes.
Field energy uses the discrete E/H half-step convention. Boundary work includes
absorbing-boundary losses. Material work includes every CP/LD constitutive current;
source work includes prescribed sources and injected crystal TDDFT currents.
Do not add the injected-current work twice when also reporting electronic absorption.

Material work combines stored energy and dissipation. Do not label all of it heat
or classify a negative instantaneous work as evidence of activity. CP residues may
be signed; independent positive-oscillator energy formulas do not apply termwise.
The separate stored-energy/heat interface retains `energy_balance_applicable=False`
and its NaN columns for CP. Use the work-based budget instead of filling those
columns with zero. Separating CP stored energy from irreversible heat is not supported.

For existing numerical arrays, use `coordinate_work_balance(times, values)` with
`times` of shape `(N,)` in atomic time and `values` of shape `(N,4)` containing
`[field energy, cumulative material work, cumulative source work, cumulative boundary work]`
in Ha. Fortran evaluates it without creating a calculation state, advancing time
or communicating through MPI. A small budget residual does not establish physical
convergence or experimental agreement.

**Memory.** The CP polarization and current states (four arrays, each of shape
`(3, nx, ny, nz, ncp, nm)`, where `ncp` is the largest CP term count and `nm` the number
of materials) cover the whole grid for every material, including LD materials and cells
outside CP regions: about `96 * nx * ny * nz * ncp * nm` bytes.

### Time step

The stable time step is exactly `sqrt(min(1, eps_inf))` times the vacuum limit. This is
sharp, not conservative: a larger step is unstable, and the solver rejects it with
an `InputError`. A candidate with a small `eps_inf` therefore needs a smaller step, which
scales with `sqrt(eps_inf)`. The Au catalog candidate has `eps_inf = 0.001`, so its step is about
0.03 times the vacuum step. Cu (`eps_inf > 1`) is unaffected. Check the time-step
and grid convergence for your own model.

### Catalog candidates

TiO2, Al2O3, Ta2O5 and HfO2 default to their adopted CL approximations through `.model()`. Other stored CP candidates are explicit choices; SiO2 retains its LD default; silver uses its adopted eight-term CP refit and silicon its adopted five-term CP refit. Use `load_material(name).cp_model(name=None)`, which
returns `(CriticalPoint, report)` after a checksum and passivity check; without a name it
requires exactly one candidate. Candidates: Au and Cu `drude+3cp-free-phase`, Ag
`cp8-im_rel`, Si `cp6-im_rel` and TiO2 `tl2-cp4`. For Ag and Si, optimizer status 9 (the
iteration limit) is recorded as a report warning.

```python
from salmonpy.optical_materials import load_material
cp, report = load_material('ag-johnson-1972').cp_model('cp8-im_rel')
```

The following complete example runs the Au candidate in an `FDTDState` on a small grid
(300 steps, within seconds):

```python
import numpy as np
from salmonpy.optical_materials import load_material
from salmonpy.fdtd import FDTD, Boundaries, CurrentSource
from salmonpy.geometry import Geometry, Grid

# Explicit Au alternative. model() selects the adopted model; cp_model(name) selects an alternative.
cp, report = load_material('au-johnson-1972').cp_model('drude+3cp-free-phase')   # ('drude+3cp-free-phase')
print(report['name'], cp.passivity()['passive'])
grid = Grid.from_local_plan({'schema': 'salmonpy.local-grid-plan/1',
    'coordinates': [[-512, -384, -256, -192, -128, -64, 0, 64, 128, 192, 256, 384, 512],
                    [-128, 0, 128], [-128, 0, 128]]})
ids = np.zeros((3, 2, 2, 12), dtype=np.int64)
ids[:, :, :, 5:7] = 1                      # a two-cell Au slab
profile = np.zeros((3, 2, 2, 12))
profile[1, :, :, 3] = 1.                   # Ey current sheet
steps = 300
samples = np.zeros(steps)
samples[:4] = [.001, -.002, .001, 0.]
calculation = FDTD(Geometry(grid), materials=(cp,), dt=0.005, steps=steps,
                   boundaries=Boundaries(('pml', 'pml', 'periodic', 'periodic', 'periodic', 'periodic')),
                   source=CurrentSource(profile, samples), material_ids=ids,
                   pml_thickness=((128, 128), (0, 0), (0, 0)))
with calculation.new_state() as state:
    for _ in range(steps):
        state.step()
    print(state.energy_balance_applicable)      # False: no energy-balance check with CP
    print(np.isnan(state.balance_history[:, state.balance_history_columns.index('energy_balance_error')]).all())
```

### Fitting a CP model

`fit_critical_point(omega, epsilon=None, *, nk=None, terms, drude, units, ...)` fits a
passive CP model, with `terms` CP terms and an optional Drude term, and returns
`(CriticalPoint, CPFitReport)`. It requires the optional `salmonpy[fit]` extra (SciPy).
The optimizer is local (SLSQP from several seeded starts), so there is no
global-optimum guarantee: compare several starts and inspect `report.converged`,
`report.relative_rms_error` and the whole band before use. Fits that did not converge
raise a warning, and the fit raises `RuntimeFailure` when no start is passive.

```python
from salmonpy.optical_materials import load_material
from salmonpy.critical_point_fit import fit_critical_point
data = load_material('au-johnson-1972')    # omega in au (increasing), nk of shape (N, 2)
model, report = fit_critical_point(data.omega, nk=data.nk, terms=3, drude=True,
                                   units='au', weighting='im_rel', starts=8)
print(report.passive, report.relative_rms_error)
```

## Direct disk save and restart on the coordinate grid

Save explicitly between accepted updates:

```python
from salmonpy.fdtd import FDTDState
# state is an open coordinate-grid FDTD state.
state.save_checkpoint('NEW_CHECKPOINT_DIRECTORY')
# Close the original state/process before resuming in a later job:
state.close()
with FDTDState.from_checkpoint('NEW_CHECKPOINT_DIRECTORY') as resumed:
    while resumed.step_number < resumed.calculation.steps:
        resumed.step()
```

There is no checkpoint output by default. Use a new directory for each save;
existing checkpoints are never overwritten. `checkpoint.json` records the step,
units, exact calculation-library hash and file hashes/sizes. `input.json` keeps
coordinates, material IDs/coefficients and the remaining prescribed-current
samples. `state.bin` is written/read by Fortran and contains the split fields,
LD auxiliary oscillators (including the tensor variance channels), charge,
material/PML histories, accumulated work, metric/difference/material coefficients
and solver layout. `observations.npz` keeps all accepted observations.

At saved step n, E, P and J are at n; stored H is at n+1/2. The manifest stores
`field_steps.E=n`, `field_steps.material=n`, and `field_steps.H_twice=2*n+1`.
PML electric/magnetic loss histories remain at their original half steps.
The next current sample consumed is `samples[n]`. Restore reads owned arrays;
it does not initialize a field, regenerate the material/difference coefficients,
repeat earlier currents or step through the saved observation history. Temporary
solver work arrays are allocated/cleared, not regenerated by propagation.

`FDTDState.from_checkpoint` creates an independent candidate. To replace an
existing state, `live.restore_checkpoint(directory)` validates and loads that
candidate first, then replaces the original. A failed read, corrupt payload or
incompatible input leaves the live fields and observation history unchanged.
`checkpoint_capability` can be bound to the common checkpoint callbacks; this
format is serial and does not add MPI restore support.

Keep the exact matching wheel/calculation library: this version checks its
SHA256 and does not promise restart across compilers, platforms or a rebuilt
library. Use the same input and prescribed-current series for in-place restore.
The binary payload stores values and array bounds, never memory addresses.
Save and restore need one complete candidate state plus I/O buffers; account for
that memory. Stage new inputs separately if changing a calculation.

The example can stop after an explicit accepted step and resume in a new process:

```sh
python -m salmonpy.examples.fdtd_local_materials prepare NEW_INPUT_DIRECTORY
python -m salmonpy.examples.fdtd_local_materials run NEW_INPUT_DIRECTORY/fdtd.json PART_RESULTS --stop-at-step 75 --checkpoint NEW_CHECKPOINT_DIRECTORY
python -m salmonpy.examples.fdtd_local_materials resume NEW_CHECKPOINT_DIRECTORY NEW_RESULTS
```

For step/wall-time scheduling use the common `CheckpointSchedule`; it is disabled
by default and performs no background work. Call it after each accepted update:

```python
from salmonpy.checkpointing import CheckpointSchedule
schedule = CheckpointSchedule(interval_steps=100, stop_after_seconds=3600,
                              initial_step=state.step_number)
while state.step_number < state.calculation.steps:
    state.step()
    if schedule.after_step(state.step_number,
            lambda step: state.save_checkpoint(f'checkpoints/step-{step:08d}')):
        break
```

The last update and checkpoint I/O can exceed the time threshold; reserve time
before the scheduler wall limit. Loading a checkpoint never automatically runs
the remaining calculation.


## Spatial MPI decomposition and direct restart of nonuniform FDTD

Pass a caller-initialized mpi4py communicator and an explicit x/y/z process grid.
Fortran performs the numerical work; mpi4py exchanges neighboring tiles and reduces inner products.
No separate SALMON executable is required. All ranks use the same input and call step, save, restore and close collectively in the same order.

```python
from mpi4py import MPI
from salmonpy.fdtd import MPIFDTDState
with MPIFDTDState.from_input("INPUT/fdtd.json", comm=MPI.COMM_WORLD, grid=(2, 2, 1)) as state:
    for _ in range(53): state.step()
    state.save_checkpoint("NEW_CHECKPOINT")
with MPIFDTDState.from_checkpoint("NEW_CHECKPOINT", comm=MPI.COMM_WORLD) as state:
    while state.step_number < state.calculation.steps: state.step()
    fields = state.gather_fields()  # collective; only rank0 receives the full array
    if MPI.COMM_WORLD.rank == 0:
        history = state.history
```

Run this with four allocated ranks. Prepare inputs separately on a login node:

```sh
python -m salmonpy.examples.fdtd_local_materials prepare NEW_INPUT
mpiexec -n 4 python -m salmonpy.examples.fdtd_local_materials run NEW_INPUT/fdtd.json NEW_OUTPUT --mpi-grid 2 2 1 --stop-at-step 53 --checkpoint NEW_CHECKPOINT
mpiexec -n 4 python -m salmonpy.examples.fdtd_local_materials resume NEW_CHECKPOINT NEW_RESUMED_OUTPUT --mpi-grid 2 2 1
```

Each rank retains its owned cells and one neighboring ghost layer for fields, LD oscillators, reciprocal tensors and PML.
`local_fields_split` excludes ghost cells. `gather_fields()` is explicit and collective.
Global observation and energy histories are retained only on rank 0; updates do not allgather the full field.
Tensor iteration still requires global inner products and update acceptance requires error agreement.
PML acts on global external faces, never on internal partition faces.

Use a new shared checkpoint directory visible to every rank. Tile states and global input/history,
step numbers and ownership metadata are saved directly. Loading neither initializes a new field nor replays steps.
`restore_checkpoint()` reads independent candidates on all ranks before publication; a failed read preserves all live states.
The calculation-library SHA256 must match. Pass `grid` explicitly to change rank count or axis decomposition; omission retains the saved process grid.
Closing leaves caller-owned MPI active. This is not recovery from a failed MPI transport/runtime.

Fortran prepares coefficients directly on owned cells and one ghost layer; it never builds global fields/coefficients first.
Primal and dual widths are taken from global one-dimensional coordinates. PML rates use distance to the global external faces.
Collective input identity hashes array buffers without converting full-grid arrays to JSON/Python lists.
`prepare()` writes a small `fdtd.json` and two `.npy` files for material IDs and the source profile.
Transfer the complete directory to storage visible to the allocated ranks. `MPIFDTDState.from_input()` verifies
all array hashes and the physical input identity once on rank 0; each rank then reads its owned cells and one halo.
It retains no global 3D maps or full-grid JSON lists. Coordinates, material records and temporal source samples remain replicated.
Keep input files unchanged while using them; tile reads compare file size and modification time before and after reading.
`FDTD.from_input()` returns a `PreparedFDTD` without global maps. Use the collective entry above for MPI to avoid repeated whole-file verification.
Only serial `loaded.new_state()` explicitly loads the whole grid.
MPI checkpoints use the same external-array representation for their global inputs. Local states load directly without replay.
If the caller instead constructs global arrays in Python and passes `calculation.new_state(comm=...)`, those input arrays remain in the caller.
Serial comparisons cover two/four/sixteen local ranks, axis splits and three-dimensional fields. Multi-node validation remains separate.

### Restart with a different MPI process grid

Use a shared checkpoint directory and a process grid matching the new communicator.
For example, a checkpoint saved on sixteen ranks with `(4,2,2)` can resume on four ranks:

```python
from mpi4py import MPI
from salmonpy.fdtd import MPIFDTDState
with MPIFDTDState.from_checkpoint("CHECKPOINT", comm=MPI.COMM_WORLD, grid=(2,2,1)) as state:
    while state.step_number < state.calculation.steps: state.step()
```

Each process-grid direction must leave at least one owned cell per rank.
The example's `resume ... --mpi-grid 2 2 1` uses the same API.
`restore_checkpoint()` reads saved data into the live state's current decomposition.

Fortran copies saved owned cells into their new locations, including LD pole states,
tensor material variables, split fields and PML memory, charge and source integrals.
It performs no interpolation, coefficient regeneration or replay.
Previously accumulated heat/work are carried once as global offsets; new owned-cell increments are added locally.
These offsets are not local absorption densities. The saved global observation history is retained unchanged.

Each rank reads overlapping saved tiles sequentially, including cells needed for its one-layer halo.
No global assembled intermediate file is created. Loading needs a candidate plus one source tile's additional memory.
A read failure discards all candidates while preserving live states on every rank.
The restored fields are copied exactly; subsequent MPI reduction ordering can introduce roundoff differences.
The format still requires identical calculation-library bytes and does not promise cross-platform portability.

### Check initialization memory

`state.numerical_state_bytes` counts the local Fortran arrays, including halos, scratch buffers, LD/tensors and PML.
It excludes Python input maps, the communication library and temporary initialization allocations; it is not total process memory.
Check process peak memory as well when choosing a calculation size.

A fixed Mac initialization test with a 64³ nonuniform grid, two materials, six-face PML and four ranks
reduced the maximum per-rank peak RSS from 1003 MiB to 192 MiB, about 81%.
The inputs were constructed in Python; this measured fixture is not a general estimate for other inputs/platforms.
Sixteen ranks on the same grid used a maximum peak RSS about 112 MiB and about 29 MiB of Fortran arrays per rank.
Prepared inputs now support tile-only loading. Multi-node and other-platform memory measurements remain separate work.

### Read E/H at requested positions

`sample_fields(positions)` accepts a finite `(n,3)` array of positions in bohr.
Fortran performs trilinear interpolation at each component's distinct Yee positions; points need not lie on grid nodes.

```python
values = state.sample_fields([[0.1, 0.2, 0.3], [1.2, 0.0, -0.4]])
E, H = values["E"], values["H"]  # (n,3), atomic units
step = values["step_number"]
```

E is at step n. H averages the stored values at n-1/2 and n+1/2 to the same integer step n.
`E_step` and `H_step` equal n; `stored_H_twice` is 2n+1, encoding the stored half step.
`positions`, `E` and `H` are independent read-only arrays. Sampling changes neither the state nor its observation history.
Out-of-domain or nonfinite coordinates are rejected while preserving fields.

For MPI, all ranks call in the same order and only the selected root supplies positions:

```python
points = [[0.1, 0.2, 0.3]] if comm.rank == 0 else None
values = state.sample_fields(points, root=0)
if comm.rank == 0:
    E, H = values["E"], values["H"]
```

Coordinates are sent only to their owning rank, which interpolates using its halo and sends results to root; other ranks return None.
No full field is gathered. Direct restart restores the previous H as well, reproducing sampled fields without replay.
The read-only interface is used by `near_field.FDTDFieldStream` for [one-way molecular TDDFT driving](ISOLATED_TDDFT.en.md). Conservative radiation-source feedback is not included in that stream.
Check grid convergence near interfaces; interpolation does not recover unresolved near-field structure.

`sample_fields(..., consumer=callback)` passes the sampled dictionary to callback and returns its result. For MPI, only root executes callback and the existing result notification also reports failure to all field ranks. The molecular stream uses this entry without extra error-agreement collectives. Recovery of external state modified by callback follows that consumer's own contract.

### Refine curved interfaces and the near-field region

Use `plan_local_grid` to resolve the curved surface/gap that creates the near field
and the molecular probe region, while keeping distant cells coarse. Refining only
the molecule does not remove errors from a coarse material boundary. This is a
Cartesian coordinate grid, not block AMR: coordinate planes extend beyond the
fine box. Inspect `cell_counts` and measured memory.

Explicitly prepare an electric sheet source from a plane waveform:

```python
from salmonpy.fdtd import CurrentSource, PlaneWave
from salmonpy.fields import AcosPulse
plane = PlaneWave(AcosPulse(1e-4, .1, 60., polarization=(1., 0., 0.)), 2, -192.)
source = CurrentSource.from_plane_wave(grid, plane, dt=.01, steps=12000)
```

Create grid with `Grid.from_local_plan`. Fortran differentiates the pulse and
conservatively places the sheet. Keep it away from materials and PML. It emits
in both directions; its downstream vacuum wave is calibrated to the prescribed
waveform. This differs from a separate executable's one-way injection, so check
a vacuum control on the same grid. No implicit PlaneWave conversion occurs.
A matching calculation library is required.


Choose fine and coarse widths independently in x, y and z, in bohr:

```python
from salmonpy.geometry import plan_local_grid
bounds = [[-512., -512., -512.], [512., 512., 512.]]
fine_box = [[-208., -80., -80.], [80., 80., 80.]]
reference = plan_local_grid(bounds, fine_box, fine_spacing=(3., 3., 3.),
                            coarse_spacing=(32., 32., 32.), max_growth=1.15)
coarser = plan_local_grid(bounds, fine_box, fine_spacing=(3., 3., 3.),
                          coarse_spacing=(64., 48., 32.), max_growth=1.15,
                          reference_grid=reference)
```

Pass a `plan_local_grid` result as `reference_grid` to retain the faces bracketing the
fine box and an adjacent cell on each side. Existing Fortran routines regenerate
only the outer pieces. An axis whose coarse width and growth are unchanged keeps
all its coordinates. The reference is used only during preparation: the result
contains complete coordinates, so execution does not reread the reference file.
Outer bounds, fine bounds and requested fine widths must match
the reference. Omit the reference when studying different fine widths.
Without a reference, fitting a new coarse grid to the outer box can also shift fine
coordinates. Requested widths are upper bounds: inspect `cell_widths`,
`minimum_spacing` and `maximum_spacing`. `fine_coordinates_fixed` reports reference
retention. Study fine-box extent, spacing and external boundaries separately.

The `salmonpy.examples.local_fdtd_grid` settings JSON also accepts separate
three-element `fine_spacing` and `coarse_spacing` arrays. In the source-distribution
study tool, prepare anisotropic widths or retain a previously prepared fine grid:

```sh
python tools/scan_tip_near_field.py prepare-local anisotropic.json --fine-spacing 3 4 5 --coarse 64 48 32
python tools/scan_tip_near_field.py prepare-local coarse-only.json --reference-plan local-tip.json --reference-case 2 --coarse 64 48 32
```

Both commands prepare inputs only. The second uses the third case (3 bohr) from
the example below; only the grid is inherited from that file. `--fine` gives
isotropic fine-width levels; repeat `--fine-spacing X Y Z` for multiple anisotropic
cases. `--coarse` accepts one isotropic value or three axis-specific values.
`--pml-thickness` sets physical z-PML thickness in bohr, independently of cell
widths. Keep it fixed for a coarse-width-only study. When only a few cells lie in
the PML, also check absorption accuracy and study thickness separately.

The source-distribution tip example separates preparation and execution:

```sh
python tools/scan_tip_near_field.py prepare-local local-tip.json --fine 8 4 3 --coarse 32
```

On a compute node, run the structure and vacuum control for each grid before comparing them. Use new output directories.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for case in 0 1 2; do
  mpiexec -n 8 python tools/scan_tip_near_field.py run-local local-tip.json study/tip-$case --case $case --kernels CALCULATION_LIBRARY --grid 2 2 2
  mpiexec -n 8 python tools/scan_tip_near_field.py run-local local-tip.json study/vacuum-$case --case $case --kernels CALCULATION_LIBRARY --grid 2 2 2 --vacuum
done
python tools/scan_tip_near_field.py compare study comparison.json --kernels CALCULATION_LIBRARY --rtol .05
```

Preparation never starts a calculation. `--fine-lower`/`--fine-upper` select the fine
box, and `--growth` controls adjacent widths. Choose optical dt using the smallest
cell's CFL bound; specify PML in physical length. This example uses transverse
periodic boundaries, representing a tip array rather than an isolated tip. Run
vacuum controls separately with `--vacuum`, and vary fine-box extent, spacing
and boundary distance independently.

A two-grid comparison alone does not establish convergence. If the waveform difference exceeds your tolerance, refine again within the CFL bound. Inspect both total and vacuum-subtracted fields and the absolute errors; change fine-box extent separately.

## Add molecular current on explicit cell coordinates

`FDTDState` and `MPIFDTDState` can add an interval-mean current density to the configured illumination source.

```python
current = state.dipole_current(position, old_dipole, new_dipole, dt=electron_dt)
for _ in range(optical_steps):
    state.step(current=current)
```

The position is in bohr, dipoles are charge dipoles in e·bohr, and `electron_dt` is their interval in atomic time units. If the optical step is one quarter of the electronic step, use the same interval-mean current for four optical updates. Fortran deposits each component at its Yee E positions using interpolation weights and physical grid volumes. The volume integral equals the dipole change per time. The interpolation support must lie inside the domain.

With MPI, `dipole_current` prepares the owning rank's tile and shared boundary values. Prepare and pass it on each rank; a full-domain current array need not be distributed. The returned array is independent and read-only.

Call MPI `step` the same number of times on every rank. Ranks without an external current may use `current=None`. Invalid current input on any rank is rejected on all ranks before updating; correct the input and retry the same step.


This is an electric-dipole source interface. It does not automatically add higher multipoles, remove the self field, or return fields to a molecule. Bidirectional coupling requires an explicit self-field policy and electronic/optical update order. Use a calculation library that provides these current-source operations.

## Calculate a nanostructure and molecule on a locally refined grid

Illuminate an LD nanostructure, drive molecular TDDFT with spatial E/H, and retain the field induced back through the structure. Refine only the tip and molecular region. The molecular position need not coincide with an FDTD grid point.

### Prepare external inputs

Copy the source distribution's `tools/demo_assets/` into your input directory. Edit JSON rather than Python. Length, time, fields and material coefficients use Gaussian atomic units; `source.wavelength_nm` uses nm.

| File or key | Controls |
| --- | --- |
| `molecular-feedback-gold-800nm.json` | Gold 800 nm starting point: domain, fine region, per-axis fine/coarse spacings, growth ratio, optical/electronic steps and duration, source axis/position/polarization/amplitude/phase |
| `molecular-feedback-drude.json` | Alternative artificial Drude example |
| `molecular-materials-*.json` | Material IDs, LD poles/damping and provenance. Types: `lorentz_drude`, `lorentz_drude_tensor`, `dielectric`. Shape `material` accepts an ID string or a one-based index; zero denotes vacuum |
| `molecular-geometry-tip.json` | Box/ellipsoid geometry, positions, sizes and materials |
| `molecular-c2h2.json` | Molecular position, saved-GS input/assets, displayed atoms/bonds. Change together with the matching GS for another molecule |
| `parallel` | Three FDTD spatial divisions and molecular `[k, orbital, x, y, z]` divisions; isolated molecules require k=1 |
| `near`, `plane`, `boundaries`, `observations` | E/H sampling counts/spacings/center offset, observation-plane axes and bounds, boundaries/PML thickness, output/log intervals |
| `feedback`, `execution_mode` | Enable/disable return; `checked` or `performance`. Check the conditions before skipping per-update inspection in performance mode |
| `radiation_control`, `retry_step` | `independent` radiation propagation or `difference` of molecule-present/absent fields; optional retry-test step, normally null |
| `molecular-render.json` | Color limits/maps, density cutoff, camera, dimensions, dpi, fps, video quality and encoder threads |

Reference paths are relative to the main input. `electron_dt/field_dt` must be a positive integer q: perform q optical updates per electronic update. Preparation rejects inconsistent steps. Grid coordinates/counts are derived from the requested spacings, not independently specified.

### Specify the execution environment separately

Copy `molecular-runtime.example.json` to `runtime.json`. Resolve paths relative to that file, or use absolute paths:

- `field_library`: FDTD library and its adjacent `.sha256` checksum file.
- `molecular_build`: build-record JSON for an internally MPI-parallel molecular library accepting three spatial E/H frames. This is not an executable. Use the same MPI as mpi4py.
- `bundle`: existing molecular GS. The C₂H₂ example references `input.inp`, `C_rps.dat`, `H_rps.dat`, `data_for_restart/`. Displayed Cartesian coordinates are compared with the GS input. No new GS calculation is started.
- `analysis_record`: plotting-analysis library path and SHA256 record.
- `threads_per_rank`: threads per rank. `serial_worker`, `serial_validation`, `worker_timeout_seconds` serve the separate-process molecular variant.

Install SALMONpy, NumPy, mpi4py and a matching MPI. Rendering also needs Matplotlib and FFmpeg. See [runtime preparation](RUNTIME.en.md). Import does not build or download anything.

<a id="molecular-feedback-mpi8"></a>

### Separate preparation from execution

Conditions, measured cost, verified scope and save/restart status of the Drude example are collected in the [representative sample guide](SAMPLE_NEAR_FIELD_MOLECULE.en.md).

First set `time.electron_steps` to about 20 and check connectivity in a new directory. Such a run may end before pulse arrival and cannot establish response amplitudes. Use another directory for the full pulse: 21000 electronic steps in the gold template, 3000 in the Drude template. Neither template guarantees physical convergence.

The following uses six FDTD ranks plus two molecular ranks, eight cores with one thread per rank. When changing divisions, launch the sum of both products. Adapt the launcher to your facility and run propagation on allocated compute resources.

Run `incident` after preparation. It keeps the source and removes all matter. `incident/E.npy` stores probe E in atomic units from t=0 at the electronic sampling interval. Use `incident/record.json` → `peak_au` for the incident peak along the polarization. Check pulse coverage and sampling convergence. For a driven source with nonperiodic transverse faces, feedback requires a matching trace and input digest. With periodic sides this stage is optional for unnormalized output only.

```sh
python tools/demo_local_molecular_feedback_mpi.py prepare NEW_DEMO_DIRECTORY \
  --input MY_INPUT/molecular-feedback-gold-800nm.json --runtime MY_INPUT/runtime.json

mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py incident NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py illuminate NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py feedback NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py radiate NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json

python tools/demo_local_molecular_feedback_mpi.py render NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json
```

`prepare` writes inputs/coordinates only, with no MPI launch or propagation. It saves editable `input.json`, referenced JSON copies in `inputs/`, and expanded coordinates/coefficients in `configuration.json`. After changing conditions, prepare from source inputs into a new output directory. Stages do not overwrite results. Inspect a failed stage's log before continuing.

The MPI sample uses no child solver or nested MPI launch. Full and vacuum-reference calculations run sequentially on the same field group. For a separate-process molecular solver, pass the same input/runtime to `tools/demo_local_molecular_feedback.py`, launch only the field ranks, and also allocate resources for the molecular process.

`feedback` can be saved part way and continued in a separate MPI job. `feedback NEW_DEMO_DIRECTORY --runtime MY_INPUT/runtime.json --stop-after 40 --checkpoint NEW_CHECKPOINT` saves, right after accepting electronic step 40, both FDTD groups (with the molecule and the self-vacuum reference), the molecule, the field-prediction history and the accumulated observations into a new directory, then exits without writing `combined/` or `molecule/`. Continue in the same output directory with `feedback NEW_DEMO_DIRECTORY --runtime MY_INPUT/runtime.json --resume NEW_CHECKPOINT`. States are loaded directly; earlier steps are not recomputed. The checkpoint is bound to the hash of the prepared `configuration.json`; resuming with other conditions or modified files is rejected before any calculation. The resumed molecule uses a new work directory `feedback-worker-from-NNNNNN`. The checkpoint needs disk space for all arrays of both FDTD groups and the molecular state. `illuminate` and independent `radiate` accept the same checkpoint options, with N measured in optical steps. They save FDTD state and observation history. Restore into a separate identically prepared output directory; radiation also requires the identical molecular dipole history. Difference-only post-processing is excluded. See the [representative sample](SAMPLE_NEAR_FIELD_MOLECULE.en.md#8-save-and-restart) for steps and scope.

To change rendering without rerunning physics, add `--render-input MY_INPUT/molecular-render.json` to `render`. Common color limits apply across frames; values above the ceiling saturate without changing numerical data.

### Outputs and update numbers

`illuminate/` contains molecule-free illumination; `combined/` contains full and vacuum-reference fields; `molecule/` contains dipole, electron number and density changes from the initial state; `radiate/` contains the molecule-induced field; `movies/` contains videos and display notes. `difference` is not an independent radiation verification. Squared `|E_with−E_without|²` differs from signed `|E_with|²−|E_without|²`, which includes interference; neither is time-averaged Poynting flux.

With feedback, inject the same molecular current into full FDTD and a vacuum calculation without structure or incident light. Return `E_drive=E_total−E_vacuum,mol`, likewise H. This retains Hartree and molecule→structure→molecule feedback. Subtract molecule-free illumination again to display the structure-mediated contribution alone.

After q initial optical updates, electronic endpoint n maps to optical update `q+q*n`. E is sampled at the integer step; H is centered from adjacent half steps. Predict the next interval from known E/H, advance electrons once, then advance light q times using `(p[n+1]−p[n])/dt_electron`. Pass the new subtracted field to the next electronic update. There is no within-interval iteration. With `feedback=false`, electrons receive only molecule-free E/H.

The incoming field is spatially varying but the outgoing source is electric-dipole only, excluding full microscopic current, higher multipoles and magnetic radiation. Deposition is paired with interpolation under the volume inner product, preserving integrated dipole current and conjugate `J·E` work. Removing the full direct vacuum self field also removes its transverse part; this is not a vacuum radiation-reaction or spontaneous-emission model.

Vary optical/electronic steps, fine spacing/extent and distance to absorbing boundaries separately. Compare molecular E/H, polarization, electron-number conservation and integrated `J·E`. Smooth movies do not establish convergence.

When `Grid.from_local_plan` reads a saved local grid, its geometry is determined by the three cell-face vectors in `coordinates`. Faces must be finite and strictly increasing, with at least two cells per axis. Counts, centers and minimum widths are derived from those coordinates, which the grid owns independently. Reading starts no calculation. This reader does not comprehensively revalidate every diagnostic or unit field in a saved JSON plan. Prepare lengths in Bohr and use a consistent `plan_local_grid` result when assessing spacing and CFL diagnostics.

### CP candidates with background permittivity at least one

`load_material(id).model()` returns the catalog's adopted model and its report.
TiO₂ (`tio2-siefke-2016`) uses the 56-term CP approximation to the Urbach-tail
Cody–Lorentz reference `cl4-urbach-20261209`; silver uses `cp8-refit-20261209`,
silicon uses `cp5-refit-20261209`, and SiO₂ uses one-pole LD.
TiO₂ is calibrated at approximately 1.51–5.97 eV: whole-band relative RMS against
the stored data is 0.0339%, and the FDTD approximation's maximum absolute Im ε
error over 1.5–2 eV is 6.29e-10. These values concern that thin-film dataset,
not arbitrary crystal phases, temperatures, anisotropy or extrapolated bands.
HfO₂ uses a 79-term CP approximation to CL2 + CL6 over approximately 1.5–10 eV.
See [optical data](OPTICAL_DATA.en.md) for adopted models, bands and local errors.

List `material.cp_fits` and select another CP candidate explicitly with
`material.cp_model(name)`. Omitting the name is allowed only for a single candidate;
several candidates are not selected implicitly by residual alone.
Use `material.model(poles=...)` to select a stored LD pole count explicitly.
Loading a model does not refit it.

Background-constrained comparison candidates remain available as
`cp-epsilon-infinity-ge-1-im_rel` for Au/Cu/Ag/Si and
`cp-epsilon-infinity-ge-1-abs` for TiO₂. They are distinct from adopted defaults.
The excess absorption around 2 eV reported for the older standalone TiO₂ CP
candidates and that abs candidate does not describe the adopted CL-derived approximation.
Compare transparent-band absolute Im ε errors and high-energy residual shape in
separate plots. Do not automatically interpret oscillatory residuals as an
additional physical peak or a time-window artifact.

`minimum_epsilon_infinity=1.0` in `fit_critical_point` is an explicit fit choice.
Use `signed_amplitudes=True` when allowing negative resonant amplitudes; Drude
weight stays positive. Small background permittivity reduces the field timestep
limit in proportion to `sqrt(min(1, epsilon_infinity))`. After loading the chosen
model, estimate timestep and memory using its coefficients and the actual grid.
Passivity admission uses sampled frequency grids, a high-frequency tail and
asymptotic checks; it is not an all-frequency mathematical proof.

Use CP materials in coordinate-grid FDTD states. CP stored material energy is
not tracked: `energy_balance_applicable` is false and affected balance columns
are NaN. E/H and applicable flux/current observations remain available; NaN is
not evidence of zero energy error.

For the CP work-based budget, use `work_balance_history`; this is distinct from separating storage and heat.

## Uniform-grid TF/SF vacuum and material checks

Use a batch executable rebuilt from this source. Earlier releases lack
`wave_input='tfsf'`. The example below prepares input only (atomic units).
The existing two-sided sheet remains available via `PlaneWave`.

```python
from salmonpy.fdtd import FDTD, FDTDMPI, TFSF
from salmonpy.fields import AcosPulse
from salmonpy.geometry import Geometry, Grid

pulse = AcosPulse(.001, 16., 1.2, start=.04, polarization=(.6, .8, 0.))
grid = Grid((40, 40, 40), (2., 2., 2.))
calc = FDTD(Geometry(grid, ()), (), .004, 448,
            source=TFSF(pulse, axis=2, direction=1, margin=10),
            observations=((1., 1., 1.), (1., 1., -21.)))
text = FDTDMPI((4, 2, 2)).input_text(calc)
```

Choose axis 0/1/2 and direction +1 or −1. The first implementation supports a single
linearly polarized Acos2 pulse, axial PML and paired periodic or PML sides, without restart
or embedded stepping. The total-field box covers zero-based indices
`margin ... N-1-margin` on PML axes and the entire periodic axes. Leave at least 10 cells on each
PML side including eight PML cells. Keep probe interpolation stencils entirely
on one side of the interface. The two probes above sample total and scattered fields.

The auxiliary Yee line starts two cells upstream of the first total-field
index. Each rank pads the line by half the batch length in steps to prevent
reflections from returning. This costs O(Naxis + steps) memory per rank and
up to quadratic work in steps. Use short validation runs. Compare to the
discrete wave and separately check continuum convergence. Keep measuring
the actual incident field for normalization.

From the checkout with one thread per rank and the package on the Python path,
run `python tools/test_tfsf_mpi.py MPI_SALMON NEW_OUTPUT --refine`.
Add `--baseline OLD_MPI_SALMON` for the sheet regression.

`python tools/test_tfsf_material_mpi.py MPI_SALMON NEW_OUTPUT`

Keep unsmoothed isotropic dielectric and Lorentz–Drude media inside the total-field
region with two vacuum cells inside each TF/SF face. The 16-rank test compares
scattered fields with vacuum-subtracted total fields for finite objects (six PML faces)
and film reflectance and transmittance with a transfer matrix solution (periodic sides).
Add the phase-aligned vacuum field to the downstream scattered field before squaring.

## Coordinate-grid TF/SF

With rebuilt native kernels and PML on all six faces, use
`model.new_state(comm=comm, grid=(4,2,2), tfsf=TFSF(pulse,0,margin=10))`.
Supply a zero CurrentSource in the in-memory FDTD model. On the nonuniform axes
leave two cells between PML and each TF/SF face and two vacuum cells inside.
Isotropic dielectric and LD media are supported. Incidence is axial with E at
integer times and H half a step ahead. Energy balance is unavailable because
the injection work is excluded. Specify the auxiliary source at state creation
only. Input serialization and restart of this source are unsupported.
Run `mpiexec -n 16 python -m mpi4py tools/test_coordinate_tfsf_mpi.py` to verify.
