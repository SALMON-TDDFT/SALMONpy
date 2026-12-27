# Band structures

[日本語](BANDS.md)

## Read and plot existing bands

`BandStructure.from_salmon('band.dat')` reads SALMON `theory='dft_band'` block
output. `k_cartesian` contains actual Cartesian k in bohr^-1; `energies` has
axes (k, band, spin) in Hartree. Plotting requires optional Matplotlib and an
explicit energy reference in eV. Importing does not compile anything.

Reading an existing `band.dat` needs neither a SALMON executable nor Matplotlib.
Plotting needs Matplotlib; a new band calculation needs the supported executable
and a saved GS. `reference_ev` is a display energy zero in eV, not a band index.
It changes the plot, not stored Hartree eigenvalues. Setting a path valence maximum
to zero does not establish a global band edge or an indirect gap. Propose a path
for the actual cell rather than reusing the cubic-Si example for another cell.

```python
from salmonpy.bands import BandStructure
bands = BandStructure.from_salmon('band.dat')
ax = bands.plot(reference_ev=0.0)  # Absolute energies, no automatic Fermi shift.
ax.figure.savefig('bands.png', dpi=160)
```

After installing a compatible wheel, install Matplotlib separately if needed.
A source install with `[plot]` also needs the Fortran build toolchain.

## Calculate from a reviewed saved GS

First save GS and residual history, show the residual plot, and wait for human
review even when converged or part of an approved series. Then propose the band
path, band count, tolerance, iterations, energy reference and resources for
confirmation. Do not run GS and bands as one uninterrupted research stage.
See [DFT](DFT.en.md) and [research workflows](RESEARCH_WORKFLOWS.en.md).

`BandInitialState` copies and owns a self-contained saved GS bundle. Supply the
original DFT input, `data_for_restart/{info.bin,occupation.bin,wfn.bin}`, and
bundle-relative potential/coordinate assets. Hashes establish file identity,
not physical convergence or the provenance of arbitrary binary restart files.

```python
from salmonpy.bands import BandInitialState, BandPath
from salmonpy.fdtd import SalmonExecutable

engine = SalmonExecutable(executable_path, validated_sha256)
path = BandPath(
    vertices=[[0, 0, 0], [.5, 0, 0], [.5, .5, 0], [.5, .5, .5], [0, 0, 0]],
    intervals=[4, 4, 4, 4], labels=['Γ', 'X', 'M', 'R', 'Γ'],
)
# Execute only after review of the saved GS and proposed band settings.
with BandInitialState.from_salmon('gs-bundle', 'gs.inp', executable=engine) as gs:
    result = gs.run(path, 'new-band-run', bands=24,
                    tolerance=1e-5, max_iterations=300, threads=2)
ax = result.plot(reference_ev=0.0)
ax.figure.savefig('bands.png', dpi=160)
```

This path is for an eight-atom cubic Si cell, not primitive FCC Si. Vertices are
fractional coordinates in that cell's reciprocal basis; supercell bands are
folded. The coarse grid/path in the connection example is not a converged gap.
`examples/plot_bands.py band.dat bands.png` uses the path maximum of the 16 occupied
unpolarized bands as zero for the 32-electron Si example; it does not find the
whole-Brillouin-zone VBM or metallic Fermi level.

## Supported calculation conditions

The runner supports periodic, unpolarized, fixed-ion PZ, Libxc-PZ and Libxc-PBE,
one MPI rank. A matching executable must provide `SALMONPY_BANDS_V1` in
`band_status.dat`; Libxc requires a corresponding enabled build. TB-mBJ, SOC,
DC, geometry optimization and MPI launching are unsupported by this adapter.
Supported wheel platforms do not certify this additional executable.

The GS grid/cell/states/XC/potentials and original integration mesh are retained.
Band iterations keep the density-derived potential fixed rather than running SCF.
Original analysis outputs and MPI partition are not inherited. `max_iterations`
replaces `nscf` and is a cumulative iteration limit across all k blocks, not a
per-block limit. `bands` gives the number of bands required to converge;
`tolerance` is the eigenvalue-change tolerance in Hartree, not a discretization
error bound. Inspect convergence for every block.

`BandPath` accepts up to ten segments. Endpoints are included; four segments
with four subdivisions give 17 displayed points. Padding points duplicate the
last endpoint and are removed from plotted arrays. Return requires successful
execution, all requested bands converged and calculated k matching the requested
path; missing status, nonconvergence or interruption is an error.

Each run uses a new directory outside the initial bundle. `native/` retains
staged files, actual input, logs and raw output; `result/` contains arrays,
units and conditions. Failure retains `band-run.json` and `native/stdout.log`.
A plotting failure does not erase completed calculation results. Repeated paths
from the same initial object start independently. Closing it releases the copied
initial bundle while leaving result directories intact.

## Explicit k points and automatic paths

`ExplicitKPoints(kpoints)` owns a read-only copy of fractional coordinates with
shape (nk,3), independent of ASE. It can replace BandPath in `run` and uses
`&band/file_band_kpoints` (point count followed by three fractional columns).
It adds/removes only calculation padding, with no interpolation. It has no
segment/label metadata, so use an external path-aware plotter rather than
`BandRun.plot` for this case.

Optional `ase f90nml seekpath` enables structure-based high-symmetry paths.
Manual paths do not need SeeK-path. Source installs can select the `[bands]`
extra; wheel users install optional packages separately.

```python
from salmonpy.ase import atoms_from_initial, automatic_bandpath, run_bands

atoms = atoms_from_initial(initial)
path = automatic_bandpath(atoms, reference_distance=0.025)
print(path.path)  # Preparation only; inspect labels and branches.
# After human confirmation of the path and calculation settings:
result = run_bands(initial, atoms, path, 'new-bands',
                   bands=number_of_bands, reference_ev=energy_zero_ev)
```

Omitting path in `run_bands(initial, atoms, directory=..., bands=...,
reference_ev=...)` also generates it. `path_options` accepts, for example,
`reference_distance=0.04`, `symprec=1e-5`, `with_time_reversal=True`. Distance is
inverse angstrom and symmetry tolerance is angstrom. `ase-input.json` records
the method, library versions, labels and settings; the energy reference stays
explicit. See [ASE](ASE.en.md).

HPKOT paths are returned in the original reciprocal cell without replacing or
rotating the GS structure. Supercell labels may refer to primitive-cell symmetry;
retain library warnings. Magnetic/SOC symmetry may require physical knowledge
beyond the structure; choose time reversal accordingly. This path generation is
for fully periodic 3D structures, and does not extend the runner's SOC scope.
Use suitable manual in-plane k_z=0 paths for vacuum-separated 2D materials or
other non-3D-periodic plotting purposes. The `ase_bands` external JSON selects
`path: null` for automatic generation or a string for a manual path; `automatic`
and `points` control their settings. Plotting paths do not replace GS/RT
Brillouin-zone integration meshes.

Path convention: [Hinuma et al., Computational Materials Science 128, 140 (2017)](https://doi.org/10.1016/j.commatsci.2016.10.015).

## Research records

`result.research_record_data()` returns saved band-array and condition references
without rerunning, plotting or shifting energies. Format/integrity checks do not
certify physical convergence. See [output records](OUTPUTS.en.md) for the scope of
saved-band checks and optional ancillary files.
