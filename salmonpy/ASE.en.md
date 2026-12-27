# ASE structures, bands and optical response

The optional `salmonpy.ase` module copies ASE structures and paths into the
ASE-independent DFT/band/TDDFT interfaces. Importing it does not import ASE;
calling ASE operations requires the optional dependencies:

```sh
python -m pip install "ase>=3.26,<4" "f90nml>=1.4,<2"
```

Install a compatible SALMONpy wheel first. solver DFT/TDDFT/bands also need an
explicitly installed, audited external runtime (see [runtime setup](RUNTIME.en.md)).
Nothing is compiled or downloaded on import. The bridge does not change solver
solver order. Ordinary LD/SBE/TDDFT use does not require ASE.

## Neutral structures and electron counts

`dft_from_atoms(atoms, pseudopotentials=..., states=..., grid=..., kmesh=...)`
returns an independent DFT model without running a calculation. Cell rows and
positions are converted from Å using SALMON's 0.52917721067 Å/bohr.
It preserves the cell and ordered atoms; no primitive-cell conversion is implicit.

`electrons=None` uses the sum of pseudopotential valence charges over atoms.
KY uses the fourth field in its first header record; NC-UPF uses
`PP_HEADER/z_valence`. `Pseudopotential.valence_electrons` exposes this value.
An explicit count must match the neutral sum. Invalid/noninteger charges are
rejected, never rounded or inferred from atomic numbers. The supplied atomic
number and potential/XC identity still need verification; KY does not identify
its element in this charge header. Odd-electron closed shells are unsupported.

`states` and `kmesh` remain required. Specify either `grid` or `grid_spacing` with `grid_spacing_unit`; see [structure/grid preparation](STRUCTURE.en.md). No automatic setting can guarantee
convergence. Choose initial values against the purpose and memory/CPU budget,
then check the target observable against grid, k-point, band and time-step changes.
The ASE Calculator also accepts omitted electrons, resolving/checking them for
each structure before solver execution. It supports PZ/Libxc-PZ/Libxc-PBE with scalar KY/NC-UPF potentials, energy and forces only.
Libxc needs a matching runtime. Validate potential/XC identity. Stress is not supported;
each geometry retains a separate GS directory. See [Calculator and warm start](ASE_CALCULATOR.en.md).

## Atoms to A-driven current

### ASE structure to GS only and review

Follow the [research workflow](RESEARCH_WORKFLOWS.en.md): propose structure, numerical settings, saved data, resources and stopping point, then wait for human confirmation. The numbers below are an eight-atom Si connection example, not recommendations for another material. Prepare/audit ASE `atoms`, potential `pseudo` and compatible executable `engine`, then execute only the confirmed GS stage.

```python
from salmonpy.ase import dft_from_atoms
from salmonpy.dft import SCFSettings
from salmonpy.errors import SCFReviewRequired

model = dft_from_atoms(
    atoms, pseudopotentials=[pseudo], states=32,
    grid=(16, 16, 16), kmesh=(2, 2, 2),
)
report_directory = None
try:
    gs = model.run(
        engine, 'new-gs', scf=SCFSettings(max_iterations=500, tolerance=1e-10),
        threads=1, save_restart=True,
    )
except SCFReviewRequired as review:
    gs = review.result
    report_directory = review.report_directory
if report_directory is None:
    report_directory = gs.write_scf_report('new-gs-review')
print('Saved GS:', gs.directory)
print('SCF converged:', gs.converged)
print('Residual report:', report_directory)
```

This script ends here. Save GS even when converged, show the residual plot, last residual, threshold and paths, then stop. Reuse an existing unconverged-result report rather than repeating SCF. Inspect `report.json` for plot availability and actually present the generated `residuals.png`; if plotting was unavailable, explain the saved CSV and missing capability. Even an approved series cannot advance to the next calculation before human review.

### Optical response from saved GS after human review

Only after the human selects the saved GS and confirms the A/c `drive`, dt/duration, outputs and resources, execute the following separately. It is not a continuation to concatenate with the GS script.

```python
from salmonpy.dft import GroundStateResult
from salmonpy.crystal import respond

gs = GroundStateResult.open('new-gs')
with gs.tddft_initial_state(executable=engine, max_steps=20, threads=1) as initial:
    response = respond(initial, drive, output_directory='new-current')
```

This route performs no new SCF. For an unconverged GS, pass the loader's `allow_unconverged=True` only after the user explicitly chooses provisional use; never set it automatically to bypass review. Each `respond` uses an independent state.

`tddft_from_atoms` combines GS calculation and initial-state loading. It cannot insert the human review after SCF, so use the separated route above for these research workflows. Neither that helper nor the combined `examples/ase_tddft.py` connection regression is the entrypoint for staged research execution. Their existing API functionality is unchanged.

A compatible DFT/TDDFT executable is required; acquisition/compilation is not automatic. This response route covers neutral, periodic, unpolarized, fixed-ion, one-rank PZ/Libxc-PZ/Libxc-PBE. A is A/c in atomic units; output is **physical charge-current density j**, minus SALMON electronic matter current J; do not negate it again.

## Band and geometry bridge

`atoms_from_initial(initial)` reads the original GS geometry (inline or relative
coordinate file; Cartesian or fractional; au or A_eV_fs) into new Atoms.
`run_bands(initial, atoms, path, directory, reference_ev=..., **run_options)`
validates structure and passes ASE BandPath points unchanged to the solver band
runner. Ordered species must match, positions are equivalent modulo lattice
translations, and cell/position tolerance is 1e-8 Å. No provenance of binary GS
files is inferred beyond the supplied input and manifest.

The returned `ASEBandRun` retains the solver result and ASE `band_structure`.
It saves `ase-bands.json` and `ase-input.json`; `.plot(...)` delegates to ASE.
For conversion only, use `explicit_path` or
`to_ase_band_structure(bands, path, reference_ev=...)`. The energy reference is
explicit, never an inferred Fermi level. Arrays change from (k, band, spin) Hartree
to (spin, k, band) eV using 27.211386245988 eV/Hartree. Actual Cartesian k points
must match the supplied path/cell. Headless plotting needs an Agg mode (saving figures without opening a window).

The standard crystalline TDDFT configuration is **transverse** (`trans_longi='tr'`).
Longitudinal is an explicit alternative field component, not the default.
Isolated systems, non-collinear spin and Ehrenfest remain first-release targets;
they are not yet implemented by this ASE entry.

### SOC input preparation

`dft_from_atoms(..., spin_orbit=True)` constructs an SOC DFT model with fully relativistic NC-UPFs and spinor state-count checks. `prepare_dft` only stages the input. The `prepare_wse2_soc` example reads an explicit structure file. This does not establish SOC forces in Calculator, SOC band support or SOC `tddft_from_atoms`. See the current [Ni smoke-test scope](NICKEL_SOC.en.md).


SOC input requires fully relativistic NC-UPFs for every element. Omitted states default to twice the electron count; use, for example, `electronic_temperature_k=300` for temperature. ASE initial magnetic moments and initial charges are not imported. SOC input generation does not imply SOC forces in ASE Calculator or SOC support in `tddft_from_atoms`.
Structure conversion and calculation do not download potentials automatically. Obtain them explicitly beforehand with the [pseudopotential download interface](PSEUDOPOTENTIALS.en.md).

## Automatic high-symmetry lines

Install the optional `ase f90nml seekpath` dependencies after a compatible SALMONpy wheel: `python -m pip install ase f90nml seekpath`. Source builds can select the `[bands]` extra. Manual paths do not require SeeK-path.

```python
from salmonpy.ase import atoms_from_initial, automatic_bandpath, run_bands

atoms = atoms_from_initial(initial)
path = automatic_bandpath(atoms, reference_distance=0.025)
print(path.path)  # Inspect labels/branches; this starts no calculation.
result = run_bands(initial, atoms, path, 'new-bands',
                   bands=number_of_bands, reference_ev=energy_zero_ev)
```

Omit path with `run_bands(initial, atoms, directory='new-bands', bands=..., reference_ev=...)` to generate it during the explicitly requested run. Customize with `path_options={'reference_distance': 0.04, 'symprec': 1e-5, 'with_time_reversal': True}`. Reference spacing is in inverse angstrom; symmetry tolerance is in angstrom. `ase-input.json` records the method, library versions, labels and settings. The energy reference remains explicit.

SeeK-path's HPKOT lines are expressed in the original reciprocal cell; GS atoms/cell are not standardized or rotated in place. For a supercell, the primitive-cell path may be returned and labels need not denote supercell high-symmetry points; retain and review library warnings. Structural symmetry alone may be insufficient for magnetic/SOC models: choose with_time_reversal for the physical model and use a manual path when needed. This automatic route is for fully periodic 3D structures. Use a suitable manual path for isolated systems or in-plane k_z=0 plots of vacuum-separated 2D materials.

The ase_bands sample reads `path: null` for automatic selection or a path string for manual selection. Its external JSON contains `automatic` settings and manual `points`. Plotting lines do not replace the GS/RT Brillouin-zone integration mesh.

Path convention: [Hinuma et al., Computational Materials Science 128, 140 (2017)](https://doi.org/10.1016/j.commatsci.2016.10.015).

## Record ASE band results

`ASEBandRun` returned by `run_bands` implements `research_record_data()` and may be returned directly from a batch runner. It links saved `ase-bands.json` and `ase-input.json` to the underlying band result, recording eV units and the supplied `reference_ev`. It does not shift energies or regenerate plots. A reference mismatch between saved bands and input is reported explicitly.

```python
from salmonpy.outputs import save_research_record
# ase_band_result was returned by a completed run_bands call.
save_research_record("new-ase-band-research.json", material={"id": "my-material"},
                     **ase_band_result.research_record_data())
```

`atoms_from_initial` also reads unpolarized isolated molecular input geometry, preserving nonperiodic boundaries and unwrapped positions. This does not extend the supported Calculator or band-calculation scope.

Treat SALMON forces as diagnostic outputs, not as trusted inputs for geometry optimization or phonon generation. Use a separate method such as QE for relaxation and force constants, then pass the resulting structures to SALMONpy GS/optical-response calculations. Implementation checks, including NLCC records, do not certify force accuracy. See [Calculator force interpretation](ASE_CALCULATOR.en.md).
