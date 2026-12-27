# Reading and saving calculation outputs

[日本語](OUTPUTS.md)

`save_arrays` stores named arrays with explicit metadata in a new output directory.
`OutputArchive.open` verifies the archive; its `array`, `table`, `cube` and
`decomposed_current` methods read indexed data. These are postprocessing operations:
no solver is started, downloaded or compiled.

## Start from the data you have

| Data | Reader or next analysis |
|---|---|
| SALMON text tables | `salmonpy.analysis.read_table(path)` |
| SOC magnetization and spin current | `read_spin_dynamics(path)`; retain its time grid separately from current |
| Files before/after a restart | `read_table([before, after])` / `read_spin_dynamics([before, after])` |
| A named-array archive | `OutputArchive.open` below |
| Current and E for optical spectra | [optical analysis](OPTICAL_TRAJECTORIES.en.md); check units, signs and times |

Reading does not rerun a calculation. Output archives and restart checkpoints are different. For MPI placement and computation across nodes, see [coupled calculations](COUPLED.en.md).

## Charge current, magnetization and spin-current dynamics

The existing Fortran solver writes `*_rt.data` and, for SOC, `*_rt_spin.data`.
`Jm_x/y/z` in the first file are matter current. Charge current is `j=-Jm`.
The Python `state.step(A)` and `state.current` already return charge current; do not negate them again.
Set `&analysis out_rt_spin_step=1 /` in the input for per-step spin observations.
The default stride is 100; native rules also output steps 0,1 and the final step.

```python
from salmonpy.outputs import read_spin_dynamics
spin = read_spin_dynamics('material_rt_spin.data')
t = spin.time
m = spin.magnetization       # (sample, x/y/z)
js = spin.spin_current       # (sample, spin polarization x/y/z, flow direction x/y/z)
js_zx = js[:, 2, 0]          # z-polarized spin flowing in x
print(spin.time_unit, spin.magnetization_unit, spin.current_unit)
```

Magnetization retains native `mag_x/y/z`, including component-sign conventions;
it is not converted to a magnetic moment in Bohr magnetons. The integrated density-matrix formulas are
`Mx=Re(rho12+rho21)/2`, `My=Re(-i*rho12+i*rho21)/2`, `Mz=Re(rho11-rho22)/2`.
The reader does not reinterpret these in another spin-coordinate convention. Spin current retains
the native Pauli-matrix definition, without an extra hbar/2 factor or sign conversion.
`pauli_current` retains all four 0/x/y/z channels with axes `(sample, Pauli index, flow direction)`.
All arrays are read-only. Units come from the native headers without inference or conversion.
Physical observables are computed by Fortran; Python reads and organizes them.

## Save existing time series

```sh
python -m salmonpy.examples.outputs_roundtrip NEW_OUTPUT --rt-data material_rt.data --spin-data material_rt_spin.data
```

This extends the existing sample and does not run a calculation. It stores
`time_current`, `charge_current`, `time_spin`, `magnetization`, `spin_current` and
`pauli_current`. The sign conversion `j=-Jm` is explicit and uses NumPy's compiled
negate operation. Unit and definition metadata accompany the arrays.
Current and spin files can have different sampling times, strides and initial samples.
Their time axes remain separate: there is no row-number alignment or interpolation.
Restart output segments are not automatically stitched. Read completed output files,
not files being written concurrently by another process.

The Pauli identity channel matches native matter current Jm at matching times and units. Python charge current is j=-Jm.
See [NICKEL_SOC.en.md](NICKEL_SOC.en.md) for reading outputs and supported conditions.

### Check SOC component axes and observation times

`Time` is the electronic step index `n` times `dt`, converted to the header's time unit, not an optical half-step index. A fresh calculation records step zero; a restarted calculation records its restart-step initial state. Later output follows step 1, the final step and multiples of `out_rt_spin_step`. Current and spin rows therefore need not align. Compare explicit matching physical times with their units.

`spin_curr_z_x` is z-polarized spin current flowing in x, indexed as `spin_current[:,2,0]`. `pauli_current[:,0,:]` is the identity-matrix channel, not a physical spin polarization called zero. Compare it with matter current Jm at matching times/units; distinguish its sign from charge current j. Occupations and k weights are already applied by the writer; do not multiply them again.

Magnetization columns are labeled `none` and contain the cell-integrated density-matrix quantities defined above. Spin-current and time headers retain the conversion selected by the output settings. The reader retains labels without identifying/converting unit systems or converting magnetization to magnetic moment. Any interpretation as angular-momentum flow requires an explicit user-defined conversion from the Pauli convention.

### Read restart output segments together

Pass output files in calculation order to `read_table` or `read_spin_dynamics`.

```python
from salmonpy.analysis import read_table
from salmonpy.outputs import read_spin_dynamics
current = read_table(['part1/ni_rt.data', 'part2/ni_rt.data'])
spin = read_spin_dynamics(['part1/ni_rt_spin.data', 'part2/ni_rt_spin.data'])
```

Keep the absolute `Time` column in every file. No time shifts or unit conversions are applied. Column names, order and units must match, and times within each file must increase strictly. Overlapping rows are removed only when every component matches exactly; conflicts raise an error. If output rounding causes differences, review which data to retain explicitly. Missing intervals are preserved, so check sample spacing before spectral analysis. The returned `source` and `headers` retain all source paths.


Reading a table does not establish uniform sampling for Fourier analysis. `spectrum` rejects unequal intervals caused by missing observations. Do not hide a gap by renumbering time; explicitly select a contiguous interval or review the saved data.

## Fourier transforms of large time series

`salmonpy.analysis.spectrum` uses NumPy by default. For long multicomponent series, install the optional dependency with `pip install 'salmonpy[analysis]'` and call `spectrum(time, values, fft_backend='scipy', workers=4)` to use parallel SciPy FFTs. Keep `workers` within your CPU allocation. Frequencies, sign, window and normalization remain the same; input arrays are unchanged. Floating-point rounding may differ. The result's `config` records the backend and worker count. The default path does not import SciPy.

## Record material, conditions, convergence and cost

`save_research_record` writes a new JSON research index without running a solver
or deciding convergence. Supply material ID and structure/potential provenance in
`material`; XC, grid, Nk, dt and parallel settings in `conditions`; explicit units
in `results`; compared settings, reasons and unverified scope in `convergence`.
Put measured time/memory and measurement method in `cost`. Use `None` for unknowns.

```python
from salmonpy.outputs import save_research_record, read_research_record
record = save_research_record(
    "research.json",
    material={"id": "sample-si", "structure_source": "structure-source.json"},
    conditions={"dt": {"value": 0.02, "unit": "au"}},
    results={"current": {"artifact": "current", "unit": "au"}},
    convergence={"status": "not-assessed", "reason": "short connection test"},
    cost={"elapsed_seconds": None, "peak_rss_bytes": None},
    outcome="completed",
    artifacts={"current": "current.data", "comparison": "comparison.png"},
)
checked = read_research_record("research.json")
```

Prepare the referenced files first. Existing output archives and GS reports may
be linked by their manifests; checking a manifest alone does not validate all its
members. Each selected file is linked by relative path, SHA256 and size, without
copying it. Paths can contain `..`: preserve relative locations when moving the
record. No URLs are downloaded and no evidence files are executed. Use
`verify=False` only to inspect metadata when evidence is unavailable.

`outcome` is `prepared`, `completed`, `failed` or `interrupted`. Completion does
not certify physical validity. The user may supply `scientific_assessment`
separately (default unspecified). This index is not a restart checkpoint and does
not replace backend-specific restart data. Existing records are never overwritten.

## Build a research record from saved GS results

`GroundStateResult.research_record_data()` verifies the saved GS and collects
recorded input conditions, energy, final SCF residual/threshold/iteration count,
available cost measurements and evidence references. It runs no SCF and copies
no wavefunctions, densities or restart arrays.

```python
from salmonpy.dft import GroundStateResult
from salmonpy.outputs import save_research_record

gs = GroundStateResult.open("saved-gs")
data = gs.research_record_data(report_directory="new-scf-diagnostics")
record = save_research_record("new-research.json", material={"id": "my-material"}, **data)
```

`report_directory` must be a new folder outside the saved GS. It requests residual
CSV and, when plotting dependencies are available, a figure, both linked from the
research record. Omit it for read-only collection. Without plotting dependencies,
CSV/final residual remain available and plot unavailability is recorded. Input,
log and manifest references do not embed all GS arrays in the research record.

Passing the SCF threshold leaves grid and k-point convergence `not-assessed`.
Unconverged SCF remains `review-required` / `interrupted`. TB-mBJ total energy is
explicitly an unvalidated diagnostic; force capability is not certified here.
New `DFT.run` results record solver subprocess wall time including startup.
Unmeasured time or memory stays unknown, never zero or an inferred estimate.

A batch runner may return this saved GS object directly. Requested settings and
recorded calculation settings are retained as `conditions.requested` and
`conditions.recorded`. Batch-operation wall time is recorded separately as
`adapter_elapsed_seconds`, so reading a reused GS is not confused with its original
SCF cost.

## Collect TDDFT, LD, SBE and FDTD output archives

`OutputArchive.research_record_data()` verifies the saved archive and collects
recorded conditions, array names/shapes/dtypes/units and file references. Use the
archive returned by TDDFT `finish()` or `save_arrays()` directly.

```python
from salmonpy.outputs import OutputArchive, save_research_record
archive = OutputArchive.open("saved-response")
data = archive.research_record_data()
record = save_research_record("new-response-research.json", material={"id": "my-material"}, **data)
```

Arrays are not copied; current signs, units and sampling times are unchanged.
Missing units remain unknown. Saved diagnostics are retained under
`convergence.recorded_diagnostics`; convergence and electron-number conservation
are not newly judged here, so status remains `not-assessed`. Archive completion
does not establish completion of the requested physical duration or scientific
validity. Explicit `metadata.outcome` is retained; otherwise `completed` describes
the saved archive operation. Missing time/memory stays unknown; original solver
cost is kept distinct from batch collection time.

A batch runner may return the archive directly. The common `report_directory`
argument is accepted, but this collector performs no derived analysis or plotting
and creates no directory. Use the relevant analysis API explicitly to generate
spectra/diagnostic figures, then add references to the research record.

## Collect FDTD and band-run results

`FDTDResult.research_record_data()` and `BandRun.research_record_data()` return the same research-record mapping. A batch runner may return either result object directly.

```python
from salmonpy.outputs import save_research_record
# fdtd_result and band_result are returned by previously executed calculations.
save_research_record("new-fdtd-research.json", material={"id": "my-structure"},
                     **fdtd_result.research_record_data())
save_research_record("new-band-research.json", material={"id": "my-material"},
                     **band_result.research_record_data())
```

FDTD verifies recorded input/asset hashes and indexes observation-table columns/units, plane streams and root-level data/cube files. Plane streams are references only: no loading, interpolation, R/T or energy-budget calculation occurs here. An original full output hash inventory is not assumed; output hashes are captured when saving the research record. After a failed run, unreadable partial observation tables remain referenced with their unreadable status.

Band collection checks agreement between the saved array archive and run record, and links available input/log/eigenvalue files. Energies stay in Hartree without automatically subtracting a Fermi level or plotting reference. Request plots explicitly through the existing `plot(reference_ev=...)` method.

Neither collector reruns the calculation, copies restart arrays or infers unmeasured costs/convergence. The shared `report_directory` argument is accepted but creates no new plot or directory.

Read saved batch summaries with `salmonpy.preparation.read_structure_batch_results`, without ASE or solvers. Even `verify=False` checks item-record hashes and material bindings; `verify=True` also checks referenced evidence. Standalone records accept `read_research_record(..., manifest_sha256=RECORDED_SHA256)` to anchor metadata bytes. See [batch result reading](PREPARATION.en.md#inspect-saved-batch-results).

## Separate readback checks from scientific assessment

`OutputArchive.open()` checks the schema version, indexes, array names/layout,
dtype and finite values. Default `verify=True` also compares recorded file SHA256.
`verify=False` skips byte-integrity verification but retains structural and
finite-array checks. Writing an archive refuses an existing destination.

`read_research_record()` checks record structure, material identity fields and
finite JSON metadata. By default it also compares referenced file sizes and
SHA256. `verify=False` permits metadata inspection without verifying evidence
files. References are relative paths to caller-selected files; evidence may live
outside the record directory.

These checks detect corruption and mismatched records, not correct units,
convergence or physical interpretation. Assess recorded criteria, costs and
scientific conclusions against their evidence and actual-data figures.

### Verification scope for saved band results

`BandRun.research_record_data()` checks the completed run-report schema/status and compares its recorded fields with saved-array conditions. It verifies the output archive hashes and, when `band-input.inp` remains available, its recorded input hash. Export neither calculates nor plots bands or shifts their energy reference; energies remain in Hartree.

Missing optional logs/raw outputs are omitted from the evidence references without blocking array export. This does not certify complete input availability or recompute arrays from raw band.dat for comparison. Provenance authenticity, grid/k convergence and the choice of Fermi reference are not certified. After repairing corrupt or inconsistent files, export can be retried without rerunning band calculations.
