# CC0 optical measurements and adopted material models

See [crystal templates for exchange](FAST_HSE_SYMMETRY.en.md).

This is a small pinned numerical subset of the RefractiveIndex.INFO database,
explicitly distributed under CC0. Listing/loading is offline: no download,
refit, compilation, MPI initialization or SALMON run. Unit and n/k conversions
use the bundled Fortran calculation routine.

```python
from salmonpy.examples.optical_materials import usage
from salmonpy.optical_materials import list_materials, load_material

for row in list_materials():
    details = usage(row)
    adopted = row.get('recommended_response')
    label = adopted['name'] if adopted else (details['fdtd_route'] or 'frequency-domain only')
    print(row['id'], label, details['fit_wavelength_nm'])

data = load_material('au-johnson-1972')
print(data.metadata['doi'], data.metadata['conditions'])
# Full source samples: data.omega (AU), data.energy_eV, data.nk, data.epsilon
model, report = data.model()  # stored coefficients; never refits
print(report)  # LD and CP reports have different fields
# Explicit alternative: data.model(poles=8)
```

## Current adopted models

These are the defaults returned by model(). CL references include an Urbach tail; FDTD uses their CP approximations. Counts are the time-domain terms (including the Drude term for silver). Relative RMS is for complex epsilon in the calibrated band, not a maximum-error or physical-accuracy guarantee.

| ID | Adopted model | FDTD terms | Relative RMS |
|---|---|---:|---:|
| au-johnson-1972 | LD | 6 | 4.11451% |
| ag-johnson-1972 | cp8-refit-20261209 | 8 | 2.32482% |
| cu-johnson-1972 | LD | 6 | 4.59724% |
| al-mcpeak-2015 | LD | 4 | 0.161883% |
| si-aspnes-1983 | cp5-refit-20261209 | 5 | 1.25549% |
| sio2-rodriguez-2016 | LD | 1 | 0.0429784% |
| al2o3-zhukovsky-2015 | cl-6-relative-urbach-20261209 | 42 | 4.61053e-05% |
| tio2-siefke-2016 | cl4-urbach-20261209 | 56 | 0.0339102% |
| ta2o5-rodriguez-2016 | cl-4-log-urbach-20261209 | 71 | 1.16253% |
| hfo2-franta-2015 | cl2-cl6-urbach-10ev-20261209 | 79 | 0.0739959% |
| sin-beliaev-2022 | tl1-cp17-20261212 | 17 | 0.00337295% |

## Source data and retained LD candidates

The following pole counts and errors describe retained LD candidates, not the current defaults above.

| ID | Source | Conditions | LD poles | LD relative epsilon RMS |
|---|---|---|---:|---:|
| au-johnson-1972 | Johnson/Christy 1972 | Room temperature | 6 | 4.11% |
| ag-johnson-1972 | Johnson/Christy 1972 | Room temperature | 20 | 2.62% |
| cu-johnson-1972 | Johnson/Christy 1972 | Room temperature | 6 | 4.60% |
| al-mcpeak-2015 | McPeak et al. 2015 | Evaporated Al, 150 Å/s, template-stripped from Si | 4 | 0.162% |
| si-aspnes-1983 | Aspnes/Studna 1983 | Room temperature, <111>, n-type 2.3e14 cm^-3 | 6 | 4.65% |

The full original wavelength tables are retained. Fits request 1.5–6 eV, while
fit_band_eV_actual records the actual included measurement endpoints; wavelength
rounding and discrete points leave a slightly narrower range. These are global,
unweighted complex-epsilon RMS residuals, not maximum pointwise, reflectance or
resonance-position errors. The selected SciPy fits satisfy their local optimizer
termination criteria. This is not a guarantee of a global optimum or physical accuracy.
Keep film, temperature, orientation and doping conditions in view.

Candidate fits and their objectives are recorded for each pole count. Each pole-count record keeps the other trials in
alternative_trials; selection minimizes the weighted fitting objective. LD curation uses
the smallest count with global RMS at most 5%, recommended_dt*omega_max at least 0.01,
and measured-point weighted error at most 10%. These are screening heuristics.
Ag defaults to the adopted eight-term CP model. The old 20-pole linewidth-constrained LD candidate remains stored. The
12-pole model (RMS 2.74%, local error 26.7%) remains an explicit alternative. The Al4 model has RMS 0.162%; other candidates remain in alternative_trials.
Silicon defaults to adopted `cp5-refit-20261209`. Stored LD6 (4.65%) and LD8 (3.53%) remain explicit alternatives via `.model(poles=6)` and `.model(poles=8)`.
Inaccurate or unfinished fits warn rather than stopping a runnable calculation.
Field CFL and timestep convergence remain separate.

n+i*k assumes mu=1 and exp(-i omega t). P/J remain dispersive poles; the
instantaneous background is epsilon_infinity. See LD.en.md. Load once and reuse
the immutable model to create independent states.

## Rights, identity and reproduction

Upstream: https://github.com/polyanskiy/refractiveindex.info-database
Pinned commit: e6d15e364f70de1cad8a96a20f75689f2fba8b21
Official distribution terms: https://refractiveindex.info/about (CC0-1.0).
Database citation: M. N. Polyanskiy, Scientific Data 11,94 (2024),
https://doi.org/10.1038/s41597-023-02898-2.
Original sources: https://doi.org/10.1103/PhysRevB.6.4370,
https://doi.org/10.1021/ph5004237, https://doi.org/10.1103/PhysRevB.27.985.

optical_data/raw retains byte-identical YAML. CC0-1.0.txt and SOURCE_README.md
retain the upstream dedication/README; catalog.json records paths, URLs, commit,
checksums, references and sample conditions. Original journal articles, figures
and website text are not bundled. Source measurements and derived coefficients,
and the data dedication and code license, remain distinct. Loading checks source
and selected-parameter hashes.

Refitting is an explicit offline operation:

```bash
python tools/fit_optical_materials.py NEW_RESULTS --poles 2 4 6 8 --initial-recorded
```

The installed wheel carries this tool under its runtime SDK. All new scalar LD
fits use the standard shape-reference method described in LD.en.md. Supply
--poles and --energy-range for the intended candidate set. Stored coefficients
are loaded as data; refitting does not silently replace them. --export-catalog is an
explicit replacement of the exported library; no network or solver run occurs.

Refitting requires the optional `salmonpy[fit]` extra; loading stored models does not.

## Oxide thin-film extension

Eleven datasets are retained. These are sample-specific scalar n,k films, not generic single-crystal values.

| ID | Sample | Retained LD poles | LD relative RMS |
|---|---|---:|---:|
| sio2-rodriguez-2016 | Reactive e-beam film, substrate heated to 300 °C | 1 | 0.0430% |
| al2o3-zhukovsky-2015 |20 nm ALD film on Si, deposition 120 °C | 1 | 0.0332% |
| tio2-siefke-2016 |350 nm ALD film, broadband measurements/dispersion model | 8 | 4.47% |
| ta2o5-rodriguez-2016 | Reactive e-beam film, substrate heated to 300 °C | 2 | 2.39% |
| hfo2-franta-2015 |112.7 nm e-beam film on c-Si, amorphous/fine-polycrystalline, room temperature | 1 | 1.29% |

The requested band is 1.5–6 eV; discrete endpoints are recorded in fit_band_eV_actual.
Al2O3 reaches only about 5.88 eV. The fitted band does not cover the full retained table.
TiO2 poles 8/10 meet residual screening but exhausted the optimization budget; warnings remain.
Many original optical tables are dispersion-model or Kramers–Kronig reconstructions
from measurements, not unprocessed measured points. n-only datasets are not silently
assigned k=0. There are 88 retained trials:66 previous plus 22 oxide trials.

## Tensor representation of source data and LD

Relative epsilon[i,j] uses lab xyz and exp(-i omega t). data.epsilon_tensor has shape(N,3,3);
For an LD model, model.permittivity_tensor(omega) returns omega.shape+(3,3), immutable complex arrays. CP models do not expose this LD tensor API; use isotropic CP in supported coordinate-grid FDTD states.
Scalar n,k sources without directional information store one independent component:
epsilon_ij=epsilon*delta_ij. Off-diagonals are zero; all diagonal entries are equal.
This is an explicit isotropic model assumption, not experimental evidence of isotropy.
The metadata records tensor_representation and axes.

```python
from salmonpy.optical_materials import load_material
from salmonpy.ld import LorentzDrude

data = load_material("sio2-rodriguez-2016")
measured_tensor = data.epsilon_tensor
model, report = data.model()
tensor = model.tensor_config  # LDTensorModelConfig, one independent component
response = LorentzDrude.from_config(tensor)
# FDTD(geometry, materials=(tensor,), dt=..., steps=...)
# LDMaterialProvider(tensor) also accepts the common configuration.
```

FDTD projects the compressed isotropic tensor exactly to the existing coefficients,
retaining arithmetic and update order. The A-endpoint LD adapter accepts the same
configuration but returns dispersive-pole current only; the field owns the instantaneous
background. These scalar source tables do not determine general anisotropy.
Supply independent tensor data for that purpose; see LD and FDTD_MATERIALS guides
for tensor fitting, rotations and off-diagonal field updates.
No supplied component is silently dropped.


## Linewidths and fit quality

Choose linewidth floors as modeling conditions. A narrow floor can allow sharp
between-sample structures; a large floor can broaden real features. New fits use
the same standard shape-reference objective for every floor. Compare measured
and between-sample residuals, and inspect transparent windows separately.

The bundled Ag20 candidate uses a floor of 0.002 au, an explicit modeling
assumption rather than a measured linewidth. Loading coefficients does not fit
them. New results record initial models, linewidths, reference settings and
optimizer conditions. Reproduction requires those records and the matching
software version. A new fit is a candidate until it is adopted for its use.

## Information checked when loading

Loading checks the catalog schema, license identifier and bundled license-text hash, then the selected source table's filename and hash. Supported tables have wavelength/n/k columns; positive strictly increasing wavelength, nonnegative n/k and finite values are checked before frequency conversion. Selecting a stored LD candidate also checks its coefficient digest. Loading does not fit models or download data.

Use provenance, sample conditions and calibrated bands as recorded evidence. Hash agreement alone does not establish applicability to your sample, local fitting accuracy or out-of-band behavior. Inspect candidate/residual warnings and compare measured and modeled real/imaginary responses and residuals in the target band. Embedding scalar data in a diagonal tensor assumes isotropy; it is not an independent anisotropic measurement.

## Loading models by material

Call `load_material(ID)` to load a catalog entry.

| Material | API and use |
| --- | --- |
| Au, Cu, Al, SiO₂ | `model()` returns scalar LD. Select available stored CP alternatives with `cp_model(name)`. |
| Ag, Si, Al₂O₃, TiO₂, Ta₂O₅, HfO₂, SiN | `model()` returns scalar CP for coordinate-grid FDTD states. |
| `hbn-grudinin-2023`, `hbn-grudinin-2023-visible` | `model()` returns a crystal-frame LD tensor. Check the calibration of the near-infrared phase and visible entries. |
| `alpha-moo3-toksumakov` | `model()` returns the 250–1700 nm frequency-domain tensor in crystal `a, b, c` order. Load individual eigenpolarizations for coordinate-grid FDTD with `fdtd_cp_model("a")`, `fdtd_cp_model("b")`, or `fdtd_cp_model("c")`. |
| `aln-feneberg-2013` | `model()` returns the 200–1700 nm frequency-domain tensor. Use `fdtd_cp_model("ordinary")` or `fdtd_cp_model("extraordinary")` for separate eigenpolarizations in coordinate-grid FDTD. The returned report records the validated uses and UV limitations. |
| `ge-nunley-2016` | `model()` returns the 200–1700 nm Gaussian model. Use `fdtd_cp_model("isotropic")` for the CP155 model in coordinate-grid FDTD. The report gives the near-infrared validation for a 100 nm film and the weak-absorption limits. |
| `gap-bulk-three-component` | `model()` returns the 200–1700 nm isotropic bulk GaP response at room temperature. Call `permittivity(omega)` to evaluate the sum of the indirect-edge, direct-transition and UV components. Use `fdtd_cp_model("isotropic")` to load CP243 for coordinate-grid FDTD. |

For a frequency-domain tensor, call `model, report = material.model()` and then `model.permittivity_tensor(omega)`. The angular frequency `omega` is in atomic units. Convert vacuum wavelengths with `wavelength_to_frequency(wavelength_um)`.

<a id="catalog-models-fdtd"></a>

### Use any catalog model in the optical and FDTD workflows

Run `python -m salmonpy.examples.optical_materials` to list all IDs and routes.
Run `python -m salmonpy.examples.optical_materials --material ID --usage` for offline metadata, the
evaluation and FDTD loaders, and the recorded validation. `fit_wavelength_nm` is the frequency-domain
model band. `fdtd_verified_wavelength_nm` is the separately recorded FDTD benchmark band.
A null verification band provides no band-wide validation claim. Look for polarization-specific records
under `metadata.fdtd_cp_fit` and in the returned report.

| Catalog route | Model to pass to FDTD |
| --- | --- |
| Scalar `scalar_ld`, `coordinate_grid_scalar_ld`, or `coordinate_grid_scalar_cp` | Load the adopted coefficients with `model, report = material.model()` and use the coordinate-grid FDTD route. Use `cp_model(name)` when deliberately selecting a different scalar CP candidate. |
| `tensor_ld` | Use `material.model()` and align grid and crystal axes. The hBN and MgF₂ responses assume zero absorption. |
| `material.fdtd_cp_model(axis)` | MoO₃ uses `"a"`, `"b"`, or `"c"`; AlN uses `"ordinary"` or `"extraordinary"`; Ge and GaP use `"isotropic"`. Each call returns scalar CP. Choose the axis for the crystal orientation and incident polarization. Use `model()` to obtain the frequency-domain response. |
| Null FDTD route | Evaluate the frequency-domain model with `material.model()`. FDTD requires a separately validated time-domain model. |

Pass vacuum wavelengths in **µm** (`0.532` means 532 nm) to `wavelength_to_frequency()`.
The returned `omega` is angular frequency in atomic units. Use `permittivity(omega)` for scalar
responses and `permittivity_tensor(omega)` for tensors. FDTD takes `dt` in atomic units
(1 au ≈ 24.188843 as). With the reviewed Ni benchmark geometry and inputs:

```python
from salmonpy.fdtd import FDTD
from salmonpy.optical_materials import load_material, wavelength_to_frequency

material = load_material("ni-johnson-1974")
model, report = material.model()
omega, _ = wavelength_to_frequency([0.532])
epsilon = model.permittivity(omega)
# Use the prepared geometry, source, boundaries, material IDs, PML, and probes.
calculation = FDTD(
    geometry, (model,), dt=2.400 / 24.18884326505, steps=len(source.samples),
    source=source, boundaries=boundaries, material_ids=material_ids,
    pml_thickness=pml_thickness, observations=observations,
)
calculation.prepare("NEW_INPUT_DIRECTORY")
```

See [coordinate-grid FDTD](FDTD_MATERIALS.en.md#run-an-fdtd-state-on-explicit-cell-coordinates)
for mesh and source preparation and the separate execution step. Reuse saved coefficients when
the sample, polarization, and pulse band match. For new coefficients follow the
[optical fitting and FDTD research workflow](RESEARCH_WORKFLOWS.en.md#3-optical-fitting-followed-by-fdtd).

| Model ID | Selection and validation notes |
| --- | --- |
| `w-weaver-1975` | CP9. FDTD was checked over 200–1700 nm against the same-coefficient transfer matrix. The near-IR permittivity zero crossing is shifted about 17 nm to longer wavelength. |
| `ti-johnson-1974-shortband-ld5` | Intended for 200–800 nm. FDTD validation covers 205–780 nm. |
| `ti-johnson-1974-longband-ld3` | Intended for 800–1700 nm. FDTD validation covers 820–1650 nm. Source holdout wavelengths are 821 and 1393 nm. |
| `ni-johnson-1974` | FDTD validation covers 200–1700 nm. On the tested grids with a minimum x width of 1.25 nm, the CFL upper bound was 2.761 as. Initialization rejected 3.750 as, and the benchmark ran at 2.400 as. Recompute CFL for another grid. |
| `pt-tselin-2024` | FDTD validation covers 200–1700 nm. The source is an 80 nm deposited film on quartz. The benchmark is a 30 nm freestanding film in vacuum. |

A Ti pulse with appreciable spectrum on both sides of 800 nm requires one causal model across
its entire spectrum. Agreement with the same-coefficient transfer matrix measures the numerical error
for the benchmark conditions. Check the source sample and fit residuals for use on another specimen.

### GaP frequency response and FDTD

`gap-bulk-three-component` is the isotropic room-temperature bulk GaP entry. For vacuum wavelengths of 200–1700 nm, `material.model()` returns the adopted three-component Cody–Lorentz frequency response. The catalog lists the original optical references under `sources`. Load CP243 from the same entry for coordinate-grid FDTD.

```python
from salmonpy.optical_materials import load_material

material = load_material("gap-bulk-three-component")
cp, report = material.fdtd_cp_model("isotropic")
# Supply materials=(cp,) to a prepared coordinate-grid FDTD calculation.
```

The 200–1700 nm benchmark evaluated reflectance, transmittance and absorptance for a free-standing 100 nm film in vacuum at normal incidence. It used propagation-axis cell widths of 2.5 and 1.25 nm, a fixed 3.75 as time step and observation windows of 240 and 360 fs. At 1.25 nm and 360 fs, the largest difference from the transfer matrix using CP243 was 0.161 percentage points. The reflectance at 399 nm differs from the transfer matrix using the adopted three-component model by 10.77 percentage points.

At 450 nm, the fine-grid FDTD absorptance at 360 fs was 9.69%, compared with 10.63% in the three-component reference. The CP243 approximation retains artificial structure near 532 nm. At 550 nm, absorptance on the 1.25 nm grid changed from 0.00945% at 240 fs to 0.01168% at 360 fs. The CP243 transfer-matrix value was 0.01234%. The benchmark supports estimating weak absorption near 550 nm. The much smaller long-wavelength absorption falls below the resolution of the tested observation windows. See `report["validation"]` for errors by grid and window and the numerical values at individual wavelengths.

#### Second-harmonic generation in (110) GaP

For **1313 → 656.5 nm** SHG, use the bulk magnitude `|d₃₆| = |d₁₄| = 36.8 pm/V` measured by Shoji et al. The example adopts positive crystal-frame `d₁₄` for a single domain. [Shoji et al., Table 11](https://doi.org/10.1364/JOSAB.14.002268)

Align the right-handed grid axes with the film normal `x ∥ [110]`, the pump polarization `y ∥ [−1 1 0]`, and the generated polarization `z ∥ [001]`. A 1313 nm `Ey` pump gives `Pz = −2 ε₀ d₁₄ Ey²`. The projected coefficient is `d_zyy = −36.8 pm/V`.

Prepare separate coordinate-grid FDTD inputs for the pump and the generated light using the same CP243 film, mesh, and time step. Supply `materials=(cp,)` when preparing both inputs, and assign material ID 1 to the film. Drive the pump with `Ey` at 1313 nm and set the incoming signal source to zero. For transversely uniform normal incidence, the propagation coordinates of the `Ey` and `Ez` Yee fields match. Pass the time difference of the squared pump field into the generated `Ez` component as a current.

```python
from pathlib import Path
import numpy as np
from salmonpy.fdtd import FDTD, chi2_axis_current
from salmonpy.optical_materials import load_material

material = load_material("gap-bulk-three-component")
cp, _ = material.fdtd_cp_model("isotropic")
shg = material.metadata["nonlinear_optics"]["shg_d14_1313_nm"]
pump = FDTD.from_input("PUMP_DIRECTORY/fdtd.json")
signal_dir = Path("SIGNAL_DIRECTORY")
signal = FDTD.from_input(signal_dir / "fdtd.json")
ids = np.load(signal_dir / "fdtd-material-ids.npy", allow_pickle=False)
d_map = np.where(ids[2] == 1, shg["orientation"]["signed_d_zyy_pm_per_v"], 0.0)
with pump.new_state() as fundamental, signal.new_state() as generated:
    old = fundamental.electric_component(1)
    for _ in range(pump.steps):
        fundamental.step()
        new = fundamental.electric_component(1)
        generated.step(current=chi2_axis_current(old, new, d_pm_per_v=d_map, dt=pump.dt, axis=2))
        old = new
    trace = generated.history[:, [0, 4]]
```

The two columns of `trace` are time and `Ez` in atomic units. Extract the 656.5 nm component. The example uses an undepleted pump and the measured coefficient at this single wavelength pair.

Seven cases tested a free-standing 100 nm film at normal incidence. The time step was 0.006 fs. On the 2.5 nm grid, the 108–132 fs window gave forward outputs of **0.32559 and 5.20945 W/cm²** for nominal incident intensities of 0.1 and 0.4 GW/cm². Both grids gave an output ratio of 16.00. The largest relative errors against the CP243 slab solution with multiple reflections were 0.186% on the 2.5 nm grid and 0.761% on the 5 nm grid. Against the three-component reference, the errors were 0.417% and 0.994%. The output differed by 0.596% between grids and by at most 0.000003% between the 84–108 fs and 108–132 fs windows. For the `[001]` pump control, the generated field was zero throughout the run. See `nonlinear_optics.shg_d14_1313_nm.fdtd_validation` for details.

#### Difference-frequency generation in (110) GaP

This entry includes undepleted-pump DFG from **800 and 1550 nm to 1653.33 nm**. CP243 supplies the linear dispersion at all three wavelengths. The nonlinear coefficient is a **33.34 pm/V** Miller estimate from the measured bulk `|d₁₄| = 36.8 pm/V` for 1313→656.5 nm SHG. The scaling uses the product of `Re(ε) − 1` at the three wavelengths from the three-component Cody–Lorentz model. Using the measured 70.6 pm/V at 1064→532 nm as the anchor gives 53.30 pm/V and changes the predicted absolute output by a factor of **about 2.56** at fixed pump intensities. [Shoji et al., Table 11](https://doi.org/10.1364/JOSAB.14.002268)

Use the right-handed axes of the SHG example, with film normal `x ∥ [110]`, both pumps along `y ∥ [−1 1 0]`, and generated light along `z ∥ [001]`. Drive the pump FDTD input with both wavelengths in `Ey` and set the incident source in the generated-light input to zero. Use the same CP243 film, grid, and time step in both inputs. In the SHG example, replace `d_map` with the following values. Use the total pump field for the quadratic current in the generated `Ez` component and extract 1653.33 nm from the trace.

```python
dfg = material.metadata["nonlinear_optics"]["dfg_d14_800_1550_nm"]
d_map = np.where(ids[2] == 1, dfg["orientation"]["signed_d_zyy_pm_per_v"], 0.0)
```

Eight cases tested a free-standing 100 nm film at normal incidence, with a 0.006 fs step. The 2.5 nm grid results from the 132–180 fs window are compared with both slab solutions with multiple reflections.

| Nominal 800 / 1550 nm intensities (GW/cm²) | FDTD (W/cm²) | CP243 solution (W/cm²) | Three-component solution (W/cm²) |
| --- | ---: | ---: | ---: |
| 0.1 / 0.1 | 0.104153 | 0.104156 | 0.100404 |
| 0.4 / 0.1 | 0.416512 | 0.416625 | 0.401617 |
| 0.1 / 0.4 | 0.416660 | 0.416625 | 0.401617 |

Increasing the 800 nm or 1550 nm pump intensity by a factor of four increased the output by factors of 3.9990 and 4.0005, respectively. In the later window on the fine grid, the maximum difference from the CP243 solution was 0.027%, and differences from the three-component solution were 3.71–3.75%. The baseline output changed by 0.100% between 2.5 and 5 nm grids. The difference between the 84–132 and 132–180 fs windows was at most 0.116%. The 1550 nm-only control gave `7.83e−17 W/cm²` in the later window, and the generated field was zero throughout the `[001]` pump control. See `nonlinear_optics.dfg_d14_800_1550_nm.fdtd_validation` for individual values and the validation record.

### Linear LiNbO₃ permittivity tensors

`linbo3-zelmon-1997` is undoped congruently grown bulk LN at 21 °C. Its relative permittivity follows the published Sellmeier dispersion. [Bulk source](https://doi.org/10.1364/JOSAB.14.003319)

`linbo3-kovalevich-2016-xcut` is a 700 nm single-crystal X-cut film prepared by He⁺ ion implantation and bonded to SiO₂ on an LN substrate. It uses the published regression of spectroscopic ellipsometry measured over 300–1700 nm. [Film source](https://doi.org/10.1364/OL.41.005616)

Both models cover **400–1700 nm**. The tensor is in crystal `x, y, z` order with diagonal `εo, εo, εe`. In the X-cut film, crystal `x` is the surface normal and optic axis `z` lies in the film plane. To evaluate the tensor in the lab frame, use `R @ epsilon_crystal @ R.T`, where the columns of `R` are the crystal unit axes expressed in the lab frame. The transparent-band approximation sets `k=0`. Use a model with measured loss to evaluate absorption.

```python
from salmonpy.optical_materials import load_material, wavelength_to_frequency

omega, _ = wavelength_to_frequency([1.550])
bulk, _ = load_material("linbo3-zelmon-1997").model()
film, _ = load_material("linbo3-kovalevich-2016-xcut").model()
epsilon_bulk = bulk.permittivity_tensor(omega)
epsilon_film = film.permittivity_tensor(omega)
```

At 1550 nm, `n_e − n_o` is **−0.07355** for bulk and **−0.05386** for the film. Film minus bulk is **+0.01969**, corresponding to a reduction of about 27% in magnitude. The film value is evaluated from the published dispersion fit.

#### Load the LN LD tensor for FDTD

`fdtd_ld_model()` returns the lossless Lorentz–Drude equivalent of the published dispersion. The bulk model has three Lorentz poles per eigenpolarization. The film has one Lorentz pole and one zero-frequency Drude term per eigenpolarization. The film's Drude term represents the quadratic wavelength contribution.

Pass the crystal optic axis `z` as the lab-frame unit vector `optic_axis`. In the X-cut example below, the film normal (crystal `x`) is grid `z`, and the optic axis is grid `y`. At normal incidence, `E_y` is extraordinary and `E_x` is ordinary. Add separate SiO₂ and LN substrate layers to reproduce the measured stack.

```python
from salmonpy.optical_materials import load_material

bulk_ld, _ = load_material("linbo3-zelmon-1997").fdtd_ld_model(optic_axis=(0., 0., 1.))
film_ld, _ = load_material("linbo3-kovalevich-2016-xcut").fdtd_ld_model(optic_axis=(0., 1., 0.))
# FDTD(..., materials=(film_ld,))
```

Use an optical pulse with significant spectral weight within 400–1700 nm and negligible DC. The `k=0` approximation supports reflection, transmission, phase and birefringence calculations.

The FDTD benchmark uses normal incidence on a 700 nm slab in vacuum and a transfer-matrix reference with the same dispersion over 400–1700 nm. At 96 fs with a 0.004 fs step, the maximum reflectance, transmittance and transmitted phase-difference errors across the two meshes were 0.366 percentage points, 0.839 percentage points and 0.263° for bulk dispersion, and 0.388 percentage points, 0.375 percentage points and 0.182° for film dispersion. For the bulk model, the maximum change in transmittance between 72 and 96 fs was 1.65 percentage points at 1644 nm. Both meshes used 2 nm spacing inside the slab and differed in the exterior. See the [FDTD materials guide](FDTD_MATERIALS.en.md) for input preparation.

#### Second-harmonic generation with the quadratic response

The separate `nonlinear_optics` metadata records `|d33| = 25.2 pm/V` for bulk
congruent LN at a 1064 nm fundamental and a 532 nm second harmonic. The X-cut
film entry uses the bulk value as a proxy. Choose the sign from the polar-domain
convention. [Shoji et al.](https://doi.org/10.1364/JOSAB.14.002268)

The serial coordinate-grid FDTD route supports type-0 generation with a
grid-aligned optic axis and collinear pump and signal. For a grid-z pump, use
`FDTDState.electric_component(2)` before and after each pump update. Pass those
samples to `salmonpy.fdtd.chi2_axis_current(old, new, d_pm_per_v=d_map, dt=dt, axis=2)`,
with the signed coefficient on LN electric edges and zeros elsewhere. Pass the
returned current to `signal_state.step(current=current)` on the same interval.
Use the same grid, linear LD material and timestep in both states, and switch off
the incident source in the signal state. The current is the interval-mean
polarization derivative for SI `P_NL = 2 ε₀ d33 E²`, returned in atomic units.
Analyze the 532 nm component of the generated field.

The X-cut film model is adopted for **1064 to 532 nm type-0 SHG** in the
validated configuration, a 700 nm membrane in vacuum at normal incidence.
At nominal incident intensities of 0.1 and 0.4 GW/cm², the 2 nm film mesh gives
81.85 and 1309.61 W/cm² of forward 532 nm intensity. Relative discrepancies
against the analytic slab solution with internal reflections are 0.19% on the
2 nm film mesh and 0.72% on the 4 nm film mesh. With a 0.004 fs timestep, the
84–112 fs and 112–140 fs fitting windows differ by at most 0.0038%.
Quadrupling the pump intensity gives an output ratio of 16.00 on both meshes.
The `d33=0` control gives zero generated field. The film catalog records the
metrics and study identity in `nonlinear_optics.type0_shg_d33.fdtd_validation`.

The route assumes an undepleted, optic-axis-polarized pump and uses a bulk
coefficient as a thin-film proxy. The 400–1700 nm band applies to the linear
tensor. SHG conversion efficiency in a physical film remains unverified.

#### Difference-frequency generation

The X-cut film model is adopted for **type-0 DFG at 1653.33 nm from 800 nm and
1550 nm pumps**. The validated configuration is normal incidence on a 700 nm
slab in vacuum, with both undepleted pumps polarized along the in-plane
optic axis. Drive the pump state with both coherent carriers simultaneously,
pass the combined optic-axis field to `chi2_axis_current()`, and extract the
1653.33 nm component of the generated field.

With both pumps at 0.1 GW/cm², the forward intensity is 32.188 W/cm² on the
2 nm film mesh and 32.265 W/cm² on the 4 nm mesh. On the 2 nm mesh, raising
either pump to 0.4 GW/cm² gives 128.753 W/cm². Relative differences against
the analytic slab solution with internal reflections are at most 0.0621%
on the 2 nm mesh and 0.2620% on the 4 nm mesh. The baseline mesh difference
is 0.2395%. At a 0.004 fs timestep, the maximum change between the 84–132 fs
and 132–180 fs fitting windows is 0.0158%.

The constant 25.2 pm/V coefficient is a proxy from bulk 1064-to-532 nm SHG.
Physical DFG conversion efficiency in the thin film remains unverified.
The film catalog records the conditions and study identity in
`nonlinear_optics.type0_dfg_d33.fdtd_validation`.

## Explicit critical-point candidates

`material.model()` returns the current adopted response. The catalog command above shows the LD, CP, or tensor route for each entry. Select another scalar CP candidate by name. Reading a stored CP candidate requires no SciPy:

```python
from salmonpy.optical_materials import load_material
material = load_material('au-johnson-1972')
print([fit['name'] for fit in material.cp_fits])
cp, report = material.cp_model('cp-epsilon-infinity-ge-1-im_rel')
```

This loads and checks a model; it starts no FDTD, MPI or fitting. With several
candidates, `cp_model()` without a name is ambiguous and is rejected.
For standalone fitting, epsilon>=1 candidates, supported FDTD routes and energy
limitations, read [CP material response](FDTD_MATERIALS.en.md). CP supports the
coordinate-grid FDTD states, not every LD interface or tensor/subpixel path.

Older standalone TiO₂ CP candidates may overestimate transparent-band absorption
despite low whole-band RMS. They are distinct from the adopted CL-derived CP
approximation `cl4-urbach-20261209`. Check model identity and calibration band,
transparent-band absolute Im ε errors and high-energy residual plots. There is
no automatic selection by residual alone. The adopted oxide CL approximations,
silver CP8 and silicon CP5 are listed above.

## Reference models for transparency and absorption edges

`salmonpy.band_edge.BandEdge` evaluates positive-frequency Tauc–Lorentz (`tl`) and Cody–Lorentz (`cl`) permittivity. TL has zero absorption below its gap. CL optionally joins an Urbach tail with continuous value and first derivative. The real part uses an infinite-domain Kramers–Kronig integral. Multiple CL oscillators share one edge and tail, an explicit generalization. Static limits and FDTD time stepping are not supported.

```sh
python -m salmonpy.examples.band_edge_fit --write-input band-edge.json
python -m salmonpy.examples.band_edge_fit --input band-edge.json --run --output band-edge-results
```

Fitting requires SciPy; plots require Matplotlib. Set `workers` in the input for independent fit processes. Constructor `units='ev'` converts energy parameters; frequencies passed to `permittivity(omega)` always use atomic units. `fit_band_edge` requires an explicit initial model and records weighting, bounds and termination.

For the selected TiO₂ film data over 1.5–6 eV, the logarithmically weighted CL candidate gives about 0.91% global relative RMS and 1.8×10⁻⁶ maximum absolute Im ε error below 3 eV. This approximates that dataset, not every TiO₂ phase. Inspect transparency, edge and UV residual plots before adoption. A separately validated time-domain approximation is needed for FDTD.

References: [Jellison–Modine (1996)](https://doi.org/10.1063/1.118064), [Ferlauto et al. (2002)](https://doi.org/10.1063/1.1497462).

`model.impulse_response(times, cutoff=256., panels=8192)` evaluates the causal dispersive reference kernel χ(t), with time and spectral cutoff in atomic units. Its convention is P(t) = (1/4π)∫χ(t−s)E(s)ds; the instantaneous ε∞ background is separate. Negative times give zero. Choose the spectral cutoff and panel count explicitly. Check both the returned omitted-tail absolute bound and differences under panel refinement; that bound excludes quadrature error. This is a continuous-model reference, not an FDTD material update. Extending the model to high energies does not validate it against measured data there.

### Rational approximation for FDTD

`approximate_band_edge(reference, omega, rtol=..., max_terms=..., repair_pole=..., transparent_max_energy=...)` uses SciPy AAA at explicit frequency samples and returns a `CriticalPoint` candidate for the existing FDTD solver, plus diagnostics. SciPy >= 1.15 (the optional `fit` dependencies) is required. Unstable poles are rejected without reflection or deletion. Real-response conversion, absorption correction, spectra and error evaluation run in Fortran.

`repair_pole=None` adds no absorption. An explicit positive relaxation rate in atomic units enables a nonnegative Debye correction, recording its strength and errors before/after correction. This changes the approximation: inspect the transparent-region plot. Stable poles, sampled absorption and low/high-frequency limits are checks, not an all-frequency mathematical passivity proof. A candidate failing the existing FDTD passivity checks returns `None` with diagnostics.

```sh
python -m salmonpy.examples.band_edge_rational --write-input rational.json
python -m salmonpy.examples.band_edge_rational --input rational.json --run --output rational-results
```

The sample compares independent frequency points and the time-domain kernel, then runs a small homogeneous FDTD calculation and compares direct restart with continuous execution. Kernel differences include reference-integration uncertainty. Choose using term count, added absorption and measured cost. Distinguish the original experimental fit error from the additional FDTD approximation error. Stored default materials are unchanged.

For this TiO₂ candidate, 37 terms give about 6.7×10⁻⁹ relative RMS error against CL over the band and 6.7×10⁻⁹ maximum absolute Im ε error below 3 eV. Relative errors can remain large at the lowest-loss edge; users must decide whether the absolute error is sufficient.

AAA: [Nakatsukasa et al. (2018)](https://doi.org/10.1137/16M1106122). Frequency/time approximation validation: [Prokopeva et al. (2022)](https://doi.org/10.1016/j.cpc.2022.108413).

## Adopted TiO₂ model

`tio2-siefke-2016` uses four-oscillator Cody–Lorentz with an Urbach tail. `load_material('tio2-siefke-2016').band_edge_model()` returns the frequency-domain reference and fit report; `.model()` returns its causal FDTD approximation and report. Loading does not refit or convert and does not require SciPy.

The complex relative RMS error is 0.0339% over the measured film data at approximately 1.51–5.97 eV. Maximum absolute Im ε errors at 1.5–2 eV are 4.99e-10 for the reference and 6.29e-10 for the FDTD approximation. The latter has 56 terms and includes a small passivity correction. This does not establish accuracy for other phases, anisotropy or unmeasured bands. Use coordinate-grid FDTD states accepting CP materials; tensor and subpixel support is not implied. Explicit pole counts still retrieve the recorded LD coefficients.

## Other adopted oxide models

Al₂O₃ (`al2o3-zhukovsky-2015`) and Ta₂O₅ (`ta2o5-rodriguez-2016`) use CL with Urbach tails. Reference oscillator counts are 6 and 4; FDTD term counts are 42 and 71. Complex relative RMS errors are 0.0000461% and 1.16%, respectively. SiO₂ retains its LD default. These describe the recorded films and calibrated bands, not universal bulk constants.

### HfO₂ over 1.5–10 eV

`load_material('hfo2-franta-2015').band_edge_model()` returns two CL-with-Urbach components, CL2 + CL6, combined as ε = ε₁ + ε₂ − 1. Weak and main absorption bands have separate effective edges; these fit parameters do not identify microscopic transitions or electronic band gaps. Component configurations are in `reference.config.components` and `reference.permittivity(omega)` evaluates their sum in atomic units.

`.model()` returns the adopted 79-term CP approximation `cl2-cl6-urbach-10ev-20261209`. All 659 source samples over 1.5041–9.9949 eV were fitted. Relative RMS is 0.0740%; maximum source-point |δε|/max(1,|ε|) is 0.326%. Maximum absolute Im error over 4–5.2 eV is 0.00259. Conversion adds relative RMS 0.00000264%. Maximum Im ε at 1.5–2 eV is 9.22e-9 in the reference and 2.21e-8 in its CP approximation; neither is an exact zero-loss gap. The 8 reference oscillators and 79 FDTD terms have different storage costs.

Loading uses stored coefficients and checksums, without fitting, downloading or SciPy. Use CP-compatible coordinate-grid FDTD states. The spectral conversion and passivity checks do not establish time-step/grid convergence; check these for the intended geometry. Do not extrapolate this calibration to other bands or film samples.

## Adopted silver model

`.model()` for `ag-johnson-1972` returns the adopted eight-term CP model (one Drude plus seven resonant terms, `cp8-refit-20261209`). Complex relative RMS is 2.325%; maximum measured-point |δε|/max(1,|ε|) is 26.7%. It suppresses strong between-sample oscillations but does not improve every measurement over the old LD fit. Inspect residuals in the intended band. Its background is at least one, avoiding a sub-vacuum background CFL penalty; grid and material time-step convergence remain separate checks. Use coordinate-grid FDTD states accepting CP materials.

## Choose a fit family for the material and band

The user declares the material class, intended band and whether the absorption edge lies in that band; a material name alone does not determine the model. For metals, start with Drude plus CP and compare Drude plus LD. For a gapped material with an edge in the band, compare CL plus an Urbach tail and TL; start with TL if assuming exactly zero sub-gap loss. For a transparent-only band, propose few Lorentz terms. Crystalline onsets, excitons or defect peaks may require other shapes; explicit CP alternatives remain allowed. Automated combined free-carrier and gap-edge fitting is not provided by this interface.

```python
from salmonpy.optical_fit import plan_optical_fit
plan = plan_optical_fit(material_kind="gapped", band_ev=[1.5, 6.0],
                        edge_in_band=True, tail="urbach")
print(plan["suggested_families"])  # ['cl', 'tl']: a proposal, not adoption
```

Planning loads no calculation library. `fit_optical_candidates(omega, epsilon, plan=plan, cases=cases, windows_ev=...)` dispatches explicit conditions and initial values to the four existing fit APIs. It returns measured-point and window errors, errors against a PCHIP shape reference, term counts, backgrounds, timings and warnings. Frequencies use atomic units; plan and reporting-window energies use eV. CP fit units must be 'au', LD 'atomic_gaussian'. TL/CL initial units support explicit conversion. Interpolation is not independent measured evidence. Failed trials are recorded and others continue; explicit alternatives outside the proposal are allowed with an advisory.

Export and edit JSON, then inspect both the proposal and actual cases. Plan-only output includes the material, all case conditions, Drude choices, initial values, budgets and reporting windows, with mismatch advisories. Changing plan does not rewrite cases. The initial template is for metallic silver. For other materials edit both plan and cases; use the [existing band-edge fitting example](examples/band_edge_fit.py) for explicit TL/CL initial values.

```sh
python -m salmonpy.examples.optical_fit_selection --write-input fit-selection.json
python -m salmonpy.examples.optical_fit_selection --input fit-selection.json
# Confirm conditions, comparison plots and costs with the human before execution.
python -m salmonpy.examples.optical_fit_selection --input fit-selection.json --run --output NEW_RESULTS
```

The command saves comparison JSON, coefficients, arrays, Re/Im plots, a low-energy zoom and between-sample residuals, then exits. The CLI uses bundled data; the API also accepts user measurements. Only explicit fdtd_approximation options on a TL/CL case request a causal conversion and independent-point error plots. Supply sample_range_au, samples and the approximate_band_edge arguments. FDTD is never launched. Fit termination or low RMS is not human adoption, and catalog defaults remain unchanged. Review absolute transparent-band errors, maxima, high-frequency shape, quadrature sensitivity, passivity, term counts and time steps. CP/TL/CL time steps are not automatically selected here.

### Error fields and explicit transparent-band limits

Read `windows[name].max_abs_imag_error` as the maximum absolute Im epsilon error in that reporting window. `samples` is its evaluation-point count. Empty windows use `status="no_samples"`, `samples=0` and null errors. Nonempty windows with genuinely zero error use `status="available"` and zero, rather than null.

To split whole-band diagnostics, explicitly supply `transparent_max_ev` to the API or `parameters.transparent_max_ev` in JSON, in eV. Null/omitted means no inferred transparency and no `transparent_region` / `above_transparent_region` fields. Explicit splits record counts and missing-sample status on both sides. Neither a window name nor the band endpoint supplies a transparency limit.

The separate `fdtd_approximation.transparent_max_energy` is the explicitly selected limit for causal-conversion diagnostics in atomic units. Do not confuse it with the whole-band eV input.

The initial metal template has null tail and uses the native optimizer for its LD candidate. CP still requires the optional fit dependency (SciPy). Contradictory edge/transparent declarations produce a planning advisory, allowing the user to correct them or compare explicit alternatives.

## Adopted silicon model

`load_material("si-aspnes-1983").model()` returns `cp5-refit-20261209`, a five-term CP model without a Drude term. Relative complex-epsilon RMS is 1.2555% and maximum source-point |δε|/max(1,|ε|) is 3.9156% over 1.6000–5.9012 eV. It resolves E1 and E2 while suppressing the previous LD6 oscillations between them. It does not impose an exact zero-loss gap. Use CP-compatible coordinate-grid FDTD states. The retained LD6 alternative is available explicitly with `.model(poles=6)`; the default performs no refitting.

### Adopted PECVD SiN

`load_material('sin-beliaev-2022').model()` returns the 17-term CP model, and `band_edge_model()` returns the Tauc–Lorentz reference. The source is a 100 nm PECVD film calibrated over 0.2114–1.68816 µm. A 1 µm normal-incidence slab test showed phase discrepancies below 0.014° at 1.31 and 1.55 µm and 2.60° at 250 nm at the smaller time step. The slab test could not resolve the very small conversion-induced telecom loss.

### Adopted hBN for near-infrared phase and birefringence

The hbn-grudinin-2023 model() returns the undamped crystal-frame LD tensor with one pole per independent component. Its axes are basal x, basal y, and the crystallographic c axis. The calibration covers 0.250–1.700 µm. The read-only refractive_index table uses the same axes. The 1 µm slab comparison against experimental refractive indices gave phase-difference errors of +1.210°, −0.929° and −1.427° at 0.80, 1.31 and 1.55 µm. The undamped model assumes zero absorption.

#### hBN for visible phase and birefringence design

The hbn-grudinin-2023-visible entry returns an undamped LD tensor with one pole per independent axis calibrated over 400–700 nm. It shares the experimental index tables with the near-infrared entry. The 1 µm slab phase-difference errors against the experimental-index transfer matrix were +0.64°, +0.65°, and −0.16° at 450, 532, and 633 nm. Absorption remains unverified.
