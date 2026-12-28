# Validate a single film in vacuum

[日本語](README.md) · [Installation](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a12/salmonpy/WHEEL.en.md)

A normally incident plane wave illuminates a laterally infinite isotropic film. The single Lorentz–Drude pole is synthetic. It does not represent measured optical constants.

## 1. Compare identical inputs

Install the a12 CPython 3.12 wheel and follow the guide through `prepare`. No Si calculation is needed. From the source root substitute the actual prepared runtime path and use fresh output directories.

```sh
python -m pip install matplotlib pillow
python -I tutorials/thin-film/film.py intro/runtime tutorials/thin-film/film.json trial
python -I tutorials/thin-film/film.py intro/runtime tutorials/thin-film/film.json timing --benchmark
```

The first command installs rendering dependencies. Each mode runs five vacuum/film pairs with one rank, one thread and a 600 s timeout per run. Benchmark mode uses two probes throughout and skips rendering. In comparison.json, film_s and vacuum_s include process startup and I/O in seconds. Repeat timings on the same hardware with fixed inputs and probe counts.

## 2. Substitute your film

Copy film.json and change one parameter at a time.

|Parameter|Default|Example|
|---|---:|---:|
|thickness_nm|120|160|
|material (key in models)|demo|weak|
|wavelength_nm in vacuum|600|700|
|pulse_fs, full duration of the cos² A/c envelope, not FWHM|8|10|

Add a model with positive plasma_eV, resonance_eV and damping_eV. Oscillator strength and high-frequency relative permittivity are unity. Multiple poles, free carriers, anisotropy and oblique incidence require extensions. Verify your fit across the entire band.

## 3. Interpret the output

The domain extends to ±1200 nm with x PML and transverse 4×4 periodic cells. Film center 0, source −900 nm, +x propagation, z polarization, amplitude parameter 0.0001 a.u. Sample near ±400 nm every fourth step. Each spacing must divide the half-thickness and key positions. Respect the 3D vacuum CFL bound. Extend the default 36 fs window to check sensitivity to slow decay and multiple reflections after changing materials.

Subtract vacuum Ez from the upstream film trace before Fourier transformation. Divide by the complex vacuum spectrum at that port and square the magnitude for R. Use the downstream ratio without subtraction for T. A=1−R−T measures a deficit, not independent absorption. Keep wavelengths where both vacuum amplitudes exceed or equal 10% of their respective in-band maxima for all runs. Weak signals, finite windows and boundary echoes can affect results. Negative values are retained.

- spectra.png and spectrum-*.csv compare against a transfer matrix evaluated independently using the continuous LD dielectric function. The upper panel uses the finest case. The lower panel gives the largest absolute discrepancy among R, T and A per wavelength.
- fields.png and fields.gif show Ez and Hy along x at 5 nm spacing in the solver and 0.008 fs timestep. Shading marks the film. Native sample timestamps do not establish instantaneous energy flux.
- In comparison.json, change measures the largest difference from the preceding case. Cases 0–2 refine 20→10→5 nm at 0.008 fs. Cases 2–4 refine 0.008→0.004→0.002 fs at 5 nm. Keep input.json, version.json, NPZ arrays and run directories.

At 600 nm on Apple Silicon the finest default result was R/T/A=0.169724/0.734478/0.095798 versus 0.169511/0.734767/0.095722 from the matrix. The maximum absolute difference over 420–780 nm was below 0.002025. Time refinement alone leaves spatial and other errors. These are regression values for this input.

## 4. Replay a recorded run

Place only the original run-input.json in received. Obtain the whole-file SHA256 independently from the author. Install the matching wheel and verified runtime, then run:

```sh
python -I -m salmonpy.tutorials.thin_film.replay received intro/runtime recovered.json --sha256 TRUSTED_SHA256
python -I -m salmonpy.tutorials.thin_film.film intro/runtime recovered.json repeated
```

The first command only checks and creates a new input. If it prints benchmark=true, append --benchmark to the second command. By default the driver, SALMONpy, Python, NumPy and executable must match. For cross-platform reproduction append --portable to the first command to allow different registered executables and Python/NumPy versions. The original record stays unchanged. Compare input_sha256 independent of JSON formatting, sample times and E/H, and wavelengths and R/T/A in each spectrum CSV. Bit identity across environments is not guaranteed.
