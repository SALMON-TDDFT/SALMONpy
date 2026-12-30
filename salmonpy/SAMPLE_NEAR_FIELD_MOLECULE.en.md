# Representative sample: driving molecular TDDFT with a nanostructure near field

[日本語](SAMPLE_NEAR_FIELD_MOLECULE.md)

This page walks through existing capabilities as one complete calculation. It does not describe a new feature. The authoritative description of every input field and stage is [Prepare and run in FDTD_MATERIALS.en.md](FDTD_MATERIALS.en.md#molecular-feedback-mpi8).

## 1. What the sample shows

A C₂H₂ molecule sits near the apex of a Drude-metal ellipsoid (the tip). A pulse incident along z propagates in 3D FDTD. The tip's near field (spatially varying E/H) drives the molecular TDDFT. The change of the molecular dipole is returned to FDTD as a current. One workflow produces:

- the field without the molecule (`illuminate`)
- the total field with the molecule and the molecule's own vacuum self-field reference (`feedback`)
- the return field the molecule induces in the structure, and the molecule-originated radiation (`radiate`)
- molecular dipole, electron number, density change, and the corresponding movies and figures (`render`)

FDTD uses a nonuniform local grid that is fine only around the tip and the molecule.

## 2. Input files

All files are in `tools/demo_assets/` of the source distribution. Copy them before editing. No Python edits are needed.

| File | Role | Main values in this sample |
|---|---|---|
| `molecular-feedback-drude.json` | Main input (grid, time, source, parallel layout, observations) | See "Conditions" below |
| `molecular-materials-drude.json` | Material (Lorentz–Drude) | ωp = 0.3, resonance 0, damping 0.01 (atomic units) |
| `molecular-geometry-tip.json` | Structure | Ellipsoid, size 192×128×128 bohr, centre x = −96 bohr (apex at x = 0) |
| `molecular-c2h2.json` | Molecule position, atoms and existing GS name | Centre (48.37, 0.59, 0.41) bohr, C₂H₂ along z |
| `molecular-render.json` | Rendering (colour range, fps, view) | Does not affect numerical data |
| `molecular-runtime.example.json` | Runtime (libraries, build record, existing GS) | Copy to `runtime.json` and fill in local paths |

The 800 nm example with measured gold optical constants uses `molecular-feedback-gold-800nm.json` and `molecular-materials-gold.json`. The procedure is the same, but the full pulse needs 21000 electronic steps and costs much more.

Units are atomic units (length bohr, time a.u. ≈ 0.02419 fs, electric field a.u.).

Run commands using `tools/` from an extracted source distribution (sdist) matching the installed wheel. The wheel installation alone has no top-level `tools/` directory; obtain the matching source distribution from the distributor.

Copy the input set into a new directory:

```sh
mkdir MY_INPUT
cp tools/demo_assets/molecular-*.json MY_INPUT/
cp MY_INPUT/molecular-runtime.example.json MY_INPUT/runtime.json
```

Replace every required `PATH_TO_...` with a real path. The MPI route uses `field_library`, `molecular_build`, `analysis_record` and `bundle`; it does not use `serial_worker` or `serial_validation`. Edit time and parallel settings in the main input before `prepare`.

### If the analysis-library record is unavailable

Reuse a supplied analysis library and record when available. Otherwise, on macOS/Linux with a C compiler `cc`, explicitly build the bundled `observables.c` as follows. Use a new directory; audit/compiler errors stop the sequence. No MPI or electronic calculation is started.

```sh
set -e
mkdir NEW_ANALYSIS_DIRECTORY
python tools/check_forbidden_eigensolvers.py --source-root tools/demo_assets
cc -O3 -fPIC -c tools/demo_assets/observables.c -o NEW_ANALYSIS_DIRECTORY/observables.o
python tools/check_forbidden_eigensolvers.py --object-tree NEW_ANALYSIS_DIRECTORY
cc -shared NEW_ANALYSIS_DIRECTORY/observables.o -lm -o NEW_ANALYSIS_DIRECTORY/libdemo.so
python - NEW_ANALYSIS_DIRECTORY/libdemo.so NEW_ANALYSIS_DIRECTORY/analysis.json <<'PYCODE'
import hashlib
import json
import sys
from pathlib import Path
library = Path(sys.argv[1]).resolve(strict=True)
with Path(sys.argv[2]).open("x", encoding="utf-8") as stream:
    json.dump({"library": str(library), "sha256": hashlib.sha256(library.read_bytes()).hexdigest()}, stream, indent=2)
PYCODE
```

Set `analysis_record` in `runtime.json` to the absolute path of the generated `analysis.json`. Analysis checks the recorded library SHA before use.

## 3. Procedure

Run `incident` after preparation. It keeps the source and removes all matter. `incident/E.npy` stores probe E in atomic units from t=0 at the electronic sampling interval. Use `incident/record.json` → `peak_au` for the incident peak along the polarization. Check pulse coverage and sampling convergence. For a driven source with nonperiodic transverse faces, feedback requires a matching trace and input digest. With periodic sides this stage is optional for unnormalized output only.

```sh
python tools/demo_local_molecular_feedback_mpi.py prepare NEW_DEMO_DIRECTORY \
  --input MY_INPUT/molecular-feedback-drude.json --runtime MY_INPUT/runtime.json
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py incident NEW_DEMO_DIRECTORY --runtime MY_INPUT/runtime.json
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py illuminate NEW_DEMO_DIRECTORY --runtime MY_INPUT/runtime.json
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py feedback   NEW_DEMO_DIRECTORY --runtime MY_INPUT/runtime.json
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py radiate    NEW_DEMO_DIRECTORY --runtime MY_INPUT/runtime.json
python tools/demo_local_molecular_feedback_mpi.py render NEW_DEMO_DIRECTORY --runtime MY_INPUT/runtime.json \
  --render-input MY_INPUT/molecular-render.json
```

- First set `time.electron_steps` to about 20 and check the connection in a new output directory. A short run ends before the pulse arrives, so do not use it to judge response amplitudes.
- `prepare` only prepares inputs and the grid; it neither propagates nor starts MPI.
- The number of launched ranks is the FDTD decomposition (product of `parallel.field_grid`, 3×2×1 = 6 here) plus the molecular decomposition (product of `parallel.molecular_decomposition`, 2 here).
- Requirements: the FDTD library and its SHA256, the molecular MPI library build record, an existing C₂H₂ GS, and mpi4py using the same MPI. Rendering uses matplotlib and FFmpeg. No SCF, build or download is started implicitly.

## 4. Conditions (`molecular-feedback-drude.json`)

| Item | Value |
|---|---|
| FDTD grid | [−384, 384]³ bohr, 103×95×95 cells (nonuniform) |
| Fine region | x ∈ [−32, 80], y, z ∈ [−40, 40] bohr at 3 bohr; up to 12 bohr outside, neighbouring-cell ratio ≤ 1.15 |
| Boundaries | PML on all six faces, 128 bohr thick |
| Time steps | Light 0.01 a.u. (vacuum CFL bound 0.0126 a.u.), electrons 0.04 a.u. (four optical updates per electronic update) |
| Length | 3000 electronic steps (120 a.u. ≈ 2.9 fs); 12004 optical steps |
| Source | Plane at z = −240 bohr, x polarized, amplitude 1×10⁻⁴ a.u., ω = 0.1 a.u. (2.72 eV), duration 60 a.u. |
| Molecule | C₂H₂, PZ, fixed ions, 10 electrons / 6 states, existing GS reused (no new SCF) |
| Field exchange around the molecule | 9×9×9 points, 4 bohr spacing |
| Coupling | Explicit sequential. Predict the field quadratically from past values, advance electrons once, then advance light four times with the resulting current. No iteration within an interval |
| Returned source | Molecular charge dipole (electric-dipole approximation). The molecule's direct vacuum self-field is subtracted |

## 5. Outputs and figures

| Output | Contents |
|---|---|
| `incident/` | Driven vacuum trace and peak at the probe |
| `illuminate/` | Field without the molecule (plane and E/H at the molecule) |
| `combined/` | Total field with the molecule and the self-vacuum reference |
| `molecule/` | Dipole, electron number, density change n(t)−n(0), return-field history |
| `radiate/` | Molecule-originated field |
| `movies/` | Movies (field plane, molecule-originated field, intensity change, structure return field, density change) and the polarization figure |

|E|² in the figures is the instantaneous squared field, not a time-averaged Poynting flux. `|E_with−E_without|²` and the signed, interference-containing `|E_with|²−|E_without|²` are different quantities.

Rendering rereads `--render-input`, so changing color limits or fps does not require rerunning the physics. Existing `movies/` is not overwritten: change `output_name` in the rendering JSON to an unused directory name. Static `polarization.png` and `overview.png` are also saved.

With `radiation_control="difference"`, radiation is the molecule-present minus molecule-free field. This does not perform the independent-radiation superposition check. Treat rendering success separately from calculation success.

## 6. Cost (measured)

Measured on the following machine (Apple M5 Pro, 18 cores, 64 GB, one thread per rank).

| Stage | Parallel layout | Length | Elapsed |
|---|---|---|---|
| `illuminate` | FDTD 6 ranks | 12004 optical steps | about 1200 s |
| `feedback` (earlier separate-process tool) | FDTD 6 ranks + two separate molecular processes (with return field, and a comparison without it) | 3000 electronic steps | about 2730 s |
| `feedback` (the 8-rank layout on this page) | FDTD 6 ranks + molecule 2 ranks | 80 electronic steps | about 87 s (2026-12-07), about 101 s (2026-11-30) |

The 3000-step row was recorded with the separate-process tool as of 2026-11-30. It also ran a comparison molecule without the return field, so its layout differs from the 8-rank layout on this page. The full 3000 steps have not been timed with the 8-rank layout. Do not scale the 80-step value linearly (the molecular cost can change after the pulse arrives).

`combined/plane.npz` is about 90 MB and `molecule/density-change.npz` about 45 MB.

A short run with the same example sampled the concurrent sum of launcher/descendant RSS about every 0.1 s. The local grid was 103×95×95, one thread per rank, field updates in performance mode.

| Stage | MPI ranks | Length | Elapsed | Maximum sampled concurrent RSS sum |
|---|---:|---|---:|---:|
| Illumination | 2 | 324 optical | 65.5 s | 2.69 GiB |
| Independent radiation | 2 | 324 optical | 65.7 s | 2.71 GiB |
| FDTD + molecular TDDFT with return field | 8 | 80 electronic / 324 optical | 121.0 s | 4.09 GiB |

RSS counts shared pages more than once and is not physical RAM consumption. Sampling may miss short peaks. This is a simultaneous sum, not a sum of separate rank peaks. Restore-candidate construction and full-pulse peaks are outside this measurement. Use [MEMORY.en.md](MEMORY.en.md) for projections and confirm them with a short run of the actual setup.

### Save/restore memory

For the same eight-rank, 80-electronic-update setup, saving at 40 took 51.0 s with a 4.44 GiB sampled concurrent RSS peak. Ordinary restoration from 40 through 80 took 58.4 s with a 5.26 GiB peak. Shared pages are counted more than once.

Restoration proceeds through total FDTD, self-vacuum-reference FDTD, then a fresh molecular group. A separate validation held each interval for two seconds:

| Held interval | Maximum sampled concurrent RSS sum |
|---|---:|
| Total FDTD candidate | 4.96 GiB |
| Self-vacuum-reference FDTD candidate | 4.99 GiB |
| Molecule after loading, before releasing internal saved state | 5.23 GiB |

Do not add peaks from separate intervals or include the artificial waits in ordinary performance figures. Both restores matched the uninterrupted 80-update reference bit for bit in all 25 arrays. This demo restores the three states sequentially; it does not atomically replace three live states together.

## 7. Verified (software agreement)

The items below are software agreement, not physical convergence.

- **8-rank layout versus reference**: the first 80 electronic steps with FDTD 6 + molecule 2 ranks were compared with the single-molecular-rank reference. Maximum differences: dipole 7.6×10⁻¹⁵, electron number 5.3×10⁻¹⁵, electric field 3.8×10⁻¹⁶ (atomic units). No child processes were used.
- **Rerun from external JSON**: re-prepared from the packaged 800 nm gold JSON in `tools/demo_assets/` and run for 20 electronic steps on 8 ranks. All arrays matched the earlier result (difference 0).
- **Preparation of the 800 nm gold input**: for the full-pulse input (21000 steps), source, grid coordinates, materials, shape and PML matched the earlier preparation. No propagation was run.
- **Electron number**: 10 → 9.99999997 over 3000 steps (change 3.4×10⁻⁸).
- **With and without return field**: the maximum dipole difference is 9.2×10⁻⁸ a.u. The maximum structure return field (difference from the molecule-free field) is 9.5×10⁻⁹ a.u. The field-prediction error is the difference between the extrapolated prediction and the actual value after the optical update, for the whole field driving the molecule (illumination near field plus return field, maximum 1.3×10⁻⁴ a.u.). Its maximum is 2.5×10⁻⁹ a.u. (about 2×10⁻⁵ of the drive maximum). Although small in relative terms, it is about a quarter of the return field, so compare different time steps before discussing the return-field effect quantitatively.
- The existing GS files were not modified and no new GS was computed.

## 8. Save and restart

The `feedback` stage can be saved part way and continued in a separate MPI job. See [FDTD_MATERIALS.en.md](FDTD_MATERIALS.en.md#molecular-feedback-mpi8) for usage.

```sh
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py feedback NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json --stop-after 40 --checkpoint NEW_CHECKPOINT
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py feedback NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json --resume NEW_CHECKPOINT
```

The checkpoint holds both FDTD groups (with the molecule and the self-vacuum reference; E/H, LD, PML, current), the molecular state, the recent history used for field prediction and the accumulated observations. Resuming does not recompute earlier steps.

**Verified**: the sample conditions shortened to 80 electronic steps, FDTD 6 + molecule 2 ranks. Saving at step 40 and resuming in a separate MPI job reproduced the uninterrupted run bit for bit in all 25 arrays (total and self-vacuum field planes, dipole, electron number, density change, return-field and prediction-error histories). The existing GS files were unchanged.

The checkpoint is about 2.1 GB for these conditions. `illuminate` and independent `radiate` propagation also support direct save/restart. A tested change of layout is described below.

### Save and restart illumination or independent radiation

Use the same `--stop-after N --checkpoint NEW_DIRECTORY` and `--resume CHECKPOINT` options. For `illuminate` and `radiate`, **N is the optical step number**; for `feedback`, N is the electronic step number. Prepare two output directories from identical input. Run the first to optical step 13 and resume the other at step 14. The stage output subdirectory must not already exist.

```sh
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py illuminate PREPARED_A \
  --runtime MY_INPUT/runtime.json --stop-after 13 --checkpoint NEW_LIGHT_CHECKPOINT
mpiexec -n 8 python tools/demo_local_molecular_feedback_mpi.py illuminate PREPARED_B \
  --runtime MY_INPUT/runtime.json --resume NEW_LIGHT_CHECKPOINT
```

The checkpoint contains E/H, LD, PML, source progress and accumulated plane/molecular-region samples. Keep the same input and calculation library. Radiation also requires the identical `molecule/observations.npz`, checked by SHA. The current for the restored interval is set from that trajectory without replaying optical or electronic steps. Final arrays include observations collected before saving.

`radiation_control="difference"` only subtracts molecule-free from molecule-present fields; it has no time evolution and does not accept these checkpoint options. Only the independent radiation setting supports `radiate` checkpoints. `record.json` records the restored optical step and the number of updates executed in this segment.


Illumination and independent radiation were checked with two FDTD ranks: save at optical step 13, restore in separate processes, and continue through step 324. All 28 arrays in three archives matched uninterrupted runs bit for bit, including restart within an electronic interval. This is software agreement for that setup, not physical convergence or arbitrary-layout evidence.


The sdist-built, installed wheel also passed the illumination/independent-radiation restart check with two ranks. All 28 arrays matched uninterrupted runs bit for bit; restoration at optical step 13 executed only the remaining 311 updates.

### Resume with a different MPI decomposition

Keep the prepared physical input unchanged. The feedback-only options `--field-grid PX PY PZ` and `--molecular-grid PK POB PX PY PZ` override execution ownership; omitted options retain the prepared layout. Molecular PK is 1. Launch the sum of the two layout products. The actual layout is recorded in `feedback-parallel.json`.

```sh
mpiexec -n 3 python tools/demo_local_molecular_feedback_mpi.py feedback NEW_DEMO_DIRECTORY \
  --runtime MY_INPUT/runtime.json --resume NEW_CHECKPOINT \
  --field-grid 1 2 1 --molecular-grid 1 1 1 1 1
```

Verified in the 80-update connection example: restore the 40-update checkpoint made with six field and two molecular ranks into two field and one molecular rank; compute only the remaining 40 updates. All 25 output arrays matched a continuous 80-update run using the same three-rank layout at rtol2e-10/atol2e-12. MPI reduction order may change trailing digits, so this is not a bitwise-equality claim. This does not change structure, material, source, time steps or libraries, and does not certify arbitrary decompositions, XC choices or physical accuracy.

The sdist-built, installed wheel was also checked for this 8-to-3-rank restart; all 25 arrays matched within the tolerances above.

## 9. Scope and what the user must check

- The returned source is the electric-dipole approximation. The current distribution inside the molecule and higher-multipole or magnetic-dipole radiation are not returned.
- The molecule's direct vacuum self-field is subtracted, so vacuum radiation reaction and spontaneous emission are not included.
- The molecule uses fixed ions and PZ, and is assumed to sit in vacuum.
- Grid, time and box convergence have not been checked. Before drawing physical conclusions, vary at least the following and compare the molecular E/H, polarization, electron number and J·E work:
  - electronic and optical time steps
  - fine-grid spacing and extent
  - distance to the absorbing boundaries
  - number and spacing of field-exchange points around the molecule
- Smooth movies are not evidence of convergence. Whether to accept the result is the user's decision.
