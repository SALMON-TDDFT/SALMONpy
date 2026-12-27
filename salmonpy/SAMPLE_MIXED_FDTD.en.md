# Representative sample: 3D FDTD with LD regions, SBE and TDDFT

## 1. What the sample shows

One field rank updates local LD regions, one rank owns an SBE point, and two ranks form an internal TDDFT group: four ranks total. This is a small connection example, not TDDFT at every field cell.

## 2. Input files

Supply an existing field/TDDFT library build record as `BUILD_JSON`, a compatible serial reference program as `SERIAL_RUNTIME`, and a periodic Si/PZ saved-GS bundle with RT input as `GS_BUNDLE`. Reuse a saved GS; do not run with unresolved placeholder paths. `--layers` and `--tddft-materials` accept placement and material-input JSON. See [coupling](COUPLED.en.md) for preparation and formats.

LD/SBE coefficients, source, shapes, grid spacing and boundaries are configurable through JSON. Export an input without starting MPI or a calculation:

```sh
python -m salmonpy.examples.mpi_mixed_native --write-input NEW_CONDITIONS.json
```

Edit it and add `--input NEW_CONDITIONS.json` to the calculation command. `parameters.field` contains LD materials, shapes and source; `parameters.sbe` contains eigenvalues and matrix elements, with real and imaginary parts in separate arrays. Shape material numbers refer to the order in `ld_materials`, starting at 1. Material names are user-defined. `--layers` selects named material ordering/thickness; `--tddft-materials` selects saved GS inputs and electronic decompositions. Numerical quantities use atomic units.

`parameters.cli` supplies defaults for steps, timestep and grid counts; explicit command arguments take precedence. This sample requires even grid counts of at least 40 per axis. The supplied JSON and major effective controls are recorded in `conditions.json`. Do not combine restart states from different calculation conditions.

## 3. Procedure

Apply the existing input audits, then explicitly run on a compute node. This command executes calculations; it is not preparation-only. Replace `NEW_OUTPUT` with a new directory.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native BUILD_JSON SERIAL_RUNTIME GS_BUNDLE NEW_OUTPUT --steps 128 --dt .003
```


Both the shared library in `BUILD_JSON` and the executable `SERIAL_RUNTIME` are used; the latter runs the independent comparison after propagation. The saved GS is reused without new SCF. General file audits do not establish GS/MPI/runtime compatibility.

## 4. Conditions

The recorded connection test uses a40³ field grid, spacing2 atomic units,128 updates and dt0.003 atomic units, with small Drude/Lorentz regions and separate SBE/Si TDDFT points. The recorded Si GS uses PZ, a16³ electronic grid and 2×2×2 k sampling. These are software-test conditions, not recommended physical accuracy. Each rank uses one thread.

## 5. Outputs and figures

Check `result.json` for `status="passed"`. The completed `response.npz` contains `point_ids`, `A_over_c`, `E`, charge-current density `j`, and independent reference `serial_replay`. Response arrays are ordered (update, material point, xyz component).

Save the following as `plot_mixed.py` and use a Python environment with matplotlib. It only reads saved arrays; it does not start MPI, GS or a solver.

```sh
MPLBACKEND=Agg python plot_mixed.py COMPLETED_OUTPUT NEW_FIGURE_DIRECTORY
```

```python
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

run = Path(sys.argv[1])
output = Path(sys.argv[2])
record = json.loads((run / "result.json").read_text(encoding="utf-8"))
if record.get("status") != "passed":
    raise ValueError("Use a completed run with result.json status=passed")
with np.load(run / "response.npz", allow_pickle=False) as saved:
    point_ids = saved["point_ids"].copy()
    data = [saved[name].copy() for name in ("A_over_c", "E", "j")]
    reference = saved["serial_replay"].copy()
output.mkdir(exist_ok=False)
steps = range(1, len(data[0]) + 1)
fig, axes = plt.subplots(len(point_ids), 3, squeeze=False, figsize=(12, 3 * len(point_ids)), layout="constrained")
for row, point in enumerate(point_ids):
    for column, (values, label) in enumerate(zip(data, ("A/c", "E", "charge current j"))):
        ax = axes[row, column]
        for component, name in enumerate("xyz"):
            line = ax.plot(steps, values[:, row, component], label=name)[0]
            if column == 2:
                ax.plot(steps, reference[:, row, component], "--", color=line.get_color(), alpha=0.6, label=name + " reference")
        ax.set(title=f"point {point}: {label}", xlabel="Accepted step number", ylabel="Atomic units")
        ax.grid(alpha=0.2)
        ax.legend(fontsize="small")
fig.savefig(output / "fields-and-current.png", dpi=160)
plt.close(fig)
```

The horizontal axis is the accepted update number. A/c and the new current are electronic endpoints, while E is the corresponding FDTD endpoint; their physical timestamps differ by half a step. Consult [coupling clocks](COUPLED.en.md) before plotting against physical time. Agreement verifies the connection, not convergence of spectra or material properties.

## 6. Cost (measured)

Short measurements on an Apple M5 Pro Mac with 64 GiB, four MPI ranks and one thread per rank: 40³ field, 16³ electronic grid, dt=0.003. These are connection-test settings, not recommended material precision.

| Job | Elapsed | Maximum sampled concurrent RSS sum |
|---|---:|---:|
| Continuous 128 updates | 13.2 s | 0.65 GiB |
| Save after 64 updates | 3.7 s | 0.56 GiB |
| Restore at 64, continue to 128 | 10.4 s | 0.71 GiB |

Completed runs include independent response comparison and its worker. RSS is the simultaneous sum for the launcher and descendants; shared pages are counted more than once. It is not physical RAM use, and a 0.02 s polling delay produced observed gaps up to 0.063 s and may miss short peaks.

A separate measurement held all prepared restore candidates for two seconds before publication. Its 53 samples reached 0.55 GiB in that interval, distinct from the whole-job peak. Do not include the artificial wait in normal performance figures or extrapolate a single small run to other setups. Both normal and held-candidate restores produced bit-identical outputs to continuous execution.

## 7. Verified (software agreement)

For 128 updates, maximum differences between one/two internal electronic ranks were at most 1.20e-20 for A/c,4.34e-19 for E and 7.66e-19 for charge-current density, in atomic units. SBE replay matched an independent serial state exactly; TDDFT matched a serial reference within tolerance. Removing LD changed the fields and electronic currents. These observations verify the connection, not material convergence or large-scale performance.

## 8. Save and restart

Add `--direct-save-at 64` to stop and save internal states. Resume into a new output directory using `--direct-resume SAVED_OUTPUT/direct-checkpoint`, retaining 128 total updates and matching inputs, compatible library and MPI layout. Add `--compare CONTINUOUS_OUTPUT` to compare saved histories. Inspect `restored_step` and `native_steps_this_job` in `result.json`.

The separate `--save-at`/`--resume` route replays elapsed steps; do not use it for restart without recomputation. Consult the direct-checkpoint section of [coupling](COUPLED.en.md) for current formats, XC support and failure guarantees.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native \
  BUILD_JSON SERIAL_RUNTIME GS_BUNDLE CONTINUOUS_OUTPUT --steps 128 --dt .003
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native \
  BUILD_JSON SERIAL_RUNTIME GS_BUNDLE SAVED_OUTPUT --steps 128 --dt .003 --direct-save-at 64
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native \
  BUILD_JSON SERIAL_RUNTIME GS_BUNDLE RESTORED_OUTPUT --steps 128 --dt .003 \
  --direct-resume SAVED_OUTPUT/direct-checkpoint --compare CONTINUOUS_OUTPUT
```

## 9. Scope and what the user must check

Use TDDFT at selected points in 3D FDTD. Many TDDFT points can require substantial computation and memory; account for this in resource estimates. Choose dimension and response model from the physics and purpose. Check electronic grid/k sampling, electronic and optical time steps, boundaries and convergence of the requested observable separately. Conservation diagnostics and comparison figures support the user's physical assessment.
