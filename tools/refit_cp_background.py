"""Explicitly refit optical CP candidates with a background lower bound and compare FDTD cost.

Writes a new directory, leaving existing catalog candidates and defaults unchanged.
Uses bundled measured data and each original candidate's fit band/pole count.
This is a manual numerical experiment, never a submission or import side effect.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from salmonpy.critical_point_fit import fit_critical_point
from salmonpy.optical_materials import load_material

MATERIALS = ('au-johnson-1972', 'cu-johnson-1972', 'ag-johnson-1972',
             'si-aspnes-1983', 'tio2-siefke-2016')


def parameters(model):
    return asdict(model.config)


def metrics(model, omega, measured):
    fitted = model.permittivity(omega)
    return {
        'relative_rms': float(np.linalg.norm(fitted - measured) / np.linalg.norm(measured)),
        'max_weighted_error': float(np.max(np.abs(fitted - measured) / np.maximum(1., np.abs(measured)))),
        'max_imag_absolute_error': float(np.max(np.abs(fitted.imag - measured.imag))),
    }


def benchmark(model, duration):
    from validate_cp_fdtd import accepted_dt, slab_grid, slab_calculation
    _, vacuum_dt, _ = slab_grid(2.)
    limit = accepted_dt(model.config, vacuum_dt)
    steps = max(2, math.ceil(duration / (.95 * limit)))
    dt = duration / steps
    # Same smooth source, physical duration and grid for both models.
    # Source samples are data preparation; field/material updates execute in Fortran.
    t = (np.arange(steps) + .5) * dt
    source = 1e-5 * np.sin(.1 * t) * np.sin(np.pi * t / duration)**2
    start = time.perf_counter()
    state = slab_calculation(model, 2., dt, source).new_state()
    init = time.perf_counter() - start
    with state:
        begin = time.perf_counter()
        for _ in range(steps):
            state.step()
        elapsed = time.perf_counter() - begin
        peak = float(np.max(np.abs(state.fields_split)))
    return {'duration_au': duration, 'dx_nm': 2., 'dt_au': dt, 'steps': steps,
            'initialization_seconds': init, 'stepping_seconds': elapsed,
            'finite_fields': bool(np.isfinite(peak)), 'peak_split_field': peak}


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--materials', nargs='+', choices=MATERIALS, default=MATERIALS)
    parser.add_argument('--starts', type=int, default=3)
    parser.add_argument('--max-iterations', type=int, default=600)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--weighting', choices=('abs', 'im_rel', 'nk'), default='im_rel')
    parser.add_argument('--duration', type=float, default=100.)
    parser.add_argument('--minimum-epsilon-infinity', type=float, default=1.)
    args = parser.parse_args()
    if args.duration <= 0 or not math.isfinite(args.duration):
        parser.error('duration must be finite and positive')
    args.directory.mkdir(parents=True, exist_ok=False)
    records = []
    for key in args.materials:
        data = load_material(key)
        original, original_record = data.cp_model(data.cp_fits[0]['name'])
        lo, hi = original.config.valid_frequency_range
        keep = (data.omega >= lo - 1e-12) & (data.omega <= hi + 1e-12)
        w, eps = data.omega[keep], data.epsilon[keep]
        drude = any(t.resonance == 0 for t in original.config.terms)
        signed = any(t.a < 0 for t in original.config.terms)
        phases = [t.b * t.resonance**2 / (t.a * t.damping)
                  for t in original.config.terms if t.resonance and t.a * t.damping]
        phase_bounds = (min([-2., *phases]), max([4., *phases]))
        before = time.perf_counter()
        fitted, fit = fit_critical_point(
            w, eps, terms=len(original.config.terms) - int(drude), drude=drude,
            units='au', weighting=args.weighting, initial=original, starts=args.starts,
            seed=args.seed, max_iterations=args.max_iterations,
            minimum_epsilon_infinity=args.minimum_epsilon_infinity,
            signed_amplitudes=signed, phase_bounds=phase_bounds,
        )
        fit_seconds = time.perf_counter() - before
        row = {'material': key, 'source_sha256': hashlib.sha256(data.source_path.read_bytes()).hexdigest(),
               'source_metadata': data.metadata, 'original_candidate': original_record['name'],
               'original': {'parameters': parameters(original), 'metrics': metrics(original, w, eps)},
               'refitted': {'parameters': parameters(fitted), 'metrics': metrics(fitted, w, eps),
                            'fit_report': asdict(fit), 'fit_seconds': fit_seconds},
               'settings': {'minimum_epsilon_infinity': args.minimum_epsilon_infinity,
                            'starts': args.starts, 'seed': args.seed,
                            'max_iterations': args.max_iterations, 'weighting': args.weighting,
                            'signed_amplitudes': signed, 'phase_bounds': list(phase_bounds),
                            'sample_count': int(w.size)}}
        # Timings are single-run observations, not universal speedup estimates.
        row['original']['benchmark'] = benchmark(original, args.duration)
        row['refitted']['benchmark'] = benchmark(fitted, args.duration)
        np.savez(args.directory / (key + '.npz'), omega=w, measured=eps,
                 original=original.permittivity(w), refitted=fitted.permittivity(w))
        (args.directory / (key + '.json')).write_text(json.dumps(row, indent=2, allow_nan=False), encoding='utf-8')
        records.append(row)
        print(key, 'RMS', row['original']['metrics']['relative_rms'], '->',
              row['refitted']['metrics']['relative_rms'], 'steps',
              row['original']['benchmark']['steps'], '->', row['refitted']['benchmark']['steps'], flush=True)
    (args.directory / 'comparison.json').write_text(json.dumps(records, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
