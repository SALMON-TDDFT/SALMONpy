"""Explicit rational approximation of a causal band-edge reference; JSON controls all trials."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from ._inputs import example_args


def _fdtd(candidate, cfg, output):
    import numpy as np
    from salmonpy.fdtd import FDTD, FDTDState, Boundaries, CurrentSource
    from salmonpy.geometry import Geometry, Grid
    shape = cfg['cells']
    grid = Grid.from_local_plan({
        'schema': 'salmonpy.local-grid-plan/1',
        'coordinates': [(np.arange(n + 1) * cfg['spacing_au']).tolist() for n in shape],
    })
    dims = tuple(reversed(shape))
    profile = np.zeros((3, *dims))
    profile[cfg['current_axis']] = 1.
    samples = np.zeros(cfg['steps'])
    samples[0] = cfg['current_amplitude']
    calculation = FDTD(Geometry(grid), materials=(candidate,), dt=cfg['dt_au'], steps=cfg['steps'],
                       boundaries=Boundaries(('periodic',) * 6),
                       source=CurrentSource(profile, samples),
                       material_ids=np.ones((3, *dims), dtype=np.int64),
                       pml_thickness=((0., 0.),) * 3, observations=((0., 0., 0.),))
    started = time.perf_counter()
    with calculation.new_state() as state:
        for _ in range(cfg['checkpoint_step']):
            state.step()
        state.save_checkpoint(output / 'midpoint')
        for _ in range(cfg['checkpoint_step'], cfg['steps']):
            state.step()
        state.save_checkpoint(output / 'continuous')
    continuous_seconds = time.perf_counter() - started
    started = time.perf_counter()
    with FDTDState.from_checkpoint(output / 'midpoint') as state:
        restored_step = state.step_number
        for _ in range(restored_step, cfg['steps']):
            state.step()
        state.save_checkpoint(output / 'resumed')
    def digest(name):
        return hashlib.sha256((output / name / 'state.bin').read_bytes()).hexdigest()
    metadata = json.loads((output / 'midpoint' / 'checkpoint.json').read_text(encoding='utf-8'))
    return {
        'continuous_seconds_including_checkpoints': continuous_seconds,
        'resume_seconds_including_checkpoint': time.perf_counter() - started,
        'restored_step': restored_step,
        'replayed_steps': metadata['replayed_steps'],
        'state_payload_bitwise_equal': digest('continuous') == digest('resumed'),
        'continuous_payload_sha256': digest('continuous'),
        'resumed_payload_sha256': digest('resumed'),
    }


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args, cfg = example_args(parser, 'band_edge_rational')
    if not args.run or args.output is None:
        parser.error('explicit --run --output NEW_DIRECTORY required')
    if args.output.exists():
        parser.error('output directory already exists')
    if cfg['fdtd']['enabled']:
        steps = cfg['fdtd']['steps']
        middle = cfg['fdtd']['checkpoint_step']
        if cfg['fdtd']['current_axis'] not in (0, 1, 2):
            parser.error('current_axis must be zero, one or two')
        if type(steps) is not int or type(middle) is not int or not 0 < middle < steps:
            parser.error('checkpoint_step must be an integer strictly between zero and steps')
    import numpy as np
    from salmonpy.band_edge import BandEdge, BandOscillator, approximate_band_edge, reference_diagnostics
    from salmonpy.bands import HARTREE_EV
    from salmonpy.convergence import _comparison
    definition = dict(cfg['reference'])
    definition['oscillators'] = [BandOscillator(**p) for p in definition['oscillators']]
    reference = BandEdge(**definition)
    low, high, count = cfg['fit_log_range_au']
    log = np.geomspace(low, high, int(count))
    low, high, count = cfg['fit_linear_range_ev']
    linear = np.linspace(low, high, int(count)) / HARTREE_EV
    samples = np.unique(np.concatenate((log, linear)))
    low, high, count = cfg['validation_range_ev']
    validation = np.linspace(low, high, int(count)) / HARTREE_EV
    exact = reference.permittivity(validation)
    times = np.linspace(cfg['time']['start_au'], cfg['time']['stop_au'], cfg['time']['samples'])
    kernel, tail = reference.impulse_response(times, cutoff=cfg['time']['cutoff_au'],
                                             panels=cfg['time']['panels'])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'conditions.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    np.savez(args.output / 'reference.npz', omega=validation, epsilon=exact, times=times, kernel=kernel)
    records = []
    for number, tolerance in enumerate(cfg['tolerances']):
        started = time.perf_counter()
        candidate, report = approximate_band_edge(
            reference, samples, rtol=tolerance, max_terms=cfg['max_terms'],
            repair_pole=cfg['repair_pole_au'], transparent_max_energy=cfg['transparent_max_ev'] / HARTREE_EV)
        report['fit_seconds'] = time.perf_counter() - started
        report['reference_kernel_tail'] = tail
        if candidate is not None:
            epsilon = candidate.permittivity(validation)
            impulse = candidate.impulse_response(times)
            report['independent_frequency_error'] = reference_diagnostics(
                validation, exact, epsilon, transparent_max_energy=cfg['transparent_max_ev'] / HARTREE_EV)
            error = _comparison(impulse, kernel, 0., 0.)
            error.pop('within_tolerance')
            report['kernel_error'] = error
            np.savez(args.output / f'candidate-{number}.npz', epsilon=epsilon, kernel=impulse)
            if cfg['fdtd']['enabled']:
                directory = args.output / f'fdtd-{number}'
                directory.mkdir()
                report['fdtd'] = _fdtd(candidate, cfg['fdtd'], directory)
        (args.output / f'candidate-{number}.json').write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        records.append(report)
        print(number, report.get('failure', 'passive candidate'),
              report.get('independent_frequency_error'), flush=True)
    (args.output / 'comparison.json').write_text(json.dumps(records, indent=2, allow_nan=False), encoding='utf-8')
    if cfg['plots']:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
        energy = validation * HARTREE_EV
        axes[0, 0].plot(energy, exact.imag, 'k', label='CL reference')
        axes[0, 1].plot(energy, exact.imag, 'k', label='CL reference')
        axes[1, 0].plot(times, kernel, 'k', label='CL reference')
        for number, report in enumerate(records):
            path = args.output / f'candidate-{number}.npz'
            if not path.exists():
                continue
            with np.load(path) as values:
                label = f"AAA rtol={report['rtol']:g}"
                axes[0, 0].plot(energy, values['epsilon'].imag, label=label)
                axes[0, 1].plot(energy, values['epsilon'].imag, label=label)
                axes[1, 0].plot(times, values['kernel'], label=label)
                axes[1, 1].plot(times, values['kernel'] - kernel, label=label)
        axes[0, 0].set(xlabel='Photon energy (eV)', ylabel='Im epsilon')
        axes[0, 1].set(xlabel='Photon energy (eV)', ylabel='Im epsilon',
                       xlim=(cfg['validation_range_ev'][0], cfg['transparent_max_ev']), yscale='log')
        axes[1, 0].set(xlabel='Time (atomic units)', ylabel='Dispersive susceptibility kernel')
        axes[1, 1].set(xlabel='Time (atomic units)', ylabel='Kernel minus CL reference')
        for axis in axes.flat:
            axis.grid(alpha=.3)
            axis.legend(fontsize=8)
        fig.savefig(args.output / 'rational-comparison.png', dpi=160)
        fig.savefig(args.output / 'rational-comparison.pdf')
        plt.close(fig)


if __name__ == '__main__':
    main()
