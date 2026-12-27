"""Explicit grid/Nk/dt comparisons from JSON; preparation never starts MPI or GS.

For a reviewed finite k series, set current_comparison.stop_when_converged=False
and inspect whole current/spectrum overlays. The numerical screening selection
is not an adopted mesh. K reports include spectra from the saved current traces.
Grid/dt screening criteria are separate and are not changed by this guidance.
"""
import argparse
from copy import deepcopy
from contextlib import contextmanager
import json
import math
from pathlib import Path
from salmonpy.native_gs import material_context

from salmonpy.errors import InputError, RuntimeFailure
from salmonpy.examples._inputs import example_args


def _report_spectrum(config):
    from salmonpy._convergence_spectra import spectrum_options
    options = config.get('spectrum_options', {})
    if not isinstance(options, dict) or set(options) - {'window', 'time_range_au', 'frequency_range_au'}:
        raise InputError('unknown spectrum_options; use window, time_range_au, frequency_range_au')
    return spectrum_options(options.get('window', 'hann'), options.get('time_range_au'),
                            options.get('frequency_range_au'))


def _conditions(config, input_path):
    from salmonpy.dft import DFT, Pseudopotential, SCFSettings
    from salmonpy.convergence import plan_grid_scan, plan_dt_scan, plan_k_scan

    config = deepcopy(config)
    _report_spectrum(config)
    mode = config['mode']
    if mode not in ('dt', 'grid', 'k'):
        raise InputError('mode must be dt, grid or k')
    parent = Path(input_path).resolve().parent if input_path else Path.cwd()
    potentials = []
    for item in config['pseudopotentials']:
        if ('path' in item) == ('example_file' in item):
            raise InputError('select a local path or bundled example_file per potential')
        if 'example_file' in item:
            name = item['example_file']
            if Path(name).name != name:
                raise InputError('example_file must be a file name')
            path = Path(__file__).with_name('si_intro_data') / name
        else:
            path = Path(item['path'])
            if not path.is_absolute():
                path = parent / path
        potential = Pseudopotential.from_file(path, atomic_number=item['atomic_number'],
                                             local_channel=item['local_channel'])
        if potential.sha256 != item['sha256']:
            raise InputError('pseudopotential checksum differs from the input')
        potentials.append(potential)

    class InMemoryDFT(DFT):
        def input_text(self, scf=SCFSettings()):
            return super().input_text(scf).replace("write_gs_restart_data='all'",
                                                   "write_gs_restart_data='no'")

    calculation = InMemoryDFT(**config['material'], pseudopotentials=tuple(potentials))
    singles = config['single_k_axes']
    if (not isinstance(singles, list) or len(singles) != 3
            or any(type(value) is not bool for value in singles)):
        raise InputError('single_k_axes requires three booleans')
    if any(n % 2 for n in calculation.grid):
        raise InputError('the convergence recipe requires even Nr')
    if any(n != 1 if single else n % 2 for n, single in zip(calculation.kmesh, singles)):
        raise InputError('use even Nk or an explicit single-k direction')
    decomposition = config['decomposition']
    if (not isinstance(decomposition, list) or len(decomposition) != 5
            or any(type(n) is not int or n < 1 for n in decomposition)):
        raise InputError('decomposition requires five positive integer factors')
    if mode == 'grid' and any(selected and 2 % n for n, selected in
                              zip(decomposition[2:], config['grid_scan']['refine_axes'])):
        raise InputError('choose spatial factors compatible with the +2 grid sequence')
    dt_settings = config['dt_scan']
    if mode == 'k':
        # The selected Nk route holds initial_dt fixed; it does not scan dt.
        dt_settings['levels'] = 1
    dt_plan = plan_dt_scan(material_id=config['material_id'],
                           expected_electrons=calculation.electrons, **dt_settings)
    if mode == 'dt':
        plan = dt_plan
    elif mode == 'grid':
        settings = config['grid_scan']
        if not settings.get('radii'):
            raise InputError('confirm physical species radii and PP hashes before a grid scan')
        if sorted(r['pp_sha256'] for r in settings['radii'].values()) != sorted(p.sha256 for p in potentials):
            raise InputError('grid radius provenance differs from the selected potentials')
        from salmonpy.structure import _BOHR_ANGSTROM
        cell_angstrom = (calculation.cell * _BOHR_ANGSTROM).tolist()
        plan = plan_grid_scan(cell_angstrom, material_id=config['material_id'],
                              refinement='count-increment',
                              multiples=tuple(math.lcm(2, n) for n in decomposition[2:]),
                              **settings)
    else:
        hashes = [p.sha256 for p in potentials]
        fixed = {'grid': list(calculation.grid), 'xc': calculation.xc,
                 'pp_sha256': hashes[0] if len(hashes) == 1 else hashes,
                 'dt_au': dt_plan['trials'][0]['dt_au']}
        plan = plan_k_scan(material_id=config['material_id'], single_k_axes=singles,
                           fixed_settings=fixed, **config['k_scan'])
    if type(config['allow_unconverged']) is not bool:
        raise InputError('allow_unconverged requires an explicit boolean')
    return calculation, plan, dt_plan, SCFSettings(**config['scf']), tuple(decomposition)



def _gs_sources(config, calculation, plan, input_path):
    """Resolve explicit source declarations only; never open GS data."""
    source = config['gs_source']
    if not isinstance(source, dict) or source.get('mode') not in ('compute', 'saved'):
        raise InputError('gs_source.mode must explicitly be compute or saved')
    entries = source.get('entries', [])
    if not isinstance(entries, list):
        raise InputError('saved GS entries must be a list')
    if source['mode'] == 'compute':
        if entries:
            raise InputError('saved entries cannot be silently ignored in compute mode')
        return None, []
    parent = Path(input_path).resolve().parent if input_path else Path.cwd()
    sources = {}
    for item in entries:
        for name in ('grid', 'kmesh'):
            values = item[name]
            if (not isinstance(values, list) or len(values) != 3
                    or any(type(n) is not int or not 1 <= n <= 2**20 for n in values)):
                raise InputError('saved source grid/kmesh must have three positive integer counts')
        key = (tuple(item['grid']), tuple(item['kmesh']))
        if key in sources:
            raise InputError('duplicate saved GS declaration for the same grid/kmesh')
        filename = Path(item['input_file'])
        if filename.is_absolute() or '..' in filename.parts or not filename.name:
            raise InputError('saved GS input_file must be relative to its directory')
        directory = Path(item['directory']).expanduser()
        if not directory.is_absolute():
            directory = parent / directory
        sources[key] = {'directory': str(directory.resolve()), 'input_file': str(filename)}
    required = [(tuple(calculation.grid), tuple(calculation.kmesh))]
    if config['mode'] == 'grid':
        required = [(tuple(row['grid']['counts']), tuple(calculation.kmesh))
                    for row in plan['trials']]
    elif config['mode'] == 'k':
        required = [(tuple(calculation.grid), tuple(row['kmesh'])) for row in plan['trials']]
    missing = [{'grid': list(grid), 'kmesh': list(mesh)}
               for grid, mesh in required if (grid, mesh) not in sources]
    return sources, missing

def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', type=Path, help='write a new plan file and exit without computation')
    action.add_argument('--run', action='store_true', help='explicitly execute GS/TDDFT comparisons')
    parser.add_argument('--build', type=Path, help='validated calculation-library build record; run only')
    parser.add_argument('--output', type=Path, help='new calculation directory; run only')
    args, config = example_args(parser, 'tddft_convergence')
    if args.prepare and (args.build or args.output):
        parser.error('--prepare cannot be combined with run-only build/output options')
    if args.run and (args.build is None or args.output is None):
        parser.error('--run requires --build and --output')
    try:
        calculation, plan, dt_plan, scf, decomposition = _conditions(config, args.input)
        sources, missing_sources = _gs_sources(config, calculation, plan, args.input)
    except InputError as exc:
        parser.error(str(exc))
    prepared = {'calculation_started': False, 'mode': config['mode'], 'plan': plan,
                'dt_plan': dt_plan, 'model': {'grid': list(calculation.grid),
                'kmesh': list(calculation.kmesh), 'xc': calculation.xc},
                'required_mpi_ranks': math.prod(decomposition),
                'gs_source': {'mode': config['gs_source']['mode'],
                    'entries': [] if sources is None else [
                        {'grid': list(grid), 'kmesh': list(mesh), **entry}
                        for (grid, mesh), entry in sources.items()],
                    'missing_trial_sources': missing_sources,
                    'saved_data_opened': False, 'compatibility_checked': False},
                'dt_policy': 'Nk uses fixed initial_dt; dt/grid use configured levels',
                'scope': 'Illustrative comparison; not validated physical settings. GS restart data is not collected.'}
    if args.prepare:
        with args.prepare.open('x', encoding='utf-8') as stream:
            json.dump(prepared, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print('Plan saved; no calculation started:', args.prepare)
        return

    if missing_sources and (config['mode'] == 'dt' or len(missing_sources) == len(plan['trials'])):
        parser.error('saved GS declarations missing for planned trials; no SCF fallback: ' + str(missing_sources))

    from mpi4py import MPI
    from salmonpy.native_gs import NativeGSBackend
    from salmonpy.convergence import (
        gs_response_evaluator, run_current_grid_scan, run_current_k_scan,
        write_convergence_report,
    )
    comm = MPI.COMM_WORLD
    if comm.size != math.prod(decomposition):
        parser.error('MPI allocation differs from the declared decomposition')
    error = None
    if comm.rank == 0:
        if missing_sources:
            print('Warning: missing GS declarations stay unresolved; no SCF fallback:', missing_sources)
        try:
            args.output.mkdir(parents=True, exist_ok=False)
            (args.output / 'plan.json').write_text(json.dumps(prepared, indent=2) + '\n', encoding='utf-8')
        except Exception as exc:
            error = str(exc)
    error = comm.bcast(error, root=0)
    if error:
        raise InputError(error)
    backend = NativeGSBackend(args.build, args.output, decomposition=decomposition)
    context = material_context(comm)
    with backend.open(context) as session:
        @contextmanager
        def saved_source(trial, expected):
            key = (tuple(expected.grid), tuple(expected.kmesh))
            if key not in sources:
                raise RuntimeFailure('saved GS declaration unavailable for this trial; no SCF fallback')
            entry = sources[key]
            gs = session.load(entry['directory'], input_file=entry['input_file'],
                              material_id=trial['material_id'])
            try:
                yield gs
            finally:
                gs.close()
        evaluate = gs_response_evaluator(session, calculation, dt_plan, scf=scf,
            gs_source=saved_source if sources is not None else None,
            allow_unconverged=config['allow_unconverged'],
            current_atol=config['current_comparison']['atol'],
            current_rtol=config['current_comparison']['rtol'],
            **config['norm_tolerances'])
        if config['mode'] == 'dt':
            result = evaluate({'material_id': config['material_id'],
                               'grid': {'counts': list(calculation.grid)}})
            report = result['dt_report']
            report['scf_converged'] = result['scf_converged']
            report['resources'] = result['resources']
        else:
            runner = run_current_grid_scan if config['mode'] == 'grid' else run_current_k_scan
            report = runner(plan, evaluate, **config['current_comparison'])
    # One final gather, never one per electronic or optical update.
    from salmonpy.memory import process_memory
    import os
    import platform
    peak, basis = process_memory()
    local_resources = {
        'rank': comm.rank,
        'process_peak_rss_bytes': peak,
        'memory_basis': basis,
        'timings': (report.get('resources') if config['mode'] == 'dt' else
                    [row.get('resources') for row in report['trials']]),
        'dt_trials': ([row.get('resources') for row in report['trials']]
                      if config['mode'] == 'dt' else
                      [[item.get('resources') for item in
                        row.get('dt_report', {}).get('trials', [])]
                       for row in report['trials']]),
    }
    resources_by_rank = comm.gather(local_resources, root=0)
    if comm.rank == 0:
        report['resources_by_rank'] = resources_by_rank
        report['resource_environment'] = {
            'platform': platform.platform(),
            'runtime_sha256': backend.sha256,
            'decomposition': list(decomposition),
            'electrons': calculation.electrons,
            'states': calculation.states,
            'thread_environment': {name: os.environ.get(name) for name in
                                   ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                    'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS')},
            'scope': 'Measured local process lifetime peaks; not a simultaneous job peak or cross-machine forecast.',
        }
        window, time_range, frequency_range = _report_spectrum(config)
        write_convergence_report(report, args.output / 'report', spectrum_window=window,
                                 spectrum_time_range_au=time_range,
                                 spectrum_frequency_range_au=frequency_range)
        print('Comparison evidence saved:', args.output / 'report')


if __name__ == '__main__':
    main()
