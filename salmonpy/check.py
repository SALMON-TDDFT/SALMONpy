"""Read-only diagnostics. A successful inspection never grants execution."""
import argparse
import hashlib
import json
from math import prod
from pathlib import Path

from . import __version__
from .config import _read_json
from ._preflight import film
from .preparation import _decide, check_job, preflight_inputs

_HINT = {
    'job': 'Check the reported code line, input or referenced file.',
    'bundle': 'Re-prepare the input bundle from trusted originals and verify its SHA256.',
    'si': 'Prepare a fresh directory with the pinned Si archive. Check threads and memory.',
    'film': 'Check film.json units, grid divisibility, CFL and the FDTD runtime.',
    'materials': 'Check backend, units and files relative to the catalog. Verify pseudopotentials.',
    'mpi': 'Check local ranks, physical cores, CPU budget and nested thread counts.',
    'runtime': 'Use a verified runtime for this host with all requested features.',
    'record': 'Check the original run-input.json and its independently saved SHA256.',
    'checkpoint': 'Check the trusted manifest digest, files, layout and accepted step. Do not resume.',
}


def _si_details(cfg, record, engine, cpu, memory_budget_gib):
    dft = cfg['dft']
    size = prod(dft['grid']) * prod(dft['kmesh']) * dft['states'] * 16
    return dict(cpu=cpu, one_complex_orbital_set_bytes=size,
                executable_sha256=engine.sha256, assets=record['asset_sha256'],
                memory_budget_gib=memory_budget_gib, memory_enforced=False)


def _film_details(raw, cfg, engine, cpu):
    return dict(cpu=cpu, six_field_arrays_bytes=round(2400/min(cfg['grids_nm']))*4*4*6*8,
                executable_sha256=engine.sha256, material=cfg['material'],
                input_sha256=hashlib.sha256(raw).hexdigest())


def _inspect(kind, **opts):
    if kind == 'job':
        if not opts.get('code') and not opts.get('inputs'):
            raise ValueError('supply code or inputs')
        return check_job(**({'code': None, 'inputs': None} | opts))
    if kind == 'bundle':
        from .builtin_materials import builtin_material_registry
        if not opts.get('manifest_sha256'):
            raise ValueError('independent manifest_sha256 required')
        return preflight_inputs(registry=builtin_material_registry(), **opts)
    if kind == 'si':
        from .examples.si_intro import _preflight
        opts.setdefault('threads', 1)
        _, cfg, _, _, _, record, engine, cpu = _preflight(**opts)
        return _si_details(cfg, record, engine, cpu, opts['memory_budget_gib'])
    if kind == 'film':
        return _film_details(*film(**opts))
    if kind == 'mpi':
        from .local_mpi import preflight_launch
        return preflight_launch(**({'threads': 1, 'blas': 1} | opts))
    if kind == 'runtime':
        from .runtime import load_runtime
        namelist = opts.pop('namelist', None)
        engine = load_runtime(**opts)
        result = dict(executable_sha256=engine.sha256, required=opts.get('required', ()))
        if namelist is not None:
            result['xc'] = engine.check_input(Path(namelist).read_text(encoding='utf-8'))
        return result
    if kind == 'materials':
        from .builtin_materials import builtin_material_registry
        from .config import load_materials
        catalog = load_materials(registry=builtin_material_registry(), **opts).as_dict()
        return dict(definitions=catalog['definition_digests'], initial_states_verified=False,
                    files={k: v['parameters'].get('file_sha256', {})
                           for k, v in catalog['materials'].items()})
    if kind == 'record':
        from .run_record import read
        data = read(**opts)
        return dict(route=data['route'], input_sha256=data['input_sha256'],
                    record_sha256=data['record_sha256'], external_pin=opts.get('sha256') is not None,
                    completion_checked=False, assets_rehashed=False)
    if kind == 'checkpoint':
        from .checkpointing import inspect_native_checkpoint_bundle
        if not opts.get('manifest_sha256'):
            raise ValueError('independent manifest_sha256 required')
        if 'resume' in opts:
            resume = opts['resume']
            if isinstance(resume, (str, Path)):
                resume = _read_json(Path(resume))
            if not isinstance(resume, dict):
                raise ValueError('resume must be an independent plan object')
            opts['resume'] = resume
        return dict(resume_plan_checked='resume' in opts, **inspect_native_checkpoint_bundle(**opts))
    raise ValueError('unknown inspection')


def diagnose(kind, **opts):
    """Return a JSON-compatible report for one explicitly selected scope."""
    return _report(kind, lambda: _inspect(kind, **opts))


def _report(kind, inspect):
    report = dict(schema='salmonpy.check/1', version=__version__, scope=kind,
                  execution_authorized=False, solver_started=False, errors=[], warnings=[])
    try:
        details = inspect()
        if kind in ('job', 'bundle', 'mpi'):
            for key in ('errors', 'warnings'):
                report[key] = details.pop(key, [])
        if kind == 'record' and not details['external_pin']:
            report['warnings'].append(dict(phase='record', message='No independent file SHA256 supplied'))
        if kind in ('si', 'film'):
            details['peak_memory_bytes'] = None
        if kind == 'si' and details['memory_budget_gib'] * 2**30 < details['one_complex_orbital_set_bytes']:
            report['warnings'].append(dict(phase='memory', message='Budget below one complex orbital set'))
        report['details'] = details
    except Exception as exc:
        report['errors'].append(dict(phase=kind, type=type(exc).__name__, message=str(exc)))
    if report['errors']:
        report['hint'] = _HINT.get(kind, 'Choose a supported inspection.')
    return _decide(report)


def main(argv=None):
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_subparsers(dest='kind', required=True)
    job = choices.add_parser('job', help='static Python and JSON checks')
    job.add_argument('code')
    job.add_argument('--inputs')
    bundle = choices.add_parser('bundle', help='prepared built-in material inputs')
    bundle.add_argument('directory')
    bundle.add_argument('--manifest-sha256', required=True)
    si = choices.add_parser('si', help='prepared fixed Si starter')
    si.add_argument('directory')
    si.add_argument('--threads', type=int, default=1)
    si.add_argument('--memory-budget-gib', type=float, required=True)
    slab = choices.add_parser('film', help='single-layer LD tutorial')
    slab.add_argument('runtime')
    slab.add_argument('path')
    choices.add_parser('materials', help='built-in material catalog').add_argument('path')
    cpu = choices.add_parser('mpi', help='MPI resource diagnostics and optional Python driver')
    cpu.add_argument('ranks', type=int)
    cpu.add_argument('--context', choices=('local', 'login', 'allocated'), default='local')
    cpu.add_argument('--cores', type=int, help='total CPU budget (required locally)')
    cpu.add_argument('--cmd', nargs=argparse.REMAINDER, default=[])
    cpu.add_argument('--threads', type=int, default=1)
    cpu.add_argument('--blas', type=int, default=1)
    runtime = choices.add_parser('runtime', help='installed runtime directory')
    runtime.add_argument('directory')
    runtime.add_argument('--namelist', help='check XC against this native input')
    runtime.add_argument('--required', nargs='+', default=[])
    record = choices.add_parser('record', help='check run-input.json, not completion or external files')
    record.add_argument('directory')
    record.add_argument('--sha256', help='independent SHA256 of the entire file')
    cp = choices.add_parser('checkpoint', help='native-direct/4 disk inspection')
    cp.add_argument('directory')
    cp.add_argument('--manifest-sha256', required=True)
    cp.add_argument('--resume', help='independent same-layout plan JSON')
    result = diagnose(**vars(parser.parse_args(argv)))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return int(result['decision'] == 'reject')


if __name__ == '__main__':
    raise SystemExit(main())
