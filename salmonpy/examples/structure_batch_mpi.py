"""Check a batch, or explicitly execute it inside one caller-launched MPI job."""
import argparse
import json
from pathlib import Path

from salmonpy.errors import InputError
from salmonpy.preparation import _read


def _config(path):
    from salmonpy.config import _object
    path = Path(path).expanduser().resolve()
    config = _read(path)
    _object(config, 'MPI batch configuration', (
        'input_directory', 'manifest_sha256', 'group_sizes', 'item_ids'),
        ('runner', 'runner_factory', 'runner_options'))
    choices = [key for key in ('runner', 'runner_factory') if key in config]
    if len(choices) != 1:
        raise InputError('select runner or runner_factory, not both')
    entry = config[choices[0]]
    if (not isinstance(entry, str) or entry.count(':') != 1
            or any(not name for name in entry.split(':'))):
        raise InputError('runner must name module:function; imported only for explicit execution')
    options = config.get('runner_options', {})
    if not isinstance(options, dict) or set(options) & {
            'comm', 'work_directory', 'item_id', 'material_id', 'input_directory', 'output_directory'}:
        raise InputError('runner_options must be a mapping without injected runner arguments')
    if entry in ('salmonpy.examples.structure_batch_mpi:dft_group',
                 'salmonpy.batch_tddft:saved_gs_group',
                 'salmonpy.batch_molecular:saved_gs_group'):
        if choices[0] != 'runner_factory':
            raise InputError('electronic group adapters must be selected through runner_factory')
        _object(options, 'DFT group options', ('build_record', 'decomposition'), ('backend_options',))
        options = dict(options)
        options['build_record'] = str((path.parent/options['build_record']).resolve())
        config['runner_options'] = options
    config['input_directory'] = str((path.parent/config['input_directory']).resolve())
    return config


def ld_response(structure, conditions, *, comm, item_id, material_id,
                input_directory, output_directory):
    """Lightweight example: LD runs on the group leader; use size one for LD.

    Structural geometry is recorded but does not enter this homogeneous model.
    Replace this function with a collective GS/TDDFT or custom solver as needed.
    """
    if comm.rank != 0:
        return None
    import numpy as np
    from salmonpy.ld import LorentzDrude
    from salmonpy.outputs import save_arrays
    from salmonpy.config import _object
    _object(conditions, 'LD response conditions', ('ld', 'dt', 'field_file'))
    model = LorentzDrude(**conditions['ld'])
    field = np.loadtxt(input_directory/conditions['field_file'], ndmin=2)
    response = model.respond(field, dt=conditions['dt'])
    archive = save_arrays(output_directory/'response', {
        'time': response.time,
        'electric_field': field,
        'polarization': response.polarization,
        'current': response.current,
    }, metadata={
        'units': {
            'time': 'atomic time',
            'electric_field': 'atomic electric field',
            'polarization': 'atomic polarization density',
            'current': 'atomic charge current density',
        },
        'material_id': material_id,
        'batch_item_id': item_id,
        'scope': 'homogeneous LD response; geometry does not enter this model',
    })
    return archive.research_record_data()


def _decomposition(value, ranks):
    import math
    if value == 'orbital':
        return (1, ranks, 1, 1, 1)
    if (not isinstance(value, (list, tuple)) or len(value) != 5
            or any(type(count) is not int or count <= 0 for count in value)
            or math.prod(value) != ranks):
        raise InputError('decomposition must be orbital or five positive counts matching group size')
    return tuple(value)


def _dft_arguments(structure, conditions, input_directory):
    from salmonpy.config import _object
    from salmonpy.dft import Pseudopotential, SCFSettings
    from salmonpy.ase import dft_from_atoms
    _object(conditions, 'DFT case', ('pseudopotentials', 'dft_settings', 'scf', 'save_restart'))
    if type(conditions['save_restart']) is not bool:
        raise InputError('save_restart must be an explicit boolean')
    potentials = []
    if not isinstance(conditions['pseudopotentials'], list) or not conditions['pseudopotentials']:
        raise InputError('pseudopotentials must list explicit local paths and hashes')
    for entry in conditions['pseudopotentials']:
        _object(entry, 'pseudopotential', ('path', 'sha256', 'atomic_number', 'local_channel'))
        potential = Pseudopotential.from_file(
            input_directory/entry['path'], atomic_number=entry['atomic_number'],
            local_channel=entry['local_channel'])
        if potential.sha256 != entry['sha256']:
            raise InputError('pseudopotential checksum differs from prepared case')
        potentials.append(potential)
    model = dft_from_atoms(structure.atoms, pseudopotentials=potentials, **conditions['dft_settings'])
    return model, SCFSettings(**conditions['scf']), conditions['save_restart']


def _dft_case(session, structure, conditions, *, validated_xc, comm, item_id, material_id,
              input_directory, output_directory):
    error = None
    try:
        model, scf, save_restart = _dft_arguments(structure, conditions, input_directory)
    except Exception as failure:
        error = str(failure)
    errors = comm.allgather(error)
    if any(value is not None for value in errors):
        raise InputError('DFT case preparation failed: '+str(errors))
    if model.xc not in validated_xc:
        error = None
        if comm.rank == 0:
            try:
                from salmonpy.fdtd import SalmonExecutable
                SalmonExecutable(session.backend.library, session.backend.sha256).check_xc(model.xc)
            except Exception as failure:
                error = str(failure)
        error = comm.bcast(error, root=0)
        if error is not None:
            raise InputError('GS library capability check failed: '+error)
        validated_xc.add(model.xc)
    from salmonpy.errors import SCFReviewRequired
    report_directory = None
    try:
        state = session.run(model, scf=scf, material_id=material_id, save_restart=save_restart)
    except SCFReviewRequired as review:
        # Collect the last iterate without allowing any downstream propagation.
        state = review.result
        report_directory = review.report_directory
    try:
        info = state.info
        if report_directory is None:
            report_directory = output_directory/'scf'
            state.write_scf_report(report_directory)
        if save_restart:
            state.save_scf(output_directory/'checkpoint')
    finally:
        state.close()
    if comm.rank != 0:
        return None
    artifacts = {}
    for name in ('report.json', 'residuals.csv', 'residuals.png'):
        path = Path(report_directory)/name
        if path.is_file():
            artifacts['scf:'+name] = path
    if save_restart:
        artifacts['scf_checkpoint_manifest'] = output_directory/'checkpoint'/'manifest.json'
    if info.converged is False:
        import warnings
        warnings.warn('SCF not converged; inspect the saved residual history before using this result.',
                      RuntimeWarning, stacklevel=2)
    return {
        'results': {'energy_hartree': info.energy_hartree, 'scf_info': vars(info)},
        'convergence': {
            'status': 'SCF-converged' if info.converged else 'review-required',
            'grid_and_kmesh': 'not-assessed',
        },
        'cost': {'mpi_ranks': comm.size},
        'artifacts': artifacts,
        'outcome': 'completed' if info.converged else 'interrupted',
    }


def _gs_session(*, comm, work_directory, build_record, decomposition, backend_options=None):
    """Open one caller-owned electronic session for a group context."""
    from contextlib import contextmanager
    from salmonpy.native_gs import material_context
    from salmonpy.native_gs import NativeGSBackend
    counts = _decomposition(decomposition, comm.size)

    @contextmanager
    def opened():
        backend = None
        error = None
        try:
            backend = NativeGSBackend(
                build_record, work_directory, decomposition=counts, **(backend_options or {}))
        except Exception as failure:
            error = str(failure)
        errors = comm.allgather(error)
        if any(value is not None for value in errors):
            raise InputError('GS backend preparation failed: '+str(errors))
        context = material_context(comm)
        with backend.open(context) as session:
            yield session
    return opened()


def dft_group(**options):
    """Keep one GS session for the group's cases."""
    from contextlib import contextmanager
    from functools import partial
    @contextmanager
    def opened():
        with _gs_session(**options) as session:
            yield partial(_dft_case, session, validated_xc=set())
    return opened()


def check_dft_cases(config):
    """Read prepared cases and library identity/features without loading a solver."""
    from salmonpy.preparation import verify_structure_batch
    from salmonpy.mpi_batch import _layout, _selected
    from salmonpy.structure import StructureInput
    from salmonpy.fdtd import SalmonExecutable
    from salmonpy.native_gs import NativeGSBackend
    from salmonpy.config import _object
    options = config.get('runner_options', {})
    _object(options, 'DFT group options', ('build_record', 'decomposition'), ('backend_options',))
    groups = _layout(config['group_sizes'])
    record = _read(Path(options['build_record']))
    library = SalmonExecutable(record['library'], record['sha256'])
    root = Path(config['input_directory'])
    verified = verify_structure_batch(root, manifest_sha256=config['manifest_sha256'])
    items = verified['record']['items']
    selected = _selected(items, config['item_ids'])
    by_id = {item['id']: item for item in items}
    features = {}
    cases = []
    for index, ranks in enumerate(groups):
        counts = _decomposition(options['decomposition'], len(ranks))
        for key in selected[index::len(groups)]:
            item = by_id[key]
            structure = StructureInput.from_file(root/item['structure'], format=item['format'])
            conditions = _read(root/item['conditions'])
            model, scf, save_restart = _dft_arguments(structure, conditions, (root/item['structure']).parent)
            if counts[1] > model.states:
                raise InputError('orbital rank count exceeds the number of states: '+key)
            if model.xc not in features:
                features[model.xc] = library.check_xc(model.xc)
            cases.append({'id': key, 'decomposition': list(counts), 'save_restart': save_restart})
    # Metadata/path validation only: constructing the backend does not load the library.
    NativeGSBackend(options['build_record'], root,
                    decomposition=_decomposition(options['decomposition'], len(groups[0])),
                    **options.get('backend_options', {}))
    return {
        'status': 'passed',
        'solver_loaded': False,
        'calculation_started': False,
        'library_sha256': record['sha256'],
        'XC_checks': features,
        'cases': cases,
        'not_checked': ['Native ABI/MPI attachment and full backend-specific capability checks.',
                        'SCF, grid/k convergence and resource sufficiency.'],
    }


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    from importlib.resources import files
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument('--write-input', type=Path)
    request, _ = probe.parse_known_args()
    if request.write_input is not None:
        template = files('salmonpy.examples').joinpath('inputs/structure_batch_mpi.json')
        with request.write_input.open('xb') as stream:
            stream.write(template.read_bytes())
        print('Input written; no calculation started:', request.write_input)
        raise SystemExit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='Inspect inputs and rank assignment only; no MPI or runner imports')
    mode.add_argument('--run', type=Path, metavar='NEW_OUTPUT', help='Explicit computation inside the caller MPI job')
    args = parser.parse_args()
    if args.check:
        from salmonpy.mpi_batch import plan_structure_batch
        config = _config(args.config)
        plan = plan_structure_batch(
            config['input_directory'], group_sizes=config['group_sizes'],
            item_ids=config['item_ids'], manifest_sha256=config['manifest_sha256'])
        if config.get('runner_factory') == 'salmonpy.examples.structure_batch_mpi:dft_group':
            plan['DFT_checks'] = check_dft_cases(config)
            plan['not_checked'] = [
                'Generic batch checks do not cover solver capabilities; see DFT_checks.'
                if note.startswith('Custom backend settings') else note
                for note in plan['not_checked']
            ]
        elif config.get('runner_factory') == 'salmonpy.batch_molecular:saved_gs_group':
            from salmonpy.batch_molecular import check_cases
            plan['molecular_checks'] = check_cases(config)
        elif config.get('runner_factory') == 'salmonpy.batch_tddft:saved_gs_group':
            from salmonpy.batch_tddft import check_cases
            plan['TDDFT_checks'] = check_cases(config)
            plan['not_checked'] = [
                'Generic batch checks do not cover solver capabilities; see TDDFT_checks.'
                if note.startswith('Custom backend settings') else note
                for note in plan['not_checked']
            ]
        else:
            plan['not_checked'].append('Runner module is not imported or executed by --check.')
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    from mpi4py import MPI
    from importlib import import_module
    from salmonpy.preparation import run_structure_batch
    world = MPI.COMM_WORLD
    config = None
    error = None
    if world.rank == 0:
        try:
            config = _config(args.config)
        except Exception as failure:
            error = str(failure)
    error, config = world.bcast((error, config), root=0)
    if error is not None:
        raise InputError(error)
    runner = None
    try:
        from functools import partial
        kind = 'runner_factory' if 'runner_factory' in config else 'runner'
        module, function = config[kind].split(':')
        runner = partial(getattr(import_module(module), function), **config.get('runner_options', {}))
    except Exception as failure:
        error = str(failure)
    errors = world.allgather(error)
    if any(value is not None for value in errors):
        raise InputError('Runner import failed: '+str(errors))
    report = run_structure_batch(
        config['input_directory'], args.run, comm=world, **{kind: runner},
        group_sizes=config['group_sizes'], item_ids=config['item_ids'],
        manifest_sha256=config['manifest_sha256'])
    if world.rank == 0:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
