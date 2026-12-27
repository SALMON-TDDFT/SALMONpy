"""Saved-GS periodic responses in caller-owned MPI groups; no computation on import."""
from pathlib import Path
import numpy as np

from .errors import InputError


def read_case(structure, conditions, directory, sources):
    """Read/verify prepared inputs only; no library load, MPI or GS calculation."""
    from .config import _object
    from .dft import GroundStateResult
    from .preparation import _read, _hash
    from .fields import FieldSamples
    from .ld import _positive, _execution_mode_name
    from .ase import BOHR_ANGSTROM
    _object(conditions, 'saved-GS TDDFT case', (
        'gs', 'drive_file', 'dt', 'execution_mode',
        'measure_electron_number', 'allow_unconverged_gs'))
    _object(conditions['gs'], 'saved GS', ('directory', 'manifest_sha256'))
    for key in ('measure_electron_number', 'allow_unconverged_gs'):
        if type(conditions[key]) is not bool:
            raise InputError(key+' must be an explicit boolean')
    root = (Path(directory)/Path(conditions['gs']['directory']).expanduser()).resolve()
    digest = conditions['gs']['manifest_sha256']
    identity = (str(root), digest)
    if identity not in sources:
        manifest = root/'ground-state.json'
        if _hash(manifest)[0] != digest:
            raise InputError('saved GS manifest checksum mismatch')
        gs = GroundStateResult.open(root)
        if not gs.restart_saved:
            raise InputError('saved GS restart arrays are required; no implicit SCF is performed')
        metadata = _read(manifest)
        if metadata.get('boundary') != 'periodic':
            raise InputError('this saved-GS batch is periodic A-driven; molecules need an E-driven runner')
        sources[identity] = (metadata, gs.converged)
    metadata, converged = sources[identity]
    if not converged and not conditions['allow_unconverged_gs']:
        raise InputError('saved GS is unconverged; review residuals before explicitly allowing its use')
    atoms = structure.atoms
    cell = np.asarray(metadata['cell_bohr'], dtype=float)*BOHR_ANGSTROM
    if (not np.all(atoms.pbc) or not np.array_equal(atoms.numbers, metadata['numbers'])
            or not np.allclose(atoms.cell.array, cell, rtol=0, atol=1e-8)):
        raise InputError('batch structure species/cell differ from the saved GS')
    delta = atoms.get_scaled_positions(wrap=False)-np.asarray(metadata['fractional_positions'])
    delta -= np.rint(delta)
    if not np.isfinite(delta).all() or np.max(np.abs(delta @ cell)) > 1e-8:
        raise InputError('batch atomic positions differ from the saved GS')
    table = np.loadtxt(Path(directory)/conditions['drive_file'], ndmin=2)
    if table.shape[1] != 4:
        raise InputError('drive_file must have four columns: time, Ac_x, Ac_y, Ac_z')
    drive = FieldSamples(table[:, 0], table[:, 1:], 'A')
    dt = _positive(conditions['dt'], 'dt')
    if (drive.time[0] != 0 or np.any(drive.values[0] != 0)
            or not np.allclose(np.diff(drive.time), dt, rtol=1e-8, atol=dt*1e-12)):
        raise InputError('saved-GS drive requires uniform dt, time[0]=0 and initial A/c=0')
    return {
        'source': str(root), 'manifest_sha256': digest, 'gs_converged': bool(converged),
        'xc': metadata['xc'], 'states': metadata['states'],
        'orbital_capacity': metadata['electrons']//2, 'dt': dt, 'drive': drive,
        'execution_mode': _execution_mode_name(conditions['execution_mode']),
        'measure_electron_number': conditions['measure_electron_number'],
    }


def _run_case(session, holder, structure, conditions, *, comm, item_id, material_id,
              input_directory, output_directory):
    error = None
    packet = None
    if comm.rank == 0:
        try:
            packet = read_case(structure, conditions, input_directory, holder['sources'])
        except Exception as failure:
            error = str(failure)
    error, packet = comm.bcast((error, packet), root=0)
    if error is not None:
        raise InputError(error)
    if packet['xc'] not in holder['validated_xc']:
        if comm.rank == 0:
            try:
                from .fdtd import SalmonExecutable
                SalmonExecutable(session.backend.library, session.backend.sha256).check_xc(packet['xc'])
            except Exception as failure:
                error = str(failure)
        error = comm.bcast(error, root=0)
        if error is not None:
            raise InputError('TDDFT library capability check failed: '+error)
        holder['validated_xc'].add(packet['xc'])
    count = len(packet['drive'].time)
    key = (packet['source'], packet['manifest_sha256'], packet['dt'], count, material_id)
    if key != holder['key']:
        if holder['model'] is not None:
            holder['model'].close()
            holder['model'] = None
            holder['key'] = None
        gs = session.load(Path(packet['source'])/'native', 'gs.inp', material_id=material_id)
        try:
            holder['model'] = gs.tddft_model(dt=packet['dt'], max_steps=count-1)
            holder['key'] = key
        finally:
            gs.close()
    current = None
    numbers = None
    if comm.rank == 0:
        try:
            current = np.empty((count, 3))
            if packet['measure_electron_number']:
                numbers = np.empty(count)
        except Exception as failure:
            error = str(failure)
    error = comm.bcast(error, root=0)
    if error is not None:
        raise InputError('response output allocation failed: '+error)
    state = holder['model'].new_state(item_id, execution_mode=packet['execution_mode'])
    try:
        for index in range(count):
            value = state.current if index == 0 else state.step(packet['drive'].values[index].copy())
            number = state.electron_number if packet['measure_electron_number'] else None
            if comm.rank == 0:
                current[index] = value
                if numbers is not None:
                    numbers[index] = number
        final_time = state.time
    finally:
        state.close()
    if comm.rank != 0:
        return None
    if not np.isclose(final_time, packet['drive'].time[-1], rtol=0, atol=packet['dt']*1e-8):
        raise InputError('TDDFT final step does not match waveform time')
    from .outputs import save_arrays
    arrays = {'time': packet['drive'].time, 'A_over_c': packet['drive'].values, 'current': current}
    units = {'time': 'atomic time', 'A_over_c': 'Ac=A/c, atomic units',
             'current': 'electric charge-current density, atomic units'}
    if numbers is not None:
        arrays['electron_number'] = numbers
        units['electron_number'] = 'electrons'
    if not packet.get('gs_converged', True):
        import warnings
        warnings.warn('Using an explicitly reviewed unconverged GS; inspect its residual history.',
                      RuntimeWarning, stacklevel=2)
    archive = save_arrays(output_directory/'response', arrays, metadata={
        'units': units, 'material_id': material_id, 'batch_item_id': item_id,
        'source_GS_manifest_sha256': packet['manifest_sha256'],
        'source_GS_converged': packet.get('gs_converged'),
        'execution_mode': packet['execution_mode'], 'background_current_subtracted': False,
        'dt': packet['dt'], 'steps': count-1, 'SCF_calls': 0,
        'initial_state': 'fresh state from saved GS',
    })
    result = archive.research_record_data()
    result['cost']['mpi_ranks'] = comm.size
    return result


def saved_gs_group(**options):
    """Keep one session and at most one immutable TDDFT model per MPI group."""
    from contextlib import contextmanager
    from functools import partial
    from .examples.structure_batch_mpi import _gs_session
    @contextmanager
    def opened():
        holder = {'model': None, 'key': None, 'sources': {}, 'validated_xc': set()}
        with _gs_session(**options) as session:
            try:
                yield partial(_run_case, session, holder)
            finally:
                if holder['model'] is not None:
                    holder['model'].close()
    return opened()


def check_cases(config):
    """Audit saved-GS cases without a solver load, state creation or MPI init."""
    from .preparation import _read, verify_structure_batch
    from .mpi_batch import _layout, _selected
    from .structure import StructureInput
    from .fdtd import SalmonExecutable
    from .examples.structure_batch_mpi import _decomposition
    groups = _layout(config['group_sizes'])
    root = Path(config['input_directory'])
    batch = verify_structure_batch(root, manifest_sha256=config['manifest_sha256'])
    selected = _selected(batch['record']['items'], config['item_ids'])
    items = {item['id']: item for item in batch['record']['items']}
    options = config['runner_options']
    record = _read(Path(options['build_record']))
    library = SalmonExecutable(record['library'], record['sha256'])
    sources = {}
    features = {}
    rows = []
    for index, ranks in enumerate(groups):
        counts = _decomposition(options['decomposition'], len(ranks))
        for key in selected[index::len(groups)]:
            item = items[key]
            structure = StructureInput.from_file(root/item['structure'], format=item['format'])
            packet = read_case(structure, _read(root/item['conditions']), (root/item['structure']).parent, sources)
            if counts[1] > packet['orbital_capacity']:
                raise InputError('orbital rank count exceeds this GS-to-TDDFT route capacity')
            if packet['xc'] not in features:
                features[packet['xc']] = library.check_xc(packet['xc'])
            rows.append({'id': key, 'steps': len(packet['drive'].time)-1,
                         'source_GS_manifest_sha256': packet['manifest_sha256']})
    return {'status': 'passed', 'solver_loaded': False, 'calculation_started': False,
            'XC_checks': features, 'cases': rows,
            'not_checked': ['Native ABI/MPI/TDDFT capability and observable support.',
                            'Physical grid/k/dt/duration convergence and memory capacity.']}


def prepare_from_file(config_file, directory):
    """Prepare waveform cases and execution JSON only; never copy GS or run SCF/RT."""
    from ase import Atoms
    from .ase import BOHR_ANGSTROM
    from .config import _object
    from .preparation import _read, _write, prepare_structure_batch, verify_structure_batch
    from .structure import StructureInput
    from .mpi_batch import _layout
    from .fdtd import SalmonExecutable
    from .examples.structure_batch_mpi import _decomposition
    path = Path(config_file).expanduser().resolve()
    config = _read(path)
    _object(config, 'saved-GS batch preparation', (
        'material_id', 'gs', 'runner_options', 'group_sizes', 'execution_mode',
        'measure_electron_number', 'allow_unconverged_gs', 'cases'))
    groups = _layout(config['group_sizes'])
    _object(config['gs'], 'saved GS', ('directory', 'manifest_sha256'))
    options = dict(config['runner_options'])
    _object(options, 'group options', ('build_record', 'decomposition'), ('backend_options',))
    options['build_record'] = str((path.parent/options['build_record']).resolve())
    for ranks in groups:
        _decomposition(options['decomposition'], len(ranks))
    source = (path.parent/config['gs']['directory']).resolve()
    record = _read(source/'ground-state.json')
    structure = StructureInput.from_atoms(Atoms(
        numbers=record['numbers'], cell=np.asarray(record['cell_bohr'])*BOHR_ANGSTROM,
        scaled_positions=record['fractional_positions'], pbc=True))
    if not isinstance(config['cases'], dict) or not config['cases']:
        raise InputError('cases must be a nonempty mapping of IDs to drive_file/dt')
    sources = {}
    items = {}
    for key, case in config['cases'].items():
        _object(case, 'waveform case', ('drive_file', 'dt'))
        waveform = (path.parent/case['drive_file']).resolve()
        conditions = {
            'gs': {'directory': str(source), 'manifest_sha256': config['gs']['manifest_sha256']},
            'drive_file': str(waveform), 'dt': case['dt'], 'execution_mode': config['execution_mode'],
            'measure_electron_number': config['measure_electron_number'],
            'allow_unconverged_gs': config['allow_unconverged_gs'],
        }
        packet = read_case(structure, conditions, path.parent, sources)
        group = groups[len(items) % len(groups)]
        counts = _decomposition(options['decomposition'], len(group))
        if counts[1] > packet['orbital_capacity']:
            raise InputError('orbital rank count exceeds saved-GS TDDFT capacity')
        conditions['drive_file'] = 'A.dat'
        items[key] = {'material_id': config['material_id'], 'structure': structure,
                      'conditions': conditions, 'files': {'A.dat': waveform}}
    build = _read(Path(options['build_record']))
    SalmonExecutable(build['library'], build['sha256']).check_xc(record['xc'])
    dest = Path(directory).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=False)
    prepared = prepare_structure_batch(items, dest/'inputs')
    manifest = verify_structure_batch(prepared)['manifest_sha256']
    _write(dest/'run.json', {
        'input_directory': 'inputs', 'manifest_sha256': manifest,
        'group_sizes': config['group_sizes'], 'item_ids': None,
        'runner_factory': 'salmonpy.batch_tddft:saved_gs_group', 'runner_options': options,
    })
    return dest


def plot_responses(directory, output_directory, *, item_ids=None, title='Saved TDDFT responses',
                   dpi=150, manifest_sha256=None, observable='current'):
    """Plot saved currents/numbers only; never run a solver or assess convergence."""
    from .preparation import read_structure_batch_results, _write
    from .outputs import OutputArchive, read_research_record
    from .mpi_batch import _selected
    if observable not in ('current', 'dipole'):
        raise InputError('observable must select current or dipole')
    if type(dpi) is not int or dpi <= 0:
        raise InputError('dpi must be a positive integer')
    if not isinstance(title, str):
        raise InputError('title must be text')
    root = Path(directory).expanduser().resolve()
    target = Path(output_directory).expanduser().resolve()
    if target.exists():
        raise FileExistsError(target)
    summary = read_structure_batch_results(root, verify=False, manifest_sha256=manifest_sha256)
    selected = _selected(summary['report']['items'], item_ids)
    entries = {item['id']: item for item in summary['report']['items']}
    archives = []
    skipped = []
    common_units = None
    for key in selected:
        item = entries[key]
        record = summary['records'][key]
        if item['outcome'] != 'completed' or record is None:
            skipped.append({'id': key, 'reason': item['outcome']})
            continue
        asset = record['artifacts'].get('archive_manifest')
        if asset is None:
            skipped.append({'id': key, 'reason': 'no saved array archive'})
            continue
        record_path = root/item['record']
        read_research_record(record_path, verify=True, manifest_sha256=item['record_sha256'])
        archive = OutputArchive.open((record_path.parent/asset['path']).parent)
        specs = archive.arrays
        if 'time' not in specs or observable not in specs:
            skipped.append({'id': key, 'reason': 'time/'+observable+' arrays unavailable'})
            continue
        count = specs['time']['shape']
        if len(count) != 1 or specs[observable]['shape'] != [count[0], 3]:
            raise InputError('expected time[N] and '+observable+'[N,3]: '+key)
        if 'electron_number' in specs and specs['electron_number']['shape'] != count:
            raise InputError('expected electron_number[N]: '+key)
        units = archive.metadata.get('units', {})
        signature = (units.get('time'), units.get(observable))
        if common_units is not None and signature != common_units:
            raise InputError('selected vector/time units differ; no implicit conversion')
        common_units = signature
        archives.append((key, archive))
    # Import plotting only after input checks; importing this module is lightweight.
    import matplotlib.pyplot as plt
    from textwrap import fill
    target.mkdir(parents=True, exist_ok=False)
    figure = None
    if archives:
        figure, axes = plt.subplots(4, 1, sharex=True, figsize=(10, 11))
        try:
            for key, archive in archives:
                time = archive.array('time')
                values = archive.array(observable)
                units = archive.metadata.get('units', {})
                for component, label in enumerate('xyz'):
                    axes[component].plot(time, values[:, component], label=key)
                    unit_label = fill(units.get(observable, 'unit not recorded'), width=32)
                    symbol = 'j' if observable == 'current' else 'p'
                    axes[component].set_ylabel(symbol+label+'\n['+unit_label+']')
                if 'electron_number' in archive.arrays:
                    axes[3].plot(time, archive.array('electron_number'), label=key)
                axes[3].set_xlabel('time ['+units.get('time', 'unit not recorded')+']')
            for axis in axes:
                axis.grid(alpha=.3)
                if axis.lines:
                    axis.legend(fontsize=8)
            axes[3].set_ylabel('electron number')
            figure.suptitle(title+'\nSaved data; physical convergence is not assessed')
            figure.tight_layout()
            figure.savefig(target/'responses.png', dpi=dpi)
        finally:
            plt.close(figure)
    report = {
        'source_manifest_sha256': summary['manifest_sha256'],
        'observable': observable,
        'plotted': [key for key, archive in archives],
        'skipped': skipped,
        'electron_number_unavailable': [
            key for key, archive in archives if 'electron_number' not in archive.arrays],
        'figures': ['responses.png'] if archives else [],
        'calculation_started': False,
        'physical_convergence': 'not-assessed',
        'background_current': 'unchanged saved values',
    }
    _write(target/'report.json', report)
    return report
