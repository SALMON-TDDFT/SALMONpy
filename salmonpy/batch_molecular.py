"""Independent uniform-E or prepared-grid E/H molecular responses in caller-owned MPI batch groups."""
from pathlib import Path
import numpy as np
from .errors import InputError


def describe_gs(directory, input_file='input.inp'):
    """Inspect existing scalar molecular GS inputs/assets; never load a solver."""
    from types import SimpleNamespace
    from .ase import atoms_from_initial
    from .bands import _input_groups, _scalar
    from .isolated_tddft import _molecular_input_assets
    from .snapshots import _fingerprint
    root = Path(directory).expanduser().resolve(strict=True)
    relative = Path(input_file)
    if relative.is_absolute() or '..' in relative.parts:
        raise InputError('relative molecular GS input filename required')
    text = (root/relative).read_text(encoding='utf-8')
    groups = _input_groups(text)
    system = groups.get('system', '')
    xc = _scalar(groups.get('functional', ''), 'xc', '').lower()
    if (xc not in ('pz', 'b3lyp', 'b3lyp3', 'b3lyp5')
            or _scalar(system, 'yn_periodic', 'y').lower() != 'n'
            or _scalar(system, 'spin', 'unpolarized').lower() != 'unpolarized'
            or _scalar(system, 'yn_spinorbit', 'n').lower() != 'n'):
        raise InputError('retained molecular batches require isolated scalar PZ or B3LYP/VWN3/VWN5')
    for name in ('info.bin', 'occupation.bin', 'wfn.bin'):
        if not (root/'data_for_restart'/name).is_file():
            raise InputError('missing molecular GS restart record: '+name)
    atoms = atoms_from_initial(SimpleNamespace(_input=text, _snapshot=root))
    inventory = _molecular_input_assets(root)
    return {
        'directory': str(root),
        'input_file': str(relative),
        'inventory_sha256': _fingerprint((str(relative), inventory)),
        'atoms': atoms,
        'xc': xc,
        'states': int(_scalar(system, 'nstate')),
    }


def _grid_history(path):
    """Read the existing complete GridFieldSeries text format without a solver."""
    from .near_field import GridFieldSeries
    try:
        with Path(path).open(encoding='ascii') as stream:
            if stream.readline().strip() != 'SALMONPY_NEAR_GRID_V1':
                raise InputError('complete SALMONPY_NEAR_GRID_V1 history required')
            nx, ny, nz, count = map(int, stream.readline().split())
            if min(nx, ny, nz) < 2 or count < 3:
                raise InputError('at least two grid nodes per axis and three field frames required')
            geometry = np.array([float(v) for v in stream.readline().split()])
            if geometry.shape != (7,):
                raise InputError('grid center, molecular position and dt required')
            origin = np.array([float(v) for v in stream.readline().split()]).reshape(2, 3, 3)
            spacing = np.array([float(v) for v in stream.readline().split()])
            if stream.readline().strip() != 'E:au H:au bohr atomic_time vacuum':
                raise InputError('grid E/H must use vacuum atomic units')
            def checked_lines():
                for line in stream:
                    if line.startswith('#source_time_origin_au=') and float(line.split('=', 1)[1]) != 0:
                        raise InputError('molecular batch grid history must start at time zero')
                    yield line
            rows = np.loadtxt(checked_lines(), ndmin=2)
        if rows.shape != (count, 2*nx*ny*nz*3):
            raise InputError('grid frame count or field array size differs')
        fields = rows.reshape(count, 2, nz, ny, nx, 3)
        return GridFieldSeries(origin, spacing, np.arange(count)*geometry[6],
                               fields[:, 0], fields[:, 1], geometry[3:6], geometry[:3])
    except (ValueError, OSError) as error:
        raise InputError('invalid molecular grid history: '+str(error)) from error


def _check_grid_center(grid):
    """Match the necessary center-domain condition in Fortran grid_values.

    This does not infer the electronic grid, stencil halo or projector support.
    Every E/H component is sampled at molecule_position, the FDTD-coordinate
    point corresponding to the TDDFT-coordinate integration center.
    """
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        coordinate = (grid.molecule_position-grid.origin)/grid.spacing
    if not np.all(np.isfinite(coordinate)):
        raise InputError('molecular integration center has invalid grid coordinates')
    tolerance = 32*np.finfo(np.float64).eps*np.maximum(1., np.abs(coordinate))
    upper = np.asarray(grid.counts)-1
    if np.any(coordinate < -tolerance) or np.any(coordinate > upper+tolerance):
        raise InputError('molecular integration center is outside an E/H component grid; '
                         'enlarge or reposition the sampled field patch')


def read_case(structure, conditions, directory, sources):
    from .config import _object
    from .fields import FieldSamples
    from .ld import _positive
    _object(conditions, 'molecular response case', ('gs', 'dt'), ('drive_file', 'grid_file'))
    if ('drive_file' in conditions) == ('grid_file' in conditions):
        raise InputError('specify exactly one of drive_file or grid_file')
    _object(conditions['gs'], 'molecular GS', ('directory', 'input_file', 'inventory_sha256'))
    source = conditions['gs']
    root = (Path(directory)/source['directory']).expanduser().resolve()
    key = (str(root), source['input_file'], source['inventory_sha256'])
    if key not in sources:
        info = describe_gs(root, source['input_file'])
        if info['inventory_sha256'] != source['inventory_sha256']:
            raise InputError('molecular GS inventory checksum mismatch')
        sources[key] = info
    info = sources[key]
    expected = info['atoms']
    actual = structure.atoms
    if (actual.pbc.any() or not np.array_equal(actual.numbers, expected.numbers)
            or not np.allclose(actual.cell.array, expected.cell.array, rtol=0, atol=1e-8)
            or not np.allclose(actual.positions, expected.positions, rtol=0, atol=1e-8)):
        raise InputError('molecular batch geometry differs from source GS')
    dt = _positive(conditions['dt'], 'dt')
    if 'grid_file' in conditions:
        grid = _grid_history(Path(directory)/conditions['grid_file'])
        _check_grid_center(grid)
        if (not np.isclose(grid.times[1], dt, rtol=1e-12, atol=0.)
                or np.any(grid.E[0] != 0) or np.any(grid.H[0] != 0)):
            raise InputError('grid history requires matching dt and zero initial E/H')
        return {**info, 'dt': dt, 'grid': grid, 'key': key,
                'field_mode': 'grid_eh', 'steps': len(grid.times)-2}
    table = np.loadtxt(Path(directory)/conditions['drive_file'], ndmin=2)
    if table.shape[1] != 4:
        raise InputError('molecular drive requires time, E_x, E_y, E_z columns in atomic units')
    drive = FieldSamples(table[:, 0], table[:, 1:], 'E')
    dt = _positive(conditions['dt'], 'dt')
    if (drive.time[0] != 0 or np.any(drive.values[0] != 0)
            or not np.allclose(np.diff(drive.time), dt, rtol=1e-8, atol=dt*1e-12)):
        raise InputError('molecular drive requires zero initial time/E and uniform dt')
    return {**info, 'dt': dt, 'drive': drive, 'key': key,
            'field_mode': 'uniform_e', 'steps': len(drive.time)-1}


def _response(comm, packet, work):
    from .isolated_tddft import MolecularMPIController
    controller = MolecularMPIController(
        comm, solver_root=1, work_directory=work, dt=packet['dt'],
        max_steps=packet['steps'], decomposition=packet['decomposition'])
    try:
        observations = [controller.observables]
        if packet['field_mode'] == 'grid_eh':
            for n in range(1, packet['steps']+1):
                window = packet['grid'].window(step_index=n, dt=packet['dt'])
                observations.append(controller.step_grid_field(window, step_index=n))
        else:
            for E in packet['drive'].values[1:]:
                observations.append(controller.step(E))
        return observations
    finally:
        controller.close()


def _run_case(session, holder, structure, conditions, *, comm, item_id, material_id,
              input_directory, output_directory):
    packet = None
    error = None
    if comm.rank == 0:
        try:
            packet = read_case(structure, conditions, input_directory, holder['sources'])
            packet['decomposition'] = holder['decomposition']
            work = output_directory/'molecule'
            work.mkdir()
            from .near_field import NearFieldSeries
            if packet['field_mode'] == 'grid_eh':
                packet['grid'].write(work/'salmonpy-near-eh.dat')
            else:
                times = np.arange(packet['steps']+2)*packet['dt']
                zero = np.zeros((len(times), 1, 3))
                NearFieldSeries((0., 0., 0.), 1., 0, times, zero, zero).write(work/'salmonpy-near-eh.dat')
        except Exception as failure:
            error = str(failure)
    # Large field histories remain on the controller; electronic ranks read
    # the prepared file and receive existing step commands, not replicated arrays.
    grid = packet.get('grid') if packet is not None else None
    transmitted = {key: value for key, value in packet.items() if key != 'grid'} if packet else None
    error, packet = comm.bcast((error, transmitted), root=0)
    if comm.rank == 0 and grid is not None:
        packet['grid'] = grid
    if error is not None:
        raise InputError(error)
    work = output_directory/'molecule'
    error = None
    if comm.rank != 0:
        try:
            key = (packet['key'], material_id)
            if key != holder['key']:
                if holder['gs'] is not None:
                    holder['gs'].close()
                    holder['gs'] = None
                    holder['key'] = None
                holder['gs'] = session.load(packet['directory'], packet['input_file'], material_id=material_id)
                holder['key'] = key
        except Exception as failure:
            error = str(failure)
    errors = comm.allgather(error)
    if any(errors):
        raise InputError('molecular GS preparation failed: '+str(errors))
    observations = None
    try:
        if comm.rank == 0:
            observations = _response(comm, packet, work)
        else:
            holder['gs'].run_molecular_mpi(comm, controller_rank=0, work_directory=work)
    except BaseException:
        # A peer may be blocked inside the native command loop: never pretend the
        # ordinary batch callback error agreement can recover that failure.
        comm.Abort(1)
        raise
    if comm.rank != 0:
        return None
    from .outputs import save_arrays
    arrays = {
        'time': np.arange(packet['steps']+1)*packet['dt'] if packet['field_mode'] == 'grid_eh' else packet['drive'].time,
        'dipole': np.array([value.dipole for value in observations]),
        'electronic_change': np.array([value.electronic_change for value in observations]),
        'electron_number': np.array([value.electron_number for value in observations]),
    }
    units = {
        'time': 'atomic time',
        'dipole': 'charge dipole, atomic units',
        'electronic_change': 'change in electronic charge dipole, atomic units',
        'electron_number': 'electrons',
    }
    if packet['field_mode'] == 'uniform_e':
        arrays['electric_field'] = packet['drive'].values
        units['electric_field'] = 'atomic electric field'
    if all(value.internal_energy is not None for value in observations):
        arrays['internal_energy'] = np.array([value.internal_energy for value in observations])
        units['internal_energy'] = 'hartree'
    archive = save_arrays(output_directory/'response', arrays, metadata={
        'units': units,
        'material_id': material_id,
        'batch_item_id': item_id,
        'source_GS_inventory_sha256': packet['inventory_sha256'],
        'xc': packet['xc'],
        'background_subtracted': False,
        'field_mode': packet['field_mode'],
        'SCF_calls': 0,
        'dt': packet['dt'],
        'steps': len(observations)-1,
    })
    result = archive.research_record_data()
    result['cost'].update(mpi_ranks=comm.size, electronic_ranks=comm.size-1)
    return result


def saved_gs_group(*, comm, work_directory, build_record, decomposition, backend_options=None):
    """One controller plus a retained-GS electronic group; no nested launcher."""
    from contextlib import contextmanager, ExitStack
    from functools import partial
    from .examples.structure_batch_mpi import _decomposition, _gs_session
    if comm.size < 2:
        raise InputError('molecular batch group requires one controller and electronic ranks')
    layout = _decomposition(decomposition, comm.size-1)
    if layout[0] != 1:
        raise InputError('molecular batch requires k=1')
    @contextmanager
    def opened():
        solver = comm.Split(0 if comm.rank == 0 else 1, comm.rank)
        holder = {'sources': {}, 'gs': None, 'key': None, 'decomposition': layout}
        try:
            with ExitStack() as stack:
                session = None
                error = None
                if comm.rank != 0:
                    try:
                        session = stack.enter_context(_gs_session(
                            comm=solver, work_directory=work_directory, build_record=build_record,
                            decomposition=layout, backend_options=backend_options))
                    except Exception as failure:
                        error = str(failure)
                errors = comm.allgather(error)
                if any(errors):
                    raise InputError('molecular group initialization failed: '+str(errors))
                try:
                    yield partial(_run_case, session, holder)
                finally:
                    if holder['gs'] is not None:
                        holder['gs'].close()
        finally:
            solver.Free()
    return opened()


def _check_library(record, xc):
    """Check a build-time queried capability bound to the selected library hash."""
    from .fdtd import SalmonExecutable
    if xc == 'pz':
        capability = record.get('gs_abi', {}).get('molecular_pz_rt')
        if type(capability) is not int or capability != 1:
            raise InputError('PZ molecular batch requires a build with explicit PZ seed support')
    return SalmonExecutable(record['library'], record['sha256']).check_xc(xc)


def check_cases(config):
    """Inspect source/geometry/E or grid E/H/dt and compiled Libxc without MPI or CDLL."""
    from .preparation import _read, verify_structure_batch
    from .mpi_batch import _layout, _selected
    from .structure import StructureInput
    from .examples.structure_batch_mpi import _decomposition
    from .fdtd import SalmonExecutable
    groups = _layout(config['group_sizes'])
    root = Path(config['input_directory'])
    batch = verify_structure_batch(root, manifest_sha256=config['manifest_sha256'])
    selected = _selected(batch['record']['items'], config['item_ids'])
    items = {item['id']: item for item in batch['record']['items']}
    options = config['runner_options']
    record = _read(Path(options['build_record']))
    library = SalmonExecutable(record['library'], record['sha256'])
    sources = {}
    rows = []
    features = {}
    grid_history_seen = False
    for index, ranks in enumerate(groups):
        if len(ranks) < 2:
            raise InputError('each molecular group needs one controller and electronic ranks')
        layout = _decomposition(options['decomposition'], len(ranks)-1)
        if layout[0] != 1:
            raise InputError('isolated molecular decomposition requires k=1')
        for key in selected[index::len(groups)]:
            item = items[key]
            structure = StructureInput.from_file(root/item['structure'], format=item['format'])
            packet = read_case(structure, _read(root/item['conditions']), (root/item['structure']).parent, sources)
            grid_history_seen = grid_history_seen or packet['field_mode'] == 'grid_eh'
            if layout[1] > packet['states']:
                raise InputError('orbital rank count exceeds source molecular states')
            if packet['xc'] not in features:
                features[packet['xc']] = _check_library(record, packet['xc'])
            rows.append({'id': key, 'electronic_ranks': len(ranks)-1,
                         'steps': packet['steps']})
    return {
        'status': 'passed',
        'calculation_started': False,
        'solver_loaded': False,
        'cases': rows,
        'XC_checks': features,
        'not_checked': ['Molecular retained-GS ABI/MPI capability and physical convergence.']
        + (['Coverage of the full electronic grid, finite-difference halo and nonlocal-projector paths.']
           if grid_history_seen else []),
    }


def prepare_from_file(config_file, directory):
    """Snapshot references/structures/field files only; do not copy GS arrays."""
    from .config import _object
    from .preparation import _read, _write, prepare_structure_batch, verify_structure_batch
    from .structure import StructureInput
    path = Path(config_file).expanduser().resolve()
    config = _read(path)
    _object(config, 'molecular batch preparation', ('material_id', 'gs', 'runner_options', 'group_sizes', 'cases'))
    _object(config['gs'], 'molecular source', ('directory', 'input_file'), ('inventory_sha256',))
    source = dict(config['gs'])
    source['directory'] = str((path.parent/source['directory']).resolve())
    info = describe_gs(source['directory'], source['input_file'])
    if source.get('inventory_sha256', info['inventory_sha256']) != info['inventory_sha256']:
        raise InputError('source molecular GS checksum mismatch')
    source['inventory_sha256'] = info['inventory_sha256']
    structure = StructureInput.from_atoms(info['atoms'])
    options = dict(config['runner_options'])
    _object(options, 'molecular group options', ('build_record', 'decomposition'), ('backend_options',))
    options['build_record'] = str((path.parent/options['build_record']).resolve())
    if not isinstance(config['cases'], dict) or not config['cases']:
        raise InputError('cases must be a nonempty ID mapping')
    items = {}
    sources = {}
    for key, case in config['cases'].items():
        _object(case, 'molecular waveform case', ('dt',), ('drive_file', 'grid_file'))
        if ('drive_file' in case) == ('grid_file' in case):
            raise InputError('specify exactly one of drive_file or grid_file')
        field_key = 'grid_file' if 'grid_file' in case else 'drive_file'
        filename = 'grid-eh.dat' if field_key == 'grid_file' else 'E.dat'
        waveform = (path.parent/case[field_key]).resolve()
        conditions = {'gs': source, field_key: str(waveform), 'dt': case['dt']}
        read_case(structure, conditions, path.parent, sources)
        conditions[field_key] = filename
        items[key] = {
            'material_id': config['material_id'],
            'structure': structure,
            'conditions': conditions,
            'files': {filename: waveform},
        }
    target = Path(directory).expanduser().resolve()
    if target.exists():
        raise FileExistsError(target)
    # Validate layout/library before publishing the final campaign.
    from .mpi_batch import _layout
    from .examples.structure_batch_mpi import _decomposition
    from .fdtd import SalmonExecutable
    for ranks in _layout(config['group_sizes']):
        if len(ranks) < 2:
            raise InputError('one molecular controller plus electronic ranks required')
        layout = _decomposition(options['decomposition'], len(ranks)-1)
        if layout[0] != 1 or layout[1] > info['states']:
            raise InputError('molecular k=1 and supported orbital rank count required')
    build = _read(Path(options['build_record']))
    _check_library(build, info['xc'])
    target.mkdir(parents=True, exist_ok=False)
    prepared = prepare_structure_batch(items, target/'inputs')
    _write(target/'run.json', {
        'input_directory': 'inputs',
        'manifest_sha256': verify_structure_batch(prepared)['manifest_sha256'],
        'group_sizes': config['group_sizes'],
        'item_ids': None,
        'runner_factory': 'salmonpy.batch_molecular:saved_gs_group',
        'runner_options': options,
    })
    return target
