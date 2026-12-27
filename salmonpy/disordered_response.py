"""Prepare thermal optical requests; execute only through the explicit runner."""
from dataclasses import asdict
import hashlib
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from .errors import InputError

__all__ = ['prepare_disordered_response', 'verify_disordered_response', 'run_disordered_response',
           'collect_disordered_response', 'thermal_dielectric', 'save_thermal_dielectric']
_SCHEMA = 'salmonpy.thermal-response-conditions/1'


def _responses(dt, steps, amplitude):
    from .qe_phonons import _positive, _integer
    dt = _positive(dt, 'dt_au')
    steps = _integer(steps, 'response_steps', high=2**31-2)
    amplitude = _positive(amplitude, 'impulse_A_over_c')
    responses = []
    for axis, name in enumerate(('x', 'y', 'z')):
        endpoint = [0., 0., 0.]
        endpoint[axis] = amplitude
        responses.append({
            'axis': name,
            'dt_au': dt,
            'steps': steps,
            'initial_A_over_c': [0., 0., 0.],
            'endpoint_A_over_c': endpoint,
            'endpoint_policy': 'constant-after-initial-zero',
            'independent_GS_start': True,
            'integrated_E_au': [-x for x in endpoint],
        })
    return responses


def _match_potentials(reference, potentials, symbols, xc):
    from .qe_phonons import _xc, _sha
    from .dft import Pseudopotential
    from ase.data import chemical_symbols
    expected_xc = {'pz': 'pz', 'libxc_pz': 'pz', 'libxc_pbe': 'pbe'}
    if xc not in expected_xc or not isinstance(reference, dict):
        raise InputError('thermal optical preparation currently requires PZ or Libxc-PZ/PBE and phonon conditions')
    if _xc(reference.get('xc')) != expected_xc[xc]:
        raise InputError('SALMON XC differs from phonon XC')
    selected = reference.get('pseudopotentials')
    if not isinstance(selected, dict) or set(selected) != set(symbols):
        raise InputError('phonon pseudopotential identities must cover exactly the structure species')
    checked = {}
    for potential in potentials:
        if not isinstance(potential, Pseudopotential) or potential.suffix != '.upf':
            raise InputError('the thermal optical route requires the same NC-UPF bytes as QE')
        symbol = chemical_symbols[potential.atomic_number]
        if symbol not in selected or symbol in checked:
            raise InputError('exactly one potential for each phonon species required')
        identity = selected[symbol]
        if (not isinstance(identity, dict) or not _sha(identity.get('sha256'))
                or potential.sha256 != identity['sha256']):
            raise InputError('potential bytes differ from phonon reference: ' + symbol)
        header = ET.fromstring(potential.data).find('PP_HEADER')
        if (header.get('element', '').strip() != symbol
                or _xc(header.get('functional')) != expected_xc[xc]
                or potential.has_spin_orbit):
            raise InputError('UPF element/XC/scalar metadata differs from phonon conditions')
        checked[symbol] = potential.sha256
    if set(checked) != set(symbols):
        raise InputError('missing phonon species potential')
    return {'xc': expected_xc[xc], 'pseudopotentials': checked}


def _conditions(record):
    """Check exactly the emitted condition format and xyz impulse convention."""
    from .dft import SCFSettings
    from .config import _object
    if not isinstance(record, dict) or record.get('schema') != _SCHEMA:
        raise InputError('unsupported thermal response conditions')
    _object(record, 'thermal response conditions', (
        'schema', 'role', 'dft_settings', 'model_inputs', 'scf', 'dt_au', 'response_steps',
        'impulse_A_over_c', 'responses', 'phonon_reference', 'phonon_provenance', 'displacement_report',
        'gs_input', 'gs_input_sha256', 'potential_files', 'potential_local_channels', 'scope'))
    from ._qe_phonon_import import _check_qe_records
    from .qe_phonons import _xc
    provenance = record['phonon_provenance']
    if not isinstance(provenance, dict):
        raise InputError('phonon provenance mapping required')
    _check_qe_records(provenance)
    reference = record['phonon_reference']
    if (not isinstance(reference, dict) or not isinstance(reference.get('pseudopotentials'), dict)
            or not isinstance(record['potential_local_channels'], list)):
        raise InputError('invalid phonon potential reference')
    identities = provenance.get('pseudopotentials')
    if (not isinstance(identities, dict)
            or any(not isinstance(entry, dict) for entry in identities.values())
            or _xc(provenance.get('xc')) != reference.get('xc')
            or {name: entry.get('sha256') for name, entry in identities.items()}
            != reference.get('pseudopotentials')):
        raise InputError('phonon provenance differs from optical reference')
    try:
        expected = _responses(record['dt_au'], record['response_steps'], record['impulse_A_over_c'])
        if record['responses'] != expected:
            raise InputError('response directions, initial state or endpoint convention differs')
        if record['role'] not in ('pristine', 'displaced'):
            raise InputError('unknown thermal structure role')
        if not isinstance(record['dft_settings'], dict):
            raise InputError('DFT settings mapping required')
        if not isinstance(record['scf'], dict):
            raise InputError('SCF settings mapping required')
        SCFSettings(**record['scf'])
        if not isinstance(record['potential_files'], list) or not record['potential_files']:
            raise InputError('staged UPF list required')
    except (KeyError, TypeError) as error:
        raise InputError('incomplete thermal response conditions') from error
    return record


def prepare_disordered_response(model, displacements, directory, *, material_id,
                                pseudopotentials, dft_settings, scf=None,
                                dt_au, response_steps, impulse_A_over_c):
    """Stage one GS per structure, followed by three independent impulse requests.

    PhononModel.provenance must supply xc and pseudopotentials[symbol].sha256
    from QE or an explicitly recorded external phonon source. Identity checking
    does not certify that the source provenance is authentic or converged.
    All numerical selections are caller-owned; no QE/GS/TDDFT process starts.
    """
    from .ase import dft_from_atoms
    from .config import _copy_json, _identifier
    from .dft import SCFSettings
    from .preparation import prepare_dft, prepare_structure_batch
    from .structure import StructureInput
    from .thermal_disorder import PhononModel, Displacement
    if not isinstance(model, PhononModel):
        raise InputError('PhononModel required')
    _identifier(material_id, 'material_id')
    if not isinstance(displacements, dict) or not displacements or 'pristine' in displacements:
        raise InputError('nonempty displacement mapping required; pristine is reserved')
    settings = _copy_json(dft_settings)
    if not isinstance(settings, dict) or 'xc' not in settings:
        raise InputError('explicit DFT settings and XC required')
    scf = SCFSettings() if scf is None else scf
    if not isinstance(scf, SCFSettings):
        raise InputError('SCFSettings required')
    responses = _responses(dt_au, response_steps, impulse_A_over_c)
    potentials = tuple(pseudopotentials)
    from ._qe_phonon_import import _check_qe_records
    _check_qe_records(model.provenance)
    pristine = model.atoms
    reference = _match_potentials(model.provenance, potentials,
                                  pristine.get_chemical_symbols(), settings['xc'])
    structures = [('pristine', pristine, None)]
    for name, sample in displacements.items():
        _identifier(name, 'displacement ID')
        if not isinstance(sample, Displacement):
            raise InputError('displacements must contain Displacement objects')
        atoms = sample.atoms.copy()
        if (not np.array_equal(atoms.numbers, pristine.numbers)
                or not np.array_equal(atoms.pbc, pristine.pbc)
                or not np.allclose(atoms.cell, pristine.cell, rtol=0, atol=1e-10)
                or not np.array_equal(atoms.get_masses(), pristine.get_masses())):
            raise InputError('displaced species/order, cell, boundary or masses differ')
        if sample.report.get('provenance', {}).get('force_constants_sha256') != model.provenance['force_constants_sha256']:
            raise InputError('displacement phonon provenance differs from the model')
        structures.append((name, atoms, _copy_json(sample.report)))
    # Validate every calculation before reserving the destination or writing assets.
    calculations = [(name, atoms, report, dft_from_atoms(
        atoms, pseudopotentials=potentials, **settings)) for name, atoms, report in structures]
    dest = Path(directory).expanduser().absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.salmonpy-thermal-optics-', dir=dest.parent) as temp:
        items = {}
        for index, (name, atoms, report, calculation) in enumerate(calculations):
            gs = prepare_dft(calculation, Path(temp)/str(index), scf=scf, save_restart=True)
            potential_files = ['gs/'+calculation._pseudo_name(i) for i in range(len(potentials))]
            conditions = {
                'schema': _SCHEMA,
                'role': 'pristine' if name == 'pristine' else 'displaced',
                'dft_settings': settings,
                'model_inputs': {
                    'numbers': list(calculation.numbers),
                    'cell': calculation.cell.tolist(),
                    'fractional_positions': calculation.fractional_positions.tolist(),
                    'electrons': calculation.electrons,
                    'states': calculation.states,
                    'grid': list(calculation.grid),
                    'kmesh': list(calculation.kmesh),
                    'xc': calculation.xc,
                    'cval': calculation.cval,
                    'spin_orbit': calculation.spin_orbit,
                    'electronic_temperature': calculation.electronic_temperature,
                    'electronic_temperature_k': calculation.electronic_temperature_k,
                },
                'scf': asdict(scf),
                'dt_au': responses[0]['dt_au'],
                'response_steps': responses[0]['steps'],
                'impulse_A_over_c': float(impulse_A_over_c),
                'responses': responses,
                'phonon_reference': reference,
                'phonon_provenance': model.provenance,
                'displacement_report': report,
                'gs_input': 'gs/gs.inp',
                'gs_input_sha256': hashlib.sha256((gs/'gs.inp').read_bytes()).hexdigest(),
                'potential_files': potential_files,
                'potential_local_channels': [p.local_channel for p in potentials],
                'scope': 'prepared requests; no convergence, cost or optical validation inferred',
            }
            _conditions(conditions)
            items[name] = {
                'structure': StructureInput.from_atoms(atoms),
                'material_id': material_id,
                'conditions': conditions,
                'files': {'gs/'+p.relative_to(gs).as_posix(): p for p in gs.rglob('*') if p.is_file()},
            }
        return prepare_structure_batch(items, dest)


def verify_disordered_response(directory, *, manifest_sha256=None):
    """Read-only integrity/condition check; never invoke a calculation or callback."""
    from .preparation import verify_structure_batch, _read, _relative
    from .dft import Pseudopotential
    from ase.io import read
    from ase.data import atomic_numbers
    verified = verify_structure_batch(directory, manifest_sha256=manifest_sha256)
    root = Path(directory).expanduser().absolute()
    roles = []
    for item in verified['record']['items']:
        record = _conditions(_read(root/item['conditions']))
        roles.append(record['role'])
        parent = (root/item['structure']).parent
        assets = verified['record']['files']
        references = [record['gs_input'], *record['potential_files']]
        for name in references:
            _relative(name)
            if (parent/name).relative_to(root).as_posix() not in assets:
                raise InputError('thermal input reference is not inventoried')
        if hashlib.sha256((parent/record['gs_input']).read_bytes()).hexdigest() != record['gs_input_sha256']:
            raise InputError('thermal GS input checksum differs from the request')
        atoms = read(root/item['structure'], format='extxyz', parallel=False)
        pseudo_reference = record['phonon_reference']
        symbols = atoms.get_chemical_symbols()
        selected = []
        try:
            for name, channel in zip(record['potential_files'], record['potential_local_channels'], strict=True):
                data = (parent/name).read_bytes()
                header = ET.fromstring(data).find('PP_HEADER')
                selected.append(Pseudopotential(atomic_numbers[header.get('element').strip()], channel, '.upf', data))
        except (ValueError, KeyError, AttributeError, ET.ParseError) as error:
            raise InputError('invalid staged thermal potentials') from error
        reference = {'xc': pseudo_reference['xc'], 'pseudopotentials': {
            symbol: {'sha256': digest} for symbol, digest in pseudo_reference['pseudopotentials'].items()}}
        _match_potentials(reference, selected, symbols, record['dft_settings']['xc'])
        _calculation(record, parent)
    if roles.count('pristine') != 1 or len(roles) < 2:
        raise InputError('one pristine structure and at least one displacement required')
    return verified


def _calculation(record, directory):
    """Reconstruct exact DFT inputs from JSON, never rounded extxyz coordinates."""
    from .dft import DFT, Pseudopotential, SCFSettings
    from ase.data import atomic_numbers
    potentials = []
    for name, channel in zip(record['potential_files'], record['potential_local_channels'], strict=True):
        data = (directory/name).read_bytes()
        header = ET.fromstring(data).find('PP_HEADER')
        potentials.append(Pseudopotential(atomic_numbers[header.get('element').strip()], channel, '.upf', data))
    try:
        calculation = DFT(pseudopotentials=tuple(potentials), **record['model_inputs'])
        expected = calculation.input_text(SCFSettings(**record['scf']))
    except (TypeError, KeyError) as error:
        raise InputError('invalid exact thermal DFT model inputs') from error
    if expected.encode('utf-8') != (directory/record['gs_input']).read_bytes():
        raise InputError('thermal model settings do not reproduce the prepared GS input')
    return calculation


def run_disordered_response(directory, output_directory, *, executable,
                            threads=1, scf_timeout=600., response_timeout=300.,
                            existing_gs=None, item_ids=None, manifest_sha256=None,
                            stage='all', response_axes=('x', 'y', 'z')):
    """Explicit sequential GS/xyz execution using existing scalar DFT/TDDFT.

    No invocation from preparation or verification. Optional existing_gs maps
    item IDs to saved GS/1 directories with the same physical model and
    executable. SCF mixing/stopping settings may differ. Inputs remain unchanged; outputs and failed logs are retained.
    stage='gs' computes/reviews GS only; stage='response' requires saved GS for
    every selected item. response_axes selects independent direction jobs.
    Nonconvergence pauses that item's responses, not other independent items.
    """
    from .dft import GroundStateResult, SCFSettings, _review_scf
    from .fdtd import SalmonExecutable
    from .runtime import _hash
    from .qe_phonons import _integer, _positive
    from .preparation import _read, run_structure_batch
    from .fields import FieldSamples
    from .crystal import respond
    from .initial_states import _check_input
    if not isinstance(executable, SalmonExecutable):
        raise InputError('an explicitly selected SalmonExecutable is required')
    if _hash(executable.path) != executable.sha256:
        raise InputError('executable checksum mismatch')
    if stage not in ('all', 'gs', 'response'):
        raise InputError('stage must be all, gs or response')
    if stage == 'gs':
        axes = ()
    else:
        if not isinstance(response_axes, (list, tuple)):
            raise InputError('response_axes must list x, y or z')
        axes = tuple(response_axes)
        if (not axes or any(axis not in ('x', 'y', 'z') for axis in axes)
                or len(set(axes)) != len(axes)):
            raise InputError('response_axes must be nonempty unique directions from x, y, z')
    threads = _integer(threads, 'threads')
    scf_timeout = _positive(scf_timeout, 'scf_timeout')
    response_timeout = _positive(response_timeout, 'response_timeout')
    verified = verify_disordered_response(directory, manifest_sha256=manifest_sha256)
    root = Path(directory).expanduser().absolute()
    items = {item['id']: item for item in verified['record']['items']}
    selected = set(items) if item_ids is None else set(item_ids)
    if not selected or not selected <= items.keys():
        raise InputError('item_ids must select existing thermal items')
    existing_gs = {} if existing_gs is None else existing_gs
    if not isinstance(existing_gs, dict) or not existing_gs.keys() <= selected:
        raise InputError('existing_gs must map selected item IDs to saved GS directories')
    if stage == 'response' and set(existing_gs) != selected:
        raise InputError('response stage requires existing_gs for every selected item')
    reuse = {}
    for item_id, path in existing_gs.items():
        gs = GroundStateResult.open(path)
        item = items[item_id]
        request = _read(root/item['conditions'])
        calculation = _calculation(request, (root/item['structure']).parent)
        try:
            _check_input(calculation, gs.directory)
        except InputError as error:
            raise InputError('saved GS input differs from the thermal model: ' + item_id) from error
        manifest = _read(gs.directory/'ground-state.json')
        if manifest.get('executable_sha256') != executable.sha256 or not gs.restart_saved:
            raise InputError('saved GS executable/restart differs from the thermal request')
        reuse[item_id] = gs

    def runner(structure, conditions, *, item_id, material_id, input_directory, output_directory):
        calculation = _calculation(conditions, input_directory)
        gs = reuse.get(item_id)
        if gs is None:
            gs = calculation.run(executable, output_directory/'gs',
                                 scf=SCFSettings(**conditions['scf']), threads=threads,
                                 timeout=scf_timeout, save_restart=True)
        _review_scf(gs)
        result = gs.research_record_data(report_directory=output_directory/'scf-report')
        result.setdefault('results', {})
        result.setdefault('artifacts', {})
        result.setdefault('conditions', {})
        requests = [next(r for r in conditions['responses'] if r['axis'] == axis) for axis in axes]
        result['conditions']['thermal_execution'] = {
            'GS_reused': item_id in reuse,
            'threads': threads,
            'executable_sha256': executable.sha256,
            'stage': stage,
            'responses': requests,
        }
        result['results']['responses'] = {}
        result['results']['ground_state_directory'] = str(gs.directory)
        if stage == 'gs':
            return result
        with gs.tddft_initial_state(executable=executable, max_steps=conditions['response_steps'],
                                    threads=threads, timeout=response_timeout) as initial:
            for request in requests:
                axis = request['axis']
                steps = request['steps']
                # Array construction only; propagation uses the existing compiled backend.
                times = np.arange(steps+1, dtype=float)*request['dt_au']
                values = np.empty((steps+1, 3), dtype=float)
                values[0] = request['initial_A_over_c']
                values[1:] = request['endpoint_A_over_c']
                target = output_directory/('response-'+axis)
                response = respond(initial, FieldSamples(times, values, 'A'), output_directory=target)
                result['results']['responses'][axis] = {
                    'directory': str(target),
                    'samples': len(response.time),
                    'dt_au': response.dt,
                    'backend': response.backend,
                }
                result['artifacts']['response_'+axis+'_manifest'] = target/'manifest.json'
        return result

    return run_structure_batch(root, output_directory, runner=runner,
                               item_ids=sorted(selected), manifest_sha256=verified['manifest_sha256'])


_COLLECTION_SCHEMA = 'salmonpy.thermal-response-collection/1'


def collect_disordered_response(directory, runs, output_directory, *, manifest_sha256=None):
    """Copy validated direction histories into one self-contained output archive.

    Runs may be separate x/y/z jobs. No absent direction is zero-filled and no
    solver, GS loader or spectrum computation is invoked here. Source manifests
    are hash-linked; authentication and physical convergence are not inferred.
    """
    import os
    from .preparation import read_structure_batch_results, _read
    from .outputs import OutputArchive, save_arrays
    from .runtime import _hash
    checked = verify_disordered_response(directory, manifest_sha256=manifest_sha256)
    root = Path(directory).expanduser().absolute()
    dest = Path(output_directory).expanduser().absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if not isinstance(runs, (list, tuple)) or not runs:
        raise InputError('runs must be a nonempty list of thermal result directories')
    if dest == root or root.resolve() in dest.resolve().parents:
        raise InputError('collection outputs must be outside prepared inputs')
    items = {item['id']: item for item in checked['record']['items']}
    histories = {name: {} for name in items}
    gs_identity = {}
    sources = {}
    outcomes = []
    summaries = []

    def link(path):
        path = Path(path).resolve()
        name = os.path.relpath(path, dest)
        sources[name] = _hash(path)
        return name

    link(root/'structure-batch.json')
    for run in runs:
        run = Path(run).expanduser().resolve()
        result = read_structure_batch_results(run)
        report = result['report']
        if report.get('input_manifest_sha256') != checked['manifest_sha256']:
            raise InputError('thermal run refers to a different prepared batch')
        link(run/'batch-results.json')
        for saved in report['items']:
            item_id = saved['id']
            if item_id not in items or saved['material_id'] != items[item_id]['material_id']:
                raise InputError('thermal run material/item differs from prepared batch')
            record = result['records'][item_id]
            if record is not None:
                summaries.append({
                    'item_id': item_id,
                    'record': link(run/saved['record']),
                    'outcome': record['outcome'],
                    'convergence': record['convergence'],
                    'cost': record['cost'],
                    'scientific_assessment': record.get('scientific_assessment'),
                })
            if saved['outcome'] != 'completed':
                outcomes.append({'item_id': item_id, 'outcome': saved['outcome'], 'run': str(run)})
                continue
            requested = _read(root/items[item_id]['conditions'])
            if record['conditions'].get('requested') != requested:
                raise InputError('recorded thermal request differs from prepared conditions')
            recorded = record['conditions'].get('recorded')
            if not isinstance(recorded, dict) or not isinstance(recorded.get('thermal_execution'), dict):
                raise InputError('recorded thermal execution is missing')
            execution = recorded['thermal_execution']
            requests = execution.get('responses')
            if (not isinstance(requests, list)
                    or any(not isinstance(r, dict) or r.get('axis') not in ('x', 'y', 'z') for r in requests)):
                raise InputError('recorded thermal execution responses are missing')
            if (execution.get('stage') not in ('all', 'gs', 'response')
                    or (execution['stage'] == 'gs' and requests)
                    or (execution['stage'] != 'gs' and not requests)):
                raise InputError('recorded thermal stage differs from executed responses')
            outputs = record['results'].get('responses')
            if not isinstance(outputs, dict) or set(outputs) != {r.get('axis') for r in requests}:
                raise InputError('recorded response outputs differ from executed directions')
            record_path = run/saved['record']
            link(record_path)
            if not requests:
                continue
            gs = record['artifacts'].get('gs_manifest')
            if not isinstance(gs, dict):
                raise InputError('response records must retain their GS manifest identity')
            identity = gs['sha256']
            if item_id in gs_identity and gs_identity[item_id] != identity:
                raise InputError('directions for one structure use different GS manifests')
            gs_identity[item_id] = identity
            link(record_path.parent/gs['path'])
            for request in requests:
                axis = request.get('axis')
                if axis not in ('x', 'y', 'z') or request != requested['responses']['xyz'.index(axis)]:
                    raise InputError('executed direction differs from the prepared response')
                if axis in histories[item_id]:
                    raise InputError('duplicate thermal response direction: ' + item_id + '/' + axis)
                key = 'response_'+axis+'_manifest'
                reference = record['artifacts'].get(key)
                if not isinstance(reference, dict):
                    raise InputError('missing archived response manifest: ' + key)
                manifest = (record_path.parent/reference['path']).resolve()
                if manifest.name != 'manifest.json':
                    raise InputError('response artifact must name the opened archive manifest')
                archive = OutputArchive.open(manifest.parent)
                link(manifest)
                units = archive.metadata.get('units', {})
                if (units.get('time') != 'a.u.' or units.get('A') != 'Ac=A/c, a.u.'
                        or units.get('current') != 'electric (charge) current density, a.u.'):
                    raise InputError('thermal response archive units/conventions differ')
                time = archive.array('time')
                A = archive.array('A')
                current = archive.array('current')
                count = request['steps']+1
                expected_time = np.arange(count)*request['dt_au']
                if (time.shape != (count,) or A.shape != (count, 3) or current.shape != A.shape
                        or not np.allclose(time, expected_time, rtol=1e-10, atol=1e-12)):
                    raise InputError('thermal response sample count or time grid differs')
                if (not np.array_equal(A[0], request['initial_A_over_c'])
                        or not np.array_equal(A[1:], np.broadcast_to(request['endpoint_A_over_c'], (count-1, 3)))):
                    raise InputError('saved A/c differs from the prescribed impulse')
                histories[item_id][axis] = (time, A, current)
    arrays = {}
    rows = {}
    for index, (name, item) in enumerate(items.items()):
        axes = [axis for axis in 'xyz' if axis in histories[name]]
        row = {'material_id': item['material_id'], 'axes': axes,
               'conditions': _read(root/item['conditions']), 'GS_manifest_sha256': gs_identity.get(name)}
        if axes:
            time = histories[name][axes[0]][0]
            if any(not np.allclose(histories[name][axis][0], time, rtol=1e-10, atol=1e-12) for axis in axes):
                raise InputError('direction histories use different time grids')
            prefix = 'item_'+str(index)
            row.update(time_array=prefix+'_time', A_array=prefix+'_A', current_array=prefix+'_current')
            arrays[row['time_array']] = time
            arrays[row['A_array']] = np.stack([histories[name][axis][1] for axis in axes])
            arrays[row['current_array']] = np.stack([histories[name][axis][2] for axis in axes])
        rows[name] = row
    if not arrays:
        raise InputError('no completed thermal response histories to collect')
    return save_arrays(dest, arrays, metadata={
        'schema': _COLLECTION_SCHEMA, 'items': rows,
        'prepared_manifest_sha256': checked['manifest_sha256'],
        'source_files': sources, 'uncollected_outcomes': outcomes,
        'record_summaries': summaries,
        'cost_scope': 'Per-record source costs retained; reused GS costs may recur, so no total is inferred',
        'array_axes': 'direction, endpoint sample, Cartesian component',
        'units': {'time': 'a.u.', 'A': 'Ac=A/c, a.u.', 'current': 'electric (charge) current density, a.u.'},
        'restart_checkpoint': False,
        'scope': 'Copied response histories; not physical convergence, linearity or an ensemble average',
    })


def thermal_dielectric(collection, item_id, *, field_kind, subtract_initial_current=False,
                       window='none', drive_rtol=1e-8):
    """Three collected directions -> existing Fortran optical tensor conversion.

    Background current is retained by default; subtraction is an explicit option.
    Caller must identify the drive as total macroscopic field. E is the existing
    backward A/c difference on time[1:], paired with current at those endpoints.
    This discrete finite-time estimate still requires temporal/physical checks.
    """
    from .outputs import OutputArchive
    from .fields import FieldSamples
    from .analysis import dielectric_tensor
    if type(subtract_initial_current) is not bool:
        raise InputError('subtract_initial_current must be explicitly boolean')
    if field_kind != 'total':
        raise InputError('thermal dielectric analysis requires explicitly declared total macroscopic field')
    path = collection.directory if isinstance(collection, OutputArchive) else collection
    archive = OutputArchive.open(path)
    if not isinstance(archive.metadata, dict) or archive.metadata.get('schema') != _COLLECTION_SCHEMA:
        raise InputError('thermal response collection required')
    items = archive.metadata.get('items')
    if not isinstance(items, dict):
        raise InputError('thermal collection item index is missing')
    row = items.get(item_id)
    if not isinstance(row, dict) or row.get('axes') != ['x', 'y', 'z']:
        raise InputError('all three independent directions are required; missing directions are not zero')
    if any(not isinstance(row.get(key), str) for key in ('time_array', 'A_array', 'current_array')):
        raise InputError('thermal collection array references are missing')
    _conditions(row.get('conditions'))
    time = archive.array(row['time_array'])
    A = archive.array(row['A_array'])
    current = archive.array(row['current_array'])
    if time.ndim != 1 or A.shape != (3, len(time), 3) or current.shape != A.shape:
        raise InputError('thermal collection tensor axes/shapes differ')
    fields = np.stack([FieldSamples(time, run, 'A').electric_field().values for run in A])
    response = current[:, 1:].copy()
    if subtract_initial_current:
        response -= current[:, :1]
    return dielectric_tensor(time[1:], response, fields, current_convention='charge',
                             field_kind=field_kind, units='atomic_gaussian', window=window,
                             drive_rtol=drive_rtol, metadata={
                                 'item_id': item_id,
                                 'subtract_initial_current': subtract_initial_current,
                                 'electric_sample_placement': 'backward A/c difference at time[1:]; current at same endpoint indices',
                                 'prepared_manifest_sha256': archive.metadata['prepared_manifest_sha256'],
                             })


def save_thermal_dielectric(collection, item_id, directory, *, field_kind,
                            subtract_initial_current=False, window='none', drive_rtol=1e-8):
    """Save valid tensor frequencies and the byte-pinned collection record.

    This is an analysis archive, not a restart or convergence certificate. Invalid
    frequencies remain explicit in the full frequency mask; they are not zeros.
    Source record hashes establish correspondence, not authenticity.
    """
    import json
    from .outputs import OutputArchive, save_arrays
    path = collection.directory if isinstance(collection, OutputArchive) else collection
    root = Path(path)
    before = (root/'manifest.json').read_bytes()
    result = thermal_dielectric(root, item_id, field_kind=field_kind,
                                subtract_initial_current=subtract_initial_current,
                                window=window, drive_rtol=drive_rtol)
    if (root/'manifest.json').read_bytes() != before:
        raise InputError('thermal collection manifest changed during analysis')
    valid = result.valid.all(axis=(1, 2))
    if not valid.any():
        raise InputError('no valid complete tensor frequencies to save')
    return save_arrays(directory, {
        'omega': result.omega[valid],
        'epsilon': result.values[valid],
        'omega_all': result.omega,
        'valid_frequency': valid,
        'frequency_indices': np.flatnonzero(valid),
    }, metadata={
        'analysis_kind': 'thermal dielectric tensor',
        'item_id': item_id,
        'analysis': json.loads(json.dumps(dict(result.config))),
        'source_collection': {
            'text': before.decode('utf-8'),
            'sha256': hashlib.sha256(before).hexdigest(),
        },
        'units': {'omega': 'a.u.', 'epsilon': 'dimensionless'},
        'array_axes': {'epsilon': ['valid frequency', 'current component', 'drive component']},
        'restart_checkpoint': False,
        'scope': 'Finite-time response of one structure; no ensemble average or convergence certificate',
    })
