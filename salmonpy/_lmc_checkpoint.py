"""Internal fixed-layout LMC/field generations; no wire calls inside point views.

Only explicit persistence operations use the checkpoint broker/agreements.
The ordinary response broker and propagation communication stay unchanged.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import warnings

from .errors import InputError, RuntimeFailure
from .runtime import _hash
from ._lmc import (
    EndpointCheckpoint, EndpointWireClient, ProgramRootBroker,
    _BrokerEndpointFactory, _canonical_json, _scale_vectors,
    document_sha256,
)


def _asset(root, relative):
    name = Path(relative)
    if name.is_absolute() or '..' in name.parts or not name.parts:
        raise InputError('checkpoint path must be root-relative')
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise InputError('checkpoint path escapes shared storage')
    return path


def _entry(root, path):
    return {
        'path': path.relative_to(root).as_posix(),
        'sha256': _hash(path),
    }


def _agree(comm, error):
    errors = comm.allgather(error)
    if any(errors):
        raise InputError('LMC checkpoint: ' + str(errors))


@dataclass(frozen=True)
class CoupledLMCCheckpoint:
    root: str
    manifest_path: str
    checkpoint_id: str

    def read(self):
        root = Path(self.root).resolve(strict=True)
        raw = _asset(root, self.manifest_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.checkpoint_id:
            raise InputError('combined manifest bytes differ from checkpoint_id')
        manifest = json.loads(raw)
        if manifest.get('schema') != 'salmonpy.lmc-coupled/1':
            raise InputError('unsupported combined LMC checkpoint')
        if (type(manifest['generation']) is not int or manifest['generation'] < 1
                or type(manifest['step']) is not int or manifest['step'] < 1):
            raise InputError('combined generation and boundary must be positive integers')
        files = manifest['files']
        if not files or len({item['path'] for item in files}) != len(files):
            raise InputError('combined checkpoint needs unique component files')
        for item in files:
            path = _asset(root, item['path'])
            if _hash(path) != item['sha256']:
                raise InputError('combined component checksum differs')
        names = {item['path'] for item in files}
        local_directories = manifest['local_directories']
        if (len(local_directories) != len(set(local_directories))
                or any(name + '/response.json' not in names for name in local_directories)):
            raise InputError('local checkpoint records are missing or duplicated')
        keys = [tuple(item['key']) for item in manifest['endpoints']]
        if len(keys) != len(set(keys)):
            raise InputError('duplicate combined endpoint record')
        checksums = {item['path']: item['sha256'] for item in files}
        for endpoint in manifest['endpoints']:
            descriptor = endpoint['endpoint']
            relative_root = Path(descriptor['root'])
            if relative_root.is_absolute() or '..' in relative_root.parts:
                raise InputError('endpoint root must lie inside shared checkpoint storage')
            endpoint_root = (root / relative_root).resolve(strict=True)
            if not endpoint_root.is_relative_to(root):
                raise InputError('endpoint root escapes shared checkpoint storage')
            path = _asset(endpoint_root, descriptor['manifest_path'])
            name = path.relative_to(root).as_posix()
            if checksums.get(name) != descriptor['checkpoint_id']:
                raise InputError('endpoint manifest is not bound to the combined inventory')
            component = json.loads(path.read_bytes())
            if (component.get('schema') != 'lmc-manifest/1'
                    or component['generation'] != manifest['generation']
                    or component['boundary_step'] != manifest['step']
                    or endpoint['step'] != manifest['step']):
                raise InputError('endpoint generation or boundary differs from combined generation')
            for entry in (component['engine_files'] + component['field_state_files']
                          + component['extrapolation_history_files'] + [component['boundary_values']]):
                component_path = _asset(endpoint_root, entry['path']).relative_to(root).as_posix()
                if checksums.get(component_path) != entry['sha256']:
                    raise InputError('endpoint component is missing from combined inventory')
        return manifest


class LMCConnectionOwner:
    """Program-root connection slot; caller supplies accepted candidate opener.

    open_candidate() returns a separate client after DECLARE/load/ACCEPT, with
    the original human review. It must clean up its own partially opened handles
    if it raises. No connection/process is opened implicitly by this constructor.
    """
    def __init__(self, client, *, point_ids, engine_root, open_candidate):
        if not isinstance(client, EndpointWireClient) or client.state != 'READY':
            raise InputError('connection owner requires an approved READY client')
        if not callable(open_candidate):
            raise InputError('explicit accepted candidate opener required')
        self.active = client
        self.point_ids = tuple(point_ids)
        if (len(self.point_ids) != client._sites or not self.point_ids
                or len(set(self.point_ids)) != len(self.point_ids)):
            raise InputError('connection points differ from SETUP')
        self.engine_root = Path(engine_root).resolve(strict=True)
        self.open_candidate = open_candidate
        self.pending = None
        self.identity = document_sha256({
            'ground_state': client.preparation.report()['ground_state_id'],
            'sites': client.setup_request['sites'],
            'points': self.point_ids,
            'dt': client.setup_request['dt'],
            'c': client.setup_request['c'],
        })

    def record(self, client=None):
        client = self.active if client is None else client
        return {
            'point_ids': self.point_ids,
            'step': client.next_step,
            'dt': float.fromhex(client.setup_request['dt']['hex']),
            'c': client.setup_request['c']['value'],
            'identity': self.identity,
            'current': client._last_J,
            'A_wire': client._last_A,
        }

    def advance(self, step, point_ids, payload):
        if tuple(point_ids) != self.point_ids or step != self.active.next_step:
            raise InputError('connection ownership or advance boundary differs')
        c = self.active.setup_request['c']['value']
        self.active.advance(_scale_vectors(payload['A_over_c'], c).tolist())
        return self.record()

    def response(self, operation, step, point_ids, payload):
        """Live broker handler always resolves the current accepted connection."""
        if tuple(point_ids) != self.point_ids:
            raise InputError('response connection points differ')
        if operation == 'setup':
            return self.record()
        if operation == 'advance':
            return self.advance(step, point_ids, payload)
        if operation == 'status':
            return self.active.status()
        if operation == 'finalize':
            self.active.finalize()
            return None
        raise InputError('unsupported live response operation')

    def persistence(self, operation, step, point_ids, payload):
        if tuple(point_ids) != self.point_ids:
            raise InputError('checkpoint connection points differ')
        if operation == 'save':
            if self.active.next_step != step:
                raise InputError('external save boundary differs')
            checkpoint = self.active.save_checkpoint(self.engine_root, payload['generation'])
            shared = Path(payload['root']).resolve(strict=True)
            record = self.record()
            record['endpoint'] = {
                'root': self.engine_root.relative_to(shared).as_posix(),
                'manifest_path': checkpoint.manifest_path,
                'checkpoint_id': checkpoint.checkpoint_id,
            }
            return record
        if operation == 'restore':
            if self.pending is not None:
                raise InputError('connection already has a restore candidate')
            self.pending = self.open_candidate()
            descriptor = payload['endpoint']
            shared = Path(payload['root']).resolve(strict=True)
            engine_root = (shared / descriptor['root']).resolve(strict=True)
            if not engine_root.is_relative_to(shared) or engine_root != self.engine_root:
                raise InputError('restore engine root differs from the registered connection')
            self.pending.restore_checkpoint(EndpointCheckpoint(
                str(engine_root), descriptor['manifest_path'], descriptor['checkpoint_id'],
            ))
            record = self.record(self.pending)
            if (record['step'] != step
                    or self.pending.preparation.report()['ground_state_id'] != self.active.preparation.report()['ground_state_id']
                    or any(self.pending.setup_request[key] != self.active.setup_request[key]
                           for key in ('sites', 'dt', 't0', 'c', 'field_input', 'response_times', 'polarization_directions'))):
                raise InputError('restored external boundary or connection identity differs')
            return record
        if operation == 'finalize':
            if self.pending is not None:
                self.pending.finalize()
                self.pending = None
            return None
        raise InputError('unsupported persistence operation')


def _signature(coupled):
    response = coupled.response
    phase = response._response_phase
    if (response.closed or response.failed or coupled.step_index != response.step_index
            or phase is None or phase.broker.closed or phase.broker.failed):
        raise InputError('live synchronized LMC response required')
    covered = {point for slot in phase.broker.slots for point in slot.point_ids}
    if covered != set(response.context.plan.point_ids):
        raise InputError('first LMC checkpoint strategy requires all response points to be LMC')
    if any(factory._staged is not None or factory._consumed
           or factory.step_index != response.step_index for factory in phase.factories.values()):
        raise InputError('finish all response phases before checkpointing')
    if coupled.field is not None:
        if coupled.field.step_index != coupled.step_index * coupled.field_steps:
            raise InputError('field and electronic boundaries differ')
    return {
        'groups': [asdict(group) for group in response.context.plan.groups],
        'slots': [asdict(slot) for slot in phase.broker.slots],
        'identities': sorted((list(key), value) for key, value in phase._identities.items()),
        'dt': response.dt,
        'field_steps': coupled.field_steps,
        'policy': coupled.current_policy,
        'execution_mode': response.execution_mode,
    }


def coupled_checkpoint(coupled, *, comm, connections, storage_root,
                       generation=None, checkpoint=None, after_stage=None, before_publish=None):
    """Save, or stage and restore, one fixed-layout generation collectively.

    connections is the root-only mapping of broker keys to LMCConnectionOwner.
    A separate persistence broker prevents a rejected candidate from invalidating
    the active response broker. after_stage is an explicit fault/inspection hook
    called on every rank after staging and before the ready decision. It must
    not mutate live states or enter unmatched communication.
    """
    from mpi4py import MPI
    from .coupled import _MolecularFieldDisk
    from .material_response import _StepAdapter
    from ._direct_response import checkpoint_response_A, local_material_rows
    import numpy as np
    restoring = checkpoint is not None
    response = coupled.response
    phase = response._response_phase
    root = None
    signature = None
    checkpoint_record = None
    error = None
    try:
        signature = _signature(coupled)
        if restoring:
            if not isinstance(checkpoint, CoupledLMCCheckpoint):
                raise InputError('combined checkpoint descriptor required')
            checkpoint_record = asdict(checkpoint)
        if comm.Compare(response.context._error_comm) not in (MPI.IDENT, MPI.CONGRUENT):
            raise InputError('checkpoint communicator differs from the host context')
        root = Path(storage_root).resolve(strict=True)
        if not restoring and (type(generation) is not int or generation < 1 or coupled.step_index < 1):
            raise InputError('save requires a positive generation and accepted boundary')
        if comm.rank == 0:
            if set(connections) != {slot.key for slot in phase.broker.slots}:
                raise InputError('checkpoint connections differ from the response registry')
            if len({id(owner.active) for owner in connections.values()}) != len(connections):
                raise InputError('connections must own independent engine states')
            for slot in phase.broker.slots:
                owner = connections[slot.key]
                if owner.identity != phase._identities[slot.key] or owner.point_ids != slot.point_ids:
                    raise InputError('checkpoint owner identity differs from the response binding')
                handler = phase.broker._handlers[slot.key]
                if (getattr(handler, '__self__', None) is not owner
                        or getattr(handler, '__func__', None) is not LMCConnectionOwner.response):
                    raise InputError('live broker must resolve the registered connection owner')
        elif connections:
            raise InputError('only code-local root owns external checkpoint connections')
    except Exception as exc:
        error = str(exc)
    declarations = comm.allgather((error, str(root), signature, restoring, generation,
                                  checkpoint_record))
    if any(item[0] for item in declarations) or any(item[1:] != declarations[0][1:] for item in declarations):
        raise InputError('checkpoint admission differs across ranks: ' + str(declarations))
    handlers = {key: owner.persistence for key, owner in connections.items()} if comm.rank == 0 else None
    broker = ProgramRootBroker(comm, phase.broker.slots, handlers=handlers)
    def exchange(operation, step, requests):
        result = None
        failure = None
        try:
            result = broker.exchange(operation, step, requests)
        except Exception as exc:
            failure = str(exc)
        _agree(comm, failure)
        return result

    local_slots = tuple(slot for slot in broker.slots if slot.owner == comm.rank)
    owned = {slot.key: {} for slot in local_slots}
    candidate = None
    published = False
    error = None
    try:
        if not restoring:
            directory = root / f'coupled-gen-{generation:04d}'
            try:
                if comm.rank == 0:
                    directory.mkdir()
            except Exception as exc:
                error = str(exc)
            _agree(comm, error)
            remote = exchange('save', coupled.step_index, {
                key: {'generation': generation, 'root': str(root)} for key in owned
            })
            group_remote = response.context.solver_comm.bcast(
                remote if response.context.is_leader else None, root=0,
            )
            try:
                for key, factory in phase.factories.items():
                    endpoint = group_remote[key]
                    if (endpoint['identity'] != phase._identities[key]
                            or not np.array_equal(factory._current, endpoint['current'])
                            or not np.array_equal(_scale_vectors(factory._A, endpoint['c']), endpoint['A_wire'])):
                        raise InputError('saved external state differs from accepted proxy')
            except Exception as exc:
                error = str(exc)
            _agree(comm, error)
            disk = None if coupled.field is None else _MolecularFieldDisk(coupled.field)
            local = directory / f'rank-{comm.rank}'
            record = None
            try:
                local.mkdir()
                if disk is not None:
                    disk.save(local)
                record = {
                    'step': coupled.step_index,
                    'response_A': checkpoint_response_A(response).tolist(),
                    'history': coupled.export_history(),
                    'field_identity': None if disk is None else disk.identity,
                    'factories': [
                        {'key': list(key), 'A': factory._A.tolist(), 'J': factory._current.tolist()}
                        for key, factory in phase.factories.items()
                    ],
                }
                (local / 'response.json').write_text(_canonical_json(record), encoding='utf-8')
            except Exception as exc:
                error = str(exc)
            _agree(comm, error)
            groups = comm.gather(list(remote.items()), root=0)
            result = None
            try:
                if comm.rank == 0:
                    endpoints = [
                        {'key': list(key), **value}
                        for group in groups for key, value in group
                    ]
                    files = [_entry(root, path) for path in sorted(directory.rglob('*')) if path.is_file()]
                    for endpoint in endpoints:
                        descriptor = endpoint['endpoint']
                        endpoint_root = (root / descriptor['root']).resolve(strict=True)
                        owner = connections[tuple(endpoint['key'])]
                        manifest, _ = EndpointCheckpoint(
                            str(endpoint_root), descriptor['manifest_path'], descriptor['checkpoint_id'],
                        ).read(owner.active.validate)
                        files.append(_entry(root, endpoint_root / descriptor['manifest_path']))
                        for item in (manifest['engine_files'] + manifest['field_state_files']
                                     + manifest['extrapolation_history_files'] + [manifest['boundary_values']]):
                            files.append(_entry(root, _asset(endpoint_root, item['path'])))
                    if before_publish is not None:
                        before_publish()
                    manifest = {
                        'schema': 'salmonpy.lmc-coupled/1',
                        'generation': generation,
                        'step': coupled.step_index,
                        'signature': signature,
                        'endpoints': endpoints,
                        'local_directories': [f'{directory.name}/rank-{rank}' for rank in range(comm.size)],
                        'files': files,
                    }
                    raw = (_canonical_json(manifest) + '\n').encode('utf-8')
                    pending = directory / 'manifest.pending'
                    import os
                    with pending.open('xb') as stream:
                        stream.write(raw)
                        stream.flush()
                        os.fsync(stream.fileno())
                    digest = hashlib.sha256(raw).hexdigest()
                    check = CoupledLMCCheckpoint(str(root), pending.relative_to(root).as_posix(), digest)
                    check.read()
                    (directory / 'manifest.json.sha256').write_text(digest + '\n', encoding='ascii')
                    pending.replace(directory / 'manifest.json')
                    result = CoupledLMCCheckpoint(str(root), f'{directory.name}/manifest.json', digest)
            except Exception as exc:
                error = str(exc)
            _agree(comm, error)
            return comm.bcast(result, root=0)

        manifest = None
        try:
            if not isinstance(checkpoint, CoupledLMCCheckpoint) or Path(checkpoint.root).resolve() != root:
                raise InputError('matching shared checkpoint storage required')
            if comm.rank == 0:
                manifest = checkpoint.read()
        except Exception as exc:
            error = str(exc)
        _agree(comm, error)
        manifest = comm.bcast(manifest, root=0)
        if _canonical_json(manifest['signature']) != _canonical_json(signature):
            raise InputError('combined checkpoint MPI/model/field policy differs')
        step = manifest['step']
        endpoint_records = {tuple(item['key']): item for item in manifest['endpoints']}
        if (set(endpoint_records) != {slot.key for slot in broker.slots}
                or len(manifest['local_directories']) != comm.size):
            raise InputError('combined endpoint registry or rank records differ')
        local = root / manifest['local_directories'][comm.rank]
        factories = {}
        states = {}
        adapters = {}
        history = None
        response_A = None
        disk = None if coupled.field is None else _MolecularFieldDisk(coupled.field)
        try:
            record = json.loads((local / 'response.json').read_text(encoding='utf-8'))
            if record['step'] != step or (None if disk is None else disk.identity) != record['field_identity']:
                raise InputError('local boundary or field identity differs')
            history = coupled._prepare_history(record['history'], response_step=step,
                                               field_step=None if disk is None else step * coupled.field_steps)
            if disk is not None:
                current = history[1]
                rows = coupled.field.current_rows
                checked_rows = range(len(current)) if rows is None else rows
                values_by_point = {point: item['current'][row]
                                   for item in manifest['endpoints']
                                   for row, point in enumerate(item['point_ids'])}
                for offset, row in enumerate(checked_rows):
                    index = offset if coupled.current_rows is not None else row
                    if not np.array_equal(current[index], values_by_point[response.context.plan.point_ids[row]]):
                        raise InputError('scheduler current differs from saved endpoint response')
            def vectors(value):
                if response._A.shape == (0, 3) and value == []:
                    return np.empty((0, 3))
                return _scale_vectors(value, 1.)
            saved_A = vectors(record['response_A'])
            response_A = local_material_rows(response, saved_A)
            if response_A.shape != response._A.shape:
                raise InputError('saved response field shape differs')
            if disk is not None and response.context.is_leader:
                wrapper = json.loads((local / 'wrapper.json').read_text(encoding='utf-8'))
                field_A = vectors(wrapper['A'])
                field_E = vectors(wrapper['E'])
                if coupled.current_rows is not None and not hasattr(coupled.field, '_port_peers'):
                    field_A = field_A[coupled.current_rows]
                    field_E = field_E[coupled.current_rows]
                expected_A = field_A
                if coupled.current_policy == 'linear-extrapolation':
                    expected_A = coupled._mix(field_A, field_E, history[3], .5 * coupled.field_dt)
                if not np.array_equal(expected_A, response_A):
                    raise InputError('field integral and electronic field history differ')
            saved = {tuple(item['key']): item for item in record['factories']}
            if len(saved) != len(record['factories']) or set(saved) != set(phase.factories):
                raise InputError('saved proxy ownership differs')
            for key, previous in phase.factories.items():
                item = saved[key]
                A = _scale_vectors(item['A'], 1.)
                current = _scale_vectors(item['J'], 1.)
                remote = endpoint_records[key]
                if (remote['step'] != step or remote['identity'] != phase._identities[key]
                        or tuple(remote['point_ids']) != previous.point_ids
                        or A.shape != previous._A.shape or current.shape != previous._current.shape
                        or not np.array_equal(current, remote['current'])):
                    raise InputError('restored endpoint differs from local proxy checkpoint')
                # Validated endpoint A is compared with the saved wire value at its owner.
                if (remote['A_wire'] != endpoint_records[key]['A_wire']
                        or not np.array_equal(_scale_vectors(A, remote['c']), remote['A_wire'])):
                    raise InputError('restored retained field differs from the saved endpoint')
                factory = _BrokerEndpointFactory(previous.point_ids, response.dt, current)
                factory._A = A
                factory.step_index = step
                factory._initial_current = previous._initial_current.copy()
                factories[key] = factory
                for row, point in enumerate(previous.point_ids):
                    if not np.array_equal(A[row], saved_A[list(response.context.plan.point_ids).index(point)]):
                        raise InputError('proxy field differs from saved response field')
                    view = factory.new_state(point)
                    states[point] = view
                    adapter = _StepAdapter(view)
                    adapter.A = A[row].copy()
                    adapters[point] = adapter
            if set(states) != set(response.states):
                raise InputError('restored point set differs')
        except Exception as exc:
            error = str(exc)
        _agree(comm, error)
        restored = exchange('restore', step, {
            key: {'root': str(root), 'endpoint': endpoint_records[key]['endpoint']} for key in owned
        })
        restored = response.context.solver_comm.bcast(
            restored if response.context.is_leader else None, root=0,
        )
        try:
            for key in factories:
                expected = endpoint_records[key]
                actual = restored[key]
                for name in ('point_ids', 'step', 'dt', 'c', 'identity', 'current', 'A_wire'):
                    if _canonical_json(actual[name]) != _canonical_json(expected[name]):
                        raise InputError('restored endpoint metadata differs: ' + name)
        except Exception as exc:
            error = str(exc)
        _agree(comm, error)
        try:
            if disk is not None:
                candidate = disk.stage(local)
        except Exception as exc:
            error = str(exc)
        _agree(comm, error)
        try:
            if candidate is not None and candidate.step_index != step * coupled.field_steps:
                raise InputError('staged field optical counter differs')
            if candidate is not None:
                candidate.prepare_publish()
            if after_stage is not None:
                after_stage()
        except Exception as exc:
            error = str(exc)
        _agree(comm, error)
        # From here only prepared native publication and local assignments occur.
        # Fatal native allocation/process/MPI failures have the same limits as the
        # existing protected native restore path.
        publication_error = None
        try:
            if candidate is not None:
                candidate.commit()
        except Exception as exc:
            publication_error = str(exc)
        publication_errors = comm.allgather(publication_error)
        if any(publication_errors):
            response.failed = True
            published = True  # Do not claim rollback after a prepared publication failure.
            exchange('finalize', coupled.step_index, owned)
            raise RuntimeFailure('prepared native publication failed; preservation not guaranteed: ' + str(publication_errors))
        retired = []
        if comm.rank == 0:
            for owner in connections.values():
                retired.append(owner.active)
                owner.active = owner.pending
                owner.pending = None
        old_factories = phase.factories
        phase.factories = factories
        response.states = states
        response._adapters = adapters
        response._group_factories = {key[1]: factory for key, factory in factories.items()}
        response._A = response_A
        response.step_index = step
        coupled.step_index = step
        _, current, previous, initial = history
        if coupled.field is not None:
            coupled.J = current
            coupled._previous_J = previous
            coupled._initial_E = initial
            coupled.field_current = current.copy()
        published = True
        for factory in old_factories.values():
            factory.close()
        for client in retired:
            try:
                client.finalize()
            except Exception as exc:
                warnings.warn('retired LMC connection cleanup failed: ' + str(exc), RuntimeWarning)
        if candidate is not None:
            candidate.finish()
        return step
    except Exception as original:
        if restoring and not published:
            cleanup_error = None
            try:
                if candidate is not None:
                    candidate.discard()
            except Exception as exc:
                cleanup_error = str(exc)
            cleanup_errors = comm.allgather(cleanup_error)
            # Even if native cleanup failed, every root must release remote
            # candidates rather than leaving another rank waiting for a phase.
            exchange('finalize', coupled.step_index, owned)
            if any(cleanup_errors):
                response.failed = True
                raise RuntimeFailure('checkpoint candidate cleanup failed: ' + str(cleanup_errors)) from original
        raise
    finally:
        broker.close()
