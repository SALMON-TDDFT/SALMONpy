"""Internal LMC admission, endpoint callbacks, and explicit MPI broker routing.

Schema/semantic validators and remote-engine callbacks are explicitly supplied;
no second schema language or MDI wire implementation lives here. Imports and
metadata inspection do not initialize MPI/MDI, load native libraries, launch
subprocesses, or approve a GS. ProgramRootBroker explicitly duplicates a caller
communicator. Endpoint construction reuses a validated calculation library.
The public host-side facade is salmonpy.lmc; protocol framing and validators
remain explicit provider responsibilities.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
import math

from .errors import InputError


@dataclass(frozen=True)
class Declaration:
    _json: str

    @classmethod
    def read(cls, document, *, validate):
        if not callable(validate):
            raise InputError('an agreed schema validator is required')
        try:
            encoded = json.dumps(document, allow_nan=False, sort_keys=True)
            detached = json.loads(encoded)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InputError(f'invalid declaration JSON: {exc}') from None
        errors = validate(detached)
        if not isinstance(errors, (list, tuple)):
            raise InputError('schema validator must return a sequence of errors')
        if errors:
            raise InputError('schema validation failed: ' + '; '.join(map(str, errors)))
        # Retain the submitted data, not mutable references owned by the validator.
        return cls(encoded)

    def to_dict(self):
        return json.loads(self._json)

    def check(self, *, sites=1, restart=False, retry=False, required=(),
              speed_of_light=137.035999084):
        """Check the deliberately narrow endpoint, cell-average A -> j route."""
        if type(sites) is not int or sites < 1:
            raise InputError('sites must be a positive integer')
        if type(restart) is not bool or type(retry) is not bool:
            raise InputError('restart and retry must be boolean')
        if retry:
            raise InputError('in-process retry is unsupported by LMC version 1')
        if isinstance(required, str) or not isinstance(required, (tuple, list)):
            raise InputError('required capabilities must be a sequence')
        if any(not isinstance(item, str) for item in required):
            raise InputError('required capabilities must be strings')
        if isinstance(speed_of_light, bool) or not isinstance(speed_of_light, (int, float)):
            raise InputError('speed of light must be positive and finite')
        if not math.isfinite(speed_of_light) or speed_of_light <= 0:
            raise InputError('speed of light must be positive and finite')
        d = self.to_dict()
        try:
            if (d['schema'] != 'lmc-declaration/1' or d['profile_version'] != '1.0'
                    or d['role'] != 'matter' or 'T1' not in d['coupling_types']):
                raise InputError('unsupported LMC declaration/profile')
            units = d['units']
            if units['system'] != 'hartree-atomic-gaussian':
                raise InputError('LMC requires Hartree atomic Gaussian units')
            c = units['c']['value']
            if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c):
                raise InputError('invalid speed of light')
            if abs(c - speed_of_light) > 1e-12 * speed_of_light:
                raise InputError('speed of light differs from the host')
            physics = d['physics']
            expected = {
                'gauge': 'velocity',
                'field_scale': 'macroscopic',
                'engine_induced_field': 'none',
                'response_normalization': 'cell-average',
                'frame': [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            }
            for key, value in expected.items():
                if physics[key] != value:
                    raise InputError(f'unsupported LMC physics: {key}')
            if (d['quantities']['receives'] != ['vector_potential']
                    or d['quantities']['returns'] != ['charge_current_density']):
                raise InputError('endpoint vector potential and physical charge current required')
            timing = d['time']
            if (timing['field_input'] != {'kind': 'samples', 'samples': ['1']}
                    or timing['response_times'] != ['1']):
                raise InputError('only one endpoint field and endpoint response are supported')
            rule = timing['internal_field_rule']
            if (rule['uses_previous_endpoint'] is not True
                    or rule['interpolation'] not in ('linear', 'piecewise-constant-start',
                                                      'piecewise-constant-midpoint')):
                raise InputError('unsupported internal field interpolation')
            if timing['t0'] not in ('any', 'zero-only') or timing['initial_field'] not in ('any', 'zero-only'):
                raise InputError('unsupported initial time/field declaration')
            needed = {'prepare:load', 'samples'} | set(required)
            if sites > 1:
                needed.add('multi-site')
            if restart:
                needed.add('restart:new-job')
                if d['restart_level'] != 'new-job':
                    raise InputError('new-job restart is unavailable')
            missing = needed - set(d['capabilities'])
            if missing:
                raise InputError(f'missing capabilities: {sorted(missing)}')
            if sites > d['sites']['max_sites'] or 'cell-average' not in d['sites']['sampling']:
                raise InputError('unsupported site count or cell-average sampling')
        except (KeyError, TypeError) as exc:
            raise InputError(f'incomplete declaration after schema validation: {exc}') from None

    def check_fresh_origin(self, *, t0, initial_A):
        """First-route restriction for fresh starts only, never restored A_k."""
        try:
            values = (t0, *initial_A)
        except TypeError:
            raise InputError('fresh initial A must have three components') from None
        if len(values) != 4 or any(
            isinstance(v, bool) or not isinstance(v, (int, float))
            or not math.isfinite(v) or v != 0 for v in values
        ):
            raise InputError('fresh route requires t0=0 and A0=(0,0,0)')


@dataclass(frozen=True)
class PointMap:
    pairs: tuple
    cell_volumes: tuple
    field_volumes: tuple

    @classmethod
    def create(cls, point_ids, site_ids, *, cell_volumes, field_volumes):
        points = tuple(point_ids)
        names = tuple(site_ids)
        if (not points or len(points) != len(names)
                or any(type(p) is not int or p < 0 for p in points)
                or any(not isinstance(name, str) or not name for name in names)
                or len(set(points)) != len(points) or len(set(names)) != len(names)):
            raise InputError('point IDs and external site IDs must form a nonempty bijection')
        volumes = []
        for values in (cell_volumes, field_volumes):
            values = tuple(values)
            if len(values) != len(points) or any(
                isinstance(v, bool) or not isinstance(v, (int, float))
                or not math.isfinite(v) or v <= 0 for v in values
            ):
                raise InputError('volumes must be finite and positive for every point')
            volumes.append(values)
        return cls(tuple(zip(points, names)), *volumes)


def _canonical_json(document):
    try:
        return json.dumps(document, sort_keys=True, ensure_ascii=False,
                          separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError(f'invalid LMC JSON: {exc}') from None


def document_sha256(document):
    """LMC canonical document hash; not the raw-byte checkpoint identifier."""
    import hashlib
    return hashlib.sha256(_canonical_json(document).encode('utf-8')).hexdigest()


def ground_state_id(description, bundle, gs_files):
    """Identity of the declared description and relative asset names/hashes."""
    return document_sha256({
        'format': 'lmc-gs-id/1',
        'description': description,
        'bundle': sorted([[f['path'], f['sha256']] for f in bundle]),
        'gs_files': sorted([[f['path'], f['sha256']] for f in gs_files]),
    })


def _validate_record(document, name, validate):
    if not callable(validate):
        raise InputError('an agreed schema validator is required')
    errors = validate(json.loads(_canonical_json(document)), name)
    if not isinstance(errors, (list, tuple)):
        raise InputError('schema validator must return a sequence of errors')
    if errors:
        raise InputError('schema validation failed: ' + '; '.join(map(str, errors)))


@dataclass(frozen=True)
class PreparedGroundState:
    _request_json: str
    _report_json: str

    @classmethod
    def read(cls, request, report, *, validate, check_actual):
        """Inspect received records only; no prepare, approval, or file loading.

        check_actual(request, report) is the agreed requested/actual physics
        comparator, returning errors or raising. Asset bytes are checked by the
        engine's load operation; this layer checks the reported identity chain.
        """
        request = json.loads(_canonical_json(request))
        report = json.loads(_canonical_json(report))
        _validate_record(request, 'prepare', validate)
        _validate_record(report, 'prepare-report', validate)
        if not callable(check_actual):
            raise InputError('requested/actual report comparator is required')
        try:
            if report['status'] != {'code': 0, 'name': 'OK'}:
                raise InputError('preparation report did not succeed')
            if request['mode'] not in ('compute', 'load') or report['mode'] != request['mode']:
                raise InputError('preparation report mode differs from request')
            identity = ground_state_id(request['description'], request['bundle'], report['gs_files'])
            if identity != report['ground_state_id']:
                raise InputError('preparation ground_state_id does not match its assets')
            if request['mode'] == 'load':
                load = request['load']
                if (identity != load['ground_state_id']
                        or identity != ground_state_id(request['description'], request['bundle'], load['gs_files'])):
                    raise InputError('loaded GS differs from the requested GS')
            errors = check_actual(json.loads(_canonical_json(request)),
                                  json.loads(_canonical_json(report)))
            if not isinstance(errors, (list, tuple)) or errors:
                raise InputError(f'actual GS does not match request: {errors}')
        except (KeyError, TypeError) as exc:
            raise InputError(f'incomplete preparation records: {exc}') from None
        return cls(_canonical_json(request), _canonical_json(report))

    def report(self):
        return json.loads(self._report_json)


class PreparationGate:
    """Bind a supplied human decision to this load, then permit SETUP once.

    This is record consistency, not authentication of a person's identity.
    No approval is inferred from convergence or generated automatically.
    Transport callbacks execute only after local checks. A failed remote action
    invalidates this gate; no remote rollback or in-process retry is promised.
    """
    def __init__(self, preparation):
        if not isinstance(preparation, PreparedGroundState):
            raise InputError('validated preparation required')
        self._preparation = preparation
        self._acceptance_json = None
        self._setup_report_json = None
        self._factory_owner = None
        self._state = 'PREPARED'

    def accept(self, review, *, reviewed, validate, send_accept):
        if self._state != 'PREPARED':
            raise InputError('accept requires a prepared, unused gate')
        if not isinstance(review, dict) or not isinstance(reviewed, PreparedGroundState):
            raise InputError('human adoption record and original reviewed report required')
        report = self._preparation.report()
        original = reviewed.report()
        envelope = {
            'schema': 'lmc-acceptance/1',
            'review': json.loads(_canonical_json(review)),
            'review_record_sha256': document_sha256(review),
            'load_report_sha256': document_sha256(report),
        }
        _validate_record(envelope, 'acceptance', validate)
        if (review.get('ground_state_id') != original['ground_state_id']
                or report['ground_state_id'] != original['ground_state_id']):
            raise InputError('human adoption record refers to a different GS')
        if review.get('reviewed_report_sha256') != document_sha256(original):
            raise InputError('original reviewed report hash differs from human adoption record')
        if not review.get('reviewer_label') or not review.get('reviewed_at'):
            raise InputError('explicit human adoption record required')
        for value in (original, report):
            if value.get('scf') is not None and not value['scf']['converged']:
                if review.get('unconverged_accepted') is not True:
                    raise InputError('unconverged GS requires explicit human adoption')
        if not callable(send_accept):
            raise InputError('acceptance transport callback required')
        sealed = _canonical_json(envelope)
        try:
            returned = send_accept(json.loads(sealed))
            if _canonical_json(returned) != sealed:
                raise InputError('accepted envelope differs from the checked record')
        except BaseException:
            self._state = 'INVALID'
            raise
        self._acceptance_json = sealed
        self._state = 'ACCEPTED'
        return json.loads(sealed)

    def acceptance(self):
        if self._acceptance_json is None:
            raise InputError('no accepted human record')
        return json.loads(self._acceptance_json)

    def setup(self, send_setup, *args, **kwargs):
        if self._state != 'ACCEPTED':
            raise InputError('SETUP requires accepted human record and a live gate')
        if not callable(send_setup):
            raise InputError('SETUP transport callback required')
        try:
            result = send_setup(*args, **kwargs)
            sealed = _canonical_json(result)
        except BaseException:
            self._state = 'INVALID'
            raise
        self._setup_report_json = sealed
        self._state = 'READY'
        return result


    def setup_report(self):
        if self._state != 'READY' or self._setup_report_json is None:
            raise InputError('connection must be READY after approved SETUP')
        return json.loads(self._setup_report_json)


@lru_cache(maxsize=1)
def _vector_boundary_function():
    """Load/check the unchanged library once, never once per point or update."""
    import ctypes as c
    from ._material_handles import kernel_function
    return kernel_function(
        'sp_field_history_mix',
        [c.c_int, c.c_double, c.c_int] + [c.c_void_p] * 4,
    )


def _scale_vectors(values, factor):
    """Owned boundary arrays; arithmetic and scalar IEEE checks stay in Fortran."""
    import ctypes as c
    import numpy as np
    from .errors import NumericalError, RuntimeFailure
    values = np.array(values, dtype=np.float64, order='C', copy=True)
    if values.ndim != 2 or values.shape[1] != 3:
        raise InputError('boundary array must have shape (points,3)')
    zeros = np.zeros_like(values)
    result = np.empty_like(values)
    function = _vector_boundary_function()
    code = function(len(values), factor, 1, *(
        v.ctypes.data_as(c.c_void_p) for v in (zeros, values, zeros, result)
    ))
    if code == 4:
        raise NumericalError('nonfinite external response boundary arithmetic')
    if code:
        raise RuntimeFailure(f'external boundary kernel status {code}')
    return result


class LocalEndpointFactory:
    """Single-rank, caller-owned queue/callback prototype; not an MPI/MDI broker.

    SETUP is explicit and already complete before this factory is constructed.
    Opening states and reading initial current never sends a remote command.
    close releases local views only; the caller finalizes its connection in an
    explicit outer phase. Failed remote updates cannot be retried here.
    """
    def __init__(self, gate, points, *, dt, advance, validate,
                 setup_request=None, speed_of_light=137.035999084):
        if not isinstance(gate, PreparationGate):
            raise InputError('approved READY preparation gate required')
        report = gate.setup_report()
        if gate._factory_owner is not None:
            raise InputError('READY connection already belongs to an endpoint factory')
        if not isinstance(points, PointMap):
            raise InputError('validated point map required')
        if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
            raise InputError('positive finite electronic dt required')
        if (isinstance(speed_of_light, bool) or not isinstance(speed_of_light, (int, float))
                or not math.isfinite(speed_of_light) or speed_of_light <= 0):
            raise InputError('positive finite speed of light required')
        if not callable(advance):
            raise InputError('explicit endpoint advance callback required')
        _validate_record(report, 'setup-report', validate)
        _validate_record(setup_request, 'setup', validate)
        try:
            acceptance = gate.acceptance()
            if (setup_request['acceptance_sha256'] != document_sha256(acceptance)
                    or setup_request['begin']['kind'] != 'start'
                    or float.fromhex(setup_request['t0']['hex']) != 0.
                    or setup_request['begin']['initial_field']['vector_potential'] != [[0., 0., 0.]] * len(points.pairs)
                    or float.fromhex(setup_request['dt']['hex']) != dt
                    or abs(setup_request['c']['value'] - speed_of_light) > 1e-12 * speed_of_light
                    or tuple(site['id'] for site in setup_request['sites']) != tuple(name for _, name in points.pairs)
                    or tuple(site['representative_volume_bohr3'] for site in setup_request['sites']) != points.field_volumes
                    or any(volume != gate._preparation.report()['actual']['cell_volume_bohr3']
                           for volume in points.cell_volumes)
                    or any(site['ground_state_id'] != acceptance['review']['ground_state_id']
                           for site in setup_request['sites'])):
                raise InputError('SETUP identity, points, dt or c differs from local endpoint binding')
            if report['status'] != {'code': 0, 'name': 'OK'}:
                raise InputError('SETUP report did not succeed')
            if report['boundary_step'] != 0:
                raise InputError('local endpoint factory currently requires a fresh boundary')
            values = report['boundary_response']['charge_current_density']
            current = [[float.fromhex(value) for value in row] for row in values]
        except (KeyError, TypeError, ValueError) as exc:
            raise InputError(f'invalid SETUP current: {exc}') from None
        self.point_ids = tuple(p for p, _ in points.pairs)
        if len(current) != len(self.point_ids):
            raise InputError('SETUP current rows differ from the point map')
        self._current = _scale_vectors(current, 1.)
        self._initial_current = self._current.copy()
        self._A = _scale_vectors([[0., 0., 0.]] * len(current), 1.)
        self.dt = dt
        self.speed_of_light = speed_of_light
        self.step_index = 0
        self.failed = False
        self.closed = False
        self._advance = advance
        self._views = {}
        gate._factory_owner = self

    def new_state(self, point):
        if self.closed or self.failed or point not in self.point_ids or point in self._views:
            raise InputError('invalid or duplicate local endpoint point view')
        state = _EndpointView(self, self.point_ids.index(point))
        self._views[point] = state
        return state

    def step_group(self, point_ids, A_rows):
        if self.closed or self.failed:
            raise InputError('external response connection is unavailable')
        if tuple(point_ids) != self.point_ids:
            raise InputError('external response point order differs from SETUP')
        if any(state.closed for state in self._views.values()):
            raise InputError('external response point view is closed')
        try:
            wire_A = _scale_vectors(A_rows, self.speed_of_light)
            if wire_A.shape != self._A.shape:
                raise InputError('external field rows differ from SETUP')
            result = self._advance(wire_A.tolist())
            current = _scale_vectors(result, 1.)
            if current.shape != self._current.shape:
                raise InputError('external current rows differ from SETUP')
        except BaseException:
            self.failed = True
            raise
        import numpy as np
        self._A = np.array(A_rows, dtype=float, copy=True)
        self._current = current
        self.step_index += 1
        return current.copy()

    def close(self):
        self.closed = True
        for state in self._views.values():
            state.closed = True


class _EndpointView:
    def __init__(self, factory, row):
        from .material_response import _response_timing
        self._factory = factory
        self._row = row
        self.closed = False
        self.timing = _response_timing(factory.dt, 'LMC endpoint physical current')

    @property
    def initial_current(self):
        return self._factory._initial_current[self._row].copy()

    @property
    def current(self):
        return self._factory._current[self._row].copy()

    @property
    def time(self):
        return self._factory.step_index * self._factory.dt

    def step(self, A):
        raise InputError('external point views require one factory batch update')

    def close(self):
        self.closed = True


class LocalEndpointProvider:
    def __init__(self, factory, identity):
        self.factory = factory
        self.identity = identity

    def prepare(self, context):
        if self.factory.closed or self.factory.failed:
            raise InputError('local endpoint factory is unavailable')
        return self.factory


class LocalEndpointBackend:
    identity = 'salmonpy.lmc.local-endpoint/0'
    execution = 'leader_only'
    reduction = 'leader'
    supported_group_sizes = (1,)
    batch_updates = True

    def open_group(self, initial, dt, context):
        owned = tuple(p for p in context.point_ids if p in initial.point_ids)
        if owned != initial.point_ids or dt != initial.dt:
            raise InputError('local endpoint group points or dt differ from SETUP')
        return initial


@dataclass(frozen=True)
class BrokerSlot:
    group: str
    binding: str
    owner: int
    point_ids: tuple

    @property
    def key(self):
        return (self.group, self.binding)


class ProgramRootBroker:
    """Explicit phase routing on an owned duplicate of a caller communicator.

    Only code-local rank 0 owns handlers. Each registered group leader sends one
    packet for all its bindings, and receives one packet after the whole phase.
    No optical-substep, per-point, or per-phase all-world collective is used.
    Non-owner/non-root ranks are inactive in exchange; the outer response error
    path must propagate owner failures to them. MPI loss and blocking handler
    hangs are outside the handled-error guarantee. Calls are sequential.
    """
    _operations = frozenset(('prepare', 'setup', 'advance', 'save', 'restore', 'status', 'finalize'))

    def __init__(self, comm, slots, *, handlers=None):
        error = None
        records = None
        try:
            slots = tuple(slots)
            records = []
            seen = set()
            points = set()
            owners = {}
            if not slots:
                raise InputError('broker registry must not be empty')
            for slot in slots:
                if (not isinstance(slot, BrokerSlot)
                        or not isinstance(slot.group, str) or not slot.group
                        or not isinstance(slot.binding, str) or not slot.binding
                        or type(slot.owner) is not int or not 0 <= slot.owner < comm.size
                        or not isinstance(slot.point_ids, tuple) or not slot.point_ids
                        or any(type(p) is not int or p < 0 for p in slot.point_ids)):
                    raise InputError('invalid broker registry slot')
                if slot.key in seen or any(p in points for p in slot.point_ids) or len(set(slot.point_ids)) != len(slot.point_ids):
                    raise InputError('duplicate broker binding or point')
                if owners.setdefault(slot.group, slot.owner) != slot.owner:
                    raise InputError('one material group must have one broker owner')
                seen.add(slot.key)
                points.update(slot.point_ids)
                records.append((slot.group, slot.binding, slot.owner, slot.point_ids))
            records = tuple(records)
            if comm.rank == 0:
                if not isinstance(handlers, dict) or set(handlers) != seen or any(not callable(v) for v in handlers.values()):
                    raise InputError('program root requires one handler per broker slot')
            elif handlers:
                raise InputError('only program rank 0 owns broker handlers')
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        agreed = comm.allgather((error, records))
        errors = [value for value, _ in agreed if value]
        if errors or any(record != records for _, record in agreed):
            raise InputError('broker registration failed: ' + ('; '.join(errors) if errors else 'registries differ'))
        self._comm = comm.Dup()
        self.slots = slots
        self._handlers = dict(handlers) if comm.rank == 0 else {}
        self._owners = tuple(dict.fromkeys(slot.owner for slot in slots))
        self._owned = tuple(slot for slot in slots if slot.owner == comm.rank)
        self._sequence = 0
        self.failed = False
        self.closed = False

    @classmethod
    def from_mdi(cls, mdi_module, slots, *, handlers=None):
        """Build on MDI's driver-only communicator, never MPI_COMM_WORLD.

        The caller must initialize MPI and MDI on all required ranks first.
        This method only queries ownership and constructs the owned duplicate.
        """
        from importlib.metadata import version
        from mpi4py import MPI
        from .errors import RuntimeFailure
        if not MPI.Is_initialized() or MPI.Is_finalized():
            raise RuntimeFailure('caller-owned live MPI must precede MDI broker construction')
        if version('pymdi') != '1.4.40':
            raise InputError('this MDI binding requires validated pymdi 1.4.40')
        code = mdi_module.MDI_MPI_get_world_comm()
        if code is None or code == MPI.COMM_NULL or code.Is_inter():
            raise InputError('MDI must expose a live code-local intracommunicator')
        if mdi_module.MDI_Get_Role() != mdi_module.MDI_DRIVER:
            raise InputError('the broker belongs to the MDI DRIVER code')
        return cls(code, slots, handlers=handlers)

    @staticmethod
    def _snapshot(value):
        import pickle
        return pickle.loads(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))

    def exchange(self, operation, boundary_step, requests=None, *, error=None):
        """Root and all registered owners enter each phase in the same order.

        requests maps exactly the locally owned slot keys to detached payloads.
        A local admission error is sent as cancellation, never raised before
        peers receive the phase outcome. Root-local requests never use MPI.
        """
        if self.closed:
            raise InputError('broker is closed')
        rank = self._comm.rank
        sequence = self._sequence
        self._sequence += 1
        if rank != 0 and not self._owned:
            return {}
        local_error = None
        keys = {slot.key for slot in self._owned}
        try:
            if operation not in self._operations or type(boundary_step) is not int or boundary_step < 0:
                raise InputError('invalid broker operation or boundary step')
            if self.failed and operation not in ('status', 'finalize'):
                raise InputError('broker invalid; only status/finalize remain available')
            if error is not None:
                raise InputError(str(error))
            requests = {} if requests is None else requests
            if not isinstance(requests, dict) or set(requests) != keys:
                raise InputError('broker request keys differ from registered owner bindings')
            requests = self._snapshot(requests)
        except Exception as exc:
            local_error = f'{type(exc).__name__}: {exc}'
            requests = {}
        phase_operation = operation if type(operation) is str else None
        phase_step = boundary_step if type(boundary_step) is int else None
        packet = dict(sequence=sequence, operation=phase_operation, boundary_step=phase_step,
                      error=local_error, requests=requests)
        if rank == 0:
            packets = {0: packet}
            for owner in self._owners:
                if owner != 0:
                    packets[owner] = self._comm.recv(source=owner, tag=1)
            outcome = self._dispatch(phase_operation, phase_step, sequence, packets)
            pending = []
            for owner in self._owners:
                if owner != 0:
                    pending.append(self._comm.isend(outcome[owner], dest=owner, tag=2))
            for request in pending:
                request.wait()
            reply = outcome[0]
        else:
            sent = self._comm.isend(packet, dest=0, tag=1)
            reply = self._comm.recv(source=0, tag=2)
            sent.wait()
        if reply['sequence'] != sequence or reply['error'] is not None:
            self.failed = True
            raise InputError(reply.get('error') or 'broker phase sequence mismatch')
        if set(reply['results']) != keys:
            self.failed = True
            raise InputError('broker response keys differ from owner bindings')
        return reply['results']

    def _dispatch(self, operation, step, sequence, packets):
        error = None
        for owner, packet in packets.items():
            expected = {slot.key for slot in self.slots if slot.owner == owner}
            if (packet['sequence'] != sequence or packet['operation'] != operation
                    or packet['boundary_step'] != step):
                error = error or 'broker phase metadata differ across owners'
            elif packet['error'] is not None:
                error = error or packet['error']
            elif set(packet['requests']) != expected:
                error = error or 'broker request keys differ from registry'
        values = {}
        if error is None:
            for slot in self.slots:
                if error is not None and operation not in ('status', 'finalize'):
                    break
                try:
                    result = self._handlers[slot.key](
                        operation, step, slot.point_ids, packets[slot.owner]['requests'][slot.key],
                    )
                    values[slot.key] = self._snapshot(result)
                except Exception as exc:
                    error = error or f'{slot.key}: {type(exc).__name__}: {exc}'
        if error is not None:
            self.failed = True
        # Nothing is published until all callbacks have completed or cancelled.
        return {
            owner: dict(sequence=sequence, error=error, results={} if error else {
                slot.key: values[slot.key] for slot in self.slots if slot.owner == owner
            })
            for owner in set(self._owners) | {0}
        }

    def close(self):
        """Collective explicit teardown; does not finalize caller MPI or engines."""
        if not self.closed:
            self._comm.Free()
            self.closed = True


class BrokerResponsePhase:
    """Explicit broker phase; group factories consume cached results only."""
    identity = 'salmonpy.lmc.broker-response-phase/0'

    @classmethod
    def create(cls, context, broker, *, dt, setup_results):
        """Collective setup, after explicit broker SETUP and before ResponseSession."""
        self = cls()
        self.context = context
        self.broker = broker
        self.dt = dt
        self.factories = {}
        error = None
        identities = {}
        group_slots = tuple(slot for slot in broker.slots if slot.group == context.group.name)
        packet = context.solver_comm.bcast(setup_results if context.is_leader else None, root=0)
        try:
            if not isinstance(packet, dict) or set(packet) != {slot.key for slot in group_slots}:
                raise InputError('broker SETUP results differ from owning group registry')
            if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
                raise InputError('positive finite broker electronic dt required')
            for slot in group_slots:
                record = packet[slot.key]
                if (record['dt'] != dt or record['step'] != 0
                        or tuple(record['point_ids']) != slot.point_ids
                        or not isinstance(record['identity'], str) or not record['identity']):
                    raise InputError('invalid broker SETUP identity, dt, step or points')
                current = _scale_vectors(record['current'], 1.)
                if current.shape != (len(slot.point_ids), 3):
                    raise InputError('invalid broker SETUP current shape')
                self.factories[slot.key] = _BrokerEndpointFactory(slot.point_ids, dt, current)
                identities[slot.key] = record['identity']
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        # Initialization only: fold metadata identity agreement into error agreement.
        entries = context._error_comm.allgather((error, identities if context.is_leader else {}))
        errors = [value for value, _ in entries if value]
        merged = {}
        for _, values in entries:
            for key, value in values.items():
                if key in merged:
                    errors.append('duplicate broker SETUP identity')
                merged[key] = value
        if errors or set(merged) != {slot.key for slot in broker.slots}:
            for factory in self.factories.values():
                factory.close()
            raise InputError('broker response setup failed: ' + '; '.join(errors or ['missing identities']))
        self._identities = merged
        return self

    def provider(self, key):
        if key not in self._identities:
            raise InputError('unknown broker binding')
        return _BrokerEndpointProvider(self, key)

    def admit(self, context, bindings, dt):
        from mpi4py import MPI
        if (self.broker.closed or self.broker.failed
                or any(factory.closed or factory.failed for factory in self.factories.values())
                or context is not self.context or dt != self.dt
                or context._error_comm.Compare(self.broker._comm) not in (MPI.IDENT, MPI.CONGRUENT)):
            raise InputError('broker communicator or electronic context differs')
        records = []
        covered = set()
        for slot in self.broker.slots:
            group = next((g for g in context.plan.groups if g.name == slot.group), None)
            if (group is None or group.role != 'material' or group.ranks[0] != slot.owner
                    or tuple(p for p in group.point_ids if bindings[p].key == slot.binding) != slot.point_ids):
                raise InputError('broker slot differs from the response plan')
            for point in slot.point_ids:
                binding = bindings[point]
                provider = binding.provider
                if (not isinstance(binding.backend, BrokerEndpointBackend)
                        or not isinstance(provider, _BrokerEndpointProvider)
                        or provider.phase is not self or provider.key != slot.key):
                    raise InputError('broker binding belongs to another response phase')
                covered.add(point)
            records.append((slot.group, slot.binding, slot.owner, slot.point_ids, self._identities[slot.key]))
        if any(isinstance(binding.backend, BrokerEndpointBackend) and point not in covered
               for point, binding in bindings.items()):
            raise InputError('broker backend has no registered slot')
        return (self.identity, self.dt, tuple(records))

    def after_input(self, session, local_values):
        import numpy as np
        context = self.context
        requests = {}
        error = None
        owned = tuple(slot for slot in self.broker.slots if slot.group == context.group.name)
        rows = {point: i for i, point in enumerate(context.group.point_ids)}
        if context.is_leader:
            try:
                for slot in owned:
                    factory = self.factories[slot.key]
                    if factory.step_index != session.step_index or factory._staged is not None:
                        raise InputError('unconsumed or mismatched broker response boundary')
                    drive = _scale_vectors(local_values[[rows[p] for p in slot.point_ids]], 1.)
                    requests[slot.key] = {'A_over_c': drive.tolist()}
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
        result = {}
        try:
            result = self.broker.exchange('advance', session.step_index, requests, error=error)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        if owned:
            result, error = context.solver_comm.bcast(
                (result, error) if context.is_leader else None, root=0,
            )
        if error:
            raise InputError(error)
        checked = []
        for slot in owned:
            record = result[slot.key]
            if tuple(record['point_ids']) != slot.point_ids or record['step'] != session.step_index + 1:
                raise InputError('broker response points or boundary differ')
            current = _scale_vectors(record['current'], 1.)
            if current.shape != (len(slot.point_ids), 3):
                raise InputError('broker response shape differs')
            A = np.array(local_values[[rows[p] for p in slot.point_ids]], dtype=float, copy=True)
            checked.append((self.factories[slot.key], (session.step_index, A, current)))
        for factory, staged in checked:
            factory._staged = staged

    def commit(self, step):
        """No-fail local pointer installation after the response success decision."""
        for factory in self.factories.values():
            _, A, current = factory._staged
            factory._A = A
            factory._current = current
            factory.step_index = step + 1
            factory._staged = None
            factory._consumed = False

    def discard(self):
        """Keep accepted diagnostics, invalidate, and drop unaccepted local rows."""
        self.broker.failed = True
        for factory in self.factories.values():
            factory._staged = None
            factory._consumed = False
            factory.failed = True


class _BrokerEndpointFactory(LocalEndpointFactory):
    def __init__(self, point_ids, dt, current):
        import numpy as np
        self.point_ids = point_ids
        self.dt = dt
        self._current = current.copy()
        self._initial_current = current.copy()
        self._A = np.zeros_like(current)
        self.step_index = 0
        self.closed = False
        self.failed = False
        self._views = {}
        self._staged = None
        self._consumed = False

    def step_group(self, point_ids, A_rows):
        import numpy as np
        if self.closed or self.failed or self._staged is None or self._consumed:
            raise InputError('broker batch is unavailable; run the explicit response phase first')
        step, A, current = self._staged
        if (tuple(point_ids) != self.point_ids or step != self.step_index
                or not np.array_equal(A_rows, A) or any(view.closed for view in self._views.values())):
            raise InputError('broker batch does not match the local point callback')
        self._consumed = True
        return current.copy()


class _BrokerEndpointProvider:
    def __init__(self, phase, key):
        self.phase = phase
        self.key = key
        self.identity = document_sha256({'binding': key, 'prepared': phase._identities[key]})

    def prepare(self, context):
        if context.group_name != self.key[0] or self.key not in self.phase.factories:
            raise InputError('broker preparation belongs to another owning group')
        return self.phase.factories[self.key]


class BrokerEndpointBackend:
    identity = 'salmonpy.lmc.broker-endpoint/0'
    execution = 'collective'
    reduction = 'leader'
    batch_updates = True
    requires_response_phase = True

    def open_group(self, initial, dt, context):
        if (dt != initial.dt
                or tuple(p for p in context.point_ids if p in initial.point_ids) != initial.point_ids):
            raise InputError('broker factory points or dt differ from the response group')
        return initial


@dataclass(frozen=True)
class EndpointCheckpoint:
    """Verified endpoint generation on caller-accessible shared storage.

    No FDTD state is implied. Additional field/history records belong to the
    owner of the combined calculation, which must publish its own generation.
    """
    root: str
    manifest_path: str
    checkpoint_id: str

    def read(self, validate):
        import hashlib
        from pathlib import Path
        from .runtime import _hash
        root = Path(self.root).resolve(strict=True)

        def asset(relative):
            path = Path(relative)
            if path.is_absolute() or '..' in path.parts or not path.parts:
                raise InputError('checkpoint asset must be relative to its root')
            resolved = (root / path).resolve(strict=True)
            if not resolved.is_relative_to(root) or not resolved.is_file():
                raise InputError('checkpoint asset escapes its root or is not a file')
            return resolved

        raw = asset(self.manifest_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.checkpoint_id:
            raise InputError('checkpoint manifest bytes differ from checkpoint_id')
        manifest = json.loads(raw)
        _validate_record(manifest, 'manifest', validate)
        entries = (manifest['engine_files'] + manifest['field_state_files']
                   + manifest['extrapolation_history_files'] + [manifest['boundary_values']])
        names = [entry['path'] for entry in entries]
        if len(set(names)) != len(names):
            raise InputError('checkpoint asset paths must be unique')
        for entry in entries:
            if _hash(asset(entry['path'])) != entry['sha256']:
                raise InputError('checkpoint asset hash differs from the manifest')
        boundary = json.loads(asset(manifest['boundary_values']['path']).read_bytes())
        setup = boundary['setup']
        _validate_record(setup, 'setup', validate)
        if (boundary['boundary_step'] != manifest['boundary_step']
                or document_sha256(setup) != manifest['setup_sha256']
                or [{'id': site['id'], 'driver_index': index,
                     'accepted_step': manifest['boundary_step']}
                    for index, site in enumerate(setup['sites'])] != manifest['sites']):
            raise InputError('checkpoint boundary or site order differs from its manifest')
        return manifest, boundary


class EndpointWireClient:
    """LMC 0.14 endpoint driver over a caller-supplied agreed Codec.

    No MDI import, initialization, launcher, or communicator finalization occurs
    here. Pass owner_comm explicitly (None only for a standalone serial code).
    Framing/status decoding belongs to the agreed Codec; report and symmetry
    validators are injected, not implemented as another schema/projection layer.
    Fixed-step A -> j, with explicit new-connection endpoint save/restore.
    """
    _commands = ('<LMC_DECL', '>LMC_PREP', '<LMC_PREPREP', '>LMC_ACCEPT',
                 '>LMC_SETUP', '<LMC_SETREP', '>LMC_FIELD', '<LMC_RESP',
                 '<LMC_STATUS', 'EXIT')

    def __init__(self, codec, *, owner_comm, validate, check_actual, check_setup, check_drive):
        if owner_comm is not None and owner_comm.rank != 0:
            raise InputError('only code-local rank 0 may own the external wire client')
        from types import ModuleType
        transport_mdi = getattr(codec.ch, 'mdi', None)
        if isinstance(transport_mdi, ModuleType):
            if transport_mdi.__name__ in ('mdi', 'mdi.mdi'):
                from importlib.metadata import version
                if version('pymdi') != '1.4.40':
                    raise InputError('this MDI binding requires validated pymdi 1.4.40')
            code_comm = transport_mdi.MDI_MPI_get_world_comm()
            if (code_comm is None) != (owner_comm is None):
                raise InputError('explicit owner communicator differs from MDI code communicator')
            if code_comm is not None:
                from mpi4py import MPI
                if owner_comm.Compare(code_comm) not in (MPI.IDENT, MPI.CONGRUENT):
                    raise InputError('owner must use MDI code-local communicator ordering')
        if any(not callable(value) for value in (validate, check_actual, check_setup, check_drive)):
            raise InputError('schema, actual-GS, SETUP and field validators are required')
        self.io = codec
        self.validate = validate
        self.check_actual = check_actual
        self.check_setup = check_setup
        self.check_drive = check_drive
        self.state = 'CONNECTED'
        self.declaration = None
        self.preparation = None
        self.gate = None
        self._setup_json = None
        self._setup_report_json = None
        self._sites = None
        self._next_step = None
        self._last_A = None
        self._last_J = None

    def _require(self, expected):
        if self.state != expected:
            raise InputError(f'{expected} connection required; current state is {self.state}')

    def declare(self, *, sites=1):
        self._require('CONNECTED')
        try:
            if any(not self.io.ch.peer_has_command(command) for command in self._commands):
                raise InputError('peer does not register the required endpoint commands')
            self.io.ch.send_command('<LMC_DECL')
            self.io.recv_status()
            self.declaration = Declaration.read(
                self.io.recv_json(), validate=lambda doc: self.validate(doc, 'declaration'),
            )
            self.declaration.check(sites=sites)
            self._sites = sites
        except BaseException:
            self.state = 'INVALID'
            raise
        self.state = 'DECLARED'
        return self.declaration

    def status(self):
        if self.state == 'CLOSED':
            raise InputError('wire connection is closed')
        self.io.ch.send_command('<LMC_STATUS')
        code, = self.io.ch.recv_ints(1)
        return code, self.io.recv_json()

    def _status_after(self, operation):
        code, info = self.status()
        if code != 0:
            raise InputError(f'{operation} failed ({code}): {info.get("last_error", info)}')

    def prepare(self, request):
        self._require('DECLARED')
        try:
            _validate_record(request, 'prepare', self.validate)
            sealed = _canonical_json(request)
            self.io.ch.send_command('>LMC_PREP')
            self.io.send_json(json.loads(sealed))
            self._status_after('PREPARE')
            self.io.ch.send_command('<LMC_PREPREP')
            self.io.recv_status()
            self.preparation = PreparedGroundState.read(
                json.loads(sealed), self.io.recv_json(),
                validate=self.validate, check_actual=self.check_actual,
            )
            self.gate = PreparationGate(self.preparation)
        except BaseException:
            self.state = 'INVALID'
            raise
        self.state = 'PREPARED'
        return self.preparation

    def accept(self, review, *, reviewed):
        self._require('PREPARED')
        def send(envelope):
            self.io.ch.send_command('>LMC_ACCEPT')
            self.io.send_json(envelope)
            self._status_after('ACCEPT')
            return envelope
        # Local adoption errors leave the prepared connection untouched. A failed
        # wire action invalidates the gate; do not silently retry that action.
        try:
            result = self.gate.accept(review, reviewed=reviewed, validate=self.validate, send_accept=send)
        except BaseException:
            if self.gate._state == 'INVALID':
                self.state = 'INVALID'
            raise
        self.state = 'ACCEPTED'
        return result

    def setup(self, request, *, checkpoint=None):
        self._require('ACCEPTED')
        _validate_record(request, 'setup', self.validate)
        request = json.loads(_canonical_json(request))
        if any(site.get('sampling') not in ('point', 'cell-average') for site in request['sites']):
            raise InputError('endpoint client supports point/cell-average sites only')
        if (request['acceptance_sha256'] != document_sha256(self.gate.acceptance())
                or len(request['sites']) != self._sites
                or any(site['ground_state_id'] != self.preparation.report()['ground_state_id'] for site in request['sites'])
                or request['field_input'] != {'kind': 'samples', 'samples': ['1']}
                or request['response_times'] != ['1']):
            raise InputError('unsupported SETUP or mismatched adoption/sites/endpoints')
        declared_c = self.declaration.to_dict()['units']['c']['value']
        if (abs(request['c']['value'] - declared_c) > 1e-12 * declared_c
                or not math.isfinite(float.fromhex(request['dt']['hex']))
                or float.fromhex(request['dt']['hex']) <= 0):
            raise InputError('SETUP c or dt differs from the connection')
        restoring = request['begin']['kind'] == 'restore'
        expected_step = 0
        expected_response = None
        expected_operations = None
        if restoring:
            if not isinstance(checkpoint, EndpointCheckpoint):
                raise InputError('restore requires a verified endpoint checkpoint')
            self.declaration.check(sites=self._sites, restart=True)
            manifest, boundary = checkpoint.read(self.validate)
            expected_step = manifest['boundary_step']
            original = boundary['setup']
            stable_keys = ('sites', 'dt', 't0', 'c', 'field_input', 'response_times',
                           'polarization_directions')
            expected_begin = {
                'kind': 'restore',
                'checkpoint_id': checkpoint.checkpoint_id,
                'manifest': {'path': checkpoint.manifest_path, 'sha256': checkpoint.checkpoint_id},
                'boundary_step': expected_step,
                'engine_files': manifest['engine_files'],
            }
            if (request['begin'] != expected_begin
                    or any(request[key] != original[key] for key in stable_keys)
                    or manifest['ground_state_id'] != self.preparation.report()['ground_state_id']
                    or manifest['declaration_sha256'] != document_sha256(self.declaration.to_dict())
                    or manifest['acceptance_review_record_sha256'] != self.gate.acceptance()['review_record_sha256']):
                raise InputError('restore identity, original setup or human review differs')
            expected_response = boundary['boundary_response']
            expected_operations = manifest['symmetry_operations']
            initial = [[float.fromhex(value) for value in row]
                       for row in boundary['retained_field']['vector_potential']]
            initial = _scale_vectors(initial, 1.).tolist()
        else:
            if checkpoint is not None:
                raise InputError('fresh SETUP must not supply a checkpoint')
            initial = request['begin']['initial_field']['vector_potential']
            if len(initial) != self._sites:
                raise InputError('fresh SETUP field row count differs')
            for row in initial:
                self.declaration.check_fresh_origin(t0=float.fromhex(request['t0']['hex']), initial_A=row)
        if len(initial) != self._sites:
            raise InputError('restored field row count differs')
        def send():
            self.io.ch.send_command('>LMC_SETUP')
            self.io.send_json(request)
            self._status_after('SETUP')
            self.io.ch.send_command('<LMC_SETREP')
            self.io.recv_status()
            report = self.io.recv_json()
            _validate_record(report, 'setup-report', self.validate)
            errors = self.check_setup(request, report)
            if not isinstance(errors, (list, tuple)) or errors:
                raise InputError(f'SETUP report mismatch: {errors}')
            if report['boundary_step'] != expected_step or report['status'] != {'code': 0, 'name': 'OK'}:
                raise InputError('successful SETUP at the requested boundary required')
            if restoring and (report['boundary_response'] != expected_response
                    or report['symmetry']['operations'] != expected_operations):
                raise InputError('restored current or symmetry differs from the saved boundary')
            current = [[float.fromhex(value) for value in row]
                       for row in report['boundary_response']['charge_current_density']]
            current = _scale_vectors(current, 1.)
            if current.shape != (self._sites, 3):
                raise InputError('SETUP current shape differs from sites')
            self._last_J = current.tolist()
            return report
        try:
            report = self.gate.setup(send)
        except BaseException:
            self.state = 'INVALID'
            raise
        self._setup_json = _canonical_json(request)
        self._setup_report_json = _canonical_json(report)
        self._last_A = initial
        self._next_step = expected_step
        self.state = 'READY'
        return report

    @property
    def setup_request(self):
        return None if self._setup_json is None else json.loads(self._setup_json)

    @property
    def next_step(self):
        return self._next_step

    def advance(self, wire_A):
        self._require('READY')
        try:
            step = self._next_step
            if type(step) is not int or not 0 <= step < (1 << 31):
                raise InputError('wire step exceeds the agreed MDI_INT range')
            values = _scale_vectors(wire_A, 1.)
            if values.shape != (self._sites, 3):
                raise InputError('wire field shape differs from SETUP')
            rows = values.tolist()
            errors = self.check_drive(self.setup_request, json.loads(self._setup_report_json), rows)
            if not isinstance(errors, (list, tuple)) or errors:
                raise InputError(f'field violates the accepted symmetry: {errors}')
            self.io.ch.send_command('>LMC_FIELD')
            self.io.ch.send_ints([step])
            self.io.send_array(values.ravel().tolist(), (1, self._sites, 3))
            # FIELD outcome is carried by RESP; no separate status round trip.
            self.io.ch.send_command('<LMC_RESP')
            self.io.recv_status()
            echoed, = self.io.ch.recv_ints(1)
            flat, _ = self.io.recv_array(expect_shape=(self._sites, 3))
            if echoed != step:
                raise InputError('external response step differs from the requested interval')
            import numpy as np
            current = _scale_vectors(np.asarray(flat).reshape(self._sites, 3), 1.)
        except BaseException:
            self.state = 'INVALID'
            raise
        self._next_step = step + 1
        self._last_A = rows
        self._last_J = current.tolist()
        return [row[:] for row in self._last_J]

    def save_checkpoint(self, root, generation):
        """Save an endpoint generation; manifest is published after verified files.

        root must be the same shared root used by this engine. A new directory
        is required. No existing generation or accepted state is overwritten.
        """
        import hashlib
        import os
        from pathlib import Path
        self._require('READY')
        if type(generation) is not int or generation < 1 or self._next_step < 1:
            raise InputError('saving requires a positive generation and accepted boundary')
        self.declaration.check(sites=self._sites, restart=True)
        root = Path(root).resolve(strict=True)
        directory = root / f'gen-{generation:04d}'
        directory.mkdir()  # Reserve a generation before the remote SAVE writes.
        saved = self.save_component(generation)
        boundary = {
            'boundary_step': self._next_step,
            'retained_field': saved['retained_field'],
            'boundary_response': saved['last_response'],
            'setup': self.setup_request,
        }
        boundary_path = directory / 'boundary.json'
        boundary_path.write_text(_canonical_json(boundary), encoding='utf-8')
        manifest = {
            'schema': 'lmc-manifest/1',
            'generation': generation,
            'boundary_step': self._next_step,
            'profile_version': '1.0',
            'declaration_sha256': document_sha256(self.declaration.to_dict()),
            'setup_sha256': document_sha256(self.setup_request),
            'acceptance_review_record_sha256': self.gate.acceptance()['review_record_sha256'],
            'ground_state_id': self.preparation.report()['ground_state_id'],
            'symmetry_operations': json.loads(self._setup_report_json)['symmetry']['operations'],
            'sites': [{'id': site['id'], 'driver_index': index, 'accepted_step': self._next_step}
                      for index, site in enumerate(self.setup_request['sites'])],
            'boundary_values': {
                'path': boundary_path.relative_to(root).as_posix(),
                'sha256': hashlib.sha256(boundary_path.read_bytes()).hexdigest(),
            },
            'engine_files': saved['files'],
            'field_state_files': [],
            'extrapolation_history_files': [],
        }
        _validate_record(manifest, 'manifest', self.validate)
        raw = (_canonical_json(manifest) + '\n').encode('utf-8')
        temporary = directory / 'manifest.pending'
        with temporary.open('xb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        checkpoint_id = hashlib.sha256(raw).hexdigest()
        pending = EndpointCheckpoint(str(root), temporary.relative_to(root).as_posix(), checkpoint_id)
        pending.read(self.validate)
        final = directory / 'manifest.json'
        # The identifier stays outside the bytes whose hash it identifies.
        (directory / 'manifest.json.sha256').write_text(checkpoint_id + '\n', encoding='ascii')
        temporary.replace(final)
        return EndpointCheckpoint(str(root), final.relative_to(root).as_posix(), checkpoint_id)

    def restore_checkpoint(self, checkpoint):
        """Install only into an accepted, unpublished new connection.

        Caller retains its active client until this candidate returns READY.
        Failed candidates cannot replace or mutate that client.
        """
        self._require('ACCEPTED')
        if not isinstance(checkpoint, EndpointCheckpoint):
            raise InputError('restore requires an endpoint checkpoint descriptor')
        manifest, boundary = checkpoint.read(self.validate)
        request = boundary['setup']
        request['acceptance_sha256'] = document_sha256(self.gate.acceptance())
        request['begin'] = {
            'kind': 'restore',
            'checkpoint_id': checkpoint.checkpoint_id,
            'manifest': {'path': checkpoint.manifest_path, 'sha256': checkpoint.checkpoint_id},
            'boundary_step': manifest['boundary_step'],
            'engine_files': manifest['engine_files'],
        }
        return self.setup(request, checkpoint=checkpoint)

    def save_component(self, generation):
        """Save remote state only; the caller publishes the combined manifest last."""
        self._require('READY')
        if type(generation) is not int or generation < 0:
            raise InputError('checkpoint generation must be a nonnegative integer')
        if any(not self.io.ch.peer_has_command(command)
               for command in ('>LMC_SAVE', '<LMC_SAVED')):
            raise InputError('peer does not support direct component saving')
        try:
            self.io.ch.send_command('>LMC_SAVE')
            self.io.send_json({
                'generation': generation,
                'boundary_step': self._next_step,
            })
            self._status_after('SAVE')
            self.io.ch.send_command('<LMC_SAVED')
            self.io.recv_status()
            saved = json.loads(_canonical_json(self.io.recv_json()))
            hexrows = lambda rows: [[float(value).hex() for value in row] for row in rows]
            if (saved['boundary_step'] != self._next_step
                    or saved['retained_field']['vector_potential'] != hexrows(self._last_A)
                    or saved['last_response']['charge_current_density'] != hexrows(self._last_J)):
                raise InputError('saved component differs from the accepted boundary')
            if not isinstance(saved['files'], list) or not saved['files']:
                raise InputError('saved component must identify its immutable files')
        except BaseException:
            self.state = 'INVALID'
            raise
        return saved

    def finalize(self):
        if self.state != 'CLOSED':
            self.io.ch.send_command('EXIT')
            self.state = 'CLOSED'
