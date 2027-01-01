"""Experimental distributed A/c -> physical charge-current response exchange.

This is a response service, not an E/H FDTD integrator. dt is fixed. A failed
backend step invalidates the session; no cross-group rollback is promised.
"""
from .runtime import _hash
from .distributed import _plan_groups, _vote_summary, _rank_ids, _compact_ids, _point_ids, _RegularGroups
from . import _direct_response
from .errors import InputError, InputTypeError, RuntimeFailure
from array import array
from bisect import bisect_left
from operator import index as integer_index
from dataclasses import dataclass, field
from functools import cached_property
import numpy as np
import struct
import time
from collections.abc import Mapping
from .config import _copy_json, _freeze, _identifier


_INITIAL_CURRENT_ROWS = 1024
_CURRENT_SUM_ROWS = _direct_response._VECTOR_ROWS


@dataclass(frozen=True, slots=True, eq=False)
class _BindingRuns(Mapping):
    """One-based point IDs; each immutable layer ends at an inclusive ID."""
    ends: tuple
    materials: tuple

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __iter__(self):
        return iter(range(1, len(self) + 1))

    def __getitem__(self, point):
        try:
            point = integer_index(point)
        except TypeError:
            raise KeyError(point) from None
        if not 1 <= point <= len(self):
            raise KeyError(point)
        return self.materials[bisect_left(self.ends, point)]


@dataclass(frozen=True)
class SolverContext:
    """Callback view: group communicator only, no orchestration collectives."""
    solver_comm: object
    group_name: str
    point_ids: tuple
    point_records: object = None
    group_resources: dict = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True)
class MaterialBinding:
    key: str
    provider: object
    backend: object
    material_record: object = None

    def __post_init__(self):
        if self.material_record is not None:
            from .point_runs import _identity
            if not isinstance(self.material_record, Mapping):
                raise InputError('material_record must be an identity mapping')
            object.__setattr__(self, 'material_record', _freeze(_identity(dict(self.material_record))))


def _supported_group_sizes(backend, count, key):
    """Optional rank admission, shared by layout planning and direct sessions."""
    sizes=getattr(backend,'supported_group_sizes',None)
    if sizes is None:
        return None
    if (not isinstance(sizes,tuple) or not sizes
            or any(type(n) is not int or n<1 for n in sizes)
            or len(set(sizes))!=len(sizes)):
        raise InputError(key+': supported_group_sizes must be a nonempty tuple of unique positive integers')
    if count not in sizes:
        raise InputError(key+': ranks_per_point not in supported_group_sizes '+str(sizes))
    return tuple(sorted(sizes))


def _binding_attributes(b, owner_size, dt, field_contracts, response_phase):
    mode = b.backend.execution
    reduction = b.backend.reduction
    if not b.key or not b.provider.identity or not b.backend.identity:
        raise InputError('stable binding identities required')
    if mode not in ('collective', 'leader_only') or reduction not in ('sum', 'leader'):
        raise InputError('unsupported execution/reduction')
    if mode == 'leader_only' and owner_size != 1:
        raise InputError('leader-only backends require one rank per group')
    sizes = _supported_group_sizes(b.backend, owner_size, b.key)
    if getattr(b.backend, 'requires_response_phase', False) and response_phase is None:
        raise InputError('backend requires an explicit response phase')
    batch = getattr(b.backend, 'batch_updates', False)
    if type(batch) is not bool:
        raise InputError('batch_updates must be boolean')
    if batch and (field_contracts is not None or not callable(getattr(b.backend, 'open_group', None))):
        raise InputError('batch response requires an A-driven group factory')
    return (b.key, b.provider.identity, b.backend.identity, mode, reduction,
            float(dt), sizes, batch, getattr(b.backend, 'execution_mode', None))


def _regular_gid(groups, offset):
    if groups.pair_mask:
        ordinal = groups.pair_ordinal(offset)
        return ordinal + (ordinal >= groups.field_index)
    if groups.group_by_stripe:
        fields = len(_rank_ids(groups.field))
        q, extra = divmod((groups.count - 1) * len(groups.points), fields)
        row, owner = divmod(offset, fields)
        offset = owner * q + min(owner, extra) + row
    ordinal = offset // len(groups.points)
    return ordinal + (ordinal >= groups.field_index)


def _take_projectors(timing):
    """Detach private matrices, sharing existing group indices with timing."""
    from array import array
    def records():
        if timing.common:
            yield timing.common
        for packet in timing.groups or ():
            if packet:
                yield from packet[0]

    if not any('_current_projector' in record for record in records()):
        return {}
    common = (timing.common or {}).get('_current_projector')
    packets = tuple((tuple(r.get('_current_projector') for r in packet[0]), packet[1])
                    if packet else None for packet in timing.groups or ())
    # Broadcast records may be shared. Detach only the public timing tables.
    def public(record):
        if record and '_current_projector' in record:
            return {k: v for k, v in record.items() if k != '_current_projector'}
        return record

    timing.common = public(timing.common)
    if timing.groups is not None:
        timing.groups = tuple((tuple(map(public, packet[0])), packet[1]) if packet else None
                              for packet in timing.groups)
    groups = _plan_groups(timing.plan)
    regular = isinstance(groups, _RegularGroups)
    scattered = {}
    if regular:
        start = groups.points.start
        if groups.group_by_stripe or groups.pair_mask:
            # Index only mixed groups. Reconstructing a group for each lookup
            # repeats stripe sorting or pair-mask scans for every saved current.
            for gid, packet in enumerate(packets):
                if packet and packet[1]:
                    scattered[gid] = array('Q', (p - start for p in _point_ids(groups[gid])))
        points = range(start, start + (groups.count - 1) * len(groups.points))
    else:
        points = timing.plan.point_ids
        if packets:
            # Arbitrary interleaved IDs need only a packed group number per point.
            owners = array('I', [0]) * len(points)
            for gid, group in enumerate(groups):
                for point in _point_ids(group):
                    owners[bisect_left(points, point)] = gid

    class Projectors:
        def get(self, point):
            if regular:
                if point not in points:
                    return None
                gid = _regular_gid(groups, point - start)
            else:
                index = bisect_left(points, point)
                if index == len(points) or points[index] != point:
                    return None
                if not packets:
                    return common
                gid = owners[index]
            packet = packets[gid] if packets else None
            if not packet:
                return common
            matrices, refs = packet
            if not refs:
                return matrices[0]
            if gid in scattered:
                slot = bisect_left(scattered[gid], point - start)
            elif regular:
                slot = (point - start) % len(groups.points)
            else:
                slot = bisect_left(_point_ids(groups[gid]), point)
            return matrices[refs[slot]]

        def __contains__(self, point):
            return self.get(point) is not None

        def __getitem__(self, point):
            matrix = self.get(point)
            if matrix is None:
                raise KeyError(point)
            return matrix

    return Projectors()


def _layer_description(groups, bindings, count, dt, contracts, phase):
    """Emit the same canonical wire record as an expanded point dictionary."""
    if not isinstance(groups, _RegularGroups) or type(bindings) is not _BindingRuns:
        return None
    if (groups.points.start != 1 or len(bindings) != count or not bindings.ends
            or len(bindings.ends) != len(bindings.materials)):
        raise InputError('binding required for every point')
    start = 0
    for end in bindings.ends:
        if type(end) is not int or end <= start:
            raise InputError('invalid binding interval')
        start = end
    if count < 16 or len(bindings.ends)*8 >= count:
        return None
    slots, table, runs = {}, [], []
    start = 0
    for end, binding in zip(bindings.ends, bindings.materials, strict=True):
        item = _binding_attributes(binding, len(groups.ranks), dt, contracts, phase)
        slot, original = slots.setdefault(binding.key, (len(table), binding))
        if original is not binding:
            raise InputError('reuse the same MaterialBinding instance for one material key')
        if slot == len(table):
            if slot >= 256:
                return None
            table.append(item)
        elif item != table[slot]:
            return None
        if not runs or runs[-1][1] != slot:
            runs.append((start, slot))
        start = end
    if len(table) == 1:
        return 'uniform', table[0]
    return 'runs', tuple(table), tuple(runs)


def _binding_description(points, attributes):
    """Canonical ordered description for the existing two-stage admission vote."""
    count = len(points)
    if len(attributes) != count:
        raise InputError('binding descriptor count differs')
    if count < 16:
        return tuple(points), attributes
    ids = points if isinstance(points, range) else _compact_ids(points)
    first = attributes[0]
    if all(item is first or item == first for item in attributes):
        return ids, ('uniform', first)
    # Attribute values may contain unhashable custom identities. Index by the
    # already validated binding key, checking every repeated value exactly.
    table = []
    slots = {}
    indices = bytearray()
    changes = 0
    for item in attributes:
        slot = slots.setdefault(item[0], len(table))
        if slot == len(table):
            if slot >= 256 or slot >= count//2:
                return ids, attributes
            table.append(item)
        elif item is not table[slot] and item != table[slot]:
            # A backend may declare different supported sizes at different points.
            return ids, attributes
        if not indices or indices[-1] != slot:
            changes += 1
        indices.append(slot)
    if changes * 8 < count:
        # Each transition specifies the first offset of the new material.
        runs = tuple((i, slot) for i, slot in enumerate(indices)
                     if i == 0 or slot != indices[i-1])
        return ids, ('runs', tuple(table), runs)
    # A second occurrence of the first half identifies a candidate period.
    # Verify the entire tail, including an incomplete final repetition.
    view = memoryview(indices)
    period = indices.find(view[:count//2], 1)
    if 0 < period <= count//2 and view[period:] == view[:-period]:
        return ids, ('period', tuple(table), bytes(view[:period]))
    return ids, ('indices', tuple(table), bytes(indices))


def _point_owners(plan, points):
    """Index sorted group runs in transport order without a point-keyed dict."""
    owners = [None] * len(points)
    for gid, group in enumerate(_plan_groups(plan)):
        pos = 0
        for point in _point_ids(group):
            if pos == len(points) or points[pos] != point:
                pos = bisect_left(points, point, pos)
            if pos == len(points) or points[pos] != point or owners[pos] is not None:
                raise InputError('each point must have exactly one owner')
            owners[pos] = gid
            pos += 1
    if None in owners:
        raise InputError('each point must have exactly one owner')
    return owners


def _point_metadata(plan, record, mapping, *, layout=None):
    if record is None and mapping is None:
        return None
    from .point_runs import _record
    if record is None or not isinstance(mapping, Mapping):
        raise InputError('point_record and point_map must be supplied together')
    checked = _record(record)
    if layout is None:
        points = plan.point_ids
        group_ids = _point_owners(plan, points)
    else:
        points, group_ids = layout
    if (len(mapping) != len(points) or any(type(p) is not int for p in mapping)
            or any(p not in mapping for p in points)):
        raise InputError('point_map must cover exactly the integer transport points')
    entries = checked['points']
    if len(entries) != len(points):
        raise InputError('point record order must match explicit point_map in transport order')
    owners = []
    previous_gid = None
    groups = _plan_groups(plan)
    for p, gid, entry in zip(points, group_ids, entries, strict=True):
        _identifier(mapping[p], 'point_map value')
        if mapping[p] != entry['point_id']:
            raise InputError('point record order must match explicit point_map in transport order')
        if gid != previous_gid:
            group = groups[gid]
            # Adjacent points share the internal owner list. identity_record()
            # detaches each row separately before exposing it to a caller.
            ranks = list(_rank_ids(group))
            previous_gid = gid
        owners.append({'transport_point_id': p, 'point_id': mapping[p],
                       'group_name': group.name, 'ranks': ranks})
    return {'point_run': checked, 'mpi_point_map': owners}


def _point_description(metadata, identities):
    """The ordered binding keys and transport IDs travel in the same vote.

    _point_metadata checked label order and built each owner from the plan.
    Admission has also checked one exact identity per binding key.
    """
    if metadata is None:
        return None
    record = metadata['point_run']
    labels = tuple(entry['point_id'] for entry in record['points'])
    owners = []
    previous = None
    for i, row in enumerate(metadata['mpi_point_map']):
        name = row['group_name']
        if previous is None or name != previous['group_name'] or row['ranks'] != previous['ranks']:
            owners.append((i, name, _compact_ids(tuple(row['ranks']))))
            previous = row
    return record['schema'], record['run_id'], labels, identities, owners


def _contract_description(points, contracts, dt):
    """Separate repeated declarations from positions in transport order."""
    from .field_input import FieldContract
    declarations = []
    positions = []
    previous = None
    for i, point in enumerate(points):
        contract = contracts[point]
        if not isinstance(contract, FieldContract) or contract.timing.dt != dt:
            raise InputError('FieldContract with session dt required')
        timing = contract.timing
        outputs = timing.outputs
        if (len(outputs) != 1 or outputs[0].quantity != 'j' or outputs[0].offset not in (0, .5)
                or outputs[0].sampling != 'point' or timing.clock_offset != 0 or timing.t0 != 0):
            raise InputError('packet response requires point charge j at n*dt or (n+1/2)*dt from zero')
        if timing is not previous:
            timing_record = timing.to_dict()
            previous = timing
        attributes = (timing_record, dict(contract.units), contract.position_unit, contract.gauge)
        if not declarations or declarations[-1][1] != attributes:
            declarations.append((i, attributes))
        positions.append(tuple(contract.position.tolist()))
    if positions and all(position == positions[0] for position in positions):
        return declarations, ('uniform', positions[0])
    return declarations, ('ordered', positions)


def _response_timing(dt,integrator):
    """Response-service contract: endpoint A at n*dt in, charge current j at n*dt out."""
    from .timing import TimeSpec,InputPort,OutputPort
    return TimeSpec(dt,(InputPort('A'),),(OutputPort('j'),),integrator=integrator)


class _StepAdapter:
    """Retain accepted A for legacy two-endpoint callbacks."""
    def __init__(self, state):
        from ._hse_geometry import endpoint_projector
        self.state = state
        self._project = endpoint_projector(state)
        self._step = getattr(state, 'step', None)
        from ._native_group import _NativeStepper
        # Both native endpoint implementations take ownership internally.
        self._native_input = getattr(self._step, '__func__', None) is _NativeStepper._step_endpoint
        self.A = np.zeros(3)

    def step(self, A):
        if self._project is not None:
            A = self._project(A)
        if self._step is None:
            result = self.state.advance(self.A.copy(), A.copy())
        else:
            result = self._step(A if self._native_input else A.copy())
        self.A = A.copy()
        return result


_REPORT_BLOCK = 128
_MEASUREMENT_PHASES = ('A_distribution', 'material', 'j_collection')


class _Measurements:
    """Optional wall times; broken clocks never change the collective schedule."""
    def __init__(self):
        self.seconds = dict.fromkeys(_MEASUREMENT_PHASES, 0.)
        self.calls = dict.fromkeys(self.seconds, 0)
        self.errors = []

    def start(self):
        try:
            return time.perf_counter()
        except Exception as exc:
            self.errors.append(str(exc))
            return None

    def stop(self, name, start):
        self.calls[name] += 1
        end = self.start()
        if start is None or end is None or not np.isfinite(end-start) or end < start:
            self.seconds[name] = None
        elif self.seconds[name] is not None:
            self.seconds[name] += end-start


def _input_status_tree(leaders, root, origin, word):
    """Fold positive reporter codes to the field leader before owner delivery.

    Only the private, ordered leader communicator participates. Each non-root
    sends once after receiving from its children. No eager buffering required.
    The downlink is the existing owner payload, never a separate status Bcast.
    """
    size = leaders.size
    node = (leaders.rank - root) % size
    for child in (2 * node + 1, 2 * node + 2):
        if child < size:
            leaders.Recv(word, source=(root + child) % size, tag=27101)
            code = int(word[0])
            if code and (not origin or code < origin):
                origin = code
    if node:
        word[0] = origin
        leaders.Send(word, dest=(root + (node - 1) // 2) % size, tag=27101)
        return None
    return origin


class _InputBuffers:
    """Storage for the status tree and its downlink, including failed inputs."""
    def __init__(self, context, counts, packets, mpi):
        self.word = np.empty(1, dtype=np.int64) if context.is_leader else None
        self.outgoing = None
        if packets:
            if counts is not None:
                self.outgoing = [[0, None] for _ in counts]
            return
        self.received = np.empty(1 + 3 * len(_point_ids(context.group)))
        if counts is not None:
            sizes = [n + 1 for n in counts]
            self.headers = np.cumsum([0] + sizes[:-1], dtype=np.intp)
            self.outgoing = [np.empty(sum(sizes)), sizes, mpi.DOUBLE]

    def pack(self, send):
        packed, sizes, _ = self.outgoing
        values = send.ravel()
        src = dst = 0
        for size in sizes:
            packed[dst+1:dst+size] = values[src:src+size-1]
            src += size - 1
            dst += size

    def deliver(self, c, send, origin, packets):
        root = c.field_group
        status = _input_status_tree(c.leaders, root, origin, self.word)
        if packets:
            if self.outgoing is not None:
                for i, item in enumerate(self.outgoing):
                    item[0] = status
                    item[1] = None if status else send[i]
            try:
                return c.leaders.scatter(self.outgoing, root=root)
            finally:
                if self.outgoing is not None:
                    for item in self.outgoing:
                        item[1] = None
        if self.outgoing is not None:
            packed = self.outgoing[0]
            if status:
                packed.fill(0)
            packed[self.headers] = status
        c.leaders.Scatterv(self.outgoing, self.received, root=root)
        return self.received


_CURRENT_VECTOR = struct.Struct('<3d')
_ZERO_CURRENT = bytes(_CURRENT_VECTOR.size)


def _exchange_initial_currents(comm, records):
    """Build a cyclic interval per leader, then rotate to the agreed group order."""
    size = getattr(comm, 'size', 1)
    if size == 1:
        return bytes(records)
    rank = comm.rank
    first = len(records)
    # Track the byte offset of group zero, including an empty field group.
    zero = 0 if rank == 0 else -1
    widths = []
    width = size
    while width > 1:
        widths.append(width)
        width = (width + 1) // 2
    for target in reversed(widths):
        # Everyone holds [rank, rank + width). For an odd target, skip
        # the overlapping first group of the incoming interval.
        distance = target - width
        skip = first if distance < width else 0
        peer = (rank - distance) % size
        source = (rank + distance) % size
        header = np.array([len(records) - skip, zero - skip if zero >= 0 else -1], dtype=np.int64)
        received = np.empty_like(header)
        comm.Sendrecv(header, dest=peer, sendtag=27129, recvbuf=received, source=source, recvtag=27129)
        n, position = map(int, received)
        if zero < 0 and position >= 0:
            zero = len(records) + position
        incoming = np.empty(n, dtype=np.uint8)
        comm.Sendrecv(np.frombuffer(records, dtype=np.uint8, offset=skip), dest=peer, sendtag=27130,
                      recvbuf=incoming, source=source, recvtag=27130)
        records.extend(incoming)
        del incoming
        width = target
    if zero < 0:
        raise InputError('missing initial current group origin')
    view = memoryview(records)
    return b''.join((view[zero:], view[:zero]))


def _initial_summary(comm, error, records, count):
    """Report failures and both uniform cases in one fixed-size leader vote."""
    extended = len(records) != count
    flags = (int(bool(error)), int(extended or records.count(0) != count),
             int(extended or records.count(1) != count))
    if hasattr(comm, 'Allreduce'):
        from mpi4py import MPI
        result = np.empty(3, dtype=np.int64)
        comm.Allreduce(np.asarray(flags, dtype=np.int64), result, op=MPI.MAX)
    else:
        result = tuple(map(max, zip(*comm.allgather(flags))))
    failed, has_present, has_nonzero_or_missing = result
    return failed, (0 if not has_present else 1 if not has_nonzero_or_missing else None)


def _unpack_initial_currents(groups, packed):
    """Leader order and group point order are fixed by the admitted plan."""
    if isinstance(packed, int):
        if packed not in (0, 1):
            raise InputError('invalid uniform initial current record')
        return {p: None if packed == 0 else [0., 0., 0.] for g in groups for p in g.point_ids}
    records = {}
    offset = 0
    for group in groups:
        for point in _point_ids(group):
            if offset >= len(packed):
                raise InputError('missing initial current record')
            kind = packed[offset]
            offset += 1
            if kind == 0:
                records[point] = None
            elif kind == 1:
                records[point] = [0., 0., 0.]
            elif kind == 2 and offset + _CURRENT_VECTOR.size <= len(packed):
                records[point] = list(_CURRENT_VECTOR.unpack_from(packed, offset))
                offset += _CURRENT_VECTOR.size
            else:
                raise InputError('invalid initial current record')
    if offset != len(packed):
        raise InputError('extra initial current records')
    return records


class _CurrentBuffers:
    """Session-owned scratch only. Returned field currents never alias these arrays."""
    def __init__(self, session, status, rows, routes, mpi):
        c = session.context
        self.status, self.rows, self.routes = status, rows, routes
        self.outgoing = self.receive = self.scatter = None
        self.parts = []
        self.currents = np.empty((len(_point_ids(c.group)), 3))
        header = int(status)
        if c.is_leader and status:
            self.outgoing = np.empty(1 + 3 * len(_point_ids(c.group)))
        if c.group.role != 'field':
            return
        if c.is_leader:
            counts = [n + header for n in session._transport_counts]
            packed = np.empty(sum(counts))
            self.receive = [packed, counts, mpi.DOUBLE]
            self.size = sum(session._transport_counts) // 3
        else:
            self.size = len(c.plan.point_ids) if rows is not None or status else 0
        if rows is None and not status:
            return
        self.local = np.empty(header + 3 * (self.size if rows is None else len(rows)))
        if c.is_leader:
            indices = [None] * c.solver_comm.size if rows is None else routes
            sizes = [header + 3 * (self.size if ids is None else len(ids)) for ids in indices]
            if status:
                self.headers = np.cumsum([0] + sizes[:-1], dtype=np.intp)
            send = np.zeros(sum(sizes))
            self.scatter = [send, sizes, mpi.DOUBLE]
            offset = 0
            for ids, n in zip(indices, sizes, strict=True):
                self.parts.append((ids, send[offset+header:offset+n].reshape(-1, 3)))
                offset += n

    def unpack(self, session, result):
        packed, counts, _ = self.receive
        failure = session._unpack_current(packed, result, counts if self.status else None)
        if failure:
            return failure
        for ids, part in self.parts:
            if ids is None:
                part[:] = result
            else:
                np.take(result, ids, axis=0, out=part)
        return 0


@dataclass(frozen=True, slots=True)
class _MaterialBatch:
    key: str
    ids: tuple
    rows: object

    def update(self, factories, values, currents, publish):
        # A slice aliases the input. Fancy indexing already makes a private copy.
        inputs = values[self.rows]
        if isinstance(self.rows, slice):
            inputs = inputs.copy()
        raw = factories[self.key].step_group(self.ids, inputs)
        result = np.asarray(raw, dtype=np.float64)
        if result.shape != (len(self.ids), 3) or not np.isfinite(result).all():
            raise InputError('batch backend must return finite physical currents (points,3)')
        if publish:
            currents[self.rows] = result


class _MaterialPlan:
    """Local row order only. Restores can replace adapters without changing routes."""
    __slots__ = ('points', 'sums', 'blocks', 'batched', 'batches', 'whole_sum')

    def __init__(self, points, bindings):
        self.points = points
        self.sums = bytearray(len(points))
        self.batched = bytearray(len(points))
        groups = {}
        for i, point in enumerate(points):
            binding = bindings[point]
            self.sums[i] = binding.backend.reduction == 'sum'
            if getattr(binding.backend, 'batch_updates', False):
                self.batched[i] = 1
                if binding.key not in groups:
                    groups[binding.key] = array('q')
                groups[binding.key].append(i)

        # Only the first row invokes the factory, even for interleaved materials.
        self.batches = {}
        for key, rows in groups.items():
            first, stop = rows[0], rows[-1] + 1
            if stop - first == len(rows):
                selected = slice(first, stop)
                ids = tuple(points[selected])
            else:
                selected = np.asarray(rows, dtype=np.intp)
                ids = tuple(points[i] for i in rows)
            self.batches[first] = _MaterialBatch(key, ids, selected)
        self.whole_sum = (len(groups) == 1 and len(points) <= _CURRENT_SUM_ROWS
                          and all(self.sums) and all(self.batched)
                          and all(bindings[p] is bindings[points[0]] for p in points))

        # Keep contiguous SUM blocks as slices, including large uniform groups.
        indices = range(len(points)) if all(self.sums) else np.flatnonzero(self.sums)
        self.blocks = []
        for start in range(0, len(indices), _CURRENT_SUM_ROWS):
            block = indices[start:start + _CURRENT_SUM_ROWS]
            first, last = int(block[0]), int(block[-1])
            if last - first + 1 == len(block):
                block = range(first, last + 1)
            self.blocks.append(block)


class ResponseSession:
    """All context ranks participate, including the field group.

    Providers implement identity, prepare(context). Backends implement identity,
    execution ('collective' or 'leader_only'), reduction ('sum' or 'leader'),
    create_state(initial, point_id, dt, context). States implement
    step(A_new) -> 3-vector physical charge-current density and close().
    Optional response_phase runs explicitly after A routing and before material
    callbacks; it must drain cross-group work before returning or raising.
    Optional batch_updates=True declares factory.step_group(point_ids, A_rows);
    every row is validated before any batch result is consumed. This A-only
    factory path must not hide program-wide communication in subgroup callbacks.
    Optional field_contracts selects explicit step_fields(FieldPacket) -> j.
    Performance mode broadcasts A through shared-memory domain leaders when
    available. Current sums keep the original solver communicator by default.
    Set hierarchical_material=True on all ranks to also group blocking sums
    by domain. This can change rounding. Overlapped sums remain unchanged.
    Legacy advance(A_old,A_new) callbacks are adapted with owned accepted A.
    Every result is tagged implicitly by the fixed plan's point IDs and accepted
    step index. Initial A is zero; current is at the new endpoint. All units a.u.
    """
    def _store_bindings(self, bindings, local_points):
        # Preserve the caller's insertion order and exact binding identities.
        # Snapshot before callbacks; later changes to the input dict are private.
        self._binding_snapshot = None
        if type(bindings) is _BindingRuns:
            self._binding_snapshot = bindings
            self._local_bindings = {p: bindings[p] for p in local_points}
            return
        if len(bindings) <= len(local_points) * 2 or len(bindings) < 3:
            self._local_bindings = dict(bindings)
            return
        ids = _compact_ids(tuple(bindings))
        first = bindings[ids[0]]
        uniform = all(value is first for value in bindings.values())
        self._binding_snapshot = (ids, first if uniform else tuple(bindings.values()), uniform)
        self._local_bindings = {p: bindings[p] for p in local_points}

    @property
    def bindings(self):
        """Expand the independent full dictionary only on explicit public access."""
        if type(self._binding_snapshot) is _BindingRuns:
            self._local_bindings = dict(self._binding_snapshot)
            self._binding_snapshot = None
        elif self._binding_snapshot is not None:
            ids, values, uniform = self._binding_snapshot
            self._local_bindings = dict.fromkeys(ids, values) if uniform else dict(zip(ids, values))
            self._binding_snapshot = None
        return self._local_bindings

    @bindings.setter
    def bindings(self, values):
        self.__dict__.pop('_material_plan', None)
        self._local_bindings = values
        self._binding_snapshot = None

    @cached_property
    def _material_plan(self):
        return _MaterialPlan(_point_ids(self.context.group), self._local_bindings)

    def __init__(self,context,bindings,*,dt,point_record=None,point_map=None,field_contracts=None,execution_mode="performance",response_phase=None,
                 hierarchical_material=False):
        self.context=context;self.dt=dt;self.step_index=0;self.failed=False;self.closed=False;self._registered=False
        self._execution_mode = None
        self._measurements = _Measurements()
        self._adapters = {}
        self._point_metadata = None
        self._field_contracts = None
        self._group_factories={}
        self._group_resources={}
        self._response_phase = response_phase
        self._material_tree = None
        self._current_tree = None  # Optional borrowed reference, never freed separately.
        phase_record = None
        groups = _plan_groups(context.plan)
        regular = isinstance(groups, _RegularGroups)
        point_ids = (range(groups.points.start, groups.points.start + (groups.count-1)*len(groups.points))
                     if regular else context.plan.point_ids)
        self.states={}
        if type(bindings) not in (dict, _BindingRuns):
            bindings = dict(bindings)
        history_points = context.group.point_ids if context.group.role == 'material' else point_ids
        self._A = np.zeros((len(history_points), 3))
        error=None;descriptors=None
        try:
            from .ld import _execution_mode_name
            self._execution_mode = _execution_mode_name(execution_mode)
            if type(hierarchical_material) is not bool:
                raise InputError('hierarchical_material must be boolean')
            if not np.isfinite(dt) or dt<=0: raise InputError('positive finite dt required')
            layered = _layer_description(groups, bindings, len(point_ids), dt, field_contracts, response_phase)
            if layered is None and (len(bindings) != len(point_ids) or any(p not in bindings for p in point_ids)):
                raise InputError('binding required for every point')
            self._store_bindings(bindings, context.group.point_ids)
            if regular:
                owners = (_regular_gid(groups, i) for i in range(len(point_ids)))
                descriptors = layered if layered is not None else []
            else:
                owners = descriptors = _point_owners(context.plan, point_ids)
            self._point_metadata = _point_metadata(context.plan, point_record, point_map,
                                                   layout=(point_ids, owners))
            contract_record = None
            if field_contracts is not None:
                if (not isinstance(field_contracts, Mapping) or len(field_contracts) != len(point_ids)
                        or any(p not in field_contracts for p in point_ids)):
                    raise InputError('field contracts required for every point')
                self._field_contracts = dict(field_contracts)
                contract_record = _contract_description(point_ids, self._field_contracts, dt)
            local_points = context.group.point_ids
            self._local_rows = np.empty(len(local_points), dtype=np.intp)
            local = 0
            self._route_groups = []
            field = context.group.role == 'field'
            comm = context.solver_comm
            if regular:
                for i, p in enumerate(local_points):
                    self._local_rows[i] = point_ids.index(p)
                if field:
                    self._route_groups = [_regular_gid(groups, i) for i in range(comm.rank, len(point_ids), comm.size)]
            shared, keys, identities = {}, {}, {}
            check_points = layered is None or self._point_metadata is not None
            layer = 0
            for offset, p in enumerate(point_ids if check_points else ()):
                if layered is not None:
                    if p > bindings.ends[layer]:
                        layer += 1
                    b = bindings.materials[layer]
                else:
                    b = bindings[p]
                if self._point_metadata is not None:
                    entry = self._point_metadata['point_run']['points'][offset]
                    identity = {k: v for k, v in entry.items() if k != 'point_id'}
                    if b.material_record is not None and dict(b.material_record) != identity:
                        raise InputError('point identity differs from recorded binding')
                    if identities.setdefault(b.key, identity) != identity:
                        raise InputError('one cached binding key cannot identify different initial/material data')
                if layered is not None:
                    continue
                if keys.setdefault(b.key, b) is not b:
                    raise InputError('reuse the same MaterialBinding instance for one material key')
                if regular:
                    owner_size = len(groups.ranks)
                else:
                    gid = descriptors[offset]
                    owner_size = len(_rank_ids(groups[gid]))
                    if field and offset % comm.size == comm.rank:
                        self._route_groups.append(gid)
                    if local < len(local_points) and local_points[local] == p:
                        self._local_rows[local] = offset
                        local += 1
                attributes = _binding_attributes(b, owner_size, dt, field_contracts, response_phase)
                previous = shared.setdefault(b.key, attributes)
                value = previous if previous == attributes else attributes
                if regular:
                    descriptors.append(value)
                else:
                    descriptors[offset] = value
            if not regular and local != len(local_points):
                raise InputError('local points differ from transport plan')
            if response_phase is not None:
                if (field_contracts is not None or not getattr(response_phase, 'identity', None)
                        or not callable(getattr(response_phase, 'admit', None))
                        or not callable(getattr(response_phase, 'after_input', None))
                        or not callable(getattr(response_phase, 'commit', None))
                        or not callable(getattr(response_phase, 'discard', None))):
                    raise InputError('A-driven response phase with admit/after_input required')
                phase_record = response_phase.admit(context, bindings, dt)
            if layered is None:
                descriptor_ids, descriptors = _binding_description(point_ids, descriptors)
            else:
                descriptor_ids = point_ids
            point_description = _point_description(self._point_metadata, identities)
            del shared
            self._transport_rows = None
            self._transport_plan = context.plan if context.is_leader and context.group.role == 'field' else None
            # A first-input failure still needs one status header per group.
            self._transport_counts = None
            if self._transport_plan is not None:
                if regular:
                    self._transport_counts = [3 * len(groups.points)] * groups.count
                    self._transport_counts[groups.field_index] = 0
                else:
                    self._transport_counts = [3 * len(_point_ids(g)) for g in groups]
        except Exception as exc: error=f'{type(exc).__name__}: {exc}'
        self._agree(error)
        # Metadata agreement catches mismatched backend selection before callbacks.
        descriptors = (descriptor_ids, descriptors, point_description, contract_record, self.execution_mode, phase_record)
        if hierarchical_material and self.execution_mode == 'performance':
            descriptors += ('hierarchical_material',)
        # The same ordered descriptor is required everywhere. Propagate one
        # reference through the leaders instead of materializing every copy.
        reference = context.leaders.bcast(descriptors, root=0) if context.is_leader else None
        reference = context.solver_comm.bcast(reference, root=0)
        mismatch = reference != descriptors
        del reference, descriptors, point_description, contract_record, identities
        self._agree('binding descriptors differ across ranks' if mismatch else None)
        cache={}
        callback_records = None
        if self._point_metadata is not None:
            record = self._point_metadata['point_run']
            callback_records = _freeze({
                p: {'run_id': record['run_id'], **record['points'][offset]}
                for p, offset in zip(context.group.point_ids, self._local_rows)
            })
        callback_context=SolverContext(context.solver_comm,context.group.name,context.group.point_ids,callback_records,self._group_resources)
        for point in context.group.point_ids:
            b=self._local_bindings[point];error=None
            try:
                if b.key not in cache: cache[b.key]=b.provider.prepare(callback_context)
            except Exception as exc: error=f'{type(exc).__name__}: {exc}'
            # Group-only agreement: groups can own different numbers of points.
            errors=context.solver_comm.allgather(error)
            if any(errors): error=str(errors);break
            try:
                if b.key not in self._group_factories:
                    opener=getattr(b.backend,'open_group',None)
                    factory=None if opener is None else opener(cache[b.key],dt,callback_context)
                    self._group_factories[b.key]=factory
                factory=self._group_factories[b.key]
                if getattr(b.backend, 'batch_updates', False) and not callable(getattr(factory, 'step_group', None)):
                    raise InputError('batch response factory must implement step_group')
                state=(b.backend.create_state(cache[b.key],point,dt,callback_context)
                       if factory is None else factory.new_state(point))
                _admit_response_state(state, self.states)
            except Exception as exc: error=f'{type(exc).__name__}: {exc}'
            errors=context.solver_comm.allgather(error)
            if any(errors): error=str(errors);break
            self.states[point]=state
            try:
                if self._field_contracts is None:
                    self._adapters[point] = _StepAdapter(state)
                else:
                    from .field_input import FieldAdapter
                    self._adapters[point]=FieldAdapter(state,self._field_contracts[point])
                    declared=getattr(state,'timing',None)
                    if declared is not None and declared.outputs!=self._field_contracts[point].timing.outputs:
                        raise InputError('backend output timing differs from charge-current contract')
            except Exception as exc: error=f'{type(exc).__name__}: {exc}'
            errors=context.solver_comm.allgather(error)
            if any(errors): error=str(errors);break
        # The preceding group vote agrees whether creation succeeded.
        # Include topology setup errors in the existing final agreement.
        if (not error and self.execution_mode == 'performance'
                and not field and field_contracts is None):
            try:
                self._material_tree = _direct_response._MaterialTree.create(comm)
                if hierarchical_material:
                    self._current_tree = self._material_tree
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
        if not error:
            try:
                points = self._material_plan.points
                self._ld_batch = self._sbe_batch = None
                if len(_rank_ids(context.group)) == 1 and field_contracts is None and response_phase is None:
                    self._ld_batch = _ld_point_batch(points, self._local_bindings, self.states)
                    if self._ld_batch is None and len(points) > 1:
                        self._sbe_batch = _sbe_point_batch(self, points)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
        try: self._agree(error)
        except Exception:
            self.failed=True
            # Only collectively completed states are owned by this session.
            # A failed create callback must release its own partial resources.
            self.close()
            raise
        context._dependents+=1;self._registered=True
        try:
            self._initial_groups = _plan_groups(context.plan)
            self._initial_payload = self._initial_current_records()
        except BaseException:
            self.failed = True
            self.close()
            raise

    @property
    def execution_mode(self):
        """Outer transport diagnostics; backend modes are selected separately."""
        return self._execution_mode

    def agree(self,error):
        """Collective validation agreement on all context ranks."""
        self._agree_group(error)

    def _agree_group(self, error, projector_digest=None):
        c=self.context
        if getattr(getattr(c, 'group', None), 'role', None) == 'field':
            failure = _direct_response.first_field_failure(c.solver_comm, error)
            group_error = failure[1] if failure else None
        elif projector_digest is not None:
            # Carry the signature on the existing timing validation collective.
            reports = c.solver_comm.allgather((error, projector_digest))
            group_error = next((msg for msg, _ in reports if msg), None)
            if not group_error and any(sig != projector_digest for _, sig in reports):
                group_error = 'current projector differs within material group'
        else:
            errors=c.solver_comm.allgather(error)
            group_error=next((e for e in errors if e),None)
        failure = None
        if c.is_leader and _vote_summary(c.leaders, group_error)[0]:
            errors=c.leaders.allgather(group_error)
            failure=next((e for e in errors if e),None)
        failure=c.solver_comm.bcast(failure,root=0)
        if failure: raise InputError(failure)

    _agree = agree  # Compatibility for existing callers.

    def identity_record(self):
        """Detached agreed point/ownership metadata, or None on the legacy path."""
        return _copy_json(self._point_metadata)

    def save_arrays(self, directory=None, arrays=None, *, point_axes=None, metadata=None):
        """Collective output; only field leader provides arguments and receives archive.

        No additional stepping or units conversion. Errors propagate to every rank.
        Output must follow plan.point_ids order. Does not create a restart.
        """
        from .point_runs import _axes
        from .outputs import save_arrays
        c = self.context
        writer = c.group.role == 'field' and c.is_leader
        error = None
        checked = info = None
        try:
            if self.closed or self.failed or self._point_metadata is None:
                raise InputError('saving point arrays requires an active identified session')
            if writer:
                if directory is None or not isinstance(arrays, Mapping):
                    raise InputError('field leader must supply directory and arrays')
                checked = {name: np.asarray(value) for name, value in arrays.items()}
                axes = _axes(point_axes, {name: value.shape for name, value in checked.items()}, len(c.plan.point_ids))
                info = _copy_json({} if metadata is None else metadata)
                if type(info) is not dict or set(info) & {'point_run', 'point_axes', 'mpi_point_map'}:
                    raise InputError('reserved point identity metadata keys')
                info.update(self.identity_record(), point_axes=axes)
            elif any(v is not None for v in (directory, arrays, point_axes, metadata)):
                raise InputError('only field leader supplies output arguments')
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        self.agree(error)
        archive = None
        error = None
        if writer:
            try:
                archive = save_arrays(directory, checked, metadata=info)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
        self.agree(error)
        return archive

    def timing_records(self):
        """Collective point timing declarations, returned on every rank."""
        return self._point_timing().expand()

    def _point_timing(self):
        from ._point_timing import PointTiming
        from .timing import matter_timing
        from pickle import dumps
        c = self.context
        from hashlib import sha256
        signature = sha256()
        table, slots, refs = [], {}, []
        error = None
        try:
            if len(self.states) != len(_point_ids(c.group)):
                raise InputError('timing ownership differs from parallel plan')
            for i, p in enumerate(c.group.point_ids):
                state = self.states[p]
                record = (self._field_contracts[p].timing if self._field_contracts is not None
                          else matter_timing(state, self.dt)).to_dict()
                if isinstance(state, _APacketState):
                    record['clock_mapping'] = state.clock_mapping
                projector = getattr(state, '_current_projector', None)
                enabled = bool(getattr(state, 'symmetry_enabled', False))
                if enabled and projector is None:
                    raise InputError('missing current projector for symmetry-enabled material')
                if projector is not None:
                    from ._hse_geometry import validate_current_projector
                    matrix = validate_current_projector(projector)
                    # Fixed byte order and positive zero for cross-rank comparison.
                    matrix = np.array(matrix, dtype='<f8', copy=True)
                    matrix[matrix == 0] = 0.
                    signature.update(dumps((i, p, enabled), protocol=4))
                    signature.update(matrix.tobytes())
                    projector = tuple(map(tuple, matrix.tolist()))
                if c.is_leader:
                    # Send the constraint with the existing compact point metadata.
                    if projector is not None:
                        record = dict(record, _current_projector=projector)
                    key = dumps(record, protocol=4)
                    slot = slots.setdefault(key, len(table))
                    if slot == len(table):
                        table.append(record)
                    if len(table) == 2 and not refs:
                        refs = [0] * i
                    if len(table) > 1:
                        refs.append(slot)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        self._agree_group(error, signature.digest())
        root = next((i for i, g in enumerate(_plan_groups(c.plan)) if g.point_ids), None)
        if root is None:
            return PointTiming(c.plan, None, None)
        payload = None
        if c.is_leader:
            common = c.leaders.bcast(table[0] if table else None, root=root)
            differs = len(table) > 1 or (bool(table) and dumps(common, protocol=4) not in slots)
            slots.clear()
            groups = None
            if _vote_summary(c.leaders, differs)[0]:
                groups = c.leaders.allgather((table, refs) if differs else None)
            payload = common, groups
        common, groups = c.solver_comm.bcast(payload, root=0)
        # Keep the previous index until every rank has built its local copy.
        error = None
        try:
            timing = PointTiming(c.plan, common, groups)
            projectors = _take_projectors(timing)
        except Exception as exc:
            error = f'current projector index: {type(exc).__name__}: {exc}'
        self.agree(error)
        self._current_projectors = projectors
        return timing

    @cached_property
    def initial_current(self):
        """Materialize the public dictionary locally, even after communicator close."""
        result = _unpack_initial_currents(self._initial_groups, self._initial_payload)
        self._initial_payload = None
        return result

    def _initial_current_records(self):
        """Read physical t=0 current without stepping; None means unavailable."""
        from mpi4py import MPI
        c = self.context
        records = bytearray()
        failure = None
        comm = c.solver_comm
        points = c.group.point_ids
        for start in range(0, len(points), _INITIAL_CURRENT_ROWS):
            chunk = points[start:start + _INITIAL_CURRENT_ROWS]
            # One presence count per point plus a group-wide read failure flag.
            counts = np.zeros(len(chunk) + 1, dtype=np.int64)
            values = np.empty((len(chunk), 3))
            summed = []
            error = None
            for i, p in enumerate(chunk):
                try:
                    state = self.states[p]
                    value = getattr(state, 'initial_current', None)
                    if value is None:
                        value = getattr(state, 'current', None)
                    if value is None:
                        continue
                    value = np.asarray(value, dtype=float)
                    if value.shape != (3,) or not np.isfinite(value).all():
                        raise InputError('initial current must be a finite 3-vector')
                    values[i] = value
                    counts[i] = 1
                    if self._local_bindings[p].backend.reduction == 'sum':
                        summed.append(i)
                except Exception as exc:
                    if error is None:
                        error = (i, f'point={p} {type(exc).__name__}: {exc}')
                    counts[-1] = 1
            if hasattr(comm, 'Allreduce'):
                size = comm.size
                if size > 1:
                    comm.Allreduce(counts.copy(), counts, op=MPI.SUM)
            else:
                # Object-only communicators may expose neither size nor typed buffers.
                votes = comm.allgather(counts)
                size = len(votes)
                counts = np.sum(votes, axis=0)
            if counts[-1]:
                errors = comm.allgather(error) if size > 1 else [error]
                failure = min((e for e in errors if e), key=lambda e: e[0])[1]
                break
            inconsistent = np.flatnonzero((counts[:-1] != 0) & (counts[:-1] != size))
            if inconsistent.size:
                p = chunk[int(inconsistent[0])]
                failure = f'point={p} initial current availability differs within material group'
                break
            if summed and size > 1:
                # The last block has no further subgroup work before the
                # existing leader summary and status broadcast. Earlier
                # blocks require the same finite/error decision everywhere.
                last = start + len(chunk) == len(points)
                if (last and getattr(self, '_execution_mode', None) == 'performance'
                        and callable(getattr(comm, 'Reduce', None))):
                    reduced = np.empty((len(summed), 3)) if c.is_leader else None
                    comm.Reduce(values[summed], reduced, op=MPI.SUM, root=0)
                    if not c.is_leader:
                        continue
                elif hasattr(comm, 'Allreduce'):
                    reduced = np.empty((len(summed), 3))
                    comm.Allreduce(values[summed], reduced, op=MPI.SUM)
                else:
                    reduced = comm.allreduce(values[summed], op=MPI.SUM)
                finite = np.isfinite(reduced)
                if not finite.all():
                    p = chunk[summed[int(finite.argmin()) // 3]]
                    failure = f'point={p} nonfinite reduced initial current'
                    break
                values[summed] = reduced
            if c.is_leader:
                for i, value in enumerate(values):
                    if not counts[i]:
                        records.append(0)
                        continue
                    vector = _CURRENT_VECTOR.pack(*value)
                    if vector == _ZERO_CURRENT:
                        records.append(1)
                    else:
                        records.append(2)
                        records.extend(vector)
        payload = None
        if c.is_leader:
            failed, payload = _initial_summary(c.leaders, failure, records, len(_point_ids(c.group)))
            if failed:
                errors = c.leaders.allgather(failure)
                failure = next(e for e in errors if e)
            elif payload is None:
                payload = _exchange_initial_currents(c.leaders, records)
        failure, payload = c.solver_comm.bcast((failure, payload), root=0)
        if failure:
            raise InputError(failure)
        return payload

    def _writer_measurements(self, m, received):
        """Collect at most one block of solver ranks on each block owner."""
        c = self.context
        writer = c.group_id == c._writer_group
        ranks = _rank_ids(_plan_groups(c.plan)[c.group_id])
        local = (tuple(m.seconds[k] for k in _MEASUREMENT_PHASES),
                 tuple(m.calls[k] for k in _MEASUREMENT_PHASES), list(m.errors), received)
        if len(ranks) <= _REPORT_BLOCK:
            rows = c.solver_comm.gather(local, root=ranks.index(0) if writer else 0)
            if rows is None:
                return None
            owner = 0 if writer else ranks[0]
        else:
            index = c.solver_comm.rank
            start = index - index % _REPORT_BLOCK
            members = ranks[start:start + _REPORT_BLOCK]
            # Zero collects its own block directly, even when it is not first.
            owner = 0 if 0 in members else members[0]
            if ranks[index] != owner:
                c._error_comm.ssend(local, dest=owner, tag=27139)
                return None
            rows = [local if rank == owner else c._error_comm.recv(source=rank, tag=27139)
                    for rank in members]
        if owner != 0:
            c._error_comm.ssend(rows, dest=0, tag=27137)
            return None
        return self._measurement_rows(rows)

    def _measurement_rows(self, own):
        c = self.context
        for group in _plan_groups(c.plan):
            for start in range(0, len(_rank_ids(group)), _REPORT_BLOCK):
                members = _rank_ids(group)[start:start + _REPORT_BLOCK]
                if 0 in members:
                    rows, own = own, None
                else:
                    rows = c._error_comm.recv(source=members[0], tag=27137)
                for rank, (seconds, calls, errors, count) in enumerate(rows, start):
                    yield {'group': group.name, 'solver_rank': rank,
                           'seconds': dict(zip(_MEASUREMENT_PHASES, seconds)),
                           'calls': dict(zip(_MEASUREMENT_PHASES, calls)),
                           'measurement_errors': errors, 'received_current_rows': count}
                del rows

    def route_diagnostics(self):
        """Return startup load estimates on any rank, without communication.

        Available after direct A/J coupling setup, otherwise None. Counts one
        send or receive per peer per direction per electronic update. Only
        logical vector bytes are counted, excluding status, subgroup traffic,
        solver work and shared field samples. Ties use field communicator order.
        """
        return _direct_response.route_diagnostics(self)

    def communication_report(self, *, writer_only=False):
        """Collective per-rank wall times (including collective wait, no barriers).

        Payload bytes are logical arrays per step, not network traffic. Material
        time includes backend work, its subgroup reductions and error agreement.
        Clock failure yields null times and does not fail a calculation.
        All ranks must use the same writer_only flag. When true only rank zero
        of the original world receives the report. Other ranks return None.
        """
        c = self.context
        m = self._measurements
        received = len(self._field_local_rows) if hasattr(self, '_field_local_rows') else None
        if writer_only:
            ranks = self._writer_measurements(m, received)
            if ranks is None:
                return None
        else:
            local = {'group': c.group.name, 'solver_rank': c.solver_comm.rank,
                     'seconds': dict(m.seconds), 'calls': dict(m.calls),
                     'measurement_errors': list(m.errors), 'received_current_rows': received}
            rows = c.solver_comm.gather(local, root=0)
            groups = c.leaders.allgather(rows) if c.is_leader else None
            groups = c.solver_comm.bcast(groups, root=0)
            ranks = [row for group in groups for row in group]
        report = self._communication_header()
        report['received_A_rows_by_group'] = {g.name: len(_point_ids(g)) for g in _plan_groups(c.plan)}
        report['ranks'] = list(ranks) if writer_only else ranks
        return report

    def _communication_header(self):
        vector_bytes = sum(len(_point_ids(g)) for g in _plan_groups(self.context.plan)) * 3 * 8
        return {'schema': 'salmonpy.communication/1', 'steps': self.step_index,
                'route_diagnostics': self.route_diagnostics(),
                'logical_A_bytes_per_step': vector_bytes if self._field_contracts is None else None,
                'logical_field_value_bytes_per_step': (vector_bytes if self._field_contracts is None
                    else sum(len(v.units) for v in self._field_contracts.values())*3*8),
                'field_metadata_bytes_counted': False,
                'input_routing': ('direct field-owner A/J; material subgroup distribution'
                                  if getattr(self, '_direct_enabled', False) else
                                  'owner-only Scatterv/scatter; subgroup broadcast only for owned points'),
                'response_A_history_scope': 'field: global or owner rows; material: group point order',
                'logical_j_bytes_per_step': vector_bytes}

    def save_communication_report(self, path):
        """Collectively stream a new communication/1 JSON file on world rank zero.

        Only rank zero uses path. All ranks participate and receive write errors.
        The destination directory must exist and support hard links.
        """
        from pathlib import Path
        import os
        import tempfile

        received = len(self._field_local_rows) if hasattr(self, '_field_local_rows') else None
        rows = self._writer_measurements(self._measurements, received)
        failure = None
        if rows is not None:
            try:
                target = Path(path)
                stream = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=target.parent,
                                                     delete=False)
                try:
                    with stream:
                        self._write_communication_json(stream, rows)
                    os.link(stream.name, target)
                finally:
                    Path(stream.name).unlink(missing_ok=True)
            except Exception as exc:
                failure = f'{type(exc).__name__}: {exc}'
                # A failed writer must still receive every synchronous group send.
                for _ in rows:
                    pass
        failure = self.context._error_comm.bcast(failure, root=0)
        if failure is not None:
            raise RuntimeFailure('communication report output failed: ' + failure)

    def _write_communication_json(self, stream, rows):
        import json
        stream.write(json.dumps(self._communication_header(), allow_nan=False)[:-1])
        stream.write(',"received_A_rows_by_group":{')
        for i, group in enumerate(_plan_groups(self.context.plan)):
            if i:
                stream.write(',')
            stream.write(json.dumps(group.name) + ':' + str(len(group.point_ids)))
        stream.write('},"ranks":[')
        for i, row in enumerate(rows):
            if i:
                stream.write(',')
            stream.write(json.dumps(row, allow_nan=False))
        stream.write(']}\n')

    def _transport_failure(self,origin,error):
        """All groups know origin from data headers before entering this Bcast."""
        c=self.context
        parent=c._error_comm
        message=parent.bcast(error if parent.rank==origin else None,root=origin)
        raise InputError(message)

    def _prepare_transport_order(self):
        """Only the field leader on the collective path needs a permutation."""
        if self._transport_plan is None:
            return
        groups = _plan_groups(self._transport_plan)
        # SolverGroup already sorts its own IDs. Check boundaries between groups.
        last = -1
        for group in groups:
            if not group.point_ids:
                continue
            if group.point_ids[0] <= last:
                index = {p: i for i, p in enumerate(self._transport_plan.point_ids)}
                self._transport_rows = np.fromiter(
                    (index[p] for g in groups for p in g.point_ids), dtype=np.intp, count=len(index))
                break
            last = group.point_ids[-1]
        self._transport_plan = None

    def _unpack_current(self, packed, result, counts):
        """Write directly in point order. Only framed messages carry a rank flag."""
        rows = self._transport_rows
        if counts is None:
            result[slice(None) if rows is None else rows] = packed.reshape(-1, 3)
            return 0
        offset = point = failure = 0
        for count in counts:
            flag = int(packed[offset])
            if flag and (not failure or flag < failure):
                failure = flag
            end = offset + count
            values = packed[offset + 1:end].reshape(-1, 3)
            span = slice(point, point + len(values))
            result[span if rows is None else rows[span]] = values
            point += len(values)
            offset = end
        return failure

    def _prepare_input_buffers(self, packets, mpi):
        if getattr(self, '_input_buffers', None) is not None:
            return
        error = None
        try:
            candidate = _InputBuffers(self.context, self._transport_counts, packets, mpi)
        except Exception as exc:
            error = f'input buffers: {type(exc).__name__}: {exc}'
        # Publish only after every participant can receive even a failure header.
        self._agree(error)
        self._input_buffers = candidate

    def _take_drive_buffer(self):
        # Only a completed exchange returns its scratch space to the session.
        local = self.__dict__.pop('_drive_scratch', None)
        return local if local is not None else np.empty((len(_point_ids(self.context.group)), 3))

    def _prepare_direct_buffers(self):
        local = self._take_drive_buffer()
        currents = self.__dict__.pop('_direct_current_scratch', None)
        if currents is None:
            currents = np.empty_like(local)
        # The caller may keep the returned field result across steps.
        result = np.zeros(self._A.shape) if self.context.group.role == 'field' else None
        return local, currents, result

    def _input_with_status(self,send,error,*,field_packets,local=None):
        """Fold group failures and carry the decision with each owner input."""
        c=self.context
        direct = not field_packets and getattr(self, '_direct_enabled', False)
        if direct and c.group.role == 'field':
            origin = _rank_ids(c.group)[c.solver_comm.rank] + 1 if error else 0
            group_error = error
        else:
            errors=c.solver_comm.allgather(error) if c.solver_comm.size>1 else [error]
            bad=next((i for i,e in enumerate(errors) if e),None)
            origin=c.group.ranks[bad]+1 if bad is not None else 0
            group_error=errors[bad] if bad is not None else None
        if direct:
            status, local = _direct_response.distribute(c, self._direct_routes, send, origin, local=local)
            if status:
                self.failed = True
                self._transport_failure(status - 1, group_error)
            return local
        received=None;status=0
        if c.is_leader:
            received = self._input_buffers.deliver(c, send, origin, field_packets)
        if field_packets:
            if c.solver_comm.size>1:received=c.solver_comm.bcast(received,root=0)
            status,payload=received
        else:
            if not c.is_leader:received=self._input_buffers.received
            if c.solver_comm.size>1:c.solver_comm.Bcast(received,root=0)
            status=int(received[0]);payload=received[1:].reshape(-1,3)
        if status:self._transport_failure(status-1,group_error)
        return (payload or {}) if field_packets else payload

    def _prepare_current_buffers(self, status, mpi):
        c = self.context
        rows = getattr(self, '_field_local_rows', None)
        routes = getattr(self, '_field_current_rows_by_rank', None)
        buf = getattr(self, '_current_buffers', None)
        if buf is None or buf.status != status or buf.rows is not rows or buf.routes is not routes:
            buf = _CurrentBuffers(self, status, rows, routes, mpi)
            self._current_buffers = buf
        needs_result = c.group.role == 'field' and (c.is_leader or status or rows is not None)
        result = np.zeros((buf.size, 3)) if needs_result else None
        return buf, result

    def _collect_current(self, buffers, currents, error, origin, fail_fast):
        c = self.context
        buf, result = buffers
        status = 0
        if c.is_leader:
            outgoing = currents.ravel()
            if buf.status:
                buf.outgoing[0] = origin + 1 if error else 0
                buf.outgoing[1:] = outgoing
                outgoing = buf.outgoing
            c.leaders.Gatherv(outgoing, buf.receive, root=c.field_group)
            if buf.receive is not None:
                try:
                    status = buf.unpack(self, result)
                except Exception as exc:
                    if fail_fast:
                        raise
                    error = f'current packing: {type(exc).__name__}: {exc}'
                    status = _rank_ids(c.group)[0] + 1
                if buf.status:
                    # Protected retries reuse this buffer, including empty owners.
                    buf.scatter[0][buf.headers] = status
            if buf.status:
                status = c.leaders.bcast(status, root=c.field_group)
        # All updates return fixed-size rows even on failure. Vote once before publication.
        if not buf.status and not fail_fast:
            self._agree(error)
        if c.group.role == 'field':
            if buf.rows is None and not buf.status:
                return c.solver_comm.bcast(result, root=0)
            if c.solver_comm.size > 1:
                c.solver_comm.Scatterv(buf.scatter, buf.local, root=0)
            else:
                buf.local[:] = buf.scatter[0]
            if buf.status:
                status = int(buf.local[0])
            if not c.is_leader and not status:
                values = buf.local[int(buf.status):].reshape(-1, 3)
                if buf.rows is None:
                    result[:] = values
                else:
                    result[buf.rows] = values
        elif buf.status and c.solver_comm.size > 1:
            status = c.solver_comm.bcast(status, root=0)
        if status:
            self._transport_failure(status - 1, error)
        return result

    def _step(self,A,*,field_packets=False,upstream_error=None,transport_status=False,fail_fast=False):
        """Direct coupling supplies A on field ranks, otherwise only on the field leader.

        Returns ordered physical current on field ranks, None on material
        ranks. Distributed performance returns owner rows. Checked coupling keeps full J on the leader; only
        configured owner rows are meaningful on other field ranks. Standalone
        sessions retain the replicated result. User callbacks may use solver_comm
        but not any outer communicator.
        """
        if self.closed or self.context.closed:
            raise InputError('session is not usable')
        from mpi4py import MPI
        c=self.context;error=upstream_error
        # Even a rejected call must use the session's agreed wire format on every rank.
        requested_packets = field_packets
        field_packets = self._field_contracts is not None
        direct = not field_packets and transport_status and getattr(self, '_direct_enabled', False)
        framed = transport_status and not fail_fast and not direct
        if framed:
            self._prepare_input_buffers(field_packets, MPI)
        send=None;field_values=None;local_values=None
        try:
            if not direct and hasattr(self, '_deferred_scatter_points'):
                routes = _direct_response.gather_field_rows(
                    c.solver_comm, self._field_local_rows, self._deferred_scatter_points)
                if c.is_leader:
                    self._field_current_rows_by_rank = routes
                del self._deferred_scatter_points
            if error is not None:raise InputError(error)
            if self.failed: raise InputError('session is not usable')
            if requested_packets != field_packets:
                raise InputError('use step_fields with declared field contracts, otherwise step(A)')
            if field_packets:
                values=self._pack_fields(A)
                if c.group.role=='field' and c.is_leader:
                    self._prepare_transport_order()
                    send=[{p:values[p] for p in group.point_ids} for group in _plan_groups(c.plan)]
            else:
                if direct:
                    local_values, direct_currents, direct_result = self._prepare_direct_buffers()
                elif not framed:
                    local_values = self._take_drive_buffer()
                if c.group.role=='field' and (c.is_leader or direct):
                    rows = getattr(self, '_owned_rows', None)
                    if direct and rows is not None:
                        if np.shape(A) == (len(rows), 3):
                            field_values = np.array(A, dtype=np.float64, order='C', copy=True)
                        elif np.shape(A) == (len(c.plan.point_ids), 3):
                            field_values = np.asarray(A, dtype=np.float64)[rows]
                        else:
                            raise InputError('field point shape differs from plan')
                    else:
                        field_values=np.array(A,dtype=np.float64,order='C',copy=True)
                    if field_values.shape!=self._A.shape or ((fail_fast or self.execution_mode=="checked") and not np.isfinite(field_values).all()):
                        raise InputError('finite A array of shape (points,3) required')
                    if direct and self._direct_routes.row_count != len(field_values):
                        raise InputError('bad A shape for direct routes')
                    send = field_values
                    if not direct:
                        self._prepare_transport_order()
                        if self._transport_rows is not None:
                            send = field_values[self._transport_rows]
                elif A is not None:
                    raise InputError('only field leader supplies A')
            if not direct:
                buffers = self._prepare_current_buffers(framed, MPI)
                if framed and not field_packets and send is not None:
                    self._input_buffers.pack(send)
        except Exception as exc: error=f'{type(exc).__name__}: {exc}'
        if fail_fast and error:
            raise InputError(error)
        if transport_status and not fail_fast:
            started=self._measurements.start()
            received=self._input_with_status(send,error,field_packets=field_packets,local=local_values)
            if field_packets:values=received
            else:local_values=received
        else:
            if not fail_fast:
                self._agree(error)
            started = self._measurements.start()
            if direct:
                _direct_response.send_drives(c, self._direct_routes, send, local_values, session=self)
            elif field_packets:
                values=c.leaders.scatter(send,root=c.field_group) if c.is_leader else None
                if _point_ids(c.group):
                    if c.solver_comm.size>1:values=c.solver_comm.bcast(values,root=0)
                else:values={}
            else:
                if c.is_leader:
                    c.leaders.Scatterv([send,self._transport_counts,MPI.DOUBLE] if c.group.role=='field' else None,
                                       local_values,root=c.field_group)
                if _point_ids(c.group) and c.solver_comm.size>1:
                    drive_comm = getattr(self, '_material_tree', None) or c.solver_comm
                    drive_comm.Bcast(local_values, root=0)
        if field_packets:
            from .field_input import FieldPacket, FieldValue
            error=None
            try:
                if not isinstance(values,dict) or set(values)!=set(c.group.point_ids):
                    raise InputError('received packet IDs differ from the owning group')
                values={p:FieldPacket(**{q:FieldValue._from_transport(**v,checked=fail_fast or self.execution_mode=="checked") for q,v in packet.items()})
                        for p,packet in values.items()}
                for p in c.group.point_ids:
                    self._field_contracts[p].validate(values[p],step_index=self.step_index+1)
            except Exception as exc:error=f'{type(exc).__name__}: {exc}'
            if fail_fast:
                if error:
                    raise InputError(error)
            else:
                self._agree(error)
        # Validate the reconstructed float64 rows, never the compression marker.
        # This path can abort locally before a phase hook or backend sees bad A.
        if fail_fast and not field_packets and getattr(self, '_material_tree', None) is not None:
            self._material_tree.validate(local_values, _point_ids(c.group), range(len(local_values)),
                                         'hierarchical A')
        self._measurements.stop('A_distribution', started)
        started = self._measurements.start()
        phase_error = None
        if self._response_phase is not None:
            try:
                self._response_phase.after_input(self, local_values)
            except Exception as exc:
                phase_error = f'{type(exc).__name__}: {exc}'
        if fail_fast and phase_error:
            raise InputError(phase_error)
        early = None
        if direct and fail_fast and self._response_phase is None and c.group.role != 'field' and c.is_leader:
            prefix = getattr(self._direct_routes, 'current_prefix', ())
            if prefix and prefix[0][0] + 1 < len(local_values):
                early = (prefix, [])
        currents, error, error_origin = self._material_update(
            local_values, values if field_packets else None, field_packets=field_packets,
            admission_error=phase_error, fail_fast=fail_fast, early=early,
            currents=direct_currents if direct else buffers[0].currents,
        )
        if direct and c.is_leader and c.group.role != 'field' and not error:
            if currents.shape != (self._direct_routes.row_count, 3):
                error = 'bad J shape for direct routes'
                error_origin = _rank_ids(c.group)[0]
        if fail_fast and error:
            raise InputError(error)
        try:
            self._measurements.stop('material', started)
            started = self._measurements.start()
            if not direct:
                result = self._collect_current(buffers, currents, error, error_origin, fail_fast)
            elif fail_fast:
                result = _direct_response.receive_currents(
                    c, self._direct_routes, currents, self._A.shape, posted=early[1] if early else (),
                    result=direct_result)
            else:
                status, result = _direct_response.collect(
                    c, self._direct_routes, currents, self._A.shape, error_origin + 1 if error else 0,
                    fuse_history=self._fuse_history, result=direct_result)
                if status:
                    self._transport_failure(status - 1, error)
        except Exception:
            self.failed = True
            if self._response_phase is not None:
                self._response_phase.discard()
            raise
        self._measurements.stop('j_collection', started)
        if self._response_phase is not None:
            self._response_phase.commit(self.step_index)
        if not field_packets:
            # Publish the accepted local history only after successful collection.
            if c.group.role=='field' and (c.is_leader or (direct and self._owned_rows is not None)):
                self._A=field_values
            elif _point_ids(c.group):
                self._A[:] = local_values
                if c.is_leader and getattr(self, '_observe_aj', False):
                    # Reduced material current, valid until the next response call.
                    self._aj_current = currents
            if not framed and self._response_phase is None:
                self._drive_scratch = local_values
                if direct:
                    self._direct_current_scratch = direct_currents
        self.step_index+=1
        return result

    def _material_update(self, local_values, values, *, field_packets, admission_error=None, fail_fast=False, early=None,
                         currents=None):
        """Run declared factory batches once, or preserve existing point callbacks."""
        from mpi4py import MPI
        c = self.context
        plan = self._material_plan
        points = plan.points
        if currents is None:
            currents = np.empty((len(points), 3))
        # Standalone point groups own independent native handles on one rank.
        # No per-point votes or reductions are needed. On failure the outer
        # transport still drains the group and invalidates the session.
        batch = getattr(self, '_ld_batch', None)
        sbe = getattr(self, '_sbe_batch', None)
        if (batch or sbe) and admission_error is None and early is None:
            try:
                if sbe:
                    sbe(self, local_values, currents)
                else:
                    api, ids, checked_ld = batch
                    field = local_values - self._A
                    np.negative(field, out=field)
                    field /= self.dt
                    api.advance_points(ids, field, currents, checked_ld)
                    if (fail_fast or self.execution_mode == 'checked') and not np.isfinite(currents).all():
                        raise InputError('nonfinite LD current')
                    for p, row in zip(points, local_values.copy()):
                        self._adapters[p].A = row
                return currents, None, None
            except Exception as exc:
                if fail_fast:
                    raise InputError(str(exc)) from exc
                currents.fill(0)
                return currents, f'{type(exc).__name__}: {exc}', c.group.ranks[0]
        currents.fill(0)
        error = admission_error
        error_origin = c.group.ranks[c.solver_comm.rank] if error else None
        pending = None
        blocks = iter(plan.blocks)
        comm = c.solver_comm
        post = getattr(comm, 'Ireduce', None) if fail_fast and not field_packets else None
        last_sum = int(plan.blocks[-1][-1]) if plan.blocks and callable(post) else None

        def publish(indices, rows, block, reduced):
            if reduced is None:
                return
            # Bound validation scratch independently of the MPI transfer size.
            for start in range(0, len(reduced), 16384):
                finite = np.isfinite(reduced[start:start + 16384])
                if not finite.all():
                    bad = points[indices[start + int(finite.argmin()) // 3]]
                    raise InputError(f'point={bad} nonfinite reduced current')
            if reduced is not block or not isinstance(rows, slice):
                currents[rows] = reduced

        next_poll = -1
        ready_at = early[0][0][0] if early else len(points)

        def progress_sum(wait):
            nonlocal next_poll
            # Keep the request and both buffers live until successful completion.
            # Never wait on an exception path: peers may still be in a backend.
            active = getattr(self, '_inflight_current_sum', None)
            if active is None:
                return
            request, indices, rows, block, reduced = active
            if not request.Test():
                if not wait:
                    # Give MPI progress opportunities after 1, 2, 4, ... later
                    # callbacks without polling every row of a large batch.
                    # If doubling skips the remaining work, give MPI one
                    # last progress opportunity before the final callback.
                    # A partial SUM also flushes before trailing leader work.
                    boundary = last_sum if last_sum > next_poll else len(points) - 1
                    next_poll = min(2 * next_poll - indices[-1], boundary - 1)
                    return
                request.Wait()
            self._inflight_current_sum = None
            next_poll = -1
            publish(indices, rows, block, reduced)

        def flush_sum():
            nonlocal pending, next_poll
            if pending is None:
                progress_sum(True)
                return
            indices, pending = pending, None
            last = indices[-1]
            rows = slice(indices.start, indices.stop) if isinstance(indices, range) else np.asarray(indices)
            # Only disjoint rows are read here. Prepare the next gather while
            # the previous request still owns its input and output buffers.
            block = currents[rows]
            progress_sum(True)
            overlap = callable(post) and last + 1 < len(points)
            # Keep the existing nonblocking path when work can overlap.
            tree = getattr(self, '_current_tree', None)
            if tree is not None and not overlap:
                reduced = tree.sum_current(block, points, indices)
            elif overlap or hasattr(comm, 'Reduce'):
                send, reduced = block, None
                if c.is_leader:
                    # Only the root can reduce directly into its contribution.
                    if hasattr(MPI, 'IN_PLACE'):
                        send, reduced = MPI.IN_PLACE, block
                    else:
                        reduced = np.empty_like(block)
                if overlap:
                    request = post(send, reduced, op=MPI.SUM, root=0)
                    self._inflight_current_sum = request, indices, rows, block, reduced
                    next_poll = last + 1
                    return
                comm.Reduce(send, reduced, op=MPI.SUM, root=0)
            else:
                reduced = np.empty_like(block)
                comm.Allreduce(block, reduced, op=MPI.SUM)
            publish(indices, rows, block, reduced)

        fast = fail_fast and not field_packets
        checked = self.execution_mode == "checked"
        for i, point in enumerate(points):
            batched = plan.batched[i]
            summed = plan.sums[i]
            try:
                if admission_error is not None:
                    raise InputError(admission_error)
                if batched:
                    if field_packets:
                        raise InputError('batch response requires endpoint A arrays')
                    batch = plan.batches.get(i)
                    if batch is not None:
                        batch.update(self._group_factories, local_values, currents, summed or c.is_leader)
                        if fast and plan.whole_sum:
                            for row, p in enumerate(points):
                                self._adapters[p].A = local_values[row].copy()
                            if comm.size > 1:
                                pending = next(blocks)
                            break
                    self._adapters[point].A = local_values[i].copy()
                    # Batch rows are validated and owned. Allreduce needs distinct input.
                    if summed and not fast:
                        j = currents[i].copy()
                else:
                    adapter = self._adapters[point]
                    raw = (adapter.step_fields(values[point]) if field_packets
                           else adapter.step(local_values[i]))
                    # Snapshot before collectives can let a backend reuse its scratch.
                    j = np.asarray(raw, dtype=np.float64) if fast else np.array(raw, dtype=np.float64, copy=True)
                    if j.shape != (3,) or ((fail_fast or checked) and not np.isfinite(j).all()):
                        raise InputError('backend must return finite physical current density (3,)')
            except Exception as exc: error=f'{type(exc).__name__}: {exc}'
            if fail_fast:
                if error:
                    raise InputError(f'point={point} {error}')
            else:
                errors=c.solver_comm.allgather(error)
                if any(errors):
                    error_origin=c.group.ranks[next(i for i,e in enumerate(errors) if e)]
                    error=str(errors);break
            if fast and summed:
                if not batched:
                    currents[i] = j
                if comm.size > 1:
                    if pending is None:
                        pending = next(blocks)
                    if i == pending[-1] and (len(pending) == _CURRENT_SUM_ROWS or i == last_sum):
                        flush_sum()
                    elif (next_poll > i and len(pending) == _CURRENT_SUM_ROWS
                          and len(pending) > 1 and i == pending[-2]):
                        # Give the previous SUM a chance to advance before
                        # the next full block needs the request slot.
                        next_poll = i
            elif summed:
                c.solver_comm.Allreduce(j, currents[i], op=MPI.SUM)
                if fail_fast and not np.isfinite(currents[i]).all():
                    raise InputError(f'point={point} nonfinite reduced current')
            elif c.is_leader and not batched:
                currents[i] = j
            if i == next_poll and i + 1 < len(points):
                progress_sum(False)
            # Only finalized rows can leave the leader. Never wait for a SUM
            # here or inspect a reduction buffer still owned by MPI.
            if i >= ready_at and i + 1 < len(points):
                prefix, posted = early
                # A later SUM may already be accumulating. Its first row
                # bounds the finalized prefix, as does any earlier Ireduce.
                stop = pending[0] if pending is not None else i + 1
                active = getattr(self, '_inflight_current_sum', None)
                if active is not None:
                    stop = min(stop, active[1][0])
                while ready_at < stop:
                    _, peer, selected = prefix[len(posted)]
                    block = currents[selected]
                    request = c._error_comm.Isend(block, dest=peer, tag=27104)
                    posted.append((request, block, selected))
                    ready_at = prefix[len(posted)][0] if len(posted) < len(prefix) else len(points)
            if checked:
                if not np.isfinite(currents[i]).all(): error='nonfinite reduced current'
                errors=c.solver_comm.allgather(error)
                if any(errors):
                    error_origin=c.group.ranks[next(i for i,e in enumerate(errors) if e)]
                    error=str(errors);break
        flush_sum()
        return currents, error, error_origin

    def _pack_fields(self,fields):
        from .field_input import FieldPacket
        c=self.context
        if c.group.role!='field' or not c.is_leader:
            if fields is not None: raise InputError('only field leader supplies fields')
            return None
        if not isinstance(fields,Mapping) or set(fields)!=set(c.plan.point_ids):
            raise InputError('FieldPacket mapping must cover exactly transport point IDs')
        packed={}
        for point,contract in self._field_contracts.items():
            packet=fields[point]
            contract.validate(packet,step_index=self.step_index+1)
            packed[point]={}
            for q in contract.units:
                v=getattr(packet,q)
                packed[point][q]=dict(value=v.value.tolist(),time=v.time,position=v.position.tolist(),
                    unit=v.unit,position_unit=v.position_unit,sampling=v.sampling)
        return packed

    def _can_merge_field_admission(self,*,field_packets=False):
        """Initialization-only capability; public overrides require legacy dispatch."""
        method=self.step_fields if field_packets else self.step
        base=ResponseSession._merge_step_fields if field_packets else ResponseSession._merge_step
        return (getattr(method,'__func__',None) is base
                and getattr(self._step,'__func__',None) is ResponseSession._merge_impl)

    def _abort_step(self, error):
        """No MPI query, collective cleanup or retry on a local failure."""
        import sys
        self.failed = True
        c = self.context
        try:
            print(f'SALMONpy fatal rank={c.group.ranks[c.solver_comm.rank]} '
                  f'group={c.group.name} step={self.step_index + 1} '
                  f'{type(error).__name__}: {error}', file=sys.stderr, flush=True)
        finally:
            c._error_comm.Abort(1)
        raise RuntimeFailure('MPI_Abort returned unexpectedly')

    def _step_from_field(self,payload,error,*,field_packets=False):
        """Explicit upstream error; enabled only by unanimous setup negotiation.

        The coupling fixes response dispatch at initialization, not per rank/step.
        No upstream-error flag survives a call or needs checkpoint/rollback.
        """
        if self.closed or self.context.closed:
            raise InputError('session is not usable')
        if self.execution_mode == 'performance' and not getattr(self, '_protected_step', False):
            try:
                return self._step(payload, field_packets=field_packets, upstream_error=error,
                                  transport_status=True, fail_fast=True)
            except Exception as exc:
                self._abort_step(exc)
        return self._step(payload,field_packets=field_packets,upstream_error=error,transport_status=True)

    def step(self,A):
        """Collective legacy A/c endpoint input, supplied only by field leader."""
        return self._step(A)

    def step_fields(self,fields):
        """Collective explicit per-point A/E/H packets; returns charge current j.

        Contracts are required at construction. No interpolation, conversion or
        dipole-to-current normalization is performed. Only field leader supplies
        a mapping keyed by transport point IDs; all other ranks supply None.
        """
        return self._step(fields,field_packets=True)

    # Stable callable identities detect subclass, instance and class-level
    # overrides during setup without bypassing their public dispatch.
    _merge_step = step
    _merge_step_fields = step_fields
    _merge_impl = _step
    advance = step  # Existing prescribed-A entry point.

    def close(self):
        if self.closed: return
        error=None
        for point in self.context.group.point_ids:
            if point in self.states:
                try: self.states[point].close()
                except Exception as exc: error=f'{type(exc).__name__}: {exc}'
        for factory in self._group_factories.values():
            if factory is not None:
                try: factory.close()
                except Exception as exc: error=f'{type(exc).__name__}: {exc}'
        for resource in self._group_resources.values():
            try: resource.close()
            except Exception as exc: error=f'{type(exc).__name__}: {exc}'
        if getattr(self, '_material_tree', None) is not None:
            try: self._material_tree.close()
            except Exception as exc: error=f'{type(exc).__name__}: {exc}'
            self._current_tree = self._material_tree = None
        self._direct_enabled = False
        self._direct_routes = None
        self._input_buffers = None
        self._current_buffers = None
        self._drive_scratch = self._direct_current_scratch = None
        self._ld_batch = self._sbe_batch = None
        self.__dict__.pop('_material_plan', None)
        self.closed=True
        if self._registered:
            self.context._dependents-=1;self._registered=False
        self._agree(error)


class LDMaterialProvider:
    """Immutable LD parameters; no material state is shared across macro points."""
    def __init__(self,model):
        import hashlib,json
        from dataclasses import asdict
        from .ld import LorentzDrude,LDModelConfig,LDTensorModelConfig
        if isinstance(model,(LDModelConfig,LDTensorModelConfig)):model=LorentzDrude.from_config(model)
        if not isinstance(model,LorentzDrude): raise InputTypeError('LorentzDrude model or LD tensor config required')
        self._config=model.config
        self.identity='salmonpy.ld/'+hashlib.sha256(json.dumps(asdict(self._config),sort_keys=True).encode()).hexdigest()

    def prepare(self,context):
        from .ld import LorentzDrude
        return LorentzDrude.from_config(self._config)


def _sbe_point_batch(session, points):
    """Batch only built-in velocity-gauge states with the same native mode."""
    from .materials import _Backend, _EndpointState
    from .sbe import SBEState
    from .builtin_materials import ConfiguredState

    def raw(state):
        return state._raw._state if type(state._raw) is ConfiguredState else state._raw

    for p in points:
        state = session.states[p]
        if (type(session._local_bindings[p].backend) is not _Backend
                or type(state) is not _EndpointState or type(raw(state)) is not SBEState):
            return None
    first = raw(session.states[points[0]])
    api, checked = first._native_state.model.api, first._checked
    if api.points is None or any(raw(session.states[p])._checked != checked for p in points):
        return None
    ids = np.empty(len(points), dtype=np.int64)

    def update(response, values, currents):
        # A restore can replace both the endpoint objects and their handles.
        step = response.step_index
        if not np.isfinite((step+1)*response.dt) or not np.isfinite(values).all():
            raise InputError('invalid SBE time or input')
        for i, p in enumerate(points):
            endpoint = response.states[p]
            state = raw(endpoint)
            native = state._native_state
            if (endpoint._closed or endpoint._failed or state._closed
                    or state._steps != step or endpoint._steps != step
                    or state._dt != response.dt or state._time0 != 0.
                    or state._checked != checked or native.model.api is not api):
                raise InputError(f'invalid SBE endpoint at point {p}')
            ids[i] = native.handle.value
        accepted = values.copy()
        matter = np.empty_like(accepted)
        api.advance_points(ids, accepted, matter, checked)
        if not np.isfinite(matter).all():
            raise InputError('nonfinite SBE current')
        np.negative(matter, out=currents)
        for p, a, j in zip(points, accepted, matter):
            endpoint = response.states[p]
            state = raw(endpoint)
            state._current = state._native_state.current = j
            state._A = a
            state._steps = endpoint._steps = step+1
            response._adapters[p].A = a.copy()
    return update


def _ld_point_batch(points, bindings, states):
    """Use only built-in independent LD endpoints with a common native mode."""
    if len(points) < 2:
        return None
    handles = []
    mode = None
    for point in points:
        backend = bindings[point].backend
        if type(backend) is not LDResponseBackend:
            return None
        handle = states[point]._ld_handle
        if handle is None or (handles and (handle.api is not handles[0].api
                                          or backend.execution_mode != mode)):
            return None
        mode = backend.execution_mode
        handles.append(handle)
    api = handles[0].api
    if api.points is not None:
        return api, np.array([h.handle.value for h in handles], dtype=np.int64), mode == 'checked'


class LDResponseBackend:
    """Standalone endpoint-A driver; NOT legacy semi-implicit E/H coupling.

    E_new=-(A_new-A_old)/dt drives the existing LDState.step. J is its physical
    current density. Initial E/P/J are zero. No FDTD Q or coefficient injection.
    """
    identity='salmonpy.ld.a-endpoints/1'
    execution='leader_only'
    reduction='leader'

    def __init__(self, *, execution_mode="performance"):
        from .ld import _execution_mode_name
        self._execution_mode = _execution_mode_name(execution_mode)

    @property
    def execution_mode(self):
        return self._execution_mode

    def create_state(self,initial,point_id,dt,context):
        if getattr(getattr(initial,'config',None),'epsilon_infinity',1.0)!=1.0:
            import warnings
            warnings.warn('LD A-endpoint current contains dispersive poles only; epsilon_infinity must be included by the field solver via D=epsilon_infinity*E+4*pi*P. It is not an extra current in this adapter.',RuntimeWarning,stacklevel=2)
        state=initial.new_state(dt=dt,execution_mode=self.execution_mode)
        from .ld import LDState, LorentzDrude, TensorLorentzDrude
        native = type(initial) in (LorentzDrude, TensorLorentzDrude) and type(state) is LDState
        class State:
            _ld_handle = state._native_state if native else None
            timing=_response_timing(dt,'LD driven by E_new = -(A_new-A_old)/dt; physical polarization current')
            def advance(self,old,new): return state.step(-(new-old)/dt)[1]
            def close(self): state.close()
        return State()


@dataclass(frozen=True)
class TDDFTPreparedState:
    """Provider-owned initial snapshot paired with its managed serial runtime.

    Custom providers can return this descriptor. The response backend independently
    verifies the runtime and matches the snapshot's executable checksum before use.
    """
    initial: object
    runtime: object


class TDDFTMaterialProvider:
    """Lazy immutable GS snapshot for process-isolated, serial native workers.

    A verified managed single-rank runtime is required. Material preparation does
    not invoke DFT: supply an existing GS bundle. Close the provider after sessions.
    Each macro point's worker copies the snapshot and owns its evolution history.
    """
    def __init__(self,directory,input_file,*,runtime,max_steps=1000,threads=1,timeout=300.,runtime_validation=None):
        from pathlib import Path
        import hashlib,json
        from .runtime import load_runtime
        from .sbe import _integer
        from .ld import _positive
        self._runtime=Path(runtime).expanduser().resolve()
        self._executable=load_runtime(self._runtime,required=['tddft','single-rank'],
            **({} if runtime_validation is None else {'validation':runtime_validation}))
        self._directory=Path(directory).expanduser().resolve()
        self._input=Path(input_file)
        if self._input.is_absolute() or '..' in self._input.parts: raise InputError('relative bundle input required')
        if not (self._directory/self._input).is_file(): raise InputError('missing TDDFT input file')
        self._max_steps=_integer(max_steps,'max_steps',1,2**31-2)
        self._threads=_integer(threads,'threads',1,2**31-1)
        self._timeout=_positive(timeout,'timeout')
        manifest=[]
        for p in sorted(self._directory.rglob('*')):
            if p.is_symlink(): raise InputError('bundle symlinks are unsupported')
            if p.is_file(): manifest.append((str(p.relative_to(self._directory)),_hash(p)))
            elif not p.is_dir(): raise InputError('nonregular bundle entry')
        self._manifest=tuple(manifest)
        record={'files':self._manifest,'input':str(self._input),'binary':self._executable.sha256,
                'max_steps':self._max_steps,'threads':self._threads,'timeout':self._timeout}
        self._identity='salmonpy.tddft.process/'+hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
        self._initial=None;self._closed=False

    @property
    def identity(self): return self._identity

    def prepare(self,context):
        from .tddft import TDDFTInitialState
        if self._closed: raise RuntimeFailure('TDDFT material provider is closed')
        if self._initial is None:
            initial=TDDFTInitialState.from_salmon(self._directory,self._input,executable=self._executable,
                      max_steps=self._max_steps,threads=self._threads,timeout=self._timeout)
            if initial.manifest!=self._manifest:
                initial.close()
                raise InputError('initial bundle changed after material identity was established')
            self._initial=initial
        return TDDFTPreparedState(self._initial,self._runtime)

    def close(self):
        if self._initial is not None: self._initial.close()
        self._closed=True

    def __enter__(self): return self
    def __exit__(self,*args): self.close()


class TDDFTResponseBackend:
    """Existing one-process-per-point TDDFT, not embedded subgroup MPI TDDFT.

    Returns the physical charge-current density that TDDFTState already reports
    (j = -SALMON electronic J); no further sign change here.
    Legacy middlepoint order/worker recovery remain owned by TDDFTState.
    """
    identity='salmonpy.tddft.middlepoint.process.charge/1'
    execution='leader_only'
    reduction='leader'

    def __init__(self,*,runtime_validation=None,execution_mode="performance"):
        from .ld import _execution_mode_name
        self._execution_mode=_execution_mode_name(execution_mode)
        self._runtime_validation=runtime_validation

    @property
    def execution_mode(self):return self._execution_mode

    def create_state(self,initial,point_id,dt,context):
        from .tddft import TDDFTInitialState
        from .runtime import load_runtime
        if not isinstance(initial,TDDFTPreparedState) or not isinstance(initial.initial,TDDFTInitialState):
            raise InputTypeError('TDDFTPreparedState with managed serial runtime required')
        verified=load_runtime(initial.runtime,required=['tddft','single-rank'],
            **({} if self._runtime_validation is None else {'validation':self._runtime_validation}))
        if verified.sha256!=initial.initial.executable.sha256:
            raise InputError('initial-state executable differs from verified serial runtime')
        from dataclasses import replace
        worker=replace(initial.initial,executable=verified).new_state(dt=dt,execution_mode=self.execution_mode)
        class State:
            timing=_response_timing(dt,'SALMON middlepoint TDDFT worker; charge current j')
            def __init__(self): self.A=np.zeros(3)
            @property
            def execution_mode(self):return worker.execution_mode
            def advance(self,old,new):
                if worker.execution_mode=="checked" and not np.array_equal(old,self.A): raise InputError('old A differs from accepted TDDFT state')
                current=worker.step(new)  # TDDFTState returns charge current j
                self.A=np.array(new,copy=True)
                return current
            def close(self): worker.close()
        return State()


class _APacketState:
    def __init__(self, raw, dt, phase, owner):
        from dataclasses import replace
        from .timing import TimeSpec, InputPort, OutputPort
        from .field_input import _real
        spec = getattr(raw, 'timing', None)
        if (not isinstance(spec, TimeSpec) or spec.dt != dt or spec.t0 != 0
                or spec.clock_offset != 0 or len(spec.inputs) != 1
                or len(spec.outputs) != 1 or spec.inputs[0] != InputPort('A')
                or spec.outputs[0] != OutputPort('j')):
            raise InputError('packet A binding requires explicit endpoint A/j timing')
        if not (callable(getattr(raw, 'step', None)) or callable(getattr(raw, 'advance', None))):
            raise InputError('A backend requires step or advance')
        initial_A = getattr(raw, 'A', np.zeros(3))
        if np.any(_real(initial_A, (3,), 'initial A') != 0):
            raise InputError('packet A binding requires zero initial A')
        self._raw = raw
        self._owner = owner
        self._phase = phase
        self._original = spec
        self._steps = 0
        self._closed = False
        self._failed = False
        self._adapter = _StepAdapter(raw)
        offset = 0 if phase == 'endpoint' else .5
        self.timing = replace(spec, inputs=(replace(spec.inputs[0], offset=offset),),
            outputs=(replace(spec.outputs[0], offset=offset),),
            integrator='explicit A packet '+phase+': '+spec.integrator)
        self._check_clock()

    @property
    def time(self):
        return self._steps*self.timing.dt

    @property
    def symmetry_enabled(self):
        return getattr(self._raw, 'symmetry_enabled', False)

    @property
    def _current_projector(self):
        return getattr(self._raw, '_current_projector', None)

    @property
    def clock_mapping(self):
        return {'schema':'salmonpy.A-packet-clock/1', 'field_phase':self._phase,
                'original':self._original.to_dict(), 'mapped':self.timing.to_dict()}

    @property
    def initial_current(self):
        value = getattr(self._raw, 'initial_current', None)
        if value is None and self._steps == 0:
            value = getattr(self._raw, 'current', None)
        return None if value is None else np.array(value, copy=True)

    def _check_clock(self):
        from .field_input import _real
        if getattr(self._raw, 'timing', None) != self._original:
            raise InputError('wrapped backend timing changed')
        actual = float(_real(getattr(self._raw, 'time', self.time), (), 'backend time'))
        tolerance = min(self.timing.dt*1e-3, max(self.timing.dt*1e-9,
            8*np.finfo(float).eps*max(abs(self.time), self.timing.dt)))
        if abs(actual-self.time) > tolerance:
            raise InputError('wrapped backend clock differs')

    def step_fields(self, packet):
        from .field_input import FieldPacket, FieldContract, _real
        if self._closed or self._failed:
            raise InputError('packet A state is closed or invalidated')
        self._check_clock()
        if not isinstance(packet, FieldPacket) or packet.A is None or packet.E is not None or packet.H is not None:
            raise InputError('packet A state requires only A')
        # Spatial matching is owned by the session's per-point contract.
        contract = FieldContract(self.timing, {'A':'A/c:au'}, packet.A.position, 'velocity')
        contract.validate(packet, step_index=self._steps+1)
        try:
            result = _real(self._adapter.step(packet.A.value), (3,), 'charge current')
            self._steps += 1
            self._check_clock()
        except BaseException:
            self._failed = True
            raise
        return result

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._raw.close()
            finally:
                self._owner._live[:] = [s for s in self._owner._live if s is not self._raw]


class _APacketBackend:
    def __init__(self, backend, phase):
        self._backend = backend
        self._live = []
        self._phase = phase
        self.identity = backend.identity+'/packet-A/'+phase+'/1'
        self.execution = backend.execution
        self.reduction = backend.reduction

    @property
    def supported_group_sizes(self):
        return getattr(self._backend,'supported_group_sizes',None)

    def create_state(self, initial, point_id, dt, context):
        raw = self._backend.create_state(initial, point_id, dt, context)
        if any(raw is state for state in self._live):
            raise InputError('backend reused a live mutable state across packet points')
        try:
            state = _APacketState(raw, dt, self._phase, self)
            self._live.append(raw)
            return state
        except BaseException:
            raw.close()
            raise


def packetize_A_binding(binding, *, field_phase):
    """Explicitly map an endpoint A/j binding onto packet clocks.

    field_phase is 'endpoint' (1D) or 'yee_half_step' (native E/H). This
    preserves the numerical A history and charge-current sign; it does not
    interpolate, change the worker clock, or add magnetic/length-gauge physics.
    The provider and material identity are borrowed unchanged. Requires zero
    initial A and an explicit endpoint TimeSpec from every created state.
    Only leader_only backends (one rank per material group) are supported.
    """
    if not isinstance(binding, MaterialBinding):
        raise InputTypeError('MaterialBinding required')
    if binding.backend.execution != 'leader_only':
        raise InputError('packet A adapter requires leader_only backend and one rank per material group')
    if field_phase not in ('endpoint', 'yee_half_step'):
        raise InputError('choose endpoint or yee_half_step explicitly')
    return MaterialBinding(binding.key, binding.provider,
        _APacketBackend(binding.backend, field_phase), binding.material_record)


def _admit_response_state(state, existing):
    """Reject aliases hidden by distinct packet wrappers within one session."""
    raw = state._raw if isinstance(state, _APacketState) else state
    for old in existing.values():
        owned = old._raw if isinstance(old, _APacketState) else old
        if raw is owned:
            if isinstance(state, _APacketState) and state is not old:
                # Abandon only the alias wrapper; the first owner must stay live.
                state._closed = True
                state._owner._live[:] = [s for s in state._owner._live if s is not raw]
            raise InputError('backend reused mutable state across response points')
