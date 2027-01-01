"""Checkpoint admission and explicit backend-owned execution.

Admission checks perform no I/O or callbacks. Checkpoint-index operations
explicitly read/write metadata and hash selected files, without backend calls.
Execution calls only explicitly bound backend functions. Hosts own MPI, storage, authentication and lifetimes.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import math
import hashlib
import json
from pathlib import PurePosixPath
from types import MappingProxyType
import threading
import time

from .config import _copy_json
from .errors import InputError, RuntimeFailure

__all__ = ['CheckpointCapability', 'check_checkpoint_compatibility',
           'CheckpointTarget', 'execute_checkpoint', 'CheckpointState',
           'restore_checkpoint', 'AtomicRestoreError', 'CheckpointSchedule',
           'inspect_native_checkpoint_bundle', 'inspect_embedded_eh_checkpoint_header']


def _text(value, name, *, empty=False):
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise InputError(name + ': string required')
    try:
        value.encode('utf-8')
    except UnicodeError as exc:
        raise InputError(name + ': valid Unicode required') from exc
    return value


@dataclass(frozen=True)
class CheckpointCapability:
    """Immutable declaration, not a certification of a backend implementation.

    format is a versioned caller-defined identifier. decomposition describes
    the actual subgroup layout; its product must match that group's rank count.
    Optional identity can pin a model/input/runtime digest chosen by the caller.
    """
    format: str
    modes: tuple
    decomposition: tuple
    identity: str = ''

    def __post_init__(self):
        _text(self.format, 'checkpoint format')
        _text(self.identity, 'checkpoint identity', empty=True)
        if (not isinstance(self.modes, tuple) or not self.modes
                or any(type(m) is not str or m not in ('save', 'restore') for m in self.modes)
                or len(set(self.modes)) != len(self.modes)):
            raise InputError('checkpoint capability requires unique save/restore modes')
        if (not isinstance(self.decomposition, tuple) or not self.decomposition
                or any(type(n) is not int or n < 1 for n in self.decomposition)):
            raise InputError('checkpoint capability requires a positive integer decomposition tuple')
        object.__setattr__(self, 'modes', tuple(sorted(self.modes)))

    def to_dict(self):
        """Detached JSON declaration; omit an empty optional identity."""
        result = {'format': self.format, 'modes': list(self.modes),
                  'decomposition': list(self.decomposition)}
        if self.identity:
            result['identity'] = self.identity
        return result

    @classmethod
    def from_dict(cls, value):
        """Validate explicit JSON/mapping declarations; never infer capabilities."""
        required = {'format', 'modes', 'decomposition'}
        if (not isinstance(value, Mapping) or not required <= set(value)
                or set(value) - required - {'identity'}):
            raise InputError('explicit checkpoint capability format/modes/decomposition required')
        if (not isinstance(value['modes'], (list, tuple))
                or not isinstance(value['decomposition'], (list, tuple))):
            raise InputError('checkpoint capability modes/decomposition must be sequences')
        return cls(value['format'], tuple(value['modes']), tuple(value['decomposition']),
                   value.get('identity', ''))


def _sequence(value, name):
    if not isinstance(value, (list, tuple)):
        raise InputError(name + ': list or tuple required')
    return value


def _point_key(value):
    if type(value) is int and value >= 0:
        return str(value)
    if type(value) is str:
        return _text(value, 'point ID')
    raise InputError('point IDs must be nonnegative integers or nonempty strings')


def _groups(groups, size, *, reuse_ranks=False):
    result = []
    names = set()
    rank_count = 0
    points_seen = set()
    for item in _sequence(groups, 'checkpoint groups'):
        if (not isinstance(item, Mapping) or not {'name', 'ranks'} <= set(item)
                or set(item) - {'name', 'ranks', 'role', 'point_ids'}):
            raise InputError('checkpoint group requires name/ranks and optional role/point_ids')
        name = _text(item['name'], 'group name')
        ranks = _sequence(item['ranks'], 'group ranks')
        if not reuse_ranks:
            ranks = list(ranks)
        points = list(_sequence(item.get('point_ids', ()), 'group point IDs'))
        role = item.get('role', 'material')
        if (name in names or role not in ('field', 'material') or not ranks
                or any(type(n) is not int or n < 0 for n in ranks)):
            raise InputError('invalid checkpoint group name/role/ranks')
        keys = [_point_key(p) for p in points]
        if len(set(keys)) != len(keys) or points_seen.intersection(keys):
            raise InputError('checkpoint points require unique owners and string representations')
        if role == 'field' and points:
            raise InputError('field group cannot own material point IDs')
        if role == 'material' and not points:
            raise InputError('material group requires point IDs')
        names.add(name)
        rank_count += len(ranks)
        points_seen.update(keys)
        result.append({'name': name, 'ranks': ranks, 'point_ids': points, 'role': role})
    # Check the declared count before allocating from a supplied communicator size.
    if not result or rank_count != size:
        raise InputError('checkpoint groups must partition communicator ranks exactly once')
    seen = bytearray(rank_count)
    for group in result:
        for rank in group['ranks']:
            if rank >= rank_count or seen[rank]:
                raise InputError('checkpoint groups must partition communicator ranks exactly once')
            seen[rank] = 1
    return result


def _files(value):
    if isinstance(value, Mapping):
        value = list(value)
    if not isinstance(value, (list, tuple, set, frozenset)):
        raise InputError('checkpoint file inventory must be a collection of relative names')
    names = []
    for name in value:
        _text(name, 'checkpoint filename')
        path = PurePosixPath(name)
        if (path.is_absolute() or str(path) != name or name in ('.', '..')
                or '..' in path.parts or any(c in name for c in ('\\', ':', '\x00', '\n', '\r'))):
            raise InputError('checkpoint filename must be a safe relative POSIX path')
        names.append(name)
    if len(set(names)) != len(names):
        raise InputError('duplicate required checkpoint files')
    return set(names)


def _metadata_digest(value):
    """Preserve array order and JSON numeric types in a fixed-size MPI payload."""
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode('utf-8')).digest()


def _compatibility_digest(record):
    """Same canonical bytes as _metadata_digest, without expanding shared group bodies in RAM."""
    encoder = json.JSONEncoder(sort_keys=True, separators=(',', ':'), allow_nan=False)
    digest = hashlib.sha256()
    rows = record.get('participants') if isinstance(record, dict) else None
    if isinstance(rows, _ParticipantRows):
        digest.update(b'{')
        for i, key in enumerate(sorted(record)):
            if i:
                digest.update(b',')
            digest.update(json.dumps(key).encode('ascii') + b':')
            if key == 'participants':
                for block in rows.encoded():
                    digest.update(block)
            else:
                for chunk in encoder.iterencode(record[key]):
                    digest.update(chunk.encode('utf-8'))
        digest.update(b'}')
    else:
        for chunk in encoder.iterencode(record):
            digest.update(chunk.encode('utf-8'))
    return digest.digest()


def _group_digest(participant):
    return _metadata_digest((participant['group'], participant['field'], participant['states']))


def _expand_group_votes(gathered, topology):
    """Keep the on-disk rank order, sharing each leader's immutable declaration payload."""
    reports = []
    for owner in topology:
        ranks = owner['ranks']
        leader = ranks[0]
        body = gathered[leader][2]
        if (not isinstance(body, dict) or type(body.get('rank')) is not int
                or body['rank'] != leader or body.get('group') != owner['name']):
            raise InputError('checkpoint compatibility leader inventory differs')
        reports.append(gathered[leader])
        expected = _group_digest(body)
        for index in range(1, len(ranks)):
            rank = ranks[index]
            vote = gathered[rank][2]
            if (not isinstance(vote, tuple) or len(vote) != 2 or type(vote[0]) is not int
                    or vote[0] != rank or vote[1] != expected):
                raise InputError('checkpoint capability/compatibility declarations differ within MPI group '
                                 + owner['name'] + f' at rank {rank}')
    return _ParticipantRows(len(gathered), topology, reports)


@dataclass(frozen=True)
class _SavedCompatibilityDigest:
    """Internal native-direct record computed from the complete saved JSON on rank zero."""
    value: bytes


class _SaveGroupRows(list):
    """Private JSON array view of the immutable, collectively validated plan."""

    def __init__(self, plan, *, signature=False):
        from .distributed import _plan_groups
        self.groups = _plan_groups(plan)
        self.signature = signature
        self._admission = None

    def admission_digest(self, record):
        # This view belongs to one save of the same immutable plan. Both
        # admissions still validate every group and its local votes. Retain
        # only two digests, never the first participant table.
        fingerprint = hashlib.sha256()
        for body in record['participants']._bodies:
            fingerprint.update(_metadata_digest(body))
        key = fingerprint.digest()
        if self._admission is None or self._admission[0] != key:
            self._admission = key, _compatibility_digest(record)
        return self._admission[1]

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
            if index < 0:
                raise IndexError(index)
        g = self.groups[index]
        # Preserve the two on-disk key orders and the timing view's point tuple.
        name = _text(g.name, 'group name')
        if self.signature:
            return dict(name=name, role=g.role, ranks=list(g.ranks), point_ids=g.point_ids)
        return dict(name=name, ranks=g.ranks, point_ids=g.point_ids, role=g.role)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


class _SaveTopology:
    """One native save. Only the publisher needs JSON rows for remote groups."""

    def __init__(self, context, world):
        from .distributed import _plan_groups, _point_ids, _rank_ids
        layout = self.layout = context._checkpoint_layout
        self.check(context, world.rank, world.size)
        groups = _plan_groups(layout.plan)
        if world.rank == 0:
            # Rank and point partitions were checked by ParallelContext.create.
            # Do not construct another full layout or rank bitmap here.
            self.rows = _SaveGroupRows(layout.plan)
            self.owner = self.rows[layout.group_id]
        else:
            g = layout.group
            self.owner = dict(name=g.name, role=g.role, ranks=_rank_ids(g), point_ids=_point_ids(g))
            self.rows = [self.owner]
        # The exact plan was agreed at initialization. Check slot bounds
        # again in the existing vote before entering any backend callbacks.
        self.token = _metadata_digest(('validated-save', world.size, len(groups), layout.points, layout.slots,
                                       layout.shared_slots))

    def check(self, context, rank, size):
        from .distributed import _plan_groups, _rank_ids
        layout = self.layout
        ids = _rank_ids(layout.group)
        local = context.solver_comm
        if (context._checkpoint_layout is not layout or context.plan is not layout.plan
                or context._validated_plan is not layout.plan or context.group is not layout.group
                or context.group_id != layout.group_id or context._writer_group != layout.writer
                or _plan_groups(layout.plan)[layout.group_id] is not layout.group
                or size != layout.size or local.size != len(ids)
                or not 0 <= local.rank < len(ids) or ids[local.rank] != rank):
            raise InputError('checkpoint save plan replaced after agreement')


def _participant(rank, owner, field, states, operation):
    if (field is not None) != (owner['role'] == 'field'):
        raise InputError('checkpoint capability required exactly on field ranks')
    material_states = {} if states is None else states
    if not isinstance(material_states, Mapping):
        raise InputError('checkpoint states must map point IDs to capabilities')
    keys = [_point_key(p) for p in material_states]
    if len(set(keys)) != len(keys) or set(keys) != {_point_key(p) for p in owner['point_ids']}:
        raise InputError('checkpoint capability required for every owned point')

    def declaration(value):
        cap = value if isinstance(value, CheckpointCapability) else CheckpointCapability.from_dict(value)
        if operation not in cap.modes:
            raise InputError('checkpoint capability does not support ' + operation)
        if math.prod(cap.decomposition) != len(owner['ranks']):
            raise InputError('checkpoint compatibility decomposition does not match group ranks')
        return cap.to_dict()

    return {'rank': rank, 'group': owner['name'],
                   'field': declaration(field) if field is not None else None,
                   'states': {_point_key(p): declaration(v) for p, v in material_states.items()}}


def check_checkpoint_compatibility(comm, groups, *, group=None, field=None, states=None,
                                   operation='save', saved=None, required_files=(),
                                   available_files=None, local_error=None, _root_only=False, _context=None):
    """Collectively admit metadata, returning a detached direct-compatibility/1 record.

    comm is a live host-owned communicator with rank/size/allgather, or None for
    serial use. groups are ordinary mappings; no SALMON context is required.
    states maps this group's point IDs to capabilities or explicit mappings.
    Mapping validation occurs inside the collective; local_error propagates an
    earlier caller-side error. All ranks must request the same operation/saved
    record. Required-file checks inspect names only, never contents or hashes.
    Host code may perform SAVE/LOAD only after this call returns successfully.
    The internal native-direct _root_only path requires gather/bcast and returns
    only the local participant and a record digest on non-writers.
    """
    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)
    if type(rank) is not int or type(size) is not int or not 0 <= rank < size:
        raise InputError('live checkpoint communicator rank/size required')
    gather = (lambda value: [value]) if comm is None else comm.allgather
    error = topology = participant = request = None
    plan_hash = saved_hash = vote = None
    try:
        if local_error is not None:
            raise InputError(_text(local_error, 'local checkpoint error'))
        if type(operation) is not str or operation not in ('save', 'restore'):
            raise InputError('checkpoint operation must be save or restore')
        request = operation
        if operation == 'save' and saved is not None:
            raise InputError('saved compatibility record is only accepted for restore')
        if isinstance(saved, _SavedCompatibilityDigest):
            saved_hash = saved.value
        elif saved is not None:
            # Internal protected admission reuses the record already validated on this writer.
            saved_hash = (_compatibility_digest(saved) if _root_only
                          else _metadata_digest(_copy_json(saved)))
        if isinstance(groups, _SaveTopology) and _root_only and operation == 'save':
            groups.check(_context, rank, size)
            topology, owner, plan_hash = groups.rows, groups.owner, groups.token
        else:
            topology = _groups(groups, size)
            owner = next(g for g in topology if rank in g['ranks'])
            plan_hash = _metadata_digest(topology)
        if group is not None and group != owner['name']:
            raise InputError('checkpoint compatibility group ownership differs')
        participant = _participant(rank, owner, field, states, operation)
        required = _files(required_files)
        inventory = None if available_files is None else _files(available_files)
        if operation == 'restore' and required and (inventory is None or not required <= inventory):
            missing = required if inventory is None else required - inventory
            raise InputError('checkpoint compatibility missing required payload inventory: ' + str(sorted(missing)))
        vote = participant
        if _root_only and size > 1 and rank != owner['ranks'][0]:
            vote = (rank, _group_digest(participant))
    except Exception as exc:
        error = type(exc).__name__ + ': ' + str(exc)
    row = (error, plan_hash, vote, request, saved_hash)
    if not _root_only or size == 1:
        return _validate_declarations(gather(row), size, topology, request, plan_hash, saved_hash)[0]

    # Native-direct needs the complete JSON record only on the manifest writer.
    # Every rank enters the vote even when its local declaration was rejected.
    grouped = _context is not None and hasattr(_context, 'solver_comm') and hasattr(_context, 'leaders')
    gathered = (_gather_group_declarations(_context, rank, row) if grouped
                else comm.gather(row, root=0))
    decision = None
    if rank == 0:
        try:
            current, digest = _validate_declarations(gathered, size, topology, request, plan_hash, saved_hash, True, grouped)
            decision = (None, digest)
        except Exception as exc:
            decision = (str(exc) or type(exc).__name__, None)
    failure, digest = comm.bcast(decision, root=0)
    if failure is not None:
        raise InputError(failure)
    if rank == 0:
        return current
    return {'groups': topology, 'participants': {rank: participant},
            '_saved_digest': _SavedCompatibilityDigest(digest)}


def _group_report(group, local, row):
    """Fold contiguous subtrees in solver order, draining children even on rejection."""
    index = local.rank
    from .distributed import _rank_ids
    ranks = _rank_ids(group)
    rank = ranks[index]
    error, plan, vote, operation, saved = row
    digest = None
    if error:
        error = f'group {group.name} rank {rank}: {error}'
    else:
        try:
            if index == 0:
                if vote['group'] != group.name or vote['rank'] != rank:
                    raise InputError('checkpoint compatibility leader inventory differs')
                digest = _group_digest(vote)
            else:
                origin, digest = vote
                if type(origin) is not int or origin != rank:
                    raise InputError('checkpoint compatibility vote rank differs')
        except Exception as exc:
            error = f'group {group.name} rank {rank}: {type(exc).__name__}: {exc}'

    stride = 1
    count = 1
    while stride < local.size:
        if index & stride:
            local.send((rank, count, error, plan, digest, operation, saved),
                       dest=index - stride, tag=27112)
            return None
        child = index + stride
        if child < local.size:
            packet = local.recv(source=child, tag=27112)
            if not error:
                try:
                    origin, n, failure, other_plan, other_digest, other_op, other_saved = packet
                    if type(origin) is not int or origin != ranks[child]:
                        raise InputError(f'checkpoint vote origin differs at rank {ranks[child]}')
                    if failure:
                        error = failure
                    elif type(n) is not int or n != min(stride, local.size - child):
                        raise InputError('checkpoint group vote count differs')
                    elif other_plan != plan:
                        raise InputError(f'checkpoint compatibility plans differ at rank {origin}')
                    elif other_op != operation:
                        raise InputError(f'checkpoint compatibility operation differs at rank {origin}')
                    elif other_saved != saved:
                        raise InputError(f'saved checkpoint compatibility records differ at rank {origin}')
                    elif other_digest != digest:
                        raise InputError(f'checkpoint declarations differ within MPI group {group.name} '
                                         f'between rank {rank} and rank {origin}')
                    else:
                        count += n
                except Exception as exc:
                    error = f'group {group.name}: {type(exc).__name__}: {exc}'
            del packet
        stride *= 2
    if not error and count != len(ranks):
        error = f'group {group.name}: checkpoint group vote count differs'
    return (error, None, None, None, None) if error else row


def _gather_group_declarations(context, rank, row):
    # Routing follows the solver communicators fixed at context creation, even on local errors.
    local = context.solver_comm
    from .distributed import _rank_ids
    layout = getattr(context, '_checkpoint_layout', None)
    group = layout.group if layout is not None else context.group
    report = _group_report(group, local, row)
    reports = None
    if local.rank == 0:
        writer_group = (layout.writer if layout is not None else
                        next(i for i, g in enumerate(context.plan.groups) if 0 in _rank_ids(g)))
        reports = context.leaders.gather(report, root=writer_group)
    leader = _rank_ids(group)[0]
    if rank == 0 and leader != 0:
        reports = context._error_comm.recv(source=leader, tag=27111)
    elif rank != 0 and reports is not None:
        context._error_comm.send(reports, dest=0, tag=27111)
    return reports


class _ParticipantRows(list):
    """Internal JSON array view. Emit rank dictionaries on demand in world order."""

    def __init__(self, size, topology, reports):
        from array import array
        from .distributed import _RegularGroups
        groups = topology.groups if isinstance(topology, _SaveGroupRows) else None
        self._size = size
        self._regular = groups if isinstance(groups, _RegularGroups) else None
        self._owners = None if self._regular is not None else array('I', [0]) * size
        self._bodies = []
        for index, (owner, report) in enumerate(zip(topology, reports)):
            body = report[2]
            if (not isinstance(body, dict) or body.get('group') != owner['name']
                    or type(body.get('rank')) is not int or body['rank'] != owner['ranks'][0]):
                raise InputError('checkpoint compatibility group leader differs')
            self._bodies.append(body)
            if self._owners is not None:
                for rank in owner['ranks']:
                    self._owners[rank] = index

    def __len__(self):
        return self._size

    def __getitem__(self, rank):
        if isinstance(rank, slice):
            return [self[i] for i in range(*rank.indices(len(self)))]
        if rank < 0:
            rank += self._size
        if not 0 <= rank < self._size:
            raise IndexError(rank)
        return dict(self._bodies[self._owner(rank)], rank=rank)

    def _owner(self, rank):
        if self._regular is None:
            owner = self._owners[rank]
        else:
            # Material ranks form one interval. All other ranks belong to
            # the field, whose position in the group list is independent.
            run = self._regular
            pos = (rank - run.ranks.start) // len(run.ranks)
            owner = pos + (pos >= run.field_index) if 0 <= pos < run.count-1 else run.field_index
        return owner

    def encoded(self, depth=None):
        """Emit exact canonical bytes or indented JSON text with bounded reuse."""
        from collections import OrderedDict
        compact = depth is None
        indent = '' if compact else '  ' * (depth+1)
        encoder = (json.JSONEncoder(sort_keys=True, separators=(',', ':'), allow_nan=False)
                   if compact else json.JSONEncoder(indent=2, allow_nan=False))
        marker = '"rank":null' if compact else '"rank": null'
        cache = OrderedDict()
        retained = 0
        yield b'[' if compact else '['
        for rank in range(self._size):
            owner = self._owner(rank)
            template = cache.get(owner)
            if template is None:
                text = encoder.encode(dict(self._bodies[owner], rank=None))
                # An unrelated nested field may have the same JSON spelling.
                # Never replace a nested value or bytes inside a quoted string.
                if text.count(marker) != 1:
                    text = encoder.encode(self[rank])
                    if compact:
                        yield (b',' if rank else b'') + text.encode('ascii')
                    else:
                        yield (',' if rank else '') + '\n' + indent + text.replace('\n', '\n' + indent)
                    continue
                if not compact:
                    text = text.replace('\n', '\n' + indent)
                left, right = text.split(marker)
                left += marker[:-4]
                template = (left.encode('ascii'), right.encode('ascii')) if compact else (left, right)
                cache[owner] = template
                retained += len(left) + len(right)
                while retained > 2 << 20 or len(cache) > 128:
                    _, (a, b) = cache.popitem(last=False)
                    retained -= len(a) + len(b)
            else:
                cache.move_to_end(owner)
            left, right = template
            if compact:
                yield (b',' if rank else b'') + left + str(rank).encode('ascii') + right
            else:
                yield (',' if rank else '') + '\n' + indent + left + str(rank) + right
        if compact:
            yield b']'
        else:
            yield ('\n' + '  '*depth if self._size else '') + ']'

    def __iter__(self):
        for rank in range(len(self)):
            yield self[rank]


def _validate_declarations(gathered, size, topology, request, plan_hash, saved_hash,
                           root_only=False, grouped=False):
    if not grouped and len(gathered) != size:
        raise InputError('checkpoint compatibility communicator inventory differs')
    if any(row[0] for row in gathered):
        if not root_only:
            raise InputError('checkpoint capability/compatibility: ' + str([row[0] for row in gathered]))
        rank = next(i for i, row in enumerate(gathered) if row[0])
        source = '' if grouped else f'rank {rank}: '
        raise InputError(f'checkpoint capability/compatibility: {source}{gathered[rank][0]}')
    if grouped and len(gathered) != len(topology):
        raise InputError('checkpoint compatibility group inventory differs')
    if any(row[3] != request for row in gathered):
        raise InputError('checkpoint compatibility operation differs across ranks')
    if any(row[1] != plan_hash for row in gathered):
        raise InputError('checkpoint compatibility plans differ across ranks')
    if any(row[4] != saved_hash for row in gathered):
        raise InputError('saved checkpoint compatibility records differ across ranks')
    if grouped:
        participants = _ParticipantRows(size, topology, gathered)
    elif root_only:
        participants = _expand_group_votes(gathered, topology)
    else:
        participants = [row[2] for row in gathered]
        if [p['rank'] for p in participants] != list(range(size)):
            raise InputError('checkpoint compatibility rank inventory differs')
        for owner in topology:
            members = [participants[n] for n in owner['ranks']]
            declarations = [(p['field'], p['states']) for p in members]
            if any(p['group'] != owner['name'] for p in members) or any(d != declarations[0] for d in declarations):
                raise InputError('checkpoint capability/compatibility declarations differ within MPI group ' + owner['name'])
    current = {'schema': 'salmonpy.direct-compatibility/1',
               'groups': topology, 'participants': participants}
    digest = None
    if root_only:
        digest = (topology.admission_digest(current)
                  if grouped and request == 'save' and isinstance(topology, _SaveGroupRows)
                  else _compatibility_digest(current))
    elif request == 'restore':
        digest = _metadata_digest(current)
    if request == 'restore' and saved_hash != digest:
        raise InputError('checkpoint compatibility metadata missing or MPI layout/format/capability/identity differs; '
                         'use a matching documented checkpoint format and backend restore entry')
    return current, digest


class AtomicRestoreError(RuntimeFailure):
    """A staged restore failed before publication; live holders are unchanged."""
    def __init__(self, message, *, cleanup_errors=()):
        super().__init__(message)
        self.original_preserved = True
        self.cleanup_errors = tuple(cleanup_errors)
        self._failure_kind = 'cleanup_failed' if self.cleanup_errors else 'restore_rejected'


class CheckpointState:
    """Process-local state holder, published by one internal bundle assignment.

    Access field/states through this holder after restore. Existing object aliases
    remain references to the old states. Pause computation during restoration;
    stage callbacks must never mutate these original objects or share mutable
    numerical resources with their candidates.
    """
    __slots__ = ('_current', '_lock')

    def __init__(self, *, field=None, states=None):
        values = {} if states is None else states
        if not isinstance(values, Mapping):
            raise InputError('CheckpointState states must be a point mapping')
        keys = [_point_key(p) for p in values]
        if len(set(keys)) != len(keys):
            raise InputError('CheckpointState point representations must be distinct')
        self._current = (field, MappingProxyType({_point_key(p): s for p, s in values.items()}))
        self._lock = threading.Lock()

    @property
    def field(self):
        return self._current[0]

    @property
    def states(self):
        return self._current[1]


@dataclass(frozen=True)
class CheckpointTarget:
    """Bind an explicit capability to backend-owned zero-argument I/O functions.

    Validation occurs inside execute_checkpoint's collective. Callback results
    remain local and may be opaque tokens, arrays, receipts or None. Bind paths
    using closures or functools.partial; the common API prescribes no payload.
    """
    capability: object
    save: object = None
    restore: object = None
    stage_restore: object = None
    discard_restore: object = None


def _save_failures(comm, transport, component, error):
    """Merge only failed callbacks in world rank order, then share the diagnostics."""
    rank = comm.rank
    failures = [] if error is None else [(rank, component, error)]
    stride = 1
    while stride < comm.size:
        if rank & stride:
            transport.send(failures, dest=rank - stride, tag=27299)
            break
        if rank + stride < comm.size:
            failures.extend(transport.recv(source=rank + stride, tag=27299))
        stride *= 2
    return comm.bcast(failures if rank == 0 else None, root=0)


def execute_checkpoint(comm, groups, *, group=None, field=None, states=None,
                       operation='save', saved=None, required_files=(),
                       available_files=None, local_error=None, atomic=False, live=None, _root_only=False, _context=None):
    """Admit then execute backend callbacks; return compatibility/field/states.

    Arguments match check_checkpoint_compatibility, using CheckpointTarget
    bindings for field and states. All ranks agree callback availability before
    any I/O. One group-local component runs per slot. Groups with pending
    callbacks agree on failures before proceeding. Finished groups may wait
    directly for the terminal vote on validated saves. Collective callbacks
    must complete their group protocol before raising; this function cannot
    unblock peers stranded inside a backend collective. RuntimeFailure
    stops later slots but does not roll back completed callbacks. Opaque return
    values are never included in MPI messages. Preflight raises InputError.
    """
    declarations = {}
    field_declaration = None
    callbacks = {}
    field_callback = None
    discarders = {}
    field_discard = None
    error = local_error
    try:
        if error is None:
            if type(operation) is not str or operation not in ('save', 'restore'):
                raise InputError('checkpoint operation must be save or restore')

            if type(atomic) is not bool:
                raise InputError('atomic must be boolean')
            if atomic and operation != 'restore':
                raise InputError('atomic execution requires operation=restore')
            if atomic and type(live) is not CheckpointState:
                raise InputError('atomic restore requires CheckpointState')
            if not atomic and live is not None:
                raise InputError('use restore_checkpoint or atomic=True with a live holder')

            def binding(value):
                if not isinstance(value, CheckpointTarget):
                    raise InputError('CheckpointTarget required for checkpoint execution')
                callback = value.stage_restore if atomic else getattr(value, operation)
                if not callable(callback):
                    raise InputError('checkpoint ' + ('stage_restore' if atomic else operation) + ' callback required; no destructive fallback')
                if atomic and value.discard_restore is not None and not callable(value.discard_restore):
                    raise InputError('discard_restore must be callable or None')
                return value.capability, callback

            if field is not None:
                field_declaration, field_callback = binding(field)
                field_discard = field.discard_restore
            targets = {} if states is None else states
            if not isinstance(targets, Mapping):
                raise InputError('checkpoint states must map point IDs to targets')
            for point, target in targets.items():
                declarations[point], callbacks[point] = binding(target)
                discarders[_point_key(point)] = target.discard_restore
            if atomic:
                if set(live.states) != {_point_key(p) for p in targets}:
                    raise InputError('live holder must cover exactly the owned points')
                if field is None and live.field is not None:
                    raise InputError('live holder has an unbound field state')
    except Exception as exc:
        error = type(exc).__name__ + ': ' + str(exc)
    record = check_checkpoint_compatibility(comm, groups, group=group,
        field=field_declaration, states=declarations, operation=operation,
        saved=saved, required_files=required_files, available_files=available_files,
        local_error=error, _root_only=_root_only, _context=_context)
    rank = 0 if comm is None else comm.rank
    gather = (lambda value: [value]) if comm is None else comm.allgather
    owner = (groups.owner if isinstance(groups, _SaveTopology)
             else next(g for g in record['groups'] if rank in g['ranks']))
    protocol = {'field': field_discard is not None,
                'states': {k: callback is not None for k, callback in discarders.items()}} if atomic else None
    # Admission already agrees on the operation and rejects atomic saves.
    # Only restore can have distinct policies. Reuse one pair of scalar
    # buffers across save slots, including slots with no local callback.
    vote = None
    if operation == 'save':
        if comm is not None and comm.size > 1 and hasattr(comm, 'Allreduce'):
            import numpy as np
            vote = np.empty(1, dtype=np.int64)
            total = np.empty_like(vote)
    else:
        policies = gather((atomic, protocol))
        if any(policy[0] != atomic for policy in policies):
            raise InputError('atomic restore policy differs across ranks')
    if atomic:
        for item in record['groups']:
            if any(policies[r][1] != policies[item['ranks'][0]][1] for r in item['ranks']):
                raise InputError('discard_restore availability differs within an MPI group')
    canonical_callbacks = {_point_key(p): callback for p, callback in callbacks.items()}
    if owner['role'] == 'field':
        schedule = [('field', field_callback)]
    else:
        schedule = [(str(p), canonical_callbacks[str(p)]) for p in owner['point_ids']]
    slots = (groups.layout.slots if isinstance(groups, _SaveTopology) else
             max(1 if g['role'] == 'field' else len(g['point_ids']) for g in record['groups']))
    if atomic:
        cleanup = [field_discard] if owner['role'] == 'field' else [discarders[str(p)] for p in owner['point_ids']]
        return _restore_candidates(gather, rank, record, owner, schedule, cleanup, live, slots)
    result = {'compatibility': record, 'field': None, 'states': {}}
    # Preserve the first and final world votes. Between them only active
    # solver groups and their leaders need the result before another callback.
    grouped_votes = vote is not None and isinstance(groups, _SaveTopology) and slots > 2
    if grouped_votes:
        local = _context.solver_comm
        leader = local.rank == 0
    for slot in range(slots):
        error = None
        cause = None
        component = None
        if slot < len(schedule):
            component, callback = schedule[slot]
            try:
                value = callback()
                if owner['role'] == 'field':
                    result['field'] = value
                else:
                    result['states'][component] = value
            except Exception as exc:
                cause = exc
                error = type(exc).__name__ + ': ' + str(exc)
        if vote is not None:
            vote[0] = error is not None
            if grouped_votes and 0 < slot < slots-1:
                active = slot < len(schedule)
                # Beyond the second longest schedule only one group can fail.
                # Its local vote suffices, even when leader zero is idle.
                solo = groups.layout.shared_slots is not None and slot >= groups.layout.shared_slots
                if not active and (solo or not leader):
                    # No callbacks left. Join the final vote immediately.
                    vote[0] = 0
                    comm.Allreduce(vote, total)
                    if not total[0]:
                        break
                    slot = -int(total[0])-1 if total[0] < 0 else slots-1
                else:
                    if active and local.size > 1:
                        local.Reduce(vote, total if leader else None, root=0)
                        if leader:
                            vote[0] = total[0]
                    if leader:
                        if solo:
                            total[0] = vote[0]
                        else:
                            _context.leaders.Allreduce(vote, total)
                    if active and local.size > 1:
                        local.Bcast(total, root=0)
                    if not total[0]:
                        continue
                    # Release waiting groups without invoking later callbacks.
                    # One leader encodes the failing slot as a negative sum.
                    # A normal final-slot failure has a positive count.
                    vote[0] = -(slot+1) if leader and (solo or _context.leaders.rank == 0) else 0
                    comm.Allreduce(vote, total)
            else:
                comm.Allreduce(vote, total)
                if not total[0]:
                    continue
        transport = getattr(_context, '_error_comm', comm)
        if (vote is not None and _root_only and hasattr(transport, 'send')
                and hasattr(transport, 'recv')):
            failures = _save_failures(comm, transport, component, error)
        else:
            # Public communicators need not provide point-to-point operations.
            statuses = gather((rank, component, error))
            failures = [status for status in statuses if status[2] is not None]
        if failures:
            raise RuntimeFailure('checkpoint ' + operation + ' callback failure at slot '
                + str(slot) + ': ' + str(failures)
                + '; later callbacks stopped; completed state changes are not rolled back') from cause
    return result


def _restore_candidates(gather, rank, record, owner, schedule, cleanup, live, slots):
    reserved = live._lock.acquire(blocking=False)
    errors = gather(None if reserved else 'CheckpointState is already in use')
    if any(error is not None for error in errors):
        if reserved:
            live._lock.release()
        raise InputError('atomic restore reservation failed: ' + str(errors))
    initialization_error = None
    try:
        original = live._current
        candidates = [None] * len(schedule)
        candidate_ids = set()
        live_ids = {id(s) for s in (original[0], *original[1].values()) if s is not None}
        result = {'compatibility': record, 'field': None, 'states': {},
                  'previous': {'field': original[0], 'states': original[1]}, 'atomic': True}
    except Exception as exc:
        initialization_error = type(exc).__name__ + ': ' + str(exc)
    errors = gather(initialization_error)
    if any(error is not None for error in errors):
        live._lock.release()
        raise AtomicRestoreError('atomic restore preparation failed: ' + str(errors)
            + '; original states preserved')

    def discard(attempted):
        failures = []
        for slot in range(attempted, -1, -1):
            error = None
            component = None
            if slot < len(schedule):
                component = schedule[slot][0]
                callback = cleanup[slot]
                if callback is not None:
                    try:
                        callback(candidates[slot])
                    except Exception as exc:
                        error = type(exc).__name__ + ': ' + str(exc)
            failures.extend(row for row in gather((rank, component, error)) if row[2] is not None)
        return failures

    published = False
    try:
        for slot in range(slots):
            error = None
            cause = None
            component = None
            if slot < len(schedule):
                component, callback = schedule[slot]
                try:
                    candidate = callback()
                    if candidate is None or id(candidate) in live_ids or id(candidate) in candidate_ids:
                        raise InputError('stage_restore must return an independent distinct candidate')
                    candidates[slot] = candidate
                    candidate_ids.add(id(candidate))
                    if owner['role'] == 'field':
                        result['field'] = candidate
                    else:
                        result['states'][component] = candidate
                except Exception as exc:
                    cause = exc
                    error = type(exc).__name__ + ': ' + str(exc)
            failures = [row for row in gather((rank, component, error)) if row[2] is not None]
            if failures:
                cleanup_errors = discard(slot)
                raise AtomicRestoreError('atomic restore staging failed: ' + str(failures)
                    + '; original states preserved', cleanup_errors=cleanup_errors) from cause
        error = None
        next_bundle = None
        try:
            if live._current is not original:
                raise InputError('live holder changed during candidate staging')
            next_bundle = (result['field'], MappingProxyType(dict(result['states'])))
        except Exception as exc:
            error = type(exc).__name__ + ': ' + str(exc)
        errors = gather(error)
        if any(item is not None for item in errors):
            cleanup_errors = discard(slots-1)
            raise AtomicRestoreError('atomic restore publication vote failed: ' + str(errors)
                + '; original states preserved', cleanup_errors=cleanup_errors)
        # Exact CheckpointState type, one existing slot, no user callback here.
        # result['previous'] keeps old resources alive throughout publication.
        object.__setattr__(live, '_current', next_bundle)
        published = True
        gather(None)
        return result
    finally:
        if not published:
            object.__setattr__(live, '_current', original)
        live._lock.release()


def restore_checkpoint(comm, groups, *, live, group=None, field=None, states=None,
                       saved=None, required_files=(), available_files=None, local_error=None, _root_only=False, _context=None):
    """Protected restore: stage independent candidates and publish after all succeed.

    Direct-only targets are rejected before callbacks. On handled staging errors,
    AtomicRestoreError reports preserved original holders and candidate-cleanup
    errors. Fatal process/communicator failure and an isolation-violating backend
    are outside this contract. Retire previous states explicitly after success.
    """
    return execute_checkpoint(comm, groups, live=live, atomic=True, operation='restore',
        group=group, field=field, states=states, saved=saved, required_files=required_files,
        available_files=available_files, local_error=local_error, _root_only=_root_only, _context=_context)


def _schedule_vote(comm, rejected):
    """Count rejections and sum their ranks without importing MPI."""
    from array import array
    local = array('q', (int(rejected), comm.rank if rejected else 0))
    total = array('q', (0, 0))
    comm.Allreduce(local, total)
    return total


def _schedule_failure(comm, error, vote=None):
    """Report the lowest failing rank with constant per-rank storage."""
    count, rank = _schedule_vote(comm, error is not None) if vote is None else vote
    if not count:
        return None
    # With one failure the rank sum already identifies the reporter. On
    # multiple failures bisect only the range still containing the first.
    low, high = 0, comm.size
    while count > 1:
        if count == high-low:
            rank = low
            break
        mid = (low + high)//2
        left, subtotal = _schedule_vote(comm, error is not None and low <= comm.rank < mid)
        if left:
            high, count, rank = mid, left, subtotal
        else:
            low = mid
    reason = comm.bcast(error if comm.rank == rank else None, root=rank)
    return f'rank={rank}: {reason}'


def _check_schedule(comm, signature, error):
    """Compare the exact policy, keeping just one reference per participant."""
    if not hasattr(comm, 'Allreduce'):
        requests = comm.allgather((signature, error))
        error = next((reason for _, reason in requests if reason), None)
        mismatch = error is None and any(item != requests[0][0] for item, _ in requests)
    else:
        from array import array
        # Never serialize rejected input. Keep validation failures ahead of
        # policy mismatches and preserve the lowest failing rank's reason.
        reference = comm.bcast(signature if comm.rank == 0 and error is None else None, root=0)
        differs = error is None and reference is not None and signature != reference
        local = array('q', (int(error is not None), comm.rank if error is not None else 0, int(differs)))
        total = array('q', (0, 0, 0))
        comm.Allreduce(local, total)
        error = _schedule_failure(comm, error, total[:2])
        mismatch = total[2]
    if error:
        raise InputError(error)
    if mismatch:
        raise InputError('checkpoint schedules must match on all ranks')


class CheckpointSchedule:
    """Explicit host-loop policy; disabled by default, no background work.

    Call after_step on every rank at the same accepted step. The callback must
    save all coupled states, using the backend's collective save contract.
    Returns True only after the wall-time deadline's checkpoint succeeds.
    Timing uses rank0's monotonic clock. Pass its time.monotonic() reading as
    started_at to include preparation before construction. Other ranks' clock
    origins are ignored. A step and the save itself may exceed
    the deadline: reserve scheduler time for both. This is not a hard timeout.
    """

    def __init__(self, *, interval_steps=None, interval_seconds=None,
                 stop_after_seconds=None, initial_step=0, comm=None, started_at=None, record_history=True,
                 clock_check_steps=1, final_step=None, job_limit_seconds=None,
                 checkpoint_margin_seconds=None, final_save=False,
                 checkpoint_save_seconds=0., job_limit_reader=None, repartition=False):
        error=None
        try:
            if type(final_save) is not bool or (final_save and final_step is None):
                raise InputError('final_save requires a final step')
            if job_limit_seconds is not None or checkpoint_margin_seconds is not None:
                for value in (job_limit_seconds, checkpoint_margin_seconds):
                    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                        raise InputError('positive finite job limit and checkpoint margin required')
                if (type(checkpoint_save_seconds) not in (int, float)
                        or not math.isfinite(checkpoint_save_seconds) or checkpoint_save_seconds < 0):
                    raise InputError('invalid checkpoint save estimate')
                if job_limit_reader is not None and (comm is None or comm.rank == 0):
                    if job_limit_reader() != job_limit_seconds:
                        raise InputError('PJM elapse differs from the confirmed job limit')
                if checkpoint_margin_seconds + checkpoint_save_seconds >= job_limit_seconds:
                    raise InputError('checkpoint margin must be below job limit')
            if type(clock_check_steps) is not int or clock_check_steps < 1:
                raise InputError('clock_check_steps must be a positive integer')
            if final_step is not None and (type(final_step) is not int or final_step < 1):
                raise InputError('final_step must be a positive integer')
            if type(repartition) is not bool:
                raise InputError('repartition must be boolean')
            if type(record_history) is not bool:
                raise InputError('record_history must be boolean')
            if started_at is not None and (comm is None or comm.rank == 0):
                if type(started_at) not in (int, float) or not math.isfinite(started_at) or started_at > time.monotonic():
                    raise InputError('invalid monotonic checkpoint origin')
            if type(initial_step) is not int or initial_step<0:
                raise InputError('initial_step must be a nonnegative integer')
            if interval_steps is not None and (type(interval_steps) is not int or interval_steps<1):
                raise InputError('interval_steps must be a positive integer')
            for name,value in (('interval_seconds',interval_seconds),('stop_after_seconds',stop_after_seconds)):
                if value is not None and (isinstance(value,bool) or not isinstance(value,(int,float))
                                          or not math.isfinite(value) or value<=0):
                    raise InputError(name+' must be finite positive seconds')
        except Exception as exc:error=str(exc)
        signature=(interval_steps, interval_seconds, stop_after_seconds, initial_step,
                   record_history, clock_check_steps, final_step)
        if job_limit_seconds is not None or final_save:
            signature += (job_limit_seconds, checkpoint_margin_seconds, final_save,
                          checkpoint_save_seconds, job_limit_reader is not None)
        if repartition is True:
            signature += ('repartition',)
        if comm is not None:
            _check_schedule(comm, signature, error)
        elif error:
            raise InputError(error)
        self.comm=comm
        self.clock_check_steps = clock_check_steps
        self._final_step = final_step
        self._final_save = final_save
        self._job_limit = job_limit_seconds
        self._margin = checkpoint_margin_seconds
        self._save_estimate = checkpoint_save_seconds
        self._periodic_disabled = False
        self.skipped_save_reason = None
        self._first_clock_check = True
        self.record_history = record_history
        self.interval_steps=interval_steps
        self.interval_seconds=interval_seconds
        self.stop_after_seconds=stop_after_seconds
        self.last_saved_step=None
        self.stopped=False
        self._previous_step=initial_step
        self._saved_step=initial_step
        self._started = None
        if comm is None or comm.rank == 0:
            self._started = time.monotonic() if started_at is None else started_at
        self._saved_elapsed=0.
        # Root-local advice. Include collective admission and completion, and
        # never advance these observations on a failed publication.
        self.last_save_seconds = None
        self.max_save_seconds = None

    def _align_accepted_steps(self, start):
        """Use the next absolute interval boundary after an agreed direct restart."""
        if self._previous_step or self.last_saved_step is not None or type(start) is not int or start < 0:
            raise InputError('invalid initial checkpoint step')
        self._previous_step = start
        if self.interval_steps is not None:
            self._saved_step = start - start % self.interval_steps

    def _window_policy(self, start, stop):
        if (self.stopped or self._previous_step != start or self._final_save
                or (self._final_step is not None and type(stop) is int and stop > self._final_step)
                or self._window_end(start + 1) <= start):
            raise InputError('expected a synchronized periodic schedule at the accepted step')
        return (self._saved_step, self.interval_steps, self.interval_seconds, self.stop_after_seconds,
                self.clock_check_steps, self._first_clock_check, self._periodic_disabled, self._final_step)

    def _window_end(self, end):
        if self.interval_steps and not self._periodic_disabled:
            return min(end, self._saved_step + self.interval_steps)
        return end

    def _after_synchronized_step(self, step, save):
        """Only for lockstep drivers with a common accepted loop index.

        The constructor agreed the policy and only a successful collective
        save advances the baseline. Never infer a wall-clock decision locally.
        """
        timed = self.interval_seconds is not None or self.stop_after_seconds is not None
        if type(step) is int and step >= self._previous_step and not self.stopped:
            if self._periodic_disabled:
                if self.stop_after_seconds is None and not (self._final_save and step == self._final_step):
                    self._previous_step = step
                    return False
            step_due = (not self._periodic_disabled and self.interval_steps is not None
                        and step >= self._saved_step + self.interval_steps)
            clock_due = timed and (self._first_clock_check or step % self.clock_check_steps == 0
                                   or (self._final_step is not None and step >= self._final_step))
            final_due = self._final_save and step == self._final_step
            if not step_due and not clock_due and not final_due:
                self._previous_step = step
                return False
        stopped = self.after_step(step, save)
        self._first_clock_check = False
        return stopped

    def after_step(self, step, save):
        """Save once if due; return whether the caller must leave its loop.

        Periodic saves continue the run. A failed save raises RuntimeFailure on
        all ranks and leaves the schedule retryable at this same step. Backends
        own partial-file cleanup; retry with a new destination if necessary.
        """
        enabled=any(value is not None for value in
                    (self.interval_steps,self.interval_seconds,self.stop_after_seconds))
        if not enabled and not self._final_save:return False
        comm=self.comm;decision=None
        if comm is None or comm.rank==0:
            error=None;elapsed=0.;stop=False;due=False
            try:
                if self.stopped:raise InputError('checkpoint schedule already stopped')
                if type(step) is not int or step<self._previous_step:
                    raise InputError('accepted step must be a nondecreasing integer')
                decision_time = time.monotonic()
                elapsed = decision_time - self._started
                stop=self.stop_after_seconds is not None and elapsed>=self.stop_after_seconds
                due=(stop or (self.interval_steps is not None and step-self._saved_step>=self.interval_steps)
                     or (self.interval_seconds is not None and elapsed-self._saved_elapsed>=self.interval_seconds))
                final = self._final_save and step == self._final_step
                if self._periodic_disabled and not stop:
                    due = False
                if self._job_limit is not None and (due or final):
                    remaining = self._job_limit - elapsed
                    duration = max(self._save_estimate, self.max_save_seconds or 0.)
                    reserve = self._margin + duration
                    if remaining <= reserve:
                        reason = (f'checkpoint step={step} remaining={remaining:.3f}s '
                                  f'required>{reserve:.3f}s elapsed={elapsed:.3f}s')
                        if stop or final:
                            raise InputError('insufficient time for final ' + reason)
                        # None retires periodic checks on every rank via the existing vote.
                        due = None
                        if self.skipped_save_reason is None:
                            self.skipped_save_reason = reason
                    elif not stop and not final and (
                            (self.stop_after_seconds is not None
                             and elapsed + reserve >= self.stop_after_seconds)
                            or ((self._final_save or self.stop_after_seconds is not None)
                                and remaining <= reserve + duration)):
                        # A periodic write could run across the requested stop
                        # or consume the time needed by the final checkpoint.
                        due = None
                        self.skipped_save_reason = f'checkpoint step={step} protecting final save window'
                    elif final and not stop and due:
                        # The driver performs a separate final save immediately
                        # after this step. Prioritize it over a periodic save.
                        due = False
                        self.skipped_save_reason = f'checkpoint step={step} reserving time for final save'
                if final and not stop:
                    due = False  # The driver writes this same step once.
            except Exception as exc:error=str(exc)
            decision=(None if error else step,elapsed,due,stop,error)
        if comm is not None:decision=comm.bcast(decision,root=0)
        accepted,elapsed,due,stop,error=decision
        if error:raise InputError(error)
        if due is None:
            self._periodic_disabled = True
        if due:
            reduced = comm is not None and hasattr(comm, 'Allreduce')
            if comm is not None:
                if reduced:
                    mismatch, _ = _schedule_vote(comm, type(step) is not int or step != accepted)
                else:
                    mismatch = any(type(v) is not int or v != accepted for v in comm.allgather(step))
                if mismatch:
                    raise InputError('checkpoint step differs between ranks')
            error=None
            try:
                save(step)
            except Exception as exc:error=type(exc).__name__+': '+str(exc)
            if reduced:
                failure = _schedule_failure(comm, error)
                if failure is not None:
                    raise RuntimeFailure('checkpoint save failed: '+failure)
            else:
                errors=[error] if comm is None else comm.allgather(error)
                if any(errors):raise RuntimeFailure('checkpoint save failed: '+str(errors))
            if comm is None or comm.rank == 0:
                self.last_save_seconds = max(0., time.monotonic() - decision_time)
                self.max_save_seconds = max(self.max_save_seconds or 0., self.last_save_seconds)
            self._saved_step=step
            self._saved_elapsed=elapsed
            self.last_saved_step=step
            self.stopped=stop
        self._previous_step=step
        return stop


def _bundle_agreement(comm, error, value):
    if comm is None:
        if error is not None:
            raise error
        return [value]
    entries = comm.allgather((None if error is None else str(error), value))
    if any(message is not None for message, _ in entries):
        raise InputError('checkpoint index rejected: ' + str([message for message, _ in entries]))
    return [item for _, item in entries]


def _bundle_history(history):
    from .config import _copy_json
    history = _copy_json(history)
    if not isinstance(history, dict) or history.get('schema') != 'salmonpy.field-substeps-history/1':
        raise InputError('multirate scheduler history required')
    for key, lower in (('step', 0), ('field_steps', 1)):
        if type(history.get(key)) is not int or history[key] < lower:
            raise InputError('invalid history ' + key)
    for key in ('field_dt', 'electronic_dt'):
        if type(history.get(key)) not in (int, float) or history[key] <= 0:
            raise InputError('positive history timestep required')
    if history.get('current_policy') not in ('linear-extrapolation', 'hold-last-accepted'):
        raise InputError('invalid history current policy')
    if type(history.get('field_owner')) is not bool:
        raise InputError('history field ownership required')
    keys = ('J_accepted', 'J_preceding', 'initial_E', 'current_rows')
    if any(key not in history for key in keys):
        raise InputError('incomplete scheduler history')
    if not history['field_owner']:
        if any(history[key] is not None for key in keys):
            raise InputError('material rank cannot own field history')
    else:
        current = history['J_accepted']
        for key in ('J_accepted', 'initial_E', 'J_preceding'):
            vectors = history[key]
            if key == 'J_preceding' and history['step'] == 0 and vectors is None:
                continue
            if (not isinstance(current, list) or not isinstance(vectors, list)
                    or len(vectors) != len(current)
                    or any(not isinstance(row, list) or len(row) != 3
                           or any(type(v) not in (int, float) for v in row) for row in vectors)):
                raise InputError('invalid history vectors: ' + key)
        if history['step'] == 0 and history['J_preceding'] is not None:
            raise InputError('initial history cannot have a preceding current')
    descriptor = {key: history[key] for key in
                  ('schema', 'step', 'field_dt', 'electronic_dt', 'field_steps', 'current_policy')}
    return history, descriptor


def save_checkpoint_bundle(directory, *, history, checkpoints, comm=None):
    """Seal existing payloads and local subcycled history into one new index.

    All comm ranks call after their backend saves finish. Only the index is
    written; payloads are neither copied nor restored. The caller is responsible
    for initially selecting files from the declared accepted step. Hash binding
    detects replacement after sealing, not an incorrect original selection.
    """
    import hashlib
    import json
    import os
    from pathlib import Path
    from .runtime import _hash

    rank = 0 if comm is None else comm.rank
    error = None
    local = None
    try:
        root = Path(directory).expanduser().resolve()
        history, descriptor = _bundle_history(history)
        if not isinstance(checkpoints, Mapping) or not checkpoints:
            raise InputError('explicit checkpoint file mapping required on every rank')
        files = {}
        for name, source in checkpoints.items():
            _text(name, 'checkpoint label')
            source = Path(source).expanduser().absolute()
            if source.is_symlink() or not source.is_file():
                raise InputError('checkpoint payload must be an existing regular file')
            source = source.resolve()
            files[name] = {
                'path': Path(os.path.relpath(source, root)).as_posix(),
                'size_bytes': source.stat().st_size,
                'sha256': _hash(source),
            }
        local = {'root': str(root), 'descriptor': descriptor,
                 'entry': {'rank': rank, 'history': history,
                           'history_sha256': hashlib.sha256(json.dumps(history, sort_keys=True, allow_nan=False).encode('utf-8')).hexdigest(),
                           'files': files}}
    except Exception as exc:
        error = exc
    entries = _bundle_agreement(comm, error, local)
    if any(item['root'] != entries[0]['root'] or item['descriptor'] != entries[0]['descriptor']
           for item in entries):
        raise InputError('checkpoint roots, accepted steps or timestep policies differ across ranks')
    manifest = {'schema': 'salmonpy.coupled-checkpoint-index/1',
                'ranks': len(entries), 'timing': entries[0]['descriptor'],
                'entries': [item['entry'] for item in entries]}
    payload = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    error = None
    if rank == 0:
        try:
            root.mkdir(parents=True, exist_ok=False)
            pending = root / '.pending.json'
            with pending.open('xb') as stream:
                stream.write(payload)
            pending.replace(root / 'index.json')
        except Exception as exc:
            error = exc
    _bundle_agreement(comm, error, None)
    return {'manifest_sha256': hashlib.sha256(payload).hexdigest(),
            'step': manifest['timing']['step'], 'ranks': len(entries)}


def _check_resume_step(step, capacity, before=None):
    if type(step) is not int or type(capacity) is not int or not 0 <= step <= capacity:
        raise InputError('invalid checkpoint step')
    if before is not None and (type(before) is not int or not step < before <= capacity):
        raise InputError('direct save/stop must advance beyond restored step within capacity')


def _resume_candidate(manifest, expected, owners):
    """Match independent plan data. This path cannot certify repartition."""
    from ._coupled_checkpoint import check_identity
    from .coupled import _subcycle_clock
    keys = {'signature', 'compatibility', 'identity', 'step', 'field_step', 'stop_step'}
    if not isinstance(expected, dict) or set(expected) != keys:
        raise InputError('complete checkpoint resume conditions required')
    signature = manifest['signature']
    if (_metadata_digest(signature) != _metadata_digest(expected['signature'])
            or _compatibility_digest(manifest['compatibility']) != _compatibility_digest(expected['compatibility'])):
        raise InputError('checkpoint calculation or MPI layout differs')
    check_identity(expected['identity'], manifest.get('identity'), manifest['schema'])
    for row in manifest['compatibility']['participants']:
        rank = row['rank']
        _participant(rank, owners[rank], row.get('field'), row.get('states'), 'restore')
    timing = signature.get('timing')
    if 'timing' not in signature and {'input', 'library', 'materials', 'field_grid'} <= signature.keys():
        ratio = 1  # mpi_mixed_native single-step driver
    else:
        if not isinstance(timing, dict):
            raise InputError('missing checkpoint clock')
        ratio = timing.get('field_steps_per_electronic_step')
        dt = timing.get('electronic_dt')
        if type(ratio) is not int or ratio < 1 or type(dt) not in (float, int) or dt <= 0:
            raise InputError('invalid checkpoint clock')
        clock = _subcycle_clock(dt, ratio, timing.get('current_policy'))
        if clock['field_dt'] <= 0 or any(type(timing.get(k)) is bool or timing.get(k) != v for k, v in clock.items()):
            raise InputError('inconsistent checkpoint clock')
    step = manifest['step']
    if (any(type(expected[k]) is not int for k in ('step', 'field_step', 'stop_step'))
            or expected['step'] != step or expected['field_step'] != step * ratio):
        raise InputError('checkpoint restart position differs')
    _check_resume_step(step, signature['steps'], expected['stop_step'])
    return dict(resume_candidate=True, field_step=step * ratio, next_step=step + 1,
                execution_authorized=False, retry_authorized=False, researcher_confirmation_required=True)


def inspect_native_checkpoint_bundle(directory, *, manifest_sha256=None, resume=None):
    """Check the recorded rank layout, accepted step and files of native-direct/4.

    Uses only disk reads. The optional SHA256 pins the raw complete.json bytes.
    Returns metadata and byte checks only. Backend payload interpretation and
    compatibility with a live solver are outside this inspection.

    For same-layout direct restart supply an independently pinned digest
    and resume=dict(signature=..., compatibility=..., identity=..., step=...,
    field_step=..., stop_step=...). Positions are last accepted counters.
    A candidate still requires live restore checks and a new authorized attempt.
    """
    import hashlib
    import re
    from pathlib import Path
    from ._coupled_checkpoint import _read_direct_manifest, _require_direct_index_files, _verify_files

    if manifest_sha256 is not None and (
        not isinstance(manifest_sha256, str) or re.fullmatch('[0-9a-f]{64}', manifest_sha256) is None
    ):
        raise InputError('expected a lowercase complete.json SHA256')
    try:
        root = Path(directory).expanduser().resolve()
        completion = root / 'complete.json'
        if completion.is_symlink() or not completion.is_file():
            raise InputError('checkpoint completion manifest must be a regular file')
        manifest, raw = _read_direct_manifest(root)
        actual_sha256 = hashlib.sha256(raw).hexdigest()
        if manifest_sha256 is not None and actual_sha256 != manifest_sha256:
            raise InputError('checkpoint completion manifest checksum mismatch')
        groups, owners = _native_checkpoint_layout(manifest)
        step = manifest.get('step')
        signature = manifest.get('signature')
        capacity = signature.get('steps') if isinstance(signature, dict) else None
        _check_resume_step(step, capacity)
        if resume is not None and manifest_sha256 is None:
            raise InputError('resume requires a pinned manifest checksum')
        candidate = {} if resume is None else _resume_candidate(manifest, resume, owners)

        files = manifest.get('files')
        _require_direct_index_files(files, len(owners))
        from ._checkpoint_inventory import RANK_WIDTH, check_rank_pack, rank_pack, read_rank_record
        packed = rank_pack(0) in files
        if manifest.get('rank_pack_width', 0) != (RANK_WIDTH if packed else 0):
            raise InputError('checkpoint rank pack width differs')
        counts = _verify_files(root, files, 0, 1)
        from ._coupled_checkpoint import _inspect_pack_ranges
        _inspect_pack_ranges(root, manifest, groups)
        for rank, owner in sorted(owners.items()):
            name = f'rank-{rank}.json'
            if packed:
                if name in files:
                    raise InputError('mixed checkpoint rank formats')
                rank_raw = read_rank_record(root, rank)
                if (rank+1) % RANK_WIDTH == 0 or rank+1 == len(owners):
                    first = rank - rank % RANK_WIDTH
                    pack = rank_pack(rank)
                    if check_rank_pack(root / pack, first, len(owners)) != files[pack]:
                        raise InputError('checkpoint rank metadata changed: ' + pack)
            else:
                rank_raw = (root / name).read_bytes()
                if hashlib.sha256(rank_raw).hexdigest() != files[name]:
                    raise InputError('checkpoint rank metadata changed: ' + name)
            data = json.loads(rank_raw)
            if not isinstance(data, dict) or type(data.get('step')) is not int or data['step'] != step:
                raise InputError('checkpoint accepted step differs: ' + name)
            states = data.get('states')
            if not isinstance(states, dict) or set(states) != {_point_key(p) for p in owner['point_ids']}:
                raise InputError('checkpoint point ownership differs: ' + name)
        if completion.read_bytes() != raw:
            raise InputError('checkpoint completion manifest changed during inspection')
    except InputError:
        raise
    except (OSError, TypeError, ValueError, RecursionError, OverflowError) as error:
        raise InputError('native checkpoint inspection failed: ' + str(error)) from error
    return {
        'schema': manifest['schema'], 'manifest_sha256': actual_sha256,
        **candidate, 'manifest_sha256_matched': manifest_sha256 is not None,
        'ranks': len(owners), 'groups': groups, 'step': step,
        'files_checked': counts['files_checked'], 'bytes_checked': counts['bytes_checked'],
        'native_payload_semantics_verified': False, 'state_modified': False,
    }


def inspect_embedded_eh_checkpoint_header(path, *, expected_sha256, byte_order, expected_field_step):
    """Read the fixed header of a SHA256-pinned embedded E/H stream.

    The producer must use 32-bit Fortran default integers. The caller supplies
    the producer's byte order and expected field step. This inspection covers
    the ordinary, tensor and subpixel headers, through the field step.
    """
    from pathlib import Path
    import re
    import struct
    from ._coupled_checkpoint import _digest_with_prefix

    if not isinstance(expected_sha256, str) or re.fullmatch('[0-9a-f]{64}', expected_sha256) is None:
        raise InputError('expected embedded E/H payload SHA256 required')
    if byte_order not in ('little', 'big'):
        raise InputError('embedded E/H producer byte order must be little or big')
    if type(expected_field_step) is not int or expected_field_step < 0:
        raise InputError('expected embedded E/H field step must be a nonnegative integer')

    fields = struct.Struct(('<' if byte_order == 'little' else '>') + '20i')
    magic_size = 24
    size = magic_size + fields.size
    try:
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise InputError('embedded E/H payload must be a regular file')
        actual_sha256, prefix = _digest_with_prefix(path, size)
    except (OSError, TypeError) as error:
        raise InputError('embedded E/H payload could not be read: ' + str(error)) from error
    if actual_sha256 != expected_sha256:
        raise InputError('embedded E/H payload SHA256 differs')
    if len(prefix) < size:
        raise InputError('embedded E/H header is truncated')
    magic = prefix[:magic_size].rstrip(b' ')
    if magic not in (b'SALMONPY_EH_CHECKPOINT_2', b'SALMONPY_EH_TENSOR_CP_2', b'SALMONPY_EH_SUBPIXEL_CP2'):
        raise InputError('embedded E/H header format unsupported')
    values = fields.unpack(prefix[magic_size:])
    global_start, global_end = values[0:3], values[3:6]
    owned_start, owned_end = values[6:9], values[9:12]
    allocated_start, allocated_end = values[12:15], values[15:18]
    capacity, step = values[18:]
    if any(not (begin <= first <= last <= end and lower <= first <= last <= upper)
           for lower, begin, first, last, end, upper
           in zip(allocated_start, global_start, owned_start, owned_end, global_end, allocated_end)):
        raise InputError('embedded E/H header bounds inconsistent')
    if not 0 <= step <= capacity or step != expected_field_step:
        raise InputError('embedded E/H header field step differs or exceeds capacity')
    return {
        'magic': magic.decode('ascii'), 'sha256': actual_sha256, 'byte_order': byte_order,
        'integer_bytes': 4, 'capacity': capacity, 'field_step': step,
        'global_bounds': [list(global_start), list(global_end)],
        'owned_bounds': [list(owned_start), list(owned_end)],
        'allocated_bounds': [list(allocated_start), list(allocated_end)],
        'owns_full_global_grid': (owned_start, owned_end) == (global_start, global_end),
        'native_payload_semantics_verified': False,
    }


def _disk_compatibility(record):
    """Group votes have already verified every member against its leader."""
    rows = record.get('participants')
    if not isinstance(rows, _ParticipantRows) or len(rows._bodies) >= len(rows):
        return record
    return {'schema': 'salmonpy.direct-compatibility/2', 'groups': record['groups'],
            'group_declarations': rows._bodies}


def _decode_disk_compatibility(manifest):
    """Validate ownership before constructing a lazy world-ordered view."""
    saved = manifest.get('compatibility')
    if not isinstance(saved, dict):
        return
    if saved.get('schema') != 'salmonpy.direct-compatibility/2':
        if 'group_declarations' in saved:
            raise InputError('unexpected checkpoint group declarations')
        return
    size = manifest.get('ranks')
    if (set(saved) != {'schema', 'groups', 'group_declarations'}
            or type(size) is not int or size < 1):
        raise InputError('invalid grouped checkpoint compatibility')
    groups = _groups(saved['groups'], size, reuse_ranks=True)
    bodies = saved['group_declarations']
    if not isinstance(bodies, list) or len(bodies) != len(groups):
        raise InputError('checkpoint declaration count differs')
    for group, body in zip(groups, bodies):
        if (not isinstance(body, dict) or set(body) != {'rank', 'group', 'field', 'states'}
                or not isinstance(body['states'], dict)
                or set(body['states']) != {_point_key(p) for p in group['point_ids']}
                or (not isinstance(body['field'], dict) if group['role'] == 'field'
                    else body['field'] is not None)):
            raise InputError('checkpoint group declaration differs')
    rows = _ParticipantRows(size, groups, ((None, None, body) for body in bodies))
    manifest['compatibility'] = {'schema': 'salmonpy.direct-compatibility/1',
                                 'groups': groups, 'participants': rows}


def _native_checkpoint_layout(manifest):
    ranks = manifest.get('ranks')
    compatibility = manifest.get('compatibility')
    if not isinstance(compatibility, dict) or compatibility.get('schema') != 'salmonpy.direct-compatibility/1':
        raise InputError('checkpoint rank compatibility metadata required')
    participants = compatibility.get('participants')
    if type(ranks) is not int or ranks < 1 or not isinstance(participants, list) or len(participants) != ranks:
        raise InputError('invalid checkpoint rank count')
    groups = _groups(compatibility.get('groups'), ranks)
    owners = {rank: group for group in groups for rank in group['ranks']}
    for rank, participant in enumerate(participants):
        owner = owners[rank]
        if (not isinstance(participant, dict) or type(participant.get('rank')) is not int
                or participant['rank'] != rank or participant.get('group') != owner['name']):
            raise InputError(f'checkpoint rank ownership differs at rank {rank}')
    return groups, owners


def read_checkpoint_bundle(directory, *, comm=None, manifest_sha256=None):
    """Verify the complete index and all payloads before returning local history.

    Performs no backend load, propagation, replay, or state mutation. Same-rank
    layout/shared paths required. All ranks call; payload hashing is partitioned.
    Afterwards restore physical states separately, then call restore_history.
    This preflight is not atomic composite restoration or a file-locking service.
    """
    import hashlib
    import json
    import re
    from pathlib import Path
    from .runtime import _hash

    rank = 0 if comm is None else comm.rank
    size = 1 if comm is None else comm.size
    error = None
    token = None
    result = None
    try:
        root = Path(directory).expanduser().resolve()
        payload = (root / 'index.json').read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if manifest_sha256 is not None and digest != manifest_sha256:
            raise InputError('checkpoint index checksum mismatch')
        manifest = json.loads(payload)
        if (manifest.get('schema') != 'salmonpy.coupled-checkpoint-index/1'
                or type(manifest.get('ranks')) is not int or manifest['ranks'] != size
                or not isinstance(manifest.get('entries'), list) or len(manifest['entries']) != size):
            raise InputError('checkpoint index format or MPI rank count differs')
        files = {}
        local_paths = {}
        for owner, entry in enumerate(manifest['entries']):
            if type(entry.get('rank')) is not int or entry['rank'] != owner:
                raise InputError('checkpoint rank ownership differs')
            history, descriptor = _bundle_history(entry['history'])
            history_hash = hashlib.sha256(json.dumps(history, sort_keys=True, allow_nan=False).encode('utf-8')).hexdigest()
            if entry.get('history_sha256') != history_hash:
                raise InputError('scheduler history checksum mismatch')
            if descriptor != manifest['timing']:
                raise InputError('checkpoint history step or timestep policy differs')
            if not isinstance(entry.get('files'), dict) or not entry['files']:
                raise InputError('missing checkpoint files')
            for name, item in entry['files'].items():
                _text(name, 'checkpoint label')
                if (not isinstance(item, dict) or not isinstance(item.get('path'), str)
                        or not item['path'] or Path(item['path']).is_absolute()
                        or type(item.get('size_bytes')) is not int or item['size_bytes'] < 0
                        or not isinstance(item.get('sha256'), str)
                        or re.fullmatch('[0-9a-f]{64}', item['sha256']) is None):
                    raise InputError('invalid checkpoint payload reference')
                path = root / item['path']
                if path.is_symlink():
                    raise InputError('checkpoint payload cannot be a symlink')
                path = path.resolve()
                evidence = (item['size_bytes'], item['sha256'])
                if path in files and files[path] != evidence:
                    raise InputError('conflicting checkpoint payload references')
                files[path] = evidence
                if owner == rank:
                    local_paths[name] = str(path)
            if owner == rank:
                result = {'history': history, 'checkpoints': local_paths,
                          'manifest_sha256': digest, 'step': descriptor['step'],
                          'field_step': descriptor['step'] * descriptor['field_steps'],
                          'state_modified': False}
        checked = 0
        for index, (path, (length, expected)) in enumerate(sorted(files.items())):
            if index % size != rank:
                continue
            if not path.is_file() or path.stat().st_size != length or _hash(path) != expected:
                raise InputError('checkpoint payload checksum mismatch: ' + str(path))
            checked += 1
        result['files_checked_on_rank'] = checked
        token = (str(root), digest)
    except Exception as exc:
        error = exc
    tokens = _bundle_agreement(comm, error, token)
    if any(value != tokens[0] for value in tokens):
        raise InputError('checkpoint indexes differ across ranks')
    return result
