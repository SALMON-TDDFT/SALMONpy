"""Static sparse routes for coupled endpoint A and physical J."""
from collections import defaultdict
from dataclasses import dataclass, field
from zlib import crc32

import numpy as np

from .errors import InputError
from .distributed import _plan_groups, _rank_ids, _point_ids


_MAP_BLOCK_ROWS = 4096
# Three MPI.DOUBLE elements per point, portable signed 32-bit MPI count.
_VECTOR_ROWS = (2**31 - 1) // 3


def field_any(comm, flag):
    """One int64 per rank, including ranks with no local ports."""
    if comm.size == 1:
        return bool(flag)
    if not hasattr(comm, 'Allreduce'):
        return any(comm.allgather(bool(flag)))
    total = np.empty(1, dtype=np.int64)
    comm.Allreduce(np.array([bool(flag)], dtype=np.int64), total)
    return bool(total[0])


def first_field_failure(comm, value):
    """Choose one diagnostic in solver rank order before any rank can branch."""
    if comm.size == 1:
        return (0, value) if value else None
    if not hasattr(comm, 'Allreduce'):
        return next(((i, v) for i, v in enumerate(comm.allgather(value)) if v), None)
    from mpi4py import MPI
    selected = np.empty(1, dtype=np.int64)
    comm.Allreduce(np.array([comm.rank if value else comm.size], dtype=np.int64),
                   selected, op=MPI.MIN)
    rank = int(selected[0])
    if rank == comm.size:
        return None
    return rank, comm.bcast(value if comm.rank == rank else None, root=rank)


def field_error(comm, error):
    failure = first_field_failure(comm, error)
    return None if failure is None else f'field rank {failure[0]}: {failure[1]}'


def agree_field_status(comm, error):
    reason = field_error(comm, error)
    if reason:
        raise InputError(reason)


def native_init_status(comm, code):
    failure = first_field_failure(comm, int(code))
    if failure is None:
        return None
    rank, selected = failure
    unanimous = not field_any(comm, code != selected)
    return rank, selected, unanimous


def _matches_layer_map(indices, layers):
    """Compare actual triples with the root's row-major boxes in bounded blocks."""
    start = 0
    for end, origin, (plane, row) in layers:
        for offset in range(start, end, _MAP_BLOCK_ROWS):
            stop = min(end, offset + _MAP_BLOCK_ROWS)
            x, rem = np.divmod(np.arange(offset-start, stop-start, dtype=np.int64), plane)
            y, z = np.divmod(rem, row)
            block = indices[offset:stop]
            for d, values in enumerate((x, y, z)):
                # Values are nonnegative. Keep uint64 comparisons exact above 2**53.
                if not np.array_equal(block[:, d].astype(np.uint64, copy=False),
                                      (values + origin[d]).astype(np.uint64)):
                    return False
        start = end
    return start == len(indices)


def agree_field_map(comm, indices, metadata, message, *, layers=None):
    """Compare validated nonnegative integer triples in plan order on field ranks."""
    if comm.size == 1:
        return
    root = comm.rank == 0
    header = None
    if root:
        wide = layers is None and int(indices.max(initial=0)) > np.iinfo(np.uint32).max
        header = len(indices), bool(wide), metadata, layers
    count, wide, reference, layers = comm.bcast(header, root=0)
    flags = np.array([metadata != reference, len(indices) != count, 0], dtype=np.int64)
    # The root selects one protocol for all participants, including dictionary
    # callers and ranks whose local row count or metadata already disagrees.
    if layers is not None:
        if not flags[1]:
            try:
                flags[2] = not _matches_layer_map(indices, layers)
            except (MemoryError, ValueError, OverflowError, FloatingPointError):
                # A failed local check must still join the common rejection vote.
                flags[2] = 1
    else:
        buffer = np.empty((min(count, _MAP_BLOCK_ROWS), 3), dtype=np.uint64 if wide else np.uint32)
        # Even a short or mismatching participant must drain every root block.
        for start in range(0, count, _MAP_BLOCK_ROWS):
            stop = min(start + _MAP_BLOCK_ROWS, count)
            block = buffer[:stop - start]
            if root:
                block[:] = indices[start:stop]
            comm.Bcast(block, root=0)
            if not root and not flags[1] and not flags[2]:
                # Compare as unsigned integers to avoid NumPy promoting int64/uint64 to float.
                local = indices[start:stop].astype(np.uint64, copy=False)
                flags[2] = not np.array_equal(local, block)
    totals = np.empty_like(flags)
    comm.Allreduce(flags, totals)
    if totals.any():
        reasons = [f'{label}={int(n)}' for label, n in zip(
            ('metadata', 'row_count', 'indices'), totals) if n]
        raise InputError(message + ': ' + ', '.join(reasons))


def _payload_edges(edges):
    # Only unit-stride runs preserve wire order as contiguous MPI views.
    def selector(rows):
        if len(rows) and np.all(np.diff(rows) == 1):
            return slice(int(rows[0]), int(rows[-1]) + 1)
        return rows
    return tuple((peer, selector(rows)) for peer, rows in edges)


@dataclass
class Routes:
    drives: tuple
    currents: tuple
    history: tuple
    control: tuple
    row_count: int = field(kw_only=True)
    relay: "_Relay | None" = None
    idle_span: tuple = (0, 0)
    idle_pool: tuple = ()
    relay_budget: int | None = None
    drive_window: int | None = None
    current_window: int | None = None
    current_prefix: tuple = ()
    relay_node: str | None = None
    busy_nodes: tuple = ()

    def __setattr__(self, name, value):
        # Relay plans may arrive after construction. Validate before replacing a live plan.
        if name == 'row_count' and (type(value) is not int or value < 0):
            raise InputError('direct response row count must be a nonnegative integer')
        if name == 'relay' and value is not None:
            value = value.validated(self.row_count)
        super().__setattr__(name, value)

    def __post_init__(self):
        self.drives = _validated_edges(self.drives, self.row_count)
        self.currents = _validated_edges(self.currents, self.row_count)
        self._drive_payload = _payload_edges(self.drives)
        self._current_payload = _payload_edges(self.currents)
        self.history = _validated_edges(self.history, self.row_count)
        # Blocking transfers finish before reuse. Route construction is covered
        # by configure's existing collective error agreement.
        largest = max((len(rows) for edges in (self.drives, self.currents, self.history)
                       for _, rows in edges), default=0)
        self._block = np.empty(1 + 3 * largest, dtype=np.float64)
        self._word = np.empty(1, dtype=np.int64)
        self._minimum = np.empty(1, dtype=np.int64)

    def plan_current_prefix(self):
        # Keep the original peer order and leave the last packet for completion.
        edges = (self.relay or self).currents
        limit = min(_SEND_WINDOW, len(edges) - 1)
        self.current_prefix = tuple((int(rows.max()), peer, rows)
                                    for peer, rows in edges[:max(0, limit)])

    def tune_windows(self):
        active = self.relay or self
        links = self.relay.links if self.relay else ()

        def width(edges):
            count = len(edges) + len(links)
            if count <= _SEND_WINDOW:
                return _SEND_WINDOW
            rows = sum(len(rows) for batch in (edges, links) for _, rows in batch)
            return _payload_window(count, rows)

        self.drive_window = width(active.drives)
        self.current_window = width(active.currents)


@dataclass(frozen=True)
class _Relay:
    drives: tuple
    currents: tuple
    links: tuple = ()
    owner: int = -1
    count: int = 0

    def validated(self, row_count):
        if type(self.count) is not int or self.count < 0:
            raise InputError('invalid relay buffer count')
        # A helper uses its own contiguous buffer, even if it owns no field rows.
        size = self.count if self.owner >= 0 else row_count
        drives = _validated_edges(self.drives, size)
        currents = drives if self.currents is self.drives else _validated_edges(self.currents, size)
        return _Relay(drives, currents, _validated_edges(self.links, size), self.owner, self.count)


def checkpoint_response_A(response):
    return checkpoint_material_rows(response, response._A)


def checkpoint_material_rows(response, values):
    """Expand material rows only at persistence boundaries. Field layout is separate."""
    rows = getattr(response, '_local_rows', ())
    if not len(rows):
        return values
    if values.shape != (len(rows), 3):
        raise InputError('material vector history differs from group ownership')
    dense = np.zeros((len(response.context.plan.point_ids), 3), dtype=values.dtype)
    dense[rows] = values
    return dense


def local_material_rows(response, values):
    """Select material rows after the dense record has been checked."""
    rows = getattr(response, '_local_rows', ())
    if not len(rows):
        return values
    if values.shape != (len(response.context.plan.point_ids), 3):
        raise InputError('saved material vector history differs from plan')
    return values[rows]


def _validated_edges(edges, row_count):
    """Validate before conversion, preserving the caller's communication order."""
    result = []
    limit = min(row_count, np.iinfo(np.intp).max + 1)
    for peer, indices in edges:
        if np.ma.isMaskedArray(indices):
            raise InputError('masked direct response rows are not supported')
        if isinstance(indices, np.ndarray):
            indices = np.asarray(indices)
            if indices.ndim != 1 or indices.dtype.kind not in 'iu':
                raise InputError('direct response rows must be a 1-D integer sequence')
            if indices.size and (int(indices.min()) < 0 or int(indices.max()) >= limit):
                raise InputError('direct response row outside buffer')
        else:
            # NumPy would silently promote mixed lists such as [0, True] to integers.
            if not isinstance(indices, (list, tuple, range)):
                raise InputError('direct response rows must be a 1-D integer sequence')
            for index in indices:
                if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
                    raise InputError('direct response rows must be a 1-D integer sequence')
                if not 0 <= int(index) < limit:
                    raise InputError('direct response row outside buffer')
        rows = np.array(indices, dtype=np.intp, copy=True)
        rows.setflags(write=False)
        result.append((peer, rows))
    return tuple(result)


def _edges(table):
    # Both ends visit edges in the same global (sender, receiver) order.
    return tuple(sorted(table.items()))


_NOTICE_ROWS = 1024


_SEND_WINDOW = 8
_OWNERS, _SHARED, _VOTES, _ROUTES, _CENTERS = range(27132, 27137)


def _sparse_messages(comm, outgoing, tag):
    """Stream sparse messages. Consumers must drain this iterator even on I/O errors.

    Synchronous send completion implies a matching receive has started. Enter
    the nonblocking barrier only after all sends complete, and keep receiving
    until it finishes. Use distinct tags because peers may exit it early.
    """
    pending = []
    exhausted = False
    barrier = None
    while barrier is None or not barrier.Test():
        if comm.iprobe(tag=tag):
            yield comm.recv(tag=tag)
        if barrier is not None:
            continue
        pending = [request for request in pending if not request.Test()]
        while not exhausted and len(pending) < _SEND_WINDOW:
            block = next(outgoing, None)
            if block is None:
                exhausted = True
            else:
                dest, part = block
                if dest == comm.rank:
                    yield comm.rank, part
                else:
                    pending.append(comm.issend((comm.rank, part), dest=dest, tag=tag))
        if exhausted and not pending:
            barrier = comm.Ibarrier()


def _exchange(comm, buckets, tag):
    """Consume sparse buckets and return nonempty (source, rows) in rank order."""
    incoming = defaultdict(list)
    local = buckets.pop(comm.rank, None)
    if local:
        incoming[comm.rank] = local
    if comm.size > 1:
        def blocks():
            while buckets:
                dest, rows = buckets.popitem()
                for start in range(0, len(rows), _NOTICE_ROWS):
                    yield dest, rows[start:start + _NOTICE_ROWS]

        for source, rows in _sparse_messages(comm, blocks(), tag):
            incoming[source].extend(rows)
    return sorted(incoming.items())


@dataclass
class PortLayout:
    owners: dict  # Only rows assigned to this directory shard.
    shared: dict  # Only overlaps incident on this solver rank.


def gather_field_rows(comm, rows, point_count):
    """Only the field leader allocates global offsets and the receive buffer."""
    from ._point_timing import FieldRows
    dtype = np.int32 if point_count <= 1 << 31 else np.int64
    if comm.size == 1:
        return FieldRows(np.array(rows, dtype=dtype), np.array([0, len(rows)], dtype=np.int64))

    from mpi4py import MPI
    root = comm.rank == 0
    error = None
    try:
        local = np.ascontiguousarray(rows, dtype=dtype)
        length = np.array([len(local)], dtype=np.int64)
        counts = np.empty(comm.size, dtype=np.int64) if root else None
    except (MemoryError, ValueError, OverflowError) as exc:
        error = str(exc) or type(exc).__name__
    agree_field_status(comm, error)
    comm.Gather(length, counts, root=0)
    receive = None
    if root:
        try:
            offsets = np.empty(comm.size + 1, dtype=np.int64)
            offsets[0] = 0
            np.cumsum(counts, out=offsets[1:])
            values = np.empty(int(offsets[-1]), dtype=dtype)
            receive = [values, counts, MPI.INT32_T if dtype == np.int32 else MPI.INT64_T]
        except (MemoryError, ValueError, OverflowError) as exc:
            error = str(exc) or type(exc).__name__
    agree_field_status(comm, error)
    comm.Gatherv(local, receive, root=0)
    return FieldRows(values, offsets) if root else None


def partition_ports(comm, rows, count):
    """Resolve ownership once, in field communicator rank order."""
    buckets = defaultdict(list)
    error = None
    for row in rows:
        if (not isinstance(row, (int, np.integer)) or isinstance(row, bool)
                or not 0 <= row < count):
            error = 'invalid field ownership row'
            continue
        buckets[int(row) % comm.size].append(int(row))
    owners = defaultdict(list)
    for source, part in _exchange(comm, buckets, _OWNERS):
        for row in part:
            ranks = owners[row]
            if ranks and ranks[-1] == source:
                error = 'invalid field ownership row'
            ranks.append(source)
    if len(owners) != len(range(comm.rank, count, comm.size)):
        error = error or 'field ownership has uncovered points'
    agree_field_status(comm, error)
    replies = defaultdict(list)
    for row, ranks in owners.items():
        if len(ranks) > 1:
            peers = tuple(ranks)
            for rank in peers:
                replies[rank].append((row, peers))
    shared = dict(item for _, part in _exchange(comm, replies, _SHARED) for item in part)
    return PortLayout(dict(owners), shared)


def _field_routes(response, layout, compact):
    """Join striped ownership with group IDs indexed during admission."""
    c = response.context
    comm = c.solver_comm
    field = _rank_ids(c.group)
    notices = defaultdict(list)
    minima = {}
    replies = defaultdict(list)
    for row in sorted(layout.owners):
        ranks = layout.owners[row]
        gid = response._route_groups[row // comm.size]
        primary = ranks[0]
        notices[gid].append([field[k] for k in ranks])
        if gid not in minima or field[primary] < field[minima[gid]]:
            minima[gid] = primary
        for k in ranks:
            replies[k].append((row, gid, primary))
        if not compact and primary:
            replies[0].append((row, None, primary))

    # Reduce to one control sender per group, without collecting all votes at root.
    votes = defaultdict(list)
    for gid, rank in minima.items():
        votes[gid % comm.size].append((gid, rank))
    winners = {}
    for _, part in _exchange(comm, votes, _VOTES):
        for gid, rank in part:
            if gid not in winners or field[rank] < field[winners[gid]]:
                winners[gid] = rank
    for gid, rank in winners.items():
        replies[rank].append((-1, gid, None))

    offsets = {row: i for i, row in enumerate(response._field_local_rows)}
    drives, currents, history = (defaultdict(list) for _ in range(3))
    control = []
    records = (item for _, part in _exchange(comm, replies, _ROUTES) for item in part)
    for row, gid, primary in sorted(records, key=lambda item: item[0]):
        if gid is None:
            history[field[primary]].append(row)
            continue
        peer = _rank_ids(_plan_groups(c.plan)[gid])[0]
        if row < 0:
            control.append(peer)
            continue
        offset = offsets[row] if compact else row
        currents[peer].append(offset)
        if primary == comm.rank:
            drives[peer].append(offset)
            if not compact and primary:
                history[field[0]].append(row)
    size = len(response._field_local_rows) if compact else len(response._A)
    return Routes(_edges(drives), _edges(currents), _edges(history),
                  tuple(sorted(control)), row_count=size), notices


def _material_routes(group, notice, field_ranks=None):
    """Translate just this material group's owner lists into local row offsets."""
    if len(notice) != len(_point_ids(group)):
        raise InputError('material ownership notice length differs')
    from numbers import Integral
    # Grid estimates use local indices. Wire notices must name field world ranks.
    if field_ranks is not None and not isinstance(field_ranks, range):
        field_ranks = frozenset(field_ranks)
    drives, currents = defaultdict(list), defaultdict(list)
    for local, ranks in enumerate(notice):
        if type(ranks) not in (list, tuple) or not ranks or len(set(ranks)) != len(ranks):
            raise InputError('invalid material ownership notice')
        for rank in ranks:
            if (isinstance(rank, bool) or not isinstance(rank, Integral) or rank < 0 or
                    (field_ranks is not None and int(rank) not in field_ranks)):
                raise InputError('invalid material ownership rank')
            currents[rank].append(local)
        drives[ranks[0]].append(local)
    size = len(notice)
    return Routes(_edges(drives), _edges(currents), (), (min(drives),), row_count=size)


def _triple(values, minimum):
    from numbers import Integral
    values = tuple(values)
    if len(values) != 3 or any(isinstance(x, bool) or not isinstance(x, Integral)
                               or x < minimum for x in values):
        raise ValueError('invalid grid dimensions or cell indices')
    return tuple(map(int, values))


def _yee_tiles(shape, grid, fields):
    """init_grid_parallel ceiling tiles. Assume x-fast field communicator order."""
    from math import prod
    if prod(grid) != fields:
        raise ValueError('field rank count mismatch')
    widths = tuple((n+p-1)//p for n, p in zip(shape, grid))
    if any(n-(p-1)*w < 4 for n, p, w in zip(shape, grid, widths)):
        raise ValueError('last tile below native stencil minimum')
    jumps = (1, grid[0], grid[0]*grid[1])

    def ranks(cell):
        cell = _triple(cell, 0)
        if any(i >= n for i, n in zip(cell, shape)):
            raise ValueError('coupling cell outside grid')
        center = sum((i//w)*jump for i, w, jump in zip(cell, widths, jumps))
        # Only the three lower faces, never diagonal neighbors. partition_ports
        # sorts participants by field rank, so the center need not send A.
        faces = [center-jump for i, w, jump in zip(cell, widths, jumps) if i and i % w == 0]
        return tuple(sorted([center, *faces]))

    return ranks


def _field_grid_alternatives(shape, baseline, *, coordinate=False):
    """Keep at most eight alternatives, including interior three-axis splits."""
    from itertools import permutations
    from math import isqrt, prod
    shape = _triple(shape, 1)
    baseline = _triple(baseline, 1)
    fields = prod(baseline)
    choices = dict.fromkeys(permutations(baseline))
    # Keep the existing permutations and planes first. Use spare scans for
    # three-dimensional splits that preserve one baseline rank count.
    def best_pair(axis, fixed):
        pairs = []
        remaining = fields // fixed
        for divisor in range(1 if fixed == 1 else 2, isqrt(remaining)+1):
            if remaining % divisor:
                continue
            for a, b in ((divisor, remaining//divisor), (remaining//divisor, divisor)):
                grid = [a, b]
                grid.insert(axis, fixed)
                try:
                    (_coordinate_tiles if coordinate else _yee_tiles)(shape, grid, fields)
                except ValueError:
                    continue
                area = sum((p-1)*(prod(shape)//n) for n, p in zip(shape, grid))
                pairs.append((area, tuple(grid)))
        return min(pairs, default=None)

    for axis in range(3):
        plane = best_pair(axis, 1)
        if plane:
            choices[plane[1]] = None
    choices.pop(baseline, None)
    interior = [best_pair(axis, fixed) for axis, fixed in enumerate(baseline) if fixed > 1]
    for _, grid in sorted(pair for pair in interior if pair):
        if len(choices) >= 8:
            break
        if grid != baseline:
            choices[grid] = None
    return tuple(choices)


def _coordinate_tiles(shape, grid, fields):
    """Invert floor(n*q/p) with one ghost on both sides, z fastest."""
    from itertools import product
    from math import prod
    if prod(grid) != fields or any(p > n for n, p in zip(shape, grid)):
        raise ValueError('invalid coordinate field decomposition')

    def ranks(cell):
        axes = []
        for i, n, p in zip(_triple(cell, 0), shape, grid):
            if not 1 <= i < n - 1:
                raise ValueError('crystal nodes must clear the grid boundary')
            # Tiles containing i-1, i or i+1 cover the node including ghosts.
            axes.append(range((i*p-1)//n, ((i+2)*p-1)//n + 1))
        return tuple((x*grid[1]+y)*grid[2]+z for x, y, z in product(*axes))

    return ranks


def _coordinate_costs(shape, grid):
    """Periodic axis sweeps with core-only or ghost-padded transverse faces."""
    from math import prod
    axes = [d for d, p in enumerate(grid) if p > 1]
    def area(padding):
        return sum(grid[d] * prod(shape[j] + padding*grid[j] for j in range(3) if j != d)
                   for d in axes)
    return dict(halo_axes=len(axes), core_faces=area(0), padded_faces=area(2))


def _grouping_costs(groups, points, shape, grid, coordinate, *, reference=None, pair_mask=None):
    """Score regular layouts and optional owner pairs in one ownership pass."""
    from array import array
    fields = len(_rank_ids(groups.field))
    k = len(groups.points)
    count = (groups.count - 1) * k
    owners = (_coordinate_tiles if coordinate else _yee_tiles)(
        _triple(shape, 1), _triple(grid, 1), fields)
    q, extra = divmod(count, fields)
    modes = 2 if pair_mask is None else 3
    calls = [array('Q', [0]) * fields for _ in range(modes)]
    split = [0] * modes
    pending = [{} for _ in calls]
    pairs = {}
    if pair_mask is not None:
        pair_mask.extend(bytes((count+7)//8))
    if reference is not None:
        rows = array('Q', [0]) * fields
        owned = array('Q', [0]) * fields
        shared_edges = set()
        widths = [array('Q', [0]) * (3 * (groups.count - 1)) for _ in calls]

    def offsets():
        # Aligned column strips finish each contiguous group immediately
        # and keep at most one block of partially visited stripes across successive rows.
        # With unaligned strips, contiguous groups can cross both ends
        # of a row. Prefer row order if that would retain too many rows.
        block = 2*k if pair_mask is not None else k
        if fields % block and (block >= fields or 2 * (q + 1) >= fields):
            yield from range(count)
            return
        for col in range(0, min(fields, count), block):
            width = min(block, fields - col)
            for start in range(col, count, fields):
                yield from range(start, min(count, start + width))

    def tally(mode, gid, peers):
        if reference is not None:
            widths[mode][3*gid+2] += len(peers)
        active = pending[mode]
        if gid not in active:
            active[gid] = (0, set(), set())
        seen, drives, currents = active[gid]
        drives.add(peers[0])
        currents.update(peers)
        if seen + 1 < k:
            active[gid] = (seen + 1, drives, currents)
            return
        del active[gid]
        if reference is not None:
            widths[mode][3*gid] = len(drives)
            widths[mode][3*gid+1] = len(currents)
        split[mode] += len(currents) > 1
        for ranks in (drives, currents):
            for rank in ranks:
                calls[mode][rank] += 1

    for offset in offsets():
        peers = owners(points[groups.points.start + offset])
        if reference is not None:
            if coordinate:
                shared_edges.update((peers[0], peer) for peer in peers[1:])
            rows[peers[0]] += 1
            for rank in peers:
                rows[rank] += 1
                owned[rank] += 1
        row, col = divmod(offset, fields)
        slot = col * q + min(col, extra) + row
        tally(0, offset // k, peers)
        tally(1, slot // k, peers)
        if pair_mask is not None:
            first = (offset // k) & ~1
            if first+1 == groups.count-1:
                tally(2, first, peers)
                continue
            batch = pairs.setdefault(first, [])
            batch.append((peers, offset))
            if len(batch) == 2*k:
                # Sort by primary owner, then shared faces, then stable ID.
                # Only the membership bit is needed outside initialization.
                for j, (owners_at_point, index) in enumerate(sorted(batch)):
                    if j >= k:
                        pair_mask[index//8] |= 1 << (index%8)
                    tally(2, first + (j >= k), owners_at_point)
                del pairs[first]
    if reference is not None:
        if not reference:
            reference.append(widths[0])
        base = reference[0]
        reports = []
        for mode, values in enumerate(calls):
            w = widths[mode]
            widened = sum(w[i] > base[i] or w[i+1] > base[i+1] or w[i+2] > base[i+2]
                          for i in range(0, len(w), 3))
            reports.append(_grid_report(shape, grid, values, rows, owned, widened,
                                        split[mode], sum(owned)-count))
            if coordinate:
                reports[-1].update(_coordinate_costs(shape, grid), shared_edges=len(shared_edges))
        return reports
    # A row goes to its primary and J to every owner in either layout.
    # Both total and per-rank payload bytes are therefore invariant.
    return tuple((sum(values), max(values), n) for values, n in zip(calls, split))


_GRID_LIMITS = ('aj_messages', 'aj_bytes', 'peak_messages', 'peak_bytes', 'peak_owned',
               'multi_rank_groups', 'widened_groups', 'extra_shared_rows', 'internal_faces', 'neighbor_pairs', 'peak_cells')


_COORDINATE_LIMITS = ('halo_axes', 'core_faces', 'padded_faces', 'shared_edges')


def _grid_report(shape, grid, calls, rows, owned, widened, split, shared):
    from math import prod
    fields = len(calls)
    return dict(grid=grid, aj_messages=sum(calls), aj_bytes=24*sum(rows),
                peak_cells=prod((n+p-1)//p for n, p in zip(shape, grid)),
                peak_messages=max(calls), peak_bytes=24*max(rows), peak_owned=max(owned),
                peak_over_mean=round(max(calls)*fields/sum(calls), 2),
                idle=calls.count(0), widened_groups=widened, multi_rank_groups=split, extra_shared_rows=shared,
                neighbor_pairs=sum((p-1)*(fields//p) for p in grid),
                internal_faces=sum((p-1)*(prod(shape)//n) for n, p in zip(shape, grid)))


def _joint_layer_grids(plan, points, shape, candidates, *, masks=None, coordinate=False):
    """Compare layer groupings per field grid, retaining the sequential fallback."""
    from .distributed import _prefer_stripe
    groups = _plan_groups(plan)
    fields = len(_rank_ids(groups.field))
    shape = _triple(shape, 1)
    limits = _GRID_LIMITS + (_COORDINATE_LIMITS if coordinate else ())
    reports, reference = [], []
    for candidate in candidates:
        grid = _triple(candidate, 1)
        try:
            (_coordinate_tiles if coordinate else _yee_tiles)(shape, grid, fields)
        except ValueError as exc:
            if not reports:
                raise
            reports.append(dict(grid=grid, rejected=str(exc), eligible=False))
            continue
        mask = bytearray() if masks is not None else None
        costs = _grouping_costs(groups, points, shape, grid, coordinate, reference=reference, pair_mask=mask)
        if masks is not None:
            masks[grid] = bytes(mask)
        for mode, report in enumerate(costs):
            report['group_by_stripe'] = mode == 1
            report['paired'] = mode == 2
            base = reports[0] if reports else report
            report['eligible'] = all(report[k] <= base[k] for k in limits)
            reports.append(report)

    def score(r):
        return r['peak_messages'], r['peak_bytes'], r['aj_messages'], r['internal_faces']

    # Reproduce the former grid-first choice, including its strict peak rule.
    plain = min((r for r in reports if r['eligible'] and not r['group_by_stripe'] and not r['paired']), key=score)
    if score(plain)[:2] >= score(reports[0])[:2]:
        plain = reports[0]
    stripe = reports[reports.index(plain)+1]
    def cost(r):
        return r['aj_messages'], r['peak_messages'], r['multi_rank_groups']
    # Coordinate fields previously optimized only their grid. Keep that
    # reference so even same-grid stripes must pass every ghost/peer limit.
    previous = stripe if not coordinate and _prefer_stripe(cost(plain), cost(stripe)) else plain
    # Keep the incumbent on ties. Regrouping on the same grid was already
    # allowed to change individual peer lists by the fixed-grid policy.
    best = previous
    for r in reports:
        if r.get('paired'):
            continue
        r['eligible'] = r is previous or (
            r['eligible'] and all(r[k] <= previous[k] for k in limits))
        if r['eligible'] and score(r)[:3] < score(best)[:3]:
            best = r
    incumbent = best
    for r in reports:
        if r.get('paired'):
            r['eligible'] = r['eligible'] and all(r[k] <= incumbent[k] for k in limits)
            if r['eligible'] and score(r)[:3] < score(best)[:3]:
                best = r
    return dict(selected=best['grid'], group_by_stripe=best['group_by_stripe'], paired=best['paired'],
                sequential=dict(previous), candidates=reports)


def compare_field_grids(plan, points, shape, candidates, *, coordinate=False):
    """Screen field ownership at initialization. First candidate is the baseline."""
    shape = _triple(shape, 1)
    entries = _plan_groups(plan)
    plan.validate(sum(len(_rank_ids(g)) for g in entries))
    fields = len(_rank_ids(next(g for g in entries if g.role == 'field')))
    reports = []
    baseline_widths = []
    for candidate in candidates:
        grid = _triple(candidate, 1)
        try:
            ranks = (_coordinate_tiles if coordinate else _yee_tiles)(shape, grid, fields)
        except ValueError as exc:
            if not reports:
                raise
            reports.append(dict(grid=grid, rejected=str(exc)))
            continue
        calls, rows, owned = ([0]*fields for _ in range(3))
        split = shared = widened = 0
        shared_edges = set()
        group_number = 0
        for group in entries:
            if group.role == 'field':
                continue
            notice = [ranks(points[i]) for i in _point_ids(group)]
            routes = _material_routes(group, notice, range(fields))
            shared += sum(len(peers)-1 for peers in notice)
            if coordinate:
                for peers in notice:
                    shared_edges.update((peers[0], peer) for peer in peers[1:])
            split += len(routes.currents) > 1
            traffic = (len(routes.drives), len(routes.currents), sum(map(len, notice)))
            if not reports:
                baseline_widths.append(traffic)
            elif any(new > old for new, old in zip(traffic, baseline_widths[group_number])):
                widened += 1
            group_number += 1
            for rank, indices in routes.drives:
                calls[rank] += 1
                rows[rank] += len(indices)
            for rank, indices in routes.currents:
                calls[rank] += 1
                rows[rank] += len(indices)
                owned[rank] += len(indices)
        if not sum(calls):
            raise ValueError('at least one material point required')
        reports.append(_grid_report(shape, grid, calls, rows, owned, widened, split, shared))
        if coordinate:
            reports[-1].update(_coordinate_costs(shape, grid), shared_edges=len(shared_edges))
    if not reports:
        raise ValueError('baseline field grid required')
    # Never hide a tradeoff behind a weighted score. Include the baseline.
    metrics = _GRID_LIMITS
    if coordinate:
        metrics += _COORDINATE_LIMITS
    for report in reports:
        report['eligible'] = 'rejected' not in report and all(report[k] <= reports[0][k] for k in metrics)
    best = min((r for r in reports if r['eligible']),
               key=lambda r: (r['peak_messages'], r['peak_bytes'], r['aj_messages'], r['internal_faces']))
    return dict(selected=best['grid'], candidates=reports)


_LOAD_METRICS = ('messages', 'payload_bytes', 'owned_rows', 'drive_rows')


def _route_load(comm, routes, *, relay=False):
    """Fixed-size field-only reduction of logical A/J traffic, once at setup."""
    drives = sum(len(rows) for _, rows in routes.drives)
    owned = sum(len(rows) for _, rows in routes.currents)
    local = np.array([len(routes.drives) + len(routes.currents),
                      24 * (drives + owned), owned, drives], dtype=np.int64)
    counts = np.concatenate((local, local != 0))
    extra = ()
    if relay:
        routes.idle_span = (0, 0)
        routes.idle_pool = ()
        routes.relay_budget = None
        routes.busy_nodes = ()
    if comm.size == 1:
        totals, peaks, winners = counts, local, np.zeros_like(local)
    elif hasattr(comm, 'Allreduce'):
        from mpi4py import MPI
        totals, peaks, winners = np.empty_like(counts), np.empty_like(local), np.empty_like(local)
        comm.Allreduce(counts, totals)
        comm.Allreduce(local, peaks, op=MPI.MAX)
        ballot = np.where(local == peaks, comm.rank, comm.size).astype(np.int64)
        if relay and _hot(int(peaks[0]), int(totals[0]), comm.size) and totals[4] < comm.size:
            # Local query only. All ranks use the same MPI binding.
            name = getattr(MPI, 'Get_processor_name', None)
            routes.relay_node = name() if callable(name) else None
            # Piggyback bounded candidate IDs on the existing field MIN.
            levels, unit = _relay_units(comm.size, int(peaks[1]))
            slots = np.full(_nomination_words(unit), np.iinfo(_nomination_dtype(comm.size)).max, dtype=np.int64)
            if _hot(int(local[0]), int(totals[0]), comm.size):
                _weighted_nomination(slots, comm.rank, comm.size, int(local[1]), levels, unit)
            # Join the idle suffix and prefix on a ring. Only rank IDs
            # and the size sentinel enter this field-local MIN.
            bounds = (comm.rank, comm.size-1-comm.rank) if local[0] else (comm.size, comm.size)
            # Nominate one idle rank per interval in the same MIN. All
            # fields are nonnegative and must represent the size sentinel.
            bins = _idle_bins(comm.size, comm.size-int(totals[4]))
            samples = np.full(bins, comm.size, dtype=np.int64)
            if bins and not local[0]:
                samples[comm.rank*bins//comm.size] = comm.rank
            dtype = _nomination_dtype(comm.size)
            # A second hot owner is possible only if even the combined
            # remaining load qualifies. All ranks use the same vote length.
            multiple = _hot(int(totals[0]-peaks[0]), int(totals[0]), comm.size)
            busy = np.full(_NODE_BINS if multiple else 0, 65535, dtype=dtype)
            if multiple and routes.relay_node is not None and _hot(int(local[0]), int(totals[0]), comm.size):
                _mark_busy(busy, routes.relay_node)
            ballot = np.concatenate((ballot, slots, bounds, samples, busy)).astype(dtype, copy=False)
            reduced = np.empty_like(ballot)
            comm.Allreduce(ballot, reduced, op=MPI.MIN)
            winners = reduced[:4]
            end = 4+len(slots)
            extra, caps = _decode_nominations(reduced[4:end], comm.size, int(winners[0]), levels, unit)
            if comm.rank in extra:
                routes.relay_budget = _relay_budgets(extra, int(totals[1]), caps)[comm.rank]
            head, tail = map(int, reduced[end:end+2])
            routes.idle_span = comm.size-tail, head+tail
            routes.idle_pool = _idle_pool(comm.size, extra, routes.idle_span, reduced[end+2:end+2+bins])
            if comm.rank in extra and len(extra) > 1:
                routes.busy_nodes = tuple(map(int, reduced[end+2+bins:]))
        else:
            comm.Allreduce(ballot, winners, op=MPI.MIN)
    else:
        # Object-only test communicators.
        records = np.asarray(comm.allgather(counts))
        totals = records.sum(axis=0)
        peaks = records[:, :len(local)].max(axis=0)
        winners = records[:, :len(local)].argmax(axis=0)
        if relay:
            extra = _relay_owners(records[:, 0])
            if extra:
                if comm.rank in extra:
                    routes.relay_budget = _model_budgets(extra, records[:, 1])[comm.rank]
                active = np.flatnonzero(records[:, 0])
                start = int(active[-1])+1
                routes.idle_span = start, comm.size-start+int(active[0])
                samples = _idle_samples(records[:, 0])
                routes.idle_pool = _idle_pool(comm.size, extra, routes.idle_span, samples)
    return tuple(map(int, np.concatenate((totals, peaks, winners)))) + extra


def route_diagnostics(response):
    """Decode the original ownership load before optional A/J relaying."""
    data = getattr(response, '_route_load', None)
    if data is None:
        return None
    c = response.context
    ranks = _rank_ids(_plan_groups(c.plan)[c.field_group])
    size = len(ranks)
    report = dict(schema='salmonpy.route-load/1', field_ranks=size, metrics={})
    n = len(_LOAD_METRICS)
    for i, key in enumerate(_LOAD_METRICS):
        total, active, peak, winner = data[i::n]
        report['metrics'][key] = dict(
            total=total, active_ranks=active, mean=total/size,
            active_mean=total/active if active else None,
            peak=peak, peak_world_rank=ranks[winner] if active else None,
            peak_share=peak/total if total else None,
            peak_over_mean=peak*size/total if total else None,
            peak_over_active_mean=peak*active/total if total else None)
    report['empty_field_ranks'] = size - report['metrics']['owned_rows']['active_ranks']
    report['extra_shared_rows'] = report['metrics']['owned_rows']['total'] - report['metrics']['drive_rows']['total']
    return report


_RELAY_MIN_MESSAGES = 256
_RELAY_VOLUME_DIVISOR = 8
_RELAY_PROBE, _RELAY_PLAN, _RELAY_PEER, _RELAY_A, _RELAY_J = range(27150, 27155)


_RELAY_BUCKETS = 16
_NODE_BINS = 32
_RELAY_SKEW = 8
_RELAY_RADIUS = 512
_RELAY_MAX_HELPERS = 64


def _node_key(node):
    # Pair old buckets i and i+16. Their disjoint key halves let us
    # reconstruct the original occupancy from the same MIN vote.
    h = crc32(str(node).encode('utf-8', 'surrogatepass'))
    return 2*(h % 16), (h >> 5) % 32767 + (32767 if h & 16 else 0)


def _mark_busy(words, node):
    i, key = _node_key(node)
    words[i] = min(int(words[i]), key)
    words[i+1] = min(int(words[i+1]), 65534-key)


def _node_status(words, node):
    """0 free, 1 previously excluded but outside the range, 2 possibly busy."""
    if not len(words):
        return 0
    i, key = _node_key(node)
    lo, hi = int(words[i]), 65534-int(words[i+1])
    if lo <= key <= hi:
        return 2
    return int(lo < 32767 if key < 32767 else hi >= 32767)


def _spread_recovered(groups, parents, nodes, recovered):
    # Keep the existing tree and packet boundaries, including compression.
    # MPI rank IDs use BININT1, BININT2 or BININT in peer notices.
    if not recovered or len(groups) < 2:
        return groups, parents
    occupied = set()
    used = {nodes[h] for h in groups}
    spare = {}
    for rank, node in recovered.items():
        if node not in used:
            spare[node] = min(rank, spare.get(node, rank))
    choices = sorted(spare.values(), reverse=True)
    mapping = {}
    for h in sorted(groups):
        limit = 256 if h < 256 else 65536 if h < 65536 else 2**31
        if nodes[h] in occupied and choices and choices[-1] < limit:
            mapping[h] = choices.pop()
        occupied.add(nodes[h])
    if not mapping:
        return groups, parents
    return ({mapping.get(h, h): peers for h, peers in groups.items()},
            {mapping.get(c, c): mapping.get(p, p) for c, p in parents.items()})


def _hot(messages, total, size):
    return messages >= _RELAY_MIN_MESSAGES and messages*size >= _RELAY_SKEW*total


def _nominate(slots, rank, size):
    # First and last qualifying ranks per stripe, even for strided layouts.
    i = 2*(rank % _RELAY_BUCKETS)
    slots[i] = min(slots[i], rank)
    slots[i+1] = min(slots[i+1], size-1-rank)


def _nominees(slots, size, peak):
    selected = {peak}
    for i, value in enumerate(slots):
        if value < size:
            selected.add(size-1-int(value) if i % 2 else int(value))
    return tuple(sorted(selected))


def _relay_owners(messages):
    """Equivalent selection for object communicators and synthetic plans."""
    size = len(messages)
    total = int(sum(messages))
    peak = max(range(size), key=messages.__getitem__)
    if not _hot(int(messages[peak]), total, size) or min(messages) != 0:
        return ()
    slots = [size]*(2*_RELAY_BUCKETS)
    for rank, count in enumerate(messages):
        if _hot(int(count), total, size):
            _nominate(slots, rank, size)
    return _nominees(slots, size, peak)


def _nomination_dtype(size):
    if size <= np.iinfo(np.uint16).max:
        return np.uint16
    return np.int32 if size <= np.iinfo(np.int32).max else np.int64


def _relay_units(size, peak_bytes):
    # Stripe membership already encodes rank % buckets. Spend the freed
    # bits on an upper bound for forwarded bytes, leaving MAX as sentinel.
    stripes = (size+_RELAY_BUCKETS-1)//_RELAY_BUCKETS
    levels = min(65535, int(np.iinfo(_nomination_dtype(size)).max)//stripes)
    return levels, max(1, (peak_bytes+levels-1)//levels)


def _nomination_words(unit):
    # A smaller rounding error cannot waste a whole forwarded A/J row.
    return _RELAY_BUCKETS * (3 if unit > 48 else 2)


def _weighted_nomination(slots, rank, size, volume, levels, unit):
    i = 2*(rank % _RELAY_BUCKETS)
    weight, remainder = divmod(volume-1, unit)
    if len(slots) > 2*_RELAY_BUCKETS:
        j = 2*_RELAY_BUCKETS + i//2
        sentinel = int(np.iinfo(_nomination_dtype(size)).max)
        slots[j] = min(int(slots[j]), remainder, sentinel)
    for slot, distance in ((i, rank), (i+1, size-1-rank)):
        slots[slot] = min(int(slots[slot]), distance//_RELAY_BUCKETS*levels+weight)


def _decode_nominations(slots, size, peak, levels, unit):
    sentinel = np.iinfo(_nomination_dtype(size)).max
    # A peak inside a stripe may not be an endpoint. Never cap it below
    # its possible demand in that case.
    caps = {peak: levels*unit}
    endpoints = 2*_RELAY_BUCKETS
    for i, value in enumerate(slots[:endpoints]):
        if value == sentinel:
            continue
        block, weight = divmod(int(value), levels)
        stripe = i//2
        distance = block*_RELAY_BUCKETS
        rank = (size-1-distance-(size-1-stripe) % _RELAY_BUCKETS
                if i % 2 else distance+stripe)
        cap = (weight+1)*unit
        if i % 2 and len(slots) > endpoints:
            # Both extremes must identify the same rank. Otherwise MIN
            # may have picked another owner's remainder in this stripe.
            first = int(slots[i-1]) // levels * _RELAY_BUCKETS + stripe
            remainder = int(slots[endpoints+stripe])
            if first == rank and remainder < sentinel:
                cap = weight*unit + remainder + 1
        caps[rank] = cap
    return tuple(sorted(caps)), caps


def _relay_budgets(owners, volume, caps):
    """Fund one hop first, then divide unused capacity among disjoint trees."""
    remaining = volume//_RELAY_VOLUME_DIVISOR
    result = {}
    for i, rank in enumerate(sorted(owners, key=caps.get)):
        share = remaining//(len(owners)-i)
        result[rank] = min(share, caps[rank])
        remaining -= result[rank]
    if remaining and len(owners) > 1:
        # Every owner is fully funded. A second hop may use the surplus
        # without taking bytes from a peer. Round down to preserve the cap.
        total = sum(result.values())
        if total:
            for rank in result:
                result[rank] += remaining * result[rank] // total
    return result


def _model_budgets(owners, volumes):
    if not owners:
        return {}
    levels, unit = _relay_units(len(volumes), int(max(volumes)))
    size = len(volumes)
    slots = [int(np.iinfo(_nomination_dtype(size)).max)]*_nomination_words(unit)
    for r in owners:
        _weighted_nomination(slots, r, size, int(volumes[r]), levels, unit)
    # The only possible non-endpoint owner is the global peak.
    caps = dict.fromkeys(owners, levels*unit)
    caps.update(_decode_nominations(slots, size, owners[0], levels, unit)[1])
    return _relay_budgets(owners, int(sum(volumes)), caps)


def _idle_bins(size, idle):
    return min(size, 128) if idle >= _RELAY_MAX_HELPERS else 0


def _idle_samples(messages):
    """Replay the interval MIN for object communicators and synthetic plans."""
    size = len(messages)
    bins = _idle_bins(size, sum(not n for n in messages))
    samples = [size]*bins
    if bins:
        for rank, n in enumerate(messages):
            if not n:
                slot = rank*bins//size
                samples[slot] = min(samples[slot], rank)
    return samples


def _idle_pool(size, owners, span, samples):
    """Supplement a short or tightly packed idle span with existing nominees."""
    first, length = span
    required = len(owners)*_RELAY_MAX_HELPERS
    if not required or length+len(samples) < required:
        return ()
    if length >= required:
        # For contiguous placement, prefer one helper per four field ranks.
        # Rank proximity is only a hint. No topology or extra probe is needed.
        # Keep the implicit stride for widely spaced nominees and large pools.
        if length >= 4*required or required > len(samples):
            return ()
        occupied = {rank//4 for rank in owners}
        spread = []
        for offset in range(0, length, 4):
            rank = (first+offset) % size
            if rank//4 not in occupied:
                spread.append(rank)
                occupied.add(rank//4)
        for sample in samples:
            rank = int(sample)
            if len(spread) == required:
                break
            if rank < size and rank//4 not in occupied:
                spread.append(rank)
                occupied.add(rank//4)
        # Use a shared candidate table only if every owner gets its full
        # quota. Otherwise preserve the original deterministic assignment.
        return tuple(spread) if len(spread) == required else ()
    interior = [int(r) for r in samples if r < size and (int(r)-first) % size >= length]
    if length+len(interior) < required:
        return ()
    return tuple((first+i) % size for i in range(length)) + tuple(interior[:required-length])


def _idle_candidates(owner, owners, size, span, pool=()):
    """Divide the known idle ranks without overlapping owners."""
    if pool:
        return pool[owners.index(owner)::len(owners)]
    first, length = span
    stride = length // (len(owners)*_RELAY_MAX_HELPERS)
    if not stride:
        return None
    start = first + owners.index(owner)*stride
    step = len(owners)*stride
    return tuple((start+i*step) % size for i in range(_RELAY_MAX_HELPERS))


def _candidate_owner(rank, owners, size):
    if rank in owners:
        return None
    if owners and size-1 <= _RELAY_RADIUS:
        # All owners see the same ring. Number non-owners densely so each
        # complete round gives every owner one candidate. Rotate successive
        # rounds to spread idle ranks occurring at the owner-count stride.
        ordinal = rank - sum(p < rank for p in owners)
        cycle, offset = divmod(ordinal, len(owners))
        return owners[(cycle+offset) % len(owners)]
    nearby = [p for p in owners if (rank-p) % size <= _RELAY_RADIUS]
    if not nearby:
        return None
    # Mix the rank before selection so a periodic idle pattern is not
    # systematically assigned to the same owner.
    return nearby[((rank*2654435761 & 0xffffffff)*len(nearby)) >> 32]


def _relay_candidates(owner, owners, size):
    for offset in range(1, min(size, _RELAY_RADIUS+1)):
        rank = (owner+offset) % size
        if _candidate_owner(rank, owners, size) == owner:
            yield rank


def _relay_partition(sizes, helpers, messages, byte_budget, *, incoming=None):
    """Minimize the maximum of owner J receives and helper A/J receives."""
    if not helpers or messages < _RELAY_MIN_MESSAGES:
        return {}
    if incoming is None:
        incoming = messages // 2
    # Each eligible peer costs one extra A and J row block. Prefer small
    # blocks, retaining route order among equal sizes for run compression.
    bins = [[] for _ in range(9)]
    for peer, n in sizes:
        if 0 < n <= 8:
            bins[n].append(peer)
    peers = []
    for n in range(1, 9):
        take = min(len(bins[n]), byte_budget // (48*n))
        peers.extend(bins[n][:take])
        byte_budget -= 48*n*take

    # Moving m peers to h helpers leaves incoming-m+h receives at the
    # owner and at most ceil(m/h)+1 at a helper. The two bounds cross
    # at peak >= (incoming+2*h)/(h+1). Break ties by fewer links, then
    # fewer forwarded rows. Keep the original minimum savings thresholds.
    best = None
    for h in range(1, min(len(helpers), _RELAY_MAX_HELPERS, len(peers)//2)+1):
        minimum = max(2*h, h+(messages+3)//4)
        peak = max((incoming+3*h)//(h+1), incoming+h-len(peers))
        moved = max(minimum, incoming+h-peak)
        helper_peak = (moved+h-1)//h + 1
        if moved > len(peers) or 4*helper_peak > messages:
            continue
        choice = (max(peak, helper_peak), h, moved)
        if best is None or choice < best:
            best = choice
    if best is None:
        return {}
    _, width, moved = best
    span, remainder = divmod(moved, width)
    # Peer selection is a prefix of the size bins. Keep equal-size runs
    # contiguous within each helper and leave uniform routes untouched.
    if width > 1 and moved > len(next(bucket for bucket in bins if bucket)):
        counts = [0]*width
        loads = [0]*width
        chunks = []
        start = 0
        # The former contiguous split has at most two group lengths.
        # For each length only its last group can have the highest load.
        ends = [(moved, span)]
        if remainder:
            ends.append((remainder*(span+1), span+1))
        old = [0]*len(ends)
        for n, bucket in enumerate(bins):
            stop = min(moved, start + len(bucket))
            if start == stop:
                continue
            for j, (end, length) in enumerate(ends):
                old[j] += n * max(0, min(stop, end) - max(start, end-length))
            chunks.append((n, start, stop))
            start = stop
            if stop == moved:
                break
        old_peak = max(old)
        # Deal the largest blocks first. Give each bin's remainder to
        # helpers with fewer peers, breaking ties by assigned row count.
        slices = [[] for _ in range(width)]
        for n, start, stop in reversed(chunks):
            base, extra = divmod(stop-start, width)
            order = sorted(range(width), key=lambda i: (counts[i], loads[i]))
            lengths = [base]*width
            for i in order[:extra]:
                lengths[i] += 1
            for i, length in enumerate(lengths):
                if length:
                    slices[i].append((start, start+length))
                    counts[i] += length
                    loads[i] += n*length
                    start += length
        if max(loads) < old_peak:
            return {helpers[i]: [peers[j] for a, b in reversed(parts) for j in range(a, b)]
                    for i, parts in enumerate(slices)}
    groups = {}
    start = 0
    for i, helper in enumerate(helpers[:width]):
        stop = start + span + (i < remainder)
        groups[helper] = peers[start:stop]
        start = stop
    return groups


def _relay_tree(peers, budget, helpers, depth):
    """Best peak for identical peer blocks. Budget counts extra block hops.

    Return children by field rank. Material leaves follow the field ranks.
    Minimize peak degree, then extra traffic and helper count. The planner
    assumes distinct idle helpers and no other traffic at the owner.
    """
    if peers < 1 or budget < 0 or helpers < 0 or depth not in (1, 2):
        raise ValueError('invalid relay model')
    # Each helper replaces one outgoing link and needs one parent link.
    lower = (peers+3*helpers)//(helpers+1)
    for degree in range(min(peers, max(lower, peers-budget)), peers+1):
        if degree == peers:
            return [list(range(1, peers+1))]
        choices = []
        for first in range(1, min(degree, helpers)+1):
            # Fill direct root links first. Every second relay displaces
            # one leaf, gaining at most degree-2 leaves at one more hop.
            moved = peers-(degree-first)
            excess = max(0, moved-first*(degree-1))
            if excess and (depth == 1 or degree <= 2):
                continue
            second = (excess+degree-3)//(degree-2) if excess else 0
            deep = excess+second
            if (first+second <= helpers and second <= first*(degree-1)
                    and moved+deep <= budget):
                choices.append((moved+deep, first, second, deep))
        if choices:
            break
    _, first, second, deep = min(choices)
    tree = [list(range(1, first+1))] + [[] for _ in range(first+second)]
    for i in range(second):
        tree[1+i%first].append(first+1+i)
    leaf = len(tree)
    for rank, children in enumerate(tree):
        if rank == 0:
            count = degree-first
        elif rank <= first:
            count = min(degree-1-len(children), len(tree)+peers-deep-leaf)
        else:
            count = deep//second + int(rank-first <= deep%second)
        children.extend(range(leaf, leaf+count))
        leaf += count
    return tree


def _relay_assignment(sizes, idle, messages, budget, incoming):
    """Return material peers per helper and optional second-level parents."""
    groups = _relay_partition(sizes, idle, messages, budget, incoming=incoming)
    if not (groups and messages == 2*incoming == 2*len(sizes)):
        return groups, {}
    width = sizes[0][1]
    if not 1 <= width <= 8 or any(n != width for _, n in sizes):
        return groups, {}
    hops = budget//(48*width)
    if hops <= incoming:
        return groups, {}
    baseline = max(incoming-sum(map(len, groups.values()))+len(groups),
                   1+max(map(len, groups.values())))
    tree = _relay_tree(incoming, hops, min(len(idle), _RELAY_MAX_HELPERS), 2)
    peak = max(len(children)+int(i != 0) for i, children in enumerate(tree))
    # Pay for an extra dependency only for a substantial peak reduction.
    if 4*peak > 3*baseline:
        return groups, {}
    nested, parents = {}, {}
    for i, children in enumerate(tree[1:]):
        helper = idle[i]
        nested[helper] = []
        for child in children:
            if child < len(tree):
                parents[idle[child-1]] = helper
            else:
                nested[helper].append(sizes[child-len(tree)][0])
    return (nested, parents) if parents else (groups, {})


def _relay_saves_latency(groups, parents, nodes, owner_node, messages):
    """Compare startup time in units of one message, per hot owner.

    Assume serialized injection on each node and parallel progress across
    nodes. Charge one extra startup per forwarding level for both A and J.
    The owner still handles the original payload. The separate byte budget
    limits forwarding overhead. This estimates latency, not elapsed seconds.
    """
    if not groups or owner_node is None:
        return bool(groups)
    loads = defaultdict(int)
    roots = len(groups) - len(parents)
    loads[owner_node] = messages - 2*(sum(map(len, groups.values())) - roots)
    for helper, peers in groups.items():
        loads[nodes[helper]] += 2*(1 + len(peers))
    for parent in parents.values():
        loads[nodes[parent]] += 2
    depth = 2 if parents else 1
    return max(loads.values()) + 2*depth < messages


def _place_helpers(groups, parents, nodes, owner_node, messages, rows, sizes):
    """Permute whole helper roles without changing peer order or tree depth."""
    if not groups or not nodes:
        return groups, parents
    slots = defaultdict(list)
    for peer, node in nodes.items():
        slots[node].append(peer)
    if len(slots) == 1:
        return groups, parents
    # Count both directions. Each child link also lands at its parent.
    moved = {h: sum(sizes[p] for p in peers) for h, peers in groups.items()}
    costs = {h: [2*(1+len(peers)), 4*moved[h]] for h, peers in groups.items()}
    for child, parent in parents.items():
        costs[parent][0] += 2
        costs[parent][1] += 4*moved[child]
    owner = messages - 2*(sum(map(len, groups.values()))-len(groups)+len(parents))

    def peak(mapping):
        loads = defaultdict(lambda: [0, 0])
        loads[owner_node] = [owner, rows]
        for h, target in mapping.items():
            load = loads[nodes[target]]
            load[0] += costs[h][0]
            load[1] += costs[h][1]
        return tuple(map(max, zip(*loads.values())))

    loads = {node: [0, 0] for node in slots}
    if owner_node in loads:
        loads[owner_node] = [owner, rows]
    mapping = {}
    for h in sorted(groups, key=costs.get, reverse=True):
        node = min(loads, key=loads.get)
        mapping[h] = slots[node].pop(0)
        loads[node][0] += costs[h][0]
        loads[node][1] += costs[h][1]
        if not slots[node]:
            del loads[node]
    before = peak({h: h for h in groups})
    after = peak(mapping)
    if before == after or any(a > b for a, b in zip(after, before)):
        return groups, parents
    return ({mapping[h]: peers for h, peers in groups.items()},
            {mapping[h]: mapping[p] for h, p in parents.items()})


def _relay_eligible(load, size):
    return _hot(load[8], load[0], size) and load[4] < size


class _RelayIOError(RuntimeError):
    """Completion of a relay message is unknown. Never retry or vote."""


def _relay_io(operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except Exception as exc:
        raise _RelayIOError(f'relay communication failed (tag {kwargs["tag"]})') from exc


def _configure_relay(c, routes, load, field, *, agree=None):
    """Production passes the session vote. Isolated planners have no communicator vote."""
    if not _relay_eligible(load, len(field)):
        return
    error = None
    try:
        setup = _prepare_relay(c, routes, load, field)
    except Exception as exc:
        if agree is None:
            raise
        error = f'cannot prepare relay: {exc}'
    if agree is not None:
        agree(error)
    if c.group.role == 'field':
        routes.idle_pool = ()
    try:
        if setup is not None:
            _exchange_relay(c, routes, load, setup)
    except _RelayIOError:
        # A peer may already be blocked in a matching send/receive.
        c._error_comm.Abort(1)
        raise
    except Exception as exc:
        if agree is None:
            raise
        error = f'cannot configure relay: {exc}'
    if agree is not None:
        agree(error)


def _prepare_relay(c, routes, load, field):
    """Resolve all participants and reserve reply slots before the first probe."""
    size = len(field)
    owners = load[16:] or (load[12],)
    if c.group.role != 'field':
        if not c.is_leader:
            return
        incoming = {peer for peer, _ in routes.currents}
        peers = [field[p] for p in owners if field[p] in incoming]
        return 'material', peers, [None] * len(peers)

    rank = c.solver_comm.rank
    first, length = routes.idle_span
    pool = routes.idle_pool
    if rank not in owners:
        stride = length // (len(owners)*_RELAY_MAX_HELPERS)
        if pool:
            if rank not in pool:
                return
            peak = owners[pool.index(rank) % len(owners)]
        elif stride:
            index, offset = divmod((rank-first) % size, stride)
            if offset or not 0 <= index < len(owners)*_RELAY_MAX_HELPERS:
                return
            peak = owners[index % len(owners)]
        else:
            peak = _candidate_owner(rank, owners, size)
        if peak is None:
            return
        probe = None
        if routes.relay_node is not None:
            probe = (not routes.currents, routes.relay_node)
        elif not stride and not pool:
            probe = not routes.currents
        return 'helper', field[peak], probe

    known = _idle_candidates(rank, owners, size, routes.idle_span, pool)
    if known is None:
        candidates = [field[k] for k in _relay_candidates(rank, owners, size)]
    else:
        candidates = [field[k] for k in known]
    probes = iter(candidates if routes.relay_node is not None or known is None else ())
    return 'owner', owners, field[rank], candidates, probes, known is None


def _exchange_relay(c, routes, load, setup):
    comm = c._error_comm
    if setup[0] == 'material':
        _, peers, replies = setup
        for i, peer in enumerate(peers):
            replies[i] = _relay_io(comm.recv, source=peer, tag=_RELAY_PEER)
        replacements = {p: h for p, h in zip(peers, replies) if h is not None}
        if replacements:
            def remap(edges):
                return tuple(sorted((replacements.get(p, p), rows) for p, rows in edges))
            routes.relay = _Relay(remap(routes.drives), remap(routes.currents))
        return

    if setup[0] == 'helper':
        _, owner, probe = setup
        if probe is not None:
            _relay_io(comm.send, probe, dest=owner, tag=_RELAY_PROBE)
        plan = _relay_io(comm.recv, source=owner, tag=_RELAY_PLAN)
        if plan:
            links = []
            if isinstance(plan, tuple):
                owner, plan, children = plan
            else:
                children = ()
            edges = []
            start = 0
            for entries, target in ((plan, edges), (children, links)):
                for peer, n in entries:
                    target.append((peer, np.arange(start, start+n, dtype=np.intp)))
                    start += n
            routes.relay = _Relay(tuple(edges), tuple(edges), tuple(links), owner=owner, count=start)
        return

    _, owners, owner, candidates, probes, explicit_probes = setup
    try:
        nodes, recovered = {}, {}
        if routes.relay_node is not None:
            for peer in probes:
                free, node = _relay_io(comm.recv, source=peer, tag=_RELAY_PROBE)
                if free:
                    status = _node_status(routes.busy_nodes, node)
                    if status == 0:
                        nodes[peer] = node
                    elif status == 1:
                        recovered[peer] = node
            idle = list(nodes)
        elif explicit_probes:
            idle = [p for p in probes if _relay_io(comm.recv, source=p, tag=_RELAY_PROBE)]
        else:
            idle = candidates
        plans, assigned, relay = _plan_relay(routes, load, owners, owner,
                                              candidates, idle, nodes, recovered)
        if relay is not None:
            # Validate the owner layout before any peer receives an assignment.
            routes.relay = relay
    except _RelayIOError:
        raise
    except Exception:
        # Finish outstanding rendezvous before joining configure's error vote.
        for peer in probes:
            _relay_io(comm.recv, source=peer, tag=_RELAY_PROBE)
        for peer in candidates:
            _relay_io(comm.send, None, dest=peer, tag=_RELAY_PLAN)
        for peer, _ in routes.currents:
            _relay_io(comm.send, None, dest=peer, tag=_RELAY_PEER)
        raise

    # Do not retry a partially sent notification sequence on MPI errors.
    for peer, plan in plans:
        _relay_io(comm.send, plan, dest=peer, tag=_RELAY_PLAN)
    for peer, _ in routes.currents:
        _relay_io(comm.send, assigned.get(peer), dest=peer, tag=_RELAY_PEER)


def _plan_relay(routes, load, owners, owner, candidates, idle, nodes, recovered):
    """Build every reply locally before publishing the first one."""
    currents = dict(routes.currents)
    sizes = [(p, len(rows)) for p, rows in routes.drives
             if np.array_equal(rows, currents[p])]
    budget = routes.relay_budget
    if budget is None:
        budget = load[1]//_RELAY_VOLUME_DIVISOR//len(owners)
    single = len(owners) == 1
    if single:
        budget = load[1]//_RELAY_VOLUME_DIVISOR
    groups, parents = _relay_assignment(sizes, idle, len(routes.drives)+len(currents),
                                        budget, len(currents))
    if groups and nodes:
        groups, parents = _place_helpers(
            groups, parents, nodes, routes.relay_node, len(routes.drives)+len(currents),
            sum(len(r) for _, r in routes.drives)+sum(map(len, currents.values())), dict(sizes))
        if not _relay_saves_latency(groups, parents, nodes, routes.relay_node,
                                    len(routes.drives)+len(currents)):
            # Complete the existing handshake even for a rejected plan.
            groups, parents = {}, {}
    groups, parents = _spread_recovered(groups, parents, nodes, recovered)
    children = defaultdict(list)
    for child, parent in parents.items():
        children[parent].append(child)
    assigned = {p: h for h, peers in groups.items() for p in peers}
    plans = []
    for h in candidates:
        plan = [(p, len(currents[p])) for p in groups.get(h, ())]
        if parents and h in groups:
            links = [(child, sum(len(currents[p]) for p in groups[child]))
                     for child in children[h]]
            plan = (parents.get(h, owner), plan, links)
        plans.append((h, plan))
    relay = None
    if assigned:
        # Match helper buffer order: direct peers then contiguous child slices.
        def link_rows(h, peers):
            rows = [currents[p] for p in peers]
            for child in children.get(h, ()):
                rows.extend(currents[p] for p in groups[child])
            return np.concatenate(rows)
        links = tuple((h, link_rows(h, peers)) for h, peers in groups.items() if h not in parents)
        def direct(edges):
            return tuple((p, rows) for p, rows in edges if p not in assigned)
        relay = _Relay(direct(routes.drives), direct(routes.currents), links)
    return plans, assigned, relay


def _exchange_notices(comm, peers, notice):
    """Drain malformed blocks, but abort if a matching transfer cannot finish."""
    error = None
    try:
        for peer, rows in peers:
            for start in range(0, len(rows), _NOTICE_ROWS):
                if notice is None:
                    comm.send(rows[start:start + _NOTICE_ROWS], dest=peer, tag=27131)
                    continue
                block = comm.recv(source=peer, tag=27131)
                if not isinstance(block, list) or len(block) != min(_NOTICE_ROWS, len(rows) - start):
                    error = 'invalid material ownership notice length'
                    continue
                for offset, ranks in enumerate(block, start):
                    notice[rows[offset]] = ranks
    except Exception:
        comm.Abort(1)
        raise
    return error


def configure(response):
    """Set up sparse routes without gathering or scattering a global edge table."""
    c = response.context
    field = c.group.role == 'field'
    field_group = _plan_groups(c.plan)[c.field_group]
    compact = getattr(response, 'execution_mode', 'checked') == 'performance' and len(_rank_ids(field_group)) > 1
    local = error = None
    rows = getattr(response, '_field_local_rows', None) if field else None
    if field:
        comm = c.solver_comm
        shape = (None if rows is None else len(response._A), getattr(response, '_field_ports', None) is not None)
        reference = comm.bcast(shape, root=0)
        if field_any(comm, shape != reference):
            error = 'field ownership maps differ'
        elif rows is not None:
            try:
                layout = getattr(response, '_field_ports', None)
                if layout is None:
                    layout = partition_ports(c.solver_comm, rows, len(response._A))
                local, notices = _field_routes(response, layout, compact)
                del layout  # Keep any session-owned directory intact until commit.
            except Exception as exc:
                error = f'cannot configure direct response: {exc}'
    response.agree(error)
    load = _route_load(comm, local, relay=compact) if field and rows is not None else None
    declaration = c.leaders.bcast(load, root=c.field_group) if c.is_leader else None
    load = c.solver_comm.bcast(declaration, root=0)
    enabled = load is not None
    if enabled:
        try:
            if field:
                groups = _plan_groups(c.plan)
                peers = [(_rank_ids(groups[gid])[0], notices[gid]) for gid in sorted(notices)]
            elif c.is_leader:
                ranks = _rank_ids(field_group)
                notice = [None] * len(response._local_rows)
                positions = defaultdict(list)
                for i, row in enumerate(response._local_rows):
                    positions[int(row) % len(ranks)].append(i)
                peers = [(ranks[k], positions[k]) for k in sorted(positions)]
        except Exception as exc:
            error = f'cannot prepare ownership notices: {type(exc).__name__}: {exc}'
        response.agree(error)
        if field or c.is_leader:
            error = _exchange_notices(c._error_comm, peers, None if field else notice)
            del peers
        if not field and c.is_leader:
            del positions
            try:
                local = _material_routes(c.group, notice, ranks)
            except Exception as exc:
                error = error or f'cannot configure direct response: {exc}'
        response.agree(error)
    if enabled and compact:
        field_ranks = _rank_ids(field_group)
        _configure_relay(c, local, load, field_ranks, agree=response.agree)

    # Finish collective negotiation before any fallible local preparation.
    fuse_history = field and enabled and not compact and not field_any(
        c.solver_comm, response._response_phase is not None)
    owned = route_load = None
    if enabled:
        try:
            route_load = load[:16]
            if compact and field:
                local.tune_windows()
                owned = np.array(rows, dtype=np.intp)
                owned.setflags(write=False)
                local_A = response._A[owned]
            elif compact and c.is_leader and callable(getattr(c._error_comm, 'Isend', None)):
                local.plan_current_prefix()
        except Exception as exc:
            error = f'cannot finalize direct response: {type(exc).__name__}: {exc}'
        response.agree(error)

    # Only publish prepared references after all ranks accepted the layout.
    if field and rows is not None:
        response._field_ports = None
    if owned is not None:
        response._A = local_A
    response._owned_rows = owned
    response._route_load = route_load
    response._direct_routes = local
    response._drive_pattern = (0, ())
    response._fuse_history = fuse_history
    response._direct_enabled = enabled


def _field_status(c, routes, origin):
    """Smallest nonzero reporter, including field ranks with no incident edges."""
    if c.solver_comm.size == 1:
        return origin
    from mpi4py import MPI
    sentinel = np.iinfo(np.int64).max
    word, result = routes._word, routes._minimum
    word[0] = origin or sentinel
    c.solver_comm.Allreduce(word, result, op=MPI.MIN)
    return 0 if result[0] == sentinel else int(result[0])


def _control(c, routes, origin, *, admission):
    """One readiness word and one commit reply per material group per step."""
    field = c.group.role == 'field'
    word = routes._word
    word[0] = origin
    tag = 27106 if admission else 27107
    for peer in routes.control:
        if field != admission:
            c._error_comm.Send(word, dest=peer, tag=tag)
        else:
            c._error_comm.Recv(word, source=peer, tag=tag)
            code = int(word[0])
            if code and (not origin or code < origin):
                origin = code
    return origin


def _pack_rows(values, rows, out, row_count):
    if values.shape != (row_count, 3):
        raise InputError('direct response shape differs from validated layout')
    np.take(values, rows, axis=0, out=out, mode='clip')


def _transfer(comm, routes, edges, values, sending, tag, origin):
    # Drain every edge even on rejection. Failed sends carry zeros, never
    # uninitialized data or a reference to a missing field array.
    for peer, rows in edges:
        block = routes._block[:1 + 3 * len(rows)]
        if sending:
            block[0] = origin
            if origin:
                block[1:].fill(0)
            else:
                _pack_rows(values, rows, block[1:].reshape(-1, 3), routes.row_count)
            comm.Send(block, dest=peer, tag=tag)
        else:
            comm.Recv(block, source=peer, tag=tag)
            code = int(block[0])
            if code and (not origin or code < origin):
                origin = code
            if not origin:
                values[rows] = block[1:].reshape(-1, 3)
    return origin


def distribute(c, routes, values, origin, *, local=None):
    # Standalone callers may omit storage. Rejected ranks only drain status.
    if local is None and not origin:
        local = np.empty((len(_point_ids(c.group)), 3))
    field = c.group.role == 'field'
    if field or c.is_leader:
        origin = _control(c, routes, origin, admission=True)
    if field:
        origin = _field_status(c, routes, origin)
        _transfer(c._error_comm, routes, routes.drives, values, True, 27103, origin)
        return origin, local
    if c.is_leader:
        origin = _transfer(c._error_comm, routes, routes.drives, local, False, 27103, origin)
    if c.solver_comm.size > 1:
        origin = c.solver_comm.bcast(origin, root=0)
        if not origin:
            c.solver_comm.Bcast(local, root=0)
    return origin, local


def collect(c, routes, currents, shape, origin, *, fuse_history=False, result=None):
    field = c.group.role == 'field'
    if field and result is None:
        result = np.zeros(shape)
    if field or c.is_leader:
        origin = _transfer(c._error_comm, routes, routes.currents, result if field else currents,
                           not field, 27104, origin)
        if field and fuse_history:
            # Each material group has a point. Its primary J consumer is
            # either the field leader or a sender of history to that leader.
            # Drain all candidate rows before publishing the common decision.
            origin = _transfer(c._error_comm, routes, routes.history, result,
                               not c.is_leader, 27105, origin)
            if c.solver_comm.size > 1:
                decision = routes._word
                decision[0] = origin
                c.solver_comm.Bcast(decision, root=0)
                origin = int(decision[0])
        elif field:
            origin = _field_status(c, routes, origin)
        origin = _control(c, routes, origin, admission=False)
    if not field and c.solver_comm.size > 1:
        origin = c.solver_comm.bcast(origin, root=0)
    if field and not fuse_history and not origin:
        # The public field-leader history includes even nonlocal rows.
        for peer, rows in routes.history:
            block = routes._block[:3 * len(rows)].reshape(-1, 3)
            if c.is_leader:
                c._error_comm.Recv(block, source=peer, tag=27105)
                result[rows] = block
            else:
                _pack_rows(result, rows, block, routes.row_count)
                c._error_comm.Send(block, dest=peer, tag=27105)
    return origin, None if origin else result


def _relay_pack(block):
    """Use the MPI.DOUBLE count as the discriminator. Never expand a packet."""
    if len(block) < 2:
        return block
    bits = block.view(np.uint64)
    changes = np.flatnonzero(np.any(bits[1:] != bits[:-1], axis=1)) + 1
    if not len(changes):
        return block[:1]
    runs = len(changes) + 1
    if 4*runs >= block.size:
        return block
    # Each run has an exclusive end row and its original three doubles.
    packed = np.empty((runs, 4), dtype=np.float64)
    packed[:-1, 0] = changes
    packed[-1, 0] = len(block)
    packed[0, 1:] = block[0]
    packed[1:, 1:] = block[changes]
    return packed


def _relay_unpack(block, status):
    from mpi4py import MPI
    count = status.Get_count(MPI.DOUBLE)
    if count == block.size:
        return block
    if count == 3:
        block[1:] = block[0]
        return block
    if not (8 <= count < block.size and count % 4 == 0):
        raise RuntimeError('invalid A/J relay length')
    runs = block.ravel()[:count].reshape(-1, 4)
    ends = runs[:, 0]
    if (ends[-1] != len(block) or ends[0] < 1 or not np.all(ends[1:] > ends[:-1])
            or not np.all(ends == np.floor(ends))):
        raise RuntimeError('invalid A/J relay run boundaries')
    block[:] = np.repeat(runs[:, 1:], np.diff(ends.astype(np.intp), prepend=0), axis=0)
    return block


def _payload_window(count, rows):
    """Expand only for bounded float64 triples, before optional packing."""
    if 24 * rows > 256 * 1024:
        return _SEND_WINDOW
    return max(_SEND_WINDOW, min(count, 64))


def _payload(comm, edges, values, sending, tag, *, overlap=(), window=None, posted=()):
    """Share a bounded request window between direct and relay transfers.

    First send drives to helpers or receive direct currents. An early direct
    send or helper reply can depend on those operations, so never let the
    second stream fill the window while the first still has work.
    """
    if window is None:
        window = _SEND_WINDOW
    post = getattr(comm, 'Isend' if sending else 'Irecv', None)
    if overlap:
        other_tag = 27103 if sending else _RELAY_J
        if not edges or post is None or window < 2:
            if edges:
                _payload(comm, edges, values, sending, tag, window=window)
            _payload(comm, overlap, values, sending, other_tag, window=window)
            return
    pack = sending and tag == _RELAY_A
    unpack = not sending and (tag == _RELAY_J or bool(overlap))
    if unpack:
        from mpi4py import MPI
    if not overlap and (len(edges) <= 1 or post is None):
        for peer, rows in edges:
            if sending:
                block = values[rows]
                comm.Send(_relay_pack(block) if pack else block, dest=peer, tag=tag)
            elif isinstance(rows, slice):
                comm.Recv(values[rows], source=peer, tag=tag)
            else:
                block = np.empty((len(rows), 3))
                if unpack:
                    status = MPI.Status()
                    comm.Recv(block, source=peer, tag=tag, status=status)
                    _relay_unpack(block, status)
                else:
                    comm.Recv(block, source=peer, tag=tag)
                values[rows] = block
        return

    # Keep buffers aligned with requests until completion. Receive rows are
    # disjoint by construction, so any completed edge can free a slot.
    requests = [request for request, _, _ in posted]
    buffers = [(block, rows, tag) for _, block, rows in posted]
    if posted:
        edges = edges[len(posted):]
        # The window now owns all requests and buffers. Release the extra
        # references so each completion frees storage before the next post.
        posted.clear()

    status_pool = [MPI.Status() for _ in range(min(len(edges)+len(overlap), window))] if unpack else None

    ordered_singles = 0

    def finish(*, refill):
        nonlocal ordered_singles
        kind = type(requests[0])
        statuses = status_pool[:len(requests)] if unpack else None
        waitsome = getattr(kind, 'Waitsome', None)
        waitall = getattr(kind, 'Waitall', None)
        if not refill and waitall is not None:
            # Drain the final batch or the one selected at the tail boundary.
            if unpack:
                waitall(requests, statuses)
            else:
                waitall(requests)
            indices = range(len(requests))
        elif refill and waitsome is not None:
            # Do not wait for a slow peer before refilling available slots.
            indices = waitsome(requests, statuses) if unpack else waitsome(requests)
            if (not indices or len(set(indices)) != len(indices)
                    or any(not 0 <= i < len(requests) for i in indices)):
                raise RuntimeError('invalid completed A/J request indices')
        elif refill and hasattr(kind, 'Waitany'):
            index = kind.Waitany(requests, statuses[0]) if unpack else kind.Waitany(requests)
            if not 0 <= index < len(requests):
                raise RuntimeError('no active A/J request in a full transfer window')
            indices = (index,)
        else:
            # A communicator with only Wait cannot choose a ready request.
            index = 0
            if overlap:
                index = next((i for i, buf in enumerate(buffers) if buf[2] == tag), 0)
            if unpack:
                requests[index].Wait(statuses[0])
            else:
                requests[index].Wait()
            indices = (index,)
        if overlap and refill:
            ordered_singles = ordered_singles + 1 if len(indices) == 1 and indices[0] == 0 else 0
        if unpack:
            # Waitsome statuses follow completion order, not request indices.
            for index, status in zip(indices, statuses):
                block, _, wire_tag = buffers[index]
                if wire_tag == _RELAY_J:
                    _relay_unpack(block, status)
                elif status.Get_count(MPI.DOUBLE) != block.size:
                    raise RuntimeError('invalid direct current length')
        # MPI may return indices in any order, relative to the original list.
        for index in sorted(indices, reverse=True):
            requests.pop(index)
            block, rows, _ = buffers.pop(index)
            if not sending and not isinstance(rows, slice):
                values[rows] = block

    def submit(batch, wire_tag):
        for peer, rows in batch:
            if len(requests) == window:
                finish(refill=True)
            if sending:
                block = values[rows]
                if wire_tag == _RELAY_A:
                    block = _relay_pack(block)
                request = post(block, dest=peer, tag=wire_tag)
            else:
                block = values[rows] if isinstance(rows, slice) else np.empty((len(rows), 3))
                request = post(block, source=peer, tag=wire_tag)
            requests.append(request)
            buffers.append((block, rows, wire_tag))

    if overlap:
        from itertools import islice
        primary, secondary = iter(edges), iter(overlap)
        submit(islice(primary, 1), tag)
        submit(islice(secondary, window//2), other_tag)
        submit(primary, tag)
        # All dependency-critical transfers have been posted. Only batch
        # before a full final window, after a whole window of FIFO completions.
        # A straggler bypassed by Waitsome resets the streak.
        before_tail = len(overlap) - window//2 - window
        if before_tail >= 0:
            submit(islice(secondary, before_tail), other_tag)
            if (len(requests) == window and ordered_singles >= window
                    and hasattr(type(requests[0]), 'Waitall')):
                finish(refill=False)
        submit(secondary, other_tag)
    else:
        submit(edges, tag)
    while requests:
        finish(refill=False)


class _MaterialTree:
    """Two levels of collectives rooted at solver rank zero, in solver rank order."""

    @classmethod
    def create(cls, comm):
        if not callable(getattr(comm, 'Split_type', None)) or not callable(getattr(comm, 'Split', None)) or comm.size < 3:
            return None
        from mpi4py import MPI
        local = comm.Split_type(MPI.COMM_TYPE_SHARED, key=comm.rank)
        if local.size == comm.size:
            local.Free()
            return None
        try:
            peers = comm.Split(0 if local.rank == 0 else MPI.UNDEFINED, key=comm.rank)
        except BaseException:
            local.Free()
            raise
        if local.rank == 0 and peers.size == comm.size:  # All nodes are singletons.
            peers.Free()
            local.Free()
            return None
        tree = cls()
        tree.rank, tree.size = comm.rank, comm.size
        tree.local = local
        tree.peers = peers if local.rank == 0 else None
        return tree

    def Bcast(self, buf, root):
        if root != 0:
            raise ValueError('material tree requires solver root zero')
        if self.peers is not None:
            self.peers.Bcast(buf, root=0)
        if self.local.size > 1:
            self.local.Bcast(buf, root=0)

    @staticmethod
    def validate(block, points, indices, stage):
        for start in range(0, len(block), 16384):
            finite = np.isfinite(block[start:start+16384])
            if not finite.all():
                point = points[indices[start + int(finite.argmin()) // 3]]
                raise InputError(f'point={point} nonfinite {stage}')

    def sum_current(self, block, points, indices):
        from mpi4py import MPI
        if self.local.size > 1:
            self.local.Reduce(MPI.IN_PLACE if self.local.rank == 0 else block,
                              block if self.local.rank == 0 else None, op=MPI.SUM, root=0)
        if self.peers is not None:
            if self.local.size > 1:
                self.validate(block, points, indices, 'node-local reduced current')
            self.peers.Reduce(MPI.IN_PLACE if self.rank == 0 else block,
                              block if self.rank == 0 else None, op=MPI.SUM, root=0)
        return block if self.rank == 0 else None

    def close(self):
        try:
            if self.peers is not None:
                self.peers.Free()
        finally:
            self.local.Free()


def send_drives(c, routes, values, local, *, session=None):
    field = c.group.role == 'field'
    if field or c.is_leader:
        relay = getattr(routes, "relay", None)
        window = getattr(routes, 'drive_window', None)
        if relay is not None:
            if relay.owner >= 0:
                values = np.empty((relay.count, 3))
                from mpi4py import MPI
                status = MPI.Status()
                c._error_comm.Recv(values, source=relay.owner, tag=_RELAY_A, status=status)
                _relay_unpack(values, status)
            if relay.links:
                _payload(c._error_comm, relay.links, values, True, _RELAY_A,
                         overlap=relay.drives, window=window)
                return
            routes = relay
        data = values if field else local
        edges = routes.drives
        if relay is None and isinstance(routes, Routes) and data.flags.c_contiguous:
            edges = routes._drive_payload
        _payload(c._error_comm, edges, data, field, 27103, window=window)
    if not field and c.solver_comm.size > 1:
        comm = getattr(session, '_material_tree', None) or c.solver_comm
        if session is None or not 2 <= len(local) <= _VECTOR_ROWS:
            _share_drives(comm, local)
        else:
            session._drive_pattern = _adaptive_drives(
                comm, local, getattr(session, '_drive_pattern', (0, ())))


def _same_drives(local):
    # Include the sign of zero. Bound the comparison scratch for large groups.
    bits = local.view(np.uint64)
    if not np.array_equal(bits[-1], bits[0]):
        return False
    return all(np.all(bits[start:start+4096] == bits[0])
               for start in range(1, len(bits)-1, 4096))


# All field drives are finite before direct transport. Reserve an integer
# word that no finite binary64 component can have, without doing FP arithmetic.
_UNIFORM_DRIVE = np.uint64(0xffffffffffffffff)


def _adaptive_drives(comm, local, pattern):
    """Predict only the transfer size, never the contents of a drive."""
    streak, runs = pattern
    # Remember up to three completed runs, newest first. For A,B,A
    # anticipate B. Otherwise use the length of the most recent run.
    expected = runs[0] if runs else 0
    if len(runs) == 3 and runs[0] == runs[2]:
        expected = runs[1]
    if streak < 2 or streak == expected:
        _share_drives(comm, local)
        if _same_drives(local):
            return streak+1, runs
        return 0, ((streak,) + runs[:2] if streak else runs)

    # Send the first four component bit patterns on a transition. For a
    # uniform block replace the redundant fourth word with the marker.
    bits = local.view(np.uint64).reshape(-1)
    packet = np.empty(4, dtype=np.uint64)
    if comm.rank == 0:
        packet[:] = bits[:4]
        if packet[3] == _UNIFORM_DRIVE:
            raise InputError('nonfinite material drive component')
        if _same_drives(local):
            packet[3] = _UNIFORM_DRIVE
    comm.Bcast(packet, root=0)
    if packet[3] == _UNIFORM_DRIVE:
        bits.reshape(-1, 3)[:] = packet[:3]
        return streak+1, runs
    bits[:4] = packet
    comm.Bcast(bits[4:], root=0)
    return 0, (streak,) + runs[:2]


def _share_drives(comm, local):
    """Broadcast the contiguous A array once, except beyond the MPI count limit."""
    if comm.size > 1:
        for start in range(0, len(local), _VECTOR_ROWS):
            comm.Bcast(local[start:start + _VECTOR_ROWS], root=0)


def receive_currents(c, routes, currents, shape, *, posted=(), result=None):
    field = c.group.role == 'field'
    if field and result is None:
        result = np.zeros(shape)
    if field or c.is_leader:
        relay = getattr(routes, "relay", None)
        window = getattr(routes, 'current_window', None)
        if relay is not None and relay.owner >= 0:
            buffer = np.empty((relay.count, 3))
            _payload(c._error_comm, relay.currents, buffer, False, 27104, overlap=relay.links, window=window)
            c._error_comm.Send(_relay_pack(buffer), dest=relay.owner, tag=_RELAY_J)
        else:
            edges = routes.currents if relay is None else relay.currents
            if relay is not None and relay.links:
                _payload(c._error_comm, edges, result, False, 27104, overlap=relay.links, window=window)
            else:
                data = result if field else currents
                if relay is None and isinstance(routes, Routes) and data.flags.c_contiguous:
                    edges = routes._current_payload
                _payload(c._error_comm, edges, data, not field, 27104, window=window, posted=posted)
    return result


# Only explicit output/checkpoint operations materialize a global history.
_FRAME_ARRAYS = ('A_over_c', 'A_electronic_over_c', 'A_field_integral_over_c',
                 'E_at_points', 'J_previous', 'J_charge')


def local_frame(response, frame):
    rows = getattr(response, '_owned_rows', None)
    if rows is None:
        return frame
    return {key: np.asarray(value)[rows] if key in _FRAME_ARRAYS else value
            for key, value in frame.items()}


def assemble(response, arrays, *, replicate=False):
    """Field collective. Each point's A sender supplies the single output copy."""
    rows = getattr(response, '_owned_rows', None)
    if rows is None:
        return arrays
    c = response.context
    primary = np.zeros(len(rows), dtype=bool)
    for _, indices in response._direct_routes.drives:
        primary[indices] = True
    part = rows[primary], {name: value[..., primary, :] for name, value in arrays.items()}
    pieces = (c.solver_comm.allgather(part) if replicate else c.solver_comm.gather(part, root=0))
    if pieces is None:
        return None
    result = {name: np.empty((*value.shape[:-2], len(c.plan.point_ids), 3), dtype=value.dtype)
              for name, value in arrays.items()}
    for indices, block in pieces:
        for name, value in block.items():
            result[name][..., indices, :] = value
    return result


def gather_history(response, frames):
    """Collect matching sequences on the field leader only, outside time stepping."""
    rows = getattr(response, '_owned_rows', None)
    if rows is None:
        return frames
    # Never let an empty owner skip a gather that its peers will enter.
    try:
        length = len(frames) if frames is not None else None
        keys = tuple(key for key in _FRAME_ARRAYS if length and key in frames[0])
        valid = all(tuple(k for k in _FRAME_ARRAYS if k in frame) == keys and
                    all(np.shape(frame[key]) == (len(rows), 3) for key in keys)
                    for frame in frames or ())
    except Exception:
        # Malformed local frames must still participate in the admission vote.
        length, keys, valid = None, (), False
    comm = response.context.solver_comm
    if hasattr(comm, 'Allreduce') and comm.size > 1:
        from mpi4py import MPI
        # MAX of x and its bitwise complement gives both extrema without
        # negating INT64_MIN. Reserve -1 for absent frames and -2 for bad shapes.
        count = -2 if not valid else (-1 if length is None else length)
        mask = sum(1 << i for i, key in enumerate(_FRAME_ARRAYS) if key in keys)
        local = np.array([count, ~count, mask, ~mask], dtype=np.int64)
        limits = np.empty_like(local)
        comm.Allreduce(local, limits, op=MPI.MAX)
        agreed = (limits[0] >= -1 and limits[0] == ~limits[1]
                  and limits[2] == ~limits[3])
    elif not hasattr(comm, 'Allreduce'):
        spec = (length, keys, valid)
        agreed = all(other == spec for other in comm.allgather(spec))
    else:
        agreed = True
    if not valid or not agreed:
        raise InputError('field output frame counts, columns or owner shapes differ')
    if not frames:
        return frames
    arrays = assemble(response, {key: np.stack([frame[key] for frame in frames]) for key in keys})
    if arrays is None:
        return None
    return [dict(frame, **{key: value[i] for key, value in arrays.items()})
            for i, frame in enumerate(frames)]


def _history_layout_digest(response):
    """Catch in-place changes as well as replacement of a route or row array."""
    import hashlib

    digest = hashlib.sha256()

    def add(array):
        if array is None or array.ndim != 1 or array.dtype.kind not in 'iu':
            raise InputError('distributed history requires integer owner-local rows')
        digest.update(f'{array.dtype.str}:{len(array)}:'.encode())
        digest.update(np.ascontiguousarray(array).view(np.uint8))

    add(response._owned_rows)
    for peer, offsets in response._direct_routes.drives:
        digest.update(f'{peer}:'.encode())
        add(offsets)
    return digest.digest()


@dataclass(frozen=True)
class _HistoryCoverage:
    comm: object
    plan: object
    points: tuple
    digest: bytes
    generation: str
    primary: np.ndarray
    max_rows: int
    candidate: int
    other_rows: int
    peaks: tuple
    remaining: int
    output_root: str


def _history_primary(response, count):
    rows = response._owned_rows
    if rows is None:
        raise InputError('distributed history requires owner-local frames')
    if (rows.ndim != 1 or rows.dtype.kind not in 'iu' or np.any(rows < 0)
            or np.any(rows >= count) or len(np.unique(rows)) != len(rows)):
        raise InputError('invalid or duplicate local history row')
    primary = np.zeros(len(rows), dtype=bool)
    for _, offsets in response._direct_routes.drives:
        if (offsets.ndim != 1 or offsets.dtype.kind not in 'iu' or np.any(offsets < 0)
                or np.any(offsets >= len(rows)) or len(np.unique(offsets)) != len(offsets)
                or primary[offsets].any()):
            raise InputError('out of range or duplicate history source')
        primary[offsets] = True
    return np.flatnonzero(primary)


_HISTORY_BLOCK_ROWS = 4096
_HISTORY_MIN_RANKS = 8
_HISTORY_MAX_GROUP = 128
_HISTORY_TARGET_BYTES = 64 * 1024 * 1024
_HISTORY_PACKET = 256 * 1024
_HISTORY_TAG = 27141
_HISTORY_PART_BYTES = 16 * 1024 * 1024


def _history_group_size(size, max_rows, frames, columns, id_width):
    """Conservative payload estimate; one rank's history is never split."""
    if size < _HISTORY_MIN_RANKS or not max_rows:
        return 1
    # Three float64 components per sample, int64 row and Unicode point ID.
    # Allow 512 bytes per NPY member for the NPY and ZIP headers.
    per_rank = max_rows * (24 * frames * columns + 8 + 4 * id_width) + 512 * (columns + 2)
    return min(size, _HISTORY_MAX_GROUP, max(1, _HISTORY_TARGET_BYTES // per_rank))


def _history_widths(size, peak, other, frames, columns, digits):
    width = _history_group_size(size, peak, frames, columns, digits)
    # Splitting around the peak can add two partial groups. Require a
    # substantial gain in capacity before changing the file layout.
    wider = _history_group_size(size, other, frames, columns, digits)
    return width, wider if wider >= 2 * width and size >= 4 * width else width


_HISTORY_MODULI = (16, 17, 13)


def _history_vote_format(size, points):
    # All participants choose from common bounds. A packed slot's maximum
    # possible value is (size-1)*(points+1)+points.
    if int(size)*(int(points)+1) <= 2**31:
        return _HISTORY_MODULI, 2, np.int32
    if max(size, points) < 2**31:
        return _HISTORY_MODULI[:2], 3, np.int32
    return _HISTORY_MODULI[:1], 3, np.int64


def _history_vote(rank, size, points, rows, candidate):
    moduli, width, dtype = _history_vote_format(size, points)
    vote = np.zeros(3+width*sum(m+1 for m in moduli), dtype=dtype)
    vote[:2] = rows, 0 if rank == candidate else rows
    if rows*size > 2*points:
        start = 3
        for modulus in moduli:
            # Each layout reserves a slot for the known peak.
            index = 0 if rank == candidate else 1+rank % modulus
            slot = start+width*index
            if width == 2:
                # MAX keeps the largest rank and its exact row count.
                # A nonempty peak always has rows > 0, even at rank zero.
                vote[slot:slot+2] = rank*(points+1)+rows, size-rank
            else:
                vote[slot:slot+3] = rank+1, size-rank, rows
            start += width*(modulus+1)
    else:
        vote[2] = rows
    return vote


def _history_peaks(largest, size, points):
    # Accept only an entire collision-free layout. Combining partial
    # layouts could hide a third owner between two slot extrema.
    moduli, width, _ = _history_vote_format(size, points)
    start = 3
    for modulus in moduli:
        stop = start+width*(modulus+1)
        peaks = []
        for i in range(start, stop, width):
            last, reverse = map(int, largest[i:i+2])
            if not last:
                continue
            if width == 2:
                rank, rows = divmod(last, points+1)
            else:
                rank, rows = last-1, int(largest[i+2])
            if rank != size-reverse:
                break
            peaks.append((rank, rows))
        else:
            return tuple(sorted(peaks)), int(largest[2]) if peaks else 0
        start = stop
    return (), 0


def _history_layout(size, points, peak, candidate, other, peaks, remaining, frames, columns, digits):
    base, width = _history_widths(size, peak, other, frames, columns, digits)
    if len(peaks) > 1 and size >= 4*base*len(peaks):
        _, wider = _history_widths(size, peak, remaining, frames, columns, digits)
        if wider > width and remaining:
            split = {r: _history_parts(size, n, frames, columns) for r, n in peaks}
            # Even if every new group writes, require fewer files than
            # the old layout needs for the minimum possible active ranks.
            ordinary = points-sum(n for _, n in peaks)
            active = len(peaks)+(ordinary+remaining-1)//remaining
            upper = sum(split.values())
            first = 0
            for stop in (*split, size):
                upper += (stop-first+wider-1)//wider
                first = stop+1
            if upper < (active+width-1)//width:
                return wider, split
    if width != base:
        return width, {candidate: _history_parts(size, peak, frames, columns)}
    return width, {}


def _history_group_bounds(rank, size, width, isolated):
    from bisect import bisect_left
    if isinstance(isolated, int):
        isolated = () if isolated < 0 else (isolated,)
    index = bisect_left(isolated, rank)
    if index < len(isolated) and isolated[index] == rank:
        return rank, rank+1
    first = isolated[index-1]+1 if index else 0
    stop = isolated[index] if index < len(isolated) else size
    writer = rank - (rank - first) % width
    return writer, min(writer + width, stop)


def _history_records(rows, points, primary, frames, keys):
    """Yield member names and bounded C-order NPY fragments."""
    from io import BytesIO

    def header(shape, dtype):
        buf = BytesIO()
        np.lib.format.write_array_header_1_0(buf, {
            'descr': np.lib.format.dtype_to_descr(np.dtype(dtype)),
            'fortran_order': False, 'shape': shape,
        })
        return buf.getvalue()

    def blocks():
        for start in range(0, len(rows), _HISTORY_BLOCK_ROWS):
            yield slice(start, start + _HISTORY_BLOCK_ROWS)

    if not len(rows):
        return
    yield 'rows.npy'
    yield header(rows.shape, rows.dtype)
    for part in blocks():
        yield rows[part].tobytes()
    width = max(len(str(points[i])) for i in rows)
    dtype = np.dtype(f'U{width}')
    yield 'point_ids.npy'
    yield header(rows.shape, dtype)
    for part in blocks():
        yield np.asarray([str(points[i]) for i in rows[part]], dtype=dtype).tobytes()
    for key in keys:
        yield key + '.npy'
        yield header((len(frames), len(rows), 3), np.float64)
        for frame in frames:
            values = np.asarray(frame[key])
            for part in blocks():
                yield values[primary[part]].tobytes()


def _append_history(archive, prefix, records):
    member = None
    try:
        for record in records:
            if isinstance(record, str):
                if member is not None:
                    member.close()
                member = archive.open(prefix + record, 'w', force_zip64=True)
            else:
                member.write(record)
    finally:
        if member is not None:
            member.close()


def _write_history_shard(stream, rows, points, primary, frames, keys):
    from zipfile import ZipFile
    with ZipFile(stream, 'w') as archive:
        _append_history(archive, '', _history_records(rows, points, primary, frames, keys))


def _history_packets(records):
    # Limit both data bytes and Python objects per packet.
    packet = []
    size = 0
    for record in records:
        for start in range(0, len(record), _HISTORY_PACKET):
            part = record[start:start + _HISTORY_PACKET]
            if size + len(part) > _HISTORY_PACKET or len(packet) >= 256:
                yield packet
                packet = []
                size = 0
            packet.append(part)
            size += len(part)
    if packet:
        yield packet


def _send_history(comm, writer, records):
    try:
        for packet in _history_packets(records):
            comm.ssend(packet, dest=writer, tag=_HISTORY_TAG)
    finally:
        comm.ssend(None, dest=writer, tag=_HISTORY_TAG)


def _receive_history(comm, source):
    while True:
        packet = comm.recv(source=source, tag=_HISTORY_TAG)
        if packet is None:
            return
        yield from packet


def _write_history_group(comm, path, records, width, isolated=-1):
    from contextlib import ExitStack
    from itertools import chain
    from zipfile import ZipFile

    writer, stop = _history_group_bounds(comm.rank, comm.size, width, isolated)
    if comm.rank != writer:
        _send_history(comm, writer, records)
        return
    error = None
    archive = None
    with ExitStack() as stack:
        for rank in range(writer, stop):
            source = records if rank == writer else _receive_history(comm, rank)
            if error is None:
                try:
                    first = next(source, None)
                    if first is None:
                        continue
                    if archive is None:
                        archive = stack.enter_context(ZipFile(path / f'group-{writer}.npz', 'x'))
                    _append_history(archive, f'field-{rank}/', chain((first,), source))
                except Exception as exc:
                    error = exc
            # On local I/O failure complete all synchronous sends before agreement.
            if error is not None and rank != writer:
                for _ in source:
                    pass
    if error is not None:
        raise error


def _history_parts(size, peak, frames, columns):
    payload = peak * frames * columns * 24
    return min(8, size, peak, 1 + (payload - 1) // _HISTORY_PART_BYTES)


def _history_marker_reader(rank, size, width, isolated):
    # Only the publisher and actual writers need the marker after admission.
    writer, _ = _history_group_bounds(rank, size, width, isolated)
    return rank == 0 or rank == writer


def _check_history_marker(path, token):
    if (path / '.interval').read_text(encoding='ascii') != token:
        raise InputError('history directory is not shared')


def _write_peak_parts(path, owner, parts, rows, points, primary, frames, keys):
    """Stream the isolated owner's slices locally, one open archive at a time."""
    from zipfile import ZipFile

    for index in range(parts):
        span = slice(len(rows)*index//parts, len(rows)*(index+1)//parts)
        records = _history_records(rows[span], points, primary[span], frames, keys)
        with ZipFile(path / f'group-{owner}-part-{index}.npz', 'x') as archive:
            _append_history(archive, f'field-{owner}/', records)


def _history_refresh_vote(comm, error, refresh, signature, token):
    """Agree on metadata, coverage generation and publisher token in one MIN."""
    mismatch = 'history interval metadata or path differs'
    if comm.size == 1 or not hasattr(comm, 'Allreduce'):
        reference, token = comm.bcast((signature, token) if comm.rank == 0 else None, root=0)
        agree_field_status(comm, error or (mismatch if signature[:32] != reference[:32] else None))
        return field_any(comm, refresh or signature[32:] != reference[32:]), token

    from mpi4py import MPI
    # MIN(~x) == ~MAX(x) for signed words. Only rank zero contributes
    # non-sentinel values for the two words of the new interval UUID.
    vote = np.empty(15, dtype=np.int64)
    vote[0] = comm.rank if error else comm.size + int(not refresh)
    vote[1:7] = np.frombuffer(signature, dtype='>i8')
    vote[7:13] = ~vote[1:7]
    vote[13:] = np.iinfo(np.int64).max
    if comm.rank == 0 and not error:
        vote[13:] = np.frombuffer(bytes.fromhex(token), dtype='>i8')
    selected = np.empty_like(vote)
    comm.Allreduce(vote, selected, op=MPI.MIN)
    rank = int(selected[0])
    if rank < comm.size:
        reason = comm.bcast(error if rank == comm.rank else None, root=rank)
        raise InputError(f'field rank {rank}: {reason}')
    if not np.array_equal(selected[1:5], ~selected[7:11]):
        reference = comm.bcast(signature[:32] if comm.rank == 0 else None, root=0)
        agree_field_status(comm, mismatch if signature[:32] != reference else None)
    stale = not np.array_equal(selected[5:7], ~selected[11:13])
    return rank == comm.size or stale, selected[13:].astype('>i8').tobytes().hex()


def _history_root_status(comm, error, *, writer_vote=False, failed=None):
    """Broadcast zero on success, otherwise the diagnostic source plus one."""
    code = failed + 1 if failed is not None else int(bool(error))
    if comm.size > 1:
        if hasattr(comm, 'Bcast'):
            # Setup can fail only on rank zero. Publication can report any writer.
            status = np.array([code], dtype=np.int64 if writer_vote else np.uint8)
            comm.Bcast(status, root=0)
            code = int(status[0])
        else:
            code = comm.bcast(code, root=0)
    if code:
        rank = code - 1
        if comm.size > 1:
            error = comm.bcast(error if comm.rank == rank else None, root=rank)
        raise InputError(f'field rank {rank}: {error}')


def save_history_interval(response, directory, frames, points):
    """Publish a field-only interval after exact primary coverage and successful writes."""
    import hashlib
    import json
    import os
    from pathlib import Path
    import uuid

    context = response.context
    if context.group.role != 'field':
        raise InputError('history output requires field ranks')
    comm = context.solver_comm
    error = interval_token = None
    signature = bytes(48)
    local_refresh = True
    try:
        path = Path(directory).resolve()
        cached = getattr(response, '_interval_coverage', None)
        if points is None:
            points = cached.points if cached is not None and cached.plan is context.plan else context.plan.point_ids
        digest = _history_layout_digest(response)
        if (cached is None or cached.comm is not comm or cached.plan is not context.plan
                or cached.points is not points or cached.digest != digest
                or cached.output_root != str(path.parent)):
            cached = None
        generation = cached.generation if cached is not None else None
        if comm.rank == 0:
            interval_token = uuid.uuid4().hex
        if not frames:
            raise InputError('empty history interval')
        previous_time = None
        for frame in frames:
            time = frame.get('field_time')
            if isinstance(time, bool) or not isinstance(time, (int, float)) or not np.isfinite(time):
                raise InputError('history field_time must be a finite number')
            if previous_time is not None and time <= previous_time:
                raise InputError('history field_time must be strictly increasing')
            previous_time = time
        keys = [k for k in _FRAME_ARRAYS if k in frames[0]]
        if not keys:
            raise InputError('missing history arrays')
        metadata = []
        for frame in frames:
            if [k for k in _FRAME_ARRAYS if k in frame] != keys:
                raise InputError('inconsistent history columns')
            for key in keys:
                value = np.asarray(frame[key])
                if value.shape != (len(response._owned_rows), 3) or value.dtype != np.float64:
                    raise InputError('history requires float64 owner rows with three components')
            metadata.append({k: v for k, v in frame.items() if k not in keys})
        header = dict(schema='salmonpy.field-history/1', field_ranks=comm.size,
                      point_count=len(points), columns=keys, frames=metadata)
        encoded = json.dumps(header, sort_keys=True, allow_nan=False).encode()
        id_width = len(str(points[-1])) if len(points) else 1
        load = getattr(response, '_route_load', None)
        # The last block stores field-local winners, not world ranks.
        candidate = load[_LOAD_METRICS.index('drive_rows') - len(_LOAD_METRICS)] if load else -1
        spec = (str(path), int(candidate), id_width, _HISTORY_MIN_RANKS,
                _HISTORY_MAX_GROUP, _HISTORY_TARGET_BYTES, _HISTORY_PART_BYTES)
        fingerprint = hashlib.sha256(json.dumps(spec, allow_nan=False).encode())
        fingerprint.update(encoded)
        local_refresh = cached is None
        if local_refresh:
            if tuple(points) != context.plan.point_ids:
                raise InputError('history point order differs from transport plan')
        else:
            primary = cached.primary
            rows = response._owned_rows[primary]
        signature = fingerprint.digest() + (bytes(16) if local_refresh else uuid.UUID(hex=generation).bytes)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    refresh, interval_token = _history_refresh_vote(comm, error, local_refresh, signature, interval_token)
    if refresh:
        try:
            if not local_refresh and tuple(points) != context.plan.point_ids:
                raise InputError('history point order differs from transport plan')
            primary = _history_primary(response, len(points))
            primary.setflags(write=False)
            rows = response._owned_rows[primary]
            buckets = defaultdict(list)
            for row in rows:
                buckets[int(row) % comm.size].append(int(row))
            seen = bytearray(len(range(comm.rank, len(points), comm.size)))
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        agree_field_status(comm, error)
        for _, part in _exchange(comm, buckets, 27140):
            for row in part:
                slot = row // comm.size
                if seen[slot]:
                    error = 'duplicate history source'
                seen[slot] = 1
        if not all(seen):
            error = error or 'missing history source'
        agree_field_status(comm, error)
        max_rows = len(rows)
        other_rows = max_rows
        peaks, remaining = (), 0
        if comm.size >= _HISTORY_MIN_RANKS:
            from mpi4py import MPI
            counts = _history_vote(comm.rank, comm.size, len(points), max_rows, candidate)
            largest = np.empty_like(counts)
            comm.Allreduce(counts, largest, op=MPI.MAX)
            max_rows, other_rows = map(int, largest[:2])
            peaks, remaining = _history_peaks(largest, comm.size, len(points))
        cached = _HistoryCoverage(
            comm, context.plan, points if isinstance(points, tuple) else tuple(points),
            digest, interval_token, primary, max_rows, candidate, other_rows, peaks, remaining, str(path.parent))

    # Plan IDs are sorted nonnegative integers. Only the interval length and
    # columns can change the estimate while the coverage generation is valid.
    width, split = _history_layout(comm.size, len(points), cached.max_rows, cached.candidate,
                                   cached.other_rows, cached.peaks, cached.remaining,
                                   len(frames), len(keys), id_width)
    isolated = tuple(split)
    # A failed visibility check or write forces full validation on retry.
    response._interval_coverage = None
    if comm.rank == 0:
        try:
            if width > 1:
                header.update(schema='salmonpy.field-history/2', ranks_per_file=width)
                if len(split) > 1:
                    header.update(schema='salmonpy.field-history/5', isolated_groups=list(split.items()))
                elif split:
                    owner, parts = next(iter(split.items()))
                    header.update(schema='salmonpy.field-history/3', isolated_rank=owner)
                    if parts > 1:
                        header.update(schema='salmonpy.field-history/4', isolated_parts=parts)
                encoded = json.dumps(header, sort_keys=True, allow_nan=False).encode()
            path.mkdir()
            (path / '.interval').write_text(interval_token, encoding='ascii')
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
    _history_root_status(comm, error)
    try:
        if refresh or _history_marker_reader(comm.rank, comm.size, width, isolated):
            _check_history_marker(path, interval_token)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    agree_field_status(comm, error)
    try:
        if width > 1:
            parts = split.get(comm.rank, 1)
            if parts > 1:
                _write_peak_parts(path, comm.rank, parts, rows, points, primary, frames, keys)
            else:
                records = _history_records(rows, points, primary, frames, keys)
                _write_history_group(comm, path, records, width, isolated)
        elif len(rows):
            with (path / f'field-{comm.rank}.npz').open('xb') as stream:
                _write_history_shard(stream, rows, points, primary, frames, keys)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    # Only the publisher needs the write vote. Return its decision with
    # the publication status, fetching a writer's diagnostic only on failure.
    failed = None
    if comm.size > 1 and hasattr(comm, 'Reduce'):
        from mpi4py import MPI
        vote = np.array([comm.rank if error else comm.size], dtype=np.int64)
        result = np.empty_like(vote) if comm.rank == 0 else None
        comm.Reduce(vote, result, op=MPI.MIN, root=0)
        if comm.rank == 0 and result[0] < comm.size:
            failed = int(result[0])
    else:
        agree_field_status(comm, error)

    publication_error = None
    if comm.rank == 0 and failed is None:
        try:
            pending = path / '.manifest'
            with pending.open('xb') as stream:
                if stream.write(encoded) != len(encoded):
                    raise OSError('short history manifest write')
            os.link(pending, path / 'manifest.json')
        except Exception as exc:
            publication_error = f'{type(exc).__name__}: {exc}'
    _history_root_status(comm, publication_error or error, writer_vote=True, failed=failed)
    # Reuse the all-rank visibility check only after successful publication.
    response._interval_coverage = cached
