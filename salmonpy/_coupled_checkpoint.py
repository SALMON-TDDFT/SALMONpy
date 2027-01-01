"""Direct coupled persistence and explicit field repartition, without replay."""
from array import array
from ._point_timing import PointTiming, TimingManifest, timing_dict
from contextlib import ExitStack
from ._direct_response import local_material_rows
from ._hse_geometry import material_endpoint
from .distributed import _plan_groups, _rank_ids, _RegularGroups, _regular_location
from ._checkpoint_inventory import (RANK_WIDTH, rank_pack, write_rank_record, read_rank_record, DeclaredRecord, RecordStream,
                                    check_rank_pack, rank_indexes_present, reserve_record, reserve_records, _REFERENCE_LIMIT, check_records, check_local_records, read_record_range,
                                    BLOCK_PREFIX, RANGE_PREFIX, RANGE_WIDTH, FileIndex,
                                    inventory_summary, load_ranges, local_ranges, read_index,
                                    verify_extent, verify_inventory_summary)
import ctypes as c
import hashlib
import math
import os
import struct
import zlib
import json
from pathlib import Path
from dataclasses import dataclass, replace
from functools import partial
from salmonpy.checkpointing import CheckpointTarget, execute_checkpoint, _check_resume_step
from salmonpy.errors import RuntimeFailure, InputError
from salmonpy.config import _copy_json, _identifier
from salmonpy.point_runs import _identity
import numpy as np


def _digest_with_prefix(path, prefix_bytes):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        prefix = stream.read(prefix_bytes)
        h.update(prefix)
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest(), prefix


def digest(path):
    return _digest_with_prefix(path, 0)[0]


def _state_filename(response,point,rank):
    """Namespace every binary payload by point ID, including one-point groups."""
    prefix='electronic' if hasattr(response.states[point],'native') else 'worker'
    return f'{prefix}-{rank}-point-{point}.bin'


def _binary_points(response):
    return [point for point, state in response.states.items()
            if hasattr(state, 'native') or getattr(state, 'checkpoint_protocol', None) == 'salmonpy.direct-state/1']


def _pack_name(rank):
    return f'electronic-{rank}.zip'


def _group_file(leader):
    return f'electronic-{leader}.group'


def _group_electronic_enabled():
    return os.name == 'posix'


def _pipe_payload(emit, *, sink=None):
    """Keep the native call (including MPI) on the calling thread.

    Drain one variable-length member before taking any shared-file lock.
    On local setup failure still enter the producer with an invalid name,
    so peers can complete their existing collective error checks.
    """
    import io
    import threading
    stream = io.BytesIO() if sink is None else sink
    errors = []

    def drain():
        try:
            with os.fdopen(reader, 'rb', buffering=0 if sink is None else 65536) as src:
                while True:
                    block = src.read(1 << 20 if sink is None else 65536)
                    if not block:
                        break
                    # A memory failure must not strand the native writer.
                    if not errors:
                        try:
                            stream.write(block)
                        except MemoryError as exc:
                            errors.append(exc)
        except BaseException as exc:
            errors.append(exc)

    reader = writer = None
    try:
        reader, writer = os.pipe()
        path = f'@pipe:{writer}'.encode('ascii')
        task = threading.Thread(target=drain)
        task.start()
    except Exception:
        for fd in (reader, writer):
            if fd is not None:
                os.close(fd)
        emit(b'')
        raise
    try:
        emit(path)
    finally:
        os.close(writer)
        task.join()
    if errors:
        raise errors[0]
    if not stream.tell():
        raise ValueError('empty native checkpoint stream')
    return stream.getvalue() if sink is None else stream


_BATCH_BYTES = 8 << 20
_BATCH_MEMBERS = 32
_ZERO_TILE = bytes(64 << 10)


def _zero_extent(data, offset, size):
    """Cheap rejection for dense chunks, bounded comparison for zero runs."""
    tile = len(_ZERO_TILE)
    if size < tile or not bytes.startswith(data, _ZERO_TILE, offset):
        return False
    end = offset + size
    # Overlap the last tile for a partial tail. Never inspect another member.
    return all(bytes.startswith(data, _ZERO_TILE, min(pos, end-tile))
               for pos in range(offset+tile, end, tile))


class _PayloadPack:
    """One rank buffers a bounded batch. No lock crosses a producer callback."""

    def __init__(self):
        self.pending = {}
        self.pending_bytes = 0
        self.writer = None
        self.verification_stamp = None
        self.publication_digest = None
        self.originals = {}
        self.streamed = False
        self.original_bytes = 0

    def remember(self, rank, name, raw, checksum):
        if len(self.ranks) >= 3 and rank == self.ranks[0]:
            self.original_bytes += len(raw)
            if self.original_bytes <= _REFERENCE_LIMIT:
                self.originals[name.encode()] = (raw, checksum)
            else:
                self.originals.clear()

    def begin_verification(self, rank):
        if len(self.ranks) < 2:
            return
        self.publication_digest = None
        self.verification_stamp = _payload_stamp(_payload_stat(self.path))
        if rank != self.ranks[0]:
            first = self.ranks.index(rank)*len(self.points)
            keys = (self.member(p, rank).encode() for p in self.points)
            check_local_records(self.path, self.slots, rank, first, keys,
                                declared=isinstance(self, _FieldPack), paired=True)

    def _record_owners(self):
        return [(rank, self.member(p, rank).encode())
                for rank in self.ranks for p in self.points]

    def finish_verification(self):
        if self.verification_stamp is None:
            return
        changed = 'checkpoint group changed during distributed verification: ' + self.path.name
        if self.verification_stamp != _payload_stamp(_payload_stat(self.path)):
            raise ValueError(changed)
        if self.publication_digest is not None:
            # A peer may have checked its member before a same-tick overwrite.
            # After the publication rendezvous, validate every member and the
            # exact manifest digest from the same final pass on the publisher.
            current = check_records(self.path, self.slots, self._record_owners(),
                                    declared=isinstance(self, _FieldPack), streamed=self.streamed)
            if (current != self.publication_digest
                    or self.verification_stamp != _payload_stamp(_payload_stat(self.path))):
                raise ValueError(changed)

    def write_member(self, point, rank, payload):
        if point not in self.remaining:
            raise ValueError('duplicate checkpoint member')
        if self.writer is not None and self.writer != rank:
            raise ValueError('checkpoint writer changed')
        view = memoryview(payload).cast('B')
        if not view:
            raise ValueError('empty checkpoint member')
        if self.pending_bytes + len(view) > _BATCH_BYTES:
            self._flush()
        self.writer = rank
        index = self.ranks.index(rank)*len(self.points) + self.points[point]
        # A producer may reuse its scratch array on the next callback.
        self.pending[index] = (self.member(point, rank), payload if isinstance(payload, bytes) else bytes(view))
        self.pending_bytes += len(view)
        self.remaining.remove(point)
        if not self.remaining or self.pending_bytes >= _BATCH_BYTES or len(self.pending) >= _BATCH_MEMBERS:
            self._flush()

    def _flush(self):
        # Split irregular batches at gaps to avoid reserving another slot.
        while self.pending:
            first = min(self.pending)
            run = []
            while first + len(run) in self.pending:
                run.append(self.pending.pop(first + len(run)))
            lengths = tuple(len(data) for _, data in run)
            with reserve_records(self.path, first, self.slots, self.writer, lengths) as (fd, start, finish):
                digests = []
                for name, data in run:
                    digest = hashlib.sha256(name.encode())
                    view = memoryview(data)
                    for offset in range(0, len(view), 1 << 20):
                        chunk = view[offset:offset+(1 << 20)]
                        digest.update(chunk)
                        # reserve_records extends EOF under lock. These bytes
                        # already read as zero, even without sparse-file support.
                        # Keep both the producer digest and post-close checks.
                        if _zero_extent(data, offset, len(chunk)):
                            continue
                        if os.pwrite(fd, chunk, start+offset) != len(chunk):
                            raise OSError('short checkpoint group write: ' + name)
                    digests.append(digest.digest())
                    self.remember(self.writer, name, data, digests[-1])
                    start += len(view)
                finish(digests)
        self.pending_bytes = 0

    def consume(self, point, path, rank):
        self._flush()
        self.remaining.remove(point)
        before = _payload_stamp(_payload_stat(path))
        size = before[2]
        if not size:
            raise ValueError('empty checkpoint payload: ' + path.name)
        index = self.ranks.index(rank) * len(self.points) + self.points[point]
        digest = hashlib.sha256(path.name.encode())
        with path.open('rb') as src, reserve_record(
                self.path, index, self.slots, rank, size) as (fd, start, finish):
            retain = (rank == self.ranks[0] and len(self.ranks) >= 3
                      and self.original_bytes+size <= _REFERENCE_LIMIT)
            if not retain:
                self.original_bytes = _REFERENCE_LIMIT+1
                self.originals.clear()
            parts = [] if retain else None
            left = size
            while left:
                block = src.read(min(left, 1 << 20))
                if retain:
                    parts.append(block)
                if not block or os.pwrite(fd, block, start + size - left) != len(block):
                    raise OSError('short checkpoint group write: ' + path.name)
                digest.update(block)
                left -= len(block)
            if before != _payload_stamp(_payload_stat(path)):
                raise ValueError('checkpoint payload changed: ' + path.name)
            finish(digest.digest())
            if retain:
                self.remember(rank, path.name, b''.join(parts), digest.digest())
        # This callback just created the staging file in the fresh generation.
        path.unlink()

    def checksum(self):
        before = _payload_stamp(_payload_stat(self.path))
        owners = self._record_owners()
        if self.verification_stamp is not None:
            result = check_records(self.path, self.slots, owners, local_rank=self.ranks[0],
                                   declared=isinstance(self, _FieldPack), pair_width=len(self.points),
                                   originals=self.originals, streamed=self.streamed)
            self.originals.clear()
            self.publication_digest = result
        else:
            result = check_records(self.path, self.slots, owners)
        if before != _payload_stamp(_payload_stat(self.path)):
            raise ValueError('checkpoint group changed while hashing')
        return result

    def copy_members(self, destination, rank, selected):
        before = _payload_stamp(_payload_stat(self.path))
        base = self.ranks.index(rank) * len(self.points)
        with self.path.open('rb') as stream:
            for point in selected:
                name = self.member(point, rank)
                start, n, expected = read_record_range(stream, base+self.points[point], self.slots, rank)
                stream.seek(start)
                digest = hashlib.sha256(name.encode())
                with (destination / name).open('xb') as out:
                    while n:
                        block = stream.read(min(n, 1 << 20))
                        if not block or out.write(block) != len(block):
                            raise OSError('short checkpoint group member: ' + name)
                        digest.update(block)
                        n -= len(block)
                if digest.digest() != expected:
                    raise ValueError('checkpoint group checksum mismatch: ' + name)
        if before != _payload_stamp(_payload_stat(self.path)):
            raise ValueError('checkpoint group changed during read')


class _ElectronicGroup(_PayloadPack):
    """One slot per (solver ordinal, point), with the global owner bound to each body."""

    def __init__(self, root, response, ranks):
        super().__init__()
        self.response = response
        self.ranks = ranks
        self.path = root / _group_file(ranks[0])
        self.points = {p: i for i, p in enumerate(sorted(_binary_points(response)))}
        self.slots = len(ranks) * len(self.points)
        self.remaining = set(self.points)

    def member(self, point, rank):
        return _state_filename(self.response, point, rank)


_FIELD_WIDTH = 256
# Four independent verification owners per on-disk block. At 8 MiB
# per field rank, each hashes a 512 MiB body, matching the modeled
# 64-rank electronic pack with eight 1 MiB members per rank. Smaller
# slices cost more inodes without reducing that electronic peak.
_FIELD_SAVE_WIDTH = _FIELD_WIDTH // 4


# Keep the separate electronic split threshold and extra inode cap.
# Only a limited number of oversized groups can be split per generation.
_ELECTRONIC_SPLIT_BYTES = 1 << 30
_ELECTRONIC_EXTRA_FILES = 64


def _cut_score(prefix, total, cut, count):
    # Break equal byte peaks by rank balance, then by the earlier boundary.
    return max(prefix, total-prefix), abs(2*cut-count), cut


def _electronic_cut(group, spans, sizes, directory, *, offsets=None):
    """Minimize the larger contiguous pack, including directory bytes."""
    from array import array
    boundaries = array('Q', [0]) if offsets is not None else None
    from ._checkpoint_inventory import _RECORD, _directory_records, _record_range
    ranks = _rank_ids(group)
    points = len(group.point_ids)
    total = sum(sizes[_group_file(owner)] for _, _, owner in spans)
    prefix = 0
    best = None
    for start, stop, owner in spans:
        name = _group_file(owner)
        length = sizes[name]
        count = (stop-start)*points
        size = count*_RECORD.size
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        try:
            header = os.pread(fd, size, 0)
        finally:
            os.close(fd)
        before = prefix
        for i, record in enumerate(_directory_records(header, count, count)):
            ordinal = start + i//points
            _, n, _ = _record_range(record, ranks[ordinal], length, size)
            prefix += n + _RECORD.size
            cut = ordinal+1
            if boundaries is not None and (i+1) % points == 0:
                boundaries.append(prefix)
            if (i+1) % points == 0 and cut < len(ranks):
                score = _cut_score(prefix, total, cut, len(ranks))
                if best is None or score < best:
                    best = score
        if prefix-before != length:
            raise ValueError('checkpoint electronic pack length differs')
    # Rank payloads cannot be split. Even below twice the target, no
    # two-way boundary may fit. Retain only groups that still exceed it.
    if boundaries is not None and best[0] > _ELECTRONIC_SPLIT_BYTES:
        offsets[group.name] = boundaries
    return best[2]


def _predict_cut(history, observed):
    """Require two complete alternating pairs. Never feed predictions back."""
    a = (*history[-3:], observed)
    if len(a) == 4 and a[:2] == a[2:] and a[0] != a[1]:
        return a[0], a[1:]
    return observed, a[-3:]


def _electronic_refinements(offsets, totals, budget, floor=0):
    """Minimize peak bytes above target, then minimize extra physical files."""
    from bisect import bisect_right
    if not totals or budget <= 0:
        return {}

    def fit(limit):
        remaining = budget
        result = {}
        for name, total in totals.items():
            if total <= limit:
                continue
            # No retained prefix means the best two-way cut meets the target.
            prefix = offsets.get(name)
            cuts = []
            start = 0
            while total-start > limit:
                if not remaining:
                    return None
                remaining -= 1
                if prefix is None:
                    break
                end = bisect_right(prefix, start+limit) - 1
                if prefix[end] == start:
                    return None
                cuts.append(end)
                start = prefix[end]
            # Keep the existing balanced two-way boundary and history format.
            result[name] = tuple(cuts) if len(cuts) > 1 else None
        return result

    # The largest omitted group sets a lower bound. Within each group the
    # longest fitting contiguous prefix minimizes the cuts needed at a limit.
    low = max(_ELECTRONIC_SPLIT_BYTES, floor)
    high = max(totals.values())
    while low < high:
        mid = (low + high)//2
        if fit(mid) is None:
            low = mid+1
        else:
            high = mid
    return fit(low)


def _scheduled_electronic_ranges(plan, files, previous, directory, *, owners=None,
                                 history=None, observations=None):
    """Read only selected directories while assembling the publication receipt."""
    from heapq import nlargest
    if not _group_electronic_enabled():
        return {}
    # Only previously split parents need their sizes joined. Other files
    # compete for the bounded heap directly, without a full filename map.
    halves = {_group_file(owner) for pair in previous.values() for _, _, owner in pair}
    sizes = {}

    def candidates():
        for name, stamp in files:
            if name in halves:
                sizes[name] = stamp[2]
            elif (stamp[2] > _ELECTRONIC_SPLIT_BYTES and name.startswith('electronic-')
                  and name.endswith('.group')):
                owner = int(name[len('electronic-'):-len('.group')])
                yield stamp[2], -owner
        for name in halves:
            if name not in sizes:
                raise ValueError('missing scheduled electronic pack: ' + name)
        for pair in previous.values():
            total = sum(sizes[_group_file(owner)] for _, _, owner in pair)
            if total > _ELECTRONIC_SPLIT_BYTES:
                yield total, -pair[0][2]

    budget = _ELECTRONIC_EXTRA_FILES
    largest = nlargest(budget+1, candidates())
    floor = largest.pop()[0] if len(largest) > budget else 0
    selected = {-neg: total for total, neg in largest}
    if not selected:
        return {}
    groups = _plan_groups(plan)

    def selected_groups():
        if isinstance(groups, _RegularGroups):
            for owner in selected:
                location = {}
                _regular_location(groups, owner, location)
                yield groups[location['group']]
        elif owners is not None:
            for owner in selected:
                if not 0 <= owner < len(owners):
                    raise ValueError('checkpoint electronic owner outside saved layout')
                group = groups[owners[owner]]
                if _rank_ids(group)[0] != owner:
                    raise ValueError('checkpoint electronic leader differs from saved layout')
                yield group
        else:
            for group in groups:
                if group.role == 'material' and _rank_ids(group)[0] in selected:
                    yield group

    totals = {}
    offsets = {}
    initial = {}
    for group in selected_groups():
        ranks = _rank_ids(group)
        if group.role != 'material' or len(ranks) < 2 or ranks[0] not in selected:
            raise ValueError('invalid checkpoint electronic leader')
        spans = previous.get(group.name)
        if not spans:
            spans = ((0, len(ranks), ranks[0]),)
            sizes[_group_file(ranks[0])] = selected[ranks[0]]
        # Groups no larger than an unselected peer cannot lower the peak.
        # A sole two-rank candidate has exactly one possible cut.
        if selected[ranks[0]] <= floor or (len(ranks) == 2 and len(selected) == 1):
            cut = 1
        else:
            cut = _electronic_cut(group, spans, sizes, directory, offsets=offsets)
        initial[group.name] = ranks, cut
        totals[group.name] = selected[ranks[0]]
    if len(initial) != len(selected):
        raise ValueError('checkpoint electronic group missing')
    refined = _electronic_refinements(offsets, totals, budget, floor)
    result = {}
    for name, (ranks, cut) in initial.items():
        if name not in refined:
            continue
        observed = refined[name] or cut
        if observations is not None and len(ranks) > 2:
            predicted, observations[name] = _predict_cut((history or {}).get(name, ()), observed)
            # A prediction may move boundaries but cannot spend another group's slots.
            if type(predicted) is type(observed) and (type(observed) is int or len(predicted) == len(observed)):
                observed = predicted
        cuts = (observed,) if type(observed) is int else observed
        result[name] = [[a, b, ranks[a]] for a, b in zip((0, *cuts), (*cuts, len(ranks)))]
    return result


def _field_width_for_bytes(count, pack_bytes):
    """Use the last accepted mean body size, with at most four times the initial packs."""
    from ._checkpoint_inventory import _RECORD
    if not pack_bytes or count <= 16:
        return _FIELD_SAVE_WIDTH
    # Scheduled field packs have one record per rank, no spatial companion.
    body = pack_bytes - count * _RECORD.size
    if body <= 0:
        raise ValueError('invalid scheduled field pack size')
    for width in (256, 128, 64, 32):
        if body * width <= count * (512 << 20):
            return width
    return 16


def _predict_field_width(count, pack_bytes, history):
    # Compare capacity buckets so small fluctuations in bytes do not mask
    # alternation. Keep only observations, never the width we guessed.
    if not pack_bytes:
        return _FIELD_SAVE_WIDTH, ()
    return _predict_cut(history, _field_width_for_bytes(count, pack_bytes))


def _capacity_ranges(weights, count):
    """Minimize the largest contiguous pack in one field block at fixed inode cost."""
    def ranges(limit):
        first = used = 0
        rows = []
        for i, weight in enumerate(weights):
            if used + weight > limit or len(weights)-i == count-len(rows)-1:
                rows.append([first, i, first])
                first, used = i, 0
            used += weight
        return rows + [[first, len(weights), first]]

    low, high = max(weights), sum(weights)
    while low < high:
        mid = (low+high)//2
        if len(ranges(mid)) > count:
            low = mid+1
        else:
            high = mid
    return ranges(low)



def _field_samples(layout, files, directory):
    """Sample at most four native blocks from a verified scheduled generation."""
    if not layout:
        return {}
    from heapq import nlargest
    from ._checkpoint_inventory import _RECORD, _directory_records, _record_range
    ids, rows = layout
    sizes = {name: stamp[2] for name, stamp in files
             if name.startswith('field-') and name.endswith('.pack')}
    blocks = {}
    for start, stop, owner in rows:
        blocks.setdefault(start // _FIELD_WIDTH, []).append((start, stop, owner))
    def peak(block):
        return max(sizes[_field_pack_name(owner)] for _, _, owner in blocks[block])
    samples = {}
    for block in nlargest(4, blocks, key=peak):
        weights = []
        for start, stop, owner in blocks[block]:
            name = _field_pack_name(owner)
            slots = stop-start
            size = slots*_RECORD.size
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            try:
                header = os.pread(fd, size, 0)
            finally:
                os.close(fd)
            total = size
            for i, record in enumerate(_directory_records(header, slots, slots)):
                _, n, _ = _record_range(record, ids[start+i], sizes[name], size)
                total += n
                weights.append(n+_RECORD.size)
            if total != sizes[name]:
                raise ValueError('checkpoint field pack length differs')
        samples[block] = tuple(weights)
    return samples


def _field_cuts(samples, width):
    """Only replace fixed cuts when the predicted maximum strictly decreases."""
    cuts = {}
    for block, weights in (samples or {}).items():
        count = (len(weights)+width-1)//width
        if count <= 1 or count == len(weights):
            continue
        fixed = max(sum(weights[i:i+width]) for i in range(0, len(weights), width))
        if fixed <= max(weights):
            continue
        rows = _capacity_ranges(weights, count)
        if max(sum(weights[i:j]) for i, j, _ in rows) < fixed:
            cuts[block] = tuple(block*_FIELD_WIDTH+j for _, j, _ in rows[:-1])
    return cuts


def _admit_pack_layout(world, error, electronic, context, field_width=None, field_cuts=None):
    """Carry bounded electronic and field boundaries in the existing setup vote."""
    notice = error
    if error is None and (electronic or field_width is not None):
        notice = {rows[0][2]: (rows[0][1] if len(rows) == 2 else tuple(row[1] for row in rows[:-1]))
                  for rows in (electronic or {}).values()}
        if field_width is not None:
            notice['field_width'] = field_width
            if field_cuts:
                notice['field_cuts'] = field_cuts
    if world.size > 1:
        notice = world.bcast(notice, root=0)
    if notice is None:
        return None
    if not isinstance(notice, dict):
        raise ValueError(notice)
    if context.group.role == 'field' and 'field_width' in notice:
        width = notice['field_width']
        ids = _rank_ids(context.group)
        ordinal = context.solver_comm.rank
        block = ordinal // _FIELD_WIDTH
        edges = notice.get('field_cuts', {}).get(block)
        if edges:
            from bisect import bisect_right
            pos = bisect_right(edges, ordinal)
            start = edges[pos-1] if pos else block*_FIELD_WIDTH
            stop = edges[pos] if pos < len(edges) else (block+1)*_FIELD_WIDTH
            return ids[start:stop], ordinal-start
        first = ordinal // width * width
        return ids[first:first+width], ordinal-first
    if context.group.role == 'material':
        ids = _rank_ids(context.group)
        cut = notice.get(ids[0])
        if cut is not None:
            ordinal = context.solver_comm.rank
            if isinstance(cut, tuple):
                from bisect import bisect_right
                pos = bisect_right(cut, ordinal)
                start = cut[pos-1] if pos else 0
                stop = cut[pos] if pos < len(cut) else len(ids)
                return ids[start:stop], ordinal-start
            return (ids[:cut], ordinal) if ordinal < cut else (ids[cut:], ordinal-cut)
    return None


def _automatic_field_ranges(group, width=None, cuts=None):
    ids = _rank_ids(group)
    if width is None:
        width = _FIELD_SAVE_WIDTH
    if len(ids) <= width:
        return None
    if cuts:
        rows = []
        for start in range(0, len(ids), _FIELD_WIDTH):
            stop = min(start+_FIELD_WIDTH, len(ids))
            edges = cuts.get(start//_FIELD_WIDTH, range(start+width, stop, width))
            for end in (*edges, stop):
                rows.append([start, end, ids[start]])
                start = end
        return {group.name: rows}
    return {group.name: [[i, min(i+width, len(ids)), ids[i]]
                         for i in range(0, len(ids), width)]}



def _field_pack_enabled(size):
    return os.name == 'posix' and size >= _FIELD_WIDTH


def _field_pack_name(first):
    return f'field-{first}.pack'


def _pack_spans(rows, ranks, field):
    """Group ordinals are half-open. World ranks need not be contiguous."""
    if type(rows) is not list or not rows:
        raise ValueError('missing checkpoint pack ranges')
    cursor = 0
    for row in rows:
        if type(row) is not list or len(row) != 3 or any(type(v) is not int for v in row):
            raise ValueError('invalid checkpoint pack range')
        start, stop, leader = row
        if start != cursor or not start < stop <= len(ranks):
            raise ValueError('checkpoint pack gap, overlap or invalid boundary')
        if field and start//_FIELD_WIDTH != (stop-1)//_FIELD_WIDTH:
            raise ValueError('checkpoint pack crosses field block')
        if ranks[start] != leader:
            raise ValueError('checkpoint pack leader differs')
        cursor = stop
        yield start, stop
    if cursor != len(ranks):
        raise ValueError('incomplete checkpoint pack coverage')


def _save_pack_ranges(plan, cuts, world_size, *, local=None):
    """Only split parents need explicit entries. Others keep the normal layout."""
    if type(cuts) is not dict or not cuts:
        raise ValueError('invalid checkpoint pack plan')
    ranges = {}
    for group in (_plan_groups(plan) if local is None else (local,)):
        if group.name not in cuts:
            continue
        ranks = _rank_ids(group)
        field = group.role == 'field'
        if not (_field_pack_enabled(world_size) if field else _group_electronic_enabled() and len(ranks) > 1):
            raise ValueError('checkpoint packing unavailable for group')
        ends = cuts[group.name]
        if type(ends) not in (list, tuple) or not ends:
            raise ValueError('missing checkpoint pack boundaries')
        rows = []
        start = 0
        for stop in ends:
            if type(stop) is not int or not start < stop <= len(ranks):
                raise ValueError('invalid checkpoint pack boundary')
            rows.append([start, stop, ranks[start]])
            start = stop
        list(_pack_spans(rows, ranks, field))
        ranges[group.name] = rows
    if local is None and len(ranges) != len(cuts):
        raise ValueError('unknown checkpoint pack group')
    return ranges


def _inspect_pack_ranges(root, manifest, groups, *, split_only=False):
    """Cross-check recorded spans with physical directory owners, without replay."""
    from ._checkpoint_inventory import _RECORD, _directory_records, _record_range
    ranges = manifest.get('pack_ranges', {})
    if type(ranges) is not dict or ('pack_ranges' in manifest and not ranges):
        raise ValueError('invalid checkpoint pack ranges')
    if manifest.get('field_pack_width', 0) not in (0, _FIELD_WIDTH):
        raise ValueError('invalid checkpoint field pack width')
    files = manifest['files']
    actual = {name for name in files if (name.startswith('electronic-') and name.endswith('.group'))
              or (name.startswith('field-') and name.endswith('.pack'))}
    seen = 0
    for group in groups:
        field = group['role'] == 'field'
        ranks = group['ranks']
        width = _FIELD_WIDTH if field else len(ranks)
        enabled = manifest.get('field_pack_width') if field else (
            manifest.get('electronic_groups') and len(ranks) > 1)
        if group['name'] in ranges:
            if not enabled:
                raise ValueError('checkpoint pack role differs')
            seen += 1
            spans = _pack_spans(ranges[group['name']], ranks, field)
        elif enabled:
            spans = ((i, min(i+width, len(ranks))) for i in range(0, len(ranks), width))
        else:
            continue
        if field:
            participant = manifest['compatibility']['participants'][ranks[0]]
            capability = participant.get('field')
            if not isinstance(capability, dict):
                raise ValueError('invalid checkpoint field declaration')
            native = capability.get('format') == 'salmonpy.eh-native/1'
            per_rank = 2 if native and manifest.get('field_pack_repartition') else 1
        else:
            per_rank = len(group['point_ids'])
        for start, stop in spans:
            name = (_field_pack_name if field else _group_file)(ranks[start])
            if name not in actual:
                raise ValueError('missing checkpoint pack: ' + name)
            actual.remove(name)
            if not ranges or (split_only and group['name'] not in ranges):
                continue
            count = (stop-start)*per_rank
            size = count*_RECORD.size
            with (root/name).open('rb') as stream:
                header = stream.read(size)
                length = os.fstat(stream.fileno()).st_size
            extents = []
            for i, item in enumerate(_directory_records(header, count, count)):
                pos, n, _ = _record_range(item, ranks[start+i//per_rank], length, size)
                extents.append((pos, n))
            cursor = size
            for pos, n in sorted(extents):
                if pos != cursor:
                    raise ValueError('checkpoint pack member coverage differs: ' + name)
                cursor += n
            if cursor != length:
                raise ValueError('checkpoint pack length differs: ' + name)
    if seen != len(ranges) or actual:
        raise ValueError('unexpected checkpoint pack or group')


class _FieldPack(_PayloadPack):
    """Group by field communicator order, even for interleaved world ranks."""

    def __init__(self, root, ranks, ordinal, spatial):
        super().__init__()
        first = ordinal // _FIELD_WIDTH * _FIELD_WIDTH
        self.ranks = ranks[first:first+_FIELD_WIDTH]
        self.path = root / _field_pack_name(self.ranks[0])
        self.points = {'field': 0}
        if spatial:
            self.points['field-spatial'] = 1
        self.slots = len(self.ranks) * len(self.points)
        self.remaining = set(self.points)

    def declare(self, stem, rank, raw):
        index = self.ranks.index(rank)*len(self.points) + self.points[stem]
        self.remaining.remove(stem)
        name = self.member(stem, rank)
        declaration = DeclaredRecord(self.path, index, self.slots, rank, raw, name.encode())
        if isinstance(raw, RecordStream):
            self.streamed = True
        else:
            self.remember(rank, name, declaration.raw, declaration.digest)
        return declaration

    @staticmethod
    def member(stem, rank):
        return f'{stem}-{rank}.bin'


class _ElectronicPack:
    """One stored ZIP64 stream, closed inside the last existing callback vote."""

    def __init__(self, root, rank, points, stack):
        self.path = root / _pack_name(rank)
        self.remaining = set(points)
        self.stack = stack
        self.archive = None

    def consume(self, point, path):
        from zipfile import ZipFile
        from shutil import copyfileobj
        self.remaining.remove(point)
        before = _payload_stamp(_payload_stat(path))
        if not before[2]:
            raise ValueError('empty electronic payload: ' + path.name)
        if self.archive is None:
            self.archive = self.stack.enter_context(ZipFile(self.path, 'x'))
        with path.open('rb') as src, self.archive.open(path.name, 'w', force_zip64=True) as dst:
            copyfileobj(src, dst, length=1 << 20)
        if (self.archive.getinfo(path.name).file_size != before[2]
                or _payload_stamp(_payload_stat(path)) != before):
            raise ValueError('electronic payload changed: ' + path.name)
        if not self.remaining:
            self.archive.close()
        # Only the output of this callback in the newly created generation.
        path.unlink()


def _unpack_electronic(root, destination, response, rank, selected):
    """Only emit locally generated basenames, never paths supplied by the ZIP."""
    from zipfile import ZipFile, ZIP_STORED
    from shutil import copyfileobj
    names = {_state_filename(response, p, rank) for p in _binary_points(response)}
    path = root / _pack_name(rank)
    before = _payload_stamp(_payload_stat(path))
    with ZipFile(path) as archive:
        if (len(archive.filelist) != len(names) or set(archive.namelist()) != names
                or any(m.compress_type != ZIP_STORED or m.file_size <= 0
                       or m.compress_size != m.file_size for m in archive.filelist)):
            raise ValueError('invalid electronic checkpoint members: ' + path.name)
        for point in selected:
            name = _state_filename(response, point, rank)
            with archive.open(name) as src, (destination / name).open('xb') as dst:
                copyfileobj(src, dst, length=1 << 20)
    if _payload_stamp(_payload_stat(path)) != before:
        raise ValueError('electronic archive changed: ' + path.name)


def _payload_stat(path):
    from stat import S_ISREG
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise FileNotFoundError('missing checkpoint payload: ' + path.name) from exc
    if not S_ISREG(info.st_mode):
        raise ValueError('invalid checkpoint payload: ' + path.name)
    return info


def _payload_stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


_STAMP = struct.Struct('>QQQqq')


def _pack_payload_stamp(info):
    """Keep exact identifiers, byte length and signed nanosecond timestamps."""
    stamp = _payload_stamp(info)
    try:
        return _STAMP.pack(*stamp)
    except (struct.error, OverflowError):
        # Filesystem identifiers and dates can exceed the common widths.
        return stamp


def _hash_checkpoint_file(path, planned=None):
    """Check local planning stamps against the opened file and the final path."""
    if isinstance(planned, bytes):
        planned = _STAMP.unpack(planned)
    if planned is None:
        planned = _payload_stamp(_payload_stat(path))
        checksum = digest(path)
    else:
        flags = (os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
                 | getattr(os, 'O_BINARY', 0))
        fd = os.open(path, flags)
        try:
            # Windows descriptor metadata and lstat can expose different file IDs.
            # Check the planned path identity on both sides and hash the open file in binary mode.
            opened = os.fstat(fd)
            if os.name == 'nt':
                from stat import S_ISREG
                same_file = (S_ISREG(opened.st_mode) and opened.st_size == planned[2]
                             and _payload_stamp(_payload_stat(path)) == planned)
            else:
                same_file = _payload_stamp(opened) == planned
            if not same_file:
                raise ValueError('checkpoint payload changed before hashing: ' + path.name)
            h = hashlib.sha256()
            while block := os.read(fd, 1048576):
                h.update(block)
            checksum = h.hexdigest()
        finally:
            os.close(fd)
    if planned != _payload_stamp(path.lstat()):
        raise ValueError('checkpoint payload changed while hashing: ' + path.name)
    return checksum, planned[2]


_HASH_BATCH = 128


def _hash_batches(root, names, rank, size=None, payload_pack=None):
    batch = []
    try:
        for name in names:
            if not name or Path(name).name != name or name in ('.', '..', 'complete.json', 'complete.tmp'):
                raise ValueError('invalid checkpoint payload: ' + str(name))
            path = root / name
            if payload_pack is not None and path == payload_pack.path:
                checksum = payload_pack.checksum()
            elif name == rank_pack(rank):
                before = _payload_stamp(_payload_stat(path))
                checksum = check_rank_pack(path, rank, size)
                if before != _payload_stamp(_payload_stat(path)):
                    raise ValueError('checkpoint rank pack changed while hashing')
            else:
                owner = (getattr(names, 'parts', None) or {}).get(path, names)
                checksum = (owner.checksum(path) if getattr(owner, 'payload', None) == path
                            else _hash_checkpoint_file(path)[0])
            batch.append((name, bytes.fromhex(checksum)))
            if len(batch) == _HASH_BATCH:
                yield None, batch, False
                batch = []
    except Exception as exc:
        yield f'rank={rank} {type(exc).__name__}: {exc}', [], True
        return
    yield None, batch, True


def _collect_save_hashes(world, root, names, stack, transport, *, grouped=False, payload_pack=None):
    """Drain every sender after a failure so the final publication vote remains reachable."""
    batches = _hash_batches(root, names, world.rank, world.size, payload_pack)
    if world.rank:
        # Use synchronous sends when available to bound queued payloads at the writer.
        send = getattr(transport, 'ssend', transport.send)
        for packet in batches:
            send(packet, dest=0, tag=27113)
        return None
    failure = None
    try:
        files = FileIndex(stack)
    except Exception as exc:
        failure = exc
    for rank in range(world.size):
        done = False
        found = grouped and rank % RANK_WIDTH != 0
        while not done:
            error, entries, done = next(batches) if rank == 0 else transport.recv(source=rank, tag=27113)
            if failure is not None:
                continue
            try:
                if error:
                    raise RuntimeError(error)
                for name, checksum in entries:
                    if not isinstance(checksum, bytes) or len(checksum) != 32:
                        raise ValueError('invalid checkpoint hash: ' + name)
                    files.add(name, checksum.hex())
                    found |= name == (rank_pack(rank) if grouped else f'rank-{rank}.json')
                if done and not found:
                    raise ValueError(f'missing checkpoint rank index for rank={rank}')
            except Exception as exc:
                failure = exc
    if failure is not None:
        raise failure
    files.check_directory(root, world.size, reading=False)
    return files


_WRITE_GROUP = 8
_PUBLICATION_WIDTH = 256
_WRITE_BUFFER = 1024 * 1024


def _write_extent(pending, transport, first, writer, own):
    """Drain the entire contiguous group even if an earlier fragment or write failed."""
    failure = start = end = None
    digest = hashlib.sha256()
    buffer = bytearray()
    with ExitStack() as stack:
        for source in range(first, writer + 1):
            packet = own if source == writer else transport.recv(source=source, tag=27115)
            if failure:
                continue
            try:
                error, rank, offset, checksum, line = packet
                if error:
                    raise ValueError(error)
                if rank != source or not line or hashlib.sha256(line).digest() != checksum:
                    raise ValueError(f'invalid checkpoint fragment rank={source}')
                if start is None:
                    start = end = offset
                    if start < len(BLOCK_PREFIX):
                        raise ValueError('checkpoint extent overlaps prefix')
                    stream = stack.enter_context(pending.open('r+b', buffering=0))
                    stream.seek(start)
                if offset != end:
                    raise ValueError(f'noncontiguous checkpoint offset rank={source}')
                if buffer and len(buffer) + len(line) > _WRITE_BUFFER:
                    if stream.write(buffer) != len(buffer):
                        raise OSError('short checkpoint extent write')
                    buffer.clear()
                if len(line) > _WRITE_BUFFER:
                    if stream.write(line) != len(line):
                        raise OSError('short checkpoint extent write')
                else:
                    buffer.extend(line)
                digest.update(line)
                end += len(line)
            except Exception as exc:
                failure = f'writer={writer} {type(exc).__name__}: {exc}'
        if not failure and buffer and stream.write(buffer) != len(buffer):
            raise OSError('short checkpoint extent write')
    return failure, first, writer, start, end, digest.digest()


def _publication_route(size, rank):
    """Root and writers only. Children are (writer, first rank, last rank)."""
    writers = (size + _WRITE_GROUP - 1)//_WRITE_GROUP
    width = _PUBLICATION_WIDTH if writers >= _PUBLICATION_WIDTH else 1
    span = width*_WRITE_GROUP
    if rank == 0:
        return None, tuple((min(i+_WRITE_GROUP, size)-1, i, min(i+span, size)-1)
                           for i in range(0, size, span))
    begin = rank//span*span
    leader = min(begin+_WRITE_GROUP, size)-1
    if rank != leader:
        return leader, ()
    return 0, tuple((min(i+_WRITE_GROUP, size)-1, i, min(i+_WRITE_GROUP, size)-1)
                    for i in range(begin+_WRITE_GROUP, min(begin+span, size), _WRITE_GROUP))


def _merge_extents(transport, children, own):
    """Check adjacent intervals at each level. Drain all sends on rejection."""
    failure = start = end = None
    if own is not None:
        failure, first, last, start, end, _ = own
    else:
        first = 0
        end = len(BLOCK_PREFIX)
    for source, begin, stop in children:
        part = transport.recv(source=source, tag=27116)
        if failure:
            continue
        try:
            error, lo, hi, left, right = part
            if error:
                failure = error
                continue
            if (lo, hi) != (begin, stop) or left != end or right <= left:
                raise ValueError('noncontiguous checkpoint extent')
            if start is None:
                start = left
            end = right
        except Exception as exc:
            failure = str(exc) or type(exc).__name__
    if children:
        last = children[-1][2]
    return failure, first, last, start, end


# Bound temporary storage independently of the number of checkpoint members.
# Unusual platform stamps and very large reports retain the dictionary path.
_STAMP_BUFFER = 4 << 20


def _pack_verification(stamps):
    """Compress repeated names, device numbers and timestamps on relay edges."""
    if len(stamps) * (_STAMP.size + 3) > _STAMP_BUFFER:
        return stamps
    raw = bytearray()
    for name, stamp in stamps.items():
        key = name.encode('utf-8')
        shared = isinstance(stamp, tuple) and stamp[0] == 'shared'
        if shared:
            try:
                stamp = _STAMP.pack(*stamp[1])
            except (struct.error, OverflowError):
                return stamps
        if (not isinstance(stamp, bytes) or len(stamp) != _STAMP.size
                or not 0 < len(key) <= 255 or len(raw)+2+len(key)+_STAMP.size > _STAMP_BUFFER):
            return stamps
        raw.extend((len(key), int(shared)))
        raw.extend(key)
        raw.extend(stamp)
    compressed = zlib.compress(raw, level=1)
    return compressed if len(compressed) < len(raw) else stamps


def _unpack_verification(payload, count):
    limit = min(_STAMP_BUFFER, count * (257 + _STAMP.size))
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(payload, limit+1)
    except zlib.error as exc:
        raise ValueError('corrupt checkpoint stamp block') from exc
    if not decoder.eof or decoder.unused_data or len(raw) > limit:
        raise ValueError('invalid checkpoint stamp block')
    stamps = {}
    pos = 0
    while pos < len(raw):
        if pos+2 > len(raw) or len(stamps) >= count:
            raise ValueError('invalid checkpoint stamp block')
        size, shared = raw[pos:pos+2]
        pos += 2
        if not size or shared > 1 or pos+size+_STAMP.size > len(raw):
            raise ValueError('invalid checkpoint stamp record')
        name = raw[pos:pos+size].decode('utf-8')
        pos += size
        if name in stamps:
            raise ValueError('duplicate checkpoint member stamp')
        stamp = raw[pos:pos+_STAMP.size]
        stamps[name] = ('shared', _STAMP.unpack(stamp)) if shared else stamp
        pos += _STAMP.size
    if len(stamps) != count:
        raise ValueError('checkpoint member stamp count differs')
    return stamps


def _merge_verification(transport, children, own, scheduled):
    """Combine counts and pass through only the stamps needed for retention."""
    failure = None
    count = frames = 0
    captured = {}
    def packets():
        if own is not None:
            yield own
        for source, _, _ in children:
            yield transport.recv(source=source, tag=27118)
    for packet in packets():
        try:
            error, n, f, *observations = packet
            failure = failure or error
            if failure:
                continue
            if type(n) is not int or type(f) is not int or not 0 <= f <= n:
                raise ValueError('invalid checkpoint verification counts')
            count += n
            frames += f
            if scheduled and n:
                if len(observations) == 1 and isinstance(observations[0], bytes):
                    observations[0] = _unpack_verification(observations[0], n)
                if (len(observations) != 1 or not isinstance(observations[0], dict)
                        or len(observations[0]) != n):
                    raise ValueError('checkpoint member stamp count differs')
                if f != int('frames.json' in observations[0]):
                    raise ValueError('checkpoint frame stamp count differs')
                captured.update(observations[0])
            elif observations:
                raise ValueError('unexpected checkpoint member stamps')
        except Exception as exc:
            failure = failure or str(exc) or type(exc).__name__
    if scheduled and len(captured) != count:
        failure = failure or 'duplicate checkpoint member stamp'
    if failure:
        return failure, 0, 0
    return (None, count, frames, captured) if captured else (None, count, frames)


def _write_rank_blocks(world, root, names, make_completion, transport=None, *, grouped=False, payload_pack=None, scheduled=None):
    """Exclusive byte scan, adjacent writer aggregation, then verified atomic publication."""
    if transport is None:
        transport = world
    pending = root / 'complete.tmp'
    error = None
    try:
        entries = {}
        if payload_pack is not None:
            payload_pack.begin_verification(world.rank)
        for failure, batch, _ in _hash_batches(root, names, world.rank, world.size, payload_pack):
            if failure:
                raise ValueError(failure)
            for name, digest in batch:
                if name in entries:
                    raise ValueError('duplicate checkpoint hash: ' + name)
                entries[name] = digest.hex()
        if (payload_pack is not None and world.rank == payload_pack.ranks[0]
                and payload_pack.path.name not in entries):
            raise ValueError('missing checkpoint group checksum')
        line = (b',' if world.rank else b'') + json.dumps(entries, sort_keys=True).encode()[1:-1] + b'\n'
        if grouped and world.rank % RANK_WIDTH:
            line = b'\t' + (line if entries else b'\n')
        del entries
    except Exception as exc:
        error = f'rank={world.rank} {type(exc).__name__}: {exc}'
        line = b''

    # MPI_SUM on signed 64-bit byte lengths. MPI leaves rank zero's result undefined.
    prefix = np.empty(1, dtype=np.int64)
    world.Exscan(np.array([len(line)], dtype=np.int64), prefix)
    offset = len(BLOCK_PREFIX) + (int(prefix[0]) if world.rank else 0)
    packet = (error, world.rank, offset, hashlib.sha256(line).digest(), line)
    created = False
    try:
        # The final exclusive prefix depends on every other input. Broadcasting
        # setup from that rank puts all reads before every final stamp check,
        # even if Exscan returns early on rank zero. No extra MPI messages.
        setup_rank = world.size - 1
        setup_error = None
        if world.rank == setup_rank:
            try:
                with pending.open('xb') as stream:
                    created = True
                    if stream.write(BLOCK_PREFIX) != len(BLOCK_PREFIX):
                        raise OSError('short checkpoint manifest prefix')
            except Exception as exc:
                setup_error = type(exc).__name__ + ': ' + str(exc)
        setup_error = world.bcast(setup_error, root=setup_rank)
        if setup_error:
            raise ValueError(setup_error)
        # Transfer cleanup responsibility to the publisher after successful setup.
        created = world.rank == 0
        if payload_pack is not None and error is None:
            try:
                payload_pack.finish_verification()
            except Exception as exc:
                # Drain the normal publication tree on every error.
                packet = (f'rank={world.rank} {type(exc).__name__}: {exc}', *packet[1:])

        # The last rank writes each extent, keeping the publisher off the payload path.
        first = world.rank // _WRITE_GROUP * _WRITE_GROUP
        writer = min(first + _WRITE_GROUP, world.size) - 1
        if world.rank != writer:
            transport.send(packet, dest=writer, tag=27115)
        else:
            try:
                report = _write_extent(pending, transport, first, writer, packet)
            except Exception as exc:
                report = (f'writer={writer} {type(exc).__name__}: {exc}', first, writer, None, None, None)
        del line, packet
        if world.rank != writer and world.rank != 0:
            return
        parent, children = _publication_route(world.size, world.rank)
        # The digest stays at the verifying writer, including for a relay.
        own = report if world.rank == writer else None
        if not writer:
            children = ()
        summary = _merge_extents(transport, children, own)
        if parent is not None:
            transport.send(summary, dest=parent, tag=27116)
            failure, base = transport.recv(source=parent, tag=27117)
        else:
            failure, _, _, _, end = summary
            base = None
            try:
                if failure:
                    raise ValueError(failure)
                with pending.open('ab') as stream:
                    if stream.tell() != end:
                        raise ValueError('checkpoint extent length differs')
                    stream.write(b'},\n' + RANGE_PREFIX)
                    base = stream.tell()
            except Exception as exc:
                failure = type(exc).__name__ + ': ' + str(exc)
        for child, _, _ in children:
            transport.send((failure, base), dest=child, tag=27117)
        if failure:
            raise ValueError(failure)
        if world.rank == writer:
            try:
                stamps = {}
                def observe(name, info):
                    if info.st_nlink == 2 and name.startswith('frames-') and name.endswith('.bin'):
                        # The coordinator must bind both names to the prior
                        # receipt before renaming complete.tmp.
                        stamps[name] = ('shared', _payload_stamp(info))
                    elif info.st_nlink == 1:
                        stamps[name] = _pack_payload_stamp(info)
                    else:
                        raise ValueError('unsafe checkpoint member: ' + name)
                count, frames = verify_extent(pending, report, base,
                                              observe=observe if scheduled is not None else None)
                result = (None, count, frames)
                if stamps:
                    result += (stamps,)
            except Exception as exc:
                result = (f'writer={writer} {type(exc).__name__}: {exc}', 0, 0)
        merged = _merge_verification(transport, children, result if own is not None else None,
                                     scheduled is not None)
        if parent is not None:
            if (children or parent != 0) and len(merged) == 4:
                # Keep the same send even on encoding failure. Parents must
                # drain all their children before the final failure vote.
                try:
                    merged = (*merged[:3], _pack_verification(merged[3]))
                except Exception as exc:
                    merged = (f'writer={writer} {type(exc).__name__}: {exc}', 0, 0)
            transport.send(merged, dest=parent, tag=27118)
            return
        if world.rank == 0:
            import os
            failure, count, frames, *observations = merged
            if failure:
                raise ValueError(failure)
            if scheduled is not None:
                scheduled.captured = observations[0] if observations else {}
                shared = {name: raw[1] for name, raw in scheduled.captured.items()
                          if isinstance(raw, tuple) and raw[0] == 'shared'}
                if shared:
                    scheduled.bind_history(root, shared)
            # Each verified name is present and unique in its rank namespace.
            # frames.json is the sole shared name. Count extras in one scan.
            with os.scandir(root) as directory:
                if frames != 1 or sum(entry.name != pending.name for entry in directory) != count:
                    raise ValueError('checkpoint file inventory mismatch')
            with pending.open('rb', buffering=0) as stream:
                if stream.read(len(BLOCK_PREFIX)) != BLOCK_PREFIX:
                    raise ValueError('checkpoint block prefix differs')
                stream.seek(end)
                if stream.read(base - end) != b'},\n' + RANGE_PREFIX:
                    raise ValueError('checkpoint range prefix differs')
            checksum = None
            if scheduled is not None:
                from ._checkpoint_inventory import scheduled_manifest_digest
                with pending.open('rb') as inventory:
                    checksum = scheduled_manifest_digest(inventory, end, world.size)
            with pending.open('ab') as stream:
                if stream.tell() != base + RANGE_WIDTH * world.size:
                    raise ValueError('checkpoint range index length differs')
                if stream.write(b'",\n') != 3:
                    raise OSError('short checkpoint range terminator')
                chunks = _completion_chunks(make_completion())
                if next(chunks) != '{':
                    raise ValueError('invalid checkpoint metadata')
                for chunk in chunks:
                    encoded = chunk.encode()
                    if stream.write(encoded) != len(encoded):
                        raise OSError('short checkpoint metadata write')
                    if checksum is not None:
                        checksum.update(encoded)
                if stream.write(b'\n') != 1:
                    raise OSError('short checkpoint terminator write')
                if checksum is not None:
                    checksum.update(b'\n')
                    stream.flush()
                    scheduled.manifest_proof = (checksum.digest(), _payload_stamp(os.fstat(stream.fileno()))[:4])
            pending.replace(root / 'complete.json')
            created = False
    finally:
        if created:
            pending.unlink(missing_ok=True)


def _ordered_files(files):
    if not isinstance(files, dict) or not files:
        raise ValueError('invalid checkpoint inventory')
    ordered = sorted(files.items())
    for name, sha in ordered:
        if not name or Path(name).name != name or name in ('.', '..', 'complete.json'):
            raise ValueError('invalid checkpoint filename')
        if not isinstance(sha, str) or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
            raise ValueError('checkpoint checksum mismatch')
    return ordered


def _verify_shard(root, shard, rank, inventory=None):
    size = 0
    stamps = getattr(shard, 'stamps', {})
    for name, sha in shard:
        proof = getattr(shard, 'verified', {}).get(name)
        if proof is None:
            checksum, length = _hash_checkpoint_file(root / name, stamps.get(name))
        else:
            stamp, checksum, length = proof
            if _payload_stamp(_payload_stat(root / name)) != stamp:
                raise ValueError('checkpoint payload changed after hashing: ' + name)
        if checksum != sha:
            raise ValueError('checkpoint checksum mismatch: ' + name)
        size += length
    if inventory is not None and set(inventory) != {p.name for p in root.iterdir() if p.name != 'complete.json'}:
        raise ValueError('checkpoint file inventory mismatch')
    return {'rank': rank, 'files_checked': len(shard), 'bytes_checked': size}


def _verify_files(root, files, rank, ranks):
    return _verify_shard(root, _ordered_files(files)[rank::ranks], rank, files if rank == 0 else None)


def _partition_compatibility(metadata, size, repartition, signature, *, plan=None):
    from .checkpointing import _SavedCompatibilityDigest, _compatibility_digest

    saved = metadata.pop('compatibility', None)
    if saved is None:
        return
    from ._checkpoint_inventory import _SavedRows
    rows = saved.get('participants') if isinstance(saved, dict) else None
    if not repartition:
        digest = rows.record_digest(saved) if isinstance(rows, _SavedRows) else _compatibility_digest(saved)
        metadata['compatibility'] = _SavedCompatibilityDigest(digest)
        return
    if plan is None:
        mapping = _repartition_map(metadata['signature'], signature)
    else:
        # Group routing needs order agreement, not a world-rank lookup table.
        _, current = _repartition_groups(metadata['signature'], signature)
        if len(current) != len(_plan_groups(plan)):
            raise ValueError('checkpoint donor group count differs from live plan')
        for expected, group in zip(current, _plan_groups(plan)):
            ranks = expected['ranks']
            live_ranks = _rank_ids(group)
            if (expected['name'] != group.name or expected['role'] != group.role
                    or tuple(expected['point_ids']) != tuple(group.point_ids)
                    or len(ranks) != len(live_ranks)
                    or (ranks is not live_ranks and any(a != b for a, b in zip(ranks, live_ranks)))):
                raise ValueError('checkpoint donor mapping differs from live group')
        mapping = None
    participants = saved['participants']
    if (not isinstance(participants, list) or len(participants) != metadata['ranks']
            or len(signature['participants']) != size
            or len(metadata['signature']['participants']) != len(participants)):
        raise ValueError('repartition checkpoint participant count differs')
    valid = (participants.ranks_valid if isinstance(participants, _SavedRows) else
             all(type(p['rank']) is int and p['rank'] == rank for rank, p in enumerate(participants)))
    if not valid:
        raise ValueError('repartition checkpoint participant rank differs')
    if plan is not None:
        return participants.__getitem__, None
    from functools import lru_cache
    return lru_cache(maxsize=8)(participants.__getitem__), mapping


def _pack_bounds(rows, ordinal, size, field=False):
    # Rows were validated against saved communicator order before distribution.
    if rows:
        from bisect import bisect_right
        i = bisect_right(rows, ordinal, key=lambda row: row[0]) - 1
        return rows[i][0], rows[i][1]
    width = _FIELD_WIDTH if field else size
    start = ordinal // width * width
    return start, min(size, start + width)


def _pack_leaders(group, ranges):
    rows = (ranges or {}).get(group.get('name'))
    if rows:
        return (row[2] for row in rows)
    ranks = group['ranks']
    return ranks[::_FIELD_WIDTH] if group.get('role') == 'field' else ranks[:1]


def _field_coverage(index, groups, packed=False, ranges=None):
    if not any(g['role'] == 'field' and g['ranks'] for g in groups):
        return frozenset()
    if packed and all(index.contains(_field_pack_name(rank))
           for g in groups if g['role'] == 'field' for rank in _pack_leaders(g, ranges)):
        return frozenset(('field-pack',))
    return frozenset(stem for stem in ('field', 'field-spatial')
                     if all(index.contains(f'{stem}-{rank}.bin')
                            for g in groups if g['role'] == 'field' for rank in g['ranks']))


def _group_coverage(contains, fields, group, ranges=None):
    available = set(fields)
    if len(group['ranks']) > 1 and group.get('point_ids') and all(
            contains(_group_file(rank)) for rank in _pack_leaders(group, ranges)):
        available.add('electronic-group')
    if len(group.get('point_ids', ())) > 1 and all(contains(_pack_name(rank)) for rank in group['ranks']):
        available.add('electronic-pack')
        return frozenset(available)
    for point in group.get('point_ids', ()):
        for stem in ('worker', 'electronic'):
            if all(contains(f'{stem}-{rank}-point-{point}.bin') for rank in group['ranks']):
                available.add((stem, str(point)))
    return frozenset(available)


def _has_donors(manifest, family, names):
    # The isolated ACE diagnostic retains a full original manifest.
    if 'files' in manifest:
        return all(name in manifest['files'] for name in names)
    return family in manifest['_donor_coverage']


def _group_donor(lookup, index, fields, group, prior, *, ranges=None):
    """Read only the selected declarations for one destination group."""
    from .checkpointing import _metadata_digest
    old_ranks = prior['ranks']
    unique = 1 if group.role == 'field' else min(len(_rank_ids(group)), len(old_ranks))
    for ordinal in range(unique):
        source = old_ranks[ordinal]
        record = dict(lookup(source))
        if record.pop('rank') != source or record.get('group') != group.name:
            raise ValueError('checkpoint donor group ownership differs')
        if ordinal == 0:
            body = record
            reference = _metadata_digest(body)
        elif _metadata_digest(record) != reference:
            raise ValueError('checkpoint donor declarations differ within group ' + group.name)
    return body, None if index is None else _group_coverage(index.contains, fields, prior, ranges)


def _group_donors(context, metadata, donors, index):
    groups = _signature_groups(metadata['signature'])
    if len(groups) != len(_plan_groups(context.plan)):
        raise ValueError('checkpoint donor group count differs')
    fields = _field_coverage(index, groups, metadata.get('field_pack_width'), metadata.get('pack_ranges')) if index is not None else None
    return partial(_group_donor, donors[0], index, fields, ranges=metadata.get('pack_ranges'))


def _verification_loans(groups, prior, limit):
    """Match excess intervals to unused slots without a per-rank schedule."""
    def spans(excess):
        for i, group in enumerate(groups):
            count = len(prior[i]['ranks'])
            capacity = limit * len(_rank_ids(group))
            if (count > capacity) == excess and count != capacity:
                yield i, min(count, capacity), abs(count - capacity)

    spare = spans(False)
    room = 0
    for owner, start, remaining in spans(True):
        while remaining:
            if not room:
                helper, slot, room = next(spare)
            count = min(remaining, room)
            yield owner, helper, start, slot, count
            remaining -= count
            room -= count
            start += count
            slot += count


class _VerificationShard(list):
    """Only the original verifier can reuse a local filesystem stamp."""
    def __init__(self, work, stamps):
        super().__init__((name, checksum) for name, checksum, _ in work)
        self.stamps = stamps


def _split_verification_work(work, gap, *, compare=False):
    ordered = sorted(work, key=lambda row: row[2], reverse=True)
    undershoot = False
    if compare:
        # Dry-run both choices on one ordering. A large file can overshoot
        # half the gap when several smaller files would balance it better.
        greedy = bounded = gap
        for _, _, length in ordered:
            if 0 < length < greedy:
                greedy -= 2*length
            if 0 < 2*length <= bounded:
                bounded -= 2*length
        undershoot = bounded < abs(greedy)
    outgoing, keep = [], []
    for item in ordered:
        name, checksum, length = item
        if 0 < length < gap and (not undershoot or 2*length <= gap):
            outgoing.append((name, bytes.fromhex(checksum), length))
            gap -= 2*length
        else:
            keep.append(item)
    return outgoing, keep


def _repartition_axes(size):
    # Try neighbouring reflections before reversing the full rank order.
    # Each axis is an involution, including odd sizes with one idle rank.
    if size > 3 and size.bit_count() > 1:
        return size//2-1, size//2, size-1
    return tuple(dict.fromkeys((size-1, size//2-1, 1)))


# Avoid moving small metadata files for negligible changes in peak I/O.
_MIN_VERIFY_SAVING = 64 * 1024


def _balance_verification_bytes(world, transport, root, shard, *, same_layout=False, error=None):
    """Trade whole-file verification work without a world vote."""
    if world.size < 2:
        return shard, None
    work = []
    stamps = {}
    try:
        for name, checksum in shard:
            info = _payload_stat(root / name)
            stamps[name] = _pack_payload_stamp(info)
            work.append((name, checksum, info.st_size))
    except Exception as exc:
        error = type(exc).__name__ + ': ' + str(exc)
    total = sum(item[2] for item in work)
    if same_layout:
        # Bound setup traffic even at high rank counts. Each round doubles
        # the possible recipients of one rank's files, with disjoint pairs.
        bits = (world.size - 1).bit_length()
        masks = (1 << i for i in range(bits-1, max(-1, bits-5), -1))
        peers = (world.rank ^ mask for mask in masks)
    else:
        # Reflections are symmetric even for odd sizes.
        axes = _repartition_axes(world.size)
        peers = ((axis - world.rank) % world.size for axis in axes)
    for peer in peers:
        if peer >= world.size or peer == world.rank:
            continue
        load = -1 if error else total
        # Request: load and smallest movable file. Reply: no transfer, request
        # work (a load), or piggyback the responder's assignment on its reply.
        if world.rank < peer:
            minimum = min((length for _, _, length in work if length), default=0)
            transport.send((load, minimum), dest=peer, tag=27127)
            reply = transport.recv(source=peer, tag=27127)
            if reply is None:
                continue
            if isinstance(reply, tuple):
                other, incoming = reply
            else:
                other = reply
        else:
            other, smallest = transport.recv(source=peer, tag=27127)
            if (min(load, other) < 0 or (load <= other and other - load <= smallest)
                    or (same_layout and abs(load-other) < 2*_MIN_VERIFY_SAVING)):
                transport.send(None, dest=peer, tag=27127)
                continue
            if load < other:
                transport.send(load, dest=peer, tag=27127)
                incoming = transport.recv(source=peer, tag=27128)
        if load > other:
            try:
                compare = not same_layout and world.size.bit_count() > 1
                outgoing, keep = _split_verification_work(work, load - other, compare=compare)
                moved = sum(row[2] for row in outgoing)
                if same_layout and min(moved, load-other-moved) < _MIN_VERIFY_SAVING:
                    outgoing = []
                else:
                    work = keep
                for name, _, length in outgoing:
                    stamps.pop(name, None)
                    total -= length
            except Exception as exc:
                error = type(exc).__name__ + ': ' + str(exc)
                outgoing = []
            if world.rank < peer:
                transport.send(outgoing, dest=peer, tag=27128)
            else:
                transport.send((load, outgoing) if outgoing else None, dest=peer, tag=27127)
        else:
            try:
                for name, checksum, length in incoming:
                    if (type(length) is not int or length <= 0 or not name
                            or Path(name).name != name or name in ('.', '..', 'complete.json')
                            or not isinstance(checksum, bytes) or len(checksum) != 32):
                        raise ValueError('invalid checkpoint verification assignment')
                    work.append((name, checksum.hex(), length))
                    total += length
                if total >= other:
                    raise ValueError('checkpoint verification transfer exceeds load gap')
            except Exception as exc:
                error = type(exc).__name__ + ': ' + str(exc)
    # All readers are still in the assignment protocol here. Later local
    # validation failures may prevent some of them from entering _verify_shard.
    from ._checkpoint_sha import cooperate
    result = _VerificationShard(work, stamps)
    result.verified, error = cooperate(world, root, work, stamps, error)
    return result, error


def _group_shard(root, locator, metadata, context, transport=None, size=None):
    """Keep local work first, then lend only blocks above the global ceiling."""
    local = context.solver_comm
    prior = _signature_groups(metadata['signature'])
    gid = context.group_id
    old = prior[gid]
    if size is None:
        size = local.size
    limit = (metadata['ranks'] + size - 1) // size
    count = min(len(old['ranks']), local.size * limit)
    shard, (error, available) = _check_group_blocks(root, locator, metadata, local, old, 0, count, 0)
    if old['name'] != context.group.name or old.get('role', 'material') != context.group.role:
        error = 'checkpoint block group differs'
    # A full rank can neither help nor receive results unless it leads an overloaded group.
    overloaded = len(old['ranks']) > local.size * limit
    if size == local.size:
        return shard, (error, available)
    if (overloaded and local.rank != 0) or (not overloaded and local.rank + (limit - 1) * local.size < count):
        return shard, (error, available)

    groups = _plan_groups(context.plan)
    # Each group only lends or borrows. Both ends visit transfers in the same order.
    for owner, helper, start, slot, length in _verification_loans(groups, prior, limit):
        if gid != helper and gid != owner:
            continue
        rotation = slot % len(_rank_ids(groups[helper]))
        if gid == helper:
            extra, result = _check_group_blocks(root, locator, metadata, local, prior[owner],
                                                start, length, rotation)
            shard.extend(extra)
            if local.rank == rotation:
                transport.send((owner, start, length, result), dest=_rank_ids(groups[owner])[0], tag=27126)
        elif local.rank == 0:
            source = _rank_ids(groups[helper])[rotation]
            packet = transport.recv(source=source, tag=27126)
            try:
                target, offset, n, (failure, families) = packet
                if (target, offset, n) != (owner, start, length):
                    raise ValueError('checkpoint helper range differs')
                error = error or failure
                available = available.intersection(families)
            except (TypeError, ValueError) as exc:
                # Keep receiving later intervals before the group broadcasts the failure.
                error = error or f'invalid checkpoint helper report: {exc}'
    return shard, (error, available)


def _check_group_blocks(root, locator, metadata, local, old, start, count, rotation):
    """Reduce just the active, possibly wrapped, solver ranks for one interval."""
    index = (local.rank - rotation) % local.size
    active = min(count, local.size)
    if index >= active:
        return [], (None, frozenset())
    shard, available, error = [], frozenset(), None
    try:
        assigned = old['ranks'][start + index:start + count:local.size]
        if assigned:
            with (root / 'complete.json').open('rb', buffering=0) as source:
                ranges = local_ranges(source, locator, local.rank, local.size, metadata['ranks'],
                                      assigned=assigned)
                if len(ranges) != len(assigned) or any(row[0] != owner for row, owner in zip(ranges, assigned)):
                    raise ValueError('checkpoint range assignment differs')
                shard = load_ranges(source, ranges, locator[1])
        names = {name for name, _ in shard}
        rows = metadata.get('pack_ranges', {}).get(old.get('name'))
        if rows:
            field = old['role'] == 'field'
            filename = _field_pack_name if field else _group_file
            if all(filename(owner) in names for i, owner in
                   zip(range(start+index, start+count, local.size), assigned)
                   if _pack_bounds(rows, i, len(old['ranks']))[0] == i):
                available = frozenset(('field-pack' if field else 'electronic-group',))
        elif old.get('role') == 'field' and metadata.get('field_pack_width'):
            if all(_field_pack_name(owner) in names for i, owner in
                   zip(range(start+index, start+count, local.size), assigned) if i % _FIELD_WIDTH == 0):
                available = frozenset(('field-pack',))
        elif old.get('role') == 'field':
            available = frozenset(stem for stem in ('field', 'field-spatial')
                                  if all(f'{stem}-{owner}.bin' in names for owner in assigned))
        else:
            if metadata.get('electronic_groups') and len(old['ranks']) > 1:
                # Helpers without the leader are neutral in the coverage intersection.
                leader = old['ranks'][0]
                if leader not in assigned or _group_file(leader) in names:
                    available = frozenset(('electronic-group',))
            else:
                available = _group_coverage(names.__contains__, (), dict(old, ranks=assigned))
    except Exception as exc:
        error = type(exc).__name__ + ': ' + str(exc)
    # Drain the tree even on a failed read, then reuse the donor broadcast for the result.
    stride = 1
    while stride < active:
        if index & stride:
            local.send((error, available), dest=(local.rank - stride) % local.size, tag=27125)
            break
        child = index + stride
        if child < active:
            other_error, other = local.recv(source=(child + rotation) % local.size, tag=27125)
            error = error or other_error
            available = available.intersection(other)
        stride *= 2
    return shard, (error, available)


def _receive_group_donor(world, transport, context, metadata, reports, checked=None):
    local = context.solver_comm
    payload = failure = None
    if world.rank == 0:
        groups = _signature_groups(metadata['signature'])
        for destination, prior in zip(_plan_groups(context.plan), groups, strict=True):
            leader = _rank_ids(destination)[0]
            report = None
            if failure is None:
                try:
                    report = reports(destination, prior)
                except Exception as exc:
                    failure = type(exc).__name__ + ': ' + str(exc)
            # Every leader must receive exactly one message even after a late read failure.
            if leader == 0:
                payload = (failure, report)
            else:
                transport.send((failure, report), dest=leader, tag=27120)
    elif local.rank == 0:
        payload = transport.recv(source=0, tag=27120)
    if local.rank == 0 and checked is not None and not payload[0]:
        check_error, coverage = checked
        payload = (check_error, (payload[1][0], coverage))
    # Rank zero may be a nonleader whose group already received a valid report.
    # Drain its broadcast before reporting a later failure in the verification vote.
    error, report = local.bcast(payload, root=0)
    if failure or error:
        raise ValueError(failure or error)
    body, coverage = report
    group = context.group
    if body['group'] != group.name or _rank_ids(group)[local.rank] != world.rank:
        raise ValueError('checkpoint donor destination differs')
    groups = _signature_groups(metadata['signature'])
    old = (groups[context.group_id] if hasattr(context, 'group_id') else
           next(g for g in groups if g['name'] == group.name))
    if old['name'] != group.name:
        raise ValueError('checkpoint donor group differs')
    ranks = old['ranks']
    source = _donor_rank(ranks, group.role, local.rank)
    return dict(body, rank=source), coverage


def _distribute_manifest(world, root, repartition, signature=None, transport=None, context=None, scratch=None):
    """Build one destination packet at a time. Propagate errors before the verification vote."""
    if transport is None:
        transport = world
    with ExitStack() as stack:
        header = reports = None
        if world.rank == 0:
            try:
                index = FileIndex(stack)
                metadata, token = read_index(root, index, repartition, distributed=True)
                if 'pack_ranges' in metadata:
                    index.pack_names = set()
                metadata.pop('_directory_summary', None)
                metadata.pop('_field_scratch', None)
                if repartition and scratch is not None and metadata.get('field_pack_width'):
                    # Publish the one shared staging directory in the existing header.
                    import tempfile
                    metadata['_field_scratch'] = scratch.enter_context(tempfile.TemporaryDirectory(
                        prefix='.salmonpy-field-', dir=root.parent, ignore_cleanup_errors=True))
                plan = getattr(context, 'plan', None) if hasattr(context, 'solver_comm') else None
                if index.range_base is not None:
                    metadata['_directory_summary'] = index.distributed_directory(
                        root, metadata['ranks'], repartition and plan is None)
                else:
                    index.check_directory(root, metadata['ranks'], reading=True)
                    index.assign(world.size)
                if index.pack_names is not None:
                    saved_groups = metadata['compatibility']['groups']
                    _inspect_pack_ranges(root, dict(metadata, files=index.pack_names), saved_groups, split_only=True)
                    if repartition and _signature_groups(metadata['signature']) != saved_groups:
                        raise ValueError('checkpoint pack groups differ')
                current = signature.plan.view() if isinstance(signature, _LiveSignature) else signature
                donors = _partition_compatibility(metadata, world.size, repartition, current, plan=plan)
                if donors is not None:
                    # Bind root's validated mapping to the exact live signature.
                    metadata['_live_digest'] = _live_token(signature, world.rank)
                    if plan is not None:
                        reports = _group_donors(context, metadata, donors, index if index.range_base is None else None)
                    else:
                        groups = _signature_groups(metadata['signature'])
                        fields = _field_coverage(index, groups, metadata.get('field_pack_width'), metadata.get('pack_ranges'))
                        coverage = {g['name']: _group_coverage(index.contains, fields, g, metadata.get('pack_ranges')) for g in groups}
                locator = None if index.range_base is None else (index.range_base, index.stamp)
                header = (None, token, metadata, locator, donors is not None, reports is not None)
            except Exception as exc:
                header = (type(exc).__name__ + ': ' + str(exc), None, None, None, False, False)
        if world.size > 1:
            header = world.bcast(header, root=0)
        error, token, metadata, locator, has_donors, grouped = header
        if error:
            raise ValueError(error)
        if locator is not None and (not has_donors or grouped):
            packet = [None, []]
        elif world.rank == 0:
            # Writer last: a late index failure must also reject the writer's admission.
            for rank in range(world.size - 1, -1, -1):
                packet = None
                if not error:
                    try:
                        packet = index.packet(rank) if locator is None else [None, []]
                        if donors is not None and not grouped:
                            participants, mapping = donors
                            previous = participants(mapping[rank])
                            packet.append(previous)
                            packet.append(coverage[previous['group']])
                    except Exception as exc:
                        error = type(exc).__name__ + ': ' + str(exc)
                if rank:
                    transport.send((error, packet), dest=rank, tag=27114)
        else:
            error, packet = transport.recv(source=0, tag=27114)
        # Drain group broadcasts even if a legacy packet failed late.
        if grouped:
            checked = None
            if locator is not None:
                shard, checked = _group_shard(root, locator, metadata, context, transport, world.size)
                shard, error = _balance_verification_bytes(world, transport, root, shard)
            donor = _receive_group_donor(world, transport, context, metadata, reports, checked)
            if not error:
                packet.extend(donor)
        if error:
            raise ValueError(error)
    # Reject local outliers only after all point-to-point and group traffic drains.
    if has_donors and world.rank != 0 and _live_token(signature, world.rank) != metadata['_live_digest']:
        raise ValueError('checkpoint repartition signature differs from rank zero')
    packed, names, *previous = packet
    if locator is None and not isinstance(packed, dict):
        shard = [(name, checksum.hex()) for name, checksum in packed]
    elif not grouped or locator is None:
        assigned = range(world.rank, metadata['ranks'], world.size)
        with ExitStack() as handles:
            source = root
            if locator is None:
                ranges = packed['ranges']
            elif not assigned:
                ranges = []
            else:
                # A 96-byte slot should not prefetch an entire unrelated buffer.
                source = handles.enter_context((root / 'complete.json').open('rb', buffering=0))
                ranges = local_ranges(source, locator, world.rank, world.size, metadata['ranks'])
            if len(ranges) != len(assigned) or any(row[0] != old for row, old in zip(ranges, assigned)):
                raise ValueError('checkpoint range assignment differs')
            shard = load_ranges(source, ranges, locator[1] if locator else None) if ranges else []
        if not repartition:
            names = [name for name, _ in shard if name.startswith(('worker-', 'electronic-', 'field-'))]
    if previous:
        participant, coverage = previous
        metadata = dict(metadata, _donor_coverage=coverage, compatibility={'participants': {participant['rank']: participant}})
    elif not repartition:
        metadata = dict(metadata, files=names)
    return metadata, token, shard, None


def _verification_manifest(world, root, repartition, signature=None, transport=None,
                           context=None, scratch=None):
    """Keep logical ownership local but balance the same-layout hash pass."""
    if transport is None:
        transport = world
    if repartition or world.size == 1:
        return _distribute_manifest(world, root, repartition, signature, transport, context, scratch)
    error = None
    try:
        metadata, token, shard, inventory = _distribute_manifest(
            world, root, False, signature, transport, context, scratch)
    except Exception as exc:
        # A local range failure must not strand peers in the assignment
        # exchange. Advertise a negative load until the existing error vote.
        error = str(exc) or type(exc).__name__
        shard = ()
    shard, error = _balance_verification_bytes(
        world, transport, root, shard, same_layout=True, error=error)
    if error:
        raise ValueError(error)
    return metadata, token, shard, inventory


def _read_direct_manifest(root):
    path = root / 'complete.json'
    raw = path.read_bytes()
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError('duplicate checkpoint manifest key')
        return result
    manifest = json.loads(raw.decode('utf-8'), object_pairs_hook=unique)
    if not isinstance(manifest, dict) or manifest.get('schema') != 'salmonpy.native-direct/4':
        raise ValueError('checkpoint input/library/topology mismatch: expected salmonpy.native-direct/4')
    from .checkpointing import _decode_disk_compatibility
    _decode_disk_compatibility(manifest)
    return manifest, raw


def _require_direct_index_files(files, ranks):
    if not isinstance(files, dict) or 'frames.json' not in files or not rank_indexes_present(files.__contains__, ranks):
        raise ValueError('missing rank checkpoint or frames.json')


def _compatibility(world, coupled, *, restore, saved=None, available_files=None, protected=False, root_only=False, group_archive=False, field_archive=False, pack_ranges=None, save_topology=None):
    """Solver-specific admission adapted onto the public metadata validator."""
    from dataclasses import asdict
    from salmonpy.checkpointing import CheckpointCapability, check_checkpoint_compatibility
    from salmonpy.sbe import SBEState
    from salmonpy.ld import LDState

    def component(state, *, symbol=None, native_format=None, ranks=1):
        if getattr(state,'closed',False) or getattr(state,'failed',False):
            raise ValueError('checkpoint capability requires a live state')
        if restore and not protected and getattr(state,'steps',getattr(state,'step_index',0))!=0:
            raise ValueError('checkpoint compatibility requires a fresh unadvanced state')
        if symbol is not None:
            if not callable(getattr(state.lib,symbol,None)):
                raise ValueError('missing native checkpoint capability '+symbol)
            return CheckpointCapability(native_format,('save','restore'),
                getattr(state,'checkpoint_decomposition',None))
        if getattr(state,'checkpoint_protocol',None)=='salmonpy.direct-state/1':
            if not callable(getattr(state,'checkpoint',None)):
                raise ValueError('missing direct checkpoint capability')
            declared=getattr(state,'checkpoint_capability',None)
            if declared is not None:
                return declared if isinstance(declared,CheckpointCapability) else CheckpointCapability.from_dict(declared)
            return CheckpointCapability(getattr(state,'checkpoint_format',None),
                getattr(state,'checkpoint_modes',None),getattr(state,'checkpoint_decomposition',None))
        raw=getattr(state,'_raw',None)
        if not isinstance(raw,(SBEState,LDState)):
            raise ValueError('backend has no declared direct checkpoint capability; snapshot may require replay')
        if not callable(getattr(raw,'snapshot',None)) or not callable(getattr(raw,'restore',None)):
            raise ValueError('snapshot/restore capability required')
        if restore and not protected and raw._steps!=0:
            raise ValueError('checkpoint compatibility requires a fresh snapshot state')
        if ranks!=1:
            raise ValueError('snapshot checkpoint capability requires one rank per group')
        return CheckpointCapability('salmonpy.'+raw._snapshot_kind+'-snapshot/1',('save','restore'),(1,))

    error=None;groups=None;group=None;field=None;states={};required=[]
    try:
        r=coupled.response;c=r.context
        if getattr(r,'failed',False):
            raise ValueError('checkpoint capability unavailable after session failure')
        if restore and not protected and (getattr(coupled,'step_index',0)!=0 or getattr(r,'step_index',0)!=0):
            raise ValueError('checkpoint compatibility requires a fresh unadvanced session')
        if save_topology is not None:
            groups = save_topology
        else:
            c.plan.validate(world.size)
            groups=[asdict(g) for g in _plan_groups(c.plan)]
        group=c.group.name
        if world.rank not in _rank_ids(c.group) or set(r.states)!=set(c.group.point_ids):
            raise ValueError('checkpoint compatibility ownership differs from plan')
        ranks=len(_rank_ids(c.group))
        if (coupled.field is not None)!=(c.group.role=='field'):
            raise ValueError('checkpoint compatibility field role differs')
        if coupled.field is not None:
            field=(component(coupled.field, ranks=ranks)
                   if getattr(coupled.field, 'checkpoint_protocol', None) == 'salmonpy.direct-state/1'
                   else component(coupled.field,symbol='sp_eh_checkpoint',native_format='salmonpy.eh-native/1',ranks=ranks))
            if field_archive:
                ordinal = c.solver_comm.rank
                rows = (pack_ranges or {}).get(c.group.name)
                if _pack_bounds(rows, ordinal, len(_rank_ids(c.group)), True)[0] == ordinal:
                    required.append(_field_pack_name(world.rank))
            else:
                required.append(f'field-{world.rank}.bin')
        for point,state in r.states.items():
            if hasattr(state,'native'):
                states[point]=component(state,symbol='sp_tddft_checkpoint',native_format='salmonpy.tddft-native/2',ranks=ranks)
                required.append(_state_filename(r,point,world.rank))
            else:
                states[point]=component(state,ranks=ranks)
                if getattr(state,'checkpoint_protocol',None)=='salmonpy.direct-state/1':
                    required.append(_state_filename(r,point,world.rank))
        if group_archive and available_files is not None:
            owners = _rank_ids(c.group)
            rows = (pack_ranges or {}).get(c.group.name)
            leader = owners[_pack_bounds(rows, c.solver_comm.rank, len(owners))[0]]
            required = [_group_file(leader)] if leader == world.rank else []
        elif available_files is not None and _pack_name(world.rank) in available_files:
            if len(required) < 2 or field is not None:
                raise ValueError('unexpected electronic checkpoint archive')
            required = [_pack_name(world.rank)]
    except Exception as exc:
        error=str(exc)
    return check_checkpoint_compatibility(world,groups,group=group,field=field,states=states,
        operation='restore' if restore else 'save',saved=saved,local_error=error,
        required_files=required if available_files is not None else (),available_files=available_files,
        _root_only=root_only, _context=coupled.response.context)


class _SnapshotCandidate:
    """Detached endpoint-model state; no original handle is restored in place."""
    def __init__(self, state, item, step, A, owner_plan):
        self.original = state
        self.item = item
        self.step = step
        self.A = A
        self.owner_plan = owner_plan
        self.raw = None
        self.state = None

    def stage(self):
        from copy import copy
        from salmonpy.sbe import SBEState
        raw = self.original._raw
        if isinstance(raw, SBEState):
            self.raw = raw._initial.new_state(dt=raw.dt,time0=raw._time0,execution_mode=raw.execution_mode)
        else:
            self.raw = raw._material.new_state(dt=raw.dt,initial_field=raw.config.initial_field,execution_mode=raw.execution_mode)
        token = raw.snapshot()
        item = self.item
        payload = tuple((n,tuple(shape),dtype,order,bytes.fromhex(hexdata))
                        for n,shape,dtype,order,hexdata in item['data'])
        self.raw.restore(replace(token,step_index=item['step'],time=item['time'],
            _settings=item['settings'],_data=payload,_integrity=item['integrity']))
        if self.raw._steps != self.step:
            raise ValueError('snapshot checkpoint clock differs')
        if isinstance(raw,SBEState) and not np.array_equal(self.raw._A,self.A):
            raise ValueError('snapshot A differs from response history')
        self.state = copy(self.original)
        self.state._raw = self.raw
        self.state._steps = self.step
        from .material_response import _StepAdapter
        self.new_adapter = _StepAdapter(self.state)
        self.new_adapter.A = self.A
        for index, old in enumerate(self.owner_plan):
            if old is raw:
                self.owner_plan[index] = self.raw
                break
        else:
            raise ValueError('snapshot state has no matching live owner')
        return self

    def discard(self):
        if self.raw is not None:
            self.raw.close()


def _restore_protected(world,coupled,root,data,compatibility,verification,history=None,*,source_rank=None,field_shards=None,tile_history=None,electronic_shards=None,electronic_source_layouts=None,electronic_root=None,field_root=None):
    """Stage all numerical and Python state before publishing any live owner.

    Native publication may allocate; fatal native/process/MPI failures are outside
    handled-exception recovery. There is no archive I/O after the ready vote.
    """
    from copy import copy
    from salmonpy._native_checkpoint import NativeRestoreCandidate
    from salmonpy.checkpointing import CheckpointState, restore_checkpoint
    from salmonpy.materials import _EndpointState
    from salmonpy.material_response import _StepAdapter
    from salmonpy.sbe import SBEState
    from salmonpy.ld import LDState
    r=coupled.response;field=coupled.field
    field_steps = getattr(coupled, 'field_steps', 1)
    participant=compatibility['participants'][world.rank]
    electronic_root = root if electronic_root is None else electronic_root
    source_rank = world.rank if source_rank is None else source_rank
    from contextlib import ExitStack
    import tempfile
    temporary = ExitStack()
    error=None;field_target=None;targets={};native=[];snapshots=[];updates=[];owners={}
    try:
        step=data['step']
        field_step = step * field_steps
        if hasattr(coupled, '_prepare_history'):
            n, current, previous, initial = coupled._prepare_history(
                data['scheduler_history'], response_step=step, field_step=field_step)
            if field is not None:
                if not np.array_equal(current, np.asarray(data['J'])):
                    raise ValueError('saved scheduler current differs from coupled current')
                updates.extend(((coupled, 'J', current), (coupled, '_previous_J', previous),
                                (coupled, '_initial_E', initial),
                                (coupled, 'field_current', current.copy())))
        J=_material_values(r, data, np.array(data['J'],dtype=float,copy=True))
        response_A=np.array(data['response_A'],dtype=float,copy=True)
        states=dict(r.states);adapters=dict(r._adapters)
        if field is not None:
            symbol = 'sp_eh_checkpoint'
            field_root = root if field_root is None else field_root
            path = field_root / f'field-{source_rank}.bin'
            if getattr(field, 'checkpoint_protocol', None) == 'salmonpy.direct-state/1':
                if field_shards is None:
                    candidate = field.restore_candidate(path, expected_step=field_step,
                        expected_A=data['field_A'], expected_E=data['field_E'])
                else:
                    candidate = field.repartition_candidate([field_root / name for name in field_shards],
                        expected_step=field_step, expected_A=data['field_A'], expected_E=data['field_E'])
                    if tile_history is not None:
                        candidate.tile_history = tile_history
            else:
                if field_shards is not None:
                    directory = Path(temporary.enter_context(tempfile.TemporaryDirectory(
                        prefix='salmonpy-field-repartition-', ignore_cleanup_errors=True)))
                    path = directory / 'shards.txt'
                    path.write_text(str(len(field_shards)) + '\n' + '\n'.join(str(field_root / name) for name in field_shards) + '\n', encoding='utf-8')
                    symbol = 'sp_eh_spatial_checkpoint'
                candidate = NativeRestoreCandidate(field, symbol, path)
            native.append(candidate)
            field_target=CheckpointTarget(participant['field'],stage_restore=candidate.stage,
                discard_restore=lambda unused,candidate=candidate:candidate.discard())
            updates.extend(((field,'A',_accepted_port(field, data, 'field_A')),
                            (field,'E',_accepted_port(field, data, 'field_E')),(field,'step_index',field_step)))
        offsets = _point_offsets(r, data) if r.states else {}
        for point,state in r.states.items():
            A=material_endpoint(state, response_A[offsets[point]]).copy()
            adapter=r._adapters[point]
            if type(adapter) is not _StepAdapter:
                raise ValueError('protected native sample requires endpoint response adapters')
            if hasattr(state,'native'):
                symbol = 'sp_tddft_checkpoint'
                path = electronic_root / _state_filename(r, point, source_rank)
                if electronic_shards and point in electronic_shards:
                    directory = Path(temporary.enter_context(tempfile.TemporaryDirectory(
                        prefix='salmonpy-electronic-repartition-', ignore_cleanup_errors=True)))
                    path = directory / 'shards.txt'
                    shards = electronic_shards[point]
                    path.write_text(str(len(shards)) + '\n' + '\n'.join(str(electronic_root / name) for name in shards) + '\n', encoding='utf-8')
                    symbol = 'sp_tddft_repartition_checkpoint'
                candidate=NativeRestoreCandidate(state,symbol,path)
                updates.extend(((state,'steps',step),(state,'A',A)))
                if 'current' in data['states'][str(point)] and hasattr(state,'current'):
                    updates.append((state,'current',np.array(data['states'][str(point)]['current'],dtype=float)))
                native.append(candidate)
            elif getattr(state,'checkpoint_protocol',None)=='salmonpy.direct-state/1':
                symbol = 'sp_fast_hse_checkpoint'
                path = electronic_root / _state_filename(r, point, source_rank)
                if electronic_shards and point in electronic_shards:
                    directory = Path(temporary.enter_context(tempfile.TemporaryDirectory(
                        prefix='salmonpy-hse-repartition-', ignore_cleanup_errors=True)))
                    path = directory / 'shards.txt'
                    layout = electronic_source_layouts[point]
                    header = str(len(electronic_shards[point])) + ' ' + ' '.join(str(n) for n in layout)
                    path.write_text(header + '\n' + '\n'.join(
                        str(electronic_root / name) for name in electronic_shards[point]) + '\n', encoding='utf-8')
                    symbol = 'sp_fast_hse_repartition_checkpoint'
                current = np.array(data['states'][str(point)]['current'],dtype=float)
                candidate = NativeRestoreCandidate(state, symbol, path, expected_endpoint=(step, A, current))
                updates.extend(((state,'steps',step),(state,'A',A),
                    (state,'current',current),(state,'energy',None)))
                native.append(candidate)
            else:
                if not isinstance(state,_EndpointState) or not isinstance(state._raw,(SBEState,LDState)):
                    raise ValueError('protected snapshot requires an owned built-in endpoint state')
                prepared=state._prepared
                if id(prepared) not in owners:
                    owners[id(prepared)]=(prepared,list(prepared.live))
                candidate=_SnapshotCandidate(state,data['states'][str(point)],step,A,owners[id(prepared)][1])
                snapshots.append((point,candidate))
            targets[point]=CheckpointTarget(participant['states'][str(point)],stage_restore=candidate.stage,
                discard_restore=lambda unused,candidate=candidate:candidate.discard())
            if not isinstance(candidate, _SnapshotCandidate):
                replacement = copy(adapter)
                replacement.A = A
                adapters[point]=replacement
        response_A = _material_values(r, data, response_A)
        holder=CheckpointState(field=field,states=r.states)
        validation=verification
    except Exception as exc:
        error=type(exc).__name__+': '+str(exc)
    # Admission also agrees local preparation/protocol errors; no old ABI fallback.
    try:
        restore_checkpoint(world,compatibility['groups'],group=r.context.group.name,live=holder if error is None else None,
            field=field_target,states=targets,saved=compatibility.get('_saved_digest', compatibility),
            local_error=error, _root_only=True, _context=r.context)
    finally:
        temporary.close()
    # Snapshot-dependent bindings are constructed by the stage callbacks, before
    # their global ready vote. These assignments invoke no user/backend callbacks.
    for point,candidate in snapshots:
        states[point]=candidate.state
        adapters[point]=candidate.new_adapter
    publication_error=None
    try:
        for candidate in native:
            candidate.publish()
    except Exception as exc:
        # The failed candidate may be partially installed. Revoke publication
        # for the rest of this local batch before communicating the failure.
        # Do not discard or release owners with unknown native state here.
        for pending in native:
            if isinstance(pending, NativeRestoreCandidate):
                pending.ready = False
        publication_error=type(exc).__name__+': '+str(exc)
    failures=world.allgather(publication_error)
    if any(failures):
        r.failed=True
        raise RuntimeFailure('native publication failed after ready vote; original preservation is not guaranteed: '+str(failures))
    for owner,name,value in updates:
        setattr(owner,name,value)
    for prepared,planned in owners.values():
        prepared.live=planned
    r.states=states;r._adapters=adapters
    coupled.step_index=r.step_index=step
    coupled.J=J;r._A=response_A
    coupled.checkpoint_validation=validation
    coupled.checkpoint_frames=history
    cleanup=[]
    for point,candidate in snapshots:
        try:candidate.original.close()
        except Exception as exc:cleanup.append((str(point),type(exc).__name__+': '+str(exc)))
    coupled.checkpoint_cleanup_errors=world.allgather(cleanup)
    return step


def _agree_checkpoint(world, transport, error, token=None, *, policy=None, identity=None,
                      summary=None, expected=None):
    """Reduce a checkpoint vote in rank order. Drain later children after a rejection."""
    rank = world.rank
    failure = f'rank={rank}: {error}' if error else None
    key = (policy, token, identity, expected)
    total = summary
    if (expected is None) != (summary is None) and failure is None:
        failure = f'rank={rank}: missing checkpoint inventory summary'
    span = 1
    while span < world.size:
        if rank & span:
            transport.send((rank, min(span, world.size - rank), failure,
                            None if failure else key, None if failure else total),
                           dest=rank - span, tag=27119)
            break
        child = rank + span
        if child < world.size:
            packet = transport.recv(source=child, tag=27119)
            if failure is None:
                try:
                    origin, count, reason, other, partial = packet
                    if (type(origin) is not int or origin != child or type(count) is not int
                            or count != min(span, world.size - child)):
                        raise ValueError('checkpoint vote range differs')
                    if reason:
                        failure = reason
                    elif key != other:
                        labels = ('policies differ', 'manifests differ', 'identity differs',
                                  'directory summaries differ')
                        label = next(labels[i] for i in range(4) if key[i] != other[i])
                        failure = f'checkpoint {label} across ranks {rank} and {child}'
                    elif total is not None:
                        n, frames, digest = partial
                        total = (total[0] + n, total[1] + frames, (total[2] + digest) % (1 << 256))
                    elif partial is not None:
                        raise ValueError('unexpected checkpoint inventory summary')
                except Exception as exc:
                    failure = f'rank={child}: {type(exc).__name__}: {exc}'
        span *= 2
    if rank == 0 and failure is None and expected is not None:
        try:
            verify_inventory_summary(expected, (total,))
        except ValueError as exc:
            failure = str(exc)
    if world.size > 1:
        failure = world.bcast(failure, root=0)
    if failure is not None:
        raise ValueError(failure)


def _checkpoint_failure(world, transport, error):
    """Vote with one int64. Use the existing tree to identify the first failure."""
    if error == '':
        error = 'unspecified checkpoint error'
    if world.size == 1:
        return None if error is None else f'rank=0: {error}'
    if hasattr(world, 'Allreduce'):
        failures = np.empty(1, dtype=np.int64)
        world.Allreduce(np.array([error is not None], dtype=np.int64), failures)
        if not failures[0]:
            return None
    try:
        _agree_checkpoint(world, transport, error)
    except ValueError as exc:
        return str(exc)
    return None


class _ValidationReports(list):
    """JSON array view over two unsigned 64-bit counters in communicator order."""
    def __init__(self, counts):
        self.counts = counts

    def __len__(self):
        return len(self.counts)

    def __eq__(self, other):
        if not isinstance(other, list):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other))

    def __ne__(self, other):
        return not self == other

    def copy(self):
        return list(self)

    def __getitem__(self, rank):
        if isinstance(rank, slice):
            return [self[i] for i in range(*rank.indices(len(self)))]
        files, size = self.counts[rank]
        return {'rank': rank if rank >= 0 else len(self) + rank,
                'files_checked': int(files), 'bytes_checked': int(size)}

    def __iter__(self):
        for rank in range(len(self)):
            yield self[rank]


def _report_buffers(world, verification):
    """Prepare before the verification vote so allocation errors reject all ranks."""
    if world.size == 1 or not hasattr(world, 'Gather'):
        return None
    if verification['rank'] != world.rank:
        raise ValueError('checkpoint verification rank differs')
    local = np.array([verification['files_checked'], verification['bytes_checked']], dtype=np.uint64)
    counts = np.empty((world.size, 2), dtype=np.uint64) if world.rank == 0 else None
    return local, counts


def _validation_reports(world, verification, buffers):
    """Only the result.json writer needs the full ordered I/O report."""
    if world.size == 1:
        return [verification]
    if buffers is None:
        reports = world.gather(verification, root=0)
    else:
        local, counts = buffers
        world.Gather(local, counts, root=0)
        reports = _ValidationReports(counts) if world.rank == 0 else None
    return reports if world.rank == 0 else [verification]


def _coupling_record(coupled, repartition):
    """Packed fields save owner rows, including on the field leader."""
    from ._direct_response import assemble
    r, field = coupled.response, coupled.field
    rows = getattr(r, '_owned_rows', None)
    arrays = {'J': coupled.J, 'response_A': r._A}
    scheduler = coupled.export_history() if hasattr(coupled, 'export_history') else None
    coordinate = (getattr(field, 'checkpoint_protocol', None) == 'salmonpy.direct-state/1'
                  and getattr(field, '_tiled', False))
    # Both packed field adapters use the same owner order as the response.
    compact_ports = hasattr(field, '_port_peers')
    if field is None:
        rows = getattr(r, '_local_rows', None)
    elif rows is not None:
        if compact_ports:
            arrays.update(field_A=field.A, field_E=field.E)
        elif repartition or coordinate:
            # Dense field adapters still use a single history donor.
            if scheduler is not None:
                arrays['initial_E'] = coupled._initial_E
                if coupled._previous_J is not None:
                    arrays['J_preceding'] = coupled._previous_J
            full = assemble(r, arrays)
            if r.context.is_leader:
                arrays = full
                rows = None
    data = {'step': coupled.step_index, 'J': arrays['J'].tolist(),
            'response_A': arrays['response_A'].tolist(), 'states': {}}
    if rows is not None:
        data['coupling_rows'] = rows.tolist()
        if compact_ports:
            data['field_port_rows'] = data['coupling_rows']
            if repartition or coordinate:
                data['field_history_shard'] = 1
    if scheduler is not None:
        if field is not None:
            scheduler['J_accepted'] = data['J']
            for name in ('initial_E', 'J_preceding'):
                if name in arrays:
                    scheduler[name] = arrays[name].tolist()
        data['scheduler_history'] = scheduler
    return data, arrays


def _check_restored_worker(state, step, saved):
    # Direct restore already changed the native owner. Never overwrite its A/c.
    if (state.steps != step or not np.array_equal(state.A, saved['A'])
            or not np.array_equal(state.current, saved['current'])):
        if hasattr(state, '_failed'):
            state._failed = True
        else:
            state.failed = True
        raise ValueError('worker checkpoint step, A/c or current differs from saved record')


def _check_material_A(state, data, point, index):
    saved = np.asarray(data['states'][str(point)]['A'], dtype=float)
    expected = material_endpoint(state, np.asarray(data['response_A'][index]))
    if saved.shape != (3,) or not np.isfinite(saved).all() or not np.array_equal(saved, expected):
        raise ValueError('checkpoint material A differs from response history')


def _validate_saved_currents(response, rows, *arrays):
    """Check the invariant subspace without writing into any checkpoint vector."""
    projectors = getattr(response, '_current_projectors', None)
    if not projectors:
        return
    points = response.context.plan.point_ids
    for index, row in enumerate(range(len(points)) if rows is None else rows):
        matrix = projectors.get(points[row])
        if matrix is None:
            continue
        for array in arrays:
            if array is not None:
                _validate_current(matrix, array[index])


def _validate_current(matrix, v):
    from ._hse_geometry import validate_current_projector
    p = validate_current_projector(matrix)
    if not np.isfinite(v).all() or np.any(v[np.all(p == 0, axis=1)] != 0):
        raise ValueError('checkpoint current violates material symmetry')
    magnitude = np.max(abs(v))
    if magnitude:
        scaled = v / magnitude
        if np.max(abs(p @ scaled - scaled)) > 1e-10:
            raise ValueError('checkpoint current violates material symmetry')


def _check_coupling_vectors(data, response, count, *, repartition=False):
    """Validate the exact plan rows before indexing compact vectors."""
    rows = getattr(response, '_owned_rows', None)
    local = 'coupling_rows' in data
    if local:
        expected = rows if rows is not None else getattr(response, '_local_rows', None)
        saved = data['coupling_rows']
        if (expected is None or (rows is None and not len(expected)) or (rows is not None and repartition)
                or not isinstance(saved, list) or len(saved) != len(expected)
                or any(type(i) is not int or not 0 <= i < count or i != j
                       for i, j in zip(saved, expected))):
            raise ValueError('checkpoint coupling rows differ from owner')
        count = len(saved)
    for name in ('J', 'response_A'):
        values = np.asarray(data[name], dtype=float)
        if count == 0 and values.shape == (0,):
            values = values.reshape(0, 3)
        if values.shape != (count, 3) or not np.isfinite(values).all():
            raise ValueError('invalid checkpoint coupling arrays')
        if name == 'J':
            _validate_saved_currents(response, saved if local else None, values)
        data[name] = values if local or rows is None else values[rows]


def _check_field_vectors(data, field, count):
    if 'field_port_rows' in data:
        rows = data['field_port_rows']
        if (not hasattr(field, '_port_peers') or not isinstance(rows, list)
                or rows != data.get('coupling_rows') or rows != field.current_rows.tolist()
                or any(type(row) is not int or not 0 <= row < count for row in rows)):
            raise ValueError('checkpoint field port ownership differs')
        count = len(rows)
    for name in ('field_A', 'field_E'):
        values = np.asarray(data[name], dtype=float)
        if count == 0 and values.shape == (0,):
            continue
        if values.shape != (count, 3) or not np.isfinite(values).all():
            raise ValueError('invalid checkpoint field arrays')


def _accepted_port(field, data, name):
    values = np.asarray(data[name], dtype=float).reshape(-1, 3)
    if hasattr(field, '_port_peers') and 'field_port_rows' not in data:
        return values[field.current_rows]
    return values.copy()


def _material_values(response, data, values):
    return values if 'coupling_rows' in data else local_material_rows(response, values)


def _point_offsets(response, data):
    points = (response.context.group.point_ids if 'coupling_rows' in data
              else response.context.plan.point_ids)
    return {point: i for i, point in enumerate(points)}


def checkpoint(world, coupled, directory, signature, *, restore=False, frames=None, protected=True,
               repartition=False, restore_before=None):
    with ExitStack() as scratch:
        return _checkpoint(world, coupled, directory, signature, restore, frames, protected, repartition,
                           scratch, restore_before=restore_before)


def _checkpoint(world, coupled, directory, signature, restore, frames, protected, repartition, scratch, *, scheduled=None, pack_cuts=None, restore_before=None):
    from ._direct_response import local_frame
    from ._checkpoint_frames import CheckpointHistory, FrameFiles
    from ._checkpoint_frames import frame_header, history_index, checked_samples, plan_frames, read_frames, write_frames, write_index
    r = coupled.response
    transport = getattr(getattr(r, 'context', None), '_error_comm', world)
    rows = getattr(r, '_owned_rows', None)
    field = coupled.field
    root = Path(directory).resolve()
    error = None
    field_archive = group_archive = False
    field_root = root
    electronic_root = root
    source_rank = world.rank
    field_shards = None
    port_checks = {}
    tile_history = None
    electronic_shards = {}
    electronic_source_layouts = {}
    identity_digest=None
    current_identity=None
    pack_ranges = None
    plan_digest = None
    local_pack = save_topology = field_width = field_cuts = None
    try:
        if not restore and getattr(r.context, '_checkpoint_layout', None) is not None:
            from .checkpointing import _SaveTopology
            save_topology = _SaveTopology(r.context, world)
        if not restore and pack_cuts is None and _field_pack_enabled(world.size):
            # Only the manifest writer builds the sparse directory. Each field
            # writer can derive its own slice without an extra exchange.
            if world.rank == 0:
                groups = _plan_groups(r.context.plan)
                if isinstance(groups, _RegularGroups):
                    saved_field = groups.field
                elif hasattr(r.context, 'field_group'):
                    saved_field = groups[r.context.field_group]
                    if saved_field.role != 'field':
                        raise ValueError('checkpoint field group differs from saved layout')
                else:
                    saved_field = next(g for g in groups if g.role == 'field')
                if scheduled is not None and scheduled.latest is not None:
                    width, scheduled.prior_field_widths = _predict_field_width(
                        len(_rank_ids(saved_field)), scheduled.latest.field_pack_bytes,
                        scheduled.latest.prior_field_widths)
                    field_cuts = _field_cuts(scheduled.latest.field_samples, width)
                    if field_cuts or width != _FIELD_SAVE_WIDTH:
                        field_width = width
                pack_ranges = _automatic_field_ranges(saved_field, field_width, field_cuts)
                if scheduled is not None:
                    ids = _rank_ids(saved_field)
                    if pack_ranges or len(ids) > 16:
                        spans = pack_ranges[saved_field.name] if pack_ranges else [[0, len(ids), ids[0]]]
                        scheduled.field_layout = (ids, spans)
            if field is not None:
                ids = _rank_ids(r.context.group)
                ordinal = r.context.solver_comm.rank
                if ids[ordinal] != world.rank:
                    raise ValueError('checkpoint pack ordinal differs')
                first = ordinal // _FIELD_SAVE_WIDTH * _FIELD_SAVE_WIDTH
                local_pack = ids[first:first+_FIELD_SAVE_WIDTH], ordinal-first
        if pack_cuts is not None:
            if restore or scheduled is not None:
                raise ValueError('split checkpoint packs are limited to standalone saves')
            group = r.context.group
            pack_ranges = _save_pack_ranges(r.context.plan, pack_cuts, world.size,
                                            local=group if world.rank else None)
            plan_digest = digest_record(pack_cuts)
            if group.name in pack_ranges:
                ids = _rank_ids(group)
                ordinal = r.context.solver_comm.rank
                if ids[ordinal] != world.rank:
                    raise ValueError('checkpoint pack ordinal differs')
                if field is None and len(_binary_points(r)) != len(group.point_ids):
                    raise ValueError('split checkpoint requires binary points')
                for start, stop, _ in pack_ranges[group.name]:
                    if start <= ordinal < stop:
                        local_pack = ids[start:stop], ordinal-start
                        break
        if restore and world.rank == 0 and os.name == 'posix':
            # Cooperate with retirement without an extra collective.
            import fcntl
            reader = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            scratch.callback(os.close, reader)
            fcntl.flock(reader, fcntl.LOCK_SH | fcntl.LOCK_NB)
        current_identity=checkpoint_identity(coupled)
        identity_digest=None if current_identity is None else digest_record(current_identity)
        if type(restore) is not bool or type(protected) is not bool or type(repartition) is not bool:
            raise ValueError("restore and protected must be booleans")
        if not restore:
            owned = rows if field is not None else getattr(r, '_local_rows', None)
            if owned is not None:
                count = (save_topology.layout.points if save_topology is not None else
                         sum(len(group.point_ids) for group in _plan_groups(r.context.plan)))
                if (owned.ndim != 1 or owned.dtype.kind not in 'iu'
                        or np.any(owned < 0) or np.any(owned >= count)
                        or len(set(owned)) != len(owned)
                        or (field is None and len(owned) != len(r.context.group.point_ids))):
                    raise ValueError('invalid checkpoint coupling rows')
                for vector in (coupled.J, r._A):
                    if vector.shape != (len(owned), 3) or not np.isfinite(vector).all():
                        raise ValueError('invalid checkpoint coupling arrays')
        for state in r.states.values():
            if hasattr(state, 'native'):
                getattr(state.lib, 'sp_tddft_checkpoint')
            elif getattr(state,'checkpoint_protocol',None)=='salmonpy.direct-state/1' and callable(getattr(state,'checkpoint',None)):
                pass
            elif not callable(getattr(getattr(state, '_raw', None), 'snapshot', None)):
                raise ValueError('backend has no direct checkpoint capability')
        if field is not None:
            if getattr(field, 'checkpoint_protocol', None) == 'salmonpy.direct-state/1':
                if repartition and not callable(getattr(field, 'repartition_candidate', None)):
                    raise ValueError('coordinate field lacks repartition candidates')
            else:
                getattr(field.lib, 'sp_eh_checkpoint')
            if repartition and getattr(field, 'checkpoint_protocol', None) != 'salmonpy.direct-state/1':
                probe = getattr(field.lib, 'sp_eh_spatial_checkpoint_protocol')
                probe.restype = c.c_int
                if probe() != 1:
                    raise ValueError('field repartition protocol unavailable')
        if repartition and (not protected or not hasattr(coupled, '_prepare_history')):
            raise ValueError('repartition requires protected multirate persistence')
        if not restore and isinstance(frames, CheckpointHistory):
            frames.prepare_save(coupled.step_index)
    except Exception as exc: error = str(exc) or type(exc).__name__
    policy=(restore if type(restore) is bool else None,protected if type(protected) is bool else None,repartition)
    manifest_id = str(root) if restore is True else None
    if plan_digest is not None:
        # Bind the plan to the existing admission vote, never gather rank arrays.
        manifest_id = plan_digest
    if world.size > 1:
        _agree_checkpoint(world, transport, error, manifest_id, policy=policy, identity=identity_digest)
    else:
        agreement = world.allgather((error, manifest_id, policy, identity_digest))
        errors = [item[0] for item in agreement]
        if any(errors): raise ValueError(str(errors))
        if any(item[2]!=policy for item in agreement):
            raise ValueError('checkpoint policies differ across ranks')
        if restore and len({item[1] for item in agreement}) != 1:
            raise ValueError('checkpoint manifests differ across ranks')
        if any(item[3]!=identity_digest for item in agreement):
            raise ValueError('checkpoint identity differs across ranks')
    if restore:
        summary = expected_inventory = None
        try:
            manifest, manifest_id, shard, inventory = _verification_manifest(world, root, repartition, signature, transport, r.context, scratch)
            if manifest.get('field_pack_width', 0) not in (0, _FIELD_WIDTH):
                raise ValueError('invalid checkpoint field pack width')
            pack_rows = manifest.get('pack_ranges', {}).get(r.context.group.name)
            field_archive = bool(manifest.get('field_pack_width'))
            source_ranks = _rank_ids(r.context.group) if r.states else ()
            group_archive = bool(manifest.get('electronic_groups') and len(source_ranks) > 1)
            packed = ('electronic-pack' in manifest.get('_donor_coverage', ()) if repartition
                      else _pack_name(world.rank) in manifest['files'])
            if repartition:
                if manifest.get('field_repartitionable') is not True:
                    raise ValueError('checkpoint was not saved with repartition=True')
                source_rank = _distributed_source(manifest, signature, world.rank)
                check_identity(_repartition_identity(current_identity),
                               _repartition_identity(manifest.get('identity')), manifest['schema'])
                groups = _signature_groups(manifest['signature'])
                if r.context.group.role == 'field' or 'files' in manifest:
                    field_ranks = [rank for group in groups if group['role'] == 'field' for rank in group['ranks']]
                    coordinate = _signature_part(manifest['signature'], field_ranks[0])['field'].get('repartition_kind')
                    stem = 'field' if coordinate == 'coordinate-crystal/3' else 'field-spatial'
                    field_shards = [f'{stem}-{rank}.bin' for rank in field_ranks]
                    family, required = stem, field_shards
                    if field_archive:
                        family = 'field-pack'
                        required = (_field_pack_name(rank) for g in groups if g['role'] == 'field'
                                    for rank in _pack_leaders(g, manifest.get('pack_ranges')))
                    if not _has_donors(manifest, family, required):
                        raise ValueError('missing spatial field checkpoint shards')
                if r.states:
                    current_group = r.context.group
                    old_group = (groups[signature.group_id] if isinstance(signature, _LiveSignature) else
                                 next(group for group in groups if group['name'] == current_group.name))
                    source_ranks = old_group['ranks']
                    group_archive = bool(manifest.get('electronic_groups') and len(source_ranks) > 1)
                    if group_archive and not _has_donors(manifest, 'electronic-group', (
                            _group_file(rank) for rank in _pack_leaders(old_group, manifest.get('pack_ranges')))):
                        raise ValueError('missing electronic group checkpoint')
                    if 'files' in manifest:
                        packed = all(_pack_name(rank) in manifest['files'] for rank in old_group['ranks'])
                    old_states = _signature_part(manifest['signature'], old_group['ranks'][0])['states']
                    new_states = _signature_part(signature, world.rank)['states']
                    for point in r.states:
                        old_backend = old_states[str(point)]['backend']
                        new_backend = new_states[str(point)]['backend']
                        if isinstance(old_backend, dict) and isinstance(new_backend, dict):
                            changed = (old_backend.get('decomposition') != new_backend.get('decomposition')
                                       or len(old_group['ranks']) != len(_rank_ids(current_group)))
                            if changed:
                                if new_backend.get('electronic_repartition') not in ('orbital-k-space/2', 'hse-k-orbital/4'):
                                    raise ValueError('material does not declare electronic repartition')
                                electronic_source_layouts[point] = old_backend['decomposition']
                                electronic_shards[point] = [_state_filename(r, point, rank) for rank in old_group['ranks']]
                                family = ('electronic' if hasattr(r.states[point], 'native') else 'worker', str(point))
                                if not (packed or group_archive) and not _has_donors(manifest, family, electronic_shards[point]):
                                    raise ValueError('missing electronic donor checkpoint shards')
            else:
                if manifest['signature'] != signature or manifest['ranks'] != world.size:
                    raise ValueError('checkpoint input/library/topology mismatch')
                check_identity(current_identity,manifest.get('identity'),manifest['schema'])
            capacity = signature.steps if isinstance(signature, _LiveSignature) else signature['steps']
            _check_resume_step(manifest['step'], capacity, restore_before)
            if manifest.get('rank_pack_width', 0) not in (0, RANK_WIDTH):
                raise ValueError('invalid checkpoint rank pack width')
            read_record = _read_packed_index if manifest.get('rank_pack_width') else _read_rank_index
            verification = _verify_shard(root, shard, world.rank, inventory)
            report_buffers = _report_buffers(world, verification)
            expected_inventory = manifest.pop('_directory_summary', None)
            if expected_inventory is not None:
                summary = inventory_summary(name for name, _ in shard)
            del shard, inventory
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        try:
            assembled = False
            if repartition and field is not None:
                # A failed verifier must not strand other field ranks in the exchange.
                from ._direct_response import agree_field_status
                comm = r.context.solver_comm
                agree_field_status(comm, error)
                data, assembled = _read_field_history(
                    root, field_ranks, comm, field, rows, len(r.context.plan.point_ids),
                    coordinate == 'coordinate-crystal/3', manifest['step'], port_checks=port_checks, read_record=read_record)
            elif error:
                raise ValueError(error)
            else:
                data = read_record(root, source_rank)
            if data['step'] != manifest['step']:
                raise ValueError('checkpoint epochs differ')
            if hasattr(coupled, '_prepare_history'):
                coupled._prepare_history(data['scheduler_history'], response_step=data['step'],
                    field_step=data['step'] * coupled.field_steps)
            count = len(r.context.plan.point_ids)
            _check_coupling_vectors(data, r, count, repartition=repartition and not assembled)
            if field is not None:
                _check_field_vectors(data, field, count)
            if set(data['states']) != {str(p) for p in r.states}:
                raise ValueError('checkpoint point IDs differ')
            offsets = _point_offsets(r, data) if r.states else {}
            for point,state in r.states.items():
                if hasattr(state,'native') or getattr(state,'checkpoint_protocol',None)=='salmonpy.direct-state/1':
                    _check_material_A(state, data, point, offsets[point])
                    if (getattr(state,'checkpoint_protocol',None)=='salmonpy.direct-state/1' or
                            hasattr(state,'current')):
                        current = np.asarray(data['states'][str(point)].get('current'),dtype=float)
                        if current.shape!=(3,) or not np.isfinite(current).all():
                            raise ValueError('invalid checkpoint material current')
                        if point in getattr(r, '_current_projectors', {}):
                            _validate_current(r._current_projectors[point], current)
            if field_archive and field is not None:
                spatial = (manifest.get('field_pack_repartition') is True and
                           getattr(field, 'checkpoint_protocol', None) != 'salmonpy.direct-state/1')
                if repartition:
                    # Each donor is staged once, before the existing admission vote.
                    from .coordinate_coupling import _donor_range
                    field_root = Path(manifest['_field_scratch'])
                    assigned = _donor_range(len(field_ranks), r.context.solver_comm)
                    if stem == 'field-spatial' and not spatial:
                        raise ValueError('missing spatial field pack members')
                else:
                    import tempfile
                    field_root = Path(scratch.enter_context(tempfile.TemporaryDirectory(
                        prefix='salmonpy-field-', ignore_cleanup_errors=True)))
                    field_ranks = _rank_ids(r.context.group)
                    assigned = (r.context.solver_comm.rank,)
                    stem = 'field'
                for ordinal in assigned:
                    first, end = _pack_bounds(pack_rows, ordinal, len(field_ranks), True)
                    block = _FieldPack(root, field_ranks[first:end], ordinal-first, spatial)
                    block.copy_members(field_root, field_ranks[ordinal], (stem,))
            if packed or group_archive:
                import tempfile
                points = _binary_points(r)
                if not points or (packed and (group_archive or len(points) < 2)):
                    raise ValueError('unexpected electronic checkpoint archive')
                electronic_root = Path(scratch.enter_context(tempfile.TemporaryDirectory(
                    prefix='salmonpy-electronic-', ignore_cleanup_errors=True)))
                archive = None
                end = 0
                donors = enumerate(source_ranks) if electronic_shards else (
                    (source_ranks.index(source_rank) if group_archive and pack_rows else 0, source_rank),)
                for ordinal, rank in donors:
                    if group_archive and ordinal >= end:
                        first, end = _pack_bounds(pack_rows, ordinal, len(source_ranks))
                        archive = _ElectronicGroup(root, r, source_ranks[first:end])
                    selected = points if rank == source_rank else electronic_shards
                    if archive is not None:
                        archive.copy_members(electronic_root, rank, selected)
                    else:
                        _unpack_electronic(root, electronic_root, r, rank, selected)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        _agree_checkpoint(world, transport, error, manifest_id, summary=summary, expected=expected_inventory)
    compatibility=_compatibility(world,coupled,restore=restore and not repartition,root_only=True,
        saved=manifest.get('compatibility') if restore and not repartition else None,
        available_files=manifest['files'] if restore and not repartition else None,protected=protected and restore,
        group_archive=group_archive, field_archive=field_archive,
        pack_ranges=manifest.get('pack_ranges') if restore and not repartition else None,
        save_topology=save_topology)
    if restore and repartition:
        error = None
        try:
            if field is not None and assembled and coordinate == 'coordinate-crystal/3' and 'field_port_rows' in data:
                from .coordinate_coupling import _distributed_tile_history
                tile_history = _distributed_tile_history(
                    field, field_root, field_shards, data['step'] * coupled.field_steps, port_checks)
            previous = manifest['compatibility']['participants'][source_rank]
            current = compatibility['participants'][world.rank]
            before = _copy_json(previous)
            after = _copy_json(current)
            before.pop('rank')
            after.pop('rank')
            if before['field'] is not None and after['field'] is not None:
                before['field'].pop('decomposition')
                after['field'].pop('decomposition')
            for point in electronic_shards:
                old_cap = before['states'][str(point)]
                new_cap = after['states'][str(point)]
                if old_cap['format'] not in ('salmonpy.tddft-native/2', 'salmonpy.fast-hse-kmpi-native/3') or new_cap['format'] != old_cap['format']:
                    raise ValueError('electronic repartition format differs')
                old_cap['decomposition'][:] = [None] * 5
                new_cap['decomposition'][:] = [None] * 5
            if before != after:
                raise ValueError('repartition checkpoint capability differs')
        except Exception as exc:
            error = type(exc).__name__ + ': ' + str(exc)
        _agree_checkpoint(world, transport, error)
    frame_plan = None
    if not restore:
        error=None
        if rows is None and getattr(frames, 'sample_steps', None) is not None:
            if frames.accepted != coupled.step_index or len(frames.sample_steps) != len(frames):
                error = 'checkpoint sample count mismatch'
        if rows is not None:
            try:
                frame_plan = plan_frames(r, frames, coupled.step_index)
            except Exception as exc:
                error = str(exc) or type(exc).__name__
        failure = _checkpoint_failure(world, transport, error)
        if failure is not None:
            raise ValueError('checkpoint frame collection failed: ' + failure)
        electronic = None
        if world.rank == 0:
            try:
                if scheduled is not None:
                    electronic = scheduled.latest.next_ranges if scheduled.latest else None
                    if electronic:
                        pack_ranges = dict(pack_ranges or {})
                        pack_ranges.update(electronic)
                root.mkdir(parents=True, exist_ok=False)
                if scheduled is not None:
                    scheduled.created(root)
            except Exception as exc:
                error = f'rank=0: {type(exc).__name__}: {exc}'
        local_pack = _admit_pack_layout(world, error, electronic, r.context, field_width, field_cuts) or local_pack
    if restore and protected:
        from salmonpy._memory_advice import restore_advice
        error = history = None
        frame_bytes = 0
        try:
            if field is not None:
                history, samples = history_index(frame_header(root, r.context.solver_comm), data['step'])
                frame_count = data['step'] if samples is None else len(samples)
                if isinstance(history, dict):
                    frame_bytes = frame_count * len(history['columns']) * 24 * (
                        count if rows is None else len(rows))
                    if isinstance(history['frames'], dict):
                        # The compact JSON size no longer accounts for the
                        # per-step Python dict, clock objects and array views.
                        frame_bytes += frame_count * (256 + 64 * len(history['frames'])
                                                       + 160 * len(history['columns']))
        except Exception as exc:
            error = type(exc).__name__ + ': ' + str(exc)
        # All ranks participate in advisory reporting even after a header failure.
        restore_advice(world, coupled, root, data, frame_bytes=frame_bytes, electronic_root=electronic_root,
                       source_rank=source_rank, grouped=bool(manifest.get('rank_pack_width')),
                       field_root=field_root, field_shards=field_shards)
        try:
            if field is not None and error is None:
                if isinstance(history, dict):
                    ranks = field_ranks if repartition else r.context.group.ranks
                    history = read_frames(root, history, count, frame_count, rows, ranks)
                else:
                    if history is not None and (not isinstance(history,list) or len(history)!=frame_count):
                        raise ValueError('checkpoint frame count mismatch')
                    for frame in history or ():
                        for name in ('A_over_c','E_at_points','J_charge','J_previous'):
                            values=np.asarray(frame[name],dtype=float)
                            if values.shape!=(count,3) or not np.isfinite(values).all():
                                raise ValueError('invalid checkpoint frame arrays')
                        for name in ('field_time','electronic_local_time','electronic_field_clock','E_time'):
                            value=np.asarray(frame[name],dtype=float)
                            if value.shape!=() or not np.isfinite(value):
                                raise ValueError('invalid checkpoint frame clock')
                    if rows is not None and history:
                        history = [local_frame(r, frame) for frame in history]
                if samples is not None:
                    history = checked_samples(history, samples, field, coupled=coupled)
        except Exception as exc:error=type(exc).__name__+': '+str(exc)
        _agree_checkpoint(world, transport, 'checkpoint history admission failed: ' + error if error else None)
        verification = _validation_reports(world, verification, report_buffers)
        return _restore_protected(world,coupled,root,data,compatibility,verification,history,
                                  source_rank=source_rank,field_shards=field_shards,tile_history=tile_history,electronic_shards=electronic_shards,
                                  electronic_source_layouts=electronic_source_layouts,electronic_root=electronic_root,field_root=field_root)
    if restore:
        coupled.checkpoint_validation = _validation_reports(world, verification, report_buffers)
    # Save writers already received the directory creation result.
    if restore:
        world.Barrier()
    grouped = _group_rank_records(world.size)
    path = root/f'rank-{world.rank}.json'
    if not restore:
        data, arrays = _coupling_record(coupled, repartition)

    # Track actual output names at their write sites. No global filename
    # list is scattered and no writer scans another rank's directory entries.
    written = FrameFiles() if isinstance(frames, CheckpointHistory) else []
    if isinstance(written, FrameFiles):
        written.scheduled = scheduled is not None and world.size > 1 and hasattr(world, 'Exscan')
        if written.scheduled:
            written.links = []
            scratch.callback(written.abandon_links)

    points = _binary_points(r)
    payload_pack = group_pack = pack = field_pack = None
    if field is not None and not restore and _field_pack_enabled(world.size):
        ids, ordinal = local_pack or (_rank_ids(r.context.group), r.context.solver_comm.rank)
        field_pack = payload_pack = _FieldPack(
            root, ids, ordinal,
            repartition and getattr(field, 'checkpoint_protocol', None) != 'salmonpy.direct-state/1')
    if not restore and points:
        ranks = _rank_ids(r.context.group)
        if _group_electronic_enabled() and len(ranks) > 1:
            if local_pack is not None:
                ranks = local_pack[0]
            payload_pack = group_pack = pack = _ElectronicGroup(root, r, ranks)
        elif len(points) > 1:
            pack = _ElectronicPack(root, world.rank, points, scratch)

    streams = {}
    declarations = []

    def declare_rank():
        if grouped:
            rank = world.rank
            raw = (json.dumps(data, allow_nan=False)+'\n').encode('utf-8')
            declarations.append(DeclaredRecord(root/rank_pack(rank), rank % RANK_WIDTH,
                                               RANK_WIDTH, rank, raw))

    def native_call(owner, symbol, stem, directory=root):
        fn = getattr(owner.lib, symbol)
        fn.argtypes = [c.c_char_p, c.c_int]; fn.restype = c.c_int
        # Per-outer-rank filenames avoid collisions between independent solver groups.
        if payload_pack is not None and hasattr(owner.lib, symbol + '_pipe'):
            completed = False

            def emit(path):
                nonlocal completed
                result = owner._call(fn, path, 0)
                if result:
                    raise RuntimeError(f'{symbol} failed with code {result}')
                completed = True

            try:
                streams[stem] = _pipe_payload(emit)
            except Exception as exc:
                # A local drain failure after successful collective output
                # must not skip the next spatial collective on just one rank.
                if not (completed and repartition and symbol == 'sp_eh_checkpoint'):
                    raise
                return exc
            written.append(stem)
            return
        code = owner._call(fn, str(directory/stem).encode(), int(restore))
        if code: raise RuntimeError(f'{symbol} failed with code {code}')
        if not restore:
            written.append(stem)

    def field_io():
        if getattr(field, 'checkpoint_protocol', None) == 'salmonpy.direct-state/1':
            options = {}
            if not restore and hasattr(field, '_checkpoint_stream'):
                # Field diagnostics belong to the running segment, not the restart image.
                options['restart_only'] = True
            if not restore and hasattr(field, '_port_peers'):
                options['full_ports'] = arrays['field_A'], arrays['field_E']
                if 'field_port_rows' in data:
                    options['port_rows'] = data['field_port_rows']
            name = f'field-{world.rank}.bin'
            payload = NotImplemented
            if field_pack is not None and hasattr(field, '_checkpoint_stream'):
                payload = field._checkpoint_stream(**options)
            elif field_pack is not None and hasattr(field, '_checkpoint_bytes'):
                payload = field._checkpoint_bytes(**options)
            if payload is not NotImplemented:
                streams[name] = payload
            else:
                field.checkpoint(field_root / name, restore=restore, **options)
            if not restore:
                written.append(name)
        else:
            error = native_call(field, 'sp_eh_checkpoint', f'field-{world.rank}.bin', field_root)
            if repartition and not restore:
                native_call(field, 'sp_eh_spatial_checkpoint', f'field-spatial-{world.rank}.bin')
            if error is not None:
                raise error
        # Both native calls may contain solver collectives. Finish them before local packing.
        if field_pack is not None:
            for stem in reversed(field_pack.points):
                name = field_pack.member(stem, world.rank)
                if written[-1] != name:
                    raise ValueError('unexpected field checkpoint output')
                if name in streams:
                    raw = streams.pop(name)
                else:
                    # Path-only adapters use the same layout as pipe writers.
                    shard = root / name
                    before = _payload_stamp(_payload_stat(shard))
                    raw = shard.read_bytes()
                    if len(raw) != before[2] or before != _payload_stamp(_payload_stat(shard)):
                        raise ValueError('checkpoint payload changed: ' + name)
                    shard.unlink()  # created by this callback in the fresh generation
                declarations.append(field_pack.declare(stem, world.rank, raw))
                written.pop()
            if world.rank == field_pack.ranks[0]:
                written.append(field_pack.path.name)
        if restore:
            field.A = _accepted_port(field, data, 'field_A')
            field.E = _accepted_port(field, data, 'field_E')
            field.step_index = data['step'] * getattr(coupled, 'field_steps', 1)
        else:
            data.update(field_A=arrays.get('field_A', field.A).tolist(),
                        field_E=arrays.get('field_E', field.E).tolist())
            declare_rank()

    def state_io(point,state):
        key = str(point)
        if hasattr(state, 'native'):
            native_call(state, 'sp_tddft_checkpoint', _state_filename(r,point,world.rank), electronic_root)
            if restore:
                state.steps = data['step']; state.A = np.asarray(data['states'][key]['A'])
                if 'current' in data['states'][key] and hasattr(state,'current'):
                    state.current=np.array(data['states'][key]['current'],dtype=float)
            else:
                data['states'][key] = {'A': state.A.tolist()}
                if hasattr(state,'current'):data['states'][key]['current']=state.current.tolist()
        elif getattr(state,'checkpoint_protocol',None)=='salmonpy.direct-state/1':
            name = _state_filename(r,point,world.rank)
            payload = NotImplemented
            if group_pack is not None and hasattr(state, '_checkpoint_bytes'):
                payload = state._checkpoint_bytes()
            if payload is not NotImplemented:
                streams[name] = payload
            else:
                state.checkpoint(electronic_root/name, restore=restore)
            if not restore:
                written.append(name)
            if restore:
                _check_restored_worker(state, data['step'], data['states'][key])
            else: data['states'][key] = {'A':state.A.tolist(),'current':state.current.tolist()}
        else:
            raw = state._raw
            token = raw.snapshot()
            if restore:
                item = data['states'][key]
                payload = tuple((n,tuple(shape),dtype,order,bytes.fromhex(hexdata))
                                for n,shape,dtype,order,hexdata in item['data'])
                raw.restore(replace(token, step_index=item['step'], time=item['time'],
                                    _settings=item['settings'], _data=payload, _integrity=item['integrity']))
                state._steps = data['step']
            else:
                data['states'][key] = {'step': token.step_index, 'time': token.time,
                    'settings': token._settings, 'integrity': token._integrity,
                    'data': [(n,shape,dtype,order,payload.hex()) for n,shape,dtype,order,payload in token._data]}

        if pack is not None and point in pack.remaining:
            name = _state_filename(r, point, world.rank)
            if written[-1] != name:
                raise ValueError('unexpected electronic checkpoint output')
            if group_pack is not None:
                if name in streams:
                    group_pack.write_member(point, world.rank, streams.pop(name))
                else:
                    group_pack.consume(point, root / name, world.rank)
            else:
                pack.consume(point, root / name)
            written.pop()
            if not pack.remaining and (group_pack is None or world.rank == ranks[0]):
                written.append(pack.path.name)
        if not restore and len(data['states']) == len(r.states):
            declare_rank()

    participant=compatibility['participants'][world.rank]
    field_target=(CheckpointTarget(participant['field'],save=field_io,restore=field_io)
                  if field is not None else None)
    targets={point:CheckpointTarget(participant['states'][str(point)],
        save=partial(state_io,point,state),restore=partial(state_io,point,state))
        for point,state in r.states.items()}
    try:
        execution_groups = save_topology or compatibility['groups']
        if not restore:
            # The local callback targets now own their declarations. Release
            # the first admission before gathering the execution declarations.
            del compatibility
        run=execute_checkpoint(world,execution_groups,group=r.context.group.name,
            field=field_target,states=targets,operation='restore' if restore else 'save',atomic=False,
            saved=manifest.get('compatibility') if restore else None, _root_only=True, _context=r.context)
        compatibility=run['compatibility']
    except RuntimeFailure:
        r.failed=True
        raise
    try:
        if restore:
            coupled.step_index = r.step_index = data['step']
            coupled.J = _material_values(r, data, np.asarray(data['J']))
            saved_A = np.asarray(data['response_A'])
            r._A = _material_values(r, data, saved_A)
            offsets = _point_offsets(r, data) if r.states else {}
            for point, adapter in r._adapters.items():
                adapter.A = material_endpoint(r.states[point], saved_A[offsets[point]]).copy()
        else:
            if frame_plan is not None:
                write_frames(root, r, frames, frame_plan, written)
            # All declarations preceded the last successful callback vote.
            # Finish frame communications before potentially failing local I/O.
            for declaration in declarations:
                declaration.write()
            if grouped:
                if world.rank % RANK_WIDTH == 0:
                    written.append(rank_pack(world.rank))
            else:
                path.write_text(json.dumps(data, allow_nan=False)+'\n', encoding='utf-8')
                written.append(path.name)
            # The field leader need not be world rank zero. Publish the
            # frames before the existing completion vote and inventory scan.
            if field is not None and r.context.is_leader:
                write_index(root/'frames.json', frames, frame_plan, written)
                written.append('frames.json')
    except Exception as exc: error = str(exc) or type(exc).__name__
    failure = _checkpoint_failure(world, transport, error)
    if failure is not None:
        r.failed = True
        raise RuntimeError(failure)
    # The successful failure vote includes every writer after file close.
    if restore:
        world.Barrier()
    error=None
    try:
        if not restore:
            def make_completion():
                from .checkpointing import _disk_compatibility
                completion={'schema':'salmonpy.native-direct/4',
                    'compatibility':_disk_compatibility(compatibility),'ranks':world.size,'signature':signature,'step':coupled.step_index}
                if pack_ranges is not None:
                    completion['pack_ranges'] = pack_ranges
                if scheduled is not None:
                    completion['scheduled_run'] = scheduled.run
                if _field_pack_enabled(world.size):
                    completion['field_pack_width'] = _FIELD_WIDTH
                    completion['field_pack_repartition'] = repartition
                if _group_electronic_enabled():
                    completion['electronic_groups'] = True
                if grouped:
                    completion['rank_pack_width'] = RANK_WIDTH
                coordinate_portable = any(
                    isinstance(part, dict) and isinstance(part.get('field'), dict)
                    and part['field'].get('repartition_kind') == 'coordinate-crystal/3'
                    for part in (signature['descriptors'].values() if 'descriptors' in signature
                                 else signature.get('participants', ()))
                )
                if repartition or coordinate_portable:
                    completion['field_repartitionable'] = True
                if current_identity is not None:completion['identity']=current_identity
                return completion
            if world.size > 1 and hasattr(world, 'Exscan'):
                _write_rank_blocks(world, root, written, make_completion, transport, grouped=grouped, payload_pack=payload_pack, scheduled=scheduled)
            else:
                with ExitStack() as stack:
                    files = _collect_save_hashes(world, root, written, stack, transport, grouped=grouped, payload_pack=payload_pack)
                    if world.rank == 0:
                        completion = make_completion()
                        completion['files'] = files
                        with (root/'complete.tmp').open('w', encoding='utf-8') as stream:
                            stream.writelines(_completion_chunks(completion))
                            stream.write('\n')
                        (root/'complete.tmp').replace(root/'complete.json')
    except Exception as exc:
        error=type(exc).__name__+': '+str(exc)
    failure = _checkpoint_failure(world, transport, error)
    if failure is not None:
        r.failed=True
        raise RuntimeFailure('checkpoint completion publication failed: ' + failure)
    # The publication vote includes the rank that installed complete.json.
    if restore:
        world.Barrier()
    if not restore and isinstance(frames, CheckpointHistory):
        if written.scheduled:
            written.links.clear()
        frames.published_save(frame_plan, written)
    if scheduled is not None and world.rank == 0 and not isinstance(_plan_groups(r.context.plan), _RegularGroups):
        # Borrow only the validated rank index, never the full participant rows.
        scheduled.group_owners = getattr(compatibility['participants'], '_owners', None)
    return data['step']


def digest_record(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def checkpoint_identity(coupled):
    callback=getattr(coupled.response,'identity_record',None)
    metadata=callback() if callable(callback) else None
    constitutive=getattr(coupled,'constitutive_identity',None)
    if metadata is None and constitutive is None:
        return None
    if metadata is None:
        raise InputError('mixed identity requires identified response points')
    from salmonpy.material_response import _point_metadata
    metadata=_copy_json(metadata)
    if type(metadata) is not dict or set(metadata)!={'point_run','mpi_point_map'}:
        raise InputError('invalid mixed point identity metadata')
    mapping={entry['transport_point_id']:entry['point_id'] for entry in metadata['mpi_point_map']}
    checked=_point_metadata(coupled.response.context.plan,metadata['point_run'],mapping)
    if digest_record(checked)!=digest_record(metadata):
        raise InputError('mixed identity ownership/map differs from current plan')
    constitutive=_copy_json({'materials':{},'cell_ids':{}} if constitutive is None else constitutive)
    if type(constitutive) is not dict or set(constitutive)!={'materials','cell_ids'}:
        raise InputError('invalid constitutive identity')
    if type(constitutive['materials']) is not dict or type(constitutive['cell_ids']) is not dict:
        raise InputError('constitutive identity requires material and cell mappings')
    definitions={p['material_id']:p['definition_digest'] for p in checked['point_run']['points']}
    initials={p['initial_state_id']:(p['material_id'],p['initial_state_digest'])
              for p in checked['point_run']['points'] if 'initial_state_id' in p}
    for mid,record in constitutive['materials'].items():
        _identifier(mid,'constitutive material_id')
        record=_identity(record)
        if record['material_id']!=mid or definitions.setdefault(mid,record['definition_digest'])!=record['definition_digest']:
            raise InputError('conflicting mixed material identity')
        if 'initial_state_id' in record:
            signature=(mid,record['initial_state_digest'])
            if initials.setdefault(record['initial_state_id'],signature)!=signature:
                raise InputError('conflicting mixed initial identity')
    for number,mid in constitutive['cell_ids'].items():
        if not number.isdecimal() or str(int(number))!=number or int(number)<1 or mid not in constitutive['materials']:
            raise InputError('invalid constitutive material-ID mapping')
    result={'schema':'salmonpy.mixed-identity/1','point_metadata':checked,'constitutive':constitutive}
    if len(json.dumps(result).encode())>16*2**20:
        raise InputError('mixed identity metadata exceeds16MiB')
    return result


def check_identity(current,saved,schema):
    if schema not in ('salmonpy.native-direct/4','salmonpy.native-replay/2'):
        raise InputError('unsupported checkpoint schema; use the current writer')
    if current is None and saved is None:return
    if current is None or saved is None or digest_record(current)!=digest_record(saved):
        raise InputError('checkpoint identity mismatch: run/point/material/initial/ownership must match')


@dataclass(frozen=True, slots=True)
class _RootPlan:
    """Process-local snapshot. Only small mutable metadata needs a JSON round trip."""
    metadata: bytes
    ranks: tuple
    references: bytes
    typecode: str

    @classmethod
    def capture(cls, result):
        groups = result['groups']
        ranks = tuple(tuple(group['ranks']) for group in groups)
        refs = result['participants']
        if not isinstance(refs, array):
            refs = array('q', refs)
        # Preserve key order, with placeholders for both rank-sized fields.
        metadata = dict(result, groups=[dict(group, ranks=None) for group in groups], participants=None)
        return cls(json.dumps(metadata, allow_nan=False).encode(), ranks, refs.tobytes(), refs.typecode)

    def view(self):
        result = json.loads(self.metadata)
        for group, ranks in zip(result['groups'], self.ranks, strict=True):
            group['ranks'] = ranks
        result['participants'] = memoryview(self.references).cast(self.typecode)
        return result


@dataclass(frozen=True, slots=True)
class _LiveSignature:
    """One admission only. Keep the local descriptor and root plan immutable."""
    rank: int
    group_id: int
    ordinal: int
    group: str
    steps: int
    token: bytes
    descriptor: bytes
    plan: _RootPlan | None


def _live_token(signature, rank):
    if isinstance(signature, _LiveSignature):
        if signature.rank != rank:
            raise ValueError('checkpoint signature belongs to another rank')
        return signature.token
    from .checkpointing import _metadata_digest
    return _metadata_digest(signature)


def _signature_pattern(runs, start, stop):
    """A tuple encodes an alternating interval. A singleton can start or finish one."""
    if isinstance(runs, tuple):
        if (stop - start < 2 or len(runs) != 2 or runs[0] == runs[1]
                or any(not isinstance(key, bytes) or len(key) != 32 for key in runs)):
            raise InputError('checkpoint signature invalid alternating interval')
        return runs
    if not runs or runs[0][0] != start:
        raise InputError('checkpoint signature vote range differs')
    if stop - start == 1:
        if len(runs) != 1 or not isinstance(runs[0][1], bytes) or len(runs[0][1]) != 32:
            raise InputError('checkpoint signature invalid singleton')
        return (runs[0][1],)
    return None


def _expand_signature_runs(runs, start, stop):
    if isinstance(runs, tuple):
        return [(i, runs[(i - start) % 2]) for i in range(start, stop)]
    return runs


def _merge_signature_runs(left, right, start, middle, stop):
    a = _signature_pattern(left, start, middle)
    b = _signature_pattern(right, middle, stop)
    if a and b:
        pair = a if len(a) == 2 else (a[0], b[0])
        if pair[0] != pair[1] and all(key == pair[(middle - start + i) % 2] for i, key in enumerate(b)):
            return pair
    left = _expand_signature_runs(left, start, middle)
    right = _expand_signature_runs(right, middle, stop)
    left.extend(right[1:] if left[-1][1] == right[0][1] else right)
    return left


def _append_vote_uint(buffer, value):
    while value >= 128:
        buffer.append(128 | (value & 127))
        value >>= 7
    buffer.append(value)


def _read_vote_uint(data, offset):
    value = 0
    for shift in range(0, 64, 7):
        if offset == len(data):
            break
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            if (shift and not byte) or value.bit_length() > 64:
                break
            return value, offset
    raise InputError('checkpoint signature invalid vote integer')


def _pack_signature_runs(runs, start, stop):
    """Implicit starts. Low bit indicates a non-unit length, upper bits index the digest."""
    if isinstance(runs, tuple) or len(runs) < 3:
        return runs
    if runs[0][0] != start:
        raise InputError('checkpoint signature vote start differs')
    table = {}
    data = bytearray()
    for i, (position, digest) in enumerate(runs):
        end = runs[i + 1][0] if i + 1 < len(runs) else stop
        length = end - position
        if length < 1 or not isinstance(digest, bytes) or len(digest) != 32:
            raise InputError('checkpoint signature invalid vote run')
        ref = table.get(digest, len(table))
        _append_vote_uint(data, (ref << 1) | (length > 1))
        if length > 1:
            _append_vote_uint(data, length - 2)
        if ref == len(table):
            table[digest] = ref
            data.extend(digest)
    return bytes(data)


def _unpack_signature_runs(data, start, stop):
    if not isinstance(data, bytes):
        return data
    runs, table = [], []
    offset = 0
    position = start
    while offset < len(data):
        token, offset = _read_vote_uint(data, offset)
        ref = token >> 1
        length = 1
        if token & 1:
            extra, offset = _read_vote_uint(data, offset)
            length = extra + 2
        if position + length > stop or ref > len(table):
            raise InputError('checkpoint signature vote range or reference differs')
        if ref == len(table):
            if offset + 32 > len(data):
                raise InputError('checkpoint signature truncated vote digest')
            table.append(data[offset:offset + 32])
            offset += 32
        runs.append((position, table[ref]))
        position += length
    if position != stop:
        raise InputError('checkpoint signature incomplete vote range')
    return runs


def _signature_runs(local, ranks, rank, record, mode):
    """Merge uniform runs and alternating pairs in solver order, draining children after errors."""
    index = local.rank
    error, timing, digest = record
    if local.size != len(ranks) or ranks[index] != rank:
        error = 'owner differs'
    if error:
        error = f'checkpoint signature rank={rank}: {error}'
    runs = [(index, digest)]
    stride = 1
    while stride < local.size:
        if index & stride:
            if not error:
                try:
                    runs = _pack_signature_runs(runs, index, min(index + stride, local.size))
                except Exception as exc:
                    error = f'checkpoint signature vote: {exc}'
            local.send((index, min(index + stride, local.size), error, timing, mode, None if error else runs),
                       dest=index - stride, tag=27122)
            return None, None
        child = index + stride
        if child < local.size:
            packet = local.recv(source=child, tag=27122)
            if not error:
                try:
                    start, stop, failure, key, policy, other = packet
                    if failure:
                        error = failure
                    elif key != timing or policy != mode:
                        error = f'checkpoint signature timing or mode differs at rank={ranks[child]}'
                    elif start != child or stop != min(child + stride, local.size):
                        error = 'checkpoint signature vote range differs'
                    else:
                        other = _unpack_signature_runs(other, start, stop)
                        runs = _merge_signature_runs(runs, other, index, child, stop)
                except Exception as exc:
                    error = f'checkpoint signature vote: {exc}'
        stride *= 2
    return error, runs


class _OrdinalGaps:
    """Encode increasing solver ordinals without materializing each owned rank."""
    __slots__ = ('data', 'last', 'gap', 'repeat')

    def __init__(self, count):
        self.data = bytearray()
        _append_vote_uint(self.data, count)
        self.last = -1
        self.gap = self.repeat = 0

    def _flush(self):
        if self.repeat >= 3:
            _append_vote_uint(self.data, 0)
            _append_vote_uint(self.data, self.gap)
            _append_vote_uint(self.data, self.repeat)
        else:
            for _ in range(self.repeat):
                _append_vote_uint(self.data, self.gap)

    def add(self, gap, count=1):
        if gap <= 0 or count <= 0:
            raise InputError('checkpoint signature invalid ordinal gap')
        if gap != self.gap:
            self._flush()
            self.gap, self.repeat = gap, 0
        self.repeat += count
        self.last += gap * count

    def finish(self):
        self._flush()
        return bytes(self.data)


def _signature_ordinals(data, size):
    """Validate each span before yielding it into the manifest reference array."""
    if not isinstance(data, bytes):
        raise InputError('checkpoint signature invalid ordinal encoding')
    remaining, offset = _read_vote_uint(data, 0)
    if not 0 < remaining < size:
        raise InputError('checkpoint signature invalid ordinal count')
    last = -1
    while offset < len(data):
        gap, offset = _read_vote_uint(data, offset)
        count = 1
        if not gap:
            gap, offset = _read_vote_uint(data, offset)
            count, offset = _read_vote_uint(data, offset)
            if not gap or count < 3:
                raise InputError('checkpoint signature invalid ordinal repeat')
        end = last + gap * count
        if count > remaining or end >= size:
            raise InputError('checkpoint signature ordinal outside group')
        yield from range(last + gap, end + 1, gap)
        remaining -= count
        last = end
    if remaining:
        raise InputError('checkpoint signature missing ordinals')


def _signature_senders(runs, size):
    """Use one sender per digest and omit the largest bucket from the report."""
    if isinstance(runs, tuple):
        # Keep the last digest as default on ties, as in the reverse scan below.
        default = runs[(size - 1) % 2]
        other = 1 - (size - 1) % 2
        count = len(range(other, size, 2))
        gaps = _OrdinalGaps(count)
        gaps.add(other + 1)
        if count > 1:
            gaps.add(2, count - 1)
        return default, {runs[other]: gaps.finish()}, [0, 1]
    first, counts = {}, {}
    end = size
    for start, digest in reversed(runs):
        if not 0 <= start < end or not isinstance(digest, bytes) or len(digest) != 32:
            raise InputError('checkpoint signature invalid vote range or digest')
        counts[digest] = counts.get(digest, 0) + end - start
        first[digest] = start
        end = start
    if end != 0:
        raise InputError('checkpoint signature missing initial vote')
    default = max(counts, key=counts.get)
    buckets = {}
    for i, (start, digest) in enumerate(runs):
        if digest != default:
            stop = runs[i + 1][0] if i + 1 < len(runs) else size
            if digest not in buckets:
                buckets[digest] = _OrdinalGaps(counts[digest])
            gaps = buckets[digest]
            gaps.add(start - gaps.last)
            if stop > start + 1:
                gaps.add(1, stop - start - 1)
    return default, {key: gaps.finish() for key, gaps in buckets.items()}, sorted(first.values())


def _signature_payloads(local, senders, descriptor):
    """Route sorted sender indices down the tree. Only elected peers send payloads."""
    from bisect import bisect_left
    index = local.rank
    if index:
        stride = index & -index
        peers = local.recv(source=index - stride, tag=27123)
    else:
        stride = 1 << (local.size - 1).bit_length()
        peers = senders
    while stride > 1:
        stride //= 2
        child = index + stride
        if child < local.size:
            split = bisect_left(peers, child)
            local.send(peers[split:], dest=child, tag=27123)
            peers = peers[:split]
    if index:
        if peers:
            local.send({index: descriptor}, dest=0, tag=27124)
        return None
    selected = {0: descriptor} if senders else {}
    error = None
    for sender in senders[1:]:
        packet = local.recv(source=sender, tag=27124)
        if not isinstance(packet, dict) or list(packet) != [sender]:
            error = 'checkpoint signature sender differs'
        else:
            selected[sender] = packet[sender]
    if error:
        raise InputError(error)
    return selected


def _group_signature_reports(context, rank, record, mode, descriptor):
    group = _plan_groups(context._validated_plan)[context.group_id]
    local = context.solver_comm
    failure, runs = _signature_runs(local, group.ranks, rank, record, mode)
    reports = senders = None
    if local.rank == 0 and not failure:
        try:
            default, buckets, senders = _signature_senders(runs, local.size)
        except Exception as exc:
            failure = str(exc) or type(exc).__name__
    del runs
    # Rejected groups still release every waiting child with an empty selection.
    try:
        selected = _signature_payloads(local, [] if failure else senders, descriptor)
    except InputError as exc:
        failure = str(exc)
    if local.rank == 0:
        report = ((failure, None, None, None, None, None) if failure else
                  (None, mode, record[1], default, buckets, selected))
        reports = context.leaders.gather(report, root=context._writer_group)
    leader = _rank_ids(group)[0]
    if rank == 0 and leader != 0:
        reports = context._error_comm.recv(source=leader, tag=27121)
    elif rank != 0 and reports is not None:
        context._error_comm.send(reports, dest=0, tag=27121)
    return reports


def _grouped_signature(groups, reports, size, mode, timing, common, common_hash):
    """Build the required manifest references directly from sparse group reports."""
    from .checkpointing import _metadata_digest
    if len(groups) != len(reports):
        raise InputError('checkpoint signature group count differs')
    _, compact = mode
    # Only the private repartition plan is serialized here. Public signatures
    # and the fixed-layout broadcast continue to expose ordinary JSON lists.
    width = 'i' if size <= 2**31 and array('i').itemsize == 4 else 'q'
    refs = array(width, [-1]) * size if compact else [-1] * size
    descriptors = {}
    token = None
    for group, (error, policy, key, default, buckets, selected) in zip(groups, reports):
        if error:
            raise InputError(error)
        if policy != mode or key != timing:
            raise InputError('checkpoint signature timing or mode differs across groups')
        if compact and token is None:
            token = hashlib.sha256(b'salmonpy.repartition/1' + common_hash)
        ranks = _rank_ids(group)
        # Store temporary bucket indices in the same slots as final owners.
        keys = list(buckets)
        for code, digest in enumerate(keys):
            positions = buckets[digest]
            if not positions or digest == default:
                raise InputError('checkpoint signature invalid descriptor bucket')
            for ordinal in _signature_ordinals(positions, len(ranks)):
                if refs[ranks[ordinal]] != -1:
                    raise InputError('checkpoint signature descriptor ownership differs')
                refs[ranks[ordinal]] = code
        first = {}
        for ordinal, rank in enumerate(ranks):
            code = refs[rank]
            digest = default if code == -1 else keys[code]
            if digest not in first:
                if ordinal not in selected or _metadata_digest(selected[ordinal]) != digest:
                    raise InputError('checkpoint signature descriptor differs from announced digest')
                first[digest] = rank
                descriptors[str(rank)] = selected[ordinal]
            refs[rank] = first[digest]
            if token is not None:
                token.update(digest)
        if default not in first or len(first) != len(selected):
            raise InputError('checkpoint signature sender differs')
    return _signature_result(common, refs, descriptors), token.digest() if token is not None else None


@dataclass(frozen=True)
class _TimingRows:
    """Writer-only snapshot. Borrow immutable point IDs, never the live timing dictionary."""
    groups: tuple
    bodies: tuple
    runs: bytes

    def chunks(self, depth):
        points = (p for group in self.groups for p in group.point_ids)
        indent = '  ' * depth
        offset = 0
        yield '{'
        separator = ''
        while offset < len(self.runs):
            slot, offset = _read_vote_uint(self.runs, offset)
            count, offset = _read_vote_uint(self.runs, offset)
            if not count or slot >= len(self.bodies):
                raise ValueError('invalid checkpoint timing run')
            body = self.bodies[slot]
            for _ in range(count):
                point = next(points, None)
                if point is None:
                    raise ValueError('checkpoint timing exceeds point count')
                yield f'{separator}\n{indent}  "{point}": {body}'
                separator = ','
        if next(points, None) is not None:
            raise ValueError('checkpoint timing misses points')
        if separator:
            yield '\n' + indent
        yield '}'


def _completion_chunks(completion):
    """Stream participant and timing rows in either save layout."""
    from .checkpointing import _ParticipantRows
    compatibility = completion.get('compatibility', completion)
    participants = compatibility.get('participants') if isinstance(compatibility, dict) else None
    stream_participants = isinstance(participants, _ParticipantRows)
    grouped = (isinstance(compatibility, dict)
               and compatibility.get('schema') == 'salmonpy.direct-compatibility/2')
    encoder = json.JSONEncoder(indent=2, allow_nan=False)
    signature = completion.get('signature')
    timing = signature.get('timing') if isinstance(signature, dict) else None
    rows = timing.get('matter') if isinstance(timing, dict) else None
    if not grouped and not stream_participants and not isinstance(rows, _TimingRows):
        yield from encoder.iterencode(completion)
        return

    def emit(mapping, depth):
        target = ('signature', 'timing', 'matter')[depth]
        indent = '  ' * (depth + 1)
        yield '{'
        for index, (key, value) in enumerate(mapping.items()):
            if index:
                yield ','
            yield '\n' + indent + json.dumps(key) + ': '
            if stream_participants and value is participants:
                yield from participants.encoded(depth + 1)
            elif grouped and mapping is compatibility and key == 'group_declarations':
                yield '['
                for i, body in enumerate(value):
                    yield (',' if i else '') + json.dumps(body, separators=(',', ':'), allow_nan=False)
                yield ']'
            elif (grouped or stream_participants) and value is compatibility:
                yield from emit(value, depth + 1)
            elif isinstance(rows, _TimingRows) and key == target:
                if value is rows:
                    yield from rows.chunks(depth + 1)
                else:
                    yield from emit(value, depth + 1)
            else:
                for chunk in encoder.iterencode(value):
                    yield chunk.replace('\n', '\n' + indent)
        yield '\n' + '  ' * depth + '}'

    yield from emit(completion, 0)


def _save_timing(declaration, plan, writer):
    """Agree on unique JSON records and their runs in already validated plan order.

    The writer keeps only distinct JSON bodies and encoded runs until publication.
    The plan already binds point IDs and their order across participants.
    """
    from itertools import groupby

    def encode(value):
        # As in the public signature, normalize JSON keys before sorting.
        value = json.loads(json.dumps(value, allow_nan=False))
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)

    if not isinstance(declaration, dict):
        raise InputError('invalid checkpoint timing declaration')
    header = declaration.copy()
    if 'matter' not in header:
        encoded = encode(header)
        return hashlib.sha256(encoded.encode()).digest(), json.loads(encoded) if writer else None
    matter = header.pop('matter')
    compact = isinstance(matter, PointTiming)
    if compact:
        if matter.plan is not plan or (matter.groups is not None and len(matter.groups) != len(_plan_groups(plan))):
            raise InputError('checkpoint timing plan differs')
    elif not isinstance(matter, dict) or len(matter) != sum(len(g.point_ids) for g in _plan_groups(plan)):
        raise InputError('checkpoint timing point count differs')
    elif any(type(point) not in (int, str) for point in matter):
        raise InputError('invalid checkpoint timing point ID')

    encoded = encode(header)
    digest = hashlib.sha256(b'salmonpy.timing/1\0' + encoded.encode() + b'\0')
    runs = bytearray() if writer else None
    slots = {}

    def register(spec):
        body = encode(spec)
        return slots.setdefault(body, len(slots))

    def emit(count, slot):
        digest.update(struct.pack('>QQ', slot, count))
        if writer:
            _append_vote_uint(runs, slot)
            _append_vote_uint(runs, count)

    def public_slots(points):
        for point in points:
            if point in matter:
                yield register(matter[point])
            elif str(point) in matter:
                yield register(matter[str(point)])
            else:
                raise InputError(f'checkpoint timing missing point {point}')

    common = None
    for i, group in enumerate(_plan_groups(plan)):
        points = group.point_ids
        if not points:
            continue
        if compact:
            packet = matter.groups[i] if matter.groups is not None else None
            if packet is None:
                if common is None:
                    common = register(matter.common)
                emit(len(points), common)
                continue
            specs, refs = packet
            if not refs and len(specs) == 1:
                emit(len(points), register(specs[0]))
                continue
            if len(refs) != len(points) or any(type(k) is not int or not 0 <= k < len(specs) for k in refs):
                raise InputError('invalid checkpoint timing references')
            # Slot order must follow first use, independent of table ordering.
            mapped = {k: register(specs[k]) for k in dict.fromkeys(refs)}
            indices = (mapped[k] for k in refs)
        else:
            indices = public_slots(points)
        for slot, run in groupby(indices):
            emit(sum(1 for _ in run), slot)
    # Frame the table separately from the fixed-width run stream.
    digest.update(struct.pack('>QQ', len(slots), 0))  # Zero length terminates the nonempty runs.
    for body in slots:
        digest.update(body.encode() + b'\0')
    result = None
    if writer:
        result = dict(json.loads(encoded), matter=_TimingRows(_plan_groups(plan), tuple(slots), bytes(runs)))
    return digest.digest(), result


def subcycled_signature(world, coupled, *, saving, local_repartition=False):
    """Collect fixed settings. Validated saves return the manifest signature on rank zero only."""
    from dataclasses import asdict
    from .checkpointing import _metadata_digest
    common_hash = local_hash = None
    response = coupled.response
    error = None
    # A closed session may already have released its context. Keep rejection collective.
    context = getattr(response, 'context', None)
    validated = getattr(context, '_validated_plan', None)
    timing_hash = None
    writer_only = validated is not None and saving and not local_repartition
    common = local = None
    try:
        if response.closed or response.failed:
            raise InputError('usable response required at a checkpoint boundary')
        if saving and response.step_index != coupled.step_index:
            raise InputError('electronic counter differs at checkpoint boundary')
        field = coupled.field
        if saving and field is not None and field.step_index != coupled.step_index * coupled.field_steps:
            raise InputError('field counter differs at checkpoint boundary')
        states = {}
        for point, state in response.states.items():
            if saving and getattr(state, 'steps', getattr(state, '_steps', None)) != coupled.step_index:
                raise InputError('material counter differs at checkpoint boundary')
            binding = (response._local_bindings if hasattr(response, '_local_bindings')
                       else response.bindings)[point]
            backend_identity = getattr(binding.backend, 'identity', None)
            model_identity = getattr(state, 'model_identity', None)
            from .embedded_tddft import NativeTDDFTBackend
            if isinstance(binding.backend, NativeTDDFTBackend):
                # Live-owner identities include the working directory. Persistence
                # pins fixed physics/runtime inputs, not a job's output location.
                backend_identity = {
                    'library_sha256': binding.backend.sha256,
                    'decomposition': list(binding.backend.decomposition),
                    'shared_model': binding.backend.shared_model,
                    'registry_model': binding.backend.registry_model,
                }
                probe = getattr(getattr(state, 'lib', None), 'sp_tddft_repartition_checkpoint_protocol', None)
                if probe is not None:
                    probe.argtypes = []
                    probe.restype = c.c_int
                    if probe() == 2:
                        backend_identity['electronic_repartition'] = 'orbital-k-space/2'
                model_identity = None
            elif getattr(state, 'checkpoint_format', None) == 'salmonpy.fast-hse-kmpi-native/3':
                probe = getattr(getattr(state, 'lib', None), 'sp_fast_hse_repartition_checkpoint_protocol', None)
                if probe is not None:
                    probe.argtypes = []
                    probe.restype = c.c_int
                    if probe() == 6:
                        backend_identity = {
                            'identity': backend_identity,
                            'decomposition': list(state.checkpoint_decomposition),
                            'electronic_repartition': 'hse-k-orbital/4',
                            'orbital_profile': bool(getattr(state, 'checkpoint_orbital_repartition', False)),
                            'mixed_profile': bool(getattr(state, 'checkpoint_orbital_repartition', False)
                                                  or math.prod(state.checkpoint_decomposition[2:]) > 1),
                            'spatial_profile': bool(getattr(state, 'checkpoint_orbital_repartition', False)
                                                    or math.prod(state.checkpoint_decomposition[2:]) > 1),
                        }
            states[str(point)] = {
                'key': binding.key,
                'provider': getattr(binding.provider, 'identity', None),
                'backend': backend_identity,
                'model': model_identity,
                'material_record': None if binding.material_record is None else dict(binding.material_record),
            }
        field_record = None
        if field is not None:
            manifest = field._manifest if isinstance(field, TimingManifest) else field.manifest
            field_record = {
                'input': field.calculation.input_text(),
                'assets': ({} if getattr(field, 'checkpoint_protocol', None) == 'salmonpy.direct-state/1'
                           else field.calculation.input_assets()),
                'library': manifest['library_sha256'],
                'points': field._grid_identity() if isinstance(field, TimingManifest) else manifest['grid_indices'],
                'decomposition': list(field.checkpoint_decomposition),
                'electronic_capacity': field.capacity // coupled.field_steps,
            }
        if (field_record is not None and getattr(field, 'checkpoint_protocol', None) == 'salmonpy.direct-state/1'
                and hasattr(field, 'execution_mode')):
            field_record['execution_mode'] = field.execution_mode
        if (field_record is not None and getattr(field, 'checkpoint_protocol', None) == 'salmonpy.direct-state/1'
                and getattr(field, '_tiled', False)):
            field_record['repartition_kind'] = 'coordinate-crystal/3'
        declaration = coupled._timing if hasattr(coupled, '_timing') else coupled.timing
        if not writer_only:
            declaration = timing_dict(declaration, cache=False)
        if validated is not None:
            if context.plan is not validated or context.group is not _plan_groups(validated)[context.group_id]:
                raise InputError('checkpoint signature plan replaced after agreement')
            if writer_only:
                timing_hash, timing = _save_timing(declaration, validated, world.rank == 0)
            else:
                timing = json.loads(json.dumps(declaration, allow_nan=False))
                timing_hash = _metadata_digest(timing)
            if world.rank == 0 or not (local_repartition or writer_only):
                if writer_only:
                    from .checkpointing import _SaveGroupRows
                    group_rows = _SaveGroupRows(validated, signature=True)
                else:
                    group_rows = [dict(name=g.name, role=g.role, ranks=g.ranks if local_repartition else list(g.ranks),
                                       point_ids=list(g.point_ids)) for g in _plan_groups(validated)]
                common = {'groups': group_rows, 'timing': timing}
            if world.rank == 0 and not writer_only:
                common_hash = _metadata_digest(common)
        else:
            common = json.loads(json.dumps({
                'groups': [asdict(group) for group in _plan_groups(context.plan)],
                'timing': declaration,
            }, allow_nan=False))
            common_hash = _metadata_digest(common)
        local = json.loads(json.dumps({'field': field_record, 'states': states}, allow_nan=False))
        local_hash = _metadata_digest(local)
    except Exception as exc:
        error = str(exc) or type(exc).__name__
    # All modes enter the same first collective, even on a local preparation failure.
    record = (error, common_hash, local_hash)
    if validated is None and (not hasattr(world, 'gather') or not hasattr(world, 'scatter')):
        # Minimal communicators used by standalone signature readers.
        if local_repartition:
            raise InputError('checkpoint repartition signature requires gather and scatter')
        records = world.allgather(record)
        refs, _, _ = _elect_descriptors(records, common, common_hash, getattr(world, 'size', len(records)), False)
        payloads = world.allgather(local if refs[world.rank] == world.rank else None)
        return _assemble_signature(common, refs, records, payloads)

    mode = saving, local_repartition
    if validated is not None:
        reports = _group_signature_reports(context, world.rank, (error, timing_hash, local_hash), mode, local)
        group_id, ordinal = context.group_id, context.solver_comm.rank
    else:
        records = world.gather((record, saving, local_repartition), root=0)
        tickets = None
        if world.rank == 0:
            try:
                for rank, (item, saving_mode, compact) in enumerate(records):
                    if saving_mode != saving or compact != local_repartition:
                        raise InputError('checkpoint signature modes differ')
                    records[rank] = item
                refs, tickets, token = _elect_descriptors(records, common, common_hash, world.size, local_repartition)
                if not local_repartition:
                    tickets = [(None, ref == rank, None, None) for rank, ref in enumerate(refs)]
            except Exception as exc:
                tickets = [(str(exc) or type(exc).__name__, False, None, None)] * world.size
        failure, elected, group_id, ordinal = world.scatter(tickets, root=0)
        del tickets
        if failure:
            raise InputError(failure)
        payloads = world.gather(local if elected else None, root=0)
    decision = plan = None
    if world.rank == 0:
        try:
            if validated is not None:
                result, token = _grouped_signature(_plan_groups(validated), reports, world.size, mode,
                                                   timing_hash, common, common_hash)
            else:
                result = _assemble_signature(common, refs, records, payloads)
            if local_repartition:
                plan = _RootPlan.capture(result)
                decision = (None, (result['steps'], token))
            elif writer_only:
                decision = (None, None)
            else:
                # Every participant already holds the verified common plan.
                decision = (None, {k: v for k, v in result.items() if k not in common})
        except Exception as exc:
            decision = (str(exc) or type(exc).__name__, None)
    failure, value = world.bcast(decision, root=0)
    if failure:
        raise InputError(failure)
    if writer_only:
        return result if world.rank == 0 else None
    if not local_repartition:
        return dict(value, **common)
    steps, token = value
    name = _plan_groups(validated)[group_id].name if validated is not None else common['groups'][group_id]['name']
    return _LiveSignature(world.rank, group_id, ordinal, name,
                          steps, token, json.dumps(local, allow_nan=False).encode(), plan)


def _elect_descriptors(records, common, common_hash, size, local_repartition):
    if len(records) != size or not records:
        raise InputError('checkpoint signature participant count differs')
    for rank, (message, _, _) in enumerate(records):
        if message is not None:
            raise InputError(f'checkpoint boundary/signature: rank={rank}: {message}')
    if any(key != common_hash for _, key, _ in records):
        raise InputError('checkpoint signature plans or timing differ across ranks')
    # Elect one sender per distinct descriptor within each solver group.
    # Rank-specific identities remain distinct even when the backend is shared.
    refs = [None] * len(records)
    tickets = [None] * size if local_repartition else None
    if local_repartition:
        # Common hash binds group order and timing. Fixed-width hashes in plan
        # order also determine descriptor election, references and capacity.
        token = hashlib.sha256(b'salmonpy.repartition/1' + common_hash)
    for group_id, group in enumerate(common['groups']):
        first = {}
        for ordinal, rank in enumerate(group['ranks']):
            if not 0 <= rank < len(records) or refs[rank] is not None:
                raise InputError('checkpoint signature rank partition differs')
            refs[rank] = first.setdefault(records[rank][2], rank)
            if local_repartition:
                token.update(records[rank][2])
                tickets[rank] = (None, refs[rank] == rank, group_id, ordinal)
    if None in refs:
        raise InputError('checkpoint signature has unassigned ranks')
    return refs, tickets, token.digest() if local_repartition else None


def _assemble_signature(common, refs, records, payloads):
    from .checkpointing import _metadata_digest
    if len(payloads) != len(refs):
        raise InputError('checkpoint signature descriptor count differs')
    descriptors = {}
    for rank, payload in enumerate(payloads):
        if refs[rank] != rank:
            if payload is not None:
                raise InputError('unexpected checkpoint signature sender')
            continue
        if payload is None or _metadata_digest(payload) != records[rank][2]:
            raise InputError('checkpoint signature descriptor differs from announced digest')
        descriptors[str(rank)] = payload
    return _signature_result(common, refs, descriptors)


def _signature_result(common, refs, descriptors):
    fields = [part['field'] for part in descriptors.values() if part['field'] is not None]
    if not fields:
        raise InputError('checkpoint requires a field group')
    capacities = {record['electronic_capacity'] for record in fields}
    if len(capacities) != 1:
        raise InputError('field capacities differ across ranks')
    result = {
        'steps': capacities.pop(),
        **common,
        'participants': refs,
        'descriptors': descriptors,
    }
    return result


def _signature_part(signature, rank):
    if isinstance(signature, _LiveSignature):
        if signature.rank != rank:
            raise ValueError('checkpoint descriptor belongs to another rank')
        return json.loads(signature.descriptor)
    ref = signature['participants'][rank]
    if 'descriptors' not in signature:
        return ref
    if type(ref) is not int or not 0 <= ref < len(signature['participants']):
        raise ValueError('invalid checkpoint descriptor reference')
    return signature['descriptors'][str(ref)]


def _signature_groups(signature):
    if 'groups' in signature:
        return signature['groups']
    return signature['participants'][0]['groups']


def _repartition_groups(saved, current):
    """Admit field and declared spatial/orbital/k repartition; map Python owners."""
    from copy import deepcopy
    from .checkpointing import _groups

    def normalize(signature):
        participants = signature['participants']
        shared = 'groups' in signature
        compact = 'descriptors' in signature
        groups = _groups(_signature_groups(signature), len(participants), reuse_ranks=compact)
        owners = 0
        parts = signature['descriptors'].values() if compact else participants
        if shared and ('timing' not in signature or any('groups' in p or 'timing' in p for p in parts)):
            raise ValueError('ambiguous checkpoint signature layout')
        result = {'steps': signature['steps'], 'groups': []}
        for group in groups:
            ranks = group['ranks']
            if compact:
                # Only self-references in this group are legal descriptor owners.
                # Discover them before checking forward references in solver order.
                unique = {}
                for rank in ranks:
                    ref = participants[rank]
                    if type(ref) is not int:
                        raise ValueError('checkpoint descriptor belongs to another group or is indirect')
                    if ref == rank:
                        if str(rank) not in signature['descriptors']:
                            raise ValueError('checkpoint descriptor inventory differs')
                        unique[rank] = deepcopy(_signature_part(signature, rank))
                if any(participants[rank] not in unique for rank in ranks):
                    raise ValueError('checkpoint descriptor belongs to another group or is indirect')
                owners += len(unique)
                first = unique[participants[ranks[0]]]
            else:
                unique = {rank: deepcopy(_signature_part(signature, rank)) for rank in ranks}
                first = unique[ranks[0]]
            for member in unique.values():
                if shared:
                    member['timing'] = signature['timing']
                elif member.pop('groups') != groups:
                    raise ValueError('repartition participant plans differ')
                if group['role'] == 'field':
                    if member['states'] or member['field'] is None:
                        raise ValueError('repartition field ownership differs')
                    member['field'].pop('decomposition')
                elif member['field'] is not None:
                    raise ValueError('repartition material ownership differs')
                else:
                    portable = bool(member['states'])
                    for item in member['states'].values():
                        if not isinstance(item, dict):
                            raise ValueError('repartition material descriptor is invalid')
                        backend = item.get('backend')
                        if isinstance(backend, dict) and backend.get('electronic_repartition') == 'hse-k-orbital/4':
                            decomposition = backend.get('decomposition')
                            if (not isinstance(decomposition, list) or len(decomposition) != 5
                                    or any(type(n) is not int or n < 1 for n in decomposition)
                                    or math.prod(decomposition) != len(group['ranks'])
                                    or (math.prod(decomposition[2:]) > 1
                                        and (decomposition[0] != 1
                                             or backend.get('spatial_profile') is not True
                                             or (decomposition[1] > 1
                                                 and backend.get('mixed_profile') is not True)))
                                    or (decomposition[1] > 1 and (decomposition[0] != 1
                                        or (backend.get('orbital_profile') is not True
                                            and not (math.prod(decomposition[2:]) > 1
                                                and backend.get('mixed_profile') is True))))):
                                raise ValueError('HSE repartition requires k-only or dense-ACE orbital ownership')
                        if not isinstance(backend, dict) or backend.get('electronic_repartition') not in ('orbital-k-space/2', 'hse-k-orbital/4'):
                            portable = False
                    if portable:
                        for item in member['states'].values():
                            item['backend']['decomposition'][:] = [None] * 5
                            item['backend'].pop('orbital_profile', None)
                            item['backend'].pop('spatial_profile', None)
                            item['backend'].pop('mixed_profile', None)
            if group['role'] == 'field':
                if any(member != first for member in unique.values()):
                    raise ValueError('repartition field inputs differ within group')
                members = [first]
            elif first['states'] and all(
                    isinstance(item.get('backend'), dict) and item['backend'].get('electronic_repartition') in ('orbital-k-space/2', 'hse-k-orbital/4')
                    for item in first['states'].values()):
                if any(member != first for member in unique.values()):
                    raise ValueError('repartition material inputs differ within group')
                members = [first]
            else:
                members = [unique[participants[rank] if compact else rank] for rank in ranks]
            result['groups'].append({
                'name': group['name'],
                'role': group['role'],
                'point_ids': group['point_ids'],
                'members': members,
            })
        # Exact partition plus checked self-references makes each owner globally unique.
        if compact and owners != len(signature['descriptors']):
            raise ValueError('checkpoint descriptor inventory differs')
        return result, groups

    old, old_groups = normalize(saved)
    new, new_groups = normalize(current)
    if old != new:
        raise ValueError('repartition fixed inputs, timing or material internal MPI layout differ')
    for old_group, new_group in zip(old_groups, new_groups):
        old_states = _signature_part(saved, old_group['ranks'][0])['states']
        new_states = _signature_part(current, new_group['ranks'][0])['states']
        for point, state in old_states.items():
            a, b = state.get('backend'), new_states[point].get('backend')
            if isinstance(a, dict) and a.get('electronic_repartition') == 'hse-k-orbital/4':
                x, y = a['decomposition'], b['decomposition']
                if math.prod(x[2:]) > 1 or math.prod(y[2:]) > 1:
                    if x[0] != 1 or y[0] != 1 or not (a.get('spatial_profile') is True and b.get('spatial_profile') is True):
                        raise ValueError('spatial repartition requires full-k dense-ACE ownership')
                    if (x[1] > 1 or y[1] > 1) and not (
                            a.get('mixed_profile') is True and b.get('mixed_profile') is True):
                        raise ValueError('mixed repartition requires explicit joint ownership')
                if (x[1] > 1 or y[1] > 1) and (x[0] != 1 or y[0] != 1):
                    raise ValueError('orbital repartition cannot change the k axis')
    return old_groups, new_groups


def _donor_rank(old_ranks, role, ordinal):
    return old_ranks[0 if role == 'field' else ordinal % len(old_ranks)]


def _distributed_source(manifest, signature, rank):
    """The distributor validated both plans and delivered just this rank's donor."""
    participants = manifest['compatibility']['participants']
    if not isinstance(participants, dict) or len(participants) != 1:
        raise ValueError('expected one checkpoint donor')
    source, = participants
    if isinstance(signature, _LiveSignature):
        old = _signature_groups(manifest['signature'])[signature.group_id]
        if signature.rank != rank or old['name'] != signature.group:
            raise ValueError('checkpoint signature owner differs')
        expected = _donor_rank(old['ranks'], old.get('role', 'material'), signature.ordinal)
        group = signature.group
    else:
        expected, group = _source_in_groups(_signature_groups(manifest['signature']),
                                            _signature_groups(signature), rank)
    if participants[source]['group'] != group or source != expected:
        raise ValueError('checkpoint donor does not match current rank')
    return source


def _source_in_groups(old_groups, new_groups, rank):
    for old, new in zip(old_groups, new_groups):
        try:
            ordinal = new['ranks'].index(rank)
        except ValueError:
            continue
        return _donor_rank(old['ranks'], new.get('role', 'material'), ordinal), new['name']
    raise ValueError('checkpoint rank outside current groups')


def _repartition_source(saved, current, rank):
    """The isolated diagnostic has no prior distributor admission."""
    return _source_in_groups(*_repartition_groups(saved, current), rank)[0]


def _repartition_map(saved, current):
    """Only individual packet distribution needs random access to every donor."""
    old_groups, new_groups = _repartition_groups(saved, current)
    mapping = [None] * len(current['participants'])
    for old_group, new_group in zip(old_groups, new_groups):
        for ordinal, rank in enumerate(new_group['ranks']):
            mapping[rank] = _donor_rank(old_group['ranks'], new_group['role'], ordinal)
    return mapping


def _repartition_identity(identity):
    """Only outer MPI owner numbers may change; material IDs remain bound."""
    value = _copy_json(identity)
    if value is not None:
        for point in value['point_metadata']['mpi_point_map']:
            point.pop('ranks')
    return value



def _group_rank_records(size):
    return os.name == 'posix' and size >= RANK_WIDTH


def _read_packed_index(root, rank):
    return json.loads(read_rank_record(root, rank))


def _read_rank_index(root, rank):
    path = root / f'rank-{rank}.json'
    _payload_stat(path)
    return json.loads(path.read_text(encoding='utf-8'))


def _history_part(part, count):
    rows = part['coupling_rows']
    history = part['scheduler_history']
    if (type(part['field_history_shard']) is not int or part['field_history_shard'] != 1
            or not isinstance(rows, list) or rows != part['field_port_rows']
            or rows != history['current_rows'] or history['field_owner'] is not True
            or any(type(i) is not int or not 0 <= i < count for i in rows)
            or len(set(rows)) != len(rows) or part['states']
            or part['step'] != history['step'] or history['J_accepted'] != part['J']):
        raise ValueError('invalid field history shard')
    metadata = {k: v for k, v in history.items()
                if k not in ('current_rows', 'J_accepted', 'initial_E', 'J_preceding')}
    source = {key: part[key] for key in ('J', 'response_A', 'field_A', 'field_E')}
    source['initial_E'] = history['initial_E']
    if history['J_preceding'] is not None:
        source['J_preceding'] = history['J_preceding']
    for values in source.values():
        block = np.asarray(values, dtype=float)
        if not rows and block.shape == (0,):
            continue
        if block.shape != (len(rows), 3) or not np.isfinite(block).all():
            raise ValueError('invalid field history vectors')
    return (metadata, tuple(source)), zip(rows, zip(*source.values()))


def _read_field_history(root, ranks, comm, field, owned, count, coordinate, step, *, port_checks=None, read_record=None):
    """Read each old field index once, independently of the verification pass."""
    read_record = read_record or _read_rank_index
    first = header = error = None
    if comm.rank == 0:
        try:
            first = read_record(root, ranks[0])
            if first['step'] != step:
                raise ValueError('checkpoint epochs differ')
            if 'field_history_shard' in first:
                header, _ = _history_part(first, count)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
    full = not hasattr(field, '_port_peers') or owned is None
    compact = coordinate and not full and port_checks is not None
    mode = (owned is None, full, count, coordinate, compact)
    error, header, expected = comm.bcast((error, header, mode), root=0)
    if error:
        raise ValueError(error)
    mask = getattr(field, 'current_rows', None)
    mask = None if mask is None else mask.tolist()
    if header is None:
        return _repartition_field_history(comm.bcast(first, root=0), mask), False

    def records():
        from .checkpointing import _metadata_digest
        if compact:
            from .coordinate_coupling import _donor_range
            assigned = _donor_range(len(ranks), comm)
        else:
            assigned = range(comm.rank, len(ranks), comm.size)
        for i in assigned:
            part = first if i == 0 else read_record(root, ranks[i])
            if compact:
                port_checks[i] = _metadata_digest([part['field_port_rows'], part['field_A'], part['field_E']])
            yield part

    full = full or (coordinate and not compact)
    from ._direct_response import agree_field_status
    issue = None
    if expected != mode:
        issue = 'inconsistent field history routing'
    agree_field_status(comm, issue)
    # configure() drops the striped directory after building the step routes.
    # Recreate it only for the checkpoint exchange, including on empty owners.
    layout = None
    if owned is not None and comm.size > 1:
        from ._direct_response import partition_ports
        layout = partition_ports(comm, owned, count)
    return _field_history_rows(records(), count, mask, owned, full, comm=comm,
                               header=header, layout=layout), True


def _field_history_rows(records, count, mask, owned, full_ports, *, comm=None, header=None, layout=None):
    """Validate shared copies at row % size, then route to current owners."""
    from ._direct_response import _sparse_messages, agree_field_status
    from itertools import islice
    error = None
    stripe = {}
    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)

    def outgoing():
        nonlocal error, header
        try:
            for part in records:
                spec, items = _history_part(part, count)
                if header is None:
                    header = spec
                if spec != header:
                    raise ValueError('inconsistent field history shards')
                for row, values in items:
                    yield row % size, (row, values)
        except Exception as exc:
            if comm is None:
                raise
            error = str(exc) or type(exc).__name__

    def exchange(items, tag):
        if size == 1:
            for _, item in items:
                yield item
            return
        items = iter(items)
        def packets():
            while chunk := list(islice(items, 1024)):
                buckets = {}
                for dest, item in chunk:
                    buckets.setdefault(dest, []).append(item)
                yield from buckets.items()
        for _, block in _sparse_messages(comm, packets(), tag):
            yield from block

    for row, values in exchange(outgoing(), 27142):
        if stripe.setdefault(row, values) != values:
            error = 'conflicting shared field history'
    if comm is not None:
        agree_field_status(comm, error)
    if header is None or len(stripe) != len(range(rank, count, size)):
        error = 'incomplete field history coverage'
    if comm is not None:
        agree_field_status(comm, error)
    elif error:
        raise ValueError(error)
    fixed, keys = header
    dense = set(keys) if owned is None else ({'field_A', 'field_E'} if full_ports else set())
    vectors = {}
    if dense:
        # Coordinate retile checks all donor ports. Do not replicate J or history.
        columns = [i for i, key in enumerate(keys) if key in dense]
        packet = [(row, tuple(values[i] for i in columns)) for row, values in stripe.items()]
        vectors.update({keys[i]: [None] * count for i in columns})
        for block in comm.allgather(packet) if size > 1 else (packet,):
            for row, values in block:
                for i, value in zip(columns, values):
                    vectors[keys[i]][row] = value
    if owned is not None:
        selected = [i for i, key in enumerate(keys) if key not in dense]

        def replies():
            for row, values in stripe.items():
                payload = tuple(values[i] for i in selected)
                for dest in layout.owners.get(row, ()) if size > 1 else (0,):
                    yield dest, (row, payload)

        local = dict(exchange(replies(), 27143))
        for column, i in enumerate(selected):
            vectors[keys[i]] = [local[int(row)][column] for row in owned]
    history = dict(fixed, current_rows=mask, J_accepted=vectors['J'],
                   initial_E=vectors.pop('initial_E'), J_preceding=vectors.pop('J_preceding', None))
    result = dict(vectors, step=fixed['step'], states={}, scheduler_history=history)
    if owned is not None:
        result['coupling_rows'] = owned.tolist()
        if not dense:
            result['field_port_rows'] = result['coupling_rows']
    return result


def _repartition_field_history(data, rows):
    """Retain leader-global vectors while binding the receiving field mask."""
    result = _copy_json(data)
    if result['scheduler_history']['field_owner'] is not True:
        raise ValueError('repartition requires field history from a field owner')
    result['scheduler_history']['current_rows'] = rows
    return result


def lmc_checkpoint(coupled, *, comm, connections, storage_root, generation=None,
                   checkpoint=None, after_stage=None, before_publish=None):
    """Explicit LMC new-connection strategy; native checkpoint branches unchanged.

    This internal route does not advertise retry:in-process for external codes.
    All caller-owned host ranks enter it together, outside propagation callbacks.
    """
    from ._lmc_checkpoint import coupled_checkpoint
    return coupled_checkpoint(
        coupled, comm=comm, connections=connections, storage_root=storage_root,
        generation=generation, checkpoint=checkpoint, after_stage=after_stage,
        before_publish=before_publish,
    )
