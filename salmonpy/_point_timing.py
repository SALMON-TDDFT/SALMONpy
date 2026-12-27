"""Keep collective timing declarations compact until public dictionary access."""
from bisect import bisect_right
from copy import deepcopy
import json
import hashlib
import os
from uuid import uuid4


class PointTiming:
    def __init__(self, plan, common, groups):
        self.plan = plan
        self.common = common
        self.groups = groups

    def items(self):
        from .distributed import _plan_groups
        for i, group in enumerate(_plan_groups(self.plan)):
            packet = self.groups[i] if self.groups is not None else None
            specs, indices = packet if packet is not None else ((self.common,), ())
            for j, point in enumerate(group.point_ids):
                yield point, specs[indices[j] if indices else 0]

    def expand(self):
        return {point: deepcopy(record) for point, record in self.items()}


def timing_dict(record, *, cache):
    if record is not None and isinstance(record.get('matter'), PointTiming):
        if not cache:
            record = record.copy()
        record['matter'] = record['matter'].expand()
    return record


_OWNER_KEY = 'current_rows_by_field_rank'


class FieldRows:
    """One immutable buffer for manifest output and legacy current scatter."""
    def __init__(self, values, offsets):
        values.setflags(write=False)
        offsets.setflags(write=False)
        self.values = values
        self.offsets = offsets

    def __len__(self):
        return len(self.offsets) - 1

    def __iter__(self):
        for start, stop in zip(self.offsets, self.offsets[1:]):
            yield self.values[start:stop]

    def expand(self):
        return [part.tolist() for part in self]


class _JSONList(list):
    """Iterable list view for json.dump's streaming encoder only."""
    def __init__(self, source, convert):
        self.source = source
        self.convert = convert

    def __len__(self):
        return len(self.source)

    def __iter__(self):
        return map(self.convert, self.source)


_OWNER_ROWS = 4096
_OWNER_FIRST = b'\n      '
_OWNER_SEPARATOR = ',\n      '
_OWNER_END = b'\n  ]\n}\n'
_DECIMAL_THRESHOLDS = tuple(10**power for power in range(1, 19))


def _owner_length(rows, rank, size):
    """Exact formatted byte length for validated, nonnegative signed row indices."""
    import numpy as np
    count = len(rows)
    length = len(b'    [' if rank == 0 else b',\n    [')
    if rank == size - 1:
        length += len(_OWNER_END)
    if not count:
        return length + 1
    length += len(_OWNER_FIRST) + (count - 1) * len(_OWNER_SEPARATOR) + len(b'\n    ]')
    # Every number has a units digit. Count one additional digit per power
    # of ten reached. Integer comparisons stay exact beyond float64 precision.
    length += count
    if count < 32:
        return length + sum(bisect_right(_DECIMAL_THRESHOLDS, int(value)) for value in rows)
    for start in range(0, count, _OWNER_ROWS):
        part = np.asarray(rows[start:start + _OWNER_ROWS])
        maximum = int(part.max())
        for threshold in _DECIMAL_THRESHOLDS:
            if threshold > maximum:
                break
            length += int(np.count_nonzero(part >= threshold))
    return length


def _owner_blocks(rows, rank, size):
    """Encode each bounded batch once with the manifest's exact indentation."""
    yield b'    [' if rank == 0 else b',\n    ['
    for start in range(0, len(rows), _OWNER_ROWS):
        part = rows[start:start + _OWNER_ROWS]
        values = part.tolist() if hasattr(part, 'tolist') else list(map(int, part))
        body = json.dumps(values, separators=(_OWNER_SEPARATOR, ':'))[1:-1]
        yield (_OWNER_SEPARATOR.encode('ascii') if start else _OWNER_FIRST) + body.encode('ascii')
    yield b'\n    ]' if len(rows) else b']'
    if rank == size - 1:
        yield _OWNER_END


_OWNER_GROUP = 8
_OWNER_BUFFER = 128 * 1024
_OWNER_TAG = 27138


def _owner_packets(rows, rank, size, offset, length):
    """Coalesce small fragments and mark the last message, even for an empty tile."""
    end = offset + length
    buffer = bytearray()
    for block in _owner_blocks(rows, rank, size):
        if len(block) > _OWNER_BUFFER:
            raise ValueError('oversized owner block')
        if len(buffer) + len(block) > _OWNER_BUFFER:
            yield offset, bytes(buffer), False
            offset += len(buffer)
            buffer.clear()
        buffer.extend(block)
    if offset + len(buffer) != end:
        raise ValueError('owner extent changed')
    yield offset, bytes(buffer), True


def _write_owner_group(comm, path, rows, offset, length, error):
    """Only the first rank opens the file. Drain peers even on local I/O failure."""
    writer = comm.rank // _OWNER_GROUP * _OWNER_GROUP
    packets = _owner_packets(rows, comm.rank, comm.size, offset, length)
    if comm.rank != writer:
        while not error:
            try:
                packet = next(packets)
            except Exception as exc:
                error = str(exc) or type(exc).__name__
                break
            comm.ssend(packet, dest=writer, tag=_OWNER_TAG)
            if packet[2]:
                return None
        # A failed producer still terminates its stream. It reports the cause
        # itself in the field agreement after all writers close their files.
        comm.ssend((offset, b'', True), dest=writer, tag=_OWNER_TAG)
        return error

    out = None
    if not error:
        try:
            out = path.open('r+b', buffering=_OWNER_BUFFER)
            out.seek(offset)
            for _, block, _ in packets:
                if out.write(block) != len(block):
                    raise OSError('short owner write')
        except Exception as exc:
            error = str(exc) or type(exc).__name__
    producer_failed = False
    for source in range(writer + 1, min(writer + _OWNER_GROUP, comm.size)):
        last = False
        while not last:
            start, block, last = comm.recv(source=source, tag=_OWNER_TAG)
            # Empty payload is reserved for a producer's error terminator.
            # Do not mask its diagnostic with a downstream offset mismatch.
            if not block:
                producer_failed = True
            if error or producer_failed:
                continue
            try:
                if out.tell() != start:
                    raise OSError('noncontiguous owner extent')
                if out.write(block) != len(block):
                    raise OSError('short owner write')
            except Exception as exc:
                error = str(exc) or type(exc).__name__
    if out is not None:
        try:
            out.close()
        except Exception as exc:
            error = error or str(exc) or type(exc).__name__
    return error


def _owner_slices(packets, base, total, writers):
    """Intersect each encoded fragment with equal byte ranges, even inside a row."""
    for start, block, _ in packets:
        used = 0
        while used < len(block):
            pos = start + used - base
            if not 0 <= pos < total:
                raise ValueError('owner fragment outside manifest')
            # Inverse of floor(i * total / writers), including exact boundaries.
            index = ((pos + 1) * writers - 1) // total
            stop = (index + 1) * total // writers
            count = min(stop - pos, len(block) - used)
            yield index * _OWNER_GROUP, (base + pos, block[used:used + count])
            used += count


def _write_balanced_owners(comm, path, rows, base, offset, length, error):
    """Route bounded fragments directly to writers, without a global size table."""
    from ._direct_response import _sparse_messages, agree_field_status, field_any
    last = comm.size - 1
    total = comm.bcast(offset + length - base if comm.rank == last else None, root=last)
    writers = (comm.size + _OWNER_GROUP - 1) // _OWNER_GROUP
    index, remainder = divmod(comm.rank, _OWNER_GROUP)
    start = base + index * total // writers
    stop = base + (index + 1) * total // writers
    written = 0
    out = buffer = None
    if not remainder and not error:
        try:
            # Small extents can arrive out of order from many ranks. Coalesce
            # them into one write without allocating an unbounded extent.
            if stop - start <= _OWNER_BUFFER:
                buffer = bytearray(stop - start)
            out = path.open('r+b', buffering=_OWNER_BUFFER)
        except Exception as exc:
            error = str(exc) or type(exc).__name__

    def outgoing():
        nonlocal error
        try:
            packets = _owner_packets(rows, comm.rank, comm.size, offset, length)
            yield from _owner_slices(packets, base, total, writers)
        except Exception as exc:
            error = error or str(exc) or type(exc).__name__

    for _, (position, block) in _sparse_messages(comm, outgoing(), _OWNER_TAG):
        if error:
            continue
        try:
            if remainder or position < start or position + len(block) > stop:
                raise ValueError('misrouted owner fragment')
            if buffer is not None:
                begin = position - start
                buffer[begin:begin + len(block)] = block
            else:
                if out.tell() != position:
                    out.seek(position)
                if out.write(block) != len(block):
                    raise OSError('short owner write')
            written += len(block)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
    if out is not None:
        try:
            with out:
                if buffer is not None and not error and written == len(buffer):
                    out.seek(start)
                    if out.write(buffer) != written:
                        raise OSError('short owner write')
        except Exception as exc:
            error = error or str(exc) or type(exc).__name__
    # Report the originating failure before checking for missing bytes at peers.
    agree_field_status(comm, error)
    if field_any(comm, not remainder and written != stop - start):
        from .errors import InputError
        raise InputError('incomplete owner extent')


def _owner_header(path, metadata):
    # Keep the owner array last so every rank can determine its own extent.
    with path.open('xb') as out:
        extent = None
        grid = metadata.pop('grid_indices', None)
        if grid is not None:
            # A fixed prefix keeps the extent stable across status/timing updates.
            out.write(b'{\n  "grid_indices": [\n')
            start = out.tell()
            digest = hashlib.sha256()
            from itertools import islice
            rows = iter(grid)
            count = 0
            while batch := list(islice(rows, _OWNER_ROWS)):
                block = json.dumps(batch, separators=(',', ':'))[1:-1].encode('ascii')
                count += len(batch)
                block += b',\n' if count < len(grid) else b'\n'
                digest.update(block)
                out.write(block)
            extent = (start, out.tell() - start, digest.digest(), count)
            out.write(b'  ]')
        pieces = json.JSONEncoder(indent=2).iterencode(metadata)
        if extent is not None:
            next(pieces)  # opening brace
            if metadata:
                out.write(b',')
        for piece in pieces:
            out.write(piece.encode('utf-8'))
        if metadata:
            out.seek(-2, 1)  # Replace the final newline and closing brace.
            out.write(b',')
        elif extent is None:
            out.seek(-1, 1)
        else:
            out.write(b',')
        out.write(b'\n  "current_rows_by_field_rank": [\n')
        return out.tell(), extent


def _owner_version(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class _GridMap:
    """Share immutable regular layers or store compact indices for arbitrary maps."""
    def __init__(self, indices, *, layer_cells=None):
        import math
        import numpy as np
        if indices.dtype.kind == 'u' and indices.dtype.itemsize >= np.dtype(np.intp).itemsize:
            indices = indices.astype(np.intp)
        # Canonical triples are independent of rank layout and compression width.
        digest = hashlib.sha256()
        maximum = np.zeros(3, dtype=np.int64)
        for start in range(0, len(indices), _OWNER_ROWS):
            block = indices[start:start + _OWNER_ROWS]
            digest.update(np.ascontiguousarray(block, dtype='<i4'))
            maximum = np.maximum(maximum, block.max(axis=0))
        self.sha256 = digest.hexdigest()
        self.shape = tuple(int(x) + 1 for x in maximum)
        self._layer_cells = layer_cells
        if layer_cells is not None:
            if len(layer_cells) != len(indices):
                raise ValueError('field grid layer count differs')
            self.codes = None
            return
        size = math.prod(self.shape)
        if size > np.iinfo(np.intp).max:
            # A sparse map need not fit in one linear address.
            self.codes = indices.astype(np.int32, copy=True)
        else:
            self.codes = np.empty(len(indices), dtype=np.min_scalar_type(size - 1))
            for start in range(0, len(indices), _OWNER_ROWS):
                block = slice(start, start + _OWNER_ROWS)
                self.codes[block] = np.ravel_multi_index(tuple(indices[block].T), self.shape)

    def release(self, path, extent):
        if extent[-1] != len(self):
            raise ValueError('field grid extent count differs')
        self._published = path, extent
        self._layer_cells = None
        self.codes = None

    def _published_blocks(self):
        import numpy as np
        path, (start, remaining, expected, count) = self._published
        digest = hashlib.sha256()
        with path.open('rb') as src:
            src.seek(start)
            while remaining:
                block = src.readline(min(remaining, 40 * _OWNER_ROWS))
                if not block.endswith(b'\n'):
                    raise ValueError('truncated field grid extent')
                remaining -= len(block)
                digest.update(block)
                batch = json.loads(b'[' + block.rstrip(b',\n') + b']')
                if len(batch) != min(count, _OWNER_ROWS):
                    raise ValueError('field grid extent count differs')
                count -= len(batch)
                yield np.asarray(batch, dtype=np.int32)
        if count or digest.digest() != expected:
            raise ValueError('field grid extent changed')

    def decode(self, rows=slice(None)):
        import numpy as np
        if self._layer_cells is not None:
            # The layer map is one-based. Do not allocate an all-site arange
            # when only a handful of local rows are requested.
            order = range(len(self))
            if isinstance(rows, slice):
                selected = order[rows]
            else:
                keys = np.asarray(rows)
                if keys.ndim == 0:
                    return np.asarray(self._layer_cells[order[rows]+1], dtype=np.int32)
                if keys.dtype.kind == 'b':
                    if keys.shape != (len(self),):
                        raise IndexError('field grid mask size differs')
                    keys = np.flatnonzero(keys)
                selected = keys
            result = np.empty((len(selected), 3), dtype=np.int32)
            for i, row in enumerate(selected):
                result[i] = self._layer_cells[order[row]+1]
            return result
        if self.codes is None:
            result = np.empty((len(self), 3), dtype=np.int32)
            for i, block in enumerate(self._published_blocks()):
                result[i * _OWNER_ROWS:i * _OWNER_ROWS + len(block)] = block
            return result[rows]
        codes = self.codes[rows]
        if codes.ndim == 2:
            return codes.copy()
        return np.column_stack(np.unravel_index(codes.astype(np.intp, copy=False),
                                               self.shape)).astype(np.int32)

    def __len__(self):
        if self._layer_cells is not None:
            return len(self._layer_cells)
        return len(self.codes) if self.codes is not None else self._published[1][-1]

    def __iter__(self):
        if self.codes is None and self._layer_cells is None:
            yield from self.decode()
            return
        for start in range(0, len(self), _OWNER_ROWS):
            yield from self.decode(slice(start, start + _OWNER_ROWS))


class TimingManifest:
    def _grid_identity(self):
        if not hasattr(self, '_grid_map'):
            return self._manifest['grid_indices']
        return {'count': len(self._grid_map), 'xyz_i32le_sha256': self._grid_map.sha256}

    def _grid_list(self):
        if hasattr(self, '_grid_map'):
            return self._grid_map.decode().tolist()
        return self._manifest['grid_indices']

    def _geometry_output(self, result, stream):
        if not hasattr(self, '_grid_map'):
            return
        result.setdefault('grid_indices', _JSONList(self._grid_map, lambda row: row.tolist()))
        if hasattr(self, '_grid_volumes'):
            if 'point_ids' not in result:
                result['point_ids'] = self.point_ids if stream else list(self.point_ids)
            result.setdefault('point_volumes_bohr3', _JSONList(self._grid_volumes, float))
        else:
            axes = self.calculation.geometry.grid.coordinates
            result.setdefault('sample_positions_bohr', _JSONList(
                self._grid_map, lambda row: [float(axis[i]) for axis, i in zip(axes, row)]))
        if not stream:
            for key, value in result.items():
                if isinstance(value, _JSONList):
                    result[key] = list(value)


    @property
    def manifest(self):
        if _OWNER_KEY not in self._manifest and hasattr(self, '_owner_path'):
            # Public access is local, including after the communicator closes.
            with self._owner_path.open('rb') as src:
                if _owner_version(os.fstat(src.fileno())) != self._owner_version:
                    raise ValueError('field manifest was replaced')
                # Skip the potentially large timing and geometry sections.
                src.seek(self._owner_offset)
                data = src.read()
                if not data.endswith(b'  ]\n}\n') or _owner_version(os.fstat(src.fileno())) != self._owner_version:
                    raise ValueError('field manifest changed during read')
                self._manifest[_OWNER_KEY] = json.loads(b'[' + data[:-2])
        rows = self._manifest.get(_OWNER_KEY)
        if isinstance(rows, FieldRows):
            self._manifest[_OWNER_KEY] = rows.expand()
        if 'time_coupling' in self._manifest:
            timing_dict(self._manifest['time_coupling'], cache=True)
        self._geometry_output(self._manifest, False)
        return self._manifest

    @manifest.setter
    def manifest(self, value):
        self._manifest = value

    def _output_manifest(self, *, stream=False):
        result = self._manifest.copy()
        self._geometry_output(result, stream)
        rows = result.get(_OWNER_KEY)
        if isinstance(rows, FieldRows):
            result[_OWNER_KEY] = (_JSONList(rows, lambda part: _JSONList(part, int))
                                  if stream else rows.expand())
        if 'time_coupling' in result:
            result['time_coupling'] = timing_dict(result['time_coupling'], cache=False)
        return result

    def _save_manifest(self, path):
        # Finish encoding before replacing a previously published manifest.
        temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
        stream = temporary.open('x', encoding='utf-8')
        try:
            with stream:
                json.dump(self._output_manifest(stream=True), stream, indent=2)
                stream.write('\n')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def _save_distributed_manifest(self, path, comm):
        import numpy as np
        from ._direct_response import agree_field_status
        root = comm.rank == 0
        temporary = None
        try:
            header = None
            if root:
                try:
                    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
                    metadata = self._output_manifest(stream=True)
                    metadata.pop(_OWNER_KEY, None)
                    header = (None, temporary.name, _owner_header(temporary, metadata))
                except Exception as exc:
                    header = (str(exc) or type(exc).__name__, None, None)
            error, name, base = comm.bcast(header, root=0)
            if error:
                from .errors import InputError
                raise InputError(error)
            base, extent = base
            temporary = path.with_name(name)
            rows = self.current_rows
            length = 0
            try:
                length = _owner_length(rows, comm.rank, comm.size)
            except Exception as exc:
                error = str(exc) or type(exc).__name__
            prefix = np.empty(1, dtype=np.int64)
            comm.Exscan(np.array([length], dtype=np.int64), prefix)
            # The rank-zero Exscan result is undefined.
            offset = base if root else base + int(prefix[0])
            if comm.size <= _OWNER_GROUP:
                error = _write_owner_group(comm, temporary, rows, offset, length, error)
                agree_field_status(comm, error)
            else:
                _write_balanced_owners(comm, temporary, rows, base, offset, length, error)
            if root:
                try:
                    version = _owner_version(temporary.stat())
                    temporary.replace(path)
                    self._owner_path = path
                    self._owner_offset = base
                    self._owner_version = version
                    self._manifest.pop(_OWNER_KEY, None)
                except Exception as exc:
                    error = str(exc) or type(exc).__name__
            agree_field_status(comm, error)
            if not root and extent is not None and hasattr(self, '_grid_map'):
                self._grid_publication = path, extent
        finally:
            if root and temporary is not None:
                temporary.unlink(missing_ok=True)
