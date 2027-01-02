"""Volume-adjoint crystal-current ports for coordinate-grid E/H states.

Field ranks own Cartesian tiles. Electronic groups retain their
own MPI decomposition. All interpolation, injection, integration and work are
computed by Fortran; Python owns scheduling and direct persistence.
"""
import ctypes as c
import hashlib
from contextlib import ExitStack, contextmanager
from copy import copy
import io
import math
import os
import struct
import zlib
import sys
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from ._coordinate_planes import PlaneWriter, plane_selection
from ._direct_response import agree_field_map, partition_ports, agree_field_status, field_any
from ._point_timing import TimingManifest, _GridMap
from .errors import InputError, RuntimeFailure
from .fdtd import FDTDState, MPIFDTDState
from ._checkpoint_inventory import RecordStream
from .checkpointing import CheckpointCapability
from ._material_handles import _HistoryMix, default_kernel_api, kernel_function


def _coordinate_report(plan, points, shape, baseline, masks=None):
    from ._direct_response import _field_grid_alternatives, compare_field_grids, _joint_layer_grids
    grids = [baseline, *_field_grid_alternatives(shape, baseline, coordinate=True)]
    if masks is not None:
        return _joint_layer_grids(plan, points, shape, grids, coordinate=True, masks=masks)
    report = compare_field_grids(plan, points, shape, grids, coordinate=True)
    base = report['candidates'][0]
    best = next(r for r in report['candidates'] if r['grid'] == report['selected'])
    if (best['peak_messages'], best['peak_bytes']) >= (base['peak_messages'], base['peak_bytes']):
        report['selected'] = base['grid']
    return report


def _select_coordinate_grid(comm, plan, points, shape, baseline):
    """Only the field leader screens layouts. Broadcast a decision or failure."""
    decision = report = None
    if comm.rank == 0:
        try:
            report = _coordinate_report(plan, points, shape, baseline)
            decision = report['selected'], None
        except Exception as exc:
            decision = None, f'{type(exc).__name__}: {exc}'
    grid, error = comm.bcast(decision, root=0)
    if error:
        raise InputError(error)
    return grid, report


class _StoredZipPlan(RecordStream):
    """Retain ZIP metadata and producers instead of a complete archive.

    zipfile rewrites each local header after computing its CRC. Only exact
    replacements are allowed. The final sequential pass checks borrowed data.
    """

    def __init__(self):
        self.pos = 0
        self.size = 0
        self.parts = {}
        self.borrowing = False

    def __bool__(self):
        # ZipFile checks stream truthiness even before writing the first header.
        return True


    def __len__(self):
        return self.size

    def tell(self):
        return self.pos

    def seek(self, pos):
        if not 0 <= pos <= self.size:
            raise ValueError('invalid ZIP position')
        self.pos = pos
        return pos

    def flush(self):
        pass

    def write(self, data):
        n = len(data)
        if not n:
            return 0
        if not self.borrowing:
            if self.pos != self.size and self.parts[self.pos][0] != n:
                raise ValueError('invalid ZIP header replacement')
            self.parts[self.pos] = (n, bytes(data), None)
        self.pos += n
        self.size = max(self.size, self.pos)
        return n

    def defer(self, member, blocks, *, digest=None, nested=False):
        import zlib
        start = self.pos
        crc = 0
        self.borrowing = True
        try:
            for block in blocks():
                if not nested:
                    crc = zlib.crc32(block, crc)
                if digest is not None:
                    digest.update(block)
                member.write(block)
        finally:
            self.borrowing = False
        if self.pos > start:
            # Nested plans already verify all borrowed ranges and own the
            # immutable remainder. ZipFile calculates the actual member CRC.
            self.parts[start] = (self.pos-start, blocks, None if nested else crc)

    def blocks(self):
        import zlib
        for length, data, expected in self.parts.values():
            if isinstance(data, bytes):
                view = memoryview(data)
                for start in range(0, length, 65536):
                    yield view[start:start+65536]
            else:
                crc = 0
                size = 0
                for block in data():
                    if expected is not None:
                        crc = zlib.crc32(block, crc)
                    size += len(block)
                    yield block
                if size != length or (expected is not None and crc != expected):
                    raise ValueError('coordinate checkpoint changed during write')


class _AnalysisRows:
    """One column group in the coordinate log, with a separate origin for work."""
    def __init__(self, log, columns, offset=0):
        self.log, self.columns, self.offset = log, columns, offset

    def __len__(self):
        return self.log.count - self.offset

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, stride = index.indices(len(self))
            if stride != 1:
                return np.asarray(self)[index]
            return self.log.read(start+self.offset, max(start, stop)+self.offset, self.columns)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = self[index:index+1][0]
        return row.tolist() if self.offset else row

    def __array__(self, dtype=None, copy=None):
        return self[:].astype(dtype or np.float64, copy=False)


def _node_scratch(comm, mpi, steps):
    """Open independent file descriptions on one node, then remove the name."""
    if os.name != 'posix' or mpi is None or not isinstance(comm, mpi.Comm):
        return None
    import fcntl
    if not hasattr(fcntl, 'flock'):
        return None
    node = comm.Split_type(mpi.COMM_TYPE_SHARED, key=comm.rank)
    handle = name = None
    try:
        if node.size == 1:
            return None
        token = None
        if not node.rank:
            try:
                fd, name = tempfile.mkstemp(prefix='coordinate-analysis-')
                handle = os.fdopen(fd, 'r+b', buffering=0)
                stat = os.fstat(fd)
                token = (name, stat.st_dev, stat.st_ino, steps)
            except OSError:
                pass
        token = node.bcast(token, root=0)
        if token is None:
            return None
        try:
            if node.rank:
                handle = open(token[0], 'r+b', buffering=0)
            stat = os.fstat(handle.fileno())
            if (stat.st_dev, stat.st_ino, steps) != token[1:]:
                handle.close()
                handle = None
            if handle is not None:
                fcntl.flock(handle, fcntl.LOCK_EX)
                fcntl.flock(handle, fcntl.LOCK_UN)
        except OSError:
            if handle is not None:
                handle.close()
            handle = None
        node.Barrier()
        if handle is None:
            return None
        return handle, node.rank, node.size
    finally:
        node.Free()
        if name is not None:
            os.unlink(name)


class _AnalysisLog:
    """Lossless blocks with an on-disk index and a two-block read cache."""
    capacity = 2048
    columns = (slice(0, 10), slice(10, 21), slice(21, 26), slice(26, 33))

    index = struct.Struct('<QII')

    def __init__(self, histories, work, steps, scratch):
        self.tail = np.empty((self.capacity, 35), dtype=np.float64)
        self.count = 0
        if len(histories) != 4 or any(len(h) != len(work)+1 for h in histories):
            raise InputError('coordinate work and observation lengths differ')
        self.shared = scratch is not None
        self.cached = {}
        self.limit = max(1, steps // self.capacity)
        if self.shared:
            handle, self.rank, size = scratch
            self.file = os.fdopen(os.dup(handle.fileno()), 'r+b', buffering=0)
        else:
            self.file = tempfile.TemporaryFile(buffering=0)
            self.rank, size = 0, 1
        self.data_start = self.index.size*self.limit*size
        self.flushed = 0
        try:
            for i, rows in enumerate(zip(*histories)):
                self.append(rows, work[i-1] if i else (0., 0.))
        except BaseException:
            self.file.close()
            raise

    def prepare(self):
        if self.count == self.flushed or self.count % self.capacity:
            return
        # Group the same byte of each double together. No floating-point transforms.
        raw = memoryview(self.tail).cast('B')
        shuffled = self.tail.view(np.uint8).T.copy()
        # Incompressible input should not pay for deflating a full block.
        sample = shuffled[:, :32].copy()
        estimate = len(zlib.compress(sample, 1))
        if estimate >= sample.nbytes:
            packed = raw
        elif estimate * 10 >= sample.nbytes * 9:
            # Avoid dictionary searches across noisy mantissas.
            encoder = zlib.compressobj(1, strategy=zlib.Z_RLE)
            packed = encoder.compress(shuffled) + encoder.flush()
        else:
            packed = zlib.compress(shuffled, 1)
        payload = packed if len(packed) < len(raw) else raw
        entry = self._entry(self.count // self.capacity - 1)
        checksum = zlib.crc32(raw, zlib.crc32(struct.pack('<Q', entry)))
        if self.shared:
            import fcntl
            fcntl.flock(self.file, fcntl.LOCK_EX)
        try:
            offset = max(self.data_start, self.file.seek(0, os.SEEK_END))
            self.file.seek(offset)
            if self.file.write(payload) != len(payload):
                raise OSError('short coordinate history write')
        finally:
            if self.shared:
                fcntl.flock(self.file, fcntl.LOCK_UN)
        self.file.seek(entry)
        if self.file.write(self.index.pack(offset, len(payload), checksum)) != self.index.size:
            raise OSError('short coordinate history index write')
        self.flushed = self.count

    def _entry(self, block):
        if not 0 <= block < self.limit:
            raise InputError('coordinate analysis exceeds field step capacity')
        return (self.rank*self.limit + block)*self.index.size

    def _load(self, block):
        if block in self.cached:
            return self.cached[block]
        position = self._entry(block)
        self.file.seek(position)
        entry = self.file.read(self.index.size)
        if len(entry) != self.index.size:
            raise OSError('short coordinate history read')
        offset, length, crc = self.index.unpack(entry)
        size = self.tail.nbytes
        if offset < self.data_start or not 0 < length <= size:
            raise OSError('invalid coordinate history index')
        self.file.seek(offset)
        raw = self.file.read(length)
        if len(raw) != length:
            raise OSError('short coordinate history read')
        if length < size:
            decoder = zlib.decompressobj()
            try:
                raw = decoder.decompress(raw, size+1)
            except zlib.error as exc:
                raise OSError('damaged coordinate history') from exc
            if not decoder.eof or decoder.unused_data or len(raw) != size:
                raise OSError('invalid coordinate history length')
            raw = np.frombuffer(raw, np.uint8).reshape(-1, self.capacity).T.copy()
        if zlib.crc32(raw, zlib.crc32(struct.pack('<Q', position))) != crc:
            raise OSError('damaged coordinate history')
        # A time slice crossing a boundary is visited for each observation group.
        if len(self.cached) == 2:
            del self.cached[next(iter(self.cached))]
        self.cached[block] = np.frombuffer(raw, np.float64).reshape(self.tail.shape)
        return self.cached[block]

    def append(self, rows, work):
        self.prepare()
        row = self.tail[self.count % self.capacity]
        for columns, values in zip(self.columns, rows, strict=True):
            row[columns] = values
        row[33:] = work
        self.count += 1

    def read(self, start, stop, columns):
        result = np.empty((stop-start, columns.stop-columns.start))
        base = (self.count-1)//self.capacity*self.capacity
        cursor = start
        while cursor < min(base, stop):
            block, pos = divmod(cursor, self.capacity)
            n = min(self.capacity-pos, stop-cursor)
            result[cursor-start:cursor-start+n] = self._load(block)[pos:pos+n, columns]
            cursor += n
        if cursor < stop:
            result[cursor-start:] = self.tail[cursor-base:stop-base, columns]
        return result


class _PortWorkspace:
    """Native output lanes owned by one local state and one port layout."""

    def __init__(self, indices, local):
        self.indices = indices
        count = len(indices)
        # The ABI requires at least one row. Index zero deposits no current.
        self.size = max(1, count)
        self.dummy = None
        if not count:
            self.dummy = np.zeros((1, 3))
            indices = np.zeros((1, 3), dtype=np.int32)
        self.native_indices = indices
        self.index_ptr = indices.ctypes.data
        self.work = np.empty(2)
        self.buffers = local._buffers
        self.fields = local._fields
        # Pin the destinations as well as caching their addresses.
        self.destinations = (self.work, *self.buffers, self.fields)
        tail = tuple(v.ctypes.data for v in self.destinations)
        self.lanes = []
        for _ in range(2):
            e = np.empty((self.size, 3))
            volumes = np.empty(self.size)
            args = (e.ctypes.data, volumes.ctypes.data, *tail)
            self.lanes.append((e[:count], volumes[:count], args))
        self.next_lane = 0


class CoordinateEHField(TimingManifest):
    """A/c-driven crystal coupling over an owned nonuniform FDTD state.

    points maps each response point ID to a zero-based primal-node index (i,j,k).
    The represented macroscopic volume is the node's dual volume. Six adjacent
    E edges must be in vacuum outside PML; CP/LD materials occupy other regions.
    analysis_interval_steps selects absolute optical steps for diagnostics:
    None disables recording, 1 records all, N records multiples of N.
    This is a crystal macrocell model, not spatial molecular feedback.
    """
    checkpoint_protocol = 'salmonpy.direct-state/1'
    checkpoint_decomposition = (1,)

    @staticmethod
    def plan_layout(world, *, shape, grid, points=None, plan=None, bindings=None, **layout):
        """Before ParallelContext.create, return (plan, grid, root-only report).

        Supply an explicit plan on every rank to preserve its membership, or
        regular layout parameters for independent cells. Only rank zero needs
        points and bindings. Only a single shared binding permits regrouping.
        Pass the returned grid to CoordinateEHField with balance_grid=False.
        """
        from .distributed import ParallelPlan, _plan_groups, _point_ids
        decision = report = None
        if world.rank == 0:
            try:
                if plan is not None and layout:
                    raise InputError('choose an explicit plan or regular layout parameters')
                initial = plan if plan is not None else ParallelPlan.regular(**layout)
                initial.validate(world.size)
                masks = None
                count = (sum(len(_point_ids(g)) for g in _plan_groups(initial)) if plan is not None
                         else layout['material_groups'] * layout['points_per_group'])
                if len(points) != count:
                    raise InputError('map every response point exactly once')
                if plan is None and 'group_by_stripe' not in layout and bindings is not None:
                    groups = _plan_groups(initial)
                    start = groups.points.start
                    if len(bindings) != count:
                        raise InputError('binding required for every point')
                    first = bindings[start]
                    homogeneous = first is not None
                    for p in range(start+1, start+count):
                        if bindings[p] is not first:
                            homogeneous = False
                    if homogeneous and groups.count > 2 and len(groups.points) > 1:
                        masks = {}
                report = _coordinate_report(initial, points, shape, grid, masks)
                selected = report['selected']
                mask = masks[selected] if report.get('paired') else None
                decision = (selected, report.get('group_by_stripe', False), mask, None)
            except Exception as exc:
                decision = (None, False, None, f'{type(exc).__name__}: {exc}'[:512])
        selected, stripe, mask, error = world.bcast(decision, root=0)
        if error:
            raise InputError(error)
        if plan is None:
            if stripe:
                layout['group_by_stripe'] = True
            plan = ParallelPlan.regular(**layout)
            if mask is not None:
                plan = plan._paired(mask)
        return plan, selected, report

    def __init__(self, context, calculation, directory, *, points, grid=None, execution_mode="performance",
                 balance_grid=False, analysis_interval_steps=1, diagnostic_interval_steps=1,
                 plane_indices=(), plane_interval_steps=None):
        self._comm = context.solver_comm
        self._mpi = self._comm.size > 1
        MPI = sys.modules.get('mpi4py.MPI')
        self._tiled = self._mpi or (MPI is not None and isinstance(self._comm, MPI.Comm))
        error = None
        try:
            if type(diagnostic_interval_steps) is not int or not 1 <= diagnostic_interval_steps <= 2**31-1:
                raise InputError('diagnostic_interval_steps must be a positive int32')
            if analysis_interval_steps is not None and (
                    type(analysis_interval_steps) is not int or analysis_interval_steps < 1):
                raise InputError('analysis_interval_steps must be None or a positive integer')
            if type(balance_grid) is not bool:
                raise InputError('balance_grid must be boolean')
            if execution_mode not in ('checked', 'performance'):
                raise InputError('execution_mode must be checked or performance')
            if context.group.role != 'field':
                raise InputError('field group required')
            if self._mpi and grid is None:
                raise InputError('explicit field Cartesian decomposition required')
            self.checkpoint_decomposition = tuple((1, 1, 1) if grid is None else grid)
            import math
            if (len(self.checkpoint_decomposition) != 3
                    or any(type(v) is not int or v < 1 for v in self.checkpoint_decomposition)
                    or math.prod(self.checkpoint_decomposition) != self._comm.size):
                raise InputError('field grid must contain three factors matching the field rank count')
            if calculation.geometry.grid.cell_faces is None:
                raise InputError('explicit cell-face coordinates required')
            self.point_ids = tuple(context.plan.point_ids)
            if set(points) != set(self.point_ids):
                raise InputError('map every response point exactly once')
            plane_indices = plane_selection(plane_indices, plane_interval_steps, calculation.geometry.grid.counts)
            raw = np.asarray([points[p] for p in self.point_ids])
            if raw.shape != (len(self.point_ids), 3) or raw.dtype.kind not in 'iu':
                raise InputError('point indices must be integer triples')
            if np.any(raw < 1) or np.any(raw >= np.asarray(calculation.geometry.grid.counts) - 1):
                raise InputError('crystal nodes must clear the grid boundary')
            if len(set(map(tuple, raw.tolist()))) != len(raw):
                raise InputError('one crystal response per node')
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        if self._mpi:
            agree_field_status(self._comm, error)
        elif error:
            raise InputError(error)
        self.grid_comparison = None
        if self._mpi:
            controls = (execution_mode, self.checkpoint_decomposition, balance_grid, calculation.steps,
                        analysis_interval_steps, diagnostic_interval_steps, plane_indices, plane_interval_steps)
            agree_field_map(self._comm, raw, controls,
                            'field point maps or execution modes differ across ranks, or grid controls differ')
            if balance_grid:
                self.checkpoint_decomposition, self.grid_comparison = _select_coordinate_grid(
                    self._comm, context.plan, points, calculation.geometry.grid.counts,
                    self.checkpoint_decomposition)
        self.indices = np.ascontiguousarray(raw + 1, dtype=np.int32)
        self.context = context
        self.calculation = calculation
        self.directory = Path(directory).absolute()
        self.dt = calculation.dt
        self.capacity = calculation.steps
        self._analysis_interval = analysis_interval_steps
        self._diagnostic_interval = diagnostic_interval_steps
        self.step_index = 0
        self.closed = False
        self.failed = False
        self.execution_mode = execution_mode
        self.current_rows = np.arange(len(self.point_ids), dtype=np.int64)
        self._local_A = np.zeros((len(self.point_ids), 3))
        self._local_E = np.zeros_like(self._local_A)
        self.port_reductions = 0
        error = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            protocol = kernel_function('sp_grid_session_crystal_protocol', [])
            if protocol() != 3:
                raise InputError('coordinate crystal MPI requires calculation-library protocol 3')
            api = default_kernel_api()
            self.lib = api.library
            if self._mpi:
                digest = api.sha256
            if diagnostic_interval_steps > 1:
                self._set_interval = kernel_function('sp_grid_diagnostic_interval', [c.c_void_p, c.c_int])
            symbol = 'sp_grid_session_crystal_step'
            if self.execution_mode == 'performance':
                query = kernel_function('sp_grid_session_crystal_performance_protocol', [])
                if query() != 1:
                    raise InputError('coordinate field performance protocol1 required')
                symbol += '_performance'
            self._fn = kernel_function(symbol,
                [c.c_void_p, c.c_int, c.c_void_p, c.c_void_p, c.c_int, c.c_double] + [c.c_void_p] * 8)
            if (self._mpi and self.execution_mode == 'performance'
                    and hasattr(self.lib, 'sp_grid_crystal_substeps')):
                self._block_fn = kernel_function('sp_grid_crystal_substeps',
                    [c.c_void_p, c.c_int, c.c_void_p, c.c_int, c.c_int] + [c.c_void_p] * 10)
            self._integral_mix = _HistoryMix()
            self._current_mix = _HistoryMix()
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        if self._mpi:
            agree_field_status(self._comm, error)
            reference = self._comm.bcast(digest, root=0)
            if field_any(self._comm, digest != reference):
                raise InputError('field ranks must use identical calculation-library bytes')
        elif error:
            raise InputError(error)
        self.A = np.zeros((len(self.point_ids), 3))
        self.E = np.zeros_like(self.A)
        self.volumes = np.empty(len(self.point_ids))
        self.work_history = []
        self._fdtd = calculation.new_state(comm=self._comm, grid=self.checkpoint_decomposition) if self._tiled else calculation.new_state()
        if self._tiled:
            self.indices = np.ascontiguousarray(raw + 2 - np.asarray(self._fdtd.offset), dtype=np.int32)
            dims = np.asarray(self._fdtd.core) + 2
            self.current_rows = np.flatnonzero(np.all((self.indices >= 1) & (self.indices <= dims), axis=1))
        try:
            self._port_layout = partition_ports(self._comm, self.current_rows, len(self.point_ids))
            self._port(np.zeros_like(self.A), advance=False)
        except BaseException:
            self._fdtd.close()
            raise
        self._grid_map = _GridMap(raw)
        # Preserve the initial volume bits even when ports are later repacked.
        if self.volumes.size and np.all(self.volumes.view(np.uint64) == self.volumes.view(np.uint64)[0]):
            self._grid_volumes = np.broadcast_to(self.volumes[:1].copy(), self.volumes.shape)
        else:
            self._grid_volumes = self.volumes.copy()
        self.manifest = {
            'library_sha256': default_kernel_api().sha256,
            'execution_mode': self.execution_mode,
            'diagnostic_interval_steps': self._diagnostic_interval,
            'mapping': 'linear E interpolation; dual-volume-weighted transpose current',
            'field_ranks': self._comm.size,
            'grid': list(self.checkpoint_decomposition), 'energy_balance_applicable': self._fdtd.energy_balance_applicable,
        }
        self._write_manifest()
        self._scratch = (_node_scratch(self._comm, MPI, self.capacity)
                         if self._mpi and self._analysis_capacity >= _AnalysisLog.capacity else None)

        if plane_interval_steps is not None:
            try:
                self._plane_writer = PlaneWriter(self, plane_indices, plane_interval_steps)
            except BaseException:
                self.close()
                raise

    _plane_writer = None
    _block_fn = None

    def _write_manifest(self):
        if getattr(self, '_distributed_owners', False):
            return self._save_distributed_manifest(self.directory / 'field.json', self._comm)
        error = None
        if not self._mpi or self._comm.rank == 0:
            try:
                self._save_manifest(self.directory / 'field.json')
            except Exception as exc:
                error = str(exc) or type(exc).__name__
        if self._mpi:
            agree_field_status(self._comm, error)
        elif error:
            raise InputError(error)

    def _mix(self, base, newer, older, weight):
        mix = self._integral_mix if older is None else self._current_mix
        return mix(base, newer, older, weight, self.execution_mode == 'checked')

    @property
    def _local_state(self):
        return self._fdtd._local if self._tiled else self._fdtd

    def _routed_ports(self):
        """One edge per peer, rooted at the lowest owner of each shared row."""
        rank = self._comm.rank
        by_peer = {}
        staged = set()
        for row, owners in sorted(self._port_layout.shared.items()):
            root = min(owners)
            for peer in (owners if rank == root else (root,)):
                if peer == rank:
                    continue
                by_peer.setdefault(peer, []).append(row)
                if len(owners) > 2:
                    staged.add(peer)
        local = {row: i for i, row in enumerate(self.current_rows)}
        edges, replies = [], []
        empty = np.empty(0, dtype=np.intp)
        for peer, rows in sorted(by_peer.items()):
            indices = np.asarray([local[row] for row in rows], dtype=np.intp)
            # A two-owner row can ride on an existing reduction and reply.
            # Otherwise exchange both directions concurrently in one phase.
            send = peer not in staged or rank > peer
            receive = peer not in staged or rank < peer
            edges.append((peer, indices, send, receive))
            if peer in staged:
                replies.append((peer, indices if receive else empty, indices if send else empty))
        self._port_replies = tuple(replies)
        return tuple(edges)

    def _sum_routed_ports(self):
        from .coupled import _exchange_samples, _SAMPLE_WINDOW

        comm = self._comm
        values = np.concatenate((self._local_A, self._local_E), axis=1)
        total = values.copy()
        # Sorted windows preserve the global edge order. Post an entire
        # window before waiting, but consume contributions in rank order.
        for start in range(0, len(self._port_peers), _SAMPLE_WINDOW):
            pending = []
            for peer, rows, send, receive in self._port_peers[start:start + _SAMPLE_WINDOW]:
                incoming = np.empty((len(rows), 6)) if receive else None
                outgoing = values[rows] if send else None
                recv_req = comm.Irecv(incoming, source=peer, tag=27108) if receive else None
                send_req = comm.Isend(outgoing, dest=peer, tag=27108) if send else None
                pending.append((peer, rows, incoming, outgoing, recv_req, send_req))
            for peer, rows, incoming, outgoing, recv_req, send_req in pending:
                if recv_req is not None:
                    recv_req.Wait()
                    if peer < comm.rank:
                        # The lower peer contributed first in the original sum.
                        self._fdtd._MPI.SUM.Reduce_local(values[rows], incoming)
                        total[rows] = incoming
                    else:
                        result = total[rows]
                        self._fdtd._MPI.SUM.Reduce_local(incoming, result)
                        total[rows] = result
            for _, _, _, _, _, send_req in pending:
                if send_req is not None:
                    send_req.Wait()
        A, E = total[:, :3].copy(), total[:, 3:].copy()
        _exchange_samples(comm, self._port_replies, A, E)
        return A, E

    def _shared_ports(self):
        """Pair matching rows in global point order, without building a dense map."""
        local = {row: i for i, row in enumerate(self.current_rows)}
        by_peer = {}
        for row, ranks in sorted(self._port_layout.shared.items()):
            for rank in ranks:
                if rank != self._comm.rank:
                    by_peer.setdefault(rank, []).append(local[row])
        peers = [(rank, np.asarray(indices, dtype=np.intp)) for rank, indices in by_peer.items()]
        if not peers:
            return ()
        shared = np.unique(np.concatenate([indices for _, indices in peers]))
        peers.append((self._comm.rank, shared))
        seen = np.zeros(len(local), dtype=bool)
        schedule = []
        for peer, indices in sorted(peers, key=lambda item: item[0]):
            schedule.append((peer, indices, seen[indices]))
            seen[indices] = True
        return tuple(schedule)

    def _sum_shared_ports(self):
        if not self._port_peers:
            return self._local_A.copy(), self._local_E.copy()
        if hasattr(self, '_port_replies'):
            return self._sum_routed_ports()
        # Blocking fallback: exchange original contributions in peer order.
        values = np.concatenate((self._local_A, self._local_E), axis=1)
        total = values.copy()
        # Use the same rank order everywhere. Only shared rows need a sum.
        for peer, indices, repeat in self._port_peers:
            block = values[indices]
            if peer != self._comm.rank:
                recv = np.empty_like(block)
                self._comm.Sendrecv(block, dest=peer, sendtag=27108,
                                    recvbuf=recv, source=peer, recvtag=27108)
                block = recv
            total[indices[~repeat]] = block[~repeat]
            if repeat.any():
                selected = indices[repeat]
                result = total[selected]
                self._fdtd._MPI.SUM.Reduce_local(block[repeat], result)
                total[selected] = result
        return total[:, :3].copy(), total[:, 3:].copy()

    @property
    def indices(self):
        if self._indices is not None:
            return self._indices
        raw = self._grid_map.decode()
        if self._tiled:
            return np.ascontiguousarray(raw + 2 - np.asarray(self._fdtd.offset), dtype=np.int32)
        return raw + 1

    @indices.setter
    def indices(self, value):
        self._indices = value

    def _pack_ports(self):
        """Keep only local edge contributions between numerical reductions."""
        rows = self.current_rows
        self._port_indices = self.indices[rows]
        if hasattr(self, '_fdtd'):
            self._local_state._port_workspace = None  # Release dense setup buffers.
        if hasattr(self, '_grid_map'):
            self._indices = None
        self._local_A = self._local_A[rows]
        self._local_E = self._local_E[rows]
        self._local_volumes = self._local_volumes[rows]
        if self.execution_mode == 'performance':
            if callable(getattr(self._comm, 'Irecv', None)) and callable(getattr(self._comm, 'Isend', None)):
                self._port_peers = self._routed_ports()
            else:
                self._port_peers = self._shared_ports()
            self.A, self.E = self.A[rows], self.E[rows]
            # Volumes are fixed by the mesh and were summed during setup.
            self.volumes = self.volumes[rows]

    def _dense_ports(self, local):
        if not hasattr(self, '_port_indices'):
            return local
        dense = np.zeros((len(self.point_ids), local.shape[1]), dtype=local.dtype)
        dense[self.current_rows] = local
        return dense

    def _collect_ports(self):
        if hasattr(self, '_port_peers'):
            self.A, self.E = self._sum_shared_ports()
            return
        if self._mpi:
            values = np.concatenate((self._local_A, self._local_E, self._local_volumes[:, None]), axis=1)
            values = self._dense_ports(values)
            total = np.empty_like(values)
            self._comm.Allreduce(values, total)
            self.A = total[:, :3].copy()
            self.E = total[:, 3:6].copy()
            self.volumes = total[:, 6].copy()
            self.port_reductions += 1
        else:
            self.A = self._local_A.copy()
            self.E = self._local_E.copy()
            self.volumes = self._local_volumes.copy()

    def gather_fields(self):
        """Explicit collective full-field output; only field rank zero receives it."""
        return self._fdtd.gather_fields() if self._tiled else self._fdtd.fields_split

    _diagnostic_interval = 1
    _analysis_interval = 1

    @property
    def _analysis_capacity(self):
        return self.capacity // self._analysis_interval if self._analysis_interval else 0

    @property
    def analysis_steps(self):
        """Absolute field step numbers for the current work samples."""
        stride = self._analysis_interval
        if not stride:
            return range(0)
        last = self._local_state.step_number // stride * stride
        return range(last - (len(self.work_history)-1)*stride, last+1, stride)

    def gather_work(self):
        """Collect signed point/Yee work since the last restart on the root."""
        if self._analysis_interval is None:
            return np.empty((0, 2)) if not self._mpi or not self._comm.rank else None
        values = np.asarray(self.work_history, dtype=float).reshape(-1, 2)
        if not self._mpi:
            return values.copy()
        total = np.empty_like(values) if self._comm.rank == 0 else None
        self._comm.Reduce(values, total, root=0)
        return total

    def gather_energy_balance(self):
        """Explicit field-group collective; root receives integrated LD/CP work balance.

        A restart-only checkpoint starts a new observation segment.
        Includes constitutive, external and crystal-current work and boundary
        losses. Material work is storage plus dissipation, not a heat estimate.
        """
        from .fdtd import coordinate_work_balance
        if self._analysis_interval is None:
            return np.empty((0, 7)) if not self._mpi or not self._comm.rank else None
        local = self._local_state
        blocks = getattr(local, '_analysis_rows', local._histories)
        values = np.empty((len(blocks[0]), 4))
        times = np.empty(len(values))
        for start in range(0, len(values), _AnalysisLog.capacity):
            part = slice(start, start+_AnalysisLog.capacity)
            a, b, c, d = (np.asarray(block[part]) for block in blocks)
            times[part] = a[:, 0]
            values[part] = np.column_stack((d[:, 0], b[:, 3], c[:, 0], d[:, 4]))
        if self._mpi:
            # Observation rows are times, independent of crystal point ownership.
            total = np.empty_like(values) if self._comm.rank == 0 else None
            self._comm.Reduce(values, total, root=0)
            if self._comm.rank != 0:
                return None
        else:
            total = values
        if self._diagnostic_interval > 1:
            # Off-phase restart endpoints are observations, not energy references.
            keep = np.rint(times / self.dt).astype(np.int64) % self._diagnostic_interval == 0
            times, total = times[keep], total[keep]
            if not len(times):
                return np.empty((0, 7))
        return coordinate_work_balance(times, total)

    def _prepare_analysis(self, local):
        # Spill before native advancement so checked mode uses its existing error vote.
        stride = self._analysis_interval
        if stride != 1:
            if stride is None:
                return
            if not hasattr(local, '_analysis_rows'):
                # Keep a separate energy reference for this segment.
                local._analysis_rows = [[h[-1].copy()] for h in local._histories]
            if (local.step_number + 1) % stride:
                return
        log = getattr(local, '_analysis_log', None)
        if log is None:
            if len(self.work_history) < _AnalysisLog.capacity-1:
                return
            attr = '_histories' if stride == 1 else '_analysis_rows'
            log = _AnalysisLog(getattr(local, attr), self.work_history, self._analysis_capacity,
                               getattr(self, '_scratch', None))
            local._analysis_log = log
            setattr(local, attr, [_AnalysisRows(log, cols) for cols in log.columns])
            self.work_history = _AnalysisRows(log, slice(33, 35), 1)
        log.prepare()

    def _record_analysis(self, local, work):
        stride = self._analysis_interval
        if stride != 1:
            # The restart endpoint is independent of the sampling phase.
            for history, buf in zip(local._histories, local._buffers, strict=True):
                np.copyto(history[0], buf)
            local._observation_start = local.step_number
            if stride is None or local.step_number % stride:
                return
        log = getattr(local, '_analysis_log', None)
        if log is None:
            if stride == 1:
                local._record()
            else:
                for series, buf in zip(local._analysis_rows, local._buffers, strict=True):
                    series.append(buf.copy())
            self.work_history.append(work.tolist())
        else:
            log.append(local._buffers, work)

    def _port(self, current, *, advance, collect=True, block=None):
        if (not advance or not self._tiled or self.execution_mode != 'performance'
                or getattr(self, '_protected_step', False)):
            return self._port_impl(current, advance=advance, collect=collect)

        # Scope this to one call on one state. Other users of the same ABI
        # (including setup, checked steps and standalone FDTD) keep MAX votes.
        tile = self._fdtd
        if getattr(tile, '_coordinate_stop', None) is not None:
            raise RuntimeFailure('recursive coordinate field update')
        step = self.step_index + 1
        tile._coordinate_stopped = False
        tile._coordinate_checks = 0

        def stop(reason):
            if tile._coordinate_stopped:
                return
            tile._coordinate_stopped = self.failed = True
            comm = getattr(self.context, '_error_comm', self._comm)
            try:
                failed_step = step + max(0, block[2].value - 1) if block else step
                print(f'SALMONpy fatal coordinate FDTD rank={comm.rank} '
                      f'field_rank={self._comm.rank} field_step={failed_step} {reason}',
                      file=sys.stderr, flush=True)
            finally:
                comm.Abort(1)

        tile._coordinate_stop = stop
        try:
            return self._port_impl(current, advance=True, collect=collect, block=block)
        except Exception as exc:
            stop(f'{type(exc).__name__}: {exc}')
            raise
        finally:
            tile._coordinate_stop = None
            tile._coordinate_stopped = False

    def _port_impl(self, current, *, advance, collect, block=None):
        error = None
        try:
            if self.closed or self.failed:
                raise InputError('closed or failed coordinate field')
            current = np.ascontiguousarray(current, dtype=np.float64)
            indices = self._port_indices if hasattr(self, '_port_indices') else self.indices
            if (current.shape != (len(indices), 3)
                    or (self.execution_mode == 'checked' and not np.isfinite(current).all())):
                raise InputError('finite physical point currents required')
            if advance and self.step_index + (block[0] if block else 1) > self.capacity:
                raise InputError('field capacity exhausted')
            local = self._local_state
            port = getattr(local, '_port_workspace', None)
            if (port is None or port.indices is not indices or port.fields is not local._fields
                    or port.buffers is not local._buffers):
                if self._diagnostic_interval > 1:
                    FDTDState._check(self._set_interval(local._handle, self._diagnostic_interval))
                port = local._port_workspace = _PortWorkspace(indices, local)
            if advance:
                self._prepare_analysis(local)
        except Exception as exc:
            error = str(exc)
        if self._mpi and self.execution_mode == 'checked':
            MPIFDTDState._agree(self._comm, error)
        elif error:
            raise InputError(error)
        if port.dummy is not None:
            current = port.dummy
        electric, volumes, outputs = port.lanes[port.next_lane]
        if block:
            self._advance_block(local, port, current, outputs, *block)
        else:
            sample = float(self.calculation.source.samples[self.step_index]) if advance else 0.
            code = self._fn(local._handle, port.size, port.index_ptr, current.ctypes.data,
                            int(advance), sample, *outputs)
            if getattr(self._fdtd, '_coordinate_stopped', False):
                raise RuntimeFailure('coordinate MPI_Abort returned unexpectedly')
            FDTDState._check(code)
        # Publish only accepted native output. The other lane holds the last endpoint.
        port.next_lane ^= 1
        self._local_E = electric
        self._local_volumes = volumes
        if advance and not block:
            local.step_number += 1
            self._record_analysis(local, port.work)
            self.step_index += 1
            if self._plane_writer is not None:
                self._plane_writer.capture(local.step_number, local._fields)
            self._local_A = self._mix(self._local_A, electric, None, -self.dt)
        if collect:
            self._collect_ports()

    def _advance_block(self, local, port, current, outputs, count, prior, active):
        # Intermediate field snapshots are not needed. Keep the diagnostics
        # for each optical step, including the restart endpoint.
        if not hasattr(port, 'rows'):
            port.rows = np.empty((32, 35))
            port.scratch = np.empty((3, port.size, 3))
            port.integral = np.zeros((port.size, 3))
        linear = prior is not None
        if not linear or port.dummy is not None:
            prior = current
        prior = np.ascontiguousarray(prior, dtype=np.float64)
        if prior.shape != current.shape:
            raise InputError('current history shape mismatch')
        port.integral[:len(port.indices)] = self._local_A
        samples = np.ascontiguousarray(self.calculation.source.samples[self.step_index:self.step_index+count],
                                       dtype=np.float64)
        if samples.shape != (count,):
            raise InputError('incomplete coordinate source samples')
        code = self._block_fn(local._handle, port.size, port.index_ptr, count, int(linear),
                              current.ctypes.data, prior.ctypes.data, samples.ctypes.data,
                              port.integral.ctypes.data, port.scratch.ctypes.data, *outputs[:2],
                              port.rows.ctypes.data, outputs[-1], c.byref(active))
        if getattr(self._fdtd, '_coordinate_stopped', False):
            raise RuntimeFailure('coordinate MPI_Abort returned unexpectedly')
        FDTDState._check(code)
        self._local_A = port.integral[:len(port.indices)]
        skip = count - 1 if self._analysis_interval is None else 0
        local.step_number += skip
        self.step_index += skip
        for i, row in enumerate(port.rows[skip:count]):
            if i:
                self._prepare_analysis(local)
            for buf, cols in zip(local._buffers, _AnalysisLog.columns, strict=True):
                buf[:] = row[cols]
            local.step_number += 1
            self.step_index += 1
            self._record_analysis(local, row[33:])

    def advance_owned(self, current):
        self._port(current, advance=True)
        return self.A.copy()

    def advance_substeps(self, now, previous, *, field_steps, current_policy):
        if current_policy not in ('linear-extrapolation', 'hold-last-accepted'):
            raise InputError('unknown current policy')
        if (self._block_fn is not None and 1 < field_steps <= 32 and self._plane_writer is None
                and not getattr(self, '_protected_step', False)):
            prior = previous if current_policy == 'linear-extrapolation' else None
            self._port(now, advance=True, block=(field_steps, prior, c.c_int()))
            return self.A.copy()
        for s in range(field_steps):
            current = now
            if previous is not None and current_policy == 'linear-extrapolation':
                current = self._mix(now, now, previous, (s + .5) / field_steps)
            # Keep the last peer exchange inside the local abort scope.
            self._port(current, advance=True, collect=(s == field_steps - 1))
        return self.A.copy()

    @property
    def checkpoint_capability(self):
        return CheckpointCapability('salmonpy.coordinate-crystal-field/3',
                                    ('save', 'restore'), self.checkpoint_decomposition)

    def _checkpoint_stream(self, **options):
        if not hasattr(self._local_state._lib, 'sp_grid_session_save_pipe'):
            return NotImplemented
        plan = _StoredZipPlan()
        self._write_checkpoint(plan, **options)
        return plan

    def _checkpoint_bytes(self, **options):
        if not hasattr(self._local_state._lib, 'sp_grid_session_save_pipe'):
            return NotImplemented
        import io
        buffer = io.BytesIO()
        self._write_checkpoint(buffer, **options)
        return buffer.getvalue()

    def checkpoint(self, path, *, restore=False, full_ports=None, port_rows=None, restart_only=False):
        if restore:
            raise InputError('restore through a detached candidate')
        self._write_checkpoint(path, full_ports=full_ports, port_rows=port_rows, restart_only=restart_only)

    def _write_checkpoint(self, path, *, full_ports=None, port_rows=None, restart_only=False):
        restart_only = (restart_only or getattr(self, '_analysis_interval', 1) != 1
                        or hasattr(self._local_state, '_observation_start'))
        if full_ports is None:
            if hasattr(self, '_port_peers'):
                raise InputError('distributed ports require coupled checkpoint output')
            full_ports = self.A, self.E
        if port_rows is not None:
            if (not hasattr(self, '_port_peers') or port_rows != self.current_rows.tolist()
                    or any(v.shape != (len(port_rows), 3) for v in (*full_ports, self._local_A, self._local_E))):
                raise InputError('coordinate checkpoint port rows differ')
            local_A, local_E = self._local_A, self._local_E
        else:
            local_A, local_E = self._dense_ports(self._local_A), self._dense_ports(self._local_E)
        with ExitStack() as stack:
            if isinstance(path, _StoredZipPlan):
                members = self._local_state._checkpoint_members(plan=_StoredZipPlan, endpoint=restart_only)
            elif hasattr(path, 'write'):
                members = self._local_state._checkpoint_members(endpoint=restart_only)
            else:
                folder = stack.enter_context(tempfile.TemporaryDirectory(prefix='coordinate-crystal-save-'))
                save = self._local_state.save_checkpoint
                target = Path(folder) / 'field'
                stage = save(target, _endpoint=True) if restart_only else save(target)
                members = {name: stage / name for name in
                           ('state.bin', 'input.json', 'observations.npz', 'checkpoint.json')}
            archive = stack.enter_context(zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_STORED))
            buffer = memoryview(bytearray(65536))
            files = {}
            for name, raw in members.items():
                info = zipfile.ZipInfo(name)
                if isinstance(raw, _StoredZipPlan):
                    info.file_size = len(raw)
                    digest = hashlib.sha256()
                    with archive.open(info, 'w') as dest:
                        path.defer(dest, raw.blocks, digest=digest, nested=True)
                    files[name] = dict(size=len(raw), sha256=digest.hexdigest())
                elif isinstance(raw, Path):
                    info.file_size = raw.stat().st_size
                    with raw.open('rb') as source, archive.open(info, 'w') as dest:
                        copied = 0
                        while n := source.readinto(buffer):
                            copied += dest.write(buffer[:n])
                        if copied != info.file_size:
                            raise OSError('incomplete coordinate checkpoint member: '+name)
                else:
                    archive.writestr(info, raw)
                    if isinstance(path, _StoredZipPlan):
                        files[name] = dict(size=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            if isinstance(path, _StoredZipPlan):
                metadata = self._local_state._checkpoint_metadata(files)
                if restart_only:
                    metadata['observation_start'] = self._local_state.step_number
                archive.writestr(zipfile.ZipInfo('checkpoint.json'), json.dumps(metadata, indent=2)+'\n')
            archive.writestr(zipfile.ZipInfo('coupling.json'), json.dumps({
                'execution_mode': self.execution_mode,
                'diagnostic_interval_steps': getattr(self, '_diagnostic_interval', 1),
                **({'restart_only': True} if restart_only else {'work_history': np.asarray(self.work_history).tolist()}),
                **({'grid_identity': self._grid_identity(),
                    'port_indices': self._port_indices.tolist()}
                   if port_rows is not None else
                   {'indices': self.indices.tolist(), 'global_indices': self._grid_list()}),
                'A': full_ports[0].tolist(), 'E': full_ports[1].tolist(),
                **({'port_rows': port_rows} if port_rows is not None else {}),
                'local_A': local_A.tolist(), 'local_E': local_E.tolist(),
                'grid': list(self.checkpoint_decomposition),
                'input_fingerprint': self.calculation._coordinate_fingerprint(),
                'offset': list(self._fdtd.offset) if self._tiled else [0, 0, 0],
                'core': list(self._fdtd.core) if self._tiled else list(self.calculation.geometry.grid.counts),
            }))
    def restore_candidate(self, path, *, expected_step, expected_A, expected_E):
        return _CoordinateCandidate(self, path, expected_step, expected_A, expected_E)

    def repartition_candidate(self, paths, *, expected_step, expected_A, expected_E):
        return _CoordinateRetileCandidate(self, paths, expected_step, expected_A, expected_E)

    def close(self):
        if not self.closed:
            try:
                if self._plane_writer is not None:
                    self._plane_writer.close()
            finally:
                self._fdtd.close()
                if getattr(self, '_scratch', None) is not None:
                    self._scratch[0].close()
                self.closed = True


def _check_port_rows(info, expected):
    rows = info['port_rows']
    if (not isinstance(rows, list) or any(type(i) is not int for i in rows)
            or rows != expected):
        raise InputError('coordinate checkpoint port ownership differs')
    for name in ('A', 'E', 'local_A', 'local_E'):
        values = np.asarray(info[name], dtype=float)
        if not rows and values.shape == (0,):
            continue
        if values.shape != (len(rows), 3) or not np.isfinite(values).all():
            raise InputError('invalid coordinate port history')
    return rows


def _check_port_map(info, identity, expected):
    if (identity is None or 'global_indices' in info or 'indices' in info or 'port_rows' not in info
            or info.get('grid_identity') != identity
            or info.get('port_indices') != expected.tolist()):
        raise InputError('coordinate field point map differs')


def _check_donor_ports(info, indices, offset, core, A, E, *, identity=None):
    if 'port_rows' in info:
        # Repeat the original donor tile's halo-inclusive ownership rule.
        local = np.asarray(indices) + 2 - np.asarray(offset)
        expected = np.flatnonzero(np.all((local >= 1) & (local <= np.asarray(core) + 2), axis=1))
        rows = _check_port_rows(info, expected.tolist())
        if 'grid_identity' in info:
            _check_port_map(info, identity, local[expected])
        A, E = [A[i] for i in rows], [E[i] for i in rows]
    if info['A'] != A or info['E'] != E:
        raise InputError('coordinate donor A/E differs from joint history')


class _CoordinateCandidate:
    def __init__(self, owner, path, step, A, E):
        self.owner, self.path = owner, path
        self.step, self.A, self.E = step, A, E
        self.state = None

    def _check_diagnostics(self, info):
        stride = info.get('diagnostic_interval_steps', 1)
        if type(stride) is not int or stride != getattr(self.owner, '_diagnostic_interval', 1):
            raise InputError('coordinate diagnostic interval differs')

    def stage(self):
        names = {'state.bin', 'input.json', 'observations.npz', 'checkpoint.json', 'coupling.json'}
        with tempfile.TemporaryDirectory(prefix='coordinate-crystal-restore-') as folder:
            with zipfile.ZipFile(self.path) as archive:
                if set(archive.namelist()) != names or len(archive.namelist()) != len(names):
                    raise InputError('invalid coordinate field inventory')
                archive.extractall(folder)
            info = json.loads((Path(folder) / 'coupling.json').read_text(encoding='utf-8'))
            self._check_diagnostics(info)
            if info['execution_mode'] != self.owner.execution_mode:
                raise InputError('coordinate field execution mode differs')
            if 'grid_identity' in info:
                if not hasattr(self.owner, '_port_indices'):
                    raise InputError('unexpected compact coordinate ports')
                _check_port_map(info, self.owner._grid_identity(), self.owner._port_indices)
            elif 'port_indices' in info or info.get('indices') != self.owner.indices.tolist():
                raise InputError('coordinate field point map differs')
            if info['A'] != self.A or info['E'] != self.E:
                raise InputError('coordinate field vector history differs')
            compact = info.get('restart_only') is True
            self.work = _work_rows(info, self.step).tolist()
            shape = (len(self.owner.point_ids), 3)
            if 'port_rows' in info:
                if not hasattr(self.owner, '_port_peers'):
                    raise InputError('unexpected compact coordinate ports')
                shape = (len(_check_port_rows(info, self.owner.current_rows.tolist())), 3)
            self.local_A = np.asarray(info['local_A'], dtype=float)
            self.local_E = np.asarray(info['local_E'], dtype=float)
            for value in (self.local_A, self.local_E):
                if shape == (0, 3) and value.shape == (0,):
                    value.shape = shape
                if value.shape != shape or not np.isfinite(value).all():
                    raise InputError('invalid local vector history')
            self.state = FDTDState._load_checkpoint(folder, allow_mpi=self.owner._tiled)
            if compact != hasattr(self.state, '_observation_start') or (
                    compact and self.state._observation_start != self.step):
                raise InputError('coordinate endpoint metadata differs')
            if self.state.step_number != self.step:
                raise InputError('coordinate field step differs')
            if self.state.calculation.input_text() != self.owner._local_state.calculation.input_text():
                raise InputError('coordinate field input differs')
            if self.owner._tiled:
                if self.state._mpi_descriptor != self.owner._local_state._mpi_descriptor:
                    raise InputError('coordinate field MPI tile differs')
                self.owner._fdtd._attach(local=self.state)
        return self

    def discard(self):
        if self.state is not None:
            self.state.close()
            self.state = None

    def publish(self):
        if self.state is None:
            raise InputError('coordinate field candidate not prepared')
        if getattr(self.owner, '_analysis_interval', 1) != 1:
            # Older snapshots may carry an entire diagnostic prefix.
            for history in self.state._histories:
                del history[:-1]
            self.state._observation_start = self.step
            self.work.clear()
        old = self.owner._local_state
        if self.owner._tiled:
            self.owner._fdtd._local = self.state
        else:
            self.owner._fdtd = self.state
        rows = (self.owner.current_rows if hasattr(self.owner, '_port_indices')
                and len(self.local_A) == len(self.owner.point_ids) else slice(None))
        self.owner._local_A = self.local_A[rows]
        self.owner._local_E = self.local_E[rows]
        self.owner.work_history = self.work
        self.state = None
        old.close()


def _work_rows(info, step):
    if 'restart_only' in info:
        if info['restart_only'] is not True or 'work_history' in info:
            raise InputError('invalid restart-only work metadata')
        return np.empty((0, 2))
    work = np.asarray(info['work_history'], dtype=float)
    if step == 0 and info['work_history'] == []:
        return np.empty((0, 2))
    if work.shape != (step, 2) or not np.isfinite(work).all():
        raise InputError('invalid coordinate field work history')
    return work


def _donor_range(count, comm):
    """Consecutive nonempty ranges on the first min(count, size) readers."""
    width, extra = divmod(count, comm.size)
    start = comm.rank * width + min(comm.rank, extra)
    return range(start, start + width + int(comm.rank < extra))


def _overlapping_tiles(counts, grid, offset, core):
    """Cartesian inverse of floor(n*q/p), including both periodic halo cells."""
    from itertools import product
    axes = []
    for n, p, o, length in zip(counts, grid, offset, core):
        axes.append(sorted({(((cell % n) + 1) * p - 1) // n
                            for cell in range(o - 1, o + length + 1)}))
    for coords in product(*axes):
        rank = (coords[0] * grid[1] + coords[1]) * grid[2] + coords[2]
        start = [n*q//p for n, q, p in zip(counts, coords, grid)]
        shape = [n*(q+1)//p - x for n, q, p, x in zip(counts, coords, grid, start)]
        yield dict(rank=rank, offset=start, core=shape)


_HISTORY_GROUP_BYTES = 32 * 1024 * 1024
_HISTORY_PREFIX = 27144
_HISTORY_INPUTS = 27145


def _history_group_width(active, count, nt):
    # Bound both raw float64 storage and Python objects for very short runs.
    # The square-root cap balances local receives against ordered prefix hops.
    donors = (count + active - 1) // active
    payload = 8 * (33 * (nt + 1) + 2 * nt)
    return max(1, min(64, math.isqrt(active), 4096 // donors,
                      _HISTORY_GROUP_BYTES // (donors * payload)))


def _history_group_inputs(comm, active, width, inputs):
    """Gather raw records before waiting for the prefix. Never sum subgroups."""
    start = comm.rank // width * width
    stop = min(active, start + width)
    if stop == start + 1:
        return inputs
    try:
        batch = list(inputs)
        failure = None
    except Exception as exc:
        batch = []
        failure = str(exc) or type(exc).__name__
    if comm.rank != start:
        comm.send((failure, batch), dest=start, tag=_HISTORY_INPUTS)
        return None
    # Drain every sender even when a previous read failed.
    for source in range(start + 1, stop):
        reason, records = comm.recv(source=source, tag=_HISTORY_INPUTS)
        failure = failure or reason
        if not failure:
            batch.extend(records)
    if failure:
        raise InputError(failure)
    return iter(batch)


def _history_adder():
    return kernel_function('sp_grid_crystal_history_add', [c.c_int, c.c_int] + [c.c_void_p] * 4)


def _add_history(add, first, history, source_work, total, work):
    if (history.shape != (len(work)+1, 33) or work.shape != (len(work), 2)
            or history.shape != total.shape or source_work.shape != work.shape
            or any(a.dtype != np.float64 or not a.flags.c_contiguous for a in
                   (history, source_work, total, work))):
        raise InputError('invalid coordinate history buffer')
    FDTDState._check(add(len(work), int(first), history.ctypes.data, source_work.ctypes.data,
                         total.ctypes.data, work.ctypes.data))


def _ordered_history(comm, count, inputs, nt):
    """Parallel input groups with one ordered accumulator crossing group boundaries."""
    from itertools import chain
    active = min(count, comm.size)
    if not active:
        raise InputError('missing coordinate donors')
    width = _history_group_width(active, count, nt)
    last = (active - 1) // width * width
    rank = comm.rank
    packet = None
    if rank < active:
        failure = None
        try:
            inputs = _history_group_inputs(comm, active, width, inputs)
            if rank % width == 0:
                first = next(inputs)
        except Exception as exc:
            failure = str(exc) or type(exc).__name__
    if rank <= last and rank % width == 0:
        if rank:
            prior, grid, total, work = comm.recv(source=rank-width, tag=_HISTORY_PREFIX)
            failure = prior or failure
        try:
            if not failure:
                if not rank:
                    grid = None
                    total = np.zeros_like(first[1])
                    work = np.zeros_like(first[2])
                add = _history_adder()
                for donor_grid, history, source_work in chain((first,), inputs):
                    if grid is not None and donor_grid != grid:
                        raise InputError('coordinate donor grid differs')
                    _add_history(add, grid is None, history, source_work, total, work)
                    grid = donor_grid
                packet = None, grid, total, work
        except Exception as exc:
            failure = str(exc) or type(exc).__name__
        if failure:
            packet = failure, None, None, None
        if rank < last:
            comm.send(packet, dest=rank+width, tag=_HISTORY_PREFIX)
    error, grid, total, work = comm.bcast(packet if rank == last else None, root=last)
    if error:
        raise InputError(error)
    return grid, total, work


def _distributed_tile_history(owner, root, names, step, checks):
    comm = owner._comm
    reader = _CoordinateRetileCandidate(owner, names, step, None, None)
    inputs = reader._tile_inputs(_donor_range(len(names), comm), root, checks)
    return _ordered_history(comm, len(names), inputs, step)


class _CoordinateRetileCandidate(_CoordinateCandidate):
    """Local staging only: no new MPI communicator and no collective before ready."""
    def __init__(self, owner, paths, step, A, E):
        super().__init__(owner, None, step, A, E)
        self.paths = tuple(paths)

    @contextmanager
    def _source(self, record):
        with tempfile.TemporaryDirectory(prefix='crystal-donor-') as folder:
            path = self.paths[record['rank']]
            with zipfile.ZipFile(path) as archive:
                if set(archive.namelist()) != self.names or len(archive.namelist()) != len(self.names):
                    raise InputError('invalid coordinate donor inventory')
                archive.extractall(folder)
            with FDTDState._load_checkpoint(Path(folder), allow_mpi=True) as source:
                yield source

    names = {'state.bin', 'input.json', 'observations.npz', 'checkpoint.json', 'coupling.json'}
    tile_history = None

    def _tile_inputs(self, assigned, root=None, checks=None):
        from .checkpointing import _metadata_digest
        nt = self.step
        if checks is not None:
            global_indices = self.owner._grid_map.decode()
        else:
            global_indices = (self.owner._grid_list() if isinstance(self.owner, TimingManifest)
                              else self.owner.manifest['grid_indices'])
        identity = self.owner._grid_identity() if isinstance(self.owner, TimingManifest) else None
        fingerprint = self.owner.calculation._coordinate_fingerprint()
        counts = self.owner.calculation.geometry.grid.counts
        from .fdtd import _read_coordinate_histories
        for rank in assigned:
            path = self.paths[rank] if root is None else root / self.paths[rank]
            with zipfile.ZipFile(path) as archive:
                if set(archive.namelist()) != self.names or len(archive.namelist()) != len(self.names):
                    raise InputError('invalid coordinate donor inventory')
                info = json.loads(archive.read('coupling.json'))
                meta = json.loads(archive.read('checkpoint.json'))
                self._check_diagnostics(info)
                if info['execution_mode'] != self.owner.execution_mode:
                    raise InputError('coordinate donor execution mode differs')
                if 'grid_identity' in info:
                    if identity is None or 'port_rows' not in info:
                        raise InputError('invalid compact coordinate donor')
                elif checks is not None or 'port_indices' in info or info.get('global_indices') != global_indices:
                    raise InputError('coordinate donor point map differs')
                if info['input_fingerprint'] != fingerprint:
                    raise InputError('coordinate donor input differs')
                grid = tuple(info['grid'])
                if (len(grid) != 3 or any(type(v) is not int or v < 1 for v in grid)
                        or math.prod(grid) != len(self.paths)):
                    raise InputError('invalid coordinate donor Cartesian grid')
                if meta['step_number'] != nt:
                    raise InputError('coordinate donor grid/step differs')
                coords = (rank // (grid[1] * grid[2]), (rank // grid[2]) % grid[1], rank % grid[2])
                offset = [n * q // p for n, q, p in zip(counts, coords, grid)]
                core = [n * (q + 1) // p - o for n, q, p, o in zip(counts, coords, grid, offset)]
                expected = {'grid':list(grid), 'offset':offset, 'core':core, 'global_counts':list(counts)}
                if info['offset'] != offset or info['core'] != core or meta.get('mpi_tile') != expected:
                    raise InputError('coordinate donor ownership differs')
                if checks is None:
                    _check_donor_ports(info, global_indices, offset, core, self.A, self.E, identity=identity)
                else:
                    local = global_indices + (2 - np.asarray(offset))
                    rows = np.flatnonzero(np.all((local >= 1) & (local <= np.asarray(core)+2), axis=1))
                    _check_port_rows(info, rows.tolist())
                    _check_port_map(info, identity, local[rows])
                    if _metadata_digest([info['port_rows'], info['A'], info['E']]) != checks[rank]:
                        raise InputError('coordinate donor A/E differs from joint history')
                with tempfile.TemporaryDirectory(prefix='crystal-history-') as folder:
                    dest = Path(folder)
                    (dest / 'observations.npz').write_bytes(archive.read('observations.npz'))
                    compact = info.get('restart_only') is True
                    if compact != ('observation_start' in meta) or (compact and (
                            type(meta['observation_start']) is not int or meta['observation_start'] != nt)):
                        raise InputError('coordinate donor endpoint differs')
                    histories = _read_coordinate_histories(dest, 0 if compact else nt,
                        energy_applicable=self.owner._local_state.energy_balance_applicable)
                history = np.ascontiguousarray(np.concatenate([np.asarray(h) for h in histories], axis=1))
                source_work = _work_rows(info, nt)
                source_work = np.ascontiguousarray(source_work)
            yield grid, history, source_work

    def stage(self):
        if not self.owner._tiled:
            raise InputError('field repartition requires a caller-owned MPI communicator')
        nt = self.step
        if self.tile_history is None:
            total = work = None
            old_grid = None
            add = _history_adder()
            for grid, history, source_work in self._tile_inputs(range(len(self.paths))):
                if old_grid is not None and grid != old_grid:
                    raise InputError('coordinate donor grid differs')
                if old_grid is None:
                    total = np.zeros_like(history)
                    work = np.zeros_like(source_work)
                _add_history(add, old_grid is None, history, source_work, total, work)
                old_grid = grid
        else:
            old_grid, total, work = self.tile_history
        records = _overlapping_tiles(self.owner.calculation.geometry.grid.counts, old_grid,
                                     self.owner._fdtd.offset, self.owner._fdtd.core)
        proxy = copy(self.owner._fdtd)
        proxy._local = None
        blocks = np.split(total, [10, 21, 26], axis=1)
        proxy._global_histories = [[row.copy() for row in block] for block in blocks]
        last = [np.ascontiguousarray(block[-1]) for block in blocks]
        try:
            proxy._repartition(Path('.'), {'ranks':records, 'grid':list(old_grid), 'step_number':nt},
                               last, load_source=self._source, attach=False)
        finally:
            self.state = proxy._local
        compact = nt > 0 and not len(work)
        if compact:
            self.state._observation_start = nt
        self._rebase_ports(work, compact=compact)
        self.owner._fdtd._attach(local=self.state)
        return self

    def _rebase_ports(self, work, *, compact=False):
        nt = self.step
        count = len(self.A)
        # The ABI rejects zero ports. Index zero is outside every tile.
        self.local_A = np.empty((max(1, count), 3))
        self.local_E = np.empty_like(self.local_A)
        global_A = np.ascontiguousarray(self.A, dtype=float) if count else np.zeros((1, 3))
        indices = self.owner.indices if self.tile_history is None else self.owner._port_indices
        if not count:
            indices = np.zeros((1, 3), dtype=np.int32)
        if indices.shape != global_A.shape or indices.shape != self.local_A.shape:
            raise InputError('coordinate rebase port shape differs')
        signature = [c.c_void_p, c.c_int, c.c_void_p, c.c_void_p, c.c_int]
        inputs = (self.state._handle, len(global_A), indices.ctypes.data, global_A.ctypes.data, nt)
        outputs = (self.local_A.ctypes.data, self.local_E.ctypes.data)
        if compact:
            rebase = kernel_function('sp_grid_crystal_endpoint_rebase', signature + [c.c_void_p]*2)
            FDTDState._check(rebase(*inputs, *outputs))
        else:
            local_work = np.empty_like(work)
            rebase = kernel_function('sp_grid_crystal_history_rebase', signature + [c.c_int] + [c.c_void_p]*4)
            FDTDState._check(rebase(*inputs, int(self.owner._comm.rank == 0), work.ctypes.data,
                                    *outputs, local_work.ctypes.data))
        self.local_A, self.local_E = self.local_A[:count], self.local_E[:count]
        self.work = [] if compact else local_work.tolist()
