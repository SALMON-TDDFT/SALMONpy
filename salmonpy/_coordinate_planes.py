"""Distributed native Yee slices. Each tile has a disjoint extent in every frame."""
import hashlib
import json
import os
import struct

import numpy as np

from ._direct_response import agree_field_status
from .errors import InputError

_MAGIC = b'SPYSLICE1'
_END = struct.Struct('<8sQQ32s')
_TAG = struct.Struct('<QQ')
_HASH = 32
_COMPONENTS = ('Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz')


def plane_selection(planes, interval, counts):
    if interval is not None and (type(interval) is not int or interval < 1):
        raise InputError('plane_interval_steps must be None or a positive integer')
    selected = []
    for axis, index in planes:
        if (type(axis) is not int or not 0 <= axis < 3 or type(index) is not int
                or not 0 <= index < counts[axis] or (axis, index) in selected):
            raise InputError('invalid or duplicate coordinate plane (axis, index)')
        selected.append((axis, index))
    if interval is not None and not selected:
        raise InputError('plane_interval_steps requires plane_indices')
    return tuple(selected)


def _axes(axis):
    return tuple(i for i in (2, 1, 0) if i != axis)


def _width(axis, dims, grid, pixel=48):
    y, x = _axes(axis)
    return pixel*dims[y]*dims[x] + _HASH*grid[y]*grid[x]


def _write(stream, offset, data):
    stream.seek(offset)
    if stream.write(data) != memoryview(data).nbytes:
        raise OSError('short plane write')


def _digest(step, offset, data):
    digest = hashlib.sha256(_TAG.pack(step, offset))
    digest.update(data)
    return digest.digest()


_writev = getattr(os, 'writev', None)


def _write_tile(stream, pos, step, offset, values):
    """Write the unchanged digest/payload layout to an unbuffered rank-local handle."""
    checksum = _digest(step, offset, values)
    if _writev is None:
        _write(stream, pos, b''.join((checksum, memoryview(values).cast('B'))))
        return
    stream.seek(pos)
    if _writev(stream.fileno(), (checksum, values)) != _HASH + values.nbytes:
        raise OSError('short plane tile write')


class PlaneWriter:
    def __init__(self, field, planes, interval):
        self.comm = comm = field._comm
        self.interval = interval
        self.first = self.count = 0
        self.error = self.stream = None
        self.parts = []
        calc = field.calculation
        local = field._local_state.calculation if field._tiled else calc
        ids = getattr(local, 'material_ids', None)
        if ids is not None:
            dtype = np.dtype(np.min_scalar_type(len(calc.materials))).newbyteorder('<')
            if field._tiled:
                ids = ids[:, 1:-1, 1:-1, 1:-1]
        static = []
        prefix = 0
        self.width = 0
        mesh = field.calculation.geometry.grid
        grid = field.checkpoint_decomposition
        dims = mesh.counts
        self.halo = int(field._tiled)
        start, core = (field._fdtd.offset, field._fdtd.core) if field._tiled else ((0, 0, 0), dims)
        coords = np.unravel_index(comm.rank, grid)
        for axis, index in planes:
            y, x = _axes(axis)
            if start[axis] <= index < start[axis]+core[axis]:
                # All preceding tile rows, then earlier columns of this row.
                pixels = start[y]*dims[x] + core[y]*start[x]
                tile = int(coords[y])*grid[x]+int(coords[x])
                offset = self.width + 48*pixels + _HASH*tile
                self.parts.append((offset, 3-axis, index-start[axis]))
                if ids is not None:
                    static.append((prefix+3*dtype.itemsize*pixels+_HASH*tile, 3-axis, index-start[axis]))
            if ids is not None:
                prefix += _width(axis, dims, grid, 3*dtype.itemsize)
            self.width += _width(axis, dims, grid)
        self.stream_path = path = field.directory / 'planes.bin'
        try:
            if not comm.rank:
                try:
                    header = dict(counts=list(map(int, dims)), grid=list(grid), planes=planes,
                                  components=_COMPONENTS, dt=field.dt, interval=interval,
                                  cell_faces=[list(map(float, a)) for a in mesh.cell_faces],
                                  session=os.urandom(16).hex())
                    if ids is not None:
                        header.update(material_dtype=dtype.str, pml_thickness=calc.pml_thickness)
                    raw = _MAGIC + json.dumps(header, separators=(',', ':'), allow_nan=False).encode() + b'\n'
                    self.stream = path.open('xb+', buffering=0)
                    _write(self.stream, 0, raw)
                    self.base = len(raw)
                    self.seed = hashlib.sha256(raw).digest()
                except Exception as exc:
                    self.error = repr(exc)
            agree_field_status(comm, self.error)
            if comm.size > 1:
                self.base, self.seed = comm.bcast((self.base, self.seed) if not comm.rank else None, root=0)
                if comm.rank and self.parts:
                    try:
                        self.stream = path.open('r+b', buffering=0)
                        if hashlib.sha256(self.stream.read(self.base)).digest() != self.seed:
                            raise OSError('field ranks require a shared plane file')
                    except Exception as exc:
                        self.error = repr(exc)
                agree_field_status(comm, self.error)
            if ids is not None:
                try:
                    for offset, axis, index in static:
                        section = [slice(None)]*4
                        section[axis] = index
                        values = np.ascontiguousarray(ids[tuple(section)], dtype=dtype)
                        _write_tile(self.stream, self.base+offset, 0, offset, values)
                except Exception as exc:
                    self.error = repr(exc)
                agree_field_status(comm, self.error)
            self.header_size = self.base
            self.base += prefix
        except BaseException:
            if self.stream is not None:
                self.stream.close()
            raise

    def capture(self, step, fields):
        if step % self.interval or self.error:
            return
        try:
            if not self.count:
                self.first = step
            if step != self.first + self.count*self.interval:
                raise ValueError('nonconsecutive plane frames')
            core = fields[:, 1:-1, 1:-1, 1:-1] if self.halo else fields
            for offset, axis, index in self.parts:
                section = [slice(None)]*4
                section[axis] = index
                split = core[tuple(section)]
                values = np.ascontiguousarray(split[::2] + split[1::2], dtype='<f8')
                pos = self.base + self.count*self.width + offset
                _write_tile(self.stream, pos, step, offset, values)
            self.count += 1
        except Exception as exc:
            # Never strand a peer in the next halo. Reject the file at collective close.
            self.error = repr(exc)

    def close(self):
        comm = self.comm
        if self.stream is not None:
            try:
                self.stream.close()
            except OSError as exc:
                self.error = repr(exc)
        times = self.first, self.count
        if comm.size > 1 and comm.bcast(times, root=0) != times:
            self.error = self.error or 'inconsistent plane frame count'
        agree_field_status(comm, self.error)
        if not comm.rank:
            try:
                with self.stream_path.open('r+b', buffering=0) as stream:
                    end = self.base+self.count*self.width
                    if (stream.seek(0, os.SEEK_END) != end or stream.seek(0) != 0
                            or hashlib.sha256(stream.read(self.header_size)).digest() != self.seed):
                        raise OSError('plane file changed or incomplete')
                    seal = hashlib.sha256(self.seed + _TAG.pack(*times)).digest()
                    _write(stream, end, _END.pack(b'COMPLETE', *times, seal))
            except Exception as exc:
                self.error = repr(exc)
        agree_field_status(comm, self.error)


def read_coordinate_planes(path):
    """Yield (step, E time, H time, axis, index, E, H, cell faces) in request order.

    Each vector field has shape (3, slow, fast), with the normal removed from
    z,y,x. Components retain their native staggered Yee positions.
    Supply one path or an ordered list/tuple of restart segments. Only the
    decomposition and session identifier may change between segments.
    """
    paths = path if isinstance(path, (list, tuple)) else (path,)
    if not paths:
        raise ValueError('no coordinate plane files')
    signature = expected = None
    for segment in paths:
        signature, expected = yield from _segment(segment, signature, expected)


def _read_plane(stream, origin, step, axis, dims, grid, channels, dtype):
    y, x = _axes(axis)
    data = np.empty((channels, dims[y], dims[x]), dtype=dtype)
    for j in range(grid[y]):
        lo, hi = dims[y]*j//grid[y], dims[y]*(j+1)//grid[y]
        for i in range(grid[x]):
            left, right = dims[x]*i//grid[x], dims[x]*(i+1)//grid[x]
            offset = stream.tell()-origin
            checksum = stream.read(_HASH)
            part = stream.read(channels*dtype.itemsize*(hi-lo)*(right-left))
            if checksum != _digest(step, offset, part):
                raise ValueError('damaged coordinate plane tile')
            data[:, lo:hi, left:right] = np.frombuffer(part, dtype).reshape(channels, hi-lo, right-left)
    return data


def read_coordinate_plane_geometry(path, axis, index):
    """Return (three electric component ID maps, PML thickness), or None for legacy files."""
    return next(_segment(path, None, None, (axis, index)))


def _segment(path, signature, expected, selection=None):
    with open(path, 'rb') as stream:
        raw = stream.readline()
        if not raw.startswith(_MAGIC) or stream.seek(0, os.SEEK_END) < len(raw)+_END.size:
            raise ValueError('incomplete coordinate plane file')
        stream.seek(-_END.size, os.SEEK_END)
        end = stream.tell()
        flag, first, count, seal = _END.unpack(stream.read(_END.size))
        seed = hashlib.sha256(raw).digest()
        if flag != b'COMPLETE' or seal != hashlib.sha256(seed + _TAG.pack(first, count)).digest():
            raise ValueError('unsealed or damaged coordinate plane file')
        info = json.loads(raw[len(_MAGIC):])
        dims, grid, dt = info['counts'], info['grid'], info['dt']
        planes = plane_selection(info['planes'], info['interval'], dims)
        width = sum(_width(axis, dims, grid) for axis, _ in planes)
        dtype = info.get('material_dtype')
        prefix = 0
        if dtype is not None:
            if dtype not in ('|u1', '<u2', '<u4', '<u8'):
                raise ValueError('invalid material ID type')
            prefix = sum(_width(a, dims, grid, 3*np.dtype(dtype).itemsize) for a, _ in planes)
        if end != len(raw)+prefix+count*width:
            raise ValueError('coordinate plane size mismatch')
        faces = tuple(np.asarray(a) for a in info['cell_faces'])
        interval = info['interval']
        if tuple(info['components']) != _COMPONENTS or not np.isfinite(dt) or dt <= 0:
            raise ValueError(f'invalid plane components or time step: {path}')
        if not interval or (count and (not first or first % interval)) or (not count and first):
            raise ValueError(f'invalid plane sampling phase: {path}')
        identity = (tuple(dims), planes, interval, dt, tuple(a.astype('<f8', copy=False).tobytes() for a in faces))
        stream.seek(len(raw))
        geometry = None
        if selection is not None and selection not in planes:
            raise ValueError('plane not recorded')
        if dtype is not None:
            thickness = np.asarray(info['pml_thickness'], dtype='<f8')
            if thickness.shape != (3, 2) or not np.isfinite(thickness).all() or np.any(thickness < 0):
                raise ValueError('invalid PML thickness')
            maps = hashlib.sha256(thickness.tobytes())
            for axis, index in planes:
                ids = _read_plane(stream, len(raw), 0, axis, dims, grid, 3, np.dtype(dtype))
                maps.update(ids)
                if selection == (axis, index):
                    geometry = ids, thickness
            identity += (dtype, maps.digest())
        if selection is not None:
            yield geometry
            return
        if signature is not None and signature != identity:
            raise ValueError(f'incompatible plane grid, slices, materials, PML or timing: {path}')
        if count:
            if expected is not None and first != expected:
                reason = 'gap' if first > expected else 'overlap or reversed order'
                raise ValueError(f'plane {reason}: expected step {expected}, got {first} in {path}')
            expected = first + count*interval
        for n in range(count):
            step = first+n*info['interval']
            origin = stream.tell()
            for axis, index in planes:
                data = _read_plane(stream, origin, step, axis, dims, grid, 6, np.dtype('<f8'))
                yield step, step*dt, (step+.5)*dt, axis, index, data[:3], data[3:], faces
        return identity, expected
