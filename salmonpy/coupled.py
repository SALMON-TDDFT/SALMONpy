"""Experimental native E/H-to-A/J coupling on separate field/material MPI groups.

For equal steps, E is at n*dt and electronic local n*dt maps to (n+1/2)*dt.
FieldSubcycledStepper defaults to extrapolated currents and origin zero;
the explicit held-current comparison uses origin dt_field/2.
Saved H is centered at E time, except for coordinate planes which retain native H time.
"""
from .coordinate_coupling import CoordinateEHField
from ._coordinate_planes import read_coordinate_planes, read_coordinate_plane_geometry
from ._point_timing import PointTiming, TimingManifest, timing_dict, _GridMap
from .runtime import _hash
from ._direct_response import (agree_field_map, partition_ports, _exchange, _CENTERS,
                               agree_field_status, field_any, native_init_status, gather_field_rows)
from .errors import _step_error, InputError, InputTypeError, NumericalError, RuntimeFailure
from pathlib import Path
import ctypes as c
import hashlib
import json
import os
import stat
import struct
import threading
from fractions import Fraction
from functools import cached_property
import numpy as np
from . import embedded_tddft as embedded
from .distributed import NativeParallelContext
from .fdtd import FDTD,FDTDMPI,PlaneWave,_namelist_chunks
from .ld import _reject_cp
from .timing import TimeSpec,InputPort,OutputPort,check_loop,check_port_metadata

#: Equal-step interface: electronic local n*dt maps to field (n+1/2)*dt.
ELECTRONIC_CLOCK_OFFSET='1/2'


def _agree(comm,error):
    errors=comm.allgather(error)
    if any(errors):raise InputError(str(errors))


def _select_response_admission(response,*,field_packets=False):
    """Choose one dispatch for the whole coupling, once before any step."""
    context=response.context
    if not callable(getattr(context.solver_comm,'allgather',None)):return False
    eligible=False
    try:
        query=getattr(response,'_can_merge_field_admission',None)
        eligible=callable(query) and bool(query(field_packets=field_packets))
    except Exception:
        pass  # An unsupported custom response keeps its existing separate vote.
    local = (not field_any(context.solver_comm, not eligible) if context.group.role == 'field'
             else all(context.solver_comm.allgather(eligible)))
    groups=context.leaders.allgather(local) if context.is_leader else None
    selected=all(groups) if context.is_leader else None
    selected=context.solver_comm.bcast(selected,root=0)
    if selected and not field_packets:
        from ._direct_response import configure
        configure(response)
    return selected


def _response_from_field(response,payload,error,*,field_packets=False,merge=False):
    """Use the group-unanimous dispatch selected during coupling setup."""
    if merge:return response._step_from_field(payload,error,field_packets=field_packets)
    response.agree(error)
    return response.step_fields(payload) if field_packets else response.step(payload)


def _require_field_record(record):
    """Admit the legacy field record or an explicitly declared fast field ABI."""
    if record.get('schema')=='salmonpy.embedded-tddft/1':return
    field=record.get('field_abi')
    if (record.get('schema')=='salmonpy.fast-hse-mpi/1' and isinstance(field,dict)
            and type(field.get('protocol')) is int and field['protocol']==1
            and field.get('scheme')=='salmonpy.eh-centered-current/1'):
        return
    raise InputError('embedded host library record or explicit fast-runtime E/H ABI required')


def _check_native_init(context, code):
    comm = context.solver_comm
    failure = native_init_status(comm, code)
    if failure is None:
        return None
    rank, status, unanimous = failure
    if unanimous or not field_any(comm, code == 0):
        return failure
    # sp_eh_close enters a collective only on ranks with allocated state.
    # A mixed result cannot safely enter that cleanup or detach the group.
    import sys
    message = f'SALMONpy fatal partial native E/H initialization: field rank {rank}, native status {status}'
    try:
        print(message, file=sys.stderr, flush=True)
    finally:
        context._error_comm.Abort(1)
    raise RuntimeFailure(message)


_SITE_BLOCK = 4096
_SITE_TILE = 16


def _regular_field_cells(points, point_ids):
    """Share layer cells only for canonical one-based transport order."""
    from .layers import _LayerCells
    if type(points) is not _LayerCells or not point_ids or len(points) != len(point_ids) or len(points.ends)*8 > len(point_ids):
        return None
    if any(point != expected for expected, point in enumerate(point_ids, 1)):
        return None
    return points


def _field_layer_map(points, point_ids):
    cells = _regular_field_cells(points, point_ids)
    if cells is None:
        return None
    return tuple(zip(cells.ends, cells.origins, cells.strides, strict=True))


class _LayerIndices:
    """Expose only the bounded row slices used by field admission."""
    dtype = np.dtype(np.int32)

    def __init__(self, cells):
        self.cells = cells

    def __len__(self):
        return len(self.cells)

    def __getitem__(self, rows):
        selected = range(1, len(self)+1)[rows]
        block = np.asarray([self.cells[p] for p in selected])
        if block.dtype.kind not in 'iu' or np.any(block < 0) or np.any(block > np.iinfo(np.int32).max):
            raise InputError('integer grid triples required in nonnegative int32 range')
        return block.astype(np.int32)


def _field_init_arguments(lib, points, point_ids):
    from .api import _bind_field_operations
    layers = _field_layer_map(points, point_ids)
    if layers is not None and hasattr(lib, 'sp_eh_init_layers'):
        layout = np.asarray([(end, *origin, *strides) for end, origin, strides in layers], dtype=np.int32)
        _bind_field_operations(lib, ('sp_eh_init_layers',))
        return _LayerIndices(points), layers, lib.sp_eh_init_layers, (len(layout), layout)
    indices = _field_indices(points, point_ids)
    return indices, layers, lib.sp_eh_init, (indices,)


def _field_indices(points, point_ids):
    """Validate bounded batches before narrowing to the native int32 layout."""
    if len(points) != len(point_ids) or not point_ids:
        raise InputError('one field index per material point required')
    indices = np.empty((len(point_ids), 3), dtype=np.int32)
    for start in range(0, len(point_ids), _SITE_BLOCK):
        keys = point_ids[start:start + _SITE_BLOCK]
        if any(p not in points for p in keys):
            raise InputError('one field index per material point required')
        block = np.asarray([points[p] for p in keys])
        if (block.shape != (len(keys), 3) or block.dtype.kind not in 'iu'
                or np.any(block < 0) or np.any(block > np.iinfo(np.int32).max)):
            raise InputError('integer grid triples required in nonnegative int32 range')
        indices[start:start + len(keys)] = block
    return indices


def _site_tiles(indices, rank, size):
    """Equal cells always meet on one rank. Compare full triples, not hashes."""
    tiles = {}
    for start in range(0, len(indices), _SITE_BLOCK):
        block = indices[start:start + _SITE_BLOCK]
        if size > 1:
            x, y, z = block.astype(np.uint64).T
            # Mix high bits into low bits before modulo: power-of-two grid
            # strides must not collapse onto a single power-of-two rank.
            key = (x * 73856093) ^ (y * 19349663) ^ (z * 83492791)
            key = (key ^ (key >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
            key = (key ^ (key >> 27)) * np.uint64(0x94d049bb133111eb)
            owners = (key ^ (key >> 31)) % size
            block = block[owners == rank]
        for row in block:
            cell = tuple(map(int, row))
            key = tuple(v // _SITE_TILE for v in cell)
            cells = tiles.setdefault(key, set())
            if cell in cells:
                raise InputError('one macro state per field cell required')
            cells.add(cell)
    return tiles


def _check_field_sites(indices, geometry, axis, source_index, comm):
    counts = np.asarray(geometry.grid.counts)
    if np.any(counts < 21):
        raise InputError('coupled cells must be at least ten cells from boundaries')
    for start in range(0, len(indices), _SITE_BLOCK):
        block = indices[start:start + _SITE_BLOCK]
        if np.any(block < 10) or np.any(block >= counts - 10):
            raise InputError('coupled cells must be at least ten cells from boundaries')
        if np.any(np.abs(block[:, axis] - source_index) <= 2):
            raise InputError('coupled cells must be clear of the incident source plane and its support')
    tiles = _site_tiles(indices, comm.rank if comm.size > 1 else 0, comm.size)
    if not tiles or not geometry.shapes:
        return
    coordinates = geometry.grid.coordinates
    for cells in tiles.values():
        # Include the one-cell halo even when it crosses a tile boundary.
        sites = np.asarray(list(cells), dtype=np.intp)
        lo, hi = sites.min(axis=0) - 1, sites.max(axis=0) + 2
        axes = tuple(v[a:b] for v, a, b in zip(coordinates, lo, hi))
        ids = geometry._material_grid(axes=axes)
        for i, j, k in sites - lo:
            if np.any(ids[i-1:i+2, j-1:j+2, k-1:k+2]):
                raise InputError('coupled cells require a vacuum constitutive neighborhood')


def _field_input_digest(parts):
    """Bind exact binary64 coordinates in order, without formatting probe rows."""
    prefix,observations,suffix=parts
    digest=hashlib.sha256(prefix.encode('utf-8'))
    digest.update(struct.pack('>Q',len(observations)))
    pack=struct.Struct('>ddd').pack
    for point in observations:
        digest.update(pack(*point))
    digest.update(suffix.encode('utf-8'))
    return digest.digest()


def _write_field_input(path,parts):
    digest=hashlib.sha256()
    with path.open('wb') as stream:
        for chunk in _namelist_chunks(*parts):
            data=chunk.encode('utf-8')
            stream.write(data)
            digest.update(data)
    return digest.hexdigest()


def _input_stamp(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _verify_input_view(path, expected, trusted=None):
    """Verify the open file and its path. Reuse only a local peer's verified inode."""
    with path.open('rb') as stream:
        info = os.fstat(stream.fileno())
        before = _input_stamp(info)
        reusable = stat.S_ISREG(info.st_mode) and info.st_ino > 0
        if not reusable or before != trusted:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
            if digest.hexdigest() != expected:
                raise InputError('shared field directory required: inputfile digest differs')
        # Windows path stat uses creation time for ctime. Keep the raw handle
        # change time for both the peer cache and the before/after comparison.
        path_view = before
        if os.name == 'nt' and hasattr(info, 'st_birthtime_ns'):
            path_view = (*before[:4], info.st_birthtime_ns)
        if _input_stamp(os.fstat(stream.fileno())) != before or _input_stamp(path.stat()) != path_view:
            raise InputError('shared field inputfile changed during verification')
        return before if reusable else None


def _verify_field_input(comm, path, expected, mode):
    """Read once per shared-memory domain when all local views agree."""
    if mode != 'performance' or comm.size == 1 or not hasattr(comm, 'Split_type'):
        _verify_input_view(path, expected)
        return
    from mpi4py import MPI
    local = comm.Split_type(MPI.COMM_TYPE_SHARED, key=comm.rank)
    try:
        # Always publish a result, including when the leader cannot open the file.
        # The caller collects all errors on the field communicator after Free.
        stamp = error = None
        if local.rank == 0:
            try:
                stamp = _verify_input_view(path, expected)
            except Exception as exc:
                error = str(exc) or type(exc).__name__
        stamp, error = local.bcast((stamp, error), root=0)
        if error:
            raise InputError(error)
        if local.rank != 0:
            _verify_input_view(path, expected, stamp)
    finally:
        local.Free()


class NativeEHField(TimingManifest):
    """Collective field-group context; points map IDs to zero-based grid indices.

    Each macro point represents one uniform field-cell volume. Coupled sites and
    their constitutive neighbors must be vacuum in the background geometry; LD
    may occupy other regions. Only zero-initialized plane-wave runs are supported.
    """
    scheme='salmonpy.eh-centered-current/1'
    electronic_clock_offset = ELECTRONIC_CLOCK_OFFSET

    def __init__(self,context,calculation,build_record,directory,*,points,grid,execution_mode="performance"):
        comm=context.solver_comm;error=None
        try:
            if execution_mode not in ('checked','performance'):raise InputError('execution_mode must be checked or performance')
            if context.group.role!='field':raise InputError('field group required')
            if embedded._used:raise InputError('one native lifetime per process')
            if threading.current_thread() is not threading.main_thread():raise InputError('main thread required')
            if not isinstance(calculation,FDTD) or not isinstance(calculation.source,PlaneWave):
                raise InputError('zero-initialized plane-wave FDTD required')
            for material in calculation.materials:_reject_cp(material,'embedded coupled stepping')
            parallel=FDTDMPI(tuple(grid))
            if parallel.ranks!=comm.size:raise InputError('field decomposition must match group size')
            parts=parallel._namelist_parts(calculation)
            assets=calculation.input_assets()
            self.point_ids=context.plan.point_ids
            axis = calculation.source.axis
            source_index = int(np.argmin(np.abs(calculation.geometry.grid.coordinates[axis] - calculation.source.position)))
            record=json.loads(Path(build_record).read_text(encoding='utf-8'))
            _require_field_record(record)
            library=Path(record['library']);sha=record['sha256']
            if _hash(library)!=sha:raise InputError('native library checksum mismatch')
            if 'salmonpy-ld-diagonal.dat' in assets and b'SALMONPY_FDTD_LD_DIAGONAL_V1' not in library.read_bytes():
                raise InputError('native field library lacks diagonal tensor LD support; build a matching runtime')
            if 'salmonpy-ld-tensor.dat' in assets and b'SALMONPY_FDTD_LD_TENSOR_V1' not in library.read_bytes():
                raise InputError('native runtime lacks off-diagonal tensor FDTD capability; explicitly rebuild it')
            if 'salmonpy-subpixel.dat' in assets and b'SALMONPY_SUBPIXEL_REFERENCE_V2' not in library.read_bytes():
                raise InputError('native field lacks reference-frequency subpixel module; explicitly rebuild it')
            lib=c.CDLL(str(library))
            from .api import _bind_field_operations
            _bind_field_operations(lib)
            indices, layers, init_fn, init_args = _field_init_arguments(lib, points, self.point_ids)
            layer_cells = points if layers is not None else None
            _check_field_sites(indices, calculation.geometry, axis, source_index, comm)
            if execution_mode=='performance':
                _bind_field_operations(lib,('sp_eh_step_performance',))
                self._performance_fn=lib.sp_eh_step_performance
                from ._native_group import _bind_performance_directory
                self._performance_enter,self._performance_leave=_bind_performance_directory(lib)
            self.directory=Path(directory).expanduser().resolve()
            descriptor=(_field_input_digest(parts),sha,str(self.directory),execution_mode,calculation.geometry,axis,source_index)
        except Exception as exc:error=str(exc) or type(exc).__name__
        agree_field_status(comm,error)
        agree_field_map(comm, indices, descriptor, 'field configuration differs across ranks', layers=layers)
        error=None
        if comm.rank==0:
            try:
                self.directory.mkdir(parents=True,exist_ok=False)
                written=_write_field_input(self.directory/'inputfile',parts)
                for name,payload in assets.items():(self.directory/name).write_bytes(payload.encode('utf-8'))
            except Exception as exc:error=str(exc) or type(exc).__name__
        agree_field_status(comm,error)
        expected=comm.bcast(written if comm.rank==0 else None,root=0)
        error=None
        try:
            _verify_field_input(comm, self.directory/'inputfile', expected, execution_mode)
            for name,payload in assets.items():
                if (self.directory/name).read_text(encoding='utf-8')!=payload:raise InputError('shared diagonal tensor asset differs')
        except Exception as exc:error=str(exc) or type(exc).__name__
        agree_field_status(comm,error)
        self.checkpoint_decomposition=tuple(grid)
        self.calculation=calculation
        self.context=context;self.lib=lib;self.dt=calculation.dt;self.capacity=calculation.steps
        self.step_index=0
        if execution_mode == 'checked':
            self.A = np.zeros((len(self.point_ids), 3))
            self.E = np.zeros_like(self.A)
        self.closed=False;self.initialized=False;self.failed=False
        self._execution_mode=execution_mode
        self.current_rows=None
        self._grid_map = _GridMap(indices, layer_cells=layer_cells)
        axes = calculation.geometry.grid.coordinates
        for start in range(0, len(indices), _SITE_BLOCK):
            self._positions(indices[start:start + _SITE_BLOCK], axes)
        self.manifest={'schema':self.scheme,'status':'started','point_ids':self.point_ids,
            'cell_volume':float(np.prod(calculation.geometry.grid.spacing)),
            'execution_mode':execution_mode,'automatic_step_rollback':execution_mode=='checked',
            'dt':self.dt,'steps':self.capacity,'field_ranks':comm.size,'field_grid':list(grid),
            'library_sha256':sha,'sample_map':'half of same-index and previous-axis E edges',
            'deposit_map':'transpose of sample_map, equal cell volumes',
            'native_E_time':'n*dt','native_saved_H_time':'n*dt',
            'electronic_local_time':'n*dt','electronic_field_clock':'(n+0.5)*dt',
            'initial_feedback_current':'zero; not substituted with initial GS current',
            'timing':self.timing.to_dict(),'electronic_clock_offset':self.electronic_clock_offset}
        self._write_manifest()
        self.native=NativeParallelContext(context,library,sha)
        embedded._used=True
        retryable_initialization=False
        cleanup_safe=True
        try:
            code=self._call(init_fn,b'inputfile',len(self.point_ids),*init_args)
            del indices, init_args
            self.initialized=(code==0)
            cleanup_safe = False
            failure = _check_native_init(context, code)
            cleanup_safe = True
            if failure is not None:
                rank, status, unanimous = failure
                reason = {1001: 'invalid unit_system; expected au, a.u. or A_eV_fs',
                      1002: 'explicit atomic coordinates conflict with an MD restart',
                      1003: 'atomic coordinate source is missing or specified more than once',
                      1004: 'reduced atomic coordinates require a periodic system',
                      1005: 'cannot open atomic coordinate file; check the input path',
                      1006: 'cannot read atomic coordinates; check row count and column format',
                      1101: 'inconsistent grid specification; set two of al_em, dl_em and num_rgrid_em',
                      1102: 'incompatible boundary settings; check periodicity and paired faces',
                      1103: 'inconsistent duration, step count and time step specification',
                      1104: 'native FDTD time step must be below the existing whole-domain CFL bound',
                      1110: 'LD diagonal/tensor material sidecar is missing or invalid; check the staged material file',
                      1111: 'LD diagonal/tensor update coefficients are nonfinite; inspect material scales and dt',
                      1112: 'off-diagonal tensor FDTD does not implement nonzero Bloch phase',
                      1114: 'subpixel update coefficients are invalid; inspect profile rates and dt',
                      1113: 'reference-frequency subpixel material profile is missing or invalid',
                      1120: 'FDTD material/boundary coefficient allocation failed; release memory and retry',
                      1119: 'native LD state array allocation failed; reduce per-rank grid or pole count, or release memory and retry',
                      1118: 'native FDTD core array allocation failed; reduce per-rank grid or release memory and retry',
                      1117: 'automatic MPI partition is unavailable for this rank count; supply an explicit spatial grid',
                      1115: 'cannot read the material-ID cube; check file availability, format, grid counts and values',
                      1116: 'material-ID reader staging allocation failed',
                      1105: 'Maxwell MPI partition must match attached ranks and use k/orbital factors of one',
                      1107: 'MPI mapper does not implement this process_allocation',
                      1106: 'local MPI grid is below the existing stencil support; adjust the spatial decomposition or grid size',
                      1010: 'unsupported propagator',
                      1011: 'source-support ACE is deferred',
                      1012: 'hse_sr_tolerance must be zero in the supported profile',
                      1013: "a yn_* option only accepts y or n (case-insensitive)"}.get(
                          status, 'native field initialization rejected')
                retryable_initialization=unanimous and embedded._admission_rejected(self.lib,
                    [(status, True)],
                    allowed=(1101,1102,1103,1104,1105,1106,1107,
                             1110,1111,1112,1113,1114,1115,1116,1117,1118,1119,1120),
                    query_name='sp_eh_init_recovery_protocol', comm=context.solver_comm)
                raise InputError(f'field rank {rank}: {reason} (native status {status}, unanimous={unanimous})')
            query=getattr(lib,'sp_eh_current_mask',None)
            if query is not None and getattr(lib,'sp_eh_step_owned',None) is not None:
                from .api import _bind_field_operations
                _bind_field_operations(lib,('sp_eh_current_mask',))
                mask=np.empty(len(self.point_ids),dtype=np.int32)
                code=self._call(query,len(self.point_ids),mask)
                agree_field_status(comm,'native current ownership query failed' if code else None)
                self.current_rows=np.flatnonzero(mask)
                self._port_layout = partition_ports(comm, self.current_rows, len(self.point_ids))

        except BaseException:
            self.failed=True
            if cleanup_safe:
                self.close()
            if retryable_initialization:embedded._used=False
            raise

    @property
    def timing(self):
        """salmonpy.time/2: j at (n+1/2)dt (lag 1, t=0 unused) -> A at (n+1/2)dt from E at n*dt."""
        return TimeSpec(self.dt,(InputPort('j',offset='1/2',lag=1,uses_t0=False),),(OutputPort('A',offset='1/2'),),
            history='zero-initialized plane-wave field; initial feedback current zero',
            integrator='native Yee: E at n*dt, saved H centered at E time; A_new = A_old - dt*S(E)')

    @staticmethod
    def _positions(indices, axes):
        from .field_input import _real
        xyz = np.column_stack([axis[i] for axis, i in zip(axes, indices.T)])
        return _real(xyz, (len(indices), 3), 'macro sample positions')

    @property
    def sample_positions(self):
        if hasattr(self, '_sample_positions'):
            return self._sample_positions
        return self._positions(self._grid_map.decode(), self.calculation.geometry.grid.coordinates)

    @sample_positions.setter
    def sample_positions(self, value):
        self._sample_positions = value

    @cached_property
    def A(self):
        """Dense initial samples for standalone access before direct routing."""
        return np.zeros((len(self.point_ids), 3))

    @cached_property
    def E(self):
        """Keep early reads and in-place changes independent of A."""
        return np.zeros((len(self.point_ids), 3))

    def _owned_initial_samples(self, name):
        # Avoid triggering the dense default when no caller requested it.
        existing = vars(self).get(name)
        if existing is None:
            return np.zeros((len(self.current_rows), 3))
        return existing[self.current_rows]

    def _pack_ports(self):
        if self.execution_mode != 'performance':
            return
        from .api import _bind_field_operations
        comm = self.context.solver_comm
        _bind_field_operations(self.lib, ('sp_eh_sample_mask', 'sp_eh_local_substeps'))
        mask = np.empty(len(self.point_ids), dtype=np.int32)
        code = self._call(self.lib.sp_eh_sample_mask, len(mask), mask)
        agree_field_status(comm, 'native sample ownership query failed' if code else None)
        self._port_peers = _sample_routes(comm, self.current_rows, self._port_layout.shared,
                                          np.flatnonzero(mask))
        self.A, self.E = self._owned_initial_samples('A'), self._owned_initial_samples('E')
        if hasattr(self, '_grid_map'):
            self._owned_positions = self._positions(self._grid_map.decode(self.current_rows),
                                                    self.calculation.geometry.grid.coordinates)

    def _advance_local(self, now, prior, steps, linear, has_previous):
        comm = self.context.solver_comm
        try:
            shape = (len(self.current_rows), 3)
            if now.shape != shape or prior.shape != shape or self.A.shape != shape:
                raise InputError('native sample rows differ from current ownership')
            A, E = np.empty_like(self.A), np.empty_like(self.A)
            code = self._call_performance(self.lib.sp_eh_local_substeps, len(self.point_ids),
                                          len(now), steps, int(linear), int(has_previous),
                                          now, prior, self.A, A, E)
            if code:
                raise RuntimeFailure('local E/H update failed: '+str(code))
            _exchange_samples(comm, self._port_peers, A, E)
        except BaseException as exc:
            import sys
            self.failed = True
            try:
                print(f'SALMONpy fatal native E/H field_rank={comm.rank} step={self.step_index+1} '
                      f'{type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
            finally:
                self.context._error_comm.Abort(1)
            raise
        self.A, self.E = A, E
        self.step_index += steps
        return A.copy()

    def sample_fields(self):
        """Read detached A/E point samples after a step; no collectives or update.

        A is at (n+1/2)dt, E at n*dt. Read H via sample_magnetic_field collectively.
        Packed fields use current_rows order. Empty owners return an empty mapping.
        """
        if self.closed or self.failed or self.step_index<1:
            raise InputError('field samples require a usable field after its first step')
        from .field_sampling import SampledField
        positions = getattr(self, '_owned_positions', None)
        if positions is None:
            positions = self.sample_positions
            if hasattr(self, '_port_peers'):
                positions = positions[self.current_rows]
        if hasattr(self, '_port_peers'):
            if not len(positions):return {}
        return {'A':SampledField('A',[(self.step_index+.5)*self.dt],positions,
                                 self.A[None,:,:],'A/c:au'),
                'E':SampledField('E',[self.step_index*self.dt],positions,
                                 self.E[None,:,:],'E:au')}

    def energy_observer(self,lower,upper):
        """Create an opt-in closed inner-box observer; this never advances a field.

        Collective setup on the field group. sample_step() reads only a live
        accepted-attempt backup before its release. Actual constitutive coefficients, including validated tensor/subpixel/Ohmic
        profiles; unsupported observations warn and report unavailable. Explicit
        observation also works in performance mode when the caller supplies a backup.
        """
        return _BoxEnergyObserver(self,lower,upper)

    def sample_planes(self,*,output_directory=None):
        """Collective explicit read: immutable planes on field rank0, None elsewhere.

        One gather coalesces diagnostics and owner-local tiles. Never advances,
        changes checkpoint state or samples an uncommitted transaction.
        Optional output_directory saves a separate no-overwrite archive only
        after capture succeeds; archive failure warns and returns the samples.
        Failures warn only on field rank0 and leave the calculation usable.
        """
        comm=self.context.solver_comm;error=None;tiles=[]
        try:
            if self.closed or self.failed:raise InputError('usable native field required')
            if getattr(self,'_step_guard',None) is not None or getattr(self,'_restore_candidate',None) is not None:
                raise InputError('sample planes after the protected step/restore is committed')
            if threading.current_thread() is not threading.main_thread():raise InputError('main thread required')
            self.native._live()
            fn=getattr(self.lib,'sp_eh_plane_read',None)
            if fn is None:raise InputError('runtime lacks read-only embedded plane ABI; explicitly rebuild')
            from .api import _bind_field_operations
            _bind_field_operations(self.lib,('sp_eh_plane_read',))
            for monitor in self.calculation.planes:
                info=np.empty(21,dtype=np.int32);dummy=np.empty(0,dtype=np.float64)
                offset=int(np.argmin(abs(self.calculation.geometry.grid.coordinates[monitor.axis]-monitor.position)))
                status=fn(monitor.axis+1,offset,0,info.ctypes.data,dummy.ctypes.data)
                if status:raise InputError(f'native plane unavailable at step{self.step_index}: status{status}')
                if (tuple(info[:3])!=(16909060,1,monitor.axis+1)
                    or info[3]!=info[5+monitor.axis]+offset or info[4]!=info[3]-1
                    or info[17]!=self.calculation.observation_stride or info[18]!=self.capacity
                    or np.any(info[11:14]<info[5:8]) or np.any(info[14:17]>info[8:11])
                    or np.any(info[14:17]<info[11:14])):
                    raise InputError('native plane ABI geometry/configuration differs')
                tangent=[d for d in range(3) if d!=monitor.axis]
                owns=[q for q,index in enumerate(info[3:5]) if info[11+monitor.axis]<=index<=info[14+monitor.axis]]
                values=None
                if owns:
                    sizes=info[14:17]-info[11:14]+1
                    n1,n2=(int(sizes[d]) for d in tangent)
                    values=np.empty(12*n1*n2,dtype=np.float64)
                    status=fn(monitor.axis+1,offset,len(values),info.ctypes.data,values.ctypes.data)
                    if status:raise InputError(f'native plane tile rejected: status{status}')
                    values=values.reshape(2,n2,n1,6).transpose(0,2,1,3)
                tiles.append((info,values))
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        reports=comm.gather((error,tiles),root=0)
        if comm.rank!=0:return None
        try:
            failures=[error for error,_ in reports if error]
            if failures:raise InputError(str(failures))
            from .fdtd import _plane_data
            result=[]
            for number,monitor in enumerate(self.calculation.planes):
                tangent=[d for d in range(3) if d!=monitor.axis]
                shape=tuple(self.calculation.geometry.grid.counts[d] for d in tangent)
                raw=np.empty((2,1,*shape,6));covered=np.zeros((2,*shape),dtype=bool)
                global_box=None
                for _,owned in reports:
                    info,values=owned[number]
                    if info[20]!=self.step_index:raise InputError('native plane clocks differ across ranks')
                    if global_box is None:global_box=tuple(info[5:11])
                    if tuple(info[5:11])!=global_box:raise InputError('native plane bounds differ across ranks')
                    if tuple(info[8:11]-info[5:8]+1)!=self.calculation.geometry.grid.counts:
                        raise InputError('native plane grid differs')
                    if values is None:continue
                    lo=info[11:14];hi=info[14:17]
                    spans=tuple(slice(int(lo[d]-info[5+d]),int(hi[d]-info[5+d]+1)) for d in tangent)
                    for q,index in enumerate(info[3:5]):
                        if not lo[monitor.axis]<=index<=hi[monitor.axis]:continue
                        if np.any(covered[(q,*spans)]):raise InputError('overlapping native plane tiles')
                        raw[(q,0,*spans,slice(None))]=values[q];covered[(q,*spans)]=True
                if not np.all(covered):raise InputError('incomplete native plane coverage')
                result.append(_plane_data(self.calculation,monitor,raw,[self.step_index],dict(
                    requested_position=monitor.position,source='explicit embedded snapshot',raw_tiles=len(reports))))
            if output_directory is not None:
                try:
                    from .outputs import save_arrays
                    arrays={}
                    for number,plane in enumerate(result):
                        for name,value in (('E',plane.E),('H',plane.H),('time',plane.time),('area',plane.area_weights)):
                            arrays[f'plane{number}_{name}']=value
                        for d,coordinates in enumerate(plane.coordinates):arrays[f'plane{number}_coordinate{d}']=coordinates
                    save_arrays(output_directory,arrays,metadata=dict(
                        schema='salmonpy.embedded-planes/1',step=self.step_index,
                        planes=[dict(axis=p.axis,position=p.position,**dict(p.config)) for p in result]))
                except Exception as exc:
                    import warnings
                    warnings.warn(f'Plane archive unavailable; field and returned samples preserved: {exc}',UserWarning,stacklevel=2)
            return tuple(result)
        except Exception as exc:
            import warnings
            warnings.warn(f'Plane diagnostic unavailable; field state preserved: {exc}',UserWarning,stacklevel=2)
            return None

    def sample_magnetic_field(self):
        """Collective field-group read of macro-centered raw H at (n+1/2)dt.

        Requires the optional sp_eh_sample_h ABI; old libraries reject explicitly.
        Every field rank must call. No time advance or saved-H averaging occurs.
        """
        return self._sample_h(fail_fast=False)

    def _sample_h(self, *, fail_fast):
        comm=self.context.solver_comm;error=None;fn=None
        try:
            if self.closed or self.failed or self.step_index<1:
                raise InputError('H samples require a usable field after its first step')
            fn=getattr(self.lib,'sp_eh_sample_h',None)
            if fn is None:raise InputError('runtime lacks sp_eh_sample_h; explicitly build an H-enabled runtime')
            self.native._live()
            from .api import _bind_field_operations
            _bind_field_operations(self.lib,('sp_eh_sample_h',))
            H=np.empty((len(self.point_ids), 3))
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        if fail_fast:
            if error:
                raise InputError(error)
        else:
            _agree(comm,error)
        error=None
        try:
            call = self._call_performance if fail_fast else self._call
            code=call(fn,len(self.point_ids),H)
            if code or not np.isfinite(H).all():error='native H sampling failed'
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        if fail_fast:
            if error:
                raise InputError(error)
        else:
            _agree(comm,error)
        from .field_sampling import SampledField
        return SampledField('H',[(self.step_index+.5)*self.dt],self.sample_positions,H[None,:,:],'H:au')

    def _write_manifest(self):
        if getattr(self, '_distributed_owners', False):
            return self._save_distributed_manifest(self.directory / 'salmonpy-coupled-field.json',
                                                   self.context.solver_comm)
        error=None
        if self.context.is_leader:
            try:
                self._save_manifest(self.directory / 'salmonpy-coupled-field.json')
            except Exception as exc:
                error = str(exc) or type(exc).__name__
        agree_field_status(self.context.solver_comm,error)

    def _call(self,fn,*args):
        from ._native_group import _directory_call
        self.native._live()
        return _directory_call(self.lib,self.context.solver_comm,self.directory,fn,*args,field_scope=True)

    def advance(self,J_previous):
        """Advance with identical global point currents on every field rank."""
        return self._advance(J_previous,owned=False)

    def advance_edges(self,indices,current):
        """Checked step with rank-local E-component currents, without averaging.

        Zero-based global indices[N,3]; current[N,3] in atomic units. Only each
        rank's owned cells contribute. Include the same edge at most once per
        source (duplicate rows intentionally superpose). List lengths may differ.
        """
        return self._advance(np.zeros_like(self.A),owned=False,edges=(indices,current))

    def electric_edge_geometry(self):
        """Local read-only global counts, E origins[component,axis], spacing."""
        from .api import _bind_field_operations
        if self.closed or self.failed:raise InputError('usable field required')
        _bind_field_operations(self.lib,('sp_eh_edge_geometry',))
        counts=np.empty(3,dtype=np.int32);origins=np.empty((3,3));spacing=np.empty(3)
        if self._call(self.lib.sp_eh_edge_geometry,counts,origins,spacing):raise RuntimeFailure('E-component geometry unavailable')
        return dict(counts=tuple(map(int,counts)),origin=origins,spacing=spacing)

    def electric_edges(self,indices):
        """Collectively sample raw E components at matching global offsets.

        This explicit read sums owned values within the field group, not globally
        across the application. It neither advances a field nor writes files.
        """
        return self._read_components(indices, 'sp_eh_edges_read', (), 'E-component')

    def component_field_geometry(self):
        """E/H origins[quantity,component,axis], global counts and spacing in bohr."""
        import ctypes as c
        from ._material_handles import kernel_function
        data=self.electric_edge_geometry();origins=np.empty((2,3,3))
        fn=kernel_function('sp_yee_component_origins',[c.c_void_p]*3)
        if fn(data['origin'].ctypes.data,data['spacing'].ctypes.data,origins.ctypes.data):
            raise RuntimeFailure('E/H component geometry unavailable')
        data['origin']=origins
        return data

    def component_fields(self,indices):
        """Raw E and time-centered H, shape[2,N,3], on their Yee grids.

        One reduction within the owning field group. No advance, files or
        application-wide field replication. H averages the stored half-step
        brackets at the current integer field step; no spatial collocation.
        """
        return self._read_components(indices, 'sp_eh_fields_read', (2,), 'component-field')

    def _read_components(self, indices, symbol, leading_shape, label):
        """One admission/read/reduction contract for raw Yee component queries."""
        from .api import _bind_field_operations
        comm=self.context.solver_comm;error=None;points=None
        try:
            points=self._edge_indices(indices)
            if self.closed or self.failed:raise InputError('usable field required')
            _bind_field_operations(self.lib,(symbol,))
        except Exception as exc:error=str(exc)
        records=comm.allgather((error,None if error else points.tolist()))
        if any(e for e,_ in records) or any(v!=records[0][1] for _,v in records):
            raise InputError('matching valid '+label+' query indices required: '+str(records))
        local=np.empty((*leading_shape,len(points),3));result=np.empty_like(local)
        code=self._call(getattr(self.lib,symbol),len(points),points,local)
        _agree(comm,label+' query failed' if code or not np.isfinite(local).all() else None)
        comm.Allreduce(local,result)
        return result

    def _edge_indices(self,indices):
        raw=np.asarray(indices)
        counts=np.array(self.calculation.geometry.grid.counts)
        if raw.ndim!=2 or raw.shape[1]!=3 or raw.dtype.kind not in 'iu':
            raise InputError('integer edge indices[N,3] required')
        if np.any(raw<0) or np.any(raw>=counts):raise InputError('edge offsets outside global grid')
        return np.ascontiguousarray(raw,dtype=np.int32)

    def advance_owned(self,J_previous):
        """Accept either packed owner rows or a dense current in plan order."""
        if self.current_rows is None:return self.advance(J_previous)
        return self._advance(J_previous,owned=True)

    @property
    def execution_mode(self):
        return self._execution_mode

    def _call_performance(self,fn,*args):
        import os
        self.native._live()
        code=self._performance_enter(os.fsencode(self.directory))
        if code:raise RuntimeFailure('performance I/O scope rejected; no collective recovery: '+str(code))
        try:return fn(*args)
        finally:self._performance_leave()

    def advance_substeps(self, J_now, J_previous, *, field_steps, current_policy):
        """Advance an unobserved optical block; collect point A/E only at its end.

        Individual checked-step recovery remains, not whole-block rollback.
        Call advance_owned per step instead when observing intermediate fields.
        """
        from .api import _bind_field_operations
        comm = self.context.solver_comm
        checked = self.execution_mode == 'checked'
        error = None
        try:
            if self.closed or self.failed:
                raise InputError('closed or failed field')
            if isinstance(field_steps, (bool, np.bool_)) or not isinstance(field_steps, (int, np.integer)) or field_steps < 1 or self.step_index + field_steps > self.capacity:
                raise InputError('positive substeps within field capacity required')
            if current_policy not in ('linear-extrapolation', 'hold-last-accepted'):
                raise InputError('unknown current policy')
            now = np.ascontiguousarray(J_now, dtype=np.float64)
            prior = np.zeros_like(now) if J_previous is None else np.ascontiguousarray(J_previous, dtype=np.float64)
            if self.current_rows is None or now.shape not in (self.A.shape, (len(self.current_rows), 3)) or prior.shape != now.shape:
                raise InputError('point-current shape differs from field points')
            if checked and (not np.isfinite(now).all() or not np.isfinite(prior).all()):
                raise InputError('finite point currents required')
            if self.step_index == 0 and np.any(now):
                raise InputError('initial feedback current must be zero')
            packed = hasattr(self, '_port_peers')
            if not packed and not hasattr(self, '_substeps_fn'):
                _bind_field_operations(self.lib, ('sp_eh_substeps',))
                self._substeps_fn = self.lib.sp_eh_substeps
            field_steps = int(field_steps)
            if not packed and now.shape == self.A.shape:
                now = np.ascontiguousarray(now[self.current_rows])
                prior = np.ascontiguousarray(prior[self.current_rows])
            if not packed:
                next_A = np.empty_like(self.A)
                E = np.empty_like(self.E)
                completed = np.zeros(1, dtype=np.int32)
        except Exception as exc:
            error = str(exc)
        if checked:
            _agree(comm, error)
        elif error:
            raise InputError(error)
        if packed:
            return self._advance_local(now, prior, field_steps,
                                       current_policy == 'linear-extrapolation', J_previous is not None)
        fn = self._substeps_fn
        call = self._call if checked else self._call_performance
        try:
            code = call(fn, len(self.point_ids), len(now), field_steps,
                        int(current_policy == 'linear-extrapolation'), int(J_previous is not None),
                        int(checked), now, prior, self.A, next_A, E, completed)
        except BaseException:
            self.failed = True
            raise
        recoverable = checked and code in (20, 21, 22, 23, 24)
        if code == 0 or recoverable:
            self.A = next_A
            self.E = E
            self.step_index += int(completed[0])
        if code == 24 and checked:
            raise RuntimeFailure('FDTD tensor workspace allocation failed; completed optical prefix retained')
        if recoverable:
            raise NumericalError('optical substep rejected; completed prefix retained, composite step not retriable')
        if code:
            self.failed = True
            raise RuntimeFailure('field substeps failed; composite state unusable: ' + str(code))
        return self.A.copy()

    def point_sampling_counts(self):
        """Local counters for point-value reductions, excluding halo/status MPI."""
        from .api import _bind_field_operations
        _bind_field_operations(self.lib, ('sp_eh_point_sampling_counts',))
        values = np.empty(3, dtype=np.int64)
        # This native query does not access files or perform MPI.
        code = self.lib.sp_eh_point_sampling_counts(values.ctypes.data)
        if code:
            raise RuntimeFailure('field sampling counters unavailable')
        return dict(zip(('E', 'H', 'block_A_E'), map(int, values)))

    def _advance_performance(self,J_previous,*,owned):
        if self.closed or self.failed or self.step_index>=self.capacity:
            raise InputError('closed, failed or exhausted field')
        J=np.ascontiguousarray(J_previous,dtype=np.float64)
        if hasattr(self, '_port_peers'):
            if not owned:raise InputError('packed field requires owner currents')
            return self._advance_local(J, J, 1, False, False)
        if owned and J.shape==self.A.shape:J=np.ascontiguousarray(J[self.current_rows])
        if J.shape!=((len(self.current_rows),3) if owned else self.A.shape):
            raise InputError('point-current shape must match field points')
        E=np.empty_like(self.A);next_A=np.empty_like(self.A)
        try:
            code=self._call_performance(self._performance_fn,len(self.point_ids),len(J),int(owned),J,self.A,next_A,E)
            if code:raise RuntimeFailure('performance field failed; state is not guaranteed preserved: '+str(code))
        except BaseException:
            self.failed=True
            raise
        self.A=next_A;self.E=E;self.step_index+=1
        return self.A.copy()

    def _advance(self,J_previous,*,owned,edges=None):
        if self.execution_mode=='performance' and edges is None:return self._advance_performance(J_previous,owned=owned)
        comm=self.context.solver_comm;error=None
        try:
            if self.closed or self.failed or self.step_index>=self.capacity:raise InputError('closed, failed or exhausted field')
            if edges is not None:
                if self.execution_mode!='checked':raise InputError('direct edge currents currently require checked execution mode')
                from .api import _bind_field_operations
                from .field_input import _real
                edge_indices=self._edge_indices(edges[0])
                edge_current=np.ascontiguousarray(_real(edges[1],(len(edge_indices),3),'edge currents'))
                _bind_field_operations(self.lib,('sp_eh_step_edges',))
            J=np.array(J_previous,dtype=np.float64,order='C')
            if owned and J.shape==self.A.shape:J=np.ascontiguousarray(J[self.current_rows])
            if J.shape!=((len(self.current_rows),3) if owned else self.A.shape) or not np.isfinite(J).all():
                raise InputError('finite point currents required')
            if self.step_index==0 and np.any(J):raise InputError('initial feedback current must be zero')
            E=np.empty_like(self.A)
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        # One admission exchange contains both local validity and exact values.
        # Every member makes the same decision, including on remote failure.
        checks=comm.allgather((error,None if error or owned else (J.tolist() if edges is None else 'component-current-lists')))
        errors=[item[0] for item in checks]
        if any(errors):raise InputError(str(errors))
        values=[item[1] for item in checks]
        if any(v!=values[0] for v in values):
            raise InputError('field currents differ across ranks')
        workspace_rejected=False
        try:
            checked=getattr(self.lib,'sp_eh_step_checked',None)
            if edges is not None:
                code=self._call(self.lib.sp_eh_step_edges,len(self.point_ids),len(edge_indices),edge_indices,edge_current,self.A,E)
            elif owned:
                from .api import _bind_field_operations
                _bind_field_operations(self.lib,('sp_eh_step_owned',))
                fn=self.lib.sp_eh_step_owned
                code=self._call(fn,len(self.point_ids),len(self.current_rows),J,self.A,E)
            elif checked is not None:
                from .api import _bind_field_operations
                _bind_field_operations(self.lib,('sp_eh_step_checked',))
                code=self._call(checked,len(self.point_ids),J,self.A,E)
            else:
                code=self._call(self.lib.sp_eh_step,len(self.point_ids),J,E)
            # Compute a local candidate only; commit remains after group agreement.
            finite_E=finite_A=False;integration_error=None;updated_A=None
            try:
                finite_E=bool(np.isfinite(E).all())
                if code==0 and finite_E:
                    with np.errstate(over="ignore",invalid="ignore"):
                        updated_A=self.A-self.dt*E
                    finite_A=bool(np.isfinite(updated_A).all())
            except Exception as exc:
                integration_error=f'{type(exc).__name__}: {exc}'
            outcomes=comm.allgather((int(code),finite_E,finite_A,integration_error))
            native_outcomes=[(status,valid_E) for status,valid_E,_,_ in outcomes]
            if embedded._admission_rejected(self.lib,native_outcomes,allowed=(20,21,22,23,24),query_name='sp_eh_recovery_protocol', comm=comm):
                if int(code)==24:
                    workspace_rejected=True
                    raise RuntimeFailure('FDTD tensor workspace allocation failed before state update; release memory and retry')
                raise NumericalError('native field numerical state restored without replay; retry permitted: '+str(native_outcomes))
            if any(status or not valid_E for status,valid_E,_,_ in outcomes):
                raise InputError('native field advance failed')
            errors=[error for _,_,_,error in outcomes if error]
            if errors:raise InputError(errors[0])
            if any(not valid_A for _,_,valid_A,_ in outcomes):
                raise InputError('nonfinite integrated A')
        except NumericalError:
            raise
        except BaseException as exc:
            if workspace_rejected:raise
            self.failed=True
            self._manifest['failure']=str(exc)
            raise
        self.E=E;self.A=updated_A;self.step_index+=1
        return self.A.copy()

    def close(self):
        if self.closed:return
        code=0
        if self.initialized:
            code=self._call(self.lib.sp_eh_close)
        # 1121 is collective and the native context has already been released.
        if code==1121:
            self.failed=True
            self._manifest['failure']='incomplete grouped observation output'
        else:
            _agree(self.context.solver_comm,'native field close failed' if code else None)
        self.native.close();self.closed=True
        self._manifest['completed_steps']=self.step_index
        self._manifest['status']='failed' if self.failed else ('completed' if self.step_index==self.capacity else 'stopped')
        self._write_manifest()
        if code==1121:raise InputError(self._manifest['failure'])

    def __enter__(self):return self
    def __exit__(self,*args):self.close()


class MultiscaleField:
    """Single-rank execution of an existing Multiscale1D state.

    Plan point order maps to material cells 1..N. The original field owns its
    arrays, boundary update and initial zero-feedback rule.
    """
    electronic_clock_offset = '0'

    def __init__(self, context, state):
        from .maxwell import _Multiscale1DState
        if context.group.role != 'field' or context.solver_comm.size != 1:
            raise InputError('Multiscale1D requires exactly one field rank')
        if not isinstance(state, _Multiscale1DState):
            raise InputTypeError('Multiscale1D.new_state result required')
        if state.step_index != 0 or state.points != len(context.plan.point_ids):
            raise InputError('fresh field with one material cell per plan point required')
        self.context = context
        self.state = state
        self.point_ids = context.plan.point_ids
        self.closed = self.failed = False
        for point, A in zip(self.point_ids, state.A):
            if np.any(A != 0):
                raise InputError(f'point {point} has nonzero A(0)={A.tolist()}; '
                                 'increase left vacuum cells or delay the incident pulse')

    @property
    def dt(self): return self.state.dt
    @property
    def step_index(self): return self.state.step_index
    @property
    def timing(self): return self.state.timing
    @property
    def A(self): return self.state.A
    @property
    def capacity(self): return self.state.config.steps
    @property
    def E(self):
        start = dict(self.state.config.parameters)['vacuum'][0]
        return self.state.grid_E[start:start+len(self.point_ids)].copy()

    def sample_fields(self):
        """Read detached A(n dt)/E((n-1)dt) samples in point order; H absent."""
        if self.closed or self.failed or self.step_index<1:
            raise InputError('field samples require a usable field after its first step')
        from .field_sampling import SampledField
        start=dict(self.state.config.parameters)['vacuum'][0]
        positions=np.zeros((len(self.point_ids),3))
        positions[:,0]=self.state.x[start:start+len(self.point_ids)]
        return {'A':SampledField('A',[self.step_index*self.dt],positions,self.A[None,:,:],'A/c:au'),
                'E':SampledField('E',[(self.step_index-1)*self.dt],positions,self.E[None,:,:],'E:au')}

    def advance(self, j):
        if self.closed or self.failed:
            raise InputError('field is not usable')
        return self.state.step(j)

    def close(self):
        self.closed = True


_SAMPLE_WINDOW = 8


def _exchange_samples(comm, peers, A, E):
    """Forward only center rows. No incoming row is a source for another peer."""
    if not peers:
        return
    if not (callable(getattr(comm, 'Irecv', None)) and callable(getattr(comm, 'Isend', None))):
        for peer, send, receive in peers:
            block = np.empty((len(receive), 6))
            comm.Sendrecv(np.concatenate((A[send], E[send]), axis=1), dest=peer, sendtag=27109,
                          recvbuf=block, source=peer, recvtag=27109)
            A[receive], E[receive] = block[:, :3], block[:, 3:]
        return

    # Sorted peers give every rank the same relative order of undirected
    # edges (min rank, max rank). Post both directions before waiting.
    pending = []

    def finish(*, refill):
        index = 0
        # A slot owns both buffers until its last active direction completes.
        waitany = getattr(type(pending[0][3][0]), 'Waitany', None) if refill else None
        while waitany is not None:
            active = [(i, j, req) for i, (_, _, _, requests) in enumerate(pending)
                      for j, req in enumerate(requests)]
            done = waitany([req for _, _, req in active])
            if not 0 <= done < len(active):
                raise RuntimeFailure('no active request in a full field sample window')
            index, direction, _ = active[done]
            requests = pending[index][3]
            requests.pop(direction)
            if not requests:
                break
        receive, incoming, outgoing, requests = pending.pop(index)
        for request in requests:
            request.Wait()
        if incoming is not None:
            A[receive], E[receive] = incoming[:, :3], incoming[:, 3:]

    for peer, send, receive in peers:
        if len(pending) == _SAMPLE_WINDOW:
            finish(refill=True)
        incoming = outgoing = None
        requests = []
        if len(receive):
            incoming = np.empty((len(receive), 6))
            requests.append(comm.Irecv(incoming, source=peer, tag=27109))
        if len(send):
            outgoing = np.concatenate((A[send], E[send]), axis=1)
            requests.append(comm.Isend(outgoing, dest=peer, tag=27109))
        if requests:
            pending.append((receive, incoming, outgoing, requests))
    if pending:
        # All remaining buffers are live and receive rows are disjoint.
        # Complete the tail in one MPI call, including partially drained peers.
        waitall = getattr(type(pending[0][3][0]), 'Waitall', None)
        if waitall is not None:
            waitall([request for *_, requests in pending for request in requests])
            for receive, incoming, _, _ in pending:
                if incoming is not None:
                    A[receive], E[receive] = incoming[:, :3], incoming[:, 3:]
            return
    while pending:
        finish(refill=False)


def _sample_routes(comm, rows, shared, centers):
    """Only shared centers need to announce their location to other owners."""
    # Both lists come from flatnonzero in ascending order. Private rows
    # must match exactly, but need no entry in either routing dictionary.
    offsets, source, buckets = {}, {}, {}
    error = None
    if not shared:
        if not np.array_equal(rows, centers):
            error = 'missing or invalid native sample owner'
    else:
        cursor = 0
        for offset, row in enumerate(rows):
            local = cursor < len(centers) and centers[cursor] == row
            if local:
                cursor += 1
            if row not in shared:
                if not local:
                    error = 'missing native sample owner'
                continue
            offsets[row] = offset
            if local:
                source[row] = comm.rank
                for peer in shared[row]:
                    if peer != comm.rank:
                        buckets.setdefault(peer, []).append(int(row))
        if cursor != len(centers):
            error = 'invalid or duplicate native sample owner'
    for peer, part in _exchange(comm, buckets, _CENTERS):
        for row in part:
            if row in source or peer not in shared.get(row, ()):
                error = 'invalid or duplicate native sample owner'
            source[row] = peer
    if len(source) != len(shared) or len(offsets) != len(shared):
        error = error or 'missing native sample owner'
    agree_field_status(comm, error)
    routes = {}
    for row, ranks in sorted(shared.items()):
        origin = source[row]
        if origin == comm.rank:
            for peer in ranks:
                if peer != origin:
                    routes.setdefault(peer, ([], []))[0].append(offsets[row])
        else:
            routes.setdefault(origin, ([], []))[1].append(offsets[row])
    return tuple((peer, np.asarray(send, dtype=np.intp), np.asarray(receive, dtype=np.intp))
                 for peer, (send, receive) in sorted(routes.items()))


def _collect_timing(response):
    if hasattr(type(response), '_point_timing'):
        return response._point_timing()
    return response.timing_records()


class _OwnerHistory:
    @property
    def timing(self):
        return timing_dict(self._timing, cache=True)

    @timing.setter
    def timing(self, value):
        self._timing = value

    def save_history_interval(self, directory, frames):
        """All field ranks save one nonempty interval of owner-local frames."""
        from ._direct_response import save_history_interval
        return save_history_interval(self.response, directory, frames, getattr(self.field, "point_ids", None))

    def gather_history(self, frames):
        """All field ranks call with matching local frames at output time."""
        from ._direct_response import gather_history
        return gather_history(self.response, frames)

    @property
    def current_rows(self):
        """Global point indices of local frame rows, or None for dense frames."""
        return getattr(self.response, '_owned_rows', None)

    def _sample(self, array):
        rows = self.current_rows
        return array.copy() if rows is None or len(array) == len(rows) else array[rows]


def _setup_current_routing(stepper, *, field_packets=False):
    response, field = stepper.response, stepper.field
    if isinstance(field, (NativeEHField, CoordinateEHField)) and field.current_rows is not None:
        response._field_local_rows = field.current_rows
        response._field_ports = field._port_layout
    selected = _select_response_admission(response, field_packets=field_packets)
    error = None
    try:
        CoupledStepper._configure_current_routing(stepper)
        if getattr(response, '_direct_enabled', False) and getattr(response, '_owned_rows', None) is not None:
            field._pack_ports()
            if hasattr(field, '_grid_publication') and hasattr(field, '_port_peers'):
                field._grid_map.release(*field._grid_publication)
    except Exception as exc:
        error = str(exc) or type(exc).__name__
    response.agree(error)
    return selected


def _finish_current_step(stepper, payload, upstream_error, samples, *, field_packets=False,
                         subcycled=False, per_step=False, return_frame=True):
    """Vote once on the response and detached history before publishing either."""
    response = stepper.response
    protected = getattr(response, '_protected_step', False)
    fast = (not protected and stepper._merge_response_admission
            and getattr(response, 'execution_mode', 'checked') == 'performance')
    error = result = cause = None
    phase = 'response'
    try:
        current = _response_from_field(response, payload, upstream_error, field_packets=field_packets,
                                       merge=stepper._merge_response_admission)
        phase = 'history'
        next_step = stepper.step_index + 1
        if stepper.field is not None:
            # Extrapolation and restart need independent state even without output.
            if subcycled:
                previous = stepper.J.copy()
            if return_frame:
                result = stepper._history_frame(next_step, samples, per_step)
                result['J_previous'] = stepper.J.copy()
                result['J_charge'] = current.copy()
    except Exception as exc:
        if protected:
            raise
        if fast:
            # The merged performance response already owns its abort path.
            if phase == 'history':
                response._abort_step(exc)
            raise
        cause = exc
        error = f'coupled step {phase}: {type(exc).__name__}: {exc}'
    # Protected operations vote in guarded_step, including peers that raised.
    if not protected and not fast:
        try:
            response.agree(error)
        except InputError as agreed:
            # Every rank reports the same decision. Preserve local detail as its cause.
            if cause is not None and cause is not agreed:
                raise agreed from cause
            raise
    if stepper.field is not None:
        if subcycled:
            stepper._previous_J = previous
        stepper.J = current
    stepper.step_index = next_step
    return result


def _coupled_failure(stepper, error, *, voted=False):
    """Only guarded_step votes cover every owner, metadata and token retirement.

    MPI agreement describes the vote, never the health of the communicator.
    """
    kind = 'coupled_unverified'
    if voted:
        if error.rollback_errors:
            kind = 'coupled_rollback_failed'
        elif error.phase == 'release':
            kind = 'coupled_release_failed'
        elif error.original_preserved:
            if error.cleanup_errors:
                kind = 'coupled_cleanup_failed'
            elif error.phase == 'operation':
                kind = 'coupled_restored'
            elif error.phase in ('admission', 'capture'):
                kind = 'coupled_rejected'
    _step_error(error, kind)
    if kind not in ('coupled_restored', 'coupled_rejected'):
        stepper.response.failed = True
        if voted and stepper.field is not None:
            stepper.field.failed = True


class CoupledStepper(_OwnerHistory):
    """Collective outer schedule; material implementations remain replaceable.

    Construct ResponseSession on every rank; pass NativeEHField on field ranks
    and None on material ranks, or use from_multiscale. Call step everywhere. Close the response, field,
    and ParallelContext in that order. A step failure invalidates the response.
    """
    @classmethod
    def from_multiscale(cls, context, bindings, field=None, *, point_record=None, point_map=None, execution_mode="performance"):
        """Collective factory. Only the single field rank supplies a fresh state.

        Validate A(0) before creating any material state. All ranks call step,
        response.close and field/context cleanup as for native E/H coupling.
        """
        from .material_response import ResponseSession
        adapter = None; error = None; dt = None
        try:
            if context.group.role == 'field':
                adapter = MultiscaleField(context, field)
                dt = adapter.dt
            elif field is not None:
                raise InputError('material ranks must not provide a field')
        except Exception as exc:
            error = str(exc)
        if context.group.role == 'field':
            from ._direct_response import field_error
            local = field_error(context.solver_comm, error)
        else:
            errors = context.solver_comm.allgather(error)
            local = next((e for e in errors if e), None)
        failures = context.leaders.allgather(local) if context.is_leader else None
        failures = context.solver_comm.bcast(failures, root=0)
        if any(failures):
            raise InputError(next(e for e in failures if e))
        if context.is_leader:
            dt = context.leaders.bcast(dt, root=context.field_group)
        dt = context.solver_comm.bcast(dt, root=0)
        response = ResponseSession(context, bindings, dt=dt, point_record=point_record, point_map=point_map, execution_mode=execution_mode)
        try:
            return cls(response, adapter)
        except BaseException:
            response.close()
            raise

    def __init__(self,response,field=None):
        self.response=response;self.field=field;self.step_index=0
        context=response.context;error=None
        if response.closed or response.failed or response.step_index!=0:
            error='coupling requires a fresh response session'
        if context.group.role=='field':
            if not isinstance(field,(NativeEHField,MultiscaleField)) or field.context is not context:
                error='matching field adapter required on field ranks'
            elif field.closed or field.failed or field.step_index!=0:
                error='coupling requires a fresh field'
            elif field.dt!=response.dt or field.point_ids!=context.plan.point_ids:
                error='field/response dt and point order must match'
        elif field is not None:error='material ranks must not provide a field'
        if getattr(response,'_field_contracts',None) is not None:
            error='field packet sessions require explicit sampling; CoupledStepper currently requires legacy A response'
        response.agree(error)
        self.timing=self._check_timing(response,field)
        self._merge_response_admission = _setup_current_routing(self)
        rows = self.current_rows
        count = len(context.group.point_ids) if field is None else (
            len(context.plan.point_ids) if rows is None else len(rows))
        self.J = np.zeros((count, 3))

    def _configure_current_routing(self):
        field=self.field
        if isinstance(field,(NativeEHField, CoordinateEHField)) and field.current_rows is not None:
            comm = self.response.context.solver_comm
            field._manifest['current_routing'] = 'spatial-owned'
            field._distributed_owners = comm.size > 1 and getattr(self.response, '_direct_enabled', False)
            if field._distributed_owners:
                self.response._deferred_scatter_points = len(field.point_ids)
            else:
                rows = gather_field_rows(comm, field.current_rows, len(field.point_ids))
                if comm.rank == 0:
                    self.response._field_current_rows_by_rank = rows
                    field._manifest['current_rows_by_field_rank'] = rows
            field._write_manifest()

    @staticmethod
    def _check_timing(response,field):
        """Collect every point's matter declaration and check it against the field's.

        The field adapter declares the electronic clock offset (0 or 1/2).
        Returns {'field', 'matter' (by point), 'electronic_clock_offset'} on all ranks.
        """
        context=response.context
        matter = _collect_timing(response)
        result=None;error=None
        try:
            if context.group.role=='field':
                if not isinstance(matter, PointTiming) and set(matter)!=set(context.plan.point_ids):raise InputError('timing missing for some points')
                for point,record in matter.items():
                    try:
                        spec = TimeSpec.from_dict(record)
                        if spec.output('j') is None:
                            raise InputError('response service requires physical charge current j')
                        check_loop(field.timing,spec.shifted(field.electronic_clock_offset))
                    except ValueError as exc:raise InputError(f'point {point}: {exc}') from None
                result={'field':field.timing.to_dict(),'electronic_clock_offset':field.electronic_clock_offset}
        except Exception as exc:error=str(exc)
        response.agree(error)
        if context.is_leader:result=context.leaders.bcast(result,root=context.field_group)
        result = context.solver_comm.bcast(result, root=0)
        return {**result, 'matter': matter} if result is not None else None

    def step_protected(self, targets, *, return_frame=True):
        """Opt-in mixed step with explicit full-state/side-effect rollback targets.

        Provide exactly one StepTarget per local field/material owner. No native
        capability is inferred. Known callback failures must return quiescently
        everywhere. Retry only when StepRecoveryError.original_preserved is true
        and cleanup_errors is empty. Ordinary step retains its old behavior.
        """
        from .stepping import StepTarget, StepRecoveryError, guarded_step
        r=self.response;error=None;items=()
        try:
            if r.closed or r.failed or r.context.closed:
                raise InputError('usable response required for protected step')
            if (r.step_index != self.step_index or (self.field is not None and
                    (self.field.closed or self.field.failed or self.field.step_index != self.step_index))):
                raise InputError('protected step requires a usable synchronized field and response')
            items=tuple(targets)
            expected=([self.field] if self.field is not None else [])+list(r.states.values())
            if any(not isinstance(t,StepTarget) for t in items):
                raise InputError('explicit StepTarget required for each local owner')
            if (len(items)!=len(expected) or len({id(t.owner) for t in items})!=len(items)
                    or {id(t.owner) for t in items}!={id(s) for s in expected}):
                raise InputError('protected step must cover exactly every local field/material owner')
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        r.agree(error)

        def capture():
            m=r._measurements
            arrays={'J':(self.J,self.J.copy()),'A':(r._A,r._A.copy())}
            from .field_input import FieldAdapter
            adapters={p:('fields',a._steps,a._failed) if isinstance(a,FieldAdapter) else ('A',a.A,a.A.copy())
                      for p,a in r._adapters.items()}
            return {'step':self.step_index,'response_step':r.step_index,'failed':r.failed,
                    'arrays':arrays,'adapters':adapters,
                    'seconds':(m.seconds,dict(m.seconds)),
                    'calls':(m.calls,dict(m.calls)),'errors':(m.errors,list(m.errors))}

        def rollback(token):
            # Preserve original array/dictionary aliases as well as values.
            self.step_index=token['step'];r.step_index=token['response_step']
            r.failed=token['failed']
            for original,values in token['arrays'].values():
                if not np.array_equal(original,values):original[:]=values
            self.J=token['arrays']['J'][0];r._A=token['arrays']['A'][0]
            for p,(kind,original,values) in token['adapters'].items():
                if kind=='fields':
                    r._adapters[p]._steps=original;r._adapters[p]._failed=values
                else:
                    if not np.array_equal(original,values):original[:]=values
                    r._adapters[p].A=original
            for name in ('seconds','calls'):
                original,values=token[name]
                original.clear();original.update(values)
                setattr(r._measurements,name,original)
            original,values=token['errors'];original[:]=values
            r._measurements.errors=original

        metadata=StepTarget('__coupling_metadata__',self,capture,rollback)
        try:
            def protected_update():
                r._protected_step = True
                coordinate = isinstance(self.field, CoordinateEHField)
                if coordinate:
                    self.field._protected_step = True
                try:
                    return self.step(return_frame=return_frame)
                finally:
                    if coordinate:
                        self.field._protected_step = False
                    r._protected_step = False
            return guarded_step(protected_update,(metadata,)+items,context=r.context)
        except StepRecoveryError as exc:
            _coupled_failure(self, exc, voted=True)
            raise
        except BaseException as exc:
            # Interrupted votes cannot establish rollback.
            _coupled_failure(self, exc)
            raise

    def step(self, *, return_frame=True):
        """Advance one step. Set return_frame=False to omit detached output only."""
        r=self.response;context=r.context;A=None;error=None
        if r.closed or r.failed:error='response is not usable'
        if r.step_index!=self.step_index or (self.field is not None and self.field.step_index!=self.step_index):
            error='field and response histories are not synchronized'
        # Ordinary performance steps abort locally without a preflight vote.
        if getattr(r,'execution_mode','checked')=='checked':
            try:r.agree(error)
            except Exception:
                r.failed=True
                raise
        if self.field is not None and error is None:
            try:
                if isinstance(self.field,NativeEHField) and getattr(self.field,'current_rows',None) is not None:
                    A=self.field.advance_owned(self.J)
                else:
                    A=self.field.advance(self.J)
            except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        try:
            payload = A if context.group.role == 'field' and (
                context.is_leader or getattr(r, '_direct_enabled', False)) else None
            return _finish_current_step(self, payload, error, A, return_frame=return_frame)
        except BaseException as exc:
            _coupled_failure(self, exc)
            raise

    def _history_frame(self, next_step, A, per_step):
        n, dt = self.field.step_index, self.field.dt
        return {'field_time': n*dt, 'electronic_local_time': n*dt,
                'electronic_field_clock': (n+float(Fraction(self._timing['electronic_clock_offset'])))*dt,
                'A_over_c': self._sample(A), 'E_at_points': self._sample(self.field.E),
                'E_time': (n-1 if isinstance(self.field, MultiscaleField) else n)*dt}


def _initial_packet_current(context, field):
    points = context.group.point_ids if field is None else field.point_ids
    return np.zeros((len(points), 3))


class PacketCoupledStepper:
    """Exact native samples -> explicit packet current -> next field update.

    All context ranks participate. No interpolation, implicit dipole conversion
    or whole-session rollback. Initial feedback is zero, as in CoupledStepper.
    """
    def __init__(self,response,field=None):
        from .field_input import FieldContract
        self.response=response;self.field=field;self.step_index=0
        cxt=response.context;error=None;record=None
        try:
            contracts=response._field_contracts
            if response.closed or response.failed or response.step_index!=0 or contracts is None:
                raise InputError('fresh packet response session required')
            if cxt.group.role=='field':
                if not isinstance(field,(NativeEHField,MultiscaleField)) or field.context is not cxt:
                    raise InputError('matching native/1D field required')
                if field.closed or field.failed or field.step_index!=0 or field.dt!=response.dt or field.point_ids!=cxt.plan.point_ids:
                    raise InputError('fresh field with matching dt/point order required')
                native=isinstance(field,NativeEHField)
                if native:
                    positions=field.sample_positions
                    phase=.5
                    available={'A':(.5,0),'E':(0,0),'H':(.5,0)}
                else:
                    start=dict(field.state.config.parameters)['vacuum'][0]
                    positions=np.zeros((len(field.point_ids),3))
                    positions[:,0]=field.state.x[start:start+len(field.point_ids)]
                    phase=0.
                    available={'A':(0,0),'E':(0,1)}
                needs_H=False
                for i,point in enumerate(field.point_ids):
                    contract=contracts[point]
                    if (contract.position_unit!='bohr' or not np.array_equal(contract.position,positions[i])
                            or contract.timing.t0!=0 or contract.timing.clock_offset!=0):
                        raise InputError('packet coupling requires exact mapped position and zero local clock origin')
                    output=contract.timing.output('j')
                    if output is None or float(output.offset)!=phase or output.sampling!='point':
                        raise InputError('current output phase differs from field feedback schedule')
                    check_port_metadata(output, InputPort('j'), label='packet current feedback')
                    for port in contract.timing.inputs:
                        if (port.quantity not in available or (float(port.offset),port.lag)!=available[port.quantity]
                                or port.sampling!='point' or contract.units[port.quantity]!={'A':'A/c:au','E':'E:au','H':'H:au'}[port.quantity]):
                            raise InputError('port clock/unit is unavailable without explicit interpolation')
                        needs_H |= port.quantity=='H'
                if needs_H:
                    field.native._live()
                    if getattr(field.lib,'sp_eh_sample_h',None) is None:
                        raise InputError('H-enabled runtime required before packet coupling')
                record={'schema':'salmonpy.packet-coupling/1','current_offset':phase,'needs_H':needs_H,
                        'field_kind':'native-EH' if native else 'Multiscale1D',
                        'initial_feedback':'zero; not a measured ground-state current',
                        'positions_bohr':positions.tolist(),
                        'point_contracts':{p:contracts[p].timing.to_dict() for p in field.point_ids}}
            elif field is not None:raise InputError('material ranks must not supply field')
            current = _initial_packet_current(cxt, field)
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        response.agree(error)
        # Packet contracts describe clocks but do not carry the native projector.
        # Validate it collectively before publishing timing or setting up routing.
        if hasattr(type(response), '_point_timing'):
            response._point_timing()
        if cxt.is_leader:record=cxt.leaders.bcast(record,root=cxt.field_group)
        self.timing=cxt.solver_comm.bcast(record,root=0)
        self.J = current
        self._merge_response_admission = _setup_current_routing(self, field_packets=True)

    step_protected = CoupledStepper.step_protected

    def step(self, *, return_frame=True):
        """Advance one step. Set return_frame=False to omit detached output only."""
        from .field_input import FieldPacket,FieldValue
        r=self.response;cxt=r.context;error=None;packets=None;samples=None
        try:
            if r.closed or r.failed or r.step_index!=self.step_index:
                raise InputError('packet response is unusable or out of sync')
            if self.field is not None:
                if self.field.closed or self.field.failed or self.field.step_index!=self.step_index or self.step_index>=self.field.capacity:
                    raise InputError('packet field is unusable, exhausted or out of sync')
                if self.timing['needs_H']:self.field.native._live()
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        fast = (self._merge_response_admission and getattr(r, 'execution_mode', 'checked') == 'performance'
                and not getattr(r, '_protected_step', False))
        if fast and error:
            r._abort_step(error)
        if not fast and (getattr(r,'execution_mode','checked')=='checked' or self.timing['needs_H']):
            r.agree(error)
        try:
            if self.field is not None and error is None:
                try:
                    if isinstance(self.field,NativeEHField) and getattr(self.field,'current_rows',None) is not None:
                        self.field.advance_owned(self.J)
                    else:
                        self.field.advance(self.J)
                    samples=self.field.sample_fields()
                except Exception as exc:error=f'{type(exc).__name__}: {exc}'
            if self.timing['needs_H']:
                if fast:
                    if error:
                        r._abort_step(error)
                else:
                    r.agree(error)
                error=None
                if self.field is not None:
                    try:
                        if (fast and isinstance(self.field, NativeEHField)
                                and self.field.execution_mode == 'performance'
                                and getattr(self.field.sample_magnetic_field, '__func__', None)
                                is NativeEHField.sample_magnetic_field):
                            samples['H'] = self.field._sample_h(fail_fast=True)
                        else:
                            samples['H'] = self.field.sample_magnetic_field()
                    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
            if error is None and self.field is not None and cxt.is_leader:
                try:
                    packets={}
                    for i,point in enumerate(self.field.point_ids):
                        components={}
                        for q in r._field_contracts[point].units:
                            sample=samples[q]
                            components[q]=FieldValue._from_transport(sample.values[0,i],time=sample.times[0],
                                position=sample.positions[i],unit=sample.unit,checked=getattr(r,"execution_mode","checked")=="checked")
                        packets[point]=FieldPacket(**components)
                except Exception as exc:error=f'{type(exc).__name__}: {exc}'
            return _finish_current_step(self, packets, error, samples, field_packets=True, return_frame=return_frame)
        except BaseException as exc:
            _coupled_failure(self, exc)
            raise

    def _history_frame(self, next_step, samples, per_step):
        return {'field_time': next_step * self.response.dt,
                'current_time': (next_step + self.timing['current_offset']) * self.response.dt,
                'samples': samples}


class _BoxEnergyObserver:
    _names=('field_modified_old','field_modified_new','field_modified_change',
        'field_physical_old','field_physical_new','field_physical_change',
        'ld_work','external_current_work','out_x_lower','out_x_upper',
        'out_y_lower','out_y_upper','out_z_lower','out_z_upper',
        'outward_energy','modified_residual','physical_residual','constitutive_outward_energy','ohmic_work')

    def __init__(self,field,lower,upper):
        error=None;box=None
        try:
            box=np.asarray([lower,upper])
            if box.shape!=(2,3) or box.dtype.kind not in 'iu':
                raise InputError('integer lower/upper triples required')
            counts=np.asarray(field.calculation.geometry.grid.counts)
            if np.any(box[0]<0) or np.any(box[1]>=counts) or np.any(box[0]>box[1]):
                raise InputError('ordered inclusive box must lie inside the field grid')
            field.native._live()
            from .api import _bind_field_operations
            _bind_field_operations(field.lib,('sp_eh_box_energy_step',))
        except Exception as exc:error=str(exc)
        records=field.context.solver_comm.allgather((error,None if box is None else box.tolist()))
        if any(e for e,_ in records):raise InputError('energy observer setup: '+str(records))
        if any(b!=records[0][1] for _,b in records):raise InputError('energy boxes differ across field ranks')
        self.field=field;self.box=np.array(box,dtype=np.int32,order='C')
        self.box.setflags(write=False);self._warned=False

    def sample_step(self):
        """Read-only field-group scalar reduction; leader result, otherwise None.

        All field ranks must call in matching order with their live step guard.
        There is no I/O scope or application-wide communication in this query.
        """
        field=self.field
        field.native._live()
        guard=getattr(field,'_step_guard',None)
        if guard is None or not guard.active:
            raise InputError('energy observation requires an unconsumed accepted-step backup')
        values=np.zeros(19)
        code=field.lib.sp_eh_box_energy_step(self.box,values.ctypes.data)
        if code==14:raise InputError('energy observation requires a fresh accepted-attempt backup')
        if not field.context.is_leader:return None
        if code:
            reason={1:'box/profile unsupported: exclude source, PML and outer boundary; positive background permittivity and permeability with nonnegative conductivity required',
                    4:'nonfinite energy observation; no physical state was modified'}.get(code,'energy observation status '+str(code))
            if not self._warned:
                import warnings
                warnings.warn(reason+'; calculation remains available',RuntimeWarning,stacklevel=2)
                self._warned=True
            return dict(available=False,reason=reason)
        values.setflags(write=False)
        return dict(available=True,step=field.step_index,units='hartree',
                    lower=self.box[0].tolist(),upper=self.box[1].tolist(),
                    **{name:float(value) for name,value in zip(self._names,values)})


def _initial_current_digest(rows):
    """Hash validated finite triples in plan order, folding signed zero for equality."""
    digest = hashlib.sha256()
    for start in range(0, len(rows), 4096):
        block = np.array(rows[start:start + 4096], dtype='<f8', order='C', copy=True)
        block[block == 0] = 0.
        digest.update(block)
    return digest.digest()


def _field_sampling_required(comm, observed, mode):
    """A callback on any field rank requires matching substeps on all ranks."""
    if mode != 'performance' or not hasattr(comm, 'Allreduce'):
        return any(comm.allgather(observed))
    if comm.size == 1:
        return observed
    # Default MPI SUM counts observers without a rank-sized Python list.
    flag = np.array([observed], dtype=np.int64)
    count = np.empty_like(flag)
    comm.Allreduce(flag, count)
    return bool(count[0])


def _sampling_window(comm, pairs):
    """Union of field observers, with a fixed count even for unequal windows."""
    count = len(pairs)
    flags = np.array([before is not None or after is not None
                      for before, after in pairs], dtype=np.uint8)
    if comm.size == 1:
        return flags
    from mpi4py import MPI
    packet = np.zeros(34, dtype=np.uint8)
    # OR of a byte and its separately reduced complement detects any
    # disagreement (a differing bit is set in both results).
    packet[:2] = (count - 1, 255 ^ (count - 1))
    packed = np.packbits(flags)
    packet[2:2 + packed.size] = packed
    merged = np.empty_like(packet)
    comm.Allreduce(packet, merged, op=MPI.BOR)
    if merged[0] & merged[1]:
        raise ValueError('field sampling window lengths differ')
    return np.unpackbits(merged[2:], count=count)


def _subcycle_clock(dt, field_steps, policy):
    """Use the same field half-step origin for sampling and restart."""
    if policy not in ('hold-last-accepted', 'linear-extrapolation'):
        raise InputError('unknown subcycled current policy')
    field_dt = dt / field_steps
    return dict(field_dt=field_dt, electronic_dt=dt, field_steps_per_electronic_step=field_steps,
                electronic_time_origin_au=.5 * field_dt if policy == 'hold-last-accepted' else 0.,
                current_policy=policy)


class FieldSubcycledStepper(_OwnerHistory):
    """A-driven matter updates with several native E/H updates per matter step.

    Default: linear-extrapolation uses only two accepted charge currents at
    optical interval midpoints, and integrates
    the endpoint A with trapezoidal E sampling. Exchange once per matter step.
    initial_current optionally supplies a complete point-ID to physical-current
    mapping on every rank (for example response.initial_current after SETUP).
    It seeds the first field update; no previous current is invented. Omission
    keeps the zero-current initialization. This is fresh construction, not restore.
    No implicit solve or whole-cycle rollback is implied.
    All ranks call step in the same order; optional field-only callbacks bracket
    each actual field update and may be used for read-only energy observations.
    Callbacks must obey matching field-group collective order; generic local
    callback/OS/MPI failure recovery is outside this scheduler contract.

    sampling='dynamic' checks for observers each electronic step
    with step(), or once per predeclared performance step_window(). All ranks
    may instead agree at construction on 'electronic-endpoint' (no callbacks)
    or 'per-optical-step' (always sample, even on ranks without callbacks).
    Fixed sampling skips the observer vote. Violating the endpoint contract
    aborts the standard unprotected performance run before local advancement.
    """
    def __init__(self, response, field=None, *, field_steps,
                 current_policy='linear-extrapolation', initial_current=None, sampling='dynamic'):
        self.response=response;self.field=field;self.step_index=0
        context=response.context;error=None
        initial_rows = None
        try:
            points = context.plan.point_ids
            if context.group.role == 'material':
                initial_rows, initial_digest = self._material_initial_current(
                    points, initial_current, response._local_rows)
            else:
                initial_rows = self._initial_current_rows(points, initial_current)
                initial_digest = _initial_current_digest(initial_rows)
            if current_policy not in ('hold-last-accepted','linear-extrapolation'):
                raise InputError('unknown subcycled current policy')
            self.current_policy=current_policy
            if type(sampling) is not str or sampling not in ('dynamic', 'electronic-endpoint', 'per-optical-step'):
                raise InputError('unknown field sampling policy')
            self._sampling = sampling
            if isinstance(field_steps,(bool,np.bool_)) or not isinstance(field_steps,(int,np.integer)) or field_steps<1:
                raise InputError('field_steps must be a positive integer')
            if response.closed or response.failed or response.step_index!=0:
                raise InputError('field substeps require a fresh response')
            if getattr(response,'_field_contracts',None) is not None:
                raise InputError('field substeps currently require A-driven response states')
            self.field_steps=int(field_steps);self.field_dt=response.dt/self.field_steps
            if context.group.role=='field':
                if not isinstance(field,(NativeEHField, CoordinateEHField)) or field.context is not context:
                    raise InputError('matching native E/H field required')
                if field.closed or field.failed or field.step_index!=0 or field.point_ids!=context.plan.point_ids:
                    raise InputError('fresh matching field points required')
                if not np.isclose(field.dt,self.field_dt,rtol=32*np.finfo(float).eps,atol=0):
                    raise InputError('electronic dt must equal field_steps times field dt')
            elif field is not None:raise InputError('material ranks must not provide a field')
        except Exception as exc:error=str(exc)
        response.agree(error)
        descriptor = (
            self.field_steps, self.field_dt, response.dt, self.current_policy, self._sampling,
            len(points), initial_digest,
        )
        reference = context.leaders.bcast(descriptor, root=0) if context.is_leader else None
        reference = context.solver_comm.bcast(reference, root=0)
        error = 'field-step parameters differ across ranks' if descriptor != reference else None
        response.agree(error)
        # Policy metadata records the physical electronic origin.
        interface=TimeSpec(response.dt,(InputPort('j',lag=1,uses_t0=False),),(OutputPort('A'),))
        matter=_collect_timing(response);error=None
        try:
            if initial_current is not None and field is not None:
                from ._coupled_checkpoint import _validate_saved_currents
                _validate_saved_currents(response, None, initial_rows)
            for _, record in matter.items():
                spec=TimeSpec.from_dict(record)
                if len(spec.inputs)!=1 or spec.input('A') is None or spec.output('j') is None:
                    raise InputError('field substeps require endpoint A in and charge current j out')
                check_loop(interface,spec)
        except Exception as exc:error=str(exc)
        response.agree(error)
        self.timing={'scheme':('salmonpy.field-substeps-held-current/1' if current_policy=='hold-last-accepted' else 'salmonpy.field-substeps-linear-current/1'),
            **_subcycle_clock(response.dt, self.field_steps, current_policy),
            'interface':interface.to_dict(),'matter':matter}
        self._merge_response_admission = _setup_current_routing(self)
        self.J = initial_rows if self.current_rows is None else initial_rows[self.current_rows]
        del initial_rows
        self._previous_J=None
        self.field_current = None if field is None else self.J.copy()
        self._initial_E=None if field is None else self._sample(field.E)
        if current_policy=='linear-extrapolation':
            error=None
            if field is not None:
                try:
                    from ._material_handles import _HistoryMix
                    self._current_mix = _HistoryMix()
                    self._endpoint_mix = _HistoryMix()
                except Exception as exc:error=str(exc)
            response.agree(error)
        error=None
        if field is not None:
            try:
                field._manifest['time_coupling']=self._timing
                field._manifest['vector_potentials'] = {
                    'A_field_integral_over_c': {
                        'source': 'field.A and field.sample_fields()["A"]',
                        'integration': 'right-endpoint E sum',
                        'clock': '(field_step+0.5)*field_dt',
                    },
                    'A_electronic_over_c': {
                        'source': 'FieldSubcycledStepper.step() frame',
                        'integration': 'trapezoidal E' if current_policy == 'linear-extrapolation' else 'right-endpoint E sum',
                        'correction': 'A_field + field_dt*(E-E_initial)/2' if current_policy == 'linear-extrapolation' else 'none',
                        'clock_origin_au': self._timing['electronic_time_origin_au'],
                    },
                }
                field._manifest['electronic_clock_offset'] = .5 if current_policy == 'hold-last-accepted' else 0.
                field._manifest['electronic_local_time'] = 'electronic_step*electronic_dt'
                field._manifest['electronic_field_clock'] = 'electronic_step*electronic_dt + time_coupling.electronic_time_origin_au'
                field._write_manifest()
            except Exception as exc:error=str(exc)
        response.agree(error)

    @staticmethod
    def _initial_current_block(point_ids, current):
        if current is None:
            return np.zeros((len(point_ids), 3))
        rows = np.empty((len(point_ids), 3))
        for row, point in enumerate(point_ids):
            if point not in current:
                raise InputError('initial current must map every plan point exactly once')
            try:
                value = np.array(current[point], dtype=float, copy=True)
            except (TypeError, ValueError, OverflowError) as exc:
                raise InputError(f'initial current at point {point}: {exc}') from None
            if value.shape != (3,) or not np.isfinite(value).all():
                raise InputError(f'initial current at point {point} must be a finite 3-vector')
            rows[row] = value
        return rows

    @staticmethod
    def _check_initial_map(point_ids, current):
        from collections.abc import Mapping
        if current is not None and (not isinstance(current, Mapping) or len(current) != len(point_ids)):
            raise InputError('initial current must map every plan point exactly once')

    @classmethod
    def _initial_current_rows(cls, point_ids, current):
        """Copy a complete physical-current map in plan order, without evolution."""
        cls._check_initial_map(point_ids, current)
        return cls._initial_current_block(point_ids, current)

    @classmethod
    def _material_initial_current(cls, points, current, rows):
        """Validate all points once, retaining only sorted group rows."""
        cls._check_initial_map(points, current)
        local = np.empty((len(rows), 3))
        digest = hashlib.sha256()
        offset = 0
        for start in range(0, len(points), 4096):
            block = cls._initial_current_block(points[start:start + 4096], current)
            stop = int(np.searchsorted(rows, start + len(block)))
            local[offset:stop] = block[rows[offset:stop] - start]
            offset = stop
            block[block == 0] = 0.
            digest.update(block.astype('<f8', copy=False))
        return local, digest.digest()

    def step(self, *, before_field_step=None, after_field_step=None, return_frame=True):
        """Omitting the frame keeps callbacks, sampling and preceding current intact."""
        return self._step(before_field_step, after_field_step, None, return_frame)

    def iter_steps(self, count, *, before_field_step=None, after_field_step=None):
        """Stream a known run of identical callback pairs in bounded windows.

        All ranks pass the same count. End the run at checkpoint boundaries.
        """
        from itertools import repeat
        for start in range(0, count, 256):
            length = min(count - start, 256)
            yield from self.step_window(repeat((before_field_step, after_field_step), length))

    def run_until(self, stop, *, callbacks_at=None, on_frame=None, schedule=None, save=None):
        """Advance collectively to an absolute electronic step or a scheduled stop.

        callbacks_at(n) is a pure field-local planner returning (before, after)
        for accepted step n. It may be queried up to 256 steps ahead. on_frame
        consumes each detached field frame before the collective save decision.
        Without a consumer no frames are built. Pass a synchronized
        CheckpointSchedule and collective save(step) together to enable saving.
        """
        from .checkpointing import CheckpointSchedule, _check_schedule
        from itertools import repeat
        r = self.response
        comm = r.context._error_comm
        error = None
        policy = None
        if type(stop) is not int or stop < self.step_index:
            error = 'invalid absolute electronic stop'
        if self.field is not None and any(x is not None and not callable(x) for x in (callbacks_at, on_frame)):
            error = 'expected callable field planner and observer'
        if schedule is not None:
            if (not isinstance(schedule, CheckpointSchedule) or not callable(save)
                    or getattr(schedule.comm, 'size', 1) != comm.size):
                error = 'expected a collective checkpoint schedule and save(step)'
            else:
                try:
                    policy = schedule._window_policy(self.step_index, stop)
                except InputError as exc:
                    error = str(exc)
        elif save is not None:
            error = 'saving requires a checkpoint schedule'
        fast = (getattr(r, 'execution_mode', 'checked') == 'performance'
                and not getattr(r, '_protected_step', False))
        _check_schedule(comm, (self.step_index, stop, policy, fast), error)

        consume = self.field is not None and on_frame is not None
        timed = schedule is not None and (schedule.interval_seconds is not None
                                          or schedule.stop_after_seconds is not None)
        while self.step_index < stop:
            start = self.step_index
            end = min(start + 256, stop)
            if schedule is not None:
                end = schedule._window_end(end)
            pairs = ((callbacks_at(n) for n in range(start + 1, end + 1))
                     if self.field is not None and callbacks_at is not None
                     else repeat((None, None), end - start))
            if not fast:
                try:
                    pairs = tuple((b, a) for b, a in pairs)
                except Exception as exc:
                    error = f'field sampling plan: {exc}'
                r.agree(error)
            for frame in self.step_window(pairs, return_frame=consume, _synchronized=True):
                if consume:
                    try:
                        on_frame(frame)
                    except Exception as exc:
                        if fast:
                            r._abort_step(exc)
                        error = f'field observer: {exc}'
                if not fast:
                    r.agree(error)
                if schedule is not None and (timed or self.step_index == end):
                    if schedule._after_synchronized_step(self.step_index, save):
                        return self.step_index
        return self.step_index

    def step_window(self, callbacks, *, return_frame=True, _synchronized=False):
        """Yield one frame per (before, after) pair, using None for absent callbacks.

        Consume in lockstep on all ranks, with 1..256 pairs per window.
        Material ranks supply (None, None) pairs or call step() the same
        number of times. All field ranks must use matching window boundaries.
        Checked and protected steps retain their ordinary admission path.
        """
        from itertools import islice
        r = self.response
        fast = (getattr(r, 'execution_mode', 'checked') == 'performance'
                and not getattr(r, '_protected_step', False))
        decisions = None
        try:
            pairs = callbacks if _synchronized and not fast else tuple(
                (before, after) for before, after in islice(callbacks, 257))
            if not 1 <= len(pairs) <= 256:
                raise ValueError('sampling window requires 1..256 callback pairs')
            if (fast or _synchronized) and self.field is not None and self._sampling == 'dynamic':
                decisions = _sampling_window(r.context.solver_comm, pairs)
        except Exception as exc:
            if fast:
                r._abort_step(exc)
            raise
        advance = self._step
        for index, (before, after) in enumerate(pairs):
            yield advance(before, after, None if decisions is None else bool(decisions[index]), return_frame)

    def _step(self, before_field_step, after_field_step, planned, return_frame=True):
        r = self.response
        cxt = r.context
        error = None
        A = None
        per_step_sampling = False
        if r.closed or r.failed:
            error = 'field-substep response is not usable'
        elif r.step_index != self.step_index:
            error = 'electronic update counters differ'
        elif self.field is not None:
            if self.field.step_index != self.field_steps * self.step_index:
                error = 'field update counter differs'
            elif self.field.step_index + self.field_steps > self.field.capacity:
                error = 'field capacity cannot cover this electronic update'
        mode = getattr(r, 'execution_mode', 'checked')
        observed = before_field_step is not None or after_field_step is not None
        if self._sampling == 'electronic-endpoint':
            if observed:
                error = error or 'electronic-endpoint sampling forbids field callbacks'
            if mode == 'performance' and self._merge_response_admission and not getattr(r, '_protected_step', False):
                if error:
                    r._abort_step(error)
            else:
                r.agree(error)
        elif mode == 'checked':
            r.agree(error)
        if self.field is not None and error is None:
            try:
                if self._sampling == 'dynamic':
                    per_step_sampling = (planned if planned is not None else
                                         _field_sampling_required(cxt.solver_comm, observed, mode))
                else:
                    per_step_sampling = self._sampling == 'per-optical-step'
                A = self._advance_field(per_step_sampling, before_field_step, after_field_step)
                if self.current_policy == 'linear-extrapolation':
                    A = self._electronic_endpoint(A)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
        try:
            payload = A if cxt.group.role == 'field' and (
                cxt.is_leader or getattr(r, '_direct_enabled', False)) else None
            return _finish_current_step(self, payload, error, A, subcycled=True,
                                        per_step=per_step_sampling, return_frame=return_frame)
        except BaseException as exc:
            _coupled_failure(self, exc)
            raise

    @property
    def field_current(self):
        """Detach on observation so retained callback values survive scratch reuse."""
        if self._borrowed_current:
            self._field_current = self._field_current.copy()
            self._borrowed_current = False
        return self._field_current

    @field_current.setter
    def field_current(self, current):
        self._field_current = current
        self._borrowed_current = False

    def _advance_field(self, sample_each, before, after):
        field = self.field
        if not sample_each:
            self._set_current(self.field_steps - 1)
            return field.advance_substeps(self.J, self._previous_J, field_steps=self.field_steps,
                                          current_policy=self.current_policy)

        # For dense inputs gather the two owned slices once per electronic step.
        packed = self._pack_current()
        for substep in range(self.field_steps):
            current = self._set_current(substep, packed)
            if before is not None:
                before(field)
            A = field.advance_owned(current)
            if after is not None:
                after(field)
        return A

    def _electronic_endpoint(self, A):
        """Convert the right-endpoint field integral to trapezoidal electronic A."""
        rows = self.current_rows
        weight = 0.5 * self.field_dt
        checked = getattr(self.response, 'execution_mode', 'checked') == 'checked'
        if rows is None or hasattr(self.field, '_port_peers'):
            return self._endpoint_mix(A, self.field.E, self._initial_E, weight, checked)
        A[rows] = self._endpoint_mix(A[rows], self.field.E[rows], self._initial_E, weight, checked)
        return A

    def _history_frame(self, next_step, A, per_step):
        return {
            'field_step': self.field.step_index,
            'electronic_step': next_step,
            'field_time': self.field.step_index * self.field.dt,
            'electronic_local_time': next_step * self.response.dt,
            'electronic_field_clock': next_step * self.response.dt + self._timing['electronic_time_origin_au'],
            'point_sampling': 'per-optical-step' if per_step else 'electronic-endpoint',
            'A_electronic_over_c': self._sample(A),
            'A_field_integral_over_c': self._sample(self.field.A),
            'E_at_points': self._sample(self.field.E),
        }

    def _pack_current(self):
        if self.current_policy == 'linear-extrapolation' and self._previous_J is not None:
            rows = self.field.current_rows
            if rows is not None and self.current_rows is None:
                return self.J.copy(), self.J[rows], self._previous_J[rows]

    def _set_current(self, substep, packed=None):
        current = self._current_at_substep(substep, packed)
        self._field_current = current
        self._borrowed_current = current is not self.J
        return current

    def _current_at_substep(self, substep, packed=None):
        if self.current_policy != 'linear-extrapolation' or self._previous_J is None:
            return self.J
        checked = getattr(self.response, 'execution_mode', 'checked') == 'checked'
        weight = (substep + .5) / self.field_steps
        if self.field.current_rows is None or self.current_rows is not None:
            return self._current_mix(self.J, self.J, self._previous_J, weight, checked)
        current, now, prior = packed or self._pack_current()
        current[self.field.current_rows] = self._current_mix(now, now, prior, weight, checked)
        return current

    def _mix(self, base, newer, older, weight):
        # Checkpoint validation may retain this result beyond the next update.
        from ._material_handles import _HistoryMix
        return _HistoryMix()(base, newer, older, weight, getattr(self.response, 'execution_mode', 'checked') == 'checked')

    def export_history(self):
        """Detached local scheduler payload, not a field/electron checkpoint."""
        rows = None if self.field is None else getattr(self.field, 'current_rows', None)
        return {
            'schema': 'salmonpy.field-substeps-history/1',
            'step': self.step_index,
            'field_dt': self.field_dt,
            'electronic_dt': self.response.dt,
            'field_steps': self.field_steps,
            'current_policy': self.current_policy,
            'field_owner': self.field is not None,
            'current_rows': None if rows is None else rows.tolist(),
            'J_accepted': None if self.field is None else self.J.tolist(),
            'J_preceding': None if self.field is None or self._previous_J is None else self._previous_J.tolist(),
            'initial_E': None if self.field is None else self._initial_E.tolist(),
        }

    def _prepare_history(self, saved, *, response_step, field_step=None):
        fixed = self.export_history()
        for key in ('schema', 'field_dt', 'electronic_dt', 'field_steps',
                    'current_policy', 'field_owner', 'current_rows'):
            if saved.get(key) != fixed[key]:
                raise InputError('substep history differs: ' + key)
        n = saved['step']
        if type(n) is not int or n < 0 or response_step != n:
            raise InputError('restore response before its scheduler history')
        current = previous = initial = None
        if self.field is not None:
            if field_step != n * self.field_steps:
                raise InputError('restore field before scheduler history')
            current = np.array(saved['J_accepted'], dtype=float, copy=True)
            initial = np.array(saved['initial_E'], dtype=float, copy=True)
            previous = (None if saved['J_preceding'] is None
                        else np.array(saved['J_preceding'], dtype=float, copy=True))
            if self.current_rows is not None:
                def local(value):
                    if value is None:
                        return None
                    if value.shape == (len(self.response.context.plan.point_ids), 3):
                        return value[self.current_rows]
                    if not len(self.current_rows) and value.shape == (0,):
                        return value.reshape(0, 3)
                    return value
                current, initial, previous = map(local, (current, initial, previous))
            for value in (current, initial, previous):
                if value is not None and (value.shape != self.J.shape or not np.isfinite(value).all()):
                    raise InputError('invalid substep history vectors')
            if (n == 0) != (previous is None):
                raise InputError('missing or unexpected preceding current')
            from ._coupled_checkpoint import _validate_saved_currents
            _validate_saved_currents(self.response, self.current_rows, current, previous)
        return n, current, previous, initial

    def restore_history(self, saved):
        """Restore scheduler data after independently restoring physical states."""
        error = None
        try:
            n, current, previous, initial = self._prepare_history(
                saved, response_step=self.response.step_index,
                field_step=None if self.field is None else self.field.step_index)
        except Exception as exc:
            error = str(exc)
        self.response.agree(error)
        self.step_index = n
        if self.field is not None:
            self.J = current
            self._previous_J = previous
            self._initial_E = initial
            self.field_current = current.copy()

    def save_checkpoint(self, directory, *, comm, repartition=False):
        """Save accepted field, supported matter and scheduler history together.

        All ranks in the caller-owned communicator participate. Uses a new
        directory, the current MPI layout and direct backend payloads. No past
        propagation is reconstructed. Numerical step rollback is separate.
        Set repartition=True when a later job may change field MPI ownership.
        Supported electronic ownership changes depend on the backend profile;
        consult its guide rather than inferring them from field repartition.
        """
        from ._coupled_checkpoint import checkpoint, subcycled_signature
        signature = subcycled_signature(comm, self, saving=True)
        try:
            return checkpoint(comm, self, directory, signature, frames=None, repartition=repartition)
        except InputError:
            raise
        except ValueError as exc:
            raise InputError(str(exc)) from exc

    def restore_checkpoint(self, directory, *, comm, repartition=False):
        """Restore field/electrons/history from one completed direct bundle.

        Restore candidates are prepared before publication. No elapsed step is
        replayed. Keep the same model, capacity, policy and runtime. By default
        the MPI layout is fixed. repartition=True permits a different field
        decomposition and outer rank placement from a repartition-enabled save;
        point identities and physical inputs stay fixed. Electronic ownership
        changes require the corresponding declared backend profile. Coordinate
        CP-field repartition is validated separately from electronic repartition.
        """
        from ._coupled_checkpoint import checkpoint, subcycled_signature
        signature = subcycled_signature(comm, self, saving=False, local_repartition=repartition is True)
        try:
            return checkpoint(comm, self, directory, signature, restore=True, protected=True, repartition=repartition)
        except InputError:
            raise
        except ValueError as exc:
            raise InputError(str(exc)) from exc

class MolecularFeedbackStepper:
    """Protected local molecular E/H feedback, with explicit backend callbacks.

    sources() returns fine-grid (polarization, magnetization). advance(E,H0,H1,n)
    advances exactly one electronic update. Targets are existing StepTargets and
    must cover physical states AND side effects. All owning field ranks call in
    the same order; no application-wide MPI is created or initialized here.
    """
    def __init__(self,field,transfer,*,sources,advance,targets=None,material_target=None,
                 step_index=0,max_iterations=8,mixing=1.,atol=1e-16,rtol=1e-5,checkpoint_backends=None,checkpoint_comm=None,
                 drive_metadata=None):
        from .near_field import MolecularFieldTransfer
        from .stepping import StepTarget
        from .field_input import _real
        from .sbe import _integer
        self._step_comm=field.context.solver_comm if isinstance(field,NativeEHField) else checkpoint_comm
        def configure():
            nonlocal targets
            methods=('set_reference','predict','refine','begin','source_current','observe_optical_step','interval','work_gap')
            if any(not callable(getattr(transfer,name,None)) for name in methods):
                raise InputError('transfer must implement the documented molecular coupling methods')
            if any(not hasattr(transfer,name) for name in ('shape','dt','optical_steps','magnetic','field_indices','reference')):
                raise InputError('transfer geometry and timestep metadata required')
            if transfer.field_indices is None:raise InputError('construct the transfer with from_field to bind source indices')
            # The transfer returns a collocated (z,y,x,xyz) field in atomic units.
            # Metadata admission belongs to this existing setup phase, not updates.
            from .timing import PORT_METADATA
            quantities = ('E', 'H') if transfer.magnetic else ('E',)
            canonical = {
                quantity: OutputPort(quantity, axes=('z', 'y', 'x', 'xyz'),
                                     spatial_sampling='electronic-grid')
                for quantity in quantities
            }
            if drive_metadata is not None:
                if not isinstance(drive_metadata, dict) or set(drive_metadata) != set(quantities):
                    raise InputError('drive_metadata must declare the selected E/H fields')
                for quantity, metadata in drive_metadata.items():
                    if not isinstance(metadata, dict) or set(metadata) != set(PORT_METADATA):
                        raise InputError('drive_metadata requires unit, axes, convention, gauge, spatial_sampling')
                    check_port_metadata(canonical[quantity], InputPort(quantity, **metadata),
                                        label='molecular grid drive')
            from .config import _freeze
            self.drive_metadata = _freeze({
                quantity: {name: getattr(port, name) for name in PORT_METADATA}
                for quantity, port in canonical.items()
            })

            if not callable(sources) or not callable(advance):raise InputError('source and advance callbacks required')
            self.field=field;self.transfer=transfer;self.sources=sources;self.advance=advance
            self.step_index=_integer(step_index,'electronic step index',0,2**31-2)
            self.max_iterations=_integer(max_iterations,'maximum coupling iterations',1,2**31-1)
            self.mixing=float(_real(mixing,(),'mixing'));self.atol=float(_real(atol,(),'absolute tolerance'))
            self.rtol=float(_real(rtol,(),'relative tolerance'))
            if not 0<self.mixing<=1 or min(self.atol,self.rtol)<0:raise InputError('invalid endpoint mixing/tolerance')
            dt=getattr(getattr(field,'calculation',None),'dt',getattr(field,'dt',None))
            if dt is not None and not np.isclose(float(dt),transfer.dt/transfer.optical_steps,rtol=1e-12,atol=0.):
                raise InputError('field dt must equal electronic dt / optical_steps')
            if targets is None:
                if not isinstance(field,NativeEHField) or not isinstance(material_target,StepTarget):
                    raise InputError('supply complete StepTargets for custom field/material owners')
                from .native_steps import _NativeBackup
                backup=_NativeBackup(field,field.context.solver_comm,'sp_eh_step_transaction',field.directory,
                                     ('A','E','step_index','failed','closed'))
                targets=(StepTarget('molecular-field',field,backup.capture,backup.rollback,backup.release),material_target)
            self.targets=tuple(targets)
            if not self.targets or any(not isinstance(t,StepTarget) for t in self.targets):raise InputError('StepTargets required')
            if len({id(t.owner) for t in self.targets})!=len(self.targets):raise InputError('one target per owned state required')
        self._phase(configure)
        self._p,self._m=self._phase(self._read)
        self._previous_p=self._p;self._previous_m=self._m;self._injected_p=self._p;self._injected_m=self._m
        self._phase(lambda:transfer.set_reference(self._p) if transfer.reference is None else None)
        self.failed=False;self._lock=threading.RLock();self._busy=False;self._checkpoint_ready=True
        self._field_origin_step=int(getattr(field,'step_index',0))-self.step_index*transfer.optical_steps
        self._checkpoint_comm=field.context.solver_comm if isinstance(field,NativeEHField) else checkpoint_comm
        self.checkpoint_backends={'field':_MolecularFieldDisk(field)} if isinstance(field,NativeEHField) else {}
        if checkpoint_backends is not None:self.checkpoint_backends.update(checkpoint_backends)

    def _phase(self,operation,*,shared=False):
        """Agree on local failures before any later field/material collective."""
        comm=self._step_comm
        if comm is None or comm.size==1:return operation()
        value=None;error=None
        try:value=operation()
        except Exception as exc:error=type(exc).__name__+': '+str(exc)
        errors=comm.allgather(error)
        if any(e is not None for e in errors):raise RuntimeFailure('molecular field-group operation failed: '+str(errors))
        if shared:value=comm.bcast(value if comm.rank==0 else None,root=0)
        return _molecular_readonly(value)

    @property
    def polarization(self):return self._p
    @property
    def magnetization(self):return self._m
    @property
    def injected_polarization(self):return self._injected_p
    @property
    def injected_magnetization(self):return self._injected_m

    def _read(self):
        from .field_input import _real
        P,M=self.sources()
        P=_real(P,self.transfer.shape,'molecular polarization')
        M=np.zeros(self.transfer.shape) if not self.transfer.magnetic else _real(M,self.transfer.shape,'molecular magnetization')
        M.setflags(write=False);return P,M

    @classmethod
    def from_isolated(cls,field,state,transfer,**options):
        """Use a prepared IsolatedTDDFTState without GS preparation or execution."""
        options.setdefault('checkpoint_backends',{'molecule':_MolecularStateDisk(state)})
        return cls._from_molecular(field,state,transfer,**options)

    @classmethod
    def _from_molecular(cls,field,state,transfer,*,owner=None,**options):
        from .near_field import GridFieldSeries
        from .stepping import StepTarget
        fine=transfer.fine_grid
        def read_sources():
            charge=state.charge_density()
            if charge.step_index!=state.step_index:raise InputError('molecular density step differs')
            P=fine.charge_polarization(charge.positions,charge.charge_density,volume_elements=charge.volume_elements)
            M=None
            if transfer.magnetic:
                response=state.orbital_magnetic_response()
                if (response.step_index!=state.step_index or not np.array_equal(response.origin,fine.origin)
                    or not np.array_equal(response.spacing,fine.spacing)):
                    raise InputError('molecular magnetization step/grid differs from transfer')
                M=response.magnetization
            return P,M
        def sources():return read_sources() if owner is None else owner.call(read_sources)
        def advance(E,H0,H1,n):
            if owner is not None:return owner.call(lambda:drive(E,H0,H1,n))
            return drive(E,H0,H1,n)
        def drive(E,H0,H1,n):
            window=GridFieldSeries._from_pair(fine,E,E,H0,H1,dt=transfer.dt,time_origin=n*transfer.dt,
                checked=getattr(state,'execution_mode','checked')=='checked')
            return state.step_grid_field(window,step_index=n)
        target=(StepTarget('molecule',state,state.savepoint,state.restore_savepoint,state.release_savepoint)
                if owner is None else StepTarget('molecule',owner,owner.capture,owner.rollback,owner.release))
        step=state.step_index if owner is None else owner.call(lambda:state.step_index)
        return cls(field,transfer,sources=sources,advance=advance,material_target=target,step_index=step,**options)

    @classmethod
    def from_mpi(cls,field,state,transfer,*,restore_factory=None,**options):
        """Connect a prepared molecular MPI controller; never launch solver ranks.

        restore_factory() must return a fresh controller on an independently
        assigned molecular group. It is consumed by each staged disk restore.
        Without a factory, stepping and saving work, but bundled restore rejects.
        All field ranks call this method and subsequent operations in order.
        Only field rank zero passes state and restore_factory; peers pass None.
        """
        from .isolated_tddft import MolecularMPIController
        if isinstance(field,NativeEHField) and field.context.solver_comm.size>1:
            comm=field.context.solver_comm;error=None
            if comm.rank==0 and not isinstance(state,MolecularMPIController):error='field leader needs MolecularMPIController'
            if comm.rank!=0 and (state is not None or restore_factory is not None):
                error='only field leader owns the molecular controller and restore_factory; pass None on other field ranks'
            errors=comm.allgather(error)
            if any(e is not None for e in errors):raise InputError(str(errors))
            owner=_MolecularFieldOwner(state,comm)
            options.setdefault('checkpoint_backends',{'molecule':_MolecularFieldOwnerDisk(owner,restore_factory)})
            return cls._from_molecular(field,state,transfer,owner=owner,**options)
        if not isinstance(state,MolecularMPIController):raise InputError('MolecularMPIController required')
        options.setdefault('checkpoint_backends',{'molecule':_MolecularMPIStateDisk(state,restore_factory)})
        return cls._from_molecular(field,state,transfer,**options)

    def _checkpoint_agree(self,error):
        comm=self._checkpoint_comm
        errors=[error] if comm is None else comm.allgather(error)
        if any(e is not None for e in errors):raise InputError('molecular checkpoint: '+str(errors))

    def _checkpoint_identity(self):
        from .config import _copy_json
        def admission():
            if self.failed or self._busy:raise InputError('usable accepted coupling boundary required')
            if set(self.checkpoint_backends)!={'field','molecule'}:
                raise InputError('direct field and molecule checkpoint backends required')
            for backend in self.checkpoint_backends.values():
                if not all(callable(getattr(backend,name,None)) for name in ('save','stage')):
                    raise InputError('checkpoint backends need save(folder) and stage(folder)')
            return self.transfer.checkpoint_settings()
        settings=self._phase(admission)
        identities={key:self._phase(lambda:backend.identity)
                    for key,backend in self.checkpoint_backends.items()}
        return _copy_json(dict(transfer=settings,backends=identities,
            max_iterations=self.max_iterations,mixing=self.mixing,atol=self.atol,rtol=self.rtol))

    def save_checkpoint(self,directory,*,history=None):
        """Collectively save accepted field, molecule and injected-source history.

        Creates a new bundle; no SCF or past propagation is performed. Custom
        backends own their payload format and must complete group collectives.
        """
        import tempfile,shutil
        with self._lock:
            comm=self._checkpoint_comm;rank=0 if comm is None else comm.rank
            size=1 if comm is None else comm.size
            destination=Path(directory).expanduser().absolute();error=None;contract=None
            try:
                contract=self._checkpoint_identity()
                def accepted_boundary():
                    if not self._checkpoint_ready:
                        raise InputError('accept a successful step before checkpointing after a rejected trial')
                self._phase(accepted_boundary)
                if self.checkpoint_backends['molecule'].step_index!=self.step_index:raise InputError('molecular step differs')
                optical=self.checkpoint_backends['field'].step_index
                if optical!=self._field_origin_step+self.step_index*self.transfer.optical_steps:raise InputError('optical step differs')
                if history is not None and (not isinstance(history,list) or len(history)!=self.step_index):
                    raise InputError('history requires one record per accepted electronic step')
                json.dumps(history,allow_nan=False)
            except Exception as exc:error=str(exc)
            self._checkpoint_agree(error)
            paths=[str(destination)] if comm is None else comm.allgather(str(destination))
            if len(set(paths))!=1:raise InputError('shared checkpoint path required')
            message=None
            if rank==0:
                try:
                    if destination.exists() or destination.is_symlink():raise InputError('checkpoint destination exists')
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    message=(None,tempfile.mkdtemp(prefix='.molecular-direct-',dir=destination.parent))
                except Exception as exc:message=(str(exc),None)
            error,tmp=message if comm is None else comm.bcast(message,root=0)
            if error is not None:raise InputError(error)
            root=Path(tmp);local=root/('rank-'+str(rank));error=None
            try:
                try:
                    local.mkdir();(local/'field').mkdir();(local/'molecule').mkdir()
                except Exception as exc:error=str(exc)
                self._checkpoint_agree(error)
                for key in ('field','molecule'):
                    error=None
                    try:self.checkpoint_backends[key].save(local/key)
                    except Exception as exc:error=str(exc)
                    self._checkpoint_agree(error)
                error=None
                try:
                    np.savez(local/'ledger.npz',p=self._p,m=self._m,previous_p=self._previous_p,previous_m=self._previous_m,
                        injected_p=self._injected_p,injected_m=self._injected_m,reference=self.transfer.reference)
                    self.transfer.save_checkpoint(local/'transfer.bin')
                    files={}
                    for p in local.rglob('*'):
                        if p.is_symlink():raise InputError('regular backend checkpoint payloads required')
                        if p.is_file():files[p.relative_to(root).as_posix()]=_hash(p)
                    row=dict(identity=contract,step=self.step_index,optical_step=optical,field_origin=self._field_origin_step,
                        files=files)
                except Exception as exc:error=str(exc)
                self._checkpoint_agree(error)
                rows=[row] if comm is None else comm.allgather(row)
                error=None
                if rank==0:
                    try:
                        if len({(r['step'],r['optical_step'],r['field_origin']) for r in rows})!=1:
                            raise InputError('accepted clocks differ across ranks')
                        (root/'complete.json').write_text(json.dumps(dict(schema='salmonpy.molecular-em-direct/1',
                            rows=rows,history=history),allow_nan=False,indent=2)+'\n', encoding='utf-8')
                        root.rename(destination)
                    except Exception as exc:error=str(exc)
                self._checkpoint_agree(error)
            except BaseException:
                if rank==0:shutil.rmtree(root,ignore_errors=True)
                raise

    def restore_checkpoint(self,directory):
        """Stage independent candidates, then publish without replay; return history.

        Built-in field and molecular MPI states may change supported spatial or
        orbital partitions; native readers redistribute their payloads.
        Custom backend identity is exact unless checkpoint_compatible(saved)
        explicitly admits it. The backend's stage() owns any redistribution.
        """
        from .checkpointing import AtomicRestoreError
        from .field_input import _real
        from .sbe import _integer
        import warnings
        with self._lock:
            comm=self._checkpoint_comm;rank=0 if comm is None else comm.rank
            size=1 if comm is None else comm.size
            root=Path(directory).expanduser().absolute();error=None;contract=None
            try:contract=self._checkpoint_identity()
            except Exception as exc:error=str(exc)
            self._checkpoint_agree(error)
            paths=[str(root)] if comm is None else comm.allgather(str(root))
            if len(set(paths))!=1:raise InputError('shared checkpoint path required')
            error=None
            try:
                if root.is_symlink() or (root/'complete.json').is_symlink():raise InputError('regular checkpoint directory required')
                record=json.loads((root/'complete.json').read_text(encoding='utf-8'))
                if record['schema']!='salmonpy.molecular-em-direct/1' or not record['rows']:
                    raise InputError('checkpoint format differs')
                first=record['rows'][0]
                saved_field=first['identity']['backends']['field']
                current_field=contract['backends']['field']
                field_changed=(len(record['rows'])!=size or
                    (isinstance(saved_field,dict) and isinstance(current_field,dict) and
                     saved_field.get('decomposition')!=current_field.get('decomposition')))
                if field_changed:
                    if not callable(getattr(self.checkpoint_backends['field'],'stage_partitions',None)):
                        raise InputError('field backend does not support partition changes')
                    if any(r['identity']!=first['identity'] for r in record['rows']):
                        raise InputError('saved rank identities differ')
                row=first if field_changed else record['rows'][rank]
                saved_identity=row['identity']
                if (not isinstance(saved_identity,dict) or set(saved_identity)!=set(contract) or
                    any(saved_identity[key]!=contract[key] for key in contract if key!='backends') or
                    not isinstance(saved_identity['backends'],dict) or
                    set(saved_identity['backends'])!=set(contract['backends'])):
                    raise InputError('checkpoint geometry, transfer or iteration settings differ')
                n=_integer(row['step'],'saved electronic step',0,2**31-2)
                q=_integer(row['optical_step'],'saved optical step',0,2**31-2)
                origin=row['field_origin']
                if type(origin) is not int or q!=origin+n*self.transfer.optical_steps:
                    raise InputError('saved optical/electronic steps differ')
                if any((r['step'],r['optical_step'],r['field_origin'])!=(n,q,origin) for r in record['rows']):
                    raise InputError('saved rank clocks differ')
                if record['history'] is not None and (not isinstance(record['history'],list) or len(record['history'])!=n):
                    raise InputError('saved history length differs')
                def read_row(source_rank,*,verify=True):
                    source_row=record['rows'][source_rank]
                    prefix='rank-'+str(source_rank);files=source_row['files'];local=root/prefix
                    if not isinstance(files,dict) or not {prefix+'/ledger.npz',prefix+'/transfer.bin'}<=set(files):
                        raise InputError('missing coupling state')
                    if verify:
                        for name,sha in files.items():
                            path=Path(name)
                            if path.is_absolute() or '..' in path.parts or path.parts[0]!=prefix or path.as_posix()!=name or '\\' in name:
                                raise InputError('unsafe checkpoint payload name')
                            if any((root/Path(*path.parts[:i])).is_symlink() for i in range(1,len(path.parts)+1)):
                                raise InputError('checkpoint payload symlinks unsupported')
                            if not (root/name).is_file() or _hash(root/name)!=sha:raise InputError('checkpoint checksum differs: '+name)
                        if set(files)!={p.relative_to(root).as_posix() for p in local.rglob('*') if p.is_file()}:
                            raise InputError('checkpoint inventory differs')
                    with np.load(local/'ledger.npz',allow_pickle=False) as arrays:
                        names={'p','m','previous_p','previous_m','injected_p','injected_m','reference'}
                        if set(arrays.files)!=names:raise InputError('coupling ledger inventory differs')
                        ledger={k:_real(arrays[k],self.transfer.shape,'saved '+k) for k in names}
                    return local,ledger
                if field_changed:
                    local,ledger=read_row(0,verify=False)
                    reference=first['files']['rank-0/transfer.bin']
                    for source_rank in range(rank,len(record['rows']),size):
                        _,other=read_row(source_rank)
                        if (record['rows'][source_rank]['files']['rank-'+str(source_rank)+'/transfer.bin']!=reference or
                            any(not np.array_equal(ledger[key],other[key]) for key in ledger)):
                            raise InputError('replicated molecular transfer state differs across saved field ranks')
                else:
                    local,ledger=read_row(rank)
            except Exception as exc:error=str(exc)
            self._checkpoint_agree(error)
            # All field ranks finish local admission before a backend checker may
            # communicate. Custom backends remain exact-identity by default.
            for key,backend in self.checkpoint_backends.items():
                def check_backend():
                    saved=saved_identity['backends'][key]
                    checker=getattr(backend,'checkpoint_compatible',None)
                    compatible=checker(saved) if callable(checker) else saved==contract['backends'][key]
                    if compatible is not True:
                        raise InputError('checkpoint '+key+' model, runtime or MPI settings differ')
                self._phase(check_backend)
            candidates=[];transfer=None
            try:
                for key,expected in (('field',q),('molecule',n)):
                    error=None;candidate=None
                    try:
                        if key=='field' and field_changed:
                            candidate=self.checkpoint_backends[key].stage_partitions(
                                tuple(root/('rank-'+str(i))/'field' for i in range(len(record['rows']))))
                        else:
                            candidate=self.checkpoint_backends[key].stage(local/key)
                        candidates.append(candidate)
                        if not all(callable(getattr(candidate,n,None)) for n in ('commit','discard')):
                            raise InputError('checkpoint candidate needs commit() and discard()')
                        if type(candidate.step_index) is not int or candidate.step_index!=expected:
                            raise InputError('staged '+key+' step differs')
                    except Exception as exc:error=str(exc)
                    self._checkpoint_agree(error)
                error=None
                try:transfer=self.transfer.stage_checkpoint(local/'transfer.bin',reference=ledger['reference'])
                except Exception as exc:error=str(exc)
                self._checkpoint_agree(error)
                for candidate in candidates:
                    error=None
                    try:
                        if callable(getattr(candidate,'prepare_publish',None)):candidate.prepare_publish()
                    except Exception as exc:error=str(exc)
                    self._checkpoint_agree(error)
            except BaseException as exc:
                cleanup=[]
                for candidate in reversed(candidates):
                    try:candidate.discard()
                    except Exception as failure:cleanup.append(str(failure))
                if transfer is not None:
                    try:transfer.close()
                    except Exception as failure:cleanup.append(str(failure))
                failures=[cleanup] if comm is None else comm.allgather(cleanup)
                if any(failures):
                    self.failed=True;raise RuntimeFailure('checkpoint candidate cleanup failed: '+str(failures)) from exc
                raise AtomicRestoreError('molecular checkpoint candidates rejected: '+str(exc)) from exc
            error=None
            try:
                for candidate in candidates:candidate.commit()
                self.transfer.adopt_checkpoint(transfer)
                for key in ('p','m','previous_p','previous_m','injected_p','injected_m'):setattr(self,'_'+key,ledger[key])
                self.step_index=n;self._field_origin_step=origin;self._checkpoint_ready=True
            except Exception as exc:error=str(exc)
            errors=[error] if comm is None else comm.allgather(error)
            if any(e is not None for e in errors):
                self.failed=True;raise RuntimeFailure('prepared checkpoint publication failed; preservation not guaranteed: '+str(errors))
            for candidate in candidates:
                try:
                    if callable(getattr(candidate,'finish',None)):candidate.finish()
                except Exception as exc:warnings.warn('retired checkpoint resource cleanup failed: '+str(exc),RuntimeWarning)
            return record['history']

    def _capture(self):
        tokens=[]
        try:
            for target in self.targets:tokens.append(target.capture())
        except BaseException as error:
            cleanup=[]
            for target,token in zip(self.targets,(*tokens,None)):
                if target.release is not None:
                    try:target.release(token)
                    except Exception as exc:cleanup.append(str(exc))
            from .stepping import StepRecoveryError
            if cleanup:self.failed=True
            raise StepRecoveryError('capture',(str(error),),original_preserved=not cleanup,cleanup_errors=cleanup) from error
        return tokens

    def _release(self,tokens):
        errors=[]
        for target,token in zip(self.targets,tokens):
            if target.release is not None:
                try:target.release(token)
                except Exception as exc:errors.append(str(exc))
        if errors:
            from .stepping import StepRecoveryError
            self.failed=True
            raise StepRecoveryError('release',errors,original_preserved=False,cleanup_errors=errors)

    def _restore(self,tokens,error=None):
        failures=[]
        for target,token in reversed(tuple(zip(self.targets,tokens))):
            try:target.rollback(token)
            except Exception as exc:failures.append(str(exc))
        try:self._release(tokens)
        except Exception as exc:failures.append(str(exc))
        if failures:
            from .stepping import StepRecoveryError
            self.failed=True
            raise StepRecoveryError('rollback',(str(error),),original_preserved=False,rollback_errors=failures) from error

    def step(self,*,after_trial=None):
        """Advance one accepted interval; checkpoints are only allowed between calls."""
        with self._lock:
            if self._busy:raise InputError('molecular coupling update already active')
            self._busy=True;self._checkpoint_ready=False
            try:
                result=self._step(after_trial=after_trial);self._checkpoint_ready=True;return result
            finally:self._busy=False

    def _step(self,*,after_trial=None):
        """Advance one electronic interval, restoring rejected candidates.

        A finite unconverged last candidate warns and remains available. An
        exception restores all declared targets and raises StepRecoveryError;
        retry is permitted only when original_preserved=True. after_trial is an
        optional read-only candidate callback; its side effects need own targets.
        """
        from .stepping import StepRecoveryError
        from types import MappingProxyType
        import warnings
        with self._lock:
            if self.failed:raise InputError('coupling requires shutdown after failed recovery')
            transfer=self.transfer;indices=transfer.field_indices
            guess,guess_m=self._phase(lambda:(transfer.predict(self._p,self._previous_p),
                transfer.predict(self._m,self._previous_m)),shared=True)
            tokens=self._capture();active=True
            start=int(getattr(self.field,'step_index',0));trials=[]
            try:
                for number in range(1,self.max_iterations+1):
                    if number>1:
                        active=False;self._restore(tokens);tokens=self._capture();active=True
                    def begin():
                        transfer.begin(self._injected_p,guess,self._injected_m,guess_m)
                        return transfer.source_current().reshape(-1,3)
                    current=self._phase(begin,shared=True)
                    for optical in range(1,transfer.optical_steps+1):
                        left=self.field.component_fields(indices)
                        self.field.advance_edges(indices,current)
                        right=self.field.component_fields(indices)
                        self._phase(lambda:transfer.observe_optical_step(optical,left,right))
                    def interval_at_endpoint():
                        if hasattr(self.field,'step_index') and self.field.step_index!=start+transfer.optical_steps:
                            raise InputError('field did not advance the expected number of optical steps')
                        return transfer.interval()
                    interval=self._phase(interval_at_endpoint)
                    observations=self.advance(interval.E,interval.H_left,interval.H_right,self.step_index+1)
                    P,M=self._phase(self._read)
                    def refine():
                        next_p,defect_p,ok_p=transfer.refine(self._p,guess,P,mixing=self.mixing,atol=self.atol,rtol=self.rtol)
                        next_m,defect_m,ok_m=transfer.refine(np.zeros(transfer.shape),guess_m,M,
                            mixing=self.mixing,atol=self.atol,rtol=self.rtol)
                        return next_p,defect_p,next_m,defect_m,ok_p and (not transfer.magnetic or ok_m),transfer.work_gap(self._p,P,self._m,M)
                    next_p,defect_p,next_m,defect_m,converged,gap=self._phase(refine,shared=True)
                    record=MappingProxyType(dict(step_index=self.step_index+1,trial=number,converged=converged,
                        polarization_defect=defect_p,magnetization_defect=defect_m,interval=interval,work_gap=gap,
                        observations=observations,optical_start_step=start,
                        optical_end_step=int(getattr(self.field,'step_index',start+transfer.optical_steps))))
                    trials.append(MappingProxyType(dict(trial=number,converged=converged,
                        polarization_defect=defect_p,magnetization_defect=defect_m,
                        work=interval.work,diagnostics=interval.diagnostics,work_gap=gap)))
                    self._phase(lambda:after_trial(record) if after_trial is not None else None)
                    if converged or number==self.max_iterations:
                        if not converged:warnings.warn('molecular coupling not converged; finite result retained with residuals',RuntimeWarning,stacklevel=2)
                        active=False;self._release(tokens)
                        self._previous_p=self._p;self._previous_m=self._m;self._p=P;self._m=M
                        self._injected_p=guess;self._injected_m=guess_m;self.step_index+=1
                        return MappingProxyType(dict(record,trials=tuple(trials)))
                    guess=next_p;guess_m=next_m
            except BaseException as error:
                if active:self._restore(tokens,error)
                if isinstance(error,StepRecoveryError):raise
                raise StepRecoveryError('candidate',(str(error),),original_preserved=True) from error

class _MolecularFieldDisk:
    """Backend-owned native field payload and closed-per-update output streams."""
    def __init__(self,field):self.field=field
    @property
    def step_index(self):return self.field.step_index
    @property
    def identity(self):
        f=self.field
        from .api import _bind_field_operations
        _bind_field_operations(f.lib,('sp_eh_checkpoint',))
        probe=getattr(f.lib,'sp_eh_checkpoint_protocol',None)
        if probe is None:raise InputError('runtime lacks staged direct field checkpoints')
        probe.argtypes=[];probe.restype=c.c_int
        if probe()!=1:raise InputError('unsupported direct field checkpoint protocol')
        if f.closed or f.failed or self._indices()!=(f.step_index,-1):
            raise InputError('usable accepted native field required')
        return dict(scheme=f.scheme,library=f._manifest['library_sha256'],
            input=f.calculation.input_text(),assets=f.calculation.input_assets(),
            points=f._grid_list(),decomposition=list(f.checkpoint_decomposition),
            spatial_checkpoint=self._spatial_protocol())
    def _spatial_protocol(self):
        probe=getattr(self.field.lib,'sp_eh_spatial_checkpoint_protocol',None)
        if probe is None:return 0
        probe.argtypes=[];probe.restype=c.c_int
        return int(probe())
    def checkpoint_compatible(self,saved):
        current=self.identity
        if saved==current:return True
        if not isinstance(saved,dict) or set(saved)!=set(current):return False
        layout=saved['decomposition']
        if not isinstance(layout,list) or len(layout)!=3 or any(type(v) is not int or v<1 for v in layout):return False
        return (current['spatial_checkpoint']==1 and saved['spatial_checkpoint']==1 and
            all(saved[key]==current[key] for key in current if key!='decomposition'))
    def _indices(self):
        from .api import _bind_field_operations
        _bind_field_operations(self.field.lib,('sp_eh_step_indices',))
        values=np.empty(2,dtype=np.int32)
        if self.field._call(self.field.lib.sp_eh_step_indices,values):raise RuntimeFailure('field step query failed')
        return tuple(map(int,values))
    def save(self,folder):
        from .api import _bind_field_operations
        _bind_field_operations(self.field.lib,('sp_eh_checkpoint',))
        if self._indices()!=(self.step_index,-1):raise InputError('finish the native field transaction before saving')
        if self.field._call(self.field.lib.sp_eh_checkpoint,os.fsencode(folder/'state.bin'),0):
            raise RuntimeFailure('field direct save failed')
        if self._spatial_protocol()==1:
            _bind_field_operations(self.field.lib,('sp_eh_spatial_checkpoint',))
            status=self.field._call(self.field.lib.sp_eh_spatial_checkpoint,os.fsencode(folder/'spatial.bin'),0)
            if status not in (0,15):raise RuntimeFailure('field spatial checkpoint save failed: '+str(status))
        (folder/'wrapper.json').write_text(json.dumps(dict(step=self.step_index,
            A=self.field.A.tolist(),E=self.field.E.tolist()),allow_nan=False)+'\n', encoding='utf-8')
        if self.field.context.is_leader:
            import shutil
            (folder/'streams').mkdir()
            for p in self.field.directory.glob('*.data'):shutil.copyfile(p,folder/'streams'/p.name)
    def stage_partitions(self,folders):
        return self._stage(folders[0],spatial_parts=folders)
    def stage(self,folder):
        return self._stage(folder)
    def _stage(self,folder,*,spatial_parts=None):
        from ._native_checkpoint import NativeRestoreCandidate
        from .dipole_source import _MolecularStreams
        from .field_input import _real
        import tempfile,shutil
        owner=self;comm=self.field.context.solver_comm;error=None;temporary=None
        symbol='sp_eh_checkpoint';payload=folder/'state.bin'
        try:
            if getattr(self.field,'_step_guard',None) is not None or getattr(self.field,'_restore_candidate',None) is not None:
                raise InputError('finish pending field operations before restoring')
            data=json.loads((folder/'wrapper.json').read_text(encoding='utf-8'))
            if spatial_parts is not None:
                if self._spatial_protocol()!=1:raise InputError('field runtime lacks spatial checkpoint candidates')
                parts=[p/'spatial.bin' for p in spatial_parts]
                if any(not p.is_file() for p in parts):
                    raise InputError('saved field has no spatial checkpoint; frequency-history observations require the same layout')
                temporary=Path(tempfile.mkdtemp(prefix='.field-spatial-',dir=self.field.directory))
                payload=temporary/'parts.txt'
                payload.write_text(str(len(parts))+'\n'+'\n'.join(str(p.absolute()) for p in parts)+'\n', encoding='utf-8')
                symbol='sp_eh_spatial_checkpoint'

            if type(data['step']) is not int or not 0<=data['step']<=self.field.capacity:
                raise InputError('saved field step exceeds capacity')
            def sample(name):
                values = data[name]
                if self.field.A.shape == (0, 3) and values == []:
                    values = np.empty((0, 3))
                return _real(values, self.field.A.shape, 'saved field '+name)
            A, E = sample('A'), sample('E')
        except Exception as exc:error=str(exc)
        try:_agree(comm,error)
        except BaseException:
            if temporary is not None:shutil.rmtree(temporary,ignore_errors=True)
            raise
        class Candidate:
            step_index=data['step']
            def __init__(self):
                self.native=NativeRestoreCandidate(owner.field,symbol,payload);self.streams=None
            def prepare_publish(self):
                if self.streams is not None:self.streams.publish()
            def commit(self):
                self.native.publish();owner.field.A=A;owner.field.E=E;owner.field.step_index=self.step_index
            def discard(self):
                self.native.discard()
                if self.streams is not None:self.streams.rollback();self.streams.close()
                if temporary is not None:shutil.rmtree(temporary,ignore_errors=True)
            def finish(self):
                if self.streams is not None:self.streams.close()
                if temporary is not None:shutil.rmtree(temporary,ignore_errors=True)
        error=None;c=None
        try:c=Candidate()
        except Exception as exc:error=str(exc)
        _agree(comm,error)
        try:
            c.native.stage()
            error=None
            try:
                if self._indices()[1]!=c.step_index:raise InputError('staged native field step differs')
                if self.field.context.is_leader:c.streams=_MolecularStreams(self.field,folder/'streams')
            except Exception as exc:error=str(exc)
            _agree(comm,error)
            return c
        except BaseException:
            c.discard();raise


class _MolecularStateDisk:
    def __init__(self,state):self.state=state
    @property
    def step_index(self):return self.state.step_index
    @property
    def identity(self):
        e=self.state._engine
        if not self.state.usable or e._savepoint is not None:
            raise InputError('usable molecular state without a live savepoint required')
        return dict(settings=e._snapshot_settings(),executable_sha256=e._executable.sha256)
    def save(self,folder):self.state.save_direct_checkpoint(folder/'state')
    def stage(self,folder):
        from .isolated_tddft import _EEngine
        e=self.state._engine;owner=self
        candidate=_EEngine(e._model,e.dt,e._position,execution_mode=e.execution_mode,
            native_near_field=e._worker_mode=='E3N',electric_potential=e._worker_mode=='E3Y',near_field=e._worker_mode=='E3M')
        try:
            candidate.restore_direct_checkpoint(folder/'state')
            stats=candidate.worker_statistics()
            if stats['updates']!=0:raise RuntimeFailure('molecular restore performed propagation')
        except BaseException:
            candidate.close();raise
        class Candidate:
            step_index=stats['step']
            retired=None
            def commit(self):self.retired=owner.state._engine;owner.state._engine=candidate
            def discard(self):candidate.close()
            def finish(self):self.retired.close()
        return Candidate()


class _MolecularMPIStateDisk:
    """Stage on caller-reserved ranks, then switch the stable controller owner."""
    def __init__(self,state,factory):self.state=state;self.factory=factory
    @property
    def step_index(self):return self.state.step_index
    @property
    def identity(self):
        c=self.state
        if not c.usable or c._savepoint is not None:
            raise InputError('usable molecular MPI state without a live savepoint required')
        return dict(settings=c._identity,dt=c.dt,capacity=c.capacity,decomposition=list(c.decomposition))
    def checkpoint_compatible(self,saved):
        """Allow only molecular decomposition to differ; Fortran moves the state."""
        current=self.identity
        if not isinstance(saved,dict) or set(saved)!=set(current):return False
        layout=saved['decomposition']
        if (not isinstance(layout,list) or len(layout)!=5 or layout[0]!=1 or
            any(type(value) is not int or value<1 for value in layout)):
            return False
        return all(saved[key]==current[key] for key in current if key!='decomposition')
    def save(self,folder):self.state.save_direct_checkpoint(folder/'state')
    def stage(self,folder):
        if not callable(self.factory):raise InputError('independent fresh molecular MPI restore_factory required')
        expected=self.identity;state=self.state;candidate=self.factory()
        # Reject aliases before cleanup: closing one would close the active group.
        if (candidate is state or
            (hasattr(candidate,'comm') and candidate.comm==state.comm and candidate.root==state.root) or
            (hasattr(candidate,'directory') and candidate.directory==state.directory)):
            raise InputError('independent molecular MPI group required')
        try:
            if type(candidate) is not type(state) or not candidate.usable or candidate.step_index!=0:
                raise InputError('fresh matching molecular MPI controller required')
            if _MolecularMPIStateDisk(candidate,None).identity!=expected:
                raise InputError('molecular MPI candidate model/runtime/layout differs')
            candidate.restore_direct_checkpoint(folder/'state')
            stats=candidate.worker_statistics()
            if stats['updates']!=0 or stats['step']!=candidate.step_index:
                raise RuntimeFailure('molecular MPI candidate performed propagation')
        except BaseException:
            if callable(getattr(candidate,'close',None)):candidate.close()
            raise
        class Candidate:
            step_index=candidate.step_index
            def commit(self):state.__dict__,candidate.__dict__=candidate.__dict__,state.__dict__
            def discard(self):candidate.close()
            def finish(self):candidate.close()
        return Candidate()


def _molecular_readonly(value):
    """Restore array immutability after MPI unpickling of molecular values."""
    from dataclasses import is_dataclass,fields
    if isinstance(value,np.ndarray):value.setflags(write=False)
    elif isinstance(value,dict):
        for child in value.values():_molecular_readonly(child)
    elif isinstance(value,(tuple,list)):
        for child in value:_molecular_readonly(child)
    elif is_dataclass(value):
        for field in fields(value):_molecular_readonly(getattr(value,field.name))
    return value


class _MolecularFieldOwner:
    """One controller on field rank zero; all field ranks call in the same order."""
    def __init__(self,state,comm):self.state=state;self.comm=comm
    def call(self,operation):
        message=None
        if self.comm.rank==0:
            try:message=(None,operation())
            except Exception as exc:message=(type(exc).__name__+': '+str(exc),None)
        error,value=self.comm.bcast(message,root=0)
        if error is not None:raise RuntimeFailure('molecular representative operation failed: '+error)
        return _molecular_readonly(value)
    def capture(self):
        token=None
        def capture():
            nonlocal token
            token=self.state.savepoint()
        self.call(capture)
        return token
    def rollback(self,token):self.call(lambda:self.state.restore_savepoint(token))
    def release(self,token):self.call(lambda:self.state.release_savepoint(token))


class _MolecularFieldOwnerDisk:
    """Keep one electronic payload/candidate on the field representative."""
    def __init__(self,owner,factory):
        self.owner=owner
        self.backend=_MolecularMPIStateDisk(owner.state,factory) if owner.comm.rank==0 else None
    @property
    def identity(self):return self.owner.call(lambda:self.backend.identity)
    @property
    def step_index(self):return self.owner.call(lambda:self.backend.step_index)
    def checkpoint_compatible(self,saved):
        # Always participate, including on a rank whose local identity already
        # matches. Compare the leader's admitted metadata with every local row.
        compatible,reference=self.owner.call(lambda:(self.backend.checkpoint_compatible(saved),saved))
        return compatible and reference==saved
    def save(self,folder):self.owner.call(lambda:self.backend.save(folder))
    def stage(self,folder):
        held=None;owner=self.owner
        def stage():
            nonlocal held
            held=self.backend.stage(folder)
            return held.step_index
        step=owner.call(stage)
        class Candidate:
            step_index=step
            def prepare_publish(self):
                owner.call(lambda:held.prepare_publish() if callable(getattr(held,'prepare_publish',None)) else None)
            def commit(self):
                if owner.comm.rank==0:held.commit()
            def discard(self):owner.call(lambda:held.discard())
            def finish(self):owner.call(lambda:held.finish() if callable(getattr(held,'finish',None)) else None)
        return Candidate()
