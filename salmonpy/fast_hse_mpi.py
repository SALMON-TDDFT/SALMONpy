"""HSE ACE on an explicitly supplied k, orbital or spatial MPI subgroup.

Build explicitly against the host MPI. One native lifetime on the main thread
per process on the single-state route; open_model provides shared same-model full/reduced-k state leases.
Input and shared work directories are caller-owned. No MPI import,
initialization, finalization, compilation or download occurs on module import.
"""
from .runtime import _hash
from ._hybrid_preflight import factor_mode as _symmetry_factor
import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
from types import SimpleNamespace

import numpy as np

from . import embedded_tddft as embedded
from .distributed import NativeParallelContext
from ._hse_allocation_record import AllocationRecord
from ._hse_quarantine import (_check_supervision, _quarantine, _supervision_required,
                              quarantined_resources, supervised_allocations)
from .errors import InputError, InputTypeError, RuntimeFailure
from .bands import _scalar
from .fast_hse import _Initial, _input_text, _positive, _vector, _hybrid_assets
from .material_response import _response_timing
from .tddft import _copy_bundle

__all__ = ['NativeFastHSEBackend', 'NativeFastHSEModel', 'NativeFastHSERegistry', 'AllocationRecord', 'quarantined_resources', 'supervised_allocations']
_used = False
_UNSPECIFIED = object()


def _agree(comm, error, *, runtime=False):
    errors = comm.allgather(error)
    if any(errors):
        raise (RuntimeFailure if runtime else InputError)(str(errors))



def _symmetry_preflight(path, setting):
    """Read-only checks of the retained fast-PR group, before native lifetime.

    This is NOT a cell/atom/grid/k-star/restart validator. Native checks remain.
    Match symmetry.f90 record/filter semantics and exx_symmetry.f90 group rules.
    """
    def fail(reason):
        raise InputError('sym.dat: '+reason)

    if not isinstance(setting,str) or re.fullmatch(r'[yn]{1,3}',setting) is None:
        fail('yn_symmetry must contain one to three lowercase y/n characters')
    try:
        lines = (path.decode('utf-8') if isinstance(path, bytes)
                 else Path(path).read_text(encoding='utf-8')).splitlines()
    except (OSError, UnicodeError) as exc:
        raise InputError('sym.dat: cannot read symmetry operations') from exc
    if not lines or len(lines) % 3:
        fail('require three records per operation')
    rows = []
    for line in lines:
        row = []
        # List-directed real literals, including Fortran D exponents/repeats.
        content = line.split('!',1)[0]
        if re.search(r',\s*,',content) or content.strip().startswith(',') or content.rstrip().endswith(','):
            fail('null values are not allowed')
        try:
            for token in content.replace(',',' ').split():
                count = 1
                if '*' in token:
                    repeat, token = token.split('*',1)
                    if re.fullmatch(r'[0-9]+',repeat) is None:
                        fail('invalid Fortran repeat count')
                    count = int(repeat)
                if count < 1 or count > 4-len(row):
                    fail('each record must contain exactly four real values')
                if re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eEdD][+-]?[0-9]+)?',token) is None:
                    fail('invalid Fortran real literal')
                value = float(token.replace('D','e').replace('d','e'))
                row.extend([value]*count)
        except (ValueError, OverflowError) as exc:
            raise InputError('sym.dat: invalid real literal') from exc
        if len(row) != 4 or not np.isfinite(row).all():
            fail('each record must contain four finite real values')
        rows.append(row)
    operations = np.asarray(rows,dtype=float).reshape(-1,3,4)
    identity = np.eye(3)
    # read_sw_symmetry initializes axes on when any y is present; each n
    # disables its own column using exact comparisons, before validation.
    disabled = [i for i,c in enumerate(setting) if c == 'n']
    retained = [op for op in operations if all(np.array_equal(op[:,i],identity[:,i]) for i in disabled)]
    if not retained:
        fail('no retained operations')
    ops = np.asarray(retained)
    rotation, translation = ops[:,:,:3],ops[:,:,3]
    tolerance = 1e-10
    for r in rotation:
        if np.max(abs(r-np.rint(r))) > tolerance or np.max(abs(r.T@r-identity)) > tolerance:
            fail('fast-PR rotations must be fractional signed permutations')
    if not any(np.max(abs(r-identity)) < tolerance and np.max(abs(t)) < tolerance
               for r,t in zip(rotation,translation)):
        fail('retained group has no identity')
    for a in range(len(ops)):
        delta = translation[a]-translation
        same_rotation = np.max(abs(rotation[a]-rotation),axis=(1,2)) < tolerance
        same_translation = np.max(abs(delta-np.rint(delta)),axis=1) < tolerance
        if np.count_nonzero(same_rotation & same_translation) != 1:
            fail('duplicate operation modulo lattice translations')
        for b in range(len(ops)):
            product = rotation[a]@rotation[b]
            shift = rotation[a]@translation[b]+translation[a]
            delta = shift-translation
            matched = (np.max(abs(rotation-product),axis=(1,2)) < tolerance) & (
                np.max(abs(delta-np.rint(delta)),axis=1) < tolerance)
            if np.count_nonzero(matched) != 1:
                fail('retained operations do not form a closed group')
    ops.setflags(write=False)
    return ops


def _configure(lib):
    from .api import _bind_state_operations
    _bind_state_operations(lib,'fast_hse',route='single')


def _require_cell_protocol(lib,groups,symmetry,operations=None):
    if not symmetry:return
    from ._hse_geometry import _numeric
    vectors=np.column_stack([_numeric(groups.get('system',''),'al_vec'+str(i),3) for i in range(1,4)])
    general=bool(np.any(vectors-np.diag(np.diag(vectors))))
    def require(name,message):
        query=getattr(lib,name,None)
        if query is None:raise InputError(message+'; rebuild explicitly with current sources')
        query.argtypes=[];query.restype=c.c_int
        if query()!=1:raise InputError('unsupported '+message+' protocol')
    if general:
        require('sp_fast_hse_general_cell_protocol','general-cell symmetry requires a corrected fast-PR core')
    if operations is not None:
        for operation in operations:
            rotation=operation[:,:3]
            if general:rotation=vectors@rotation@np.linalg.inv(vectors)
            if np.max(abs(rotation[:,2]-[0.,0.,1.]))>1e-10:
                require('sp_fast_hse_symmetry_field_protocol','arbitrary-field symmetry requires a corrected fast-PR core')
                break


def _history_info(lib):
    query=getattr(lib,'sp_fast_hse_history_info',None)
    if query is None:raise InputError('native history diagnostics unavailable')
    values=np.zeros(8,dtype=np.int32)
    query.argtypes=[np.ctypeslib.ndpointer(dtype=np.int32,shape=(8,),flags='C_CONTIGUOUS')]
    query.restype=c.c_int
    if query(values)!=0:raise RuntimeFailure('native history diagnostics failed')
    return values


def _require_history_protocol(lib,factor,propagator):
    if factor=='off' and propagator in ('hse_taylor4','hse_taylor4_full'):return
    query=getattr(lib,'sp_fast_hse_symmetry_history_protocol',None)
    if query is None:raise InputError('native core has no symmetry history protocol; rebuild explicitly with current sources')
    query.argtypes=[];query.restype=c.c_int
    if query()!=1:raise InputError('unsupported native symmetry history protocol')


def _verified_build_record(build_record):
    record = json.loads(Path(build_record).expanduser().resolve().read_text(encoding='utf-8'))
    if not isinstance(record, dict) or record.get('schema') != 'salmonpy.fast-hse-mpi/1' or record.get('status') != 'built-and-audited':
        raise InputError('audited fast-PR HSE host-MPI build record required')
    library = Path(record['library']).expanduser().resolve()
    sha256 = record.get('sha256')
    origin_sha256 = record.get('origin_sha256')
    for value in (sha256, origin_sha256):
        if not isinstance(value,str) or re.fullmatch('[0-9a-f]{64}',value) is None:
            raise InputError('native library and fast-PR origin hashes required')
    if not library.is_file() or _hash(library) != sha256:
        raise InputError('fast HSE MPI library checksum mismatch')
    return dict(record, library=str(library))


def _require_projector_protocol(lib):
    query = getattr(lib, 'sp_fast_hse_current_projector_protocol', None)
    if query is None:
        raise InputError('native symmetry requires the current projector protocol')
    query.argtypes = []
    query.restype = c.c_int
    if query() != 1:
        raise InputError('unsupported current projector protocol')


def _initializer(lib, allow_symmetry, group_size=1):
    if not allow_symmetry:
        return lib.sp_fast_hse_init
    query = getattr(lib, 'sp_fast_hse_symmetry_protocol', None)
    entry = getattr(lib, 'sp_fast_hse_init_symmetry', None)
    if query is None or entry is None:
        raise InputError('native build has no symmetry opt-in protocol; build explicitly with current sources')
    query.argtypes = []
    query.restype = c.c_int
    if query() != 1:
        raise InputError('unsupported native symmetry opt-in protocol')
    if group_size > 1:
        kquery = getattr(lib, 'sp_fast_hse_symmetry_kmpi_protocol', None)
        if kquery is None:
            raise InputError('native build has no symmetry k-MPI protocol')
        kquery.argtypes = []
        kquery.restype = c.c_int
        # Protocol 1 binaries admit at most two internal k ranks natively.
        if kquery() not in ((1, 2) if group_size == 2 else (2,)):
            raise InputError('unsupported native symmetry k-MPI protocol for this group size; rebuild with current sources')
    _require_projector_protocol(lib)
    entry.argtypes = lib.sp_fast_hse_init.argtypes
    entry.restype = c.c_int
    return entry


def _require_functional_protocol(lib, groups):
    from .bands import _scalar
    if _scalar(groups.get('functional', ''), 'xc', '') != 'pbe0':
        return
    query = getattr(lib, 'sp_fast_hse_pbe0_protocol', None)
    if query is None:
        raise InputError('PBE0 response requires a PBE0-capable calculation library')
    query.argtypes = []
    query.restype = c.c_int
    if query() != 1:
        raise InputError('unsupported PBE0 response protocol')


def _require_pbe0_parallel_protocol(lib, groups, layout):
    if _scalar(groups.get('functional', ''), 'xc', '') != 'pbe0':
        return
    if layout[1] == 1 and math.prod(layout[2:]) == 1:
        return
    query = getattr(lib, 'sp_fast_hse_pbe0_parallel_protocol', None)
    if query is None:
        raise InputError('PBE0 orbital/spatial MPI requires a matching parallel-capable calculation library')
    query.argtypes = []
    query.restype = c.c_int
    # Protocol 1 binaries admit at most two orbital and two spatial ranks natively.
    legacy = layout[1] <= 2 and math.prod(layout[2:]) <= 2
    if query() not in ((1, 2) if legacy else (2,)):
        raise InputError('unsupported PBE0 parallel protocol for this layout; rebuild with current sources')


def _orbital_profile(groups, propagator, layout, symmetry, *, check_serial=False, gamma_library=None):
    if layout[1] == 1 and not check_serial:
        return
    from ._hse_geometry import _numeric, _string
    functional = groups.get('functional', '')
    states = int(_numeric(groups.get('system', ''), 'nstate', integer=True)[0])
    for name in ('temperature', 'temperature_k'):
        temperature = float(_numeric(groups.get('system', ''), name, default=-1)[0])
        if not np.isfinite(temperature) or temperature >= 0:
            raise InputError('orbital HSE requires fixed occupations: temperature and temperature_k must be negative or omitted')
    mesh = _numeric(groups.get('kgrid', ''), 'num_kgrid', 3, integer=True, default=1)
    gamma = bool(np.all(mesh == 1))
    if gamma:
        system = groups.get('system', '')
        kgrid = groups.get('kgrid', '')
        calculation = groups.get('calculation', '')
        if (layout[0] != 1 or layout[1] < 2 or layout[2:] != (1, 1, 1)
                or _scalar(functional, 'xc', '') != 'hse06'
                or _scalar(functional, 'exx_factor_mode', 'off') != 'off'
                or _scalar(functional, 'exx_kpoint_backend', 'cpu') != 'cpu'
                or _scalar(functional, 'yn_hse_wannier', 'n') != 'n'
                or any(_scalar(calculation, name, 'n') != 'n' for name in
                       ('yn_md', 'yn_opt', 'yn_dc', 'yn_conventional_from_dcdft'))
                or int(_numeric(system, 'nelec', integer=True)[0]) != 2*states
                or np.any(_numeric(kgrid, 'dk_shift', 3) != 0)
                or np.any(_numeric(functional, 'hse_q_reduction', 3, True, default=1) != 1)
                or any(_numeric(functional, name)[0] != 0 for name in
                       ('exx_mlwf_radius', 'exx_mlwf_norm_fraction'))):
            raise InputError('Gamma orbital HSE requires unshifted full-k HSE06, paired occupations and factor off')
        query = getattr(gamma_library, 'sp_fast_hse_gamma_ace_protocol', None)
        if query is None:
            raise InputError('Gamma orbital HSE requires a matching Packed ACE runtime')
        query.argtypes = []
        query.restype = c.c_int
        if query() != 1:
            raise InputError('unsupported Gamma orbital HSE runtime protocol')
    if (symmetry or _scalar(functional, 'xc', '') not in ('hse06', 'pbe0')
            or _scalar(functional, 'exx_factor_mode', 'off') not in ('off', 'learned')
            or propagator != 'hse_taylor4' or np.any(mesh < 1)):
        raise InputError('orbital hybrid requires full-k HSE06/PBE0 dense ACE with factor mode off/learned and hse_taylor4')
    if (_scalar(functional, 'xc', '') == 'pbe0'
            and _scalar(functional, 'exx_factor_mode', 'off') == 'learned'
            and not _string(functional, 'pbe0_rsh_file', '')):
        raise InputError('learned PBE0 parallel ACE requires a matching RSH parameter file')
    vectors = np.column_stack([
        _numeric(groups.get('system', ''), 'al_vec'+str(i), 3) for i in range(1, 4)
    ])
    off_diagonal = vectors.copy()
    np.fill_diagonal(off_diagonal, 0.)
    if (not np.isfinite(vectors).all() or np.max(np.abs(off_diagonal)) > 1e-12
            or _scalar(functional, 'exx_local_backend', 'cpu') != 'cpu'
            or _scalar(functional, 'exx_pair_screening', 'off') != 'off'):
        raise InputError('orbital HSE requires an axis-aligned cell, CPU exchange and pair screening off')
    if states < layout[1]:
        raise InputError('orbital HSE requires at least one state per orbital rank')
    return gamma


def _require_orbital_protocol(lib, layout):
    if layout[1] == 1:
        return
    query = getattr(lib, 'sp_fast_hse_orbital_ace_protocol', None)
    if query is None:
        raise InputError('orbital HSE requires a matching explicitly built calculation library')
    query.argtypes = []
    query.restype = c.c_int
    if query() != 2:
        raise InputError('unsupported orbital HSE ACE protocol')


def _spatial_profile(groups, propagator, layout, symmetry):
    if math.prod(layout[2:]) == 1:
        return
    if layout[0] != 1 or symmetry:
        raise InputError('spatial HSE uses full-k spatial or orbital/spatial ownership without k or symmetry splitting')
    _orbital_profile(groups, propagator, layout, symmetry, check_serial=True)


def _require_spatial_protocol(lib, layout):
    if math.prod(layout[2:]) == 1:
        return
    query = getattr(lib, 'sp_fast_hse_spatial_ace_protocol', None)
    if query is None:
        raise InputError('spatial HSE requires a matching explicitly built calculation library')
    query.argtypes = []
    query.restype = c.c_int
    # Protocol 1 binaries admit two spatial ranks only, alone or with two orbital ranks.
    legacy = math.prod(layout[2:]) == 2 and layout[1] <= 2
    if query() not in ((1, 2) if legacy else (2,)):
        raise InputError('unsupported spatial HSE ACE protocol for this layout; rebuild with current sources')


def _require_mixed_protocol(lib, layout):
    if layout[1] == 1 or math.prod(layout[2:]) == 1:
        return
    query = getattr(lib, 'sp_fast_hse_mixed_ace_protocol', None)
    if query is None:
        raise InputError('mixed HSE requires a matching explicitly built calculation library')
    query.argtypes = []
    query.restype = c.c_int
    # Protocol 1 binaries admit exactly two orbital times two spatial ranks.
    legacy = layout[1] == 2 and math.prod(layout[2:]) == 2
    if query() not in ((1, 2) if legacy else (2,)):
        raise InputError('unsupported mixed HSE ACE protocol for this layout; rebuild with current sources')


class NativeFastHSEBackend:
    """Collective HSE response on k, orbital, spatial or mixed orbital×spatial groups.

    The explicit build receipt binds a host-MPI native library. No conventional
    HSE engine or fallback is supported. Material points require separate groups;
    the single-state route has one point per group; open_model shares one verified copy
    among independent full-k states. Errors can invalidate the
    whole MPI job; native process-terminating failures are not recoverable.
    allow_symmetry is explicit and identity-bound, k-only with at most one rank
    per representative k point (one/two ranks validated); Taylor strict/learned
    and PT-CN need the matching history capability.
    For shared and registry allocation votes, a supervisor may supply the
    same AllocationRecord.issue(root) to all ranks of a new resource. After
    restart reopen its directory with AllocationRecord(directory), never issue
    a replacement for that resource. Pass resource_dir from the supervisor's
    original issue receipt independently of the proposed allocation_record.
    This preserves identity if the work root, group or record selection changes.
    Use a dedicated work root for unnamed groups. Supervisors must pass
    both keywords even if lookup fails (use None). Wrap the supervisor's
    allocation callbacks in supervised_allocations() on each rank to reject
    accidental omission of both keywords. This is not process authentication.
    SOC HSE06 initialization only: use explicit (k,1,1,1,1) for k>2,
    single-state CPU Taylor4 and fixed GS occupations. No propagation/checkpoint.
    See FAST_HSE_SYMMETRY for numerical limitations.
    """
    supported_group_sizes = None
    execution = 'collective'
    reduction = 'leader'

    def __init__(
        self, build_record, work_root, *, allow_symmetry=False,
        shared_model=False, registry_model=False, execution_mode="performance",
        decomposition=None, allocation_record=_UNSPECIFIED, resource_dir=_UNSPECIFIED,
    ):
        self._hse_managed = allocation_record is not _UNSPECIFIED or resource_dir is not _UNSPECIFIED
        self._hse_required = _supervision_required()
        if allocation_record is _UNSPECIFIED:
            allocation_record = None
        if resource_dir is _UNSPECIFIED:
            resource_dir = None
        if allocation_record is not None and not isinstance(allocation_record, AllocationRecord):
            raise InputTypeError("HSE AllocationRecord required")
        self._hse_allocation_record = allocation_record
        self._hse_resource_dir = Path(resource_dir).expanduser().resolve() if resource_dir is not None else None
        from .ld import _execution_mode_name
        self._execution_mode=_execution_mode_name(execution_mode)
        if type(allow_symmetry) is not bool:
            raise InputTypeError('allow_symmetry must be boolean')
        if type(shared_model) is not bool:
            raise InputTypeError('shared_model must be boolean')
        if type(registry_model) is not bool:raise InputTypeError("registry_model must be boolean")
        if shared_model and registry_model:raise InputError("choose shared_model or registry_model")
        self._decomposition = None if decomposition is None else _checkpoint_layout(decomposition)
        if self._decomposition is not None:
            if self._decomposition[2:] != (1, 1, 1):
                if self._decomposition[0] != 1 or allow_symmetry or registry_model:
                    raise InputError('spatial HSE requires k ownership one, no symmetry and no registry model')
            if self._decomposition[1] > 1 and (allow_symmetry or registry_model):
                raise InputError('orbital HSE currently uses full-k single/shared models, not symmetry or registry models')
        self.registry_model=registry_model
        self.shared_model = shared_model
        self.allow_symmetry = allow_symmetry
        # Any group size: an explicit layout fixes it; otherwise k-only uses the group.
        # Parameter bounds (k points, states) are checked against the input later.
        self.supported_group_sizes = (
            None if self._decomposition is None else (math.prod(self._decomposition),))
        record = _verified_build_record(build_record)
        self.library = Path(record['library'])
        self.sha256 = record['sha256']
        self.origin_sha256 = record['origin_sha256']
        self.work_root = Path(work_root).expanduser().resolve()
        if not self.work_root.is_dir():
            raise InputError('existing shared work root required')
        identity = [self.sha256,self.origin_sha256,self.execution_mode]
        if allow_symmetry:
            identity.append('symmetry-v1')
        if shared_model:
            identity.append('shared-model-v1')
        if registry_model:identity.append('registry-model-v1')
        self.identity = 'salmonpy.fast-hse-mpi/1/' + hashlib.sha256(json.dumps(identity).encode()).hexdigest()

    def open_group(self, initial, dt, context):
        """Optional ResponseSession-owned factory; default route stays unchanged."""
        if getattr(self,'registry_model',False):
            resources=getattr(context,'group_resources',None)
            if resources is None:raise InputError('registry_model requires session-owned group resources')
            key='salmonpy.fast-hse.registry/1'
            registry=resources.get(key)
            if registry is None:
                registry=self.open_registry(context)
                resources[key]=registry
            elif (registry.backend.sha256,registry.backend.work_root,registry.backend.allow_symmetry)!=(self.sha256,self.work_root,self.allow_symmetry):
                raise InputError('one HSE registry group requires matching library, work root and symmetry permission')
            elif (getattr(getattr(registry.backend, "_hse_allocation_record", None), "directory", None)
                  != getattr(getattr(self, "_hse_allocation_record", None), "directory", None)):
                raise InputError("HSE registry resource record differs")
            elif getattr(registry.backend, "_hse_resource_dir", None) != getattr(self, "_hse_resource_dir", None):
                raise InputError("HSE registry supervisor resource differs")
            elif getattr(registry.backend, "_hse_managed", False) != getattr(self, "_hse_managed", False):
                raise InputError("HSE registry supervision differs")
            from ._shared_hse import _SessionGroup
            # A cached registry can predate the caller's supervised scope.
            if _supervision_required(self):
                with supervised_allocations():
                    return _SessionGroup(registry.open_model(initial, dt, execution_mode=self.execution_mode))
            return _SessionGroup(registry.open_model(initial,dt,execution_mode=self.execution_mode))
        if not self.shared_model:
            return None
        from ._shared_hse import _SessionGroup
        return _SessionGroup(self.open_model(initial,dt,context))

    def open_registry(self,context):
        """Explicit different-input models sharing one host-MPI attachment."""
        if self.decomposition is not None and self.decomposition[1] > 1:
            raise InputError('orbital HSE registry models are not connected')
        from ._hse_registry import open_registry
        return open_registry(self,context)

    @property
    def execution_mode(self):return self._execution_mode

    @property
    def decomposition(self):
        """Explicit (k, orbital, x, y, z), or automatic k-only group ownership."""
        return self._decomposition

    def open_model(self, initial, dt, context):
        """Collectively share one immutable full-k GS and MPI lease among states."""
        return self._create(initial, None, dt, context, shared=True)

    def create_state(self, initial, point_id, dt, context):
        if self.shared_model or getattr(self,"registry_model",False):
            raise InputError('shared/registry model uses ResponseSession/open_group or explicit model API')
        if (getattr(self, "_hse_managed", False)
                or getattr(self, "_hse_allocation_record", None) is not None
                or getattr(self, "_hse_resource_dir", None) is not None):
            raise InputError("HSE allocation records require a shared model or registry")
        return self._create(initial, point_id, dt, context, shared=False)

    def _create(self, initial, point_id, dt, context, *, shared, registry=None, execution_mode=None):
        global _used
        comm = context.solver_comm
        error = None
        try:
            _check_supervision(self)
            from .ld import _execution_mode_name
            execution_mode=_execution_mode_name(self.execution_mode if execution_mode is None else execution_mode)
            if registry is None and (_used or embedded._used):
                raise InputError('one native lifetime per process; use a fresh MPI job')
            if threading.current_thread() is not threading.main_thread():
                raise InputError('native fast HSE requires the main thread')
            if not shared and (len(context.point_ids) != 1 or context.point_ids[0] != point_id):
                raise InputError('one fast HSE point per solver group required')
            if self.supported_group_sizes is not None and comm.size not in self.supported_group_sizes:
                raise InputError('HSE group size does not match the selected decomposition')
            if not isinstance(initial, _Initial):
                raise InputTypeError('prepared FastHSEMaterialProvider state required')
            if self.work_root.is_relative_to(initial.directory):
                raise InputError('work root must be outside the initial bundle')
            dt = _positive(dt,'dt')
            if embedded._manifest(initial.directory) != initial.manifest:
                raise InputError('initial fast HSE bundle changed')
            from .local_mpi import check_native
            check_native(comm)
            if _hash(self.library) != self.sha256:
                raise InputError('fast HSE MPI library changed')
            layout = _checkpoint_layout(
                (comm.size, 1, 1, 1, 1) if self.decomposition is None else self.decomposition, comm.size,
            )
            groups, propagator = _input_text((initial.directory/initial.input_file).read_text(encoding='utf-8'), allow_pbe0=True)
            _hybrid_assets(initial.directory, groups)
            from ._hse_geometry import preflight, _string
            symmetry_setting = _string(groups.get('system',''), 'yn_symmetry', 'n')
            if re.fullmatch(r'[yn]{1,3}',symmetry_setting) is None:
                raise InputError('yn_symmetry requires one to three lowercase y/n characters')
            symmetry = 'y' in symmetry_setting
            if symmetry and not self.allow_symmetry:
                raise InputError('symmetry input requires explicit allow_symmetry=True')
            from ._hse_assets import soc_profile, soc_general_cell, soc_thermal
            soc=soc_profile(groups,layout,shared=shared,symmetry=symmetry or self.allow_symmetry)
            if soc and soc_thermal(groups['system']):
                protocol=getattr(c.CDLL(str(self.library)), 'sp_fast_hse_soc_thermal_protocol', None)
                if protocol is None or protocol()!=1:
                    raise InputError('SOC HSE06 fixed thermal occupations require thermal ABI v1')
            if soc and soc_general_cell(groups['system']):
                protocol=getattr(c.CDLL(str(self.library)), 'sp_fast_hse_soc_cell_protocol', None)
                if protocol is None or protocol()!=1:
                    raise InputError('SOC HSE06 primitive cell requires general-cell ABI v1')
            operations = None
            if symmetry:
                factor = _symmetry_factor(groups,propagator)
                operations = _symmetry_preflight(initial.directory/'sym.dat',
                    symmetry_setting)
            orbital = layout[1] > 1
            spatial = math.prod(layout[2:]) > 1
            if orbital or spatial:
                probe = c.CDLL(str(self.library))
                if orbital and spatial:
                    _require_mixed_protocol(probe, layout)
                _require_pbe0_parallel_protocol(probe, groups, layout)
                if spatial:
                    _require_spatial_protocol(probe, layout)
                if orbital:
                    _require_orbital_protocol(probe, layout)
            gamma = _orbital_profile(groups, propagator, layout, symmetry, gamma_library=probe if orbital else None)
            _spatial_profile(groups, propagator, layout, symmetry)
            orbital_repartition = orbital and not spatial
            if not orbital and not spatial and not soc:
                try:
                    _orbital_profile(groups, propagator, layout, symmetry, check_serial=True)
                    orbital_repartition = True
                except InputError:
                    pass
            projector = None
            if symmetry:
                grid, projector = preflight(initial.directory, groups, operations, with_projector=True)
            else:
                grid = preflight(initial.directory, groups, operations)
            from ._hse_assets import preflight as assets_preflight
            assets_preflight(initial.directory, groups, operations, grid, layout[0], paired=bool(gamma), soc=soc)
            groups['tgrid'] = groups.get('tgrid','') + '\n dt='+format(dt,'.17g')+', nt='+str(initial.max_steps)+'\n'
            nk, nob, nx, ny, nz = layout
            groups['parallel'] = f'\n nproc_k={nk}, nproc_ob={nob}, nproc_rgrid={nx},{ny},{nz}\n'
            text = '\n'.join('&'+k+v+'/' for k,v in groups.items())+'\n'
            from ._hybrid_preflight import audit
            audit(text, layout=layout, symmetry=symmetry, operations=operations)
            descriptor = (self.sha256,initial.manifest,point_id,dt,initial.max_steps,text,self.allow_symmetry,shared,execution_mode)
        except Exception as exc:
            error = str(exc)
        _agree(comm,error)
        descriptors = comm.allgather(descriptor)
        _agree(comm,'fast HSE configuration differs within subgroup' if any(x!=descriptor for x in descriptors) else None)
        work = None; error = None; expected = None
        if comm.rank == 0:
            try:
                tag = hashlib.sha256(str(point_id).encode()).hexdigest()[:12]
                parent = Path(tempfile.mkdtemp(prefix='native-fast-hse-'+tag+'-',dir=self.work_root))
                work = parent/'bundle'
                if _copy_bundle(initial.directory,work) != initial.manifest:
                    raise InputError('initial bundle changed during copy')
                (work/'inputfile').write_text(text, encoding='utf-8')
                expected = embedded._manifest(work)
            except Exception as exc:
                error = str(exc)
        error, work, expected = comm.bcast((error,str(work) if work else None,expected),root=0)
        if error:
            raise InputError(error)
        work = Path(work); error = None
        try:
            if embedded._manifest(work) != expected:
                raise InputError('fast HSE work directory is not shared identically')
            lib = c.CDLL(str(self.library))
            from .local_mpi import check_runtime
            check_runtime()
            _configure(lib)
            _require_functional_protocol(lib, groups)
            _require_cell_protocol(lib,groups,symmetry,operations)
            if symmetry:_require_history_protocol(lib,factor,propagator)
            if shared:
                from ._shared_hse import _configure_handles
                _configure_handles(lib,symmetry=symmetry)
            else:
                initializer = _initializer(lib,symmetry,comm.size)
                if soc:
                    entry=getattr(lib,'sp_fast_hse_init_soc_v1',None)
                    if entry is None:
                        raise InputError('SOC HSE06 requires the spinor initialization ABI v1')
                    entry.argtypes=initializer.argtypes
                    entry.restype=initializer.restype
                    initializer=entry
                if execution_mode=='performance':
                    fn=lib.sp_fast_hse_step_performance
                    fn.argtypes=lib.sp_fast_hse_step.argtypes;fn.restype=c.c_int
                    from ._native_group import _bind_performance_directory
                    _bind_performance_directory(lib)
        except Exception as exc:
            error = str(exc)
        _agree(comm,error)
        owner = (context if shared and hasattr(context,'closed') and hasattr(context,'_dependents')
                 else SimpleNamespace(solver_comm=comm, group=SimpleNamespace(role="material"), group_name=getattr(context, "group_name", None),
                                      closed=False, _dependents=0))
        if registry is not None:
            from ._hse_registry import _ModelLease,_ModelLibrary,_RegisteredModel
            native=_ModelLease(registry)
            model=_RegisteredModel(native,_ModelLibrary(registry),work,dt,initial.max_steps,
                                  propagator,self.identity,initial.manifest,symmetry=symmetry,execution_mode=execution_mode,decomposition=layout,
                                  prepared_input_sha256=dict(expected)['inputfile'],
                                  orbital_repartition=orbital_repartition)
            model._current_projector = projector
            native.model=model
            registry._models.add(model)
            return model
        native = NativeParallelContext(owner,self.library,self.sha256)
        _used = embedded._used = True
        if shared:
            model = NativeFastHSEModel(
                native, lib, work, dt, initial.max_steps, propagator,
                self.identity, initial.manifest, symmetry=symmetry, manager=self,
                prepared_input_sha256=dict(expected)['inputfile'],
                execution_mode=execution_mode, decomposition=layout, orbital_repartition=orbital_repartition,
            )
            model._current_projector = projector
            return model
        state = _State(native,lib,work,dt,initial.max_steps,propagator,
                       decomposition=layout, execution_mode=execution_mode, orbital_repartition=orbital_repartition)
        if execution_mode=="performance":
            from ._native_group import _bind_performance_directory
            state._performance_enter,state._performance_leave=_bind_performance_directory(lib)
        if soc:
            state.soc_initial_only = True
            state.checkpoint_modes = ()
        state._current_projector = projector
        state.symmetry_enabled = symmetry
        try:
            current = np.empty(3)
            code = state._call(initializer,b'inputfile',dt,initial.max_steps,current)
            state.initialized = code == 0
            statuses = comm.allgather((int(code),bool(np.isfinite(current).all())))
            if any(code or not finite for code,finite in statuses):
                raise RuntimeFailure('native fast HSE initialization failed: '+str(statuses))
            state.current = current.copy()
            state.initial_current = current.copy()
            return state
        except BaseException:
            state.failed = True
            state.close()
            raise


def _checkpoint_layout(decomposition, group_size=None):
    from .sbe import _integer
    layout = tuple(_integer(value, 'decomposition', 1, 2**31-1) for value in decomposition)
    if len(layout) != 5 or (group_size is not None and math.prod(layout) != group_size):
        raise InputError('HSE decomposition must contain k, orbital, x, y, z and match group size')
    return layout


class _State:
    checkpoint_protocol = 'salmonpy.direct-state/1'
    checkpoint_format = 'salmonpy.fast-hse-kmpi-native/3'
    checkpoint_modes = ('save','restore')

    def __init__(self,native,lib,work,dt,capacity,propagator,*,decomposition,execution_mode="performance",orbital_repartition=False):
        from .ld import _execution_mode_name
        self._execution_mode=_execution_mode_name(execution_mode)
        layout = _checkpoint_layout(decomposition, native.context.solver_comm.size)
        self._checkpoint_decomposition = layout
        self._checkpoint_orbital_repartition = bool(orbital_repartition)
        self._native = native  # Avoid the legacy sp_tddft checkpoint dispatch.
        self.lib = lib
        self.work = work
        self.dt = dt
        self.capacity = capacity
        self.steps = 0
        self.A = np.zeros(3)
        self.current = np.zeros(3)
        self.initial_current = np.zeros(3)
        self.energy = None
        self.closed = False
        self.failed = False
        self.initialized = False
        self._close_phase = "open"
        self.timing = _response_timing(dt,'native fast-PR HSE '+propagator+'; charge current j')

    @property
    def checkpoint_orbital_repartition(self):
        return self._checkpoint_orbital_repartition

    @property
    def checkpoint_decomposition(self):
        """Immutable ownership declared by the state-construction path."""
        return self._checkpoint_decomposition

    @property
    def timing_seconds(self):
        """Collective rank-local completed intervals for this native handle."""
        if self.closed or self.failed:raise InputError('closed or failed native state')
        comm=self._native.context.solver_comm;error=None
        handled=hasattr(self,'handle')
        try:
            probe=getattr(self.lib,'sp_fast_hse_timer_protocol' if handled else 'sp_fast_hse_legacy_timer_protocol',None)
            if probe is None:raise RuntimeFailure('runtime/state lacks state-owned timer protocol')
            probe.argtypes=[];probe.restype=c.c_int
            if probe()!=1:raise RuntimeFailure('unsupported HSE timer protocol')
            fn=getattr(self.lib,'sp_fast_hse_handle_timers' if handled else 'sp_fast_hse_legacy_timers')
            fn.argtypes=([c.c_int64] if handled else [])+[c.c_void_p];fn.restype=c.c_int
        except Exception as exc:error=str(exc)
        _agree(comm,error,runtime=True)
        values=np.zeros(4,dtype=np.float64)
        code=self._call(fn,*([self.handle] if handled else []),values.ctypes.data)
        _agree(comm,'native HSE timer query failed' if code else None,runtime=True)
        return dict(zip(('total','initialization','density','hartree'),map(float,values)))

    @property
    def time(self):
        return self.steps*self.dt

    def _call(self,fn,*args):
        from ._native_group import _directory_call
        phase = getattr(self, "_close_phase", "open")
        if phase != "open":
            # Candidate callbacks bypass public state validation. Only the
            # one close entry selected by close() may cross this boundary.
            if phase != "native_closing" or fn is not self._close_entry:
                raise RuntimeFailure("fast HSE owner unavailable at phase " + phase)
            self._close_phase = "native_close_unknown"
        self._native._live()
        return _directory_call(self.lib,self._native.context.solver_comm,self.work,fn,*args)

    def _validate(self,callback):
        error = None; result = None
        try:
            if self.closed or self.failed:
                raise InputError('fast HSE state is closed or failed')
            self._native._live()
            result = callback()
        except Exception as exc:
            error = str(exc)
        _agree(self._native.context.solver_comm,error)
        return result

    @property
    def execution_mode(self):return self._execution_mode

    def _call_performance(self,fn,*args):
        self._native._live()
        code=self._performance_enter(os.fsencode(self.work))
        if code:raise RuntimeFailure('performance HSE I/O scope rejected: '+str(code))
        try:return fn(*args)
        finally:self._performance_leave()

    def _advance_performance(self,old,new):
        from .ld import _array_unchecked
        if self.closed or self.failed or self.steps>=self.capacity:
            raise InputError('closed, failed or exhausted HSE state')
        a=_array_unchecked(old,'old A',(3,));b=_array_unchecked(new,'new A',(3,))
        current=np.empty(3);energy=c.c_double()
        try:
            code=self._call_performance(self.lib.sp_fast_hse_step_performance,a,b,current,c.byref(energy))
            if code==34:raise InputError('A breaks the retained symmetry little group; state unchanged')
            if code:raise RuntimeFailure('performance HSE failed; state is not guaranteed preserved: '+str(code))
        except InputError:
            raise
        except BaseException:
            self.failed=True;raise
        self.steps+=1;self.A=b;self.current=current;self.energy=energy.value
        return self.current.copy()

    soc_initial_only = False

    def advance(self,old,new):
        if self.soc_initial_only:
            raise InputError("SOC HSE06 initialization only")
        if self.execution_mode=="performance":return self._advance_performance(old,new)
        def validate():
            a = _vector(old, 'old A')
            b = _vector(new, 'new A')
            if not np.array_equal(a,self.A):
                raise InputError('stale fast HSE A endpoint')
            if self.steps>=self.capacity:
                raise InputError('fast HSE propagation capacity exhausted')
            return a,b
        a,b = self._validate(validate)
        comm = self._native.context.solver_comm
        endpoints = comm.allgather((a.tolist(),b.tolist(),self.steps))
        _agree(comm,'A endpoints differ within fast HSE subgroup' if any(x!=endpoints[0] for x in endpoints) else None)
        current = np.empty(3); energy = c.c_double()
        code = self._call(self.lib.sp_fast_hse_step,a,b,current,c.byref(energy))
        statuses = comm.allgather((int(code),bool(np.isfinite(current).all() and np.isfinite(energy.value))))
        if any(code or not finite for code,finite in statuses):
            from .embedded_tddft import _checked_step_failure
            _checked_step_failure(self, comm, statuses, hse=True)
        self.steps += 1; self.A = b.copy(); self.current = current.copy(); self.energy = energy.value
        return self.current.copy()

    def step(self,A):
        return self.advance(self.A.copy(),A)

    def _checkpoint_bytes(self):
        if self.soc_initial_only:return NotImplemented
        if not hasattr(self.lib, 'sp_fast_hse_checkpoint_pipe'):
            return NotImplemented
        from ._coupled_checkpoint import _pipe_payload
        return _pipe_payload(lambda path: self._checkpoint(path, False, pipe=True))

    def checkpoint(self,path,restore):
        return self._checkpoint(path, restore, pipe=False)

    def _checkpoint(self, path, restore, *, pipe):
        if self.soc_initial_only:raise InputError("SOC HSE06 checkpoint unavailable")
        def validate():
            if type(restore) is not bool:
                raise InputTypeError('restore must be boolean')
            if pipe:
                if not path or not hasattr(self.lib, 'sp_fast_hse_checkpoint_pipe'):
                    raise InputError('native fast HSE checkpoint pipe unavailable')
                return path
            p = Path(path).expanduser().resolve()
            if any(x in str(p) for x in ('\x00','\n','\r')) or len(os.fsencode(p))>4000:
                raise InputError('invalid native checkpoint filename')
            if restore and (self.steps!=0 or not p.is_file()):
                raise InputError('restore requires a fresh state and an existing checkpoint')
            if not restore and (p.exists() or not p.parent.is_dir()):
                raise InputError('new checkpoint filename in an existing directory required')
            return p
        p = self._validate(validate)
        comm = self._native.context.solver_comm
        modes = comm.allgather((restore,self.steps))
        _agree(comm,'checkpoint epoch/mode differs within subgroup' if any(x!=modes[0] for x in modes) else None)
        code = self._call(self.lib.sp_fast_hse_checkpoint,os.fsencode(p),int(restore))
        codes = comm.allgather(int(code))
        if any(codes):
            self.failed = True
            raise RuntimeFailure('fast HSE native checkpoint failed: '+str(codes))
        if restore:
            step = c.c_int(); A = np.empty(3); current = np.empty(3)
            code = self._call(self.lib.sp_fast_hse_info,c.byref(step),A,current)
            statuses = comm.allgather((int(code),int(step.value),bool(np.isfinite(A).all() and np.isfinite(current).all())))
            if (any(code or not finite or not 0<=n<=self.capacity for code,n,finite in statuses)
                    or len({n for _,n,_ in statuses})!=1):
                self.failed = True
                raise RuntimeFailure('restored native fast HSE metadata invalid: '+str(statuses))
            self.steps = step.value; self.A = A.copy(); self.current = current.copy(); self.energy = None

    def close(self):
        """Never resubmit a native close whose local or collective outcome is unknown."""
        if self.closed:
            return
        phase = getattr(self, "_close_phase", "open")
        if phase not in ("open", "detach_pending"):
            raise RuntimeFailure("fast HSE close cannot be repeated at phase " + phase)
        try:
            if phase == "open":
                code = 0
                if self.initialized:
                    # Resolve the entry before crossing the irreversible boundary.
                    close_native = self.lib.sp_fast_hse_close
                    self._close_entry = close_native
                    self._close_phase = "native_closing"
                    try:
                        code = self._call(close_native)
                    finally:
                        self._close_entry = None
                        self._close_phase = "native_close_unknown"
                self._close_phase = "close_agreement_unknown"
                codes = self._native.context.solver_comm.allgather(int(code))
                if any(codes):
                    raise RuntimeFailure('fast HSE native close failed: '+str(codes))
                self.initialized = False
            self._close_phase = "attachment_release_unknown"
            self._native.close()
        except BaseException as exc:
            self.failed = True
            if getattr(self, "_close_phase", None) == "attachment_release_unknown":
                self._close_phase = getattr(self._native, "_release_phase", self._close_phase)
            if getattr(self, "_close_phase", "open") not in ("open", "detach_pending"):
                model = getattr(self._native, "model", None)
                pool = model._allocation_pool if model is not None else self._native
                _quarantine.hold(self, pool, self._close_phase, exc)
            raise
        self._close_phase = "closed"
        self.closed = True


from ._shared_hse import NativeFastHSEModel

from ._hse_registry import NativeFastHSERegistry
