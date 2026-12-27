"""Shared-model leases and token-bound compatibility for native fast-PR HSE.

No import-time MPI attachment, native loading or compilation.
"""
import ctypes as c
import hashlib
import json
import numpy as np

from ._hse_quarantine import _AllocationComm, _AllocationGroup, _quarantine
from .errors import InputError, InputTypeError, RuntimeFailure
from .fast_hse import _positive
from .sbe import _integer


def _configure_handles(lib, *, symmetry=False):
    from .api import _bind_state_operations
    _bind_state_operations(lib,'fast_hse',route='shared')
    if lib.sp_fast_hse_handle_protocol()!=1 or lib.sp_fast_hse_model_protocol()!=1:
        raise InputError('unsupported shared HSE model protocol')

    if symmetry:
        query=getattr(lib,'sp_fast_hse_shared_symmetry_protocol',None)
        if query is None:raise InputError('shared symmetry HSE requires an explicit current runtime build')
        query.argtypes=[];query.restype=c.c_int
        if query()!=1:raise InputError('unsupported shared symmetry HSE protocol')
        from .fast_hse_mpi import _require_projector_protocol
        _require_projector_protocol(lib)


class _Bound:
    def __init__(self,fn,token):self.fn,self.token=fn,token
    def __call__(self,*args):return self.fn(self.token,*args)


class _HandleLibrary:
    def __init__(self,lib,token,*,execution_mode="performance"):
        self._lib=lib
        for old,new in [('step','step'),('checkpoint','checkpoint'),('info','info'),
                        ('close','close'),('history_info','history'),('step_transaction','transaction')]:
            setattr(self,'sp_fast_hse_'+old,_Bound(getattr(lib,'sp_fast_hse_handle_'+new),token))
        # Never fall through to the process-wide endpoint for a shared handle.
        fn = getattr(lib, 'sp_fast_hse_handle_pending_endpoint_v2', None)
        self.sp_fast_hse_pending_endpoint_v2 = None
        if fn is not None:
            fn.argtypes = [c.c_int64, c.POINTER(c.c_int), c.POINTER(c.c_double), c.POINTER(c.c_double)]
            fn.restype = c.c_int
            self.sp_fast_hse_pending_endpoint_v2 = _Bound(fn, token)
        fn = getattr(lib, 'sp_fast_hse_handle_repartition_checkpoint', None)
        if fn is not None:
            fn.argtypes = [c.c_int64, c.c_char_p, c.c_int]
            fn.restype = c.c_int
            self.sp_fast_hse_repartition_checkpoint = _Bound(fn, token)
        if execution_mode=='performance':
            self.sp_fast_hse_step_performance=_Bound(lib.sp_fast_hse_handle_step_performance,token)
    def __getattr__(self,name):return getattr(self._lib,name)


class _Lease:
    def __init__(self,model):
        self.model=model;self.context=model._native.context;self.closed=False;self.state=None
        self._release_phase = "registered"
    def _live(self):
        if self.closed:raise RuntimeFailure('native HSE state lease is closed')
        self.model._native._live()
    def close(self):
        if self._release_phase == "released":
            return
        if self._release_phase == "registered":
            self.closed = True
            self._release_phase = "unregister_unknown"
            self.model._states.discard(self.state)
            self._release_phase = "detach_pending"
        if self._release_phase != "detach_pending":
            raise RuntimeFailure("HSE lease release cannot be repeated at phase " + self._release_phase)
        try:
            self.model._detach_if_unused()
        except BaseException:
            phase = getattr(self.model, "_detach_phase", "attached")
            if phase != "attached":
                self._release_phase = phase
            raise
        self._release_phase = "released"


class NativeFastHSEModel:
    """One immutable material/symmetry model and shared host-MPI lease; states evolve independently.

    Construct with NativeFastHSEBackend.open_model. close prevents new states;
    existing states keep their connection until individually closed. All calls
    are collective/main-thread. No state or file is finalized by Python GC.
    """
    def __init__(self,native,lib,work,dt,capacity,propagator,backend_identity,manifest,*,symmetry=False,execution_mode="performance",decomposition=None,orbital_repartition=False,manager=None,prepared_input_sha256=None):
        from .ld import _execution_mode_name
        self._default_execution_mode=_execution_mode_name(execution_mode)
        self._native=native;self.lib=lib;self.work=work
        self.dt=dt;self.capacity=capacity;self.propagator=propagator
        self.symmetry_enabled=symmetry
        # Keep the prepared digest independent of later changes to the work directory.
        self._input_hashes = ((prepared_input_sha256,) if prepared_input_sha256 is not None else
                              tuple(value for name, value in manifest if name == 'inputfile'))
        self._sym_hashes = tuple(value for name, value in manifest if name == 'sym.dat') if symmetry else ()
        self._current_projector = None
        self._orbital_repartition = bool(orbital_repartition)
        self._decomposition = None if decomposition is None else tuple(decomposition)
        self.closed=False;self.failed=False;self._attempted=False;self._initialized=False
        self._states=set();self._serial=0
        registry = getattr(native, "registry", None)
        self._allocation_group = registry._allocation_group if registry is not None else _AllocationGroup(native, manager)
        self._detach_phase = "attached"
        self.identity='salmonpy.shared-fast-hse/1/'+hashlib.sha256(
            json.dumps([backend_identity,manifest],sort_keys=True).encode()).hexdigest()

    def _call(self,fn,*args):
        from ._native_group import _directory_call
        self._native._live()
        return _directory_call(self.lib,self._native.context.solver_comm,self.work,fn,*args)

    @property
    def _allocation_pool(self):
        # Registered models share one native handle table.
        return getattr(self._native, "registry", self._native)

    def new_state(self,point_id=None,*,dt=None,capacity=None,execution_mode=None):
        """Fresh original-GS state, never a copy of another state's excitation."""
        from .fast_hse_mpi import _State, _agree
        comm=self._native.context.solver_comm
        error=None
        try:
            _quarantine.check(self._allocation_pool)
            from .ld import _execution_mode_name
            execution_mode=_execution_mode_name(self._default_execution_mode if execution_mode is None else execution_mode)
            if execution_mode=='performance':
                vector=np.ctypeslib.ndpointer(dtype=np.float64,shape=(3,),flags='C_CONTIGUOUS')
                fn=self.lib.sp_fast_hse_handle_step_performance
                fn.argtypes=[c.c_int64,vector,vector,vector,c.POINTER(c.c_double)];fn.restype=c.c_int
                from ._native_group import _bind_performance_directory
                performance_scope=_bind_performance_directory(self.lib)
            self._native._live()
            if self.closed or self.failed:raise InputError('shared HSE model is closed or failed')
            timestep=self.dt if dt is None else _positive(dt,'dt')
            count=self.capacity if capacity is None else _integer(capacity,'capacity',1,2**31-2)
            point=self._serial if point_id is None else point_id
            if isinstance(point,(bool,np.bool_)) or not isinstance(point,(str,int,np.integer)):
                raise InputTypeError('point_id must be a string or integer')
            point=int(point) if isinstance(point,np.integer) else point
            from .fast_hse_mpi import _checkpoint_layout
            layout = _checkpoint_layout(
                (comm.size, 1, 1, 1, 1) if self._decomposition is None else self._decomposition,
                comm.size,
            )
            digest = None
            matrix = self._current_projector
            if not self._initialized:
                from pathlib import Path
                from ._hybrid_preflight import audit
                raw = (Path(self.work) / 'inputfile').read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                if self._input_hashes != (digest,):
                    raise InputError('inputfile differs from prepared final input or lacks a unique digest')
                ops = (Path(self.work) / 'sym.dat').read_bytes() if self.symmetry_enabled else None
                if self.symmetry_enabled:
                    sym_hash = hashlib.sha256(ops).hexdigest()
                    if self._sym_hashes != (sym_hash,):
                        raise InputError('sym.dat differs from prepared manifest or lacks a unique digest')
                xc = audit(raw.decode('utf-8'), layout=layout, symmetry=self.symmetry_enabled, operations=ops)
                if xc not in ('hse06', 'pbe0'):
                    raise InputError('missing or unsupported shared hybrid XC')
                if self.symmetry_enabled:
                    # Direct model construction also goes through the audited final input.
                    from .fast_hse import _input_groups
                    from .fast_hse_mpi import _symmetry_preflight
                    from ._hse_geometry import _string, preflight
                    groups = _input_groups(raw.decode('utf-8'))
                    setting = _string(groups.get('system', ''), 'yn_symmetry', 'n')
                    if 'y' not in setting:
                        raise InputError('shared symmetry requires retained operations')
                    operations = _symmetry_preflight(ops, setting)
                    _, matrix = preflight(Path(self.work), groups, operations, with_projector=True)
                    if self._current_projector is not None and self._current_projector != matrix:
                        raise InputError('shared HSE current projector differs from final input')
                    digest = (digest, sym_hash)
            if self.symmetry_enabled and matrix is None:
                raise InputError('missing shared HSE current projector')
            descriptor=(point,timestep,count,self._serial,self._initialized,execution_mode,layout,digest,
                        matrix)
        except Exception as exc:error=str(exc)
        votes = _AllocationComm(comm, self._allocation_pool, self._allocation_group)
        _agree(votes,error)
        descriptors=votes.allgather(descriptor)
        _agree(votes,'shared HSE state parameters differ within subgroup' if any(x!=descriptor for x in descriptors) else None)
        token=c.c_int64();current=np.zeros(3)
        first=not self._initialized
        self._attempted=True
        if first:
            code=self._call(self.lib.sp_fast_hse_handle_init,b'inputfile',timestep,count,int(self.symmetry_enabled),c.byref(token),current)
        else:
            code=self._call(self.lib.sp_fast_hse_model_new,timestep,count,c.byref(token),current)
        statuses=votes.allgather((int(code),token.value,bool(np.isfinite(current).all())))
        if any(code or handle<=0 or not finite for code,handle,finite in statuses) or len({h for _,h,_ in statuses})!=1:
            if first:self.failed=True
            raise RuntimeFailure('shared native HSE state initialization failed: '+str(statuses))
        self._current_projector = matrix
        self._initialized=True
        bound=_HandleLibrary(self.lib,token.value,execution_mode=execution_mode)
        lease=_Lease(self)
        state=_State(lease,bound,self.work,timestep,count,self.propagator,
                     decomposition=layout, execution_mode=execution_mode,
                     orbital_repartition=self._orbital_repartition)
        if execution_mode=="performance":state._performance_enter,state._performance_leave=performance_scope
        lease.state=state
        state.handle=token.value;state.point_id=point;state.model_identity=self.identity
        state.initialized=True;state.symmetry_enabled=self.symmetry_enabled
        state._current_projector = self._current_projector
        self._states.add(state)
        try:
            label=c.create_string_buffer(81)
            code=self._call(self.lib.sp_fast_hse_handle_label,token.value,label,len(label))
            _agree(comm,'native HSE output label query failed' if code else None,runtime=True)
            prefix=label.value.decode('ascii')
            if not prefix or any(ch not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_' for ch in prefix):
                raise RuntimeFailure('invalid shared native output basename')
            state.output_files=(prefix+'_rt.data',prefix+'_rt_energy.data')
            step=c.c_int();A=np.zeros(3);j=np.zeros(3)
            code=state._call(bound.sp_fast_hse_info,c.byref(step),A,j)
            _agree(comm,'new native HSE endpoint invalid' if code or step.value!=0 or not np.isfinite(A).all() or not np.isfinite(j).all() else None,runtime=True)
            state.A=A.copy();state.current=j.copy();state.initial_current=current.copy()
            self._serial+=1
            return state
        except BaseException:
            state.close()
            raise

    _owns_reservation = True

    def _detach_if_unused(self):
        if not self.closed or self._states:
            return
        phase = getattr(self, "_detach_phase", "attached")
        if phase == "detached":
            return
        if phase != "attached":
            raise RuntimeFailure("HSE model detach cannot be repeated at phase " + phase)
        if not self._native.closed:
            self._detach_phase = "detach_unknown"
            try:
                self._native.close()
            except BaseException as exc:
                self.failed = True
                if self._owns_reservation and self._native.closed:
                    self._detach_phase = "detached_with_error"
                _quarantine.hold(self, self._allocation_pool, self._detach_phase, exc)
                raise
            self._detach_phase = "detached"
            if self._owns_reservation and not self._attempted:
                from . import fast_hse_mpi
                fast_hse_mpi._used=fast_hse_mpi.embedded._used=False

    def close(self):
        if not self.closed:
            self._native._live()
            self.closed = True
        self._detach_if_unused()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()


from ._native_group import _SessionGroup
