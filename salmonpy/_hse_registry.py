"""Explicit different-input fast-PR HSE models on one host-MPI attachment."""
from .runtime import _hash
import ctypes as c
from pathlib import Path
import threading
from types import SimpleNamespace
import numpy as np
from ._hse_quarantine import _AllocationComm, _AllocationGroup, _check_supervision, _quarantine
from .errors import InputError,RuntimeFailure
from ._shared_hse import NativeFastHSEModel


def _configure(lib):
    from .api import _bind_state_operations
    _bind_state_operations(lib,'fast_hse',route='registry')
    if lib.sp_fast_hse_registry_protocol()!=1:raise InputError('unsupported HSE registry protocol')


def open_registry(backend,context):
    from . import fast_hse_mpi as hse
    from .distributed import NativeParallelContext
    comm=context.solver_comm;error=None
    try:
        _check_supervision(backend)
        if hse._used or hse.embedded._used:raise InputError('one native electronic attachment lifetime per process')
        if threading.current_thread() is not threading.main_thread():raise InputError('main thread required')
        if backend.supported_group_sizes is not None and comm.size not in backend.supported_group_sizes:raise InputError('supported HSE subgroup size required')
        if _hash(backend.library)!=backend.sha256:raise InputError('native HSE library changed')
        lib=c.CDLL(str(backend.library));hse._configure(lib);_configure(lib)
        from ._shared_hse import _configure_handles
        _configure_handles(lib)
    except Exception as exc:error=str(exc)
    hse._agree(comm,error)
    descriptor=(backend.sha256,str(backend.work_root),backend.allow_symmetry)
    hse._agree(comm,'HSE registry settings differ' if any(v!=descriptor for v in comm.allgather(descriptor)) else None)
    owner=context if hasattr(context,'closed') and hasattr(context,'_dependents') else SimpleNamespace(
        solver_comm=comm, group_name=getattr(context, "group_name", None), closed=False, _dependents=0)
    native=NativeParallelContext(owner,backend.library,backend.sha256)
    hse._used=hse.embedded._used=True
    return NativeFastHSERegistry(backend,native,lib)


class NativeFastHSERegistry:
    def __init__(self,backend,native,lib):
        self.backend=backend;self._native=native;self.lib=lib
        self.closed=False;self._models=set();self._serial=0
        self._allocation_group = _AllocationGroup(native, backend)
        self._detach_phase = "attached"
    def _live(self):self._native._live()
    def open_model(self,initial,dt,*,execution_mode=None):
        from .fast_hse_mpi import _agree
        self._live()
        error = 'HSE registry is closed' if self.closed else None
        try:
            _quarantine.check(self)
        except InputError as exc:
            error = str(exc)
        votes = _AllocationComm(self._native.context.solver_comm, self, self._allocation_group)
        _agree(votes, error)
        model=self.backend._create(initial,None,dt,self._native.context,shared=True,registry=self,execution_mode=execution_mode)
        model._registry_id=self._serial
        self._serial+=1
        return model
    def _detach_if_unused(self):
        if not self.closed or self._models or self._detach_phase == "detached":
            return
        if self._detach_phase != "attached":
            raise RuntimeFailure("HSE registry detach cannot be repeated at phase " + self._detach_phase)
        if not self._native.closed:
            self._detach_phase = "detach_unknown"
            try:
                self._native.close()
            except BaseException as exc:
                if self._native.closed:
                    self._detach_phase = "detached_with_error"
                _quarantine.hold(self, self, self._detach_phase, exc)
                raise
        self._detach_phase = "detached"

    def close(self):
        if self.closed:
            self._detach_if_unused()
            return
        self._live();errors=[]
        for model in sorted(tuple(self._models),key=lambda m:m._registry_id):
            try:
                if not model.closed:model.close()
            except Exception as exc:errors.append(str(exc))
        if errors:raise RuntimeFailure('HSE registry model cleanup failed: '+str(errors))
        self.closed=True;self._detach_if_unused()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


class _ModelLease:
    def __init__(self,registry):
        self.registry=registry;self.context=registry._native.context;self.closed=False;self.model=None
    def _live(self):
        self.registry._live()
        if self.closed:raise InputError('HSE model attachment lease is closed')
    def close(self):
        if self.closed:return
        self.closed=True
        self.registry._models.discard(self.model)
        self.registry._detach_if_unused()


class _ModelLibrary:
    def __init__(self,registry):self.registry=registry;self.token=0
    def __getattr__(self,name):return getattr(self.registry.lib,name)
    def sp_fast_hse_handle_init(self,path,dt,capacity,symmetry,state,current):
        token=c.c_int64()
        code=self.registry.lib.sp_fast_hse_model_register(path,dt,capacity,symmetry,c.byref(token),state,current)
        if code==0:self.token=token.value
        return code
    def sp_fast_hse_model_new(self,dt,capacity,state,current):
        return self.registry.lib.sp_fast_hse_model_spawn(self.token,dt,capacity,state,current)


class _RegisteredModel(NativeFastHSEModel):
    # Only the registry owns the process-wide reservation.
    _owns_reservation = False

    def _selection(self, *, allocating=False):
        from .fast_hse_mpi import _agree
        comm=self._native.context.solver_comm
        if allocating:
            comm = _AllocationComm(comm, self._allocation_pool, self._allocation_group)
        descriptor=(self._registry_id,self.lib.token,self.closed)
        _agree(comm,'HSE model selections differ' if any(v!=descriptor for v in comm.allgather(descriptor)) else None)
    def new_state(self,*args,**kwargs):
        self._selection(allocating=True)
        return super().new_state(*args,**kwargs)
    def close(self):
        if getattr(self, "_model_close_unknown", False):
            raise RuntimeFailure("HSE native model close outcome unknown")
        self._selection()
        if self.closed:
            self._detach_if_unused()
            return
        self._native._live()
        if self.lib.token:
            from .fast_hse_mpi import _agree
            self._model_close_unknown = True
            try:
                code = self._call(self.lib.sp_fast_hse_model_close, self.lib.token)
                _agree(self._native.context.solver_comm,
                       'HSE native model close failed' if code else None, runtime=True)
            except BaseException as exc:
                self.failed = True
                _quarantine.hold(self, self._allocation_pool, "model_close_unknown", exc)
                raise
            self._model_close_unknown = False
        self.closed = True
        self._detach_if_unused()
