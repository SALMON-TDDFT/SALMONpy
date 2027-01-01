"""Native factory ownership and scoped calls; no loading at import."""
import os

import numpy as np

from .errors import InputError, RuntimeFailure
from .ld import _array_unchecked, _execution_mode_name


class _NativeOwner:
    def _call(self, fn, *args):
        self._native._live()
        return _directory_call(self.lib, self._native.context.solver_comm, self.work, fn, *args)


class _NativeStepper(_NativeOwner):
    """Shared TDDFT/HSE step setup. Only TDDFT exposes the native checkpoint port."""

    def __init__(self, native, lib, work, capacity, execution_mode):
        self._native = native
        self.lib = lib
        self.work = work
        self.capacity = capacity
        self.steps = 0
        self.A = np.zeros(3)
        self.closed = self.failed = self.initialized = False
        self._execution_mode = _execution_mode_name(execution_mode)
        self._advance = type(self)._advance_checked
        if self._execution_mode == 'performance':
            self._advance = type(self)._advance_performance
            self._work_bytes = os.fsencode(work) if work is not None else None

    @property
    def execution_mode(self):
        return self._execution_mode

    def _performance_endpoints(self, old, new):
        if self.closed or self.failed or self.steps >= self.capacity:
            raise InputError('closed, failed or exhausted ' + self._state_name + ' state')
        return _array_unchecked(old, 'old A', (3,)), _array_unchecked(new, 'new A', (3,))

    def _call_performance(self, fn, *args):
        self._native._live()
        code = self._performance_enter(self._work_bytes)
        if code:
            raise RuntimeFailure('performance I/O scope rejected: ' + str(code))
        try:
            return fn(*args)
        finally:
            self._performance_leave()


class _SessionGroup:
    """Session-local model owner, including any returned but unadmitted states."""
    def __init__(self,model):
        self.model=model
        self.states=[]
    def new_state(self,point_id):
        state=self.model.new_state(point_id)
        self.states.append(state)
        return state
    def close(self):
        errors=[]
        for state in self.states:
            try:state.close()
            except Exception as exc:errors.append(str(exc))
        try:self.model.close()
        except Exception as exc:errors.append(str(exc))
        if errors:raise RuntimeFailure('shared native group cleanup failed: '+str(errors))


def _directory_call(lib,comm,work,fn,*args,field_scope=False):
    """One main-thread native I/O scope, with collective admission/cleanup."""
    entered=False;error=None
    try:
        try:
            enter, leave = _bind_performance_directory(lib)
            status=enter(os.fsencode(work));entered=status==0
            if status:raise InputError('native directory scope rejected: '+str(status))
        except Exception as exc:error=str(exc) or type(exc).__name__
        if field_scope:
            from ._direct_response import agree_field_status
            agree_field_status(comm, 'native directory scope: ' + error if error else None)
        else:
            errors=comm.allgather(error)
            if any(errors):raise InputError('native directory scope: '+str(errors))
        return fn(*args)
    finally:
        if entered:leave()


def _bind_performance_directory(lib):
    """Validate the directory ABI. Performance callers retain both functions."""
    import ctypes as c
    query = getattr(lib, 'sp_io_directory_protocol', None)
    if query is not None:
        query.argtypes = []
        query.restype = c.c_int
    if query is None or query() != 3:
        raise InputError('runtime requires directory protocol3; rebuild or install a matching runtime')
    enter=lib.sp_io_directory_enter;leave=lib.sp_io_directory_leave
    enter.argtypes=[c.c_char_p];enter.restype=c.c_int
    leave.argtypes=[];leave.restype=None
    return enter,leave
