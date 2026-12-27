"""Private same-lifetime native candidate protocol; not a reentrant solver ABI.

Hosts pause evolution, stage on every solver group, vote globally, then publish.
Only numerical payloads are detached; initialized resource handles stay live.
"""
import ctypes as c
import os
from .errors import InputError, RuntimeFailure


class NativeRestoreCandidate:
    """One detached numerical candidate for an initialized native owner.

    Construct before staging so discard() can release partial preparation too.
    No checkpoint file is accessed by publish(). Python-side counters/arrays are
    owned by the coordinator and must be prepared before the global ready vote.
    """
    def __init__(self, owner, symbol, path, *, expected_endpoint=None):
        if getattr(owner, "_close_phase", "open") != "open":
            raise InputError("checkpoint owner is closing or closed")
        self.expected_endpoint = expected_endpoint
        if expected_endpoint is not None:
            self.endpoint = getattr(owner.lib, 'sp_fast_hse_pending_endpoint_v2', None)
            if self.endpoint is None:
                raise InputError('protected HSE restore requires staged endpoint support; rebuild the native library')
            self.endpoint.argtypes = [c.POINTER(c.c_int), c.POINTER(c.c_double), c.POINTER(c.c_double)]
            self.endpoint.restype = c.c_int
        self.owner = owner
        self.path = os.fsencode(path)
        self.ready = False
        self.finished = False
        self.reserved = False
        probe = getattr(owner.lib, symbol+'_protocol', None)
        if probe is None:
            raise InputError('native runtime lacks isolated checkpoint candidates; rebuild explicitly')
        probe.argtypes = []
        probe.restype = c.c_int
        expected_protocol = {'sp_tddft_repartition_checkpoint': 2,
                             'sp_fast_hse_repartition_checkpoint': 6}.get(symbol, 1)
        if probe() != expected_protocol:
            raise InputError('unsupported native checkpoint candidate protocol')
        self.fn = getattr(owner.lib, symbol)
        if symbol in ('sp_eh_checkpoint','sp_eh_spatial_checkpoint'):
            from .api import _bind_field_operations
            _bind_field_operations(owner.lib,(symbol,))
        else:
            self.fn.argtypes = [c.c_char_p, c.c_int]
            self.fn.restype = c.c_int

    def stage(self):
        if self.ready or self.finished:
            raise InputError('candidate already staged or retired')
        if getattr(self.owner, "_close_phase", "open") != "open":
            raise InputError("checkpoint owner is closing or closed")
        if getattr(self.owner, '_step_guard', None) is not None:
            raise InputError('cannot stage checkpoint during a protected native step')
        if getattr(self.owner, "_restore_candidate", None) is not None:
            raise InputError("one pending candidate per native lifetime")
        self.owner._restore_candidate = self
        self.reserved = True
        code = self.owner._call(self.fn, self.path, 2)
        if code:
            raise RuntimeFailure('native candidate stage rejected: '+str(code))
        if self.expected_endpoint is not None:
            expected_step, expected_A, expected_J = self.expected_endpoint
            step = c.c_int(-1)
            A = (c.c_double * 3)()
            J = (c.c_double * 3)()
            code = self.owner._call(self.endpoint, c.byref(step), A, J)
            if code or step.value != expected_step or tuple(A) != tuple(expected_A):
                raise RuntimeFailure('staged HSE step or A/c differs from checkpoint record')
            # Step zero has no generated RT current sample.
            current = self.owner.initial_current if step.value == 0 else J
            if tuple(current) != tuple(expected_J):
                raise RuntimeFailure('staged HSE current differs from checkpoint record')
        self.ready = True
        return self

    def discard(self):
        if self.finished or not self.reserved:
            return
        code = self.owner._call(self.fn, b'', 4)
        if code:
            raise RuntimeFailure('native candidate discard failed: '+str(code))
        self.finished = True
        self.owner._restore_candidate = None

    def publish(self):
        if not self.ready or self.finished:
            raise InputError('prepared native candidate required')
        # A failed call may already have installed the payload. Consume readiness
        # before entering native code, but retain the reservation on failure.
        self.ready = False
        code = self.owner._call(self.fn, b'', 3)
        if code:
            raise RuntimeFailure('native candidate publication violated prepared-state contract: '+str(code))
        self.finished = True
        self.owner._restore_candidate = None
