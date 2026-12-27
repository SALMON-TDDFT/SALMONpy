"""Common fixed-step velocity-gauge interface for external electron solvers.

The adapter owns process launch, transport, deadlines and physical unit
conversion. All records crossing this interface use atomic units, Cartesian
A/c and physical charge-current density. One independent worker per point.
"""
from dataclasses import dataclass
import math
from typing import Protocol

from .material_response import MaterialBinding, _response_timing


def _vector(values):
    result = tuple(float(value) for value in values)
    if len(result) != 3 or not all(map(math.isfinite, result)):
        raise ValueError('expected a finite Cartesian three-vector')
    return result


@dataclass(frozen=True)
class InitialResponse:
    dt: float
    last_step: int
    time: float
    current: tuple


@dataclass(frozen=True)
class EndpointRequest:
    step: int
    start: float
    end: float
    A_start: tuple
    A_end: tuple


@dataclass(frozen=True)
class EndpointResponse:
    step: int
    start: float
    end: float
    current: tuple


@dataclass(frozen=True)
class Completion:
    step: int
    exit_code: int


class ExternalWorker(Protocol):
    """Adapter contract; deadlines must cover blocking I/O and exit wait.

    initialize must establish a zero initial A/c and return its physical J0.
    close must stop/reap the worker and unblock any outstanding transport I/O.
    """

    def initialize(self, timeout: float) -> InitialResponse: ...
    def advance(self, request: EndpointRequest, timeout: float) -> EndpointResponse: ...
    def finish(self, timeout: float) -> Completion: ...
    def close(self) -> None: ...


class ExternalResponseState:
    """Accept each endpoint exactly once; invalidate the worker on any failure."""

    def __init__(self, worker: ExternalWorker, *, dt, timeout=120., integrator='external endpoint charge current'):
        self._worker = worker
        self._closed = False
        self._step = 0
        self._A = (0., 0., 0.)
        try:
            if not math.isfinite(dt) or dt <= 0 or not math.isfinite(timeout) or timeout <= 0:
                raise ValueError('positive finite dt and timeout required')
            self.dt = dt
            self._timeout = timeout
            self.timing = _response_timing(dt, integrator)
            initial = worker.initialize(timeout)
            if (not isinstance(initial, InitialResponse) or initial.dt != dt or initial.time != 0.
                    or type(initial.last_step) is not int or initial.last_step < 1
                    or not math.isfinite(initial.last_step * dt)):
                raise ValueError('external initial response contract mismatch')
            self._last_step = initial.last_step
            self._initial_current = _vector(initial.current)
            self._current = self._initial_current
        except BaseException as error:
            self._close_failed(error)
            raise

    @property
    def initial_current(self):
        return self._initial_current

    @property
    def current(self):
        return self._current

    @property
    def accepted_step(self):
        return self._step

    def step(self, A):
        if self._closed:
            raise RuntimeError('external worker is unavailable')
        try:
            step = self._step + 1
            if step > self._last_step:
                raise RuntimeError('external worker interval budget exhausted')
            request = EndpointRequest(step, self._step*self.dt, step*self.dt, self._A, _vector(A))
            reply = self._worker.advance(request, self._timeout)
            if (not isinstance(reply, EndpointResponse) or type(reply.step) is not int
                    or reply.step != step or reply.start != request.start or reply.end != request.end):
                raise ValueError('external endpoint interval or time mismatch')
            current = _vector(reply.current)
            if step == self._last_step:
                done = self._worker.finish(self._timeout)
                if not isinstance(done, Completion) or type(done.step) is not int or done.step != step:
                    raise ValueError('external completion interval mismatch')
                if type(done.exit_code) is not int or done.exit_code != 0:
                    raise RuntimeError('external worker exited abnormally')
        except BaseException as error:
            self._close_failed(error)
            raise
        self._step = step
        self._A = request.A_end
        self._current = current
        return current

    def _close_failed(self, error):
        try:
            self.close()
        except Exception as cleanup:
            if hasattr(error, 'add_note'):
                error.add_note(f'external worker cleanup failed: {cleanup}')

    def close(self):
        if not self._closed:
            self._closed = True
            self._worker.close()


@dataclass(frozen=True)
class _Provider:
    factory: object
    identity: str

    def prepare(self, context):
        return self.factory


@dataclass(frozen=True)
class ExternalResponseBackend:
    identity: str
    timeout: float = 120.
    integrator: str = 'external endpoint charge current'
    execution = 'leader_only'
    reduction = 'leader'
    supported_group_sizes = (1,)

    def create_state(self, initial, point_id, dt, context):
        if context is not None and context.solver_comm.size != 1:
            raise ValueError('external worker requires a one-rank material group')
        if not math.isfinite(dt) or dt <= 0 or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('positive finite dt and timeout required')
        return ExternalResponseState(initial(point_id), dt=dt, timeout=self.timeout, integrator=self.integrator)


def bind_external(*, key, identity, backend_identity, worker_factory, timeout=120., integrator='external endpoint charge current'):
    """Bind a fresh worker per point to the existing MaterialBinding contract.

    identity names the fixed model/input/runtime; backend_identity identifies
    the adapter/protocol version. Preparing this binding launches no worker.
    """
    if (any(not isinstance(v, str) or not v.strip() for v in (key, identity, backend_identity, integrator))
            or not callable(worker_factory) or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError('stable identities, worker factory and positive timeout required')
    return MaterialBinding(key, _Provider(worker_factory, identity), ExternalResponseBackend(backend_identity, timeout, integrator))
