"""Diagnostic-only client for one full-k ACE receiver. Never initiates a restore."""
import ctypes as c
from copy import deepcopy
from threading import current_thread

from ace_observer_buffers import decode
from ace_transfer_check import compare

_GRID = (8, 8, 8, 2)
_LAYOUT = {
    "steps": (c.c_int32, 2),
    "factors": (c.c_int64, 2 * 8192),
    "history": (c.c_int64, 2 * 24576),
    "scalars": (c.c_int64, 2),
    "counts": (c.c_int32, 48),
    "stats": (c.c_int64, 64),
}


class HandleTrial:
    """Use around caller-coordinated operations, on the attached owner thread."""

    def __init__(self, owner, trial, reference, donors, *, archive=None):
        self._archive = archive
        self._owner = owner
        self._thread = current_thread()
        self._bound = owner.lib
        self._native = self._bound._lib
        self._route = self._bound.sp_fast_hse_repartition_checkpoint
        token = self._route.token
        if type(token) is not int or not 0 < token < 2**62:
            raise ValueError("invalid handle")
        generation, slot = divmod(token, 2**31)
        if not generation or not slot or type(trial) is not int or not 0 < trial < 2**63:
            raise ValueError("invalid generation, slot or trial")
        self._ticket = (token, trial)
        self._ref = deepcopy(reference)
        self._donors = tuple(donors)
        if len(self._donors) != 1024:
            raise ValueError("expected one donor per grid point and orbital")
        self._buffers = {name: (kind * count)() for name, (kind, count) in _LAYOUT.items()}
        self._begin = self._native.sp_ace_trial_begin
        self._cancel = self._native.sp_ace_trial_cancel
        self._read = self._native.sp_ace_trial_read
        for fn in (self._begin, self._cancel):
            fn.restype = c.c_int
            fn.argtypes = [c.c_int64, c.c_int64]
        self._read.restype = c.c_int
        self._read.argtypes = [c.c_int64, c.c_int64, c.c_int] + [
            c.POINTER(kind) for kind, _ in _LAYOUT.values()
        ]
        self._state = "new"
        self._active = False
        self.report = dict(slot=slot, generation=generation, token=token, trial=trial,
                           comparisons={}, cancellation="not_needed", status="new")

    def _check(self, state):
        if self._state != state or current_thread() is not self._thread:
            raise RuntimeError("wrong diagnostic order or thread")
        if (self._owner.lib is not self._bound or self._bound._lib is not self._native
                or self._bound.sp_fast_hse_repartition_checkpoint is not self._route
                or self._route.token != self._ticket[0]):
            raise RuntimeError("diagnostic owner changed")

    def __enter__(self):
        self._check("new")
        self._state = "closed"
        rc = self._begin(*self._ticket)
        if rc:
            self.report.update(status="begin_failed", code=rc)
            raise RuntimeError(f"diagnostic begin rejected: {rc}")
        self._active = True
        self._state = "await_staged"
        self.report["status"] = "started"
        return self

    def _observe(self, phase):
        self._check("await_staged" if phase == 2 else "await_published")
        self._state = "closed"
        rc = self._read(*self._ticket, phase, *self._buffers.values())
        if rc == 0 and phase == 4:
            self._active = False
        try:
            if rc == 0 and self._archive is not None:
                self._check("closed")
                return self._archive.capture(self._ticket, phase, self._buffers)
            return decode(rc, **self._buffers)
        except ValueError:
            checks = self.report["comparisons"]
            key = "expected_to_staged" if phase == 2 else "expected_to_published"
            checks[key] = compare(self._ref, None, self._donors, _GRID, 8)
            if phase == 4:
                checks["staged_to_published"] = compare(self._candidate, None, self._donors, _GRID, 8)
            raise

    def staged(self):
        self._candidate = self._observe(2)
        result = compare(self._ref, self._candidate, self._donors, _GRID, 8)
        self.report["comparisons"]["expected_to_staged"] = result
        if not result["match"]:
            raise RuntimeError("staged ACE differs")
        self._state = "await_published"
        self.report["status"] = "staged_checked"

    def published(self):
        actual = self._observe(4)
        checks = self.report["comparisons"]
        checks["expected_to_published"] = compare(self._ref, actual, self._donors, _GRID, 8)
        checks["staged_to_published"] = compare(self._candidate, actual, self._donors, _GRID, 8)
        if not checks["expected_to_published"]["match"] or not checks["staged_to_published"]["match"]:
            raise RuntimeError("published ACE differs")
        self._state = "complete"
        self.report["status"] = "verified"

    def __exit__(self, exc_type, exc, tb):
        complete = self._state == "complete"
        self._state = "closed"
        if exc is not None or not complete:
            self.report.update(status="failed", error=str(exc) if exc is not None else "incomplete trial")
        if self._active:
            self._active = False
            try:
                if current_thread() is not self._thread:
                    raise RuntimeError("cancel requires owner thread")
                # Never follow a replaced owner, route or generation during cleanup.
                rc = self._cancel(*self._ticket)
                self.report["cancellation_code"] = rc
                if rc == 13:
                    self.report["cancellation"] = "already_inactive"
                elif rc == 0:
                    self.report["cancellation"] = "cancelled"
                else:
                    raise RuntimeError(f"diagnostic cancellation rejected: {rc}")
            except Exception as cleanup:
                self.report.update(cancellation="unconfirmed", cancellation_error=str(cleanup))
                if exc is None:
                    raise
        if exc is None and not complete:
            raise RuntimeError("incomplete trial")
