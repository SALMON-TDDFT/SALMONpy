"""Process-local retention for uncertain HSE releases (main-thread only)."""

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import secrets

from ._hse_allocation_record import check_binding, resource_binding
from .errors import InputError, RuntimeFailure


_required = ContextVar("hse_supervision_required", default=False)


@contextmanager
def supervised_allocations():
    """Require managed HSE calls in this execution context on each participant."""
    token = _required.set(True)
    try:
        yield
    finally:
        _required.reset(token)


def _supervision_required(backend=None):
    return _required.get() or getattr(backend, "_hse_required", False)


def _check_supervision(backend):
    if _supervision_required(backend) and not getattr(backend, "_hse_managed", False):
        raise InputError("HSE supervision required: unmanaged allocation rejected")


class _Quarantine:
    def __init__(self):
        self._held = {}

    def hold(self, owner, pool, phase, error):
        # Keep the actual owner and allocation pool alive, never the traceback.
        # No automatic eviction: neither GC nor another close proves release.
        key = (id(owner), phase)
        if key not in self._held:
            try:
                reason = str(error)
            except Exception:
                reason = "<unavailable>"
            self._held[key] = (owner, pool, phase, type(error).__name__, reason)

    def check(self, pool):
        for _, held, phase, _, _ in self._held.values():
            if held is pool:
                raise InputError("HSE allocation pool quarantined at " + phase)

    def report(self):
        return tuple(dict(owner_id=id(owner), pool_id=id(pool), kind=type(owner).__name__,
                          handle=getattr(owner, "handle", None), phase=phase, error=error, reason=reason)
                     for owner, pool, phase, error, reason in self._held.values())


_quarantine = _Quarantine()


def quarantined_resources():
    """Return detached diagnostic snapshots, never references to native owners."""
    return _quarantine.report()


class _AllocationGroup:
    """One identity per local allocation table, shared by its registered models."""

    def __init__(self, native, manager=None):
        context = getattr(native, "context", None)
        self.size = getattr(getattr(context, "solver_comm", None), "size", None)
        # A backend can outlive both the registries and their attachments.
        # Retain only the digest on it, never references to old participants.
        self.manager = manager
        self.supervised = getattr(manager, "_hse_managed", False)
        self.required = _supervision_required(manager)
        self.resource_dir = getattr(manager, "_hse_resource_dir", None)
        self.binding = resource_binding(manager, context)
        self.record = getattr(manager, "_hse_allocation_record", None)
        self.attachment = native
        self.member = secrets.token_bytes(16)
        self.roster = None

    @property
    def pinned(self):
        return getattr(self.attachment, "_hse_allocation_roster", None)

    @property
    def managed_roster(self):
        return getattr(self.manager, "_hse_managed_roster", None)

    def unpack(self, replies, comm):
        members, baselines, values, pins, managed, resources = zip(*replies, strict=True)
        bindings, resources, directories, supervised, required = zip(*resources, strict=True)
        if any(required) and not all(supervised):
            missing = [i for i, value in enumerate(supervised) if not value]
            raise RuntimeFailure(f"HSE supervision required: unmanaged allocation rejected at ranks {missing}")
        if any(supervised) and not all(supervised):
            raise RuntimeFailure("HSE allocation supervision differs across ranks")
        if len(set(directories)) != 1:
            missing = [i for i, directory in enumerate(directories) if directory is None]
            if missing:
                raise RuntimeFailure(f"supervisor resource_dir missing at ranks {missing}")
            raise RuntimeFailure("HSE supervisor resource directories differ")
        if any(supervised) and not any(directories) and not any(resources) and not any(bindings):
            raise RuntimeFailure("supervised HSE allocation identity unavailable: no work root or record")
        if self.resource_dir is not None and self.binding is None:
            raise RuntimeFailure(f"HSE work root unavailable for {self.resource_dir}")
        if len(set(bindings)) != 1:
            raise RuntimeFailure("HSE allocation resource groups differ")
        first = all(b is None for b in baselines)
        if any(type(m) is not bytes or len(m) != 16 for m in members):
            raise RuntimeFailure("invalid HSE participant identity")
        if len(set(members)) != self.size or self.member not in members:
            raise RuntimeFailure("HSE membership changed: missing or duplicate participant")
        # Exchange the attachment evidence too, so one surviving table record
        # is sufficient for every newcomer to reject the same request.
        current = hashlib.sha256(b"".join(members)).digest()
        pinned_mismatch = any(pin is not None and pin != current for pin in (*pins, self.pinned))
        if pinned_mismatch:
            reason = "attachment roster mismatch"
        elif any(d is not None and d != current for d in (*managed, self.managed_roster)):
            reason = "resource manager roster mismatch"
        elif any(b is not None and b != current for b in (*baselines, self.roster)):
            reason = "ordered participant identities differ"
        else:
            reason = None
        if reason:
            missing = [i for i, baseline in enumerate(baselines) if baseline is None]
            raise RuntimeFailure(f"HSE membership changed: {reason}"
                                 f"; ranks without prior roster: {missing}")
        if first and self.binding is not None:
            error = None
            try:
                check_binding(self.binding, resources, self.record, self.resource_dir, supervised=any(supervised))
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                if self.resource_dir is not None:
                    error = f"resource {self.resource_dir}: {error}"
            errors = comm.allgather(error)
            if len(errors) != self.size:
                raise RuntimeFailure(f"HSE binding vote received {len(errors)} replies, expected {self.size}")
            if any(errors):
                reasons = dict.fromkeys(e for e in errors if e)
                raise RuntimeFailure("HSE resource binding failed: " + "; ".join(reasons))
        if len(set(resources)) != 1:
            raise RuntimeFailure("HSE resource record selections differ")
        if self.record is not None and first:
            # Vote before publishing any in-memory baseline. A failed read on
            # one participant must also stop peers with readable records.
            error = None
            try:
                self.record.verify(current)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            errors = comm.allgather(error)
            if len(errors) != self.size or any(errors):
                raise RuntimeFailure(f"HSE resource {resources[0]} admission failed: {errors}")
        if self.manager is not None and self.managed_roster is None:
            self.manager._hse_managed_roster = current
        if self.pinned is None:
            self.attachment._hse_allocation_roster = current
        self.roster = current
        return list(values)


class _AllocationComm:
    """Protect allocation votes even if the only veto holder has left."""

    def __init__(self, comm, pool, group):
        self.comm = comm
        self.pool = pool
        self.group = group
        self.expected = group.size

    def allgather(self, value):
        try:
            if self.expected is None or self.expected < 1:
                raise RuntimeFailure("original HSE group size unavailable")
            size = self.comm.size
            if size != self.expected:
                raise RuntimeFailure(f"group size {size}, expected {self.expected}")
            record = self.group.record
            selection = (self.group.binding, str(record.directory) if record is not None else None,
                         self.group.resource_dir, self.group.supervised,
                         self.group.required or _required.get())
            replies = self.comm.allgather((self.group.member, self.group.roster,
                                           value, self.group.pinned, self.group.managed_roster,
                                           selection))
            if len(replies) != self.expected:
                raise RuntimeFailure(f"received {len(replies)} replies, expected {self.expected}")
            return self.group.unpack(replies, self.comm)
        except Exception as exc:
            _quarantine.hold(self.pool, self.pool, "allocation_agreement_unknown", exc)
            raise RuntimeFailure(f"HSE allocation agreement failed: {exc}") from exc
