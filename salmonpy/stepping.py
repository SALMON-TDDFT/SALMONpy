"""Explicit backend-owned step backups; no MPI initialization or native probing.

Callbacks own numerical state AND side effects. An exception can be recovered
only after every participating rank has returned to the orchestration layer.
"""
from dataclasses import dataclass
from .errors import InputError,RuntimeFailure
from .distributed import _vote_summary

__all__=['StepTarget','StepRecoveryError','guarded_step']


@dataclass(frozen=True,eq=False)
class StepTarget:
    """Local owner with capture(), rollback(token), optional release(token).

    capture is read-only; release(None) must clean/idempotently accept a
    failed capture on that rank. Without release, capture must clean its own
    failed preparation and tokens must need no explicit retirement. Tokens
    may be None and are never copied/transferred. Rollback covers accepted clocks,
    latches, caches and external effects; release only retires backup resources.
    Callbacks may use their solver group, never outer orchestration collectives.
    This declaration does not certify hidden state or unsupported native owners.
    """
    key: str
    owner: object
    capture: object
    rollback: object
    release: object = None

    def __post_init__(self):
        if not isinstance(self.key,str) or not self.key.strip():
            raise InputError('nonempty step target key required')
        if self.owner is None or not callable(self.capture) or not callable(self.rollback):
            raise InputError('step target requires owner and capture/rollback callbacks')
        if self.release is not None and not callable(self.release):
            raise InputError('step target release must be callable')


class StepRecoveryError(RuntimeFailure):
    """Failed protected operation; preservation is established by collective vote.

    original_preserved=False forbids retry. Even when True, cleanup_errors need
    host attention before another transaction can use the affected resources.
    """
    def __init__(self,phase,errors,*,original_preserved,rollback_errors=(),cleanup_errors=()):
        self.phase=phase
        self.errors=tuple(errors)
        self.original_preserved=bool(original_preserved)
        self.rollback_errors=tuple(rollback_errors)
        self.cleanup_errors=tuple(cleanup_errors)
        super().__init__(f'protected step failed during {phase}; original_preserved={self.original_preserved}: '+str(self.errors))


def _error(exc):
    return type(exc).__name__+': '+(str(exc) or '<no message>')


def _vote(context,error):
    if context is None:return (error,) if error else ()
    group = context.solver_comm.gather(error, root=0)
    failures = None
    if context.is_leader:
        local = tuple(e for e in group if e)
        failures = ()
        if _vote_summary(context.leaders, local)[0]:
            outer = context.leaders.allgather(local)
            failures = tuple(e for row in outer for e in row)
    return context.solver_comm.bcast(failures, root=0)


def _admit_targets(context, items, error):
    """Agree errors, group-local callback order and maximum slots in one round."""
    order = None if error else tuple((t.key, t.release is not None) for t in items)
    rows = context.solver_comm.gather((error, order), root=0)
    decision = None
    if context.is_leader:
        local_errors = tuple(e for e, _ in rows if e)
        mismatch = not local_errors and any(keys != rows[0][1] for _, keys in rows)
        details, slots = _vote_summary(context.leaders, local_errors or mismatch, len(items))
        errors = ()
        if details:
            groups = context.leaders.allgather((local_errors, mismatch, len(rows), len(items)))
            errors = tuple(e for group, _, _, _ in groups for e in group)
            if not errors:
                # Preserve the previous rank-ordered error multiplicity.
                errors = tuple('target order/release policy differs inside solver group'
                               for _, bad, size, _ in groups if bad for _ in range(size))
            slots = max(n for _, _, _, n in groups)
        decision = errors, slots
    return context.solver_comm.bcast(decision, root=0)


def guarded_step(operation,targets,*,context=None):
    """Run one operation, or restore all explicit targets on a handled exception.

    With ParallelContext every rank calls with the same local key order inside
    its solver group; different groups may have different counts. Operation and
    callbacks must return quiescently on all ranks. No fallback for missing
    capability, process/MPI/allocation recovery or external-effect inference.
    Result and opaque backups never travel through orchestration communicators.
    """
    error=None;items=()
    try:
        if not callable(operation):raise InputError('callable step operation required')
        items=tuple(targets)
        if any(not isinstance(t,StepTarget) for t in items):raise InputError('explicit StepTarget objects required')
        if len({t.key for t in items})!=len(items) or len({id(t.owner) for t in items})!=len(items):
            raise InputError('step targets must have unique keys and owners')
    except Exception as exc:error=_error(exc)
    if context is None:
        errors, slots = ((error,) if error else ()), len(items)
    else:
        errors, slots = _admit_targets(context, items, error)
    if errors:raise StepRecoveryError('admission',errors,original_preserved=True)
    if slots==0:
        raise StepRecoveryError('admission',('at least one explicit step target required',),original_preserved=True)
    captured=[]

    def retire():
        errors=[]
        for slot in reversed(range(slots)):
            failure=None
            if slot<len(captured):
                t,token=captured[slot]
                try:
                    if t.release is not None:t.release(token)
                except Exception as exc:failure=_error(exc)
            errors.extend(_vote(context,failure))
        return tuple(errors)

    for slot in range(slots):
        error=None
        if slot<len(items):
            t=items[slot]
            try:
                captured.append((t,None))
                captured[-1]=(t,t.capture())
            except Exception as exc:error=_error(exc)
        errors=_vote(context,error)
        if errors:
            cleanup=retire()
            raise StepRecoveryError('capture',errors,original_preserved=True,cleanup_errors=cleanup)
    result=None;error=None;cause=None
    try:result=operation()
    except Exception as exc:error=_error(exc);cause=exc
    errors=_vote(context,error)
    if errors:
        rollback=[]
        for slot in reversed(range(slots)):
            failure=None
            if slot<len(captured):
                t,token=captured[slot]
                try:t.rollback(token)
                except Exception as exc:failure=_error(exc)
            rollback.extend(_vote(context,failure))
        cleanup=retire()
        raise StepRecoveryError('operation',errors,original_preserved=not rollback,
                                rollback_errors=rollback,cleanup_errors=cleanup) from cause
    cleanup=retire()
    if cleanup:raise StepRecoveryError('release',cleanup,original_preserved=False,cleanup_errors=cleanup)
    return result
