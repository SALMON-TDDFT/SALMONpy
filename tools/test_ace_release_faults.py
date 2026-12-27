"""Post-effect failures on disposable mock contexts only. No runtime attachment."""
import ctypes as c
from functools import partial
from types import SimpleNamespace as NS

from ace_failure_guards import guards
from test_ace_collective_abi import isolated_receivers
from test_ace_publication_abi import exercise, publication_tail, snapshot


class InjectedFailure(RuntimeError):
    pass


def release_cases(path, digest, tiles, reference, owners):
    publish, _ = publication_tail()
    results = {}
    for fault in ("discard_status", "discard_exception", "close_status", "close_exception",
                  "close_vote", "lease_removed", "detached", "detach_unknown", "close_pre_status", "peer_status"):
        with isolated_receivers(path, digest) as libs:
            result = exercise(publish, libs, tiles, reference, owners, "10", "before",
                              teardown=partial(check_release, fault))
            results[fault] = result["release"]
    return results


def check_release(fault, api, libs, candidates):
    methods = guards(api.InputError, api.RuntimeFailure)
    # Point 10 failed before publication, 11 was skipped, 20 was installed.
    candidate = candidates["10"]
    state = candidate.owner
    lib = libs["10"]
    siblings = {p: snapshot(libs[p]) for p in ("11", "20")}
    count, pending, old = snapshot(lib)
    if not pending or count != 1 or candidate.finished:
        raise AssertionError("expected pending candidate after partial publication")
    for fn in (lib.mock_close, lib.mock_released, lib.mock_discard):
        fn.argtypes = []
        fn.restype = c.c_int
    calls = []
    effects = []
    injected = False

    def fail_at(where):
        nonlocal injected
        if not injected and where == fault:
            injected = True
            raise InjectedFailure(where)

    def gather(code):
        nonlocal injected
        fail_at("close_vote")
        if fault == "peer_status":
            injected = True
            return [code, 11]
        return [code]

    attachment = NS(closed=False, context=NS(solver_comm=NS(allgather=gather)), _live=lambda: None)

    def detach():
        calls.append("detach")
        if attachment.closed:
            raise AssertionError("double detach")
        effects.append("detach")
        fail_at("detach_unknown")
        attachment.closed = True
        fail_at("detached")

    attachment.close = detach
    model = methods.model.__new__(methods.model)
    model._native = attachment
    model._attempted = True
    model.closed = False
    # An isolated last-user attachment lets us probe the final lease transition.
    model._states = {state}
    state._native = methods.lease(model)
    state._native.state = state
    state.initialized = True
    state.closed = state.failed = False
    state.lib = NS(sp_fast_hse_close=lib.mock_close)
    model.close()
    original_detach = model._detach_if_unused

    def detach_if_unused():
        fail_at("lease_removed")
        original_detach()

    model._detach_if_unused = detach_if_unused

    def call(fn, *args):
        nonlocal injected
        state._native._live()
        if fn is candidate.fn and args == (b"", 4):
            op = "discard"
            existed = snapshot(lib)[1]
            code = lib.mock_discard()
            if not code and existed and not snapshot(lib)[1]:
                effects.append(op)
        elif fn is lib.mock_close and not args:
            op = "close"
            if "close" in calls:
                raise AssertionError("repeated native close")
            if fault == "close_pre_status":
                calls.append(op)
                injected = True
                return 11
            code = lib.mock_close()
            if not code:
                effects.append(op)
        else:
            raise AssertionError("unexpected call")
        calls.append(op)
        if not code and not injected:
            fail_at(op + "_exception")
            if fault == op + "_status":
                injected = True
                return 11
        return code

    def observe():
        released = bool(lib.mock_released())
        if not released and snapshot(lib) != (count, False, old):
            raise AssertionError("live state changed during discard")
        return dict(native_released=released, state_closed=state.closed, state_failed=state.failed,
                    phase=getattr(state, "_close_phase", "open"),
                    lease_phase=state._native._release_phase,
                    detach_phase=getattr(model, "_detach_phase", "attached"),
                    reserved=state._restore_candidate is candidate, finished=candidate.finished,
                    lease_closed=state._native.closed, registered=state in model._states,
                    attachment_closed=attachment.closed, calls=list(calls), effects=list(effects))

    state._call = call
    discard_fault = fault.startswith("discard")
    if not discard_fault:
        candidate.discard()
    operation = candidate.discard if discard_fault else partial(methods.close_state, state)

    def probe():
        try:
            operation()
        except (InjectedFailure, api.RuntimeFailure) as exc:
            return str(exc)
        return None

    failure = probe()
    first = observe()
    if not injected or not failure:
        raise AssertionError((fault, first))
    retry_error = probe()
    second = observe()
    if discard_fault:
        if retry_error or not first["reserved"] or second["reserved"] or not second["finished"]:
            raise AssertionError(second)
        methods.close_state(state)
    elif fault == "lease_removed":
        if (first["phase"] != "detach_pending" or first["registered"] or first["attachment_closed"]
                or retry_error or not second["state_closed"] or not second["attachment_closed"]
                or second["phase"] != "closed" or calls != ["discard", "close", "detach"]):
            raise AssertionError((first, second))
    else:
        phase = {
            "close_pre_status": "close_agreement_unknown",
            "close_status": "close_agreement_unknown",
            "close_exception": "native_close_unknown",
            "close_vote": "close_agreement_unknown",
            "peer_status": "close_agreement_unknown",
            "detached": "detached_with_error",
            "detach_unknown": "detach_unknown",
        }[fault]
        if (not retry_error or phase not in retry_error or first["phase"] != phase
                or first != second or not second["state_failed"] or second["state_closed"]
                or second["native_released"] != (fault != "close_pre_status")
                or second["registered"] != fault.startswith(("close_", "peer_"))):
            raise AssertionError((fault, first, second))
        if fault in ("detached", "detach_unknown"):
            try:
                model.close()
            except api.RuntimeFailure as exc:
                if phase not in str(exc):
                    raise
            else:
                raise AssertionError("uncertain model detach was silently accepted")
            if observe() != second:
                raise AssertionError("repeated model detach")
    held = [r for r in methods.quarantine.report() if r["pool_id"] == id(attachment)]
    expected = {} if discard_fault or fault == "lease_removed" else {id(state): phase}
    if fault in ("detached", "detach_unknown"):
        expected[id(model)] = phase
    if {r["owner_id"]: r["phase"] for r in held} != expected:
        raise AssertionError((fault, held))
    try:
        methods.quarantine.check(attachment)
    except api.InputError:
        if not expected:
            raise
    else:
        if expected:
            raise AssertionError("uncertain allocation pool was admitted")
    if any(snapshot(libs[p]) != value for p, value in siblings.items()):
        raise AssertionError("other point changed")
    if len(effects) != len(set(effects)):
        raise AssertionError("duplicate release effect")
    # Record the production outcome before disposing of the isolated test doubles.
    result = dict(failure=failure, first=first, retry_error=retry_error, retry=second,
                  repeated_calls=sorted({op for op in second["calls"] if second["calls"].count(op)>1}),
                  duplicate_effects=False, siblings_unchanged=True)
    # No production retry: dispose of known, still allocated test doubles only.
    if fault == "close_pre_status" and lib.mock_close():
        raise AssertionError("fixture teardown")
    if "detach" not in effects:
        detach()
    for p in siblings:
        other = libs[p]
        other.mock_close.argtypes = []
        other.mock_close.restype = c.c_int
        if other.mock_close():
            raise AssertionError("fixture teardown")
    return result
