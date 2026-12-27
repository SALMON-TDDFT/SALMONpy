"""Offline model of a field group and two single-rank electronic groups.

No solver imports. Each generator can advance only through a matching vote
from every participant, including ranks with no component in the current slot.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Plan:
    trial: int
    observer: tuple  # (world rank, point) or () for the ordinary path


SCHEDULE = (("field",), ("10", "11"), ("20",))


def _rank(rank, plan, actions):
    local = SCHEDULE[rank]
    slots = max(map(len, SCHEDULE))

    def attempt(op, component):
        try:
            actions(rank, op, component)
        except Exception as exc:
            return str(exc) or type(exc).__name__
        return None

    def cleanup(last):
        failed = False
        for slot in range(last, -1, -1):
            err = attempt("discard", local[slot]) if slot < len(local) else None
            errors = yield ("discard", slot, err)
            failed |= bool(errors)
        return "cleanup_failed" if failed else "discarded"

    plans = yield ("policy", None, plan)
    if any(p != plan for p in plans):
        return "policy_mismatch"
    targets = {(r, point) for r, points in enumerate(SCHEDULE) for point in points if point != "field"}
    if plan.observer and (plan.observer not in targets or type(plan.trial) is not int or plan.trial <= 0):
        return "invalid_plan"

    for slot in range(slots):
        err = None
        if slot < len(local):
            point = local[slot]
            err = attempt("stage", point)
            if err is None and (rank, point) == plan.observer:
                err = attempt("read_staged", point)
        errors = yield ("stage", slot, err)
        if errors:
            return (yield from cleanup(slot))

    errors = yield ("ready", None, attempt("prepare_bundle", None))
    if errors:
        return (yield from cleanup(slots - 1))
    yield ("holder_published", None, None)
    for point in local:
        err = attempt("publish", point)
        if err is not None:
            break
    errors = yield ("publish", None, err)
    if errors:
        return "publication_unknown_or_partial"
    if plan.observer:
        err = None
        if rank == plan.observer[0]:
            err = attempt("read_published", plan.observer[1])
        errors = yield ("postcheck", None, err)
        if errors:
            return "postcheck_failed"
    return "complete"


def simulate_votes(plans, actions):
    """Drive all ranks in lockstep. Reject missing ranks or diverging vote order."""
    if len(plans) != len(SCHEDULE):
        raise ValueError("missing or extra participant")
    ranks = [_rank(i, plan, actions) for i, plan in enumerate(plans)]
    votes = []
    answer = None
    while True:
        requests = []
        done = []
        for participant in ranks:
            try:
                requests.append(participant.send(answer))
            except StopIteration as stop:
                done.append(stop.value)
        if done:
            if requests or len(set(done)) != 1:
                raise RuntimeError("participants diverged")
            return dict(status=done[0], votes=votes)
        phase, slot, _ = requests[0]
        if any(row[:2] != (phase, slot) for row in requests):
            raise RuntimeError("collective order mismatch")
        answer = [row[2] for row in requests]
        errors = {}
        if phase != "policy":
            errors = {i: reason for i, reason in enumerate(answer) if reason is not None}
            answer = errors
        votes.append(dict(phase=phase, slot=slot, participants=len(requests), errors=errors))
