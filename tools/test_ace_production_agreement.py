"""Exercise the production candidate coordinator on in-memory tokens only."""
import ast
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import threading
from types import MappingProxyType, SimpleNamespace
import unittest

from ace_vote_model import SCHEDULE


def production():
    root = Path(__file__).resolve().parents[1] / "salmonpy"
    env = dict(Mapping=Mapping, MappingProxyType=MappingProxyType, threading=threading)
    hashes = {}
    for filename, names in (
        ("errors.py", ("SalmonpyError", "InputError", "RuntimeFailure")),
        ("checkpointing.py", ("_text", "_point_key", "AtomicRestoreError",
                              "CheckpointState", "_restore_candidates")),
    ):
        path = root / filename
        text = path.read_text(encoding="utf-8")
        nodes = ast.parse(text).body
        for name in names:
            node, = [n for n in nodes if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name]
            source = ast.get_source_segment(text, node)
            hashes[name] = sha256(source.encode()).hexdigest()
            exec(compile(source, str(path), "exec"), env)
    return SimpleNamespace(**env), hashes


class Gather:
    """A real rendezvous per round. No scripted peer decisions."""
    def __init__(self, size):
        self.size = size
        self.rows = {}
        self.lock = threading.Lock()
        self.barrier = threading.Barrier(size, timeout=5)

    def endpoint(self, rank):
        turn = 0

        def allgather(value):
            nonlocal turn
            with self.lock:
                row = self.rows.setdefault(turn, {})
                row[rank] = value
            self.barrier.wait()
            turn += 1
            return [row[i] for i in range(self.size)]

        return allgather


def run_case(api, fault):
    size = len(SCHEDULE)
    comm = Gather(size)
    groups = [dict(role="field" if local == ("field",) else "material", ranks=[rank],
                   point_ids=[] if local == ("field",) else list(local))
              for rank, local in enumerate(SCHEDULE)]
    record = dict(groups=groups)
    slots = max(map(len, SCHEDULE))

    def participant(rank):
        local = SCHEDULE[rank]
        original = {p: ("old", rank, p) for p in local}
        tokens = {p: ("new", rank, p) for p in local}
        live = (api.CheckpointState(field=original["field"]) if rank == 0
                else api.CheckpointState(states=original))
        initial = live._current
        events = []

        def stage(p):
            events.append(("stage", p))
            if (p, fault) in {("field", "field"), ("20", "peer"), ("11", "late"),
                              ("11", "cleanup"), ("10", "both"), ("20", "both")}:
                raise ValueError("rejected " + p)
            if p == "20" and fault == "alias":
                return original[p]
            if p == "11" and fault == "ready":
                # Inject a changed holder to exercise the final local readiness check.
                live._current = (None, MappingProxyType({}))
            return tokens[p]

        def discard(p, token):
            events.append(("discard", p))
            if token is not None and token is not tokens[p]:
                raise AssertionError("foreign token")
            if fault == "cleanup" and p == "20":
                raise RuntimeError("discard 20 failed")

        schedule = [(p, lambda p=p: stage(p)) for p in local]
        cleanup = [lambda value, p=p: discard(p, value) for p in local]
        busy = fault == "busy" and rank == 2
        if busy:
            live._lock.acquire()
        error = None
        failures = ()
        try:
            result = api._restore_candidates(comm.endpoint(rank), rank, record, groups[rank],
                                             schedule, cleanup, live, slots)
            if result["previous"]["states"] is not initial[1] or result["previous"]["field"] is not initial[0]:
                raise AssertionError("wrong previous holder")
        except (api.InputError, api.AtomicRestoreError) as exc:
            error = str(exc)
            failures = getattr(exc, "cleanup_errors", ())
        finally:
            if busy:
                live._lock.release()
        if live._lock.locked():
            raise AssertionError("reservation leaked")
        current = {"field": live.field} if rank == 0 else dict(live.states)
        expected = original if fault else tokens
        if current.keys() != expected.keys() or any(current[p] is not expected[p] for p in local):
            raise AssertionError((fault, rank, current))
        if (live._current is initial) != bool(fault):
            raise AssertionError("holder identity")
        return dict(rank=rank, events=events, error=error, cleanup_errors=failures,
                    original_preserved=live._current is initial, current=current)

    with ThreadPoolExecutor(max_workers=size) as pool:
        ranks = list(pool.map(participant, range(size)))
    rows = [[row[r] for r in range(size)] for row in comm.rows.values()]
    return dict(ranks=ranks, rounds=rows)


class ProductionAgreement(unittest.TestCase):
    def test_collective(self):
        api, hashes = production()
        cases = {}
        for fault, rounds, failed in (
            ("", 6, []), ("busy", 1, [2]), ("field", 4, [0]), ("peer", 4, [2]),
            ("both", 4, [1, 2]), ("alias", 4, [2]), ("late", 6, [1]),
            ("cleanup", 6, [1]), ("ready", 7, [1]),
        ):
            with self.subTest(fault=fault):
                case = run_case(api, fault)
                cases[fault or "success"] = case
                rows = case["rounds"]
                self.assertEqual(len(rows), rounds)
                self.assertEqual(len({r["error"] for r in case["ranks"]}), 1)
                if fault:
                    index = 0 if fault == "busy" else 4 if fault == "ready" else 3 if rounds == 6 else 2
                    self.assertEqual([i for i, v in enumerate(rows[index])
                                      if (v[2] if isinstance(v, tuple) else v)], failed)
                for rank, result in enumerate(case["ranks"]):
                    self.assertEqual(bool(result["error"]), bool(fault))
                    local = SCHEDULE[rank]
                    attempted = () if fault == "busy" else local[:1] if rounds == 4 else local
                    events = [("stage", p) for p in attempted]
                    if fault:
                        events.extend(("discard", p) for p in reversed(attempted))
                    self.assertEqual(result["events"], events)
                    errors = ((2, "20", "RuntimeError: discard 20 failed"),) if fault == "cleanup" else ()
                    self.assertEqual(result["cleanup_errors"], errors)
        self.report = dict(source_sha256=hashes, cases=cases)


class CandidateAgreement:
    """Keep the same production holders through all trials of one ABI suite."""

    def __init__(self, publication=None):
        self.publication = publication
        self.api, self.hashes = production()
        self.groups = []
        self.holders = []
        for rank, local in enumerate(SCHEDULE):
            field = local == ("field",)
            self.groups.append(dict(role="field" if field else "material", ranks=[rank],
                                    point_ids=[] if field else list(local)))
            self.holders.append(self.api.CheckpointState(
                field=object() if field else None,
                states={} if field else {p: object() for p in local}))

    def __call__(self, plans, act):
        plan = plans[0]
        if len(plans) != len(SCHEDULE) or any(p != plan for p in plans):
            raise ValueError("expected a shared trial")
        size = len(plans)
        comm = Gather(size)
        slots = max(map(len, SCHEDULE))
        original = [holder._current for holder in self.holders]

        def participant(rank):
            local = SCHEDULE[rank]
            live = self.holders[rank]
            candidates = {}
            attempted = []
            discarded = []

            def stage(point):
                attempted.append(point)
                value = act(rank, "stage", point)
                if plan.observer == (rank, point):
                    act(rank, "read_staged", point)
                candidates[point] = value
                return value

            def discard(point, value):
                if value is not candidates.get(point):
                    raise AssertionError("foreign discard")
                discarded.append(point)
                act(rank, "discard", point)

            schedule = [(p, lambda p=p: stage(p)) for p in local]
            cleanup = [lambda value, p=p: discard(p, value) for p in local]
            try:
                self.api._restore_candidates(comm.endpoint(rank), rank, {"groups": self.groups},
                                             self.groups[rank], schedule, cleanup, live, slots)
            except self.api.AtomicRestoreError as exc:
                if (exc.cleanup_errors or live._current is not original[rank]
                        or discarded != attempted[::-1]):
                    raise AssertionError((rank, attempted, discarded, exc.cleanup_errors)) from exc
                return str(exc)
            if discarded or live._current is original[rank]:
                raise AssertionError("unexpected holder after agreement")
            for point in local:
                selected = live.field if point == "field" else live.states[point]
                if selected is not candidates[point]:
                    raise AssertionError("wrong candidate selected")
            return None

        # Keep the diagnostic HandleTrial on its creating thread.
        main = plan.observer[0]
        with ThreadPoolExecutor(max_workers=size-1) as pool:
            peers = {r: pool.submit(participant, r) for r in range(size) if r != main}
            errors = {main: participant(main)}
            errors.update({r: job.result() for r, job in peers.items()})
        if len(set(errors.values())) != 1 or any(h._lock.locked() for h in self.holders):
            raise AssertionError(("agreement diverged or lock retained", errors))
        rows = [[row[r] for r in range(size)] for row in comm.rows.values()]
        rejected = errors[main] is not None
        failed_slot = next((i for i in range(slots) if any(v[2] for v in rows[2+i])), None)
        if rejected != (failed_slot is not None):
            raise AssertionError(errors)
        stages = slots if failed_slot is None else failed_slot + 1
        phases = ["reserve", "initialize"] + ["stage"] * stages
        phases += ["discard"] * stages if rejected else ["ready", "holder_published"]
        if len(rows) != len(phases):
            raise AssertionError("unexpected collective count")
        votes = []
        for phase, row in zip(phases, rows):
            failures = {}
            if phase in ("stage", "discard"):
                failures = {r: msg.removeprefix("RuntimeError: ") for r, _, msg in row if msg}
            votes.append(dict(phase=phase, participants=len(row), errors=failures))
        # No native publication unless every holder selected its own candidate.
        if not rejected and self.publication is not None:
            return self.publication(self.api, plan, act, rows)
        if not rejected:
            for rank, local in enumerate(SCHEDULE):
                for point in local:
                    act(rank, "publish", point)
            act(main, "read_published", plan.observer[1])
        return dict(status="discarded" if rejected else "complete", votes=votes,
                    rounds=rows, rank_errors=errors, source_sha256=self.hashes)


if __name__ == "__main__":
    test = ProductionAgreement("test_collective")
    test.debug()
    print(json.dumps(test.report, indent=2))
