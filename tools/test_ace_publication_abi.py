"""Manual post-agreement test with isolated receivers and no checkpoint I/O."""
import ast
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS

from ace_failure_guards import electronic_candidate, guards, probe_candidate, probe_session
from ace_handle_trial import HandleTrial
from ace_observer_buffers import decode
from ace_vote_model import Plan, SCHEDULE
from test_ace_collective_abi import isolated_receivers, tagged_sample
from test_ace_production_agreement import CandidateAgreement, Gather
from test_ace_route_abi import live_state, merge_tiles, observation_buffers


def publication_tail():
    path = Path(__file__).resolve().parents[1] / "salmonpy/_coupled_checkpoint.py"
    text = path.read_text(encoding="utf-8")
    fn, = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "_restore_protected"]
    start, = [i for i, node in enumerate(fn.body)
              if isinstance(node, ast.For) and ast.unparse(node.iter) == "snapshots"
              and i < next(j for j, stmt in enumerate(fn.body)
                           if ast.unparse(stmt) == "publication_error = None")]
    if not isinstance(fn.body[-1], ast.Return):
        raise ValueError("unexpected publication boundary")
    lines = text.splitlines(keepends=True)
    body = "".join(lines[fn.body[start].lineno-1:fn.end_lineno])
    args = ("world,r,coupled,native,states,adapters,snapshots,updates,owners,step,J,"
            "response_A,validation,history,RuntimeFailure,NativeRestoreCandidate")
    env = {}
    exec(compile(f"def publish({args}):\n" + body, str(path), "exec"), env)
    return env["publish"], sha256(body.encode()).hexdigest()


def snapshot(lib):
    outputs = observation_buffers()
    counts = (c.c_int64 * 2)()
    fn = lib.mock_failure_snapshot
    fn.argtypes = [type(counts)] + [type(v) for v in outputs.values()]
    fn.restype = c.c_int
    status = fn(counts, *outputs.values())
    return counts[0], bool(counts[1]), decode(status, **outputs)


class FailedPublication(RuntimeError):
    pass


def publication_cases(path, digest, tiles, reference, owners):
    publish, source_hash = publication_tail()
    results = {}
    for target in (None, "field", "10", "11", "20"):
        for timing in (("success",) if target is None else ("before", "after")):
            with isolated_receivers(path, digest) as libs:
                result = exercise(publish, libs, tiles, reference, owners, target, timing)
                results[f"{target}_{timing}" if target else timing] = result
    return dict(source_sha256=source_hash, cases=results)


def exercise(publish, libs, tiles, reference, owners, target, timing, *, teardown=None):
    # Each case starts with its own known live state, never a failed receiver.
    def merge(point, generation):
        order = [replace(t, sample=tagged_sample(t.sample, point, generation=generation)) for t in tiles]
        status, outputs, _ = merge_tiles(libs[point], order, None, retain=True)
        sample = decode(status, **outputs)
        if sample != tagged_sample(reference, point, generation=generation):
            raise AssertionError(("wrong staged values", point))
        return sample

    before = {}
    for point, lib in libs.items():
        initial = merge(point, 0)
        lib.mock_publish(0)
        count, before[point] = live_state(lib)
        if count != 1 or before[point] != initial:
            raise AssertionError("invalid baseline")

    field = [b"old"]
    attempted = [[] for _ in SCHEDULE]
    owner = NS(lib=NS(_lib=libs["10"], sp_fast_hse_repartition_checkpoint=NS(token=3 * 2**31 + 1)))
    plan = Plan(2**40, (1, "10"))
    observer = HandleTrial(owner, plan.trial, tagged_sample(reference, "10", generation=4), owners)

    def act(rank, op, point):
        if op == "stage":
            return b"new" if point == "field" else merge(point, 4)
        if op == "read_staged":
            return observer.staged()
        raise AssertionError((rank, op, point))

    def install(rank, point):
        attempted[rank].append(point)
        if target == point and timing == "before":
            raise RuntimeError("before " + point)
        if point == "field":
            field[0] = b"new"
        else:
            libs[point].mock_publish(0)
        if target == point and timing == "after":
            raise RuntimeError("after " + point)

    candidates = {}

    def postvote(api, shared_plan, action, rows):
        comm = Gather(len(SCHEDULE))
        admission = Gather(len(SCHEDULE))
        candidate_type = guards(api.InputError, api.RuntimeFailure).candidate

        def participant(rank):
            native = []
            for point in SCHEDULE[rank]:
                def callback(p=point):
                    install(rank, p)
                native.append(NS(publish=callback) if point == "field" else electronic_candidate(api, callback))
            if rank:
                candidates.update(zip(SCHEDULE[rank], native))
            world = NS(allgather=comm.endpoint(rank))
            response = NS(failed=False, step_index=46)
            coupled = NS(step_index=46, response=response, field=None)
            error = None
            try:
                publish(world, response, coupled, native, {}, {}, [], [], {}, 47,
                        None, None, None, None, api.RuntimeFailure, candidate_type)
            except api.RuntimeFailure as exc:
                error = str(exc)
            if response.failed != bool(target) or bool(error) != bool(target):
                raise AssertionError((rank, error))
            if coupled.step_index != response.step_index or coupled.step_index != (46 if target else 47):
                raise AssertionError("unexpected bookkeeping update")
            report = dict(failed=response.failed, error=error, step=coupled.step_index)
            if target:
                report["guards"] = probe_session(api, coupled, NS(allgather=admission.endpoint(rank)))
                report["direct"] = {}
                for point, candidate in zip(SCHEDULE[rank], native):
                    if point == "field":
                        continue
                    outcome = probe_candidate(candidate, api)
                    if outcome != "blocked" or candidate.ready:
                        raise AssertionError(("publication still allowed", point))
                    if not candidate.finished and candidate.owner._restore_candidate is not candidate:
                        raise AssertionError(("reservation lost", point))
                    report["direct"][point] = dict(finished=candidate.finished, outcome=outcome)
            return report

        with ThreadPoolExecutor(max_workers=3) as pool:
            ranks = list(pool.map(participant, range(3)))
        if len({r["error"] for r in ranks}) != 1 or len(comm.rows) != (1 if target else 2):
            raise AssertionError("publication decisions diverged")
        for rank, local in enumerate(SCHEDULE):
            expected = f"RuntimeError: {timing} {target}" if target in local else None
            if comm.rows[0][rank] != expected:
                raise AssertionError(comm.rows)
        return dict(ranks=ranks, agreement=rows, publication=comm.rows)

    coordinator = CandidateAgreement(publication=postvote)
    try:
        with observer:
            result = coordinator([plan] * 3, act)
            if target:
                raise FailedPublication(target)
            observer.published()
    except FailedPublication:
        if observer.report["status"] != "failed":
            raise AssertionError("failure recorded as success")

    receivers = {}
    for rank, local in enumerate(SCHEDULE):
        stop = local.index(target) if target in local else len(local)
        if attempted[rank] != list(local[:stop+1]):
            raise AssertionError(attempted)
        for i, point in enumerate(local):
            changed = i < stop or (i == stop and timing == "after")
            if point == "field":
                if field[0] != (b"new" if changed else b"old"):
                    raise AssertionError("field mismatch")
                receivers[point] = dict(value=field[0].decode())
                continue
            count, pending, value = snapshot(libs[point])
            expected = tagged_sample(reference, point, generation=4) if changed else before[point]
            if value != expected or pending == changed or count != 1 + int(changed):
                raise AssertionError((point, count, pending))
            receivers[point] = dict(value="new" if changed else "old", pending=pending,
                                    installs=count, metadata=len(value.metadata),
                                    complex_values=sum(len(raw)//16 for raw in value.arrays.values()))
    if teardown is None:
        result["release"] = release_owners(coordinator.api, libs, candidates, target == "10" and timing == "before")
    else:
        result["release"] = teardown(coordinator.api, libs, candidates)
    result.update(attempted=attempted, receivers=receivers, observation=observer.report)
    return result


def release_owners(api, libs, candidates, inject):
    """Exercise explicit teardown only after recording the failed batch."""
    methods = guards(api.InputError, api.RuntimeFailure)
    report = {}
    for rank, points in enumerate(SCHEDULE[1:], 1):
        events = []
        attachment = NS(closed=False, context=NS(solver_comm=NS(allgather=lambda v: [v])))

        def detach():
            events.append("detach")
            attachment.closed = True

        attachment.close = detach
        attachment._live = lambda: None
        model = methods.model.__new__(methods.model)
        model._native = attachment
        model._attempted = True
        model.closed = False
        model._states = set()
        for point in points:
            state = candidates[point].owner
            state._native = methods.lease(model)
            state._native.state = state
            state.initialized = True
            state.closed = state.failed = False
            state.lib = NS(sp_fast_hse_close=libs[point].mock_close)
            model._states.add(state)
        model.close()
        if attachment.closed:
            raise AssertionError("attachment closed with live states")
        for index, point in enumerate(points):
            candidate = candidates[point]
            state = candidate.owner
            lib = libs[point]
            for fn in (lib.mock_close, lib.mock_discard, lib.mock_released):
                fn.argtypes = []
                fn.restype = c.c_int
            count, pending, value = snapshot(lib)
            reserved = not candidate.finished
            faults = []
            if inject and point == "10":
                faults = ["discard", "entry_lookup"]

            def call(fn, *args):
                if fn is candidate.fn and args == (b"", 4):
                    op = "discard"
                    native = lib.mock_discard
                elif fn is state.lib.sp_fast_hse_close and not args:
                    op = "close"
                    native = lib.mock_close
                else:
                    raise AssertionError("unexpected operation")
                if faults and faults[0] == op:
                    faults.pop(0)
                    events.append(point + ":" + op + "_rejected")
                    return 11
                events.append(point + ":" + op)
                return native()

            state._call = call
            if faults:
                try:
                    candidate.discard()
                except api.RuntimeFailure:
                    if (candidate.finished or state._restore_candidate is not candidate
                            or snapshot(lib) != (count, pending, value)):
                        raise AssertionError("discard rejection lost ownership")
                else:
                    raise AssertionError("discard fault not reported")
            candidate.discard()
            candidate.discard()
            if (not candidate.finished or state._restore_candidate is not None
                    or snapshot(lib) != (count, False, value)
                    or events.count(point + ":discard") != int(reserved)):
                raise AssertionError(("discard changed installed state", point))
            if faults:
                # A missing entry is known to precede any native side effect.
                faults.pop(0)
                del state.lib.sp_fast_hse_close
                try:
                    methods.close_state(state)
                except AttributeError as exc:
                    if (exc.name != "sp_fast_hse_close" or not state.failed or state.closed
                            or state not in model._states or state._native.closed
                            or attachment.closed or lib.mock_released()):
                        raise AssertionError("close rejection lost ownership")
                    events.append(point + ":entry_lookup_rejected")
                else:
                    raise AssertionError("close fault not reported")
                finally:
                    state.lib.sp_fast_hse_close = lib.mock_close
            methods.close_state(state)
            methods.close_state(state)
            if (faults or not state.closed or not state._native.closed or not lib.mock_released()
                    or events.count(point + ":close") != 1 or state in model._states
                    or attachment.closed != (index == len(points)-1)):
                raise AssertionError(("incorrect owner release", point, events))
            for other in points[index+1:]:
                if libs[other].mock_released():
                    raise AssertionError("sibling released prematurely")
            report[point] = dict(rank=rank, pending_before=pending, reserved_before=reserved,
                                 pending_after=False, installed_unchanged=True, released=True)
        model.close()
        if model._states or events.count("detach") != 1 or events[-1] != "detach":
            raise AssertionError(("attachment release", events))
        report[f"rank_{rank}"] = events
    return report
