"""Manual mock collective test. One independent audited fixture per electronic point."""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from ace_handle_trial import HandleTrial
from ace_observer_buffers import decode
from ace_transfer_check import compare, expected
from ace_vote_model import Plan, SCHEDULE, simulate_votes
from test_ace_route_abi import INVALID_LAYOUTS, live_state, load_fixture, merge_tiles


class CollectiveRejection(RuntimeError):
    """Expected cancellation after a negative stage vote."""


def collective_cases(path, digest, tiles, reference, owners, *, coordinate=simulate_votes):
    with isolated_receivers(path, digest) as libs:
        return _simulate(libs, tiles, reference, owners, coordinate)


@contextmanager
def isolated_receivers(path, digest):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("fixture digest mismatch")
    with TemporaryDirectory() as directory:
        libs = {}
        for point in ("10", "11", "20"):
            # Distinct images isolate the module-level receiver and handle registry.
            copy = Path(directory) / f"point-{point}.dylib"
            copy.write_bytes(raw)
            libs[point] = load_fixture(copy, digest)
        if len({lib._handle for lib in libs.values()}) != len(libs):
            raise RuntimeError("shared mock receiver")
        yield libs


def tagged_sample(sample, point, *, generation=0):
    """Change low mantissa bits in memory only. Point 10 is the unmodified control."""
    tag = {"10": 0, "11": 1, "20": 2}[point] ^ generation

    def mark(raw, stride):
        data = bytearray(raw)
        for i in range(0, len(data), stride):
            data[i] ^= tag
        return bytes(data)

    arrays = {key: mark(raw, 16) for key, raw in sample.arrays.items()}
    metadata = {key: mark(raw, 8) if key.endswith(".coeff") else raw
                for key, raw in sample.metadata.items()}
    return replace(sample, arrays=arrays, metadata=metadata)


def _simulate(libs, tiles, reference, owners, coordinate):
    inputs = {}
    references = {}
    for point in libs:
        inputs[point] = [replace(t, sample=tagged_sample(t.sample, point)) for t in tiles]
        sample, ranks = expected(inputs[point], (8, 8, 8, 2), 8, 47)
        if sample != tagged_sample(reference, point) or list(ranks) != list(owners):
            raise AssertionError(("invalid point reference", point))
        references[point] = sample

    def matches(value):
        return [p for p, ref in references.items() if value == ref]

    def fingerprints(value):
        return {k: sha256(v).hexdigest() for k, v in {**value.arrays, **value.metadata}.items()
                if k in value.arrays or k.endswith(".coeff")}

    field = b"initial field"
    field_count = 0
    pending = {}
    cases = {}
    points = {point: rank for rank, local in enumerate(SCHEDULE) for point in local}
    owner = SimpleNamespace(lib=SimpleNamespace(
        _lib=libs["10"], sp_fast_hse_repartition_checkpoint=SimpleNamespace(token=3 * 2**31 + 1)))

    def snapshot():
        return {"field": (field_count, field), **{p: live_state(lib) for p, lib in libs.items()}}

    def attempt(name, faults):
        before = snapshot() if cases else None
        events = []
        coverage = {}
        candidate_matches = {}
        trial = 2**40 + len(cases)
        plan = Plan(trial, (1, "10"))
        observer = HandleTrial(owner, trial, reference, owners)

        def act(rank, op, point):
            nonlocal field, field_count
            events.append((rank, op, point))
            if op == "stage":
                if point == "field":
                    pending[point] = f"field-{trial}".encode()
                    return pending[point]
                fault = faults.get(point)
                source = fault[5:] if fault and fault.startswith("from_") else point
                order = list(inputs[source])
                if fault == "duplicate":
                    order[-1] = order[0]
                status, outputs, record = merge_tiles(libs[point], order, fault, retain=True)
                coverage[point] = record
                if status:
                    raise RuntimeError(f"{point}: {fault} rejected ({status})")
                candidate = decode(status, **outputs)
                candidate_matches[point] = matches(candidate)
                if candidate_matches[point] != [point]:
                    raise RuntimeError(f"{point}: wrong candidate {candidate_matches[point]}")
                pending[point] = trial
                return candidate
            elif op == "read_staged":
                observer.staged()
            elif op == "discard":
                pending.pop(point, None)
                if point != "field":
                    libs[point].mock_event(4, 0)
            elif op == "publish":
                value = pending.pop(point)
                if point == "field":
                    field = value
                    field_count += 1
                else:
                    if value != trial:
                        raise RuntimeError("stale candidate")
                    libs[point].mock_publish(0)
            elif op == "read_published":
                observer.published()
            elif op != "prepare_bundle":
                raise ValueError(op)

        # An aborted vote deliberately ends the observation before publication.
        try:
            with observer:
                result = coordinate([plan] * len(SCHEDULE), act)
                if result["status"] == "discarded":
                    raise CollectiveRejection(name)
        except CollectiveRejection:
            if not faults:
                raise
        after = snapshot()
        if pending or any(v["participants"] != len(SCHEDULE) for v in result["votes"]):
            raise AssertionError((name, pending, result))
        if faults:
            expected_errors = {}
            for p, fault in faults.items():
                if fault.startswith("from_"):
                    expected_errors[points[p]] = f"{p}: wrong candidate {[fault[5:]]}"
                else:
                    expected_errors[points[p]] = f"{p}: {fault} rejected (11)"
            errors = [v["errors"] for v in result["votes"] if v["errors"]]
            phases = [v["phase"] for v in result["votes"]]
            staged = [p for _, op, p in events if op == "stage"]
            discarded = [p for _, op, p in events if op == "discard"]
            if sorted(staged) != sorted(discarded) or set(staged) != {"field", *coverage}:
                raise AssertionError((name, staged, discarded))
            if (result["status"] != "discarded" or errors != [expected_errors] or before != after
                    or "holder_published" in phases or "ready" in phases
                    or any(op == "publish" for _, op, _ in events)
                    or observer.report.get("cancellation") != "already_inactive"):
                raise AssertionError((name, events, result))
            for p, fault in faults.items():
                if fault.startswith("from_"):
                    if not coverage[p]["complete"] or candidate_matches[p] != [fault[5:]]:
                        raise AssertionError((p, fault))
                    continue
                actual = tuple(coverage[p][k] for k in ("used", "filled", "tile_status", "outside_position", "complete"))
                if actual != INVALID_LAYOUTS[fault]:
                    raise AssertionError((p, actual))
        elif result["status"] != "complete" or observer.report["status"] != "verified":
            raise AssertionError((name, result))
        checks = {}
        for point, (count, value) in after.items():
            old_count, old = before[point] if before else (0, None)
            if count != old_count + int(not faults):
                raise AssertionError((point, old_count, count))
            row = dict(rank=points[point], installs_before=old_count, installs_after=count)
            if point == "field":
                row.update(before_sha256=sha256(old).hexdigest() if old else None,
                           after_sha256=sha256(value).hexdigest())
            else:
                row.update(before_matches=matches(old) if old else [], after_matches=matches(value),
                           before_hashes=fingerprints(old) if old else {}, after_hashes=fingerprints(value))
                if row["after_matches"] != [point] or (before and row["before_matches"] != [point]):
                    raise AssertionError(("receiver identity", point))
                check = compare(old if faults else references[point], value, owners, (8, 8, 8, 2), 8)
                if not check["match"] or check["totals"]["equal"] != 32768:
                    raise AssertionError((name, point))
                row.update(totals=check["totals"], metadata=len(value.metadata),
                           step=value.step, factor_step=value.factor_step)
            checks[point] = row
        cases[name] = dict(faults=faults, events=events, coverage=coverage, result=result,
                           candidate_matches=candidate_matches, receivers=checks, observation=observer.report["status"])

    attempt("baseline", {})
    for point in libs:
        for fault in INVALID_LAYOUTS:
            attempt(f"{point}_{fault}", {point: fault})
    attempt("two_ranks", {"10": "duplicate", "20": "missing"})
    for target in libs:
        for source in libs:
            if target != source:
                attempt(f"{target}_from_{source}", {target: f"from_{source}"})
    attempt("retry", {})
    return cases
