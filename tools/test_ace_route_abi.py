"""Integration fixture: generated staging hooks and a synthetic Fortran owner only."""
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace as NS

from ace_diagnostic_route import Diagnostic
from test_ace_diagnostic_route import mock_route


def load_fixture(path, digest):
    path = Path(path).resolve(strict=True)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("fixture digest mismatch")
    lib = c.CDLL(str(path))
    lib.mock_init.argtypes = []
    lib.mock_init.restype = None
    lib.mock_stage_buffers.argtypes = [c.POINTER(c.c_int64)] * 3 + [
        c.POINTER(c.c_int32), c.POINTER(c.c_int64)
    ]
    lib.mock_stage_buffers.restype = None
    lib.mock_publish.argtypes = [c.c_int]
    lib.mock_publish.restype = None
    lib.mock_event.argtypes = [c.c_int, c.c_int]
    lib.mock_event.restype = None
    lib.mock_init()
    return lib


def buffers(sample, fault, *, elements=1024):
    prefixes = [f"history[{k}]." for k in range(1, 9)]

    def metadata(fields):
        return b"".join(sample.metadata[p + f] for p in prefixes for f in fields)

    def words(raw, kind, count):
        if len(raw) != count * c.sizeof(kind):
            raise ValueError("invalid mock input size")
        return (kind * count).from_buffer_copy(raw)

    if sample.step != 47 or sample.factor_step != 47:
        raise ValueError("mock receiver requires step 47")
    factors = words(sample.arrays["ace.factors"], c.c_int64, elements * 16)
    history = words(b"".join(sample.arrays[p + "x"] for p in prefixes), c.c_int64, elements * 48)
    scalars = words(sample.metadata["ace.dv"] + sample.metadata["ace.condition"], c.c_int64, 2)
    counts = words(metadata(("interval", "n_teach", "count", "last", "teachers", "ready")), c.c_int32, 48)
    stats = words(metadata(("g", "b", "coeff")), c.c_int64, 64)
    if fault == "factor":
        factors[0] ^= 1
    return factors, history, scalars, counts, stats


def exercise(lib, plan, raw, signature, sample, fault=None, *, tiles=None):
    events = []
    owner = NS(checkpoint_protocol="salmonpy.direct-state/1",
               lib=NS(_lib=lib, sp_fast_hse_repartition_checkpoint=NS(token=3 * 2**31 + 1)))
    response = NS(context=NS(group=NS(name="matter"), plan=NS(point_ids=[10])),
                  states={10: owner}, _adapters={10: NS()}, failed=False)

    class Candidate:
        def __init__(self, state, symbol, path):
            self.owner = state
            self.fn = getattr(state.lib, symbol)

        def stage(self):
            events.append("stage")
            if tiles is None:
                lib.mock_stage_buffers(*buffers(sample, fault))
            else:
                status, _, coverage = merge_tiles(lib, tiles, fault, retain=True)
                if status:
                    plan.report["coverage"] = coverage
                    raise RuntimeError(f"ACE merge failed: {status}, {coverage}")
            return self

        def publish(self):
            events.append("publish")
            lib.mock_publish({"tail": 1, "metadata": 2}.get(fault, 0))

        def discard(self):
            events.append("discard")
            lib.mock_event(4, 0)

    def vote(*args, **kwargs):
        if kwargs["local_error"]:
            raise ValueError(kwargs["local_error"])
        target = kwargs["states"][10]
        try:
            target.stage_restore()
            events.append("ready")
            if fault == "peer":
                raise RuntimeError("mock peer rejected")
        except Exception:
            target.discard_restore(None)
            raise

    source = Path(__file__).resolve().parents[1] / "salmonpy/_coupled_checkpoint.py"
    simulate = mock_route(source.read_text(encoding="utf-8"), Candidate, vote)
    world = NS(rank=1, size=2, allgather=lambda local: [None, local])
    shards = {10: [f"worker-{i}-point-10.bin" for i in range(1, 5)]}
    layouts = {10: [1, 2, 2, 1, 1]}
    data = dict(step=47, response_A=[[0]*3], J=[[0]*3], states={"10": {"current": [0]*3}})
    compatibility = {"participants": [{}, {"states": {"10": {}}}], "groups": []}
    error = None
    try:
        plan.admit(world, json.loads(raw), raw, signature, shards, layouts)
        with plan:
            simulate(world, NS(response=response, field=None), Path("mock"), data, compatibility,
                     None, diagnostic=plan, electronic_shards=shards, electronic_source_layouts=layouts)
    except (ValueError, RuntimeError) as exc:
        error = str(exc)
    return dict(events=events, error=error, response_failed=response.failed, report=plan.report)


# used, filled, native tile status, one-based outside position, complete
INVALID_LAYOUTS = {
    "duplicate": (3, 768, 11, 0, False),
    "missing": (3, 768, 0, 0, False),
    "outside": (3, 768, 0, 4, False),
    "partial": (4, 960, 0, 4, False),
}


def observation_buffers():
    i32, i64 = c.c_int32, c.c_int64
    return dict(steps=(i32 * 2)(), factors=(i64 * 16384)(), history=(i64 * 49152)(),
                   scalars=(i64 * 2)(), counts=(i32 * 48)(), stats=(i64 * 64)())


def live_state(lib):
    from ace_observer_buffers import decode

    outputs = observation_buffers()
    count = c.c_int64()
    lib.mock_live.argtypes = [c.POINTER(c.c_int64)] + [type(v) for v in outputs.values()]
    lib.mock_live.restype = c.c_int
    status = lib.mock_live(c.byref(count), *outputs.values())
    return count.value, decode(status, **outputs)


def run_cases(lib, raw, signature, manifest_digest, assembly, assembly_digest, reference, owners, control, *, tiles=None, first_trial=2**40):
    cases = {}
    names = ["baseline", "wrong_report", "factor", "peer", "tail", "metadata", "retry"]
    if tiles is not None:
        names[1:1] = [*INVALID_LAYOUTS, "reverse"]
    for i, name in enumerate(names):
        plan = Diagnostic(first_trial + i, 1, 10, manifest_digest, assembly_digest,
                          assembly=assembly + b" " if name == "wrong_report" else assembly,
                          reference=reference, donors=owners)
        order = list(reversed(tiles)) if name == "reverse" else tiles
        if name in INVALID_LAYOUTS:
            before_count, before = live_state(lib)
            if before != reference or before_count < 1:
                raise AssertionError("missing step 47 baseline")
            order = list(tiles)
            if name == "duplicate":
                order[-1] = order[0]
        result = exercise(lib, plan, raw, signature, control, name, tiles=order)
        if order is not None:
            result["donor_order"] = [tile.rank for tile in (order[:3] if name == "missing" else order)]
        cases[name] = result
        obs = plan.report.get("observation", {})
        checks = obs.get("comparisons", {})
        if name in INVALID_LAYOUTS:
            from ace_transfer_check import compare

            after_count, after = live_state(lib)
            check = compare(before, after, owners, (8, 8, 8, 2), 8)
            result["preservation"] = dict(installs_before=before_count, installs_after=after_count,
                                          step=after.step, factor_step=after.factor_step,
                                          metadata_count=len(after.metadata), comparison=check)
            coverage = plan.report["coverage"]
            actual = tuple(coverage[k] for k in ("used", "filled", "tile_status", "outside_position", "complete"))
            ok = (actual == INVALID_LAYOUTS[name] and result["events"] == ["stage", "discard"]
                  and "ACE merge failed: 11" in (result["error"] or "") and not result["response_failed"]
                  and plan.report["publication"] == "not_attempted" and not checks
                  and obs["cancellation"] == "already_inactive" and before_count == after_count
                  and before == after and check["match"] and check["totals"]["equal"] == 32768)
        elif name == "wrong_report":
            ok = result["error"] == "assembly report hash mismatch" and not result["events"] and not obs
        elif name in ("factor", "peer"):
            expected_events = ["stage", "discard"] if name == "factor" else ["stage", "ready", "discard"]
            ok = (result["events"] == expected_events and obs["cancellation"] == "already_inactive"
                  and not result["response_failed"] and checks["expected_to_staged"]["totals"]["different"]
                  == int(name == "factor"))
            if name == "peer":
                ok = ok and result["error"] == "mock peer rejected"
        elif name in ("tail", "metadata"):
            ok = result["response_failed"] and plan.report["publication"] == "completed"
            for key in ("expected_to_published", "staged_to_published"):
                diff = checks[key]
                if name == "tail":
                    first = diff["arrays"]["history[8].x"]["first"]
                    ok = ok and diff["totals"]["different"] == 1 and first["index"] == [8, 8, 8, 2, 3]
                else:
                    ok = ok and diff["metadata_changes"] == ["history[8].coeff"] and diff["totals"]["equal"] == 32768
        else:
            ok = (result["events"] == ["stage", "ready", "publish"]
                  and result["error"] is None and obs["status"] == "verified" and len(checks) == 3
                  and all(v["match"] and v["totals"]["equal"] == 32768 for v in checks.values()))
        if not ok:
            raise AssertionError((name, result["events"], result["error"]))
    return cases


def merge_tiles(lib, order, case, *, retain):
    """Retain only for direct handoff to the same in-memory diagnostic owner."""
    if len(order) != 4 or (case != "duplicate" and {tile.rank for tile in order} != set(range(4))):
        raise ValueError("four distinct donor ranks required")
    i32, i64 = c.c_int32, c.c_int64
    p32, p64 = c.POINTER(i32), c.POINTER(i64)
    lib.mock_merge.argtypes = [c.c_int, c.c_int, p64] + [p32, p64, p64, p64, p32, p64] * 2
    lib.mock_merge.restype = c.c_int
    bounds = (i32 * 32)(*(v for tile in order for pair in tile.bounds for v in pair))
    count = 3 if case == "missing" else 4
    if case in ("outside", "partial"):
        # Last tile occupies x=5..8 in the saved rank order.
        bounds[24:26] = (9, 12) if case == "outside" else (6, 9)
    coverage = (i64 * 5)()
    parts = [buffers(tile.sample, None, elements=256) for tile in order]
    if case == "history_conflict":
        parts[-1][-1][-1] ^= 1
    if case in ("factor_bit", "factor"):
        parts[-1][0][0] ^= 1
    inputs = []
    for group in zip(*parts):
        kind = type(group[0])._type_
        raw = b"".join(bytes(chunk) for chunk in group)
        inputs.append((kind * (len(raw) // c.sizeof(kind))).from_buffer_copy(raw))
    outputs = observation_buffers()
    status = lib.mock_merge(int(retain), count, coverage, bounds, *inputs, *outputs.values())
    used, filled, tile_status, outside, complete = coverage
    report = dict(submitted=count, used=used, filled=filled, tile_status=tile_status,
                  outside_position=outside, complete=bool(complete))
    return status, outputs, report


def merge_cases(lib, tiles, reference, owners):
    """Observe only the staged result of the dense 4-to-1 spatial/orbital merge."""
    from ace_observer_buffers import decode
    from ace_transfer_check import compare

    results = {}
    for case in ("forward", "reverse", *INVALID_LAYOUTS, "history_conflict", "factor_bit", "retry"):
        order = list(reversed(tiles)) if case == "reverse" else list(tiles)
        if case == "duplicate":
            order[-1] = order[0]
        status, outputs, coverage = merge_tiles(lib, order, case, retain=False)
        actual = tuple(coverage[k] for k in ("used", "filled", "tile_status", "outside_position", "complete"))
        if actual != INVALID_LAYOUTS.get(case, (4, 1024, 0, 0, True)):
            raise AssertionError((case, coverage))
        row = dict(order=[tile.rank for tile in order[:coverage["submitted"]]], status=status, coverage=coverage)
        results[case] = row
        if case in INVALID_LAYOUTS or case == "history_conflict":
            if status != 11:
                raise AssertionError((case, status))
            continue
        observed = decode(status, **outputs)
        check = compare(reference, observed, owners, (8, 8, 8, 2), 8)
        row.update(comparison=check, step=observed.step, factor_step=observed.factor_step)
        if case == "factor_bit":
            first = check["arrays"]["ace.factors"]["first"]
            if check["totals"]["different"] != 1 or first["donor"] != order[-1].rank:
                raise AssertionError(first)
        elif not check["match"] or check["totals"]["equal"] != 32768:
            raise AssertionError((case, check["totals"], check["metadata_changes"]))
    return results
