"""16-rank synthetic A/J transport. No solver, input files or checkpoint.
Run with python -m mpi4py. --selection exercises automatic relay planning.
--timing compares direct, previous and latency-aware selection on one host.
--nodes supplies synthetic processor names only during real MPI setup.
--nested exercises two simultaneous two-level trees. Add --short-a or
--short-j to inject a malformed parent/child transfer on step four.
--abort deliberately terminates this test job.
"""
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy import _direct_response as direct
from salmonpy.distributed import ParallelPlan, SolverGroup
from salmonpy.material_response import ResponseSession

world = MPI.COMM_WORLD
rank = world.rank
if world.size != 16 or not __debug__:
    raise RuntimeError('requires 16 ranks and enabled assertions')


class Request:
    def __init__(self, req, wire):
        self.req = req
        self.wire = wire

    @staticmethod
    def finish(fn, requests, statuses):
        wire = requests[0].wire
        raw = [r.req for r in requests]
        start = MPI.Wtime()
        result = fn(raw, statuses)
        wire.wait += MPI.Wtime()-start
        wire.batches += 1
        return result

    @classmethod
    def Waitall(cls, requests, statuses=None):
        return cls.finish(MPI.Request.Waitall, requests, statuses)

    @classmethod
    def Waitsome(cls, requests, statuses=None):
        return cls.finish(MPI.Request.Waitsome, requests, statuses)


class Wire:
    """Expose only point-to-point calls on the intergroup step path."""
    def __init__(self):
        self.sent = self.extra = self.batches = self.receives = 0
        self.wait = 0.

    def Abort(self, code):
        world.Abort(code)

    def count(self, buf, tag):
        self.sent += buf.nbytes
        if tag in (direct._RELAY_A, direct._RELAY_J):
            self.extra += buf.nbytes

    fault = None

    def Isend(self, buf, dest, tag):
        if self.fault == 'A' and tag == direct._RELAY_A:
            buf = buf.reshape(-1)[:2]
        self.count(buf, tag)
        return Request(world.Isend(buf, dest=dest, tag=tag), self)

    def Irecv(self, buf, source, tag):
        self.receives += 1
        return Request(world.Irecv(buf, source=source, tag=tag), self)

    def Send(self, buf, dest, tag):
        if self.fault == 'J' and tag == direct._RELAY_J:
            buf = buf.reshape(-1)[:2]
        self.count(buf, tag)
        start = MPI.Wtime()
        world.Send(buf, dest=dest, tag=tag)
        self.wait += MPI.Wtime()-start

    def Recv(self, buf, source, tag, status=None):
        self.receives += 1
        start = MPI.Wtime()
        world.Recv(buf, source=source, tag=tag, status=status)
        self.wait += MPI.Wtime()-start


def fixture(routes, moved):
    # Two hot owners with disjoint helpers. Each moves two or three singleton
    # material packets. The fourth, larger packet stays direct.
    for owner, helper, first in ((0, 2, 8), (1, 3, 12)):
        peers = range(first, first+moved)
        if rank == owner:
            edges = dict(routes.drives)
            link = ((helper, np.concatenate([edges[p] for p in peers])),)
            keep = tuple((p, rows) for p, rows in routes.drives if p not in peers)
            routes.relay = direct._Relay(keep, keep, link)
        elif rank == helper:
            assert not routes.currents
            edges = tuple((p, np.array([i])) for i, p in enumerate(peers))
            routes.relay = direct._Relay(edges, edges, owner=owner, count=moved)
        elif rank in peers:
            assert len(routes.drives) == 1 and routes.drives[0][0] == owner
            edge = ((helper, routes.drives[0][1]),)
            routes.relay = direct._Relay(edge, edge)
    if rank < 8:
        routes.tune_windows()


def nested_plan(sizes, idle, messages, budget, incoming):
    # Eight peers cannot trigger the production deep-tree heuristic.
    # Supply only the tree shape. Production code assigns candidates,
    # places roles, exchanges plans and constructs all buffer slices.
    assert messages == 16 and incoming == 8 and len(idle) == 3
    edges = sorted(sizes, key=lambda item: item[1])
    parent, child = idle[:2]
    top = edges[3:5]
    bottom = edges[:3]
    assert 48*(sum(n for _, n in top) + 2*sum(n for _, n in bottom)) <= budget
    return {parent: [p for p, _ in top], child: [p for p, _ in bottom]}, {child: parent}


def concentrated(layout, width):
    # The former candidate hash gave owners 1 and 6 five and one
    # candidates respectively. Both need at least two helpers.
    # Every material leader communicates with each hot owner. Six singleton
    # edges can move per owner at exactly 1/8 of 48 rows. With only 47 rows
    # the same helper plan must be rejected by the original byte budget.
    hot = layout if isinstance(layout, tuple) else ((5,) if layout == 'single' else (1, 5))
    pairs = []
    for i, owner in enumerate(hot):
        sizes = [1]*6 + [4, 37 if layout == 'tight' else 38]
        if layout == 'nested':
            sizes = [width*x for x in (1, 2, 1, 1, 1, 4, 8+i, 54-i)]
        for peer, size in enumerate(sizes):
            gid = (peer*3 + 5*i) % 8 + 1
            pairs.extend([(gid, owner)] * size)
    order = np.random.default_rng(904).permutation(len(pairs))
    ids, owners = np.asarray(pairs)[order].T
    return ids, owners, hot


class SetupTrace:
    """Track the actual plan destinations, including unselected helpers."""
    def __init__(self):
        self.candidates = []
        self.control = []

    def __getattr__(self, name):
        return getattr(world, name)

    def send(self, packet, dest, tag):
        if tag == direct._RELAY_PLAN:
            self.candidates.append(dest)
        if tag in (direct._RELAY_PROBE, direct._RELAY_PLAN, direct._RELAY_PEER):
            self.control.append((tag, len(MPI.pickle.dumps(packet))))
        world.send(packet, dest=dest, tag=tag)


def assignment(routes):
    relay = routes.relay
    if relay is None:
        return -1, ()
    if relay.owner >= 0:
        assert not routes.currents and not routes.drives
    return relay.owner, tuple(h for h, _ in relay.links)


def check_assignments(plans, hot, nested=False):
    links = [(owner, helper) for owner, (_, children) in enumerate(plans) for helper in children]
    if nested:
        assert len(links) == 2*len(hot)
        for root in hot:
            parent, = plans[root][1]
            child, = plans[parent][1]
            assert not plans[child][1]
    else:
        assert {owner for owner, _ in links} == set(hot), (plans, hot)
    assert len({helper for _, helper in links}) == len(links)
    assert sorted(links) == sorted((owner, h) for h, (owner, _) in enumerate(plans) if owner >= 0)
    assert all(helper not in hot for _, helper in links)
    return links


def run(fields, layout, width, mode, *, expected=None, placement=None, expected_peak=None):
    field = rank < fields
    sizes = [width]*(16-fields)
    if layout == 'pair':
        sizes = [1, 1, 1, 21]*2
    ids = np.repeat(np.arange(1, len(sizes)+1), sizes)
    n = len(ids)
    owners = (ids-1)//4 if layout == 'pair' else (
        np.zeros(n, dtype=int) if layout == 'hot' else (np.arange(n)*7+3) % fields)
    hot = ()
    if isinstance(layout, tuple) or layout in ('single', 'irregular', 'tight', 'nested'):
        assert fields == 8
        ids, owners, hot = concentrated(layout, width)
        n = len(ids)
    groups = [SolverGroup('field', tuple(range(fields)), role='field')]
    for i in range(len(sizes)):
        groups.append(SolverGroup(str(i), (fields+i,), tuple(map(int, np.flatnonzero(ids == i+1)))))
    plan = ParallelPlan(tuple(groups))
    plan.validate(16)
    gid = 0 if field else rank-fields+1
    group = groups[gid]
    solver = world.Split(gid, rank)
    leaders = world.Split(0 if solver.rank == 0 else MPI.UNDEFINED, gid)
    r = object.__new__(ResponseSession)
    c = r.context = NS(plan=plan, group=group, solver_comm=solver, leaders=leaders,
                       is_leader=solver.rank == 0, field_group=0, _error_comm=world, closed=False)
    r._execution_mode = 'checked' if mode == 'checked' else 'performance'
    r._local_rows = list(group.point_ids)
    r._response_phase = None
    if field:
        rows = np.flatnonzero(owners == rank)[::-1]
        r._field_local_rows = tuple(map(int, rows))
        r._route_groups = list(map(int, ids[rank::fields]))
        r._A = np.zeros((n, 3))
    # Scale only the activation criteria inside the synthetic setup.
    # The production nomination, budgets, assignment and remapping run intact.
    if hot:
        setup = c._error_comm = SetupTrace()
    audit = mode == 'selected' or expected is not None
    if hot and (audit or mode in ('checked', 'timed')):
        with patch.object(direct, '_RELAY_MIN_MESSAGES', 16), patch.object(
                direct, '_RELAY_SKEW', fields//len(hot)):
            if mode == 'selected':
                # Replay the previous policy on the same placement.
                with patch.object(direct, '_relay_saves_latency', return_value=True), patch.object(
                        direct, '_node_status', return_value=0):
                    direct.configure(r)
            else:
                direct.configure(r)
    else:
        direct.configure(r)
    routes = r._direct_routes
    active = (hot if mode == 'selected' and layout != 'tight' else ()) if expected is None else expected
    selected = bool(active)
    assert r._direct_enabled
    if not selected:
        assert routes.relay is None
    plan_info = assignment(routes) if field and audit else None
    if hot and audit and field:
        assert len(set(setup.candidates)) == len(setup.candidates)
        assert len(setup.candidates) == ((fields-len(hot))//len(hot) if rank in hot else 0)
        assert not set(hot).intersection(setup.candidates)
        plan_info = (plan_info, setup.candidates)
    if mode.startswith('relay'):
        fixture(routes, int(mode[-1]))
    if mode == 'fixed' and field:
        routes.drive_window = routes.current_window = direct._SEND_WINDOW
    # A performance step must not access a leader or world collective.
    c.leaders = None
    if mode == 'nested':
        # Keep the production fail-fast guard around the synthetic step.
        def synthetic_step(payload, *, field_packets, upstream_error, transport_status, fail_fast):
            assert fail_fast and transport_status and not upstream_error
            direct.send_drives(c, routes, payload, local)
            values = None if field else -local[:, ::-1].copy()
            return direct.receive_currents(c, routes, values, payload.shape if field else None)
        r._step = synthetic_step
    traffic = []
    history = []
    overhead = []
    for trial in range(104 if '--timing' in sys.argv else 18):
        a = np.arange(3*n, dtype=float).reshape(n, 3)+trial*.125
        if trial % 3 == 0:
            a[:] = a[0]
        a[::2, 0] = -0.
        j = -a[:, ::-1].copy()
        local = np.empty((len(r._local_rows), 3))
        drive = a[rows] if field else None
        current = None if field else j[r._local_rows]
        wire = c._error_comm = Wire()
        if mode == 'nested' and field and trial == 3 and routes.relay is not None:
            relay = routes.relay
            if relay.owner == hot[0] and '--short-a' in sys.argv:
                wire.fault = 'A'
            if relay.owner >= 0 and not relay.links and '--short-j' in sys.argv:
                # Inject on one child only (synthetic nodes are field ranks).
                if direct._candidate_owner(rank, hot, fields) == hot[0]:
                    wire.fault = 'J'
        world.Barrier()
        start = MPI.Wtime()
        if mode == 'checked':
            origin, local = direct.distribute(c, routes, a, 0)
            if hot and not field:
                current = -local[:, ::-1].copy()
            origin, result = direct.collect(c, routes, current, a.shape, origin)
            assert not origin
        elif mode == 'nested':
            r.step_index = trial
            result = r._step_from_field(drive, None)
        else:
            direct.send_drives(c, routes, drive, local)
            if hot and not field:
                current = -local[:, ::-1].copy()
            if '--abort' in sys.argv and rank == 15:
                r.step_index = trial
                r._abort_step(RuntimeError('synthetic A/J failure before J'))
            result = direct.receive_currents(c, routes, current, drive.shape if field else None)
        dt = MPI.Wtime()-start
        if field:
            got = result[rows] if mode == 'checked' else result
            assert got.tobytes() == j[rows].tobytes(), (rank, mode, layout)
            if mode == 'checked' and rank == 0:
                assert result.tobytes() == j.tobytes()
        else:
            assert local.tobytes() == a[r._local_rows].tobytes()
        metrics = world.gather((dt, wire.wait, wire.batches, wire.sent, wire.extra, wire.receives, plan_info), root=0)
        if rank == 0:
            if trial == 0 and audit:
                plans, candidates = zip(*(v[6] for v in metrics[:fields]))
                assert sorted(h for group in candidates for h in group) == sorted(set(range(fields))-set(hot))
                links = check_assignments(plans, active, mode == 'nested')
                assert all(h not in hot for _, h in links)
                if mode in ('before-range', 'after-range'):
                    helpers = {h for owner, h in links if owner == 1}
                    assert helpers == ({4, 5} if mode == 'before-range' else {0, 4})
                if placement is not None:
                    busy = {placement[p] for p in hot}
                    assert all(placement[h] not in busy for _, h in links)
            total, extra = map(sum, list(zip(*metrics))[3:5])
            if mode in ('before-range', 'after-range'):
                traffic.append((total, extra, sum(x[5] for x in metrics)))
            if mode != 'checked':
                assert total-extra == 48*n and 8*extra <= 48*n
                assert bool(extra) == (selected or mode.startswith('relay'))
                if hot:
                    if placement is not None:
                        # Reuse the existing per-step measurements. Include
                        # idle helpers and all owners on each synthetic host.
                        loads = {}
                        for node, metric in zip(placement, metrics[:fields]):
                            loads[node] = loads.get(node, 0) + metric[5]
                        node_peak = max(loads.values())
                        assert node_peak == expected_peak, (mode, loads, expected_peak)
                    overhead.append(extra)
                    peak = max(x[5] for x in metrics[:fields])
                    assert peak == (4 if selected and active == hot else 8), (layout, peak)
            if mode.startswith('relay'):
                assert max(x[5] for x in metrics[:fields]) == (3 if mode == 'relay2' else 4)
            if trial >= 2:
                history.append([max(v)*1e6 for v in list(zip(*metrics))[:2]] +
                               [max(x[2] for x in metrics), total, extra, max(x[5] for x in metrics[:fields])])
    if rank == 0:
        if placement is not None:
            print('NODE', mode, 'peak receives', node_peak, 'loads', loads, flush=True)
        if hot and audit:
            if selected:
                assert max(overhead)*8*len(hot) == 48*n*len(active)
            print('PASS', layout, 'links', links if selected else [], 'extra bytes',
                  min(overhead), max(overhead), 'direct bytes', 48*n, flush=True)
        print(fields, layout, n, mode, routes.current_window,
              *(round(median(col), 3) for col in zip(*history)), flush=True)
    solver.Free()
    if leaders:
        leaders.Free()
    if mode in ('before-range', 'after-range'):
        return sorted(setup.control), traffic


if '--nested' in sys.argv:
    for width in (1, 256):
        for mode in ('auto', 'checked'):
            run(8, 'nested', width, mode)
        with patch.object(MPI, 'Get_processor_name', return_value=str(rank)), patch.object(
                direct, '_relay_assignment', side_effect=nested_plan):
            run(8, 'nested', width, 'nested', expected=(1, 5))
        if '--short-a' in sys.argv or '--short-j' in sys.argv:
            raise AssertionError('short transfer escaped detection')
    sys.exit(0)

if '--nodes' in sys.argv:
    # Actual MPI transport, synthetic node identity. Owners 1 and 6 have
    # candidates (0,4,5) and (2,3,7). Test both asymmetric decisions.
    hot = (1, 6)
    collision = next(i for i in range(8, 4096) if direct._node_key(i)[0] == direct._node_key(6)[0] and
                     direct._node_key(i)[1]//32767 == direct._node_key(6)[1]//32767)
    cases = (
        ('local', [0]*8, (), 16),
        ('shared', [0, 1, 0, 0, 0, 0, 6, 0], (), 8),
        ('mixed-left', [1, 1, 2, 3, 1, 1, 6, 7], (6,), 8),
        ('mixed-right', [0, 1, 6, 6, 4, 5, 6, 6], (1,), 8),
        ('split', list(range(8)), hot, 4),
        ('shared-helpers', [0, 1, 0, 4, 4, 4, 6, 4], hot, 8),
        # Isolated and cross-owner differ only in the location of owner 6.
        # Recovery alone must never activate an additional relay.
        ('isolated-owner', [6, 1, 2, 2, 6, 5, 3, 2], (1,), 8),
        ('spare-helper', [6, 1, 2, 2, 4, 5, 6, 2], (1,), 8),
        ('collision', [collision, 1, 2, 2, collision, 5, 6, 2], (), 8),
        ('cross-owner', [6, 1, 2, 2, 6, 5, 6, 2], (), 8),
    )
    for name, nodes, active, peak in cases:
        with patch.object(MPI, 'Get_processor_name', return_value=str(nodes[rank] if rank < 8 else rank)):
            baseline = 8 if nodes[1] != nodes[6] else 16
            run(8, hot, 1, 'auto', placement=nodes, expected_peak=baseline)
            run(8, hot, 1, name, expected=active, placement=nodes, expected_peak=peak)
            assert peak <= baseline
    # With only eight material peers the latency gate rejects two helpers
    # sharing one node. Isolate placement with the same gate override in
    # both runs. No other assignment or transfer decisions are forced.
    nodes = [collision, 1, 2, 3, 4, 4, 6, 7]
    with patch.object(MPI, 'Get_processor_name', return_value=str(nodes[rank] if rank < 8 else rank)), \
            patch.object(direct, '_relay_saves_latency', return_value=True):
        with patch.object(direct, '_spread_recovered', lambda g, p, *_: (g, p)):
            before = run(8, hot, 1, 'before-range', expected=hot, placement=nodes, expected_peak=8)
        after = run(8, hot, 1, 'after-range', expected=hot, placement=nodes, expected_peak=4)
        # Each rank checks setup. Rank zero also compares the per-step
        # totals from the existing timing gather, including both helpers.
        assert before == after
    sys.exit(0)

if '--timing' in sys.argv:
    # Single-host comparison. Rotate order to mitigate warm-up effects.
    for layout in ('single', (1, 6), (1, 5), 'tight'):
        modes = ('auto', 'selected', 'timed')
        for i in range(3):
            for mode in modes[i:] + modes[:i]:
                run(8, layout, 1, mode)
        run(8, layout, 1, 'checked')
    sys.exit(0)

if '--selection' in sys.argv:
    if '--abort' in sys.argv:
        run(8, 'irregular', 1, 'selected')
        raise AssertionError('abort returned')
    defaults = direct._RELAY_MIN_MESSAGES, direct._RELAY_SKEW, direct._RELAY_VOLUME_DIVISOR
    from itertools import combinations
    for layout in ('single', 'tight', *combinations(range(8), 2)):
        for mode in ('auto', 'checked', 'selected'):
            run(8, layout, 1, mode)
    assert defaults == (direct._RELAY_MIN_MESSAGES, direct._RELAY_SKEW, direct._RELAY_VOLUME_DIVISOR)
    sys.exit(0)

if '--abort' in sys.argv:
    run(8, 'pair', 1, 'relay2')
    raise AssertionError('abort returned')
for fields in (4, 8, 2, 6, 12):
    for layout in ('spread', 'hot'):
        for mode in ('checked', 'auto'):
            run(fields, layout, 5, mode)
for width in (1, 1024, 4096):
    for mode in ('fixed', 'auto'):
        run(2, 'hot', width, mode)
for mode in ('checked', 'auto', 'relay2', 'relay3'):
    run(8, 'pair', 1, mode)
