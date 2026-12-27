"""Synthetic 16-rank A/J integration. --abort intentionally kills only this test job."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy import _direct_response as direct
from salmonpy.distributed import ParallelPlan, SolverGroup
from salmonpy.material_response import ResponseSession, _Measurements

world = MPI.COMM_WORLD
rank = world.rank


def relay_fixture(routes):
    # The automatic planner requires 256 peers. Route two small packets
    # via idle field rank 1 while retaining the large direct packet.
    peers = (4, 7)
    if rank == 0:
        index = dict(routes.drives)
        link = ((1, np.concatenate([index[p] for p in peers])),)
        keep = tuple(edge for edge in routes.drives if edge[0] not in peers)
        routes.relay = direct._Relay(keep, keep, link)
    elif rank == 1:
        assert not routes.currents
        edges = ((4, np.arange(2)), (7, np.arange(2, 5)))
        routes.relay = direct._Relay(edges, edges, owner=0, count=5)
    elif rank in peers:
        edge = ((1, routes.drives[0][1]),)
        routes.relay = direct._Relay(edge, edge)
    if rank < 4:
        routes.tune_windows()


def run(fields, sizes, mode, hot=False, fault=False):
    counts = (2, 3, 35) if hot else tuple(11 + i for i in range(len(sizes)))
    ids = np.repeat(np.arange(1, len(sizes)+1), counts)
    n = len(ids)
    owners = np.zeros(n, dtype=int) if hot else (7*np.arange(n)+3) % fields
    groups = [SolverGroup('field', tuple(range(fields)), role='field')]
    start = fields
    for i, size in enumerate(sizes, 1):
        points = tuple(map(int, np.flatnonzero(ids == i)))
        groups.append(SolverGroup(str(i), tuple(range(start, start+size)), points))
        start += size
    plan = ParallelPlan(tuple(groups))
    plan.validate(16)
    gid = next(i for i, group in enumerate(groups) if rank in group.ranks)
    group = groups[gid]
    comm = world.Split(gid, rank)
    leaders = world.Split(0 if not comm.rank else MPI.UNDEFINED, gid)
    r = object.__new__(ResponseSession)
    r.context = NS(plan=plan, group=group, solver_comm=comm, leaders=leaders,
                   is_leader=not comm.rank, field_group=0, _error_comm=world, closed=False)
    r._execution_mode = mode
    r._measurements = _Measurements()
    r.closed = r.failed = False
    r._field_contracts = r._response_phase = None
    r.step_index = 0
    r._A = np.zeros((len(group.point_ids) if gid else n, 3))
    r._local_rows = list(group.point_ids)
    if not gid:
        rows = np.flatnonzero(owners == rank)[::-1]
        r._field_local_rows = tuple(map(int, rows))
        r._route_groups = list(map(int, ids[rank::fields]))
    direct.configure(r)
    assert r._direct_enabled
    if hot and mode == 'performance':
        relay_fixture(r._direct_routes)

    def adapter(p):
        def emit(a):
            assert a.tobytes() == drives[p].tobytes(), (rank, step, p)
            seen.append(p)
            if fault and rank == 15 and step == 7 and p == n-2:
                raise RuntimeError('synthetic material failure')
            return -a[::-1] + (p + comm.rank if p % 3 else p)
        return NS(step=emit)

    r._adapters = {p: adapter(p) for p in group.point_ids}
    r.bindings = {p: NS(backend=NS(reduction='sum' if p % 3 else 'leader'))
                  for p in group.point_ids}
    for step in range(48):
        drives = np.arange(3*n, dtype=float).reshape(n, 3)/8 + step/16
        if step % 6 < 4:
            drives[:] = drives[0]
        drives[:, 1] = -0.
        if step % 6 == 3:
            drives[-1, 1] = 0.
        seen = []
        payload = None
        if not gid:
            payload = drives[rows] if mode == 'performance' else drives
        try:
            result = r._step_from_field(payload, None)
        except ValueError as exc:
            assert fault and mode == 'checked' and step == 7 and r.failed, str(exc)
            assert 'synthetic material failure' in str(exc), str(exc)
            assert r.step_index == 7
            assert world.allreduce(1) == 16
            break
        assert not fault or step < 7 or (mode == 'performance' and rank not in (0, 15))
        assert r.step_index == step+1 and not r.failed
        if gid:
            assert seen == list(group.point_ids)
            assert r._A.tobytes() == drives[r._local_rows].tobytes()
            assert getattr(r, '_inflight_current_sum', None) is None
        else:
            expected = np.empty_like(drives)
            for p, g in enumerate(ids):
                k = sizes[g-1] if p % 3 else 1
                expected[p] = k*(p-drives[p, ::-1]) + k*(k-1)//2
            got = result if mode == 'performance' else result[rows]
            assert got.tobytes() == expected[rows].tobytes(), (rank, step)
            if mode == 'checked' and rank == 0:
                assert result.tobytes() == expected.tobytes()
    comm.Free()
    if leaders:
        leaders.Free()
    world.Barrier()
    if not rank:
        print('PASS', fields, sizes, mode, 'hot', hot, 'fault', fault, r.step_index, flush=True)


if __name__ == '__main__':
    if world.size != 16 or not __debug__:
        raise RuntimeError('requires 16 ranks and enabled assertions')
    if '--abort' in sys.argv:
        run(4, (3, 4, 5), 'performance', hot=True, fault=True)
        raise AssertionError('abort returned')
    for layout in ((4, (4, 4, 4)), (8, (1, 2, 5)), (2, (14,)), (4, (3, 4, 5))):
        for mode in ('checked', 'performance'):
            run(*layout, mode)
    for mode in ('checked', 'performance'):
        run(4, (3, 4, 5), mode, hot=True)
    run(4, (3, 4, 5), 'checked', hot=True, fault=True)
