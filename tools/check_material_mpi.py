"""Run with mpirun -np 16 python -m mpi4py. Synthetic callbacks only."""
from pathlib import Path
from statistics import median
from types import SimpleNamespace as NS
import sys
import math

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy import _direct_response as direct
from salmonpy.distributed import ParallelPlan, SolverGroup
from salmonpy.material_response import ResponseSession, _Measurements

world = MPI.COMM_WORLD
rank = world.rank
if not __debug__ or world.size != 16:
    raise RuntimeError('requires assertions and 16 ranks')


class Logical:
    """Only substitute topology discovery. Both communicator splits are real."""
    def __init__(self, color, comm=world):
        self.color = color
        self.comm = comm
        self.size = comm.size
        self.rank = comm.rank
        self.Split = comm.Split

    def Split_type(self, kind, key):
        assert kind == MPI.COMM_TYPE_SHARED
        return self.comm.Split(self.color, key)


class Trace:
    def __init__(self, comm):
        self.comm = comm
        self.packets = []

    def __getattr__(self, name):
        return getattr(self.comm, name)

    def Bcast(self, buf, root):
        self.packets.append(buf.nbytes)
        self.comm.Bcast(buf, root=root)


def drive_test(tree, n):
    comm = Trace(tree or world)
    pattern = (0, ())
    same = np.tile([1., -0., np.nextafter(0., 1.)], (n, 1))
    signed = same.copy()
    signed[1, 1] = 0.
    changed = same.copy()
    changed[-1, 2] = np.nextafter(1., 2.)
    packets = []
    for a in (same, same, -same, signed, changed, same, same, same, changed):
        buf = a.copy() if rank == 0 else np.full_like(a, np.nan)
        comm.packets.clear()
        pattern = direct._adaptive_drives(comm, buf, pattern)
        assert buf.tobytes() == a.tobytes()
        assert all(p == pattern for p in world.allgather(pattern))
        packets.append(tuple(comm.packets))
    assert packets[2] == (32,)
    assert packets[3] == (32, n*24-32)
    assert packets[8] == (n*24,)
    assert all(sum(p) <= n*24 for p in packets)
    assert all(p == packets for p in world.allgather(packets))
    return sum(map(sum, packets))


def session(comm, group, mode):
    r = object.__new__(ResponseSession)
    r.context = NS(group=group, solver_comm=comm, is_leader=not comm.rank,
                   _error_comm=world, closed=False)
    r._execution_mode = mode
    r._measurements = _Measurements()
    r.closed = r.failed = False
    r._field_contracts = r._response_phase = None
    r.step_index = 0
    return r


def sum_test(tree, mode, current_tree, hard):
    points = tuple(range(16))
    r = session(world, SolverGroup('m', tuple(range(16)), points), mode)
    r._material_tree = tree
    r._current_tree = current_tree
    r.bindings = dict.fromkeys(points, NS(backend=NS(reduction='sum')))
    data = np.arange(48, dtype=float).reshape(16, 3) + rank
    data[:, 1] = -0.
    if hard == 'fractional':
        data = np.random.default_rng(128+rank).uniform(-1., 1., data.shape)
    if hard == 'cancellation':
        for i in points:
            data[i, 0] = (2.**54, 1., -2.**54, 0.)[(rank+i) % 4]
            data[i, 2] = (2.**54, -2.**54, 1., 0.)[(rank+i) % 4]
    seen = []
    def step(i):
        def emit(_):
            seen.append(i)
            return data[i]
        return NS(step=emit)
    r._adapters = {i: step(i) for i in points}
    result, error, origin = r._material_update(data, None, field_packets=False,
                                              fail_fast=mode == 'performance')
    assert error is None and origin is None and seen == list(points)
    ref = data.copy()
    if mode == 'checked':
        for row in ref:
            world.Allreduce(MPI.IN_PLACE, row, op=MPI.SUM)
    elif current_tree is None:
        world.Reduce(MPI.IN_PLACE if not rank else ref, ref if not rank else None, root=0)
    else:
        # Independent reference for the two-stage reduction order.
        for group in (tree.local, tree.peers):
            if group is not None and group.size > 1:
                group.Reduce(MPI.IN_PLACE if not group.rank else ref, ref if not group.rank else None, root=0)
    if not rank or mode == 'checked':
        assert result.tobytes() == ref.tobytes()
    terms = world.gather(data, root=0)
    if not rank:
        accurate = np.array([[math.fsum(t[i, j] for t in terms) for j in range(3)] for i in points])
        return result, np.max(abs(result-accurate))
    return result, None


def topology(name, color):
    tree = direct._MaterialTree.create(world if color is None else Logical(color))
    if color is not None:
        assert tree is not None
    try:
        for n in (2, 64, 4097):
            sent = drive_test(tree, n)
            if not rank:
                print('A', name, n, sent, 9*24*n, flush=True)
        for hard in ('exact', 'fractional', 'cancellation'):
            checked, err_checked = sum_test(None, 'checked', None, hard)
            flat, err_flat = sum_test(None, 'performance', None, hard)
            default, _ = sum_test(tree, 'performance', None, hard)
            both, err_tree = sum_test(tree, 'performance', tree, hard)
            if not rank:
                assert flat.tobytes() == default.tobytes()
                if hard == 'exact':
                    assert checked.tobytes() == flat.tobytes() == both.tobytes()
                print('SUM', name, hard, 'errors_checked_flat_tree', err_checked, err_flat, err_tree,
                      'checked_delta', np.max(abs(checked-flat)),
                      'tree_delta', np.max(abs(both-flat)),
                      'tree_changed', np.count_nonzero(both.view('u8') != flat.view('u8')), flush=True)
    finally:
        if tree is not None:
            tree.close()


class Wire:
    def __init__(self, seen):
        self.seen = seen
        self.stamps = []

    def __getattr__(self, name):
        return getattr(world, name)

    def Isend(self, block, dest, tag):
        if tag == 27104:
            self.stamps.append((dest, len(self.seen), block.nbytes))
        return world.Isend(block, dest=dest, tag=tag)


def overlap(mode, enable, kind, hierarchical=False):
    field = rank < 12
    points = tuple(range(12))
    groups = (SolverGroup('f', points, role='field'), SolverGroup('m', tuple(range(12, 16)), points))
    plan = ParallelPlan(groups)
    plan.validate(16)
    gid = int(not field)
    comm = world.Split(gid, rank)
    leaders = world.Split(0 if not comm.rank else MPI.UNDEFINED, gid)
    r = session(comm, groups[gid], mode)
    c = r.context
    c.plan, c.field_group, c.leaders = plan, 0, leaders
    r._A = np.zeros((12, 3))
    r._local_rows = [] if field else list(points)
    if field:
        r._field_local_rows = (rank,)
        r._route_groups = [1]
    direct.configure(r)
    if hierarchical and not field:
        r._material_tree = direct._MaterialTree.create(Logical(comm.rank//2, comm))
    if not enable and c.is_leader and not field:
        r._direct_routes.current_prefix = ()
    seen = []
    wire = c._error_comm = Wire(seen)
    summed = set(points if kind == 'sum' else (3, 4, 5) if kind == 'mixed' else ())
    r.bindings = {i: NS(backend=NS(reduction='sum' if i in summed else 'leader'))
                  for i in r._local_rows}
    def adapter(i):
        def emit(a):
            assert a.tobytes() == drives[i].tobytes()
            seen.append(i)
            return a + comm.rank if i in summed else a
        return NS(step=emit)
    r._adapters = {i: adapter(i) for i in r._local_rows}
    times = []
    firsts = []
    for trial in range(26):
        drives = np.full((12, 3), float(trial))
        drives[:, 1] = -0.
        if trial % 5 == 4:
            drives[-1, 1] = 0.
        expect = drives.copy()
        for i in summed:
            expect[i] = 4*drives[i]+6
        seen.clear()
        wire.stamps.clear()
        world.Barrier()
        start = MPI.Wtime()
        result = r._step_from_field(drives if field else None, None)
        elapsed = world.reduce(MPI.Wtime()-start, op=MPI.MAX)
        if not rank and trial >= 2:
            times.append(elapsed*1e6)
        if field:
            got = result if mode == 'performance' else result[rank:rank+1]
            assert got.tobytes() == expect[rank:rank+1].tobytes()
            if rank == 0 and mode == 'checked':
                assert result.tobytes() == expect.tobytes()
        else:
            assert seen == list(points) and r._A.tobytes() == drives.tobytes()
            assert getattr(r, '_inflight_current_sum', None) is None
        if rank == 12 and mode == 'performance':
            assert [(p, n) for p, _, n in wire.stamps] == [(i, 24) for i in points]
            stamps = [s for _, s, _ in wire.stamps]
            if not enable or kind == 'sum':
                assert stamps == [12]*12
            elif kind == 'leader':
                assert stamps == list(range(1, 9))+[12]*4
            else:
                assert stamps[:3] == [1, 2, 3] and min(stamps[3:6]) >= 6
            firsts.append(stamps[0])
    start_at = world.bcast(firsts, root=12)
    if not rank:
        print('J', kind, mode, int(enable), int(hierarchical), round(median(times), 2),
              'first_after', min(start_at, default=12), flush=True)
    if hierarchical and not field:
        r._material_tree.close()
    comm.Free()
    if leaders:
        leaders.Free()


physical = world.Split_type(MPI.COMM_TYPE_SHARED, key=rank)
assert physical.size == 16
physical.Free()
assert direct._MaterialTree.create(world) is None
for name, color in [('flat', None), ('four', rank//4), ('interleaved', rank%4),
                    ('uneven', min(rank//5, 3))]:
    topology(name, color)
trial = int(sys.argv[1]) if len(sys.argv) > 1 else 1
for kind in ('leader', 'mixed', 'sum'):
    overlap('checked', False, kind)
    for enabled in ((False, True) if trial % 2 else (True, False)):
        overlap('performance', enabled, kind)
    overlap('performance', True, kind, hierarchical=True)
