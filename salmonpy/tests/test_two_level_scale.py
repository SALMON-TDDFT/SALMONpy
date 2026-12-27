"""Synthetic plans and recording MPI doubles. No solver or actual communicator."""
from collections import Counter
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
import os
import unittest
from unittest.mock import patch

import numpy as np

from salmonpy import _direct_response as direct
from salmonpy.material_response import ResponseSession
if __package__:
    from .test_direct_response import Domain
else:
    from test_direct_response import Domain
from tools.model_two_level_mpi import FIELD, WORLD, LAYOUTS, owners, traffic


class FugakuProfile(unittest.TestCase):
    def test_mock_orbital_routes(self):
        from tools.model_two_level_mpi import orbital_exchange
        for counts in ([8]*64, [7, 9]*32, [0, 16]*32):
            # Independently replay 8-row blocks through the 8 x 8 grid.
            mail = Counter()
            col = 0
            for rank, width in enumerate(counts):
                for j in range(col, col + width):
                    for row in range(8):
                        mail[rank, row*8+j//8 % 8] += 1024*16
                col += width
            cost = orbital_exchange(1, 6, counts=counts)
            remote = {k: v for k, v in mail.items() if k[0] != k[1]}
            inter = sum(v for (a, b), v in remote.items() if a//4 != b//4)
            self.assertEqual(cost['calls'], 192)
            self.assertEqual(cost['hybrid_calls'], 248)
            self.assertEqual(cost['hybrid_bytes'], sum(remote.values())*248)
            self.assertEqual(cost['hybrid_saved_bytes'], sum(remote.values())*24)
            self.assertEqual(cost['bytes'], sum(remote.values())*192)
            self.assertEqual(cost['messages'], len(remote)*192)
            self.assertEqual(cost['inter_bytes'], inter*192)
            self.assertEqual(cost['peak_array_allocations'], 0 if counts[0] == 8 else 384)
            self.assertLess(cost['bytes'], cost['legacy_bytes'])
        self.assertEqual(cost['peak_scratch'], (3 << 20)+256)
        self.assertEqual(cost['peak_core_arrays'], 48 << 20)
        self.assertEqual(cost['peak_over_mean'], 2)
        local = orbital_exchange(1, 6, counts=[8]*61)
        self.assertEqual(local['route'], 'local')
        for key in ('calls', 'bytes', 'messages', 'peak_scratch', 'peak_array_allocations'):
            self.assertEqual(local[key], 0)
        tail = orbital_exchange(1, 6, counts=[8]*62+[5, 0])
        self.assertEqual(tail['peak_scratch'], 8192*16)
        self.assertEqual(tail['peak_array_allocations'], 192)

    def test_weak_scaling(self):
        from tools.model_two_level_mpi import fugaku_profile, field_step
        for nodes in (1000, 5000, 10000, 160000):
            p = fugaku_profile(nodes)
            f, g = p['fields'], p['groups']
            self.assertEqual(f+64*g, nodes*4)
            self.assertEqual(p['ptcn']['calls'], 104)
            hybrid = p['ptcn']['hybrid_norm_and_mixing']
            self.assertEqual(hybrid['calls'], 120)
            self.assertEqual(hybrid['tree_stages'], 1440)
            self.assertEqual(hybrid['saved_tree_stages'], 192)
            self.assertEqual(hybrid['saved_tree_bytes'], g*16*8*126)
            self.assertEqual(hybrid['tree_bytes'], g*126*8*(10*8+16*55))
            self.assertEqual(p['ptcn']['projection']['bytes'], g*192*(56 << 20))
            self.assertEqual(p['ptcn']['alternatives']['uneven']['bytes'], g*192*(113 << 19))
            self.assertEqual(p['ptcn']['alternatives']['empty']['bytes'], g*192*(60 << 20))
            self.assertEqual(p['ptcn']['tree_bytes'], g*126*8*(8*8+16*55))
            self.assertEqual(p['field']['reductions'], 22)
            self.assertEqual(p['field']['sends'], 114*f)
            self.assertEqual(p['field']['waits'], 45)
            self.assertEqual(field_step(f, mask=7)['waits'], 57)
            # Split E/H, old product, reconstructed x, LD aux/ports, diagnostic output.
            full = (12+3+3+12+9+3)*(18**3-16**3)
            self.assertEqual(p['field']['halo_bytes'], f*8*(full+12*(7*256+4*16)))
            self.assertLessEqual(p['links']['hot']['aj_bytes']*8, 9*p['links']['hot']['direct'])
            self.assertGreater(p['four_saves']['io'], p['no_save']['io'])
            self.assertEqual(p['four_saves']['scratch'], f)
        self.assertEqual(p['no_save']['inodes'], 153)
        self.assertEqual(p['four_saves']['inodes'], 41800)


class MaterialTrees(unittest.TestCase):
    def test_material_scale_and_order(self):
        from tools.model_two_level_mpi import material_summary, material_tree
        sweep = material_summary()
        self.assertEqual(len(sweep), 56)
        self.assertEqual(len({(x['r'], x['placement'], x['algorithm']) for x in sweep}), 56)
        for x in sweep:
            if x['r'] == 64 and x['algorithm'] == 'hierarchical':
                combined = x['cases']['variable']['combined']
                self.assertEqual(combined['inter_bytes'], 9744*15*384)
                self.assertEqual(combined['stages'], 12)
        for row in sweep:
            r, k, groups = row['r'], row['k'], row['groups']
            self.assertEqual(groups*k, 77952)
            for case, stats in row['cases'].items():
                total = stats['combined']
                hybrid = row['drive_only'][case]
                self.assertEqual(hybrid['J'], stats['J'])
                self.assertEqual(hybrid['A']['calls'], stats['A']['calls']*(1+r//4))
                self.assertLessEqual(hybrid['A']['inter_bytes'], stats['A']['inter_bytes'])
                self.assertEqual(hybrid['combined']['inter_bytes'],
                                 hybrid['A']['inter_bytes']+stats['J']['inter_bytes'])
                payload = 24*k + (32 if case == 'uniform' and k > 1 else 24*k)
                self.assertEqual(total['inter_bytes']+total['intra_bytes'], payload*groups*(r-1))
                if row['algorithm'] == 'hierarchical':
                    self.assertEqual(total['inter_bytes'], payload*groups*(r//4-1))
                    n = 3 if case == 'unexpected_transition' else 2
                    self.assertEqual(total['stages'], n*(r.bit_length()-1))
                    self.assertEqual(total['inter_stages'], n*((r//4).bit_length()-1))
        for algorithm in ('serial', 'low_first', 'high_first', 'hierarchical'):
            for nodes in ([0], [0,1,0,1,0,2,2], [i//4 for i in range(64)]):
                have = {0}
                for stage in material_tree(nodes, algorithm):
                    self.assertEqual(len(set(v for edge in stage for v in edge)), 2*len(stage))
                    self.assertTrue(all(a in have and b not in have for a,b in stage))
                    have.update(b for a,b in stage)
                self.assertEqual(have, set(range(len(nodes))))

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum', IN_PLACE=object()))})
    def test_material_replay(self):
        from tools.model_two_level_mpi import material_tree, material_cost
        from salmonpy.distributed import SolverGroup
        from mpi4py import MPI
        size = 64
        ids = tuple(range(8))
        group = SolverGroup('matter', range(size), ids)
        uniform = np.tile([-0., 1., 2.], (8,1))
        variable = np.arange(24, dtype=float).reshape(8,3)
        variable[0,0] = -0.
        for nodes in ([i//4 for i in range(size)], [i%16 for i in range(size)]):
            for algorithm in ('serial', 'low_first', 'high_first', 'hierarchical'):
                stages = material_tree(nodes, algorithm)
                for values, pattern, packets in ((variable, (0, ()), [192]),
                                                  (uniform, (2, ()), [32]),
                                                  (variable, (2, ()), [32,160])):
                    sent = []
                    trace = Counter()
                    def transfer(kind, src, dst, array):
                        scope = 'intra' if nodes[src] == nodes[dst] else 'inter'
                        trace[kind, scope+'_messages'] += 1
                        trace[kind, scope+'_bytes'] += array.nbytes
                        return array.copy()
                    # Bcast root posts packets; peers consume the routed copies.
                    for rank in range(size):
                        def bcast(buf, root):
                            self.assertEqual(root, 0)
                            if rank == 0:
                                copies = {0:buf.copy()}
                                for stage in stages:
                                    for a,b in stage:
                                        copies[b] = transfer('A', a, b, copies[a])
                                sent.append(copies)
                            buf[:] = sent[comm.index][rank]
                            comm.index += 1
                        comm = NS(rank=rank, size=size, Bcast=bcast, index=0)
                        data = values.copy() if not rank else np.empty_like(values)
                        direct._adaptive_drives(comm, data, pattern)
                        self.assertEqual(data.tobytes(), values.tobytes())
                        self.assertEqual(comm.index, len(packets))
                    # Stage the contributions before the in-place root call.
                    blocks = {}
                    for rank in reversed(range(size)):
                        def reduce(data, result, op, root):
                            self.assertEqual((op,root), ('sum',0))
                            self.assertEqual(data is MPI.IN_PLACE, rank == 0)
                            blocks[rank] = (result if rank == 0 else data).copy()
                            if not rank:
                                for stage in reversed(stages):
                                    for a,b in stage:
                                        blocks[a] += transfer('J', b, a, blocks[b])
                                result[:] = blocks[0]
                        session = object.__new__(ResponseSession)
                        session.context = NS(group=group, is_leader=not rank,
                            solver_comm=NS(size=size, rank=rank, Reduce=reduce))
                        session.bindings = dict.fromkeys(ids, NS(backend=NS(reduction='sum')))
                        session._execution_mode = 'performance'
                        session._adapters = dict.fromkeys(ids, NS(step=lambda value: value+rank))
                        result, err, _ = session._material_update(values, None,
                            field_packets=False, fail_fast=True)
                        self.assertIsNone(err)
                    np.testing.assert_array_equal(result, values*size+sum(range(size)))
                    model = material_cost(nodes, algorithm, 1, packets, [192])
                    for kind in ('A','J'):
                        for scope in ('intra','inter'):
                            for unit in ('bytes','messages'):
                                key = scope+'_'+unit
                                self.assertEqual(trace[kind,key], model[kind][key])

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum', IN_PLACE=object(),
                                                   COMM_TYPE_SHARED=1, UNDEFINED=-1))})
    def test_material_tree_transport(self):
        from mpi4py import MPI
        from salmonpy.distributed import SolverGroup
        for nodes in ([i//4 for i in range(64)], [i%16 for i in range(64)], [2,1,2,0,1,1,2]):
            ids = tuple(range(8))
            group = SolverGroup('matter', range(len(nodes)), ids)
            members = {n: [i for i, v in enumerate(nodes) if v == n] for n in nodes}
            domains = {n: Domain(len(ranks)) for n, ranks in members.items()}
            peers = Domain(len(domains))
            leaders = [ranks[0] for ranks in members.values()]
            freed = []
            same = np.tile([1., -0., 2.], (8,1))
            variable = np.arange(24., dtype=float).reshape(8,3)
            def endpoint(domain, index):
                comm = domain.endpoint(index)
                comm.Free = lambda: freed.append((id(domain), index))
                def reduce(send, out, op, root):
                    self.assertEqual((op, root), ('sum', 0))
                    self.assertEqual(send is MPI.IN_PLACE, index == 0)
                    data = comm.allgather((out if index == 0 else send).copy())
                    if not index:
                        out[:] = np.sum(data, axis=0)
                comm.Reduce = reduce
                return comm
            def worker(rank):
                node = nodes[rank]
                def local(kind, key):
                    self.assertEqual((kind, key), (1, rank))
                    return endpoint(domains[node], members[node].index(rank))
                def split(color, key):
                    self.assertEqual((color, key), (0 if rank in leaders else -1, rank))
                    return endpoint(peers, leaders.index(rank)) if color == 0 else None
                comm = NS(rank=rank, size=len(nodes), Split_type=local, Split=split)
                session = object.__new__(ResponseSession)
                session.context = NS(group=group, is_leader=not rank, solver_comm=comm, _error_comm=NS())
                session._execution_mode = 'performance'
                session._current_tree = session._material_tree = direct._MaterialTree.create(comm)
                session.bindings = dict.fromkeys(ids, NS(backend=NS(reduction='sum')))
                session._adapters = dict.fromkeys(ids, NS(step=lambda value: value+rank))
                try:
                    for sample in (same, same, same, variable):
                        buf = sample.copy() if rank == 0 else np.full_like(sample, np.nan)
                        direct.send_drives(session.context, NS(drives=()), None, buf, session=session)
                        self.assertEqual(buf.tobytes(), sample.tobytes())
                        current, error, _ = session._material_update(buf, None, field_packets=False, fail_fast=True)
                        self.assertIsNone(error)
                        if not rank:
                            np.testing.assert_array_equal(current, sample*len(nodes)+sum(range(len(nodes))))
                finally:
                    session._material_tree.close()
            with ThreadPoolExecutor(len(nodes)) as pool:
                list(pool.map(worker, range(len(nodes))))
            self.assertEqual(len(freed), len(nodes)+len(leaders))
            self.assertEqual(len(set(freed)), len(freed))
            # Two full broadcasts, one uniform, one split transition, four SUMs.
            self.assertEqual(len(peers.trace), 9*len(leaders))

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(COMM_TYPE_SHARED=1, UNDEFINED=-1))})
    def test_material_tree_fallback(self):
        from unittest.mock import Mock
        for local_size in (1, 4):
            local = NS(rank=0, size=local_size, Free=Mock())
            peers = NS(size=4, Free=Mock())
            comm = NS(rank=0, size=4, Split_type=Mock(return_value=local), Split=Mock(return_value=peers))
            self.assertIsNone(direct._MaterialTree.create(comm))
            local.Free.assert_called_once_with()
            self.assertEqual(peers.Free.call_count, int(local_size == 1))
        self.assertIsNone(direct._MaterialTree.create(NS(size=64)))

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum', IN_PLACE=object(),
                                                   COMM_TYPE_SHARED=1, UNDEFINED=-1))})
    def test_material_tree_roundoff(self):
        from fractions import Fraction
        from mpi4py import MPI
        # Exactly sum the input binary64 values, including a cancellation case.
        data = np.array([[1e16, 1., 0., 0., -1e16, 1., 0., 0.],
                         [.1, .2, .3, .4, .5, .6, .7, .8],
                         [2.**-40, 1., -1., 2.**-41, 0., 0., 0., 0.]]).T.copy()
        exact = [sum(map(Fraction.from_float, column)) for column in data.T]
        self.assertEqual(exact[0], 2)
        outputs = []
        for nodes in ([i//4 for i in range(8)], [i%2 for i in range(8)]):
            local = [Domain(4), Domain(4)]
            peers = Domain(2)
            def endpoint(domain, rank):
                comm = domain.endpoint(rank)
                comm.Free = lambda: None
                def reduce(send, out, op, root):
                    values = comm.allgather((out if send is MPI.IN_PLACE else send).copy())
                    if rank == root:
                        out[:] = values[0]
                        for other in values[1:]:
                            out += other
                comm.Reduce = reduce
                return comm
            def worker(rank):
                node = nodes[rank]
                index = nodes[:rank].count(node)
                comm = NS(rank=rank, size=8,
                          Split_type=lambda kind, key: endpoint(local[node], index),
                          Split=lambda color, key: endpoint(peers, node) if not index else None)
                tree = direct._MaterialTree.create(comm)
                try:
                    return tree.sum_current(data[rank:rank+1].copy(), (42,), (0,))
                finally:
                    tree.close()
            with ThreadPoolExecutor(8) as pool:
                results = list(pool.map(worker, range(8)))
            self.assertTrue(all(row is None for row in results[1:]))
            answer = results[0][0]
            outputs.append(answer[0])
            self.assertEqual(answer.dtype, np.float64)
            # At most three sequential local additions and one peer addition.
            gamma = Fraction(4, 2**53-4)
            for value, reference, column in zip(answer, exact, data.T):
                error = abs(Fraction.from_float(value) - reference)
                self.assertLessEqual(error, gamma*sum(abs(Fraction.from_float(v)) for v in column))
            self.assertEqual(answer[2], exact[2])
        self.assertEqual(outputs, [0., 2.])

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum', IN_PLACE=object(),
                                                   COMM_TYPE_SHARED=1, UNDEFINED=-1))})
    def test_drive_tree_preserves_solver_sum(self):
        from mpi4py import MPI
        from salmonpy.distributed import SolverGroup
        from tools.model_two_level_mpi import material_cost
        size = 64
        points = tuple(range(8))
        group = SolverGroup('matter', range(size), points)
        same = np.tile([-0., 1., np.nextafter(0., 1.)], (8, 1))
        variable = np.arange(24., dtype=float).reshape(8, 3)
        # A sequential solver SUM gives 1, a local-first SUM can give 0 or 2.
        terms = [1e16, 1., 0., 0., -1e16, 1.] + [0.]*(size-6)
        for nodes, algorithm in (([i//4 for i in range(size)], 'low_first'),
                                 ([i%16 for i in range(size)], 'high_first')):
            world = Domain(size)
            peers = Domain(16)
            local = [Domain(4) for _ in range(16)]
            received = [[] for _ in nodes]
            def worker(rank):
                comm = world.endpoint(rank)
                node = nodes[rank]
                index = nodes[:rank].count(node)
                def split(color, key):
                    if index:
                        return None
                    rep = peers.endpoint(node)
                    broadcast = rep.Bcast
                    def bcast(buf, root):
                        if node:
                            received[rank].append(buf.nbytes)
                        broadcast(buf, root)
                    rep.Bcast = bcast
                    rep.Free = lambda: None
                    return rep
                def shared(kind, key):
                    sub = local[node].endpoint(index)
                    sub.Free = lambda: None
                    return sub
                comm.Split_type, comm.Split = shared, split
                def reduce(send, out, op, root):
                    self.assertEqual((op, root), ('sum', 0))
                    self.assertEqual(send is MPI.IN_PLACE, rank == 0)
                    data = comm.allgather((out if not rank else send).copy())
                    if not rank:
                        out[:] = data[0]
                        for row in data[1:]:
                            out += row
                comm.Reduce = reduce
                session = object.__new__(ResponseSession)
                session.context = NS(group=group, is_leader=not rank, solver_comm=comm, _error_comm=NS())
                session._execution_mode = 'performance'
                session._current_tree = None
                session._material_tree = direct._MaterialTree.create(comm)
                session.bindings = dict.fromkeys(points, NS(backend=NS(reduction='sum')))
                session._adapters = dict.fromkeys(points, NS(step=lambda _: [terms[rank], rank, 1.]))
                try:
                    for sample in (same, same, same, variable):
                        buf = sample.copy() if not rank else np.full_like(sample, np.nan)
                        direct.send_drives(session.context, NS(drives=()), None, buf, session=session)
                        self.assertEqual(buf.tobytes(), sample.tobytes())
                        result, error, _ = session._material_update(buf, None, field_packets=False, fail_fast=True)
                        self.assertIsNone(error)
                        if not rank:
                            expected = np.tile([1., sum(range(size)), size], (8, 1))
                            self.assertEqual(result.tobytes(), expected.tobytes())
                finally:
                    session._material_tree.close()
            with ThreadPoolExecutor(size) as pool:
                list(pool.map(worker, range(size)))
            packets = [192, 192, 32, 32, 160]
            self.assertEqual([v for v in received if v], [packets]*15)
            flat = material_cost(nodes, algorithm, 1, packets, [192]*4)
            self.assertEqual(4*sum(map(sum, received)), flat['A']['inter_bytes'])
            self.assertEqual(len(world.trace), 4*size)

    def test_order_sensitive_sum(self):
        from tools.model_two_level_mpi import material_tree
        answers = []
        for algorithm in ('low_first', 'hierarchical'):
            data = [1e16, 1., 0., 0., -1e16, 1.] + [0.]*10
            for stage in reversed(material_tree([i//4 for i in range(16)], algorithm)):
                for a,b in stage:
                    data[a] += data[b]
            answers.append(data[0])
        self.assertEqual(answers, [2., 0.])


class ScaleModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._reports = {}
        cls.addClassCleanup(cls._reports.clear)

    def _projection(self, model, layout):
        # Only unmodified default layouts. Patched policies and custom inputs
        # call the model directly. Never share mutable results between tests.
        key = model, layout
        if key not in self._reports:
            self._reports[key] = model(WORLD, FIELD, 64, 8, layout)
        return deepcopy(self._reports[key])

    def test_relay_latency(self):
        saves = direct._relay_saves_latency
        groups = {1: range(32), 2: range(32, 64)}
        for parents in ({}, {2: 1}):
            self.assertFalse(saves(groups, parents, {1: 0, 2: 0}, 0, 256))
            self.assertTrue(saves(groups, parents, {1: 1, 2: 2}, 0, 256))
        # Two saved startups just cover the extra A/J hop.
        self.assertFalse(saves({1: [3, 4]}, {}, {1: 1}, 0, 256))
        self.assertTrue(saves({1: [3, 4, 5]}, {}, {1: 1}, 0, 256))

    def test_single_pass_grouping_matches_route_model(self):
        from salmonpy.distributed import ParallelPlan, _plan_groups
        class ReadOnce(dict):
            __getitem__ = dict.pop

        for coordinate in (False, True):
            for fields, k, n in ((8, 4, 13), (8, 4, 3), (16, 4, 2), (17, 5, 15), (5, 3, 7), (3, 8, 5)):
                shape, grid = (8*fields, 32, 32), (fields, 1, 1)
                points = {i+9: (1+(7*i)%(shape[0]-2), 1+i%30, 2) for i in range(k*n)}
                plans = [ParallelPlan.regular(field_ranks=fields, material_groups=n,
                         ranks_per_group=1, points_per_group=k, first_point=9,
                         group_by_stripe=flag) for flag in (False, True)]
                expected = []
                for plan in plans:
                    report = direct.compare_field_grids(plan, points, shape, [grid],
                              coordinate=coordinate)['candidates'][0]
                    expected.append((report['aj_messages'], report['peak_messages'],
                                     report['multi_rank_groups']))
                cells = ReadOnce(points)
                actual = direct._grouping_costs(_plan_groups(plans[0]), cells,
                                                shape, grid, coordinate)
                self.assertFalse(cells)
                self.assertEqual(actual, tuple(expected))

    def test_collective_grid_grouping(self):
        from salmonpy.distributed import ParallelPlan
        from salmonpy.errors import InputError

        class Cells(dict):
            def __getitem__(self, key):
                reads.append(key)
                return super().__getitem__(key)

        for coordinate in (False, True):
            for case in ('packed', 'plain', 'missing', 'size', 'single'):
                domain = Domain(8)
                reads = []
                points = Cells({i: (3+8*(i//4 if case == 'plain' else i%4), 3+i, 3)
                                for i in range(16)})
                args = dict(points=points, shape=(32,)*3, grid=(4,1,1), coordinate=coordinate,
                            field_ranks=4, material_groups=4, ranks_per_group=2 if case == 'size' else 1,
                            points_per_group=1 if case == 'single' else 4, prefix='cell-', first_group=5)
                if case == 'missing':
                    del points[7]

                def worker(rank):
                    comm = domain.endpoint(rank)
                    try:
                        return ParallelPlan.for_field_grid(world=comm, **(args if rank == 0 else {}))
                    except InputError as exc:
                        return str(exc)

                with ThreadPoolExecutor(8) as pool:
                    results = list(pool.map(worker, range(8)))
                self.assertEqual(domain.trace, ['collective']*8)
                if case in ('missing', 'size'):
                    self.assertEqual(len(set(results)), 1)
                    self.assertIn('KeyError' if case == 'missing' else 'world rank', results[0])
                    continue
                self.assertCountEqual(reads, [] if case == 'single' else list(range(16)))
                expected = ParallelPlan.for_field_grid(**args)
                for plan in results:
                    self.assertEqual(plan.groups, expected.groups)
                    self.assertEqual(plan._entries.group_by_stripe, case == 'packed')

    def test_grid_grouping_rejects_lower_total_with_worse_peak_or_split(self):
        from salmonpy.distributed import ParallelPlan
        args = dict(field_ranks=4, material_groups=4, ranks_per_group=1, points_per_group=4)
        shape, grid = (32,)*3, (4, 1, 1)
        baseline = ParallelPlan.regular(**args)
        for xs, expected in (
            ([24, 24, 24, 3, 24, 8, 27, 24, 3, 16, 27, 3, 11, 19, 27, 24],
             ((25, 7, 4), (23, 8, 4))),
            ([3, 11, 3, 8, 16, 24, 3, 3, 3, 3, 3, 3, 8, 19, 27, 11],
             ((21, 8, 3), (20, 8, 4))),
        ):
            cells = [(x, i+2, 2) for i, x in enumerate(xs)]
            self.assertEqual(direct._grouping_costs(baseline._entries, cells, shape, grid, False),
                             expected)
            chosen = ParallelPlan.for_field_grid(points=cells, shape=shape, grid=grid, **args)
            self.assertEqual(chosen.groups, baseline.groups)

    def test_grid_grouping_shared_faces(self):
        from salmonpy.distributed import ParallelPlan, _plan_groups
        args = dict(field_ranks=4, material_groups=4, ranks_per_group=2, points_per_group=4,
                    first_point=11)
        baseline = ParallelPlan.regular(**args)
        shape, grid = (32,)*3, (4,1,1)
        for coordinate in (False, True):
            for shared in (True, False):
                points = {11+i: ((8*(i%4) or 3) if shared else 3, 2+i, 3) for i in range(16)}
                plan = ParallelPlan.for_field_grid(points=points, shape=shape, grid=grid,
                                                   coordinate=coordinate, **args)
                self.assertEqual(_plan_groups(plan).group_by_stripe, shared)
                before, after = [direct.compare_field_grids(p, points, shape, [grid],
                                 coordinate=coordinate)['candidates'][0] for p in (baseline, plan)]
                self.assertEqual(after['aj_bytes'], before['aj_bytes'])
                self.assertLessEqual(after['peak_messages'], before['peak_messages'])
                self.assertEqual(plan.point_ids, baseline.point_ids)
                if shared:
                    self.assertGreater(after['extra_shared_rows'], 0)
                    self.assertLess(after['aj_messages'], before['aj_messages'])
                else:
                    self.assertEqual(plan.groups, baseline.groups)

    def test_stripe_packing(self):
        from salmonpy.distributed import ParallelPlan, _plan_groups, _plan_blocks, _matches_regular
        from salmonpy.material_response import _regular_gid
        for f, n, k in ((5, 4, 3), (9, 2, 3), (1, 3, 4), (4, 6, 1)):
            args = dict(field_ranks=f, material_groups=n, ranks_per_group=2,
                        points_per_group=k, first_point=17)
            plan = ParallelPlan.regular(**args, group_by_stripe=True)
            plan.validate(f+2*n)
            groups = _plan_groups(plan)
            session = object.__new__(ResponseSession)
            session._transport_plan = plan
            session._transport_rows = None
            session._prepare_transport_order()
            ordered = np.arange(3*n*k, dtype=float).reshape(-1, 3)
            packed = ordered[[p-17 for group in groups for p in group.point_ids]]
            result = np.empty_like(ordered)
            self.assertEqual(session._unpack_current(packed.ravel(), result, None), 0)
            self.assertEqual(result.tobytes(), ordered.tobytes())
            self.assertEqual(plan.point_ids, tuple(range(17, 17+n*k)))
            for i in range(n*k):
                self.assertIn(i+17, groups[_regular_gid(groups, i)].point_ids)
            [(final, desc)] = _plan_blocks(plan)
            self.assertTrue(final)
            self.assertTrue(_matches_regular(ParallelPlan(plan.groups), desc, f, {}))
            plain = ParallelPlan.regular(**args)
            self.assertEqual(_matches_regular(plain, desc, f, {}), plain.groups == plan.groups)
        t = traffic(WORLD, FIELD, 64, 8, 'striped_packed')
        self.assertEqual((t['aj_messages'], t['peak_messages'], t['aj_bytes']), (45184, 4, 3741696))

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max', MIN='min', Status=NS, DOUBLE='double'))})
    def test_stripe_packets(self):
        from salmonpy.distributed import ParallelPlan, _plan_groups
        from salmonpy.material_response import _regular_gid
        data = np.arange(48, dtype=float).reshape(16, 3)
        data[::2, 0] = -0.
        args = dict(field_ranks=4, material_groups=4, ranks_per_group=1, points_per_group=4)
        for coordinate, packed in ((None, True), (False, False), (False, True), (True, False), (True, True)):
            points = {i: (3+8*(i%4 if packed else i//4), 3+i//4 if packed else 3+i%4, 3)
                      for i in range(16)}
            world, leaders, solver = Domain(8), Domain(5), Domain(4)

            def worker(rank):
                if coordinate is None:
                    plan = ParallelPlan.regular(**args)
                else:
                    controls = dict(points=points, shape=(32,)*3, grid=(4,1,1),
                                    coordinate=coordinate, **args) if rank == 0 else {}
                    plan = ParallelPlan.for_field_grid(world=world.endpoint(rank), **controls)
                    self.assertEqual(_plan_groups(plan).group_by_stripe, packed)
                groups = _plan_groups(plan)
                g = max(0, rank-3)
                session = object.__new__(ResponseSession)
                c = session.context = NS(group=groups[g], plan=plan, field_group=0,
                    solver_comm=solver.endpoint(rank) if not g else Domain(1).endpoint(0),
                    is_leader=rank==0 or bool(g), leaders=leaders.endpoint(g), _error_comm=world.endpoint(rank))
                session._execution_mode = 'performance'
                session._local_rows = list(groups[g].point_ids)
                session._response_phase = None
                if not g:
                    session._field_local_rows = tuple(i for i in points if points[i][0]//8 == rank)
                    session._route_groups = [_regular_gid(groups, i) for i in range(rank, 16, 4)]
                    session._A = np.zeros_like(data)
                direct.configure(session)
                local = np.empty((4 if g else 0, 3))
                owned = None if g else data[list(session._field_local_rows)]
                direct.send_drives(c, session._direct_routes, owned, local)
                result = direct.receive_currents(c, session._direct_routes, -local, session._A.shape if not g else ())
                if g:
                    self.assertEqual(local.tobytes(), data[session._local_rows].tobytes())
                else:
                    self.assertEqual(result.tobytes(), (-owned).tobytes())

            with ThreadPoolExecutor(8) as pool:
                list(pool.map(worker, range(8)))
            for tag in (27103, 27104):
                self.assertEqual(sum(x[2]==tag for x in world.trace if isinstance(x, tuple)), 16 if coordinate is None else 4)
            self.assertTrue(all(link.empty() for link in world.links.values()))

    def test_relay_load(self):
        for layout in LAYOUTS:
            t = self._projection(traffic, layout)
            relay = t['relay']
            if layout == 'hot':
                self.assertEqual((relay['setup_probes'], relay['setup_plans']), (0, 64))
                self.assertEqual(relay['helpers'], 35)
                self.assertEqual(relay['peak_messages'], 72)
                self.assertEqual(relay['peak_receives'], 36)
                self.assertEqual(relay['uniform_bytes'], 3743376)
                self.assertEqual(relay['group_uniform_bytes'], 3819584)
                self.assertEqual(relay['uniform_a_only_bytes'], 3976200)
                self.assertEqual(relay['aj_messages'], t['aj_messages']+70)
                self.assertLessEqual(8*relay['aj_bytes'], 9*t['aj_bytes'])
            else:
                self.assertEqual(relay['helpers'], 0)
                self.assertEqual(relay['aj_bytes'], t['aj_bytes'])
        self.assertFalse(direct._relay_partition([(i, 9) for i in range(128)], [1,2], 256, 10**6))
        self.assertFalse(direct._relay_partition([(i, 1) for i in range(128)], [1,2], 256, 48))

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(DOUBLE='double'))})
    def test_relay_bytes_at_scale(self):
        projected = self._projection(traffic, 'hot')
        relay = projected['relay']
        for key in ('aj_bytes', 'uniform_bytes', 'group_uniform_bytes', 'uniform_a_only_bytes'):
            extra = 0
            for count, groups in ((27, 35), (8, 34)):
                distinct = np.arange(groups*8*3, dtype=float).reshape(-1, 3)
                uniform = np.tile([1., -0., 0.], (groups*8, 1))
                repeated = np.repeat(distinct[:groups], 8, axis=0)
                blocks = {'aj_bytes': (distinct, distinct), 'uniform_bytes': (uniform, uniform),
                          'group_uniform_bytes': (repeated, repeated),
                          'uniform_a_only_bytes': (uniform, distinct)}
                for block in blocks[key]:
                    packet = direct._relay_pack(block)
                    extra += count*packet.nbytes
                    target = np.empty_like(block)
                    target.ravel()[:packet.size] = packet.ravel()
                    direct._relay_unpack(target, NS(Get_count=lambda dtype: packet.size))
                    self.assertEqual(target.tobytes(), block.tobytes())
            self.assertEqual(projected['aj_bytes'] + extra, relay[key])

    def test_relay_partition_matches_exhaustive_peak(self):
        # Enumerate feasible helper and peer counts independently of the planner.
        for count, incoming in ((128, 128), (128, 160), (192, 192)):
            sizes = [(i, 1+i % 8) for i in range(count)]
            costs = np.cumsum(sorted(48*n for _, n in sizes))
            messages = count+incoming
            for budget in (48, int(costs[-1])//2, int(costs[-1])):
                helpers = list(range(1000, 1018))
                plan = direct._relay_partition(sizes, helpers, messages, budget, incoming=incoming)
                options = [(max(incoming-m+h, (m+h-1)//h+1), h, m)
                           for h in range(1, len(helpers)+1) for m in range(2*h, count+1)
                           if costs[m-1] <= budget and 4*(m-h) >= messages
                           and 4*((m+h-1)//h+1) <= messages]
                if not options:
                    self.assertFalse(plan)
                    continue
                peers = [p for group in plan.values() for p in group]
                self.assertEqual(len(set(peers)), len(peers))
                self.assertLessEqual(sum(48*sizes[p][1] for p in peers), budget)
                peak = max(incoming-len(peers)+len(plan), 1+max(map(len, plan.values())))
                self.assertEqual((peak, len(plan), len(peers)), min(options))

    def test_mixed_relay_row_peak(self):
        for count, before, after in ((913, 232, 133), (1218, 272, 158)):
            sizes = [(i, 1+i%8) for i in range(count)]
            budget = sum(n*48 for _, n in sizes)
            plan = direct._relay_partition(sizes, range(64), 2*count, budget)
            ordered = sorted(range(count), key=lambda i: sizes[i][1])
            moved = sum(map(len, plan.values()))
            self.assertCountEqual([p for peers in plan.values() for p in peers], ordered[:moved])
            def rows(peers):
                return sum(sizes[p][1] for p in peers)
            span, extra = divmod(moved, len(plan))
            start = 0
            old = []
            for i in range(len(plan)):
                end = start + span + (i < extra)
                old.append(rows(ordered[start:end]))
                start = end
            self.assertEqual((max(old), max(map(rows, plan.values()))), (before, after))

    def test_relay_owner_with_production_thresholds(self):
        field = range(FIELD)
        edges = tuple((FIELD+64*i, np.arange(8*i, 8*i+8)) for i in range(1218))
        routes = direct.Routes(edges, edges, (), (), row_count=8 * len(edges))
        validated = routes.drives
        self.assertFalse(np.shares_memory(validated[0][1], edges[0][1]))
        assignments = {}
        def setup(value, dest, tag):
            if tag == direct._RELAY_PEER:
                assignments[dest] = value
        wire = NS(send=setup, recv=lambda source, tag: source % 8 == 0)
        context = NS(group=NS(role='field'), solver_comm=NS(rank=0), _error_comm=wire)
        load = [0]*16
        load[0], load[1], load[4], load[8] = 19488, 3741696, 8527, 2436
        direct._configure_relay(context, routes, load, field)
        self.assertEqual(len(assignments), 1218)
        self.assertEqual(len(routes.relay.links), 35)
        self.assertEqual(len(routes.relay.drives), 1)
        for helper, rows in routes.relay.links:
            expected = np.concatenate([r for p,r in edges if assignments[p] == helper])
            np.testing.assert_array_equal(rows, expected)
        self.assertEqual([p for p,_ in routes.relay.drives],
                         [p for p,h in assignments.items() if h is None])
        self.assertIs(routes.drives, validated)

    def test_relay_failure_notifies_every_waiter(self):
        field = range(FIELD)
        edges = tuple((FIELD+64*i, np.arange(8*i, 8*i+8)) for i in range(1218))
        routes = direct.Routes(edges, edges, (), (), row_count=8 * len(edges))
        load = [0]*16
        load[0], load[1], load[4], load[8] = 19488, 3741696, 8527, 2436
        probes, replies = [], []
        def receive(source, tag):
            probes.append(source)
            return source % 8 == 0
        wire = NS(send=lambda value, dest, tag: replies.append((dest, tag, value)), recv=receive)
        context = NS(group=NS(role='field'), solver_comm=NS(rank=0), _error_comm=wire)
        for target, name in ((direct, '_relay_assignment'), (direct._Relay, 'validated')):
            probes.clear()
            replies.clear()
            with self.subTest(stage=name), patch.object(target, name, side_effect=MemoryError('plan')):
                with self.assertRaisesRegex(MemoryError, 'plan'):
                    direct._configure_relay(context, routes, load, field)
                self.assertEqual(len(probes), 512)
                self.assertEqual(replies, [(h, direct._RELAY_PLAN, None) for h in probes] +
                                 [(p, direct._RELAY_PEER, None) for p, _ in edges])
                self.assertIsNone(routes.relay)

    def test_relay_probe_failure_drains_before_agreement(self):
        field = range(4)
        load = [0]*16
        load[0], load[4], load[8] = 6, 1, 6
        def worker(rank):
            edges = ()
            if rank == 0:
                edges = tuple((p, [p-4]) for p in range(4, 7))
            elif rank >= 4:
                edges = ((0, [0]),)
            routes = direct.Routes(edges, edges, (), (), row_count=len(edges), relay_node=str(rank))
            comm = domain.endpoint(rank)
            context = NS(group=NS(role='field' if rank < 4 else 'material'),
                         solver_comm=NS(rank=rank), is_leader=True, _error_comm=comm)
            def agree(error):
                failure = next((e for e in comm.allgather(error) if e), None)
                if failure:
                    raise ValueError(failure)
            with self.assertRaisesRegex(ValueError, 'injected'):
                direct._configure_relay(context, routes, load, field, agree=agree)
            self.assertIsNone(routes.relay)

        for stage in ('_idle_candidates', '_node_status'):
            domain = Domain(7)
            with self.subTest(stage=stage), patch.object(direct, '_RELAY_MIN_MESSAGES', 1), patch.object(
                    direct, '_RELAY_SKEW', 1), patch.object(direct, stage,
                    side_effect=MemoryError('injected')), ThreadPoolExecutor(7) as pool:
                list(pool.map(worker, range(7)))
                self.assertTrue(all(link.empty() for link in domain.links.values()))
                if stage == '_idle_candidates':
                    self.assertFalse(domain.links)
                else:
                    self.assertTrue(domain.links)

    def test_relay_wire_error_aborts_without_retry_or_final_vote(self):
        field = range(FIELD)
        edges = tuple((FIELD+64*i, [i]) for i in range(1218))
        load = [0]*16
        load[0], load[1], load[4], load[8] = 19488, 3741696, 8527, 2436
        for stage in (direct._RELAY_PROBE, direct._RELAY_PLAN, direct._RELAY_PEER):
            calls, votes, aborts = Counter(), [], []
            def exchange(value=None, *, tag, **kwargs):
                calls[tag] += 1
                if tag == stage and calls[tag] == 2:
                    raise OSError('wire failure')
                return True
            wire = NS(send=exchange, recv=exchange, Abort=aborts.append)
            context = NS(group=NS(role='field'), solver_comm=NS(rank=0), _error_comm=wire)
            routes = direct.Routes(edges, edges, (), (), row_count=len(edges))
            with self.subTest(stage=stage), self.assertRaises(direct._RelayIOError) as failure:
                direct._configure_relay(context, routes, load, field, agree=votes.append)
            self.assertIsInstance(failure.exception.__cause__, OSError)
            self.assertEqual(calls[stage], 2)
            self.assertEqual(aborts, [1])
            self.assertEqual(votes, [None])
            if stage != direct._RELAY_PEER:
                self.assertEqual(calls[direct._RELAY_PEER], 0)
            if stage == direct._RELAY_PROBE:
                self.assertEqual(calls[direct._RELAY_PLAN], 0)

    def test_idle_suffix_allocations(self):
        owners = (0, 8, 16)
        size = 4096
        minimum = len(owners)*direct._RELAY_MAX_HELPERS
        self.assertIsNone(direct._idle_candidates(0, owners, size, (size-minimum+1, minimum-1)))
        for tail in (minimum, 7*minimum+19):
            seen = set()
            for owner in owners:
                candidates = direct._idle_candidates(owner, owners, size, (size-tail, tail))
                self.assertEqual(len(candidates), direct._RELAY_MAX_HELPERS)
                self.assertTrue(seen.isdisjoint(candidates))
                self.assertGreaterEqual(min(candidates), size-tail)
                self.assertLess(max(candidates), size)
                seen.update(candidates)

    def test_interior_candidates_at_scale(self):
        # Spread active ranks across the entire field, including both ends.
        groups = (WORLD-FIELD)//64
        def scattered(g, k, fields, layout):
            return [tuple(rank*(fields-1)//(groups-1) for rank in entry)
                    for entry in owners(g, k, fields, layout)]
        for layout, helpers, peak, plans in (('hot', 35, 36, 64), ('multi_hot', 50, 26, 128)):
            with patch('tools.model_two_level_mpi.owners', scattered):
                report = traffic(WORLD, FIELD, 64, 8, layout)
            relay = report['relay']
            self.assertEqual((relay['setup_probes'], relay['setup_plans']), (0, plans))
            self.assertEqual((relay['helpers'], relay['peak_receives']), (helpers, peak))
            self.assertLessEqual(8*relay['aj_bytes'], 9*report['aj_bytes'])

    def test_busy_range_vote_boundaries(self):
        for dtype in (np.uint16, np.int32, np.int64):
            with patch.object(direct, '_node_key', side_effect=lambda key: (30, key)):
                votes = np.full((2, 32), 65535, dtype=dtype)
                self.assertEqual(direct._node_status(votes[0], 0), 0)
                direct._mark_busy(votes[0], 0)
                direct._mark_busy(votes[1], 65533)
                self.assertEqual(direct._node_status(votes[0], 32766), 1)
                self.assertEqual(direct._node_status(votes[0], 32767), 0)
                self.assertEqual(direct._node_status(votes[1], 32766), 0)
                self.assertEqual(direct._node_status(votes[1], 32767), 1)
                reduced = votes.min(axis=0)
                for key in (0, 32766, 32767, 65533):
                    self.assertEqual(direct._node_status(reduced, key), 2)

    def test_recovered_helpers_keep_tree_and_notice_width(self):
        groups = {1: [20], 2: [30], 300: [40]}
        parents = {2: 1, 300: 1}
        nodes = dict.fromkeys(groups, 'old')
        moved, links = direct._spread_recovered(groups, parents, nodes, {256: 'new'})
        self.assertEqual(list(moved.items()), [(1, [20]), (2, [30]), (256, [40])])
        self.assertEqual(links, {2: 1, 256: 1})
        moved, links = direct._spread_recovered(groups, {300: 2}, nodes,
                                                {3: 'a', 4: 'a', 5: 'b'})
        self.assertEqual(list(moved.items()), [(1, [20]), (3, [30]), (5, [40])])
        self.assertEqual(links, {5: 3})

    def test_compact_suffix_node_load(self):
        groups = (WORLD-FIELD)//64
        for layout, tail, before, after in (('hot', 64, 288, 78), ('multi_hot', 128, 208, 56),
                                           ('uneven_hot', 128, 196, 66), ('multi_spare', 128, 64, 22)):
            def packed(g, k, fields, name):
                return [tuple(r*(fields-tail-1)//(groups-1) for r in row)
                        for row in owners(g, k, fields, name)]
            with patch('tools.model_two_level_mpi.owners', packed):
                with patch.object(direct, '_idle_pool', return_value=()), patch.object(
                        direct, '_place_helpers', side_effect=lambda g, p, *args: (g, p)), patch.object(
                        direct, '_spread_recovered', side_effect=lambda g, p, *args: (g, p)):
                    previous = traffic(WORLD, FIELD, 64, 8, layout)['relay']
                with patch.object(direct, '_idle_pool', return_value=()):
                    placed = traffic(WORLD, FIELD, 64, 8, layout)['relay']
                self.assertLessEqual(placed['node_peak_messages'], before)
                self.assertLessEqual(placed['node_peak_bytes'], previous['node_peak_bytes'])
                self.assertEqual(placed['aj_bytes'], previous['aj_bytes'])
                if layout == 'multi_hot':
                    self.assertEqual(placed['node_peak_messages'], 104)
                report = traffic(WORLD, FIELD, 64, 8, layout)
            result = report['relay']
            self.assertEqual((previous['node_peak_messages'], result['node_peak_messages']),
                             (before, after))
            for key in ('setup_plans', 'setup_probes', 'helpers', 'aj_bytes', 'aj_messages',
                        'peak_messages', 'peak_receives'):
                self.assertEqual(previous[key], result[key], (layout, key))
            self.assertLessEqual(result['node_peak_bytes'], previous['node_peak_bytes'])
            self.assertLessEqual(8*result['aj_bytes'], 9*report['aj_bytes'])

    def test_idle_samples_and_rank_sentinel(self):
        for size in (65535, 65536, 2**31-1, 2**31):
            self.assertEqual(int(direct._nomination_dtype(size)(size)), size)
        messages = [0 if i % 8 == 0 else 1 for i in range(1024)]
        messages[-1] = 0
        samples = direct._idle_samples(messages)
        pool = direct._idle_pool(1024, (1, 2), (1023, 2), samples)
        self.assertEqual(len(set(pool)), 128)
        self.assertEqual(pool[:2], (1023, 0))
        self.assertTrue(all(not messages[i] for i in pool))
        # Enough idle ranks overall, but too many share the same intervals.
        concentrated = [1]*128 + [0]*256 + [1]*640
        self.assertFalse(direct._idle_pool(1024, (0, 1), (1024, 0),
                                           direct._idle_samples(concentrated)))

    def test_shifted_relay_peaks_at_scale(self):
        # Shift the active interval to leave either no suffix or only
        # half the required idle ranks there. The prefix supplies the rest.
        for tail in (0, 64):
            shift = FIELD-(WORLD-FIELD)//64-tail
            def shifted(g, k, fields, layout):
                return [tuple(rank+shift for rank in entry) for entry in owners(g, k, fields, layout)]
            with patch('tools.model_two_level_mpi.owners', shifted):
                report = traffic(WORLD, FIELD, 64, 8, 'multi_hot')
            relay = report['relay']
            self.assertEqual((relay['setup_probes'], relay['setup_plans']), (0, 128))
            self.assertEqual((relay['helpers'], relay['peak_receives']), (50, 26))
            self.assertLessEqual(8*relay['aj_bytes'], 9*report['aj_bytes'])

    def test_relay_depth_limits(self):
        from tools.model_two_level_mpi import relay_depth_summary, relay_tree, relay_tree_cost
        cases = relay_depth_summary()
        for name, peaks in (('hot', [72, 72]), ('multi_hot', [52, 52]),
                            ('uneven_hot', [62, 62]), ('spare', [52, 24]),
                            ('multi_spare', [36, 16])):
            self.assertEqual([v['peak'] for v in cases[name]], peaks)
            for row in cases[name]:
                self.assertLessEqual(row['extra_bytes']*8, row['base_bytes'])
        self.assertEqual([v['owners'][0]['stages'] for v in cases['spare']], [4, 6])
        for n in range(1, 41):
            for budget in (0, n//2, n, 2*n):
                for depth in (1, 2):
                    tree = relay_tree(n, budget, 12, depth)
                    cost = relay_tree_cost(tree)
                    self.assertCountEqual([p for edges in tree for p in edges], range(1, len(tree)+n))
                    self.assertTrue(all(p > i for i, edges in enumerate(tree) for p in edges))
                    self.assertLessEqual(cost['stages'], 2*(depth+1))
                    self.assertLessEqual(cost['extra_bytes'], 384*budget)
                    self.assertLessEqual(cost['helpers'], 12)
                    self.assertLessEqual(cost['distinct_node_peak'], cost['compact_node_peak'])

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(DOUBLE='double'))})
    def test_two_hop_rendezvous_replay(self):
        from tools.model_two_level_mpi import relay_tree, relay_tree_cost
        n = 32
        tree = relay_tree(n, 2*n, 12, 2)
        cost = relay_tree_cost(tree)
        self.assertEqual(cost['stages'], 6)
        size = len(tree)+n
        parents = {child: rank for rank, edges in enumerate(tree) for child in edges}
        rows = {rank: list(range(i*8, (i+1)*8)) for i, rank in enumerate(range(len(tree), size))}
        for rank in reversed(range(len(tree))):
            rows[rank] = [p for child in tree[rank] for p in rows[child]]
        self.assertCountEqual(rows[0], range(8*n))
        data = np.arange(24*n, dtype=float).reshape(-1, 3)
        data[::2, 1] = -0.
        for values in (data, np.repeat(data[::8], 8, axis=0), np.tile(data[0], (8*n, 1))):
            domain = Domain(size)
            def worker(rank):
                comm = domain.endpoint(rank)
                def receive(peer, tag):
                    block = np.empty((len(rows[max(rank, peer)]), 3))
                    status = NS()
                    comm.Recv(block, source=peer, tag=tag, status=status)
                    if max(rank, peer) < len(tree):
                        return direct._relay_unpack(block, status)
                    return block
                local = values[rows[0]] if not rank else receive(parents[rank], direct._RELAY_A)
                self.assertEqual(local.tobytes(), values[rows[rank]].tobytes())
                if rank < len(tree):
                    start = 0
                    for peer in tree[rank]:
                        end = start+len(rows[peer])
                        part = local[start:end]
                        comm.Send(direct._relay_pack(part) if peer < len(tree) else part,
                                  dest=peer, tag=direct._RELAY_A)
                        start = end
                    current = np.concatenate([receive(peer, direct._RELAY_J) for peer in tree[rank]])
                else:
                    current = -local
                if rank:
                    comm.Send(direct._relay_pack(current) if rank < len(tree) else current,
                              dest=parents[rank], tag=direct._RELAY_J)
                else:
                    self.assertEqual(current.tobytes(), (-values[rows[0]]).tobytes())
            with ThreadPoolExecutor(size) as pool:
                list(pool.map(worker, range(size)))
            self.assertEqual(len(domain.trace), cost['messages'])
            self.assertTrue(all(link.empty() for link in domain.links.values()))
            self.assertLessEqual(sum(a*b*8 for a,b in domain.shapes), n*384+cost['extra_bytes'])

    def test_automatic_depth_at_scale(self):
        relay = traffic(WORLD, FIELD, 64, 8, 'spare')['relay']
        self.assertEqual((relay['peak_messages'], relay['helpers']), (24, 60))
        self.assertEqual((relay['setup_probes'], relay['setup_plans']), (0, 64))
        self.assertEqual(relay['aj_bytes'], 3741696+435456)
        self.assertLessEqual(8*relay['aj_bytes'], 9*3741696)
        sizes = [(p, 8) for p in range(256)]
        for peers, budget in ((sizes, 256*384), (sizes[:-1]+[(255, 7)], 256*768)):
            one = direct._relay_partition(peers, range(300, 364), 512, budget)
            self.assertEqual(direct._relay_assignment(peers, range(300, 364), 512,
                                                      budget, 256), (one, {}))

    def test_multiple_spare_trees_at_scale(self):
        row = traffic(WORLD, FIELD, 64, 8, 'multi_spare')
        relay = row['relay']
        self.assertEqual((relay['peak_messages'], relay['peak_receives']), (16, 8))
        self.assertEqual((relay['setup_probes'], relay['setup_plans']), (0, 128))
        self.assertLessEqual(8*relay['aj_bytes'], 9*row['aj_bytes'])

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(DOUBLE='double', Status=NS))})
    def test_shared_material_two_nested_trees(self):
        for size in (26, 128):
            with self.subTest(size=size):
                self._nested_trees(size)

    def _nested_trees(self, size):
        # Isolate two hot owners. Unrelated direct traffic funds the surplus.
        n, width = 32, 8
        field = tuple(range(size))
        span = (size-24, 24)
        domain = Domain(len(field)+n)
        load = [0]*16+[0, 1]
        load[0], load[1], load[4], load[8] = 2048, 1024*384, 2, 2*n
        budgets = direct._relay_budgets((0, 1), load[1], {0: n*384, 1: n*384})
        inputs = np.arange(2*n*width*3, dtype=float).reshape(2, n*width, 3)
        inputs[:, ::3, 1] = -0.

        def worker(rank):
            material = rank >= len(field)
            ctx = NS(group=NS(role='material' if material else 'field'),
                     solver_comm=NS(rank=0 if material else rank, size=1 if material else len(field)),
                     is_leader=material or rank == 0, _error_comm=domain.endpoint(rank))
            edges = ()
            if rank < 2:
                edges = tuple((len(field)+p, np.arange(width*p, width*(p+1))) for p in range(n))
            elif material:
                edges = tuple((p, np.arange(width*p, width*(p+1))) for p in range(2))
            routes = direct.Routes(edges, edges, (), (), row_count=width * len(edges),
                                   idle_span=span, idle_pool=chosen,
                                   relay_node=str(rank % 7))
            routes.relay_budget = budgets.get(rank)
            direct._configure_relay(ctx, routes, load, field)
            data = inputs[rank] if rank < 2 else np.empty((0, 3))
            local = np.empty((2*width if material else 0, 3))
            direct.send_drives(ctx, routes, data, local)
            if material:
                i = (rank-len(field))*width
                self.assertEqual(local.tobytes(), inputs[:, i:i+width].tobytes())
            result = direct.receive_currents(ctx, routes, -local, data.shape)
            if rank < 2:
                self.assertEqual(result.tobytes(), (-data).tobytes())
            return routes.relay

        with patch.object(direct, '_RELAY_MAX_HELPERS', 12), patch.object(
                direct, '_RELAY_MIN_MESSAGES', 16), patch.object(direct, '_RELAY_SKEW', 0.5), \
                ThreadPoolExecutor(domain.size) as pool:
            messages = [2*n, 2*n] + [int(i%4 == 3) for i in range(2, size-24)] + [0]*24
            chosen = direct._idle_pool(size, (0, 1), span, direct._idle_samples(messages))
            if size == 128:
                self.assertEqual(len({p//4 for p in chosen}), 24)
                self.assertTrue(all(not messages[p] and p//4 for p in chosen))
            else:
                self.assertFalse(chosen)
            # Include unselected idle ranks to catch stray setup receives.
            plans = list(pool.map(worker, range(domain.size)))
        for owner in (0, 1):
            helpers = set(chosen[owner::2] if chosen else range(2+owner, 26, 2))
            self.assertTrue(any(plans[h] and plans[h].links for h in helpers))
            for h in helpers:
                if plans[h]:
                    self.assertIn(plans[h].owner, helpers | {owner})
        extra = sum(a*b*8 for a,b in domain.shapes) - 2*n*384
        self.assertLessEqual(8*extra, load[1])
        self.assertTrue(all(link.empty() for link in domain.links.values()))

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(DOUBLE='double', Status=NS))})
    def test_automatic_depth_transport(self):
        # Replay just the hot subtree. Other traffic contributes to the
        # global volume, but has no edges to these material ranks.
        for hops, nested, mixed in ((32, False, False), (64, True, False), (16, False, True)):
            n = 32
            widths = [1+i%8 if mixed else 8 for i in range(n)]
            offsets = np.cumsum([0, *widths])
            field = (12, *range(12))
            domain = Domain(len(field)+n)
            load = [0]*16+[0]
            load[0], load[1], load[4], load[8] = 2*hops*8, hops*384*8, 1, 2*n
            inputs = np.arange(offsets[-1]*3, dtype=float).reshape(-1, 3)
            inputs[::3, 1] = -0.
            def worker(rank):
                owner = rank == field[0]
                material = rank >= len(field)
                ordinal = rank-len(field)
                ctx = NS(group=NS(role='material' if material else 'field'),
                         solver_comm=NS(rank=0 if material else field.index(rank), size=1 if material else len(field)),
                         is_leader=material or owner, _error_comm=domain.endpoint(rank))
                edges = ()
                if owner:
                    edges = tuple((len(field)+p, np.arange(offsets[p], offsets[p+1])) for p in reversed(range(n)))
                elif material:
                    edges = ((field[0], np.arange(widths[ordinal])),)
                routes = direct.Routes(edges, edges, (), (), row_count=sum(len(rows) for _, rows in edges),
                                       idle_span=(1, 12),
                                       relay_node=str(rank//4))
                direct._configure_relay(ctx, routes, load, field)
                for values in (inputs, np.repeat(inputs[offsets[:-1]], widths, axis=0),
                               np.tile(inputs[0], (len(inputs), 1))):
                    local = np.empty((widths[ordinal] if material else 0, 3))
                    data = values if owner else np.empty((0, 3))
                    direct.send_drives(ctx, routes, data, local)
                    if material:
                        expected = values[offsets[ordinal]:offsets[ordinal+1]]
                        self.assertEqual(local.tobytes(), expected.tobytes())
                    result = direct.receive_currents(ctx, routes, -local, data.shape)
                    if owner:
                        self.assertEqual(result.tobytes(), (-values).tobytes())
                return routes.relay

            with patch.object(direct, '_RELAY_MAX_HELPERS', 12), patch.object(
                    direct, '_RELAY_MIN_MESSAGES', 16), patch.object(direct, '_RELAY_SKEW', 1), \
                    ThreadPoolExecutor(domain.size) as pool:
                # Use a scaled skew threshold for the isolated subtree.
                load[0] = n*2
                relays = list(pool.map(worker, range(domain.size)))
            self.assertEqual(any(r and r.owner >= 0 and r.links for r in relays if r), nested)
            self.assertEqual(sum(t[2] == direct._RELAY_PLAN for t in domain.trace), 12)
            self.assertEqual(sum(t[2] == direct._RELAY_PEER for t in domain.trace), n)
            self.assertLessEqual(sum(a*b*8 for a,b in domain.shapes), 3*(offsets[-1]*48+hops*384))
            if mixed:
                helpers = [r for r in relays[:12] if r is not None]
                self.assertEqual(sorted(r.count for r in helpers), [25, 25, 25, 26, 27])
                self.assertEqual([len(r.drives) for r in helpers], [6]*5)
                self.assertEqual(8*48*sum(r.count for r in helpers), load[1])
            self.assertTrue(all(link.empty() for link in domain.links.values()))

    def test_node_placement(self):
        groups = {p: [2*p, 2*p+1] for p in range(4)}
        sizes = dict.fromkeys(range(8), 3)
        for nodes in ({i: i//4 for i in range(16)}, {i: i%3 for i in range(10)}):
            result, parents = direct._place_helpers(groups, {1: 0}, nodes, 0, 20, 60, sizes)
            self.assertEqual(list(result.values()), list(groups.values()))
            self.assertEqual(len(result), 4)
            self.assertNotIn(0, [nodes[h] for h in result])
            self.assertEqual(len({nodes[h] for h in result}), len(set(nodes.values()))-1)
            self.assertEqual(parents, {list(result)[1]: list(result)[0]})
        self.assertEqual(direct._place_helpers(groups, {}, dict.fromkeys(groups, 0),
                                                0, 20, 60, sizes), (groups, {}))

    def test_uneven_relay_peaks_at_scale(self):
        def equal(owners, volume, caps):
            return dict.fromkeys(owners, volume//8//len(owners))
        with patch.object(direct, '_relay_budgets', equal):
            old = traffic(WORLD, FIELD, 64, 8, 'uneven_hot')['relay']
        row = traffic(WORLD, FIELD, 64, 8, 'uneven_hot')
        relay = row['relay']
        with patch.object(direct, '_nomination_words', return_value=32):
            coarse = traffic(WORLD, FIELD, 64, 8, 'uneven_hot')['relay']
        self.assertEqual([r['peak_messages'] for r in (old, coarse, relay)], [612, 78, 62])
        self.assertEqual([r['peak_receives'] for r in (old, coarse, relay)], [306, 39, 31])
        self.assertEqual((relay['setup_probes'], relay['setup_plans']), (0, 128))
        self.assertLessEqual(8*relay['aj_bytes'], 9*row['aj_bytes'])
        self.assertLess(relay['node_peak_messages'], old['node_peak_messages'])

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max', MIN='min'))})
    def test_weighted_field_vote(self):
        # A common material peer set with a 3:1 row imbalance.
        domain = Domain(8)
        def worker(rank):
            n = (3, 1)[rank] if rank < 2 else 0
            edges = tuple((i+8, np.arange(n)) for i in range(8)) if n else ()
            routes = direct.Routes(edges, edges, (), (), row_count=n)
            load = direct._route_load(domain.endpoint(rank), routes, relay=True)
            return load[16:], routes.relay_budget
        with patch.object(direct, '_RELAY_MIN_MESSAGES', 16), \
                patch.object(direct, '_RELAY_SKEW', 4), \
                patch.object(direct, '_RELAY_VOLUME_DIVISOR', 1), ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(worker, range(8)))
        self.assertEqual(rows, [((0, 1), n) for n in (1152, 384, *([None]*6))])
        votes = [e for e in domain.trace if isinstance(e, tuple) and e[0]=='route-load']
        self.assertCountEqual(votes, [('route-load', op, n) for op,n in
                                     [('sum',64), ('max',32), ('min',140)]]*8)

    def test_remainder_field_vote(self):
        # Force coarse bins on eight mock ranks. The existing MIN carries
        # the remainder, without introducing another collective.
        domain = Domain(8)
        def worker(rank):
            n = (3, 1)[rank] if rank < 2 else 0
            edges = tuple((i+8, np.arange(n)) for i in range(8)) if n else ()
            routes = direct.Routes(edges, edges, (), (), row_count=n)
            direct._route_load(domain.endpoint(rank), routes, relay=True)
            return routes.relay_budget
        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max', MIN='min'))}), \
                patch.object(direct, '_relay_units', return_value=(10, 120)), \
                patch.object(direct, '_RELAY_MIN_MESSAGES', 16), \
                patch.object(direct, '_RELAY_SKEW', 4), \
                patch.object(direct, '_RELAY_VOLUME_DIVISOR', 1), ThreadPoolExecutor(8) as pool:
            self.assertEqual(list(pool.map(worker, range(8))), [1152, 384] + [None]*6)
        votes = [e for e in domain.trace if isinstance(e, tuple) and e[0]=='route-load']
        self.assertCountEqual(votes, [('route-load', op, n) for op,n in
                                     [('sum',64), ('max',32), ('min',172)]]*8)

    def test_budget_stripe_boundaries(self):
        for size in (49, 16384, 65535, 65536, 640000, 2**31-1, 2**31):
            levels, unit = direct._relay_units(size, 100000)
            dtype = direct._nomination_dtype(size)
            slots = np.full(direct._nomination_words(unit), np.iinfo(dtype).max, dtype=dtype)
            loads = {0: 384, 16: 100000, 32: 500, size-1: 8000}
            for rank, n in loads.items():
                direct._weighted_nomination(slots, rank, size, n, levels, unit)
            owners, caps = direct._decode_nominations(slots, size, 16, levels, unit)
            self.assertEqual(owners, tuple(sorted({0, 16, size-1, 32} - ({32} if size == 49 else set()))))
            budgets = direct._relay_budgets(owners, 200000, caps)
            self.assertLessEqual(sum(budgets.values()), 25000)
            for rank in owners:
                self.assertGreaterEqual(caps[rank], loads[rank])
                self.assertGreaterEqual(budgets[rank], min(25000//len(owners), loads[rank]))

    def test_balanced_relay_candidates(self):
        from itertools import combinations
        for size in (8, 9):
            for count in (2, 3, 4):
                for owners in combinations(range(size), count):
                    groups = [list(direct._relay_candidates(p, owners, size)) for p in owners]
                    self.assertEqual(sorted(x for group in groups for x in group),
                                     sorted(set(range(size))-set(owners)))
                    self.assertLessEqual(max(map(len, groups))-min(map(len, groups)), 1)
        for size in (direct._RELAY_RADIUS+1, direct._RELAY_RADIUS+2, 16384):
            owners = (0, 16, size-1)
            seen = set(owners)
            for owner in owners:
                candidates = list(direct._relay_candidates(owner, owners, size))
                self.assertTrue(seen.isdisjoint(candidates))
                self.assertTrue(all(0 < (p-owner) % size <= direct._RELAY_RADIUS for p in candidates))
                seen.update(candidates)
            if size == direct._RELAY_RADIUS+1:
                self.assertEqual(len(seen), size)

    def test_multiple_relay_peaks_at_scale(self):
        t = self._projection(traffic, 'multi_hot')
        relay = t['relay']
        self.assertEqual((t['peak_messages'], relay['peak_messages']), (1218, 52))
        self.assertEqual((relay['setup_probes'], relay['setup_plans']), (0, 128))
        self.assertEqual(relay['peak_receives'], 26)
        self.assertEqual((relay['helpers'], relay['aj_messages']), (50, 19588))
        self.assertLessEqual(8*relay['aj_bytes'], 9*t['aj_bytes'])
        # Overlapping and wrapping windows, including a stripe collision.
        loads = [0]*512
        for i in (0, 16, 511):
            loads[i] = 300
        owners = direct._relay_owners(loads)
        self.assertEqual(owners, (0, 16, 511))
        seen = set(owners)
        for owner in owners:
            candidates = set(direct._relay_candidates(owner, owners, len(loads)))
            self.assertTrue(candidates)
            self.assertTrue(seen.isdisjoint(candidates))
            seen.update(candidates)

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max', MIN='min', Status=NS, DOUBLE='double'))})
    def test_two_owners_share_material_peers(self):
        for limit, start in ((3, 0), (3, 3), (3, 6), (3, None), (4, 0), (4, None)):
            with self.subTest(helper_limit=limit, first_owner=start):
                self._shared_material_peers(limit, start)

        for limit in (3, 4):
            self._shared_material_peers(limit, 3, topology=True)
            self._shared_material_peers(limit, 3, topology='local')
            self._shared_material_peers(limit, 3, topology='mixed')

    def _shared_material_peers(self, limit, start, topology=False):
        from threading import local
        from mpi4py import MPI
        host = local()
        from salmonpy.distributed import ParallelPlan, SolverGroup
        field = SolverGroup('field', (3, 1, 2, 0, 4, 5, 6, 7), role='field')
        active = (0, 7) if start is None else (start, start+1)
        groups = (field,) + tuple(SolverGroup(str(i), (8+i,), (2*i,2*i+1)) for i in range(8))
        plan = ParallelPlan(groups)
        plan.validate(16)
        world, leaders, solver = Domain(16), Domain(9), Domain(8)
        data = np.arange(48, dtype=float).reshape(16,3)
        data[::2,0] = -0.

        def worker(rank):
            host.name = 'local' if topology == 'local' else str(rank % 3 if topology == 'mixed' else rank)
            g = 0 if rank < 8 else rank-7
            k = groups[g].ranks.index(rank)
            session = object.__new__(ResponseSession)
            c = session.context = NS(group=groups[g], plan=plan, field_group=0,
                solver_comm=solver.endpoint(k) if not g else Domain(1).endpoint(0),
                is_leader=k==0, leaders=leaders.endpoint(g), _error_comm=world.endpoint(rank))
            session._execution_mode = 'performance'
            session._local_rows = list(groups[g].point_ids)
            session._response_phase = None
            if not g:
                rows = list(range(14+active.index(k), -1, -2)) if k in active else []
                session._field_local_rows = tuple(rows)
                session._route_groups = [1+j//2 for j in range(k,16,8)]
                session._A = np.zeros_like(data)
            direct.configure(session)
            routes = session._direct_routes
            self.assertEqual(len(session._route_load), 16)
            for values in (data, np.tile(data[0], (16,1)), -data):
                local = np.empty((2 if g else 0,3))
                owned = values[rows] if not g else None
                direct.send_drives(c, routes, owned, local)
                if g:
                    self.assertEqual(local.tobytes(), values[session._local_rows].tobytes())
                result = direct.receive_currents(c, routes, -local, session._A.shape if not g else ())
                if not g:
                    self.assertEqual(result.tobytes(), (-owned).tobytes())
            return routes.relay

        with patch.object(direct, '_RELAY_MIN_MESSAGES', 16), \
                patch.object(direct, '_RELAY_SKEW', 4), \
                patch.object(direct, '_RELAY_MAX_HELPERS', limit), \
                patch.object(MPI, 'Get_processor_name', (lambda: host.name) if topology else None, create=True), \
                patch.object(direct, '_RELAY_VOLUME_DIVISOR', 1), ThreadPoolExecutor(16) as pool:
            relays = list(pool.map(worker,range(16)))
        helpers = set()
        # Excluding both busy nodes leaves too few helpers in the mixed case.
        skip = topology in ('local', 'mixed')
        for owner in (field.ranks[k] for k in active):
            relay = relays[owner]
            if skip:
                self.assertIsNone(relay)
                continue
            self.assertLessEqual(len(relay.links)+len(relay.drives),4)
            for peer, _ in relay.links:
                self.assertNotIn(peer, helpers)
                self.assertEqual(relays[peer].owner, owner)
                helpers.add(peer)
        self.assertEqual(len(helpers), 0 if skip else 4)
        tags = [x[2] for x in world.trace if isinstance(x, tuple)]
        self.assertEqual(tags.count(direct._RELAY_PROBE), 0 if limit == 3 and not topology else 6)
        self.assertEqual(tags.count(direct._RELAY_PLAN), 6)
        self.assertTrue(all(link.empty() for link in world.links.values()))
        votes = [x for x in solver.trace if isinstance(x, tuple) and x[0]=='route-load']
        self.assertCountEqual(votes, [('route-load', op, n) for op,n in
                                     [('sum',64), ('max',32), ('min',156)]]*8)

    def test_relay_setup_and_roundtrip(self):
        self._relay_exchange('performance', 1, True)

    def test_relay_budget_rejection_keeps_direct_routes(self):
        self._relay_exchange('performance', 8, False)

    def test_checked_skips_relay_setup(self):
        self._relay_exchange('checked', 1, False)

    def _relay_exchange(self, mode, divisor, enabled):
        from salmonpy.distributed import ParallelPlan, SolverGroup
        field = SolverGroup('field', (3, 1, 2, 0, 4, 5, 6, 7), role='field')
        groups = (field,) + tuple(SolverGroup(str(i), (8+i,), (i,)) for i in range(8))
        plan = ParallelPlan(groups)
        plan.validate(16)
        world, leaders, solver = Domain(16), Domain(9), Domain(8)
        data = np.arange(24, dtype=float).reshape(8,3)
        data[:,0] = -0.

        def worker(rank):
            g = 0 if rank < 8 else rank-7
            k = groups[g].ranks.index(rank)
            session = object.__new__(ResponseSession)
            c = session.context = NS(group=groups[g], plan=plan, field_group=0,
                solver_comm=solver.endpoint(k) if not g else Domain(1).endpoint(0),
                is_leader=k==0, leaders=leaders.endpoint(g), _error_comm=world.endpoint(rank))
            session._execution_mode = mode
            session._local_rows = list(groups[g].point_ids)
            session._response_phase = None
            if not g:
                session._field_local_rows = tuple(reversed(range(8))) if not k else ()
                session._route_groups = [k+1]
                session._A = np.zeros_like(data)
            direct.configure(session)
            routes = session._direct_routes
            if not enabled:
                self.assertIsNone(routes.relay)
            if mode == 'checked':
                return
            for values in (data, -data, np.tile(data[0], (8,1)), np.repeat(data[:4], 2, axis=0)):
                local = np.empty((int(bool(g)),3))
                owned = values[::-1] if rank == 3 else values[:0]
                direct.send_drives(c, routes, owned, local)
                if g:
                    self.assertEqual(local.tobytes(), values[g-1].tobytes())
                result = direct.receive_currents(c, routes, -local, owned.shape)
                if not g:
                    self.assertEqual(result.tobytes(), (-owned).tobytes())
            if rank == 3:
                self.assertEqual(len(routes.drives), 8)
                if enabled:
                    self.assertEqual(len(routes.relay.links), 2)

        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max', MIN='min', Status=NS, DOUBLE='double'))}), \
                patch.object(direct, '_RELAY_MIN_MESSAGES', 16), \
                patch.object(direct, '_RELAY_VOLUME_DIVISOR', divisor), ThreadPoolExecutor(16) as pool:
            list(pool.map(worker,range(16)))
        tags = [event[2] for event in world.trace if isinstance(event, tuple)]
        self.assertEqual(tags.count(direct._RELAY_PROBE), 0 if mode == 'checked' else 7)
        self.assertEqual(tags.count(direct._RELAY_PLAN), 0 if mode == 'checked' else 7)
        self.assertEqual(tags.count(direct._RELAY_PEER), 0 if mode == 'checked' else 8)
        for tag in (direct._RELAY_A, direct._RELAY_J):
            self.assertEqual(tags.count(tag), 8 if enabled else 0)
        self.assertEqual(world.shapes.count((2,4)), 4 if enabled else 0)
        self.assertEqual(world.shapes.count((3,3)), 8 if enabled else 0)
        self.assertTrue(all(link.empty() for link in world.links.values()))

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(Status=NS, DOUBLE='double'))})
    def test_relay_runs_and_reordered_completion(self):
        samples = np.arange(36, dtype=float).reshape(12,3)
        samples[:, 0] = -0.
        mixed = np.repeat(samples[:2], 6, axis=0)
        mixed[6:] = mixed[0]
        mixed[6:, 0] = 0.
        arrays = [samples, np.tile(samples[0], (12,1)), mixed] * 4
        packets = [direct._relay_pack(x) for x in arrays]
        self.assertEqual([x.size for x in packets[:3]], [36, 3, 8])

        class Request:
            def __init__(self, buf, source, tag):
                self.packet = packets[source]
                buf.ravel()[:self.packet.size] = self.packet.ravel()

            @staticmethod
            def Waitsome(requests, statuses):
                for n, i in enumerate((2, 1, 0)):
                    statuses[n].Get_count = lambda dtype, i=i: requests[i].packet.size
                return [2, 1, 0]

            @staticmethod
            def Waitall(requests, statuses):
                for req, status in zip(requests, statuses):
                    status.Get_count = lambda dtype, req=req: req.packet.size

        output = np.empty((144,3))
        edges = [(i, np.arange(12*i, 12*i+12)) for i in range(12)]
        direct._payload(NS(Irecv=Request), edges, output, False, direct._RELAY_J)
        self.assertEqual(output.tobytes(), np.concatenate(arrays).tobytes())
        for count in (-1, 0, 4, 7, 8, 37):
            with self.assertRaisesRegex(RuntimeError, 'invalid A/J relay'):
                direct._relay_unpack(np.zeros_like(samples), NS(Get_count=lambda dtype: count))

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(Status=NS, DOUBLE='double'))})
    def test_overlap_waits_for_both_streams_in_one_window(self):
        # Hold the second stream until all first-stream packets are posted.
        # Mixed completions must decode only relay replies, in status order.
        for sending, width in ((True, 8), (False, 8), (True, 22), (False, 22)):
            primary = direct._RELAY_A if sending else 27104
            secondary = 27103 if sending else direct._RELAY_J
            posted, done, waits = [], [], []
            rows = [(i, np.arange(4*i, 4*i+4)) for i in range(22)]
            data = np.repeat(np.arange(66, dtype=float).reshape(-1,3),4,axis=0)
            data[:, 0] = -0.
            result = data.copy() if sending else np.empty_like(data)
            check = self

            class Request:
                def __init__(self, buf, tag, dest=None, source=None):
                    self.peer = dest if sending else source
                    self.tag = tag
                    self.buf = buf
                    posted.append((self.peer, tag))
                    check.assertLessEqual(len(posted)-len(done), width)

                def complete(self, status):
                    expected = data[rows[self.peer][1]]
                    if self.tag in (direct._RELAY_A, direct._RELAY_J):
                        expected = expected[:1]
                    if sending:
                        check.assertEqual(self.buf.tobytes(), expected.tobytes())
                    else:
                        self.buf[:len(expected)] = expected
                        status.Get_count = lambda dtype: expected.size
                    done.append(self.peer)

                @staticmethod
                def Waitsome(reqs, statuses=None):
                    waits.append([r.tag for r in reqs])
                    indices = [i for i in reversed(range(len(reqs)))
                               if reqs[i].tag == primary or len(posted) >= 16]
                    check.assertTrue(indices)
                    for n, i in enumerate(indices):
                        reqs[i].complete(None if sending else statuses[n])
                    return indices

                @staticmethod
                def Waitall(reqs, statuses=None):
                    waits.append([r.tag for r in reqs])
                    for i, req in enumerate(reqs):
                        req.complete(None if sending else statuses[i])

            direct._payload(NS(Isend=Request, Irecv=Request), rows[:12], result,
                            sending, primary, overlap=rows[12:], window=width)
            self.assertEqual(len(waits) == 1, width == 22)
            self.assertEqual(set(waits[0]), {primary, secondary})
            self.assertCountEqual(done, range(22))
            self.assertEqual(result.tobytes(), data.tobytes())

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(Status=NS, DOUBLE='double'))})
    def test_relay_window_model_replays_peak_owners(self):
        # Replay the owner and busiest helper. The helper also has a
        # blocking A/J link which does not issue explicit waits.
        for layout, spans in [('hot', [35]*27+[34]*8), ('multi_hot', [25]*8+[24]*17)]:
            owners_at_peak = [(1, spans), (max(spans), [])]
            model = self._projection(traffic, layout)['relay']
            for serial in (True, False):
                for mode in ('best', 'fifo', 'worst'):
                    observed = []
                    for peers, groups in owners_at_peak:
                        waits = []
                        class Request:
                            def __init__(self, block, **kwargs):
                                self.block = block
                                if 'source' in kwargs:
                                    block.fill(0.)

                            @staticmethod
                            def complete(requests, statuses, n):
                                waits.append(sum(req.block.nbytes for req in requests))
                                if statuses is not None:
                                    for req, status in zip(requests[:n], statuses):
                                        status.Get_count = lambda dtype, req=req: req.block.size

                            @classmethod
                            def Waitsome(cls, requests, statuses=None):
                                if mode == 'worst':
                                    # A slow oldest request stays pending until the drain.
                                    cls.complete(requests[::-1], statuses, 1)
                                    return [len(requests)-1]
                                n = 1 if mode == 'fifo' else len(requests)
                                cls.complete(requests, statuses, n)
                                return list(range(n))

                            @classmethod
                            def Waitall(cls, requests, statuses=None):
                                cls.complete(requests, statuses, len(requests))

                        comm = NS(Isend=Request, Irecv=Request,
                                  Send=lambda block, **kw: None,
                                  Recv=lambda block, **kw: block.fill(0.))
                        rows = np.arange(8*(peers+sum(groups)))
                        data = np.arange(3*len(rows), dtype=float).reshape(-1,3)
                        edges = tuple(enumerate(rows[:8*peers].reshape(peers,8)))
                        links = tuple(enumerate(np.split(rows[8*peers:], 8*np.cumsum(groups[:-1])), peers)) if groups else ()
                        if serial:
                            direct._payload(comm, links, data, True, direct._RELAY_A)
                            direct._payload(comm, edges, data, True, 27103)
                            direct._payload(comm, edges, data, False, 27104)
                            direct._payload(comm, links, data, False, direct._RELAY_J)
                        else:
                            routes = direct.Routes(edges, edges, (), (), direct._Relay(edges, edges, links),
                                                   row_count=len(data))
                            routes.tune_windows()
                            ctx = NS(group=NS(role='field'), _error_comm=comm)
                            direct.send_drives(ctx, routes, data, None)
                            result = direct.receive_currents(ctx, routes, None, data.shape)
                            self.assertEqual(result.tobytes(), np.zeros_like(data).tobytes())
                            self.assertEqual(len(waits), 2)
                        self.assertLessEqual(max(waits), model['peak_payload_buffer_bound'])
                        observed.append(len(waits))
                    case = 'worst' if serial and mode == 'fifo' else mode
                    key = ('serial_' if serial else '') + case
                    self.assertEqual(max(observed), model[key+'_peak_waits'])
            self.assertEqual(model['peak_payload_buffer_bound'], 8*24*(1+sum(spans)))
            self.assertLess(model['worst_peak_waits'], model['serial_best_peak_waits'])

    def test_field_windows_bound_requests_and_bytes_per_direction(self):
        edges = tuple((i, np.arange(i, i+1)) for i in range(80))
        routes = direct.Routes(edges, edges[:12], (), (), row_count=10900)
        self.assertIsNone(routes.drive_window)
        self.assertIsNone(routes.current_window)
        routes.tune_windows()
        self.assertEqual((routes.drive_window, routes.current_window), (64, 12))
        routes.relay = direct._Relay(edges, edges[:3], ((81, np.arange(10900)),))
        routes.tune_windows()
        self.assertEqual((routes.drive_window, routes.current_window), (8, 8))

    def test_overlap_tail_batch_boundaries(self):
        width = direct._SEND_WINDOW
        for primary, secondary, skip, expected in (
                (12, 12, None, [8, 8]),  # exactly one FIFO window before the tail
                (11, 12, None, [8]),     # one completion short
                (13, 11, None, [8]),     # too few secondary packets
                (12, 12, 8, [8]),        # bypass the oldest at the boundary
                (13, 12, 1, [8, 8])):   # a fresh full FIFO window
            posted, finished, drains = [], [], []
            data = np.arange((primary+secondary)*3, dtype=float).reshape(-1,3)
            edges = [(i, np.array([i])) for i in range(len(data))]
            check = self

            class Request:
                def __init__(self, block, dest, tag):
                    self.peer = dest
                    posted.append(dest)
                    check.assertEqual(block.tobytes(), data[dest].tobytes())
                    check.assertLessEqual(len(posted)-len(finished), width)

                @staticmethod
                def Waitsome(requests):
                    index = int(len(finished)+1 == skip)
                    finished.append(requests[index].peer)
                    return [index]

                @staticmethod
                def Waitall(requests):
                    drains.append(len(requests))
                    finished.extend(r.peer for r in requests)

            direct._payload(NS(Isend=Request), edges[:primary], data, True,
                            direct._RELAY_A, overlap=edges[primary:])
            self.assertEqual(drains, expected)
            self.assertCountEqual(finished, range(len(data)))

    def test_field_wait_bounds(self):
        hot = self._projection(traffic, 'hot')
        self.assertEqual((hot['previous_peak_waits'], hot['best_peak_waits'], hot['worst_peak_waits']),
                         (2436, 306, 2422))
        self.assertEqual(self._projection(traffic, 'grouped')['worst_peak_waits'], 0)

    def test_three_concentrated_history_owners(self):
        for last, moduli in ((24, (16,)), (280, (16, 17))):
            with self.subTest(last=last):
                self._check_history_collision(last, moduli)

    def _check_history_collision(self, last, moduli):
        from tools.model_two_level_mpi import distributed_export_load
        counts = [0]*FIELD
        for group in range((WORLD-FIELD)//64):
            rank = group if group % 8 else (0, 8, last)[group//8 % 3]
            counts[rank] += 8
        with patch.object(direct, '_HISTORY_MODULI', moduli):
            old = distributed_export_load(FIELD, max(counts), counts, 10000)['adaptive']
        new = distributed_export_load(FIELD, max(counts), counts, 10000)['adaptive']
        self.assertEqual((old['npz_files'], new['npz_files']), (666012, 6867))
        self.assertEqual((old['marker_reads'], new['marker_reads']), (1279213, 26758))
        self.assertEqual(old['interval'], new['interval'])
        self.assertEqual(new['peak_owner_sent_bytes'], 0)

    def test_distributed_export_files(self):
        from tools.model_two_level_mpi import io_profile
        for layout, interval, files in (('grouped', 512, 1540), ('striped', 512, 2560),
                                        ('shared', 256, 3080), ('hot', 64, 12714),
                                        ('multi_hot', 128, 6788)):
            data = self._projection(io_profile, layout)['distributed_export_10000']
            old, new = data['previous'], data['adaptive']
            self.assertEqual((new['interval'], new['npz_files']), (interval, files))
            reads = {'grouped': 18816, 'striped': 18816, 'hot': 36508, 'shared': 21376, 'multi_hot': 26602}
            self.assertEqual(new['marker_reads'], reads[layout])
            if layout == 'multi_hot':
                self.assertEqual(old['npz_files'], 666402)
                self.assertEqual(new['peak_owner_part_bytes'], 14966784)
                self.assertEqual(new['peak_owner_sent_bytes'], 0)
            elif layout == 'hot':
                self.assertEqual(old['npz_files'], 667542)
                self.assertEqual(new['peak_array_bytes']*2, old['peak_array_bytes'])
                self.assertEqual(new['peak_owner_part_bytes']*4, new['peak_array_bytes'])
                self.assertEqual(new['peak_owner_sent_bytes'], 0)
                self.assertEqual(new['avoided_split_bytes'], 156*3*14966784)
                self.assertEqual(new['directories'], 157)
                self.assertEqual(new['peak_async_peers'], 0)
                self.assertEqual(new['peak_packet_budget_bytes'], 0)
            else:
                self.assertLess(new['marker_reads'], old['marker_reads'])
                self.assertLess(new['npz_files'], old['npz_files'])
                self.assertLessEqual(new['peak_array_bytes'], 512*1024)

    def test_rank_tuple_and_snapshot_compatibility(self):
        from dataclasses import asdict, replace
        import pickle
        from salmonpy.distributed import SolverGroup, _rank_ids
        for raw, compressed in ((range(5000), True), (range(20, 0, -3), True),
                                ((0, 3, 1, 6), False), ((2, 1), False)):
            group = SolverGroup('field', raw, role='field')
            self.assertEqual(isinstance(_rank_ids(group), range), compressed)
            self.assertIs(type(group.ranks), tuple)
            self.assertEqual(asdict(group)['ranks'], tuple(raw))
            self.assertEqual(replace(group), group)
            self.assertEqual(pickle.loads(pickle.dumps(group)), group)
        with self.assertRaises(ValueError):
            SolverGroup('field', (0, 1, 1, 3), role='field')

    def test_regular_groups(self):
        from dataclasses import asdict, replace
        import pickle
        from salmonpy import distributed as d
        groups = [d.SolverGroup(f'mat{i:03}', range(2*i, 2*i+2), range(3*i, 3*i+3))
                  for i in range(20)]
        groups.insert(7, d.SolverGroup('field', (40,), role='field'))
        plan = d.ParallelPlan(groups)
        plan.validate(41)
        entries = d._plan_groups(plan)
        self.assertIsInstance(entries, d._RegularGroups)
        self.assertEqual(plan.groups, tuple(groups))
        self.assertEqual(asdict(plan)['groups'], tuple(map(asdict, groups)))
        self.assertEqual(replace(plan), plan)
        self.assertEqual(pickle.loads(pickle.dumps(plan)), plan)
        reference, = d._plan_blocks(plan)
        location = {}
        self.assertFalse(d._plan_differs(NS(rank=40, bcast=lambda *a, **kw: reference),
                                         NS(groups=groups), None, location))
        self.assertEqual(location, dict(group=7, key=0, field=7, writer=0))
        self.assertFalse(entries.pinned)
        for field in (d.SolverGroup('mat003', (40,), role='field'),
                      d.SolverGroup('field', (20,), role='field'),
                      d.SolverGroup('field', (41,), role='field')):
            bad = groups.copy()
            bad[7] = field
            with self.assertRaises(ValueError):
                d.ParallelPlan(bad).validate(41)
        for changes in (dict(name='mat010x'), dict(ranks=(21, 20)), dict(point_ids=(30, 32, 99))):
            changed = groups.copy()
            changed[11] = replace(changed[11], **changes)
            other = d.ParallelPlan(changed)
            self.assertIsInstance(d._plan_groups(other), tuple)
            self.assertEqual(other.groups, tuple(changed))
            world = NS(rank=3, bcast=lambda *args, **kw: next(blocks))
            blocks = iter(d._plan_blocks(plan))
            self.assertTrue(d._plan_differs(world, other, None))

    def test_regular_wire(self):
        import pickle
        from salmonpy import distributed as d
        options = dict(field_ranks=FIELD, material_groups=9744, ranks_per_group=64,
                       points_per_group=8, first_point=17, name_step=8)
        plan = d.ParallelPlan.regular(**options)
        with patch.object(d._RegularGroups, '__getitem__', side_effect=AssertionError('expanded group')):
            root = {}
            packet, = d._plan_blocks(plan, root)
            wire = pickle.dumps(packet, protocol=5)
            self.assertLess(len(wire), 256)
            self.assertEqual(root, dict(field=0, group=0, key=0, writer=0))
            for rank, gid, key in ((FIELD-1, 0, FIELD-1), (FIELD, 1, 0), (WORLD-1, 9744, 63)):
                world = NS(rank=rank, bcast=lambda *a, **kw: pickle.loads(wire))
                location = {}
                self.assertFalse(d._plan_differs(world, plan, None, location))
                self.assertEqual(location, dict(field=0, writer=0, group=gid, key=key))
        for change in (dict(first_point=18), dict(name_step=7), dict(prefix='other'),
                       dict(material_groups=9743), dict(points_per_group=9)):
            other = d.ParallelPlan.regular(**(options | change))
            self.assertTrue(d._plan_differs(world, other, None))
        self.assertTrue(d._plan_differs(world, None, 'invalid'))
        entries = d._plan_groups(plan)
        entries.pinned[1] = entries[1]
        self.assertFalse(d._plan_differs(world, plan, None))
        entries.pinned[1] = entries[2]
        self.assertTrue(d._plan_differs(world, plan, None))
        with self.assertRaisesRegex(ValueError, 'pinned group'):
            plan.validate(WORLD)

    def test_regular_explicit_agreement(self):
        from salmonpy import distributed as d
        regular = d.ParallelPlan.regular(field_ranks=2, material_groups=3,
                                         ranks_per_group=2, points_per_group=1)
        explicit = d.ParallelPlan(regular.groups)
        for root, peer in ((regular, explicit), (explicit, regular)):
            domain = Domain(8)
            def worker(rank):
                location = {}
                differs = d._plan_differs(domain.endpoint(rank), peer if rank else root, None, location)
                self.assertFalse(differs)
                self.assertEqual(location, dict(group=rank//2, key=rank%2, writer=0, field=0))
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(worker, range(8)))

    def test_direct_plan_parameters(self):
        from salmonpy import distributed as d
        args = dict(field_ranks=3, material_groups=10000, ranks_per_group=4, points_per_group=8,
                    prefix='point-', first_point=1, first_group=1, name_step=8)
        with patch.object(d, '_compact_groups', side_effect=AssertionError):
            plan = d.ParallelPlan.regular(**args)
            plan.validate(40003)
            self.assertEqual(d._plan_groups(plan)[10000],
                             d.SolverGroup('point-79993', range(39999, 40003), range(79993, 80001)))
        with self.assertRaises(ValueError):
            plan.validate(40002)
        for key, bad in [('field_ranks', True), ('material_groups', 0), ('ranks_per_group', -1),
                         ('points_per_group', 2.5), ('prefix', None), ('first_point', -1),
                         ('first_group', False), ('name_step', 0), ('material_groups', 2**64)]:
            with self.assertRaises(ValueError):
                d.ParallelPlan.regular(**{**args, key: bad})

    def test_regular_context_pin(self):
        from salmonpy import distributed as d
        groups = [d.SolverGroup('field', (0,), role='field')] + [
            d.SolverGroup(f'm{i}', (i+1,), (i,)) for i in range(15)]
        domain = Domain(16)
        def worker(rank):
            plan = (d.ParallelPlan(groups) if rank % 2 else
                    d.ParallelPlan.regular(field_ranks=1, material_groups=15,
                                           ranks_per_group=1, points_per_group=1))
            world = domain.endpoint(rank)
            world.Is_inter = lambda: False
            world.Dup = lambda: world
            world.Split = lambda color, key: NS(rank=key)
            ctx = d.ParallelContext.create(world, plan)
            self.assertEqual(ctx.group, groups[rank])
            self.assertIs(ctx.group, d._plan_groups(ctx._validated_plan)[rank])
            self.assertIs(ctx.group, plan.groups[rank])
            self.assertEqual(len(d._plan_groups(plan).pinned), int(rank != 0))
            from salmonpy.checkpointing import _SaveTopology
            ctx.solver_comm.size = 1
            topology = _SaveTopology(ctx, world)
            self.assertEqual((topology.layout.points, topology.layout.slots), (15, 1))
            self.assertEqual(len(topology.rows), 16 if rank == 0 else 1)
        mpi = NS(MAX='max', COMM_NULL=None, UNDEFINED=-1, Is_finalized=lambda: False)
        main = NS(current_thread=lambda: 1, main_thread=lambda: 1)
        with patch.dict('sys.modules', {'mpi4py': NS(MPI=mpi)}), patch.object(
                d, 'threading', main), ThreadPoolExecutor(16) as pool:
            list(pool.map(worker, range(16)))

    def test_compact_point_layout(self):
        from dataclasses import asdict, replace
        import pickle
        from salmonpy.distributed import ParallelPlan, SolverGroup, _plan_blocks
        from salmonpy.errors import InputError
        for raw, storage in [((0,), int), ((5, 1), tuple), ((9, 1, 5), range),
                             ((0, 1, 5, 6), tuple), (range(4100), range)]:
            g = SolverGroup('m', (2, 1), raw)
            self.assertFalse(hasattr(g, '__dict__'))
            self.assertIs(type(g._points), storage)
            self.assertIs(type(g.point_ids), tuple)
            self.assertEqual(asdict(g)['point_ids'], tuple(sorted(raw)))
            self.assertEqual(replace(g), g)
            plan = ParallelPlan((SolverGroup('f', (0,), role='field'), g))
            plan.validate(3)
            self.assertIs(plan.groups[1], g)
            self.assertEqual(plan.point_ids, tuple(sorted(raw)))
            copy = pickle.loads(pickle.dumps(plan))
            self.assertEqual(copy, plan)
            self.assertEqual(list(_plan_blocks(copy)), list(_plan_blocks(plan)))
            with self.assertRaises(InputError):
                ParallelPlan(plan.groups + (SolverGroup('other', (3,), (raw[-1],)),)).validate(4)
        with self.assertRaises(InputError):
            SolverGroup('m', (1,), (2, 2))

    def test_session_snapshot_and_no_extra_step_traffic(self):
        from salmonpy.distributed import SolverGroup
        from salmonpy.material_response import _BindingRuns
        domain = Domain(4)
        points = (3, 91)
        group = SolverGroup('matter', range(4), points)
        def worker(rank):
            comm = domain.endpoint(rank)
            comm.allgather = comm.Bcast = comm.Allreduce = lambda *a, **kw: self.fail('extra traffic')
            for ids, mixed in ((range(1, 129), None), (range(128), False), (range(127, -1, -1), True),
                               ((3, 8, 10, 91, 2**73), True)):
                a, b = (NS(key=key, backend=NS(reduction='leader')) for key in ('a', 'b'))
                supplied = {point: a if not mixed or point % 2 else b for point in ids}
                if mixed is None:
                    supplied = _BindingRuns((64, 128), (a, b))
                original = list(supplied.items())
                session = object.__new__(ResponseSession)
                session.context = NS(group=group, solver_comm=comm, is_leader=not rank)
                session._execution_mode = 'performance'
                session._store_bindings(supplied, points)
                if mixed is None:
                    self.assertIs(session._binding_snapshot, supplied)
                    self.assertIs(session._local_bindings[91], b)
                else:
                    supplied.clear()
                self.assertEqual(tuple(session._local_bindings), points)
                session._adapters = dict.fromkeys(points, NS(step=lambda value: value))
                for _ in range(2):
                    result, error, _ = session._material_update(np.ones((2, 3)), None,
                                                               field_packets=False, fail_fast=True)
                    self.assertIsNone(error)
                    np.testing.assert_array_equal(result, 0. if rank else 1.)
                    self.assertIsNotNone(session._binding_snapshot)
                exposed = session.bindings
                self.assertIs(type(exposed), dict)
                self.assertIs(session.bindings, exposed)
                self.assertEqual(list(exposed), list(ids))
                for point, binding in original:
                    self.assertIs(exposed[point], binding)
                exposed[3] = b
                self.assertIs(session._local_bindings[3], b)
        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS())}), ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, range(4)))
        self.assertFalse(domain.trace)

    def test_route_load_matches_layouts(self):
        fields = 12
        ranks = (37, 2, 5, 9, 11, 13, 15, 17, 19, 21, 23, 25)
        for layout in LAYOUTS:
            domain = Domain(fields)
            projection = traffic(300, fields, 4, 8, layout)
            edges = [([], []) for _ in ranks]
            for g in range(projection['groups']):
                routes = direct._material_routes(NS(point_ids=range(8)), owners(g, 8, fields, layout))
                for direction, blocks in enumerate((routes.drives, routes.currents)):
                    for rank, indices in blocks:
                        edges[rank][direction].append((g, indices))

            def worker(rank):
                comm = domain.endpoint(rank)
                comm.allgather = lambda *args: self.fail('unexpected replicated route list')
                r = object.__new__(ResponseSession)
                r.context = NS(plan=NS(groups=(NS(ranks=ranks),)), field_group=0)
                r._route_load = direct._route_load(comm, direct.Routes(*edges[rank], (), (), row_count=8))
                first = r.route_diagnostics()
                first['metrics'].clear()
                return r.route_diagnostics()

            with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max', MIN='min'))}), ThreadPoolExecutor(fields) as pool:
                reports = list(pool.map(worker, range(fields)))
            self.assertTrue(all(report == reports[0] for report in reports))
            self.assertCountEqual(domain.trace, [('route-load', op, size) for op, size in
                                                [('sum', 64), ('max', 32), ('min', 32)]] * fields)
            report = reports[0]
            metrics = report['metrics']
            self.assertEqual(report['empty_field_ranks'], projection['idle'])
            self.assertEqual(report['extra_shared_rows'], projection['owned'] - projection['points'])
            for key, total, peak in [('messages', 'aj_messages', 'peak_messages'),
                                     ('payload_bytes', 'aj_bytes', 'peak_bytes'),
                                     ('owned_rows', 'owned', 'peak_owned')]:
                self.assertEqual(metrics[key]['total'], projection[total])
                self.assertEqual(metrics[key]['peak'], projection[peak])
            self.assertEqual(round(metrics['messages']['peak_over_mean'], 2), projection['peak_over_mean'])
            if layout == 'grouped':
                self.assertEqual(metrics['messages']['peak_world_rank'], ranks[0])
                self.assertEqual(metrics['messages']['peak_over_active_mean'], 1.)

    def test_concentration_and_empty_routes(self):
        for size in (1, 8):
            domain = Domain(size)
            ranks = tuple(reversed(range(size)))
            def worker(rank):
                edges = [(i, range(3)) for i in range(20 if rank == 0 else int(rank == 1))]
                r = object.__new__(ResponseSession)
                r.context = NS(plan=NS(groups=(NS(ranks=ranks),)), field_group=0)
                self.assertIsNone(r.route_diagnostics())
                for parts in (edges, []):
                    r._route_load = direct._route_load(domain.endpoint(rank), direct.Routes(parts, parts, (), (), row_count=3 if parts else 0))
                    yield r.route_diagnostics()
            with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max', MIN='min'))}), ThreadPoolExecutor(size) as pool:
                results = list(pool.map(lambda rank: list(worker(rank)), range(size)))
            for hot, empty in results:
                self.assertEqual(empty['empty_field_ranks'], size)
                self.assertIsNone(empty['metrics']['messages']['peak_world_rank'])
                self.assertIsNone(empty['metrics']['messages']['peak_over_mean'])
                metric = hot['metrics']['owned_rows']
                self.assertEqual(metric['peak_world_rank'], ranks[0])
                self.assertEqual(metric['peak_share'], 20/21 if size > 1 else 1.)
                self.assertEqual(metric['peak_over_active_mean'], 40/21 if size > 1 else 1.)
            if size == 1:
                self.assertFalse(domain.trace)

    def test_admission_payloads(self):
        from tools.model_two_level_mpi import admission_payloads
        result = admission_payloads(groups=16)
        self.assertEqual(result['points'], 128)
        for name in ('point_bytes', 'contract_bytes'):
            self.assertLess(result[name], result['old_'+name]//2)

    def test_field_initialization(self):
        from tools.model_two_level_mpi import field_initialization
        profile = field_initialization()
        self.assertEqual(profile['points'], (WORLD-FIELD)//64*8)
        self.assertEqual(profile['explicit_map_receiver_bytes'], 77952*12*(FIELD-1))
        self.assertEqual(profile['explicit_index_map_bytes'], 77952*4)
        self.assertEqual(profile['index_map_bytes'], 0)
        self.assertEqual(profile['layer_argument_bytes'], 48)
        self.assertEqual(profile['explicit_indices_bytes'], 935424)
        self.assertEqual(profile['checkpoint_buffer_bytes'], 49152)
        self.assertLess(profile['layer_descriptor_bytes'], 128)
        self.assertEqual(profile['layer_receiver_bytes'], (FIELD-1)*profile['layer_descriptor_bytes'])
        self.assertEqual(profile['probe_blocks'], 5)
        self.assertEqual(profile['dense_A_E_bytes'], 3741696)
        grouped = self._projection(traffic, 'grouped')
        self.assertEqual((grouped['bcast'], grouped['reduce']), (9744, 9744))
        self.assertEqual(grouped['subgroup_bytes_each_way'], 117863424)
        self.assertEqual(grouped['peak_direct_A_E_bytes'], 384)
        self.assertEqual(grouped['direct_A_E_bytes'], profile['dense_A_E_bytes'])
        self.assertEqual(profile['probe_count_receiver_bytes'], (7+(FIELD+63)//64)*4*(FIELD-1))
        self.assertEqual(profile['probe_send_buffer_bytes'], 262144)
        self.assertEqual(profile['dense_probe_read_bytes'], FIELD*profile['probe_lines_bytes'])
        self.assertEqual(profile['shared_domains'], FIELD//4)
        self.assertEqual(profile['probe_read_bytes'], FIELD//4*profile['probe_lines_bytes'])
        blocks = []
        endpoint = NS(rank=0, size=FIELD, bcast=lambda header, root: header,
                      Bcast=lambda block, root: blocks.append(block.nbytes),
                      Allreduce=lambda flags, totals: np.copyto(totals, flags))
        direct.agree_field_map(endpoint, np.zeros((profile['points'], 3), dtype=np.int32),
                               None, 'synthetic map mismatch')
        self.assertEqual(len(blocks), profile['explicit_map_blocks'])
        self.assertEqual(sum(blocks)*(FIELD-1), profile['explicit_map_receiver_bytes'])

    def test_fixed_grid_candidates(self):
        from tools.model_two_level_mpi import fixed_plane
        report = fixed_plane()
        self.assertEqual(report['selected'], (1, 128, 128))
        baseline, _, _, best, split = report['candidates']
        self.assertEqual((baseline['peak_messages'], best['peak_messages']), (32, 2))
        for key in ('aj_messages', 'aj_bytes', 'peak_cells'):
            self.assertEqual(best[key], baseline[key])
        self.assertEqual(best['multi_rank_groups'], 0)
        self.assertLess(best['internal_faces'], baseline['internal_faces'])
        self.assertFalse(split['eligible'])
        self.assertEqual(split['multi_rank_groups'], 9744)

    def test_grid_controls_before_selection(self):
        from salmonpy.examples.mpi_mixed_native import _check_grid_controls
        shape, baseline = (32,)*3, (4, 1, 1)
        requests = [(shape, baseline, [[1, 4, 1]]), (list(shape), list(baseline), [(1, 4, 1)]),
                    (shape, (1, 4, 1), [[1, 4, 1]]), (shape, baseline, 'auto'),
                    (shape, baseline, None), (shape, baseline, [[1, 1, 4]]),
                    ((64,)*3, baseline, [[1, 4, 1]])]
        domain = Domain(len(requests))
        def worker(rank):
            return _check_grid_controls(domain.endpoint(rank), None, *requests[rank])
        with ThreadPoolExecutor(domain.size) as pool:
            futures = [pool.submit(worker, i) for i in range(domain.size)]
            for f in futures[:2]:
                self.assertIsNone(f.result())
            for f in futures[2:]:
                with self.assertRaisesRegex(ValueError, 'grid controls differ'):
                    f.result()
        self.assertEqual(domain.trace, ['collective']*domain.size)

    def test_interior_grid_rebalance(self):
        from salmonpy.coordinate_coupling import _select_coordinate_grid
        from salmonpy.examples.mpi_mixed_native import _select_field_grid
        from salmonpy.distributed import ParallelPlan
        plan = ParallelPlan.regular(field_ranks=32, material_groups=32, ranks_per_group=1,
                                    points_per_group=1)
        shape, baseline = (16, 128, 16), (4, 4, 2)
        points = {i: (2+8*(i//16), 3+16*(i%8), 2+8*((i//8)%2)) for i in range(32)}
        for coordinate in (False, True):
            domain = Domain(32 if coordinate else 64)
            def worker(rank):
                args = (domain.endpoint(rank), plan if not rank else None,
                        points if not rank else None, shape, baseline)
                return _select_coordinate_grid(*args) if coordinate else _select_field_grid(*args, 'auto')
            with ThreadPoolExecutor(domain.size) as pool:
                results = list(pool.map(worker, range(domain.size)))
            self.assertEqual(domain.trace, ['collective']*domain.size)
            self.assertTrue(all(grid == (2, 8, 2) for grid, _ in results))
            reports = results[0][1]['candidates']
            self.assertLessEqual(len(reports), 9)
            best = next(r for r in reports if r['grid'] == (2, 8, 2))
            self.assertEqual((reports[0]['peak_messages'], best['peak_messages']), (4, 2))
            for key in ('aj_messages', 'aj_bytes', 'neighbor_pairs', 'internal_faces', 'peak_cells'):
                self.assertLessEqual(best[key], reports[0][key])

    def test_automatic_fixed_plane(self):
        from tools.model_two_level_mpi import fixed_plane
        report = fixed_plane(automatic=True)
        self.assertEqual(report['selected'], (1, 128, 128))
        self.assertLessEqual(len(report['candidates']), 9)
        best = next(r for r in report['candidates'] if r['grid'] == report['selected'])
        self.assertEqual((best['peak_messages'], best['aj_messages'], best['aj_bytes']),
                         (2, 19488, 3741696))

    def test_no_extra_field_neighbors_or_drive_peers(self):
        from salmonpy.distributed import ParallelPlan
        plan = ParallelPlan.regular(field_ranks=4, material_groups=1, ranks_per_group=2,
                                    points_per_group=2)
        # Both layouts involve two J owners, but only one A source in the baseline.
        points = {0: (8, 2, 2), 1: (2, 10, 2)}
        report = direct.compare_field_grids(plan, points, (32,)*3,
                                            [(4,1,1), (1,4,1), (2,2,1)])
        base, wider, more_faces = report['candidates']
        self.assertEqual(wider['widened_groups'], 1)
        self.assertFalse(wider['eligible'])
        self.assertGreater(more_faces['neighbor_pairs'], base['neighbor_pairs'])
        self.assertFalse(more_faces['eligible'])

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MIN='min', MAX='max'))})
    def test_field_grid_selection(self):
        from salmonpy.examples.mpi_mixed_native import _select_field_grid
        from salmonpy.distributed import ParallelPlan
        plan = ParallelPlan.regular(field_ranks=4, material_groups=4, ranks_per_group=2,
                                    points_per_group=2)
        shape, baseline, better = (32, 32, 32), (4, 1, 1), (1, 4, 1)
        points = {i: (3, 8*(i//2)+2, 2+i%2) for i in range(8)}
        domain = Domain(12)
        def worker(rank):
            comm = domain.endpoint(rank)
            self.assertEqual(_select_field_grid(comm, None, None, shape, baseline, None),
                             (baseline, None))
            return _select_field_grid(comm, plan if rank == 0 else None, points if rank == 0 else None,
                                      shape, baseline, [better, (1, 1, 3)])
        with ThreadPoolExecutor(12) as pool:
            results = list(pool.map(worker, range(12)))
        self.assertEqual(domain.trace, ['collective']*12)
        self.assertTrue(all(grid == better for grid, _ in results))
        self.assertTrue(all(report is None for _, report in results[1:]))
        domain.trace.clear()
        def automatic(rank):
            return _select_field_grid(domain.endpoint(rank), plan if rank == 0 else None,
                                      points if rank == 0 else None, shape, baseline, 'auto')
        with ThreadPoolExecutor(12) as pool:
            selected = list(pool.map(automatic, range(12)))
        self.assertEqual(domain.trace, ['collective']*12)
        self.assertTrue(all(grid == better for grid, _ in selected))
        self.assertTrue(all(report is None for _, report in selected[1:]))
        before, after, invalid = results[0][1]['candidates']
        self.assertEqual((before['peak_messages'], after['peak_messages']), (8, 2))
        self.assertEqual((before['aj_messages'], before['aj_bytes']), (8, 384))
        self.assertEqual((after['aj_messages'], after['aj_bytes'], after['widened_groups']), (8, 384, 0))
        self.assertFalse(invalid['eligible'])
        self._check_field_routes(plan, points, shape, baseline, better, direct._yee_tiles)
        split = {i: (3, 2+8*(i%2), 2+i//2) for i in range(8)}
        rejected = direct.compare_field_grids(plan, split, shape, [baseline, better])
        self.assertEqual(rejected['selected'], baseline)
        self.assertEqual(rejected['candidates'][1]['widened_groups'], 4)

    def _check_field_routes(self, plan, points, shape, baseline, better, tiles):
        # Reconstruct both directions using actual route offsets and unique point values.
        for grid in (baseline, better):
            owner = tiles(shape, grid, 4)
            drives = np.arange(24, dtype=float).reshape(8, 3)
            currents = np.full_like(drives, np.nan)
            by_rank = {rank: {i: drives[i] for i, cell in points.items() if rank in owner(cell)}
                       for rank in range(4)}
            fields = Domain(4)
            def field_worker(rank):
                comm = fields.endpoint(rank)
                rows = tuple(by_rank[rank])
                ctx = NS(plan=plan, group=plan.groups[0], solver_comm=comm)
                response = NS(context=ctx, _field_local_rows=rows,
                              _route_groups=[1+i//2 for i in range(rank, 8, 4)])
                layout = direct.partition_ports(comm, rows, 8)
                routes, _ = direct._field_routes(response, layout, True)
                return direct._route_load(comm, routes)
            with ThreadPoolExecutor(4) as pool:
                loads = list(pool.map(field_worker, range(4)))
            self.assertTrue(all(load == loads[0] for load in loads))
            self.assertEqual(loads[0][:2], (8, 384))
            self.assertEqual(loads[0][8:10], (8, 384) if grid == baseline else (2, 96))
            for g in range(4):
                ids = np.arange(2*g, 2*g+2)
                routes = direct._material_routes(NS(point_ids=ids), [owner(points[i]) for i in ids])
                local = np.full((2, 3), np.nan)
                for rank, offsets in routes.drives:
                    local[offsets] = [by_rank[rank][i] for i in ids[offsets]]
                for rank, offsets in routes.currents:
                    for i in ids[offsets]:
                        self.assertIn(i, by_rank[rank])
                    currents[ids[offsets]] = -local[offsets]
            self.assertEqual(currents.tobytes(), (-drives).tobytes())

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MIN='min', MAX='max'))})
    def test_coordinate_selection(self):
        from salmonpy.coordinate_coupling import _select_coordinate_grid
        from salmonpy.distributed import ParallelPlan
        from salmonpy.errors import InputError
        plan = ParallelPlan.regular(field_ranks=4, material_groups=4, ranks_per_group=2,
                                    points_per_group=2)
        shape, baseline, better = (32, 32, 32), (4, 1, 1), (1, 4, 1)
        points = {i: (3, 8*(i//2)+2, 2+i%2) for i in range(8)}
        domain = Domain(4)
        def worker(rank):
            return _select_coordinate_grid(domain.endpoint(rank), plan if not rank else None,
                                           points if not rank else None, shape, baseline)
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(worker, range(4)))
            self.assertEqual(domain.trace, ['collective']*4)
            self.assertTrue(all(grid == better for grid, _ in results))
            self.assertTrue(all(report is None for _, report in results[1:]))
            self._check_field_routes(plan, points, shape, baseline, better, direct._coordinate_tiles)
            # A new shared face costs an extra J delivery. Keep the baseline.
            points[0] = (3, 7, 2)
            rejected = list(pool.map(worker, range(4)))
            self.assertTrue(all(grid == baseline for grid, _ in rejected))
            points[0] = (0, 7, 2)
            futures = [pool.submit(worker, rank) for rank in range(4)]
            for future in futures:
                with self.assertRaisesRegex(InputError, 'boundary'):
                    future.result()

    def test_coordinate_joint_layout(self):
        from salmonpy.coordinate_coupling import CoordinateEHField
        from salmonpy.distributed import ParallelPlan, _plan_groups
        from salmonpy.material_response import _regular_gid
        from salmonpy.errors import InputError

        shape, baseline = (32,)*3, (4, 1, 1)
        args = dict(field_ranks=4, material_groups=4, ranks_per_group=1, points_per_group=2,
                    first_point=10)
        a, b = object(), object()
        bindings = dict.fromkeys(range(10, 18), a)
        def choose(points, materials, controls, invalid=None):
            domain = Domain(8)
            def worker(rank):
                return CoordinateEHField.plan_layout(domain.endpoint(rank), shape=shape,
                    grid=baseline, points=points if not rank else None,
                    bindings=materials if not rank else None, **controls)
            with ThreadPoolExecutor(8) as pool:
                futures = [pool.submit(worker, i) for i in range(8)]
                if invalid:
                    for f in futures:
                        with self.assertRaisesRegex(InputError, invalid):
                            f.result()
                    return
                results = [f.result() for f in futures]
            self.assertEqual(domain.trace, ['collective']*8)
            plan, grid, report = results[0]
            for local, selected, details in results[1:]:
                self.assertEqual(local.groups, plan.groups)
                self.assertEqual(selected, grid)
                self.assertIsNone(details)
            plan.validate(8)
            return plan, grid, report

        for paired, cells, expected in (
            (True, [(12,12,7),(10,7,10),(7,7,5),(10,12,3),(21,7,3),(12,7,5),(12,26,21),(7,12,19)],
             (14,8,10,6)),
            (False, [(7,26,10),(10,10,19),(7,5,21),(26,21,3),(21,3,10),(7,26,26),(12,7,21),(12,19,10)],
             (16,6,13,4))):
            points = dict(enumerate(cells, 10))
            plan, grid, report = choose(points, bindings, args)
            self.assertEqual(report['paired'], paired)
            self.assertEqual(report['group_by_stripe'], not paired)
            # Replay the same zero-based geometry in the scale model. The
            # mock communicator above uses one-based-offset transport IDs.
            from tools.model_two_level_mpi import joint_profile
            model = joint_profile(12, 4, 2, 2, cells, shape, baseline, coordinate=True)
            self.assertEqual(model['selected']['grid'], grid)
            self.assertEqual(model['selected']['paired'], paired)
            self.assertEqual(model['initialization']['selected_mask_bytes'], int(paired))
            self.assertEqual(model['initialization']['mask_receiver_bytes'], 22*int(paired))
            self.assertEqual(model['step']['aj_messages'], expected[2])
            self.assertEqual(model['step']['peak_messages'], expected[3])
            self.assertEqual(model['step']['link_messages'], expected[2]+2*model['selected']['shared_edges'])
            self.assertEqual(model['step']['subgroup_variable_bytes'], 384)
            self.assertEqual(model['initialization']['raw_i64_bytes_per_field'], 192)
            old = report['sequential']
            self.assertNotEqual(grid, old['grid'])
            actual = direct.compare_field_grids(plan, points, shape, [grid], coordinate=True)['candidates'][0]
            self.assertEqual((old['aj_messages'], old['peak_messages'],
                              actual['aj_messages'], actual['peak_messages']), expected)
            self.assertGreater(actual['shared_edges'], 0)
            selected = next(r for r in report['candidates'] if r['grid'] == grid
                            and r['paired'] == paired and r['group_by_stripe'] != paired)
            self.assertTrue(selected['eligible'])
            for key in direct._GRID_LIMITS + direct._COORDINATE_LIMITS:
                self.assertLessEqual(selected[key], old[key])
                # A single-grid reference always compares its widths to itself.
                if key != 'widened_groups':
                    self.assertEqual(selected[key], actual[key])
            owner = direct._coordinate_tiles(shape, grid, 4)
            values = np.arange(24, dtype=float).reshape(8,3)
            values[::2,0] = -0.
            delivered = []
            payloads = []
            for gid, group in enumerate(plan.groups[1:], 1):
                ids = group.point_ids
                self.assertTrue(all(_regular_gid(_plan_groups(plan), p-10) == gid for p in ids))
                routes = direct._material_routes(group, [owner(points[p]) for p in ids])
                local = np.empty((2,3))
                def recv(buf, source, tag):
                    payloads.append(buf.nbytes)
                    buf[:] = values[[p-10 for p in ids if owner(points[p])[0] == source]]
                def send(buf, dest, tag):
                    payloads.append(buf.nbytes)
                    rows = [p-10 for p in ids if dest in owner(points[p])]
                    self.assertEqual(buf.tobytes(), values[rows].tobytes())
                    delivered.extend((r, dest) for r in rows)
                endpoint = NS(Recv=recv, Send=send)
                direct._payload(endpoint, routes.drives, local, False, 27103)
                direct._payload(endpoint, routes.currents, local, True, 27104)
            self.assertEqual((len(payloads), sum(payloads)),
                             (model['step']['aj_messages'], model['step']['aj_bytes']))
            self.assertCountEqual(delivered, [(p-10, rank) for p in points for rank in owner(points[p])])
            fixed = ParallelPlan.regular(**args)
            self.assertIs(choose(points, bindings, dict(plan=fixed))[0], fixed)
            mixed = {p: a if p < 14 else b for p in points}
            self.assertEqual(choose(points, mixed, args)[0].groups, fixed.groups)
            self.assertEqual(choose(points, bindings, dict(args, group_by_stripe=False))[0].groups,
                             fixed.groups)
            self.assertEqual(choose(points, None, args)[0].groups, fixed.groups)
            pinned = dict(args, group_by_stripe=True)
            self.assertEqual(choose(points, bindings, pinned)[0].groups,
                             ParallelPlan.regular(**pinned).groups)
        choose(points | {10:(0,7,7)}, bindings, args, invalid='boundary')
        choose(points, {}, args, invalid='binding required')
        choose(points | {99:(3,3,3)}, bindings, args, invalid='map every response point')
        choose(points, bindings, dict(args, plan=fixed), invalid='explicit plan')

    def test_coordinate_ghost_ownership(self):
        from itertools import product
        for shape, grid in (((11, 13, 15), (2, 2, 2)), ((5, 6, 7), (5, 3, 1))):
            owners = direct._coordinate_tiles(shape, grid, int(np.prod(grid)))
            tiles = []
            for q in product(*(range(p) for p in grid)):
                tiles.append([(n*x//p-1, n*(x+1)//p) for n, p, x in zip(shape, grid, q)])
            for cell in product(*(range(1, n-1) for n in shape)):
                expected = tuple(r for r, tile in enumerate(tiles)
                                 if all(lo <= i <= hi for (lo, hi), i in zip(tile, cell)))
                self.assertEqual(owners(cell), expected)
            if len(tiles) == 8:
                self.assertEqual(owners((5, 6, 7)), tuple(range(8)))

    def test_coordinate_fixed_plane(self):
        from tools.model_two_level_mpi import fixed_plane
        report = fixed_plane(automatic=True, coordinate=True)
        self.assertEqual(report['selected'], (1, 128, 128))
        base = report['candidates'][0]
        best = next(r for r in report['candidates'] if r['grid'] == report['selected'])
        for key, expected in [('peak_messages', (32, 2)), ('peak_bytes', (6144, 384)),
                              ('aj_messages', (29232, 19488)), ('aj_bytes', (5612544, 3741696)),
                              ('shared_edges', (616, 0))]:
            self.assertEqual((base[key], best[key]), expected)
        for key in ('halo_axes', 'core_faces', 'padded_faces'):
            self.assertLessEqual(best[key], base[key])

    def test_yee_candidate_ownership(self):
        from tools.model_two_level_mpi import compare_field_grids, _yee_tiles, ParallelPlan
        shape, grid = (11, 10, 9), (2, 2, 2)
        points = {0: (6, 5, 5), 1: (6, 3, 2), 2: (1, 1, 1), 3: (10, 9, 8)}
        plan = ParallelPlan.regular(field_ranks=8, material_groups=2, ranks_per_group=2, points_per_group=2)
        domain = Domain(8)

        def worker(rank):
            # Enumerate centers and faces directly against clipped tile bounds.
            lower = ((rank % 2)*6, ((rank//2) % 2)*5, (rank//4)*5)
            upper = tuple(min(n, a+b) for n, a, b in zip(shape, lower, (6, 5, 5)))
            rows = []
            for row, cell in points.items():
                if any(all(a <= x-(d == face) < b for d, (a, x, b) in enumerate(zip(lower, cell, upper)))
                       for face in (-1, 0, 1, 2)):
                    rows.append(row)
            return direct.partition_ports(domain.endpoint(rank), rows, len(points)).owners

        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MIN='min'))}), ThreadPoolExecutor(8) as pool:
            actual = {i: tuple(peers) for part in pool.map(worker, range(8)) for i, peers in part.items()}
        owner = _yee_tiles(shape, grid, 8)
        self.assertEqual(actual, {i: owner(cell) for i, cell in points.items()})
        self.assertEqual(actual[0], (3, 5, 6, 7))
        report = compare_field_grids(plan, points, shape, [grid, (4, 2, 1), (1, 1, 1)])
        first, short, mismatch = report['candidates']
        self.assertEqual(first['extra_shared_rows'], 4)
        self.assertIn('stencil', short['rejected'])
        self.assertIn('rank count', mismatch['rejected'])
        self.assertEqual(report['selected'], grid)
        with self.assertRaises(ValueError):
            compare_field_grids(plan, points | {0: shape}, shape, [grid])

    def test_joint_model_keeps_transport_order_for_io(self):
        from tools.model_two_level_mpi import io_profile, joint_profile, scheduled_load
        cells = [(19, 19+i//4, 18+i%4) for i in range(8)]
        profile = joint_profile(12, 4, 2, 2, cells, (40,)*3, (1,4,1))
        self.assertTrue(profile['selected']['group_by_stripe'])
        self.assertEqual(profile['step']['aj_messages'], 9)
        owner = direct._yee_tiles((40,)*3, (1,1,4), 4)
        original = [owner(p) for p in cells]
        io = io_profile(12, 4, 2, 2, 'test', ownership=original)
        self.assertEqual(profile['checkpoint'], scheduled_load(io, 10000))
        self.assertEqual(profile['probes'], io['probes'])
        self.assertEqual(profile['step']['relay']['node_peak_bytes'], profile['step']['aj_bytes'])
        with self.assertRaises(ValueError):
            io_profile(12, 4, 2, 2, 'test', ownership=original[:-1])

    def test_observation_io(self):
        from tools.model_two_level_mpi import output_load
        for counts in ([1]*64, [0]*63+[64]):
            result = output_load(counts, 3)
            self.assertEqual(result['verify_bytes'], 33070)
            self.assertEqual(result['verify_peak_bytes'], 562)
            self.assertEqual(result['files'], 1)
        result = output_load([0]*64 + [257, 0, 1], 2)
        self.assertEqual(result['files'], 1)
        self.assertEqual(result['total_writes'], 5)
        self.assertEqual(result['previous_verify_peak_bytes'], 172*172+46)
        hot = output_load([9744]+[0]*63, 260)
        self.assertEqual((hot['previous_peak_writes_per_sample'], hot['peak_writes_per_sample']), (39, 1))
        self.assertEqual(hot['peak_format_chunks'], 39)
        self.assertEqual(hot['row_buffer_bytes'], 9744*172)
        for n, calls in ((0, 0), (257, 1), (16384, 1), (16385, 2)):
            batch = output_load([0, n], 2)
            self.assertEqual(batch['peak_writes_per_sample'], calls)
            self.assertEqual(batch['total_row_buffer_bytes'], 172*min(n, 16384))
        self.assertEqual(result['verify_peak_bytes'], 8*172)
        self.assertEqual(result['verify_readers'], 67)
        uneven = output_load([1]+[0]*127+[128], 260)
        self.assertEqual(uneven['verify_bytes'], 129*260*172+92)
        self.assertEqual(uneven['verify_peak_bytes'], 260*172+46)
        self.assertEqual(output_load([1]*129, 0)['verify_bytes'], 3*46)
        self.assertEqual(output_load([0]*64, 1)['files'], 0)

    def test_checkpoint_history_io(self):
        from tools.model_two_level_mpi import frame_load
        from salmonpy._checkpoint_frames import _TARGET
        small = frame_load(4, 4)
        self.assertEqual(small['files'], 2)
        self.assertEqual(small['clone_hash_read_bytes'], 384)
        self.assertEqual(small['copy_hash_read_bytes'], 99840)
        self.assertEqual(small['portable_copy_read_bytes'], 199296)
        points = 2*_TARGET//96
        changed = frame_load(points, 4, previous=1, step=2, available=False)
        self.assertNotEqual(changed['previous_files'], changed['files'])
        self.assertEqual(changed['append_from'], 0)
        self.assertEqual(changed['new_bytes'], changed['frame_bytes'])

    def test_synthetic_relay_samples(self):
        from tools.model_two_level_mpi import relay_samples
        from salmonpy._checkpoint_frames import _pack_relay_values, _unpack_relay_values
        samples = dict(relay_samples(32, batches=3))
        self.assertEqual(set(samples), {'zero', 'uniform', 'polarized', 'smooth', 'noise'})
        for name, blocks in samples.items():
            self.assertEqual(blocks.shape, (3, 32, 1, 4, 3))
            for block in blocks:
                packet = _pack_relay_values(block)
                if name in ('zero', 'uniform'):
                    self.assertIsInstance(packet, bytes)
                if isinstance(packet, bytes):
                    self.assertLessEqual(len(packet)*8, block.nbytes*7)
                    self.assertEqual(_unpack_relay_values(packet, 4).tobytes(), block.tobytes())

    def test_representative_rows_at_scale(self):
        from tools.model_two_level_mpi import io_profile, scheduled_load
        shape = (77952, 1, 4, 3)
        for values, expected, packets in ((np.zeros(shape), 657792, 73724), (np.ones(shape), 7732608, 73724),
                                 (np.random.default_rng(42).standard_normal(shape), 35092864, 281968)):
            profile = io_profile(WORLD, FIELD, 64, 8, 'striped', relay_values=values)
            report = scheduled_load(profile, 10000)
            self.assertEqual(report['remote_packets'], packets)
            self.assertEqual(report['peak_writer_with_relay'], 700 if packets == 73724 else 2312)
            self.assertLessEqual(8*report['extra_bytes'], report['remote_bytes']-report['extra_bytes'])
            self.assertEqual(report['remote_bytes']+report['saved_value_bytes'], 53799040 if packets == 73724 else expected)
            self.assertEqual(report['remote_bytes'], expected)

    def test_irregular_frame_routes(self):
        from tools.model_two_level_mpi import io_profile, scheduled_load
        for layout, relay, packets, volume, peak in (
                ('grouped_striped_root', False, 39440, 32427616, 312),
                ('striped_empty_root', True, 281952, 35093280, 2312)):
            profile = io_profile(WORLD, FIELD, 64, 8, layout)
            self.assertEqual(profile['frames']['previous_root_relay'], not relay)
            self.assertEqual(profile['frames']['relay_selected'], relay)
            report = scheduled_load(profile, 10000)
            self.assertEqual((report['remote_packets'], report['remote_bytes'],
                              report['peak_writer_with_relay']), (packets, volume, peak))
            self.assertLessEqual(report['remote_packets'], report['direct_packets'])
            self.assertEqual(report['relay_barriers'], 0)

    def test_scheduled_load(self):
        from tools.model_two_level_mpi import io_profile, scheduled_load
        profile = self._projection(io_profile, 'grouped')
        default = scheduled_load(profile, 10001)
        frequent = scheduled_load(profile, 10001, 100)
        disabled = scheduled_load(profile, 10001, record=False)
        self.assertEqual((default['interval'], default['saves'], frequent['saves']), (2500, 4, 100))
        self.assertEqual(default['total_copy_write_bytes'], 10*77952*96)
        self.assertEqual(default['peak_export_batch_bytes'], 128*8*96)
        self.assertEqual(default['remote_packets'], 39420)
        for policy in (default, frequent, disabled):
            self.assertEqual((policy['schedule_init_bcasts'], policy['schedule_init_allreduces'],
                              policy['schedule_init_allgathers'], policy['schedule_init_vote_bytes']), (1, 1, 0, 24))
        self.assertEqual((default['schedule_allgathers'], default['schedule_allreduces']), (0, 8))
        self.assertEqual(default['relay_barriers'], 0)
        striped = scheduled_load(self._projection(io_profile, 'striped'), 10000)
        self.assertEqual((striped['direct_packets'], striped['remote_packets']), (311788, 281968))
        self.assertEqual((striped['extra_bytes'], striped['relay_barriers']), (2666912, 0))
        self.assertEqual(striped['saved_index_bytes'], 551680)
        self.assertEqual(striped['remote_bytes'], 35092864)
        self.assertEqual(striped['peak_writer_packets'], 2188)
        self.assertEqual(striped['peak_writer_with_relay'], 2312)
        self.assertEqual(frequent['remote_bytes'], 810617600)
        self.assertEqual(frequent['total_copy_write_bytes'], 5050*77952*96)
        self.assertEqual(default['spool_write_bytes'], 4*(77952*96+FIELD*64))
        for key in ('remote_packets', 'remote_bytes', 'spool_write_bytes', 'last_payload_bytes'):
            self.assertEqual(frequent[key], 25*default[key])
            self.assertEqual(disabled[key], 0)
        for key in ('schedule_bcasts', 'schedule_allgathers', 'schedule_allreduces', 'final_export_array_bytes'):
            self.assertEqual(default[key], disabled[key])

    def test_sampled_frame_load(self):
        from tools.model_two_level_mpi import sampled_frame_load
        result = sampled_frame_load(77952, FIELD, 1100, 1200, 100)
        self.assertEqual(result['samples'], 12)
        self.assertEqual(result['new_bytes'], 7483392)
        self.assertEqual(result['frame_bytes'], 89800704)
        self.assertEqual(result['payload_files'], 128)

    def test_frame_writer_threshold(self):
        from tools.model_two_level_mpi import frame_load
        from salmonpy._checkpoint_frames import CheckpointHistory, plan_frames
        history = object.__new__(CheckpointHistory)
        history.rows, history._regular, history.published = 0, {}, None
        comm = NS(size=FIELD, bcast=lambda value, root: value)
        context = NS(plan=NS(point_ids=range(77952)), group=NS(ranks=range(FIELD)), solver_comm=comm)
        response = NS(context=context, _owned_rows=np.array([], dtype=int), _direct_routes=NS(drives=[]))
        for step in (1146, 1147, 1148):
            history.count = step
            header, _, _ = plan_frames(response, history, step)
            model = frame_load(77952, FIELD, step-1, step)
            self.assertEqual(len(header['writers']), model['files'])
            if history.published:
                self.assertEqual('segment_ends' in header, bool(model['append_from']))
            history.published = step, header, None
        self.assertEqual(model['fresh_files'], 129)
        self.assertEqual(model['files'], 128)
        self.assertEqual(header['segment_ends'], [1146, 1147, 1148])
        self.assertEqual(model['new_bytes'], 7483392)
        self.assertEqual(model['frame_bytes'], 8590934016)
        self.assertEqual(model['peak_append_bytes'], 58464)
        self.assertEqual(model['peak_file_bytes'], 64 << 20)
        self.assertEqual(model['payload_files'], 256)
        long_run = frame_load(77952, FIELD, 9999, 10000, prior_files=128)
        self.assertEqual(long_run['payload_files'], 1152)
        self.assertEqual(long_run['peak_writer_bytes'], 584640000)
        self.assertEqual(long_run['peak_file_bytes'], 64 << 20)
        for step in (1149, 10000):
            history.count = step
            header, _, _ = plan_frames(response, history, step)
            self.assertEqual(header['writers'], list(range(128)))
            self.assertEqual(header['segment_ends'][-2:], [1148, step])
            self.assertEqual(frame_load(77952, FIELD, 1148, step, prior_files=128)['files'], 128)
        history.count = 1149
        context.group.ranks = (1, 0, *range(2, FIELD))
        changed, _, _ = plan_frames(response, history, 1149)
        self.assertEqual(changed['writers'][:2], [1, 0])
        self.assertNotIn('segment_ends', changed)
        history.published = None
        history.count = 1148
        header, _, _ = plan_frames(response, history, 1148)
        self.assertEqual(len(header['writers']), 129)
        self.assertNotIn('segment_ends', header)

    def test_full_size_history_packets(self):
        from tools.model_two_level_mpi import io_profile
        from salmonpy._checkpoint_frames import _packets
        # Replay only one appended frame with synthetic zero-valued components.
        from salmonpy._checkpoint_frames import CheckpointHistory
        keys = CheckpointHistory.keys
        for layout in LAYOUTS:
            profile = self._projection(io_profile, layout)
            history = profile['frames']
            by_rank = [[] for _ in range(FIELD)]
            for g in range((WORLD-FIELD)//64):
                for j, entry in enumerate(owners(g, 8, FIELD, layout)):
                    by_rank[entry[0]].append(8*g+j)
            count = sum(map(len, by_rank))
            received = [0]*history['files']
            data = indices = 0
            for rank, rows in enumerate(by_rank):
                if not rows:
                    continue
                values = np.zeros((len(rows), 3))
                for dest, (ids, _, block) in _packets(np.asarray(rows), np.arange(len(rows)),
                        [dict.fromkeys(keys, values)], keys, len(received), count):
                    if dest != rank:
                        received[dest] += 1
                        indices += ids.nbytes
                        data += block.nbytes
            self.assertEqual((sum(received), max(received), data, indices),
                             (history['remote_packets'], history['peak_incoming_packets'],
                              history['remote_values_bytes'], history['remote_index_bytes']), layout)
            self.assertEqual(profile['probe_scatterv_receiver_bytes'], 16*(count-len(by_rank[0])))

    def test_fixed_point_count_sweep(self):
        for r in (8, 16, 32, 64, 128, 256, 512):
            t = traffic(WORLD, FIELD, r, r//8, 'grouped')
            self.assertEqual((t['points'], t['aj_bytes']), (77952, 3741696))
            self.assertEqual(t['aj_messages'], 2*t['groups'])
            self.assertEqual(t['bcast'], t['groups'])
            self.assertEqual(t['reduce'], t['groups'])
            self.assertEqual(t['subgroup_bytes_each_way'], 24*77952*(r-1))
            self.assertEqual(t['node_peak_bytes'], 4*t['peak_bytes'])

    def test_full_size_recorded_edges(self):
        # Replay every material leader sequentially against a recording endpoint.
        # Count each crossing once, at the material end of the real A/J routes.
        for layout in LAYOUTS:
            projection = self._projection(traffic, layout)
            calls = np.zeros(FIELD, dtype=np.int64)
            sizes = np.zeros_like(calls)
            def receive(buf, source, tag):
                self.assertEqual(tag, 27103)
                calls[source] += 1
                sizes[source] += buf.nbytes
                buf.fill(1.)
            def send(buf, dest, tag):
                self.assertEqual(tag, 27104)
                calls[dest] += 1
                sizes[dest] += buf.nbytes
            endpoint = NS(Recv=receive, Send=send)
            group = NS(point_ids=tuple(range(8)))
            data = np.zeros((8, 3))
            for g in range(projection['groups']):
                routes = direct._material_routes(group, owners(g, 8, FIELD, layout))
                direct._payload(endpoint, routes.drives, data, False, 27103)
                direct._payload(endpoint, routes.currents, data, True, 27104)
            for observed, key in ((calls.sum(), 'aj_messages'), (sizes.sum(), 'aj_bytes'),
                                  (calls.max(), 'peak_messages'), (sizes.max(), 'peak_bytes'),
                                  ((calls == 0).sum(), 'idle'),
                                  (calls.reshape(-1, 4).sum(axis=1).max(), 'node_peak_messages'),
                                  (sizes.reshape(-1, 4).sum(axis=1).max(), 'node_peak_bytes')):
                self.assertEqual(observed, projection[key], (layout, key))

    def test_subgroup_counts_and_bytes(self):
        from salmonpy.distributed import SolverGroup
        in_place = object()
        for k in (1, 8, 1024, 1025, 4097):
            domain = Domain(4)
            points = tuple(range(k))
            projection = traffic(8, 4, 4, k, 'grouped')
            broadcasts, reductions = [], []
            def worker(rank):
                comm = domain.endpoint(rank)
                def broadcast(data, root):
                    if rank != root:
                        broadcasts.append(data.nbytes)
                    data[:] = comm.bcast(data.copy(), root)
                def reduce(data, result, *, op, root):
                    if rank != root:
                        self.assertIsNone(result)
                        reductions.append(data.nbytes)
                    else:
                        self.assertIs(data, in_place)
                        data = result
                    gathered = comm.gather(data.copy(), root)
                    if rank == root:
                        result[:] = np.sum(gathered, axis=0)
                comm.Bcast, comm.Reduce = broadcast, reduce
                r = object.__new__(ResponseSession)
                r.context = NS(group=SolverGroup("matter", range(4), points),
                               solver_comm=comm, is_leader=rank == 0)
                r._execution_mode = 'performance'
                r.bindings = dict.fromkeys(points, NS(backend=NS(reduction='sum')))
                r._adapters = dict.fromkeys(points, NS(step=lambda value: value))
                values = np.full((k, 3), rank + 1.)
                direct._share_drives(comm, values)
                result, _, _ = r._material_update(values, None, field_packets=False, fail_fast=True)
                if not rank:
                    np.testing.assert_array_equal(result, 4.)
            with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum', IN_PLACE=in_place))}), ThreadPoolExecutor(4) as pool:
                list(pool.map(worker, range(4)))
            for calls, key in ((broadcasts, 'bcast'), (reductions, 'reduce')):
                self.assertEqual(projection[key], 1)
                self.assertEqual(calls, [24*k]*3)
                self.assertEqual(sum(calls), projection['subgroup_bytes_each_way'])


class CheckpointCosts(unittest.TestCase):
    @classmethod
    def _summary(cls):
        from tools.model_two_level_mpi import checkpoint_summary
        if not hasattr(cls, '_checkpoint_cases'):
            cls._checkpoint_cases = checkpoint_summary()
            cls.addClassCleanup(delattr, cls, '_checkpoint_cases')
        return deepcopy(cls._checkpoint_cases)

    def test_cumulative_load_distinguishes_steps_saves_and_peaks(self):
        from tools.model_two_level_mpi import cumulative_load, material_summary
        cases = self._summary()
        io = cases['default']
        trees = material_summary()
        report = dict(steps=10000, checkpoint_io=dict(default=io, save_control=cases['save_control']),
                      policies=dict(default=dict(saves=4, final_export_array_bytes=77952*96*10000)),
                      material_trees=trees, layouts=dict(grouped=dict(
                          relay=traffic(640000, 16384, 64, 8, 'grouped')['relay'],
                          export=dict(npz_files=1540, publication_allreduces=43,
                                      publication_reduces=20, publication_bcasts=40))))
        baseline = cumulative_load(report)
        totals = cumulative_load(report, checkpoint=True)
        for key in ('checkpoint_saves', 'callback_world_votes', 'callback_leader_votes',
                    'callback_bytes', 'callback_stages', 'pack_write_bytes',
                    'verification_read_bytes', 'sha_input_bytes', 'checkpoint_peak_inodes'):
            self.assertEqual(baseline[key], 0, key)
            self.assertGreater(totals[key], 0, key)
        for key in ('material', 'layouts', 'export_array_bytes'):
            self.assertEqual(baseline[key], totals[key], key)
        self.assertEqual(baseline['export_array_bytes'], 74833920000)
        self.assertEqual(totals['checkpoint_saves'], 4)
        self.assertEqual(totals['layouts']['grouped']['export_collectives'], 103)
        self.assertEqual(totals['callback_world_votes'], 8)
        self.assertEqual(totals['callback_leader_votes'], 24)
        self.assertEqual(totals['callback_stages'], 1280)
        self.assertEqual(totals['checkpoint_peak_inodes'], io['peak'])
        reread = (9744*63*8*((1 << 20)+56) + 256*63*((8 << 20)+56))
        self.assertEqual(io['member_directory_reads'], 9744*63+2*256*63)
        self.assertEqual(io['previous_member_directory_reads'], (9744*16+256*3)*63)
        self.assertEqual(io['repeated_tag_bytes_saved'], (9744*8+256)*63*8)
        self.assertEqual(io['paired_body_saved'], 10000*(8 << 20))
        self.assertEqual(io['paired_header_bytes'], (9744*8+256)*56)
        self.assertEqual(totals['verification_read_bytes'],
                         4*(io['pack_bytes']+io['final_pass_bytes']+reread-io['paired_body_saved']+io['paired_header_bytes']))
        self.assertEqual(io['final_pass_files'], 9744+256)
        self.assertEqual(io['final_pass_bytes'], 9744*512*((1 << 20)+56)+16384*((8 << 20)+56))
        self.assertEqual(io['max_rank_sha'], 555792384+(1024 << 20)+512*56)
        payload = (10000*512 << 20) + 640000*4096
        expected_sha = (2*payload+io['pack_bytes']-io['paired_body_saved']
                        +io['final_pass_bytes']+(10000*512 << 20))
        self.assertEqual(io['sha_bytes'], expected_sha)
        self.assertAlmostEqual(io['sha_max_over_mean'], 1629562880*640000/expected_sha)
        self.assertEqual(totals['layouts']['grouped']['aj_messages'], 2*9744*10000)
        for tree, remote in (('low_first', 60), ('high_first', 15)):
            data = totals['material'][tree]['variable']
            self.assertEqual(data['combined']['stages'], 120000)
            self.assertEqual(data['J']['inter_bytes'], 192*remote*9744*10000)
            self.assertEqual(data['A']['inter_bytes'], 192*15*9744*10000)
        report['policies']['default']['saves'] = 5
        with self.assertRaises(ValueError):
            cumulative_load(report, checkpoint=True)

    def test_save_control_singletons_and_uneven_tree(self):
        from tools.model_two_level_mpi import save_control
        single = save_control(5, 1, 1, 2, 1)
        self.assertEqual(single['declarations'], 5)
        self.assertEqual(single['compatibility_write_saved'], 0)
        self.assertEqual(single['rotation_read_floor'], 0)
        self.assertEqual(single['callback_tree_stages'], 12)
        solo = save_control(4, 2, 2, 8, 1)
        self.assertEqual(solo['callback_leader_allreduces'], 0)
        self.assertEqual(solo['callback_tree_bytes'], 16*(2*3+6))
        self.assertEqual(solo['callback_tree_stages'], 20)
        uneven = save_control(11, 2, 3, 1, 2)
        self.assertEqual(uneven['declarations'], 4)
        self.assertEqual(uneven['group_vote_depth'], 2)
        self.assertEqual(uneven['failure_tree_depth'], 4)
        with self.assertRaises(ValueError):
            save_control(11, 2, 4, 1, 2)

    def test_scale_and_rotation(self):
        from tools.model_two_level_mpi import checkpoint_io
        cases = self._summary()
        budget = cases['electronic_budget']
        self.assertEqual([row['hot'] for row in budget], [1, 16, 32, 64, 100])
        for row in budget:
            self.assertLessEqual(row['electronic_files'], 9744+64)
            self.assertEqual(row['forecast_header_bytes'], (row['hot'] if row['hot'] <= 64 else 0)*64*8*56)
            self.assertLessEqual(row['peak_pack_bytes'], row['two_way_peak'])
        self.assertLess(budget[1]['peak_pack_bytes'], budget[1]['two_way_peak']//2)
        self.assertEqual(budget[-1]['added_files'], 0)
        self.assertEqual(budget[-1]['peak_pack_bytes'], budget[-1]['two_way_peak'])
        alternating = cases['alternating_field']
        self.assertEqual([v['width'] for v in alternating],
                         [64, 16, 256, 16, 16, 256, 16, 256, 16, 256])
        for row in alternating[4:8:2]:
            self.assertLess(row['max_rank_sha'], row['lagged_max_rank_sha'] // 10)
        self.assertEqual(alternating[-1]['width'], alternating[-1]['lagged_width'])
        replay = cases['adaptive_field']
        self.assertEqual([v['width'] for v in replay], [64, 64, 16, 16, 256, 256, 64])
        self.assertEqual([v['files'] for v in replay], [256, 256, 1024, 1024, 64, 64, 256])
        # Only the file digest shrinks with width. Producer and local
        # verification digests for this rank remain constant.
        self.assertEqual(replay[1]['max_rank_sha']-replay[2]['max_rank_sha'],
                         (64-16)*(3*(64 << 20)+2*56))
        self.assertEqual(replay[2]['peak'], replay[1]['peak'] + 768)
        self.assertEqual(replay[3]['peak'], replay[2]['peak'] + 768)
        self.assertEqual(replay[4]['peak'], replay[3]['peak'] - 960)
        control = cases['save_control']
        self.assertEqual(control['declarations'], 9745)
        self.assertLess(control['compatibility_bytes'], control['previous_compatibility_bytes']//50)
        self.assertEqual(control['callback_allgathers'], 0)
        self.assertEqual(control['callback_allreduces'], 2)
        self.assertEqual(control['callback_leader_allreduces'], 6)
        self.assertEqual(control['callback_group_reduces'], 6*9744)
        self.assertEqual(control['callback_group_bcasts'], 6*9744)
        self.assertEqual(control['previous_callback_tree_bytes'], 2*639999*8*8)
        self.assertEqual(control['callback_tree_bytes'], 16*(2*639999+6*623616))
        self.assertEqual(control['callback_tree_stages'], 320)
        self.assertEqual(control['rotation_read_floor'], 6*control['manifest_floor'])
        self.assertEqual(2*control['rotation_read_saved'], 3*control['compatibility_write_saved'])
        traffic = cases['publication']
        self.assertEqual(traffic['messages'], 240000)
        self.assertEqual(traffic['root_messages'], 939)
        self.assertEqual(traffic['stamps'], 12629)
        self.assertLess(traffic['tree_bytes'], traffic['flat_bytes'])
        self.assertLess(traffic['root_bytes'], traffic['tree_bytes'])
        row = cases['default']
        self.assertEqual(row['packs'], dict(electronic=9744, field=256, ranks=2500))
        staged = cases['staged']
        self.assertEqual(staged['temporary_creates'], 5005312)
        self.assertEqual(staged['peak'], 679016)
        self.assertEqual(row['temporary_creates'], 0)
        self.assertEqual(row['buffered_body_per_rank'], 8 << 20)
        self.assertEqual(row['sha_bytes'], staged['sha_bytes'])
        self.assertEqual(row['max_helper_sha'], 1024 << 20)
        self.assertEqual(row['max_rank_sha']-row['max_caller_sha'], 1024 << 20)
        small = checkpoint_io(world=4, fields=2, r=2, k=2, field=1024)
        self.assertEqual(small['max_caller_sha'], small['max_rank_sha'])
        self.assertEqual(staged['state_and_pack_io_all']-row['state_and_pack_io_all'],
                         8*staged['state_staging_read_bytes'])
        self.assertEqual(row['unbatched_reservations'], 5645312)
        self.assertEqual(row['reservations'], 1280000)
        self.assertEqual(row['contenders'], [64, 1, 1])
        self.assertEqual(row['slot_locks'], 656384)
        self.assertEqual(row['shared_cursor_locks'], 623616)
        self.assertEqual(row['interleaved_prefix_read_bytes'], (640000*257+FIELD*65)*28)
        self.assertEqual(row['prefix_read_bytes'], (640000*257+FIELD*65)*4)
        partial = checkpoint_io(world=259, fields=3, r=64)
        # Three field writers, one full JSON pack and three trailing JSON writers.
        self.assertEqual(partial['prefix_read_bytes'], 8*(6 + 256*257//2 + 6))
        self.assertEqual(checkpoint_io(electronic=9 << 20)['reservations'], 5645312)
        self.assertEqual((row['latest'], row['peak']), (12631, 41647))
        self.assertEqual(row['rotations']['member_checks'], 151563)
        self.assertEqual(row['capture_member_checks'], 4)
        self.assertEqual(row['capture_range_bytes_avoided'], 4*640000*96)
        self.assertEqual(row['reused_extent_stamps'], 4*(12631-2))
        self.assertEqual(cases['frequent']['peak'], row['peak'])
        self.assertEqual(cases['state_only']['peak'], row['peak']-FIELD-256)
        self.assertEqual(checkpoint_io(saves=1)['rotations']['unlinks'], 0)
        self.assertEqual([x['serial_reservations'][0] for x in cases['sweep']],
                         [32, 64, 256, 1024])
        self.assertGreater(cases['large_field']['max_rank_sha'], row['max_rank_sha'])

    def test_field_verification_tradeoff(self):
        from tools.model_two_level_mpi import checkpoint_io
        for mb in (8, 64):
            old = checkpoint_io(field=mb << 20, field_width=128)
            now = checkpoint_io(field=mb << 20)
            self.assertEqual(now['field_width'], 64)
            self.assertLess(now['max_rank_sha'], old['max_rank_sha'] * 0.51)
            body_saved = 128*(8 << 20) if mb == 8 else 0
            self.assertEqual(old['sha_bytes']-now['sha_bytes'], body_saved)
            self.assertEqual(old['verification_read_bytes']-now['verification_read_bytes'],
                             128*(mb << 20)+body_saved)
            self.assertEqual(now['peak'] - old['peak'], 256)
            self.assertLess(now['prefix_read_bytes'], old['prefix_read_bytes'])
        self.assertEqual(checkpoint_io(field_width=32)['max_rank_sha'], checkpoint_io()['max_rank_sha'])
        with self.assertRaises(ValueError):
            checkpoint_io(field_width=96)

    def test_adaptive_checkpoint_generations(self):
        from tools.model_two_level_mpi import checkpoint_io, electronic_replay
        from salmonpy._checkpoint_inventory import _RECORD
        for saves in (1, 2, 3, 4):
            for history in (False, True):
                baseline = checkpoint_io(saves=saves, record=history)
                large = checkpoint_io(saves=saves, record=history, electronic=3 << 20)
                for key in ('latest', 'peak', 'rotations'):
                    self.assertEqual(large[key], baseline[key])
                for key in ('forecast_header_reads_all', 'forecast_header_bytes_all', 'layout_pairs_all'):
                    self.assertEqual(large[key], 0)
                # Exactly 64 tied groups can all split once.
                small = checkpoint_io(world=64*64+256, fields=256, saves=saves,
                                      record=history, electronic=3 << 20)
                self.assertEqual(small['split_groups'], 64 if saves > 1 else 0)
                self.assertEqual(small['forecast_header_reads_all'], 64*(2*saves-1))
                self.assertEqual(small['forecast_header_bytes_all'], saves*64*64*8*_RECORD.size)
                self.assertEqual(small['layout_pairs_all'], 64*(saves-1))
        rows = electronic_replay()
        self.assertEqual([r['used_cut'] for r in rows], [None, 4, 4, 60])
        self.assertEqual([r['header_reads'] for r in rows], [16, 32, 32, 32])
        self.assertLess(rows[1]['peak_bytes'], rows[1]['equal_rank_bytes'])
        self.assertGreater(rows[2]['peak_bytes'], rows[2]['equal_rank_bytes'])
        self.assertEqual(rows[3]['peak_bytes'], rows[1]['peak_bytes'])

    def test_alternating_capacity_and_stop(self):
        from tools.model_two_level_mpi import electronic_replay
        rows = electronic_replay((False, True)*4 + (True, True))
        self.assertEqual([r['used_cut'] for r in rows], [None, 4, 60, 4, 4, 60, 4, 60, 4, 60])
        for r in rows[4:8]:
            self.assertEqual(r['peak_bytes'], r['best_bytes'])
            self.assertLess(r['peak_bytes'], r['lagged_bytes'])
        self.assertGreater(rows[8]['peak_bytes'], rows[8]['lagged_bytes'])
        self.assertEqual(rows[9]['peak_bytes'], rows[9]['best_bytes'])
        for r in electronic_replay((True,)*6):
            self.assertEqual(r['peak_bytes'], r['lagged_bytes'])

    @unittest.skipUnless(os.name == 'posix', 'scheduled retention requires POSIX locking')
    def test_scheduled_mock_trace(self):
        from salmonpy import _checkpoint_frames as frames
        copy = frames._copy_private
        for clone in (True, False):
            # Select the layout independently of the CI runner's filesystem.
            # Real payload copies still go through the production implementation.
            def select(source, destination, *, probe=False):
                return clone if probe else copy(source, destination)
            with self.subTest(clone=clone), patch.object(frames, '_copy_private', select):
                self._scheduled_trace(clone)

    def _scheduled_trace(self, clone):
        from salmonpy import _checkpoint_inventory as inv, _coupled_checkpoint as cp
        from salmonpy.examples import _field_history as history
        if __package__:
            from . import test_direct_response
        else:
            import test_direct_response
        from tools.model_two_level_mpi import checkpoint_io
        with patch.dict('sys.modules', {'test_direct_response': test_direct_response}):
            if __package__:
                from .test_checkpoint_save_hashes import SaveHashes
            else:
                from test_checkpoint_save_hashes import SaveHashes

        model = checkpoint_io(4, 2, 2, 2, saves=3)
        records = []
        reserve = inv.reserve_records
        verified = {}
        lengths = []

        def declare(path, index, count, rank, raw, *args):
            lengths.append(len(raw))
            records.append((path.parent.name, path.name, index))
            return inv.DeclaredRecord(path, index, count, rank, raw, *args)

        def observe(path, slots, owners, **options):
            verified.setdefault(path, []).append(path.stat().st_size)
            return check(path, slots, owners, **options)

        check = inv.check_records

        def trace(path, index, count, rank, sizes, *args, **kwargs):
            lengths.extend(sizes)
            records.append((path.parent.name, path.name, index))
            return reserve(path, index, count, rank, sizes, *args, **kwargs)

        with patch.object(cp, '_field_pack_enabled', return_value=True), \
                patch.object(cp, '_group_rank_records', return_value=True), \
                patch.object(cp, 'DeclaredRecord', declare), \
                patch.object(cp, 'reserve_records', trace), \
                patch.object(cp, 'check_records', observe), \
                patch.object(inv, 'check_records', observe), \
                patch.object(inv, 'reserve_records', trace), \
                patch.object(cp, '_pack_payload_stamp', wraps=cp._pack_payload_stamp) as packed_stamps, \
                patch.object(history, '_check_generation', wraps=history._check_generation) as checks, \
                patch.object(history, '_member_stamp', wraps=history._member_stamp) as stamps:
            SaveHashes().simulate(retention='ok', with_frames=True, group_file=True, direct=True)
        self.assertEqual(len(verified), sum(model['packs'].values())*3)
        self.assertEqual(sum(sizes[0] for sizes in verified.values()),
                         sum(lengths)+3*(6+inv.RANK_WIDTH)*inv._RECORD.size)
        self.assertEqual(sum(len(sizes)-1 for sizes in verified.values()), model['final_pass_files']*3)
        for path, sizes in verified.items():
            shared = path.suffix == '.group' or path.name.startswith('field-')
            self.assertEqual(sizes, [sizes[0]]*(2 if shared else 1), path)
        self.assertEqual(len(records), model['reservations']*3)
        self.assertEqual(len(set(records)), len(records))
        self.assertEqual(sorted(Counter(x[:2] for x in records).values()),
                         sorted(model['file_reservations']*3))
        self.assertEqual(sum(c.kwargs.get('verify_manifest', True) for c in checks.call_args_list),
                         model['rotations']['manifest_reads'])
        self.assertEqual(packed_stamps.call_count, model['reused_extent_stamps'])
        # For these three saves, each sealed writer retains its first part
        # through both rotations (two link checks and one post-unlink check).
        # The extra tail gets two checks as current in each rotation and two
        # more as the previous generation in the second rotation.
        extra = 0 if clone else model['frame_writers'] * (2*3 + 2*2 + 2)
        self.assertEqual(stamps.call_count, model['capture_member_checks']
                         + model['rotations']['member_checks'] + extra)


class VerificationCapacity(unittest.TestCase):
    def test_exact_budget(self):
        from itertools import product
        from tools.model_two_level_mpi import verification_plan, verification_cuts

        def possibilities(row):
            for flags in product((False, True), repeat=len(row)-1):
                cuts = [0, *(i for i, flag in enumerate(flags, 1) if flag), len(row)]
                yield max(sum(row[a:b]) for a, b in zip(cuts, cuts[1:])), len(cuts)-2

        patterns = {(8, 2, 3, 4): 2, (3, 7, 5): 1}
        for budget in range(10):
            optimum = min((max(x, y), 2*i+j) for (x, i), (y, j) in
                          product(*(possibilities(row) for row in patterns)) if 2*i+j <= budget)
            plan = verification_plan(patterns, budget)
            peak = max(sum(row[a:b]) for row, ends in plan.items()
                       for a, b in zip((0, *ends), ends))
            self.assertEqual((peak, sum((len(plan[row])-1)*n for row, n in patterns.items())), optimum)
        for row in ((), (0,), (1, -1), (11,)):
            with self.assertRaises(ValueError):
                verification_cuts(row, 10)

    def test_capacity_sweep(self):
        from tools.model_two_level_mpi import verification_summary
        cases = verification_summary()
        for rows in cases.values():
            self.assertEqual(len({x['read_bytes'] for x in rows}), 1)
            for x in rows:
                self.assertLessEqual(x['extra'], x['budget'])
                self.assertLessEqual(x['robust_extra'], x['budget'])
                self.assertLessEqual(x['peak_read'], x['robust_peak'])
                self.assertLessEqual(x['robust_peak'], max(x['peak_read'], x['reversed_peak']))
                self.assertLessEqual(x['peak_read'], x['equal_rank_peak'])
                self.assertEqual(x['peak_inodes'], 41263+2*x['extra'])
                self.assertEqual(x['latest'], 12439+x['extra'])
            self.assertEqual([x['peak_read'] for x in rows], sorted(
                (x['peak_read'] for x in rows), reverse=True))
        self.assertEqual(cases['uniform'][2]['files_per_parent'], [1, 2])
        self.assertEqual(cases['uniform'][4]['files_per_parent'], [1, 4])
        self.assertEqual(cases['indivisible'][-1]['extra'], 1)
        self.assertTrue(any(x['reversed_peak'] > x['peak_read'] for x in cases['skew']))

    @unittest.skipUnless(os.name == 'posix', 'shared pack reservation requires fcntl')
    def test_variable_capacity_mock_packs(self):
        import hashlib
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from salmonpy import _coupled_checkpoint as cp
        from salmonpy._checkpoint_inventory import _RECORD
        from tools.model_two_level_mpi import verification_plan

        ranks = (7, 2, 5, 1, 6, 4, 0, 3)
        sizes = (3000, 800, 800, 400, 300, 200, 100, 50)
        points = (7, 3)
        response = NS(states={p: NS(native=True) for p in points})
        for field in (False, True):
            weights = tuple(n + _RECORD.size*(1 if field else 2) for n in sizes)
            baseline = None
            for budget in (0, 2):
                ends = verification_plan({weights: 1}, budget)[weights]
                domain = Domain(len(ranks))
                with TemporaryDirectory() as tmp, ThreadPoolExecutor(len(ranks)) as pool:
                    root = Path(tmp)

                    def worker(i):
                        comm = domain.endpoint(i)
                        rank = ranks[i]
                        a, b = next((a, b) for a, b in zip((0, *ends), ends) if a <= i < b)
                        members = ranks[a:b]
                        raw = bytes([rank])*sizes[i]
                        if field:
                            pack = cp._FieldPack(root, members, i-a, False)
                            declaration = pack.declare('field', rank, raw)
                        else:
                            pack = cp._ElectronicGroup(root, response, members)
                            pack.write_member(7, rank, raw[:17])
                            pack.write_member(3, rank, raw[17:])
                        # Same two completion votes for both budgets.
                        comm.allgather(None)
                        if field:
                            declaration.write()
                        comm.allgather(None)
                        if i == a:
                            self.assertEqual(pack.checksum(), hashlib.sha256(pack.path.read_bytes()).hexdigest())
                            self.assertEqual(pack.path.stat().st_size, sum(weights[a:b]))

                    list(pool.map(worker, range(len(ranks))))
                    paths = list(root.iterdir())
                    self.assertEqual(len(paths), len(ends))
                    self.assertEqual(sum(p.stat().st_size for p in paths), sum(weights))
                    if baseline is None:
                        baseline = domain.trace
                    self.assertEqual(domain.trace, baseline)
                    if budget:
                        self.assertLess(max(p.stat().st_size for p in paths), sum(weights))
