"""Exercise the two-level response exchange with synchronous MPI doubles only."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from salmonpy.material_response import ResponseSession


if __package__:
    from .test_direct_response import Domain
else:
    from test_direct_response import Domain


def initial_endpoint(domain, rank):
    from queue import Queue
    comm = domain.endpoint(rank)
    def exchange(buf, dest, sendtag, recvbuf, source, recvtag):
        domain.trace.append((rank, dest, sendtag, buf.nbytes))
        link = domain.links.setdefault((rank, dest, sendtag), Queue())
        link.put(buf.copy())
        data = domain.links.setdefault((source, rank, recvtag), Queue()).get(timeout=4)
        assert data.shape == recvbuf.shape and data.dtype == recvbuf.dtype
        recvbuf[:] = data
    comm.Sendrecv = exchange
    return comm


class Transport(unittest.TestCase):
    def test_cyclic_initial_exchange(self):
        from salmonpy.material_response import _exchange_initial_currents
        for size in (1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16):
            for empty in {0, size // 2, size - 1}:
                domain = Domain(size)
                blocks = [bytes([i + 1]) * (0 if i == empty else 1 + i * 25) for i in range(size)]
                def worker(rank):
                    comm = initial_endpoint(domain, rank)
                    comm.allgather = lambda v: self.fail('unexpected leader allgather')
                    return _exchange_initial_currents(comm, bytearray(blocks[rank]))
                with ThreadPoolExecutor(size) as pool:
                    result = list(pool.map(worker, range(size)))
                self.assertEqual(result, [b''.join(blocks)] * size)
                self.assertEqual(len(domain.trace), 2 * size * (size - 1).bit_length())
                transferred = sum(n for _, _, tag, n in domain.trace if tag == 27130)
                self.assertEqual(transferred, (size - 1) * sum(map(len, blocks)))

    def test_uniform_initial_currents_skip_payload(self):
        from salmonpy.material_response import _unpack_initial_currents
        groups = (NS(point_ids=(10, 30)), NS(point_ids=()), NS(point_ids=(20,)))
        for value, kind in ((None, 0), ([0., 0., 0.], 1)):
            domain = Domain(3)
            def worker(rank):
                comm = domain.endpoint(rank)
                session = object.__new__(ResponseSession)
                group = groups[rank]
                session.context = NS(group=group, is_leader=True, leaders=comm,
                                     solver_comm=Domain(1).endpoint(0))
                session.states = {p: NS(current=value) for p in group.point_ids}
                session.bindings = {p: NS(backend=NS(reduction='leader')) for p in group.point_ids}
                return session._initial_current_records()
            with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max'))}), ThreadPoolExecutor(3) as pool:
                self.assertEqual(list(pool.map(worker, range(3))), [kind] * 3)
            self.assertEqual(domain.trace, ['collective'] * 3)
            decoded = _unpack_initial_currents(groups, kind)
            self.assertEqual(decoded, dict.fromkeys((10, 20, 30), value))
            if kind:
                self.assertIsNot(decoded[10], decoded[20])

    def test_missing_and_zero_groups_must_exchange(self):
        from salmonpy.material_response import _unpack_initial_currents
        groups = (NS(point_ids=()), NS(point_ids=(30,)), NS(point_ids=(10, 20)))
        domain = Domain(3)

        def worker(rank):
            session = object.__new__(ResponseSession)
            group = groups[rank]
            session.context = NS(group=group, is_leader=True, leaders=initial_endpoint(domain, rank),
                                 solver_comm=Domain(1).endpoint(0))
            value = None if rank == 1 else [0., 0., 0.]
            session.states = {p: NS(current=value) for p in group.point_ids}
            session.bindings = {p: NS(backend=NS(reduction='leader')) for p in group.point_ids}
            return session._initial_current_records()

        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max'))}), ThreadPoolExecutor(3) as pool:
            payloads = list(pool.map(worker, range(3)))
        self.assertEqual(payloads, [bytes([0, 1, 1])] * 3)
        self.assertEqual(_unpack_initial_currents(groups, payloads[0]),
                         {30: None, 10: [0., 0., 0.], 20: [0., 0., 0.]})

    def test_initial_failure_precedes_exchange(self):
        leaders = Domain(3)
        def worker(rank):
            session = object.__new__(ResponseSession)
            session.context = NS(group=NS(point_ids=(rank,)), is_leader=True,
                                 leaders=leaders.endpoint(rank), solver_comm=Domain(1).endpoint(0))
            session.states = {rank: NS(current=[rank, 0., np.nan if rank == 2 else 1.])}
            session.bindings = {rank: NS(backend=NS(reduction='leader'))}
            with self.assertRaisesRegex(ValueError, 'finite 3-vector'):
                session._initial_current_records()
        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max'))}), ThreadPoolExecutor(3) as pool:
            list(pool.map(worker, range(3)))
        self.assertEqual(leaders.trace, ['collective'] * 6)

    def test_initial_current_blocks(self):
        for mode in ('checked', 'performance'):
            with self.subTest(mode=mode):
                self._initial_current_blocks(mode)

    def _initial_current_blocks(self, mode):
        from salmonpy.material_response import _unpack_initial_currents
        points = tuple(range(2000, 3027))
        group = NS(point_ids=points)
        for fault in (None, 'availability', 'finite 3-vector', 'nonfinite reduced'):
            domain = Domain(3)

            def worker(rank):
                comm = domain.endpoint(rank)
                gather = comm.allgather
                calls = []

                def reduce(data, result, op):
                    self.assertEqual(op, 'sum')
                    calls.append(data.shape)
                    result[:] = sum(gather(data))
                    if fault == 'nonfinite reduced' and len(calls) == 4:
                        result[-1, 1] = np.inf

                directed = []
                def to_leader(data, result, op, root):
                    self.assertEqual(root, 0)
                    self.assertEqual(result is None, rank != 0)
                    directed.append(data.shape)
                    reduce(data, result if rank == 0 else np.empty_like(data), op)

                comm.Reduce = to_leader
                comm.Allreduce = reduce
                comm.allgather = lambda value: gather(value) if fault == 'finite 3-vector' else self.fail()
                comm.bcast = lambda value, root: gather(value)[root]
                session = object.__new__(ResponseSession)
                session._execution_mode = mode
                session.context = NS(group=group, is_leader=rank == 0, solver_comm=comm,
                                     leaders=initial_endpoint(Domain(1), 0) if not rank else None)
                session.states = {p: NS(current=[rank, p, 0.]) for p in points}
                session.states[3024] = NS()
                session.states[3025] = NS(initial_current=[-0., rank, 5.])
                session.bindings = {p: NS(backend=NS(reduction='leader' if p == 3025 else 'sum'))
                                    for p in points}
                if rank == 1 and fault == 'availability':
                    session.states[3026] = NS()
                if rank == 2 and fault == 'finite 3-vector':
                    session.states[3026] = NS(current=[1., np.nan, 0.])
                if fault:
                    with self.assertRaisesRegex(ValueError, 'point=3026 .*' + fault):
                        session._initial_current_records()
                else:
                    data = _unpack_initial_currents([group], session._initial_current_records())
                    self.assertEqual(data[2000], [3., 6000., 0.])
                    self.assertIsNone(data[3024])
                    self.assertTrue(np.signbit(data[3025][0]))
                    self.assertEqual(data[3025][1], 0.)
                    self.assertEqual(data[3026], [3., 9078., 0.])
                expected = [(1025,), (1024, 3), (4,)]
                if fault in (None, 'nonfinite reduced'):
                    expected.append((1, 3))
                self.assertEqual(calls, expected)
                self.assertEqual(directed, [(1, 3)] if mode == 'performance' and len(expected) == 4 else [])

            with self.subTest(fault=fault), patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max', SUM='sum'))}), \
                    ThreadPoolExecutor(3) as pool:
                list(pool.map(worker, range(3)))

    def test_initial_dictionary_is_local_and_lazy(self):
        import json
        from salmonpy.distributed import ParallelPlan, SolverGroup
        from salmonpy.material_response import MaterialBinding
        plan = ParallelPlan((SolverGroup('a', (2, 0), (10, 90)),
                             SolverGroup('field', (1,), role='field'),
                             SolverGroup('b', (3,), (20, 40, 80))))
        leaders = Domain(3)
        solvers = [Domain(len(g.ranks)) for g in plan.groups]

        def worker(rank):
            gid = next(i for i, g in enumerate(plan.groups) if rank in g.ranks)
            group = plan.groups[gid]
            k = group.ranks.index(rank)
            comm = solvers[gid].endpoint(k)
            def reduce(data, result, op):
                self.assertEqual(op, 'sum')
                result[:] = sum(comm.allgather(data))
            comm.Allreduce = reduce
            context = NS(plan=plan, group=group, solver_comm=comm, is_leader=k == 0,
                         leaders=initial_endpoint(leaders, gid) if not k else None, _dependents=0)
            def create(initial, point, dt, ctx):
                values = {10: [rank, 2., 3.], 90: None, 20: [0., 0., 0.],
                          40: [-0., 0., 0.], 80: [1.e-300, -2., 3.]}
                return NS(current=values[point], close=lambda: None)
            binding = MaterialBinding('test', NS(identity='init', prepare=lambda c: None),
                                      NS(identity='model', execution='collective', reduction='sum',
                                         create_state=create))
            session = ResponseSession(context, dict.fromkeys(plan.point_ids, binding), dt=.01)
            session.close()
            return session

        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max', SUM='sum'))}):
            with ThreadPoolExecutor(4) as pool:
                sessions = list(pool.map(worker, range(4)))
        for session in sessions:
            self.assertNotIn('initial_current', vars(session))
            self.assertEqual(len(session._initial_payload), 77)
        # No peers participate when a single rank reads after close.
        initial = sessions[0].initial_current
        self.assertIsInstance(initial, dict)
        self.assertEqual(list(initial), [10, 90, 20, 40, 80])
        self.assertEqual(initial, {10: [2., 4., 6.], 90: None, 20: [0., 0., 0.],
                                   40: [-0., 0., 0.], 80: [1.e-300, -2., 3.]})
        self.assertTrue(np.signbit(initial[40][0]))
        self.assertIsNone(sessions[0]._initial_payload)
        self.assertIs(initial, sessions[0].initial_current)
        self.assertIsNone(json.loads(json.dumps(initial))['90'])
        initial[10][0] = 99.
        self.assertEqual(sessions[1].initial_current[10][0], 2.)
        self.assertNotIn('initial_current', vars(sessions[2]))

    def test_interleaved_owner_metadata(self):
        from salmonpy.distributed import ParallelPlan, SolverGroup
        from salmonpy.material_response import MaterialBinding, _point_owners
        large = 2**65
        plan = ParallelPlan((SolverGroup('a', (0,), (large, 1, 5)),
                             SolverGroup('field', (1,), role='field'),
                             SolverGroup('b', (2,), (3, large + 1, 4))))
        points = plan.point_ids
        mapping = {p: f'p{p}' for p in points}
        record = dict(schema='salmonpy.point-run/1', run_id='test',
                      points=[dict(point_id=mapping[p], material_id='same', definition_digest='a'*64)
                              for p in points])
        leaders = Domain(3)

        def worker(rank):
            group = plan.groups[rank]
            context = NS(plan=plan, group=group, solver_comm=Domain(1).endpoint(0),
                         is_leader=True, leaders=initial_endpoint(leaders, rank), _dependents=0)
            seen = []
            binding = MaterialBinding('same', NS(identity='init', prepare=lambda ctx: seen.append(ctx.point_records)),
                                      NS(identity='model', execution='collective', reduction='leader',
                                         create_state=lambda *args: NS(close=lambda: None)))
            session = ResponseSession(context, dict.fromkeys(points, binding), dt=.01,
                                      point_record=record, point_map=mapping)
            session.close()
            self.assertEqual(session._local_rows.tolist(), [points.index(p) for p in group.point_ids])
            owners = session._point_metadata['mpi_point_map']
            self.assertEqual([row['group_name'] for row in owners], list('abbaab'))
            if rank == 1:
                self.assertEqual(session._route_groups, [0, 2, 2, 0, 0, 2])
                self.assertFalse(seen)
            else:
                self.assertEqual(list(seen[0]), list(group.point_ids))
                for p in group.point_ids:
                    self.assertEqual(seen[0][p]['point_id'], mapping[p])

        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max'))}), ThreadPoolExecutor(3) as pool:
            list(pool.map(worker, range(3)))
        for bad in (points[:-1], points + (large + 2,)):
            with self.assertRaisesRegex(ValueError, 'exactly one owner'):
                _point_owners(plan, bad)
        duplicate = ParallelPlan(plan.groups + (SolverGroup('extra', (3,), (3,)),))
        with self.assertRaisesRegex(ValueError, 'exactly one owner'):
            _point_owners(duplicate, duplicate.point_ids)

    def test_invalid_initial_payload(self):
        from salmonpy.material_response import _unpack_initial_currents
        for packed in (2, b'', bytes([3]), bytes([2]) + bytes(23), bytes(2)):
            with self.assertRaisesRegex(ValueError, 'initial current'):
                _unpack_initial_currents([NS(point_ids=(1,))], packed)

    def test_group_initial_currents_agree_with_field(self):
        from salmonpy.coupled import FieldSubcycledStepper, _initial_current_digest
        points = (10, 20, 30, 40, 50)
        dense = np.arange(15.).reshape(5, 3)
        assignments = ([1, 4], None, [0, 2, 3], [1, 4])
        for mismatch in (False, True):
            domain = Domain(4)
            def worker(rank):
                comm = domain.endpoint(rank)
                rows = assignments[rank]
                if rows is None:
                    digest = _initial_current_digest(dense)
                else:
                    source = dict(zip(points, dense.copy()))
                    if mismatch and rank == 3:
                        source[30][2] += 1
                    local, digest = FieldSubcycledStepper._material_initial_current(
                        points, source, np.asarray(rows))
                    np.testing.assert_array_equal(local, dense[rows])
                    self.assertEqual(local.nbytes, len(rows) * 24)
                reference = comm.bcast(digest if rank == 1 else None, root=1)
                return any(comm.allgather(reference != digest))
            with ThreadPoolExecutor(4) as pool:
                self.assertEqual(list(pool.map(worker, range(4))), [mismatch] * 4)

    def test_material_history_layout_conversion(self):
        from salmonpy._direct_response import checkpoint_response_A, local_material_rows
        points = (10, 30, 40, 90, 100)
        context = NS(plan=NS(point_ids=points))
        rows = np.array([1, 4])
        local = np.array([[-0., 2., 3.], [4., 5., 6.]])
        session = NS(context=context, _local_rows=rows, _A=local)
        dense = checkpoint_response_A(session)
        np.testing.assert_array_equal(dense[[0, 2, 3]], np.zeros((3, 3)))
        self.assertEqual(dense[rows].tobytes(), local.tobytes())
        dense[0] = 99
        selected = local_material_rows(session, dense)
        self.assertEqual(selected.tobytes(), local.tobytes())
        self.assertFalse(np.shares_memory(dense, selected))
        self.assertFalse(np.shares_memory(dense, local))
        with self.assertRaisesRegex(ValueError, 'differs from plan'):
            local_material_rows(session, dense[:-1])
        session._A = dense
        with self.assertRaisesRegex(ValueError, 'differs from group'):
            checkpoint_response_A(session)
        for field in (dense, dense[:0], dense[rows]):
            session = NS(_local_rows=np.array([], dtype=np.intp), _A=field)
            self.assertIs(checkpoint_response_A(session), field)
            self.assertIs(local_material_rows(session, field), field)

    def test_collective_order_only_on_field_leader(self):
        from salmonpy.distributed import ParallelPlan, SolverGroup
        from salmonpy.material_response import MaterialBinding

        for first, second in (((10, 20), (30, 40, 50)), ((20, 50), (10, 30, 40))):
            plan = ParallelPlan((SolverGroup('a', (0,), first),
                                 SolverGroup('field', (1,), role='field'),
                                 SolverGroup('b', (2,), second)))
            leaders = Domain(3)
            binding = MaterialBinding('test', NS(identity='init', prepare=lambda c: None),
                                      NS(identity='model', execution='collective', reduction='leader',
                                         create_state=lambda *args: NS(close=lambda: None)))

            def run(rank):
                comm = leaders.endpoint(rank)
                def scatter(outgoing, received, root):
                    chunks = None
                    if outgoing is not None:
                        data, sizes, _ = outgoing
                        chunks = np.split(data.ravel(), np.cumsum(sizes)[:-1])
                    received.ravel()[:] = comm.scatter(chunks, root)

                def gather(sent, received, root):
                    chunks = comm.gather(sent, root)
                    if received is not None:
                        received[0][:] = np.concatenate(chunks)

                comm.Scatterv, comm.Gatherv = scatter, gather
                group = plan.groups[rank]
                context = NS(plan=plan, group=group, solver_comm=Domain(1).endpoint(0),
                             is_leader=True, leaders=comm, field_group=1, closed=False, _dependents=0)
                session = ResponseSession(context, dict.fromkeys(plan.point_ids, binding), dt=.01)
                self.assertIsNone(session._transport_rows)
                self.assertEqual(session._transport_counts, [6, 0, 9] if rank == 1 else None)
                context._error_comm = comm
                context.inject = True
                with self.assertRaisesRegex(ValueError, 'input buffers: MemoryError'):
                    session._step(None, transport_status=True)
                self.assertIsNone(getattr(session, '_input_buffers', None))
                context.inject = False
                with self.assertRaisesRegex(ValueError, 'use step_fields'):
                    session._step(None, field_packets=True, transport_status=True)
                self.assertTrue(hasattr(session._input_buffers, 'received'))
                with self.assertRaisesRegex(ValueError, 'finite A array'):
                    session._step(None, transport_status=True)
                self.assertEqual(session.step_index, 0)
                self.assertIsNone(session._transport_rows)
                self.assertFalse(hasattr(session, '_return_rows'))
                ids = list(group.point_ids)
                expected_rows = len(plan.point_ids) if rank == 1 else len(ids)
                self.assertEqual(session._A.nbytes, expected_rows * 3 * 8)
                def update(local, *args, **kwargs):
                    np.testing.assert_array_equal(local, drive[session._local_rows])
                    return local + np.asarray(ids).reshape(-1, 1), None, None
                session._material_update = update
                drive = np.arange(15.).reshape(5, 3)
                workspace = session._input_buffers
                # A single wrong endpoint must still use the same error downlink.
                with self.assertRaisesRegex(ValueError, 'use step_fields'):
                    session._step(drive if rank == 1 else None, field_packets=rank == 2,
                                  transport_status=True)
                self.assertFalse(session.failed)
                self.assertEqual(session.step_index, 0)
                if rank == 1:
                    with patch.object(workspace, 'pack', side_effect=MemoryError('A packing')):
                        with self.assertRaisesRegex(ValueError, 'A packing'):
                            session._step(drive, transport_status=True)
                else:
                    with self.assertRaisesRegex(ValueError, 'A packing'):
                        session._step(None, transport_status=True)
                self.assertEqual(session.step_index, 0)
                for status in (False, True):
                    prepare = MemoryError('current allocation') if rank == 1 else session._prepare_current_buffers
                    with patch.object(session, '_prepare_current_buffers', side_effect=prepare):
                        with self.assertRaisesRegex(ValueError, 'current allocation'):
                            session._step(drive if rank == 1 else None, transport_status=status)
                    self.assertEqual(session.step_index, 0)
                for turn, status in enumerate((False, False, True, True)):
                    drive = np.arange(15.).reshape(5, 3) + turn
                    result = session._step(drive if rank == 1 else None, transport_status=status)
                    if rank == 1:
                        np.testing.assert_array_equal(result, drive + np.asarray(plan.point_ids)[:, None])
                        if first[0] == 10:
                            self.assertIsNone(session._transport_rows)
                        else:
                            np.testing.assert_array_equal(session._transport_rows, [1, 4, 0, 2, 3])
                    else:
                        np.testing.assert_array_equal(session._A, drive[session._local_rows])
                        self.assertFalse(np.shares_memory(session._A, drive))
                        self.assertIsNone(session._transport_rows)
                        self.assertIsNone(session._transport_counts)
                    if turn % 2 == 0:
                        scratch = session._current_buffers
                        previous = result
                    else:
                        self.assertIs(session._current_buffers, scratch)
                        if rank == 1:
                            self.assertFalse(np.shares_memory(previous, result))
                            np.testing.assert_array_equal(previous, result - 1)
                    if not status:
                        cached = session._transport_rows
                    else:
                        self.assertIs(cached, session._transport_rows)
                self.assertIs(session._input_buffers, workspace)
                # Standalone updates gather provisional rows, then vote before J delivery.
                pending = session._prepare_current_buffers(False, mpi)
                pending[0].currents.fill(0)
                with patch.object(session, '_agree', wraps=session._agree) as vote:
                    with self.assertRaisesRegex(ValueError, 'material failure'):
                        session._collect_current(pending, pending[0].currents,
                                                 'material failure' if rank == 2 else None, 2, False)
                    vote.assert_called_once()
                scratch, _ = session._prepare_current_buffers(True, mpi)
                if rank == 1:
                    def fail(*args):
                        raise MemoryError('row reorder')
                    scratch.unpack = fail
                with self.assertRaisesRegex(ValueError, 'row reorder'):
                    session._step(drive if rank == 1 else None, transport_status=True)
                self.assertTrue(session.failed)
                self.assertEqual(session.step_index, 4)
                session.close()

            from salmonpy.material_response import _InputBuffers
            def allocate(context, *args):
                if context.inject and context.leaders.rank == (1 if first[0] == 10 else 2):
                    raise MemoryError('A buffer')
                return _InputBuffers(context, *args)

            mpi = NS(DOUBLE=object(), MAX='max')
            with patch.dict('sys.modules', {'mpi4py': NS(MPI=mpi)}), patch(
                    'salmonpy.material_response._InputBuffers', allocate):
                with ThreadPoolExecutor(3) as pool:
                    list(pool.map(run, range(3)))

    def test_current_scatter_empty_owner_and_packing_failure(self):
        from salmonpy.distributed import SolverGroup

        routes = tuple(np.array(ids, dtype=np.intp) for ids in ([1], [], [0]))
        group = SolverGroup('field', (0, 1, 2), role='field')
        for status in (False, True):
            domain = Domain(3)

            def run(rank):
                comm = domain.endpoint(rank)

                def scatter(send, recv, root):
                    parts = None if send is None else np.split(send[0].copy(), np.cumsum(send[1])[:-1])
                    recv[:] = comm.scatter(parts, root)

                def gather(send, recv, root):
                    recv[0][:] = [0, 0, 4, 5, 6, 1, 2, 3] if status else [4, 5, 6, 1, 2, 3]

                def agree(error):
                    for message in comm.allgather(error):
                        if message:
                            raise ValueError(message)

                comm.Scatterv = scatter
                session = object.__new__(ResponseSession)
                session.context = NS(group=group, is_leader=rank == 0, solver_comm=comm,
                                     field_group=0, plan=NS(point_ids=(10, 20)), _error_comm=comm,
                                     leaders=NS(Gatherv=gather, bcast=lambda v, root: v))
                session._agree = agree
                session._field_local_rows = routes[rank]
                if rank == 0:
                    session._field_current_rows_by_rank = routes
                    session._transport_counts = [0, 6]
                    session._transport_rows = np.array([1, 0])
                mpi = NS(DOUBLE=object())
                buffers = session._prepare_current_buffers(status, mpi)
                result = session._collect_current(buffers, np.empty((0, 3)), None, None, False)
                expected = np.arange(1., 7.).reshape(2, 3)
                if rank == 1:
                    expected.fill(0)
                elif rank == 2:
                    expected[1] = 0
                np.testing.assert_array_equal(result, expected)
                if rank == 0:
                    def fail(*args):
                        raise MemoryError('owner packing')
                    unpack = buffers[0].unpack
                    buffers[0].unpack = fail
                buffers = session._prepare_current_buffers(status, mpi)
                with self.assertRaisesRegex(ValueError, 'owner packing'):
                    session._collect_current(buffers, np.empty((0, 3)), None, None, False)
                np.testing.assert_array_equal(result, expected)
                # Protected rollback restores the session but retains its scratch.
                if rank == 0:
                    buffers[0].unpack = unpack
                retry = session._prepare_current_buffers(status, mpi)
                self.assertIs(retry[0], buffers[0])
                recovered = session._collect_current(retry, np.empty((0, 3)), None, None, False)
                np.testing.assert_array_equal(recovered, expected)

            with ThreadPoolExecutor(3) as pool:
                list(pool.map(run, range(3)))

    def run_exchange(self, size, root, *, packets=False, faults=()):
        # A rendezvous per edge prevents the test from relying on buffered sends.
        slots = [None] * size
        links = [Barrier(2, timeout=5) for _ in slots]
        ready = Barrier(size, timeout=5)
        fanout = []
        errors = []
        counts = [0 if i == root else 3 * (1 + i % 3) for i in range(size)]
        values = np.arange(sum(counts), dtype=np.float64)
        if values.size:
            values[0] = -0.0
        payloads = [{i: i + 1} if i != root else {} for i in range(size)]
        inputs = payloads if packets else values
        if root in faults:
            inputs = None

        class Leaders:
            def __init__(self, rank):
                self.size, self.rank = size, rank

            def Send(self, buf, dest, tag):
                assert buf.dtype == np.int64 and buf.size == 1
                assert slots[self.rank] is None
                slots[self.rank] = (dest, tag, buf.copy())
                links[self.rank].wait()

            def Recv(self, buf, source, tag):
                links[source].wait()
                dest, actual_tag, word = slots[source]
                assert (dest, actual_tag) == (self.rank, tag)
                buf[:] = word

            def scatter(self, outgoing, root):
                if self.rank == root:
                    # Snapshot object messages before root can reuse its send slots.
                    fanout.extend(map(tuple, outgoing) if packets else outgoing)
                else:
                    assert outgoing is None
                ready.wait()
                return fanout[self.rank]

            def Scatterv(self, outgoing, received, root):
                chunks = None
                if self.rank == root:
                    data, sizes, _ = outgoing
                    assert sizes == [n + 1 for n in counts]
                    assert len(data) == sum(counts) + size
                    chunks = np.split(data, np.cumsum(sizes)[:-1])
                else:
                    assert outgoing is None
                received[:] = self.scatter(chunks, root)

        def run(rank):
            session = object.__new__(ResponseSession)
            session._transport_counts = counts if rank == root else None
            group = NS(ranks=(rank,), point_ids=tuple(range(counts[rank] // 3)), role='field' if rank == root else 'material')
            session.context = NS(leaders=Leaders(rank), field_group=root, group=group,
                                 plan=NS(groups=range(size)),
                                 solver_comm=NS(size=1), is_leader=True)
            def fail(origin, message):
                errors.append((rank, origin, message))
                raise ValueError("stop before callback")
            session._transport_failure = fail
            session._agree = lambda error: self.assertIsNone(error)
            session._prepare_input_buffers(packets, NS(DOUBLE=object()))
            if rank == root and not packets and inputs is not None:
                session._input_buffers.pack(inputs)
            try:
                return session._input_with_status(inputs if rank == root else None,
                        "invalid" if rank in faults else None, field_packets=packets)
            except ValueError as exc:
                self.assertEqual(str(exc), "stop before callback")
                return None

        with patch.dict("sys.modules", {"mpi4py": NS(MPI=NS(DOUBLE=object()))}):
            with ThreadPoolExecutor(max_workers=size) as pool:
                outputs = list(pool.map(run, range(size)))
        self.assertEqual(sum(s is not None for s in slots), size - 1)
        self.assertIsNone(slots[root])
        if faults:
            self.assertEqual(sorted(errors), [(i, min(faults), "invalid" if i in faults else None)
                                              for i in range(size)])
            self.assertEqual(outputs, [None] * size)
        elif packets:
            self.assertEqual(outputs, payloads)
        else:
            self.assertEqual([a.size for a in outputs], counts)
            self.assertEqual(b"".join(a.tobytes() for a in outputs), values.tobytes())

    def test_numeric_owner_rows(self):
        for size, root in ((1, 0), (2, 1), (5, 2), (8, 0), (13, 12)):
            with self.subTest(size=size):
                self.run_exchange(size, root)

    def test_packets(self):
        self.run_exchange(7, 3, packets=True)

    def test_lowest_reporter_or_field_failure(self):
        for packets in (False, True):
            for faults in ((6,), (0, 5, 6), (3,)):
                with self.subTest(packets=packets, faults=faults):
                    self.run_exchange(7, 3, packets=packets, faults=faults)
