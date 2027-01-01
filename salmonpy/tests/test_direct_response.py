"""Rendezvous-only MPI doubles. No native field or material execution."""
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Barrier, Event, Lock
from time import sleep, monotonic
from types import SimpleNamespace as NS
import unittest
import weakref
from unittest.mock import patch

import numpy as np

from salmonpy.coupled import _select_response_admission, CoupledStepper, NativeEHField, FieldSubcycledStepper
from salmonpy.distributed import ParallelPlan, SolverGroup
from salmonpy.material_response import ResponseSession, _Measurements


class Domain:
    def __init__(self, size, *, notify_sparse=False):
        self.size = size
        self.wake = [Event() for _ in range(size)] if notify_sparse else None
        self.sync = Barrier(size, timeout=4)
        self.values = [None] * size
        self.links = {}
        self.mail = {}
        self.arrivals = {}
        self.completed_barriers = {}
        self.lock = Lock()
        self.shapes = []
        self.trace = []

    def endpoint(self, rank):
        domain = self

        class Comm:
            def allgather(self, value):
                domain.trace.append('collective')
                domain.values[rank] = value
                domain.sync.wait()
                result = domain.values.copy()
                domain.sync.wait()
                return result

            generation = 0

            def issend(self, value, dest, tag):
                ack = Event()
                if tag in (27141, 27147):  # History packets have a specific source.
                    key = rank, dest, tag
                    domain.trace.append(key)
                    domain.links.setdefault(key, Queue()).put((value, ack))
                    def wait():
                        if not ack.wait(timeout=4):
                            raise AssertionError(f'unmatched history send {key}')
                    return NS(Test=ack.is_set, Wait=wait)
                domain.trace.append((rank, dest, tag, len(value[1])))
                domain.mail.setdefault((dest, tag), Queue()).put((value, ack))
                if domain.wake:
                    domain.wake[dest].set()
                return NS(Test=ack.is_set)

            def iprobe(self, *, tag):
                if not domain.wake:
                    sleep(0)
                    return not domain.mail.setdefault((rank, tag), Queue()).empty()
                # Avoid spinning dozens of pending senders on small CI runners.
                # A send, its acknowledgement or the last arrival wakes a peer.
                key = rank, tag
                if key not in domain.mail:
                    domain.mail.setdefault(key, Queue())
                inbox = domain.mail[key]
                if inbox.empty():
                    domain.wake[rank].wait(timeout=0.001)
                    domain.wake[rank].clear()
                return not inbox.empty()

            def Ibarrier(self):
                generation = self.generation
                self.generation += 1
                with domain.lock:
                    arrivals = domain.arrivals.setdefault(generation, set())
                    assert rank not in arrivals
                    arrivals.add(rank)
                    complete = domain.completed_barriers.setdefault(generation, Event())
                    if len(arrivals) == domain.size:
                        complete.set()
                        if domain.wake:
                            for wake in domain.wake:
                                wake.set()
                progress = len(arrivals)
                deadline = monotonic() + 5
                def done():
                    # Park idle peers briefly so pending senders and writers
                    # can run. Keep polling for messages until all peers arrive.
                    nonlocal deadline, progress
                    ready = complete.is_set() if domain.wake else complete.wait(timeout=0.001)
                    if ready:
                        return True
                    if domain.wake and len(arrivals) > progress:
                        # At most size arrivals. A stalled generation still times out.
                        progress = len(arrivals)
                        deadline = monotonic() + 5
                    if monotonic() >= deadline:
                        raise AssertionError(f'sparse exchange stalled at {len(arrivals)}/{domain.size}')
                    return False
                return NS(Test=done)

            def Exscan(self, send, recv):
                domain.trace.append(('Exscan', rank, int(send[0])))
                values = self.allgather(int(send[0]))
                recv[0] = sum(values[:rank]) if rank else -1

            def Allreduce(self, word, result, op='sum'):
                if op == 'sum' and getattr(word, 'typecode', None) == 'q':
                    assert len(word) == len(result) and len(word) in (2, 3)
                    domain.trace.append('schedule-init' if len(word) == 3 else 'schedule-sum')
                    domain.values[rank] = tuple(word)
                    domain.sync.wait()
                    for i in range(len(word)):
                        result[i] = sum(v[i] for v in domain.values)
                    domain.sync.wait()
                    return
                if isinstance(word, np.ndarray) and (
                        (word.shape in ((8,), (4,), (15,), (24,)) and word.dtype == np.int64)
                        or (op == "min" and word.ndim == 1 and 38 <= word.size <= 182
                            and word.dtype in (np.uint16, np.int32, np.int64))):
                    domain.trace.append(('route-load', op, word.nbytes))
                    domain.values[rank] = word.copy()
                    domain.sync.wait()
                    reducer = {'sum': np.add, 'max': np.maximum, 'min': np.minimum}[op]
                    result[:] = reducer.reduce(domain.values, axis=0)
                    domain.sync.wait()
                    return
                if op == 'bor':
                    assert word.shape == (34,) and word.dtype == np.uint8
                    domain.trace.append('bor')
                    domain.values[rank] = word.copy()
                    domain.sync.wait()
                    result[:] = np.bitwise_or.reduce(domain.values, axis=0)
                    domain.sync.wait()
                    return
                if op == 'sum':
                    assert word.shape == (1,) and word.dtype == np.int64
                    domain.trace.append('sum')
                    domain.values[rank] = int(word[0])
                    domain.sync.wait()
                    result[0] = sum(domain.values)
                    domain.sync.wait()
                    return
                if op == 'max':
                    values = self.allgather(tuple(word))
                    for i in range(len(word)):
                        result[i] = max(v[i] for v in values)
                    return
                domain.trace.append('min')
                assert op == 'min' and word.shape == (1,) and word.dtype == np.int64
                domain.values[rank] = int(word[0])
                domain.sync.wait()
                result[0] = min(domain.values)
                domain.sync.wait()

            def bcast(self, value, root):
                return self.allgather(value)[root]

            def Bcast(self, buf, root):
                if buf.dtype == np.int64:
                    domain.trace.append('decision')
                buf[:] = self.bcast(buf.copy(), root)

            def gather(self, data, root):
                parts = self.allgather(data)
                return parts if rank == root else None

            def scatter(self, data, root):
                return self.bcast(data, root)[rank]

            def send(self, value, dest, tag):
                key = rank, dest, tag
                domain.trace.append(key)
                ack = Barrier(2, timeout=4)
                domain.links.setdefault(key, Queue()).put((value, ack))
                ack.wait()

            ssend = send  # Rendezvous double waits for the matching receive.

            def recv(self, source=None, tag=None):
                if source is None:
                    value, ack = domain.mail[rank, tag].get(timeout=4)
                    ack.set()
                    if domain.wake:
                        domain.wake[value[0]].set()
                    return value
                value, ack = domain.links.setdefault((source, rank, tag), Queue()).get(timeout=4)
                if isinstance(ack, Event):
                    ack.set()
                else:
                    ack.wait()
                return value

            def Isend(self, buf, dest, tag):
                key = rank, dest, tag
                domain.trace.append(key)
                domain.shapes.append(buf.shape)
                ack = Barrier(2, timeout=4)
                domain.links.setdefault(key, Queue()).put((buf, ack))
                return NS(Wait=ack.wait)

            def Irecv(self, buf, source, tag):
                return NS(Wait=lambda status=None: self.Recv(buf, source, tag, status))

            def Send(self, buf, dest, tag):
                key = rank, dest, tag
                domain.trace.append(key)
                domain.shapes.append(buf.shape)
                ack = Barrier(2, timeout=4)
                domain.links.setdefault(key, Queue()).put((buf.copy(), ack))
                ack.wait()

            def Recv(self, buf, source, tag, status=None):
                data, ack = domain.links.setdefault((source, rank, tag), Queue()).get(timeout=4)
                if status is not None:
                    status.Get_count = lambda dtype: data.size
                    if tag in (27153, 27154):
                        buf = buf.ravel()[:data.size].reshape(data.shape)
                    else:
                        buf = buf[:len(data)]
                assert data.shape == buf.shape and data.dtype == buf.dtype
                buf[:] = data
                ack.wait()

        comm = Comm()
        comm.size, comm.rank = self.size, rank
        return comm


class CommunicationReport(unittest.TestCase):
    def test_stream_json_and_drain_failed_writes(self):
        import json
        from pathlib import Path
        import tempfile
        from salmonpy.errors import RuntimeFailure

        for middle in ((0, 4, 1), (4, 0, 1), (4, 1, 0)):
            plan = ParallelPlan((SolverGroup('left', (6,), (12,)),
                                 SolverGroup('中"央', middle, (31, 7)),
                                 SolverGroup('field', (5, 2, 3), role='field')))
            world = Domain(7)
            solvers = [Domain(len(g.ranks)) for g in plan.groups]

            def worker(rank):
                gid = next(i for i, g in enumerate(plan.groups) if rank in g.ranks)
                group = plan.groups[gid]
                k = group.ranks.index(rank)
                session = object.__new__(ResponseSession)
                session.context = NS(plan=plan, group=group, group_id=gid, is_leader=k == 0,
                                     solver_comm=solvers[gid].endpoint(k), _writer_group=1,
                                     _error_comm=world.endpoint(rank))
                session._measurements = _Measurements()
                session._measurements.calls['material'] = rank
                session._measurements.seconds['material'] = None
                session._measurements.errors = ['clock "failed"']
                session.step_index = 47
                session._field_contracts = None
                if gid == 2:
                    session._field_local_rows = range(k)
                expected = session.communication_report(writer_only=True)
                if not rank:
                    self.assertEqual([r['calls']['material'] for r in expected['ranks']], [6, *middle, 5, 2, 3])
                    self.assertEqual([r['solver_rank'] for r in expected['ranks']], [0, 0, 1, 2, 0, 1, 2])
                with self.assertRaisesRegex(RuntimeFailure, 'FileNotFoundError'):
                    session.save_communication_report(folder / 'missing' / 'out.json')

                def fail(stream, rows):
                    stream.write('partial')
                    next(rows)
                    raise OSError('disk full')

                with patch.object(session, '_write_communication_json', fail):
                    with self.assertRaisesRegex(RuntimeFailure, 'disk full'):
                        session.save_communication_report(path)
                session.save_communication_report(path if not rank else None)
                session.step_index += 1
                with self.assertRaisesRegex(RuntimeFailure, 'FileExistsError'):
                    session.save_communication_report(path)
                if not rank:
                    self.assertEqual(json.loads(path.read_text(encoding='utf-8')), expected)

            with self.subTest(middle=middle), tempfile.TemporaryDirectory() as tmp, \
                    patch('salmonpy.material_response._REPORT_BLOCK', 2):
                folder = Path(tmp)
                path = folder / 'communication.json'
                with ThreadPoolExecutor(7) as pool:
                    list(pool.map(worker, range(7)))
                self.assertEqual(list(folder.iterdir()), [path])
                self.assertEqual(solvers[1].trace, [])
                self.assertEqual(solvers[2].trace, [])
                self.assertTrue(all(link.empty() for link in world.links.values()))

    def test_single_large_group_bounded_packets(self):
        from salmonpy.material_response import _REPORT_BLOCK
        count = _REPORT_BLOCK * 8 + 1
        ranks = tuple(range(1, count)) + (0,)
        group = NS(name='large', ranks=ranks)
        sizes = []

        def receive(source, tag):
            self.assertEqual(tag, 27137)
            start = source - 1
            self.assertEqual(start, len(sizes) * _REPORT_BLOCK)
            sizes.append(_REPORT_BLOCK)
            return [((0., 0., 0.), (0, i, 0), [], None) for i in range(start, start + _REPORT_BLOCK)]

        session = object.__new__(ResponseSession)
        session.context = NS(group_id=0, _writer_group=0, plan=NS(groups=(group,)),
                             solver_comm=NS(rank=count-1), _error_comm=NS(recv=receive))
        m = _Measurements()
        m.calls['material'] = count - 1
        for expected, row in enumerate(session._writer_measurements(m, None)):
            self.assertEqual(row['solver_rank'], expected)
            self.assertEqual(row['calls']['material'], expected)
        self.assertEqual(expected, count - 1)
        self.assertEqual(len(sizes), 8)

    def test_writer_releases_each_group_before_receiving_next(self):
        class Rows(list):
            pass

        previous = []
        groups = [NS(name=f'g{i}', ranks=(i,)) for i in range(32)]

        def packet(rank):
            self.assertTrue(all(ref() is None for ref in previous))
            rows = Rows([((0., float(rank), 0.), (0, rank, 0), [], None)])
            previous.append(weakref.ref(rows))
            return rows

        session = object.__new__(ResponseSession)
        session.context = NS(group_id=0, _writer_group=0, plan=NS(groups=groups),
                             solver_comm=NS(gather=lambda local, root: packet(0)),
                             _error_comm=NS(recv=lambda source, tag: packet(source)))
        ranks = session._writer_measurements(_Measurements(), None)
        self.assertEqual([row['calls']['material'] for row in ranks], list(range(32)))
        self.assertTrue(all(ref() is None for ref in previous))

    def test_writer_only_matches_replicated_with_permuted_groups(self):
        for ranks in ((0, 4, 1), (4, 0, 1)):
            for packet in (False, True):
                with self.subTest(ranks=ranks, packet=packet):
                    self.compare(ranks, packet)

    def compare(self, ranks, packet):
        plan = ParallelPlan((SolverGroup('left', (6,), (12,)),
                             SolverGroup('middle', ranks, (31, 7)),
                             SolverGroup('field', (5, 2, 3), role='field')))
        plan.validate(7)
        world, leaders = Domain(7), Domain(3)
        solvers = [Domain(len(g.ranks)) for g in plan.groups]
        calls = []

        def worker(rank):
            gid = next(i for i, g in enumerate(plan.groups) if rank in g.ranks)
            group = plan.groups[gid]
            k = group.ranks.index(rank)
            solver = solvers[gid].endpoint(k)
            leader = leaders.endpoint(gid) if not k else None
            session = object.__new__(ResponseSession)
            session.context = NS(plan=plan, group=group, group_id=gid, is_leader=k == 0,
                                 solver_comm=solver, leaders=leader, _writer_group=1,
                                 _error_comm=world.endpoint(rank))
            session._measurements = _Measurements()
            session._measurements.seconds['material'] = float(rank)
            session._measurements.calls['j_collection'] = rank + 1
            if rank in (0, 6):
                session._measurements.seconds['A_distribution'] = None
                session._measurements.errors.append('clock failure')
            session.step_index = 17
            session._field_contracts = {p: NS(units=('A', 'E')) for p in plan.point_ids} if packet else None
            if gid == 2:
                session._field_local_rows = range(k)
            expected = session.communication_report()
            for comm, name in ((solver, 'solver'), (leader, 'leader')):
                if comm is None:
                    continue
                # Implement gather independently so any accidental replication fails.
                def gather(value, root, comm=comm, name=name):
                    domain = solvers[gid] if name == 'solver' else leaders
                    self.assertEqual(name, 'solver')
                    self.assertIsInstance(value, tuple)
                    calls.append((name, rank, root))
                    domain.values[comm.rank] = value
                    domain.sync.wait()
                    result = domain.values.copy() if comm.rank == root else None
                    domain.sync.wait()
                    return result
                comm.gather = gather
                comm.allgather = comm.bcast = lambda *a, **kw: self.fail('replicated report')
            actual = session.communication_report(writer_only=True)
            if rank:
                self.assertIsNone(actual)
            else:
                self.assertEqual(actual, expected)
                self.assertEqual([r['seconds']['material'] for r in actual['ranks']],
                                 [6, *ranks, 5, 2, 3])
                self.assertEqual(actual['logical_field_value_bytes_per_step'], 144 if packet else 72)
                self.assertEqual([r['received_current_rows'] for r in actual['ranks'][-3:]], [0, 1, 2])

                own = next(row for row in actual['ranks'] if row['seconds']['material'] == 0)
                own['measurement_errors'].clear()
                own['calls']['j_collection'] = -1
                self.assertEqual(session._measurements.errors, ['clock failure'])
                self.assertEqual(session._measurements.calls['j_collection'], 1)

        with ThreadPoolExecutor(7) as pool:
            list(pool.map(worker, range(7)))
        self.assertEqual(sum(name == 'solver' for name, _, _ in calls), 7)
        self.assertEqual(sum(name == 'leader' for name, _, _ in calls), 0)
        self.assertCountEqual(world.trace, [(6, 0, 27137), (5, 0, 27137)])
        self.assertTrue(all(link.empty() for link in world.links.values()))


class SparseExchange(unittest.TestCase):
    def test_sparse_timeout_requires_progress_in_same_generation(self):
        domain = Domain(3, notify_sparse=True)
        with patch(__name__ + '.monotonic', return_value=0) as clock:
            request = domain.endpoint(0).Ibarrier()
            clock.return_value = 4
            domain.endpoint(1).Ibarrier()
            self.assertFalse(request.Test())
            clock.return_value = 6
            self.assertFalse(request.Test())
            clock.return_value = 10
            with self.assertRaisesRegex(AssertionError, 'stalled at 2/3'):
                request.Test()

    def test_sparse_and_empty_rounds(self):
        from salmonpy import _direct_response as direct
        domain = Domain(13)
        # More blocks than the send window, plus local, incoming-only and idle ranks.
        count = direct._NOTICE_ROWS * (direct._SEND_WINDOW + 1) + 1
        payload = list(range(count))
        outgoing = {0: {7: payload, 0: [12]}, 3: {7: [3]}, 7: {0: [7]}}
        peaks = [0] * domain.size

        def worker(rank):
            comm = domain.endpoint(rank)
            send = comm.issend
            active = []

            def tracked(value, dest, tag):
                active[:] = [req for req in active if not req.Test()]
                req = send(value, dest, tag)
                active.append(req)
                peaks[rank] = max(peaks[rank], len(active))
                return req

            comm.issend = tracked
            buckets = outgoing.get(rank, {}).copy()
            received = direct._exchange(comm, buckets, direct._OWNERS)
            self.assertFalse(buckets)
            expected = [(src, parts[rank]) for src, parts in sorted(outgoing.items()) if rank in parts]
            self.assertEqual(received, expected)
            self.assertEqual(direct._exchange(comm, {}, direct._SHARED), [])

        with ThreadPoolExecutor(domain.size) as pool:
            list(pool.map(worker, range(domain.size)))
        self.assertLessEqual(max(peaks), direct._SEND_WINDOW)
        self.assertEqual(len(domain.trace), direct._SEND_WINDOW + 4)
        self.assertEqual(sum(n for _, _, _, n in domain.trace), count + 2)
        self.assertTrue(all(src != dst and tag == direct._OWNERS and 0 < n <= direct._NOTICE_ROWS
                            for src, dst, tag, n in domain.trace))
        self.assertTrue(all(q.empty() for q in domain.mail.values()))
        self.assertEqual(len(domain.arrivals), 2)


class DistributedRoutes(unittest.TestCase):
    def simulate(self, *, compact=True, fault=None):
        from salmonpy import _direct_response as direct
        # The field leader owns nothing. IDs, world ranks and local rows are
        # independently permuted. The first material spans all four shards.
        field = SolverGroup('field', (5, 2, 6, 0), role='field')
        ids = tuple(11 + 13 * i for i in range(2057))
        plan = ParallelPlan((SolverGroup('large', (4, 1), ids[3:]), field,
                             SolverGroup('small', (3,), ids[:3])))
        plan.validate(7)
        owners = ((), tuple(reversed(range(0, len(ids), 2))),
                  tuple(range(1, len(ids), 2)), (2049, 4, 1, 9))
        world, leaders = Domain(7), Domain(3)
        solvers = [Domain(len(g.ranks)) for g in plan.groups]
        late = fault in ('windows', 'prefix', 'rows', 'A')
        def fail():
            raise MemoryError(fault)

        class BrokenNotice(list):
            def __len__(self):
                fail()

        class BrokenRows(tuple):
            def __array__(self, *args, **kwargs):
                fail()

        class BrokenA(np.ndarray):
            def __getitem__(self, key):
                fail()

        field_routes, material_routes = direct._field_routes, direct._material_routes
        def build_field(response, layout, compact):
            route, notices = field_routes(response, layout, compact)
            if fault == 'windows' and response.context.solver_comm.rank == 1:
                route.tune_windows = fail
            return route, notices

        def build_material(group, notice, field_ranks):
            route = material_routes(group, notice, field_ranks)
            if fault == 'prefix' and group is plan.groups[0]:
                route.plan_current_prefix = fail
            return route

        bad_ranks = {'negative': -1, 'unknown': 99999, 'material': 4, 'boolean': False, 'float': 2.0}
        sent = []

        def worker(rank):
            gid = next(i for i, group in enumerate(plan.groups) if rank in group.ranks)
            group = plan.groups[gid]
            ordinal = group.ranks.index(rank)
            solver, leader = solvers[gid].endpoint(ordinal), leaders.endpoint(gid)
            solver.scatter = leader.scatter = lambda *a, **kw: self.fail('central route scatter')
            wire = world.endpoint(rank)
            send = wire.send

            def notify(block, dest, tag):
                sent.append((rank, dest, len(block)))
                if fault == 'short' and rank == 2 and dest == 4:
                    block = block[:-1]
                if fault in bad_ranks and rank == 2 and dest == 4:
                    block = [[5, bad_ranks[fault]], *block[1:]]
                if fault == 'mapping' and rank == 2 and dest == 4:
                    # Iteration yields a field rank, but indexing at zero gives a material rank.
                    block = [{0: 4}, *block[1:]]
                send(block, dest, tag)

            wire.send = notify
            session = object.__new__(ResponseSession)
            session.context = NS(group=group, plan=plan, field_group=1, solver_comm=solver,
                                 is_leader=ordinal == 0, leaders=leader, _error_comm=wire)
            session._execution_mode = 'performance' if compact else 'checked'
            session._response_phase = None
            session._local_rows = [(p - 11) // 13 for p in group.point_ids]
            if fault == 'notice' and rank == 4:
                session._local_rows = BrokenNotice(session._local_rows)
            if group is field and fault != 'disabled':
                rows = list(owners)
                if fault == 'duplicate':
                    rows[2] += (1,)
                if fault == 'outside':
                    rows[3] += (len(ids),)
                session._field_local_rows = rows[ordinal]
                session._route_groups = [2 if j < 3 else 0 for j in range(ordinal, len(ids), 4)]
                session._A = np.zeros((len(ids) + int(fault == 'disagree' and rank == 6), 3))
            if late:
                if group is field:
                    session._field_ports = direct.partition_ports(solver, session._field_local_rows, len(ids))
                    directory = dict(session._field_ports.owners)
                    if rank == 2 and fault == 'rows':
                        session._field_local_rows = BrokenRows(session._field_local_rows)
                    if rank == 2 and fault == 'A':
                        session._A = session._A.view(BrokenA)
                session._direct_enabled = False
                session._direct_routes = object()
                before = vars(session).copy()
            try:
                direct.configure(session)
            except ValueError as exc:
                if late:
                    self.assertEqual(vars(session).keys(), before.keys())
                    for key, value in before.items():
                        self.assertIs(getattr(session, key), value, key)
                    if group is field:
                        self.assertEqual(session._field_ports.owners, directory)
                return str(exc)
            self.assertEqual(session._direct_enabled, fault != 'disabled')
            report = session.route_diagnostics()
            if fault == 'disabled':
                self.assertIsNone(report)
            else:
                self.assertEqual(report['empty_field_ranks'], 1)
                self.assertEqual(report['extra_shared_rows'], 4)
                self.assertEqual(report['metrics']['owned_rows']['peak_world_rank'], 2)
                self.assertEqual(report['metrics']['payload_bytes']['total'], 24*(2*len(ids)+4))
            return session._direct_routes

        with (patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max', MIN='min'))}),
              patch.object(direct, '_field_routes', build_field),
              patch.object(direct, '_material_routes', build_material),
              ThreadPoolExecutor(7) as pool):
            routes = list(pool.map(worker, range(7)))
        self.assertTrue(all(link.empty() for link in world.links.values()))
        if fault == 'disabled':
            self.assertEqual(routes, [None] * 7)
            self.assertFalse(sent)
            return
        if fault:
            if fault == 'mapping':
                reason = 'invalid material ownership notice'
            elif fault in bad_ranks:
                reason = 'invalid material ownership rank'
            elif late or fault == 'notice':
                reason = f'MemoryError: {fault}'
            else:
                reason = {'duplicate': 'invalid field ownership', 'outside': 'invalid field ownership',
                          'disagree': 'ownership maps differ', 'short': 'ownership notice length'}[fault]
            self.assertTrue(all(isinstance(r, str) and reason in r for r in routes), routes)
            self.assertEqual(len(set(routes)), 1)
            self.assertEqual(len(sent), 7 if late or fault in ('short', 'mapping') or fault in bad_ranks else 0)
            return

        self.assertCountEqual(sent, [(5, 4, 514), (2, 4, 513), (6, 4, 513), (0, 4, 514),
                                     (5, 3, 1), (2, 3, 1), (6, 3, 1)])
        self.assertIsNone(routes[1])
        self.assertFalse(routes[5].drives or routes[5].currents or routes[5].control)
        expected = {}
        for i, mapping in enumerate(owners):
            for row in mapping:
                expected.setdefault(row, []).append(field.ranks[i])
        for group in (plan.groups[0], plan.groups[2]):
            peer = group.ranks[0]
            rows = [(p - 11) // 13 for p in group.point_ids]
            owner = min(expected[row][0] for row in rows)
            self.assertEqual(routes[peer].control, (owner,))
            for i, rank in enumerate(field.ranks):
                self.assertEqual(peer in routes[rank].control, rank == owner)
                for attr in ('drives', 'currents'):
                    left = dict(getattr(routes[rank], attr)).get(peer, ())
                    right = dict(getattr(routes[peer], attr)).get(rank, ())
                    selected = [r for r in rows if (rank == expected[r][0] if attr == 'drives'
                                                    else rank in expected[r])]
                    self.assertEqual([owners[i][j] if compact else j for j in left], selected)
                    self.assertEqual([rows[j] for j in right], selected)
        if compact:
            self.assertTrue(all(not routes[r].history for r in field.ranks))
        else:
            for rank, rows in routes[5].history:
                self.assertEqual(list(rows), list(dict(routes[rank].history)[5]))
                self.assertEqual(list(rows), [r for r in range(len(ids)) if expected[r][0] == rank])

    def test_irregular_repeated_and_empty_owners(self):
        for compact in (True, False):
            with self.subTest(compact=compact):
                self.simulate(compact=compact)

    def test_finalization_failure_preserves_all_ranks(self):
        for fault in ('windows', 'prefix', 'rows', 'A'):
            with self.subTest(fault=fault):
                self.simulate(fault=fault)

    def test_ownership_transfer_failure_aborts_peers(self):
        from salmonpy._direct_response import _exchange_notices

        def fail(*args, **kwargs):
            raise RuntimeError('transfer failed')

        for notice in (None, [None]):
            with self.subTest(notice=notice):
                aborted = []
                comm = NS(send=fail, recv=fail, Abort=aborted.append)
                with self.assertRaisesRegex(RuntimeError, 'transfer failed'):
                    _exchange_notices(comm, [(2, [0])], notice)
                self.assertEqual(aborted, [1])

    def test_invalid_owner_rank_rejected_collectively(self):
        for fault in ('negative', 'unknown', 'material', 'boolean', 'float', 'mapping'):
            for compact in (False, True):
                with self.subTest(fault=fault, compact=compact):
                    self.simulate(fault=fault, compact=compact)

    def test_invalid_maps_and_short_notice(self):
        for fault in ('duplicate', 'outside', 'disagree', 'short', 'disabled', 'notice'):
            with self.subTest(fault=fault):
                self.simulate(fault=fault)


class Direct(unittest.TestCase):
    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max'))})
    def test_history_fixed_size_agreement(self):
        from salmonpy._direct_response import gather_history
        domain = Domain(3)

        def check(rank):
            comm = NS(size=3, Allreduce=domain.endpoint(rank).Allreduce, allgather=self.fail)
            response = NS(context=NS(solver_comm=comm), _owned_rows=[])
            frame = {'J_charge': np.empty((0, 3))}
            for other in (None, [], [None], [{'J_charge': [[1], [2, 3]]}],
                          [{'J_previous': np.empty((0, 3))}],
                          [{'J_charge': np.empty((1, 3))}]):
                with self.assertRaisesRegex(ValueError, 'frame counts'):
                    gather_history(response, other if rank == 2 else [frame])
            self.assertEqual(gather_history(response, []), [])

        with ThreadPoolExecutor(3) as pool:
            list(pool.map(check, range(3)))
        self.assertEqual(domain.trace, [('route-load', 'max', 32)] * 21)

    def test_timestep_observations_match_individual_steps(self):
        reference, batched = {}, {}
        self.exchange(fast=True, subcycled=True, records=reference)
        self.exchange(fast=True, subcycled=True, window=True, records=batched)
        self.assertEqual(len(reference), 4)
        self.assertEqual(batched, reference)

    def test_checkpoint_frames_match_individual_steps(self):
        reference, batched = {}, {}
        self.exchange(fast=True, subcycled=True, records=reference, observe=False)
        self.exchange(fast=True, subcycled=True, window=True, records=batched, observe=False)
        self.assertEqual(len(reference), 4)
        self.assertEqual(batched, reference)

    def test_checkpoint_windows_stop_at_requested_boundary(self):
        driver = object.__new__(FieldSubcycledStepper)
        lengths = []
        def window(pairs):
            pairs = list(pairs)
            self.assertEqual(pairs, [(None, None)] * len(pairs))
            lengths.append(len(pairs))
            yield from pairs
        driver.step_window = window
        for count in (0, 257, 512):
            self.assertEqual(len(list(driver.iter_steps(count))), count)
        self.assertEqual(lengths, [256, 1, 256, 256])

    def test_dynamic_window_empty_owner_observes_then_stops(self):
        self.exchange(fast=True, subcycled=True, window=True)

    def test_sampling_bitmap_and_length_disagreement(self):
        from salmonpy.coupled import _sampling_window
        domain = Domain(3)
        def worker(rank):
            comm = domain.endpoint(rank)
            pairs = [(None, None)] * 256
            pairs[(0, 7, 255)[rank]] = (lambda f: None, None)
            merged = _sampling_window(comm, pairs)
            np.testing.assert_array_equal(np.flatnonzero(merged), [0, 7, 255])
            driver = object.__new__(FieldSubcycledStepper)
            driver.field = object()
            driver._sampling = 'dynamic'
            errors = []
            driver.response = NS(context=NS(solver_comm=comm), execution_mode='performance',
                                 _abort_step=errors.append)
            driver._step = lambda *args: self.fail('advanced before agreement')
            with self.assertRaisesRegex(ValueError, 'lengths differ'):
                list(driver.step_window(pairs[:rank + 1]))
            self.assertEqual(len(errors), 1)
            for invalid in ([], pairs + [(None, None)]):
                with self.assertRaisesRegex(ValueError, 'callback pairs'):
                    list(driver.step_window(invalid))
            self.assertEqual(len(errors), 3)
        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(BOR='bor'))}), ThreadPoolExecutor(3) as pool:
            list(pool.map(worker, range(3)))
        self.assertEqual(domain.trace, ['bor'] * 6)

    def exchange(self, failure=None, *, fast=False, protected=False, subcycled=False, sampling='dynamic', window=False,
                 records=None, observe=True, deny_scratch=None):
        votes = ['bor'] * 4 if window else ['sum'] * (8 if subcycled and sampling == 'dynamic' else 0)
        plan = ParallelPlan((SolverGroup('a', (4, 0), (20, 80)),
                             SolverGroup('field', (3, 5, 1, 6), role='field'),
                             SolverGroup('b', (2,), (10, 90))))
        owners = ([1], [0, 2], [1, 3], [])
        world, leaders = Domain(7), Domain(3)
        groups = [Domain(len(g.ranks)) for g in plan.groups]
        ready = Barrier(7, timeout=4)
        drive = np.arange(12, dtype=float).reshape(4, 3)
        drive[0, 0] = -0.
        current = drive[::-1].copy()

        def worker(rank):
            i = next(i for i, g in enumerate(plan.groups) if rank in g.ranks)
            g = plan.groups[i]
            k = g.ranks.index(rank)
            r = object.__new__(ResponseSession)
            r.context = NS(plan=plan, group=g, field_group=1, solver_comm=groups[i].endpoint(k),
                           is_leader=k == 0, leaders=leaders.endpoint(i), closed=False,
                           _error_comm=world.endpoint(rank))
            r.closed = r.failed = False
            r._execution_mode = 'performance' if fast or protected else 'checked'
            r._protected_step = protected
            r._field_contracts = r._response_phase = None
            if failure == 'J-hook':
                def after_input(session, local):
                    if rank == 6:
                        raise ValueError('bad J')
                r._response_phase = NS(after_input=after_input, discard=lambda: None)
            r._measurements = _Measurements()
            r.step_index = 0
            r._A = np.zeros_like(drive) if i == 1 else np.zeros((len(g.point_ids), 3))
            rows = [plan.point_ids.index(p) for p in g.point_ids]
            r._local_rows = rows
            data = None
            if i == 1:
                r._field_local_rows = owners[k]
                r._route_groups = [(2, 0, 0, 2)[k]]
                data = drive.copy()
                if k:
                    data[:] = -777
                    data[owners[k]] = drive[owners[k]]
            if failure == 'map':
                if i == 1:
                    r._field_local_rows = ([1], [0], [1, 3], [])[k]
                with self.assertRaisesRegex(ValueError, 'uncovered points'):
                    _select_response_admission(r)
                return
            self.assertTrue(_select_response_admission(r))
            diagnostic = r.route_diagnostics()
            self.assertEqual(diagnostic['metrics']['messages']['total'], 9)
            self.assertEqual(diagnostic['metrics']['payload_bytes']['total'], 216)
            self.assertEqual(diagnostic['empty_field_ranks'], 1)
            self.assertEqual(diagnostic['extra_shared_rows'], 1)
            self.assertEqual(r._communication_header()['route_diagnostics'], diagnostic)
            ready.wait()
            if rank == 0:
                self.assertCountEqual(world.trace, [(5, 4, 27131), (1, 4, 27131), (3, 2, 27131), (6, 2, 27131)])
                if deny_scratch is not None:
                    deny_scratch()
                world.trace.clear()
                leaders.trace.clear()
                for group in groups:
                    group.trace.clear()
            ready.wait()

            scratch = []
            def update(local, *args, **kwargs):
                if scratch:
                    self.assertIs(local, scratch[0])
                    self.assertIs(kwargs['currents'], scratch[1])
                else:
                    scratch.extend((local, kwargs['currents']))
                reference = drive_for_update if failure == 'J-late' and r.step_index else drive
                self.assertEqual(local.tobytes(), reference[rows].tobytes())
                if kwargs['admission_error']:
                    return current[rows], kwargs['admission_error'], rank
                if failure == 'J-late' and r.step_index == 1 and i == 2:
                    return current[rows], 'bad J', 2
                if failure == 'J-short' and i == 2:
                    return current[rows[:-1]], None, None
                if failure == 'J-remote' and i == 2:
                    return current[rows], 'bad J', 2
                if failure == 'J-many' and i == 2:
                    return current[rows], 'secondary', 2
                bad = failure in ('J', 'J-many') and i == 0
                return current[rows], 'bad J' if bad else None, 0 if bad else None

            if fast:
                r.bindings = {p: NS(backend=NS(reduction='leader')) for p in g.point_ids}
                def adapter(row):
                    def step(value):
                        self.assertEqual(value.tobytes(), drive[row].tobytes())
                        return current[row] + r.step_index
                    return NS(step=step)
                r._adapters = {p: adapter(row) for p, row in zip(g.point_ids, rows)}
            else:
                r._material_update = update
            error = 'bad A' if failure == 'A' and rank == 5 else None
            if failure == 'A-short' and rank == 5:
                # Simulate matching input and local state that no longer match the route.
                data = data[:-1]
                r._A = r._A[:-1]
            if failure == f'A-allocation-{rank}':
                def fail_allocation():
                    raise MemoryError('bad A/J allocation')
                r._prepare_direct_buffers = fail_allocation
            if failure == 'A-empty' and rank == 6:
                error = 'bad A'
            if failure == 'A-many':
                error = {0: 'bad A', 6: 'secondary', 2: 'other'}.get(rank)
            if failure == 'J-late':
                accepted = r._step_from_field(data, None)
                saved = None if accepted is None else accepted.copy()
                history_before = r._A.copy()
                if data is not None:
                    data += 10
                drive_for_update = drive + 10
            if failure:
                with self.assertRaisesRegex(ValueError, 'bad ' + failure[0]):
                    r._step_from_field(data, error)
                self.assertTrue(r.failed)
                if failure == 'J-late':
                    self.assertEqual(r.step_index, 1)
                    self.assertEqual(r._A.tobytes(), history_before.tobytes())
                    self.assertIsNone(getattr(r, '_drive_scratch', None))
                    self.assertIsNone(getattr(r, '_direct_current_scratch', None))
                    if accepted is not None:
                        self.assertEqual(accepted.tobytes(), saved.tobytes())
                else:
                    self.assertFalse(r._A.any())
                    self.assertEqual(r.step_index, 0)
                return
            if fast:
                driver = object.__new__(FieldSubcycledStepper if subcycled else CoupledStepper)
                driver.response = r
                driver.step_index = 0
                driver._merge_response_admission = True
                driver.timing = {'electronic_clock_offset': 0, 'electronic_time_origin_au': 0.}
                if subcycled:
                    driver._sampling = sampling
                    driver.field_steps = 2
                    driver.field_dt = 1.
                    driver.current_policy = 'hold-last-accepted'
                    driver._previous_J = None
                    r.dt = 2.
                driver.field = None
                if i == 1:
                    field = driver.field = object.__new__(NativeEHField)
                    field.step_index = 0
                    field.dt = 1.
                    field.E = drive.copy()
                    field.current_rows = np.array(owners[k], dtype=np.intp)
                    driver.J = np.zeros((len(owners[k]), 3))
                    def advance(value):
                        expected = current[owners[k]] if driver.step_index else np.zeros_like(driver.J)
                        np.testing.assert_array_equal(value, expected)
                        field.step_index += 1
                        field.A = data.copy()
                        return field.A.copy()
                    field.advance_owned = advance
                    if subcycled:
                        field.capacity = 4
                        driver._initial_E = drive[owners[k]]
                        def block(now, previous, *, field_steps, current_policy):
                            self.assertEqual(field_steps, 2)
                            if field.step_index:
                                np.testing.assert_array_equal(previous, np.zeros_like(driver.J))
                            else:
                                self.assertIsNone(previous)
                            field.A = advance(now)
                            field.step_index += 1
                            return field.A.copy()
                        field.advance_substeps = block
                if records is not None:
                    events = []
                    def record(when, f):
                        events.append((when, f.step_index, driver.field_current.tobytes(), f.E.tobytes()))
                    def before(f):
                        record('before', f)
                    def after(f):
                        record('after', f)
                    options = dict(before_field_step=before, after_field_step=after) if observe else {}
                    frames = (list(driver.iter_steps(2, **options)) if window else
                              [driver.step(**options) for _ in range(2)])
                    if i == 1:
                        self.assertEqual([(kind, n) for kind, n, *_ in events],
                                         [(kind, n + offset) for n in range(4)
                                          for kind, offset in [('before', 0), ('after', 1)]] if observe else [])
                        records[k] = (events, [
                            {key: value.tobytes() if isinstance(value, np.ndarray) else value
                             for key, value in frame.items()} for frame in frames])
                elif window:
                    seen = []
                    observer = i == 1 and k == 3  # no owned rows
                    callback = (lambda f: seen.append(f.step_index)) if observer else None
                    frames = list(driver.step_window([(None, callback), (None, None)]))
                    self.assertEqual(seen, [1, 2] if observer else [])
                    if i == 1:
                        self.assertEqual([frame['point_sampling'] for frame in frames],
                                         ['per-optical-step', 'electronic-endpoint'])
                elif sampling == 'per-optical-step':
                    seen = []
                    observer = i == 1 and k == 2
                    callback = (lambda f: seen.append(f.step_index)) if observer else None
                    frames = [driver.step(after_field_step=callback), driver.step()]
                    self.assertEqual(seen, [1, 2] if observer else [])
                    if i == 1:
                        self.assertEqual([frame['point_sampling'] for frame in frames], [sampling] * 2)
                else:
                    frames = [driver.step(), driver.step()]
                if i == 1:
                    self.assertFalse(r._direct_routes.history)
                    self.assertEqual(r._A.shape, (len(owners[k]), 3))
                    np.testing.assert_array_equal(r._A, drive[owners[k]])
                    np.testing.assert_array_equal(frames[1]['J_previous'], current[owners[k]])
                    np.testing.assert_array_equal(driver.J, current[owners[k]] + 1)
                    self.assertFalse(np.shares_memory(frames[0]['J_charge'], driver.J))
                    ready.wait()
                    ready.wait()
                    from salmonpy._direct_response import assemble, local_frame
                    # Exercise the save-time layout in memory, with a nonzero
                    # field leader and the shared row supplied only once.
                    dense = assemble(r, {'J': driver.J, 'response_A': r._A}, replicate=True)
                    np.testing.assert_array_equal(dense['J'], current + 1)
                    np.testing.assert_array_equal(dense['response_A'], drive)
                    if subcycled:
                        self.assertEqual(field.step_index, 4)
                        np.testing.assert_array_equal(driver._previous_J, current[owners[k]])
                        np.testing.assert_array_equal(driver.field_current, current[owners[k]])
                        with self.assertRaisesRegex(ValueError, 'frame counts'):
                            driver.gather_history(frames if k != 3 else [])
                    full = driver.gather_history(frames)
                    if k == 0:
                        key = 'A_electronic_over_c' if subcycled else 'A_over_c'
                        np.testing.assert_array_equal(full[0][key], drive)
                        np.testing.assert_array_equal(full[1]['J_previous'], current)
                        np.testing.assert_array_equal(full[1]['J_charge'], current + 1)
                        local = local_frame(r, full[1])
                        np.testing.assert_array_equal(local['J_charge'], driver.J)
                    else:
                        self.assertIsNone(full)
                else:
                    np.testing.assert_array_equal(r._A, drive[rows])
                    self.assertEqual(frames, [None, None])
                    ready.wait()
                    if rank == 0:
                        # Only the existing observer-presence query per subcycled block.
                        self.assertEqual(groups[1].trace, votes)
                    ready.wait()
                return
            for step in (1, 2):
                result = r._step_from_field(data, None)
                self.assertEqual(r.step_index, step)
                if i == 1:
                    expected = np.zeros_like(current)
                    expected[owners[k]] = current[owners[k]]
                    self.assertEqual(result.tobytes(), (current if not k else expected).tobytes())
                else:
                    self.assertIsNone(result)
                    np.testing.assert_array_equal(r._A, drive[rows])

        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MIN='min', MAX='max', BOR='bor'))}), ThreadPoolExecutor(7) as pool:
            list(pool.map(worker, range(7)))
        if failure == 'map':
            self.assertFalse(world.trace)
            return
        self.assertEqual(leaders.trace, [])
        self.assertEqual(world.trace.count('collective'), 7 if failure else 0)
        a = [(5, 2, 27103), (5, 4, 27103), (3, 4, 27103), (1, 2, 27103)]
        j = [(dest, src, 27104) for src, dest, _ in a] + [(4, 1, 27104)]
        history = [(5, 3, 27105), (1, 3, 27105)]
        if fast:
            self.assertCountEqual(world.trace, (a + j) * 2)
            self.assertTrue(all(len(shape) == 2 and shape[1] == 3 for shape in world.shapes))
            # Save layout, output admission and gather only after both steps.
            admission = [('route-load', 'max', 32)] * (8 if subcycled else 4)
            self.assertEqual(groups[1].trace, votes + ['collective'] * 4
                             + admission + ['collective'] * 4)
            self.assertEqual(groups[2].trace, [])
            # Two members, one numerical A broadcast per step.
            self.assertEqual(groups[0].trace, ['collective'] * 4)
            self.assertTrue(all(link.empty() for link in world.links.values()))
            return
        ready_edges = [(4, 3, 27106), (2, 1, 27106)]
        replies = [(3, 4, 27107), (1, 2, 27107)]
        expected = ready_edges + a
        if not failure or failure.startswith('J'):
            expected += j + replies
            if failure != 'J-hook' and not protected:
                expected += history
        steps = 2 if failure in (None, 'J-late') else 1
        expected *= steps
        self.assertEqual(groups[1].trace.count('min'), 4 * (steps + int(failure == 'J-hook' or protected)))
        self.assertEqual(groups[1].trace.count('decision'), 4 * steps if (5, 3, 27105) in expected else 0)
        self.assertCountEqual([x for x in world.trace if x != 'collective'], expected)
        self.assertTrue(all(link.empty() for link in world.links.values()))

    def test_direct(self):
        self.exchange()

    def test_direct_views_preserve_wire_order(self):
        from salmonpy._direct_response import Routes, send_drives, receive_currents
        edges = [(1, [1, 2]), (2, [3, 0, 4])]
        routes = Routes(edges, edges, (), (), row_count=5)
        values = np.arange(15., dtype=float).reshape(5, 3)
        values[1, 0] = -0.
        result = np.empty_like(values)
        packets = {}

        def send(block, dest, tag):
            self.assertEqual(np.shares_memory(block, values), dest == 1)
            packets[dest] = block.copy()

        def recv(block, source, tag):
            self.assertEqual(np.shares_memory(block, result), source == 1)
            block[:] = packets.pop(source)

        c = NS(group=NS(role='field'), _error_comm=NS(Send=send, Recv=recv))
        send_drives(c, routes, values, None)
        self.assertEqual(packets[2].tobytes(), values[[3, 0, 4]].tobytes())
        receive_currents(c, routes, None, values.shape, result=result)
        self.assertEqual(result.tobytes(), values.tobytes())

    def test_direct_layout_requires_row_count(self):
        from salmonpy import _direct_response as direct
        with self.assertRaises(TypeError):
            direct.Routes((), (), (), ())
        for invalid in (None, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, 'row count'):
                direct.Routes((), (), (), (), row_count=invalid)
        self.assertEqual(direct.Routes((), (), (), (), row_count=0).row_count, 0)

    def test_static_edges_validate_and_freeze_rows(self):
        from salmonpy import _direct_response as direct
        for slot in range(3):
            for bad in ([-1], [3], [1.9], [True], [0, np.bool_(True)], [[0, 1]],
                        np.array([[0]]), np.array([True]), np.array([1.]),
                        np.array([2**64-1], dtype=np.uint64), np.array(0)):
                with self.subTest(slot=slot, bad=bad), self.assertRaisesRegex(ValueError, 'row'):
                    edges = [(), (), ()]
                    edges[slot] = ((1, bad),)
                    direct.Routes(*edges, (), row_count=3)
        source = np.array([2, 0])
        routes = direct.Routes(((1, source),), ((2, [0, 1]),), ((3, range(2)),), (), row_count=3)
        for edges in (routes.drives, routes.currents, routes.history):
            self.assertFalse(edges[0][1].flags.writeable)
        ((_, rows),) = routes.drives
        source[0] = 99
        with self.assertRaises(ValueError):
            rows[0] = 1
        values = np.arange(9.).reshape(3, 3)
        out = np.empty((2, 3))
        with self.assertRaisesRegex(ValueError, 'validated layout'):
            direct._pack_rows(values[:2], rows, out, 3)
        direct._pack_rows(values, rows, out, 3)
        np.testing.assert_array_equal(out, values[[2, 0]])

    def test_relay_and_direct_rows_share_validation(self):
        from salmonpy import _direct_response as direct
        masked = np.ma.array([0, 99], mask=[False, True])
        for bad in (masked, np.ma.array([0]), [True], [1.9], [[1]], [-1], [2]):
            with self.subTest(bad=bad):
                edge = ((1, bad),)
                with self.assertRaises(ValueError):
                    direct.Routes(edge, (), (), (), row_count=2)
                for slot in range(3):
                    parts = [(), (), ()]
                    parts[slot] = edge
                    relay = direct._Relay(*parts)
                    with self.assertRaises(ValueError):
                        direct.Routes((), (), (), (), relay, row_count=2)
                    routes = direct.Routes((), (), (), (), row_count=2)
                    with self.assertRaises(ValueError):
                        routes.relay = relay
                    self.assertIsNone(routes.relay)

    def test_helper_rows_use_relay_capacity(self):
        from salmonpy import _direct_response as direct
        source = np.array([1, 0])
        edge = ((2, source),)
        routes = direct.Routes((), (), (), (), row_count=0)
        routes.relay = direct._Relay(edge, edge, edge, owner=0, count=2)
        saved = routes.relay
        source[:] = -1
        for part in (saved.drives, saved.currents, saved.links):
            np.testing.assert_array_equal(part[0][1], [1, 0])
            self.assertFalse(part[0][1].flags.writeable)
        with self.assertRaises(ValueError):
            routes.relay = direct._Relay((), (), ((2, [2]),), owner=0, count=2)
        self.assertIs(routes.relay, saved)

    def test_close_releases_route_scratch(self):
        from salmonpy import _direct_response as direct
        r = object.__new__(ResponseSession)
        r.context = NS(group=NS(point_ids=()))
        r._group_factories = r._group_resources = {}
        r._agree = lambda error: self.assertIsNone(error)
        r.closed = r._registered = False
        r._direct_enabled = True
        r._direct_routes = direct.Routes(((1, np.arange(10000)),), (), (), (), row_count=10000)
        refs = [weakref.ref(getattr(r._direct_routes, key))
                for key in ('_block', '_word', '_minimum')]
        r.close()
        r.close()
        self.assertFalse(r._direct_enabled)
        self.assertTrue(all(ref() is None for ref in refs))
        for invoke in (lambda: r._step_from_field(None, None), lambda: r.step(None)):
            with self.assertRaisesRegex(ValueError, 'session is not usable'):
                invoke()
            self.assertIsNone(r._input_buffers)
            self.assertIsNone(r._current_buffers)

    def test_short_direct_arrays_reject_collectively(self):
        self.exchange('A-short')
        self.exchange('J-short')

    def test_direct_allocation_failure(self):
        # Material leader, material peer, field leader, owner and empty field rank.
        for rank in (4, 0, 3, 5, 6):
            with self.subTest(rank=rank):
                self.exchange(f'A-allocation-{rank}')

    def test_no_new_transfer_arrays_after_admission(self):
        from salmonpy import _direct_response as direct

        class Guard:
            blocked = False

            def __getattr__(self, key):
                if self.blocked and key in ('empty', 'empty_like', 'zeros', 'array', 'zeros_like'):
                    raise MemoryError('late direct transport allocation: ' + key)
                return getattr(np, key)

        for failure in (None, 'A-allocation-4', 'A-allocation-5', 'J-remote', 'J-hook'):
            guard = Guard()
            with self.subTest(failure=failure), patch.object(direct, 'np', guard):
                self.exchange(failure, deny_scratch=lambda: setattr(guard, 'blocked', True))
                self.assertTrue(guard.blocked)

    def test_field_nonleader_failure(self):
        self.exchange('A')

    def test_material_nonleader_failure(self):
        self.exchange('J')

    def test_missing_owner_fails_everywhere_before_exchange(self):
        self.exchange('map')

    def test_empty_field_rank_can_stop_admission(self):
        self.exchange('A-empty')

    def test_simultaneous_admission_errors(self):
        self.exchange('A-many')

    def test_simultaneous_commit_errors(self):
        self.exchange('J-many')

    def test_error_only_visible_via_remote_history(self):
        self.exchange('J-remote')

    def test_empty_field_rank_hook_failure_requires_full_vote(self):
        self.exchange('J-hook')

    def test_remote_error_after_accepted_step_preserves_history(self):
        self.exchange('J-late')

    def test_rendezvous_across_payload_windows(self):
        from salmonpy import _direct_response as direct
        # Scale the window down so both sides cross it with ten workers.
        width = 5
        world = Domain(2 * width)

        def worker(rank):
            field = rank < width
            comm = world.endpoint(rank)
            peers = range(width, 2 * width) if field else range(width)
            edges = [(peer, np.array([width - 1 - peer % width])) for peer in peers]
            drive = np.arange(3 * width, dtype=float).reshape(-1, 3) + 100 * rank
            values = drive.copy() if field else np.full_like(drive, np.nan)
            direct._payload(comm, edges, values, field, 27103)
            if not field:
                for peer, rows in edges:
                    np.testing.assert_array_equal(values[rows], drive[[2 * width - 1 - rank]] + 100 * (peer - rank))
                values += 1
            else:
                values.fill(np.nan)
            direct._payload(comm, edges, values, not field, 27104)
            if field:
                np.testing.assert_array_equal(values, drive + 1)

        with patch.object(direct, '_SEND_WINDOW', 3), ThreadPoolExecutor(world.size) as pool:
            list(pool.map(worker, range(world.size)))
        self.assertEqual(len(world.trace), 2 * width ** 2)
        self.assertTrue(all(link.empty() for link in world.links.values()))

    def test_slow_first_peer_does_not_block_refill(self):
        from salmonpy._direct_response import _payload, _SEND_WINDOW
        count = 2 * _SEND_WINDOW + 1
        edges = [(i, np.array([count - i - 1])) for i in range(count)]
        expected = np.arange(3 * count, dtype=float).reshape(-1, 3)
        expected[0, 0] = -0.
        for sending in (True, False):
            posted, finished = [], []
            values = expected.copy() if sending else np.full_like(expected, np.nan)
            check = self

            class Request:
                def __init__(self, buf, tag, **kwargs):
                    self.peer = kwargs['dest' if sending else 'source']
                    self.ref = weakref.ref(buf)
                    posted.append(self.peer)
                    check.assertLessEqual(len(posted) - len(finished), _SEND_WINDOW)

                @staticmethod
                def Waitany(requests):
                    check.assertEqual(len(requests), _SEND_WINDOW)
                    index = len(requests) // 2
                    requests[index].Wait()
                    return index

                def Wait(self):
                    if self.peer == 0:
                        check.assertEqual(len(posted), count)
                    check.assertNotIn(self.peer, finished)
                    finished.append(self.peer)
                    buf = self.ref()
                    check.assertIsNotNone(buf)
                    rows = edges[self.peer][1]
                    if sending:
                        check.assertEqual(buf.tobytes(), expected[rows].tobytes())
                    else:
                        buf[:] = expected[rows]

            _payload(NS(Isend=Request, Irecv=Request), edges, values, sending, 27103 if sending else 27104)
            self.assertEqual(posted, list(range(count)))
            self.assertCountEqual(finished, posted)
            self.assertEqual(values.tobytes(), expected.tobytes())

    def test_hot_field_batched_completions(self):
        from salmonpy._direct_response import _payload, _SEND_WINDOW
        count = 9744 // 8
        edges = [(peer, np.arange(peer*8, peer*8+8)[::-1]) for peer in range(count)]
        expected = np.arange(count*24, dtype=float).reshape(-1, 3)
        expected[0, 0] = -0.
        check = self
        for sending in (True, False):
            for slow in (False, True):
                posted, done, waits = [], set(), []
                values = expected.copy() if sending else np.full_like(expected, np.nan)

                class Request:
                    def __init__(self, block, tag, **kwargs):
                        self.peer = kwargs['dest' if sending else 'source']
                        self.ref = weakref.ref(block)
                        posted.append(self.peer)
                        check.assertLessEqual(len(posted)-len(done), _SEND_WINDOW)

                    def complete(self):
                        check.assertNotIn(self.peer, done)
                        done.add(self.peer)
                        block = self.ref()
                        check.assertIsNotNone(block)
                        data = expected[edges[self.peer][1]]
                        if sending:
                            check.assertEqual(block.tobytes(), data.tobytes())
                        else:
                            block[:] = data

                    @staticmethod
                    def Waitsome(requests):
                        waits.append('some')
                        indices = [i for i, r in enumerate(requests) if not slow or r.peer != 0]
                        for i in indices:
                            requests[i].complete()
                        return indices[1::2]+indices[::2]

                    @staticmethod
                    def Waitall(requests):
                        waits.append('all')
                        check.assertEqual(len(posted), count)
                        for request in requests:
                            request.complete()

                _payload(NS(Isend=Request, Irecv=Request), edges, values, sending, 27103 if sending else 27104)
                self.assertEqual(posted, list(range(count)))
                self.assertEqual(len(done), count)
                self.assertEqual(values.tobytes(), expected.tobytes())
                self.assertEqual(waits.count('all'), 1)
                if not slow:
                    self.assertEqual(len(waits), (count+_SEND_WINDOW-1)//_SEND_WINDOW)

    def test_invalid_waitsome_does_not_publish(self):
        from salmonpy._direct_response import _payload, _SEND_WINDOW
        edges = [(i, np.array([i])) for i in range(_SEND_WINDOW+1)]
        for indices in (None, [], [0, 0], [1, -1], [0, _SEND_WINDOW]):
            class Request:
                def __init__(self, block, **kwargs):
                    block.fill(42.)

                @staticmethod
                def Waitsome(requests):
                    return indices

            values = np.zeros((len(edges), 3))
            with self.assertRaisesRegex(RuntimeError, 'invalid completed'):
                _payload(NS(Irecv=Request), edges, values, False, 27104)
            self.assertFalse(values.any())

    def test_invalid_waitany_index_cannot_publish_a_receive(self):
        from salmonpy._direct_response import _payload, _SEND_WINDOW

        class Inactive:
            @staticmethod
            def Waitany(requests):
                return -1

        edges = [(i, np.array([i])) for i in range(_SEND_WINDOW + 1)]
        values = np.full((len(edges), 3), np.nan)
        comm = NS(Irecv=lambda *args, **kwargs: Inactive())
        with self.assertRaisesRegex(RuntimeError, 'no active A/J request'):
            _payload(comm, edges, values, False, 27104)
        self.assertTrue(np.isnan(values).all())

    def test_bounded_payload_overlap(self):
        from salmonpy._direct_response import _payload, _SEND_WINDOW
        count = 2 * _SEND_WINDOW + 3
        edges = [(i, np.array([count - i - 1, count + i])) for i in range(count)]
        expected = np.arange(6 * count, dtype=float).reshape(-1, 3)
        expected[0, 0] = -0.
        for sending in (True, False):
            values = expected.copy() if sending else np.full_like(expected, np.nan)
            active = set()
            peaks = []

            def post(buf, tag, **kwargs):
                peer = kwargs['dest' if sending else 'source']
                active.add(peer)
                peaks.append(len(active))
                ref = weakref.ref(buf)

                def wait():
                    data = ref()
                    self.assertIsNotNone(data)
                    rows = edges[peer][1]
                    if sending:
                        self.assertEqual(data.tobytes(), expected[rows].tobytes())
                    else:
                        data[:] = expected[rows]
                    active.remove(peer)
                return NS(Wait=wait)

            _payload(NS(Isend=post, Irecv=post), edges, values, sending, 27103 if sending else 27104)
            self.assertEqual(max(peaks), _SEND_WINDOW)
            self.assertGreater(max(peaks), 1)
            self.assertFalse(active)
            self.assertEqual(values.tobytes(), expected.tobytes())

    def test_performance_payload_only(self):
        self.exchange(fast=True)

    def test_fixed_optical_sampling_skips_field_vote(self):
        self.exchange(fast=True, subcycled=True, sampling='per-optical-step')

    def test_fixed_endpoint_skips_field_vote(self):
        self.exchange(fast=True, subcycled=True, sampling='electronic-endpoint')

    def test_subcycled_owner_history_and_missing_output(self):
        self.exchange(fast=True, subcycled=True)

    def test_protected_performance_retains_votes(self):
        self.exchange('J', protected=True)


class MaterialTraffic(unittest.TestCase):
    def test_one_drive_broadcast(self):
        from salmonpy._direct_response import _share_drives
        uniform = np.tile([1., -0., np.nextafter(0., 1.)], (8, 1))
        changed = uniform.copy()
        changed[3, 1] = 0.
        changed[5, 0] = np.nextafter(1., 2.)
        samples = (uniform, changed, np.arange(24.).reshape(8, 3))
        for size in (1, 2, 7, 64, 65):
            domain = Domain(size)
            def worker(rank):
                comm = domain.endpoint(rank)
                comm.Send = comm.Recv = self.fail
                for values in samples:
                    local = values.copy() if not rank else np.full_like(values, np.nan)
                    _share_drives(comm, local)
                    self.assertEqual(local.tobytes(), values.tobytes())
            with ThreadPoolExecutor(size) as pool:
                list(pool.map(worker, range(size)))
            self.assertEqual(domain.trace, ['collective']*(size*len(samples) if size > 1 else 0))

    def test_adaptive_material_broadcast(self):
        from salmonpy._direct_response import send_drives
        from tools.model_two_level_mpi import traffic
        size = 64
        domain = Domain(size)
        same = np.tile([1., -0., np.nextafter(0., 1.)], (8, 1))
        signed = same.copy()
        signed[3, 1] = 0.
        changed = same.copy()
        changed[-1, 0] = np.nextafter(1., 2.)
        samples = (same, same, -same, signed, changed, same, same, same, changed)
        traces = [[] for _ in range(size)]

        def worker(rank):
            comm = domain.endpoint(rank)
            broadcast = comm.Bcast
            def record(block, root):
                traces[rank][-1].append(block.nbytes)
                broadcast(block, root)
            comm.Bcast = record
            ctx = NS(group=NS(role='matter'), solver_comm=comm, is_leader=not rank,
                     _error_comm=NS())
            session = NS()
            for sample in samples:
                traces[rank].append([])
                local = np.full_like(sample, np.nan) if rank else sample.copy()
                send_drives(ctx, NS(drives=()), None, local, session=session)
                self.assertEqual(local.tobytes(), sample.tobytes())
                local.fill(42.)  # Callbacks cannot affect the next decision.

        with ThreadPoolExecutor(size) as pool:
            list(pool.map(worker, range(size)))
        expected = [[192], [192], [32], [32, 160], [192], [192], [192], [32], [192]]
        self.assertEqual(traces, [expected]*size)
        model = traffic(68, 4, size, 8, 'grouped')
        self.assertEqual(len(traces[0][3]), model['unpredicted_transition_bcast'])
        self.assertEqual(len(traces[0][8]), model['bcast'])
        for step, key in ((0, 'subgroup_bytes_each_way'), (2, 'uniform_drive_bytes'),
                          (3, 'transition_drive_bytes')):
            self.assertEqual(sum(sum(t[step]) for t in traces[1:]), model[key])

    def test_repeated_and_unexpected_drive_transitions(self):
        from salmonpy._direct_response import _adaptive_drives
        for n in (2, 8, 4098):
            domain = Domain(4)
            uniform = np.tile([np.finfo(float).max, -0., np.nextafter(0., 1.)], (n, 1))
            changed = uniform.copy()
            changed[1, 0] = -np.finfo(float).max
            runs = (3, 3, 3, 5, 5, 2, 2, 3, 2, 3, 2, 3)
            def worker(rank):
                comm = domain.endpoint(rank)
                original = comm.Bcast
                calls = []
                def broadcast(data, root):
                    calls.append(data.nbytes)
                    original(data, root)
                comm.Bcast = broadcast
                pattern = (0, ())
                for i, length in enumerate(runs):
                    for step in range(length+1):
                        calls.clear()
                        expected = changed if step == length else uniform
                        local = expected.copy() if not rank else np.full_like(expected, np.nan)
                        pattern = _adaptive_drives(comm, local, pattern)
                        self.assertEqual(local.tobytes(), expected.tobytes())
                        if step == length:
                            predicted = i in (1, 2, 4, 6, 9, 10, 11)
                            self.assertEqual(calls, [24*n] if predicted else [32, 24*n-32])
                        else:
                            self.assertEqual(len(calls), 1)
                            self.assertLessEqual(sum(calls), 24*n)
            with ThreadPoolExecutor(domain.size) as pool:
                list(pool.map(worker, range(domain.size)))

    def test_drive_bit_comparison_chunk_boundaries(self):
        from salmonpy._direct_response import _same_drives
        for n in (2, 4097, 4098, 8195):
            values = np.zeros((n, 3))
            self.assertTrue(_same_drives(values))
            for i in (1, n-2, n-1):
                values[i, 2] = -0.
                self.assertFalse(_same_drives(values))
                values[i, 2] = 0.

    def test_broadcast_after_field_fan_in(self):
        from salmonpy._direct_response import send_drives
        outer, material = Domain(9), Domain(7)
        same = np.tile([1., 2., -0.], (8, 1))
        different = same.copy()
        different[1::2, 1] = 3.
        def worker(rank):
            field = rank < 2
            comm = None if field else material.endpoint(rank-2)
            c = NS(group=NS(role='field' if field else 'matter'), is_leader=rank == 2,
                   solver_comm=comm, _error_comm=outer.endpoint(rank))
            routes = NS(drives=[(2, np.arange(4))] if field else
                        [(i, np.arange(i, 8, 2)) for i in range(2)])
            session = NS()
            for data in (same, same, same, different):
                local = np.empty_like(data)
                send_drives(c, routes, data[rank::2] if field else None, local, session=session)
                if not field:
                    self.assertEqual(local.tobytes(), data.tobytes())
        with ThreadPoolExecutor(9) as pool:
            list(pool.map(worker, range(9)))
        self.assertEqual(outer.shapes, [(4, 3)]*8)
        self.assertEqual(material.trace, ['collective']*35)

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(Status=NS, DOUBLE='double'))})
    def test_checked_drive_keeps_full_broadcast(self):
        from salmonpy import _direct_response as direct
        calls = []
        comm = NS(size=64, rank=1, Send=self.fail, Recv=self.fail,
                  bcast=lambda code, root: 0, Bcast=lambda values, root: calls.append(values.shape))
        context = NS(group=SolverGroup('matter', range(64), tuple(range(8))),
                     solver_comm=comm, is_leader=False)
        direct.distribute(context, None, None, 0)
        self.assertEqual(calls, [(8, 3)])

    def test_drive_count_limit(self):
        from salmonpy import _direct_response as direct
        values = np.arange(24.).reshape(8, 3)
        blocks = []
        comm = NS(size=3, Bcast=lambda data, root: blocks.append(data))
        with patch.object(direct, '_VECTOR_ROWS', 3):
            direct._share_drives(comm, values)
        self.assertEqual([len(block) for block in blocks], [3, 3, 2])
        self.assertEqual(np.concatenate(blocks).tobytes(), values.tobytes())

    def test_nonfinite_reduction_maps_back_to_batch_point(self):
        from salmonpy.errors import InputError
        points = (2, 9, 18)
        def reduce(data, result, op, root):
            self.assertEqual(data.shape, (2, 3))
            result[:] = data
            result[1, 2] = np.inf
        def batch(ids, data):
            self.assertEqual(ids, (2, 18))
            return data
        r = object.__new__(ResponseSession)
        r._execution_mode = 'performance'
        r.context = NS(group=SolverGroup('matter', (0, 1), points), is_leader=True,
                       solver_comm=NS(size=2, rank=0, Reduce=reduce))
        r._group_factories = {'batch': NS(step_group=batch)}
        r.bindings = dict.fromkeys(points, NS(key='batch', backend=NS(batch_updates=True, reduction='sum')))
        r.bindings[9] = NS(key='single', backend=NS(reduction='leader'))
        r._adapters = {p: NS(step=lambda v: v) for p in points}
        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum'))}):
            with self.assertRaisesRegex(InputError, 'point=18 nonfinite reduced current'):
                r._material_update(np.ones((3, 3)), None, field_packets=False, fail_fast=True)

    def test_interleaved_sum_only_to_leader(self):
        points = (1, 2, 3, 9, 17, 18, 31)
        inputs = np.repeat(np.array(points, dtype=float)[:, None], 3, axis=1)
        for size in (1, 3):
            domain = Domain(size)
            def worker(rank):
                comm = domain.endpoint(rank)
                calls = []
                def reduce(data, result, op, root):
                    self.assertEqual((op, root), ('sum', 0))
                    self.assertEqual(result is None, rank != 0)
                    calls.append(data.nbytes)
                    domain.values[rank] = data.copy()
                    domain.sync.wait()
                    if not rank:
                        result[:] = np.sum(domain.values, axis=0)
                    domain.sync.wait()
                comm.Reduce = reduce
                comm.Allreduce = lambda *a, **k: self.fail('unexpected Allreduce')
                r = object.__new__(ResponseSession)
                r._execution_mode = 'performance'
                r.context = NS(group=SolverGroup('matter', tuple(range(size)), points),
                               solver_comm=comm, is_leader=not rank)
                r.bindings = {p: NS(backend=NS(reduction='leader' if i % 2 else 'sum'))
                              for i, p in enumerate(points)}
                r._adapters = dict.fromkeys(points, NS(step=lambda value: value + rank))
                result, error, origin = r._material_update(inputs, None, field_packets=False, fail_fast=True)
                self.assertEqual((error, origin), (None, None))
                self.assertEqual(calls, [96] if size > 1 else [])
                if not rank:
                    expected = inputs.copy()
                    expected[::2] = inputs[::2] * size + sum(range(size))
                    self.assertEqual(result.tobytes(), expected.tobytes())
            with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum'))}), ThreadPoolExecutor(size) as pool:
                list(pool.map(worker, range(size)))
            self.assertFalse(domain.trace)


class CurrentSums(unittest.TestCase):
    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum'))})
    def test_direct_current_prefix(self):
        from salmonpy import _direct_response as direct
        points = tuple(range(12))
        data = np.arange(36, dtype=float).reshape(12, 3)
        data[:, 0] = -0.
        edges = tuple((20+i, np.array([i])) for i in points)

        def run(tune, fail=False):
            sent, done, steps, refs = [], [], [], []
            class Request:
                def __init__(self, buf, dest, tag):
                    self.buf = weakref.ref(buf)
                    sent.append((dest, tag, buf.tobytes(), len(steps)))
                    refs.append(self.buf)

                def Wait(self):
                    done.append(self.buf().tobytes())
                    # Completed packets must release their storage on refill.
                    if len(done) > 1 and refs[len(done)-2]() is not None:
                        raise AssertionError('completed J buffer still retained')

            r = object.__new__(ResponseSession)
            def abort(code):
                raise RuntimeError('mock abort')
            comm = NS(Recv=lambda buf, **kw: np.copyto(buf, data), Isend=Request, Abort=abort)
            r.context = NS(group=SolverGroup('matter', (0,), points), is_leader=True, closed=False,
                           solver_comm=NS(rank=0, size=1), _error_comm=comm)
            r._execution_mode = 'performance'
            r._direct_enabled = True
            r._direct_routes = direct.Routes(((20, np.arange(12)),), edges, (), (), row_count=len(points))
            if tune:
                r._direct_routes.plan_current_prefix()
            r._response_phase = r._field_contracts = None
            r._measurements = _Measurements()
            r.closed = r.failed = False
            r.step_index = 0
            r._A = np.zeros_like(data)
            r.bindings = dict.fromkeys(points, NS(backend=NS(reduction='sum')))
            def step(value):
                steps.append(len(steps))
                if fail and len(steps) == 3:
                    raise ValueError('late failure')
                return value
            r._adapters = dict.fromkeys(points, NS(step=step))
            if fail:
                with patch('sys.stderr'), self.assertRaisesRegex(RuntimeError, 'mock abort'):
                    r._step_from_field(None, None)
                self.assertEqual((len(sent), done, r.step_index, r.failed), (2, [], 0, True))
                return
            r._step_from_field(None, None)
            self.assertEqual(done, [row.tobytes() for row in data])
            self.assertEqual(r._A.tobytes(), data.tobytes())
            return sent

        baseline, early = run(False), run(True)
        self.assertEqual([x[:3] for x in baseline], [x[:3] for x in early])
        self.assertEqual([x[3] for x in baseline], [12]*12)
        self.assertEqual([x[3] for x in early], list(range(1, 9))+[12]*4)
        run(True, fail=True)

    def test_overlap(self):
        import weakref
        from salmonpy import material_response
        points = (3, 4, 7, 10, 55, 73, 81, 91)
        domain = Domain(3)
        inputs = np.repeat(np.asarray(points, float)[:, None], 3, axis=1)

        def worker(rank):
            comm = domain.endpoint(rank)
            r = object.__new__(ResponseSession)
            r.context = NS(group=SolverGroup('matter', (0, 1, 2), points),
                           solver_comm=comm, is_leader=rank == 0)
            r._execution_mode = 'performance'
            r.bindings = {p: NS(backend=NS(reduction='leader' if p in (4, 55, 91) else 'sum'))
                          for p in points}
            order, calls, waits = [], [], []

            def step(value):
                order.append(int(value[0]))
                return value + rank

            def post(data, result, op, root):
                self.assertEqual((op, root, result is None), ('sum', 0, rank != 0))
                calls.append((len(order), data.nbytes))
                send = weakref.ref(data)
                recv = weakref.ref(result) if rank == 0 else None
                ready = len(order) + 2

                def complete():
                    parts = comm.allgather(send().copy())
                    if recv:
                        recv()[:] = np.sum(parts, axis=0)

                def test():
                    if len(order) < ready:
                        return False
                    complete()
                    return True

                def wait():
                    waits.append(ready - len(order))
                    complete()

                return NS(Test=test, Wait=wait)

            comm.Reduce = lambda *args, **kw: post(*args, **kw).Wait()
            r._adapters = dict.fromkeys(points, NS(step=step))
            def run():
                result, error, origin = r._material_update(inputs, None, field_packets=False, fail_fast=True)
                self.assertEqual((error, origin), (None, None))
                self.assertEqual(order, list(points))
                self.assertIsNone(getattr(r, '_inflight_current_sum', None))
                return result

            baseline = run()
            self.assertEqual(waits, [2, 2])
            self.assertEqual(calls, [(4, 72), (8, 48)])
            waits.clear()
            calls.clear()
            order.clear()
            comm.Ireduce = post
            np.testing.assert_array_equal(run(), baseline)
            self.assertEqual(calls, [(4, 72), (7, 48)])
            self.assertEqual(waits, [1])

            # The first SUM is still pending when its last input row is
            # produced. A later progress poll publishes it after callback six.
            order.clear()
            sent = []
            def send(buf, dest, tag):
                sent.append((len(order), dest, tag, buf.tobytes()))
                return NS()
            r.context._error_comm = NS(Isend=send)
            selected = np.array([3, 0])
            early = (((3, 20, selected),), []) if rank == 0 else None
            result, _, _ = r._material_update(inputs, None, field_packets=False,
                                               fail_fast=True, early=early)
            np.testing.assert_array_equal(result, baseline)
            expected = [(6, 20, 27104, baseline[selected].tobytes())] if rank == 0 else []
            self.assertEqual(sent, expected)

        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum'))}), patch.object(
                material_response, '_CURRENT_SUM_ROWS', 3), ThreadPoolExecutor(3) as pool:
            list(pool.map(worker, range(3)))

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum'))})
    def test_large_interleaved_single_ireduce(self):
        points = tuple(range(2050))
        values = np.arange(3*len(points), dtype=float).reshape(-1, 3)
        calls = []
        def post(data, result, op, root):
            self.assertEqual((op, root, data.dtype, data.flags.c_contiguous),
                             ('sum', 0, np.float64, True))
            calls.append(data.shape)
            self.assertEqual(data.tobytes(), values[::2].tobytes())
            result[:] = 2*data
            return NS(Test=lambda: True)
        session = object.__new__(ResponseSession)
        session._execution_mode = 'performance'
        session.context = NS(group=SolverGroup('matter', (0, 1), points), is_leader=True,
                             solver_comm=NS(size=2, rank=0, Ireduce=post, Reduce=self.fail))
        session.bindings = {p: NS(backend=NS(reduction='leader' if p%2 else 'sum')) for p in points}
        session._adapters = dict.fromkeys(points, NS(step=lambda v: v))
        result, error, origin = session._material_update(values, None, field_packets=False, fail_fast=True)
        self.assertEqual((error, origin), (None, None))
        self.assertEqual(calls, [(1025, 3)])
        expected = values.copy()
        expected[::2] *= 2
        self.assertEqual(result.tobytes(), expected.tobytes())

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum'))})
    def test_whole_batch_sum_matches_row_path(self):
        points = (2, 3, 5, 7, 8, 11, 13, 16)
        values = np.arange(48., dtype=float).reshape(8, 6)[:, ::2]
        domain = Domain(3)
        def worker(rank):
            comm = domain.endpoint(rank)
            calls = []
            def reduce(data, result, op, root):
                calls.append((op, root, data.shape, data.tobytes()))
                parts = comm.allgather(data.copy())
                if rank == root:
                    result[:] = (parts[0]+parts[1])+parts[2]
            comm.Reduce = reduce
            comm.Ireduce = self.fail
            r = object.__new__(ResponseSession)
            r.context = NS(group=SolverGroup('matter', (0, 1, 2), points),
                           solver_comm=comm, is_leader=rank == 0)
            r._execution_mode = 'performance'
            scratch = np.zeros((3, len(points)))
            def batch(ids, a):
                self.assertEqual(ids, points)
                self.assertFalse(np.shares_memory(a, values))
                scratch[:] = a.T + (1e16, -1e16, 1.)[rank]
                a[:] = -1
                return scratch.T
            r._group_factories = {'batch': NS(step_group=batch)}
            backend = NS(batch_updates=True, reduction='sum')
            def run(shared):
                binding = NS(key='batch', backend=backend)
                # Equivalent distinct objects force the general dispatch path.
                r.bindings = {p: binding if shared else NS(key='batch', backend=backend) for p in points}
                r._adapters = {p: NS() for p in points}
                out, error, _ = r._material_update(values, None, field_packets=False, fail_fast=True)
                self.assertIsNone(error)
                scratch.fill(np.nan)
                self.assertFalse(np.shares_memory(out, scratch))
                for i, p in enumerate(points):
                    self.assertEqual(r._adapters[p].A.tobytes(), values[i].tobytes())
                    self.assertFalse(np.shares_memory(r._adapters[p].A, values))
                return out.tobytes()
            self.assertEqual(run(False), run(True))
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], calls[1])
            self.assertEqual(calls[0][:3], ('sum', 0, (8, 3)))
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(worker, range(3)))

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum'))})
    def test_whole_batch_validation(self):
        from salmonpy.errors import InputError
        points = (7, 12, 18)
        r = object.__new__(ResponseSession)
        r.context = NS(group=SolverGroup('matter', (0,), points), is_leader=True,
                       solver_comm=NS(size=1, rank=0, Reduce=self.fail))
        r._execution_mode = 'performance'
        r.bindings = dict.fromkeys(points, NS(key='batch', backend=NS(batch_updates=True, reduction='sum')))
        r._adapters = {p: NS() for p in points}
        values = np.arange(9.).reshape(3, 3)
        def run(raw):
            r._group_factories = {'batch': NS(step_group=lambda ids, a: raw)}
            return r._material_update(values, None, field_packets=False, fail_fast=True)[0]
        for invalid in (values[:1], np.full_like(values, np.inf), np.full_like(values, np.nan)):
            with self.assertRaisesRegex(InputError, 'point=7 .*finite physical currents'):
                run(invalid)
        finite = np.isfinite
        with patch.object(np, 'isfinite', wraps=finite) as check:
            out = run(values)
            self.assertEqual(check.call_count, 1)
        self.assertEqual(out.tobytes(), values.tobytes())

    def test_progress_during_trailing_work(self):
        # This MPI double makes progress only inside Test/Wait. Use the same
        # reduction order and payload for the deferred and polling schedules.
        in_place = object()
        points = (3, 4, 5, 7, 8, 9, 11, 13, 21, 31)
        inputs = np.arange(30, dtype=float).reshape(-1, 3)
        domain = Domain(3)

        def worker(rank):
            comm = domain.endpoint(rank)
            r = object.__new__(ResponseSession)
            r.context = NS(group=SolverGroup('matter', (0, 1, 2), points),
                           solver_comm=comm, is_leader=rank == 0)
            r._execution_mode = 'performance'
            r.bindings = {p: NS(backend=NS(reduction='sum' if i < 2 else 'leader'))
                          for i, p in enumerate(points)}
            order, polls, waits, calls = [], [], [], []
            ready_after = 3
            def step(value):
                order.append(int(value[0]//3))
                return value + (1e16, -1e16, 1.)[rank]
            r._adapters = dict.fromkeys(points, NS(step=step))
            def post(data, result, op, root):
                source = result if data is in_place else data
                calls.append((op, root, source.nbytes))
                original = source.copy()
                def finish():
                    self.assertEqual(source.tobytes(), original.tobytes())
                    parts = comm.allgather(original)
                    if result is not None:
                        result[:] = (parts[0]+parts[1])+parts[2]
                def test():
                    polls.append(len(order))
                    if len(polls) < ready_after:
                        return False
                    finish()
                    return True
                def wait():
                    waits.append(len(order))
                    finish()
                return NS(Test=test, Wait=wait)
            # Replay the former schedule: start at row two, test only at the end.
            baseline = np.zeros_like(inputs)
            for i, row in enumerate(inputs):
                value = step(row)
                if rank == 0 or i < 2:
                    baseline[i] = value
                if i == 1:
                    request = post(in_place if rank == 0 else baseline[:2],
                                   baseline[:2] if rank == 0 else None, 'sum', 0)
            if not request.Test():
                request.Wait()
            self.assertEqual(waits, [len(points)])
            self.assertEqual(calls, [('sum', 0, 48)])
            for events in (calls, order, polls, waits):
                events.clear()

            comm.Ireduce = post
            comm.Reduce = self.fail
            result, error, _ = r._material_update(inputs, None, field_packets=False, fail_fast=True)
            self.assertEqual(result.tobytes(), baseline.tobytes())
            self.assertIsNone(error)
            self.assertEqual(order, list(range(len(points))))
            self.assertEqual(calls, [('sum', 0, 48)])
            self.assertEqual(polls, [3, 4, 6])
            self.assertEqual(waits, [])
            self.assertIsNone(r._inflight_current_sum)

            # With eight trailing callbacks the old 1,2,4,... schedule
            # reached its fourth Test at drain and had to block there.
            ready_after = 5
            for events in (calls, order, polls, waits):
                events.clear()
            replay = np.zeros_like(inputs)
            for i, row in enumerate(inputs):
                value = step(row)
                if rank == 0 or i < 2:
                    replay[i] = value
                if i == 1:
                    request = post(in_place if rank == 0 else replay[:2],
                                   replay[:2] if rank == 0 else None, 'sum', 0)
                if i in (2, 3, 5):
                    self.assertFalse(request.Test())
            if not request.Test():
                request.Wait()
            self.assertEqual(polls, [3, 4, 6, 10])
            self.assertEqual(waits, [10])
            self.assertEqual(replay.tobytes(), baseline.tobytes())

            for events in (calls, order, polls, waits):
                events.clear()
            result, error, _ = r._material_update(inputs, None, field_packets=False, fail_fast=True)
            self.assertIsNone(error)
            self.assertEqual(result.tobytes(), replay.tobytes())
            self.assertEqual(order, list(range(len(points))))
            self.assertEqual(calls, [('sum', 0, 48)])
            self.assertEqual(polls, [3, 4, 6, 9, 10])
            self.assertEqual(waits, [])
            self.assertIsNone(r._inflight_current_sum)
            if rank == 0:
                expected = inputs + 1e16
                expected[:2] = ((inputs[:2]+1e16)+(inputs[:2]-1e16))+(inputs[:2]+1.)
                self.assertEqual(result.tobytes(), expected.tobytes())

        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum', IN_PLACE=in_place))}), \
                ThreadPoolExecutor(3) as pool:
            list(pool.map(worker, range(3)))

    def test_progress_before_next_sum_block(self):
        from salmonpy import material_response
        points = tuple(range(17))
        domain = Domain(3)
        values = np.arange(51, dtype=float).reshape(-1, 3)
        in_place = object()

        def worker(rank):
            comm = domain.endpoint(rank)
            session = object.__new__(ResponseSession)
            session.context = NS(group=SolverGroup('matter', (0, 1, 2), points),
                                 solver_comm=comm, is_leader=rank == 0)
            session._execution_mode = 'performance'
            session.bindings = dict.fromkeys(points, NS(backend=NS(reduction='sum')))
            order, calls, polls, waits = [], [], [], []

            def step(row):
                order.append(int(row[0] // 3))
                return row + (1e16, -1e16, 1.)[rank]

            def post(data, result, op, root):
                source = result if data is in_place else data
                calls.append((len(order), source.nbytes, op, root))
                snapshot = source.copy()
                first = len(calls) == 1

                def finish():
                    self.assertEqual(source.tobytes(), snapshot.tobytes())
                    parts = comm.allgather(snapshot)
                    if result is not None:
                        result[:] = (parts[0] + parts[1]) + parts[2]

                def test():
                    if first:
                        polls.append(len(order))
                        if len(polls) < 5:
                            return False
                    finish()
                    return True

                def wait():
                    waits.append(len(order))
                    finish()

                return NS(Test=test, Wait=wait)

            session._adapters = dict.fromkeys(points, NS(step=step))
            comm.Ireduce = post
            comm.Reduce = lambda *args, **kwargs: post(*args, **kwargs).Wait()
            result, error, _ = session._material_update(
                values, None, field_packets=False, fail_fast=True)
            self.assertIsNone(error)
            self.assertEqual(order, list(points))
            self.assertEqual(calls, [(8, 192, 'sum', 0), (16, 192, 'sum', 0), (17, 24, 'sum', 0)])
            self.assertEqual(polls, [9, 10, 12, 15, 16])
            self.assertEqual(waits, [17])  # Only the final blocking Reduce.
            self.assertIsNone(session._inflight_current_sum)
            expected = values + (1e16, -1e16, 1.)[rank]
            if rank == 0:
                expected = ((values + 1e16) + (values - 1e16)) + (values + 1.)
            self.assertEqual(result.tobytes(), expected.tobytes())

            # Seven remaining SUM rows followed by two leader-only rows.
            for events in (order, calls, polls, waits):
                events.clear()
            session.bindings = {p: NS(backend=NS(reduction='sum' if p < 15 else 'leader'))
                                for p in points}
            result, error, _ = session._material_update(
                values, None, field_packets=False, fail_fast=True)
            self.assertIsNone(error)
            self.assertEqual(order, list(points))
            self.assertEqual(calls, [(8, 192, 'sum', 0), (15, 168, 'sum', 0)])
            self.assertEqual(polls, [9, 10, 12, 14, 15])
            self.assertEqual(waits, [])
            self.assertIsNone(session._inflight_current_sum)
            expected[15:] = values[15:] + 1e16 if rank == 0 else 0.
            self.assertEqual(result.tobytes(), expected.tobytes())

        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum', IN_PLACE=in_place))}), \
                patch.object(material_response, '_CURRENT_SUM_ROWS', 8), ThreadPoolExecutor(3) as pool:
            list(pool.map(worker, range(3)))

    def test_early_progress_failure_stops_trailing_callbacks(self):
        from salmonpy.errors import InputError
        points = (40, 41, 42, 43)
        for broken in (False, True):
            seen = []
            r = object.__new__(ResponseSession)
            r._execution_mode = 'performance'
            def post(data, result, op, root):
                def test():
                    if broken:
                        raise RuntimeError('progress failed')
                    result[:] = np.inf
                    return True
                return NS(Test=test, Wait=self.fail)
            r.context = NS(group=SolverGroup('matter', (0, 1), points), is_leader=True,
                           solver_comm=NS(rank=0, size=2, Ireduce=post))
            r.bindings = {p: NS(backend=NS(reduction='sum' if p == 40 else 'leader')) for p in points}
            r._adapters = {p: NS(step=lambda v, p=p: seen.append(p) or v) for p in points}
            with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum'))}), self.assertRaisesRegex(
                    RuntimeError if broken else InputError,
                    'progress failed' if broken else 'point=40 nonfinite reduced current'):
                r._material_update(np.ones((4, 3)), None, field_packets=False, fail_fast=True)
            self.assertEqual(seen, [40, 41])
            self.assertEqual(r._inflight_current_sum is not None, broken)

    def test_in_place_current_buffers(self):
        from salmonpy.errors import InputError
        in_place = object()
        for mixed, invalid in ((False, False), (True, False), (True, True)):
            count = 16386
            points = range(100, 100 + count*(2 if mixed else 1))
            values = np.arange(3*len(points), dtype=float).reshape(-1, 3)
            session = object.__new__(ResponseSession)
            calls = []
            def reduce(data, result, op, root):
                self.assertIs(data, in_place)
                self.assertEqual((op, root), ('sum', 0))
                self.assertTrue(result.flags.c_contiguous)
                self.assertEqual(result.shape, (count, 3))
                calls.append(result)
                def complete():
                    result[:] *= 2
                    if invalid:
                        result[16384, 2] = np.inf
                    return True
                if mixed:
                    return NS(Test=complete, Wait=self.fail)
                complete()
            comm = NS(size=2, rank=0, Reduce=self.fail if mixed else reduce, Ireduce=reduce)
            session.context = NS(group=SolverGroup('matter', (0, 1), tuple(points)),
                                 solver_comm=comm, is_leader=True)
            session._execution_mode = 'performance'
            summed, leader = (NS(backend=NS(reduction=mode)) for mode in ('sum', 'leader'))
            session.bindings = {p: leader if mixed and p%2 else summed for p in points}
            session._adapters = dict.fromkeys(points, NS(step=lambda v: v))
            with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum', IN_PLACE=in_place))}):
                if invalid:
                    with self.assertRaisesRegex(InputError, 'point=32868 nonfinite reduced current'):
                        session._material_update(values, None, field_packets=False, fail_fast=True)
                else:
                    result, error, origin = session._material_update(
                        values, None, field_packets=False, fail_fast=True)
                    self.assertEqual((error, origin), (None, None))
                    self.assertEqual(np.shares_memory(calls[0], result), not mixed)
                    expected = values.copy()
                    expected[::2 if mixed else 1] *= 2
                    self.assertEqual(result.tobytes(), expected.tobytes())
            self.assertEqual(len(calls), 1)

    def test_overlap_failure(self):
        from salmonpy.errors import InputError
        points = (4, 10, 73, 91)
        def post(data, result, op, root):
            result[:] = data
            result[1, 0] = np.inf
            return NS(Test=lambda: True, Wait=lambda: self.fail('unexpected wait'))

        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum'))}):
            for fail in (False, True):
                r = object.__new__(ResponseSession)
                r.context = NS(group=SolverGroup('matter', (0, 1), points), is_leader=True,
                               solver_comm=NS(rank=0, size=2, Ireduce=post))
                r._execution_mode = 'performance'
                r.bindings = {p: NS(backend=NS(reduction='sum' if p in (4, 73) else 'leader'))
                              for p in points}
                r._adapters = dict.fromkeys(points, NS(step=lambda v: v))
                inputs = np.ones((4, 3))
                if fail:
                    inputs[-1] = np.nan
                reason = 'point=91 .*finite physical' if fail else 'point=73 nonfinite reduced'
                with self.assertRaisesRegex(InputError, reason):
                    r._material_update(inputs, None, field_packets=False, fail_fast=True)
                self.assertEqual(r._inflight_current_sum is not None, fail)

    def test_reduced_failure_beyond_old_block_boundary(self):
        from salmonpy.errors import InputError
        calls = []

        def reduce(data, result, op):
            calls.append(data.shape)
            result[:] = data
            result[1025, 2] = np.inf

        points = tuple(range(2000, 3027))
        r = object.__new__(ResponseSession)
        r._execution_mode = 'performance'
        r.context = NS(group=SolverGroup('matter', (0, 1), points), is_leader=True,
                       solver_comm=NS(rank=0, size=2, Allreduce=reduce))
        r.bindings = dict.fromkeys(points, NS(backend=NS(reduction='sum')))
        r._adapters = dict.fromkeys(points, NS(step=lambda value: value))
        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum'))}):
            with self.assertRaisesRegex(InputError, 'point=3025 nonfinite reduced current'):
                r._material_update(np.ones((len(points), 3)), None, field_packets=False, fail_fast=True)
        self.assertEqual(calls, [(1027, 3)])

    def test_mixed_runs(self):
        from salmonpy import material_response
        points = (91, 4, 73, 10, 55, 81, 7, 3)
        group = SolverGroup('matter', (0, 1, 2), points)
        domain = Domain(3)

        def worker(rank):
            comm = domain.endpoint(rank)
            calls, order = [], []
            scratch = np.empty(3)

            def reduce(data, result, op):
                self.assertEqual(op, 'sum')
                calls.append(data.shape)
                result[:] = np.sum(comm.allgather(data.copy()), axis=0)

            def step(value):
                order.append(int(value[0]))
                scratch[:] = value + rank
                return scratch

            comm.Allreduce = reduce
            r = object.__new__(ResponseSession)
            r.context = NS(group=group, solver_comm=comm, is_leader=rank == 0)
            r.bindings = {p: NS(backend=NS(reduction='leader' if p == 55 else 'sum')) for p in points}
            r._adapters = {p: NS(step=step) for p in points}
            inputs = np.repeat(np.array(points, dtype=float)[:, None], 3, axis=1)
            expected = 3 * inputs + 3
            expected[4] = inputs[4] if rank == 0 else 0
            for mode, fast in [('performance', True), ('checked', False), ('performance', False)]:
                r._execution_mode = mode
                calls.clear()
                order.clear()
                result, error, origin = r._material_update(inputs, None, field_packets=False, fail_fast=fast)
                self.assertEqual((error, origin), (None, None))
                np.testing.assert_array_equal(result, expected)
                self.assertEqual(order, list(points))
                self.assertEqual(calls, [(3, 3), (3, 3), (1, 3)] if fast else [(3,)] * 7)

        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum'))}), \
                patch.object(material_response, '_CURRENT_SUM_ROWS', 3), ThreadPoolExecutor(3) as pool:
            list(pool.map(worker, range(3)))


class AbortTests(unittest.TestCase):
    def check_abort(self, reason, *, field=False, sum_failure=False):
        from io import StringIO
        class Aborted(Exception):
            pass
        stderr = StringIO()
        events = []

        def abort(code):
            events.append((code, stderr.getvalue()))
            raise Aborted

        def reduce(data, result, op):
            self.assertTrue(sum_failure)
            self.assertEqual(op, 'sum')
            result[:] = np.inf

        group = (SolverGroup('field', (8, 6), role='field') if field
                 else SolverGroup('matter', (8, 6), (42,)))
        r = object.__new__(ResponseSession)
        r.context = NS(group=group, is_leader=False, closed=False,
                       solver_comm=NS(rank=1, size=2, Bcast=lambda buf, root: buf.fill(1),
                                      Allreduce=reduce),
                       _error_comm=NS(Abort=abort))
        r._execution_mode = 'performance'
        r._direct_enabled = True
        r._direct_routes = None
        r._response_phase = r._field_contracts = None
        r._measurements = _Measurements()
        r.closed = r.failed = False
        r.step_index = 47
        r._A = np.zeros((1, 3))
        r.bindings = {42: NS(backend=NS(reduction='sum'))}
        def update(value):
            if reason == 'backend':
                raise RuntimeError(reason)
            return [1., 2., 3. if sum_failure else np.nan]
        r._adapters = {42: NS(step=update)}
        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum'))}), patch('sys.stderr', stderr):
            with self.assertRaises(Aborted):
                r._step_from_field(np.full((1, 3), np.nan) if field else None,
                                   'upstream' if reason == 'upstream' else None)
        self.assertTrue(r.failed)
        self.assertEqual(r.step_index, 47)
        self.assertEqual(events, [(1, stderr.getvalue())])
        self.assertIn('rank=6', stderr.getvalue())
        self.assertIn('step=48', stderr.getvalue())
        self.assertIn(reason, stderr.getvalue())
        if not field:
            self.assertIn('point=42', stderr.getvalue())

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM='sum', IN_PLACE=object()))})
    def test_tree_abort_before_publication(self):
        from io import StringIO
        from salmonpy._direct_response import _MaterialTree
        class Aborted(Exception):
            pass
        for fault in ('peer A', 'local A', 'invalid A', 'local J', 'overflow', 'peer J', 'invalid J'):
            with self.subTest(fault=fault):
                events = []
                stderr = StringIO()
                rank = 0 if fault == 'invalid J' else 2
                def abort(code):
                    events.append(('abort', code))
                    raise Aborted
                def endpoint(scope):
                    def broadcast(buf, root):
                        events.append(scope+' A')
                        if fault == events[-1]:
                            raise RuntimeError(fault)
                        buf.fill(1.)
                        if fault == 'invalid A' and scope == 'local':
                            buf[-1, 2] = np.nan
                    def reduce(send, out, op, root):
                        events.append(scope+' J')
                        if fault == events[-1]:
                            raise RuntimeError(fault)
                        if scope == 'local' and fault == 'overflow':
                            with np.errstate(over='ignore'):
                                out[-1, 1] = np.float64(np.finfo(float).max)*2
                        if scope == 'peer' and fault == 'invalid J':
                            out[-1, 2] = -np.inf
                    return NS(rank=0 if scope == 'local' else rank//2, size=2,
                              Bcast=broadcast, Reduce=reduce)
                group = SolverGroup('matter', (8, 6, 9, 5), (10, 42))
                r = object.__new__(ResponseSession)
                r.context = NS(group=group, is_leader=not rank, closed=False,
                               solver_comm=NS(rank=rank, size=4), _error_comm=NS(Abort=abort))
                tree = r._current_tree = r._material_tree = _MaterialTree()
                tree.rank, tree.size = rank, 4
                tree.local, tree.peers = endpoint('local'), endpoint('peer')
                r._execution_mode = 'performance'
                r._direct_enabled = True
                r._direct_routes = NS(drives=())
                r._response_phase = r._field_contracts = None
                r._measurements = _Measurements()
                r.closed = r.failed = False
                r.step_index = 47
                r._A = np.zeros((2, 3))
                r.bindings = dict.fromkeys(group.point_ids, NS(backend=NS(reduction='sum')))
                def update(value):
                    events.append('callback')
                    return np.ones(3)
                r._adapters = dict.fromkeys(group.point_ids, NS(step=update))
                with patch('sys.stderr', stderr), self.assertRaises(Aborted):
                    r._step_from_field(None, None)
                self.assertTrue(r.failed)
                self.assertEqual(r.step_index, 47)
                self.assertFalse(r._A.any())
                self.assertEqual(events[-1], ('abort', 1))
                self.assertEqual(events.count(('abort', 1)), 1)
                diagnostic = stderr.getvalue()
                self.assertIn(f'rank={group.ranks[rank]} group=matter step=48', diagnostic)
                if fault.endswith(' A'):
                    self.assertNotIn('callback', events)
                if fault in ('local J', 'overflow'):
                    self.assertNotIn('peer J', events)
                if fault in ('invalid A', 'overflow', 'invalid J'):
                    self.assertIn('point=42 nonfinite', diagnostic)
                else:
                    self.assertIn(fault, diagnostic)

    def test_local_abort_before_any_vote(self):
        self.check_abort('upstream', field=True)
        self.check_abort('finite A', field=True)
        self.check_abort('backend')
        self.check_abort('finite physical')
        self.check_abort('nonfinite reduced', sum_failure=True)

    def test_packet_failure_before_collective_h(self):
        from io import StringIO
        from salmonpy.coupled import PacketCoupledStepper
        r = object.__new__(ResponseSession)
        r._execution_mode = 'performance'
        r.closed = r.failed = False
        r.step_index = 2
        events = []
        r.context = NS(group=SolverGroup('field', (3,), role='field'),
                       solver_comm=NS(rank=0), _error_comm=NS(Abort=events.append))
        stepper = object.__new__(PacketCoupledStepper)
        stepper.response = r
        stepper._merge_response_admission = True
        stepper.step_index = 2
        stepper.timing = {'needs_H': True}
        stepper.J = None
        def fail_sample():
            raise ValueError('sample rejected')
        stepper.field = NS(closed=False, failed=False, step_index=2, capacity=4,
                           native=NS(_live=lambda: None), advance=lambda j: None,
                           sample_fields=fail_sample,
                           sample_magnetic_field=lambda: events.append('unexpected H'))
        stderr = StringIO()
        with patch('sys.stderr', stderr), self.assertRaisesRegex(RuntimeError, 'MPI_Abort returned'):
            stepper.step()
        self.assertEqual(events, [1])
        self.assertIn('sample rejected', stderr.getvalue())
        self.assertTrue(r.failed)
