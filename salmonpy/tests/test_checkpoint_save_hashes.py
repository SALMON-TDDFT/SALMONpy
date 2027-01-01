"""Synthetic direct-save shards only. No MPI library, solver or restoration."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import local
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from salmonpy import _coupled_checkpoint as cp
from salmonpy.checkpointing import CheckpointCapability
from salmonpy.distributed import ParallelPlan, SolverGroup
from salmonpy.errors import RuntimeFailure
from test_direct_response import Domain


class DetachedSamples(unittest.TestCase):
    def test_segment(self):
        from salmonpy._checkpoint_frames import AnalysisHistory, analysis_samples
        with TemporaryDirectory() as folder:
            for rank, options in enumerate((dict(on_save=True), dict(interval_steps=2), dict(record=False))):
                samples = AnalysisHistory(folder, rank=rank, rows=[3], **options)
                samples.seed_history(None, 100)
                values = np.array([[-0., 1., 2.]])
                frame = {k: values for k in samples.keys}
                frame.update(dict.fromkeys(samples.clocks, 1.0))
                self.assertEqual(samples.needs_frame(101), rank == 0)
                self.assertEqual(samples.needs_frame(102), rank != 2)
                samples.capture(101, frame if samples.needs_frame(101) else None)
                self.assertFalse(samples.path.exists())
                if rank != 2:
                    with self.assertRaisesRegex(ValueError, 'missing analysis frame'):
                        samples.capture(102, None)
                samples.capture(102, frame if samples.needs_frame(102) else None)
                samples.prepare_save(102)
                samples.prepare_save(102)
                samples.close()
                self.assertEqual((len(samples), samples.sample_steps, samples.accepted), (0, [], 102))
                if rank == 2:
                    self.assertFalse(samples.path.exists())
                    continue
                [(step, ids, actual)] = analysis_samples(samples.path)
                self.assertEqual((step, ids), (102, (3,)))
                for key in samples.keys:
                    self.assertEqual(actual[key].tobytes(), values.tobytes())
                with samples.path.open('ab') as stream:
                    stream.write(b'x')
                with self.assertRaisesRegex(ValueError, 'damaged'):
                    list(analysis_samples(samples.path))

    def test_only_endpoint_accessed(self):
        from salmonpy.fdtd import FDTDState
        class Rows:
            def __len__(self):
                return 1000001
            def __getitem__(self, index):
                if index != -1:
                    raise AssertionError('read earlier observation')
                return 7
        state = NS(step_number=1000000, _histories=[Rows() for _ in range(4)])
        self.assertEqual(FDTDState._checkpoint_rows(state, True), [[7]]*4)


class CompactCouplingRecords(unittest.TestCase):
    def test_material_rows_and_invalid_records(self):
        context = NS(plan=NS(point_ids=(5, 10, 20, 30, 40)), group=NS(point_ids=(10, 40)))
        values = np.arange(6.).reshape(2, 3)
        response = NS(context=context, _local_rows=np.array([1, 4]), _A=values)
        coupled = NS(response=response, J=values + 10, field=None, step_index=2)
        data, _ = cp._coupling_record(coupled, False)
        self.assertEqual(data['coupling_rows'], [1, 4])
        self.assertEqual(len(data['J']), 2)
        checked = json.loads(json.dumps(data))
        cp._check_coupling_vectors(checked, response, 5, repartition=True)
        self.assertEqual(cp._point_offsets(response, checked), {10: 0, 40: 1})
        for name, expected in (('J', coupled.J), ('response_A', values)):
            np.testing.assert_array_equal(cp._material_values(response, checked, checked[name]), expected)
            for invalid in ([], [[1., 2., 3.]], [[0.] * 3, [1., np.inf, 2.]], [[np.nan] * 3] * 2):
                with self.assertRaisesRegex(ValueError, 'coupling arrays'):
                    cp._check_coupling_vectors({**data, name: invalid}, response, 5)
        for rows in ([4, 1], [1, 1], [1], [1, 5], [True, 4], None):
            with self.assertRaisesRegex(ValueError, 'coupling rows'):
                cp._check_coupling_vectors(dict(data, coupling_rows=rows), response, 5)
        dense = np.arange(15.).reshape(5, 3)
        legacy = dict(J=dense.tolist(), response_A=dense.tolist())
        cp._check_coupling_vectors(legacy, response, 5)
        np.testing.assert_array_equal(cp._material_values(response, legacy, legacy['J']), dense[[1, 4]])

    def test_shared_empty_and_portable_field_rows(self):
        owners = ([1], [0, 1, 2], [])
        full = np.arange(9.).reshape(3, 3)
        for repartition, coordinate in ((False, False), (True, False), (False, True), (True, True)):
            domain = Domain(3)
            def worker(rank):
                rows = np.array(owners[rank], dtype=np.intp)
                context = NS(plan=NS(point_ids=(10, 20, 30)), is_leader=rank == 0,
                             solver_comm=domain.endpoint(rank))
                comm = context.solver_comm
                comm.gather = comm.allgather = lambda *a, **kw: self.fail('field history gather')
                primary = np.array(([0], [0, 2], [])[rank], dtype=np.intp)
                response = NS(context=context, _owned_rows=rows, _A=full[rows],
                              _direct_routes=NS(drives=[(9, primary)]))
                field = NS(_port_peers=(), current_rows=rows, A=full[rows]+40, E=full[rows]+50)
                if coordinate:
                    field.checkpoint_protocol = 'salmonpy.direct-state/1'
                    field._tiled = True
                coupled = NS(response=response, field=field, J=full[rows]+10, step_index=2,
                             _initial_E=full[rows]+20, _previous_J=full[rows]+30,
                             export_history=lambda: dict(step=2, field_owner=True, current_rows=rows.tolist(),
                                                         initial_E=(full[rows]+20).tolist(),
                                                         J_preceding=(full[rows]+30).tolist()))
                data, arrays = cp._coupling_record(coupled, repartition)
                data = json.loads(json.dumps(data))
                expected = full[rows]
                self.assertEqual(data['coupling_rows'], rows.tolist())
                self.assertEqual('field_history_shard' in data, coordinate or repartition)
                self.assertEqual(data['response_A'], expected.tolist())
                self.assertEqual(data['J'], (expected+10).tolist())
                self.assertEqual(data['scheduler_history']['J_accepted'], data['J'])
                self.assertEqual(data['scheduler_history']['initial_E'], (expected+20).tolist())
                self.assertEqual(data['scheduler_history']['J_preceding'], (expected+30).tolist())
                ports = expected
                for name, delta in (('field_A', 40), ('field_E', 50)):
                    np.testing.assert_array_equal(arrays[name], ports+delta)
                    data[name] = arrays[name].tolist()
                cp._check_field_vectors(data, field, len(full))
                np.testing.assert_array_equal(cp._accepted_port(field, data, 'field_A'), field.A)
                np.testing.assert_array_equal(cp._accepted_port(field, data, 'field_E'), field.E)
                self.assertIs(arrays['field_A'], field.A)
                self.assertIs(arrays['field_E'], field.E)
                self.assertEqual(data['field_port_rows'], rows.tolist())
                with self.assertRaisesRegex(ValueError, 'ownership'):
                    cp._check_field_vectors(dict(data, field_port_rows=[99]), field, len(full))
                for key in ('field_A', 'field_E'):
                    for bad in ([[0.0, 0.0]], [[float('nan')] * 3] * max(1, len(rows))):
                        with self.assertRaisesRegex(ValueError, 'field arrays'):
                            cp._check_field_vectors({**data, key: bad}, field, len(full))
                with self.assertRaisesRegex(ValueError, 'coupling rows'):
                    cp._check_coupling_vectors(data.copy(), response, 3, repartition=True)
                saved = json.loads(json.dumps(data))
                cp._check_coupling_vectors(data, response, 3)
                np.testing.assert_array_equal(data['J'], coupled.J)
                np.testing.assert_array_equal(data['response_A'], response._A)
                return saved
            with ThreadPoolExecutor(3) as pool:
                parts = list(pool.map(worker, range(3)))
            self.assertEqual(domain.trace, [])
            if not (coordinate or repartition):
                continue
            for target in ([2, 0], [], [1]):
                owned = np.asarray(target, dtype=np.intp)
                moved = cp._field_history_rows(iter(parts), 3, target, owned, coordinate)
                cp._check_coupling_vectors(moved, NS(_owned_rows=owned), 3)
                field = NS(_port_peers=(), current_rows=owned)
                cp._check_field_vectors(moved, field, 3)
                for key, delta in (('field_A', 40), ('field_E', 50)):
                    np.testing.assert_array_equal(cp._accepted_port(field, moved, key), full[owned]+delta)
                np.testing.assert_array_equal(moved['J'], full[owned]+10)
                np.testing.assert_array_equal(moved['response_A'], full[owned])
                history = moved['scheduler_history']
                self.assertEqual(history['current_rows'], target)
                for key, delta in (('J_accepted', 10), ('initial_E', 20), ('J_preceding', 30)):
                    self.assertEqual(history[key], (full[owned]+delta).tolist())
            def check(items):
                return cp._field_history_rows(items, 3, [1], np.array([1]), coordinate)
            with self.assertRaisesRegex(ValueError, 'coverage'):
                check(parts[:1])
            for key in ('field_A', 'field_E', 'response_A', 'initial_E', 'J_preceding'):
                broken = json.loads(json.dumps(parts))
                source = broken[0] if key in broken[0] else broken[0]['scheduler_history']
                source[key][0][0] += 1
                with self.assertRaisesRegex(ValueError, 'conflicting'):
                    check(broken)
            with self.assertRaisesRegex(ValueError, 'invalid field history shard'):
                check([dict(parts[0], step=4), *parts[1:]])


class DistributedHistoryRead(unittest.TestCase):
    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MIN='min'))})
    def simulate(self, coordinate=False, fault=None, size=4):
        from salmonpy._direct_response import partition_ports
        domain = Domain(size)
        ranks = (8, 2, 6, 5, 1)
        old = ([0, 2], [], [1, 2], [3], [0, 4])
        new = ([4, 1], [2, 3], [], [0, 2]) if size == 4 else ([0, 1, 2, 3, 4],) + ([],) * (size-1)
        full = np.arange(15.).reshape(5, 3)
        reads = []
        original = cp._read_rank_index
        thread = local()
        def tracked(root, rank):
            reads.append((thread.rank, rank))
            return original(root, rank)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank, rows in zip(ranks, old):
                if fault == 'missing' and rank == 1:
                    continue
                if fault == 'coverage' and rank == 1:
                    rows = [0]
                values = full[rows]
                history = dict(step=2, field_owner=True, current_rows=rows, J_accepted=values.tolist(),
                               initial_E=(values+4).tolist(), J_preceding=(values+5).tolist())
                record = dict(field_history_shard=1, step=2, states={}, coupling_rows=rows,
                              field_port_rows=rows, scheduler_history=history, J=values.tolist(),
                              response_A=(values+1).tolist(), field_A=(values+2).tolist(),
                              field_E=(values+3).tolist())
                if fault == 'shared' and rank == 6:
                    record['field_A'][1][0] += 1
                if fault == 'header' and rank == 8:
                    record['step'] = 3
                if fault == 'metadata' and rank == 5:
                    history['field_dt'] = 0.1
                (root / f'rank-{rank}.json').write_text(json.dumps(record), encoding='utf-8')

            def worker(rank):
                thread.rank = rank
                comm = domain.endpoint(rank)
                rows = np.asarray(new[rank], dtype=np.intp)
                field = NS(_port_peers=(), current_rows=rows, _port_layout=partition_ports(comm, rows, 5))
                field._port_layout.owners.clear()  # released after setting up step communication
                if fault:
                    with self.assertRaises((cp.InputError, ValueError)) as caught:
                        cp._read_field_history(root, ranks, comm, field, rows, 5, coordinate, 2)
                    return str(caught.exception)
                checks = {}
                data, assembled = cp._read_field_history(root, ranks, comm, field, rows, 5, coordinate, 2,
                                                         port_checks=checks)
                if coordinate:
                    from salmonpy.coordinate_coupling import _donor_range
                    self.assertEqual(list(checks), list(_donor_range(len(ranks), comm)))
                self.assertTrue(assembled)
                self.assertEqual(data['coupling_rows'], rows.tolist())
                for key, delta in (('J', 0), ('response_A', 1), ('field_A', 2), ('field_E', 3)):
                    expected = full[rows]
                    self.assertEqual(data[key], (expected+delta).tolist())
                for key, delta in (('J_accepted', 0), ('initial_E', 4), ('J_preceding', 5)):
                    self.assertEqual(data['scheduler_history'][key], (full[rows]+delta).tolist())

            with patch.object(cp, '_read_rank_index', tracked), ThreadPoolExecutor(size) as pool:
                results = list(pool.map(worker, range(size)))
            if fault:
                self.assertEqual(len(set(results)), 1)
                self.assertIn(dict(shared='conflicting', missing='rank-1.json', header='epochs',
                                   coverage='coverage', metadata='inconsistent')[fault], results[0])
            else:
                if coordinate:
                    self.assertCountEqual([source for _, source in reads], ranks)
                else:
                    self.assertCountEqual(reads, [(i % size, rank) for i, rank in enumerate(ranks)])
            self.assertTrue(all(box.empty() for box in domain.mail.values()))

    def test_one_parse_per_old_rank(self):
        for coordinate in (False, True):
            for size in (1, 4, 6):
                with self.subTest(coordinate=coordinate, size=size):
                    self.simulate(coordinate, size=size)

    def test_failures_drain_and_agree(self):
        for fault in ('missing', 'shared', 'header', 'coverage', 'metadata'):
            with self.subTest(fault=fault):
                self.simulate(fault=fault)


class SaveHashes(unittest.TestCase):
    def simulate(self, fault=None, *, native=False, packed=False, with_frames=False, incremental=None, points=(10, 12), individual=False, group_file=False, retention=None, direct=False, fail_declared=False, split=None,
                 validated=False, admission=None, slot_trace=None, shared_slots=1):
        if os.name != 'posix' and (retention or group_file or direct or cp._group_rank_records(4)
                                   or cp._field_pack_enabled(4)):
            self.skipTest('scheduled retention and shared pack writes require POSIX locking')
        plan = ParallelPlan((SolverGroup('matter', (0, 2), points),
                             SolverGroup('field', (3, 1), role='field')))
        domain = Domain(4)
        solvers = [Domain(len(group.ranks)) for group in plan.groups]
        leaders = Domain(len(plan.groups))
        thread = local()
        declarations = []
        votes = [[] for _ in range(4)]
        calls = [0] * 4
        reads = []
        scans = []
        digest = cp.digest
        spatial_calls = []
        attempts = []
        field_file = cp._field_pack_enabled(4)
        check_group = cp._ElectronicGroup.checksum
        def tracked_group(pack):
            reads.append((thread.rank, pack.path.name))
            if ((fault == 'group_corrupt' and isinstance(pack, cp._ElectronicGroup))
                    or (fault == 'field_corrupt' and isinstance(pack, cp._FieldPack))):
                with pack.path.open('r+b') as stream:
                    stream.seek(-1, 2)
                    stream.write(b'!')
            return check_group(pack)
        check_pack = cp.check_rank_pack
        def tracked_pack(path, first, size):
            reads.append((thread.rank, path.name))
            return check_pack(path, first, size)
        scandir = os.scandir

        def tracked(path):
            reads.append((thread.rank, path.name))
            if path.name == 'electronic-2.zip':
                if fault == 'read':
                    raise OSError('injected read failure')
                if fault == 'change':
                    value = digest(path)
                    path.write_bytes(b'changed while hashing')
                    return value
            return digest(path)

        def scan(path):
            if path == root.resolve():
                scans.append(thread.rank)
            return scandir(path)

        def write(path, *, restore):
            self.assertFalse(restore)
            if fault in ('middle_vote', 'last_vote', 'leader_vote'):
                attempts.append(thread.rank)
                target = 0 if fault == 'leader_vote' else 2
                if thread.rank == target and attempts.count(target) == (4 if fault == 'last_vote' else 2):
                    raise OSError('injected slot failure')
            if fault == 'simultaneous':
                attempts.append(thread.rank)
                if thread.rank in (0, 2):
                    raise OSError(f'writer {thread.rank} failed')
            if retention == 'write' and thread.rank == 2 and path.parent.name == 'checkpoint-00000002':
                if len(points) <= 2 or path.name.endswith(f'-point-{points[1]}.bin'):
                    raise OSError('injected save failure')
            if fault == 'field_missing' and thread.rank == 1:
                return
            if thread.rank == 2:
                if fault == 'extra':
                    (path.parent / 'unreported.bin').write_bytes(b'unknown')
                if fault == 'empty':
                    path.touch()
                    return
                if fault == 'missing':
                    return
                if fault == 'symlink':
                    path.symlink_to('rank-2.json')
                    return
            repeat = 65536 if path.name == 'electronic-2-point-12.bin' else 128
            path.write_bytes(path.name.encode() * repeat)

        def worker(rank):
            thread.rank = rank
            endpoint = domain.endpoint(rank)
            def is_declaration(value):
                return isinstance(value, tuple) and len(value) == 5 and isinstance(value[1], bytes)
            def gather(value, root):
                self.assertFalse(is_declaration(value))
                return endpoint.gather(value, root)
            def allgather(value):
                calls[rank] += 1
                if fault is None and retention is None:
                    if isinstance(value, tuple) and len(value) == 3 and value[0] == rank:
                        self.assertNotIn(value[1], ('field', None, *map(str, points)))
                    if isinstance(value, tuple) and len(value) == 2:
                        self.assertFalse(value[0] is False and value[1] is None)
                self.assertFalse(is_declaration(value))
                return endpoint.allgather(value)
            world = NS(rank=rank, size=domain.size, gather=gather, allgather=allgather,
                       bcast=endpoint.bcast, Exscan=endpoint.Exscan, send=endpoint.send, recv=endpoint.recv)
            def vote(flag, total):
                self.assertEqual((flag.shape, flag.dtype), ((1,), np.int64))
                votes[rank].append(int(flag[0]))
                if slot_trace is not None:
                    slot_trace.append(('world', rank))
                endpoint.Allreduce(flag, total)
            world.Allreduce = vote
            world.Barrier = lambda: self.fail('unexpected checkpoint save barrier')
            group = next(g for g in plan.groups if rank in g.ranks)
            index = plan.groups.index(group)
            representative = leaders.endpoint(index)
            def gather_reports(value, root):
                declarations.append((rank, root, isinstance(value[2], dict)))
                return representative.gather(value, root)
            context = NS(plan=plan, group=group, is_leader=rank == group.ranks[0],
                         solver_comm=solvers[index].endpoint(group.ranks.index(rank)),
                         leaders=NS(rank=index, gather=gather_reports))
            if validated:
                from salmonpy.distributed import _CheckpointLayout
                sub = context.solver_comm
                def reduce(send, recv, root):
                    if slot_trace is not None:
                        slot_trace.append(('local', rank))
                    parts = sub.gather(int(send[0]), root)
                    if sub.rank == root:
                        recv[0] = sum(parts)
                def leader_vote(send, recv):
                    self.assertTrue(context.is_leader)
                    if slot_trace is not None:
                        slot_trace.append(('leaders', rank))
                    representative.Allreduce(send, recv)
                sub.Reduce = reduce
                context.leaders.Allreduce = leader_vote
                context._validated_plan = plan
                context.group_id, context._writer_group, context.field_group = index, 0, 1
                context._checkpoint_layout = _CheckpointLayout(plan, group, index, 0, 4, len(points), len(points),
                                                               shared_slots=shared_slots)
                if fault == 'plan_swap' and rank == 2:
                    context.plan = ParallelPlan(plan.groups)
            def component(point=None):
                if native:
                    def save(path, mode):
                        self.assertEqual(mode, 0)
                        write(Path(path.decode()), restore=False)
                        return 0
                    lib = NS(sp_eh_checkpoint=save, sp_eh_spatial_checkpoint=save,
                             sp_eh_spatial_checkpoint_protocol=lambda: 1, sp_tddft_checkpoint=save)
                    if direct:
                        def stream(stem):
                            def emit(path, mode):
                                self.assertEqual(mode, 0)
                                self.assertTrue(path.startswith(b'@pipe:'))
                                name = (f'electronic-{rank}-point-{point}.bin' if point is not None
                                        else f'{stem}-{rank}.bin')
                                if stem == 'field-spatial':
                                    spatial_calls.append(rank)
                                if fault == 'empty_pipe' and stem == 'field' and rank == 1:
                                    return 0
                                raw = name.encode() * (65536 if name == 'electronic-2-point-12.bin' else 128)
                                with open('/dev/fd/'+path[6:].decode('ascii'), 'wb', buffering=0) as out:
                                    self.assertEqual(out.write(raw), len(raw))
                                return 0
                            return emit
                        for symbol, stem in [('sp_eh_checkpoint', 'field'),
                                             ('sp_eh_spatial_checkpoint', 'field-spatial'),
                                             ('sp_tddft_checkpoint', 'electronic')]:
                            setattr(lib, symbol, stream(stem))
                            setattr(lib, symbol+'_pipe', lambda: 1)
                    return NS(native=True, lib=lib, checkpoint_decomposition=(2,),
                              _call=lambda fn, *args: fn(*args), A=np.zeros(3), E=np.zeros(3))
                def payload():
                    name = f'field-{rank}.bin' if point is None else f'worker-{rank}-point-{point}.bin'
                    return name.encode()*128
                return NS(**({'_checkpoint_bytes': payload} if direct else {}),
                          checkpoint_protocol='salmonpy.direct-state/1',
                          checkpoint_capability=CheckpointCapability('mock/1', ('save',), (2,)),
                          checkpoint=write, A=np.zeros(3), E=np.zeros(3), current=np.zeros(3))
            response = NS(context=context, failed=False, _A=np.zeros((len(points), 3)),
                          states={point: component(point) for point in group.point_ids})
            coupled = NS(response=response, field=component() if group.role == 'field' else None,
                         J=np.zeros((len(points), 3)), step_index=0)
            if group.role == 'material':
                response._local_rows = np.arange(len(points))
            else:
                response._owned_rows = np.array([group.ranks.index(rank) % len(points)])
                if with_frames and len(points) > len(group.ranks):
                    response._owned_rows = np.arange(group.ranks.index(rank), len(points), len(group.ranks))
                response._direct_routes = NS(drives=[(0, np.arange(len(response._owned_rows)))])
                response._A = np.full((len(response._owned_rows), 3), float(rank))
                coupled.J = response._A + 10
                if packed:
                    coupled.field._port_peers = ()
                    coupled.field.current_rows = response._owned_rows
                    coupled.field.A, coupled.field.E = response._A + 40, response._A + 50
                    coupled.export_history = lambda: dict(step=0, field_owner=True,
                        current_rows=response._owned_rows.tolist(), initial_E=coupled.field.E.tolist(),
                        J_preceding=None)
            if native:
                coupled._prepare_history = lambda *args: self.fail('unexpected history preparation')
            if split is not None:
                from tools.model_two_level_mpi import verification_plan
                cuts = verification_plan({(300, 100): 2}, 2)[(300, 100)]
                plans = {'matter': cuts, 'field': cuts}
                if split == 'mismatch' and rank == 1:
                    plans.pop('field')
                if split == 'gap' and rank == 2:
                    plans['matter'] = [1]
                with ExitStack() as stack:
                    def save_split():
                        return cp._checkpoint(world, coupled, root, {'steps': 1}, False,
                                              [], True, native, stack, pack_cuts=plans)
                    if split in ('mismatch', 'gap'):
                        with self.assertRaises(ValueError) as caught:
                            save_split()
                        return str(caught.exception)
                    return save_split()
            if fault == 'plan_swap':
                with self.assertRaisesRegex(ValueError, 'plan replaced') as caught:
                    cp.checkpoint(world, coupled, root, {'steps': 1}, frames=[])
                self.assertFalse(root.exists())
                return str(caught.exception)
            if fault in ('frames', 'mkdir'):
                frames = None if fault == 'frames' and rank == 1 else []
                with self.assertRaises(ValueError) as caught:
                    cp.checkpoint(world, coupled, root, {'steps': 1}, frames=frames)
                self.assertFalse(response.failed)
                self.assertFalse(root.exists() if fault == 'frames' else any(root.iterdir()))
                return str(caught.exception)
            if fault == 'index':
                with self.assertRaisesRegex(RuntimeError, 'index failure') as caught:
                    cp.checkpoint(world, coupled, root, {'steps': 1}, frames=[])
                self.assertTrue(response.failed)
                return str(caught.exception)
            if fault in ('rows', 'shape'):
                if rank == 2:
                    if fault == 'rows':
                        response._local_rows = np.array([0, 0])
                    else:
                        coupled.J = np.zeros((1, 3))
                with self.assertRaisesRegex(ValueError, 'invalid checkpoint coupling') as caught:
                    cp.checkpoint(world, coupled, root, {'steps': 1}, frames=[])
                self.assertFalse(root.exists())
                return str(caught.exception)
            if fault and fault != 'frame_file':
                with self.assertRaises(RuntimeFailure) as caught:
                    cp.checkpoint(world, coupled, root, {'steps': 1}, frames=[], repartition=native)
                self.assertTrue(response.failed)
                return str(caught.exception)
            frames = []
            if with_frames:
                coupled.step_index = 1
                if coupled.field is not None:
                    frames.append(dict(field_time=1., electronic_local_time=1., electronic_field_clock=1.,
                                       E_time=1., A_over_c=response._A, E_at_points=response._A+1,
                                       J_charge=coupled.J, J_previous=coupled.J-1))
            if retention:
                from salmonpy._checkpoint_frames import CheckpointHistory
                from salmonpy.checkpointing import CheckpointSchedule
                from salmonpy.examples._field_history import _ScheduledSave, checkpoint_after_step
                import fcntl
                schedule = CheckpointSchedule(comm=endpoint, interval_steps=1)
                output = root.parent.resolve()
                first = output/'checkpoint-00000001'
                with ExitStack() as stack:
                    history = []
                    if coupled.field is not None:
                        history = CheckpointHistory(output)
                        stack.callback(history.close)
                    writer = _ScheduledSave(world, coupled, output, {'steps': 3}, history)
                    def save(step):
                        try:
                            proof = writer(step)
                        finally:
                            self.assertIsNone(writer.group_owners)
                            self.assertIsNone(writer.captured)
                        if step == 2 and rank == 2 and retention == 'remote':
                            raise OSError('late participant error')
                        if step == 2 and rank == 0 and retention == 'replace_new':
                            (output/'checkpoint-00000002'/'frames.json').write_bytes(b'changed')
                        return proof
                    for step in range(1, 4 if retention in ('ok', 'baseline') else 3):
                        thread.step = step
                        coupled.step_index = step
                        if coupled.field is not None:
                            history.append(dict(frames[0], field_time=float(step), J_charge=coupled.J+step))
                        if step == 2 and rank == 0:
                            if retention == 'extra':
                                (first/'unrelated').write_bytes(b'keep')
                            elif retention == 'reader':
                                fd = os.open(first, os.O_RDONLY | os.O_DIRECTORY)
                                stack.callback(os.close, fd)
                                fcntl.flock(fd, fcntl.LOCK_SH)
                            elif retention == 'replaced':
                                first.rename(output/'displaced')
                                first.mkdir()
                                (first/'foreign').write_bytes(b'keep')
                            elif retention == 'symlink':
                                (first/'complete.json').rename(first/'original')
                                (first/'complete.json').symlink_to(output/'unrelated')
                        if step == 2 and retention in ('remote', 'write', 'lost_stamp'):
                            with self.assertRaises(RuntimeError if fail_declared else RuntimeFailure) as caught:
                                checkpoint_after_step(schedule, step, save, retention=writer)
                            if retention == 'lost_stamp':
                                self.assertIn('stamp count differs', str(caught.exception))
                            if retention == 'write' and not direct and len(points) > 2:
                                self.assertIn('callback failure at slot 1', str(caught.exception))
                            self.assertEqual(schedule.last_saved_step, 1)
                            if rank == 0:
                                self.assertEqual(writer.latest.step, 1)
                            return
                        checkpoint_after_step(schedule, step, save,
                                              retention=None if retention == 'baseline' else writer)
                    return writer.last_cleanup_error
            if incremental:
                from salmonpy._checkpoint_frames import CheckpointHistory
                with ExitStack() as stack:
                    history = []
                    if coupled.field is not None:
                        history = CheckpointHistory(root.parent)
                        stack.callback(history.close)
                        history.append(frames[0])
                    cp.checkpoint(world, coupled, root, {'steps': 2}, frames=history)
                    coupled.step_index = 2
                    if coupled.field is not None:
                        self.assertEqual(history.published[0], 1)
                        history.append(dict(frames[0], field_time=2., J_charge=coupled.J+5))
                        if incremental == 'corrupt' and rank == 1:
                            with (root/'frames-1.bin').open('r+b') as stream:
                                stream.write(b'!')
                    domain.sync.wait()
                    if incremental == 'corrupt':
                        with self.assertRaisesRegex(RuntimeFailure, 'prefix checksum mismatch'):
                            cp.checkpoint(world, coupled, root.parent/'next', {'steps': 2}, frames=history)
                        if coupled.field is not None:
                            self.assertEqual(history.published[0], 1)
                        return
                    return cp.checkpoint(world, coupled, root.parent/'next', {'steps': 2}, frames=history)
            if fault == 'frame_file':
                with self.assertRaisesRegex(RuntimeError, 'frame write failure') as caught:
                    cp.checkpoint(world, coupled, root, {'steps': 1}, frames=frames)
                return str(caught.exception)
            return cp.checkpoint(world, coupled, root, {'steps': 1}, frames=frames, repartition=native)

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'synthetic'
            if retention:
                (root.parent/'unrelated').write_bytes(b'sentinel')
                (root.parent/'checkpoint-00000000').mkdir()
                (root.parent/'checkpoint-00000000'/'complete.json').write_bytes(b'other run')
            if fault == 'mkdir':
                root.mkdir()
            write_text = Path.write_text
            def write_index(path, *args, **kwargs):
                if fault == 'index' and path.name == 'rank-2.json':
                    raise OSError('index failure')
                return write_text(path, *args, **kwargs)
            from zipfile import ZipFile
            archive_open = ZipFile.open
            def member_open(archive, name, mode='r', **kwargs):
                if fault == 'pack' and mode == 'w' and name == 'worker-2-point-12.bin':
                    raise OSError('archive write failed')
                return archive_open(archive, name, mode, **kwargs)
            original_open = Path.open
            def open_file(path, mode='r', *args, **kwargs):
                if direct and path.name.startswith(('electronic-', 'worker-', 'field-')) and path.suffix == '.bin':
                    self.fail('unexpected state staging file')
                if fault == 'frame_file' and path.name == 'frames-1.bin' and mode == 'xb':
                    raise OSError('frame write failure')
                return original_open(path, mode, *args, **kwargs)
            with ExitStack() as mocks:
                if direct:
                    mocks.enter_context(patch.object(cp._PayloadPack, 'consume',
                                                    side_effect=AssertionError('unexpected staging')))
                    if retention == 'write' and not fail_declared:
                        pwrite = os.pwrite
                        def short_write(fd, raw, offset):
                            if (thread.rank == 2 and bytes(raw).startswith(b'worker-2-point-12.bin')
                                    and thread.step == 2):
                                return pwrite(fd, raw[:-1], offset)
                            return pwrite(fd, raw, offset)
                        mocks.enter_context(patch.object(os, 'pwrite', short_write))
                if retention:
                    mocks.enter_context(patch('salmonpy.examples._field_history.print'))
                    if retention in ('late_old', 'late_new', 'late_manifest'):
                        rename = os.rename
                        def change_after_move(src, dst, **kwargs):
                            rename(src, dst, **kwargs)
                            if dst == 'old':
                                isolated, = root.parent.glob('.retiring-*/old')
                                location = root.parent/'checkpoint-00000002' if retention == 'late_new' else isolated
                                member = 'complete.json' if retention == 'late_manifest' else 'frames.json'
                                with (location/member).open('ab') as stream:
                                    stream.write(b'changed')
                        mocks.enter_context(patch.object(os, 'rename', change_after_move))
                    if retention == 'late_slot':
                        verify = cp.verify_extent
                        def damage_slot(path, report, base, **kwargs):
                            counts = verify(path, report, base, **kwargs)
                            if report[1] == 0 and path.parent.name == 'checkpoint-00000002':
                                with path.open('r+b') as stream:
                                    stream.seek(base)
                                    stream.write(b'!')
                            return counts
                        mocks.enter_context(patch.object(cp, 'verify_extent', damage_slot))
                    if retention == 'rename':
                        mocks.enter_context(patch.object(os, 'rename', side_effect=OSError('rename failed')))
                    if retention == 'partial':
                        unlink = os.unlink
                        def fail_unlink(name, **kw):
                            if name == 'frames.json':
                                raise OSError('partial cleanup')
                            return unlink(name, **kw)
                        mocks.enter_context(patch.object(os, 'unlink', fail_unlink))
                for target, attr, substitute in ((ZipFile, 'open', member_open), (Path, 'open', open_file),
                                                 (cp, 'digest', tracked), (os, 'scandir', scan),
                                                 (Path, 'write_text', write_index)):
                    mocks.enter_context(patch.object(target, attr, substitute))
                mocks.enter_context(patch.object(cp, 'check_rank_pack', tracked_pack))
                if not group_file:
                    mocks.enter_context(patch.object(cp, '_group_electronic_enabled', return_value=False))
                mocks.enter_context(patch.object(cp._ElectronicGroup, 'checksum', tracked_group))
                mocks.enter_context(patch.object(cp._FieldPack, 'checksum', tracked_group))
                if individual:
                    # Same participants and callbacks, omit only the rank-local packing step.
                    mocks.enter_context(patch.object(cp, '_binary_points', lambda response: []))
                with ThreadPoolExecutor(4) as pool:
                    results = list(pool.map(worker, range(4)))
            # Count explicit world allgathers only. The test double implements
            # bcast/gather internally with its own synchronization primitives.
            self.assertEqual(calls, [0] * 4)
            if retention:
                output = root.parent
                first, second, third = [output/f'checkpoint-{n:08d}' for n in (1, 2, 3)]
                self.assertEqual((output/'unrelated').read_bytes(), b'sentinel')
                self.assertEqual((output/'checkpoint-00000000'/'complete.json').read_bytes(), b'other run')
                if retention in ('ok', 'baseline'):
                    self.assertEqual(results, [None]*4)
                    self.assertEqual(first.exists(), retention == 'baseline')
                    self.assertEqual(second.exists(), retention == 'baseline')
                    self.assertFalse(list(output.glob('.retiring-*')))
                    manifest = json.loads((third/'complete.json').read_bytes())
                    self.assertEqual(manifest['step'], 3)
                    if cp._ELECTRONIC_SPLIT_BYTES == 1 and retention == 'ok':
                        self.assertEqual(manifest['pack_ranges']['matter'], [[0, 1, 0], [1, 2, 2]])
                        self.assertEqual({n for n in manifest['files'] if n.endswith('.group')},
                                         {'electronic-0.group', 'electronic-2.group'})
                    if field_file and cp._FIELD_SAVE_WIDTH == 1:
                        self.assertEqual(manifest['pack_ranges']['field'], [[0, 1, 3], [1, 2, 1]])
                        self.assertEqual({n for n in manifest['files'] if n.startswith('field-')},
                                         {'field-3.pack', 'field-1.pack'})
                    self.assertEqual(json.loads((third/'frames.json').read_bytes())['segment_ends'], [1, 2, 3])
                    for name, sha in manifest['files'].items():
                        self.assertEqual(hashlib.sha256((third/name).read_bytes()).hexdigest(), sha)
                elif retention in ('write', 'remote', 'lost_stamp'):
                    self.assertTrue((first/'complete.json').is_file())
                    self.assertEqual((second/'complete.json').exists(), retention == 'remote')
                    for name, sha in json.loads((first/'complete.json').read_bytes())['files'].items():
                        self.assertEqual(hashlib.sha256((first/name).read_bytes()).hexdigest(), sha)
                else:
                    self.assertIsNotNone(results[0])
                    self.assertTrue((second/'complete.json').is_file())
                    if retention in ('late_old', 'late_new', 'late_manifest', 'late_slot'):
                        isolated, = output.glob('.retiring-*/old')
                        old = json.loads((isolated/'complete.json').read_bytes().removesuffix(b'changed'))
                        self.assertEqual({f.name for f in isolated.iterdir()}, set(old['files']) | {'complete.json'})
                        self.assertIn('manifest changed' if retention == 'late_slot' else 'member changed', results[0])
                        self.assertIn(str(isolated.resolve()), results[0])
                    elif retention == 'partial':
                        self.assertTrue(list(output.glob('.retiring-*/old/frames.json')))
                    elif retention == 'replaced':
                        self.assertEqual((first/'foreign').read_bytes(), b'keep')
                        self.assertTrue((output/'displaced'/'complete.json').is_file())
                    else:
                        self.assertTrue((first/'complete.json').is_file())
                return calls, domain.trace
            if incremental:
                from salmonpy._checkpoint_frames import read_frames
                second = root.parent/'next'
                self.assertTrue((root/'complete.json').is_file())
                if incremental == 'corrupt':
                    self.assertFalse((second/'complete.json').exists())
                    return
                self.assertEqual(results, [2]*4)
                self.assertTrue((second/'complete.json').is_file())
                header = json.loads((second/'frames.json').read_bytes())
                self.assertEqual(header['segment_ends'], [1, 2])
                root.rename(root.parent/'moved')
                frames = read_frames(second, header, 2, 2, np.array([1, 0]), (3, 1))
                np.testing.assert_array_equal(frames[0]['J_charge'], [[11.]*3, [13.]*3])
                np.testing.assert_array_equal(frames[1]['J_charge'], [[16.]*3, [18.]*3])
                return
            manifest = root / 'complete.json'
            if split is not None:
                if split in ('mismatch', 'gap'):
                    self.assertEqual(len(set(results)), 1)
                    self.assertIn('manifests differ' if split == 'mismatch' else 'incomplete', results[0])
                    self.assertFalse(manifest.exists())
                else:
                    self.assertEqual(results, [0]*4)
                    self._check_split_manifest(root)
                return calls
            if fault:
                self.assertFalse(manifest.exists())
                self.assertFalse((root / 'complete.tmp').exists())
                self.assertEqual(len(set(results)), 1)
                if fault == 'plan_swap':
                    return
                if fault in ('middle_vote', 'last_vote', 'leader_vote'):
                    slot = 3 if fault == 'last_vote' else 1
                    target = 0 if fault == 'leader_vote' else 2
                    self.assertCountEqual(attempts, [0, 2]*(slot+1) + [1, 3])
                    self.assertIn(f'callback failure at slot {slot}', results[0])
                    self.assertIn(f"({target}, '{points[slot]}'", results[0])
                    self.assertIn('injected slot failure', results[0])
                    return
                if fault == 'simultaneous':
                    self.assertCountEqual(attempts, range(4))
                    self.assertIn('callback failure at slot 0', results[0])
                    for rank in (0, 2):
                        self.assertIn(f"({rank}, '10',", results[0])
                        self.assertIn(f'writer {rank} failed', results[0])
                    return
                if fault == 'empty_pipe':
                    self.assertCountEqual(spatial_calls, [1, 3])
                    self.assertIn('empty native checkpoint stream', results[0])
                    return
                expected = {'field_corrupt': 'checksum mismatch', 'field_missing': 'missing checkpoint payload',
                            'group_corrupt': 'checksum mismatch', 'frame_file': 'rank=1', 'extra': 'inventory mismatch', 'frames': 'frame collection failed: rank=1',
                            'mkdir': 'rank=0: FileExistsError'}
                if fault in ('missing', 'symlink', 'empty', 'pack'):
                    self.assertIn('callback failure', results[0])
                    self.assertIn('(2,', results[0])
                    if fault == 'pack':
                        self.assertIn('archive write failed', results[0])
                else:
                    if fault in ('group_corrupt', 'field_corrupt'):
                        self.assertRegex(results[0], 'checksum mismatch|group changed during distributed verification')
                    else:
                        self.assertIn(expected.get(fault, 'rank=2'), results[0])
                if fault in ('frames', 'mkdir', 'index'):
                    self.assertEqual([len(v) for v in votes], [2 + len(points) if fault == 'index' else 1] * 4)
                return
            world_slots = min(2, len(points)) if validated else len(points)
            self.assertEqual(votes, [[0] * (3 + world_slots)] * 4)
            self.assertEqual(results, [int(with_frames)] * 4)
            for rank in (3, 1):
                read = cp._read_packed_index if cp._group_rank_records(4) else cp._read_rank_index
                data = read(root, rank)
                donor = native and not packed and rank == 3
                if packed:
                    self.assertEqual(data['field_history_shard'], 1)
                    self.assertEqual(data['field_port_rows'], [[3, 1].index(rank)])
                    self.assertEqual(data['field_A'], [[rank+40.] * 3])
                    self.assertEqual(data['field_E'], [[rank+50.] * 3])
                    self.assertEqual(data['scheduler_history']['initial_E'], data['field_E'])
                    self.assertEqual(data['scheduler_history']['J_accepted'], data['J'])
                self.assertEqual(data.get('coupling_rows'), None if donor else [[3, 1].index(rank) % len(points)])
                self.assertEqual(data['J'], [[v+10.] * 3 for v in ([3, 1] if donor else [rank])])
                self.assertEqual(data['response_A'], [[float(v)] * 3 for v in ([3, 1] if donor else [rank])])
            self.assertEqual(scans, [0])
            if cp._group_rank_records(4):
                self.assertEqual(list(root.glob('rank-*.json')), [])
                self.assertEqual(json.loads(manifest.read_bytes())['rank_pack_width'], 256)
                expected = [(0, 'ranks-0.pack')]
            else:
                expected = [(i, f'rank-{i}.json') for i in range(4)]
            expected.append((3, 'frames.json'))
            if field_file:
                expected.append((3, 'field-3.pack'))
                self.assertEqual(json.loads(manifest.read_bytes())['field_pack_width'], 256)
                self.assertFalse(list(root.glob('field-*.bin')))
                stems = ('field', 'field-spatial') if native else ('field',)
                with (root / 'field-3.pack').open('rb') as stream:
                    for i, rank in enumerate((3, 1)):
                        for j, stem in enumerate(stems):
                            pos, n, _ = cp.read_record_range(stream, i*len(stems)+j, 2*len(stems), rank)
                            stream.seek(pos)
                            self.assertEqual(stream.read(n), f'{stem}-{rank}.bin'.encode()*128)
            else:
                expected += [(i, f'field-{i}.bin') for i in (3, 1)]
            if with_frames:
                from salmonpy._checkpoint_frames import read_frames
                header = json.loads((root/'frames.json').read_text(encoding='utf-8'))
                self.assertEqual(header['writers'], [3, 1])
                self.assertNotIn('A_over_c', header['frames'][0])
                expected += [(rank, f'frames-{rank}.bin') for rank in (3, 1)]
                frames = read_frames(root, header, 2, 1, np.array([1, 0]), (3, 1))
                np.testing.assert_array_equal(frames[0]['A_over_c'], [[1.]*3, [3.]*3])
            prefix = 'electronic' if native else 'worker'
            if group_file:
                name = 'electronic-0.group'
                expected.append((0, name))
                self.assertTrue(json.loads(manifest.read_bytes())['electronic_groups'])
                self.assertFalse(list(root.glob('*-point-*.bin')))
                self.assertFalse(list(root.glob('*.zip')))
                with (root / name).open('rb') as stream:
                    for slot, rank in enumerate((0, 2)):
                        for j, point in enumerate(sorted(points)):
                            member = f'{prefix}-{rank}-point-{point}.bin'
                            repeat = 65536 if member == 'electronic-2-point-12.bin' else 128
                            pos, n, _ = cp.read_record_range(stream, slot*len(points)+j, 2*len(points), rank)
                            stream.seek(pos)
                            self.assertEqual(stream.read(n), member.encode()*repeat)
            for i in (() if group_file else (0, 2)):
                if individual or len(points) == 1:
                    expected.extend((i, f'{prefix}-{i}-point-{point}.bin') for point in points)
                    self.assertFalse((root / f'electronic-{i}.zip').exists())
                    continue
                name = f'electronic-{i}.zip'
                expected.append((i, name))
                self.assertEqual(list(root.glob(f'*-{i}-point-*.bin')), [])
                with ZipFile(root / name) as archive:
                    members = [f'{prefix}-{i}-point-{p}.bin' for p in points]
                    self.assertCountEqual(archive.namelist(), members)
                    for member in members:
                        repeat = 65536 if member == 'electronic-2-point-12.bin' else 128
                        self.assertEqual(archive.read(member), member.encode() * repeat)
            if native and not field_file:
                expected += [(i, f'field-spatial-{i}.bin') for i in (3, 1)]
            self.assertCountEqual(reads, expected)
            self.assertCountEqual(declarations, [(0, 0, True), (3, 0, True)] * 2)
            saved = json.loads(manifest.read_text(encoding='utf-8'))
            if admission is not None:
                admission.append(saved['compatibility'])
            from salmonpy import checkpointing as ck
            compact = saved['compatibility']
            self.assertEqual(compact['schema'], 'salmonpy.direct-compatibility/2')
            self.assertNotIn('participants', compact)
            self.assertEqual([p['rank'] for p in compact['group_declarations']], [0, 3])
            # The admission instrumentation counts save-side allocations only.
            if admission is None:
                decoded, raw = cp._read_direct_manifest(root)
                logical = decoded['compatibility']
                self.assertEqual([p['rank'] for p in logical['participants']], list(range(4)))
                self.assertLess(len(raw), len(json.dumps(dict(saved, compatibility=logical), indent=2).encode()))
            files = saved['files']
            self.assertEqual(files, {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                                     for _, name in expected})

            if cp._group_rank_records(4) and admission is None:
                with ExitStack() as stack:
                    index = cp.FileIndex(stack)
                    header, _ = cp.read_index(root, index, False, distributed=True)
                    self.assertEqual(header['rank_pack_width'], 256)
                    self.assertEqual(ck._compatibility_digest(header['compatibility']),
                                     ck._metadata_digest(logical))
                    summary = index.distributed_directory(root, 4, False)
                    self.assertEqual(summary, cp.inventory_summary(files))
                    locator = index.range_base, index.stamp
                    observed = []
                    for rank in range(4):
                        ranges = cp.local_ranges(root, locator, rank, 4, 4)
                        observed.extend(cp.load_ranges(root, ranges, index.stamp))
                    self.assertCountEqual(observed, files.items())
                from salmonpy.checkpointing import inspect_native_checkpoint_bundle
                report = inspect_native_checkpoint_bundle(root)
                self.assertEqual(report['files_checked'], len(files))
                self.assertEqual(report['step'], int(with_frames))
                self.assertFalse(report['state_modified'])
                # The non-Exscan writer has a flat files map without the range table.
                flat = root.parent/'flat'
                flat.mkdir()
                metadata = {k:v for k,v in saved.items() if k not in ('file_blocks','file_ranges')}
                (flat/'complete.json').write_text(json.dumps(metadata), encoding='utf-8')
                with ExitStack() as stack:
                    index = cp.FileIndex(stack)
                    cp.read_index(flat, index, False)
                    index.assign(4)
                    for i in range(4):
                        names = [name for rank, name in expected if rank == i and
                                 name.startswith(('field-', 'worker-', 'electronic-'))]
                        self.assertCountEqual(index.packet(i)[1], names)
            return calls

    def _check_split_manifest(self, root):
        from copy import deepcopy
        from salmonpy.checkpointing import inspect_native_checkpoint_bundle as inspect
        from salmonpy.errors import InputError
        manifest = root/'complete.json'
        original = json.loads(manifest.read_bytes())
        self.assertEqual(original['pack_ranges'], {'matter': [[0, 1, 0], [1, 2, 2]],
                                                    'field': [[0, 1, 3], [1, 2, 1]]})
        self.assertFalse(inspect(root)['state_modified'])
        def distribute():
            domain = Domain(4)
            with ThreadPoolExecutor(4) as pool:
                return list(pool.map(lambda rank: cp._distribute_manifest(
                    domain.endpoint(rank), root, False), range(4)))

        packets = distribute()
        for rank, (meta, _, shard, _) in enumerate(packets):
            self.assertEqual(meta['pack_ranges'], original['pack_ranges'])
            expected = cp._field_pack_name(rank) if rank % 2 else cp._group_file(rank)
            self.assertIn(expected, dict(shard))

        with ExitStack() as stack:
            index = cp.FileIndex(stack)
            meta, _ = cp.read_index(root, index, False, distributed=True)
            groups = original['compatibility']['groups']
            meta['signature'] = {'groups': groups}
            locator = (index.range_base, index.stamp)
            for gid, group in enumerate(groups):
                field = group['role'] == 'field'
                family = 'field-pack' if field else 'electronic-group'
                for size in (1, 3):
                    domain = Domain(size)
                    def worker(rank):
                        context = NS(group_id=gid, group=NS(**group), solver_comm=domain.endpoint(rank))
                        return cp._group_shard(root, locator, meta, context)
                    with ThreadPoolExecutor(size) as pool:
                        reports = list(pool.map(worker, range(size)))
                    self.assertEqual(reports[0][1], (None, frozenset((family,))))
                    names = [name for shard, _ in reports for name, _ in shard]
                    for ordinal, owner in enumerate(group['ranks']):
                        rows = meta['pack_ranges'][group['name']]
                        first, end = cp._pack_bounds(rows, ordinal, 2, field)
                        self.assertEqual(group['ranks'][first:end], [owner])
                        filename = cp._field_pack_name if field else cp._group_file
                        self.assertEqual(names.count(filename(owner)), 1)

        for invalid in ([], [[0, 1, 0]], [[0, 1, 0], [0, 2, 0]],
                        [[0, 1, 0], [1, 3, 2]], [[0, 1, 0], [1, 2, 1]],
                        [[0, True, 0], [1, 2, 2]], [[0, 2, 0]]):
            changed = deepcopy(original)
            changed['pack_ranges']['matter'] = invalid
            manifest.write_bytes(json.dumps(changed).encode())
            with self.assertRaises(InputError):
                inspect(root)
            with self.assertRaises(ValueError):
                distribute()
        changed = deepcopy(original)
        del changed['pack_ranges']
        manifest.write_bytes(json.dumps(changed).encode())
        with self.assertRaisesRegex(InputError, 'unexpected checkpoint pack'):
            inspect(root)
        for a, b in (('field-3.pack', 'field-1.pack'), ('electronic-0.group', 'electronic-2.group')):
            left, right = (root/a).read_bytes(), (root/b).read_bytes()
            (root/a).write_bytes(right)
            (root/b).write_bytes(left)
            changed = deepcopy(original)
            files = changed['files']
            files[a], files[b] = files[b], files[a]
            manifest.write_bytes(json.dumps(changed).encode())
            with self.assertRaisesRegex(InputError, 'invalid checkpoint rank range'):
                inspect(root)
            (root/a).write_bytes(left)
            (root/b).write_bytes(right)

    def test_split_pack_manifest(self):
        with patch.object(cp, '_field_pack_enabled', return_value=True), patch.object(
                cp, '_group_rank_records', return_value=True):
            opts = dict(group_file=True, direct=True)
            for native in (False, True):
                original = self.simulate(native=native, **opts)
                self.assertEqual(self.simulate(native=native, split='valid', **opts), original)
            for fault in ('gap', 'mismatch'):
                self.simulate(split=fault, **opts)

    def test_coordinate_observation_blocks(self):
        import io
        from salmonpy.fdtd import _write_coordinate_histories, _storable_histories

        class Bounded(io.BytesIO):
            def write(self, data):
                if memoryview(data).nbytes > 65536:
                    raise AssertionError('oversized observation write')
                return super().write(data)

        for length in (1, 819, 820, 3201):
            histories = [list(np.arange(length*n, dtype=np.float64).reshape(length, n))
                         for n in (10, 11, 5, 7)]
            histories[0][-1][0] = -0.0
            for applicable in (False, True):
                expected = io.BytesIO()
                np.savez(expected, **_storable_histories(histories, applicable))
                actual = Bounded()
                _write_coordinate_histories(actual, histories, applicable)
                self.assertEqual(actual.getvalue(), expected.getvalue())
                self.assertTrue(all(np.isfinite(rows).all() for rows in histories))

    def test_coordinate_nested_plan_reuses_bounded_prefix(self):
        import io
        from zipfile import ZipFile, ZipInfo
        from salmonpy.coordinate_coupling import _StoredZipPlan
        from salmonpy.fdtd import _write_coordinate_histories

        class Rows(list):
            scanned = 0

            def __getitem__(self, item):
                result = super().__getitem__(item)
                if isinstance(item, slice):
                    self.scanned += len(result)
                return result

        histories = [Rows(np.arange(3201*n, dtype=np.float64).reshape(-1, n))
                     for n in (10, 11, 5, 7)]
        expected = io.BytesIO()
        _write_coordinate_histories(expected, histories, False)
        for rows in histories:
            rows.scanned = 0
        inner = _StoredZipPlan()
        outer = _StoredZipPlan()
        _write_coordinate_histories(inner, histories, False, deferred=True, cache_bytes=1000*80)
        digest = hashlib.sha256()
        with ZipFile(outer, 'w') as archive:
            with archive.open(ZipInfo('observations.npz'), 'w') as member:
                outer.defer(member, inner.blocks, digest=digest, nested=True)
        self.assertEqual(digest.digest(), hashlib.sha256(expected.getvalue()).digest())
        payload = b''.join(bytes(chunk) for chunk in outer.blocks())
        with ZipFile(io.BytesIO(payload)) as archive:
            self.assertEqual(archive.read('observations.npz'), expected.getvalue())
        self.assertEqual(histories[0].scanned, 1000 + 3*2201)
        self.assertEqual(histories[1].scanned, 3*3201)
        histories[-1][-1][0] += 1
        with self.assertRaisesRegex(ValueError, 'changed during write'):
            for _ in outer.blocks():
                pass

    def _coordinate_record_fixture(self):
        import io
        from salmonpy.coordinate_coupling import _StoredZipPlan
        from salmonpy.fdtd import _write_coordinate_histories

        rows = [list(np.arange(3201*n, dtype=np.float64).reshape(-1, n))
                for n in (10, 11, 5, 7)]
        expected = io.BytesIO()
        _write_coordinate_histories(expected, rows, False)
        archive = _StoredZipPlan()
        _write_coordinate_histories(archive, rows, False, deferred=True)
        key = b'field-0.bin'
        return rows, expected, archive, key

    def test_streamed_coordinate_bytes(self):
        rows, expected, archive, key = self._coordinate_record_fixture()
        digest = hashlib.sha256(key)
        expected.seek(0)
        for block in archive.blocks():
            self.assertLessEqual(len(block), 65536)
            self.assertEqual(bytes(block), expected.read(len(block)))
            digest.update(block)
        self.assertEqual(expected.read(), b"")
        self.assertEqual(digest.digest(), hashlib.sha256(key + expected.getvalue()).digest())
        rows[0][-1][0] += 1
        with self.assertRaisesRegex(ValueError, 'changed during write'):
            for _ in archive.blocks():
                pass

    @unittest.skipUnless(os.name == 'posix', 'DeclaredRecord requires POSIX fcntl and positioned I/O')
    def test_streamed_coordinate_record(self):
        from salmonpy._checkpoint_inventory import DeclaredRecord, check_records
        rows, expected, archive, key = self._coordinate_record_fixture()
        with TemporaryDirectory() as root:
            path = Path(root)/'field-0.pack'
            record = DeclaredRecord(path, 0, 1, 0, archive, key)
            record.write()
            self.assertEqual(record.digest, hashlib.sha256(key+expected.getvalue()).digest())
            self.assertEqual(check_records(path, 1, [(0, key)], streamed=True),
                             hashlib.sha256(path.read_bytes()).hexdigest())
            with path.open('r+b') as f:
                f.seek(-1, 2)
                f.write(b'x')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                check_records(path, 1, [(0, key)], streamed=True)
            other = DeclaredRecord(Path(root)/'changed', 0, 1, 0, archive, key)
            rows[0][-1][0] += 1
            with self.assertRaisesRegex(ValueError, 'changed during write'):
                other.write()

    def test_pipe_adapters(self):
        import io
        from zipfile import ZipFile
        from salmonpy.fast_hse_mpi import _State
        from salmonpy.fdtd import FDTDState
        from salmonpy.coordinate_coupling import CoordinateEHField

        def emit(path, raw):
            self.assertTrue(path.startswith(b'@pipe:'))
            with os.fdopen(os.dup(int(path[6:])), 'wb') as stream:
                stream.write(raw)
            return 0

        with patch.object(os, 'pipe', side_effect=OSError('no descriptors')):
            invalid = []
            with self.assertRaisesRegex(OSError, 'no descriptors'):
                cp._pipe_payload(invalid.append)
            self.assertEqual(invalid, [b''])
        events = []
        def gather(item):
            events.append(item)
            return [item]

        state = object.__new__(_State)
        state.closed = state.failed = False
        state.steps = 7
        state._native = NS(_live=lambda: None, context=NS(solver_comm=NS(allgather=gather)))
        state.lib = NS(sp_fast_hse_checkpoint_pipe=lambda: 1, sp_fast_hse_checkpoint=object())
        state._call = lambda fn, path, mode: emit(path, b'hse')
        self.assertEqual(bytes(state._checkpoint_bytes()), b'hse')
        del state.lib.sp_fast_hse_checkpoint_pipe
        self.assertIs(state._checkpoint_bytes(), NotImplemented)
        self.assertEqual(events, [None, (False, 7), None, 0])

        local = NS(_handle=1, _lib=NS(sp_grid_session_save_pipe=lambda: 1),
                   _checkpoint_functions=lambda: (lambda h, path: emit(path, b'grid'), None),
                   _check=lambda code: self.assertEqual(code, 0), _histories=[],
                   energy_balance_applicable=True, calculation=NS(input_text=lambda: '{}'),
                   _checkpoint_metadata=lambda files: dict(files=files))
        local._checkpoint_members = lambda **kw: FDTDState._checkpoint_members(local, **kw)
        grid = NS(_local_state=local, _local_A=np.zeros((1, 3)), _local_E=np.ones((1, 3)),
                  A=np.zeros((1, 3)), E=np.ones((1, 3)), _dense_ports=lambda x: x,
                  execution_mode='performance', work_history=[], indices=np.array([0]),
                  _grid_list=lambda: [0], checkpoint_decomposition=(1, 1, 1), _tiled=False,
                  calculation=NS(_coordinate_fingerprint=lambda: 'mock',
                                 geometry=NS(grid=NS(counts=(2, 2, 2)))))
        grid._write_checkpoint = lambda stream: CoordinateEHField._write_checkpoint(grid, stream)
        with patch('tempfile.TemporaryDirectory', side_effect=AssertionError('unexpected staging')):
            payload = CoordinateEHField._checkpoint_bytes(grid)
            plan = CoordinateEHField._checkpoint_stream(grid)
            self.assertEqual(len(plan), len(payload))
            self.assertEqual(b''.join(bytes(part) for part in plan.blocks()), payload)
        del local._lib.sp_grid_session_save_pipe
        self.assertIs(CoordinateEHField._checkpoint_bytes(grid), NotImplemented)
        with ZipFile(io.BytesIO(payload)) as archive:
            self.assertEqual(archive.read('state.bin'), b'grid')
            metadata = json.loads(archive.read('checkpoint.json'))
            for name, entry in metadata['files'].items():
                self.assertEqual(entry['sha256'], hashlib.sha256(archive.read(name)).hexdigest())

    @patch.object(cp, '_field_pack_enabled', return_value=True)
    def test_distributed_record_verification(self, _field_enabled):
        from collections import Counter
        options = dict(group_file=True, direct=True, with_frames=True, validated=True)
        original = cp.check_local_records
        seen = []
        def observe(path, slots, rank, first, keys, **kwargs):
            keys = tuple(keys)
            seen.append((rank, first, len(keys)))
            return original(path, slots, rank, first, keys, **kwargs)
        with patch.object(cp._PayloadPack, 'begin_verification', return_value=None):
            baseline, old_trace = self.simulate(retention='ok', **options)
        with patch.object(cp, 'check_local_records', observe):
            actual, trace = self.simulate(retention='ok', **options)
        self.assertEqual(actual, baseline)
        self.assertEqual(Counter(trace), Counter(old_trace))
        self.assertEqual(Counter(seen), Counter({(2, 2, 2): 3, (1, 1, 1): 3}))

        # Fail on a nonleader in generation two. A changed file after a
        # successful local read must also veto publication.
        for late in (False, True):
            failures = []
            def inject(path, slots, rank, first, keys, **kwargs):
                if rank != 2 or path.parent.name != 'checkpoint-00000002':
                    return original(path, slots, rank, first, keys, **kwargs)
                with path.open('r+b') as stream:
                    offset, _, _ = cp.read_record_range(stream, first, slots, rank)
                    if late:
                        original(path, slots, rank, first, keys, **kwargs)
                    stream.seek(offset)
                    stream.write(b'!')
                if late:
                    failures.append(rank)
                    return
                try:
                    original(path, slots, rank, first, keys, **kwargs)
                except ValueError as exc:
                    if 'checksum mismatch' in str(exc):
                        failures.append(rank)
                    raise
            with patch.object(cp, 'check_local_records', inject):
                self.simulate(retention='write', fail_declared=True, **options)
            self.assertEqual(failures, [2])

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locking')
    def test_pack_corruption_with_indistinguishable_timestamps(self):
        from threading import Event
        stamp = cp._payload_stamp
        local_check = cp.check_local_records
        checksum = cp._PayloadPack.checksum
        options = dict(group_file=True, direct=True, with_frames=True, validated=True)

        frozen = {}

        def coarse(info):
            actual = stamp(info)
            return actual[:3] + frozen.get(actual[:2], actual[3:])

        with patch.object(cp, '_field_pack_enabled', return_value=True), \
                patch.object(cp, '_payload_stamp', coarse):
            self.simulate(retention='ok', **options)
            for kind in (cp._FieldPack, cp._ElectronicGroup):
                for late in (False, True):
                    frozen.clear()
                    checked = Event()
                    changed = []

                    def observe(path, slots, rank, first, keys, **kwargs):
                        local_check(path, slots, rank, first, keys, **kwargs)
                        if (path.parent.name == 'checkpoint-00000002'
                                and rank == (1 if kind is cp._FieldPack else 2)):
                            checked.set()

                    def damage(pack):
                        if not isinstance(pack, kind) or pack.path.parent.name != 'checkpoint-00000002':
                            return checksum(pack)
                        self.assertTrue(checked.wait(4))
                        if late:
                            result = checksum(pack)
                        before = stamp(pack.path.stat())
                        frozen[before[:2]] = before[3:]
                        with pack.path.open('r+b') as stream:
                            start, _, _ = cp.read_record_range(
                                stream, len(pack.points), pack.slots, pack.ranks[1])
                            stream.seek(start)
                            byte = stream.read(1)[0]
                            stream.seek(start)
                            stream.write(bytes([byte ^ 1]))
                        changed.append(pack.ranks[1])
                        return result if late else checksum(pack)

                    with self.subTest(kind=kind.__name__, late=late), \
                            patch.object(cp, 'check_local_records', observe), \
                            patch.object(cp._PayloadPack, 'checksum', damage):
                        self.simulate(retention='write', fail_declared=True, **options)
                        self.assertEqual(changed, [1 if kind is cp._FieldPack else 2])

    @patch.object(cp, '_field_pack_enabled', return_value=True)
    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_zero_extent_direct_save(self, _field_enabled):
        from collections import Counter
        size = (1 << 20) + 65539
        for pos in (0, 65535, 65536, (1 << 20)-1):
            raw = bytearray(1 << 20)
            raw[pos] = 1
            self.assertFalse(cp._zero_extent(bytes(raw), 0, len(raw)))
        self.assertFalse(cp._zero_extent(bytes(size-1)+b'!', 1 << 20, 65539))
        write = cp._PayloadPack.write_member
        pwrite = os.pwrite
        bodies, requests = [], []
        def zeros(pack, point, rank, payload):
            requests.append(size)
            return write(pack, point, rank, bytes(size))
        def track(fd, data, offset):
            if len(data) in (1 << 20, 65539):
                bodies.append(len(data))
            return pwrite(fd, data, offset)
        options = dict(group_file=True, direct=True, with_frames=True, validated=True)
        calls, trace = self.simulate(retention='ok', **options)
        with patch.object(cp._ElectronicGroup, 'write_member', zeros), patch.object(os, 'pwrite', track):
            actual, observed = self.simulate(retention='ok', **options)
            self.assertEqual(calls, actual)
            self.assertEqual(Counter(trace), Counter(observed))
            self.simulate('group_corrupt', group_file=True, direct=True)
        self.assertTrue(requests)
        self.assertEqual(bodies, [])

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_paired_pack_pass(self):
        from salmonpy import _checkpoint_inventory as inv
        ranks = (5, 2, 9)
        response = NS(states={10: NS(native=True), 11: NS(native=True)})
        for field in (False, True):
            for limit, second, expected in ((131072, 131072, 0), (131071, 131072, 131072),
                                            (262144, 131074, 131074)):
                with self.subTest(field=field, limit=limit, second=second), TemporaryDirectory() as tmp, \
                        patch.object(cp, '_REFERENCE_LIMIT', limit), patch.object(inv, '_REFERENCE_LIMIT', limit):
                    root = Path(tmp)
                    packs = []
                    for i, rank in enumerate(ranks):
                        pack = (cp._FieldPack(root, ranks, i, False) if field else
                                cp._ElectronicGroup(root, response, ranks))
                        packs.append(pack)
                        n = second if i == 1 else 131072
                        for point in pack.points:
                            raw = bytes([rank])*(n//len(pack.points))
                            if field:
                                pack.declare(point, rank, raw).write()
                            else:
                                pack.write_member(point, rank, raw)
                    leader = packs[0]
                    reads = []
                    blocks = inv._record_blocks
                    def trace(stream, start, info, **kwargs):
                        for chunk in blocks(stream, start, info, **kwargs):
                            reads.append(len(chunk))
                            yield chunk
                    def worker(i):
                        packs[i].begin_verification(ranks[i])
                        if i == 0:
                            return packs[i].checksum()
                    with patch.object(inv, '_record_blocks', trace), ThreadPoolExecutor(3) as pool:
                        checks = list(pool.map(worker, range(3)))
                    self.assertEqual(sum(reads), 131072*3+second+expected)
                    reads.clear()
                    with patch.object(inv, '_record_blocks', trace):
                        for pack in packs:
                            pack.finish_verification()
                    self.assertEqual(sum(reads), 131072*2+second)
                    raw = leader.path.read_bytes()
                    self.assertEqual(checks[0], hashlib.sha256(raw).hexdigest())
                    # Even a valid pack must still match the pending manifest.
                    with patch.object(leader, 'publication_digest', '0'*64), self.assertRaisesRegex(
                            ValueError, 'changed during distributed verification'):
                        leader.finish_verification()
                    if expected:
                        continue
                    # Reuse the exact producer bytes to exercise independent
                    # mutations in the reference and transferred ranges.
                    for i in (0, 1):
                        with leader.path.open('r+b') as stream:
                            start, _, _ = inv.read_record_range(stream, i*len(leader.points), leader.slots, ranks[i])
                            stream.seek(start)
                            stream.write(b'!')
                        owners = [(rank, leader.member(p, rank).encode()) for rank in ranks for p in leader.points]
                        refs = {key: (bytes([rank])*(131072//len(leader.points)),
                                      hashlib.sha256(key+bytes([rank])*(131072//len(leader.points))).digest())
                                for rank, key in owners if rank == ranks[0]}
                        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                            inv.check_records(leader.path, leader.slots, owners, local_rank=5,
                                              declared=field, pair_width=len(leader.points), originals=refs)
                        with leader.path.open('r+b') as stream:
                            stream.seek(start)
                            stream.write(raw[start:start+1])

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_distributed_member_reads_only_owned_runs(self):
        from salmonpy import _checkpoint_inventory as inv
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            keys = [bytes([i]) for i in range(5)]
            chunks = [bytes([i+1])*(300+i) for i in range(5)]
            owners = [(7 if i else 3, key) for i, key in enumerate(keys)]
            for declared in (False, True):
                path = root/str(declared)
                positions = {}
                if declared:
                    declarations = [inv.DeclaredRecord(path, i, 5, rank, chunks[i], key)
                                    for i, (rank, key) in enumerate(owners)]
                    for item in declarations:
                        item.write()
                else:
                    # Split rank 7 around the leader, with reversed physical order.
                    for i in (4, 3, 0, 1, 2):
                        digest = hashlib.sha256(keys[i]+chunks[i]).digest()
                        with inv.reserve_record(path, i, 5, owners[i][0], len(chunks[i]), digest) as (fd, pos, _):
                            positions[i] = pos
                            os.pwrite(fd, chunks[i], pos)
                expected = hashlib.sha256(path.read_bytes()).hexdigest()
                self.assertEqual(inv.check_records(path, 5, owners, local_rank=3, declared=declared), expected)
                with self.assertRaisesRegex(ValueError, 'layout mismatch'):
                    inv.check_records(path, 5, owners, local_rank=3, declared=not declared)
                reads = []
                original = Path.open
                def traced(p, *args, **kwargs):
                    stream = original(p, *args, **kwargs)
                    read = stream.read
                    def record(size):
                        reads.append((stream.tell(), size))
                        return read(size)
                    stream.read = record
                    return stream
                with patch.object(Path, 'open', traced):
                    inv.check_local_records(path, 5, 7, 1, keys[1:], declared=declared)
                if declared:
                    self.assertEqual(reads, [(8, 32), (88, 192), (580, 1210)])
                else:
                    self.assertEqual(reads, [(56, 224), (positions[4], 607), (positions[1], 603)])
                with path.open('r+b') as stream:
                    stream.seek(-1, 2)
                    stream.write(b'!')
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    inv.check_local_records(path, 5, 7, 1, keys[1:], declared=declared)

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_coalesced_record_checks(self):
        from salmonpy import _checkpoint_inventory as inv
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/inv.rank_pack(0)
            for i in reversed(range(256)):
                inv.write_rank_record(root, i, bytes([i])*4096)
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            reads = []
            original = Path.open
            def traced(p, *args, **kwargs):
                stream = original(p, *args, **kwargs)
                read = stream.read
                def record(size):
                    reads.append(size)
                    return read(size)
                stream.read = record
                return stream
            with patch.object(Path, 'open', traced):
                self.assertEqual(inv.check_rank_pack(path, 0, 256), expected)
            self.assertEqual(reads, [inv._HEADER, 1 << 20])
            with path.open('r+b') as f:
                f.seek(inv._HEADER+4096)
                f.write(b'!')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                inv.check_rank_pack(path, 0, 256)
            with path.open('r+b') as f:
                f.truncate(inv._HEADER+4096)
            with self.assertRaises(ValueError):
                inv.check_rank_pack(path, 0, 256)

    @unittest.skipUnless(hasattr(os, 'SEEK_HOLE') and hasattr(os, 'SEEK_DATA'), 'extent API unavailable')
    def test_sparse_record_checks(self):
        import errno
        from salmonpy import _checkpoint_inventory as inv
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/inv.rank_pack(0)
            n = 4 << 20
            body = b'x'*4096 + bytes(n)
            with inv.reserve_record(path, 0, inv.RANK_WIDTH, 0, len(body),
                                    hashlib.sha256(body).digest()) as (fd, start, _):
                os.pwrite(fd, body[:4096], start)
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(inv.check_rank_pack(path, 0, 1), expected)
            # Deterministic extent map independent of local allocation granularity.
            info = NS(st_size=start+len(body), st_blocks=48)
            def extent(fd, pos, mode):
                if mode == os.SEEK_DATA:
                    raise OSError(errno.ENXIO, 'no more data')
                return start+4096
            for query, count in ((extent, 4096), (OSError(errno.EINVAL, 'unsupported'), len(body))):
                with path.open('rb', buffering=0) as f, patch.object(os, 'lseek', side_effect=query):
                    f.seek(start)
                    with patch.object(f, 'read', wraps=f.read) as read:
                        self.assertEqual(b''.join(inv._record_blocks(f, start, info)), body)
                        self.assertEqual(sum(call.args[0] for call in read.call_args_list), count)
            with path.open('r+b') as f:
                f.seek(start+n//2)
                f.write(b'!')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                inv.check_rank_pack(path, 0, 1)

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_parallel_hash_single_read_and_order(self):
        from threading import Barrier, get_ident
        from salmonpy import _checkpoint_inventory as inv
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = b'abc12345'*(1 << 20) + b'tail'
            cp.write_rank_record(root, 0, raw)
            path = root/cp.rank_pack(0)
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            sha = hashlib.sha256
            gate = Barrier(2, timeout=10)
            caller = get_ident()
            chunks = {True: [], False: []}

            class Traced:
                def __init__(self, initial):
                    self.hash = sha(initial)
                    self.file = bool(initial)

                def update(self, block):
                    self_thread = get_ident()
                    if self.file == (self_thread == caller):
                        raise AssertionError('wrong verifier thread')
                    chunks[self.file].append(block)
                    gate.wait()
                    self.hash.update(block)

                def digest(self):
                    return self.hash.digest()

                def hexdigest(self):
                    return self.hash.hexdigest()

            with patch.object(hashlib, 'sha256', Traced):
                self.assertEqual(cp.check_rank_pack(path, 0, 1), expected)
            self.assertEqual(len(chunks[True]), 9)
            self.assertEqual(b''.join(chunks[True]), raw)
            for left, right in zip(chunks[True], chunks[False], strict=True):
                self.assertIs(left, right)
            with patch.object(ThreadPoolExecutor, 'submit', side_effect=RuntimeError('no spare thread')):
                self.assertEqual(cp.check_rank_pack(path, 0, 1), expected)
            self.assertFalse(inv._parallel_hash(1 << 20, 256))

    def test_parallel_hash_mock_votes_and_failure(self):
        from collections import Counter
        from salmonpy import _checkpoint_inventory as inv
        opts = dict(group_file=True, with_frames=True, direct=True)
        with patch.object(cp, '_field_pack_enabled', return_value=True), patch.object(
                cp, '_group_rank_records', return_value=True):
            calls, baseline = self.simulate(retention='ok', **opts)
            with patch.object(inv, '_parallel_hash', return_value=True):
                actual, trace = self.simulate(retention='ok', **opts)
                self.assertEqual(calls, actual)
                self.assertEqual(Counter(baseline), Counter(trace))
                for fault in ('field_corrupt', 'group_corrupt'):
                    self.simulate(fault, group_file=True, direct=True)
                original = inv.check_records
                submit = ThreadPoolExecutor.submit
                trigger = local()
                failures = []

                def verify(path, slots, owners, **options):
                    trigger.active = (path.parent.name == 'checkpoint-00000002'
                                      and path.name.startswith('field-'))
                    try:
                        return original(path, slots, owners, **options)
                    finally:
                        trigger.active = False

                def reject():
                    failures.append(True)
                    raise OSError('injected digest failure')

                def dispatch(pool, fn, *args, **kwargs):
                    if getattr(trigger, 'active', False) and getattr(fn, '__name__', '') == 'update':
                        return submit(pool, reject)
                    return submit(pool, fn, *args, **kwargs)

                with patch.object(cp, 'check_records', verify), patch.object(ThreadPoolExecutor, 'submit', dispatch):
                    self.simulate(retention='write', fail_declared=True, **opts)
                self.assertEqual(failures, [True])

    def test_direct_pack_streams(self):
        from collections import Counter
        with patch.object(cp, '_field_pack_enabled', return_value=True), patch.object(
                cp, '_group_rank_records', return_value=True):
            self.simulate(group_file=True, native=True, packed=True, direct=True)
            self.simulate('empty_pipe', group_file=True, native=True, packed=True, direct=True)
            self.simulate(group_file=True, direct=True)
            for fault in ('field_corrupt', 'group_corrupt'):
                self.simulate(fault, group_file=True, direct=True)
            options = dict(with_frames=True, group_file=True)
            before, baseline = self.simulate(retention='ok', **options)
            after, trace = self.simulate(retention='ok', direct=True, **options)
            self.assertEqual(before, after)
            self.assertEqual(Counter(trace), Counter(baseline))
            self.simulate(retention='write', direct=True, **options)

    def test_alternating_field_pack_layout(self):
        from collections import Counter
        from salmonpy._checkpoint_inventory import _RECORD
        prior = ()
        for mb, expected in zip((60, 1, 64, 2, 62, 1, 1, 1), (16, 256, 16, 16, 256, 16, 256, 256)):
            width, prior = cp._predict_field_width(257, 257*((mb << 20)+_RECORD.size), prior)
            self.assertEqual(width, expected)
            self.assertLessEqual(len(prior), 3)
            self.assertEqual(prior[-1], 16 if mb > 2 else 256)
        self.assertEqual(cp._predict_field_width(257, 0, prior), (64, ()))

        # Seed three accepted observations, then exercise the existing setup
        # broadcast, physical pack names, retirement and a rejected receipt.
        from dataclasses import replace
        from salmonpy.examples._field_history import _ScheduledSave
        original = _ScheduledSave.__call__
        observed = []
        def seeded(writer, step):
            proof = original(writer, step)
            if proof is None:
                return None
            observed.append((step, proof.prior_field_widths,
                             sum(name.endswith('.pack') and name.startswith('field-')
                                 for name, _ in proof.files)))
            if step == 1:
                return replace(proof, prior_field_widths=(1, 2, 1))
            return proof
        opts = dict(with_frames=True, group_file=True)
        with patch.object(cp, '_field_pack_enabled', return_value=True):
            _, trace = self.simulate(retention='ok', **opts)
            with patch.object(_ScheduledSave, '__call__', seeded), patch.object(
                    cp, '_field_width_for_bytes', return_value=2):
                _, actual = self.simulate(retention='ok', **opts)
                self.assertEqual(observed, [(1, (), 1), (2, (2, 1, 2), 2), (3, (1, 2, 2), 1)])
                def messages(events):
                    return Counter(e[:2] if e[0] == 'Exscan' else e for e in events)
                self.assertEqual(messages(actual), messages(trace))
                self.simulate(retention='remote', **opts)

    def test_sampled_field_pack_layout(self):
        ids = range(1201, 0, -2)
        group = NS(name='field', role='field', ranks=ids)
        samples = {0: (1000,)+(1,)*255, 2: (1,)*88+(1000,)}
        cuts = cp._field_cuts(samples, 64)
        self.assertEqual(cuts[0][0], 1)
        self.assertEqual(cuts[2], (600,))
        self.assertEqual(cp._field_cuts({0: (10,)*256}, 64), {})
        rows = cp._automatic_field_ranges(group, 64, cuts)['field']
        self.assertEqual(len(rows), 10)
        for start, stop in cp._pack_spans(rows, ids, True):
            for ordinal in range(start, stop):
                context = NS(group=group, solver_comm=NS(rank=ordinal))
                actual = cp._admit_pack_layout(NS(size=1), None, None, context, 64, cuts)
                self.assertEqual(actual, (ids[start:stop], ordinal-start))

    def test_adaptive_field_pack_layout(self):
        from salmonpy._checkpoint_inventory import _RECORD
        from collections import Counter
        width = cp._field_width_for_bytes
        ids = range(513, 0, -2)
        group = NS(name='field', role='field', ranks=ids)
        self.assertEqual(width(len(ids), 0), 64)
        with self.assertRaises(ValueError):
            width(len(ids), len(ids)*_RECORD.size)
        for mb, expected in ((1, 256), (2, 256), (4, 128), (8, 64), (16, 32), (64, 16)):
            actual = width(len(ids), len(ids)*((mb << 20)+_RECORD.size))
            self.assertEqual(actual, expected)
            plan = cp._automatic_field_ranges(group, actual)
            spans = cp._pack_spans(plan['field'], ids, True)
            for start, stop in spans:
                for ordinal in range(start, stop):
                    context = NS(group=group, solver_comm=NS(rank=ordinal))
                    part, offset = cp._admit_pack_layout(NS(size=1), None, None, context, actual)
                    self.assertEqual((part, offset), (ids[start:stop], ordinal-start))

        # Scale the thresholds down for the four-rank scheduled writer. Verify
        # the second save splits, then the third coalesces using accepted sizes.
        options = dict(with_frames=True, group_file=True)
        def messages(trace):
            return Counter(e[:2] if e[0] == 'Exscan' else e for e in trace)
        with patch.object(cp, '_field_pack_enabled', return_value=True), patch.object(
                cp, '_group_rank_records', return_value=True):
            calls, trace = self.simulate(retention='ok', **options)
            observed = []
            def select(count, size):
                observed.append((count, size))
                return 1 if len(observed) == 1 else 2
            with patch.object(cp, '_field_width_for_bytes', side_effect=select), patch.object(
                    cp, '_ELECTRONIC_SPLIT_BYTES', 1):
                other, events = self.simulate(retention='ok', **options)
            self.assertEqual(len(observed), 2)
            self.assertEqual(observed[0], observed[1])
            self.assertEqual(observed[0][0], 2)
            self.assertGreater(observed[0][1], 2*_RECORD.size)
            self.assertEqual(other, calls)
            self.assertEqual(messages(events), messages(trace))
            with patch.object(cp, '_field_width_for_bytes', return_value=1):
                for fault in ('write', 'remote'):
                    self.simulate(retention=fault, **options)

    def test_automatic_field_packs(self):
        from collections import Counter
        for count in (63, 64, 65, 127, 128, 129, 255, 256, 257, 16384):
            ids = range(2*count-1, 0, -2)
            plan = cp._automatic_field_ranges(NS(name='field', ranks=ids))
            if count <= 64:
                self.assertIsNone(plan)
                continue
            spans = list(cp._pack_spans(plan['field'], ids, True))
            self.assertEqual(len(spans), (count+63)//64)
            self.assertEqual(max(b-a for a, b in spans), 64)
            for start, end in spans:
                self.assertEqual(start//256, (end-1)//256)
                self.assertEqual(start, start//cp._FIELD_SAVE_WIDTH*cp._FIELD_SAVE_WIDTH)
        with patch.object(cp, '_field_pack_enabled', return_value=True), patch.object(
                cp, '_group_rank_records', return_value=True):
            baseline, trace = self.simulate(retention='ok', with_frames=True, group_file=True)
            with patch.object(cp, '_FIELD_SAVE_WIDTH', 1):
                calls, split_trace = self.simulate(retention='ok', with_frames=True, group_file=True)
                self.assertEqual(calls, baseline)
                # Exscan sends one scalar. Its value includes the extra filename.
                def messages(events):
                    return Counter(e[:2] if e[0] == 'Exscan' else e for e in events)
                self.assertEqual(messages(trace), messages(split_trace))
                for fault in ('write', 'remote'):
                    self.simulate(retention=fault, with_frames=True, group_file=True)

    @patch.object(cp, '_group_electronic_enabled', lambda: True)
    def test_scheduled_electronic_capacity(self):
        plan = ParallelPlan.regular(field_ranks=16384, material_groups=9744,
                                    ranks_per_group=64, points_per_group=8)
        limit = cp._ELECTRONIC_SPLIT_BYTES
        def forecast(sizes, previous=None):
            proof = NS(files=[(cp._group_file(rank), (1, 2, size, 0, 0)) for rank, size in sizes])
            with patch.object(cp, '_electronic_cut', return_value=32):
                return cp._scheduled_electronic_ranges(plan, proof.files, previous or {}, None)
        self.assertFalse(forecast([]))
        self.assertFalse(forecast([(16384, limit)]))
        selected = forecast([(16384+64*i, limit+i) for i in range(100)])
        self.assertEqual(len(selected), 64)
        self.assertEqual({pair[0][2] for pair in selected.values()}, {16384+64*i for i in range(36, 100)})
        # A skewed 640k layout: 16 groups at 2 GiB, all others at 512 MiB.
        skew = forecast([(16384+64*i, 2*limit if i < 16 else limit//2) for i in range(9744)])
        self.assertEqual(len(skew), 16)
        self.assertEqual(max((b-a)*(2*limit//64) for pair in skew.values() for a, b, _ in pair), limit)
        previous = forecast([(16384, limit+2)])
        self.assertEqual(previous, forecast([(16384, limit//2+1), (16416, limit//2+1)], previous))
        self.assertFalse(forecast([(16384, limit//2), (16416, limit//2)]))

    def test_manifest_digest_inventory_only(self):
        from io import BytesIO
        from salmonpy import _checkpoint_inventory as inv
        for lines in ([b'abc\n', b'\t\n', b'last\n'], [b'x'*(4 << 20)+b'\n', b'last\n']):
            inventory = inv.BLOCK_PREFIX + b''.join(lines)
            slots = bytearray()
            offset = len(inv.BLOCK_PREFIX)
            for line in lines:
                slots.extend(inv._slot(offset, len(line), hashlib.sha256(line).digest()))
                offset += len(line)
            expected = inventory + b'},\n' + inv.RANGE_PREFIX + slots + b'",\n'
            # No slots or tail available to the writer-side digest.
            digest = inv.scheduled_manifest_digest(BytesIO(inventory), offset, len(lines))
            self.assertEqual(digest.digest(), hashlib.sha256(expected).digest())
            for ranks in (len(lines)-1, len(lines)+1):
                with self.assertRaises(ValueError):
                    inv.scheduled_manifest_digest(BytesIO(inventory), offset, ranks)
            with self.assertRaises(ValueError):
                inv.scheduled_manifest_digest(BytesIO(inventory[:-1]), offset, len(lines))

    def test_scheduled_manifest_no_root_reparse(self):
        from salmonpy import _checkpoint_inventory as inv
        with patch.object(inv, '_scan_fixed_blocks', side_effect=AssertionError('manifest reparse')), \
                patch.object(inv, 'FileIndex', side_effect=AssertionError('duplicate inventory')), \
                patch.object(cp, '_group_rank_records', return_value=True), \
                patch.object(cp, '_field_pack_enabled', return_value=True):
            self.simulate(retention='ok', with_frames=True, group_file=True, direct=True)

    def test_publication_stamp_binding(self):
        from salmonpy.examples import _field_history as history
        manifest = (1, 2, 3, 4, 5)
        member = (1, 8, 9, 10, 11)
        index = {'frames.json': 'sha'}
        def capture(stamps):
            return dict(history._publication_members(0, index, stamps))
        with patch.object(history, '_member_stamp', return_value=manifest) as stat:
            self.assertEqual(capture({'frames.json': cp._STAMP.pack(*member)})['frames.json'], member)
            stat.assert_called_once_with(0, 'complete.json')
            with self.assertRaisesRegex(ValueError, 'missing checkpoint member stamp'):
                capture({'wrong': member})
            with self.assertRaisesRegex(ValueError, 'unexpected checkpoint member stamp'):
                capture({'frames.json': member, 'extra': member})
        remote = (7, *member[1:])
        with patch.object(history, '_member_stamp', side_effect=[manifest, member]):
            self.assertEqual(capture({'frames.json': remote})['frames.json'], member)
        with patch.object(history, '_member_stamp', side_effect=[manifest, manifest]):
            with self.assertRaisesRegex(ValueError, 'member changed'):
                capture({'frames.json': remote})

    def test_lost_extent_stamp_protects_old_generation(self):
        verify = cp.verify_extent
        def lose(path, report, base, *, observe):
            if path.parent.name == 'checkpoint-00000002':
                observe = None
            return verify(path, report, base, observe=observe)
        with patch.object(cp, 'verify_extent', lose), patch.object(cp, '_field_pack_enabled', return_value=True), \
                patch.object(cp, '_group_rank_records', return_value=True):
            for width in (256, 2):
                with patch.object(cp, '_WRITE_GROUP', 2), patch.object(cp, '_PUBLICATION_WIDTH', width):
                    self.simulate(retention='lost_stamp', with_frames=True, group_file=True, direct=True)

    @patch.object(cp, '_group_electronic_enabled', lambda: True)
    def test_bounded_electronic_selection(self):
        plan = ParallelPlan.regular(field_ranks=16384, material_groups=9744,
                                    ranks_per_group=64, points_per_group=8)
        limit = cp._ELECTRONIC_SPLIT_BYTES
        groups = cp._plan_groups(plan)
        reads = []
        original = type(groups).__getitem__
        def tracked(self, gid):
            reads.append(gid)
            return original(self, gid)
        def files(hot):
            for i in reversed(range(9744)):
                yield cp._group_file(16384+64*i), (1, 2, limit+int(i < hot))
        def cut(group, spans, sizes, fd, *, offsets=None):
            self.assertLessEqual(len(sizes), 64)
            return 17
        with patch.object(type(groups), '__getitem__', tracked), patch.object(cp, '_electronic_cut', cut):
            for hot in (0, 16, 100):
                reads.clear()
                result = cp._scheduled_electronic_ranges(plan, files(hot), {}, None)
                self.assertEqual(len(reads), min(64, hot))
                self.assertEqual([pair[0][2] for pair in result.values()],
                                 [16384+64*i for i in range(hot if hot <= 64 else 0)])
        # The two halves may both be below threshold and arrive in either order.
        irregular = NS(groups=(SolverGroup('odd', (8, 1), (7,)), SolverGroup('other', (4, 2), (9,))))
        prior = {'odd': [[0, 1, 8], [1, 2, 1]]}
        parts = [(cp._group_file(i), (1, 2, limit//2+1)) for i in (1, 8)]
        self.assertEqual(cp._scheduled_electronic_ranges(irregular, parts, prior, None), prior)
        with self.assertRaisesRegex(ValueError, 'missing scheduled electronic pack: electronic-8[.]group'):
            cp._scheduled_electronic_ranges(irregular, parts[:1], prior, None)

    @patch.object(cp, '_group_electronic_enabled', lambda: True)
    def test_irregular_selection_reuses_participant_index(self):
        from array import array
        # 9,744 groups with interleaved ranks and non-monotone leader IDs.
        reads = []
        class Groups:
            def __iter__(self):
                raise AssertionError('unexpected full layout scan')

            def __getitem__(self, gid):
                reads.append(gid)
                leader = 16384 + 9743 - gid
                return SolverGroup(f'g{gid}', range(leader, 640000, 9744), (gid,))

        owners = array('I', [9744])*16384
        owners.extend(array('I', range(9743, -1, -1))*64)
        plan = NS(groups=Groups())
        for hot in (0, 16, 100):
            reads.clear()
            files = [(cp._group_file(16384+i), (1, 2, cp._ELECTRONIC_SPLIT_BYTES+int(i < hot)))
                     for i in reversed(range(9744))]
            with patch.object(cp, '_electronic_cut', return_value=17):
                result = cp._scheduled_electronic_ranges(plan, files, {}, None, owners=owners)
            self.assertEqual(reads, [9743-i for i in range(min(hot, 64))])
            for name, pair in result.items():
                leader = 16384+9743-int(name[1:])
                self.assertEqual(pair, [[0, 17, leader], [17, 64, leader+17*9744]])
        owners[16384] = 0
        with self.assertRaisesRegex(ValueError, 'leader differs'):
            cp._scheduled_electronic_ranges(plan, files, {}, None, owners=owners)

    def test_shared_electronic_budget(self):
        from itertools import accumulate
        from tools.model_two_level_mpi import verification_plan
        weights = ((5, 3, 4, 4, 4, 4), (3, 3, 3, 3, 3, 3))
        offsets = {i: tuple(accumulate(w, initial=0)) for i, w in enumerate(weights)}
        with patch.object(cp, '_ELECTRONIC_SPLIT_BYTES', 6):
            for spare in range(1, 8):
                cuts = cp._electronic_refinements(offsets, {0: 24, 1: 18}, spare+2)
                self.assertLessEqual(sum(len(v or (0,)) for v in cuts.values()), spare+2)
                model = verification_plan(dict.fromkeys(weights, 1), spare+2)
                for i, w in enumerate(weights):
                    self.assertEqual(cuts.get(i) or (), model[w][:-1] if len(model[w]) > 2 else ())
            # A single indivisible member prevents any reduction in global peak.
            self.assertEqual(cp._electronic_refinements({0: (0, 20, 21, 22)}, {0: 22}, 5), {0: None})

    def test_electronic_budget_against_all_partitions(self):
        from itertools import accumulate, combinations, product

        def options(row):
            for n in range(len(row)):
                for cuts in combinations(range(1, len(row)), n):
                    ends = (0, *cuts, len(row))
                    yield n, max(sum(row[i:j]) for i, j in zip(ends, ends[1:]))

        for rows in (((4, 4, 4), (2, 2, 2, 2, 2, 2), (3, 3)),
                     ((1, 1, 18), (6, 7, 4), (8, 6)),
                     ((3, 3, 3), (4, 4, 4, 4), (3, 3, 3))):
            totals = {i: sum(row) for i, row in enumerate(rows)}
            prefixes = {i: tuple(accumulate(row, initial=0)) for i, row in enumerate(rows)}
            candidates = [(max(p for _, p in plan), sum(n for n, _ in plan))
                          for plan in product(*(options(row) for row in rows))]
            for target, budget in product((1, 7), range(6)):
                with patch.object(cp, '_ELECTRONIC_SPLIT_BYTES', target):
                    result = cp._electronic_refinements(prefixes, totals, budget)
                actual = []
                for i, row in enumerate(rows):
                    if i not in result:
                        actual.append((0, sum(row)))
                    elif result[i] is None:
                        actual.append(min(pair for pair in options(row) if pair[0] == 1))
                    else:
                        edges = (0, *result[i], len(row))
                        actual.append((len(edges)-2, max(sum(row[a:b]) for a, b in zip(edges, edges[1:]))))
                score = max(target, max(p for _, p in actual)), sum(n for n, _ in actual)
                self.assertEqual(score, min((max(target, p), n) for p, n in candidates if n <= budget))

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_byte_balanced_electronic_packs(self):
        from salmonpy._checkpoint_inventory import _RECORD
        ranks = (9, 3, 7, 1)
        group = SolverGroup('matter', ranks, (10, 12))
        plan = NS(groups=(group,))
        with TemporaryDirectory() as tmp, patch.object(cp, '_ELECTRONIC_SPLIT_BYTES', 1):
            def forecast(folder, previous, weights, history=None, observations=None):
                root = Path(tmp)/folder
                root.mkdir()
                files = []
                for a, b, owner in previous.get('matter', [(0, 4, 9)]):
                    name = cp._group_file(owner)
                    pos = (b-a)*2*_RECORD.size
                    header = bytearray()
                    for rank, weight in zip(ranks[a:b], weights[a:b]):
                        for n in (weight//2, weight-weight//2):
                            header.extend(_RECORD.pack(rank, pos, n, bytes(32)))
                            pos += n
                    with (root/name).open('xb') as stream:
                        stream.write(header)
                        stream.truncate(pos)
                    files.append((name, (1, 2, pos, 0, 0)))
                fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    with patch.object(os, 'pread', wraps=os.pread) as reads:
                        result = cp._scheduled_electronic_ranges(plan, files, previous, fd, history=history, observations=observations)
                    from tools.model_two_level_mpi import electronic_forecast
                    model = electronic_forecast([w+2*_RECORD.size for w in weights])
                    if observations is None:
                        self.assertEqual(result['matter'][0][1], model['next_cut'])
                    self.assertEqual(sum(c.args[1] for c in reads.call_args_list), 8*_RECORD.size)
                    return result
                finally:
                    os.close(fd)
            weights = (9000, 1000, 1000, 1000)
            first = forecast('a', {}, weights)
            self.assertEqual(first['matter'], [[0, 1, 9], [1, 4, 3]])
            self.assertEqual(forecast('b', first, weights), first)
            moved = forecast('c', first, weights[::-1])
            self.assertEqual(moved['matter'], [[0, 3, 9], [3, 4, 1]])
            history, layout = {}, {}
            for i, expected in enumerate((1, 3, 1, 1, 3, 1, 3, 3)):
                observations = {}
                reverse = i % 2 or i >= 6
                layout = forecast(f'cycle{i}', layout, weights[::-1] if reverse else weights,
                                  history, observations)
                self.assertEqual(layout['matter'][0][1], expected)
                self.assertEqual(observations['matter'][-1], 3 if reverse else 1)
                self.assertLessEqual(len(observations['matter']), 3)
                history = observations
                domain = Domain(4)
                def assign(rank):
                    context = NS(group=group, solver_comm=NS(rank=rank))
                    return cp._admit_pack_layout(domain.endpoint(rank), None, layout if rank == 0 else None, context)
                with ThreadPoolExecutor(4) as pool:
                    actual = list(pool.map(assign, range(4)))
                self.assertEqual([tuple(ids) for ids, _ in actual],
                                 [ranks[:expected]]*expected + [ranks[expected:]]*(4-expected))
            for layout, cut in ((first, 1), (moved, 3)):
                domain = Domain(4)
                def worker(i):
                    context = NS(group=group, solver_comm=NS(rank=i))
                    return cp._admit_pack_layout(domain.endpoint(i), None, layout if i == 0 else None, context)
                with ThreadPoolExecutor(4) as pool:
                    actual = list(pool.map(worker, range(4)))
                self.assertEqual([(tuple(ids), ordinal) for ids, ordinal in actual],
                                 [(ranks[:cut], i) if i < cut else (ranks[cut:], i-cut) for i in range(4)])
            with patch.object(cp, '_ELECTRONIC_EXTRA_FILES', 1):
                self.assertEqual(forecast('d', moved, (1000,)*4)['matter'], [[0, 2, 9], [2, 4, 7]])
            # The total fits two 1900-byte packs, but three indivisible
            # 1112-byte rank records cannot be placed in just two packs.
            with patch.object(cp, '_ELECTRONIC_SPLIT_BYTES', 1900):
                uneven = forecast('uneven', moved, (1000, 1000, 1000, 200), observations={})
                self.assertEqual(uneven['matter'], [[0, 1, 9], [1, 2, 3], [2, 4, 7]])
            # Three cuts fit the existing budget. Reuse the same eight header
            # records even when they belong to four separate files.
            layout = forecast('wide', moved, (1000,)*4, observations={})
            self.assertEqual(layout['matter'], [[i, i+1, rank] for i, rank in enumerate(ranks)])
            self.assertEqual(forecast('again', layout, (1000,)*4, observations={}), layout)
            with patch.object(cp, '_ELECTRONIC_EXTRA_FILES', 1):
                shrunk = forecast('tight', layout, (1000,)*4,
                                  history={'matter': ((1, 2, 3), 2, (1, 2, 3))}, observations={})
                self.assertEqual(shrunk['matter'], [[0, 2, 9], [2, 4, 7]])
            domain = Domain(4)
            with ThreadPoolExecutor(4) as pool:
                actual = list(pool.map(assign, range(4)))
            self.assertEqual([(tuple(ids), pos) for ids, pos in actual], [((r,), 0) for r in ranks])
            self.assertEqual(domain.trace, ['collective']*4)

    def test_automatic_electronic_packs(self):
        from collections import Counter
        def messages(events):
            return Counter(e[:2] if e[0] == 'Exscan' else e for e in events)
        opts = dict(with_frames=True, group_file=True, direct=True)
        with patch.object(cp, '_field_pack_enabled', return_value=True), patch.object(
                cp, '_FIELD_SAVE_WIDTH', 1), patch.object(cp, '_group_rank_records', return_value=True):
            baseline, trace = self.simulate(retention='ok', **opts)
            with patch.object(cp, '_ELECTRONIC_SPLIT_BYTES', 1), patch.object(
                    cp, '_scheduled_electronic_ranges', wraps=cp._scheduled_electronic_ranges) as select:
                calls, events = self.simulate(retention='ok', **opts)
                self.assertEqual([list(call.kwargs['owners']) for call in select.call_args_list],
                                 [[0, 1, 0, 1]]*3)
                self.assertEqual(calls, baseline)
                self.assertEqual(messages(events), messages(trace))
                for fault in ('write', 'remote'):
                    self.simulate(retention=fault, **opts)

    def test_validated_save_topology(self):
        from salmonpy import checkpointing as ck
        from collections import Counter
        records = []
        grouped = cp._group_electronic_enabled()
        baseline = self.simulate(group_file=grouped, admission=records)
        import weakref
        previous = []
        init = ck._ParticipantRows.__init__
        def observe(rows, *args):
            if previous:
                self.assertIsNone(previous[-1](), 'previous declaration table still retained')
            init(rows, *args)
            previous.append(weakref.ref(rows))
        # Mock.call_args would keep the previous participant table alive.
        original_digest = ck._compatibility_digest
        digest_calls = []
        def counted_digest(record):
            digest_calls.append(original_digest(record))
            return digest_calls[-1]

        with patch.object(ParallelPlan, 'validate', side_effect=AssertionError('repeat validation')), \
                patch.object(ck, '_ParticipantRows', type('ObservedRows', (ck._ParticipantRows,), {'__init__': observe})), \
                patch.object(ck, '_groups', wraps=ck._groups) as expand, \
                patch.object(ck, '_compatibility_digest', counted_digest):
            calls = self.simulate(group_file=grouped, validated=True, admission=records)
            self.assertEqual(len(digest_calls), 1)
            self.assertEqual(len(previous), 2)
            self.assertEqual(expand.call_count, 0)
            self.assertEqual(calls, baseline)
            self.assertEqual(records[0], records[1])
            self.simulate('plan_swap', validated=True, group_file=grouped)

    def test_validated_retention_topology(self):
        from collections import Counter
        opts = dict(retention='ok', with_frames=True, group_file=True)
        calls, trace = self.simulate(**opts)
        other, optimized = self.simulate(validated=True, **opts)
        self.assertEqual(calls, other)
        self.assertEqual(Counter(trace), Counter(optimized))
        for fault in ('remote', 'late_slot'):
            self.simulate(validated=True, retention=fault, with_frames=True, group_file=True)

    def test_validated_save_at_scale(self):
        from salmonpy import distributed as d, checkpointing as ck
        plan = ParallelPlan.regular(field_ranks=16384, material_groups=9744,
                                    ranks_per_group=64, points_per_group=8)
        groups = d._plan_groups(plan)
        rank = 639999
        location = {'save_counts': (0, 1)}
        d._regular_location(groups, rank, location)
        self.assertEqual(location['save_counts'], (77952, 8))
        self.assertEqual(location['shared_slots'], 8)
        gid = location['group']
        group = groups.pinned.setdefault(gid, groups[gid])
        layout = d._CheckpointLayout(plan, group, gid, 0, 640000, *location['save_counts'])
        context = NS(plan=plan, _validated_plan=plan, group=group, group_id=gid, _writer_group=0,
                     solver_comm=NS(rank=63, size=64), _checkpoint_layout=layout)
        original = type(groups).__getitem__
        with patch.object(type(groups), '__getitem__', autospec=True, side_effect=original) as access:
            out = ck._SaveTopology(context, NS(rank=rank, size=640000))
            self.assertEqual(len(out.rows), 1)
            self.assertEqual(access.call_count, 1)
        context.solver_comm.rank = 62
        with self.assertRaisesRegex(ValueError, 'plan replaced'):
            out.check(context, rank, 640000)

    def test_streamed_publisher_groups(self):
        from salmonpy import checkpointing as ck, distributed as d
        from dataclasses import asdict
        # Nonzero field index and field ranks on both sides of the material interval.
        plan = ParallelPlan([SolverGroup('g0', (1, 2), (0,)),
                             SolverGroup('f', (31, 0), role='field')] +
                            [SolverGroup(f'g{i}', (2*i+1, 2*i+2), (i,)) for i in range(1, 15)])
        self.assertIsInstance(d._plan_groups(plan), d._RegularGroups)
        rows = ck._SaveGroupRows(plan)
        eager = ck._groups([asdict(g) for g in plan.groups], 32)
        reports = [(None, None, dict(group=g.name, rank=g.ranks[0])) for g in plan.groups]
        actual = ck._ParticipantRows(32, rows, reports)
        expected = ck._ParticipantRows(32, eager, reports)
        self.assertIsNone(actual._owners)
        self.assertEqual(list(actual), list(expected))
        self.assertEqual(actual[-1], expected[-1])
        with self.assertRaises(IndexError):
            actual[32]
        lazy = dict(groups=rows, participants=actual)
        full = dict(groups=eager, participants=list(expected))
        self.assertEqual(rows.admission_digest(lazy), ck._metadata_digest(full))
        reports[0][2]['states'] = [{'rank': None, 'label': '場'}]
        lazy['participants'] = ck._ParticipantRows(32, rows, reports)
        full['participants'] = list(lazy['participants'])
        self.assertEqual(rows.admission_digest(lazy), ck._metadata_digest(full))
        self.assertEqual(ck._compatibility_digest(lazy), ck._compatibility_digest(full))
        self.assertEqual(''.join(cp._completion_chunks(lazy)), ''.join(cp._completion_chunks(full)))

    def test_grouped_manifest_roundtrip(self):
        from salmonpy import checkpointing as ck
        from copy import deepcopy
        groups = [dict(name=str(i), role='material', ranks=list(range(i, 640, 10)),
                       point_ids=[i]) for i in range(10)]
        reports = [(None, None, dict(group=str(i), rank=i, field=None,
                                     states={str(i): {'label': '場', 'value': 1.0}}))
                   for i in range(10)]
        record = dict(schema='salmonpy.direct-compatibility/1', groups=groups,
                      participants=ck._ParticipantRows(640, groups, reports))
        original = dict(compatibility=record, ranks=640)
        packed = dict(original, compatibility=ck._disk_compatibility(record))
        with patch.object(ck._ParticipantRows, '__getitem__', side_effect=AssertionError('expanded')):
            text = ''.join(cp._completion_chunks(packed))
        self.assertLess(len(text), len(json.dumps(original, indent=2)) // 5)
        decoded = json.loads(text)
        ck._decode_disk_compatibility(decoded)
        self.assertEqual(ck._compatibility_digest(decoded['compatibility']), ck._metadata_digest(record))
        for fault in ('missing', 'swap', 'rank', 'duplicate', 'mixed'):
            broken = deepcopy(packed)
            saved = broken['compatibility']
            bodies = saved['group_declarations']
            if fault == 'missing':
                bodies.pop()
            elif fault == 'swap':
                bodies.reverse()
            elif fault == 'rank':
                bodies[0]['rank'] = True
            elif fault == 'duplicate':
                saved['groups'][1]['ranks'][1] = 0
            else:
                saved['participants'] = []
            with self.assertRaises(ValueError):
                ck._decode_disk_compatibility(broken)

    def test_interleaved_participant_encoding(self):
        from salmonpy import checkpointing as ck
        groups = [dict(name=str(i), ranks=list(range(i, 640, 3))) for i in range(3)]
        reports = [(None, None, dict(group=str(i), states=[{'label': '場', 'rank': i}], rank=i))
                   for i in range(3)]
        rows = ck._ParticipantRows(640, groups, reports)
        lazy = dict(participants=rows, groups=groups)
        full = dict(lazy, participants=list(rows))
        with patch.object(ck._ParticipantRows, '__getitem__', side_effect=AssertionError('expanded')):
            self.assertEqual(ck._compatibility_digest(lazy), ck._metadata_digest(full))
            self.assertEqual(''.join(cp._completion_chunks({'compatibility': lazy})),
                             json.dumps({'compatibility': full}, indent=2, allow_nan=False))

    def test_publisher_topology_at_scale(self):
        from salmonpy import checkpointing as ck, distributed as d
        plan = ParallelPlan.regular(field_ranks=16384, material_groups=9744,
                                    ranks_per_group=64, points_per_group=8)
        groups = d._plan_groups(plan)
        layout = d._CheckpointLayout(plan, groups.field, 0, 0, 640000, 77952, 8)
        context = NS(plan=plan, _validated_plan=plan, group=groups.field, group_id=0, _writer_group=0,
                     solver_comm=NS(rank=0, size=16384), _checkpoint_layout=layout)
        original = type(groups).__getitem__
        with patch.object(type(groups), '__getitem__', autospec=True, side_effect=original) as access:
            rows = ck._SaveTopology(context, NS(rank=0, size=640000)).rows
            self.assertEqual(len(rows), 9745)
            self.assertEqual(access.call_count, 2)
            self.assertEqual(rows[-1]['ranks'][-1], 639999)
            self.assertEqual(access.call_count, 3)

    @unittest.skipUnless(os.name == 'posix', 'scheduled retention requires POSIX fcntl and directory FDs')
    def test_scheduled_retention_on_fresh_generations(self):
        from collections import Counter
        with patch.object(cp, '_field_pack_enabled', return_value=True), patch.object(
                cp, '_group_rank_records', return_value=True):
            calls, trace = self.simulate(retention='ok', with_frames=True, group_file=True)
            # The keep-all baseline never accepts a retirement receipt.
            # Give each generation independent data even without clone support.
            from salmonpy import _checkpoint_frames as cf

            def private_part(state, previous, part, links):
                state.seed(part, previous)

            with patch.object(cf, '_share_part', private_part):
                original, baseline = self.simulate(retention='baseline', with_frames=True, group_file=True)
            self.assertEqual(calls, original)
            self.assertEqual(Counter(trace), Counter(baseline))

    @unittest.skipUnless(os.name == 'posix', 'scheduled retention requires POSIX fcntl and directory FDs')
    def test_scheduled_retention_without_clones(self):
        from salmonpy import _checkpoint_frames as cf
        import shutil

        def private_copy(source, destination, *, probe=False):
            if not probe:
                shutil.copyfile(source, destination)
            return False

        with patch.object(cf, '_copy_private', private_copy):
            self.test_scheduled_retention_on_fresh_generations()

    def test_hierarchical_retention(self):
        opts = dict(with_frames=True, group_file=True)
        with patch.object(cp, '_WRITE_GROUP', 2):
            with patch.object(cp, '_PUBLICATION_WIDTH', 256):
                _, flat = self.simulate(retention='ok', **opts)
            with patch.object(cp, '_PUBLICATION_WIDTH', 2):
                _, tree = self.simulate(retention='ok', **opts)
                for fault in ('remote', 'late_new'):
                    self.simulate(retention=fault, **opts)
        for tag in (27116, 27117, 27118):
            def messages(trace):
                return [e for e in trace if isinstance(e, tuple) and e[-1] == tag]
            self.assertEqual(len(messages(tree)), len(messages(flat)))
            self.assertEqual(len(messages(tree)), 6)
            self.assertEqual(sum(0 in e[:2] for e in messages(tree)), 3)

    def test_scheduled_retention_storage_failures(self):
        for mode in ('write', 'remote', 'extra', 'reader', 'rename', 'partial',
                     'symlink', 'replaced', 'replace_new', 'late_old', 'late_new', 'late_manifest', 'late_slot'):
            with self.subTest(mode=mode):
                self.simulate(retention=mode, with_frames=True, group_file=True)

    def test_sparse_failure_tree_uneven_world(self):
        from salmonpy.checkpointing import _save_failures
        for failed in ((4,), (0, 1, 3, 4), tuple(range(5))):
            domain = Domain(5)
            def worker(rank):
                comm = domain.endpoint(rank)
                reason = f'failure {rank}' if rank in failed else None
                return _save_failures(comm, comm, str(rank), reason)
            with ThreadPoolExecutor(5) as pool:
                reports = list(pool.map(worker, range(5)))
            expected = [(r, str(r), f'failure {r}') for r in failed]
            self.assertEqual(reports, [expected] * 5)

    def test_shared_slot_boundary(self):
        from salmonpy.distributed import _plan_entries
        for sizes, expected in (((8, 3, 2), 3), ((2, 8, 8), 8), ((8,), 1)):
            groups = [SolverGroup('field', (0,), role='field')]
            start = 0
            for i, size in enumerate(sizes, 1):
                groups.append(SolverGroup(f'matter{i}', (i,), tuple(range(start, start+size))))
                start += size
            location = {'save_counts': (0, 1)}
            list(_plan_entries(ParallelPlan(tuple(groups)), 0, location))
            self.assertEqual(location['shared_slots'], expected)
            self.assertEqual(location['save_counts'], (sum(sizes), max(sizes)))

    def test_uneven_save_vote_transition(self):
        from salmonpy import checkpointing as ck, distributed as d
        plan = ParallelPlan((SolverGroup('field', (0,), role='field'),
                             SolverGroup('short', (1,), (10, 11, 12)),
                             SolverGroup('long', (2,), tuple(range(20, 28))),
                             SolverGroup('early', (3,), (30, 31))))
        for failure in (None, (1, 2), (2, 3), (2, 7)):
            world, leaders = Domain(4), Domain(4)
            calls, votes = [0]*4, [0]*4

            def worker(rank):
                group = plan.groups[rank]
                location = {'save_counts': (0, 1)}
                list(d._plan_entries(plan, rank, location))
                layout = d._CheckpointLayout(plan, group, rank, 0, 4, *location['save_counts'],
                                             shared_slots=location['shared_slots'])
                peer = leaders.endpoint(rank)
                def vote(send, recv):
                    votes[rank] += 1
                    peer.Allreduce(send, recv)
                ctx = NS(plan=plan, group=group, group_id=rank, _writer_group=0,
                         _validated_plan=plan, _checkpoint_layout=layout,
                         solver_comm=NS(size=1, rank=0), leaders=NS(rank=rank, Allreduce=vote))
                comm = world.endpoint(rank)
                topology = ck._SaveTopology(ctx, comm)
                def save():
                    slot = calls[rank]
                    calls[rank] += 1
                    if failure == (rank, slot):
                        raise OSError('uneven failure')
                target = ck.CheckpointTarget(None, save=save)
                try:
                    ck.execute_checkpoint(comm, topology, _context=ctx,
                        field=target if rank == 0 else None,
                        states={p: target for p in group.point_ids})
                except RuntimeFailure as exc:
                    return str(exc)

            # Isolate callback scheduling after successful admission.
            with patch.object(ck, 'check_checkpoint_compatibility', return_value={}), ThreadPoolExecutor(4) as pool:
                reports = list(pool.map(worker, range(4)))
            self.assertEqual(votes, [2]*4)
            self.assertEqual(calls, [1, 3, failure[1]+1 if failure else 8, 2])
            self.assertEqual(reports, [reports[0]]*4)
            if failure:
                self.assertIn(f'failure at slot {failure[1]}:', reports[0])
                self.assertIn('uneven failure', reports[0])
            else:
                self.assertIsNone(reports[0])

    def test_grouped_save_votes(self):
        from collections import Counter
        trace = []
        self.simulate(points=tuple(range(10, 18)), validated=True, slot_trace=trace)
        self.assertFalse(any(kind == 'leaders' for kind, _ in trace))
        self.assertEqual(Counter(trace)['local', 2], 6)
        trace.clear()
        # Without the validated bound, keep every representative vote.
        self.simulate(points=tuple(range(10, 18)), validated=True, slot_trace=trace, shared_slots=None)
        counts = Counter(trace)
        for rank in range(4):
            self.assertEqual(counts['world', rank], 5)  # three outer votes plus two slots
            self.assertEqual(counts['local', rank], 6 if rank in (0, 2) else 0)
            self.assertEqual(counts['leaders', rank], 6 if rank in (0, 3) else 0)
        for fault in ('middle_vote', 'leader_vote', 'last_vote'):
            self.simulate(fault, validated=True, points=(10, 12, 14, 16), individual=True)

    def test_simultaneous_save_failures_stop_all_ranks(self):
        self.simulate('simultaneous', validated=True, individual=True)

    def test_validated_retention_write_failures(self):
        self.simulate(retention='write', validated=True, points=(10, 12, 14, 16),
                      with_frames=True, group_file=True)
        self.simulate(retention='write', with_frames=True, group_file=True, validated=True)

    def test_one_and_eight_points_use_only_existing_slot_votes(self):
        single = self.simulate(points=(10,))
        from collections import Counter
        from functools import wraps
        points = (10, 12, 25, 33, 41, 54, 60, 900)
        endpoint = Domain.endpoint
        def tracked(domain, rank):
            comm = endpoint(domain, rank)
            def counted(method):
                @wraps(method)
                def wrapper(*args, **kwargs):
                    with domain.lock:
                        counts[domain.size, rank, method.__name__] += 1
                    return method(*args, **kwargs)
                return wrapper
            for name in ('send', 'recv', 'gather', 'allgather', 'bcast', 'Allreduce', 'Exscan'):
                setattr(comm, name, counted(getattr(comm, name)))
            return comm
        with patch.object(Domain, 'endpoint', tracked):
            counts = Counter()
            self.simulate(points=points, individual=True)
            baseline, counts = counts, Counter()
            eight = self.simulate(points=points)
            self.assertTrue(baseline)
            self.assertEqual(counts, baseline)
            self.assertEqual(single, eight)
            if os.name != 'posix':
                return  # The remaining comparisons force shared POSIX packs.
            counts = Counter()
            with patch.object(cp, '_group_rank_records', return_value=True):
                self.simulate(points=points, group_file=True)
            self.assertEqual(counts, baseline)
            for native in (True, False):
                counts = Counter()
                self.simulate(group_file=True, native=native)
                before, counts = counts, Counter()
                with patch.object(cp, '_field_pack_enabled', return_value=True):
                    self.simulate(group_file=True, native=native)
                self.assertEqual(counts, before)

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_field_verification_owners(self):
        ids = range(513, 0, -2)
        rows = cp._automatic_field_ranges(NS(name='field', ranks=ids))['field']
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for i, rank in enumerate(ids):
                first = i//cp._FIELD_SAVE_WIDTH*cp._FIELD_SAVE_WIDTH
                pack = cp._FieldPack(root, ids[first:first+cp._FIELD_SAVE_WIDTH], i-first, False)
                pack.write_member('field', rank, str(rank).encode())
            self.assertEqual(len(list(root.iterdir())), 5)
            for start, stop, leader in rows:
                pack = cp._FieldPack(root, ids[start:stop], 0, False)
                self.assertEqual(pack.path.name, cp._field_pack_name(leader))
                self.assertEqual(pack.checksum(), hashlib.sha256(pack.path.read_bytes()).hexdigest())
            with pack.path.open('r+b') as stream:
                stream.seek(-1, 2)
                stream.write(b'!')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                pack.checksum()

    def test_field_pack_publication(self):
        with patch.object(cp, '_field_pack_enabled', return_value=True), patch.object(
                cp, '_group_rank_records', return_value=True):
            self.simulate(native=True, packed=True, group_file=True)
            self.simulate(with_frames=True, group_file=True)
            for fault in ('field_corrupt', 'field_missing'):
                with self.subTest(fault=fault):
                    self.simulate(fault, group_file=True)

    def test_field_pack_partial_block_coverage(self):
        ranks = list(range(513, 0, -2))
        field = dict(name='field', role='field', ranks=ranks, point_ids=[])
        metadata = dict(ranks=514, field_pack_width=256, signature={'groups': [field]})
        def ranges(*args, assigned):
            return [(rank,) for rank in assigned]
        def load(source, rows, stamp):
            return [(f'field-{rank}.pack', '') for rank, in rows if rank in writers]
        def worker(rank):
            context = NS(group_id=0, group=NS(**field), solver_comm=domain.endpoint(rank))
            return cp._group_shard(root, (0, None), metadata, context)
        with TemporaryDirectory() as folder, ThreadPoolExecutor(5) as pool, \
                patch.object(cp, 'local_ranges', side_effect=ranges), \
                patch.object(cp, 'load_ranges', side_effect=load):
            root = Path(folder)
            (root / 'complete.json').touch()
            for writers in ((513, 1), (513,), (513, 3)):
                domain = Domain(5)
                reports = list(pool.map(worker, range(5)))
                error, coverage = reports[0][1]
                self.assertIsNone(error)
                self.assertEqual('field-pack' in coverage, writers == (513, 1))

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_field_pack_ordinals_and_partial_block(self):
        self.assertTrue(cp._field_pack_enabled(640000))
        ranks = range(32767, 0, -2)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertEqual(len({cp._FieldPack(root, ranks, i, False).path
                                  for i in range(len(ranks))}), 64)
            ranks = ranks[:257]
            def emit(i):
                pack = cp._FieldPack(root, ranks, i, True)
                for stem in pack.points:
                    path = root / pack.member(stem, ranks[i])
                    path.write_bytes(path.name.encode() * (i+1))
                    pack.consume(stem, path, ranks[i])
            with ThreadPoolExecutor(12) as pool:
                list(pool.map(emit, reversed(range(len(ranks)))))
            self.assertEqual(len(list(root.iterdir())), 2)
            for first in (0, 256):
                pack = cp._FieldPack(root, ranks, first, True)
                self.assertEqual(pack.checksum(), hashlib.sha256(pack.path.read_bytes()).hexdigest())
                with pack.path.open('rb') as stream:
                    for i, rank in enumerate(pack.ranks):
                        for stem, j in pack.points.items():
                            start, n, _ = cp.read_record_range(stream, i*2+j, pack.slots, rank)
                            stream.seek(start)
                            self.assertEqual(stream.read(n), f'{stem}-{rank}.bin'.encode()*(first+i+1))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                emit(256)
            with self.assertRaisesRegex(ValueError, 'range'):
                cp._FieldPack(root, range(32767, 0, -2)[:258], 256, True).checksum()


    def test_group_checkpoint_and_failures(self):
        self.simulate(group_file=True, native=True, packed=True)
        self.simulate(group_file=True, points=(10,))
        for fault in ('empty', 'missing', 'symlink', 'group_corrupt'):
            with self.subTest(fault=fault):
                self.simulate(fault, group_file=True)

    def test_group_archive_manifest_coverage(self):
        owners = [7, 1, 3, 5]
        group = dict(name='matter', role='material', ranks=owners, point_ids=[9, 17])
        metadata = dict(ranks=8, signature={'groups': [group]}, electronic_groups=True)
        def ranges(*args, assigned):
            return [(owner,) for owner in assigned]
        def load(source, rows, stamp):
            return [(name, '0'*64) for rank, in rows if rank == 7 and name]
        def worker(rank):
            context = NS(group_id=0, group=NS(**group), solver_comm=domain.endpoint(rank))
            return cp._group_shard(root, (0, None), metadata, context)
        with TemporaryDirectory() as folder, ThreadPoolExecutor(6) as pool, \
                patch.object(cp, 'local_ranges', side_effect=ranges), \
                patch.object(cp, 'load_ranges', side_effect=load):
            root = Path(folder)
            (root / 'complete.json').touch()
            for size in (2, 6):
                for name in ('electronic-7.group', 'electronic-1.group', None):
                    domain = Domain(size)
                    reports = list(pool.map(worker, range(size)))
                    error, coverage = reports[0][1]
                    self.assertIsNone(error)
                    self.assertEqual('electronic-group' in coverage, name == 'electronic-7.group')

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_batched_extent_locks(self):
        import fcntl
        ranks = tuple(range(127, 0, -2))
        points = (8, 1, 3, 12, 7, 99, 11, 22)
        response = NS(states={p: NS(native=True) for p in points})
        lock = fcntl.lockf
        events = []

        def trace(fd, cmd, *args):
            if cmd == fcntl.LOCK_EX:
                events.append(fd)
            return lock(fd, cmd, *args)

        def emit(rank):
            pack = cp._ElectronicGroup(root, response, ranks)
            for point in points:
                data = bytearray([rank, point]) * (point+rank)
                pack.write_member(point, rank, data)
                data[:] = bytes(len(data))
            self.assertFalse(pack.pending)
            self.assertFalse(pack.remaining)

        for limit, expected in ((1, 512), (32, 64)):
            with TemporaryDirectory() as tmp, patch.object(cp, '_BATCH_MEMBERS', limit), \
                    patch.object(fcntl, 'lockf', trace), ThreadPoolExecutor(12) as pool:
                root = Path(tmp)
                events.clear()
                list(pool.map(emit, ranks))
                self.assertEqual(len(events), expected)
                pack = cp._ElectronicGroup(root, response, ranks)
                self.assertEqual(pack.checksum(), hashlib.sha256(pack.path.read_bytes()).hexdigest())
                with pack.path.open('rb') as stream:
                    for i, rank in enumerate(ranks):
                        for j, point in enumerate(sorted(points)):
                            start, n, _ = cp.read_record_range(stream, i*8+j, 512, rank)
                            stream.seek(start)
                            self.assertEqual(stream.read(n), bytes([rank, point])*(point+rank))

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_batched_extent_boundaries(self):
        response = NS(states={p: NS(native=True) for p in range(5)})
        with TemporaryDirectory() as tmp, patch.object(cp, '_BATCH_BYTES', 8), \
                patch.object(cp, 'reserve_records', wraps=cp.reserve_records) as reserve:
            pack = cp._ElectronicGroup(Path(tmp), response, [7])
            for point, size in ((2, 3), (0, 4), (1, 9), (4, 2), (3, 6)):
                pack.write_member(point, 7, bytes([point])*size)
                self.assertLess(pack.pending_bytes, 8)
            self.assertEqual([call.args[1::3] for call in reserve.call_args_list],
                             [(0, (4,)), (2, (3,)), (1, (9,)), (3, (6, 2))])
            self.assertEqual(pack.checksum(), hashlib.sha256(pack.path.read_bytes()).hexdigest())
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'overlap.pack'
            with cp.reserve_record(path, 1, 3, 7, 5):
                pass
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                with cp.reserve_records(path, 0, 3, 7, (2, 3, 4)):
                    self.fail('overlapping reservation accepted')
            self.assertEqual(path.read_bytes(), original)

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_64_member_electronic_files(self):
        self.assertEqual(len({cp._group_file(16384+64*g) for g in range(9744)}), 9744)
        self.assertEqual(9744*64, 640000-16384)
        ranks = tuple(range(127, 0, -2))
        points = (8, 1, 3, 12, 7, 99, 11, 22)
        response = NS(states={p: NS(native=True) if p%2 else NS(checkpoint_protocol='salmonpy.direct-state/1')
                              for p in points})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def emit(rank):
                pack = cp._ElectronicGroup(root, response, ranks)
                for point in points:
                    path = root / cp._state_filename(response, point, rank)
                    path.write_bytes(bytes([rank,point])*(point+rank))
                    pack.consume(point, path, rank)
            with ThreadPoolExecutor(12) as pool:
                list(pool.map(emit, ranks))
            pack = cp._ElectronicGroup(root, response, ranks)
            self.assertEqual(list(root.iterdir()), [pack.path])
            self.assertEqual(pack.checksum(), hashlib.sha256(pack.path.read_bytes()).hexdigest())
            with pack.path.open('rb') as stream:
                for i, rank in enumerate(ranks):
                    for j, point in enumerate(sorted(points)):
                        start, n, _ = cp.read_record_range(stream, i*8+j, 512, rank)
                        stream.seek(start)
                        self.assertEqual(stream.read(n), bytes([rank,point])*(point+rank))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                emit(ranks[0])
            swapped = (ranks[0], ranks[2], ranks[1], *ranks[3:])
            with self.assertRaisesRegex(ValueError, 'range'):
                cp._ElectronicGroup(root, response, swapped).checksum()
            response.states[8] = NS(native=True)
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                pack.checksum()

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_rank_record_boundaries_and_corruption(self):
        from salmonpy._checkpoint_inventory import read_rank_record, _entries
        self.assertTrue(cp._group_rank_records(640000))
        self.assertEqual(len({cp.rank_pack(i) for i in range(640000)}), 2500)
        self.assertEqual(_entries(b'\t\n', 255), [])
        with self.assertRaises(ValueError):
            _entries(b'\t\n', 256)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def emit(rank):
                raw = json.dumps(dict(rank=rank, values=[rank]*(rank%13))).encode()
                cp.write_rank_record(root, rank, raw)
            with ThreadPoolExecutor(12) as pool:
                list(pool.map(emit, reversed(range(257))))
            self.assertEqual(len(list(root.iterdir())), 2)
            for first in (0, 256):
                cp.check_rank_pack(root / cp.rank_pack(first), first, 257)
            for i in range(257):
                self.assertEqual(cp._read_packed_index(root, i), dict(rank=i, values=[i]*(i%13)))
                self.assertEqual(len(read_rank_record(root, i)), read_rank_record(root, i, length_only=True))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                emit(255)
            last = root / cp.rank_pack(256)
            with self.assertRaisesRegex(ValueError, 'range'):
                cp.check_rank_pack(last, 256, 258)
            with last.open('r+b') as stream:
                stream.seek(-1, 2)
                stream.write(b'!')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                read_rank_record(root, 256)
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                cp.check_rank_pack(last, 256, 257)

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_disjoint_slot_locks_and_prefixes(self):
        import fcntl
        from salmonpy import _checkpoint_inventory as inv
        lock = fcntl.lockf
        ranges = []

        def trace(fd, mode, length, offset):
            self.assertEqual(mode, fcntl.LOCK_EX)
            ranges.append((offset, length))
            return lock(fd, mode, length, offset)

        ranks = tuple(range(511, 0, -2))
        with TemporaryDirectory() as tmp, ThreadPoolExecutor(12) as pool:
            root = Path(tmp)
            for field in (False, True):
                def declare(i):
                    raw = bytes([i]) * (1 + i*13)
                    if field:
                        pack = cp._FieldPack(root, ranks, i, False)
                        return pack.declare('field', ranks[i], raw)
                    return inv.DeclaredRecord(root/cp.rank_pack(i), i, 256, i, raw)
                ranges.clear()
                with patch.object(fcntl, 'lockf', trace):
                    pending = list(pool.map(declare, reversed(range(256))))
                self.assertEqual(sorted(ranges), [(i*8, 8) for i in range(256)])
                with patch.object(fcntl, 'lockf', side_effect=AssertionError('body lock')), \
                        patch.object(os, 'pread', wraps=os.pread) as reads:
                    list(pool.map(lambda record: record.write(), pending))
                self.assertCountEqual([call.args[1:] for call in reads.call_args_list],
                                      [(8*(i+1), 0) for i in range(256)])
                with self.assertRaisesRegex(ValueError, 'duplicate'):
                    declare(128)
                path = pending[0].path
                digest = (cp._FieldPack(root, ranks, 0, False).checksum() if field
                          else cp.check_rank_pack(path, 0, 256))
                self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
                with path.open('rb') as stream:
                    for i in range(256):
                        pos, size, _ = cp.read_record_range(stream, i, 256, ranks[i] if field else i)
                        stream.seek(pos)
                        self.assertEqual(stream.read(size), bytes([i])*(1+i*13))

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_split_directory_padding_and_integrity(self):
        from salmonpy import _checkpoint_inventory as inv
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/cp.rank_pack(256)
            rows = [b'alpha', b'b', b'gamma']
            pending = [cp.DeclaredRecord(path, i, 256, 256+i, raw) for i, raw in enumerate(rows)]
            for item in reversed(pending):
                item.write()
            original = path.read_bytes()
            self.assertEqual(len(original), 256*56+sum(map(len, rows)))
            self.assertEqual(cp.check_rank_pack(path, 256, 259), hashlib.sha256(original).hexdigest())
            for i, raw in enumerate(rows):
                self.assertEqual(inv.read_rank_record(root, 256+i), raw)
            # Length tag, length, unused length, owner, offset, digest, unused detail, body.
            for pos in (0, 15, 24, 2048, 2056, 2064, 2048+3*48, len(original)-1):
                with self.subTest(pos=pos):
                    altered = bytearray(original)
                    altered[pos] ^= 128
                    path.write_bytes(altered)
                    with self.assertRaises(ValueError):
                        cp.check_rank_pack(path, 256, 259)

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_short_prefix_blocks_publication(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'field.pack'
            record = cp.DeclaredRecord(path, 0, 1, 7, b'field')
            with patch.object(os, 'pread', return_value=record.slot[:-1]):
                with self.assertRaisesRegex(ValueError, 'changed'):
                    record.write()
            self.assertEqual(path.read_bytes(), record.slot)

    @unittest.skipUnless(os.name == 'posix', 'shared packs require POSIX locks and positional I/O')
    def test_invalid_declarations_and_failed_rotation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'rank.pack'
            last = cp.DeclaredRecord(path, 1, 2, 1, b'last')
            with self.assertRaisesRegex(ValueError, 'missing'):
                last.write()
            first = cp.DeclaredRecord(path, 0, 2, 0, b'first')
            with path.open('r+b') as stream:
                stream.write(b'!')
            with self.assertRaisesRegex(ValueError, 'changed'):
                first.write()
        write = cp.DeclaredRecord.write
        pread = os.pread
        inject = local()

        def read(fd, size, offset):
            data = pread(fd, size, offset)
            return data[:-1] if getattr(inject, 'short', False) else data

        for prefix, short in [('ranks-', False), ('field-', False), ('ranks-', True), ('field-', True)]:
            failed = []

            def fail(record):
                if (record.path.parent.name == 'checkpoint-00000002'
                        and record.path.name.startswith(prefix) and record.index == 1):
                    failed.append(record.path.name)
                    if not short:
                        raise OSError('injected body failure')
                    inject.short = True
                try:
                    write(record)
                finally:
                    inject.short = False

            with patch.object(cp, '_field_pack_enabled', return_value=True), patch.object(
                    cp, '_group_rank_records', return_value=True), patch.object(
                    cp.DeclaredRecord, 'write', fail), patch.object(os, 'pread', read):
                self.simulate(retention='write', with_frames=True, group_file=True, direct=True,
                              fail_declared=True)
            self.assertEqual(len(failed), 1)

    def test_rank_record_failure_before_publication(self):
        write = cp.DeclaredRecord.write
        def fail(record):
            if record.path.name.startswith('ranks-') and record.index == 2:
                raise OSError('index failure')
            write(record)
        with patch.object(cp, '_group_rank_records', return_value=True), patch.object(cp.DeclaredRecord, 'write', fail):
            self.simulate('index')

    def test_rank_pack_members_and_donor_coverage(self):
        from zipfile import ZipFile
        from salmonpy._checkpoint_inventory import _entries
        response = NS(states={2: NS(native=True), 17: NS(checkpoint_protocol='salmonpy.direct-state/1'),
                              18: NS(_raw=object())})
        group = dict(ranks=[3, 7], point_ids=[2, 17, 18])
        names = {'electronic-3.zip', 'electronic-7.zip'}
        self.assertEqual(cp._group_coverage(names.__contains__, (), group), {'electronic-pack'})
        self.assertFalse(cp._group_coverage({'electronic-3.zip'}.__contains__, (), group))
        for owner in (3, 7):
            block = {f'rank-3.json': '0'*64, f'electronic-{owner}.zip': '1'*64}
            line = b',' + json.dumps(block).encode()[1:-1] + b'\n'
            if owner == 3:
                self.assertEqual(_entries(line, 3), list(block.items()))
            else:
                with self.assertRaisesRegex(ValueError, 'owner differs'):
                    _entries(line, 3)
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            pack = cp._ElectronicPack(root, 3, cp._binary_points(response), stack)
            for point in (17, 2):
                payload = root / cp._state_filename(response, point, 3)
                payload.write_bytes(bytes([point])*29)
                self.assertLessEqual(len(list(root.iterdir())), 2)
                pack.consume(point, payload)
            self.assertEqual(list(root.iterdir()), [pack.path])
            with ZipFile(pack.path) as archive:
                self.assertEqual(archive.read('worker-3-point-17.bin'), bytes([17])*29)
                self.assertEqual(archive.read('electronic-3-point-2.bin'), bytes([2])*29)
            with self.assertRaisesRegex(ValueError, 'invalid electronic checkpoint members'):
                cp._unpack_electronic(root, root, NS(states={2: NS(native=True)}), 3, [2])

    def test_frame_file_failure_prevents_publication(self):
        self.simulate('frame_file', with_frames=True)

    def test_incremental_publication(self):
        for case in ('success', 'corrupt'):
            with self.subTest(case=case):
                self.simulate(with_frames=True, incremental=case)

    def test_frame_shards_hashed_by_nonzero_writers(self):
        self.simulate(with_frames=True)

    def test_writer_only_hashes_and_nonzero_field_leader(self):
        self.simulate()

    def test_packed_spatial_shards_without_leader_copy(self):
        self.simulate(native=True, packed=True)

    def test_native_and_spatial_shards(self):
        self.simulate(native=True)

    def test_collective_save_failures_before_publication(self):
        for fault in ('frames', 'mkdir', 'index'):
            with self.subTest(fault=fault):
                self.simulate(fault)

    def test_failure_tree_fallback_and_first_reporter(self):
        for size in (1, 3, 7):
            for reduced in (False, True):
                domain = Domain(size)
                def worker(rank):
                    comm = domain.endpoint(rank)
                    world = NS(size=size, rank=rank, bcast=comm.bcast)
                    if reduced:
                        world.Allreduce = comm.Allreduce
                    self.assertIsNone(cp._checkpoint_failure(world, comm, None))
                    error = 'failed' if rank in (size // 2, size - 1) else None
                    return cp._checkpoint_failure(world, comm, error)
                with ThreadPoolExecutor(size) as pool:
                    self.assertEqual(list(pool.map(worker, range(size))),
                                     [f'rank={size // 2}: failed'] * size)

    def test_failures_reach_all_writers_without_publication(self):
        for fault in ('rows', 'shape', 'read', 'change', 'extra', 'missing', 'symlink', 'empty', 'pack'):
            with self.subTest(fault=fault):
                self.simulate(fault)

    def test_malformed_reports(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'rank-0.json').write_bytes(b'index')
            for entries in ({}, {'rank-1.json': 'bad'},
                            {'rank-1.json': bytes(32), 'rank-0.json': bytes(32)}):
                world = NS(rank=0, size=2, recv=lambda source, tag: (None, list(entries.items()), True))
                with ExitStack() as stack, self.assertRaises(ValueError):
                    cp._collect_save_hashes(world, root, ['rank-0.json'], stack, world)


class BatchedInventory(unittest.TestCase):
    def simulate(self, fault=None):
        domain = Domain(4)
        packets = []
        widths = []
        received = []
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = [[f'rank-{rank}.json'] + [f'worker-{rank}-point-{i}.bin' for i in range(9)]
                     for rank in range(4)]
            names[0].append('frames.json')
            for group in names:
                for name in group:
                    (root / name).write_bytes(name.encode())
            if fault == 'duplicate':
                names[1].append(names[0][1])
            if fault == 'read':
                names[1].append('absent.bin')

            def work(rank):
                world = domain.endpoint(rank)
                def send(value, dest, tag):
                    if tag == 27113:
                        packets.append(len(value[1]))
                        widths.extend(len(digest) for _, digest in value[1])
                    else:
                        received.append(dest)
                        if not value[0]:
                            widths.extend(len(digest) for _, digest in value[1][0])
                    world.send(value, dest, tag)
                link = NS(ssend=send, send=send, recv=world.recv)
                error = None
                try:
                    with ExitStack() as stack:
                        files = cp._collect_save_hashes(world, root, names[rank], stack, link)
                        if not rank:
                            self.assertEqual(dict.__len__(files), 0)
                            with (root / 'complete.json').open('w', encoding='utf-8') as stream:
                                json.dump(dict(schema='salmonpy.native-direct/4', ranks=4, files=files), stream, indent=2)
                except (ValueError, RuntimeError, OSError) as exc:
                    error = str(exc)
                errors = world.allgather(error)
                if any(errors):
                    return errors, []
                try:
                    _, token, shard, inventory = cp._distribute_manifest(world, root, False, transport=link)
                    self.assertEqual(token, hashlib.sha256((root / 'complete.json').read_bytes()).hexdigest())
                    self.assertIsNone(inventory)
                    cp._verify_shard(root, shard, rank)
                except (ValueError, OSError) as exc:
                    error, shard = str(exc), []
                return world.allgather(error), shard

            original = cp.FileIndex.packet
            def packet(index, rank):
                if fault == 'packet' and rank == 2:
                    raise OSError('index read failed')
                return original(index, rank)

            with patch.object(cp, '_HASH_BATCH', 3), patch.object(cp.FileIndex, 'packet', packet), \
                    ThreadPoolExecutor(4) as pool:
                results = list(pool.map(work, range(4)))
            self.assertEqual(set(widths), {32})
            self.assertEqual(max(packets), 3)
            self.assertGreater(len(packets), 3)
            if fault is None:
                expected = sorted((n, hashlib.sha256(n.encode()).hexdigest()) for group in names for n in group)
                for rank, (errors, shard) in enumerate(results):
                    self.assertFalse(any(errors))
                    self.assertEqual(shard, expected[rank::4])
                self.assertEqual(received, [3, 2, 1])
            else:
                for errors, _ in results:
                    self.assertEqual(errors, results[0][0])
                    self.assertIn({'duplicate': 'duplicate', 'read': 'rank=1', 'packet': 'index read failed'}[fault],
                                  errors[0])
                self.assertEqual((root / 'complete.json').exists(), fault == 'packet')

    def test_bounded_save_and_read(self):
        self.simulate()

    def test_drain_after_late_failure(self):
        for fault in ('duplicate', 'read', 'packet'):
            with self.subTest(fault=fault):
                self.simulate(fault)


class SharedBlocks(unittest.TestCase):
    def simulate(self, fault=None, readers=4, legacy=False):
        writers = Domain(4)
        from salmonpy import _checkpoint_inventory as inventory_io
        reading = Domain(readers)
        thread = local()
        decoded = []
        opens = []
        original_entries = inventory_io._entries
        original_open = Path.open

        def entries(line, owner):
            decoded.append((thread.rank, owner))
            return original_entries(line, owner)

        def opened(path, *args, **kwargs):
            if path.name == 'complete.json':
                opens.append(thread.rank)
            return original_open(path, *args, **kwargs)
        reports = []
        transfers = []
        names = [[f'rank-{i}.json'] + [f'worker-{i}-point-{j}.bin' for j in range(12)]
                 for i in range(4)]
        names[3].append('frames.json')
        if fault == 'owner':
            names[2].append('field-1.bin')

        def save(rank):
            endpoint = writers.endpoint(rank)
            def send(value, dest, tag):
                if tag == 27116:
                    reports.append(value)
                endpoint.send(value, dest, tag)
            comm = NS(rank=rank, size=4, Exscan=endpoint.Exscan, bcast=endpoint.bcast,
                      send=send, recv=endpoint.recv)
            error = None
            def metadata():
                if fault == 'metadata':
                    raise ValueError('invalid header')
                plan = ParallelPlan((SolverGroup('field', (0,), role='field'),
                                     SolverGroup('matter', (1, 2, 3), (7, 42))))
                _, timing = cp._save_timing({'matter': {7: {'dt': 1}, 42: {'dt': 1.0}}}, plan, True)
                if fault == 'timing':
                    rows = timing['matter']
                    timing['matter'] = cp._TimingRows(rows.groups, rows.bodies, rows.runs[:2])
                return dict(schema='salmonpy.native-direct/4', ranks=4, step=47, signature={'timing': timing})
            try:
                cp._write_rank_blocks(comm, root, names[rank], metadata)
            except (OSError, ValueError) as exc:
                error = str(exc)
            return endpoint.allgather(error)

        def verify(rank):
            thread.rank = rank
            endpoint = reading.endpoint(rank)
            def send(value, dest, tag):
                transfers.append(dest)
                endpoint.send(value, dest, tag)
            def broadcast(value, root):
                header = endpoint.bcast(value, root)
                if not header[0]:
                    self.assertNotIn('files', header[2])
                return header
            comm = NS(rank=rank, size=readers, bcast=broadcast, send=send, recv=endpoint.recv)
            error = summary = directory = None
            try:
                meta, token, shard, _ = cp._distribute_manifest(comm, root, readers != 4)
                directory = meta.get('_directory_summary')
                self.assertEqual(token, expected)
                self.assertEqual(meta['step'], 47)
                self.assertCountEqual([n for n, _ in shard],
                                      [n for owner in range(rank, 4, readers) for n in names[owner]])
                cp._verify_shard(root, shard, rank)
                if not legacy:
                    self.assertIsNotNone(directory)
                    summary = cp.inventory_summary(name for name, _ in shard)
            except ValueError as exc:
                error = str(exc)
            try:
                cp._agree_checkpoint(endpoint, endpoint, error, expected, summary=summary, expected=directory)
            except ValueError as exc:
                error = str(exc)
            return endpoint.allgather(error)

        with TemporaryDirectory() as tmp, ThreadPoolExecutor(max(4, readers)) as pool:
            root = Path(tmp)
            for group in names:
                for name in group:
                    (root / name).write_bytes(name.encode())
            errors = list(pool.map(save, range(4)))
            self.assertFalse((root / 'complete.tmp').exists())
            path = root / 'complete.json'
            if fault in ('owner', 'metadata', 'timing'):
                self.assertFalse(path.exists())
                for result in errors:
                    self.assertIn({'owner': 'owner', 'metadata': 'invalid header',
                                   'timing': 'timing misses points'}[fault], result[0])
                return
            self.assertFalse(any(errors[0]), errors)
            self.assertEqual(len(reports), 1)
            error, first, last, start, end = reports[0]
            self.assertIsNone(error)
            self.assertEqual((first, last, start), (0, 3, len(cp.BLOCK_PREFIX)))
            self.assertEqual(end, path.read_bytes().index(b"},\n" + cp.RANGE_PREFIX))
            raw = path.read_bytes()
            if legacy:
                marker = b'"file_ranges":"'
                begin = raw.index(marker)
                raw = raw[:begin] + raw[raw.index(b'",\n', begin + len(marker)) + 3:]
                path.write_bytes(raw)
            expected = hashlib.sha256(raw).hexdigest()
            self.assertEqual(len(json.loads(raw)['files']), 53)
            matter = json.loads(raw)['signature']['timing']['matter']
            self.assertEqual(list(matter), ['7', '42'])
            self.assertIs(type(matter['7']['dt']), int)
            self.assertIs(type(matter['42']['dt']), float)
            original = cp.local_ranges
            def lookup(path, locator, rank, size, ranks):
                ranges = original(path, locator, rank, size, ranks)
                if rank == 1 and fault == 'missing':
                    ranges.clear()
                if rank == 1 and fault == 'offset':
                    old, start, length, digest = ranges[0]
                    ranges[0] = old, start + 1, length, digest
                return ranges
            if fault == 'index':
                path.write_bytes(raw.replace(b'"file_ranges":"0', b'"file_ranges":"1', 1))
            if fault == 'extra':
                (root / 'extra.bin').touch()
            with ExitStack() as stack:
                stack.enter_context(patch.object(cp, 'local_ranges', lookup))
                if not legacy:
                    stack.enter_context(patch.object(inventory_io, '_entries', entries))
                    stack.enter_context(patch.object(Path, 'open', opened))
                    stack.enter_context(patch.object(cp.FileIndex, 'add', side_effect=AssertionError('full SQL index')))
                results = list(pool.map(verify, range(readers)))
            if not legacy and not fault:
                self.assertCountEqual(decoded, [(i % readers, i) for i in range(4)])
                self.assertCountEqual(opens, [0] + list(range(min(4, readers))))
            self.assertEqual(len(transfers), readers - 1 if legacy else 0)
            for errors in results:
                if fault == 'extra':
                    self.assertTrue(all('inventory mismatch' in error for error in errors))
                elif fault == 'index':
                    self.assertTrue(all('range index mismatch' in error for error in errors))
                elif fault:
                    self.assertIn('assignment' if fault == 'missing' else 'checksum', errors[1])
                else:
                    self.assertFalse(any(errors), errors)

    def test_direct_ranges_and_empty_assignments(self):
        for readers in (2, 4, 6):
            with self.subTest(readers=readers):
                self.simulate(readers=readers)

    def test_equal_count_substitution_and_duplicate_frames(self):
        expected = cp.inventory_summary(['frames.json', 'a', 'b'])
        for remote in (['a'], ['B'], ['frames.json']):
            with self.assertRaisesRegex(ValueError, 'inventory mismatch'):
                cp.verify_inventory_summary(expected, [cp.inventory_summary(['frames.json', 'a']),
                                                       cp.inventory_summary(remote)])

    def test_older_manifest_without_fixed_index(self):
        self.simulate(legacy=True)

    def test_incomplete_timing_is_not_published(self):
        self.simulate('timing')

    def test_misrouted_and_incomplete_ranges(self):
        for fault in ('owner', 'metadata', 'missing', 'offset', 'index', 'extra'):
            with self.subTest(fault=fault):
                self.simulate(fault)


class DistributedExtents(unittest.TestCase):
    def simulate(self, fault=None, buffer_limit=1024 * 1024):
        from contextlib import contextmanager

        domain = Domain(13)
        expected = list(range(cp._WRITE_GROUP-1, 13, cp._WRITE_GROUP))
        if 12 not in expected:
            expected.append(12)
        thread = local()
        writers = []
        checks = []
        slots = []
        writes = []
        lengths = {}
        original_open = Path.open

        @contextmanager
        def extent(path, mode, **kwargs):
            rank = thread.rank
            writers.append(rank)
            with original_open(path, mode, **kwargs) as stream:
                def write(data):
                    data = bytes(data)
                    writes.append((stream.tell(), len(data), rank))
                    if rank == 7 and fault == 'short':
                        data = data[:-1]
                    if rank == 12 and fault == 'delimiter':
                        data = b'!' + data[1:]
                    if rank == 12 and fault == 'corrupt':
                        # Change a valid hexadecimal digit without breaking JSON syntax.
                        index = data.index(b': "') + 3
                        digit = b'0' if data[index:index+1] != b'0' else b'1'
                        data = data[:index] + digit + data[index+1:]
                    return stream.write(data)
                yield NS(seek=stream.seek, write=write)

        def tracked(path, mode='r', *args, **kwargs):
            if mode == 'rb' and path.name == 'complete.tmp':
                if thread.rank == 0:
                    self.assertEqual(kwargs.get('buffering'), 0)
                else:
                    checks.append(thread.rank)
            if mode == 'r+b' and thread.rank in checks:
                slots.append(thread.rank)
                if fault == 'slot' and thread.rank == 12:
                    raise OSError('index write failed')
            elif mode == 'r+b':
                return extent(path, mode, **kwargs)
            return original_open(path, mode, *args, **kwargs)

        def worker(rank):
            thread.rank = rank
            endpoint = domain.endpoint(rank)
            def scan(value, result):
                self.assertEqual(value.dtype, np.int64)
                lengths[rank] = int(value[0])
                endpoint.Exscan(value, result)
                if fault == 'gap' and rank == 1:
                    result[0] += 1
                if fault == 'overlap' and rank >= 8:
                    result[0] -= 1
            comm = NS(rank=rank, size=13, Exscan=scan, bcast=endpoint.bcast,
                      send=endpoint.send, recv=endpoint.recv)
            error = None
            try:
                cp._write_rank_blocks(comm, root, names[rank],
                                      lambda: dict(schema='salmonpy.native-direct/4', ranks=13))
            except (ValueError, OSError) as exc:
                error = str(exc)
            return endpoint.allgather(error)

        with TemporaryDirectory() as directory, ThreadPoolExecutor(13) as pool:
            root = Path(directory)
            names = [[f'rank-{i}.json'] + [f'worker-{i}-point-{j}.bin' for j in range(i % 4)]
                     for i in range(13)]
            names[6].append('frames.json')
            for group in names:
                for name in group:
                    (root / name).write_bytes(name.encode())
            with patch.object(Path, 'open', tracked), patch.object(cp, '_WRITE_BUFFER', buffer_limit):
                errors = list(pool.map(worker, range(13)))
            self.assertEqual(len(lengths), 13)
            self.assertCountEqual(writers, expected)
            self.assertFalse((root / 'complete.tmp').exists())
            path = root / 'complete.json'
            if fault:
                self.assertFalse(path.exists())
                for row in errors:
                    self.assertIn({'short': 'short checkpoint', 'corrupt': 'checksum mismatch',
                                   'overlap': 'noncontiguous', 'gap': 'noncontiguous',
                                   'delimiter': 'delimiter', 'slot': 'index write failed'}[fault], row[0])
                return
            self.assertFalse(any(errors[0]), errors[0])
            self.assertCountEqual(checks, expected)
            self.assertCountEqual(slots, expected)
            if buffer_limit > 1000:
                self.assertEqual(len(writes), len(expected))
            else:
                self.assertGreater(len(writes), 2)
            end = len(cp.BLOCK_PREFIX)
            for offset, count, writer in sorted(writes):
                self.assertEqual(offset, end)
                end += count
            self.assertEqual(end, len(cp.BLOCK_PREFIX) + sum(lengths.values()))
            raw = path.read_bytes()
            self.assertEqual(json.loads(raw)['files'],
                             {n: hashlib.sha256(n.encode()).hexdigest() for group in names for n in group})
            with ExitStack() as stack:
                index = cp.FileIndex(stack)
                _, token = cp.read_index(root, index, False)
                self.assertEqual(token, hashlib.sha256(raw).hexdigest())
                self.assertEqual(index.blocks, 13)
                locator = (index.range_base, index.stamp)
                for rank in range(3):
                    ranges = cp.local_ranges(root, locator, rank, 3, 13)
                    self.assertEqual([item[0] for item in ranges], list(range(rank, 13, 3)))
                    self.assertCountEqual([name for name, _ in cp.load_ranges(root, ranges)],
                                          [name for i in range(rank, 13, 3) for name in names[i]])
                with (root / 'complete.json').open('ab') as stream:
                    stream.write(b' ')
                with self.assertRaisesRegex(ValueError, 'manifest changed'):
                    cp.local_ranges(root, locator, 0, 3, 13)

    def test_publication_route_boundaries(self):
        for writers in (1, 255, 256, 257, 512, 513, 80000):
            size = writers*cp._WRITE_GROUP-3
            parent, branches = cp._publication_route(size, 0)
            self.assertIsNone(parent)
            self.assertEqual(len(branches), writers if writers < 256 else (writers+255)//256)
            cursor = 0
            for leader, begin, end in branches:
                self.assertEqual(cursor, begin)
                parent, children = cp._publication_route(size, leader)
                self.assertEqual(parent, 0)
                self.assertEqual(leader, min(cursor+cp._WRITE_GROUP, size)-1)
                cursor = leader+1
                for writer, first, last in children:
                    self.assertEqual(cp._publication_route(size, writer), (leader, ()))
                    self.assertEqual((first, last), (cursor, min(cursor+cp._WRITE_GROUP, size)-1))
                    self.assertEqual(writer, last)
                    cursor = last+1
                self.assertEqual(cursor, end+1)
            self.assertEqual(cursor, size)

    def test_relay_stamp_compression(self):
        values = (1, 2**63+1, 3, -4, 5)
        stamps = {f'rank-{i}.json': cp._STAMP.pack(*values) for i in range(32)}
        stamps['frames-1.bin'] = ('shared', values)
        encoded = cp._pack_verification(stamps)
        self.assertIsInstance(encoded, bytes)
        self.assertEqual(cp._unpack_verification(encoded, len(stamps)), stamps)
        with patch.object(cp, '_STAMP_BUFFER', 64):
            self.assertIs(cp._pack_verification(stamps), stamps)
            with self.assertRaises(ValueError):
                cp._unpack_verification(encoded, len(stamps))
        for alternate in (values, ('shared', (2**65, 1, 1, 1, 1))):
            other = dict(stamps, unusual=alternate)
            self.assertIs(cp._pack_verification(other), other)

    def test_relay_stamp_damage(self):
        import zlib
        record = bytes([1, 0])+b'x'+bytes(cp._STAMP.size)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            cp._unpack_verification(zlib.compress(record*2), 2)
        payload = zlib.compress(record)
        for bad in (payload[:-1], payload+b'x', zlib.compress(record[:-1]),
                    zlib.compress(bytes([1, 2])+record[2:]), zlib.compress(bytes(4096))):
            with self.assertRaises(ValueError):
                cp._unpack_verification(bad, 1)
        with self.assertRaisesRegex(ValueError, 'count differs'):
            cp._unpack_verification(payload, 2)

    def test_bad_relay_receipt_drains_other_writers(self):
        children = ((15, 8, 15), (23, 16, 23))
        for bad in ((None, 0, 0, {'extra': b'x'}), (None, True, 0),
                    (None, 1, 0, {'frames.json': b'x'}), (None, 1, 0, [])):
            received = []
            def recv(source, tag):
                received.append((source, tag))
                return bad if source == 15 else (None, 0, 0)
            error, count, frames = cp._merge_verification(NS(recv=recv), children, (None, 0, 0), True)
            self.assertTrue(error)
            self.assertEqual((count, frames), (0, 0))
            self.assertEqual(received, [(15, 27118), (23, 27118)])

    def test_hierarchical_publication(self):
        # Seven writers, two full relay groups and one partial group.
        with patch.object(cp, '_WRITE_GROUP', 2), patch.object(cp, '_PUBLICATION_WIDTH', 3):
            for fault in (None, 'gap', 'overlap', 'short', 'corrupt', 'delimiter', 'slot'):
                with self.subTest(fault=fault):
                    self.simulate(fault)

    def test_unequal_sizes_and_partial_final_group(self):
        self.simulate()
        self.simulate(buffer_limit=190)

    def test_no_publication_on_extent_failure(self):
        for fault in ('gap', 'overlap', 'short', 'corrupt', 'delimiter', 'slot'):
            with self.subTest(fault=fault):
                self.simulate(fault, buffer_limit=190)
