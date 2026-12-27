"""In-memory metadata only. No solver, checkpoint I/O or MPI initialization."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from types import SimpleNamespace as NS
import unittest

from salmonpy._coupled_checkpoint import subcycled_signature, _repartition_map, _repartition_source
from salmonpy.checkpointing import CheckpointCapability, check_checkpoint_compatibility
from salmonpy.distributed import ParallelPlan, SolverGroup
from salmonpy.errors import InputError
from test_direct_response import Domain


def fixture(size, reverse=False):
    ranks = tuple(range(1, size))
    return ParallelPlan((SolverGroup('field', (0,), role='field'),
                         SolverGroup('matter', ranks[::-1] if reverse else ranks, (10,))))


def signature(comm, plan, dt=1, *, model="model", local_repartition=False, context=None, timing=None):
    field = NS(step_index=0, capacity=8, checkpoint_decomposition=(1,),
               calculation=NS(input_text=lambda: 'fixed', input_assets=lambda: {}),
               manifest={'library_sha256': 'field', 'grid_indices': [[1, 2, 3]]})
    is_field = comm.rank in plan.groups[0].ranks
    response = NS(closed=False, failed=False, step_index=0, context=context or NS(plan=plan),
                  states={10: NS(steps=0)} if not is_field else {},
                  bindings={10: NS(backend=NS(identity=model), provider=NS(identity='input'),
                                   material_record=None, key='material')})
    return subcycled_signature(comm, NS(response=response, field=field if is_field else None,
                                       field_steps=2, step_index=0, _timing=timing if timing is not None else {'dt': dt}),
                               saving=not local_repartition, local_repartition=local_repartition)


class CompactMetadata(unittest.TestCase):
    def test_grid_signature_without_manifest_reads(self):
        import numpy as np
        from pathlib import Path
        from salmonpy._point_timing import _GridMap
        from salmonpy.coupled import NativeEHField
        from salmonpy.coordinate_coupling import CoordinateEHField
        plan = ParallelPlan((SolverGroup('field', (0, 1), role='field'),
                             SolverGroup('matter', (2,), (10, 20))))
        raw = np.array([[1, 2, 3], [4, 5, 6]], dtype='<i4')
        for cls in (NativeEHField, CoordinateEHField):
            domain = Domain(3)
            def worker(rank):
                comm = domain.endpoint(rank)
                field = None
                if rank < 2:
                    field = object.__new__(cls)
                    field.step_index, field.capacity = 0, 8
                    field.checkpoint_decomposition = (2, 1, 1)
                    field.calculation = NS(input_text=lambda: 'fixed', input_assets=lambda: {})
                    field.manifest = {'library_sha256': 'field'}
                    field._grid_map = _GridMap(raw.astype('>i8') if rank else raw)
                    if rank:
                        field._grid_map.release(Path('absent-manifest'), (0, 0, b'', 2))
                    self.assertNotEqual(field._grid_map.sha256, _GridMap(raw[::-1]).sha256)
                response = NS(context=NS(plan=plan), closed=False, failed=False,
                              states={}, step_index=0)
                coupled = NS(response=response, field=field, step_index=0,
                             field_steps=2, _timing={'dt': 1})
                return subcycled_signature(comm, coupled, saving=True)
            with ThreadPoolExecutor(3) as pool:
                results = list(pool.map(worker, range(3)))
            record = results[0]['descriptors']['0']['field']
            self.assertEqual(record['points'], {'count': 2, 'xyz_i32le_sha256': _GridMap(raw).sha256})
            self.assertEqual(results[0]['participants'][:2], [0, 0])


    def run_group(self, fault=None):
        domain = Domain(4)

        def worker(rank):
            comm = domain.endpoint(rank)
            plan = fixture(4, rank == 2 and fault == 'plan')
            if fault in ('plan', 'timing', 'invalid'):
                dt = {'timing': 1.0, 'invalid': float('nan')}.get(fault, 1) if rank == 2 else 1
                with self.assertRaisesRegex(InputError, 'signature'):
                    signature(comm, plan, dt)
                return
            result = signature(comm, plan)
            groups = [asdict(g) for g in fixture(4, rank == 2 and fault == 'compatibility').groups]
            cap = CheckpointCapability('mock/1', ('save',), (3 if rank else 1,))
            kwargs = {'states': {10: cap}} if rank else {'field': cap}
            if fault:
                with self.assertRaisesRegex(InputError, 'plans differ'):
                    check_checkpoint_compatibility(comm, groups, **kwargs)
                return
            check_checkpoint_compatibility(comm, groups, **kwargs)
            return result

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(worker, range(4)))
        if fault is None:
            for _, digest, participant, _, saved in domain.values:
                self.assertEqual(len(digest), 32)
                self.assertNotIn('groups', participant)
                self.assertIsNone(saved)
            self.assertTrue(all(result == results[0] for result in results))
            return results[0]

    def test_shared_layout(self):
        result = self.run_group()
        self.assertEqual(result['groups'][1]['ranks'], [1, 2, 3])
        self.assertEqual(result['timing'], {'dt': 1})
        self.assertEqual(result['participants'], [0, 1, 1, 1])
        self.assertEqual(set(result['descriptors']), {'0', '1'})
        with self.assertRaisesRegex(ValueError, 'another group'):
            _repartition_map(result, dict(result, participants=[0, 1, 0, 1]))
        self.assertEqual(_repartition_map(result, result), list(range(4)))
        from unittest.mock import patch
        reordered = dict(result, groups=[dict(group) for group in result['groups']])
        reordered['groups'][1]['ranks'] = [3, 2, 1]
        with patch('salmonpy._coupled_checkpoint._repartition_map', side_effect=AssertionError):
            self.assertEqual([_repartition_source(result, reordered, i) for i in range(4)], [0, 3, 2, 1])
            with self.assertRaisesRegex(ValueError, 'outside current'):
                _repartition_source(result, reordered, 4)
            with self.assertRaisesRegex(ValueError, 'another group'):
                _repartition_source(result, dict(result, participants=[0, 1, 0, 1]), 0)
        changed = dict(result, timing={'dt': 2})
        with self.assertRaisesRegex(ValueError, 'timing'):
            _repartition_map(result, changed)

    def test_all_ranks_reject_one_outlier(self):
        for fault in ('plan', 'timing', 'invalid', 'compatibility'):
            with self.subTest(fault=fault):
                self.run_group(fault)

    def test_group_order_and_distinct_models(self):
        plan = ParallelPlan((SolverGroup('field', (3, 0), role='field'),
                             SolverGroup('matter', (4, 1, 2), (10,))))
        domain = Domain(5)
        senders = []
        def worker(rank):
            comm = domain.endpoint(rank)
            original = comm.gather
            def gather(value, root):
                if isinstance(value, dict):
                    senders.append(rank)
                return original(value, root)
            comm.gather = gather
            return signature(comm, plan, model='custom' if rank == 1 else 'common')
        with ThreadPoolExecutor(5) as pool:
            values = list(pool.map(worker, range(5)))
        self.assertTrue(all(v == values[0] for v in values))
        self.assertCountEqual(senders, [1, 3, 4])
        result = json.loads(json.dumps(values[0]))
        self.assertEqual(result['participants'], [3, 1, 4, 3, 4])
        self.assertEqual(result['descriptors']['1']['states']['10']['backend'], 'custom')
        self.assertEqual(result['descriptors']['4']['states']['10']['backend'], 'common')
        self.assertEqual(_repartition_map(result, result), [3, 1, 2, 3, 4])

    def test_unannounced_and_missing_payloads(self):
        for fault in ('missing', 'extra', 'changed'):
            domain = Domain(4)
            def worker(rank):
                comm = domain.endpoint(rank)
                original = comm.gather
                def gather(item, root):
                    if not isinstance(item, tuple):
                        if rank == 1 and fault == 'missing':
                            item = None
                        elif rank == 2 and fault == 'extra':
                            item = {}
                        elif rank == 0 and fault == 'changed':
                            item = dict(item, field=None)
                    return original(item, root)
                comm.gather = gather
                with self.assertRaisesRegex(InputError, 'signature'):
                    signature(comm, fixture(4), local_repartition=True)
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(worker, range(4)))

    def test_repartition_root_only_election_and_fixed_decision(self):
        from unittest.mock import patch
        from salmonpy import _coupled_checkpoint as cp
        domain = Domain(7)
        decisions, senders = [], []
        def worker(rank):
            endpoint = domain.endpoint(rank)
            def gather(value, root):
                if isinstance(value, dict):
                    senders.append(rank)
                return endpoint.gather(value, root)
            def broadcast(value, root):
                if rank == root:
                    decisions.append(value)
                return endpoint.bcast(value, root)
            # Deliberately expose no allgather at the application boundary.
            comm = NS(rank=rank, size=7, gather=gather, scatter=endpoint.scatter, bcast=broadcast)
            return signature(comm, fixture(7, reverse=True), local_repartition=True)
        with patch.object(cp, '_elect_descriptors', wraps=cp._elect_descriptors) as elect, ThreadPoolExecutor(7) as pool:
            rows = list(pool.map(worker, range(7)))
        self.assertEqual(elect.call_count, 1)
        self.assertCountEqual(senders, [0, 6])
        self.assertEqual(decisions, [(None, (8 // 2, rows[0].token))])
        self.assertEqual(len(rows[0].token), 32)
        self.assertEqual(list(rows[0].plan.view()['participants']), [0] + [6] * 6)
        self.assertTrue(all(row.plan is None and row.token == rows[0].token for row in rows[1:]))

    def test_repartition_mode_outlier_is_collectively_rejected(self):
        domain = Domain(4)
        def worker(rank):
            with self.assertRaisesRegex(InputError, 'signature modes differ'):
                signature(domain.endpoint(rank), fixture(4), local_repartition=rank != 2)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, range(4)))

    def test_layout_sent_once_per_signature(self):
        for size in (1025, 16384):
            def gather(item):
                from salmonpy.checkpointing import _metadata_digest
                other = {'field': None, 'states': {'10': {'model': 'X' * 4096}}}
                if not isinstance(item, tuple):
                    return [item, other] + [None] * (size - 2)
                error, digest, part = item
                self.assertIsNone(error)
                self.assertEqual(len(digest), 32)
                self.assertEqual(len(part), 32)
                return [item] + [(None, digest, _metadata_digest(other))] * (size - 1)
            result = signature(NS(rank=0, size=size, allgather=gather), fixture(size))
            encoded = json.dumps(result)
            self.assertEqual(encoded.count('"groups":'), 1)
            self.assertEqual(encoded.count('"timing":'), 1)
            self.assertEqual(encoded.count('X' * 4096), 1)
            self.assertLess(len(encoded), 64 * size)


class GroupSignature(unittest.TestCase):
    def simulate(self, fault=None, compact=True, timing_factory=None):
        from unittest.mock import patch
        from salmonpy import checkpointing
        plan = ParallelPlan((SolverGroup('field', (4, 0), role='field'),
                             SolverGroup('matter', (5, 1, 2, 3), (10,))))
        if timing_factory:
            plan = ParallelPlan((plan.groups[0], SolverGroup('matter', (5, 1, 2, 3), (10, 30, 80, 120))))
        world, leaders = Domain(6), Domain(2)
        solvers = [Domain(len(group.ranks)) for group in plan.groups]
        reports, common = [], []
        original = checkpointing._metadata_digest

        def digest(value):
            if 'groups' in value:
                common.append(value)
            return original(value)

        def worker(rank):
            endpoint = world.endpoint(rank)
            # Only the final decision uses a world collective.
            comm = NS(rank=rank, size=6, bcast=endpoint.bcast)
            index = int(rank not in plan.groups[0].ranks)
            group = plan.groups[index]
            local = solvers[index].endpoint(group.ranks.index(rank))
            def send(item, dest, tag):
                if tag == 27124 and rank == 1:
                    if fault == 'extra':
                        item = dict(item, unexpected={})
                    if fault == 'missing':
                        item = {}
                    if fault == 'changed':
                        item = {local.rank: {'field': None, 'states': {}}}
                if tag == 27122 and rank == 3 and fault == 'reference':
                    item = (*item[:-1], bytes([2]))
                if tag == 27122 and rank == 2 and fault == 'range':
                    item = (0, *item[1:])
                local.send(item, dest, tag)
            tree = NS(rank=local.rank, size=local.size, send=send, recv=local.recv)
            def gather(report, root):
                import pickle
                if fault == 'ordinals' and index == 1:
                    report[4][next(iter(report[4]))] = bytes([2, 2])
                reports.append(report)
                return leaders.endpoint(index).gather(pickle.loads(pickle.dumps(report, protocol=5)), root)
            context = NS(plan=plan, _validated_plan=plan, group_id=index, group=group,
                         solver_comm=tree, leaders=NS(gather=gather), _writer_group=0, _error_comm=endpoint)
            if fault == 'plan' and rank == 2:
                context.plan = fixture(6)
            dt = 1
            if fault == 'timing' and rank == 2 or fault == 'group' and index == 1:
                dt = 2
            if fault == 'invalid' and rank == 0:
                dt = float('nan')
            try:
                return signature(comm, plan, dt, model='other' if rank == 1 else 'common',
                                 local_repartition=compact and not (fault == 'mode' and rank == 2),
                                 context=context, timing=timing_factory(plan, rank) if timing_factory else None)
            except InputError as exc:
                return str(exc)

        with patch.object(checkpointing, '_metadata_digest', side_effect=digest), ThreadPoolExecutor(6) as pool:
            rows = list(pool.map(worker, range(6)))
        self.assertEqual(len(reports), 2)
        self.assertIn((4, 0, 27121), world.trace)
        self.assertEqual(world.trace.count('collective'), 6)
        if not fault:
            self.assertEqual(sum(len(report[5]) for report in reports), 3)
            self.assertEqual(len(common), int(compact))
            self.assertEqual(sum(1 + len(report[4]) for report in reports), 3)
        return rows

    def test_uniform_and_interleaved_tree(self):
        from salmonpy import _coupled_checkpoint as cp
        for labels in ('a', 'a' * 13, 'abaacbaabcbca', 'abcdefg', 'ab' * 6 + 'a', 'ababbaab', 'abababacabab'):
            size = len(labels)
            domain = Domain(size)
            hashes = [letter.encode() * 32 for letter in labels]
            def worker(rank):
                comm = domain.endpoint(rank)
                error, runs = cp._signature_runs(comm, range(size), rank, (None, b't', hashes[rank]), (False, True))
                senders = None
                if rank == 0:
                    self.assertIsNone(error)
                    expanded = cp._expand_signature_runs(runs, 0, size)
                    self.assertEqual(len(expanded), 1 + sum(a != b for a, b in zip(labels, labels[1:])))
                    default, buckets, senders = cp._signature_senders(runs, size)
                    recovered = [default] * size
                    for digest, positions in buckets.items():
                        for i in cp._signature_ordinals(positions, size):
                            recovered[i] = digest
                    self.assertEqual(recovered, hashes)
                return cp._signature_payloads(comm, senders, labels[rank])
            with ThreadPoolExecutor(size) as pool:
                results = list(pool.map(worker, range(size)))
            self.assertEqual(results[0], {labels.index(x): x for x in set(labels)})
            self.assertEqual(sum(tag == 27124 for _, _, tag in domain.trace), len(set(labels)) - 1)
            if size == 13:
                self.assertEqual(sum(dest == 0 and tag == 27122 for _, dest, tag in domain.trace), 4)

    def ordinal_volume(self, labels):
        import pickle
        from salmonpy import _coupled_checkpoint as cp
        hashes = [letter.encode() * 32 for letter in labels]
        runs = [(i, key) for i, key in enumerate(hashes) if not i or key != hashes[i-1]]
        if labels == 'ab' * (len(labels) // 2):
            runs = tuple(hashes[:2])
        default, buckets, senders = cp._signature_senders(runs, len(labels))
        previous = {}
        for i, key in enumerate(hashes):
            if key != default:
                previous.setdefault(key, []).append(i)
        if isinstance(runs, tuple):
            previous[hashes[0]] = range(0, len(labels), 2)
        decoded = pickle.loads(pickle.dumps(buckets, protocol=5))
        for key, positions in previous.items():
            self.assertEqual(list(cp._signature_ordinals(decoded[key], len(labels))), list(positions))
        self.assertEqual(senders, sorted(hashes.index(key) for key in set(hashes)))
        return tuple(len(pickle.dumps(value, protocol=5)) for value in (previous, buckets))

    def test_ordinal_bucket_volume(self):
        for labels in ('a' * 9 + 'b' * 7, 'abc' * 5 + 'a', 'abcabacbcbacbcab', 'ab' * 8):
            with self.subTest(labels=labels):
                old, new = self.ordinal_volume(labels)
                self.assertLess(new, old)

    def test_large_ordinal_span_and_invalid_reports(self):
        from salmonpy import _coupled_checkpoint as cp
        a, b = bytes(32), bytes([1]) * 32
        default, buckets, senders = cp._signature_senders([(0, a), (320000, b)], 640000)
        self.assertEqual((default, senders), (b, [0, 320000]))
        self.assertLessEqual(len(buckets[a]), 10)
        self.assertEqual(sum(1 for _ in cp._signature_ordinals(buckets[a], 640000)), 320000)
        for data in (b'', bytes([0]), bytes([2, 1]), bytes([1, 1, 1]), bytes([3, 0, 0, 3]),
                     bytes([3, 0, 1, 2]), bytes([3, 0, 3, 3]), bytes([1, 128])):
            with self.assertRaisesRegex(InputError, 'signature'):
                list(cp._signature_ordinals(data, 8))

    def test_alternating_vote_volume(self):
        import pickle
        from salmonpy import _coupled_checkpoint as cp
        size = 16
        domain = Domain(size)
        packets = []
        def worker(rank):
            comm = domain.endpoint(rank)
            def send(packet, dest, tag):
                start, stop, *_, runs = packet
                old = (*packet[:-1], [(i, bytes([i % 2]) * 32) for i in range(start, stop)])
                packets.append((len(runs), len(old[-1]), len(pickle.dumps(packet, protocol=5)),
                                len(pickle.dumps(old, protocol=5))))
                comm.send(packet, dest, tag)
            tree = NS(rank=rank, size=size, send=send, recv=comm.recv)
            return cp._signature_runs(tree, range(size), rank,
                                      (None, b't' * 32, bytes([rank % 2]) * 32), (False, True))
        with ThreadPoolExecutor(size) as pool:
            results = list(pool.map(worker, range(size)))
        self.assertEqual(results[0], (None, (bytes(32), bytes([1]) * 32)))
        self.assertEqual(len(packets), size - 1)
        self.assertLessEqual(max(row[0] for row in packets), 2)
        slots, old_slots, volume, old_volume = map(sum, zip(*packets))
        self.assertEqual((slots, old_slots), (22, 32))
        self.assertLess(volume, old_volume)

    def irregular_packets(self, labels, share, packed=False):
        import pickle
        import pickletools
        from unittest.mock import patch
        from salmonpy import _coupled_checkpoint as cp
        size = len(labels)
        domain = Domain(size)
        packets = {}
        def worker(rank):
            comm = domain.endpoint(rank)
            def send(packet, dest, tag):
                data = pickle.dumps(packet, protocol=5)
                hashes = [arg for op, arg, _ in pickletools.genops(data)
                          if op.name == 'SHORT_BINBYTES' and arg != b't' * 32]
                if isinstance(packet[-1], bytes):
                    decoded = cp._unpack_signature_runs(packet[-1], rank, packet[1])
                    hashes = {digest for _, digest in decoded}
                packets[rank] = (len(data), len(hashes))
                if share:
                    self.assertEqual(len(hashes), len(set(labels[rank:packet[1]])))
                comm.send(pickle.loads(data), dest, tag)
            tree = NS(rank=rank, size=size, send=send, recv=comm.recv)
            record = (None, b't' * 32, labels[rank].encode() * 32)
            return cp._signature_runs(tree, range(size), rank, record, (False, True))
        def baseline(runs, start, stop):
            if not share or isinstance(runs, tuple):
                return runs
            shared = {}
            return [(i, shared.setdefault(key, key)) for i, key in runs]
        hook = cp._pack_signature_runs if packed else baseline
        with patch.object(cp, '_pack_signature_runs', hook), ThreadPoolExecutor(size) as pool:
            results = list(pool.map(worker, range(size)))
        self.assertEqual(len(packets), size - 1)
        error, runs = results[0]
        self.assertIsNone(error)
        return runs, cp._signature_senders(runs, size), tuple(map(sum, zip(*packets.values())))

    def test_irregular_hash_reuse_on_each_edge(self):
        for labels in ('abcabacbcbacbcab', 'aabcaacbcbaca', 'abcdefghijklmnop', 'ab' * 8, 'a' * 16):
            with self.subTest(labels=labels):
                runs, election, before = self.irregular_packets(labels, False)
                actual, selected, after = self.irregular_packets(labels, True)
                self.assertEqual(actual, runs)
                self.assertEqual(selected, election)
                if len(set(labels)) == 3:
                    self.assertLess(after[0], before[0])
                    self.assertLess(after[1], before[1])
                else:
                    self.assertEqual(after, before)

    def test_packed_votes_reduce_irregular_traffic(self):
        for labels in ('abcabacbcbacbcab', 'aabcaacbcbaca', 'abcdefghijklmnop', 'ab' * 8, 'a' * 16):
            with self.subTest(labels=labels):
                runs, election, before = self.irregular_packets(labels, True)
                actual, selected, after = self.irregular_packets(labels, True, packed=True)
                self.assertEqual((actual, selected), (runs, election))
                self.assertEqual(after[1], before[1])
                if len(set(labels)) > 2:
                    self.assertLess(after[0], before[0])
                else:
                    self.assertEqual(after, before)

    def test_packed_vote_boundaries_and_corruption(self):
        from salmonpy import _coupled_checkpoint as cp
        start = 600000
        runs = [(start + i, bytes([i]) * 32) for i in range(130)]
        runs.append((start + 10000, runs[65][1]))
        stop = 640000
        data = cp._pack_signature_runs(runs, start, stop)
        self.assertEqual(cp._unpack_signature_runs(data, start, stop), runs)
        for bad in (data[:-1], data[:20], bytes([2]), bytes([128]) * 11,
                    bytes([128, 0]), data + bytes([0])):
            with self.assertRaisesRegex(InputError, 'signature'):
                cp._unpack_signature_runs(bad, start, stop)

    def test_malformed_alternating_interval(self):
        from salmonpy import _coupled_checkpoint as cp
        for bad in [(bytes(32),), (bytes(32), bytes(32)), (bytes(32), b'short')]:
            with self.assertRaisesRegex(InputError, 'alternating'):
                cp._merge_signature_runs([(0, bytes(32))], bad, 0, 2, 4)

    def test_root_plan_is_detached_and_read_only(self):
        from array import array
        from salmonpy import _coupled_checkpoint as cp
        for size in (0, 1, 4095, 4096, 4097, 8193):
            refs = [i % 31 for i in range(size)]
            record = dict(steps=5, groups=[dict(name='場', ranks=(0, 1))],
                          timing={'dt': 0.125}, participants=refs, descriptors={})
            expected = json.dumps(record, allow_nan=False).encode()
            for values in (refs, array('i', refs), array('q', refs)):
                plan = cp._RootPlan.capture(dict(record, participants=values))
                view = plan.view()
                self.assertIs(view['groups'][0]['ranks'], record['groups'][0]['ranks'])
                self.assertTrue(view['participants'].readonly)
                self.assertIs(view['participants'].obj, plan.references)
                if size:
                    with self.assertRaises(TypeError):
                        view['participants'][0] = 99
                    values[0] = 99
                    self.assertEqual(plan.view()['participants'][0], 0)
                    values[0] = 0
                view['timing']['dt'] = 9
                self.assertEqual(plan.view()['timing']['dt'], 0.125)
                view = plan.view()
                view['participants'] = list(view['participants'])
                self.assertEqual(json.dumps(view, allow_nan=False).encode(), expected)
        for invalid in (float('nan'), float('inf'), -float('inf')):
            with self.assertRaises(ValueError):
                cp._RootPlan.capture(dict(record, timing={'dt': invalid}))

    def test_grouped_plan_storage_and_json_match(self):
        from salmonpy import _coupled_checkpoint as cp
        from salmonpy.checkpointing import _metadata_digest
        size = 8193
        group = NS(ranks=tuple(reversed(range(size))))
        common = {'groups': [dict(name='field', ranks=group.ranks)], 'timing': {'dt': 1}}
        parts = [{'field': {'electronic_capacity': 8, 'label': i}, 'states': {}} for i in range(3)]
        runs = [(i, _metadata_digest(parts[j])) for i, j in ((0, 0), (4095, 1), (4097, 2), (8192, 0))]
        default, buckets, senders = cp._signature_senders(runs, size)
        def build(compact):
            mode = not compact, compact
            report = (None, mode, b't', default, buckets, dict(zip(senders, parts)))
            return cp._grouped_signature([group], [report], size, mode, b't', common, _metadata_digest(common))[0]
        public, private = build(False), build(True)
        self.assertIsInstance(public['participants'], list)
        self.assertEqual(private['participants'].itemsize, 4)
        self.assertEqual(list(private['participants']), [8192] + [4095] * 4095 + [4097] * 2 + [8192] * 4095)
        plan = cp._RootPlan.capture(private)
        self.assertEqual(len(plan.references), size * 4)
        self.assertLess(len(plan.metadata), 1024)
        view = plan.view()
        view['participants'] = list(view['participants'])
        self.assertEqual(json.dumps(view, allow_nan=False), json.dumps(public, allow_nan=False))

    def test_nonleader_writer_and_distinct_descriptor(self):
        rows = self.simulate()
        self.assertEqual(len({row.token for row in rows}), 1)
        self.assertEqual([row.ordinal for row in rows], [1, 1, 2, 3, 0, 0])
        plan = ParallelPlan((SolverGroup('field', (4, 0), role='field'),
                             SolverGroup('matter', (5, 1, 2, 3), (10,))))
        flat = Domain(6)
        def baseline(rank):
            return signature(flat.endpoint(rank), plan, model='other' if rank == 1 else 'common',
                             local_repartition=True)
        with ThreadPoolExecutor(6) as pool:
            reference = list(pool.map(baseline, range(6)))
        self.assertEqual([row.token for row in rows], [row.token for row in reference])
        full = rows[0].plan.view()
        self.assertEqual(full, reference[0].plan.view())
        full['participants'] = list(full['participants'])
        full = json.loads(json.dumps(full))
        self.assertEqual(full['participants'], [4, 1, 5, 5, 4, 5])
        saved = self.simulate(compact=False)
        self.assertEqual(json.loads(json.dumps(saved[0])), full)
        self.assertEqual(saved[1:], [None] * 5)

    def test_save_timing_is_compact_and_matches_public_json(self):
        from unittest.mock import patch
        from salmonpy._point_timing import PointTiming
        first, second = {'dt': 1, 'axes': ('x', 'y')}, {'dt': 1.0}
        for mixed in (False, True):
            refs = [0, 1, 1, 0] if mixed else [0] * 4
            expected = {p: (first, second)[i] for p, i in zip((10, 30, 80, 120), refs)}

            def timing(plan, rank):
                if rank == 1:
                    # A public dictionary may already have been requested on just one rank.
                    matter = dict(reversed(list(expected.items())))
                elif rank == 2:
                    matter = PointTiming(plan, first, [None, ([second, first], [1-i for i in refs])])
                else:
                    packets = [None, ([first, second], refs)] if mixed else None
                    matter = PointTiming(plan, first, packets)
                return {'dt': 1, 'matter': matter}

            with patch.object(PointTiming, 'expand', side_effect=AssertionError('full expansion')):
                rows = self.simulate(compact=False, timing_factory=timing)
            self.assertEqual(rows[1:], [None] * 5)
            from salmonpy._coupled_checkpoint import _completion_chunks, _TimingRows
            snapshot = rows[0]['timing']['matter']
            self.assertIsInstance(snapshot, _TimingRows)
            self.assertEqual(len(snapshot.bodies), 2 if mixed else 1)
            self.assertIs(snapshot.groups[1].point_ids, rows[0]['groups'][1]['point_ids'])
            completion = {'signature': rows[0], 'files': {'sample': 'digest'}}
            saved = json.loads(''.join(_completion_chunks(completion)))
            self.assertEqual(saved['signature']['timing'], json.loads(json.dumps({'dt': 1, 'matter': expected})))
            self.assertEqual(saved['files'], completion['files'])
            self.assertIsInstance(saved['signature']['timing']['matter']['30']['dt'], float if mixed else int)

    def test_writer_streams_sparse_keys_and_freezes_public_values(self):
        from salmonpy._coupled_checkpoint import _completion_chunks, _save_timing
        plan = ParallelPlan((SolverGroup('late', (2,), (80, 120)), SolverGroup('field', (0,), role='field'),
                             SolverGroup('early', (1,), (1, 7))))
        spec = {'axes': ['x', 'y'], 'text': '試験'}
        timing = {'matter': {p: spec for p in (1, 7, 80, 120)}}
        _, saved = _save_timing(timing, plan, True)
        expected = json.loads(json.dumps(timing))
        spec['axes'].clear()
        timing['matter'].clear()
        for _ in range(2):
            result = json.loads(''.join(_completion_chunks({'signature': {'timing': saved}})))
            self.assertEqual(result['signature']['timing'], expected)
            self.assertEqual(list(result['signature']['timing']['matter']), ['80', '120', '1', '7'])

    def test_uniform_writer_has_no_per_point_key_table(self):
        from salmonpy._coupled_checkpoint import _save_timing, _completion_chunks
        from salmonpy._point_timing import PointTiming
        plan = ParallelPlan((SolverGroup('field', (0,), role='field'),
                             SolverGroup('material', (1,), tuple(range(16384)))))
        declaration = {'matter': PointTiming(plan, {'dt': .5}, None)}
        _, saved = _save_timing(declaration, plan, True)
        rows = saved['matter']
        self.assertIs(rows.groups, plan.groups)
        self.assertEqual(len(rows.bodies), 1)
        self.assertEqual(len(rows.runs), 4)
        chunks = _completion_chunks({'signature': {'timing': saved}})
        count = 0
        for chunk in chunks:
            self.assertLess(len(chunk), 128)
            count += chunk.count('"dt"')
        self.assertEqual(count, 16384)

    def test_empty_and_invalid_writer_runs(self):
        from salmonpy._coupled_checkpoint import _TimingRows, _completion_chunks
        groups = (SolverGroup('field', (0,), role='field'),)
        def encode(groups, runs):
            rows = _TimingRows(groups, ('{}',), runs)
            return ''.join(_completion_chunks({'signature': {'timing': {'matter': rows}}}))
        self.assertEqual(json.loads(encode(groups, b''))['signature']['timing']['matter'], {})
        groups += (SolverGroup('m', (1,), (1, 3)),)
        for runs in (b'', bytes([0]), bytes([0, 0]), bytes([1, 2]), bytes([0, 1]), bytes([0, 3])):
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                encode(groups, runs)

    def test_save_rejects_local_timing_disagreement(self):
        from salmonpy._point_timing import PointTiming
        for fault in ('type', 'order', 'invalid', 'missing', 'negative', 'nonfinite', 'plan', 'key', 'float-key'):
            def timing(plan, rank):
                specs = [{'dt': 1}, {'dt': 1.0}]
                refs = [0, 1, 1, 0]
                if rank == 2:
                    if fault in ('key', 'float-key'):
                        points = (10.0 if fault == 'float-key' else 11, 30, 80, 120)
                        return {'matter': {p: specs[k] for p, k in zip(points, refs)}}
                    if fault == 'type':
                        specs[0]['dt'] = 1.0
                    if fault == 'order':
                        refs = [1, 0, 1, 0]
                    if fault == 'invalid':
                        refs[2] = 2
                    if fault == 'negative':
                        refs[2] = -1
                    if fault == 'missing':
                        refs.pop()
                    if fault == 'nonfinite':
                        specs[1]['dt'] = float('nan')
                    if fault == 'plan':
                        plan = ParallelPlan(plan.groups)
                return {'matter': PointTiming(plan, None, [None, (specs, refs)])}

            with self.subTest(fault=fault):
                rows = self.simulate(fault=fault, compact=False, timing_factory=timing)
                self.assertTrue(all(isinstance(row, str) and 'signature' in row for row in rows))
                self.assertEqual(len(set(rows)), 1)

    def test_outliers_rejected_across_groups(self):
        for fault in ('plan', 'timing', 'group', 'mode', 'invalid', 'extra', 'missing', 'changed', 'range', 'reference', 'ordinals'):
            with self.subTest(fault=fault):
                rows = self.simulate(fault)
                self.assertTrue(all(isinstance(row, str) and 'signature' in row for row in rows))
                self.assertEqual(len(set(rows)), 1)


class DirectAdmission(unittest.TestCase):
    """Exercise metadata votes only, without binding or executing any callbacks."""

    def simulate(self, fault=None):
        from unittest.mock import patch
        from salmonpy import checkpointing as cp
        from threading import local

        domain = Domain(4)
        thread = local()
        validations = []
        decisions = []
        original = cp._validate_declarations

        def validate(*args):
            validations.append(thread.rank)
            if fault == 'root':
                raise ValueError('root validation failed')
            return original(*args)

        def worker(rank):
            thread.rank = rank
            endpoint = domain.endpoint(rank)
            def broadcast(value, root):
                if rank == root:
                    decisions.append(value)
                return endpoint.bcast(value, root)
            comm = NS(rank=rank, size=4, gather=endpoint.gather, bcast=broadcast,
                      allgather=lambda value: self.fail('unexpected declaration allgather'))
            groups = [asdict(g) for g in fixture(4, rank == 2 and fault == 'plan').groups]
            cap = CheckpointCapability('other/1' if rank == 2 and fault == 'model' else 'mock/1',
                                       ('save', 'restore'), (3 if rank else 1,))
            kwargs = {'states': {10: cap}} if rank else {'field': cap}
            try:
                record = check_checkpoint_compatibility(
                    comm, groups, _root_only=True, **kwargs,
                    local_error='bad declaration' if rank == 2 and fault == 'local' else None)
                saved = record.get('_saved_digest', record)
                if rank == 2 and fault == 'digest':
                    saved = type(saved)(bytes(32))
                return check_checkpoint_compatibility(comm, groups, operation='restore',
                                                      saved=saved, _root_only=True, **kwargs)
            except InputError as exc:
                return str(exc)

        with patch.object(cp, '_validate_declarations', validate), ThreadPoolExecutor(4) as pool:
            results = list(pool.map(worker, range(4)))
        self.assertEqual(validations, [0] * len(decisions))
        return results, decisions

    def test_only_root_checks_and_retains_all_declarations(self):
        results, decisions = self.simulate()
        self.assertEqual(len(decisions), 2)
        self.assertEqual(decisions[0], decisions[1])
        failure, digest = decisions[0]
        self.assertIsNone(failure)
        self.assertEqual(len(digest), 32)
        self.assertEqual(len(results[0]['participants']), 4)
        for rank in range(1, 4):
            self.assertEqual(results[rank]['participants'], {rank: results[0]['participants'][rank]})
            self.assertEqual(results[rank]['_saved_digest'].value, digest)

    def test_all_ranks_reject_before_callbacks(self):
        for fault, reason in [('model', 'within MPI group'), ('plan', 'plans differ'),
                              ('local', 'bad declaration'), ('digest', 'records differ'),
                              ('root', 'root validation failed')]:
            with self.subTest(fault=fault):
                results, decisions = self.simulate(fault)
                self.assertEqual(results, [decisions[-1][0]] * 4)
                self.assertIn(reason, results[0])


class GroupVotes(unittest.TestCase):
    def run_votes(self, fault=None):
        plan = ParallelPlan((SolverGroup('field', (5, 0, 2), role='field'),
                             SolverGroup('matter', (4, 1, 3, 6), tuple(range(16))),
                             SolverGroup('single', (7,), (16,))))
        groups = [asdict(g) for g in plan.groups]
        domain = Domain(8)
        rows = [None] * 8

        def worker(rank):
            comm = domain.endpoint(rank)
            gather = comm.gather
            def track(row, root):
                rows[rank] = row
                entries = gather(row, root)
                if rank == 0:
                    if fault == 'swapped':
                        entries[1], entries[3] = entries[3], entries[1]
                    if fault == 'leader':
                        entries[4] = entries[1]
                    if fault == 'missing':
                        entries.pop()
                return entries
            comm.gather = track
            owner = next(group for group in plan.groups if rank in group.ranks)
            identity = 'different' if rank == 0 and fault == 'outlier' else 'shared'
            cap = CheckpointCapability('mock/1', ('save', 'restore'), (len(owner.ranks),), identity)
            kwargs = ({'field': cap} if owner.role == 'field'
                      else {'states': {i: cap for i in (owner.point_ids if rank == 4 else reversed(owner.point_ids))}})
            try:
                return check_checkpoint_compatibility(comm, groups, _root_only=True, **kwargs)
            except InputError as exc:
                return str(exc)

        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(worker, range(8)))
        return rows, results

    def test_group_sharing_and_wire_size(self):
        import pickle
        from salmonpy.checkpointing import _metadata_digest, _compatibility_digest
        rows, results = self.run_votes()
        record = results[0]
        participants = record['participants']
        self.assertEqual([i for i, row in enumerate(rows) if isinstance(row[2], dict)], [4, 5, 7])
        self.assertEqual(len({id(p['states']) for p in participants}), 3)
        self.assertEqual(_compatibility_digest(record), _metadata_digest(record))
        for rank, row in enumerate(rows):
            if rank not in (4, 5, 7):
                self.assertEqual(row[2][0], rank)
                self.assertEqual(len(row[2][1]), 32)
            self.assertEqual(participants[rank], results[rank]['participants'][rank])
        def size(value):
            return len(pickle.dumps(value, protocol=5))
        full = [row[:2] + (participants[i],) + row[3:] for i, row in enumerate(rows)]
        self.assertLess(sum(map(size, rows[1:])), sum(map(size, full[1:])))

    def test_missing_swapped_and_divergent_votes(self):
        for fault, reason in [('missing', 'inventory'), ('swapped', 'rank 1'),
                              ('leader', 'leader'), ('outlier', 'rank 0')]:
            with self.subTest(fault=fault):
                _, results = self.run_votes(fault)
                self.assertEqual(results, [results[0]] * 8)
                self.assertIn(reason, results[0])


class HierarchicalAdmission(unittest.TestCase):
    def simulate(self, fault=None):
        from queue import Queue
        from salmonpy.checkpointing import _metadata_digest

        plan = ParallelPlan((SolverGroup('field', (5, 1, 3), role='field'),
                             SolverGroup('matter', (4, 0, 2, 6), (10,)),
                             SolverGroup('single', (7,), (11,))))
        groups = [asdict(g) for g in plan.groups]
        world = Domain(8)
        solvers = [Domain(len(group.ranks)) for group in plan.groups]
        leaders = Domain(3)
        link = Queue()
        sent = []
        reports = []

        def worker(rank):
            index = next(i for i, g in enumerate(plan.groups) if rank in g.ranks)
            group = plan.groups[index]
            local = solvers[index].endpoint(group.ranks.index(rank))
            representative = leaders.endpoint(index)
            def receive_vote(source, tag):
                packet = local.recv(source, tag)
                if rank == 5 and source == 1 and fault == 'swap':
                    return (3,) + packet[1:]
                if rank == 4 and fault == 'missing':
                    return (packet[0], 0) + packet[2:]
                return packet

            def gather_leaders(value, root):
                reports.append((rank, root))
                rows = representative.gather(value, root)
                if rank == 4 and fault == 'group':
                    rows.pop()
                return rows

            def send(value, dest, tag):
                sent.append((rank, dest, len(value)))
                link.put((rank, tag, value))

            def recv(source, tag):
                sender, code, value = link.get(timeout=4)
                self.assertEqual((sender, code), (source, tag))
                return value

            context = NS(group=group, plan=plan, solver_comm=NS(rank=local.rank, size=local.size,
                         send=local.send, recv=receive_vote),
                         leaders=NS(rank=index, gather=gather_leaders), _error_comm=NS(send=send, recv=recv))
            comm = NS(rank=rank, size=8, bcast=world.endpoint(rank).bcast,
                      allgather=lambda value: self.fail('world declaration allgather'))
            fmt = 'other/1' if rank == 2 and fault == 'model' else 'mock/1'
            cap = CheckpointCapability(fmt, ('save', 'restore'), (len(group.ranks),))
            args = {'field': cap} if index == 0 else {'states': {group.point_ids[0]: cap}}
            try:
                return check_checkpoint_compatibility(
                    comm, groups, _root_only=True, _context=context, **args,
                    local_error='local failure' if rank == 1 and fault == 'local' else None,
                    operation='restore' if fault == 'operation' and index == 2 else 'save')
            except InputError as exc:
                return str(exc)

        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(worker, range(8)))
        self.assertCountEqual(reports, [(5, 1), (4, 1), (7, 1)])
        self.assertEqual(sent, [(4, 0, 2 if fault == 'group' else 3)])
        if not fault:
            record = results[0]
            self.assertEqual([p['rank'] for p in record['participants']], list(range(8)))
            from salmonpy.checkpointing import _ParticipantRows
            rows = record['participants']
            self.assertIsInstance(rows, _ParticipantRows)
            self.assertEqual(len(rows._bodies), 3)
            self.assertIsNot(rows[0], rows[0])
            self.assertEqual(list.__len__(rows), 0)
            materialized = dict(record, participants=list(rows))
            self.assertEqual(json.dumps(record, indent=2), json.dumps(materialized, indent=2))
            expected = _metadata_digest(materialized)
            for rank in range(1, 8):
                self.assertEqual(results[rank]['_saved_digest'].value, expected)
                self.assertEqual(results[rank]['participants'], {rank: record['participants'][rank]})
        return results

    def test_nonleader_writer_gets_only_group_reports(self):
        self.simulate()

    def test_failures_reach_every_rank(self):
        for fault, reason in [('local', 'group field rank 1: InputError: local failure'), ('model', 'rank 2'),
                              ('swap', 'rank 1'), ('missing', 'vote count'),
                              ('group', 'group inventory'), ('operation', 'operation differs')]:
            with self.subTest(fault=fault):
                results = self.simulate(fault)
                self.assertEqual(results, [results[0]] * 8)
                self.assertIn(reason, results[0])


class StreamingAdmission(unittest.TestCase):
    def test_thirteen_ranks_reduce_without_gather(self):
        from salmonpy.checkpointing import _group_digest, _group_report
        group = SolverGroup('field', tuple(reversed(range(13))), role='field')
        body = dict(rank=12, group='field', states={}, field={'format': 'mock/1'})
        digest = _group_digest(body)
        for fault in (None, 'early', 'nested', 'leader'):
            domain = Domain(13)
            incoming = []
            def worker(index):
                comm = domain.endpoint(index)
                rank = group.ranks[index]
                vote = body if not index else (rank, digest)
                if fault == 'nested' and index == 11:
                    vote = (rank, bytes(32))
                error = 'bad input' if (fault, index) in (('early', 1), ('leader', 0)) else None
                def receive(source, tag):
                    packet = comm.recv(source, tag)
                    if index == 0:
                        incoming.append((source, packet[1]))
                    return packet
                local = NS(rank=index, size=13, send=comm.send, recv=receive)
                return _group_report(group, local, (error, b'plan', vote, 'save', None))

            with ThreadPoolExecutor(13) as pool:
                results = list(pool.map(worker, range(13)))
            self.assertEqual(len(domain.trace), 12)
            self.assertEqual([source for source, _ in incoming], [1, 2, 4, 8])
            self.assertEqual(results[1:], [None] * 12)
            if fault is None:
                self.assertEqual(incoming, [(1, 1), (2, 2), (4, 4), (8, 5)])
                self.assertEqual(results[0], (None, b'plan', body, 'save', None))
            else:
                self.assertIn('rank 1' if fault == 'nested' else 'bad input', results[0][0])

    def test_large_rank_index_has_no_materialized_rows(self):
        from salmonpy.checkpointing import _ParticipantRows
        size = 640000
        groups = [dict(name=str(i), ranks=range(i, size, 3)) for i in range(3)]
        reports = [(None, None, dict(rank=i, group=str(i), states={}, field=None))
                   for i in range(3)]
        rows = _ParticipantRows(size, groups, reports)
        self.assertEqual(len(rows), size)
        self.assertEqual(len(rows._bodies), 3)
        self.assertEqual(rows._owners.buffer_info()[1], size)
        for rank in (0, size // 2, size - 1):
            self.assertEqual(rows[rank]['rank'], rank)
            self.assertEqual(rows[rank]['group'], str(rank % 3))
        self.assertEqual(list.__len__(rows), 0)
