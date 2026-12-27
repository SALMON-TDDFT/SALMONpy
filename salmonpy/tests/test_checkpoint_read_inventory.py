"""Shared temporary payloads and simulated ranks only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import local
import unittest
from unittest.mock import patch

from salmonpy import _coupled_checkpoint as cp
from test_direct_response import Domain


class ReadInventory(unittest.TestCase):
    def simulate(self, count, fault=None):
        domain = Domain(4)
        thread = local()
        reads, stats, scans = [], [], []
        digest, stat, iterdir = cp.digest, Path.stat, Path.iterdir

        def attribute(path, **kwargs):
            stats.append((thread.rank, path.name))
            return stat(path, **kwargs)

        def link_attribute(path):
            return attribute(path, follow_symlinks=False)

        def scan(path):
            scans.append(thread.rank)
            if fault == 'scan':
                raise OSError('scan failed')
            return iterdir(path)

        def read(path):
            reads.append((thread.rank, path.name))
            result = digest(path)
            if fault == 'changed' and path == target:
                path.write_bytes(b'changed')
            return result

        def verify(rank):
            thread.rank = rank
            world = domain.endpoint(rank)
            inventory = dict(reversed(list(files.items()))) if rank % 2 else files
            report = error = None
            try:
                report = cp._verify_files(root, inventory, rank, domain.size)
            except (OSError, ValueError) as exc:
                error = str(exc)
            return report, world.allgather(error)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'complete.json').write_bytes(b'{}')
            files = {}
            for i in range(count):
                path = root / f'p{i}'
                path.write_bytes(bytes(i + 1))
                files[path.name] = digest(path)
            target = root / 'p1'
            if fault in ('missing', 'link'):
                target.unlink()
            if fault == 'link':
                target.symlink_to(root / 'p0')
            if fault == 'extra':
                (root / 'extra').touch()
            if fault == 'corrupt':
                target.write_bytes(b'xx')
            with patch.object(Path, 'stat', attribute), patch.object(Path, 'lstat', link_attribute), \
                    patch.object(Path, 'iterdir', scan), \
                    patch.object(cp, 'digest', read), ThreadPoolExecutor(4) as pool:
                results = list(pool.map(verify, range(4)))
        return results, reads, stats, scans

    def test_owner_only_and_empty_shards(self):
        for count in (2, 9):
            results, reads, stats, scans = self.simulate(count)
            owners = [(i % 4, f'p{i}') for i in range(count)]
            self.assertCountEqual(reads, owners)
            self.assertCountEqual(stats, owners * 2)
            self.assertEqual(scans, [0])
            for rank, (report, errors) in enumerate(results):
                self.assertEqual(errors, [None] * 4)
                assigned = range(rank, count, 4)
                self.assertEqual(report, dict(rank=rank, files_checked=len(assigned),
                                              bytes_checked=sum(i + 1 for i in assigned)))

    def test_all_ranks_receive_verification_errors(self):
        for fault, rank, reason in [('missing', 1, 'p1'), ('link', 1, 'invalid checkpoint payload'),
                                    ('changed', 1, 'changed while hashing'), ('corrupt', 1, 'checksum'),
                                    ('extra', 0, 'inventory'), ('scan', 0, 'scan failed')]:
            with self.subTest(fault=fault):
                results, reads, _, _ = self.simulate(6, fault)
                for _, errors in results:
                    self.assertIn(reason, errors[rank])
                if fault == 'link':
                    self.assertNotIn((1, 'p1'), reads)


class ManifestDistribution(unittest.TestCase):
    def simulate(self, repartition=False, fault=None, indexed=False):
        import json
        domain = Domain(4)
        thread = local()
        calls = []
        original_read, original_load, original_sort = Path.open, cp.read_index, cp.FileIndex.assign

        def counted(label, operation):
            def run(*args, **kwargs):
                if label != 'read' or args[0].name == 'complete.json':
                    calls.append((label, thread.rank))
                return operation(*args, **kwargs)
            return run

        def verify(rank):
            thread.rank = rank
            world = domain.endpoint(rank)
            error = result = None
            try:
                meta, token, shard, inventory = cp._distribute_manifest(world, root, repartition)
                report = cp._verify_shard(root, shard, rank, inventory)
                result = meta, token, shard, report
            except (ValueError, OSError) as exc:
                error = str(exc)
            return result, world.allgather(error)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            ranks = 1 if repartition else 4
            names = ['frames.json'] + [f'rank-{i}.json' for i in range(ranks)]
            if not repartition:
                names += ['worker-2-point-10.bin', 'field-1.bin', 'electronic-3-point-4.bin']
            files = {}
            for name in reversed(names):
                path = root / name
                path.write_bytes(name.encode())
                files[name] = cp.digest(path)
            if fault == 'checksum':
                files['frames.json'] = 'bad'
            if fault == 'missing':
                del files['rank-1.json']
            if fault == 'corrupt':
                (root / sorted(files)[3]).write_bytes(b'bad')
            header = dict(schema='salmonpy.native-direct/4', ranks=ranks, files=files, step=47)
            (root / 'complete.json').write_text('{' if fault == 'json' else json.dumps(header), encoding='utf-8')
            with patch.object(Path, 'open', counted('read', original_read)), \
                    patch.object(cp, 'read_index', counted('parse', original_load)), \
                    patch.object(cp.FileIndex, 'assign', counted('order', original_sort)), \
                    ThreadPoolExecutor(4) as pool:
                results = list(pool.map(verify, range(4)))
        return files, calls, results

    def test_single_reader_and_disjoint_packets(self):
        for repartition in (False, True):
            files, calls, results = self.simulate(repartition)
            self.assertEqual(calls, [('parse', 0), ('read', 0), ('order', 0)])
            expected = [[], ['field-1.bin'], ['worker-2-point-10.bin'], ['electronic-3-point-4.bin']]
            for rank, (result, errors) in enumerate(results):
                self.assertEqual(errors, [None] * 4)
                meta, token, shard, report = result
                self.assertEqual(meta['step'], 47)
                self.assertEqual(token, results[0][0][1])
                self.assertEqual(shard, sorted(files.items())[rank::4])
                self.assertEqual(report['files_checked'], len(shard))
                if repartition:
                    self.assertNotIn('files', meta)
                else:
                    self.assertCountEqual(meta['files'], expected[rank])

    def test_root_and_remote_errors(self):
        for fault, reason in [('json', 'JSONDecodeError'), ('checksum', 'checksum'),
                              ('missing', 'missing rank'), ('corrupt', 'checksum')]:
            with self.subTest(fault=fault):
                _, _, results = self.simulate(fault=fault)
                for _, errors in results:
                    self.assertEqual(errors, results[0][1])
                    self.assertIn(reason, errors[3])
                    if fault != 'corrupt':
                        self.assertEqual(len(set(errors)), 1)


class RebalancedInventory(unittest.TestCase):
    """Synthetic metadata and files only, including cross-group verification."""
    def simulate(self, before, after, fault=None, sizes=None, balance=True):
        from types import SimpleNamespace as NS

        def layout(counts):
            groups, refs, descriptors = [], [], {}
            for i, count in enumerate(counts):
                start = len(refs)
                ranks = list(range(start, start + count))[::-1]
                groups.append(dict(name=str(i), role='material' if i else 'field',
                                   ranks=ranks, point_ids=[i] if i else []))
                refs.extend([start] * count)
                backend = dict(electronic_repartition='orbital-k-space/2', decomposition=[count, 1, 1, 1, 1])
                descriptors[str(start)] = dict(field=None if i else dict(decomposition=[count]),
                                               states={str(i): dict(backend=backend)} if i else {})
            return dict(groups=groups, participants=refs, descriptors=descriptors, steps=8, timing={'dt': 1})

        saved, current = layout(before), layout(after)
        writers, readers = Domain(sum(before)), Domain(sum(after))
        plan = NS(groups=[NS(**g) for g in current['groups']])
        solvers = [Domain(n) for n in after]
        rows = [None] * writers.size
        names = {}
        for i, group in enumerate(saved['groups']):
            for rank in group['ranks']:
                rows[rank] = dict(rank=rank, group=str(i))
                payload = f'worker-{rank}-point-{i}.bin' if i else f'field-spatial-{rank}.bin'
                names[rank] = [f'rank-{rank}.json']
                if not (fault == 'missing' and rank == 0):
                    names[rank].append(payload)
        names[0].append('frames.json')

        def write(rank):
            def header():
                return dict(schema='salmonpy.native-direct/4', ranks=writers.size, signature=saved,
                            compatibility=dict(participants=rows))
            cp._write_rank_blocks(writers.endpoint(rank), root, names[rank], header)

        def verify(rank):
            world = readers.endpoint(rank)
            gid = next(i for i, g in enumerate(plan.groups) if rank in g.ranks)
            group = plan.groups[gid]
            ctx = NS(plan=plan, group=group, group_id=gid,
                     solver_comm=solvers[gid].endpoint(group.ranks.index(rank)))
            def send(item, dest, tag):
                if tag == 27128 and item and fault == 'dropped':
                    item = []
                if tag == 27128 and item and fault == 'digest':
                    name, _, length = item[0]
                    item = [(name, bytes(32), length), *item[1:]]
                if tag == 27128 and item and fault == 'short_digest':
                    item = [(item[0][0], bytes(31), item[0][2])]
                if tag == 27128 and item and fault == 'bad_transfer':
                    item = [('..', item[0][1], 1)]
                if tag == 27126 and fault == 'malformed':
                    item = ()
                if tag == 27126 and fault == 'range':
                    item = (item[0], item[1] + 1, *item[2:])
                world.send(item, dest, tag)
            error = summary = expected = None
            try:
                meta, _, shard, _ = cp._distribute_manifest(
                    world, root, True, current, NS(send=send, recv=world.recv), ctx)
                family = ('worker', str(gid)) if gid else 'field-spatial'
                if not cp._has_donors(meta, family, []):
                    raise ValueError('missing family')
                cp._distributed_source(meta, current, rank)
                report = cp._verify_shard(root, shard, rank)
                expected = meta['_directory_summary']
                summary = cp.inventory_summary(name for name, _ in shard)
            except ValueError as exc:
                error = str(exc)
            try:
                cp._agree_checkpoint(world, world, error, summary=summary, expected=expected)
            except ValueError as exc:
                return str(exc)
            return [name for name, _ in shard], report['bytes_checked']

        with TemporaryDirectory() as directory, ThreadPoolExecutor(max(sum(before), sum(after))) as pool:
            root = Path(directory)
            for owner, files in names.items():
                for name in files:
                    length = sizes[owner] if sizes and name.endswith('.bin') else 16
                    (root / name).write_bytes(b'x' * length if name != 'frames.json' else b'')
            list(pool.map(write, range(writers.size)))
            if fault == 'checksum':
                (root / 'field-spatial-0.bin').write_bytes(b'changed')
            if fault == 'stat':
                (root / 'field-spatial-0.bin').unlink()
            if balance:
                results = list(pool.map(verify, range(readers.size)))
            else:
                with patch.object(cp, '_balance_verification_bytes',
                                  lambda world, transport, root, shard: (shard, None)):
                    results = list(pool.map(verify, range(readers.size)))
        if fault:
            self.assertEqual(len(set(results)), 1)
            return results[0]
        self.assertCountEqual([name for files, _ in results for name in files],
                              [name for files in names.values() for name in files])
        if sizes:
            self.assertEqual(sum(n for _, n in results), sum(sizes) + 16 * len(sizes))
            return [n for _, n in results]
        limit = (writers.size + readers.size - 1) // readers.size
        self.assertEqual(max(n for _, n in results), 32 * limit)
        return [e for e in readers.trace if isinstance(e, tuple) and e[-1] == 27126]

    def test_planning_lookups_and_assignment_messages(self):
        from hashlib import sha256
        from types import SimpleNamespace as NS
        for counts, lookups, messages in (((2, 2), 8, 2), ((1, 2), 6, 2),
                                         ((1, 3), 9, 2), ((3, 1), 9, 3)):
            with self.subTest(counts=counts), TemporaryDirectory() as directory:
                root = Path(directory)
                domain = Domain(2)
                items = [[], []]
                calls, sent = [], []
                original = Path.lstat
                def stat(path):
                    calls.append(path.name)
                    return original(path)
                for rank, count in enumerate(counts):
                    for i in range(count):
                        name = f'file-{rank}-{i}'
                        payload = name.encode()
                        (root / name).write_bytes(payload)
                        items[rank].append((name, sha256(payload).hexdigest()))

                def worker(rank):
                    endpoint = domain.endpoint(rank)
                    def send(item, dest, tag):
                        sent.append((rank, tag))
                        endpoint.send(item, dest, tag)
                    shard, error = cp._balance_verification_bytes(
                        endpoint, NS(send=send, recv=endpoint.recv), root, items[rank])
                    self.assertIsNone(error)
                    cp._verify_shard(root, shard, rank)
                    return list(shard)
                with ThreadPoolExecutor(2) as pool, patch.object(Path, 'lstat', stat), \
                        patch.object(cp.os, 'fstat', wraps=cp.os.fstat) as opened:
                    results = list(pool.map(worker, range(2)))
                self.assertCountEqual(results[0] + results[1], items[0] + items[1])
                self.assertEqual(len(sent), messages)
                descriptor_lookups = 3 * sum(counts) - lookups
                # Windows also verifies the planned path stamp for each descriptor lookup.
                path_lookups = lookups + descriptor_lookups if cp.os.name == 'nt' else lookups
                self.assertEqual(len(calls), path_lookups)
                self.assertEqual(opened.call_count, descriptor_lookups)

    def test_stamp_width_and_lossless_fallback(self):
        from types import SimpleNamespace as NS
        info = NS(st_dev=2**64 - 1, st_ino=2**63 + 7, st_size=2**40,
                  st_mtime_ns=-2**63, st_ctime_ns=2**63 - 1)
        packed = cp._pack_payload_stamp(info)
        self.assertEqual(len(packed), 40)
        self.assertEqual(cp._STAMP.unpack(packed), cp._payload_stamp(info))
        for field, value in [('st_dev', -1), ('st_ino', 2**80), ('st_mtime_ns', -2**64),
                             ('st_ctime_ns', 2**63)]:
            unusual = NS(**{**vars(info), field: value})
            self.assertEqual(cp._pack_payload_stamp(unusual), cp._payload_stamp(unusual))

    def test_binary_assignment_round_trip_size(self):
        import pickle
        work = [(f'worker-{i}-point-10.bin', f'{i:064x}', 4096) for i in range(32)]
        outgoing, keep = cp._split_verification_work(work, 2 * 4096 * 16)
        self.assertEqual(keep, work[16:])
        for packet in (outgoing, (2**40, outgoing)):
            original = work[:16] if packet is outgoing else (2**40, work[:16])
            encoded = pickle.dumps(packet, protocol=5)
            self.assertLess(len(encoded), len(pickle.dumps(original, protocol=5)))
            decoded = pickle.loads(encoded)
            rows = decoded if packet is outgoing else decoded[1]
            self.assertEqual([(name, sha.hex(), length) for name, sha, length in rows], work[:16])

    def test_planned_file_replaced_or_changed(self):
        from hashlib import sha256
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'sample'
            path.write_bytes(b'original')
            def snapshot():
                work = [(path.name, sha256(b'original').hexdigest(), 8)]
                return cp._VerificationShard(work, {path.name: cp._pack_payload_stamp(path.lstat())})
            shard = snapshot()
            replacement = root / 'replacement'
            replacement.write_bytes(b'original')
            replacement.replace(path)
            with patch.object(cp.os, 'read', side_effect=AssertionError('read replaced file')), \
                    self.assertRaisesRegex(ValueError, 'changed before hashing'):
                cp._verify_shard(root, shard, 0)
            shard = snapshot()
            original = cp.os.read
            def read(fd, count):
                data = original(fd, count)
                if data:
                    path.write_bytes(b'x')
                return data
            with patch.object(cp.os, 'read', read), self.assertRaisesRegex(ValueError, 'changed while hashing'):
                cp._verify_shard(root, shard, 0)

    def test_repartition_pairing_and_file_choice(self):
        for size in range(2, 66):
            axes = cp._repartition_axes(size)
            self.assertLessEqual(len(axes), 3)
            for rank in range(size):
                peers = [(axis-rank) % size for axis in axes]
                self.assertEqual(len(set(peers)), len(peers))
                for axis, peer in zip(axes, peers):
                    self.assertEqual((axis-peer) % size, rank)
        work = [(str(n), 'ab'*32, n) for n in (91, 30, 20, 0)]
        sent, kept = cp._split_verification_work(work, 100, compare=True)
        self.assertEqual([item[2] for item in sent], [30, 20])
        self.assertEqual(kept, [work[0], work[-1]])
        sent, kept = cp._split_verification_work(work, 180, compare=True)
        self.assertEqual([item[2] for item in sent], [91])
        self.assertEqual(kept, work[1:])

    def test_skewed_verification_bytes(self):
        for before, after, sizes in (
                ((8, 8), (4, 4), [4096] * 8 + [64] * 8),
                ((8, 4), (3, 2), [8192] * 4 + [64] * 8)):
            initial = self.simulate(before, after, sizes=sizes, balance=False)
            balanced = self.simulate(before, after, sizes=sizes)
            self.assertLess(max(balanced), max(initial))
            self.assertGreaterEqual(max(balanced), max(sizes))

    def test_single_large_file_is_not_split(self):
        sizes = [65536] + [16] * 7
        before = self.simulate((4, 4), (2, 2), sizes=sizes, balance=False)
        after = self.simulate((4, 4), (2, 2), sizes=sizes)
        self.assertLessEqual(max(after), max(before))
        self.assertGreaterEqual(max(after), max(sizes))

    def test_byte_assignment_errors_reject_every_verifier(self):
        for fault, reason in [('stat', 'FileNotFoundError'), ('bad_transfer', 'invalid checkpoint verification'),
                              ('dropped', 'inventory mismatch'), ('digest', 'checksum mismatch'),
                              ('short_digest', 'invalid checkpoint verification')]:
            result = self.simulate((8, 8), (4, 4), fault, sizes=[4096] * 8 + [64] * 8)
            self.assertIn(reason, result)

    def test_reassign_only_excess_blocks(self):
        self.assertFalse(self.simulate((4, 4), (4, 4)))
        self.assertEqual(len(self.simulate((11, 1), (1, 11))), 1)
        self.assertEqual(len(self.simulate((1, 11), (11, 1))), 1)
        self.assertEqual(len(self.simulate((7, 5, 1, 1), (1, 1, 3, 2))), 2)
        self.assertEqual(len(self.simulate((8, 4, 1, 1), (1, 1, 3, 2))), 3)
        self.assertIn('invalid checkpoint helper report',
                      self.simulate((8, 4, 1, 1), (1, 1, 3, 2), 'malformed'))

    def test_helper_failure_rejects_all(self):
        for fault, reason in [('missing', 'missing family'), ('range', 'helper range differs'),
                              ('checksum', 'checksum mismatch')]:
            with self.subTest(fault=fault):
                self.assertIn(reason, self.simulate((11, 1), (1, 11), fault))


class CompatibilityDistribution(unittest.TestCase):
    """Metadata admission only. No backend callbacks or state operations."""

    def simulate(self, repartition=False, fault=None, indexed=False, counters=(), compact=False):
        import json
        from dataclasses import asdict
        from salmonpy.checkpointing import CheckpointCapability, check_checkpoint_compatibility
        from test_compact_checkpoint_metadata import fixture, signature

        domain = Domain(4)
        plan = fixture(4)
        live = fixture(4, reverse=True)
        solvers = [Domain(1), Domain(3)]
        transfers, checked = [], []
        groups = [asdict(g) for g in plan.groups]

        def declarations(rank):
            cap = CheckpointCapability('mock/1', ('save', 'restore'), (3 if rank else 1,))
            return {'states': {10: cap}} if rank else {'field': cap}

        def prepare(rank):
            comm = domain.endpoint(rank)
            return (signature(comm, plan),
                    check_checkpoint_compatibility(comm, groups, **declarations(rank)))

        def verify(rank):
            comm = domain.endpoint(rank)
            try:
                from types import SimpleNamespace as NS
                group = live.groups[int(rank != 0)]
                local = solvers[int(rank != 0)].endpoint(group.ranks.index(rank))
                context = NS(plan=live, group=group, group_id=int(rank != 0), solver_comm=local)
                def send(value, dest, tag):
                    transfers.append((dest, tag))
                    if tag == 27114 and not value[0]:
                        self.assertEqual(len(value[1]), 2)
                    comm.send(value, dest, tag)
                live_signature = signatures[rank] if compact else current
                if compact and rank == 2 and fault == 'swap':
                    live_signature = signatures[1]
                if compact and rank == 2 and fault == 'stale':
                    live_signature = stale[rank]
                if rank == 2 and fault == 'signature':
                    live_signature = dict(current, timing={'dt': 99})
                if rank == 2 and fault == 'groups':
                    live_signature = dict(current, groups=old['groups'])
                error = summary = expected = None
                try:
                    meta, _, shard, _ = cp._distribute_manifest(
                        comm, root, repartition, live_signature, NS(send=send, recv=comm.recv), context)
                    if repartition:
                        source = cp._distributed_source(meta, live_signature, rank)
                        if indexed:
                            family = ('worker', '10') if rank else 'field-spatial'
                            if not cp._has_donors(meta, family, []):
                                raise ValueError('missing donor ' + str(family))
                            cp._verify_shard(root, shard, rank)
                            checked.extend((rank, name) for name, _ in shard)
                            summary = cp.inventory_summary(name for name, _ in shard)
                            expected = meta['_directory_summary']
                except ValueError as exc:
                    error = str(exc)
                cp._agree_checkpoint(comm, comm, error, summary=summary, expected=expected)
                record = meta['compatibility']
                if repartition:
                    self.assertNotIn('files', meta)
                    self.assertEqual(cp._has_donors(meta, 'field-spatial', []), not indexed or rank == 0)
                    self.assertEqual(cp._has_donors(meta, ('worker', '10'), []),
                                     rank != 0 and fault != 'donor')
                    self.assertFalse(cp._has_donors(meta, ('electronic', '10'), []))
                    self.assertEqual(list(record['participants']), [source])
                    return record['participants']
                if fault == 'outlier' and rank == 2:
                    record = type(record)(bytes(32))
                check_checkpoint_compatibility(comm, groups, operation='restore',
                                               saved=record, **declarations(rank))
                return record.value
            except ValueError as exc:
                return str(exc)

        with TemporaryDirectory() as directory, ThreadPoolExecutor(4) as pool:
            root = Path(directory)
            old, saved = list(pool.map(prepare, range(4)))[0]
            current = dict(old, groups=[dict(g) for g in old['groups']])
            if repartition:
                current['groups'][1]['ranks'] = [3, 2, 1]
            invalid_groups = {'duplicate': [1, 2, 2], 'overlap': [1, 2, 0],
                              'omitted': [1, 2], 'outside': [1, 2, 4],
                              'negative': [1, 2, -1], 'boolean': [True, 2, 3]}
            if fault in invalid_groups:
                old['groups'][1]['ranks'] = invalid_groups[fault]
            if fault == 'foreign':
                old['participants'][2] = 0
            if fault == 'indirect':
                old['participants'][3] = 2
            if fault == 'unused':
                old['descriptors']['2'] = old['descriptors']['1']
            if fault == 'absent':
                del old['descriptors']['1']
            if fault == 'mixed':
                saved['participants'][2]['unexpected'] = True
            if fault == 'rank':
                saved['participants'][2]['rank'] = 1
            if fault == 'type':
                saved['participants'][2]['rank'] = 2.0
            if fault == 'missing':
                saved['participants'].pop()
            names = ['frames.json'] + [f'rank-{i}.json' for i in range(4)]
            names += ['field-spatial-0.bin'] + [f'worker-{i}-point-10.bin' for i in (1, 2, 3)]
            if fault == 'donor':
                names.remove('worker-2-point-10.bin')
            if fault == 'field_missing':
                names.remove('field-spatial-0.bin')
            for name in names:
                (root / name).touch()
            header = dict(schema='salmonpy.native-direct/4', ranks=4, signature=old,
                          compatibility=saved, files=dict.fromkeys(names, 'a' * 64))
            if indexed:
                header.pop('files')
                def write(rank):
                    owned = [f'rank-{rank}.json']
                    owned += [f'worker-{rank}-point-10.bin'] if rank else ['field-spatial-0.bin', 'frames.json']
                    cp._write_rank_blocks(domain.endpoint(rank), root, [name for name in owned if name in names], lambda: dict(header))
                list(pool.map(write, range(4)))
            else:
                (root / 'complete.json').write_text(json.dumps(header), encoding='utf-8')
            if compact:
                def build(rank, model='model'):
                    return signature(domain.endpoint(rank), live, model=model, local_repartition=True)
                signatures = list(pool.map(build, range(4)))
                self.assertEqual(len({row.token for row in signatures}), 1)
                self.assertTrue(all(row.plan is None for row in signatures[1:]))
                self.assertEqual([row.ordinal for row in signatures], [0, 2, 1, 0])
                if fault == 'stale':
                    stale = list(pool.map(lambda rank: build(rank, 'other' if rank == 1 else 'model'), range(4)))
            for counter in counters:
                counter.reset_mock()
            results = list(pool.map(verify, range(4)))
            if repartition and fault in (None, 'donor'):
                self.assertEqual([dest for dest, tag in transfers if tag == 27120], [3])
            if indexed:
                self.assertEqual([item for item in transfers if item[1] not in (27127, 27128)], [(3, 27120)])
                if not fault:
                    self.assertCountEqual([name for _, name in checked], names)
                    for rank, owner in enumerate((0, 3, 2, 1)):
                        self.assertIn((rank, f'rank-{owner}.json'), checked)
            return results

    def test_invalid_partition_or_descriptor_rejected_by_every_reader(self):
        for reason, faults in (
            ('partition communicator', ('duplicate', 'overlap', 'omitted', 'outside')),
            ('invalid checkpoint group', ('negative', 'boolean')),
            ('another group or is indirect', ('foreign', 'indirect')),
            ('descriptor inventory', ('unused', 'absent')),
        ):
            for fault in faults:
                with self.subTest(fault=fault):
                    errors = self.simulate(True, fault, compact=True)
                    self.assertEqual(len(errors), 4)
                    self.assertEqual(len(set(errors)), 1)
                    self.assertIn(reason, errors[0])

    def test_streaming_donors_drain_after_late_failure(self):
        from types import SimpleNamespace as NS
        groups = [NS(name=str(i), ranks=ranks, role='material' if i else 'field',
                     point_ids=(i,) if i else ())
                  for i, ranks in enumerate(((1, 0), (2,), (3, 4), (5,)))]
        plan = NS(groups=groups)
        meta = {'signature': {'groups': [vars(g) for g in groups]}}
        for fault in (None, 'row', 'coverage'):
            domain = Domain(6)
            solvers = [Domain(len(g.ranks)) for g in groups]
            events = []
            def lookup(rank):
                events.append(('read', rank))
                if fault == 'row' and rank == 4:
                    raise OSError('late row failure')
                return dict(rank=rank, group=next(g.name for g in groups if rank in g.ranks))
            def contains(name):
                if fault == 'coverage' and name == 'worker-3-point-2.bin':
                    raise OSError('late coverage failure')
                return True
            def worker(rank):
                comm = domain.endpoint(rank)
                group = next(g for g in groups if rank in g.ranks)
                index = int(group.name)
                ctx = NS(plan=plan, group=group, group_id=index,
                         solver_comm=solvers[index].endpoint(group.ranks.index(rank)))
                def send(packet, dest, tag):
                    events.append(('send', dest))
                    comm.send(packet, dest, tag)
                reports = None
                if rank == 0:
                    reports = cp._group_donors(ctx, meta, (lookup, None), NS(contains=contains))
                error = None
                try:
                    row, coverage = cp._receive_group_donor(
                        comm, NS(send=send, recv=comm.recv), ctx, meta, reports)
                except ValueError as exc:
                    error = str(exc)
                try:
                    cp._agree_checkpoint(comm, comm, error)
                except ValueError as exc:
                    return str(exc)
                return row['rank'], ('worker', str(index)) in coverage
            with ThreadPoolExecutor(6) as pool:
                results = list(pool.map(worker, range(6)))
            self.assertEqual(events[:4], [('read', 1), ('send', 1), ('read', 2), ('send', 2)])
            self.assertEqual([dest for event, dest in events if event == 'send'], [1, 2, 3, 5])
            if fault:
                self.assertNotIn(('read', 5), events)
                self.assertEqual(len(set(results)), 1)
                self.assertIn('late ' + fault + ' failure', results[0])
            else:
                self.assertEqual(results, [(1, False), (1, False)] + [(r, True) for r in range(2, 6)])

    def test_group_donors_resize_without_world_map(self):
        from types import SimpleNamespace as NS
        from test_compact_checkpoint_metadata import fixture

        def signature(size):
            return dict(steps=8, timing={'dt': 1}, participants=[0] + [1] * (size - 1),
                        groups=[dict(name='field', ranks=[0], role='field', point_ids=[]),
                                dict(name='matter', ranks=list(range(size - 1, 0, -1)),
                                     role='material', point_ids=[10])],
                        descriptors={'0': dict(field={'decomposition': [1]}, states={}),
                                     '1': dict(field=None, states={'10': {'backend': {
                                         'electronic_repartition': 'orbital-k-space/2',
                                         'decomposition': [size - 1, 1, 1, 1, 1]}}})})

        for before, size, expected in [(3, 6, [0, 2, 1, 2, 1, 2]), (6, 3, [0, 4, 5])]:
            plan = fixture(size, reverse=True)
            saved, current = signature(before), signature(size)
            rows = [dict(rank=i, group='matter' if i else 'field') for i in range(before)]
            meta = dict(signature=saved, ranks=before, compatibility={'participants': rows})
            with patch.object(cp, '_repartition_map', side_effect=AssertionError):
                donors = cp._partition_compatibility(meta, size, True, current, plan=plan)
                self.assertIsNone(donors[1])
                reports = cp._group_donors(NS(plan=plan), meta, donors, NS(contains=lambda name: True))
            world, solvers = Domain(size), [Domain(1), Domain(size - 1)]
            def receive(rank):
                comm = world.endpoint(rank)
                index = int(rank != 0)
                group = plan.groups[index]
                context = NS(plan=plan, group_id=index, group=group,
                             solver_comm=solvers[index].endpoint(group.ranks.index(rank)))
                row, _ = cp._receive_group_donor(comm, comm, context, meta, reports if rank == 0 else None)
                return row['rank']
            with ThreadPoolExecutor(size) as pool:
                self.assertEqual(list(pool.map(receive, range(size))), expected)
            with self.assertRaisesRegex(ValueError, 'mapping differs'):
                cp._partition_compatibility(dict(meta, compatibility={'participants': rows}),
                                            size, True, current, plan=fixture(size))

    def test_indexed_group_coverage_reuses_verified_shards(self):
        original = cp.load_ranges
        blocks = []
        def load(source, ranges, stamp):
            blocks.extend(row[0] for row in ranges)
            return original(source, ranges, stamp)
        with patch.object(cp.FileIndex, 'contains', side_effect=AssertionError('central lookup')), \
                patch.object(cp, 'load_ranges', side_effect=load):
            rows = self.simulate(True, indexed=True, compact=True)
        self.assertEqual([list(row) for row in rows], [[0], [3], [2], [1]])
        self.assertCountEqual(blocks, range(4))

    def test_group_shard_resize_and_empty_assignments(self):
        from types import SimpleNamespace as NS
        for old_size, size in ((2, 5), (7, 3)):
            owners = list(reversed(range(old_size)))
            group = dict(name='matter', role='material', ranks=owners, point_ids=[10])
            metadata = dict(ranks=old_size, signature={'groups': [group]})
            domain = Domain(size)
            def ranges(*args, assigned):
                return [(owner,) for owner in assigned]
            def load(source, rows, stamp):
                return [(f'electronic-{owner}-point-10.bin', '') for owner, in rows]
            def worker(rank):
                ctx = NS(group_id=0, group=NS(**group), solver_comm=domain.endpoint(rank))
                return cp._group_shard(root, (0, None), metadata, ctx)
            with TemporaryDirectory() as directory, ThreadPoolExecutor(size) as pool, \
                    patch.object(cp, 'local_ranges', side_effect=ranges), \
                    patch.object(cp, 'load_ranges', side_effect=load):
                root = Path(directory)
                (root / 'complete.json').touch()
                results = list(pool.map(worker, range(size)))
            self.assertEqual(results[0][1], (None, frozenset({('electronic', '10')})))
            for rank, (shard, _) in enumerate(results):
                self.assertEqual([name for name, _ in shard],
                                 [f'electronic-{owner}-point-10.bin' for owner in owners[rank::size]])

    def test_indexed_group_coverage_collective_failure(self):
        for fault in ('donor', 'field_missing'):
            results = self.simulate(True, fault, indexed=True, compact=True)
            self.assertEqual(len(set(results)), 1)
            self.assertIn('missing donor', results[0])
        original = cp.local_ranges
        def wrong_owner(*args, **kwargs):
            ranges = original(*args, **kwargs)
            if ranges[0][0] == 2:
                ranges[0] = (1, *ranges[0][1:])
            return ranges
        with patch.object(cp, 'local_ranges', side_effect=wrong_owner):
            results = self.simulate(True, 'wrong_owner', indexed=True, compact=True)
        self.assertEqual(len(set(results)), 1)
        self.assertIn('range assignment differs', results[0])

    def test_indexed_repartition_sends_only_to_remote_leader(self):
        for source, participants in zip([0, 3, 2, 1], self.simulate(True, indexed=True)):
            self.assertEqual(list(participants), [source])

    def test_local_signature_skips_plan_search_and_full_rehash(self):
        from salmonpy import checkpointing
        original = checkpointing._metadata_digest
        def digest(value):
            if isinstance(value, dict) and 'descriptors' in value:
                raise AssertionError('full signature rehashed')
            return original(value)
        with patch.object(cp, '_repartition_map', side_effect=AssertionError), \
                patch.object(cp, '_source_in_groups', side_effect=AssertionError), \
                patch.object(checkpointing, '_metadata_digest', side_effect=digest):
            results = self.simulate(True, indexed=True, compact=True)
        self.assertEqual([list(row) for row in results], [[0], [3], [2], [1]])

    def test_local_signature_rejects_swapped_rank_and_stale_remote_descriptor(self):
        for fault, reason in [('swap', 'another rank'), ('stale', 'differs from rank zero')]:
            for error in self.simulate(True, fault, indexed=True, compact=True):
                self.assertIn('rank=2:', error)
                self.assertIn(reason, error)

    def test_only_distributor_normalizes_and_checks_groups(self):
        from salmonpy import checkpointing
        with patch.object(cp, '_repartition_groups', wraps=cp._repartition_groups) as normalize, \
                patch.object(checkpointing, '_groups', wraps=checkpointing._groups) as groups:
            # Count only the admission phase, excluding fixture generation.
            results = self.simulate(True, indexed=True, counters=(normalize, groups))
            self.assertEqual([list(row) for row in results], [[0], [3], [2], [1]])
            self.assertEqual(normalize.call_count, 1)
            self.assertEqual(groups.call_count, 2)

    def test_one_live_outlier_rejects_every_rank_after_distribution(self):
        for fault in ('signature', 'groups'):
            results = self.simulate(True, fault, indexed=True)
            for error in results:
                self.assertIn('rank=2: checkpoint repartition signature differs', error)

    def test_mixed_donors_rejected_by_verification_vote(self):
        for error in self.simulate(True, 'mixed'):
            self.assertIn('declarations differ', error)

    def test_digest_and_collective_rejection(self):
        values = self.simulate()
        self.assertIsInstance(values[0], bytes)
        self.assertEqual(len(values[0]), 32)
        self.assertEqual(len(set(values)), 1)
        for fault in ('rank', 'missing', 'type', 'outlier'):
            for error in self.simulate(fault=fault):
                self.assertIn('compatibility', error)

    def test_incomplete_donor_family(self):
        for result in self.simulate(True, 'donor'):
            self.assertIsInstance(result, dict)

    def test_reordered_donors_and_invalid_records(self):
        for source, participants in zip([0, 3, 2, 1], self.simulate(True)):
            self.assertEqual(list(participants), [source])
            self.assertEqual(participants[source]['rank'], source)
        for fault in ('rank', 'missing', 'type'):
            for error in self.simulate(True, fault):
                self.assertIn('participant', error)


class StreamingManifest(unittest.TestCase):
    def test_utf8_chunks_and_canonical_record(self):
        from contextlib import ExitStack
        import hashlib
        import json
        from salmonpy.checkpointing import _compatibility_digest, _metadata_digest

        participants = [dict(rank=i, group='試験', states={'10': {'format': 'a,b}"'}}) for i in range(900)]
        saved = dict(participants=participants, groups=[{'ranks': list(range(900))}])
        files = {f'試験-{i}': 'a'*64 for i in reversed(range(1100))}
        header = dict(schema='salmonpy.native-direct/4', files=files, compatibility=saved, step=47)
        raw = json.dumps(header, ensure_ascii=False, indent=2).encode()
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            (root / 'complete.json').write_bytes(raw)
            index = cp.FileIndex(stack)
            with patch.object(Path, 'read_bytes', side_effect=AssertionError('full read')):
                meta, token = cp.read_index(root, index, False)
            self.assertEqual(token, hashlib.sha256(raw).hexdigest())
            self.assertNotIn('files', meta)
            self.assertEqual(list(index.items()), sorted(files.items()))
            rows = meta['compatibility']['participants']
            self.assertEqual(list.__len__(rows), 0)
            self.assertEqual(rows[899], participants[899])
            self.assertEqual(_compatibility_digest(meta['compatibility']), _metadata_digest(saved))
            with patch('json.loads', side_effect=AssertionError('unexpected participant reparse')):
                cp._partition_compatibility(meta, 900, False, None)
            self.assertEqual(meta['compatibility'].value, _metadata_digest(saved))

    def test_bad_inventory_syntax(self):
        from contextlib import ExitStack
        prefix = '{"schema":"salmonpy.native-direct/4","files":'
        pair = '"name":"' + 'a'*64 + '"'
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for suffix in ('{' + pair + ',' + pair + '}}', '{' + pair + ',}}',
                           '{' + pair + '}} junk', '{' + pair, '{' + pair + '},"files":{}}'):
                with self.subTest(suffix=suffix), ExitStack() as stack:
                    (root / 'complete.json').write_text(prefix + suffix, encoding='utf-8')
                    with self.assertRaises(ValueError):
                        cp.read_index(root, cp.FileIndex(stack), False)


class ReadAgreement(unittest.TestCase):
    def simulate(self, fault=None):
        from types import SimpleNamespace as NS
        domain = Domain(13)
        names = ['frames.json'] + [f'rank-{i}.json' for i in range(12)]
        directory = cp.inventory_summary(names)
        edges = []
        def worker(rank):
            endpoint = domain.endpoint(rank)
            def send(value, dest, tag):
                edges.append((rank, dest))
                if fault == 'range' and rank == 8:
                    value = (rank, 4, *value[2:])
                endpoint.send(value, dest, tag)
            def gather_counts(local, counts, root):
                values = endpoint.gather(local, root)
                if rank == root:
                    counts[:] = values
            comm = NS(rank=rank, size=13, bcast=endpoint.bcast, Gather=gather_counts,
                      send=send, recv=endpoint.recv)
            outlier = rank == 11
            summary = cp.inventory_summary(['replacement' if outlier and fault == 'name' else names[rank]])
            try:
                cp._agree_checkpoint(comm, comm, 'invalid payload' if fault == 'error' and rank == 1 else None,
                                     'other' if fault == 'manifest' and outlier else 'manifest',
                                     policy=(fault == 'policy' and outlier,),
                                     identity='unexpected' if fault == 'identity' and outlier else 'fixed',
                                     summary=summary, expected=directory)
            except ValueError as exc:
                return str(exc)
            row = dict(rank=rank, files_checked=1, bytes_checked=2**40 + rank)
            return cp._validation_reports(comm, row, cp._report_buffers(comm, row))
        with ThreadPoolExecutor(13) as pool:
            results = list(pool.map(worker, range(13)))
        self.assertEqual(len(edges), 12)
        self.assertCountEqual([source for source, dest in edges if dest == 0], [1, 2, 4, 8])
        return results

    def test_only_writer_gets_full_report(self):
        import json
        reports = self.simulate()
        self.assertNotEqual(reports[0], [])
        self.assertEqual(reports[0], list(reports[0]))
        self.assertEqual(reports[0].counts.nbytes, 13 * 16)
        self.assertEqual(json.loads(json.dumps(reports[0], indent=2)),
                         [dict(rank=i, files_checked=1, bytes_checked=2**40+i) for i in range(13)])
        self.assertEqual([item['rank'] for item in reports[0]], list(range(13)))
        for rank in range(1, 13):
            self.assertEqual(reports[rank], [reports[0][rank]])

    def test_outliers_and_early_rejection_drain_tree(self):
        for fault, reason in [('range', 'vote range'), ('manifest', 'manifests differ'),
                              ('identity', 'identity'), ('policy', 'policies differ'),
                              ('name', 'inventory mismatch'), ('error', 'rank=1: invalid payload')]:
            with self.subTest(fault=fault):
                errors = self.simulate(fault)
                self.assertEqual(len(set(errors)), 1)
                self.assertIn(reason, errors[0])
