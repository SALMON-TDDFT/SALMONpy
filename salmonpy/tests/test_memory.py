import unittest
import warnings
from unittest.mock import patch
from salmonpy.memory import MemoryEstimate, MemoryBudgetWarning, memory_advice, process_memory


if __package__:
    from .test_direct_response import Domain
else:
    from test_direct_response import Domain


class MemoryAdviceTests(unittest.TestCase):
    def test_estimate_relay_volume(self):
        from types import SimpleNamespace
        from salmonpy._memory_advice import _estimate_blocks, _BLOCK

        # Children always have larger ranks. Replay sends in reverse rank
        # order, checking each matching receive and the actual packet sizes.
        def replay(size):
            mail, sizes, destinations = {}, [], []
            for rank in reversed(range(size)):
                def send(block, dest, tag):
                    self.assertLess(dest, rank)
                    self.assertLessEqual(len(block), _BLOCK)
                    mail[rank, dest, tag] = block
                    sizes.append(len(block))
                    destinations.append(dest)

                def receive(source, tag):
                    return mail.pop((source, rank, tag))

                world = SimpleNamespace(rank=rank, size=size, ssend=send, recv=receive)
                row = (None, MemoryEstimate(rank), None, 'test', True)
                rows = [r[1].live_bytes for r in _estimate_blocks(world, row)]
                self.assertEqual(rows, [] if rank else list(range(size)))
            self.assertFalse(mail)
            self.assertEqual(len(sizes), size-1)
            return sum(sizes), destinations.count(0)

        self.assertEqual(replay(2048), (5120 + 1984 + 1024, 11))
        for tail in (1, 31, 32, 33, 1023):
            with self.subTest(tail=tail):
                volume, receives = replay(2048 + tail)
                self.assertLessEqual(volume, 8128 + 3*tail)
                self.assertEqual(receives, 12)

    def test_estimate_wire_metadata(self):
        import pickle
        from types import SimpleNamespace
        from salmonpy._memory_advice import _estimate_blocks, _BLOCK

        size = 2 * _BLOCK
        mail = {}
        expected = []
        for rank in range(size):
            estimate = MemoryEstimate(None if rank%7 else 2**70, rank, rank%3,
                                      '観測値 ' + str(rank%2), ('不足', str(rank%3)))
            row = (None, estimate, rank%2, 'plan'+str(rank%2), bool(rank%2))
            expected.append(row if rank != 1500 else ('bad input', None, None, None, None))

        def send(block, dest, tag):
            packet = pickle.dumps(block, protocol=5)
            if rank == _BLOCK:
                decoded = pickle.loads(packet)
                self.assertEqual(len({id(r[3]) for r in decoded}), 7)
                self.assertLess(len(packet), len(pickle.dumps(expected[_BLOCK:], protocol=5)))
            mail[rank, dest] = packet

        def receive(source, tag):
            return pickle.loads(mail.pop((source, rank)))

        for rank in reversed(range(size)):
            comm = SimpleNamespace(rank=rank, size=size, ssend=send, recv=receive)
            self.assertEqual(list(_estimate_blocks(comm, expected[rank])),
                             [] if rank else expected)
        self.assertFalse(mail)

    def test_detail_short_write_is_advisory(self):
        import tempfile
        from pathlib import Path
        from salmonpy import _memory_advice as advice

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'report.json'
            log = advice._MemoryLog()
            storage = advice._Details(), advice._Details()
            row = advice._estimate_row(MemoryEstimate(123), None, 'test', True)
            with patch.object(storage[0].file, 'write', return_value=1):
                report = advice._aggregate_estimates([row], 0, storage=storage)
            with self.assertWarnsRegex(MemoryBudgetWarning, 'short memory detail write'):
                advice._append_report(None, report, log, path)
            self.assertFalse(path.exists())
            self.assertFalse(log.pending)
            self.assertTrue(all(detail.file.closed for detail in storage))
            self.assertIn('cannot retry', log[0]['report_write_errors'][0])
            self.assertEqual(log[0]['known_peak_bytes'], 123)

    def test_detail_integrity_and_post_publish_failure(self):
        import json
        import tempfile
        from pathlib import Path
        from salmonpy import _memory_advice as advice

        def make_report():
            storage = advice._Details(), advice._Details()
            row = advice._estimate_row(MemoryEstimate(123), None, 'test', True)
            return advice._aggregate_estimates([row], 0, storage=storage)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'report.json'
            log = advice._MemoryLog()
            first = make_report()
            with patch.object(first.ranks.file, 'close', side_effect=OSError('close failed')):
                advice._append_report(None, first, log, path)
            first.ranks.file.close()
            self.assertFalse(log.pending)
            self.assertEqual(log[0]['detail_cleanup_errors'], ['close failed'])
            before = path.read_bytes()
            second = make_report()
            second.ranks.file.seek(0)
            original = second.ranks.file.read()
            second.ranks.file.seek(0)
            second.ranks.file.write(original.replace(b'123', b'124'))
            with self.assertWarnsRegex(MemoryBudgetWarning, 'details changed'):
                advice._append_report(None, second, log, path)
            self.assertEqual(path.read_bytes(), before)
            second.ranks.file.seek(0)
            second.ranks.file.write(original)
            log.publish(path)
            self.assertEqual(len(json.loads(path.read_bytes())['reports']), 2)
            self.assertFalse(log.pending)

    def test_blocked_mixed_log(self):
        import json
        import tempfile
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        from salmonpy import _memory_advice as advice
        from salmonpy.errors import InputError

        domain = Domain(17)
        sizes = []
        def worker(rank):
            comm = domain.endpoint(rank)
            comm.gather = self.fail
            send = comm.ssend
            def checked_send(block, **kw):
                sizes.append(len(block))
                send(block, **kw)
            comm.ssend = checked_send
            log = advice._MemoryLog() if rank == 0 else []
            destination = path if rank == 0 else None
            local = MemoryEstimate(rank, basis='x'*34000, unknown=('missing',))
            with self.assertRaisesRegex(InputError, 'rank1'):
                advice._record(comm, object() if rank==1 else local,
                               None, 'invalid', log, destination)
            for label in ('first','second'):
                advice._record(comm, local, None, label, log, destination)
            return log

        with tempfile.TemporaryDirectory() as directory, patch.object(advice,'_BLOCK',8), \
                ThreadPoolExecutor(17) as pool, self.assertWarnsRegex(MemoryBudgetWarning,'disk full'):
            path = Path(directory)/'log.json'
            replace = Path.replace
            attempts = []
            def publish(temp, dest):
                attempts.append(dest)
                if len(attempts)==1:
                    raise OSError('disk full')
                return replace(temp, dest)
            with patch.object(Path,'replace',publish):
                logs = list(pool.map(worker,range(17)))
            self.assertEqual(max(sizes),8)
            self.assertEqual(len(sizes),48)
            self.assertFalse(logs[0].pending)
            self.assertTrue(all(log == logs[0] for log in logs))
            reports = json.loads(path.read_bytes())['reports']
            self.assertEqual([r['label'] for r in reports], ['first','second'])
            self.assertIn('disk full',reports[0]['report_write_errors'][0])
            for report in reports:
                self.assertEqual(report['known_peak_bytes'],136)
                self.assertEqual(report['unknown'],[f'rank{i}: missing' for i in range(17)])
                self.assertEqual([r['live_bytes'] for r in report['ranks']],list(range(17)))

    def test_streaming_mixed_peers(self):
        import tempfile
        import json
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        from types import SimpleNamespace
        from salmonpy._memory_advice import _MemoryLog, _record
        domain = Domain(4)

        def worker(rank):
            peer = domain.endpoint(rank)
            world = SimpleNamespace(rank=rank, gather=peer.gather, bcast=peer.bcast,
                                    allgather=self.fail)
            log = _MemoryLog()
            for step in range(2):
                _record(world, MemoryEstimate(rank+step), None, str(step), log, path)
            return log

        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(4) as pool:
            path = Path(directory)/'log.json'
            logs = list(pool.map(worker, range(4)))
            self.assertTrue(all(log == logs[0] and not log.pending for log in logs))
            self.assertEqual([row['known_peak_bytes'] for row in logs[0]], [6, 10])
            self.assertTrue(all('ranks' not in row for row in logs[0]))
            for step, row in enumerate(json.loads(path.read_bytes())['reports']):
                self.assertEqual([r['live_bytes'] for r in row['ranks']],
                                 [rank+step for rank in range(4)])

    def test_streaming_mixed_log(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from salmonpy._memory_advice import _MemoryLog, _record
        from salmonpy.memory import MemoryReport
        world = SimpleNamespace(rank=0, gather=lambda row, root: [row]*1024,
                                bcast=lambda value, root: value)
        log = _MemoryLog()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'memory.json'
            def save(label):
                with patch.object(MemoryReport, 'to_dict', side_effect=AssertionError):
                    return _record(world, MemoryEstimate(7, unknown=('不明',)), None,
                                   label, log, path)
            first = save('first')
            before = path.read_bytes()
            self.assertGreater(len(before), 65536)
            with patch.object(Path, 'replace', side_effect=OSError('disk full')), self.assertWarns(MemoryBudgetWarning):
                second = save('second')
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(len(log.pending), 1)
            third = save('third')
            expected = second.to_dict()
            expected['report_write_errors'] = ['OSError: disk full']
            self.assertEqual(json.loads(path.read_bytes()), {
                'schema': 'salmonpy.memory-log/1',
                'reports': [first.to_dict(), expected, third.to_dict()]})
            self.assertFalse(log.pending)
            self.assertTrue(all('ranks' not in row and 'unknown' not in row for row in log))
            changed = path.read_bytes().replace(b'first', b'other')
            path.write_bytes(changed)
            with self.assertWarnsRegex(MemoryBudgetWarning, 'changed'):
                save('fourth')
            self.assertEqual(path.read_bytes(), changed)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_mixed_report_gathers_details_only_on_writer(self):
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        from salmonpy._memory_advice import _record
        from salmonpy.errors import InputError
        domain = Domain(4)

        def worker(rank):
            peer = domain.endpoint(rank)
            world = SimpleNamespace(rank=rank, gather=peer.gather, bcast=peer.bcast,
                                    allgather=self.fail)
            records = []
            local = MemoryEstimate(rank+1, unknown=('missing',) if rank==2 else ())
            full = memory_advice(local, comm=peer, label='mixed')
            result = _record(world, local, None, 'mixed', records, None)
            with self.assertRaisesRegex(InputError, 'MemoryEstimate required'):
                _record(world, local if rank!=3 else object(), None, 'mixed', records, None)
            return full, result, records

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(worker, range(4)))
        for rank, (full, result, records) in enumerate(results):
            self.assertEqual(len(records), 1)
            if rank == 0:
                self.assertEqual(result, full)
                self.assertEqual(records[0], full.to_dict())
            else:
                self.assertIsNone(result)
                self.assertNotIn('ranks', records[0])
                self.assertNotIn('unknown', records[0])
                self.assertEqual(records[0]['unknown_count'], 1)
                self.assertEqual(records[0]['rank_count'], 4)
                self.assertEqual(records[0]['known_peak_bytes'], 10)
                self.assertIsNone(records[0]['estimated_peak_bytes'])

    def test_nonroot_receives_root_diagnostics(self):
        from types import SimpleNamespace
        from salmonpy._memory_advice import _record
        replies = iter(['warning unavailable', 'write failed'])

        def gather(row):
            self.assertIsInstance(row, tuple)
            return [row, row]

        def broadcast(error, root):
            self.assertEqual(root, 0)
            self.assertIsNone(error)
            return next(replies)

        records = []
        world = SimpleNamespace(rank=1, allgather=gather, bcast=broadcast)
        report = _record(world, MemoryEstimate(10), 100, 'test', records, 'unused')
        self.assertEqual(report.warning_error, 'warning unavailable')
        self.assertEqual(records[0]['report_write_errors'], ['write failed'])


    def test_candidate_coexistence_and_reserve_counted_without_stop(self):
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter('always')
            report=memory_advice(MemoryEstimate(100,200,30),budget_bytes=300)
        self.assertEqual(report.estimated_peak_bytes,330)
        self.assertTrue(report.exceeds_budget)
        self.assertEqual(len(messages),1)
        self.assertIs(messages[0].category,MemoryBudgetWarning)
        self.assertEqual(report.to_dict()['budget_bytes'],300)

    def test_unknown_is_not_reported_as_zero_or_safe(self):
        report=memory_advice(MemoryEstimate(None,200,30),budget_bytes=300,warn=False)
        self.assertIsNone(report.estimated_peak_bytes)
        self.assertEqual(report.known_peak_bytes,230)
        self.assertTrue(report.unknown)
        self.assertIsNone(report.exceeds_budget)

    def test_warning_filter_error_does_not_become_computation_failure(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error',MemoryBudgetWarning)
            report=memory_advice(MemoryEstimate(100,200),budget_bytes=1)
        self.assertTrue(report.exceeds_budget)
        self.assertTrue(report.warning_error)

    def test_probe_unavailable_is_reported_without_error(self):
        with patch('salmonpy.memory._peak_rss',side_effect=OSError('disabled')):
            value,basis=process_memory()
        self.assertIsNone(value)
        self.assertIn('disabled',basis)

    def test_restore_counts_native_and_snapshot_copies_without_loading(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from salmonpy._memory_advice import restore_advice,RESERVE
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name,size in [('field-0.bin',100),('electronic-0-point-1.bin',200),('rank-0.json',4),('frames.json',8)]:
                (root/name).write_bytes(b'x'*size)
            raw=SimpleNamespace(_initial=SimpleNamespace(eigen=SimpleNamespace(shape=(2,1))))
            coupled=SimpleNamespace(field=object(),response=SimpleNamespace(states={1:SimpleNamespace(native=True),2:SimpleNamespace(_raw=raw)}),
                memory_reports=[],memory_budget_bytes=4*2**30)
            world=SimpleNamespace(rank=0,allgather=lambda x:[x])
            with patch('salmonpy._memory_advice.process_memory',return_value=(1024,'test RSS')):
                with patch.object(Path,'read_bytes',side_effect=AssertionError('estimate must not load payload')):
                    report=restore_advice(world,coupled,root,{})
                    with_frames=restore_advice(world,coupled,root,{},frame_bytes=144)
        self.assertEqual(with_frames.ranks[0].candidate_bytes,report.ranks[0].candidate_bytes+4*144)
        self.assertEqual(report.ranks[0].candidate_bytes,4*300+32*12+8*(16*4+48))
        self.assertEqual(report.known_peak_bytes,1024+RESERVE+report.ranks[0].candidate_bytes)

    def test_report_write_failure_is_only_diagnostic(self):
        from types import SimpleNamespace
        from pathlib import Path
        from salmonpy._memory_advice import _record
        records=[]
        world=SimpleNamespace(rank=0,allgather=lambda x:[x])
        with patch.object(Path,'write_text',side_effect=OSError('report disk unavailable')):
            report=_record(world,MemoryEstimate(10),100,'test',records,Path('unused'))
        self.assertFalse(report.exceeds_budget)
        self.assertIn('report disk unavailable',records[0]['report_write_errors'][0])

    def test_child_worker_unknown_survives_restore_estimate(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from salmonpy._memory_advice import restore_advice
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ('worker-0-point-1.bin','rank-0.json','frames.json'):
                (root/name).write_bytes(b'x'*8)
            state=SimpleNamespace(_process=object(),checkpoint_protocol='salmonpy.direct-state/1')
            coupled=SimpleNamespace(field=None,response=SimpleNamespace(states={1:state}),memory_reports=[],memory_budget_bytes=4*2**30)
            world=SimpleNamespace(rank=0,allgather=lambda x:[x])
            with patch('salmonpy._memory_advice.process_memory',return_value=(100,'parent RSS')):
                report=restore_advice(world,coupled,root,{})
        self.assertIsNone(report.estimated_peak_bytes)
        self.assertTrue(any('child worker' in reason for reason in report.unknown))

class ResourceProjectionTests(unittest.TestCase):
    def test_measured_extrapolated_and_unknown_stay_distinct(self):
        from salmonpy.memory import project_resources
        reference = {'id':'measured','profile':{'machine':'test-host','backend':'test-model'},
                     'ranks':1,'threads':2,'elapsed_seconds':10.,'aggregate_peak_bytes':1000,
                     'source':{'record':'test-measurement'}}
        candidates = [
            {'id':'larger','profile':reference['profile'],'ranks':1,'threads':2,
             'time_scale':3.,'memory_scale':2.,'basis':'explicit test scaling'},
            {'id':'different','profile':{'machine':'other','backend':'test-model'},'ranks':1,'threads':2,
             'time_scale':3.,'memory_scale':2.,'basis':'must not extrapolate across profiles'},
            {'id':'parallel','profile':reference['profile'],'ranks':4,'threads':2,
             'time_scale':1.,'memory_scale':1.,'basis':'no implicit speedup'},
        ]
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter('always')
            report = project_resources(reference,candidates,memory_budget_bytes=1500,core_budget=4)
        self.assertEqual(report['rows'][0]['time']['kind'],'measured')
        self.assertEqual(report['rows'][1]['time']['seconds'],30.)
        self.assertEqual(report['rows'][1]['memory']['bytes'],2000.)
        self.assertTrue(report['rows'][1]['memory_exceeds_budget'])
        self.assertIsNone(report['rows'][2]['time']['seconds'])
        self.assertIsNone(report['rows'][2]['memory_exceeds_budget'])
        self.assertIsNone(report['rows'][3]['time']['seconds'])
        self.assertTrue(report['rows'][3]['cores_exceed_budget'])
        self.assertEqual(report['rows'][3]['requested_cores'],8)
        self.assertTrue(messages)
        self.assertFalse(report['hard_limit'])

    def test_unknown_memory_and_warning_failure_never_mean_safe_or_stop(self):
        from salmonpy.memory import project_resources
        reference = {'id':'anchor','profile':{'machine':'test'},'ranks':1,'threads':1,
                     'elapsed_seconds':None,'aggregate_peak_bytes':None}
        candidate = {'id':'unknown','profile':reference['profile'],'ranks':2,'threads':4}
        with warnings.catch_warnings():
            warnings.simplefilter('error',MemoryBudgetWarning)
            report = project_resources(reference,[candidate],memory_budget_bytes=4*2**30,core_budget=4)
        self.assertIsNone(report['rows'][1]['memory']['bytes'])
        self.assertIsNone(report['rows'][1]['memory_exceeds_budget'])
        self.assertIn('MemoryBudgetWarning',report['warning_error'])
        self.assertFalse(report['calculation_started'])


    def test_projection_kernel_rejects_nonfinite_every_element_and_integer_overflow(self):
        import ctypes as c
        from salmonpy.memory import project_resources
        from salmonpy._material_handles import default_kernel_api
        project_resources({'id':'anchor','profile':{},'ranks':1,'threads':1},[],warn=False)
        fn = default_kernel_api().library.sp_resource_projection
        for which in range(5):
            reference = (c.c_double*2)(10.,1000.)
            factors = (c.c_double*2)(2.,2.)
            known = (c.c_int*2)(1,1)
            budget_known = (c.c_int*2)(1,1)
            projected = (c.c_double*2)()
            exceeds = (c.c_int*2)()
            cores = c.c_int64()
            budget = 2000.
            if which < 2:
                reference[which] = float('nan')
            elif which < 4:
                factors[which-2] = float('inf')
            else:
                budget = float('nan')
            before = bytes(reference),bytes(factors)
            code = fn(reference,factors,known,1,1,budget,4,budget_known,projected,c.byref(cores),exceeds)
            self.assertNotEqual(code,0)
            self.assertEqual((bytes(reference),bytes(factors)),before)
        reference = (c.c_double*2)(10.,1000.)
        factors = (c.c_double*2)(2.,2.)
        self.assertNotEqual(fn(reference,factors,known,2**62,8,2000.,4,budget_known,
                               projected,c.byref(cores),exceeds),0)


class ResourceRecordTests(unittest.TestCase):
    def test_record_cost_scope_and_hash_without_computation(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from salmonpy.outputs import save_research_record
        from salmonpy.memory import resource_reference_from_record
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'record.json'
            save_research_record(path, material={'id': 'Si'},
                conditions={'requested': {}, 'recorded': {'threads': 4}},
                results={}, convergence={}, outcome='completed',
                cost={'elapsed_seconds': None, 'adapter_elapsed_seconds': 99,
                      'peak_rss_bytes': 123, 'elapsed_scope': 'original solver'})
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch('salmonpy._material_handles.default_kernel_api', side_effect=AssertionError('no kernel')):
                result = resource_reference_from_record(path, id='measured',
                    profile={'machine': 'test'}, ranks=None, threads=4,
                    manifest_sha256=digest)
            self.assertIsNone(result['elapsed_seconds'])
            self.assertIsNone(result['aggregate_peak_bytes'])
            self.assertIsNone(result['ranks'])
            self.assertEqual(result['source']['sha256'], digest)
            self.assertEqual(result['source']['material']['id'], 'Si')
            with self.assertRaises(ValueError):
                resource_reference_from_record(path, id='measured', profile={}, ranks=1, threads=2)
            with self.assertRaises(ValueError):
                resource_reference_from_record(path, id='measured', profile={}, ranks=1, threads=4,
                                               manifest_sha256='0' * 64)

    def test_only_explicit_original_time_and_aggregate_memory_are_used(self):
        import tempfile
        from pathlib import Path
        from salmonpy.outputs import save_research_record
        from salmonpy.memory import resource_reference_from_record
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'record.json'
            save_research_record(path, material={'id': 'custom'}, conditions={},
                results={}, convergence={}, outcome='completed',
                cost={'elapsed_seconds': 12, 'aggregate_peak_bytes': 456})
            result = resource_reference_from_record(path, id='reference', profile={}, ranks=1, threads=1)
            self.assertEqual(result['elapsed_seconds'], 12)
            self.assertEqual(result['aggregate_peak_bytes'], 456)

    def test_external_json_record_path_is_relative_to_input(self):
        import contextlib
        import io
        import json
        import tempfile
        from pathlib import Path
        from salmonpy.examples._inputs import read_example
        from salmonpy.examples.resource_projection import main
        from salmonpy.outputs import save_research_record
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record = root / 'measured.json'
            save_research_record(record, material={'id': 'Si'}, conditions={},
                results={}, convergence={}, cost={'elapsed_seconds': 3}, outcome='completed')
            document = read_example('resource_projection')
            document['parameters']['reference_record'] = record.name
            input_path = root / 'conditions.json'
            input_path.write_text(json.dumps(document), encoding='utf-8')
            output = root / 'report.json'
            with patch('sys.argv', ['resource_projection', '--input', str(input_path), str(output)]), contextlib.redirect_stdout(io.StringIO()):
                main()
            report = json.loads(output.read_text(encoding='utf-8'))
            self.assertEqual(report['rows'][0]['time']['seconds'], 3)
            self.assertEqual(report['rows'][0]['input']['source']['record'], str(record.resolve()))
            self.assertIsNone(report['rows'][0]['memory']['bytes'])
            document['parameters']['reference']['elapsed_seconds'] = 1
            input_path.write_text(json.dumps(document), encoding='utf-8')
            with patch('sys.argv', ['resource_projection', '--input', str(input_path), str(output)]), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main()
