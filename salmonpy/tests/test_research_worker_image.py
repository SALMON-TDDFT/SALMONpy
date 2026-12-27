import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from salmonpy import research_worker_image as worker
from salmonpy.errors import InputError


class WorkerImageTests(unittest.TestCase):
    def setUp(self):
        self.identity = {'pid': 123, 'parent_pid': os.getpid(), 'uid': 501,
                         'start_sec': 100, 'start_usec': 0}
        # No launch: initialize only the two Popen attributes the observer reads.
        self.child = worker.subprocess.Popen.__new__(worker.subprocess.Popen)
        self.child.pid = self.identity['pid']
        self.child.returncode = None

    def observe(self):
        with patch.object(worker.sys, 'platform', 'darwin'):
            return worker.observe_owned_worker_image(self.child, '/bin/sleep', '1' * 64)

    @unittest.skipUnless(os.name == 'posix', 'POSIX worker image or no-follow runtime observation')
    def test_worker_completion_requires_the_observed_process_and_never_reaps(self):
        with patch.object(worker, '_process_identity', return_value=self.identity), \
                patch.object(worker, '_process_image_path', return_value='/bin/sleep'), \
                patch.object(worker, 'inspect_runtime_file', return_value={'status': 'match'}):
            observed = self.observe()
        self.assertEqual(observed['status'], 'observed')
        with patch.object(worker.subprocess.Popen, 'poll', side_effect=AssertionError), \
                patch.object(worker.subprocess.Popen, 'wait', side_effect=AssertionError):
            for code, status, reason in (
                (None, 'unverified', 'worker_exit_status_unavailable'),
                (0, 'exited_zero', None),
                (7, 'exited_nonzero', 'worker_nonzero_exit_status'),
                (-15, 'signaled', 'worker_terminated_by_signal'),
            ):
                with self.subTest(code=code):
                    self.child.returncode = code
                    completed = worker.record_owned_worker_completion(self.child, observed)
                    expected = {'status': status, 'reason': reason}
                    if code is not None:
                        expected['returncode'] = code
                    self.assertEqual(worker._saved_worker_completion(completed, self.identity), expected)
        self.assertNotIn('completion', observed)
        reused_pid = {**self.identity, 'start_sec': self.identity['start_sec'] + 1}
        with self.assertRaises(InputError):
            worker.record_owned_worker_completion(self.child, {**observed, 'process_identity': reused_pid})
        self.assertEqual(worker._saved_worker_completion(completed, reused_pid)['reason'],
                         'worker_completion_process_identity_differs')

    def test_saved_parent_observer_checks_pid_and_birth_order(self):
        child = self.identity
        parent = {
            **child, 'pid': child['parent_pid'], 'parent_pid': 1,
            'start_sec': child['start_sec'] - 1,
        }
        for identity, status, reason in (
            (parent, 'recorded_match', None),
            ({**parent, 'pid': parent['pid'] + 1}, 'mismatch', 'worker_parent_observer_pid_differs'),
            ({**parent, 'start_sec': child['start_sec']}, 'mismatch',
             'worker_parent_observer_start_not_before_child'),
        ):
            with self.subTest(reason=reason):
                record = {'parent_observer': {'status': 'observed', 'identity': identity}}
                result = worker._saved_parent_observer(record, child)
                self.assertEqual(result['status'], status)
                self.assertEqual(result['reason'], reason)
        self.assertEqual(worker._saved_parent_observer({}, child)['reason'],
                         'worker_parent_observer_missing')

    @unittest.skipUnless(os.name == 'posix', 'POSIX worker image or no-follow runtime observation')
    def test_worker_manifest_matches_executable_and_is_rechecked_after_observation(self):
        from salmonpy import runtime
        from salmonpy.research_loader_probe import _local_subject

        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp).resolve()
            executable = directory / 'worker'
            executable.write_bytes(b'inert worker')
            digest = hashlib.sha256(executable.read_bytes()).hexdigest()
            manifest = directory / 'runtime.json'
            subject = _local_subject('worker-1', 'worker')
            registration = {key: subject[key] for key in ('role', 'host', 'rank')}
            metadata = {
                'schema': 'salmonpy.runtime/1', 'interface': runtime.INTERFACE,
                'platform': runtime.host_platform(), 'features': [],
                'executable': executable.name, 'files': {executable.name: digest},
                'required_loader_subjects': {'worker-1': registration},
            }
            raw = json.dumps(metadata).encode('utf-8')
            manifest.write_bytes(raw)
            manifest_digest = hashlib.sha256(raw).hexdigest()

            def inspect(expected_manifest_digest):
                return worker.observe_owned_worker_image(
                    self.child, executable, digest,
                    runtime_directory=directory, runtime_manifest_sha256=expected_manifest_digest,
                    loader_subject_id='worker-1',
                )

            def swap_with_same_bytes():
                replacement = manifest.with_suffix('.new')
                replacement.write_bytes(raw)
                replacement.replace(manifest)
                return str(executable)

            with (
                patch.object(worker.sys, 'platform', 'darwin'),
                patch.object(worker, '_process_identity', return_value=self.identity),
                patch.object(worker, '_process_image_path', return_value=str(executable)) as os_path,
            ):
                matched = inspect(manifest_digest)
                self.assertEqual(matched['runtime_manifest_sha256'], manifest_digest)
                self.assertEqual(matched['loader_subject'], subject)
                self.assertEqual(matched['manifest_capture']['status'], 'match_before_and_after')
                metadata['files'][executable.name] = '0' * 64
                wrong = json.dumps(metadata).encode('utf-8')
                manifest.write_bytes(wrong)
                mismatch = inspect(hashlib.sha256(wrong).hexdigest())
                self.assertEqual(mismatch['reason'], 'runtime_manifest_executable_differs')
                self.assertEqual(mismatch['manifest_capture']['stage'], 'before')
                self.assertIsNone(mismatch['file_check'])
                manifest.write_bytes(raw)
                os_path.reset_mock()

                def path_during_recheck(_pid):
                    return swap_with_same_bytes() if os_path.call_count == 2 else str(executable)

                os_path.side_effect = path_during_recheck
                changed = inspect(manifest_digest)
                self.assertEqual(changed['reason'], 'runtime_manifest_file_identity_changed')
                self.assertNotIn('runtime_manifest_sha256', changed)

    @unittest.skipUnless(os.name == 'posix', 'POSIX worker image or no-follow runtime observation')
    def test_owned_path_and_disk_status_do_not_grant_permission(self):
        with (
            patch.object(worker, '_process_identity', return_value=self.identity),
            patch.object(worker, '_process_image_path', return_value='/bin/sleep'),
            patch.object(worker, 'inspect_runtime_file', return_value={'status': 'match'}) as read,
        ):
            result = self.observe()
        read.assert_called_once_with('/bin/sleep', '1' * 64, max_bytes=2**31)
        self.assertEqual(result['status'], 'observed')
        self.assertEqual(result['file_check']['status'], 'match')
        self.assertFalse(result['execution_authorized'])

    @unittest.skipUnless(os.name == 'posix', 'POSIX worker image or no-follow runtime observation')
    def test_wrong_image_never_reads_either_disk_file(self):
        with (
            patch.object(worker, '_process_identity', return_value=self.identity),
            patch.object(worker, '_process_image_path', return_value='/bin/other'),
            patch.object(worker, 'inspect_runtime_file', side_effect=AssertionError('read')),
        ):
            result = self.observe()
        self.assertEqual(result['status'], 'different_executable')
        self.assertIsNone(result['file_check'])

    @unittest.skipUnless(os.name == 'posix', 'POSIX worker image or no-follow runtime observation')
    def test_final_identity_reuse_discards_observation_status(self):
        later = {**self.identity, 'start_sec': self.identity['start_sec'] + 1}
        with (
            patch.object(worker, '_process_identity', side_effect=[self.identity, later]),
            patch.object(worker, '_process_image_path', return_value='/bin/sleep'),
            patch.object(worker, 'inspect_runtime_file', return_value={'status': 'match'}),
        ):
            result = self.observe()
        self.assertEqual(result['reason'], 'process_identity_or_lifetime_changed')
        self.assertEqual(result['status'], 'changed')
        self.assertIsNone(result['process_identity'])

    @unittest.skipUnless(os.name == 'posix', 'POSIX worker image or no-follow runtime observation')
    def test_child_exit_before_final_path_is_unavailable(self):
        with (
            patch.object(worker, '_process_identity', return_value=self.identity),
            patch.object(worker, '_process_image_path',
                         side_effect=['/bin/sleep', InputError('OS path unavailable')]),
            patch.object(worker, 'inspect_runtime_file', return_value={'status': 'match'}),
        ):
            result = self.observe()
        self.assertEqual((result['status'], result['stage']), ('unavailable', 'final_path'))

    def test_matching_path_alone_does_not_prove_same_mapped_file(self):
        row = {'path': '/bin/sleep', 'identity': (5, 11), 'file_offset': 0,
               'address': 4096, 'size': 4096, 'protection': 5}
        stop = {'status': 'kernel_region_query_failed', 'error_name': 'EINVAL'}
        before = ([row], stop)
        result = worker._summarize_mapped_files(
            before, before, '/bin/sleep', {'observed_file_identity': {'device': 5, 'inode': 12}})
        self.assertEqual(result['main_file_correspondence'], 'different_backing_file')
        self.assertFalse(result['complete_dynamic_image_inventory'])

    def test_region_change_does_not_publish_map_correspondence(self):
        row = {'path': '/bin/sleep', 'identity': (5, 11), 'file_offset': 0,
               'address': 4096, 'size': 4096, 'protection': 5}
        stop = {'status': 'kernel_region_query_failed', 'error_name': 'EINVAL'}
        result = worker._summarize_mapped_files(
            ([row], stop), ([{**row, 'protection': 7}], stop), '/bin/sleep',
            {'observed_file_identity': {'device': 5, 'inode': 11}})
        self.assertEqual(result['reason'], 'process_region_snapshots_differ')
        self.assertEqual(result['files'], [])

    def test_vm_walk_refuses_nonadvancing_range(self):
        from types import SimpleNamespace
        region = SimpleNamespace(address=0, size=0)
        with patch.object(worker, '_query_region', return_value=(SimpleNamespace(region=region), None)):
            regions, reason = worker._walk_mapped_regions(None, 123, limit=2)
        self.assertEqual(regions, [])
        self.assertEqual(reason['status'], 'invalid_or_nonadvancing_vm_range')

    def test_stable_main_can_be_compared_when_unlabelled_regions_change(self):
        main = {'path': '/bin/sleep', 'identity': (5, 11), 'file_offset': 0,
                'address': 4096, 'size': 4096, 'protection': 5}
        unnamed = {'path': None, 'identity': None, 'file_offset': None,
                   'address': 8192, 'size': 4096, 'protection': 1}
        stop = {'status': 'kernel_region_query_failed', 'error_name': 'EINVAL'}
        result = worker._summarize_mapped_files(
            ([main, unnamed], stop), ([main, {**unnamed, 'size': 8192}], stop),
            '/bin/sleep', {'observed_file_identity': {'device': 5, 'inode': 11}})
        self.assertEqual(result['status'], 'observed_stable_file_regions')
        self.assertEqual(result['main_file_correspondence'], 'same_backing_file')
        self.assertFalse(result['complete_dynamic_image_inventory'])
        self.assertEqual([entry['path'] for entry in result['files']], ['/bin/sleep'])


class WorkerStateObservationTests(unittest.TestCase):
    def test_tddft_passes_existing_process_and_fixed_executable_metadata(self):
        from types import SimpleNamespace
        from salmonpy.tddft import TDDFTState

        state = object.__new__(TDDFTState)
        state._closed = False
        state._proc = object()
        state._executable = SimpleNamespace(path='/bin/sleep', sha256='a' * 64)
        original = state._proc
        self.addCleanup(setattr, state, '_proc', None)
        with (
            patch.object(TDDFTState, '_spawn', side_effect=AssertionError('spawn')),
            patch.object(worker, 'observe_owned_worker_image', return_value={'status': 'observed'}) as observe,
        ):
            result = state.inspect_worker_image(
                max_bytes=4096, runtime_directory='/bundle', runtime_manifest_sha256='c' * 64,
            )
        observe.assert_called_once_with(original, '/bin/sleep', 'a' * 64,
                                        max_bytes=4096, observe_mappings=True,
                                        runtime_directory='/bundle', runtime_manifest_sha256='c' * 64, loader_subject_id=None)
        self.assertEqual(result['status'], 'observed')

    def test_tddft_discards_observation_when_state_replaces_child(self):
        from types import SimpleNamespace
        from salmonpy.tddft import TDDFTState

        state = object.__new__(TDDFTState)
        state._closed = False
        state._proc = object()
        state._executable = SimpleNamespace(path='/bin/sleep', sha256='a' * 64)
        self.addCleanup(setattr, state, '_proc', None)
        def swap(*args, **kwargs):
            state._proc = object()
            return {'status': 'observed'}
        with patch.object(worker, 'observe_owned_worker_image', side_effect=swap):
            result = state.inspect_worker_image()
        self.assertEqual(result['reason'], 'tddft_worker_changed_during_observation')
        self.assertFalse(result['execution_authorized'])

    def test_hse_observes_while_holding_state_lock_and_releases_it(self):
        import threading
        from salmonpy.fast_hse import _State

        state = object.__new__(_State)
        state._lock = threading.Lock()
        state.closed = state._failed = False
        state._process = process = object()
        state._worker_path = '/bin/sleep'
        state._worker_sha256 = 'b' * 64
        def observe(child, path, digest, **kwargs):
            self.assertTrue(state._lock.locked())
            self.assertEqual((child, path, digest), (process, '/bin/sleep', 'b' * 64))
            self.assertEqual((kwargs['runtime_directory'], kwargs['runtime_manifest_sha256']), ('/bundle', 'c' * 64))
            self.assertEqual(kwargs['loader_subject_id'], 'worker')
            return {'status': 'observed'}
        with (
            patch.object(_State, '_request', side_effect=AssertionError('worker protocol')),
            patch.object(worker, 'observe_owned_worker_image', side_effect=observe),
        ):
            result = state.inspect_worker_image(
                runtime_directory='/bundle', runtime_manifest_sha256='c' * 64, loader_subject_id='worker',
            )
        self.assertEqual(result['status'], 'observed')
        self.assertFalse(state._lock.locked())

    def test_closed_tddft_and_failed_hse_do_not_read_worker(self):
        import threading
        from salmonpy.errors import RuntimeFailure
        from salmonpy.fast_hse import _State
        from salmonpy.tddft import TDDFTState

        td = object.__new__(TDDFTState)
        td._proc = None
        td._closed = True
        td._executable = None
        hse = object.__new__(_State)
        hse._lock = threading.Lock()
        hse.closed = False
        hse._failed = True
        with patch.object(worker, 'observe_owned_worker_image', side_effect=AssertionError('inspect')):
            for state in (td, hse):
                with self.assertRaisesRegex(RuntimeFailure, 'worker is not available'):
                    state.inspect_worker_image()
        self.assertFalse(hse._lock.locked())
