import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from salmonpy import research_loader_probe as probe
from salmonpy.errors import InputError


class LoaderProbeTests(unittest.TestCase):
    def test_observed_and_unresolved_images_stay_distinct(self):
        result = probe._compare({
            'before': ['/python', '/transient'],
            'after': ['/python', probe._FIXTURE, '/extra', 'unresolved'],
        })
        self.assertEqual(result['status'], 'observed')
        self.assertEqual(result['additional_images'], ['/extra', 'unresolved'])
        self.assertEqual(result['unresolved_image_names'], ['unresolved'])
        self.assertEqual(result['removed'], ['/transient'])

    def test_preloaded_or_missing_fixture_is_not_a_new_observation(self):
        for images in (['/python'], ['/python', probe._FIXTURE]):
            with self.subTest(images=images):
                result = probe._compare({'before': images, 'after': images})
                self.assertEqual(result['status'], 'fixture_not_newly_observed')

    def test_empty_snapshot_is_refused(self):
        with self.assertRaises(InputError):
            probe._compare({'before': [], 'after': [probe._FIXTURE]})

    def test_pid_reuse_and_unavailable_identity_are_refused(self):
        old = {'pid': 123, 'parent_pid': os.getpid(), 'start_sec': 5}
        with patch.object(probe, '_process_identity', return_value={**old, 'start_sec': 6}):
            with self.assertRaises(InputError):
                probe._verify_identity(123, old)
        with patch.object(probe, '_process_identity', side_effect=InputError('unavailable')):
            with self.assertRaises(InputError):
                probe._verify_identity(123, old)

    def test_probe_subject_is_fixed_and_supports_dotted_hostname(self):
        with patch.object(probe.socket, 'gethostname', return_value='worker.example.local'):
            self.assertEqual(probe._inert_subject(), {
                'id': 'inert-probe', 'role': 'inert_probe',
                'host': 'worker.example.local', 'rank': None,
            })

    def test_wrong_start_subject_does_not_use_claimed_identity(self):
        with patch.object(probe, '_verify_identity') as verify:
            with self.assertRaisesRegex(InputError, 'subject disagrees'):
                probe._verify_probe_start(12, {'loader_subject': {}, 'child_identity': {}},
                                          probe._inert_subject())
        verify.assert_not_called()

    def test_hostname_change_invalidates_observation(self):
        expected = {'id': 'inert-probe', 'role': 'inert_probe', 'host': 'first.local', 'rank': None}
        frame = {'loader_subject': expected, 'before': [], 'after': [], 'shared_cache': {}}
        with patch.object(probe.socket, 'gethostname', return_value='second.local'):
            with self.assertRaisesRegex(InputError, 'subject changed'):
                probe._verify_probe_snapshots(frame, expected)

    @unittest.skipUnless(probe.sys.platform == 'darwin', 'Darwin probe only')
    def test_child_exits_before_identity_frame(self):
        process = MagicMock()
        process.__enter__.return_value = process
        process.poll.return_value = 1
        with patch.object(probe.subprocess, 'Popen', return_value=process) as launch:
            result = probe.observe_inert_child()
        launch.assert_called_once()
        self.assertEqual(result['status'], 'unavailable')
        self.assertEqual(result['stage'], 'initial_identity')
        self.assertFalse(result['execution_authorized'])
        process.kill.assert_not_called()


class CurrentPythonObservationTests(unittest.TestCase):
    def pinned_manifest(self, *, host=None):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        directory = Path(temp.name).resolve()
        subject = probe._local_subject('python-host', 'python_host')
        if host is not None:
            subject['host'] = host
        identifier = subject.pop('id')
        manifest = {'required_loader_subjects': {identifier: subject}}
        raw = json.dumps(manifest).encode('utf-8')
        path = directory / 'runtime.json'
        path.write_bytes(raw)
        return path, hashlib.sha256(raw).hexdigest()

    @unittest.skipUnless(os.name == 'posix', 'POSIX no-follow adapter for runtime and backing files')
    def test_pinned_manifest_is_recorded_only_after_successful_observation(self):
        path, digest = self.pinned_manifest()
        images = [{'name': '/python', 'address': 4096, 'slide': 0, 'shared_cache_member': False}]
        observed = self.sample(images, lambda: probe.observe_current_python(
            runtime_directory=path.parent, runtime_manifest_sha256=digest))
        self.assertEqual(observed['runtime_manifest_sha256'], digest)
        self.assertEqual(observed['manifest_capture']['status'], 'match_before_and_after')
        self.assertFalse(observed['execution_authorized'])

    @unittest.skipUnless(os.name == 'posix', 'POSIX no-follow adapter for runtime and backing files')
    def test_different_manifest_or_subject_prevents_sampling(self):
        path, digest = self.pinned_manifest(host='other.invalid')
        # Synthetic Darwin identity: the refusal must not depend on the host's libproc.
        identity = {
            'pid': os.getpid(),
            'parent_pid': os.getppid(),
            'uid': 501,
            'start_sec': 123,
            'start_usec': 0,
        }
        for supplied, reason in (
            ('0' * 64, 'runtime_manifest_mismatch'),
            (digest, 'runtime_manifest_subject_differs'),
        ):
            with (
                self.subTest(reason=reason),
                patch.object(probe.sys, 'platform', 'darwin'),
                patch.object(probe, '_process_identity', return_value=identity),
                patch.object(probe, '_images', side_effect=AssertionError('sampled')),
            ):
                observed = probe.observe_current_python(
                    runtime_directory=path.parent, runtime_manifest_sha256=supplied)
            self.assertEqual(observed['status'], 'unavailable')
            self.assertEqual(observed['reason'], reason)
            self.assertEqual(observed['manifest_capture']['stage'], 'before')
            self.assertNotIn('runtime_manifest_sha256', observed)

    @unittest.skipUnless(os.name == 'posix', 'POSIX no-follow adapter for runtime and backing files')
    def test_changed_manifest_rejects_observation_even_for_identical_replacement_bytes(self):
        images = [{'name': '/python', 'address': 4096, 'slide': 0, 'shared_cache_member': False}]
        for same_bytes in (True, False):
            with self.subTest(same_bytes=same_bytes):
                path, digest = self.pinned_manifest()

                def replace_after_sampling(*args, **kwargs):
                    replacement = path.with_suffix('.new')
                    replacement.write_bytes(path.read_bytes() if same_bytes else b'changed')
                    replacement.replace(path)
                    return []

                def observe():
                    with patch.object(probe, 'inspect_regions', side_effect=replace_after_sampling):
                        return probe.observe_current_python(
                            runtime_directory=path.parent, runtime_manifest_sha256=digest)

                result = self.sample(images, observe)
                self.assertEqual(result['status'], 'unavailable')
                self.assertEqual(result['manifest_capture']['stage'], 'after')
                self.assertEqual(result['reason'], 'runtime_manifest_file_identity_changed'
                                 if same_bytes else 'runtime_manifest_mismatch')
                self.assertNotIn('runtime_manifest_sha256', result)

    def sample(self, images_after, observe=probe.observe_current_python, *, main_paths=('/python', '/python')):
        images_before = [{'name': '/python', 'address': 4096, 'slide': 0,
                          'shared_cache_member': False}]
        identity = {'pid': os.getpid(), 'parent_pid': os.getppid(), 'uid': 501,
                    'start_sec': 123, 'start_usec': 0}
        with (
            patch.object(probe.sys, 'platform', 'darwin'),
            patch.object(probe, '_process_identity', return_value=identity),
            patch('salmonpy.research_worker_image._process_image_path',
                  side_effect=main_paths),
            patch.object(probe, '_images', side_effect=[images_before, images_after]),
            patch.object(probe, '_inspect_images', return_value=(images_before, {})),
            patch.object(probe, 'inspect_regions', return_value=[]),
            patch.object(probe.subprocess, 'Popen', side_effect=AssertionError('launch')),
        ):
            return observe()

    def test_current_python_does_not_launch_a_child_or_claim_a_rank(self):
        result = self.sample([{'name': '/python', 'address': 4096, 'slide': 0,
                               'shared_cache_member': False}])
        self.assertEqual(result['status'], 'observed')
        self.assertEqual(result['process_identity']['pid'], os.getpid())
        self.assertEqual(result['loader_subject']['role'], 'python_host')
        self.assertEqual(result['main_executable'], {'status': 'observed', 'path': '/python'})
        self.assertIsNone(result['loader_subject']['rank'])
        self.assertFalse(result['execution_authorized'])
        self.assertTrue(probe._is_loader_observation(result))
        tampered = {**result, 'loader_subject': {**result['loader_subject'], 'role': 'mpi_rank'}}
        self.assertFalse(probe._is_loader_observation(tampered))

    def test_main_path_change_or_query_failure_is_recorded(self):
        images = [{'name': '/python', 'address': 4096, 'slide': 0, 'shared_cache_member': False}]
        for paths, reason in (
            (('/python', '/other'), 'python_executable_path_changed'),
            (('/python', InputError('query failed')), 'python_executable_path_query_failed'),
        ):
            with self.subTest(reason=reason):
                result = self.sample(images, main_paths=paths)
                self.assertEqual(result['status'], 'observed')
                self.assertEqual(result['main_executable']['reason'], reason)
                self.assertNotIn('path', result['main_executable'])

    def test_even_same_image_name_at_new_address_during_capture_is_refused(self):
        result = self.sample([{'name': '/python', 'address': 8192, 'slide': 0,
                               'shared_cache_member': False}])
        self.assertEqual(result['status'], 'unavailable')
        self.assertIn('image table changed', result['reason'])


    def test_current_mpi_rank_uses_caller_world_without_initializing(self):
        from types import SimpleNamespace

        mpi = SimpleNamespace(
            Is_initialized=lambda: True,
            Is_finalized=lambda: False,
            Is_thread_main=lambda: True,
            COMM_WORLD=SimpleNamespace(Get_rank=lambda: 3, Get_size=lambda: 8),
        )
        images = [{'name': '/python', 'address': 4096, 'slide': 0, 'shared_cache_member': False}]
        with patch.dict(probe.sys.modules, {'mpi4py.MPI': mpi}):
            observed = self.sample(images, probe.observe_current_mpi_rank)
        self.assertEqual(observed['status'], 'observed')
        self.assertEqual(observed['loader_subject']['id'], 'mpi-rank-3')
        self.assertEqual(observed['loader_subject']['rank'], 3)
        self.assertEqual(observed['mpi_world_size'], 8)
        self.assertTrue(probe._is_loader_observation(observed))
        self.assertFalse(probe._is_loader_observation({**observed, 'mpi_world_size': 3}))

    def test_current_mpi_rank_without_active_mpi_does_not_sample(self):
        from types import SimpleNamespace

        inactive = SimpleNamespace(Is_initialized=lambda: True, Is_finalized=lambda: True)
        for module, message in ((None, 'not loaded'), (inactive, 'not active')):
            with (
                self.subTest(module=module),
                patch.object(probe.sys, 'platform', 'darwin'),
                patch.dict(probe.sys.modules, {'mpi4py.MPI': module}),
                patch.object(probe, '_images', side_effect=AssertionError('sampled')),
            ):
                self.assertIn(message, probe.observe_current_mpi_rank()['reason'])

    def test_rank_change_during_sample_prevents_success(self):
        from types import SimpleNamespace

        world = SimpleNamespace(Get_rank=MagicMock(side_effect=[0, 1]), Get_size=lambda: 2)
        mpi = SimpleNamespace(Is_initialized=lambda: True, Is_finalized=lambda: False,
                              Is_thread_main=lambda: True, COMM_WORLD=world)
        images = [{'name': '/python', 'address': 4096, 'slide': 0, 'shared_cache_member': False}]
        with patch.dict(probe.sys.modules, {'mpi4py.MPI': mpi}):
            observed = self.sample(images, probe.observe_current_mpi_rank)
        self.assertEqual(observed['status'], 'unavailable')
        self.assertIn('subject or process identity changed', observed['reason'])


class LoaderBackingTests(unittest.TestCase):
    def setUp(self):
        from salmonpy import research_loader_regions as regions
        self.api = regions
        self.image = {
            'name': '/image.dylib',
            'address': 4096,
            'shared_cache_member': False,
        }
        self.identity = {'device': 3, 'inode': 7}
        self.backing = {
            'status': 'file_backing_reported',
            'path': '/kernel-name.dylib',
            'identity': self.identity,
        }

    def inspect(self, backing, disk_status, disk_identity):
        with patch.object(self.api, '_adapter'), patch.object(
            self.api, '_region_backing', return_value=backing
        ), patch.object(self.api, 'path_metadata', return_value=(disk_status, disk_identity)):
            return self.api.inspect_regions(123, [self.image], max_images=1)[0]

    def test_backing_identity_match_and_replacement(self):
        same = self.inspect(self.backing, 'regular_file_at_path', self.identity)
        self.assertEqual(same['status'], 'same_backing_file')
        different = self.inspect(self.backing, 'regular_file_at_path', {'device': 3, 'inode': 8})
        self.assertEqual(different['status'], 'different_backing_file')

    def test_missing_path_and_missing_kernel_backing_keep_their_reasons(self):
        missing = self.inspect(self.backing, 'path_missing', None)
        self.assertEqual((missing['status'], missing['reason']), ('unverified', 'path_missing'))
        backing = self.inspect({'status': 'no_file_backing_reported'}, 'regular_file_at_path', self.identity)
        self.assertEqual(backing['reason'], 'no_file_backing_reported')

    def test_shared_cache_member_does_not_claim_individual_file_match(self):
        self.image['shared_cache_member'] = True
        result = self.inspect(self.backing, 'regular_file_at_path', self.identity)
        self.assertEqual(result['status'], 'unverified')
        self.assertEqual(result['reason'], 'image_name_is_in_dyld_shared_cache')

    def test_kernel_region_must_cover_requested_address(self):
        import ctypes
        def query(pid, flavor, address, buffer, size):
            value = ctypes.cast(buffer, ctypes.POINTER(self.api._RegionPath)).contents
            value.region.address = address + 1
            value.region.size = 4096
            return size
        result = self.api._region_backing(query, 123, 4096)
        self.assertEqual(result['status'], 'region_does_not_cover_header')


    @unittest.skipUnless(os.name == 'posix', 'POSIX no-follow adapter for runtime and backing files')
    def test_header_bytes_at_kernel_offset_match_then_differ(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / 'image'
            header = bytes.fromhex('cffaedfe') + bytes(28)
            path.write_bytes(b'prefix' + header)
            _, identity = self.api.path_metadata(str(path))
            backing = {'identity': identity, 'header_file_offset': 6,
                       'region_bytes_from_header': 32}
            memory = {'status': 'read', 'sha256': hashlib.sha256(header).hexdigest()}
            def compare():
                return self.api._compare_header(
                    str(path), backing, memory, 'same_backing_file', None)
            result = compare()
            self.assertEqual(result['status'], 'match')
            self.assertEqual(result['file_offset'], 6)
            path.write_bytes(b'prefix' + bytes(32))
            self.assertEqual(compare()['status'], 'mismatch')
            path.write_bytes(b'prefix')
            self.assertEqual(compare()['reason'], 'short_disk_header')

    @unittest.skipUnless(os.name == 'posix', 'POSIX no-follow adapter for runtime and backing files')
    def test_header_read_preserves_mapping_and_memory_failure_reasons(self):
        memory = {'status': 'memory_read_failed', 'mach_error': 1}
        with patch.object(self.api.os, 'pread', side_effect=AssertionError('disk read')):
            result = self.api._compare_header(
                '/image', {}, memory, 'unverified', 'no_file_backing_reported')
            self.assertEqual(result['reason'], 'no_file_backing_reported')
            result = self.api._compare_header('/image', {}, memory, 'same_backing_file', None)
            self.assertEqual(result['reason'], 'memory_read_failed')


    @unittest.skipUnless(os.name == 'posix', 'POSIX no-follow adapter for runtime and backing files')
    def test_universal_header_requires_a_unique_matching_slice(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / 'fat-image'
            first = bytes.fromhex('cffaedfe') + bytes(28)
            second = bytes.fromhex('cffaedfe') + b'x' * 28
            table = struct.pack('>IIIIIIIIIIII', 0xcafebabe, 2,
                                1, 0, 64, 32, 0, 2, 0, 96, 32, 0)
            prefix = table.ljust(64, b'\0')
            path.write_bytes(prefix + first + second)
            _, identity = self.api.path_metadata(str(path))
            backing = {'identity': identity, 'header_file_offset': 0,
                       'region_bytes_from_header': 32}
            memory = {'status': 'read', 'sha256': hashlib.sha256(second).hexdigest()}
            def compare():
                return self.api._compare_header(
                    str(path), backing, memory, 'same_backing_file', None)
            result = compare()
            self.assertEqual(result['status'], 'match')
            self.assertEqual(result['file_offset'], 96)
            path.write_bytes(prefix + second + second)
            self.assertEqual(compare()['reason'], 'ambiguous_universal_slice')
            path.write_bytes(prefix + first + first)
            self.assertEqual(compare()['reason'], 'universal_slice_not_identified')

    def test_load_command_layout_requires_exact_bounded_records(self):
        command = struct.pack('<II', 1, 8)
        self.assertEqual(self.api._summarize_commands(command, 1)['status'], 'read')
        for data, count in ((command, 2), (command * 2, 1), (struct.pack('<II', 1, 9), 1)):
            with self.subTest(data=data, count=count):
                self.assertEqual(self.api._summarize_commands(data, count)['status'],
                                 'invalid_load_command_layout')

    @unittest.skipUnless(os.name == 'posix', 'POSIX no-follow adapter for runtime and backing files')
    def test_load_command_comparison_retains_header_result(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / 'image'
            header = struct.pack('<8I', 0xfeedfacf, 0, 0, 0, 1, 8, 0, 0)
            commands = struct.pack('<II', 1, 8)
            path.write_bytes(header + commands)
            _, identity = self.api.path_metadata(str(path))
            backing = {'identity': identity, 'header_file_offset': 0,
                       'region_bytes_from_header': 40}
            memory = {'status': 'read', 'sha256': hashlib.sha256(header).hexdigest(),
                      'load_commands': self.api._summarize_commands(commands, 1)}
            def compare():
                return self.api._compare_header(
                    str(path), backing, memory, 'same_backing_file', None)
            self.assertEqual(compare()['load_commands_check']['status'], 'match')
            path.write_bytes(header + struct.pack('<II', 2, 8))
            result = compare()
            self.assertEqual(result['status'], 'match')
            self.assertEqual(result['load_commands_check']['status'], 'mismatch')
            backing['region_bytes_from_header'] = 32
            self.assertEqual(compare()['load_commands_check']['reason'], 'load_commands_cross_vm_region')
            backing['region_bytes_from_header'] = 40
            path.write_bytes(header)
            self.assertEqual(compare()['load_commands_check']['reason'], 'load_commands_exceed_file_or_slice')

    def text_fixture(self, *, count=128, fileoff=0, initprot=5):
        header = struct.pack('<8I', 0xfeedfacf, 0, 0, 0, 1, 72, 0, 0)
        command = struct.pack('<II16sQQQQiiII', 0x19, 72, b'__TEXT',
                              4096, count, fileoff, count, 7, initprot, 0, 0)
        return header, command

    def test_text_extent_refuses_writable_or_nonanchored_segments(self):
        for options, reason in (
            ({'initprot': 7}, 'text_declared_protection_not_read_execute'),
            ({'fileoff': 1}, 'unsupported_text_file_range'),
        ):
            with self.subTest(options=options):
                _, command = self.text_fixture(**options)
                self.assertEqual(self.api._text_extent(command, 1), (None, reason))

    def test_text_sampling_checks_live_protection_span_and_budget(self):
        region = {
            'status': 'file_backing_reported',
            'protection': 7,
            'region_bytes_from_header': 128,
        }
        with patch.object(self.api, '_region_backing', return_value=region):
            def sample(*args):
                self.fail('read outside verified text')
            result, spent = self.api._sample_text(sample, None, 8192, 4096, (4096, 128), 128)
            self.assertEqual(result['status'], 'text_vm_protection_not_read_execute')
            self.assertEqual(spent, 0)
            region['protection'] = 5
            region['region_bytes_from_header'] = 127
            result, _ = self.api._sample_text(sample, None, 8192, 4096, (4096, 128), 128)
            self.assertEqual(result['status'], 'text_crosses_vm_region')
            result, _ = self.api._sample_text(sample, None, 8192, 4096, (4096, 128), 127)
            self.assertEqual(result['status'], 'text_capacity_exceeded')

    @unittest.skipUnless(os.name == 'posix', 'POSIX no-follow adapter for runtime and backing files')
    def test_text_compares_beyond_commands_and_checks_slice_boundary(self):
        header, commands = self.text_fixture()
        image = (header + commands).ljust(128, b'x')
        memory = {'status': 'read', 'byte_count': len(image),
                  'sha256': hashlib.sha256(image).hexdigest()}
        backing = {'status': 'file_backing_reported', 'protection': 5,
                   'region_bytes_from_header': len(image)}
        with tempfile.TemporaryFile() as stream:
            stream.write(b'prefix' + image)
            stream.flush()
            def compare(span):
                return self.api._compare_text(
                    stream.fileno(), 6, header, commands, memory, span, backing)
            self.assertEqual(compare(128)['status'], 'match')
            stream.seek(6 + 120)
            stream.write(b'y')
            stream.flush()
            self.assertEqual(compare(128)['status'], 'mismatch')
            self.assertEqual(compare(127)['reason'], 'text_exceeds_file_or_slice')


@unittest.skipUnless(os.name == 'posix', 'Requires POSIX no-follow storage and locking')
class LoaderObservationStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.observation = {
            'source': 'darwin_current_mpi_rank_dyld',
            'status': 'observed',
            'mpi_world_size': 2,
            'loader_subject': {'id': 'mpi-rank-0', 'role': 'mpi_rank', 'host': 'node.local', 'rank': 0},
            'process_identity': {'pid': 11, 'parent_pid': 10, 'uid': 1, 'start_sec': 5, 'start_usec': 0},
            'before': ['/python'],
            'after': ['/python', '/library'],
        }

    def test_save_returns_report_reference_and_never_overwrites(self):
        recorded = {**self.observation, 'runtime_manifest_sha256': 'a' * 64}
        with patch.object(probe, 'observe_current_mpi_rank', return_value=recorded) as observe:
            saved = probe.save_current_mpi_rank_observation(
                self.root, runtime_directory=self.root, runtime_manifest_sha256='a' * 64)
        observe.assert_called_once_with(runtime_directory=self.root, runtime_manifest_sha256='a' * 64)
        reference = saved['reference']
        path = Path(reference['path'])
        original = path.read_bytes()
        self.assertEqual(json.loads(original)['runtime_manifest_sha256'], 'a' * 64)
        self.assertEqual(reference['subject_id'], 'mpi-rank-0')
        self.assertEqual(hashlib.sha256(original).hexdigest(), reference['sha256'])
        with self.assertRaises(FileExistsError):
            probe.save_loader_observation(self.root, {**self.observation, 'after': ['/other']})
        self.assertEqual(path.read_bytes(), original)

    def test_publish_failure_keeps_pending_file_and_no_final_reference(self):
        with patch.object(probe.os, 'rename', side_effect=OSError('synthetic publish failure')):
            with self.assertRaises(OSError):
                probe.save_loader_observation(str(self.root), self.observation)
        reserved = self.root / 'mpi-rank-0'
        self.assertTrue((reserved / '.observation.pending').is_file())
        self.assertFalse((reserved / 'observation.json').exists())
        with self.assertRaises(FileExistsError):
            probe.save_loader_observation(self.root, self.observation)

    def test_unavailable_mpi_observation_leaves_no_reservation(self):
        with patch.object(probe, 'observe_current_mpi_rank', return_value={'status': 'unavailable'}):
            result = probe.save_current_mpi_rank_observation(self.root)
        self.assertIsNone(result['reference'])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_subject_symlink_is_never_used_as_output_directory(self):
        target = self.root / 'outside'
        target.mkdir()
        (self.root / 'mpi-rank-0').symlink_to(target, target_is_directory=True)
        with self.assertRaises(FileExistsError):
            probe.save_loader_observation(self.root, self.observation)
        self.assertEqual(list(target.iterdir()), [])

    def test_collection_returns_only_final_observations_for_declared_subjects(self):
        valid = probe.save_loader_observation(self.root, self.observation)
        pending = self.root / 'mpi-rank-1'
        pending.mkdir()
        (pending / '.observation.pending').write_bytes(b'partial')
        reserved = self.root / 'mpi-rank-2'
        reserved.mkdir()
        (self.root / 'unexpected').mkdir()
        subjects = {
            f'mpi-rank-{rank}': {'role': 'mpi_rank', 'host': 'node.local', 'rank': rank}
            for rank in range(4)
        }
        result = probe.inspect_saved_loader_observations(self.root, subjects)
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual(result['references'], [valid])
        self.assertEqual([row['status'] for row in result['subjects']],
                         ['available', 'pending', 'incomplete', 'missing'])
        self.assertEqual((pending / '.observation.pending').read_bytes(), b'partial')
        self.assertFalse(result['execution_authorized'])

    def test_collection_will_not_return_ref_for_other_host_or_corrupt_file(self):
        saved = probe.save_loader_observation(self.root, self.observation)
        subjects = {'mpi-rank-0': {'role': 'mpi_rank', 'host': 'wrong.local', 'rank': 0}}
        result = probe.inspect_saved_loader_observations(self.root, subjects)
        self.assertEqual(result['subjects'][0]['reason'], 'loader_subject_differs')
        self.assertEqual(result['references'], [])
        subjects['mpi-rank-0']['host'] = 'node.local'
        Path(saved['path']).write_bytes(b'partial')
        result = probe.inspect_saved_loader_observations(self.root, subjects)
        self.assertEqual(result['subjects'][0]['reason'], 'invalid_observation_record')
        self.assertEqual(result['references'], [])

    def test_collection_does_not_follow_subject_directory_symlink(self):
        target = self.root / 'outside'
        target.mkdir()
        (target / 'observation.json').write_bytes(b'not an observation')
        (self.root / 'mpi-rank-0').symlink_to(target, target_is_directory=True)
        result = probe.inspect_saved_loader_observations(
            self.root, {'mpi-rank-0': {'role': 'mpi_rank', 'host': 'node.local', 'rank': 0}})
        self.assertEqual(result['subjects'][0]['status'], 'unreadable')
        self.assertEqual(result['references'], [])
