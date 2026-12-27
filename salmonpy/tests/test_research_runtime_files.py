"""Read-only byte checks on synthetic files, never executable loading."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from salmonpy import research_runtime_files as api


class RuntimeRoleLoadTests(unittest.TestCase):
    def test_only_declared_roles_and_unique_inventory_paths_are_accepted(self):
        subjects = {'launcher': {'role': 'mpi_launcher'}}
        files = {'solver': 'digest', 'dependency': 'digest'}
        for value in (
            {'mpi_rank': {'files': ['solver']}},
            {'mpi_launcher': {'files': ['solver', 'solver']}},
            {'mpi_launcher': {'files': 'solver'}},
            {'mpi_launcher': {'shared_cache_images': []}},
            {'mpi_launcher': {'other': ['solver']}},
        ):
            with self.subTest(value=value), self.assertRaises(api.InputError):
                api._required_loads_by_role(value, subjects, '/bundle', files, None)
        self.assertEqual(
            api._required_loads_by_role({'mpi_launcher': {'files': ['dependency']}},
                                        subjects, '/bundle', files, None),
            {'mpi_launcher': {'files': [str(Path('/bundle') / 'dependency')]}},
        )


@unittest.skipUnless(os.name == 'posix', 'Requires POSIX no-follow storage and locking')
class RuntimeFileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.path = self.root / 'runtime.bin'
        self.path.write_bytes(b'inert runtime bytes')
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def check(self, **changes):
        options = {'path': str(self.path), 'expected_sha256': self.digest}
        options.update(changes)
        return api.inspect_runtime_file(**options)

    def test_matching_bytes_does_not_authorize_and_keeps_file(self):
        before = (self.path.read_bytes(), self.path.stat().st_mtime_ns)
        with patch('subprocess.Popen', side_effect=AssertionError('launch')):
            result = self.check()
        self.assertEqual(result['status'], 'match')
        self.assertFalse(result['execution_authorized'])
        self.assertFalse(result['retry_authorized'])
        self.assertEqual(before, (self.path.read_bytes(), self.path.stat().st_mtime_ns))

    def test_mismatch_is_diagnosed(self):
        self.path.write_bytes(b'different runtime')
        self.assertEqual(self.check()['status'], 'mismatch')

    def test_missing_and_permission_are_unreadable(self):
        self.assertEqual(self.check(path=str(self.root / 'missing'))['status'], 'unreadable')
        with patch.object(api.storage, '_regular', side_effect=PermissionError('synthetic denial')):
            self.assertEqual(self.check()['status'], 'unreadable')

    def test_symlink_and_directory_refused(self):
        link = self.root / 'link'
        link.symlink_to(self.path)
        self.assertEqual(self.check(path=str(link))['status'], 'unreadable')
        self.assertEqual(self.check(path=str(self.root))['status'], 'refused')

    def test_capacity_is_checked_before_hashing(self):
        self.assertEqual(self.check(max_bytes=1)['status'], 'capacity_exceeded')

    def test_changed_open_file_is_not_a_match(self):
        original = api.storage._signature
        calls = []
        def changed(fd):
            value = original(fd)
            calls.append(1)
            if len(calls) > 1:
                return (*value[:-1], value[-1] + 1)
            return value
        with patch.object(api.storage, '_signature', side_effect=changed):
            self.assertEqual(self.check()['status'], 'changed')

    def test_path_replaced_during_read_is_not_a_match(self):
        original = api.storage._regular
        count = []
        def swapped(root, name):
            count.append(1)
            if len(count) == 2:
                alternate = self.root / 'new'
                alternate.write_bytes(b'other bytes')
                alternate.replace(self.path)
            return original(root, name)
        with patch.object(api.storage, '_regular', side_effect=swapped):
            self.assertEqual(self.check()['status'], 'changed')

    def test_invalid_digest_and_relative_path_reject(self):
        with self.assertRaises(ValueError):
            self.check(expected_sha256='bad')
        with self.assertRaises(ValueError):
            self.check(path='relative.bin')


    def test_parent_directory_replaced_during_read_is_not_a_match(self):
        folder = self.root / 'runtime-dir'
        folder.mkdir()
        path = folder / 'runtime.bin'
        path.write_bytes(self.path.read_bytes())
        read = api.os.read
        changed = []
        def replace_parent(fd, size):
            data = read(fd, size)
            if not changed:
                changed.append(True)
                folder.rename(self.root / 'old-dir')
                folder.mkdir()
                (folder / 'runtime.bin').write_bytes(b'replacement')
            return data
        with patch.object(api.os, 'read', side_effect=replace_parent):
            self.assertEqual(self.check(path=str(path))['status'], 'changed')
