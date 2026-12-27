"""Synthetic inventory checks without loading any executable or shared library."""
import hashlib
import json
from pathlib import Path
import tempfile
import os
import unittest
from unittest.mock import patch

from salmonpy import research_runtime_files as api
from salmonpy import runtime
from salmonpy import research_loader_probe as loader


@unittest.skipUnless(os.name == 'posix', 'Requires POSIX no-follow storage and locking')
class RuntimeInventoryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.host = {
            'system': 'linux', 'machine': 'x86_64',
            'libc': 'glibc', 'version': '2.35',
        }
        self.metadata = {
            'schema': 'salmonpy.runtime/1',
            'interface': runtime.INTERFACE,
            'platform': self.host,
            'features': [],
            'executable': 'bin/solver',
            'files': {},
        }
        for name in ('bin/solver', 'lib/dependency', 'licenses/notice'):
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b'inert bytes')
            self.metadata['files'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.pin()

    def pin(self):
        raw = json.dumps(self.metadata).encode('utf-8')
        (self.root / 'runtime.json').write_bytes(raw)
        self.digest = hashlib.sha256(raw).hexdigest()

    def inspect(self, **kwargs):
        with patch('subprocess.Popen', side_effect=AssertionError('launch')):
            with patch.object(runtime, 'load_runtime', side_effect=AssertionError('load')):
                return api.inspect_runtime_inventory(
                    str(self.root), self.digest, host=self.host, **kwargs)

    def test_match_is_inventory_only_and_never_permission(self):
        result = self.inspect()
        self.assertEqual(result['status'], 'match')
        self.assertEqual(len(result['files']), 3)
        self.assertTrue(result['recorded_file_bytes_matched'])
        for key in ('execution_authorized', 'retry_authorized', 'protected_runtime_verified'):
            self.assertFalse(result[key])
        self.assertIn('actual_dynamic_load_targets', result['not_checked'])
        self.assertIn('execution_record_binding', result['not_checked'])

    def test_changed_and_missing_dependency_are_reported(self):
        path = self.root / 'lib/dependency'
        path.write_bytes(b'changed')
        self.assertEqual(self.inspect()['status'], 'incomplete')
        path.unlink()
        result = self.inspect()
        self.assertIn('unreadable', [item['status'] for item in result['files']])
        self.assertFalse(result['recorded_file_bytes_matched'])

    def test_unpinned_manifest_does_not_read_inventory(self):
        (self.root / 'runtime.json').write_bytes(b'changed')
        with patch.object(api.storage, '_read', side_effect=AssertionError('read inventory')):
            self.assertEqual(self.inspect()['status'], 'not_checked')

    def test_unsafe_paths_and_invalid_digests_refused_before_file_reads(self):
        for name, digest in (('../escape', 'a' * 64), ('lib/invalid', 'bad')):
            with self.subTest(name=name):
                self.metadata['files'][name] = digest
                self.pin()
                result = self.inspect()
                self.assertEqual(result['status'], 'refused')
                self.assertEqual(result['files'], [])
                del self.metadata['files'][name]

    def test_symlink_dependency_is_not_followed(self):
        path = self.root / 'lib/dependency'
        path.unlink()
        path.symlink_to(self.root / 'bin/solver')
        self.assertEqual(self.inspect()['status'], 'incomplete')

    def test_capacity_limit(self):
        result = self.inspect(max_file_bytes=1)
        self.assertEqual(result['status'], 'incomplete')
        self.assertTrue(all(item['status'] == 'capacity_exceeded' for item in result['files']))

    def test_manifest_change_during_inventory_read(self):
        original = api.inspect_runtime_file
        def changed(path, digest, **kwargs):
            result = original(path, digest, **kwargs)
            if path.endswith('/lib/dependency'):
                (self.root / 'runtime.json').write_bytes(b'changed')
            return result
        with patch.object(api, 'inspect_runtime_file', side_effect=changed):
            result = self.inspect()
        self.assertEqual(result['status'], 'changed')
        self.assertFalse(result['recorded_file_bytes_matched'])

    def test_extra_files_explicitly_uninspected(self):
        (self.root / 'extra').write_bytes(b'not in inventory')
        result = self.inspect()
        self.assertEqual(result['status'], 'match')
        self.assertIn('unlisted_files', result['not_checked'])
        self.assertEqual(len(result['files']), 3)

    def test_malformed_metadata_refused(self):
        self.metadata = []
        self.pin()
        self.assertEqual(self.inspect()['status'], 'refused')

    def observe(self, *names):
        observation = {
            'source': 'child_dyld_image_names',
            'status': 'observed',
            'before': ['/python'],
            'after': list(names),
        }
        with patch('subprocess.Popen', side_effect=AssertionError('launch')):
            return loader.compare_observed_runtime(
                observation, str(self.root), self.digest, host=self.host)

    def test_observed_paths_match_only_their_inventory_entry(self):
        listed = str(self.root / 'lib/dependency')
        outside = self.root / 'outside/dependency'
        outside.parent.mkdir()
        outside.write_bytes(b'inert bytes')
        result = self.observe(listed, str(outside), '@rpath/dependency')
        by_name = {item['image_name']: item for item in result['images']}
        self.assertEqual(result['status'], 'compared')
        self.assertEqual(by_name[listed]['manifest_membership'], 'listed')
        self.assertEqual(by_name[listed]['disk_status'], 'match')
        self.assertTrue(by_name[listed]['observed_after'])
        self.assertEqual(by_name[str(outside)]['manifest_membership'], 'unlisted')
        self.assertEqual(by_name[str(outside)]['disk_status'], 'regular_file_at_path')
        self.assertEqual(by_name['@rpath/dependency']['manifest_membership'], 'unresolved_name')
        self.assertIn(str(self.root / 'licenses/notice'), result['recorded_paths_not_observed'])
        self.assertIn('mapped_bytes_outside_checked_text_ranges', result['not_checked'])
        self.assertFalse(result['execution_authorized'])

    def test_named_but_missing_images_are_retained(self):
        listed = self.root / 'lib/dependency'
        listed.unlink()
        unlisted = self.root / 'missing'
        result = self.observe(str(listed), str(unlisted))
        by_name = {item['image_name']: item for item in result['images']}
        self.assertEqual(by_name[str(listed)]['disk_status'], 'unreadable')
        self.assertEqual(by_name[str(unlisted)]['disk_status'], 'path_missing')
        self.assertEqual(result['inventory']['status'], 'incomplete')

    def test_observed_symlink_is_not_resolved_to_inventory_member(self):
        alias = self.root / 'alias'
        alias.symlink_to(self.root / 'lib/dependency')
        result = self.observe(str(alias))
        image = next(item for item in result['images'] if item['image_name'] == str(alias))
        self.assertEqual(image['manifest_membership'], 'unlisted')
        self.assertEqual(image['disk_status'], 'path_not_regular')

    def test_manifest_mismatch_does_not_label_images_as_unlisted(self):
        (self.root / 'runtime.json').write_bytes(b'changed')
        result = self.observe('/library')
        self.assertEqual(result['reason'], 'runtime_inventory_unavailable')
        self.assertEqual(result['images'], [])
        self.assertEqual(result['inventory']['manifest_check']['status'], 'mismatch')

    def test_unavailable_observation_does_not_read_inventory(self):
        with patch.object(api, 'inspect_runtime_inventory') as inspect:
            result = loader.compare_observed_runtime(
                {'status': 'unavailable'}, str(self.root), self.digest, host=self.host)
        inspect.assert_not_called()
        self.assertEqual(result['reason'], 'loader_observation_unavailable')
