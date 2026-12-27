"""A fixed observer probe records real process identity, never a solver run."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.name == 'posix', 'Local observer probe is currently validated on POSIX')
class ProcessProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._receipts = None

    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('salmonpy.research_process'),
                             'process observer is missing')
        from salmonpy import research_process
        self.api = research_process
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'probe'

    def require_psutil(self):
        if importlib.util.find_spec('psutil') is None:
            self.skipTest('optional psutil is needed for real process observations')

    def run_probe(self):
        self.require_psutil()
        return self.api.run_probe(self.root, request_id='synthetic-observer-only')

    def replay_probe(self):
        # Only unbound, completed observations can be shared. Each mutation
        # gets private files, never links to the original or another test.
        self.require_psutil()
        cls = type(self)
        if cls._receipts is None:
            self.assertEqual(self.run_probe()['state'], 'observer_completed')
            names = ('intent.json', 'start.json', 'finish.json', 'supervision.json')
            cls._receipts = tuple((name, (self.root / name).read_bytes()) for name in names)
        else:
            self.root.mkdir()
            for name, data in cls._receipts:
                (self.root / name).write_bytes(data)
        self.assertEqual(self.api.reconcile_probe(self.root)['state'], 'observer_completed')

    def test_real_child_exit_is_observed_without_a_solver(self):
        result = self.run_probe()
        self.assertEqual(result['mode'], 'observer_probe')
        self.assertEqual(result['state'], 'observer_completed')
        self.assertEqual(result['wait_returncode'], 0)
        self.assertFalse(result['solver_started'])
        self.assertFalse(result['execution_authorized'])
        self.assertNotEqual(result['child_identity']['pid'], os.getpid())
        self.assertGreater(result['child_identity']['create_time'], 0)
        self.assertEqual(self.api.reconcile_probe(self.root)['state'], 'observer_completed')

    def test_same_package_code_is_recorded_by_parent_and_child(self):
        self.replay_probe()
        intent = json.loads((self.root / 'intent.json').read_text(encoding='utf-8'))
        start = json.loads((self.root / 'start.json').read_text(encoding='utf-8'))
        self.assertEqual(intent['module_sha256'], start['module_sha256'])

    def test_permission_to_query_process_is_not_assumed(self):
        self.replay_probe()
        (self.root / 'supervision.json').unlink()
        with patch.object(self.api, '_query_identity', return_value={'state': 'inaccessible'}):
            result = self.api.reconcile_probe(self.root)
        self.assertEqual(result['state'], 'unknown')
        self.assertEqual(result['identity_state'], 'inaccessible')

    def test_completed_directory_is_never_relaunched(self):
        self.run_probe()
        with self.assertRaises(FileExistsError):
            self.api.run_probe(self.root, request_id='another-request')

    def test_finish_without_parent_wait_is_not_success(self):
        self.replay_probe()
        (self.root / 'supervision.json').unlink()
        result = self.api.reconcile_probe(self.root)
        self.assertEqual(result['state'], 'unknown')
        self.assertIsNone(result['wait_returncode'])

    def test_missing_finish_cannot_be_a_completed_probe(self):
        self.replay_probe()
        (self.root / 'finish.json').unlink()
        self.assertNotEqual(self.api.reconcile_probe(self.root)['state'], 'observer_completed')

    def test_modified_start_is_rejected(self):
        self.replay_probe()
        path = self.root / 'start.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        data['identity']['pid'] += 1
        path.write_text(json.dumps(data), encoding='utf-8')
        self.assertEqual(self.api.reconcile_probe(self.root)['state'], 'invalid')

    def test_reused_pid_does_not_become_the_original_running_child(self):
        self.replay_probe()
        (self.root / 'supervision.json').unlink()
        with patch.object(self.api, '_query_identity', return_value={'state': 'pid_reused'}):
            result = self.api.reconcile_probe(self.root)
        self.assertEqual(result['state'], 'unknown')
        self.assertEqual(result['identity_state'], 'pid_reused')

    def test_observer_body_finish_does_not_override_failed_exit(self):
        self.replay_probe()
        path = self.root / 'supervision.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        data['wait_returncode'] = 7
        path.write_text(json.dumps(data), encoding='utf-8')
        self.assertEqual(self.api.reconcile_probe(self.root)['state'], 'observer_failed')

    def test_missing_psutil_refuses_before_creating_directory(self):
        with patch.object(self.api, '_psutil', side_effect=RuntimeError('psutil unavailable')):
            with self.assertRaisesRegex(RuntimeError, 'psutil'):
                self.api.run_probe(self.root, request_id='no-launch')
        self.assertFalse(self.root.exists())

    def test_cli_has_no_arbitrary_command_entry(self):
        from io import StringIO
        with patch('sys.stderr', StringIO()):
            with self.assertRaises(SystemExit) as raised:
                self.api.main(['run', str(self.root), '--request', 'fixed-only', '--command', 'anything'])
        self.assertEqual(raised.exception.code, 2)
        self.assertFalse(self.root.exists())


if __name__ == '__main__':
    unittest.main()
