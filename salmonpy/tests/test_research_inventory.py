"""Folder recognition without host names, and multi-file proposal inventories."""
from io import StringIO
import json
import os
import shutil
import unittest
from unittest.mock import patch

from test_research import ResearchTests, proposal


@unittest.skipUnless(os.name == 'posix', 'Research writes currently require POSIX locking')
class FolderIdentityTests(ResearchTests):
    def test_host_name_change_keeps_folder_writable_with_a_note(self):
        with patch.object(self.api.socket, 'gethostname', return_value='other-network-name.local'):
            state = self.api.status(self.project)
            self.assertFalse(state['read_only'])
            self.assertTrue(any(note.startswith('host differs') for note in state['identity_notes']))
            staged = self.stage()
            self.api.inspect(self.project)
        self.assertEqual(self.api.status(self.project)['latest'], staged['id'])
        self.assertEqual(self.api.status(self.project)['identity_notes'], [])

    def test_device_number_is_informational_but_path_and_inode_decide(self):
        stored = self.api._identity(self.project.resolve())
        self.assertTrue(self.api._same_folder(dict(stored, device=stored['device'] + 1), self.project.resolve()))
        self.assertTrue(self.api._same_folder(dict(stored, host='renamed'), self.project.resolve()))
        self.assertFalse(self.api._same_folder(dict(stored, inode=stored['inode'] + 1), self.project.resolve()))
        self.assertFalse(self.api._same_folder(dict(stored, path=stored['path'] + '-x'), self.project.resolve()))
        self.assertFalse(self.api._same_folder(None, self.project.resolve()))

    def test_copy_remains_read_only(self):
        copy = self.root / 'copied'
        shutil.copytree(self.project, copy)
        self.assertTrue(self.api.status(copy)['read_only'])
        with self.assertRaises(ValueError):
            self.api.propose(copy, proposal(), inputs=self.source)


@unittest.skipUnless(os.name == 'posix', 'Research writes currently require POSIX locking')
class InventoryTests(ResearchTests):
    def setUp(self):
        super().setUp()
        self.pseudo = self.root / 'Si_rps.dat'
        self.pseudo.write_bytes(b'synthetic pseudopotential bytes')
        self.custom = self.root / 'custom.inp'
        self.custom.write_text('&control\n  theory = "custom"\n/\n', encoding='utf-8')
        self.manifest = self.root / 'gs-manifest.json'
        self.manifest.write_text('{"synthetic": true}', encoding='utf-8')

    def test_files_and_pins_are_fixed_shown_and_not_audited(self):
        staged = self.api.propose(self.project, proposal(), inputs=self.source,
                                  files=[self.pseudo, self.custom], pins=[self.manifest])
        folder = self.project / 'proposals' / staged['id'] / 'files'
        self.assertEqual((folder / 'Si_rps.dat').read_bytes(), self.pseudo.read_bytes())
        self.assertIn('files/custom.inp', staged['snapshots'])
        self.assertEqual(staged['pins'][0]['path'], str(self.manifest.resolve()))
        report = self.api.inspect(self.project)
        self.assertEqual(report['status'], 'passed')
        self.assertEqual({row['status'] for row in report['checks']['snapshot_files']}, {'not_checked'})
        self.assertEqual(report['checks']['pins'][0]['status'], 'match')
        self.assertTrue(any('Only the listed snapshot and pinned files' in item for item in report['not_checked']))
        packet = self.api.display(self.project)
        self.assertEqual(set(packet['files']), {'Si_rps.dat', 'custom.inp'})
        self.assertEqual(packet['pins'][0]['sha256'], staged['pins'][0]['sha256'])
        self.pseudo.write_bytes(b'edited after proposal')
        self.assertEqual(self.api.display(self.project)['files']['Si_rps.dat'],
                         staged['snapshots']['files/Si_rps.dat'])

    def test_changed_pin_blocks_display_and_fails_reinspection(self):
        self.api.propose(self.project, proposal(), inputs=self.source, pins=[self.manifest])
        self.api.inspect(self.project)
        self.manifest.write_text('{"synthetic": false}', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.api.display(self.project)
        report = self.api.inspect(self.project)
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['checks']['pins'][0]['status'], 'failed')
        self.manifest.unlink()
        self.assertEqual(self.api.inspect(self.project)['status'], 'failed')

    def test_custom_format_without_json_reaches_display_as_not_checked(self):
        staged = self.api.propose(self.project, proposal(), files=[self.custom])
        self.assertIsNone(staged['input_path'])
        report = self.api.inspect(self.project)
        self.assertEqual(report['status'], 'passed')
        self.assertIsNone(report['inputs'])
        self.assertIn('Input JSON was not supplied.', report['not_checked'])
        self.assertEqual(self.api.display(self.project)['files'], {'custom.inp': staged['snapshots']['files/custom.inp']})

    def test_invalid_inventories_are_refused_without_a_proposal(self):
        hidden = self.root / '.hidden'
        hidden.write_text('x', encoding='utf-8')
        other = self.root / 'other'
        other.mkdir()
        duplicate = other / 'Si_rps.dat'
        duplicate.write_bytes(b'another file with the same name')
        cases = (
            {},
            {'files': [hidden]},
            {'files': [self.pseudo, duplicate]},
            {'inputs': self.source, 'pins': [self.manifest, self.manifest]},
            {'inputs': self.source, 'pins': [other]},
            {'inputs': self.source, 'pins': [self.root / 'missing.json']},
        )
        for options in cases:
            with self.subTest(options=options):
                with self.assertRaises((ValueError, OSError)):
                    self.api.propose(self.project, proposal(), **options)
                self.assertEqual(self.api.status(self.project)['proposals'], {})

    def test_file_contents_and_pins_change_case_keys_but_old_shapes_do_not(self):
        from salmonpy.research_attempts import _case_key
        plain = self.stage()
        self.assertNotIn('pins', plain)
        self.assertEqual(set(plain['snapshots']), {'input.json'})
        first = self.api.propose(self.project, proposal(), inputs=self.source, files=[self.pseudo])
        self.pseudo.write_bytes(b'different pseudopotential')
        second = self.api.propose(self.project, proposal(), inputs=self.source, files=[self.pseudo])
        pinned = self.api.propose(self.project, proposal(), inputs=self.source, files=[self.pseudo],
                                  pins=[self.manifest])
        state = self.api.status(self.project)
        keys = {_case_key(state, item, 'reference') for item in (plain, first, second, pinned)}
        self.assertEqual(len(keys), 4)
        self.api.inspect(self.project)
        self.stage()
        self.api.inspect(self.project)
        self.assertNotIn('files', self.api.display(self.project))

    def test_cli_accepts_repeated_file_and_pin(self):
        plan = self.root / 'plan.json'
        plan.write_text(json.dumps(proposal()), encoding='utf-8')
        output = StringIO()
        with patch('sys.stdout', output), patch('sys.stderr', StringIO()), \
                patch('subprocess.run') as run, patch('subprocess.Popen') as start:
            code = self.api.main(['propose', str(self.project), '--plan', str(plan),
                                  '--file', str(self.pseudo), '--file', str(self.custom),
                                  '--pin', str(self.manifest)])
        run.assert_not_called()
        start.assert_not_called()
        self.assertEqual(code, 0)
        result = json.loads(output.getvalue())
        self.assertEqual(set(result['snapshots']), {'files/Si_rps.dat', 'files/custom.inp'})
        with patch('sys.stdout', StringIO()), patch('sys.stderr', StringIO()):
            self.assertEqual(self.api.main(['propose', str(self.project), '--plan', str(plan)]), 2)


class StaticCheckWithoutJSONTests(unittest.TestCase):
    def test_check_job_without_inputs_reports_not_checked(self):
        from salmonpy.preparation import check_job
        report = check_job(None, None)
        self.assertEqual(report['status'], 'passed')
        self.assertIsNone(report['inputs'])
        self.assertIn('Input JSON was not supplied.', report['not_checked'])
        refused = check_job(None, None, files={'x': None})
        self.assertEqual(refused['status'], 'failed')


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    for case in (FolderIdentityTests, InventoryTests):
        suite.addTests(case(name) for name in case.__dict__ if name.startswith('test_'))
    suite.addTests(loader.loadTestsFromTestCase(StaticCheckWithoutJSONTests))
    return suite
