"""End-to-end synthetic external solver workflow, no solver/approval/GS declaration."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from salmonpy import external_runtime, research
from salmonpy.errors import InputError
from salmonpy import research_sealing
from salmonpy.examples.external_solver_sample import load_inputs, main, validate_inputs
from salmonpy.research_external import mock_harness, verify_records
from salmonpy.outputs import read_research_record


class ExternalResearchWorkflowTests(unittest.TestCase):
    def test_unsupported_storage_refuses_without_launch(self):
        from types import SimpleNamespace
        from salmonpy.research_runtime_files import inspect_runtime_file
        with TemporaryDirectory() as tmp, patch('subprocess.Popen', side_effect=AssertionError('launch')):
            root = Path(tmp).resolve()
            sample = root / 'synthetic'
            sample.write_bytes(b'not an executable')
            with patch.object(research_sealing, '_SUPPORTED', False):
                result = inspect_runtime_file(str(sample), '0' * 64)
            self.assertEqual(result['status'], 'refused')
            self.assertFalse(result['execution_authorized'])
            with patch.object(research, 'os', SimpleNamespace(name='nt')):
                with self.assertRaisesRegex(InputError, 'POSIX'):
                    research.prepare(root / 'study', task_id='research_gs_workflow', purpose='test')
            self.assertFalse((root / 'study').exists())

    @unittest.skipUnless(research_sealing._SUPPORTED, 'external records require POSIX no-follow storage')
    def test_full_mock_study_and_tampered_records(self):
        with TemporaryDirectory() as tmp, patch('subprocess.Popen', side_effect=AssertionError('solver launch')):
            root = Path(tmp)/'study'
            result = mock_harness(root, load_inputs())
            self.assertFalse(result['solver_started']); self.assertFalse(result['execution_authorized'])
            self.assertEqual(result['gs_completion']['state'], 'gs_adoption_pending')
            self.assertFalse(result['gs_review']['human_adopted'])
            self.assertEqual(result['response']['accepted_intervals'], 4)
            self.assertEqual(result['response']['stages']['official_regression'], 'not_executed')
            self.assertEqual(result['response']['synthetic_reference']['status'], 'passed')
            self.assertEqual(result['response']['stages']['bidirectional'], 'mock_passed')
            self.assertEqual(result['response']['energy_fixture']['flux_minus_work'], 0.)
            self.assertEqual(result['response']['energy_fixture']['electronic_status'], 'unknown')
            self.assertEqual(result['report']['audit_status'], 'current')
            self.assertFalse(result['report']['execution_authorized'])
            self.assertFalse(research.status(root/'gs-research')['approval_available'])
            self.assertFalse(research.status(root/'coupling-research')['solver_started'])
            self.assertTrue((root/'gs-research'/'skill'/'SKILL.md').is_file())
            saved = read_research_record(root/'research-record.json',manifest_sha256=result['evidence_sha256'])
            self.assertEqual(saved['cost']['solver_runs'], 0)
            inputs = load_inputs(root/'inputs'); solver, _, _ = validate_inputs(inputs)
            self.assertTrue(verify_records(root, solver)['ground_state']['recorded_files_match'])
            report_path = root/'bound-check.json'
            self.assertEqual(main(['--inputs',str(root/'inputs'),'--archive',str(root),'--output',str(report_path)]),0)
            bound = json.loads(report_path.read_text(encoding='utf-8'))
            self.assertTrue(bound['external_records']['runtime']['recorded_files_match'])
            self.assertFalse(bound['calculation_started'])
            bad = copy.deepcopy(solver); bad['records']['gs_conditions']['model'] = 'other'
            with self.assertRaisesRegex(InputError,'conditions'): verify_records(root,bad)
            bad = copy.deepcopy(solver); bad['fixed_files']['executable']={'sha256':'0'*64}
            with self.assertRaisesRegex(InputError,'executable'): verify_records(root,bad)
            (root/'fixture'/'library.stub').write_bytes(b'changed')
            with self.assertRaisesRegex(InputError,'verification failed'): verify_records(root,solver)
            with self.assertRaises(FileExistsError): mock_harness(root, load_inputs())

    @unittest.skipUnless(research_sealing._SUPPORTED, 'external records require POSIX no-follow storage')
    def test_distinct_producer_and_live_runtime(self):
        with TemporaryDirectory() as tmp, patch('subprocess.Popen', side_effect=AssertionError('solver launch')):
            root = Path(tmp)/'study'
            mock_harness(root, load_inputs())
            solver, _, _ = validate_inputs(load_inputs(root/'inputs'))
            fixture = root/'fixture'
            live = fixture/'live-program.stub'; live.write_bytes(b'distinct live adapter fixture')
            path = fixture/'live-runtime.json'
            sha = external_runtime.record_runtime(path, solver=solver['solver'], version=solver['version'],
                executable=live, libraries={'mock':fixture/'library.stub'},
                abi={'status':'observed','details':{'basis':'synthetic'}},
                abi_evidence={'mock':fixture/'abi.txt'},dependency_status='declared')
            solver['records']['runtime'] = {'path':'fixture/live-runtime.json','sha256':sha}
            checked = verify_records(root,solver)
            self.assertNotEqual(checked['runtime']['executable']['sha256'],checked['gs_runtime']['executable']['sha256'])
            solver['records']['gs_runtime'] = solver['records']['runtime']
            with self.assertRaisesRegex(InputError,'producer identity differs'):
                verify_records(root,solver)

    @unittest.skipUnless(research_sealing._SUPPORTED, 'external records require POSIX no-follow storage')
    def test_invalid_synthetic_reference_does_not_publish_report(self):
        for invalid in ([[0.,0.,0.]], [[0.,0.,float('nan')]]*5):
            with self.subTest(invalid=invalid), TemporaryDirectory() as tmp:
                root = Path(tmp)/'study'
                with patch('salmonpy.examples.external_solver_sample.mock_report',
                           return_value={'prescribed_J_charge_au':invalid}), \
                     patch('subprocess.Popen',side_effect=AssertionError('solver launch')):
                    with self.assertRaisesRegex(InputError,'shape or finite-value'):
                        mock_harness(root,load_inputs())
                self.assertFalse((root/'research-record.json').exists())
                self.assertFalse((root/'summary.json').exists())

    def test_saved_mode_cannot_enter_mock_harness(self):
        docs=load_inputs(); docs['external_solver']['parameters']['mode']='saved'
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/'study'
            with self.assertRaises(InputError): mock_harness(root,docs)
            self.assertFalse(root.exists())
