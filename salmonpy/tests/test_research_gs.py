"""GS save state and convergence must not imply adoption or response launch."""
import hashlib
import importlib.util
import unittest
from unittest.mock import patch

from test_research import ResearchTests
from test_gs_archive import fixture


class GSCompletionTests(ResearchTests):
    def setUp(self):
        super().setUp(prepare_project=False)
        self.assertIsNotNone(importlib.util.find_spec('salmonpy.research_gs'),
                             'GS completion handling is missing')
        from salmonpy import research_gs, research_attempts
        from salmonpy.gs_archive import save_ground_state
        from salmonpy.outputs import save_research_record
        self.gs = research_gs
        self.project = self.root / 'gs-project'
        self.api.prepare(self.project, task_id='research_gs_workflow',
                         purpose='Synthetic GS completion handling only.')
        staged = self.ready()
        self.binding = {'proposal_id': staged['id'], 'proposal_sha256': staged['sha256']}
        research_attempts.reserve_planned_attempt(self.project, request_id='gs-request',
                                                 case_id='reference', kind='initial', **self.binding)
        self.archive = self.root / 'synthetic-gs'
        save_ground_state(self.archive, orbital_block=3, **fixture())
        self.sha = hashlib.sha256((self.archive / 'manifest.json').read_bytes()).hexdigest()
        self.trace = self.root / 'residuals.csv'
        self.trace.write_text('iteration,residual\n1,0.2\n2,0.1\n', encoding='utf-8')
        self.diagnostics = self.root / 'diagnostics.json'
        save_research_record(self.diagnostics, material={'id': 'synthetic'}, conditions={},
                             results={}, convergence={'status': 'not_assessed'}, cost={},
                             outcome='prepared', artifacts={'residuals': self.trace})
        self.diag_sha = hashlib.sha256(self.diagnostics.read_bytes()).hexdigest()

    def finish(self, **changes):
        args = dict(self.binding, request_id='gs-request', converged=True,
                    archive=self.archive, archive_sha256=self.sha,
                    diagnostics_record=self.diagnostics, diagnostics_sha256=self.diag_sha)
        args.update(changes)
        return self.gs.record_completion(self.project, **args)

    def status(self):
        return self.gs.completion_status(self.project, request_id='gs-request', **self.binding)

    def test_external_gs_storage_and_review(self):
        from salmonpy.external_gs import record_ground_state
        from salmonpy.research_gs_review import prepare_review
        root = self.root/'external-gs'
        root.mkdir()
        (root/'STATE.OUT').write_bytes(b'synthetic state')
        (root/'input.xml').write_bytes(b'synthetic input')
        sha = record_ground_state(root, solver='exciting', version='sodium', material_id='Si',
            conditions={'kgrid':[8,8,8]}, files={'STATE.OUT':'state','input.xml':'input'},
            runtime_manifest_sha256='1'*64, convergence={'status':'converged','basis':'synthetic log'})
        from contextlib import redirect_stdout
        from io import StringIO
        from salmonpy.research import main
        with redirect_stdout(StringIO()):
            code = main(['gs-record', str(self.project), '--proposal', self.binding['proposal_id'],
                         '--sha256', self.binding['proposal_sha256'], '--request', 'gs-request',
                         '--archive', str(root), '--archive-format', 'external',
                         '--manifest-sha256', sha, '--converged', 'yes'])
        self.assertEqual(code, 0)
        result = self.status()
        self.assertEqual(result['save_status'], 'completed')
        self.assertEqual(result['state'], 'gs_adoption_pending')
        self.assertFalse(result['human_adopted'])
        packet = prepare_review(self.project, request_id='gs-request', **self.binding)
        self.assertEqual(packet['saved_observations']['conditions'], {'kgrid':[8,8,8]})
        self.assertFalse(packet['execution_authorized'])
        mismatch = self.finish(archive=root, archive_sha256=sha, archive_format='external', converged=False)
        self.assertEqual(mismatch['save_status'], 'failed')
        self.assertIn('convergence observation differs', mismatch['save_error'])

    def test_converged_save_waits_for_human(self):
        result = self.finish()
        self.assertEqual(result['save_status'], 'completed')
        self.assertEqual(result['state'], 'gs_adoption_pending')
        self.assertFalse(result['human_adopted'])
        self.assertFalse(result['response_authorized'])
        self.assertEqual(result['saved_gs']['manifest_sha256'], self.sha)

    def test_unconverged_save_also_waits_for_human(self):
        result = self.finish(converged=False)
        self.assertFalse(result['converged'])
        self.assertEqual(result['state'], 'gs_adoption_pending')
        self.assertEqual(result['save_status'], 'completed')

    def test_explicit_save_failure_is_not_an_adoptable_gs(self):
        result = self.finish(archive=None, archive_sha256=None, save_error='synthetic disk full')
        self.assertEqual(result['save_status'], 'failed')
        self.assertEqual(result['state'], 'gs_save_failed')
        self.assertIsNone(result['saved_gs'])
        self.assertIn('disk full', result['save_error'])

    def test_corrupt_archive_is_recorded_as_save_failure(self):
        chunk = self.archive / 'wavefunction_real/c/0/0/0/0/0'
        chunk.write_bytes(b'changed')
        result = self.finish()
        self.assertEqual(result['save_status'], 'failed')
        self.assertIsNone(result['saved_gs'])

    def test_missing_plot_keeps_saved_gs_and_review_wait(self):
        result = self.finish()
        self.assertIn('residual_plot', result['missing_diagnostics'])
        self.assertNotIn('residuals', result['missing_diagnostics'])
        self.assertEqual(result['state'], 'gs_adoption_pending')

    def test_diagnostic_failure_does_not_erase_saved_gs(self):
        self.trace.write_text('changed', encoding='utf-8')
        result = self.finish()
        self.assertEqual(result['save_status'], 'completed')
        self.assertEqual(result['diagnostics_status'], 'failed')
        self.assertEqual(result['state'], 'gs_adoption_pending')

    def test_response_guard_never_dispatches_before_adoption(self):
        for converged in (False, True):
            self.finish(converged=converged)
            with patch('subprocess.Popen') as start:
                with self.assertRaisesRegex(ValueError, 'adoption'):
                    self.gs.require_adopted_gs(self.project, request_id='gs-request', **self.binding)
            start.assert_not_called()

    def test_retrying_completion_record_does_not_rerun_or_duplicate(self):
        result = self.finish()
        before = self.api.status(self.project)
        with patch('subprocess.Popen') as start:
            self.assertEqual(result, self.finish())
        start.assert_not_called()
        self.assertEqual(before, self.api.status(self.project))

    def test_failed_record_publication_keeps_old_state_and_archive(self):
        before = self.api.status(self.project)
        payload = (self.archive / 'manifest.json').read_bytes()
        with patch.object(self.api.os, 'replace', side_effect=OSError('record write failed')):
            with self.assertRaises(OSError):
                self.finish()
        self.assertEqual(before, self.api.status(self.project))
        self.assertEqual(payload, (self.archive / 'manifest.json').read_bytes())

    def test_late_completion_preserves_current_state(self):
        self.stage()
        before = self.api.status(self.project)
        result = self.finish()
        self.assertEqual(self.finish(), result)
        self.assertEqual(self.status()['id'], result['id'])
        after = self.api.status(self.project)
        self.assertEqual(after['state'], before['state'])
        self.assertEqual(after['latest'], before['latest'])

    def test_save_error_does_not_adopt_an_old_valid_archive(self):
        result = self.finish(save_error='adapter save failed')
        self.assertEqual(result['save_status'], 'failed')
        self.assertIsNone(result['saved_gs'])
        with patch('subprocess.Popen') as start:
            with self.assertRaises(ValueError):
                self.gs.require_adopted_gs(self.project, request_id='gs-request', **self.binding)
        start.assert_not_called()

    def test_supplied_adoption_flags_do_not_enable_response(self):
        self.finish()
        root = self.project
        project = self.api._load(root)
        project['confirmations'].append({'kind': 'gs_adoption', 'approved': True,
                                         'proposal_id': self.binding['proposal_id']})
        self.api._save(root, project)
        with patch('subprocess.Popen') as start:
            with self.assertRaisesRegex(ValueError, 'adoption'):
                self.gs.require_adopted_gs(self.project, request_id='gs-request', **self.binding)
        start.assert_not_called()
        self.assertFalse(self.status()['human_adopted'])

    def test_lost_publication_ack_is_idempotent(self):
        original = self.api.os.replace
        def saved_then_error(source, target):
            original(source, target)
            raise OSError('acknowledgement lost')
        with patch.object(self.api.os, 'replace', side_effect=saved_then_error):
            with self.assertRaises(OSError):
                self.finish()
        before = self.api.status(self.project)
        self.finish()
        self.assertEqual(before, self.api.status(self.project))

    def test_replaying_old_failure_does_not_replace_later_saved_result(self):
        failed = self.finish(archive=None, archive_sha256=None, save_error='save failed')
        saved = self.finish()
        before = self.api.status(self.project)
        self.assertEqual(failed, self.finish(archive=None, archive_sha256=None, save_error='save failed'))
        self.assertEqual(self.status()['id'], saved['id'])
        self.assertEqual(before, self.api.status(self.project))

    def test_failure_followed_by_saved_record_keeps_both_without_releasing_budget(self):
        from salmonpy import research_attempts
        before = research_attempts.planned_attempts(self.project, **self.binding)['ledger']
        failed = self.finish(archive=None, archive_sha256=None, save_error='synthetic save failure')
        saved = self.finish()
        self.assertNotEqual(failed['id'], saved['id'])
        self.assertEqual(self.status()['state'], 'gs_adoption_pending')
        self.assertEqual(before, research_attempts.planned_attempts(self.project, **self.binding)['ledger'])


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(GSCompletionTests(name) for name in GSCompletionTests.__dict__
                              if name.startswith('test_'))
