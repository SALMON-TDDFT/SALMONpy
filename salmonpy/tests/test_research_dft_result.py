"""Connect DFT.run returns/pauses to saved-GS review without another SCF."""
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from test_research import ResearchFixture


class DFTResultFixture(ResearchFixture):
    def setUp(self):
        super().setUp(prepare_project=False)
        from salmonpy import research_gs, research_attempts
        self.assertTrue(hasattr(research_gs, 'record_dft_result'),
                        'DFT result connection is missing')
        from salmonpy.dft import DFT, Pseudopotential
        from salmonpy.fdtd import SalmonExecutable
        self.gs = research_gs
        self.project = self.root / 'dft-project'
        self.api.prepare(self.project, task_id='research_gs_workflow',
                         purpose='Real Python GS entry with a mocked external solver only.')
        staged = self.ready()
        self.binding = {'proposal_id': staged['id'], 'proposal_sha256': staged['sha256']}
        research_attempts.reserve_planned_attempt(self.project, request_id='dft-request',
                                                 case_id='reference', kind='initial', **self.binding)
        data = self.root / 'nonexecutable-solver-fixture.txt'
        data.write_bytes(b'Synthetic test metadata; never executed')
        self.engine = SalmonExecutable(data, hashlib.sha256(data.read_bytes()).hexdigest())
        self.model = DFT([14], np.eye(3)*10, [[0, 0, 0]],
                         [Pseudopotential(14, 2, '_rps.dat', b'20 .01 2 4\n')],
                         electrons=4, states=8, grid=(12,)*3, kmesh=(2,)*3)

    def run_gs_entry(self, converged=True, save_restart=True):
        from salmonpy.errors import SCFReviewRequired
        def fake_solver(*args, **kwargs):
            work = Path(kwargs['cwd'])
            residual = '1e-10' if converged else '1e-3'
            kwargs['stdout'].write('iter and int_x|rho_i(x)-rho_i-1(x)|dx/nelec = 1 0.1\nend SALMON\n')
            kwargs['stdout'].flush()
            (work/'gs_status.dat').write_text(
                f'SALMONPY_GS_V1\n{int(converged)} 3\n{residual} 1e-9 -1.25\nrho_dne\n', encoding='utf-8')
            (work/'gs_forces.dat').write_text('SALMONPY_FORCES_V1\n1\n0 0 0\n', encoding='utf-8')
            if save_restart:
                restart = work/'data_for_restart'
                restart.mkdir()
                for name in ('info.bin', 'occupation.bin', 'wfn.bin'):
                    (restart/name).write_bytes(b'synthetic restart placeholder')
            return SimpleNamespace(returncode=0)
        with patch('subprocess.run', side_effect=fake_solver) as launch, warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            try:
                result = self.model.run(self.engine, self.root/'gs-run', save_restart=save_restart)
            except SCFReviewRequired as pause:
                result = pause
        self.assertEqual(launch.call_count, 1)
        return result

    def finish(self, result):
        return self.gs.record_dft_result(self.project, result,
                                         output_directory=self.root/'final-diagnostics',
                                         material_id='synthetic-si', request_id='dft-request', **self.binding)


class DFTCompletionTests(DFTResultFixture):
    def setUp(self):
        super().setUp()
        # Exercise the actual CSV/JSON fallback without importing the renderer.
        # Restore this entry only, including a pre-existing None sentinel.
        key = 'matplotlib.figure'
        if key in sys.modules:
            self.addCleanup(sys.modules.__setitem__, key, sys.modules[key])
        else:
            self.addCleanup(sys.modules.pop, key, None)
        sys.modules[key] = None
        guard = warnings.catch_warnings()
        guard.__enter__()
        self.addCleanup(guard.__exit__, None, None, None)
        warnings.filterwarnings('ignore', message='SCF residual CSV saved; plot unavailable:',
                                category=UserWarning)

    def test_retry_exclusive_before_diagnostic_directory_creation(self):
        import os
        result = self.run_gs_entry()
        scope = dict(self.binding, request_id='dft-request')
        failure = self.gs.record_completion(self.project, **scope, converged=True, save_error='synthetic')
        with patch.dict(os.environ, CODEX_THREAD_ID='mock', CLAUDECODE=''):
            prefix = self.gs.resolution_prefix(self.api.status(self.project), failure['id'], 'retry-save')
            decision = self.gs.resolve_save_failure(self.project, **scope, completion_id=failure['id'],
                                                    decision='retry-save', reason='test', reply=prefix + 'test')
        scope.update(retry_id=decision['retry_id'], material_id='synthetic-si')
        original = result.research_record_data
        other = self.root / 'second-diagnostics'
        errors = []

        def overlap(*args, **kwargs):
            try:
                self.gs.record_dft_result(self.project, result, output_directory=other, **scope)
            except ValueError as error:
                errors.append(str(error))
            return original(*args, **kwargs)

        with patch.object(type(result), 'research_record_data', side_effect=overlap):
            outcome = self.gs.record_dft_result(self.project, result, output_directory=self.root / 'first', **scope)
        self.assertEqual(outcome['state'], 'gs_adoption_pending')
        self.assertTrue(errors and all('already claimed' in msg for msg in errors))
        self.assertFalse(other.exists())

    def test_chat_revalidates_dft_restart(self):
        from salmonpy import research_attempts, research_gs_review as review
        scope = dict(self.binding, request_id='dft-request')
        for state in ('started', 'completed'):
            research_attempts.record_planned_transition(self.project, **scope, state=state, reference='fixture')
        scope['completion_id'] = self.finish(self.run_gs_entry())['id']
        with patch.dict('os.environ', CODEX_THREAD_ID='dft-fixture', CLAUDECODE=''):
            reply = review.display_chat_review(self.project, **scope)['binding']['reply']
            review.record_chat_declaration(self.project, **scope, reply=reply)
            self.assertTrue(review.declaration_status(self.project, **scope)['current_gs_declaration'])

    def test_converged_return_saves_report_and_stops_before_response(self):
        result = self.run_gs_entry()
        with patch('subprocess.run') as run, patch('subprocess.Popen') as start:
            outcome = self.finish(result)
        run.assert_not_called()
        start.assert_not_called()
        self.assertEqual(outcome['state'], 'gs_adoption_pending')
        self.assertEqual(outcome['saved_gs']['schema'], 'salmonpy.gs/1')
        self.assertNotIn('residuals', outcome['missing_diagnostics'])
        self.assertIn('residual_plot', outcome['missing_diagnostics'])
        with self.assertRaises(ValueError):
            self.gs.require_adopted_gs(self.project, request_id='dft-request', **self.binding)

    def test_unconverged_pause_reuses_retained_result_without_rerun(self):
        from salmonpy.errors import SCFReviewRequired
        pause = self.run_gs_entry(converged=False)
        self.assertIsInstance(pause, SCFReviewRequired)
        with patch('subprocess.run') as run:
            outcome = self.finish(pause)
        run.assert_not_called()
        self.assertFalse(outcome['converged'])
        self.assertEqual(outcome['state'], 'gs_adoption_pending')

    def test_missing_restart_does_not_become_saved_gs(self):
        result = self.run_gs_entry(save_restart=False)
        outcome = self.finish(result)
        self.assertEqual(outcome['state'], 'gs_save_failed')
        self.assertIsNone(outcome['saved_gs'])

    def test_report_failure_retains_valid_restart_and_review_wait(self):
        from salmonpy.dft import GroundStateResult
        result = self.run_gs_entry()
        with patch.object(GroundStateResult, 'write_scf_report', side_effect=OSError('plot/report disk failure')):
            outcome = self.finish(result)
        self.assertEqual(outcome['save_status'], 'completed')
        self.assertEqual(outcome['diagnostics_status'], 'failed')
        self.assertEqual(outcome['state'], 'gs_adoption_pending')
        self.assertTrue((result.directory/'native/data_for_restart/wfn.bin').exists())

    def test_corrupt_returned_result_is_a_save_failure_not_a_new_scf(self):
        result = self.run_gs_entry()
        (result.directory/'native/data_for_restart/wfn.bin').write_bytes(b'corrupt')
        with patch('subprocess.run') as run:
            outcome = self.finish(result)
        run.assert_not_called()
        self.assertEqual(outcome['save_status'], 'failed')

    def test_failed_diagnostic_index_write_keeps_gs_and_does_not_restart(self):
        result = self.run_gs_entry()
        before = self.api.status(self.project)
        from salmonpy.dft import GroundStateResult
        with patch('salmonpy.outputs.save_research_record', side_effect=OSError('index write failed')), \
                patch('subprocess.run') as run:
            with self.assertRaises(OSError):
                self.finish(result)
        run.assert_not_called()
        self.assertEqual(before, self.api.status(self.project))
        self.assertTrue(GroundStateResult.open(result.directory).restart_saved)

    def test_unknown_result_type_is_not_a_compute_fallback(self):
        with patch('subprocess.run') as run, self.assertRaises(ValueError):
            self.finish(object())
        run.assert_not_called()
        self.assertFalse((self.root/'final-diagnostics').exists())

    def cli(self, *options):
        import contextlib
        import io
        from salmonpy.research import main
        output = io.StringIO()
        errors = io.StringIO()
        arguments = ['gs-record', str(self.project),
                     '--proposal', self.binding['proposal_id'],
                     '--sha256', self.binding['proposal_sha256'],
                     '--request', 'dft-request', *options]
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors), \
                patch('subprocess.run') as run, patch('subprocess.Popen') as start:
            code = main(arguments)
        run.assert_not_called()
        start.assert_not_called()
        return code, output.getvalue(), errors.getvalue()

    def test_cli_records_saved_result_directory_and_stops_for_review(self):
        import json
        result = self.run_gs_entry()
        code, output, _ = self.cli('--result', str(result.directory), '--material-id', 'synthetic-si',
                                   '--output', str(self.root / 'cli-diagnostics'))
        self.assertEqual(code, 0)
        outcome = json.loads(output)
        self.assertEqual(outcome['state'], 'gs_adoption_pending')
        self.assertEqual(outcome['storage_format'], 'dft-result')
        self.assertTrue(outcome['converged'])
        self.assertFalse(outcome['human_adopted'])
        self.assertFalse(outcome['execution_authorized'])
        self.assertNotIn('residuals', outcome['missing_diagnostics'])
        self.assertIn('residual_plot', outcome['missing_diagnostics'])
        status = self.gs.completion_status(self.project, request_id='dft-request', **self.binding)
        self.assertEqual(status['id'], outcome['id'])

    def test_cli_unconverged_result_is_recorded_without_rerun(self):
        import json
        self.run_gs_entry(converged=False)
        code, output, _ = self.cli('--result', str(self.root / 'gs-run'), '--material-id', 'synthetic-si',
                                   '--output', str(self.root / 'cli-diagnostics'))
        self.assertEqual(code, 0)
        outcome = json.loads(output)
        self.assertFalse(outcome['converged'])
        self.assertEqual(outcome['state'], 'gs_adoption_pending')

    def test_cli_corrupt_result_is_a_save_failure(self):
        import json
        result = self.run_gs_entry()
        (result.directory / 'native/data_for_restart/wfn.bin').write_bytes(b'corrupt')
        code, output, _ = self.cli('--result', str(result.directory), '--material-id', 'synthetic-si',
                                   '--output', str(self.root / 'cli-diagnostics'))
        self.assertEqual(code, 0)
        outcome = json.loads(output)
        self.assertEqual(outcome['state'], 'gs_save_failed')
        self.assertIsNone(outcome['saved_gs'])
        self.assertTrue(outcome['converged'])
        self.assertFalse((self.root / 'cli-diagnostics').exists())

    def test_cli_unreadable_result_or_bad_options_change_nothing(self):
        result = self.run_gs_entry()
        before = self.api.status(self.project)
        cases = (
            ('--result', str(self.root / 'missing'), '--material-id', 'm', '--output', str(self.root / 'd1')),
            ('--result', str(result.directory), '--output', str(self.root / 'd2')),
            ('--result', str(result.directory), '--material-id', 'm', '--output', str(self.root / 'd3'),
             '--converged', 'yes'),
            ('--archive', str(result.directory), '--converged', 'yes'),
            ('--save-error', 'disk full'),
            ('--save-error', 'disk full', '--converged', 'no', '--material-id', 'm'),
            ('--archive', str(result.directory), '--manifest-sha256', '0' * 64, '--converged', 'yes',
             '--diagnostics', str(self.root / 'record.json')),
        )
        for options in cases:
            with self.subTest(options=options):
                code, _, errors = self.cli(*options)
                self.assertEqual(code, 2)
                self.assertTrue(errors.strip())
                self.assertEqual(before, self.api.status(self.project))
        for name in ('d1', 'd2', 'd3'):
            self.assertFalse((self.root / name).exists())

    def test_cli_explicit_save_failure_and_unplanned_request(self):
        import json
        code, output, _ = self.cli('--save-error', 'scratch filesystem full', '--converged', 'no')
        self.assertEqual(code, 0)
        outcome = json.loads(output)
        self.assertEqual(outcome['state'], 'gs_save_failed')
        self.assertEqual(outcome['save_error'], 'scratch filesystem full')
        from salmonpy.research import main
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = main(['gs-record', str(self.project), '--proposal', self.binding['proposal_id'],
                         '--sha256', self.binding['proposal_sha256'], '--request', 'unplanned',
                         '--save-error', 'x', '--converged', 'no'])
        self.assertEqual(code, 2)


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(DFTCompletionTests(name) for name in DFTCompletionTests.__dict__
                              if name.startswith('test_'))
