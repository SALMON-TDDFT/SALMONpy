"""Synthetic retained-state IO; no native solver or material calculation."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from test_research import ResearchTests


class SerialComm:
    rank = 0
    size = 1

    def allgather(self, value):
        return [value]

    def bcast(self, value, root=0):
        return value


class NativeCompletionTests(ResearchTests):
    def setUp(self):
        super().setUp(prepare_project=False)
        from salmonpy import research_gs, research_attempts
        self.assertTrue(hasattr(research_gs, 'record_native_state'),
                        'retained internal-MPI GS completion connection is missing')
        from salmonpy.native_gs import NativeGSState
        self.gs = research_gs
        self.project = self.root / 'native-project'
        self.api.prepare(self.project, task_id='research_gs_workflow', purpose='Synthetic retained GS IO only.')
        staged = self.ready()
        self.binding = {'proposal_id': staged['id'], 'proposal_sha256': staged['sha256']}
        research_attempts.reserve_planned_attempt(self.project, request_id='native-request',
                                                 case_id='reference', kind='initial', **self.binding)
        self.state = NativeGSState.__new__(NativeGSState)
        self.state.session = SimpleNamespace(comm=SerialComm(), backend=SimpleNamespace(
            sha256='a'*64, decomposition=(1, 1, 1, 1, 1)))
        self.state._input_text = 'synthetic fixture only'
        self.state._assets = ()
        self.state._material_id = 'synthetic'
        self.output = self.root / 'native-output'
        self.converged = True

    def fake_save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True)
        data = b'Synthetic SCF rank bytes; never restored'
        (directory/'rank-00000000.bin').write_bytes(data)
        record = {
            'schema': 'salmonpy.native-scf-disk/1',
            'runtime_sha256': 'a'*64, 'decomposition': [1]*5, 'ranks': 1,
            'input_text': self.state._input_text, 'material_id': 'synthetic', 'assets': {},
            'files': [{'name': 'rank-00000000.bin', 'bytes': len(data),
                       'sha256': hashlib.sha256(data).hexdigest()}],
        }
        (directory/'manifest.json').write_text(json.dumps(record), encoding='utf-8')
        diagnostic = directory/'diagnostics'
        diagnostic.mkdir()
        (diagnostic/'residuals.csv').write_text('iteration,residual\n1,0.1\n', encoding='utf-8')
        return directory

    def finish(self, result=None, save=None):
        from salmonpy.native_gs import NativeGSState
        from unittest.mock import PropertyMock
        with patch.object(NativeGSState, 'save_scf', side_effect=save or self.fake_save) as writer, \
                patch.object(NativeGSState, 'info', new_callable=PropertyMock,
                             return_value=SimpleNamespace(converged=self.converged)), \
                patch.object(NativeGSState, 'continue_scf') as scf, \
                patch.object(NativeGSState, 'tddft_model') as response:
            value = self.gs.record_native_state(
                self.project, self.state if result is None else result,
                output_directory=self.output, request_id='native-request', **self.binding)
        scf.assert_not_called()
        response.assert_not_called()
        self.assertEqual(writer.call_count, 1)
        return value

    def test_saved_state_waits_for_adoption_and_reuses_existing_diagnostics(self):
        value = self.finish()
        self.assertEqual(value['state'], 'gs_adoption_pending')
        self.assertEqual(value['saved_gs']['schema'], 'salmonpy.native-scf-disk/1')
        self.assertEqual(value['missing_diagnostics'], ['residual_plot'])
        with self.assertRaises(ValueError):
            self.gs.require_adopted_gs(self.project, request_id='native-request', **self.binding)

    def test_native_chat_checks_every_rank_before_and_after_recording(self):
        from salmonpy import research_attempts, research_gs_review as review
        scope = dict(self.binding, request_id='native-request')
        for state in ('started', 'completed'):
            research_attempts.record_planned_transition(self.project, **scope, state=state, reference='fixture')
        scope['completion_id'] = self.finish()['id']
        path = self.output / 'rank-00000000.bin'
        original = path.read_bytes()
        with patch.dict('os.environ', CODEX_THREAD_ID='native-fixture', CLAUDECODE=''):
            shown = review.display_chat_review(self.project, **scope)
            reply = shown['binding']['reply']
            path.write_bytes(b'x' * len(original))
            with self.assertRaisesRegex(ValueError, 'rank file'):
                review.record_chat_declaration(self.project, **scope, reply=reply)
            path.write_bytes(original)
            review.record_chat_declaration(self.project, **scope, reply=reply)
            self.assertTrue(review.declaration_status(self.project, **scope)['current_gs_declaration'])
            path.rename(self.output / 'missing.bin')
            self.assertFalse(review.declaration_status(self.project, **scope)['current_gs_declaration'])

    def test_native_chat_rank_inventory(self):
        from salmonpy import research_gs_review as review
        saved = self.finish()['saved_gs']
        manifest = self.output / 'manifest.json'
        data = json.loads(manifest.read_text(encoding='utf-8'))
        second = self.output / 'rank-00000001.bin'
        second.write_bytes((self.output / 'rank-00000000.bin').read_bytes())
        data.update(ranks=2, decomposition=[1, 2, 1, 1, 1])
        data['files'].append(dict(data['files'][0], name=second.name))

        def check(value):
            raw = json.dumps(value).encode()
            manifest.write_bytes(raw)
            review._check_native_archive(dict(saved, manifest_sha256=hashlib.sha256(raw).hexdigest()))

        check(data)
        for bad in (dict(data, schema='wrong'), dict(data, ranks=True),
                    dict(data, files=data['files'][:1]), dict(data, files=data['files'][:1]*2)):
            with self.assertRaises(ValueError):
                check(bad)
        second.write_bytes(b'x' * second.stat().st_size)
        with self.assertRaisesRegex(ValueError, 'rank-00000001'):
            check(data)

    def test_unconverged_state_stays_available_for_human_choice(self):
        self.converged = False
        value = self.finish()
        self.assertFalse(value['converged'])
        self.assertEqual(value['state'], 'gs_adoption_pending')

    def test_save_failure_is_recorded_without_closing_or_recomputing(self):
        value = self.finish(save=OSError('checkpoint disk failure'))
        self.assertEqual(value['state'], 'gs_save_failed')
        self.assertIn('checkpoint disk failure', value['save_error'])

    def test_corrupt_rank_bytes_are_not_a_successful_save(self):
        def corrupt(directory):
            self.fake_save(directory)
            (directory/'rank-00000000.bin').write_bytes(b'corrupt')
        value = self.finish(save=corrupt)
        self.assertEqual(value['state'], 'gs_save_failed')

    def test_missing_diagnostics_does_not_discard_saved_state(self):
        def no_report(directory):
            self.fake_save(directory)
            (directory/'diagnostics/residuals.csv').unlink()
        value = self.finish(save=no_report)
        self.assertEqual(value['state'], 'gs_adoption_pending')
        self.assertEqual(value['missing_diagnostics'], ['residuals', 'residual_plot'])

    def retry_scope(self):
        import os
        thread = patch.dict(os.environ, CODEX_THREAD_ID='mock-thread', CLAUDECODE='')
        thread.start()
        self.addCleanup(thread.stop)
        scope = dict(self.binding, request_id='native-request')
        from salmonpy.research_attempts import record_planned_transition
        for state in ('started', 'completed'):
            record_planned_transition(self.project, **scope, state=state, reference='synthetic fixture')
        failed = self.gs.record_completion(self.project, **scope, converged=True, save_error='synthetic')
        action = self.api.status(self.project)['summary']['next_actions'][0]
        reply = action['reply_prefixes']['retry-save'] + 'test'
        decision = self.gs.resolve_save_failure(self.project, **scope, completion_id=failed['id'],
                                                decision='retry-save', reason='test', reply=reply)
        return dict(scope, retry_id=decision['retry_id'])

    def test_concurrent_retry_writes_once(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from unittest.mock import PropertyMock
        from salmonpy.native_gs import NativeGSState
        scope = self.retry_scope()
        before = self.api.status(self.project)
        entered, release = Event(), Event()
        other = self.root / 'second-output'

        def blocked(path):
            entered.set()
            if not release.wait(10):
                raise RuntimeError('test timeout')
            return self.fake_save(path)

        with patch.object(NativeGSState, 'save_scf', side_effect=blocked) as writer, patch.object(
                NativeGSState, 'info', new_callable=PropertyMock, return_value=SimpleNamespace(converged=True)), \
                ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(self.gs.record_native_state, self.project, self.state,
                               output_directory=self.output, **scope)
            try:
                self.assertTrue(entered.wait(5))
                action = self.api.status(self.project)['summary']['next_actions'][0]
                self.assertEqual(action['retry_state'], 'saving')
                self.assertIsNone(action['command'])
                self.assertNotIn('interruption_prefix', action)
                self.assertNotIn('interruption_command', action)
                failure = self.api.status(self.project)['proposals'][scope['proposal_id']][
                    'gs_completion_latest'][scope['request_id']]
                with self.assertRaisesRegex(ValueError, 'still active'):
                    self.gs.resolve_interrupted(self.project, **scope, completion_id=failure,
                                                reason='test', reply='unavailable')
                with self.assertRaisesRegex(ValueError, 'already claimed'):
                    self.gs.record_native_state(self.project, self.state, output_directory=other, **scope)
                with self.assertRaisesRegex(ValueError, 'already claimed'):
                    self.gs.record_completion(self.project, **scope, converged=True, save_error='racing')
            finally:
                release.set()
            result = task.result(timeout=5)
            writer.assert_called_once()
        self.assertFalse(other.exists())
        after = self.api.status(self.project)
        claim = after['proposals'][scope['proposal_id']]['gs_retry_writes'][scope['retry_id']]
        self.assertEqual((claim['state'], claim['completion_id']), ('completed', result['id']))
        self.assertEqual(before['attempts'], after['attempts'])
        self.assertEqual(before['attempt_budget'], after['attempt_budget'])

    def test_unknown_retry_outcome_prevents_second_write(self):
        from unittest.mock import PropertyMock
        from salmonpy.native_gs import NativeGSState
        scope = self.retry_scope()
        with patch.object(NativeGSState, 'save_scf', side_effect=self.fake_save) as writer, patch.object(
                NativeGSState, 'info', new_callable=PropertyMock, return_value=SimpleNamespace(converged=True)), \
                patch('salmonpy.outputs.save_research_record', side_effect=OSError('index failure')):
            with self.assertRaisesRegex(ValueError, 'index failure'):
                self.gs.record_native_state(self.project, self.state, output_directory=self.output, **scope)
            action = self.api.status(self.project)['summary']['next_actions'][0]
            self.assertEqual(action['retry_state'], 'unknown')
            with self.assertRaisesRegex(ValueError, 'already claimed'):
                self.gs.record_native_state(self.project, self.state, output_directory=self.root / 'other', **scope)
            writer.assert_called_once()
        self.assertTrue((self.output / 'manifest.json').is_file())

    def test_unrequested_retry_rejected_before_any_save(self):
        from salmonpy.native_gs import NativeGSState
        with patch.object(NativeGSState, 'save_scf') as save, self.assertRaisesRegex(ValueError, 'retry'):
            self.gs.record_native_state(self.project, self.state, output_directory=self.output,
                                        request_id='native-request', retry_id='obsolete', **self.binding)
        save.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_unknown_request_rejected_before_any_save(self):
        from salmonpy.native_gs import NativeGSState
        with patch.object(NativeGSState, 'save_scf') as save, self.assertRaises(ValueError):
            self.gs.record_native_state(self.project, self.state, output_directory=self.output,
                                         request_id='unknown', **self.binding)
        save.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_existing_output_is_rejected_without_touching_saved_files(self):
        from salmonpy.native_gs import NativeGSState
        self.output.mkdir()
        sentinel = self.output/'keep.txt'
        sentinel.write_bytes(b'original checkpoint')
        with patch.object(NativeGSState, 'save_scf') as save, self.assertRaises(ValueError):
            self.gs.record_native_state(self.project, self.state, output_directory=self.output,
                                         request_id='native-request', **self.binding)
        save.assert_not_called()
        self.assertEqual(list(self.output.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_bytes(), b'original checkpoint')

    def test_unconverged_exception_keeps_its_owner(self):
        from salmonpy.errors import SCFReviewRequired
        self.converged = False
        pause = SCFReviewRequired(self.state, self.root)
        value = self.finish(result=pause)
        self.assertFalse(value['converged'])
        self.assertIs(pause.result, self.state)

    def test_index_write_failure_does_not_erase_checkpoint_or_change_project(self):
        before = self.api.status(self.project)
        with patch('salmonpy.outputs.save_research_record', side_effect=OSError('index disk failure')):
            with self.assertRaisesRegex(ValueError, 'publication failed'):
                self.finish()
        self.assertEqual(before, self.api.status(self.project))
        self.assertTrue((self.output/'manifest.json').is_file())
        self.assertTrue((self.output/'rank-00000000.bin').is_file())


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(NativeCompletionTests(name) for name in NativeCompletionTests.__dict__
                              if name.startswith('test_'))
