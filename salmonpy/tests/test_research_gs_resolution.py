"""Synthetic GS storage failures only. No solver, launch or GS adoption."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import os
from unittest.mock import patch

from salmonpy import research_attempts as attempts, research_gs as gs
from salmonpy.errors import InputError
from test_research import ResearchFixture
from test_research_gs import fixture


class FailureDecisions(ResearchFixture):
    def setUp(self):
        super().setUp(prepare_project=False)
        thread = patch.dict(os.environ, CODEX_THREAD_ID='decision', CLAUDECODE='')
        thread.start()
        self.addCleanup(thread.stop)
        self.project = self.root / 'study'
        self.api.prepare(self.project, task_id='research_gs_workflow', purpose='synthetic only')
        original = self.ready()
        self.keys = dict(proposal_id=original['id'], proposal_sha256=original['sha256'],
                         request_id='past')
        attempts.reserve_planned_attempt(self.project, **self.keys, case_id='reference', kind='initial')
        for state in ('started', 'completed'):
            attempts.record_planned_transition(self.project, **self.keys, state=state, reference='fixture')
        self.failure = gs.record_completion(self.project, **self.keys, converged=False, save_error='disk full')
        self.args = dict(self.keys, completion_id=self.failure['id'], reason='synthetic decision')

    def status(self):
        return self.api.status(self.project)

    def reply(self, choice):
        for action in self.status()['summary']['next_actions']:
            if action['action'] == 'resolve_gs_save' and choice in action['reply_prefixes']:
                return action['reply_prefixes'][choice] + self.args['reason']
        return None

    def resolve(self, choice):
        return gs.resolve_save_failure(self.project, **self.args, decision=choice, reply=self.reply(choice))

    def test_discard_historical_keeps_evidence_and_usage_and_requires_review(self):
        self.ready()
        self.api.display(self.project)
        old = self.status()
        action, = old['summary']['next_actions']
        self.assertEqual(action['action'], 'resolve_gs_save')
        self.assertIn(self.failure['id'], action['command'])
        reply = self.reply('discard')
        with patch('subprocess.Popen') as process, redirect_stdout(StringIO()) as out:
            self.assertEqual(self.api.main(['gs-resolve', str(self.project),
                '--proposal', self.keys['proposal_id'], '--sha256', self.keys['proposal_sha256'],
                '--request', 'past', '--completion', self.failure['id'], '--decision', 'discard',
                '--reason', self.args['reason'], '--reply', reply]), 0)
        process.assert_not_called()
        decision = json.loads(out.getvalue())
        self.assertFalse(decision['human_adopted'])
        self.assertFalse(decision['execution_authorized'])
        self.assertEqual(gs.resolve_save_failure(self.project, **self.args, decision='discard', reply=reply), decision)
        self.assertRaises(InputError, self.resolve, 'stop')
        new = self.status()
        self.assertEqual(old['attempts'], new['attempts'])
        self.assertEqual(new['attempt_budget']['initial']['used'], 1)
        self.assertEqual(new['summary']['next_actions'][0]['action'], 'display')
        self.assertEqual(new['proposals'][self.keys['proposal_id']]['gs_completions']
                         [self.failure['id']], self.failure)
        self.assertFalse(new['current_confirmation'])

    def test_stop_closes_only_failed_stage(self):
        self.resolve('stop')
        self.api.display(self.project)
        self.assertTrue(self.status()['summary']['attention'])
        self.assertEqual(self.status()['summary']['next_actions'], [])
        self.ready()
        self.api.display(self.project)
        self.assertEqual(self.status()['summary']['next_actions'][0]['action'], 'confirm_in_chat')

    def test_late_failure_discard_does_not_reopen_stopped_proposal(self):
        self.resolve('stop')
        late = gs.record_completion(self.project, **self.keys, converged=False, save_error='late error')
        self.args['completion_id'] = late['id']
        self.resolve('discard')
        self.api.display(self.project)
        summary = self.status()['summary']
        self.assertTrue(any('GS proposal stopped' in msg for msg in summary['attention']))
        self.assertEqual(summary['next_actions'], [])

    def test_retry_requires_evidence_and_never_adopts(self):
        from salmonpy.gs_archive import save_ground_state
        retry = self.resolve('retry-save')
        self.assertTrue(self.status()['summary']['attention'])
        path = self.root / 'synthetic'
        save_ground_state(path, orbital_block=3, **fixture())
        digest = hashlib.sha256((path / 'manifest.json').read_bytes()).hexdigest()
        gs.record_completion(self.project, **self.keys, archive=path, archive_sha256=digest, converged=True,
                             retry_id=retry['retry_id'])
        summary = self.status()['summary']
        self.assertEqual(summary['next_actions'][0]['action'], 'gs-declare')
        self.assertFalse(summary['gs_saves'][0]['current_manual_declaration'])
        self.assertRaises(InputError, self.resolve, 'discard')

    def test_wrong_binding_or_superseded_failure_does_not_clear_stop(self):
        for key in ('proposal_sha256', 'completion_id', 'request_id', 'reason'):
            with self.subTest(key=key), self.assertRaises(InputError):
                gs.resolve_save_failure(self.project, **dict(self.args, **{key: ''}), decision='discard')
        self.assertRaises(InputError, self.resolve, 'adopt')
        retry = self.resolve('retry-save')
        gs.record_completion(self.project, **self.keys, converged=False, save_error='still full',
                             retry_id=retry['retry_id'])
        self.assertRaises(InputError, self.resolve, 'discard')
        self.assertTrue(self.status()['summary']['attention'])

    def test_exact_reply_required_and_bound_to_thread_decision_and_generation(self):
        reply = self.reply('discard')
        for wrong in (None, 'OK', self.reply('stop'), reply + ' changed'):
            with self.assertRaises(InputError):
                gs.resolve_save_failure(self.project, **self.args, decision='discard', reply=wrong)
        for thread in ('other', ''):
            with patch.dict(os.environ, CODEX_THREAD_ID=thread), self.assertRaises(InputError):
                gs.resolve_save_failure(self.project, **self.args, decision='discard', reply=reply)
        self.resolve('retry-save')
        with self.assertRaises(InputError):
            gs.resolve_save_failure(self.project, **self.args, decision='discard', reply=reply)
        self.assertTrue(self.status()['summary']['attention'])

    def test_pending_success_survives_late_failure_and_discard(self):
        from salmonpy.gs_archive import save_ground_state
        from salmonpy.research_gs_review import prepare_review
        path = self.root / 'saved'
        save_ground_state(path, orbital_block=3, **fixture())
        digest = hashlib.sha256((path / 'manifest.json').read_bytes()).hexdigest()
        ids = [gs.record_completion(self.project, **self.keys, archive=path, archive_sha256=digest,
                                    converged=flag)['id'] for flag in (True, False)]
        late = gs.record_completion(self.project, **self.keys, converged=False, save_error='late')
        self.args['completion_id'] = late['id']
        self.ready()
        self.resolve('discard')
        actions = self.status()['summary']['next_actions']
        self.assertEqual([a['action'] for a in actions], ['gs-declare'] * 2)
        for identifier in ids:
            self.assertTrue(any('--completion ' + identifier in a['command'] for a in actions))
            packet = prepare_review(self.project, **self.keys, completion_id=identifier)
            self.assertEqual(packet['completion']['id'], identifier)
        with self.assertRaises(InputError):
            prepare_review(self.project, **self.keys, completion_id=late['id'])

    def archive_args(self):
        from salmonpy.gs_archive import save_ground_state
        path = self.root / 'archive'
        save_ground_state(path, orbital_block=3, **fixture())
        digest = hashlib.sha256((path / 'manifest.json').read_bytes()).hexdigest()
        return dict(self.keys, archive=path, archive_sha256=digest, converged=True)

    def test_exclude_only_unavailable_success_recheck_and_keep_budget(self):
        from salmonpy.research_gs_review import prepare_review
        args = self.archive_args()
        saved = gs.record_completion(self.project, **args)
        self.ready()
        manifest = args['archive'] / 'manifest.json'
        raw = manifest.read_bytes()
        manifest.write_bytes(raw + b' ')
        before = self.status()
        action, = before['summary']['next_actions']
        self.assertEqual(action['action'], 'exclude_unavailable_gs')
        self.assertIn('manifest', action['reason'])
        reason = 'corrupt synthetic file'
        binding = dict(self.keys, completion_id=saved['id'], reason=reason)
        reply = action['reply_prefixes']['exclude'] + reason
        with self.assertRaises(InputError):
            gs.exclude_unavailable(self.project, **binding, reply='OK')
        manifest.write_bytes(raw)
        with self.assertRaises(InputError):
            gs.exclude_unavailable(self.project, **binding, reply=reply)
        manifest.write_bytes(raw + b' ')
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(self.api.main(['gs-resolve', str(self.project),
                '--proposal', self.keys['proposal_id'], '--sha256', self.keys['proposal_sha256'],
                '--request', 'past', '--completion', saved['id'], '--decision', 'exclude',
                '--reason', reason, '--reply', reply]), 0)
        self.assertFalse(json.loads(output.getvalue())['human_adopted'])
        ledger = self.project / 'research.json'
        original = ledger.read_bytes()
        for missing in (False, True):
            if missing:
                manifest.rename(manifest.with_suffix('.moved'))
            with redirect_stdout(StringIO()) as fetched:
                self.assertEqual(self.api.main(['gs-fetch', str(self.project),
                    '--proposal', self.keys['proposal_id'], '--sha256', self.keys['proposal_sha256'],
                    '--request', 'past', '--completion', saved['id']]), 0)
            result = json.loads(fetched.getvalue())
            self.assertEqual(result['state'], 'excluded')
            self.assertEqual(result['recorded_state'], 'gs_adoption_pending')
            self.assertFalse(result['eligible_for_adoption'])
            self.assertFalse(result['archive_revalidated_on_read'])
            self.assertEqual(result['exclusion']['reason'], reason)
            self.assertEqual(ledger.read_bytes(), original)
        manifest.with_suffix('.moved').rename(manifest)
        manifest.write_bytes(raw)
        generation = self.status()['generation']
        replay = gs.record_completion(self.project, **args)
        self.assertEqual(replay['id'], saved['id'])
        self.assertEqual(replay['state'], 'excluded')
        self.assertEqual(replay['recorded_state'], 'gs_adoption_pending')
        self.assertTrue(replay['excluded'] and replay['replayed'])
        self.assertFalse(replay['eligible_for_adoption'])
        after = self.status()
        self.assertEqual(after['generation'], generation)
        self.assertEqual(before['attempts'], after['attempts'])
        self.assertEqual(before['attempt_budget'], after['attempt_budget'])
        self.assertEqual(after['proposals'][self.keys['proposal_id']]['gs_completions'][saved['id']], saved)
        self.assertEqual(after['summary']['next_actions'][0]['action'], 'display')
        with self.assertRaisesRegex(InputError, 'excluded'):
            prepare_review(self.project, **self.keys, completion_id=saved['id'])

    def test_retry_same_bytes_distinct_from_replay(self):
        args = self.archive_args()
        original = gs.record_completion(self.project, **args)
        failure = gs.record_completion(self.project, **self.keys, converged=False, save_error='late')
        self.args['completion_id'] = failure['id']
        retry = self.resolve('retry-save')['retry_id']
        before = self.status()
        self.assertEqual(gs.record_completion(self.project, **args), original)
        self.assertEqual(self.status()['generation'], before['generation'])
        self.assertTrue(self.status()['summary']['attention'])
        with self.assertRaises(InputError):
            gs.record_completion(self.project, **args, retry_id='wrong')
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(self.api.main(['gs-record', str(self.project),
                '--proposal', self.keys['proposal_id'], '--sha256', self.keys['proposal_sha256'],
                '--request', 'past', '--archive', str(args['archive']), '--converged', 'yes',
                '--manifest-sha256', args['archive_sha256'], '--retry-id', retry]), 0)
        new = json.loads(out.getvalue())
        self.assertNotEqual(original['id'], new['id'])
        self.assertEqual(original['saved_gs'], new['saved_gs'])
        self.assertEqual(gs.record_completion(self.project, **args, retry_id=retry), new)
        with self.assertRaises(InputError):
            gs.record_completion(self.project, **dict(args, converged=False), retry_id=retry)
        after = self.status()
        self.assertEqual(after['attempts'], before['attempts'])
        self.assertFalse(after['summary']['attention'])
        self.assertEqual(after['proposals'][self.keys['proposal_id']]['gs_completion_latest']['past'], new['id'])
        self.assertEqual([a['action'] for a in after['summary']['next_actions']], ['gs-declare'] * 2)

    def test_superseded_retry_cannot_close_new_request(self):
        first = self.resolve('retry-save')['retry_id']
        second = self.resolve('retry-save')['retry_id']
        self.assertNotEqual(first, second)
        args = self.archive_args()
        before = self.status()
        for token in (None, first):
            with self.assertRaisesRegex(InputError, 'current GS retry ID'):
                gs.record_completion(self.project, **args, retry_id=token)
        self.assertEqual(self.status()['generation'], before['generation'])
        result = gs.record_completion(self.project, **args, retry_id=second)
        self.assertEqual(result['state'], 'gs_adoption_pending')
        self.assertEqual(self.status()['attempts'], before['attempts'])

    def test_interrupted_writer_requires_fresh_chat_and_new_retry(self):
        import subprocess
        import sys
        retry = self.resolve('retry-save')['retry_id']
        before = self.status()
        target = self.root / 'interrupted'
        # Exit without unwinding the writer context. No solver or GS output.
        script = '''
from pathlib import Path
import os, sys
from salmonpy import research_gs as gs
root, proposal, sha, request, retry, target = sys.argv[1:]
with gs._retry_write(Path(root), proposal, sha, request, retry, Path(target)):
    os._exit(37)
'''
        proc = subprocess.run([sys.executable, '-B', '-c', script, str(self.project),
                               self.keys['proposal_id'], self.keys['proposal_sha256'], 'past',
                               retry, str(target)], timeout=15)
        self.assertEqual(proc.returncode, 37)
        guard = self.project / '.gs-writers.lock'
        moved = self.project / 'guard-aside'
        guard.rename(moved)
        self.assertNotIn('interruption_prefix', self.status()['summary']['next_actions'][0])
        self.assertFalse(guard.exists())
        moved.rename(guard)
        action = self.status()['summary']['next_actions'][0]
        self.assertEqual(action['retry_state'], 'saving')
        self.assertEqual(action['target'], str(target))
        reason = 'synthetic writer exited and target checked'
        reply = action['interruption_prefix'] + reason
        binding = dict(self.keys, completion_id=self.failure['id'], retry_id=retry, reason=reason)
        with gs._writer_guard(self.project, recovery=False):
            self.assertNotIn('interruption_command', self.status()['summary']['next_actions'][0])
            with self.assertRaisesRegex(InputError, 'still active'):
                gs.resolve_interrupted(self.project, **binding, reply=reply)
        state = self.status()
        claim = state['proposals'][self.keys['proposal_id']]['gs_retry_writes'][retry]
        legacy = [state['project_id'], state['generation'], self.failure['id'], retry,
                  claim['owner_sha256'], claim['target'], self.api._conversation_digest()]
        old_code = self.api._digest(self.api._bytes(legacy))[:24]
        old_reply = 'WRITER-STOPPED TARGET-CHECKED ' + old_code + ' ' + reason
        for wrong in ('OK', '', reply + ' changed', old_reply):
            with self.assertRaises(InputError):
                gs.resolve_interrupted(self.project, **binding, reply=wrong)
        with patch.dict(os.environ, CODEX_THREAD_ID='other'), self.assertRaises(InputError):
            gs.resolve_interrupted(self.project, **binding, reply=reply)
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(self.api.main(['gs-interrupted', str(self.project),
                '--proposal', self.keys['proposal_id'], '--sha256', self.keys['proposal_sha256'],
                '--request', 'past', '--completion', self.failure['id'], '--retry-id', retry,
                '--reason', reason, '--reply', reply]), 0)
        self.assertEqual(json.loads(output.getvalue())['state'], 'unknown')
        with self.assertRaises(InputError):
            gs.resolve_interrupted(self.project, **binding, reply=reply)
        with self.assertRaises(InputError):
            gs.record_completion(self.project, **self.keys, retry_id=retry, converged=True, save_error='late')
        new = self.resolve('retry-save')['retry_id']
        self.assertNotEqual(new, retry)
        with self.assertRaises(InputError):
            gs.record_completion(self.project, **self.keys, retry_id=retry, converged=True, save_error='late')
        after = self.status()
        self.assertEqual(before['attempts'], after['attempts'])
        self.assertEqual(before['attempt_budget'], after['attempt_budget'])
        record = after['proposals'][self.keys['proposal_id']]
        self.assertEqual(record['gs_completions'][self.failure['id']], self.failure)
        self.assertEqual(record['gs_retry_writes'][retry]['state'], 'unknown')
        self.assertFalse(target.exists())

    def test_fetch_checks_original_input_snapshot(self):
        snapshot = self.project / 'proposals' / self.keys['proposal_id'] / 'input.json'
        self.assertTrue(snapshot.is_file())
        snapshot.write_bytes(b'changed synthetic input')
        with self.assertRaisesRegex(InputError, 'snapshot checksum mismatch'):
            gs.completion_status(self.project, **self.keys, completion_id=self.failure['id'])

    def test_fetch_rejects_missing_original_snapshot(self):
        snapshot = self.project / 'proposals' / self.keys['proposal_id'] / 'input.json'
        snapshot.rename(snapshot.with_suffix('.moved'))
        with self.assertRaisesRegex(InputError, 'missing proposal snapshot'):
            gs.completion_status(self.project, **self.keys, completion_id=self.failure['id'])
