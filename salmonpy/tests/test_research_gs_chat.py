"""Saved GS and execution decisions are independent, including legacy projects."""
import json
import unittest
import os
import shlex
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import test_research_gs as fixtures
from test_research import proposal
from salmonpy import research_attempts as attempts, research_gs_review as review


class GSChatTests(fixtures.GSCompletionTests):
    def setUp(self):
        super().setUp()
        thread = patch.dict(os.environ, CODEX_THREAD_ID='gs-one', CLAUDECODE='')
        thread.start()
        self.addCleanup(thread.stop)
        self.scope = dict(self.binding, request_id='gs-request')

    def complete(self):
        for state in ('started', 'completed'):
            attempts.record_planned_transition(self.project, **self.scope, state=state, reference='synthetic')
        self.scope['completion_id'] = self.finish(request_id=self.scope['request_id'])['id']

    def display(self):
        return review.display_chat_review(self.project, **self.scope)['binding']['reply']

    def record(self, reply):
        return review.record_chat_declaration(self.project, **self.scope, reply=reply)

    def current(self):
        return review.declaration_status(self.project, **self.scope)['current_chat_declaration']

    def test_old_project_cli(self):
        self.complete()
        action = self.api.status(self.project)['summary']['next_actions'][0]
        self.assertEqual(action['action'], 'gs-declare')
        with redirect_stdout(StringIO()) as stream:
            self.assertEqual(self.api.main(shlex.split(action['gs-chat-display'])[3:]), 0)
        reply = json.loads(stream.getvalue())['binding']['reply']
        with redirect_stdout(StringIO()):
            self.assertEqual(self.api.main(shlex.split(action['gs-record-chat'])[3:-1]+[reply]), 0)
        self.assertTrue(self.current())
        summary = self.api.status(self.project)['summary']
        self.assertNotIn('gs-declare', [a['action'] for a in summary['next_actions']])
        self.assertTrue(summary['gs_saves'][0]['current_gs_declaration'])
        self.assertFalse(summary['gs_saves'][0]['current_manual_declaration'])
        self.assertFalse(summary['current_confirmation'])
        with self.assertRaises(ValueError):
            attempts.reserve_planned_attempt(self.project, request_id='rt', case_id='reference',
                                            kind='resume', require_confirmation=True, **self.binding)
        with self.assertRaises(ValueError):
            self.record(reply)

    def test_scope_and_evidence(self):
        self.complete()
        old = self.display()
        reply = self.display()
        for invalid in (old, reply+' ', '全条件のGSを採用します。', 'OK', 'RUN test'):
            with self.assertRaises(ValueError):
                self.record(invalid)
        with patch.dict(os.environ, CODEX_THREAD_ID='gs-two'), self.assertRaises(ValueError):
            self.record(reply)
        self.record(reply)
        with patch.dict(os.environ, CODEX_THREAD_ID='gs-two'):
            self.assertFalse(self.current())
        self.trace.write_bytes(b'changed')
        self.assertFalse(self.current())

    def test_unknown_launch(self):
        self.finish()
        with self.assertRaises(ValueError):
            self.display()

    def test_changed_archive(self):
        self.complete()
        reply = self.display()
        next(f for f in self.archive.rglob('*') if f.is_file() and f.name != 'manifest.json').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.record(reply)

    def test_tampered_record(self):
        self.complete()
        self.record(self.display())
        with self.api._locked(self.project) as (root, project):
            project['gs_chat_declarations']['gs-request']['event']['binding']['reply'] = 'OK'
            self.api._save(root, project)
        self.assertFalse(self.current())

    def test_new_proposal_invalidates_reply(self):
        self.complete()
        reply = self.display()
        self.stage()
        with self.assertRaises(ValueError):
            self.record(reply)

    def test_historical_save_and_separate_rt_review(self):
        self.complete()
        rt = self.stage(dict(proposal(), endpoint='Synthetic RT reservation only'))
        self.api.inspect(self.project)

        def reserve():
            return attempts.reserve_planned_attempt(
                self.project, proposal_id=rt['id'], proposal_sha256=rt['sha256'],
                request_id='rt', case_id='reference', kind='initial', require_confirmation=True)

        with self.assertRaises(ValueError):
            reserve()
        self.record(self.display())
        self.assertTrue(self.current())
        with self.assertRaises(ValueError):
            reserve()
        self.api.display(self.project)
        run = self.api.status(self.project)['summary']['next_actions'][0]
        self.assertEqual(run['action'], 'confirm_in_chat')
        self.api.record_chat(self.project, reply=run['reply'])
        with patch.dict(os.environ, CODEX_THREAD_ID='other'), self.assertRaises(ValueError):
            reserve()
        self.assertTrue(reserve()['reservation_created'])

    def test_independent_receipt_kind(self):
        plan = self.stage(dict(proposal(), require_host_receipt=True, endpoint='Strict GS'))
        self.api.inspect(self.project)
        for step in ('started', 'completed'):
            attempts.record_planned_transition(self.project, **self.scope, state=step, reference='stub')
        self.binding = dict(proposal_id=plan['id'], proposal_sha256=plan['sha256'])
        self.scope = dict(self.binding, request_id='strict-gs')
        attempts.reserve_planned_attempt(self.project, **self.scope, case_id='reference', kind='initial')
        self.complete()
        binding = review.display_chat_review(self.project, **self.scope)['binding']
        event = dict(origin='human', kind='confirm_run', binding=binding, event_id='fixture')
        with patch.object(self.api, '_read_host_event', side_effect=lambda name: self.api._bytes(event)):
            with self.assertRaises(ValueError):
                self.record(binding['reply'])
            event['kind'] = 'adopt_gs'
            self.record(binding['reply'])
            self.assertTrue(self.current())
            event['event_id'] = 'other'
            self.assertFalse(self.current())

    def test_incomplete_display_and_invalid_container_fail_closed(self):
        from salmonpy import research_review
        self.complete()
        reply = self.display()
        with self.api._locked(self.project) as (root, project):
            project['gs_chat_displays']['gs-request'] = research_review._envelope({})
            self.api._save(root, project)
        with self.assertRaisesRegex(ValueError, 'display scope'):
            self.record(reply)
        self.record(self.display())
        with self.api._locked(self.project) as (root, project):
            project['gs_chat_declarations'] = []
            self.api._save(root, project)
        self.assertFalse(self.current())
        self.assertEqual(self.api.status(self.project)['summary']['next_actions'][0]['action'], 'gs-declare')

    def test_no_thread(self):
        self.complete()
        with patch.dict(os.environ, CODEX_THREAD_ID=''), self.assertRaises(ValueError):
            self.display()


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(GSChatTests(name) for name in GSChatTests.__dict__ if name.startswith('test_'))
