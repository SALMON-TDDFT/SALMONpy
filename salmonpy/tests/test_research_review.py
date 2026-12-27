"""Host event matching must never substitute for verified human provenance."""
import copy
from io import StringIO
import importlib.util
import shutil
import unittest
from unittest.mock import patch

from test_research import ResearchTests


class HostReviewTests(ResearchTests):
    def setUp(self):
        super().setUp()
        self.assertIsNotNone(importlib.util.find_spec('salmonpy.research_review'),
                             'host review matching is missing')
        from salmonpy import research_review
        self.review = research_review
        self.ready()
        self.packet = self.api.display(self.project)
        self.presentation = {
            'host': 'codex',
            'conversation_id': 'conversation-a',
            'event_id': 'display-a',
            'complete': True,
            'packet': self.packet,
        }
        self.confirmation = {
            'host': 'codex',
            'conversation_id': 'conversation-a',
            'event_id': 'decision-a',
            'reply_to': 'display-a',
            'kind': 'execute',
            'proposal_id': self.packet['proposal_id'],
            'packet_sha256': self.packet['packet_sha256'],
            'origin': 'human',
            'text': 'CONFIRM ' + self.packet['proposal_id'] + ' ' + self.packet['packet_sha256'],
        }

    def present(self, event=None):
        return self.review.record_host_presentation(self.project,
                                                   self.presentation if event is None else event)

    def confirm(self, event=None):
        return self.review.record_host_confirmation(self.project,
                                                   self.confirmation if event is None else event)

    def test_both_host_labels_match_but_never_prove_human_or_execution(self):
        for host in ('codex', 'claude'):
            with self.subTest(host=host):
                self.presentation['host'] = host
                self.confirmation['host'] = host
                self.present()
                result = self.confirm()
                self.assertTrue(result['binding_matched'])
                self.assertFalse(result['human_source_verified'])
                self.assertFalse(result['execution_authorized'])
                self.assertEqual(result['mode'], 'unverified_host_review')
                state = self.api.status(self.project)
                self.assertFalse(state['human_approved'])
                self.assertEqual(state['confirmations'], [])

    def test_no_presentation_cannot_confirm(self):
        with self.assertRaisesRegex(ValueError, 'presentation'):
            self.confirm()

    def test_partial_display_is_not_a_presentation(self):
        self.presentation['complete'] = False
        with self.assertRaisesRegex(ValueError, 'complete'):
            self.present()

    def test_packet_generation_is_not_host_display(self):
        with patch.object(self.api, '_save') as save:
            with self.assertRaises(ValueError):
                self.confirm()
        save.assert_not_called()

    def test_general_continue_is_not_confirmation(self):
        self.present()
        with self.assertRaisesRegex(ValueError, 'phrase'):
            self.confirm({**self.confirmation, 'text': '進めて'})

    def test_nonhuman_origins_are_refused(self):
        self.present()
        for origin in ('automation', 'agent', 'unknown'):
            with self.subTest(origin=origin):
                with self.assertRaisesRegex(ValueError, 'origin'):
                    self.confirm({**self.confirmation, 'origin': origin})

    def test_different_conversation_reply_or_kind_is_refused(self):
        self.present()
        for key, value in (('conversation_id', 'other'), ('reply_to', 'old-display'),
                           ('host', 'claude'), ('kind', 'adopt_gs')):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    self.confirm({**self.confirmation, key: value})

    def test_new_proposal_does_not_inherit_display_or_confirmation(self):
        self.present()
        self.stage()
        self.api.inspect(self.project)
        self.api.display(self.project)
        with self.assertRaisesRegex(ValueError, 'proposal|packet'):
            self.confirm()
        self.assertFalse(self.review.review_status(self.project)['binding_matched'])

    def test_changed_display_invalidates_old_reply(self):
        self.present()
        self.present({**self.presentation, 'event_id': 'display-b'})
        with self.assertRaisesRegex(ValueError, 'reply'):
            self.confirm()

    def test_stale_audit_is_refused_before_recording(self):
        self.present()
        before = self.api.status(self.project)
        with patch.object(self.api, '_checker_identity', return_value={'changed': True}):
            with self.assertRaises(ValueError):
                self.confirm()
        self.assertEqual(before, self.api.status(self.project))

    def test_caller_cannot_assert_verified_origin(self):
        self.present()
        with self.assertRaisesRegex(ValueError, 'fields|verified'):
            self.confirm({**self.confirmation, 'human_source_verified': True})

    def test_idempotent_confirmation_does_not_append_or_republish(self):
        self.present()
        result = self.confirm()
        before = self.api.status(self.project)
        self.assertEqual(result, self.confirm())
        self.assertEqual(before, self.api.status(self.project))

    def test_failed_write_retains_previous_state(self):
        self.present()
        before = self.api.status(self.project)
        with patch.object(self.api.os, 'replace', side_effect=OSError('save failed')):
            with self.assertRaises(OSError):
                self.confirm()
        self.assertEqual(before, self.api.status(self.project))

    def test_execute_does_not_spawn_for_any_review_state(self):
        def refuse():
            with patch('subprocess.Popen') as launch, patch('sys.stderr', StringIO()):
                self.assertEqual(self.api.main(['execute', str(self.project)]), 2)
            launch.assert_not_called()
        refuse()
        self.present()
        refuse()
        self.confirm()
        refuse()
        self.stage()
        refuse()

    def test_old_display_event_cannot_replace_a_more_recent_one(self):
        self.present()
        self.present({**self.presentation, 'event_id': 'display-b'})
        before = self.api.status(self.project)
        with self.assertRaisesRegex(ValueError, 'replayed'):
            self.present()
        self.assertEqual(before, self.api.status(self.project))

    def test_copied_project_is_not_a_current_host_confirmation(self):
        self.present()
        self.confirm()
        copied = self.root / 'copy'
        shutil.copytree(self.project, copied)
        self.assertFalse(self.review.review_status(copied)['binding_matched'])
        with self.assertRaises(ValueError):
            self.review.record_host_confirmation(copied, self.confirmation)

    def test_raw_hook_name_and_prompt_are_not_human_proof(self):
        self.present()
        before = self.api.status(self.project)
        raw = {'hook_event_name': 'UserPromptSubmit',
               'session_id': 'conversation-a', 'prompt': self.confirmation['text']}
        with self.assertRaises(ValueError):
            self.confirm(raw)
        self.assertEqual(before, self.api.status(self.project))

    def test_save_acknowledgement_loss_is_idempotent(self):
        self.present()
        original = self.api.os.replace
        def committed_then_error(source, target):
            original(source, target)
            raise OSError('acknowledgement lost')
        with patch.object(self.api.os, 'replace', side_effect=committed_then_error):
            with self.assertRaises(OSError):
                self.confirm()
        before = self.api.status(self.project)
        self.confirm()
        self.assertEqual(before, self.api.status(self.project))

    def test_history_change_does_not_revoke_presented_scope(self):
        from salmonpy import research_attempts
        self.present()
        binding = {k: self.packet[k] for k in ('proposal_id', 'proposal_sha256')}
        research_attempts.reserve_planned_attempt(self.project, request_id='one',
                                                case_id='reference', kind='initial', **binding)
        refreshed = self.api.display(self.project)
        self.assertEqual(refreshed['launch_blockers'], ['unresolved_attempt:reference:reserved'])
        self.confirm()
        self.assertTrue(self.review.review_status(self.project)['binding_matched'])
        self.assertFalse(self.api.status(self.project)['human_approved'])

    def test_equivalent_reaudit_keeps_review_and_binds_new_reservation(self):
        from salmonpy import research_attempts
        self.present()
        self.confirm()
        before = self.api.status(self.project)
        with patch.object(self.api, '_checker_identity', return_value={'changed': True}):
            self.assertFalse(self.review.review_status(self.project)['binding_matched'])
            report = self.api.inspect(self.project)
            self.assertEqual(report['reaudit']['changes'], {})
            self.assertTrue(self.review.review_status(self.project)['binding_matched'])
            self.assertEqual(self.packet, self.api.display(self.project))
            binding = {k: self.packet[k] for k in ('proposal_id', 'proposal_sha256')}
            research_attempts.reserve_planned_attempt(self.project, request_id='later',
                                                    case_id='reference', kind='initial', **binding)
            after = self.api.status(self.project)
        self.assertEqual(before['host_review_candidates'], after['host_review_candidates'])
        record = after['proposals'][after['latest']]
        self.assertEqual(record['reaudit_links'][-1]['packet_sha256'], self.packet['packet_sha256'])
        self.assertEqual(after['attempts']['later']['binding']['audit_sha256'], record['audit']['sha256'])
        self.assertNotEqual(record['audit']['sha256'], self.packet['audit_sha256'])

    def test_order_only_change_and_damaged_review_reference(self):
        from salmonpy import preparation
        self.present()
        self.confirm()
        original = preparation.check_job

        def reordered(*args):
            report = original(*args)
            report['not_checked'].reverse()
            return report

        with patch.object(preparation, 'check_job', side_effect=reordered):
            self.assertFalse(self.api.inspect(self.project)['reaudit']['review_required'])
        self.assertTrue(self.review.review_status(self.project)['binding_matched'])
        with self.api._locked(self.project) as (root, state):
            record = state['proposals'][state['latest']]
            record['audit_history'][self.packet['audit_sha256']]['report']['errors'].append('tampered')
            self.api._save(root, state)
        self.assertFalse(self.review.review_status(self.project)['binding_matched'])
        with self.assertRaisesRegex(ValueError, 'audit'):
            self.api.display(self.project)

    def test_changed_audit_and_reversion_do_not_revive_review(self):
        from salmonpy import preparation, research_attempts
        self.present()
        self.confirm()
        binding = {k: self.packet[k] for k in ('proposal_id', 'proposal_sha256')}
        research_attempts.reserve_planned_attempt(self.project, request_id='previous',
                                                case_id='reference', kind='initial', **binding)
        for state in ('started', 'completed'):
            research_attempts.record_planned_transition(self.project, request_id='previous',
                                                        state=state, reference='synthetic', **binding)
        attempts = self.api.status(self.project)['attempts']
        original = preparation.check_job

        def changed(*args):
            result = original(*args)
            result['not_checked'].append('extra unchecked item')
            result['advisory'] = ['different guidance']
            result['checks']['inputs']['sha256'] = 'f' * 64
            return result

        with patch.object(preparation, 'check_job', side_effect=changed):
            diff = self.api.inspect(self.project)['reaudit']
        self.assertTrue(diff['review_required'])
        self.assertEqual(set(diff['changes']), {'not_checked', 'advisory', 'checks'})
        self.assertFalse(self.review.review_status(self.project)['binding_matched'])
        self.api.inspect(self.project)
        self.assertFalse(self.review.review_status(self.project)['binding_matched'])
        self.assertEqual(attempts, self.api.status(self.project)['attempts'])

    def test_edited_display_content_is_refused(self):
        edited = copy.deepcopy(self.presentation)
        edited['packet']['plan']['conditions']['grid'] = [10, 10, 10]
        with self.assertRaises(ValueError):
            self.present(edited)


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(HostReviewTests(name) for name in HostReviewTests.__dict__
                              if name.startswith('test_'))
