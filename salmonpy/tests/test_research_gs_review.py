"""Exact GS review binding without promoting claimed host input to consent."""
import copy
import importlib.util
import shutil
import unittest
from unittest.mock import patch

from test_research_gs import GSCompletionTests as _GSCompletionTests


class GSAdoptionReviewTests(_GSCompletionTests):
    def setUp(self):
        super().setUp()
        self.assertIsNotNone(importlib.util.find_spec('salmonpy.research_gs_review'),
                             'GS adoption review binding is missing')
        from salmonpy import research_gs_review
        self.review = research_gs_review
        self.completed = self.finish()
        self.kwargs = dict(self.binding, request_id='gs-request')

    def prepare(self):
        return self.review.prepare_review(self.project, **self.kwargs)

    def present(self, host='codex', identifier='display-gs'):
        self.packet = self.prepare()
        self.presentation = {
            'host': host, 'conversation_id': 'conversation-a', 'event_id': identifier,
            'complete': True, 'packet': self.packet,
        }
        self.review.record_presentation(self.project, self.presentation, **self.kwargs)
        self.candidate = {
            'host': host, 'conversation_id': 'conversation-a', 'event_id': 'decision-gs',
            'reply_to': identifier, 'kind': 'adopt_gs', 'origin': 'human',
            'proposal_id': self.binding['proposal_id'],
            'completion_id': self.completed['id'],
            'packet_sha256': self.packet['packet_sha256'],
            'text': 'ADOPT GS ' + self.completed['id'] + ' ' + self.packet['packet_sha256'],
        }

    def confirm(self, event=None):
        return self.review.record_candidate(self.project, self.candidate if event is None else event, **self.kwargs)

    def test_exact_candidates_for_both_hosts_never_authorize_response(self):
        for host in ('codex', 'claude'):
            with self.subTest(host=host):
                self.present(host=host, identifier='display-'+host)
                value = self.confirm()
                self.assertTrue(value['binding_matched'])
                self.assertFalse(value['human_source_verified'])
                self.assertFalse(value['human_adopted'])
                self.assertFalse(value['response_authorized'])
                self.assertEqual(self.api.status(self.project)['state'], 'gs_adoption_pending')
                with self.assertRaises(ValueError):
                    self.gs.require_adopted_gs(self.project, **self.kwargs)

    def test_preparation_is_not_host_display_or_human_review(self):
        packet = self.prepare()
        self.assertEqual(packet['completion']['id'], self.completed['id'])
        self.assertEqual(packet['completion']['saved_gs']['manifest_sha256'], self.sha)
        self.assertEqual(packet['completion']['diagnostics']['manifest_sha256'], self.diag_sha)
        self.assertFalse(self.review.review_status(self.project, **self.kwargs)['binding_matched'])

    def test_failed_save_cannot_prepare_an_adoption_packet(self):
        self.finish(save_error='disk failure')
        with self.assertRaisesRegex(ValueError, 'save'):
            self.prepare()

    def test_generic_continue_wrong_origin_kind_and_completion_are_rejected(self):
        self.present()
        for key, value in (('text', '進めて'), ('origin', 'agent'), ('kind', 'execute'),
                           ('completion_id', 'b'*64), ('reply_to', 'old-display'),
                           ('conversation_id', 'other'), ('packet_sha256', 'c'*64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.confirm({**self.candidate, key: value})
        with self.assertRaises(ValueError):
            self.confirm({**self.candidate, 'human_source_verified': True})

    def test_new_completion_does_not_inherit_old_display_or_candidate(self):
        self.present()
        self.confirm()
        self.finish(converged=False)
        with self.assertRaises(ValueError):
            self.confirm()
        self.assertFalse(self.review.review_status(self.project, **self.kwargs)['binding_matched'])

    def test_new_display_rejects_reply_to_previous_display(self):
        self.present()
        previous = copy.deepcopy(self.candidate)
        self.present(identifier='new-display')
        with self.assertRaises(ValueError):
            self.confirm(previous)

    def test_old_review_keeps_reserved_audit(self):
        first = self.prepare()
        with patch.object(self.api, '_checker_identity', return_value={'changed': True}):
            self.api.inspect(self.project)
            self.assertEqual(self.prepare(), first)
        self.stage()
        self.assertEqual(self.prepare(), first)
        self.assertEqual(first['proposal']['proposal_id'], self.binding['proposal_id'])
        self.assertFalse(self.review.review_status(self.project, **self.kwargs)['binding_matched'])

    def test_v1_migration_preserves_gs_evidence_and_duplicate_request(self):
        from salmonpy import research_attempts
        first = self.prepare()
        staged = self.ready()
        other = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
        path = self.project / 'research.json'
        state = self.api._read(path)
        state['schema'] = 'salmonpy.research-preparation/1'
        state.pop('attempts')
        # The released v1 layout embedded the whole proposal packet and did
        # not have a separate reservation binding.
        owner = state['proposals'][self.binding['proposal_id']]
        first['proposal'] = self.api._review_packet(state, owner['proposal'], owner['audit'])
        first.pop('packet_sha256')
        first['packet_sha256'] = self.api._digest(self.api._bytes(first))
        state['gs_review_packets']['gs-request'] = first
        state.pop('attempts_sha256')
        for pid, record in state['proposals'].items():
            ledger = research_attempts._ledger_for_plan(record['proposal']['plan'])
            ledger = research_attempts.reserve_attempt(ledger, request_id='gs-request',
                                                       case_id='reference', kind='initial')
            plan = dict(project_id=state['project_id'], proposal_id=pid, mode='planning_only',
                        proposal_sha256=record['proposal']['sha256'], ledger=ledger,
                        execution_authorized=False, process_observations_verified=False)
            plan['sha256'] = self.api._digest(self.api._bytes(plan))
            record['planned_attempts'] = plan
        state['gs_manual_declarations'] = [{'synthetic_marker': 'opaque, never submitted'}]
        path.write_bytes(self.api._bytes(state))

        def evidence(project):
            record = project['proposals'][self.binding['proposal_id']]
            return self.api._bytes([record['gs_completions'], record['gs_completion_latest'],
                                    project['gs_review_packets'], project['gs_manual_declarations']])

        self.api.inspect(self.project)
        self.assertEqual(evidence(state), evidence(self.api._read(path)))
        self.assertEqual(self.prepare(), first)
        self.assertEqual(evidence(state), evidence(self.api._read(path)))
        self.binding = other
        self.finish()
        second = self.review.prepare_review(self.project, request_id='gs-request', **other)
        self.assertNotEqual(first['packet_sha256'], second['packet_sha256'])
        self.assertIsNone(second['proposal']['audit_sha256'])
        self.assertEqual(self.prepare(), first)

    def test_changed_manifest_or_residuals_cannot_reuse_review(self):
        self.present()
        self.trace.write_bytes(b'changed residual data')
        with self.assertRaises(ValueError):
            self.confirm()
        self.assertFalse(self.review.review_status(self.project, **self.kwargs)['binding_matched'])

    def test_changed_manifest_rejected_without_reading_orbitals(self):
        self.present()
        manifest = self.archive/'manifest.json'
        manifest.write_bytes(manifest.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError, 'manifest'):
            self.confirm()

    def test_missing_figure_is_visible_and_never_fabricated(self):
        packet = self.prepare()
        self.assertIn('residual_plot', packet['completion']['missing_diagnostics'])
        self.assertFalse(packet['completion']['diagnostic_rendering_verified'])
        self.assertFalse(packet['archive_revalidated_on_read'])

    def test_idempotent_candidate_and_packet_do_not_change_state(self):
        self.present()
        value = self.confirm()
        before = self.api.status(self.project)
        self.assertEqual(value, self.confirm())
        self.prepare()
        self.assertEqual(before, self.api.status(self.project))

    def test_copied_control_directory_is_read_only(self):
        self.present()
        target = self.root/'copied-project'
        shutil.copytree(self.project, target)
        with self.assertRaises(ValueError):
            self.review.record_candidate(target, self.candidate, **self.kwargs)
        self.assertFalse(self.review.review_status(target, **self.kwargs)['binding_matched'])

    def test_manifest_change_during_metadata_read_is_rejected(self):
        original = self.api._read
        manifest = self.archive/'manifest.json'
        def changed(path):
            value = original(path)
            if path.resolve() == manifest.resolve():
                manifest.write_bytes(manifest.read_bytes()+b' ')
            return value
        with patch.object(self.api, '_read', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'manifest'):
                self.prepare()

    def test_display_id_cannot_be_replayed_as_latest(self):
        self.present(identifier='first-display')
        old = copy.deepcopy(self.presentation)
        self.present(identifier='second-display')
        with self.assertRaises(ValueError):
            self.review.record_presentation(self.project, old, **self.kwargs)


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(GSAdoptionReviewTests(name) for name in GSAdoptionReviewTests.__dict__
                              if name.startswith('test_'))
