"""Bind fixed-probe evidence without promoting planning records to permission."""
import importlib.util
import json
import os
import shutil
import sys
import unittest
from unittest.mock import patch

from test_research import ResearchTests


class ProbeBindingTests(ResearchTests):
    def setUp(self):
        super().setUp()
        self.assertIsNotNone(importlib.util.find_spec('salmonpy.research_observations'),
                             'probe binding is missing')
        from salmonpy import research_attempts, research_observations, research_process
        self.model = research_observations
        self.process = research_process
        self.attempts = research_attempts
        staged = self.ready()
        self.binding = {'proposal_id': staged['id'], 'proposal_sha256': staged['sha256']}
        self.attempts.reserve_planned_attempt(self.project, request_id='probe-1',
                                             case_id='reference', kind='initial', **self.binding)
        self.probe = self.root / 'probe'

    def context(self):
        return self.model.probe_context(self.project, request_id='probe-1', **self.binding)

    def run_probe(self):
        if importlib.util.find_spec('psutil') is None:
            self.skipTest('optional psutil is required')
        self.process.run_probe(self.probe, request_id='probe-1', planning_context=self.context())

    def run_inline_probe(self):
        # Publication tests need a fresh context and the real receipt chain,
        # but do not inspect OS process identity or wait semantics.
        def inline_child(command, *, cwd, **kwargs):
            self.assertEqual(command, [sys.executable, '-m', 'salmonpy.research_process',
                                       '_probe-child', str(self.probe.resolve())])
            self.assertEqual(cwd, self.probe.resolve())
            self.process._child(cwd)
            return child

        with patch.object(self.process.subprocess, 'Popen') as launch:
            child = launch.return_value
            child.pid = os.getpid()
            child.wait.return_value = 0
            launch.side_effect = inline_child
            self.run_probe()
            launch.assert_called_once()
            child.wait.assert_called_once()
        self.assertEqual(self.process.reconcile_probe(self.probe)['state'], 'observer_completed')

    def attach(self, **changes):
        return self.model.record_probe_observation(self.project, self.probe,
                                                  request_id='probe-1', **dict(self.binding, **changes))

    def test_observation_never_changes_planning_state_or_authorizes(self):
        self.run_probe()
        before = self.attempts.planned_attempts(self.project, **self.binding)
        result = self.attach()
        after = self.attempts.planned_attempts(self.project, **self.binding)
        self.assertEqual(result['observation']['state'], 'observer_completed')
        self.assertFalse(result['execution_authorized'])
        self.assertFalse(result['solver_started'])
        self.assertEqual(before['ledger'], after['ledger'])
        self.assertEqual(after['ledger']['attempts']['probe-1']['state'], 'reserved')
        self.assertFalse(self.api.status(self.project)['human_approved'])

    def test_same_receipts_are_idempotent(self):
        self.run_inline_probe()
        first = self.attach()
        before = self.api.status(self.project)
        self.assertEqual(first, self.attach())
        self.assertEqual(before, self.api.status(self.project))

    def test_other_proposal_cannot_receive_observation(self):
        self.run_inline_probe()
        other = self.stage()
        with self.assertRaises(ValueError):
            self.attach(proposal_id=other['id'], proposal_sha256=other['sha256'])
        self.assertFalse(self.attach()['execution_authorized'])

    def test_late_receipt_uses_original_plan_without_live_probe(self):
        context = self.context()
        self.probe.mkdir()
        for name in self.model._RECEIPTS:
            value = {'planning_context': context, 'request_id': 'probe-1'} if name == 'intent.json' else {}
            (self.probe / name).write_text(json.dumps(value), encoding='utf-8')
        other = self.stage()
        with patch.object(self.process, 'reconcile_probe', return_value={'state': 'observer_completed'}):
            first = self.attach()
            self.assertEqual(first, self.attach())
            self.assertFalse(first['execution_authorized'])
            with self.assertRaises(ValueError):
                self.attach(proposal_id=other['id'], proposal_sha256=other['sha256'])
        self.assertNotIn('probe_observations', self.api.status(self.project)['proposals'][other['id']])

    def test_no_new_probe_label_for_old_or_stale_plan(self):
        with patch.object(self.api, '_checker_identity', return_value={'changed': True}):
            with self.assertRaisesRegex(ValueError, 'stale'):
                self.context()
        self.stage()
        with self.assertRaisesRegex(ValueError, 'current'):
            self.context()

    def test_unbound_probe_is_not_evidence_of_the_plan(self):
        if importlib.util.find_spec('psutil') is None:
            self.skipTest('optional psutil is required')
        self.process.run_probe(self.probe, request_id='probe-1')
        with self.assertRaisesRegex(ValueError, 'binding|context'):
            self.attach()

    def test_different_probe_cannot_replace_same_request(self):
        self.run_probe()
        self.attach()
        second = self.root / 'second'
        self.process.run_probe(second, request_id='probe-1', planning_context=self.context())
        with self.assertRaisesRegex(ValueError, 'different|replace'):
            self.model.record_probe_observation(self.project, second,
                                               request_id='probe-1', **self.binding)

    def test_atomic_publication_failure_preserves_previous_record(self):
        self.run_inline_probe()
        before = self.api.status(self.project)
        with patch.object(self.api.os, 'replace', side_effect=OSError('publication failed')):
            with self.assertRaises(OSError):
                self.attach()
        self.assertEqual(before, self.api.status(self.project))

    def test_relocated_project_cannot_receive_observations(self):
        self.run_inline_probe()
        copied = self.root / 'copy'
        shutil.copytree(self.project, copied)
        with self.assertRaises(ValueError):
            self.model.record_probe_observation(copied, self.probe,
                                               request_id='probe-1', **self.binding)

    def test_missing_parent_exit_does_not_publish_evidence(self):
        self.run_probe()
        (self.probe / 'supervision.json').unlink()
        before = self.api.status(self.project)
        with self.assertRaises(ValueError):
            self.attach()
        self.assertEqual(before, self.api.status(self.project))

    def test_changed_receipt_during_read_is_rejected(self):
        self.run_inline_probe()
        original = self.api._read
        def change_after_read(path):
            data = original(path)
            if path.name == 'supervision.json':
                data2 = dict(data)
                data2['wait_returncode'] = 7
                path.write_text(json.dumps(data2), encoding='utf-8')
            return data
        with patch.object(self.api, '_read', side_effect=change_after_read):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.attach()

    def test_lost_save_acknowledgement_does_not_duplicate(self):
        self.run_inline_probe()
        original = self.api.os.replace
        def save_then_fail(source, target):
            original(source, target)
            raise OSError('acknowledgement lost')
        with patch.object(self.api.os, 'replace', side_effect=save_then_fail):
            with self.assertRaises(OSError):
                self.attach()
        before = self.api.status(self.project)
        self.attach()
        self.assertEqual(before, self.api.status(self.project))

    def test_start_record_edit_is_rejected(self):
        self.run_inline_probe()
        path = self.probe / 'start.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        data['identity']['pid'] += 1
        path.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaises(ValueError):
            self.attach()


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(ProbeBindingTests(name) for name in ProbeBindingTests.__dict__
                              if name.startswith('test_'))
