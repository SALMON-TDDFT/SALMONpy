"""Planning reservations commit with proposal state, never with launch permission."""
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

from test_research import ResearchTests, proposal


class StoredAttemptTests(ResearchTests):
    def setUp(self):
        super().setUp()
        from salmonpy import research_attempts
        self.assertTrue(hasattr(research_attempts, 'reserve_planned_attempt'),
                        'project-bound attempt storage is missing')
        self.model = research_attempts
        plan = proposal()
        plan['cases'] = ['case-a', 'case-b']
        plan['execution_budget'] = {'resume_limit': 1, 'retry_limit': 0}
        self.staged = self.stage(plan)
        self.api.inspect(self.project)
        self.binding = {
            'proposal_id': self.staged['id'],
            'proposal_sha256': self.staged['sha256'],
        }

    def reserve(self, request='request-1', case='case-a', kind='initial', directory=None, binding=None):
        return self.model.reserve_planned_attempt(
            self.project if directory is None else directory,
            request_id=request, case_id=case, kind=kind,
            **(self.binding if binding is None else binding))

    def simulate(self, state, request='request-1'):
        return self.model.record_planned_transition(
            self.project, request_id=request, state=state,
            reference='synthetic planning transition', **self.binding)

    def restage(self, **changes):
        plan = self.staged['plan']
        plan.update(changes)
        staged = self.stage(plan)
        self.api.inspect(self.project)
        return dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])

    def failed_cases(self):
        cases = ['a', 'b', 'c']
        self.binding = self.restage(cases=cases, execution_budget={'resume_limit': 1, 'retry_limit': 1})
        for case in cases:
            self.reserve(case, case)
            self.simulate('started', case)
            self.simulate('failed', case)

    def test_shared_limits_and_display(self):
        self.failed_cases()
        before = self.api.display(self.project)
        for kind in ('resume', 'retry'):
            result = self.reserve(kind, 'a', kind)
            self.assertEqual(result['usage'][kind], 1)
            self.assertEqual(self.reserve(kind, 'a', kind)['usage'][kind], 1)
            with self.assertRaisesRegex(ValueError, 'budget'):
                self.reserve(kind + '-other', 'b', kind)
            self.simulate('started', kind)
            self.simulate('failed', kind)
        after = self.api.display(self.project)
        self.assertEqual(before['packet_sha256'], after['packet_sha256'])
        self.assertNotEqual(before['attempt_summary_sha256'], after['attempt_summary_sha256'])
        for kind in ('resume', 'retry'):
            self.assertEqual(after['attempt_budget'][kind], dict(
                limit=1, used=1, remaining=0, by_case={'a': 1, 'b': 0, 'c': 0}))

    def test_changed_limits_and_case_subset(self):
        self.failed_cases()
        self.reserve('first', 'a', 'resume')
        self.simulate('started', 'first')
        self.simulate('failed', 'first')
        self.binding = self.restage(execution_budget={'resume_limit': 2})
        self.reserve('released', 'b', 'resume')
        self.simulate('not_started', 'released')
        self.assertEqual(self.reserve('second', 'b', 'resume')['usage']['resume'], 2)
        with self.assertRaisesRegex(ValueError, 'budget'):
            self.reserve('third', 'c', 'resume')
        self.binding = self.restage(execution_budget={'resume_limit': 0})
        with self.assertRaisesRegex(ValueError, 'budget'):
            self.reserve('third', 'c', 'resume')
        self.assertEqual(self.api.display(self.project)['attempt_budget']['resume'],
                         dict(limit=0, used=2, remaining=0, by_case={'a': 1, 'b': 1, 'c': 0}))
        self.binding = self.restage(cases=['a', 'c'], execution_budget={'resume_limit': 2})
        self.assertEqual(self.model.planned_attempts(self.project, **self.binding)['usage']['resume'], 1)
        self.assertEqual(self.reserve('third', 'c', 'resume')['usage']['resume'], 2)

    def test_reproposal_preserves_unknown_and_budget(self):
        self.reserve()
        self.simulate('unknown')
        self.staged['plan']['comparison']['accuracy']['benefits'] = 'Reworded.'
        new = self.restage(cases=['case-a', 'case-b', 'case-c'])
        with self.assertRaisesRegex(ValueError, 'active|unknown'):
            self.reserve(request='again', binding=new)
        self.simulate('completed')
        with self.assertRaisesRegex(ValueError, 'initial'):
            self.reserve(request='again', binding=new)
        resumed = self.reserve(request='resume', kind='resume', binding=new)
        self.assertEqual(resumed['usage']['initial'], 1)
        self.model.record_planned_transition(self.project, request_id='resume', state='started',
                                               reference='mock', **new)
        self.model.record_planned_transition(self.project, request_id='resume', state='completed',
                                               reference='mock', **new)
        latest = self.restage()
        with self.assertRaisesRegex(ValueError, 'budget'):
            self.reserve(request='more', kind='resume', binding=latest)
        larger = self.restage(execution_budget={'resume_limit': 2})
        self.assertEqual(self.reserve(request='more', kind='resume', binding=larger)['usage']['resume'], 2)

    def test_case_identity_and_request_ownership(self):
        first = self.reserve()['case_keys']['case-a']
        other = self.restage(resources={**self.staged['plan']['resources'], 'threads': 2})
        self.assertEqual(self.model.planned_attempts(self.project, **other)['case_keys']['case-a'], first)
        for i, changes in enumerate(({'endpoint': 'Different endpoint.'},
                                     {'conditions': {'grid': [10, 8, 8]}}, {})):
            if not changes:
                self.source.write_text('{"value": 2}', encoding='utf-8')
            other = self.restage(**changes)
            with self.assertRaisesRegex(ValueError, 'request'):
                self.reserve(binding=other)
            key = self.reserve(request=f'new-{i}', binding=other)['case_keys']['case-a']
            self.assertNotEqual(key, first)
            first = key

    def test_legacy_duplicate_reservations_are_preserved_and_blocked(self):
        self.reserve()
        other = self.restage()
        path = self.project / 'research.json'
        state = json.loads(path.read_bytes())
        state['schema'] = 'salmonpy.research-preparation/1'
        state.pop('attempts', None)
        state.pop('attempts_sha256', None)
        for pid, record in state['proposals'].items():
            ledger = self.model._ledger_for_plan(record['proposal']['plan'])
            ledger = self.model.reserve_attempt(ledger, request_id='duplicate', case_id='case-a', kind='initial')
            old = dict(project_id=state['project_id'], proposal_id=pid,
                       proposal_sha256=record['proposal']['sha256'], mode='planning_only', ledger=ledger,
                       execution_authorized=False, process_observations_verified=False)
            old['sha256'] = self.api._digest(self.api._bytes(old))
            record['planned_attempts'] = old
        path.write_bytes(self.api._bytes(state))
        before = path.read_bytes()
        self.assertEqual(self.model.planned_attempts(self.project, **other)['usage']['initial'], 2)
        self.assertEqual(path.read_bytes(), before)
        self.api.inspect(self.project)
        saved = json.loads(path.read_bytes())
        self.assertEqual(saved['schema'], 'salmonpy.research-preparation/2')
        self.assertEqual(len(saved['attempts']), 2)
        self.assertTrue(all(a['legacy_conflict'] for a in saved['attempts'].values()))
        with self.assertRaisesRegex(ValueError, 'legacy_conflict'):
            self.reserve(request='third', binding=other)
        self.assertIn('legacy_conflict:case-a', self.api.display(self.project)['launch_blockers'])
        self.reserve(request='unrelated', case='case-b', binding=other)

    def test_status_uses_proposal_when_legacy_requests_share_an_id(self):
        first_packet = self.api.display(self.project)
        latest = self.restage(conditions={'grid': [10, 10, 10]})
        latest_packet = self.api.display(self.project)
        path = self.project / 'research.json'
        state = json.loads(path.read_bytes())
        state['schema'] = 'salmonpy.research-preparation/1'
        del state['attempts'], state['attempts_sha256']
        records = state['proposals']
        state['proposals'] = {}
        for packet in (first_packet, latest_packet):
            pid = packet['proposal_id']
            record = state['proposals'][pid] = records[pid]
            ledger = self.model._ledger_for_plan(record['proposal']['plan'])
            ledger = self.model.reserve_attempt(ledger, request_id='shared', case_id='case-a', kind='initial')
            legacy = dict(project_id=state['project_id'], proposal_id=pid,
                          proposal_sha256=packet['proposal_sha256'], mode='planning_only',
                          ledger=ledger, execution_authorized=False, process_observations_verified=False,
                          reservation_bindings={'shared': {key: packet[key]
                                                for key in ('audit_sha256', 'packet_sha256')}})
            legacy['sha256'] = self.api._digest(self.api._bytes(legacy))
            record['planned_attempts'] = legacy
        path.write_text(json.dumps(state), encoding='utf-8')
        status = self.api.status(self.project)
        self.assertEqual(status['attempts']['shared']['proposal_id'], first_packet['proposal_id'])
        self.assertEqual([row['proposal_id'] for row in status['unresolved_attempts']],
                         [first_packet['proposal_id'], latest['proposal_id']])
        self.assertFalse(status['summary']['current_manual_confirmation'])
        self.assertEqual([(step['actor'], step['action']) for step in status['summary']['next_actions']],
                         [('human', 'reconcile_attempt')] * 2)
        self.assertIn(first_packet['proposal_id'], status['summary']['next_actions'][0]['reason'])
        action = status['summary']['next_actions'][1]
        self.assertIsNone(action['command'])
        # The current packet matched. Only the legacy conversation ID is missing.
        self.assertIn('conversation changed or unknown', action['reason'])

    def test_concurrent_reproposal_charges_one_initial(self):
        script = """
import json, sys
from salmonpy import research, research_attempts
root, source, plan, req = sys.argv[1:]
entry = research.propose(root, json.loads(plan), inputs=source)
research.inspect(root)
try:
    research_attempts.reserve_planned_attempt(root, proposal_id=entry['id'],
        proposal_sha256=entry['sha256'], request_id=req, case_id='case-a', kind='initial')
except ValueError as exc:
    if not any(word in str(exc) for word in ('current planning scope', 'active or unknown')):
        raise
    sys.exit(3)
"""
        processes = [subprocess.Popen(
            [sys.executable, '-B', '-c', script, str(self.project), str(self.source),
             json.dumps(self.staged['plan']), req], cwd=Path(__file__).resolve().parents[2],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE) for req in ('first', 'second')]
        for process in processes:
            _, error = process.communicate(timeout=30)
            self.assertFalse(error, error.decode())
        self.assertEqual(sorted(p.returncode for p in processes), [0, 3])
        self.assertEqual(len(self.api.status(self.project)['attempts']), 1)

    def test_shared_budget_and_released_initial_is_reusable(self):
        self.reserve()
        self.simulate('not_started')
        new = self.restage()
        for case in ('case-a', 'case-b'):
            self.reserve(request=case, case=case, binding=new)
            for state in ('started', 'completed'):
                self.model.record_planned_transition(self.project, request_id=case, state=state,
                                                       reference='mock', **new)
        result = self.reserve(request='a-resume', kind='resume', case='case-a', binding=new)
        self.assertEqual(result['usage']['initial'], 2)
        self.assertEqual(result['usage']['resume'], 1)
        with self.assertRaisesRegex(ValueError, 'budget'):
            self.reserve(request='b-resume', kind='resume', case='case-b', binding=new)

    def test_plan_and_counter_are_one_record_without_execution_permission(self):
        result = self.reserve()
        state = self.api.status(self.project)
        stored = state['attempts']['request-1']
        self.assertEqual(result['mode'], 'planning_only')
        self.assertEqual(stored['proposal_sha256'], self.staged['sha256'])
        self.assertEqual(result['usage']['initial'], 1)
        self.assertFalse(result['execution_authorized'])
        self.assertFalse(state['human_approved'])
        self.assertFalse(state['solver_started'])
        self.assertTrue(result['persisted'])

    def test_request_repetition_does_not_publish_another_generation(self):
        first = self.reserve()
        generation = self.api.status(self.project)['generation']
        second = self.reserve()
        self.assertEqual(first, second)
        self.assertEqual(self.api.status(self.project)['generation'], generation)

    def test_stale_audit_blocks_only_new_work(self):
        self.reserve()
        with patch.object(self.api, '_checker_identity', return_value={'changed': True}):
            self.assertTrue(self.model.planned_attempts(self.project, **self.binding)['persisted'])
            self.simulate('started')
            with self.assertRaisesRegex(ValueError, 'stale'):
                self.api.display(self.project)
            with self.assertRaisesRegex(ValueError, 'stale'):
                self.reserve(request='second', case='case-b')
            self.api.inspect(self.project)
            self.reserve(request='second', case='case-b')

    def test_wrong_proposal_or_hash_cannot_reserve(self):
        before = self.api.status(self.project)
        for binding in ({**self.binding, 'proposal_id': '0' * 32},
                        {**self.binding, 'proposal_sha256': '0' * 64}):
            with self.assertRaisesRegex(ValueError, 'proposal'):
                self.reserve(binding=binding)
        self.assertEqual(self.api.status(self.project), before)

    def test_new_proposal_keeps_old_plan_but_rejects_old_binding(self):
        self.reserve()
        self.stage()
        with self.assertRaisesRegex(ValueError, 'proposal'):
            self.reserve(request='old-scope')
        historical = self.model.planned_attempts(self.project, **self.binding)
        self.assertIn('request-1', historical['ledger']['attempts'])

    def test_failed_replace_retains_previous_proposal_and_reservation(self):
        before = self.api.status(self.project)
        with patch.object(self.api.os, 'replace', side_effect=OSError('before publication')):
            with self.assertRaises(OSError):
                self.reserve()
        self.assertEqual(self.api.status(self.project), before)

    def test_lost_ack_after_publication_does_not_double_charge(self):
        original = self.api.os.replace
        def committed_then_error(source, target):
            original(source, target)
            raise OSError('publication acknowledgement lost')
        with patch.object(self.api.os, 'replace', side_effect=committed_then_error):
            with self.assertRaises(OSError):
                self.reserve()
        result = self.model.planned_attempts(self.project, **self.binding)
        generation = self.api.status(self.project)['generation']
        self.assertEqual(result['usage']['initial'], 1)
        self.assertEqual(self.reserve()['usage']['initial'], 1)
        self.assertEqual(self.api.status(self.project)['generation'], generation)

    def test_started_unknown_plan_cannot_release_its_budget(self):
        self.reserve()
        self.simulate('started')
        self.simulate('unknown')
        with self.assertRaisesRegex(ValueError, 'transition'):
            self.simulate('not_started')
        self.assertEqual(self.model.planned_attempts(self.project, **self.binding)['usage']['initial'], 1)

    def test_resume_budget_survives_serialized_transitions(self):
        self.reserve()
        self.simulate('started')
        self.simulate('completed')
        self.reserve(request='resume-1', kind='resume')
        self.simulate('started', request='resume-1')
        self.simulate('failed', request='resume-1')
        with self.assertRaisesRegex(ValueError, 'budget'):
            self.reserve(request='resume-2', kind='resume')
        with self.assertRaisesRegex(ValueError, 'budget'):
            self.reserve(request='retry-1', kind='retry')

    def test_mutated_budget_record_is_not_reused(self):
        self.reserve()
        path = self.project / 'research.json'
        state = json.loads(path.read_text(encoding='utf-8'))
        state['attempts']['request-1']['state'] = 'not_started'
        path.write_text(json.dumps(state), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'checksum|budget'):
            self.model.planned_attempts(self.project, **self.binding)

    def test_copied_plan_is_read_only(self):
        self.reserve()
        other = self.root / 'copy'
        shutil.copytree(self.project, other)
        result = self.model.planned_attempts(other, **self.binding)
        self.assertTrue(result['read_only'])
        with self.assertRaisesRegex(ValueError, 'read.only|identity'):
            self.reserve(directory=other, request='other', case='case-b')

    def test_concurrent_identical_requests_charge_once(self):
        script = (
            'import json,sys; from salmonpy.research_attempts import reserve_planned_attempt; '
            'reserve_planned_attempt(sys.argv[1],request_id="parallel",case_id="case-a",'
            'kind="initial",**json.loads(sys.argv[2]))'
        )
        args = [sys.executable, '-c', script, str(self.project), json.dumps(self.binding)]
        processes = [subprocess.Popen(args, cwd=Path(__file__).resolve().parents[2],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
        for process in processes:
            out, error = process.communicate(timeout=30)
            self.assertEqual(process.returncode, 0, error.decode('utf-8'))
        result = self.model.planned_attempts(self.project, **self.binding)
        self.assertEqual(result['usage']['initial'], 1)
        self.assertEqual(len(result['ledger']['attempts']), 1)

    def test_invalid_budget_cannot_reach_manual_review(self):
        for budget in ({'resume_limit': -1}, {'retry_limit': True},
                       {'resume_limit': 1.5}, {'unknown_limit': 2}):
            with self.subTest(budget=budget):
                plan = proposal()
                plan['execution_budget'] = budget
                self.stage(plan)
                self.api.inspect(self.project)
                with self.assertRaisesRegex(ValueError, 'budget|limit'):
                    self.api.display(self.project)

    def test_lost_simulation_ack_is_idempotent(self):
        self.reserve()
        original = self.api.os.replace
        def committed_then_error(source, target):
            original(source, target)
            raise OSError('simulation acknowledgement lost')
        with patch.object(self.api.os, 'replace', side_effect=committed_then_error):
            with self.assertRaises(OSError):
                self.simulate('started')
        generation = self.api.status(self.project)['generation']
        result = self.simulate('started')
        self.assertEqual(result['usage']['initial'], 1)
        self.assertEqual(self.api.status(self.project)['generation'], generation)

    def concurrent_claims(self, kind, cases, expected_error):
        script = """
import json, sys
from salmonpy.research_attempts import reserve_planned_attempt
root, binding, request, case, kind, expected = sys.argv[1:]
try:
    reserve_planned_attempt(root, request_id=request, case_id=case, kind=kind, **json.loads(binding))
except ValueError as exc:
    if expected not in str(exc):
        raise
    sys.exit(3)
"""
        processes = [subprocess.Popen(
            [sys.executable, '-B', '-c', script, str(self.project), json.dumps(self.binding),
             f'claim-{i}', case, kind, expected_error],
            cwd=Path(__file__).resolve().parents[2], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            for i, case in enumerate(cases)]
        for process in processes:
            _, error = process.communicate(timeout=30)
            self.assertFalse(error, error.decode('utf-8'))
        self.assertEqual(sorted(p.returncode for p in processes), [0, 3])
        result = self.model.planned_attempts(self.project, **self.binding)
        self.assertEqual(result['usage'][kind], 1)
        return result

    def test_concurrent_different_requests_cannot_own_same_case(self):
        result = self.concurrent_claims('initial', ('case-a', 'case-a'), 'active or unknown')
        self.assertEqual(len(result['ledger']['attempts']), 1)

    def test_concurrent_cases_share_last_resume(self):
        self.failed_cases()
        result = self.concurrent_claims('resume', ('a', 'b'), 'resume budget exhausted')
        self.assertEqual(len(result['ledger']['attempts']), 4)
        budget = self.api.display(self.project)['attempt_budget']['resume']
        self.assertEqual(budget['remaining'], 0)
        self.assertEqual(sum(budget['by_case'].values()), 1)

    def test_preview_does_not_publish_a_record(self):
        before = self.api.status(self.project)
        preview = self.model.planned_attempts(self.project, **self.binding)
        self.assertFalse(preview['persisted'])
        self.assertEqual(preview['usage'], {'initial': 0, 'resume': 0, 'retry': 0})
        self.assertEqual(self.api.status(self.project), before)

    def test_accounting_does_not_change_the_review_packet(self):
        before = self.api.display(self.project)
        self.reserve()
        after = self.api.display(self.project)
        self.assertEqual(after['packet_sha256'], before['packet_sha256'])
        self.assertNotEqual(after['attempt_summary_sha256'], before['attempt_summary_sha256'])
        self.assertEqual(after['launch_blockers'], ['unresolved_attempt:case-a:reserved'])
        self.simulate('started')
        self.api._same_presentation(self.project, self.api._load(self.project), after)
        self.assertEqual(self.api.status(self.project)['launch_blockers'], ['unresolved_attempt:case-a:started'])
        self.assertEqual(self.api.status(self.project)['displayed'], after)

    def test_unknown_summary_is_scoped_and_not_a_reservation(self):
        self.reserve()
        self.simulate('unknown')
        staged = self.stage(self.staged['plan'])
        self.api.inspect(self.project)
        shown = self.api.display(self.project)
        self.assertEqual(staged['unresolved_attempts'], shown['unresolved_attempts'])
        self.assertEqual(shown['unresolved_attempts'], self.api.status(self.project)['unresolved_attempts'])
        self.assertEqual(shown['launch_blockers'], ['unresolved_attempt:case-a:unknown'])
        row, = shown['unresolved_attempts']
        self.assertEqual((row['proposal_id'], row['request_id'], row['kind'], row['state']),
                         (self.staged['id'], 'request-1', 'initial', 'unknown'))
        self.assertNotIn('history', row)
        binding = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
        with self.assertRaisesRegex(ValueError, 'unknown'):
            self.reserve(request='again', binding=binding)
        self.reserve(request='independent', case='case-b', binding=binding)
        self.simulate('completed')
        refreshed = self.api.display(self.project)
        self.assertEqual(refreshed['launch_blockers'], ['unresolved_attempt:case-b:reserved'])
        self.assertEqual(len(refreshed['attempt_history']), 2)
        self.assertEqual(refreshed['packet_sha256'], shown['packet_sha256'])
        self.source.write_text('{"value": 2}', encoding='utf-8')
        self.assertEqual(self.stage(self.staged['plan'])['unresolved_attempts'], refreshed['unresolved_attempts'])

    def test_summary_edit_is_refused(self):
        self.reserve()
        shown = self.api.display(self.project)
        shown['launch_blockers'].clear()
        with self.assertRaises(ValueError):
            self.api._same_presentation(self.project, self.api._load(self.project), shown)

    def test_cli_plans_but_cannot_execute(self):
        arguments = ['plan-attempt', str(self.project), '--proposal', self.binding['proposal_id'],
                     '--sha256', self.binding['proposal_sha256'], '--request', 'cli-plan',
                     '--case', 'case-a', '--kind', 'initial']
        output = StringIO()
        with patch('sys.stdout', output):
            self.assertEqual(self.api.main(arguments), 0)
        self.assertEqual(json.loads(output.getvalue())['mode'], 'planning_only')
        with patch('sys.stderr', StringIO()):
            self.assertEqual(self.api.main(['execute', str(self.project)]), 2)

    def cli(self, name, state, request='request-1'):
        output = StringIO()
        error = StringIO()
        arguments = [name, str(self.project), '--proposal', self.binding['proposal_id'],
                     '--sha256', self.binding['proposal_sha256'], '--request', request,
                     '--state', state, '--reference', 'job 12345 log']
        with patch('sys.stdout', output), patch('sys.stderr', error), \
                patch('subprocess.run') as run, patch('subprocess.Popen') as start:
            code = self.api.main(arguments)
        run.assert_not_called()
        start.assert_not_called()
        return code, output.getvalue(), error.getvalue()

    def test_record_attempt_cli_records_operator_transition_only(self):
        self.reserve()
        code, output, error = self.cli('record-attempt', 'started')
        self.assertEqual(code, 0, error)
        self.assertEqual(error, '')
        result = json.loads(output)
        self.assertEqual(result['mode'], 'planning_only')
        self.assertFalse(result['execution_authorized'])
        self.assertFalse(result['process_observations_verified'])
        self.assertEqual(result['ledger']['attempts']['request-1']['state'], 'started')
        code, _, _ = self.cli('record-attempt', 'completed')
        self.assertEqual(code, 0)
        code, _, error = self.cli('record-attempt', 'started', request='unreserved')
        self.assertEqual(code, 2)
        self.assertTrue(error.strip())

    def test_removed_simulate_names_are_refused_without_recording(self):
        self.reserve()
        path = self.project / 'research.json'
        before = path.read_bytes()
        self.assertFalse(hasattr(self.model, 'simulate_planned_transition'))
        from salmonpy import api
        self.assertFalse(hasattr(api, 'simulate_planned_transition'))
        with self.assertRaises(SystemExit) as stop:
            self.cli('simulate-attempt', 'started')
        self.assertEqual(stop.exception.code, 2)
        self.assertEqual(path.read_bytes(), before)


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(StoredAttemptTests(name) for name in sorted(StoredAttemptTests.__dict__)
                              if name.startswith('test_'))
