"""Offline plan scope checks. Never invoke a scheduler or a solver."""
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from salmonpy import research, research_attempts as attempts
from test_research import proposal


def scoped(plan, initial=True):
    actions = dict(resume=dict(max_attempts=1, after=['failed'],
                               evidence_required=dict(exit_code=75, restored=True)))
    if initial:
        actions['initial'] = dict(max_attempts=1, after=[], evidence_required=dict(restored=True))
    plan.update(execution_scope=dict(reference=actions), execution_budget=dict(resume_limit=1),
                launch_argv=dict(reference=dict(initial=['mock'], resume=['mock', '--resume'])))
    return plan


def receipt(case, entry, outcome=None):
    binding = dict(proposal_sha256=entry['sha256'], case_id='reference',
                   kind='resume' if outcome else 'initial', source_request='first' if outcome else None)
    path = case.project / ('evidence-' + research._json_digest(binding) + '.json')
    checks = dict(restored=True)
    if outcome:
        binding['outcome'] = outcome
        checks['exit_code'] = 75
    path.write_bytes(research._bytes(dict(binding, checks=checks)))
    return path


@unittest.skipUnless(os.name == 'posix', 'POSIX project locks')
class ScopeTests(unittest.TestCase):
    def test_reservation_and_status(self):
        from test_research_status_summary import StatusSummaryTests
        for code in (None, 1, 75):
            with self.subTest(code=code):
                case = StatusSummaryTests()
                case.setUp()
                self.addCleanup(case.doCleanups)
                plan = scoped(proposal(), initial=code is not None)
                plan['cases'].append('excluded')
                entry = case.stage(plan)
                research.inspect(case.project)
                research.display(case.project)
                case.accept()
                args = dict(proposal_id=entry['id'], proposal_sha256=entry['sha256'])

                def reserve(kind='initial', name='reference', request='first'):
                    return attempts.reserve_planned_attempt(case.project, case_id=name, kind=kind,
                        request_id=request, require_confirmation=True, **args)['reservation_created']

                with self.assertRaises(ValueError):
                    reserve(name='excluded')
                with self.assertRaises(ValueError):
                    reserve()
                if code is None:
                    self.assertNotIn(('ai', 'plan-attempt'), case.next())
                    continue
                self.assertEqual(case.next(), [('ai', 'check_planned_action')])
                path = receipt(case, entry)
                self.assertEqual(case.next(), [('ai', 'plan-attempt')])
                self.assertTrue(reserve())
                with self.assertRaises(ValueError):
                    reserve()
                path.write_text('{}', encoding='utf-8')
                self.assertEqual(case.next(), [('human', 'reconcile_attempt')])
                receipt(case, entry)
                self.assertEqual(case.next(), [('ai', 'launch_or_release')])
                outcome = dict(request_id='first', exit_code=code)
                for state in ('started', 'failed'):
                    attempts.record_planned_transition(case.project, request_id='first', state=state,
                                                       reference=research._json_digest(outcome), **args)
                receipt(case, entry, dict(outcome, exit_code=75))
                if code == 1:
                    self.assertEqual(case.next(), [('ai', 'check_planned_action')])
                    with self.assertRaises(ValueError):
                        reserve('resume', request='second')
                else:
                    self.assertEqual(case.next(), [('ai', 'plan-attempt')])
                    self.assertTrue(reserve('resume', request='second'))
                    with self.assertRaises(ValueError):
                        reserve('resume', request='third')

    def test_slurm_reuses_confirmation_and_rechecks_before_start(self):
        from test_research_slurm import SlurmTests
        from salmonpy import research_slurm as slurm
        case = SlurmTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        scoped(case.plan)
        case.prepare_proposal()
        case.run_accept()
        project = research._load(case.project)
        entry = project['proposals'][project['latest']]['proposal']
        with patch('salmonpy.research_slurm.subprocess.run',
                   return_value=subprocess.CompletedProcess([], 0, '421;cluster\n', '')) as submit:
            with self.assertRaisesRegex(ValueError, 'scope evidence'):
                case.wait()
            submit.assert_not_called()
            path = receipt(case, entry)
            tracked = case.wait()
            self.assertEqual(case.wait()['request_id'], tracked['request_id'])
            submit.assert_called_once()
        for name in ('.started', '.launch-claim'):
            (Path(tracked['directory']) / name).mkdir()
        path.unlink()
        with patch.dict(os.environ, {'SLURM_JOB_ID': '421'}, clear=True), case._launch_poll(tracked):
            with self.assertRaisesRegex(ValueError, 'scope evidence'):
                slurm._claim_start(case.project, tracked['request_id'])

    def test_simulation_permission_is_not_confirmation(self):
        from test_research_start_context import StartContextTests
        case = StartContextTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.stage(scoped(proposal()))
        case.permission = case.fixture_permission()
        receipt(case, case.entry)
        case.fail_unchanged()

    def test_chat_scope_handoff(self):
        from salmonpy import research_gs, research_scheduler as jobs
        from test_research_chat import ChatTests
        case = ChatTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        for route in ('direct', 'batch', 'valid'):
            with self.subTest(route=route):
                case.project = case.root / route
                research.prepare(case.project, task_id='research_mixed_workflow', purpose='mock')
                plan = scoped(dict(proposal(), stage='LD'))
                plan['conditions']['tddft_ids'] = []
                entry = case.stage(plan)
                case.binding = dict(proposal_id=entry['id'], proposal_sha256=entry['sha256'])
                research.inspect(case.project)
                case.reply(case.show())
                path = receipt(case, entry)
                case.reserve('first')
                args = dict(case.binding, request_id='first')
                if route == 'direct':
                    path.write_bytes(path.read_bytes().replace(b'true', b'1'))
                    with patch('subprocess.Popen') as start, self.assertRaises(ValueError):
                        research_gs.launch_mixed(case.project, argv=['mock'], **args)
                    start.assert_not_called()
                    continue
                ticket = jobs.prepare_attempt(case.project, case.root, script=case.source, **args)
                if route == 'batch':
                    path.unlink()
                with patch.dict(os.environ, {'PBS_JOBID': '421.site'}, clear=True):
                    self.assertEqual(jobs.begin(ticket, case.source), 0 if route == 'valid' else jobs.MISMATCH)
                    self.assertNotEqual(jobs.begin(ticket, case.source), 0)

    def test_completed_and_per_case_limit(self):
        from test_research_chat import ChatTests
        case = ChatTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        plan = scoped(dict(proposal(), stage='RT'))
        plan['execution_budget']['resume_limit'] = 2
        rules = plan['execution_scope']['reference']
        rules['resume']['after'] = ['completed']
        for rule in rules.values():
            rule['evidence_required'] = {}
        entry = case.stage(plan)
        case.binding = dict(proposal_id=entry['id'], proposal_sha256=entry['sha256'])
        research.inspect(case.project)
        case.reply(case.show())
        case.reserve('first')
        case.finish('first')
        case.reserve('second', 'resume')
        case.finish('second')
        self.assertEqual(research.status(case.project)['summary']['next_actions'][0]['action'], 'report')
        with self.assertRaises(ValueError):
            case.reserve('third', 'resume')
