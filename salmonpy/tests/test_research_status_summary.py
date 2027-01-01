"""The status summary orients the next step; it never approves or launches."""
from io import StringIO
import os
import unittest
from unittest.mock import patch

from test_research import ResearchTests, proposal
from test_research_confirmation import TerminalInput, TerminalOutput
from test_research_gs import fixture


@unittest.skipUnless(os.name == 'posix', 'Research writes currently require POSIX locking')
class StatusSummaryTests(ResearchTests):
    def setUp(self):
        super().setUp(prepare_project=False)
        host = patch.dict(os.environ, CODEX_THREAD_ID='session-one', CLAUDECODE='')
        host.start()
        self.addCleanup(host.stop)
        inbox = patch.object(self.api, '_chat_available', return_value=True)
        inbox.start()
        self.addCleanup(inbox.stop)
        self.project = self.root / 'summary-project'
        self.api.prepare(self.project, task_id='research_gs_workflow',
                         purpose='Synthetic summary walk-through only.')

    def summary(self):
        return self.api.status(self.project)['summary']

    def next(self):
        return [(item['actor'], item['action']) for item in self.summary()['next_actions']]

    def accept(self):
        incoming = TerminalInput(self.project, self.api)
        with patch('sys.stdin', incoming), patch('sys.stdout', TerminalOutput()), patch('sys.stderr', StringIO()):
            self.assertEqual(self.api.main(['accept', str(self.project)]), 0)

    def test_summary_follows_the_harness_steps_and_stops_after_gs(self):
        from salmonpy import research_attempts, research_gs
        from salmonpy.gs_archive import save_ground_state
        import hashlib
        with patch('subprocess.run') as run, patch('subprocess.Popen') as start:
            self.assertEqual(self.next(), [('ai', 'propose')])
            draft = proposal()
            draft.pop('comparison')
            self.stage(draft)
            self.assertEqual(self.next(), [('ai', 'propose')])
            self.assertTrue(self.summary()['latest_proposal']['gaps'])
            staged = self.stage()
            self.assertEqual(self.next(), [('ai', 'inspect')])
            self.api.inspect(self.project)
            self.assertEqual(self.next(), [('ai', 'display')])
            self.api.display(self.project)
            self.assertTrue(self.summary()['displayed_current'])
            first = self.summary()['next_actions'][0]
            self.assertEqual((first['actor'], first['action']), ('human', 'confirm_in_chat'))
            self.assertIsNone(first['command'])
            self.assertTrue(first['reply'].startswith('RUN '))
            self.accept()
            self.assertTrue(self.summary()['current_manual_confirmation'])
            self.assertEqual(self.next(), [('ai', 'plan-attempt')])
            binding = {'proposal_id': staged['id'], 'proposal_sha256': staged['sha256']}
            research_attempts.reserve_planned_attempt(self.project, request_id='gs-request', require_confirmation=True,
                                                     case_id='reference', kind='initial', **binding)
            self.assertEqual(self.next(), [('ai', 'launch_or_release')])
            research_attempts.record_planned_transition(self.project, request_id='gs-request',
                                                          state='started', reference='synthetic', **binding)
            self.assertEqual(self.next(), [('ai', 'record_outcome')])
            research_attempts.record_planned_transition(self.project, request_id='gs-request',
                                                          state='completed', reference='synthetic', **binding)
            self.assertEqual(self.next(), [('ai', 'gs-record')])
            archive = self.root / 'synthetic-gs'
            save_ground_state(archive, orbital_block=3, **fixture())
            digest = hashlib.sha256((archive / 'manifest.json').read_bytes()).hexdigest()
            research_gs.record_completion(self.project, request_id='gs-request', converged=True,
                                          archive=archive, archive_sha256=digest, **binding)
            summary = self.summary()
            self.assertEqual(self.next(), [('human', 'gs-declare')])
            self.assertIn('--request gs-request', summary['next_actions'][0]['command'])
            self.assertEqual(summary['gs_saves'][0]['state'], 'gs_adoption_pending')
            self.assertFalse(summary['gs_saves'][0]['current_manual_declaration'])
            self.assertTrue(summary['advisory'])
        run.assert_not_called()
        start.assert_not_called()
        state = self.api.status(self.project)
        self.assertFalse(state['human_approved'])
        self.assertFalse(state['solver_started'])

    def test_reservation_waits_for_current_display_and_confirmation(self):
        from salmonpy import research_attempts
        staged = self.ready()
        research_attempts.reserve_planned_attempt(
            self.project, proposal_id=staged['id'], proposal_sha256=staged['sha256'],
            request_id='before-confirmation', case_id='reference', kind='initial')
        self.assertEqual(self.next(), [('ai', 'display')])
        self.api.display(self.project)
        self.assertFalse(self.summary()['current_manual_confirmation'])
        self.assertEqual(self.next(), [('human', 'confirm_in_chat')])

        replacement = proposal()
        replacement['resources']['threads'] = 2
        self.stage(replacement)
        self.api.inspect(self.project)
        self.api.display(self.project)
        self.assertEqual(self.next(), [('human', 'reconcile_attempt')])
        self.assertIsNone(self.summary()['next_actions'][0]['command'])

    def test_unimported_checker_source_is_read_once_per_status(self):
        from pathlib import Path
        self.ready()
        self.ready()
        checker = self.api._checker_identity()
        checker['sources'].pop('preparation.py')
        read = Path.read_bytes
        reads = []

        def observe(path):
            data = read(path)
            if path.name == 'preparation.py':
                reads.append(path)
                if len(reads) > 1:
                    return data + b' '
            return data

        with patch.object(self.api, '_available_checker', return_value=checker), patch.object(
                Path, 'read_bytes', observe):
            for count, expected in enumerate(('current', 'stale'), 1):
                records = self.api.status(self.project)['proposals']
                self.assertEqual([v['audit_status'] for v in records.values()], [expected] * 2)
                self.assertEqual(len(reads), count)
            self.assertRaisesRegex(ValueError, 'stale', self.api.display, self.project)
            self.assertEqual(len(reads), 3)

    def test_status_checks_review_packet_once_per_read(self):
        self.ready()
        self.api.display(self.project)
        self.accept()
        with patch.object(self.api, '_packet', wraps=self.api._packet) as check, \
                patch.object(self.api, '_valid_audit', wraps=self.api._valid_audit) as valid, \
                patch.object(self.api, '_review_audit', wraps=self.api._review_audit) as review:
            self.assertTrue(self.summary()['current_manual_confirmation'])
            check.assert_called_once()
            valid.assert_called_once()
            review.assert_called_once()
            self.api.display(self.project)
            self.assertEqual(valid.call_count, 2)
            self.assertFalse(self.summary()['current_manual_confirmation'])
            self.assertEqual(valid.call_count, 3)

    def test_mpi_path_lost_before_reservation(self):
        import sys
        from pathlib import Path
        from salmonpy import research_attempts
        from salmonpy.errors import InputError
        code = self.root / 'driver.py'
        code.write_text('from mpi4py import MPI', encoding='utf-8')
        exe = str(Path(sys.executable).absolute())
        plan = dict(proposal(), runtime={'executable': exe})
        staged = self.api.propose(self.project, plan, inputs=self.source, code=code, pins=[exe])
        with patch('salmonpy.preparation._mpi_location', return_value='deps/mpi4py/__init__.py'):
            self.assertIn('mpi4py', self.api.inspect(self.project)['checks'])
        self.api.display(self.project)
        self.accept()
        def reserve():
            return research_attempts.reserve_planned_attempt(
                self.project, proposal_id=staged['id'], proposal_sha256=staged['sha256'],
                request_id='local-mpi', require_confirmation=True, case_id='reference', kind='initial')
        with patch('salmonpy.preparation._same_python', return_value=False):
            with self.assertRaisesRegex(InputError, 'Cannot verify mpi4py'):
                reserve()
        self.assertFalse(self.summary()['unresolved_attempts'])
        with patch('salmonpy.preparation._mpi_location', side_effect=InputError('mpi4py missing')):
            with self.assertRaisesRegex(InputError, 'mpi4py missing'):
                reserve()
        self.assertFalse(self.summary()['unresolved_attempts'])
        with patch('salmonpy.preparation._mpi_location', return_value='deps/mpi4py/__init__.py'):
            self.assertTrue(reserve()['reservation_created'])
            with self.assertRaisesRegex(InputError, 'resolved review'):
                reserve()

    def test_reserved_session_cannot_be_rebound_by_retry(self):
        from salmonpy import research_attempts
        staged = self.ready()
        self.api.display(self.project)
        self.accept()

        def reserve():
            research_attempts.reserve_planned_attempt(
                self.project, proposal_id=staged['id'], proposal_sha256=staged['sha256'],
                request_id='same-request', require_confirmation=True, case_id='reference', kind='initial')

        reserve()
        for other in ('session-two', ''):
            with patch.dict(os.environ, CODEX_THREAD_ID=other):
                with self.assertRaises(ValueError):
                    reserve()
                self.assertEqual(self.next(), [('human', 'reconcile_attempt')])
                self.assertIsNone(self.summary()['next_actions'][0]['command'])
        self.assertEqual(self.next(), [('ai', 'launch_or_release')])

    def test_claude_human_launch_through_gs_record(self):
        import hashlib
        import shlex
        from salmonpy.gs_archive import save_ground_state

        def cli(args):
            with patch('sys.stdout', StringIO()):
                self.assertEqual(self.api.main(args), 0)

        argv = ['synthetic-worker', 'a b', '$(no-execution)']
        plan = proposal()
        plan['launch_argv'] = {'reference': {'initial': argv, 'retry': ['other']}}
        staged = self.stage(plan)
        self.api.inspect(self.project)
        self.api.display(self.project)
        self.accept()
        binding = [str(self.project), '--proposal', staged['id'], '--sha256', staged['sha256'],
                   '--request', 'claude']
        with patch.dict(os.environ, CLAUDECODE='1', CODEX_THREAD_ID=''):
            self.assertEqual(self.next(), [('ai', 'plan-attempt')])
            cli(['plan-attempt', '--confirmed', *binding, '--case', 'reference', '--kind', 'initial'])
        with patch('subprocess.run') as human, patch('subprocess.Popen') as child:
            for host in ('1', ''):
                with patch.dict(os.environ, CLAUDECODE=host):
                    self.assertEqual(self.next(), [('human', 'launch_and_record')])
                    action = self.summary()['next_actions'][0]
                    self.assertEqual(shlex.split(action['command']), argv)
            human.assert_not_called()
            human(shlex.split(action['command']), check=True)
            human.assert_called_once_with(argv, check=True)
            child.assert_not_called()
        started = shlex.split(action['record_started_command'])
        self.assertEqual(started[:3], ['python', '-m', 'salmonpy.research'])
        cli(started[3:-1] + ['synthetic-start'])
        self.assertEqual(self.next(), [('human', 'record_outcome')])
        outcome = shlex.split(self.summary()['next_actions'][0]['command'])
        self.assertNotIn('|', ' '.join(outcome))
        outcome[outcome.index('OUTCOME')] = 'completed'
        cli(outcome[3:-1] + ['synthetic-exit'])
        self.assertEqual(self.next(), [('ai', 'gs-record')])
        archive = self.root / 'synthetic-gs'
        save_ground_state(archive, orbital_block=3, **fixture())
        digest = hashlib.sha256((archive / 'manifest.json').read_bytes()).hexdigest()
        with patch.dict(os.environ, CLAUDECODE='1'):
            cli(['gs-record', *binding, '--archive', str(archive), '--manifest-sha256', digest,
                 '--converged', 'yes'])
        self.assertEqual(self.next(), [('human', 'gs-declare')])
        self.assertFalse(self.summary()['gs_saves'][0]['current_manual_declaration'])

    def test_claude_missing_argv_does_not_guess_or_delegate_to_ai(self):
        from salmonpy import research_attempts
        staged = self.ready()
        self.api.display(self.project)
        with patch.dict(os.environ, CLAUDECODE='1'):
            research_attempts.reserve_planned_attempt(
                self.project, proposal_id=staged['id'], proposal_sha256=staged['sha256'],
                request_id='claude', case_id='reference', kind='initial')
            self.assertEqual(self.next(), [('human', 'accept')])
        self.accept()
        self.assertEqual(self.next(), [('human', 'reconcile_attempt')])
        self.assertIsNone(self.summary()['next_actions'][0]['command'])

    def test_unbound_reservation_needs_human_review(self):
        from salmonpy import research_attempts
        staged = self.ready()
        self.api.display(self.project)
        self.accept()
        with patch.dict(os.environ, CODEX_THREAD_ID=''):
            research_attempts.reserve_planned_attempt(
                self.project, proposal_id=staged['id'], proposal_sha256=staged['sha256'],
                request_id='unbound', case_id='reference', kind='initial')
            self.assertEqual(self.next(), [('human', 'reconcile_attempt')])
        self.assertEqual(self.next(), [('human', 'reconcile_attempt')])

    def test_crystal_proposal_rejects_gs_before_save(self):
        self.project = self.root / 'crystal'
        self.api.prepare(self.project, task_id='research_crystal_workflow', purpose='Synthetic test')
        self.assertNotIn('warnings', self.stage())
        plan = proposal()
        plan['conditions'].update(stage='response', stage_purpose='Use saved GS')
        self.assertNotIn('warnings', self.stage(plan))
        plan['conditions']['stage'] = 'GS'
        before = self.api.status(self.project)['latest']
        self.assertRaisesRegex(ValueError, 'research_gs_workflow', self.stage, plan)
        self.assertRaisesRegex(ValueError, 'Conflicting', self.stage, dict(proposal(), stages=['gs', 'response']))
        self.assertEqual(before, self.api.status(self.project)['latest'])
        self.api.inspect(self.project)

    def test_partial_step_retry_then_checkpoint_resume(self):
        """Synthetic callbacks only. Exercise real votes, review and attempt accounting."""
        import json
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        import numpy as np
        from salmonpy import checkpointing as cp, research_attempts as attempts
        from salmonpy._coupled_checkpoint import digest
        from salmonpy.errors import failure_info, InputError, NumericalError, _step_error
        from salmonpy.stepping import StepRecoveryError, StepTarget
        from test_direct_response import Domain
        from test_packet_coupling import PacketHistoryTests

        plan = proposal()
        plan['conditions'].update(stage='response', stage_purpose='Synthetic restart')
        plan['resources']['mpi_ranks'] = 2
        plan['execution_budget'] = dict(retry_limit=1, resume_limit=1)
        staged = self.stage(plan)
        binding = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
        def reserve(name, kind):
            return attempts.reserve_planned_attempt(self.project, **binding, request_id=name,
                case_id='reference', kind=kind, require_confirmation=True)
        def record(name, state):
            attempts.record_planned_transition(self.project, **binding, request_id=name,
                                                state=state, reference='synthetic')
        with self.assertRaises(InputError):
            reserve('first', 'initial')
        self.api.inspect(self.project)
        self.api.display(self.project)
        with self.assertRaises(InputError):
            reserve('first', 'initial')
        self.accept()
        reserve('first', 'initial')
        record('first', 'started')

        def model(step=0, current=0., values=(0, 0)):
            d = PacketHistoryTests().driver(True, None)
            r = d.response
            comm = SimpleNamespace(gather=lambda v, root: [v], bcast=lambda v, root: v,
                                   allgather=lambda v: [v])
            r.context = SimpleNamespace(closed=False, is_leader=True, solver_comm=comm, leaders=comm)
            def agree(error):
                if error:
                    raise InputError(error)
            r.agree = agree
            d.step_index = r.step_index = d.field.step_index = step
            d.J.fill(current)
            r.states = dict(zip(('ld', 'td'), (SimpleNamespace(value=v) for v in values)))
            def update(packets):
                ld, td = r.states.values()
                ld.value += 1 + int(d.J[0, 0])
                if d.fault:
                    raise _step_error(NumericalError('synthetic restored TDDFT'), 'step_restored')
                td.value += 2 * ld.value
                r.step_index += 1
                return np.full_like(d.J, ld.value + td.value)
            d.fault = None
            r.step_fields = update
            return d

        def advance(d):
            def target(name, obj, attr='value'):
                def rollback(old):
                    if d.fault == 'rollback' and name == 'ld':
                        raise RuntimeError('synthetic LD rollback failure')
                    setattr(obj, attr, old)
                return StepTarget(name, obj, lambda: getattr(obj, attr), rollback)
            return d.step_protected([target('field', d.field, 'step_index'),
                                     *(target(k, v) for k, v in d.response.states.items())])

        d, reference = model(), model()
        d.fault = 'local'
        with self.assertRaises(StepRecoveryError) as failure:
            advance(d)
        info = failure_info(failure.exception)
        self.assertEqual(info['recovery'], 'retry_step')
        self.assertFalse(info['retry_authorized'])
        d.fault = None
        advance(d)
        advance(reference)
        expected = advance(reference)
        self.assertEqual(self.api.status(self.project)['attempt_budget']['retry']['used'], 0)

        root = self.root / 'checkpoint'
        root.mkdir()
        groups = [dict(name='field', role='field', ranks=[0]),
                  dict(name='matter', ranks=[1], point_ids=['ld', 'td'])]
        cap = cp.CheckpointCapability('synthetic/1', ('save', 'restore'), (1,))
        def parallel(fn):
            world = Domain(2)
            with ThreadPoolExecutor(2) as pool:
                return list(pool.map(lambda rank: fn(world.endpoint(rank)), range(2)))
        compat, peer = parallel(lambda c: cp.check_checkpoint_compatibility(c, groups,
            **(dict(field=cap) if not c.rank else dict(states=dict(ld=cap, td=cap)))))
        self.assertEqual(compat, peer)
        payload = {'rank-0.json': dict(step=d.field.step_index, states={}, J=d.J.tolist()),
                   'rank-1.json': dict(step=d.response.step_index,
                       states={k: v.value for k, v in d.response.states.items()}), 'frames.json': []}
        for name, value in payload.items():
            (root / name).write_text(json.dumps(value), encoding='utf-8')
        signature = dict(steps=2, input='synthetic', library='mock', materials=['ld','td'], field_grid=[1]*3)
        manifest = dict(schema='salmonpy.native-direct/4', ranks=2, signature=signature,
                        compatibility=compat, step=d.step_index, files={k: digest(root/k) for k in payload})
        (root/'complete.json').write_text(json.dumps(manifest), encoding='utf-8')
        pin = digest(root/'complete.json')
        def review():
            return self.api.review_checkpoint_resume(self.project, root, request_id='first',
                proposal_sha256=staged['sha256'], manifest_sha256=pin, resume=dict(
                    signature=signature, compatibility=compat, identity=None, step=1, field_step=1, stop_step=2))

        d.fault = 'rollback'
        with self.assertRaises(StepRecoveryError) as failure:
            advance(d)
        self.assertEqual(failure_info(failure.exception)['recovery'], 'stop')
        with self.assertRaises(InputError):
            advance(d)
        record('first', 'unknown')
        with self.assertRaises(InputError):
            review()
        with self.assertRaises(InputError):
            reserve('duplicate', 'resume')
        record('first', 'failed')
        self.assertEqual(self.next(), [('human', 'review_restart')])
        rank_file = root/'rank-1.json'
        original = rank_file.read_bytes()
        rank_file.write_bytes(original + b' ')
        with self.assertRaisesRegex(InputError, 'checksum'):
            review()
        self.assertEqual(self.api.status(self.project)['attempt_budget']['resume']['used'], 0)
        rank_file.write_bytes(original)
        candidate = review()
        self.assertFalse(candidate['execution_authorized'] or candidate['restart_registered'])
        self.assertEqual(candidate['resume_remaining'], 1)
        reserve('second', 'resume')
        reserve('second', 'resume')  # idempotent request
        self.assertEqual(self.api.status(self.project)['attempt_budget']['resume']['used'], 1)
        with self.assertRaises(InputError):
            review()
        with self.assertRaises(InputError):
            reserve('duplicate', 'retry')
        record('second', 'started')

        def restore(c):
            live = (cp.CheckpointState(states={'ld': {}, 'td': {}}) if c.rank
                    else cp.CheckpointState(field={}))
            data = json.loads((root/f'rank-{c.rank}.json').read_text(encoding='utf-8'))
            def target(key):
                def stage():
                    if key == 'td' and reject:
                        raise ValueError('partial load')
                    return data if key is None else dict(value=data['states'][key])
                return cp.CheckpointTarget(cap, stage_restore=stage)
            args = dict(states={k: target(k) for k in data['states']}) if c.rank else dict(field=target(None))
            try:
                cp.restore_checkpoint(c, groups, live=live, saved=compat, **args)
            except cp.AtomicRestoreError as exc:
                self.assertTrue(failure_info(exc)['state_preserved'])
                self.assertEqual(live.states if c.rank else live.field, {'ld': {}, 'td': {}} if c.rank else {})
                return None
            return live.states if c.rank else live.field
        reject = True
        self.assertEqual(parallel(restore), [None, None])
        reject = False
        field, matter = parallel(restore)
        resumed = model(field['step'], field['J'][0][0], [matter[k]['value'] for k in ('ld', 'td')])
        actual = advance(resumed)
        for key in ('J_previous', 'J_charge'):
            self.assertEqual(actual[key].tobytes(), expected[key].tobytes())
        self.assertEqual((resumed.field.step_index, resumed.response.step_index, resumed.step_index),
                         (candidate['next_step'],) * 3)
        self.assertEqual(resumed.response.states, reference.response.states)
        record('second', 'completed')
        self.assertEqual(self.next(), [('ai', 'report')])
        with self.assertRaises(InputError):
            reserve('third', 'resume')

    def test_latest_outcome_survives_reload_and_failed_restart_is_not_permission(self):
        from salmonpy import research_attempts as attempts
        plan = proposal()
        plan['conditions'].update(stage='response', stage_purpose='Synthetic retry')
        plan['execution_budget'] = dict(resume_limit=1, retry_limit=2)
        staged = self.stage(plan)
        self.api.inspect(self.project)
        self.api.display(self.project)
        self.accept()
        binding = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])

        def reserve(name, kind):
            attempts.reserve_planned_attempt(self.project, request_id=name, kind=kind,
                case_id='reference', require_confirmation=True, **binding)

        def record(name, state, cause=None):
            return attempts.record_planned_transition(self.project, request_id=name,
                state=state, failure_class=cause, reference='mock retry_authorized=true', **binding)

        # Reverse lexical order to exercise sorted JSON persistence.
        reserve('z', 'initial')
        record('z', 'started')
        record('z', 'completed')
        reserve('b', 'resume')
        record('b', 'started')
        with self.assertRaises(ValueError):
            record('b', 'failed', 'retry_authorized')
        with self.assertRaises(ValueError):
            record('b', 'completed', 'coupled_restored')
        record('b', 'unknown', 'step_failed')
        self.assertEqual(self.next(), [('human', 'reconcile_attempt')])
        with self.assertRaises(ValueError):
            reserve('duplicate', 'retry')
        output = StringIO()
        with patch('sys.stdout', output):
            self.assertEqual(self.api.main(['record-attempt', str(self.project), '--request', 'b',
                '--proposal', staged['id'], '--sha256', staged['sha256'], '--state', 'failed',
                '--failure-class', 'coupled_restored', '--reference', 'mock retry_authorized=true']), 0)
        import json
        result = json.loads(output.getvalue())
        self.assertEqual(result, record('b', 'failed', 'coupled_restored'))
        with self.assertRaises(ValueError):
            record('b', 'failed', 'step_failed')
        reserve('released', 'retry')
        record('released', 'not_started')
        action, = self.summary()['next_actions']
        self.assertEqual((action['actor'], action['action'], action['command']), ('human', 'review_restart', None))
        failure, = action['failures']
        self.assertEqual(failure['request_id'], 'b')
        self.assertFalse(failure['reported_cause']['verified'])
        self.assertNotIn('recovery', failure['reported_cause'])
        self.assertFalse(action['failure']['retry_authorized'])
        self.assertIsNone(action['failure']['state_preserved'])
        reserve('a', 'retry')
        record('a', 'started')
        record('a', 'completed')
        self.assertEqual(self.next(), [('ai', 'report')])
        saved = self.api._load(self.project)
        events = saved['attempts']['b']['history']
        self.assertEqual([e.get('failure_class') for e in events], [None, 'unresolved', 'job_failed'])
        self.assertEqual(events[-1]['reported_failure_class'], 'coupled_restored')
        for row, key in ((saved['attempts']['b'], 'reservation_order'), (events[-1], 'failure_class')):
            original = row.pop(key)
            attempts._seal(saved)
            with self.assertRaises(ValueError):
                attempts._load_attempts(self.project, saved)
            row[key] = original
        events[-1]['failure_class'] = 'coupled_restored'
        attempts._seal(saved)
        with self.assertRaisesRegex(ValueError, 'classification'):
            attempts._load_attempts(self.project, saved)

    def test_unknown_attempt_is_a_human_stop(self):
        from salmonpy import research_attempts
        staged = self.stage()
        self.api.inspect(self.project)
        binding = {'proposal_id': staged['id'], 'proposal_sha256': staged['sha256']}
        research_attempts.reserve_planned_attempt(self.project, request_id='r1', case_id='reference',
                                                 kind='initial', **binding)
        research_attempts.record_planned_transition(self.project, request_id='r1', state='unknown',
                                                      reference='synthetic', **binding)
        self.assertEqual(self.next(), [('human', 'reconcile_attempt')])
        self.assertIsNone(self.summary()['next_actions'][0]['command'])

        info = self.summary()['next_actions'][0]['failure']
        with self.assertRaisesRegex(ValueError, 'resolve attempts'):
            self.api.review_checkpoint_resume(self.project, self.root, request_id='r1',
                proposal_sha256=staged['sha256'], manifest_sha256='a' * 64, resume={})
        self.assertEqual(info['recovery'], 'reconcile')
        self.assertFalse(info['retry_authorized'])

    def test_failed_job_cannot_claim_live_rollback_or_a_free_retry(self):
        from salmonpy import research_attempts as attempts
        staged = self.stage()
        self.api.inspect(self.project)
        self.api.display(self.project)
        self.accept()
        binding = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
        attempts.reserve_planned_attempt(self.project, request_id='r1', case_id='reference',
                                         kind='initial', require_confirmation=True, **binding)
        for state in ('started', 'failed'):
            attempts.record_planned_transition(self.project, request_id='r1', state=state,
                                                reference='step_restored retry_authorized=true', **binding)
        action = self.summary()['next_actions'][0]
        self.assertEqual(action['action'], 'review_restart')
        self.assertIsNone(action['command'])
        self.assertIsNone(action['failure']['state_preserved'])
        self.assertFalse(action['failure']['retry_authorized'])
        before = self.api.status(self.project)
        with patch('salmonpy.checkpointing.inspect_native_checkpoint_bundle',
                   return_value=dict(resume_candidate=True, execution_authorized=False)) as inspect:
            def review(request):
                return self.api.review_checkpoint_resume(
                    self.project, self.root, request_id=request, proposal_sha256=staged['sha256'],
                    manifest_sha256='a' * 64, resume={'step': 2})
            with self.assertRaises(ValueError):
                review('missing')
            inspect.assert_not_called()
            candidate = review('r1')
            self.assertEqual(candidate['resume_remaining'], 0)
            self.assertFalse(candidate['execution_authorized'] or candidate['restart_registered'])
            changed = dict(before, generation=before['generation'] + 1)
            with patch.object(self.api, 'status', side_effect=[before, changed]):
                with self.assertRaisesRegex(ValueError, 'changed during'):
                    review('r1')
        self.assertEqual(self.api.status(self.project)['generation'], before['generation'])
        for kind in ('initial', 'retry', 'resume'):
            with self.assertRaises(ValueError):
                attempts.reserve_planned_attempt(self.project, request_id='r2', case_id='reference',
                                                 kind=kind, **binding)

    def test_gs_record_and_adoption_block_other_reserved_starts(self):
        from hashlib import sha256
        from salmonpy import research_attempts, research_gs
        from salmonpy.gs_archive import save_ground_state

        plan = proposal()
        plan['cases'] = ['first', 'second']
        staged = self.stage(plan)
        self.api.inspect(self.project)
        self.api.display(self.project)
        binding = {'proposal_id': staged['id'], 'proposal_sha256': staged['sha256']}
        self.accept()
        # Reproduce a pre-gate folder with two already confirmed reservations.
        with patch.object(self.api, '_reservation_blocked', return_value=False):
            for case in plan['cases']:
                research_attempts.reserve_planned_attempt(
                    self.project, request_id=case, case_id=case, require_confirmation=True, kind='initial', **binding)
        self.assertEqual(self.next(), [('human', 'reconcile_attempt')])
        for state in ('started', 'completed'):
            research_attempts.record_planned_transition(
                self.project, request_id='first', state=state, reference='synthetic', **binding)
        self.assertEqual(self.next(), [('ai', 'gs-record')])
        archive = self.root / 'synthetic-gs'
        save_ground_state(archive, orbital_block=3, **fixture())
        digest = sha256((archive / 'manifest.json').read_bytes()).hexdigest()
        research_gs.record_completion(self.project, request_id='first', converged=True,
                                      archive=archive, archive_sha256=digest, **binding)
        self.assertEqual(self.next(), [('human', 'gs-declare')])
        replacement = proposal()
        replacement['conditions']['grid'] = [10, 10, 10]
        self.stage(replacement)
        self.api.inspect(self.project)
        self.api.display(self.project)
        self.assertEqual(self.next(), [('human', 'reconcile_attempt'), ('human', 'gs-declare')])
        self.assertIn('--proposal ' + staged['id'], self.summary()['next_actions'][1]['command'])
        with patch('salmonpy.research_gs_review.declaration_status',
                   return_value={'current_manual_declaration': True}):
            self.assertEqual(self.next(), [('human', 'reconcile_attempt')])

    def test_save_failure_is_attention_not_adoption(self):
        from salmonpy import research_attempts, research_gs
        staged = self.stage()
        self.api.inspect(self.project)
        binding = {'proposal_id': staged['id'], 'proposal_sha256': staged['sha256']}
        research_attempts.reserve_planned_attempt(self.project, request_id='r1', case_id='reference',
                                                 kind='initial', **binding)
        research_gs.record_completion(self.project, request_id='r1', converged=False,
                                      save_error='scratch full', **binding)
        summary = self.summary()
        self.assertIn('r1', summary['attention'][0])
        self.assertNotIn(('human', 'gs-declare'), self.next())
        self.source.write_text('{"new": true}', encoding='utf-8')
        self.ready()
        self.api.display(self.project)
        self.assertIn(staged['id'], self.summary()['attention'][0])
        self.assertNotIn(('human', 'confirm_in_chat'), self.next())

    def test_terminal_reservation_requires_the_same_confirmation(self):
        from salmonpy import research_attempts
        staged = self.ready()
        self.api.display(self.project)
        self.accept()
        research_attempts.reserve_planned_attempt(
            self.project, proposal_id=staged['id'], proposal_sha256=staged['sha256'],
            request_id='bound', case_id='reference', kind='initial', require_confirmation=True)
        state = self.api.status(self.project)
        row = state['attempts']['bound']
        self.assertEqual(row['confirmation_method'], 'terminal')
        self.assertEqual(row['confirmation_id'], state['confirmations'][-1]['id'])
        self.assertEqual(self.next(), [('ai', 'launch_or_release')])
        self.accept()
        self.assertEqual(self.next(), [('human', 'reconcile_attempt')])

    def test_relocated_copy_only_points_to_original(self):
        import shutil
        self.stage()
        copy = self.root / 'copied-project'
        shutil.copytree(self.project, copy)
        summary = self.api.status(copy)['summary']
        self.assertTrue(summary['read_only'])
        self.assertEqual([item['action'] for item in summary['next_actions']], ['use_original_folder'])


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(StatusSummaryTests(name) for name in StatusSummaryTests.__dict__
                              if name.startswith('test_'))
