"""Only a counter stub writes in a temporary trial directory. No job submission."""
from contextlib import redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import unittest
from unittest.mock import patch

import test_research
from salmonpy import research_attempts as attempts, research_scheduler as jobs


_STUB = """
import json, sys
from pathlib import Path
from salmonpy import research_scheduler as jobs
ticket = json.loads(sys.argv[1])
status = jobs.begin(ticket, __file__)
if status:
    raise SystemExit(status)
with (Path(ticket['directory']) / 'counter').open('a', encoding='utf-8') as out:
    print('once', file=out)
"""


@unittest.skipUnless(os.name == 'posix', 'research reservations require POSIX locking')
class ResumeHandoffTests(unittest.TestCase):
    def test_checkpoint_before_srun(self):
        from salmonpy import research_attempts as attempts, research_slurm as slurm
        from test_research_chat import resume_fixture, damage
        from test_research_slurm import SlurmTests
        import shlex
        for fault in ('corrupt', 'missing', 'swap', None):
            with self.subTest(fault=fault):
                case = SlurmTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                case.run_accept()
                view = case.api.status(case.project)
                entry = case.api._load(case.project)['proposals'][view['latest']]['proposal']
                args = dict(request_id='source', proposal_id=entry['id'], proposal_sha256=entry['sha256'])
                attempts.reserve_planned_attempt(case.project, case_id='reference', kind='initial',
                                                 require_confirmation=True, **args)
                for state in ('started', 'completed'):
                    attempts.record_planned_transition(case.project, state=state, reference='mock', **args)
                payload, spec = resume_fixture(case, entry['sha256'])
                case.plan.update(checkpoint_resume=spec, execution_budget=dict(resume_limit=1))
                case.plan['slurm']['kind'] = 'resume'
                case.prepare_proposal()
                with patch('salmonpy.research_slurm.time.sleep', side_effect=lambda _: case.run_accept()), patch(
                        'salmonpy.research_slurm.subprocess.run',
                        return_value=subprocess.CompletedProcess([], 0, '421;cluster\n', '')) as submit:
                    tracked = case.wait()
                self.assertIn('--direct-resume ' + shlex.quote(str(payload.parent.resolve())), submit.call_args.args[0][-1])
                directory = Path(tracked['directory'])
                for name in ('.started', '.launch-claim'):
                    (directory / name).mkdir()
                if fault:
                    damage(payload, fault)
                with patch.dict(os.environ, {'SLURM_JOB_ID': '421'}, clear=True), case._launch_poll(tracked):
                    if fault:
                        with self.assertRaisesRegex(ValueError, 'checkpoint'):
                            slurm._claim_start(case.project, tracked['request_id'])
                    else:
                        slurm._claim_start(case.project, tracked['request_id'])
                        with self.assertRaises(ValueError):
                            slurm._claim_start(case.project, tracked['request_id'])
                self.assertEqual((directory / '.started/verified.json').exists(), not fault)
                if not fault:
                    (directory / '.started').rename(directory / 'lost')
                    with case._launch_poll(tracked):
                        slurm.job_status(case.project, tracked['request_id'])
                    row = case.api.status(case.project)['attempts'][tracked['request_id']]
                    self.assertEqual(row['history'][-1]['failure_class'], 'unresolved')


@unittest.skipUnless(os.name == 'posix', 'research reservations require POSIX locking')
class SchedulerTests(unittest.TestCase):
    stage = test_research.ResearchTests.stage
    ready = test_research.ResearchTests.ready

    def setUp(self):
        test_research.ResearchTests.setUp(self)
        proposal = self.ready()
        self.scope = dict(proposal_id=proposal['id'], proposal_sha256=proposal['sha256'])
        self.script = self.root / 'stub.py'
        self.script.write_text(_STUB, encoding='utf-8')
        self.reserve('trial')
        self.ticket = jobs.prepare_attempt(self.project, self.root, script=self.script,
                                           request_id='trial', **self.scope)
        self.path = Path(self.ticket['directory'])

    def reserve(self, request):
        return attempts.reserve_planned_attempt(self.project, request_id=request,
            case_id='reference', kind='initial', **self.scope)

    def stub(self, job='101'):
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]), SLURM_JOB_ID=job)
        env.pop('PBS_JOBID', None)
        env.pop('SLURM_RESTART_COUNT', None)
        return subprocess.Popen([sys.executable, '-B', str(self.script), json.dumps(self.ticket)],
                                env=env, cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def wait(self, process):
        _, err = process.communicate(timeout=15)
        self.assertIn(process.returncode, (0, jobs.DUPLICATE, jobs.MISMATCH, jobs.CANCELLED), err)
        return process.returncode

    def begin(self, job='101'):
        with patch.dict(os.environ, {'SLURM_JOB_ID': job}, clear=True):
            code = jobs.begin(self.ticket, self.script)
            if code == 0:
                self.token = jobs.record_execution(self.ticket)
            return code

    def finish(self, code=0, saved=True, job='101'):
        with patch.dict(os.environ, {'SLURM_JOB_ID': job}, clear=True):
            Path(self.ticket['directory'], 'result.json').write_bytes(b'{"ok":true}')
            jobs.finish(self.ticket, execution_token=getattr(self, 'token', None),
                        exit_code=code, saved=saved, artifacts=['result.json'])

    def read(self):
        return jobs.ingest(self.project, request_id='trial')

    def manual(self, action, job='101'):
        with patch('sys.stdin.isatty', return_value=True), patch('sys.stdout', StringIO()) as out, \
                patch('builtins.input', side_effect=[job, 'synthetic accounting record', action]):
            out.isatty = lambda: True
            return jobs.manual_record(self.project, request_id='trial', action=action)

    def test_handoff_write_matrix(self):
        from itertools import product
        for phase, journal_error, poll in product(('ok', 'before', 'after'), (False, True), (False, True)):
            with self.subTest(phase=phase, journal_error=journal_error, poll=poll):
                case = SchedulerTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                save, publish = jobs._save, jobs._publish

                def write(root, state):
                    commit = 'ledger_claim' in state['attempts']['trial']['scheduler']
                    if commit and phase == 'before':
                        raise OSError('ledger unavailable')
                    save(root, state)
                    if commit and phase == 'after':
                        raise OSError('commit acknowledgment lost')

                def emit(path, data, **kwargs):
                    if journal_error and path.name == 'handoff-error.json':
                        raise OSError('journal unavailable')
                    publish(path, data, **kwargs)
                    if poll and path.name == 'start.json' and data['inputs'] == 'checking':
                        self.assertEqual(case.read()['state'], 'unknown')

                with patch.object(jobs, '_save', write), patch.object(jobs, '_publish', emit), redirect_stderr(StringIO()):
                    self.assertEqual(case.begin(), 0 if phase == 'ok' else jobs.RECORD_ERROR)
                self.assertEqual((case.path / 'handoff-error.json').exists(), phase != 'ok' and not journal_error)
                for _ in range(2):
                    self.assertEqual(case.read()['state'], 'started' if phase == 'ok' else 'unknown')
                self.assertEqual(case.begin(), jobs.DUPLICATE)

    def test_race_and_repeat(self):
        processes = [self.stub('101'), self.stub('102')]
        results = sorted(self.wait(p) for p in processes)
        self.assertIn(results, ([0, jobs.DUPLICATE], [jobs.DUPLICATE] * 2))
        self.assertEqual(self.wait(self.stub('103')), jobs.DUPLICATE)
        counter = self.path / 'counter'
        self.assertEqual(counter.read_bytes() if counter.exists() else b'', b'once\n' * results.count(0))
        self.assertEqual(len(list((self.path / 'duplicates').iterdir())), 2)
        self.assertEqual(self.read()['state'], 'unknown')
        self.assertIn('duplicate_submission', self.api.display(self.project)['launch_blockers'])
        self.assertEqual(attempts.planned_attempts(self.project, **self.scope)['usage']['initial'], 1)
        with self.assertRaises(ValueError):
            self.reserve('again')

    def test_claim_blocks_replay_before_first_import(self):
        self.assertEqual(self.wait(self.stub()), 0)
        claim = self.path / 'launch-claim.json'
        original = claim.read_bytes()
        (self.path / 'started').rename(self.path / 'lost')
        self.assertEqual(self.wait(self.stub()), jobs.DUPLICATE)
        self.assertEqual(self.wait(self.stub('102')), jobs.DUPLICATE)
        self.assertFalse((self.path / 'started').exists())
        self.assertEqual(claim.read_bytes(), original)
        self.assertEqual((self.path / 'counter').read_text(encoding='utf-8'), 'once\n')
        row = self.read()
        self.assertEqual(row['state'], 'unknown')
        self.assertIn('missing_start', row['scheduler']['blockers'])
        with self.assertRaises(ValueError):
            self.manual('never_ran')

    def test_original_publisher_continues_after_early_recheck(self):
        publish = jobs._publish

        def poll(path, data, **kwargs):
            if path.name == 'launch-claim.json':
                for _ in range(2):
                    row = self.read()
                    self.assertEqual(row['state'], 'unknown')
                    self.assertEqual(row['scheduler']['publishing_claim'], jobs._hash(data))
                self.assertTrue(row['scheduler']['start_rechecked'])
            publish(path, data, **kwargs)

        with patch.object(jobs, '_publish', poll):
            self.assertEqual(self.begin(), 0)
        row = self.read()
        self.assertEqual(row['scheduler']['publishing_claim'], row['scheduler']['ledger_claim'])
        self.finish()
        self.assertEqual(self.read()['state'], 'completed')
        self.assertEqual(self.begin(), jobs.DUPLICATE)

    def test_lost_publication_cannot_be_reacquired(self):
        from itertools import product
        for phase, polls, after, job in product(('launch-claim.json', 'start.json'), (0, 2),
                                                (False, True), ('101', '102')):
            with self.subTest(phase=phase, polls=polls, after=after, job=job):
                case = SchedulerTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                publish = jobs._publish

                def interrupt(path, data, **kwargs):
                    if path.name == phase:
                        raise OSError('interrupted publication')
                    publish(path, data, **kwargs)

                with patch.object(jobs, '_publish', interrupt), redirect_stderr(StringIO()):
                    self.assertEqual(case.begin(), jobs.RECORD_ERROR)
                original = case.api._load(case.project)['attempts']['trial']['scheduler']
                self.assertIn('publishing_claim', original)
                self.assertNotIn('ledger_claim', original)
                for _ in range(polls):
                    self.assertEqual(case.read()['state'], 'unknown')
                for name in ('started', 'launch-claim.json'):
                    if (case.path / name).exists():
                        (case.path / name).rename(case.path / ('lost-' + name))
                if after:
                    case.read()
                self.assertEqual(case.begin(job), jobs.DUPLICATE)
                row = case.api._load(case.project)['attempts']['trial']
                self.assertEqual(row['state'], 'unknown')
                self.assertIn('missing_start', row['scheduler']['blockers'])
                self.assertEqual(row['scheduler']['publishing_claim'], original['publishing_claim'])
                self.assertFalse((case.path / 'started').exists())
                with self.assertRaises(ValueError):
                    case.manual('never_ran')

    def test_interrupted_start_publication_cannot_replay(self):
        publish = jobs._publish

        def interrupt(path, data, **kwargs):
            if path.name == 'start.json':
                raise OSError('mock interrupted receipt')
            publish(path, data, **kwargs)

        with patch.object(jobs, '_publish', side_effect=interrupt), redirect_stderr(StringIO()):
            self.assertEqual(self.begin(), jobs.RECORD_ERROR)
        (self.path / 'started').rename(self.path / 'lost')
        self.assertEqual(self.wait(self.stub()), jobs.DUPLICATE)
        self.assertFalse((self.path / 'counter').exists())
        self.assertEqual(self.read()['state'], 'unknown')

    def test_claim_alone_blocks_cancellation(self):
        self.manual('queued')
        self.assertEqual(self.begin(), 0)
        (self.path / 'started').rename(self.path / 'lost')
        with self.assertRaises(ValueError):
            self.manual('never_ran')
        self.assertEqual(self.read()['state'], 'unknown')
        self.assertEqual(self.begin(), jobs.DUPLICATE)

    def test_corrupt_claim_blocks_completion_and_replay(self):
        self.assertEqual(self.begin(), 0)
        (self.path / 'launch-claim.json').write_text('{}', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.finish()
        self.assertEqual(self.read()['state'], 'unknown')
        self.assertEqual(self.begin(), jobs.DUPLICATE)

    def test_marker_creation_error(self):
        with patch.object(Path, 'mkdir', side_effect=PermissionError('denied')), patch('sys.stderr', StringIO()) as err:
            self.assertEqual(self.begin(), jobs.RECORD_ERROR)
            self.assertIn('denied', err.getvalue())
        self.assertIn('missing_start', self.read()['scheduler']['blockers'])
        self.assertEqual(self.begin('102'), jobs.DUPLICATE)

    def test_input_changed(self):
        Path(self.ticket['snapshot_directory'], 'input.json').write_text('{}', encoding='utf-8')
        self.assertEqual(self.wait(self.stub()), jobs.MISMATCH)
        self.assertTrue((self.path / 'started').is_dir())
        self.assertFalse((self.path / 'counter').exists())
        self.assertEqual(self.read()['state'], 'failed')

    @patch.dict(os.environ, CODEX_THREAD_ID='', CLAUDECODE='')
    def test_status_distinguishes_publication_and_persistent_conflict(self):
        def action():
            self.assertEqual(self.read()['state'], 'unknown')
            item, = self.api.status(self.project)['summary']['next_actions']
            return item['actor'], item['action'], item['command']
        (self.path / 'started').mkdir()
        self.assertEqual(action()[:2], ('ai', 'ingest-scheduler'))
        self.assertEqual(self.begin('102'), jobs.DUPLICATE)
        for _ in range(2):
            self.assertEqual(action(), ('human', 'reconcile_attempt', None))
        with self.assertRaises(ValueError):
            self.manual('never_ran')

    def test_single_recheck_then_operator(self):
        import shlex
        from contextlib import redirect_stdout
        (self.path / 'started').mkdir()
        self.assertEqual(self.read()['state'], 'unknown')
        for _ in range(2):
            item, = self.api.status(self.project)['summary']['next_actions']
            self.assertEqual((item['actor'], item['action']), ('ai', 'ingest-scheduler'))
        with redirect_stdout(StringIO()):
            self.assertEqual(self.api.main(shlex.split(item['command'])[3:]), 0)
        for _ in range(2):
            item, = self.api.status(self.project)['summary']['next_actions']
            self.assertEqual((item['actor'], item['action'], item['command']),
                             ('human', 'reconcile_attempt', None))
            self.assertEqual(self.read()['state'], 'unknown')
        with self.assertRaises(ValueError):
            self.manual('never_ran')
        self.assertEqual(self.begin('102'), jobs.DUPLICATE)

    def test_no_thread_only_prepares_an_unconfirmed_stub(self):
        self.project = self.root / 'offline'
        self.api.prepare(self.project, task_id='research_crystal_workflow', purpose='mock')
        staged = self.ready()
        self.scope = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
        self.reserve('offline')
        ticket = jobs.prepare_attempt(self.project, self.root, script=self.script,
                                      request_id='offline', **self.scope)
        self.assertFalse(ticket['execution_authorized'])
        summary = self.api.status(self.project)['summary']
        self.assertTrue(self.api._reservation_blocked(summary))
        self.assertTrue(self.api._review_blocked(summary, planning_request='other'))

    def test_legacy_mixed_stage_cannot_prepare_trial(self):
        self.project = self.root / 'legacy'
        self.api.prepare(self.project, task_id='research_mixed_workflow', purpose='mock')
        with patch.object(self.api, '_stage_error', return_value=None):
            staged = self.stage(dict(test_research.proposal(), stages=['GS', 'FDTD']))
        self.scope = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
        self.api.inspect(self.project)
        self.reserve('legacy')
        before = set(self.root.glob('trial-*'))
        with self.assertRaisesRegex(ValueError, 'outstanding review'):
            jobs.prepare_attempt(self.project, self.root, script=self.script, request_id='legacy', **self.scope)
        self.assertEqual(before, set(self.root.glob('trial-*')))

    def test_residual_requirement_follows_owning_stage(self):
        for name, task, stage, expected in (
                ('gs', 'gs', 'GS', 'failed'), ('response', 'gs', 'RT', 'completed'),
                ('ld', 'optical_fdtd', 'LD+FDTD', 'completed'), ('mixed', 'mixed', 'FDTD', 'completed')):
            with self.subTest(name=name):
                self.project = self.root / name
                self.api.prepare(self.project, task_id='research_' + task + '_workflow', purpose='mock')
                plan = dict(test_research.proposal(), stage=stage)
                if task == 'mixed':
                    plan['conditions']['tddft_ids'] = []
                staged = self.stage(plan)
                self.scope = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
                self.api.inspect(self.project)
                self.reserve('trial')
                self.ticket = jobs.prepare_attempt(self.project, self.root, script=self.script,
                                                   request_id='trial', **self.scope)
                self.assertEqual(self.begin(), 0)
                self.finish()
                self.stage()
                self.assertEqual(self.read()['state'], expected)

    def test_queued_then_completed(self):
        self.assertEqual(self.manual('queued')['state'], 'reserved')
        self.assertEqual(self.begin(), 0)
        self.assertEqual(self.read()['state'], 'started')
        self.finish()
        result = self.read()
        self.assertEqual(result['state'], 'completed')
        self.assertEqual(result, self.read())
        self.assertEqual(result['scheduler']['finish']['artifacts'], ['result.json'])

    def test_end_without_previous_import(self):
        self.begin()
        self.finish(9)
        result = self.read()
        self.assertEqual(result['state'], 'failed')
        self.assertEqual(result['scheduler']['start']['job_id'], '101')

    def test_save_incomplete(self):
        self.begin()
        self.finish(saved=False)
        self.assertEqual(self.read()['state'], 'failed')

    def test_timeout_needs_operator(self):
        self.begin()
        self.assertEqual(self.read()['state'], 'started')
        self.assertEqual(self.manual('ended')['state'], 'failed')

    def test_ended_without_start_cannot_be_released(self):
        self.assertEqual(self.manual('ended')['state'], 'unknown')
        self.assertIn('missing_start', self.read()['scheduler']['blockers'])
        with self.assertRaises(ValueError):
            self.manual('never_ran')
        self.assertFalse((self.path / 'cancelled.json').exists())
        self.assertEqual(self.read()['state'], 'unknown')
        with self.assertRaises(ValueError):
            self.reserve('other')

    def test_late_job_id_cannot_identify_anonymous_receipts(self):
        self.assertEqual(self.begin(''), 0)
        self.finish(job='')
        self.assertEqual(self.read()['state'], 'completed')
        self.assertEqual(self.manual('queued')['state'], 'unknown')
        self.assertIn('job_id_mismatch', self.read()['scheduler']['blockers'])
        self.assertEqual(self.read()['state'], 'unknown')

    def test_ended_conflicts_with_finish_in_same_import(self):
        self.assertEqual(self.begin(), 0)
        self.finish()
        self.assertEqual(self.manual('ended')['state'], 'unknown')
        self.assertIn('finish_conflicts_with_ended', self.read()['scheduler']['blockers'])
        self.assertEqual(self.read()['state'], 'unknown')

    def test_finish_after_ended_stays_disputed(self):
        self.assertEqual(self.begin(), 0)
        self.assertEqual(self.manual('ended')['state'], 'failed')
        with self.assertRaises(ValueError):
            self.finish()
        self.assertFalse((self.path / 'started/finish.json').exists())
        self.assertEqual(self.read()['state'], 'failed')

    def test_registered_job_requires_runtime_identity(self):
        self.manual('queued')
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(jobs.begin(self.ticket, self.script), jobs.MISMATCH)
        self.assertFalse((self.path / 'counter').exists())

    def test_mismatched_job(self):
        self.manual('queued', '102')
        self.assertEqual(self.wait(self.stub('101')), jobs.MISMATCH)
        self.assertFalse((self.path / 'counter').exists())
        self.assertEqual(self.read()['state'], 'unknown')
        self.assertIn('job_id_mismatch', self.api.display(self.project)['launch_blockers'])
        with self.assertRaises(ValueError):
            self.reserve('another')

    def test_replacement_checks_prior_before_launch(self):
        for poll in (False, True):
            for late in (False, True):
                with self.subTest(poll=poll, late=late):
                    case = SchedulerTests()
                    self.addCleanup(case.doCleanups)
                    case.setUp()
                    case.manual('never_ran')
                    case.reserve('replacement')
                    case.ticket = jobs.prepare_attempt(case.project, case.root, script=case.script,
                                                      request_id='replacement', **case.scope)
                    if late:
                        (case.path / 'started').mkdir()
                    if poll:
                        case.read()
                    self.assertEqual(case.begin('102'), jobs.MISMATCH if late else 0)
                    old = case.api._load(case.project)['attempts']['trial']
                    self.assertEqual(old['state'], 'unknown' if late else 'not_started')
                    self.assertEqual(case.begin('102'), jobs.DUPLICATE)

    def test_rejected_release_keeps_duplicate_evidence(self):
        self.assertEqual(self.begin(), 0)
        self.finish()
        self.assertEqual(self.read()['state'], 'completed')
        self.assertEqual(self.begin('102'), jobs.DUPLICATE)
        with self.assertRaises(ValueError):
            self.manual('never_ran')
        row = self.api._load(self.project)['attempts']['trial']
        self.assertEqual(row['state'], 'unknown')
        self.assertIn('duplicate_submission', row['scheduler']['blockers'])
        self.assertEqual(row['scheduler']['declarations'], [])

    def test_late_start_after_release_blocks_replacement(self):
        self.manual('never_ran')
        self.assertEqual(self.read()['state'], 'not_started')
        self.reserve('replacement')
        (self.path / 'started').mkdir()
        self.assertIn('activity_after_release', self.read()['scheduler']['blockers'])
        (self.path / 'started').rename(self.path / 'parked')
        self.assertEqual(self.read()['state'], 'unknown')
        state = self.api._load(self.project)
        self.assertEqual(state['attempts']['replacement']['state'], 'reserved')
        with self.assertRaisesRegex(ValueError, 'unresolved scheduler'):
            jobs._check_batch_start(state, 'replacement')
        self.assertEqual(self.begin(), jobs.CANCELLED)

    def test_missing_cancellation_after_release(self):
        self.manual('never_ran')
        marker = self.path / 'cancelled.json'
        parked = marker.rename(self.path / 'parked')
        self.assertEqual(self.read()['state'], 'unknown')
        parked.rename(marker)
        self.assertEqual(self.read()['state'], 'unknown')

    def test_matched_replaced_before_first_import(self):
        self.assertEqual(self.begin(), 0)
        marker = self.path / 'started/start.json'
        start = jobs._read(marker)
        jobs._publish(marker, dict(start, inputs='mismatch'), replace=True)
        self.assertIn('handoff_changed', self.read()['scheduler']['blockers'])
        jobs._publish(marker, start, replace=True)
        self.assertEqual(self.read()['state'], 'unknown')
        self.assertEqual(self.begin(), jobs.DUPLICATE)

    def test_late_cancel_record_conflicts_with_completion(self):
        self.assertEqual(self.begin(), 0)
        self.finish()
        self.assertEqual(self.read()['state'], 'completed')
        record = self.path / 'cancelled.json'
        jobs._publish(record, dict(action='never_ran', job_id='101'))
        self.assertIn('cancellation_conflicts_with_start', self.read()['scheduler']['blockers'])
        record.rename(self.path / 'parked')
        self.assertEqual(self.read()['state'], 'unknown')

    def test_cancel_returns_one_slot_and_disables_old_ticket(self):
        self.assertEqual(self.read()['state'], 'reserved')
        with self.assertRaises(ValueError):
            attempts.record_planned_transition(self.project, request_id='trial',
                state='not_started', reference='bypass', **self.scope)
        with self.assertRaises(ValueError):
            self.reserve('other')
        self.manual('queued')
        self.assertEqual(self.manual('never_ran')['state'], 'not_started')
        self.assertEqual(self.wait(self.stub()), jobs.CANCELLED)
        self.assertFalse((self.path / 'counter').exists())
        self.assertEqual(self.reserve('other')['usage']['initial'], 1)

    def _poll_before_receipt(self, *, ended=False, replace_record=False):
        publish = jobs._publish

        def race(path, data, **kwargs):
            if path.name == 'start.json' and data['inputs'] == 'checking':
                for _ in range(2):
                    row = self.read()
                    self.assertEqual(row['state'], 'unknown')
                    self.assertEqual(row['scheduler']['blockers'], ['incomplete_start'])
                if ended:
                    self.manual('ended')
                if replace_record:
                    data = dict(data, host='different-' + data['host'])
            publish(path, data, **kwargs)

        with patch.object(jobs, '_publish', side_effect=race):
            return self.begin()

    def test_poll_between_marker_and_receipt(self):
        self.manual('queued')
        self.assertEqual(self._poll_before_receipt(), 0)
        self.assertEqual(self.read()['state'], 'started')
        self.finish()
        self.assertEqual(self.read()['state'], 'completed')
        self.assertEqual(self.begin(), jobs.DUPLICATE)

    def test_early_poll_does_not_override_wrong_job(self):
        self.manual('queued', '102')
        self.assertEqual(self._poll_before_receipt(), jobs.MISMATCH)
        self.assertIn('job_id_mismatch', self.read()['scheduler']['blockers'])

    def test_replaced_pending_receipt_rejected(self):
        self.assertEqual(self._poll_before_receipt(replace_record=True), jobs.MISMATCH)
        self.assertEqual(self.begin(), jobs.DUPLICATE)

    def test_ended_during_receipt_publication_stays_blocked(self):
        self.manual('queued')
        self.assertEqual(self._poll_before_receipt(ended=True), jobs.MISMATCH)
        self.assertIn('missing_start', self.read()['scheduler']['blockers'])

    def test_observed_receipt_disappearance_is_not_pending_publication(self):
        self.assertEqual(self.begin(), 0)
        self.assertEqual(self.read()['state'], 'started')
        receipt = self.path / 'started/start.json'
        parked = receipt.rename(self.path / 'parked')
        self.assertIn('missing_start', self.read()['scheduler']['blockers'])
        parked.rename(receipt)
        self.assertEqual(self.read()['state'], 'unknown')
        self.assertEqual(self.begin(), jobs.DUPLICATE)

    def test_marker_without_receipt_does_not_release(self):
        self.manual('queued')
        (self.path / 'started').mkdir()
        self.assertEqual(self.read()['state'], 'unknown')
        with self.assertRaises(ValueError):
            self.manual('never_ran')
        with self.assertRaises(ValueError):
            self.reserve('again')

    def test_late_duplicate_after_resume_preserves_both_attempts(self):
        self.begin()
        self.finish()
        self.assertEqual(self.read()['state'], 'completed')
        plan = test_research.proposal()
        plan['execution_budget'] = {'resume_limit': 2}
        revision = self.stage(plan)
        self.api.inspect(self.project)
        scope = dict(proposal_id=revision['id'], proposal_sha256=revision['sha256'])
        attempts.reserve_planned_attempt(self.project, request_id='next', case_id='reference',
                                         kind='resume', **scope)
        self.assertEqual(self.begin('102'), jobs.DUPLICATE)
        self.assertEqual(self.read()['state'], 'unknown')
        self.assertEqual(self.api.status(self.project)['attempts']['next']['state'], 'reserved')
        unresolved = self.api.status(self.project)['unresolved_attempts']
        conflict, = [row for row in unresolved if row['state'] == 'unknown']
        self.assertEqual(conflict['failure']['failure_class'], 'unresolved')
        self.assertFalse(conflict['failure']['retry_authorized'])
        attempts.record_planned_transition(self.project, request_id='next', state='not_started',
                                             reference='mock', **scope)
        with self.assertRaises(ValueError):
            attempts.reserve_planned_attempt(self.project, request_id='again', case_id='reference',
                                             kind='resume', **scope)

    def test_late_completion_old_proposal(self):
        self.begin()
        self.ready()
        self.finish()
        self.assertEqual(self.read()['state'], 'completed')
        self.assertEqual(self.api.status(self.project)['attempt_budget']['initial']['used'], 1)

    def test_finish_job_id_does_not_match(self):
        self.begin()
        self.finish()
        path = self.path / 'started' / 'finish.json'
        path.write_text(json.dumps(dict(json.loads(path.read_bytes()), job_id='other')), encoding='utf-8')
        self.assertEqual(self.read()['state'], 'unknown')
        self.assertIn('job_id_mismatch', self.api.status(self.project)['launch_blockers'])

    def test_foreign_finish_and_malformed_start(self):
        self.begin()
        self.finish()
        marker = self.path / 'started'
        path = marker / 'finish.json'
        original = path.read_bytes()
        path.write_text(json.dumps(dict(json.loads(original), request_id='other')), encoding='utf-8')
        self.assertEqual(self.read()['state'], 'unknown')
        path.write_bytes(original)
        (marker / 'start.json').write_text('{', encoding='utf-8')
        self.assertEqual(self.read()['state'], 'unknown')
        self.assertIn('invalid_scheduler_record', self.api.status(self.project)['launch_blockers'])

    def test_replaced_script(self):
        self.script.write_text(_STUB + '\n# changed', encoding='utf-8')
        self.assertEqual(self.wait(self.stub()), jobs.MISMATCH)
        self.assertFalse((self.path / 'counter').exists())
        self.assertEqual(self.read()['state'], 'failed')

    def test_missing_trial_is_not_proof_of_cancellation(self):
        self.manual('queued')
        self.path.rename(self.root / 'unavailable')
        with self.assertRaises(ValueError):
            self.manual('never_ran')
        self.assertEqual(self.read()['state'], 'unknown')
        with self.assertRaises(ValueError):
            self.reserve('another')

    def test_noninteractive_and_mismatched_cancellation_refused(self):
        self.manual('queued')
        with patch('sys.stdin.isatty', return_value=False), self.assertRaises(ValueError):
            jobs.manual_record(self.project, request_id='trial', action='never_ran')
        with self.assertRaises(ValueError):
            self.manual('never_ran', 'other')
        self.assertEqual(self.read()['state'], 'reserved')

    def test_stale_marker_after_start_cannot_release(self):
        self.begin()
        self.read()
        (self.path / 'started').rename(self.path / 'lost')
        with self.assertRaises(ValueError):
            self.manual('never_ran')
        self.assertEqual(self.read()['state'], 'unknown')

    def test_completion_requires_artifact_reference(self):
        self.begin()
        with patch.dict(os.environ, {'SLURM_JOB_ID': '101'}, clear=True):
            jobs.finish(self.ticket, execution_token=self.token, exit_code=0, saved=True, artifacts=[])
        self.assertEqual(self.read()['state'], 'failed')

    def test_start_races_with_cancellation(self):
        self.manual('queued')
        publish = jobs._publish
        def race(path, data, **kwargs):
            if path.name == 'cancelled.json':
                (self.path / 'started').mkdir()
            publish(path, data, **kwargs)
        with patch.object(jobs, '_publish', side_effect=race), self.assertRaises(ValueError):
            self.manual('never_ran')
        row = self.api._load(self.project)['attempts']['trial']
        self.assertEqual(row['state'], 'unknown')
        self.assertIn('cancellation_evidence_conflict', row['scheduler']['blockers'])
        (self.path / 'started').rename(self.path / 'parked')
        with self.assertRaises(ValueError):
            self.manual('never_ran')
        self.assertEqual(self.read()['state'], 'unknown')
        self.assertEqual(self.begin(), jobs.CANCELLED)
        with self.assertRaises(ValueError):
            self.reserve('again')

    def test_ledger_prevents_replay_after_loss_of_both_markers(self):
        self.assertEqual(self.wait(self.stub()), 0)
        for name in ('started', 'launch-claim.json'):
            (self.path / name).rename(self.path / ('lost-' + name))
        self.assertEqual(self.wait(self.stub()), jobs.DUPLICATE)
        self.assertEqual(self.wait(self.stub('102')), jobs.DUPLICATE)
        self.assertEqual((self.path / 'counter').read_bytes(), b'once\n')
        self.assertFalse((self.path / 'started').exists())
        row = self.read()
        self.assertEqual(row['state'], 'unknown')
        self.assertIn('missing_start', row['scheduler']['blockers'])
        with self.assertRaises(ValueError):
            self.manual('never_ran')

    def test_reservation_must_be_read_back_before_marker(self):
        from itertools import product
        for phase, poll in product(('before', 'after', 'silent'), (False, True)):
            with self.subTest(phase=phase, poll=poll):
                case = SchedulerTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                save = jobs._save

                def fail(root, project):
                    self.assertFalse((case.path / 'started').exists())
                    if phase == 'silent':
                        return
                    if phase == 'after':
                        save(root, project)
                    raise OSError('reservation unavailable')

                with patch.object(jobs, '_save', fail), redirect_stderr(StringIO()):
                    self.assertEqual(case.begin(), jobs.RECORD_ERROR)
                self.assertFalse((case.path / 'started').exists())
                if poll:
                    self.assertEqual(case.read()['state'], 'unknown')
                self.assertEqual(case.begin('102'), jobs.RECORD_ERROR)
                with self.assertRaises(ValueError):
                    case.manual('never_ran')
                self.assertEqual(case.read()['state'], 'unknown')

    def test_competing_launch_before_and_after_permission(self):
        from itertools import product
        for early, poll in product((False, True), repeat=2):
            with self.subTest(early=early, poll=poll):
                case = SchedulerTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                publish = jobs._publish

                def compete():
                    self.assertEqual(case.begin('102'), jobs.DUPLICATE)
                    if poll:
                        self.assertEqual(case.read()['state'], 'unknown')

                def emit(path, data, **kwargs):
                    publish(path, data, **kwargs)
                    if early and path.name == 'launch-claim.json':
                        compete()

                with patch.object(jobs, '_publish', emit):
                    self.assertEqual(case.begin(), jobs.DUPLICATE if early else 0)
                if not early:
                    compete()
                self.assertEqual((case.path / 'started' / 'verified.json').exists(), not early)
                row = case.api._load(case.project)['attempts']['trial']
                self.assertEqual(row['state'], 'unknown')
                self.assertIn('duplicate_submission', row['scheduler']['blockers'])
                self.assertEqual(case.begin('103'), jobs.DUPLICATE)

    def test_handoff_stop_evidence_independent_of_polling(self):
        for name, code, reason in (
                ('handoff-error.json', jobs.RECORD_ERROR, 'handoff_record_error'),
                ('cancelled.json', jobs.CANCELLED, 'cancellation_conflicts_with_start')):
            for phase in ('checking', 'matched'):
                outcomes = []
                for polls in (0, 1, 2):
                    with self.subTest(name=name, phase=phase, polls=polls):
                        case = SchedulerTests()
                        self.addCleanup(case.doCleanups)
                        case.setUp()
                        publish = jobs._publish

                        def emit(path, data, **kwargs):
                            publish(path, data, **kwargs)
                            if path.name != 'start.json':
                                return
                            if data['inputs'] == phase:
                                publish(case.path / name, {})
                            # The final write itself is under the lock.
                            if data['inputs'] == 'checking':
                                for _ in range(polls):
                                    case.read()

                        with patch.object(jobs, '_publish', emit):
                            self.assertEqual(case.begin(), code)
                        row = case.api._load(case.project)['attempts']['trial']
                        self.assertEqual(row['state'], 'unknown')
                        self.assertIn(reason, row['scheduler']['blockers'])
                        self.assertEqual(row['scheduler']['start']['inputs'], phase)
                        outcomes.append(row['scheduler']['blockers'])
                        self.assertFalse((case.path / 'started' / 'verified.json').exists())
                        self.assertNotEqual(case.begin('102'), 0)
                        with self.assertRaises(ValueError):
                            case.manual('never_ran')
                self.assertEqual(outcomes, [outcomes[0]] * 3)

    def test_late_changes_and_early_conflicts_survive_evidence_loss(self):
        for scenario, expected, reason in (
                ('script', jobs.MISMATCH, 'launch_inputs_changed'),
                ('snapshot', jobs.MISMATCH, 'launch_inputs_changed'),
                ('mismatch_error', jobs.RECORD_ERROR, 'handoff_record_error'),
                ('early_cancel', jobs.CANCELLED, 'cancellation_conflicts_with_start')):
            outcomes = []
            for polls in (0, 1, 2):
                with self.subTest(scenario=scenario, polls=polls):
                    case = SchedulerTests()
                    self.addCleanup(case.doCleanups)
                    case.setUp()
                    publish = jobs._publish
                    snapshot = Path(case.ticket['snapshot_directory']) / 'input.json'
                    stop = case.path / ('cancelled.json' if scenario == 'early_cancel' else 'handoff-error.json')

                    def emit(path, data, **kwargs):
                        publish(path, data, **kwargs)
                        if scenario == 'early_cancel' and path.name == 'launch-claim.json':
                            publish(stop, {})
                        elif path.name == 'start.json' and data['inputs'] == 'checking':
                            if scenario == 'mismatch_error':
                                snapshot.write_bytes(b'{}')
                                publish(stop, {})
                        elif path.name == 'start.json' and data['inputs'] == 'matched':
                            (case.script if scenario == 'script' else snapshot).write_bytes(b'{}')
                            return
                        else:
                            return
                        for _ in range(polls):
                            case.read()

                    with patch.object(jobs, '_publish', emit):
                        self.assertEqual(case.begin(), expected)
                    if stop.exists():
                        stop.rename(case.path / 'lost-stop')
                    row = case.api._load(case.project)['attempts']['trial']
                    self.assertEqual(row['state'], 'unknown')
                    self.assertIn(reason, row['scheduler']['blockers'])
                    outcomes.append(row['scheduler']['blockers'])
                    self.assertIn(reason, case.read()['scheduler']['blockers'])
                    self.assertFalse((case.path / 'started' / 'verified.json').exists())
                    self.assertNotEqual(case.begin('102'), 0)
                    with self.assertRaises(ValueError):
                        case.manual('never_ran')
            self.assertEqual(outcomes, [outcomes[0]] * 3)

    def test_provisional_link_is_not_permission(self):
        for scenario, code in (('receipt', jobs.RECORD_ERROR), ('copy', jobs.RECORD_ERROR),
                               ('snapshot', jobs.MISMATCH), ('cancel', jobs.CANCELLED),
                               ('lost_commit', jobs.RECORD_ERROR)):
            with self.subTest(scenario=scenario):
                case = SchedulerTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                marker = case.path / 'started'
                link, save = os.link, jobs._save

                def race(src, dst, *args, **kwargs):
                    if Path(dst) != marker / 'verified.json':
                        return link(src, dst, *args, **kwargs)
                    if scenario == 'receipt':
                        jobs._publish(src, dict(jobs._read(src), job_id='999'), replace=True)
                    if scenario == 'copy':
                        dst.write_bytes(src.read_bytes())
                    else:
                        link(src, dst, *args, **kwargs)
                    if scenario == 'snapshot':
                        Path(case.ticket['snapshot_directory'], 'input.json').write_bytes(b'{}')
                    if scenario == 'cancel':
                        jobs._publish(case.path / 'cancelled.json', {})

                def write(root, project):
                    if scenario == 'lost_commit' and project['attempts']['trial']['scheduler'].get('authorization'):
                        return
                    save(root, project)

                with patch.object(os, 'link', race), patch.object(jobs, '_save', write), redirect_stderr(StringIO()):
                    self.assertEqual(case.begin(), code)
                self.assertTrue((marker / 'verified.json').exists())
                row = case.read()
                self.assertEqual(row['state'], 'unknown')
                self.assertIsNone(row['scheduler']['authorization'])
                with self.assertRaises(ValueError):
                    case.finish()
                self.assertNotEqual(case.begin('102'), 0)
                with self.assertRaises(ValueError):
                    case.manual('never_ran')

    def test_legacy_link_without_authorization_field(self):
        self.assertEqual(self.begin(), 0)
        self.finish()
        # Recreate the pre-authorization schema including its original ticket digest.
        with self.api._locked(self.project) as (root, project):
            data = project['attempts']['trial']['scheduler']
            del data['authorization'], data['execution'], data['finish_sha256']
            del data['ticket']['execution_receipt'], data['ticket']['execution_token']
            jobs._publish(self.path / 'intent.json', data['ticket'], replace=True)
            marker = self.path / 'started'
            start = data['start']
            start['ticket_sha256'] = jobs._hash(data['ticket'])
            claim = dict(start, inputs='checking')
            data['publishing_claim'] = data['ledger_claim'] = jobs._hash(claim)
            jobs._publish(self.path / 'launch-claim.json', claim, replace=True)
            jobs._publish(marker / 'start.json', start, replace=True)
            (marker / 'verified.json').rename(marker / 'old-link')
            os.link(marker / 'start.json', marker / 'verified.json')
            end = jobs._read(marker / 'finish.json')
            del end['artifact_sha256']
            jobs._publish(marker / 'finish.json', dict(end, start_sha256=jobs._hash(start)), replace=True)
            jobs._save(root, project)
        self.assertEqual(self.read()['state'], 'completed')

    def _intermediate_trial(self, variant, lose_receipt):
        case = SchedulerTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.assertEqual(case.begin(), 0)
        case.finish()
        marker = case.path / 'started'
        with case.api._locked(case.project) as (root, project):
            data = project['attempts']['trial']['scheduler']
            ticket = data['ticket']
            if variant != 'modern_ticket':
                del ticket['execution_token']
            jobs._publish(case.path / 'intent.json', ticket, replace=True)
            start = data['start']
            start['ticket_sha256'] = jobs._hash(ticket)
            claim = dict(start, inputs='checking')
            data['publishing_claim'] = data['ledger_claim'] = jobs._hash(claim)
            jobs._publish(case.path / 'launch-claim.json', claim, replace=True)
            # Keep the original three hard links intact.
            (marker / 'start.json').write_bytes(case.api._bytes(start))
            data['execution']['start_sha256'] = data['authorization'] = jobs._hash(start)
            del data['execution']['token_sha256']
            if variant == 'wrong_job':
                data['execution']['job_id'] = '999'
            if lose_receipt:
                jobs._publish(marker / 'execution.json', data['execution'], replace=True)
            else:
                (marker / 'execution.json').rename(case.path / 'parked-entry')
            end = jobs._read(marker / 'finish.json')
            end['start_sha256'] = jobs._hash(start)
            if variant != 'retained_manifest':
                del end['artifact_sha256']
            if variant == 'reference':
                end['artifacts'] = ['legacy-result-reference']
                self.assertFalse((case.path / end['artifacts'][0]).exists())
            elif variant == 'wrong_finish_job':
                end['job_id'] = '999'
            elif variant == 'wrong_start_hash':
                end['start_sha256'] = '0' * 64
            if variant == 'retained_digest':
                data['finish_sha256'] = jobs._hash(end)
            else:
                del data['finish_sha256']
            (marker / 'finish.json').rename(case.path / 'parked-finish')
            jobs._save(root, project)
        case.ticket = ticket
        return case, marker, end

    def test_execution_appears_during_legacy_finish_import(self):
        from itertools import product
        for phase, matching in product(('start', 'finish', 'final_finish'), (False, True)):
            with self.subTest(phase=phase, matching=matching):
                case, marker, end = self._intermediate_trial('historical', False)
                entry = dict(case.read()['scheduler']['execution'])
                if not matching:
                    entry['job_id'] = '999'
                if phase != 'start':
                    jobs._publish(marker / 'finish.json', end)
                read = jobs._read

                reads = 0

                def publish_during_read(path):
                    nonlocal reads
                    result = read(path)
                    if path == marker / (phase.removeprefix('final_') + '.json'):
                        reads += 1
                    if reads == (2 if phase == 'final_finish' else 1) and not (marker / 'execution.json').exists():
                        jobs._publish(marker / 'execution.json', entry)
                        if phase == 'start':
                            jobs._publish(marker / 'finish.json', end)
                    return result

                with patch.object(jobs, '_read', publish_during_read):
                    row = case.read()
                self.assertEqual(row['state'], 'unknown')
                self.assertTrue(row['scheduler']['execution_receipt_seen'])
                self.assertNotIn('finish', row['scheduler'])
                (marker / 'execution.json').rename(case.path / 'late-entry')
                self.assertEqual(case.read()['state'], 'unknown')
                self.assertEqual(case.begin('102'), jobs.DUPLICATE)
                with self.assertRaises(ValueError):
                    case.manual('never_ran')

    def test_execution_appears_during_poll_without_finish(self):
        from itertools import product
        for matching, fail_save in product((False, True), repeat=2):
            with self.subTest(matching=matching, fail_save=fail_save):
                case, marker, end = self._intermediate_trial('historical', False)
                entry = dict(case.read()['scheduler']['execution'])
                if not matching:
                    entry['job_id'] = '999'
                present = jobs._present

                def publish_after_finish_check(path, **kwargs):
                    result = present(path, **kwargs)
                    if path == marker / 'finish.json' and not (marker / 'execution.json').exists():
                        jobs._publish(marker / 'execution.json', entry)
                    return result

                with patch.object(jobs, '_present', publish_after_finish_check):
                    if fail_save:
                        with patch.object(jobs, '_save', side_effect=OSError('disk')), self.assertRaises(OSError):
                            case.read()
                        self.assertTrue((case.path / 'handoff-error.json').is_file())
                    else:
                        pending = case.read()
                        self.assertEqual(pending['state'], 'started' if matching else 'unknown')
                        self.assertTrue(pending['scheduler']['execution_receipt_seen'])
                (marker / 'execution.json').rename(case.path / 'late-entry')
                jobs._publish(marker / 'finish.json', end)
                row = case.read()
                self.assertEqual(row['state'], 'unknown')
                self.assertNotIn('finish', row['scheduler'])
                self.assertIn('unconfirmed_execution', row['scheduler']['blockers'])
                self.assertEqual(case.begin('102'), jobs.DUPLICATE)
                with self.assertRaises(ValueError):
                    case.manual('never_ran')

    def test_final_execution_check_after_cancellation_or_invalid_finish(self):
        for phase in ('pending', 'finished', 'wrong_job', 'wrong_hash'):
            with self.subTest(phase=phase):
                case, marker, end = self._intermediate_trial('historical', False)
                invalid = phase in ('wrong_job', 'wrong_hash')
                finish = marker / 'finish.json'
                if phase != 'pending':
                    candidate = end.copy()
                    if phase == 'wrong_job':
                        candidate['job_id'] = '999'
                    elif phase == 'wrong_hash':
                        candidate['start_sha256'] = '0' * 64
                    jobs._publish(finish, candidate)
                present = jobs._present
                trigger = finish if invalid else case.path / 'cancelled.json'
                receipt = marker / 'execution.json'

                def inject(path, **kwargs):
                    result = present(path, **kwargs)
                    if path == trigger and not receipt.exists():
                        jobs._publish(receipt, {'job_id': '999'})
                    return result

                with patch.object(jobs, '_present', inject):
                    if invalid:
                        with patch.object(jobs, '_save', side_effect=OSError('disk')), self.assertRaises(OSError):
                            case.read()
                        self.assertTrue((case.path / 'handoff-error.json').is_file())
                    else:
                        row = case.read()
                        self.assertEqual(row['state'], 'unknown')
                        self.assertTrue(row['scheduler']['execution_receipt_seen'])
                        self.assertNotIn('finish', row['scheduler'])
                receipt.rename(case.path / 'late-entry')
                jobs._publish(finish, end, replace=True)
                row = case.read()
                self.assertEqual(row['state'], 'unknown')
                self.assertIn('unconfirmed_execution', row['scheduler']['blockers'])
                self.assertNotIn('finish', row['scheduler'])
                self.assertEqual(case.begin('102'), jobs.DUPLICATE)
                with self.assertRaises(ValueError):
                    case.manual('never_ran')

    def test_final_receipt_loss_during_cancellation_check(self):
        for name in ('start', 'verified', 'authorized', 'execution', 'finish'):
            with self.subTest(name=name):
                case = SchedulerTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                self.assertEqual(case.begin(), 0)
                case.finish()
                receipt = case.path / 'started' / (name + '.json')
                present = jobs._present

                def inject(path, **kwargs):
                    if path == case.path / 'cancelled.json' and receipt.exists():
                        receipt.rename(case.path / 'gone')
                    return present(path, **kwargs)

                with patch.object(jobs, '_present', inject):
                    row = case.read()
                self.assertEqual(row['state'], 'unknown')
                self.assertNotIn('finish', row['scheduler'])
                self.assertEqual(case.read()['state'], 'unknown')
                self.assertEqual(case.begin('102'), jobs.DUPLICATE)
                with self.assertRaises(ValueError):
                    case.manual('never_ran')

    def test_intent_fault_survives_ledger_failure(self):
        from itertools import product
        for fault, silent in product(('missing', 'changed', 'malformed'), (False, True)):
            with self.subTest(fault=fault, silent=silent):
                case = SchedulerTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                self.assertEqual(case.begin(), 0)
                case.finish()
                intent = case.path / 'intent.json'
                original = intent.rename(case.root / 'original')
                if fault == 'changed':
                    jobs._publish(intent, dict(case.ticket, directory=str(case.root)))
                elif fault == 'malformed':
                    intent.write_bytes(b'{')
                error = None if silent else OSError('ledger offline')
                with patch.object(jobs, '_save', side_effect=error, return_value=None), self.assertRaisesRegex(
                        ValueError if silent else OSError, 'not durable' if silent else 'ledger offline'):
                    case.read()
                self.assertFalse((case.root / 'handoff-error.json').exists())
                journal = case.path / 'handoff-error.json'
                self.assertEqual(jobs._read(journal), dict(ticket_sha256=jobs._hash(case.ticket),
                                                           reason='scheduler_dispute_save_failed'))
                original.replace(intent)
                row = case.read()
                self.assertEqual(row['state'], 'unknown')
                self.assertIn('handoff_record_error', row['scheduler']['blockers'])
                journal.rename(case.root / 'parked-error')
                self.assertEqual(case.read()['state'], 'unknown')
                self.assertEqual(case.begin('102'), jobs.DUPLICATE)
                with self.assertRaises(ValueError):
                    case.manual('never_ran')

    def test_project_stop_survives_trial_directory_recovery(self):
        from itertools import product
        for fault, action in product(('absent', 'link', 'replacement'), ('begin', 'release', 'finish', 'import')):
            with self.subTest(fault=fault, action=action):
                case = SchedulerTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                if action in ('finish', 'import'):
                    self.assertEqual(case.begin(), 0)
                if action == 'import':
                    case.finish()
                original = case.path.rename(case.root / 'original')
                if fault == 'link':
                    case.path.symlink_to(original, target_is_directory=True)
                elif fault == 'replacement':
                    case.path.mkdir()
                with patch.object(jobs, '_save', side_effect=OSError('disk')), self.assertRaises((ValueError, OSError)):
                    case.read()
                self.assertFalse((original / 'handoff-error.json').exists())
                if fault != 'absent':
                    case.path.rename(case.root / 'parked')
                original.rename(case.path)
                # Read-only status must warn without first repairing the ledger.
                view = case.api.status(case.project)
                self.assertEqual(view['attempts']['trial']['state'], 'unknown')
                self.assertEqual(view['unresolved_attempts'][0]['failure']['recovery'], 'reconcile')
                self.assertNotIn('reported_cause', view['unresolved_attempts'][0])
                self.assertNotEqual(case.api._load(case.project)['attempts']['trial']['state'], 'unknown')
                if action == 'begin':
                    self.assertEqual(case.begin(), jobs.RECORD_ERROR)
                    self.assertFalse((case.path / 'started').exists())
                elif action == 'release':
                    with self.assertRaises(ValueError):
                        case.manual('never_ran')
                    self.assertFalse((case.path / 'cancelled.json').exists())
                elif action == 'finish':
                    with self.assertRaises(ValueError):
                        case.finish()
                    self.assertFalse((case.path / 'started/finish.json').exists())
                row = case.read()
                self.assertEqual(row['state'], 'unknown')
                self.assertIn('handoff_record_error', row['scheduler']['blockers'])
                self.assertNotIn(case.begin('102'), (0, jobs.CANCELLED))
                with self.assertRaises(ValueError):
                    case.manual('never_ran')

    def test_dispute_journal_rejects_redirected_directory(self):
        moved = self.path.rename(self.root / 'moved')
        self.path.symlink_to(moved, target_is_directory=True)
        with patch.object(jobs, '_save', side_effect=OSError('disk')) as save, self.assertRaises(ValueError):
            self.read()
        save.assert_called_once()
        self.assertFalse((moved / 'handoff-error.json').exists())

    def test_disputed_receipts_survive_ledger_failure(self):
        from itertools import product
        names = ('start', 'verified', 'authorized', 'execution', 'finish')
        for name, wrong, phase in product(names, (False, True), ('before', 'silent', 'after')):
            with self.subTest(name=name, wrong=wrong, phase=phase):
                case = SchedulerTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                self.assertEqual(case.begin(), 0)
                case.finish()
                path = case.path / 'started' / (name + '.json')
                original = path.rename(case.path / 'original')
                if wrong:
                    jobs._publish(path, {'job_id': '999'})
                save = jobs._save

                def fault(root, project):
                    if phase == 'silent':
                        return
                    if phase == 'after':
                        save(root, project)
                    raise OSError('simulated ledger failure')

                with patch.object(jobs, '_save', fault), self.assertRaises((OSError, ValueError)):
                    case.read()
                journal = case.path / 'handoff-error.json'
                self.assertEqual(jobs._read(journal)['ticket_sha256'], jobs._hash(case.ticket))
                original.replace(path)
                row = case.read()
                self.assertEqual(row['state'], 'unknown')
                self.assertIn('handoff_record_error', row['scheduler']['blockers'])
                journal.rename(case.path / 'parked-error')
                self.assertEqual(case.read()['state'], 'unknown')
                self.assertEqual(case.begin('102'), jobs.DUPLICATE)
                with self.assertRaises(ValueError):
                    case.manual('never_ran')

    def test_pending_start_save_fault_does_not_dispute_publisher(self):
        publish = jobs._publish

        def race(path, data, **kwargs):
            if path.name == 'start.json' and data['inputs'] == 'checking':
                with patch.object(jobs, '_save', side_effect=OSError('disk')), self.assertRaises(OSError):
                    self.read()
                self.assertFalse((self.path / 'handoff-error.json').exists())
            publish(path, data, **kwargs)

        with patch.object(jobs, '_publish', race):
            self.assertEqual(self.begin(), 0)
        self.finish()
        self.assertEqual(self.read()['state'], 'completed')

    def test_invalid_receipt_type_survives_ledger_failure(self):
        for name in ('execution', 'start', 'verified', 'authorized', 'finish'):
            with self.subTest(name=name):
                case, marker, end = self._intermediate_trial('historical', False)
                receipt = marker / (name + '.json')
                if receipt.exists():
                    receipt.rename(case.path / 'original')
                receipt.mkdir()
                with patch.object(jobs, '_save', side_effect=OSError('disk')), self.assertRaises(OSError):
                    case.read()
                self.assertTrue((case.path / 'handoff-error.json').is_file())
                receipt.rename(case.path / 'invalid')
                if (case.path / 'original').exists():
                    (case.path / 'original').rename(receipt)
                jobs._publish(marker / 'finish.json', end)
                row = case.read()
                self.assertEqual(row['state'], 'unknown')
                self.assertIn('handoff_record_error', row['scheduler']['blockers'])
                if name == 'execution':
                    self.assertTrue(row['scheduler']['execution_receipt_seen'])
                self.assertEqual(case.begin('102'), jobs.DUPLICATE)
                with self.assertRaises(ValueError):
                    case.manual('never_ran')

    def test_intermediate_observation_save_failure(self):
        from itertools import product
        for phase, action in product(('before', 'after', 'silent'), ('poll', 'queued', 'never_ran')):
            with self.subTest(phase=phase, action=action):
                case, marker, end = self._intermediate_trial('lost_receipt', True)
                save = jobs._save

                def fault(root, project):
                    if phase == 'silent':
                        return
                    if phase == 'after':
                        save(root, project)
                    raise OSError('simulated ledger failure')

                with patch.object(jobs, '_save', fault), self.assertRaises((OSError, ValueError)):
                    case.read() if action == 'poll' else case.manual(action)
                journal = case.path / 'handoff-error.json'
                self.assertEqual(jobs._read(journal), dict(ticket_sha256=jobs._hash(case.ticket),
                                                           reason='execution_receipt_save_failed'))
                (marker / 'execution.json').rename(case.path / 'parked-entry')
                jobs._publish(marker / 'finish.json', end)
                row = case.read()
                self.assertEqual(row['state'], 'unknown')
                self.assertIn('handoff_record_error', row['scheduler']['blockers'])
                self.assertTrue(row['scheduler']['execution_receipt_seen'])
                self.assertNotIn('finish', row['scheduler'])
                journal.rename(case.path / 'parked-error')
                self.assertEqual(case.read()['state'], 'unknown')
                self.assertEqual(case.begin('102'), jobs.DUPLICATE)
                with self.assertRaises(ValueError):
                    case.manual('never_ran')

    def test_ledger_only_entry_import_and_downgrade_rejection(self):
        from itertools import product
        variants = ('historical', 'reference', 'wrong_job', 'modern_ticket', 'retained_digest',
                    'retained_manifest', 'wrong_finish_job', 'wrong_start_hash',
                    'lost_receipt', 'lost_then_restored')
        for variant, polls in product(variants, (0, 1, 2)):
            lose_receipt = variant in ('lost_receipt', 'lost_then_restored')
            if lose_receipt and not polls:
                continue  # A previous observation is what distinguishes these formats.
            with self.subTest(variant=variant, polls=polls):
                case, marker, end = self._intermediate_trial(variant, lose_receipt)
                valid = variant in ('historical', 'reference')
                for _ in range(polls):
                    pending = case.read()
                    if valid or lose_receipt:
                        self.assertEqual(pending['state'], 'started')
                        self.assertEqual(pending['scheduler']['blockers'], [])
                if lose_receipt:
                    (marker / 'execution.json').rename(case.path / 'parked-entry')
                    if variant == 'lost_then_restored':
                        self.assertEqual(case.read()['state'], 'unknown')
                        (case.path / 'parked-entry').rename(marker / 'execution.json')
                jobs._publish(marker / 'finish.json', end)
                row = case.read()
                self.assertEqual(row['state'], 'completed' if valid else 'unknown')
                if valid:
                    self.assertEqual(row['scheduler']['finish'], end)
                if lose_receipt:
                    self.assertIn('unconfirmed_execution', row['scheduler']['blockers'])
                    self.assertTrue(row['scheduler']['execution_receipt_seen'])
                self.assertEqual(row, case.read())
                self.assertEqual(case.begin('102'), jobs.DUPLICATE)
                with self.assertRaises(ValueError):
                    case.manual('never_ran')

    def test_first_artifact_changes_while_reading_second(self):
        for phase in ('finish', 'import', 'reimport'):
            for change in ('missing', 'rewrite', 'replace'):
                with self.subTest(phase=phase, change=change):
                    case = SchedulerTests()
                    self.addCleanup(case.doCleanups)
                    case.setUp()
                    self.assertEqual(case.begin(), 0)
                    first, second = case.path / 'first', case.path / 'second'
                    first.write_bytes(b'valid')
                    second.write_bytes(b'valid')
                    original = Path.open
                    changed = False

                    def race(path, *args, **kwargs):
                        nonlocal changed
                        if path == second and not changed:
                            changed = True
                            if change != 'rewrite':
                                first.rename(case.path / 'parked')
                            if change != 'missing':
                                first.write_bytes(b'other' if change == 'rewrite' else b'valid')
                        return original(path, *args, **kwargs)

                    def finish():
                        with patch.dict(os.environ, {'SLURM_JOB_ID': '101'}, clear=True):
                            jobs.finish(case.ticket, execution_token=case.token, exit_code=0,
                                        saved=True, artifacts=['first', 'second'])

                    if phase != 'finish':
                        finish()
                    if phase == 'reimport':
                        self.assertEqual(case.read()['state'], 'completed')
                    with patch.object(Path, 'open', race):
                        if phase == 'finish':
                            with self.assertRaises(ValueError):
                                finish()
                            self.assertFalse((case.path / 'started/finish.json').exists())
                        row = case.read()
                    self.assertTrue(changed)
                    self.assertEqual(row['state'], 'unknown')
                    self.assertIn('invalid_artifacts', row['scheduler']['blockers'])
                    self.assertEqual(case.begin('102'), jobs.DUPLICATE)

    def test_pending_management_files_are_not_outputs(self):
        self.assertEqual(self.begin(), 0)
        with patch.object(os, 'link', side_effect=OSError('interrupted')), \
                patch.object(Path, 'unlink', side_effect=OSError('cleanup failed')), self.assertRaises(OSError):
            jobs._publish(self.path / 'cancelled.json', dict(action='never_ran'))
        pending = next(self.path.glob('.pending-*'))
        for name in (pending.name, pending.name.upper(), 'nested/.pending-output'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'invalid scheduler artifact path'):
                jobs._artifact_hashes(self.ticket, [name])
        with patch.dict(os.environ, {'SLURM_JOB_ID': '101'}, clear=True), self.assertRaises(ValueError):
            jobs.finish(self.ticket, execution_token=self.token, exit_code=0, saved=True, artifacts=[pending.name])
        self.assertIn('invalid_artifacts', self.read()['scheduler']['blockers'])
        self.assertFalse((self.path / 'started/finish.json').exists())

    def test_execution_sync_and_dispute_save_both_fail(self):
        publish, save = jobs._publish, jobs._save

        def sync_failed(path, record, **kwargs):
            publish(path, record, **kwargs)
            if path.name == 'execution.json':
                raise OSError('confirmation sync failed')

        def offline(root, project):
            if project['attempts']['trial']['state'] == 'unknown':
                raise OSError('ledger offline')
            save(root, project)

        with patch.dict(os.environ, {'SLURM_JOB_ID': '101'}, clear=True):
            self.assertEqual(jobs.begin(self.ticket, self.script), 0)
            with patch.object(jobs, '_publish', sync_failed), patch.object(jobs, '_save', offline), \
                    self.assertRaisesRegex(OSError, 'ledger offline'):
                jobs.record_execution(self.ticket)
            receipt = jobs._read(self.path / 'started/execution.json')
            (self.path / 'result').write_bytes(b'valid')
            journal = jobs._read(self.path / 'handoff-error.json')
            self.assertEqual(journal['reason'], 'scheduler_dispute_save_failed')
            for token in (None, receipt['token_sha256']):
                with self.assertRaisesRegex(ValueError, 'inactive or disputed scheduler launch'):
                    jobs.finish(self.ticket, execution_token=token, exit_code=0, saved=True, artifacts=['result'])
                self.assertFalse((self.path / 'started/finish.json').exists())
                row = self.read()
                self.assertEqual(row['state'], 'unknown')
                self.assertIn('handoff_record_error', row['scheduler']['blockers'])
                self.assertNotIn('finish_sha256', row['scheduler'])
            with self.assertRaises(ValueError):
                jobs.record_execution(self.ticket)
            self.assertEqual(self.begin('102'), jobs.DUPLICATE)
            with self.assertRaises(ValueError):
                self.manual('never_ran')

    def test_linked_artifacts_cannot_pass_as_independent_files(self):
        for source, names in [('started/start.json', ['alias']), ('result', ['result', 'alias'])]:
            with self.subTest(source=source):
                case = SchedulerTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                self.assertEqual(case.begin(), 0)
                (case.path / 'result').write_bytes(b'valid')
                os.link(case.path / source, case.path / 'alias')
                with patch.dict(os.environ, {'SLURM_JOB_ID': '101'}, clear=True), \
                        self.assertRaisesRegex(ValueError, 'artifact verification failed'):
                    jobs.finish(case.ticket, execution_token=case.token, exit_code=0, saved=True, artifacts=names)
                self.assertIn('invalid_artifacts', case.read()['scheduler']['blockers'])
                self.assertFalse((case.path / 'started/finish.json').exists())

    def test_hard_link_added_after_completion_blocks_reimport(self):
        self.assertEqual(self.begin(), 0)
        self.finish()
        self.assertEqual(self.read()['state'], 'completed')
        os.link(self.path / 'result.json', self.path / 'alias')
        self.assertIn('invalid_artifacts', self.read()['scheduler']['blockers'])

    def test_oversized_manifest_can_be_corrected_without_rerunning(self):
        self.assertEqual(self.begin(), 0)
        names = ['out' + str(n) for n in range(810)]
        for name in names:
            (self.path / name).write_bytes(b'x')
        before = (self.project / 'research.json').read_bytes()
        with patch.dict(os.environ, {'SLURM_JOB_ID': '101'}, clear=True):
            with self.assertRaisesRegex(ValueError, 'oversized scheduler record'):
                jobs.finish(self.ticket, execution_token=self.token, exit_code=0, saved=True, artifacts=names)
            self.assertEqual(before, (self.project / 'research.json').read_bytes())
            self.assertFalse((self.path / 'started/finish.json').exists())
            self.assertEqual(self.read()['state'], 'started')
            (self.path / 'bundle').write_bytes(b''.join((self.path / n).read_bytes() for n in names))
            jobs.finish(self.ticket, execution_token=self.token, exit_code=0, saved=True, artifacts=['bundle'])
        self.assertEqual(self.read()['state'], 'completed')

    def test_generic_manifest_binds_all_files_before_import(self):
        self.assertEqual(self.begin(), 0)
        (self.path / 'nested').mkdir()
        names = ['first', 'nested/second']
        for name in names:
            (self.path / name).write_bytes(b'abc')
        with patch.dict(os.environ, {'SLURM_JOB_ID': '101'}, clear=True):
            jobs.finish(self.ticket, execution_token=self.token, exit_code=0, saved=True, artifacts=names)
        end = jobs._read(self.path / 'started/finish.json')
        self.assertEqual(end['artifact_sha256'], {name: self.api._digest(b'abc') for name in names})
        (self.path / names[1]).write_bytes(b'xyz')
        self.assertIn('invalid_artifacts', self.read()['scheduler']['blockers'])
        (self.path / names[1]).write_bytes(b'abc')
        self.assertEqual(self.read()['state'], 'unknown')

    def test_metadata_case_aliases_cannot_complete(self):
        for name in ('INTENT.JSON', 'STARTED/execution.json', 'Launch-claim.json'):
            with self.subTest(name=name):
                case = SchedulerTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                self.assertEqual(case.begin(), 0)
                # Reject the same reserved spellings even on case-sensitive volumes.
                if not (case.path / name).exists():
                    (case.path / name).parent.mkdir(exist_ok=True)
                    (case.path / name).write_bytes(b'nonempty')
                with patch.dict(os.environ, {'SLURM_JOB_ID': '101'}, clear=True), \
                        self.assertRaisesRegex(ValueError, 'artifact verification failed'):
                    jobs.finish(case.ticket, execution_token=case.token,
                                exit_code=0, saved=True, artifacts=[name])
                self.assertFalse((case.path / 'started/finish.json').exists())
                self.assertIn('invalid_artifacts', case.read()['scheduler']['blockers'])

    def test_metadata_identity_and_nested_output(self):
        self.assertEqual(self.begin(), 0)
        output = self.path / 'Results'
        output.mkdir()
        file = output / 'INTENT.JSON'
        file.write_bytes(b'valid')
        name = 'Results/INTENT.JSON'
        self.assertEqual(jobs._artifact_hashes(self.ticket, [name]), {name: self.api._digest(b'valid')})
        # Simulate filesystem aliases beyond case folding for file and directory.
        for target in (output, file):
            info = target.stat()
            with self.subTest(target=target), patch.object(
                    jobs, '_metadata_identities', return_value={(info.st_dev, info.st_ino)}), \
                    self.assertRaises(ValueError):
                jobs._artifact_hashes(self.ticket, [name])
        with patch.dict(os.environ, {'SLURM_JOB_ID': '101'}, clear=True):
            jobs.finish(self.ticket, execution_token=self.token, exit_code=0, saved=True, artifacts=[name])
        self.assertEqual(self.read()['state'], 'completed')

    def test_generic_artifact_paths(self):
        (self.path / 'valid').write_bytes(b'abc')
        (self.path / 'alias').symlink_to('valid')
        for name in ('../stub.py', str(self.script), 'alias', 'intent.json', 'started/start.json'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                jobs._artifact_hashes(self.ticket, [name])

    def test_authorization_alone_cannot_finish(self):
        with patch.dict(os.environ, {'SLURM_JOB_ID': '101'}, clear=True):
            self.assertEqual(jobs.begin(self.ticket, self.script), 0)
            with self.assertRaises(ValueError):
                self.finish()
            self.assertFalse((self.path / 'started/finish.json').exists())
            self.token = jobs.record_execution(self.ticket)
            with self.assertRaises(ValueError):
                self.token = jobs.record_execution(self.ticket)
            self.finish()
        self.assertEqual(self.read()['state'], 'completed')

    def test_import_rejects_finish_without_execution(self):
        with patch.dict(os.environ, {'SLURM_JOB_ID': '101'}, clear=True):
            self.assertEqual(jobs.begin(self.ticket, self.script), 0)
        marker = self.path / 'started'
        start = jobs._read(marker / 'start.json')
        jobs._publish(marker / 'finish.json', dict(request_id='trial', job_id='101', time=jobs._now(),
                      start_sha256=jobs._hash(start), exit_code=0, saved=True,
                      artifacts=['result.json'], residual_reference=None))
        row = self.read()
        self.assertEqual(row['state'], 'unknown')
        self.assertIn('missing_execution', row['scheduler']['blockers'])
        self.assertNotIn('finish', row['scheduler'])

    def test_lost_authorization_ack_and_failed_journal(self):
        for ledger_down in (False, True):
            for poll in (False, True):
                with self.subTest(ledger_down=ledger_down, poll=poll):
                    case = SchedulerTests()
                    self.addCleanup(case.doCleanups)
                    case.setUp()
                    save, publish = jobs._save, jobs._publish

                    def write(root, project):
                        row = project['attempts']['trial']
                        if ledger_down and row['state'] == 'unknown':
                            raise OSError('ledger offline')
                        save(root, project)
                        if row['state'] == 'started' and row['scheduler'].get('authorization'):
                            raise OSError('lost acknowledgement')

                    def emit(path, data, **kwargs):
                        if path.name == 'handoff-error.json':
                            raise OSError('journal offline')
                        publish(path, data, **kwargs)

                    with patch.object(jobs, '_save', write), patch.object(jobs, '_publish', emit), redirect_stderr(StringIO()):
                        self.assertEqual(case.begin(), jobs.RECORD_ERROR)
                    self.assertFalse((case.path / 'started/authorized.json').exists())
                    if poll:
                        self.assertEqual(case.read()['state'], 'unknown')
                    with patch.dict(os.environ, {'SLURM_JOB_ID': '101'}, clear=True), self.assertRaises(ValueError):
                        jobs.record_execution(case.ticket)
                    with self.assertRaises(ValueError):
                        case.finish()
                    self.assertFalse((case.path / 'started/finish.json').exists())
                    self.assertEqual(case.read()['state'], 'unknown')
                    self.assertEqual(case.begin('102'), jobs.DUPLICATE)

    def test_disputed_execution_rejects_finish_after_journal_loss(self):
        self.assertEqual(self.begin(), 0)
        journal = self.path / 'handoff-error.json'
        jobs._publish(journal, {})
        self.assertIn('handoff_record_error', self.read()['scheduler']['blockers'])
        journal.rename(self.path / 'lost-error')
        with self.assertRaises(ValueError):
            self.finish()
        self.assertFalse((self.path / 'started/finish.json').exists())
        self.assertEqual(self.read()['state'], 'unknown')

    def test_identical_copy_cannot_replace_verified_link(self):
        for finished in (False, True):
            with self.subTest(finished=finished):
                case = SchedulerTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                self.assertEqual(case.begin(), 0)
                if finished:
                    case.finish()
                    self.assertEqual(case.read()['state'], 'completed')
                marker = case.path / 'started'
                verified = marker / 'verified.json'
                verified.rename(marker / 'old-link')
                verified.write_bytes((marker / 'start.json').read_bytes())
                if not finished:
                    with self.assertRaises(ValueError):
                        case.finish()
                row = case.read()
                self.assertEqual(row['state'], 'unknown')
                self.assertIn('unverified_handoff', row['scheduler']['blockers'])

    def test_input_read_races_and_cancellation(self):
        for scenario in ('receipt', 'claim', 'initial_error', 'final_error'):
            outcomes = []
            for polls in (0, 1, 2):
                with self.subTest(scenario=scenario, polls=polls):
                    case = SchedulerTests()
                    self.addCleanup(case.doCleanups)
                    case.setUp()
                    snapshot = Path(case.ticket['snapshot_directory']) / 'input.json'
                    marker = case.path / 'started'
                    cancel = case.path / 'cancelled.json'
                    read_bytes = Path.read_bytes
                    injected = False

                    def read(path):
                        nonlocal injected
                        if path == snapshot and not injected:
                            receipt = jobs._read(marker / 'start.json')
                            initial = receipt['inputs'] == 'checking'
                            if initial:
                                if scenario == 'initial_error':
                                    jobs._publish(cancel, {})
                                for _ in range(polls):
                                    case.read()
                                if scenario != 'initial_error':
                                    return read_bytes(path)
                            injected = True
                            if scenario == 'receipt':
                                jobs._publish(marker / 'start.json', dict(receipt, job_id='999'), replace=True)
                            elif scenario == 'claim':
                                (case.path / 'launch-claim.json').rename(case.path / 'lost-claim')
                            else:
                                if not initial:
                                    jobs._publish(cancel, {})
                                raise PermissionError('snapshot unavailable')
                        return read_bytes(path)

                    with patch.object(Path, 'read_bytes', read), redirect_stderr(StringIO()):
                        self.assertEqual(case.begin(), jobs.RECORD_ERROR)
                    self.assertTrue(injected)
                    if cancel.exists():
                        cancel.rename(case.path / 'lost-cancel')
                    (case.path / 'handoff-error.json').rename(case.path / 'lost-error')
                    row = case.api._load(case.project)['attempts']['trial']
                    self.assertEqual(row['state'], 'unknown')
                    blockers = row['scheduler']['blockers']
                    self.assertIn('handoff_record_error', blockers)
                    self.assertIn('cancellation_conflicts_with_start' if scenario.endswith('_error')
                                  else 'invalid_scheduler_record', blockers)
                    outcomes.append(blockers)
                    self.assertFalse((marker / 'verified.json').exists())
                    self.assertEqual(case.begin('102'), jobs.DUPLICATE)
                    with self.assertRaises(ValueError):
                        case.manual('never_ran')
            self.assertEqual(outcomes, [outcomes[0]] * 3)

    def test_disappearing_stop_evidence_remains_disputed(self):
        present = jobs._present
        journal = self.path / 'handoff-error.json'

        def observe(path, **kwargs):
            found = present(path, **kwargs)
            if path == journal and found:
                path.rename(self.path / 'lost-journal')
            return found

        publish = jobs._publish

        def emit(path, data, **kwargs):
            publish(path, data, **kwargs)
            if path.name == 'start.json' and data['inputs'] == 'checking':
                publish(journal, {})

        with patch.object(jobs, '_present', observe), patch.object(jobs, '_publish', emit):
            self.assertEqual(self.begin(), jobs.RECORD_ERROR)
        self.assertIn('handoff_record_error', self.read()['scheduler']['blockers'])
        self.assertFalse((self.path / 'started' / 'verified.json').exists())

    def test_failed_readback_and_failed_error_journal(self):
        publish = jobs._publish

        def emit(path, data, **kwargs):
            if path.name == 'handoff-error.json':
                raise OSError('journal unavailable')
            publish(path, data, **kwargs)

        with patch.object(jobs, '_publish', emit), redirect_stderr(StringIO()), patch.object(
                jobs, '_verify_handoff', side_effect=OSError('readback failed')):
            self.assertEqual(self.begin(), jobs.RECORD_ERROR)
        self.assertFalse((self.path / 'handoff-error.json').exists())
        self.assertIn('unverified_handoff', self.read()['scheduler']['blockers'])
        with self.assertRaises(ValueError):
            self.finish()
        self.assertEqual(self.read()['state'], 'unknown')
        self.assertEqual(self.begin(), jobs.DUPLICATE)

    def test_interrupted_after_ledger_commit(self):
        save = jobs._save
        def interrupt(*args):
            save(*args)
            if 'ledger_claim' in args[1]['attempts']['trial']['scheduler']:
                raise OSError('mock directory sync failure')
        with patch.object(jobs, '_save', side_effect=interrupt), redirect_stderr(StringIO()):
            self.assertEqual(self.begin(), jobs.RECORD_ERROR)
        row = self.read()
        self.assertEqual(row['state'], 'unknown')
        self.assertIn('handoff_record_error', row['scheduler']['blockers'])
        self.assertNotEqual(row['scheduler']['start']['inputs'], 'mismatch')
        self.assertEqual(self.begin(), jobs.DUPLICATE)

    def test_missing_marker_after_final_publication(self):
        publish = jobs._publish
        def interrupt(path, data, **kwargs):
            publish(path, data, **kwargs)
            if data.get('inputs') == 'matched':
                path.parent.rename(self.path / 'lost')
        with patch.object(jobs, '_publish', side_effect=interrupt), redirect_stderr(StringIO()):
            self.assertEqual(self.begin(), jobs.RECORD_ERROR)
        self.assertEqual(self.read()['state'], 'unknown')
        self.assertNotEqual(self.begin(), 0)
        self.assertFalse((self.path / 'counter').exists())

    def test_replaced_final_receipt(self):
        publish = jobs._publish
        def interrupt(path, data, **kwargs):
            if data.get('inputs') == 'matched':
                data = dict(data, host='other-' + data['host'])
            publish(path, data, **kwargs)
        with patch.object(jobs, '_publish', side_effect=interrupt), redirect_stderr(StringIO()):
            self.assertEqual(self.begin(), jobs.RECORD_ERROR)
        self.assertEqual(self.read()['state'], 'unknown')
        with self.assertRaises(ValueError):
            self.finish()

    def test_job_side_commits_claim_before_returning(self):
        with patch.dict(os.environ, {'PBS_JOBID': '42.site'}, clear=True):
            self.assertEqual(jobs.begin(self.ticket, self.script), 0)
            self.token = jobs.record_execution(self.ticket)
            (self.path / 'stub').write_bytes(b'result')
            jobs.finish(self.ticket, execution_token=self.token, exit_code=0, saved=True, artifacts=['stub'])
        row = self.api.status(self.project)['attempts']['trial']
        self.assertEqual(row['state'], 'started')
        self.assertIn('ledger_claim', row['scheduler'])
        self.assertEqual(self.read()['scheduler']['job_id'], '42.site')
        stable = (self.project / 'research.json').read_bytes()
        self.read()
        self.assertEqual((self.project / 'research.json').read_bytes(), stable)


@unittest.skipUnless(os.name == 'posix', 'research reservations require POSIX locking')
class GenerationTests(unittest.TestCase):
    stage = test_research.ResearchTests.stage

    def setUp(self):
        test_research.ResearchTests.setUp(self)
        plan = test_research.proposal()
        plan['cases'] = ['a', 'b']
        plan['execution_budget'] = {'resume_limit': 1, 'retry_limit': 1}
        self.plan = plan
        self.revise()

    def revise(self):
        proposal = self.stage(self.plan)
        self.api.inspect(self.project)
        self.scope = dict(proposal_id=proposal['id'], proposal_sha256=proposal['sha256'])

    def reserve(self, request, case='a', kind='initial'):
        return attempts.reserve_planned_attempt(self.project, request_id=request,
                                                case_id=case, kind=kind, **self.scope)

    def generate(self, request, case='a', kind='initial', **options):
        return jobs.generate_script(self.project, self.root, request_id=request,
                                    case_id=case, kind=kind, **self.scope, **options)

    def run_stub(self, ticket, restart=None, *, in_process=False):
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]), PBS_JOBID='42.site')
        env.pop('SLURM_JOB_ID', None)
        env.pop('SLURM_RESTART_COUNT', None)
        if ticket.get('site', {}).get('system') == 'slurm':
            del env['PBS_JOBID']
            env['SLURM_JOB_ID'] = '741'
        if restart is not None:
            env['SLURM_RESTART_COUNT'] = restart
        script = ticket['script_path']
        command = [sys.executable, '-B', script]
        if not in_process:
            return subprocess.run(command, env=env, cwd=self.root, capture_output=True, timeout=15)

        # Only generated counter fixtures. Keep process boundaries for races,
        # repeat launches, changed files and representative scheduler guards.
        stderr = StringIO()
        previous = Path.cwd()
        with patch.dict(os.environ, env, clear=True), patch.object(sys, 'argv', [script]), redirect_stderr(stderr):
            try:
                os.chdir(self.root)
                runpy.run_path(script, run_name='__main__')
                code = 0
            except SystemExit as stop:
                code = stop.code
            finally:
                os.chdir(previous)
        return subprocess.CompletedProcess(command, code, stderr=stderr.getvalue().encode('utf-8'))

    def test_lost_execution_ack_prevents_later_completion(self):
        self.reserve('trial')
        ticket = self.generate('trial')
        path = Path(ticket['directory'])
        save = jobs._save

        def lost(root, project):
            save(root, project)
            if project['attempts']['trial']['scheduler'].get('execution'):
                raise OSError('lost entry acknowledgement')

        with patch.object(jobs, '_save', lost), self.assertRaisesRegex(OSError, 'lost entry'):
            self.run_stub(ticket, in_process=True)
        self.assertEqual((path / 'counter').read_bytes(), b'')
        self.assertFalse((path / 'started/execution.json').exists())
        # Even a plausible artifact cannot stand in for an acknowledged start.
        (path / 'counter').write_bytes(b'once\n')
        with patch.dict(os.environ, {'PBS_JOBID': '42.site'}, clear=True), self.assertRaises(ValueError):
            jobs.finish(ticket, exit_code=0, saved=True, artifacts=['counter'])
        self.assertFalse((path / 'started/finish.json').exists())
        row = jobs.ingest(self.project, request_id='trial')
        self.assertEqual(row['state'], 'unknown')
        self.assertIn('unconfirmed_execution', row['scheduler']['blockers'])
        self.assertEqual(self.run_stub(ticket, in_process=True).returncode, jobs.DUPLICATE)

    def test_counter_artifact_before_finish_and_on_every_import(self):
        for phase in ('finish', 'first', 'again'):
            for content in (None, b'', b'twice'):
                with self.subTest(phase=phase, content=content):
                    case = GenerationTests()
                    self.addCleanup(case.doCleanups)
                    case.setUp()
                    case.reserve('trial')
                    ticket = case.generate('trial')
                    counter = Path(ticket['directory'], 'counter')

                    def change():
                        if content is None:
                            counter.rename(counter.with_name('missing'))
                        else:
                            counter.write_bytes(content)

                    if phase == 'finish':
                        finish = jobs.finish

                        def altered(*args, **kwargs):
                            change()
                            finish(*args, **kwargs)

                        with patch.object(jobs, 'finish', altered), self.assertRaises(ValueError):
                            case.run_stub(ticket, in_process=True)
                        self.assertFalse((counter.parent / 'started/finish.json').exists())
                    else:
                        self.assertEqual(case.run_stub(ticket, in_process=True).returncode, 0)
                        if phase == 'again':
                            self.assertEqual(jobs.ingest(case.project, request_id='trial')['state'], 'completed')
                        change()
                    row = jobs.ingest(case.project, request_id='trial')
                    self.assertEqual(row['state'], 'unknown')
                    self.assertIn('invalid_artifacts', row['scheduler']['blockers'])
                    self.assertEqual(case.run_stub(ticket, in_process=True).returncode, jobs.DUPLICATE)

    def test_one_generated_interval(self):
        request = "id'\n# not a directive"
        self.reserve(request)
        ticket = self.generate(request)
        self.assertEqual(ticket, self.generate(request))
        self.assertFalse(ticket['execution_authorized'])
        self.assertEqual(ticket['endpoint'], self.plan['endpoint'])
        self.assertEqual(ticket['case_id'], 'a')
        self.assertEqual(ticket['script_sha256'], self.api._digest(Path(ticket['script_path']).read_bytes()))
        before = (self.project / 'research.json').read_bytes()
        run = self.run_stub(ticket)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertNotEqual(before, (self.project / 'research.json').read_bytes())
        self.assertEqual(jobs.ingest(self.project, request_id=request)['state'], 'completed')
        self.assertEqual(self.run_stub(ticket).returncode, jobs.DUPLICATE)
        self.assertEqual((Path(ticket['directory']) / 'counter').read_bytes(), b'once\n')

    def test_reject_multiple_or_unreserved_requests_without_writing(self):
        with self.assertRaises(ValueError):
            self.generate('none')
        self.reserve('one')
        before = (self.project / 'research.json').read_bytes()
        for options in (dict(case=['a', 'b']), dict(case='b'), dict(kind='retry'),
                        dict(dependencies=['afterok:1']), dict(job_array='0-2'),
                        dict(segments=['first', 'next'])):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.generate('one', **options)
        self.assertFalse(list(self.root.glob('trial-*')))
        self.assertEqual(before, (self.project / 'research.json').read_bytes())

    def test_pooled_limit_and_last_slot(self):
        for case in ('a', 'b'):
            self.reserve(case, case)
            for state in ('started', 'failed'):
                attempts.record_planned_transition(self.project, request_id=case, state=state,
                                                     reference='synthetic', **self.scope)
        self.revise()
        for kind, case, other in [('resume', 'a', 'b'), ('retry', 'b', 'a')]:
            self.reserve(kind, case, kind)
            ticket = self.generate(kind, case, kind)
            self.assertEqual(self.run_stub(ticket, in_process=True).returncode, 0)
            self.assertEqual((Path(ticket['directory']) / 'counter').read_bytes(), b'once\n')
            self.assertEqual(jobs.ingest(self.project, request_id=kind)['state'], 'completed')
            with self.assertRaisesRegex(ValueError, 'budget'):
                self.reserve('extra-' + kind, other, kind)
            with self.assertRaises(ValueError):
                self.generate('extra-' + kind, other, kind)
        self.assertEqual(len(list(self.root.glob('trial-*'))), 2)

    def test_changed_script_never_overwritten(self):
        self.reserve('one')
        ticket = self.generate('one')
        path = Path(ticket['script_path'])
        path.write_bytes(path.read_bytes() + b'\n# changed')
        with self.assertRaises(ValueError):
            self.generate('one')
        self.assertEqual(self.run_stub(ticket).returncode, jobs.MISMATCH)
        self.assertFalse((path.parent / 'counter').exists())

    def test_stale_reservation_and_nested_plan(self):
        self.reserve('one')
        old = self.scope
        self.plan['resources']['job_array'] = '1-2'
        self.revise()
        with self.assertRaises(ValueError):
            jobs.generate_script(self.project, self.root, request_id='one', case_id='a',
                                 kind='initial', **old)
        self.reserve('two', 'b')
        with self.assertRaisesRegex(ValueError, 'job_array'):
            self.generate('two', 'b')

    def test_generation_rechecks_historical_excess_across_versions(self):
        for case in ('a', 'b'):
            self.reserve(case, case)
            for state in ('started', 'failed'):
                attempts.record_planned_transition(self.project, request_id=case, state=state,
                                                     reference='synthetic', **self.scope)
        self.reserve('old', 'a', 'resume')
        self.revise()
        # Recreate the old per-case admission bug only while preparing the fixture.
        with patch.object(attempts, '_project_usage', return_value=dict(initial=2, resume=0, retry=0)):
            self.reserve('excess', 'b', 'resume')
        usage = attempts.planned_attempts(self.project, **self.scope)['usage']
        self.assertEqual(usage['resume'], 2)
        with self.assertRaisesRegex(ValueError, 'resume budget exhausted'):
            self.generate('excess', 'b', 'resume')
        self.assertFalse(list(self.root.glob('trial-*')))

    def test_retry_failed_generation_publication(self):
        self.reserve('one')
        with patch.object(self.api, '_save', side_effect=OSError('ledger write')):
            with self.assertRaisesRegex(OSError, 'ledger write'):
                self.generate('one')
        self.assertFalse(list(self.root.glob('trial-*/*.py')))
        publish = jobs._publish_bytes

        def fail_script(path, *args, **kwargs):
            if path.suffix == '.py':
                raise OSError('script write')
            publish(path, *args, **kwargs)

        with patch.object(jobs, '_publish_bytes', side_effect=fail_script):
            with self.assertRaisesRegex(OSError, 'script write'):
                self.generate('one')
        self.assertFalse(list(self.root.glob('trial-*/*.py')))
        before = self.api.status(self.project)['generation']
        ticket = self.generate('one')
        self.assertTrue(Path(ticket['script_path']).is_file())
        self.assertEqual(before, self.api.status(self.project)['generation'])
        self.assertEqual(attempts.planned_attempts(self.project, **self.scope)['usage']['initial'], 1)

    def test_generated_script_checks_input_after_marker(self):
        self.reserve('one')
        ticket = self.generate('one')
        Path(ticket['snapshot_directory'], 'input.json').write_bytes(b'{}')
        self.assertEqual(self.run_stub(ticket).returncode, jobs.MISMATCH)
        self.assertTrue((Path(ticket['directory']) / 'started').is_dir())
        self.assertFalse((Path(ticket['directory']) / 'counter').exists())
        self.assertEqual(jobs.ingest(self.project, request_id='one')['state'], 'failed')

    def slurm(self, request, **settings):
        self.plan['scheduler'] = dict(system='slurm', **settings)
        self.revise()
        self.reserve(request)
        return self.generate(request)

    def test_slurm_guard_and_directives(self):
        ticket = self.slurm('trial-42')
        lines = Path(ticket['script_path']).read_text(encoding='utf-8').splitlines()
        self.assertEqual(lines[:3], ['#!/usr/bin/env python3', '#SBATCH --no-requeue',
                                     '#SBATCH --job-name=trial-42'])
        self.assertEqual([s for s in lines if s.startswith('#SBATCH')], lines[1:3])
        self.assertEqual(ticket['site']['request_id_status'], 'full')
        self.assertEqual(ticket['site']['requeue'], 'disable_requested')
        self.assertFalse(ticket['site']['verified'])
        for restart in ('1', '2', '-1', 'bad', '', ' 0'):
            with self.subTest(restart=restart):
                run = self.run_stub(ticket, restart, in_process=restart != '1')
                self.assertEqual(run.returncode, jobs.RESTART, run.stderr)
                self.assertIn(b'SLURM_RESTART_COUNT', run.stderr)
                for name in ('started', 'duplicates', 'counter'):
                    self.assertFalse((Path(ticket['directory']) / name).exists())
        self.assertEqual(jobs.ingest(self.project, request_id='trial-42')['state'], 'reserved')
        self.assertEqual(self.run_stub(ticket, '0').returncode, 0)
        self.assertEqual(jobs.ingest(self.project, request_id='trial-42')['scheduler']['job_id'], '741')

    def test_short_name_is_visible_and_no_requeue_unavailable(self):
        ticket = self.slurm('trial-123456', job_name_limit=7, no_requeue=False)
        site = ticket['site']
        self.assertEqual(site['request_id_status'], 'partial')
        self.assertEqual(site['job_name'], 'trial-1')
        self.assertEqual(site['requeue'], 'unavailable')
        script = Path(ticket['script_path']).read_text(encoding='utf-8')
        self.assertIn('#SBATCH --job-name=trial-1\n', script)
        self.assertNotIn('#SBATCH --no-requeue', script)
        packet = self.api.display(self.project)
        self.assertEqual(packet['attempt_history'][0]['scheduler']['site'], site)
        self.assertEqual(self.api.status(self.project)['attempts']['trial-123456']['scheduler']['ticket']['site'], site)
        self.assertEqual(self.run_stub(ticket, '1', in_process=True).returncode, jobs.RESTART)

    def test_unsafe_job_name_is_not_a_directive(self):
        ticket = self.slurm('x\n#SBATCH --array=1-3')
        script = Path(ticket['script_path']).read_text(encoding='utf-8')
        self.assertEqual([s for s in script.splitlines() if s.startswith('#SBATCH')],
                         ['#SBATCH --no-requeue'])
        self.assertEqual(ticket['site']['request_id_status'], 'unsafe')
        self.assertIsNone(ticket['site']['job_name'])

    def test_no_query_field_and_no_restart_variable_keeps_marker(self):
        ticket = self.slurm('trial-12', job_name_limit=0, no_requeue=False)
        self.assertEqual(ticket['site']['request_id_status'], 'unavailable')
        self.assertEqual(self.run_stub(ticket).returncode, 0)
        self.assertEqual(self.run_stub(ticket).returncode, jobs.DUPLICATE)

    def test_unregistered_site_has_no_directives(self):
        self.reserve('plain')
        ticket = self.generate('plain')
        self.assertEqual(ticket['site']['requeue'], 'unverified')
        self.assertNotIn(b'#SBATCH', Path(ticket['script_path']).read_bytes())
        self.assertEqual(self.run_stub(ticket, '1').returncode, jobs.RESTART)

    def test_no_arbitrary_directives_or_invalid_limits(self):
        for invalid in (False, [], 'slurm', {'system': 'unknown'}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                jobs._site_policy(dict(scheduler=invalid), 'one')
        for options in (dict(job_name_limit=True), dict(job_name_limit=-1),
                        dict(no_requeue='yes'), dict(directives='--array=1-2')):
            with self.subTest(options=options), self.assertRaises(ValueError):
                jobs._site_policy(dict(scheduler=dict(system='slurm', **options)), 'one')
