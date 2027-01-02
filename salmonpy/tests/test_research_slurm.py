"""Offline scheduler tests. No solver or scheduler process is started."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta
import errno
import io
import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from test_research import proposal
from test_research_confirmation import ConfirmationTests


class SlurmTests(ConfirmationTests):
    def setUp(self):
        super().setUp()
        self.executable = self.root / 'validated-salmon'
        self.executable.write_bytes(b'fixture, never executed')
        self.namelist = self.root / 'gs.inp'
        self.namelist.write_text('synthetic native input', encoding='utf-8')
        self.sha = self.api._pin_record(self.executable)['sha256']
        self.plan = proposal()
        self.plan['runtime'] = {'executable': str(self.executable)}
        self.plan['slurm'] = {'input': self.namelist.name, 'time': '00:10:00', 'mpi': 'pmix'}
        self.prepare_proposal()

    def prepare_proposal(self):
        self.api.propose(self.project, self.plan, files=[self.namelist], pins=[self.executable])
        self.api.inspect(self.project)
        self.api.display(self.project)

    def wait(self):
        from salmonpy.research_slurm import wait_submit
        return wait_submit(self.project, validated_sha256=self.sha, timeout=5, interval=0.001)

    def observation(self, request, status, *accounting, job='421', name=None,
                    cluster='cluster', submitted=None):
        fields = (job or str(request.get('job_id') or '421'), status, name or request['job_name'], cluster,
                  submitted or request['submitted_at'], *accounting)
        if len(accounting) == 2:
            start, elapsed = accounting
            if status == 'RUNNING' and start != 'Unknown':
                fields = (*fields[:5], start, 'Unknown', elapsed, '1', '4')
            elif status == 'COMPLETED' and start != 'Unknown':
                end = datetime.fromisoformat(start) + timedelta(seconds=int(elapsed))
                fields = (*fields[:5], start, end.isoformat(), elapsed, '1', '4')
            else:
                fields = (*fields[:5], start, 'Unknown', elapsed, '0', '0')
        return '|'.join(fields) + '\n'

    def _launch_poll(self, tracked, status='RUNNING'):
        return patch('salmonpy.research_slurm.subprocess.run', side_effect=[
            subprocess.CompletedProcess([], 0, self.observation(tracked, status), ''),
            subprocess.CompletedProcess([], 0, '', '')])

    def test_claim_rechecks_review_and_pinned_executable(self):
        from salmonpy import research_slurm as slurm
        for change in ('redisplay', 'pin'):
            with self.subTest(change=change):
                case = SlurmTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                tracked, _, _ = case._cancellation_fixture()
                directory = Path(tracked['directory'])
                for name in ('.started', '.launch-claim'):
                    (directory / name).mkdir()
                if change == 'redisplay':
                    case.api.display(case.project)
                else:
                    case.executable.write_bytes(b'changed mock')
                with patch.dict(os.environ, {'SLURM_JOB_ID': '421'}, clear=True), case._launch_poll(tracked):
                    with self.assertRaisesRegex(ValueError, 'confirmation changed|pinned file changed'):
                        slurm._claim_start(case.project, tracked['request_id'])
                self.assertFalse((directory / '.started/verified.json').exists())

    def test_login_request_and_compute_node_capacity(self):
        from salmonpy import research_slurm as slurm
        self.plan['resources'].update(mpi_ranks=48, threads=2, blas_threads=2)
        with patch.dict(os.environ, OOD_SESSION_ID='web', SALMONPY_CPU_BUDGET='1'), \
                patch('salmonpy.local_mpi.machine', side_effect=AssertionError):
            self.prepare_proposal()
            with patch('salmonpy.research_slurm.time.sleep', side_effect=lambda _: self.run_accept()), \
                    patch('salmonpy.research_slurm.subprocess.run',
                          return_value=subprocess.CompletedProcess([], 0, '421;cluster\n', '')) as submit:
                tracked = self.wait()
                self.assertIn('OPENBLAS_NUM_THREADS=2', submit.call_args.args[0][-1])
                self.assertIn('--cpus-per-task=4', submit.call_args.args[0])
                self.assertEqual(self.wait()['request_id'], tracked['request_id'])
                submit.assert_called_once()
        directory = Path(tracked['directory'])
        for name in ('.started', '.launch-claim'):
            (directory / name).mkdir()
        env = dict(SLURM_JOB_ID='421', SLURM_JOB_CPUS_PER_NODE='32(x2)', SLURM_CPUS_PER_TASK='2')
        with patch.dict(os.environ, env, clear=True), self._launch_poll(tracked):
            request = tracked['request_id']
            self.assertTrue(slurm._claim_start(self.project, request)['claimed'])
            with self.assertRaises(ValueError):
                slurm._claim_start(self.project, request)
        self.assertTrue((directory / '.started/verified.json').exists())
        state = self.api._load(self.project)
        self.assertEqual(len(state['attempts'][request]['resource_warnings']), 3)
        report = state['proposals'][state['latest']]['audit']['report']
        self.assertEqual((report['decision'], report['status']), ('warn', 'passed'))

    def test_claim_polls_current_job_with_or_without_prior_status(self):
        from salmonpy import research_slurm as slurm
        for prior in (False, True):
            for status in ('RUNNING', 'PENDING', 'CONFIGURING', 'POWER_UP_NODE', 'COMPLETING', 'STAGE_OUT', 'CANCELLED'):
                with self.subTest(prior=prior, status=status):
                    case = SlurmTests()
                    self.addCleanup(case.doCleanups)
                    case.setUp()
                    tracked, _, _ = case._cancellation_fixture()
                    request = tracked['request_id']
                    directory = Path(tracked['directory'])
                    for name in ('.started', '.launch-claim'):
                        (directory / name).mkdir()
                    if prior:
                        case._queue_only(tracked, status)
                    with patch.dict(os.environ, {'SLURM_JOB_ID': '421'}, clear=True), case._launch_poll(tracked, status):
                        if status == 'RUNNING':
                            self.assertTrue(slurm._claim_start(case.project, request)['claimed'])
                        with self.assertRaises(ValueError):
                            slurm._claim_start(case.project, request)
                    self.assertEqual((directory / '.started/verified.json').exists(), status == 'RUNNING')

    def test_running_accounting_at_handoff(self):
        from itertools import product
        from salmonpy import research_slurm as slurm
        for started, ended, nodes, cpus in product((False, True), repeat=4):
            with self.subTest(started=started, ended=ended, nodes=nodes, cpus=cpus):
                case = SlurmTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                tracked, _, _ = case._cancellation_fixture()
                request = tracked['request_id']
                when = tracked['submitted_at']
                directory = Path(tracked['directory'])
                for name in ('.started', '.launch-claim'):
                    (directory / name).mkdir()
                acct = case.observation(tracked, 'RUNNING', when if started else 'Unknown',
                                        when if ended else 'Unknown', '0', '1' if nodes else '0',
                                        '4' if cpus else '0')
                valid = started and not ended and nodes and cpus
                with patch.dict(os.environ, {'SLURM_JOB_ID': '421'}, clear=True), patch.object(
                        slurm.subprocess, 'run', side_effect=[
                            subprocess.CompletedProcess([], 0, case.observation(tracked, 'RUNNING'), ''),
                            subprocess.CompletedProcess([], 0, acct, '')]):
                    if valid:
                        self.assertTrue(slurm._claim_start(case.project, request)['claimed'])
                    with self.assertRaises(ValueError):
                        slurm._claim_start(case.project, request)
                self.assertEqual((directory / '.started/verified.json').exists(), valid)
                if not valid:
                    self.assertEqual(case._queue_only(tracked, 'RUNNING')['status'], 'unknown')
                    action = case.api.status(case.project)['summary']['next_actions'][0]
                    self.assertEqual((action['actor'], action['action']), ('human', 'reconcile_attempt'))

    def test_lost_marker_never_releases_slot(self):
        from salmonpy import research_attempts as attempts, research_slurm as slurm
        for name in ('.started', '.launch-claim'):
            for first in ('accounting', 'queue', 'outage'):
                with self.subTest(name=name, first=first):
                    case = SlurmTests()
                    self.addCleanup(case.doCleanups)
                    case.setUp()
                    tracked, cancelled, _ = case._cancellation_fixture()
                    request = tracked['request_id']
                    marker = Path(tracked['directory']) / name
                    marker.mkdir()
                    if first == 'queue':
                        case._queue_only(tracked, 'CANCELLED')
                    elif first == 'outage':
                        offline = subprocess.CompletedProcess([], 1, '', 'offline')
                        case._query_pair(tracked, offline, offline)
                    else:
                        case._accounting(tracked, cancelled, 'unknown')
                    marker.rename(marker.parent / 'lost')
                    for _ in range(2):
                        row = case._accounting(tracked, cancelled, 'unknown')
                        self.assertIn('local_marker:' + name, row['slurm_execution'])
                        self.assertTrue(row['slurm_evidence_error'])
                    action, = case.api.status(case.project)['summary']['next_actions']
                    self.assertEqual((action['actor'], action['action']), ('human', 'reconcile_attempt'))
                    scope = {k: row[k] for k in ('case_id', 'proposal_id', 'proposal_sha256', 'kind')}
                    with self.assertRaises(ValueError):
                        attempts.reserve_planned_attempt(case.project, request_id='replacement', **scope)
                    with self.assertRaises(ValueError):
                        slurm._claim_start(case.project, request)

    def test_no_release_until_queue_query_succeeds(self):
        tracked, cancelled, _ = self._cancellation_fixture()
        for failure in (subprocess.CompletedProcess([], 1, '', ''), OSError(), subprocess.TimeoutExpired('squeue', 10)):
            result = self._query_pair(tracked, failure, subprocess.CompletedProcess([], 0, cancelled, ''))
            self.assertEqual(result['status'], 'scheduler_status_unavailable')
            self.assertFalse(result['accounting_no_start'])
            self.assertEqual(self.api._load(self.project)['attempts'][tracked['request_id']]['state'], 'reserved')
        self._accounting(tracked, cancelled, 'not_started')

    def test_prior_cancellation_requires_successful_queue_query(self):
        from salmonpy import research_attempts as attempts, research_scheduler as jobs
        tracked, cancelled, _ = self._cancellation_fixture()
        row = self._accounting(tracked, cancelled, 'not_started')
        scope = {key: row[key] for key in ('case_id', 'proposal_id', 'proposal_sha256', 'kind')}
        attempts.reserve_planned_attempt(self.project, request_id='replacement', **scope)
        for failed in (subprocess.CompletedProcess([], 1, '', 'offline'), OSError('offline'),
                       subprocess.TimeoutExpired('squeue', 10), subprocess.CompletedProcess([], 0, '', '')):
            with self.api._locked(self.project) as (root, state), patch(
                    'salmonpy.research_slurm.subprocess.run', side_effect=[
                        failed, subprocess.CompletedProcess([], 0, cancelled, '')]):
                if getattr(failed, 'returncode', None) == 0:
                    jobs._refresh_prior(root, state, 'replacement')
                else:
                    with self.assertRaisesRegex(ValueError, 'cannot verify Slurm'):
                        jobs._refresh_prior(root, state, 'replacement')

    def test_notification_matrix(self):
        from copy import deepcopy
        from salmonpy import research_slurm as slurm
        with patch.object(slurm.time, 'sleep', side_effect=lambda _: self.run_accept()), patch(
                'salmonpy.research_slurm.subprocess.run',
                return_value=subprocess.CompletedProcess([], 0, '421;cluster\n', '')):
            tracked = self.wait()
        request = tracked['request_id']
        base = self.api._load(self.project)
        row = base['attempts'][request]
        # Receipt integrity is mocked separately for each synthetic history.
        row['slurm_claim'] = 'a' * 64
        slurm.research_attempts._seal(base)
        api = slurm.research_attempts
        _, plan, _ = api._project_plan(self.project, base, row['proposal_id'], row['proposal_sha256'])
        columns = (
            'PENDING CONFIGURING POWER_UP_NODE'.split(),
            'RUNNING COMPLETING SUSPENDED STOPPED RESIZING SIGNALING STAGE_OUT'.split(),
            'FAILED FAILED+ NODE_FAIL OUT_OF_MEMORY TIMEOUT PREEMPTED'.split(),
            ['CANCELLED', 'CANCELLED by 501', 'BOOT_FAIL', 'DEADLINE', 'REVOKED', 'SPECIAL_EXIT'],
            ['COMPLETED'], ['scheduler_status_unavailable', 'submission_unknown'])
        disputed = 'REQUEUED REQUEUE_FED REQUEUE_HOLD RESV_DEL_HOLD reconcile_multiple_jobs UNLISTED'.split()
        columns = (*columns, disputed)
        classified = [name for group in slurm._STATE_GROUPS.values() for name in group]
        self.assertEqual(len(classified), len(set(classified)))
        self.assertEqual(set(classified), {name for group in columns for name in group}
                         - {'FAILED+', 'CANCELLED by 501', 'submission_unknown',
                            'scheduler_status_unavailable', 'reconcile_multiple_jobs', 'UNLISTED'})
        # Waiting, active, failure, cancellation, success, no observation, disputed.
        r, s, u, f, c, n = 'reserved started unknown failed completed not_started'.split()
        table = {(): (r,s,f,u,c,r), (u,): (u,s,f,u,c,u), (s,): (s,s,f,f,c,s),
                 (s,u): (u,s,f,f,c,u), (s,c): (u,u,u,u,c,c),
                 (s,f): (u,u,f,f,u,f), (n,): (u,u,u,u,u,n)}
        for history, expected in table.items():
            initial, local_plan = deepcopy(base), deepcopy(plan)
            if history == (n,):
                del initial['attempts'][request]['slurm_claim']
            for target in history:
                api._record_project_transition(initial, local_plan, request, target, 'synthetic history')
            for reports, normal in zip(columns, (*expected, u)):
                for report in reports:
                    for intact in (True, False):
                        with self.subTest(history=history, report=report, intact=intact), patch.object(
                                slurm, '_intact_claim', return_value=intact):
                            state = deepcopy(initial)
                            result = dict(tracked, status=report)
                            if history == (n,):
                                result['directory'] = str(self.root)
                            slurm._record_observation(self.project, state, result)
                            want = normal if intact or history == (n,) else u
                            self.assertEqual(state['attempts'][request]['state'], want)
                            if history in ((s,c), (s,f)) and want == u:
                                self.assertEqual(result['scheduler_status'], report)
                                slurm._record_observation(self.project, state, dict(tracked, status='COMPLETED'))
                                self.assertEqual(state['attempts'][request]['state'], u)
                            api._load_attempts(self.project, state)

    def test_completion_requires_both_ledger_bound_receipts(self):
        from salmonpy import research_slurm as slurm
        with patch('salmonpy.research_slurm.time.sleep', side_effect=lambda _: self.run_accept()), patch(
                'salmonpy.research_slurm.subprocess.run',
                return_value=subprocess.CompletedProcess([], 0, '421;cluster\n', '')):
            tracked = self.wait()
        request = tracked['request_id']
        directory = Path(tracked['directory'])
        paths = [directory / name for name in ('.started', '.launch-claim')]
        for path in paths:
            path.mkdir()
        with patch.dict(os.environ, {'SLURM_JOB_ID': '421'}, clear=True), self._launch_poll(tracked):
            slurm._claim_start(self.project, request)
        def outcome():
            state = self.api._load(self.project)
            result = dict(tracked, status='COMPLETED')
            slurm._record_observation(self.project, state, result)
            return state['attempts'][request]['state']
        self.assertEqual(outcome(), 'completed')
        for path in paths:
            parked = path.rename(directory / 'lost')
            self.assertEqual(outcome(), 'unknown')
            parked.rename(path)
            receipt = path / 'receipt.json'
            original = receipt.read_bytes()
            receipt.write_bytes(b'{}')
            self.assertEqual(outcome(), 'unknown')
            receipt.write_bytes(original)
        for path in paths:
            path.rename(directory / ('lost-' + path.name))
        self.assertEqual(outcome(), 'unknown')
        for path in paths:
            path.mkdir()
        with patch.dict(os.environ, {'SLURM_JOB_ID': '421'}, clear=True), self.assertRaises(ValueError):
            slurm._claim_start(self.project, request)
        self.assertEqual(outcome(), 'unknown')

    def _claimed_poll(self):
        from salmonpy import research_slurm as slurm
        with patch('salmonpy.research_slurm.time.sleep', side_effect=lambda _: self.run_accept()), patch(
                'salmonpy.research_slurm.subprocess.run',
                return_value=subprocess.CompletedProcess([], 0, '421;cluster\n', '')):
            tracked = self.wait()
        request = tracked['request_id']
        directory = Path(tracked['directory'])
        for name in ('.started', '.launch-claim'):
            (directory / name).mkdir()
        with patch.dict(os.environ, {'SLURM_JOB_ID': '421'}, clear=True), self._launch_poll(tracked):
            slurm._claim_start(self.project, request)

        def poll(status='COMPLETED'):
            with patch('salmonpy.research_slurm.subprocess.run', side_effect=[
                    subprocess.CompletedProcess([], 0, '', ''),
                    subprocess.CompletedProcess([], 0, self.observation(
                        tracked, status, tracked['submitted_at'], '42') if status else '', '')]):
                return slurm.job_status(self.project, request)
        return request, directory, poll

    def test_failed_final_check_blocks_completion(self):
        from salmonpy import research_slurm as slurm
        with patch.object(slurm, '_intact_claim', return_value=False), self.assertRaisesRegex(
                ValueError, 'handoff evidence differs'):
            self._claimed_poll()
        request, tracked = next(iter(self.api._load(self.project)['slurm_submissions'].items()))
        with patch.dict(os.environ, {'SLURM_JOB_ID': '421'}, clear=True), self.assertRaises(ValueError):
            slurm._claim_start(self.project, request)
        self.assertFalse((Path(tracked['directory']) / '.started' / 'verified.json').exists())
        self.assertEqual(self._report(tracked, 'COMPLETED')['status'], 'unknown')
        self.assertEqual(self.api.status(self.project)['attempts'][request]['state'], 'unknown')

    def _report(self, tracked, status, queue='', no_start=False):
        from salmonpy import research_slurm as slurm
        timing = ('Unknown', '0') if no_start else (tracked['submitted_at'], '42')
        with patch.object(slurm.subprocess, 'run', side_effect=[
                subprocess.CompletedProcess([], 0, queue, ''),
                subprocess.CompletedProcess([], 0, self.observation(tracked, status, *timing), '')]):
            return slurm.job_status(self.project, tracked['request_id'])

    def test_missing_final_permission(self):
        request, directory, poll = self._claimed_poll()
        verified = directory / '.started' / 'verified.json'
        parked = verified.rename(directory / 'lost')
        self.assertEqual(poll()['status'], 'unknown')
        parked.rename(verified)
        self.assertEqual(poll()['status'], 'unknown')
        self.assertEqual(self.api.status(self.project)['attempts'][request]['state'], 'unknown')

    def test_poll_boundaries_do_not_change_transition_decisions(self):
        from salmonpy import research_slurm as slurm
        transitions = [('COMPLETING', 'RUNNING'), ('STAGE_OUT', 'PENDING'),
                       ('STAGE_OUT', 'RUNNING'), ('STAGE_OUT', 'STOPPED'),
                       ('STOPPED', 'PENDING'), ('RUNNING', 'PENDING'),
                       ('STOPPED', 'RUNNING'), ('SUSPENDED', 'RUNNING')]
        for before, after in transitions:
            resume = before in ('STOPPED', 'SUSPENDED') and after == 'RUNNING'
            for path in ('together', 'queue', 'accounting', 'outage'):
                with self.subTest(before=before, after=after, path=path):
                    case = SlurmTests()
                    self.addCleanup(case.doCleanups)
                    case.setUp()
                    tracked, _, _ = case._cancellation_fixture()
                    request = tracked['request_id']
                    if path == 'together':
                        result = case._report(tracked, after, case.observation(tracked, before))
                    else:
                        if path == 'accounting':
                            case._report(tracked, before)
                        else:
                            case._queue_only(tracked, before)
                        if path == 'outage':
                            offline = subprocess.CompletedProcess([], 1, '', 'unavailable')
                            case._query_pair(tracked, offline, offline)
                        row = case.api._load(case.project)['attempts'][request]
                        self.assertEqual(row['slurm_last_state'], before)
                        result = (case._queue_only(tracked, after) if path == 'queue'
                                  else case._report(tracked, after))
                    self.assertEqual(result['status'], after if resume else 'unknown')
                    row = case.api._load(case.project)['attempts'][request]
                    self.assertEqual(row['state'], 'started' if resume else 'unknown')
                    if resume:
                        self.assertEqual(row['slurm_last_state'], after)
                    else:
                        self.assertEqual(case._queue_only(tracked, 'RUNNING')['status'], 'unknown')
                    for name in ('.started', '.launch-claim'):
                        (Path(tracked['directory']) / name).mkdir()
                    with patch.dict(os.environ, {'SLURM_JOB_ID': '421'}, clear=True):
                        if resume:
                            with case._launch_poll(tracked, 'RUNNING'):
                                self.assertTrue(slurm._claim_start(case.project, request)['claimed'])
                        with self.assertRaises(ValueError):
                            slurm._claim_start(case.project, request)

    def test_cancellation_requires_consistent_resources_and_elapsed(self):
        for counts in (('1', '0', '0'), ('0', '1', '0'), ('0', '0', '4'), ('1', '1', '4')):
            with self.subTest(counts=counts):
                case = SlurmTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                request, _, _ = case._claimed_poll()
                tracked = case.api._load(case.project)['slurm_submissions'][request]
                when = tracked['submitted_at']
                queue = case.observation(tracked, 'RUNNING')
                acct = case.observation(tracked, 'CANCELLED', when, when, *counts)
                result = case._query_pair(tracked, subprocess.CompletedProcess([], 0, queue, ''),
                                          subprocess.CompletedProcess([], 0, acct, ''))
                self.assertEqual(result['status'], 'unknown')
                self.assertEqual(case._report(tracked, 'CANCELLED', no_start=True)['status'], 'unknown')
                self.assertEqual(case.api._load(case.project)['attempts'][request]['state'], 'unknown')

    def test_first_active_sample_and_cancellation(self):
        from itertools import product
        from salmonpy import research_slurm as slurm
        for status, split, allocated in product(
                ('RUNNING', 'COMPLETING', 'STAGE_OUT', 'STOPPED'), (False, True), (False, True)):
            with self.subTest(status=status, split=split, allocated=allocated):
                case = SlurmTests()
                self.addCleanup(case.doCleanups)
                case.setUp()
                tracked, _, _ = case._cancellation_fixture()
                request = tracked['request_id']
                if split:
                    case._queue_only(tracked, status)
                queue = '' if split else case.observation(tracked, status)
                when = tracked['submitted_at']
                counts = ('1', '4') if allocated else ('0', '0')
                acct = case.observation(tracked, 'CANCELLED', when, when, '0', *counts)
                result = case._query_pair(tracked, subprocess.CompletedProcess([], 0, queue, ''),
                                          subprocess.CompletedProcess([], 0, acct, ''))
                row = case.api._load(case.project)['attempts'][request]
                self.assertEqual(row['state'], 'failed' if allocated else 'unknown')
                self.assertFalse(result['accounting_no_start'])
                self.assertNotIn('_queue_sample', result)
                if allocated:
                    self.assertEqual(result['status'], 'CANCELLED')
                    self.assertTrue(row['started_observed'])
                    self.assertEqual(row['slurm_last_state'], 'CANCELLED')
                    start, failure = row['history'][-2:]
                    self.assertEqual((start['state'], failure['state']), ('started', 'failed'))
                    self.assertIn(status, start['supplied_reference'])
                else:
                    self.assertEqual(result['status'], 'unknown')
                with patch.dict(os.environ, {'SLURM_JOB_ID': '421'}, clear=True), self.assertRaises(ValueError):
                    slurm._claim_start(case.project, request)

    def test_cancellation_order_and_allocation(self):
        for path in ('accounting', 'together', 'split', 'outage'):
            for allocated in (True, False):
                with self.subTest(path=path, allocated=allocated):
                    case = SlurmTests()
                    self.addCleanup(case.doCleanups)
                    case.setUp()
                    request, _, poll = case._claimed_poll()
                    poll('RUNNING')
                    tracked = case.api._load(case.project)['slurm_submissions'][request]
                    if path in ('split', 'outage'):
                        case._queue_only(tracked, 'CANCELLED')
                        if path == 'outage':
                            poll(None)
                        row = case.api._load(case.project)['attempts'][request]
                        self.assertEqual(row['slurm_last_state'], 'RUNNING')
                        self.assertEqual(row['state'], 'started')
                    queue = case.observation(tracked, 'CANCELLED') if path == 'together' else ''
                    when = tracked['submitted_at']
                    counts = ('1', '4') if allocated else ('0', '0')
                    acct = case.observation(tracked, 'CANCELLED by 501', when, when, '0', *counts)
                    result = case._query_pair(tracked, subprocess.CompletedProcess([], 0, queue, ''),
                                              subprocess.CompletedProcess([], 0, acct, ''))
                    row = case.api._load(case.project)['attempts'][request]
                    self.assertEqual(row['started_observed'], True)
                    self.assertEqual(row['state'], 'failed' if allocated else 'unknown')
                    self.assertEqual(row['slurm_last_state'], 'CANCELLED' if allocated else 'RUNNING')
                    self.assertEqual(result['status'], 'CANCELLED by 501' if allocated else 'unknown')

    def test_missing_permission_cannot_commit_terminal_state(self):
        request, directory, poll = self._claimed_poll()
        poll('RUNNING')
        verified = directory / '.started' / 'verified.json'
        parked = verified.rename(directory / 'lost')
        self.assertEqual(poll()['status'], 'unknown')
        parked.rename(verified)
        self.assertEqual(poll()['status'], 'unknown')
        row = self.api._load(self.project)['attempts'][request]
        self.assertEqual(row['state'], 'unknown')
        self.assertEqual(row['slurm_last_state'], 'RUNNING')
        self.assertIn('sacct:COMPLETED', row['slurm_reports'])

    def test_finishing_then_completed(self):
        request, _, poll = self._claimed_poll()
        for status in ('RUNNING', 'COMPLETING', 'STAGE_OUT', 'COMPLETED'):
            self.assertEqual(poll(status)['status'], status)
            row = self.api._load(self.project)['attempts'][request]
            self.assertEqual(row['slurm_last_state'], status)
        self.assertEqual(row['state'], 'completed')

    def test_legacy_last_observation_from_saved_response(self):
        from salmonpy import research_attempts as attempts
        tracked, _, _ = self._cancellation_fixture()
        request = tracked['request_id']
        self._queue_only(tracked, 'COMPLETING')
        with self.api._locked(self.project) as (root, project):
            del project['attempts'][request]['slurm_last_state']
            attempts._seal(project)
            self.api._save(root, project)
        self.assertEqual(self._queue_only(tracked, 'RUNNING')['status'], 'unknown')
        self.assertEqual(self.api._load(self.project)['attempts'][request]['state'], 'unknown')

    def test_repeated_state_set_still_updates_last_state(self):
        tracked, _, _ = self._cancellation_fixture()
        for status in ('RUNNING', 'STOPPED', 'RUNNING', 'STOPPED', 'RUNNING'):
            self.assertEqual(self._queue_only(tracked, status)['status'], status)
            row = self.api._load(self.project)['attempts'][tracked['request_id']]
            self.assertEqual(row['slurm_last_state'], status)

    def test_conflict_then_completion(self):
        request, _, poll = self._claimed_poll()
        self.assertEqual(poll('RUNNING')['status'], 'RUNNING')
        tracked = self.api._load(self.project)['slurm_submissions'][request]
        conflict = self._report(tracked, 'PENDING', self.observation(tracked, 'RUNNING'))
        self.assertEqual(conflict['scheduler_status'], 'reconcile_multiple_jobs')
        self.assertEqual(conflict['status'], 'unknown')
        self.assertEqual(poll()['status'], 'unknown')
        self.assertEqual(self.api.status(self.project)['attempts'][request]['state'], 'unknown')

    def test_allocation_loss_after_confirmed_cancellation(self):
        request, _, _ = self._claimed_poll()
        tracked = self.api._load(self.project)['slurm_submissions'][request]
        when = tracked['submitted_at']
        self._queue_only(tracked, 'RUNNING')
        allocated = self.observation(tracked, 'CANCELLED', when, when, '0', '1', '4')
        self._accounting(tracked, allocated, 'failed')
        self._accounting(tracked, allocated, 'failed')
        self._queue_only(tracked, 'CANCELLED')
        self._accounting(tracked, self.observation(tracked, 'CANCELLED', when, when, '0', '0', '0'), 'unknown')
        self._accounting(tracked, allocated, 'unknown')

    def test_replacement_rechecks_slurm_before_handoff(self):
        from salmonpy import research_attempts as attempts, research_scheduler as jobs
        for poll in (False, True):
            for late in (False, True):
                with self.subTest(poll=poll, late=late):
                    case = SlurmTests()
                    self.addCleanup(case.doCleanups)
                    case.setUp()
                    tracked, cancelled, step = case._cancellation_fixture()
                    row = case._accounting(tracked, cancelled, 'not_started')
                    scope = {key: row[key] for key in ('case_id', 'proposal_id', 'proposal_sha256', 'kind')}
                    attempts.reserve_planned_attempt(case.project, request_id='replacement', **scope)
                    output = cancelled + step if late else cancelled
                    expected = 'unknown' if late else 'not_started'
                    if poll:
                        case._accounting(tracked, output, expected)
                    with case.api._locked(case.project) as (root, state), patch(
                            'salmonpy.research_slurm.subprocess.run', side_effect=[
                                subprocess.CompletedProcess([], 0, '', ''),
                                subprocess.CompletedProcess([], 0, output, '')]):
                        if late:
                            with self.assertRaises(ValueError):
                                jobs._refresh_prior(root, state, 'replacement')
                        else:
                            jobs._refresh_prior(root, state, 'replacement')
                    saved = case.api._load(case.project)['attempts']
                    self.assertEqual(saved[tracked['request_id']]['state'], expected)
                    self.assertEqual(saved['replacement']['state'], 'reserved')

    def test_activity_after_release_blocks_replacement(self):
        from salmonpy import research_attempts as attempts, research_scheduler as jobs
        with patch('salmonpy.research_slurm.time.sleep', side_effect=lambda _: self.run_accept()), patch(
                'salmonpy.research_slurm.subprocess.run',
                return_value=subprocess.CompletedProcess([], 0, '421;cluster\n', '')):
            tracked = self.wait()
        request = tracked['request_id']
        for _ in range(2):
            self.assertEqual(self._report(tracked, 'CANCELLED', no_start=True)['status'], 'CANCELLED')
        row = self.api._load(self.project)['attempts'][request]
        self.assertEqual(row['state'], 'not_started')
        scope = {key: row[key] for key in ('case_id', 'proposal_id', 'proposal_sha256', 'kind')}
        attempts.reserve_planned_attempt(self.project, request_id='replacement', **scope)
        for report in ('RUNNING', 'COMPLETED', 'CANCELLED'):
            self.assertEqual(self._report(tracked, report)['status'], 'unknown')
            state = self.api._load(self.project)
            self.assertEqual(state['attempts'][request]['state'], 'unknown')
            self.assertEqual(state['attempts']['replacement']['state'], 'reserved')
            with self.assertRaisesRegex(ValueError, 'unresolved Slurm'):
                jobs._check_batch_start(state, 'replacement')
            with self.assertRaises(ValueError):
                attempts.reserve_planned_attempt(self.project, request_id='another', **scope)

    def test_failure_then_completion(self):
        request, _, poll = self._claimed_poll()
        for status in ('RUNNING', 'FAILED', 'FAILED'):
            self.assertEqual(poll(status)['status'], status)
        for status in ('COMPLETED', 'FAILED', 'RUNNING', None):
            self.assertEqual(poll(status)['status'], 'unknown')
            self.assertEqual(self.api.status(self.project)['attempts'][request]['state'], 'unknown')

    def test_running_evidence_loss_during_outage(self):
        request, directory, poll = self._claimed_poll()
        self.assertEqual(poll('RUNNING')['status'], 'RUNNING')
        self.assertEqual(poll(None)['status'], 'scheduler_status_unavailable')
        self.assertEqual(self.api.status(self.project)['attempts'][request]['state'], 'started')
        parked = (directory / '.started').rename(directory / 'lost')
        result = poll(None)
        self.assertEqual(result['status'], 'unknown')
        self.assertEqual(result['scheduler_status'], 'scheduler_status_unavailable')
        parked.rename(directory / '.started')
        self.assertEqual(poll()['status'], 'unknown')
        self.assertEqual(self.api.status(self.project)['attempts'][request]['state'], 'unknown')

    def test_late_cancellation_stays_disputed(self):
        request, _, poll = self._claimed_poll()
        self.assertEqual(poll()['status'], 'COMPLETED')
        self.assertEqual(self.api.status(self.project)['attempts'][request]['state'], 'completed')
        result = poll('CANCELLED by 501')
        self.assertEqual(result['status'], 'unknown')
        self.assertEqual(result['scheduler_status'], 'CANCELLED by 501')
        self.assertEqual(poll()['status'], 'unknown')
        self.assertEqual(self.api.status(self.project)['attempts'][request]['state'], 'unknown')

    def test_completed_job_is_disputed_after_evidence_loss(self):
        from salmonpy import research_slurm as slurm
        with patch('salmonpy.research_slurm.time.sleep', side_effect=lambda _: self.run_accept()), patch(
                'salmonpy.research_slurm.subprocess.run',
                return_value=subprocess.CompletedProcess([], 0, '421;cluster\n', '')):
            tracked = self.wait()
        request = tracked['request_id']
        directory = Path(tracked['directory'])
        for name in ('.started', '.launch-claim'):
            (directory / name).mkdir()
        with patch.dict(os.environ, {'SLURM_JOB_ID': '421'}, clear=True), self._launch_poll(tracked):
            slurm._claim_start(self.project, request)

        def poll():
            with patch('salmonpy.research_slurm.subprocess.run', side_effect=[
                    subprocess.CompletedProcess([], 0, '', ''),
                    subprocess.CompletedProcess([], 0, self.observation(
                        tracked, 'COMPLETED', tracked['submitted_at'], '42'), '')]):
                return slurm.job_status(self.project, request)
        self.assertEqual(poll()['status'], 'COMPLETED')
        self.assertEqual(self.api.status(self.project)['attempts'][request]['state'], 'completed')
        parked = (directory / '.started').rename(directory / 'lost')
        result = poll()
        self.assertEqual(result['status'], 'unknown')
        self.assertEqual(result['scheduler_status'], 'COMPLETED')
        parked.rename(directory / '.started')
        self.assertEqual(poll()['status'], 'unknown')
        row = self.api.status(self.project)['attempts'][request]
        self.assertEqual(row['state'], 'unknown')
        self.assertTrue(row['started_observed'])
        self.assertEqual([e['state'] for e in row['history']], ['started', 'completed', 'unknown'])

    def test_mixed_queue_rechecks_before_srun(self):
        import shlex
        self.project = self.root / 'mixed queue'
        self.api.prepare(self.project, task_id='research_mixed_workflow', purpose='mock')
        self.plan.update(stage='FDTD', conditions={'tddft_ids': []})
        self.prepare_proposal()

        def confirm(_seconds):
            code, _, error = self.run_accept()
            self.assertEqual(code, 0, error)

        with patch('salmonpy.research_slurm.time.sleep', side_effect=confirm), patch(
                'salmonpy.research_slurm.subprocess.run',
                return_value=subprocess.CompletedProcess([], 0, '421;cluster\n', '')) as submit:
            self.wait()
        wrapper = submit.call_args.args[0][-1]
        acquire, launch = wrapper.split(' && ')[-2:]
        self.assertTrue(launch.startswith('exec srun '))
        argv = shlex.split(acquire)[3:]
        self.assertEqual(argv[0], 'claim-start')
        from salmonpy import research_slurm as slurm
        tracked, = self.api.status(self.project)['slurm_submissions'].values()
        def observe(status):
            with self.api._locked(self.project) as (root, project):
                item = project['slurm_submissions'][tracked['request_id']]
                item['status'] = status
                slurm._record_observation(root, project, item)
                slurm._save(root, project)
        def attempt_claim():
            with self._launch_poll(tracked, 'RUNNING'):
                return slurm.main(argv)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), patch.dict(
                os.environ, SLURM_JOB_ID='421', SLURM_RESTART_COUNT='0', CODEX_THREAD_ID=''):
            self.assertEqual(attempt_claim(), 2)
            directory = Path(tracked['directory'])
            claim, marker = [shlex.split(part) for part in wrapper.split(' && ')[1:3]]
            self.assertEqual(claim, ['mkdir', '--', str(directory / '.launch-claim')])
            self.assertEqual(marker, ['mkdir', '--', str(directory / '.started')])
            # Only the two exclusive mkdir operations, never the launcher.
            subprocess.run(claim, check=True)
            self.assertEqual(attempt_claim(), 2)
            subprocess.run(marker, check=True)
            (directory / '.started').rename(directory / 'lost')
            self.assertNotEqual(subprocess.run(claim, capture_output=True).returncode, 0)
            self.assertEqual(attempt_claim(), 2)
            (directory / 'lost').rename(directory / '.started')
            observe('PENDING')
            observe('RUNNING')
            self.assertEqual(self.api.status(self.project)['attempts'][tracked['request_id']]['state'], 'started')
            for changes in [dict(SLURM_JOB_ID='422'), dict(SLURM_RESTART_COUNT='1')]:
                with patch.dict(os.environ, changes):
                    self.assertEqual(attempt_claim(), 2)
            self.executable.write_bytes(b'changed in queue')
            self.assertEqual(attempt_claim(), 2)
            self.executable.write_bytes(b'fixture, never executed')
            with redirect_stdout(io.StringIO()):
                self.assertEqual(attempt_claim(), 0)
                self.assertEqual(attempt_claim(), 2)
            observe('FAILED')
            self.assertEqual(attempt_claim(), 2)

    def test_wait_detects_terminal_confirmation_and_submits_once(self):
        from salmonpy.research_slurm import job_status

        def confirm(_seconds):
            result, output, error = self.run_accept()
            self.assertEqual(result, 0, error)
            self.assertIn('この確認後にジョブが投入されます', output)
            self.assertIn('現在の監査 SHA256', output)

        def scheduler(argv, **kwargs):
            if argv[0] == 'sbatch':
                state = self.api.status(self.project)
                tracked, = state['slurm_submissions'].values()
                self.assertEqual(tracked['status'], 'submission_unknown')
                self.assertIn('--no-requeue', argv)
                wrapper = argv[-1]
                self.assertIn('sha256sum --check --status', wrapper)
                self.assertIn('mkdir --', wrapper)
                directory = Path(tracked['directory'])
                staged = directory / '.salmon-executable'
                self.assertIn(str(staged), wrapper)
                self.assertNotIn(str(self.executable), wrapper)
                self.assertEqual(self.api._pin_record(staged)['sha256'], self.sha)
                self.assertEqual(staged.stat().st_mode & 0o777, 0o500)
                self.assertIn(self.sha + '  .salmon-executable', (directory / '.launch-sha256').read_text(encoding='utf-8'))
                resources = self.plan['resources']
                self.assertIn(f"exec srun --ntasks={resources['mpi_ranks']} --cpus-per-task={resources['threads']} --mpi=pmix", wrapper)
                self.assertEqual(kwargs['env']['SLURM_CONF'], '/fixture/slurm.conf')
                self.assertFalse({'SLURM_MPI_TYPE', 'SLURM_NTASKS_PER_NODE', 'SRUN_EXPORT_ENV', 'SBATCH_EXPORT'} & kwargs['env'].keys())
                return subprocess.CompletedProcess(argv, 0, '421;cluster\n', '')
            tracked, = self.api.status(self.project)['slurm_submissions'].values()
            self.assertEqual(argv[argv.index('--clusters') + 1], 'cluster')
            fields = ('Unknown', '0') if argv[0] == 'sacct' else ()
            output = (self.observation(tracked, 'RUNNING', *fields, job='999')
                      + self.observation(tracked, 'PENDING', *fields))
            return subprocess.CompletedProcess(argv, 0, output, '')

        session_env = {'SLURM_CONF': '/fixture/slurm.conf', 'SLURM_MPI_TYPE': 'none',
                       'SLURM_NTASKS_PER_NODE': '99', 'SRUN_EXPORT_ENV': 'NONE', 'SBATCH_EXPORT': 'NONE'}
        with patch.dict(os.environ, session_env), patch(
                'salmonpy.research_slurm.time.sleep', side_effect=confirm), patch(
                'salmonpy.research_slurm.subprocess.run', side_effect=scheduler) as run:
            first = self.wait()
            self.assertEqual(self.wait(), first)
            self.assertEqual(job_status(self.project, first['request_id'])['status'], 'PENDING')
            self.assertEqual([call.args[0][0] for call in run.call_args_list], ['sbatch', 'squeue', 'sacct'])
        self.assertEqual(first['job_id'], '421')
        self.assertEqual(self.api.status(self.project)['attempts'][first['request_id']]['state'], 'reserved')
        from salmonpy import research_scheduler
        from salmonpy.errors import InputError
        before = self.api.status(self.project)
        attempt = before['attempts'][first['request_id']]
        with self.assertRaisesRegex(InputError, 'Slurm'):
            research_scheduler.prepare_attempt(
                self.project, self.root, script=self.executable, request_id=first['request_id'],
                proposal_id=attempt['proposal_id'], proposal_sha256=attempt['proposal_sha256'])
        self.assertEqual(self.api.status(self.project)['attempts'], before['attempts'])
        self.assertFalse(list(self.root.glob('trial-*')))
        with patch('salmonpy.research_slurm.subprocess.run', side_effect=[
                subprocess.CompletedProcess([], 0, self.observation(first, 'RUNNING'), ''),
                subprocess.CompletedProcess([], 0, self.observation(first, 'RUNNING', first['submitted_at'], '1'), '')]):
            self.assertEqual(job_status(self.project, first['request_id'])['status'], 'RUNNING')
        self.assertEqual(self.api.status(self.project)['attempts'][first['request_id']]['state'], 'started')

    def test_changed_proposal_requires_fresh_confirmation(self):
        from salmonpy.errors import InputError

        def replace(_seconds):
            self.plan['conditions']['grid'] = [12, 12, 12]
            self.prepare_proposal()

        with patch('salmonpy.research_slurm.time.sleep', side_effect=replace), patch(
                'salmonpy.research_slurm.subprocess.run') as run:
            with self.assertRaisesRegex(InputError, 'changed'):
                self.wait()
            run.assert_not_called()

    def test_changed_audit_rejects_terminal_confirmation(self):
        from salmonpy import preparation
        original = preparation.check_job

        def reordered_findings(*args):
            result = original(*args)
            result['not_checked'].reverse()
            return result

        def reinspect():
            with patch.object(preparation, 'check_job', side_effect=reordered_findings):
                refreshed = self.api.inspect(self.project)
            self.assertFalse(refreshed['reaudit']['review_required'])

        result, _, error = self.run_accept(before_reply=reinspect)
        self.assertEqual(result, 2)
        self.assertIn('audit changed', error)

    def test_lost_submission_ack_is_never_retried(self):
        from salmonpy.research_slurm import job_status

        from salmonpy.errors import InputError
        from salmonpy.research_attempts import record_planned_transition

        def confirm(_seconds):
            result, _, error = self.run_accept()
            self.assertEqual(result, 0, error)

        with patch('salmonpy.research_slurm.time.sleep', side_effect=confirm), patch(
                'salmonpy.research_slurm.subprocess.run',
                side_effect=subprocess.TimeoutExpired('sbatch', 30)) as run:
            first = self.wait()
            self.assertIsNone(first['job_id'])
            self.assertEqual(first['status'], 'submission_unknown')
            self.assertEqual(self.wait(), first)
            run.assert_called_once()
        attempt = self.api.status(self.project)['attempts'][first['request_id']]
        for target in ('not_started', 'started', 'failed'):
            with self.subTest(target=target), self.assertRaisesRegex(InputError, 'cannot be updated'):
                record_planned_transition(
                    self.project, proposal_id=attempt['proposal_id'], proposal_sha256=attempt['proposal_sha256'],
                    request_id=first['request_id'], state=target, reference='unverified')
        self.assertEqual(self.api.status(self.project)['attempts'][first['request_id']]['state'], 'reserved')
        with patch('salmonpy.research_slurm.subprocess.run', side_effect=[
                subprocess.CompletedProcess([], 0, '', ''),
                subprocess.CompletedProcess([], 0, self.observation(first, 'COMPLETED', first['submitted_at'], '42'), ''),
        ]) as run:
            recovered = job_status(self.project, first['request_id'])
            self.assertEqual((recovered['job_id'], recovered['status']), ('421', 'unknown'))
            self.assertEqual(recovered['scheduler_status'], 'COMPLETED')
            self.assertIn('--job-name', run.call_args.args[0])
            self.assertIn('--starttime', run.call_args.args[0])

        state = self.api.status(self.project)
        self.assertEqual(state['slurm_submissions'][first['request_id']]['job_id'], '421')
        self.assertEqual(state['attempts'][first['request_id']]['state'], 'unknown')
        self.assertEqual([(a['actor'], a['action']) for a in state['summary']['next_actions']],
                         [('human', 'reconcile_attempt')])
        with patch('salmonpy.research_slurm.subprocess.run',
                   side_effect=[
                    subprocess.CompletedProcess([], 0, '', ''),
                    subprocess.CompletedProcess(
                        [], 0, self.observation(first, 'COMPLETED', first['submitted_at'], '42'), ''),
                ]) as run:
            job_status(self.project, first['request_id'])
            argv = run.call_args.args[0]
            self.assertEqual(argv[argv.index('--jobs') + 1], '421')
        self.assertEqual(self.api.status(self.project)['generation'], state['generation'])

    def test_wait_ignores_preexisting_confirmation(self):
        result, _, error = self.run_accept()
        self.assertEqual(result, 0, error)
        old_id = self.api.status(self.project)['confirmations'][-1]['id']

        def confirm(_seconds):
            run.assert_not_called()
            result, _, error = self.run_accept()
            self.assertEqual(result, 0, error)

        with patch('salmonpy.research_slurm.time.sleep', side_effect=confirm) as sleep, patch(
                'salmonpy.research_slurm.subprocess.run',
                return_value=subprocess.CompletedProcess([], 0, '421\n', '')) as run:
            self.assertEqual(self.wait()['job_id'], '421')
            sleep.assert_called_once()
            run.assert_called_once()
        self.assertNotEqual(self.api.status(self.project)['confirmations'][-1]['id'], old_id)

    def test_cli_announces_ready_before_accept_and_keeps_json_on_stdout(self):
        from salmonpy.research_slurm import main

        self.assertEqual(self.run_accept()[0], 0)
        stdout = io.StringIO()
        stderr = io.StringIO()

        def accept_after_prompt(_seconds):
            scheduler.assert_not_called()
            self.assertIn('確認待ちの準備ができました', stderr.getvalue())
            self.assertIn('python -m salmonpy.research accept', stderr.getvalue())
            self.assertEqual(self.run_accept()[0], 0)

        with redirect_stdout(stdout), redirect_stderr(stderr), patch(
                'salmonpy.research_slurm.time.sleep', side_effect=accept_after_prompt) as sleep, patch(
                'salmonpy.research_slurm.subprocess.run', side_effect=[
                    subprocess.CompletedProcess([], 0, '421\n', ''),
                    subprocess.CompletedProcess([], 0, '', ''),
                    subprocess.CompletedProcess([], 0, '', ''),
                ]) as scheduler:
            self.assertEqual(main(['wait-submit', str(self.project), '--validated-sha256', self.sha]), 0)
            sleep.assert_called_once()
        self.assertEqual(stderr.getvalue().count('確認待ちの準備ができました'), 1)
        self.assertEqual(json.loads(stdout.getvalue())['job_id'], '421')

    def _cancellation_fixture(self):
        with patch('salmonpy.research_slurm.time.sleep', side_effect=lambda _: self.run_accept()), patch(
                'salmonpy.research_slurm.subprocess.run',
                return_value=subprocess.CompletedProcess([], 0, '421;cluster\n', '')):
            tracked = self.wait()
        when = tracked['submitted_at']
        cancelled = self.observation(tracked, 'CANCELLED by 501', when, when, '0', '0', '0')
        step = self.observation(tracked, 'RUNNING', when, '42', job='421.batch')
        return tracked, cancelled, step

    def _accounting(self, tracked, output, expected):
        from salmonpy.research_slurm import job_status
        request = tracked['request_id']
        with patch('salmonpy.research_slurm.subprocess.run', side_effect=[
                subprocess.CompletedProcess([], 0, '', ''),
                subprocess.CompletedProcess([], 0, output, '')]):
            result = job_status(self.project, request)
        row = self.api._load(self.project)['attempts'][request]
        self.assertEqual(row['state'], expected)
        if expected == 'unknown':
            self.assertEqual(result['status'], 'unknown')
        return row

    def test_accounting_field_matrix(self):
        from itertools import product
        from salmonpy.research_slurm import _accounting_record
        _, cancelled, step = self._cancellation_fixture()
        invalid = ('421.', 'CANCELLED by x', 'bad\x00name', 'bad/cluster',
                   '2025-02-29T00:00:00', '9999-99-99T99:99:99', '2026-12-01T24:00:00',
                   '-1', '1.0', '18446744073709551616')
        for line in (cancelled, step):
            good = tuple(line.strip().split('|'))
            self.assertEqual(_accounting_record(line), good)
            rejected = 0
            for fields in product(*[(value, '', bad) for value, bad in zip(good, invalid)]):
                if fields == good:
                    continue
                try:
                    _accounting_record('|'.join(fields))
                except ValueError:
                    rejected += 1
                else:
                    self.fail(f'accepted malformed accounting: {fields}')
            self.assertEqual(rejected, 3**10 - 1)
            for index in range(10):
                with self.assertRaises(ValueError):
                    _accounting_record('|'.join(good[:index] + good[index+1:]))
            with self.assertRaises(ValueError):
                _accounting_record(line.strip() + '|extra')

    def test_accounting_chronology(self):
        from salmonpy.research_slurm import _accounting_record
        _, cancelled, _ = self._cancellation_fixture()
        fields = cancelled.strip().split('|')
        fields[4:7] = ['2024-02-29T01:00:00', '2024-02-29T01:00:01', '2024-02-29T01:00:02']
        _accounting_record('|'.join(fields))
        for index in (5, 6):
            bad = fields.copy()
            bad[index] = '2024-02-29T00:59:59'
            with self.assertRaises(ValueError):
                _accounting_record('|'.join(bad))

    def _assert_invalid_accounting_sticks(self, tracked, bad, clean):
        row = self._accounting(tracked, bad, 'unknown')
        self.assertIn('incomplete_accounting', row['slurm_execution'])
        self.assertIn('invalid Slurm accounting', row['slurm_evidence_error'])
        self._accounting(tracked, clean, 'unknown')
        self._accounting(tracked, clean, 'unknown')
        from salmonpy import research_attempts as attempts
        scope = {key: row[key] for key in ('case_id', 'proposal_id', 'proposal_sha256', 'kind')}
        with self.assertRaisesRegex(ValueError, 'active or unknown'):
            attempts.reserve_planned_attempt(self.project, request_id='replacement', **scope)

    def test_completion_without_execution_is_disputed(self):
        request, _, poll = self._claimed_poll()
        tracked = self.api._load(self.project)['slurm_submissions'][request]
        bad = self.observation(tracked, 'COMPLETED', 'Unknown', 'Unknown', '0', '0', '0')
        row = self._accounting(tracked, bad, 'unknown')
        self.assertIn('lacks execution', row['slurm_evidence_error'])
        self.assertEqual(poll()['status'], 'unknown')

    def test_completion_consistency_matrix(self):
        from itertools import product
        from salmonpy.research_slurm import _accounting_conflict, _accounting_record
        tracked, _, _ = self._cancellation_fixture()
        when = tracked['submitted_at']
        for start, end, nodes, cpus in product((when, 'Unknown'), (when, 'Unknown'), ('0','1'), ('0','4')):
            fields = _accounting_record(self.observation(tracked, 'COMPLETED', start, end, '0', nodes, cpus))
            valid = start == end == when and nodes == '1' and cpus == '4'
            self.assertEqual(_accounting_conflict(fields) is None, valid)

    def test_unidentifiable_queue_row_is_not_foreign(self):
        tracked, cancelled, _ = self._cancellation_fixture()
        queue = self.observation(tracked, 'RUNNING').replace('421|', '|', 1)
        self.assertEqual(self._report(tracked, 'CANCELLED', queue, no_start=True)['status'], 'unknown')
        self._accounting(tracked, cancelled, 'unknown')

    def test_incomplete_queue_prevents_release(self):
        tracked, cancelled, _ = self._cancellation_fixture()
        truncated = self.observation(tracked, 'RUNNING').rsplit('|', 1)[0]
        result = self._report(tracked, 'CANCELLED', truncated, no_start=True)
        self.assertEqual(result['status'], 'unknown')
        self.assertEqual(result['scheduler_status'], 'invalid_queue')
        self._accounting(tracked, cancelled, 'unknown')

    def test_foreign_broken_step_does_not_block_release(self):
        tracked, cancelled, step = self._cancellation_fixture()
        other = step.replace('421.batch', '999.batch').rstrip()[:-1]
        self._accounting(tracked, other + '\n' + cancelled, 'not_started')

    def test_old_step_with_recycled_id_is_excluded(self):
        tracked, cancelled, step = self._cancellation_fixture()
        old = step.replace(tracked['submitted_at'], '2001-01-01T00:00:00')
        self._accounting(tracked, cancelled + old, 'not_started')
        later = datetime.fromisoformat(tracked['submitted_at']) + timedelta(hours=3)
        current = step.replace(tracked['submitted_at'], later.isoformat())
        with patch('salmonpy.research_slurm._query_time', return_value=later + timedelta(minutes=1)):
            row = self._accounting(tracked, current, 'unknown')
        self.assertIn('job_step', row['slurm_execution'])

    def _lost_ack_with_step(self, separate):
        with patch('salmonpy.research_slurm.time.sleep', side_effect=lambda _: self.run_accept()), patch(
                'salmonpy.research_slurm.subprocess.run', side_effect=subprocess.TimeoutExpired('sbatch', 30)):
            tracked = self.wait()
        self.assertIsNone(tracked['job_id'])
        cancelled = self.observation(tracked, 'CANCELLED', 'Unknown', '0')
        step = self.observation(tracked, 'RUNNING', tracked['submitted_at'], '42', job='421.batch')
        if separate:
            self._accounting(tracked, step, 'reserved')
        row = self._accounting(tracked, cancelled if separate else cancelled + step, 'unknown')
        self.assertIn('job_step', row['slurm_execution'])
        self._accounting(tracked, cancelled, 'unknown')
        saved = self.api._load(self.project)['slurm_submissions'][tracked['request_id']]
        self.assertEqual(saved['job_id'], '421')
        self.assertFalse(saved['accounting_no_start'])

    def test_step_during_id_recovery(self):
        self._lost_ack_with_step(False)

    def test_step_before_id_recovery(self):
        self._lost_ack_with_step(True)

    def _query_pair(self, tracked, queue, accounting):
        from salmonpy import research_slurm as slurm
        with patch.object(slurm.subprocess, 'run', side_effect=[queue, accounting]):
            return slurm.job_status(self.project, tracked['request_id'])

    def _queue_only(self, tracked, status):
        return self._query_pair(tracked, subprocess.CompletedProcess(
            [], 0, self.observation(tracked, status), ''), subprocess.CompletedProcess([], 1, '', 'offline'))

    def test_queue_completion_then_running_cannot_claim(self):
        from salmonpy import research_slurm as slurm
        tracked, _, _ = self._cancellation_fixture()
        request = tracked['request_id']
        directory = Path(tracked['directory'])
        for name in ('.started', '.launch-claim'):
            (directory / name).mkdir()
        with patch.dict(os.environ, {'SLURM_JOB_ID': '421'}, clear=True):
            for status in ('COMPLETED', 'RUNNING', 'RUNNING'):
                result = self._queue_only(tracked, status)
                if status == 'RUNNING':
                    self.assertEqual(result['status'], 'unknown')
                with self.assertRaises(ValueError):
                    slurm._claim_start(self.project, request)
        row = self.api._load(self.project)['attempts'][request]
        self.assertEqual(row['state'], 'unknown')
        self.assertNotIn('slurm_claim', row)
        self.assertFalse((directory / '.started' / 'verified.json').exists())

    def _terminal_then_success(self, status):
        request, _, poll = self._claimed_poll()
        tracked = self.api._load(self.project)['slurm_submissions'][request]
        self._queue_only(tracked, status)
        poll(None)
        for _ in range(2):
            self.assertEqual(poll()['status'], 'unknown')
        row = self.api._load(self.project)['attempts'][request]
        self.assertEqual(row['state'], 'unknown')
        self.assertIn('squeue:' + status, row['slurm_reports'])
        self.assertIn('sacct:COMPLETED', row['slurm_reports'])

    def test_queue_failed_then_accounting_success(self):
        self._terminal_then_success('FAILED')

    def test_queue_cancelled_then_accounting_success(self):
        self._terminal_then_success('CANCELLED')

    def test_matching_completion_from_both_sources(self):
        request, _, poll = self._claimed_poll()
        tracked = self.api._load(self.project)['slurm_submissions'][request]
        self._queue_only(tracked, 'COMPLETED')
        self.assertNotEqual(self.api._load(self.project)['attempts'][request]['state'], 'completed')
        self.assertEqual(poll()['status'], 'COMPLETED')
        self.assertEqual(self.api._load(self.project)['attempts'][request]['state'], 'completed')

    def _cut_id(self, source, timeout):
        from salmonpy import research_slurm as slurm
        tracked, cancelled, _ = self._cancellation_fixture()
        prefix = self.observation(tracked, 'PENDING', job='999') + '42'
        if source == 'sacct':
            prefix = self.observation(tracked, 'PENDING', 'Unknown', '0', job='999') + '42'
        broken = (subprocess.TimeoutExpired(source, 10, output=prefix.encode()) if timeout
                  else subprocess.CompletedProcess([], 1, prefix, 'interrupted'))
        queue = broken if source == 'squeue' else subprocess.CompletedProcess([], 0, '', '')
        acct = broken if source == 'sacct' else subprocess.CompletedProcess([], 0, cancelled, '')
        result = self._query_pair(tracked, queue, acct)
        self.assertEqual(result['status'], 'unknown')
        row = self._accounting(tracked, cancelled, 'unknown')
        self.assertIn('partial_' + source, row['slurm_execution'])
        with self.assertRaises(ValueError):
            slurm._claim_start(self.project, tracked['request_id'])

    def test_partial_foreign_record_boundaries(self):
        from salmonpy import research_slurm as slurm
        tracked, _, _ = self._cancellation_fixture()
        empty = subprocess.CompletedProcess([], 0, '', '')
        for source, record in (
                ('squeue', self.observation(tracked, 'PENDING', job='999')),
                ('sacct', self.observation(tracked, 'RUNNING', 'Unknown', '0', job='999.batch'))):
            for cut in range(1, len(record) + 1):
                failed = subprocess.CompletedProcess([], 1, record[:cut], 'interrupted')
                replies = [failed, empty] if source == 'squeue' else [empty, failed]
                with self.subTest(source=source, cut=cut), patch.object(
                        slurm.subprocess, 'run', side_effect=replies):
                    result = slurm._query_job(tracked)
                    self.assertEqual('evidence_error' in result, cut < len(record))

    def test_queue_cut_id_timeout(self):
        self._cut_id('squeue', True)

    def test_queue_cut_id_error(self):
        self._cut_id('squeue', False)

    def test_accounting_cut_id_timeout(self):
        self._cut_id('sacct', True)

    def test_accounting_cut_id_error(self):
        self._cut_id('sacct', False)

    def _state_then_cancel(self, source, status):
        tracked, cancelled, _ = self._cancellation_fixture()
        if source == 'squeue':
            result = self._queue_only(tracked, status)
        else:
            result = self._report(tracked, status, no_start=True)
        if status == 'STOPPED':
            self.assertEqual(result['status'], status)
            # STOPPED contradicts a later claim of zero allocation and zero elapsed time.
            row = self._accounting(tracked, cancelled, 'unknown')
            self.assertTrue(row['started_observed'])
            self.assertIn('execution_observed', row['slurm_execution'])
        else:
            self.assertEqual(result['status'], 'unknown')
            self._accounting(tracked, cancelled, 'unknown')

    def test_stopped_queue_cannot_release(self):
        self._state_then_cancel('squeue', 'STOPPED')

    def test_stopped_accounting_cannot_release(self):
        self._state_then_cancel('sacct', 'STOPPED')

    def test_unclassified_queue_cannot_release(self):
        self._state_then_cancel('squeue', 'UNLISTED')

    def test_unclassified_accounting_cannot_release(self):
        self._state_then_cancel('sacct', 'UNLISTED')

    def test_requeued_queue_cannot_release(self):
        self._state_then_cancel('squeue', 'REQUEUED')

    def test_requeue_hold_accounting_cannot_release(self):
        self._state_then_cancel('sacct', 'REQUEUE_HOLD')

    def test_partial_running_queue_blocks_release(self):
        tracked, cancelled, _ = self._cancellation_fixture()
        result = self._query_pair(tracked, subprocess.CompletedProcess(
            [], 1, self.observation(tracked, 'RUNNING'), 'interrupted'),
            subprocess.CompletedProcess([], 0, cancelled, ''))
        self.assertEqual(result['status'], 'unknown')
        row = self._accounting(tracked, cancelled, 'unknown')
        self.assertIn('partial_squeue', row['slurm_execution'])
        self.assertIn('squeue:RUNNING', row['slurm_reports'])

    def _partial_step(self, timeout):
        tracked, cancelled, step = self._cancellation_fixture()
        failure = (subprocess.TimeoutExpired('sacct', 10, output=step.encode()) if timeout
                   else subprocess.CompletedProcess([], 1, step, 'interrupted'))
        result = self._query_pair(tracked, subprocess.CompletedProcess([], 0, '', ''), failure)
        self.assertEqual(result['status'], 'unknown')
        row = self._accounting(tracked, cancelled, 'unknown')
        self.assertIn('partial_sacct', row['slurm_execution'])
        self.assertIn('job_step', row['slurm_execution'])

    def test_partial_step_blocks_release(self):
        self._partial_step(False)

    def test_timeout_with_step_blocks_release(self):
        self._partial_step(True)

    def test_partial_completion_is_not_success(self):
        request, _, poll = self._claimed_poll()
        tracked = self.api._load(self.project)['slurm_submissions'][request]
        output = self.observation(tracked, 'COMPLETED', tracked['submitted_at'], '42')
        result = self._query_pair(tracked, subprocess.CompletedProcess([], 0, '', ''),
                                  subprocess.CompletedProcess([], 1, output, 'interrupted'))
        self.assertEqual(result['status'], 'unknown')
        self.assertEqual(poll()['status'], 'unknown')

    def test_queue_completion_after_release(self):
        from salmonpy import research_slurm as slurm
        tracked, cancelled, _ = self._cancellation_fixture()
        self._accounting(tracked, cancelled, 'not_started')
        with patch.object(slurm.subprocess, 'run', side_effect=[
                subprocess.CompletedProcess([], 0, self.observation(tracked, 'COMPLETED'), ''),
                subprocess.CompletedProcess([], 1, '', 'unavailable')]):
            result = slurm.job_status(self.project, tracked['request_id'])
        self.assertEqual(result['status'], 'unknown')
        self.assertEqual(result['scheduler_status'], 'COMPLETED')
        self._accounting(tracked, cancelled, 'unknown')

    def test_future_cancellation_blocks_release(self):
        tracked, cancelled, _ = self._cancellation_fixture()
        future = '2099-01-01T00:00:00'
        bad = self.observation(tracked, 'CANCELLED', future, future, '0', '0', '0')
        self._assert_invalid_accounting_sticks(tracked, bad, cancelled)

    def test_query_time_boundary(self):
        from salmonpy import research_slurm as slurm
        now = datetime(2026, 1, 1)
        limit = now + slurm._CLOCK_SKEW
        for index in (4, 5, 6):
            fields = ['Unknown'] * 7
            fields[index] = limit.isoformat()
            slurm._check_query_time(fields, now)
            fields[index] = (limit + timedelta(seconds=1)).isoformat()
            with self.assertRaises(ValueError):
                slurm._check_query_time(fields, now)

    def test_recycled_step_inside_clock_skew(self):
        tracked, cancelled, step = self._cancellation_fixture()
        old = datetime.fromisoformat(tracked['submitted_at']) - timedelta(seconds=90)
        old_step = step.replace(tracked['submitted_at'], old.isoformat())
        self._accounting(tracked, old_step, 'reserved')
        row = self._accounting(tracked, cancelled + old_step, 'not_started')
        self.assertNotIn('job_step', row.get('slurm_execution', []))
        self.assertNotIn('slurm_pending_steps', row)

    def test_blank_step_id_blocks_release(self):
        tracked, cancelled, step = self._cancellation_fixture()
        self._assert_invalid_accounting_sticks(tracked, cancelled + step.replace('421.batch', ''), cancelled)

    def test_impossible_equal_times_block_release(self):
        tracked, cancelled, _ = self._cancellation_fixture()
        bad = self.observation(tracked, 'CANCELLED', '9999-99-99T99:99:99', '9999-99-99T99:99:99', '0', '0', '0')
        self._assert_invalid_accounting_sticks(tracked, bad, cancelled)

    def test_missing_cpu_then_clean_cancellation(self):
        tracked, cancelled, _ = self._cancellation_fixture()
        self._assert_invalid_accounting_sticks(tracked, cancelled.rstrip()[:-1], cancelled)

    def test_truncated_step_prevents_release(self):
        tracked, cancelled, _ = self._cancellation_fixture()
        self._accounting(tracked, cancelled + '421.batch|RUNNING|broken', 'unknown')
        self._accounting(tracked, cancelled, 'unknown')

    def test_step_disappears_before_cancellation(self):
        tracked, cancelled, step = self._cancellation_fixture()
        self._accounting(tracked, cancelled + step, 'unknown')
        row = self._accounting(tracked, cancelled, 'unknown')
        self.assertIn('job_step', row['slurm_execution'])

    def test_step_only_before_release(self):
        tracked, cancelled, step = self._cancellation_fixture()
        row = self._accounting(tracked, step, 'reserved')
        self.assertEqual(row['slurm_pending_steps'], [['421', 'cluster', tracked['submitted_at']]])
        row = self._accounting(tracked, cancelled, 'unknown')
        self.assertIn('job_step', row['slurm_execution'])
        self.assertNotIn('slurm_pending_steps', row)

    def test_unrelated_step_does_not_block_release(self):
        tracked, cancelled, step = self._cancellation_fixture()
        self._accounting(tracked, cancelled + step.replace('421.batch', '999.batch'), 'not_started')

    def test_step_only_after_release(self):
        tracked, cancelled, step = self._cancellation_fixture()
        self._accounting(tracked, cancelled, 'not_started')
        self._accounting(tracked, step, 'unknown')
        self._accounting(tracked, cancelled, 'unknown')

    def test_allocation_disappears_before_cancellation(self):
        tracked, cancelled, _ = self._cancellation_fixture()
        when = tracked['submitted_at']
        allocated = self.observation(tracked, 'CANCELLED by 501', when, when, '0', '1', '8')
        self._accounting(tracked, allocated, 'unknown')
        self._accounting(tracked, cancelled, 'unknown')

    def test_running_to_completed_between_queries(self):
        request, _, poll = self._claimed_poll()
        tracked = self.api._load(self.project)['slurm_submissions'][request]
        result = self._report(tracked, 'COMPLETED', self.observation(tracked, 'RUNNING'))
        self.assertEqual(result['status'], 'COMPLETED')
        self.assertEqual(poll()['status'], 'COMPLETED')
        self.assertEqual(self.api.status(self.project)['attempts'][request]['state'], 'completed')

    def test_deadline_after_reservation_save_does_not_submit(self):
        from salmonpy import research_slurm
        from salmonpy.errors import InputError

        now = 0
        save = research_slurm._save

        def slow_save(root, state):
            nonlocal now
            save(root, state)
            now = 6

        with patch.object(research_slurm.time, 'monotonic', side_effect=lambda: now), patch.object(
                research_slurm.time, 'sleep', side_effect=lambda _: self.run_accept()), patch.object(
                research_slurm, '_save', side_effect=slow_save), patch.object(
                research_slurm.subprocess, 'run') as scheduler:
            with self.assertRaisesRegex(InputError, 'Wait expired'):
                self.wait()
            state = self.api.status(self.project)
            tracked, = state['slurm_submissions'].values()
            self.assertEqual(tracked['status'], 'not_submitted_timeout')
            self.assertEqual(state['attempts'][tracked['request_id']]['state'], 'not_started')
            self.assertEqual(research_slurm.job_status(self.project, tracked['request_id']), tracked)
            scheduler.assert_not_called()

        old_confirmation = self.api.status(self.project)['confirmations'][-1]['id']
        with patch.object(research_slurm.time, 'sleep', side_effect=lambda _: self.run_accept()) as accept, patch.object(
                research_slurm.subprocess, 'run',
                return_value=subprocess.CompletedProcess([], 0, '422;cluster\n', '')) as scheduler:
            restarted = self.wait()
            self.assertEqual(restarted['job_id'], '422')
            self.assertNotEqual(restarted['request_id'], tracked['request_id'])
            accept.assert_called_once()
            scheduler.assert_called_once()
        state = self.api.status(self.project)
        self.assertNotEqual(state['confirmations'][-1]['id'], old_confirmation)
        self.assertEqual(state['attempts'][tracked['request_id']]['state'], 'not_started')

    def test_status_ignores_unrelated_rows_and_refuses_conflicting_matches(self):
        from salmonpy.research_slurm import job_status

        with patch('salmonpy.research_slurm.time.sleep', side_effect=lambda _: self.run_accept()), patch(
                'salmonpy.research_slurm.subprocess.run',
                return_value=subprocess.CompletedProcess([], 0, '421;cluster\n', '')):
            tracked = self.wait()
        request_id = tracked['request_id']
        start = tracked['submitted_at']
        unrelated = ''.join((
            self.observation(tracked, 'CANCELLED', 'Unknown', '0', cluster='other'),
            self.observation(tracked, 'CANCELLED', 'Unknown', '0', name='other-job'),
            self.observation(tracked, 'CANCELLED', 'Unknown', '0', submitted='2001-01-01T00:00:00'),
            self.observation(tracked, 'CANCELLED', 'Unknown', '0', submitted='2099-01-01T00:00:00'),
        ))
        conflict = (self.observation(tracked, 'CANCELLED', 'Unknown', '0')
                    + self.observation(tracked, 'RUNNING', start, '42'))
        for queue_output, output, expected in (
                ('', unrelated, 'scheduler_status_unavailable'),
                ('', unrelated + conflict, 'reconcile_multiple_jobs'),
                (self.observation(tracked, 'RUNNING'),
                 self.observation(tracked, 'CANCELLED', 'Unknown', '0'), 'reconcile_multiple_jobs')):
            with self.subTest(expected=expected), patch('salmonpy.research_slurm.subprocess.run', side_effect=[
                    subprocess.CompletedProcess([], 0, queue_output, ''),
                    subprocess.CompletedProcess([], 0, output, ''),
            ]) as scheduler:
                result = job_status(self.project, request_id)
                if expected == 'reconcile_multiple_jobs':
                    self.assertEqual(result['status'], 'unknown')
                    self.assertEqual(result['scheduler_status'], expected)
                else:
                    self.assertEqual(result['status'], expected)
                self.assertTrue(all('--clusters' in call.args[0] for call in scheduler.call_args_list))
            state = self.api.status(self.project)
            if expected == 'reconcile_multiple_jobs':
                self.assertEqual(state['attempts'][request_id]['state'], 'unknown')
            else:
                self.assertEqual(state['attempts'][request_id]['state'], 'reserved')
                self.assertEqual(state['slurm_submissions'][request_id], tracked)

    def test_local_job_keeps_local_scope_and_pins_scheduler_timestamp(self):
        from salmonpy.research_slurm import job_status

        with patch('salmonpy.research_slurm.time.sleep', side_effect=lambda _: self.run_accept()), patch(
                'salmonpy.research_slurm.subprocess.run',
                return_value=subprocess.CompletedProcess([], 0, '421\n', '')):
            tracked = self.wait()
        request_id = tracked['request_id']
        receipt_time = datetime.fromisoformat(tracked['submitted_at'])
        scheduler_time = (receipt_time - timedelta(seconds=1)).isoformat()
        for timestamp, expected in (
                (scheduler_time, 'RUNNING'), (tracked['submitted_at'], 'scheduler_status_unavailable'),
                (scheduler_time, 'RUNNING')):
            with patch('salmonpy.research_slurm.subprocess.run', side_effect=[
                    subprocess.CompletedProcess([], 0, self.observation(tracked, 'RUNNING', submitted=timestamp), ''),
                    subprocess.CompletedProcess([], 1, '', 'accounting unavailable'),
            ]) as run:
                observed = job_status(self.project, request_id)
                self.assertEqual(observed['status'], expected)
                self.assertTrue(all('--local' in call.args[0] for call in run.call_args_list))
                self.assertTrue(all('--clusters' not in call.args[0] for call in run.call_args_list))
        saved = self.api.status(self.project)['slurm_submissions'][request_id]
        self.assertEqual(saved['cluster'], 'cluster')
        self.assertEqual(saved['scheduler_submitted_at'], scheduler_time)

    def test_modified_staged_executable_stops_before_reservation_or_submission(self):
        from salmonpy.errors import InputError

        def changed_copy(_source, destination):
            destination.write_bytes(b'changed after checking the original executable')

        with patch('salmonpy.research_slurm.time.sleep', side_effect=lambda _: self.run_accept()), patch(
                'salmonpy.research_slurm.shutil.copyfile', side_effect=changed_copy), patch(
                'salmonpy.research_slurm.subprocess.run') as scheduler:
            with self.assertRaisesRegex(InputError, 'changed while staging'):
                self.wait()
            scheduler.assert_not_called()
        self.assertFalse(self.api.status(self.project)['attempts'])

    def test_sbatch_launch_error_allows_new_terminal_confirmation(self):
        from salmonpy.research_slurm import job_status

        with patch('salmonpy.research_slurm.time.sleep', side_effect=lambda _: self.run_accept()), patch(
                'salmonpy.research_slurm.subprocess.run',
                side_effect=FileNotFoundError(errno.ENOENT, 'No such file', 'sbatch')) as scheduler:
            missed = self.wait()
            self.assertEqual(job_status(self.project, missed['request_id']), missed)
            scheduler.assert_called_once()
        self.assertEqual(missed['status'], 'not_submitted_client_error')
        self.assertIn('sbatch could not start', missed['diagnostic'])
        self.assertEqual(self.api.status(self.project)['attempts'][missed['request_id']]['state'], 'not_started')

        with patch('salmonpy.research_slurm.time.sleep', side_effect=lambda _: self.run_accept()) as confirm, patch(
                'salmonpy.research_slurm.subprocess.run',
                return_value=subprocess.CompletedProcess([], 0, '423\n', '')) as scheduler:
            accepted = self.wait()
            confirm.assert_called_once()
            scheduler.assert_called_once()
        self.assertEqual(accepted['job_id'], '423')
        self.assertNotEqual(accepted['request_id'], missed['request_id'])



def load_tests(loader, tests, pattern):
    return unittest.TestSuite(SlurmTests(name) for name in SlurmTests.__dict__
                              if name.startswith('test_'))
