"""Reporting existing evidence must not rerun calculations or certify physics."""
import hashlib
import json
from io import StringIO
from pathlib import Path
import importlib.util
import shutil
import struct
from unittest.mock import patch
import unittest

from test_research import ResearchTests


class ExistingEvidenceReportTests(ResearchTests):
    def setUp(self):
        super().setUp()
        self.assertIsNotNone(importlib.util.find_spec('salmonpy.research_report'),
                             'existing evidence reporting is missing')
        from salmonpy import research_report
        from salmonpy.outputs import save_research_record
        self.reports = research_report
        staged = self.ready()
        # Build synthetic references from the original proposal. The report
        # must still verify the current on-disk evidence independently.
        self.snapshots = staged['snapshots']
        self.binding = {'proposal_id': staged['id'], 'proposal_sha256': staged['sha256']}
        self.plot = self.root / 'comparison.txt'
        self.plot.write_text('Synthetic test artifact, not a scientific figure.\n', encoding='utf-8')
        self.evidence = self.root / 'evidence.json'
        save_research_record(self.evidence, material={'id': 'synthetic'},
                             conditions={'analysis_window': 'synthetic'}, results={},
                             convergence={'status': 'not_assessed'}, cost={'seconds': None},
                             outcome='completed', artifacts={'comparison': self.plot})
        self.sha = hashlib.sha256(self.evidence.read_bytes()).hexdigest()

    def report(self, **changes):
        args = dict(self.binding, manifest_sha256=self.sha,
                    figure_artifacts={'accuracy/0': 'comparison'})
        args.update(changes)
        return self.reports.report(self.project, self.evidence, **args)

    def test_missing_comparison_is_shown_without_physical_verdict(self):
        with patch('subprocess.Popen') as launch:
            result = self.report()
        launch.assert_not_called()
        self.assertEqual(result['missing_figures'], ['lower_cost/0'])
        self.assertIsNone(result['scientific_assessment'])
        self.assertFalse(result['execution_authorized'])
        self.assertFalse(result['solver_started'])
        self.assertFalse(result['figure_rendering_verified'])
        self.assertEqual(result['recorded_conditions'], {'analysis_window': 'synthetic'})

    def test_all_associations_do_not_imply_accuracy_or_approval(self):
        result = self.report(figure_artifacts={'accuracy/0': 'comparison',
                                             'lower_cost/0': 'comparison'})
        self.assertEqual(result['missing_figures'], [])
        self.assertFalse(result['human_approved'])
        self.assertIsNone(result['scientific_assessment'])

    def test_report_retry_is_idempotent_without_launch(self):
        first = self.report()
        before = self.api.status(self.project)
        with patch('subprocess.Popen') as launch:
            self.assertEqual(first, self.report())
        launch.assert_not_called()
        self.assertEqual(before, self.api.status(self.project))

    def test_unknown_figure_or_artifact_is_refused(self):
        for mapping in ({'accuracy/99': 'comparison'}, {'accuracy/0': 'missing'}):
            with self.subTest(mapping=mapping):
                with self.assertRaises(ValueError):
                    self.report(figure_artifacts=mapping)

    def test_changed_artifact_or_manifest_is_refused(self):
        original = self.plot.read_bytes()
        self.plot.write_text('changed', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.report()
        self.plot.write_bytes(original)
        with self.assertRaises(ValueError):
            self.report(manifest_sha256='0' * 64)

    def test_historical_report_checks_snapshot(self):
        self.assertEqual(self.report()['audit_status'], 'current')
        self.stage()
        with patch.object(self.api, '_checker_identity', return_value={'changed': True}):
            result = self.report()
            self.assertEqual(result['audit_status'], 'stale')
            self.assertEqual(result['proposal_id'], self.binding['proposal_id'])
        path = self.project / 'proposals' / self.binding['proposal_id'] / 'input.json'
        path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.report()

    def test_failed_publication_keeps_previous_state(self):
        before = self.api.status(self.project)
        with patch.object(self.api.os, 'replace', side_effect=OSError('report write failed')):
            with self.assertRaises(OSError):
                self.report()
        self.assertEqual(before, self.api.status(self.project))
        self.assertEqual(self.plot.read_text(encoding='utf-8'),
                         'Synthetic test artifact, not a scientific figure.\n')

    def test_missing_optional_assessment_stays_unknown(self):
        record = json.loads(self.evidence.read_text(encoding='utf-8'))
        record.pop('scientific_assessment')
        self.evidence.write_text(json.dumps(record), encoding='utf-8')
        self.sha = hashlib.sha256(self.evidence.read_bytes()).hexdigest()
        self.assertIsNone(self.report()['scientific_assessment'])

    def test_cli_report_reads_existing_evidence_without_launch(self):
        mapping = self.root / 'figures.json'
        mapping.write_text('{"accuracy/0":"comparison"}', encoding='utf-8')
        output = StringIO()
        def invoke(arguments):
            try:
                return self.api.main(arguments)
            except SystemExit:
                self.fail('report CLI is not registered')
        with patch('subprocess.Popen') as launch, patch('sys.stdout', output):
            code = invoke(['report', str(self.project),
                                  '--proposal', self.binding['proposal_id'],
                                  '--sha256', self.binding['proposal_sha256'],
                                  '--evidence', str(self.evidence),
                                  '--manifest-sha256', self.sha, '--figures', str(mapping)])
        launch.assert_not_called()
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())['missing_figures'], ['lower_cost/0'])

    def test_report_does_not_change_review_state(self):
        before = self.api.status(self.project)
        self.report()
        after = self.api.status(self.project)
        self.assertEqual(before['state'], after['state'])
        self.assertEqual(before['confirmations'], after['confirmations'])
        self.assertFalse(after['human_approved'])

    def test_relocated_project_cannot_publish_report(self):
        copied = self.root / 'copy'
        shutil.copytree(self.project, copied)
        with self.assertRaises(ValueError):
            self.reports.report(copied, self.evidence, **self.binding,
                                manifest_sha256=self.sha, figure_artifacts={})

    def test_lost_acknowledgement_does_not_duplicate_report(self):
        original = self.api.os.replace
        def saved_then_error(source, target):
            original(source, target)
            raise OSError('acknowledgement lost')
        with patch.object(self.api.os, 'replace', side_effect=saved_then_error):
            with self.assertRaises(OSError):
                self.report()
        before = self.api.status(self.project)
        self.report()
        self.assertEqual(before, self.api.status(self.project))

    def save_reference(self, mode, binding=None, execution=None):
        from salmonpy import research_save_journal as journal
        from salmonpy import research_writer_releases as releases
        store = self.root / ('save-' + mode)
        store.mkdir()
        store = store.resolve()
        owners = {'rank-0': ['state']}
        context = {
            'kind': 'caller-owned-mpi-save',
            'attempt_id': 'synthetic-attempt',
            'save_id': 'save-1',
            'generation': 1,
            'step': 3,
            'layout_sha256': releases.release_layout_sha256(owners),
        }
        if mode != 'unknown':
            def callback(owner):
                return {'status': int(mode == 'failed'), 'step': 3}
            try:
                journal.simulate_durable_save(store, callback, context=context, owners=owners,
                                             max_bytes=1024, callback_id='inert-v1',
                                             proposal_binding=binding, execution_binding=execution)
            except ValueError:
                if mode != 'failed':
                    raise
            if mode == 'corrupt':
                (store / 'simulation-save-journal/save-1.outcome.json').write_bytes(b'invalid')
        return {'store': str(store), 'save_id': 'save-1'}

    def test_save_diagnostics_preserve_each_status_and_never_authorize(self):
        before = self.api.status(self.project)
        for mode, expected in (('success', 'success'), ('failed', 'failed'),
                               ('unknown', 'execution_unknown'), ('corrupt', 'corrupt')):
            ref = self.save_reference(mode)
            with patch('subprocess.Popen') as launch:
                result = self.report(save_journals=[ref])
            launch.assert_not_called()
            item = result['save_diagnostics'][0]
            self.assertEqual(item['query']['status'], expected)
            self.assertFalse(item['retry_authorized'])
            self.assertFalse(item['scientific_success_certified'])
            self.assertFalse(result['execution_authorized'])
            self.assertIn('protected_writer_scope', item['missing_checks'])
            self.assertEqual(result['recorded_outcome'], 'completed')
            if expected == 'execution_unknown':
                self.assertIn('resolved_save_execution_outcome', item['missing_checks'])
            if expected == 'corrupt':
                self.assertIn('valid_save_records', item['missing_checks'])
            self.assertTrue(item['query']['records']['intent'].startswith(str(self.root.resolve())))
        after = self.api.status(self.project)
        self.assertEqual(before['state'], after['state'])
        self.assertEqual(before['confirmations'], after['confirmations'])

    def test_save_report_does_not_modify_journal_and_repeats_idempotently(self):
        ref = self.save_reference('success')
        from pathlib import Path
        store = Path(ref['store'])
        def snapshot():
            return {str(p): (p.stat().st_mtime_ns, p.read_bytes())
                    for p in store.rglob('*') if p.is_file()}
        before = snapshot()
        first = self.report(save_journals=[ref])
        self.assertEqual(self.report(save_journals=[ref]), first)
        self.assertEqual(snapshot(), before)
        self.assertFalse(first['conditions_correspondence_verified'])

    def test_save_reference_cannot_supply_a_status_or_permission(self):
        ref = self.save_reference('unknown')
        for refs in ([{**ref, 'status': 'success'}], [{**ref, 'approved': True}],
                     [ref, ref], 'not a list', [ref] * 17):
            with self.assertRaises(ValueError):
                self.report(save_journals=refs)

    def test_without_save_reference_reports_no_claim(self):
        self.assertEqual(self.report()['save_diagnostics'], [])

    def test_cli_report_loads_save_references_and_stops(self):
        ref = self.save_reference('unknown')
        path = self.root / 'save-references.json'
        path.write_text(json.dumps([ref]), encoding='utf-8')
        output = StringIO()
        with patch('subprocess.Popen') as launch, patch('sys.stdout', output):
            code = self.api.main(['report', str(self.project),
                                  '--proposal', self.binding['proposal_id'],
                                  '--sha256', self.binding['proposal_sha256'],
                                  '--evidence', str(self.evidence),
                                  '--manifest-sha256', self.sha,
                                  '--save-journals', str(path)])
        launch.assert_not_called()
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())['save_diagnostics'][0]['query']['status'],
                         'execution_unknown')

    def proposal_save_binding(self):
        return {
            'project_id': self.prepared_project_id,
            **self.binding,
            'case_id': 'reference',
            'kind': 'initial',
        }

    def reserve_save_attempt(self):
        from salmonpy import research_attempts
        return research_attempts.reserve_planned_attempt(
            self.project, **self.binding, request_id='synthetic-attempt',
            case_id='reference', kind='initial')

    def test_matching_save_metadata_does_not_authorize_or_change_attempt(self):
        before = self.reserve_save_attempt()
        ref = self.save_reference('success', self.proposal_save_binding())
        result = self.report(save_journals=[ref])
        item = result['save_diagnostics'][0]
        self.assertEqual(item['binding_status'], 'matching_recorded_scope')
        self.assertFalse(item['proposal_correspondence_verified'])
        self.assertFalse(item['retry_authorized'])
        from salmonpy import research_attempts
        after = research_attempts.planned_attempts(self.project, **self.binding)
        self.assertEqual(before['ledger'], after['ledger'])
        self.assertEqual(before['usage'], after['usage'])

    def test_unbound_and_unregistered_attempt_are_distinct(self):
        ref = self.save_reference('success')
        self.assertEqual(self.report(save_journals=[ref])['save_diagnostics'][0]['binding_status'],
                         'unbound')
        ref = self.save_reference('failed', self.proposal_save_binding())
        self.assertEqual(self.report(save_journals=[ref])['save_diagnostics'][0]['binding_status'],
                         'unregistered_attempt')

    def test_other_proposal_and_other_case_are_not_matches(self):
        self.reserve_save_attempt()
        binding = self.proposal_save_binding()
        ref = self.save_reference('success', {**binding, 'proposal_sha256': '0' * 64})
        self.assertEqual(self.report(save_journals=[ref])['save_diagnostics'][0]['binding_status'],
                         'different_proposal')
        ref = self.save_reference('failed', {**binding, 'case_id': 'other'})
        self.assertEqual(self.report(save_journals=[ref])['save_diagnostics'][0]['binding_status'],
                         'different_attempt')

    def test_unknown_and_corrupt_do_not_gain_binding_match(self):
        self.reserve_save_attempt()
        binding = self.proposal_save_binding()
        for mode in ('unknown', 'corrupt'):
            ref = self.save_reference(mode, binding)
            item = self.report(save_journals=[ref])['save_diagnostics'][0]
            self.assertEqual(item['binding_status'], 'unavailable')
            self.assertFalse(item['retry_authorized'])

    def test_matching_report_does_not_enable_execute(self):
        self.reserve_save_attempt()
        ref = self.save_reference('success', self.proposal_save_binding())
        result = self.report(save_journals=[ref])
        self.assertEqual(result['save_diagnostics'][0]['binding_status'], 'matching_recorded_scope')
        error = StringIO()
        with patch('subprocess.Popen') as launch, patch('sys.stderr', error):
            code = self.api.main(['execute', str(self.project)])
        launch.assert_not_called()
        self.assertNotEqual(code, 0)
        self.assertIn('no calculation started', error.getvalue())

    def test_failed_save_can_match_metadata_without_granting_retry(self):
        self.reserve_save_attempt()
        ref = self.save_reference('failed', self.proposal_save_binding())
        item = self.report(save_journals=[ref])['save_diagnostics'][0]
        self.assertEqual(item['binding_status'], 'matching_recorded_scope')
        self.assertEqual(item['query']['status'], 'failed')
        self.assertIn('successful_save_completion', item['missing_checks'])
        self.assertFalse(item['retry_authorized'])
        self.assertFalse(item['proposal_correspondence_verified'])

    def test_released_reservation_is_not_a_launch_or_retry_permission(self):
        self.reserve_save_attempt()
        from salmonpy import research_attempts
        research_attempts.record_planned_transition(
            self.project, **self.binding, request_id='synthetic-attempt',
            state='not_started', reference='synthetic not-started fixture')
        before = research_attempts.planned_attempts(self.project, **self.binding)
        ref = self.save_reference('success', self.proposal_save_binding())
        item = self.report(save_journals=[ref])['save_diagnostics'][0]
        self.assertEqual(item['planning_state'], 'not_started')
        self.assertFalse(item['retry_authorized'])
        self.assertFalse(item['query']['execution_authorized'])
        after = research_attempts.planned_attempts(self.project, **self.binding)
        self.assertEqual(before['ledger'], after['ledger'])
        self.assertEqual(before['usage'], after['usage'])

    def test_later_corruption_does_not_rewrite_previous_snapshot(self):
        self.reserve_save_attempt()
        ref = self.save_reference('success', self.proposal_save_binding())
        first = self.report(save_journals=[ref])
        from pathlib import Path
        record = Path(ref['store']) / 'simulation-save-journal/save-1.outcome.json'
        record.write_bytes(b'corrupt fixture')
        second = self.report(save_journals=[ref])
        self.assertNotEqual(first['id'], second['id'])
        item = second['save_diagnostics'][0]
        self.assertEqual(item['query']['status'], 'corrupt')
        self.assertEqual(item['binding_status'], 'unavailable')
        self.assertIn('valid_save_records', item['missing_checks'])
        self.assertIn('without repair or retry', item['interpretation'])
        self.assertTrue(item['query']['records']['outcome'])
        self.assertFalse(item['retry_authorized'])
        self.assertEqual(first['save_diagnostics'][0]['query']['status'], 'success')

    def execution_save_binding(self, component_changes=None):
        from salmonpy import research_start_context as start
        from salmonpy import research_save_journal as journal
        components = {
            'input_sha256': self.snapshots['input.json'],
            'code_sha256': self.snapshots.get('calculation.py'),
            'runtime_sha256': 'a' * 64,
        }
        components.update(component_changes or {})
        execution = {'adapter_id': 'inert-adapter', 'snapshot_id': 'snapshot-1',
                     'execution_sha256': journal._digest(components)}
        packet = self.api.display(self.project)
        request = {
            'protocol': 1, 'operation': 'start', 'request_id': 'request-save',
            'body': {**execution, 'attempt_id': 'synthetic-attempt', 'kind': 'initial'},
        }
        permission = {
            'mode': 'simulation_only', 'id': 'permission-save', 'state': 'confirmed',
            'operation': 'execute',
            **{key: packet[key] for key in ('project_id', 'task_id', 'proposal_id',
                                           'proposal_sha256', 'packet_sha256')},
            **execution, 'case_id': 'reference', 'attempt_id': 'synthetic-attempt',
            'kind': 'initial', 'issued_at': 100, 'expires_at': 200,
        }
        with patch.object(start.research_ingress, 'peer_credentials', return_value=(503, 20)):
            with patch.object(start.time, 'time', return_value=150):
                start.simulate_start_request(
                    self.project, object(), json.dumps(request).encode('utf-8'),
                    principals={'human': 501, 'ai': 502, 'control': 503, 'worker': 504},
                    execution=execution, permission=permission)
        return {**execution, 'components': components}

    def test_execution_digest_match_is_not_runtime_verification(self):
        execution = self.execution_save_binding()
        ref = self.save_reference('success', self.proposal_save_binding(), execution)
        item = self.report(save_journals=[ref])['save_diagnostics'][0]
        self.assertEqual(item['execution_binding_status'], 'matching_recorded_execution')
        self.assertFalse(item['runtime_bytes_verified'])
        self.assertFalse(item['retry_authorized'])

    def test_old_checked_start_survives_checker_change(self):
        execution = self.execution_save_binding()
        ref = self.save_reference('success', self.proposal_save_binding(), execution)
        self.stage()
        with patch.object(self.api, '_checker_identity', return_value={'changed': True}):
            result = self.report(save_journals=[ref])
        self.assertEqual(result['audit_status'], 'stale')
        self.assertEqual(result['save_diagnostics'][0]['execution_binding_status'], 'matching_recorded_execution')

    def test_unavailable_checker_preserves_reporting_only(self):
        with patch.object(self.api, '_checker_identity', side_effect=FileNotFoundError('catalog')):
            self.assertEqual(self.report()['audit_status'], 'stale')
            state = self.api.status(self.project)
            self.assertEqual(state['proposals'][state['latest']]['audit_status'], 'stale')
            with self.assertRaisesRegex(ValueError, 'stale'):
                self.api.display(self.project)

    def test_missing_and_failed_audits_remain_visible(self):
        for audit, expected in ((None, 'missing'), ({}, 'failed')):
            with self.api._locked(self.project) as (root, state):
                state['proposals'][self.binding['proposal_id']]['audit'] = audit
                self.api._save(root, state)
            self.assertEqual(self.report()['audit_status'], expected)
            with self.assertRaises(ValueError):
                self.api.display(self.project)

    def test_changed_adapter_snapshot_or_runtime_are_diagnosed(self):
        from salmonpy import research_save_journal as journal
        execution = self.execution_save_binding()
        changed = {**execution, 'snapshot_id': 'different-snapshot'}
        ref = self.save_reference('success', self.proposal_save_binding(), changed)
        item = self.report(save_journals=[ref])['save_diagnostics'][0]
        self.assertEqual(item['execution_binding_status'], 'different_execution')
        components = {**execution['components'], 'runtime_sha256': 'b' * 64}
        changed = {**execution, 'components': components,
                   'execution_sha256': journal._digest(components)}
        ref = self.save_reference('failed', self.proposal_save_binding(), changed)
        item = self.report(save_journals=[ref])['save_diagnostics'][0]
        self.assertEqual(item['execution_binding_status'], 'different_execution')

    def test_missing_checked_start_does_not_match_execution(self):
        from salmonpy import research_save_journal as journal
        self.reserve_save_attempt()
        components = {'input_sha256': 'a' * 64, 'code_sha256': None, 'runtime_sha256': 'b' * 64}
        execution = {'adapter_id': 'inert', 'snapshot_id': 'snapshot',
                     'execution_sha256': journal._digest(components), 'components': components}
        ref = self.save_reference('success', self.proposal_save_binding(), execution)
        item = self.report(save_journals=[ref])['save_diagnostics'][0]
        self.assertEqual(item['execution_binding_status'], 'no_checked_start')

    def test_input_hash_differs_even_if_checked_execution_matches(self):
        execution = self.execution_save_binding({'input_sha256': 'b' * 64})
        ref = self.save_reference('success', self.proposal_save_binding(), execution)
        item = self.report(save_journals=[ref])['save_diagnostics'][0]
        self.assertEqual(item['execution_binding_status'], 'different_input_or_code')
        self.assertFalse(item['retry_authorized'])

    def test_code_hash_differs_even_if_checked_execution_matches(self):
        execution = self.execution_save_binding({'code_sha256': 'b' * 64})
        ref = self.save_reference('success', self.proposal_save_binding(), execution)
        item = self.report(save_journals=[ref])['save_diagnostics'][0]
        self.assertEqual(item['execution_binding_status'], 'different_input_or_code')
        self.assertFalse(item['runtime_bytes_verified'])

    def runtime_reference(self):
        path = (self.root / 'inert-runtime.bin').resolve()
        path.write_bytes(b'inert runtime bytes')
        execution = self.execution_save_binding({
            'runtime_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        ref = self.save_reference('success', self.proposal_save_binding(), execution)
        ref['runtime_file'] = str(path)
        return ref, path

    def test_actual_runtime_file_match_keeps_permissions_false(self):
        ref, path = self.runtime_reference()
        before = (path.read_bytes(), path.stat().st_mtime_ns)
        with patch('subprocess.Popen') as launch:
            item = self.report(save_journals=[ref])['save_diagnostics'][0]
        launch.assert_not_called()
        self.assertEqual(item['runtime_file_check']['status'], 'match')
        self.assertFalse(item['runtime_bytes_verified'])
        self.assertFalse(item['retry_authorized'])
        self.assertEqual(before, (path.read_bytes(), path.stat().st_mtime_ns))

    def test_runtime_mismatch_and_missing_are_diagnostic_only(self):
        ref, path = self.runtime_reference()
        path.write_bytes(b'replaced runtime')
        item = self.report(save_journals=[ref])['save_diagnostics'][0]
        self.assertEqual(item['runtime_file_check']['status'], 'mismatch')
        path.unlink()
        item = self.report(save_journals=[ref])['save_diagnostics'][0]
        self.assertEqual(item['runtime_file_check']['status'], 'unreadable')
        self.assertFalse(item['retry_authorized'])

    def test_unmatched_execution_never_reads_runtime_file(self):
        ref = self.save_reference('unknown')
        ref['runtime_file'] = str((self.root / 'unread-runtime').resolve())
        from salmonpy import research_runtime_files
        with patch.object(research_runtime_files, 'inspect_runtime_file') as read:
            item = self.report(save_journals=[ref])['save_diagnostics'][0]
        read.assert_not_called()
        self.assertEqual(item['runtime_file_check']['status'], 'not_checked')


    def runtime_inventory_reference(self, *, runtime_digest=None, required_loads=None,
                                    required_cache=None, required_subjects=None, role_loads=None):
        from salmonpy import runtime
        directory = (self.root / 'runtime-inventory').resolve()
        directory.mkdir()
        files = {}
        for name in ('solver', 'dependency'):
            content = name.encode('utf-8')
            (directory / name).write_bytes(content)
            files[name] = hashlib.sha256(content).hexdigest()
        manifest = {
            'schema': 'salmonpy.runtime/1',
            'interface': runtime.INTERFACE,
            'platform': runtime.host_platform(),
            'features': [],
            'executable': 'solver',
            'files': files,
        }
        if required_loads is not None:
            manifest['required_load_paths'] = required_loads
        if required_cache is not None:
            manifest['required_shared_cache'] = required_cache
        if required_subjects is not None:
            manifest['required_loader_subjects'] = required_subjects
        if role_loads is not None:
            manifest['required_loads_by_role'] = role_loads
        raw = json.dumps(manifest).encode('utf-8')
        (directory / 'runtime.json').write_bytes(raw)
        execution = self.execution_save_binding({
            'runtime_sha256': runtime_digest or files['solver'],
            'runtime_manifest_sha256': hashlib.sha256(raw).hexdigest(),
        })
        ref = self.save_reference('success', self.proposal_save_binding(), execution)
        ref['runtime_directory'] = str(directory)
        return ref, directory

    def test_inventory_uses_bound_digest_and_reports_dependency_change(self):
        ref, directory = self.runtime_inventory_reference()
        with patch('subprocess.Popen') as launch:
            item = self.report(save_journals=[ref])['save_diagnostics'][0]
        launch.assert_not_called()
        check = item['runtime_inventory_check']
        self.assertEqual(check['status'], 'match')
        self.assertEqual(check['digest_source'], 'matching_unverified_simulation_records')
        self.assertIn('actual_dynamic_load_targets', check['not_checked'])
        self.assertFalse(item['runtime_bytes_verified'])
        self.assertFalse(check['execution_authorized'])
        (directory / 'dependency').write_bytes(b'replaced dependency')
        item = self.report(save_journals=[ref])['save_diagnostics'][0]
        self.assertEqual(item['runtime_inventory_check']['status'], 'incomplete')

    def test_inventory_rejects_manifest_with_different_recorded_executable(self):
        ref, _ = self.runtime_inventory_reference(runtime_digest='b' * 64)
        item = self.report(save_journals=[ref])['save_diagnostics'][0]
        check = item['runtime_inventory_check']
        self.assertEqual(check['status'], 'different_executable')
        self.assertEqual(check['files'], [])

    def test_legacy_execution_record_does_not_read_inventory(self):
        from salmonpy import research_runtime_files
        ref, path = self.runtime_reference()
        ref['runtime_directory'] = str(path.parent)
        with patch.object(research_runtime_files, 'inspect_runtime_inventory') as read:
            item = self.report(save_journals=[ref])['save_diagnostics'][0]
        read.assert_not_called()
        self.assertEqual(item['runtime_file_check']['status'], 'match')
        self.assertEqual(item['runtime_inventory_check']['reason'], 'no_recorded_manifest_digest')

    def test_reference_cannot_override_inventory_digest(self):
        ref = self.save_reference('unknown')
        ref['runtime_manifest_sha256'] = 'b' * 64
        with self.assertRaises(ValueError):
            self.report(save_journals=[ref])

    def test_mismatched_checked_start_does_not_read_inventory(self):
        from salmonpy import research_runtime_files, research_save_journal
        execution = self.execution_save_binding()
        components = {**execution['components'], 'runtime_manifest_sha256': 'b' * 64}
        execution = {**execution, 'components': components,
                     'execution_sha256': research_save_journal._digest(components)}
        ref = self.save_reference('success', self.proposal_save_binding(), execution)
        ref['runtime_directory'] = str(self.root.resolve())
        ref['loader_runtime_directories'] = {'launcher': str(self.root.resolve())}
        with patch.object(research_runtime_files, 'inspect_runtime_inventory') as read:
            item = self.report(save_journals=[ref])['save_diagnostics'][0]
        read.assert_not_called()
        self.assertEqual(item['execution_binding_status'], 'different_execution')
        self.assertEqual(item['runtime_inventory_check']['status'], 'not_checked')
        self.assertEqual(item['runtime_loader_group_check']['reason'], 'fixed_execution_not_matched')


    def saved_loader_reference(self, ref, observation):
        path = (self.root / 'saved-loader.json').resolve()
        raw = json.dumps(observation).encode('utf-8')
        path.write_bytes(raw)
        ref['loader_observation'] = str(path)
        ref['loader_observation_sha256'] = hashlib.sha256(raw).hexdigest()
        return path

    def test_saved_loader_reports_match_and_mismatch_without_launch(self):
        ref, directory = self.runtime_inventory_reference(required_loads=['dependency'])
        solver = str(directory / 'solver')
        dependency = str(directory / 'dependency')
        matches = {'status': 'match', 'byte_count': 32,
                   'memory_sha256': 'a' * 64, 'disk_sha256': 'a' * 64}
        self.saved_loader_reference(ref, {
            'source': 'child_dyld_image_names', 'status': 'observed',
            'before': ['/python'], 'after': [solver, dependency],
            'mapped_file_checks': [
                {'image_name': solver, 'status': 'same_backing_file', 'text_bytes_check': matches},
                {'image_name': dependency, 'status': 'same_backing_file',
                 'text_bytes_check': {**matches, 'status': 'mismatch', 'disk_sha256': 'b' * 64}},
            ],
        })
        with patch('subprocess.Popen') as launch:
            item = self.report(save_journals=[ref])['save_diagnostics'][0]
        launch.assert_not_called()
        result = item['runtime_text_observation_check']
        statuses = {entry['path']: entry['status'] for entry in result['required_files']}
        self.assertEqual(statuses, {solver: 'recorded_match', dependency: 'recorded_mismatch'})
        self.assertFalse(result['observation_authenticated'])
        self.assertFalse(result['execution_authorized'])

    def test_saved_loader_preserves_unverified_and_not_observed(self):
        ref, directory = self.runtime_inventory_reference(required_loads=['dependency'])
        solver = str(directory / 'solver')
        self.saved_loader_reference(ref, {
            'source': 'child_dyld_image_names', 'status': 'observed',
            'before': ['/python'], 'after': [solver],
            'mapped_file_checks': [{'image_name': solver, 'text_bytes_check': {
                'status': 'unverified', 'reason': 'image_name_is_in_dyld_shared_cache'}}],
        })
        result = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_text_observation_check']
        self.assertEqual(
            [(row['status'], row['reason']) for row in result['required_files']],
            [('not_observed', 'absent_from_after_snapshot'),
             ('unverified', 'image_name_is_in_dyld_shared_cache')])

    def test_saved_python_host_exec_requires_matching_main_path_and_backing(self):
        ref, directory = self.runtime_inventory_reference()
        exe = str(directory / 'solver')
        stat_result = Path(exe).stat()
        backing = {'device': stat_result.st_dev & 0xffffffff, 'inode': stat_result.st_ino}
        record = {
            'source': 'darwin_current_python_dyld', 'status': 'observed',
            'loader_subject': {'id': 'python-host', 'role': 'python_host', 'host': 'node-1', 'rank': None},
            'before': [exe], 'after': [exe],
            'mapped_file_checks': [{
                'image_name': exe, 'status': 'same_backing_file',
                'kernel_region': {'path': exe, 'identity': backing, 'status': 'file_backing_reported'},
                'text_bytes_check': {
                    'status': 'match', 'byte_count': 8,
                    'disk_sha256': 'a' * 64, 'memory_sha256': 'a' * 64,
                },
            }],
        }

        def check():
            self.saved_loader_reference(ref, record)
            result = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_text_observation_check']
            self.assertFalse(result['execution_authorized'])
            return result['main_executable_check']

        missing = check()
        self.assertEqual(missing['reason'], 'saved_python_executable_path_missing')
        identical_copy = directory / 'copy'
        identical_copy.write_bytes(Path(exe).read_bytes())
        record['main_executable'] = {'status': 'observed', 'path': str(identical_copy)}
        self.assertEqual(check()['reason'], 'python_executable_path_differs')

        record['main_executable']['path'] = exe
        matched = check()
        self.assertEqual(matched['status'], 'recorded_match')
        self.assertEqual(matched['current_file_identity'], backing)
        record['mapped_file_checks'][0]['kernel_region']['identity'] = {
            **backing, 'inode': backing['inode'] + 1,
        }
        self.assertEqual(check()['reason'], 'python_executable_backing_identity_differs')
        record['mapped_file_checks'][0]['kernel_region']['identity'] = backing
        record['mapped_file_checks'][0]['text_bytes_check'] = {
            'status': 'unverified', 'reason': 'text_not_sampled',
        }
        self.assertEqual(check()['reason'], 'text_not_sampled')

    def test_saved_loader_detects_digest_change_and_unmatched_inventory(self):
        from salmonpy import research_sealing
        ref, directory = self.runtime_inventory_reference()
        path = self.saved_loader_reference(ref, {})
        path.write_text('[]', encoding='utf-8')
        result = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_text_observation_check']
        self.assertEqual(result['reason'], 'observation_sha256_mismatch')
        (directory / 'runtime.json').write_text('{}', encoding='utf-8')
        original = research_sealing._read
        def reject_observation(fd, name):
            if name == path.name:
                self.fail('read observation with unmatched inventory')
            return original(fd, name)
        with patch.object(research_sealing, '_read', side_effect=reject_observation):
            result = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_text_observation_check']
        self.assertEqual(result['reason'], 'runtime_inventory_unavailable')

    def test_required_loader_paths_must_be_manifest_members(self):
        ref, _ = self.runtime_inventory_reference(required_loads=['outside'])
        item = self.report(save_journals=[ref])['save_diagnostics'][0]
        self.assertEqual(item['runtime_inventory_check']['status'], 'refused')


    def shared_cache_reference(self, *, manifest_uuid=None, offset=64):
        cache_uuid = '11111111-1111-1111-1111-111111111111'
        member_uuid = '22222222-2222-2222-2222-222222222222'
        observed = '/usr/lib/example.dylib'
        missing = '/usr/lib/missing.dylib'
        expected = {'member_uuid': member_uuid, 'header_file_offset': offset}
        ref, _ = self.runtime_inventory_reference(required_cache={
            'cache_uuid': manifest_uuid or cache_uuid,
            'images': {observed: expected, missing: expected},
        })
        record = {
            'image_name': observed,
            'status': 'mapped_cache_member',
            'member_uuid': member_uuid,
            'header_file_offset': 64,
            'disk_cache_file': {'status': 'uuid_match', 'disk_uuid': member_uuid, 'file_size': 128},
            'text_bytes_check': {
                'status': 'match', 'byte_count': 32, 'file_offset': 64,
                'disk_sha256': 'a' * 64, 'memory_sha256': 'a' * 64,
            },
        }
        return ref, {
            'source': 'child_dyld_image_names', 'status': 'observed',
            'before': ['/python'], 'after': ['/python', observed],
            'shared_cache': {
                'source': 'child_dyld_cache_uuid_and_live_mapping_tables',
                'status': 'observed', 'cache_uuid': cache_uuid, 'images': [record],
            },
        }

    def shared_cache_report(self, ref, observation):
        self.saved_loader_reference(ref, observation)
        with patch('subprocess.Popen', side_effect=AssertionError('launch')):
            diagnostics = self.report(save_journals=[ref])['save_diagnostics'][0]
        return diagnostics['runtime_text_observation_check']

    def test_saved_shared_cache_reports_match_and_absent_name(self):
        ref, observation = self.shared_cache_reference()
        report = self.shared_cache_report(ref, observation)
        rows = report['shared_cache']['required_images']
        self.assertEqual([(row['status'], row['reason']) for row in rows], [
            ('recorded_match', None), ('not_observed', 'absent_from_after_snapshot')])
        self.assertEqual(rows[0]['observed_header_file_offset'], 64)
        self.assertEqual(report['required_text_status_counts'], {
            'files': {'not_observed': 1},
            'shared_cache_images': {'recorded_match': 1, 'not_observed': 1},
            'current_manifest_files': {'match': 1},
        })
        self.assertFalse(report['observation_authenticated'])
        self.assertFalse(report['execution_authorized'])

    def test_saved_load_scope_distinguishes_undeclared_cache_and_before_only_names(self):
        ref, observation = self.shared_cache_reference()
        cache_record = observation['shared_cache']['images'][0]
        observation['shared_cache']['images'].append({
            **cache_record, 'image_name': '/usr/lib/extra.dylib',
        })
        observation['before'].extend(['/old.dylib', '@rpath/unresolved.dylib'])
        observation['after'].extend(['/usr/lib/extra.dylib', '/base/../alias.dylib'])
        with patch('salmonpy.research_loader_probe.path_metadata',
                   side_effect=AssertionError('outside inventory read')):
            report = self.shared_cache_report(ref, observation)
        scope = report['observed_image_scope']
        self.assertEqual(scope['observed_name_count'], 6)
        self.assertEqual(scope['before_only_names'], ['/old.dylib', '@rpath/unresolved.dylib'])
        self.assertEqual(scope['observed_inventory_files'], [])
        self.assertEqual(scope['observed_declared_shared_cache_images'], ['/usr/lib/example.dylib'])
        self.assertEqual(scope['unlisted_absolute_names'], ['/old.dylib', '/python', '/usr/lib/extra.dylib'])
        self.assertEqual(scope['unresolved_names'], ['/base/../alias.dylib', '@rpath/unresolved.dylib'])

    def test_saved_shared_cache_uuid_mismatch_refuses_byte_match(self):
        ref, observation = self.shared_cache_reference(manifest_uuid='33333333-3333-3333-3333-333333333333')
        report = self.shared_cache_report(ref, observation)['shared_cache']
        self.assertEqual(report['reason'], 'shared_cache_uuid_differs')
        self.assertEqual(report['required_images'][0]['status'], 'unverified')

    def test_saved_shared_cache_different_offset_does_not_confirm(self):
        ref, observation = self.shared_cache_reference(offset=65)
        check = self.shared_cache_report(ref, observation)['shared_cache']['required_images'][0]
        self.assertEqual(check['status'], 'unverified')
        self.assertEqual(check['reason'], 'shared_cache_header_offset_differs')

    def test_saved_shared_cache_keeps_recorded_byte_mismatch(self):
        ref, observation = self.shared_cache_reference()
        text = observation['shared_cache']['images'][0]['text_bytes_check']
        text.update(status='mismatch', disk_sha256='b' * 64)
        check = self.shared_cache_report(ref, observation)['shared_cache']['required_images'][0]
        self.assertEqual((check['status'], check['reason']), ('recorded_mismatch', 'text_sha256_differs'))

    def test_invalid_shared_cache_manifest_is_refused(self):
        ref, _ = self.runtime_inventory_reference(required_cache={
            'cache_uuid': '11111111-1111-1111-1111-111111111111',
            'images': {'/path/../example.dylib': {
                'member_uuid': '22222222-2222-2222-2222-222222222222', 'header_file_offset': 64,
            }},
        })
        self.assertEqual(self.report(save_journals=[ref])['save_diagnostics'][0]
                         ['runtime_inventory_check']['status'], 'refused')


    def loader_group_fixture(self):
        subjects = {
            'rank-0': {'role': 'mpi_rank', 'host': 'node-1', 'rank': 0},
            'rank-1': {'role': 'mpi_rank', 'host': 'node-1', 'rank': 1},
        }
        ref, directory = self.runtime_inventory_reference(required_subjects=subjects)
        path = str(directory / 'solver')
        refs = []
        for ordinal, (name, subject) in enumerate(subjects.items(), start=1):
            saved = (self.root / (name + '.json')).resolve()
            observation = {
                'source': 'child_dyld_image_names', 'status': 'observed',
                'loader_subject': {'id': name, **subject},
                'child_identity': {'pid': ordinal, 'parent_pid': 800, 'uid': 501,
                                   'start_sec': 12, 'start_usec': 0},
                'before': ['/python'], 'after': ['/python', path],
            }
            raw = json.dumps(observation).encode('utf-8')
            saved.write_bytes(raw)
            refs.append({'subject_id': name, 'path': str(saved), 'sha256': hashlib.sha256(raw).hexdigest()})
        ref['loader_observations'] = refs
        return ref

    def test_declared_loader_group_compares_both_ranks_without_launch(self):
        ref = self.loader_group_fixture()
        with patch('subprocess.Popen', side_effect=AssertionError('launch')):
            check = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_loader_group_check']
        self.assertEqual(check['status'], 'all_declared_subjects_compared')
        self.assertEqual([row['rank'] for row in check['subjects']], [0, 1])
        for row in check['subjects']:
            observation = row['observation']
            scope = observation['observed_image_scope']
            self.assertEqual(scope['observed_inventory_files'], [observation['required_files'][0]['path']])
            self.assertEqual(scope['unlisted_absolute_names'], ['/python'])
            self.assertEqual(observation['required_text_status_counts'], {
                'files': {'unverified': 1},
                'shared_cache_images': None,
                'current_manifest_files': {'match': 1},
            })
        self.assertFalse(check['observation_authenticated'])
        self.assertFalse(check['execution_authorized'])

    def test_role_loads_only_credit_the_matching_subject(self):
        subjects = {
            'launcher': {'role': 'mpi_launcher', 'host': 'node-1', 'rank': None},
            'rank-0': {'role': 'mpi_rank', 'host': 'node-1', 'rank': 0},
        }
        cache_uuid = '11111111-1111-1111-1111-111111111111'
        member = '22222222-2222-2222-2222-222222222222'
        cache_name = '/usr/lib/fixture.dylib'
        cache = {
            'cache_uuid': cache_uuid,
            'images': {cache_name: {'member_uuid': member, 'header_file_offset': 64}},
        }
        ref, directory = self.runtime_inventory_reference(
            required_cache=cache, required_subjects=subjects,
            role_loads={
                'mpi_launcher': {'files': ['dependency'], 'shared_cache_images': []},
                'mpi_rank': {'files': ['solver'], 'shared_cache_images': [cache_name]},
            },
        )
        text = {'status': 'match', 'byte_count': 32, 'file_offset': 64,
                'disk_sha256': 'a' * 64, 'memory_sha256': 'a' * 64}
        refs = []
        for pid, (name, subject) in enumerate(subjects.items(), start=1):
            file_path = str(directory / ('solver' if name == 'launcher' else 'dependency'))
            observation = {
                'source': 'child_dyld_image_names', 'status': 'observed',
                'loader_subject': {'id': name, **subject},
                'child_identity': {'pid': pid, 'parent_pid': 800, 'uid': 501,
                                   'start_sec': 12, 'start_usec': 0},
                'before': [file_path], 'after': [file_path],
                'mapped_file_checks': [{
                    'image_name': file_path,
                    'status': 'same_backing_file',
                    'text_bytes_check': text,
                }],
            }
            if name == 'launcher':
                observation['after'].append(cache_name)
                observation['shared_cache'] = {
                    'source': 'child_dyld_cache_uuid_and_live_mapping_tables',
                    'status': 'observed', 'cache_uuid': cache_uuid, 'images': [{
                        'image_name': cache_name, 'status': 'mapped_cache_member',
                        'member_uuid': member, 'header_file_offset': 64,
                        'disk_cache_file': {'status': 'uuid_match', 'disk_uuid': member, 'file_size': 128},
                        'text_bytes_check': text,
                    }],
                }
            saved = self.root / (name + '.json')
            raw = json.dumps(observation).encode('utf-8')
            saved.write_bytes(raw)
            refs.append({'subject_id': name, 'path': str(saved.resolve()), 'sha256': hashlib.sha256(raw).hexdigest()})
        ref['loader_observations'] = refs
        report = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_loader_group_check']
        launcher, rank = (row['observation'] for row in report['subjects'])
        self.assertEqual(launcher['required_load_scope'],
                         {'role': 'mpi_launcher', 'files': 'role', 'shared_cache_images': 'role'})
        self.assertEqual(rank['required_load_scope']['role'], 'mpi_rank')
        self.assertEqual(launcher['required_files'][0]['path'], str(directory / 'dependency'))
        self.assertEqual(rank['required_files'][0]['path'], str(directory / 'solver'))
        self.assertEqual(launcher['required_text_status_counts']['files'], {'not_observed': 1})
        self.assertEqual(rank['required_text_status_counts']['files'], {'not_observed': 1})
        self.assertEqual(launcher['shared_cache']['required_images'], [])
        self.assertEqual(rank['required_text_status_counts']['shared_cache_images'], {'not_observed': 1})
        self.assertFalse(report['execution_authorized'])
        ref.pop('loader_observations')
        ref.update(loader_observation=refs[0]['path'], loader_observation_sha256=refs[0]['sha256'])
        single = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_text_observation_check']
        self.assertEqual(single['required_load_scope'],
                         {'role': None, 'files': 'default', 'shared_cache_images': 'default'})
        self.assertEqual(single['required_files'][0]['path'], str(directory / 'solver'))
        self.assertEqual(single['required_text_status_counts']['files'], {'recorded_match': 1})
        self.assertEqual(single['required_text_status_counts']['shared_cache_images'], {'recorded_match': 1})

    def test_role_load_outside_declared_inventory_refuses_report(self):
        subjects = {'rank-0': {'role': 'mpi_rank', 'host': 'node-1', 'rank': 0}}
        ref, _ = self.runtime_inventory_reference(
            required_subjects=subjects, role_loads={'mpi_rank': {'files': ['absent']}},
        )
        self.assertEqual(self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_inventory_check']['status'], 'refused')

    def distinct_loader_runtime_fixture(self, subjects, *, caches=None, executables=None):
        from salmonpy import runtime

        directories = {}
        bindings = {}
        for name, subject in subjects.items():
            directory = (self.root / ('runtime-' + name)).resolve()
            directory.mkdir()
            executable = (executables or {}).get(name, name.encode('utf-8'))
            (directory / name).write_bytes(executable)
            executable_digest = hashlib.sha256(executable).hexdigest()
            manifest = {
                'schema': 'salmonpy.runtime/1',
                'interface': runtime.INTERFACE,
                'platform': runtime.host_platform(),
                'features': [],
                'executable': name,
                'files': {name: executable_digest},
                'required_loader_subjects': {name: subject},
            }
            if caches and name in caches:
                manifest['required_shared_cache'] = caches[name]
            raw = json.dumps(manifest).encode('utf-8')
            (directory / 'runtime.json').write_bytes(raw)
            directories[name] = str(directory)
            bindings[name] = {
                **subject,
                'runtime_sha256': executable_digest,
                'runtime_manifest_sha256': hashlib.sha256(raw).hexdigest(),
            }
        execution = self.execution_save_binding({'loader_runtime_bindings': bindings})
        ref = self.save_reference('success', self.proposal_save_binding(), execution)
        ref['loader_runtime_directories'] = directories
        return ref, bindings

    def write_distinct_loader_record(self, name, observation):
        path = (self.root / ('observation-' + name + '.json')).resolve()
        raw = json.dumps(observation).encode('utf-8')
        path.write_bytes(raw)
        return {'subject_id': name, 'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}

    def distinct_loader_observations(self):
        subjects = {
            'launcher': {'role': 'mpi_launcher', 'host': 'node-1', 'rank': None},
            'worker': {'role': 'worker', 'host': 'node-1', 'rank': None},
        }
        ref, bindings = self.distinct_loader_runtime_fixture(subjects)
        records = {}
        text = {'status': 'match', 'byte_count': 32, 'file_offset': 64,
                'disk_sha256': 'a' * 64, 'memory_sha256': 'a' * 64}
        for pid, (name, subject) in enumerate(subjects.items(), start=1):
            image = str(Path(ref['loader_runtime_directories'][name]) / name)
            records[name] = {
                'source': 'child_dyld_image_names', 'status': 'observed',
                'loader_subject': {'id': name, **subject},
                'child_identity': {'pid': pid, 'parent_pid': 20, 'uid': 501,
                                   'start_sec': 12, 'start_usec': 0},
                'before': [image], 'after': [image],
                'runtime_manifest_sha256': bindings[name]['runtime_manifest_sha256'],
                'mapped_file_checks': [{
                    'image_name': image, 'status': 'same_backing_file', 'text_bytes_check': text,
                }],
            }
        ref['loader_observations'] = [self.write_distinct_loader_record(name, record)
                                      for name, record in records.items()]
        return ref, records

    def distinct_loader_report(self, ref):
        with patch('subprocess.Popen', side_effect=AssertionError('launch')):
            return self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_loader_group_check']

    def mixed_loader_observations(self):
        from salmonpy.research_runtime_files import inspect_runtime_file

        ref, observations = self.distinct_loader_observations()
        template = observations['worker']
        path = template['after'][0]
        file_check = inspect_runtime_file(path, hashlib.sha256(Path(path).read_bytes()).hexdigest())
        worker_record = {
            'source': 'darwin_owned_child_executable_path', 'status': 'observed',
            'expected_path': path, 'observed_path': path, 'file_check': file_check,
            'loader_subject': template['loader_subject'],
            'runtime_manifest_sha256': template['runtime_manifest_sha256'],
            'process_identity': template['child_identity'],
            'mapped_file_check': {
                'status': 'observed_stable_file_regions', 'main_file_correspondence': 'same_backing_file',
                'files': [{
                    'path': path, 'identity': file_check['observed_file_identity'],
                    'regions': [{'size': 4, 'file_offset': 0, 'protection': 5}],
                }],
            },
        }
        ref['loader_observations'][1] = {
            **self.write_distinct_loader_record('worker', worker_record), 'kind': 'worker_image',
        }
        return ref, worker_record

    def test_distinct_loader_group_compares_launcher_and_registered_worker_image(self):
        ref, _ = self.mixed_loader_observations()
        group = self.distinct_loader_report(ref)
        self.assertEqual(group['status'], 'all_declared_subjects_compared')
        self.assertFalse(group['execution_authorized'])
        launcher, worker = group['subjects']
        self.assertEqual(launcher['observation_kind'], 'dyld')
        self.assertEqual(launcher['observation']['required_files'][0]['status'], 'recorded_match')
        self.assertEqual(worker['observation_kind'], 'worker_image')
        self.assertEqual(worker['observation']['subject_binding']['status'], 'recorded_match')
        self.assertEqual(worker['observation']['manifest_binding']['status'], 'recorded_match')
        self.assertEqual(worker['observation']['main_mapping']['status'], 'recorded_match')
        self.assertEqual(worker['observation']['main_text_check']['reason'], 'worker_main_text_sample_missing')
        self.assertEqual(group['main_executable_checks'], [{
            'subject_id': 'worker',
            'role': 'worker',
            'main_file': {'status': 'recorded_match', 'reason': None},
            'text': {'status': 'unverified', 'reason': 'worker_main_text_sample_missing'},
            'completion': {'status': 'unverified', 'reason': 'worker_completion_record_missing'},
            'virtual_address': {
                'status': 'not_checked',
                'reason': 'worker_main_text_sample_missing',
            },
        }])

    def test_python_host_report_binds_worker_text_and_completion_to_the_observed_process(self):
        from salmonpy.research_loader_regions import _summarize_commands
        from salmonpy.research_runtime_files import inspect_runtime_file

        address, size = 4096, 128
        header = struct.pack('<8I', 0xfeedfacf, 0, 0, 2, 1, 72, 0, 0)
        command = struct.pack('<II16sQQQQiiII', 0x19, 72, b'__TEXT',
                              address, size, 0, size, 7, 5, 0, 0)
        image = (header + command).ljust(size, b'x')
        digest = hashlib.sha256(image).hexdigest()
        subjects = {
            'python-host': {'role': 'python_host', 'host': 'node-1', 'rank': None},
            'worker': {'role': 'worker', 'host': 'node-1', 'rank': None},
        }
        ref, bindings = self.distinct_loader_runtime_fixture(subjects, executables={'worker': image})

        def executable(name):
            return str(Path(ref['loader_runtime_directories'][name]) / name)

        host_path, worker_path = executable('python-host'), executable('worker')
        host_file = inspect_runtime_file(host_path, bindings['python-host']['runtime_sha256'])
        worker_file = inspect_runtime_file(worker_path, digest)
        parent = {'pid': 20, 'parent_pid': 1, 'uid': 501, 'start_sec': 10, 'start_usec': 0}
        process = {**parent, 'pid': 21, 'parent_pid': 20, 'start_sec': 12}
        host_record = {
            'source': 'darwin_current_python_dyld', 'status': 'observed',
            'loader_subject': {'id': 'python-host', **subjects['python-host']},
            'process_identity': parent,
            'runtime_manifest_sha256': bindings['python-host']['runtime_manifest_sha256'],
            'main_executable': {'status': 'observed', 'path': host_path},
            'before': [host_path], 'after': [host_path],
            'mapped_file_checks': [{
                'image_name': host_path, 'status': 'same_backing_file',
                'kernel_region': {'status': 'file_backing_reported', 'path': host_path,
                                  'identity': host_file['observed_file_identity']},
                'text_bytes_check': {'status': 'match', 'byte_count': 8,
                                     'disk_sha256': 'a' * 64, 'memory_sha256': 'a' * 64},
            }],
        }
        identity = worker_file['observed_file_identity']
        worker_record = {
            'source': 'darwin_owned_child_executable_path', 'status': 'observed',
            'expected_path': worker_path, 'observed_path': worker_path, 'file_check': worker_file,
            'loader_subject': {'id': 'worker', **subjects['worker']},
            'runtime_manifest_sha256': bindings['worker']['runtime_manifest_sha256'],
            'process_identity': process, 'parent_observer': {'status': 'observed', 'identity': parent},
            'mapped_file_check': {
                'status': 'observed_stable_file_regions', 'main_file_correspondence': 'same_backing_file',
                'files': [{'path': worker_path, 'identity': identity, 'regions': [
                    {'address': address, 'size': size, 'file_offset': 0, 'protection': 5},
                ]}],
            },
        }
        sample = {
            'source': 'darwin_current_worker_main_text', 'status': 'observed',
            'loader_subject': worker_record['loader_subject'],
            'runtime_manifest_sha256': worker_record['runtime_manifest_sha256'],
            'main_executable': {'status': 'observed', 'path': worker_path},
            'main_text_address': address,
            'mapped_file_checks': [{
                'image_name': worker_path,
                'kernel_region': {'status': 'file_backing_reported', 'path': worker_path,
                                  'identity': identity, 'protection': 5, 'header_file_offset': 0,
                                  'region_bytes_from_header': size},
                'header_bytes_check': {'memory': {
                    'status': 'read', 'sha256': hashlib.sha256(header).hexdigest(),
                    'load_commands': {
                        **_summarize_commands(command, 1),
                        'text': {'status': 'read', 'byte_count': size, 'sha256': digest},
                    },
                }},
            }],
        }
        host_ref = self.write_distinct_loader_record('python-host', host_record)
        reused_pid = {**process, 'start_usec': 1}
        for label, sample_process, completion_process, text_reason, completion_reason in (
            ('same process', process, process, None, None),
            ('old text', reused_pid, process, 'worker_main_text_sample_binding_differs', None),
            ('old completion', process, reused_pid, None, 'worker_completion_process_identity_differs'),
        ):
            with self.subTest(label=label):
                record = {
                    **worker_record, 'main_text_sample': {**sample, 'process_identity': sample_process},
                    'completion': {'process_identity': completion_process, 'returncode': 0},
                }
                worker_ref = self.write_distinct_loader_record('worker', record)
                ref['loader_observations'] = [host_ref, {**worker_ref, 'kind': 'worker_image'}]
                group = self.distinct_loader_report(ref)
                self.assertEqual(group['status'], 'all_declared_subjects_compared')
                self.assertFalse(group['execution_authorized'])
                host, worker = group['main_executable_checks']
                for row in (host, worker):
                    self.assertEqual(row['main_file']['status'], 'recorded_match')
                self.assertEqual(group['subjects'][1]['python_parent_binding']['status'], 'recorded_match')
                self.assertEqual(worker['text'], {
                    'status': 'unverified' if text_reason else 'match', 'reason': text_reason,
                })
                completion = {'status': 'unverified', 'reason': completion_reason}
                if completion_reason is None:
                    completion = {'status': 'exited_zero', 'reason': None, 'returncode': 0}
                self.assertEqual(worker['completion'], completion)

    def test_worker_main_text_rejects_sample_from_another_process(self):
        ref, record = self.mixed_loader_observations()
        record['main_text_sample'] = {
            'source': 'darwin_current_worker_main_text',
            'status': 'observed',
            'process_identity': {
                **record['process_identity'], 'pid': record['process_identity']['pid'] + 1,
            },
            'runtime_manifest_sha256': record['runtime_manifest_sha256'],
            'loader_subject': record['loader_subject'],
            'main_executable': {'status': 'observed', 'path': record['observed_path']},
        }
        ref['loader_observations'][1] = {
            **self.write_distinct_loader_record('worker', record), 'kind': 'worker_image',
        }
        with patch('salmonpy.research_worker_image._compare_header',
                   side_effect=AssertionError('read bytes from unbound sample')):
            result = self.distinct_loader_report(ref)['subjects'][1]['observation']
        self.assertEqual(result['main_mapping']['status'], 'recorded_match')
        self.assertEqual(result['main_text_check']['status'], 'unverified')
        self.assertEqual(result['main_text_check']['reason'], 'worker_main_text_sample_binding_differs')

    def test_worker_main_text_rejects_ambiguous_parent_regions(self):
        ref, record = self.mixed_loader_observations()
        path = record['observed_path']
        mapped_file = record['mapped_file_check']['files'][0]
        first = mapped_file['regions'][0]
        record['main_text_sample'] = {
            'source': 'darwin_current_worker_main_text',
            'status': 'observed',
            'process_identity': record['process_identity'],
            'runtime_manifest_sha256': record['runtime_manifest_sha256'],
            'loader_subject': record['loader_subject'],
            'main_executable': {'status': 'observed', 'path': path},
            'mapped_file_checks': [{
                'image_name': path,
                'kernel_region': {
                    'status': 'file_backing_reported', 'path': path, 'identity': mapped_file['identity'],
                    'header_file_offset': 0, 'region_bytes_from_header': first['size'],
                    'protection': 5,
                },
            }],
        }
        for protection in (5, 7):
            with self.subTest(protection=protection):
                mapped_file['regions'] = [first, {**first, 'protection': protection}]
                ref['loader_observations'][1] = {
                    **self.write_distinct_loader_record('worker', record), 'kind': 'worker_image',
                }
                with patch('salmonpy.research_worker_image._compare_header',
                           side_effect=AssertionError('read bytes from ambiguous mapping')):
                    result = self.distinct_loader_report(ref)['subjects'][1]['observation']
                self.assertEqual(result['main_mapping']['status'], 'recorded_match')
                self.assertEqual(result['main_text_check']['status'], 'unverified')
                self.assertEqual(result['main_text_check']['reason'], 'worker_main_text_parent_mapping_ambiguous')
                self.assertEqual(result['main_text_check']['covering_region_count'], 2)

        sample = record['main_text_sample']
        entry = sample['mapped_file_checks'][0]
        entry['kernel_region'].update(header_file_offset=1, region_bytes_from_header=first['size'] - 1)
        entry['header_bytes_check'] = {'memory': {'status': 'read', 'sha256': 'a' * 64}}
        mapped_file['regions'] = [
            {**first, 'address': 4096}, {**first, 'address': 8192, 'protection': 7},
        ]
        sample['main_text_address'] = 4097

        def checked_text():
            ref['loader_observations'][1] = {
                **self.write_distinct_loader_record('worker', record), 'kind': 'worker_image',
            }
            return self.distinct_loader_report(ref)['subjects'][1]['observation']['main_text_check']

        disk_text = {'status': 'match', 'load_commands_check': {'text_check': {'status': 'match'}}}
        with patch('salmonpy.research_worker_image._compare_header', return_value=disk_text) as read:
            matched = checked_text()
        read.assert_called_once()
        self.assertEqual(matched['status'], 'match')
        self.assertEqual(matched['virtual_address_check'], {
            'status': 'match', 'reason': None, 'sample_address': 4097, 'parent_region_address': 4096,
        })

        sample['main_text_address'] = 4098
        with patch('salmonpy.research_worker_image._compare_header',
                   side_effect=AssertionError('read bytes after address mismatch')):
            wrong = checked_text()
        self.assertEqual(wrong['reason'], 'worker_main_text_virtual_address_differs')
        self.assertEqual(wrong['virtual_address_check']['status'], 'mismatch')

        del sample['main_text_address']
        mapped_file['regions'] = [first]
        with patch('salmonpy.research_worker_image._compare_header', return_value=disk_text):
            old = checked_text()
        self.assertEqual(old['status'], 'match')
        self.assertEqual(old['virtual_address_check']['status'], 'unverified')

    def test_worker_image_group_diagnoses_wrong_role_and_legacy_subject_missing(self):
        ref, record = self.mixed_loader_observations()
        ref['loader_observations'][0]['kind'] = 'worker_image'
        del record['loader_subject']
        ref['loader_observations'][1] = {
            **self.write_distinct_loader_record('worker', record), 'kind': 'worker_image',
        }
        group = self.distinct_loader_report(ref)
        launcher, worker = group['subjects']
        self.assertEqual(group['status'], 'incomplete')
        self.assertEqual(launcher['reason'], 'worker_image_observation_requires_worker_role')
        self.assertEqual(worker['reason'], 'worker_loader_subject_missing')
        self.assertEqual(worker['observation']['main_mapping']['status'], 'recorded_match')
        self.assertEqual(group['main_executable_checks'][0]['main_file'], {
            'status': 'not_checked', 'reason': 'worker_loader_subject_missing',
        })

    def test_mixed_group_refuses_worker_record_with_different_claimed_subject(self):
        ref, record = self.mixed_loader_observations()
        record['loader_subject']['host'] = 'other.invalid'
        ref['loader_observations'][1] = {
            **self.write_distinct_loader_record('worker', record), 'kind': 'worker_image',
        }
        group = self.distinct_loader_report(ref)
        launcher, worker = group['subjects']
        self.assertEqual(launcher['status'], 'compared_saved_observation')
        self.assertEqual(worker['reason'], 'worker_loader_subject_differs')
        self.assertEqual(worker['observation']['main_mapping']['status'], 'not_checked')

    def test_distinct_loader_manifests_compare_each_own_executable(self):
        ref, _ = self.distinct_loader_observations()
        group = self.distinct_loader_report(ref)
        self.assertEqual(group['status'], 'all_declared_subjects_compared')
        self.assertEqual(group['manifest_scope'], 'per_subject')
        self.assertFalse(group['execution_authorized'])
        for row in group['subjects']:
            name = row['subject_id']
            self.assertEqual(row['observation']['manifest_binding']['status'], 'recorded_match')
            required = row['observation']['required_files']
            self.assertEqual([Path(item['path']).name for item in required], [name])
            self.assertEqual([item['status'] for item in required], ['recorded_match'])

    def test_swapped_runtime_directories_do_not_read_observations(self):
        from salmonpy import research_loader_probe

        ref, _ = self.distinct_loader_observations()
        launcher, worker = (ref['loader_runtime_directories'][name] for name in ('launcher', 'worker'))
        ref['loader_runtime_directories'] = {'launcher': worker, 'worker': launcher}
        with patch.object(research_loader_probe, 'summarize_saved_text_observation') as compare:
            group = self.distinct_loader_report(ref)
        compare.assert_not_called()
        self.assertEqual(group['status'], 'incomplete')
        self.assertEqual({row['reason'] for row in group['subjects']}, {'runtime_manifest_sha256_mismatch'})

    def test_distinct_runtime_rejects_swapped_subject_and_observation_digest_claim(self):
        ref, records = self.distinct_loader_observations()
        records['launcher']['runtime_manifest_sha256'] = records['worker']['runtime_manifest_sha256']
        ref['loader_observations'] = [
            self.write_distinct_loader_record('launcher', records['launcher']),
            self.write_distinct_loader_record('worker', records['launcher']),
        ]
        group = self.distinct_loader_report(ref)
        self.assertEqual(group['status'], 'incomplete')
        self.assertEqual([row['reason'] for row in group['subjects']], [
            'saved_observation_manifest_digest_differs', 'loader_subject_differs',
        ])
        self.assertTrue(all(not row['observation']['required_files'] for row in group['subjects']))

    def test_distinct_loader_preserves_legacy_diagnostics_and_missing_directory(self):
        ref, records = self.distinct_loader_observations()
        del records['worker']['runtime_manifest_sha256']
        del ref['loader_runtime_directories']['launcher']
        ref['loader_observations'][1] = self.write_distinct_loader_record('worker', records['worker'])
        group = self.distinct_loader_report(ref)
        launcher, worker = group['subjects']
        self.assertEqual(group['status'], 'incomplete')
        self.assertEqual(launcher['reason'], 'runtime_directory_missing')
        self.assertEqual(worker['reason'], 'saved_observation_manifest_digest_missing')
        self.assertEqual(worker['status'], 'unverified')
        self.assertEqual(worker['observation']['required_text_status_counts']['files'], {'recorded_match': 1})
        ref.pop('loader_observations')
        ref.pop('loader_runtime_directories')
        group = self.distinct_loader_report(ref)
        self.assertEqual(group['manifest_scope'], 'per_subject')
        self.assertEqual({row['reason'] for row in group['subjects']}, {'runtime_directory_missing'})

    def test_missing_rank_and_unexpected_reference_are_reported(self):
        ref = self.loader_group_fixture()
        ref['loader_observations'][1].update(subject_id='unexpected', path='/path/must-not-read')
        check = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_loader_group_check']
        self.assertEqual(check['unexpected_subjects'], ['unexpected'])
        self.assertEqual(check['status'], 'incomplete')
        self.assertEqual(check['subjects'][1]['reason'], 'saved_observation_reference_missing')

    def test_same_process_claim_cannot_cover_two_ranks(self):
        ref = self.loader_group_fixture()
        rank, duplicate = ref['loader_observations']
        identity = json.loads(Path(rank['path']).read_bytes())['child_identity']
        path = Path(duplicate['path'])
        data = json.loads(path.read_bytes())
        data['child_identity'] = identity
        raw = json.dumps(data).encode('utf-8')
        path.write_bytes(raw)
        duplicate['sha256'] = hashlib.sha256(raw).hexdigest()
        check = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_loader_group_check']
        self.assertEqual(check['status'], 'incomplete')
        self.assertEqual([row['reason'] for row in check['subjects']], ['claimed_process_reused'] * 2)

    def test_wrong_rank_reference_is_not_counted(self):
        ref = self.loader_group_fixture()
        rank_0, rank_1 = ref['loader_observations']
        rank_1.update(path=rank_0['path'], sha256=rank_0['sha256'])
        check = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_loader_group_check']
        self.assertEqual(check['subjects'][1]['reason'], 'loader_subject_differs')
        self.assertEqual(check['status'], 'incomplete')

    def test_duplicate_manifest_mpi_rank_is_refused(self):
        ref, _ = self.runtime_inventory_reference(required_subjects={
            'rank-a': {'role': 'mpi_rank', 'host': 'node-1', 'rank': 0},
            'rank-b': {'role': 'mpi_rank', 'host': 'node-2', 'rank': 0},
        })
        self.assertEqual(self.report(save_journals=[ref])['save_diagnostics'][0]
                         ['runtime_inventory_check']['status'], 'refused')


    def test_manifest_declared_ranks_are_missing_without_observations(self):
        ref = self.loader_group_fixture()
        ref.pop('loader_observations')
        check = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_loader_group_check']
        self.assertEqual(check['status'], 'incomplete')
        self.assertEqual([row['status'] for row in check['subjects']], ['missing', 'missing'])


    def test_current_mpi_observations_keep_world_size_and_reject_disagreement(self):
        subjects = {f'mpi-rank-{rank}': {'role': 'mpi_rank', 'host': 'node.local', 'rank': rank}
                    for rank in range(2)}
        ref, directory = self.runtime_inventory_reference(required_subjects=subjects)
        records = []
        for name, subject in subjects.items():
            path = (self.root / (name + '.json')).resolve()
            data = {
                'source': 'darwin_current_mpi_rank_dyld', 'status': 'observed', 'mpi_world_size': 2,
                'loader_subject': {'id': name, **subject},
                'process_identity': {'pid': 101 + subject['rank'], 'parent_pid': 100,
                                     'uid': 501, 'start_sec': 12, 'start_usec': 0},
                'before': ['/python'], 'after': [str(directory / 'solver')],
            }
            raw = json.dumps(data).encode('utf-8')
            path.write_bytes(raw)
            records.append({'subject_id': name, 'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()})
        ref['loader_observations'] = records
        check = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_loader_group_check']
        self.assertEqual(check['status'], 'all_declared_subjects_compared')
        self.assertEqual(check['subjects'][1]['observation']['claimed_mpi_world_size'], 2)
        data['mpi_world_size'] = 3
        raw = json.dumps(data).encode('utf-8')
        path.write_bytes(raw)
        records[1]['sha256'] = hashlib.sha256(raw).hexdigest()
        check = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_loader_group_check']
        self.assertEqual(check['status'], 'incomplete')
        self.assertEqual([row['reason'] for row in check['subjects']], ['claimed_mpi_world_sizes_differ'] * 2)


    def test_report_collects_only_final_loader_observations_from_attempt_directory(self):
        from salmonpy.research_loader_probe import save_loader_observation
        ref = self.loader_group_fixture()
        saved = ref.pop('loader_observations')
        directory = (self.root / 'attempt-observations').resolve()
        directory.mkdir()
        ref['loader_observation_directory'] = str(directory)
        first = json.loads(Path(saved[0]['path']).read_bytes())
        published = save_loader_observation(directory, first)
        pending = directory / 'rank-1'
        pending.mkdir()
        (pending / '.observation.pending').write_bytes(b'partial')
        with patch('subprocess.Popen', side_effect=AssertionError('launch')):
            result = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_loader_group_check']
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual(result['collection']['references'], [published])
        self.assertEqual(result['collection']['subjects'][1]['status'], 'pending')
        self.assertFalse(result['execution_authorized'])

    def test_report_collection_requires_matching_inventory_and_has_read_budget(self):
        from salmonpy import research_loader_probe
        ref = self.loader_group_fixture()
        ref.pop('loader_observations')
        ref['loader_observation_directory'] = str(self.root.resolve())
        with patch.object(research_loader_probe, 'inspect_saved_loader_observations') as collect:
            inventory = {'status': 'not_checked'}
            result, cost = self.reports._collect_loader_group_references(str(self.root), inventory, 16)
            self.assertEqual((result['reason'], cost), ('runtime_inventory_unavailable', 0))
            inventory = {'status': 'match', 'required_loader_subjects': {'a': {}, 'b': {}}}
            result, cost = self.reports._collect_loader_group_references(str(self.root), inventory, 1)
            self.assertEqual((result['reason'], cost), ('report_loader_reference_limit', 0))
            (Path(ref['runtime_directory']) / 'runtime.json').write_text('{}', encoding='utf-8')
            group = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_loader_group_check']
            self.assertEqual(group['collection']['reason'], 'runtime_inventory_unavailable')
        collect.assert_not_called()

    def test_report_rejects_ambiguous_loader_observation_sources(self):
        ref = self.loader_group_fixture()
        ref['loader_observation_directory'] = str(self.root.resolve())
        with self.assertRaisesRegex(ValueError, 'exclusive collection'):
            self.report(save_journals=[ref])


    def saved_worker_image_reference(self):
        from salmonpy.research_runtime_files import inspect_runtime_file
        ref, path = self.runtime_reference()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        file_check = inspect_runtime_file(str(path), digest)
        observation = {
            'source': 'darwin_owned_child_executable_path',
            'status': 'observed',
            'observed_path': str(path),
            'expected_path': str(path),
            'process_identity': {'pid': 11, 'parent_pid': 3, 'uid': 501, 'start_sec': 12, 'start_usec': 0},
            'file_check': file_check,
            'mapped_file_check': {
                'status': 'observed_stable_file_regions',
                'main_file_correspondence': 'same_backing_file',
                'files': [{
                    'path': str(path), 'identity': file_check['observed_file_identity'],
                    'regions': [{'size': 16, 'file_offset': 0, 'protection': 5}],
                }],
            },
        }
        return ref, path, observation

    def write_saved_worker_record(self, ref, observation):
        path = (self.root / 'worker-image.json').resolve()
        raw = json.dumps(observation).encode('utf-8')
        path.write_bytes(raw)
        ref['worker_image_observation'] = {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}
        return path

    def test_saved_worker_mapping_matches_fixed_runtime_file(self):
        ref, _, observation = self.saved_worker_image_reference()
        self.write_saved_worker_record(ref, observation)
        with patch('subprocess.Popen', side_effect=AssertionError('launch')):
            result = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_worker_image_check']
        self.assertEqual(result['status'], 'compared_saved_observation')
        self.assertEqual(result['main_mapping']['status'], 'recorded_match')
        self.assertFalse(result['observation_authenticated'])
        self.assertFalse(result['execution_authorized'])

    def test_saved_worker_mapping_mismatch_cannot_be_reported_as_match(self):
        ref, _, observation = self.saved_worker_image_reference()
        mapped = observation['mapped_file_check']
        mapped['files'][0]['identity'] = {'device': 1, 'inode': 2}
        self.write_saved_worker_record(ref, observation)
        result = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_worker_image_check']
        self.assertEqual(result['main_mapping']['reason'], 'inconsistent_worker_mapping_record')
        mapped['main_file_correspondence'] = 'different_backing_file'
        self.write_saved_worker_record(ref, observation)
        result = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_worker_image_check']
        self.assertEqual(result['main_mapping']['status'], 'recorded_mismatch')

    def test_saved_worker_does_not_certify_identical_bytes_at_replaced_inode(self):
        ref, path, observation = self.saved_worker_image_reference()
        self.write_saved_worker_record(ref, observation)
        replacement = path.with_name('replacement')
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
        result = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_worker_image_check']
        self.assertEqual(result['reason'], 'worker_disk_file_identity_differs')

    def test_worker_record_digest_change_and_current_file_drift(self):
        ref, path, observation = self.saved_worker_image_reference()
        record = self.write_saved_worker_record(ref, observation)
        record.write_text('{}', encoding='utf-8')
        result = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_worker_image_check']
        self.assertEqual(result['reason'], 'worker_observation_sha256_mismatch')
        path.write_bytes(b'replaced runtime')
        from salmonpy import research_sealing
        original = research_sealing._read
        def reject_worker_read(fd, name):
            if name == record.name:
                self.fail('read worker evidence before runtime file was verified')
            return original(fd, name)
        with patch.object(research_sealing, '_read', side_effect=reject_worker_read):
            result = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_worker_image_check']
        self.assertEqual(result['reason'], 'fixed_runtime_file_unavailable')


    def worker_dependency_fixture(self, *, declare_cache=False):
        from salmonpy.research_runtime_files import inspect_runtime_file
        required_cache = None
        if declare_cache:
            required_cache = {
                'cache_uuid': '11111111-1111-1111-1111-111111111111',
                'images': {'/usr/lib/cache.dylib': {
                    'member_uuid': '22222222-2222-2222-2222-222222222222', 'header_file_offset': 16}},
            }
        ref, directory = self.runtime_inventory_reference(
            required_loads=['dependency'], required_cache=required_cache)
        solver, dependency = directory / 'solver', directory / 'dependency'
        disk = inspect_runtime_file(str(solver), hashlib.sha256(solver.read_bytes()).hexdigest())
        dependency_disk = inspect_runtime_file(
            str(dependency), hashlib.sha256(dependency.read_bytes()).hexdigest())
        named = [
            {'path': str(path), 'identity': identity,
             'regions': [{'size': 4, 'file_offset': 0, 'protection': 5}]}
            for path, identity in (
                (solver, disk['observed_file_identity']),
                (dependency, dependency_disk['observed_file_identity']),
                ('/usr/lib/other', {'device': 9, 'inode': 10}),
            )
        ]
        ref['runtime_file'] = str(solver)
        observation = {
            'source': 'darwin_owned_child_executable_path', 'status': 'observed',
            'expected_path': str(solver), 'observed_path': str(solver), 'file_check': disk,
            'process_identity': {'pid': 11, 'parent_pid': 3, 'uid': 501, 'start_sec': 12, 'start_usec': 0},
            'mapped_file_check': {'status': 'observed_stable_file_regions',
                                  'main_file_correspondence': 'same_backing_file', 'files': named},
        }
        return ref, dependency, observation

    def test_worker_report_compares_declared_dependencies_only(self):
        ref, _, observation = self.worker_dependency_fixture(declare_cache=True)
        self.write_saved_worker_record(ref, observation)
        result = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_worker_image_check']
        deps = result['declared_dependency_mappings']
        self.assertEqual(result['manifest_binding']['status'], 'unverified')
        self.assertEqual(result['manifest_binding']['reason'], 'saved_observation_manifest_digest_missing')
        self.assertEqual(deps['required_files'][0]['status'], 'recorded_match')
        self.assertEqual(deps['observed_paths_outside_inventory'], ['/usr/lib/other'])
        self.assertIn('does_not_identify', deps['shared_cache_reason'])
        self.assertFalse(deps['complete_dynamic_image_inventory'])
        self.assertFalse(result['execution_authorized'])

    def test_saved_worker_manifest_mismatch_blocks_dependency_comparison(self):
        ref, _, observation = self.worker_dependency_fixture()
        manifest = Path(ref['runtime_directory']) / 'runtime.json'
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        observation['runtime_manifest_sha256'] = digest
        self.write_saved_worker_record(ref, observation)
        matched = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_worker_image_check']
        self.assertEqual(matched['manifest_binding']['status'], 'recorded_match')
        self.assertEqual(matched['declared_dependency_mappings']['required_files'][0]['status'], 'recorded_match')
        for value, reason in (
            ('0' * 64, 'saved_observation_manifest_digest_differs'),
            (None, 'saved_observation_manifest_digest_invalid'),
        ):
            with self.subTest(reason=reason):
                observation['runtime_manifest_sha256'] = value
                self.write_saved_worker_record(ref, observation)
                result = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_worker_image_check']
                self.assertEqual(result['main_mapping']['status'], 'recorded_match')
                self.assertEqual(result['declared_dependency_mappings']['reason'], reason)
                self.assertEqual(result['declared_dependency_mappings']['required_files'], [])

    def test_worker_report_distinguishes_unobserved_and_different_deps(self):
        ref, _, observation = self.worker_dependency_fixture()
        files = observation['mapped_file_check']['files']
        files[1]['identity'] = {'device': 9, 'inode': 10}
        self.write_saved_worker_record(ref, observation)
        item = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_worker_image_check']
        self.assertEqual(item['declared_dependency_mappings']['required_files'][0]['status'],
                         'recorded_mismatch')
        files.pop(1)
        self.write_saved_worker_record(ref, observation)
        item = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_worker_image_check']
        self.assertEqual(item['declared_dependency_mappings']['required_files'][0]['status'], 'not_observed')

    def test_worker_report_requires_current_dependency_disk_hash(self):
        ref, dependency, observation = self.worker_dependency_fixture()
        self.write_saved_worker_record(ref, observation)
        dependency.write_bytes(b'changed')
        item = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_worker_image_check']
        deps = item['declared_dependency_mappings']
        self.assertEqual(deps['required_files'][0]['reason'], 'current_manifest_file_not_matched')
        self.assertEqual(deps['required_files'][0]['current_manifest_file_status'], 'mismatch')

    def test_worker_report_does_not_apply_inventory_for_another_main_path(self):
        ref, _, observation = self.worker_dependency_fixture()
        original = Path(ref['runtime_file'])
        alternate = original.with_name('alternate')
        alternate.write_bytes(original.read_bytes())
        from salmonpy.research_runtime_files import inspect_runtime_file
        observation['file_check'] = inspect_runtime_file(str(alternate), observation['file_check']['expected_sha256'])
        observation.update(expected_path=str(alternate), observed_path=str(alternate))
        ref['runtime_file'] = str(alternate)
        self.write_saved_worker_record(ref, observation)
        item = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_worker_image_check']
        self.assertEqual(item['declared_dependency_mappings']['reason'], 'inventory_executable_path_differs')


    def test_fixed_inventory_reports_posix_findings_without_permission(self):
        ref, directory = self.runtime_inventory_reference(required_loads=['dependency'])
        item = self.report(save_journals=[ref])['save_diagnostics'][0]
        self.assertEqual(item['runtime_inventory_check']['status'], 'match')
        placement = item['runtime_placement_check']
        targets = {row['path']: row for row in placement['targets']}
        self.assertEqual(set(targets), {str(directory / name) for name in ('runtime.json', 'solver', 'dependency')})
        self.assertTrue(all('same_effective_owner' in {finding['reason'] for finding in row['findings']}
                            for row in targets.values()))
        component_paths = [row['path'] for row in placement['path_components']]
        self.assertEqual(len(component_paths), len(set(component_paths)))
        self.assertFalse(placement['protected_runtime_verified'])
        self.assertIn('delete_rename_or_replace_permissions', placement['not_checked'])
        components = {row['path']: row for row in placement['path_components']}
        self.assertEqual(components[str(directory / 'solver')]['effective_access']['requested'], 'write')
        self.assertEqual(components[str(directory)]['effective_access']['requested'], 'write_and_search')
        self.assertIn(components[str(directory / 'solver')]['acl']['status'],
                      ('present', 'absent', 'unavailable'))

    def test_placement_does_not_read_unmatched_inventory(self):
        from salmonpy import research_boundary
        ref, directory = self.runtime_inventory_reference(required_loads=['dependency'])
        (directory / 'runtime.json').write_text('{}', encoding='utf-8')
        with patch.object(research_boundary, '_inspect_posix_path',
                          side_effect=AssertionError('unmatched placement read')):
            placement = self.report(save_journals=[ref])['save_diagnostics'][0]['runtime_placement_check']
        self.assertEqual(placement['reason'], 'fixed_runtime_inventory_unavailable')
        self.assertEqual(placement['targets'], [])

    def test_placement_retains_symlink_for_unreadable_inventory_member(self):
        ref, directory = self.runtime_inventory_reference(required_loads=['dependency'])
        dependency = directory / 'dependency'
        dependency.unlink()
        dependency.symlink_to(directory / 'solver')
        item = self.report(save_journals=[ref])['save_diagnostics'][0]
        self.assertEqual(item['runtime_inventory_check']['status'], 'incomplete')
        placement = item['runtime_placement_check']
        row = next(target for target in placement['targets'] if target['path'] == str(dependency))
        self.assertEqual(row['current_disk_status'], 'unreadable')
        self.assertEqual([finding['reason'] for finding in row['findings']
                          if finding['path'] == str(dependency)], ['symlink_requires_separate_boundary'])
        component = next(row for row in placement['path_components'] if row['path'] == str(dependency))
        self.assertEqual(component['acl'], {'status': 'unavailable', 'reason': 'symlink_refused'})
        self.assertEqual(component['effective_access']['reason'], 'symlink_refused')
        self.assertFalse(placement['execution_authorized'])


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(ExistingEvidenceReportTests(name)
                              for name in ExistingEvidenceReportTests.__dict__
                              if name.startswith('test_'))
