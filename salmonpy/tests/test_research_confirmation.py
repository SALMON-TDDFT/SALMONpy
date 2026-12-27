"""Manual declarations bind displayed proposals; never certify human identity."""
from io import StringIO
import json
import os
import shutil
import unittest
from unittest.mock import patch

from test_research import ResearchTests


class TerminalOutput(StringIO):
    def isatty(self):
        return True


class TerminalInput(StringIO):
    def __init__(self, project, api, *, before_reply=None, answer=None):
        super().__init__()
        self.project = project
        self.api = api
        self.before_reply = before_reply
        self.answer = answer

    def isatty(self):
        return True

    def readline(self, *args):
        state = self.api.status(self.project)
        shown = state.get('presentation')
        if self.before_reply is not None:
            self.before_reply()
        if self.answer is not None:
            return self.answer
        if shown is None:
            return 'CONFIRM missing-presentation\n'
        return 'CONFIRM ' + shown['proposal_id'] + ' ' + shown['packet_sha256'] + '\n'


@unittest.skipUnless(os.name == 'posix', 'Research writes currently require POSIX locking')
class ConfirmationTests(ResearchTests):
    # Inherit fixture helpers but load only the confirmation cases below.
    def run_accept(self, *, before_reply=None, answer=None, stdout=None):
        output = TerminalOutput() if stdout is None else stdout
        incoming = TerminalInput(self.project, self.api, before_reply=before_reply, answer=answer)
        error = StringIO()
        with patch('sys.stdin', incoming), patch('sys.stdout', output), patch('sys.stderr', error):
            result = self.api.main(['accept', str(self.project)])
        return result, output.getvalue(), error.getvalue()

    def test_invalid_launch_argv_is_rejected_before_snapshot(self):
        from test_research import proposal
        from salmonpy.errors import InputError

        before = (self.project / 'research.json').read_bytes()
        invalid = [None, [], {}, {'unknown': {'initial': ['run']}},
                   {'reference': {}}, {'reference': ['run']},
                   {'reference': {'other': ['run']}}]
        invalid.extend({'reference': {'initial': argv}} for argv in (
            [], [' '], [False], 'run', ['run', None], ['run', 1],
            ['run', 'bad\nline'], ['run', '\x1b[2J'], ['run', '\x00']))
        for commands in invalid:
            with self.subTest(commands=commands), self.assertRaisesRegex(InputError, 'launch_argv'):
                self.stage(dict(proposal(), launch_argv=commands))
        self.assertEqual((self.project / 'research.json').read_bytes(), before)
        self.assertFalse(list((self.project / 'proposals').glob('*')))

    def test_summary_uses_status_command_and_distinguishes_launcher_argument(self):
        import shlex
        from test_research import proposal
        from salmonpy import research_attempts

        exe = self.root.resolve() / 'mock solver'
        exe.write_bytes(b'not executable')
        path = str(exe)
        direct = [path, "a'b", '', '$(echo nothing)', 'x' * 150]
        mpi = ['/opt/bin/mpiexec', '-n', '2', path, 'input']
        plan = dict(proposal(), cases=['reference', 'second'], runtime={'executable': path},
                    launch_argv={'reference': {'initial': direct, 'resume': mpi,
                                               'retry': ['mpirun', path + '.other']},
                                 'second': {'initial': ['other', path]}})
        staged = self.api.propose(self.project, plan, inputs=self.source, pins=[exe])
        self.api.inspect(self.project)
        self.api.display(self.project)
        result, output, error = self.run_accept()
        self.assertEqual(result, 0, error)
        summary = output.split('承認対象の要約\n')[1].split('\nCONFIRM ')[0]
        self.assertIn('reference / initial  [固定実行ファイルに一致]', summary)
        self.assertIn('reference / resume  [固定パスが引数に一致]', summary)
        self.assertIn('reference / retry  [照合なし]', summary)
        self.assertIn('second / initial  [照合なし]', summary)
        for kinds in plan['launch_argv'].values():
            for argv in kinds.values():
                self.assertIn('      ' + shlex.join(argv), summary.splitlines())
        with patch.dict(os.environ, CLAUDECODE='1'):
            research_attempts.reserve_planned_attempt(
                self.project, proposal_id=staged['id'], proposal_sha256=staged['sha256'],
                request_id='review', case_id='reference', kind='initial', require_confirmation=True)
            action = self.api.status(self.project)['summary']['next_actions'][0]
        self.assertEqual(action['actor'], 'human', action)
        self.assertEqual(action['command'], shlex.join(direct))
        self.assertIn('      ' + action['command'], summary.splitlines())

    def test_unpinned_launch_is_explicitly_unverified(self):
        from test_research import proposal
        self.stage(dict(proposal(), launch_argv={'reference': {'initial': ['mpiexec', 'solver']}}))
        self.api.inspect(self.project)
        result, output, error = self.run_accept(answer='')
        self.assertEqual(result, 2, error)
        self.assertIn('reference / initial  [照合なし]', output)
        self.assertNotIn('固定実行ファイルに一致', output)

    def test_changed_pinned_launch_file_prevents_confirmation(self):
        from test_research import proposal
        exe = self.root.resolve() / 'worker'
        exe.write_bytes(b'original')
        plan = dict(proposal(), runtime={'executable': str(exe)},
                    launch_argv={'reference': {'initial': [str(exe)]}})
        self.api.propose(self.project, plan, inputs=self.source, pins=[exe])
        self.api.inspect(self.project)
        self.api.display(self.project)
        exe.write_bytes(b'modified')
        result, output, error = self.run_accept(answer='')
        self.assertEqual(result, 2)
        self.assertIn('pinned file changed', error)
        self.assertNotIn('CONFIRM ', output)

    def test_english_summary_does_not_infer_path_from_basename(self):
        from test_research import proposal
        self.project = self.root / 'english'
        self.api.prepare(self.project, task_id='research_gs_workflow', purpose='Synthetic', lang='en')
        exe = self.root.resolve() / 'worker'
        exe.write_bytes(b'original')
        plan = dict(proposal(), runtime={'executable': str(exe)},
                    launch_argv={'reference': {'initial': ['mpiexec', 'worker']}})
        self.api.propose(self.project, plan, inputs=self.source, pins=[exe])
        self.api.inspect(self.project)
        result, output, error = self.run_accept(answer='')
        self.assertEqual(result, 2, error)
        self.assertIn('reference / initial  [Not verified]', output)

    def test_manual_confirmation_binds_full_display_but_cannot_execute(self):
        staged = self.ready()
        self.assertTrue(hasattr(self.api, '_manual_accept'), 'manual confirmation is missing')
        result, output, error = self.run_accept()
        self.assertEqual(result, 0, error)
        self.assertIn('計算開始前の提案確認', output)
        self.assertIn('起動を妨げる項目と未検査事項', output)
        self.assertIn('比較案と判断材料', output)
        self.assertIn('Ctrl+C', output)
        self.assertIn('Save results and stop', output)
        state = self.api.status(self.project)
        record = state['confirmations'][-1]
        self.assertEqual(record['proposal_id'], staged['id'])
        self.assertEqual(record['proposal_sha256'], staged['sha256'])
        self.assertIn('CONFIRM ' + staged['id'] + ' ' + record['packet_sha256'] + '\n', output)
        self.assertEqual(record['presentation_id'], state['presentation']['id'])
        self.assertEqual(record['source'], 'manual_operator_declaration')
        self.assertFalse(record['human_identity_verified'])
        self.assertFalse(record['execution_authorized'])
        self.assertFalse(state['human_approved'])
        with patch('sys.stderr', StringIO()):
            self.assertEqual(self.api.main(['execute', str(self.project)]), 2)

    def test_review_shows_extra_plan_fields_and_escapes_terminal_controls(self):
        from test_research import proposal
        plan = proposal()
        plan['conditions'].update(grid=[16, 16, 16], k_points=[8, 8, 8])
        plan['site_notes'] = 'line one\nline two\x1b[2J'
        plan['runtime'] = {'status': 'unavailable', 'reason': 'Executable pending'}
        self.stage(plan)
        self.api.inspect(self.project)
        result, output, error = self.run_accept(answer='')
        self.assertEqual(result, 2, error)
        self.assertIn('runtime_unavailable', output)
        self.assertIn('grid  16 × 16 × 16', output)
        self.assertIn('k_points  8 × 8 × 8', output)
        self.assertIn('物理量の収束、GSの互換性、メモリ容量', output)
        self.assertIn('適用範囲  Only the stated geometry.', output)
        self.assertIn('横軸  time', output)
        self.assertIn('site_notes  line one\\nline two\\x1b[2J', output)
        self.assertNotIn('\x1b', output)
        self.assertFalse(self.api.status(self.project).get('confirmations'))

    def test_confirmation_line_follows_summary_even_with_many_pins(self):
        from test_research import proposal

        plan = proposal()
        plan['conditions']['stage_purpose'] = 'GaPの差周波出力を比較する'
        plan['cases'] = [f'case-{index}' for index in range(8)]
        plan['runtime'] = {'status': 'unavailable', 'reason': 'Executable pending'}
        pins = []
        for index in range(12):
            path = self.root / f'pinned-asset-{index}.dat'
            path.write_text(str(index), encoding='utf-8')
            pins.append(path)
        self.api.propose(self.project, plan, inputs=self.source, pins=pins)
        self.api.inspect(self.project)
        result, output, error = self.run_accept(answer='')
        self.assertEqual(result, 2, error)

        details, summary = output.split('承認対象の要約\n', 1)
        for path in pins:
            self.assertIn(path.name, details)
            self.assertNotIn(path.name, summary)
        self.assertIn('確認する場合は、末尾の CONFIRM 行', details)
        self.assertIn('GaPの差周波出力を比較する', summary)
        self.assertIn('8件 (case-0, case-1, case-2, …)', summary)
        self.assertIn('起動を妨げる項目  1件 (runtime_unavailable)', summary)
        self.assertIn('残り試行枠  初回 8', summary)
        self.assertRegex(summary.splitlines()[-1], r'^CONFIRM [0-9a-f]{32} [0-9a-f]{64}$')

    def test_english_review_uses_readable_labels_and_compact_meshes(self):
        from test_research import proposal
        self.project = self.root / 'english-review'
        self.api.prepare(self.project, task_id='research_gs_workflow',
                         purpose='Review a proposal before calculation.', lang='en')
        plan = proposal()
        plan['conditions'].update(grid=[16, 16, 16], k_points=[8, 8, 8])
        self.stage(plan)
        self.api.inspect(self.project)
        result, output, error = self.run_accept(answer='')
        self.assertEqual(result, 2, error)
        self.assertIn('Real-space grid  16 × 16 × 16', output)
        self.assertIn('k-point mesh  8 × 8 × 8', output)
        self.assertIn('Items not checked', output)
        self.assertIn('Accuracy-focused option', output)
        self.assertIn('What stays fixed and what changes  Keep the material', output)
        self.assertIn('X axis  time', output)
        self.assertIn('Confirmation summary\n', output)
        self.assertIn('Launch blockers  None', output)
        self.assertFalse(self.api.status(self.project).get('confirmations'))

    def test_noninteractive_confirmation_is_rejected_without_state_change(self):
        self.ready()
        before = self.api.status(self.project)
        with patch('sys.stdin', StringIO('yes\n')), patch('sys.stdout', StringIO()), patch('sys.stderr', StringIO()):
            self.assertEqual(self.api.main(['accept', str(self.project)]), 2)
        self.assertEqual(self.api.status(self.project), before)

    def test_wrong_phrase_cannot_confirm(self):
        self.ready()
        result, output, error = self.run_accept(answer='continue\n')
        self.assertEqual(result, 2)
        self.assertIn('confirmation phrase', error)
        self.assertFalse(self.api.status(self.project).get('confirmations'))

    def test_new_revision_during_prompt_is_not_confirmed(self):
        first = self.ready()
        result, output, error = self.run_accept(before_reply=lambda: self.stage())
        self.assertEqual(result, 2)
        self.assertIn('changed', error)
        state = self.api.status(self.project)
        self.assertNotEqual(state['latest'], first['id'])
        self.assertFalse(state.get('confirmations'))

    def test_snapshot_change_during_prompt_is_rejected(self):
        staged = self.ready()
        def change():
            (self.project / staged['input_path']).write_text('{}', encoding='utf-8')
        result, output, error = self.run_accept(before_reply=change)
        self.assertEqual(result, 2)
        self.assertIn('snapshot', error)
        self.assertFalse(self.api.status(self.project).get('confirmations'))

    def test_failed_output_does_not_record_presentation(self):
        self.ready()
        class BrokenTerminal(TerminalOutput):
            def flush(self):
                raise OSError('synthetic display failure')
        result, output, error = self.run_accept(stdout=BrokenTerminal())
        self.assertEqual(result, 2)
        self.assertIsNone(self.api.status(self.project).get('presentation'))
        self.assertFalse(self.api.status(self.project).get('confirmations'))

    def test_confirmation_is_invalidated_by_new_proposal(self):
        self.ready()
        result, output, error = self.run_accept()
        self.assertEqual(result, 0, error)
        self.stage()
        state = self.api.status(self.project)
        self.assertFalse(state['current_manual_confirmation'])
        self.assertEqual(len(state['confirmations']), 1)

    def test_copied_confirmation_is_historical_not_current(self):
        self.ready()
        result, output, error = self.run_accept()
        self.assertEqual(result, 0, error)
        other = self.root / 'confirmed-copy'
        shutil.copytree(self.project, other)
        state = self.api.status(other)
        self.assertTrue(state['read_only'])
        self.assertFalse(state['manual_confirmation_available'])
        self.assertFalse(state['current_manual_confirmation'])
        self.assertEqual(len(state['confirmations']), 1)

    def test_second_terminal_replaces_pending_presentation(self):
        self.ready()
        second_result = []
        def other_terminal():
            second_result.append(self.run_accept()[0])
        result, output, error = self.run_accept(before_reply=other_terminal)
        self.assertEqual(second_result, [0])
        self.assertEqual(result, 2)
        self.assertIn('presentation changed', error)
        self.assertEqual(len(self.api.status(self.project)['confirmations']), 1)

    def test_redisplay_invalidates_recorded_and_pending_terminal_confirmation(self):
        self.ready()
        self.api.display(self.project)
        self.assertEqual(self.run_accept()[0], 0)
        self.assertTrue(self.api.status(self.project)['current_confirmation'])
        self.api.display(self.project)
        self.assertFalse(self.api.status(self.project)['current_confirmation'])
        result, _, _ = self.run_accept(before_reply=lambda: self.api.display(self.project))
        self.assertEqual(result, 2)
        self.assertFalse(self.api.status(self.project)['current_confirmation'])

    def test_stale_audit_cannot_be_confirmed(self):
        self.ready()
        with patch.object(self.api, '_checker_identity', return_value={'changed': True}):
            result, output, error = self.run_accept()
        self.assertEqual(result, 2)
        self.assertIn('audit', error)
        self.assertIsNone(self.api.status(self.project).get('presentation'))


def load_tests(loader, tests, pattern):
    names = [name for name in ConfirmationTests.__dict__ if name.startswith('test_')]
    return unittest.TestSuite(ConfirmationTests(name) for name in sorted(names))
