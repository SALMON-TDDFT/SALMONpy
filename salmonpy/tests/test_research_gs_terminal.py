"""Operator declarations are saved-GS-bound claims, never execution permission."""
from io import StringIO
import json
import shlex
import sys
import unittest
from unittest.mock import patch

from test_research_gs import GSCompletionTests as _GSCompletionTests


class Output(StringIO):
    def isatty(self):
        return True


class Input(StringIO):
    def __init__(self, project, api, answer=None, before_reply=None):
        super().__init__()
        self.project = project
        self.api = api
        self.answer = answer
        self.before_reply = before_reply

    def isatty(self):
        return True

    def readline(self, *args):
        shown = self.api.status(self.project).get('gs_manual_presentations', {}).get('gs-request')
        if self.before_reply is not None:
            self.before_reply()
        if self.answer is not None:
            return self.answer
        if shown is None:
            return 'DECLARE GS missing\n'
        return 'DECLARE GS ' + shown['completion_id'] + ' ' + shown['packet_sha256'] + '\n'


class GSTerminalTests(_GSCompletionTests):
    def setUp(self):
        super().setUp()
        from salmonpy import research_gs_review
        self.review = research_gs_review
        self.assertTrue(hasattr(self.review, 'declaration_status'), 'GS terminal declarations are missing')
        self.completed = self.finish()
        self.args = [str(self.project), '--proposal', self.binding['proposal_id'],
                     '--sha256', self.binding['proposal_sha256'], '--request', 'gs-request']
        self.kwargs = dict(self.binding, request_id='gs-request')

    def declare(self, answer=None, before_reply=None, output=None):
        incoming = Input(self.project, self.api, answer, before_reply)
        outgoing = Output() if output is None else output
        error = StringIO()
        with patch('sys.stdin', incoming), patch('sys.stdout', outgoing), patch('sys.stderr', error):
            code = self.api.main(['gs-declare', *self.args])
        return code, outgoing.getvalue(), error.getvalue()

    def test_terminal_declaration_is_separate_and_never_adopts(self):
        code, output, error = self.declare()
        self.assertEqual(code, 0, error)
        self.assertIn('not proof of human identity', output)
        self.assertIn(self.completed['id'], output)
        status = self.review.declaration_status(self.project, **self.kwargs)
        self.assertTrue(status['current_manual_declaration'])
        self.assertFalse(status['human_identity_verified'])
        self.assertFalse(status['human_adopted'])
        self.assertFalse(status['response_authorized'])
        self.assertEqual(self.api.status(self.project)['state'], 'gs_adoption_pending')
        self.assertFalse(self.api.status(self.project).get('confirmations'))
        with self.assertRaises(ValueError):
            self.gs.require_adopted_gs(self.project, **self.kwargs)

    def test_noninteractive_declare_is_rejected_without_state_change(self):
        before = self.api.status(self.project)
        with patch('sys.stdin', StringIO('yes')), patch('sys.stdout', StringIO()), patch('sys.stderr', StringIO()):
            self.assertEqual(self.api.main(['gs-declare', *self.args]), 2)
        self.assertEqual(self.api.status(self.project), before)

    def test_wrong_phrase_and_eof_do_not_declare(self):
        for answer in ('進めて\n', ''):
            with self.subTest(answer=answer):
                code, _, _ = self.declare(answer=answer)
                self.assertEqual(code, 2)
                self.assertFalse(self.api.status(self.project).get('gs_manual_declarations'))

    def test_new_save_while_reading_cannot_be_declared(self):
        code, _, _ = self.declare(before_reply=lambda: self.finish(converged=False))
        self.assertEqual(code, 2)
        self.assertFalse(self.api.status(self.project).get('gs_manual_declarations'))

    def test_changed_residuals_while_reading_cannot_be_declared(self):
        code, _, _ = self.declare(before_reply=lambda: self.trace.write_bytes(b'changed residuals'))
        self.assertEqual(code, 2)
        self.assertFalse(self.api.status(self.project).get('gs_manual_declarations'))

    def test_second_terminal_invalidates_first_pending_display(self):
        inner = []
        code, _, _ = self.declare(before_reply=lambda: inner.append(self.declare()[0]))
        self.assertEqual(inner, [0])
        self.assertEqual(code, 2)
        self.assertEqual(len(self.api.status(self.project)['gs_manual_declarations']), 1)

    def test_flush_failure_records_no_presentation_or_declaration(self):
        class BrokenOutput(Output):
            def flush(self):
                raise OSError('terminal output failure')
        code, _, _ = self.declare(output=BrokenOutput())
        self.assertEqual(code, 2)
        state = self.api.status(self.project)
        self.assertFalse(state.get('gs_manual_presentations'))
        self.assertFalse(state.get('gs_manual_declarations'))

    def test_new_completion_invalidates_old_declaration(self):
        self.assertEqual(self.declare()[0], 0)
        self.finish(converged=False)
        self.assertFalse(self.review.declaration_status(self.project, **self.kwargs)['current_manual_declaration'])

    def test_review_cli_prints_packet_without_declaration(self):
        out = StringIO()
        with patch('sys.stdout', out):
            code = self.api.main(['gs-review', *self.args])
        self.assertEqual(code, 0)
        packet = json.loads(out.getvalue())
        self.assertEqual(packet['completion']['id'], self.completed['id'])
        self.assertFalse(self.api.status(self.project).get('gs_manual_declarations'))

    def test_failed_save_cannot_start_terminal_review(self):
        self.finish(save_error='checkpoint failed')
        self.assertEqual(self.declare()[0], 2)
        self.assertFalse(self.api.status(self.project).get('gs_manual_presentations'))

    def test_saved_gs_claim_does_not_enable_execute(self):
        self.assertEqual(self.declare()[0], 0)
        with patch('sys.stderr', StringIO()):
            self.assertEqual(self.api.main(['execute', str(self.project)]), 2)

    def test_common_AI_shell_and_python_declaration_calls_are_denied(self):
        from salmonpy.research_host import check_tool_request
        commands = [
            'python -m salmonpy.research gs-declare project',
            'env TAG=test python -m salmonpy.research gs-declare project',
            'bash -lc "python -m salmonpy.research gs-declare project"',
        ]
        for snippet in (
            'from salmonpy import research_gs_review as r; r._manual_declare("p")',
            'from salmonpy.research_gs_review import _manual_declare as f; f("p")',
            'from salmonpy.research import main as f; f(["gs-declare", "p"])',
        ):
            commands.append(shlex.join([sys.executable, '-c', snippet]))
        for host in ('codex', 'claude'):
            for command in commands:
                with self.subTest(host=host, command=command):
                    result = check_tool_request(host, {'hook_event_name': 'PreToolUse',
                        'tool_name': 'Bash', 'tool_input': {'command': command}})
                    self.assertEqual(result['decision'], 'deny')
                    self.assertFalse(result['human_approval_verified'])

    def test_new_proposal_while_reading_cannot_be_declared(self):
        code, _, _ = self.declare(before_reply=lambda: self.stage())
        self.assertEqual(code, 2)
        self.assertFalse(self.api.status(self.project).get('gs_manual_declarations'))

    def test_guard_preserves_general_accept_when_both_modules_are_imported(self):
        from salmonpy.research_host import check_tool_request
        command = shlex.join([sys.executable, '-c',
            'import salmonpy.research, salmonpy.research_gs_review; salmonpy.research._manual_accept("p")'])
        result = check_tool_request('codex', {'hook_event_name': 'PreToolUse',
            'tool_name': 'exec_command', 'tool_input': {'cmd': command}})
        self.assertEqual(result['decision'], 'deny')


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(GSTerminalTests(name) for name in GSTerminalTests.__dict__
                              if name.startswith('test_'))
