"""Common host guardrails are not an authentication or sandbox boundary."""
import importlib.util
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


class ResearchHostTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('salmonpy.research_host'),
                             'research host guard is missing')
        from salmonpy import research_host
        self.api = research_host

    def event(self, command, tool='Bash'):
        return {'hook_event_name': 'PreToolUse', 'tool_name': tool,
                'tool_input': {'command': command}}

    def test_direct_python_and_simple_shell_wrappers_are_denied(self):
        commands = [
            'python -m salmonpy.research accept project',
            '/opt/python/bin/python3.14 -u -m salmonpy.research accept project',
            'env TAG=test python3 -m salmonpy.research accept project',
            'bash -lc "python -m salmonpy.research accept project"',
            'echo preparation && python -m salmonpy.research accept project',
        ]
        for host in ('codex', 'claude'):
            for command in commands:
                with self.subTest(host=host,command=command):
                    report = self.api.check_tool_request(host, self.event(command))
                    self.assertEqual(report['decision'], 'deny')
                    self.assertFalse(report['complete_enforcement'])

    def test_substitutions_and_compound_commands_are_denied(self):
        call = 'python3 -m salmonpy.research accept project'
        commands = [
            f'x=$({call})', f'echo $({call})', f'echo "$({call})"', f'x=\x60{call}\x60',
            f'x=$(echo $({call}))', f'diff <({call}) other', f'({call})', f'{{ {call}; }}',
            f'if true; then {call}; fi', f'while true; do {call}; done', f'! {call}',
            f'x=$(true && {call})',
        ]
        for host in ('codex', 'claude'):
            for command in commands:
                with self.subTest(host=host, command=command):
                    report = self.api.check_tool_request(host, self.event(command))
                    self.assertEqual(report['decision'], 'deny')
                    self.assertEqual(report['scope'], 'recognized_accept_call')

    def test_parentheses_inside_substitutions_are_not_parser_failures(self):
        commands = [
            "s=$(date +%s || python3 -c 'import time; print(time.time())')",
            "(cd /tmp && python3 -c 'print(len([1]))')",
            "echo '$(python3 -m salmonpy.research accept project)'",
            'echo $((1+(2*3)))',
            'arr=(1 2 3); echo ${arr[1]}',
            'f() { echo hi; }; f',
            'case $x in a) echo 1;; *) echo 2;; esac',
        ]
        for command in commands:
            with self.subTest(command=command):
                self.assertIsNone(self.api.check_tool_request('claude', self.event(command))['decision'])
        for command in ('echo $(echo unclosed', 'echo \x60unclosed'):
            with self.subTest(command=command):
                self.assertEqual(self.api.check_tool_request('claude', self.event(command))['decision'], 'deny')

    def test_direct_python_api_and_main_alias_are_denied(self):
        snippets = [
            'from salmonpy import research as r; r._manual_accept("project")',
            'from salmonpy.research import _manual_accept as f; f("project")',
            'from salmonpy.research import main as f; f(["accept", "project"])',
        ]
        import shlex
        for interpreter in (sys.executable, 'python.exe'):
            for snippet in snippets:
                command = shlex.join([interpreter, '-c', snippet])
                with self.subTest(interpreter=interpreter, snippet=snippet):
                    self.assertEqual(self.api.check_tool_request('codex', self.event(command))['decision'], 'deny')

    def test_reading_docs_or_status_is_not_blocked(self):
        for command in ('rg "salmonpy.research accept" README.md',
                        'python -m salmonpy.research status project',
                        'python -c \'print("salmonpy.research accept")\''):
            result = self.api.check_tool_request('claude', self.event(command))
            self.assertIsNone(result['decision'])

    def test_unknown_interpreter_and_non_shell_tool_are_uninspected(self):
        for event in (self.event('./custom-launcher request.json'),
                      self.event('python -m salmonpy.research accept p',tool='mcp__custom')):
            report = self.api.check_tool_request('codex', event)
            self.assertIsNone(report['decision'])
            self.assertEqual(report['scope'], 'uninspected')
            self.assertFalse(report['complete_enforcement'])

    def test_bad_shell_or_missing_command_is_denied(self):
        for event in (self.event('python "'), self.event(None),
                      {'hook_event_name':'PreToolUse','tool_name':'Bash','tool_input':{}}):
            self.assertEqual(self.api.check_tool_request('codex', event)['decision'],'deny')

    def test_configuration_is_generated_only(self):
        result = self.api.hook_configuration('claude',python=sys.executable)
        hooks = result['hooks']['PreToolUse']
        self.assertEqual(hooks[0]['matcher'],'Bash')
        self.assertIn('salmonpy.research_host',hooks[0]['hooks'][0]['command'])
        self.assertNotIn('UserPromptSubmit',result['hooks'])

    def test_cli_denies_with_host_shape_and_never_runs_command(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        marker = Path(temporary.name) / 'never-created'
        event = self.event('python -m salmonpy.research accept '+str(marker))
        for host in ('codex','claude'):
            out = StringIO()
            with patch('sys.stdin',StringIO(json.dumps(event))),patch('sys.stdout',out):
                code=self.api.main(['--host',host])
            self.assertEqual(code,0)
            decision=json.loads(out.getvalue())['hookSpecificOutput']
            self.assertEqual(decision['hookEventName'],'PreToolUse')
            self.assertEqual(decision['permissionDecision'],'deny')
        self.assertFalse(marker.exists())

    def test_cli_safe_command_is_silent_not_an_allow_decision(self):
        out=StringIO()
        with patch('sys.stdin',StringIO(json.dumps(self.event('python -m salmonpy.research status p')))),patch('sys.stdout',out):
            code=self.api.main(['--host','codex'])
        self.assertEqual(code,0)
        self.assertEqual(out.getvalue(),'')


if __name__=='__main__':
    unittest.main()
