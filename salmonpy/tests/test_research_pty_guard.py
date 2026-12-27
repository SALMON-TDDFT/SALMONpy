"""PTY wrappers and AI tool shells cannot record a manual declaration easily."""
from io import StringIO
import os
import unittest
from unittest.mock import patch

from test_research_confirmation import TerminalInput, TerminalOutput
from test_research_gs_terminal import GSTerminalTests, Input, Output
from test_research import ResearchTests


def decide(command, host='claude'):
    from salmonpy.research_host import check_tool_request
    tool = 'Bash' if host == 'claude' else 'exec_command'
    key = 'command' if host == 'claude' else 'cmd'
    return check_tool_request(host, {
        'hook_event_name': 'PreToolUse',
        'tool_name': tool,
        'tool_input': {key: command},
    })['decision']


class WrapperGuardTests(unittest.TestCase):
    def test_pty_and_string_wrappers_are_denied(self):
        commands = (
            'script -q /dev/null python -m salmonpy.research accept p',
            'script -q -c "python -m salmonpy.research accept p" /dev/null',
            'script --command="python3 -m salmonpy.research gs-declare p --proposal a --sha256 b --request r" log',
            "expect -c 'spawn python3 -m salmonpy.research accept p; interact'",
            'unbuffer -p python -m salmonpy.research accept p',
            "tmux new-session -d 'python -m salmonpy.research accept p'",
            "tmux send-keys -t s 'python -m salmonpy.research accept p' Enter",
            'screen -dm python -m salmonpy.research accept p',
            "socat - EXEC:'python -m salmonpy.research accept p',pty,setsid",
            'python3 -c "import pty; pty.spawn([\'python\', \'-m\', \'salmonpy.research\', \'accept\', \'p\'])"',
            'python3 -c "import pexpect; pexpect.spawn(\'python -m salmonpy.research accept p\')"',
            'python3 -c "import subprocess; subprocess.run(\'python -m salmonpy.research accept p\', shell=True)"',
            'python3 -c "import os; os.system(\'python -c \\"from salmonpy import research; research._manual_accept(1)\\"\')"',
            'nohup timeout 30 nice -n 5 python -m salmonpy.research accept p',
            'env -i script -q /dev/null python -m salmonpy.research accept p',
            'sudo -u other python -m salmonpy.research accept p',
            'echo p | xargs -I{} python -m salmonpy.research accept {}',
            'bash -c "script -q /dev/null python -m salmonpy.research accept p"',
        )
        for command in commands:
            for host in ('claude', 'codex'):
                with self.subTest(command=command, host=host):
                    self.assertEqual(decide(command, host), 'deny')

    def test_ordinary_commands_are_not_denied(self):
        commands = (
            'script -q /dev/null python -m salmonpy.research status p',
            'timeout 60 python -m salmonpy.research status accept-dir',
            'nohup python -m salmonpy.research display p',
            'tmux new -d "python -m salmonpy.research gs-record p --proposal a --sha256 b --request r"',
            "expect -c 'spawn ssh host; interact'",
            'git log --grep accept',
            'python3 -c "import subprocess; subprocess.run([\'ls\', \'-l\'])"',
            'python3 -c "import os; print(os.getcwd())"',
            'grep -n accept salmonpy/RESEARCH_HARNESS.md',
        )
        for command in commands:
            with self.subTest(command=command):
                self.assertIsNone(decide(command))


class AgentShellAcceptTests(ResearchTests):
    def test_accept_refuses_agent_shell_markers_without_state_change(self):
        from salmonpy import research
        self.ready()
        self.api.display(self.project)
        saved = (self.project / 'research.json').read_bytes()
        for name in research._AGENT_MARKERS:
            with self.subTest(marker=name), patch.dict(os.environ, {name: '1'}):
                # Suggested actions depend on the host, compare within the same host.
                before = self.api.status(self.project)
                error = StringIO()
                incoming = TerminalInput(self.project, self.api)
                with patch('sys.stdin', incoming), patch('sys.stdout', TerminalOutput()), patch('sys.stderr', error):
                    self.assertEqual(self.api.main(['accept', str(self.project)]), 2)
                self.assertIn('AI tool shell', error.getvalue())
                self.assertIn(name, error.getvalue())
                self.assertEqual(self.api.status(self.project), before)
                self.assertEqual((self.project / 'research.json').read_bytes(), saved)

    def test_human_terminal_without_markers_still_records(self):
        self.ready()
        self.api.display(self.project)
        incoming = TerminalInput(self.project, self.api)
        with patch('sys.stdin', incoming), patch('sys.stdout', TerminalOutput()), patch('sys.stderr', StringIO()):
            self.assertEqual(self.api.main(['accept', str(self.project)]), 0)
        self.assertTrue(self.api.status(self.project)['current_manual_confirmation'])


class AgentShellDeclareTests(GSTerminalTests):
    def test_gs_declare_refuses_agent_shell_without_state_change(self):
        before = self.api.status(self.project)
        error = StringIO()
        with patch.dict(os.environ, {'CLAUDECODE': '1'}), \
                patch('sys.stdin', Input(self.project, self.api)), patch('sys.stdout', Output()), \
                patch('sys.stderr', error):
            self.assertEqual(self.api.main(['gs-declare', *self.args]), 2)
        self.assertIn('AI tool shell', error.getvalue())
        self.assertEqual(self.api.status(self.project), before)


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(WrapperGuardTests))
    suite.addTests(AgentShellAcceptTests(name) for name in AgentShellAcceptTests.__dict__
                   if name.startswith('test_'))
    suite.addTest(AgentShellDeclareTests('test_gs_declare_refuses_agent_shell_without_state_change'))
    return suite
