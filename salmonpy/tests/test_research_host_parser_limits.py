"""Parser failures deny; long literal inputs are inspected without execution."""
from io import StringIO
import json
import subprocess
import sys
import unittest
from unittest.mock import patch

from salmonpy import research_host


class ParserLimitTests(unittest.TestCase):
    def event(self, command):
        return {
            "hook_event_name": "PreToolUse",
            "tool_name": "Bash",
            "tool_input": {"command": command},
        }

    def test_python_parser_stack_failure_is_an_explicit_denial(self):
        command = "false && python3 -c '" + "+" * 6000 + "0'; printf marker"
        try:
            report = research_host.check_tool_request("codex", self.event(command))
        except MemoryError:
            self.fail("Python parser MemoryError escaped instead of returning deny")
        self.assertEqual(report["decision"], "deny")
        self.assertFalse(report["complete_enforcement"])

    def test_deep_json_failure_returns_a_host_denial(self):
        output = StringIO()
        with patch("sys.stdin", StringIO("[" * 2000 + "]" * 2000)):
            with patch("sys.stdout", output):
                try:
                    code = research_host.main(["--host", "claude"])
                except RecursionError:
                    self.fail("JSON recursion failure escaped the Hook protocol")
        self.assertEqual(code, 0)
        reply = json.loads(output.getvalue())["hookSpecificOutput"]
        self.assertEqual(reply["permissionDecision"], "deny")

    def test_json_decoder_resource_exceptions_return_denial(self):
        for error in (MemoryError("decoder exhausted"), RecursionError("decoder depth")):
            with self.subTest(error=type(error).__name__):
                output = StringIO()
                with patch("sys.stdin", StringIO("{}")), patch("sys.stdout", output):
                    with patch.object(research_host.json, "loads", side_effect=error):
                        try:
                            code = research_host.main(["--host", "codex"])
                        except (MemoryError, RecursionError):
                            self.fail("JSON decoder resource exception escaped")
                self.assertEqual(code, 0)
                reply = json.loads(output.getvalue())["hookSpecificOutput"]
                self.assertEqual(reply["permissionDecision"], "deny")

    def check_linear_header_work(self, command):
        with patch.object(
            research_host, "_continued_header", wraps=research_host._continued_header
        ) as normalized:
            with patch.object(
                research_host, "_raw_shell_tokens", wraps=research_host._raw_shell_tokens
            ) as tokenized:
                report = research_host.check_tool_request("codex", self.event(command))
        self.assertIsNone(report["decision"])
        inspected_characters = sum(
            len(call.args[0])
            for call in normalized.call_args_list + tokenized.call_args_list
        )
        self.assertLessEqual(inspected_characters, 4 * len(command))

    def test_quoted_multiline_header_is_not_repeatedly_rescanned(self):
        source = 'payload = """\n' + "x\n" * 100 + '"""\nprint("marker")'
        self.check_linear_header_work("python3 -c '" + source + "'")

    def test_multiline_arithmetic_header_is_not_repeatedly_rescanned(self):
        self.check_linear_header_work("((\n" + "value = value << 1\n" * 100 + "))\n")

    def test_long_input_returns_without_the_host_deadline(self):
        source = 'payload = """\n' + "x\n" * 12000 + '"""\nprint("marker")'
        request = self.event("python3 -c '" + source + "'")
        try:
            result = subprocess.run(
                [sys.executable, "-m", "salmonpy.research_host", "--host", "codex"],
                input=json.dumps(request),
                text=True,
                encoding="utf-8",
                capture_output=True,
                timeout=3,
            )
        except subprocess.TimeoutExpired:
            self.fail("12000-line literal inspection exceeded three seconds")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
