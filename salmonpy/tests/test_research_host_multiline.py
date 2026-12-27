"""Here-document bodies are data or Python stdin, never shell token streams."""
import shlex
import unittest
from unittest.mock import patch

from test_research_host import ResearchHostTests as _HostTests


class MultilineHostTests(_HostTests):
    def check(self, command, denied=False):
        for host in ("codex", "claude"):
            with self.subTest(host=host, command=command):
                value = self.api.check_tool_request(host, self.event(command))
                self.assertEqual(value["decision"], "deny" if denied else None)
                if denied:
                    self.assertEqual(value["scope"], "recognized_accept_call")
                self.assertFalse(value["complete_enforcement"])

    def test_quoted_file_body_with_unbalanced_shell_quotes_is_data(self):
        self.check("cat > out.py <<'PY'\nvalue = \"operator's result\"\n# unmatched shell quote: '\nPY\n")

    def test_python_stdin_with_valid_multiline_code_is_not_rejected(self):
        self.check("python3 - <<'PY'\nvalue = {\"label\": \"operator's result\"}\nprint(value)\nPY\n")

    def test_manual_calls_inside_python_stdin_are_denied(self):
        for source in (
            "from salmonpy import research_gs_review as r\nr._manual_declare(\"p\")",
            "from salmonpy.research import main as run\nrun([\"gs-declare\", \"p\"])",
            "from salmonpy.research import _manual_accept as f\nf(\"p\")",
        ):
            self.check("python3 - <<'PY'\n"+source+"\nPY\n", denied=True)

    def test_file_body_can_document_a_manual_call_without_executing_it(self):
        self.check("cat > instructions.txt <<'TEXT'\npython -m salmonpy.research gs-declare p\nTEXT\n")

    def test_forbidden_command_after_file_body_is_still_inspected(self):
        self.check("cat <<'TEXT'\noperator's note\nTEXT\npython -m salmonpy.research gs-declare p\n", denied=True)

    def test_direct_forbidden_header_with_heredoc_is_denied(self):
        self.check("python -m salmonpy.research gs-declare p <<'DATA'\noperator's data\nDATA\n", denied=True)

    def test_tab_stripping_heredoc(self):
        self.check("python3 - <<-'PY'\n\tprint(\"operator's data\")\n\tPY\n")
        self.check("python3 - <<-'PY'\n\tfrom salmonpy.research import main\n\tmain([\"gs-declare\", \"p\"])\n\tPY\n", denied=True)

    def test_multiple_documents_and_commands(self):
        self.check("cat <<A <<'B'\nfirst ' text\nA\nsecond \" text\nB\npython -m salmonpy.research status p\n")
        self.check("cat <<A; python3 - <<'PY'\nfirst ' text\nA\nfrom salmonpy.research import main\nmain([\"gs-declare\",\"p\"])\nPY\n", denied=True)

    def test_only_last_stdin_document_is_python_code(self):
        self.check("python3 - <<'A' <<'B'\nfrom salmonpy.research import main\nmain([\"gs-declare\",\"p\"])\nA\nprint(\"last stdin only\")\nB\n")

    def test_wrapped_shell_heredoc_is_checked(self):
        source = "python3 - <<'PY'\nfrom salmonpy.research import main\nmain([\"gs-declare\",\"p\"])\nPY\n"
        self.check(shlex.join(["bash", "-lc", source]), denied=True)

    def test_literal_heredoc_operator_is_not_a_redirect(self):
        self.check("printf '%s\\n' \"<<\" EOF\n")

    def test_unquoted_shell_substitution_is_checked_but_quoted_is_data(self):
        source = "$(python -m salmonpy.research gs-declare p)"
        self.check("cat <<EOF\n"+source+"\nEOF\n", denied=True)
        self.check("cat <<'EOF'\n"+source+"\nEOF\n")

    def test_continued_header_and_normal_multiline_calls(self):
        self.check("python -m salmonpy.research \\\ngs-declare p\n", denied=True)
        self.check("cat > out <<'END'\noperator's note\nEND\nprintf done\n")

    def test_unclosed_document_is_rejected(self):
        value = self.api.check_tool_request("codex", self.event("cat <<'END'\nmissing terminator\n"))
        self.assertEqual(value["decision"], "deny")

    def test_inspection_never_executes_supplied_code(self):
        with patch("subprocess.run") as run, patch("subprocess.Popen") as start:
            self.check("python3 - <<'PY'\nprint(\"read only inspection\")\nPY\n")
        run.assert_not_called()
        start.assert_not_called()

    def test_arithmetic_shift_is_not_a_heredoc(self):
        self.check("echo $((1 << 2))\nprintf done\n")
        self.check("(( value = 1 << 2 ))\nprintf done\n")

    def test_comments_with_quotes_are_not_python_or_shell_strings(self):
        self.check("# operator's note\npython -m salmonpy.research status p\n")
        self.check("# operator's note\npython -m salmonpy.research gs-declare p\n", denied=True)

    def test_multiline_arithmetic_is_not_a_document(self):
        self.check("((\n value = 1 << 2\n))\nprintf done\n")

    def test_python_reading_document_through_cat_pipe_is_checked(self):
        source = "from salmonpy.research import main\nmain([\"gs-declare\",\"p\"])\n"
        self.check("cat <<'PY' | python3 -\n"+source+"PY\n", denied=True)
        self.check("cat <<'PY' | python3 -\nprint(\"operator's result\")\nPY\n")
        self.check("cat <<'TEXT' | wc -l\n"+source+"TEXT\n")


    def test_backslash_apostrophe_quoting_keeps_multiline_python_together(self):
        source = 'print("operator\'s result")\nprint("done")'
        command = "python3 -c '" + source.replace("'", "'\\''") + "'"
        self.assertEqual(shlex.split(command)[2], source)
        self.check(command)

    def test_backslash_apostrophe_quoting_still_rejects_manual_calls(self):
        source = (
            'label = "operator\'s result"\n'
            'from salmonpy.research import main\n'
            'main(["gs-declare", "p"])'
        )
        command = "python3 -c '" + source.replace("'", "'\\''") + "'"
        self.assertEqual(shlex.split(command)[2], source)
        self.check(command, denied=True)

    def test_adjacent_quote_segments_preserve_control_characters_as_data(self):
        for value in ("operator's << END", "operator's # comment", "operator's ; | (("):
            source = "value = " + repr(value) + "\nprint(value)"
            command = "python3 -c '" + source.replace("'", "'\\''") + "'"
            self.check(command)

    def test_backslash_quoted_delimiter_and_following_manual_call(self):
        self.check("cat <<E\\ND\noperator's text\nEND\n")
        self.check(
            "cat <<E\\ND\noperator's text\nEND\n"
            "python -m salmonpy.research gs-declare p\n",
            denied=True,
        )


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(MultilineHostTests(name) for name in MultilineHostTests.__dict__
                              if name.startswith("test_"))
