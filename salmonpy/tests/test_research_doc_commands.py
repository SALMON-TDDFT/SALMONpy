"""Documented research commands exist in the CLIs; stop rules have one source.

Synthetic text checks only: no command is executed apart from argparse --help.
"""
import contextlib
import io
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'salmonpy'
SKILL = ROOT / 'skills' / 'salmonpy-optics-research'
MODULES = ('research', 'skill', 'research_host')
COMMAND = re.compile(r'python3? -m salmonpy\.(' + '|'.join(MODULES) + r')(?![\w.])([^`\n]*(?:\n[ \t]+[^`\n]*)*)')
INLINE = re.compile(r'`(python3? -m salmonpy\.(?:' + '|'.join(MODULES) + r')(?![\w.])[^`]*)`')
FENCE = re.compile(r'^```[a-z]*\n(.*?)^```', re.S | re.M)
OPTION = re.compile(r'(?<![\w-])(--[a-z][a-z0-9-]*)')


def documents():
    names = [
        SKILL / 'SKILL.md',
        *sorted((SKILL / 'references').glob('*.md')),
        *sorted((SKILL / 'assets' / 'research-preparation').glob('*/*.md')),
        *(PACKAGE / name for name in (
            'RESEARCH_WORKFLOWS.md', 'RESEARCH_WORKFLOWS.en.md',
            'RESEARCH_HARNESS.md', 'RESEARCH_HARNESS.en.md',
            'AI_USAGE.md', 'README.md', 'README.en.md', 'AGENTS.md',
        )),
    ]
    return [path for path in names if path.is_file()]


def documented_commands(text):
    """Return (module, words) for commands in code fences and inline code."""
    found = []
    for block in FENCE.findall(text):
        for line in block.splitlines():
            line = line.split('#', 1)[0] if line.lstrip().startswith('python') else ''
            match = COMMAND.search(line)
            if match:
                found.append((match.group(1), match.group(2)))
    for span in INLINE.findall(text):
        match = COMMAND.search(' '.join(span.split()))
        if match:
            found.append((match.group(1), match.group(2)))
    return found


def help_text(module, arguments):
    import importlib
    main = importlib.import_module('salmonpy.' + module).main
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
        try:
            main([*arguments, '--help'])
        except SystemExit:
            pass
    return output.getvalue()


def subcommands(module):
    text = help_text(module, [])
    match = re.search(r'\{([a-z0-9,-]+)\}', text)
    return set(match.group(1).split(',')) if match else set()


@unittest.skipUnless((SKILL / 'SKILL.md').is_file(), 'source checkout with the canonical Skill required')
class DocumentedCommandTests(unittest.TestCase):
    def test_documented_subcommands_and_options_exist(self):
        cache = {}
        checked = 0
        problems = []
        for path in documents():
            text = path.read_text(encoding='utf-8')
            for module, rest in documented_commands(text):
                words = rest.split()
                names = subcommands(module)
                arguments = []
                if names:
                    if not words or words[0].startswith(('-', '[', '{', '.', '<')) or words[0] in ('DIR',):
                        continue  # Prose naming the module, not one command.
                    if words[0] not in names:
                        problems.append(f'{path.name}: salmonpy.{module} has no subcommand {words[0]!r}')
                        continue
                    arguments = [words[0]]
                key = (module, *arguments)
                if key not in cache:
                    cache[key] = set(OPTION.findall(help_text(module, arguments)))
                for option in OPTION.findall(rest):
                    if option not in cache[key]:
                        problems.append(f'{path.name}: salmonpy.{module} {" ".join(arguments)} has no {option}')
                checked += 1
        self.assertGreater(checked, 40)
        self.assertEqual(problems, [])

    def test_shared_audit_and_launch_routes(self):
        from unittest.mock import patch
        import json, os, shlex, sys, tempfile
        from salmonpy import local_mpi
        skill = (SKILL / 'SKILL.md').read_text(encoding='utf-8')
        routes = (SKILL / 'references/research-workflows.md').read_text(encoding='utf-8')
        self.assertIn('references/research-workflows.md#launch-routes', skill)
        self.assertIn('## Launch routes', routes)
        self.assertIn('reservation_created=true', skill)
        commands = []
        for filename in ('RESEARCH_WORKFLOWS.md', 'RESEARCH_WORKFLOWS.en.md'):
            text = (PACKAGE / filename).read_text(encoding='utf-8')
            common = text.split('## 1.', 1)[0]
            for term in ('`reject`', '`warn`', '`allow`', '`not_checked`'):
                self.assertIn(term, common)
                self.assertIn(term, skill)
            for term in ('launch-mixed', 'ingest-scheduler', 'reconcile_attempt', 'RUNNING'):
                self.assertIn(term, common)
                self.assertIn(term, routes)
            command, = re.findall(r'`(python -m salmonpy[.]local_mpi [^`]+)`', text)
            commands.append(shlex.split(command))
        self.assertEqual(*commands)
        argv = commands[0][2:]
        self.assertIn('--check-only', argv)
        host = dict(physical_cores=2, quota_cores=None, affinity_cores=None)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(argv[-1], 'calculation.py')
            job = Path(tmp) / 'calculation.py'
            job.write_text('from mpi4py import MPI\nraise AssertionError', encoding='utf-8')
            argv[-1] = str(job)
            with patch.object(sys, 'argv', argv), patch.dict(os.environ, {}, clear=True), \
                    patch.object(local_mpi, 'machine', return_value=host), \
                    patch.object(local_mpi, 'inside_mpi', return_value=False), \
                    patch('shutil.which', return_value=sys.executable), \
                    patch('salmonpy.preparation._mpi_location', return_value='mock') as probe, \
                    patch('subprocess.Popen', side_effect=AssertionError('unexpected launch')), \
                    contextlib.redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(local_mpi.main(), 0)
                probe.assert_called_once()
                self.assertEqual(json.loads(stderr.getvalue())['decision'], 'allow')

    def test_extractor_reports_unknown_commands_and_options(self):
        text = ('Run `python -m salmonpy.research approve DIR` and\n'
                '```sh\npython -m salmonpy.research propose DIR --plan P --input I\n```\n')
        found = documented_commands(text)
        self.assertEqual([module for module, _ in found], ['research', 'research'])
        self.assertNotIn('approve', subcommands('research'))
        options = set(OPTION.findall(help_text('research', ['propose'])))
        self.assertIn('--inputs', options)
        self.assertNotIn('--input', options)

    def test_wrapped_inline_commands_are_joined(self):
        text = 'record with `python -m salmonpy.research\n   gs-record {directory} --result X`.'
        self.assertEqual(documented_commands(text)[0][1].split()[:3], ['gs-record', '{directory}', '--result'])


@unittest.skipUnless((SKILL / 'SKILL.md').is_file(), 'source checkout with the canonical Skill required')
class CanonicalStopTests(unittest.TestCase):
    def test_skill_defines_mandatory_stops_once(self):
        text = (SKILL / 'SKILL.md').read_text(encoding='utf-8')
        self.assertEqual(len(re.findall(r'^## Mandatory stops$', text, re.M)), 1)
        self.assertEqual(len(re.findall(r'^## Research stages go through the harness$', text, re.M)), 1)
        self.assertIn('Only this section defines the mandatory stops.', text)

    def test_mandatory_stops_forbid_acting_for_the_human(self):
        text = (SKILL / 'SKILL.md').read_text(encoding='utf-8')
        section = text.split('\n## Mandatory stops\n', 1)[1].split('\n## ', 1)[0]
        rule = section.split('- Never act for the human.', 1)
        self.assertEqual(len(rule), 2, 'the act-for-human rule belongs to Mandatory stops')
        rule = rule[1].split('\n- ', 1)[0]
        for phrase in ('`accept`', '`gs-declare`', 'cannot run it even on request',
                       'nothing\n  was confirmed, recorded or started', 'own\n  terminal',
                       'do not offer that exception'):
            self.assertIn(phrase, rule)
        # The cited exception heading must exist under that exact name.
        cited = re.search(r'"(If the human declines the harness)"', rule).group(1)
        self.assertEqual(len(re.findall(r'^### ' + re.escape(cited) + '$', text, re.M)), 1)

    def test_confirmation_paths_and_audit_order(self):
        text = (SKILL / 'SKILL.md').read_text(encoding='utf-8')
        core, rest = text.split('<!-- salmonpy-skill-core-end:', 1)
        normal, exception = rest.split('### If the human declines the harness', 1)
        exception = exception.split('### Checkpoint choices', 1)[0]
        self.assertIn('Neither reply satisfies a harness gate', core)
        self.assertIn('Never run gs-declare.', core)
        self.assertIn('A chat reply alone does not confirm a harness stage', normal)
        self.assertIn('independent host receipt', normal)
        self.assertNotIn('Use chat confirmation only if', exception)
        steps = ('research propose DIR', 'research inspect DIR', 'research display DIR',
                 'research record-chat DIR', 'current_chat_confirmation', 'plan-attempt --confirmed')
        positions = [normal.index(step) for step in steps]
        self.assertEqual(positions, sorted(positions))
        for phrase in ('Refusal alone grants no launch permission', 'label and stage',
                       'identify the saved result', 'terminal-only API'):
            self.assertIn(phrase, exception)

    def test_checkpoint_choices_and_user_guidance(self):
        text = (SKILL / 'SKILL.md').read_text(encoding='utf-8')
        choices = text.split('### Checkpoint choices', 1)[1].split('## Establish', 1)[0]
        for phrase in ('no save by default', '--confirm-checkpoint',
                       '--confirm-timed-checkpoint', 'save + margin < limit',
                       'trigger + save + margin < job limit'):
            self.assertIn(phrase, choices)
        guide = (PACKAGE / 'AI_USAGE.md').read_text(encoding='utf-8')
        user = guide.split('## 実装・配布を変更する場合だけ読む', 1)[0]
        for phrase in ('Checkpoint choices', 'HSE06・PBE0・遮蔽PBE0',
                       '磁性体のSCF設定', '導入確認を希望した場合のみ'):
            self.assertIn(phrase, user)

    def test_other_guides_point_to_the_skill_sections(self):
        for path in (
            SKILL / 'references' / 'research-workflows.md',
            SKILL / 'references' / 'validation.md',
            PACKAGE / 'RESEARCH_WORKFLOWS.md',
            PACKAGE / 'RESEARCH_WORKFLOWS.en.md',
            PACKAGE / 'RESEARCH_HARNESS.md',
            PACKAGE / 'RESEARCH_HARNESS.en.md',
            PACKAGE / 'AI_USAGE.md',
            *sorted((SKILL / 'assets' / 'research-preparation').glob('*/README.md')),
        ):
            with self.subTest(path=path.name):
                text = path.read_text(encoding='utf-8')
                self.assertIn('Mandatory stops', text)
                self.assertNotRegex(text, r'^#+ Mandatory stops', 'only the Skill defines the stops')


if __name__ == '__main__':
    unittest.main()
