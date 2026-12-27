"""A plan's runtime declaration is checked; a missing executable blocks launch planning."""
import json
import os
import unittest
from unittest.mock import patch

from salmonpy.errors import InputError
from test_research import ResearchFixture, proposal


@unittest.skipUnless(os.name == 'posix', 'Research writes currently require POSIX locking')
class RuntimeDeclarationTests(ResearchFixture):
    def setUp(self):
        super().setUp()
        self.executable = self.root / 'salmon'
        self.executable.write_bytes(b'synthetic executable bytes; never run')

    def plan(self, runtime):
        draft = proposal()
        draft['runtime'] = runtime
        return draft

    def proposals(self):
        record = json.loads((self.project / 'research.json').read_text(encoding='utf-8'))
        return set(record['proposals'])

    def test_malformed_runtime_declarations_are_refused_before_recording(self):
        before = self.proposals()
        missing = self.root / 'not-built' / 'salmon'
        for runtime in (
            'unknown',
            {'status': 'unavailable'},
            {'status': 'unavailable', 'reason': ''},
            {'status': 'missing', 'reason': 'not built'},
            {'status': 'unavailable', 'reason': 'not built', 'note': 'extra'},
            {'executable': ''},
            {'executable': str(missing)},
            {'executable': str(self.executable)},
            {'executable': str(self.executable), 'sha256': '0' * 64},
        ):
            with self.subTest(runtime=runtime):
                with self.assertRaisesRegex(InputError, 'runtime'):
                    self.api.propose(self.project, self.plan(runtime), inputs=self.source)
                self.assertEqual(self.proposals(), before)

    def test_unavailable_runtime_blocks_reservation_and_asks_the_human(self):
        from salmonpy import research_attempts
        runtime = {'status': 'unavailable', 'reason': 'SALMON is not built yet; the human decides later'}
        with patch('subprocess.run') as run, patch('subprocess.Popen') as start:
            staged = self.api.propose(self.project, self.plan(runtime), inputs=self.source)
            self.api.inspect(self.project)
            shown = self.api.display(self.project)
            self.assertIn('runtime_unavailable', shown['launch_blockers'])
            self.assertEqual(shown['plan']['runtime'], runtime)
            summary = self.api.status(self.project)['summary']
            self.assertIn('runtime_unavailable', summary['launch_blockers'])
            self.assertEqual([(item['actor'], item['action']) for item in summary['next_actions']],
                             [('human', 'provide_runtime')])
            path = self.project / 'research.json'
            before = path.read_bytes()
            with self.assertRaisesRegex(InputError, 'runtime_unavailable'):
                research_attempts.reserve_planned_attempt(
                    self.project, proposal_id=staged['id'], proposal_sha256=staged['sha256'],
                    request_id='first', case_id=staged['plan']['cases'][0], kind='initial')
            self.assertEqual(path.read_bytes(), before)
        run.assert_not_called()
        start.assert_not_called()

    def test_pinned_executable_is_checked_again_before_display(self):
        runtime = {'executable': str(self.executable)}
        staged = self.api.propose(self.project, self.plan(runtime), inputs=self.source,
                                  pins=[self.executable])
        self.assertEqual(staged['pins'][0]['path'], str(self.executable.resolve()))
        self.api.inspect(self.project)
        shown = self.api.display(self.project)
        self.assertNotIn('runtime_unavailable', shown['launch_blockers'])
        summary = self.api.status(self.project)['summary']
        expected = 'confirm_in_chat' if self.api._conversation_digest() else 'accept'
        self.assertEqual(summary['next_actions'][0]['action'], expected)
        self.executable.write_bytes(b'replaced after the proposal')
        with self.assertRaisesRegex(InputError, 'pinned file changed or missing'):
            self.api.display(self.project)
        self.executable.unlink()
        with self.assertRaisesRegex(InputError, 'pinned file changed or missing'):
            self.api.display(self.project)

    def test_plans_without_runtime_keep_their_blockers(self):
        self.ready()
        self.assertEqual(self.api.display(self.project)['launch_blockers'], [])


if __name__ == '__main__':
    unittest.main()
