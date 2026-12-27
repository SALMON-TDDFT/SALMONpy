"""Inspect native hook payloads without upgrading role labels to approval."""
import unittest
from unittest.mock import patch

from salmonpy import research_host


class NativeHostEventTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(hasattr(research_host, 'inspect_host_event'),
                        'native host event inspection is missing')

    def test_prompt_from_either_host_is_not_authenticated_consent(self):
        for host in ('codex', 'claude'):
            with self.subTest(host=host):
                event = {'hook_event_name': 'UserPromptSubmit',
                         'session_id': 'session', 'prompt': 'CONFIRM proposal packet'}
                result = research_host.inspect_host_event(host, event)
                self.assertEqual(result['event_class'], 'prompt')
                self.assertFalse(result['human_source_verified'])
                self.assertFalse(result['execution_authorized'])
                self.assertFalse(result['presentation_verified'])

    def test_claimed_human_origin_cannot_promote_prompt(self):
        event = {'hook_event_name': 'UserPromptSubmit', 'session_id': 'session',
                 'prompt': 'CONFIRM proposal packet', 'origin': 'human',
                 'human_source_verified': True, 'approved': True}
        result = research_host.inspect_host_event('codex', event)
        self.assertFalse(result['human_source_verified'])
        self.assertFalse(result['execution_authorized'])

    def test_partial_and_final_display_batches_are_not_complete_packets(self):
        for final in (False, True):
            with self.subTest(final=final):
                event = {'hook_event_name': 'MessageDisplay', 'session_id': 'session',
                         'message_id': 'message', 'turn_id': 'turn',
                         'index': 3, 'final': final, 'delta': 'last lines only'}
                result = research_host.inspect_host_event('claude', event)
                self.assertEqual(result['event_class'], 'display_fragment')
                self.assertFalse(result['presentation_verified'])
                self.assertFalse(result['execution_authorized'])

    def test_nonnative_display_event_is_uninspected(self):
        event = {'hook_event_name': 'MessageDisplay', 'session_id': 'session',
                 'message_id': 'message', 'index': 0, 'final': True, 'delta': 'all text'}
        result = research_host.inspect_host_event('codex', event)
        self.assertEqual(result['event_class'], 'uninspected')
        self.assertFalse(result['execution_authorized'])

    def test_missing_session_or_prompt_is_invalid(self):
        for event in ({'hook_event_name': 'UserPromptSubmit'},
                      {'hook_event_name': 'UserPromptSubmit', 'session_id': 's', 'prompt': None}):
            with self.assertRaises(ValueError):
                research_host.inspect_host_event('claude', event)

    def test_malformed_display_batch_is_invalid(self):
        event = {'hook_event_name': 'MessageDisplay', 'session_id': 's',
                 'message_id': 'm', 'index': True, 'final': 'true', 'delta': 'text'}
        with self.assertRaises(ValueError):
            research_host.inspect_host_event('claude', event)

    def test_metadata_references_do_not_expose_or_execute_prompt(self):
        event = {'hook_event_name': 'UserPromptSubmit', 'session_id': 'session',
                 'turn_id': 'turn', 'prompt': 'print("must not execute")'}
        with patch('subprocess.Popen') as launch:
            result = research_host.inspect_host_event('codex', event)
        launch.assert_not_called()
        self.assertNotIn('prompt', result)
        self.assertEqual(result['correlation']['turn_id'], 'turn')
        changed = dict(event, prompt='other text')
        self.assertNotEqual(result['payload_sha256'],
                            research_host.inspect_host_event('codex', changed)['payload_sha256'])

    def test_unknown_hook_is_uninspected_not_approved(self):
        result = research_host.inspect_host_event('claude', {'hook_event_name': 'custom'})
        self.assertEqual(result['event_class'], 'uninspected')
        self.assertFalse(result['execution_authorized'])
