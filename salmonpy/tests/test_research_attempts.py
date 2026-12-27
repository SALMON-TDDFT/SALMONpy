"""Accounting-only reservations never grant permission to start a calculation."""
import importlib.util
import json
import unittest


class AttemptTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('salmonpy.research_attempts'),
                             'attempt accounting is missing')
        from salmonpy import research_attempts
        self.api = research_attempts
        self.ledger = self.api.new_ledger(['case-a', 'case-b'])

    def reserve(self, ledger=None, request='first', case='case-a', kind='initial'):
        return self.api.reserve_attempt(self.ledger if ledger is None else ledger,
                                        request_id=request, case_id=case, kind=kind)

    def ended(self, limits=None, outcome='completed'):
        ledger = self.api.new_ledger(['case-a'], **(limits or {}))
        ledger = self.reserve(ledger)
        ledger = self.api.transition_attempt(ledger, 'first', 'started', evidence='synthetic start record')
        return self.api.transition_attempt(ledger, 'first', outcome, evidence='synthetic end record')

    def test_default_budgets_are_zero_and_do_not_authorize_execution(self):
        ledger = self.ended()
        for kind in ('resume', 'retry'):
            with self.assertRaisesRegex(ValueError, 'budget'):
                self.reserve(ledger,request='later',kind=kind)
        self.assertFalse(ledger['execution_authorized'])

    def test_request_id_is_idempotent_but_cannot_change_scope(self):
        first = self.reserve()
        self.assertEqual(self.reserve(first),first)
        self.assertEqual(self.api.budget_usage(first)['initial'],1)
        self.assertEqual(self.ledger['attempts'],{})
        with self.assertRaisesRegex(ValueError, 'request'):
            self.reserve(first,case='case-b')

    def test_unknown_attempt_keeps_budget_and_blocks_duplicate_case(self):
        ledger = self.reserve()
        ledger = self.api.transition_attempt(ledger,'first','unknown',evidence='lost launcher response')
        with self.assertRaisesRegex(ValueError, 'active|unknown'):
            self.reserve(ledger,request='duplicate')
        self.assertEqual(self.api.budget_usage(ledger)['initial'],1)

    def test_confirmed_not_started_releases_only_that_reservation(self):
        ledger = self.reserve()
        ledger = self.api.transition_attempt(ledger,'first','not_started',evidence='synthetic process-not-created evidence')
        self.assertEqual(self.api.budget_usage(ledger)['initial'],0)
        self.assertEqual(self.reserve(ledger),ledger)
        new = self.reserve(ledger,request='second')
        self.assertEqual(self.api.budget_usage(new)['initial'],1)
        self.assertIn('first',new['attempts'])

    def test_started_or_completed_attempt_cannot_be_released(self):
        ledger = self.ended()
        with self.assertRaisesRegex(ValueError,'transition'):
            self.api.transition_attempt(ledger,'first','not_started',evidence='unsupported release')

    def test_resume_and_retry_use_separate_budgets(self):
        ledger = self.ended({'resume_limit':1,'retry_limit':1},outcome='failed')
        ledger = self.reserve(ledger,request='resume-1',kind='resume')
        ledger = self.api.transition_attempt(ledger,'resume-1','started',evidence='synthetic start')
        ledger = self.api.transition_attempt(ledger,'resume-1','failed',evidence='synthetic end')
        usage = self.api.budget_usage(ledger)
        self.assertEqual(usage['resume'],1)
        self.assertEqual(usage['retry'],0)
        with self.assertRaisesRegex(ValueError,'budget'):
            self.reserve(ledger,request='resume-2',kind='resume')
        ledger = self.reserve(ledger,request='retry-1',kind='retry')
        self.assertEqual(self.api.budget_usage(ledger)['retry'],1)

    def test_initial_cannot_be_reused_to_bypass_retry_budget(self):
        ledger = self.ended(outcome='failed')
        with self.assertRaisesRegex(ValueError,'initial'):
            self.reserve(ledger,request='another-initial')

    def test_unknown_after_observed_start_cannot_release_budget(self):
        ledger = self.reserve()
        ledger = self.api.transition_attempt(ledger, 'first', 'started', evidence='synthetic start')
        ledger = self.api.transition_attempt(ledger, 'first', 'unknown', evidence='lost contact')
        with self.assertRaisesRegex(ValueError, 'transition'):
            self.api.transition_attempt(ledger, 'first', 'not_started', evidence='unsupported release')

    def test_serialized_accounting_cannot_claim_execution_permission(self):
        ledger = self.reserve()
        ledger['execution_authorized'] = True
        with self.assertRaisesRegex(ValueError, 'permission'):
            self.api.budget_usage(ledger)

    def test_limits_and_serialized_records_are_checked(self):
        for bad in (-1,True,1.5):
            with self.assertRaises(ValueError):
                self.api.new_ledger(['case-a'],resume_limit=bad)
        ledger = json.loads(json.dumps(self.reserve()))
        self.assertEqual(self.api.budget_usage(ledger)['initial'],1)
        ledger['attempts']['first']['state']='not-a-state'
        with self.assertRaises(ValueError):
            self.api.budget_usage(ledger)


if __name__=='__main__':
    unittest.main()
