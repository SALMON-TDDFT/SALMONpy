"""In-memory ABI doubles only. No native library, MPI, or restore operations."""
import ctypes as c
from struct import pack
from types import SimpleNamespace
import unittest

from ace_handle_trial import HandleTrial
from ace_observer_buffers import decode


TOKEN = 3 * 2**31 + 9
TRIAL = 2**40 + 7
PAIR = c.CFUNCTYPE(c.c_int, c.c_int64, c.c_int64)
I32 = c.POINTER(c.c_int32)
I64 = c.POINTER(c.c_int64)
READ = c.CFUNCTYPE(c.c_int, c.c_int64, c.c_int64, c.c_int, I32, I64, I64, I64, I32, I64)


class Client(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.faults = {}
        self.mutate = None
        self.data = dict(
            steps=pack("<ii", 47, 47),
            factors=pack("<dd", 0.25, -0.0) * 8192,
            history=pack("<dd", 1., -2.) * 24576,
            scalars=pack("<dd", 0.125, 2.),
            counts=pack("<6i", 2, 2, 3, 46, 21, 1) * 8,
            stats=pack("<8d", *range(8)) * 8,
        )
        self.ref = decode(0, **self.data)
        self.native = SimpleNamespace(
            sp_ace_trial_begin=PAIR(lambda t, n: self.record("begin", t, n)),
            sp_ace_trial_cancel=PAIR(lambda t, n: self.record("cancel", t, n)),
            sp_ace_trial_read=READ(self.read),
        )
        self.route = SimpleNamespace(token=TOKEN)
        self.owner = SimpleNamespace(lib=SimpleNamespace(
            _lib=self.native, sp_fast_hse_repartition_checkpoint=self.route
        ))
        self.client = HandleTrial(self.owner, TRIAL, self.ref, [0]*1024)

    def record(self, op, token, trial):
        self.calls.append((op, token, trial))
        return self.faults.get(op, 0)

    def read(self, token, trial, phase, *pointers):
        rc = self.record(phase, token, trial)
        if rc:
            return rc
        for ptr, value in zip(pointers, self.data.values()):
            c.memmove(ptr, value, len(value))
        if phase == self.mutate:
            pointers[1][0] ^= 1
        return 0

    def assert_calls(self, *operations):
        self.assertEqual(self.calls, [(op, TOKEN, TRIAL) for op in operations])

    def test_success(self):
        with self.client as trial:
            trial.staged()
            trial.published()
        self.assert_calls("begin", 2, 4)
        self.assertEqual(trial.report["status"], "verified")
        checks = trial.report["comparisons"]
        self.assertEqual(len(checks), 3)
        for result in checks.values():
            self.assertEqual(result["totals"]["equal"], 32768)
            self.assertTrue(result["match"])
        with self.assertRaises(RuntimeError), self.client:
            self.fail("unexpected entry")

    def test_begin_collision_does_not_cancel_other_trial(self):
        self.faults["begin"] = 12
        with self.assertRaisesRegex(RuntimeError, "begin rejected"), self.client:
            self.fail("unexpected entry")
        self.assert_calls("begin")

    def test_replaced_owner(self):
        with self.assertRaisesRegex(RuntimeError, "owner changed"), self.client:
            self.owner.lib = SimpleNamespace()
            self.client.staged()
        self.assert_calls("begin", "cancel")

    def test_reused_slot(self):
        with self.assertRaisesRegex(RuntimeError, "owner changed"), self.client:
            self.client.staged()
            self.route.token += 2**31
            self.client.published()
        self.assert_calls("begin", 2, "cancel")

    def test_wrong_order(self):
        with self.assertRaisesRegex(RuntimeError, "order"), self.client:
            self.client.published()
        self.assert_calls("begin", "cancel")

    def test_repeat_read(self):
        with self.assertRaisesRegex(RuntimeError, "order"), self.client:
            self.client.staged()
            self.client.staged()
        self.assert_calls("begin", 2, "cancel")

    def test_incomplete(self):
        with self.assertRaisesRegex(RuntimeError, "incomplete"), self.client:
            self.client.staged()
        self.assert_calls("begin", 2, "cancel")

    def test_staged_difference(self):
        self.mutate = 2
        with self.assertRaisesRegex(RuntimeError, "staged ACE"), self.client:
            self.client.staged()
        self.assert_calls("begin", 2, "cancel")

    def test_published_difference_after_ticket_consumed(self):
        self.mutate = 4
        with self.assertRaisesRegex(RuntimeError, "published ACE"), self.client:
            self.client.staged()
            self.client.published()
        self.assert_calls("begin", 2, 4)
        for name in ("expected_to_published", "staged_to_published"):
            result = self.client.report["comparisons"][name]
            self.assertEqual(result["totals"]["different"], 1)

    def test_cancel_failure_preserves_primary_error(self):
        self.faults.update({4: 1, "cancel": 12})
        with self.assertRaisesRegex(ValueError, "observation failed: 1"), self.client:
            self.client.staged()
            self.client.published()
        self.assert_calls("begin", 2, 4, "cancel")
        self.assertEqual(self.client.report["cancellation"], "unconfirmed")
        self.assertIn("12", self.client.report["cancellation_error"])

    def test_inactive_ticket_preserves_read_failure(self):
        self.faults.update({2: 2, "cancel": 13})
        with self.assertRaisesRegex(ValueError, "observation failed: 2"), self.client:
            self.client.staged()
        self.assert_calls("begin", 2, "cancel")
        self.assertEqual(self.client.report["status"], "failed")
        self.assertEqual(self.client.report["cancellation"], "already_inactive")
        self.assertNotIn("cancellation_error", self.client.report)

    def test_read_error_marks_all_unchecked(self):
        self.faults[2] = 12
        with self.assertRaisesRegex(ValueError, "observation failed"), self.client:
            self.client.staged()
        result = self.client.report["comparisons"]["expected_to_staged"]
        self.assertEqual(result["totals"]["unchecked"], 32768)
        self.assert_calls("begin", 2, "cancel")

    def test_external_failure_before_publish(self):
        with self.assertRaisesRegex(RuntimeError, "vote failed"), self.client:
            self.client.staged()
            raise RuntimeError("vote failed")
        self.assert_calls("begin", 2, "cancel")
        self.assertEqual(self.client.report["cancellation"], "cancelled")

    def test_invalid_trial(self):
        for n in (0, -1, True, 2**63):
            with self.assertRaises(ValueError):
                HandleTrial(self.owner, n, self.ref, [0]*1024)
        self.assert_calls()

if __name__ == "__main__":
    unittest.main()
