"""Synthetic participants only. Run python3 -B tools/test_ace_transfer_trial.py."""
from dataclasses import replace
import unittest

from ace_transfer_check import FACTOR, Sample
from ace_transfer_trial import MockCandidate, Observation, simulate


class Trial(unittest.TestCase):
    def setUp(self):
        self.grid = (1, 1, 1, 1)
        self.ref = Sample(47, 47, {FACTOR: bytes(16), "history[1].x": bytes(48)}, {"ace.dv": bytes(8)})
        self.refs = {r: (self.ref, [r]) for r in range(3)}
        self.c = {r: MockCandidate("A", r, Observation("A", r, "staged", self.ref),
                                   Observation("A", r, "published", self.ref)) for r in self.refs}

    def run_trial(self):
        return simulate("A", self.c, self.refs, self.grid, 1)

    def test_success_and_replay(self):
        report = self.run_trial()
        self.assertEqual(report["status"], "verified")
        for checks in report["comparisons"].values():
            self.assertEqual(len(checks), 3)
            self.assertTrue(all(check["match"] for check in checks.values()))
        self.assertEqual(self.run_trial()["status"], "rejected")
        self.assertTrue(all(c.calls.count("publish") == 1 for c in self.c.values()))

    def test_stage_failure_discards_partial_reservation(self):
        self.c[1].failures.add("stage")
        self.assertEqual(self.run_trial()["status"], "discarded")
        for c in self.c.values():
            self.assertEqual(c.calls, ["stage", "discard"])
            self.assertEqual(c.state, "discarded")

    def test_cleanup_failure_keeps_original_error_and_continues(self):
        self.c[1].failures.add("stage")
        self.c[0].failures.add("discard")
        report = self.run_trial()
        self.assertEqual(report["status"], "discard_failed")
        self.assertEqual([(e["rank"], e["operation"]) for e in report["errors"]], [(1, "stage"), (0, "discard")])
        self.assertEqual(self.c[0].state, "discard_failed")
        self.assertEqual(self.c[2].state, "discarded")
        self.assertEqual(report["publication"], "not_attempted")

    def test_partial_publish_never_claims_rollback(self):
        self.c[1].failures.add("publish")
        report = self.run_trial()
        self.assertEqual(report["status"], "publication_failed")
        self.assertEqual(report["publication"], "unknown_or_partial")
        self.assertEqual(self.c[2].state, "published")
        for c in self.c.values():
            self.assertEqual(c.calls, ["stage", "read_staged", "publish"])

    def test_foreign_candidate_never_touched(self):
        self.c[1].trial = "B"
        self.assertEqual(self.run_trial()["status"], "rejected")
        self.assertTrue(all(not c.calls for c in self.c.values()))

    def test_rank_missing(self):
        del self.c[2]
        self.assertEqual(self.run_trial()["status"], "rejected")
        self.assertTrue(all(not c.calls for c in self.c.values()))

    def test_observation_faults(self):
        changed = replace(self.ref, arrays={**self.ref.arrays, FACTOR: bytes(15)+b'x'})
        for phase in ("staged", "published"):
            for change in (dict(trial="B"), dict(rank=2), dict(phase="other"), dict(updates=1),
                           dict(sample=changed), dict(sample=replace(self.ref, step=48)), None):
                with self.subTest(phase=phase, change=change):
                    self.setUp()
                    c = self.c[1]
                    if change is None:
                        c.failures.add("read_" + phase)
                    else:
                        setattr(c, phase, replace(getattr(c, phase), **change))
                    report = self.run_trial()
                    before = phase == "staged"
                    self.assertEqual(report["status"], "discarded" if before else "postcheck_failed")
                    self.assertEqual(report["publication"], "not_attempted" if before else "completed")
                    for candidate in self.c.values():
                        self.assertEqual(candidate.state, "discarded" if before else "published")
                    checks = report["comparisons"][1]
                    result = checks["expected_to_" + phase]
                    self.assertFalse(result["match"])
                    if not change or "sample" not in change:
                        self.assertEqual(result["totals"]["unchecked"], 4)
                    if not before:
                        self.assertFalse(checks["staged_to_published"]["match"])


if __name__ == "__main__":
    unittest.main()
