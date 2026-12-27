"""Mock diagnostic route and in-memory ABI only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ace_observation_pair import read_pair
import test_ace_diagnostic_route as route
import test_ace_handle_trial as abi


class Pair(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "trial"
        self.case = route.Route()
        self.case.setUp()
        self.case.plan.record_dir = self.path

    def test_roundtrip(self):
        self.assertEqual(self.case.run_case(), 47)
        report = self.case.plan.report
        self.assertEqual(report["recording"], "verified")
        digest = report["pair_sha256"]
        policy = self.case.plan.policy
        samples = read_pair(self.path, digest, policy, abi.TOKEN)
        for phase in ("staged", "published"):
            self.assertEqual(samples[phase], self.case.abi.ref)
            self.assertEqual(len(samples[phase].metadata), 74)
        with self.assertRaisesRegex(ValueError, "trial"):
            read_pair(self.path, digest, (abi.TRIAL+1, *policy[1:]), abi.TOKEN)
        with self.assertRaisesRegex(ValueError, "owner"):
            read_pair(self.path, digest, policy, abi.TOKEN+1)
        with self.assertRaisesRegex(ValueError, "receipt"):
            read_pair(self.path, "0"*64, policy, abi.TOKEN)
        staged = (self.path / "staged.bin").read_bytes()
        (self.path / "published.bin").write_bytes(staged)
        with self.assertRaisesRegex(ValueError, "published ACE digest"):
            read_pair(self.path, digest, policy, abi.TOKEN)

    def test_staged_only_on_publication_failure(self):
        self.case.fault = "publish"
        with self.assertRaises(RuntimeError):
            self.case.run_case()
        self.assertEqual([p.name for p in self.path.iterdir()], ["staged.bin"])
        self.assertNotIn("pair_sha256", self.case.plan.report)

    def test_peer_failure_withholds_receipt(self):
        self.case.fault = "peer_post"
        with self.assertRaises(RuntimeError):
            self.case.run_case()
        self.assertEqual(self.case.plan.report["recording"], "incomplete")
        self.assertNotIn("pair_sha256", self.case.plan.report)

    def test_changed_value_preserves_both_snapshots(self):
        self.case.abi.mutate = 4
        with self.assertRaises(RuntimeError):
            self.case.run_case()
        staged, published = [(self.path / name).read_bytes().split(b"\n", 1)[1]
                             for name in ("staged.bin", "published.bin")]
        self.assertEqual(staged, b"".join(self.case.abi.data.values()))
        self.assertNotEqual(staged, published)
        self.assertFalse((self.path / "pair.json").exists())

    def test_existing_directory_not_reused(self):
        self.path.mkdir()
        with self.assertRaises((ValueError, RuntimeError, FileExistsError)):
            self.case.run_case()
        self.assertNotIn("publish", self.case.events)
        self.assertEqual(list(self.path.iterdir()), [])

    def test_staged_write_failure_prevents_publication(self):
        with patch("ace_observation_pair._write", side_effect=OSError("injected")):
            with self.assertRaisesRegex(OSError, "injected"):
                self.case.run_case()
        self.assertNotIn("publish", self.case.events)
        self.assertNotIn("pair_sha256", self.case.plan.report)

    def test_pair_write_failure_marks_response_failed(self):
        with patch("ace_observation_pair.ObservationPair.seal", side_effect=OSError("injected")):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                self.case.run_case()
        self.assertTrue(self.case.response.failed)
        self.assertNotIn("pair_sha256", self.case.plan.report)

    def test_same_ticket_different_capture(self):
        self.case.run_case()
        other = route.Route()
        other.setUp()
        second = self.path.parent / "second"
        other.plan.record_dir = second
        other.run_case()
        self.assertEqual(other.plan.policy, self.case.plan.policy)
        (self.path / "published.bin").write_bytes((second / "published.bin").read_bytes())
        with self.assertRaisesRegex(ValueError, "published ACE digest"):
            read_pair(self.path, self.case.plan.report["pair_sha256"], self.case.plan.policy, abi.TOKEN)

    def test_short_postcheck_vote(self):
        gather = self.case.gather

        def incomplete(value):
            votes = gather(value)
            return votes[:1] if self.case.events.count("vote") == 3 else votes

        self.case.world.allgather = incomplete
        with self.assertRaisesRegex(RuntimeError, "after publication"):
            self.case.run_case()
        self.assertTrue(self.case.response.failed)
        self.assertNotIn("pair_sha256", self.case.plan.report)

    def test_local_record_failure_cannot_be_erased_by_vote(self):
        gather = self.case.gather

        def lost_error(value):
            votes = gather(value)
            return [None, None] if self.case.events.count("vote") == 3 else votes

        self.case.world.allgather = lost_error
        with patch("ace_observation_pair.ObservationPair.seal", side_effect=OSError("seal failed")):
            with self.assertRaisesRegex(RuntimeError, "seal failed"):
                self.case.run_case()
        self.assertTrue(self.case.response.failed)
        self.assertNotIn("pair_sha256", self.case.plan.report)
