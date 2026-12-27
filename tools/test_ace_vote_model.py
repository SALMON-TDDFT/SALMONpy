"""Static source checks and simulated votes. No checkpoint is opened."""
import ast
from pathlib import Path
import unittest

from ace_vote_model import Plan, SCHEDULE, simulate_votes


class Votes(unittest.TestCase):
    def run_case(self, *faults, plans=None):
        self.calls = []

        def act(rank, op, component):
            event = (rank, op, component)
            self.calls.append(event)
            if event in faults:
                raise RuntimeError(op + " injected")

        report = simulate_votes(plans if plans is not None else [Plan(7, (1, "10"))]*3, act)
        self.assertTrue(all(v["participants"] == 3 for v in report["votes"]))
        self.phases = [v["phase"] for v in report["votes"]]
        return report

    def test_disabled(self):
        result = self.run_case(plans=[Plan(0, ())]*3)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(self.phases, ["policy", "stage", "stage", "ready", "holder_published", "publish"])
        self.assertFalse(any(op.startswith("read") for _, op, _ in self.calls))

    def test_success(self):
        self.assertEqual(self.run_case()["status"], "complete")
        self.assertEqual(self.phases[-2:], ["publish", "postcheck"])
        self.assertEqual(self.calls[-1], (1, "read_published", "10"))
        self.assertEqual(sum(op == "read_staged" for _, op, _ in self.calls), 1)

    def test_field_and_material_failure(self):
        for fault in [(0, "stage", "field"), (2, "stage", "20"), (1, "read_staged", "10")]:
            with self.subTest(fault=fault):
                self.assertEqual(self.run_case(fault)["status"], "discarded")
                self.assertNotIn("publish", self.phases)
                self.assertEqual(sum(op == "discard" for _, op, _ in self.calls), 3)

    def test_late_failure_and_cleanup_error(self):
        report = self.run_case((1, "stage", "11"), (0, "discard", "field"))
        self.assertEqual(report["status"], "cleanup_failed")
        self.assertEqual([v["slot"] for v in report["votes"] if v["phase"] == "discard"], [1, 0])
        self.assertEqual([list(v["errors"]) for v in report["votes"] if v["errors"]], [[1], [0]])
        self.assertEqual(self.calls[-1], (2, "discard", "20"))

    def test_ready_vote(self):
        self.assertEqual(self.run_case((2, "prepare_bundle", None))["status"], "discarded")
        self.assertNotIn("publish", self.phases)
        self.assertEqual(sum(op == "discard" for _, op, _ in self.calls), 4)

    def test_publication_error(self):
        for r, points in enumerate(SCHEDULE):
            result = self.run_case((r, "publish", points[0]))
            self.assertEqual(result["status"], "publication_unknown_or_partial")
            self.assertNotIn("postcheck", self.phases)
            self.assertNotIn("discard", self.phases)

    def test_postcheck_error(self):
        self.assertEqual(self.run_case((1, "read_published", "10"))["status"], "postcheck_failed")
        self.assertNotIn("discard", self.phases)

    def test_disagreement(self):
        for plan in [Plan(0, ()), Plan(8, (1, "10")), Plan(7, (2, "20"))]:
            result = self.run_case(plans=[Plan(7, (1, "10"))]*2+[plan])
            self.assertEqual(result["status"], "policy_mismatch")
            self.assertEqual(self.calls, [])

    def test_invalid_target_or_missing_rank(self):
        self.assertEqual(self.run_case(plans=[Plan(1, (0, "field"))]*3)["status"], "invalid_plan")
        with self.assertRaises(ValueError):
            self.run_case(plans=[Plan(1, (1, "10"))]*2)


class SourceRoute(unittest.TestCase):
    def test_native_publication_boundaries(self):
        root = Path(__file__).resolve().parents[1] / "salmonpy"
        tree = ast.parse((root / "_coupled_checkpoint.py").read_text(encoding="utf-8"))
        func = next(n for n in tree.body if getattr(n, "name", "") == "_restore_protected")
        calls = [(n.lineno, ast.unparse(n)) for n in ast.walk(func) if isinstance(n, ast.Call)]
        events = [name for _, name in sorted(calls) if name.startswith(
            ("restore_checkpoint(", "candidate.publish(", "world.allgather(publication_error)"))]
        self.assertEqual([name.split("(")[0] for name in events],
                         ["restore_checkpoint", "candidate.publish", "world.allgather"])
        for rel in ("_coupled_checkpoint.py", "checkpointing.py", "_native_checkpoint.py", "_shared_hse.py",
                    "native_adapters/tddft_context.f90", "native_adapters/fast_hse_mpi.f90"):
            source = (root / rel).read_text(encoding="utf-8").lower()
            self.assertNotRegex(source, r"ace_handle_trial|sp_ace_trial_|rt_observe_dense_ace|ace_observer_buffers")


if __name__ == "__main__":
    unittest.main()
