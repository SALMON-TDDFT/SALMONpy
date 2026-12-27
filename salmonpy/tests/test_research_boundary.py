"""Synthetic correspondence tests never create approval or start a process."""
import copy
import os
from pathlib import Path
import tempfile
import unittest

from salmonpy.research_boundary import assess_correspondence


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.candidate = {
            "research_id": "project",
            "stage_id": "response",
            "case_id": "case-a",
            "candidate_id": "v3",
            "proposal_sha256": "a" * 64,
            "execution_sha256": "b" * 64,
            "snapshot_sha256": "c" * 64,
        }
        self.display = {
            **self.candidate,
            "display_id": "view-3",
            "display_sha256": "d" * 64,
            "review_nonce": "synthetic-nonce",
            "complete": True,
        }
        self.decision = {
            **self.display,
            "decision_id": "synthetic-decision",
            "kind": "execute",
        }

    def assess(self, **kwargs):
        return assess_correspondence(self.candidate, self.display,
                                     self.decision, **kwargs)

    def test_matching_records_remain_unverified_and_unauthorized(self):
        before = copy.deepcopy((self.candidate, self.display, self.decision))
        result = self.assess()
        self.assertTrue(result["bindings_match"])
        for key in ("human_source_verified", "execution_authorized", "solver_started"):
            self.assertIs(result[key], False)
        self.assertIn("protected_deployment", result["not_checked"])
        self.assertEqual(before, (self.candidate, self.display, self.decision))

    def test_hook_success_missing_crash_and_timeout_cannot_authorize(self):
        for status in ("allow", "missing", "crash", "timeout", "unknown"):
            with self.subTest(status=status):
                result = self.assess(hook_status=status)
                self.assertFalse(result["execution_authorized"])
                self.assertFalse(result["solver_started"])

    def test_new_candidate_invalidates_old_display_and_reply(self):
        self.candidate["candidate_id"] = "v4"
        self.assertIn("display_candidate_mismatch:candidate_id",
                      self.assess()["problems"])

    def test_each_binding_mismatch_is_rejected(self):
        for field in self.candidate:
            with self.subTest(field=field):
                original = self.candidate[field]
                self.candidate[field] = "e" * 64 if field.endswith("sha256") else "other"
                self.assertFalse(self.assess()["bindings_match"])
                self.candidate[field] = original

    def test_stale_nonce_display_or_digest_is_rejected(self):
        for field in ("display_id", "review_nonce", "display_sha256"):
            with self.subTest(field=field):
                old = self.decision[field]
                self.decision[field] = "e" * 64
                self.assertFalse(self.assess()["bindings_match"])
                self.decision[field] = old

    def test_partial_display_is_not_a_confirmation_target(self):
        for value in (False, 1, "true", None):
            self.display["complete"] = value
            self.assertIn("incomplete_display", self.assess()["problems"])

    def test_gs_adoption_and_waiver_are_not_execution(self):
        for kind in ("adopt_gs", "waive_comparison", ""):
            self.decision["kind"] = kind
            self.assertFalse(self.assess()["bindings_match"])

    def test_caller_human_and_permission_flags_are_not_authority(self):
        self.decision.update(origin="human", human_source_verified=True,
                             execution_authorized=True, tty=True)
        self.assertFalse(self.assess()["execution_authorized"])
        self.assertFalse(self.assess()["human_source_verified"])

    def test_active_unknown_or_unrecognized_attempt_needs_reconciliation(self):
        for state in ("reserved", "started", "unknown", "completed", None, "bogus"):
            self.assertIn("attempt_requires_reconciliation",
                          self.assess(attempt_state=state)["problems"])

    def test_missing_malformed_or_shortened_digest_refuses_correspondence(self):
        for record in (None, [], {}, {**self.candidate, "snapshot_sha256": "abc"}):
            result = assess_correspondence(record, self.display, self.decision)
            self.assertFalse(result["bindings_match"])
            self.assertFalse(result["execution_authorized"])

    def test_returned_data_cannot_mutate_source_or_later_results(self):
        first = self.assess()
        first["not_checked"].clear()
        first["problems"].append("caller mutation")
        self.assertTrue(self.assess()["bindings_match"])
        self.assertTrue(self.assess()["not_checked"])


class BoundaryPathTests(unittest.TestCase):
    def test_missing_posix_metadata_cannot_authorize_execution(self):
        from unittest.mock import patch

        with patch.object(os, 'geteuid', None, create=True):
            report = self.inspect(Path.cwd())
        self.assertEqual(report['inspection'], 'unavailable')
        self.assertEqual(report['findings'], [{'reason': 'posix_metadata_unavailable'}])
        self.assertFalse(report['execution_authorized'])

    def inspect(self, path):
        from salmonpy.research_boundary import inspect_boundary_paths
        return inspect_boundary_paths(dict.fromkeys((
            "executor_code", "authorization_store", "snapshot_store",
            "confirmation_config"), str(path)))

    @unittest.skipUnless(os.name == 'posix', 'POSIX ownership and path metadata')
    def test_same_owner_readonly_file_is_not_a_protected_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder).resolve() / "candidate"
            path.write_text("unchanged", encoding="utf-8")
            path.chmod(0o400)
            try:
                result = self.inspect(path)
                self.assertTrue(any(item["reason"] == "same_effective_owner"
                                    for item in result["findings"]))
                self.assertEqual(result["operating_mode"], "preparation_only")
                self.assertFalse(result["deployment_verified"])
                self.assertFalse(result["execution_authorized"])
                self.assertEqual(path.read_text(encoding="utf-8"), "unchanged")
                self.assertEqual(path.stat().st_mode & 0o777, 0o400)
            finally:
                path.chmod(0o600)

    @unittest.skipUnless(os.name == 'posix', 'POSIX ownership and path metadata')
    def test_symlink_ancestor_is_reported_without_following_it(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder).resolve()
            alias = parent / "alias"
            alias.symlink_to(parent, target_is_directory=True)
            result = self.inspect(alias / "not-inspected")
            self.assertTrue(any(item["reason"] == "symlink_requires_separate_boundary"
                                for item in result["findings"]))
            self.assertFalse(any(item["path"].endswith("not-inspected")
                                 for item in result["observations"]))

    @unittest.skipUnless(os.name == 'posix', 'POSIX ownership and path metadata')
    def test_missing_path_refuses_and_is_not_created(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder).resolve() / "missing"
            result = self.inspect(missing)
            self.assertTrue(any(item["reason"] == "metadata_unavailable"
                                for item in result["findings"]))
            self.assertFalse(missing.exists())
            self.assertFalse(result["execution_authorized"])

    @unittest.skipUnless(os.name == 'posix', 'POSIX ownership and path metadata')
    def test_writable_ancestor_is_a_finding(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder).resolve()
            parent.chmod(0o777)
            result = self.inspect(parent)
            self.assertTrue(any(item["reason"] == "group_or_world_writable"
                                for item in result["findings"]))

    def test_incomplete_roles_and_forged_verification_are_not_accepted(self):
        from salmonpy.research_boundary import inspect_boundary_paths
        for value in (None, {}, {"deployment_verified": True}):
            result = inspect_boundary_paths(value)
            self.assertFalse(result["deployment_verified"])
            self.assertFalse(result["execution_authorized"])
            self.assertTrue(result["findings"])

    @unittest.skipUnless(os.name == 'posix', 'POSIX ownership and path metadata')
    def test_relative_paths_and_parent_traversal_are_refused(self):
        for value in ("relative", "/private/tmp/../tmp"):
            self.assertTrue(self.inspect(value)["findings"])

    @unittest.skipUnless(os.name == 'posix', 'POSIX ownership and path metadata')
    def test_root_metadata_does_not_attest_human_or_service_isolation(self):
        result = self.inspect(Path("/"))
        self.assertEqual(result["effective_uid"], os.geteuid())
        self.assertFalse(result["human_source_verified"])
        self.assertFalse(result["deployment_verified"])
        self.assertIn("acl_and_effective_write_access", result["not_checked"])


if __name__ == "__main__":
    unittest.main()
