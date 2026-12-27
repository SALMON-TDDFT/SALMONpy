"""Reported I/O closure, not process exit or a scientific calculation."""
import copy
import unittest
from unittest.mock import patch

from salmonpy import research_writer_releases as api


class WriterReleaseTests(unittest.TestCase):
    def setUp(self):
        # Shared MPI output is permitted; an idle rank must still report.
        self.owners = {"field-rank-0": ["field"], "field-rank-1": ["field"],
                       "material-rank-0": ["electrons"], "material-rank-1": []}
        self.context = {
            "kind": "caller-owned-mpi-save",
            "attempt_id": "attempt-1",
            "save_id": "save-1",
            "generation": 2,
            "step": 3,
            "layout_sha256": api.release_layout_sha256(self.owners),
        }
        self.reports = [{
            **{key: value for key, value in self.context.items() if key != "kind"},
            "mode": "unverified_backend_report",
            "owner_id": owner,
            "state": "released",
            "open_handles": 0,
            "artifacts": list(files),
        } for owner, files in self.owners.items()]

    def check(self):
        return api.check_writer_release_reports(self.context, self.owners, self.reports)

    def test_complete_reported_io_closure_does_not_require_rank_exit_or_authorize_commit(self):
        result = self.check()
        self.assertTrue(result["reports_complete"])
        self.assertTrue(result["all_reported_handles_closed"])
        for field in ("process_exit_required", "source_verified", "destination_exclusivity_verified",
                      "checkpoint_commit_allowed", "restart_registered", "execution_authorized"):
            self.assertIs(result[field], False)

    def test_one_missing_report_even_idle_rank_is_refused(self):
        self.reports.pop()
        with self.assertRaisesRegex(ValueError, "per registered owner"):
            self.check()

    def test_launcher_exit_alone_is_not_a_rank_release_set(self):
        self.reports = [{"launcher_exited": True, "returncode": 0}]
        with self.assertRaises(ValueError):
            self.check()

    def test_one_unfinished_unknown_failed_or_open_report_refuses_whole_set(self):
        original = copy.deepcopy(self.reports[0])
        for change in ({"state": "writing"}, {"state": "unknown"}, {"state": "failed"},
                       {"open_handles": 1}, {"open_handles": False}):
            self.reports[0] = {**original, **change}
            with self.assertRaises(ValueError):
                self.check()

    def test_epoch_step_generation_attempt_and_save_must_match(self):
        for key, value in (("attempt_id", "attempt-2"), ("save_id", "save-2"),
                           ("generation", 3), ("step", 4), ("step", True),
                           ("layout_sha256", "b" * 64)):
            original = self.reports[0][key]
            self.reports[0][key] = value
            with self.assertRaisesRegex(ValueError, "another epoch"):
                self.check()
            self.reports[0][key] = original

    def test_duplicate_extra_or_unknown_owner_is_refused(self):
        original = copy.deepcopy(self.reports)
        for owner in ("field-rank-1", "extra-rank", []):
            self.reports = copy.deepcopy(original)
            self.reports[0]["owner_id"] = owner
            with self.assertRaises(ValueError):
                self.check()
        self.reports = [*original, original[0]]
        with self.assertRaises(ValueError):
            self.check()

    def test_actual_layout_not_report_claim_determines_required_members(self):
        self.owners.pop("material-rank-1")
        with self.assertRaisesRegex(ValueError, "layout"):
            self.check()

    def test_artifact_scope_and_duplicate_names_are_checked(self):
        for files in (["other"], ["field", "field"], ["../field"], []):
            self.reports[0]["artifacts"] = files
            with self.assertRaises(ValueError):
                self.check()

    def test_false_authentication_flags_and_wrong_modes_are_refused(self):
        self.reports[0]["approved"] = True
        with self.assertRaises(ValueError):
            self.check()
        del self.reports[0]["approved"]
        self.reports[0]["mode"] = "verified_human"
        with self.assertRaises(ValueError):
            self.check()

    def test_external_job_exit_route_cannot_be_mislabeled_as_live_mpi_save(self):
        self.context["kind"] = "external-launcher-exit"
        with self.assertRaises(ValueError):
            self.check()

    def test_report_order_does_not_change_result_and_return_values_are_detached(self):
        first = self.check()
        self.reports.reverse()
        self.assertEqual(self.check(), first)
        first["owners"][0]["artifacts"].clear()
        first["context"]["step"] = 100
        self.assertTrue(self.check()["owners"][0]["artifacts"])
        self.assertEqual(self.context["step"], 3)

    def test_no_process_creation_or_mpi_import_is_needed(self):
        with patch("subprocess.Popen", side_effect=AssertionError("unexpected process")) as launch:
            result = self.check()
        launch.assert_not_called()
        self.assertFalse(result["checkpoint_commit_allowed"])

    def test_empty_invalid_and_oversized_layouts_are_refused(self):
        for owners in ({}, {"owner": ["../file"]}, {"owner": ["file", "file"]},
                       {"owner-" + str(i): [] for i in range(1025)}):
            with self.assertRaises(ValueError):
                api.release_layout_sha256(owners)


class CooperativeSaveTests(unittest.TestCase):
    def setUp(self):
        fixture = WriterReleaseTests()
        fixture.setUp()
        self.reports = fixture.reports
        self.guard = api.CooperativeSaveGuard(fixture.context, fixture.owners)

    def test_open_admission_and_live_writer_refused(self):
        with self.assertRaises(ValueError):
            with self.guard.hold_reports(self.reports):
                self.fail("open admission accepted")
        with self.guard.writing("field-rank-0"):
            self.guard.close_admission()
            with self.assertRaises(ValueError):
                with self.guard.hold_reports(self.reports):
                    self.fail("active writer accepted")
        with self.guard.hold_reports(self.reports) as result:
            self.assertFalse(result["checkpoint_commit_allowed"])
            self.assertFalse(result["destination_exclusivity_verified"])

    def test_closed_admission_never_reopens_after_failure(self):
        self.guard.close_admission()
        with self.assertRaises(ValueError):
            with self.guard.hold_reports(self.reports[:-1]):
                self.fail("missing report accepted")
        with self.assertRaises(ValueError):
            with self.guard.writing("field-rank-0"):
                self.fail("reopened")
        with self.guard.hold_reports(self.reports):
            pass

    def test_writer_exception_releases_model_activity(self):
        with self.assertRaises(RuntimeError):
            with self.guard.writing("field-rank-0"):
                raise RuntimeError("synthetic I/O failure")
        self.guard.close_admission()
        with self.guard.hold_reports(self.reports):
            pass

    def test_duplicate_unknown_writer_refused(self):
        with self.guard.writing("field-rank-0"):
            for owner in ("field-rank-0", "unknown", []):
                with self.assertRaises(ValueError):
                    with self.guard.writing(owner):
                        self.fail("bad owner admitted")

    def test_hold_excludes_concurrent_report_access(self):
        import threading
        self.guard.close_admission()
        errors = []
        def other():
            try:
                with self.guard.hold_reports(self.reports):
                    errors.append("unexpected acceptance")
            except ValueError:
                errors.append("refused")
        with self.guard.hold_reports(self.reports):
            thread = threading.Thread(target=other)
            thread.start()
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors, ["refused"])


class SimulatedCallbackTests(unittest.TestCase):
    def setUp(self):
        fixture = WriterReleaseTests()
        fixture.setUp()
        self.context = fixture.context
        self.calls = []
        self.runner = api.SimulatedSaveCallbacks(fixture.context, fixture.owners)

    def callback(self, owner):
        self.calls.append(owner)
        return {"status": 0, "step": self.context["step"]}

    def test_success_closes_admission_and_never_authorizes(self):
        result = self.runner.run(self.context, self.callback)
        self.assertEqual(len(self.calls), 4)
        self.assertTrue(result["reports_complete"])
        self.assertFalse(result["checkpoint_commit_allowed"])
        self.assertFalse(result["execution_authorized"])

    def test_success_replay_never_calls_callback_again(self):
        first = self.runner.run(self.context, self.callback)
        first["owners"].clear()
        second = self.runner.run(self.context, self.callback)
        self.assertEqual(len(second["owners"]), 4)
        self.assertEqual(len(self.calls), 4)

    def test_callback_exception_is_sticky_and_stops_remaining_owners(self):
        def fail(owner):
            self.calls.append(owner)
            raise RuntimeError("synthetic close error")
        with self.assertRaises(RuntimeError):
            self.runner.run(self.context, fail)
        with self.assertRaises(ValueError):
            self.runner.run(self.context, self.callback)
        self.assertEqual(len(self.calls), 1)

    def test_nonzero_status_and_stale_step_do_not_make_reports(self):
        for response in ({"status": 1, "step": 3}, {"status": 0, "step": 2},
                         {"status": False, "step": 3}, {"status": 0, "step": True},
                         {"status": 0, "step": 3, "approved": True}, None):
            fixture = WriterReleaseTests()
            fixture.setUp()
            runner = api.SimulatedSaveCallbacks(fixture.context, fixture.owners)
            calls = []
            def callback(owner):
                calls.append(owner)
                return response
            with self.assertRaises(ValueError):
                runner.run(self.context, callback)
            with self.assertRaises(ValueError):
                runner.run(self.context, self.callback)
            self.assertEqual(len(calls), 1)

    def test_changed_request_refused_before_callback_and_on_replay(self):
        for key, value in (("step", 2), ("generation", 9), ("save_id", "other")):
            with self.assertRaises(ValueError):
                self.runner.run({**self.context, key: value}, self.callback)
        self.assertEqual(self.calls, [])
        self.runner.run(self.context, self.callback)
        with self.assertRaises(ValueError):
            self.runner.run({**self.context, "step": 4}, self.callback)
        self.assertEqual(len(self.calls), 4)

    def test_recursive_request_refused_without_deadlock(self):
        def callback(owner):
            with self.assertRaises(ValueError):
                self.runner.run(self.context, self.callback)
            return {"status": 0, "step": 3}
        self.runner.run(self.context, callback)

    def test_request_mutation_during_callback_cannot_change_expected_step(self):
        request = dict(self.context)
        def callback(owner):
            request["step"] = 999
            return {"status": 0, "step": 3}
        result = self.runner.run(request, callback)
        self.assertEqual(result["context"]["step"], 3)


    def test_partial_success_does_not_become_complete_or_retry(self):
        def callback(owner):
            self.calls.append(owner)
            return {"status": int(len(self.calls) == 2), "step": 3}
        with self.assertRaises(ValueError):
            self.runner.run(self.context, callback)
        with self.assertRaises(ValueError):
            self.runner.run(self.context, self.callback)
        self.assertEqual(len(self.calls), 2)
