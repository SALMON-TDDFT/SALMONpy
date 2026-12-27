"""Current-proposal start simulation never launches work or adopts a GS."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from salmonpy import research, research_attempts, research_start_context as api
from test_research import proposal


@unittest.skipUnless(os.name == "posix", "research project locking is POSIX")
class StartContextTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.project = self.base / "project"
        self.source = self.base / "input.json"
        self.source.write_text('{"value":1}', encoding="utf-8")
        research.prepare(self.project, task_id="research_crystal_workflow",
                         purpose="Synthetic context matching only")
        self.stage()
        self.principals = {"human": 501, "ai": 502, "control": 503, "worker": 504}
        self.execution = {
            "adapter_id": "adapter-1",
            "snapshot_id": "snapshot-1",
            "execution_sha256": "a" * 64,
        }
        self.request = {
            "protocol": 1,
            "operation": "start",
            "request_id": "request-1",
            "body": {**self.execution, "attempt_id": "attempt-1", "kind": "initial"},
        }
        self.permission = self.fixture_permission()

    def stage(self, plan=None):
        self.entry = research.propose(self.project, proposal() if plan is None else plan,
                                      inputs=self.source)
        research.inspect(self.project)
        self.packet = research.display(self.project)

    def fixture_permission(self):
        return {
            "mode": "simulation_only",
            "id": "permission-1",
            "state": "confirmed",
            "operation": "execute",
            "project_id": self.packet["project_id"],
            "task_id": self.packet["task_id"],
            "proposal_id": self.packet["proposal_id"],
            "proposal_sha256": self.packet["proposal_sha256"],
            "packet_sha256": self.packet["packet_sha256"],
            **self.execution,
            "case_id": "reference",
            "attempt_id": "attempt-1",
            "kind": "initial",
            "issued_at": 100,
            "expires_at": 200,
        }

    def run_request(self, uid=503):
        with patch.object(api.research_ingress, "peer_credentials", return_value=(uid, 20)):
            with patch.object(api.time, "time", return_value=150):
                return api.simulate_start_request(
                    self.project, object(), json.dumps(self.request).encode("utf-8"),
                    principals=self.principals, execution=self.execution,
                    permission=self.permission,
                )

    def saved_bytes(self):
        return (self.project / "research.json").read_bytes()

    def fail_unchanged(self):
        before = self.saved_bytes()
        with self.assertRaises(ValueError):
            self.run_request()
        self.assertEqual(self.saved_bytes(), before)

    def test_checked_start_cannot_bypass_previous_proposal(self):
        self.run_request()
        self.stage()
        self.request['body']['attempt_id'] = 'attempt-2'
        self.request['request_id'] = 'request-2'
        self.permission = dict(self.fixture_permission(), attempt_id='attempt-2', id='permission-2')
        self.fail_unchanged()

    def test_current_scope_reserves_only_one_simulated_intent(self):
        result = self.run_request()
        self.assertTrue(result["scope_matched"])
        self.assertTrue(result["simulation_new_intent"])
        self.assertEqual(result["usage"]["initial"], 1)
        for field in ("execution_authorized", "human_source_verified", "solver_started"):
            self.assertIs(result[field], False)
        self.assertEqual(research.status(self.project)["state"], "review_packet_ready")

    def test_missing_unconfirmed_revoked_and_nonexecution_permissions_refused(self):
        original = copy.deepcopy(self.permission)
        for replacement in (None, {}, {**original, "state": "pending"},
                            {**original, "state": "revoked"},
                            {**original, "operation": "adopt_gs"}):
            self.permission = replacement
            self.fail_unchanged()

    def test_manual_declaration_or_verified_flag_cannot_upgrade_simulation(self):
        for extra in ({"human_source_verified": True}, {"approved": True},
                      {"mode": "verified_human"}):
            previous = copy.deepcopy(self.permission)
            self.permission.update(extra)
            self.fail_unchanged()
            self.permission = previous

    def test_expired_future_and_boolean_times_refused(self):
        for fields in ({"expires_at": 150}, {"issued_at": 151},
                       {"expires_at": True}, {"issued_at": -1}):
            previous = copy.deepcopy(self.permission)
            self.permission.update(fields)
            self.fail_unchanged()
            self.permission = previous

    def test_each_proposal_display_execution_and_case_binding_is_checked(self):
        for field in ("project_id", "task_id", "proposal_id", "proposal_sha256",
                      "packet_sha256", "adapter_id", "snapshot_id", "execution_sha256",
                      "case_id", "attempt_id", "kind"):
            previous = self.permission[field]
            self.permission[field] = "other"
            self.fail_unchanged()
            self.permission[field] = previous

    def test_old_permission_refused_after_new_proposal_even_after_new_display(self):
        self.run_request()
        self.stage()
        self.fail_unchanged()

    def test_current_prepared_packet_is_not_assumed_displayed(self):
        research.propose(self.project, proposal(), inputs=self.source)
        research.inspect(self.project)
        self.fail_unchanged()

    def test_changed_snapshot_or_stale_audit_refused(self):
        snapshot = self.project / self.entry["input_path"]
        snapshot.write_text('{"value":2}', encoding="utf-8")
        self.fail_unchanged()

    def test_wrong_control_peer_and_diagnostic_operation_do_not_reserve(self):
        for uid in (0, 501, 502, 504, 999):
            before = self.saved_bytes()
            with self.assertRaises(ValueError):
                self.run_request(uid=uid)
            self.assertEqual(self.saved_bytes(), before)
        self.request["operation"] = "diagnose"
        self.request["body"] = {}
        self.fail_unchanged()

    def test_identical_request_replay_is_read_only_and_does_not_reconsume(self):
        self.run_request()
        before = self.saved_bytes()
        result = self.run_request()
        self.assertFalse(result["simulation_new_intent"])
        self.assertEqual(result["usage"]["initial"], 1)
        self.assertEqual(self.saved_bytes(), before)

    def test_new_request_id_for_same_attempt_is_not_an_extra_intent(self):
        self.run_request()
        self.request["request_id"] = "request-2"
        result = self.run_request()
        self.assertFalse(result["simulation_new_intent"])
        self.assertEqual(result["usage"]["initial"], 1)

    def test_request_id_reuse_with_changed_attempt_is_refused(self):
        self.run_request()
        self.request["body"]["attempt_id"] = "attempt-2"
        self.permission["attempt_id"] = "attempt-2"
        self.permission["id"] = "permission-2"
        self.fail_unchanged()

    def test_permission_cannot_be_reused_for_different_attempt(self):
        self.run_request()
        self.request["request_id"] = "request-2"
        self.request["body"]["attempt_id"] = "attempt-2"
        self.permission["attempt_id"] = "attempt-2"
        self.fail_unchanged()

    def test_new_permission_cannot_rebind_an_existing_attempt(self):
        self.run_request()
        self.request["request_id"] = "request-2"
        self.permission["id"] = "permission-2"
        self.fail_unchanged()

    def test_revocation_is_checked_before_idempotent_replay(self):
        self.run_request()
        self.permission["state"] = "revoked"
        self.fail_unchanged()

    def test_unknown_attempt_keeps_budget_and_replay_never_creates_new_intent(self):
        self.run_request()
        research_attempts.record_planned_transition(
            self.project, proposal_id=self.packet["proposal_id"],
            proposal_sha256=self.packet["proposal_sha256"], request_id="attempt-1",
            state="unknown", reference="Synthetic lost response",
        )
        result = self.run_request()
        self.assertFalse(result["simulation_new_intent"])
        self.assertEqual(result["planning_state"], "unknown")
        self.assertEqual(result["usage"]["initial"], 1)
        self.permission["id"] = "permission-2"
        self.permission["attempt_id"] = "attempt-2"
        self.request["request_id"] = "request-2"
        self.request["body"]["attempt_id"] = "attempt-2"
        self.fail_unchanged()

    def test_displayed_blocker_does_not_outlive_not_started_evidence(self):
        binding = {k: self.packet[k] for k in ('proposal_id', 'proposal_sha256')}
        research_attempts.reserve_planned_attempt(
            self.project, request_id='previous', case_id='reference', kind='initial', **binding)
        displayed = research.display(self.project)
        self.assertEqual(displayed['launch_blockers'], ['unresolved_attempt:reference:reserved'])
        self.fail_unchanged()
        research_attempts.record_planned_transition(
            self.project, request_id='previous', state='not_started', reference='synthetic', **binding)
        self.assertEqual(research.status(self.project)['displayed'], displayed)
        self.assertEqual(research.status(self.project)['launch_blockers'], [])
        self.assertTrue(self.run_request()['simulation_new_intent'])

    def test_default_resume_and_retry_budgets_are_not_expanded_by_permission(self):
        self.run_request()
        for state in ("started", "completed"):
            research_attempts.record_planned_transition(
                self.project, proposal_id=self.packet["proposal_id"],
                proposal_sha256=self.packet["proposal_sha256"], request_id="attempt-1",
                state=state, reference="Synthetic process record",
            )
        for kind in ("resume", "retry"):
            self.permission.update(id="permission-2", attempt_id="attempt-2", kind=kind)
            self.request["request_id"] = "request-2"
            self.request["body"].update(attempt_id="attempt-2", kind=kind)
            self.fail_unchanged()

    def test_execution_configuration_change_requires_new_scope(self):
        self.run_request()
        self.execution["execution_sha256"] = "b" * 64
        self.permission["execution_sha256"] = "b" * 64
        self.request["body"]["execution_sha256"] = "b" * 64
        self.fail_unchanged()

    def test_save_failure_before_replacement_keeps_original_state(self):
        before = self.saved_bytes()
        with patch.object(api.research, "_save", side_effect=OSError("synthetic I/O failure")):
            with self.assertRaises(OSError):
                self.run_request()
        self.assertEqual(self.saved_bytes(), before)
        self.assertTrue(self.run_request()["simulation_new_intent"])

    def test_save_failure_after_replacement_replays_without_another_reservation(self):
        save = research._save
        def saved_then_lost(root, state):
            save(root, state)
            raise OSError("synthetic lost response after commit")
        with patch.object(api.research, "_save", side_effect=saved_then_lost):
            with self.assertRaises(OSError):
                self.run_request()
        result = self.run_request()
        self.assertFalse(result["simulation_new_intent"])
        self.assertEqual(result["usage"]["initial"], 1)

    def test_simultaneous_request_reserves_once_under_existing_project_lock(self):
        with patch.object(api.research_ingress, "peer_credentials", return_value=(503, 20)):
            with patch.object(api.time, "time", return_value=150):
                def request(unused):
                    return api.simulate_start_request(
                        self.project, object(), json.dumps(self.request).encode("utf-8"),
                        principals=self.principals, execution=self.execution,
                        permission=self.permission,
                    )
                with ThreadPoolExecutor(max_workers=2) as pool:
                    results = list(pool.map(request, range(2)))
        self.assertEqual(sum(value["simulation_new_intent"] for value in results), 1)
        self.assertTrue(all(value["usage"]["initial"] == 1 for value in results))
        self.assertTrue(all(not value["solver_started"] for value in results))

    def test_checksum_corruption_and_modified_ledger_are_refused(self):
        self.run_request()
        path = self.project / "research.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        record = value["proposals"][self.packet["proposal_id"]]
        record["checked_start_simulation"]["execution_authorized"] = True
        path.write_text(json.dumps(value), encoding="utf-8")
        self.fail_unchanged()

    def test_replay_of_no_longer_displayed_packet_refused(self):
        self.run_request()
        path = self.project / "research.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        value["displayed"] = None
        path.write_text(json.dumps(value), encoding="utf-8")
        self.fail_unchanged()

    def test_old_planning_reservation_is_not_duplicated_as_new_checked_intent(self):
        research_attempts.reserve_planned_attempt(
            self.project, proposal_id=self.packet["proposal_id"],
            proposal_sha256=self.packet["proposal_sha256"], request_id="attempt-1",
            case_id="reference", kind="initial",
        )
        self.fail_unchanged()


    def test_recomputed_checksum_cannot_turn_authority_flag_true(self):
        self.run_request()
        path = self.project / "research.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        record = value["proposals"][self.packet["proposal_id"]]["checked_start_simulation"]
        record["execution_authorized"] = True
        record["sha256"] = api._fingerprint({key: item for key, item in record.items()
                                             if key != "sha256"})
        path.write_text(json.dumps(value), encoding="utf-8")
        self.fail_unchanged()

    def test_copied_project_remains_read_only(self):
        original = self.project
        self.project = self.base / "copied"
        shutil.copytree(original, self.project)
        self.fail_unchanged()

    def test_resume_budget_is_taken_from_current_proposal_only(self):
        plan = proposal()
        plan["execution_budget"] = {"resume_limit": 1}
        self.stage(plan)
        self.permission = self.fixture_permission()
        self.run_request()
        for state in ("started", "completed"):
            research_attempts.record_planned_transition(
                self.project, proposal_id=self.packet["proposal_id"],
                proposal_sha256=self.packet["proposal_sha256"], request_id="attempt-1",
                state=state, reference="Synthetic process record",
            )
        self.permission.update(id="permission-2", attempt_id="attempt-2", kind="resume")
        self.request["request_id"] = "request-2"
        self.request["body"].update(attempt_id="attempt-2", kind="resume")
        result = self.run_request()
        self.assertTrue(result["simulation_new_intent"])
        self.assertEqual(result["usage"], {"initial": 1, "resume": 1, "retry": 0})
        self.assertFalse(result["execution_authorized"])

    def test_hashed_but_malformed_intent_is_refused(self):
        self.run_request()
        path = self.project / "research.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        record = value["proposals"][self.packet["proposal_id"]]["checked_start_simulation"]
        record["intents"]["attempt-1"]["permission_id"] = []
        record["sha256"] = api._fingerprint({key: item for key, item in record.items()
                                             if key != "sha256"})
        path.write_text(json.dumps(value), encoding="utf-8")
        self.fail_unchanged()


    def test_checked_and_replayed_requests_never_invoke_process_creation(self):
        with patch("subprocess.Popen", side_effect=AssertionError("unexpected process")) as popen:
            with patch.object(os, "system", side_effect=AssertionError("unexpected shell")) as system:
                with patch.object(os, "posix_spawn", side_effect=AssertionError("unexpected spawn"),
                                  create=True) as spawn:
                    with patch.object(os, "fork", side_effect=AssertionError("unexpected fork"),
                                      create=True) as fork:
                        self.assertTrue(self.run_request()["simulation_new_intent"])
                        self.assertFalse(self.run_request()["simulation_new_intent"])
                        self.permission["state"] = "pending"
                        self.fail_unchanged()
        for creator in (popen, system, spawn, fork):
            creator.assert_not_called()

    def test_request_capacity_refuses_extra_replay_ids_without_mutation(self):
        with patch.object(api, "_LIMIT", 1):
            self.run_request()
            self.assertFalse(self.run_request()["simulation_new_intent"])
            self.request["request_id"] = "request-2"
            self.fail_unchanged()
