"""Synthetic index/writer lifecycle; no solver, process control, GS or restore."""
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from salmonpy import research_checkpoint_commit as api
from salmonpy import research_sealing as sealing
from salmonpy.checkpointing import save_checkpoint_bundle


@unittest.skipUnless(sealing._SUPPORTED, "POSIX byte sealing")
class CheckpointCommitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.source = self.root / "source"
        self.store = self.root / "store"
        self.source.mkdir()
        self.store.mkdir()
        self.payload = self.source / "state.bin"
        self.payload.write_bytes(b"synthetic checkpoint payload")
        self.history = {
            "schema": "salmonpy.field-substeps-history/1",
            "step": 3,
            "field_steps": 4,
            "field_dt": 0.01,
            "electronic_dt": 0.04,
            "current_policy": "linear-extrapolation",
            "field_owner": True,
            "J_accepted": [[0.0, 0.0, 0.0]],
            "J_preceding": [[0.0, 0.0, 0.0]],
            "initial_E": [[0.0, 0.0, 0.0]],
            "current_rows": [0],
        }
        saved = save_checkpoint_bundle(self.source / "index", history=self.history,
                                       checkpoints={"field": self.payload})
        self.checkpoint = {
            "kind": "coupled-index-serial",
            "directory": "index",
            "manifest_sha256": saved["manifest_sha256"],
            "step": 3,
            "field_step": 12,
        }
        self.options = {
            "attempt_id": "attempt-1",
            "seal_id": "seal-1",
            "request_sha256": "a" * 64,
            "names": ["index/index.json", "state.bin"],
            "checkpoint": self.checkpoint,
            "max_bytes": 65536,
        }
        self.observation = {
            "mode": "simulation_only",
            "attempt_id": "attempt-1",
            "scope_id": "scope-1",
            "generation": 1,
            "admission_closed": True,
            "inventory_complete": True,
            "writers": [{"writer_id": "writer-1", "pid": 123,
                         "start_time_ns": 1, "state": "exited", "exit_code": 0}],
        }
        self.guard = api.SimulatedWriterGuard(self.observation)

    def commit(self, **overrides):
        options = {**self.options, **overrides}
        return api.simulate_checkpoint_commit(self.source, self.store,
                                              writer_guard=self.guard, **options)

    def read(self, **overrides):
        return api.read_simulated_checkpoint(self.store, **{**self.options, **overrides})

    def assert_unavailable(self):
        with self.assertRaises((ValueError, OSError)):
            self.read()
        self.assertFalse((self.store / "checkpoint-candidates/seal-1.json").exists())

    def rewrite_index(self, mutate):
        path = self.source / "index/index.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        mutate(data)
        path.write_text(json.dumps(data), encoding="utf-8")
        self.checkpoint["manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    def test_writer_guard_index_validation_and_candidate_commit_are_connected(self):
        result = self.commit()
        self.assertTrue(result["simulation_candidate_available"])
        self.assertTrue(result["simulation_new_candidate"])
        self.assertEqual(result["record"]["validation"]["step"], 3)
        self.assertEqual(result["record"]["validation"]["field_step"], 12)
        self.assertFalse(result["restart_registered"])
        self.assertFalse(result["execution_authorized"])
        self.assertFalse(result["human_source_verified"])
        self.assertFalse(result["solver_started"])
        self.assertIn("real_supervisor_and_writer_quiescence", result["not_checked"])
        self.assertFalse(self.read()["simulation_new_candidate"])

    def test_all_writer_states_and_inventory_must_be_known_closed(self):
        for key, value in (("admission_closed", False), ("inventory_complete", False),
                           ("mode", "observer_probe"), ("writers", []),
                           ("attempt_id", "other")):
            record = copy.deepcopy(self.observation)
            record[key] = value
            self.guard.update(record)
            with self.assertRaises(ValueError):
                self.commit()
            self.assert_unavailable()
        for state in ("running", "unknown", "inaccessible", "pid_reused"):
            record = copy.deepcopy(self.observation)
            record["writers"][0]["state"] = state
            self.guard.update(record)
            with self.assertRaises(ValueError):
                self.commit()
            self.assert_unavailable()
        self.assertFalse((self.store / "receipts/seal-1.json").exists())

    def test_duplicate_or_malformed_writer_identity_is_refused(self):
        for change in ("duplicate", "pid", "exit_code"):
            record = copy.deepcopy(self.observation)
            if change == "duplicate":
                record["writers"].append(copy.deepcopy(record["writers"][0]))
            else:
                record["writers"][0][change] = True
            self.guard.update(record)
            with self.assertRaises(ValueError):
                self.commit()
            self.assert_unavailable()

    def test_writer_admission_cannot_change_during_validation(self):
        validate = api._validate_checkpoint
        def under_barrier(*args):
            with self.assertRaisesRegex(ValueError, "barrier"):
                self.guard.update(self.observation)
            return validate(*args)
        with patch.object(api, "_validate_checkpoint", side_effect=under_barrier):
            self.commit()
        self.guard.update(self.observation)

    def test_bytes_only_are_never_a_checkpoint_candidate(self):
        sealing.seal_artifacts(self.source, self.store, **{
            key: value for key, value in self.options.items() if key != "checkpoint"
        })
        self.assert_unavailable()
        self.assertTrue(self.commit()["simulation_new_candidate"])

    def test_checkpoint_payload_checksum_failure_leaves_only_bytes(self):
        self.payload.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.commit()
        self.assertTrue((self.store / "receipts/seal-1.json").exists())
        self.assert_unavailable()
        with self.assertRaises(ValueError):
            self.commit()
        self.assert_unavailable()

    def test_checkpoint_history_checksum_failure_is_not_published(self):
        self.rewrite_index(lambda data: data["entries"][0]["history"].update(step=4))
        with self.assertRaisesRegex(ValueError, "history checksum"):
            self.commit()
        self.assert_unavailable()

    def test_expected_electronic_and_field_steps_are_checked(self):
        for key in ("step", "field_step"):
            old = self.checkpoint[key]
            self.checkpoint[key] += 1
            with self.assertRaisesRegex(ValueError, "step binding"):
                self.commit(seal_id="bad-" + key)
            self.assert_unavailable()
            self.checkpoint[key] = old
        self.assertTrue(self.commit()["simulation_candidate_available"])

    def test_index_hash_must_match_external_binding(self):
        self.checkpoint["manifest_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "expected manifest"):
            self.commit()
        self.assert_unavailable()

    def test_external_payload_reference_refused_before_existing_reader(self):
        self.rewrite_index(lambda data: data["entries"][0]["files"]["field"].update(
            path="../../outside.bin"))
        with patch("salmonpy.checkpointing.read_checkpoint_bundle") as reader:
            with self.assertRaisesRegex(ValueError, "outside sealed"):
                self.commit()
            reader.assert_not_called()
        self.assert_unavailable()

    def test_multi_rank_index_is_explicitly_unsupported_not_silently_serialized(self):
        self.rewrite_index(lambda data: data.update(ranks=2))
        with self.assertRaisesRegex(ValueError, "no MPI fallback"):
            self.commit()
        self.assert_unavailable()

    def test_validator_exception_does_not_make_bytes_restartable(self):
        with patch.object(api, "_validate_checkpoint", side_effect=OSError("synthetic read failure")):
            with self.assertRaises(OSError):
                self.commit()
        self.assert_unavailable()
        self.assertTrue(self.commit()["simulation_new_candidate"])

    def test_copy_failure_does_not_publish_candidate(self):
        with patch.object(sealing, "seal_artifacts", side_effect=OSError("synthetic copy failure")):
            with self.assertRaises(OSError):
                self.commit()
        self.assert_unavailable()

    def test_pending_candidate_write_failure_keeps_candidate_unavailable(self):
        write = sealing._write
        def fail(root, name, data):
            if name == "seal-1.pending" and b'writer_observation' in data:
                write(root, name, data)
                raise OSError("synthetic interrupted candidate write")
            return write(root, name, data)
        with patch.object(sealing, "_write", side_effect=fail):
            with self.assertRaises(OSError):
                self.commit()
        self.assert_unavailable()
        self.assertTrue((self.store / "checkpoint-candidates/seal-1.pending").exists())
        with self.assertRaises(OSError):
            self.commit()
        self.assert_unavailable()

    def test_candidate_rename_failure_does_not_register_pending_data(self):
        rename = api.os.rename
        def fail(source, destination, **kwargs):
            candidate = self.store / "checkpoint-candidates"
            if candidate.exists() and os.fstat(kwargs["dst_dir_fd"]).st_ino == candidate.stat().st_ino:
                raise OSError("synthetic candidate rename failure")
            return rename(source, destination, **kwargs)
        with patch.object(api.os, "rename", side_effect=fail):
            with self.assertRaises(OSError):
                self.commit()
        self.assert_unavailable()

    def test_final_sync_uncertainty_is_explicitly_rechecked_without_recopy(self):
        sync = sealing._sync
        def fail(fd):
            if ((self.store / "checkpoint-candidates/seal-1.json").exists()
                    and os.fstat(fd).st_ino == (self.store / "checkpoint-candidates").stat().st_ino):
                raise OSError("synthetic candidate final sync failure")
            return sync(fd)
        with patch.object(sealing, "_sync", side_effect=fail):
            with self.assertRaises(OSError):
                self.commit()
        with patch.object(sealing, "seal_artifacts", side_effect=AssertionError("unexpected recopy")):
            result = self.commit()
        self.assertFalse(result["simulation_new_candidate"])
        self.assertFalse(result["restart_registered"])

    def test_committed_replay_uses_original_copy_not_later_source_or_writer_state(self):
        first = self.commit()
        self.payload.write_bytes(b"later source")
        running = copy.deepcopy(self.observation)
        running["writers"][0]["state"] = "running"
        self.guard.update(running)
        replay = self.commit()
        self.assertEqual(replay["record"], first["record"])
        self.assertFalse(replay["simulation_new_candidate"])

    def test_replay_different_scope_is_refused(self):
        self.commit()
        for changed in ({"attempt_id": "other"}, {"request_sha256": "b" * 64},
                        {"checkpoint": {**self.checkpoint, "step": 4}}):
            with self.assertRaises(ValueError):
                self.commit(**changed)

    def test_tampered_candidate_or_sealed_payload_is_refused(self):
        self.commit()
        candidate = self.store / "checkpoint-candidates/seal-1.json"
        original = candidate.read_bytes()
        candidate.write_text('{"approved":true}', encoding="utf-8")
        with self.assertRaises(ValueError):
            self.read()
        candidate.write_bytes(original)
        (self.store / "sealed/seal-1/state.bin").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.read()

    def test_failed_new_candidate_preserves_old_committed_checkpoint(self):
        first = self.commit()
        self.payload.write_bytes(b"bad new checkpoint")
        with self.assertRaises(ValueError):
            self.commit(seal_id="seal-2")
        self.assertEqual(self.read()["record"], first["record"])
        with self.assertRaises((ValueError, OSError)):
            self.read(seal_id="seal-2")

    def test_returned_observation_and_record_are_detached(self):
        result = self.commit()
        result["record"]["writer_observation"]["writers"].clear()
        self.assertTrue(self.read()["record"]["writer_observation"]["writers"])

    def test_guard_does_not_stop_processes_or_allow_overlapping_holds(self):
        with patch("os.kill", side_effect=AssertionError("unexpected process control")) as kill:
            with self.guard.hold("attempt-1"):
                with self.assertRaisesRegex(ValueError, "barrier"):
                    self.commit()
            self.assertTrue(self.commit()["simulation_new_candidate"])
            kill.assert_not_called()

    def test_boolean_counters_and_unknown_checkpoint_kind_are_refused(self):
        for value in ({**self.checkpoint, "step": True},
                      {**self.checkpoint, "kind": "custom-python"},
                      {**self.checkpoint, "directory": "../escape"}):
            with self.assertRaises(ValueError):
                self.commit(checkpoint=value)
            self.assert_unavailable()


    def test_malformed_directory_and_missing_history_fail_without_candidate(self):
        with self.assertRaises(ValueError):
            self.commit(checkpoint={**self.checkpoint, "directory": None})
        self.rewrite_index(lambda data: data["entries"][0].pop("history"))
        with self.assertRaisesRegex(ValueError, "preflight failed"):
            self.commit()
        self.assert_unavailable()

    def test_wrong_guard_type_cannot_promote_supplied_exit_flags(self):
        self.guard = self.observation
        with self.assertRaisesRegex(ValueError, "simulated writer guard"):
            self.commit()
        self.assert_unavailable()

    def test_concurrent_commit_or_retry_creates_only_one_candidate(self):
        def request(unused):
            try:
                return self.commit()
            except ValueError as error:
                self.assertTrue("busy" in str(error) or "barrier" in str(error))
                return None
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [value for value in pool.map(request, range(2)) if value is not None]
        self.assertTrue(results)
        self.assertEqual(sum(value["simulation_new_candidate"] for value in results), 1)
        self.assertFalse(self.commit()["simulation_new_candidate"])
        self.assertTrue((self.store / "checkpoint-candidates/seal-1.json").is_file())
        self.assertEqual(len(list((self.store / "sealed").iterdir())), 1)

    def test_process_creation_is_not_invoked_during_commit_replay_or_refusal(self):
        with patch("subprocess.Popen", side_effect=AssertionError("unexpected process")) as popen:
            with patch.object(os, "posix_spawn", side_effect=AssertionError("unexpected spawn"),
                              create=True) as spawn:
                with patch.object(os, "fork", side_effect=AssertionError("unexpected fork"),
                                  create=True) as fork:
                    self.commit()
                    self.read()
                    with self.assertRaises(ValueError):
                        self.commit(request_sha256="b" * 64)
        for creator in (popen, spawn, fork):
            creator.assert_not_called()


    def test_failed_commit_cannot_change_checkpoint_scope_under_same_seal_id(self):
        self.checkpoint["step"] = 4
        with self.assertRaises(ValueError):
            self.commit()
        self.checkpoint["step"] = 3
        with self.assertRaisesRegex(ValueError, "intent"):
            self.commit()
        self.assert_unavailable()
        self.assertTrue(self.commit(seal_id="seal-2")["simulation_candidate_available"])

    def test_failed_commit_cannot_change_writer_generation_on_replay(self):
        with patch.object(sealing, "seal_artifacts", side_effect=OSError("synthetic copy failure")):
            with self.assertRaises(OSError):
                self.commit()
        changed = copy.deepcopy(self.observation)
        changed["generation"] += 1
        self.guard.update(changed)
        with self.assertRaisesRegex(ValueError, "intent"):
            self.commit()
        self.assert_unavailable()


    def test_failed_save_cannot_expand_capacity_under_the_same_intent(self):
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.commit(max_bytes=1)
        with self.assertRaisesRegex(ValueError, "intent"):
            self.commit()
        self.assert_unavailable()
        self.assertTrue(self.commit(seal_id="seal-2")["simulation_candidate_available"])

    def test_committed_candidate_requires_its_original_save_intent(self):
        self.commit()
        intent = self.store / "checkpoint-candidates/seal-1.intent.json"
        intent.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "intent"):
            self.read()


    def test_initial_candidate_directory_sync_failure_closes_open_descriptor(self):
        child = sealing._child
        sync = sealing._sync
        opened = []
        def remember(parent, name, **kwargs):
            fd = child(parent, name, **kwargs)
            if name == "checkpoint-candidates":
                opened.append(fd)
            return fd
        def fail(fd):
            if opened:
                raise OSError("synthetic candidate-root sync failure")
            return sync(fd)
        with patch.object(sealing, "_child", side_effect=remember):
            with patch.object(sealing, "_sync", side_effect=fail):
                with self.assertRaises(OSError):
                    self.commit()
        self.assertTrue(opened)
        for descriptor in opened:
            with self.assertRaises(OSError):
                os.fstat(descriptor)
        self.assert_unavailable()
