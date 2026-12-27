"""Real OS children only write a canary, wait on stdin and exit; no calculations."""
import copy
import os
import select
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

from salmonpy import research_checkpoint_commit as commit
from salmonpy import research_os_writers as api
import test_research_checkpoint_commit as fixture_module

_CHILD = (
    "import sys\n"
    "with open(sys.argv[1], 'r+b') as stream:\n"
    "    stream.write(b'synthetic checkpoint payload')\n"
    "    stream.flush()\n"
    "    print('ready', flush=True)\n"
    "    sys.stdin.buffer.read(1)\n"
)


@unittest.skipUnless(sys.platform == "darwin", "Darwin process birth identity adapter")
class OSWriterTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture_module.CheckpointCommitTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.child = subprocess.Popen(
            [sys.executable, "-I", "-u", "-c", _CHILD, str(self.fixture.payload)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self.addCleanup(self.cleanup_child)
        ready, _, _ = select.select([self.child.stdout], [], [], 5)
        self.assertTrue(ready, "canary child did not become ready")
        self.assertEqual(self.child.stdout.readline(), b"ready\n")
        self.os_guard = api.RegisteredChildWriterGuard(attempt_id="attempt-1", scope_id="scope-1")
        self.addCleanup(self.os_guard.close)
        self.os_guard.register("writer-1", self.child)
        self.fixture.observation["writers"][0]["pid"] = self.child.pid
        self.fixture.guard.update(self.fixture.observation)

    def cleanup_child(self):
        if not self.child.stdin.closed:
            self.child.stdin.close()
        if self.child.returncode is None:
            self.child.wait(timeout=5)
        self.child.stdout.close()
        self.child.stderr.close()

    def observed_commit(self, **changes):
        return commit.commit_observed_checkpoint(
            self.fixture.source, self.fixture.store, writer_guard=self.fixture.guard,
            os_writer_guard=self.os_guard, **{**self.fixture.options, **changes},
        )

    def observed_read(self):
        return commit.read_observed_checkpoint(self.fixture.store, **self.fixture.options)

    def assert_no_commit(self):
        self.assertFalse((self.fixture.store / "receipts/seal-1.json").exists())
        with self.assertRaises((OSError, ValueError)):
            self.observed_read()

    def finish_owned(self):
        if not self.child.stdin.closed:
            self.child.stdin.close()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            observed = self.os_guard.observe()
            states = [item["state"] for item in observed["writers"]]
            if states == ["exited"]:
                return observed
            if states != ["running"]:
                self.fail("OS writer did not produce a matching exit: " + repr(observed))
            threading.Event().wait(0.005)
        self.fail("OS writer exit observation timed out")

    def test_actual_running_writer_blocks_byte_and_checkpoint_commit(self):
        self.os_guard.close_admission()
        observed = self.os_guard.observe()
        self.assertEqual(observed["writers"][0]["state"], "running")
        with self.assertRaises(ValueError):
            self.observed_commit()
        self.assert_no_commit()

    def test_kernel_observed_exit_allows_validation_but_never_real_restart(self):
        self.os_guard.close_admission()
        observed = self.finish_owned()
        self.assertEqual(observed["writers"][0]["exit_code"], 0)
        self.assertEqual(observed["writers"][0]["identity"]["pid"], self.child.pid)
        result = self.observed_commit()
        self.assertTrue(result["registered_os_writer_exits_checked"])
        self.assertFalse(result["whole_writer_scope_verified"])
        self.assertFalse(result["restart_registered"])
        self.assertFalse(result["execution_authorized"])
        self.assertFalse(result["human_source_verified"])
        self.assertFalse(self.observed_read()["simulation_new_candidate"])

    def test_admission_must_be_closed_even_after_actual_exit(self):
        self.finish_owned()
        with self.assertRaises(ValueError):
            self.observed_commit()
        self.assert_no_commit()
        self.os_guard.close_admission()
        self.assertTrue(self.observed_commit()["registered_os_writer_exits_checked"])

    def test_query_failure_blocks_commit_instead_of_assuming_pid_absence(self):
        self.os_guard.close_admission()
        with patch.object(self.os_guard, "_events", side_effect=OSError("unavailable")):
            with self.assertRaises(ValueError):
                self.observed_commit()
        self.assert_no_commit()
        self.assertEqual(self.os_guard.observe()["writers"][0]["state"], "unknown")

    def test_kernel_wait_failure_blocks_commit(self):
        self.os_guard.close_admission()
        self.child.stdin.close()
        deadline = time.monotonic() + 5
        events = []
        while not events and time.monotonic() < deadline:
            events = self.os_guard._events()
            if not events:
                threading.Event().wait(0.005)
        self.assertTrue(events)
        with patch.object(self.os_guard, "_events", return_value=events):
            with patch.object(api.os, "waitpid", side_effect=PermissionError("denied")):
                with self.assertRaises(ValueError):
                    self.observed_commit()
        self.assert_no_commit()

    def test_changed_birth_identity_is_refused_during_registration(self):
        guard = api.RegisteredChildWriterGuard(attempt_id="attempt-2", scope_id="scope-2")
        self.addCleanup(guard.close)
        identity = api._process_identity(self.child.pid)
        other = {**identity, "start_usec": (identity["start_usec"] + 1) % 1000000}
        with patch.object(api, "_process_identity", side_effect=[identity, other]):
            with self.assertRaisesRegex(ValueError, "registration failed"):
                guard.register("writer-1", self.child)
        self.assert_no_commit()

    def test_externally_reaped_child_is_unknown_not_cached_returncode_proof(self):
        self.child.stdin.close()
        self.child.wait(timeout=5)
        self.os_guard.close_admission()
        self.assertEqual(self.child.returncode, 0)
        with self.assertRaises(ValueError):
            self.observed_commit()
        self.assert_no_commit()

    def test_forged_popen_returncode_does_not_hide_running_os_writer(self):
        self.os_guard.close_admission()
        self.child.returncode = 0
        try:
            with self.assertRaises(ValueError):
                self.observed_commit()
            self.assert_no_commit()
        finally:
            self.child.returncode = None

    def test_new_or_duplicate_writer_registration_is_refused(self):
        with self.assertRaises(ValueError):
            self.os_guard.register("writer-1", self.child)
        with self.assertRaises(ValueError):
            self.os_guard.register("writer-2", self.child)
        self.os_guard.close_admission()
        with self.assertRaises(ValueError):
            self.os_guard.register("writer-2", self.child)

    def test_registered_os_writer_set_must_match_modeled_writer_set(self):
        self.os_guard.close_admission()
        self.finish_owned()
        self.fixture.observation["writers"][0]["pid"] += 1
        self.fixture.guard.update(self.fixture.observation)
        with self.assertRaisesRegex(ValueError, "writer set"):
            self.observed_commit()
        self.assert_no_commit()

    def test_barrier_prevents_registry_updates_during_save(self):
        self.os_guard.close_admission()
        self.finish_owned()
        validate = commit._validate_checkpoint
        def held(*args):
            with self.assertRaisesRegex(ValueError, "barrier"):
                self.os_guard.close_admission()
            return validate(*args)
        with patch.object(commit, "_validate_checkpoint", side_effect=held):
            self.observed_commit()

    def test_historical_replay_does_not_query_reused_or_missing_pid(self):
        self.os_guard.close_admission()
        self.finish_owned()
        self.observed_commit()
        with patch.object(api, "_process_identity", side_effect=AssertionError("unexpected PID query")):
            with patch.object(api.os, "waitpid", side_effect=AssertionError("unexpected wait")):
                self.assertFalse(self.observed_commit()["simulation_new_candidate"])
                self.observed_read()

    def test_synthetic_candidate_is_not_upgraded_to_os_observed_candidate(self):
        self.fixture.commit()
        self.os_guard.close_admission()
        self.finish_owned()
        with self.assertRaises(ValueError):
            self.observed_commit()
        with self.assertRaises(ValueError):
            self.observed_read()

    def test_parent_change_or_pid_change_is_not_accepted(self):
        self.os_guard.close_admission()
        with patch.object(api.os, "getpid", return_value=-1):
            with self.assertRaises(ValueError):
                self.observed_commit()
        original = self.child.pid
        self.child.pid += 1
        try:
            with self.assertRaises(ValueError):
                self.observed_commit()
        finally:
            self.child.pid = original
        self.assert_no_commit()

    def test_unknown_wait_result_blocks_commit(self):
        self.os_guard.close_admission()
        event = api.select.kevent(
            self.child.pid, filter=api.select.KQ_FILTER_PROC,
            fflags=api.select.KQ_NOTE_EXIT, udata=1,
        )
        with patch.object(self.os_guard, "_events", return_value=[event]):
            with patch.object(api.os, "waitpid", return_value=(self.child.pid + 1, 0)):
                with self.assertRaises(ValueError):
                    self.observed_commit()
        self.assert_no_commit()

    def test_observation_receipt_cannot_claim_complete_os_writer_scope(self):
        self.os_guard.close_admission()
        receipt = self.finish_owned()
        receipt["whole_writer_scope_verified"] = True
        with self.assertRaises(ValueError):
            api.validate_exit_observation(receipt, "attempt-1")


    def test_closed_watch_is_unknown_and_cannot_confirm_a_running_writer(self):
        self.os_guard.close_admission()
        self.os_guard.close()
        with self.assertRaises(ValueError):
            self.observed_commit()
        self.assert_no_commit()

    def test_wrong_kernel_watch_token_is_rejected_before_wait(self):
        self.os_guard.close_admission()
        event = api.select.kevent(self.child.pid, filter=api.select.KQ_FILTER_PROC,
                                  fflags=api.select.KQ_NOTE_EXIT, udata=999)
        with patch.object(self.os_guard, "_events", return_value=[event]):
            with patch.object(api.os, "waitpid") as wait:
                with self.assertRaises(ValueError):
                    self.observed_commit()
                wait.assert_not_called()
        self.assert_no_commit()

    def test_untracked_fork_event_blocks_commit_even_with_exit_event(self):
        self.os_guard.close_admission()
        event = api.select.kevent(self.child.pid, filter=api.select.KQ_FILTER_PROC,
                                  fflags=api.select.KQ_NOTE_FORK | api.select.KQ_NOTE_EXIT,
                                  udata=1)
        with patch.object(self.os_guard, "_events", return_value=[event]):
            with patch.object(api.os, "waitpid") as wait:
                with self.assertRaises(ValueError):
                    self.observed_commit()
                wait.assert_not_called()
        self.assert_no_commit()

    def test_validation_failure_after_actual_exit_does_not_consume_os_proof_twice(self):
        self.os_guard.close_admission()
        self.finish_owned()
        with patch.object(commit, "_validate_checkpoint", side_effect=OSError("synthetic read failure")):
            with self.assertRaises(OSError):
                self.observed_commit()
        self.assertFalse((self.fixture.store / "checkpoint-candidates/seal-1.json").exists())
        with patch.object(api.os, "waitpid", side_effect=AssertionError("unexpected second reap")):
            result = self.observed_commit()
        self.assertTrue(result["registered_os_writer_exits_checked"])
        self.assertFalse(result["restart_registered"])


    def additional_writer(self):
        child = subprocess.Popen(
            [sys.executable, "-I", "-u", "-c", _CHILD, str(self.fixture.payload)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        def cleanup():
            if not child.stdin.closed:
                child.stdin.close()
            if child.returncode is None:
                child.wait(timeout=5)
            child.stdout.close()
            child.stderr.close()
        self.addCleanup(cleanup)
        ready, _, _ = select.select([child.stdout], [], [], 5)
        self.assertTrue(ready)
        self.assertEqual(child.stdout.readline(), b"ready\n")
        self.os_guard.register("writer-2", child)
        self.fixture.observation["writers"].append({
            "writer_id": "writer-2",
            "pid": child.pid,
            "start_time_ns": 2,
            "state": "exited",
            "exit_code": 0,
        })
        self.fixture.guard.update(self.fixture.observation)
        return child

    def wait_states(self, expected):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            observed = self.os_guard.observe()
            states = [item["state"] for item in observed["writers"]]
            if states == expected:
                return observed
            self.assertTrue(all(state in ("running", "exited") for state in states), repr(observed))
            threading.Event().wait(0.005)
        self.fail("registered writer states did not match " + repr(expected))

    def test_all_registered_writers_must_exit_before_commit(self):
        second = self.additional_writer()
        self.os_guard.close_admission()
        self.child.stdin.close()
        first_exit = self.wait_states(["exited", "running"])
        self.assertEqual(first_exit["writers"][0]["exit_code"], 0)
        with self.assertRaises(ValueError):
            self.observed_commit()
        self.assert_no_commit()
        second.stdin.close()
        all_exits = self.wait_states(["exited", "exited"])
        self.assertEqual([item["exit_code"] for item in all_exits["writers"]], [0, 0])
        result = self.observed_commit()
        self.assertEqual(len(result["record"]["os_writer_exits"]["writers"]), 2)
        self.assertFalse(result["whole_writer_scope_verified"])
        self.assertFalse(result["restart_registered"])

    def test_unknown_second_writer_blocks_commit_after_first_writer_exit(self):
        self.additional_writer()
        self.os_guard.close_admission()
        self.child.stdin.close()
        self.wait_states(["exited", "running"])
        with patch.object(self.os_guard, "_events", side_effect=OSError("synthetic watcher failure")):
            with self.assertRaises(ValueError):
                self.observed_commit()
        states = [item["state"] for item in self.os_guard.observe()["writers"]]
        self.assertEqual(states, ["exited", "unknown"])
        self.assert_no_commit()


_FORK_PARENT = (
    "import subprocess, sys\n"
    "print('parent-ready', flush=True)\n"
    "if sys.stdin.buffer.readline() != b'spawn\\n':\n"
    "    sys.exit(0)\n"
    "child = subprocess.Popen([sys.executable, '-I', '-u', '-c', sys.argv[2], sys.argv[1]], "
    "stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)\n"
    "try:\n"
    "    assert child.stdout.readline() == b'ready\\n'\n"
    "    print('spawned', child.pid, flush=True)\n"
    "    sys.stdin.buffer.read(1)\n"
    "finally:\n"
    "    child.stdin.close()\n"
    "    child.wait(timeout=5)\n"
    "    child.stdout.close()\n"
    "    child.stderr.close()\n"
)


@unittest.skipUnless(sys.platform == "darwin", "Darwin native fork notification")
class ActualDescendantTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture_module.CheckpointCommitTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.parent = subprocess.Popen(
            [sys.executable, "-I", "-u", "-c", _FORK_PARENT, str(self.fixture.payload), _CHILD],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self.addCleanup(self.cleanup_parent)
        ready, _, _ = select.select([self.parent.stdout], [], [], 5)
        self.assertTrue(ready)
        self.assertEqual(self.parent.stdout.readline(), b"parent-ready\n")
        self.guard = api.RegisteredChildWriterGuard(attempt_id="attempt-1", scope_id="scope-1")
        self.addCleanup(self.guard.close)
        self.guard.register("writer-1", self.parent)
        self.guard.close_admission()
        self.fixture.observation["writers"][0]["pid"] = self.parent.pid
        self.fixture.guard.update(self.fixture.observation)

    def cleanup_parent(self):
        if not self.parent.stdin.closed:
            self.parent.stdin.close()
        if self.parent.returncode is None:
            self.parent.wait(timeout=5)
        self.parent.stdout.close()
        self.parent.stderr.close()

    def spawn_descendant(self):
        self.parent.stdin.write(b"spawn\n")
        self.parent.stdin.flush()
        ready, _, _ = select.select([self.parent.stdout], [], [], 5)
        self.assertTrue(ready)
        line = self.parent.stdout.readline()
        self.assertTrue(line.startswith(b"spawned "), line)
        self.descendant_pid = int(line.split()[1])
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            observation = self.guard.observe()
            if observation["writers"][0]["state"] == "untracked_descendant":
                return observation
            threading.Event().wait(0.005)
        self.fail("native fork event was not observed")

    def commit(self):
        return commit.commit_observed_checkpoint(
            self.fixture.source, self.fixture.store, writer_guard=self.fixture.guard,
            os_writer_guard=self.guard, **self.fixture.options,
        )

    def assert_unavailable(self):
        self.assertFalse((self.fixture.store / "receipts/seal-1.json").exists())
        with self.assertRaises((OSError, ValueError)):
            commit.read_observed_checkpoint(self.fixture.store, **self.fixture.options)

    def test_actual_unregistered_descendant_blocks_commit(self):
        observation = self.spawn_descendant()
        self.assertEqual(observation["writers"][0]["state"], "untracked_descendant")
        self.assertEqual(api._process_identity(self.descendant_pid)["parent_pid"], self.parent.pid)
        with self.assertRaises(ValueError):
            self.commit()
        self.assert_unavailable()

    def test_later_parent_exit_does_not_erase_unknown_descendant_history(self):
        self.spawn_descendant()
        self.parent.stdin.close()
        self.parent.wait(timeout=5)
        self.assertEqual(self.parent.returncode, 0)
        self.assertEqual(self.guard.observe()["writers"][0]["state"], "untracked_descendant")
        with self.assertRaises(ValueError):
            self.commit()
        self.assert_unavailable()
