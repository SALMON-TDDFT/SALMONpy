"""Synthetic startup and exit events. No child processes or solver calls."""
from contextlib import ExitStack
import os
import select
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from salmonpy import research_os_writers as api
from salmonpy import research_hse_supervision as hse
from salmonpy.errors import InputError


class LeafStart(unittest.TestCase):
    def setUp(self):
        guard = self.guard = api.RegisteredChildWriterGuard.__new__(api.RegisteredChildWriterGuard)
        guard._lock = threading.Lock()
        guard._owner_pid, guard._owner_uid = os.getpid(), os.getuid()
        guard._attempt, guard._scope, guard._host = "attempt", "scope", "host"
        guard._generation, guard._closed = 2, True
        guard._queue = object()
        self.child = NS(pid=12345)
        self.identity = dict(pid=self.child.pid, uid=os.getuid(), parent_pid=os.getpid(),
                             start_sec=100, start_usec=4)
        self.entry = dict(child=self.child, pid=self.child.pid, identity=self.identity, watch_token=1,
                          registration_id="registration", state="unobserved", wait_status=None,
                          exit_code=None, exit_watch_observed=False)
        guard._writers = {"worker": self.entry}
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.events = stack.enter_context(patch.object(guard, "_events", return_value=[]))
        stack.enter_context(patch.object(hse, "_process_identity", return_value=self.identity))
        self.identify = stack.enter_context(patch.object(api, "_process_identity", return_value=self.identity))
        self.query_children = api._has_live_children
        self.snapshot = stack.enter_context(patch.object(api, "_has_live_children", return_value=False))

    def ticket(self):
        return hse.startup_ticket(self.guard, self.child, "worker")

    def rejected(self, state):
        with self.assertRaises(InputError):
            self.ticket()
        self.assertEqual(self.entry["state"], state)
        self.snapshot.side_effect = None
        self.snapshot.return_value = False
        with self.assertRaises(InputError):
            self.ticket()
        with self.assertRaises(InputError):
            with self.guard.hold("attempt"):
                self.fail("incomplete writer evidence accepted")

    def test_clean_snapshot_once(self):
        self.assertEqual(self.ticket()["identity"], self.identity)
        self.assertEqual(self.identify.call_count, 2)
        with self.assertRaises(InputError):
            self.ticket()
        self.snapshot.assert_called_once_with(self.child.pid)
        self.assertFalse(self.guard.observe()["whole_writer_scope_verified"])

    def test_preexisting_child(self):
        self.snapshot.return_value = True
        self.rejected("untracked_descendant")

    def test_unknown_snapshot(self):
        self.snapshot.side_effect = InputError("unavailable")
        self.rejected("unknown")

    def test_pid_reuse_during_snapshot(self):
        self.identify.side_effect = [self.identity, dict(self.identity, start_usec=5)]
        self.rejected("identity_mismatch")

    @unittest.skipUnless(hasattr(select, "KQ_NOTE_FORK"), "Darwin event constants")
    def test_fork_during_snapshot(self):
        event = NS(ident=self.child.pid, filter=select.KQ_FILTER_PROC, udata=1,
                   flags=0, fflags=select.KQ_NOTE_FORK)
        self.events.side_effect = [[], [event], [], []]
        self.rejected("untracked_descendant")

    def test_observer_failure_during_snapshot(self):
        self.events.side_effect = [[], OSError("observation interrupted"), [], []]
        self.rejected("unknown")

    def test_different_handle_same_pid(self):
        with self.assertRaises(InputError):
            hse.startup_ticket(self.guard, NS(pid=self.child.pid), "worker")
        self.snapshot.assert_not_called()

    def test_launcher_and_mpi_ranks_missing_from_exit_receipt(self):
        from salmonpy.research_checkpoint_commit import _bind_os_exits
        self.ticket()
        self.entry.update(state="exited", wait_status=0, exit_code=0, exit_watch_observed=True)
        receipt = self.guard.observe()
        api.validate_exit_observation(receipt, "attempt")
        for writer_id in ("external-launcher", "mpi-rank-1", "detached-writer"):
            inventory = dict(scope_id="scope", writers=[
                dict(writer_id="worker", pid=self.child.pid),
                dict(writer_id=writer_id, pid=54321)])
            with self.subTest(writer_id=writer_id), self.assertRaisesRegex(InputError, "writer set"):
                _bind_os_exits(receipt, inventory, "attempt")
        self.assertFalse(receipt["whole_writer_scope_verified"])

    def test_snapshot_api_error_is_not_empty(self):
        with patch.object(api.ctypes, "CDLL") as library:
            query = library.return_value.proc_listchildpids
            query.return_value = -1
            with self.assertRaises(InputError):
                self.query_children(self.child.pid)
            query.return_value = 0
            self.assertFalse(self.query_children(self.child.pid))
            query.return_value = 1
            self.assertTrue(self.query_children(self.child.pid))
