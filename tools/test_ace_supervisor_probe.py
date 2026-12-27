"""No subprocess: test the probe protocol and mock worker in this interpreter."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ace_supervisor_probe import diagnose
from salmonpy import research_hse_supervision as api
from salmonpy._hse_quarantine import _quarantine, _supervision_required
from salmonpy.errors import InputError


class SupervisorProbe(unittest.TestCase):
    def setUp(self):
        identity = dict(pid=os.getpid(), parent_pid=os.getppid(), uid=os.getuid(),
                        start_sec=1, start_usec=0)
        self.ticket = dict(attempt_id="attempt", scope_id="scope", writer_id="probe",
                           generation=2, registration_id="registration", identity=identity)
        self.args = dict(attempt_id="attempt", scope_id="scope", writer_id="probe")
        self.entry = dict(writer_id="probe", pid=os.getpid(), registration_id="registration",
                          identity=identity, watch_token=1, exit_watch_observed=True,
                          state="exited", exit_code=0, wait_status=0)
        self.receipt = dict(mode="os_registered_child_exits", attempt_id="attempt", scope_id="scope",
                            generation=2, owner_pid=os.getppid(), owner_uid=os.getuid(), host="mock",
                            admission_closed=True, writers=[self.entry], whole_writer_scope_verified=False)
        identity_patch = patch.object(api, "_process_identity", return_value=identity)
        self.identity = identity_patch.start()
        self.addCleanup(identity_patch.stop)

    def test_mock_worker_rejects_before_native(self):
        with patch.dict(_quarantine._held, clear=True):
            result = diagnose(self.ticket, "attempt", "scope", "probe")
            self.assertFalse(result["native_attempted"])
            self.assertEqual(len(result["rejections"]), 2)
            self.assertIn("unmanaged allocation rejected", result["diagnostic"]["reason"])
            self.assertFalse(_supervision_required())
        api.verify_completion(self.ticket, self.receipt)

    def test_bad_startup(self):
        for key, value in (("scope_id", "other"), ("attempt_id", "other"), ("writer_id", "other"),
                           ("identity", {}), ("generation", 3), ("registration_id", "")):
            with self.subTest(key=key), self.assertRaises(InputError):
                with api.supervised_child(dict(self.ticket, **{key: value}), **self.args):
                    self.fail("invalid ticket accepted")

    def test_registration_barrier(self):
        identity = dict(self.entry["identity"], parent_pid=os.getpid(), pid=12345)
        self.identity.return_value = identity
        running = dict(self.entry, state="running", exit_watch_observed=False, identity=identity, pid=12345)
        observation = dict(self.receipt, owner_pid=os.getpid(), writers=[running])
        guard = SimpleNamespace(observe=lambda: observation, check_leaf_start=Mock())
        child = SimpleNamespace(pid=12345)
        self.assertEqual(api.startup_ticket(guard, child, "probe"), dict(self.ticket, identity=identity))
        guard.check_leaf_start.assert_called_once_with("probe", child)
        guard.check_leaf_start.side_effect = InputError("unregistered child")
        with self.assertRaisesRegex(InputError, "unregistered child"):
            api.startup_ticket(guard, child, "probe")
        guard.check_leaf_start.side_effect = None
        self.identity.return_value = dict(identity, start_usec=1)
        with self.assertRaises(InputError):
            api.startup_ticket(guard, child, "probe")
        self.identity.return_value = identity
        observation["admission_closed"] = False
        with self.assertRaises(InputError):
            api.startup_ticket(guard, child, "probe")

    def test_wrong_completion(self):
        for key in ("attempt_id", "scope_id", "registration_id", "writer_id", "identity"):
            with self.subTest(key=key), self.assertRaises(InputError):
                api.verify_completion(dict(self.ticket, **{key: "different"}), self.receipt)
        self.entry.update(exit_code=1, wait_status=256)
        with self.assertRaisesRegex(InputError, "code 1"):
            api.verify_completion(self.ticket, self.receipt)
