"""Replay synthetic birth-to-registration events without spawning workers."""
from copy import deepcopy
import unittest

from salmonpy.errors import InputError
from salmonpy.research_hse_supervision import verify_completion


def history_for(ticket, *events):
    parent = ticket["identity"]
    rows = [("birth", parent), *events, ("registration", parent)]
    return dict(mode="simulation_only", ticket=deepcopy(ticket),
                events=[dict(sequence=i, kind=kind, identity=dict(identity))
                        for i, (kind, identity) in enumerate(rows)])


class WriterHistory(unittest.TestCase):
    def setUp(self):
        parent = dict(pid=21, parent_pid=20, uid=501, start_sec=10, start_usec=0)
        self.child = dict(parent, pid=22, parent_pid=21, start_usec=1)
        self.ticket = dict(attempt_id="run", scope_id="scope", generation=2, writer_id="probe",
                           registration_id="reg", identity=parent)
        row = dict(writer_id="probe", pid=21, identity=parent, registration_id="reg", watch_token=1,
                   exit_watch_observed=True, state="exited", wait_status=0, exit_code=0)
        self.receipt = dict(mode="os_registered_child_exits", attempt_id="run", scope_id="scope",
                            generation=2, owner_pid=20, owner_uid=501, host="fixture",
                            admission_closed=True, writers=[row], whole_writer_scope_verified=False)

    def check(self, history, reason):
        report = verify_completion(self.ticket, self.receipt, history=history)
        self.assertIn(reason, report["reasons"])
        self.assertFalse(report["whole_writer_scope_verified"])
        self.assertFalse(report["pre_registration_history_verified"])
        with self.assertRaisesRegex(InputError, reason):
            verify_completion(self.ticket, self.receipt, history=history, require_whole_scope=True)
        return report

    def test_missing_or_simulated_history(self):
        self.check(None, "birth_to_registration_history_missing")
        self.check(history_for(self.ticket), "simulated_history_not_os_evidence")

    def test_earlier_children_remain_visible(self):
        for state in ("exited", "detached", "unresolved"):
            events = [("fork", self.child)]
            if state != "unresolved":
                events.append((state, self.child))
            report = self.check(history_for(self.ticket, *events), "pre_registration_descendant_" + state)
            self.assertEqual(report["descendants"], [dict(identity=self.child, state=state)])

    def test_reused_pid_is_a_different_child(self):
        later = dict(self.child, start_usec=2)
        log = history_for(self.ticket, ("fork", self.child), ("exited", self.child),
                          ("fork", later), ("detached", later))
        report = self.check(log, "pre_registration_descendant_exited")
        self.assertEqual([r["state"] for r in report["descendants"]], ["exited", "detached"])

    def test_registration_and_sequence_must_match(self):
        for key in ("scope_id", "attempt_id", "registration_id", "writer_id", "generation"):
            log = history_for(self.ticket)
            log["ticket"][key] = "other"
            with self.assertRaises(InputError):
                verify_completion(self.ticket, self.receipt, history=log)
        for change in ("gap", "duplicate", "wrong_birth", "false_claim"):
            log = history_for(self.ticket, ("fork", self.child))
            if change == "gap":
                del log["events"][1]
            elif change == "duplicate":
                log["events"][1]["sequence"] = 0
            elif change == "wrong_birth":
                log["events"][0]["identity"]["start_usec"] = 42
            else:
                log["inventory_complete"] = True
            with self.assertRaises(InputError):
                verify_completion(self.ticket, self.receipt, history=log)

    def test_unmatched_child_events(self):
        fork = ("fork", self.child)
        end = ("exited", self.child)
        for events in ([end], [fork, fork], [fork, end, end],
                       [fork, ("detached", dict(self.child, start_usec=2))],
                       [fork, ("fork", dict(self.child, start_usec=2))],
                       [("fork", dict(self.child, parent_pid=2))],
                       [("fork", dict(self.child, start_sec=9))]):
            with self.assertRaises(InputError):
                verify_completion(self.ticket, self.receipt, history=history_for(self.ticket, *events))
