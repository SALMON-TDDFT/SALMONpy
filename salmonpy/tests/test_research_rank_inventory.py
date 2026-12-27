"""Synthetic declarations only. No MPI runtime or checkpoint files."""
import unittest
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from dataclasses import replace
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from types import SimpleNamespace
from unittest.mock import Mock, patch

from salmonpy.distributed import ParallelPlan, SolverGroup
from salmonpy.errors import InputError, RuntimeFailure
from salmonpy.research_job_authority import JobAuthority, authenticate_membership, counter_proof
from salmonpy.research_rank_inventory import ReportedRankInventory, collect_rank_inventory


class MockAnchor:
    """Simulated external state survives replacement of both local files."""

    def __init__(self):
        self.records = {}
        self.lock = Lock()

    def compare_exchange(self, source, stream, expected, proposed):
        with self.lock:
            key = (source, stream)
            if self.records.get(key) != expected:
                return None
            if expected is not None and proposed[0] <= expected[0]:
                return None
            self.records[key] = proposed
            return proposed[1]


class MockCounter:
    """Simulated device, deliberately excluded from snapshot/restore."""

    def __init__(self):
        self.device_id = "device-a"
        self.key = b"c" * 32
        self.epoch = 7
        self._floors = {}
        self._lock = Lock()

    def reply(self, source, stream, nonce, operation, expected, value):
        return value, counter_proof(self.key, self.device_id, self.epoch, source, stream,
                                    nonce, operation, expected, value)

    def read(self, source, stream, nonce):
        with self._lock:
            return self.reply(source, stream, nonce, "read", None,
                              self._floors.get((source, stream)))

    def compare_raise(self, source, stream, expected, generation, nonce):
        with self._lock:
            key = (source, stream)
            if self._floors.get(key) != expected:
                return None
            if expected is None:
                if generation != -1:
                    return None
            elif generation <= expected:
                return None
            self._floors[key] = generation
            return self.reply(source, stream, nonce, "raise", expected, generation)


class MockTransport:
    """Observe the simulated attachment outside the counter's copied state."""

    def __init__(self):
        self.events = {}
        self.epochs = {}
        self.lock = Lock()

    def attach(self, device, endpoint):
        with self.lock:
            self.epochs[endpoint] = self.epochs.get(endpoint, 0) + 1
        respond = device.reply

        def capture(source, stream, nonce, operation, expected, value):
            with self.lock:
                epoch = self.epochs[endpoint]
            response = respond(source, stream, nonce, operation, expected, value)
            with self.lock:
                if self.epochs[endpoint] != epoch:
                    epoch = None
                self.events.setdefault(nonce, []).append((endpoint, nonce, response[1], epoch))
            return response

        device.reply = capture
        return device

    def consume(self, nonce):
        with self.lock:
            events = self.events.pop(nonce, [])
        return events[0] if len(events) == 1 else None


class RankInventoryTests(unittest.TestCase):
    def setUp(self):
        self.transport = MockTransport()
        self.plan = ParallelPlan((SolverGroup("f", (0, 2), role="field"),
                                  SolverGroup("m", (3, 1), (7,))))
        self.scope = dict(job_id="123.server", job_step_id="123.1", attempt_id="try-1")
        self.files = {0: ["field"], 1: [], 2: ["field"], 3: ["electron"]}
        self.rows = [dict(self.scope, world_rank=i, group=g, group_rank=j,
                          node_id=f"node-{i // 2}", process_instance=f"birth-{i % 2}")
                     for i, (g, j) in enumerate([("f", 0), ("m", 1), ("f", 1), ("m", 0)])]
        self.inventory = self.register()
        epoch = dict(attempt_id="try-1", save_id="save-1", generation=2, step=47,
                     layout_sha256=self.inventory.layout_sha256)
        self.context = dict(epoch, kind="caller-owned-mpi-save")
        self.messages = [
            dict(world_rank=i, node_id=row["node_id"], process_instance=row["process_instance"],
                 inventory_sha256=self.inventory.inventory_sha256,
                 report=dict(epoch, owner_id=f"rank-{i}", mode="unverified_backend_report",
                             artifacts=list(self.files[i]), state="released", open_handles=0))
            for i, row in enumerate(self.rows)]

    def register(self):
        return ReportedRankInventory(self.plan, world_size=4, artifacts_by_rank=self.files,
                                     registrations=self.rows, **self.scope)

    def check(self):
        return self.inventory.check_releases(self.context, self.messages)

    def test_order_and_snapshot(self):
        self.rows.reverse()
        self.messages.reverse()
        self.assertEqual(self.register(), self.inventory)
        self.rows[0]["node_id"] = "changed"
        self.files[0].clear()
        result = self.check()
        self.assertTrue(result["reports_complete"])
        self.assertEqual(result["scope"], self.scope)
        self.assertEqual(len(result["registrations"]), 4)
        for key in ("whole_writer_scope_verified", "execution_authorized",
                    "checkpoint_commit_allowed", "source_verified", "process_exit_required"):
            self.assertFalse(result[key])

    def test_foreign_registration(self):
        for key in (*self.scope, "group", "group_rank", "world_rank", "process_instance"):
            with self.subTest(key=key):
                old = self.rows[1][key]
                self.rows[1][key] = dict(group_rank=True, world_rank=True,
                                         process_instance="birth-0").get(key, "other")
                with self.assertRaises(InputError):
                    self.register()
                self.rows[1][key] = old

    def test_idle_and_duplicate(self):
        self.rows.pop(1)
        with self.assertRaises(InputError):
            self.register()
        self.messages.pop(1)
        with self.assertRaises(InputError):
            self.check()
        self.messages.append(self.messages[0])
        with self.assertRaises(InputError):
            self.check()

    def test_identical_files_different_rank(self):
        a, b = self.messages[0], self.messages[2]
        a["report"], b["report"] = b["report"], a["report"]
        with self.assertRaisesRegex(InputError, "another owner"):
            self.check()

    def test_replaced_process_or_node(self):
        for key in ("node_id", "process_instance", "inventory_sha256"):
            old = self.messages[2][key]
            self.messages[2][key] = "replaced"
            with self.assertRaises(InputError):
                self.check()
            self.messages[2][key] = old

    def test_changed_point_assignment(self):
        self.plan = ParallelPlan((self.plan.groups[0], SolverGroup("m", (3, 1), (8,))))
        self.inventory = self.register()
        with self.assertRaisesRegex(InputError, "different inventory"):
            self.check()

    def test_epoch_and_release(self):
        report = self.messages[3]["report"]
        for key, value in dict(step=46, artifacts=[], open_handles=1, mode="verified").items():
            old = report[key]
            report[key] = value
            with self.assertRaises(InputError):
                self.check()
            report[key] = old
        self.context["attempt_id"] = "try-2"
        for message in self.messages:
            message["report"]["attempt_id"] = "try-2"
        with self.assertRaisesRegex(InputError, "save attempt"):
            self.check()

    def collect(self, i, gather, **changes):
        group = next(g for g in self.plan.groups if i in g.ranks)
        world = SimpleNamespace(rank=i, size=4, allgather=gather)
        local = SimpleNamespace(rank=group.ranks.index(i), size=len(group.ranks))
        parallel = SimpleNamespace(plan=self.plan, group=group, solver_comm=local, closed=False)
        identity = {k: self.rows[i][k] for k in (*self.scope, "node_id", "process_instance")}
        provider = changes.pop("provider", lambda: identity)
        return collect_rank_inventory(world, parallel, provider, **self.scope,
                                      artifacts_by_rank=changes.pop("files", self.files))

    def packets(self, **changes):
        # Capture the actual input at each sender, then replay in MPI rank order.
        packets = []
        for i in range(4):
            with self.assertRaisesRegex(InputError, "incomplete participant"):
                self.collect(i, packets.append, **(changes if i == 1 else {}))
        return packets

    def test_collect_and_release_on_every_rank(self):
        packets = self.packets()
        for i in range(4):
            gather = Mock(return_value=packets)
            inventory = self.collect(i, gather)
            gather.assert_called_once_with(packets[i])
            self.assertEqual(inventory, self.inventory)
            result = inventory.check_releases(self.context, self.messages)
            self.assertFalse(result["whole_writer_scope_verified"])

    def test_provider_failure_reaches_every_rank(self):
        provider = Mock(side_effect=OSError("private details"))
        packets = self.packets(provider=provider)
        self.assertNotIn("private details", repr(packets))
        for i in range(4):
            with self.assertRaisesRegex(InputError, "rank 1 registration failed.*OSError"):
                self.collect(i, lambda _: packets, provider=provider if i == 1 else lambda: {
                    k: self.rows[i][k] for k in (*self.scope, "node_id", "process_instance")})

    def test_independent_job_identity(self):
        self.rows[2]["job_id"] = "another-job"
        packets = self.packets()
        with self.assertRaisesRegex(InputError, "rank 2 has a different job_id"):
            self.collect(0, lambda _: packets)

    def test_different_owner_map(self):
        packets = self.packets(files={**self.files, 1: ["extra"]})
        with self.assertRaisesRegex(InputError, "rank 1 disagrees"):
            self.collect(0, lambda _: packets)

    def test_collective_errors(self):
        packets = self.packets()
        packets[1], packets[2] = packets[2], packets[1]
        with self.assertRaisesRegex(InputError, "sender mismatch"):
            self.collect(0, lambda _: packets)
        with self.assertRaisesRegex(InputError, "incomplete"):
            self.collect(0, lambda _: packets[:-1])
        with self.assertRaisesRegex(RuntimeFailure, "allgather failed"):
            self.collect(0, Mock(side_effect=RuntimeError()))

    def test_provider_cannot_override_mpi_rank_or_omit_instance(self):
        identity = dict(self.scope, node_id="node-0", process_instance="birth-1")
        for invalid in (dict(identity, world_rank=1), dict(self.scope, node_id="node-0")):
            with self.subTest(fields=set(invalid)):
                packets = self.packets(provider=Mock(return_value=invalid))
                with self.assertRaisesRegex(InputError, "rank 1 registration failed.*identity"):
                    self.collect(0, lambda _: packets)

    def authority(self):
        if not hasattr(self, "_authority"):
            temp = TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            witness = TemporaryDirectory()
            self.addCleanup(witness.cleanup)
            self._authority = JobAuthority("manager", "series", Path(temp.name) / "guard.db",
                                           b"x" * 32, Path(witness.name) / "witness.db",
                                           MockAnchor(), self.transport.attach(MockCounter(), "port-a"),
                                           "device-a", 7, b"c" * 32, "port-a", 1, self.transport)
            self._authority.provision()
        return self._authority

    def sign(self, job):
        return authenticate_membership(job, key=b"x" * 32, source="manager", stream="series")

    def job(self):
        # Construct the scheduler fixture separately from the MPI packets.
        return dict(self.scope, complete=True, save_id='save-1', generation=2, step=47, members=[
            dict(world_rank=i, node_id=node, process_instance=instance)
            for i, node, instance in [(3, "node-1", "birth-1"), (1, "node-0", "birth-1"),
                                      (2, "node-1", "birth-0"), (0, "node-0", "birth-0")]])

    def compare_job(self, provider, *, clock=(100, 110, 120, 120), limit=20):
        def read(request_id):
            return self.sign(dict({"request_id": request_id, "observed_ns": 105}, **provider()))


        packets = self.packets()
        inventory = self.collect(0, lambda _: packets)
        with patch("salmonpy.research_rank_inventory.monotonic_ns", side_effect=clock):
            return inventory.check_job_releases(self.context, self.messages, read, max_age_ns=limit,
                                                 authority=self.authority())

    def test_separate_job_lookup(self):
        provider = Mock(return_value=self.job())
        result = self.compare_job(provider)
        provider.assert_called_once_with()
        self.assertTrue(result["job_membership_matched"])
        self.assertTrue(result["job_membership_authenticated"])
        for key in ("whole_writer_scope_verified",
                    "checkpoint_commit_allowed", "execution_authorized"):
            self.assertFalse(result[key])
        self.messages[1]["report"]["open_handles"] = 1
        with self.assertRaisesRegex(InputError, "unfinished"):
            self.compare_job(provider)

    def test_job_missing_idle_or_extra(self):
        job = self.job()
        job["members"].pop(1)
        with self.assertRaisesRegex(InputError, r"missing from job \[1\]"):
            self.compare_job(lambda: job)
        job = self.job()
        job["members"].append(dict(world_rank=4, node_id="other", process_instance="extra"))
        with self.assertRaisesRegex(InputError, r"unregistered in MPI \[4\]"):
            self.compare_job(lambda: job)

    def test_job_same_size_replacement_and_swap(self):
        job = self.job()
        job["members"][1]["process_instance"] = "next"
        with self.assertRaisesRegex(InputError, "job rank 1"):
            self.compare_job(lambda: job)
        job = self.job()
        a, b = job["members"][:2]
        a["world_rank"], b["world_rank"] = b["world_rank"], a["world_rank"]
        with self.assertRaisesRegex(InputError, "job rank 1"):
            self.compare_job(lambda: job)

    def test_job_duplicates_and_wrong_scope(self):
        for key in self.scope:
            with self.subTest(key=key), self.assertRaisesRegex(InputError, key):
                self.compare_job(lambda: {**self.job(), key: "foreign"})
        for change in (dict(world_rank=True), dict(world_rank=3), dict(node_id="node-1")):
            job = self.job()
            job["members"][1].update(change)
            with self.assertRaisesRegex(InputError, "duplicate"):
                self.compare_job(lambda: job)

    def test_job_unavailable_or_partial(self):
        for flag in (False, 1, None):
            with self.assertRaisesRegex(InputError, "complete job"):
                self.compare_job(lambda: dict(self.job(), complete=flag))
        with self.assertRaisesRegex(RuntimeFailure, "job membership lookup failed.*OSError"):
            self.compare_job(Mock(side_effect=OSError()))

    def test_same_epoch_replay(self):
        first = self.compare_job(self.job)
        window = first["job_membership_window"]
        self.assertEqual(window["checked_ns"] - window["started_ns"], 20)
        with self.assertRaisesRegex(InputError, "replay"):
            self.compare_job(lambda: dict(self.job(), request_id=window["request_id"]))

    def test_wrong_save_epoch(self):
        for key, value in (("generation", 1), ("generation", 3), ("generation", 2.0),
                           ("step", 46), ("save_id", "save-2")):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(InputError, key):
                self.compare_job(lambda: {**self.job(), key: value})
        self.context["generation"] = 3
        for envelope in self.messages:
            envelope["report"]["generation"] = 3
        with self.assertRaisesRegex(InputError, "generation"):
            self.compare_job(self.job)

    def test_observation_window(self):
        for timestamp in (99, 111, None, True, 105.0):
            with self.subTest(timestamp=timestamp), self.assertRaisesRegex(InputError, "interval"):
                self.compare_job(lambda: dict(self.job(), observed_ns=timestamp))
        for checked in (109, 121):
            with self.assertRaisesRegex(InputError, "deadline"):
                self.compare_job(self.job, clock=(100, 110, checked))

    def test_invalid_limit_skips_lookup(self):
        provider = Mock()
        for limit in (0, -1, True, 1.0):
            with self.assertRaisesRegex(InputError, "age limit"):
                self.compare_job(provider, limit=limit)
        provider.assert_not_called()

    def test_missing_freshness_evidence(self):
        with self.assertRaisesRegex(InputError, "exact job membership"):
            self.inventory.check_job_releases(self.context, self.messages,
                                              lambda request: self.sign(self.job()),
                                              max_age_ns=20, authority=self.authority())

    def test_forged_or_modified_response(self):
        original = self.sign

        def forged(job):
            envelope = original(job)
            envelope["payload"]["members"].reverse()
            return envelope

        for signer in (forged, lambda job: job,
                       lambda job: authenticate_membership(job, key=b"z" * 32,
                                                           source="manager", stream="series"),
                       lambda job: authenticate_membership(job, key=b"x" * 32,
                                                           source="other", stream="series")):
            with patch.object(self, "sign", signer), self.assertRaisesRegex(InputError, "authentic"):
                self.compare_job(self.job)
        self.assertIsNone(self.compare_job(self.job)["previous_generation"])

    def at_generation(self, generation):
        self.context["generation"] = generation
        for message in self.messages:
            message["report"]["generation"] = generation
        return self.compare_job(lambda: dict(self.job(), generation=generation))

    def test_reopen_and_rollback(self):
        self.at_generation(2)
        self._authority = replace(self.authority())
        for generation in (2, 1):
            with self.assertRaisesRegex(InputError, "already used or behind"):
                self.at_generation(generation)
        self.assertEqual(self.at_generation(3)["previous_generation"], 2)

    def test_expired_does_not_consume_generation(self):
        with self.assertRaisesRegex(InputError, "deadline"):
            self.compare_job(self.job, limit=19)
        self.assertIsNone(self.at_generation(2)["previous_generation"])

    def test_missing_or_tampered_ledger(self):
        self.at_generation(2)
        path = self.authority().path
        db = sqlite3.connect(path)
        try:
            with db:
                db.execute("UPDATE watermark SET generation=0")
        finally:
            db.close()
        with self.assertRaisesRegex(InputError, "record authentication"):
            self.at_generation(1)
        path.unlink()
        with self.assertRaisesRegex(RuntimeFailure, "ledger unavailable"):
            self.at_generation(1)
        self.assertFalse(path.exists())

    def test_wrong_stream_ledger(self):
        self.at_generation(2)
        self._authority = replace(self.authority(), stream="other")
        with patch.object(self, "sign", lambda job: authenticate_membership(
                job, key=b"x" * 32, source="manager", stream="other")):
            with self.assertRaisesRegex(InputError, "record authentication"):
                self.at_generation(1)

    def test_concurrent_generation_only_once(self):
        authority = self.authority()
        barrier = Barrier(2)

        def accept():
            coordinator = replace(authority)
            barrier.wait(timeout=5)
            try:
                with coordinator.advance(2):
                    return True
            except InputError as exc:
                self.assertIn("already used or behind", str(exc))
                return False

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(accept) for _ in range(2)]
            self.assertCountEqual([f.result() for f in futures], [True, False])
        self.assertEqual(self.at_generation(3)["previous_generation"], 2)

    def test_valid_old_ledger_after_reopen(self):
        self.at_generation(2)
        path = self.authority().path
        old = path.read_bytes()
        self.assertTrue(self.at_generation(4)["generation_witness_matched"])
        path.write_bytes(old)
        self._authority = replace(self.authority())
        for generation in (3, 5):
            with self.assertRaisesRegex(InputError, "ledger=2, witness=4"):
                self.at_generation(generation)

    def test_old_or_missing_witness(self):
        self.at_generation(2)
        path = self.authority().witness_path
        old = path.read_bytes()
        self.at_generation(3)
        path.write_bytes(old)
        with self.assertRaisesRegex(InputError, "ledger=3, witness=2"):
            self.at_generation(4)
        path.unlink()
        with self.assertRaisesRegex(RuntimeFailure, "witness unavailable"):
            self.at_generation(4)
        self.assertFalse(path.exists())

    def test_same_generation_unrelated_witness(self):
        self.at_generation(2)
        authority = self.authority()
        isolated = MockTransport()
        other = replace(authority, path=authority.path.with_name("other.db"),
                        witness_path=authority.witness_path.with_name("other.db"),
                        anchor=MockAnchor(), observer=isolated,
                        counter=isolated.attach(MockCounter(), "port-a"))
        other.provision()
        with other.advance(2):
            pass
        self._authority = replace(authority, witness_path=other.witness_path)
        with self.assertRaisesRegex(InputError, "ledger=2, witness=2"):
            self.at_generation(3)

    def test_alias_or_copied_ledger_is_not_witness(self):
        self.at_generation(2)
        authority = self.authority()
        with self.assertRaisesRegex(InputError, "distinct"):
            replace(authority, witness_path=authority.path)
        authority.witness_path.write_bytes(authority.path.read_bytes())
        with self.assertRaisesRegex(InputError, "witness record authentication"):
            self.at_generation(3)

    def test_failure_after_witness_commit(self):
        self.at_generation(2)
        original = JobAuthority._locked

        @contextmanager
        def interrupt(authority, role, path):
            with original(authority, role, path) as pair:
                yield pair
                if role == "ledger":
                    raise sqlite3.OperationalError("injected before ledger commit")

        with patch.object(JobAuthority, "_locked", interrupt):
            with self.assertRaisesRegex(RuntimeFailure, "ledger unavailable"):
                self.at_generation(3)
        self._authority = replace(self.authority())
        with self.assertRaisesRegex(InputError, "ledger=2, witness=3"):
            self.at_generation(4)

    def test_simultaneous_rollback_after_reopen(self):
        self.at_generation(2)
        authority = self.authority()
        paths = (authority.path, authority.witness_path)
        old = [path.read_bytes() for path in paths]
        self.assertTrue(self.at_generation(4)["external_generation_anchor_matched"])
        current = [path.read_bytes() for path in paths]
        for path, data in zip(paths, old):
            path.write_bytes(data)
        self._authority = replace(authority)
        for generation in (3, 4, 5):
            with self.assertRaisesRegex(InputError, "monotonic counter mismatch"):
                self.at_generation(generation)
            self.assertEqual([p.read_bytes() for p in paths], old)
        for path, data in zip(paths, current):
            path.write_bytes(data)
        self.assertEqual(self.at_generation(5)["previous_generation"], 4)

    def test_anchor_missing_or_same_generation_wrong_revision(self):
        self.at_generation(2)
        authority = self.authority()
        with self.assertRaisesRegex(InputError, "anchor required"):
            replace(authority, anchor=None)
        self._authority = replace(authority, anchor=MockAnchor())
        with self.assertRaisesRegex(InputError, "anchor conflict"):
            self.at_generation(3)
        self.assertFalse(self._authority.anchor.records)
        self._authority.anchor.records[("manager", "series")] = (2, bytes(32))
        with self.assertRaisesRegex(InputError, "anchor conflict"):
            self.at_generation(3)

    def test_anchor_unavailable_or_stale_receipt(self):
        self.at_generation(2)
        anchor = self.authority().anchor
        with patch.object(anchor, "compare_exchange", side_effect=TimeoutError()):
            with self.assertRaisesRegex(RuntimeFailure, "outcome unknown"):
                self.at_generation(3)
        with patch.object(anchor, "compare_exchange", return_value=bytes(32)):
            with self.assertRaisesRegex(RuntimeFailure, "invalid external"):
                self.at_generation(3)
        self.assertEqual(self.at_generation(3)["previous_generation"], 2)

    def test_anchor_commit_reply_lost(self):
        self.at_generation(2)
        anchor = self.authority().anchor
        exchange = anchor.compare_exchange

        def lose_reply(*args):
            exchange(*args)
            raise TimeoutError()

        with patch.object(anchor, "compare_exchange", lose_reply):
            with self.assertRaisesRegex(RuntimeFailure, "outcome unknown"):
                self.at_generation(3)
        with self.assertRaisesRegex(InputError, "anchor conflict"):
            self.at_generation(4)

    def test_deadline_after_external_commit(self):
        with self.assertRaisesRegex(RuntimeFailure, "after generation committed"):
            self.compare_job(self.job, clock=(100, 110, 119, 121))
        with self.assertRaisesRegex(InputError, "already used"):
            self.at_generation(2)

    def test_bootstrap_cannot_reset_anchor(self):
        self.at_generation(2)
        authority = self.authority()
        isolated = MockTransport()
        other = replace(authority, observer=isolated, counter=isolated.attach(MockCounter(), "port-a"),
                        path=authority.path.with_name("new.db"),
                        witness_path=authority.witness_path.with_name("new.db"))
        with self.assertRaisesRegex(InputError, "anchor conflict"):
            other.provision()
        self.assertEqual(self.at_generation(3)["previous_generation"], 2)

    def test_triple_rollback_after_reopen(self):
        self.at_generation(2)
        authority = self.authority()
        paths = (authority.path, authority.witness_path)
        old = [p.read_bytes() for p in paths]
        old_remote = authority.anchor.records.copy()
        self.assertEqual(self.at_generation(4)["monotonic_counter_generation"], 4)
        for path, data in zip(paths, old):
            path.write_bytes(data)
        remote = MockAnchor()
        remote.records.update(old_remote)
        self._authority = replace(authority, anchor=remote)
        for generation in (2, 3, 4, 5):
            with self.assertRaisesRegex(InputError, "counter mismatch: expected=2, observed=4"):
                self.at_generation(generation)
            self.assertEqual([p.read_bytes() for p in paths], old)
            self.assertEqual(remote.records, old_remote)
            self.assertEqual(authority.counter.read("manager", "series", "test")[0], 4)

    def test_counter_missing_or_unavailable(self):
        self.at_generation(2)
        authority = self.authority()
        with self.assertRaisesRegex(InputError, "counter required"):
            replace(authority, counter=None)
        with patch.object(authority.counter, "read", side_effect=TimeoutError()):
            with self.assertRaisesRegex(RuntimeFailure, "counter unavailable"):
                self.at_generation(3)
        authority.counter._floors.clear()
        with self.assertRaisesRegex(InputError, "counter mismatch"):
            self.at_generation(3)
        self.assertIsNone(self._authority.counter.read("manager", "series", "test")[0])

    def test_counter_cannot_be_reprovisioned_after_record_loss(self):
        self.at_generation(2)
        authority = self.authority()
        other = replace(authority, path=authority.path.with_name("fresh.db"),
                        witness_path=authority.witness_path.with_name("fresh.db"),
                        anchor=MockAnchor())
        with self.assertRaisesRegex(InputError, "counter mismatch"):
            other.provision()
        self.assertFalse(other.path.exists())
        self.assertFalse(other.anchor.records)

    def test_counter_advanced_between_check_and_commit(self):
        self.at_generation(2)
        authority = self.authority()
        with self.assertRaisesRegex(RuntimeFailure, "counter conflict"):
            with authority.advance(5):
                self.assertEqual(authority.counter.compare_raise("manager", "series", 2, 4, "test")[0], 4)
        with self.assertRaisesRegex(InputError, "expected=2, observed=4"):
            self.at_generation(6)

    def test_counter_commit_reply_lost(self):
        self.at_generation(2)
        counter = self.authority().counter
        advance = counter.compare_raise

        def lose_reply(*args):
            advance(*args)
            raise TimeoutError()

        with patch.object(counter, "compare_raise", lose_reply):
            with self.assertRaisesRegex(RuntimeFailure, "counter outcome unknown"):
                self.at_generation(3)
        with self.assertRaisesRegex(InputError, "expected=2, observed=3"):
            self.at_generation(4)

    def test_counter_false_success_requires_readback(self):
        self.at_generation(2)
        counter = self.authority().counter

        def false_success(source, stream, expected, value, nonce):
            return counter.reply(source, stream, nonce, "raise", expected, value)

        with patch.object(counter, "compare_raise", false_success):
            with self.assertRaisesRegex(InputError, "expected=3, observed=2"):
                self.at_generation(3)
        with self.assertRaisesRegex(InputError, "anchor conflict"):
            self.at_generation(4)

    def test_counter_only_rollback(self):
        self.at_generation(2)
        authority = self.authority()
        old = authority.counter._floors.copy()
        result = self.at_generation(4)
        self.assertTrue(result["counter_response_authenticated"])
        self.assertEqual(result["counter_id"], "device-a")
        authority.counter._floors = old
        self._authority = replace(authority)
        with self.assertRaisesRegex(InputError, "expected=4, observed=2"):
            self.at_generation(5)
        self.assertEqual(authority.anchor.records[("manager", "series")][0], 4)
        self.assertEqual(authority.counter._floors, old)

    def test_same_value_counter_substitution(self):
        self.at_generation(2)
        authority = self.authority()
        for field, value in (("device_id", "device-b"), ("key", b"d" * 32), ("epoch", 8)):
            other = MockCounter()
            other._floors = authority.counter._floors.copy()
            setattr(other, field, value)
            self._authority = replace(authority, counter=other)
            with self.subTest(field=field), self.assertRaisesRegex(InputError, "counter identity"):
                self.at_generation(3)
            self.assertEqual(other._floors, authority.counter._floors)
        self._authority = authority
        self.assertEqual(self.at_generation(3)["previous_generation"], 2)

    def test_counter_and_pin_replacement(self):
        self.at_generation(2)
        other = MockCounter()
        other._floors = self.authority().counter._floors.copy()
        other.key = b"d" * 32
        self._authority = replace(self.authority(), counter=other, counter_key=other.key)
        with self.assertRaisesRegex(InputError, "ledger record authentication"):
            self.at_generation(3)

    def test_counter_replay_same_value(self):
        self.at_generation(2)
        counter = self.authority().counter
        old = counter.read("manager", "series", "old-request")
        with patch.object(counter, "read", return_value=old):
            with self.assertRaisesRegex(InputError, "response authentication"):
                self.at_generation(3)

    def test_substitution_during_update(self):
        self.at_generation(2)
        counter = self.authority().counter
        other = MockCounter()
        other._floors = counter._floors.copy()
        other.key = b"d" * 32
        with patch.object(counter, "compare_raise", other.compare_raise):
            with self.assertRaisesRegex(InputError, "counter identity"):
                self.at_generation(3)
        with self.assertRaisesRegex(InputError, "anchor conflict"):
            self.at_generation(4)

    def test_all_records_and_floor_rolled_back_after_reset(self):
        self.at_generation(2)
        authority = self.authority()
        paths = (authority.path, authority.witness_path)
        old = [path.read_bytes() for path in paths]
        remote = authority.anchor.records.copy()
        floors = authority.counter._floors.copy()
        self.at_generation(4)
        for path, data in zip(paths, old):
            path.write_bytes(data)
        authority.anchor.records = remote
        authority.counter._floors = floors
        authority.counter.epoch += 1
        with self.assertRaisesRegex(InputError, "reset epoch"):
            self.at_generation(5)

    def clone_counter(self, endpoint="port-b"):
        original = self.authority().counter
        clone = MockCounter()
        clone.device_id, clone.key, clone.epoch = original.device_id, original.key, original.epoch
        clone._floors = original._floors.copy()
        return self.transport.attach(clone, endpoint)

    def test_full_clone_has_valid_mac_but_wrong_endpoint(self):
        self.assertTrue(self.at_generation(2)["counter_endpoint_matched"])
        authority = self.authority()
        clone = self.clone_counter()
        self.assertEqual(authority.counter.read("manager", "series", "demonstration"),
                         clone.read("manager", "series", "demonstration"))
        self._authority = replace(authority, counter=clone)
        with self.assertRaisesRegex(InputError, "endpoint substitution during read"):
            self.at_generation(3)
        self.assertEqual(authority.anchor.records[("manager", "series")][0], 2)
        self.assertEqual(clone._floors, authority.counter._floors)
        self._authority = authority
        self.assertEqual(self.at_generation(3)["previous_generation"], 2)

    def test_full_clone_and_changed_pin(self):
        self.at_generation(2)
        self._authority = replace(self.authority(), counter=self.clone_counter(), endpoint="port-b")
        with self.assertRaisesRegex(InputError, "ledger record authentication"):
            self.at_generation(3)

    def test_full_clone_during_raise(self):
        self.at_generation(2)
        authority = self.authority()
        clone = self.clone_counter()
        with patch.object(authority.counter, "compare_raise", clone.compare_raise):
            with self.assertRaisesRegex(InputError, "endpoint substitution during raise"):
                self.at_generation(3)
        self.assertEqual(clone._floors[("manager", "series")], 3)
        self.assertEqual(authority.counter._floors[("manager", "series")], 2)
        with self.assertRaisesRegex(InputError, "anchor conflict"):
            self.at_generation(4)

    def test_full_clone_only_on_readback(self):
        self.at_generation(2)
        authority = self.authority()
        read = authority.counter.read

        def redirect(*args):
            if authority.counter._floors[("manager", "series")] == 3:
                return self.clone_counter().read(*args)
            return read(*args)

        with patch.object(authority.counter, "read", redirect):
            with self.assertRaisesRegex(InputError, "endpoint substitution during read"):
                self.at_generation(3)
        with self.assertRaisesRegex(InputError, "counter mismatch"):
            self.at_generation(4)

    def test_missing_stale_or_wrong_observer_evidence(self):
        self.at_generation(2)
        with self.assertRaisesRegex(InputError, "observer required"):
            replace(self.authority(), observer=None)
        for response in (None, ("port-a", "old", bytes(32), 1)):
            with patch.object(self.transport, "consume", return_value=response):
                with self.assertRaisesRegex(InputError, "observation"):
                    self.at_generation(3)
        with patch.object(self.transport, "consume", lambda nonce: ("port-a", nonce, bytes(32), 1)):
            with self.assertRaisesRegex(InputError, "observation mismatch"):
                self.at_generation(3)
        with patch.object(self.transport, "consume", side_effect=TimeoutError()):
            with self.assertRaisesRegex(RuntimeFailure, "observation unavailable"):
                self.at_generation(3)
        self.assertEqual(self.at_generation(3)["previous_generation"], 2)

    def test_duplicate_observation_from_clone(self):
        self.at_generation(2)
        original = self.authority().counter
        read = original.read
        clone = self.clone_counter()

        def duplicate(*args):
            clone.read(*args)
            return read(*args)

        with patch.object(original, "read", duplicate):
            with self.assertRaisesRegex(InputError, "ambiguous counter observation"):
                self.at_generation(3)

    def test_full_clone_rebound_to_same_endpoint_after_reopen(self):
        self.assertEqual(self.at_generation(2)["counter_attachment_epoch"], 1)
        authority = self.authority()
        clone = self.clone_counter("port-a")
        self._authority = replace(authority, counter=clone)
        with self.assertRaisesRegex(InputError, "attachment changed during read: expected=1, observed=2"):
            self.at_generation(3)
        self.assertEqual(authority.anchor.records[("manager", "series")][0], 2)
        self.assertEqual(authority.counter._floors, clone._floors)
        self._authority = replace(self._authority, attachment_epoch=2)
        with self.assertRaisesRegex(InputError, "ledger record authentication"):
            self.at_generation(3)

    def test_same_endpoint_swap_during_raise(self):
        self.at_generation(2)
        authority = self.authority()

        def swap(*args):
            return self.clone_counter("port-a").compare_raise(*args)

        with patch.object(authority.counter, "compare_raise", swap):
            with self.assertRaisesRegex(InputError, "attachment changed during raise"):
                self.at_generation(3)
        with self.assertRaisesRegex(InputError, "attachment changed during read"):
            self.at_generation(4)

    def test_same_endpoint_swap_on_readback(self):
        self.at_generation(2)
        counter = self.authority().counter
        read = counter.read

        def swap(*args):
            if counter._floors[("manager", "series")] == 3:
                return self.clone_counter("port-a").read(*args)
            return read(*args)

        with patch.object(counter, "read", swap):
            with self.assertRaisesRegex(InputError, "attachment changed during read"):
                self.at_generation(3)
        with self.assertRaisesRegex(InputError, "attachment changed during read"):
            self.at_generation(4)

    def test_unknown_or_invalid_attachment_history(self):
        self.at_generation(2)
        consume = self.transport.consume
        for epoch in (None, True, -1, "1", 0):
            def invalid(nonce):
                return (*consume(nonce)[:3], epoch)

            with self.subTest(epoch=epoch), patch.object(self.transport, "consume", invalid):
                with self.assertRaisesRegex(InputError, "attachment"):
                    self.at_generation(3)
        self.assertEqual(self.at_generation(3)["previous_generation"], 2)

    def test_identical_observations_do_not_prove_physical_identity(self):
        self.at_generation(2)
        clone = self.clone_counter("port-a")
        self._authority = replace(self.authority(), counter=clone)
        # Simulate a blind controller that lost the rebind and reports the old epoch.
        self.transport.epochs["port-a"] = 1
        result = self.at_generation(3)
        self.assertIn("attachment_event_coverage_and_persistence", result["not_checked"])
        self.assertFalse(result["whole_writer_scope_verified"])
        self.assertFalse(result["checkpoint_commit_allowed"])
