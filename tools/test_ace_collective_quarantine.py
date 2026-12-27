"""Collective HSE admission with isolated mock attachments and no MPI runtime."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from test_ace_production_agreement import Gather
from salmonpy._hse_quarantine import _quarantine
from salmonpy._hse_registry import NativeFastHSERegistry, _ModelLease
from salmonpy._shared_hse import NativeFastHSEModel
from salmonpy.errors import InputError, RuntimeFailure


class CollectiveQuarantine(unittest.TestCase):
    def test_local_release_uncertainty(self):
        for fault in ("vote", "unregister"):
            for rank in range(3):
                with self.subTest(fault=fault, rank=rank):
                    self.exercise(fault, rank)

    def test_failed_followup(self):
        for failure in ("exception", "dropout", "shrink", "timeout_all"):
            for affected in range(3):
                with self.subTest(failure=failure, rank=affected):
                    self.exercise("vote", affected, failure)

    def test_same_size_replacement(self):
        for route in ("state", "registry"):
            for affected in range(3):
                for count in (1, 2):
                    with self.subTest(route=route, rank=affected, count=count):
                        self.exercise("vote", affected, route, count)

    def test_all_participants_replaced(self):
        for route in ("state", "registry"):
            for affected in range(3):
                for pins in (1, 3):
                    with self.subTest(route=route, rank=affected, pins=pins):
                        self.exercise("vote", affected, route, 3, pins)

    def test_all_attachments_lost(self):
        for route in ("state", "registry", "standalone"):
            for rank in range(3):
                with self.subTest(route=route, rank=rank):
                    self.exercise("vote", rank, route, 3, 0)

    def exercise(self, fault, affected, failure=None, count=1, pins=3):
        replaced = sorted((affected + i) % 3 for i in range(count))
        replacement = failure in ("state", "registry", "standalone")
        full = failure == "timeout_all"
        survivors = Gather(3 if full else 2)
        group = Gather(3)
        replacement_group = Gather(3)
        # The resource manager is outside both participant generations.
        managers = [NS(_create=Mock(side_effect=AssertionError("model allocation reached")))
                    for _ in range(3)]

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        work = Path(temp.name)
        raw = b"&functional xc='hse06' /\n&parallel nproc_k=3 /"
        (work / 'inputfile').write_bytes(raw)
        manifest = (('inputfile', sha256(raw).hexdigest()),)

        def library():
            lib = Mock()
            lib.sp_io_directory_protocol.return_value = 3
            lib.sp_io_directory_enter.return_value = 0
            lib.sp_io_directory_leave.return_value = None
            return lib

        def boundary(lib, comm, work, fn, *args):
            comm.calls.append(fn)
            if fn is lib.sp_fast_hse_handle_init or fn is lib.sp_fast_hse_model_new:
                args[-2]._obj.value = 7 if fn is lib.sp_fast_hse_handle_init else 8
            elif fn is lib.sp_fast_hse_handle_label:
                args[1].value = b"mock"
            elif fn is not lib.sp_fast_hse_close and fn is not lib.sp_fast_hse_info:
                raise AssertionError("unexpected native entry")
            return 0

        def participant(rank):
            gather = group.endpoint(rank)
            comm = NS(size=3, allgather=gather, calls=[])

            def registry(attachment=None, backend=None):
                native = attachment or NS(context=NS(solver_comm=comm), _live=lambda: None, closed=False)
                return NativeFastHSERegistry(backend, native, None)

            def model(pool):
                return NativeFastHSEModel(_ModelLease(pool), library(), work,
                                          .01, 8, "hse_taylor4", "same", manifest)

            pool = registry(backend=managers[rank])
            primary, peer, independent = model(pool), model(pool), model(registry())
            target = primary.new_state()
            sibling = primary.new_state()
            if rank == affected:
                if fault == "vote":
                    def lose_result(value):
                        gather(value)  # Every rank participated, one lost its response.
                        raise RuntimeError("lost close result")
                    comm.allgather = lose_result
                    phase = "close_agreement_unknown"
                else:
                    class InterruptedSet(set):
                        def discard(self, state):
                            super().discard(state)
                            raise RuntimeError("lost unregister result")
                    primary._states = InterruptedSet(primary._states)
                    phase = "unregister_unknown"
                with self.assertRaisesRegex(RuntimeError, "lost"):
                    target.close()
                comm.allgather = gather
                primary._states = set(primary._states)
                self.assertEqual(target._close_phase, phase)
            else:
                target.close()
                self.assertTrue(target.closed)

            # Distinct objects per rank: only the affected rank has a local veto.
            if rank != affected:
                _quarantine.check(pool)
            before = len(comm.calls)
            if replacement:
                # Replace the sole veto holder by a fresh owner at the same rank.
                if count == 3:
                    # The attachment belongs to the resource manager. Replace all
                    # participant registries and endpoints, retaining only the table.
                    attachment = pool._native
                    original = attachment._hse_allocation_roster
                    self.assertIsNotNone(original)
                    comm = NS(size=3, allgather=replacement_group.endpoint(rank), calls=[])
                    if pins == 0:
                        # Destroy the mock records even on retained failed owners.
                        del attachment._hse_allocation_roster
                        pool._allocation_group.roster = None
                        pool = registry(backend=managers[rank])
                        self.assertIsNot(pool._native, attachment)
                        self.assertIsNone(pool._allocation_group.pinned)
                    elif pins == 3 or rank == (affected + 1) % 3:
                        attachment.context = NS(solver_comm=comm)
                        pool = registry(attachment)
                    else:
                        pool = registry()
                    initial_pin = pool._allocation_group.pinned
                    self.assertIsNone(pool._allocation_group.roster)
                    independent = model(registry(backend=NS()))
                    before = 0
                elif rank in replaced:
                    pool = registry()
                primary = model(pool)  # identical parameters and serial on every rank
                if failure == "standalone":
                    pool = pool._native
                    primary = NativeFastHSEModel(pool, library(), work, .01, 8,
                                                 "hse_taylor4", "same", manifest, manager=managers[rank])
                with self.assertRaisesRegex(RuntimeFailure, "membership changed"):
                    if failure != "registry":
                        primary.new_state()
                    else:
                        pool.open_model(None, .01)
                with self.assertRaisesRegex(InputError, "quarantined"):
                    _quarantine.check(pool)
                with self.assertRaisesRegex(RuntimeFailure, "membership changed"):
                    primary.new_state()
                self.assertEqual(len(comm.calls), before)
                if count == 3:
                    self.assertEqual(managers[rank]._hse_managed_roster, original)
                    managers[rank]._create.assert_not_called()
                    if pins:
                        self.assertEqual(attachment._hse_allocation_roster, original)
                    else:
                        self.assertFalse(hasattr(attachment, "_hse_allocation_roster"))
                    self.assertEqual(primary._allocation_group.pinned, initial_pin)
                fresh = independent.new_state()
                fresh.close()
                self.assertTrue(fresh.closed)
                return id(pool)
            if failure:
                # Except for the full-group timeout, the only veto holder drops out.
                if not full and rank == affected:
                    return None
                remaining = survivors.endpoint(rank if full else rank - int(rank > affected))

                def incomplete(value):
                    responses = remaining(value)
                    if failure in ("exception", "timeout_all"):
                        raise TimeoutError("follow-up timed out")
                    return responses

                comm.allgather = incomplete
                if failure == "shrink":
                    comm.size = 2
                reason = "follow-up timed out" if failure in ("exception", "timeout_all") else "expected 3"
                with self.assertRaisesRegex(RuntimeFailure, reason):
                    if full:
                        pool.open_model(None, .01)
                    else:
                        primary.new_state()
                # A later full response with no remote veto must not clear local isolation.
                def recovered(value):
                    replies = remaining(value)
                    if not full:
                        # Simulate the original rank returning with no veto.
                        member = group.rows[0][affected][0]
                        replies.insert(affected, (member, value[1], None, *value[3:]))
                    return replies

                comm.size = 3
                comm.allgather = recovered
                for request in (primary.new_state, peer.new_state, lambda: pool.open_model(None, .01)):
                    with self.assertRaisesRegex(InputError, "quarantined"):
                        request()
                self.assertEqual(len(comm.calls), before)
                return id(pool)

            messages = []
            for request in (primary.new_state, peer.new_state, lambda: pool.open_model(None, .01),
                            primary.new_state):
                with self.assertRaisesRegex(InputError, "quarantined") as rejection:
                    request()
                messages.append(str(rejection.exception))
            self.assertEqual(len(comm.calls), before)
            sibling.close()
            self.assertTrue(sibling.closed)
            fresh = independent.new_state()
            self.assertEqual(fresh.handle, target.handle)
            fresh.close()
            self.assertTrue(fresh.closed)
            return messages

        with patch.dict(_quarantine._held, clear=True), patch(
                "salmonpy._native_group._directory_call", new=boundary):
            with ThreadPoolExecutor(max_workers=3) as workers:
                results = list(workers.map(participant, range(3)))
            if replacement:
                if count == 3:
                    first = replacement_group.rows[0].values()
                    self.assertEqual(sum(packet[3] is not None for packet in first), pins)
                    if pins == 0:
                        self.assertTrue(all(p[1] is None and p[4] is not None for p in first))
                records = _quarantine.report()
                self.assertEqual(len(records), 4)
                votes = [r for r in records if r["phase"] == "allocation_agreement_unknown"]
                self.assertEqual(len(votes), 3)
                self.assertCountEqual([r["pool_id"] for r in votes], results)
                for vote in votes:
                    self.assertIn("membership changed", vote["reason"])
                    if pins == 0:
                        self.assertIn("resource manager roster mismatch", vote["reason"])
                    elif count == 3:
                        self.assertIn("attachment roster mismatch", vote["reason"])
                    self.assertIn(f"ranks without prior roster: {replaced}", vote["reason"])
                return
            if failure:
                records = _quarantine.report()
                self.assertEqual(len(records), 4 if full else 3)
                self.assertEqual(results[affected] is not None, full)
                held = {r["pool_id"]: r for r in records if r["phase"] == "allocation_agreement_unknown"}
                self.assertEqual(len(held), 3 if full else 2)
                for pool_id in filter(None, results):
                    record = held[pool_id]
                    self.assertEqual(record["phase"], "allocation_agreement_unknown")
                    self.assertIn("follow-up timed out" if failure in ("exception", "timeout_all") else "expected 3",
                                  record["reason"])
                self.assertEqual(sum(r["phase"] == "close_agreement_unknown" for r in records), 1)
                return
            self.assertEqual(len(_quarantine.report()), 1)
            phase = _quarantine.report()[0]["phase"]
            votes = [None] * 3
            votes[affected] = "HSE allocation pool quarantined at " + phase
            self.assertEqual(results, [[str(votes)] * 4] * 3)
