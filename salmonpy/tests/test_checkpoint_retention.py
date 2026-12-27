"""Scheduled generation retention with synthetic ranks and in-memory objects only."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import unittest
from unittest.mock import patch

from salmonpy.checkpointing import CheckpointSchedule
from salmonpy.errors import RuntimeFailure
from salmonpy.examples._field_history import (
    _LatestCheckpoint, _VerifiedGeneration, checkpoint_after_step,
)
from test_direct_response import Domain


def receipt(step):
    digest = hashlib.sha256(f'run/new/{step}'.encode()).digest()
    return _VerifiedGeneration('new', step, (7, 1000+step), digest)


class ModelStore:
    """Model ownership checks, rename and cleanup. No paths or filesystem access."""

    def __init__(self):
        self.live = {}
        self.retired = {}
        self.errors = []
        self.peak = 0
        self.foreign = {('previous-run', 1), ('manual', 2), ('observations', 3)}

    def publish(self, candidate):
        self.live[candidate.step] = candidate
        self.peak = max(self.peak, len(self.live) + len(self.retired))

    def apply(self, current, old, fault):
        if old is None:
            return
        if (current.run != old.run or current.step <= old.step
                or self.live.get(current.step) != current or self.live.get(old.step) != old):
            self.errors.append('identity mismatch')
            return
        if fault == 'rename':
            self.errors.append('retirement failed')
            return
        self.retired[old.directory_id] = self.live.pop(old.step)
        if fault == 'cleanup':
            self.errors.append('cleanup incomplete')
            return
        self.retired.pop(old.directory_id)


class RetentionTests(unittest.TestCase):
    def simulate(self, fault=None, enabled=True, reduced=True, timed=False):
        size = 4
        domain = Domain(size)
        store = ModelStore()
        policy = _LatestCheckpoint('new')
        calls = [[] for _ in range(size)]
        attempts = [[] for _ in range(size)]
        now = [0.]
        steps = (2500, 5000, 7500, 10000) if not fault and not timed else (2, 4)
        interval = steps[0]

        def worker(rank):
            comm = domain.endpoint(rank)
            if not reduced:
                from types import SimpleNamespace
                comm = SimpleNamespace(rank=rank, size=size, bcast=comm.bcast, allgather=comm.allgather)
            for name in ('bcast', 'allgather', 'Allreduce'):
                original = getattr(comm, name, None)
                if original is not None:
                    def trace(*args, op=original, label=name, **kwargs):
                        calls[rank].append(label)
                        return op(*args, **kwargs)
                    setattr(comm, name, trace)
            schedule = CheckpointSchedule(comm=comm, interval_steps=interval,
                                          stop_after_seconds=4 if timed else None, started_at=0.)
            def save(step):
                attempts[rank].append(step)
                if step == 4 and rank == 2 and fault in ('write', 'checksum', 'after_publish'):
                    raise OSError(fault)
                if rank:
                    return None
                if step == 4 and fault in ('write', 'checksum'):
                    # Model a writer error already propagated by backend admission.
                    raise OSError('no complete manifest')
                if step == 4 and fault == 'publish':
                    raise OSError(fault)
                candidate = receipt(step)
                if step == 4:
                    if fault == 'foreign':
                        candidate = replace(candidate, run='other')
                    if fault == 'stale':
                        candidate = receipt(2)
                    if fault == 'alias':
                        candidate = replace(candidate, directory_id=receipt(2).directory_id)
                    if fault == 'invalid':
                        candidate = replace(candidate, manifest_sha256=b'')
                    if fault == 'missing':
                        return None
                if fault not in ('foreign', 'stale', 'alias', 'invalid') or step != 4:
                    store.publish(candidate)
                return candidate

            for step in range(1, steps[-1]+1):
                if rank == 0:
                    now[0] = float(step)
                try:
                    stopped = checkpoint_after_step(schedule, step, save,
                                                    retention=policy if enabled else None)
                except RuntimeFailure as exc:
                    return schedule.last_saved_step, str(exc)
                if rank == 0 and enabled:
                    if step not in steps:
                        self.assertIsNone(policy.retirement)
                    if step == 4 and fault in ('old_replaced', 'new_replaced'):
                        target = 2 if fault == 'old_replaced' else 4
                        store.live[target] = replace(receipt(target), manifest_sha256=b'x'*32)
                    store.apply(policy.latest, policy.retirement, fault)
                if stopped:
                    return schedule.last_saved_step, 'stopped'
            return schedule.last_saved_step, None

        with patch('salmonpy.checkpointing.time.monotonic', side_effect=lambda: now[0]), \
                patch('salmonpy.examples._field_history.print'), ThreadPoolExecutor(size) as pool:
            results = list(pool.map(worker, range(size)))
        self.assertEqual(len(set(results)), 1)
        self.assertEqual(attempts, [list(steps)]*size)
        self.assertEqual(store.foreign, {('previous-run', 1), ('manual', 2), ('observations', 3)})
        return store, policy, results[0], calls

    def test_four_saves_and_unchanged_calls(self):
        for reduced in (True, False):
            original, _, _, baseline = self.simulate(enabled=False, reduced=reduced)
            store, policy, outcome, calls = self.simulate(reduced=reduced)
            self.assertEqual(calls, baseline)
            self.assertEqual(outcome, (10000, None))
            self.assertEqual((original.peak, store.peak), (4, 2))
            self.assertEqual(store.live, {10000: receipt(10000)})
            self.assertEqual(policy.latest, receipt(10000))
            self.assertEqual(policy.retirement, receipt(7500))
            self.assertFalse(store.retired)

    def test_failed_generation_never_retires_previous(self):
        for fault in ('write', 'checksum', 'publish', 'after_publish', 'foreign',
                      'stale', 'alias', 'invalid', 'missing'):
            with self.subTest(fault=fault):
                store, policy, (step, error), calls = self.simulate(fault)
                self.assertEqual(step, 2)
                self.assertIn('checkpoint save failed', error)
                self.assertEqual(policy.latest, receipt(2))
                self.assertEqual(store.live[2], receipt(2))
                self.assertIsNone(policy.retirement)
                if fault in ('write', 'checksum', 'publish'):
                    self.assertEqual(set(store.live), {2})
                if fault == 'after_publish':
                    self.assertIn(4, store.live)
                    self.assertEqual(calls, self.simulate(fault, enabled=False)[3])

    def test_retirement_failure_does_not_reverse_commit(self):
        for fault in ('rename', 'cleanup', 'old_replaced', 'new_replaced'):
            with self.subTest(fault=fault):
                store, policy, outcome, _ = self.simulate(fault)
                self.assertEqual(outcome, (4, None))
                self.assertEqual(policy.latest, receipt(4))
                self.assertIn(4, store.live)
                self.assertEqual(len(store.errors), 1)
                if fault == 'cleanup':
                    self.assertEqual(store.retired, {receipt(2).directory_id: receipt(2)})
                else:
                    self.assertIn(2, store.live)

    def test_deadline_save_retires_before_stop(self):
        store, _, outcome, calls = self.simulate(timed=True)
        self.assertEqual(outcome, (4, 'stopped'))
        self.assertEqual(store.live, {4: receipt(4)})
        self.assertEqual(calls, self.simulate(timed=True, enabled=False)[3])
