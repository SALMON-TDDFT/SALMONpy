"""Field observation callbacks with synthetic transactions and rendezvous MPI."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from io import StringIO
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import numpy as np

from salmonpy.material_response import ResponseSession
from salmonpy.native_steps import _NativeBackup
if __package__:
    from .test_direct_response import Domain
else:
    from test_direct_response import Domain
from tools.test_coupled_timestep_mpi import _observation_callbacks


class ObservationCallbacks(unittest.TestCase):
    def test_failed_probe_close_records_failure_once(self):
        from salmonpy.coupled import NativeEHField
        from salmonpy.errors import InputError
        events = []
        field = object.__new__(NativeEHField)
        field.initialized = True
        field.closed = field.failed = False
        field.step_index = field.capacity = 5
        field._manifest = {}
        field.lib = NS(sp_eh_close=lambda: 1121)
        field._call = lambda fn: fn()
        field.native = NS(close=lambda: events.append('released'))
        field._write_manifest = lambda: events.append(field._manifest.copy())
        with self.assertRaisesRegex(InputError, 'incomplete grouped observation'):
            field.close()
        field.close()
        self.assertEqual(events, ['released', dict(status='failed', completed_steps=5,
                                                   failure='incomplete grouped observation output')])

    def simulate(self, mode, *, protected=False, fault=None):
        domain = Domain(3)

        def worker(rank):
            comm = domain.endpoint(rank)
            calls, history, feedback, aborts = [], [], [], []
            context = NS(solver_comm=comm, is_leader=rank == 0,
                         group=NS(name='field', ranks=(4, 6, 9)),
                         _error_comm=NS(Abort=aborts.append))
            response = object.__new__(ResponseSession)
            response.context = context
            response.step_index = 7
            response._execution_mode = mode
            response._protected_step = protected

            def transaction(action):
                calls.append(action)
                return 14 if rank == 2 and (action, fault) in ((0, 'begin'), (2, 'release')) else 0

            def invoke(fn, action):
                return fn(action)

            fast = mode == 'performance' and not protected
            field = NS(lib=NS(tx_protocol=lambda: 1, tx=transaction), native=NS(_live=lambda: None),
                       _call=None if fast else invoke, _call_performance=invoke if fast else None,
                       execution_mode=mode, work=root, closed=False, failed=False, E=np.zeros(3))
            backup = _NativeBackup(field, comm, 'tx', root, ('E',))
            stepper = NS(response=response, field_current=np.array([rank, -0., 1.]), _sample=np.copy)

            def sample():
                self.assertTrue(backup.active)
                if fault == 'sample' and rank == 2:
                    raise ValueError('bad local sample')
                if fault != 'begin':
                    # Numerical reduction remains mandatory for every observer.
                    total = np.empty(1, dtype=np.int64)
                    comm.Allreduce(np.array([rank + 1], dtype=np.int64), total)
                    if not rank:
                        return dict(available=fault != 'budget', energy=int(total[0]))

            observer = NS(sample_step=sample, _names=('energy',))
            before, after = _observation_callbacks(stepper, observer, backup, history, feedback)
            try:
                for n in range(1 if fault else 3):
                    before(field)
                    field.E[:] = [rank, n, -0.]
                    after(field)
            except RuntimeError as exc:
                if not fault:
                    raise
                return aborts, calls, str(exc)
            if fault:
                return aborts, calls, None
            self.assertFalse(backup.active)
            self.assertIsNone(field._step_guard)
            self.assertEqual(calls, [0, 2] * 3)
            self.assertEqual(history, [{'budget': [6]}] * 3 if not rank else [])
            return history, [(v['J_previous'].tobytes(), v['E_at_points'].tobytes()) for v in feedback]

        with TemporaryDirectory() as root, ThreadPoolExecutor(3) as pool:
            ranks = [2] if fault in ('begin', 'sample') else range(3)
            result = list(pool.map(worker, ranks))
        return result, domain.trace

    def test_checked_and_fast_observations_match(self):
        reference, checked = self.simulate('checked')
        actual, fast = self.simulate('performance')
        protected, guarded = self.simulate('performance', protected=True)
        self.assertEqual(reference, actual)
        self.assertEqual(reference, protected)
        self.assertEqual(checked.count('collective'), 3 * 3 * 9)
        self.assertEqual(checked.count('sum'), 9)
        self.assertEqual(guarded.count('collective'), 81)
        self.assertEqual(fast, ['sum'] * 9)

    def test_abort_on_detecting_rank_without_status_vote(self):
        for fault, rank, actions in [('begin', 9, [0]), ('sample', 9, [0]),
                                    ('budget', 4, [0]), ('release', 9, [0, 2])]:
            with self.subTest(fault=fault), redirect_stderr(StringIO()) as log:
                results, trace = self.simulate('performance', fault=fault)
                self.assertNotIn('collective', trace)
                self.assertIn(f'rank={rank} group=field step=8', log.getvalue())
                self.assertEqual([(a, c) for a, c, _ in results if a], [([1], actions)])

    def test_checked_rejection_reaches_peers(self):
        results, trace = self.simulate('checked', fault='budget')
        self.assertEqual(trace.count('collective'), 12)
        for aborts, calls, error in results:
            self.assertFalse(aborts)
            self.assertEqual(calls, [0])
            self.assertIn('available', error)
