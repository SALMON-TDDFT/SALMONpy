import unittest
from types import SimpleNamespace
import numpy as np
from salmonpy.coupled import MultiscaleField, PacketCoupledStepper, CoupledStepper, FieldSubcycledStepper
from salmonpy.maxwell import Multiscale1D
from salmonpy.field_input import FieldContract
from salmonpy.timing import TimeSpec,InputPort,OutputPort
from salmonpy.errors import InputError, failure_info


class PacketCouplingTests(unittest.TestCase):
    def setup_pair(self,*,port=InputPort('A'),output=OutputPort('j'),position=(2,0,0)):
        comm=SimpleNamespace(bcast=lambda x,root=0:x)
        context=SimpleNamespace(group=SimpleNamespace(role='field'),solver_comm=SimpleNamespace(size=1,bcast=comm.bcast),
                                is_leader=True,leaders=comm,field_group=0,plan=SimpleNamespace(point_ids=(10,)))
        field=MultiscaleField(context,Multiscale1D(1,2.,vacuum=(2,2)).new_state(dt=.003,steps=2))
        def agree(error):
            if error:raise InputError(error)
        contract=FieldContract(TimeSpec(.003,(port,),(output,)),{port.quantity: {'A':'A/c:au','E':'E:au','H':'H:au'}[port.quantity]},position,'custom')
        r=SimpleNamespace(context=context,dt=.003,closed=False,failed=False,step_index=0,_field_contracts={10:contract},agree=agree)
        def step_fields(packets):
            contract.validate(packets[10],step_index=r.step_index+1)
            r.step_index+=1
            return np.zeros((1,3))
        r.step_fields=step_fields
        return r,field

    def test_unavailable_clocks_ports_positions_reject_before_update(self):
        for opts in ({'port':InputPort('E')},{'port':InputPort('H')},{'output':OutputPort('j',offset=.5)},{'position':(0,0,0)}):
            r,f=self.setup_pair(**opts)
            with self.subTest(opts=opts),self.assertRaises(InputError):PacketCoupledStepper(r,f)
            self.assertEqual(f.step_index,0);self.assertEqual(r.step_index,0)

        from dataclasses import replace
        from unittest.mock import patch
        with patch('subprocess.Popen', side_effect=AssertionError('admission must not launch')):
            for failure in ('closed', 'used_response', 'used_field', 'wrong_points',
                            'position_unit', 'clock_origin', 'clock_offset', 'input_unit'):
                response, field = self.setup_pair()
                contract = response._field_contracts[10]
                if failure == 'closed':
                    response.closed = True
                elif failure == 'used_response':
                    response.step_index = 1
                elif failure == 'used_field':
                    field.state.step(np.zeros((1, 3)))
                elif failure == 'wrong_points':
                    field.point_ids = (99,)
                elif failure == 'position_unit':
                    response._field_contracts[10] = replace(contract, position_unit='angstrom')
                elif failure == 'clock_origin':
                    response._field_contracts[10] = replace(contract, timing=replace(contract.timing, t0=.1))
                elif failure == 'clock_offset':
                    response._field_contracts[10] = replace(contract, timing=replace(contract.timing, clock_offset=.5))
                else:
                    response._field_contracts[10] = replace(
                        contract, units={'A': 'SI:V*s/m'},
                        timing=replace(contract.timing, inputs=(InputPort('A', unit='SI:V*s/m'),)))
                old_field_step = field.step_index
                old_response_step = response.step_index
                before_A = field.A.copy()
                with self.subTest(failure=failure):
                    with self.assertRaises(InputError):
                        PacketCoupledStepper(response, field)
                    self.assertEqual(field.step_index, old_field_step)
                    self.assertEqual(response.step_index, old_response_step)
                    np.testing.assert_array_equal(field.A, before_A)
            response, field = self.setup_pair()
            repaired = PacketCoupledStepper(response, field)
            self.assertEqual(repaired.timing['schema'], 'salmonpy.packet-coupling/1')
            self.assertEqual(repaired.timing['field_kind'], 'Multiscale1D')
            self.assertEqual(field.step_index, 0)

    def test_lagged_E_and_endpoint_A(self):
        for port in (InputPort('A'),InputPort('E',lag=1)):
            r,f=self.setup_pair(port=port)
            driver=PacketCoupledStepper(r,f)
            result=driver.step()
            self.assertEqual(result['current_time'],.003)
            self.assertEqual(result['samples']['E'].times[0],0.)
            driver.step()
            with self.assertRaises(InputError):driver.step()
            self.assertEqual(f.step_index,2)

    def test_failure_after_field_advance_invalidates_response(self):
        r,f=self.setup_pair()
        def fail(packets):raise RuntimeError('injected callback error')
        r.step_fields=fail
        driver=PacketCoupledStepper(r,f)
        with self.assertRaisesRegex(InputError, "injected callback error") as caught:
            driver.step()
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)
        self.assertTrue(r.failed);self.assertEqual(f.step_index,1)
        with self.assertRaises(InputError):driver.step()


    def test_current_physical_metadata_rejected_before_update(self):
        for metadata in ({'unit': 'SI:A/m2'}, {'axes': ('point', 'xyz')},
                         {'convention': 'electron-number-current-density'},
                         {'gauge': 'custom'}, {'spatial_sampling': 'cell-average'}):
            r, field = self.setup_pair(output=OutputPort('j', **metadata))
            with self.subTest(metadata=metadata), self.assertRaises(InputError):
                PacketCoupledStepper(r, field)
            self.assertEqual(field.step_index, 0)
            self.assertEqual(r.step_index, 0)


class PacketHistoryTests(unittest.TestCase):
    def driver(self, field_rank, fault, kind=PacketCoupledStepper):
        class FaultyCurrent(np.ndarray):
            def copy(self):
                raise MemoryError("history copy")

        r = SimpleNamespace(closed=False, failed=False, step_index=0, dt=.1,
                            states={}, _adapters={}, _A=np.zeros((1, 3)),
                            _measurements=SimpleNamespace(seconds={}, calls={}, errors=[]))
        driver = object.__new__(kind)
        driver.response = r
        driver.step_index = 0
        driver.timing = dict(needs_H=False, current_offset=0., electronic_clock_offset='0',
                             electronic_time_origin_au=0.)
        if kind is FieldSubcycledStepper:
            driver._sampling = 'per-optical-step'
            driver.field_steps = 3
            driver.current_policy = 'hold-last-accepted'
            driver._previous_J = None
        driver._merge_response_admission = False
        driver.J = np.zeros((1, 3))
        if fault == "previous":
            driver.J = driver.J.view(FaultyCurrent)
        driver.field = None
        if field_rank:
            field = SimpleNamespace(closed=False, failed=False, step_index=0, capacity=6,
                                    point_ids=(), sample_fields=lambda: {})
            field.A, field.E = np.zeros((1, 3)), np.zeros((1, 3))
            field.dt = r.dt / getattr(driver, 'field_steps', 1)
            if fault == "field":
                field.E = field.E.view(FaultyCurrent)
            def advance(j):
                field.step_index += 1
                return field.A
            field.advance = field.advance_owned = advance
            driver.field = field

        def respond(packets):
            r.step_index += 1
            current = np.ones((1, 3))
            return current.view(FaultyCurrent) if fault == "charge" else current
        r.step = r.step_fields = respond
        return driver

    def test_collective_history_failure(self):
        for kind in (PacketCoupledStepper, CoupledStepper, FieldSubcycledStepper):
            for fault in ("previous", "charge", "field", None):
                if kind is PacketCoupledStepper and fault == "field":
                    continue
                with self.subTest(kind=kind.__name__, fault=fault):
                    self._run_history_case(kind, fault)

    def _run_history_case(self, kind, fault):
        from concurrent.futures import ThreadPoolExecutor
        if __package__:
            from .test_direct_response import Domain
        else:
            from test_direct_response import Domain

        world = Domain(3)

        def run(rank):
            comm = world.endpoint(rank)
            driver = self.driver(rank < 2, fault if rank == 1 else None, kind)
            r = driver.response
            r.context = SimpleNamespace(is_leader=rank != 1,
                                        group=SimpleNamespace(role='field' if rank < 2 else 'material'))

            def agree(error):
                first = next((e for e in comm.allgather(error) if e), None)
                if first:
                    raise InputError(first)
            r.agree = agree
            old = driver.J
            if fault:
                with self.assertRaisesRegex(InputError, "history copy"):
                    driver.step()
                self.assertTrue(r.failed)
                self.assertIs(driver.J, old)
                self.assertEqual(driver.step_index, 0)
                if kind is FieldSubcycledStepper:
                    self.assertIsNone(driver._previous_J)
                with self.assertRaisesRegex(InputError, "unusable|not usable|not synchronized"):
                    driver.step()
                self.assertEqual(r.step_index, 1)
            else:
                result = driver.step()
                self.assertEqual(driver.step_index, 1)
                if rank < 2:
                    result['J_previous'][:] = 9
                    result['J_charge'][:] = 9
                    if kind is FieldSubcycledStepper:
                        np.testing.assert_array_equal(driver._previous_J, 0.)
                        self.assertEqual(result['field_step'], 3)
                    np.testing.assert_array_equal(old, 0.)
                    np.testing.assert_array_equal(driver.J, 1.)
                else:
                    self.assertIsNone(result)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(run, range(3)))

    def test_response_and_history_share_one_vote(self):
        from concurrent.futures import ThreadPoolExecutor
        if __package__:
            from .test_direct_response import Domain
        else:
            from test_direct_response import Domain

        def run(rank):
            comm = world.endpoint(rank)
            driver = self.driver(rank < 2, None, kind)
            r = driver.response
            r.context = SimpleNamespace(is_leader=rank != 1,
                                        group=SimpleNamespace(role='field' if rank < 2 else 'material'))
            r.execution_mode = mode
            driver._merge_response_admission = merged
            votes = []
            def agree(error):
                votes.append(error)
                first = next((msg for msg in comm.allgather(error) if msg), None)
                if first:
                    raise InputError(first)
            r.agree = agree
            respond = r.step_fields
            def update(payload, error=None, field_packets=False):
                self.assertIsNone(error)
                current = respond(payload)
                if rank == failed_rank:
                    raise MemoryError("local response failure")
                return current
            r.step = r.step_fields = r._step_from_field = update
            old = driver.J
            if failed_rank is None:
                driver.step()
                self.assertEqual(driver.step_index, 1)
                self.assertFalse(r.failed)
            else:
                with self.assertRaisesRegex(InputError, "local response failure") as caught:
                    driver.step()
                info = failure_info(caught.exception)
                self.assertEqual(info['scope'], 'coupled')
                self.assertEqual(info['recovery'], 'stop')
                self.assertIsNone(info['state_preserved'])
                self.assertTrue(r.failed)
                self.assertIs(driver.J, old)
                self.assertEqual(driver.step_index, 0)
                if kind is FieldSubcycledStepper:
                    self.assertIsNone(driver._previous_J)
            # Preflight in checked mode, separate admission if unmerged, one final vote.
            self.assertEqual(len(votes), int(mode == "checked") + int(not merged) + 1)

        for kind in (CoupledStepper, PacketCoupledStepper, FieldSubcycledStepper):
            for mode, merged in (("checked", True), ("checked", False), ("performance", False)):
                for failed_rank in (None, 0, 1, 2):
                    world = Domain(3)
                    with self.subTest(kind=kind.__name__, mode=mode, merged=merged, rank=failed_rank):
                        with ThreadPoolExecutor(3) as pool:
                            list(pool.map(run, range(3)))

    def test_concurrent_failures_report_one_decision(self):
        from concurrent.futures import ThreadPoolExecutor
        if __package__:
            from .test_direct_response import Domain
        else:
            from test_direct_response import Domain

        def run(rank):
            comm = world.endpoint(rank)
            driver = self.driver(rank < 2, 'previous' if rank == 0 else None, kind)
            r = driver.response
            r.context = SimpleNamespace(is_leader=rank != 1,
                                        group=SimpleNamespace(role='field' if rank < 2 else 'material'))
            def agree(message):
                first = next((e for e in comm.allgather(message) if e), None)
                if first:
                    raise InputError(first)
            r.agree = agree
            def fail(payload):
                raise RuntimeError("material callback")
            if rank == 2:
                r.step = r.step_fields = fail
            with self.assertRaisesRegex(InputError, 'history copy') as caught:
                driver.step()
            self.assertTrue(r.failed)
            self.assertEqual(driver.step_index, 0)
            self.assertIs(type(caught.exception.__cause__), (MemoryError, type(None), RuntimeError)[rank])
            return str(caught.exception)

        for kind in (CoupledStepper, PacketCoupledStepper, FieldSubcycledStepper):
            world = Domain(3)
            with self.subTest(kind=kind.__name__), ThreadPoolExecutor(3) as pool:
                self.assertEqual(len(set(pool.map(run, range(3)))), 1)

    def test_protected_rank_local_failure_and_retry(self):
        from concurrent.futures import ThreadPoolExecutor
        from salmonpy.stepping import StepTarget, StepRecoveryError
        if __package__:
            from .test_direct_response import Domain
        else:
            from test_direct_response import Domain

        def run(rank):
            comm = world.endpoint(rank)
            def exchange(op, value):
                rows = comm.allgather((op, value))
                self.assertEqual([name for name, _ in rows], [op, op])
                return [v for _, v in rows]
            def agree(error):
                errors = exchange('response.agree', error)
                if any(errors):
                    raise InputError(next(e for e in errors if e))

            driver = self.driver(True, 'charge' if fault == 'history' and rank == 0 else None, kind)
            r, field = driver.response, driver.field
            r.context = SimpleNamespace(closed=False, is_leader=rank == 0,
                group=SimpleNamespace(role='field'),
                solver_comm=SimpleNamespace(gather=lambda v, root: exchange('guard.gather', v),
                                            bcast=lambda v, root: exchange('guard.bcast', v)[root]),
                leaders=SimpleNamespace(allgather=lambda v: [v]))
            r.agree = agree
            r.execution_mode = mode
            driver._merge_response_admission = True
            respond = r.step_fields
            def update(payload, error, field_packets):
                agree(error)
                current = respond(payload)
                if fault in ('response', 'rollback') and rank == 1:
                    raise MemoryError('local response failure')
                return current
            r._step_from_field = update
            old = driver.J
            def rollback(n):
                if rank == 0 and fault == 'rollback':
                    raise RuntimeError('peer rollback failed')
                field.step_index = n
            targets = [StepTarget('field', field, lambda: field.step_index, rollback)]
            with self.assertRaises(StepRecoveryError) as caught:
                driver.step_protected(targets)
            exc = caught.exception
            self.assertEqual(exc.phase, 'operation')
            info = failure_info(exc)
            if fault == 'rollback':
                self.assertTrue(r.failed and field.failed)
                self.assertFalse(info['state_preserved'] or info['retry_authorized'])
                self.assertEqual(info['recovery'], 'stop')
                return info
            self.assertEqual(info['recovery'], 'retry_step')
            self.assertTrue(info['mpi_consistent'] and info['state_preserved'])
            self.assertFalse(info['retry_authorized'])
            self.assertTrue(exc.original_preserved)
            self.assertFalse(exc.cleanup_errors or r.failed or r._protected_step)
            self.assertEqual((field.step_index, r.step_index, driver.step_index), (0, 0, 0))
            self.assertIs(driver.J, old)
            self.assertEqual(len(exc.errors), 1)
            self.assertIn('local response failure' if fault == 'response' else 'history copy', exc.errors[0])
            def retry(payload, error, field_packets):
                agree(error)
                return np.asarray(respond(payload))
            r._step_from_field = retry
            result = driver.step_protected(targets)
            self.assertEqual((field.step_index, r.step_index, driver.step_index), (1, 1, 1))
            np.testing.assert_array_equal(result['J_charge'], 1.)
            return exc.errors

        for kind in (CoupledStepper, PacketCoupledStepper):
            for mode in ('checked', 'performance'):
                for fault in ('response', 'history', 'rollback'):
                    world = Domain(2)
                    with self.subTest(kind=kind.__name__, mode=mode, fault=fault), ThreadPoolExecutor(2) as pool:
                        first, second = pool.map(run, range(2))
                        self.assertEqual(first, second)

    def test_mixed_owner_failures(self):
        from salmonpy.errors import NumericalError, _step_error
        from salmonpy.stepping import StepTarget, StepRecoveryError

        for fault, expected, preserved in (
                ('partial', 'coupled_restored', True),
                ('rollback', 'coupled_rollback_failed', False),
                ('cleanup', 'coupled_cleanup_failed', True),
                ('release', 'coupled_release_failed', False)):
            with self.subTest(fault=fault):
                driver = self.driver(True, None, CoupledStepper)
                r = driver.response
                comm = SimpleNamespace(gather=lambda x, root: [x], allgather=lambda x: [x],
                                       bcast=lambda x, root: x)
                r.context = SimpleNamespace(closed=False, is_leader=True, solver_comm=comm,
                                            leaders=comm, group=SimpleNamespace(role='field'))
                def agree(error):
                    if error:
                        raise InputError(error)
                r.agree = agree
                ld, td = SimpleNamespace(step_index=0), SimpleNamespace(step_index=0)
                r.states = {'ld': ld, 'td': td}
                def update(payload):
                    ld.step_index += 1
                    if fault != 'release':
                        raise _step_error(NumericalError('TDDFT restored'), 'step_restored')
                    td.step_index += 1
                    r.step_index += 1
                    return np.ones((1, 3))
                r.step = update
                def target(key, owner):
                    def restore(n):
                        if key == 'ld' and fault == 'rollback':
                            raise RuntimeError('LD rollback failed')
                        owner.step_index = n
                    def release(n):
                        if key == 'td' and fault in ('cleanup', 'release'):
                            raise RuntimeError('token release failed')
                    return StepTarget(key, owner, lambda: owner.step_index, restore, release)
                targets = [target('field', driver.field), target('ld', ld), target('td', td)]
                with self.assertRaises(InputError):
                    driver.step_protected(targets[:-1])
                self.assertEqual((driver.field.step_index, ld.step_index, td.step_index), (0, 0, 0))
                with self.assertRaises(StepRecoveryError) as caught:
                    driver.step_protected(targets)
                info = failure_info(caught.exception)
                self.assertEqual(info['failure_class'], expected)
                self.assertIs(info['state_preserved'], preserved)
                self.assertFalse(info['retry_authorized'])
                self.assertEqual(r.failed, fault != 'partial')
                if preserved:
                    self.assertEqual((driver.field.step_index, ld.step_index, td.step_index), (0, 0, 0))
                if r.failed:
                    self.assertEqual(info['recovery'], 'stop')
                    with self.assertRaises(InputError):
                        driver.step_protected(targets)

    def test_protected_history_rollback_and_retry(self):
        from salmonpy.stepping import StepTarget, StepRecoveryError
        driver = self.driver(True, "charge")
        field, r = driver.field, driver.response
        comm = SimpleNamespace(gather=lambda x, root: [x], allgather=lambda x: [x], bcast=lambda x, root: x)
        r.context = SimpleNamespace(closed=False, is_leader=True, solver_comm=comm, leaders=comm)
        def agree(error):
            if error:
                raise InputError(error)
        r.agree = agree
        old = driver.J
        targets = [StepTarget("field", field, lambda: field.step_index,
                              lambda n: setattr(field, "step_index", n))]
        with self.assertRaises(StepRecoveryError) as caught:
            driver.step_protected(targets)
        self.assertEqual(caught.exception.phase, "operation")
        self.assertTrue(caught.exception.original_preserved)
        self.assertFalse(caught.exception.cleanup_errors or r.failed)
        self.assertEqual((field.step_index, r.step_index, driver.step_index), (0, 0, 0))
        self.assertIs(driver.J, old)
        respond = r.step_fields
        r.step_fields = lambda packets: np.asarray(respond(packets))
        result = driver.step_protected(targets)
        self.assertEqual((field.step_index, r.step_index, driver.step_index), (1, 1, 1))
        np.testing.assert_array_equal(result["J_charge"], 1.)

    def test_omitted_frame_preserves_next_step(self):
        from unittest.mock import patch
        for kind in (CoupledStepper, PacketCoupledStepper, FieldSubcycledStepper):
            for mode in ('checked', 'performance'):
                def run(skip):
                    d = self.driver(True, None, kind)
                    r = d.response
                    r.context = SimpleNamespace(group=SimpleNamespace(role='field'), is_leader=True)
                    r.execution_mode = mode
                    r.agree = self.assertIsNone
                    with patch.object(d, '_history_frame', wraps=d._history_frame) as make:
                        first = d.step(return_frame=not skip)
                        self.assertEqual(first is None, skip)
                        self.assertEqual(make.call_count, int(not skip))
                    return {k: v.tobytes() if isinstance(v, np.ndarray) else v
                            for k, v in d.step().items()}
                with self.subTest(kind=kind, mode=mode):
                    self.assertEqual(run(True), run(False))

    def test_linear_history_is_detached(self):
        driver = self.driver(True, None, FieldSubcycledStepper)
        driver.response.context = SimpleNamespace(group=SimpleNamespace(role='field'), is_leader=True)
        driver.response.agree = self.assertIsNone
        driver.current_policy = 'linear-extrapolation'
        driver.field_dt = driver.field.dt
        driver._initial_E = driver.field.E.copy()
        driver.field.current_rows = None
        driver._current_mix = driver._endpoint_mix = lambda a, b, c, w, checked: a + w * (b - c)
        frame = driver.step()
        frame['J_previous'][:] = 99
        frame['J_charge'][:] = 99
        np.testing.assert_allclose(driver._current_at_substep(0), 1 + 1/6)

    def test_performance_history_failure_uses_abort(self):
        for kind in (PacketCoupledStepper, CoupledStepper, FieldSubcycledStepper):
            with self.subTest(kind=kind.__name__):
                self._assert_abort(kind)

    def _assert_abort(self, kind):
        driver = self.driver(True, "previous", kind)
        r = driver.response
        r.context = SimpleNamespace(is_leader=False, group=SimpleNamespace(role="field"))
        driver._merge_response_admission = True
        r.execution_mode = "performance"
        r.agree = lambda error: self.fail("unexpected vote")
        r._step_from_field = lambda payload, error, field_packets: r.step_fields(payload)
        def abort(exc):
            raise RuntimeError("mock abort") from exc
        r._abort_step = abort
        with self.assertRaisesRegex(RuntimeError, "mock abort") as caught:
            driver.step()
        self.assertIsInstance(caught.exception.__cause__, MemoryError)
        self.assertTrue(r.failed)
        self.assertEqual(driver.step_index, 0)
