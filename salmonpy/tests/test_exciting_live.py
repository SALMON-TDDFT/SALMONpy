"""Synthetic A/J exchange only; no electronic solver or MPI launch."""
from io import StringIO
import hashlib
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from salmonpy.exciting_live import (
    ExcitingLiveState, ExcitingTransport, bind_exciting, open_exciting_transport,
)
from salmonpy.material_response import _StepAdapter


C = 299792458. * 2.418884326509e-17 / 0.52917721067e-10
READY = f'EXCITING_AJ READY 0.05 {C:.17g} 2 1\n'
J0 = 'EXCITING_AJ J0 0 0.1 0.2 0.3\n'
J1 = 'EXCITING_AJ J 1 0 0.05 1 -2 3\n'
J2 = 'EXCITING_AJ J 2 0.05 0.1 -4 5 6\n'
DONE = 'EXCITING_AJ DONE 2\n'


def transport(reply, code=0):
    return ExcitingTransport(StringIO(), iter(reply.splitlines(True)), Mock(), Mock(return_value=code))


class ExcitingLiveTests(unittest.TestCase):
    def test_material_binding_and_feedback(self):
        first = transport('initializing\n'+READY+J0+J1+J2+DONE)
        second = transport(READY+J0+J1+J2+DONE)
        factory = Mock(side_effect=[first, second])
        binding = bind_exciting(key='Si', identity='fixed-test', transport_factory=factory)
        initial = binding.provider.prepare(None)
        factory.assert_not_called()
        state = binding.backend.create_state(initial, 10, .05, None)
        other = binding.backend.create_state(initial, 20, .05, None)
        np.testing.assert_array_equal(state.initial_current, [.1, .2, .3])
        self.assertEqual(state.timing.dt, .05)
        adapter = _StepAdapter(state)
        # Model the field owner taking the last accepted charge current as feedback.
        a1 = -0.01 * np.asarray(state.initial_current)
        j1 = adapter.step(a1)
        np.testing.assert_array_equal(j1, [1., -2., 3.])
        a2 = a1 - .01 * np.asarray(j1)
        np.testing.assert_array_equal(adapter.step(a2), [-4., 5., 6.])
        rows = [line.split() for line in first.send.getvalue().splitlines()]
        self.assertEqual([row[:2] for row in rows], [['A', '1'], ['A', '2']])
        np.testing.assert_array_equal([float(x) for x in rows[0][2:4]], [0., .05])
        np.testing.assert_array_equal([float(x) for x in rows[1][2:4]], [.05, .1])
        np.testing.assert_array_equal([float(x) for x in rows[0][4:]], C*a1)
        np.testing.assert_array_equal([float(x) for x in rows[1][4:]], C*a2)
        first.finish.assert_called_once_with(120.)
        self.assertEqual(second.send.getvalue(), '')
        self.assertEqual(other.current, (.1, .2, .3))
        self.assertEqual(factory.call_args_list[0].args, (10,))
        self.assertEqual(factory.call_args_list[1].args, (20,))
        state.close()
        state.close()
        other.close()
        first.close.assert_called_once_with()
        second.close.assert_called_once_with()

    def test_response_session_material_dispatch(self):
        from salmonpy.distributed import SolverGroup
        from salmonpy.material_response import ResponseSession

        for mode in ('checked', 'performance'):
            with self.subTest(mode=mode):
                stream = transport(READY+J0+J1+J2+DONE)
                binding = bind_exciting(key='Si', identity='fixed', transport_factory=lambda point: stream)
                comm = SimpleNamespace(size=1, rank=0, allgather=Mock(side_effect=lambda v: [v]))
                context = SimpleNamespace(group=SolverGroup('Si', (1,), (10,)), solver_comm=comm,
                                          is_leader=True)
                state = binding.backend.create_state(binding.provider.prepare(context), 10, .05, context)
                session = object.__new__(ResponseSession)
                session.context = context
                session._execution_mode = mode
                session.bindings = {10: binding}
                session._group_factories = {}
                session._adapters = {10: _StepAdapter(state)}
                a = np.zeros((1, 3))
                with patch.dict('sys.modules', {'mpi4py': SimpleNamespace(MPI=SimpleNamespace(SUM='sum'))}):
                    for expected in ((1., -2., 3.), (-4., 5., 6.)):
                        result, error, origin = session._material_update(
                            a, None, field_packets=False, fail_fast=mode == 'performance')
                        self.assertIsNone(error)
                        self.assertIsNone(origin)
                        np.testing.assert_array_equal(result[0], expected)
                        a -= .01*result
                if mode == 'performance':
                    comm.allgather.assert_not_called()
                second = stream.send.getvalue().splitlines()[1].split()
                np.testing.assert_array_equal(list(map(float, second[4:])), C*(-.01*np.array([1., -2., 3.])))
                state.close()

    def test_bad_setup_closes_before_sending(self):
        for reply in (READY.replace('0.05', '0.04'), READY.replace(f'{C:.17g}', '1'),
                      READY+J0.replace('0.1', 'nan'), READY+J0.replace('J0 0', 'J0 1'), READY):
            with self.subTest(reply=reply):
                stream = transport(reply)
                with self.assertRaises((ValueError, RuntimeError)):
                    ExcitingLiveState(stream, dt=.05)
                self.assertEqual(stream.send.getvalue(), '')
                stream.close.assert_called_once_with()

    def test_bad_response_stops_later_intervals(self):
        for reply in (J1.replace('J 1', 'J 2'), J1.replace('0.05', '0.07'),
                      J1.replace('-2', 'inf'), J1.replace(' 3', ''), ''):
            with self.subTest(reply=reply):
                stream = transport(READY+J0+reply)
                state = ExcitingLiveState(stream, dt=.05)
                with self.assertRaises((ValueError, RuntimeError)):
                    state.step((1., 2., 3.))
                self.assertEqual(state.current, state.initial_current)
                with self.assertRaises(RuntimeError):
                    state.step((0., 0., 0.))
                self.assertEqual(len(stream.send.getvalue().splitlines()), 1)
                stream.close.assert_called_once_with()

    def test_bad_field_never_sent(self):
        for a in ((0., 0.), (0., float('nan'), 0.), (0., float('inf'), 0.), (1e308, 0., 0.)):
            stream = transport(READY+J0+J1)
            state = ExcitingLiveState(stream, dt=.05)
            with self.assertRaises(ValueError):
                state.step(a)
            self.assertEqual(stream.send.getvalue(), '')
            stream.close.assert_called_once_with()

    def test_final_exit_and_done_required(self):
        for tail, code in (('', 0), (DONE.replace('2', '1'), 0), (DONE, 7)):
            stream = transport(READY+J0+J1+J2+tail, code)
            state = ExcitingLiveState(stream, dt=.05)
            state.step((0., 0., 0.))
            with self.assertRaises((ValueError, RuntimeError)):
                state.step((0., 0., 0.))
            self.assertEqual(state.current, (1., -2., 3.))
            stream.close.assert_called_once_with()

    def test_timeout_closes_and_disallows_retry(self):
        unblock = Event()

        def receive():
            yield READY
            yield J0
            unblock.wait(2.)

        close = Mock(side_effect=unblock.set)
        stream = ExcitingTransport(StringIO(), receive(), close, Mock())
        state = ExcitingLiveState(stream, dt=.05, timeout=.03)
        with self.assertRaises(TimeoutError):
            state.step((0., 0., 0.))
        self.assertTrue(unblock.is_set())
        with self.assertRaises(RuntimeError):
            state.step((0., 0., 0.))
        close.assert_called_once_with()

    def test_worker_never_starts_second_reader_after_timeout(self):
        from salmonpy.exciting_live import _ExcitingWorker
        unblock = Event()

        def receive():
            yield READY
            yield J0
            unblock.wait(2.)
            yield J1

        send = StringIO()
        worker = _ExcitingWorker(ExcitingTransport(send, receive(), Mock(), Mock()))
        try:
            worker.initialize(1.)
            request = SimpleNamespace(step=1, start=0., end=.05, A_end=(0., 0., 0.))
            with self.assertRaises(TimeoutError):
                worker.advance(request, .03)
            written = send.getvalue()
            with self.assertRaisesRegex(RuntimeError, 'unavailable'):
                worker.advance(request, .03)
            with self.assertRaisesRegex(RuntimeError, 'unavailable'):
                worker.finish(.03)
            self.assertEqual(send.getvalue(), written)
        finally:
            unblock.set()

    def test_multiple_group_ranks_rejected_before_factory(self):
        factory = Mock()
        backend = bind_exciting(key='Si', identity='fixed', transport_factory=factory).backend
        with self.assertRaises(ValueError):
            backend.create_state(factory, 1, .05, SimpleNamespace(solver_comm=SimpleNamespace(size=2)))
        factory.assert_not_called()

    def test_fixed_hashes_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            program = root / 'exciting'
            program.write_bytes(b'stub')
            inputs = {'input.xml': b'<input/>', 'STATE.OUT': b'gs', 'Si.xml': b'species'}
            for name, data in inputs.items():
                (root / name).write_bytes(data)
            digest = hashlib.sha256(program.read_bytes()).hexdigest()
            manifest = {name: hashlib.sha256(data).hexdigest() for name, data in inputs.items()}
            with patch('subprocess.Popen') as launch:
                for name in manifest:
                    bad = dict(manifest, **{name: '0'*64})
                    with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                        open_exciting_transport(executable=program, executable_sha256=digest,
                                               directory=root, input_sha256=bad)
                with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                    open_exciting_transport(executable=program, executable_sha256='0'*64,
                                           directory=root, input_sha256=manifest)
                launch.assert_not_called()
            self.assertFalse((root / 'salmonpy-aj.stdout.log').exists())

    def test_verified_process_transport_logs_and_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {}
            for name in ('exciting', 'input.xml', 'STATE.OUT', 'Si.xml'):
                path = root / name
                path.write_text(name, encoding='utf-8')
                manifest[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            program_hash = manifest.pop('exciting')
            process = Mock(stdin=StringIO(), stdout=StringIO(READY+J0+J1+J2+DONE+'finished\n'))
            process.wait.return_value = 0
            process.poll.return_value = 0
            with patch('subprocess.Popen', return_value=process) as launch:
                stream = open_exciting_transport(executable=root/'exciting', executable_sha256=program_hash,
                                                  directory=root, input_sha256=manifest)
                state = ExcitingLiveState(stream, dt=.05)
                np.testing.assert_array_equal(state.step((0., 0., 0.)), [1., -2., 3.])
                np.testing.assert_array_equal(state.step((0., 0., 0.)), [-4., 5., 6.])
                state.close()
                self.assertEqual(launch.call_count, 1)
                self.assertEqual(launch.call_args.kwargs['env']['EXCITING_SALMONPY_AJ'], '1')
                self.assertEqual(launch.call_args.kwargs['env']['OMP_NUM_THREADS'], '4')
                process.terminate.assert_not_called()
                self.assertIn('finished', (root/'salmonpy-aj.stdout.log').read_text(encoding='utf-8'))
                with self.assertRaises(FileExistsError):
                    open_exciting_transport(executable=root/'exciting', executable_sha256=program_hash,
                                            directory=root, input_sha256=manifest)
                self.assertEqual(launch.call_count, 1)


if __name__ == '__main__':
    unittest.main()
