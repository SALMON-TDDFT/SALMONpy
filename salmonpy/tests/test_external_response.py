"""Test the common A/J lifecycle using independent in-memory workers only."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from salmonpy.external_response import (Completion, EndpointResponse, ExternalResponseState,
                                        InitialResponse, bind_external)


class MockWorker:
    def __init__(self, current):
        self.initialize = Mock(return_value=InitialResponse(.05, 2, 0., current))
        self.advance = Mock(side_effect=lambda request, timeout: EndpointResponse(
            request.step, request.start, request.end, tuple(-2*a for a in request.A_end)))
        self.finish = Mock(return_value=Completion(2, 0))
        self.close = Mock()


class ExternalResponseTests(unittest.TestCase):
    def test_independent_points_and_feedback(self):
        left, right = MockWorker((1., 2., 3.)), MockWorker((4., 5., 6.))
        factory = Mock(side_effect=[left, right])
        binding = bind_external(key='Si', identity='fixed-inputs', backend_identity='mock/1', worker_factory=factory)
        initial = binding.provider.prepare(None)
        factory.assert_not_called()
        a = binding.backend.create_state(initial, 1, .05, None)
        b = binding.backend.create_state(initial, 2, .05, None)
        first = tuple(-.01*j for j in a.initial_current)
        j = a.step(first)
        second = tuple(x-.01*y for x, y in zip(first, j))
        self.assertEqual(a.step(second), tuple(-2*x for x in second))
        r1, r2 = [call.args[0] for call in left.advance.call_args_list]
        self.assertEqual((r1.step, r1.start, r1.end, r1.A_start, r1.A_end), (1, 0., .05, (0., 0., 0.), first))
        self.assertEqual((r2.step, r2.start, r2.end, r2.A_start, r2.A_end), (2, .05, .1, first, second))
        self.assertEqual(a.accepted_step, 2)
        self.assertEqual(b.current, (4., 5., 6.))
        right.advance.assert_not_called()
        left.finish.assert_called_once_with(120.)
        a.close(); a.close(); b.close()
        left.close.assert_called_once_with(); right.close.assert_called_once_with()

    def test_bad_initialization(self):
        good = InitialResponse(.05, 2, 0., (0., 0., 0.))
        for bad in (replace(good, dt=.1), replace(good, time=.05), replace(good, last_step=0),
                    replace(good, last_step=True), replace(good, current=(0., float('nan'), 0.))):
            with self.subTest(bad=bad):
                w = MockWorker((0., 0., 0.)); w.initialize.return_value = bad
                with self.assertRaises(ValueError): ExternalResponseState(w, dt=.05)
                w.close.assert_called_once_with(); w.advance.assert_not_called()

    def test_bad_response_never_committed(self):
        good = EndpointResponse(1, 0., .05, (1., 2., 3.))
        for bad in (replace(good, step=2), replace(good, start=.01), replace(good, end=.1),
                    replace(good, current=(float('inf'), 0., 0.)), None):
            with self.subTest(bad=bad):
                w = MockWorker((0., 0., 0.)); w.advance.side_effect = None; w.advance.return_value = bad
                s = ExternalResponseState(w, dt=.05)
                with self.assertRaises(ValueError): s.step((1., 2., 3.))
                self.assertEqual(s.accepted_step, 0); self.assertEqual(s.current, (0., 0., 0.))
                with self.assertRaises(RuntimeError): s.step((1., 2., 3.))
                w.advance.assert_called_once(); w.close.assert_called_once()

    def test_final_endpoint_requires_successful_completion(self):
        for outcome in (Completion(1, 0), Completion(2, 3), None):
            with self.subTest(outcome=outcome):
                w = MockWorker((0., 0., 0.)); w.finish.return_value = outcome
                s = ExternalResponseState(w, dt=.05); accepted = s.step((1., 2., 3.))
                with self.assertRaises((ValueError, RuntimeError)): s.step((4., 5., 6.))
                self.assertEqual(s.accepted_step, 1); self.assertEqual(s.current, accepted)
                w.close.assert_called_once(); w.finish.assert_called_once()

    def test_transport_failure_and_invalid_field(self):
        w = MockWorker((0., 0., 0.)); w.advance.side_effect = TimeoutError('missing response')
        s = ExternalResponseState(w, dt=.05, timeout=.1)
        with self.assertRaises(TimeoutError): s.step((1., 2., 3.))
        w.advance.assert_called_once(); w.close.assert_called_once()
        w = MockWorker((0., 0., 0.)); s = ExternalResponseState(w, dt=.05)
        with self.assertRaises(ValueError): s.step((1., 2., float('nan')))
        w.advance.assert_not_called(); w.close.assert_called_once()

    def test_rank_and_identity_admission(self):
        factory = Mock()
        binding = bind_external(key='Si', identity='fixed', backend_identity='mock/1', worker_factory=factory)
        with self.assertRaises(ValueError):
            binding.backend.create_state(factory, 1, .05, SimpleNamespace(solver_comm=SimpleNamespace(size=2)))
        with self.assertRaises(ValueError): binding.backend.create_state(factory, 1, 0., None)
        factory.assert_not_called()
        with self.assertRaises(ValueError): bind_external(key='Si', identity='', backend_identity='mock/1', worker_factory=factory)
