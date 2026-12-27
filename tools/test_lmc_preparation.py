"""Manual source-only admission check against the independent LMC reference kit.

No real GS, MPI, MDI, compiler, or network is used. An existing checksum-verified
calculation library performs vector conversion. Temporary oscillator assets
are synthetic. The reference kit path is explicit, never inferred from cwd.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', required=True, type=Path)
    args = parser.parse_args()
    root = args.reference_root.resolve(strict=True)
    if not (root / 'conformance/harness.py').is_file():
        parser.error('reference-root must contain conformance/harness.py')
    sys.path.insert(0, str(root / 'conformance'))
    from harness import Session, PARAMS, prepare_doc, sites, X, DT
    from lmc_ref.driver import check_prepare_report
    import lmc_check
    from salmonpy._lmc import PreparedGroundState, PreparationGate

    class ReferenceAdmission(unittest.TestCase):
        def setUp(self):
            self.tmp = tempfile.TemporaryDirectory(prefix='salmonpy-lmc-review-')
            self.addCleanup(self.tmp.cleanup)
            self.work = Path(self.tmp.name)
            (self.work / 'oscillator.json').write_text(json.dumps(PARAMS), encoding='utf-8')
            self.reviewed, self.review = self.compute()

        def session(self, hooks=None):
            session = Session(str(self.work), hooks=hooks)
            def close():
                session.close()
                self.assertFalse(session.thread.is_alive())
                self.assertIsNone(session.engine_exc)
            self.addCleanup(close)
            session.driver.declare()
            return session

        def validated(self, session, request, report):
            validator = session.driver.validator
            def validate(doc, kind):
                return validator.validate(doc, kind) + lmc_check.semantic_errors(doc, kind)
            def check_actual(request, report):
                check_prepare_report(request, report, validator)
                return []
            return PreparedGroundState.read(request, report, validate=validate, check_actual=check_actual)

        def compute(self):
            session = self.session()
            request = prepare_doc(str(self.work))
            report = session.driver.prepare(request)
            prepared = self.validated(session, request, report)
            review = session.driver.review_record(report, 'test-operator', '2026-12-09T00:00:00+09:00')
            return prepared, review

        def loaded(self, hooks=None):
            session = self.session(hooks)
            original = self.reviewed.report()
            load = {'gs_files': original['gs_files'], 'ground_state_id': original['ground_state_id']}
            request = prepare_doc(str(self.work), mode='load', load=load)
            report = session.driver.prepare(request)
            return session, self.validated(session, request, report)

        def accept(self, gate, session, review):
            return gate.accept(
                review, reviewed=self.reviewed,
                validate=lambda doc, kind: session.driver.validator.validate(doc, kind),
                send_accept=lambda envelope: session.driver.accept(envelope['review']),
            )

        def test_same_gs_load_is_accepted_without_replacing_original_review(self):
            session, loaded = self.loaded()
            gate = PreparationGate(loaded)
            envelope = self.accept(gate, session, self.review)
            self.assertEqual(envelope['review'], self.review)
            self.assertNotEqual(envelope['load_report_sha256'], self.review['reviewed_report_sha256'])
            self.assertEqual(session.engine.state, 'ACCEPTED')
            gate.setup(session.driver.setup_start, sites(1, self.review['ground_state_id']), X, DT)
            self.assertEqual(session.engine.state, 'READY')
            self.assertEqual(session.driver.next_step, 0)

        def test_unapproved_wrong_gs_and_modified_review_never_send_accept_or_setup(self):
            session, loaded = self.loaded()
            gate = PreparationGate(loaded)
            setup = Mock(wraps=session.driver.setup_start)
            with self.assertRaises(ValueError):
                gate.setup(setup)
            for review in (None, dict(self.review, ground_state_id='0' * 64),
                           dict(self.review, reviewed_report_sha256='0' * 64)):
                with self.subTest(review=review), self.assertRaises(ValueError):
                    self.accept(gate, session, review)
                self.assertEqual(session.engine.state, 'PREPARED')
                self.assertIsNone(session.driver.next_step)
            setup.assert_not_called()

        def test_report_claiming_different_gs_is_rejected_before_setup(self):
            from lmc_ref.wire import LMCError
            session = self.session(hooks={'report_gs_id': '0' * 64})
            original = self.reviewed.report()
            request = prepare_doc(str(self.work), mode='load', load={
                'gs_files': original['gs_files'], 'ground_state_id': original['ground_state_id'],
            })
            with self.assertRaises(LMCError):
                session.driver.prepare(request)
            with self.assertRaisesRegex(ValueError, 'ground_state_id'):
                self.validated(session, request, session.driver.report)
            self.assertEqual(session.engine.state, 'PREPARED')
            self.assertIsNone(session.driver.next_step)

        def test_valid_different_gs_cannot_reuse_original_human_decision(self):
            changed = dict(PARAMS, omega0=PARAMS['omega0'] * 2)
            (self.work / 'oscillator.json').write_text(json.dumps(changed), encoding='utf-8')
            session = self.session()
            request = prepare_doc(str(self.work))
            report = session.driver.prepare(request)
            different = self.validated(session, request, report)
            self.assertNotEqual(report['ground_state_id'], self.review['ground_state_id'])
            with self.assertRaisesRegex(ValueError, 'different GS'):
                self.accept(PreparationGate(different), session, self.review)
            self.assertEqual(session.engine.state, 'PREPARED')
            self.assertIsNone(session.driver.next_step)

        def test_response_session_batch_matches_independent_reference(self):
            import numpy as np
            from types import SimpleNamespace as NS
            from salmonpy.distributed import ParallelPlan, SolverGroup
            from salmonpy.material_response import MaterialBinding, ResponseSession
            from salmonpy._lmc import (LocalEndpointFactory, LocalEndpointProvider,
                                       LocalEndpointBackend, PointMap)
            adapted, loaded = self.loaded()
            gate = PreparationGate(loaded)
            self.accept(gate, adapted, self.review)
            selected_sites = sites(2, self.review['ground_state_id'])
            gate.setup(adapted.driver.setup_start, selected_sites, X, DT)
            points = PointMap.create(
                (10, 20), tuple(site['id'] for site in selected_sites),
                cell_volumes=(loaded.report()['actual']['cell_volume_bohr3'],) * 2,
                field_volumes=(8000., 8000.),
            )
            callback = Mock(wraps=adapted.driver.advance)
            factory = LocalEndpointFactory(
                gate, points, dt=DT, advance=callback,
                setup_request=adapted.driver.setup_doc,
                validate=lambda doc, kind: adapted.driver.validator.validate(doc, kind),
            )
            field = SolverGroup('field', (0,), role='field')
            material = SolverGroup('material', (1,), point_ids=(10, 20))
            comm = NS(rank=0, size=1, allgather=lambda value: [value],
                      bcast=lambda value, root=0: value)
            context = NS(plan=ParallelPlan((field, material)), group=material,
                         is_leader=True, solver_comm=comm, leaders=comm,
                         _dependents=0, closed=False)
            binding = MaterialBinding('oscillator', LocalEndpointProvider(factory, 'reviewed-oscillator'),
                                      LocalEndpointBackend())
            control, _ = self.loaded()
            control.driver.accept(self.review)
            control.driver.setup_start(selected_sites, X, DT)
            with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(SUM=None))}):
                response = ResponseSession(context, {10: binding, 20: binding}, dt=DT)
                self.addCleanup(response.close)
                callback.assert_not_called()
                np.testing.assert_array_equal(list(response.initial_current.values()), np.zeros((2, 3)))
                # Only routing collectives are mocked; the response update/commit path runs.
                for n in range(4):
                    A = np.array([[.001 * (n + 1), 0., 0.], [.002 * (n + 1), 0., 0.]])
                    def route(send, error, **kwargs):
                        if error:
                            raise ValueError(error)
                        return A.copy()
                    response._input_with_status = route
                    def collect(buffers, currents, error, origin, fail_fast):
                        if error:
                            raise ValueError(error)
                        return currents.copy()
                    response._collect_current = collect
                    got = response._step(None, transport_status=True)
                    expected = control.driver.advance((A * factory.speed_of_light).tolist())
                    np.testing.assert_array_equal(got, expected)
                    self.assertEqual(callback.call_count, n + 1)
                    self.assertEqual(response.step_index, n + 1)
                    self.assertEqual(factory.step_index, n + 1)
                # Remote failure invalidates, without publishing partial local rows.
                previous_A = response._A.copy()
                previous_current = factory._current.copy()
                bad = Mock(return_value=[[float('nan'), 0., 0.], [0., 0., 0.]])
                factory._advance = bad
                with self.assertRaises(ValueError):
                    response._step(None, transport_status=True)
                self.assertTrue(response.failed)
                self.assertTrue(factory.failed)
                self.assertEqual(response.step_index, 4)
                self.assertEqual(factory.step_index, 4)
                np.testing.assert_array_equal(response._A, previous_A)
                np.testing.assert_array_equal(factory._current, previous_current)
                with self.assertRaises(ValueError):
                    response._step(None, transport_status=True)
                bad.assert_called_once()
                response.close()
            self.assertTrue(factory.closed)
            self.assertEqual(adapted.engine.state, 'READY')
            self.assertEqual(context._dependents, 0)

        def test_changed_gs_bytes_are_rejected_by_engine_load(self):
            original = self.reviewed.report()
            path = self.work / original['gs_files'][0]['path']
            with path.open('a', encoding='utf-8') as stream:
                stream.write(' ')
            session = self.session()
            request = prepare_doc(str(self.work), mode='load', load={
                'gs_files': original['gs_files'], 'ground_state_id': original['ground_state_id'],
            })
            from lmc_ref.wire import LMCError
            with self.assertRaises(LMCError):
                session.driver.prepare(request)
            self.assertEqual(session.driver.status()[1]['state'], 'INVALID')
            self.assertIsNone(session.driver.next_step)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ReferenceAdmission)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
