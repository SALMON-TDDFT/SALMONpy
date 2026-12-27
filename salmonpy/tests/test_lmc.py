"""Offline compatibility only; no wire, MPI, or numerical propagation."""
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from salmonpy._lmc import Declaration, PointMap


class LMCDeclarationTests(unittest.TestCase):
    def document(self):
        return json.loads((Path(__file__).parent / 'data/lmc_declaration.json').read_text(encoding='utf-8'))

    def test_schema_validation_precedes_compatibility_and_snapshot_is_detached(self):
        document = self.document()
        validator = Mock(return_value=[])
        declaration = Declaration.read(document, validate=validator)
        validator.assert_called_once()
        declaration.check(sites=2, restart=True)
        document['physics']['gauge'] = 'length'
        detached = declaration.to_dict()
        detached['physics']['gauge'] = 'length'
        self.assertEqual(declaration.to_dict()['physics']['gauge'], 'velocity')
        with self.assertRaisesRegex(ValueError, 'schema'):
            Declaration.read(self.document(), validate=lambda doc: ['wrong schema'])

    def test_incompatible_declarations_fail_before_any_runtime(self):
        changes = [
            ('units', 'system', 'SI'),
            ('physics', 'gauge', 'length'),
            ('physics', 'response_normalization', 'system-total'),
            ('physics', 'engine_induced_field', 'adds-induced'),
            ('physics', 'field_scale', 'local'),
            ('quantities', 'returns', ['electric_dipole']),
            ('time', 'response_times', ['1/2']),
        ]
        for section, name, value in changes:
            with self.subTest(name=name):
                document = self.document()
                document[section][name] = value
                with self.assertRaises(ValueError):
                    Declaration.read(document, validate=lambda doc: []).check()
        document = self.document()
        document['units']['c']['value'] = 1
        with self.assertRaisesRegex(ValueError, 'speed of light'):
            Declaration.read(document, validate=lambda doc: []).check()

    def test_capability_and_endpoint_limits(self):
        document = self.document()
        document['capabilities'].remove('prepare:load')
        with self.assertRaisesRegex(ValueError, 'prepare:load'):
            Declaration.read(document, validate=lambda doc: []).check()
        declaration = Declaration.read(self.document(), validate=lambda doc: [])
        for options in ({'retry': True}, {'sites': 4097}, {'sites': True},
                        {'required': ('unknown:feature',)}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                declaration.check(**options)
        document = self.document()
        document['restart_level'] = 'none'
        with self.assertRaisesRegex(ValueError, 'restart'):
            Declaration.read(document, validate=lambda doc: []).check(restart=True)
        document = self.document()
        document['time']['field_input']['samples'] = ['0', '1']
        with self.assertRaisesRegex(ValueError, 'endpoint'):
            Declaration.read(document, validate=lambda doc: []).check()

    def test_fresh_origin_and_validator_requirement(self):
        declaration = Declaration.read(self.document(), validate=lambda doc: [])
        declaration.check_fresh_origin(t0=0., initial_A=(0., 0., 0.))
        for t0, A in ((1., (0., 0., 0.)), (0., (0., .1, 0.)),
                      (0., (0., 0.)), (0., (0., float('inf'), 0.))):
            with self.subTest(t0=t0, A=A), self.assertRaises(ValueError):
                declaration.check_fresh_origin(t0=t0, initial_A=A)
        for validator in (None, lambda doc: None, lambda doc: True):
            with self.subTest(validator=validator), self.assertRaises(ValueError):
                Declaration.read(self.document(), validate=validator)
        document = self.document()
        document['time']['initial_field'] = 'any'
        document['time']['t0'] = 'any'
        Declaration.read(document, validate=lambda doc: []).check()

    def test_point_mapping_is_bijective_and_preserves_distinct_volumes(self):
        points = PointMap.create((9, 2), ('carbon', 'silicon'),
                                 cell_volumes=(10., 20.), field_volumes=(100., 200.))
        self.assertEqual(points.pairs, ((9, 'carbon'), (2, 'silicon')))
        self.assertEqual(points.cell_volumes, (10., 20.))
        self.assertEqual(points.field_volumes, (100., 200.))
        for ids, names in (((9, 9), ('a', 'b')), ((9, 2), ('a', 'a')),
                           ((True,), ('a',)), ((1,), ('',)), ((1,), ('a', 'b'))):
            with self.subTest(ids=ids, names=names), self.assertRaises(ValueError):
                PointMap.create(ids, names, cell_volumes=(1.,) * len(ids),
                                field_volumes=(1.,) * len(ids))
        with self.assertRaises(ValueError):
            PointMap.create((1,), ('a',), cell_volumes=(float('nan'),), field_volumes=(1.,))


class LMCReviewTests(unittest.TestCase):
    def prepared(self, mode='compute', *, file_hash='a' * 64, converged=True):
        from salmonpy._lmc import PreparedGroundState, ground_state_id
        request = {
            'schema': 'lmc-prepare/1', 'mode': mode,
            'description': {'electrons': {'count': 8}},
            'bundle': [{'path': 'input.json', 'sha256': 'b' * 64}],
        }
        files = [{'path': 'gs/state', 'sha256': file_hash}]
        identity = ground_state_id(request['description'], request['bundle'], files)
        if mode == 'load':
            request['load'] = {'ground_state_id': identity, 'gs_files': files}
        report = {
            'schema': 'lmc-prepare-report/1', 'mode': mode,
            'status': {'code': 0, 'name': 'OK'}, 'ground_state_id': identity,
            'gs_files': files, 'actual': {}, 'scf': {'converged': converged},
        }
        prepared = PreparedGroundState.read(
            request, report, validate=lambda doc, kind: [],
            check_actual=lambda request, report: [],
        )
        return prepared, request, report

    def review(self, prepared, unconverged=False):
        from salmonpy._lmc import document_sha256
        return {
            'reviewer_label': 'operator', 'reviewed_at': '2026-12-09T00:00:00+09:00',
            'ground_state_id': prepared.report()['ground_state_id'],
            'reviewed_report_sha256': document_sha256(prepared.report()),
            'unconverged_accepted': unconverged,
        }

    def test_same_gs_new_load_report_keeps_original_review_and_binds_current_hash(self):
        from salmonpy._lmc import PreparationGate, document_sha256
        reviewed, _, _ = self.prepared()
        loaded, request, report = self.prepared('load')
        review = self.review(reviewed)
        original = json.loads(json.dumps(review))
        sent = Mock(side_effect=lambda envelope: envelope)
        gate = PreparationGate(loaded)
        envelope = gate.accept(review, reviewed=reviewed,
                               validate=lambda doc, kind: [], send_accept=sent)
        self.assertEqual(envelope['review'], original)
        self.assertNotEqual(envelope['load_report_sha256'], review['reviewed_report_sha256'])
        self.assertEqual(envelope['load_report_sha256'], document_sha256(report))
        report['ground_state_id'] = '0' * 64
        request['mode'] = 'compute'
        review['reviewer_label'] = 'changed'
        envelope['review']['reviewer_label'] = 'changed'
        self.assertEqual(gate.acceptance()['review'], original)
        callback = Mock(return_value='ready')
        self.assertEqual(gate.setup(callback), 'ready')
        callback.assert_called_once()
        with self.assertRaises(ValueError):
            gate.setup(callback)

    def test_unapproved_wrong_gs_and_changed_review_stop_before_wire(self):
        from salmonpy._lmc import PreparationGate
        reviewed, _, _ = self.prepared()
        different, _, _ = self.prepared('load', file_hash='c' * 64)
        callback = Mock()
        gate = PreparationGate(reviewed)
        with self.assertRaisesRegex(ValueError, 'accept'):
            gate.setup(callback)
        for preparation, review in ((reviewed, None),
                                    (different, self.review(reviewed)),
                                    (reviewed, dict(self.review(reviewed), reviewed_report_sha256='0' * 64))):
            with self.subTest(review=review), self.assertRaises(ValueError):
                PreparationGate(preparation).accept(
                    review, reviewed=reviewed,
                    validate=lambda doc, kind: [], send_accept=callback,
                )
        callback.assert_not_called()

    def test_failed_reports_and_identity_mismatch_are_rejected(self):
        from salmonpy._lmc import PreparedGroundState
        _, request, report = self.prepared()
        for changed in (dict(report, ground_state_id='0' * 64),
                        dict(report, mode='load'),
                        dict(report, status={'code': 10, 'name': 'ERROR'})):
            with self.subTest(report=changed), self.assertRaises(ValueError):
                PreparedGroundState.read(request, changed, validate=lambda doc, kind: [],
                                         check_actual=lambda request, report: [])
        with self.assertRaisesRegex(ValueError, 'actual'):
            PreparedGroundState.read(request, report, validate=lambda doc, kind: [],
                                     check_actual=lambda request, report: ['structure differs'])
        with self.assertRaisesRegex(ValueError, 'schema'):
            PreparedGroundState.read(request, report, validate=lambda doc, kind: ['bad'],
                                     check_actual=lambda request, report: [])

    def test_unconverged_requires_explicit_human_record(self):
        from salmonpy._lmc import PreparationGate
        prepared, _, _ = self.prepared(converged=False)
        for accepted in (False, True):
            gate = PreparationGate(prepared)
            callback = Mock(side_effect=lambda value: value)
            if accepted:
                gate.accept(self.review(prepared, True), reviewed=prepared,
                            validate=lambda doc, kind: [], send_accept=callback)
                callback.assert_called_once()
            else:
                with self.assertRaisesRegex(ValueError, 'unconverged'):
                    gate.accept(self.review(prepared), reviewed=prepared,
                                validate=lambda doc, kind: [], send_accept=callback)
                callback.assert_not_called()

    def test_accept_transport_failure_does_not_publish_permission(self):
        from salmonpy._lmc import PreparationGate
        prepared, _, _ = self.prepared()
        for callback, error in (
            (Mock(side_effect=RuntimeError('transport failed')), RuntimeError),
            (Mock(return_value={}), ValueError),
        ):
            with self.subTest(error=error):
                gate = PreparationGate(prepared)
                with self.assertRaises(error):
                    gate.accept(self.review(prepared), reviewed=prepared,
                                validate=lambda doc, kind: [], send_accept=callback)
                setup = Mock()
                with self.assertRaises(ValueError):
                    gate.setup(setup)
                setup.assert_not_called()
        gate = PreparationGate(prepared)
        gate.accept(self.review(prepared), reviewed=prepared,
                    validate=lambda doc, kind: [], send_accept=lambda value: value)
        with self.assertRaises(RuntimeError):
            gate.setup(Mock(side_effect=RuntimeError('setup failed')))
        with self.assertRaises(ValueError):
            gate.setup(Mock())


class LMCEndpointFactoryTests(unittest.TestCase):
    def test_native_boundary_scaling_and_nonfinite_rejection(self):
        import numpy as np
        from salmonpy._lmc import _scale_vectors
        values = np.array([[.1, -.2, .3], [0., 1., 2.]])
        before = values.copy()
        np.testing.assert_array_equal(_scale_vectors(values, 2.), values * 2.)
        np.testing.assert_array_equal(values, before)
        for value in (np.nan, np.inf, 1e308):
            with self.subTest(value=value), self.assertRaises(FloatingPointError):
                _scale_vectors([[value, 0., 0.]], 137.035999084)

    def test_factory_requires_ready_gate_and_does_not_send_while_opening(self):
        from salmonpy._lmc import LocalEndpointFactory, PreparationGate
        prepared, _, _ = LMCReviewTests().prepared()
        gate = PreparationGate(prepared)
        callback = Mock()
        with self.assertRaisesRegex(ValueError, 'READY'):
            LocalEndpointFactory(gate, None, dt=.02, advance=callback,
                                 validate=lambda doc, kind: [])
        callback.assert_not_called()

    def test_nonzero_initial_current_and_independent_point_views(self):
        import numpy as np
        from salmonpy._lmc import (PreparedGroundState, PreparationGate, PointMap,
                                   LocalEndpointFactory, document_sha256)
        helper = LMCReviewTests()
        _, request, report = helper.prepared()
        report['actual']['cell_volume_bohr3'] = 10.
        prepared = PreparedGroundState.read(request, report,
                                           validate=lambda doc, kind: [],
                                           check_actual=lambda request, report: [])
        gate = PreparationGate(prepared)
        envelope = gate.accept(helper.review(prepared), reviewed=prepared,
                               validate=lambda doc, kind: [], send_accept=lambda value: value)
        current = [[.1, -.2, .3], [.4, .5, -.6]]
        setup_report = {
            'status': {'code': 0, 'name': 'OK'}, 'boundary_step': 0,
            'boundary_response': {'charge_current_density': [[v.hex() for v in row] for row in current]},
        }
        gate.setup(lambda: setup_report)
        setup = {
            'acceptance_sha256': document_sha256(envelope),
            'dt': {'hex': (.02).hex()}, 'c': {'value': 137.035999084},
            't0': {'hex': (0.).hex()},
            'begin': {'kind': 'start', 'initial_field': {'vector_potential': [[0., 0., 0.]] * 2}},
            'sites': [{'id': name, 'ground_state_id': report['ground_state_id'],
                       'representative_volume_bohr3': 100.} for name in ('a', 'b')],
        }
        points = PointMap.create((9, 2), ('a', 'b'), cell_volumes=(10., 10.), field_volumes=(100., 100.))
        advance = Mock(return_value=current)
        factory = LocalEndpointFactory(gate, points, dt=.02, advance=advance,
                                       setup_request=setup, validate=lambda doc, kind: [])
        with self.assertRaisesRegex(ValueError, 'already belongs'):
            LocalEndpointFactory(gate, points, dt=.02, advance=advance,
                                 setup_request=setup, validate=lambda doc, kind: [])
        first, second = factory.new_state(9), factory.new_state(2)
        detached = first.initial_current
        detached[:] = 0
        np.testing.assert_array_equal(first.initial_current, current[0])
        np.testing.assert_array_equal(second.initial_current, current[1])
        advance.assert_not_called()
        with self.assertRaises(ValueError):
            factory.step_group((2, 9), np.zeros((2, 3)))
        advance.assert_not_called()
        factory.step_group((9, 2), np.zeros((2, 3)))
        self.assertEqual(first.time, .02)
        self.assertEqual(second.time, .02)
        self.assertIsNot(first, second)
        factory.close()
        self.assertTrue(first.closed and second.closed)
        advance.assert_called_once()


class LMCBrokerTests(unittest.TestCase):
    class Comm:
        rank = 0
        size = 1
        def __init__(self):
            self.freed = False
            self.child = None
        def allgather(self, value):
            return [value]
        def Dup(self):
            self.child = type(self)()
            return self.child
        def Free(self):
            self.freed = True
        def isend(self, *args, **kwargs):
            raise AssertionError('broker sent to itself')
        def recv(self, *args, **kwargs):
            raise AssertionError('broker received from itself')

    def test_program_root_local_request_failure_and_caller_ownership(self):
        from salmonpy._lmc import BrokerSlot, ProgramRootBroker
        comm = self.Comm()
        slot = BrokerSlot('group', 'material', 0, (9,))
        calls = []
        def handler(operation, step, points, payload):
            calls.append((operation, step, points))
            if payload == 'fail':
                raise RuntimeError('engine failure')
            return payload
        broker = ProgramRootBroker(comm, (slot,), handlers={slot.key: handler})
        self.assertEqual(broker.exchange('advance', 0, {slot.key: 'current'}), {slot.key: 'current'})
        with self.assertRaisesRegex(ValueError, 'engine failure'):
            broker.exchange('advance', 1, {slot.key: 'fail'})
        with self.assertRaises(ValueError):
            broker.exchange('advance', 1, {slot.key: 'not sent'})
        self.assertEqual(len(calls), 2)
        broker.exchange('finalize', 1, {slot.key: None})
        broker.close()
        broker.close()
        self.assertTrue(comm.child.freed)
        self.assertFalse(comm.freed)

    def test_mdi_constructor_uses_code_local_comm_and_keeps_mpi_owned_by_caller(self):
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from salmonpy._lmc import BrokerSlot, ProgramRootBroker
        comm = self.Comm()
        comm.Is_inter = lambda: False
        mdi = NS(MDI_MPI_get_world_comm=Mock(return_value=comm),
                 MDI_Get_Role=lambda: 1, MDI_DRIVER=1)
        mpi = NS(Is_initialized=lambda: True, Is_finalized=lambda: False, COMM_NULL=object())
        slot = BrokerSlot('g', 'm', 0, (1,))
        with patch.dict('sys.modules', {'mpi4py': NS(MPI=mpi)}), patch('importlib.metadata.version', return_value='1.4.40'):
            broker = ProgramRootBroker.from_mdi(mdi, (slot,), handlers={slot.key: lambda *args: None})
            mdi.MDI_MPI_get_world_comm.assert_called_once()
            broker.close()
            self.assertFalse(comm.freed)
            mdi.MDI_Get_Role = lambda: 2
            with self.assertRaisesRegex(ValueError, 'DRIVER'):
                ProgramRootBroker.from_mdi(mdi, (slot,), handlers={slot.key: lambda *args: None})
            mpi.Is_finalized = lambda: True
            with self.assertRaisesRegex(RuntimeError, 'MPI'):
                ProgramRootBroker.from_mdi(mdi, (slot,), handlers={slot.key: lambda *args: None})

    def test_bad_metadata_and_unserializable_input_cancel_before_dispatch(self):
        from salmonpy._lmc import BrokerSlot, ProgramRootBroker
        for requests in ({}, 'wrong', {('g', 'm'): lambda: None}):
            with self.subTest(requests=requests):
                slot = BrokerSlot('g', 'm', 0, (1,))
                callback = Mock()
                broker = ProgramRootBroker(self.Comm(), (slot,), handlers={slot.key: callback})
                with self.assertRaises(ValueError):
                    broker.exchange('advance', 0, requests)
                callback.assert_not_called()
                broker.close()


class LMCWireClientTests(unittest.TestCase):
    def test_owner_admission_and_local_state_guards_send_no_commands(self):
        from types import SimpleNamespace as NS
        from salmonpy._lmc import EndpointWireClient
        codec = NS(ch=Mock())
        arguments = dict(owner_comm=NS(rank=1), validate=lambda doc, kind: [],
                         check_actual=lambda request, report: [],
                         check_setup=lambda request, report: [],
                         check_drive=lambda request, report, values: [])
        with self.assertRaisesRegex(ValueError, 'rank 0'):
            EndpointWireClient(codec, **arguments)
        codec.ch.send_command.assert_not_called()
        arguments['owner_comm'] = None
        client = EndpointWireClient(codec, **arguments)
        for callback in (lambda: client.advance([[0., 0., 0.]]),
                         lambda: client.setup({}), lambda: client.accept({}, reviewed=None)):
            with self.assertRaises(ValueError):
                callback()
        codec.ch.send_command.assert_not_called()

    def test_wire_owner_must_match_actual_mdi_code_communicator(self):
        from types import SimpleNamespace as NS, ModuleType
        from salmonpy._lmc import EndpointWireClient
        module = ModuleType('test_transport_mdi')
        module.MDI_MPI_get_world_comm = lambda: NS(rank=0)
        codec = NS(ch=NS(mdi=module, send_command=Mock()))
        arguments = dict(validate=lambda doc, kind: [], check_actual=lambda request, report: [],
                         check_setup=lambda request, report: [], check_drive=lambda request, report, values: [])
        from unittest.mock import patch
        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(IDENT=10, CONGRUENT=11))}):
            for owner in (None, NS(rank=0, Compare=lambda other: 3)):
                with self.subTest(owner=owner), self.assertRaises(ValueError):
                    EndpointWireClient(codec, owner_comm=owner, **arguments)
            EndpointWireClient(codec, owner_comm=NS(rank=0, Compare=lambda other: 11), **arguments)
        codec.ch.send_command.assert_not_called()
        module.__name__ = 'mdi'
        with patch('importlib.metadata.version', return_value='1.4.41'):
            with self.assertRaisesRegex(ValueError, '1.4.40'):
                EndpointWireClient(codec, owner_comm=None, **arguments)
        codec.ch.send_command.assert_not_called()

    def test_declaration_and_callback_failure_invalidate_without_advancing(self):
        from types import SimpleNamespace as NS
        from salmonpy._lmc import EndpointWireClient
        declaration = LMCDeclarationTests().document()
        channel = Mock()
        channel.peer_has_command.return_value = True
        codec = NS(ch=channel, recv_status=Mock(), recv_json=Mock(return_value=declaration))
        client = EndpointWireClient(
            codec, owner_comm=None, validate=lambda doc, kind: [],
            check_actual=lambda request, report: [], check_setup=lambda request, report: [],
            check_drive=lambda request, report, values: [],
        )
        client.declare(sites=2)
        self.assertEqual(client.state, 'DECLARED')
        channel.send_command.assert_called_once_with('<LMC_DECL')
        with self.assertRaises(ValueError):
            client.setup({})
        self.assertEqual(channel.send_command.call_count, 1)
        client.finalize()
        client.finalize()
        self.assertEqual(channel.send_command.call_count, 2)

    def test_wire_field_layout_is_sample_then_site_then_component(self):
        from types import SimpleNamespace as NS
        from salmonpy._lmc import EndpointWireClient
        channel = Mock()
        channel.recv_ints.return_value = [0]
        codec = NS(ch=channel, send_array=Mock(), recv_status=Mock(),
                   recv_array=Mock(return_value=([.1, 0., 0., .2, 0., 0.], (2, 3))))
        client = EndpointWireClient(codec, owner_comm=None, validate=lambda doc, kind: [],
                                    check_actual=lambda request, report: [],
                                    check_setup=lambda request, report: [],
                                    check_drive=lambda request, report, values: [])
        client.state = 'READY'
        client._sites = 2
        client._next_step = 0
        client._setup_json = '{}'
        client._setup_report_json = '{}'
        values = [[.001, 0., 0.], [.002, 0., 0.]]
        client.advance(values)
        codec.send_array.assert_called_once_with([.001, 0., 0., .002, 0., 0.], (1, 2, 3))

    def test_setup_uses_the_declaration_c_tolerance_before_sending(self):
        from types import SimpleNamespace as NS
        from salmonpy._lmc import (EndpointWireClient, Declaration, PreparationGate,
                                   document_sha256)
        helper = LMCReviewTests()
        prepared, _, report = helper.prepared()
        gate = PreparationGate(prepared)
        envelope = gate.accept(helper.review(prepared), reviewed=prepared,
                               validate=lambda doc, kind: [], send_accept=lambda value: value)
        setup_report = {'status': {'code': 0, 'name': 'OK'}, 'boundary_step': 0,
                        'boundary_response': {'charge_current_density': [[(0.).hex()] * 3]}}
        channel = Mock()
        channel.recv_ints.return_value = [0]
        codec = NS(ch=channel, send_json=Mock(), recv_status=Mock(),
                   recv_json=Mock(side_effect=[{'state': 'READY'}, setup_report]))
        client = EndpointWireClient(codec, owner_comm=None, validate=lambda doc, kind: [],
                                    check_actual=lambda request, report: [],
                                    check_setup=lambda request, report: [],
                                    check_drive=lambda request, report, values: [])
        client.state = 'ACCEPTED'
        client.preparation = prepared
        client.gate = gate
        client._sites = 1
        client.declaration = Declaration.read(LMCDeclarationTests().document(), validate=lambda doc: [])
        request = {
            'acceptance_sha256': document_sha256(envelope),
            'sites': [{'ground_state_id': report['ground_state_id'], 'sampling': 'grid-patch'}],
            'field_input': {'kind': 'samples', 'samples': ['1']}, 'response_times': ['1'],
            'begin': {'kind': 'start', 'initial_field': {'vector_potential': [[0., 0., 0.]]}},
            'c': {'value': 137.}, 'dt': {'hex': (.02).hex()}, 't0': {'hex': (0.).hex()},
        }
        with self.assertRaisesRegex(ValueError, 'point/cell-average'):
            client.setup(request)
        channel.send_command.assert_not_called()
        request['sites'][0]['sampling'] = 'cell-average'
        with self.assertRaisesRegex(ValueError, 'c or dt'):
            client.setup(request)
        channel.send_command.assert_not_called()
        request['c']['value'] = 137.035999084 * (1 + 5e-13)
        client.setup(request)
        self.assertEqual(client.state, 'READY')

    def test_component_save_retains_accepted_state_and_rejects_wrong_boundary(self):
        from types import SimpleNamespace as NS
        from salmonpy._lmc import EndpointWireClient
        saved = {
            'boundary_step': 4,
            'retained_field': {'vector_potential': [[(.1).hex(), (0.).hex(), (0.).hex()]]},
            'last_response': {'charge_current_density': [[(.2).hex(), (0.).hex(), (0.).hex()]]},
            'files': [{'path': 'gen-0001/engine/state.json', 'sha256': 'a' * 64}],
        }
        channel = Mock()
        channel.recv_ints.return_value = [0]
        codec = NS(ch=channel, send_json=Mock(), recv_status=Mock(),
                   recv_json=Mock(side_effect=[{}, saved, {}, dict(saved, boundary_step=3)]))
        client = EndpointWireClient(codec, owner_comm=None, validate=lambda doc, kind: [],
                                    check_actual=lambda request, report: [],
                                    check_setup=lambda request, report: [],
                                    check_drive=lambda request, report, values: [])
        client.state = 'READY'
        client._next_step = 4
        client._last_A = [[.1, 0., 0.]]
        client._last_J = [[.2, 0., 0.]]
        with self.assertRaises(ValueError):
            client.save_component(-1)
        channel.send_command.assert_not_called()
        self.assertEqual(client.save_component(1), saved)
        self.assertEqual(client.state, 'READY')
        with self.assertRaisesRegex(ValueError, 'accepted boundary'):
            client.save_component(2)
        self.assertEqual(client.state, 'INVALID')
        self.assertEqual(client.next_step, 4)
        self.assertEqual(client._last_A, [[.1, 0., 0.]])
        self.assertEqual(client._last_J, [[.2, 0., 0.]])


class EndpointCheckpointTests(unittest.TestCase):
    def test_checkpoint_rejects_corrupt_assets_and_paths_outside_root(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from salmonpy._lmc import EndpointCheckpoint, document_sha256
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            setup = {'sites': [{'id': 's0'}]}
            boundary = {'setup': setup, 'boundary_step': 4}
            (root / 'boundary.json').write_text(json.dumps(boundary), encoding='utf-8')
            (root / 'state.json').write_text('{}', encoding='utf-8')
            def entry(name):
                return {'path': name, 'sha256': hashlib.sha256((root / name).read_bytes()).hexdigest()}
            manifest = {
                'boundary_step': 4, 'setup_sha256': document_sha256(setup),
                'sites': [{'id': 's0', 'driver_index': 0, 'accepted_step': 4}],
                'engine_files': [entry('state.json')], 'field_state_files': [],
                'extrapolation_history_files': [], 'boundary_values': entry('boundary.json'),
            }
            def descriptor():
                raw = json.dumps(manifest).encode('utf-8')
                (root / 'manifest.json').write_bytes(raw)
                return EndpointCheckpoint(str(root), 'manifest.json', hashlib.sha256(raw).hexdigest())
            checkpoint = descriptor()
            checkpoint.read(lambda doc, kind: [])
            (root / 'state.json').write_text('{"changed":true}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'asset hash'):
                checkpoint.read(lambda doc, kind: [])
            manifest['engine_files'][0]['path'] = '../outside.json'
            with self.assertRaisesRegex(ValueError, 'relative'):
                descriptor().read(lambda doc, kind: [])
            manifest['engine_files'] = [entry('boundary.json')]
            with self.assertRaisesRegex(ValueError, 'unique'):
                descriptor().read(lambda doc, kind: [])
            checkpoint = EndpointCheckpoint(str(root), 'manifest.json', '0' * 64)
            with self.assertRaisesRegex(ValueError, 'manifest bytes'):
                checkpoint.read(lambda doc, kind: [])

    def test_combined_generation_requires_complete_unique_records(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from salmonpy._lmc_checkpoint import CoupledLMCCheckpoint
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'rank-0').mkdir()
            payload = root / 'rank-0/response.json'
            payload.write_text('{}', encoding='utf-8')
            (root / 'engine').mkdir()
            (root / 'engine/state.json').write_text('{}', encoding='utf-8')
            (root / 'engine/boundary.json').write_text('{}', encoding='utf-8')
            def file_entry(path):
                return {'path': path, 'sha256': hashlib.sha256((root / path).read_bytes()).hexdigest()}
            component = {
                'schema': 'lmc-manifest/1', 'generation': 1, 'boundary_step': 37,
                'engine_files': [{'path': 'state.json', 'sha256': file_entry('engine/state.json')['sha256']}],
                'field_state_files': [], 'extrapolation_history_files': [],
                'boundary_values': {'path': 'boundary.json', 'sha256': file_entry('engine/boundary.json')['sha256']},
            }
            (root / 'engine/manifest.json').write_text(json.dumps(component), encoding='utf-8')
            manifest = {
                'schema': 'salmonpy.lmc-coupled/1', 'generation': 1, 'step': 37,
                'local_directories': ['rank-0'],
                'endpoints': [{'key': ['matter', 'a'], 'step': 37, 'endpoint': {
                    'root': 'engine', 'manifest_path': 'manifest.json',
                    'checkpoint_id': file_entry('engine/manifest.json')['sha256'],
                }}],
                'files': [file_entry(name) for name in (
                    'rank-0/response.json', 'engine/state.json', 'engine/boundary.json', 'engine/manifest.json',
                )],
            }
            def descriptor():
                raw = json.dumps(manifest).encode('utf-8')
                (root / 'manifest.json').write_bytes(raw)
                return CoupledLMCCheckpoint(str(root), 'manifest.json', hashlib.sha256(raw).hexdigest())
            self.assertEqual(descriptor().read()['step'], 37)
            manifest['schema'] = 'unknown/1'
            with self.assertRaisesRegex(ValueError, 'unsupported combined'):
                descriptor().read()
            manifest['schema'] = 'salmonpy.lmc-coupled/1'
            manifest['generation'] = 2
            with self.assertRaisesRegex(ValueError, 'generation or boundary'):
                descriptor().read()
            manifest['generation'] = 1
            manifest['endpoints'] *= 2
            with self.assertRaisesRegex(ValueError, 'duplicate combined endpoint'):
                descriptor().read()
            manifest['endpoints'] = []
            manifest['local_directories'] = ['rank-1']
            with self.assertRaisesRegex(ValueError, 'missing or duplicated'):
                descriptor().read()
            manifest['local_directories'] = ['rank-0']
            checkpoint = descriptor()
            payload.write_text('{"changed":true}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                checkpoint.read()

    def test_combined_admission_rejects_unaccepted_proxy_and_field_boundaries(self):
        from types import SimpleNamespace as NS
        from salmonpy._lmc_checkpoint import _signature
        from salmonpy.distributed import SolverGroup
        from salmonpy._lmc import BrokerSlot
        factory = NS(_staged=None, _consumed=False, step_index=4)
        slot = BrokerSlot('matter', 'a', 1, (0,))
        phase = NS(broker=NS(slots=(slot,), closed=False, failed=False),
                   factories={slot.key: factory}, _identities={slot.key: 'fixture'})
        plan = NS(point_ids=(0,), groups=(SolverGroup('matter', (1,), point_ids=(0,)),))
        response = NS(closed=False, failed=False, step_index=4, _response_phase=phase,
                      context=NS(plan=plan), dt=.008, execution_mode='checked')
        coupled = NS(response=response, field=None, step_index=4, field_steps=4,
                     current_policy='linear-extrapolation')
        self.assertEqual(_signature(coupled)['field_steps'], 4)
        factory._staged = object()
        with self.assertRaisesRegex(ValueError, 'finish all response phases'):
            _signature(coupled)
        factory._staged = None
        coupled.field = NS(step_index=15)
        with self.assertRaisesRegex(ValueError, 'boundaries differ'):
            _signature(coupled)

    def test_public_protocol_rejects_missing_checks_before_wire_commands(self):
        from types import SimpleNamespace as NS
        from salmonpy.lmc import Protocol, EndpointConnection
        callbacks = dict(codec_factory=Mock(), mdi_channel_factory=Mock(),
                         validate=lambda document, kind: [],
                         check_actual=lambda request, report: [],
                         check_setup=lambda request, report: [],
                         check_drive=lambda request, report, values: [])
        with self.assertRaisesRegex(ValueError, 'check_actual'):
            Protocol(**dict(callbacks, check_actual=None))
        callbacks['codec_factory'].assert_not_called()
        channel = Mock()
        callbacks['codec_factory'].return_value = NS(ch=channel)
        protocol = Protocol(**callbacks)
        client = protocol.connection(channel, owner_comm=None)
        self.assertIsInstance(client, EndpointConnection)
        self.assertEqual(client.state, 'CONNECTED')
        channel.send_command.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'rank 0'):
            protocol.connection(channel, owner_comm=NS(rank=1))
        channel.send_command.assert_not_called()

        self.assertEqual(callbacks['codec_factory'].call_count, 1)
        module = NS(MDI_COMM_NULL=0, MDI_DRIVER=1, MDI_Get_Role=Mock(return_value=2))
        with self.assertRaisesRegex(ValueError, 'accepted MDI handle'):
            protocol.mdi_connection(module, 0, owner_comm=None)
        module.MDI_Get_Role.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'DRIVER'):
            protocol.mdi_connection(module, 1, owner_comm=None)
        callbacks['mdi_channel_factory'].assert_not_called()


class ConformanceReportBoundaryTests(unittest.TestCase):
    def test_canonical_status_and_exit_code_must_agree(self):
        from salmonpy.lmc import check_conformance_report
        from salmonpy.errors import InputError
        import copy
        for code, status in enumerate(('conforms', 'fails', 'incomplete', 'error')):
            report = {
                'format': 'lmc-conformance-result-1',
                'spec_canonical': True,
                'verdict': {'status': status, 'conforms': code == 0},
            }
            actual = check_conformance_report(report, code)
            self.assertEqual(actual['verdict']['status'], status)
            actual['verdict']['status'] = 'caller edit'
            self.assertEqual(report['verdict']['status'], status)
            for key, value in [('spec_canonical', False), ('spec_canonical', 1),
                               ('format', 'unknown')]:
                invalid = copy.deepcopy(report)
                invalid[key] = value
                with self.assertRaises(InputError):
                    check_conformance_report(invalid, code)
            for wrong in ((code + 1) % 4, True, 2.0, -1):
                with self.assertRaises(InputError):
                    check_conformance_report(report, wrong)
            invalid = copy.deepcopy(report)
            invalid['verdict']['conforms'] = not (code == 0)
            with self.assertRaises(InputError):
                check_conformance_report(invalid, code)
        for value in (None, [], {}, {'format': 'lmc-conformance-result-1'}):
            with self.assertRaises(InputError):
                check_conformance_report(value, 2)

    def test_explicit_runner_preserves_incomplete_and_refuses_stale_output(self):
        from salmonpy.lmc import run_conformance
        from salmonpy.errors import InputError
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checker = root / 'checker.py'
            checker.write_text('# external checker', encoding='utf-8')
            target = root / 'target.json'
            target.write_text('{}', encoding='utf-8')
            output = root / 'result.json'
            report = {
                'format': 'lmc-conformance-result-1',
                'spec_canonical': True,
                'target': {'target_sha256': hashlib.sha256(target.read_bytes()).hexdigest()},
                'stage': 'Core',
                'verdict': {
                    'status': 'incomplete',
                    'conforms': False,
                    'failed_required': [],
                    'untested_required': ['ED-59'],
                },
            }
            def launch(command, **kwargs):
                self.assertEqual(command[1:3], ['-I', str(checker.resolve())])
                self.assertNotIn('--allow-other-spec', command)
                self.assertNotIn('--spec', command)
                self.assertFalse(kwargs.get('shell', False))
                output.write_text(json.dumps(report), encoding='utf-8')
                return SimpleNamespace(returncode=2, stdout='', stderr='')
            with patch('subprocess.run', side_effect=launch) as process:
                code, actual = run_conformance(checker, target=target, output=output)
                self.assertEqual((code, actual['verdict']['status']), (2, 'incomplete'))
                self.assertEqual(actual['verdict']['failed_required'], [])
                self.assertEqual(actual['verdict']['untested_required'], ['ED-59'])
                self.assertFalse(actual['verdict']['conforms'])
                with self.assertRaises(FileExistsError):
                    run_conformance(checker, target=target, output=output)
                self.assertEqual(process.call_count, 1)
            output.unlink()
            report['target']['target_sha256'] = '0' * 64
            with patch('subprocess.run', side_effect=launch):
                with self.assertRaises(InputError):
                    run_conformance(checker, target=target, output=output)
