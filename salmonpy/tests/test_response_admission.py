"""Admission must run without MPI imports or provider/native callbacks."""
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

from salmonpy.distributed import ParallelPlan, SolverGroup
from salmonpy.material_response import MaterialBinding, ResponseSession


if __package__:
    from .test_direct_response import Domain
else:
    from test_direct_response import Domain


class LocalComm:
    def allgather(self, value): return [value]
    def bcast(self, value, root=0): return value


class ResponseAdmissionTests(unittest.TestCase):
    def context(self):
        field=SolverGroup('field',(0,),role='field')
        material=SolverGroup('material',(1,2),point_ids=(10,))
        return SimpleNamespace(plan=ParallelPlan((field,material)),
                               group=material,solver_comm=LocalComm(),leaders=LocalComm(),is_leader=True)

    def test_shared_attributes_preserve_order_and_detect_remote_change(self):
        context = self.context()
        group = SolverGroup('material', (1, 2), point_ids=(30, 10, 20))
        context.plan = ParallelPlan((context.plan.groups[0], group))
        context.group = group
        provider = SimpleNamespace(identity='initial', prepare=Mock())
        backend = SimpleNamespace(identity='model', execution='collective', reduction='leader')
        a, b = (MaterialBinding(key, provider, backend) for key in ('a', 'b'))
        original = context.leaders.bcast
        def changed(value, root):
            if isinstance(value, tuple) and len(value) == 6:
                ids, attributes, *rest = value
                self.assertEqual(ids, (10, 20, 30))
                self.assertIs(attributes[0], attributes[2])
                return (ids, [attributes[0], attributes[1], attributes[1]], *rest)
            return original(value, root)
        context.leaders.bcast = changed
        with self.assertRaisesRegex(ValueError, 'binding descriptors differ'):
            ResponseSession(context, {10: a, 20: b, 30: a}, dt=.01)
        provider.prepare.assert_not_called()

    def test_descriptor_layouts(self):
        import pickle
        from salmonpy.material_response import _binding_description
        ids = tuple(range(77952))
        a, b = ('a', ['custom']), ('b', ['other'])
        packed = _binding_description(ids, [a]*len(ids))
        self.assertIsInstance(packed[0], range)
        self.assertEqual(packed[1], ('uniform', a))
        self.assertLess(len(pickle.dumps(packed, protocol=5)), 128)
        irregular = (*range(63), 2**72)
        points, desc = _binding_description(irregular, [a]*16+[b]*32+[a]*16)
        self.assertEqual(points, irregular)
        self.assertEqual(desc, ('runs', (a, b), ((0, 0), (16, 1), (48, 0))))
        _, desc = _binding_description(irregular, [a, b]*32)
        self.assertEqual(desc, ('period', (a, b), bytes([0, 1])))
        _, desc = _binding_description(irregular[:-1], [a, b]*31+[a])
        self.assertEqual(desc, ('period', (a, b), bytes([0, 1])))
        _, desc = _binding_description(irregular, [a, b]*31+[a, a])
        self.assertEqual(desc, ('indices', (a, b), bytes([0, 1])*31+bytes([0, 0])))
        for values in ([a]*63+[('a', ['different'])], [(str(i),) for i in range(64)],
                       [(str(i%257),) for i in range(1024)]):
            self.assertIs(_binding_description(tuple(range(len(values))), values)[1], values)

    def test_layer_vote(self):
        from concurrent.futures import ThreadPoolExecutor
        from salmonpy.material_response import _BindingRuns
        plan = ParallelPlan.regular(field_ranks=1, material_groups=3, ranks_per_group=1,
                                    points_per_group=32, first_point=1)
        for fault in (None, 'boundary', 'gap', 'conflict', 'duplicate'):
            leaders = Domain(4)
            def worker(rank):
                group = plan.groups[rank]
                leader = leaders.endpoint(rank)
                ctx = SimpleNamespace(plan=plan, group=group, _dependents=0, is_leader=True,
                                      solver_comm=Domain(1).endpoint(0),
                                      leaders=SimpleNamespace(bcast=leader.bcast, allgather=leader.allgather))
                provider = SimpleNamespace(identity='initial', prepare=Mock(return_value='ok'))
                backend = SimpleNamespace(identity='model', execution='collective', reduction='leader',
                                          create_state=lambda *args: SimpleNamespace(close=lambda: None))
                a, b = (MaterialBinding(key, provider, backend) for key in ('a', 'b'))
                ends = (16, 32, 96)
                if rank == 3:
                    ends = {'boundary': (16, 33, 96), 'gap': (16, 32, 95),
                            'duplicate': (16, 16, 96)}.get(fault, ends)
                    if fault == 'conflict':
                        b = MaterialBinding('a', provider, backend)
                bindings = _BindingRuns(ends, (a, a, b))
                if rank == 1:
                    bindings = dict(bindings)
                if fault:
                    reason = {'boundary': 'descriptors differ', 'gap': 'binding required',
                              'duplicate': 'invalid binding interval', 'conflict': 'reuse the same'}
                    with self.assertRaisesRegex(ValueError, reason[fault]):
                        ResponseSession(ctx, bindings, dt=.01)
                    provider.prepare.assert_not_called()
                else:
                    session = ResponseSession(ctx, bindings, dt=.01)
                    self.assertEqual(session._local_rows.tolist(), [p-1 for p in group.point_ids])
                    if not rank:
                        self.assertEqual(session._route_groups, [1]*32+[2]*32+[3]*32)
                        self.assertEqual(session._transport_counts, [0, 96, 96, 96])
                    self.assertEqual(list(session.states), list(group.point_ids))
                    session.close()
            with patch.object(ResponseSession, '_initial_current_records', return_value=None), ThreadPoolExecutor(4) as pool:
                list(pool.map(worker, range(4)))

    def test_layer_metadata_and_local_work(self):
        from salmonpy import material_response as m
        from salmonpy.distributed import _plan_groups
        plan = ParallelPlan.regular(field_ranks=16384, material_groups=9744, ranks_per_group=64,
                                    points_per_group=8, first_point=1)
        ctx = self.context()
        ctx.plan, ctx.group, ctx._dependents = plan, _plan_groups(plan)[9744], 0
        binding = MaterialBinding('m', SimpleNamespace(identity='init', prepare=lambda c: None),
                                  SimpleNamespace(identity='model', execution='collective', reduction='sum',
                                                  create_state=lambda *args: SimpleNamespace(close=lambda: None)))
        runs = m._BindingRuns((77952,), (binding,))
        with patch.object(ResponseSession, '_initial_current_records', return_value=None), \
                patch.object(ParallelPlan, 'point_ids', new_callable=unittest.mock.PropertyMock,
                             side_effect=AssertionError('expanded points')), \
                patch.object(m, '_point_owners', side_effect=AssertionError('expanded owners')), \
                patch.object(m, '_binding_attributes', wraps=m._binding_attributes) as checked:
            session = ResponseSession(ctx, runs, dt=.01)
            checked.assert_called_once()
            self.assertEqual(session._local_rows.tolist(), list(range(77944, 77952)))
            session.close()
        ctx.plan = ParallelPlan.regular(field_ranks=1, material_groups=2, ranks_per_group=2,
                                        points_per_group=16, first_point=1)
        ctx.group = _plan_groups(ctx.plan)[1]
        labels = {i: f'p{i}' for i in range(1, 33)}
        record = dict(schema='salmonpy.point-run/1', run_id='test',
                      points=[dict(point_id=q, material_id='model', definition_digest='a'*64)
                              for q in labels.values()])
        runs = m._BindingRuns((32,), (binding,))
        with patch.object(ResponseSession, '_initial_current_records', return_value=None):
            session = ResponseSession(ctx, runs, dt=.01, point_record=record, point_map=labels)
            metadata = session.identity_record()
            metadata['mpi_point_map'][0]['ranks'].clear()
            self.assertEqual(metadata['mpi_point_map'][1]['ranks'], [1, 2])
            self.assertEqual(session.identity_record()['mpi_point_map'][0]['ranks'], [1, 2])
            session.close()
            record['points'][-1]['material_id'] = 'changed'
            with self.assertRaisesRegex(ValueError, 'one cached binding'):
                ResponseSession(ctx, runs, dt=.01, point_record=record, point_map=labels)

    def test_descriptor_vote(self):
        from concurrent.futures import ThreadPoolExecutor
        plan = ParallelPlan.regular(field_ranks=1, material_groups=1, ranks_per_group=3,
                                    points_per_group=32)
        from salmonpy.field_input import FieldContract
        from salmonpy.timing import TimeSpec, InputPort, OutputPort
        for fault in (None, 'order', 'backend', 'dt', 'run', 'label', 'material', 'initial',
                      'clock', 'unit', 'position', 'position_unit', 'gauge'):
            solvers = [Domain(1), Domain(3)]
            leaders = Domain(2)
            def worker(rank):
                gid = int(rank > 0)
                group = plan.groups[gid]
                leader = leaders.endpoint(gid)
                context = SimpleNamespace(plan=plan, group=group, _dependents=0,
                    is_leader=rank < 2, solver_comm=solvers[gid].endpoint(rank-gid),
                    leaders=SimpleNamespace(bcast=leader.bcast, allgather=leader.allgather))
                provider = SimpleNamespace(identity='initial', prepare=Mock(return_value='ok'))
                backend = SimpleNamespace(identity='changed' if fault == 'backend' and rank == 3 else 'model',
                    execution='collective', reduction='leader',
                    create_state=lambda *args: SimpleNamespace(close=lambda: None, step_fields=lambda packet: None))
                changed = fault if rank == 3 else None
                mapping = {i: f'p{i}' for i in range(32)}
                if changed == 'label':
                    mapping[30], mapping[31] = mapping[31], mapping[30]
                record = dict(schema='salmonpy.point-run/1', run_id='other' if changed == 'run' else 'test',
                    points=[dict(point_id=mapping[i], material_id='m',
                                 definition_digest=('b' if changed == 'material' else 'a')*64,
                                 initial_state_id='seed',
                                 initial_state_digest=('d' if changed == 'initial' else 'c')*64)
                            for i in range(32)])
                def contract(i):
                    variation = changed if i == 31 else None
                    unit = 'other' if variation == 'unit' else 'A/c:au'
                    timing = TimeSpec(.01, (InputPort('A', unit=unit),),
                                      (OutputPort('j', offset=.5 if variation == 'clock' else 0),))
                    return FieldContract(timing, {'A': unit}, (i, int(variation == 'position'), 0),
                                         'velocity' if variation == 'gauge' else 'custom',
                                         'angstrom' if variation == 'position_unit' else 'bohr')
                kwargs = dict(point_record=record, point_map=mapping,
                              field_contracts={i: contract(i) for i in range(32)})
                if fault == 'dt':
                    kwargs.pop('field_contracts')
                a, b = (MaterialBinding(key, provider, backend) for key in ('a', 'b'))
                bindings = {i: a if i%2 else b for i in range(32)}
                if fault == 'order' and rank == 3:
                    bindings[30], bindings[31] = bindings[31], bindings[30]
                if fault:
                    with self.assertRaisesRegex(ValueError, 'binding descriptors differ'):
                        ResponseSession(context, bindings, dt=.02 if fault == 'dt' and rank == 3 else .01, **kwargs)
                    provider.prepare.assert_not_called()
                else:
                    session = ResponseSession(context, bindings, dt=.01, **kwargs)
                    self.assertEqual(session._point_metadata['point_run'], record)
                    self.assertEqual(provider.prepare.call_count, 2*gid)
                    session.close()
            with patch.object(ResponseSession, '_initial_current_records', return_value=None), ThreadPoolExecutor(4) as pool:
                list(pool.map(worker, range(4)))

    def test_unsupported_and_malformed_sizes_fail_before_callbacks(self):
        for sizes in ((1,),(),(True,),(0,),(1,1),'1,2'):
            provider=SimpleNamespace(identity='initial',prepare=Mock(side_effect=AssertionError('prepare called')))
            backend=SimpleNamespace(identity='custom',execution='collective',reduction='leader',
                                    supported_group_sizes=sizes,create_state=Mock())
            with self.subTest(sizes=sizes):
                with self.assertRaisesRegex(ValueError,'supported_group_sizes'):
                    ResponseSession(self.context(),{10:MaterialBinding('custom',provider,backend)},dt=.01)
                provider.prepare.assert_not_called()
                backend.create_state.assert_not_called()

    def test_invalid_execution_mode_rejected_before_callbacks(self):
        provider=SimpleNamespace(identity='initial',prepare=Mock())
        backend=SimpleNamespace(identity='custom',execution='collective',reduction='leader',create_state=Mock())
        with self.assertRaisesRegex(ValueError,'execution_mode'):
            ResponseSession(self.context(),{10:MaterialBinding('custom',provider,backend)},dt=.01,execution_mode='fast')
        provider.prepare.assert_not_called()

    def test_batch_contract_rejected_before_preparation(self):
        for batch in (True, 'yes'):
            provider = SimpleNamespace(identity='initial', prepare=Mock())
            backend = SimpleNamespace(identity='batch', execution='collective',
                                      reduction='leader', batch_updates=batch,
                                      create_state=Mock())
            with self.subTest(batch=batch), self.assertRaisesRegex(ValueError, 'batch'):
                ResponseSession(self.context(), {10: MaterialBinding('batch', provider, backend)}, dt=.01)
            provider.prepare.assert_not_called()

    def test_response_phase_admission_precedes_provider_calls(self):
        provider = SimpleNamespace(identity='initial', prepare=Mock())
        backend = SimpleNamespace(identity='broker', execution='collective', reduction='leader',
                                  requires_response_phase=True, create_state=Mock())
        binding = MaterialBinding('broker', provider, backend)
        with self.assertRaisesRegex(ValueError, 'phase'):
            ResponseSession(self.context(), {10: binding}, dt=.01)
        phase = SimpleNamespace(identity='phase', admit=Mock(side_effect=ValueError('phase rejected')), after_input=Mock(), commit=Mock(), discard=Mock())
        with self.assertRaisesRegex(ValueError, 'phase rejected'):
            ResponseSession(self.context(), {10: binding}, dt=.01, response_phase=phase)
        provider.prepare.assert_not_called()

    def test_packet_wrapper_keeps_live_optional_declaration(self):
        from salmonpy.material_response import packetize_A_binding
        backend=SimpleNamespace(identity='custom',execution='leader_only',reduction='leader',
                                supported_group_sizes=(1,))
        binding=MaterialBinding('custom',SimpleNamespace(identity='initial'),backend)
        wrapped=packetize_A_binding(binding,field_phase='endpoint')
        self.assertEqual(wrapped.backend.supported_group_sizes,(1,))
        backend.supported_group_sizes=(2,)
        self.assertEqual(wrapped.backend.supported_group_sizes,(2,))

    def test_local_binding_snapshot_survives_initialization(self):
        context = self.context()
        context.plan = ParallelPlan((*context.plan.groups,
                                     SolverGroup('remote', range(3, 11), (20, 30, 40))))
        context._dependents = 0
        factory = SimpleNamespace(new_state=lambda p: SimpleNamespace(close=lambda: None),
                                  close=lambda: None)
        provider = SimpleNamespace(identity='initial', prepare=Mock(return_value='prepared'))
        backend = SimpleNamespace(identity='custom', execution='collective', reduction='leader',
                                  open_group=Mock(return_value=factory))
        a, b = (MaterialBinding(key, provider, backend) for key in ('a', 'b'))
        bindings = {40: b, 10: a, 30: b, 20: a}
        with patch.dict('sys.modules', {'mpi4py': SimpleNamespace(MPI=SimpleNamespace())}):
            session = ResponseSession(context, bindings, dt=.01)
        try:
            self.assertEqual(session._local_bindings, {10: a})
            self.assertIsNotNone(session._binding_snapshot)
            bindings.clear()
            self.assertEqual(list(session.bindings.items()), [(40, b), (10, a), (30, b), (20, a)])
            self.assertIs(session.bindings[40], b)
            provider.prepare.assert_called_once()
        finally:
            session.close()

    def test_material_tree_opt_in_and_cleanup(self):
        context = self.context()
        context._dependents = 0
        provider = SimpleNamespace(identity='initial', prepare=Mock(return_value='prepared'))
        backend = SimpleNamespace(identity='custom', execution='collective', reduction='leader',
                                  create_state=Mock(return_value=SimpleNamespace(close=Mock())))
        binding = MaterialBinding('material', provider, backend)
        for options, enabled in (({}, True), (dict(hierarchical_material=True), True),
                                 (dict(execution_mode='checked'), False),
                                 (dict(hierarchical_material=True, execution_mode='checked'), False)):
            with patch.dict('sys.modules', {'mpi4py': SimpleNamespace(MPI=SimpleNamespace())}), patch(
                    'salmonpy._direct_response._MaterialTree.create') as create:
                session = ResponseSession(context, {10: binding}, dt=.01, **options)
                self.assertIs(session._material_tree, create.return_value if enabled else None)
                summed = enabled and options.get('hierarchical_material', False)
                self.assertIs(session._current_tree, create.return_value if summed else None)
                session.close()
                self.assertIsNone(session._current_tree)
                self.assertIsNone(session._material_tree)
                session.close()
                self.assertEqual(create.call_count, int(enabled))
                self.assertEqual(create.return_value.close.call_count, int(enabled))
                self.assertEqual(context._dependents, 0)

    def test_optional_group_factory_is_session_owned_and_custom(self):
        from unittest.mock import patch
        events=[]
        context=self.context()
        group=SolverGroup('material',(1,2),point_ids=(10,20))
        context.plan=ParallelPlan((context.plan.groups[0],group));context.group=group
        context._dependents=0
        factory=SimpleNamespace(new_state=lambda p:SimpleNamespace(close=lambda:events.append(('close',p))),
                                close=lambda:events.append(('factory',None)))
        provider=SimpleNamespace(identity='initial',prepare=Mock(return_value='prepared'))
        backend=SimpleNamespace(identity='custom',execution='collective',reduction='leader',
                                open_group=Mock(return_value=factory),create_state=Mock(side_effect=AssertionError('legacy route')))
        binding=MaterialBinding('material',provider,backend)
        with patch.dict('sys.modules', {'mpi4py': SimpleNamespace(MPI=SimpleNamespace())}):
            session=ResponseSession(context,{10:binding,20:binding},dt=.01)
        provider.prepare.assert_called_once();backend.open_group.assert_called_once()
        self.assertIsNot(session.states[10],session.states[20])
        session.close();session.close()
        self.assertEqual(events,[('close',10),('close',20),('factory',None)])
        self.assertEqual(context._dependents,0)


class BatchResponseTests(unittest.TestCase):
    def test_batch_updates_each_binding_once_without_point_steps(self):
        import numpy as np
        from unittest.mock import patch
        from salmonpy.material_response import _StepAdapter
        events = []
        a = SimpleNamespace(step_group=lambda ids, values: events.append(('a', ids)) or values.copy())
        b = SimpleNamespace(step_group=lambda ids, values: events.append(('b', ids)) or values.copy())
        context = SimpleNamespace(
            group=SolverGroup('material', (1,), point_ids=(10, 20, 30)),
            solver_comm=LocalComm(), is_leader=True,
        )
        session = object.__new__(ResponseSession)
        session.context = context
        session._execution_mode = 'checked'
        session._group_factories = {'a': a, 'b': b}
        session.bindings = {
            point: SimpleNamespace(key=key, backend=SimpleNamespace(reduction='leader', batch_updates=True))
            for point, key in ((10, 'a'), (20, 'b'), (30, 'a'))
        }
        session._adapters = {
            p: _StepAdapter(SimpleNamespace(step=Mock(side_effect=AssertionError('point step called'))))
            for p in context.group.point_ids
        }
        values = np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]])
        with patch.dict('sys.modules', {'mpi4py': SimpleNamespace(MPI=SimpleNamespace(SUM=None))}):
            result, error, origin = session._material_update(values, None, field_packets=False)
        self.assertIsNone(error)
        self.assertIsNone(origin)
        np.testing.assert_array_equal(result, values)
        self.assertEqual(events, [('a', (10, 30)), ('b', (20,))])
        # Restoring replaces the adapters, but the row layout must stay reusable.
        plan = session._material_plan
        previous = session._adapters
        session._adapters = {p: _StepAdapter(SimpleNamespace()) for p in previous}
        events.clear()
        with patch.dict('sys.modules', {'mpi4py': SimpleNamespace(MPI=SimpleNamespace(SUM=None))}):
            again, error, _ = session._material_update(-values, None, field_packets=False)
        self.assertIsNone(error)
        self.assertIs(session._material_plan, plan)
        self.assertEqual(again.tobytes(), (-values).tobytes())
        self.assertEqual(events, [('a', (10, 30)), ('b', (20,))])
        for row, point in enumerate(context.group.point_ids):
            self.assertEqual(previous[point].A.tobytes(), values[row].tobytes())
            self.assertEqual(session._adapters[point].A.tobytes(), (-values[row]).tobytes())
        a.step_group = Mock(return_value=np.array([[1., 2., 3.], [np.nan, 0., 0.]]))
        events.clear()
        with patch.dict('sys.modules', {'mpi4py': SimpleNamespace(MPI=SimpleNamespace(SUM=None))}):
            _, error, origin = session._material_update(values, None, field_packets=False)
        self.assertIsNotNone(error)
        self.assertEqual(origin, 1)
        self.assertEqual(events, [])
