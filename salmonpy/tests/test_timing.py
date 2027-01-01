import json
import unittest
from fractions import Fraction
import numpy as np
from salmonpy.timing import TimeSpec, InputPort, OutputPort, crystal_default, check_loop
from salmonpy.maxwell import Longitudinal, Transverse, couple

FIELD = TimeSpec(.1, (InputPort('j', lag=1, uses_t0=False),), (OutputPort('A'),))


class _State:
    def __init__(self, owner, dt):
        self.owner = owner; self.dt = dt; self.k = 0
    @property
    def time(self): return self.k*self.dt
    @property
    def current(self): return np.array([0., 0., 1e-3])
    def step(self, A):
        self.k += 1; return np.array([0., 0., 1e-3])
    def close(self): self.owner.closed += 1


class Declared:
    """Matter test double with an explicit timing declaration built from ``ports``."""
    backend = 'declared-test'
    def __init__(self, inputs=(InputPort('A'),), outputs=(OutputPort('J_matter'),), clock_offset=0):
        self.inputs = inputs; self.outputs = outputs; self.clock_offset = clock_offset; self.closed = 0
    def new_state(self, *, dt, time0, initial_A):
        state = _State(self, dt)
        state.timing = TimeSpec(dt, self.inputs, self.outputs, clock_offset=self.clock_offset)
        return state


class TimeSpecTests(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(InputPort('A', offset='1/2').offset, Fraction(1, 2))
        self.assertEqual(OutputPort('A', offset=.5).offset, Fraction(1, 2))
        for bad in (.3, 1, -0.5, True, 'x'):
            with self.assertRaises(ValueError): InputPort('A', offset=bad)
        with self.assertRaises(ValueError): InputPort('B')
        with self.assertRaises(ValueError): InputPort('A', sampling='linear')
        with self.assertRaises(ValueError): InputPort('A', lag=-1)
        with self.assertRaises(ValueError): OutputPort('A', at_t0='maybe')
        with self.assertRaises(ValueError): TimeSpec(.1, (InputPort('A'), InputPort('A')), ())
        with self.assertRaises(ValueError): TimeSpec(0., (), ())
        with self.assertRaises(TypeError): TimeSpec(.1, (OutputPort('A'),), ())

    def test_schema_rejected_and_roundtrip(self):
        original = crystal_default(.1)
        record = original.to_dict()
        self.assertEqual(TimeSpec.from_dict(record), original)
        record['schema'] = 'salmonpy.time/999'
        with self.assertRaisesRegex(ValueError, 'schema'):
            TimeSpec.from_dict(record)

    def test_record_is_json(self):
        record = TimeSpec(.1, (InputPort('A', offset='1/2'),), (OutputPort('j'),), clock_offset=.5).to_dict()
        self.assertEqual(json.loads(json.dumps(record))['inputs']['A']['offset'], '1/2')
        self.assertEqual(record['schema'], 'salmonpy.time/2')


class CheckLoopTests(unittest.TestCase):
    def test_crystal_default_couples_with_field(self):
        self.assertEqual(check_loop(FIELD, crystal_default(.1)), ())
        legacy = TimeSpec(.1, (InputPort('A'),), (OutputPort('J_matter'),))
        self.assertEqual(check_loop(FIELD, legacy), ('j = -J_matter (electronic charge -1)',))

    def test_rejections(self):
        cases = {
            'offset': TimeSpec(.1, (InputPort('A'),), (OutputPort('J_matter'),), clock_offset='1/2'),
            'sampling': TimeSpec(.1, (InputPort('A', sampling='interval_average'),), (OutputPort('J_matter'),)),
            'adapter': TimeSpec(.1, (InputPort('A'),), (OutputPort('E'),)),
            'dt': crystal_default(.2),
            't0': crystal_default(.1, t0=1.),
        }
        for name, spec in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                check_loop(FIELD, spec, matter_out=spec.outputs[0].quantity)

    def test_zero_total_lag_is_rejected(self):
        implicit = TimeSpec(.1, (InputPort('j', lag=0, uses_t0=False),), (OutputPort('A'),))
        with self.assertRaisesRegex(ValueError, 'lag 0'): check_loop(implicit, crystal_default(.1))

    def test_placeholder_at_t0_is_rejected_when_used(self):
        field = TimeSpec(.1, (InputPort('j', lag=1, uses_t0=True),), (OutputPort('A'),))
        matter = TimeSpec(.1, (InputPort('A'),), (OutputPort('J_matter', at_t0='zero'),))
        with self.assertRaisesRegex(ValueError, 'placeholder'): check_loop(field, matter)
        check_loop(FIELD, matter)  # the field does not use t=0: accepted


class CoupleTimingTests(unittest.TestCase):
    def test_mismatch_rejected_before_stepping_and_state_closed(self):
        matter = Declared(clock_offset='1/2')
        with self.assertRaises(ValueError): couple(matter, Longitudinal(), dt=.1, steps=3, execution_mode='checked')
        self.assertEqual(matter.closed, 1)

    def test_charge_current_output_is_not_negated(self):
        matter = Declared(outputs=(OutputPort('j'),))
        result = couple(matter, Transverse(), dt=.1, steps=2, execution_mode='checked')
        np.testing.assert_array_equal(result.current[:, 0, 2], 1e-3)
        self.assertNotIn('J_matter', result.timing['matter'][0]['outputs'])

    def test_matter_current_is_converted_and_recorded(self):
        result = couple(Declared(), Transverse(), dt=.1, steps=2, execution_mode='checked')
        np.testing.assert_array_equal(result.current[:, 0, 2], -1e-3)
        self.assertEqual(result.timing['field']['inputs']['j']['lag'], 1)
        self.assertFalse(result.timing['field']['inputs']['j']['uses_t0'])
        self.assertEqual(result.timing['matter'][0]['outputs']['J_matter']['at_t0'], 'physical')

    def test_backend_without_declaration_uses_crystal_default(self):
        class Plain(Declared):
            def new_state(self, **kw):
                return _State(self, kw['dt'])
        with self.assertWarnsRegex(UserWarning, 'no timing declaration'):
            result = couple(Plain(), Transverse(), dt=.1, steps=1, execution_mode='checked')
        np.testing.assert_array_equal(result.current[:, 0, 2], 1e-3)  # crystal contract: already j
        self.assertIn('crystal protocol default', result.timing['matter'][0]['integrator'])


if __name__ == '__main__':
    unittest.main()

class FieldSubstepTests(unittest.TestCase):
    def make(self,dt=.01,quantum_dt=.02):
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from salmonpy.coupled import NativeEHField
        from salmonpy.material_response import _response_timing
        field=object.__new__(NativeEHField)
        comm=NS(allgather=lambda v:[v],bcast=lambda v,root=0:v)
        context=NS(group=NS(role='field'),plan=NS(point_ids=(1,)),is_leader=True,
                   solver_comm=comm,leaders=comm)
        field.context=context;field.dt=dt;field.step_index=0;field.closed=False;field.failed=False
        field.point_ids=(1,);field.A=np.zeros((1,3));field.E=field.A.copy()
        field.capacity=100;field.current_rows=None;field.current_rows_by_rank=None;field.manifest={};field._write_manifest=lambda:None
        response=NS(context=context,dt=quantum_dt,step_index=0,closed=False,failed=False,
                    _field_contracts=None,timing_records=lambda:{1:_response_timing(quantum_dt,'test').to_dict()})
        def agree(error):
            if error:raise ValueError(error)
        response.agree=agree;events=[];held=[]
        def advance(j):
            events.append('field');held.append(j.copy());field.step_index+=1;field.A=field.A+.01
            return field.A.copy()
        field.advance_owned=advance;field.advance=advance
        def material(r,A,error,**kw):
            agree(error);events.append('electrons');r.step_index+=1;return np.full((1,3),r.step_index)
        self.addCleanup(patch.stopall)
        patch('salmonpy.coupled._select_response_admission',return_value=False).start()
        patch('salmonpy.coupled._response_from_field',side_effect=material).start()
        return response,field,events,held

    def test_explicit_initial_current_drives_first_update_and_is_detached(self):
        from salmonpy.coupled import FieldSubcycledStepper
        for policy in ('hold-last-accepted', 'linear-extrapolation'):
            with self.subTest(policy=policy):
                response, field, events, used = self.make()
                supplied = {1: np.array([.25, -.5, .75])}
                expected = supplied[1].copy()
                stepper = FieldSubcycledStepper(
                    response, field, field_steps=2,
                    current_policy=policy, initial_current=supplied,
                )
                supplied[1][:] = 99
                self.assertIsNone(stepper._previous_J)
                np.testing.assert_array_equal(stepper.field_current, [expected])
                self.assertEqual(events, [])
                stepper.step(after_field_step=lambda state: None)
                for current in used:
                    np.testing.assert_array_equal(current, [expected])
                np.testing.assert_array_equal(stepper._previous_J, [expected])

    def test_fixed_sampling_contract(self):
        from salmonpy.coupled import FieldSubcycledStepper
        from unittest.mock import Mock
        for sampling in ('electronic-endpoint', 'per-optical-step'):
            r, f, events, _ = self.make()
            r.execution_mode = 'performance'
            driver = FieldSubcycledStepper(r, f, field_steps=2, sampling=sampling,
                                           current_policy='hold-last-accepted')
            driver._merge_response_admission = True
            f.context.solver_comm.allgather = lambda v: self.fail('unexpected observer vote')
            if sampling == 'electronic-endpoint':
                r._abort_step = Mock(side_effect=RuntimeError('aborted'))
                with self.assertRaisesRegex(RuntimeError, 'aborted'):
                    driver.step(before_field_step=lambda field: None)
                r._abort_step.assert_called_once_with('electronic-endpoint sampling forbids field callbacks')
                self.assertEqual(events, [])
            else:
                seen = []
                for callback in (None, lambda field: seen.append(field.step_index), None):
                    self.assertEqual(driver.step(after_field_step=callback)['point_sampling'], sampling)
                self.assertEqual(seen, [3, 4])
                self.assertEqual(f.step_index, 6)

    def test_fixed_sampling_disagreement(self):
        from salmonpy.coupled import FieldSubcycledStepper
        r, f, events, _ = self.make()
        f.context.solver_comm.bcast = lambda v, root: (*v[:4], 'dynamic', *v[5:])
        with self.assertRaisesRegex(ValueError, 'parameters differ'):
            FieldSubcycledStepper(r, f, field_steps=2, sampling='per-optical-step')
        self.assertEqual(events, [])

    def test_material_current_ownership(self):
        from salmonpy.coupled import CoupledStepper, FieldSubcycledStepper, PacketCoupledStepper
        from salmonpy._direct_response import checkpoint_material_rows, local_material_rows
        from types import SimpleNamespace as NS
        r, _, events, _ = self.make()
        c = r.context
        c.group = NS(role='material', point_ids=(20, 90))
        c.plan = NS(point_ids=(10, 20, 30, 90))
        c.field_group = 0
        r._local_rows = np.array([1, 3])
        source = {p: [p, -0., 1.] for p in c.plan.point_ids}
        stepper = FieldSubcycledStepper(r, field_steps=2, initial_current=source)
        self.assertIsNone(stepper.field_current)
        source[20][0] = -1
        self.assertEqual(stepper.J.nbytes, 48)
        np.testing.assert_array_equal(stepper.J[:, 0], [20, 90])
        dense = checkpoint_material_rows(r, stepper.J)
        np.testing.assert_array_equal(dense[:, 0], [0, 20, 0, 90])
        self.assertEqual(local_material_rows(r, dense).tobytes(), stepper.J.tobytes())
        self.assertEqual(CoupledStepper(r).J.shape, (2, 3))
        r._field_contracts = {}
        self.assertEqual(PacketCoupledStepper(r).J.shape, (2, 3))
        self.assertEqual(events, [])

    def test_material_current_chunk_boundaries(self):
        from salmonpy.coupled import FieldSubcycledStepper as Driver, _initial_current_digest
        points = tuple(range(8200))
        rows = np.array([0, 4095, 4096, 8199])
        source = {p: [p, -0., -p] for p in points}
        for current in (None, source):
            local, digest = Driver._material_initial_current(points, current, rows)
            dense = Driver._initial_current_rows(points, current)
            self.assertEqual(local.tobytes(), dense[rows].tobytes())
            self.assertEqual(digest, _initial_current_digest(dense))
        source[8198][0] += 1
        other, changed = Driver._material_initial_current(points, source, rows)
        self.assertNotEqual(changed, digest)
        np.testing.assert_array_equal(other, local)
        for bad in (np.inf, np.nan):
            source[8198][0] = bad
            with self.assertRaisesRegex(ValueError, '8198'):
                Driver._material_initial_current(points, source, rows)
        source[-1] = source.pop(8198)
        with self.assertRaisesRegex(ValueError, 'every plan point'):
            Driver._material_initial_current(points, source, rows)

    def test_initial_current_digest(self):
        from salmonpy.coupled import _initial_current_digest
        rows = np.zeros((4097, 3))
        baseline = _initial_current_digest(rows)
        self.assertEqual(len(baseline), 32)
        rows[0, 0] = -0.
        self.assertEqual(_initial_current_digest(rows), baseline)
        self.assertTrue(np.signbit(rows[0, 0]))
        rows[-1, 2] = 1.
        self.assertNotEqual(_initial_current_digest(rows), baseline)
        self.assertEqual(_initial_current_digest(rows), _initial_current_digest(rows.astype('>f8')))

    def test_initial_current_plan_order_and_rank_disagreement(self):
        from salmonpy.coupled import FieldSubcycledStepper
        rows = FieldSubcycledStepper._initial_current_rows(
            (9, 2), {2: [4, 5, 6], 9: [1, 2, 3]},
        )
        np.testing.assert_array_equal(rows, [[1, 2, 3], [4, 5, 6]])
        response, field, events, used = self.make()
        from salmonpy.coupled import _initial_current_digest
        def disagree(value, root):
            self.assertEqual(value[-1], _initial_current_digest(np.array([[1., 2., 3.]])))
            return (*value[:-1], _initial_current_digest(np.array([[1., 2., 4.]])))
        from types import SimpleNamespace
        field.context.leaders = SimpleNamespace(bcast=lambda value, root: value)
        field.context.solver_comm.bcast = disagree
        field.context.solver_comm.allgather = lambda v: self.fail('unexpected current gather')
        with self.assertRaisesRegex(ValueError, 'differ across (ranks|groups)'):
            FieldSubcycledStepper(
                response, field, field_steps=2,
                current_policy='hold-last-accepted', initial_current={1: [1, 2, 3]},
            )
        self.assertEqual(events, [])
        self.assertEqual(field.manifest, {})

    def test_initial_current_requires_all_points_and_valid_vectors(self):
        from salmonpy.coupled import FieldSubcycledStepper
        for value in ({}, {2: [0, 0, 0]}, {1: None},
                      {1: [0, 0]}, {1: [0, np.nan, 0]},
                      {1: [0, np.inf, 0]}, [[0, 0, 0]]):
            with self.subTest(value=value):
                response, field, events, used = self.make()
                with self.assertRaisesRegex(ValueError, 'initial current'):
                    FieldSubcycledStepper(
                        response, field, field_steps=2,
                        current_policy='hold-last-accepted', initial_current=value,
                    )
                self.assertEqual(events, [])
                self.assertEqual(field.step_index, 0)

    def test_field_updates_hold_current_and_use_one_electronic_endpoint(self):
        from salmonpy.coupled import FieldSubcycledStepper
        for count in (1,2,4,10):
            with self.subTest(field_steps=count):
                r,f,events,held=self.make(.02/count,.02)
                stepper=FieldSubcycledStepper(r,f,field_steps=count,current_policy='hold-last-accepted')
                for n in range(3):
                    frame=stepper.step(after_field_step=lambda field:None)
                    self.assertEqual(frame['field_step'],(n+1)*count)
                    self.assertEqual(frame['electronic_step'],n+1)
                    self.assertAlmostEqual(frame['electronic_field_clock'],(n+1)*.02+.01/count)
                self.assertEqual(events,(['field']*count+['electrons'])*3)
                for i,j in enumerate(held):np.testing.assert_array_equal(j,float(i//count))

    def test_unobserved_block_uses_batch_but_callback_reads_every_step(self):
        from salmonpy.coupled import FieldSubcycledStepper
        r,f,events,used=self.make()
        calls=[]
        def batch(now,previous,*,field_steps,current_policy):
            calls.append((field_steps,current_policy,previous))
            for _ in range(field_steps):f.advance_owned(now)
            return f.A.copy()
        f.advance_substeps=batch
        stepper=FieldSubcycledStepper(r,f,field_steps=2)
        first=stepper.step()
        observed=[]
        second=stepper.step(after_field_step=lambda field:observed.append(field.step_index))
        self.assertEqual(calls,[(2,'linear-extrapolation',None)])
        self.assertEqual(observed,[3,4])
        self.assertEqual(first['electronic_step'],1)
        self.assertEqual(second['electronic_step'],2)
        self.assertNotIn('A_over_c',second)
        self.assertIn('A_electronic_over_c',second)
        self.assertIn('A_field_integral_over_c',second)
        self.assertEqual(first['point_sampling'],'electronic-endpoint')
        self.assertEqual(second['point_sampling'],'per-optical-step')
        f.context.solver_comm.allgather=lambda value:[value,True]
        f.advance_substeps=lambda *args,**kwargs:self.fail('remote observation requires every optical step')
        third=stepper.step()
        self.assertEqual(third['point_sampling'],'per-optical-step')
        self.assertEqual(f.step_index,6)


    def test_invalid_ratio_or_partial_failure_is_not_silently_reused(self):
        from salmonpy.coupled import FieldSubcycledStepper
        for count in (0,True,1.5,3):
            r,f,_,_=self.make()
            with self.subTest(count=count),self.assertRaises(ValueError):FieldSubcycledStepper(r,f,field_steps=count)
            self.assertEqual(f.step_index,0)
        for policy in ('hold-last-accepted', 'linear-extrapolation'):
            for failure in ('response_closed', 'response_started', 'field_started',
                            'field_points', 'electric_port', 'matter_current', 'field_contract'):
                with self.subTest(policy=policy, failure=failure):
                    response, field, events, used = self.make()
                    if failure == 'response_closed':
                        response.closed = True
                    elif failure == 'response_started':
                        response.step_index = 1
                    elif failure == 'field_started':
                        field.step_index = 1
                    elif failure == 'field_points':
                        field.point_ids = (99,)
                    elif failure == 'field_contract':
                        response._field_contracts = {}
                    else:
                        inputs = (InputPort('E'),) if failure == 'electric_port' else (InputPort('A'),)
                        outputs = (OutputPort('j'),) if failure == 'electric_port' else (OutputPort('J_matter'),)
                        response.timing_records = lambda: {1: TimeSpec(.02, inputs, outputs).to_dict()}
                    before = field.step_index
                    with self.assertRaises(ValueError):
                        FieldSubcycledStepper(response, field, field_steps=2, current_policy=policy)
                    self.assertEqual(field.step_index, before)
                    self.assertEqual(events, [])
                    self.assertEqual(used, [])
            response, field, events, used = self.make()
            with self.assertRaisesRegex(ValueError, 'current policy'):
                FieldSubcycledStepper(response, field, field_steps=2, current_policy='unknown')
            valid = FieldSubcycledStepper(response, field, field_steps=2, current_policy=policy)
            self.assertEqual(valid.timing['current_policy'], policy)
            self.assertEqual(events, [])
        r,f,events,_=self.make();stepper=FieldSubcycledStepper(r,f,field_steps=2)
        def fail(field):raise ValueError('observation failed')
        with self.assertRaisesRegex(ValueError,'observation failed'):stepper.step(after_field_step=fail)
        self.assertTrue(r.failed);self.assertEqual(events,['field'])
        with self.assertRaises(ValueError):stepper.step()

    def test_window_driver_absolute_saves_and_clock_stop(self):
        from salmonpy.coupled import FieldSubcycledStepper
        from salmonpy.checkpointing import CheckpointSchedule
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        for mode in ('checked', 'performance'):
            r, f, _, _ = self.make()
            r.execution_mode = mode
            r.context._error_comm = NS(size=1, allgather=lambda x: [x])
            f.capacity = 1200
            d = FieldSubcycledStepper(r, f, field_steps=2, sampling='per-optical-step')
            r.step_index = d.step_index = 255
            f.step_index = 510
            schedule = CheckpointSchedule(interval_steps=257, initial_step=255)
            plans, frames, saves = [], [], []
            def plan(n):
                plans.append(n)
                return None, None
            def save(n):
                self.assertEqual(plans[-1], n)
                self.assertEqual(frames[-1]['electronic_step'], n)
                saves.append(n)
            self.assertEqual(d.run_until(513, callbacks_at=plan, on_frame=frames.append,
                                         schedule=schedule, save=save), 513)
            self.assertEqual(saves, [512])
            self.assertEqual(plans, list(range(256, 514)))
            with self.assertRaises(ValueError):
                d.run_until(514, schedule=CheckpointSchedule(interval_steps=5), save=save)
            with patch('salmonpy.checkpointing.time.monotonic', return_value=10.):
                timed = CheckpointSchedule(stop_after_seconds=5., started_at=0., initial_step=513)
                with patch.object(d, '_history_frame', side_effect=AssertionError('no output')):
                    self.assertEqual(d.run_until(520, schedule=timed, save=saves.append), 514)
            self.assertEqual(saves, [512, 514])
            self.assertTrue(timed.stopped)
            self.assertEqual(f.step_index, 1028)

    def test_causal_linear_substeps_and_endpoint_clock(self):
        from salmonpy.coupled import FieldSubcycledStepper
        r,f,events,used=self.make(.005,.02)
        stepper=FieldSubcycledStepper(r,f,field_steps=4)
        for n in range(3):
            frame=stepper.step(after_field_step=lambda field:None)
            self.assertAlmostEqual(frame['electronic_field_clock'],(n+1)*.02)
        for j in used[:4]:np.testing.assert_array_equal(j,0.)
        for n in (1,2):
            for sub in range(4):
                np.testing.assert_allclose(used[4*n+sub],n+(sub+.5)/4,rtol=0,atol=0)
        self.assertEqual(stepper.timing['electronic_time_origin_au'],0.)
        self.assertEqual(stepper.timing['current_policy'],'linear-extrapolation')
        self.assertEqual(events,(['field']*4+['electrons'])*3)
        from salmonpy.errors import NumericalError
        baseline=stepper.J.copy()
        for value in (np.nan,np.inf,-np.inf):
            with self.subTest(nonfinite=value),self.assertRaises(NumericalError):
                stepper._mix(np.zeros((1,3)),np.full((1,3),value),np.zeros((1,3)),.5)
        with self.assertRaises(NumericalError):
            stepper._mix(np.full((1,3),1e308),np.full((1,3),1e308),np.full((1,3),-1e308),1.)
        np.testing.assert_array_equal(stepper.J,baseline)
        checked=stepper._mix(baseline,baseline,np.zeros((1,3)),.375)
        r.execution_mode='performance'
        np.testing.assert_array_equal(stepper._mix(baseline,baseline,np.zeros((1,3)),.375),checked)

    def test_substep_scratch_does_not_escape_or_reuse_restored_inputs(self):
        from salmonpy.coupled import FieldSubcycledStepper
        r, f, _, used = self.make(.005, .02)
        d = FieldSubcycledStepper(r, f, field_steps=4)
        observed = []
        def observe(field):
            observed.append(d.field_current)
        first = d.step(after_field_step=observe)
        endpoint = first['A_electronic_over_c'].tobytes()
        d.step(after_field_step=observe)
        buffers = d._current_mix.out, d._endpoint_mix.out
        saved = d.export_history()
        d.restore_history(saved)
        d.step(after_field_step=observe)
        self.assertIs(d._current_mix.out, buffers[0])
        self.assertIs(d._endpoint_mix.out, buffers[1])
        self.assertEqual(first['A_electronic_over_c'].tobytes(), endpoint)
        self.assertEqual([v.tobytes() for v in observed], [v.tobytes() for v in used])
        self.assertFalse(any(np.shares_memory(v, buffers[0]) for v in observed))
        f.current_rows = np.array([2, 0])
        d.J = np.arange(9., dtype=float).reshape(3, 3)
        d._previous_J = -d.J
        packed = d._pack_current()
        for s in range(4):
            expected = d.J.copy()
            expected[f.current_rows] *= 1 + 2 * (s + .5) / 4
            self.assertEqual(d._current_at_substep(s, packed).tobytes(), expected.tobytes())

    def test_linear_endpoint_A_is_trapezoidal_and_history_is_detached(self):
        from salmonpy.coupled import FieldSubcycledStepper
        r,f,_,_=self.make(.01,.02)
        def advance(j):
            f.step_index+=1
            f.E=np.full((1,3),f.step_index*.01)
            f.A=f.A-.01*f.E
            return f.A.copy()
        f.advance_owned=advance
        stepper=FieldSubcycledStepper(r,f,field_steps=2,current_policy='linear-extrapolation')
        frame=stepper.step(after_field_step=lambda field:None)
        np.testing.assert_allclose(frame['A_electronic_over_c'],-.5*.02**2,rtol=0,atol=1e-18)
        np.testing.assert_allclose(frame['A_field_integral_over_c'],-.0003,rtol=0,atol=1e-18)
        self.assertEqual(f.manifest['vector_potentials']['A_electronic_over_c']['clock_origin_au'],0.)
        self.assertEqual(f.manifest['electronic_clock_offset'],0.)
        history=stepper.export_history()
        saved=json.loads(json.dumps(history))
        history['J_accepted'][0][0]=999.
        self.assertEqual(stepper.J[0,0],1.)
        r2,f2,_,used=self.make(.01,.02)
        other=FieldSubcycledStepper(r2,f2,field_steps=2,current_policy='linear-extrapolation')
        f2.step_index=2;r2.step_index=1
        other.restore_history(saved)
        other.step(after_field_step=lambda field:None)
        np.testing.assert_array_equal(used[0],1.25)
        np.testing.assert_array_equal(used[1],1.75)
        self.assertEqual(stepper.step_index,1)
        bad=dict(saved,current_policy='hold-last-accepted')
        with self.assertRaises(ValueError):other.restore_history(bad)
        self.assertEqual(other.step_index,2)

    def test_checkpoint_index_binds_history_and_same_step_payloads(self):
        import tempfile
        from pathlib import Path
        from salmonpy.checkpointing import save_checkpoint_bundle, read_checkpoint_bundle
        from salmonpy.coupled import FieldSubcycledStepper
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            field_file = root / 'field.bin'
            electron_file = root / 'electron.bin'
            field_file.write_bytes(b'accepted-field-state')
            electron_file.write_bytes(b'{"step":1,"tag":"A"}')
            response, field, _, _ = self.make()
            stepper = FieldSubcycledStepper(response, field, field_steps=2)
            stepper.step(after_field_step=lambda value: None)
            history = stepper.export_history()
            index = root / 'index'
            saved = save_checkpoint_bundle(index, history=history,
                checkpoints={'field': field_file, 'electrons': electron_file})
            history['J_accepted'][0][0] = 900
            loaded = read_checkpoint_bundle(index, manifest_sha256=saved['manifest_sha256'])
            self.assertEqual(loaded['history']['J_accepted'][0][0], 1)
            next_response, next_field, _, used = self.make()
            next_stepper = FieldSubcycledStepper(next_response, next_field, field_steps=2)
            next_response.step_index = 1
            next_field.step_index = 2
            next_field.A = field.A.copy()
            next_field.E = field.E.copy()
            next_stepper.restore_history(loaded['history'])
            expected = stepper.step(after_field_step=lambda value: None)
            actual = next_stepper.step(after_field_step=lambda value: None)
            for key in ('J_charge', 'J_previous', 'A_electronic_over_c', 'A_field_integral_over_c', 'E_at_points'):
                np.testing.assert_array_equal(actual[key], expected[key])
            np.testing.assert_array_equal(used[0], 1.25)
            with self.assertRaises(FileExistsError):
                save_checkpoint_bundle(index, history=stepper.export_history(), checkpoints={'field': field_file})
            electron_file.write_bytes(b'{"step":1,"tag":"B"}')
            before = next_stepper.export_history()
            with self.assertRaises(ValueError):
                read_checkpoint_bundle(index)
            self.assertEqual(next_stepper.export_history(), before)
            electron_file.write_bytes(b'{"step":1,"tag":"A"}')
            with self.assertRaises(ValueError):
                read_checkpoint_bundle(index, manifest_sha256='0' * 64)

            payload = json.loads((index / 'index.json').read_text(encoding='utf-8'))
            import copy
            original_bytes = (index / 'index.json').read_bytes()
            for mutation in ('schema', 'ranks', 'owner', 'history-schema', 'history-step',
                             'history-dt', 'history-policy', 'history-vector', 'history-ownership'):
                malformed = copy.deepcopy(payload)
                history = malformed['entries'][0]['history']
                if mutation == 'schema':
                    malformed['schema'] = 'salmonpy.coupled-checkpoint-index/999'
                elif mutation == 'ranks':
                    malformed['ranks'] = 2
                elif mutation == 'owner':
                    malformed['entries'][0]['rank'] = 1
                elif mutation == 'history-schema':
                    history['schema'] = 'salmonpy.field-substeps-history/999'
                elif mutation == 'history-step':
                    history['step'] = True
                elif mutation == 'history-dt':
                    history['field_dt'] = 0.
                elif mutation == 'history-policy':
                    history['current_policy'] = 'unknown'
                elif mutation == 'history-vector':
                    history['J_accepted'] = [[float('nan'), 0., 0.]]
                else:
                    history['field_owner'] = False
                (index / 'index.json').write_text(json.dumps(malformed), encoding='utf-8')
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    read_checkpoint_bundle(index)
                self.assertEqual(next_stepper.export_history(), before)
            (index / 'index.json').write_bytes(original_bytes)
            payload['entries'][0]['history']['J_accepted'][0][0] = 123
            (index / 'index.json').write_text(json.dumps(payload), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'history checksum'):
                read_checkpoint_bundle(index)

    def test_composite_checkpoint_requires_an_accepted_common_boundary(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from salmonpy.coupled import FieldSubcycledStepper
        response, field, _, _ = self.make()
        stepper = FieldSubcycledStepper(response, field, field_steps=2)
        field.step_index = 1
        comm = SimpleNamespace(rank=0, size=1, allgather=lambda value: [value])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint'
            with self.assertRaisesRegex(ValueError, 'counter|boundary'):
                stepper.save_checkpoint(path, comm=comm)
            self.assertFalse(path.exists())
            self.assertEqual(field.step_index, 1)
            self.assertEqual(response.step_index, 0)


class PortContractTests(unittest.TestCase):
    def test_metadata_mismatch_is_rejected_before_coupling(self):
        for metadata in (
            {"unit": "SI:A"},
            {"axes": ("point", "xyz")},
            {"convention": "unscaled-A"},
            {"gauge": "length"},
            {"spatial_sampling": "cell-average"},
        ):
            with self.subTest(metadata=metadata):
                matter = TimeSpec(.1, (InputPort('A', **metadata),), (OutputPort('j'),))
                with self.assertRaises(ValueError):
                    check_loop(FIELD, matter)
                owner = Declared(inputs=matter.inputs, outputs=matter.outputs)
                with self.assertRaises(ValueError):
                    couple(owner, Transverse(), dt=.1, steps=2, execution_mode='checked')
                self.assertEqual(owner.closed, 1)

    def test_current_adapter_only_accepts_its_declared_sign_and_units(self):
        for output in (
            OutputPort('J_matter', convention='charge-current-density'),
            OutputPort('J_matter', unit='SI:A/m2'),
            OutputPort('j', convention='electron-number-current-density'),
        ):
            with self.subTest(output=output), self.assertRaises(ValueError):
                check_loop(FIELD, TimeSpec(.1, (InputPort('A'),), (output,)))
        self.assertEqual(check_loop(FIELD, crystal_default(.1)), ())

    def test_explicit_custom_ports_and_new_record_roundtrip(self):
        from dataclasses import replace
        port = InputPort('A', unit='custom-A', axes=('xyz',),
                         convention='custom-vector', gauge='custom',
                         spatial_sampling='volume-average')
        field = TimeSpec(.1, FIELD.inputs, (replace(OutputPort('A'), **{
            key: getattr(port, key) for key in
            ('unit', 'axes', 'convention', 'gauge', 'spatial_sampling')
        }),))
        matter = TimeSpec(.1, (port,), (OutputPort('j'),))
        check_loop(field, matter)
        record = json.loads(json.dumps(matter.to_dict()))
        self.assertEqual(TimeSpec.from_dict(record), matter)
        self.assertEqual(record['schema'], 'salmonpy.time/2')
        for key in ('unit', 'axes', 'convention', 'gauge', 'spatial_sampling'):
            broken = json.loads(json.dumps(record))
            del broken['inputs']['A'][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                TimeSpec.from_dict(broken)
        record['inputs']['A']['unit'] = None
        with self.assertRaises(ValueError):
            TimeSpec.from_dict(record)
        record['schema'] = 'salmonpy.time/1'
        with self.assertRaises(ValueError):
            TimeSpec.from_dict(record)
