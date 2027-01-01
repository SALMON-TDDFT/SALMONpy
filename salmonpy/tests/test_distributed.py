import importlib.util
import unittest

class DistributedTest(unittest.TestCase):
    def test_plan_validation(self):
        self.assertIsNotNone(importlib.util.find_spec('salmonpy.distributed'), 'MPI group interface is missing')
        from salmonpy.distributed import SolverGroup, ParallelPlan
        p=ParallelPlan((SolverGroup('field',(0,),role='field'),SolverGroup('material',(1,2),point_ids=(7,9))))
        p.validate(3)
        self.assertEqual(p.point_ids,(7,9))
        with self.assertRaises(ValueError): p.validate(4)
        with self.assertRaises(ValueError):
            ParallelPlan((SolverGroup('field',(0,),role='field'),SolverGroup('bad',(0,1),point_ids=(1,)))).validate(2)
        with self.assertRaises(ValueError):
            ParallelPlan((SolverGroup('field',(0,),role='field'),SolverGroup('a',(1,),point_ids=(3,)),SolverGroup('b',(2,),point_ids=(3,)))).validate(3)
        with self.assertRaises(ValueError): SolverGroup('bad',(True,))


    def test_ld_independent_a_response(self):
        self.assertIsNotNone(importlib.util.find_spec('salmonpy.material_response'))
        import salmonpy.material_response as m
        self.assertTrue(hasattr(m,'LDMaterialProvider'),'LD provider is missing')
        import numpy as np
        from salmonpy.ld import LorentzDrude
        model=LorentzDrude(plasma_frequency=1.,strength=[1.],resonance=[0.],damping=[.1])
        provider=m.LDMaterialProvider(model)
        initial=provider.prepare(None);backend=m.LDResponseBackend()
        one=backend.create_state(initial,1,.01,None);two=backend.create_state(initial,2,.01,None)
        reference=model.new_state(dt=.01)
        for old,new in [(np.zeros(3),np.array([.01,0.,0.])),(np.array([.01,0.,0.]),np.array([.03,0.,0.]))]:
            np.testing.assert_array_equal(one.advance(old,new),reference.step(-(new-old)/.01)[1])
        np.testing.assert_array_equal(two.advance(np.zeros(3),np.zeros(3)),np.zeros(3))
        one.close();two.close()
        # Preserve the existing duck-typed entry for user models without config.
        from types import SimpleNamespace
        custom=backend.create_state(SimpleNamespace(new_state=model.new_state),3,.01,None)
        np.testing.assert_array_equal(custom.advance(np.zeros(3),np.zeros(3)),np.zeros(3))
        custom.close()


    def test_ld_group_matches_independent_endpoints(self):
        from contextlib import ExitStack
        from types import SimpleNamespace
        import numpy as np
        from salmonpy.ld import LorentzDrude
        from salmonpy.material_response import LDResponseBackend, _ld_point_batch

        points = (17, 4, 23)
        for mode in ('checked', 'performance'):
            with self.subTest(mode=mode), ExitStack() as stack:
                backend = LDResponseBackend(execution_mode=mode)
                bindings = dict.fromkeys(points, SimpleNamespace(backend=backend))
                states, refs = {}, {}
                for point in points:
                    model = LorentzDrude(plasma_frequency=1., strength=[.4, .6],
                                         resonance=[0., .1], damping=[.1, .2])
                    for table in (states, refs):  # Interleave unrelated native handles.
                        table[point] = backend.create_state(model, point, .01, None)
                        stack.callback(table[point].close)
                api, ids, checked = _ld_point_batch(points, bindings, states)
                old = np.zeros((3, 3))
                result = np.empty_like(old)
                for step in range(4):
                    new = np.sin(np.arange(9).reshape(3, 3) + step)
                    api.advance_points(ids, -(new-old)/.01, result, checked)
                    expected = np.stack([refs[p].advance(old[i], new[i]) for i, p in enumerate(points)])
                    self.assertEqual(result.tobytes(), expected.tobytes())
                    old = new
                before = states[17]._ld_handle.export()
                states[4].close()
                from salmonpy.errors import RuntimeFailure
                with self.assertRaisesRegex(RuntimeFailure, 'row 2'):
                    api.advance_points(ids, old, result, checked)
                for a, b in zip(before, states[17]._ld_handle.export()):
                    self.assertEqual(a.tobytes(), b.tobytes())

    def test_tddft_backend_rejects_other_initial_types(self):
        from salmonpy.material_response import TDDFTResponseBackend
        with self.assertRaises(TypeError):
            TDDFTResponseBackend().create_state(object(),1,.02,None)
