import copy
import unittest
from types import SimpleNamespace
import numpy as np
from salmonpy.geometry import Grid, Geometry, Shape
from salmonpy.fields import AcosPulse
from salmonpy.fdtd import PlaneWave
from salmonpy.ld import LorentzDrude
from salmonpy.material_response import MaterialBinding
from salmonpy.layers import assemble_native_layers


if __package__:
    from .test_direct_response import Domain
else:
    from test_direct_response import Domain


def layout():
    return {'schema': 'salmonpy.native-layers/1', 'length_unit': 'bohr', 'axis': 0,
            'origin_cell': [19,20,20], 'layers': [
                {'id':'s','material_id':'sbe','thickness':2.,'transverse_cells':[1,1]},
                {'id':'t','material_id':'td','thickness':2.,'transverse_cells':[1,1]},
                {'id':'gap','material_id':None,'thickness':4.,'transverse_cells':[1,1]},
                {'id':'a','material_id':'drude','thickness':2.,'transverse_cells':[3,3]},
                {'id':'b','material_id':'lorentz','thickness':2.,'transverse_cells':[3,3]}]}


class LayerAssemblyTests(unittest.TestCase):
    def materials(self):
        provider=SimpleNamespace(identity='fixture',prepare=lambda c:self.fail('must not prepare'))
        backend=SimpleNamespace(identity='fixture',execution='leader_only',reduction='leader')
        return {'sbe':MaterialBinding('sbe',provider,backend),'td':MaterialBinding('td',provider,backend),
                'drude':LorentzDrude(plasma_frequency=20.,strength=[1.],resonance=[0.],damping=[2.]),
                'lorentz':LorentzDrude(plasma_frequency=15.,strength=[.7,.3],resonance=[25.,35.],damping=[2.,3.])}

    def assemble(self, data=None, **kwargs):
        options=dict(field_grid=(1,2,1),ranks_per_point={'sbe':1,'td':1},rank_budget=4)
        options.update(kwargs)
        return assemble_native_layers(layout() if data is None else data,self.materials(),
            grid=Grid((40,40,40),(2.,2.,2.)),dt=.003,steps=128,
            source=PlaneWave(AcosPulse(.001,20.,.15),0,-16.),**options)

    def test_matches_manual_geometry_and_plan(self):
        a=self.assemble();a.parallel_plan.validate(4)
        self.assertEqual(dict(a.points),{1:(19,20,20),2:(20,20,20)})
        expected=Geometry(a.calculation.geometry.grid,(Shape('box',(2.,4.,4.),(7.,1.,1.),material=1),
                                                     Shape('box',(2.,4.,4.),(9.,1.,1.),material=2)))
        np.testing.assert_array_equal(a.calculation.geometry.material_ids(),expected.material_ids())
        self.assertEqual(a.record()['required_ranks'],4)
        with self.assertRaises(TypeError):a.points[1]=(0,0,0)

    def test_rounding_and_identity_are_explicit(self):
        d=layout();d['layers'][0]['thickness']=2.1
        a=self.assemble(d,rank_budget=5)
        self.assertEqual(a.record()['layers'][0]['actual_thickness'],4.)
        self.assertEqual(a.record()['required_ranks'],5)
        self.assertIs(a.bindings[1],a.bindings[2])
        self.assertNotEqual(a.record()['points'][0]['point_id'],a.record()['points'][1]['point_id'])
        d['layers'][0]['id']='changed'
        self.assertEqual(a.record()['layers'][0]['id'],'s')

    def test_budget_never_silently_subsamples(self):
        d=layout();d['layers'][0]['transverse_cells']=[3,3]
        with self.assertWarnsRegex(RuntimeWarning,'required.*12|12.*budget'):
            assembly=self.assemble(d)
        self.assertEqual(assembly.record()['required_ranks'],12)
        assembly.parallel_plan.validate(12)
        with self.assertRaises(ValueError):assembly.parallel_plan.validate(4)

    def test_forbidden_overlap_and_bad_inputs(self):
        from unittest.mock import patch

        original = layout()
        invalid = []
        for key, value in (
            ('schema', 'salmonpy.native-layers/0'),
            ('length_unit', 'angstrom'),
            ('axis', True),
            ('axis', 1),
            ('unknown', 1),
            ('origin_cell', [40, 20, 20]),
        ):
            data = copy.deepcopy(original)
            data[key] = value
            invalid.append(data)
        for value in (0, -1, float('nan'), float('inf'), True):
            data = copy.deepcopy(original)
            data['layers'][0]['thickness'] = value
            invalid.append(data)
        for value in ([0, 1], [True, 1], [1], [100, 1]):
            data = copy.deepcopy(original)
            data['layers'][0]['transverse_cells'] = value
            invalid.append(data)
        data = copy.deepcopy(original)
        data['layers'][1]['id'] = 's'
        invalid.append(data)
        data = copy.deepcopy(original)
        data['layers'].pop(2)
        invalid.append(data)
        with patch('subprocess.Popen', side_effect=AssertionError('planning must not launch')):
            for data in invalid:
                with self.subTest(data=data):
                    before = copy.deepcopy(data)
                    with self.assertRaises(ValueError):
                        self.assemble(data)
                    self.assertEqual(repr(data), repr(before))
            repaired = self.assemble(copy.deepcopy(original))
            self.assertEqual(dict(repaired.points), {1: (19, 20, 20), 2: (20, 20, 20)})
            self.assertEqual(layout(), original)
            record = repaired.record()
            record['layers'][0]['material_id'] = 'modified'
            self.assertEqual(repaired.record()['layers'][0]['material_id'], 'sbe')

    def test_material_and_rank_contracts(self):
        d=layout();d['layers'][0]['material_id']='missing'
        with self.assertRaises(ValueError):self.assemble(d)
        with self.assertRaises(ValueError):self.assemble(ranks_per_point={'sbe':2,'td':1},rank_budget=5)
        with self.assertRaises(ValueError):self.assemble(ranks_per_point={'sbe':1,'td':1,'drude':1})

    def test_declared_collective_group_sizes_are_checked_before_execution(self):
        from unittest.mock import patch
        materials=self.materials()
        backend=SimpleNamespace(identity='custom-k-only', execution='collective', reduction='leader',
                                supported_group_sizes=(1,2))
        materials['td']=MaterialBinding('td',materials['td'].provider,backend)
        with patch.object(self,'materials',return_value=materials):
            with self.assertRaisesRegex(ValueError,'td.*supported_group_sizes'):
                self.assemble(ranks_per_point={'sbe':1,'td':3},rank_budget=6)
            valid=self.assemble(ranks_per_point={'sbe':1,'td':2},rank_budget=5)
            self.assertEqual(valid.record()['required_ranks'],5)
            for invalid in ((),(True,),(0,),(1,1),'1,2'):
                backend.supported_group_sizes=invalid
                with self.assertRaisesRegex(ValueError,'supported_group_sizes'):
                    self.assemble()

    def test_deferred_point_records(self):
        from unittest.mock import patch
        from salmonpy.layers import NativeLayerAssembly
        data = layout()
        data['layers'].insert(2, {'id':'second-s','material_id':'sbe','thickness':2.,
                                  'transverse_cells':[1,1]})
        assembly = self.assemble(data, points_per_group={'sbe':2})
        self.assertEqual(tuple(assembly.bindings), (1, 2, 3))
        self.assertIs(assembly.bindings[1], assembly.bindings[3])
        with self.assertRaises(TypeError):
            assembly.bindings[1] = None
        for key in (0, 4, '1'):
            with self.assertRaises(KeyError):
                assembly.bindings[key]
        assembly.bindings[1].provider.identity = 'changed'
        with patch.object(NativeLayerAssembly, 'point_labels', side_effect=AssertionError):
            self.assertEqual(assembly.required_ranks, 4)
            self.assertNotIn('points', assembly.record(include_points=False))
        rows = assembly.record()['points']
        self.assertEqual([p['ranks'] for p in rows], [[2], [3], [2]])
        self.assertEqual([p['point_id'] for p in rows], ['s/0,0,0', 't/0,0,0', 'second-s/0,0,0'])
        self.assertEqual(rows[0], dict(transport_id=1, point_id='s/0,0,0', layer_id='s',
                                       material_id='sbe', cell=[19,20,20], ranks=[2],
                                       provider_identity='fixture', backend_identity='fixture'))
        rows[0]['ranks'].clear()
        rows[0]['cell'].clear()
        self.assertEqual(rows[2]['ranks'], [2])
        self.assertEqual(assembly.record()['points'][0]['ranks'], [2])
        self.assertEqual(assembly.record()['points'][0]['cell'], [19,20,20])

    def test_layer_cells_and_observation_limit(self):
        from itertools import product
        from salmonpy.coupled import _field_indices
        from salmonpy.layers import _LayerCells
        data = layout()
        for layer in data['layers'][:2]:
            layer['transverse_cells'] = [10, 10]
        assembly = self.assemble(data, rank_budget=202)
        cells = tuple(product(range(19, 21), range(15, 25), range(15, 25)))
        self.assertIsInstance(assembly.points, _LayerCells)
        self.assertEqual(dict(assembly.points), dict(enumerate(cells, 1)))
        for invalid in (0, 201, '1'):
            with self.assertRaises(KeyError):
                assembly.points[invalid]
        axes = assembly.calculation.geometry.grid.coordinates
        self.assertEqual(assembly.calculation.observations, tuple(
            tuple(float(axis[i]) for axis, i in zip(axes, cell)) for cell in cells))
        np.testing.assert_array_equal(_field_indices(assembly.points, tuple(range(1, 201))), cells)
        data['layers'].insert(2, dict(data['layers'][0], id='extra', transverse_cells=[1, 1]))
        self.assertNotIn('&observation_storage', assembly.calculation.input_text())
        automatic = self.assemble(data, rank_budget=203)
        text = automatic.calculation.input_text()
        self.assertIn('probe_rows = 201', text)
        self.assertIn('obs_num_em = 201', text)
        self.assertLess(text.index('obs_storage_rows = 201'), text.index('obs_num_em = 201'))
        self.assertLess(text.index('&observation_storage'), text.index('&maxwell'))
        self.assertEqual(text.count('obs_loc_em('), 201)
        reverse = self.assemble(data, rank_budget=203, observation_ids=range(201, 0, -1))
        self.assertEqual(reverse.calculation.observations, automatic.calculation.observations[::-1])
        disabled = self.assemble(data, rank_budget=203, observation_ids=())
        self.assertEqual(disabled.record()['observation_ids'], [])
        self.assertIn('obs_num_em = 0', disabled.calculation.input_text())
        self.assertNotIn('obs_loc_em(', disabled.calculation.input_text())
        chosen = [201, 1, 104]
        limited = self.assemble(data, rank_budget=203, observation_ids=chosen)
        self.assertEqual(limited.parallel_plan, automatic.parallel_plan)
        self.assertEqual(limited.record()['observation_ids'], chosen)
        self.assertEqual(limited.calculation.observations, tuple(
            tuple(float(axis[i]) for axis, i in zip(axes, limited.points[p])) for p in chosen))
        self.assertEqual(limited.calculation.input_text().count('obs_loc_em('), 3)
        self.assertEqual(limited.parallel_plan.point_ids, tuple(range(1,202)))
        self.assertEqual(len(limited.bindings), 201)
        self.assertEqual(len(limited.record()['points']), 201)
        np.testing.assert_array_equal(_field_indices(limited.points, limited.parallel_plan.point_ids),
                                      cells + ((21,20,20),))

    def test_lazy_observation_export(self):
        from dataclasses import asdict, replace
        import pickle
        from unittest.mock import patch
        from salmonpy.fdtd import _GridObservations
        with patch.object(_GridObservations, '__getitem__', side_effect=AssertionError):
            assembly = self.assemble(observation_ids=range(2, 0, -1))
        calc = assembly.calculation
        rows = calc.observations
        self.assertIsInstance(rows, _GridObservations)
        self.assertIs(rows.cells, assembly.points)
        self.assertIsInstance(rows.selection, range)
        self.assertEqual(assembly.record()['observation_ids'], [2, 1])
        self.assertEqual(rows[-1], rows[1])
        with self.assertRaises(IndexError):
            _ = rows[2]
        with self.assertRaises(AttributeError):
            rows.selection = ()
        self.assertEqual(pickle.loads(pickle.dumps(rows)), rows)
        self.assertIsInstance(asdict(calc)['observations'], tuple)
        self.assertEqual(asdict(calc)['observations'], tuple(rows))
        eager = replace(calc, observations=tuple(rows))
        self.assertEqual(calc.input_text(), eager.input_text())
        self.assertEqual(calc, eager)
        for invalid in (range(0, 2), range(3, 0, -1)):
            with self.assertRaisesRegex(ValueError, 'observation_ids'):
                self.assemble(observation_ids=invalid)

    def test_shared_observation_values(self):
        from salmonpy.fdtd import _observation_rows, _vector
        rows = tuple(_observation_rows([(1., -0., 3.), (1., 0., 4.)]))
        self.assertIs(rows[0][0], rows[1][0])
        self.assertEqual([_vector(row) for row in rows], ['1, -0, 3', '1, 0, 4'])

    def test_streamed_field_namelist(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from salmonpy.fdtd import FDTDMPI
        from salmonpy.coupled import _write_field_input
        from salmonpy.runtime import _hash
        data = layout()
        for layer in data['layers'][:2]:
            layer['transverse_cells'] = [11, 10]
        parallel = FDTDMPI((1,2,1))
        with TemporaryDirectory() as directory:
            path = Path(directory)/'inputfile'
            for selected in (None, (), (220, 3, 1)):
                with patch('salmonpy.fdtd._namelist_chunks', side_effect=AssertionError):
                    calc = self.assemble(data, rank_budget=222, observation_ids=selected).calculation
                    parts = parallel._namelist_parts(calc)
                expected = calc.input_text()+'\n&parallel\n nproc_k = 1\n nproc_ob = 1\n nproc_rgrid = 1, 2, 1\n/\n'
                digest = _write_field_input(path, parts)
                self.assertEqual(path.read_bytes(),expected.encode())
                self.assertEqual(parallel.input_text(calc),expected)
                self.assertEqual(_hash(path),digest)
                with path.open('ab') as stream:
                    stream.write(b'x')
                self.assertNotEqual(_hash(path),digest)

    def test_probe_selection_preserves_transport(self):
        from salmonpy import _direct_response as direct
        data = layout()
        for layer in data['layers'][:2]:
            layer['transverse_cells'] = [11, 10]
        for selected in ((), (220, 111, 1)):
            assembly = self.assemble(data, points_per_group={'sbe':110, 'td':110},
                                     observation_ids=selected)
            seen = []
            for group in assembly.parallel_plan.groups[1:]:
                ids = group.point_ids
                routes = direct._material_routes(group, [(p % 2,) for p in ids])
                values = np.zeros((len(ids), 3))
                def recv(buf, source, tag):
                    self.assertEqual(tag, 27103)
                    buf[:] = np.array([p for p in ids if p % 2 == source])[:, None]
                def send(buf, dest, tag):
                    self.assertEqual(tag, 27104)
                    expected = [p for p in ids if p % 2 == dest]
                    np.testing.assert_array_equal(buf, np.repeat(np.array(expected)[:, None], 3, axis=1))
                    seen.extend(expected)
                endpoint = SimpleNamespace(Recv=recv, Send=send)
                direct._payload(endpoint, routes.drives, values, False, 27103)
                direct._payload(endpoint, routes.currents, values, True, 27104)
            self.assertEqual(sorted(seen), list(range(1, 221)))
        for invalid in ((0,), (3,), (True,), (1, 1), ('1',), (1.5,)):
            with self.assertRaisesRegex(ValueError, 'observation_ids'):
                self.assemble(observation_ids=invalid)

    def test_large_layer_cells(self):
        from itertools import chain, product
        from salmonpy.layers import _LayerCells
        cells = _LayerCells((38976, 77952), ((10, 20, 30), (60, 21, 50)),
                            ((29*64, 64), (21*64, 64)))
        expected = chain(product(range(10,31), range(20,49), range(30,94)),
                         product(range(60,89), range(21,42), range(50,114)))
        for actual, reference in zip(cells.values(), expected, strict=True):
            self.assertEqual(actual, reference)

    def test_box_checks_match_first_cell_error(self):
        from itertools import product
        from salmonpy.layers import _check_electronic_box
        from salmonpy.errors import InputError

        def slab(axis, start, stop, y, kind):
            lo, hi = [y, 12], [y + 3, 15]
            lo.insert(axis, start)
            hi.insert(axis, stop)
            return lo, hi, None, kind, 'test', 1

        def reference(boxes, axis, source):
            lo, hi = boxes[1][:2]
            for cell in product(*(range(a,b) for a,b in zip(lo,hi))):
                if any(v < 10 or v >= 30 for v in cell):
                    return 'electronic layer must stay ten cells from boundaries: test'
                if abs(cell[axis] - source) <= 2:
                    return 'electronic layer intersects source support: test'
                for lower, upper, _, kind, _, _ in boxes:
                    if kind == 'ld' and all(a-1 <= v < b+1 for v,a,b in zip(cell,lower,upper)):
                        return 'electronic point requires an LD-free constitutive neighborhood: test'

        cases = product(range(3), (9,10,27,28), (9,10,12,27,28),
                        (-3,-2,2,4,5), (None,0,2), (3,4))
        for axis, start, y, delta, side, gap in cases:
            boxes = [slab(axis,start-1,start,y+gap,'ld' if side==0 else 'vacuum'),
                     slab(axis,start,start+3,y,'electronic'),
                     slab(axis,start+3,start+4,y+gap,'ld' if side==2 else 'vacuum'),
                     slab(axis,start+4,start+5,y,'ld')]
            expected = reference(boxes, axis, start+delta)
            actual = None
            try:
                _check_electronic_box(boxes, 1, (40,)*3, axis, start+delta)
            except InputError as exc:
                actual = str(exc)
            self.assertEqual(actual, expected, (axis,start,y,delta,side,gap))

    def test_large_regular_layer_checks(self):
        from unittest.mock import patch
        from salmonpy import layers
        data = layout()
        data['origin_cell'] = [24, 32, 48]
        data['layers'] = data['layers'][:2]
        for layer, width, height in zip(data['layers'], (21, 29), (29, 21)):
            layer.update(thickness=2.*width, transverse_cells=[height,64])
        with patch.object(layers, '_check_electronic_box', wraps=layers._check_electronic_box) as check, \
             patch.object(layers._LayerCells, '__getitem__', side_effect=AssertionError):
            assembly = assemble_native_layers(data, self.materials(),
                grid=Grid((96,64,96),(2.,2.,2.)), dt=.003, steps=128,
                source=PlaneWave(AcosPulse(.001,20.,.15),0,-64.), field_grid=(1,2,1),
                ranks_per_point={'sbe':1,'td':1}, points_per_group={'sbe':8,'td':8},
                rank_budget=9746)
        self.assertEqual(check.call_count, 2)
        self.assertEqual(assembly.points.ends, (38976,77952))
        self.assertEqual(assembly.required_ranks, 9746)

    def test_layer_presence_agreed_before_fixed_grid_grouping(self):
        from concurrent.futures import ThreadPoolExecutor
        from salmonpy.examples.mpi_mixed_native import _check_grid_controls
        for root in (False, True):
            world = Domain(3)
            def worker(rank):
                return _check_grid_controls(world.endpoint(rank), None, (40,)*3, (1,2,1),
                                            None, layered=root if rank < 2 else not root)
            with ThreadPoolExecutor(3) as pool:
                results = [pool.submit(worker, rank) for rank in range(3)]
                self.assertIsNone(results[0].result())
                self.assertIsNone(results[1].result())
                with self.assertRaisesRegex(ValueError, 'grid controls differ'):
                    results[2].result()
            self.assertEqual(world.trace, ['collective']*3)

    def test_irregular_layer_pairs(self):
        from concurrent.futures import ThreadPoolExecutor
        from salmonpy.examples.mpi_mixed_native import _select_layout
        from salmonpy.distributed import ParallelPlan, _plan_blocks, _matches_regular
        from salmonpy.material_response import _regular_gid
        from salmonpy import _direct_response as direct

        data = layout()
        data['layers'] = data['layers'][:1]
        data['layers'][0]['transverse_cells'] = [2, 3]
        grid = (1, 2, 2)
        base = self.assemble(data, field_grid=grid, rank_budget=7,
                             ranks_per_point={'sbe':1}, points_per_group={'sbe':2})
        for alternatives in (None, [(1,1,4)]):
            world = Domain(7)
            def worker(rank):
                return _select_layout(world.endpoint(rank), base.parallel_plan,
                    base.points, (40,)*3, grid, alternatives, base)
            with ThreadPoolExecutor(7) as pool:
                results = list(pool.map(worker, range(7)))
            self.assertEqual(world.trace, ['collective']*7)
            selected, report, chosen = results[0]
            self.assertEqual(selected, grid)
            self.assertTrue(chosen.material_grouping.startswith('owner-pairs-v1-'))
            plan = chosen.parallel_plan
            plan.validate(7)
            self.assertEqual(len(plan._entries.pair_mask), 1)
            self.assertEqual([g.point_ids for g in plan.groups[1:]], [(1,4), (2,3), (5,6)])
            self.assertEqual(plan.groups[-1], base.parallel_plan.groups[-1])
            self.assertEqual(list(chosen.point_labels()), list(base.point_labels()))
            [(final, desc)] = _plan_blocks(plan)
            self.assertTrue(final)
            self.assertTrue(_matches_regular(ParallelPlan(plan.groups), desc, 4, {}))
            self.assertFalse(_matches_regular(base.parallel_plan, desc, 4, {}))
            for rank, (_, _, local) in enumerate(results):
                self.assertEqual(local.material_grouping, chosen.material_grouping)
                self.assertTrue(_matches_regular(local.parallel_plan, desc, rank, {}))
            for point in base.points:
                gid = _regular_gid(plan._entries, point-1)
                self.assertIn(point, plan.groups[gid].point_ids)
            metrics = direct.compare_field_grids(plan, base.points, (40,)*3, [grid])['candidates'][0]
            self.assertEqual((metrics['aj_messages'], metrics['peak_messages']), (12, 4))
            if report:
                self.assertTrue(report['paired'])
                self.assertEqual([(r['aj_messages'], r['peak_messages']) for r in report['candidates'][:3]],
                                 [(13, 5), (16, 6), (12, 4)])
        for invalid in (bytes([0]), bytes([0x16]), bytes([0x86]), b''):
            with self.assertRaises(ValueError):
                base.parallel_plan._paired(invalid).validate(7)

    def test_joint_layer_grid_selection(self):
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch
        from salmonpy.examples.mpi_mixed_native import _select_layout
        from salmonpy.layers import _LayerCells
        from salmonpy import _direct_response as direct

        def select(assembly, alternatives):
            world = Domain(assembly.required_ranks)
            reads = []
            get = _LayerCells.__getitem__
            def read(cells, key):
                reads.append(key)
                return get(cells, key)
            def worker(rank):
                return _select_layout(world.endpoint(rank), assembly.parallel_plan,
                    assembly.points if rank == 0 else None, (40,)*3,
                    assembly.field_grid, alternatives, assembly)
            with patch.object(_LayerCells, '__getitem__', read), ThreadPoolExecutor(world.size) as pool:
                results = list(pool.map(worker, range(world.size)))
            grid, report, chosen = results[0]
            self.assertEqual(world.trace, ['collective']*world.size)
            self.assertEqual(len(reads), len(assembly.points)*sum(
                'rejected' not in r and not r.get('group_by_stripe') and not r.get('paired') for r in report['candidates']))
            for actual, remote, other in results[1:]:
                self.assertIsNone(remote)
                self.assertEqual((actual, other.field_grid), (grid, grid))
                self.assertEqual(other.parallel_plan.groups, chosen.parallel_plan.groups)
            return report, chosen

        data = layout()
        data['layers'] = data['layers'][:1]
        data['layers'][0]['transverse_cells'] = [2, 4]
        base = self.assemble(data, field_grid=(1,4,1), rank_budget=8,
                             ranks_per_point={'sbe':1}, points_per_group={'sbe':2})
        for alternatives in ('auto', [(1,1,4), (1,1,1)]):
            report, chosen = select(base, alternatives)
            self.assertEqual(report['sequential']['grid'], (1,4,1))
            self.assertEqual(chosen.field_grid, (1,1,4))
            self.assertEqual(chosen.material_grouping, 'stripe-v1')
            self.assertEqual(chosen.record()['field_grid'], [1,1,4])
            self.assertEqual(list(chosen.point_labels()), list(base.point_labels()))
            reference = direct.compare_field_grids(chosen.parallel_plan, chosen.points,
                        (40,)*3, [chosen.field_grid])['candidates'][0]
            best = next(r for r in report['candidates'] if r['grid'] == chosen.field_grid
                        and r['group_by_stripe'])
            for key in direct._GRID_LIMITS:
                self.assertLessEqual(best[key], report['sequential'][key])
                if key != 'widened_groups':
                    self.assertEqual(best[key], reference[key])
            self.assertEqual((best['aj_messages'], best['peak_messages']), (9, 6))
            self.assertEqual((report['sequential']['aj_messages'],
                              report['sequential']['peak_messages']), (10, 8))

        mixed = layout()
        for layer in mixed['layers'][:2]:
            layer['transverse_cells'] = [2, 4]
        for fixed in (self.assemble(mixed, field_grid=(1,4,1), rank_budget=12,
                                    points_per_group={'sbe':2, 'td':2}),
                      self.assemble(model_groups={'film':['sbe','td']}, rank_budget=3)):
            report, chosen = select(fixed, 'auto')
            self.assertIs(chosen.parallel_plan, fixed.parallel_plan)
            self.assertNotIn('group_by_stripe', report)

    def test_layer_group_selection(self):
        from concurrent.futures import ThreadPoolExecutor
        from dataclasses import replace
        from unittest.mock import patch
        from salmonpy import _direct_response as direct
        from salmonpy.distributed import ParallelPlan
        from salmonpy.layers import _LayerCells

        data = layout()
        data['layers'] = data['layers'][:1]
        data['layers'][0]['transverse_cells'] = [4, 4]
        base = self.assemble(data, field_grid=(4,1,1), rank_budget=8,
                             ranks_per_point={'sbe':1}, points_per_group={'sbe':4})
        # The grid selected after assembly determines ownership.
        selected = replace(base, field_grid=(1,1,4))
        mixed = layout()
        for layer in mixed['layers'][:2]:
            layer['transverse_cells'] = [4, 4]
        heterogeneous = self.assemble(mixed, field_grid=(1,1,4), rank_budget=12,
                                      points_per_group={'sbe':4, 'td':4})
        explicit = self.assemble(model_groups={'film':['sbe','td']}, rank_budget=3)
        manual = replace(selected, parallel_plan=ParallelPlan(selected.parallel_plan.groups))

        def choose(assembly, scans):
            domain = Domain(assembly.required_ranks)
            reads = []
            get = _LayerCells.__getitem__
            def read(cells, key):
                reads.append(key)
                return get(cells, key)
            def worker(rank):
                return assembly.select_material_groups(domain.endpoint(rank))
            with patch.object(_LayerCells, '__getitem__', read), ThreadPoolExecutor(domain.size) as pool:
                results = list(pool.map(worker, range(domain.size)))
            self.assertCountEqual(reads, list(assembly.points) if scans else [])
            self.assertEqual(domain.trace, ['collective']*domain.size)
            for result in results:
                self.assertEqual(result.parallel_plan.groups, results[0].parallel_plan.groups)
            return results[0]

        for fixed in (heterogeneous, explicit, manual):
            self.assertIs(choose(fixed, False), fixed)
        self.assertIs(choose(base, True), base)
        chosen = choose(selected, True)
        self.assertEqual(chosen.record()['material_grouping'], 'stripe-v1')
        self.assertEqual(list(chosen.point_labels()), list(base.point_labels()))
        self.assertIs(chosen.bindings, base.bindings)
        self.assertIs(chosen.calculation, base.calculation)
        self.assertEqual([p['ranks'] for p in chosen.record()['points']], [[4+i%4] for i in range(16)])
        self.assertEqual([g.ranks for g in chosen.parallel_plan.groups],
                         [g.ranks for g in base.parallel_plan.groups])
        reports = [direct.compare_field_grids(a.parallel_plan, a.points, (40,)*3,
                   [a.field_grid])['candidates'][0] for a in (selected, chosen)]
        self.assertEqual([r['aj_messages'] for r in reports], [16, 9])
        self.assertEqual(reports[0]['aj_bytes'], reports[1]['aj_bytes'])

        # Exercise the same payload packing as the material leaders, including
        # shared faces and the conversion from one-based IDs to field rows.
        owners = direct._yee_tiles((40,)*3, chosen.field_grid, 4)
        data = np.arange(48, dtype=float).reshape(16, 3)
        data[::2, 1] = -0.
        for assembly, count in zip((selected, chosen), (16, 9)):
            sent = []
            calls = []
            for group in assembly.parallel_plan.groups[1:]:
                ids = group.point_ids
                peers = [owners(assembly.points[p]) for p in ids]
                routes = direct._material_routes(group, peers)
                local = np.empty((4, 3))
                def recv(buf, source, tag):
                    calls.append(tag)
                    buf[:] = data[[p-1 for p, ranks in zip(ids, peers) if source == ranks[0]]]
                def send(buf, dest, tag):
                    calls.append(tag)
                    rows = [p-1 for p, ranks in zip(ids, peers) if dest in ranks]
                    self.assertEqual(buf.tobytes(), data[rows].tobytes())
                    sent.extend((dest, row) for row in rows)
                endpoint = SimpleNamespace(Recv=recv, Send=send)
                direct._payload(endpoint, routes.drives, local, False, 27103)
                direct._payload(endpoint, routes.currents, local, True, 27104)
            self.assertEqual(len(calls), count)
            self.assertCountEqual(sent, [(rank, p-1) for p in assembly.points
                                         for rank in owners(assembly.points[p])])

    def test_regular_layer_plan(self):
        from unittest.mock import patch
        data = layout()
        for layer in data['layers'][:2]:
            layer['transverse_cells'] = [2, 2]
        with patch('salmonpy.distributed._compact_groups', side_effect=AssertionError):
            assembly = self.assemble(data, points_per_group={'sbe': 2, 'td': 2}, rank_budget=6)
        groups = assembly.parallel_plan.groups
        self.assertEqual([g.name for g in groups], ['field', 'point-1', 'point-3', 'point-5', 'point-7'])
        self.assertEqual([g.point_ids for g in groups[1:]], [(1, 2), (3, 4), (5, 6), (7, 8)])
        self.assertEqual([p['ranks'] for p in assembly.record()['points']],
                         [[2], [2], [3], [3], [4], [4], [5], [5]])

    def test_explicit_grouping_keeps_every_point_and_id(self):
        d=layout();d['layers'][0]['thickness']=4.
        grouped=self.assemble(d,points_per_group={'sbe':2})
        self.assertEqual(grouped.record()['required_ranks'],4)
        groups=[g for g in grouped.parallel_plan.groups if g.role=='material']
        self.assertEqual(groups[0].point_ids,(1,2))
        self.assertEqual(groups[0].ranks,(2,))
        plain=self.assemble(d,rank_budget=5)
        self.assertEqual(dict(grouped.points),dict(plain.points))
        self.assertEqual([p['point_id'] for p in grouped.record()['points']],
                         [p['point_id'] for p in plain.record()['points']])

    def test_groups_can_span_separated_layers_without_reordering_ids(self):
        d=layout()
        d['layers'].insert(2,{'id':'second-s','material_id':'sbe','thickness':2.,'transverse_cells':[1,1]})
        a=self.assemble(d,points_per_group={'sbe':2})
        groups=[g for g in a.parallel_plan.groups if g.role=='material']
        self.assertEqual(groups[0].point_ids,(1,3))
        self.assertEqual(a.parallel_plan.point_ids,(1,2,3))
        self.assertEqual(a.record()['required_ranks'],4)

    def test_custom_native_subclass_can_supply_its_own_group_factory(self):
        from salmonpy.fast_hse_mpi import NativeFastHSEBackend
        class CustomBackend(NativeFastHSEBackend):
            def open_group(self,initial,dt,context):raise AssertionError('planner must not execute')
        custom=object.__new__(CustomBackend)
        custom.identity='custom';custom.shared_model=False
        materials=self.materials()
        old=materials['sbe'];materials['sbe']=MaterialBinding('sbe',old.provider,custom)
        d=layout();d['layers'][0]['thickness']=4.
        from unittest.mock import patch
        with patch.object(self,'materials',return_value=materials):
            assembly=self.assemble(d,points_per_group={'sbe':2})
        self.assertEqual(assembly.parallel_plan.groups[1].point_ids,(1,2))

    def test_standard_shared_factory_is_explicit_and_preserves_placement(self):
        from salmonpy.embedded_tddft import NativeTDDFTBackend
        from unittest.mock import patch
        backend=object.__new__(NativeTDDFTBackend)
        backend.identity='standard';backend.shared_model=False;backend.decomposition=(1,2,1,1,1)
        materials=self.materials();old=materials['td'];materials['td']=MaterialBinding('td',old.provider,backend)
        d=layout();d['layers'][1]['thickness']=4.
        with patch.object(self,'materials',return_value=materials):
            with self.assertRaisesRegex(ValueError,'shared_model=True'):
                self.assemble(d,points_per_group={'td':2},ranks_per_point={'sbe':1,'td':2},rank_budget=5)
            backend.shared_model=True
            grouped=self.assemble(d,points_per_group={'td':2},ranks_per_point={'sbe':1,'td':2},rank_budget=5)
            separate=self.assemble(d,ranks_per_point={'sbe':1,'td':2},rank_budget=7)
        self.assertEqual(grouped.record()['required_ranks'],5)
        self.assertEqual(dict(grouped.points),dict(separate.points))
        self.assertEqual(grouped.parallel_plan.groups[-1].point_ids,(2,3))

class HeterogeneousLayerGroupsTests(unittest.TestCase):
    materials=LayerAssemblyTests.materials
    assemble=LayerAssemblyTests.assemble
    def test_explicit_material_group_preserves_ids_and_saves_ranks(self):
        assembly=self.assemble(model_groups={'film':['sbe','td']},rank_budget=3)
        assembly.parallel_plan.validate(3)
        group=assembly.parallel_plan.groups[1]
        self.assertEqual(group.point_ids,(1,2))
        self.assertEqual(group.ranks,(2,))
        self.assertEqual([p['material_id'] for p in assembly.record()['points']],['sbe','td'])
        self.assertEqual(assembly.record()['model_groups'],{'film':['sbe','td']})

    def test_bad_membership_or_rank_mismatch_rejects(self):
        for groups in ({'a':['sbe','missing']},{'a':['sbe','sbe']},{'a':['sbe'],'b':['sbe']}):
            with self.assertRaises(ValueError):self.assemble(model_groups=groups)

    def test_group_rank_count_must_match(self):
        from unittest.mock import patch
        materials=self.materials()
        old=materials['td']
        materials['td']=MaterialBinding('td',old.provider,SimpleNamespace(
            identity='collective',execution='collective',reduction='leader'))
        with patch.object(self,'materials',return_value=materials):
            with self.assertRaisesRegex(ValueError,'equal rank'):
                self.assemble(model_groups={'film':['sbe','td']},ranks_per_point={'sbe':1,'td':2})

    def test_grouping_not_mixed_with_point_capacity(self):
        with self.assertRaisesRegex(ValueError,'overlap'):
            self.assemble(model_groups={'film':['sbe','td']},points_per_group={'sbe':2})

    def test_native_hse_group_requires_registry_and_matching_runtime(self):
        from unittest.mock import patch
        from salmonpy.fast_hse_mpi import NativeFastHSEBackend
        materials=self.materials()
        for mid in ('sbe','td'):
            backend=object.__new__(NativeFastHSEBackend)
            backend.identity=mid;backend.shared_model=True
            materials[mid]=MaterialBinding(mid,materials[mid].provider,backend)
        with patch.object(self,'materials',return_value=materials):
            with self.assertRaisesRegex(ValueError,'HSE'):
                self.assemble(model_groups={'film':['sbe','td']})
            for binding in materials.values():
                if type(getattr(binding,'backend',None)) is NativeFastHSEBackend:
                    binding.backend.registry_model=True;binding.backend.shared_model=False
                    binding.backend.sha256='same';binding.backend.work_root='work';binding.backend.allow_symmetry=True
            valid=self.assemble(model_groups={'film':['sbe','td']})
            self.assertEqual(valid.record()['required_ranks'],3)
            materials['td'].backend.sha256='other'
            with self.assertRaisesRegex(ValueError,'matching'):
                self.assemble(model_groups={'film':['sbe','td']})

    def test_one_hse_material_multiple_points_requires_shared_model(self):
        from unittest.mock import patch
        from salmonpy.fast_hse_mpi import NativeFastHSEBackend
        backend=object.__new__(NativeFastHSEBackend);backend.identity='hse';backend.shared_model=False
        materials=self.materials();materials['td']=MaterialBinding('td',materials['td'].provider,backend)
        data=layout();data['layers'][1]['thickness']=4.
        with patch.object(self,'materials',return_value=materials):
            with self.assertRaisesRegex(ValueError,'shared_model'):
                self.assemble(data,model_groups={'film':['td']})
            backend.shared_model=True
            result=self.assemble(data,model_groups={'film':['td']})
        self.assertEqual(result.parallel_plan.groups[-1].point_ids,(2,3))
