"""External-input contract of the source-distribution molecular sample."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
TOOLS=ROOT/'tools'

class MolecularDemoInputTests(unittest.TestCase):
    def module(self):
        spec=importlib.util.spec_from_file_location('molecular_demo_input',TOOLS/'molecular_demo_input.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module

    def test_resolve_references_clocks_and_movable_inputs(self):
        m=self.module()
        with tempfile.TemporaryDirectory() as temp:
            target=Path(temp)/'prepared'
            with patch('subprocess.Popen',side_effect=AssertionError('prepare must not launch a process')):
                cfg=m.prepare_input(TOOLS/'demo_assets/molecular-feedback-drude.json',target)
            self.assertEqual(cfg['optical_steps'],4)
            self.assertEqual(cfg['field_time_origin'],.04)
            self.assertEqual(cfg['field_grid'],[3,2,1])
            self.assertEqual(cfg['source_axis'],2)
            self.assertEqual(cfg['pulse']['polarization'],[1.,0.,0.])
            self.assertEqual(cfg['molecule']['assets'],['C_rps.dat','H_rps.dat','data_for_restart'])
            moved=m.prepare_input(target/'input.json',Path(temp)/'moved')
            for key in ('materials','geometry','pulse','near','plane','render','local_grid'):
                self.assertEqual(cfg[key],moved[key])
            bad=copy.deepcopy(json.loads((target/'input.json').read_text(encoding='utf-8')))
            bad['time']['electron_dt']=.035
            (target/'bad.json').write_text(json.dumps(bad), encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'integer|整数'):
                m.prepare_input(target/'bad.json',Path(temp)/'bad-output')
            self.assertFalse((Path(temp)/'bad-output').exists())

    def test_change_axes_region_molecule_and_render_without_editing_code(self):
        m=self.module()
        with tempfile.TemporaryDirectory() as temp:
            base=m.prepare_input(TOOLS/'demo_assets/molecular-feedback-drude.json',Path(temp)/'base')
            path=Path(temp)/'base/input.json';raw=json.loads(path.read_text(encoding='utf-8'))
            raw['source']['axis']='x';del raw['source']['pulse']['polarization']
            raw['time']['field_dt']=.005;raw['time']['electron_dt']=.04
            raw['grid']['fine_bounds']=[[-40.,-40.,-40.],[80.,40.,40.]]
            raw['plane']['axes']=['y','z'];raw['plane']['normal_position']='molecule'
            raw['near']['counts']=[5,7,9];raw['near']['spacing']=[2.,3.,4.]
            raw['feedback']=False;raw['execution_mode']='checked'
            materials=path.parent/'inputs/materials.json'
            records=json.loads(materials.read_text(encoding='utf-8'));records[0]['id']='user-metal';materials.write_text(json.dumps(records), encoding='utf-8')
            geometry=path.parent/'inputs/geometry.json'
            shapes=json.loads(geometry.read_text(encoding='utf-8'));shapes[0]['material']='user-metal';geometry.write_text(json.dumps(shapes), encoding='utf-8')
            (path.parent/'changed.json').write_text(json.dumps(raw), encoding='utf-8')
            cfg=m.prepare_input(path.parent/'changed.json',Path(temp)/'changed')
            self.assertEqual(cfg['optical_steps'],8);self.assertEqual(cfg['source_axis'],0)
            self.assertEqual(cfg['pulse']['polarization'],[0.,0.,1.])
            self.assertFalse(cfg['feedback']);self.assertEqual(cfg['execution_mode'],'checked')
            self.assertEqual(cfg['geometry'][0]['material'],1)
            self.assertEqual(cfg['near']['origin'],[44.37,-8.41,-15.59])
            self.assertEqual(cfg['plane']['axes'],[1,2])
            self.assertEqual(cfg['plane']['normal_position'],48.37)
            self.assertNotEqual(cfg['local_grid'],base['local_grid'])
            with patch.dict(sys.modules,{}),patch.object(sys,'path',[str(TOOLS),*sys.path]):
                import demo_local_molecular_feedback as demo
                model=demo.calculation(cfg)
            self.assertEqual(model.dt,.005)
            self.assertEqual(model.materials[0].plasma_frequency,.3)
            self.assertEqual(model.geometry.shapes[0].kind,'ellipsoid')

    def test_runtime_relative_paths_and_duplicate_keys(self):
        m=self.module()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=root/'runtime.json'
            p.write_text(json.dumps(dict(field_library='lib/test.dylib',threads_per_rank=2)), encoding='utf-8')
            runtime=m.read_runtime(p)
            self.assertEqual(runtime['field_library'],str((root/'lib/test.dylib').resolve()))
            self.assertEqual(runtime['threads_per_rank'],2)
            p.write_text('{"threads_per_rank":1,"threads_per_rank":2}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'duplicate'):
                m.read_runtime(p)
