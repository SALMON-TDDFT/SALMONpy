"""Outer checkpoint manifest of the source-distribution molecular feedback sample.

These tests use stand-in field and molecular states; they do not propagate
fields or electrons. The real MPI save/resume agreement is a manual check.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

TOOLS=Path(__file__).resolve().parents[2]/'tools'


class SingleRank:
    rank=0;size=1
    def bcast(self,value,root=0):return value
    def barrier(self):pass


class FakeField:
    def __init__(self,step,fail=False):self.step_number=step;self.fail=fail
    def save_checkpoint(self,directory):
        if self.fail:raise RuntimeError('field save failed')
        Path(directory).mkdir();(Path(directory)/'checkpoint.json').write_text('{"step": %d}\n'%self.step_number,encoding='utf-8')


class FakeMolecule:
    step_index=3
    def save_direct(self,directory):
        Path(directory).mkdir();(Path(directory)/'manifest.json').write_text('{"step": 3}\n',encoding='utf-8')


def demo_module():
    with patch.object(sys,'path',[str(TOOLS),*sys.path]),patch.dict(sys.modules,{}):
        import demo_local_molecular_feedback as demo
    return demo


class FeedbackCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.demo=demo_module();self.temp=tempfile.TemporaryDirectory();root=Path(self.temp.name)
        self.output=root/'case';self.output.mkdir()
        (self.output/'configuration.json').write_text('{"schema": "salmonpy.molecular-feedback-resolved/1"}\n',encoding='utf-8')
        self.cfg=dict(field_grid=[1,1,1],molecular_decomposition=[1,1,1,1,1])
        self.loop=dict(base=np.array([1.,2.,3.]),history_E=np.zeros((2,4,3)),history_H=np.ones((2,4,3)))
        self.dest=root/'checkpoint'

    def tearDown(self):self.temp.cleanup()

    def test_incident_preflight_and_feedback_gate(self):
        from salmonpy.preparation import check_job
        cfg=dict(source_axis=1,source_position=-2.,boundaries=dict(faces=['pml']*6),
                 pulse=dict(polarization=[0.,0.,1.],amplitude=1.),electron_steps=2,
                 dt_light=.01,dt_electron=.04,optical_steps=4,local_grid={},execution_mode='checked',
                 molecule_position=[0.,0.,0.])
        path=self.output/'configuration.json'
        def audit():
            path.write_text(json.dumps(cfg),encoding='utf-8')
            return check_job(None,path)
        def check():
            self.demo.require_incident(self.output,cfg,SingleRank())
        self.assertEqual(audit()['decision'],'warn')
        with self.assertRaisesRegex(ValueError,'incident'):check()
        cfg['boundaries']['faces']=['periodic']*2+['pml']*2+['periodic']*2
        report=audit()
        self.assertEqual(report['decision'],'allow')
        self.assertEqual(report['checks']['incident_reference']['status'],'unmeasured')
        del cfg['source_axis']
        self.assertEqual(audit()['decision'],'warn')
        cfg['source_axis']=1
        check()
        cfg['boundaries']['faces'][-2:]=['pec']*2
        self.assertEqual(audit()['decision'],'warn')
        folder=self.output/'incident'
        folder.mkdir()
        trace=np.zeros((4,3))
        trace[1]=[3.,0.,-.6]
        np.save(folder/'E.npy',trace)
        record=self.demo.incident_record(folder,cfg,trace)
        self.assertEqual(record['peak_au'],.6)
        self.demo.write_json(folder/'record.json',record)
        check()
        cfg['source_position']+=1
        with self.assertRaisesRegex(ValueError,'changed'):check()
        cfg['source_position']-=1
        trace[2,0]=1.
        np.save(folder/'E.npy',trace)
        with self.assertRaisesRegex(ValueError,'changed'):check()
        for bad in (trace[:-1],trace*0,trace+np.nan):
            with self.assertRaises(ValueError):self.demo.incident_record(folder,cfg,bad)

    def save(self,total=None):
        return self.demo._save_feedback_checkpoint(SingleRank(),self.dest,self.cfg,self.output,3,
            total or FakeField(16),FakeField(16),FakeMolecule(),self.loop,12.5)

    def test_round_trip_records_steps_and_hashes(self):
        self.save()
        directory,record=self.demo.read_feedback_checkpoint(self.dest,self.output)
        self.assertEqual(record['schema'],'salmonpy.molecular-feedback-demo-checkpoint/1')
        self.assertEqual((record['electron_step'],record['field_step'],record['molecular_step']),(3,16,3))
        self.assertEqual(record['restart_method'],'direct state load; no replay')
        with np.load(directory/'loop.npz') as saved:
            np.testing.assert_array_equal(saved['base'],self.loop['base'])
            np.testing.assert_array_equal(saved['history_H'],self.loop['history_H'])
        self.assertEqual(sorted(p.name for p in self.dest.parent.iterdir()),['case','checkpoint'])

    def test_existing_destination_is_not_overwritten(self):
        self.dest.mkdir();(self.dest/'keep').write_text('x',encoding='utf-8')
        with self.assertRaises(ValueError):self.save()
        self.assertEqual([p.name for p in self.dest.iterdir()],['keep'])

    def test_failed_save_leaves_no_partial_directory(self):
        with self.assertRaisesRegex(RuntimeError,'field save failed'):self.save(FakeField(16,fail=True))
        self.assertEqual(sorted(p.name for p in self.dest.parent.iterdir()),['case'])

    def test_rejects_tampering_other_configuration_and_inventory(self):
        self.save()
        loop=self.dest/'loop.npz';original=loop.read_bytes()
        loop.write_bytes(original[:-1]+bytes([original[-1]^1]))
        with self.assertRaisesRegex(ValueError,'checksum'):self.demo.read_feedback_checkpoint(self.dest,self.output)
        loop.write_bytes(original)
        config=self.output/'configuration.json';text=config.read_text(encoding='utf-8')
        config.write_text(text.replace('}',', "changed": true}'),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'different prepared configuration'):self.demo.read_feedback_checkpoint(self.dest,self.output)
        config.write_text(text,encoding='utf-8')
        manifest=self.dest/'checkpoint.json';record=json.loads(manifest.read_text(encoding='utf-8'))
        record['files'].pop('loop.npz');manifest.write_text(json.dumps(record),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'inventory'):self.demo.read_feedback_checkpoint(self.dest,self.output)

    def test_field_stage_manifest_checks_stage_history_and_source(self):
        for stage in ('illuminate','radiate'):
            with self.subTest(stage=stage):
                dest=self.dest.with_name(stage)
                self.demo.save_field_checkpoint(SingleRank(),dest,self.output,stage,
                    FakeField(13),self.loop,'source' if stage=='radiate' else None,1.5)
                _,record=self.demo.read_field_checkpoint(dest,self.output,stage,
                    'source' if stage=='radiate' else None)
                self.assertEqual(record['field_step'],13)
                with self.assertRaisesRegex(ValueError,'stage'):
                    self.demo.read_field_checkpoint(dest,self.output,'other',None)
                with self.assertRaisesRegex(ValueError,'history'):
                    self.demo.read_field_checkpoint(dest,self.output,stage,'changed')
                data=dest/'loop.npz';data.write_bytes(b'broken')
                with self.assertRaisesRegex(ValueError,'checksum'):
                    self.demo.read_field_checkpoint(dest,self.output,stage,
                        'source' if stage=='radiate' else None)

    def test_field_stage_failed_save_cleans_staging(self):
        with self.assertRaisesRegex(RuntimeError,'field save failed'):
            self.demo.save_field_checkpoint(SingleRank(),self.dest,self.output,'illuminate',
                FakeField(13,fail=True),self.loop,None,1.5)
        self.assertEqual(sorted(p.name for p in self.dest.parent.iterdir()),['case'])

    def test_molecule_directory_links_assets_and_writes_zero_field(self):
        from types import SimpleNamespace
        root=Path(self.temp.name);bundle=root/'bundle';(bundle/'restart').mkdir(parents=True)
        (bundle/'input.inp').write_text('&control\n/\n',encoding='utf-8');(bundle/'C.dat').write_text('c',encoding='utf-8')
        cfg=dict(dt_electron=.04,molecule_position=[1.,2.,3.],near=dict(origin=[0.,0.,0.],spacing=[1.,1.,1.],counts=[2,2,2]),
                 molecule=dict(input_file='input.inp',assets=['C.dat'],restart_directory='restart',restart_alias='data_for_restart'))
        with patch.object(self.demo,'verify_molecule_input'):
            folder=self.demo.prepare_molecule_directory(SimpleNamespace(output=self.output,bundle=bundle),cfg,'feedback-worker-from-000040')
        self.assertTrue((folder/'C.dat').is_symlink());self.assertTrue((folder/'data_for_restart').is_symlink())
        self.assertTrue((folder/'salmonpy-near-eh.dat').stat().st_size>0)
        with self.assertRaises(FileExistsError):
            with patch.object(self.demo,'verify_molecule_input'):
                self.demo.prepare_molecule_directory(SimpleNamespace(output=self.output,bundle=bundle),cfg,'feedback-worker-from-000040')

    def test_command_line_limits_checkpoint_options_to_evolution(self):
        from _subprocess import run_source_python
        tool=TOOLS/'demo_local_molecular_feedback_mpi.py';runtime=Path(self.temp.name)/'runtime.json'
        for extra in (['render',str(self.output),'--runtime',str(runtime),'--resume',str(self.dest)],
                      ['feedback',str(self.output),'--runtime',str(runtime),'--stop-after','3'],
                      ['illuminate',str(self.output),'--runtime',str(runtime),'--field-grid','1','2','1'],
                      ['render',str(self.output),'--runtime',str(runtime),'--molecular-grid','1','1','1','1','1']):
            result=run_source_python([sys.executable,str(tool),*extra],capture_output=True,text=True)
            self.assertEqual(result.returncode,2,result.stderr)
        self.assertFalse(runtime.exists())


if __name__=='__main__':
    unittest.main()
