"""Offline tests for the external solver JSON samples."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from salmonpy.examples.external_solver_sample import (digest, export_inputs, load_inputs,
    mock_report, validate_inputs, verify_files)


class ExternalSolverSampleTests(unittest.TestCase):
    def test_three_json_roundtrip_mock(self):
        inputs=load_inputs()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'new'
            export_inputs(inputs,path)
            self.assertEqual(load_inputs(path),inputs)
            with self.assertRaises(FileExistsError):
                export_inputs(inputs,path)
        with patch('subprocess.Popen',side_effect=AssertionError('solver launch')):
            result=mock_report(*validate_inputs(inputs))
        self.assertEqual(result['accepted_intervals'],4)
        self.assertFalse(result['calculation_started'])
        self.assertEqual(result['stages']['bidirectional'],'mock_passed')
        self.assertEqual(result['stages']['official_regression'],'inapplicable')
        self.assertEqual(result['metrics']['feedback_max_error'],0)
        self.assertNotEqual(result['A_over_c_au'][2],inputs['external_onepoint']['parameters']['field']['incident_A_over_c_au'][2])

    def test_invalid_declarations(self):
        for name,key,value in [('external_solver','steps',0),('external_solver','mode','run'),
                               ('external_solver','mock_response_coefficient',0),
                               ('external_validation','stages',[]),('external_onepoint','point_id',-1)]:
            with self.subTest(key=key):
                docs=copy.deepcopy(load_inputs())
                docs[name]['parameters'][key]=value
                with self.assertRaises(ValueError):
                    validate_inputs(docs)

    def test_pinned_file_changed_or_outside_root(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            file=root/'record'
            file.write_text('saved',encoding='utf-8')
            record={'input':{'path':'record','sha256':digest(file)}}
            self.assertEqual(verify_files(record,root),{'input':file})
            record['input']['path']=str(file)
            with self.assertRaises(ValueError):
                verify_files(record,root)
            record['input']['path']='record'
            file.write_text('changed',encoding='utf-8')
            with self.assertRaises(ValueError):
                verify_files(record,root)


    def test_saved_metadata_rejects_changed_claims(self):
        from salmonpy.examples.exciting_si_sample import _verify_metadata
        xml = """<input><structure><crystal scale="2"><basevect>1 0 0</basevect>
          <basevect>0 1 0</basevect><basevect>0 0 1</basevect></crystal></structure>
          <groundstate ngridk="2 2 2" vkloff="0 0 0" xctype="LDA_PW"
          rgkmax="6" gmaxvr="12" reducek="false"/>
          <xs ngridk="2 2 2" vkloff="0 0 0" reducek="false">
          <realTimeTDDFT fieldCoupling="velocityGauge" subtractJ0="false"
          timeStep="0.05" endTime="0.2"/></xs></input>"""
        solver = {'version':'sodium-230','material_id':'Si','dt_au':.05,'steps':4,
                  'resources':{'field_ranks':1,'matter_ranks':1,'threads':4},
                  'physical':{'xc':'LDA_PW','k_grid':[2,2,2],'k_offset':[0,0,0],'k_points':8,
                              'rgkmax':6,'gmaxvr':12,'basis':'FP-LAPW/APW+lo','cell_volume_bohr3':8}}
        field = {'spacing_bohr':1,'pulse':{},'vacuum_cells':[2,2],'boundary':'Mur','uses_J0':False}
        point = {'point_id':2,'field':field}
        cfg = {'threads':4,'dt_au':.05,'steps':4,'vacuum_cells':[2,2],'spacing_bohr':1,'pulse':{}}
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.xml'
            path.write_text(xml,encoding='utf-8')
            _verify_metadata(solver,point,cfg,path)
            for key,value in [('k_grid',[4,4,4]),('cell_volume_bohr3',9),('xc','PBE')]:
                with self.subTest(key=key):
                    changed=copy.deepcopy(solver)
                    changed['physical'][key]=value
                    with self.assertRaises(ValueError):
                        _verify_metadata(changed,point,cfg,path)
            changed=copy.deepcopy(point)
            changed['field']['uses_J0']=True
            with self.assertRaises(ValueError):
                _verify_metadata(solver,changed,cfg,path)
