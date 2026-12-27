from _subprocess import run_source_python
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from salmonpy.errors import InputError, SnapshotError, RuntimeFailure

WORKER = '''import sys,json
from pathlib import Path
v=[0.]*6;n=0;updates=0;saved=None;prefix="SALMONPY_TDDFT_E_V3"
codes={'CAPTURE_E':1,'RESTORE_E':2,'RELEASE_E':3,'RESUME_E':4,'PROBE_E':5,'SAVE_E':6,'LOAD_E':7}
for line in sys.stdin:
 p=line.split()
 if not p:continue
 if p[0] in codes:
  op=codes[p[0]];status=0
  if op==1:
   if saved is not None:status=14
   else:saved=(n,list(v))
  elif op==2:
   if saved is None:status=14
   else:n=saved[0];v=list(saved[1])
  elif op==3:
   if saved is None:status=14
   else:saved=None
  elif op==4 and saved is None:status=14
  elif op==6:Path('isolated-state.bin').write_text(json.dumps([n,v]))
  elif op==7:n,v=json.loads(Path('isolated-state.bin').read_text());saved=(n,list(v))
  print('SALMONPY_E_STATE_V1',op,status,n,updates,flush=True)
  continue
 if p[0] in ('INIT_E','INIT_E_PERFORMANCE'):
  dt=float(p[1]);prefix='SALMONPY_TDDFT_E_PERFORMANCE_V3' if p[0]=='INIT_E_PERFORMANCE' else 'SALMONPY_TDDFT_E_V3'
 elif p[0] in ('STEP_E','STEP_EH'):
  n+=1;updates+=1;e=list(map(float,p[1:]));v=[.9*x+dt*e[k%3]+.001*n for k,x in enumerate(v)]
 elif p[0]=='CLOSE':break
 else:continue
 print(prefix,n,*v,10.-n*1.e-8,-1.+n*.01,1. if n!=2 else 0.,flush=True)
'''


def receipt(binary):
    return dict(schema='salmonpy.isolated-worker-validation/5',
                executable_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                protocol='SALMONPY_TDDFT_E_V3',steps=20,interleaved_independence=True,
                direct_disk_process_exit_exact=True,direct_disk_extra_evolutions=0,savepoint_same_process=True,savepoint_extra_evolutions=0,savepoint_stale_rejected=True,
                savepoint_continuation_max_abs_error=0.,
                replay_continuation_max_abs_error=0.,repeat_max_abs_error=0.,reference_max_abs_error=0.,reference_energy_max_abs_error=0.,
                capabilities=['isolated','pz','fixed-ions','middlepoint','single-rank','E-to-dipole','measured-electron-number','internal-energy-freshness','live-savepoint','direct-disk-state'])


class IsolatedTDDFTTests(unittest.TestCase):
    def test_uniform_mpi_step_rejects_bad_field_without_changing_clock(self):
        from salmonpy.isolated_tddft import MolecularMPIController
        from unittest.mock import Mock
        client = object.__new__(MolecularMPIController)
        client.step_index = 0
        client.capacity = 1
        client.observables = object()
        initial = client.observables
        client._send = Mock()
        client._receive = Mock(return_value=object())
        for value in ([float('nan'), 0, 0], [0, 0], [0, float('inf'), 0]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                client.step(value)
            self.assertEqual(client.step_index, 0)
            self.assertIs(client.observables, initial)
        client._send.assert_not_called()
        result = client.step([.001, -.002, .003])
        self.assertEqual(client.step_index, 1)
        self.assertIs(client.observables, result)
        with self.assertRaises(ValueError):
            client.step([0, 0, 0])
        self.assertEqual(client._send.call_count, 1)

    def test_pz_validation_does_not_authorize_molecular_hybrid(self):
        from salmonpy.isolated_tddft import IsolatedTDDFTInitialState
        text = (self.bundle / 'rt.inp').read_text(encoding='utf-8')
        (self.bundle / 'hybrid.inp').write_text(text + "\n&functional\n xc='b3lyp'\n/\n", encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'PZ'):
            IsolatedTDDFTInitialState.from_salmon(self.bundle, 'hybrid.inp', runtime=self.runtime)

    def test_hybrid_validation_is_functional_specific(self):
        from salmonpy.isolated_tddft import IsolatedTDDFTInitialState, load_isolated_runtime
        data = dict(schema='salmonpy.molecular-hybrid-worker-validation/1',
                    runtime_sha256=hashlib.sha256(self.binary.read_bytes()).hexdigest(),
                    functional='b3lyp', steps=8, split=3, restore_extra_evolutions=0)
        for key in ('independent_process_reference_exact', 'live_restore_exact',
                    'direct_disk_restart_exact', 'truncated_read_preserves_initial_observations',
                    'retry_exact', 'output_streams_byte_identical'):
            data[key] = True
        self.validation.write_text(json.dumps(data), encoding='utf-8')
        runtime = load_isolated_runtime(self.binary, self.validation)
        text = (self.bundle / 'rt.inp').read_text(encoding='utf-8')
        (self.bundle / 'hybrid.inp').write_text(text + "\n&functional\n xc='b3lyp'\n/\n", encoding='utf-8')
        with IsolatedTDDFTInitialState.from_salmon(self.bundle, 'hybrid.inp', runtime=runtime):
            pass
        with self.assertRaises(InputError):
            IsolatedTDDFTInitialState.from_salmon(self.bundle, 'rt.inp', runtime=runtime)
        data['near_eh'] = {}
        self.validation.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaises(InputError):
            load_isolated_runtime(self.binary, self.validation)
        del data['near_eh']
        data['retry_exact'] = False
        self.validation.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaises(InputError):
            load_isolated_runtime(self.binary, self.validation)

    def setUp(self):
        from salmonpy.isolated_tddft import load_isolated_runtime, IsolatedTDDFTInitialState
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name);self.binary=root/'worker.py';self.binary.write_text(WORKER, encoding='utf-8')
        self.validation=root/'validation.json';self.validation.write_text(json.dumps(receipt(self.binary)), encoding='utf-8')
        self.bundle=root/'bundle';self.bundle.mkdir();restart=self.bundle/'data_for_restart';restart.mkdir()
        for n in ('info.bin','occupation.bin','wfn.bin'):(restart/n).write_bytes(b'protocol-only fixture')
        (self.bundle/'rt.inp').write_text('&calculation\n/\n', encoding='utf-8')
        original=subprocess.Popen
        def launch(args,**kw):
            if len(args)==1 and Path(args[0]).resolve()==self.binary.resolve():args=[sys.executable,str(self.binary)]
            return original(args,**kw)
        mock=patch('salmonpy.tddft.subprocess.Popen',side_effect=launch);mock.start();self.addCleanup(mock.stop)
        self.runtime=load_isolated_runtime(self.binary,self.validation)
        self.model=IsolatedTDDFTInitialState.from_salmon(self.bundle,'rt.inp',runtime=self.runtime,max_steps=25)
        self.addCleanup(self.model.close)

    def state(self,dt=.02,**kwargs):
        state=self.model.new_state(dt=dt,**kwargs);self.addCleanup(state.close);return state

    def test_native_near_field_requires_evidence_and_binds_mode(self):
        from salmonpy.isolated_tddft import IsolatedTDDFTInitialState,load_isolated_runtime
        with self.assertRaisesRegex(InputError,'near-field'):
            IsolatedTDDFTInitialState.from_salmon(self.bundle,'rt.inp',runtime=self.runtime,native_near_field=True)
        data=receipt(self.binary)
        data['native_near_field']={'schema':'salmonpy.isolated-near-field-validation/1',
            'steps':20,'reference_max_abs_error':0.,'zero_source_max_abs_error':0.,
            'interleaved_independence':True,'savepoint_same_process':True,
            'direct_disk_process_exit_exact':True}
        self.validation.write_text(json.dumps(data), encoding='utf-8')
        runtime=load_isolated_runtime(self.binary,self.validation)
        with IsolatedTDDFTInitialState.from_salmon(self.bundle,'rt.inp',runtime=runtime,native_near_field=True) as model:
            with model.new_state(dt=.02) as near:
                self.assertEqual(near._engine._worker_mode,'E3N')
                near.step([.01,0.,0.])
                saved=near.snapshot()
                checkpoint=Path(self.tmp.name)/'near-field-checkpoint'
                near.save_direct_checkpoint(checkpoint)
                expected=near.step([.02,0.,0.]).dipole
                with model.new_state(dt=.02) as restored:
                    restored.restore_direct_checkpoint(checkpoint)
                    self.assertEqual(restored._engine._worker_mode,'E3N')
                    self.assertEqual(restored.worker_statistics()['updates'],0)
                    np.testing.assert_array_equal(restored.step([.02,0.,0.]).dipole,expected)
                with self.model.new_state(dt=.02) as uniform:
                    with self.assertRaises(SnapshotError):uniform.restore(saved)
                    with self.assertRaises(SnapshotError):uniform.restore_direct_checkpoint(checkpoint)
        data['near_eh']=dict(schema='salmonpy.near-eh-validation/3',radial_terms=True,exponential_envelope=True,uniform_matches=True,
            magnetic_effect=True,electric_quadrupole=True,checkpoint_process_exit_exact=True,
            center_preserved=True,restore_extra_evolutions=0)
        self.validation.write_text(json.dumps(data), encoding='utf-8')
        runtime=load_isolated_runtime(self.binary,self.validation)
        (self.bundle/'salmonpy-near-eh.dat').write_text('SALMONPY_NEAR_EH_V3\n0 22\n0 0 0 1 0 0 0 .02\n', encoding='utf-8')
        from salmonpy.near_field import NearFieldSeries
        frames=NearFieldSeries((0,0,0),1.,0,np.arange(22)*.02,np.zeros((22,1,3)),np.zeros((22,1,3)))
        with IsolatedTDDFTInitialState.from_salmon(self.bundle,'rt.inp',runtime=runtime,max_steps=20,near_field=True) as model:
            with model.new_state(dt=.02) as state:
                state.step_near_field(frames.frame(1),frames.frame(2))
                destination=Path(self.tmp.name)/'eh-checkpoint'
                state.save_direct_checkpoint(destination)
                expected=state.step_near_field(frames.frame(2),frames.frame(3)).dipole
                with self.assertRaises(SnapshotError):state.snapshot()
            with model.new_state(dt=.02) as resumed:
                resumed.restore_direct_checkpoint(destination)
                np.testing.assert_array_equal(resumed.step_near_field(frames.frame(2),frames.frame(3)).dipole,expected)
        field_file = self.bundle/'salmonpy-near-eh.dat'
        original_field = field_file.read_bytes()
        field_file.write_text('SALMONPY_NEAR_GRID_V1\n', encoding='utf-8')
        with patch('subprocess.Popen', side_effect=AssertionError('mismatched route spawned worker')):
            with self.assertRaisesRegex(InputError, 'field representation'):
                IsolatedTDDFTInitialState.from_salmon(self.bundle, 'rt.inp', runtime=runtime, near_field=True)
        grid_data = dict(data)
        grid_data['grid_eh'] = dict(schema='salmonpy.grid-field-validation/1',
            uniform_matches=True, off_grid_linear_exact=True, staggered_components=True,
            cell_crossing_integral=True, checkpoint_process_exit_exact=True, restore_extra_evolutions=0)
        self.validation.write_text(json.dumps(grid_data), encoding='utf-8')
        grid_runtime = load_isolated_runtime(self.binary, self.validation)
        field_file.write_text('SALMONPY_NEAR_GRID_STREAM_V1\n', encoding='utf-8')
        with patch('subprocess.Popen', side_effect=AssertionError('unverified bounded stream spawned worker')):
            with self.assertRaisesRegex(InputError, 'bounded streamed'):
                IsolatedTDDFTInitialState.from_salmon(self.bundle, 'rt.inp', runtime=grid_runtime, near_field=True)
        field_file.write_bytes(original_field)
        data['native_near_field']['zero_source_max_abs_error']=1e-6
        self.validation.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaisesRegex(InputError,'near-field'):
            load_isolated_runtime(self.binary,self.validation)

    def test_performance_mode_live_and_disk_restore_and_failed_worker(self):
        a=self.state();b=self.state(execution_mode='performance')
        self.assertEqual(b.execution_mode,'performance')
        with self.assertRaises(AttributeError):b.execution_mode='checked'
        values=np.random.default_rng(81).normal(size=(12,3))*.01
        traces=[]
        for i,E in enumerate(values):
            one=a.step(E);two=b.step(E)
            np.testing.assert_array_equal(one.dipole,two.dipole)
            self.assertEqual(one.electron_number,two.electron_number)
            traces.append(two.dipole.copy())
            if i==3:token=b.savepoint()
        updates=b.worker_statistics()['updates'];b.restore_savepoint(token)
        self.assertEqual(b.worker_statistics()['updates'],updates)
        for E,dipole in zip(values[4:],traces[4:]):np.testing.assert_array_equal(b.step(E).dipole,dipole)
        b.release_savepoint(token)
        directory=Path(self.tmp.name)/'performance-checkpoint';b.save_direct_checkpoint(directory)
        c=self.state(execution_mode='performance');c.restore_direct_checkpoint(directory)
        self.assertEqual(c.execution_mode,'performance');self.assertEqual(c.worker_statistics()['updates'],0)
        np.testing.assert_array_equal(c.step([0.,0.,0.]).dipole,b.step([0.,0.,0.]).dipole)
        c._engine._proc.kill();c._engine._proc.wait()
        with patch.object(c._engine,'_spawn',side_effect=AssertionError('automatic replay forbidden')):
            with self.assertRaises(RuntimeFailure):c.step([0.,0.,0.])
        self.assertFalse(c.usable)

    def test_independent_restore_and_loader_lifetime(self):
        a,b=self.state(),self.state()
        a.step([0,0,.1]);saved=a.snapshot()
        np.testing.assert_array_equal(b.observables.dipole,[0,0,0])
        expected=a.step([0,0,.2]).dipole
        a.restore(saved);b.restore(saved)
        self.model.close()
        np.testing.assert_array_equal(a.step([0,0,.2]).dipole,expected)
        np.testing.assert_array_equal(b.step([0,0,.2]).dipole,expected)
        self.assertFalse(hasattr(a,'current'))
        self.assertTrue(callable(a.save_checkpoint))

    def test_bad_packet_snapshot_and_failed_step(self):
        from salmonpy.field_input import FieldPacket,FieldValue
        a=self.state(execution_mode='checked');bad=self.state(.03, execution_mode='checked').snapshot()
        port=a.timing.input("E")
        self.assertEqual((str(port.offset),port.lag),("1/2",1))
        with self.assertRaises(SnapshotError):a.restore(bad)
        with self.assertRaises(InputError):a.step_fields(FieldPacket())
        with self.assertRaises(InputError):a.step_fields(FieldPacket(E=FieldValue([0,0,1],time=.02,position=(0,0,0),unit='E:au')))
        self.assertEqual(a.time,0.)
        midpoint=self.state(execution_mode='checked')
        midpoint.step_fields(FieldPacket(E=FieldValue([0,0,1],time=.01,position=(0,0,0),unit='E:au')))
        self.assertEqual(midpoint.time,.02)
        a.step([0,0,.1]);old=a.observables.dipole.copy()
        a._engine._proc.kill();a._engine._proc.wait()
        with self.assertRaises(RuntimeFailure):a.step([0,0,.2])
        np.testing.assert_array_equal(a.observables.dipole,old)
        self.assertEqual(a.time,.02)
        a.step([0,0,.2])

    def test_runtime_capability_and_drift(self):
        from salmonpy.isolated_tddft import load_isolated_runtime
        d=receipt(self.binary);d['protocol']='SALMONPY_TDDFT_V1';self.validation.write_text(json.dumps(d), encoding='utf-8')
        with self.assertRaises(InputError):load_isolated_runtime(self.binary,self.validation)
        self.binary.write_text(WORKER+'\n# changed', encoding='utf-8')
        with self.assertRaises(InputError):self.state()

    def test_failed_restore_preserves_original_worker(self):
        from salmonpy.isolated_tddft import _EEngine
        a=self.state();a.step([0,0,.1]);saved=a.snapshot();a.step([0,0,.2])
        before=a.observables.dipole.copy();proc=a._engine._proc
        receive=_EEngine._receive
        def fail_replay(engine,index):
            if engine is not a._engine and index>0:raise RuntimeFailure('injected replay failure')
            return receive(engine,index)
        with patch.object(_EEngine,'_receive',fail_replay):
            with self.assertRaises(SnapshotError):a.restore(saved)
        self.assertIs(a._engine._proc,proc)
        self.assertIsNone(proc.poll())
        np.testing.assert_array_equal(a.observables.dipole,before)
        self.assertEqual(a.time,.04)
        a.step([0,0,.3])

    def test_receipt_rejects_false_evidence_and_duplicate_keys(self):
        from salmonpy.isolated_tddft import load_isolated_runtime
        import copy
        base = receipt(self.binary)
        invalid = []
        for key, value in (('steps', True), ('steps', 19), ('interleaved_independence', False),
                           ('capabilities', []), ('protocol', 'other'),
                           ('executable_sha256', '0'*64),
                           ('schema', 'salmonpy.isolated-worker-validation/3'),
                           ('savepoint_extra_evolutions', 1), ('savepoint_same_process', False),
                           ('savepoint_stale_rejected', False), ('direct_disk_extra_evolutions', 1),
                           ('direct_disk_process_exit_exact', False)):
            changed = copy.deepcopy(base)
            changed[key] = value
            invalid.append(changed)
        for key in ('repeat_max_abs_error', 'replay_continuation_max_abs_error',
                    'reference_max_abs_error', 'reference_energy_max_abs_error',
                    'savepoint_continuation_max_abs_error'):
            for value in (float('nan'), float('inf'), -float('inf'), -1., .01, True):
                changed = copy.deepcopy(base)
                changed[key] = value
                invalid.append(changed)
        features = {
            'native_near_field': {
                'schema': 'salmonpy.isolated-near-field-validation/1', 'steps': 20,
                'reference_max_abs_error': 0., 'zero_source_max_abs_error': 0.,
                'interleaved_independence': True, 'savepoint_same_process': True,
                'direct_disk_process_exit_exact': True,
            },
            'solid_field': {
                'schema': 'salmonpy.solid-field-validation/1',
                'direct_disk_process_exit_exact': True, 'savepoint_same_process': True,
                'uniform_max_abs_error': 0., 'quadrupole_response_nonzero': True,
            },
            'charge_density': {
                'schema': 'salmonpy.charge-density-validation/1',
                'signed_charge': True, 'read_only': True, 'direct_restart_exact': True,
            },
            'orbital_magnetic': {
                'schema': 'salmonpy.orbital-magnetic-validation/1',
                'hamiltonian_derivative': True, 'nonlocal_projectors': True,
                'direct_restart_exact': True,
            },
            'grid_stream': {
                'schema': 'salmonpy.grid-stream-validation/1', 'prescribed_matches': True,
                'direct_restart_exact': True, 'rejection_preserves_state': True,
                'resident_frames': 3, 'bounded_storage_exact': True,
            },
            'near_eh': {
                'schema': 'salmonpy.near-eh-validation/3', 'radial_terms': True,
                'exponential_envelope': True, 'uniform_matches': True, 'magnetic_effect': True,
                'electric_quadrupole': True, 'checkpoint_process_exit_exact': True,
                'center_preserved': True, 'restore_extra_evolutions': 0,
            },
            'grid_eh': {
                'schema': 'salmonpy.grid-field-validation/1', 'uniform_matches': True,
                'off_grid_linear_exact': True, 'staggered_components': True,
                'cell_crossing_integral': True, 'checkpoint_process_exit_exact': True,
                'restore_extra_evolutions': 0,
            },
        }
        for feature, evidence in features.items():
            for key, value in evidence.items():
                changed = copy.deepcopy(base)
                changed[feature] = copy.deepcopy(evidence)
                wrong = ('other' if key == 'schema' else False if type(value) is bool
                         else 19 if key == 'steps' else 2 if key == 'resident_frames'
                         else 1 if key == 'restore_extra_evolutions' else .01)
                changed[feature][key] = wrong
                invalid.append(changed)
                if key.endswith('_max_abs_error'):
                    for error in (float('nan'), float('inf'), -float('inf'), -1.):
                        changed = copy.deepcopy(base)
                        changed[feature] = dict(evidence, **{key: error})
                        invalid.append(changed)
        with patch('subprocess.Popen', side_effect=AssertionError('receipt loading executed worker')):
            for data in invalid:
                self.validation.write_text(json.dumps(data), encoding='utf-8')
                with self.subTest(data=data), self.assertRaises(InputError):
                    load_isolated_runtime(self.binary, self.validation)
            self.validation.write_text('{"schema":"a","schema":"b"}', encoding='utf-8')
            with self.assertRaises(InputError):
                load_isolated_runtime(self.binary, self.validation)
            self.validation.write_bytes(b' '*65537)
            with self.assertRaises(InputError):
                load_isolated_runtime(self.binary, self.validation)
            complete = dict(base, **features)
            self.validation.write_text(json.dumps(complete), encoding='utf-8')
            verified = load_isolated_runtime(self.binary, self.validation)
            self.assertEqual(json.loads(verified.validation), complete)
            self.validation.write_text(json.dumps(base), encoding='utf-8')
            restored = load_isolated_runtime(self.binary, self.validation)
            self.assertEqual(json.loads(restored.validation), base)

    def test_position_and_protocol_snapshot_mismatch_before_spawn(self):
        from dataclasses import replace
        a=self.state()
        with self.model.new_state(dt=.02,position=(1.,0,0)) as b:
            token=b.snapshot()
        proc=a._engine._proc
        with patch('salmonpy.tddft.subprocess.Popen',side_effect=AssertionError('must not spawn')):
            with self.assertRaises(SnapshotError):a.restore(token)
            with self.assertRaises(SnapshotError):a.restore(replace(a.snapshot(),kind='TDDFT-process-replay'))
        self.assertIs(a._engine._proc,proc)
        self.assertEqual(a.time,0.)

    def test_disk_checkpoint_rebuilt_model_and_rejections(self):
        from salmonpy.isolated_tddft import IsolatedTDDFTInitialState
        checkpoint=Path(self.tmp.name)/'checkpoint'
        with self.model.new_state(dt=.02) as a:
            for i in range(5): a.step([0.,0.,.001*i])
            a.save_checkpoint(checkpoint)
            expected=a.step([0.,0.,.007]).dipole
        manifest=json.loads((checkpoint/'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['schema'],'salmonpy.isolated-tddft-checkpoint/3')
        self.assertEqual(set(manifest['arrays']),{'E0','observables0','observables','E_history','observable_history'})
        with IsolatedTDDFTInitialState.from_salmon(self.bundle,'rt.inp',runtime=self.runtime,max_steps=25) as rebuilt:
            with rebuilt.new_state(dt=.02) as b:
                b.restore_checkpoint(checkpoint)
                np.testing.assert_array_equal(b.step([0.,0.,.007]).dipole,expected)
                before=b.observables.dipole.copy();clock=b.time
                before_all = b._engine._current.copy()
                original_worker = b._engine._proc
                manifest_path = checkpoint/'manifest.json'
                original_manifest = manifest_path.read_bytes()
                import copy
                cases = []
                for key, value in (('schema', 'salmonpy.tddft-checkpoint/1'),
                                   ('version', 'unknown'), ('kind', 'unknown'),
                                   ('step_index', True), ('time', .123)):
                    invalid = copy.deepcopy(manifest)
                    invalid[key] = value
                    cases.append(invalid)
                invalid = copy.deepcopy(manifest)
                invalid['arrays']['observables']['shape'] = [3]
                cases.append(invalid)
                with patch.object(b._engine, '_spawn', side_effect=AssertionError('must reject before spawn')):
                    for invalid in cases:
                        manifest_path.write_text(json.dumps(invalid), encoding='utf-8')
                        with self.assertRaises(SnapshotError):
                            b.restore_checkpoint(checkpoint)
                        self.assertIs(b._engine._proc, original_worker)
                        np.testing.assert_array_equal(b._engine._current, before_all)
                    manifest_path.write_bytes(original_manifest)
                    for name in ('E_history/c/0/0', 'observable_history/c/0/0'):
                        numeric_chunk = checkpoint/name
                        original_numeric = numeric_chunk.read_bytes()
                        for value in (float('nan'), float('inf'), -float('inf')):
                            values = np.frombuffer(original_numeric, dtype='<f8').copy()
                            values[-1] = value
                            numeric_chunk.write_bytes(values.tobytes())
                            invalid = copy.deepcopy(manifest)
                            invalid['files'][name] = hashlib.sha256(numeric_chunk.read_bytes()).hexdigest()
                            manifest_path.write_text(json.dumps(invalid), encoding='utf-8')
                            with self.assertRaises(SnapshotError):
                                b.restore_checkpoint(checkpoint)
                            self.assertIs(b._engine._proc, original_worker)
                            np.testing.assert_array_equal(b._engine._current, before_all)
                        numeric_chunk.write_bytes(original_numeric)
                    manifest_path.write_bytes(original_manifest)
                with patch.object(b._engine,'_spawn',side_effect=AssertionError('must reject before spawn')):
                    with self.assertRaises(SnapshotError): b.restore_checkpoint(checkpoint,max_bytes=1)
                    chunk=checkpoint/'observables/c/0';raw=chunk.read_bytes();chunk.write_bytes(b'x'+raw[1:])
                    with self.assertRaises(SnapshotError): b.restore_checkpoint(checkpoint)
                    chunk.write_bytes(raw)
                np.testing.assert_array_equal(b.observables.dipole,before)
                self.assertEqual(b.time,clock)
                b.restore_checkpoint(checkpoint)
                b.step([0.,0.,.007])
                np.testing.assert_array_equal(b._engine._current, before_all)
            with rebuilt.new_state(dt=.02,position=(1.,0.,0.)) as c:
                with patch.object(c._engine,'_spawn',side_effect=AssertionError('must reject before spawn')):
                    with self.assertRaises(SnapshotError): c.restore_checkpoint(checkpoint)

    def test_disk_empty_and_chunk_boundary(self):
        from salmonpy.isolated_tddft import IsolatedTDDFTInitialState
        with IsolatedTDDFTInitialState.from_salmon(self.bundle,'rt.inp',runtime=self.runtime,max_steps=1025) as model:
            with model.new_state(dt=.02) as state:
                empty=Path(self.tmp.name)/'empty'
                state.save_checkpoint(empty)
                state.step([0.,0.,.001])
                state.restore_checkpoint(empty)
                self.assertEqual(state.time,0.)
                for _ in range(1025): state.step([0.,0.,.001])
                expected=state.observables.dipole.copy()
                full=Path(self.tmp.name)/'full'
                state.save_checkpoint(full)
                state.restore_checkpoint(empty)
                state.restore_checkpoint(full)
                np.testing.assert_array_equal(state.observables.dipole,expected)
                self.assertEqual(state.time,1025*.02)

    def test_fdtd_trial_commit_cancel_and_independence(self):
        from salmonpy.dipole_source import DipoleMap, _IsolatedDipoleTrial
        from salmonpy.errors import NumericalError
        a,b=self.state(),self.state()
        mapping=DipoleMap(('molecule',),(10,),[[1.]],[8.])
        bridge=_IsolatedDipoleTrial(a,mapping,sampling='endpoint')
        drive=np.array([.03,-.01,.02]);own=np.array([.1,.2,.3])
        before=a.observables.dipole.copy()
        current=bridge.propose(drive+own,own)
        from salmonpy.dipole_source import _selected_molecular_field
        expected=b.step(_selected_molecular_field(drive+own,own)).dipole
        np.testing.assert_array_equal(a.observables.dipole,expected)
        np.testing.assert_allclose(current,mapping.current([before],[expected],dt=.02),rtol=0,atol=1e-18)
        with self.assertRaises(InputError):bridge.propose(drive,own)
        with self.assertRaises(NumericalError):bridge.validate(drive+own+[.01,0,0],own)
        bridge.cancel()
        self.assertEqual(a.time,0.)
        np.testing.assert_array_equal(a.observables.dipole,before)
        bridge.propose(drive+own,own)
        bridge.validate(drive+own,own)
        bridge.commit()
        np.testing.assert_array_equal(a.observables.dipole,expected)
        bridge.propose(drive+own,own);bridge.cancel()
        np.testing.assert_array_equal(a.observables.dipole,expected)
        self.assertEqual(a.time,.02)
        with self.assertRaises(InputError):bridge.commit()
        with self.assertRaises(InputError):_IsolatedDipoleTrial(a,DipoleMap(('a','b'),(10,),[[1.,1.]],[8.]))

    def test_worker_does_not_inherit_parent_mpi_connection(self):
        import os
        original=subprocess.Popen
        launched=[]
        def capture(args,**kw):
            launched.append(kw['env'].copy())
            return original(args,**kw)
        parent=dict(OMPI_COMM_WORLD_RANK='3',OMPI_COMM_WORLD_SIZE='4',
                    PMIX_RANK='3',PMIX_SERVER_URI41='parent-only',PMI_FD='123',
                    PRTE_LAUNCHED='1',MPI_LOCALRANKID='3',SLURM_PROCID='3',
                    SLURM_LOCALID='3',SLURM_JOB_ID='retain-allocation',
                    OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        with patch.dict(os.environ,parent),patch('salmonpy.tddft.subprocess.Popen',side_effect=capture):
            a=self.state()
            a.step([0,0,.01])
            self.assertEqual(os.environ['PMIX_RANK'],'3')
        env=launched[0]
        for key in parent:
            if key.startswith(('OMPI_','PMIX_','PMI_','PRTE_')) or key in ('MPI_LOCALRANKID','SLURM_PROCID','SLURM_LOCALID'):
                self.assertTrue(key not in env, key+' leaked into child MPI environment')
        self.assertEqual(env['SLURM_JOB_ID'],'retain-allocation')

    def test_measured_electron_number_survives_replay(self):
        a=self.state(execution_mode='checked')
        self.assertEqual(a.observables.electron_number,10.)
        a.step([0.,0.,.01]);token=a.snapshot()
        expected=a.observables.electron_number
        a.step([0.,0.,.02]);a.restore(token)
        self.assertEqual(a.observables.electron_number,expected)
        self.assertEqual(a.electron_number,expected)

        import queue
        from salmonpy.errors import NumericalError
        events=a._engine._events
        try:
            for bad in ('nan','inf','-inf'):
                a._engine._events=queue.Queue()
                a._engine._events.put('SALMONPY_TDDFT_E_V3 1 0 0 0 0 0 0 '+bad+' -1 1')
                with self.assertRaises(NumericalError):a._engine._receive(1)
        finally:a._engine._events=events
        self.assertEqual(a.electron_number,expected)


    def test_energy_is_explicitly_fresh_and_restores(self):
        a=self.state()
        self.assertEqual(a.observables.internal_energy,-1.)
        a.step([0.,0.,.01]);token=a.snapshot()
        expected=a.internal_energy
        a.step([0.,0.,.02])
        self.assertIsNone(a.internal_energy)
        a.restore(token)
        self.assertEqual(a.internal_energy,expected)


    def test_midpoint_trial_retains_left_field_on_cancel(self):
        from salmonpy.dipole_source import DipoleMap,_IsolatedDipoleTrial
        from salmonpy.errors import NumericalError
        a,b=self.state(),self.state()
        bridge=_IsolatedDipoleTrial(a,DipoleMap(('molecule',),(10,),[[1.]],[8.]),sampling='midpoint')
        bridge.propose([3.,5.,7.],[1.,1.,1.])
        first=b.step([1.,2.,3.]).dipole.copy()
        np.testing.assert_array_equal(a.observables.dipole,first)
        bridge.cancel()
        self.assertEqual(a.time,0.)
        bridge.propose([3.,5.,7.],[1.,1.,1.]);bridge.validate([3.,5.,7.],[1.,1.,1.]);bridge.commit()
        bridge.propose([5.,9.,13.],[1.,1.,1.])
        expected=b.step([3.,6.,9.]).dipole.copy()
        np.testing.assert_array_equal(a.observables.dipole,expected)
        with self.assertRaises(NumericalError):bridge.validate([5.1,9.,13.],[1.,1.,1.])
        bridge.cancel()
        np.testing.assert_array_equal(a.observables.dipole,first)
        bridge.propose([5.,9.,13.],[1.,1.,1.]);bridge.validate([5.,9.,13.],[1.,1.,1.]);bridge.commit()
        np.testing.assert_array_equal(a.observables.dipole,expected)

    def test_public_feedback_start_rejection_retry_and_caller_ownership(self):
        from salmonpy.dipole_source import MolecularFeedback, DipoleMap
        from salmonpy.stepping import StepRecoveryError
        from types import SimpleNamespace
        state=self.state()
        class Comm:
            rank=0;size=2;different_footprint=False
            def allgather(self,value):
                if isinstance(value,dict):
                    other=dict(value,state_dt=None)
                    if self.different_footprint:other['footprint']=('different',)
                    return [value,other]
                return [value,[]]
            def gather(self,value,root=0):
                # A source-free own-vacuum reference; no hidden physical solver.
                return [value,dict(error=None,E=np.zeros(3),energy=None)]
            def bcast(self,value,root=0):return value
        class Backup:
            fail=False
            def __init__(self,*a):self.active=False
            def capture(self):
                self.active=True
                if self.fail:raise OSError('leader journal unavailable')
                return field.step_index
            def rollback(self,token):field.step_index=token
            def release(self,token):self.active=False
        field=SimpleNamespace(dt=state.dt,step_index=0,capacity=20,closed=False,failed=False,
            E=np.zeros((1,3)),point_ids=(10,),manifest={'cell_volume':8.,'grid_indices':[[19,20,20]],
                'sample_positions_bohr':[[-1.,1.,1.]],'sample_map':'same-map','deposit_map':'same-deposit'},
            calculation=SimpleNamespace(geometry=SimpleNamespace(grid=SimpleNamespace(counts=(40,40,40),spacing=(2.,2.,2.))),
                boundaries=SimpleNamespace(faces=('pml',)*6)),directory=self.tmp.name,
            context=SimpleNamespace(is_leader=True,solver_comm=SimpleNamespace(size=1,allgather=lambda value:[value])))
        def advance(current):field.step_index+=1
        field.advance=advance
        mapping=DipoleMap(('molecule',),(10,),[[1.]],[8.])
        with patch('salmonpy.native_steps._NativeBackup',Backup):
            comm=Comm();comm.different_footprint=True
            with self.assertRaises(InputError):
                MolecularFeedback(comm,field,state=state,mapping=mapping,total_root=0,
                    reference_root=1,policy='environment_scattered_only')
            self.assertEqual(field.step_index,0)
            comm.different_footprint=False
            session=MolecularFeedback(comm,field,state=state,mapping=mapping,total_root=0,
                reference_root=1,policy='environment_scattered_only')
            first=session.start();self.assertEqual(first.field_step,1)
            before=state.observables.dipole.copy()
            Backup.fail=True
            with self.assertRaises(StepRecoveryError) as failed_capture:session.step()
            self.assertTrue(failed_capture.exception.original_preserved)
            self.assertEqual(field.step_index,1);self.assertEqual(state.time,0.)
            Backup.fail=False
            def reject(frame):raise ValueError('injected consumer rejection')
            with self.assertRaises(StepRecoveryError) as cm:session.step(validate=reject)
            self.assertTrue(cm.exception.original_preserved)
            self.assertEqual(field.step_index,1);self.assertEqual(state.time,0.)
            np.testing.assert_array_equal(state.observables.dipole,before)
            result=session.step()
            self.assertEqual(result.field_step,2)
            self.assertEqual(result.molecule.time,state.dt)
            with self.assertRaises(ValueError):result.selected_E[0]=1.
            self.assertFalse(field.closed)
            self.assertEqual(state.step([0,0,0]).time,2*state.dt)

    def test_live_savepoint_same_process_no_replay_and_explicit_lifetime(self):
        a,b=self.state(execution_mode='checked'),self.state(execution_mode='checked')
        for E in ([.1,.2,0.],[.3,-.1,.2]):a.step(E)
        token=a.savepoint();pid=a.worker_statistics()['pid']
        saved=a.observables;other=b.observables.dipole.copy()
        with self.assertRaises(SnapshotError):a.savepoint()
        with self.assertRaises(SnapshotError):a.snapshot()
        with self.assertRaises(SnapshotError):b.restore_savepoint(token)
        expected=a.step([.2,.1,-.2])
        updates=a.worker_statistics()['updates']
        with patch.object(a._engine,'_spawn',side_effect=AssertionError('restore must not replay')):
            with patch.object(token._journal,'restore',side_effect=OSError('journal temporarily unavailable')):
                with self.assertRaises(OSError):a.restore_savepoint(token)
            self.assertFalse(a.usable)
            with self.assertRaises(RuntimeFailure):a.step([0.,0.,0.])
            a.restore_savepoint(token)
            self.assertEqual(a.worker_statistics()['updates'],updates)
            self.assertEqual(a.worker_statistics()['pid'],pid)
            self.assertEqual(a.time,saved.time)
            np.testing.assert_array_equal(a.observables.dipole,saved.dipole)
            np.testing.assert_array_equal(a.step([.2,.1,-.2]).dipole,expected.dipole)
            a.restore_savepoint(token)
        np.testing.assert_array_equal(b.observables.dipole,other)
        a.release_savepoint(token)
        with self.assertRaises(SnapshotError):a.restore_savepoint(token)
        newer=a.savepoint()
        with self.assertRaises(SnapshotError):a.restore_savepoint(token)
        a.release_savepoint(newer)
        pending=a.savepoint()
        a._engine._proc.kill();a._engine._proc.wait()
        with patch.object(a._engine,'_spawn',side_effect=AssertionError('dead direct worker must not replay')):
            with self.assertRaises(RuntimeFailure):a.step([0.,0.,0.])
            with self.assertRaises(RuntimeFailure):a.restore_savepoint(pending)
        self.assertFalse(a.usable)

    def test_direct_disk_process_exit(self):
        folder=self.bundle.parent/'direct-disk'
        with self.model.new_state(dt=.02) as a:
            for i in range(5):
                a.step([.001*i,.002,-.003])
            before=a.worker_statistics()
            a.save_direct_checkpoint(folder)
            self.assertEqual(a.worker_statistics(),before)
            with self.assertRaises(SnapshotError):
                a.save_direct_checkpoint(folder)
            expected=a.step([.007,-.002,.001]).dipole
        with self.model.new_state(dt=.02) as b:
            b.restore_direct_checkpoint(folder)
            self.assertNotEqual(before['pid'],b.worker_statistics()['pid'])
            self.assertEqual(b.worker_statistics()['updates'],0)
            np.testing.assert_array_equal(b.step([.007,-.002,.001]).dipole,expected)
            retained=b.worker_statistics();values=b.observables.dipole.copy()
            all_values = b._engine._current.copy()
            manifest_path = folder/'manifest.json'
            original_manifest = manifest_path.read_bytes()
            import copy
            metadata = json.loads(original_manifest)
            cases = []
            for key, value in (('schema', 'unknown'), ('step', True),
                               ('step', 1000), ('executable_sha256', '0'*64),
                               ('settings', {})):
                invalid = copy.deepcopy(metadata)
                invalid[key] = value
                cases.append(invalid)
            for key in ('observables', 'history', 'observable_history'):
                invalid = copy.deepcopy(metadata)
                invalid[key] = []
                cases.append(invalid)
                for value in (float('nan'), float('inf'), -float('inf')):
                    invalid = copy.deepcopy(metadata)
                    if key == 'observables':
                        invalid[key][-1] = value
                    else:
                        invalid[key][-1][-1] = value
                    cases.append(invalid)
            invalid = copy.deepcopy(metadata)
            del invalid['files']['isolated-state.bin']
            cases.append(invalid)
            with patch.object(b._engine, '_spawn', side_effect=AssertionError('reject before spawn')):
                for invalid in cases:
                    manifest_path.write_text(json.dumps(invalid), encoding='utf-8')
                    with self.assertRaises(SnapshotError):
                        b.restore_direct_checkpoint(folder)
                    self.assertEqual(b.worker_statistics(), retained)
                    np.testing.assert_array_equal(b._engine._current, all_values)
                manifest_path.write_bytes(original_manifest)
            with patch.object(b._engine,'_spawn',side_effect=AssertionError('reject before spawn')):
                with self.assertRaises(SnapshotError):
                    b.restore_direct_checkpoint(folder,max_bytes=1)
                binary=folder/'isolated-state.bin';raw=binary.read_bytes()
                binary.write_bytes(b'x'+raw[1:])
                with self.assertRaises(SnapshotError):
                    b.restore_direct_checkpoint(folder)
                binary.write_bytes(raw)
            from salmonpy.isolated_tddft import _EEngine
            command=_EEngine._command
            for failed_operation in (7, 3):
                def fail_load(owner, name, op):
                    return (4, 0, 0) if op == failed_operation else command(owner, name, op)
                with self.subTest(operation=failed_operation):
                    with patch.object(_EEngine, '_command', fail_load):
                        with self.assertRaises(SnapshotError):
                            b.restore_direct_checkpoint(folder)
                    self.assertEqual(b.worker_statistics(), retained)
                    np.testing.assert_array_equal(b._engine._current, all_values)
            np.testing.assert_array_equal(b.observables.dipole,values)
            b.restore_direct_checkpoint(folder)
            self.assertEqual(b.worker_statistics()['updates'], 0)
            b.step([.007,-.002,.001])
            np.testing.assert_array_equal(b._engine._current, all_values)
        with self.model.new_state(dt=.02,position=(1.,0.,0.)) as different:
            with patch.object(different._engine,'_spawn',side_effect=AssertionError('reject before spawn')):
                with self.assertRaises(SnapshotError):
                    different.restore_direct_checkpoint(folder)

        # The coupled adapter publishes a separate engine while keeping public
        # state aliases and their savepoint callbacks valid.
        from salmonpy.coupled import _MolecularStateDisk
        with self.model.new_state(dt=.02) as state:
            state.restore_direct_checkpoint(folder)
            backend=_MolecularStateDisk(state)
            token=state.savepoint()
            with self.assertRaises(InputError):_ = backend.identity
            state.release_savepoint(token)
            container=self.bundle.parent/'coupled-electron-adapter';container.mkdir()
            backend.save(container)
            expected=state.step([.007,-.002,.001]).dipole
            candidate=backend.stage(container)
            self.assertEqual(candidate.step_index,5)
            candidate.commit();candidate.finish()
            self.assertEqual(state.step_index,5)
            self.assertEqual(state.worker_statistics()['updates'],0)
            np.testing.assert_array_equal(state.step([.007,-.002,.001]).dipole,expected)

    def test_bundle_step_numbers_reject_mismatched_accepted_states(self):
        from salmonpy.dipole_source import _check_molecular_steps
        self.assertEqual(_check_molecular_steps(8,8,7), (8,7))
        for indices in ((8,7,7),(8,8,8),(0,0,-1),(True,1,0)):
            with self.assertRaises(InputError):
                _check_molecular_steps(*indices)


class ChargeDensityReadoutTests(unittest.TestCase):
    def test_owned_samples_and_transfer_rejection(self):
        from salmonpy.isolated_tddft import ChargeDensitySamples,_decode_charge_density,IsolatedTDDFTState
        from salmonpy.isolated_tddft import DipoleObservables
        raw_observation = np.array([1., 2., 3., 4., 5., 6., 10., -7., 1.])
        for checked in (True, False):
            observation = DipoleObservables._from_worker(.06, raw_observation, checked=checked)
            np.testing.assert_array_equal(observation.electronic_change, [1., 2., 3.])
            np.testing.assert_array_equal(observation.dipole, [4., 5., 6.])
            self.assertEqual(observation.electron_number, 10.)
            self.assertEqual(observation.internal_energy, -7.)
            self.assertEqual(observation.time, .06)
        samples=np.array([[.1,.2,.3,-.4,.5],[.6,.7,.8,-.9,.5]])
        raw=np.array([16909060,1,3,2],dtype=np.int32).tobytes()+samples.tobytes()
        value=_decode_charge_density(raw,step=3,dt=.02)
        self.assertEqual(value.step_index,3);self.assertEqual(value.time,.06)
        np.testing.assert_array_equal(value.charge_density,[-.4,-.9])
        self.assertFalse(value.positions.flags.writeable)
        samples[:]=100
        np.testing.assert_array_equal(value.positions[0],[.1,.2,.3])
        for bad in (raw[:15],raw[:-1],raw+b'x',np.array([16909060,1,4,2],dtype=np.int32).tobytes()+raw[16:]):
            with self.assertRaises(RuntimeFailure):_decode_charge_density(bad,step=3,dt=.02)
        with self.assertRaises(InputError):ChargeDensitySamples(0,0.,[[0,0,0]],[np.nan],[1.])
        state=object.__new__(IsolatedTDDFTState)
        with self.assertRaisesRegex(InputError,'validation'):state.charge_density()


class LiveGridInputTests(unittest.TestCase):
    def test_molecular_mpi_decomposition(self):
        from salmonpy.examples.molecular_fdtd_mpi_response import molecular_decomposition
        for ranks, grid, expected in (
            (2, (1, 1, 1), (1, 2, 1, 1, 1)),
            (2, (1, 1, 2), (1, 1, 1, 1, 2)),
            (4, (2, 1, 1), (1, 2, 2, 1, 1)),
            (4, (1, 1, 2), (1, 2, 1, 1, 2)),
            (8, (2, 1, 2), (1, 2, 2, 1, 2)),
        ):
            with self.subTest(ranks=ranks, grid=grid):
                self.assertEqual(molecular_decomposition(ranks, grid), expected)
        for ranks, grid in ((2, (1, 1, 3)), (2, (0, 1, 2)), (0, (1, 1, 1))):
            with self.subTest(ranks=ranks, grid=grid):
                with self.assertRaises(ValueError):
                    molecular_decomposition(ranks, grid)

        import copy
        from salmonpy.examples import molecular_fdtd_mpi_response as example
        self.assertTrue(callable(getattr(example, 'check_restart_metadata', None)))
        expected = dict(steps=4, field_ranks=2, ld=True, library_sha256='a' * 64)
        saved = dict(expected, schema='salmonpy.one-way-molecular-mpi/1',
                     molecule_ranks=2, molecular_step=2)
        with patch('subprocess.Popen', side_effect=AssertionError('metadata must not launch')):
            for key, value in (('schema', 'salmonpy.one-way-molecular-mpi/0'),
                               ('steps', 8), ('field_ranks', 1), ('ld', False),
                               ('library_sha256', 'b' * 64)):
                wrong = copy.deepcopy(saved)
                wrong[key] = value
                with self.subTest(restart_field=key):
                    with self.assertRaises(ValueError):
                        example.check_restart_metadata(wrong, expected)
                    self.assertEqual(saved['molecular_step'], 2)
            before = copy.deepcopy(saved)
            example.check_restart_metadata(saved, expected)
            self.assertEqual(saved, before)
            # Molecular repartition is checked by the molecular checkpoint reader,
            # not disabled by the unchanged-field configuration gate.
            example.check_restart_metadata(dict(saved, molecule_ranks=4), expected)

        from salmonpy.coupled import MolecularFeedbackStepper
        from salmonpy.isolated_tddft import MolecularMPIController
        state=object.__new__(MolecularMPIController);state.decomposition=(1,1,2,1,1)
        marker=object()
        with patch.object(MolecularFeedbackStepper,'_from_molecular',return_value=marker):
            self.assertIs(MolecularFeedbackStepper.from_mpi(None,state,None),marker)

        from contextlib import contextmanager, redirect_stderr
        from types import SimpleNamespace
        from io import StringIO
        from salmonpy.examples.molecular_fdtd_mpi_response import abort_on_error
        order=[]
        @contextmanager
        def cleanup():
            try:
                yield
            finally:
                order.append('cleanup')
        with self.assertRaises(ValueError), redirect_stderr(StringIO()):
            with cleanup(), abort_on_error(SimpleNamespace(Abort=lambda code:order.append(('abort',code)))):
                raise ValueError('restore failed')
        self.assertEqual(order,[('abort',1),'cleanup'])

    def test_mpi_live_savepoint_preserves_outputs_and_rejects_stale_tokens(self):
        from salmonpy.isolated_tddft import MolecularMPIController
        c=object.__new__(MolecularMPIController)
        folder=tempfile.TemporaryDirectory();self.addCleanup(folder.cleanup)
        c.directory=Path(folder.name);c.step_index=1;c.observables=object()
        c.closed=False;c._usable=True;c._savepoint=None
        commands=[];c._send=commands.append
        c._status=lambda op:dict(status=0,step=1,updates=3)
        path=c.directory/'trace.data';path.write_bytes(b'accepted\n')
        token=c.savepoint();saved=c.observables
        with self.assertRaises(SnapshotError):c.savepoint()
        c.step_index=2;c.observables=object();path.write_bytes(b'accepted\ntrial\n')
        c.restore_savepoint(token)
        self.assertEqual(c.step_index,1);self.assertIs(c.observables,saved)
        self.assertEqual(path.read_bytes(),b'accepted\n')
        c.release_savepoint(token)
        self.assertEqual(commands,['CAPTURE_E','RESTORE_E','RESUME_E','RELEASE_E'])
        with self.assertRaises(SnapshotError):c.restore_savepoint(token)
        c.release_savepoint(None)
        c._status=lambda op:dict(status=14,step=1,updates=3)
        with self.assertRaises(RuntimeFailure):c.savepoint()
        self.assertTrue(c.usable);self.assertIsNone(c._savepoint)
        c._status=lambda op:dict(status=0,step=1,updates=3)
        with patch('salmonpy.native_steps._AppendJournal.capture',side_effect=OSError('journal read failure')):
            with self.assertRaises(OSError):c.savepoint()
        self.assertEqual(commands[-2:],['CAPTURE_E','RELEASE_E'])
        self.assertTrue(c.usable);self.assertIsNone(c._savepoint)

    def test_mpi_disk_candidate_is_independent_until_publication(self):
        from salmonpy.coupled import _MolecularMPIStateDisk
        class Controller:
            def __init__(self,name):
                self.name=name;self._identity='same-physical-input';self.dt=.003;self.capacity=4
                self.decomposition=(1,2,1,1,1);self.step_index=0;self._savepoint=None
                self.closed=False;self.usable=True;self.updates=0
            def restore_direct_checkpoint(self,path):self.step_index=2
            def worker_statistics(self):return {'step':self.step_index,'updates':self.updates}
            def close(self):self.closed=True;self.usable=False
        active=Controller('active');candidate=Controller('fresh');active.step_index=3
        disk=_MolecularMPIStateDisk(active,lambda:candidate)
        staged=disk.stage(Path('unused'))
        self.assertEqual(active.step_index,3);self.assertEqual(active.name,'active')
        self.assertEqual(staged.step_index,2)
        staged.discard();self.assertTrue(candidate.closed);self.assertFalse(active.closed)
        with self.assertRaises(InputError):_MolecularMPIStateDisk(active,lambda:active).stage(Path('unused'))
        candidate=Controller('second');staged=disk.stage(Path('unused'))
        identity=disk.identity;staged.commit()
        self.assertEqual(active.name,'second');self.assertEqual(active.step_index,2)
        self.assertEqual(disk.identity,identity)
        staged.finish();self.assertTrue(candidate.closed);self.assertFalse(active.closed)
        candidate=Controller('wrong-input');candidate._identity='different-model'
        with self.assertRaises(InputError):disk.stage(Path('unused'))
        self.assertTrue(candidate.closed);self.assertEqual(active.step_index,2)
        candidate=Controller('already-updated');candidate.updates=1
        with self.assertRaises(RuntimeFailure):disk.stage(Path('unused'))
        self.assertTrue(candidate.closed);self.assertEqual(active.step_index,2)
        candidate = Controller('load-rejected')
        def reject_load(path):
            raise RuntimeFailure('injected candidate load failure')
        candidate.restore_direct_checkpoint = reject_load
        with self.assertRaises(RuntimeFailure):
            disk.stage(Path('unused'))
        self.assertTrue(candidate.closed)
        self.assertFalse(active.closed)
        self.assertEqual(active.name, 'second')
        self.assertEqual(active.step_index, 2)
        candidate = Controller('retry')
        staged = disk.stage(Path('unused'))
        self.assertEqual(active.name, 'second')
        staged.commit()
        staged.finish()
        self.assertEqual(active.name, 'retry')
        self.assertEqual(active.step_index, 2)
        self.assertFalse(active.closed)

    def test_mpi_readonly_sources_reject_stale_or_failed_exports(self):
        from salmonpy.isolated_tddft import MolecularMPIController
        client=object.__new__(MolecularMPIController)
        folder=tempfile.TemporaryDirectory();self.addCleanup(folder.cleanup)
        client.directory=Path(folder.name);client.dt=.02;client.step_index=3
        commands=[];client._send=commands.append
        client._status=lambda op:dict(status=15,step=3,updates=3)
        for query in (client.charge_density,client.orbital_magnetic_response):
            with self.assertRaisesRegex(RuntimeFailure,'rejected'):query()
        self.assertEqual(commands,['DENSITY_E','ORBITAL_E'])
        client._status=lambda op:dict(status=0,step=2,updates=3)
        for query in (client.charge_density,client.orbital_magnetic_response):
            with self.assertRaisesRegex(RuntimeFailure,'step'):query()
        client._status=lambda op:dict(status=0,step=3,updates=3)
        points=np.array([[1.,2.,3.,-.5,.25],[4.,5.,6.,-.25,.25]])
        density=np.array([16909060,1,3,2],dtype=np.int32).tobytes()+points.tobytes()
        (client.directory/'salmonpy-charge-samples.bin').write_bytes(density)
        result=client.charge_density()
        self.assertEqual(result.step_index,3)
        geometry=np.r_[np.zeros(18),np.ones(3)]
        values=np.arange(24,dtype=float).reshape(2,2,2,3)
        raw=np.array([16909060,1,3,2,2,2],dtype=np.int32).tobytes()+geometry.tobytes()+values.tobytes()
        path=client.directory/'salmonpy-orbital-response.bin';path.write_bytes(raw)
        result=client.orbital_magnetic_response()
        np.testing.assert_array_equal(result.magnetization,values)
        self.assertFalse(result.magnetization.flags.writeable)
        for broken in (raw[:-1],raw+b'x'):
            path.write_bytes(broken)
            with self.assertRaises(RuntimeFailure):client.orbital_magnetic_response()
        self.assertEqual(client.step_index,3)

    def test_target_step_contract_before_transfer(self):
        from types import SimpleNamespace
        from salmonpy.isolated_tddft import IsolatedTDDFTState
        from salmonpy.near_field import GridFieldSeries
        field=GridFieldSeries((-40.,)*3,(80.,)*3,[0.,.01],np.zeros((2,2,2,2,3)),np.zeros((2,2,2,2,3)),time_origin=.01)
        state=object.__new__(IsolatedTDDFTState);state._grid_stream_enabled=True
        calls=[]
        state._engine=SimpleNamespace(_near_spec=('grid',),_steps=0,_capacity=4,dt=.01,
            _stage_grid_field=lambda window,n:calls.append((window,n)),step=lambda E:calls.append(tuple(E)),
            current=np.array([0.,0.,0.,0.,0.,0.,10.,0.,1.]),time=.01,execution_mode='checked')
        with self.assertRaises(InputError):state.step_grid_field(field,step_index=2)
        self.assertEqual(calls,[])
        state.step_grid_field(field,step_index=np.int64(1))
        self.assertIs(calls[0][0],field);self.assertEqual(calls[0][1],1)
        state._grid_stream_enabled=False
        with self.assertRaises(InputError):state.step_grid_field(field,step_index=1)

        from salmonpy.isolated_tddft import MolecularMPIController
        from salmonpy.errors import RuntimeFailure
        import tempfile,json,subprocess,sys
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);work=root/'work';work.mkdir()
            client=object.__new__(MolecularMPIController)
            client.directory=work;client.dt=.01;client.capacity=4;client.step_index=0
            client.decomposition=(1,2,1,1,1);client._identity='model-and-binary';client.closed=False
            self.assertEqual(client.clock['electronic_field_half_step'],1)
            client.observables=state.observables;commands=[];client._send=commands.append
            from unittest.mock import patch
            initial_clock = client.clock
            self.assertIsNone(initial_clock['drive_field_step'])
            initial_clock['molecular_step'] = 99
            self.assertEqual(client.clock['molecular_step'], 0)
            with patch('salmonpy.isolated_tddft._write_grid_packet',
                       side_effect=AssertionError('invalid step must not write a frame')):
                for index in (0, 2, True, 1.5):
                    with self.subTest(step_index=index):
                        with self.assertRaises(InputError):
                            client.step_grid_field(field, step_index=index)
                        self.assertEqual(client.step_index, 0)
                        self.assertEqual(commands, [])
                wrong_time = GridFieldSeries((-40.,) * 3, (80.,) * 3, [0., .02],
                    np.zeros((2, 2, 2, 2, 3)), np.zeros((2, 2, 2, 2, 3)), time_origin=.01)
                with self.assertRaises(InputError):
                    client.step_grid_field(wrong_time, step_index=1)
                for bad in (np.nan, np.inf, -np.inf):
                    with self.subTest(extra_E=bad):
                        with self.assertRaises(InputError):
                            client.step_grid_field(field, step_index=1, E_extra=[bad, 0., 0.])
                self.assertEqual(commands, [])
            client._status=lambda op:dict(status=35,step=0,updates=0)
            client._receive=lambda n:state.observables
            with self.assertRaises(RuntimeFailure):client.step_grid_field(field,step_index=1)
            self.assertEqual(commands,['GRID_E']);self.assertEqual(client.step_index,0)
            commands.clear();client._status=lambda op:dict(status=0,step=0,updates=0)
            client.step_grid_field(field,step_index=1)
            self.assertEqual(commands,['GRID_E','STEP_E 0.00000000000000000e+00 0.00000000000000000e+00 0.00000000000000000e+00'])
            self.assertEqual(client.clock['electronic_field_half_step'],3)
            self.assertEqual(client.clock['drive_H_half_steps'],[1,3])
            client._status=lambda op:dict(status=0,step=0,updates=3)
            self.assertEqual(client.grid_storage(),dict(first_frame=0,last_frame=2,resident_frames=3))
            self.assertEqual(commands[-1],'GRID_INFO_E')
            client._status=lambda op:dict(status=34,step=0,updates=0)
            with self.assertRaises(RuntimeFailure):client.grid_storage()
            packet=(work/'salmonpy-grid-frames.bin').read_bytes()
            np.testing.assert_array_equal(np.frombuffer(packet[:24],dtype=np.int32),[16909060,1,1,2,2,2])
            for rank in range(2):(work/f'isolated-state-{rank:08d}.bin').write_bytes(bytes([rank,17,23]))
            (work/'trace.data').write_text('saved prefix\n', encoding='utf-8')
            client._status=lambda op:dict(status=0,step=1,updates=1)
            archive=root/'saved';client.save_direct_checkpoint(archive)
            self.assertFalse((work/'isolated-state-00000000.bin').exists())
            restored=object.__new__(MolecularMPIController);restored.directory=root/'restored';restored.directory.mkdir()
            restored.dt=.01;restored.capacity=4;restored.step_index=0;restored.decomposition=client.decomposition
            restored._identity='wrong-model';calls=[];restored._send=calls.append
            restored._status=lambda op:dict(status=0,step=1,updates=0)
            restored._receive=lambda n:state.observables
            with self.assertRaises(InputError):restored.restore_direct_checkpoint(archive)
            self.assertEqual(calls,[])
            restored._identity=client._identity
            payload=archive/'isolated-state-00000001.bin';original=payload.read_bytes();payload.write_bytes(b'broken')
            with self.assertRaises(InputError):restored.restore_direct_checkpoint(archive)
            self.assertEqual(calls,[]);payload.write_bytes(original)
            manifest_path = archive/'manifest.json'
            saved_manifest = manifest_path.read_text(encoding='utf-8')
            import copy
            metadata = json.loads(saved_manifest)
            invalid_records = []
            for key, value in (('schema', 'unknown'), ('ranks', 3),
                               ('step', True), ('step', 5), ('streams', []),
                               ('decomposition', [1, 2, 1, 1]),
                               ('decomposition', [2, 1, 1, 1, 1]),
                               ('decomposition', [1, True, 1, 1, 1]),
                               ('decomposition', [1, 0, 1, 1, 1])):
                invalid = copy.deepcopy(metadata)
                invalid[key] = value
                invalid_records.append(invalid)
            invalid = copy.deepcopy(metadata)
            del invalid['files']['isolated-state-00000001.bin']
            invalid_records.append(invalid)
            invalid = copy.deepcopy(metadata)
            invalid['streams'] = {'../outside.data': '0'*64}
            invalid_records.append(invalid)
            for invalid in invalid_records:
                manifest_path.write_text(json.dumps(invalid), encoding='utf-8')
                with self.assertRaises(InputError):
                    restored.restore_direct_checkpoint(archive)
                self.assertEqual(calls, [])
                self.assertEqual(restored.step_index, 0)
                self.assertEqual(list(restored.directory.iterdir()), [])
            manifest_path.write_text(saved_manifest, encoding='utf-8')
            restored.restore_direct_checkpoint(archive)
            self.assertEqual(calls,['LOAD_E','RELEASE_E','OBSERVE_E'])
            self.assertEqual(restored.step_index,1)
            self.assertEqual((restored.directory/'trace.data').read_text(encoding='utf-8'),'saved prefix\n')
            # A fresh group with a different orbital layout must request direct repartition.
            restored.step_index=0;restored.decomposition=(1,1,1,1,1);calls.clear()
            restored.restore_direct_checkpoint(archive)
            self.assertEqual(calls,['REPARTITION_E','RELEASE_E','OBSERVE_E'])
        from salmonpy.isolated_tddft import _molecular_input_assets
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);saved=root/'saved';saved.mkdir()
            data=saved/'wfn.bin';data.write_bytes(b'saved-state reference')
            work=root/'work';work.mkdir();(work/'restart').symlink_to(saved,target_is_directory=True)
            expected=(('restart/wfn.bin',hashlib.sha256(data.read_bytes()).hexdigest()),)
            self.assertEqual(_molecular_input_assets(work),expected)
            data.write_bytes(b'changed state')
            self.assertNotEqual(_molecular_input_assets(work),expected)
            (saved/'cycle').symlink_to(work,target_is_directory=True)
            with self.assertRaisesRegex(InputError,'cyclic'):_molecular_input_assets(work)
        code="""import sys
from salmonpy.isolated_tddft import run_molecular_mpi
assert 'mpi4py.MPI' not in sys.modules
try: run_molecular_mpi(None,None,None,controller_rank=0,work_directory='.',decomposition=(1,1,1,1,1))
except ValueError: pass
else: raise AssertionError('missing caller MPI accepted')
assert 'mpi4py.MPI' not in sys.modules
"""
        run_source_python([sys.executable,'-c',code],check=True,capture_output=True,text=True)
