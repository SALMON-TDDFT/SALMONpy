from salmonpy.runtime import _hash
import tempfile
import unittest
import json
import os
from pathlib import Path
import numpy as np

class OutputTests(unittest.TestCase):
    def test_spin_dynamics_axes_units_and_owned_arrays(self):
        from salmonpy.outputs import read_spin_dynamics
        names=['Time','mag_x','mag_y','mag_z']+[
            'spin_curr_'+spin+'_'+direction for spin in ('0','x','y','z') for direction in ('x','y','z')]
        units=['fs']+['none']*3+['au']*12
        header='# '+' '.join(f'{i+1}:{n}[{u}]' for i,(n,u) in enumerate(zip(names,units)))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'spin.data'
            path.write_text(header+'\n'+' '.join(str(i) for i in range(16))+'\n', encoding='utf-8')
            result=read_spin_dynamics(path)
            self.assertEqual(result.time_unit,'fs')
            self.assertEqual(result.magnetization_unit,'none')
            self.assertEqual(result.current_unit,'au')
            np.testing.assert_array_equal(result.magnetization,[[1,2,3]])
            self.assertEqual(result.pauli_current.shape,(1,4,3))
            self.assertEqual(result.spin_current.shape,(1,3,3))
            self.assertEqual(result.spin_current[0,1,2],12)
            self.assertEqual(result.pauli_current[0,0,0],4)
            with self.assertRaises(ValueError):result.spin_current[0,0,0]=0
            from salmonpy.examples.outputs_roundtrip import save_spin_arrays
            rt=Path(tmp)/'rt.data'
            rt.write_text('# 1:Time[fs] 2:Jm_x[au] 3:Jm_y[au] 4:Jm_z[au]\n0.1 2 -3 4\n', encoding='utf-8')
            archive=save_spin_arrays(rt,path,Path(tmp)/'archive')
            np.testing.assert_array_equal(archive.array('charge_current'),[[-2,3,-4]])
            np.testing.assert_array_equal(archive.array('time_current'),[.1])
            np.testing.assert_array_equal(archive.array('time_spin'),[0])
            self.assertEqual(archive.array('spin_current').shape,(1,3,3))
            # Column labels, not physical column positions, define the spin/flow axes.
            order = list(reversed(range(16)))
            reordered_header = '# '+' '.join(
                f'{i+1}:{names[index]}[{units[index]}]' for i, index in enumerate(order))
            expected = np.arange(16., dtype=float)
            expected[0] = .2  # A resumed observation need not start at zero.
            path.write_text(reordered_header+'\n'+' '.join(str(expected[i]) for i in order)+'\n',
                            encoding='utf-8')
            resumed = read_spin_dynamics(path)
            np.testing.assert_array_equal(resumed.time, [.2])
            np.testing.assert_array_equal(resumed.magnetization, [[1., 2., 3.]])
            np.testing.assert_array_equal(resumed.pauli_current, np.arange(4., 16.).reshape(1, 4, 3))
            self.assertEqual(resumed.spin_current[0, 2, 0], 13.)
            self.assertEqual(resumed.time_unit, 'fs')
            self.assertEqual(resumed.magnetization_unit, 'none')
            self.assertEqual(resumed.current_unit, 'au')
            inconsistent = header.replace('mag_y[none]', 'mag_y[mu_B]')
            path.write_text(inconsistent+'\n'+' '.join(map(str, expected))+'\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'units'):
                read_spin_dynamics(path)
            path.write_text(header.replace('spin_curr_z_z','other')+'\n'+' '.join(str(i) for i in range(16))+'\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'spin dynamics columns'):read_spin_dynamics(path)

    def test_restart_table_segments(self):
        from salmonpy.analysis import read_table, spectrum
        from salmonpy.outputs import read_spin_dynamics
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp)/name for name in ('before.data', 'after.data'))
            header = '# 1:Time[au] 2:Jm_x[au]\n'
            a.write_text(header+'0 1\n1 2\n', encoding='utf-8')
            b.write_text(header+'1 2\n2 3\n4 5\n', encoding='utf-8')
            result = read_table([a, b])
            np.testing.assert_array_equal(result.values, [[0,1],[1,2],[2,3],[4,5]])
            self.assertFalse(result.values.flags.writeable)
            self.assertIn(str(b.resolve()), result.source)
            # Reading keeps missing observations; Fourier analysis must not hide them.
            with self.assertRaisesRegex(ValueError, 'uniform'):
                spectrum(result.column('Time'), result.column('Jm_x'), window='none')
            b.write_text(header+'1 2\n2 3\n3 4\n', encoding='utf-8')
            contiguous = read_table([a, b])
            expected = spectrum(np.arange(4.), np.arange(1., 5.), window='none')
            observed = spectrum(contiguous.column('Time'), contiguous.column('Jm_x'), window='none')
            np.testing.assert_array_equal(observed.values, expected.values)
            for text in ('1 9\n2 3\n', '0.5 1\n2 3\n', '2 3\n1 2\n'):
                b.write_text(header+text, encoding='utf-8')
                with self.assertRaises(ValueError): read_table([a,b])
            b.write_text(header.replace('Time[au]', 'Time[fs]')+'2 3\n', encoding='utf-8')
            with self.assertRaises(ValueError): read_table([a,b])
            with self.assertRaises(ValueError): read_table([])
            # Many short restart segments must incur just one final array join.
            from unittest.mock import patch
            parts = []
            for i in range(12):
                part = Path(tmp)/f'part-{i}.data'
                part.write_text(header+f'{i} {i+1}\n', encoding='utf-8')
                parts.append(part)
            concatenate = np.concatenate
            with patch('salmonpy.analysis.np.concatenate', wraps=concatenate) as join:
                joined = read_table(parts)
                self.assertEqual(join.call_count, 1)
            np.testing.assert_array_equal(joined.column('Time'), np.arange(12))
            # Overlap may span several earlier segments, not just the last file.
            parts[-1].write_text(header+'9 10\n10 11\n11 12\n12 13\n', encoding='utf-8')
            np.testing.assert_array_equal(read_table(parts).column('Time'), np.arange(13))
            names = ['Time','mag_x','mag_y','mag_z']+[
                'spin_curr_'+s+'_'+d for s in ('0','x','y','z') for d in ('x','y','z')]
            header = '# '+' '.join(f'{i+1}:{n}[au]' for i,n in enumerate(names))+'\n'
            a.write_text(header+' '.join(map(str,range(16)))+'\n', encoding='utf-8')
            b.write_text(header+' '.join(map(str,range(16)))+'\n'+'1 '+' '.join(map(str,range(1,16)))+'\n', encoding='utf-8')
            np.testing.assert_array_equal(read_spin_dynamics([a,b]).time,[0,1])

    def test_roundtrip_and_no_overwrite(self):
        from salmonpy.outputs import save_arrays, OutputArchive
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'result'
            save_arrays(dest,{'time':np.arange(3.),'rho':np.eye(2,dtype=complex)},metadata={'units':{'time':'a.u.','rho':'dimensionless'}})
            archive=OutputArchive.open(dest)
            np.testing.assert_array_equal(archive.array('rho'),np.eye(2))
            self.assertEqual(archive.metadata['units']['time'],'a.u.')
            from unittest.mock import patch
            from salmonpy.outputs import _write_archive
            original_open = Path.open

            def cp1252_open(path, mode='r', *args, **kwargs):
                if ('b' not in mode and len(args) < 2
                        and kwargs.get('encoding') in (None, 'locale')):
                    kwargs['encoding'] = 'cp1252'
                return original_open(path, mode, *args, **kwargs)

            with patch.object(Path, 'open', cp1252_open):
                japanese = _write_archive(
                    Path(tmp)/'日本語の結果', {'time': np.arange(3.)},
                    {'label': '日本語の物質'}, input_text='! 日本語の入力説明\n',
                )
                self.assertEqual((japanese.directory/'input.inp').read_bytes(),
                                 ('! 日本語の入力説明'+os.linesep).encode('utf-8'))
                manifest_path = japanese.directory/'manifest.json'
                manifest = json.loads(manifest_path.read_bytes())
                manifest_path.write_bytes(json.dumps(manifest, ensure_ascii=False).encode('utf-8'))
                reread = OutputArchive.open(japanese.directory)
                self.assertEqual(reread.metadata['label'], '日本語の物質')
                np.testing.assert_array_equal(reread.array('time'), np.arange(3.))
                manifest_path.write_bytes(b'\xff\xfeinvalid UTF-8')
                with self.assertRaises(UnicodeDecodeError):
                    OutputArchive.open(japanese.directory)
            with self.assertRaises(FileExistsError): save_arrays(dest,{'x':[1]},metadata={})
            with (dest/'arrays.npz').open('ab') as f:f.write(b'changed')
            with self.assertRaisesRegex(ValueError,'checksum'): OutputArchive.open(dest)

    def test_batch_archive(self):
        from salmonpy.crystal import respond
        from salmonpy.fields import FieldSamples
        from salmonpy.outputs import OutputArchive
        class Initial:
            backend='archive-fixture'
            def new_state(self,dt,time0,initial_A):
                class State:
                    time=time0
                    current=np.zeros(3)
                    def step(self,A):self.time+=dt;return A.copy()
                return State()
        with tempfile.TemporaryDirectory() as tmp:
            drive=FieldSamples([0.,.1],[[0,0,0],[1,2,3]],'A')
            dest=Path(tmp)/'run';result=respond(Initial(),drive,output_directory=dest, execution_mode='checked')
            archive=OutputArchive.open(dest)
            np.testing.assert_array_equal(archive.array('A'),drive.values)
            np.testing.assert_array_equal(archive.array('current'),result.current)
            self.assertEqual(archive.metadata['timing']['outputs']['j']['at_t0'],'physical')
            self.assertEqual(result.output_directory,str(dest.resolve()))

    def test_generated_native_files_only(self):
        from salmonpy.outputs import _write_archive
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'worker';source.mkdir()
            (source/'data_for_restart').mkdir()
            (source/'data_for_restart/wfn.bin').write_bytes(b'initial state')
            (source/'input').write_text('old', encoding='utf-8')
            excluded={str(p.relative_to(source)):_hash(p) for p in source.rglob('*') if p.is_file()}
            (source/'input').write_text('updated', encoding='utf-8')
            (source/'current.data').write_text('# 1:Time[a.u.] 2:J[a.u.]\n0 1\n', encoding='utf-8')
            archive=_write_archive(root/'saved',{'time':[0.]},{},native_source=source,initial_hashes=excluded)
            self.assertFalse((archive.directory/'native/data_for_restart/wfn.bin').exists())
            self.assertEqual((archive.directory/'native/input').read_text(encoding='utf-8'),'updated')
            self.assertEqual(archive.table('native/current.data').units,('a.u.','a.u.'))
            with self.assertRaises(ValueError):archive.table('../elsewhere')

    def test_cube_axes_and_scalar_order(self):
        from salmonpy.outputs import read_cube
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'density.cube'
            p.write_text('Electron Density\nAll values here are in a.u.\n1 1 2 3\n2 .5 0 0\n2 .1 .6 0\n2 0 0 .7\n14 14 0 0 0\n0 1 2 3 4 5 6 7\n', encoding='utf-8')
            grid=read_cube(p)
            self.assertEqual(grid.values[1,0,1],5)
            np.testing.assert_array_equal(grid.axes[1],[.1,.6,0])
            np.testing.assert_array_equal(grid.origin,[1,2,3])
            self.assertEqual(grid.unit_note,'All values here are in a.u.')
            p.write_text(p.read_text(encoding='utf-8')+'8\n', encoding='utf-8')
            with self.assertRaises(ValueError):read_cube(p)

    def test_identical_preexisting_output_is_not_discarded(self):
        from salmonpy.outputs import _write_archive
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'worker';source.mkdir()
            p=source/'Si_rt.data';p.write_text('# 1:Time[a.u.]\n0\n', encoding='utf-8')
            archive=_write_archive(root/'saved',{'time':[0.]},{},native_source=source,initial_hashes={p.name:_hash(p)})
            self.assertEqual((archive.directory/'native'/p.name).read_bytes(),p.read_bytes())

    def test_failed_finish_retains_native_outputs_after_close(self):
        from unittest.mock import Mock,patch
        from types import SimpleNamespace
        from salmonpy.tddft import TDDFTState
        import shutil
        state=TDDFTState.__new__(TDDFTState)
        state._closed=False;state._execution_mode="checked";state._dt=.1;state._steps=0;state._history=[];state._curr_history=[]
        state._A0=np.zeros(3);state._J0=np.zeros(3);state._initial_hashes={};state._threads=1;state._input='input'
        state._executable=SimpleNamespace(sha256='0'*64);state._reader=None
        state._owner=tempfile.TemporaryDirectory()
        from salmonpy.tddft import _WorkingDirectory
        state._work=_WorkingDirectory();state._retain_outputs=False
        work=Path(state._work.name);(work/'run').mkdir();(work/'run/current.data').write_text('valuable result', encoding='utf-8')
        state._proc=Mock();state._proc.poll.return_value=0;state._proc.returncode=0;state._proc.stdin=None
        try:
            with tempfile.TemporaryDirectory() as tmp,patch('salmonpy.outputs._write_archive',side_effect=OSError('disk full')):
                with self.assertRaisesRegex(RuntimeError,'retained') as caught: state.finish(Path(tmp)/'output')
            state.close()
            self.assertEqual((work/'run/current.data').read_text(encoding='utf-8'),'valuable result')
            self.assertEqual(Path(caught.exception.recovery_directory),work)
        finally:shutil.rmtree(work,ignore_errors=True)

    def test_decomposed_current_blocks(self):
        from salmonpy.outputs import read_decomposed_current
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bands.data'
            p.write_text('# 1:ik[none] 2:ib[none] 3:is[none] 4:curr_decomp_x[a.u.] 5:curr_decomp_y[a.u.] 6:curr_decomp_z[a.u.]\n1\n1 1 1 1 2 3\n1 2 1 4 5 6\n8\n1 1 1 7 8 9\n1 2 1 10 11 12\n', encoding='utf-8')
            data=read_decomposed_current(p)
            np.testing.assert_array_equal(data.step,[1,8])
            self.assertEqual(data.step.dtype.kind,'i')
            self.assertEqual(data.indices.dtype.kind,'i')
            np.testing.assert_array_equal(data.indices,[[1,1,1],[1,2,1]])
            np.testing.assert_array_equal(data.current.sum(axis=1),[[5,7,9],[17,19,21]])
            self.assertEqual(data.units,('a.u.',)*3)

    def test_interrupted_finish_retains_native_outputs(self):
        from unittest.mock import Mock,patch
        from types import SimpleNamespace
        from salmonpy.tddft import TDDFTState
        import shutil
        state=TDDFTState.__new__(TDDFTState)
        state._closed=False;state._execution_mode="checked";state._dt=.1;state._steps=0;state._history=[];state._curr_history=[]
        state._A0=np.zeros(3);state._J0=np.zeros(3);state._initial_hashes={};state._threads=1;state._input='input'
        state._executable=SimpleNamespace(sha256='0'*64);state._reader=None
        state._owner=tempfile.TemporaryDirectory()
        from salmonpy.tddft import _WorkingDirectory
        state._work=_WorkingDirectory();state._retain_outputs=False
        work=Path(state._work.name);(work/'run').mkdir();(work/'run/current.data').write_text('valuable result', encoding='utf-8')
        state._proc=Mock();state._proc.poll.return_value=0;state._proc.returncode=0;state._proc.stdin=None
        try:
            with tempfile.TemporaryDirectory() as tmp,patch('salmonpy.outputs._write_archive',side_effect=KeyboardInterrupt()):
                with self.assertRaises(KeyboardInterrupt) as caught: state.finish(Path(tmp)/'output')
            state.close()
            self.assertEqual((work/'run/current.data').read_text(encoding='utf-8'),'valuable result')
            self.assertEqual(Path(caught.exception.recovery_directory),work)
        finally:shutil.rmtree(work,ignore_errors=True)

    def test_reject_missing_duplicate_and_inconsistent_array_index(self):
        import json
        from salmonpy.outputs import save_arrays, OutputArchive
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'result'
            save_arrays(dest,{'J':np.arange(3.)},metadata={})
            path=dest/'manifest.json'
            original=json.loads(path.read_text(encoding='utf-8'))
            import copy
            cases=[]
            for kind in ('missing','duplicate','shape','dtype','name','schema','path','checksum'):
                bad=copy.deepcopy(original)
                if kind=='schema':
                    bad['schema']='salmonpy.outputs/999'
                if kind=='path':
                    bad['files'][0]['path']='../outside.npz'
                if kind=='checksum':
                    bad['files'][0]['sha256']='invalid'
                if kind=='missing': bad['files']=[]
                if kind=='duplicate': bad['files']*=2
                if kind=='shape': bad['arrays']['J']['shape']=[4]
                if kind=='dtype': bad['arrays']['J']['dtype']='int64'
                if kind=='name': bad['arrays']['other']=bad['arrays'].pop('J')
                cases.append(bad)
            for bad in cases:
                path.write_text(json.dumps(bad), encoding='utf-8')
                for verify in (True,False):
                    with self.subTest(manifest=bad,verify=verify),self.assertRaises(ValueError):
                        OutputArchive.open(dest,verify=verify)
            path.write_text(json.dumps(original), encoding='utf-8')
            np.testing.assert_array_equal(OutputArchive.open(dest).array('J'),np.arange(3.))
            import hashlib
            arrays_path = dest / 'arrays.npz'
            original_bytes = arrays_path.read_bytes()
            for value in (np.nan, np.inf):
                np.savez(arrays_path, J=np.array([value, 1., 2.]))
                manifest = copy.deepcopy(original)
                manifest['files'][0]['sha256'] = hashlib.sha256(arrays_path.read_bytes()).hexdigest()
                path.write_text(json.dumps(manifest), encoding='utf-8')
                for verify in (True, False):
                    with self.subTest(value=value, verify=verify), self.assertRaises(ValueError):
                        OutputArchive.open(dest, verify=verify)
            arrays_path.write_bytes(original_bytes)
            path.write_text(json.dumps(original), encoding='utf-8')
            np.testing.assert_array_equal(OutputArchive.open(dest).array('J'), np.arange(3.))


class ResearchRecordTests(unittest.TestCase):
    def test_linked_evidence_roundtrip_and_corruption(self):
        from salmonpy.outputs import save_research_record, read_research_record
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence = root / 'current.data'
            evidence.write_text('0 0\n1 0.2\n', encoding='utf-8')
            source = {'id': 'sample-si', 'structure': {'source': 'ASE'}}
            path = root / 'record.json'
            result = save_research_record(
                path, material=source, conditions={'dt': {'value': 0.02, 'unit': 'au'}},
                results={'current': {'artifact': 'current', 'unit': 'au'}},
                convergence={'status': 'not-assessed', 'reason': 'short connection test'},
                cost={'elapsed_seconds': None}, outcome='completed',
                artifacts={'current': evidence},
            )
            source['structure']['source'] = 'changed'
            self.assertEqual(result['material']['structure']['source'], 'ASE')
            self.assertIsNone(result['cost']['elapsed_seconds'])
            self.assertIsNone(result['scientific_assessment'])
            self.assertEqual(result['artifacts']['current']['path'], 'current.data')
            self.assertEqual(read_research_record(path), result)
            with self.assertRaises(FileExistsError):
                save_research_record(path, material={"id": "sample"}, conditions={}, results={},
                                     convergence={}, cost={}, outcome='failed')
            import copy
            original_bytes = path.read_bytes()
            for mutation in ('schema', 'outcome', 'conditions', 'material', 'nonfinite', 'absolute-artifact'):
                malformed = copy.deepcopy(result)
                if mutation == 'schema':
                    malformed['schema'] = 'salmonpy.research-record/999'
                elif mutation == 'outcome':
                    malformed['outcome'] = 'scientifically-validated'
                elif mutation == 'conditions':
                    del malformed['conditions']
                elif mutation == 'material':
                    malformed['material']['id'] = ''
                elif mutation == 'nonfinite':
                    malformed['cost']['elapsed_seconds'] = float('nan')
                else:
                    malformed['artifacts']['current']['path'] = str(evidence.resolve())
                path.write_text(json.dumps(malformed), encoding='utf-8')
                with self.subTest(mutation=mutation), self.assertRaises(InputError):
                    read_research_record(path, verify=False)
            path.write_bytes(original_bytes)
            with self.assertRaisesRegex(InputError, 'checksum'):
                read_research_record(path, manifest_sha256='0' * 64)
            evidence.write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(InputError, 'checksum'):
                read_research_record(path)
            self.assertEqual(read_research_record(path, verify=False)['outcome'], 'completed')

    def test_bad_metadata_leaves_no_file(self):
        from salmonpy.outputs import save_research_record
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'record.json'
            for outcome, cost in [('success-certified', {}), ('completed', {'seconds': float('nan')})]:
                with self.assertRaises(InputError):
                    save_research_record(path, material={"id": "sample"}, conditions={}, results={},
                                         convergence={}, cost=cost, outcome=outcome)
                self.assertFalse(path.exists())

class ArchiveResearchTests(unittest.TestCase):
    def test_archive_collects_units_and_recorded_evidence_without_changing_arrays(self):
        from salmonpy.outputs import save_arrays, save_research_record, read_research_record
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            current = np.array([[0., 0., 0.], [1., 2., 3.]])
            archive = save_arrays(root / 'response', {'current': current}, metadata={
                'backend': 'synthetic-TDDFT', 'dt': 0.02, 'steps': 1,
                'units': {'current': 'electric charge-current density, au'},
                'diagnostics': {'scope': 'not evaluated'}})
            before = {p.name: p.read_bytes() for p in archive.directory.iterdir()}
            data = archive.research_record_data(report_directory=root / 'unused-diagnostics')
            array = data['results']['arrays']['current']
            self.assertEqual(array['shape'], [2, 3])
            self.assertEqual(array['unit'], 'electric charge-current density, au')
            self.assertEqual(data['convergence']['status'], 'not-assessed')
            self.assertIsNone(data['cost']['elapsed_seconds'])
            save_research_record(root / 'research.json', material={'id': 'model'}, **data)
            self.assertEqual(read_research_record(root / 'research.json')['conditions']['dt'], 0.02)
            self.assertEqual(before, {p.name: p.read_bytes() for p in archive.directory.iterdir()})
            np.testing.assert_array_equal(archive.array('current'), current)
            self.assertFalse((root / 'unused-diagnostics').exists())
            archive.metadata['dt'] = 999
            self.assertEqual(archive.research_record_data()['conditions']['dt'], 0.02)
            (archive.directory / 'arrays.npz').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                archive.research_record_data()

    def test_tddft_finish_archive_exports_to_batch_without_sign_or_time_change(self):
        from types import SimpleNamespace
        from salmonpy.tddft import TDDFTState
        from salmonpy.outputs import read_research_record
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'worker'
            (work / 'run').mkdir(parents=True)
            owner = root / 'owner'
            owner.mkdir()
            state = TDDFTState.__new__(TDDFTState)
            state._closed = False
            state._execution_mode = 'checked'
            state._dt = 0.02
            state._steps = 1
            state._history = [np.array([0.1, 0.2, 0.3])]
            state._curr_history = [np.array([1., 2., 3.])]
            state._A0 = np.zeros(3)
            state._J0 = np.zeros(3)
            state._initial_hashes = {}
            state._threads = 1
            state._input = "&calculation theory='tddft_pulse' /\n"
            state._executable = SimpleNamespace(sha256='0' * 64)
            state._work = SimpleNamespace(name=str(work))
            state._owner = SimpleNamespace(name=str(owner))
            state._stop = lambda **kwargs: 0
            state.close = lambda: setattr(state, '_closed', True)
            archive = state.finish(root / 'archive')
            np.testing.assert_array_equal(archive.array('time'), [0., 0.02])
            np.testing.assert_array_equal(archive.array('current'), [[0., 0., 0.], [-1., -2., -3.]])
            data = archive.research_record_data()
            self.assertEqual(data['results']['arrays']['current']['unit'], archive.metadata['units']['current'])
            self.assertIn('file:input.inp', data['artifacts'])
            import importlib.util
            if importlib.util.find_spec('ase') is not None:
                from ase import Atoms
                from salmonpy.structure import StructureInput
                from salmonpy.preparation import prepare_structure_batch, run_structure_batch
                inputs = prepare_structure_batch({'response': {'material_id': 'synthetic-crystal',
                    'structure': StructureInput.from_atoms(Atoms('He')),
                    'conditions': {'purpose': 'archive reuse'}}}, root / 'inputs')
                result = run_structure_batch(inputs, root / 'batch', runner=lambda *a, **kw: archive)
                record = read_research_record(root / 'batch' / result['items'][0]['record'])
                self.assertEqual(record['outcome'], 'completed')
                self.assertEqual(record['conditions']['recorded']['dt'], 0.02)
                self.assertEqual(record['convergence']['status'], 'not-assessed')
                np.testing.assert_array_equal(archive.array('current'), [[0., 0., 0.], [-1., -2., -3.]])
