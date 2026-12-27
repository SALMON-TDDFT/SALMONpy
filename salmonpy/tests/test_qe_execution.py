"""Mocked QE stage integration. Synthetic logs/matrices, not physical phonons."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import subprocess
import numpy as np

try:
    from ase.io import read
except ImportError:
    read = None

import test_qe_phonons as preparation_tests


@unittest.skipIf(read is None, 'optional ASE dependency')
class QEExecutionTests(unittest.TestCase):
    def setUp(self):
        # Model the serial driver only inside the mocked QE execution module.
        # Other tests may have initialized MPI in this same Python process.
        from salmonpy import _qe_execution
        self.modules = {}
        self.environ = {}
        driver = patch.multiple(
            _qe_execution,
            sys=SimpleNamespace(modules=self.modules),
            os=SimpleNamespace(environ=self.environ, access=os.access, X_OK=os.X_OK),
        )
        driver.start()
        self.addCleanup(driver.stop)

    def prepare(self, root):
        from salmonpy.qe_phonons import plan_qe_phonons
        arguments = preparation_tests.QEPhononPlanTests().arguments(root)
        plan_qe_phonons(**arguments)
        programs = {}
        for name in ('pw','ph','q2r'):
            path=root/name
            path.write_text('# synthetic executable identity; never executed\n', encoding='utf-8')
            path.chmod(0o700)
            programs[name]=path
        return dict(plan=root/'plan', **programs,
                    executable_sha256={key:hashlib.sha256(value.read_bytes()).hexdigest() for key,value in programs.items()},
                    launcher=[],threads=1,timeout=10,directory=root/'run')

    def fake(self, *, failure=None, rounded_cell=False):
        def run(command, *, cwd, env, stdout, stderr, timeout, check):
            root=Path(cwd)
            name=command[-1]
            text='Program PWSCF v.7.5 starts\nconvergence has been achieved\nJOB DONE.\n'
            if name == 'relax.in':
                # ASE parses the initial and final atomic coordinates from a
                # minimal synthetic PW output in the documented output format.
                from ase.io.espresso import units
                atoms=read(root/'structure.extxyz')
                cell=np.asarray(atoms.cell)
                text='Program PWSCF v.7.5 starts\n'
                alat = np.linalg.norm(cell[0])/units['Bohr'] if rounded_cell else 1.
                text+='number of atoms/cell = 2\nnumber of atomic types = 1\n'
                text+=f'celldm(1)= {alat:.6f}\n'
                text+='crystal axes: (cart. coord. in units of alat)\n'
                digits = 6 if rounded_cell else 12
                for i,row in enumerate(cell/(units['Bohr']*alat)):
                    text+=f' a({i+1}) = ( {row[0]:.{digits}f} {row[1]:.{digits}f} {row[2]:.{digits}f} )\n'
                text+='positions (alat units)\n'
                for i,p in enumerate(atoms.positions/units['Bohr']):
                    text+=f' {i+1} Si tau( {i+1}) = ( {p[0]:.12f} {p[1]:.12f} {p[2]:.12f} )\n'
                text+='ATOMIC_POSITIONS (angstrom)\n'
                for p in atoms.positions + [.01,0,0]:
                    text+=f'Si {p[0]:.12f} {p[1]:.12f} {p[2]:.12f}\n'
                text+='\nconvergence has been achieved\nbfgs converged in 2 scf cycles\nJOB DONE.\n'
                import xml.etree.ElementTree as ET
                xml = ET.Element('espresso', Units='Hartree atomic units')
                structure = ET.SubElement(ET.SubElement(xml, 'output'), 'atomic_structure', nat='2')
                positions = ET.SubElement(structure, 'atomic_positions')
                for index, position in enumerate((atoms.positions+[.01, 0, 0])/units['Bohr']):
                    ET.SubElement(positions, 'atom', name='Si', index=str(index+1)).text = ' '.join(map(str, position))
                lattice = ET.SubElement(structure, 'cell')
                for index, vector in enumerate(cell/units['Bohr']):
                    ET.SubElement(lattice, 'a'+str(index+1)).text = ' '.join(map(str, vector))
                saved = root/'scratch/phonons.save/data-file-schema.xml'
                saved.parent.mkdir(parents=True, exist_ok=True)
                ET.ElementTree(xml).write(saved, encoding='utf-8')
            elif name == 'ph.in':
                (root/'dyn1').write_text('q = ( 0.0 0.0 0.0 )\nDielectric Tensor:\noriginal Born data\n', encoding='utf-8')
                text='Program PHONON v.7.5 starts\nJOB DONE.\n'
            elif name == 'ph_gamma_no_born.in':
                (root/'gamma-no-born').write_text('q = ( 0.0 0.0 0.0 )\nbare synthetic matrix\n', encoding='utf-8')
                text='Program PHONON v.7.5 starts\nJOB DONE.\n'
            elif name == 'q2r.in':
                self.assertIn('bare synthetic matrix',(root/'dyn1').read_text(encoding='utf-8'))
                self.assertIn('original Born data',(root/'gamma-original.dyn').read_text(encoding='utf-8'))
                (root/'force_constants.fc').write_text('synthetic force constants; not physical\n', encoding='utf-8')
                text='Program Q2R v.7.5 starts\nJOB DONE.\n'
            stdout.write(text.encode())
            return subprocess.CompletedProcess(command, 2 if failure == name else 0)
        return run

    def test_relaxed_geometry_and_gamma_preservation(self):
        from salmonpy.qe_phonons import run_qe_phonons, verify_qe_phonon_plan
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=self.prepare(root)
            plan_file = root/'plan/plan.json'
            plan_file.write_bytes(plan_file.read_bytes()+b'\n  ')
            args['plan']=verify_qe_phonon_plan(root/'plan')
            before={p.name:p.read_bytes() for p in (root/'plan').iterdir() if p.is_file()}
            with patch('subprocess.run',side_effect=self.fake()):
                result=run_qe_phonons(**args)
            original=read(root/'plan/structure.extxyz')
            scf=read(root/'run/scf.in',format='espresso-in')
            np.testing.assert_allclose(scf.positions,original.positions+[.01,0,0],atol=1e-10)
            np.testing.assert_allclose(result.atoms.positions,scf.positions,atol=1e-10)
            self.assertEqual(result.report['status'],'q2r-completed-not-frequency-validated')
            self.assertEqual(result.report['frequency_validation'],'pending')
            self.assertEqual((root/'run/source-plan.json').read_bytes(), (root/'plan/plan.json').read_bytes())
            self.assertEqual([s['name'] for s in result.report['stages']],['relax','scf','ph','gamma','q2r'])
            self.assertTrue(all(s['version']=='7.5' for s in result.report['stages']))
            self.assertEqual(before,{p.name:p.read_bytes() for p in (root/'plan').iterdir() if p.is_file()})

    def test_rounded_stdout_uses_exact_fixed_cell_from_xml(self):
        from salmonpy.qe_phonons import run_qe_phonons
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.prepare(root)
            with patch('subprocess.run', side_effect=self.fake(rounded_cell=True)):
                result = run_qe_phonons(**args)
            original = read(root/'plan/structure.extxyz')
            np.testing.assert_array_equal(result.atoms.cell.array, original.cell.array)
            np.testing.assert_allclose(result.atoms.positions, original.positions+[.01, 0, 0], atol=1e-12)
            self.assertTrue((result.directory/'relaxed-structure.xml').is_file())
            self.assertEqual(result.report['relaxed_qe_xml_sha256'], hashlib.sha256(
                (result.directory/'relaxed-structure.xml').read_bytes()).hexdigest())

    def test_changed_or_malformed_xml_rejects_before_scf(self):
        from salmonpy.qe_phonons import run_qe_phonons
        from salmonpy.errors import RuntimeFailure
        import xml.etree.ElementTree as ET
        for failure in ('cell', 'units', 'species', 'nonfinite'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = self.prepare(root)
                normal = self.fake()
                def modify(command, **kwargs):
                    result = normal(command, **kwargs)
                    if command[-1] == 'relax.in':
                        path = Path(kwargs['cwd'])/'scratch/phonons.save/data-file-schema.xml'
                        tree = ET.parse(path)
                        if failure == 'cell':
                            tree.getroot().find('output/atomic_structure/cell/a1').text = '100 0 0'
                        elif failure == 'units':
                            tree.getroot().set('Units', 'angstrom')
                        elif failure == 'species':
                            tree.getroot().find('output/atomic_structure/atomic_positions/atom').set('name', 'C')
                        else:
                            tree.getroot().find('output/atomic_structure/atomic_positions/atom').text = 'nan 0 0'
                        tree.write(path, encoding='utf-8')
                    return result
                with patch('subprocess.run', side_effect=modify) as process:
                    with self.assertRaises(RuntimeFailure):
                        run_qe_phonons(**args)
                    self.assertEqual(process.call_count, 1)
                self.assertFalse((root/'run/scf.out').exists())

    def test_failed_stage_retained_and_later_stages_not_run(self):
        from salmonpy.qe_phonons import run_qe_phonons
        from salmonpy.errors import RuntimeFailure
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=self.prepare(root)
            with patch('subprocess.run',side_effect=self.fake(failure='ph.in')) as runner:
                with self.assertRaises(RuntimeFailure) as caught:
                    run_qe_phonons(**args)
            self.assertEqual(runner.call_count,3)
            self.assertEqual(caught.exception.directory,root/'run')
            self.assertTrue((root/'run/ph.out').is_file())
            self.assertFalse((root/'run/gamma.out').exists())
            import json
            self.assertEqual(json.loads((root/'run/run.json').read_text(encoding='utf-8'))['status'],'failed')

    def test_bad_binary_and_nested_MPI_start_nothing(self):
        from salmonpy.qe_phonons import run_qe_phonons
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=self.prepare(root)
            original=args['executable_sha256']['pw']
            args['executable_sha256']['pw']='0'*64
            with patch('subprocess.run') as runner:
                with self.assertRaisesRegex(InputError, 'validated executable SHA256'):
                    run_qe_phonons(**args)
                args['executable_sha256']['pw']=original
                with patch.dict(self.environ, {'OMPI_COMM_WORLD_RANK': '0'}):
                    with self.assertRaisesRegex(InputError, 'serial driver'):
                        run_qe_phonons(**args)
                mpi = SimpleNamespace(Is_initialized=lambda: True, Is_finalized=lambda: False)
                with patch.dict(self.modules, {'mpi4py.MPI': mpi}):
                    with self.assertRaisesRegex(InputError, 'serial driver'):
                        run_qe_phonons(**args)
                runner.assert_not_called()
            self.assertFalse((root/'run').exists())

    def test_zero_exit_unconverged_and_timeout_preserve_outputs(self):
        from salmonpy.qe_phonons import run_qe_phonons
        from salmonpy.errors import RuntimeFailure
        for mode in ('unconverged','phonon-unconverged','timeout','bad-gamma'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                args=self.prepare(root)
                normal=self.fake()
                def run(command, **kwargs):
                    result=normal(command, **kwargs)
                    if mode == 'unconverged' and command[-1] == 'relax.in':
                        kwargs['stdout'].seek(0)
                        kwargs['stdout'].truncate()
                        kwargs['stdout'].write(b'JOB DONE.\n')
                    if mode == 'phonon-unconverged' and command[-1] == 'ph.in':
                        kwargs['stdout'].seek(0)
                        kwargs['stdout'].truncate()
                        kwargs['stdout'].write(b'convergence NOT achieved\nJOB DONE.\n')
                    if mode == 'timeout':
                        raise subprocess.TimeoutExpired(command,10)
                    if mode == 'bad-gamma' and command[-1] == 'ph_gamma_no_born.in':
                        (Path(kwargs['cwd'])/'gamma-no-born').write_text('q = ( 0.5 0 0 )\n', encoding='utf-8')
                    return result
                with patch('subprocess.run',side_effect=run) as runner:
                    with self.assertRaises(RuntimeFailure):
                        run_qe_phonons(**args)
                self.assertEqual(runner.call_count,4 if mode == 'bad-gamma' else (3 if mode == 'phonon-unconverged' else 1))
                self.assertFalse((root/'run/force_constants.fc').exists())


class ThermalJobExamples(unittest.TestCase):
    def test_export_and_explicit_qe_config_dispatch(self):
        import json
        from salmonpy.examples.qe_phonon_run import run_from_file, main
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'run.json'
            with patch('sys.argv', ['qe_phonon_run', '--write-input', str(path)]), patch('subprocess.run') as process:
                with self.assertRaises(SystemExit) as exit_status:
                    main()
                self.assertEqual(exit_status.exception.code, 0)
                process.assert_not_called()
            config = json.loads(path.read_text(encoding='utf-8'))
            config['plan_directory'] = 'prepared'
            config['manifest_sha256'] = 'a'*64
            config['executables'] = {name: {'path': 'bin/'+name, 'sha256': 'b'*64} for name in ('pw', 'ph', 'q2r')}
            config['launcher'] = ['srun', '--ntasks', '2']
            path.write_text(json.dumps(config), encoding='utf-8')
            with patch('salmonpy.qe_phonons.run_qe_phonons', return_value='explicit-result') as execute:
                self.assertEqual(run_from_file(path, root/'new-output'), 'explicit-result')
                args, kwargs = execute.call_args
                self.assertEqual(args, ((root/'prepared').resolve(),))
                self.assertEqual(kwargs['pw'], (root/'bin/pw').resolve())
                self.assertEqual(kwargs['launcher'], ['srun', '--ntasks', '2'])
                self.assertEqual(kwargs['manifest_sha256'], 'a'*64)
                self.assertEqual(kwargs['directory'], root/'new-output')
                config['unexpected'] = True
                path.write_text(json.dumps(config), encoding='utf-8')
                execute.reset_mock()
                with self.assertRaises(InputError):
                    run_from_file(path, root/'bad-output')
                execute.assert_not_called()
            with patch('sys.argv', ['qe_phonon_run', '--write-input', str(path)]):
                with self.assertRaises(FileExistsError):
                    main()

    @unittest.skipIf(os.name == 'nt', 'SLURM shell execution requires a Unix host')
    def test_job_scripts_are_syntax_valid_and_launch_one_serial_driver(self):
        from importlib.resources import files
        import os
        for name, module in (('qe_phonons', 'qe_phonon_run'), ('thermal_response', 'thermal_response_run')):
            with self.subTest(job=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                script = root/'job.slurm'
                script.write_bytes(files('salmonpy.examples').joinpath('jobs/'+name+'.slurm').read_bytes())
                subprocess.run(['bash', '-n', str(script)], check=True, capture_output=True)
                env = {key: value for key, value in os.environ.items() if not key.startswith('SLURM_')}
                rejected = subprocess.run(['bash', str(script)], env=env, capture_output=True, text=True)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn('SLURM_JOB_ID', rejected.stderr)
                fake = root/'python'
                fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding='utf-8')
                fake.chmod(0o700)
                env.update(SLURM_JOB_ID='synthetic', SLURM_SUBMIT_DIR=str(root),
                           SALMONPY_PYTHON=str(fake), RUN_CONFIG=str(root/'conditions.json'),
                           RUN_OUTPUT=str(root/'new-output'))
                launched = subprocess.run(['bash', str(script)], env=env, capture_output=True, text=True, check=True)
                self.assertEqual(launched.stdout.splitlines(), ['-m', 'salmonpy.examples.'+module,
                                 str(root/'conditions.json'), str(root/'new-output')])
