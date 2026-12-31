from pathlib import Path
import tempfile
import unittest
import numpy as np
from salmonpy.dft import DFT, Pseudopotential, SCFSettings, _read_status, GroundStateResult

class DFTTest(unittest.TestCase):
    def test_sample_reports_saved_unconverged_result_without_rerunning(self):
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest.mock import patch
        from salmonpy.errors import SCFReviewRequired
        from salmonpy.examples import dft_si
        saved = SimpleNamespace(directory=Path('/saved-gs'), converged=False,
                                restart_saved=True)
        output = io.StringIO()
        with patch.object(dft_si, 'DFT') as model, \
                patch.object(dft_si.Pseudopotential, 'from_file'), \
                patch.object(dft_si, 'SalmonExecutable'), \
                patch('sys.argv', ['dft_si', 'solver', 'sha', 'pseudo', 'new-gs']), \
                contextlib.redirect_stdout(output):
            model.return_value.run.side_effect = SCFReviewRequired(saved, Path('/scf-review'))
            dft_si.main()
        model.return_value.run.assert_called_once()
        self.assertIn(str(saved.directory), output.getvalue())
        self.assertIn(str(Path('/scf-review')), output.getvalue())
        self.assertIn('False', output.getvalue())

    def test_libxc_capability_checked_without_launch_or_output_directory(self):
        import hashlib
        from unittest.mock import patch
        from salmonpy.fdtd import SalmonExecutable
        from salmonpy.errors import InputError
        model = DFT([14], np.eye(3)*10., [[0, 0, 0]],
                    [Pseudopotential(14, 0, '_rps.dat', b'synthetic')],
                    electrons=4, states=4, grid=[12]*3, kmesh=[2]*3, xc='libxc_pbe')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, data in (('disabled', b'Libxc: [disabled]'), ('unknown', b'plain solver'),
                                ('ambiguous', b'Libxc: [enabled] Libxc: [disabled]')):
                binary = root/label
                binary.write_bytes(data)
                engine = SalmonExecutable(binary, hashlib.sha256(data).hexdigest())
                with self.subTest(label=label), patch('subprocess.run') as process, patch('subprocess.Popen') as worker:
                    with self.assertRaisesRegex(InputError, 'Libxc'):
                        engine.check_input(model.input_text())
                    with self.assertRaisesRegex(InputError, 'Libxc'):
                        model.run(engine, root/('output-'+label))
                    process.assert_not_called()
                    worker.assert_not_called()
                    self.assertFalse((root/('output-'+label)).exists())
                # No Libxc requirement is invented for builtin PZ.
                self.assertFalse(engine.check_xc('pz')['libxc_required'])
            binary = root/'enabled'
            binary.write_bytes(b'Libxc: [enabled]')
            engine = SalmonExecutable(binary, hashlib.sha256(binary.read_bytes()).hexdigest())
            with patch('subprocess.run') as process:
                report = engine.check_input(model.input_text())
                self.assertTrue(report['libxc_enabled'])
                self.assertEqual(report['xc'], 'libxc_pbe')
                process.assert_not_called()
            for xc, boundary in [('tbmbj', 'y'), ('pz', 'n')]:
                text = (f"&calculation theory='dft' /\n&system yn_periodic='{boundary}' /\n"
                        f"&functional xc='{xc}' /\n")
                with patch('subprocess.run') as process:
                    self.assertEqual(engine.check_input(text)['xc'], xc)
                    process.assert_not_called()
            binary.write_bytes(b'changed')
            with self.assertRaisesRegex(InputError, 'SHA256'):
                engine.check_xc('libxc_pbe')

    def test_isolated_tbmbj_rejected_before_execution_or_binary_read(self):
        from dataclasses import replace
        from unittest.mock import patch
        from salmonpy.errors import InputError
        from salmonpy.fdtd import SalmonExecutable
        model = DFT.molecule([1, 1], [[0, 0, -.7], [0, 0, .7]],
                             [8, 10, 12], [Pseudopotential(1, 0, '_rps.dat', b'synthetic')],
                             electrons=2, states=2, grid=[16, 20, 24])
        engine = SalmonExecutable('/not-present/solver', '0' * 64)
        message = 'TB-mBJ is prohibited for isolated atoms and molecules'
        for cval in (None, 1.2):
            with self.subTest(cval=cval), self.assertRaisesRegex(InputError, message):
                replace(model, xc='tbmbj', cval=cval)
        for theory in ('dft', 'tddft_pulse'):
            for system in ("&system yn_periodic='n' /\n", ''):
                text = (f"&calculation theory='{theory}' /\n" + system
                        + "&functional xc='TBmBJ', cval=1.2 /\n")
                with self.subTest(theory=theory, system=system), \
                        patch('subprocess.run') as run, patch('subprocess.Popen') as spawn, \
                        self.assertRaisesRegex(InputError, message):
                    engine.check_input(text)
                run.assert_not_called()
                spawn.assert_not_called()

    def test_molecular_input_boundary_and_preparation(self):
        from dataclasses import replace
        from salmonpy.preparation import prepare_dft
        pseudo = Pseudopotential(1, 0, '_rps.dat', b'synthetic')
        positions = np.array([[0., 0., -.7], [0., 0., .7]])
        model = DFT.molecule(
            [1, 1], positions, [8., 10., 12.], [pseudo],
            electrons=2, states=2, grid=[16, 20, 24],
        )
        positions[:] = 99
        text = model.input_text()
        self.assertEqual(model.boundary, 'isolated')
        self.assertEqual(model.kmesh, (1, 1, 1))
        self.assertIn("yn_periodic='n'", text)
        self.assertIn('&atomic_coor', text)
        self.assertNotIn('&atomic_red_coor', text)
        self.assertIn("method_poisson='ft'", text)
        self.assertIn("xc='b3lyp'", text)
        for name in ('b3lyp', 'b3lyp3', 'b3lyp5'):
            self.assertIn(f"xc='{name}'", replace(model, xc=name).input_text())
        for options in ({'boundary': 'periodic'}, {'kmesh': (2, 1, 1)},
                        {'xc': 'pz'}, {'spin_orbit': True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                replace(model, **options)
        with self.assertRaises(ValueError):
            DFT.molecule([1, 1], [[0, 0, 0]] * 2, [8, 0, 12], [pseudo],
                         electrons=2, states=2, grid=[16] * 3)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'prepared'
            prepare_dft(model, out)
            self.assertEqual((out / 'gs.inp').read_text(encoding='utf-8'), text)
        self.assertEqual(model._restart_signature()['boundary'], 'isolated')

    def test_pbe0_parameter_assets_and_identity(self):
        from dataclasses import replace
        from salmonpy.dft import RSHParameters
        from salmonpy.preparation import prepare_dft
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pseudo=Pseudopotential(14,2,'_rps.dat',b'original')
            base=DFT([14],np.eye(3)*10,[[0,0,0]],[pseudo],4,8,[12]*3,[2]*3)
            path=root/'Si.rsh'
            data=b'SALMON_RSH_LITERATURE_V1\nSkone-Govoni-Galli-PRB93-235106-2016-TableI\nSi\ntf\nEND_RSH_PARAMETERS\n'
            path.write_bytes(data)
            params=RSHParameters.from_file(path)
            model=replace(base,xc='pbe0',rsh_parameters=params)
            path.write_bytes(b'changed')
            self.assertEqual(params.data,data)
            self.assertIn("pbe0_rsh_file='pbe0.rsh'",model.input_text())
            self.assertNotIn('pbe0_rsh_file',replace(base,xc='pbe0').input_text())
            self.assertNotEqual(model._restart_signature(),replace(base,xc='pbe0')._restart_signature())
            prepare_dft(model,root/'prepared')
            self.assertEqual((root/'prepared'/'pbe0.rsh').read_bytes(),data)
            with self.assertRaisesRegex(ValueError,'only.*PBE0'):
                replace(base,rsh_parameters=params)
            for bad in (b'',b'garbage',b'\xff'):
                with self.subTest(data=bad),self.assertRaises(ValueError):RSHParameters(bad)

    def test_effective_mixing_coefficient(self):
        # None keeps the upstream SALMON coefficients (Broyden/Pulay 0.75, simple 0.5).
        self.assertIsNone(SCFSettings().mixing_rate)
        self.assertEqual(SCFSettings().tolerance,1e-9)
        self.assertEqual(SCFSettings.for_magnetic().tolerance,1e-5)
        self.assertEqual(SCFSettings.for_magnetic().mixing_rate,.3)
        self.assertIsNone(SCFSettings.for_magnetic(mixing_rate=None).mixing_rate)
        self.assertEqual(SCFSettings.for_magnetic(tolerance=1e-7).tolerance,1e-7)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'Si_rps.dat';path.write_bytes(b'original')
            pseudo=Pseudopotential.from_file(path,atomic_number=14,local_channel=2)
            model=DFT([14],np.eye(3)*10.26,[[0,0,0]],[pseudo],electrons=4,states=8,grid=[12]*3,kmesh=[2]*3)
            magnetic=model.input_text(SCFSettings.for_magnetic())
            self.assertIn('threshold=1.00000000000000008e-05',magnetic)
            self.assertIn('alpha_mb=2.99999999999999989e-01',magnetic)
            self.assertNotIn('alpha_mb',model.input_text(SCFSettings()))
            for method,key in ((None,'alpha_mb'),('broyden','alpha_mb'),('pulay','beta_p'),('simple','mixrate'),('simple_dm','mixrate')):
                with self.subTest(method=method):
                    text=model.input_text(SCFSettings(mixing_method=method,mixing_rate=.1,adaptive_mixing=True))
                    self.assertIn("yn_auto_mixing='y'",text)
                    self.assertIn("update_mixing_ratio=1.2",text)
                    self.assertIn(f'{key}=1.00000000000000006e-01',text)

    def test_direct_cg_configuration_and_status_metric(self):
        from dataclasses import replace

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'Si_rps.dat'
            path.write_bytes(b'original')
            pseudo = Pseudopotential.from_file(path, atomic_number=14, local_channel=2)
            model = DFT([14], np.eye(3)*10.26, [[0,0,0]], [pseudo],
                        electrons=4, states=2, grid=[12]*3, kmesh=[2]*3, xc='pz')
            settings = SCFSettings(optimizer='direct_cg', initial_density='pp', tolerance=1e-6)
            text = model.input_text(settings)
            self.assertIn("method_min='directcg'", text)
            self.assertIn("method_init_density='pp'", text)
            self.assertIn("convergence='orbital_rms'", text)
            self.assertIn("convergence='rho_dne'", model.input_text())
            self.assertNotIn('method_min', model.input_text())
            with self.assertRaisesRegex(ValueError, 'doubly occupied'):
                replace(model, states=3).input_text(settings)
            with self.assertRaisesRegex(ValueError, 'density-mixing'):
                SCFSettings(optimizer='direct_cg', mixing_rate=0.3)
            status = Path(tmp)/'gs_status.dat'
            status.write_text('SALMONPY_GS_V1\n1 10\n8e-7 1e-6 -7.6\norbital_rms\n', encoding='utf-8')
            result = _read_status(status)
            self.assertTrue(result['converged'])
            self.assertEqual(result['metric'], 'orbital_rms')

    def test_model_copies_and_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'Si_rps.dat';path.write_bytes(b'original')
            pseudo=Pseudopotential.from_file(path,atomic_number=14,local_channel=2)
            cell=np.eye(3)*10.26;positions=np.array([[0.,0.,0.]])
            model=DFT([14],cell,positions,[pseudo],electrons=4,states=8,grid=[12]*3,kmesh=[2]*3)
            cell[0,0]=99;positions[0,0]=.5;path.write_bytes(b'changed')
            self.assertEqual(model.cell[0,0],10.26)
            self.assertEqual(model.fractional_positions[0,0],0)
            self.assertEqual(pseudo.data,b'original')
            text=model.input_text(SCFSettings(max_iterations=100,tolerance=1e-8))
            self.assertIn("theory='dft'",text)
            self.assertIn('nscf=100',text)
            self.assertIn('_rps.dat',text)
            from dataclasses import replace
            hybrid=replace(model,xc='hse06')
            self.assertIn("xc='hse06'",hybrid.input_text())
            auto=replace(model,xc='tbmbj')
            fixed=replace(auto,cval=1.2)
            self.assertIn("xc='tbmbj'",auto.input_text())
            self.assertNotIn('cval=',auto.input_text())
            self.assertIn('cval=1.19999999999999996e+00',fixed.input_text())
            self.assertNotEqual(auto._restart_signature(),fixed._restart_signature())
            self.assertEqual(replace(auto,cval=-1.)._restart_signature(),auto._restart_signature())
            self.assertEqual(replace(auto,cval=0.)._restart_signature(),auto._restart_signature())
            for bad in (float('nan'),float('inf'),True,[1.2],1+2j):
                with self.subTest(cval=bad),self.assertRaises(ValueError):replace(auto,cval=bad)
            with self.assertWarnsRegex(RuntimeWarning,'only used by TB-mBJ'):
                ignored=replace(model,cval=1.2)
            self.assertEqual(ignored.input_text(),model.input_text())

            from salmonpy.fdtd import SalmonExecutable
            import hashlib
            binary=Path(tmp)/'solver';binary.write_bytes(b'not executable')
            engine=SalmonExecutable(binary,hashlib.sha256(binary.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError,'NativeGSBackend'):
                hybrid.run(engine,Path(tmp)/'must-not-run')
            self.assertFalse((Path(tmp)/'must-not-run').exists())
            with self.assertRaises(ValueError):model.cell.setflags(write=True)
            with self.assertRaises(ValueError):DFT([14],np.eye(3),[[0,0,0]],[pseudo],electrons=3,states=8,grid=[12]*3,kmesh=[2]*3)

    def test_native_status_and_incomplete_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'gs_status.dat'
            p.write_text('SALMONPY_GS_V1\n1 37\n1e-10 1e-9 -31.25\nrho_dne\n', encoding='utf-8')
            self.assertEqual(_read_status(p)['iterations'],37)
            p.write_text(p.read_text(encoding='utf-8').replace('1 37','0 37'), encoding='utf-8')
            with self.assertWarnsRegex(RuntimeWarning,'SCF.*not converged'):
                self.assertFalse(_read_status(p)['converged'])
            for values in ('nan 1e-9 -31.25', '-1 1e-9 -31.25', '1e-10 0 -31.25'):
                p.write_text('SALMONPY_GS_V1\n0 37\n'+values+'\nrho_dne\n', encoding='utf-8')
                with self.assertRaises(RuntimeError):_read_status(p)
            with self.assertRaises((ValueError,FileNotFoundError)):GroundStateResult.open(tmp)

    def test_extra_native_files_rejected_on_reopen(self):
        import json,hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);native=root/'native';(native/'data_for_restart').mkdir(parents=True)
            for name in ['info.bin','occupation.bin','wfn.bin']:(native/'data_for_restart'/name).write_bytes(b'x')
            (native/'gs.inp').write_text('input', encoding='utf-8')
            (native/'gs_status.dat').write_text('SALMONPY_GS_V1\n1 37\n1e-10 1e-9 -31.25\nrho_dne\n', encoding='utf-8')
            files={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in native.rglob('*') if p.is_file()}
            (root/'ground-state.json').write_text(json.dumps({'schema':'salmonpy.gs/1','status':'complete','energy_hartree':-31.25,'iterations':37,'restart_saved':True,'files':files}), encoding='utf-8')
            GroundStateResult.open(root)
            (native/'hubbard_param.dat').write_text('unexpected physical input', encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'files'):GroundStateResult.open(root)

    def test_forces_shape_units_and_readonly(self):
        from salmonpy.dft import _read_forces
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'forces'
            p.write_text('SALMONPY_FORCES_V1\n2\n.1 -.2 0\n-.1 .2 0\n', encoding='utf-8')
            f=_read_forces(p,2)
            np.testing.assert_array_equal(f,[[.1,-.2,0],[-.1,.2,0]])
            with self.assertRaises(ValueError):f.setflags(write=True)
            with self.assertRaises(ValueError):_read_forces(p,3)
            p.write_text('SALMONPY_FORCES_V1\n1\nnan 0 0\n', encoding='utf-8')
            with self.assertRaises(ValueError):_read_forces(p,1)

class ValenceTest(unittest.TestCase):
    def test_ky_and_upf_charge(self):
        ky = Pseudopotential(14, 2, '_rps.dat', b'2000 .01 2 4.0D+0\n')
        self.assertEqual(ky.valence_electrons, 4)
        upf = Pseudopotential(14, 2, '.upf', b'<UPF><PP_HEADER pseudo_type="NC" z_valence="4.0"/></UPF>')
        self.assertEqual(upf.valence_electrons, 4)

    def test_no_guessing_or_rounding(self):
        for header in (b'fixture', b'20 .01 2 nan', b'20 .01 2 3.5', b'20 .01 2 0', b'20 .01 2 15'):
            with self.subTest(header=header), self.assertRaisesRegex(ValueError, 'valence'):
                Pseudopotential(14, 2, '_rps.dat', header).valence_electrons
        with self.assertRaisesRegex(ValueError, 'valence'):
            Pseudopotential(14, 2, '.upf', b'<UPF><PP_HEADER pseudo_type="NC"/></UPF>').valence_electrons

class WarmStartTest(unittest.TestCase):
    def test_wavefunction_only_copy_and_compatibility_before_launch(self):
        import hashlib, json
        from dataclasses import replace
        from types import SimpleNamespace
        from unittest.mock import patch
        from salmonpy.fdtd import SalmonExecutable
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root/'salmon'; exe.write_bytes(b'Libxc: [enabled] synthetic test executable')
            engine = SalmonExecutable(exe, hashlib.sha256(exe.read_bytes()).hexdigest())
            model = DFT([14], np.eye(3)*10, [[0,0,0]],
                        [Pseudopotential(14,2,'_rps.dat',b'20 .01 2 4\n')],
                        electrons=4, states=8, grid=(12,)*3, kmesh=(2,)*3)
            def native(*args, **kw):
                work = Path(kw['cwd'])
                kw['stdout'].write(''.join(f' iter and int_x|rho_i(x)-rho_i-1(x)|dx/nelec = {i} {r}\n' for i,r in enumerate((.1,.02,.001,.0001,.00001),1))+'end SALMON\n'); kw['stdout'].flush()
                (work/'gs_status.dat').write_text('SALMONPY_GS_V1\n0 5\n1e-5 1e-9 -1.0\nrho_dne\n', encoding='utf-8')
                (work/'gs_forces.dat').write_text('SALMONPY_FORCES_V1\n1\n0 0 0\n', encoding='utf-8')
                if "write_gs_restart_data='no'" not in kw['input']:
                    restart = work/'data_for_restart'; restart.mkdir()
                    for name in ('info.bin','occupation.bin','wfn.bin'):
                        (restart/name).write_bytes(name.encode())
                return SimpleNamespace(returncode=0)
            from salmonpy.errors import SCFReviewRequired
            with patch('subprocess.run', side_effect=native), self.assertWarns(RuntimeWarning):
                with self.assertRaises(SCFReviewRequired) as stopped:
                    model.run(engine, root/'review-default')
            retained = stopped.exception.result
            self.assertFalse(retained.converged)
            saved_cost = json.loads((retained.directory / 'ground-state.json').read_text(encoding='utf-8'))['cost']
            self.assertGreaterEqual(saved_cost['elapsed_seconds'], 0)
            self.assertIsNone(saved_cost['peak_rss_bytes'])
            with patch('subprocess.run') as never:
                with self.assertRaisesRegex(TypeError,'allow_unconverged'):
                    model.run(engine, root/'invalid-review', allow_unconverged='yes')
                never.assert_not_called()
            self.assertEqual(json.loads((retained.directory/'ground-state.json').read_text(encoding='utf-8'))['status'],'complete')
            report = stopped.exception.report_directory
            self.assertEqual(len((report/'residuals.csv').read_text(encoding='utf-8').splitlines()),6)
            with patch.dict('sys.modules',{'matplotlib.figure':None}), self.assertWarns(UserWarning):
                csv_only=retained.write_scf_report(root/'csv-only')
            self.assertTrue((csv_only/'residuals.csv').is_file())
            self.assertEqual(json.loads((csv_only/'report.json').read_text(encoding='utf-8'))['plot_status'],'unavailable')
            self.assertEqual(json.loads((report/'report.json').read_text(encoding='utf-8'))['history_source'],'native-stdout-rho_dne')
            self.assertTrue((retained.directory/'native/data_for_restart/wfn.bin').is_file())
            def converged_native(*args, **kw):
                result=native(*args, **kw)
                (Path(kw['cwd'])/'gs_status.dat').write_text('SALMONPY_GS_V1\n1 5\n1e-10 1e-9 -1.0\nrho_dne\n', encoding='utf-8')
                return result
            with patch('subprocess.run',side_effect=converged_native):
                complete=model.run(engine,root/'converged')
            self.assertTrue(complete.converged)
            self.assertFalse((root/'converged-scf-review').exists())
            with patch('salmonpy.tddft.TDDFTInitialState.from_salmon') as load, self.assertWarns(RuntimeWarning):
                with self.assertRaises(SCFReviewRequired):retained.tddft_initial_state(executable=engine)
                load.assert_not_called()
            with patch('subprocess.run', side_effect=native), self.assertWarns(RuntimeWarning):
                source = model.run(engine, root/'source',allow_unconverged=True)
            self.assertFalse(source.converged)
            with patch('subprocess.run',side_effect=native), self.assertWarns(RuntimeWarning):
                scalar=model.run(engine,root/'scalar',save_restart=False,allow_unconverged=True)
            self.assertFalse(scalar.restart_saved)
            np.testing.assert_array_equal(scalar.forces_hartree_per_bohr,[[0,0,0]])
            self.assertFalse(list(scalar.directory.rglob('wfn.bin')))
            for operation in (lambda:scalar.band_initial_state(executable=engine),
                              lambda:scalar.tddft_initial_state(executable=engine),
                              lambda:model.run(engine,root/'scalar-guess',initial_guess=scalar)):
                with self.assertRaisesRegex(ValueError,'restart'):operation()
            self.assertFalse((root/'scalar-guess').exists())
            with patch('subprocess.run') as run:
                with self.assertRaisesRegex(TypeError,'save_restart'):model.run(engine,root/'bad-flag',save_restart='no')
                run.assert_not_called()
            self.assertFalse(json.loads((source.directory/'ground-state.json').read_text(encoding='utf-8'))['converged'])
            # Older runtimes may ignore the output request: warn, retain results, and record actual state.
            for names in [('info.bin',),('info.bin','occupation.bin','wfn.bin')]:
                def extra_output(*args,**kw):
                    result=native(*args,**kw);restart=Path(kw['cwd'])/'data_for_restart';restart.mkdir()
                    for name in names:(restart/name).write_bytes(b'synthetic')
                    return result
                with patch('subprocess.run',side_effect=extra_output),self.assertWarnsRegex(RuntimeWarning,'runtime wrote restart output'):
                    unexpected=model.run(engine,root/('extra-'+str(len(names))),save_restart=False,allow_unconverged=True)
                self.assertEqual(unexpected.restart_saved,len(names)==3)
            legacy_path=source.directory/'ground-state.json'
            original=legacy_path.read_bytes();legacy=json.loads(original);legacy.pop('restart_saved')
            legacy_path.write_text(json.dumps(legacy), encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'restart_saved'):GroundStateResult.open(source.directory)
            legacy_path.write_bytes(original)
            original = (source.directory/'ground-state.json').read_bytes()
            displaced = replace(model, fractional_positions=[[.01,0,0]])
            with patch('subprocess.run', side_effect=native) as run:
                result = displaced.run(engine, root/'warm', initial_guess=source,allow_unconverged=True)
                text = run.call_args.kwargs['input']
                for flag in ("yn_restart='y'", "read_gs_restart_data='wfn'", "yn_reset_step_restart='y'", "directory_read_data='./initial_guess/'"):
                    self.assertIn(flag, text)
            self.assertEqual({p.name for p in (result.directory/'native/initial_guess').iterdir()},
                             {'info.bin','occupation.bin','wfn.bin'})
            self.assertEqual(json.loads((result.directory/'ground-state.json').read_text(encoding='utf-8'))['initial_guess']['mode'], 'wavefunction')
            from salmonpy.preparation import prepare_dft
            with patch('subprocess.run',side_effect=AssertionError('preparation must not execute')):
                prepared=prepare_dft(displaced,root/'prepared-warm',initial_guess=source)
            self.assertEqual((prepared/'gs.inp').read_text(encoding='utf-8'),text)
            proof=json.loads((prepared/'salmonpy-prepared-dft.json').read_text(encoding='utf-8'))
            self.assertEqual(proof['required_executable_sha256'],engine.sha256)
            for name in ('info.bin','occupation.bin','wfn.bin'):
                self.assertEqual((prepared/'initial_guess'/name).read_bytes(),(source.directory/'native/data_for_restart'/name).read_bytes())
            self.assertEqual(proof['status'],'prepared-not-run')
            from salmonpy.manual import search
            self.assertTrue(any('salmonpy.preparation.prepare_dft' in t['api'] for t in search('initial_guess')['tasks']))
            with self.assertRaises(ValueError):prepare_dft(replace(displaced,grid=(14,)*3),root/'bad-prepared',initial_guess=source)
            self.assertFalse((root/'bad-prepared').exists())
            import shutil
            original_copy=shutil.copyfile
            def corrupt_copy(src,dst,*args,**kwargs):
                value=original_copy(src,dst,*args,**kwargs)
                if Path(dst).name=='wfn.bin':Path(dst).write_bytes(b'corrupted synthetic seed')
                return value
            with patch('salmonpy.preparation.shutil.copyfile',side_effect=corrupt_copy):
                with self.assertRaisesRegex(ValueError,'changed while staging'):
                    prepare_dft(displaced,root/'raced-prepared',initial_guess=source)
            self.assertFalse((root/'raced-prepared').exists())


            GroundStateResult.open(source.directory)
            self.assertEqual((source.directory/'ground-state.json').read_bytes(), original)
            def load_transverse(bundle, name, **options):
                text = (Path(bundle)/name).read_text(encoding='utf-8')
                self.assertIn("trans_longi='tr'", text)
                self.assertIn("yn_restart='n'", text)
                return object()
            with patch('salmonpy.tddft.TDDFTInitialState.from_salmon', side_effect=load_transverse):
                result.tddft_initial_state(executable=engine,allow_unconverged=True)
            for change in ({'cell':np.eye(3)*11}, {'grid':(16,)*3}, {'kmesh':(1,)*3},
                           {'states':9}, {'electrons':6}, {'xc':'libxc_pz'},
                           {'pseudopotentials':[Pseudopotential(14,2,'_rps.dat',b'changed')]}):
                with self.subTest(change=change), patch('subprocess.run') as run:
                    with self.assertRaisesRegex(ValueError, 'initial guess'):
                        replace(model, **change).run(engine, root/'rejected', initial_guess=source)
                    run.assert_not_called()
                    self.assertFalse((root/'rejected').exists())
            # Synthetic file fixtures verify coefficient identity without running GS.
            import warnings
            tb=replace(model,xc='tbmbj',cval=1.2)
            with patch('subprocess.run',side_effect=native),warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter('always')
                tb_result=tb.run(engine,root/'tb',allow_unconverged=True)
            self.assertTrue(any('TB-mBJ' in str(w.message) for w in seen))
            tb_record=json.loads((tb_result.directory/'ground-state.json').read_text(encoding='utf-8'))
            self.assertEqual(tb_record['cval'],1.2)
            self.assertEqual(tb_record['cval_mode'],'fixed')
            tb_manifest=tb_result.directory/'ground-state.json'
            original_tb=tb_manifest.read_bytes()
            tb_manifest.write_text(json.dumps(dict(tb_record,cval=1.3)), encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'cval'):GroundStateResult.open(tb_result.directory)
            tb_manifest.write_bytes(original_tb)

            from salmonpy._gs_archive import _model_and_input
            restored,_=_model_and_input(tb_result,tb_record,multi_k=True)
            self.assertEqual(restored.cval,1.2)
            def load_tb(bundle,name,**options):
                text=(Path(bundle)/name).read_text(encoding='utf-8')
                self.assertIn("xc='tbmbj'",text)
                self.assertIn('cval=1.19999999999999996e+00',text)
                return object()
            with patch('salmonpy.tddft.TDDFTInitialState.from_salmon',side_effect=load_tb):
                tb_result.tddft_initial_state(executable=engine,allow_unconverged=True)
            for value in (None,1.3):
                with patch('subprocess.run') as run,warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    with self.assertRaisesRegex(ValueError,'initial guess'):
                        replace(tb,cval=value).run(engine,root/'tb-wrong-c',initial_guess=tb_result)
                    run.assert_not_called()
            (source.directory/'native/data_for_restart/wfn.bin').write_bytes(b'tamper')
            with patch('subprocess.run') as run, self.assertRaisesRegex(ValueError, 'checksum'):
                displaced.run(engine, root/'tampered', initial_guess=source)
            run.assert_not_called()

class SymmetryInputTest(unittest.TestCase):
    def test_symmetry_is_owned_and_serialized_as_input_asset(self):
        from salmonpy.dft import SymmetryOperations
        from dataclasses import replace
        ops=np.zeros((2,3,4));ops[:,:,:3]=np.eye(3);ops[1,0,0]=-1
        symmetry=SymmetryOperations(ops,directions='yyn')
        ops[1,0,0]=99
        self.assertEqual(symmetry.operations[1,0,0],-1)
        with self.assertRaises(ValueError):symmetry.operations.setflags(write=True)
        model=DFT((14,),np.eye(3)*8,[[0,0,0]],
            (Pseudopotential(14,2,'_rps.dat',b'20 .01 2 4\n'),),4,2,(8,)*3,(2,)*3,
            xc='hse06',symmetry=symmetry)
        self.assertIn("yn_symmetry='yyn'",model.input_text())
        self.assertEqual(dict(model.input_assets)['sym.dat'],symmetry.data)
        self.assertEqual(len(symmetry.data.splitlines()),6)
        self.assertNotEqual(model._restart_signature(),replace(model,symmetry=None)._restart_signature())
        for invalid in ([],np.full((1,3,4),np.nan),np.full((1,3,4),np.inf),np.zeros((2,3,3)),np.ones((1,3,4),dtype=complex)):
            with self.assertRaises(ValueError):SymmetryOperations(invalid)
        with self.assertRaises(ValueError):SymmetryOperations(np.zeros((1,3,4)),directions="y's")


class GroundStateResearchTests(unittest.TestCase):
    def fixture(self, root, *, converged=True):
        import hashlib
        import json
        folder = root / 'saved-gs'
        native = folder / 'native'
        native.mkdir(parents=True)
        (native / 'gs.inp').write_text("&functional xc='pz' /\n", encoding='utf-8')
        residual = '1e-10' if converged else '1e-3'
        (native / 'gs_status.dat').write_text(f'SALMONPY_GS_V1\n{int(converged)} 3\n{residual} 1e-9 -1.25\nrho_dne\n', encoding='utf-8')
        (native / 'stdout.log').write_text(
            'iter and int_x|rho_i(x)-rho_i-1(x)|dx/nelec = 1 0.1\n'
            f'iter and int_x|rho_i(x)-rho_i-1(x)|dx/nelec = 3 {residual}\n', encoding='utf-8')
        manifest = {
            'schema': 'salmonpy.gs/1', 'status': 'complete', 'restart_saved': False,
            'energy_hartree': -1.25, 'iterations': 3, 'converged': converged,
            'xc': 'pz', 'electrons': 4, 'states': 8, 'grid': [12, 12, 12],
            'kmesh': [2, 2, 2], 'threads': 1, 'numbers': [14],
            'cell_bohr': [[8, 0, 0], [0, 8, 0], [0, 0, 8]],
            'fractional_positions': [[0, 0, 0]],
            'pseudopotentials': [{'atomic_number': 14, 'sha256': 'a' * 64, 'local_channel': 2}],
            'files': {path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in native.iterdir()},
        }
        (folder / 'ground-state.json').write_text(json.dumps(manifest), encoding='utf-8')
        return GroundStateResult(folder, -1.25, 3, converged=converged, restart_saved=False)

    def test_collect_recorded_conditions_and_residual_evidence_without_scf(self):
        import json
        from salmonpy.outputs import save_research_record, read_research_record
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.fixture(root)
            before = {str(p): p.read_bytes() for p in result.directory.rglob('*') if p.is_file()}
            data = result.research_record_data(report_directory=root / 'diagnostics')
            self.assertEqual(data['results']['energy']['value'], -1.25)
            self.assertEqual(data['results']['energy']['unit'], 'hartree')
            self.assertEqual(data['conditions']['kmesh'], [2, 2, 2])
            self.assertEqual(data['convergence']['status'], 'scf-converged')
            self.assertEqual(data['convergence']['grid']['status'], 'not-assessed')
            self.assertEqual(data['convergence']['scf']['residual'], 1e-10)
            self.assertIsNone(data['cost']['elapsed_seconds'])
            self.assertIsNone(data['cost']['peak_rss_bytes'])
            self.assertIn('residual_history', data['artifacts'])
            save_research_record(root / 'research.json', material={'id': 'synthetic-si'}, **data)
            record = read_research_record(root / 'research.json')
            self.assertEqual(record['conditions']['xc'], 'pz')
            self.assertEqual(before, {str(p): p.read_bytes() for p in result.directory.rglob('*') if p.is_file()})
            data['conditions']['grid'][0] = 999
            self.assertEqual(json.loads((result.directory / 'ground-state.json').read_text(encoding='utf-8'))['grid'][0], 12)
            with self.assertRaises(FileExistsError):
                result.research_record_data(report_directory=root / 'diagnostics')
            with self.assertRaisesRegex(ValueError, 'outside'):
                result.research_record_data(report_directory=result.directory / 'native' / 'diagnostics')
            self.assertFalse((result.directory / 'native' / 'diagnostics').exists())
            import importlib.util
            if importlib.util.find_spec('ase') is not None:
                from ase import Atoms
                from salmonpy.structure import StructureInput
                from salmonpy.preparation import prepare_structure_batch, run_structure_batch
                items = {'saved': {'material_id': 'synthetic-si',
                                   'structure': StructureInput.from_atoms(Atoms('Si', cell=[8, 8, 8], pbc=True)),
                                   'conditions': {'note': 'requested conditions, not overwritten'}}}
                bundle = prepare_structure_batch(items, root / 'batch-inputs')
                batch = run_structure_batch(bundle, root / 'batch-results', runner=lambda *a, **kw: result)
                collected = read_research_record(root / 'batch-results' / batch['items'][0]['record'])
                self.assertEqual(collected['results']['energy']['value'], -1.25)
                self.assertEqual(collected['conditions']['requested'], items['saved']['conditions'])
                self.assertEqual(collected['conditions']['recorded']['grid'], [12, 12, 12])
                self.assertIn('residual_history', collected['artifacts'])
                self.assertEqual(before, {str(p): p.read_bytes() for p in result.directory.rglob('*') if p.is_file()})

    def test_unconverged_and_tbmBJ_energy_remain_diagnostics(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.fixture(root, converged=False)
            with self.assertWarns(RuntimeWarning):
                data = result.research_record_data()
            self.assertEqual(data['outcome'], 'interrupted')
            self.assertEqual(data['convergence']['status'], 'review-required')
            self.assertEqual(data['convergence']['kmesh']['status'], 'not-assessed')
            self.assertNotIn('residual_figure', data['artifacts'])
            import hashlib
            manifest_path = result.directory / 'ground-state.json'
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            manifest.update(xc='tbmbj', cval=None)
            inp = result.directory / 'native' / 'gs.inp'
            inp.write_text("&functional xc='tbmbj', cval=-1 /\n", encoding='utf-8')
            manifest['files']['native/gs.inp'] = hashlib.sha256(inp.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
            with self.assertWarns(RuntimeWarning):
                data = result.research_record_data()
            self.assertIn('unvalidated', data['results']['energy']['scope'])
