"""QE preparation contracts, using synthetic headers, never external QE."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import ase
    import f90nml
except ImportError:
    ase = f90nml = None


@unittest.skipIf(ase is None or f90nml is None, 'optional phonons dependencies')
class QEPhononPlanTests(unittest.TestCase):
    def arguments(self, root, **changes):
        from ase.build import bulk
        from salmonpy.qe_phonons import UPFRef
        potential = root/'Si.upf'
        potential.write_text('<UPF version="2.0.1"><PP_HEADER element="Si" pseudo_type="NC" '
                             'functional="PBE" is_paw="F" is_ultrasoft="F" '
                             'has_so="F" z_valence="4.0"/></UPF>', encoding='utf-8')
        args = dict(
            atoms=bulk('Si', 'diamond', a=5.43),
            pseudopotentials={'Si':UPFRef(potential, hashlib.sha256(potential.read_bytes()).hexdigest())},
            xc='pbe', ecutwfc=40., ecutrho=160., kpts=(4,4,4), koffset=(1,1,1),
            qgrid=(2,2,2), supercell_matrix=((2,0,0),(0,2,0),(0,0,2)),
            tr2_ph=1e-12, conv_thr=1e-10, electron_maxstep=80,
            mixing_beta=.3, occupations='fixed', relax=True,
            relax_settings={'forc_conv_thr':1e-4, 'etot_conv_thr':1e-6, 'nstep':50},
            directory=root/'plan')
        args.update(changes)
        return args

    def test_prepares_ase_inputs_without_executing_and_is_portable(self):
        from salmonpy.qe_phonons import plan_qe_phonons, verify_qe_phonon_plan
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arguments = self.arguments(root)
            before = arguments['atoms'].positions.copy()
            with patch('subprocess.run', side_effect=AssertionError('preparation must not execute')):
                plan = plan_qe_phonons(**arguments)
            self.assertFalse(plan['calculation_started'])
            self.assertFalse(plan['execution_ready'])
            import numpy as np
            np.testing.assert_array_equal(arguments['atoms'].positions, before)
            pw = f90nml.read(root/'plan/scf.in')
            ph = f90nml.read(root/'plan/ph.in')
            gamma = f90nml.read(root/'plan/ph_gamma_no_born.in')
            q2r = f90nml.read(root/'plan/q2r.in')
            self.assertEqual(pw['control']['calculation'], 'scf')
            self.assertEqual(pw['control']['pseudo_dir'], './pseudopotentials')
            self.assertEqual(pw['system']['input_dft'], 'PBE')
            self.assertEqual(pw['electrons']['conv_thr'], 1e-10)
            from ase.io import read
            restored = read(root/'plan/scf.in', format='espresso-in', parallel=False)
            np.testing.assert_allclose(restored.positions, arguments['atoms'].positions, atol=1e-10)
            np.testing.assert_allclose(restored.cell, arguments['atoms'].cell, atol=1e-10)
            text = (root/'plan/scf.in').read_text(encoding='utf-8')
            self.assertIn('K_POINTS automatic\n4 4 4  1 1 1', text)
            self.assertEqual([ph['inputph'][f'nq{i}'] for i in range(1,4)], [2,2,2])
            self.assertTrue(ph['inputph']['ldisp'])
            self.assertFalse(gamma['inputph']['epsil'])
            self.assertFalse(gamma['inputph']['ldisp'])
            self.assertEqual(q2r['input']['zasr'], 'no')
            self.assertTrue((root/'plan/pseudopotentials/Si.upf').is_file())
            arguments['pseudopotentials']['Si'].path.unlink()
            self.assertEqual(verify_qe_phonon_plan(root/'plan')['xc'], 'pbe')
            with self.assertRaises(FileExistsError):
                plan_qe_phonons(**self.arguments(root))

    def test_bad_settings_rejected_before_directory_creation(self):
        from salmonpy.qe_phonons import plan_qe_phonons
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for changes in (
                {'qgrid':(2,2,3)}, {'supercell_matrix':((2,1,0),(0,2,0),(0,0,2))},
                {'kpts':(True,4,4)}, {'tr2_ph':float('nan')}, {'conv_thr':0},
                {'ecutrho':float('inf')}, {'electron_maxstep':0}, {'mixing_beta':2},
                {'relax':True,'relax_settings':None}, {'occupations':'smearing'},
                {'xc':'pbesol'}, {'dielectric':'yes'}, {'koffset':(0,2,0)},
            ):
                with self.subTest(changes=changes), self.assertRaises(InputError):
                    plan_qe_phonons(**self.arguments(root, **changes))
                self.assertFalse((root/'plan').exists())

    def test_potential_identity_and_metadata_rejection(self):
        from salmonpy.qe_phonons import plan_qe_phonons, UPFRef
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.arguments(root)
            p = root/'Si.upf'
            cases = [p.read_text(encoding='utf-8').replace('pseudo_type="NC"','pseudo_type="US"'),
                     p.read_text(encoding='utf-8').replace('functional="PBE"','functional="PZ"'),
                     p.read_text(encoding='utf-8').replace('element="Si"','element="Ge"')]
            for data in cases:
                p.write_text(data, encoding='utf-8')
                args['pseudopotentials']={'Si':UPFRef(p,hashlib.sha256(p.read_bytes()).hexdigest())}
                with self.assertRaises(InputError):
                    plan_qe_phonons(**args)
            args = self.arguments(root)
            p.write_text(p.read_text(encoding='utf-8')+'\n', encoding='utf-8')
            with self.assertRaisesRegex(InputError,'SHA256'):
                plan_qe_phonons(**args)
            self.assertFalse((root/'plan').exists())

    def test_modified_plan_or_unlisted_input_rejected(self):
        from salmonpy.qe_phonons import plan_qe_phonons, verify_qe_phonon_plan
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_qe_phonons(**self.arguments(root, relax=False, relax_settings=None))
            self.assertFalse((root/'plan/relax.in').exists())
            path = root/'plan/scf.in'
            original = path.read_bytes()
            path.write_bytes(original+b'\n')
            with self.assertRaisesRegex(InputError, 'SHA256'):
                verify_qe_phonon_plan(root/'plan')
            path.write_bytes(original)
            (root/'plan/extra.in').write_text('not in plan', encoding='utf-8')
            with self.assertRaisesRegex(InputError, 'inventory'):
                verify_qe_phonon_plan(root/'plan')

    def test_cli_reads_external_conditions_without_process_execution(self):
        import json
        from ase.io import write
        from salmonpy.qe_phonons import main
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.arguments(root)
            write(root/'structure.extxyz', args.pop('atoms'), format='extxyz')
            args.pop('directory')
            args['structure_file'] = 'structure.extxyz'
            args['pseudopotentials'] = {'Si':{'path':'Si.upf','sha256':args['pseudopotentials']['Si'].sha256}}
            (root/'conditions.json').write_text(json.dumps(args), encoding='utf-8')
            with patch('subprocess.run', side_effect=AssertionError('no QE process')):
                with patch('builtins.print'):
                    main(['--input',str(root/'conditions.json'),'--output',str(root/'plan')])
            self.assertTrue((root/'plan/ph.in').is_file())

    def test_manifest_pin_and_unsupported_format_rejected(self):
        import json
        from salmonpy.qe_phonons import plan_qe_phonons, verify_qe_phonon_plan
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            plan=plan_qe_phonons(**self.arguments(root))
            self.assertEqual(verify_qe_phonon_plan(root/'plan',manifest_sha256=plan['manifest_sha256'])['xc'],'pbe')
            with self.assertRaisesRegex(InputError,'manifest SHA256'):
                verify_qe_phonon_plan(root/'plan',manifest_sha256='0'*64)
            path=root/'plan/plan.json'
            data=json.loads(path.read_text(encoding='utf-8'))
            for key, value in [('format','future'), ('calculation_started',True), ('execution_ready',True)]:
                changed=dict(data)
                changed[key]=value
                path.write_text(json.dumps(changed), encoding='utf-8')
                with self.assertRaises(InputError):
                    verify_qe_phonon_plan(root/'plan')

    def test_no_silent_loss_of_charge_magnetization_or_isotopes(self):
        from salmonpy.qe_phonons import plan_qe_phonons
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for kind in ('charge','magnetic','isotope'):
                args=self.arguments(root)
                atoms=args['atoms']
                if kind == 'charge':
                    atoms.set_initial_charges([1.,0.])
                elif kind == 'magnetic':
                    atoms.set_initial_magnetic_moments([1.,0.])
                else:
                    atoms.set_masses([28.,29.])
                with self.assertRaises(InputError):
                    plan_qe_phonons(**args)
                self.assertFalse((root/'plan').exists())
