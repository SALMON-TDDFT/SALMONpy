"""Original synthetic q2r fixture, two atoms/two q points; no QE execution."""
from pathlib import Path
import hashlib
import json
import tempfile
import unittest
import numpy as np

try:
    import phonopy
    import ase
except ImportError:
    phonopy = ase = None


@unittest.skipIf(phonopy is None or ase is None,'optional phonons dependencies')
class QEPhononImportTests(unittest.TestCase):
    def fixture(self, root):
        from ase import Atoms
        from ase.io import write
        from phonopy.physical_units import get_physical_units
        from phonopy.interface.calculator import get_calculator_physical_units
        atoms=Atoms('Si2',cell=np.eye(3)*5.,scaled_positions=[[0,0,0],[.4,0,0]],pbc=True,masses=[28.,28.])
        write(root/'relaxed.extxyz',atoms,parallel=False)
        (root/'gamma-original.dyn').write_text('synthetic preserved original', encoding='utf-8')
        (root/'dyn1').write_text('synthetic bare Gamma', encoding='utf-8')
        u=get_physical_units()
        alat=5/u.Bohr
        text=f'1 2 0 {alat:.15f} 0 0 0 0 0\n1 0 0\n0 1 0\n0 0 1\n1 \'Si\' 28.0\n'
        text+='1 1 0 0 0\n2 1 .4 0 0\nF\n2 1 1\n'
        # Within-cell spring k plus two same-sublattice nearest-cell springs k.
        # At q=0 eigenvalues 0,2k/m; at q=(1/2,0,0), 4k/m,6k/m.
        for a in range(3):
            for b in range(3):
                for i in range(2):
                    for j in range(2):
                        text+=f'{a+1} {b+1} {i+1} {j+1}\n'
                        k=.01*(a+1) if a == b else 0.
                        values=[3*k,-2*k] if i == j else [-k,0.]
                        for r,value in enumerate(values):
                            text+=f'{r+1} 1 1 {value:.16g}\n'
        (root/'force_constants.fc').write_text(text, encoding='utf-8')
        names={'force_constants.fc':'force_constants_sha256','relaxed.extxyz':'relaxed_structure_sha256',
               'gamma-original.dyn':'gamma_original_sha256','dyn1':'gamma_q2r_sha256'}
        (root/'pseudopotentials').mkdir()
        (root/'pseudopotentials/Si.upf').write_text('synthetic PP identity only', encoding='utf-8')
        run={'xc':'pbe','pseudopotentials':{'Si':{'path':'pseudopotentials/Si.upf','sha256':hashlib.sha256((root/'pseudopotentials/Si.upf').read_bytes()).hexdigest()}},'status':'q2r-completed-not-frequency-validated','qgrid':[2,1,1],
             'dielectric':'none','occupations':'fixed','supercell_matrix':[[2,0,0],[0,1,0],[0,0,1]],'stages':[]}
        run.update({key:hashlib.sha256((root/name).read_bytes()).hexdigest() for name,key in names.items()})
        plan = {key: run[key] for key in ('xc', 'qgrid', 'supercell_matrix', 'pseudopotentials', 'dielectric')}
        plan['settings'] = {'occupations': run['occupations'], 'relax': False}
        (root/'source-plan.json').write_text(json.dumps(plan, indent=3)+'\n', encoding='utf-8')
        run['plan_manifest_sha256'] = hashlib.sha256((root/'source-plan.json').read_bytes()).hexdigest()
        (root/'run.json').write_text(json.dumps(run), encoding='utf-8')
        factor=get_calculator_physical_units('qe').factor
        eigen0=np.array([0.,0.,0.,.02/28,.04/28,.06/28])
        eigen1=np.array([v*k/28 for k in (.01,.02,.03) for v in (4,6)])
        return {'basis':'bare-TO','qpoints':[[0,0,0],[.5,0,0]],
                'frequencies_thz':[np.sqrt(eigen0)*factor,np.sort(np.sqrt(eigen1)*factor)]}

    def test_real_q2r_parser_units_all_q_and_independent_model(self):
        from salmonpy.qe_phonons import read_qe_phonons
        from salmonpy.thermal_disorder import PhononModel, harmonic_sample
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            reference=self.fixture(root)
            data=read_qe_phonons(root,frequency_tolerance_thz=1e-5,reference=reference)
            self.assertLess(data.report['raw']['maximum_error_thz'],1e-6)
            self.assertEqual(len(data.report['qpoints_fractional']),2)
            self.assertGreater(data.report['force_constant_conversion_ev_per_angstrom2'],48.)
            ph=data.phonopy
            ph.force_constants[:]=0
            model=PhononModel.from_qe(root,frequency_tolerance_thz=1e-5,reference=reference)
            np.testing.assert_allclose(data.to_model().frequencies_thz,model.frequencies_thz,atol=1e-12)
            report=data.report
            report['NAC']='changed-by-caller'
            self.assertNotEqual(data.report['NAC'],'changed-by-caller')
            self.assertEqual(len(model.atoms),4)
            self.assertEqual(len(model.frequencies_thz),9)
            result=harmonic_sample(model,temperature_k=300,seed=7)
            self.assertTrue(np.isfinite(result.atoms.positions).all())

    def test_plan_provenance_retained_and_tampering_rejected(self):
        from salmonpy.qe_phonons import read_qe_phonons
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = self.fixture(root)
            data = read_qe_phonons(root, frequency_tolerance_thz=1e-5, reference=reference)
            source = data.to_model().provenance['QE_records']
            for name, filename in (('plan', 'source-plan.json'), ('run', 'run.json')):
                payload = (root/filename).read_bytes()
                self.assertEqual(source[name]['text'].encode('utf-8'), payload)
                self.assertEqual(source[name]['sha256'], hashlib.sha256(payload).hexdigest())
            (root/'source-plan.json').write_bytes((root/'source-plan.json').read_bytes()+b' ')
            with self.assertRaisesRegex(InputError, 'plan.*SHA256'):
                read_qe_phonons(root, frequency_tolerance_thz=1e-5, reference=reference)
            run = json.loads((root/'run.json').read_text(encoding='utf-8'))
            run['plan_manifest_sha256'] = hashlib.sha256((root/'source-plan.json').read_bytes()).hexdigest()
            run['xc'] = 'pz'
            (root/'run.json').write_text(json.dumps(run), encoding='utf-8')
            with self.assertRaisesRegex(InputError, 'plan.*xc'):
                read_qe_phonons(root, frequency_tolerance_thz=1e-5, reference=reference)

    def test_missing_q_wrong_frequency_and_geometry_rejected(self):
        from salmonpy.qe_phonons import read_qe_phonons
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            reference=self.fixture(root)
            for bad in ({'basis':'bare-TO','qpoints':[[0,0,0]],'frequencies_thz':reference['frequencies_thz'][:1]},
                        {**reference,'frequencies_thz':np.array(reference['frequencies_thz'])+1.},
                        {**reference,'basis':'LO-directional'}):
                with self.assertRaises(InputError) as caught:
                    read_qe_phonons(root,frequency_tolerance_thz=1e-5,reference=bad)
                if bad['basis']=='bare-TO' and len(bad['qpoints'])==2:
                    self.assertGreater(caught.exception.comparison['maximum_error_thz'],1e-5)
            text=(root/'force_constants.fc').read_text(encoding='utf-8').replace('2 1 .4 0 0','2 1 .45 0 0')
            (root/'force_constants.fc').write_text(text, encoding='utf-8')
            run=json.loads((root/'run.json').read_text(encoding='utf-8'))
            run['force_constants_sha256']=hashlib.sha256(text.encode()).hexdigest()
            (root/'run.json').write_text(json.dumps(run), encoding='utf-8')
            with self.assertRaisesRegex(InputError,'positions'):
                read_qe_phonons(root,frequency_tolerance_thz=1e-5,reference=reference)

    def test_nac_finite_tensor_and_thermal_inverse_transform(self):
        from salmonpy.qe_phonons import read_qe_phonons
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            reference=self.fixture(root)
            run=json.loads((root/'run.json').read_text(encoding='utf-8'))
            run['dielectric']='auto'
            plan = json.loads((root/'source-plan.json').read_text(encoding='utf-8'))
            plan['dielectric'] = 'auto'
            (root/'source-plan.json').write_text(json.dumps(plan), encoding='utf-8')
            run['plan_manifest_sha256'] = hashlib.sha256((root/'source-plan.json').read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(run), encoding='utf-8')
            nac={'dielectric':np.eye(3)*4.,'born':[np.eye(3)*.11,-np.eye(3)*.09]}
            original_born=np.array(nac['born']).copy()
            data=read_qe_phonons(root,frequency_tolerance_thz=1e-4,reference=reference,nac=nac)
            self.assertEqual(data.report['NAC'],'attached; Gamma TO')
            np.testing.assert_allclose(data.report['born_charge_sum_after_ASR'],0,atol=1e-15)
            np.testing.assert_array_equal(nac['born'],original_born)
            model=data.to_model()
            self.assertEqual(len(model.frequencies_thz),9)
            expected=data.phonopy.run_qpoints([[0,0,0],[.5,0,0]]).frequencies.ravel()
            np.testing.assert_allclose(np.sort(model.frequencies_thz),np.sort(expected[expected>1e-4]),atol=2e-7,rtol=1e-10)
            for eps in (np.eye(3)*-1,np.full((3,3),np.nan)):
                with self.assertRaises(InputError):
                    read_qe_phonons(root,frequency_tolerance_thz=1e-4,reference=reference,nac={**nac,'dielectric':eps})

    def test_default_ase_PH_log_reader_and_corrupt_results(self):
        from salmonpy.qe_phonons import read_qe_phonons
        from salmonpy.errors import InputError
        from phonopy.physical_units import get_physical_units
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            reference=self.fixture(root)
            (root/'scf.out').write_text(f'celldm(1)= {5/get_physical_units().Bohr:.16g}\n', encoding='utf-8')
            text=''
            for q, frequencies in zip(reference['qpoints'],reference['frequencies_thz']):
                text+=f'Calculation of q = {q[0]:.8f} {q[1]:.8f} {q[2]:.8f}\n'
                text+='Diagonalizing the dynamical matrix\n**********\n'
                for i,freq in enumerate(frequencies):
                    text+=f'freq ( {i+1}) = {freq:.12f} [THz] = 0.0 [cm-1]\n'
                text+='**********\n'
            nac_text='Dielectric constant in cartesian axis\n4.0 0.0 0.0\n0.0 4.0 0.0\n0.0 0.0 4.0\n'
            nac_text+='Effective charges (d P / du)\n'
            for atom,charge in ((1,.1),(2,-.1)):
                nac_text+=f'atom {atom} Si\n'
                for axis,row in zip('xyz',np.eye(3)*charge):
                    nac_text+=f'P{axis} ( {row[0]} {row[1]} {row[2]} )\n'
            text+=nac_text+'end tensor block\n'
            (root/'ph.out').write_text(text, encoding='utf-8')
            run=json.loads((root/'run.json').read_text(encoding='utf-8'))
            run['dielectric']='auto'
            plan = json.loads((root/'source-plan.json').read_text(encoding='utf-8'))
            plan['dielectric'] = 'auto'
            (root/'source-plan.json').write_text(json.dumps(plan), encoding='utf-8')
            run['plan_manifest_sha256'] = hashlib.sha256((root/'source-plan.json').read_bytes()).hexdigest()
            (root/'run.json').write_text(json.dumps(run), encoding='utf-8')
            data=read_qe_phonons(root,frequency_tolerance_thz=1e-5)
            self.assertEqual(len(data.report['qpoints_fractional']),2)
            self.assertEqual(data.report['NAC'],'attached; Gamma TO')
            force_text=text.replace('Effective charges (d P / du)','Effective charges (d Force / dE)')
            for axis in 'xyz':
                force_text=force_text.replace('P'+axis+' (','E'+axis+' (')
            (root/'ph.out').write_text(force_text, encoding='utf-8')
            data=read_qe_phonons(root,frequency_tolerance_thz=1e-5)
            self.assertEqual(data.report['Born_input_algorithm'],'borneffcharge')
            (root/'ph.out').write_text(force_text.split('Dielectric constant')[0], encoding='utf-8')
            with self.assertRaisesRegex(InputError,'automatic NAC'):
                read_qe_phonons(root,frequency_tolerance_thz=1e-5)
            disabled=read_qe_phonons(root,frequency_tolerance_thz=1e-5,nac='none')
            self.assertTrue(disabled.report['NAC_disabled_on_import'])
            self.assertIsNone(disabled.phonopy.nac_params)
            (root/'ph.out').write_text(force_text, encoding='utf-8')
            (root/'force_constants.fc').write_text('modified', encoding='utf-8')
            with self.assertRaisesRegex(InputError,'SHA256'):
                read_qe_phonons(root,frequency_tolerance_thz=1e-5)

    def test_unstable_modes_not_hidden_by_matching_reference(self):
        from salmonpy.qe_phonons import read_qe_phonons
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            reference=self.fixture(root)
            # Negate the synthetic FC: matching negative reference frequencies
            # must not turn an unstable crystal into a valid thermal model.
            lines=(root/'force_constants.fc').read_text(encoding='utf-8').splitlines()
            # q2r records are block header + two translations after 9 header lines.
            for offset in range(9,len(lines),3):
                for index in (offset+1,offset+2):
                    fields=lines[index].split()
                    fields[3]=str(-float(fields[3]))
                    lines[index]=' '.join(fields)
            text='\n'.join(lines)+'\n'
            (root/'force_constants.fc').write_text(text, encoding='utf-8')
            run=json.loads((root/'run.json').read_text(encoding='utf-8'))
            run['force_constants_sha256']=hashlib.sha256(text.encode()).hexdigest()
            (root/'run.json').write_text(json.dumps(run), encoding='utf-8')
            negative={**reference,'frequencies_thz':-np.array(reference['frequencies_thz'])}
            with self.assertRaisesRegex(InputError,'unstable'):
                read_qe_phonons(root,frequency_tolerance_thz=1e-5,reference=negative)

    def test_QE_NAC_input_and_qgrid_mismatch_rejected(self):
        from salmonpy.qe_phonons import read_qe_phonons
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            reference=self.fixture(root)
            original=(root/'force_constants.fc').read_text(encoding='utf-8')
            text=original.replace('\nF\n','\nT\n')
            (root/'force_constants.fc').write_text(text, encoding='utf-8')
            run=json.loads((root/'run.json').read_text(encoding='utf-8'))
            run['force_constants_sha256']=hashlib.sha256(text.encode()).hexdigest()
            (root/'run.json').write_text(json.dumps(run), encoding='utf-8')
            with self.assertRaisesRegex(InputError,'QE NAC'):
                read_qe_phonons(root,frequency_tolerance_thz=1e-5,reference=reference)
            (root/'force_constants.fc').write_text(original, encoding='utf-8')
            run['force_constants_sha256']=hashlib.sha256(original.encode()).hexdigest()
            run['qgrid']=[3,1,1]
            (root/'run.json').write_text(json.dumps(run), encoding='utf-8')
            with self.assertRaisesRegex(InputError,'qgrid'):
                read_qe_phonons(root,frequency_tolerance_thz=1e-5,reference=reference)
