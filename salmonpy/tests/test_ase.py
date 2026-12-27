import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

HAS_ASE=importlib.util.find_spec('ase') and importlib.util.find_spec('f90nml')

@unittest.skipUnless(HAS_ASE,'optional ASE dependencies')
class ASEBridgeTest(unittest.TestCase):
    def test_structure_units_and_mismatch(self):
        from salmonpy.ase import atoms_from_initial, validate_structure, BOHR_ANGSTROM
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            text="""&calculation theory='dft' /
&system yn_periodic='y', al_vec1=4,0,0, al_vec2=1,5,0, al_vec3=0,1,6, natom=2 /
&pseudo izatom(1)=14 /
&atomic_red_coor
'Si' 0 0 0 1
'Si' .25 .25 .25 1
/
"""
            initial=SimpleNamespace(_input=text,_snapshot=Path(tmp))
            atoms=atoms_from_initial(initial)
            np.testing.assert_allclose(atoms.cell.array, np.array([[4,0,0],[1,5,0],[0,1,6]])*BOHR_ANGSTROM)
            np.testing.assert_allclose(atoms.get_scaled_positions(),[[0,0,0],[.25,.25,.25]])
            validate_structure(initial,atoms)
            changed=atoms.copy();changed.positions[1,0]+=.01
            with self.assertRaisesRegex(ValueError,'positions'):validate_structure(initial,changed)
            changed=atoms.copy();changed.numbers[0]=6
            with self.assertRaisesRegex(ValueError,'species'):validate_structure(initial,changed)
            changed=atoms.copy();changed.cell[0,0]+=.01
            with self.assertRaisesRegex(ValueError,'cell'):validate_structure(initial,changed)

    def test_disconnected_path_and_energy_axes(self):
        from ase.cell import Cell
        from salmonpy.ase import explicit_path, to_ase_band_structure, BOHR_ANGSTROM
        from salmonpy.bands import BandStructure,HARTREE_EV
        cell=Cell([[4.,0,0],[1.,5.,0],[0,1.,6.]])
        specials={'G':[0,0,0],'X':[.5,0,0],'M':[.5,.5,0],'R':[.5,.5,.5]}
        path=cell.bandpath('GX,MR',npoints=12,special_points=specials)
        copied=path.kpts.copy();p=explicit_path(path)
        np.testing.assert_array_equal(p.fractional,copied)
        reciprocal=2*np.pi*np.linalg.inv(cell.array/BOHR_ANGSTROM)
        energies=np.arange(len(copied)*3*2).reshape(len(copied),3,2)*.01
        bands=BandStructure(p.cartesian(reciprocal),energies)
        result=to_ase_band_structure(bands,path,reference_ev=2.5)
        np.testing.assert_array_equal(result.energies,energies.transpose(2,0,1)*HARTREE_EV)
        self.assertEqual(result.reference,2.5)
        self.assertEqual(result.path.path,'GX,MR')
        path.kpts[0,0]=.25
        np.testing.assert_array_equal(result.path.kpts,copied)
        np.testing.assert_array_equal(p.fractional,copied)
        with self.assertRaisesRegex(ValueError,'k'):to_ase_band_structure(bands,path,reference_ev=0)

    def test_cartesian_angstrom_file_and_periodic_equivalence(self):
        from salmonpy.ase import atoms_from_initial, validate_structure
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'atoms.txt').write_text("'Si' 1 2 3 1\n", encoding='utf-8')
            initial=SimpleNamespace(_snapshot=root,_input="""&calculation theory='dft' /
&units unit_system='A_eV_fs' /
&system yn_periodic='y', al=4,5,6, natom=1, file_atom_coor='atoms.txt' /
&pseudo izatom(1)=14 /
""")
            atoms=atoms_from_initial(initial)
            np.testing.assert_allclose(atoms.positions,[[1,2,3]])
            np.testing.assert_allclose(atoms.cell.array,np.diag([4,5,6]))
            atoms.positions[0]+=atoms.cell[1]
            validate_structure(initial,atoms)
            atoms.pbc[2]=False
            with self.assertRaisesRegex(ValueError,'periodic'):validate_structure(initial,atoms)

    def test_ase_bohr_roundoff_accepted_consistently(self):
        from ase.cell import Cell
        from ase.units import Bohr
        from salmonpy.ase import to_ase_band_structure
        from salmonpy.bands import BandStructure
        path=Cell(np.eye(3)*10.26*Bohr).bandpath('GX',npoints=5)
        native=BandStructure(path.kpts*(2*np.pi/10.26),np.zeros((len(path.kpts),2,1)))
        result=to_ase_band_structure(native,path,reference_ev=0)
        np.testing.assert_array_equal(result.path.kpts,path.kpts)

    def test_dft_model_from_atoms_is_independent(self):
        from ase import Atoms
        from salmonpy.ase import dft_from_atoms,BOHR_ANGSTROM
        from salmonpy.dft import Pseudopotential
        atoms=Atoms('Si',positions=[[0,0,0]],cell=np.eye(3)*5,pbc=True)
        pseudo=Pseudopotential(14,2,'_rps.dat',b'2000 .01 2 4.0\n')
        args=dict(pseudopotentials=[pseudo],electrons=4,states=8,grid=[12]*3,kmesh=[2]*3)
        model=dft_from_atoms(atoms,**args)
        tb=dft_from_atoms(atoms,**args,xc='tbmbj',cval=1.2)
        self.assertEqual(tb.cval,1.2)
        self.assertIn("xc='tbmbj'",tb.input_text())
        atoms.positions[0,0]=1
        np.testing.assert_array_equal(model.fractional_positions,[[0,0,0]])
        np.testing.assert_allclose(model.cell,np.eye(3)*5/BOHR_ANGSTROM)
        atoms.set_initial_magnetic_moments([1])
        with self.assertRaises(ValueError):dft_from_atoms(atoms,**args)
        atoms.set_initial_magnetic_moments([0]);atoms.pbc[2]=False
        with self.assertRaises(ValueError):dft_from_atoms(atoms,**args)

@unittest.skipUnless(HAS_ASE, 'optional ASE dependencies')
class ASEOpticalTest(unittest.TestCase):
    def inputs(self):
        from ase import Atoms
        from salmonpy.dft import Pseudopotential
        atoms = Atoms('Si2', scaled_positions=[[0,0,0],[.25,.25,.25]], cell=np.eye(3)*5, pbc=True)
        options = dict(pseudopotentials=[Pseudopotential(14,2,'_rps.dat',b'2000 .01 2 4.0\n')],
                       states=8, grid=(12,12,12), kmesh=(2,2,2))
        return atoms, options

    def test_neutral_count_and_explicit_mismatch(self):
        from salmonpy.ase import dft_from_atoms
        atoms, options = self.inputs()
        self.assertEqual(dft_from_atoms(atoms, **options).electrons, 8)
        self.assertEqual(dft_from_atoms(atoms, electrons=8, **options).electrons, 8)
        for count in (4, 10, True, 8.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                dft_from_atoms(atoms, electrons=count, **options)

    def test_optical_entry_composes_existing_runner(self):
        from unittest.mock import patch
        from salmonpy.ase import tddft_from_atoms
        from salmonpy.dft import DFT, GroundStateResult, SCFSettings
        from salmonpy.fdtd import SalmonExecutable
        atoms, options = self.inputs()
        with tempfile.TemporaryDirectory() as tmp:
            engine = SalmonExecutable(Path(tmp)/'fake', '0'*64)
            gs = GroundStateResult(Path(tmp)/'gs', -1., 10)
            marker = object()
            scf = SCFSettings(tolerance=1e-10)
            with patch.object(DFT, 'run', return_value=gs) as run, patch.object(GroundStateResult, 'tddft_initial_state', return_value=marker) as load:
                initial = tddft_from_atoms(atoms, gs.directory, executable=engine, max_steps=20,
                                          threads=2, timeout=60., scf=scf, **options)
                self.assertIs(initial, marker)
                run.assert_called_once_with(engine, gs.directory, scf=scf, threads=2, timeout=60.)
                load.assert_called_once_with(executable=engine, max_steps=20, threads=2, timeout=60.)
            for extra in ({'max_steps':0}, {'threads':0}, {'electrons':4}):
                with patch.object(DFT, 'run') as run, self.assertRaises(ValueError):
                    tddft_from_atoms(atoms, gs.directory, executable=engine, **options, **extra)
                run.assert_not_called()


@unittest.skipUnless(HAS_ASE and importlib.util.find_spec('seekpath'),'optional automatic band paths')
class AutomaticBandPathTests(unittest.TestCase):
    def test_si_and_rotated_cell_keep_original_coordinates(self):
        from ase.build import bulk
        import seekpath
        from salmonpy.ase import automatic_bandpath, explicit_path
        atoms=bulk('Si','diamond',a=5.43)
        for rotated in (False,True):
            if rotated:atoms.rotate(27.,'z',rotate_cell=True)
            before=atoms.copy()
            path=automatic_bandpath(atoms,reference_distance=.1)
            direct=seekpath.get_explicit_k_path_orig_cell((atoms.cell.array,atoms.get_scaled_positions(),atoms.numbers),reference_distance=.1)
            np.testing.assert_allclose(path.kpts,direct['explicit_kpoints_rel'],atol=1e-14)
            np.testing.assert_array_equal(explicit_path(path).fractional,path.kpts)
            self.assertIn(',',path.path)
            self.assertIn('G',path.special_points)
            np.testing.assert_array_equal(atoms.cell.array,before.cell.array)
            np.testing.assert_array_equal(atoms.positions,before.positions)
            path.get_linear_kpoint_axis()

    def test_noncentrosymmetric_time_reversal_and_supercell_labels(self):
        from ase.build import bulk
        from salmonpy.ase import automatic_bandpath
        from ase.dft.kpoints import parse_path_string
        path=automatic_bandpath(bulk('GaAs','zincblende',a=5.6),with_time_reversal=False)
        self.assertIn('Xp',path.special_points)
        names=[name for branch in parse_path_string(path.path) for name in branch]
        self.assertTrue(set(names)<=path.special_points.keys())
        path.get_linear_kpoint_axis()
        with self.assertWarnsRegex(UserWarning,'supercell'):
            superpath=automatic_bandpath(bulk('Si','diamond',a=5.43).repeat((2,1,1)))
        self.assertGreater(len(superpath.kpts),2)

    def test_validation_and_magnetic_warning(self):
        from ase.build import bulk
        from salmonpy.ase import automatic_bandpath
        atoms=bulk('Ni','fcc',a=3.5)
        for kwargs in ({'reference_distance':0.},{'symprec':float('nan')},{'with_time_reversal':1}):
            with self.assertRaises(ValueError):automatic_bandpath(atoms,**kwargs)
        slab=atoms.copy();slab.pbc[2]=False
        with self.assertRaisesRegex(ValueError,'periodic'):automatic_bandpath(slab)
        atoms.set_initial_magnetic_moments([.6])
        with self.assertWarnsRegex(UserWarning,'magnetic'):
            path=automatic_bandpath(atoms,with_time_reversal=False)
        self.assertGreater(len(path.kpts),2)

    def test_auto_run_uses_exact_path_and_records_generation(self):
        from ase.build import bulk
        from salmonpy.ase import run_bands, BOHR_ANGSTROM
        from salmonpy.bands import BandInitialState, BandStructure
        from types import SimpleNamespace
        from unittest.mock import patch
        from ase.io.jsonio import decode
        atoms=bulk('Si','diamond',a=5.43)
        initial=object.__new__(BandInitialState)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def run(path,directory,**options):
                k=path.cartesian(2*np.pi*np.linalg.inv(atoms.cell.array/BOHR_ANGSTROM))
                return SimpleNamespace(directory=root,bands=BandStructure(k,np.zeros((len(k),2,1))))
            with patch('salmonpy.ase.validate_structure'),patch('salmonpy.ase.atoms_from_initial',return_value=atoms),patch.object(BandInitialState,'run',side_effect=run) as native:
                result=run_bands(initial,atoms,directory=root,reference_ev=0.,path_options={'reference_distance':.1})
                self.assertEqual(native.call_count,1)
                np.testing.assert_array_equal(result.band_structure.path.cell.array,atoms.cell.array)
            record=decode((root/'ase-input.json').read_text(encoding='utf-8'))
            self.assertEqual(record['path_generation']['method'],'seekpath-hpkot-original-cell')
            self.assertEqual(record['path_generation']['reference_distance'],.1)

    def test_ase_band_research_export_uses_saved_reference_and_evidence(self):
        from types import SimpleNamespace
        from ase.build import bulk
        from ase.io.jsonio import encode
        from ase.spectrum.band_structure import BandStructure as ASEBands
        from salmonpy.ase import ASEBandRun
        from salmonpy.outputs import save_research_record, read_research_record
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atoms = bulk('Si','diamond',a=5.43)
            path = atoms.cell.bandpath('GX',npoints=3)
            bands = ASEBands(path,np.zeros((1,len(path.kpts),2)),reference=1.25)
            bands.write(str(root/'ase-bands.json'))
            (root/'ase-input.json').write_text(encode({'reference_ev':1.25,'path_generation':{'method':'explicit'}}), encoding='utf-8')
            def export(**kwargs):
                return {'conditions':{},'results':{},'convergence':{'status':'not-assessed'},'cost':{},'artifacts':{},'outcome':'completed'}
            changed_view = ASEBands(path,np.zeros((1,len(path.kpts),2)),reference=99.)
            result = ASEBandRun(SimpleNamespace(directory=root,research_record_data=export),changed_view)
            data = result.research_record_data()
            self.assertEqual(data['results']['ase_bands']['reference_ev'],1.25)
            self.assertEqual(data['results']['ase_bands']['unit'],'eV')
            save_research_record(root/'record.json',material={'id':'synthetic'},**data)
            read_research_record(root/'record.json')
            (root/'ase-input.json').write_text(encode({'reference_ev':7.}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'reference differs'):
                result.research_record_data()
