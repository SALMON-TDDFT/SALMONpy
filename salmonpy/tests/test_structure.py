import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
from salmonpy.errors import InputError


@unittest.skipUnless(importlib.util.find_spec('ase'), 'optional ASE')
class StructureTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('salmonpy.structure'), 'structure preparation missing')
        from salmonpy import structure
        self.api=structure
        from ase import Atoms
        self.atoms=Atoms('Si2',positions=[[0,0,0],[1,2,3]],cell=[5,6,7],pbc=True)

    def test_atoms_are_detached_without_wrapping(self):
        self.atoms.positions[0]=[-1,0,0]
        value=self.api.StructureInput.from_atoms(self.atoms)
        self.atoms.positions[:]=0
        np.testing.assert_array_equal(value.atoms.positions[0],[-1,0,0])
        changed=value.atoms; changed.positions[:]=9
        np.testing.assert_array_equal(value.atoms.positions[0],[-1,0,0])
        self.assertEqual(value.record()['atom_count'],2)

    def test_file_frame_and_hash(self):
        from ase.io import write
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'super@cell.xyz'
            second=self.atoms.repeat((2,1,1))
            write(path,[self.atoms,second],format='extxyz')
            value=self.api.StructureInput.from_file(path,format='extxyz',index=1)
            self.assertEqual(len(value.atoms),4)
            np.testing.assert_allclose(value.atoms.cell.array,second.cell.array)
            self.assertEqual(value.record()['sha256'],hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(value.record()['index'],1)
            self.assertNotIn(tmp,str(value.record()))
            with self.assertRaises(InputError): self.api.StructureInput.from_file(path,format='auto')
            with self.assertRaises(InputError): self.api.StructureInput.from_file(path,format='extxyz',index=-1)

    def test_grid_ceiling_alignment_and_units(self):
        selection=self.api.grid_from_spacing(self.atoms.cell.array,spacing=0.4,unit='angstrom')
        self.assertEqual(selection.counts,(13,15,18))
        np.testing.assert_allclose(selection.actual_spacing_angstrom,np.array([5,6,7])/selection.counts)
        self.assertTrue(all(h<=.4 for h in selection.actual_spacing_angstrom))
        aligned=self.api.grid_from_spacing(self.atoms.cell.array,spacing=.4,unit='angstrom',multiples=(4,2,4))
        self.assertEqual(aligned.counts,(16,16,20))
        from salmonpy.ase import BOHR_ANGSTROM
        same=self.api.grid_from_spacing(self.atoms.cell.array,spacing=.4/BOHR_ANGSTROM,unit='bohr')
        self.assertEqual(same.counts,selection.counts)
        with self.assertRaises(AttributeError): selection.counts=(1,1,1)

    def test_grid_rejects_invalid_geometry_and_settings(self):
        cell=self.atoms.cell.array
        for width in (0,-1,float('nan'),True,[.1,.2],1e-300):
            with self.assertRaises(InputError): self.api.grid_from_spacing(cell,spacing=width,unit='angstrom')
        for bad in (np.zeros((3,3)), [[5,1,0],[0,6,0],[0,0,7]],np.diag([-5,6,7])):
            with self.assertRaises(InputError): self.api.grid_from_spacing(bad,spacing=.4,unit='angstrom')
        with self.assertRaises(InputError): self.api.grid_from_spacing(cell,spacing=.4,unit='nm')
        with self.assertRaises(InputError): self.api.grid_from_spacing(cell,spacing=.4,unit='angstrom',multiples=(0,1,1))

    def test_dft_width_matches_explicit_counts(self):
        from salmonpy.ase import dft_from_atoms
        from salmonpy.dft import Pseudopotential
        with tempfile.TemporaryDirectory() as tmp:
            # Use the same minimal KY fixture pattern as existing DFT tests.
            path=Path(tmp)/'Si_rps.dat'
            path.write_text('1 0.1 2 4\n', encoding='utf-8')
            pseudo=Pseudopotential.from_file(path,atomic_number=14,local_channel=2)
            args=dict(pseudopotentials=[pseudo],states=4,kmesh=(1,1,1))
            old=dft_from_atoms(self.atoms,grid=(13,15,18),**args)
            new=dft_from_atoms(self.atoms,grid_spacing=.4,grid_spacing_unit='angstrom',**args)
            self.assertEqual(old.input_text(),new.input_text())
            for extra in ({'grid':(13,15,18),'grid_spacing':.4,'grid_spacing_unit':'angstrom'},
                          {'grid_spacing':.4},{}):
                with self.assertRaises(InputError): dft_from_atoms(self.atoms,**args,**extra)

    def test_cif_preserves_expanded_cell(self):
        from ase.io import write
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'cell.cif'
            write(path,self.atoms,format='cif')
            value=self.api.StructureInput.from_file(path,format='cif')
            np.testing.assert_allclose(value.atoms.cell.array,self.atoms.cell.array,atol=1e-12)
            np.testing.assert_allclose(value.atoms.positions,self.atoms.positions,atol=1e-12)

    def test_grid_requires_scalar_or_three_values(self):
        with self.assertRaises(InputError):
            self.api.grid_from_spacing(self.atoms.cell.array,spacing=[.4],unit='angstrom')

    def test_nested_metadata_is_independent(self):
        self.atoms.info['nested']={'values':[1]}
        value=self.api.StructureInput.from_atoms(self.atoms)
        self.atoms.info['nested']['values'][0]=2
        self.assertEqual(value.atoms.info['nested']['values'],[1])
        copied=value.atoms; copied.info['nested']['values'][0]=3
        self.assertEqual(value.atoms.info['nested']['values'],[1])

    def test_partial_occupancy_is_rejected_by_loader_and_dft(self):
        from salmonpy.ase import dft_from_atoms
        self.atoms.info['occupancy']={'0':{'Si':.6,'Ge':.4}}
        with self.assertRaisesRegex(InputError,'occupancy'):
            self.api.StructureInput.from_atoms(self.atoms)
        with self.assertRaisesRegex(InputError,'occupancy'):
            dft_from_atoms(self.atoms,pseudopotentials=[],states=4,kmesh=(1,1,1),grid=(8,8,8))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'mixed.cif'
            path.write_text('''data_test
_cell_length_a 5
_cell_length_b 5
_cell_length_c 5
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Si1 Si 0 0 0 0.6
Ge1 Ge 0 0 0 0.4
''', encoding='utf-8')
            with self.assertRaisesRegex(InputError,'occupancy'):
                self.api.StructureInput.from_file(path,format='cif')


@unittest.skipUnless(importlib.util.find_spec('ase'), 'optional ASE')
class MaterialsProjectTests(unittest.TestCase):
    def test_explicit_request_is_detached_and_records_no_credentials(self):
        from types import SimpleNamespace
        from unittest.mock import Mock,patch
        from ase import Atoms
        from salmonpy.structure import StructureInput
        structure=SimpleNamespace(is_ordered=True,as_dict=lambda:{'sites':[{'label':'Si'}]})
        client=Mock()
        client.__enter__=Mock(return_value=client)
        client.__exit__=Mock(return_value=False)
        client.get_structure_by_material_id.return_value=structure
        client.get_material_id_references.return_value=['example citation']
        client.db_version='2026_11_12'
        constructor=Mock(return_value=client)
        adapter=SimpleNamespace(get_atoms=lambda raw:Atoms('Si2',positions=[[0,0,0],[1,1,1]],cell=[5]*3,pbc=True))
        modules={'mp_api':SimpleNamespace(),'mp_api.client':SimpleNamespace(MPRester=constructor),
                 'pymatgen':SimpleNamespace(),'pymatgen.io':SimpleNamespace(),
                 'pymatgen.io.ase':SimpleNamespace(AseAtomsAdaptor=adapter)}
        with patch.dict('sys.modules',modules):
            with self.assertRaises(InputError):StructureInput.from_materials_project('mp-149')
            for invalid in ('Si', 'mp-', '../mp-149'):
                with self.assertRaises(InputError):
                    StructureInput.from_materials_project(invalid,allow_download=True)
            constructor.assert_not_called()
            value=StructureInput.from_materials_project('mp-149',allow_download=True,
                                                        api_key='do-not-log-credential')
        client.get_structure_by_material_id.assert_called_once_with('mp-149',final=True,conventional_unit_cell=False)
        self.assertEqual(value.record()['material_id'],'mp-149')
        self.assertEqual(value.record()['database_version'],'2026_11_12')
        self.assertNotIn('do-not-log-credential',str(value.record()))
        atoms=value.atoms;atoms.positions[:]=0
        self.assertEqual(value.atoms.positions[1,0],1)
        client.get_structure_by_material_id.side_effect=RuntimeError('secret=do-not-log-credential')
        with patch.dict('sys.modules',modules):
            with self.assertRaisesRegex(Exception,'request failed') as error:
                StructureInput.from_materials_project('mp-149',allow_download=True,api_key='do-not-log-credential')
        self.assertNotIn('do-not-log-credential',str(error.exception))


@unittest.skipUnless(importlib.util.find_spec('ase'), 'optional ASE')
class MaterialsProjectAdapterTests(unittest.TestCase):
    def test_real_pymatgen_conversion_and_source_hash(self):
        try:
            from pymatgen.core import Structure,Lattice
            import mp_api.client
        except ImportError:
            self.skipTest('optional mp-api/pymatgen needed')
        from unittest.mock import Mock,patch
        import json
        from salmonpy.structure import StructureInput
        from salmonpy.preparation import prepare_material_sources,verify_material_sources
        raw=Structure(Lattice.cubic(5.43),['Si','Si'],[[0,0,0],[.25,.25,.25]])
        client=Mock()
        client.__enter__=Mock(return_value=client);client.__exit__=Mock(return_value=False)
        client.get_structure_by_material_id.return_value=raw
        client.get_material_id_references.return_value=['synthetic citation']
        client.db_version='synthetic-db'
        with patch.object(mp_api.client,'MPRester',return_value=client):
            result=StructureInput.from_materials_project('mp-149',allow_download=True)
        np.testing.assert_array_equal(result.atoms.cell.array,raw.lattice.matrix)
        np.testing.assert_allclose(result.atoms.get_scaled_positions(),raw.frac_coords)
        record=result.record();record['references'].clear()
        self.assertEqual(result.record()['references'],['synthetic citation'])
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'bundle'
            prepare_material_sources(result,dest,material_id='synthetic-source',xc='PBE',relativity='scalar-relativistic')
            verified=verify_material_sources(dest)
            source=json.loads((dest/'structure-source.json').read_text(encoding='utf-8'))
            self.assertEqual(source['source_sha256'],verified['record']['files']['source-structure.json']['sha256'])

@unittest.skipUnless(importlib.util.find_spec('pymatgen') and importlib.util.find_spec('ase'), 'optional pymatgen/ASE')
class StructureExchangeTests(unittest.TestCase):
    def test_crystal_and_molecule_roundtrip_and_independence(self):
        from pymatgen.core import Lattice, Structure, Molecule
        from salmonpy.structure import StructureInput
        models = [
            Structure(Lattice([[4, 0, 0], [1, 5, 0], [0, 0, 6]]),
                      ['Si', 'Si'], [[-0.1, 0, 0], [0.5, 0.5, 0.5]],
                      site_properties={'label': ['first', 'second']}),
            Molecule(['O', 'H', 'H'], [[0, 0, 0], [0.7, 0, 0.6], [-0.7, 0, 0.6]],
                     site_properties={'label': ['oxygen', 'h1', 'h2']}),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for index, model in enumerate(models):
                value = StructureInput.from_pymatgen(model)
                expected = model.as_dict()
                if index == 0:
                    from salmonpy.structure import grid_from_spacing
                    with self.assertRaisesRegex(ValueError, 'axis-aligned'):
                        grid_from_spacing(value.atoms.cell.array, spacing=.4, unit='angstrom')
                    np.testing.assert_array_equal(value.atoms.cell.array, model.lattice.matrix)
                detached = value.to_pymatgen()
                detached.translate_sites([0], [0.1, 0, 0])
                self.assertEqual(value.to_pymatgen().as_dict(), expected)
                atoms = value.to_atoms()
                atoms.positions[:] = 0
                np.testing.assert_allclose(value.atoms.positions, model.cart_coords)
                path = Path(tmp) / f'{index}.json'
                value.write(path, format='pymatgen-json')
                restored = StructureInput.from_file(path, format='pymatgen-json')
                self.assertEqual(restored.to_pymatgen().as_dict(), expected)
                with self.assertRaises(FileExistsError):
                    value.write(path, format='pymatgen-json')

    def test_ase_conversion_and_explicit_file_formats(self):
        from ase import Atoms
        from salmonpy.structure import StructureInput
        for pbc in (True, False):
            atoms = Atoms('He', positions=[[-0.1, 0.2, 0.3]], cell=[4, 5, 6], pbc=pbc)
            value = StructureInput.from_atoms(atoms)
            np.testing.assert_allclose(value.to_pymatgen().cart_coords, atoms.positions)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'structure.xyz'
                value.write(path, format='extxyz')
                restored = StructureInput.from_file(path, format='extxyz')
                np.testing.assert_allclose(restored.atoms.positions, atoms.positions)
                np.testing.assert_array_equal(restored.atoms.pbc, atoms.pbc)
                np.testing.assert_allclose(restored.atoms.cell.array, atoms.cell.array)
