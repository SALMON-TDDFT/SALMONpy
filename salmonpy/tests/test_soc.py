from dataclasses import replace
import unittest
from pathlib import Path
import numpy as np
from salmonpy.dft import DFT, Pseudopotential
from salmonpy.errors import InputError


def potential(z, charge, soc=True):
    attributes = 'relativistic="full" has_so="T"' if soc else 'relativistic="scalar" has_so="F"'
    data = (f'<UPF version="2.0.1"><PP_HEADER pseudo_type="NC" is_paw="F" '
            f'is_ultrasoft="F" {attributes} z_valence="{charge}" functional="PBE"/>'
            + ('<PP_SPIN_ORB/>' if soc else '') + '</UPF>').encode()
    return Pseudopotential(z, 2, '.upf', data)


class SOCInputTests(unittest.TestCase):
    def test_molecular_spinor_hybrids_are_development_only(self):
        for xc in ('B3LYP','b3lyp3','b3lyp5','pbe0','hyb_gga_xc_pbe38',
                   'HYB_GGA_XC_CAM_B3LYP','hyb_gga_xc_lc_vv10','hyb_gga_xc_wb97x_v'):
            with self.subTest(xc=xc), self.assertRaisesRegex(InputError, 'development-only'):
                DFT.molecule([74,34], [[0,0,0],[0,0,3]], [16]*3,
                             [potential(74,14),potential(34,16)], electrons=30,
                             states=None, grid=[32]*3, spin_orbit=True, xc=xc)

    def test_legacy_molecular_spinor_rejected_before_library_access(self):
        from types import SimpleNamespace
        from salmonpy.native_gs import NativeGSSession
        session = SimpleNamespace(_live=lambda: None, comm=SimpleNamespace(allgather=lambda x: [x]),
                                  backend=SimpleNamespace(decomposition=(1,)*5))
        model = DFT.molecule([74, 34], [[0, 0, 0], [0, 0, 3]], [16]*3,
                             [potential(74,14,False), potential(34,16,False)],
                             electrons=30, states=60, grid=[32]*3)
        # Simulate a model deserialized without calling the current constructor.
        object.__setattr__(model, 'spin_orbit', True)
        with self.assertRaisesRegex(InputError, 'development-only'):
            NativeGSSession.run(session, model)

    def test_vv10_molecular_scope_and_coefficients(self):
        from types import SimpleNamespace
        from salmonpy.native_gs import _molecular_vv10
        model = DFT.molecule([74, 34], [[0, 0, 0], [0, 0, 3]], [16]*3,
                             [potential(74, 14, False), potential(34, 16, False)], electrons=30,
                             states=15, grid=[32]*3, spin_orbit=False)
        for name in ('hyb_gga_xc_lc_vv10', 'hyb_gga_xc_wb97x_v'):
            with self.assertRaisesRegex(InputError, 'molecular SOC'):
                replace(model, xc=name, spin_orbit=False,
                        pseudopotentials=[potential(74, 14, False), potential(34, 16, False)])
            with self.assertRaisesRegex(InputError, 'molecular SOC'):
                replace(self.model(), xc=name)
        with self.assertRaises(InputError):
            _molecular_vv10(SimpleNamespace(), name)

        def probe(raw, out):
            out[:] = values
            return status

        lib = SimpleNamespace(sp_gs_molecular_vv10=probe)
        status = 0
        for values in ((.3, .167, 1., 0., .01), (.3, .167, 1., 6., np.nan),
                       (.3, .167, 1., np.inf, .01), (.3, 1., .2, 6., .01)):
            with self.assertRaises(InputError):
                _molecular_vv10(lib, name)
        values = (.3, .167, 1., 6., .01)
        self.assertEqual(_molecular_vv10(lib, name), values)
        status = 1
        with self.assertRaises(InputError):
            _molecular_vv10(lib, name)

    def test_libxc_cam_parameters(self):
        from types import SimpleNamespace
        from salmonpy.native_gs import _libxc_cam
        name = 'hyb_gga_xc_cam_b3lyp'
        def probe(raw, out):
            self.assertEqual(raw, name.encode('ascii'))
            out[:] = coefficients
            return status
        lib = SimpleNamespace(sp_gs_libxc_cam=probe)
        status = 0
        coefficients = (.33, .19, .65)
        self.assertEqual(_libxc_cam(lib,name), dict(omega=.33,short_range=.19,long_range=.65))
        for coefficients in ((np.nan,0,1), (np.inf,0,1), (0,0,1), (.33,-.1,1),
                             (.33,.65,.19), (.33,.2,.2), (.33,0,np.nan), (.33,0,1.1)):
            with self.assertRaises(InputError):
                _libxc_cam(lib,name)
        status, coefficients = 2, (.34,.19,.65)
        self.assertEqual(_libxc_cam(lib,name)['kernel'], 'yukawa')
        status = 3
        with self.assertRaises(InputError):
            _libxc_cam(lib,name)
        status, coefficients = 1, (.33,.19,.65)
        with self.assertRaises(InputError):
            _libxc_cam(lib,name)
        with self.assertRaises(InputError):
            _libxc_cam(SimpleNamespace(),name)
        with self.assertWarns(RuntimeWarning):
            model = replace(self.model(), states=46, xc=name.upper())
        self.assertNotIn('exx_pre_scf_threshold=0', model.input_text())
        self.assertIn("xc='hyb_gga_xc_cam_b3lyp'", model.input_text())

    def test_named_libxc_hybrid(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.native_gs import _libxc_global_fraction
        with self.assertWarns(RuntimeWarning):
            model = replace(self.model(), states=46, xc='HYB_GGA_XC_PBE38')
        self.assertIn("xc='hyb_gga_xc_pbe38'", model.input_text())
        self.assertIn("method_mixing='simple_dm'", model.input_text())
        self.assertNotEqual(model._restart_signature(), replace(model,xc='pbe0')._restart_signature())
        for change in (dict(xc='hyb_gga_xc_bad\n'), dict(xc="hyb_gga_xc_x'"),
                       dict(xc='hyb_gga_xc_'+'x'*53), dict(xc='hyb_mgga_xc_m06'),
                       dict(states=92), dict(kmesh=(1,1,1)), dict(electronic_temperature_k=300)):
            with self.subTest(change=change), self.assertRaises(InputError):
                replace(model, **change)
        with self.assertRaises(InputError):
            _libxc_global_fraction(SimpleNamespace(),model.xc)
        for fraction in (-1.,0.,1.1,np.nan,np.inf):
            lib = SimpleNamespace(sp_gs_libxc_global_fraction=Mock(return_value=fraction))
            with self.assertRaises(InputError):
                _libxc_global_fraction(lib,model.xc)

    def test_periodic_soc_pbe0(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.native_gs import _pbe0_compute_api
        with self.assertWarns(RuntimeWarning):
            model = replace(self.model(), xc='pbe0', states=46)
        self.assertIn("method_mixing='simple_dm'", model.input_text())
        backend = SimpleNamespace(_fast_hse=True, decomposition=(4,1,1,1,1))
        lib = SimpleNamespace(sp_gs_pbe0_protocol=Mock(return_value=1))
        with self.assertRaises(InputError):
            _pbe0_compute_api(lib, backend, model)
        lib.sp_gs_soc_pbe0_protocol = Mock(return_value=1)
        _pbe0_compute_api(lib, backend, model)
        for xc in ('pbe0','hyb_gga_xc_pbe38','hyb_gga_xc_cam_b3lyp'):
            skew = replace(model,xc=xc,cell=[[6,1,0],[0,6,0],[0,0,40]])
            with self.assertRaises(InputError):
                replace(skew,cell=skew.cell[::-1])
            lib.sp_gs_soc_pbe0_protocol.return_value = 1
            with self.assertRaisesRegex(InputError,'protocol 2'):
                _pbe0_compute_api(lib,backend,skew)
            lib.sp_gs_soc_pbe0_protocol.return_value = 2
            _pbe0_compute_api(lib,backend,skew)
            self.assertIn('al_vec1=6.00000000000000000e+00,1.00000000000000000e+00',skew.input_text())
        for layout in ((5,1,1,1,1), (2,2,1,1,1), (2,1,2,1,1)):
            backend.decomposition = layout
            with self.assertRaises(InputError):
                _pbe0_compute_api(lib, backend, model)
        for change in (dict(states=92), dict(kmesh=(1,1,1)), dict(electronic_temperature_k=300),
                       dict(cell=[[6,1,0],[0,6,0],[0,0,0]])):
            with self.subTest(change=change), self.assertRaises(InputError):
                replace(model, **change)

    def test_hybrid_preparation_records_checked_gs_protocols(self):
        import json, tempfile, warnings
        from salmonpy.preparation import prepare_dft
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            soc = replace(self.model(), states=46, xc='hyb_gga_xc_b3lyp')
        hexagonal = np.array([[6.2,0,0],[-3.1,6.2*3**.5/2,0],[0,0,40.]])
        scalar = replace(soc, spin_orbit=False, states=23,
                         pseudopotentials=[potential(74,14,False),potential(34,16,False)])
        molecule = DFT.molecule([74, 34], [[0, 0, 0], [0, 0, 3]], [16]*3,
                                [potential(74, 14, False), potential(34, 16, False)], electrons=30,
                                states=15, grid=[32]*3, spin_orbit=False, xc='pbe0')
        cases = [(soc, 'required_gs_soc_pbe0_protocol', 1),
                 (replace(soc, cell=hexagonal), 'required_gs_soc_pbe0_protocol', 2),
                 (replace(soc, xc='pbe0'), 'required_gs_soc_pbe0_protocol', 1),
                 (scalar, 'required_gs_pbe0_protocol', 1),
                 (molecule, 'required_gs_molecular_pbe0_protocol', 1)]
        protocols = ('required_gs_soc_pbe0_protocol', 'required_gs_pbe0_protocol',
                     'required_gs_molecular_pbe0_protocol')
        for model, key, version in cases:
            with self.subTest(xc=model.xc, key=key, version=version), tempfile.TemporaryDirectory() as tmp:
                prepared = prepare_dft(model, Path(tmp)/'prepared')
                record = json.loads((prepared/'salmonpy-prepared-dft.json').read_text(encoding='utf-8'))
                self.assertEqual({k: record[k] for k in protocols if k in record}, {key: version})
                self.assertEqual(record['required_runtime_profile'], 'fast-pr')

    def test_libxc_hybrid_entry_points_are_checked_separately(self):
        import ctypes as c
        from types import SimpleNamespace
        from salmonpy.native_gs import NativeGSSession, _libxc_hybrid_parameters
        def cam(raw, out):
            out[:] = (.33, .19, .65)
            return 0
        def global_fraction(raw):
            return .2 if raw == b'hyb_gga_xc_b3lyp' else -1.
        name = 'hyb_gga_xc_cam_b3lyp'
        with self.assertRaisesRegex(InputError, 'does not expose Libxc hybrid support'):
            _libxc_hybrid_parameters(SimpleNamespace(), name)
        with self.assertRaisesRegex(InputError, 'range-separated hybrid support'):
            _libxc_hybrid_parameters(SimpleNamespace(sp_gs_libxc_global_fraction=global_fraction), name)
        expected = ('erf', dict(omega=.33, short_range=.19, long_range=.65))
        self.assertEqual(_libxc_hybrid_parameters(SimpleNamespace(sp_gs_libxc_cam=cam), name), expected)
        both = SimpleNamespace(sp_gs_libxc_cam=cam, sp_gs_libxc_global_fraction=global_fraction)
        self.assertEqual(_libxc_hybrid_parameters(both, name), expected)
        self.assertEqual(_libxc_hybrid_parameters(both, 'hyb_gga_xc_b3lyp'), ('global', .2))

        listed = [b'HYB_GGA_XC_CAM_B3LYP', b'gga_x_pbe']
        def names(pointers):
            addresses = c.cast(pointers, c.POINTER(c.c_void_p))
            for i, value in enumerate(listed):
                c.memmove(addresses[i], value, len(value))
        lib = SimpleNamespace(xc_number_of_functionals=lambda: len(listed),
                              xc_maximum_name_length=lambda: 32,
                              xc_available_functional_names=names, sp_gs_libxc_cam=cam)
        session = SimpleNamespace(lib=lib, _live=lambda: None)
        session._libxc_hybrids = lambda query, symbol: NativeGSSession._libxc_hybrids(session, query, symbol)
        self.assertEqual(NativeGSSession.libxc_range_separated_hybrids(session), {name: expected[1]})
        with self.assertRaisesRegex(InputError, 'enumeration'):
            NativeGSSession.libxc_global_hybrids(session)

    def model(self):
        return DFT([74,34,34],np.diag([6.2,6.2,40.]),[[0,0,.5],[1/3,2/3,.42],[1/3,2/3,.58]],
                   [potential(74,14),potential(34,16)],electrons=46,states=92,
                   grid=[16,16,64],kmesh=[2,2,1],xc='libxc_pbe',spin_orbit=True)

    def test_material_validation_preparation_never_initializes_mpi(self):
        import importlib.util
        import io
        import json
        import tempfile
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from salmonpy.pseudopotentials import PseudopotentialReference
        tool=Path(__file__).resolve().parents[2]/'tools/validate_soc_material.py'
        spec=importlib.util.spec_from_file_location('soc_material_validation_test',tool)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);refs={}
            entries=[]
            for symbol,z,charge in [('W',74,14),('Se',34,16)]:
                pp=potential(z,charge)
                (root/(symbol+'.upf')).write_bytes(pp.data)
                refs[symbol]=PseudopotentialReference(symbol+'.upf',z,'https://example.org/'+symbol+'.upf',
                    pp.sha256,'test','synthetic fixture')
                entries.append(dict(catalog_id=symbol,file=symbol+'.upf',local_channel=2))
            model=self.model()
            config=dict(schema='salmonpy.soc-validation/1',material_id='synthetic-wse2',
                pseudopotentials=entries,numbers=list(model.numbers),cell_bohr=model.cell.tolist(),
                fractional_positions=model.fractional_positions.tolist(),electrons=46,states=92,
                grid=[16,16,64],kmesh=[2,2,1],xc='libxc_pbe',temperature_k=300,
                scf=dict(max_iterations=400,tolerance=1e-8),response=dict(steps=16,dt=.001,A=[1e-5,0,0]))
            path=root/'input.json';path.write_text(json.dumps(config), encoding='utf-8');output=root/'must-not-be-created'
            stdout=io.StringIO()
            import sys
            with patch('salmonpy.pseudopotentials.catalog_reference',side_effect=lambda name:refs[name]), \
                 patch.dict(sys.modules,{'mpi4py':None}), \
                 patch.object(sys,'argv',['validate_soc_material.py','missing-build.json',str(path),str(output)]), \
                 redirect_stdout(stdout):
                module.main()
            self.assertFalse(output.exists())
            self.assertIn('temperature_k=',stdout.getvalue())
            self.assertIn('nstate=92',stdout.getvalue())
            self.assertIn('no MPI initialization or calculation',stdout.getvalue())

    def test_shared_tddft_spin_pair_and_xc_contract(self):
        import tempfile
        from types import SimpleNamespace
        from salmonpy._shared_tddft import _profile
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            initial=SimpleNamespace(directory=root,input_file='rt.inp')
            text=self.model().input_text()
            (root/'rt.inp').write_text(text, encoding='utf-8')
            _profile(initial)
            for changed in (text.replace("spin='noncollinear'","spin='unpolarized'"),
                            text.replace("yn_spinorbit='y'","yn_spinorbit='n'"),
                            text.replace("xc='libxc_pbe'","xc='tbmbj'")):
                (root/'rt.inp').write_text(changed, encoding='utf-8')
                with self.assertRaises(InputError):_profile(initial)

    def test_soc_input_and_restart_identity(self):
        model=self.model()
        self.assertIn("spin='noncollinear'",model.input_text())
        self.assertIn("yn_spinorbit='y'",model.input_text())
        self.assertIn('num_kgrid=2,2,1',model.input_text())
        self.assertNotIn('yn_gamma_centered=',model.input_text())
        self.assertNotIn('dk_shift=',model.input_text())
        self.assertEqual(model._restart_signature()['spin_orbit'],True)
        self.assertTrue(model.pseudopotentials[0].has_spin_orbit)
        self.assertEqual(model.pseudopotentials[1].valence_electrons,16)
        with self.assertRaisesRegex(InputError,'states'):
            replace(model,states=23)
        with self.assertRaisesRegex(InputError,'spin_orbit'):
            replace(model,spin_orbit=False)
        with self.assertRaisesRegex(InputError,'spin_orbit'):
            replace(model,pseudopotentials=[potential(74,14,False),potential(34,16,False)])

    def test_scalar_input_stays_scalar(self):
        p=potential(14,4,False)
        model=DFT([14],np.eye(3)*10,[[0,0,0]],[p],4,8,[16]*3,[1]*3)
        self.assertIn("spin='unpolarized'",model.input_text())
        self.assertNotIn("yn_spinorbit='y'",model.input_text())
        self.assertFalse(p.has_spin_orbit)
        self.assertNotIn('spin_orbit',model._restart_signature())

    def test_catalog_never_substitutes_scalar_for_soc(self):
        from salmonpy.pseudopotentials import list_references, catalog_reference
        for element, charge in [('W',14),('Se',16)]:
            entries=list_references(element=element,xc='PBE',relativity='fully-relativistic')
            self.assertEqual(len(entries),1)
            reference=entries[0]
            self.assertTrue(reference.has_so)
            self.assertEqual(reference.valence_electrons,charge)
            self.assertEqual(catalog_reference(reference.catalog_id),reference)
            scalar=list_references(element=element,xc='PBE',relativity='scalar-relativistic')
            self.assertEqual(len(scalar),1)
            self.assertNotEqual(scalar[0].sha256,reference.sha256)
        self.assertEqual(list_references(element='W',xc='PZ',relativity='fully-relativistic'),())
        with self.assertRaises(InputError):catalog_reference('unknown')

    def test_pinned_reference_is_bound_to_potential_bytes(self):
        from salmonpy.pseudopotentials import PseudopotentialReference
        p=potential(74,14)
        ref=PseudopotentialReference('W.upf',74,'https://example.org/W.upf',p.sha256,'CC-BY-4.0','example')
        bound=replace(p,reference=ref)
        self.assertEqual(bound.reference.sha256,bound.sha256)
        with self.assertRaisesRegex(InputError,'identity'):
            replace(bound,data=p.data+b'changed')

    def test_soc_ase_preparation_never_runs_solver(self):
        import importlib.util, tempfile
        if importlib.util.find_spec('ase') is None:self.skipTest('optional ASE')
        from ase import Atoms
        from salmonpy.ase import dft_from_atoms
        from salmonpy.preparation import prepare_dft
        atoms=Atoms('WSe2',cell=[3.28,3.28,20.],scaled_positions=[[0,0,.5],[1/3,2/3,.58],[1/3,2/3,.42]],pbc=True)
        model=dft_from_atoms(atoms,pseudopotentials=[potential(74,14),potential(34,16)],
                             states=92,kmesh=(2,2,1),grid=(24,24,128),xc='libxc_pbe',spin_orbit=True)
        self.assertEqual(model.electrons,46)
        with tempfile.TemporaryDirectory() as tmp:
            from pathlib import Path
            prepared=prepare_dft(model,Path(tmp)/'prepared')
            self.assertIn("yn_spinorbit='y'",(prepared/'gs.inp').read_text(encoding='utf-8'))
            self.assertFalse((prepared/'stdout.log').exists())

    def test_nickel_metal_and_scf_conditions_are_explicit(self):
        from salmonpy.dft import SCFSettings
        from salmonpy.pseudopotentials import catalog_reference
        reference=catalog_reference('pseudodojo-pbe-0.4-fr-standard-ni')
        self.assertTrue(reference.has_so)
        self.assertEqual(reference.valence_electrons,18)
        self.assertEqual(reference.semicore_shells,('3s','3p'))
        self.assertEqual(reference.valence_configuration,'3s2 3p6 3d8 4s2')
        p=potential(28,18)
        model=DFT([28],np.array([[0,3.3,3.3],[3.3,0,3.3],[3.3,3.3,0]]),[[0,0,0]],[p],
                  18,36,[16]*3,[2]*3,xc='libxc_pbe',spin_orbit=True,electronic_temperature_k=300)
        scf=SCFSettings(max_iterations=3,mixing_method='simple_dm',mixing_rate=.2,
                        initial_wavefunction='random',random_seed=0)
        text=model.input_text(scf)
        for fragment in ("method_mixing='simple_dm'", "method_init_wf='random'",'iseed_number_change=0',
                         'temperature_k=3.00000000000000000e+02','num_kgrid=2,2,2'):
            self.assertIn(fragment,text)
        self.assertEqual(model._restart_signature()['electronic_temperature_k'],300)
        self.assertNotIn('dk_shift=',text)

    def test_soc_default_states_and_kelvin_temperature(self):
        model=replace(self.model(),states=None,electronic_temperature_k=300)
        self.assertEqual(model.states,2*model.electrons)
        self.assertIn('temperature_k=',model.input_text())
        with self.assertRaises(InputError):
            replace(model,electronic_temperature=.001)
