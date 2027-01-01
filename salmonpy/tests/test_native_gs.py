"""Public retained GS contracts; real MPI numerical tests live in tools."""
import importlib.util
from pathlib import Path
from unittest.mock import patch
import unittest


class NativeGSTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('f90nml'),'optional f90nml not installed')
    def test_existing_si_hse_sample_to_gamma_input(self):
        from salmonpy.dft import DFT, Pseudopotential, SCFSettings
        from salmonpy.gs_input import describe_gs_input
        import numpy as np
        root = Path(__file__).resolve().parents[2]
        samples = root/'runtime/sources/solver/samples'
        if not samples.exists():
            self.skipTest('source checkout required')
        pp = samples/'exercise_04_bulkSi_gs/Si_rps.dat'
        self.assertEqual(pp.read_bytes(), (root/'salmonpy/examples/si_intro_data/Si_rps.dat').read_bytes())
        original = describe_gs_input((samples/'hse_native/gs.inp').read_text(encoding='utf-8'),
                                     assets={'../Si_rps.dat': pp.read_bytes()}).settings
        self.assertEqual(original['k_sampling']['mesh'], (4,4,4))
        self.assertEqual(original['parallel']['nproc_k'], 8)
        grid = np.diag(original['cell_bohr']) / original['grid_spacing_bohr']
        np.testing.assert_allclose(grid, [12]*3)
        pseudo = original['pseudopotentials'][0]
        pot = Pseudopotential.from_file(pp, atomic_number=pseudo['atomic_number'],
                                        local_channel=pseudo['local_channel'])
        model = DFT(original['atomic_numbers'], original['cell_bohr'], original['fractional_positions'],
                    (pot,), original['electrons'], original['states'], tuple(map(round,grid)), (1,1,1),
                    xc=original['functional']['xc'])
        options = original['scf']
        self.assertEqual(options['nscf'], 150)
        scf = SCFSettings(max_iterations=600, tolerance=options['threshold'],
                          nscf_init_no_diagonal=options['nscf_init_no_diagonal'])
        self.assertNotIn('nscf_init_no_diagonal',model.input_text())
        with self.assertRaises(ValueError):
            SCFSettings(nscf_init_no_diagonal=-1)
        gamma = describe_gs_input(model.input_text(scf), assets={'pseudo1_rps.dat':pp.read_bytes()}).settings
        for key in ('atomic_numbers','electrons','states','cell_bohr','fractional_positions'):
            self.assertEqual(original[key], gamma[key])
        self.assertEqual(gamma['functional']['xc'], 'hse06')
        self.assertEqual(gamma['pseudopotentials'][0]['sha256'], pseudo['sha256'])
        self.assertEqual(gamma['k_sampling']['mesh'], (1,1,1))
        self.assertEqual(gamma['scf']['nscf_init_no_diagonal'], 0)
        self.assertEqual(gamma['scf']['nscf'], 600)

    def test_collective_run_archive(self):
        from contextlib import contextmanager
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.native_gs import NativeGSBackend
        from salmonpy.errors import InputError

        for failure in ('', 'peer', 'save'):
            traces = []
            for rank in range(2):
                events = []
                comm = SimpleNamespace(rank=rank, size=2, allgather=Mock(side_effect=lambda v:
                    [v,v] if isinstance(v, tuple) else [None, 'SCF not converged' if failure == 'peer' else None]))

                class State:
                    @property
                    def info(self):
                        events.append('info')
                        return SimpleNamespace(converged=not (rank and failure == 'peer'))

                    def export_archive(self, path):
                        events.append(path)
                        if failure == 'save':
                            raise OSError('save')
                        return 'archive' if rank == 0 else None

                @contextmanager
                def run(model, **kwargs):
                    self.assertFalse(kwargs['save_restart'])
                    try:
                        yield State()
                    finally:
                        events.append('release')

                @contextmanager
                def attach(ctx):
                    self.assertIs(ctx.solver_comm, comm)
                    self.assertEqual(ctx.group.role, 'material')
                    self.assertEqual(tuple(ctx.group.ranks), (0, 1))
                    try:
                        yield SimpleNamespace(run=run)
                    finally:
                        events.append('detach')

                backend = SimpleNamespace(open=attach)
                args = (backend, comm, 'model', 'GS')
                if failure:
                    with self.assertRaises(InputError if failure == 'peer' else OSError):
                        NativeGSBackend.run_archive(*args)
                else:
                    info, archive = NativeGSBackend.run_archive(*args)
                    self.assertTrue(info.converged)
                    self.assertEqual(archive, None if rank else 'archive')
                self.assertEqual(comm.allgather.call_count, 2)
                traces.append(events)
            expected = ['info'] + ([] if failure == 'peer' else ['GS']) + ['release', 'detach']
            self.assertEqual(traces, [expected, expected])

    def test_archive_destination_checked_before_scf(self):
        from unittest.mock import Mock
        from salmonpy.native_gs import NativeGSBackend
        backend = Mock()
        comm = Mock()
        comm.allgather.side_effect = lambda value: [value]
        with self.assertRaisesRegex(ValueError, 'destination'):
            NativeGSBackend.run_archive(backend, comm, 'model', __file__)
        comm.allgather.side_effect = lambda value: [value, ('other', None)]
        with self.assertRaisesRegex(ValueError, 'destination'):
            NativeGSBackend.run_archive(backend, comm, 'model', 'GS')
        backend.open.assert_not_called()

    def test_pz_molecular_transfer_requires_its_explicit_capability(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.isolated_tddft import _molecular_pz_api
        with self.assertRaisesRegex(ValueError, 'PZ'):
            _molecular_pz_api(SimpleNamespace())
        probe = Mock(return_value=0)
        library = SimpleNamespace(sp_molecular_gs_pz_protocol=probe)
        with self.assertRaisesRegex(ValueError, 'PZ'):
            _molecular_pz_api(library)
        probe.return_value = 1
        _molecular_pz_api(library)

    def test_molecular_rt_not_routed_to_crystal_A_interface(self):
        from types import SimpleNamespace
        from salmonpy._gs_tddft import open_model
        gs = SimpleNamespace(calculation=SimpleNamespace(boundary='isolated'), _live=lambda: None)
        with self.assertRaisesRegex(ValueError, 'molecular'):
            open_model(gs, .02, 8)
        imported = SimpleNamespace(calculation=None, _input_text="&system\n yn_periodic='n'\n/\n",
                                   _live=lambda: None)
        with self.assertRaisesRegex(ValueError, 'run_molecular_mpi'):
            open_model(imported, .02, 8)

    def test_molecular_retained_gs_routes_to_E_controller(self):
        from types import SimpleNamespace
        from salmonpy.native_gs import NativeGSState
        state = SimpleNamespace()
        control = object()
        with patch('salmonpy.isolated_tddft._run_molecular_from_gs', return_value='done') as run:
            self.assertEqual(NativeGSState.run_molecular_mpi(
                state, control, controller_rank=0, work_directory='new-work'), 'done')
        run.assert_called_once_with(state, control, controller_rank=0,
                                    work_directory='new-work')

    def test_molecular_retained_transfer_admission_and_no_gs_files(self):
        from types import SimpleNamespace
        import tempfile
        from salmonpy.isolated_tddft import _run_molecular_from_gs
        comm = SimpleNamespace(size=1, rank=0, allgather=lambda value: [value], bcast=lambda value, root: value)
        control = SimpleNamespace(size=2, rank=1, py2f=lambda: 9)
        def probe():
            return 3
        def native(token, transport, controller):
            self.assertEqual((token, transport, controller), (7, 9, 0))
            return 0
        lib = SimpleNamespace(sp_molecular_gs_protocol=probe, sp_molecular_gs_run=native)
        backend = SimpleNamespace(decomposition=(1, 1, 1, 1, 1), library='library', sha256='digest')
        called = []
        def invoke(work, fn, *args):
            called.append(work)
            return fn(*args)
        session = SimpleNamespace(comm=comm, backend=backend, lib=lib,
                                  _gs_call=invoke, _check=lambda status: self.assertEqual(status, 0))
        text = "&system\n yn_periodic='n',spin='unpolarized',yn_spinorbit='n'\n/\n&functional\n xc='b3lyp'\n/\n"
        gs = SimpleNamespace(session=session, _live=lambda: None, _input_text=text,
                             _token=7, _assets=(('H_rps.dat', b'potential'),),
                             identity='source', material_id='molecule', info=SimpleNamespace(iterations=4))
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / 'salmonpy-near-eh.dat').write_text('initial field fixture', encoding='utf-8')
            with patch('salmonpy.isolated_tddft._caller_mpi'), patch('salmonpy.isolated_tddft._hash', return_value='digest'):
                for bad in ('rank', 'controller', 'functional', 'protocol', 'old protocol', 'rank choices', 'GS copy'):
                    with self.subTest(bad=bad):
                        backend.decomposition = (1, 2, 1, 1, 1) if bad == 'rank' else (1, 1, 1, 1, 1)
                        gs._input_text = text.replace('b3lyp', 'pz') if bad == 'functional' else text
                        if bad == 'protocol':
                            lib.sp_molecular_gs_protocol = lambda: 0
                        elif bad == 'old protocol':
                            lib.sp_molecular_gs_protocol = lambda: 2
                        else:
                            lib.sp_molecular_gs_protocol = probe
                        if bad == 'rank choices':
                            comm.allgather = lambda value: [value, (None, ('different',))]
                        else:
                            comm.allgather = lambda value: [value]
                        if bad == 'GS copy':
                            (work / 'data_for_restart').mkdir()
                        with self.assertRaises(ValueError):
                            _run_molecular_from_gs(gs, control,
                                controller_rank=1 if bad == 'controller' else 0, work_directory=work)
                        self.assertFalse(called)
                        self.assertFalse((work / 'salmonpy-molecular-initial.json').exists())
                        if bad == 'GS copy':
                            (work / 'data_for_restart').rmdir()
                gs.info = SimpleNamespace(iterations=4, converged=False)
                with self.assertWarnsRegex(RuntimeWarning, 'not converged'):
                    _run_molecular_from_gs(gs, control, controller_rank=0, work_directory=work)
                self.assertEqual(called, [work.resolve()])
                self.assertEqual((work / 'H_rps.dat').read_bytes(), b'potential')
                self.assertFalse((work / 'data_for_restart').exists())
                self.assertFalse((work / 'no-gs-files').exists())
                with self.assertRaises(ValueError):
                    _run_molecular_from_gs(gs, control, controller_rank=0, work_directory=work)
                self.assertEqual(len(called), 1)

    def test_imported_molecular_restart_identity_ignores_runtime_layout(self):
        import json
        import tempfile
        from types import SimpleNamespace
        from salmonpy.isolated_tddft import _write_retained_molecular_assets
        gs = SimpleNamespace(_assets=(), identity='layout-dependent', material_id='C2H2',
                             _molecular_restart_identity='authenticated-source',
                             session=SimpleNamespace(backend=SimpleNamespace(sha256='library')))
        def marker(info):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                _write_retained_molecular_assets(gs, root, 'b3lyp', info)
                return json.loads((root / 'salmonpy-molecular-initial.json').read_text(encoding='utf-8'))
        first = marker(SimpleNamespace(converged=None, energy_hartree=-1.))
        gs.identity = 'another-layout'
        second = marker(SimpleNamespace(converged=None, energy_hartree=-1.00000000000001))
        self.assertEqual(first, second)
        gs._molecular_restart_identity = 'different-source'
        self.assertNotEqual(first, marker(SimpleNamespace(converged=None)))
        gs._molecular_restart_identity = 'authenticated-source'

    def test_molecular_layout_policy(self):
        from salmonpy.native_gs import _molecular_layout, _molecular_work_bytes
        grid = (16,)*3
        orbital = (1,4,1,1,1)
        mixed = (1,2,2,1,1)
        spatial = (1,1,2,2,1)
        for layout in (orbital, mixed, spatial):
            budget = _molecular_work_bytes(grid, 4, layout)
            self.assertEqual(_molecular_layout(grid, 4, 4, budget), layout)
        self.assertEqual(_molecular_layout(grid, 4, 16, 10**9), (1,4,2,2,1))
        self.assertEqual(_molecular_layout(grid, 4, 12, 10**9), (1,3,2,2,1))
        with self.assertRaises(ValueError):
            _molecular_layout(grid, 4, 4, 1)
        with self.assertRaises(ValueError):
            _molecular_layout((14,16,16), 4, 16, 10**9)

    def test_molecular_layout_collective_budget_and_override(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from salmonpy.native_gs import NativeGSBackend
        class Group:
            size = 4
            def allgather(self, item):
                if item is None or item[0] is not None:
                    return [item]*4
                return [item]*3 + [(None, 8000000, *item[2:])]
        model = SimpleNamespace(boundary='isolated', spin_orbit=False, xc='pbe0', states=4,
                                grid=(16,)*3, electronic_temperature=None, electronic_temperature_k=None)
        ctx = SimpleNamespace(solver_comm=Group())
        with patch.object(NativeGSBackend, '__init__', return_value=None) as init, \
             patch('salmonpy.local_mpi.check_native', return_value=dict(memory_bytes=96000000,local_ranks=4)):
            NativeGSBackend.for_molecule('build', 'work', ctx, model)
            self.assertEqual(init.call_args.kwargs['decomposition'], (1,2,2,1,1))
            NativeGSBackend.for_molecule('build', 'work', ctx, model,
                                         decomposition=(1,4,1,1,1), workspace_bytes_per_rank=1)
            self.assertEqual(init.call_args.kwargs['decomposition'], (1,4,1,1,1))

    def test_molecular_runtime_capability_and_rank_admission(self):
        from types import SimpleNamespace
        from salmonpy.native_gs import _molecular_compute_api, _molecular_import_api
        class Probe:
            def __init__(self, value):
                self.value = value
            def __call__(self):
                return self.value
        backend = SimpleNamespace(decomposition=(1, 1, 1, 1, 1))
        with self.assertRaisesRegex(ValueError, 'molecular'):
            _molecular_compute_api(SimpleNamespace(), backend)
        for version in (0, 3):
            with self.assertRaises(ValueError):
                _molecular_compute_api(SimpleNamespace(sp_gs_molecular_scf_protocol=Probe(version)), backend)
        lib = SimpleNamespace(sp_gs_molecular_scf_protocol=Probe(1))
        _molecular_compute_api(lib, backend)
        # Orbital/spatial molecular SCF needs protocol 2; k ownership stays one.
        newer = SimpleNamespace(sp_gs_molecular_scf_protocol=Probe(2))
        _molecular_compute_api(newer, backend)
        for layout in ((1, 2, 1, 1, 1), (1, 1, 2, 1, 1), (1, 3, 1, 2, 2)):
            with self.subTest(layout=layout):
                with self.assertRaisesRegex(ValueError, 'protocol'):
                    _molecular_compute_api(lib, SimpleNamespace(decomposition=layout))
                _molecular_compute_api(newer, SimpleNamespace(decomposition=layout))
        with self.assertRaisesRegex(ValueError, 'k ownership'):
            _molecular_compute_api(newer, SimpleNamespace(decomposition=(2, 1, 1, 1, 1)))
        # Spinor molecular SCF uses orbital ownership; spatial exchange is scalar-only.
        _molecular_compute_api(newer, SimpleNamespace(decomposition=(1, 2, 1, 1, 1)), spin_orbit=True)
        with self.assertRaisesRegex(ValueError, 'SOC'):
            _molecular_compute_api(newer, SimpleNamespace(decomposition=(1, 1, 2, 1, 1)), spin_orbit=True)
        import_lib = SimpleNamespace(sp_gs_molecular_import_protocol=Probe(2))
        _molecular_import_api(import_lib, SimpleNamespace(decomposition=(1, 2, 1, 1, 1)), 6)
        for layout in ((1, 1, 2, 1, 1), (1, 1, 1, 2, 2), (1, 2, 1, 1, 2)):
            _molecular_import_api(import_lib, SimpleNamespace(decomposition=layout), 6)
        for layout, states in (((1, 4, 1, 1, 1), 3), ((2, 1, 1, 1, 1), 6)):
            with self.subTest(layout=layout, states=states), self.assertRaises(ValueError):
                _molecular_import_api(import_lib, SimpleNamespace(decomposition=layout), states)
        with self.assertRaises(ValueError):
            _molecular_import_api(SimpleNamespace(), backend, 6)


    def test_scf_codec_matches_owned_numerical_fields(self):
        import json
        root = Path(__file__).resolve().parents[2]
        path = root / 'tools/generate_scf_disk_io.py'
        if not path.is_file():
            self.skipTest('SCF generation check requires the source checkout')
        spec = importlib.util.spec_from_file_location('scf_codec_generator', path)
        generator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generator)
        outputs = generator.generate()
        for destination, generated in outputs.items():
            self.assertEqual(destination.read_text(encoding='utf-8'), generated, str(destination))
        codec = outputs[generator.ROOT / 'xc/exx_state_disk_io.inc']
        self.assertIn('value%isolated_coefficient', codec)
        self.assertIn('value%isolated_grid', codec)
        self.assertNotIn('value%isolated_team', codec)
        self.assertNotIn('value%shared_plan', codec)
        catalog = json.loads((root / 'salmonpy/scf_compatibility.json').read_text(encoding='utf-8'))
        revision = int(catalog['codec_schema'].rsplit('/', 1)[1])
        entry = (generator.ROOT / 'gs/scf_disk_native.inc').read_text(encoding='utf-8')
        self.assertIn(f'sp_gs_scf_state_revision={revision}', entry)


    def test_pbe0_scf_disk_capability(self):
        from types import SimpleNamespace
        from salmonpy.native_gs import NativeGSState
        state=NativeGSState.__new__(NativeGSState)
        state._calculation=SimpleNamespace(xc='pbe0')
        state._scf_ready=lambda:None
        state._material_id='material-pbe0'
        state._input_text="&functional xc='pbe0'/"
        state._assets=(('pbe0.rsh',b'owned parameters'),)
        state.session=SimpleNamespace(lib=object(),backend=SimpleNamespace(
            decomposition=(1,1,1,1,1),sha256='a'*64),
            comm=SimpleNamespace(allgather=lambda value:[value]))
        with patch('salmonpy.native_gs._scf_disk_api') as configure:
            capability=state.scf_disk_capability
        configure.assert_called_once_with(state.session.lib)
        self.assertEqual(capability.modes,('restore','save'))
        self.assertEqual(capability.format,'salmonpy.native-scf-disk/1')
        # Synthetic bytes exercise authentication only, never native GS IO.
        import tempfile,json,hashlib
        from salmonpy.native_gs import _scf_disk_manifest
        state.session.comm.rank=0;state.session.comm.size=1
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);payload=b'synthetic SCF stream'
            rank=root/'rank-00000000.bin';rank.write_bytes(payload)
            record={'schema':'salmonpy.native-scf-disk/1',
                'runtime_sha256':state.session.backend.sha256,
                'decomposition':[1,1,1,1,1],'ranks':1,
                'input_text':state._input_text,'material_id':state.material_id,
                'assets':{'pbe0.rsh':hashlib.sha256(state._assets[0][1]).hexdigest()},
                'files':[{'name':rank.name,'bytes':len(payload),
                          'sha256':hashlib.sha256(payload).hexdigest()}]}
            (root/'manifest.json').write_text(json.dumps(record), encoding='utf-8')
            self.assertEqual(_scf_disk_manifest(root,state.session,state._input_text,
                state._assets,state.material_id)[1],record)
            with self.assertRaisesRegex(ValueError,'assets'):
                _scf_disk_manifest(root,state.session,state._input_text,
                    (('pbe0.rsh',b'different coefficients'),),state.material_id)
            rank.write_bytes(b'truncated')
            with self.assertRaisesRegex(ValueError,'checksum'):
                _scf_disk_manifest(root,state.session,state._input_text,
                    state._assets,state.material_id)

    def test_pbe0_k_repartition_contract(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.native_gs import _scf_k_input,_scf_k_repartition_api
        text="&parallel nproc_k=2,nproc_ob=1,nproc_rgrid=1,1,1/\n&functional xc='pbe0',pbe0_rsh_file='pbe0.rsh'/\n"
        self.assertIn('functional',_scf_k_input(text,(2,1,1,1,1)))
        query=Mock(return_value=2)
        lib=SimpleNamespace(sp_gs_scf_k_repartition_protocol=query,
            sp_gs_scf_k_repartition=Mock())
        with self.assertRaisesRegex(ValueError,'protocol3'):
            _scf_k_repartition_api(lib,pbe0=True)
        lib.sp_gs_scf_k_repartition.assert_not_called()
        query.return_value=3
        self.assertIs(_scf_k_repartition_api(lib,pbe0=True),lib.sp_gs_scf_k_repartition)
        self.assertIs(_scf_k_repartition_api(lib,hse=True),lib.sp_gs_scf_k_repartition)

    def test_pbe0_compute_contract(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.native_gs import _pbe0_compute_api
        from salmonpy.dft import DFT,Pseudopotential
        from dataclasses import replace
        import numpy as np
        calculation=DFT([14],np.eye(3)*10,[[0,0,0]],
            [Pseudopotential(14,2,'_rps.dat',b'original')],4,2,[12]*3,[2]*3,xc='pbe0')
        backend=SimpleNamespace(_fast_hse=True,decomposition=(1,1,1,1,1))
        probe=Mock(return_value=1)
        _pbe0_compute_api(SimpleNamespace(sp_gs_pbe0_protocol=probe),backend,calculation)
        probe.assert_called_once_with()
        for lib,options,model in [
            (SimpleNamespace(),backend,calculation),
            (SimpleNamespace(sp_gs_pbe0_protocol=Mock(return_value=0)),backend,calculation),
            (SimpleNamespace(sp_gs_pbe0_protocol=probe),SimpleNamespace(_fast_hse=False),calculation),
            (SimpleNamespace(sp_gs_pbe0_protocol=probe),SimpleNamespace(_fast_hse=True,decomposition=(1,2,1,1,1)),calculation),
            (SimpleNamespace(sp_gs_pbe0_protocol=probe),backend,replace(calculation,electronic_temperature_k=300))]:
            with self.assertRaises(ValueError):_pbe0_compute_api(lib,options,model)

    def test_spin_field_rejects_nonreal_inputs_before_loading_library(self):
        import numpy as np
        from types import SimpleNamespace
        from salmonpy.native_gs import NativeGSState
        from salmonpy.errors import InputError
        state=NativeGSState.__new__(NativeGSState)
        state._scf_ready=lambda:None
        state.session=SimpleNamespace(comm=SimpleNamespace(allgather=lambda value:[value]))
        for value in (np.array([1+2j,0,0]),[True,False,False],[np.nan,0,0],[np.inf,0,0],[1,2]):
            with self.subTest(value=value),self.assertRaisesRegex(InputError,'three finite real'):
                state.set_scf_spin_field(value)

        from salmonpy._shared_tddft import _check_soc_decomposition
        _check_soc_decomposition(False,(1,1,2,1,1),SimpleNamespace())
        _check_soc_decomposition(True,(2,2,1,1,1),SimpleNamespace())
        from unittest.mock import Mock
        for value in (0,2):
            with self.assertRaisesRegex(InputError,'SOC spatial MPI'):
                _check_soc_decomposition(True,(1,1,2,1,1),SimpleNamespace(sp_tddft_soc_spatial_protocol=Mock(return_value=value)))
        _check_soc_decomposition(True,(1,1,2,1,1),SimpleNamespace(sp_tddft_soc_spatial_protocol=Mock(return_value=1)))
        from salmonpy._gs_tddft import open_model
        for spatial in ((2,1,1),(1,2,1),(1,1,2)):
            backend=SimpleNamespace(decomposition=(1,1,*spatial))
            session=SimpleNamespace(lib=SimpleNamespace(),backend=backend,comm=SimpleNamespace(allgather=lambda value:[value,value]))
            gs=SimpleNamespace(_live=lambda:None,session=session,
                _input_text="&system yn_spinorbit='y' /",scf_spin_field={'field_au':[0.,0.,0.]})
            # No native library exists in the fake session: reject before any physics initialization.
            with self.subTest(spatial=spatial),self.assertRaisesRegex(InputError,'SOC.*spatial MPI'):
                open_model(gs,.001,4)

    def test_scf_stream_contract_uses_session_library(self):
        from types import SimpleNamespace
        from salmonpy.native_gs import _scf_runtime_contract
        from salmonpy.errors import InputError

        class Fn:
            def __init__(self, result):
                self.result = result
            def __call__(self, *args):
                return self.result

        lib = SimpleNamespace(sp_gs_scf_format_protocol=Fn(1),
                              sp_gs_scf_format_signature=Fn(0),
                              sp_gs_scf_state_revision=Fn(2))
        session = SimpleNamespace(lib=lib, backend=SimpleNamespace(
            _scf_source_digest='source', _scf_codec_digest='codec'))
        contract = _scf_runtime_contract(session)
        self.assertEqual(contract['state_revision'], 2)
        self.assertEqual(contract['source_sha256'], 'source')
        self.assertEqual(len(lib.sp_gs_scf_format_signature.argtypes), 2)
        lib.sp_gs_scf_format_signature.result = 1
        with self.assertRaisesRegex(InputError, 'representation unavailable'):
            _scf_runtime_contract(session)

    def test_array_guess_owned_values_and_provider_tiles(self):
        import numpy as np
        from salmonpy.gs_initial_guess import GSInitialGuess
        from salmonpy.dft import DFT,Pseudopotential
        pp=Pseudopotential(14,2,'_rps.dat',b'synthetic')
        model=DFT((14,),np.eye(3)*8,[[0,0,0]],(pp,),4,2,(8,8,8),(2,1,1))
        waves=np.ones((2,2,8,8,8),complex)*(1+2j)
        occ=np.ones((2,2))*2;points=np.array([[-.25,0,0],[.25,0,0]])
        seed=GSInitialGuess.from_arrays(model,wavefunctions=waves,occupations=occ,kpoints=points,weights=[.5,.5])
        waves[:]=0;occ[:]=0
        bounds=(1,1,1,8,8,8,1,2,2,2)
        np.testing.assert_array_equal(seed.read_wavefunctions(bounds),np.full((1,2,8,8,8),1+2j))
        self.assertFalse(seed.occupations.flags.writeable)
        with self.assertRaises(ValueError):seed.occupations.setflags(write=True)
        provider=GSInitialGuess.from_provider(model,read_wavefunctions=seed.read_wavefunctions,
            occupations=seed.occupations,kpoints=points,weights=[.5,.5])
        np.testing.assert_array_equal(provider.read_wavefunctions(bounds),seed.read_wavefunctions(bounds))
        import tempfile
        from salmonpy.gs_archive import save_ground_state
        with tempfile.TemporaryDirectory() as tmp:
            archive=save_ground_state(Path(tmp)/'synthetic',wavefunctions=np.full((2,2,8,8,8),1+2j),
                density=np.ones((8,8,8)),eigenvalues=np.zeros((2,2)),occupations=seed.occupations,
                kpoints=points,weights=seed.weights,cell_bohr=model.cell,
                fractional_positions=model.fractional_positions,atomic_numbers=model.numbers,
                electrons=4,energy_hartree=-1,xc='pz',pseudopotentials=[dict(atomic_number=14,
                filename='synthetic_rps.dat',sha256=pp.sha256,source='synthetic test only')])
            imported=GSInitialGuess.from_archive(archive,model=model)
            np.testing.assert_array_equal(imported.read_wavefunctions(bounds),seed.read_wavefunctions(bounds))
            from dataclasses import replace
            from salmonpy.errors import InputError
            with self.assertRaises(InputError):GSInitialGuess.from_archive(archive,model=replace(model,electrons=2))
            from types import SimpleNamespace
            isolated_metadata = SimpleNamespace(**{**vars(model), 'boundary': 'isolated'})
            with self.assertRaises(InputError):
                GSInitialGuess.from_archive(archive, model=isolated_metadata)
        molecule = DFT.molecule([14], [[0, 0, 0]], [8, 8, 8], [pp],
                                electrons=4, states=2, grid=[8, 8, 8])
        molecular_waves = np.arange(2 * 8**3).reshape(1, 2, 8, 8, 8).astype(complex)
        molecular_seed = GSInitialGuess.from_arrays(molecule, wavefunctions=molecular_waves,
            occupations=[[2, 2]], kpoints=[[0, 0, 0]], weights=[1])
        np.testing.assert_array_equal(molecular_seed.read_wavefunctions(
            (-3, -3, -3, 4, 4, 4, 1, 2, 1, 1)), molecular_waves)
        np.testing.assert_array_equal(molecular_seed.read_wavefunctions(
            (-2, -1, 0, 1, 2, 3, 2, 2, 1, 1)), molecular_waves[:, 1:2, 3:7, 2:6, 1:5])
        for bounds in ((-4, -3, -3, 4, 4, 4, 1, 2, 1, 1),
                       (-3, -3, -3, 5, 4, 4, 1, 2, 1, 1)):
            with self.assertRaises(ValueError):
                molecular_seed.read_wavefunctions(bounds)
        from salmonpy.api import native_contract
        abi=native_contract('gs',route='single')['gs_operations']
        self.assertEqual(abi['sp_gs_create_from_arrays']['arguments'],['string','int','buffer','buffer','int64*'])

    def test_closed_rank_cannot_skip_collective_close(self):
        import inspect
        from salmonpy.native_gs import NativeGSSession
        self.assertIn('initial_guess',inspect.signature(NativeGSSession.run).parameters)
        from salmonpy.api import native_contract
        guess=native_contract('gs',route='single')['gs_operations']
        self.assertEqual(guess['sp_gs_guess_protocol']['collective'],'local')
        self.assertEqual(guess['sp_gs_create_from_gs']['arguments'],['string','int64','int','int64*'])
        from salmonpy.api import native_contract, _bind_gs_operations
        from salmonpy.errors import InputError
        from types import SimpleNamespace
        spec=native_contract('gs',route='single')
        self.assertTrue(spec['known']);self.assertTrue(spec['multiple_live_states'])
        operations=spec['gs_operations']
        self.assertEqual(operations['sp_gs_info']['collective'],'solver group')
        self.assertEqual(operations['sp_gs_scf_spin_field']['arguments'],['int64','buffer'])
        self.assertEqual(operations['sp_gs_scf_adaptive_mixing']['arguments'],['int64','int','double','double','int','int'])
        self.assertEqual(operations['sp_gs_scf_set_mixing']['arguments'],['int64','double'])
        self.assertEqual(operations['sp_gs_scf_extend_limit']['arguments'],['int64','int'])
        self.assertEqual(operations['sp_gs_scf_extend_limit']['collective'],'solver group')
        self.assertEqual(operations['sp_gs_resources']['collective'],'local')
        self.assertEqual(operations['sp_gs_scf_candidate']['modes'][3],'publish')
        class Fn:
            def __call__(self,*args):raise AssertionError('binding must not initialize or evolve GS')
        functions={name:Fn() for name in operations}
        for missing in functions:
            with self.subTest(missing=missing),self.assertRaisesRegex(InputError,missing):
                _bind_gs_operations(SimpleNamespace(**{n:f for n,f in functions.items() if n!=missing}),tuple(functions))
            self.assertFalse(any(hasattr(f,'argtypes') for f in functions.values()))
        _bind_gs_operations(SimpleNamespace(**functions),tuple(functions))
        self.assertEqual(len(functions['sp_gs_read'].argtypes),5)
        from types import SimpleNamespace
        from salmonpy.native_gs import NativeGSState
        from salmonpy.errors import InputError
        from unittest.mock import Mock
        comm=SimpleNamespace(allgather=lambda x:[x,(123,False)])
        native=SimpleNamespace(closed=False,_live=lambda:None)
        session=SimpleNamespace(closed=False,comm=comm,_native=native,lib=Mock())
        state=NativeGSState(session,123,None,'A',None);state.closed=True
        with self.assertRaises(InputError):state.close()
        session.lib.sp_gs_close.assert_not_called()

    def test_work_directory_failure_agrees_before_native_call(self):
        from types import SimpleNamespace
        from salmonpy.native_gs import NativeGSSession
        from salmonpy.errors import InputError
        from unittest.mock import Mock
        from pathlib import Path
        session=NativeGSSession(None,SimpleNamespace(_live=lambda:None,context=SimpleNamespace(
            solver_comm=SimpleNamespace(allgather=lambda x:[x,'remote directory missing']))),None)
        fn=Mock()
        previous=Path.cwd()
        with self.assertRaises(InputError):session._call(previous,fn)
        fn.assert_not_called()
        self.assertEqual(Path.cwd(),previous)

        local=SimpleNamespace(allgather=lambda value:[value])
        scope=SimpleNamespace(sp_io_directory_protocol=Mock(return_value=3),
                              sp_io_directory_enter=Mock(return_value=0),sp_io_directory_leave=Mock())
        scoped=NativeGSSession(None,SimpleNamespace(_live=lambda:None,
            context=SimpleNamespace(solver_comm=local)),scope)
        with patch('salmonpy.native_gs.os.chdir',side_effect=AssertionError('host chdir prohibited')):
            self.assertEqual(scoped._call(previous,lambda:7),7)
            with self.assertRaisesRegex(RuntimeError,'native failed'):
                scoped._call(previous,Mock(side_effect=RuntimeError('native failed')))
        self.assertEqual(scope.sp_io_directory_leave.call_count,2)
        scope.sp_io_directory_enter.return_value=11
        with self.assertRaises(InputError):scoped._call(previous,fn)
        self.assertEqual(scope.sp_io_directory_leave.call_count,2)

        from salmonpy.embedded_tddft import _NativeState
        from salmonpy.fast_hse_mpi import _State
        from salmonpy._shared_hse import NativeFastHSEModel
        from salmonpy._shared_tddft import NativeTDDFTModel
        from salmonpy._tddft_registry import NativeTDDFTRegistry
        from salmonpy._hse_registry import _RegisteredModel
        tdlib=SimpleNamespace(sp_io_directory_protocol=Mock(return_value=3),
            sp_io_directory_enter=Mock(return_value=0),sp_io_directory_leave=Mock())
        native=SimpleNamespace(_live=lambda:None,context=SimpleNamespace(solver_comm=local))
        owner=SimpleNamespace(native=native,_native=native,lib=tdlib,work=previous)
        with patch('os.chdir',side_effect=AssertionError('TDDFT host chdir prohibited')):
            for cls in (_NativeState, _State, NativeFastHSEModel, _RegisteredModel, NativeTDDFTModel):
                with self.subTest(owner=cls.__name__):
                    state = cls.__new__(cls)
                    state._native = native
                    state.lib = tdlib
                    state.work = previous
                    self.assertEqual(state._call(lambda: 9), 9)
            self.assertEqual(NativeTDDFTRegistry._call(owner,previous,lambda:9),9)
        self.assertEqual(tdlib.sp_io_directory_leave.call_count,6)
        tdlib.sp_io_directory_protocol.return_value=1
        with patch('os.chdir',side_effect=AssertionError('host chdir forbidden')):
            with self.assertRaises(InputError):NativeTDDFTModel._call(owner,lambda:9)
            bridge=NativeGSSession(None,native,tdlib)
            with self.assertRaises(InputError):bridge._call(previous,lambda:9)
        self.assertEqual(tdlib.sp_io_directory_enter.call_count,6)

        # The optional timer query returns a detached rank-local mapping and
        # fails clearly on an older runtime, without affecting ordinary GS calls.
        import ctypes
        from salmonpy.native_gs import NativeGSState
        def fill(token,pointer):
            values=(ctypes.c_double*4).from_address(pointer)
            values[:]=[1.,2.,3.,4.]
            return 0
        lib=SimpleNamespace(sp_gs_timer_protocol=Mock(return_value=1),sp_gs_timers=Mock(side_effect=fill))
        host=SimpleNamespace(_live=lambda:None,comm=SimpleNamespace(allgather=lambda x:[x]),
                             _check=lambda code: self.assertEqual(code,0),lib=lib)
        owner=NativeGSState(host,123,None,'A',None)
        observed=owner.timing_seconds
        self.assertEqual(observed,dict(total=1.,initialization=2.,scf_iterations=3.,write_results=4.))
        observed['total']=-1
        self.assertEqual(owner.timing_seconds['total'],1.)
        host.lib=SimpleNamespace()
        with self.assertRaisesRegex(InputError,'timers require'): _=owner.timing_seconds

    def test_material_identity_cannot_be_relabelled(self):
        from salmonpy.native_gs import NativeGSState
        calculation=object();state=NativeGSState(None,12,None,'film-a',calculation)
        with self.assertRaises(AttributeError):state.material_id='film-b'
        with self.assertRaises(AttributeError):state.calculation=object()
        self.assertEqual(state.material_id,'film-a');self.assertIs(state.calculation,calculation)

    def test_backend_configuration_fixed_without_loading_native_code(self):
        import tempfile,json,hashlib
        from pathlib import Path
        from unittest.mock import patch
        from salmonpy.native_gs import NativeGSBackend
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);library=root/'fixture.bin';library.write_bytes(b'not executable')
            receipt=root/'build.json';receipt.write_text(json.dumps({'schema':'salmonpy.embedded-tddft/1',
                'library':str(library),'sha256':hashlib.sha256(library.read_bytes()).hexdigest()}), encoding='utf-8')
            with patch('salmonpy.native_gs.c.CDLL') as load:
                backend=NativeGSBackend(receipt,root)
                load.assert_not_called()
            receipt.write_text(json.dumps({'schema':'salmonpy.fast-hse-mpi/1',
                'library':str(library),'sha256':hashlib.sha256(library.read_bytes()).hexdigest(),
                'gs_abi':{'protocol':1,'modes':['import'],'arrays':['density','occupations','orbitals']}}), encoding='utf-8')
            with patch('salmonpy.native_gs.c.CDLL') as load:
                backend=NativeGSBackend(receipt,root)
                load.assert_not_called()
            self.assertFalse(backend._supports_compute)
            computed=json.loads(receipt.read_text(encoding='utf-8'));computed['gs_abi']['modes'].append('run')
            receipt.write_text(json.dumps(computed), encoding='utf-8')
            with patch('salmonpy.native_gs.c.CDLL') as load:
                computed_backend=NativeGSBackend(receipt,root)
                load.assert_not_called()
            self.assertTrue(computed_backend._supports_compute)
            self.assertTrue(computed_backend._fast_hse)
            from types import SimpleNamespace
            from unittest.mock import Mock
            import numpy as np
            from salmonpy.native_gs import NativeGSSession
            from salmonpy.dft import DFT,Pseudopotential
            hybrid=DFT((14,),np.eye(3)*8,[[0,0,0]],
                       (Pseudopotential(14,2,'_rps.dat',b'header'),),4,2,(8,8,8),(2,1,1),xc='hse06')
            comm=SimpleNamespace(size=1,allgather=lambda v:[v])
            native=SimpleNamespace(_live=lambda:None,context=SimpleNamespace(solver_comm=comm))
            lib=Mock()
            for backend_options,message in [(dict(_fast_hse=False),'fast-PR'),
                    (dict(_fast_hse=True,decomposition=(1,2,1,1,1)),'k-only')]:
                session=NativeGSSession(SimpleNamespace(_supports_compute=True,**backend_options),native,lib)
                with self.assertRaisesRegex(ValueError,message):session.run(hybrid)
            lib.sp_gs_create.assert_not_called()
            # Old/disabled orbital protocols reject before touching native GS.
            from dataclasses import replace
            gamma=replace(hybrid,kmesh=(1,1,1))
            native2=SimpleNamespace(_live=lambda:None,context=SimpleNamespace(
                solver_comm=SimpleNamespace(size=2,allgather=lambda v:[v,v])))
            orbital_lib=SimpleNamespace(sp_gs_hse_orbital_protocol=Mock(return_value=0),sp_gs_create=Mock())
            session=NativeGSSession(SimpleNamespace(_supports_compute=True,_fast_hse=True,
                decomposition=(1,2,1,1,1)),native2,orbital_lib)
            with self.assertRaisesRegex(ValueError,'matching runtime'):session.run(gamma)
            orbital_lib.sp_gs_create.assert_not_called()
            kspace_lib=SimpleNamespace(sp_gs_hse_kspace_protocol=Mock(return_value=0),sp_gs_create=Mock())
            session=NativeGSSession(SimpleNamespace(_supports_compute=True,_fast_hse=True,
                hse_kspace=True,decomposition=(1,1,2,1,1)),native2,kspace_lib)
            with self.assertRaisesRegex(ValueError,'full mesh'):session.run(hybrid)
            kspace_lib.sp_gs_hse_kspace_protocol.assert_called_once()
            kspace_lib.sp_gs_create.assert_not_called()
            from salmonpy.dft import SymmetryOperations
            operations=np.zeros((1,3,4));operations[0,:,:3]=np.eye(3)
            kspace_lib.sp_gs_hse_kspace_protocol.return_value=1
            with self.assertRaisesRegex(ValueError,'full mesh'):
                session.run(replace(hybrid,symmetry=SymmetryOperations(operations,directions='yyn')))
            kspace_lib.sp_gs_create.assert_not_called()



            kspace_lib.sp_gs_hse_kspace_protocol.return_value=2
            session=NativeGSSession(SimpleNamespace(_supports_compute=True,_fast_hse=True,
                hse_kspace=True,decomposition=(1,2,1,1,1)),native2,kspace_lib)
            with self.assertRaisesRegex(ValueError,'full mesh'):session.run(hybrid)
            kspace_lib.sp_gs_create.assert_not_called()

            malformed=json.loads(receipt.read_text(encoding='utf-8'));malformed.pop('gs_abi');receipt.write_text(json.dumps(malformed), encoding='utf-8')
            from salmonpy.errors import InputError
            with self.assertRaises(InputError):NativeGSBackend(receipt,root)
            for name,value in [('decomposition',(1,2,1,1,1)),('library',Path('/tmp/other')),
                               ('work_root',Path('/tmp/other')),('hse_orbital',True),('hse_spatial',True),('hse_kspace',True),('sha256','different')]:
                with self.assertRaises(AttributeError):setattr(backend,name,value)

            # A k-only repartition must reject an empty target k owner before
            # any native GS creation or scientific file decode.
            from salmonpy.native_gs import _scf_disk_manifest
            checkpoint=root/'k-checkpoint';checkpoint.mkdir()
            payload=b'fixture';(checkpoint/'rank-00000000.bin').write_bytes(payload)
            text="&parallel\n nproc_k=1,nproc_ob=1,nproc_rgrid=1,1,1\n/\n&functional\n xc='pz'\n/\n"
            assets=(('Si_rps.dat',b'pp'),)
            manifest={'schema':'salmonpy.native-scf-disk/1','runtime_sha256':'fixture',
                'decomposition':[1,1,1,1,1],'ranks':1,'input_text':text,'material_id':'Si',
                'assets':{'Si_rps.dat':hashlib.sha256(b'pp').hexdigest()},
                'files':[{'name':'rank-00000000.bin','bytes':len(payload),
                          'sha256':hashlib.sha256(payload).hexdigest(),'k_bounds':[1,2]}]}
            (checkpoint/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            probe=Mock(return_value=1)
            local=SimpleNamespace(comm=SimpleNamespace(size=3,rank=0),
                backend=SimpleNamespace(sha256='fixture',decomposition=(3,1,1,1,1)),
                lib=SimpleNamespace(sp_gs_scf_k_repartition_protocol=probe,sp_gs_scf_k_repartition=Mock()))
            with self.assertRaisesRegex(InputError,'more k ranks'):
                _scf_disk_manifest(checkpoint,local,text.replace('nproc_k=1','nproc_k=3'),assets,'Si',repartition=True)
            local.lib.sp_gs_scf_k_repartition.assert_not_called()
            from salmonpy.native_gs import _scf_k_repartition_api,_scf_k_input
            with self.assertRaisesRegex(InputError,'protocol2'):_scf_k_repartition_api(local.lib,hse=True)
            probe.return_value=2
            self.assertIs(_scf_k_repartition_api(local.lib,hse=True),local.lib.sp_gs_scf_k_repartition)
            hse_text=text.replace("xc='pz'","xc='hse06'")
            self.assertIn('functional',_scf_k_input(hse_text,(1,1,1,1,1)))
            # The same manifest admission handles an orbital-only owner, but
            # never treats a fast-HSE orbital layout as a supported profile.
            manifest['files'][0]['orbital_bounds']=[1,2]
            (checkpoint/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            local.backend.decomposition=(1,3,1,1,1)
            local.lib.sp_gs_scf_o_repartition_protocol=Mock(return_value=1)
            local.lib.sp_gs_scf_o_repartition=Mock()
            with self.assertRaisesRegex(InputError,'more orbital ranks'):
                _scf_disk_manifest(checkpoint,local,text.replace('nproc_ob=1','nproc_ob=3'),assets,'Si',repartition=True)
            local.lib.sp_gs_scf_o_repartition.assert_not_called()
            manifest['input_text']=hse_text
            (checkpoint/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            with self.assertRaisesRegex(InputError,'protocol2'):
                _scf_disk_manifest(checkpoint,local,hse_text.replace('nproc_ob=1','nproc_ob=3'),assets,'Si',repartition=True)
            from salmonpy.native_gs import _scf_o_repartition_api
            local.lib.sp_gs_scf_o_repartition_protocol.return_value=2
            self.assertIs(_scf_o_repartition_api(local.lib,hse=True),local.lib.sp_gs_scf_o_repartition)
            manifest['input_text']=text
            (checkpoint/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            local.comm.size=2;local.backend.decomposition=(1,1,2,1,1)
            local.lib.sp_gs_scf_r_repartition_protocol=Mock(return_value=1)
            local.lib.sp_gs_scf_r_repartition=Mock()
            spatial_text=text.replace('nproc_rgrid=1,1,1','nproc_rgrid=2,1,1')
            with self.assertRaisesRegex(InputError,'grid_bounds'):
                _scf_disk_manifest(checkpoint,local,spatial_text,assets,'Si',repartition=True)
            manifest['files'][0]['grid_bounds']=[[1,8],[1,8],[1,8]]
            (checkpoint/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            _,saved=_scf_disk_manifest(checkpoint,local,spatial_text,assets,'Si',repartition=True)
            self.assertEqual(saved['files'][0]['grid_bounds'],[[1,8],[1,8],[1,8]])
            local.lib.sp_gs_scf_r_repartition.assert_not_called()
            from salmonpy.native_gs import _scf_r_repartition_api
            with self.assertRaisesRegex(InputError,'protocol2'):_scf_r_repartition_api(local.lib,hse=True)
            local.lib.sp_gs_scf_r_repartition_protocol.return_value=2
            self.assertIs(_scf_r_repartition_api(local.lib,hse=True),local.lib.sp_gs_scf_r_repartition)
            local.comm.size=8;local.backend.decomposition=(2,2,2,1,1)
            local.lib.sp_gs_scf_m_repartition_protocol=Mock(return_value=1)
            local.lib.sp_gs_scf_m_repartition=Mock()
            mixed_text=text.replace('nproc_k=1','nproc_k=2').replace('nproc_ob=1','nproc_ob=2').replace('nproc_rgrid=1,1,1','nproc_rgrid=2,1,1')
            _,saved=_scf_disk_manifest(checkpoint,local,mixed_text,assets,'Si',repartition=True)
            self.assertEqual(saved['files'][0]['orbital_bounds'],[1,2])
            local.lib.sp_gs_scf_m_repartition.assert_not_called()
            manifest['input_text']=hse_text
            (checkpoint/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            with self.assertRaisesRegex(InputError,'Gamma'):
                _scf_disk_manifest(checkpoint,local,mixed_text.replace("xc='pz'","xc='hse06'"),assets,'Si',repartition=True)
            from salmonpy.native_gs import _scf_m_repartition_api
            with self.assertRaisesRegex(InputError,"protocol"):_scf_m_repartition_api(local.lib,hse=True)
            local.lib.sp_gs_scf_m_repartition_protocol.return_value=2
            self.assertIs(_scf_m_repartition_api(local.lib,hse=True),local.lib.sp_gs_scf_m_repartition)
            with self.assertRaisesRegex(InputError,'protocol'):_scf_m_repartition_api(local.lib,hse=True,kspace=True)
            local.lib.sp_gs_scf_m_repartition_protocol.return_value=3
            self.assertIs(_scf_m_repartition_api(local.lib,hse=True,kspace=True),local.lib.sp_gs_scf_m_repartition)







            # Different binary identity stays strict unless an equal recorded
            # source/native-stream contract is explicitly selected.
            local.comm.size=1;local.backend.decomposition=(1,1,1,1,1)
            local.backend.sha256='rebuilt'
            manifest['input_text']=text
            contract={'schema':'salmonpy.scf-rebuild/2','codec_sha256':'c'*64,'state_revision':1,'source_sha256':'source',
                      'stream_sha256':'abi','platform':'test','machine':'test'}
            manifest['runtime_contract']=contract
            (checkpoint/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            with self.assertRaisesRegex(InputError,'runtime_sha256'):
                _scf_disk_manifest(checkpoint,local,text,assets,'Si')
            with patch('salmonpy.native_gs._scf_runtime_contract',return_value=dict(contract)):
                _,accepted=_scf_disk_manifest(checkpoint,local,text,assets,'Si',compatible_runtime=True)
                self.assertEqual(accepted['runtime_sha256'],'fixture')
            for field in ('source_sha256','stream_sha256','platform','machine'):
                other={**contract,field:'different'}
                with patch('salmonpy.native_gs._scf_runtime_contract',return_value=other),self.assertRaisesRegex(InputError,'SCF rebuild requires'):
                    _scf_disk_manifest(checkpoint,local,text,assets,'Si',compatible_runtime=True)
            from salmonpy.native_gs import _scf_contract_mismatch
            for missing in ('schema','codec_sha256','state_revision'):
                old=dict(contract);old.pop(missing)
                self.assertTrue(_scf_contract_mismatch(old,contract,True)[0])
            self.assertTrue(_scf_contract_mismatch({**contract,'schema':'salmonpy.scf-rebuild/1'},contract,True)[0])
            current={**contract,'schema':'salmonpy.scf-rebuild/2',
                     'source_sha256':'new-source','codec_sha256':'c'*64,'state_revision':1}
            declaration={'id':'fixture-transition','validation':'fixture-record',
                         'from_source_sha256':'source','to_source_sha256':'new-source',
                         'codec_sha256':'c'*64,'state_revision':1}
            with patch('salmonpy.native_gs._scf_version_catalog',return_value={'transitions':[declaration]}):
                self.assertIn('source_sha256',_scf_contract_mismatch(contract,current,True)[0])
                self.assertEqual(_scf_contract_mismatch(contract,current,'declared'),([],declaration['id']))
                for field,value in (('source_sha256','unknown'),('codec_sha256','d'*64),
                                    ('state_revision',2),('stream_sha256','other'),('platform','other')):
                    self.assertTrue(_scf_contract_mismatch(contract,{**current,field:value},'declared')[0])
                self.assertTrue(_scf_contract_mismatch(current,contract,'declared')[0])
                for field,value in (('codec_sha256','d'*64),('state_revision',2)):
                    self.assertTrue(_scf_contract_mismatch({**contract,field:value},current,'declared')[0])
                self.assertEqual(_scf_contract_mismatch(contract,{**current,'source_sha256':'source'},True),([],None))
            with patch('salmonpy.native_gs._scf_version_catalog',return_value={'transitions':[]}):
                self.assertTrue(_scf_contract_mismatch(contract,current,'declared')[0])
            import copy
            valid_manifest = copy.deepcopy(manifest)
            valid_manifest['runtime_sha256'] = local.backend.sha256
            invalid = []
            for key, value in (
                ('schema', 'salmonpy.native-scf-disk/0'),
                ('material_id', 'different'),
                ('input_text', text.replace("xc='pz'", "xc='libxc_pbe'")),
                ('assets', {'Si_rps.dat': '0' * 64}),
                ('ranks', True),
                ('files', []),
            ):
                wrong = copy.deepcopy(valid_manifest)
                wrong[key] = value
                invalid.append(wrong)
            for name in ('../rank.bin', '/rank.bin', 'rank-00000001.bin'):
                wrong = copy.deepcopy(valid_manifest)
                wrong['files'][0]['name'] = name
                invalid.append(wrong)
            for key, value in (('bytes', 999), ('sha256', '0' * 64)):
                wrong = copy.deepcopy(valid_manifest)
                wrong['files'][0][key] = value
                invalid.append(wrong)
            with patch('subprocess.Popen', side_effect=AssertionError('admission must not launch')):
                for wrong in invalid:
                    with self.subTest(manifest=wrong):
                        (checkpoint / 'manifest.json').write_text(json.dumps(wrong), encoding='utf-8')
                        with self.assertRaises(InputError):
                            _scf_disk_manifest(checkpoint, local, text, assets, 'Si')
                        self.assertEqual((checkpoint / 'rank-00000000.bin').read_bytes(), payload)
                (checkpoint / 'manifest.json').write_text(json.dumps(valid_manifest), encoding='utf-8')
                _, accepted = _scf_disk_manifest(checkpoint, local, text, assets, 'Si')
                self.assertEqual(accepted['material_id'], 'Si')
                for key, value in (
                    ('schema', 'salmonpy.scf-rebuild/1'),
                    ('codec_sha256', 'd' * 64),
                    ('state_revision', True),
                    ('state_revision', 2),
                    ('machine', 'other-machine'),
                ):
                    with self.subTest(runtime_field=key, value=value):
                        (checkpoint / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                        other = {**contract, key: value}
                        with patch('salmonpy.native_gs._scf_runtime_contract', return_value=other):
                            with self.assertRaisesRegex(InputError, 'SCF rebuild requires'):
                                _scf_disk_manifest(checkpoint, local, text, assets, 'Si', compatible_runtime=True)
                (checkpoint / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                with patch('salmonpy.native_gs._scf_runtime_contract', return_value=dict(contract)):
                    _, accepted = _scf_disk_manifest(checkpoint, local, text, assets, 'Si', compatible_runtime=True)
                    self.assertEqual(accepted['runtime_contract'], contract)

            manifest.pop('runtime_contract');(checkpoint/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            with patch('salmonpy.native_gs._scf_runtime_contract',return_value=contract),self.assertRaisesRegex(InputError,'SCF rebuild requires'):
                _scf_disk_manifest(checkpoint,local,text,assets,'Si',compatible_runtime=True)


    def test_imported_force_and_native_complex_array_contract(self):
        from salmonpy.native_gs import NativeGSState
        from salmonpy.errors import InputError
        from types import SimpleNamespace
        from unittest.mock import Mock
        session=SimpleNamespace(_live=lambda:None,comm=SimpleNamespace(allgather=lambda v:[v]),lib=Mock())
        state=NativeGSState(session,1,None,'imported',None)
        with self.assertRaisesRegex(InputError,'forces were not computed'):state.array('forces')
        session.lib.sp_gs_array_info.assert_not_called()
        # All ranks must select the same supported quantity before C/MPI calls.
        for invalid in ([], {}, None, 1):
            with self.subTest(quantity=invalid),self.assertRaises(InputError):state.array(invalid)
        session.lib.sp_gs_array_info.assert_not_called()
        def gathered(value):
            return [value,'occupations'] if value=='density' else [value,value]
        session.comm=SimpleNamespace(allgather=gathered)
        with self.assertRaisesRegex(InputError,'quantities differ'):state.array('density')
        session.lib.sp_gs_array_info.assert_not_called()
        session.comm=SimpleNamespace(allgather=lambda value:[value])
        import ctypes as c
        import numpy as np
        from salmonpy.errors import NumericalError
        expected=np.empty(2,dtype=np.complex128)
        expected.real=[1.,-0.];expected.imag=[-0.,0.]
        def layout(token,quantity,ndim,shape,lower):
            ndim._obj.value=7
            np.ctypeslib.as_array((c.c_int64*7).from_address(shape))[:]=[2,1,1,1,1,1,1]
            np.ctypeslib.as_array((c.c_int64*7).from_address(lower))[:]=1
            return 0
        def read(token,quantity,re,im,length):
            np.ctypeslib.as_array((c.c_double*length).from_address(re))[:]=expected.real
            np.ctypeslib.as_array((c.c_double*length).from_address(im))[:]=expected.imag
            return 0
        session.lib=SimpleNamespace(sp_gs_array_info=layout,sp_gs_read=read)
        session._check=lambda status:None
        result=state.array('orbitals').values
        self.assertEqual(result.tobytes(),expected.tobytes())
        self.assertFalse(result.flags.writeable)
        for value in (np.inf,np.nan,-np.inf):
            expected.imag[0]=value
            with np.errstate(all='raise'),self.assertRaises(NumericalError):state.array('orbitals')

        session.backend=SimpleNamespace(_fast=True)
        with self.assertRaisesRegex(InputError,'eigenvalues were not computed'):state.array('eigenvalues')
        def metadata(token,stats,values):
            np.ctypeslib.as_array((c.c_int*4).from_address(stats))[:]=[0,-1,2,4]
            np.ctypeslib.as_array((c.c_double*3).from_address(values))[:]=0
            return 0
        session.lib.sp_gs_info=metadata
        self.assertIsNone(state.info.energy_hartree)
        self.assertIsNone(state.info.residual)
        self.assertIsNone(state.info.converged)

    @unittest.skipUnless(importlib.util.find_spec('f90nml'),'optional f90nml not installed')
    def test_declared_gs_metadata_normalization_and_independence(self):
        import numpy as np
        from salmonpy.gs_input import describe_gs_input
        from salmonpy.ase import BOHR_ANGSTROM
        text="""&units
 unit_system='A_eV_fs'
/
&system
 yn_periodic='y', spin='unpolarized', nelec=4, nstate=3, natom=1,
 al=4.23341768536,4.23341768536,4.23341768536
/
&rgrid
 num_rgrid=8,10,12
/
&kgrid
 file_kw='tables/k!.dat'
/
&pseudo
 izatom(2)=14, lloc_ps(2)=2, file_pseudo(2)='pot/Si_rps.dat'
/
&functional
 xc='libxc_pbe'
/
&atomic_coor
 'Si' 2.11670884268 0 0 2
/
"""
        assets={'tables/k!.dat':b'2\n1 -.25 0 0 .5\n2 .25 0 0 .5\n','pot/Si_rps.dat':b'synthetic'}
        metadata=describe_gs_input(text,assets=assets,material_id='film-a')
        data=metadata.as_dict();settings=data['settings']
        np.testing.assert_allclose(settings['cell_bohr'],np.eye(3)*8,rtol=0,atol=1e-12)
        np.testing.assert_allclose(settings['fractional_positions'],[[.5,0,0]],rtol=0,atol=1e-15)
        self.assertEqual(settings['atomic_numbers'],[14])
        self.assertEqual(settings['grid_counts'],[8,10,12])
        self.assertEqual(settings['pseudopotentials'][0]['species_index'],2)
        self.assertEqual(settings['pseudopotentials'][0]['local_channel'],2)
        self.assertEqual(settings['k_sampling']['input_weights'],[.5,.5])
        self.assertIsNone(data['evidence']['scf_converged'])
        self.assertEqual(data['evidence']['checkpoint_provenance'],'unknown')
        assets.clear();data['settings']['cell_bohr'][0][0]=999
        self.assertAlmostEqual(metadata.settings['cell_bohr'][0][0],8)
        with self.assertRaises(TypeError):metadata.settings['electrons']=8
        skew=describe_gs_input("&units\n unit_system='au'\n/\n&system\n natom=1,nelec=2,nstate=2,al_vec1=8,0,0,al_vec2=1,9,0,al_vec3=0,2,10,file_atom_coor='coords/a.dat'\n/\n&pseudo\n izatom=2,lloc_ps=0,file_pseudo='p.dat'\n/\n",assets={'coords/a.dat':b"'He' 2.5 6 7.5 1\n",'p.dat':b'synthetic'})
        np.testing.assert_array_equal(skew.settings['cell_bohr'],[[8,0,0],[1,9,0],[0,2,10]])
        np.testing.assert_allclose(skew.settings['fractional_positions'],[[.25,.5,.75]],rtol=0,atol=1e-15)
        self.assertEqual(metadata.source_id,describe_gs_input(text,assets={
            'tables/k!.dat':b'2\n1 -.25 0 0 .5\n2 .25 0 0 .5\n','pot/Si_rps.dat':b'synthetic'},material_id='other-id').source_id)

    @unittest.skipUnless(importlib.util.find_spec('f90nml'),'optional f90nml not installed')
    def test_gs_metadata_unknowns_and_optional_dependency_do_not_claim_defaults(self):
        from salmonpy.gs_input import describe_gs_input
        from salmonpy.native_gs import NativeGSState
        text="&system\n nelec=4,nstate=2,al=8,8,8\n/\n&functional\n xc='pz'\n/\n"
        metadata=describe_gs_input(text,assets={},material_id='unknown')
        self.assertIsNone(metadata.settings['cell_bohr'])
        self.assertIsNone(metadata.settings['fractional_positions'])
        self.assertIsNone(metadata.settings['k_sampling'])
        self.assertTrue(metadata.notes)
        self.assertFalse(describe_gs_input(text,assets={},origin='computed',converged=False).as_dict()['evidence']['scf_converged'])
        state=NativeGSState(None,1,None,'unknown',None)
        state._input_text=text
        first=state.input_metadata()
        state.closed=True
        self.assertEqual(first.as_dict(),state.input_metadata().as_dict())
        with patch.dict('sys.modules',{'f90nml':None}):
            with self.assertRaisesRegex(ImportError,'metadata'):describe_gs_input(text,assets={})

    def test_existing_gs_import_preserves_external_k_table_and_rejects_missing_asset(self):
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.native_gs import NativeGSSession
        from salmonpy.errors import InputError
        comm=SimpleNamespace(size=1,rank=0,allgather=lambda v:[v],bcast=lambda v,root:v)
        native=SimpleNamespace(_live=lambda:None,context=SimpleNamespace(solver_comm=comm))
        def imported(filename,pointer):
            pointer._obj.value=123
            return 0
        fn=Mock(side_effect=imported)
        lib=SimpleNamespace(sp_gs_import=fn,sp_io_directory_protocol=Mock(return_value=3),
            sp_io_directory_enter=Mock(return_value=0),sp_io_directory_leave=Mock())
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.mkdir();work=root/'work';work.mkdir()
            (source/'data_for_restart').mkdir()
            for name in ('info.bin','occupation.bin','wfn.bin'):
                (source/'data_for_restart'/name).write_bytes(b'synthetic placeholder, never passed to Fortran')
            (source/'pseudo_rps.dat').write_bytes(b'synthetic potential')
            (source/'tables').mkdir();table=source/'tables/k!.dat'
            table.write_text('2\n1 -.25 0 0 .5\n2 .25 0 0 .5\n', encoding='utf-8')
            (source/'rt.inp').write_text("&system\n nelec=4\n/\n&pseudo\n file_pseudo(1)='pseudo_rps.dat'\n/\n&kgrid\n file_kw='tables/k!.dat'\n/\n", encoding='utf-8')
            session=NativeGSSession(SimpleNamespace(work_root=work,decomposition=(1,1,1,1,1),sha256='a'*64),native,lib)
            state=session.load(source,material_id='silicon')
            self.assertEqual((state.directory/'tables/k!.dat').read_bytes(),table.read_bytes())
            self.assertIn(('tables/k!.dat',table.read_bytes()),state._assets)
            self.assertEqual(state.material_id,'silicon')
            self.assertEqual(fn.call_count,1)
            session.backend._ordinary_rt=True
            bad=source/'unsupported.inp'
            bad.write_text((source/'rt.inp').read_text(encoding='utf-8')+"&functional\n xc='hse06'\n/\n", encoding='utf-8')
            with self.assertRaisesRegex(InputError,'HSE-disabled'):
                session.load(source,'unsupported.inp')
            self.assertEqual(fn.call_count,1)  # unsupported hybrid never reaches native initialization
            self.assertEqual(len(session._states),1)
            if importlib.util.find_spec('f90nml'):
                description=state.input_metadata()
                self.assertEqual(description.settings['k_sampling']['mode'],'file')
                self.assertEqual(description.as_dict()['evidence']['origin'],'imported')
            table.unlink()
            if importlib.util.find_spec('f90nml'):
                self.assertEqual(description.as_dict(),state.input_metadata().as_dict())
            with self.assertRaisesRegex(InputError,'k!.dat'):session.load(source)
            self.assertEqual(fn.call_count,1)
            self.assertEqual(len(list(work.glob('gs-import-*'))),1)

    def test_retained_gamma_archive_roundtrip_and_source_independence(self):
        import tempfile
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.native_gs import NativeGSState, NativeGSArray, NativeGSInfo
        from salmonpy.dft import DFT, Pseudopotential
        from salmonpy.gs_archive import GroundStateArchive
        model=DFT((2,),np.diag([8.,9.,10.]),[[0.,0.,0.]],
                  (Pseudopotential(2,0,'_rps.dat',b'synthetic only'),),2,2,(8,10,12),(1,1,1))
        comm=SimpleNamespace(size=1,rank=0,allgather=lambda v:[v])
        session=SimpleNamespace(_live=lambda:None,comm=comm,backend=SimpleNamespace(
            decomposition=(1,1,1,1,1),sha256='a'*64))
        state=NativeGSState(session,1,None,'film-a',model);state._identity='synthetic-owner'
        shape=(8,10,12);real=np.arange(8*10*12*2,dtype=float).reshape((*shape,2))/1000
        waves=real+1j*(real+.125)
        padded=np.full((10,14,18,1,2,1,1),complex(999,999))
        padded[1:9,2:12,3:15,0,:,0,0]=waves
        arrays={'density':NativeGSArray(np.ones(shape),(1,1,1),'density','bohr^-3'),
                'orbitals':NativeGSArray(padded,(0,-1,-2,1,1,1,1),'orbitals','native'),
                'occupations':NativeGSArray(np.array([2.,0.]).reshape(2,1,1),(1,1,1),'occupations','1'),
                'eigenvalues':NativeGSArray(np.array([-1.,.5]).reshape(2,1,1),(1,1,1),'eigenvalues','hartree')}
        state.array=Mock(side_effect=lambda q:arrays[q])
        info=NativeGSInfo(-2.,1e-5,1e-9,7,False,1,2)
        with tempfile.TemporaryDirectory() as tmp, patch.object(NativeGSState,'info',new_callable=unittest.mock.PropertyMock,return_value=info):
            target=Path(tmp)/'archive'
            with self.assertWarnsRegex(RuntimeWarning,'not converged'):
                archive=state.export_archive(target,orbital_block=1)
            expected=waves.transpose(3,2,1,0)[None].copy()
            np.testing.assert_array_equal(archive.wavefunctions(0),expected[0])
            self.assertEqual(archive.metadata['provenance']['material_id'],'film-a')
            self.assertFalse(archive.metadata['provenance']['converged'])
            np.testing.assert_allclose(archive.array('density'),2*abs(expected[0,0])**2,rtol=1e-15,atol=0)
            self.assertEqual(padded[0,0,0,0,0,0,0],999+999j)
            with self.assertRaises(FileExistsError):state.export_archive(target)
            old=arrays['orbitals']
            arrays['orbitals']=NativeGSArray(padded,(5,5,5,1,1,1,1),'orbitals','native')
            with self.assertRaisesRegex(ValueError,'halos'):
                state.export_archive(Path(tmp)/'invalid-halo')
            self.assertFalse((Path(tmp)/'invalid-halo').exists())
            arrays['orbitals']=old
            # Real native orbitals are returned by the public reader as complex+0j.
            padded.imag[:]=0
            with self.assertWarns(RuntimeWarning):
                real_archive=state.export_archive(Path(tmp)/'real-archive')
            np.testing.assert_array_equal(real_archive.wavefunctions(0),expected[0].real.astype(complex))
            padded[:]=0;state.closed=True
            reopened=GroundStateArchive.open(target)
            np.testing.assert_array_equal(reopened.wavefunctions(0),expected[0])
            with self.assertRaises(ValueError):reopened.wavefunctions(0).flat[0]=0

    def test_retained_regular_multik_archive_preserves_order_weights_and_independence(self):
        import tempfile
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.native_gs import NativeGSState,NativeGSArray,NativeGSInfo
        from salmonpy.dft import DFT,Pseudopotential
        from salmonpy.gs_archive import GroundStateArchive
        comm=SimpleNamespace(size=1,rank=0,allgather=lambda v:[v])
        session=SimpleNamespace(_live=lambda:None,comm=comm,backend=SimpleNamespace(
            decomposition=(1,1,1,1,1),sha256='b'*64))
        # Distinct cell/grid/k/XC model values; no solver or real GS data involved.
        with tempfile.TemporaryDirectory() as tmp:
            for mesh in ((2,1,1),(3,1,1),(2,3,1),(2,2,2)):
                with self.subTest(mesh=mesh):
                    nk=int(np.prod(mesh));grid=(8,10,12)
                    model=DFT((2,),np.diag([8.,10.,12.]),[[.1,.2,.3]],
                              (Pseudopotential(2,0,'_rps.dat',b'synthetic'),),2,2,grid,mesh,xc='libxc_pbe')
                    state=NativeGSState(session,2,None,'multik',model);state._identity='synthetic-multik'
                    rng=np.random.default_rng(nk)
                    waves=rng.normal(size=(nk,2,12,10,8))+1j*rng.normal(size=(nk,2,12,10,8))
                    raw=waves.transpose(4,3,2,1,0)[:,:,:,None,:,:,None].copy()
                    occ=np.column_stack((np.linspace(.5,1.5,nk),np.linspace(1.5,.5,nk)))
                    eigen=np.arange(nk*2,dtype=float).reshape(nk,2)/7
                    values={'density':NativeGSArray(np.zeros(grid),(1,1,1),'density','bohr^-3'),
                            'orbitals':NativeGSArray(raw,(1,1,1,1,1,1,1),'orbitals','native'),
                            'occupations':NativeGSArray(occ.T[:,:,None],(1,1,1),'occupations','1'),
                            'eigenvalues':NativeGSArray(eigen.T[:,:,None],(1,1,1),'eigenvalues','hartree')}
                    state.array=Mock(side_effect=lambda name:values[name])
                    info=NativeGSInfo(-2.,1e-12,1e-9,10,True,1,2)
                    target=Path(tmp)/('mesh-'+'-'.join(map(str,mesh)))
                    with patch.object(NativeGSState,'info',new_callable=unittest.mock.PropertyMock,return_value=info):
                        archive=state.export_archive(target,orbital_block=1)
                    for k in range(nk):np.testing.assert_array_equal(archive.wavefunctions(k),waves[k])
                    np.testing.assert_array_equal(archive.array('occupations'),occ)
                    np.testing.assert_array_equal(archive.array('eigenvalues'),eigen)
                    np.testing.assert_array_equal(archive.array('weights'),np.full(nk,1/nk))
                    coordinates=archive.array('kpoints')
                    # Native order has x fastest, then y, then z.
                    for k,coordinate in enumerate(coordinates):
                        ix=k%mesh[0];iy=(k//mesh[0])%mesh[1];iz=k//(mesh[0]*mesh[1])
                        np.testing.assert_allclose(coordinate,[(ix+.5)/mesh[0]-.5,
                            (iy+.5)/mesh[1]-.5,(iz+.5)/mesh[2]-.5],rtol=0,atol=0)
                    expected=sum((occ[k,b]/nk)*abs(waves[k,b])**2 for k in range(nk) for b in range(2))
                    np.testing.assert_allclose(archive.array('density'),expected,rtol=1e-15,atol=0)
                    original=waves.copy();raw[:]=0;state.closed=True
                    reopened=GroundStateArchive.open(target)
                    for k in range(nk):np.testing.assert_array_equal(reopened.wavefunctions(k),original[k])

    def test_retained_export_rejects_unknown_layout_before_writing(self):
        import tempfile
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.native_gs import NativeGSState
        from salmonpy.errors import InputError
        from salmonpy.dft import DFT,Pseudopotential
        model=DFT((2,),np.eye(3)*8,[[0,0,0]],
                  (Pseudopotential(2,0,'_rps.dat',b'synthetic'),),2,1,(8,8,8),(1,1,1))
        comm=SimpleNamespace(size=1,allgather=lambda v:[v])
        session=SimpleNamespace(_live=lambda:None,comm=comm,backend=SimpleNamespace(decomposition=(1,1,1,1,1)))
        state=NativeGSState(session,1,None,'a',None);state.array=Mock()
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'archive'
            with self.assertRaisesRegex(InputError,'DFT'):state.export_archive(target)
            state._calculation=model;comm.size=2
            with self.assertRaisesRegex(InputError,'decomposition'):state.export_archive(target)
            self.assertFalse(target.exists());state.array.assert_not_called()



class NativeGSLinkTests(unittest.TestCase):
    def tool(self):
        root=Path(__file__).resolve().parents[2]
        import salmonpy
        path=Path(salmonpy.__file__).parent/'_runtime_source/tools/build_embedded_tddft.py'
        if not path.exists():path=root/'tools/build_embedded_tddft.py'
        spec=importlib.util.spec_from_file_location('gs_link_test',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module

    def test_darwin_mpi_wrapper_does_not_interpose_blas_or_duplicate_sentinels(self):
        tool=self.tool()
        def show(command,**kwargs):
            return 'gfortran\n' if command[-1]=='--showme:command' else '-L/mpi -Wl,-flat_namespace -lmpi_ignore -lmpi\n'
        with patch.object(tool.sys,'platform','darwin'),patch.object(tool.subprocess,'check_output',side_effect=show):
            library=tool.mpi_link_command(['mpifort','object.o','-lopenblas'],shared=True)
            host=tool.mpi_link_command(['mpifort','probe.o','-lnative'])
        self.assertEqual(library[0],'gfortran')
        self.assertNotIn('-Wl,-flat_namespace',library)
        self.assertIn('-Wl,-commons,use_dylibs',library)
        self.assertLess(library.index('-lmpi'),library.index('-lmpi_ignore'))
        self.assertIn('-dynamiclib',library);self.assertNotIn('-dynamiclib',host)

    def test_linux_wrapper_and_flags_stay_intact(self):
        tool=self.tool()
        with patch.object(tool.sys,'platform','linux'),patch.object(tool.subprocess,'check_output') as probe:
            original=['mpifort','object.o','-lopenblas']
            self.assertEqual(tool.mpi_link_command(original,shared=True),['mpifort','-shared','object.o','-lopenblas'])
            self.assertEqual(tool.mpi_link_command(original),original)
            probe.assert_not_called()

    def test_unconverged_scf_review_retains_native_owner_and_partial_steps(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, PropertyMock
        from salmonpy.native_gs import NativeGSState
        from salmonpy.errors import SCFReviewRequired
        import tempfile
        comm=SimpleNamespace(allgather=lambda value:[value])
        session=SimpleNamespace(comm=comm,_live=lambda:None,lib=Mock(),
                                _check=Mock(),_gs_call=Mock(return_value=0))
        with tempfile.TemporaryDirectory() as tmp:
            state=NativeGSState(session,1,Path(tmp)/'owner','A',None)
            state._scf_ready=Mock()
            state.write_scf_report=Mock(side_effect=lambda path:path)
            info=SimpleNamespace(converged=False)
            with patch.object(NativeGSState,'info',new_callable=PropertyMock,return_value=info), patch.object(
                    NativeGSState,'scf_status',new_callable=PropertyMock) as status:
                status.return_value={'paused':True}
                self.assertIs(state.continue_scf(steps=2),info)
                state.write_scf_report.assert_not_called()
                status.return_value={'paused':False}
                with self.assertWarns(RuntimeWarning),self.assertRaises(SCFReviewRequired) as stopped:
                    state.continue_scf(steps=2)
                self.assertIs(stopped.exception.result,state)
                self.assertFalse(state.closed)
                state.write_scf_report.assert_called_once()
                state.write_scf_report.reset_mock()
                self.assertIs(state.continue_scf(steps=2,allow_unconverged=True),info)
                state.write_scf_report.assert_not_called()
                state.write_scf_report.side_effect=OSError('diagnostic disk unavailable')
                with self.assertWarns(RuntimeWarning),self.assertRaises(SCFReviewRequired) as failed_report:
                    state.continue_scf(steps=2)
                self.assertIsNone(failed_report.exception.report_directory)
                self.assertIs(failed_report.exception.result,state)
                self.assertFalse(state.closed)

    def test_scf_snapshot_owner_and_step_admission_precede_native_calls(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.native_gs import NativeGSState,NativeSCFSnapshot
        from salmonpy.errors import InputError
        comm=SimpleNamespace(allgather=lambda value:[value])
        session=SimpleNamespace(comm=comm,_live=lambda:None,lib=Mock())
        first=NativeGSState(session,1,None,'A',None)
        second=NativeGSState(session,2,None,'B',None)
        saved=NativeSCFSnapshot(first,7)
        with self.assertRaises(InputError):second.restore(saved)
        with self.assertRaises(InputError):first.continue_scf(steps=0)
        session.lib.sp_gs_scf_restore.assert_not_called()
        session.lib.sp_gs_continue.assert_not_called()

        import pickle
        from unittest.mock import PropertyMock

        first._scf_ready = Mock()
        session._check = Mock()
        session._gs_call = Mock(return_value=0)
        for invalid in (None, object(), NativeSCFSnapshot(second, 7)):
            with self.subTest(snapshot=invalid):
                with self.assertRaises(InputError):
                    first.restore(invalid)
                session._gs_call.assert_not_called()
        saved.closed = True
        with self.assertRaises(InputError):
            first.restore(saved)
        session._gs_call.assert_not_called()
        saved.closed = False
        with self.assertRaisesRegex(TypeError, 'live in-memory tokens'):
            pickle.dumps(saved)
        with patch.object(NativeGSState, 'info', new_callable=PropertyMock,
                          return_value=SimpleNamespace(converged=False)):
            first.restore(saved)
        session._gs_call.assert_called_once_with(
            first.directory, session.lib.sp_gs_scf_restore, first._token, saved._token)
        self.assertFalse(first._metadata_converged)
        session._gs_call.reset_mock()
        saved.close()
        self.assertTrue(saved.closed)
        session.lib.sp_gs_scf_snapshot_close.assert_called_once_with(first._token, saved._token)
        saved.close()
        session.lib.sp_gs_scf_snapshot_close.assert_called_once()
        with self.assertRaises(InputError):
            first.restore(saved)
        session._gs_call.assert_not_called()
        first.closed = True
        with self.assertRaises(InputError):
            first.restore(NativeSCFSnapshot(first, 8))
        session._gs_call.assert_not_called()

    def test_common_scf_target_binds_local_tokens_and_rejects_wrong_owner_or_atomic_fallback(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.native_gs import NativeGSState,NativeSCFSnapshot
        from salmonpy.checkpointing import execute_checkpoint,restore_checkpoint,CheckpointState
        from salmonpy.errors import InputError
        comm=SimpleNamespace(allgather=lambda value:[value])
        session=SimpleNamespace(comm=comm,_live=lambda:None,
            backend=SimpleNamespace(decomposition=(1,1,1,1,1)),
            lib=SimpleNamespace(sp_gs_scf_info=lambda *args:0),_check=lambda code:None)
        state=NativeGSState(session,1,None,'film',None)
        state._identity='model/runtime';state._scf_ready=Mock()
        other=NativeGSState(session,2,None,'film',None)
        other._identity=state._identity;other._scf_ready=Mock()
        saved=NativeSCFSnapshot(state,7)
        state.snapshot=Mock(return_value=saved);state.restore=Mock()
        groups=[{'name':'gs','ranks':[0],'point_ids':['film']}]
        target=state.checkpoint_target()
        self.assertIsNone(target.restore);state.snapshot.assert_not_called()
        result=execute_checkpoint(None,groups,states={'film':target})
        self.assertIs(result['states']['film'],saved)
        self.assertNotEqual(state.checkpoint_capability.identity,other.checkpoint_capability.identity)
        with self.assertRaises(InputError):other.checkpoint_target(saved)
        with self.assertRaises(InputError):
            execute_checkpoint(None,groups,states={'film':other.checkpoint_target()},
                               operation='restore',saved=result['compatibility'])
        restore=state.checkpoint_target(saved)
        with self.assertRaises(InputError):
            restore_checkpoint(None,groups,states={'film':restore},
                live=CheckpointState(states={'film':state}),saved=result['compatibility'])
        state.restore.assert_not_called()
        execute_checkpoint(None,groups,states={'film':restore},operation='restore',saved=result['compatibility'])
        state.restore.assert_called_once_with(saved)
        saved.closed=True
        with self.assertRaises(InputError):state.checkpoint_target(saved)

    def test_scf_candidate_reservation_stage_discard_and_publication(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.native_gs import _SCFRestoreCandidate
        from salmonpy.errors import InputError
        calls=Mock(return_value=0)
        session=SimpleNamespace(comm=SimpleNamespace(allgather=lambda v:[v]),
            _check=lambda rc:None,_gs_call=lambda directory,fn,*args:fn(*args))
        state=SimpleNamespace(session=session,_scf_ready=lambda:None,directory=None,_token=1,
            _restore_candidate=object(),info=SimpleNamespace(converged=False))
        snapshot=SimpleNamespace(closed=False,_token=2)
        candidate=_SCFRestoreCandidate(state,snapshot,calls)
        with self.assertRaises(InputError):candidate.stage()
        calls.assert_not_called()
        state._restore_candidate=None
        self.assertIs(candidate.stage(),candidate)
        candidate.discard();self.assertIsNone(state._restore_candidate)
        self.assertEqual([call.args[-1] for call in calls.call_args_list],[2,4])
        with self.assertRaises(InputError):candidate.publish()
        candidate=_SCFRestoreCandidate(state,snapshot,calls)
        candidate.stage();self.assertIs(candidate.publish(),state)
        self.assertIsNone(state._restore_candidate)
        self.assertFalse(state._metadata_converged)
        with self.assertRaises(InputError):candidate.stage()
        def reject(code):
            if code:raise InputError('native admission')
        candidate=_SCFRestoreCandidate(state,snapshot,calls)
        with self.assertRaisesRegex(RuntimeError,'host failure'):
            with candidate.stage() as staged:
                self.assertIs(staged,candidate)
                raise RuntimeError('host failure')
        self.assertIsNone(state._restore_candidate)
        candidate.close()  # idempotent after the exceptional context exit
        session._check=reject;failed=Mock(return_value=11)
        candidate=_SCFRestoreCandidate(state,snapshot,failed)
        with self.assertRaises(InputError):candidate.stage()
        candidate.discard()
        self.assertIsNone(state._restore_candidate)
        self.assertEqual([call.args[-1] for call in failed.call_args_list],[2])
