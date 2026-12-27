"""Native adapter admission/state tests with no MPI initialization or compilation."""
import ctypes as c
import hashlib
import json
import os
import sys
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from salmonpy.errors import InputError,RuntimeFailure
from salmonpy.fast_hse_mpi import NativeFastHSEBackend,_State


class FakeComm:
    size=1
    rank=0
    def allgather(self,value):return [value]


class NativeFastHSETests(unittest.TestCase):
    def test_state_records_explicit_layout_without_inferring_k_ownership(self):
        native = SimpleNamespace(context=SimpleNamespace(solver_comm=SimpleNamespace(size=2)))
        for layout in ((2, 1, 1, 1, 1), (1, 2, 1, 1, 1), (1, 1, 2, 1, 1)):
            state = _State(native, SimpleNamespace(), Path('/unused'), .01, 3,
                           'hse_taylor4', decomposition=layout)
            self.assertEqual(state.checkpoint_decomposition, layout)
            with self.assertRaises(AttributeError):
                state.checkpoint_decomposition = (2, 1, 1, 1, 1)
        for layout in ((1,), (1, 0, 2, 1, 1), (True, 2, 1, 1, 1), (1, 1, 1, 1, 1)):
            with self.assertRaises((InputError, TypeError)):
                _State(native, SimpleNamespace(), Path('/unused'), .01, 3,
                       'hse_taylor4', decomposition=layout)

    def test_repartition_capability_and_timing_are_not_inferred_from_layout(self):
        states = []
        for layout in ((1, 1, 1, 1, 1), (1, 2, 1, 1, 1)):
            native = SimpleNamespace(context=SimpleNamespace(solver_comm=SimpleNamespace(size=layout[1])))
            state = _State(native, SimpleNamespace(), Path('/unused'), .01, 3,
                           'hse_taylor4', decomposition=layout, orbital_repartition=True)
            self.assertTrue(state.checkpoint_orbital_repartition)
            with self.assertRaises(AttributeError):
                state.checkpoint_orbital_repartition = False
            states.append(state)
        self.assertEqual(states[0].timing, states[1].timing)

    def test_shared_example_help_needs_no_mpi_initialization(self):
        from _subprocess import run_source_python
        no_mpi = self.root / 'no-mpi'
        no_mpi.mkdir()
        (no_mpi / 'mpi4py.py').write_text("raise AssertionError('unexpected MPI import')\n", encoding='utf-8')
        result = run_source_python(
            [sys.executable, '-m', 'salmonpy.examples.shared_fast_hse', '--help'],
            env=dict(os.environ, PYTHONPATH=str(no_mpi)),
            capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--decomposition', result.stdout)

    def test_backend_orbital_decomposition_is_explicit_and_lazy(self):
        with patch('salmonpy.fast_hse_mpi.c.CDLL', side_effect=AssertionError('constructor loads library')):
            backend = NativeFastHSEBackend(self.record, self.root, decomposition=(1, 2, 1, 1, 1))
        self.assertEqual(backend.decomposition, (1, 2, 1, 1, 1))
        with self.assertRaisesRegex(InputError, 'registry'):
            backend.open_registry(None)
        with self.assertRaises(AttributeError):
            backend.decomposition = (2, 1, 1, 1, 1)
        for layout in ((1,), (True, 2, 1, 1, 1)):
            with self.assertRaises(InputError):
                NativeFastHSEBackend(self.record, self.root, decomposition=layout)
        for flags in ({'allow_symmetry': True}, {'registry_model': True}):
            with self.assertRaises(InputError):
                NativeFastHSEBackend(self.record, self.root, decomposition=(1, 2, 1, 1, 1), **flags)

    def test_spatial_decomposition_is_explicit_and_lazy(self):
        with patch('salmonpy.fast_hse_mpi.c.CDLL', side_effect=AssertionError('constructor loads library')):
            backend = NativeFastHSEBackend(self.record, self.root, decomposition=(1, 1, 2, 1, 1))
        self.assertEqual(backend.decomposition, (1, 1, 2, 1, 1))
        for flags in ({'allow_symmetry': True}, {'registry_model': True}):
            with self.assertRaises(InputError):
                NativeFastHSEBackend(self.record, self.root, decomposition=(1, 1, 2, 1, 1), **flags)
        # Orbital/spatial counts are not capped; k splitting with spatial ownership is.
        larger = NativeFastHSEBackend(self.record, self.root, decomposition=(1, 3, 2, 1, 1))
        self.assertEqual(larger.supported_group_sizes, (6,))
        with self.assertRaises(InputError):
            NativeFastHSEBackend(self.record, self.root, decomposition=(2, 1, 2, 1, 1))

    def test_mixed_layout_is_explicit_and_requires_its_own_runtime(self):
        from salmonpy.fast_hse_mpi import _spatial_profile, _require_mixed_protocol
        layout = (1, 2, 2, 1, 1)
        with patch('salmonpy.fast_hse_mpi.c.CDLL', side_effect=AssertionError('eager load')):
            backend = NativeFastHSEBackend(self.record, self.root, decomposition=layout)
        self.assertEqual(backend.supported_group_sizes, (4,))
        ordinary = NativeFastHSEBackend(self.record, self.root)
        self.assertIsNone(ordinary.supported_group_sizes)
        for flags in ({'allow_symmetry': True}, {'registry_model': True}):
            with self.assertRaises(InputError):
                NativeFastHSEBackend(self.record, self.root, decomposition=layout, **flags)
        groups = {'functional': "xc='hse06', exx_factor_mode='learned'",
                  'system': 'nstate=2', 'kgrid': 'num_kgrid=2,2,2'}
        _spatial_profile(groups, 'hse_taylor4', layout, False)
        for library in (SimpleNamespace(), SimpleNamespace(
                sp_fast_hse_mixed_ace_protocol=c.CFUNCTYPE(c.c_int)(lambda: 0))):
            with self.assertRaises(InputError):
                _require_mixed_protocol(library, layout)
        _require_mixed_protocol(SimpleNamespace(
            sp_fast_hse_mixed_ace_protocol=c.CFUNCTYPE(c.c_int)(lambda: 1)), layout)
        # Layouts beyond 2x2 need the protocol-2 native admission.
        for larger in ((1, 3, 2, 1, 1), (1, 2, 2, 2, 1)):
            _spatial_profile(dict(groups, system='nstate=4'), 'hse_taylor4', larger, False)
            with self.assertRaises(InputError):
                _require_mixed_protocol(SimpleNamespace(
                    sp_fast_hse_mixed_ace_protocol=c.CFUNCTYPE(c.c_int)(lambda: 1)), larger)
            _require_mixed_protocol(SimpleNamespace(
                sp_fast_hse_mixed_ace_protocol=c.CFUNCTYPE(c.c_int)(lambda: 2)), larger)

    def test_pbe0_parallel_profile_requires_explicit_runtime_support(self):
        from salmonpy.fast_hse_mpi import _orbital_profile, _spatial_profile
        from salmonpy import fast_hse_mpi as module
        for functional in ("xc='pbe0', exx_factor_mode='off'",
                           "xc='pbe0', pbe0_rsh_file='material.rsh', exx_factor_mode='learned'"):
            groups = {'functional': functional, 'system': 'nstate=2',
                      'kgrid': 'num_kgrid=2,2,2'}
            for layout in ((1,2,1,1,1), (1,1,2,1,1), (1,2,2,1,1)):
                with self.subTest(functional=functional, layout=layout):
                    _orbital_profile(groups, 'hse_taylor4', layout, False)
                    _spatial_profile(groups, 'hse_taylor4', layout, False)
                    with self.assertRaises(InputError):
                        module._require_pbe0_parallel_protocol(SimpleNamespace(), groups, layout)
                    for value in (0, 1):
                        query = c.CFUNCTYPE(c.c_int)(lambda: value)
                        lib = SimpleNamespace(sp_fast_hse_pbe0_parallel_protocol=query)
                        if value == 1:
                            module._require_pbe0_parallel_protocol(lib, groups, layout)
                        else:
                            with self.assertRaises(InputError):
                                module._require_pbe0_parallel_protocol(lib, groups, layout)
        # Beyond two orbital/spatial ranks, only protocol-2 libraries are admitted.
        groups = {'functional': "xc='pbe0', exx_factor_mode='off'", 'system': 'nstate=4',
                  'kgrid': 'num_kgrid=2,2,2'}
        for layout in ((1,3,1,1,1), (1,1,2,2,1), (1,3,2,1,1)):
            with self.subTest(larger=layout):
                old_lib = SimpleNamespace(sp_fast_hse_pbe0_parallel_protocol=c.CFUNCTYPE(c.c_int)(lambda: 1))
                with self.assertRaises(InputError):
                    module._require_pbe0_parallel_protocol(old_lib, groups, layout)
                new_lib = SimpleNamespace(sp_fast_hse_pbe0_parallel_protocol=c.CFUNCTYPE(c.c_int)(lambda: 2))
                module._require_pbe0_parallel_protocol(new_lib, groups, layout)

    def test_spatial_profile_and_library_capability_are_explicit(self):
        from salmonpy.fast_hse_mpi import _spatial_profile, _require_spatial_protocol
        groups = {'functional': "xc='hse06', exx_factor_mode='learned'",
                  'system': 'nstate=2', 'kgrid': 'num_kgrid=2,2,2'}
        layout = (1, 1, 2, 1, 1)
        _spatial_profile(groups, 'hse_taylor4', layout, False)
        for wrong in ({'functional': "xc='pbe0', exx_factor_mode='learned'"},
                      {'system': 'nstate=2, temperature=300'},
                      {'functional': "xc='hse06', exx_factor_mode='strict'"}):
            with self.assertRaises(InputError):
                _spatial_profile(dict(groups, **wrong), 'hse_taylor4', layout, False)
        with self.assertRaises(InputError):
            _require_spatial_protocol(SimpleNamespace(), layout)
        query = c.CFUNCTYPE(c.c_int)(lambda: 1)
        _require_spatial_protocol(SimpleNamespace(sp_fast_hse_spatial_ace_protocol=query), layout)
        bad = c.CFUNCTYPE(c.c_int)(lambda: 0)
        with self.assertRaises(InputError):
            _require_spatial_protocol(SimpleNamespace(sp_fast_hse_spatial_ace_protocol=bad), layout)
        # More than two spatial ranks need the protocol-2 native admission.
        larger = (1, 1, 2, 2, 1)
        _spatial_profile(groups, 'hse_taylor4', larger, False)
        with self.assertRaises(InputError):
            _require_spatial_protocol(SimpleNamespace(sp_fast_hse_spatial_ace_protocol=query), larger)
        newer = c.CFUNCTYPE(c.c_int)(lambda: 2)
        _require_spatial_protocol(SimpleNamespace(sp_fast_hse_spatial_ace_protocol=newer), larger)
        _require_spatial_protocol(SimpleNamespace(sp_fast_hse_spatial_ace_protocol=newer), layout)

    def test_orbital_profile_rejects_other_numerical_routes(self):
        from salmonpy.fast_hse_mpi import _orbital_profile
        groups = {'functional': "xc='hse06', exx_factor_mode='off'",
                  'system': 'nstate=2', 'kgrid': 'num_kgrid=2,2,2'}
        layout = (1, 2, 1, 1, 1)
        _orbital_profile(groups, 'hse_taylor4', layout, False)
        _orbital_profile(groups, 'hse_taylor4', (1, 1, 1, 1, 1), False, check_serial=True)
        _orbital_profile(dict(groups, functional="xc='pbe0'"), 'hse_taylor4',
                         (1, 1, 1, 1, 1), False, check_serial=True)
        uppercase = dict(groups, functional="xc='hse06', exx_factor_mode='OFF', exx_local_backend='CPU', exx_pair_screening='OFF'")
        _orbital_profile(uppercase, 'hse_taylor4', layout, False)
        _orbital_profile(dict(groups, functional="xc='hse06', exx_factor_mode='learned'"),
                         'hse_taylor4', layout, False)
        for key, body in (('functional', "xc='hse06', exx_factor_mode='strict'"),
                          ('functional', "xc='libxc_pbe', exx_factor_mode='off'"),
                          ('system', 'nstate=1'), ('system', 'nstate=2, temperature_k=300'),
                          ('system', 'nstate=2, temperature=0'), ('kgrid', 'num_kgrid=1,1,1'),
                          ('system', 'nstate=2, al_vec1=8,1,0'),
                          ('functional', "xc='hse06', exx_factor_mode='off', exx_local_backend='gpu'")):
            with self.assertRaises(InputError):
                _orbital_profile(dict(groups, **{key: body}), 'hse_taylor4', layout, False)
        for propagation, symmetry in (('hse_taylor4_full', False), ('hse_ptcn', False), ('hse_taylor4', True)):
            with self.assertRaises(InputError):
                _orbital_profile(groups, propagation, layout, symmetry)

    def test_orbital_missing_runtime_refused_before_work_copy_or_attachment(self):
        from salmonpy.fast_hse import _Initial
        from salmonpy import fast_hse_mpi as hse
        bundle = self.root / 'initial'
        bundle.mkdir()
        (bundle / 'inputfile').write_text(
            "&calculation theory='tddft_response' /\n"
            "&system nstate=2 /\n&kgrid num_kgrid=2,2,2 /\n"
            "&functional xc='hse06',exx_factor_mode='off' /\n"
            "&propagation propagator='hse_taylor4' /\n", encoding='utf-8',
        )
        initial = _Initial(bundle, 'inputfile', (), 3, 'hse_taylor4')
        backend = NativeFastHSEBackend(self.record, self.root, decomposition=(1, 2, 1, 1, 1))
        context = SimpleNamespace(solver_comm=SimpleNamespace(size=2, allgather=lambda v: [v, v]), point_ids=(1,))
        before = sorted(str(p.relative_to(self.root)) for p in self.root.rglob('*'))
        with patch.object(hse, '_used', False), patch.object(hse.embedded, '_used', False), \
             patch.object(hse.embedded, '_manifest', return_value=()), \
             patch.object(hse.c, 'CDLL', return_value=SimpleNamespace()), \
             patch.object(hse, '_copy_bundle', side_effect=AssertionError('copy before admission')) as copying, \
             patch.object(hse, 'NativeParallelContext', side_effect=AssertionError('MPI attach before admission')):
            with self.assertRaisesRegex(InputError, 'orbital HSE'):
                backend.create_state(initial, 1, .01, context)
        copying.assert_not_called()
        self.assertEqual(before, sorted(str(p.relative_to(self.root)) for p in self.root.rglob('*')))

    def test_spatial_missing_runtime_refused_before_work_copy_or_attachment(self):
        from salmonpy.fast_hse import _Initial
        from salmonpy import fast_hse_mpi as hse
        bundle = self.root / 'initial'
        bundle.mkdir()
        (bundle / 'inputfile').write_text(
            "&calculation theory='tddft_response' /\n"
            "&system nstate=2 /\n&kgrid num_kgrid=2,2,2 /\n"
            "&functional xc='hse06',exx_factor_mode='off' /\n"
            "&propagation propagator='hse_taylor4' /\n", encoding='utf-8',
        )
        initial = _Initial(bundle, 'inputfile', (), 3, 'hse_taylor4')
        backend = NativeFastHSEBackend(self.record, self.root, decomposition=(1, 1, 2, 1, 1))
        context = SimpleNamespace(solver_comm=SimpleNamespace(size=2, allgather=lambda v: [v, v]), point_ids=(1,))
        before = sorted(str(p.relative_to(self.root)) for p in self.root.rglob('*'))
        with patch.object(hse, '_used', False), patch.object(hse.embedded, '_used', False), \
             patch.object(hse.embedded, '_manifest', return_value=()), \
             patch.object(hse.c, 'CDLL', return_value=SimpleNamespace()), \
             patch.object(hse, '_copy_bundle', side_effect=AssertionError('copy before admission')) as copying, \
             patch.object(hse, 'NativeParallelContext', side_effect=AssertionError('MPI attach before admission')):
            with self.assertRaisesRegex(InputError, 'spatial HSE'):
                backend.create_state(initial, 1, .01, context)
        copying.assert_not_called()
        self.assertEqual(before, sorted(str(p.relative_to(self.root)) for p in self.root.rglob('*')))

    def test_mixed_missing_runtime_refused_before_work_copy_or_attachment(self):
        from salmonpy.fast_hse import _Initial
        from salmonpy import fast_hse_mpi as hse
        bundle = self.root / 'initial'
        bundle.mkdir()
        (bundle / 'inputfile').write_text(
            "&calculation theory='tddft_response' /\n"
            "&system nstate=2 /\n&kgrid num_kgrid=2,2,2 /\n"
            "&functional xc='hse06',exx_factor_mode='off' /\n"
            "&propagation propagator='hse_taylor4' /\n", encoding='utf-8',
        )
        initial = _Initial(bundle, 'inputfile', (), 3, 'hse_taylor4')
        backend = NativeFastHSEBackend(self.record, self.root, decomposition=(1, 2, 2, 1, 1))
        context = SimpleNamespace(solver_comm=SimpleNamespace(size=4, allgather=lambda v: [v] * 4), point_ids=(1,))
        before = sorted(str(p.relative_to(self.root)) for p in self.root.rglob('*'))
        with patch.object(hse, '_used', False), patch.object(hse.embedded, '_used', False), \
             patch.object(hse.embedded, '_manifest', return_value=()), \
             patch.object(hse.c, 'CDLL', return_value=SimpleNamespace()), \
             patch.object(hse, '_copy_bundle', side_effect=AssertionError('copy before admission')) as copying, \
             patch.object(hse, 'NativeParallelContext', side_effect=AssertionError('MPI attach before admission')):
            with self.assertRaisesRegex(InputError, 'mixed HSE'):
                backend.create_state(initial, 1, .01, context)
        copying.assert_not_called()
        self.assertEqual(before, sorted(str(p.relative_to(self.root)) for p in self.root.rglob('*')))

    def test_orbital_entry_requires_matching_runtime_protocol(self):
        from salmonpy.fast_hse_mpi import _require_orbital_protocol
        with self.assertRaises(InputError):
            _require_orbital_protocol(SimpleNamespace(), (1, 2, 1, 1, 1))
        for value in (0, 1, 2):
            query = lambda: value
            lib = SimpleNamespace(sp_fast_hse_orbital_ace_protocol=query)
            if value == 2:
                _require_orbital_protocol(lib, (1, 2, 1, 1, 1))
            else:
                with self.assertRaises(InputError):
                    _require_orbital_protocol(lib, (1, 2, 1, 1, 1))

    def test_pbe0_requires_declared_response_capability(self):
        from salmonpy.fast_hse_mpi import _require_functional_protocol
        groups = {'functional': "xc='pbe0'"}
        with self.assertRaises(InputError):
            _require_functional_protocol(SimpleNamespace(), groups)
        for version in (0, 1, 2):
            class Query:
                def __call__(self):
                    return version
            lib = SimpleNamespace(sp_fast_hse_pbe0_protocol=Query())
            if version == 1:
                _require_functional_protocol(lib, groups)
            else:
                with self.assertRaises(InputError):
                    _require_functional_protocol(lib, groups)
        _require_functional_protocol(SimpleNamespace(), {'functional': "xc='hse06'"})

    def test_performance_update_skips_votes_and_retains_symmetry_rejection(self):
        from pathlib import Path
        from types import SimpleNamespace
        from salmonpy.fast_hse_mpi import _State
        from salmonpy.errors import InputError,RuntimeFailure
        import numpy as np
        def forbidden(*args):raise AssertionError('per-step diagnostic collective')
        native=SimpleNamespace(_live=lambda:None,context=SimpleNamespace(solver_comm=SimpleNamespace(size=1,allgather=forbidden)))
        def step(old,new,j,energy):j[:]=new;energy._obj.value=2.;return 0
        lib=SimpleNamespace(sp_fast_hse_step_performance=step)
        state=_State(native,lib,Path('/unused'),.001,5,'taylor',decomposition=(1,1,1,1,1),execution_mode='performance')
        state._call_performance=lambda fn,*args:fn(*args)
        with self.assertRaises(AttributeError):state.execution_mode='checked'
        np.testing.assert_array_equal(state.advance([9.,9.,9.],[.1,.2,.3]),[.1,.2,.3])
        self.assertEqual(state.energy,2.)
        lib.sp_fast_hse_step_performance=lambda *args:34
        with self.assertRaises(InputError):state.advance(state.A,[0.,0.,0.])
        self.assertFalse(state.failed);self.assertEqual(state.steps,1)
        lib.sp_fast_hse_step_performance=lambda *args:30
        with self.assertRaises(RuntimeFailure):state.advance(state.A,[0.,0.,0.])
        self.assertTrue(state.failed)


    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.library=self.root/'native';self.library.write_bytes(b'not-loaded-by-constructor')
        self.record=self.root/'build.json'
        self.data={'schema':'salmonpy.fast-hse-mpi/1','status':'built-and-audited',
            'library':str(self.library),'sha256':hashlib.sha256(self.library.read_bytes()).hexdigest(),
            'origin_sha256':'a'*64}
        self.record.write_text(json.dumps(self.data), encoding='utf-8')

    def backend(self):return NativeFastHSEBackend(self.record,self.root)

    def state(self):
        comm=FakeComm()
        native=SimpleNamespace(context=SimpleNamespace(solver_comm=comm),_live=lambda:None,close=lambda:None)
        calls=[]
        def step(old,new,current,energy):
            calls.append((old.copy(),new.copy()));current[:]=[1,2,3]
            c.cast(energy,c.POINTER(c.c_double)).contents.value=7
            return 0
        def checkpoint(path,restore):return 0
        def info(step,A,current):
            c.cast(step,c.POINTER(c.c_int)).contents.value=2
            A[:]=[.2,.3,.4];current[:]=[4,5,6];return 0
        lib=SimpleNamespace(sp_fast_hse_step=step,sp_fast_hse_checkpoint=checkpoint,
                            sp_fast_hse_info=info,sp_fast_hse_close=lambda:0,
                            sp_io_directory_protocol=lambda:3,sp_io_directory_enter=lambda p:0,sp_io_directory_leave=lambda:None)
        state=_State(native,lib,self.root,.01,3,'hse_taylor4',decomposition=(comm.size,1,1,1,1),
                     execution_mode='checked')
        state.initialized=True
        return state,calls

    def test_coupled_vector_potential_projection(self):
        from salmonpy.material_response import _StepAdapter
        for mode in ('checked', 'performance'):
            state,calls = self.state()
            state._current_projector = np.diag([0.,0.,1.])
            state._execution_mode = mode
            state.lib.sp_fast_hse_step_performance = state.lib.sp_fast_hse_step
            state._call_performance = lambda fn,*args: fn(*args)
            adapter = _StepAdapter(state)
            raw = np.array([5e-17,-.3,.12])
            adapter.step(raw)
            adapter.step(np.array([1.,2.,-.25]))
            np.testing.assert_array_equal(raw,[5e-17,-.3,.12])
            np.testing.assert_array_equal(calls,[[[0,0,0],[0,0,.12]],[[0,0,.12],[0,0,-.25]]])
            np.testing.assert_array_equal(adapter.A,state.A)
            with self.assertRaises(InputError):
                adapter.step(np.array([np.nan,0.,1.]))
            self.assertEqual(len(calls),2)
            np.testing.assert_array_equal(adapter.A,[0,0,-.25])

    def test_coupled_general_projectors(self):
        from salmonpy._hse_geometry import material_endpoint
        state,_ = self.state()
        raw = np.array([1.,3.,-0.])
        self.assertIs(material_endpoint(state,raw),raw)
        state._current_projector = np.eye(3)
        self.assertEqual(material_endpoint(state,raw).tobytes(),raw.tobytes())
        state._current_projector = ((.5,.5,0.),(.5,.5,0.),(0.,0.,0.))
        np.testing.assert_array_equal(material_endpoint(state,raw),[2.,2.,0.])

    def test_oblique_near_cancellation_preserves_direction(self):
        from salmonpy._hse_geometry import material_endpoint
        state,_ = self.state()
        cell = np.array([[3.,-4.,0.],[4.,3.,0.],[0.,0.,5.]])
        state._current_projector = cell @ (np.diag([0.,1.,1.]) @ np.linalg.inv(cell))
        reflection = cell @ (np.diag([-1.,1.,1.]) @ np.linalg.inv(cell))
        for z in (1e-12, 1e-22, 0.):
            result = material_endpoint(state, [.009,.012,z])
            self.assertEqual(result[2], z)
            scale = max(abs(result))
            if scale:
                direction = result / scale
                self.assertLessEqual(max(abs(reflection @ direction - direction)), 1e-10)

    def test_projected_checkpoint_and_next_step(self):
        import json
        from salmonpy.material_response import _StepAdapter
        from salmonpy._coupled_checkpoint import _coupling_record, _check_material_A, _restore_protected
        from salmonpy.checkpointing import CheckpointCapability, check_checkpoint_compatibility
        state,calls = self.state()
        state._current_projector = np.diag([0.,0.,1.])
        raw = np.array([[.03,-.04,.12]])
        adapter = _StepAdapter(state)
        adapter.step(raw[0])
        context = SimpleNamespace(group=SimpleNamespace(name='material'),
                                  plan=SimpleNamespace(point_ids=(7,)))
        response = SimpleNamespace(states={7:state},_adapters={7:adapter},context=context,
                                   _A=raw.copy(),step_index=1,failed=False)
        coupled = SimpleNamespace(response=response,field=None,step_index=1,J=np.zeros((1,3)))
        data,_ = _coupling_record(coupled,False)
        data['states']['7'] = dict(A=state.A.tolist(), current=state.current.tolist())
        record = self.root/'projected.json'
        record.write_text(json.dumps(data),encoding='utf-8')
        data = json.loads(record.read_text(encoding='utf-8'))
        _check_material_A(state,data,7,0)
        data['states']['7']['A'][0] = .03
        with self.assertRaisesRegex(ValueError,'material A'):
            _check_material_A(state,data,7,0)
        data['states']['7']['A'][0] = 0.
        next_A = np.array([.5,.1,.33])
        adapter.step(next_A)
        response._A[:] = next_A
        groups = [dict(name='material',ranks=[0],point_ids=[7])]
        cap = CheckpointCapability('salmonpy.direct-state/1',('save','restore'),(1,))
        compatibility = check_checkpoint_compatibility(None,groups,states={7:cap})
        world = SimpleNamespace(rank=0,size=1,allgather=lambda x:[x])
        state.lib.sp_fast_hse_checkpoint_protocol = lambda:1
        def pending(step, A, J):
            c.cast(step,c.POINTER(c.c_int)).contents.value = 1
            A[:] = [0.,0.,.12]
            J[:] = [1.,2.,3.]
            return 0
        state.lib.sp_fast_hse_pending_endpoint_v2 = pending
        from salmonpy.checkpointing import AtomicRestoreError
        for invalid in (4.,float('inf'),float('nan')):
            data['states']['7']['current'][2] = invalid
            with self.assertRaisesRegex(AtomicRestoreError,'staged HSE current'):
                _restore_protected(world,coupled,self.root,data,compatibility,[])
            self.assertIsNone(state._restore_candidate)
            self.assertEqual(state.steps,2)
        data['states']['7']['current'][2] = 3.
        _restore_protected(world,coupled,self.root,data,compatibility,[])
        np.testing.assert_array_equal(response._A,raw)
        np.testing.assert_array_equal(response._adapters[7].A,[0.,0.,.12])
        response._adapters[7].step(next_A)
        np.testing.assert_array_equal(calls[-1],calls[-2])
        np.testing.assert_array_equal(calls[-1],[[0.,0.,.12],[0.,0.,.33]])

    def test_symmetry_opt_in_is_lazy_bounded_and_identity_bound(self):
        with patch('salmonpy.fast_hse_mpi.c.CDLL', side_effect=AssertionError('lazy')):
            ordinary = self.backend()
            symmetric = NativeFastHSEBackend(self.record, self.root, allow_symmetry=True)
        self.assertIsNone(ordinary.supported_group_sizes)
        self.assertIsNone(symmetric.supported_group_sizes)
        self.assertNotEqual(ordinary.identity, symmetric.identity)
        for value in (1, 'yes', None):
            with self.assertRaises(InputError):
                NativeFastHSEBackend(self.record, self.root, allow_symmetry=value)

    def test_field_rejection_requires_specific_protocol_and_preserves_state(self):
        for protocol in (None, 0, 1):
            state, _ = self.state()
            code = [34]
            def reject(old, new, current, energy):
                current[:] = 0
                c.cast(energy, c.POINTER(c.c_double)).contents.value = 0
                return code[0]
            state.lib.sp_fast_hse_step = reject
            if protocol is not None:
                state.lib.sp_fast_hse_symmetry_protocol = lambda: protocol
            with self.subTest(protocol=protocol), self.assertRaises(InputError if protocol == 1 else RuntimeFailure):
                state.step([1e-250, 0, 0])
            self.assertEqual(state.failed, protocol != 1)
            self.assertEqual(state.steps, 0)
            np.testing.assert_array_equal(state.A, np.zeros(3))
            if protocol == 1:
                code[0] = 0
                state.step([0, 0, .1])
                self.assertEqual(state.steps, 1)
            state.close()

    def test_symmetry_entry_requires_capability_and_preserves_legacy_selection(self):
        from salmonpy.fast_hse_mpi import _initializer
        old = lambda *a: 0
        old.argtypes = []
        new = lambda *a: 0
        legacy = SimpleNamespace(sp_fast_hse_init=old)
        self.assertIs(_initializer(legacy,False),old)
        with self.assertRaises(InputError):
            _initializer(legacy,True)
        for protocol in (0,1,2):
            lib = SimpleNamespace(sp_fast_hse_init=old,sp_fast_hse_init_symmetry=new,
                                  sp_fast_hse_symmetry_protocol=lambda:protocol)
            if protocol == 1:
                with self.assertRaisesRegex(InputError,'projector'):_initializer(lib,True)
                lib.sp_fast_hse_current_projector_protocol=lambda:0
                with self.assertRaisesRegex(InputError,'projector'):_initializer(lib,True)
                lib.sp_fast_hse_current_projector_protocol=lambda:1
                self.assertIs(_initializer(lib,True),new)
            else:
                with self.assertRaises(InputError):_initializer(lib,True)

    def test_symmetry_kmpi_requires_separate_native_capability(self):
        from salmonpy.fast_hse_mpi import _initializer
        old = lambda *a: 0
        old.argtypes = []
        new = lambda *a: 0
        lib = SimpleNamespace(sp_fast_hse_init=old,sp_fast_hse_init_symmetry=new,
                              sp_fast_hse_symmetry_protocol=lambda:1,sp_fast_hse_current_projector_protocol=lambda:1)
        with self.assertRaisesRegex(InputError,'k-MPI'):
            _initializer(lib,True,2)
        for value in (0,1,2,3):
            lib.sp_fast_hse_symmetry_kmpi_protocol = lambda:value
            if value in (1,2):
                self.assertIs(_initializer(lib,True,2),new)
            else:
                with self.assertRaisesRegex(InputError,'k-MPI'):_initializer(lib,True,2)
            # Groups larger than two need the protocol-2 native admission.
            if value == 2:
                self.assertIs(_initializer(lib,True,4),new)
            else:
                with self.assertRaisesRegex(InputError,'k-MPI'):_initializer(lib,True,4)

    def test_missing_symmetry_asset_rejected_before_native_lifetime(self):
        from salmonpy.fast_hse import FastHSEMaterialProvider
        bundle = self.root/'bundle';bundle.mkdir()
        restart = bundle/'data_for_restart';restart.mkdir()
        for name in ('info.bin','occupation.bin','wfn.bin'):
            (restart/name).write_bytes(b'synthetic')
        (bundle/'rt.inp').write_text("&calculation theory='tddft_response' /\n"
            "&system yn_symmetry='yyn' /\n&functional xc='hse06',exx_factor_mode='off' /\n"
            "&propagation propagator='hse_taylor4' /\n", encoding='utf-8')
        provider = FastHSEMaterialProvider(bundle,max_steps=3)
        backend = NativeFastHSEBackend(self.record,self.root,allow_symmetry=True)
        ctx = SimpleNamespace(solver_comm=FakeComm(),point_ids=(1,))
        with patch('salmonpy.fast_hse_mpi.c.CDLL',side_effect=AssertionError('no native load')):
            with self.assertRaisesRegex(InputError,'sym.dat'):
                backend.create_state(provider.prepare(ctx),1,.01,ctx)

    def test_malformed_symmetry_rejected_without_native_or_work_copy(self):
        from salmonpy.fast_hse import FastHSEMaterialProvider
        bundle = self.root/'bundle';bundle.mkdir()
        restart = bundle/'data_for_restart';restart.mkdir()
        for name in ('info.bin','occupation.bin','wfn.bin'):
            (restart/name).write_bytes(b'synthetic')
        (bundle/'rt.inp').write_text("&calculation theory='tddft_response' /\n"
            "&system yn_symmetry='yyn' /\n&functional xc='hse06',exx_factor_mode='off' /\n"
            "&propagation propagator='hse_taylor4' /\n", encoding='utf-8')
        (bundle/'sym.dat').write_text('NaN 0 0 0\n0 1 0 0\n0 0 1 0\n', encoding='utf-8')
        provider = FastHSEMaterialProvider(bundle,max_steps=3)
        backend = NativeFastHSEBackend(self.record,self.root,allow_symmetry=True)
        ctx = SimpleNamespace(solver_comm=FakeComm(),point_ids=(1,))
        before=set(self.root.iterdir())
        with patch('salmonpy.fast_hse_mpi.c.CDLL',side_effect=AssertionError('no native load')):
            with self.assertRaisesRegex(InputError,'sym.dat'):
                backend.create_state(provider.prepare(ctx),1,.01,ctx)
        self.assertEqual(set(self.root.iterdir()),before)

        # The generic scalar reader lowercases values; flags must instead
        # retain their spelling so unsupported native forms reject unchanged.
        inp=bundle/'rt.inp';inp.write_text(inp.read_text(encoding='utf-8').replace("'yyn'","'YYN'"), encoding='utf-8')
        with patch('salmonpy.fast_hse_mpi.c.CDLL',side_effect=AssertionError('no native load')):
            with self.assertRaisesRegex(InputError,'yn_symmetry'):
                FastHSEMaterialProvider(bundle,max_steps=3)
        self.assertEqual(set(self.root.iterdir()),before)

    def test_constructor_is_lazy_and_hash_bound(self):
        with patch('salmonpy.fast_hse_mpi.c.CDLL',side_effect=AssertionError('must not load')):
            backend=self.backend()
        self.assertEqual((backend.execution,backend.reduction),('collective','leader'))
        self.library.write_bytes(b'changed')
        with self.assertRaises(InputError):self.backend()

    def test_schema_origin_and_work_root_admission(self):
        for key,value in [('schema','salmonpy.fast-hse-worker/1'),('status','failed'),('origin_sha256','x')]:
            record={**self.data,key:value};self.record.write_text(json.dumps(record), encoding='utf-8')
            with self.assertRaises(InputError):self.backend()
        self.record.write_text(json.dumps(self.data), encoding='utf-8')
        with self.assertRaises(InputError):NativeFastHSEBackend(self.record,self.root/'missing')

    def test_k_only_group_and_one_lifetime_guard_before_loading(self):
        backend=self.backend();comm=FakeComm();comm.size=3
        ctx=SimpleNamespace(solver_comm=comm,point_ids=(1,))
        with patch('salmonpy.fast_hse_mpi.c.CDLL',side_effect=AssertionError('must not load')):
            # Automatic k-only groups have no fixed size; the state check comes next.
            with self.assertRaisesRegex(InputError,'prepared FastHSEMaterialProvider'):
                backend.create_state(object(),1,.01,ctx)
            explicit=NativeFastHSEBackend(self.record,self.root,decomposition=(2,1,1,1,1))
            with self.assertRaisesRegex(InputError,'group size'):
                explicit.create_state(object(),1,.01,ctx)
        comm.size=1
        with patch('salmonpy.fast_hse_mpi._used',True):
            with self.assertRaisesRegex(InputError,'one native lifetime'):
                backend.create_state(object(),1,.01,ctx)

    def test_endpoint_sign_clock_and_capacity(self):
        state,calls=self.state();before=Path.cwd()
        old=np.zeros(3);new=np.array([.1,.2,.3])
        np.testing.assert_array_equal(state.advance(old,new),[1,2,3])
        self.assertEqual(state.time,.01);self.assertEqual(state.energy,7)
        new[:]=9;np.testing.assert_array_equal(state.A,[.1,.2,.3])
        with self.assertRaises(InputError):state.advance(old,[.2,.2,.2])
        self.assertEqual(len(calls),1)
        state.step([0,0,0]);state.step([0,0,0])
        with self.assertRaises(InputError):state.step([0,0,0])
        self.assertEqual(len(calls),3);self.assertEqual(Path.cwd(),before)

    def test_checkpoint_info_restores_A_current_and_clock_without_steps(self):
        state,calls=self.state();path=self.root/'saved.bin';path.write_bytes(b'caller-verified')
        state.checkpoint(path,restore=True)
        self.assertEqual(state.steps,2);self.assertEqual(state.time,.02)
        np.testing.assert_array_equal(state.A,[.2,.3,.4]);np.testing.assert_array_equal(state.current,[4,5,6])
        self.assertEqual(calls,[])
        with self.assertRaises(InputError):state.checkpoint(path,restore=True)
        state.close();state.close()

    def test_native_failure_invalidates_and_cwd_is_restored(self):
        state,calls=self.state();state.lib.sp_fast_hse_step=lambda *a:1
        before=Path.cwd()
        with self.assertRaises(RuntimeFailure):state.step([.1,.2,.3])
        self.assertTrue(state.failed);self.assertEqual(Path.cwd(),before)
        with self.assertRaises(InputError):state.step([.1,.2,.3])
        state.close()

    def test_endpoint_disagreement_rejected_before_native_call(self):
        state,calls=self.state()
        def allgather(value):
            if isinstance(value,tuple):return [value,([9,0,0],[1,2,3],0)]
            return [value,value]
        state._native.context.solver_comm.allgather=allgather
        with self.assertRaisesRegex(InputError,'endpoints differ'):state.step([.1,.2,.3])
        self.assertEqual(calls,[])

    def test_complex_endpoints_rejected_without_mutation(self):
        state,calls=self.state()
        for old,new in ((np.zeros(3,dtype=complex),np.ones(3)),
                        (np.zeros(3),np.array([1j,0,0]))):
            with self.assertRaises(InputError):state.advance(old,new)
        self.assertEqual(calls,[])
        self.assertEqual(state.steps,0)
        np.testing.assert_array_equal(state.A,np.zeros(3))

    def test_checkpoint_validation_does_not_call_native(self):
        state,calls=self.state()
        def forbidden(*args):raise AssertionError('invalid checkpoint reached native')
        state.lib.sp_fast_hse_checkpoint=forbidden
        existing=self.root/'existing';existing.write_bytes(b'saved')
        for path,restore in ((existing,False),(self.root/'missing',True),
                             (self.root/'new',1),(self.root/'bad\nname',False)):
            with self.assertRaises(InputError):state.checkpoint(path,restore)
        self.assertFalse(state.failed)
        self.assertEqual(state.steps,0)

    def test_restore_invalid_metadata_invalidates_state(self):
        state,calls=self.state();path=self.root/'saved.bin';path.write_bytes(b'saved')
        def bad_info(step,A,current):
            c.cast(step,c.POINTER(c.c_int)).contents.value=4
            A[:]=0;current[:]=0;return 0
        state.lib.sp_fast_hse_info=bad_info
        with self.assertRaisesRegex(RuntimeFailure,'metadata invalid'):
            state.checkpoint(path,True)
        self.assertTrue(state.failed)
        self.assertEqual(calls,[])
        state.close()

    def test_checkpoint_native_failure_invalidates_state(self):
        state,calls=self.state()
        state.lib.sp_fast_hse_checkpoint=lambda *args:1
        with self.assertRaisesRegex(RuntimeFailure,'checkpoint failed'):
            state.checkpoint(self.root/'new',False)
        self.assertTrue(state.failed)
        state.close()

    def test_declared_deep_recovery_preserves_state_and_allows_retry(self):
        from salmonpy.errors import NumericalError
        for protocol in (0,1):
            state,_=self.state()
            code=[30]
            def reject(old,new,current,energy):
                current[:]=0
                c.cast(energy,c.POINTER(c.c_double)).contents.value=0
                return code[0]
            state.lib.sp_fast_hse_step=reject
            state.lib.sp_fast_hse_recovery_protocol=lambda:protocol
            with self.subTest(protocol=protocol),self.assertRaises(NumericalError if protocol else RuntimeFailure) as caught:
                state.step([.1,0,0])
            from salmonpy.errors import failure_info
            info = failure_info(caught.exception)
            self.assertEqual(info['recovery'], 'retry_step' if protocol else 'stop')
            self.assertIs(info['state_preserved'], True if protocol else None)
            self.assertFalse(info['retry_authorized'])
            np.testing.assert_array_equal(state.A,np.zeros(3))
            self.assertEqual(state.steps,0)
            self.assertEqual(state.failed,not bool(protocol))
            if protocol:
                code[0]=0
                state.step([.1,0,0])
                self.assertEqual(state.steps,1)
