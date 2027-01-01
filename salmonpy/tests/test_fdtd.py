from _subprocess import check_source_python_output
import hashlib
from pathlib import Path
import tempfile
import unittest
import re
import numpy as np
from unittest.mock import patch
from salmonpy.fdtd import FDTD, Boundaries, Dielectric, Impulse, SalmonExecutable, PlaneWave
from salmonpy.geometry import Grid, Geometry, Shape
from salmonpy import LorentzDrude
from salmonpy.fields import AcosPulse

class FDTDTests(unittest.TestCase):
    def test_tfsf_sheet_and_material_boundaries(self):
        from salmonpy.fdtd import TFSF, FDTDMPI
        from salmonpy.errors import InputError
        grid=Grid((40,40,40),(2.,2.,2.))
        pulse=AcosPulse(.001,16.,1.2,polarization=(1.,0.,0.))
        source=TFSF(pulse,2,-1,12)
        def model(src,materials=(),bc=Boundaries()):
            return FDTD(Geometry(grid,()),materials,.004,448,source=src,boundaries=bc)
        text=FDTDMPI((4,2,2)).input_text(model(source))
        self.assertIn("wave_input = 'tfsf'",text)
        self.assertIn('ek_dir1 = 0, 0, -1',text)
        self.assertIn('tfsf_margin = 12',text)
        self.assertNotIn('source_loc1',text)
        sheet=model(PlaneWave(pulse,2,-19.)).input_text()
        self.assertIn("wave_input = 'source'",sheet)
        self.assertNotIn('tfsf',sheet)
        sides=Boundaries(('periodic',)*4+('pml',)*2)
        for material in (Dielectric(2.25), LorentzDrude(plasma_frequency=20.,strength=[1.],resonance=[25.],damping=[8.])):
            film=Geometry(grid,(Shape('box',(80.,80.,8.)),))
            self.assertIn("wave_input = 'tfsf'",FDTD(film,(material,),.004,448,source=source,boundaries=sides).input_text())
            with self.assertRaisesRegex(InputError,'two clear cells'):
                FDTD(film,(material,),.004,448,source=source)
        with self.assertRaises(InputError):model(source,bc=Boundaries(('pml',)*4+('periodic',)*2))
        with self.assertRaises(InputError):model(TFSF(pulse,2,margin=20))
        with self.assertRaises(InputError):TFSF(pulse,2,margin=9)
        with self.assertRaises(InputError):TFSF(pulse,2,direction=0)
        with self.assertRaises(InputError):TFSF(pulse,0)

    @staticmethod
    def _halo_state(shift):
        from types import SimpleNamespace
        from salmonpy.fdtd import MPIFDTDState

        def sendrecv(sendbuf, *, dest, sendtag, recvbuf, source, recvtag):
            # One periodic ring member: the neighbour holds the same field.
            recvbuf[...] = sendbuf

        state = object.__new__(MPIFDTDState)
        state._comm = SimpleNamespace(Shift=lambda *args: shift, Sendrecv=sendrecv)
        state.rank = 0
        state.communication = {
            'halo_calls': 0,
            'halo_bytes_sent': 0,
            'scalar_reductions': 0,
        }
        state._exchange_workspace = None
        return state

    @staticmethod
    def _periodic_halo(a):
        a = a.copy()
        for axis in (2, 1, 0):
            lo = [slice(None)] * 4
            hi = lo.copy()
            lo[axis] = 0
            hi[axis] = -1
            a[tuple(lo)] = np.take(a, -2, axis=axis)
            a[tuple(hi)] = np.take(a, 1, axis=axis)
        return a

    def test_local_periodic_halo_preserves_corners_without_workspace(self):
        data = np.arange(8 * 8 * 8 * 6, dtype=float).reshape(8, 8, 8, 6)
        state = self._halo_state((0, 0))
        for _ in range(2):
            reference = self._periodic_halo(data)
            with patch('salmonpy.fdtd.np.stack', side_effect=AssertionError('temporary stack forbidden')):
                self.assertEqual(state._exchange(8, 8, 8, 6, 0, data.ctypes.data), 0)
            np.testing.assert_array_equal(data, reference)
        # The single-rank periodic path copies faces directly.
        self.assertIsNone(state._exchange_workspace)
        self.assertEqual(state.communication['halo_bytes_sent'], 0)
        self.assertEqual(state.communication['halo_calls'], 2)

    def test_halo_pack_reuses_workspace_and_preserves_periodic_corners(self):
        data = np.arange(8 * 8 * 8 * 6, dtype=float).reshape(8, 8, 8, 6)
        state = self._halo_state((1, 1))
        reference = self._periodic_halo(data)
        self.assertEqual(state._exchange(8, 8, 8, 6, 0, data.ctypes.data), 0)
        np.testing.assert_array_equal(data, reference)
        workspace = state._exchange_workspace
        self.assertIsNotNone(workspace)
        self.assertGreater(state.communication['halo_bytes_sent'], 0)
        reference = self._periodic_halo(data)
        with patch('salmonpy.fdtd.np.stack', side_effect=AssertionError('temporary stack forbidden')):
            self.assertEqual(state._exchange(8, 8, 8, 6, 0, data.ctypes.data), 0)
        self.assertIs(state._exchange_workspace, workspace)
        np.testing.assert_array_equal(data, reference)

    def test_worker_thread_budget_does_not_change_host_environment(self):
        import os
        from salmonpy.fdtd import _worker_environment
        names=('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS')
        base={name:'16' for name in names}
        base.update(OMP_NUM_THREADS='16',SITE_SETTING='keep')
        before=dict(os.environ)
        host = dict(physical_cores=4, quota_cores=None, affinity_cores=None)
        with patch('salmonpy.local_mpi.machine', return_value=host), patch.dict(os.environ, SALMONPY_CPU_BUDGET='4'):
            result = _worker_environment(4, base)
        self.assertEqual(result['OMP_NUM_THREADS'],'4')
        self.assertTrue(all(result[name]=='1' for name in names))
        self.assertEqual(result['SITE_SETTING'],'keep')
        self.assertEqual(base['OMP_NUM_THREADS'],'16')
        self.assertEqual(dict(os.environ),before)
        import json,subprocess,sys
        child=json.loads(check_source_python_output([sys.executable,'-I','-c',
            'import os,json;print(json.dumps(dict(os.environ)))'],env=result,text=True))
        self.assertEqual(child['OMP_NUM_THREADS'],'4')
        self.assertTrue(all(child[name]=='1' for name in names))
        self.assertEqual(dict(os.environ),before)

    def test_mpi_current_admission_includes_ranks_without_current(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.fdtd import MPIFDTDState
        state=object.__new__(MPIFDTDState)
        state._comm=object()
        local=Mock()
        local.calculation=SimpleNamespace(geometry=SimpleNamespace(grid=SimpleNamespace(counts=(2,2,2))))
        state._local=local
        state._agree=Mock()
        state._record=Mock()
        for current in (None,np.zeros((3,2,2,2)),np.full((3,2,2,2),np.nan)):
            with self.subTest(current='none' if current is None else 'array'):
                state._agree.reset_mock();local.step.reset_mock()
                state.step(current=current)
                state._agree.assert_called_once()
                error=state._agree.call_args.args[1]
                if current is not None and np.isnan(current).any():self.assertIsInstance(error,str)
                else:self.assertIsNone(error)
        state._agree.side_effect=ValueError('peer rejected current')
        local.step.reset_mock()
        with self.assertRaisesRegex(ValueError,'peer rejected'):state.step()
        local.step.assert_not_called()

    def test_raw_plane_and_yee_geometry_native_contract(self):
        import ctypes as c
        from salmonpy._material_handles import default_kernel_api
        lib = default_kernel_api().library
        origins_fn = lib.sp_yee_component_origins
        origins_fn.argtypes = [c.c_void_p] * 3
        origins_fn.restype = c.c_int
        spacing = np.array([.7, 1.1, 1.3])
        origins = np.arange(9, dtype=float).reshape(3, 3) * .2
        actual = np.empty((2, 3, 3))
        self.assertEqual(origins_fn(origins.ctypes.data, spacing.ctypes.data, actual.ctypes.data), 0)
        np.testing.assert_array_equal(actual[0], origins)
        np.testing.assert_array_equal(actual[1], origins + .5*spacing - np.diag(spacing))
        fn = lib.sp_collocate_yee_plane_raw
        fn.argtypes = [c.c_int] * 4 + [c.c_void_p] * 3
        fn.restype = c.c_int
        raw = np.ones((2, 2, 4, 5, 6))
        E = np.empty((2, 4, 5, 3)); H = np.empty_like(E)
        for axis in (1, 2, 3):
            self.assertEqual(fn(2, 4, 5, axis, raw.ctypes.data, E.ctypes.data, H.ctypes.data), 0)
            np.testing.assert_array_equal(E, 1.)
            np.testing.assert_array_equal(H, 1.)
        from types import SimpleNamespace
        from salmonpy.fdtd import _plane_data
        from salmonpy.coupled import NativeEHField
        owner = object.__new__(NativeEHField)
        owner.electric_edge_geometry = lambda: dict(counts=(4,5,6), origin=origins.copy(), spacing=spacing.copy())
        geometry = owner.component_field_geometry()
        self.assertEqual(geometry['counts'], (4,5,6))
        np.testing.assert_array_equal(geometry['origin'], actual)
        # Passing an existing contiguous observation buffer must not repack E/H.
        grid = Grid((4,5,6), (1.,2.,3.))
        calculation = SimpleNamespace(geometry=SimpleNamespace(grid=grid), dt=.001,
            observation_stride=1, steps=3, input_text=lambda: '{}')
        monitor = SimpleNamespace(axis=1, position=0.)
        buffer = np.ones((2,2,4,6,6))
        calls = []
        def native(name, signature):
            self.assertEqual(name, 'sp_collocate_yee_plane_raw')
            def execute(*args):
                calls.append(args[4])
                return fn(*args)
            return execute
        with patch('salmonpy._material_handles.kernel_function', side_effect=native):
            plane = _plane_data(calculation, monitor, buffer, [0,1], {})
        self.assertEqual(calls, [buffer.ctypes.data])
        np.testing.assert_array_equal(plane.E, 1.)
        np.testing.assert_array_equal(plane.H, 1.)
        np.testing.assert_array_equal(plane.time, [0., .001])
        for bad in (float('nan'), float('inf'), -float('inf')):
            for q in range(2):
                for component in range(6):
                    data = raw.copy(); data[q,1,2,3,component] = bad
                    self.assertNotEqual(fn(2,4,5,1,data.ctypes.data,E.ctypes.data,H.ctypes.data),0)
            for component in range(3):
                delta = spacing.copy(); delta[component] = bad
                self.assertNotEqual(origins_fn(origins.ctypes.data,delta.ctypes.data,actual.ctypes.data),0)
                for axis in range(3):
                    data = origins.copy(); data[component,axis] = bad
                    self.assertNotEqual(origins_fn(data.ctypes.data,spacing.ctypes.data,actual.ctypes.data),0)

    def test_component_queries_preserve_values_and_collective_failures(self):
        from types import SimpleNamespace
        from salmonpy.coupled import NativeEHField
        from salmonpy.errors import InputError
        for method, symbol, shape in (("electric_edges", "sp_eh_edges_read", (2, 3)),
                                      ("component_fields", "sp_eh_fields_read", (2, 2, 3))):
            with self.subTest(method=method):
                events = []
                comm = SimpleNamespace(allgather=lambda value: [value],
                    Allreduce=lambda local, result: (events.append("reduce"), np.copyto(result, local)))
                field = object.__new__(NativeEHField)
                field.context = SimpleNamespace(solver_comm=comm)
                field.calculation = SimpleNamespace(geometry=SimpleNamespace(grid=SimpleNamespace(counts=(4, 4, 4))))
                field.closed = field.failed = False
                expected = np.arange(np.prod(shape), dtype=float).reshape(shape)
                def read(count, points, output):
                    events.append("read")
                    output[:] = expected
                    return 0
                field.lib = SimpleNamespace(**{symbol: read})
                field._call = lambda fn, *args: fn(*args)
                query = getattr(field, method)
                points = np.array([[0, 1, 2], [3, 2, 1]])
                with patch("salmonpy.api._bind_field_operations"):
                    actual = query(points)
                    np.testing.assert_array_equal(actual, expected)
                    actual[:] = -1
                    np.testing.assert_array_equal(query(points), expected)
                    before = events.copy()
                    with self.assertRaises(InputError): query([[4, 0, 0]])
                    self.assertEqual(events, before)
                    # A remote query mismatch must fail before reading or reducing.
                    comm.allgather = lambda value: [value, (None, [[1, 1, 1]])]
                    with self.assertRaises(InputError): query(points)
                    self.assertEqual(events, before)
                    comm.allgather = lambda value: [value]
                    expected.flat[0] = np.nan
                    with self.assertRaises(InputError): query(points)
                    self.assertEqual(events[-1], "read")

    def test_coordinate_sampling_yee_positions_and_integer_step(self):
        import ctypes as c
        from salmonpy.convergence import _kernel
        axes=[np.array([-4.,-2.,-1.,2.,5.]),np.array([-3.,-1.,2.,4.]),np.array([-2.,0.,3.])]
        counts=tuple(len(v)-1 for v in axes)
        f=np.zeros((12,*(n+2 for n in counts[::-1])));old=np.zeros((3,*f.shape[1:]))
        slope=np.array([[.3,-.2,.7],[-.6,.4,.2],[.1,.8,-.5]])
        offset=np.array([1.,-2.,3.]);velocity=np.array([.1,-.3,.2])
        for part in (0,1):
            for d in range(3):
                positions=[]
                for a,axis in enumerate(axes):
                    widths=np.diff(axis);h=np.r_[widths[-1],widths,widths[0]]
                    coord=np.r_[axis[0]-widths[-1],axis]
                    if (part==0 and a==d) or (part==1 and a!=d):coord=coord+.5*h
                    positions.append(coord)
                z,y,x=np.meshgrid(positions[2],positions[1],positions[0],indexing='ij')
                value=offset[d]+slope[d,0]*x+slope[d,1]*y+slope[d,2]*z
                q=2*d+6*part
                if part:value=value+.5*velocity[d];old[d]=value-velocity[d]
                f[q]=.3*value;f[q+1]=.7*value
        points=np.array([[-3.1,-1.3,.7],[0.,0.,0.],[4.9,3.9,2.9],[-4.,-3.,-2.],[5.,4.,3.]])
        electric=np.empty_like(points);magnetic=np.empty_like(points)
        fn=_kernel().sp_grid_sample_values
        fn.argtypes=[c.c_int]*3+[c.c_void_p]*5+[c.c_int]+[c.c_void_p]*3;fn.restype=c.c_int
        def evaluate(p):return fn(*counts,*(v.ctypes.data for v in axes),f.ctypes.data,old.ctypes.data,len(p),p.ctypes.data,electric.ctypes.data,magnetic.ctypes.data)
        self.assertEqual(evaluate(points),0)
        expected=points@slope.T+offset
        np.testing.assert_allclose(electric,expected,rtol=2e-15,atol=2e-15)
        np.testing.assert_allclose(magnetic,expected,rtol=2e-15,atol=2e-15)
        before=f.tobytes(),old.tobytes()
        for bad in (float('nan'),float('inf'),6.):
            invalid=points.copy();invalid[0,0]=bad
            self.assertEqual(evaluate(invalid),1)
            self.assertEqual((f.tobytes(),old.tobytes()),before)

    def test_coordinate_fast_current_keeps_profile_and_matches_transaction(self):
        import ctypes as c
        from salmonpy.fdtd import CurrentSource
        faces=[-16.,-8.,-4.,0.,4.,8.,16.]
        grid=Grid.from_local_plan(dict(schema='salmonpy.local-grid-plan/1',coordinates=[faces]*3))
        drive=np.array([.3,-.7,0.,.25])
        profile=np.zeros((3,6,6,6))
        profile[0,2,2,2]=2.
        model=FDTD(Geometry(grid),(),.005,len(drive),source=CurrentSource(profile,drive),
                   boundaries=Boundaries(('periodic',)*6))
        with model.new_state() as fast,model.new_state() as ref:
            fn=fast._lib.sp_grid_session_step_current_fast
            fn.argtypes=[c.c_void_p,c.c_double,c.c_int64]+[c.c_void_p]*5
            fn.restype=c.c_int
            current=np.zeros_like(profile)
            def step(sample):
                return fn(fast._handle,sample,current.size,current.ctypes.data,
                          *(v.ctypes.data for v in fast._buffers))
            for bad in (np.inf,np.nan):
                current[2,-1,-1,-1]=bad
                self.assertEqual(step(.5),1)
            current.fill(0.)
            self.assertEqual(step(np.finfo(float).max),1)
            for i,sample in enumerate(drive):
                current.fill(0.)
                current[i%3,2,2,i]=1.e-6
                self.assertEqual(step(sample),0)
                ref.step(current=current)
                for x,y in zip(fast._buffers,ref._buffers):
                    self.assertEqual(x.tobytes(),y.tobytes())

    def test_local_dipole_current_conservation_and_restart(self):
        from salmonpy.fdtd import CurrentSource,FDTDState
        faces=np.array([-16.,-8.,-4.,0.,4.,8.,16.])
        grid=Grid.from_local_plan(dict(schema='salmonpy.local-grid-plan/1',coordinates=[faces.tolist()]*3))
        profile=np.zeros((3,6,6,6));profile[0,2,2,2]=1e-5
        model=FDTD(Geometry(grid),(),.005,8,source=CurrentSource(profile,np.ones(8)),
                   boundaries=Boundaries(('periodic',)*6))
        position=np.array([1.3,-.7,.9]);old=np.zeros(3);new=np.array([1e-5,-2e-5,3e-5]);duration=.04
        h=np.diff(faces);dual=.5*(h+np.roll(h,1));volumes=[];locations=[]
        for d in range(3):
            axes=[.5*(faces[1:]+faces[:-1]) if a==d else faces[:-1] for a in range(3)]
            xyz=np.meshgrid(*axes,indexing='ij');locations.append([v.transpose(2,1,0) for v in xyz])
            sizes=[h if a==d else dual for a in range(3)]
            volume=sizes[0][:,None,None]*sizes[1][None,:,None]*sizes[2][None,None,:]
            volumes.append(volume.transpose(2,1,0))
        with model.new_state() as a,model.new_state() as b:
            self.assertTrue(callable(getattr(a,'dipole_current',None)),'nonuniform dipole current is missing')
            current=a.dipole_current(position,old,new,dt=duration)
            self.assertFalse(current.flags.writeable)
            import ctypes as c
            predictor=a._lib.sp_grid_predict_fields
            predictor.argtypes=[c.c_int,c.c_int,c.c_void_p,c.c_void_p];predictor.restype=c.c_int
            data=np.array([np.full((7,3),float(t*t)) for t in range(3)]);predicted=np.empty((7,3))
            self.assertEqual(predictor(7,3,data.ctypes.data,predicted.ctypes.data),0)
            np.testing.assert_array_equal(predicted,9.)
            for bad in (float('nan'),float('inf')):
                invalid=data.copy();invalid[-1,-1,-1]=bad
                self.assertEqual(predictor(7,3,invalid.ctypes.data,predicted.ctypes.data),1)
            for d in range(3):
                integral=np.sum(current[d]*volumes[d])
                self.assertAlmostEqual(integral,(new[d]-old[d])/duration,places=15)
                for axis in range(3):
                    self.assertAlmostEqual(np.sum(current[d]*volumes[d]*locations[d][axis]),integral*position[axis],places=15)
            # A zero external source leaves the normal propagation unchanged.
            a.step(current=np.zeros_like(current));b.step()
            np.testing.assert_array_equal(a.fields_split,b.fields_split)
            before=a.fields_split.copy();number=a.step_number
            for bad in (float('nan'),float('inf')):
                invalid=current.copy();invalid[0,2,2,2]=bad
                with self.assertRaises(ValueError):a.step(current=invalid)
                np.testing.assert_array_equal(a.fields_split,before);self.assertEqual(a.step_number,number)
            a.step(current=current)
            with tempfile.TemporaryDirectory() as folder:
                saved=Path(folder)/'state';a.save_checkpoint(saved)
                with FDTDState.from_checkpoint(saved) as resumed:
                    for scale in (-.4,.7,0.):
                        a.step(current=current*scale);resumed.step(current=current*scale)
                    np.testing.assert_array_equal(a.fields_split,resumed.fields_split)
                    np.testing.assert_allclose(a.source_history[-1,3:],0.,atol=1e-12)

    def test_coordinate_identity_covers_arrays_without_full_json(self):
        from dataclasses import replace
        from salmonpy.examples.fdtd_local_materials import calculation
        from salmonpy.fdtd import CurrentSource
        model=calculation()
        with patch.object(FDTD,'input_text',side_effect=AssertionError('full JSON forbidden')):
            original=model._coordinate_fingerprint()
            self.assertEqual(original,model._coordinate_fingerprint())
            for field in ('material_ids','profile','samples','dt'):
                changes={'geometry':Geometry(model.geometry.grid)}
                if field=='material_ids':
                    ids=model.material_ids.copy();ids[0,0,0,0]=1;changes['material_ids']=ids
                elif field=='dt':changes['dt']=model.dt/2
                else:
                    profile=model.source.profile.copy();samples=model.source.samples.copy()
                    if field=='profile':profile[0,0,0,0]+=1e-6
                    else:samples[-1]+=1e-6
                    changes['source']=CurrentSource(profile,samples)
                with self.subTest(field=field):
                    self.assertNotEqual(original,replace(model,**changes)._coordinate_fingerprint())

    def test_local_grid_preparation_and_fixed_endpoint_spacing(self):
        from salmonpy import geometry
        self.assertTrue(callable(getattr(geometry,'plan_local_grid',None)), 'local grid preparation is missing')
        bounds=np.array([[-512.,-512.,-512.],[512.,512.,512.]])
        fine=np.array([[-208.,-80.,-80.],[80.,80.,80.]])
        result=geometry.plan_local_grid(bounds,fine,fine_spacing=(4.,4.,4.),coarse_spacing=(32.,32.,32.),max_growth=1.1)
        self.assertFalse(result['uniform_solver_namelist_ready'])
        self.assertEqual(result['length_unit'],'bohr')
        self.assertGreater(result['vacuum_cfl_dt_au'],0.)
        for axis in range(3):
            x=np.array(result['coordinates'][axis]);w=np.array(result['cell_widths'][axis])
            self.assertEqual(x[0],bounds[0,axis]);self.assertEqual(x[-1],bounds[1,axis])
            np.testing.assert_allclose(np.diff(x),w,rtol=0,atol=0)
            self.assertTrue(np.all(w>0));self.assertLessEqual(w.max(),32.*(1+1e-12))
            self.assertLessEqual(np.maximum(w[1:]/w[:-1],w[:-1]/w[1:]).max(),1.1+1e-11)
            selected=(x[:-1]<fine[1,axis])&(x[1:]>fine[0,axis])
            self.assertTrue(np.all(w[selected]<=4.*(1+1e-12)))
        expected=1/(137.035999084*np.sqrt(sum(v**-2 for v in result['minimum_spacing'])))
        self.assertAlmostEqual(result['vacuum_cfl_dt_au'],expected,places=15)
        bounds[:]=0;fine[:]=0
        self.assertEqual(result['bounds'][0][0],-512.)
        uniform=geometry.plan_local_grid([[0,0,0],[10,10,10]],[[2,2,2],[8,8,8]],fine_spacing=(2,2,2),coarse_spacing=(8,8,8),max_growth=1.)
        np.testing.assert_array_equal(uniform['coordinates'][0],np.linspace(0,10,6))
        short=geometry.plan_local_grid([[0,0,0],[10,10,10]],[[.01,.01,.01],[9.99,9.99,9.99]],fine_spacing=(2,2,2),coarse_spacing=(8,8,8))
        self.assertGreater(min(short['cell_widths'][0]),1.)
        almost_uniform=geometry.plan_local_grid([[-512]*3,[512]*3],[[-208,-80,-80],[80,80,80]],fine_spacing=(4,4,4),coarse_spacing=(32,32,32),max_growth=1.00000001)
        self.assertLessEqual(max(almost_uniform['maximum_growth']),1.00000001+2e-12)
        from salmonpy.fdtd import CurrentSource,PlaneWave
        from salmonpy.fields import AcosPulse
        grid=geometry.Grid.from_local_plan(result)
        pulse=AcosPulse(1.e-4,.1,60.,polarization=(1.,0.,0.))
        sheet=CurrentSource.from_plane_wave(grid,PlaneWave(pulse,2,-192.),dt=.02,steps=6000)
        z=np.asarray(grid.cell_faces[2]);dual=.5*(z[2:]-z[:-2])
        values=sheet.profile[0,1:,0,0]
        self.assertAlmostEqual(float(np.sum(values*dual)),1.,places=13)
        self.assertAlmostEqual(float(np.sum(values*dual*z[1:-1])),-192.,places=11)
        np.testing.assert_array_equal(sheet.profile[1:],0.)
        t=(np.arange(6000)+.5)*.02
        difference=(pulse.sample(t+1.e-4).values[:,0]-pulse.sample(t-1.e-4).values[:,0])/(2.e-4)
        np.testing.assert_allclose(sheet.samples,137.035999084/(2*np.pi)*difference,rtol=1.e-5,atol=2.e-12)
        with self.assertRaises(ValueError):
            CurrentSource.from_plane_wave(grid,PlaneWave(pulse,0,0.),dt=.02,steps=10)
        # Direct ABI checks cover scalar IEEE rejection, independently of Python validation.
        import ctypes as c
        from salmonpy._material_handles import default_kernel_api
        axis=default_kernel_api().function('sp_local_grid_axis',
            [c.c_double]*7+[c.c_int,c.c_void_p,c.c_void_p,c.c_void_p])
        for index in range(7):
            for bad in (float('nan'),float('inf')):
                values=[0.,10.,2.,8.,2.,8.,1.1];values[index]=bad
                count=c.c_int();buffer=np.full((1,3),17.);info=np.empty(5)
                self.assertEqual(axis(*values,0,c.byref(count),buffer.ctypes.data,info.ctypes.data),1)
                np.testing.assert_array_equal(buffer,[[17.,17.,17.]])
        # Plotting is optional; its absence must not turn a prepared grid into a failure.
        import builtins,contextlib,io,json
        from salmonpy.examples.local_fdtd_grid import main
        original_import=builtins.__import__
        def without_plot(name,*args,**kwargs):
            if name.startswith('matplotlib'):raise ModuleNotFoundError('matplotlib unavailable')
            return original_import(name,*args,**kwargs)
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            output=Path(folder)/'plan'
            # Python3.10 inspects loaded modules while entering assertWarns.
            # Intercept imports only after that setup, around the operation.
            with self.assertWarnsRegex(UserWarning,'Grid plan saved'):
                with patch('builtins.__import__',side_effect=without_plot):
                    main([str(output),'--plot'])
            report=json.loads((output/'report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['status'],'prepared')
            self.assertEqual(report['preview_status'],'unavailable')
            self.assertFalse(report['calculation_started'])
            self.assertTrue((output/'grid.json').is_file())
        for growth in (0.9,float('nan')):
            with self.assertRaises(ValueError):geometry.plan_local_grid([[0,0,0],[10,10,10]],[[2,2,2],[8,8,8]],fine_spacing=(2,2,2),coarse_spacing=(8,8,8),max_growth=growth)

    def test_local_grid_keeps_reference_fine_coordinates(self):
        from salmonpy.geometry import plan_local_grid
        import copy
        bounds=[[-512.]*3,[512.]*3];fine=[[-208.,-80.,-80.],[80.,80.,80.]]
        reference=plan_local_grid(bounds,fine,fine_spacing=(3.,)*3,coarse_spacing=(32.,)*3,max_growth=1.15)
        before=copy.deepcopy(reference)
        for coarse in ((48.,48.,48.),(64.,48.,32.)):
            result=plan_local_grid(bounds,fine,fine_spacing=(3.,)*3,coarse_spacing=coarse,
                                   max_growth=1.15,reference_grid=reference)
            self.assertEqual(result['fine_plateau_bounds'],reference['fine_plateau_bounds'])
            for axis in range(3):
                original=np.array(reference['coordinates'][axis]);actual=np.array(result['coordinates'][axis])
                first=max(0,np.searchsorted(original,fine[0][axis],side='right')-2)
                last=min(len(original)-1,np.searchsorted(original,fine[1][axis],side='left')+1)
                start=np.searchsorted(actual,original[first])
                np.testing.assert_array_equal(actual[start:start+last-first+1],original[first:last+1])
                self.assertEqual(actual[0],bounds[0][axis]);self.assertEqual(actual[-1],bounds[1][axis])
                widths=np.diff(actual)
                np.testing.assert_array_equal(widths,result['cell_widths'][axis])
                self.assertLessEqual(widths.max(),coarse[axis]*(1+1e-12))
                self.assertLessEqual(np.maximum(widths[1:]/widths[:-1],widths[:-1]/widths[1:]).max(),1.15+1e-11)
                self.assertGreater(widths.min(),2.)
                if coarse[axis]==32.:
                    np.testing.assert_array_equal(actual,original)
        self.assertEqual(reference,before)
        import importlib.util,contextlib,io
        spec=importlib.util.spec_from_file_location('tip_study_tool',Path(__file__).parents[2]/'tools/scan_tip_near_field.py')
        tool=importlib.util.module_from_spec(spec);spec.loader.exec_module(tool)
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'anisotropic.json'
            args=['scan_tip_near_field.py','prepare-local',str(target),'--fine-spacing','3','4','5',
                  '--coarse','64','48','32','--pml-thickness','256']
            with patch('sys.argv',args):tool.main()
            import json
            prepared=json.loads(target.read_text(encoding='utf-8'))
            self.assertEqual(prepared['cases'][0]['spacing_bohr'],[3.,4.,5.])
            self.assertEqual(prepared['coarse_spacing_bohr'],[64.,48.,32.])
            self.assertEqual(prepared['pml_thickness_bohr'],256.)
            source=Path(folder)/'reference.json'
            source.write_text(json.dumps(dict(prepared,cases=[dict(prepared['cases'][0],local_grid=reference)])), encoding='utf-8')
            target2=Path(folder)/'fixed.json'
            args=['scan_tip_near_field.py','prepare-local',str(target2),'--reference-plan',str(source),
                  '--coarse','64','48','32']
            with patch('sys.argv',args):tool.main()
            fixed=json.loads(target2.read_text(encoding='utf-8'))
            self.assertTrue(fixed['cases'][0]['local_grid']['fine_coordinates_fixed'])
            self.assertEqual(fixed['cases'][0]['spacing_bohr'],[3.,3.,3.])
        for bad in (float('nan'),float('inf')):
            broken=copy.deepcopy(reference);broken['coordinates'][0][2]=bad
            with self.assertRaises(ValueError):
                plan_local_grid(bounds,fine,fine_spacing=(3.,)*3,coarse_spacing=(48.,)*3,
                                max_growth=1.15,reference_grid=broken)
        with self.assertRaises(ValueError):
            plan_local_grid([[-1024.]*3,[1024.]*3],fine,fine_spacing=(3.,)*3,
                            coarse_spacing=(48.,)*3,max_growth=1.15,reference_grid=reference)

    def test_chi2_axis_current_feeds_coordinate_fdtd(self):
        from salmonpy.fdtd import CurrentSource, chi2_axis_current
        from salmonpy.errors import InputError

        old_e = np.array([[[1., 1., 1.]]])
        new_e = np.array([[[2., 2., 2.]]])
        d = np.array([[[25.2, 0., -25.2]]])
        current = chi2_axis_current(old_e, new_e, d_pm_per_v=d, dt=0.1, axis=2)
        factor = 0.514220675112 / (2 * np.pi)
        np.testing.assert_allclose(current[2, 0, 0], [factor * 756., 0., -factor * 756.])
        np.testing.assert_array_equal(current[:2], 0.)
        for invalid in (np.nan, np.inf):
            with self.assertRaises(InputError):
                chi2_axis_current(old_e, old_e * invalid, d_pm_per_v=d, dt=0.1, axis=2)
        with self.assertRaisesRegex(InputError, 'nonfinite'):
            chi2_axis_current(old_e, old_e * 1e200, d_pm_per_v=d, dt=0.1, axis=2)

        phase = 2 * np.pi * np.arange(65) / 64
        wave = np.cos(phase)[None, None, :]
        harmonics = chi2_axis_current(wave[:, :, :-1], wave[:, :, 1:],
                                      d_pm_per_v=25.2, dt=0.1, axis=2)[2, 0, 0]
        amplitudes = np.abs(np.fft.rfft(harmonics))
        self.assertEqual(int(np.argmax(amplitudes)), 2)
        self.assertLess(amplitudes[1], 1e-13 * amplitudes[2])

        grid = Grid.from_local_plan({
            'schema': 'salmonpy.local-grid-plan/1',
            'coordinates': [[-64., 0., 64.]] * 3,
        })
        profile = np.zeros((3, 2, 2, 2))
        profile[2] = 1.
        conditions = {
            'geometry': Geometry(grid),
            'materials': (),
            'dt': .01,
            'steps': 2,
            'boundaries': Boundaries(('periodic',) * 6),
        }
        generated = FDTD(source=CurrentSource(profile, [0., 0.]), **conditions)
        pump = FDTD(source=CurrentSource(profile, [1., 0.]), **conditions)
        with pump.new_state() as pump_state, generated.new_state() as signal_state:
            previous = pump_state.electric_component(2)
            pump_state.step()
            field = pump_state.electric_component(2)
            split = pump_state.fields_split
            np.testing.assert_array_equal(field, split[4] + split[5])
            signal_state.step(current=chi2_axis_current(
                previous, field, d_pm_per_v=25.2, dt=.01, axis=2,
            ))
            np.testing.assert_array_equal(signal_state.electric_component(0), 0.)
            np.testing.assert_array_equal(signal_state.electric_component(1), 0.)
            self.assertGreater(np.max(abs(signal_state.electric_component(2))), 0.)

    def test_owned_steps_input_and_reference(self):
        from salmonpy.fdtd import CurrentSource
        from salmonpy.ld import TensorLorentzDrude
        from salmonpy.convergence import run_ld_grid_check
        plan={'schema':'salmonpy.local-grid-plan/1','coordinates':[[-512,-384,-256,-192,-128,-64,0,64,128,192,256,384,512],[-128,0,128],[-128,0,128]]}
        g=Grid.from_local_plan(plan);shape=(3,2,2,12);ids=np.zeros(shape,dtype=np.int64);ids[:,:,:,5:7]=1
        model=TensorLorentzDrude(plasma_frequency=.4,strength=[[[.8,.1,0],[.1,.9,0],[0,0,.7]]],resonance=[.6],damping=[.1],epsilon_infinity=[[1.4,.1,0],[.1,1.5,0],[0,0,1.3]])
        profile=np.zeros(shape);profile[1,:,:,3]=1.;samples=[.001,-.002,.001,0.,0.]
        calc=FDTD(Geometry(g),materials=(model,),dt=.01,steps=5,boundaries=Boundaries(('pml','pml','periodic','periodic','periodic','periodic')),source=CurrentSource(profile,samples),material_ids=ids,pml_thickness=((128,128),(0,0),(0,0)))
        ref=run_ld_grid_check(plan,materials=(model,),material_ids=ids,dt=.01,steps=5,mode_numbers=(0,0,0),source_profile=profile,source_samples=samples,initial_amplitude=0.,pml_thickness=calc.pml_thickness,retain_fields=True)
        with tempfile.TemporaryDirectory() as folder:
            with patch('salmonpy.fdtd.FDTDState',side_effect=AssertionError('preparation must not initialize')):
                inp=calc.prepare(Path(folder)/'prepared')
                self.assertFalse(inp['calculation_started'])
                loaded=FDTD.from_input(Path(folder)/'prepared'/'fdtd.json')
            import copy, json
            input_path = Path(folder) / 'prepared/fdtd.json'
            original_packet = input_path.read_bytes()
            for mutation in ('schema', 'inner-schema', 'array-inventory', 'identity', 'presence'):
                invalid = copy.deepcopy(json.loads(original_packet))
                if mutation == 'schema':
                    invalid['schema'] = 'salmonpy.fdtd-coordinate-input/999'
                elif mutation == 'inner-schema':
                    invalid['parameters']['schema'] = 'salmonpy.fdtd-coordinates/999'
                elif mutation == 'array-inventory':
                    invalid['arrays'].pop(next(iter(invalid['arrays'])))
                elif mutation == 'identity':
                    invalid['identity'] = 'not-an-input-hash'
                else:
                    invalid['material_used'] = [False, True]
                input_path.write_text(json.dumps(invalid), encoding='utf-8')
                with patch('salmonpy.fdtd.FDTDState', side_effect=AssertionError('preparation started a field')):
                    with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                        FDTD.from_input(input_path)
            input_path.write_bytes(original_packet)
            array_path = input_path.parent / 'fdtd-source-profile.npy'
            original_array = array_path.read_bytes()
            invalid_profile = np.load(array_path, allow_pickle=False)
            invalid_profile.flat[0] = np.nan
            np.save(array_path, invalid_profile, allow_pickle=False)
            invalid = json.loads(original_packet)
            invalid['arrays'][array_path.name] = {
                'sha256': hashlib.sha256(array_path.read_bytes()).hexdigest(),
                'size': array_path.stat().st_size,
            }
            input_path.write_text(json.dumps(invalid), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                FDTD.from_input(input_path)
            array_path.write_bytes(original_array)
            input_path.write_bytes(original_packet)
            repaired = FDTD.from_input(input_path)
            self.assertEqual(repaired._coordinate_fingerprint(), loaded._coordinate_fingerprint())
            loaded = repaired
            self.assertFalse(hasattr(loaded,'material_ids'))
            self.assertFalse(hasattr(loaded.source,'profile'))
            self.assertEqual(loaded._coordinate_fingerprint(),calc._coordinate_fingerprint())
            for offset,core in (((0,0,0),(12,2,2)),((3,1,0),(4,1,1)),((11,0,1),(1,2,1))):
                actual=loaded._read_tile(offset,core)
                expected=calc._read_tile(offset,core)
                for a,b in zip(actual,expected):self.assertEqual(a.tobytes(),b.tobytes())
            copy_path=Path(folder)/'copied'
            loaded.prepare(copy_path)
            self.assertEqual(FDTD.from_input(copy_path/'fdtd.json')._coordinate_fingerprint(),calc._coordinate_fingerprint())
            with calc.new_state() as state,loaded.new_state() as other:
                for n in range(5):
                    state.step()
                    self.assertEqual(state.step_number,n+1)
                    self.assertEqual(other.step_number,0)
                np.testing.assert_allclose(state.fields_split,ref['fields_split'],rtol=1e-12,atol=1e-17)
                np.testing.assert_allclose(state.balance_history,ref['balance_history'],rtol=1e-11,atol=1e-18)
                for n in range(5):other.step()
                np.testing.assert_array_equal(other.fields_split,state.fields_split)
                points=np.array([[0.,0.,0.],[-111.1,11.3,-13.2],[127.9,0.,0.]])
                sample=state.sample_fields(points)
                self.assertEqual(sample['E_step'],5);self.assertEqual(sample['H_step'],5)
                self.assertEqual(sample['stored_H_twice'],11)
                state.save_checkpoint(Path(folder)/'sampling-checkpoint')
                from salmonpy.fdtd import FDTDState
                with FDTDState.from_checkpoint(Path(folder)/'sampling-checkpoint') as restored:
                    other_sample=restored.sample_fields(points)
                    for key in ('positions','E','H'):self.assertEqual(other_sample[key].tobytes(),sample[key].tobytes())
                with self.assertRaises(ValueError):state.sample_fields([[float('nan'),0,0]])
                self.assertFalse(sample['E'].flags.writeable)
                self.assertEqual(state.fields_split.tobytes(),other.fields_split.tobytes())
                with self.assertRaisesRegex(ValueError,'consumed'):state.step()
            with self.assertRaisesRegex(RuntimeError,'closed'):state.step()
            asset=Path(folder)/'prepared'/'fdtd-source-profile.npy'
            content=bytearray(asset.read_bytes());content[-1]^=1;asset.write_bytes(content)
            with self.assertRaisesRegex(ValueError,'changed'):loaded._read_tile((0,0,0),(1,1,1))
            with self.assertRaisesRegex(ValueError,'checksum'):FDTD.from_input(asset.parent/'fdtd.json')
        from salmonpy.fdtd import FDTDMPI
        with self.assertRaisesRegex(ValueError, 'new_state.*comm'):
            FDTDMPI((1, 1, 1)).input_text(calc)
        with self.assertRaises(FileExistsError):
            with tempfile.TemporaryDirectory() as folder:calc.prepare(folder)


    def test_coordinate_direct_disk_restart_and_failed_restore(self):
        import json,shutil,struct
        from salmonpy.fdtd import FDTDState
        from salmonpy.examples.fdtd_local_materials import calculation
        calc=calculation()
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            with calc.new_state() as live,calc.new_state() as independent:
                live.save_checkpoint(folder/'zero')
                for _ in range(91):live.step()
                live.save_checkpoint(folder/'saved')
                saved_fields=live.fields_split
                for _ in range(29):live.step()
                control=live.fields_split
                histories=[live.history,live.material_history,live.source_history,live.balance_history]
                self.assertEqual(independent.step_number,0)
                from salmonpy.checkpointing import CheckpointSchedule
                schedule=CheckpointSchedule(interval_steps=1)
                independent.step()
                self.assertFalse(schedule.after_step(1,lambda step: independent.save_checkpoint(folder/f'scheduled-{step}')))
                with FDTDState.from_checkpoint(folder/'scheduled-1') as scheduled:
                    np.testing.assert_array_equal(scheduled.fields_split,independent.fields_split)
                with self.assertRaises(FileExistsError):live.save_checkpoint(folder/'saved')
                with patch.object(FDTDState,'__init__',side_effect=AssertionError('no field initialization')):
                    with FDTDState.from_checkpoint(folder/'saved') as candidate:
                        self.assertEqual(candidate.step_number,91)
                        np.testing.assert_array_equal(candidate.fields_split,saved_fields)
                        for _ in range(29):candidate.step()
                        np.testing.assert_array_equal(candidate.fields_split,control)
                        for actual,expected in zip((candidate.history,candidate.material_history,candidate.source_history,
                                                    candidate.balance_history),histories):
                            np.testing.assert_array_equal(actual,expected)
                for failure in ('truncated','nan','infinity'):
                    bad=folder/failure;shutil.copytree(folder/'saved',bad)
                    payload=bytearray((bad/'state.bin').read_bytes())
                    if failure=='truncated':payload=payload[:39]
                    else:
                        # In format1 the fixed source-work scalar starts at byte160.
                        payload[160:168]=struct.pack('=d',float('nan') if failure=='nan' else float('inf'))
                    (bad/'state.bin').write_bytes(payload)
                    manifest=json.loads((bad/'checkpoint.json').read_text(encoding='utf-8'))
                    manifest['files']['state.bin']={'sha256':hashlib.sha256(payload).hexdigest(),'size':len(payload)}
                    (bad/'checkpoint.json').write_text(json.dumps(manifest), encoding='utf-8')
                    with self.assertRaises((ValueError,RuntimeError)):live.restore_checkpoint(bad)
                    self.assertEqual(live.step_number,120)
                    np.testing.assert_array_equal(live.fields_split,control)
                    np.testing.assert_array_equal(live.balance_history,histories[-1])
                import copy
                bad_metadata = folder / 'bad-metadata'
                shutil.copytree(folder / 'saved', bad_metadata)
                original_metadata = json.loads((bad_metadata / 'checkpoint.json').read_text(encoding='utf-8'))
                for mutation in ('schema', 'kernel', 'units', 'H-step', 'dt'):
                    invalid = copy.deepcopy(original_metadata)
                    if mutation == 'schema':
                        invalid['schema'] = 'salmonpy.coordinate-fdtd-direct/999'
                    elif mutation == 'kernel':
                        invalid['kernel_sha256'] = '0' * 64
                    elif mutation == 'units':
                        invalid['units'] = 'SI'
                    elif mutation == 'H-step':
                        invalid['field_steps']['H_twice'] += 1
                    else:
                        invalid['dt'] *= 2
                    (bad_metadata / 'checkpoint.json').write_text(json.dumps(invalid), encoding='utf-8')
                    with patch.object(FDTDState, '_allocate', side_effect=AssertionError('allocated before metadata rejection')):
                        with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                            live.restore_checkpoint(bad_metadata)
                    self.assertEqual(live.step_number, 120)
                    self.assertEqual(live.fields_split.tobytes(), control.tobytes())
                    for actual, expected in zip((live.history, live.material_history, live.source_history, live.balance_history), histories):
                        self.assertEqual(actual.tobytes(), expected.tobytes())
                live.restore_checkpoint(folder/'saved')
                self.assertEqual(live.step_number,91)
                for _ in range(29):live.step()
                np.testing.assert_array_equal(live.fields_split,control)
                live.save_checkpoint(folder/'end')
            for point in ('zero','end'):
                with FDTDState.from_checkpoint(folder/point) as restored:
                    self.assertEqual(restored.step_number,0 if point=='zero' else 120)
                    if point=='zero':
                        for _ in range(120):restored.step()
                    np.testing.assert_array_equal(restored.fields_split,control)
                    np.testing.assert_array_equal(restored.balance_history,histories[-1])

    def calculation(self):
        return FDTD(Geometry(Grid((24,24,24),(2,2,2)),(Shape('ellipsoid',(8,8,8)),)),
                    materials=(LorentzDrude(plasma_frequency=1.,strength=[1.],resonance=[0.],damping=[.1]),),dt=.001,steps=10)

    def test_native_plane_tiles_colocation_and_incomplete_data(self):
        import struct
        from salmonpy.fdtd import PlaneMonitor,read_native_planes,join_plane_segments
        from dataclasses import replace
        for axis in range(3):
            with self.subTest(axis=axis),tempfile.TemporaryDirectory() as tmp:
                shape=[8,8,8];shape[axis]=24
                boundary=['periodic']*6;boundary[2*axis:2*axis+2]=['pml']*2
                pol=[0,0,0];pol[(axis+1)%3]=1
                calc=FDTD(Geometry(Grid(tuple(shape),(1.,1.,1.))),(),.001,2,
                    boundaries=Boundaries(tuple(boundary)),
                    source=PlaneWave(AcosPulse(.001,1.,.1,polarization=tuple(pol)),axis,-1.5),
                    planes=(PlaneMonitor(axis,.5),))
                self.assertIn('salmonpy-planes.dat',calc.input_assets())
                self.assertNotIn('salmonpy-planes.dat',replace(calc,planes=()).input_assets())
                tangent=[d for d in range(3) if d!=axis];dims=tuple(shape[d] for d in tangent)
                base=np.arange(3*np.prod(dims),dtype=float).reshape(*dims,3)
                e=np.stack([base*i for i in range(3)])
                h=np.stack([(base+10)*i for i in range(3)])
                ep=np.stack([(base+100)*i for i in range(3)])
                hp=np.stack([(base+200)*i for i in range(3)])
                lo=np.array([-n//2+1 for n in shape]);hi=lo+shape-1
                offset=int(np.argmin(abs(calc.geometry.grid.coordinates[axis]-.5)));idx=int(lo[axis]+offset)
                def write(root,ranks):
                    root.mkdir()
                    for rank in range(ranks):
                        local_lo=lo.copy();local_hi=hi.copy();a=rank*(dims[0]//ranks);b=(rank+1)*(dims[0]//ranks)
                        local_lo[tangent[0]]=lo[tangent[0]]+a;local_hi[tangent[0]]=lo[tangent[0]]+b-1
                        header=[16909060,1,axis+1,idx,idx-1,*lo,*hi,*local_lo,*local_hi,1,2,rank,0]
                        path=root/f'salmonpy_plane_0001_rank_{rank:08d}.bin'
                        with path.open('wb') as stream:
                            stream.write(b'SALMONPY_NATIVE_PLANES_V1'.ljust(32,b' '))
                            stream.write(struct.pack('<21i',*header));stream.write(struct.pack('<d',.001))
                            for step in range(3):
                                stream.write(struct.pack('<i',step))
                                for E,H in ((e,h),(ep,hp)):
                                    raw=np.concatenate((E[step,a:b],H[step,a:b]),axis=-1)
                                    stream.write(np.ascontiguousarray(raw.transpose(1,0,2),dtype='<f8').tobytes())
                root=Path(tmp);write(root/'serial',1);write(root/'split',2)
                full=read_native_planes(root/'serial',calc)[0]
                split=read_native_planes(root/'split',calc,ranks=2)[0]
                np.testing.assert_array_equal(full.E,split.E);np.testing.assert_array_equal(full.H,split.H)
                for k in range(3):
                    if k==axis:expected=.5*(e[:,:,:,k]+ep[:,:,:,k])
                    else:
                        d=tangent.index(k)+1
                        expected=.5*(e[:,:,:,k]+np.roll(e[:,:,:,k],1,axis=d))
                    np.testing.assert_array_equal(full.E[:,:,:,k],expected)
                    expected=np.zeros_like(h[:,:,:,k])
                    perpendicular=[d for d in range(3) if d!=k]
                    for i in (0,1):
                        for j in (0,1):
                            previous=(i if perpendicular[0]==axis else j if perpendicular[1]==axis else 0)
                            values=(hp if previous else h)[:,:,:,k]
                            for d,shift in zip(perpendicular,(i,j)):
                                if d!=axis:values=np.roll(values,shift,axis=tangent.index(d)+1)
                            expected+=values/4
                    np.testing.assert_array_equal(full.H[:,:,:,k],expected)
                np.testing.assert_array_equal(full.time,[0.,.001,.002])
                self.assertEqual(full.config['native_H_time'],'already centered at E time')
                self.assertFalse(full.E.flags.writeable)
                path=root/'split/salmonpy_plane_0001_rank_00000000.bin'
                path.write_bytes(path.read_bytes()[:-8])
                with self.assertRaisesRegex(ValueError,'truncated'):read_native_planes(root/'split',calc,ranks=2)
                serial=root/'serial/salmonpy_plane_0001_rank_00000000.bin'
                original=serial.read_bytes()
                for value in (float('nan'),float('inf')):
                    serial.write_bytes(original[:128]+struct.pack('<d',value)+original[136:])
                    with self.assertRaisesRegex(ValueError,'nonfinite'):
                        read_native_planes(root/'serial',calc)
                serial.write_bytes(original)
                # Explicit prefix and resumed streams share a global observation clock.
                frame=4+2*6*np.prod(dims)*8
                prefix=root/'prefix';prefix.mkdir()
                resumed=root/'resumed';resumed.mkdir()
                name=serial.name
                (prefix/name).write_bytes(original[:124+2*frame])
                header=bytearray(original[:124]);header[112:116]=struct.pack('<i',1)
                (resumed/name).write_bytes(header+original[124+2*frame:])
                a=read_native_planes(prefix,calc,stop_step=1)
                b=read_native_planes(resumed,calc,start_step=1)
                joined=join_plane_segments(a,b)[0]
                np.testing.assert_array_equal(joined.time,full.time)
                np.testing.assert_array_equal(joined.E,full.E)
                np.testing.assert_array_equal(joined.H,full.H)
                self.assertFalse(joined.E.flags.writeable)
                with self.assertRaisesRegex(ValueError,'clock differs'):
                    read_native_planes(resumed,calc)
                with self.assertRaisesRegex(ValueError,'gap, overlap'):
                    join_plane_segments(a,a)
                with self.assertRaises(ValueError):read_native_planes(resumed,calc,start_step=True)
                # Checkpoint between observation times: no invented boundary sample.
                coarse=replace(calc,observation_stride=2)
                header=bytearray(original[:124]);header[100:104]=struct.pack('<i',2)
                (prefix/name).write_bytes(header+original[124:124+frame])
                header[112:116]=struct.pack('<i',1)
                (resumed/name).write_bytes(header+original[124+2*frame:])
                selected=join_plane_segments(read_native_planes(prefix,coarse,stop_step=1),
                    read_native_planes(resumed,coarse,start_step=1))[0]
                np.testing.assert_array_equal(selected.time,full.time[::2])
                np.testing.assert_array_equal(selected.E,full.E[::2])

                invalid=list(boundary);invalid[2*tangent[0]:2*tangent[0]+2]=['pec','pec']
                with self.assertRaisesRegex(ValueError,'periodic'):
                    replace(calc,boundaries=Boundaries(tuple(invalid)))

    def test_embedded_plane_snapshot_is_readonly_and_transaction_safe(self):
        import ctypes as c
        from types import SimpleNamespace
        from dataclasses import replace
        from salmonpy.coupled import NativeEHField
        from salmonpy.fdtd import PlaneMonitor
        calc=replace(self.calculation(),planes=(PlaneMonitor(0,1.),),
            boundaries=Boundaries(('pml','pml','periodic','periodic','periodic','periodic')))
        shape=calc.geometry.grid.counts;lo=np.array([-n//2+1 for n in shape]);hi=lo+shape-1
        index=int(lo[0]+np.argmin(abs(calc.geometry.grid.coordinates[0]-1.)))
        header=[16909060,1,1,index,index-1,*lo,*hi,*lo,*hi,1,calc.steps,0,1]
        class Read:
            calls=0
            def __call__(self,axis,offset,count,info,data):
                self.calls+=1
                np.ctypeslib.as_array(c.cast(info,c.POINTER(c.c_int)),shape=(21,))[:]=header
                if count:
                    values=np.ctypeslib.as_array(c.cast(data,c.POINTER(c.c_double)),shape=(count,))
                    values[:]=np.tile([1.,2.,3.,4.,5.,6.],count//6)
                return 0
        class Comm:
            rank=0;calls=0;remote_error=None
            def gather(self,report,root):
                self.calls+=1
                return [report] if self.remote_error is None else [report,(self.remote_error,[])]
        comm=Comm();read=Read();owner=object.__new__(NativeEHField)
        owner.context=SimpleNamespace(solver_comm=comm);owner.calculation=calc
        owner.native=SimpleNamespace(_live=lambda:None);owner.lib=SimpleNamespace(sp_eh_plane_read=read)
        owner.closed=False;owner.failed=False;owner.step_index=1;owner.capacity=calc.steps
        owner.A=np.array([[.1,.2,.3]]);original=owner.A.copy()
        result=owner.sample_planes()
        self.assertEqual(comm.calls,1);self.assertEqual(read.calls,2)
        np.testing.assert_array_equal(result[0].E,np.broadcast_to([1.,2.,3.],result[0].E.shape))
        np.testing.assert_array_equal(result[0].H,np.broadcast_to([4.,5.,6.],result[0].H.shape))
        self.assertFalse(result[0].E.flags.writeable)
        from salmonpy.fdtd import combine_plane_samples
        owner.step_index=2;header[-1]=2
        second=owner.sample_planes();series=combine_plane_samples(result,second)
        np.testing.assert_array_equal(series[0].time,[calc.dt,2*calc.dt])
        with self.assertRaisesRegex(ValueError,'increase uniformly'):combine_plane_samples(second,result)
        with tempfile.TemporaryDirectory() as tmp:
            destination=Path(tmp)/'planes'
            self.assertIsNotNone(owner.sample_planes(output_directory=destination))
            archive_original=(destination/'arrays.npz').read_bytes()
            with self.assertWarnsRegex(UserWarning,'archive unavailable'):
                self.assertIsNotNone(owner.sample_planes(output_directory=destination))
            self.assertEqual((destination/'arrays.npz').read_bytes(),archive_original)
        owner.step_index=1;header[-1]=1
        calls=read.calls
        owner._step_guard=object()
        with self.assertWarnsRegex(UserWarning,'committed'):self.assertIsNone(owner.sample_planes())
        self.assertEqual(read.calls,calls)
        owner._step_guard=None;owner._restore_candidate=object()
        with self.assertWarnsRegex(UserWarning,'committed'):self.assertIsNone(owner.sample_planes())
        owner._restore_candidate=None;comm.remote_error='injected remote diagnostic failure'
        with self.assertWarnsRegex(UserWarning,'remote diagnostic'):self.assertIsNone(owner.sample_planes())
        self.assertFalse(owner.failed);self.assertEqual(owner.step_index,1)
        np.testing.assert_array_equal(owner.A,original)
        comm.remote_error=None
        np.testing.assert_array_equal(owner.sample_planes()[0].E,result[0].E)

    def test_plane_diagnostic_failure_preserves_completed_calculation(self):
        from dataclasses import replace
        from types import SimpleNamespace
        import json
        from salmonpy.fdtd import PlaneMonitor
        calculation=replace(self.calculation(),
            boundaries=Boundaries(('pml','pml','periodic','periodic','periodic','periodic')),
            planes=(PlaneMonitor(0,1.),))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);exe=root/'native';exe.write_bytes(b'SALMONPY_NATIVE_PLANES_V1')
            engine=SalmonExecutable(exe,hashlib.sha256(exe.read_bytes()).hexdigest())
            def run(*args,**kw):
                kw['stdout'].write('FDTD end\nend SALMON\n');kw['stdout'].flush()
                (Path(kw['cwd'])/'obs1_at_point_rt.data').write_text(
                    '# 1:Time[a.u.] 2:E_z[a.u.]\n'+''.join(f'{n*.001} 0\n' for n in range(1,11)), encoding='utf-8')
                return SimpleNamespace(returncode=0)
            with patch('salmonpy.fdtd.subprocess.run',side_effect=run),patch(
                    'salmonpy.fdtd.read_native_planes',side_effect=MemoryError('injected diagnostic resource failure')):
                with self.assertWarnsRegex(UserWarning,'FDTD completed; plane diagnostics unavailable'):
                    result=engine.run(calculation,root/'out')
            record=json.loads((result.directory/'salmonpy-run.json').read_text(encoding='utf-8'))
            self.assertEqual(record['status'],'complete')
            self.assertEqual(record['plane_observations_status'],'unavailable')
            self.assertEqual(len(result.observations[0].values),10)
            self.assertEqual(result.planes,())
            old=root/'old-runtime';old.write_bytes(b'old runtime without plane capability')
            old_engine=SalmonExecutable(old,hashlib.sha256(old.read_bytes()).hexdigest())
            with patch('salmonpy.fdtd.subprocess.run',side_effect=run),patch('salmonpy.fdtd.read_native_planes') as read:
                with self.assertWarnsRegex(UserWarning,'calculation continues'):
                    old_result=old_engine.run(calculation,root/'old-out')
                read.assert_not_called()
            self.assertEqual(old_result.planes,())
            self.assertEqual(len(old_result.observations[0].values),10)

    def test_input_and_fixed_settings(self):
        c=self.calculation();text=c.input_text()
        self.assertIn("theory = 'maxwell'",text)
        self.assertIn("unit_system = 'au'",text)
        self.assertIn('omega_p_ld(1) = 1',text)
        self.assertIn('obs_samp_em = 1',text)
        from dataclasses import replace
        periodic=Boundaries(('pml','pml','periodic','periodic','periodic','periodic'))
        mixed=replace(c,boundaries=periodic)
        self.assertIn("boundary_em(2,1) = 'periodic'",mixed.input_text())
        self.assertIn("yn_periodic = 'n'",mixed.input_text())
        with self.assertRaisesRegex(ValueError,'pairs'):
            Boundaries(('pml','pml','periodic','pec','pml','pml'))

        with self.assertRaises(AttributeError): c.dt=.5
        with self.assertRaises(ValueError): FDTD(c.geometry,c.materials,dt=1.,steps=10)

    def test_undefined_material_and_pml_contact(self):
        g=Geometry(Grid((24,24,24),(1,1,1)),(Shape('box',(23,23,23)),))
        with self.assertRaises(ValueError): FDTD(g,materials=(),dt=.001,steps=10)
        with self.assertRaises(ValueError): FDTD(g,materials=(LorentzDrude(plasma_frequency=1.,strength=[1.],resonance=[0.],damping=[.1]),),dt=.001,steps=10)
        FDTD(g,materials=(LorentzDrude(plasma_frequency=1.,strength=[1.],resonance=[0.],damping=[.1]),),dt=.001,steps=10,boundaries=Boundaries(('pec',)*6))

    def test_runner_failure_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            exe=Path(d)/'salmon';exe.write_bytes(b'not executed')
            runner=SalmonExecutable(exe,hashlib.sha256(exe.read_bytes()).hexdigest())
            target=Path(d)/'run'
            with patch('salmonpy.fdtd.subprocess.run') as run:
                run.return_value.returncode=0
                with self.assertRaises(RuntimeError): runner.run(self.calculation(),target)
                self.assertFalse(run.call_args.kwargs.get('shell',False))
            with self.assertRaisesRegex(FileExistsError,'Choose a new directory') as caught:
                runner.run(self.calculation(),target)
            self.assertEqual(caught.exception.filename,str(target.resolve()))
            self.assertEqual(caught.exception.errno,17)
            exe.write_bytes(b'changed')
            with self.assertRaises(ValueError): runner.run(self.calculation(),Path(d)/'other')
            self.assertFalse((Path(d)/'other').exists())

    def test_plane_wave_matches_common_A_convention(self):
        g=Geometry(Grid((32,32,32),(2,2,2)),(Shape('ellipsoid',(8,8,8)),))
        pulse=AcosPulse(.1,2.,4.,cep=.12)
        c=FDTD(g,(Dielectric(2.),),.001,10,source=PlaneWave(pulse,0,-12.))
        cep=float(re.search(r'phi_cep1 = (\S+)',c.input_text()).group(1))
        t=np.array([.4,1.3,2.7,3.5]);h=1e-6
        derivative=-(pulse.sample(t+h).values[:,2]-pulse.sample(t-h).values[:,2])/(2*h)
        theta1=np.pi/pulse.duration*(t-.5*pulse.duration)
        theta2=pulse.omega*(t-.5*pulse.duration)+2*np.pi*cep
        # Frozen formula from fdtd_eh::eh_calc_e_inc.
        legacy=-pulse.amplitude*(-np.pi/pulse.duration*np.sin(2*theta1)*np.cos(theta2)
                   -pulse.omega*np.cos(theta1)**2*np.sin(theta2))/pulse.omega
        np.testing.assert_allclose(legacy,derivative,atol=1e-10,rtol=1e-8)

    def test_direct_LD_config_is_copied(self):
        from salmonpy.ld import LDModelConfig
        f=[1.];m=LDModelConfig(1.,f,[0.],[.1]);base=self.calculation()
        c=FDTD(base.geometry,(m,),.001,10)
        f[0]=2.
        self.assertEqual(c.materials[0].strength,(1.,))

    def test_pml_interface_is_clear(self):
        g=Geometry(Grid((24,24,24),(1,1,1)),(Shape('box',(1,1,1),center=(-3.5,0,0)),))
        with self.assertRaisesRegex(ValueError,'intersects'):
            FDTD(g,(self.calculation().materials[0],),.001,10)

    def test_multimaterial_rejects_old_runtime(self):
        from dataclasses import replace
        import types
        with tempfile.TemporaryDirectory() as tmp:
            exe=Path(tmp)/'salmon';exe.write_bytes(b'fixture')
            engine=SalmonExecutable(exe,hashlib.sha256(exe.read_bytes()).hexdigest())
            c=self.calculation();c=replace(c,materials=c.materials*2)
            def old_run(*args,**kwargs):
                kwargs['stdout'].write('FDTD end\nend SALMON\n');kwargs['stdout'].flush()
                return types.SimpleNamespace(returncode=0)
            with patch('salmonpy.fdtd.subprocess.run',side_effect=old_run):
                with self.assertRaisesRegex(RuntimeError,'material-ID-independent'):
                    engine.run(c,Path(tmp)/'result')

    def test_ld_background_and_fastest_cell_cfl(self):
        from dataclasses import replace
        from salmonpy.ld import LDModelConfig
        base=self.calculation()
        cfg=LDModelConfig(1.,(1.,),(0.,),(.1,),epsilon_infinity=2.25)
        calc=replace(base,materials=(cfg,),source=PlaneWave(AcosPulse(.001,10.,2.),0,-12.),boundaries=Boundaries(('pec',)*6))
        self.assertEqual(calc.materials[0].epsilon_infinity,2.25)
        with self.assertWarnsRegex(RuntimeWarning,'raw data continue'):
            kicked=replace(base,materials=(cfg,))
        self.assertIsInstance(kicked.source,Impulse)
        with self.assertWarnsRegex(RuntimeWarning,'calibrated'):
            extrapolated=replace(calc,materials=(replace(cfg,valid_frequency_range=(.1,.3)),))
        self.assertEqual(extrapolated.materials[0].valid_frequency_range,(.1,.3))


        self.assertIn('epsilon_em(1) = 2.25',calc.input_text())
        # Slower matter cannot loosen the vacuum/PML timestep limit.
        with self.assertRaisesRegex(ValueError,'CFL'):
            replace(calc,dt=.009)
        fast=replace(calc,materials=(replace(cfg,epsilon_infinity=.25),))
        with self.assertRaisesRegex(ValueError,'CFL'):
            replace(fast,dt=.005)

    def test_mpi_grid_configuration(self):
        import salmonpy.fdtd as f
        self.assertTrue(hasattr(f,'FDTDMPI'),'FDTD MPI launch configuration missing')
        mpi=f.FDTDMPI((1,2,2))
        self.assertEqual(mpi.ranks,4)
        self.assertEqual(mpi.command('/site/salmon'),('mpiexec','-n','4','/site/salmon'))
        site=f.FDTDMPI((1,2,2),launcher=('site-launch',),rank_arguments=('--tasks={ranks}',))
        self.assertEqual(site.command('/site path/salmon'),('site-launch','--tasks=4','/site path/salmon'))
        implicit=f.FDTDMPI((1,2,2),launcher=('allocation-launch',),rank_arguments=())
        self.assertEqual(implicit.command('/site/salmon'),('allocation-launch','/site/salmon'))
        for args in ('-n',('bad\x00arg',)):
            with self.assertRaises(ValueError):f.FDTDMPI((1,1,1),rank_arguments=args)

        self.assertIn('nproc_rgrid = 1, 2, 2',mpi.input_text(self.calculation()))
        with self.assertRaises(ValueError): f.FDTDMPI((1,0,2))
        with self.assertRaises(ValueError): f.FDTDMPI((True,1,2))
        with self.assertRaises(ValueError): f.FDTDMPI((1,1))
        with self.assertRaises(ValueError): f.FDTDMPI((1,1,100)).input_text(self.calculation())

    def test_mpi_rejects_serial_and_nested_launch_before_output(self):
        import os,json
        from salmonpy.fdtd import FDTDMPI
        with tempfile.TemporaryDirectory() as tmp:
            exe=Path(tmp)/'salmon';exe.write_bytes(b'fixture')
            engine=SalmonExecutable(exe,hashlib.sha256(exe.read_bytes()).hexdigest())
            dest=Path(tmp)/'run'
            with self.assertRaisesRegex(ValueError,'MPI-enabled'):
                engine.run(self.calculation(),dest,mpi=FDTDMPI((1,2,2)))
            self.assertFalse(dest.exists())
            if os.name=='posix':
                engine=SalmonExecutable(exe,engine.sha256,mpi_enabled=True)
                with patch.dict(os.environ,{'OMPI_COMM_WORLD_RANK':'0'}):
                    with self.assertRaisesRegex(ValueError,'inside an MPI rank'):
                        engine.run(self.calculation(),dest,mpi=FDTDMPI((1,2,2)))
                self.assertFalse(dest.exists())

    @patch.dict('sys.modules', {'mpi4py.MPI': None})
    def test_local_thread_budget_before_output(self):
        import os
        from salmonpy.fdtd import FDTDMPI
        host = dict(physical_cores=16, quota_cores=None, affinity_cores=None)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'SALMONPY_CPU_BUDGET':'3'}, clear=True), \
                patch('salmonpy.local_mpi.machine', return_value=host), patch('subprocess.Popen') as launch:
            exe = Path(tmp) / 'salmon'
            exe.write_bytes(b'fixture')
            dest = Path(tmp) / 'run'
            sha = hashlib.sha256(exe.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, 'CPU limit'):
                SalmonExecutable(exe, sha).run(self.calculation(), dest, threads=4)
            self.assertFalse(dest.exists())
            if os.name == 'posix':
                engine = SalmonExecutable(exe, sha, mpi_enabled=True)
                for command in [('mpiexec',), ('/opt/mpi/mpirun', '--bind-to', 'none')]:
                    mpi = FDTDMPI((1,2,2), launcher=command)
                    with self.assertRaisesRegex(ValueError, 'CPU limit'):
                        engine.run(self.calculation(), dest, mpi=mpi)
                    self.assertFalse(dest.exists())
                with patch.dict(os.environ, SLURM_JOB_NUM_NODES='2', SLURM_CPUS_PER_TASK='1'):
                    with self.assertRaisesRegex(ValueError, 'Slurm'):
                        engine.run(self.calculation(), dest, mpi=mpi, threads=2)
                    with patch('salmonpy.fdtd._worker_environment', side_effect=RuntimeError('site')) as worker:
                        with self.assertRaisesRegex(RuntimeError, 'site'):
                            engine.run(self.calculation(), dest, mpi=mpi, threads=1)
                        worker.assert_called_once_with(1, local_ranks=1, capture={})
                    self.assertFalse(dest.exists())
            launch.assert_not_called()

    def test_mpi_build_record_checks_capability_and_hash(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);build=root/'build';build.mkdir();exe=build/'salmon';exe.write_bytes(b'fixture')
            record={'status':'built-and-audited','executable':str(exe),'sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),'build_configuration':{'mpi_enabled':False}}
            (root/'build.json').write_text(json.dumps(record), encoding='utf-8');cache=build/'CMakeCache.txt'
            cache.write_text('USE_MPI:BOOL=OFF\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'not built with MPI'): SalmonExecutable.from_mpi_build(root/'build.json')
            cache.write_text('USE_MPI:BOOL=ON\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'not built with MPI'): SalmonExecutable.from_mpi_build(root/'build.json')
            record['build_configuration']['mpi_enabled']=True
            (root/'build.json').write_text(json.dumps(record), encoding='utf-8')
            self.assertTrue(SalmonExecutable.from_mpi_build(root/'build.json').mpi_enabled)
            exe.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'differs'): SalmonExecutable.from_mpi_build(root/'build.json')

    @unittest.skipUnless(__import__('os').name=='posix','POSIX MPI launcher')
    def test_mpi_interrupt_records_cancelled(self):
        import json
        from salmonpy.fdtd import FDTDMPI
        with tempfile.TemporaryDirectory() as tmp:
            exe=Path(tmp)/'salmon';exe.write_bytes(b'fixture')
            engine=SalmonExecutable(exe,hashlib.sha256(exe.read_bytes()).hexdigest(),mpi_enabled=True)
            dest=Path(tmp)/'run'
            with patch('salmonpy.fdtd._run_fdtd_mpi',side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt): engine.run(self.calculation(),dest,mpi=FDTDMPI((1,1,1)))
            self.assertEqual(json.loads((dest/'salmonpy-run.json').read_text(encoding='utf-8'))['status'],'cancelled')
            from salmonpy.run_record import read
            inputs = read(dest)
            self.assertEqual(inputs['parallel']['layout'], [1, 1, 1])
            self.assertFalse(inputs['preflight']['execution_authorized'])
            self.assertNotIn('status', inputs)


    @unittest.skipUnless(__import__('os').name=='posix','POSIX MPI launcher')
    def test_initialized_mpi_rejected_even_without_launcher(self):
        import sys,types
        fake=types.SimpleNamespace(Is_initialized=lambda:True,Is_finalized=lambda:False)
        with tempfile.TemporaryDirectory() as tmp:
            exe=Path(tmp)/'salmon';exe.write_bytes(b'fixture')
            engine=SalmonExecutable(exe,hashlib.sha256(exe.read_bytes()).hexdigest(),mpi_enabled=True)
            with patch.dict(sys.modules,{'mpi4py.MPI':fake}), patch('salmonpy.fdtd.subprocess.run') as run:
                with self.assertRaisesRegex(ValueError,'MPI'):
                    engine.run(self.calculation(),Path(tmp)/'run')
                run.assert_not_called()


    def test_single_component_ld_tensor_uses_same_eh_input(self):
        from dataclasses import replace
        from salmonpy.ld import LDTensorModelConfig
        original=self.calculation()
        scalar=original.materials[0]
        tensor=scalar.tensor_config
        self.assertIsInstance(tensor,LDTensorModelConfig)
        self.assertEqual(tensor.independent_components,1)
        self.assertEqual(tensor.representation,'isotropic_diagonal')
        # Frozen slotted dataclasses use TypeError on some supported Python versions.
        with self.assertRaises((AttributeError,TypeError)):tensor.representation='full'
        self.assertEqual(tensor.representation,'isotropic_diagonal')
        converted=replace(original,materials=(tensor,))
        self.assertEqual(original.input_text(),converted.input_text())
        self.assertEqual(converted.tensor_materials,(tensor,))
        self.assertEqual(original.tensor_materials,(tensor,))
        from salmonpy.material_response import LDMaterialProvider
        standard=LorentzDrude.from_config(scalar)
        converted_model=LorentzDrude.from_config(tensor)
        provider=LDMaterialProvider(tensor)
        self.assertEqual(provider.identity,LDMaterialProvider(standard).identity)
        fields=np.array([[0.,0.,0.],[.01,.02,.03],[.02,0.,-.01]])
        first=standard.respond(fields,dt=.001)
        second=converted_model.respond(fields,dt=.001)
        np.testing.assert_array_equal(first.polarization,second.polarization)
        np.testing.assert_array_equal(first.current,second.current)


    def test_diagonal_tensor_asset_and_explicit_capability(self):
        from dataclasses import replace
        from salmonpy.ld import TensorLorentzDrude
        base=self.calculation()
        model=TensorLorentzDrude(plasma_frequency=.5,strength=[np.diag([.1,.2,.3])],resonance=[.4],damping=[.03],epsilon_infinity=np.diag([2.,3.,4.]))
        with self.assertWarns(RuntimeWarning):calculation=replace(base,materials=(model,))
        text=calculation.input_text()
        self.assertIn("media_type(1) = 'ld-diagonal'",text)
        assets=calculation.input_assets()
        self.assertEqual(set(assets),{'salmonpy-ld-diagonal.dat'})
        self.assertIn(hashlib.sha256(assets['salmonpy-ld-diagonal.dat'].encode()).hexdigest(),text)
        self.assertEqual(base.input_assets(),{})
        with tempfile.TemporaryDirectory() as directory:
            exe=Path(directory)/'old';exe.write_bytes(b'not an anisotropic runtime')
            runner=SalmonExecutable(exe,hashlib.sha256(exe.read_bytes()).hexdigest())
            target=Path(directory)/'not-created'
            with self.assertRaisesRegex(ValueError,'diagonal'):
                runner.run(calculation,target)
            self.assertFalse(target.exists())
        offdiag=TensorLorentzDrude(plasma_frequency=1.,strength=[[[.2,.05,0.],[.05,.3,0.],[0.,0.,.4]]],resonance=[.4],damping=[.03])
        full=replace(base,materials=(offdiag,))
        self.assertIn('ld-tensor',full.input_text())
        self.assertIn('salmonpy-ld-tensor.dat',full.input_assets())
        self.assertIn('SALMONPY_LD_TENSOR 1',full.input_assets()['salmonpy-ld-tensor.dat'])
        for settings in ({'tensor_rtol':1.},{'tensor_rtol':float('nan')},{'tensor_maxiter':0}):
            with self.assertRaises(ValueError):replace(full,**settings)

class FDTDResearchTests(unittest.TestCase):
    def test_saved_observations_keep_header_units_and_input_identity(self):
        import json
        from salmonpy.fdtd import FDTDResult
        from salmonpy.outputs import save_research_record, read_research_record
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'fdtd'
            source.mkdir()
            (source/'inputfile').write_text('synthetic FDTD input', encoding='utf-8')
            (source/'stdout.log').write_text('synthetic saved output', encoding='utf-8')
            (source/'obs1_at_point_rt.data').write_text('# 1:Time[au] 2:Ex[au]\n0.02 0.1\n', encoding='utf-8')
            (source/'salmonpy_plane_0001_rank_000000.bin').write_bytes(b'synthetic stream reference only')
            record = {'config':{'observations':[[0,0,0]],'steps':1,'observation_stride':1},
                      'status':'complete','units':'atomic_gaussian','input_asset_sha256':{},
                      'input_sha256':hashlib.sha256((source/'inputfile').read_bytes()).hexdigest(),
                      'plane_observations_status':'unavailable'}
            (source/'salmonpy-run.json').write_text(json.dumps(record), encoding='utf-8')
            before = {p.name:p.read_bytes() for p in source.iterdir()}
            data = FDTDResult(source,()).research_record_data()
            self.assertEqual(data['results']['observations'][0]['columns'], ['Time','Ex'])
            self.assertEqual(data['results']['observations'][0]['units'], ['au','au'])
            self.assertEqual(data['convergence']['energy_balance']['status'], 'not-assessed')
            self.assertEqual(data['results']['plane_observations_status'], 'unavailable')
            save_research_record(root/'research.json',material={'id':'synthetic'},**data)
            read_research_record(root/'research.json')
            self.assertEqual(before,{p.name:p.read_bytes() for p in source.iterdir()})
            (source/'inputfile').write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                FDTDResult(source,()).research_record_data()
            (source/'inputfile').write_bytes(before['inputfile'])
            record['status'] = 'failed'
            (source/'salmonpy-run.json').write_text(json.dumps(record), encoding='utf-8')
            (source/'obs1_at_point_rt.data').write_text('partial unreadable row', encoding='utf-8')
            data = FDTDResult(source,()).research_record_data()
            self.assertEqual(data['outcome'], 'failed')
            self.assertEqual(data['results']['observations'][0]['status'], 'unreadable')
            self.assertIn('file:obs1_at_point_rt.data', data['artifacts'])


class FDTDRouteGuidanceTests(unittest.TestCase):
    def test_coordinate_grid_namelist_rejection_points_to_caller_mpi(self):
        from salmonpy.fdtd import CurrentSource, FDTDMPI
        grid = Grid.from_local_plan({
            'schema': 'salmonpy.local-grid-plan/1',
            'coordinates': [[-4., -2., 0., 2., 4.]] * 3,
        })
        calculation = FDTD(
            Geometry(grid), materials=(), dt=0.001, steps=2,
            boundaries=Boundaries(('periodic',) * 6),
            source=CurrentSource(np.zeros((3, 4, 4, 4)), [0., 0.]),
        )
        with patch('subprocess.Popen', side_effect=AssertionError('must not start a solver')):
            with self.assertRaisesRegex(ValueError, 'new_state.*comm'):
                FDTDMPI((1, 1, 1)).input_text(calculation)
