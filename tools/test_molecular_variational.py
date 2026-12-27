"""Manual C2H2 variational coupling audit. Existing GS is read through symlinks.

No SCF, GS copies, wavefunction checkpoints or physical-convergence claims.
Numerical projection, self-field, functional and work calculations are Fortran.
"""
import argparse
import subprocess
import sys
import ctypes as c
import hashlib
import json
from pathlib import Path
import numpy as np
try:
    from .isolated_worker_driver import IsolatedWorker
    from .test_isolated_reference import section
except ImportError:
    from isolated_worker_driver import IsolatedWorker
    from test_isolated_reference import section


def run(executable,record,bundle,analysis,output,field_context=None,fdtd_runtime=None):
    from salmonpy.near_field import GridFieldSeries
    from salmonpy.field_input import FieldPacket,FieldValue
    from salmonpy.isolated_tddft import _write_grid_packet
    executable=Path(executable).resolve();bundle=Path(bundle).resolve();root=Path(output).resolve()
    validation=json.loads(Path(record).read_text(encoding='utf-8'));librecord=json.loads(Path(analysis).read_text(encoding='utf-8'))
    if hashlib.sha256(executable.read_bytes()).hexdigest()!=validation['executable_sha256']:
        raise ValueError('runtime checksum differs')
    if hashlib.sha256(Path(librecord['library']).read_bytes()).hexdigest()!=librecord['sha256']:
        raise ValueError('analysis checksum differs')
    root.mkdir(exist_ok=False)
    lib=c.CDLL(librecord['library']);ptr=c.c_void_p
    lib.mv_projection.argtypes=[c.c_int]+[ptr]*11
    lib.mv_fields.argtypes=[ptr]*4
    lib.mv_frames.argtypes=[ptr,c.c_int,ptr,c.c_double]+[ptr]*4
    lib.mv_self.argtypes=[ptr]*9
    lib.mv_work.argtypes=[ptr,ptr,c.c_double]+[ptr]*8
    lib.mv_corrected.argtypes=[ptr,ptr,ptr,c.c_double,c.c_double,c.c_double]+[ptr]*7
    lib.mv_transfer.argtypes=[ptr,ptr,ptr,c.c_double,c.c_double]+[ptr]*8
    def address(a):return a.ctypes.data
    counts=np.array([16,16,16],dtype=np.int32);h=np.full(3,2.)
    origin=np.full((2,3,3),-15.);origin[0]+=np.eye(3);origin[1]+=1.-np.eye(3)
    position=np.array([.37,-.59,.41]);center=np.zeros(3);dt=.003;steps=4
    shape=(16,16,16,3);E=np.empty(shape);Hdot=np.empty(shape)
    assert lib.mv_fields(address(counts),address(h),address(E),address(Hdot))==0
    histE=np.empty((steps+2,*shape));histH=np.empty_like(histE)
    assert lib.mv_frames(address(counts),steps+2,address(h),dt,address(E),address(Hdot),address(histE),address(histH))==0
    fields=GridFieldSeries(origin,h,np.arange(steps+2)*dt,histE,histH,molecule_position=position)
    text=(bundle/'input.inp').read_text(encoding='utf-8')
    text=section(text,'emfield'," ae_shape1='none'\n ae_shape2='none'\n num_dipole_source=0")
    asset_names=('C_rps.dat','H_rps.dat','data_for_restart')
    gs_before={str(p.relative_to(bundle/'data_for_restart')):hashlib.sha256(p.read_bytes()).hexdigest() for p in (bundle/'data_for_restart').rglob('*') if p.is_file()}
    def prepare(name):
        folder=root/name;folder.mkdir()
        for asset in asset_names:(folder/asset).symlink_to(bundle/asset,target_is_directory=asset=='data_for_restart')
        (folder/'restart').symlink_to(bundle/'data_for_restart',target_is_directory=True)
        fields.write(folder/'salmonpy-near-eh.dat')
        return folder
    def command(w,name,operation):
        reply=w.control(name)
        if reply[0]!=operation or reply[1]!=0:raise RuntimeError(f'{name} rejected: {reply}')
        return reply
    def density(w):
        command(w,'DENSITY_E',8);file=w.directory/'salmonpy-charge-samples.bin'
        raw=file.read_bytes();file.unlink()  # Private cache is consumed, not collected GS/RT density.
        header=np.frombuffer(raw[:16],dtype=np.int32)
        assert int(header[2])==w.steps
        values=np.frombuffer(raw,offset=16,dtype=np.float64).reshape(int(header[3]),5)
        return tuple(np.ascontiguousarray(values[:,s]) for s in (slice(0,3),4,3))
    def project(data,direction):
        points,volumes,q=data;P=np.zeros(shape);predicted=np.zeros(2)
        code=lib.mv_projection(len(q),address(counts),address(origin),address(h),address(position),address(center),
             address(points),address(volumes),address(q),address(direction),address(P),address(predicted))
        if code:raise RuntimeError('polarization projection failed: '+str(code))
        return P,predicted.copy()
    def magnetization(w):
        command(w,'ORBITAL_E',10);raw=(w.directory/'salmonpy-orbital-response.bin').read_bytes()
        assert np.frombuffer(raw[:24],dtype=np.int32)[2]==w.steps
        return np.ascontiguousarray(np.frombuffer(raw,offset=192,dtype=np.float64).reshape(shape))
    def stage(w,e):
        hh=np.stack((histH[3],histH[3]))  # Static B when the remaining electric field is zero.
        window=GridFieldSeries(origin,h,[0.,dt],np.stack((e,e)),hh,molecule_position=position)
        _write_grid_packet(w.directory/'salmonpy-grid-frames.bin',window,4,dt)
        command(w,'GRID_E',9)
    def step(w,n):return w.step_fields(FieldPacket(E=FieldValue([0.,0.,0.],time=n*dt,position=(0.,0.,0.),unit='E:au')))
    samples=[];electric_errors=[];magnetic_errors=[];transfer_records=[];projection_records=[]
    mapped_history=[];corrected_transfer_records=[];field=None
    if field_context is not None:
        from salmonpy.coupled import NativeEHField
        from salmonpy.fdtd import FDTD,PlaneWave,Boundaries
        from salmonpy.geometry import Grid,Geometry
        from salmonpy.fields import AcosPulse
        grid=Grid((40,)*3,(2.5,)*3)
        calculation=FDTD(Geometry(grid),(),dt/10,40,boundaries=Boundaries(),
            source=PlaneWave(AcosPulse(0.,.1,4.),0,grid.coordinates[0][9]))
        field=NativeEHField(field_context,calculation,fdtd_runtime,root/'field',points={10:(20,20,20)},grid=(1,1,1))
        # Array k,j,i order agrees with Fortran face layout (component is fastest).
        rows=np.array([[i+11,j+11,k+11] for k in range(17) for j in range(17) for i in range(17)],dtype=np.int32)
        geometry=field.electric_edge_geometry()
        np.testing.assert_allclose(geometry['origin']+11*2.5, np.array([[-20.,-21.25,-21.25],[-21.25,-20.,-21.25],[-21.25,-21.25,-20.]]),rtol=0.,atol=1e-13)
    def mapped(p0,p1,current,ec,duration,work_dt=None):
        cp=np.empty((17,17,17,3));cj=np.empty_like(cp);ef=np.empty(shape);record=np.empty(7)
        code=lib.mv_transfer(address(counts),address(origin),address(h),duration,duration if work_dt is None else work_dt,address(p0),address(p1),
            address(current),address(ec),address(cp),address(cj),address(ef),address(record))
        if code:raise RuntimeError('molecular source transfer failed: '+str(code))
        scale=max(abs(record[0]),abs(record[1]),1e-30)
        assert abs(record[2])<2e-12*scale+1e-25
        assert record[3]<2e-11 and abs(record[4])<2e-11
        return cp,cj,ef,record
    with IsolatedWorker(executable,prepare('corrected'),text,dt=dt,capacity=steps,timeout=90.,worker_mode='E3M') as a, \
         IsolatedWorker(executable,prepare('control'),text,dt=dt,capacity=steps,timeout=90.,worker_mode='E3M') as b, \
         IsolatedWorker(executable,prepare('uncorrected'),text,dt=dt,capacity=steps,timeout=90.,worker_mode='E3M') as wrong:
        initial=density(a);Pinitial,_=project(initial,E);previous=Pinitial;Mprevious=magnetization(a)
        for n in range(1,4):
            actual=step(a,n);np.testing.assert_array_equal(actual,step(b,n));np.testing.assert_array_equal(actual,step(wrong,n))
            observed=density(a);P,_=project(observed,E);M=magnetization(a);current=np.empty(shape);stats=np.empty(6)
            assert lib.mv_work(address(counts),address(h),dt,address(previous),address(P),address(Mprevious),address(M),
                address(E),address(Hdot),address(current),address(stats))==0
            samples.append(stats.copy())
            # Exercise both source components together: dP/dt + c curl M, once.
            ec=np.zeros((17,17,17,3))
            if field is None:
                # Reuse a real E-frame shape; zero padding defines unused slots.
                ec[1:17,1:17,1:17]=E
                cp,cj,returned,tr=mapped(previous,P,current,ec,dt)
                transfer_records.append(tr.copy())
            else:
                cp,cj,returned,tr=mapped(previous,P,current,ec,dt)
                for light in range(10):
                    before=field.electric_edges(rows)
                    field.advance_edges(rows,np.ascontiguousarray(cj.reshape(-1,3)))
                    after=field.electric_edges(rows)
                    ec=np.ascontiguousarray(.5*(before+after)).reshape(17,17,17,3)
                    _,_,returned,tr=mapped(previous,P,current,ec,dt,dt/10)
                    transfer_records.append(tr.copy())
                    corrected_stats=np.empty(6)
                    code=lib.mv_corrected(address(counts),address(origin),address(h),dt,dt/10,light/10,
                        address(Pinitial),address(previous),address(P),address(current),address(ec),
                        address(returned),address(corrected_stats))
                    if code:raise RuntimeError('corrected molecular return failed: '+str(code))
                    assert abs(corrected_stats[3])<1e-20 and abs(corrected_stats[5])<1e-20
                    corrected_transfer_records.append(corrected_stats.copy())
            _,prediction=project(observed,returned)
            projection_records.append(prediction.copy())
            np.testing.assert_allclose(prediction[0],prediction[1],rtol=2e-11,atol=1e-23)
            # Store only response-source/field arrays, never electron density samples.
            mapped_history.append(cj.copy())
            previous=P;Mprevious=M
            assert abs(stats[2]-stats[0]-stats[1])<1e-12
            assert abs(stats[4])<1e-12 and stats[5]<1e-12
            if n==2:
                frozen=observed
                command(a,'ELECTRIC_AUDIT_E',14)
                raw=(a.directory/'salmonpy-electric-audit.bin').read_bytes()
                derivatives=np.frombuffer(raw,offset=24,count=2,dtype=np.float64)
                direction=np.ascontiguousarray(np.frombuffer(raw,offset=72,count=E.size,dtype=np.float64).reshape(shape))
                _,predicted=project(observed,direction)
                print('Electric native diagnostics:',np.frombuffer(raw,offset=72+E.size*8,dtype=np.float64).tolist(),flush=True)
                print('Electric derivative, projection and direct potential:',derivatives.tolist(),predicted.tolist(),flush=True)
                assert abs(predicted[0]-predicted[1])<1e-10,predicted
                electric_errors=[abs(float(v)-predicted[0]) for v in derivatives]
                assert max(electric_errors)<2e-8,(derivatives,predicted)
                command(a,'ORBITAL_AUDIT_E',11)
                magnetic=np.fromfile(a.directory/'salmonpy-orbital-audit.bin',dtype=np.float64)
                magnetic_errors=magnetic[1:3].tolist();assert max(magnetic_errors)<2e-8
                for x,y in zip(frozen,density(a)):np.testing.assert_array_equal(x,y)
        background=np.zeros(shape);total=np.empty(shape);drive=np.empty(shape);selfE=np.empty(shape);coupling=np.empty(6)
        assert lib.mv_self(address(counts),address(h),address(Pinitial),address(previous),address(background),
                           address(total),address(drive),address(selfE),address(coupling))==0
        assert coupling[4]==0 and abs(coupling[3])<1e-12
        if field is None:
            stage(a,drive);stage(b,background);stage(wrong,total)
        else:
            # Explicit electric return probe, not a self-consistent coupled step.
            # Hartree remains active; compare the same input independently.
            stage(a,returned);stage(b,returned);stage(wrong,background)
        corrected=step(a,4);control=step(b,4);uncorrected=step(wrong,4)
        np.testing.assert_array_equal(corrected,control)
        for x,y in zip(density(a),density(b)):np.testing.assert_array_equal(x,y)
        # Difference is verification only; no physics postprocessing in Python.
        assert not np.array_equal(corrected,uncorrected),'tested return field produced no detectable response'
    if field is not None:field.close()
    after={str(p.relative_to(bundle/'data_for_restart')):hashlib.sha256(p.read_bytes()).hexdigest() for p in (bundle/'data_for_restart').rglob('*') if p.is_file()}
    assert gs_before==after
    report=dict(schema='salmonpy.molecular-variational-validation/1',steps=steps,dt=dt,
      executable_sha256=validation['executable_sha256'],analysis_sha256=librecord['sha256'],GS_recomputed=False,
      GS_copied=False,GS_bytes_unchanged=True,Hartree_retained=True,
      electric_hamiltonian_derivative_errors=electric_errors,magnetic_hamiltonian_derivative_errors=magnetic_errors,
      work_columns=['electric','magnetic','combined','Faraday_magnetic','magnetic_work_residual','div_curl_residual'],
      work=samples,coupling_columns=['self_energy','interaction_functional','functional_derivative',
      'functional_derivative_residual','field_cancellation_error','self_Gauss_residual'],coupling=coupling,
      corrected_matches_independent_control=True,uncorrected_differs=field_context is None,
      returned_field_changes_response=field_context is not None,
      returned_field_propagation_bit_identical=field_context is not None,
      transfer_columns=['fine_work_Ha','FDTD_work_Ha','work_difference',
        'continuity_residual','net_charge_change','electric_work','polarization_field_pairing'],
      transfer=transfer_records,returned_potential_predictions=projection_records,
      corrected_transfer_columns=['FDTD_work_Ha','molecular_drive_work_Ha','self_energy_change_Ha',
        'work_balance_residual_Ha','continuity_residual','pullback_work_residual_Ha'],
      corrected_transfer=corrected_transfer_records,
      FDTD_light_updates=30 if field_context is not None else 0,
      light_substeps=10 if field_context is not None else None,
      scope='spinless PZ C2H2; variational E/H bound current; no real-material convergence or radiative-width claim')
    def encode(x):return x.tolist() if isinstance(x,np.ndarray) else x
    (root/'summary.json').write_text(json.dumps(report,indent=2,default=encode)+'\n', encoding='utf-8')
    print(json.dumps(report,indent=2,default=encode),flush=True)



def build_analysis(output):
    root=Path(__file__).resolve().parents[1]
    out=Path(output).resolve();out.mkdir(exist_ok=False)
    sources=['native/near_field_coupling.f90','native/grid_field.f90','native/grid_response.f90','native/self_coulomb.f90','native/molecular_source_transfer.f90','tests/native/molecular_variational.f90'];objects=[]
    with (out/'build.log').open('w', encoding='utf-8') as log:
     for source_dir in ('native','tests/native'):
      subprocess.run([sys.executable,str(root/'tools/check_forbidden_eigensolvers.py'),'--source-root',str(root/source_dir)],check=True,stdout=log)
     for i,rel in enumerate(sources):
      obj=out/f'{i}.o';objects.append(str(obj));subprocess.run(['gfortran','-O2','-fPIC','-J'+str(out),'-I'+str(out),'-c',str(root/rel),'-o',str(obj)],check=True,stdout=log,stderr=subprocess.STDOUT)
     subprocess.run([sys.executable,str(root/'tools/check_forbidden_eigensolvers.py'),'--object-tree',str(out)],check=True,stdout=log)
     lib=out/('analysis.dylib' if sys.platform=='darwin' else 'analysis.so');subprocess.run(['gfortran',('-dynamiclib' if sys.platform=='darwin' else '-shared'),*objects,'-o',str(lib)],check=True,stdout=log,stderr=subprocess.STDOUT)
    (out/'build.json').write_text(json.dumps({'library':str(lib),'sha256':hashlib.sha256(lib.read_bytes()).hexdigest(),'sources':{s:hashlib.sha256((root/s).read_bytes()).hexdigest() for s in sources}},indent=2)+'\n', encoding='utf-8')

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--build-analysis':
        build_analysis(sys.argv[2]);sys.exit(0)
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('executable','record','bundle','analysis','output'):p.add_argument(name)
    p.add_argument('--fdtd-runtime',type=Path)
    a=p.parse_args()
    if a.fdtd_runtime is None:
        run(a.executable,a.record,a.bundle,a.analysis,a.output)
    else:
        from mpi4py import MPI
        from salmonpy.distributed import ParallelPlan,SolverGroup,ParallelContext
        from salmonpy.examples.molecular_fdtd_mpi_response import abort_on_error
        world=MPI.COMM_WORLD
        if world.size!=2:raise ValueError('two outer MPI ranks required')
        plan=ParallelPlan((SolverGroup('field',(0,),role='field'),SolverGroup('source',(1,),point_ids=(10,))))
        with ParallelContext.create(world,plan) as context,abort_on_error(world):
            if world.rank==0:run(a.executable,a.record,a.bundle,a.analysis,a.output,context,a.fdtd_runtime)
            world.Barrier()
