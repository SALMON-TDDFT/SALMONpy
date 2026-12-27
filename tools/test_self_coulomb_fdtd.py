"""Manual vacuum/PML self-field check. No molecules or GS; never required physics CI."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np


def build(output):
    root=Path(__file__).resolve().parents[1];output=output.resolve();output.mkdir(exist_ok=False)
    checker=root/'tools/check_forbidden_eigensolvers.py'
    sources=[root/'native/self_coulomb.f90',root/'tests/native/self_coulomb_vacuum.f90']
    with (output/'build.log').open('w', encoding='utf-8') as log:
        def call(argv):subprocess.run(argv,cwd=output,check=True,stdout=log,stderr=subprocess.STDOUT)
        for directory in (root/'native',root/'tests/native'):
            call([sys.executable,str(checker),'--source-root',str(directory)])
        objects=[]
        for i,source in enumerate(sources):
            obj=output/f'{i}.o';objects.append(str(obj))
            call(['gfortran','-std=f2008','-O2','-fPIC','-J'+str(output),'-I'+str(output),'-c',str(source),'-o',str(obj)])
        call([sys.executable,str(checker),'--object-tree',str(output)])
        library=output/('analysis.dylib' if sys.platform=='darwin' else 'analysis.so')
        call(['gfortran','-dynamiclib' if sys.platform=='darwin' else '-shared',*objects,'-o',str(library)])
    (output/'build.json').write_text(json.dumps({'library':str(library),'sha256':hashlib.sha256(library.read_bytes()).hexdigest(),
        'sources':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}},indent=2)+'\n', encoding='utf-8')


def run(a):
    from mpi4py import MPI
    from salmonpy.distributed import ParallelPlan,SolverGroup,ParallelContext
    from salmonpy.coupled import NativeEHField
    from salmonpy.fdtd import FDTD,PlaneWave,Boundaries
    from salmonpy.geometry import Grid,Geometry
    from salmonpy.fields import AcosPulse
    from salmonpy.examples.molecular_fdtd_mpi_response import abort_on_error
    world=MPI.COMM_WORLD
    if world.size!=2:raise ValueError('one FDTD rank plus one point-owner bookkeeping rank required')
    plan=ParallelPlan((SolverGroup('field',(0,),role='field'),SolverGroup('source',(1,),point_ids=(10,))))
    with ParallelContext.create(world,plan) as context,abort_on_error(world):
        if world.rank==0:
            start=time.perf_counter();a.output.mkdir(exist_ok=False)
            record=json.loads(a.analysis.read_text(encoding='utf-8'));libpath=Path(record['library'])
            if hashlib.sha256(libpath.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('analysis checksum mismatch')
            lib=c.CDLL(str(libpath));ptr=c.c_void_p
            lib.sc_prepare.argtypes=[c.c_int,c.c_int,c.c_double,c.c_double,c.c_double,ptr,ptr,ptr,c.c_int]
            lib.sc_analyse.argtypes=[c.c_int,ptr,ptr,ptr]
            indices=np.empty((3,343),dtype=np.int32,order='F')
            currents=np.empty((3,343,a.steps),order='F');expected=np.empty((3,343,a.steps+1),order='F')
            if lib.sc_prepare(a.box,a.steps,a.dt,a.ramp,.001,indices.ctypes.data,currents.ctypes.data,expected.ctypes.data,int(a.shifted)):raise RuntimeError('source preparation failed')
            grid=Grid((a.box,)*3,(1.,)*3)
            calculation=FDTD(Geometry(grid),(),a.dt,a.steps,boundaries=Boundaries(),
                source=PlaneWave(AcosPulse(0.,.1,4.),0,grid.coordinates[0][9]))
            field=NativeEHField(context,calculation,a.runtime,a.output/'field',points={10:(a.box//2,)*3},grid=(1,1,1))
            observed=np.empty_like(expected,order='F');rows=np.ascontiguousarray(indices.T)
            try:
                geometry=field.electric_edge_geometry()
                observed[:,:,0]=field.electric_edges(rows).T
                for l in range(a.steps):
                    field.advance_edges(rows,np.ascontiguousarray(currents[:,:,l].T))
                    observed[:,:,l+1]=field.electric_edges(rows).T
            finally:field.close()
            stats=np.empty(7)
            if lib.sc_analyse(a.steps,observed.ctypes.data,expected.ctypes.data,stats.ctypes.data):raise RuntimeError('analysis failed')
            if a.shifted:
                lib.sc_shifted_work.argtypes=[c.c_int,ptr,c.c_double,c.c_double,c.c_double,ptr]
                work=np.empty(4)
                if lib.sc_shifted_work(a.steps,observed.ctypes.data,a.dt,a.ramp,.001,work.ctypes.data):
                    raise RuntimeError('off-grid work analysis failed')
            names=('late_residual_rms' ,'late_residual_relative_self','late_residual_max','self_field_rms','final_residual_rms','late_divergence_residual','late_start_step')
            result=dict(zip(names,map(float,stats)))
            if a.shifted:
                result.update(zip(('fine_work_Ha','FDTD_work_Ha','work_difference_Ha','max_step_work_difference_Ha'),map(float,work)))
            result.update(box=a.box,spacing_bohr=1.,dt=a.dt,steps=a.steps,ramp_duration_au=a.ramp,
                final_time_au=a.steps*a.dt,runtime_sha256=json.loads(a.runtime.read_text(encoding='utf-8'))['sha256'],
                E_component_origins=geometry['origin'].tolist(),field_indices=indices.T.tolist(),
                seconds=time.perf_counter()-start,scope='vacuum static limit after smooth polarization ramp; not a radiative-lifetime validation',
                source_mapping='local face(i,j,k) -> global zero-based(box//2-4)+[i,j,k]',GS_collected=False,offgrid_source=a.shifted)
            np.savez(a.output/'history.npz',field=observed,self_field=expected)
            (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n', encoding='utf-8')
            print(json.dumps({k:result[k] for k in names},indent=2),flush=True)
        world.Barrier()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    q=sub.add_parser('build');q.add_argument('output',type=Path)
    q=sub.add_parser('run')
    for name in ('runtime','analysis','output'):q.add_argument(name,type=Path)
    q.add_argument('--box',type=int,default=40);q.add_argument('--steps',type=int,default=1600)
    q.add_argument('--shifted',action='store_true',help='off-grid compact fine source and volume-adjoint work check')
    q.add_argument('--dt',type=float,default=.0025);q.add_argument('--ramp',type=float,default=2.)
    a=p.parse_args();build(a.output) if a.mode=='build' else run(a)
