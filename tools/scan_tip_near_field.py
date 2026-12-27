"""Explicit rounded-tip near-field grid study; prepare never starts a solver.

run: launch with two MPI ranks (one field, one passive point owner). No GS is
created or read. compare: Fortran interpolates paired Yee E/H and computes RMS.
This is a field-grid diagnostic, not molecular-response convergence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time


def plan(smoothing=False,*,counts=(33,49,65),dt=.04,steps=3000):
    import math
    if len(counts)<2 or any(type(n) is not int or n<3 for n in counts) or any(a>=b for a,b in zip(counts,counts[1:])):
        raise ValueError("provide at least two strictly increasing grid counts")
    if not math.isfinite(dt) or dt<=0 or type(steps) is not int or steps<1:
        raise ValueError("positive finite dt and positive integer steps required")
    return dict(schema='salmonpy.tip-grid-study/1', starts_calculation=False,
        scope='rounded ellipsoidal tip; not triangular bow tie or molecular response convergence',
        smoothing=bool(smoothing),
        units=dict(length='bohr',time='au',E='E:au',H='H:au'),
        molecule_position_bohr=[48.37,.59,.41], source_polarization=[1.,0.,0.],
        tip=dict(size_bohr=[192.,128.,128.],center_bohr=[-96.,0.,0.]),
        ld=dict(plasma_frequency=.3,strength=[1.],resonance=[0.],damping=[.01]),
        pulse=dict(amplitude=1.e-4,omega=.1,duration=60.),
        dt=dt,steps=steps,stride=10,
        cases=[dict(counts=[n]*3,spacing_bohr=[1024./(n-1)]*3,
                    source_position_bohr=-192.,physical_node_span_bohr=1024.) for n in counts],
        caveats=['PML is eight cells; its physical thickness varies with grid spacing',
                 'staircased curved surfaces may converge nonmonotonically',
                 'vacuum controls required; no asymptotic order or physical accuracy guaranteed'])


def calculation(settings,index,vacuum=False):
    from salmonpy.fdtd import FDTD,PlaneWave
    from salmonpy.fields import AcosPulse
    from salmonpy.geometry import Grid,Geometry,Shape
    from salmonpy.ld import LorentzDrude
    from salmonpy.subpixel import SubpixelSmoothing
    case=settings['cases'][index];tip=settings['tip']
    grid=Grid(tuple(case['counts']),tuple(case['spacing_bohr']))
    shapes=() if vacuum else (Shape('ellipsoid',tip['size_bohr'],tip['center_bohr']),)
    return FDTD(Geometry(grid,shapes),() if vacuum else (LorentzDrude(**settings['ld']),),settings['dt'],settings['steps'],
        source=PlaneWave(AcosPulse(**settings['pulse'],polarization=(1.,0.,0.)),2,case['source_position_bohr']),
        observations=(tuple(settings['molecule_position_bohr']),),observation_stride=settings['stride'],
        smoothing=SubpixelSmoothing() if settings.get('smoothing',False) and not vacuum else None)


def local_plan(a):
    from salmonpy.geometry import plan_local_grid
    from salmonpy.ld import _positive
    import math
    coarse=list(a.coarse)
    if len(coarse)==1:coarse*=3
    if len(coarse)!=3:raise ValueError('--coarse requires one value or x y z')
    reference=None
    if a.reference_plan is not None:
        previous=json.loads(a.reference_plan.read_text(encoding='utf-8'))
        if not 0<=a.reference_case<len(previous['cases']):raise ValueError('reference case outside prepared case list')
        reference=previous['cases'][a.reference_case]['local_grid']
    if a.fine_spacing is not None:spacings=a.fine_spacing
    elif a.fine is not None:spacings=[[h]*3 for h in a.fine]
    elif reference is not None:spacings=[reference['fine_spacing_requested']]
    else:spacings=[[8.]*3,[4.]*3]
    settings=plan(counts=[33,65],dt=a.dt,steps=a.steps)
    settings['scope']='coordinate-grid rounded tip; periodic transverse directions; not an isolated-tip or molecular-convergence certificate'
    settings['source_kind']='explicit electric-current sheet; forward vacuum calibration; emits both ways'
    settings['fine_bounds']=[list(a.fine_lower),list(a.fine_upper)]
    settings['source_position_bohr']=a.source_position
    settings['coarse_spacing_bohr']=coarse
    settings['pml_thickness_bohr']=_positive(a.pml_thickness,'pml_thickness')
    settings['cases']=[]
    for spacing in spacings:
        mesh=plan_local_grid([[-512.]*3,[512.]*3],settings['fine_bounds'],fine_spacing=spacing,
                             coarse_spacing=coarse,max_growth=a.growth,reference_grid=reference)
        cells=math.prod(mesh['cell_counts'])
        uniform=math.prod(math.ceil(1024./h) for h in spacing)
        settings['cases'].append(dict(counts=mesh['cell_counts'],spacing_bohr=list(spacing),
            local_grid=mesh,cell_count=cells,uniform_fine_cell_count=uniform,cell_fraction=cells/uniform))
    settings['caveats']=['coordinate planes extend beyond the fine box; not block AMR',
        'include the curved tip and field probe in the fine region',
        'electric sheet source emits upstream as well; use vacuum controls',
        'periodic transverse directions describe an array; boundary and fine-region widths require convergence checks',
        'without a reference, changing coarse spacing can also shift fine coordinates']
    return settings


def local_calculation(settings,index,vacuum=False):
    from salmonpy.fdtd import FDTD,PlaneWave,CurrentSource,Boundaries
    from salmonpy.fields import AcosPulse
    from salmonpy.geometry import Grid,Geometry,Shape
    from salmonpy.ld import LorentzDrude
    grid=Grid.from_local_plan(settings['cases'][index]['local_grid'])
    pulse=PlaneWave(AcosPulse(**settings['pulse'],polarization=(1.,0.,0.)),2,settings['source_position_bohr'])
    source=CurrentSource.from_plane_wave(grid,pulse,dt=settings['dt'],steps=settings['steps'])
    tip=settings['tip'];shapes=() if vacuum else (Shape('ellipsoid',tip['size_bohr'],tip['center_bohr']),)
    return FDTD(Geometry(grid,shapes),() if vacuum else (LorentzDrude(**settings['ld']),),
        settings['dt'],settings['steps'],source=source,
        observations=(tuple(settings['molecule_position_bohr']),),
        boundaries=Boundaries(('periodic','periodic','periodic','periodic','pml','pml')),
        pml_thickness=((0,0),(0,0),(settings['pml_thickness_bohr'],)*2))


def run_local(a):
    import numpy as np
    from salmonpy import _material_handles
    from salmonpy.memory import process_memory
    _material_handles._library_path=lambda:a.kernels
    comm=None
    if a.grid:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    root=comm is None or comm.rank==0
    settings=json.loads(a.plan.read_text(encoding='utf-8'))
    if not 0<=a.case<len(settings['cases']):raise ValueError('case index outside prepared grid list')
    error=None
    if root:
        try:a.output.mkdir(parents=True,exist_ok=False)
        except Exception as exc:error=str(exc)
    if comm is not None:error=comm.bcast(error,root=0)
    if error:raise OSError(error)
    start=time.perf_counter();calc=local_calculation(settings,a.case,a.vacuum)
    position=np.array(settings['molecule_position_bohr'])
    offsets=np.array([[i,j,k] for i in (-4.,0.,4.) for j in (-4.,0.,4.) for k in (-4.,0.,4.)])
    values=[];times=[]
    with calc.new_state(comm=comm,grid=None if comm is None else tuple(a.grid)) as state:
        initialization_seconds=time.perf_counter()-start
        local_bytes=state.numerical_state_bytes
        def sample():
            result=state.sample_fields(position+offsets if root else None)
            if root:values.append(np.stack((result['E'],result['H'])));times.append(state.step_number*calc.dt)
        sample();stop=settings['steps'] if a.stop_after is None else a.stop_after
        if not 1<=stop<=settings['steps']:raise ValueError('stop-after must be within prepared step count')
        begin=time.perf_counter()
        for _ in range(stop):
            state.step()
            if state.step_number%settings['stride']==0:sample()
            if root and state.step_number%max(1,stop//20)==0:
                print('field step',state.step_number,'/',stop,'time_au',state.step_number*calc.dt,flush=True)
        seconds=time.perf_counter()-begin;rss,basis=process_memory()
        resources=dict(numerical_state_bytes=local_bytes,peak_rss_bytes=rss,measurement=basis)
        resources=[resources] if comm is None else comm.gather(resources,root=0)
        if a.checkpoint:state.save_checkpoint(a.output/'field-checkpoint')
        if root:
            fields=np.array(values);origin=position-4.
            np.savez(a.output/'patch.npz',times=times,origin=origin,spacing=[4.]*3,
                E=fields[:,0].reshape(len(times),3,3,3,3),H=fields[:,1].reshape(len(times),3,3,3,3),
                molecule_position=position,probe_offsets=offsets)
            record=dict(plan=settings,case=a.case,vacuum=a.vacuum,field_steps=state.step_number,
                runtime_sha256=hashlib.sha256(a.kernels.read_bytes()).hexdigest(),
                plan_sha256=hashlib.sha256(a.plan.read_bytes()).hexdigest(),
                patch_sha256=hashlib.sha256((a.output/'patch.npz').read_bytes()).hexdigest(),
                tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                resources=resources,initialization_seconds=initialization_seconds,elapsed_seconds=seconds,
                field_sample_origins='collocated Fortran interpolation at fixed physical positions',GS_accessed=False,molecular_evolutions=0)
            write_json(a.output/'record.json',record);print(json.dumps(record['resources']),flush=True)


def write_json(path,value):
    with path.open('x', encoding='utf-8') as f:json.dump(value,f,indent=2);f.write('\n')


def run(a):
    # MPI and solver imports occur only for explicit execution.
    import numpy as np
    from salmonpy.examples.molecular_fdtd_mpi_response import abort_on_error
    from mpi4py import MPI
    from salmonpy.coupled import NativeEHField
    from salmonpy.distributed import ParallelPlan,SolverGroup,ParallelContext
    from salmonpy.geometry import Grid
    world=MPI.COMM_WORLD
    if world.size!=2:raise ValueError('run requires exactly two ranks: field + passive point owner')
    settings=json.loads(a.plan.read_text(encoding='utf-8'))
    if not 0<=a.case<len(settings['cases']):raise ValueError('case index outside prepared grid list')
    case=settings['cases'][a.case]
    if settings.get('smoothing',False):
        if a.kernels is None:raise ValueError('smoothed run requires an explicit --kernels library')
        from salmonpy import _material_handles
        _material_handles._library_path=lambda:a.kernels
    root=a.output.resolve()
    error=None
    if world.rank==0:
        try:root.mkdir(parents=True,exist_ok=False)
        except OSError as exc:error=str(exc)
    error=world.bcast(error,root=0)
    if error:raise OSError(error)
    parallel=ParallelPlan((SolverGroup('field',(0,),role='field'),SolverGroup('passive',(1,),point_ids=(10,))))
    start=time.perf_counter()
    try:
        with ParallelContext.create(world,parallel) as context,abort_on_error(world):
            if world.rank==0:
                grid=Grid(tuple(case['counts']),tuple(case['spacing_bohr']))
                calc=calculation(settings,a.case,a.vacuum)
                # Passive macro point lies in vacuum, away from tip and source.
                address=tuple(int(np.argmin(abs(x-p))) for x,p in zip(grid.coordinates,(64.,128.,0.)))
                field=NativeEHField(context,calc,a.runtime,root/'field',points={10:address},grid=(1,1,1),execution_mode='performance')
                try:
                    smoothing_applied=(field.directory/'salmonpy-subpixel.dat').is_file()
                    if settings.get('smoothing',False) and not a.vacuum and not smoothing_applied:
                        raise RuntimeError('study requested smoothing but material profile was not applied')
                    layout=field.component_field_geometry();origins=np.asarray(layout['origin']);h=np.asarray(layout['spacing'])
                    position=np.asarray(settings['molecule_position_bohr'])
                    # The same 8-bohr molecular-sized probe box on every grid.
                    lo=np.min(np.floor((position-4.-origins)/h),axis=(0,1)).astype(int)-1
                    hi=np.max(np.ceil((position+4.-origins)/h),axis=(0,1)).astype(int)+1
                    if np.any(lo<0) or np.any(hi>=grid.counts):raise ValueError('probe patch outside grid')
                    z,y,x=np.meshgrid(np.arange(lo[2],hi[2]+1),np.arange(lo[1],hi[1]+1),np.arange(lo[0],hi[0]+1),indexing='ij')
                    indices=np.column_stack((x.ravel(),y.ravel(),z.ravel())).astype(np.int32)
                    frames=[];times=[]
                    def sample():
                        values=field.component_fields(indices)
                        frames.append(values.reshape(2,*x.shape,3));times.append(field.step_index*settings['dt'])
                    sample()
                    for _ in range(settings['steps']):
                        field.advance(np.zeros((1,3)))
                        if field.step_index%settings['stride']==0:sample()
                    data=np.asarray(frames)
                    np.savez(root/'patch.npz',times=times,origin=origins+lo*h,spacing=h,E=data[:,0],H=data[:,1],
                             molecule_position=position,probe_offsets=np.array([[i,j,k] for i in (-4.,0.,4.) for j in (-4.,0.,4.) for k in (-4.,0.,4.)]))
                    record=json.loads(a.runtime.read_text(encoding='utf-8'))
                    write_json(root/'record.json',dict(plan=settings,case=a.case,vacuum=a.vacuum,
                        elapsed_seconds=time.perf_counter()-start,field_steps=field.step_index,
                        runtime_sha256=record['sha256'],runtime_build_record=str(a.runtime.resolve()),plan_sha256=hashlib.sha256(a.plan.read_bytes()).hexdigest(),
                        patch_sha256=hashlib.sha256((root/'patch.npz').read_bytes()).hexdigest(),
                        field_sample_origins='paired Yee components; H averaged across half-step brackets',
                        smoothing_applied=smoothing_applied,smoothing_reference_omega=calc.smoothing_reference,
                        kernel_sha256=hashlib.sha256(a.kernels.read_bytes()).hexdigest() if a.kernels else None,
                        molecular_evolutions=0,GS_accessed=False,tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
                finally:field.close()
    except BaseException:
        import sys,traceback
        traceback.print_exc();sys.stderr.flush()
        world.Abort(1)
        raise


def compare(a):
    import ctypes as c
    import numpy as np
    from salmonpy import _material_handles
    from salmonpy.near_field import GridFieldSeries
    # Explicit unchanged-library selection; normal checksum validation is retained.
    _material_handles._library_path=lambda:a.kernels
    api=_material_handles.default_sbe_api();lib=api.library
    metric=lib.sp_convergence_waveforms
    metric.argtypes=[c.c_int,c.c_void_p,c.c_void_p,c.c_double,c.c_double,c.c_void_p,c.c_void_p];metric.restype=c.c_int
    difference=lib.sp_grid_difference
    difference.argtypes=[c.c_int,c.c_void_p,c.c_void_p,c.c_void_p];difference.restype=c.c_int
    def delta(total,ref):
        total=np.ascontiguousarray(total);ref=np.ascontiguousarray(ref);out=np.empty_like(total)
        if difference(out.size,total.ctypes.data,ref.ctypes.data,out.ctypes.data):raise ValueError('Fortran field subtraction failed')
        return out
    def metrics(coarse,fine):
        coarse=np.ascontiguousarray(coarse);fine=np.ascontiguousarray(fine);stats=np.empty(4);accepted=c.c_int()
        if metric(fine.size,coarse.ctypes.data,fine.ctypes.data,0.,a.rtol,stats.ctypes.data,c.byref(accepted)):
            raise ValueError('Fortran field comparison failed')
        return dict(zip(('absolute_rms','relative_rms','reference_rms','maximum_absolute'),map(float,stats)),within_requested_rms=bool(accepted.value))
    records=[];samples=[];common=None;runtime=None
    settings=json.loads((a.root/'tip-0/record.json').read_text(encoding='utf-8'))['plan']
    for case in range(len(settings['cases'])):
        pair=[]
        for kind in ('tip','vacuum'):
            folder=a.root/f'{kind}-{case}';record=json.loads((folder/'record.json').read_text(encoding='utf-8'))
            if record['case']!=case or record['vacuum']!=(kind=='vacuum'):raise ValueError('case/control mismatch')
            key=(record['plan_sha256'],record['field_steps'])
            if common is None:common=key;runtime=record['runtime_sha256']
            if common!=key or runtime!=record['runtime_sha256']:raise ValueError('different plan/time/runtime')
            path=folder/'patch.npz'
            if hashlib.sha256(path.read_bytes()).hexdigest()!=record['patch_sha256']:raise ValueError('patch checksum mismatch')
            with np.load(path,allow_pickle=False) as d:
                series=GridFieldSeries(d['origin'],d['spacing'],d['times'],d['E'],d['H'],molecule_position=d['molecule_position'])
                points=d['probe_offsets'].copy()
                fields=[series.fields(points,step_index=n) for n in range(len(series.times))]
                pair.append(np.asarray(fields).transpose(1,0,2,3))
                if records and not np.array_equal(points,records[0]['points']):raise ValueError('probe positions differ')
            records.append(dict(points=points,record=record))
        samples.append(dict(total=pair[0],vacuum=pair[1],scattered=delta(pair[0],pair[1])))
    rows=[]
    pairs=[(i,i+1) for i in range(len(samples)-1)]
    pairs += [(i,j) for i in range(len(samples)) for j in range(i+2,len(samples))]
    for coarse,fine in pairs:
        row=dict(coarse=coarse,fine=fine)
        for kind in ('total','vacuum','scattered'):
            row[kind]={name:metrics(samples[coarse][kind][q],samples[fine][kind][q]) for q,name in enumerate(('E','H'))}
        rows.append(row)
    report=dict(schema='salmonpy.tip-grid-comparison/1',rtol=a.rtol,rows=rows,
        scope=settings['scope'],physical_convergence_certified=False,
        numerical_methods='existing Fortran Yee interpolation, field subtraction and scaled RMS; no new numerical kernel',
        kernel_sha256=hashlib.sha256(a.kernels.read_bytes()).hexdigest(),
        tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        runs=[x['record'] for x in records])
    write_json(a.output,report)
    print(json.dumps(rows,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('output',type=Path);prep.add_argument('--smoothing',action='store_true')
    prep.add_argument('--counts',type=int,nargs='+',default=[33,49,65],help='increasing cubic grid node counts; physical box span stays fixed')
    prep.add_argument('--dt',type=float,default=.04);prep.add_argument('--steps',type=int,default=3000)
    r=sub.add_parser('run');r.add_argument('plan',type=Path);r.add_argument('output',type=Path)
    r.add_argument('--case',type=int,required=True);r.add_argument('--runtime',type=Path,required=True);r.add_argument('--vacuum',action='store_true');r.add_argument('--kernels',type=Path)
    q=sub.add_parser('compare');q.add_argument('root',type=Path);q.add_argument('output',type=Path);q.add_argument('--kernels',type=Path,required=True);q.add_argument('--rtol',type=float,default=.05)
    lp=sub.add_parser('prepare-local');lp.add_argument('output',type=Path)
    fine_options=lp.add_mutually_exclusive_group()
    fine_options.add_argument('--fine',type=float,nargs='+',help='isotropic fine-width levels')
    fine_options.add_argument('--fine-spacing',type=float,nargs=3,action='append',metavar=('X','Y','Z'),help='fine widths by axis; repeat for several cases')
    lp.add_argument('--coarse',type=float,nargs='+',default=[32.],help='one isotropic width or x y z widths')
    lp.add_argument('--reference-plan',type=Path,help='prepared study JSON whose fine coordinates are retained')
    lp.add_argument('--reference-case',type=int,default=0)
    lp.add_argument('--pml-thickness',type=float,default=128.,help='physical z-PML thickness in bohr')
    lp.add_argument('--fine-lower',type=float,nargs=3,default=[-208.,-80.,-80.])
    lp.add_argument('--fine-upper',type=float,nargs=3,default=[80.,80.,80.])
    lp.add_argument('--growth',type=float,default=1.15);lp.add_argument('--source-position',type=float,default=-192.)
    lp.add_argument('--dt',type=float,default=.01);lp.add_argument('--steps',type=int,default=12000)
    lr=sub.add_parser('run-local');lr.add_argument('plan',type=Path);lr.add_argument('output',type=Path)
    lr.add_argument('--case',type=int,required=True);lr.add_argument('--kernels',type=Path,required=True)
    lr.add_argument('--vacuum',action='store_true');lr.add_argument('--grid',type=int,nargs=3)
    lr.add_argument('--stop-after',type=int);lr.add_argument('--checkpoint',action='store_true')
    a=p.parse_args()
    if a.mode=='prepare-local':write_json(a.output,local_plan(a))
    elif a.mode=='run-local':
        if a.grid:
            from mpi4py import MPI
            from salmonpy.examples.molecular_fdtd_mpi_response import abort_on_error
            with abort_on_error(MPI.COMM_WORLD):run_local(a)
        else:run_local(a)
    elif a.mode=='prepare':
        settings=plan(a.smoothing,counts=a.counts,dt=a.dt,steps=a.steps)
        for index in range(len(settings['cases'])):calculation(settings,index)
        write_json(a.output,settings)
    elif a.mode=='run':run(a)
    else:compare(a)


if __name__=='__main__':main()
