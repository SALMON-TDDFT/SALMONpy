"""Local-grid nanostructure/molecule demonstration with structure-mediated molecular feedback.

Explicit stages: prepare (no evolution), incident, illuminate, feedback, radiate, render.
The molecular radiation source uses the electric-dipole approximation. Vacuum-reference subtraction removes the whole direct
vacuum self field (including its transverse part), retaining structure return.
"""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from molecular_demo_input import read_json,prepare_input,read_configuration,apply_runtime,verify_molecule_input,material_model,checked_record,write_json


def prepare(a):
    return prepare_input(a.input,a.output)


def calculation(cfg,vacuum=False,illumination=True):
    from salmonpy.geometry import Grid,Geometry,Shape
    from salmonpy.fdtd import FDTD,CurrentSource,PlaneWave,Boundaries
    from salmonpy.fields import AcosPulse
    grid=Grid.from_local_plan(cfg['local_grid']);n=(cfg['electron_steps']+1)*cfg['optical_steps']
    pulse=dict(cfg['pulse'])
    if vacuum or not illumination:pulse['amplitude']=0.
    source=CurrentSource.from_plane_wave(grid,PlaneWave(AcosPulse(**pulse),cfg['source_axis'],cfg['source_position']),
        dt=cfg['dt_light'],steps=n)
    shapes=() if vacuum else tuple(Shape(**shape) for shape in cfg['geometry'])
    materials=() if vacuum else tuple(material_model(m) for m in cfg['materials'])
    return FDTD(Geometry(grid,shapes),materials,cfg['dt_light'],n,source=source,
        boundaries=Boundaries(tuple(cfg['boundaries']['faces'])),pml_thickness=cfg['boundaries']['pml_thickness'],
        observations=(tuple(cfg['molecule_position']),))


class LiveField:
    """Private demo transaction; clone/restore never propagates a time step."""
    def __init__(self,state):
        self.state=state;self.local=state._local;self.lib=self.local._lib;self.handle=c.c_void_p()
        fn=self.lib.sp_grid_session_clone;fn.argtypes=[c.c_void_p,c.c_void_p];fn.restype=c.c_int
        self.local._check(fn(self.local._handle,c.byref(self.handle)))
        self.step=state.step_number;self.local_lengths=[len(v) for v in self.local._histories]
        self.global_lengths=[len(v) for v in state._global_histories]
    def restore(self):
        fn=self.lib.sp_grid_session_assign;fn.argtypes=[c.c_void_p]*7;fn.restype=c.c_int
        self.local._check(fn(self.local._handle,self.handle,*(v.ctypes.data for v in self.local._buffers),self.local._fields.ctypes.data))
        self.local.step_number=self.step
        for history,size in zip(self.local._histories,self.local_lengths):del history[size:]
        for history,size in zip(self.state._global_histories,self.global_lengths):del history[size:]
    def close(self):
        if self.handle:self.local._check(self.lib.sp_grid_session_close(c.byref(self.handle)))


def advance(state,current,*,execution_mode):
    """Outer transaction owns rollback; field reads always query Fortran state."""
    if execution_mode=='checked':
        state.step(current=current);return
    local=state._local;fn=local._lib.sp_grid_session_step_current_fast
    fn.argtypes=[c.c_void_p,c.c_double,c.c_int64]+[c.c_void_p]*5;fn.restype=c.c_int
    sample=float(local.calculation.source.samples[local.step_number])
    local._check(fn(local._handle,sample,current.size,current.ctypes.data,*(v.ctypes.data for v in local._buffers)))
    local.step_number+=1;local._record();state._record()


def samples(state,points):
    return state.sample_fields(points if state.rank==0 else None)


def near_geometry(cfg):
    origin=np.asarray(cfg['near']['origin']);spacing=np.asarray(cfg['near']['spacing']);counts=cfg['near']['counts']
    z,y,x=np.meshgrid(np.arange(counts[2]),np.arange(counts[1]),np.arange(counts[0]),indexing='ij')
    points=np.column_stack((x.ravel(),y.ravel(),z.ravel()))*spacing+origin
    return origin,spacing,tuple(z.shape),points


def plane_geometry(cfg):
    centers=[.5*(np.asarray(v[1:])+v[:-1]) for v in cfg['local_grid']['coordinates']]
    plane=cfg['plane'];u,v=plane['axes'];normal=plane['normal_axis']
    selected=[np.flatnonzero((centers[axis]>=bounds[0])&(centers[axis]<=bounds[1]))
              for axis,bounds in zip((u,v),plane['bounds'])]
    if any(len(indices)<2 for indices in selected):raise ValueError('observation plane needs two cells in each direction')
    uu,vv=np.meshgrid(centers[u][selected[0]],centers[v][selected[1]])
    points=np.empty((uu.size,3));points[:,u]=uu.ravel();points[:,v]=vv.ravel();points[:,normal]=plane['normal_position']
    faces=[np.asarray(a) for a in cfg['local_grid']['coordinates']]
    return points,uu.shape,dict(u=centers[u][selected[0]],v=centers[v][selected[1]],normal=plane['normal_position'],
        axes=plane['axes'],u_edges=faces[u][selected[0][0]:selected[0][-1]+2],v_edges=faces[v][selected[1][0]:selected[1][-1]+2],
        grid_marker_u=centers[u][selected[0]],grid_marker_v=faces[v][selected[1]])


def save_plane(folder,frames,steps,geometry,cfg,**extra):
    np.savez(folder/'plane.npz',E=np.asarray(frames),steps=steps,times=np.asarray(steps)*cfg['dt_light'],**geometry,**extra)


FIELD_CHECKPOINT_SCHEMA='salmonpy.molecular-demo-field-checkpoint/1'


def read_field_checkpoint(directory,output,stage,source_sha256):
    """Read-only validation; the solver validates its own nested checkpoint."""
    directory=Path(directory).resolve(strict=True)
    record=json.loads((directory/'checkpoint.json').read_text(encoding='utf-8'))
    if record.get('schema')!=FIELD_CHECKPOINT_SCHEMA or record.get('stage')!=stage:
        raise ValueError('checkpoint stage or format differs')
    if record.get('configuration_sha256')!=configuration_sha256(output):
        raise ValueError('checkpoint belongs to a different prepared configuration')
    if record.get('source_sha256')!=source_sha256:
        raise ValueError('radiation dipole history differs')
    if type(record.get('field_step')) is not int or record['field_step']<1:
        raise ValueError('accepted field step required')
    if set(record.get('files',{}))!={'field/checkpoint.json','loop.npz'}:
        raise ValueError('invalid field checkpoint inventory')
    for name,digest in record['files'].items():
        path=directory/name
        if path.is_symlink() or not path.is_file() or _sha256(path)!=digest:
            raise ValueError('field checkpoint checksum differs: '+name)
    return directory,record


def save_field_checkpoint(comm,dest,output,stage,field,loop,source_sha256,elapsed):
    import shutil,tempfile
    dest=Path(dest).absolute();temporary=None;error=None
    if comm.rank==0:
        try:
            if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
            dest.parent.mkdir(parents=True,exist_ok=True)
            temporary=tempfile.mkdtemp(prefix='.'+dest.name+'.partial-',dir=dest.parent)
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    temporary,error=comm.bcast((temporary,error),root=0)
    if error:raise ValueError(error)
    temporary=Path(temporary)
    try:
        field.save_checkpoint(temporary/'field')
        if comm.rank==0:
            try:
                np.savez(temporary/'loop.npz',**loop)
                write_json(temporary/'checkpoint.json',dict(schema=FIELD_CHECKPOINT_SCHEMA,
                    stage=stage,field_step=field.step_number,
                    configuration_sha256=configuration_sha256(output),source_sha256=source_sha256,
                    elapsed_seconds=elapsed,restart_method='direct state load; no replay',
                    files={name:_sha256(temporary/name) for name in ('field/checkpoint.json','loop.npz')}))
                temporary.rename(dest)
            except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        error=comm.bcast(error,root=0)
        if error:raise ValueError(error)
    except BaseException:
        if comm.rank==0:shutil.rmtree(temporary,ignore_errors=True)
        raise


def field_stage(a,comm,cfg,stage):
    """Direct FDTD restart and accepted output history for illumination/radiation."""
    from salmonpy.fdtd import MPIFDTDState
    q=cfg['optical_steps'];nt=(cfg['electron_steps']+1)*q
    stop=getattr(a,'stop_after',None);dest=getattr(a,'checkpoint',None)
    resume=getattr(a,'resume',None);folder=a.output/stage
    source_path=a.output/'molecule/observations.npz'
    source_sha=None;restart=None;error=None
    if comm.rank==0:
        try:
            if (stop is None)!=(dest is None):raise ValueError('--stop-after and --checkpoint must be given together')
            if stop is not None and not 1<=stop<nt:raise ValueError('stop step must lie inside the field range')
            if folder.exists():raise FileExistsError(folder)
            if dest is not None and (Path(dest).exists() or Path(dest).is_symlink()):raise FileExistsError(dest)
            if stage=='radiate':source_sha=_sha256(source_path)
            if resume is not None:
                restart=read_field_checkpoint(resume,a.output,stage,source_sha)
                n=restart[1]['field_step']
                if n>=nt or (stop is not None and stop<=n):raise ValueError('stop step must follow the restored step')
            folder.mkdir()
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    error,restart,source_sha=comm.bcast((error,restart,source_sha),root=0)
    if error:raise ValueError(error)
    reference=stage=='incident'
    if reference:
        near=np.asarray([cfg['molecule_position']],dtype=float)
        shape=(1,)
    else:
        origin,spacing,shape,near=near_geometry(cfg)
        plane,pshape,pgeometry=plane_geometry(cfg)
    frames=[];fields=[];steps=[];first=1;elapsed=0.
    if restart is not None:
        first=restart[1]['field_step']+1;elapsed=restart[1]['elapsed_seconds']
        if comm.rank==0:
            with np.load(restart[0]/'loop.npz',allow_pickle=False) as saved:
                frames=list(saved['frames']);fields=list(saved['fields']);steps=list(saved['steps'])
    trajectory=None
    if stage=='radiate':
        if comm.rank==0:
            with np.load(source_path,allow_pickle=False) as saved:trajectory=saved['injected_dipole'].copy()
        trajectory=comm.bcast(trajectory,root=0)
    start=time.monotonic()
    # Keep the driven sheet. vacuum=True is reserved for source-off self fields.
    model=calculation(dict(cfg,geometry=[],materials=[]) if reference else cfg,illumination=stage!='radiate')
    with MPIFDTDState(model,comm=comm,grid=tuple(cfg['field_grid'])) as field:
        if restart is not None:
            field.restore_checkpoint(restart[0]/'field')
            if field.step_number!=first-1:raise ValueError('restored field step differs from manifest')
        backup=LiveField(field)
        zero=field.dipole_current(cfg['molecule_position'],[0]*3,[0]*3,dt=cfg['dt_electron'])
        if stage!='radiate' and restart is None:
            initial=samples(field,near)
            if comm.rank==0:fields.append(np.stack((initial['E'],initial['H'])).reshape(2,*shape,3))
        current=zero
        try:
            for k in range(first,nt+1):
                if stage=='radiate' and k>q and (k==first or (k-q-1)%q==0):
                    n=(k-q-1)//q
                    current=field.dipole_current(cfg['molecule_position'],trajectory[n],trajectory[n+1],dt=cfg['dt_electron'])
                advance(field,current,execution_mode=cfg['execution_mode'])
                if stage!='radiate' and k%q==0:
                    data=samples(field,near)
                    if comm.rank==0:fields.append(np.stack((data['E'],data['H'])).reshape(2,*shape,3))
                if not reference and k>=q and ((k-q)%cfg['frame_stride']==0 or k==nt):
                    data=samples(field,plane)
                    if comm.rank==0:frames.append(data['E'].reshape(*pshape,3));steps.append(k)
                if k%cfg['observations']['log_every_field_steps']==0 and comm.rank==0:
                    print(stage,k,'/',nt,'elapsed',round(elapsed+time.monotonic()-start,1),flush=True)
                if k==stop:
                    loop=dict(frames=np.asarray(frames),fields=np.asarray(fields),steps=np.asarray(steps))
                    save_field_checkpoint(comm,dest,a.output,stage,field,loop,source_sha,elapsed+time.monotonic()-start)
                    return
        except BaseException:backup.restore();raise
        finally:backup.close()
        if comm.rank==0:
            if reference:
                trace=np.asarray(fields)[:,0,0,:]
                np.save(folder/'E.npy',trace)
                write_json(folder/'record.json',incident_record(folder,cfg,trace))
                return
            if stage=='illuminate':
                data=np.asarray(fields)
                np.savez(folder/'molecular-fields.npz',E=data[:,0],H=data[:,1],origin=origin,spacing=spacing,
                    molecule_position=cfg['molecule_position'],dt=cfg['dt_electron'])
            save_plane(folder,frames,steps,pgeometry,cfg)
            record=dict(independent=True,field_steps=field.step_number,
                elapsed_seconds=elapsed+time.monotonic()-start,ranks=comm.size,threads_per_rank=a.threads_per_rank,
                resumed_from_field_step=None if restart is None else first-1,advanced_field_steps=nt-first+1)
            if stage=='radiate':record['source']='accepted molecular dipole history; no electronic replay'
            write_json(folder/'record.json',record)


def incident(a,comm,cfg):
    return field_stage(a,comm,cfg,'incident')


def incident_record(folder,cfg,trace):
    """Project onto the specified linear polarization at the actual probe."""
    if trace.shape!=(cfg['electron_steps']+2,3) or trace.dtype.kind!='f' or not np.isfinite(trace).all():
        raise ValueError('incomplete or invalid incident trace')
    # Fixed component order, independent of the BLAS reduction implementation.
    x,y,z=cfg['pulse']['polarization']
    peak=float(np.max(np.abs(trace[:,0]*x+trace[:,1]*y+trace[:,2]*z)))
    scale=abs(cfg['pulse']['amplitude'])
    if not np.isfinite(scale) or scale==0:raise ValueError('incident source must be on')
    if not np.isfinite(peak) or peak<=0:raise ValueError('no usable incident field at the probe')
    keys=('local_grid','boundaries','dt_light','dt_electron','optical_steps','electron_steps',
          'pulse','source_axis','source_position','molecule_position','execution_mode')
    payload=json.dumps({key:cfg[key] for key in keys},sort_keys=True,allow_nan=False).encode()
    return dict(kind='driven-vacuum',reference_input_sha256=hashlib.sha256(payload).hexdigest(),
                trace_sha256=_sha256(folder/'E.npy'),peak_au=peak,dt_au=cfg['dt_electron'],
                position_bohr=cfg['molecule_position'],polarization=cfg['pulse']['polarization'],
                source_amplitude_au=cfg['pulse']['amplitude'],peak_over_source=peak/scale)


def require_incident(output,cfg,comm):
    from salmonpy.preparation import incident_preflight
    error=None
    if comm.rank==0:
        try:
            folder=output/'incident'
            plan=incident_preflight(cfg['boundaries']['faces'],cfg['source_axis'])
            if cfg['pulse']['amplitude'] and (not plan['transverse_periodic'] or folder.exists()):
                record=read_json(folder/'record.json')
                if record!=incident_record(folder,cfg,np.load(folder/'E.npy',allow_pickle=False)):
                    raise ValueError('changed incident reference or configuration')
        except Exception as exc:error=f'Run the matched incident stage before feedback: {exc}'
    error=comm.bcast(error,root=0)
    if error:raise ValueError(error)


def illuminate(a,comm,cfg):
    return field_stage(a,comm,cfg,'illuminate')


def read_density(worker):
    if hasattr(worker, 'density_samples'):
        return worker.density_samples()
    reply=worker.control('DENSITY_E')
    if reply[:2]!=(8,0):raise RuntimeError('density query rejected')
    path=worker.directory/'salmonpy-charge-samples.bin';raw=path.read_bytes();path.unlink()
    header=np.frombuffer(raw[:16],dtype=np.int32)
    if header[2]!=worker.steps:raise ValueError('density clock differs')
    return np.frombuffer(raw,offset=16,dtype=np.float64).reshape(int(header[3]),5).copy()


def make_worker(a,cfg,name):
    from isolated_worker_driver import IsolatedWorker
    from salmonpy.near_field import GridFieldSeries
    from salmonpy.isolated_tddft import load_isolated_runtime
    runtime=load_isolated_runtime(a.worker,a.validation)
    if json.loads(runtime.validation).get('grid_stream',{}).get('resident_frames')!=3:
        raise ValueError('bounded three-frame grid worker required for feedback')
    folder=prepare_molecule_directory(a,cfg,name)
    return IsolatedWorker(a.worker,folder,(a.bundle/cfg['molecule']['input_file']).read_text(encoding='utf-8'),dt=cfg['dt_electron'],capacity=cfg['electron_steps'],
        timeout=a.worker_timeout,worker_mode='E3M',threads=a.threads_per_rank)


def prepare_molecule_directory(a,cfg,name):
    from salmonpy.near_field import GridFieldSeries
    molecule=cfg['molecule'];verify_molecule_input(molecule,a.bundle)
    folder=a.output/name;folder.mkdir()
    target=folder/molecule['input_file'];target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text((a.bundle/molecule['input_file']).read_text(encoding='utf-8'), encoding='utf-8')
    for asset in molecule['assets']:
        target=folder/asset;target.parent.mkdir(parents=True,exist_ok=True)
        source=(a.bundle/asset).resolve(strict=True)
        target.symlink_to(source,target_is_directory=source.is_dir())
    if molecule['restart_alias']!=molecule['restart_directory']:
        target=folder/molecule['restart_alias'];target.parent.mkdir(parents=True,exist_ok=True)
        target.symlink_to((a.bundle/molecule['restart_directory']).resolve(strict=True),target_is_directory=True)
    origin,spacing,shape,_=near_geometry(cfg);zero=np.zeros((3,*shape,3))
    GridFieldSeries(origin,spacing,np.arange(3)*cfg['dt_electron'],zero,zero,molecule_position=cfg['molecule_position']).write(
        folder/'salmonpy-near-eh.dat',streaming=True)
    return folder


def drive(worker,cfg,old,new,n):
    from salmonpy.near_field import GridFieldSeries
    from salmonpy.isolated_tddft import _write_grid_packet
    from salmonpy.field_input import FieldPacket,FieldValue
    origin,spacing,shape,_=near_geometry(cfg);dt=cfg['dt_electron']
    window=GridFieldSeries(origin,spacing,[0.,dt],np.stack((old['E'],new['E'])).reshape(2,*shape,3),
        np.stack((old['H'],new['H'])).reshape(2,*shape,3),molecule_position=cfg['molecule_position'],time_origin=n*dt)
    if hasattr(worker, 'step_grid_field'):
        return worker.step_grid_field(window,step_index=n)
    _write_grid_packet(worker.directory/'salmonpy-grid-frames.bin',window,n,dt)
    if worker.control('GRID_E')[:2]!=(9,0):raise RuntimeError('spatial field input rejected')
    return worker.step_fields(FieldPacket(E=FieldValue([0.,0.,0.],time=n*dt,position=(0,0,0),unit='E:au')))


def difference(total,vacuum):
    from salmonpy.near_field import _kernel
    result={};fn=_kernel('sp_grid_difference')
    for key in ('E','H'):
        out=np.empty_like(total[key]);code=fn(out.size,total[key].ctypes.data,vacuum[key].ctypes.data,out.ctypes.data)
        if code:raise ValueError('nonfinite returned field')
        result[key]=out
    return result


def predict_fields(history,lib):
    result={};fn=lib.sp_grid_predict_fields
    fn.argtypes=[c.c_int,c.c_int,c.c_void_p,c.c_void_p];fn.restype=c.c_int
    for key in ('E','H'):
        values=np.ascontiguousarray([frame[key] for frame in history[-3:]])
        out=np.empty_like(values[0])
        if fn(len(out),len(values),values.ctypes.data,out.ctypes.data):raise ValueError('field prediction failed')
        result[key]=out
    return result


CHECKPOINT_SCHEMA='salmonpy.molecular-feedback-demo-checkpoint/1'
_CHECKPOINT_PARTS=('total/checkpoint.json','reference/checkpoint.json','molecule/manifest.json','loop.npz')


def _sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):digest.update(block)
    return digest.hexdigest()


def configuration_sha256(output):
    return _sha256(Path(output)/'configuration.json')


def read_feedback_checkpoint(directory,output):
    """Verify the outer manifest of a saved feedback interval; no state is changed."""
    directory=Path(directory).resolve(strict=True)
    record=json.loads((directory/'checkpoint.json').read_text(encoding='utf-8'))
    if record.get('schema')!=CHECKPOINT_SCHEMA:raise ValueError('unsupported feedback checkpoint format')
    if record.get('configuration_sha256')!=configuration_sha256(output):
        raise ValueError('feedback checkpoint belongs to a different prepared configuration')
    if set(record.get('files',{}))!=set(_CHECKPOINT_PARTS):raise ValueError('invalid feedback checkpoint inventory')
    for name,digest in record['files'].items():
        path=directory/name
        if path.is_symlink() or not path.is_file() or _sha256(path)!=digest:
            raise ValueError('feedback checkpoint checksum differs: '+name)
    step=record.get('electron_step')
    if type(step) is not int or step<1:raise ValueError('accepted electronic step required')
    return directory,record


def _save_feedback_checkpoint(comm,dest,cfg,output,n,total,reference,worker,loop,elapsed):
    """Collective save of both FDTD groups, the molecule and the rank-0 loop state."""
    import shutil,tempfile
    dest=Path(dest).absolute();stage=None;error=None
    if comm.rank==0:
        try:
            if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
            dest.parent.mkdir(parents=True,exist_ok=True)
            stage=tempfile.mkdtemp(prefix='.'+dest.name+'.partial-',dir=dest.parent)
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    stage,error=comm.bcast((stage,error),root=0)
    if error:raise ValueError(error)
    stage=Path(stage)
    try:
        total.save_checkpoint(stage/'total');reference.save_checkpoint(stage/'reference')
        if comm.rank==0:
            try:
                worker.save_direct(stage/'molecule')
                np.savez(stage/'loop.npz',**loop)
                write_json(stage/'checkpoint.json',dict(schema=CHECKPOINT_SCHEMA,
                    configuration_sha256=configuration_sha256(output),electron_step=n,
                    field_step=total.step_number,reference_step=reference.step_number,molecular_step=worker.step_index,
                    field_grid=list(cfg['field_grid']),molecular_decomposition=list(cfg['molecular_decomposition']),
                    elapsed_seconds=elapsed,restart_method='direct state load; no replay',
                    files={name:_sha256(stage/name) for name in _CHECKPOINT_PARTS}))
                stage.rename(dest)
            except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        error=comm.bcast(error,root=0)
        if error:raise ValueError(error)
    except BaseException:
        if comm.rank==0:shutil.rmtree(stage,ignore_errors=True)
        raise
    return dest


def feedback(a,comm,cfg,*,worker_factory=make_worker,compare_oneway=False,worker_name='feedback-worker'):
    from contextlib import ExitStack
    from salmonpy.fdtd import MPIFDTDState
    folder=a.output/'combined';mol=a.output/'molecule'
    stop_after=getattr(a,'stop_after',None);save_to=getattr(a,'checkpoint',None);resume=getattr(a,'resume',None)
    nsteps=cfg['electron_steps']
    if (stop_after is None)!=(save_to is None):raise ValueError('--stop-after and --checkpoint must be given together')
    if (stop_after is not None or resume is not None) and compare_oneway:raise ValueError('checkpointing excludes the one-way control worker')
    if stop_after is not None and not (type(stop_after) is int and 1<=stop_after<nsteps):raise ValueError('stop step must lie inside the electronic range')
    error=None;restart=None
    if comm.rank==0:
        try:
            for path in (folder,mol):
                if path.exists():raise FileExistsError(path)
            if save_to is not None and (Path(save_to).exists() or Path(save_to).is_symlink()):raise FileExistsError(save_to)
            restart=read_feedback_checkpoint(resume,a.output) if resume is not None else None
            if restart is not None and stop_after is not None and stop_after<=restart[1]['electron_step']:
                raise ValueError('stop step must follow the restored step')
        except Exception as exc:error=f'{type(exc).__name__}: {exc}';restart=None
    error,restart=comm.bcast((error,restart),root=0)
    if error:raise ValueError(error)
    _,_,shape,near=near_geometry(cfg);plane,pshape,pgeometry=plane_geometry(cfg)
    q=cfg['optical_steps'];dt=cfg['dt_electron'];start=time.monotonic()
    observation_stride=cfg['frame_stride']//q
    if observation_stride<1 or cfg['frame_stride']%q:raise ValueError('frame stride must be a positive multiple of optical steps')
    frames=[];frame_steps=[];dipoles=[];oneway=[];numbers=[];densities=[];density_steps=[];returned=[];prediction_errors=[];vacuum_planes=[];retry_verified=False
    first_step=1
    with ExitStack() as stack:
        total=stack.enter_context(MPIFDTDState(calculation(cfg),comm=comm,grid=tuple(cfg['field_grid'])))
        reference=stack.enter_context(MPIFDTDState(calculation(cfg,True),comm=comm,grid=tuple(cfg['field_grid'])))
        worker=control=None
        if restart is not None:
            directory,record=restart;first_step=record['electron_step']+1
            total.restore_checkpoint(directory/'total');reference.restore_checkpoint(directory/'reference')
            if (total.step_number,reference.step_number)!=(record['field_step'],record['reference_step']) or total.step_number!=q+q*record['electron_step']:
                raise ValueError('restored field steps differ from the checkpoint')
            if comm.rank==0:
                worker=stack.enter_context(worker_factory(a,cfg,worker_name))
                worker.restore_direct(directory/'molecule')
                if worker.step_index!=record['electron_step']:raise ValueError('restored molecular step differs')
                with np.load(directory/'loop.npz') as saved:restored={key:saved[key].copy() for key in saved.files}
                positions=restored['positions'];volumes=restored['volumes'];q0=restored['q0']
                frames=list(restored['frames']);frame_steps=restored['frame_steps'].tolist()
                vacuum_planes=list(restored['vacuum_planes']);dipoles=list(restored['dipoles'])
                numbers=restored['numbers'].tolist();densities=list(restored['densities'])
                density_steps=restored['density_steps'].tolist();returned=restored['returned'].tolist()
                prediction_errors=restored['prediction_errors'].tolist();retry_verified=bool(restored['retry_verified'])
                history=[dict(E=e,H=h) for e,h in zip(restored['history_E'],restored['history_H'])]
                base=restored['base'].copy()
                analysis=c.CDLL(checked_record(a.analysis)['library']);density_fn=analysis.demo_density;density_fn.argtypes=[c.c_size_t]+[c.c_void_p]*3
                with np.load(a.output/'illuminate/molecular-fields.npz') as f:
                    externalE=f['E'].copy().reshape(-1,len(near),3);externalH=f['H'].copy().reshape(-1,len(near),3)
                start-=record['elapsed_seconds']
            else:base=None
            base=comm.bcast(base,root=0)
        else:
            zero=total.dipole_current(cfg['molecule_position'],[0]*3,[0]*3,dt=dt)
            for _ in range(q):advance(total,zero,execution_mode=cfg['execution_mode']);advance(reference,zero,execution_mode=cfg['execution_mode'])
            av=samples(total,near);bv=samples(reference,near)
            if comm.rank==0:
                worker=stack.enter_context(worker_factory(a,cfg,worker_name))
                if compare_oneway:
                    control=stack.enter_context(make_worker(a,cfg,'oneway-worker'))
                initial=read_density(worker);positions=initial[:,:3];volumes=initial[:,4];q0=initial[:,3].copy()
                np.testing.assert_allclose(-np.sum(q0*volumes),worker.dipoles[6],rtol=2e-13)
                np.testing.assert_array_equal(initial,read_density(worker))
                base=worker.dipoles[3:6].copy();dipoles.append(base.copy());numbers.append(float(worker.dipoles[6]))
                if control is not None:oneway.append(control.dipoles[3:6].copy())
                densities.append(np.zeros_like(q0));density_steps.append(0)
                analysis=c.CDLL(checked_record(a.analysis)['library']);density_fn=analysis.demo_density;density_fn.argtypes=[c.c_size_t]+[c.c_void_p]*3
                with np.load(a.output/'illuminate/molecular-fields.npz') as f:
                    externalE=f['E'].copy().reshape(-1,len(near),3);externalH=f['H'].copy().reshape(-1,len(near),3)
                history=[difference(av,bv) if cfg['feedback'] else dict(E=externalE[1],H=externalH[1])]
            else:base=None
            base=comm.bcast(base,root=0)
            data=samples(total,plane);vacuum_data=samples(reference,plane)
            if comm.rank==0:
                frames.append(data['E'].reshape(*pshape,3));frame_steps.append(total.step_number)
                vacuum_planes.append(vacuum_data['E'].reshape(*pshape,3))
        for n in range(first_step,nsteps+1):
            inject=n==a.inject_retry_at
            snapshots=[LiveField(total),LiveField(reference)] if inject else []
            token=worker.capture() if inject and comm.rank==0 else None
            if comm.rank==0:
                predicted=predict_fields(history,total._local._lib)
                actual=drive(worker,cfg,history[-1],predicted,n)[3:6].copy()
                if control is not None:
                    old_external=[dict(E=externalE[k],H=externalH[k]) for k in range(max(1,n-2),n+1)]
                    external_pred=predict_fields(old_external,total._local._lib)
                    drive(control,cfg,old_external[-1],external_pred,n)
            else:actual=None
            actual=comm.bcast(actual,root=0)
            current=total.dipole_current(cfg['molecule_position'],base,actual,dt=dt)
            for _ in range(q):advance(total,current,execution_mode=cfg['execution_mode']);advance(reference,current,execution_mode=cfg['execution_mode'])
            av=samples(total,near);bv=samples(reference,near)
            if inject:
                first=av
                for snap in snapshots:snap.restore()
                if comm.rank==0:
                    worker.restore(token)
                    repeated=drive(worker,cfg,history[-1],predicted,n)[3:6].copy()
                    np.testing.assert_array_equal(actual,repeated)
                for _ in range(q):advance(total,current,execution_mode=cfg['execution_mode']);advance(reference,current,execution_mode=cfg['execution_mode'])
                av=samples(total,near);bv=samples(reference,near)
                if comm.rank==0:
                    np.testing.assert_array_equal(first['E'],av['E']);np.testing.assert_array_equal(first['H'],av['H'])
                    worker.release();retry_verified=True
                for snap in snapshots:snap.close()
            if comm.rank==0:
                right=difference(av,bv)
                next_drive=right if cfg['feedback'] else dict(E=externalE[n+1],H=externalH[n+1])
                defect=difference(predicted,next_drive)
                prediction_errors.append(float(np.max(np.abs(defect['E']))))
                history.append(next_drive)
                if len(history)>3:del history[0]
                dipoles.append(actual.copy());numbers.append(float(worker.dipoles[6]))
                if control is not None:oneway.append(control.dipoles[3:6].copy())
                ret=difference(right,dict(E=np.ascontiguousarray(externalE[n+1]),H=np.ascontiguousarray(externalH[n+1])))
                returned.append(float(np.max(np.abs(ret['E']))))
                if n%observation_stride==0 or n==nsteps:
                    sample=read_density(worker);change=np.empty_like(q0);new=np.ascontiguousarray(sample[:,3])
                    if density_fn(len(q0),q0.ctypes.data,new.ctypes.data,change.ctypes.data):raise ValueError('nonfinite density change')
                    densities.append(change);density_steps.append(n)
            base=actual
            if n%observation_stride==0 or n==nsteps:
                data=samples(total,plane);vacuum_data=samples(reference,plane)
                if comm.rank==0:
                    frames.append(data['E'].reshape(*pshape,3));frame_steps.append(total.step_number)
                    vacuum_planes.append(vacuum_data['E'].reshape(*pshape,3))
            if n%cfg['observations']['log_every_electron_steps']==0 and comm.rank==0:print('feedback',n,'/',nsteps,'elapsed',round(time.monotonic()-start,1),'N',numbers[-1],
                'returned E',returned[-1],flush=True)
            if n==stop_after:
                loop=None
                if comm.rank==0:
                    loop=dict(positions=positions,volumes=volumes,q0=q0,frames=np.asarray(frames),frame_steps=np.asarray(frame_steps),
                        vacuum_planes=np.asarray(vacuum_planes),dipoles=np.asarray(dipoles),numbers=np.asarray(numbers),
                        densities=np.asarray(densities),density_steps=np.asarray(density_steps),returned=np.asarray(returned),
                        prediction_errors=np.asarray(prediction_errors),retry_verified=np.asarray(retry_verified),
                        history_E=np.asarray([h['E'] for h in history]),history_H=np.asarray([h['H'] for h in history]),
                        base=np.asarray(base))
                _save_feedback_checkpoint(comm,save_to,cfg,a.output,n,total,reference,worker,loop,time.monotonic()-start)
                if comm.rank==0:print('feedback checkpoint',n,'/',nsteps,'saved',save_to,flush=True)
                return
        if comm.rank==0:
            folder.mkdir();mol.mkdir()
            offset=q*cfg['dt_light'];times=np.arange(nsteps+1)*dt
            np.savez(mol/'observations.npz',dipole=np.asarray(dipoles),electron_number=numbers,times=times,field_time_origin=offset,dt=dt,
                injected_dipole=np.asarray(dipoles),**({'oneway_dipole':np.asarray(oneway)} if control is not None else {}))
            np.savez(mol/'density-change.npz',delta_n=np.asarray(densities),positions=positions,volume_elements=volumes,steps=density_steps,times=np.asarray(density_steps)*dt)
            np.savez(mol/'feedback-history.npz',returned_E_peak=np.asarray(returned),prediction_E_max_abs=np.asarray(prediction_errors))
            save_plane(folder,frames,frame_steps,pgeometry,cfg,vacuum_E=np.asarray(vacuum_planes))
            write_json(folder/'record.json',dict(field_steps=total.step_number,reference_steps=reference.step_number,electron_steps=nsteps,
                elapsed_seconds=time.monotonic()-start,ranks=comm.size,threads_per_rank=a.threads_per_rank,feedback=cfg['feedback'],
                direct_vacuum_self_field_removed=True,vacuum_radiation_reaction_included=False,source='electric charge dipole approximation',
                maximum_returned_E_au=max(returned),maximum_prediction_E_error_au=max(prediction_errors),new_GS_calculations=0,GS_data_copied=False,retry_verified=retry_verified,
                coupling='explicit sequential; past-field quadratic prediction; no within-step iteration',
                resumed_from_electron_step=None if restart is None else restart[1]['electron_step']))
            write_json(mol/'record.json',dict(steps=nsteps,GS_data_copied=False,initial_density_saved=False,feedback=cfg['feedback']))


def radiate(a,comm,cfg):
    from salmonpy.fdtd import MPIFDTDState
    folder=a.output/'radiate'
    if cfg['radiation_control']=='difference':
        if any(getattr(a,key,None) is not None for key in ('stop_after','checkpoint','resume')):
            raise ValueError('difference post-processing has no time evolution to checkpoint')
        if comm.rank==0:
            folder.mkdir()
            from salmonpy.near_field import _kernel
            with np.load(a.output/'illuminate/plane.npz') as old,np.load(a.output/'combined/plane.npz') as new:
                for key in ('times','steps','u','v','normal','axes'):np.testing.assert_array_equal(old[key],new[key])
                background=old['E'].copy();full=new['E'].copy();result=np.empty_like(full)
                if _kernel('sp_grid_difference')(full.size,full.ctypes.data,background.ctypes.data,result.ctypes.data):raise ValueError('field difference failed')
                data={key:new[key].copy() for key in new.files if key not in ('E','vacuum_E')};data['E']=result
            np.savez(folder/'plane.npz',**data)
            write_json(folder/'record.json',dict(independent=False,field_steps=int(data['steps'][-1]),
                source='molecule-present field minus independently computed molecule-free illumination'))
        return
    return field_stage(a,comm,cfg,'radiate')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','incident','illuminate','feedback','radiate','render'));p.add_argument('output',type=Path)
    p.add_argument('--runtime',type=Path,required=True);p.add_argument('--input',type=Path)
    p.add_argument('--render-input',type=Path)
    p.add_argument('--stop-after',type=int,help='accepted step: electronic for feedback, optical for illuminate/radiate')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--resume',type=Path)
    a=p.parse_args()
    if a.stage not in ('illuminate','feedback','radiate') and any(getattr(a,key) is not None for key in ('stop_after','checkpoint','resume')):
        p.error('checkpoint options require an evolution stage')
    if (a.stop_after is None)!=(a.checkpoint is None):p.error('--stop-after and --checkpoint must be given together')
    if a.stage=='prepare' and a.input is None:p.error('prepare requires --input INPUT.json')
    apply_runtime(a,'serial')
    if a.stage=='prepare':prepare(a);return
    cfg=read_configuration(a.output);a.inject_retry_at=cfg['retry_step']
    if a.stage=='render':
        from render_molecular_demo import render
        render(a.output,a.analysis,render_input=a.render_input);return
    from mpi4py import MPI
    comm=MPI.COMM_WORLD
    try:
        if comm.size!=int(np.prod(cfg['field_grid'])):raise ValueError('MPI ranks differ from prepared field grid')
        if a.stage=='feedback':require_incident(a.output,cfg,comm)
        {'incident':incident,'illuminate':illuminate,'feedback':feedback,'radiate':radiate}[a.stage](a,comm,cfg)
    except BaseException:
        import traceback
        traceback.print_exc();comm.Abort(1);raise


if __name__=='__main__':main()
