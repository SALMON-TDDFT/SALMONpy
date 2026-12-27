"""Manual real-SALMON check of the public feedback API; no new GS is computed."""
import argparse
import hashlib
import json
import shutil
import uuid
from pathlib import Path
import numpy as np
try:
 from .isolated_worker_driver import IsolatedWorker
 from .test_isolated_reference import section
except ImportError:
 from isolated_worker_driver import IsolatedWorker
 from test_isolated_reference import section


def run(a,context):
 from salmonpy.near_field import GridFieldSeries,MolecularFieldTransfer
 from salmonpy.coupled import NativeEHField,MolecularFeedbackStepper
 from salmonpy.stepping import StepTarget,StepRecoveryError
 from salmonpy.fdtd import FDTD,PlaneWave,Boundaries
 from salmonpy.geometry import Grid,Geometry
 from salmonpy.fields import AcosPulse
 from salmonpy.field_input import FieldPacket,FieldValue
 from salmonpy.isolated_tddft import _write_grid_packet
 root=a.output.resolve();root.mkdir(exist_ok=False);bundle=a.bundle.resolve();dt=.003;substeps=10;steps=3;warm=1200
 receipt=json.loads(a.record.read_text(encoding='utf-8'));assert hashlib.sha256(a.executable.read_bytes()).hexdigest()==receipt['executable_sha256']
 gs_before={str(p.relative_to(bundle/'data_for_restart')):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (bundle/'data_for_restart').rglob('*') if p.is_file()}
 counts=np.array(a.fine_counts,dtype=int);spacing=np.full(3,2.);origin_f=-.5*counts*spacing
 Eorigin=np.tile(origin_f+.5*spacing,(3,1))+np.diag(.5*spacing)
 origins=np.stack((Eorigin,Eorigin+.5*spacing-np.diag(spacing)))
 shape=(*reversed(tuple(counts)),3);zero=np.zeros(shape);frames=np.zeros((steps+2,*shape));position=(.37,-.59,.41)
 fine=GridFieldSeries(origins,spacing,np.arange(steps+2)*dt,frames,frames,molecule_position=position)
 grid=Grid((40,)*3,(2.5,)*3)
 calculation=FDTD(Geometry(grid),(),dt/substeps,warm+steps*substeps,boundaries=Boundaries(),
     source=PlaneWave(AcosPulse(.3,.5,1.),0,grid.coordinates[0][9]))
 field=NativeEHField(context,calculation,a.runtime,root/'field',points={10:(20,)*3},grid=(1,1,1))
 transfer=None
 try:
  transfer=MolecularFieldTransfer.from_field(field,fine,start=(11,11,11),cells=(16,16,16),dt=dt,
      optical_steps=substeps,magnetic=not a.electric_only)
  rows=transfer.field_indices
  if not a.resume:
   for _ in range(warm):field.advance_edges(rows,np.zeros((len(rows),3)))
  _,H0=transfer.pull_fields(field.component_fields(rows))
  initial=GridFieldSeries(origins,spacing,np.arange(steps+2)*dt,frames,np.broadcast_to(H0,frames.shape).copy(),molecule_position=position)
  text=section((bundle/'input.inp').read_text(encoding='utf-8'),'emfield'," ae_shape1='none'\n ae_shape2='none'\n num_dipole_source=0")
  text=section(text,'analysis',' out_rt_energy_step=1')
  def prepare(name):
   folder=root/name;folder.mkdir()
   for asset in ('C_rps.dat','H_rps.dat','data_for_restart'):
    (folder/asset).symlink_to(bundle/asset,target_is_directory=asset=='data_for_restart')
   (folder/'restart').symlink_to(bundle/'data_for_restart',target_is_directory=True)
   initial.write(folder/'salmonpy-near-eh.dat');return folder
  def read(w):
   code=w.control('DENSITY_E');assert code[0]==8 and code[1]==0
   file=w.directory/'salmonpy-charge-samples.bin';raw=file.read_bytes();file.unlink()
   head=np.frombuffer(raw[:16],dtype=np.int32);assert head[2]==w.steps
   data=np.frombuffer(raw,offset=16,dtype=np.float64).reshape(int(head[3]),5)
   P=fine.charge_polarization(data[:,:3],data[:,3],volume_elements=data[:,4]);M=None
   if not a.electric_only:
    code=w.control('ORBITAL_E');assert code[0]==10 and code[1]==0
    file=w.directory/'salmonpy-orbital-response.bin';raw=file.read_bytes();file.unlink()
    assert np.frombuffer(raw[:24],dtype=np.int32)[2]==w.steps
    M=np.ascontiguousarray(np.frombuffer(raw,offset=192,dtype=np.float64).reshape(shape))
   return P,M
  def advance(w,E,Hl,Hr,n):
   window=GridFieldSeries(origins,spacing,[0.,dt],np.stack((E,E)),np.stack((Hl,Hr)),molecule_position=position)
   _write_grid_packet(w.directory/'salmonpy-grid-frames.bin',window,n,dt)
   code=w.control('GRID_E');assert code[0]==9 and code[1]==0
   return w.step_fields(FieldPacket(E=FieldValue([0.,0.,0.],time=n*dt,position=(0.,0.,0.),unit='E:au')))
  class Disk:
   def __init__(self,worker):self.worker=worker
   @property
   def step_index(self):return self.worker.steps
   @property
   def identity(self):return dict(executable_sha256=receipt['executable_sha256'],input=text,
       GS=gs_before,dt=dt,capacity=steps,worker_mode='E3M',counts=counts.tolist())
   def save(self,folder):
    w=self.worker;reply=w.control('SAVE_E');assert reply[0:2]==(6,0) and reply[2]==w.steps
    file=w.directory/'isolated-state.bin';shutil.copyfile(file,folder/file.name);file.unlink()
    for f in w.directory.glob('*.data'):shutil.copyfile(f,folder/f.name)
    (folder/'wrapper.json').write_text(json.dumps(dict(step=w.steps,dipoles=w.dipoles.tolist())), encoding='utf-8')
   def stage(self,folder):
    backend=self;data=json.loads((folder/'wrapper.json').read_text(encoding='utf-8'))
    w=IsolatedWorker(a.executable,prepare('loaded-'+uuid.uuid4().hex),text,dt=dt,capacity=steps,timeout=90.,worker_mode='E3M')
    try:
     shutil.copyfile(folder/'isolated-state.bin',w.directory/'isolated-state.bin')
     reply=w.control('LOAD_E');assert reply==(7,0,data['step'],0),reply
     (w.directory/'isolated-state.bin').unlink()
     for f in folder.glob('*.data'):shutil.copyfile(f,w.directory/f.name)
     reply=w.control('RELEASE_E');assert reply==(3,0,data['step'],0),reply
     w.steps=data['step'];w.time=w.steps*dt;w.dipoles=np.array(data['dipoles'])
    except BaseException:w.close();raise
    class Candidate:
     step_index=data['step']
     retired=None
     def commit(self):self.retired=backend.worker;backend.worker=w
     def discard(self):w.close()
     def finish(self):self.retired.close()
    return Candidate()
  history=[];failed=None;retry_verified=False;restored_updates=None
  w=IsolatedWorker(a.executable,prepare('molecule'),text,dt=dt,capacity=steps,timeout=90.,worker_mode='E3M')
  control=IsolatedWorker(a.executable,prepare('independent'),text,dt=dt,capacity=steps,timeout=90.,worker_mode='E3M')
  disk=Disk(w);independent_disk=Disk(control)
  try:
   target=StepTarget('real-molecule',disk,lambda:disk.worker.capture(),
       lambda token:disk.worker.restore(token),lambda token:disk.worker.release())
   stepper=MolecularFeedbackStepper(field,transfer,sources=lambda:read(disk.worker),
       advance=lambda E,Hl,Hr,n:advance(disk.worker,E,Hl,Hr,n),material_target=target,
       checkpoint_backends={'molecule':disk})
   if a.resume:
    from unittest.mock import patch
    original_call=field._call
    def no_field_updates(fn,*args):
     if getattr(fn,'__name__','') in ('sp_eh_step','sp_eh_step_owned','sp_eh_step_edges','sp_eh_step_checked'):
      raise AssertionError('restore must not advance a field')
     return original_call(fn,*args)
    with patch.object(field,'_call',side_effect=no_field_updates), \
         patch.object(IsolatedWorker,'step_fields',side_effect=AssertionError('restore must not replay electrons')):
     history=stepper.restore_checkpoint(a.resume)
     candidate=independent_disk.stage(a.resume/'rank-0'/'molecule');candidate.commit();candidate.finish()
    restored_updates=disk.worker.control('PROBE_E')[3];assert restored_updates==0
    assert field.step_index==warm+stepper.step_index*substeps
    assert hashlib.sha256(transfer.source_current().tobytes()).hexdigest()==history[-1]['source_sha256']
    assert hashlib.sha256(stepper.injected_polarization.tobytes()).hexdigest()==history[-1]['P_endpoint_sha256']
    assert hashlib.sha256(stepper.injected_magnetization.tobytes()).hexdigest()==history[-1]['M_endpoint_sha256']
   start_step=stepper.step_index
   for n in range(start_step,steps):
    w=disk.worker;control=independent_disk.worker
    start_fields=field.component_fields(rows).copy();start_sources=read(w)
    start_data={p.name:p.read_bytes() for p in w.directory.glob('*.data')}
    def hook(candidate):
     nonlocal failed,retry_verified
     if n!=0:return
     interval=candidate['interval'];P,M=read(w)
     fingerprint=(interval.E.copy(),interval.H_left.copy(),interval.H_right.copy(),
                  candidate['observations'].copy(),P.copy(),np.zeros(shape) if M is None else M.copy(),
                  field.component_fields(rows).copy())
     if a.retry and failed is None:
      failed=fingerprint;raise RuntimeError('explicit handled candidate failure')
     if failed is not None and not retry_verified:
      for x,y in zip(fingerprint,failed):np.testing.assert_array_equal(x,y)
      retry_verified=True
    if a.retry and n==0:
     try:stepper.step(after_trial=hook)
     except StepRecoveryError as error:assert error.original_preserved
     else:raise AssertionError('expected handled candidate failure')
     assert stepper.step_index==0 and w.steps==0 and field.step_index==warm
     np.testing.assert_array_equal(field.component_fields(rows),start_fields)
     P,M=read(w);np.testing.assert_array_equal(P,start_sources[0])
     if M is not None:np.testing.assert_array_equal(M,start_sources[1])
     assert {p.name:p.read_bytes() for p in w.directory.glob('*.data')}==start_data
    result=stepper.step(after_trial=hook);interval=result['interval']
    expected=advance(control,interval.E,interval.H_left,interval.H_right,n+1)
    np.testing.assert_array_equal(result['observations'],expected)
    p0,m0=read(w);p1,m1=read(control);np.testing.assert_array_equal(p0,p1)
    if m0 is not None:np.testing.assert_array_equal(m0,m1)
    current=transfer.source_current()
    record=dict(electronic_step=n+1,optical_start_step=result['optical_start_step'],optical_end_step=result['optical_end_step'],
      trials=len(result['trials']),converged=result['converged'],defect=result['polarization_defect'].tolist(),
      magnetic_defect=result['magnetization_defect'].tolist(),work=interval.work.tolist(),
      diagnostics=interval.diagnostics.tolist(),work_gap=result['work_gap'].tolist(),response=result['observations'].tolist(),
      field_sha256=hashlib.sha256(field.component_fields(rows).tobytes()).hexdigest(),
      source_sha256=hashlib.sha256(current.tobytes()).hexdigest(),
      P_endpoint_sha256=hashlib.sha256(stepper.injected_polarization.tobytes()).hexdigest(),
      M_endpoint_sha256=hashlib.sha256(stepper.injected_magnetization.tobytes()).hexdigest())
    history.append(record)
    if a.stop_after and n+1==a.stop_after:
     if not a.checkpoint:raise ValueError('--stop-after requires --checkpoint')
     stepper.save_checkpoint(a.checkpoint,history=history)
     break
   # The validation driver must flush real append streams before byte checks;
   # merely receiving an observable reply does not flush Fortran output units.
   for client in (disk.worker,independent_disk.worker):client.capture();client.release()
   finished=stepper.step_index
   final_updates=disk.worker.control('PROBE_E')[3]
   assert field.step_index==warm+finished*substeps and disk.worker.steps==finished
  finally:
   disk.worker.close();independent_disk.worker.close()
 finally:
  if transfer is not None:transfer.close()
  field.close()
 gs_after={str(p.relative_to(bundle/'data_for_restart')):hashlib.sha256(p.read_bytes()).hexdigest()
           for p in (bundle/'data_for_restart').rglob('*') if p.is_file()}
 assert gs_before==gs_after
 report=dict(schema='salmonpy.public-molecular-feedback/1',accepted=history,retry_verified=retry_verified,
             fine_counts=counts.tolist(),GS_recomputed=False,GS_copied=False,GS_bytes_unchanged=True,
             public_api=True,direct_restored=bool(a.resume),completed_steps=finished,
             worker_updates=final_updates,updates_at_restore=restored_updates,
             independent_physical_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in independent_disk.worker.directory.glob('*.data')},
             field_physical_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in field.directory.glob('*.data')},
             physical_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in disk.worker.directory.glob('*.data')},
             backend='callbacks over real SALMON worker',magnetic=not a.electric_only)
 (root/'summary.json').write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8');print(json.dumps(report,indent=2),flush=True)


def main():
 from mpi4py import MPI
 from salmonpy.distributed import ParallelPlan,SolverGroup,ParallelContext
 from salmonpy.examples.molecular_fdtd_mpi_response import abort_on_error
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('executable','record','bundle','runtime','output'):p.add_argument(name,type=Path)
 p.add_argument('--retry',action='store_true');p.add_argument('--electric-only',action='store_true')
 p.add_argument('--fine-counts',nargs=3,type=int,default=(16,16,16))
 p.add_argument('--checkpoint',type=Path);p.add_argument('--resume',type=Path);p.add_argument('--stop-after',type=int)
 a=p.parse_args()
 world=MPI.COMM_WORLD
 if world.size!=2:raise ValueError('two outer ranks required')
 plan=ParallelPlan((SolverGroup('field',(0,),role='field'),SolverGroup('source',(1,),point_ids=(10,))))
 with ParallelContext.create(world,plan) as context,abort_on_error(world):
  if world.rank==0:run(a,context)
  world.Barrier()

if __name__=='__main__':main()
