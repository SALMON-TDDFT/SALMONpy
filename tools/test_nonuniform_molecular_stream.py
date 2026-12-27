"""Manual C2H2 nonuniform FDTD -> molecular E/H stream check; no SCF.

Use --phase save and --phase resume in separate processes. Optional --grid uses
caller-owned MPI field ranks. Add --molecular-build to reserve separate molecular
MPI ranks with --molecular-decomposition (k,orbital,x,y,z). Only the field root
controls the molecule; all numerical work remains in the calculation libraries.
File-start mode copies the explicitly supplied existing GS into NEW_OUTPUT.
--retained-gs instead imports that GS into each electronic group and borrows its
values without response GS copies; currently requires --uniform-electric.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np


def fixture(steps=4,optical_steps=2,uniform_electric=False):
    from salmonpy.fdtd import FDTD,Boundaries,CurrentSource
    from salmonpy.geometry import Grid,Geometry,Shape
    from salmonpy.ld import TensorLorentzDrude
    faces=(-64.,-40.,-24.,-12.,0.,12.,24.,40.,64.)
    grid=Grid.from_local_plan({'schema':'salmonpy.local-grid-plan/1','coordinates':[faces]*3})
    profile=np.zeros((3,8,8,8))
    for z in range(2,6):
        for x in range(2,6):profile[1,z,2:6,x]=1.+.02*(faces[x]+faces[x+1])/2+.01*faces[z]
    if uniform_electric:profile[1]=1.
    sample=np.full((steps+1)*optical_steps,.01)
    material=TensorLorentzDrude(plasma_frequency=.4,strength=[np.diag([.8,.9,.7])],
        resonance=[.6],damping=[.1],epsilon_infinity=[[1.4,.1,0],[.1,1.5,0],[0,0,1.3]])
    structure = Shape('box',(128,128,128),center=(0,0,0)) if uniform_electric else Shape('box',(16,64,64),center=(32,0,0))
    return FDTD(Geometry(grid,(structure,)),(material,),.003/optical_steps,len(sample),
        boundaries=Boundaries(('periodic',)*6),source=CurrentSource(profile,sample))


def template(steps=4):
    from salmonpy.near_field import GridFieldSeries
    zero=np.zeros((steps+2,5,5,5,3))
    return GridFieldSeries((-16.,)*3,(8.,)*3,np.arange(steps+2)*.003,zero,zero,
        molecule_position=(.17,-.23,.31))


def prepare_bundle(a):
    a.output.mkdir(parents=True,exist_ok=False)
    prepare_input(a,a.output/'bundle')


def prepare_input(a,bundle):
    bundle.mkdir()
    if not a.retained_gs:
        for asset in ('C_rps.dat','H_rps.dat','input.inp'):shutil.copy2(a.bundle/asset,bundle/asset)
        shutil.copytree(a.bundle/'data_for_restart',bundle/'data_for_restart')
    (template(steps=1) if a.bounded else template()).write(bundle/'salmonpy-near-eh.dat',streaming=a.bounded)


def observable_row(state):
    v=state.observables
    return np.array([*v.electronic_change,*v.dipole,v.electron_number,
                     0. if v.internal_energy is None else v.internal_energy,float(v.internal_energy is not None)])


def restore_joint(a,field,molecule,stream,model,transport,stack):
    from salmonpy.near_field import FDTDMolecularState
    from salmonpy.fdtd import FDTDState,MPIFDTDState
    from salmonpy.isolated_tddft import MolecularMPIController
    from salmonpy.checkpointing import CheckpointState,restore_checkpoint,AtomicRestoreError
    comm=stream.comm;rank=0 if comm is None else comm.rank;size=1 if comm is None else comm.size
    groups=[dict(name='coupled',role='field',ranks=list(range(size)))]
    original=FDTDMolecularState(field,molecule,stream);live=CheckpointState(field=original)
    saved=stream._root_call(lambda:json.loads((a.output/'joint-compatibility.json').read_text(encoding='utf-8')))
    if comm is not None:saved=comm.bcast(saved,root=stream.root)
    attempts=0
    def new_molecule():
        nonlocal attempts
        attempts+=1
        if transport is None:return model.new_state(dt=.003,position=stream.molecule_position)
        nm=int(np.prod(a.molecular_decomposition));nf=int(np.prod(a.grid))
        return MolecularMPIController(transport,solver_root=nf+attempts*nm,
            work_directory=a.output/('resumed-candidate-'+str(attempts)),dt=.003,max_steps=4,
            decomposition=tuple(a.molecular_decomposition))
    def new_field(path):
        return FDTDState.from_checkpoint(path) if comm is None else MPIFDTDState.from_checkpoint(path,comm=comm,grid=tuple(a.grid))
    class RejectAfterLoad:
        def __init__(self,state):self.state=state
        def __getattr__(self,name):return getattr(self.state,name)
        def restore_direct_checkpoint(self,path):
            self.state.restore_direct_checkpoint(path)
            raise RuntimeError('injected failure after molecular candidate load')
    before=field.fields_split.copy() if comm is None else field.gather_fields()
    try:
        restore_checkpoint(comm,groups,live=live,field=original.checkpoint_target(a.output/'joint',
            field_factory=new_field,molecule_factory=lambda:RejectAfterLoad(new_molecule())),saved=saved)
    except AtomicRestoreError as exc:assert exc.original_preserved and not exc.cleanup_errors
    else:raise AssertionError('injected candidate failure accepted')
    assert live.field is original and field.step_number==0 and stream.step_index==0
    after=field.fields_split if comm is None else field.gather_fields()
    def check():
        np.testing.assert_array_equal(before,after)
        assert molecule.step_index==0 and molecule.worker_statistics()['updates']==0
    stream._root_call(check)
    result=restore_checkpoint(comm,groups,live=live,field=original.checkpoint_target(a.output/'joint',
        field_factory=new_field,molecule_factory=new_molecule),saved=saved)
    assert result['previous']['field'] is original
    original.close()
    candidate=live.field;stack.callback(candidate.close)
    assert candidate.field.step_number==6 and candidate.stream.step_index==2
    def no_replay():
        assert candidate.molecule.worker_statistics()['updates']==0
    candidate.stream._root_call(no_replay)
    return candidate.field,candidate.molecule,candidate.stream


def run(a,*,field_comm=None,transport=None):
    from salmonpy.near_field import FDTDFieldStream,GridFieldSeries
    from salmonpy.fdtd import FDTDState,MPIFDTDState
    from salmonpy.isolated_tddft import load_isolated_runtime,IsolatedTDDFTInitialState
    comm=field_comm
    mpi_reference=transport is not None and a.uniform_electric
    if a.grid and field_comm is None:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    root=comm is None or comm.rank==0
    geometry=template();stream=FDTDFieldStream(geometry,optical_steps=2,comm=comm)
    folder=a.output.resolve()
    molecular_work=folder/('resumed-bundle' if transport is not None and a.phase=='resume' else 'bundle')
    def prepare():
        if a.phase=='save' and transport is None:prepare_bundle(a)
        return None if mpi_reference else load_isolated_runtime(a.worker,a.validation)
    runtime=stream._root_call(prepare)
    calc=fixture(uniform_electric=a.uniform_electric)
    with ExitStack() as stack:
        model=molecule=None;control_model=control=None
        def make_molecule():
            nonlocal model,molecule
            if transport is not None:
                from salmonpy.isolated_tddft import MolecularMPIController
                molecule=MolecularMPIController(transport,solver_root=int(np.prod(a.grid)),work_directory=molecular_work,
                    dt=.003,max_steps=4,decomposition=tuple(a.molecular_decomposition))
                stack.callback(molecule.close)
                return
            model=stack.enter_context(IsolatedTDDFTInitialState.from_salmon(folder/'bundle','input.inp',runtime=runtime,max_steps=4,threads=1,near_field=True))
            molecule=stack.enter_context(model.new_state(dt=.003,position=geometry.molecule_position))
        stream._root_call(make_molecule)
        if a.phase=='save':
            field=stack.enter_context(calc.new_state(comm=comm,grid=None if comm is None else tuple(a.grid)))
            history=[]
            def prepare_control():
                nonlocal control_model,control
                data=[]
                with calc.new_state() as reference:
                    data.append(reference.sample_fields(stream._points))
                    for _ in range(5):
                        for _ in range(2):reference.step()
                        data.append(reference.sample_fields(stream._points))
                    reference_fields=reference.fields_split
                E=np.array([v['E'] for v in data]).reshape(6,5,5,5,3)
                H=np.array([v['H'] for v in data]).reshape(6,5,5,5,3)
                fixed=GridFieldSeries(geometry.origin,geometry.spacing,geometry.times,E,H,molecule_position=geometry.molecule_position)
                if a.uniform_electric:
                    for electric, magnetic in zip(E,H):
                        np.testing.assert_allclose(electric,electric[0,0,0]+np.zeros_like(electric),rtol=2e-10,atol=1e-18)
                        np.testing.assert_allclose(magnetic,0.,rtol=0.,atol=1e-18)
                if not mpi_reference:
                    shutil.copytree(folder/'bundle',folder/'control-bundle')
                (folder/'control-bundle/salmonpy-near-eh.dat').unlink()
                fixed.write(folder/'control-bundle/salmonpy-near-eh.dat')
                if not mpi_reference:
                    control_model=stack.enter_context(IsolatedTDDFTInitialState.from_salmon(folder/'control-bundle','input.inp',runtime=runtime,max_steps=4,threads=1,near_field=True))
                    control=stack.enter_context(control_model.new_state(dt=.003,position=geometry.molecule_position))
                else:
                    from salmonpy.isolated_tddft import MolecularMPIController
                    control=MolecularMPIController(transport,solver_root=int(np.prod(a.grid))+int(np.prod(a.molecular_decomposition)),
                        work_directory=folder/'control-bundle',dt=.003,max_steps=4,decomposition=tuple(a.molecular_decomposition))
                    stack.callback(control.close)
                np.savez(folder/'prescribed-fields.npz',E=E,H=H,fields=reference_fields)
            stream._root_call(prepare_control)
            for _ in range(2):field.step()
            stream.prime(field)
            start=1
        else:
            if a.joint:
                field=calc.new_state(comm=comm,grid=None if comm is None else tuple(a.grid))
                field,molecule,stream=restore_joint(a,field,molecule,stream,model,transport,stack)
            else:
                field=stack.enter_context(FDTDState.from_checkpoint(folder/'field') if comm is None else MPIFDTDState.from_checkpoint(folder/'field',comm=comm,grid=tuple(a.grid)))
                stream=FDTDFieldStream.from_checkpoint(folder/'stream',comm=comm)
                def restore_molecule():
                    molecule.restore_direct_checkpoint(folder/'molecule')
                    assert molecule.worker_statistics()['updates']==0
                    assert molecule.step_index==stream.step_index==2
                stream._root_call(restore_molecule)
            start=3
        traffic={'scatter':0,'gather':0,'bcast':0}
        if comm is not None:
            class Meter:
                def __init__(self,wrapped):self.wrapped=wrapped
                def __getattr__(self,name):
                    action=getattr(self.wrapped,name)
                    if name not in traffic:return action
                    def call(*args,**kwargs):
                        traffic[name]+=1
                        return action(*args,**kwargs)
                    return call
            stream.comm=Meter(stream.comm);field._comm=Meter(field._comm)
        max_control_error=0.
        for n in range(start,5):
            for _ in range(2):field.step()
            if n==start:
                old=stream.step_index
                class Reject:
                    step_index=old;dt=.003
                    def step_grid_field(self,*unused,**kwargs):raise RuntimeError('intentional rejection')
                try:stream.step(Reject() if root else None,field)
                except RuntimeError:pass
                else:raise AssertionError('rejected molecular update accepted')
                assert stream.step_index==old
            before_transport=traffic.copy()
            from salmonpy.examples.nonuniform_molecular_stream import advance
            advance(field,molecule,stream,steps=n)
            if comm is not None:
                assert {k:traffic[k]-before_transport[k] for k in traffic}=={'scatter':1,'gather':1,'bcast':1}
            def compare():
                nonlocal max_control_error
                if a.bounded:assert molecule.grid_storage()['resident_frames']==3
                current=observable_row(molecule) if transport is not None else molecule._engine.current
                if control is not None:
                    if not mpi_reference:
                        control.step([0.,0.,0.])
                    else:
                        with np.load(folder/'prescribed-fields.npz') as prescribed:
                            pair=GridFieldSeries._from_pair(geometry,prescribed['E'][n],prescribed['E'][n+1],
                                prescribed['H'][n],prescribed['H'][n+1],dt=.003,time_origin=n*.003)
                        control.step_grid_field(pair,step_index=n)
                    expected=observable_row(control) if transport is not None else control._engine.current
                    if transport is not None:
                        np.testing.assert_allclose(current,expected,rtol=2e-10,atol=2e-12)
                    else:np.testing.assert_array_equal(current,expected)
                    max_control_error=max(max_control_error,float(np.max(np.abs(current-expected))))
                    history.append(current.copy())
                else:
                    with np.load(folder/'control.npz') as expected:
                        np.testing.assert_array_equal(current,expected['molecule'][n-1])
            stream._root_call(compare)
            if n==2:
                if a.joint:
                    from salmonpy.near_field import FDTDMolecularState
                    from salmonpy.checkpointing import execute_checkpoint
                    groups=[dict(name='coupled',ranks=list(range(1 if comm is None else comm.size)),role='field')]
                    bundle=FDTDMolecularState(field,molecule,stream)
                    saved=execute_checkpoint(comm,groups,field=bundle.checkpoint_target(folder/'joint'))
                    stream._root_call(lambda:(folder/'joint-compatibility.json').write_text(json.dumps(saved['compatibility'])+'\n', encoding='utf-8'))
                else:
                    field.save_checkpoint(folder/'field')
                    stream._root_call(lambda:molecule.save_direct_checkpoint(folder/'molecule'))
                    stream.save_checkpoint(folder/'stream')
        fields=field.fields_split if comm is None else field.gather_fields()
        def finish():
            with np.load(folder/'prescribed-fields.npz') as expected:
                np.testing.assert_allclose(fields,expected['fields'],rtol=2e-10,atol=1e-18)
            if a.phase=='save':np.savez(folder/'control.npz',molecule=history,fields=fields)
            else:
                with np.load(folder/'control.npz') as expected:np.testing.assert_array_equal(fields,expected['fields'])
                assert molecule.worker_statistics()['updates']==2
            report={'joint_checkpoint':a.joint,'candidate_failure_preserves_original':a.joint and a.phase=='resume','phase':a.phase,'resident_frames':molecule.grid_storage()['resident_frames'] if a.bounded else None,'passed':True,'molecular_step':4,'optical_step':10,
                    'optical_steps_per_electronic_update':2,'field_ranks':1 if comm is None else comm.size,
                    'independent_field_matches':True,'outer_sampling_collectives_per_electronic_step':None if comm is None else 3,
                    'communication_scope':'E/H request, reply and consumer status only; excludes FDTD numerical communication and molecular IPC',
                    'molecular_updates_after_restore':None if a.phase=='save' else molecule.worker_statistics()['updates'],
                    'worker_sha256':None if runtime is None else runtime.executable.sha256,
                    'uniform_electric_verified':a.uniform_electric,
                    'retained_GS_initialization':a.retained_gs,
                    'molecular_decomposition':a.molecular_decomposition if transport is not None else None,
                    'molecular_library_sha256':json.loads(a.molecular_build.read_text(encoding='utf-8'))['sha256'] if transport is not None else None,
                    'prescribed_max_abs_error':max_control_error if a.phase=='save' else None,
                    'normal_vs_prescribed_exact':a.phase=='save' and max_control_error==0.,
                    'restart_exact':a.phase=='resume','failure_retry_checked':True,'physical_convergence':False}
            (folder/(a.phase+'.json')).write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8');print(json.dumps(report),flush=True)
        stream._root_call(finish)


def run_internal(a):
    from mpi4py import MPI
    from salmonpy.isolated_tddft import run_molecular_mpi
    from salmonpy.examples.molecular_fdtd_mpi_response import abort_on_error
    world=MPI.COMM_WORLD
    nf=int(np.prod(a.grid));layout=tuple(a.molecular_decomposition)
    nm=int(np.prod(layout));copies=3 if a.joint and a.phase=='resume' else (2 if a.uniform_electric and a.phase=='save' else 1)
    if nf+copies*nm!=world.size or layout[0]!=1 or min((*a.grid,*layout))<1:
        raise ValueError('world must contain the field grid plus the molecular k=1 decomposition')
    with abort_on_error(world):
        # One setup agreement only; updates use separate solver groups.
        if world.rank==0:
            if a.phase=='save':
                prepare_bundle(a)
                if a.uniform_electric:prepare_input(a,a.output/'control-bundle')
            else:
                prepare_input(a,a.output/'resumed-bundle')
                if a.joint:
                    for candidate in (1,2):prepare_input(a,a.output/('resumed-candidate-'+str(candidate)))
        world.Barrier()
        transport=world.Dup();copy=0 if world.rank<nf else (world.rank-nf)//nm
        group=world.Split(0 if world.rank<nf else 1+copy,world.rank)
        try:
            if world.rank<nf:run(a,field_comm=group,transport=transport)
            else:
                work=a.output/(('control-bundle' if a.phase=='save' else 'resumed-candidate-'+str(copy)) if copy else ('resumed-bundle' if a.phase=='resume' else 'bundle'))
                if a.retained_gs:
                    from types import SimpleNamespace
                    from salmonpy.native_gs import NativeGSBackend
                    backend=NativeGSBackend(a.molecular_build,a.output,decomposition=layout)
                    context=SimpleNamespace(solver_comm=group,closed=False,_dependents=0)
                    with backend.open(context) as gs_session:
                        with gs_session.load(a.bundle,'input.inp',material_id='C2H2') as gs:
                            source={name:gs.array(name).values.copy() for name in ('density','orbitals','occupations')}
                            info=gs.info
                            resources=gs_session.resources()
                            gs.run_molecular_mpi(transport,controller_rank=0,work_directory=work)
                            for name,values in source.items():
                                np.testing.assert_array_equal(gs.array(name).values,values)
                            assert gs.info==info
                            after=gs_session.resources()
                            for key in ('states','live_child_communicators'):
                                assert after[key]==resources[key]
                            assert not (work/'data_for_restart').exists()
                            (a.output/f'{a.phase}-retained-rank-{world.rank}.json').write_text(json.dumps(
                                dict(source_GS_unchanged=True,source_MPI_resources_preserved=True,
                                     no_response_GS_copy=True,decomposition=layout))+'\n', encoding='utf-8')
                else:
                    run_molecular_mpi(a.molecular_build,group,transport,controller_rank=0,
                        work_directory=work,decomposition=layout)
            assert world.allreduce(1)==world.size
            if world.rank==0:
                if a.phase=='resume':
                    restored=a.output/('resumed-candidate-2' if a.joint else 'resumed-bundle')
                    streams=list((a.output/'bundle').glob('*.data'))
                    assert streams
                    for source in streams:
                        assert source.read_bytes()==(restored/source.name).read_bytes()
                    report_path=a.output/'resume.json'
                    report=json.loads(report_path.read_text(encoding='utf-8'))
                    report['normal_output_streams_byte_identical']=[source.name for source in streams]
                    report_path.write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8')
                (a.output/(a.phase+'-mpi.json')).write_text(json.dumps(dict(caller_mpi_survives=True,world_ranks=world.size))+'\n', encoding='utf-8')
        finally:group.Free();transport.Free()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('worker','validation','bundle','output'):p.add_argument(name,type=Path)
    p.add_argument('--phase',choices=('save','resume'),required=True)
    p.add_argument('--retained-gs',action='store_true',help='read existing GS on each molecular group and borrow it without response GS copies')
    p.add_argument('--uniform-electric',action='store_true',help='homogeneous periodic tensor LD and uniform current; verify uniform E and zero H')
    p.add_argument('--grid',type=int,nargs=3)
    p.add_argument('--joint',action='store_true',help='common bundle checkpoint with candidate failure and protected retry')
    p.add_argument('--bounded',action='store_true',help='use three resident molecular E/H frames')
    p.add_argument('--molecular-build',type=Path,help='caller-owned MPI molecular calculation library build record')
    p.add_argument('--molecular-decomposition',type=int,nargs=5,default=(1,2,1,1,1))
    a=p.parse_args()
    if a.retained_gs and (not a.molecular_build or not a.uniform_electric):
        p.error('--retained-gs requires the uniform-electric molecular MPI profile')
    if a.molecular_build:
        if not a.grid or not a.bounded:p.error('--molecular-build requires --grid and --bounded')
        run_internal(a)
    else:run(a)


if __name__=='__main__':main()
