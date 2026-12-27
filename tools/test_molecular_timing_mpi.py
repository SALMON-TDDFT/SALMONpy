"""Manual half-step audit; physical calculations are not required CI tests.

Response modes use one controller rank plus molecular ranks. Field mode uses
FIELD_RANKS plus one label rank. Existing GS only; no SCF or nested launcher.
"""
import argparse
from pathlib import Path
import json
import shutil
import numpy as np


def field_audit(args,world):
    from salmonpy.distributed import ParallelPlan,ParallelContext,SolverGroup
    from salmonpy.coupled import NativeEHField
    from salmonpy.geometry import Grid,Geometry
    from salmonpy.fdtd import FDTD,PlaneWave
    from salmonpy.fields import AcosPulse
    from salmonpy.examples.molecular_fdtd_mpi_response import abort_on_error
    nf=world.size-1
    plan=ParallelPlan((SolverGroup('field',tuple(range(nf)),role='field'),
                       SolverGroup('labels',(nf,),point_ids=(10,11))))
    with ParallelContext.create(world,plan) as context,abort_on_error(world):
        if context.group.role=='field':
            calculation=FDTD(Geometry(Grid((40,40,40),(2.,)*3)),(),.003,args.steps,
                source=PlaneWave(AcosPulse(0.,20.,.15),0,-20.))
            points={10:(20,20,20),11:(19,20,20)}
            query=np.array([np.array(p)-[x,y,z] for p in points.values()
                            for z in (0,1) for y in (0,1) for x in (0,1)],dtype=np.int32)
            ah=[];eh=[];hh=[];centered=[];previous=None
            with NativeEHField(context,calculation,args.build,args.output/'field',points=points,grid=(nf,1,1)) as field:
                for n in range(1,args.steps+1):
                    old=field.A.copy();current=np.zeros((2,3))
                    if n>1:current[1]=[1.e-6*n,-2.e-6*n,3.e-6*n]
                    field.advance(current)
                    np.testing.assert_allclose(field.A-old,-field.dt*field.E,atol=1.e-20,rtol=2.e-13)
                    samples=field.sample_fields();raw=field.sample_magnetic_field().values[0]
                    component=field.component_fields(query)[1].reshape((2,2,2,2,3))
                    avg=np.empty_like(raw)
                    # Independent oracle for the native transverse spatial sampling.
                    for p in range(2):
                        for d in range(3):
                            rows=[]
                            for z in (0,1):
                                for y in (0,1):
                                    for x in (0,1):
                                        if (x,y,z)[d]==0:rows.append(component[p,z,y,x,d])
                            avg[p,d]=sum(rows)/4.
                    if previous is not None:
                        np.testing.assert_allclose(avg,.5*(previous+raw),atol=1.e-20,rtol=2.e-13)
                    np.testing.assert_array_equal(samples['E'].times,[n*field.dt])
                    np.testing.assert_array_equal(samples['A'].times,[(n+.5)*field.dt])
                    ah.append(field.A.copy());eh.append(field.E.copy());hh.append(raw.copy());centered.append(avg)
                    previous=raw.copy()
            if world.rank==0:
                assert np.max(np.abs(hh))>1.e-12,'magnetic test signal is zero'
                np.savez(args.output/'fields.npz',A=ah,E=eh,H_raw=hh,H_centered=centered)
                (args.output/'summary.json').write_text(json.dumps({'E_half_step':'2*n','A_half_step':'2*n+1',
                    'raw_H_half_step':'2*n+1','centered_H_half_step':'2*n','H_bracket_average_verified_from_step':2,
                    'A_difference_matches_E':True,'nonzero_magnetic_signal':True},indent=2)+'\n', encoding='utf-8')


def response_audit(args,world,field_provider=None):
    from salmonpy.isolated_tddft import run_molecular_mpi,MolecularMPIController
    from salmonpy.near_field import GridFieldSeries
    from salmonpy.examples.molecular_fdtd_mpi_response import abort_on_error
    control=world.Dup();group=world.Split(0 if world.rank==0 else 1,world.rank)
    work=args.output/'molecule-work';dt=args.dt
    counts=tuple(args.field_counts)
    spacing=np.asarray(args.field_extent)/(np.asarray(counts)-1)
    origin=np.asarray(args.field_origin)
    position=np.asarray(args.position)
    z,y,x=np.indices(counts[::-1])
    coordinates=np.stack((x,y,z),axis=-1)*spacing+origin-position
    gradient=None if args.electric_gradient is None else np.asarray(args.electric_gradient).reshape(3,3)
    profile=None if gradient is None else coordinates@gradient.T
    potential_error=0.
    try:
        if world.rank==0:
            work.mkdir()
            for name in ('input.inp','C_rps.dat','H_rps.dat'):shutil.copy2(args.bundle/name,work/name)
            shutil.copytree(args.bundle/'data_for_restart',work/'data_for_restart')
            frames=3 if args.bounded else args.steps+2
            zero=np.zeros((frames,*counts[::-1],3))
            initial=GridFieldSeries(origin,spacing,np.arange(frames)*dt,zero,zero,molecule_position=position)
            if field_provider is not None:initial=field_provider.history(frames,dt)
            initial.write(work/'salmonpy-near-eh.dat',streaming=args.bounded)
        world.Barrier()
        with abort_on_error(world):
            if world.rank:
                run_molecular_mpi(args.build,group,control,controller_rank=0,work_directory=work,
                                  decomposition=tuple(args.decomposition or (1,group.size,1,1,1)))
            else:
                controller=MolecularMPIController(control,solver_root=1,work_directory=work,dt=dt,
                    max_steps=args.steps,decomposition=tuple(args.decomposition or (1,world.size-1,1,1,1)))
                def row(obs):return np.array([*obs.dipole,*obs.electronic_change,obs.electron_number,
                    0. if obs.internal_energy is None else obs.internal_energy,float(obs.internal_energy is not None)])
                start=0;values=[row(controller.observables)]
                if args.resume:
                    if args.verify_read_retry:
                        import hashlib
                        from salmonpy.errors import RuntimeFailure
                        damaged = args.output / 'damaged-checkpoint'
                        shutil.copytree(args.resume / 'checkpoint', damaged)
                        manifest = json.loads((damaged / 'manifest.json').read_text(encoding='utf-8'))
                        name = sorted(manifest['files'])[min(2, len(manifest['files'])-1)]
                        path = damaged / name
                        path.write_bytes(path.read_bytes()[:20])
                        # Test the Fortran reader, past outer transport-hash validation.
                        manifest['files'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
                        (damaged / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
                        initial = row(controller.observables)
                        try:
                            controller.restore_direct_checkpoint(damaged)
                        except RuntimeFailure:
                            pass
                        else:
                            raise AssertionError('truncated donor accepted')
                        controller._send('OBSERVE_E')
                        np.testing.assert_array_equal(row(controller._receive(0)), initial)
                        assert controller.worker_statistics()['updates'] == 0
                    controller.restore_direct_checkpoint(args.resume/'checkpoint')
                    start=controller.step_index;values=list(np.load(args.resume/'response.npz')['observations'])
                    np.testing.assert_allclose(row(controller.observables),values[-1],atol=2.e-12,rtol=2.e-10)
                restored=controller.worker_statistics()
                stop=args.stop_after or args.steps
                for n in range(start+1,stop+1):
                    left=np.array([1.,-.5,.75])*n*dt
                    right=np.array([1.,-.5,.75])*(n+1)*dt
                    extra=np.zeros(3)
                    if args.mode=='uniform':extra=left;left=np.zeros(3);right=np.zeros(3)
                    elif args.mode=='shifted':extra=.5*(left+right);left=np.zeros(3);right=np.zeros(3)
                    elif args.mode=='right' and not args.magnetic:right=right*100.
                    E=np.empty((2,*counts[::-1],3));E[0]=left;E[1]=right
                    if profile is not None:
                        E[0]+=profile*n*dt
                        E[1]+=profile*(n+1)*dt
                    H=np.zeros_like(E)
                    if args.magnetic:
                        H[0]=np.array([.25,.5,-.25])*1.e-3*n*dt
                        H[1]=np.array([.25,.5,-.25])*1.e-3*(n+1)*dt
                        if args.mode=='right':H[1]*=100.
                    window=GridFieldSeries(origin,spacing,[0.,dt],E,H,molecule_position=position,time_origin=n*dt)
                    if field_provider is not None:
                        window=field_provider.window(n,dt)
                        field_provider.check(window,n,dt)
                    if gradient is not None:
                        # Independent analytic oracle; the actual path integral is Fortran.
                        probes=np.array([[0.,0.,0.],[.7,-1.1,2.3],[-2.1,.4,-1.3]])
                        scalar,vector=window.potentials(probes,step_index=0)
                        expected=probes@left+.5*n*dt*np.einsum('ni,ij,nj->n',probes,gradient,probes)
                        np.testing.assert_allclose(scalar,expected,rtol=2e-12,atol=1e-15)
                        np.testing.assert_array_equal(vector,np.zeros_like(vector))
                        potential_error=max(potential_error,float(np.max(np.abs(scalar-expected))))
                    if args.bounded and n==2:
                        from salmonpy.isolated_tddft import _write_grid_packet
                        before=controller.grid_storage()
                        statistics=controller.worker_statistics()
                        packet=work/'salmonpy-grid-frames.bin'
                        _write_grid_packet(packet,window,n,dt)
                        raw=bytearray(packet.read_bytes());raw[-8:]=np.array([np.inf]).tobytes();packet.write_bytes(raw)
                        controller._send('GRID_E');rejected=controller._status(9)
                        assert rejected['status']!=0 and rejected['step']==n-1
                        assert controller.grid_storage()==before and controller.worker_statistics()==statistics
                    values.append(row(controller.step_grid_field(window,step_index=n,E_extra=extra)))
                    if args.bounded:
                        assert controller.grid_storage()==dict(first_frame=n-1,last_frame=n+1,resident_frames=3)
                orbital_record=None
                if field_provider is not None and field_provider.observe_orbital:
                    before_query=controller.worker_statistics()
                    response=controller.orbital_magnetic_response()
                    assert controller.worker_statistics()==before_query
                    np.savez(args.output/'orbital-magnetization.npz',
                             magnetization=response.magnetization,origin=response.origin,
                             spacing=response.spacing,step=response.step_index,time=response.time)
                    orbital_record=dict(step=response.step_index,
                        shape=list(response.magnetization.shape),
                        max_absolute=float(np.max(np.abs(response.magnetization))),
                        query_preserves_update_count=True)
                if args.stop_after:controller.save_direct_checkpoint(args.output/'checkpoint')
                summary={'mode':args.mode,'magnetic':args.magnetic,'steps':stop,'restore_statistics':restored,
                         'final_statistics':controller.worker_statistics(),'clock':controller.clock,
                         'resident_frames':controller.grid_storage()['resident_frames'] if args.bounded else None,
                         'invalid_staging_preserves_state':args.bounded and stop>=2,
                         'observable_columns':['dipole_x','dipole_y','dipole_z','electronic_x','electronic_y','electronic_z','electron_number','internal_energy','energy_available'],
                         'decomposition':list(controller.decomposition),'physical_convergence':False,
                         'read_failure_preserves_fresh_state_and_retry':bool(args.resume and args.verify_read_retry),
                         'electric_gradient':args.electric_gradient,'field_counts':list(counts),
                         'field_origin':list(origin),'field_spacing':list(spacing),
                         'molecule_position':list(position),'analytic_potential_max_abs_error':potential_error,
                         'prescribed_field':None if field_provider is None else field_provider.record(),
                         'dt_au':dt,'orbital_response':orbital_record}
                controller.close()
                np.savez(args.output/'response.npz',observations=values)
                (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n', encoding='utf-8')
        assert world.allreduce(1)==world.size
    finally:group.Free();control.Free()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('field','grid','uniform','shifted','right'))
    p.add_argument('build',type=Path);p.add_argument('bundle',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--dt',type=float,default=.003)
    p.add_argument('--electric-gradient',type=float,nargs=9,help='symmetric E gradient per unit time, row-major, for grid mode; no magnetic field')
    p.add_argument('--field-counts',type=int,nargs=3,default=(2,2,2))
    p.add_argument('--field-origin',type=float,nargs=3,default=(-40.,)*3)
    p.add_argument('--field-extent',type=float,nargs=3,default=(80.,)*3)
    p.add_argument('--position',type=float,nargs=3,default=(0.,)*3)
    p.add_argument('--magnetic',action='store_true',help='also audit orbital magnetic coupling; right mode changes only future H')
    p.add_argument('--bounded',action='store_true',help='retain three molecular E/H frames')
    p.add_argument('--decomposition',type=int,nargs=5,help='k, orbital, x, y, z molecular MPI split')
    p.add_argument('--verify-read-retry',action='store_true',help='inject a truncated donor before a requested direct resume')
    p.add_argument('--steps',type=int,default=12);p.add_argument('--stop-after',type=int);p.add_argument('--resume',type=Path)
    args=p.parse_args()
    if args.dt<=0 or not np.isfinite(args.dt):
        p.error('positive finite dt required')
    if min(args.field_counts)<2 or min(args.field_extent)<=0:
        p.error('at least two field nodes per axis and positive extent required')
    if args.electric_gradient is not None:
        gradient=np.asarray(args.electric_gradient).reshape(3,3)
        if args.mode!='grid' or args.magnetic or not np.allclose(gradient,gradient.T,rtol=0.,atol=1e-14):
            p.error('electric-gradient audit requires grid mode, symmetric gradient and no magnetic field')
    from mpi4py import MPI
    world=MPI.COMM_WORLD
    if world.size<2:p.error('at least two MPI ranks required')
    from salmonpy.examples.molecular_fdtd_mpi_response import abort_on_error
    with abort_on_error(world):
        if world.rank==0:args.output.mkdir(parents=True,exist_ok=False)
        world.Barrier()
        if args.mode=='field':field_audit(args,world)
        else:response_audit(args,world)
    if world.rank==0:print('Half-step audit finished:',args.output)


if __name__=='__main__':main()
