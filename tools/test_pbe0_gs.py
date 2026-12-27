"""Explicit short PBE0/RSH SCF software comparison, never a required physics CI.

GS arrays and SCF snapshots normally remain in memory; the test pauses before
terminal GS output. --scf-disk explicitly saves SCF electronic/mixing state.
Optional --rt-disk explicitly saves TDDFT electronic checkpoints.
Other output contains input assets, logs and scalar errors, not a GS restart.
Run only when execution of new SCF iterations is authorized.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--rsh',type=Path,required=True,help='existing local RSH parameter record')
    parser.add_argument('--current-steps',type=int,default=0,help='optional retained-GS TDDFT comparison; no electronic checkpoints')
    parser.add_argument('--rt-disk',action='store_true',help='explicitly save TDDFT electronic checkpoints after step 2 and verify direct restore')
    parser.add_argument('--scf-disk',action='store_true',help='explicitly save SCF orbitals/density/mixing state and verify direct restart')
    parser.add_argument('--resume-from',type=Path,help='read saved step-2 and final SCF checkpoints in a separate process; no fresh SCF initialization')
    parser.add_argument('--repartition',action='store_true',help='explicitly change k-only MPI layout when reading SCF checkpoints')
    args=parser.parse_args()
    if args.current_steps<0:parser.error('current-steps must be nonnegative')
    if args.rt_disk and args.current_steps<3:parser.error('rt-disk requires at least three current steps')
    if args.repartition and args.resume_from is None:parser.error('repartition requires resume-from')
    if args.resume_from is not None and (not args.scf_disk or args.current_steps or args.rt_disk):
        parser.error('resume-from requires scf-disk and no TDDFT options')
    from mpi4py import MPI
    from salmonpy.dft import DFT,Pseudopotential,RSHParameters,SCFSettings
    from salmonpy.native_gs import NativeGSBackend,_pbe0_compute_api
    from salmonpy.errors import InputError
    repo=Path(__file__).resolve().parents[1]
    world=MPI.COMM_WORLD
    if world.size not in (1,2):parser.error('this small comparison uses one or two ranks')
    out=args.output.resolve();error=None
    if world.rank==0:
        try:out.mkdir(exist_ok=False)
        except Exception as exc:error=str(exc)
    error=world.bcast(error,root=0)
    if error:raise RuntimeError(error)
    backend=NativeGSBackend(args.build,out,decomposition=(world.size,1,1,1,1))
    pp=Pseudopotential.from_file(repo/'salmonpy/examples/si_intro_data/Si_rps.dat',atomic_number=14,local_channel=2)
    class NoDiskDFT(DFT):
        def input_text(self,scf=SCFSettings()):
            # Also forbid terminal restart output if a tiny trial converges early.
            return super().input_text(scf).replace("write_gs_restart_data='all'","write_gs_restart_data='no'")
    base=NoDiskDFT([14],np.eye(3)*8,[[.3,.4,.45]],[pp],4,2,[8]*3,[2]*3,xc='pbe0')
    rsh=replace(base,rsh_parameters=RSHParameters.from_file(args.rsh))
    def alternate_rsh(model):
        choices=repo/'runtime/sources/solver/samples/rsh_parameters/skone2016'
        return next(RSHParameters.from_file(choices/file) for file in ('Si-ws.rsh','Si-erfc-fit.rsh')
            if (choices/file).read_bytes()!=model.rsh_parameters.data)
    context=SimpleNamespace(solver_comm=world,closed=False,_dependents=0)
    results=[]
    if args.resume_from is not None:
        # This branch creates only static solver resources, then loads numerical
        # SCF state. It never calls the fresh SCF start entry.
        with backend.open(context) as session:
            scf=SCFSettings(max_iterations=1000,tolerance=1e-30,random_seed=123)
            for model,name,material in [(base,'pbe0','pbe0-A'),(rsh,'rsh','rsh-B')]:
                resumed=session.run(model,scf=scf,material_id=material,
                    restart=args.resume_from/('scf-'+name),repartition=args.repartition)
                expected=session.run(model,scf=scf,material_id=material,
                    restart=args.resume_from/('reference-'+name),repartition=args.repartition)
                assert resumed.scf_status['iterations']==2
                assert expected.scf_status['iterations']==4
                assert resumed.scf_status['executed_iterations']==0
                assert expected.scf_status['executed_iterations']==0
                resumed.continue_scf(steps=2)
                errors={};byte_exact=True
                for quantity in ('density','orbitals','eigenvalues','occupations'):
                    actual=resumed.array(quantity).values;reference=expected.array(quantity).values
                    np.testing.assert_allclose(actual,reference,rtol=2e-10,atol=2e-12)
                    same=actual.dtype==reference.dtype and actual.tobytes()==reference.tobytes()
                    if not args.repartition:assert same,quantity
                    byte_exact=byte_exact and same
                    errors[quantity]=float(np.max(np.abs(actual-reference)))
                observed_info=resumed.info;expected_info=expected.info
                energy_error=abs(observed_info.energy_hartree-expected_info.energy_hartree)
                residual_error=abs(observed_info.residual-expected_info.residual)
                if args.repartition:
                    np.testing.assert_allclose(observed_info.energy_hartree,expected_info.energy_hartree,rtol=2e-10,atol=2e-12)
                    np.testing.assert_allclose(observed_info.residual,expected_info.residual,rtol=2e-10,atol=2e-12)
                else:assert energy_error==0 and residual_error==0
                local={'energy_error_hartree':energy_error,'residual_error':residual_error,
                    'energy_hartree':observed_info.energy_hartree,'residual':observed_info.residual,'functional':name,'separate_process_restore_bit_exact':byte_exact,'array_max_errors':errors,'within_tolerance':True,
                    'SCF_iterations_before_restart_continuation':0,'restored_iteration':2,'final_iteration':4}
                if args.repartition and name=='rsh':
                    before={q:resumed.array(q).values.tobytes() for q in errors}
                    try:session.run(replace(model,rsh_parameters=alternate_rsh(model)),scf=scf,
                        material_id=material,restart=args.resume_from/('scf-'+name),repartition=True)
                    except InputError as exc:
                        assert 'assets' in str(exc)
                    else:raise AssertionError('repartition accepted different RSH coefficients')
                    for q,original in before.items():assert resumed.array(q).values.tobytes()==original
                    local['changed_RSH_asset_rejected_preserving_state']=True
                results.append(world.gather(local,root=0))
                resumed.close();expected.close()
        assert not context._dependents
        assert not any(path.is_file() and path.suffix in ('.bin','.cube','.vtk') for path in out.rglob('*'))
        assert not world.Is_inter()
        if world.rank==0:
            (out/'validation.json').write_text(json.dumps({'passed':True,'ranks':world.size,
                'scope':'separate-process continuation of unconverged four-iteration software test',
                'results':results,'fresh_SCF_start_calls':0,'GS_arrays_saved':False,'repartition':args.repartition,
                'saved_ranks':json.loads((args.resume_from/'scf-pbe0/manifest.json').read_text(encoding='utf-8'))['ranks'],
                'library_sha256':backend.sha256,'MPI_caller_survives':True},indent=2)+'\n', encoding='utf-8')
            print('PBE0/RSH separate-process SCF resume: PASS',flush=True)
        return
    with backend.open(context) as session:
        _pbe0_compute_api(session.lib,backend,base)
        scf=SCFSettings(max_iterations=1000,tolerance=1e-30,random_seed=123)
        a=session.run(base,scf=scf,steps=1,material_id='pbe0-A')
        b=session.run(rsh,scf=scf,steps=1,material_id='rsh-B')
        frozen=b.array('density').values.copy()
        a.continue_scf(steps=1)
        np.testing.assert_array_equal(frozen,b.array('density').values)
        b.continue_scf(steps=1)
        for model,state,name in [(base,a,'pbe0'),(rsh,b,'rsh')]:
            control=session.run(model,scf=scf,steps=2,material_id=name+'-control')
            assert state.scf_status['paused'] and control.scf_status['paused']
            diffs={}
            for quantity in ('density','orbitals','eigenvalues','occupations'):
                left=state.array(quantity).values;right=control.array(quantity).values
                np.testing.assert_allclose(left,right,rtol=2e-10,atol=2e-12)
                diffs[quantity]=float(np.max(np.abs(left-right)))
            if args.scf_disk:
                checkpoint=out/('scf-'+name)
                state.save_scf(checkpoint)
                boundary={q:state.array(q).values.copy() for q in diffs}
            with state.snapshot() as saved:
                state.continue_scf(steps=2)
                expected={q:state.array(q).values.copy() for q in diffs}
                before_restore=state.scf_status
                state.restore(saved)
                after_restore=state.scf_status
                assert after_restore['iterations']==2
                assert after_restore['initializations']==before_restore['initializations']==1
                assert after_restore['executed_iterations']==before_restore['executed_iterations']
                state.continue_scf(steps=2)
                for q,value in expected.items():
                    actual=state.array(q).values
                    np.testing.assert_array_equal(actual,value)
                    assert actual.dtype==value.dtype and actual.tobytes()==value.tobytes(),q
            local={'functional':name,'independent_max_errors':diffs,'memory_restore_bit_exact':True,
                   'restore_SCF_iterations':0,'restore_initializations':0}
            if args.scf_disk:
                resumed=session.run(model,scf=scf,material_id=state.material_id,restart=checkpoint)
                assert resumed.scf_status['iterations']==2
                assert resumed.scf_status['executed_iterations']==0
                for q,value in boundary.items():
                    assert resumed.array(q).values.tobytes()==value.tobytes(),q
                resumed.continue_scf(steps=2)
                for q,value in expected.items():
                    assert resumed.array(q).values.tobytes()==value.tobytes(),q
                assert resumed.info.energy_hartree==state.info.energy_hartree
                assert resumed.info.residual==state.info.residual
                resumed.close()
                state.save_scf(out/('reference-'+name))
                local['SCF_disk_restore_bit_exact']=True
                local['SCF_iterations_before_restart_continuation']=0
                if name=='rsh':
                    alternate=alternate_rsh(model)
                    try:session.run(replace(model,rsh_parameters=alternate),scf=scf,
                        material_id=state.material_id,restart=checkpoint)
                    except InputError:pass
                    else:raise AssertionError('SCF restart accepted different RSH parameters')
                    for q,value in expected.items():
                        assert state.array(q).values.tobytes()==value.tobytes(),q
                    local['SCF_wrong_RSH_parameters_rejected']=True
            results.append(world.gather(local,root=0))
            control.close()
        response=[]
        if args.current_steps:
            models=[a.tddft_model(dt=.001,max_steps=args.current_steps),
                    b.tddft_model(dt=.001,max_steps=args.current_steps)]
            a.close();b.close()  # Models own their GS seed independently.
            active=[model.new_state('driven') for model in models]
            controls=[model.new_state('control') for model in models]
            trajectories=[[],[]];energies=[[],[]]
            for step in range(1,args.current_steps+1):
                field=1e-5*np.array([np.sin(.23*step),np.cos(.17*step)-1,np.sin(.13*step)])
                for i,state in enumerate(active):
                    trajectories[i].append(state.step(field));energies[i].append(state.energy)
                    if args.rt_disk and step==2:
                        state.checkpoint(out/f'rt-checkpoint-{i}-rank-{world.rank:08d}.bin',False)
            for i,state in enumerate(controls):
                for step in range(1,args.current_steps+1):
                    field=1e-5*np.array([np.sin(.23*step),np.cos(.17*step)-1,np.sin(.13*step)])
                    np.testing.assert_array_equal(state.step(field),trajectories[i][step-1])
                    assert state.energy==energies[i][step-1]
                response.append({'functional':('pbe0','rsh')[i],
                    'independent_current_max_error':0.,'independent_energy_max_error':0.,'steps':args.current_steps,
                    'GS_closed_before_steps':True})
            if args.rt_disk:
                for i,model in enumerate(models):
                    resumed=model.new_state('resumed')
                    assert resumed.steps==0
                    resumed.checkpoint(out/f'rt-checkpoint-{i}-rank-{world.rank:08d}.bin',True)
                    assert resumed.steps==2
                    np.testing.assert_array_equal(resumed.current,trajectories[i][1])
                    for step in range(3,args.current_steps+1):
                        field=1e-5*np.array([np.sin(.23*step),np.cos(.17*step)-1,np.sin(.13*step)])
                        value=resumed.step(field)
                        assert value.tobytes()==trajectories[i][step-1].tobytes()
                        assert resumed.energy==energies[i][step-1]
                    resumed.close()
                    response[i]['direct_disk_restore_bit_exact']=True
                    response[i]['replayed_steps']=0
                # Same scalar XC name, different alpha/mu: must reject before install.
                wrong=models[1].new_state('wrong-parameters')
                from salmonpy.errors import RuntimeFailure
                try:
                    wrong.checkpoint(out/f'rt-checkpoint-0-rank-{world.rank:08d}.bin',True)
                except RuntimeFailure:
                    pass
                else:
                    raise AssertionError('different RSH parameters were accepted')
                finally:wrong.close()
            for state in active+controls:state.close()
            for model in models:model.close()
        else:
            a.close();b.close()
    assert not context._dependents
    # All ranks traverse a shared work tree; no saved electronic arrays allowed.
    for path in out.rglob('*'):
        if path.is_file():
            allowed_checkpoints={f'rt-checkpoint-{i}-rank-{rank:08d}.bin'
                for i in range(2) for rank in range(world.size)} if args.rt_disk else set()
            allowed_scf=args.scf_disk and path.parent.name in ('scf-pbe0','scf-rsh','reference-pbe0','reference-rsh') and path.parent.parent==out and path.name in {f'rank-{rank:08d}.bin' for rank in range(world.size)}
            assert path.suffix not in ('.bin','.cube','.vtk') or allowed_scf or (path.parent==out and path.name in allowed_checkpoints),path
            assert 'data_for_restart' not in path.parts,path
    assert not world.Is_inter()
    if world.rank==0:
        payload={'passed':True,'ranks':world.size,
            'scope':'unconverged four-iteration software comparison; not physical validation',
            'results':results,'TDDFT':response,'GS_arrays_saved':bool(args.scf_disk),'disk_restart_created':bool(args.rt_disk or args.scf_disk),
            'wrong_RSH_parameters_rejected':True if args.rt_disk else None,
            'MPI_caller_survives':True,'library_sha256':backend.sha256}
        (out/'validation.json').write_text(json.dumps(payload,indent=2)+'\n', encoding='utf-8')
        print('PBE0/RSH comparison: PASS',flush=True)


if __name__=='__main__':main()
