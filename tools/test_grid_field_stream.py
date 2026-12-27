"""Validate streamed molecular E/H against an identical prepared history."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np


def run(executable,bundle,validation,output):
    from salmonpy.near_field import GridFieldSeries
    from salmonpy.isolated_tddft import load_isolated_runtime,IsolatedTDDFTInitialState
    from salmonpy.errors import InputError
    root=Path(output);root.mkdir(parents=True,exist_ok=False);bundle=Path(bundle)
    runtime=load_isolated_runtime(executable,validation)
    dt=.003;steps=4;shape=(steps+2,2,2,2,3)
    E=np.zeros(shape);H=np.zeros(shape)
    for n in range(1,steps+2):
        E[n]=np.array([.001,-.002,.0015])*n
        E[n,:,0,:,2]+=.0001*n
        H[n]=np.array([.0002,-.0001,.00015])*n
    geometry=dict(origin=(-40.,)*3,spacing=(80.,)*3,molecule_position=(.17,-.23,.31),center=(0.,0.,0.))
    prepared=GridFieldSeries(times=np.arange(steps+2)*dt,E=E,H=H,**geometry)
    blank=GridFieldSeries(times=np.arange(steps+2)*dt,E=np.zeros(shape),H=np.zeros(shape),**geometry)
    np.savez(root/'fields.npz',times=prepared.times,E=E,H=H,**geometry)
    np.savez(root/'extra-E.npz',E=np.zeros((steps,3)),dt=dt)
    def window(n,**changes):
        return GridFieldSeries(times=[0.,dt],E=E[n:n+2],H=H[n:n+2],time_origin=n*dt,**dict(geometry,**changes))
    def make(label,series):
        folder=root/label;folder.mkdir()
        for asset in ('C_rps.dat','H_rps.dat','input.inp'):shutil.copy2(bundle/asset,folder/asset)
        shutil.copytree(bundle/'data_for_restart',folder/'data_for_restart');series.write(folder/'salmonpy-near-eh.dat')
        return folder
    control_bundle=make('prepared-bundle',prepared);stream_bundle=make('stream-bundle',blank)
    def model(folder):return IsolatedTDDFTInitialState.from_salmon(folder,'input.inp',runtime=runtime,max_steps=steps,near_field=True)
    values=[];densities=[]
    with model(control_bundle) as fixed_model,model(stream_bundle) as live_model:
        with fixed_model.new_state(dt=dt) as control,live_model.new_state(dt=dt) as live:
            before=live.worker_statistics();initial=live._engine.charge_density()
            try:live._engine._stage_grid_field(window(1,origin=(-41.,-40.,-40.)),1)
            except InputError:pass
            else:raise AssertionError('wrong geometry accepted')
            assert live.worker_statistics()==before
            np.testing.assert_array_equal(live._engine.charge_density().charge_density,initial.charge_density)
            for n in range(1,steps+1):
                live._engine._stage_grid_field(window(n),n)
                if n==1:
                    # Native finite rejection must not replace the last valid pair.
                    path=Path(live._engine._work.name)/'run/salmonpy-grid-frames.bin'
                    raw=bytearray(path.read_bytes());raw[-8:]=np.array([np.inf]).tobytes();path.write_bytes(raw)
                    status,step,updates=live._engine._command('GRID_E',9)
                    assert status!=0 and step==0 and updates==0
                live.step([0,0,0]);control.step([0,0,0])
                np.testing.assert_array_equal(live._engine.current,control._engine.current)
                values.append(live._engine.current.copy());densities.append(live._engine.charge_density().charge_density)
                if n==2:live.save_direct_checkpoint(root/'checkpoint')
        with live_model.new_state(dt=dt) as restored:
            restored.restore_direct_checkpoint(root/'checkpoint');assert restored.worker_statistics()['updates']==0
            np.testing.assert_array_equal(restored._engine.charge_density().charge_density,densities[1])
            for n in range(3,steps+1):
                restored._engine._stage_grid_field(window(n),n);restored.step([0,0,0])
                np.testing.assert_array_equal(restored._engine.current,values[n-1])
                np.testing.assert_array_equal(restored._engine.charge_density().charge_density,densities[n-1])
    from salmonpy.convergence import _comparison
    electric_only=GridFieldSeries(times=prepared.times,E=E,H=np.zeros(shape),**geometry)
    electric_bundle=make('electric-only-bundle',electric_only)
    with model(electric_bundle) as electric_model:
        with electric_model.new_state(dt=dt) as electric:
            electric_values=[]
            for _ in range(steps):
                electric.step([0,0,0]);electric_values.append(electric._engine.current.copy())
    magnetic_effect=_comparison(values,electric_values,0.,0.)
    assert magnetic_effect['absolute_error']>1e-16
    thin_geometry=dict(geometry,origin=(-17.,)*3,spacing=(34.,)*3)
    thin=GridFieldSeries(times=prepared.times,E=np.zeros(shape),H=np.zeros(shape),**thin_geometry)
    thin_bundle=make('compact-stream-bundle',thin)
    thin_control=GridFieldSeries(times=prepared.times,E=E,H=H,**thin_geometry)
    thin_control_bundle=make('compact-control-bundle',thin_control)
    with model(thin_bundle) as thin_model,model(thin_control_bundle) as thin_control_model:
        with thin_model.new_state(dt=dt) as state,thin_control_model.new_state(dt=dt) as control:
            # On this single-rank fixture the compact grid covers all actual
            # halo/projector queries. It must be accepted, not over-restricted.
            for n in range(1,steps+1):
                pair=GridFieldSeries(times=[0.,dt],E=E[n:n+2],H=H[n:n+2],time_origin=n*dt,**thin_geometry)
                state._engine._stage_grid_field(pair,n);state.step([0,0,0]);control.step([0,0,0])
                np.testing.assert_array_equal(state._engine.current,control._engine.current)
    evidence=json.loads(Path(validation).read_text(encoding='utf-8'))
    evidence['grid_stream']=dict(schema='salmonpy.grid-stream-validation/1',prescribed_matches=True,
                                direct_restart_exact=True,rejection_preserves_state=True)
    receipt=root/'runtime-validation.json';receipt.write_text(json.dumps(evidence,indent=2)+'\n', encoding='utf-8')
    runtime=load_isolated_runtime(executable,receipt)
    with model(stream_bundle) as public_model:
        with public_model.new_state(dt=dt) as public:
            for n in range(1,steps+1):
                public.step_grid_field(prepared.window(step_index=n,dt=dt),step_index=n)
                np.testing.assert_array_equal(public._engine.current,values[n-1])
    np.savez(root/'response.npz',observations=values,charge_density=densities)
    summary=dict(steps=4,saved_step=2,prepared_streamed_bit_exact=True,orbital_magnetic_input=True,magnetic_effect=magnetic_effect,
        invalid_geometry_and_infinity_preserve_state=True,compact_complete_magnetic_grid_accepted=True,direct_process_exit_restart_exact=True,
        restore_extra_evolutions=0,public_method_exact=True,physical_convergence=False)
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n', encoding='utf-8');print(json.dumps(summary,indent=2))


def run_bounded(executable,bundle,validation,output):
    """Actual three-frame storage, independent table control and direct restart."""
    from isolated_worker_driver import IsolatedWorker
    from salmonpy.near_field import GridFieldSeries
    from salmonpy.isolated_tddft import _write_grid_packet,load_isolated_runtime,IsolatedTDDFTInitialState
    from salmonpy.field_input import FieldPacket,FieldValue
    import hashlib
    root=Path(output);root.mkdir(parents=True,exist_ok=False);bundle=Path(bundle)
    dt=.003;steps=20;geometry=dict(origin=(-40.,)*3,spacing=(80.,)*3,molecule_position=(.17,-.23,.31))
    E=np.zeros((steps+2,2,2,2,3));H=np.zeros_like(E)
    for n in range(1,steps+2):
        E[n]=np.array([.001,-.002,.0015])*n;E[n,:,0,:,2]+=.0001*n
        H[n]=np.array([.0002,-.0001,.00015])*n
    table=GridFieldSeries(times=np.arange(steps+2)*dt,E=E,H=H,**geometry)
    compact=GridFieldSeries(times=np.arange(3)*dt,E=E[:3],H=H[:3],**geometry)
    def prepare(name,series,streaming=False):
        folder=root/name;folder.mkdir()
        for asset in ('C_rps.dat','H_rps.dat','input.inp'):shutil.copy2(bundle/asset,folder/asset)
        shutil.copytree(bundle/'data_for_restart',folder/'data_for_restart')
        series.write(folder/'salmonpy-near-eh.dat',streaming=streaming)
        return folder
    full=prepare('table',table);live=prepare('live',compact,True)
    def worker(folder,capacity=steps):
        return IsolatedWorker(executable,folder,(folder/'input.inp').read_text(encoding='utf-8'),dt=dt,capacity=capacity,worker_mode='E3M')
    def step(state,n):
        return state.step_fields(FieldPacket(E=FieldValue([0.,0.,0.],time=n*dt,position=(0,0,0),unit='E:au')))
    def stage(state,n):
        _write_grid_packet(state.directory/'salmonpy-grid-frames.bin',table.window(step_index=n,dt=dt),n,dt)
        assert state.control('GRID_E')[:3]==(9,0,state.steps)
    with worker(full) as control:
        assert control.control('GRID_INFO_E')==(15,0,0,steps+2)
        expected=np.array([step(control,n) for n in range(1,steps+1)])
    with worker(live) as active:
        assert active.control('GRID_INFO_E')==(15,0,0,3)
        for n in range(1,steps+1):
            saved=active.capture() if n==3 else None
            old_bounds=active.control('GRID_INFO_E')
            stage(active,n)
            assert active.control('GRID_INFO_E')==(15,0,n-1,3)
            if n==3:
                assert active.control('ORBITAL_E')[1]==0
                before=(live/'salmonpy-orbital-response.bin').read_bytes()
                file=live/'salmonpy-grid-frames.bin';raw=bytearray(file.read_bytes());raw[-8:]=np.array([np.inf]).tobytes();file.write_bytes(raw)
                assert active.control('GRID_E')[1]!=0
                assert active.control('ORBITAL_E')[1]==0
                assert (live/'salmonpy-orbital-response.bin').read_bytes()==before
                active.restore(saved);assert active.control('GRID_INFO_E')==old_bounds
                active.release();stage(active,n)
            np.testing.assert_array_equal(step(active,n),expected[n-1])
            if n==1:
                assert active.control('STEP_E 0 0 0')==(0,35,1,1)
                assert active.control('PROBE_E')==(5,0,1,1)
            if n==7:
                assert active.control('SAVE_E')==(6,0,7,7)
                saved_binary=(live/'isolated-state.bin').read_bytes()
                saved_outputs={p.name:p.read_bytes() for p in live.glob('*.data')}
    again=prepare('resumed',compact,True);(again/'isolated-state.bin').write_bytes(saved_binary)
    with worker(again) as resumed:
        assert resumed.control('LOAD_E')==(7,0,7,0)
        for name,raw in saved_outputs.items():(again/name).write_bytes(raw)
        assert resumed.control('RESUME_E')==(4,0,7,0)
        resumed.steps=7;resumed.time=7*dt;resumed.dipoles=expected[6]
        assert resumed.control('GRID_INFO_E')==(15,0,6,3)
        for n in range(8,steps+1):stage(resumed,n);np.testing.assert_array_equal(step(resumed,n),expected[n-1])
        assert resumed.control('PROBE_E')==(5,0,20,13)
    capacities={}
    for capacity in (4,4000):
        folder=prepare('capacity-'+str(capacity),compact,True)
        with worker(folder,capacity) as active:
            bounds=active.control('GRID_INFO_E');assert bounds==(15,0,0,3)
            capacities[str(capacity)]=bounds[-1]
    evidence=json.loads(Path(validation).read_text(encoding='utf-8'))
    assert evidence['executable_sha256']==hashlib.sha256(Path(executable).read_bytes()).hexdigest()
    evidence['grid_stream'].update(resident_frames=3,bounded_storage_exact=True)
    receipt=root/'runtime-validation.json';receipt.write_text(json.dumps(evidence,indent=2)+'\n', encoding='utf-8')
    runtime=load_isolated_runtime(executable,receipt)
    with IsolatedTDDFTInitialState.from_salmon(live,'input.inp',runtime=runtime,max_steps=20,near_field=True) as model:
        with model.new_state(dt=dt) as public:
            try:public.step([0,0,0])
            except ValueError:pass
            else:raise AssertionError('unstaged compact update accepted')
            for n in range(1,8):public.step_grid_field(table.window(step_index=n,dt=dt),step_index=n)
            public.save_direct_checkpoint(root/'public-checkpoint')
        with model.new_state(dt=dt) as public:
            public.restore_direct_checkpoint(root/'public-checkpoint')
            assert public.worker_statistics()['updates']==0 and public.grid_storage()['resident_frames']==3
            for n in range(8,21):
                public.step_grid_field(table.window(step_index=n,dt=dt),step_index=n)
                np.testing.assert_array_equal(public._engine.current,expected[n-1])
    np.savez(root/'response.npz',observations=expected)
    summary=dict(passed=True,steps=20,resident_frames=3,capacities=capacities,prepared_table_exact=True,
        direct_process_exit_restart_exact=True,restore_extra_evolutions=0,savepoint_bounds_restored=True,
        failed_stage_preserves_magnetic_response=True,missing_pair_preserves_state=True,public_direct_restart_exact=True,
        scope='main RT E/H array only; staging/savepoint candidates need additional fixed-size storage',physical_convergence=False)
    (root/'bounded-summary.json').write_text(json.dumps(summary,indent=2)+'\n', encoding='utf-8');print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('executable','bundle','validation','output'):parser.add_argument(name)
    parser.add_argument('--bounded',action='store_true',help='validate fixed-size streamed storage and publish its evidence')
    args=parser.parse_args();(run_bounded if args.bounded else run)(args.executable,args.bundle,args.validation,args.output)
