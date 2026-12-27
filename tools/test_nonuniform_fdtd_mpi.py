"""Synthetic spatial FDTD contract check; launch explicitly with mpiexec.

mpiexec -n 4 python tools/test_nonuniform_fdtd_mpi.py NEW_DIRECTORY --grid 2 2 1
Run --phase save, then --phase resume in separate MPI processes for direct restart.
No electronic calculation or downloads. Outputs use the explicitly selected directory.
"""
import argparse
from dataclasses import replace
import json
import shutil
import unittest
from pathlib import Path
import numpy as np
from mpi4py import MPI
from salmonpy.fdtd import FDTDState, MPIFDTDState, CurrentSource, Boundaries
from salmonpy.ld import LorentzDrude, TensorLorentzDrude
from salmonpy.geometry import Grid, Geometry, Shape
from salmonpy.examples.fdtd_local_materials import calculation
from salmonpy.convergence import _comparison
from unittest.mock import patch
from salmonpy.errors import InputError


def fixture(volume=False, periodic=False, material="full"):
    if periodic and not volume:raise ValueError("--periodic requires --volume")
    calc=calculation()
    if material=="scalar":
        calc=replace(calc,material_ids=None,materials=(LorentzDrude(plasma_frequency=.4,strength=[.8,.2],resonance=[.6,.9],damping=[.1,.05]),))
    elif material=="diagonal":
        calc=replace(calc,material_ids=None,materials=(TensorLorentzDrude(plasma_frequency=.4,
            strength=[np.diag([.8,.9,.7])],resonance=[.6],damping=[.1],epsilon_infinity=np.diag([2,2.5,3])),))
    elif material=="mixed":
        scalar=LorentzDrude(plasma_frequency=.4,strength=[.8,.2],resonance=[.6,.9],damping=[.1,.05])
        calc=replace(calc,material_ids=None,materials=(*calc.materials,scalar))
    if not volume:return calc
    faces=(calc.geometry.grid.cell_faces[0],tuple(np.linspace(-128,128,9)),tuple(np.linspace(-128,128,9)))
    mesh=Grid(tuple(len(v)-1 for v in faces),(32,32,32),faces)
    profile=np.zeros((3,*mesh.counts[::-1]));profile[1,3:5,3:5,mesh.counts[0]//2-5]=1e-5
    shapes=(Shape('box',(64,64,64)),)
    if material=='mixed':shapes+=(Shape('box',(64,64,64),center=(128,0,0),material=2),)
    return replace(calc,material_ids=None,geometry=Geometry(mesh,shapes),
        boundaries=Boundaries(('periodic',)*6 if periodic else ('pml',)*6),
        pml_thickness=((0,0),)*3 if periodic else ((256,256),(64,64),(64,64)),
        source=CurrentSource(profile,calc.source.samples))


def sample_positions(calculation):
    axes=calculation.geometry.grid.cell_faces
    return np.array([[0.,0.,0.],*[[(v[len(v)//2]+.13*(v[len(v)//2+1]-v[len(v)//2])) if d==a else 0.
                                 for d,v in enumerate(axes)] for a in range(3)],
                     [v[0] for v in axes],[v[-1] for v in axes]])


def arrays(state,sample=False):
    fields=state.gather_fields()
    sampled=state.sample_fields(sample_positions(state.calculation) if state.rank==0 else None) if sample else None
    if state.rank:return None
    result=dict(fields=fields,history=state.history,material=state.material_history,source=state.source_history,budget=state.balance_history)
    if sample:result.update(sample_E=sampled['E'],sample_H=sampled['H'])
    return result


def verify_retry(state,checkpoint,directory):
    """Explicit synthetic test: candidates, immediate resave, corrupt late source tile."""
    comm=state._parent
    for _ in range(min(20,state.calculation.steps-state.step_number)):state.step()
    before=state.local_fields_split.copy();step=state.step_number
    directory=directory/('retry-'+''.join(map(str,state.grid)))
    state.save_checkpoint(directory/'retiled')
    with MPIFDTDState.from_checkpoint(directory/'retiled',comm=comm) as other:
        assert other.step_number==step
        np.testing.assert_array_equal(other.local_fields_split,before)
    error=None
    if comm.rank==0:
        try:
            shutil.copytree(checkpoint,directory/'bad')
            record=json.loads((checkpoint/'checkpoint.json').read_text(encoding='utf-8'))['ranks'][-1]
            (directory/'bad'/f"rank-{record['rank']:06d}"/'checkpoint.json').write_text('invalid', encoding='utf-8')
        except Exception as exc:error=str(exc)
    error=comm.bcast(error,root=0)
    if error:raise AssertionError(error)
    case = unittest.TestCase()
    with case.assertRaises(InputError):
        state.restore_checkpoint(directory / 'bad')
    assert state.step_number == step
    np.testing.assert_array_equal(state.local_fields_split, before)
    error = None
    if comm.rank == 0:
        try:
            shutil.copytree(checkpoint, directory / 'bad-metadata')
        except Exception as exc:
            error = str(exc)
    error = comm.bcast(error, root=0)
    if error:
        raise AssertionError(error)
    rejections = []
    for mutation in ('schema', 'kernel', 'step', 'ownership'):
        error = None
        if comm.rank == 0:
            try:
                invalid = json.loads((checkpoint / 'checkpoint.json').read_text(encoding='utf-8'))
                if mutation == 'schema':
                    invalid['schema'] = 'salmonpy.coordinate-fdtd-mpi-direct/999'
                elif mutation == 'kernel':
                    invalid['kernel_sha256'] = '0' * 64
                elif mutation == 'step':
                    invalid['step_number'] = True
                else:
                    invalid['ranks'][-1]['offset'][0] += 1
                (directory / 'bad-metadata/checkpoint.json').write_text(json.dumps(invalid), encoding='utf-8')
            except Exception as exc:
                error = str(exc)
        error = comm.bcast(error, root=0)
        if error:
            raise AssertionError(error)
        with case.assertRaises(InputError):
            state.restore_checkpoint(directory / 'bad-metadata')
        assert state.step_number == step
        assert state.local_fields_split.tobytes() == before.tobytes()
        rejections.append(mutation)
    state.save_checkpoint(directory / 'after-rejected')
    rank_directory = f'rank-{comm.rank:06d}'
    assert (directory / 'retiled' / rank_directory / 'state.bin').read_bytes() == (
        directory / 'after-rejected' / rank_directory / 'state.bin').read_bytes()
    state.restore_checkpoint(checkpoint)
    return {'serialized_local_state_preserved': True,
            'metadata_rejections': rejections, 'late_tile_rejected': True,
            'original_local_fields_preserved': True, 'retry_completed': True}


def measure_initialization(args,comm):
    """Fixed 64^3 synthetic input; compare startup mechanisms in separate processes."""
    import resource,platform,time
    if args.input is not None:
        if args.reference_global:raise ValueError('--input and --reference-global are exclusive')
        start=time.perf_counter()
        with MPIFDTDState.from_input(args.input,comm=comm,grid=args.grid) as state:
            assert not hasattr(state.calculation,'material_ids')
            assert not hasattr(state.calculation.source,'profile')
            rows=comm.gather(dict(rank=comm.rank,elapsed_s=time.perf_counter()-start,core=state.core,
                peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if platform.system()=='Darwin' else 1024),
                fortran_state_bytes=state.numerical_state_bytes),root=0)
            counts=state.calculation.geometry.grid.counts
        error=None
        if comm.rank==0:
            try:
                args.directory.mkdir(parents=True,exist_ok=False)
                report=dict(mode='prepared-local-input',grid=args.grid,global_counts=counts,ranks=rows,
                            input_global_maps_retained=False,
                            units='bytes; per-process lifetime peak RSS includes Python/imports and root verification')
                (args.directory/'memory.json').write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8');print(json.dumps(report),flush=True)
            except Exception as exc:error=str(exc)
        error=comm.bcast(error,root=0)
        if error:raise AssertionError(error)
        return
    widths=np.array([64.]*16+[32.]*32+[64.]*16)
    faces=np.r_[0.,np.cumsum(widths)];faces-=faces[-1]/2
    mesh=Grid((64,)*3,(32.,)*3,tuple(tuple(faces) for _ in range(3)))
    scalar=LorentzDrude(plasma_frequency=.4,strength=[.8,.2],resonance=[.6,.9],damping=[.1,.05])
    tensor=calculation().materials[0]
    profile=np.zeros((3,64,64,64));profile[1,32,32,20]=1e-5
    from salmonpy.fdtd import FDTD
    model=FDTD(Geometry(mesh,(Shape('box',(256,256,256)),Shape('box',(128,256,256),center=(384,0,0),material=2))),
               (scalar,tensor),.05,120,boundaries=Boundaries(('pml',)*6),
               source=CurrentSource(profile,np.zeros(120)),pml_thickness=((512,512),)*3)
    def reference(state):
        state._local=FDTDState(state.calculation);state._crop()
    def forbidden(*unused):raise AssertionError('global preparation forbidden')
    scope=(patch.object(MPIFDTDState,'_initialize_local',reference) if args.reference_global else
           patch.object(FDTDState,'__init__',forbidden))
    start=time.perf_counter()
    with scope:
        with model.new_state(comm=comm,grid=args.grid) as state:
            rows=comm.gather(dict(rank=comm.rank,elapsed_s=time.perf_counter()-start,core=state.core,
                peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if platform.system()=='Darwin' else 1024),
                fortran_state_bytes=state.numerical_state_bytes),root=0)
    error=None
    if comm.rank==0:
        try:
            args.directory.mkdir(parents=True,exist_ok=False)
            report=dict(mode='global-reference' if args.reference_global else 'local',grid=args.grid,
                        global_counts=mesh.counts,ranks=rows,
                        units='bytes; per-process lifetime peak RSS includes Python inputs/imports')
            (args.directory/'memory.json').write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8');print(json.dumps(report),flush=True)
        except Exception as exc:error=str(exc)
    error=comm.bcast(error,root=0)
    if error:raise AssertionError(error)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path);parser.add_argument('--grid',type=int,nargs=3,required=True)
    parser.add_argument('--phase',choices=('compare','save','resume','memory'),default='compare')
    parser.add_argument('--input',type=Path,help='memory only: shared prepared input, without constructing global maps')
    parser.add_argument('--reference-global',action='store_true',help='memory only: baseline preparation, not the production path')
    parser.add_argument('--material',choices=('scalar','diagonal','full','mixed'),default='full')
    parser.add_argument('--verify-retry',action='store_true',help='resume only: test resave, failed restore and retry')
    parser.add_argument('--steps',type=int,default=120)
    parser.add_argument('--sample-fields',action='store_true',help='compare sparse E/H interpolation, including partition faces and endpoints')
    parser.add_argument('--prepared-input',action='store_true',help='prepare external maps, verify on rank0 and read only owned tiles')
    parser.add_argument('--volume',action='store_true');parser.add_argument('--periodic',action='store_true')
    args=parser.parse_args();comm=MPI.COMM_WORLD
    if args.reference_global and args.phase!='memory':parser.error('--reference-global requires --phase memory')
    if args.input is not None and args.phase!='memory':parser.error('--input requires --phase memory')
    if args.phase=='memory':return measure_initialization(args,comm)
    calc=fixture(args.volume,args.periodic,args.material)
    if args.verify_retry and args.phase!='resume':parser.error('--verify-retry requires --phase resume')
    if args.steps!=120:
        if args.steps<53:parser.error('--steps must be at least 53')
        samples=np.zeros(args.steps);samples[:4]=calc.source.samples[:4]
        calc=replace(calc,material_ids=None,steps=args.steps,source=CurrentSource(calc.source.profile,samples))
    error=None
    if not comm.rank and args.phase!='resume':
        try:args.directory.mkdir(parents=True,exist_ok=False)
        except Exception as exc:error=str(exc)
    error=comm.bcast(error,root=0)
    if error:raise RuntimeError(error)
    if args.phase=='resume':
        saved_grid=json.loads((args.directory/'checkpoint/checkpoint.json').read_text(encoding='utf-8'))['grid']
        with patch.object(FDTDState,'__init__',side_effect=AssertionError('initialization forbidden')),patch.object(FDTDState,'step',side_effect=AssertionError('replay forbidden')):
            state=MPIFDTDState.from_checkpoint(args.directory/'checkpoint',comm=comm,grid=args.grid)
    else:
        from salmonpy.fdtd import FDTD
        with patch.object(FDTDState,'__init__',side_effect=AssertionError('global initialization forbidden')),patch.object(MPIFDTDState,'_crop',side_effect=AssertionError('global crop forbidden')),patch.object(FDTD,'input_text',side_effect=AssertionError('full input JSON forbidden')):
            if args.prepared_input:
                if comm.rank==0:calc.prepare(args.directory/'prepared')
                comm.bcast(True,root=0)
                from salmonpy.fdtd import PreparedFDTD
                scope=patch.object(PreparedFDTD,'_verify',side_effect=AssertionError('nonroot full-file verification forbidden')) if comm.rank else patch.object(FDTD,'_read_tile',side_effect=AssertionError('global maps forbidden'))
                with scope:state=MPIFDTDState.from_input(args.directory/'prepared/fdtd.json',comm=comm,grid=args.grid)
                assert not hasattr(state.calculation,'material_ids')
                assert not hasattr(state.calculation.source,'profile')
            else:state=calc.new_state(comm=comm,grid=args.grid)
    with state:
        if args.sample_fields:
            before=state.local_fields_split.tobytes();step=state.step_number
            try:state.sample_fields([[float('nan'),0.,0.]] if comm.rank==0 else None)
            except ValueError:pass
            else:raise AssertionError('nonfinite sample request accepted')
            assert state.step_number==step and state.local_fields_split.tobytes()==before
        if args.phase=='save':
            state.save_checkpoint(args.directory/'initial')
            with patch.object(FDTDState,'__init__',side_effect=AssertionError('initialization forbidden')),patch.object(FDTDState,'step',side_effect=AssertionError('replay forbidden')):
                initial=MPIFDTDState.from_checkpoint(args.directory/'initial',comm=comm)
            with initial:
                assert initial.step_number==0
                assert initial.local_fields_split.tobytes()==state.local_fields_split.tobytes()
                if comm.rank==0:
                    for name in ('history','material_history','source_history','balance_history'):
                        assert getattr(initial,name).tobytes()==getattr(state,name).tobytes(),name
            while state.step_number<53:state.step()
            state.save_checkpoint(args.directory/'checkpoint')
        if args.phase=='resume' and (args.directory/'saved-step.npz').exists():
            restored=arrays(state,args.sample_fields)
            if not comm.rank:
                with np.load(args.directory/'saved-step.npz',allow_pickle=False) as saved:
                    for key in restored:np.testing.assert_array_equal(restored[key],saved[key])
        retry_details = None
        if args.verify_retry:
            retry_details = verify_retry(state, args.directory/'checkpoint', args.directory)
        if args.phase=='save':
            saved=arrays(state,args.sample_fields)
            if not comm.rank:np.savez(args.directory/'saved-step.npz',**saved)
        while state.step_number<calc.steps:state.step()
        actual=arrays(state,args.sample_fields)
        if not comm.rank:
            comparisons={}
            if args.phase=='compare':
                with calc.new_state() as serial:
                    for _ in range(calc.steps):serial.step()
                    expected=dict(fields=serial.fields_split,history=serial.history,material=serial.material_history,
                                  source=serial.source_history,budget=serial.balance_history)
                    if args.sample_fields:
                        sampled=serial.sample_fields(sample_positions(calc))
                        expected.update(sample_E=sampled['E'],sample_H=sampled['H'])
                    for key in actual:
                        np.testing.assert_allclose(actual[key],expected[key],rtol=2e-10,atol=1e-18)
            elif args.phase=='save':np.savez(args.directory/'control.npz',**actual)
            else:
                with np.load(args.directory/'control.npz',allow_pickle=False) as expected:
                    for key in actual:
                        if list(args.grid)==saved_grid:np.testing.assert_array_equal(actual[key],expected[key])
                        else:np.testing.assert_allclose(actual[key],expected[key],rtol=2e-10,atol=1e-18)
                        comparisons[key]=_comparison(actual[key],expected[key],1e-18,2e-10)
            report=dict(phase=args.phase,grid=args.grid,volume=args.volume,periodic=args.periodic,material=args.material,steps=state.step_number,
                        passed=True,replayed_steps=0)
            if args.phase=='resume':report.update(saved_grid=saved_grid,comparisons=comparisons,restore_retry_checked=args.verify_retry, retry_details=retry_details)
            (args.directory/(args.phase+'.json')).write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8')
            print(json.dumps(report),flush=True)
    assert comm.allreduce(1)==comm.size


if __name__=='__main__':main()
