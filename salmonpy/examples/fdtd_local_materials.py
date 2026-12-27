"""Prepare coordinate-grid FDTD inputs, or explicitly run an existing input.

python -m salmonpy.examples.fdtd_local_materials prepare NEW_INPUT_DIRECTORY
python -m salmonpy.examples.fdtd_local_materials run INPUT_DIRECTORY/fdtd.json NEW_RESULTS
python -m salmonpy.examples.fdtd_local_materials resume CHECKPOINT_DIRECTORY NEW_RESULTS
Both commands use an installed calculation library; neither builds/downloads one.
Preparation never advances a field or initializes MPI. All lengths/times are atomic units.
The central fine / outer coarse grid is illustrative, not a universal prescription.
Before a research run, compare region-specific widths and cost with an all-fine
reference using the coordinate-grid planning section of FDTD_MATERIALS.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from salmonpy.fdtd import FDTD,FDTDState,MPIFDTDState,CurrentSource,Boundaries
from salmonpy.geometry import Grid,Geometry,Shape,plan_local_grid
from salmonpy.ld import TensorLorentzDrude


def calculation():
    plan=plan_local_grid([[-1024,-128,-128],[1024,128,128]],
                        [[-256,-128,-128],[256,128,128]],
                        fine_spacing=(32,128,128),coarse_spacing=(64,128,128))
    grid=Grid.from_local_plan(plan)
    material=TensorLorentzDrude(plasma_frequency=.4,
        strength=[[[.8,.1,0],[.1,.9,.2],[0,.2,.7]]],resonance=[.6],damping=[.1],
        epsilon_infinity=[[2,.1,0],[.1,2.5,.3],[0,.3,3]])
    source=np.zeros((3,*grid.counts[::-1]))
    source[1,:,:,grid.counts[0]//2-5]=1e-5
    # A short prescribed current, not a fitted experimental excitation.
    samples=np.zeros(120);samples[:4]=[.001,-.002,.001,0.]
    return FDTD(Geometry(grid,(Shape('box',(64,256,256)),)),(material,),.05,len(samples),
                boundaries=Boundaries(('pml','pml','periodic','periodic','periodic','periodic')),
                source=CurrentSource(source,samples),pml_thickness=((256,256),(0,0),(0,0)))


def main(argv=None):
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    prepare=sub.add_parser('prepare');prepare.add_argument('directory',type=Path)
    run=sub.add_parser('run');run.add_argument('input',type=Path);run.add_argument('directory',type=Path)
    resume=sub.add_parser('resume');resume.add_argument('input',type=Path);resume.add_argument('directory',type=Path)
    for command in (run,resume):
        command.add_argument('--stop-at-step',type=int)
        command.add_argument('--checkpoint',type=Path)
        command.add_argument('--sample-at',type=float,nargs=3,action='append',metavar=('X','Y','Z'),help='optional field observation position in bohr; repeat for several points')
        command.add_argument('--mpi-grid',type=int,nargs=3,metavar=('PX','PY','PZ'))
    args=parser.parse_args(argv)
    if args.action=='prepare':
        report=calculation().prepare(args.directory)
    else:
        if args.stop_at_step is not None and args.checkpoint is None:
            parser.error('--stop-at-step requires --checkpoint')
        comm=None
        if args.mpi_grid is not None:
            from mpi4py import MPI
            comm=MPI.COMM_WORLD
        state=((FDTD.from_input(args.input).new_state() if comm is None else
                MPIFDTDState.from_input(args.input,comm=comm,grid=args.mpi_grid)) if args.action=='run' else
               FDTDState.from_checkpoint(args.input) if comm is None else
               MPIFDTDState.from_checkpoint(args.input,comm=comm,grid=args.mpi_grid))
        with state:
            stop=state.calculation.steps if args.stop_at_step is None else args.stop_at_step
            if not state.step_number<=stop<=state.calculation.steps:
                parser.error('stop step must be between the current and final step')
            error=None
            if comm is None or comm.rank==0:
                try:args.directory.mkdir(parents=True,exist_ok=False)
                except Exception as exc:error=str(exc)
            if comm is not None:error=comm.bcast(error,root=0)
            if error:raise RuntimeError(error)
            while state.step_number<stop:state.step()
            if args.checkpoint is not None:state.save_checkpoint(args.checkpoint)
            sampled=None
            if args.sample_at is not None:
                sampled=(state.sample_fields(args.sample_at) if comm is None else
                         state.sample_fields(args.sample_at if comm.rank==0 else None,root=0))
            fields=state.fields_split if comm is None else state.gather_fields()
            if comm is None or comm.rank==0:
                if sampled is not None:np.savez(args.directory/'sampled-fields.npz',**sampled)
                np.savez(args.directory/'history.npz',history=state.history,material_history=state.material_history,
                         source_history=state.source_history,balance_history=state.balance_history,fields_split=fields)
            report={'status':'completed' if stop==state.calculation.steps else 'checkpointed',
                    'steps':state.step_number,'time_au':state.time,'probe_index':state.probe_index,
                    'resumed':args.action=='resume','replayed_steps':0,
                    'scope':'E/H with reciprocal tensor LD and vacuum PML',
                    'mpi_grid':args.mpi_grid}
        if comm is None or comm.rank==0:
            (args.directory/'report.json').write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8')
        if comm is not None and comm.rank!=0:return None
    print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':main()
