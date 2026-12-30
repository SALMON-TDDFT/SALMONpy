"""Local-grid LD tip and molecule: one MPI launch, six field + two electron ranks.

No nested launcher or child solver. Prepare inputs separately from execution.
The electric-dipole return is explicit; no within-interval iteration is used.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from molecular_demo_input import apply_runtime,read_configuration


def parallel_layout(size, field_grid, molecular_decomposition):
    field=tuple(field_grid);molecule=tuple(molecular_decomposition)
    if len(field)!=3 or len(molecule)!=5 or any(type(v) is not int or v<1 for v in (*field,*molecule)):
        raise ValueError('positive integer field and molecular decompositions required')
    if molecule[0]!=1:raise ValueError('an isolated molecule has one k point')
    nf=math.prod(field);nm=math.prod(molecule)
    if nf+nm!=size:raise ValueError('MPI size must equal field ranks plus molecular ranks')
    return nf,nm


class MolecularGroup:
    """Adapt the public caller-owned molecular group to the shared demo loop."""
    def __init__(self,controller):self.controller=controller;self.directory=controller.directory;self.token=None
    @property
    def dipoles(self):
        import numpy as np
        v=self.controller.observables
        return np.array([*v.electronic_change,*v.dipole,v.electron_number,
                         0. if v.internal_energy is None else v.internal_energy,float(v.internal_energy is not None)])
    def density_samples(self):
        import numpy as np
        v=self.controller.charge_density()
        return np.column_stack((v.positions,v.charge_density,v.volume_elements))
    def step_grid_field(self,window,*,step_index):
        self.controller.step_grid_field(window,step_index=step_index)
        return self.dipoles
    def capture(self):self.token=self.controller.savepoint();return self.token
    def restore(self,token):self.controller.restore_savepoint(token)
    def release(self):self.controller.release_savepoint(self.token);self.token=None
    @property
    def step_index(self):return self.controller.step_index
    def save_direct(self,directory):return self.controller.save_direct_checkpoint(directory)
    def restore_direct(self,directory):return self.controller.restore_direct_checkpoint(directory)
    def __enter__(self):return self
    def __exit__(self,*exc):self.controller.close()


def worker_directory_name(a):
    """Each feedback segment owns a new molecular work directory."""
    if a.resume is None:return 'feedback-worker'
    record=json.loads((Path(a.resume)/'checkpoint.json').read_text(encoding='utf-8'))
    step=record.get('electron_step')
    if type(step) is not int or step<1:raise ValueError('accepted electronic step required')
    return f'feedback-worker-from-{step:06d}'


def run(a):
    import demo_local_molecular_feedback as demo
    from mpi4py import MPI
    from salmonpy.isolated_tddft import run_molecular_mpi,MolecularMPIController
    from salmonpy.examples.molecular_fdtd_mpi_response import abort_on_error
    world=MPI.COMM_WORLD
    cfg=read_configuration(a.output);a.inject_retry_at=cfg['retry_step']
    # Layout overrides change execution ownership only; prepared physics stays fixed.
    cfg=dict(cfg)
    if getattr(a,'field_grid',None) is not None:cfg['field_grid']=list(a.field_grid)
    if getattr(a,'molecular_grid',None) is not None:cfg['molecular_decomposition']=list(a.molecular_grid)
    saved=tuple(cfg['molecular_decomposition']);a.molecular_decomposition=list(saved)
    nf,nm=parallel_layout(world.size,tuple(cfg['field_grid']),saved)
    with abort_on_error(world):
        if a.stage=='feedback':demo.require_incident(a.output,cfg,world)
        transport=world.Dup();group=world.Split(0 if world.rank<nf else 1,world.rank)
        try:
            name=worker_directory_name(a) if a.stage=='feedback' else None
            if a.stage=='feedback':
                if world.rank==0:demo.prepare_molecule_directory(a,cfg,name)
                world.Barrier()
                if world.rank>=nf:
                    run_molecular_mpi(a.molecular_build,group,transport,controller_rank=0,
                        work_directory=a.output/name,input_file=cfg['molecule']['input_file'],decomposition=tuple(a.molecular_decomposition))
                else:
                    def factory(args,configuration,name):
                        controller=MolecularMPIController(transport,solver_root=nf,work_directory=a.output/name,
                            dt=cfg['dt_electron'],max_steps=cfg['electron_steps'],decomposition=tuple(a.molecular_decomposition))
                        return MolecularGroup(controller)
                    demo.feedback(a,group,cfg,worker_factory=factory,compare_oneway=False,worker_name=name)
            elif world.rank<nf:
                {'incident':demo.incident,'illuminate':demo.illuminate,'radiate':demo.radiate}[a.stage](a,group,cfg)
            world.Barrier()
            if world.rank==0:
                record=a.stage if a.stop_after is None else f'{a.stage}-to-{a.stop_after:06d}'
                demo.write_json(a.output/(record+'-parallel.json'),dict(world_ranks=world.size,field_ranks=nf,
                    molecular_ranks=nm,molecular_decomposition=a.molecular_decomposition,
                    child_solver_processes=0,oneway_control=False,caller_mpi_survives=True,threads_per_rank=a.threads_per_rank))
        finally:group.Free();transport.Free()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','incident','illuminate','feedback','radiate','render'));p.add_argument('output',type=Path)
    p.add_argument('--runtime',type=Path,required=True);p.add_argument('--input',type=Path)
    p.add_argument('--render-input',type=Path)
    p.add_argument('--stop-after',type=int,metavar='N',help='save after step N: electronic for feedback, optical for illuminate/radiate')
    p.add_argument('--checkpoint',type=Path,metavar='NEW_DIRECTORY',help='new checkpoint directory for --stop-after')
    p.add_argument('--resume',type=Path,metavar='CHECKPOINT',help='continue a saved evolution stage without replay')
    p.add_argument('--field-grid',type=int,nargs=3,help='feedback execution grid; does not change prepared physical input')
    p.add_argument('--molecular-grid',type=int,nargs=5,help='feedback electronic MPI decomposition; direct resume may repartition')
    a=p.parse_args()
    if a.stage!='feedback' and (a.field_grid is not None or a.molecular_grid is not None):
        p.error('MPI layout overrides apply only to feedback')
    if a.stage=='prepare' and a.input is None:p.error('prepare requires --input INPUT.json')
    if a.stage not in ('illuminate','feedback','radiate') and (a.stop_after is not None or a.checkpoint is not None or a.resume is not None):
        p.error('--stop-after, --checkpoint and --resume require an evolution stage')
    if (a.stop_after is None)!=(a.checkpoint is None):p.error('--stop-after and --checkpoint must be given together')
    apply_runtime(a,'mpi')
    if a.stage=='prepare':
        import demo_local_molecular_feedback as demo
        demo.prepare(a);return
    if a.stage=='render':
        from render_molecular_demo import render
        render(a.output,a.analysis,render_input=a.render_input);return
    run(a)


if __name__=='__main__':main()
