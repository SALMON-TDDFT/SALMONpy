"""Iterate prepared molecular feedback states on a compute node.

No runtime download, source build, GS calculation or MPI initialization occurs
here. The caller prepares and owns field/state and calls the generator to compute.
One molecule and one source patch per stepper; not a multi-molecule scheduler.
"""
from salmonpy.near_field import MolecularFieldTransfer
from salmonpy.coupled import NativeEHField,MolecularFeedbackStepper


def feedback_steps(field,state,fine_grid,*,start,cells,steps,optical_steps=10,magnetic=True,
                   resume=None,checkpoint=None,checkpoint_at=None,molecular_mpi=False,restore_factory=None):
    """Yield up to the total electronic step; optionally save and stop at a boundary.

    For a prepared MolecularMPIController, set molecular_mpi=True. A disk restore
    additionally consumes restore_factory(): a fresh controller on independently
    reserved ranks, with matching inputs, timestep, capacity and decomposition.
    Molecular ranks use SALMON's existing orbital/spatial decomposition, e.g.
    (1, 2, 2, 1, 1) for orbital2 x spatial-x2: four molecular ranks.
    Each independent restore candidate needs that same four-rank layout.
    This function never launches or allocates MPI ranks. All field ranks call
    the generator in the same order. Only the field leader supplies state and
    restore_factory; other field ranks pass None for both.
    """
    from salmonpy.errors import InputError
    from salmonpy.sbe import _integer
    steps=_integer(steps,'final electronic step',1,2**31-2)
    if checkpoint_at is not None and checkpoint is None:raise InputError('checkpoint_at requires a destination')
    dt=None if state is None else state.dt
    if molecular_mpi and isinstance(field,NativeEHField):
        dt=field.context.solver_comm.bcast(dt,root=0)
    elif dt is None:
        raise InputError('a molecular state is required outside the MPI field group')
    with MolecularFieldTransfer.from_field(field,fine_grid,start=start,cells=cells,
            dt=dt,optical_steps=optical_steps,magnetic=magnetic) as transfer:
        if molecular_mpi:
            coupling=MolecularFeedbackStepper.from_mpi(field,state,transfer,restore_factory=restore_factory)
        else:
            if restore_factory is not None:raise InputError('restore_factory applies to molecular_mpi=True')
            coupling=MolecularFeedbackStepper.from_isolated(field,state,transfer)
        if resume is not None:coupling.restore_checkpoint(resume)
        if steps<coupling.step_index:raise InputError('final step is before the restored step')
        stop=steps if checkpoint_at is None else _integer(checkpoint_at,'checkpoint step',1,steps)
        if checkpoint is not None and stop<=coupling.step_index:
            raise InputError('checkpoint step must follow the restored step')
        for _ in range(coupling.step_index,steps):
            result=coupling.step()
            if checkpoint is not None and coupling.step_index==stop:
                coupling.save_checkpoint(checkpoint)
                yield result
                return
            yield result


if __name__=='__main__':
    print(__doc__)
