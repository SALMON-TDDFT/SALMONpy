"""Use prepared nonuniform FDTD and molecular states in one Python calculation.

Prepare the molecular bundle with a matching GridFieldSeries input beforehand;
the sampling box must cover the full electronic grid and its stencil halo.
This helper advances only the caller-owned states: no SCF, downloads or builds.

    stream = FDTDFieldStream(template, optical_steps=2)
    observations = advance(field, molecule, stream, steps=4)

For MPI, pass comm to FDTDFieldStream and call advance on every field rank.
Only stream.root supplies the molecular state; other ranks pass None.
The root may supply MolecularMPIController for a separate molecular MPI group.
Those molecular ranks call run_molecular_mpi and do not enter advance or the
field communicator. The controller and molecular working directory must match.
Use FDTDMolecularState.checkpoint_target with the common checkpoint API for
joint saving and protected candidate restoration. Resume using live.field,
and close the previous bundle only after successful publication.
After direct restoration of field, molecule and stream, call advance
again with the final desired molecular step. Rejected molecular updates can
be retried at the same optical step; the helper never replays optical steps.
"""
from salmonpy.errors import InputError
from salmonpy.near_field import FDTDFieldStream


def advance(field,molecule,stream,*,steps):
    """Advance to an explicit final molecular step, returning root observations."""
    if not isinstance(stream,FDTDFieldStream):raise InputError('FDTDFieldStream required')
    if type(steps) is not int or steps<stream.step_index:raise InputError('steps must be an integer at or after the current molecular step')
    if steps==stream.step_index:return []
    final=stream.field_step_origin+(steps+1)*stream.optical_steps
    if final>field.calculation.steps:raise InputError('prepared FDTD input needs at least (steps+1)*optical_steps plus field_step_origin updates')
    def optical_until(target):
        if field.step_number>target:raise InputError('FDTD has passed the required frame; restore the matching stream and molecular state')
        while field.step_number<target:field.step()
    if not stream.primed:
        optical_until(stream.field_step_origin+stream.optical_steps)
        stream.prime(field)
    result=[]
    while stream.step_index<steps:
        optical_until(stream.field_step_origin+(stream.step_index+2)*stream.optical_steps)
        observation=stream.step(molecule,field)
        if observation is not None:result.append(observation)
    return result
