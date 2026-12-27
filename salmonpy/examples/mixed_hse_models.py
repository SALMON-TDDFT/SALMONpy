"""Ordinary layer/material-ID assembly with LD, SBE and different HSE inputs.

Explicit existing GS catalogs only; no build/download/SCF. 3D interface fixture,
not physical convergence. TDDFT production normally prefers one-dimensional setups.
"""
import time
# Include heavy imports, argument parsing, MPI startup and input preparation.
_ENTRY = time.monotonic() if __name__ == '__main__' else None

if _ENTRY is not None and __spec__ is not None:
    from salmonpy import _package_started_at
    _ENTRY = _package_started_at

import argparse
import json
from pathlib import Path
import numpy as np
from salmonpy.fast_hse import FastHSEMaterialProvider
from salmonpy.fast_hse_mpi import NativeFastHSEBackend
from salmonpy.material_response import MaterialBinding,ResponseSession
from salmonpy.materials import bind_material
from salmonpy.distributed import ParallelContext
from salmonpy.layers import assemble_native_layers
from salmonpy.examples._direct_checkpoint import DirectCheckpoints, RepartitionStepper
from salmonpy.coupled import NativeEHField,CoupledStepper
from salmonpy.geometry import Grid
from salmonpy.fdtd import PlaneWave
from salmonpy.fields import AcosPulse
from salmonpy.ld import LorentzDrude
from salmonpy.examples.mpi_mixed_multiscale import models
from salmonpy.examples._tddft_materials import load_materials
from salmonpy._coupled_checkpoint import digest


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    started_at = time.monotonic() if _ENTRY is None else _ENTRY
    from mpi4py import MPI
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('field_build','hse_build','materials','output'):p.add_argument(name,type=Path)
    p.add_argument('--layers',type=Path,default=Path(__file__).with_name('mixed_hse_models_layers.json'))
    p.add_argument('--separate',action='store_true',help='independent material MPI groups for comparison')
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--save-at',type=int)
    p.add_argument('--resume',type=Path)
    p.add_argument('--compare',type=Path)
    p.add_argument('--no-checkpoint-history', action='store_true',
                        help='save direct restart state without intermediate frames, keeping final output')
    policy = p.add_mutually_exclusive_group()
    policy.add_argument('--quarter-checkpoint', action='store_true',
                        help='opt into direct saves every max(1, floor(steps/4)) steps unless another policy is set')
    policy.add_argument('--no-default-checkpoint', action='store_true', help='no automatic saves (already the default)')
    p.add_argument('--checkpoint-interval-steps',type=int,help='save direct checkpoints and sample intermediate history every N accepted steps')
    p.add_argument('--checkpoint-clock-steps', type=int, default=1, metavar='N',
                        help='poll elapsed time every N accepted steps (default 1); allow extra wall-time margin')
    p.add_argument('--checkpoint-interval-seconds',type=float,help='periodic direct checkpoint in elapsed seconds; continue')
    p.add_argument('--stop-after-seconds',type=float,help='save a direct checkpoint and exit after this elapsed wall time')
    p.add_argument('--audit',action='store_true',help='select checked mode for field, matter and coupling')
    from salmonpy.examples.checkpoint_preflight import add_confirmation, validate_confirmation
    p.add_argument('--field-grid', nargs=3, type=int, default=(1, 1, 1))
    add_confirmation(p)
    args=p.parse_args();world=MPI.COMM_WORLD
    try:
        validate_confirmation(args)
        if min(args.field_grid) < 1:
            raise ValueError('--field-grid requires positive dimensions')
    except ValueError as exc:
        p.error(str(exc))
    mode='checked' if args.audit else 'performance'
    from salmonpy.examples._field_history import (
        checkpoint_after_step, checkpoint_schedule, periodic_checkpoint, checkpoint_advice)
    schedule = checkpoint_schedule(args, world, started_at)
    periodic = periodic_checkpoint(schedule)
    direct_save = periodic or args.save_at is not None
    sample_on_save = (schedule.interval_steps is None and
                      (schedule.interval_seconds is not None or schedule.stop_after_seconds is not None))
    if args.steps<1:p.error('positive steps required')
    if args.save_at is not None and not 0<args.save_at<args.steps:p.error('save-at must lie inside the run')
    output=args.output.resolve()
    error=None
    if world.rank==0:
        try:output.mkdir(parents=True,exist_ok=False)
        except OSError as exc:error=str(exc)
    error=world.bcast(error,root=0)
    if error:raise ValueError(error)
    inputs=load_materials(args.materials)
    grid=Grid((40,40,40),(2.,2.,2.));dt=.001
    _,sbe=models()
    available={'sbe-point':bind_material(sbe,execution_mode=mode,key='sbe-point',identity='synthetic-two-band-v1'),
        'drude':LorentzDrude(plasma_frequency=20.,strength=[1.],resonance=[0.],damping=[2.])}
    rank_settings={'sbe-point':1}
    for mid,spec in inputs.items():
        if spec.decomposition[1:]!=(1,1,1,1):p.error('HSE requires k-only decomposition')
        available[mid]=MaterialBinding(mid,
            FastHSEMaterialProvider(spec.bundle,spec.input_file,max_steps=args.steps),
            NativeFastHSEBackend(args.hse_build,output,allow_symmetry=True,execution_mode=mode,registry_model=not args.separate))
        rank_settings[mid]=spec.ranks
    layout=json.loads(args.layers.read_text(encoding='utf-8'))
    selected={entry['material_id'] for entry in layout['layers']}
    chosen=[mid for mid in inputs if mid in selected]
    group=None if args.separate else {'hse-models':chosen}
    assembly=assemble_native_layers(layout,available,grid=grid,dt=dt,steps=args.steps,
        source=PlaneWave(AcosPulse(.001,20.,.15),0,-16.),field_grid=tuple(args.field_grid),
        ranks_per_point=rank_settings,rank_budget=world.size,model_groups=group)
    if assembly.required_ranks!=world.size:p.error('launch exactly '+str(assembly.required_ranks)+' ranks')
    checkpoint_advice(world, assembly.parallel_plan, enabled=direct_save)
    signature = {'steps': args.steps, 'assembly': assembly.record()}
    if direct_save or args.resume:
        signature.update(
            field_library=json.loads(args.field_build.read_text(encoding='utf-8'))['sha256'],
            hse_library=json.loads(args.hse_build.read_text(encoding='utf-8'))['sha256'],
            assets={mid: {str(path.relative_to(spec.bundle)): digest(path)
                          for path in spec.bundle.rglob('*') if path.is_file()}
                    for mid, spec in inputs.items()})
    history=[]
    with ParallelContext.create(world,assembly.parallel_plan) as context:
        field=response=None
        try:
            field=NativeEHField(context,assembly.calculation,args.field_build,output/'field',
                               points=assembly.points,execution_mode=mode,grid=tuple(args.field_grid)) if context.group.role=='field' else None
            response=ResponseSession(context,assembly.bindings,dt=dt,execution_mode=mode)
            coupled = (RepartitionStepper if args.checkpoint_repartition else CoupledStepper)(response, field)
            if args.checkpoint_repartition:
                signature['layout'] = layout
            direct = DirectCheckpoints(world, coupled, signature, args.checkpoint_repartition)
            stop = args.save_at or args.steps
            start = direct.restore(args.resume, before=stop) if args.resume else 0
            if start:
                schedule._align_accepted_steps(start)
            from salmonpy.native_steps import native_step_targets
            targets=native_step_targets(coupled)
            from salmonpy.examples._field_history import FieldHistory
            if field is not None:
                series = FieldHistory(coupled, output, args.steps, dense_batch=schedule.interval_steps or 128)
            from salmonpy._checkpoint_frames import AnalysisHistory, needs_history
            keep_frames = direct_save and needs_history(coupled)
            if field is not None:
                if keep_frames:
                    from salmonpy.examples.molecular_fdtd_mpi_response import abort_on_error
                    with abort_on_error(world):
                        history = AnalysisHistory(
                            output, rank=world.rank, rows=coupled.current_rows,
                            interval_steps=schedule.interval_steps, on_save=sample_on_save,
                            record=schedule.record_history)
                        if start:
                            history.seed_history(coupled.checkpoint_frames, start)
                coupled.checkpoint_frames = None
            timed_save = direct.scheduled(output, history) if periodic else None
            for index in range(start,stop):
                frame=coupled.step_protected(targets)
                if frame is not None:
                    series.append(frame)
                    if keep_frames:
                        with abort_on_error(world):
                            history.capture(index+1, frame)
                if periodic and checkpoint_after_step(schedule, index+1, timed_save, retention=timed_save):
                    stop=index+1
                    break
            if args.save_at and not schedule.stopped:
                if not periodic:
                    schedule.after_step(stop, None)
                direct.save(output/'checkpoint', history)
            if field is not None:
                if keep_frames:
                    with abort_on_error(world):
                        history.close()
                saved = series.finish()
        finally:
            if response is not None:response.close()
            if field is not None:field.close()
    if world.rank==0:
        arrays={name:saved[name] for name in ('A_over_c','J_charge','E_at_points')}
        np.savez(output/'history.npz',**arrays)
        if args.compare:
            with np.load(args.compare/'history.npz') as reference:
                for key,values in arrays.items():np.testing.assert_array_equal(values,reference[key][start:stop])
        (output/'result.json').write_text(json.dumps({'status':'pass','steps':stop,'restored_step':start,
            'stopped_for_checkpoint':schedule.stopped,'native_steps_this_job':stop-start,'replayed_steps':0,'ranks':world.size,
            'separate':args.separate,'point_materials':signature['assembly']['point_materials'] if 'point_materials' in signature['assembly'] else {str(k):b.key for k,b in assembly.bindings.items()}},indent=2)+'\n', encoding='utf-8')
        print('LD/SBE/different-HSE layer assembly and protected continuation PASS')


if __name__=='__main__':main()
