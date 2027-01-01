"""Native E/H with field-local LD, SBE and internally parallel TDDFT.

mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native BUILD RUNTIME GS_BUNDLE NEW_OUTPUT
Use --tddft-ranks 1 with 3 ranks for a decomposition comparison.
Use --field-grid 1 2 1 --tddft-ranks 1 with 4 ranks for distributed fields.
3D connection fixture; --field-shape changes Maxwell workload, not TDDFT precision.
"""
import time
# Include heavy imports, argument parsing, MPI startup and input preparation.
_ENTRY = time.monotonic() if __name__ == '__main__' else None

if _ENTRY is not None and __spec__ is not None:
    from salmonpy import _package_started_at
    _ENTRY = _package_started_at

import argparse
import sys
import json
import hashlib
import math
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from salmonpy.examples._direct_checkpoint import DirectCheckpoints, RepartitionStepper
from salmonpy.coupled import NativeEHField, CoupledStepper
from salmonpy.distributed import ParallelPlan, ParallelContext, SolverGroup
from salmonpy.embedded_tddft import NativeTDDFTMaterialProvider, NativeTDDFTBackend
from salmonpy.material_response import MaterialBinding, ResponseSession
from salmonpy.materials import bind_material
from salmonpy.examples._inputs import example_args, sbe_model
from salmonpy.fdtd import FDTD, FDTDMPI, PlaneWave, SalmonExecutable, Boundaries, PlaneMonitor, combine_plane_samples
from salmonpy.geometry import Grid, Geometry, Shape
from salmonpy.ld import LorentzDrude
from salmonpy.fields import AcosPulse
from salmonpy.runtime import load_runtime
from salmonpy.tddft import TDDFTInitialState


def _field_layout(shape, spacing=(2., 2., 2.)):
    shape=tuple(shape)
    if len(shape)!=3 or any(type(n) is not int or n<40 or n%2 for n in shape):
        raise ValueError('sample field-shape requires three even integers >=40')
    grid=Grid(shape,spacing)
    center=tuple(n//2 for n in shape)
    return grid,{10:(center[0]-1,*center[1:]),20:center}



def _field_models(shape, dt, steps, without_ld, *, spacing, shapes, ld_materials,
                  source, boundaries, observation_stride):
    from salmonpy.config import _identifier, _object
    grid, points = _field_layout(shape, spacing)
    models = {}
    for record in ld_materials:
        _object(record, 'LD material', ('id', 'parameters'))
        key = _identifier(record['id'], 'LD material ID')
        if key in models:
            raise ValueError('duplicate LD material ID: ' + key)
        if key in ('sbe-point', 'hse-point'):
            raise ValueError('LD material ID conflicts with an electronic material: ' + key)
        models[key] = LorentzDrude(**record['parameters'])
    pulse_record = dict(source)
    pulse = AcosPulse(**pulse_record.pop('pulse'))
    wave = PlaneWave(pulse, **pulse_record)
    geometry = Geometry(grid, () if without_ld else tuple(Shape(**item) for item in shapes))
    observations = tuple(tuple(grid.coordinates[d][point[d]] for d in range(3))
                         for point in points.values())
    calculation = FDTD(geometry, () if without_ld else tuple(models.values()), dt, steps,
                       source=wave, boundaries=Boundaries(tuple(boundaries)),
                       observations=observations, observation_stride=observation_stride)
    return calculation, points, models


def _sample_models(parameters, shape, dt, steps, *, without_ld=False):
    calculation, points, materials = _field_models(
        shape, dt, steps, without_ld, **parameters['field'])
    return calculation, points, materials, sbe_model(parameters['sbe'])


def _clock():
    try:
        value=time.perf_counter()
        return value if math.isfinite(value) else None
    except Exception:
        return None


def _loop_timing(world, elapsed, *, distributed_output):
    """Collect only for the rank-zero report. The output policy was agreed at setup."""
    if distributed_output:
        return None
    value = np.array([np.nan if elapsed is None else elapsed], dtype=np.float64)
    times = np.empty(world.size, dtype=np.float64) if world.rank == 0 else None
    world.Gather(value, times, root=0)
    if times is None:
        return None
    samples = times.tolist()
    missing = False
    for rank, seconds in enumerate(samples):
        if math.isnan(seconds):
            samples[rank] = None
            missing = True
    return dict(coupled_loop_seconds_by_rank=samples,
                coupled_loop_seconds_max=None if missing else max(samples))


def _check_grid_controls(world, error, shape, baseline, alternatives, *, layered=False):
    """Preserve the local request before applying the leader's decision."""
    choices = alternatives
    if alternatives and alternatives != 'auto':
        choices = tuple(map(tuple, alternatives))
    # Fixed grids also enter a grouping broadcast when layers are present.
    requested = tuple(shape), tuple(baseline), choices, layered
    error, reference = world.bcast((error, requested), root=0)
    if error is None and requested != reference:
        raise ValueError('field grid controls differ across ranks')
    return error


def _select_field_grid(world, plan, points, shape, baseline, alternatives):
    selected, report, _ = _select_layout(world, plan, points, shape, baseline, alternatives, None)
    return selected, report


def _select_layout(world, plan, points, shape, baseline, alternatives, assembly):
    """Broadcast the grid and grouping together, never the comparison tables."""
    if not alternatives:
        if assembly is not None:
            assembly = assembly.select_material_groups(world)
        return tuple(baseline), None, assembly
    from salmonpy._direct_response import compare_field_grids, _field_grid_alternatives, _joint_layer_grids
    decision = report = None
    if world.rank == 0:
        try:
            if alternatives == 'auto':
                alternatives = _field_grid_alternatives(shape, baseline)
            grids = [baseline, *alternatives]
            if assembly is not None and assembly.can_regroup:
                masks = {}
                report = _joint_layer_grids(plan, points, shape, grids, masks=masks)
            else:
                report = compare_field_grids(plan, points, shape, grids)
                base = report['candidates'][0]
                best = next(item for item in report['candidates'] if item['grid'] == report['selected'])
                if (best['peak_messages'], best['peak_bytes']) >= (base['peak_messages'], base['peak_bytes']):
                    report['selected'] = base['grid']
            packed = (masks[report['selected']] if report.get('paired')
                      else report.get('group_by_stripe', False))
            decision = report['selected'], packed, None
        except Exception as exc:
            decision = None, False, f'{type(exc).__name__}: {exc}'
    selected, packed, error = world.bcast(decision, root=0)
    if error:
        raise ValueError(error)
    if assembly is not None:
        assembly = assembly.with_field_layout(selected, packed)
    return selected, report, assembly


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    started_at = time.monotonic() if _ENTRY is None else _ENTRY
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('build', 'runtime', 'bundle', 'output'): parser.add_argument(name, type=Path)
    parser.add_argument('--fast-hse-build', type=Path, help='explicit fast-PR serial worker build record for hse-point')
    parser.add_argument('--fast-hse-mpi-build', type=Path, help='explicit native fast-PR host-MPI build record')
    parser.add_argument('--hierarchical-material', action='store_true',
                        help='performance mode broadcasts A by shared-memory domain by default. Also group blocking current sums by domain (may change SUM rounding)')
    parser.add_argument('--outer-execution-mode',choices=('checked','performance'),default='performance',help='outer A/J transport diagnostics; backend modes are separate')
    parser.add_argument('--hse-execution-mode',choices=('checked','performance'),default='performance',help='HSE updates (MPI library or serial worker); select outer mode separately')
    parser.add_argument('--hse-bundle', type=Path, help='optional separate fast-PR HSE GS bundle; default is BUNDLE')
    parser.add_argument('--hse-symmetry', action='store_true', help='explicit fast-PR symmetry opt-in; native HSE group1/2 with matching mode capability')
    parser.add_argument('--hse-reference-bundle', type=Path, help='explicit equivalent full-k HSE bundle for serial comparison')
    parser.add_argument('--tddft-points-per-group',type=int,default=1,help='explicit shared standard TDDFT points per native group')
    parser.add_argument('--hse-points-per-group',type=int,default=1,help='explicit shared same-model HSE points per native group')
    parser.add_argument('--hse-ranks', type=int, choices=(1, 2), default=1)
    parser.add_argument('--dt', type=float, default=.003)
    parser.add_argument('--tddft-ranks', type=int, choices=(1, 2), default=2)
    parser.add_argument('--tddft-materials',type=Path,help='offline native-tddft-materials/1 JSON: per-ID bundle, input_file, decomposition, points_per_group')
    parser.add_argument('--tddft-model-groups',type=Path,help='offline JSON mapping group IDs to TDDFT material-ID lists; one registry per group')
    parser.add_argument('--layers', type=Path, help='native-layers/1 JSON referencing sbe-point, si-tddft, hse-point, drude, lorentz')
    parser.add_argument('--run-id', default='mixed-example', help='explicit experiment/run identity; fixture default mixed-example')
    parser.add_argument('--memory-budget-gib', type=float, help='aggregate advisory memory budget across MPI ranks; warning only')
    parser.add_argument('--rank-budget', type=int, help='advisory planning budget; defaults to the launched world size')
    parser.add_argument('--field-shape', type=int, nargs=3, default=(40,40,40), help='even Maxwell grid counts >=40; electronic GS grid is unchanged')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--balance-field-grid', action='store_true',
                           help='screen axis permutations and planar decompositions for lower peak A/J traffic')
    selection.add_argument('--field-grid-candidate', type=int, nargs=3, action='append', metavar=('PX', 'PY', 'PZ'),
                           help='optional alternative decomposition with the same field rank count (repeatable)')
    parser.add_argument('--field-grid', type=int, nargs=3, default=(1, 1, 1), metavar=('PX', 'PY', 'PZ'))
    parser.add_argument('--compare', type=Path, help='compare against an existing same-physics run with another MPI decomposition')
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--planes-x',type=float,nargs=2,metavar=('FRONT','BACK'),help='opt-in transverse-periodic x planes; collect only after committed steps')
    parser.add_argument('--aj-scratch', type=Path, help='exclusive local directory for accepted A/c and J')
    parser.add_argument('--aj-interval', type=int, default=128, help='electronic steps per CSV batch')
    parser.add_argument('--plane-stride',type=int,default=16,help='explicit plane-snapshot interval; fields gathered only on these steps')
    parser.add_argument('--protect-steps', action='store_true', help='explicit whole-step numerical/ordinary-output rollback; requires current native transaction ABI')
    parser.add_argument('--without-ld', action='store_true', help='vacuum control for local LD regions')
    parser.add_argument('--save-at', type=int, help='stop after this step and save a replay checkpoint')
    parser.add_argument('--resume', type=Path, help='reconstruct and continue a replay checkpoint')
    parser.add_argument('--direct-save-at', type=int, help='save internal states and stop at this step')
    parser.add_argument('--direct-resume', type=Path, help='protected internal-state restore without replay; candidate-capable runtime required')
    parser.add_argument('--distributed-output', action='store_true',
                        help='retain distributed field intervals instead of consolidated exports and serial replay')
    parser.add_argument('--no-checkpoint-history', action='store_true',
                        help='save direct restart state without intermediate frames, keeping final output')
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument('--quarter-checkpoint', action='store_true',
                        help='opt into direct saves every max(1, floor(steps/4)) steps unless another policy is set')
    policy.add_argument('--no-default-checkpoint', action='store_true', help='no automatic saves (already the default)')
    parser.add_argument('--checkpoint-interval-steps',type=int,help='save direct checkpoints and sample intermediate history every N accepted steps')
    parser.add_argument('--checkpoint-clock-steps', type=int, default=1, metavar='N',
                        help='poll elapsed time every N accepted steps (default 1); allow extra wall-time margin')
    parser.add_argument('--checkpoint-interval-seconds',type=float,help='periodic direct checkpoint in elapsed seconds; continue')
    parser.add_argument('--stop-after-seconds',type=float,help='save a direct checkpoint and exit after this elapsed wall time')
    parser.add_argument('--field-execution-mode',choices=('checked','performance'),default='performance')
    parser.add_argument('--matter-execution-mode',choices=('checked','performance'),default='performance')
    parser.add_argument('--audit',action='store_true',help='select checked mode for field, matter and coupling')
    from salmonpy.examples.checkpoint_preflight import add_confirmation, validate_confirmation
    add_confirmation(parser)
    args, parameters = example_args(parser, 'mpi_mixed_native')
    try:
        validate_confirmation(args, replay=args.resume is not None)
    except ValueError as exc:
        parser.error(str(exc))
    if args.audit:
        args.field_execution_mode=args.matter_execution_mode=args.outer_execution_mode=args.hse_execution_mode='checked'
    if args.distributed_output and any(v is not None for v in
                                       (args.compare, args.hse_reference_bundle, args.save_at, args.resume, args.direct_save_at)):
        parser.error('--distributed-output requires a final run without replay or serial comparison')
    if args.no_checkpoint_history and args.save_at is not None:
        parser.error('--save-at requires replay history; use --direct-save-at with --no-checkpoint-history')
    if args.direct_save_at is not None and not 0 < args.direct_save_at < args.steps:
        parser.error('direct-save-at must be between zero and steps')
    if (args.direct_save_at is not None or args.direct_resume is not None) and (args.save_at is not None or args.resume is not None):
        parser.error('direct and replay checkpoint options cannot be mixed')
    if args.save_at is not None and not 0 < args.save_at < args.steps:
        parser.error('save-at must be between zero and steps')
    if args.layers is not None and args.without_ld: parser.error('express vacuum in the layout; do not combine --layers with --without-ld')
    if not np.isfinite(args.dt) or args.dt <= 0: parser.error('positive finite dt required')
    if (args.fast_hse_build is not None or args.fast_hse_mpi_build is not None) and args.layers is None:
        parser.error('fast HSE requires an explicit layer layout')
    if args.hse_bundle is not None and args.fast_hse_build is None:
        parser.error('--hse-bundle requires --fast-hse-build')
    if args.hse_symmetry and (args.fast_hse_mpi_build is None or args.hse_reference_bundle is None):
        parser.error('--hse-symmetry requires native HSE and --hse-reference-bundle')
    if args.hse_reference_bundle is not None and not args.hse_symmetry:
        parser.error('--hse-reference-bundle requires --hse-symmetry')
    if args.tddft_materials is not None and args.layers is None:parser.error('tddft-materials requires --layers')
    if args.tddft_points_per_group<1:parser.error('positive tddft-points-per-group required')
    if args.tddft_points_per_group>1 and args.layers is None:parser.error('tddft grouping requires --layers')
    if args.hse_points_per_group<1 or (args.hse_points_per_group>1 and args.fast_hse_mpi_build is None):
        parser.error('positive hse-points-per-group; grouping requires fast-hse-mpi-build')
    if args.hse_ranks != 1 and args.fast_hse_mpi_build is None:
        parser.error('hse-ranks > 1 requires --fast-hse-mpi-build')
    if args.memory_budget_gib is not None and (not np.isfinite(args.memory_budget_gib) or args.memory_budget_gib <= 0):
        parser.error('positive finite memory-budget-gib required')
    if args.steps < 1: parser.error('positive steps required')
    if args.plane_stride<1:parser.error('positive plane-stride required')
    if any(v < 1 for v in args.field_grid): parser.error('positive field-grid entries required')
    field_ranks = int(np.prod(args.field_grid))
    if args.distributed_output and (field_ranks < 2 or args.outer_execution_mode != 'performance'):
        parser.error('--distributed-output requires multiple field ranks and performance outer coupling')
    try:
        calculation, points, ld_models, sbe = _sample_models(
            parameters, args.field_shape, args.dt, args.steps,
            without_ld=args.without_ld or args.layers is not None)
    except (ValueError, TypeError, KeyError) as exc:
        parser.error('example conditions: ' + str(exc))
    grid = calculation.geometry.grid
    sbe_digest = hashlib.sha256(
        b''.join(np.asarray(getattr(sbe, key)).tobytes() for key in
                 ('eigen', 'momentum', 'nonlocal_velocity', 'weights', 'lattice'))
        + repr((sbe.electrons, sbe.correction_order, sbe.nonlocal_correction)).encode()).hexdigest()
    from mpi4py import MPI
    world = MPI.COMM_WORLD
    from salmonpy.examples._field_history import (
        checkpoint_after_step, checkpoint_schedule, periodic_checkpoint, checkpoint_advice)
    schedule = checkpoint_schedule(args, world, started_at, replay=args.resume is not None)
    periodic = periodic_checkpoint(schedule)
    direct_save = periodic or args.direct_save_at is not None
    sample_on_save = (schedule.interval_steps is None and
                      (schedule.interval_seconds is not None or schedule.stop_after_seconds is not None))
    if any(v is not None for v in (schedule.interval_steps,args.checkpoint_interval_seconds,args.stop_after_seconds)) and (args.save_at is not None or args.resume is not None):
        parser.error('timed checkpoints use direct save/resume; do not combine with replay checkpoint options')
    # Coordinate output admission before any barrier/solver initialization.
    output = args.output.resolve()
    error = None
    if world.rank == 0:
        try:
            output.mkdir(parents=True, exist_ok=False)
            conditions = {'parameters': parameters, 'effective_controls': {
                'distributed_output': args.distributed_output,
                'dt': args.dt, 'steps': args.steps, 'field_shape': list(args.field_shape),
                'field_grid': list(args.field_grid), 'without_ld': args.without_ld,
                'layers': None if args.layers is None else str(args.layers)}}
            if not args.field_grid_candidate and not args.balance_field_grid:
                with (output / 'conditions.json').open('x', encoding='utf-8') as stream:
                    json.dump(conditions, stream, ensure_ascii=False, indent=2, allow_nan=False)
                    stream.write('\n')
        except Exception as exc:
            error = {'phase': 'output-directory', 'type': type(exc).__name__, 'message': str(exc)}
    candidates = 'auto' if args.balance_field_grid else args.field_grid_candidate
    try:
        error = _check_grid_controls(world, error, args.field_shape, args.field_grid, candidates,
                                     layered=args.layers is not None)
    except ValueError as exc:
        print(f'rank {world.rank}: {exc}', file=sys.stderr, flush=True)
        world.Abort(1)
        raise
    if error is not None:
        if world.rank == 0:print(json.dumps({'status': 'failed', 'error': error, 'solver_started': False}))
        raise SystemExit(2)
    try:
        if args.layers is None and world.size != field_ranks + 1 + args.tddft_ranks:
            raise ValueError('launch product(field-grid) + 1 + tddft-ranks MPI ranks')
        dt = args.dt
        geometry = calculation.geometry
        layout = json.loads(args.layers.read_text(encoding='utf-8')) if args.layers is not None else None
        if args.layers is not None and not isinstance(layout, dict):
            raise ValueError('--layers requires a layer layout object')
        model_groups = json.loads(args.tddft_model_groups.read_text(encoding='utf-8')) if args.tddft_model_groups is not None else None
        if model_groups is not None and layout is None:raise ValueError('model groups require --layers')
        if model_groups is not None and not isinstance(model_groups,dict):raise ValueError('model groups mapping required')
        grouped_materials={mid for mids in (model_groups or {}).values() for mid in mids}
        selected = {layer['material_id'] for layer in layout.get('layers', [])} if layout is not None else {'sbe-point','si-tddft'}
        if args.hse_symmetry and 'hse-point' not in selected:
            raise ValueError('--hse-symmetry requires an hse-point layer')
        if args.hse_bundle is not None and 'hse-point' not in selected:
            raise ValueError('--hse-bundle requires an hse-point layer')
        available = dict(ld_models)
        if 'sbe-point' in selected:
            available['sbe-point'] = bind_material(sbe, execution_mode=args.matter_execution_mode, key='sbe-point', identity='SALMON-SBE-velocity:' + sbe_digest)
        from salmonpy.examples._tddft_materials import MaterialInput,load_materials
        standard_inputs={'si-tddft':MaterialInput(args.bundle.resolve(),'rt.inp',
                         (1,args.tddft_ranks,1,1,1),args.tddft_points_per_group)}
        if args.tddft_materials is not None:standard_inputs.update(load_materials(args.tddft_materials))
        standard_inputs={key:value for key,value in standard_inputs.items() if key in selected}
        for key,spec in standard_inputs.items():
            if key in ld_models:
                raise ValueError('LD material ID conflicts with TDDFT material: ' + key)
            available[key]=MaterialBinding(key,
                NativeTDDFTMaterialProvider(spec.bundle,spec.input_file,max_steps=args.steps),
                NativeTDDFTBackend(args.build,output,decomposition=spec.decomposition,execution_mode=args.matter_execution_mode,
                                   shared_model=spec.points_per_group>1 and key not in grouped_materials,
                                   registry_model=key in grouped_materials))
        if 'hse-point' in selected:
            if args.fast_hse_build is None: raise ValueError('hse-point requires --fast-hse-build')
            from salmonpy.fast_hse import FastHSEMaterialProvider, FastHSEResponseBackend
            from salmonpy.fast_hse_mpi import NativeFastHSEBackend
            available['hse-point'] = MaterialBinding('hse-point',
                FastHSEMaterialProvider(args.hse_bundle or args.bundle, 'rt.inp', max_steps=args.steps),
                (FastHSEResponseBackend(args.fast_hse_build, output,execution_mode=args.hse_execution_mode) if args.fast_hse_mpi_build is None
                 else NativeFastHSEBackend(args.fast_hse_mpi_build, output, allow_symmetry=args.hse_symmetry, shared_model=args.hse_points_per_group>1,execution_mode=args.hse_execution_mode)))
        assembly = None
        if layout is None:
            bindings = {10: available['sbe-point'], 20: available['si-tddft']}
            plan = ParallelPlan((SolverGroup('field', tuple(range(field_ranks)), role='field'),
                                 SolverGroup('sbe', (field_ranks,), point_ids=(10,)),
                                 SolverGroup('tddft', tuple(range(field_ranks+1, world.size)), point_ids=(20,))))
        else:
            from salmonpy.layers import assemble_native_layers
            rank_settings = {key: count for key, count in {'sbe-point': 1, 'hse-point': args.hse_ranks,
                             **{key:spec.ranks for key,spec in standard_inputs.items()}}.items() if key in selected}
            assembly = assemble_native_layers(layout, available,
                grid=grid, dt=dt, steps=args.steps, source=calculation.source, field_grid=tuple(args.field_grid),
                ranks_per_point=rank_settings, rank_budget=args.rank_budget if args.rank_budget is not None else world.size,
                points_per_group=({**{key:spec.points_per_group for key,spec in standard_inputs.items() if spec.points_per_group>1 and key not in grouped_materials},
                                   **({'hse-point':args.hse_points_per_group} if args.hse_points_per_group>1 else {})} or None),model_groups=model_groups)
            if assembly.required_ranks != world.size:
                raise ValueError(f"launch exactly {assembly.required_ranks} ranks for this layout")
            calculation = assembly.calculation; geometry = calculation.geometry
            points = assembly.points; bindings = assembly.bindings; plan = assembly.parallel_plan
        selected_grid, comparison, assembly = _select_layout(
            world, plan, points, grid.counts, args.field_grid, candidates, assembly)
        if assembly is not None:
            plan = assembly.parallel_plan
        if candidates:
            args.field_grid = selected_grid
            if world.rank == 0:
                conditions['effective_controls']['field_grid'] = list(selected_grid)
                conditions['field_grid_comparison'] = comparison
                with (output / 'conditions.json').open('x', encoding='utf-8') as stream:
                    json.dump(conditions, stream, ensure_ascii=False, indent=2, allow_nan=False)
                    stream.write('\n')
        checkpoint_advice(world, plan, enabled=direct_save)
        # Replay checkpoints deliberately reconstruct native hidden histories from zero.
        # Bind to input bytes and the native library, excluding output-directory identities.
        def digest_file(path):
            h = hashlib.sha256()
            with Path(path).open('rb') as stream:
                for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
            return h.hexdigest()
        build = json.loads(args.build.read_text(encoding='utf-8'))
        assets = {}
        if (args.tddft_materials is None and 'si-tddft' in selected) or ('hse-point' in selected and args.hse_bundle is None):
            assets = {str(p.relative_to(args.bundle)): digest_file(p)
                      for p in sorted(args.bundle.rglob('*')) if p.is_file()}
        if args.planes_x is not None:
            calculation=replace(calculation,
                boundaries=Boundaries(('pml','pml','periodic','periodic','periodic','periodic')),
                planes=tuple(PlaneMonitor(0,x) for x in args.planes_x))
        signature = {'input': FDTDMPI(tuple(args.field_grid)).input_text(calculation),
                     'points': {str(k): list(v) for k,v in points.items()},
                     'materials': {str(k): v.key for k,v in bindings.items()},
                     'library': digest_file(build['library']), 'assets': assets,
                     'field_grid': list(args.field_grid), 'tddft_ranks': args.tddft_ranks,
                     'layout': layout, 'steps': args.steps,
                     'sbe_model': sbe_digest}
        if assembly is not None and assembly.material_grouping is not None:
            signature['material_grouping'] = assembly.material_grouping
        if model_groups is not None:signature['tddft_model_groups']=model_groups
        if args.tddft_points_per_group>1:signature['tddft_points_per_group']=args.tddft_points_per_group
        if args.tddft_materials is not None:
            signature.pop('tddft_ranks',None)
            signature.pop('tddft_points_per_group',None)
            signature['standard_material_inputs']={key:{'input_file':spec.input_file,
                'decomposition':list(spec.decomposition),'points_per_group':spec.points_per_group,
                'assets':{str(p.relative_to(spec.bundle)):digest_file(p)
                    for p in sorted(spec.bundle.rglob('*')) if p.is_file()}}
                for key,spec in standard_inputs.items()}
        if 'hse-point' in selected:
            signature['fast_hse_backend'] = available['hse-point'].backend.identity
            signature['hse_ranks'] = args.hse_ranks
            if args.hse_points_per_group>1:signature['hse_points_per_group']=args.hse_points_per_group
            if args.hse_symmetry:
                signature['hse_symmetry'] = True
                signature['hse_reference_assets'] = {str(p.relative_to(args.hse_reference_bundle)): digest_file(p)
                    for p in sorted(args.hse_reference_bundle.rglob('*')) if p.is_file()}
            if args.hse_bundle is not None:
                signature['hse_assets'] = {str(p.relative_to(args.hse_bundle)): digest_file(p)
                    for p in sorted(args.hse_bundle.rglob('*')) if p.is_file()}
        restored = None
        if args.resume is not None:
            metadata = json.loads((args.resume/'checkpoint.json').read_text(encoding='utf-8'))
            if metadata.get('schema') != 'salmonpy.native-replay/2' or metadata['signature'] != signature:
                raise ValueError('replay checkpoint input/library/topology differs')
            if digest_file(args.resume/'history.npz') != metadata['history_sha256']:
                raise ValueError('replay checkpoint checksum mismatch')
            with np.load(args.resume/'history.npz', allow_pickle=False) as archive:
                restored = {k: archive[k].copy() for k in ('A_over_c','E_at_points','J_charge')}
            if not 0 < metadata['step'] < args.steps or any(v.shape != (metadata['step'],len(points),3) for v in restored.values()):
                raise ValueError('invalid replay checkpoint step/shape')
        history = []
        context = ParallelContext.create(world, plan)
        budget=None if args.memory_budget_gib is None else int(args.memory_budget_gib*2**30)
        # Two fixed-width counters replace one budget entry per rank.
        counts = np.empty(2, dtype=np.int64)
        world.Allreduce(np.array([budget is not None, args.distributed_output], dtype=np.int64),
                        counts, op=MPI.SUM)
        if counts[1] not in (0, world.size):
            raise ValueError('distributed output policies differ')
        memory_enabled = bool(counts[0])
        memory_reports=None
        memory_path=output/'memory-advice.json'
        if memory_enabled:
            from salmonpy._memory_advice import _MemoryLog, initial_advice
            memory_reports=_MemoryLog()
            material_key=bindings[context.group.point_ids[0]].key if context.group.point_ids else None
            advice_bundle=(standard_inputs[material_key].bundle if material_key in standard_inputs else
                           (args.hse_bundle or args.bundle) if material_key=='hse-point' else args.bundle)
            initial_advice(world,context,calculation,advice_bundle,
                    tuple(args.field_grid),sbe,budget,memory_reports,memory_path,
                           kind="field" if context.group.role=="field" else bindings[context.group.point_ids[0]].key,
                           protected_steps=args.protect_steps)
        field = None
        if context.group.role == 'field':
            field = NativeEHField(context, calculation, args.build, output/'field', points=points, grid=tuple(args.field_grid), execution_mode=args.field_execution_mode)
        point_record=point_map=constitutive_identity=None
        from salmonpy.examples._mixed_identity import sample_records
        ld_records={}
        if assembly is None:
            ld_definitions={} if args.without_ld else {mid: asdict(model.config) for mid, model in ld_models.items()}
            cell_ids={} if args.without_ld else {str(i): mid for i, mid in enumerate(ld_models, 1)}
        else:
            ar=assembly.record(include_points=False)
            ld_definitions={mid:entry['parameters'] for mid,entry in ar['materials'].items() if entry['kind']=='ld'}
            ld_records={mid:entry.get('material_record') for mid,entry in ar['materials'].items() if entry['kind']=='ld'}
            cell_ids={str(number):mid for mid,number in ar['constitutive_material_ids'].items()}
        point_record,point_map,constitutive_identity=sample_records(args.run_id,signature,points,bindings,
            constitutive=ld_definitions,cell_ids=cell_ids,assembly=assembly,constitutive_records=ld_records)
        session = ResponseSession(context, bindings, dt=dt,point_record=point_record,point_map=point_map,execution_mode=args.outer_execution_mode,
                                  hierarchical_material=args.hierarchical_material)
        for point,binding in bindings.items():
            if binding.key=='hse-point' and np.max(np.abs(session.initial_current[point]))>1e-12:
                raise ValueError('zero-initial FDTD requires negligible initial HSE current (<=1e-12 au); prepare a zero-current initial state')
        coupled = (RepartitionStepper if args.checkpoint_repartition else CoupledStepper)(session, field)
        direct = DirectCheckpoints(world, coupled, signature, args.checkpoint_repartition)
        if constitutive_identity is not None:
            coupled.constitutive_identity=constitutive_identity
        from salmonpy._coupled_checkpoint import checkpoint_identity
        identity=checkpoint_identity(coupled)
        if args.resume is not None:
            from salmonpy._coupled_checkpoint import check_identity
            check_identity(identity,metadata.get('identity'),metadata['schema'])
        error=None
        if world.rank==0:
            try:(output/'identity.json').write_text(json.dumps(identity,indent=2)+'\n', encoding='utf-8')
            except Exception as exc:error=str(exc)
        session.agree(error)
        coupled.memory_budget_bytes=budget
        coupled.memory_report_path=memory_path
        coupled.memory_reports=memory_reports if memory_enabled else None
        if memory_enabled:
            from salmonpy._memory_advice import live_advice
            live_advice(world,budget,memory_reports,memory_path,
                        children=any(hasattr(state,"_process") for state in session.states.values()))
        start = 0
        prior_samples = None
        stop = args.direct_save_at or args.save_at or args.steps
        if args.direct_resume is not None:
            start = direct.restore(args.direct_resume, before=stop)
            if field is not None:
                history = coupled.checkpoint_frames
                for frame in history:
                    for key in frame:
                        if isinstance(frame[key], list): frame[key] = np.asarray(frame[key])
                if len(history) != start:
                    prior_samples = getattr(history, 'sample_steps', None)
                    if prior_samples is None:
                        raise ValueError('checkpoint frame count mismatch')
        if start:
            schedule._align_accepted_steps(start)
        if restored is not None and stop <= metadata['step']:
            raise ValueError('save-at must advance beyond the resumed checkpoint')
        step_targets=None
        if args.protect_steps:
            from salmonpy.native_steps import native_step_targets
            step_targets=native_step_targets(coupled)
        from salmonpy.examples._field_history import FieldHistory, scratch
        from salmonpy._checkpoint_frames import AnalysisHistory, needs_history
        keep_frames = direct_save and needs_history(coupled)
        export = field is not None and args.direct_save_at is None
        if export:
            series = FieldHistory(coupled, output, args.steps, sharded=args.distributed_output,
                                  dense_batch=schedule.interval_steps or 128)
            for frame in history:
                series.append(frame)
        if field is not None:
            if keep_frames:
                scratch_history = AnalysisHistory(
                    output, rank=world.rank, rows=coupled.current_rows,
                    interval_steps=schedule.interval_steps, on_save=sample_on_save,
                    record=schedule.record_history)
                scratch_history.seed_history(history, start)
                history = scratch_history
            else:
                history = []
            coupled.checkpoint_frames = None
            frame = None
        plane_history=[]
        if args.planes_x is not None and field is not None and start%args.plane_stride==0:
            sample=field.sample_planes()
            if sample:plane_history.append(sample)
        observations = None
        if args.aj_scratch is not None:
            from salmonpy.aj_observations import CoupledObservations
            observations = CoupledObservations(
                coupled, world, args.aj_scratch, stop, interval=args.aj_interval,
                replay_through=metadata['step'] if restored is not None else 0)
        loop_start=_clock()
        timed_save = direct.scheduled(output, history) if periodic else None
        for index in range(start, stop):
            replay = restored is not None and index < metadata['step']
            want_frame = export or replay or (keep_frames and history.needs_frame(index+1))
            frame = (coupled.step_protected(step_targets, return_frame=want_frame)
                     if step_targets is not None else coupled.step(return_frame=want_frame))
            if observations is not None:
                observations.record()
            # Whole-step guards have committed/released before any observer runs.
            if args.planes_x is not None and field is not None and (index+1)%args.plane_stride==0:
                sample=field.sample_planes()
                if sample:plane_history.append(sample)
            if frame is not None:
                if replay:
                    for key, values in restored.items():
                        rows = coupled.current_rows
                        np.testing.assert_array_equal(frame[key], values[index] if rows is None else values[index][rows])
                if export:
                    series.append(frame)
            if keep_frames:
                history.capture(index+1, frame)
            if periodic and checkpoint_after_step(schedule, index+1, timed_save, retention=timed_save):
                stop=index+1
                break
        if observations is not None:
            observations.finish(stopped_at=stop)
        loop_end=_clock()
        elapsed=None if loop_start is None or loop_end is None else loop_end-loop_start
        if args.direct_save_at is not None and not schedule.stopped:
            if not periodic:
                schedule.after_step(stop, None)  # Budget only. The driver writes below.
            destination = output/'direct-checkpoint'
            direct.save(destination, history)
        if field is not None and keep_frames:
            history.close()
        if export and not schedule.stopped:
            saved = series.finish()
        if not args.distributed_output and identity is not None and args.direct_save_at is None and args.save_at is None and not schedule.stopped:
            arrays=destination=axes=info=None
            if world.rank==0:
                destination=output/'point-response'
                arrays={key:saved[source]
                        for key,source in (('A_over_c','A_over_c'),('E','E_at_points'),('j','J_charge'))}
                axes={key:1 for key in arrays}
                info={'mixed_identity':identity,'units':{'A_over_c':'A/c:au','E':'E:au','j':'charge-current-density:au'}}
                if prior_samples is not None:
                    info['accepted_steps'] = prior_samples + list(range(start+1, stop+1))
            session.save_arrays(destination,arrays,point_axes=axes,metadata=info)
        if args.direct_save_at is None and args.save_at is None and not schedule.stopped:
            communication = session.communication_report(writer_only=True)
        if memory_enabled:
            live_advice(world,budget,memory_reports,memory_path,
                        children=any(hasattr(state,"_process") for state in session.states.values()),
                        label='mixed_segment_end')
        if plane_history:
            try:
                from salmonpy.outputs import save_arrays
                planes=combine_plane_samples(*plane_history);arrays={}
                for number,plane in enumerate(planes):
                    arrays.update({f'plane{number}_E':plane.E,f'plane{number}_H':plane.H,
                        f'plane{number}_time':plane.time,f'plane{number}_area':plane.area_weights})
                    for d,coordinate in enumerate(plane.coordinates):arrays[f'plane{number}_coordinate{d}']=coordinate
                save_arrays(output/'plane-series',arrays,metadata=dict(units='atomic_gaussian',
                    schema='salmonpy.embedded-planes/1',step_interval=args.plane_stride,
                    planes=[dict(axis=p.axis,position=p.position) for p in planes]))
            except Exception as exc:
                import warnings
                warnings.warn(f'Plane archive unavailable; calculation results retained: {exc}',UserWarning)
        session.close()
        if field is not None: field.close()
        context.close()
        if args.direct_save_at is not None or schedule.stopped:
            if world.rank == 0: print(output/f'checkpoint-{stop:08d}' if schedule.stopped else output/'direct-checkpoint')
            return
        if args.save_at is not None:
            schedule.after_step(stop, None)  # Check again at the replay output boundary.
            if world.rank == 0:
                checkpoint = output/'checkpoint'
                checkpoint.mkdir()
                np.savez(checkpoint/'history.npz', **{key: saved[key]
                         for key in ('A_over_c','E_at_points','J_charge')})
                (checkpoint/'checkpoint.json').write_text(json.dumps({
                    'schema': 'salmonpy.native-replay/2', 'identity': identity, 'step': stop,
                    'signature': signature, 'history_sha256': digest_file(checkpoint/'history.npz')}, indent=2)+'\n', encoding='utf-8')
                print(checkpoint)
            world.Barrier()
            return
        timing = _loop_timing(world, elapsed, distributed_output=args.distributed_output)
        if args.distributed_output:
            if world.rank == 0:
                saved.update(status='distributed_output', steps=stop, restored_step=start,
                             serial_validation='not requested', identity_file='identity.json',
                             units='atomic units')
                if prior_samples is not None:
                    saved['accepted_steps'] = prior_samples + list(range(start+1, stop+1))
                pending = output/'.result.json'
                with pending.open('x', encoding='utf-8') as stream:
                    json.dump(saved, stream, allow_nan=False)
                pending.replace(output/'result.json')
                print(output)
            return
        # Native lifetimes are finished; replay material drives in independent serial states.
        if world.rank == 0:
            A, j, E = saved['A_over_c'], saved['J_charge'], saved['E_at_points']
            if prior_samples is not None:
                # Serial replay requires every historical drive. Never invent the missing ones.
                indices = np.asarray(prior_samples + list(range(start+1, stop+1)), dtype=np.int64)
                if args.compare is not None:
                    with np.load(args.compare/'response.npz') as reference:
                        np.testing.assert_array_equal(reference['point_ids'], list(points))
                        positions = indices - 1
                        if 'accepted_steps' in reference:
                            np.testing.assert_array_equal(reference['accepted_steps'], indices)
                            positions = slice(None)
                        for key, actual in (('A_over_c', A), ('E', E), ('j', j)):
                            np.testing.assert_allclose(actual, reference[key][positions], rtol=2e-10, atol=1e-12)
                np.savez(output/'response.npz', point_ids=list(points), accepted_steps=indices, A_over_c=A, E=E, j=j)
                (output/'result.json').write_text(json.dumps(dict(status='sampled_history', steps=stop,
                    restored_step=start, samples=len(indices), replayed_steps=0,
                    serial_validation='unavailable: sampled checkpoint lacks intervening drives')), encoding='utf-8')
                print(output)
                return
            def maxima(values, other=None):
                result = np.zeros(len(points))
                for start_row in range(0, len(values), 128):
                    block = values[start_row:start_row+128]
                    if other is not None:
                        block = block - other[start_row:start_row+128]
                    np.maximum(result, np.max(np.abs(block), axis=(0, 2)), out=result)
                return result
            peaks = maxima(j)
            if not np.all(peaks > 0): raise AssertionError('nonzero response required for both electronic materials')
            replay = scratch(output, j.shape)
            initials = {}
            try:
                for key,spec in standard_inputs.items():
                    initials[key]=TDDFTInitialState.from_salmon(spec.bundle,spec.input_file,
                        executable=(SalmonExecutable(args.runtime,digest_file(args.runtime))
                            if args.runtime.is_file() else load_runtime(args.runtime)),
                        max_steps=args.steps,threads=1)
                for column, point in enumerate(points):
                    is_sbe = bindings[point].key == 'sbe-point'
                    is_hse = bindings[point].key == 'hse-point'
                    if is_hse:
                        from types import SimpleNamespace
                        from salmonpy.material_response import SolverContext
                        local = SolverContext(SimpleNamespace(rank=0,size=1),'serial-reference',(point,))
                        binding = bindings[point]
                        from salmonpy.fast_hse import FastHSEResponseBackend
                        reference = FastHSEResponseBackend(args.fast_hse_build, output,execution_mode=args.hse_execution_mode)
                        if args.hse_reference_bundle is not None:
                            from salmonpy.fast_hse import FastHSEMaterialProvider
                            reference_provider = FastHSEMaterialProvider(args.hse_reference_bundle, max_steps=args.steps)
                        else:
                            reference_provider = binding.provider
                        state = reference.create_state(reference_provider.prepare(local),point,dt,local)
                    else: state = sbe.new_state(dt=dt,execution_mode=args.matter_execution_mode) if is_sbe else initials[bindings[point].key].new_state(dt=dt,execution_mode=args.matter_execution_mode)
                    try:
                        old = np.zeros(3)
                        for n in range(args.steps):
                            replay[n, column] = state.advance(old,A[n,column]) if is_hse else state.step(A[n,column])
                            old = A[n,column].copy()
                    finally: state.close()
                    if is_sbe: np.testing.assert_array_equal(j[:, column], replay[:, column])
                    else: np.testing.assert_allclose(j[:, column], replay[:, column], rtol=2e-10, atol=2e-12)
            finally:
                for initial in initials.values():initial.close()
            previous = np.zeros((len(points), 3)); old_A = np.zeros((len(points), 3))
            for n, frame in enumerate(series.frames(), 1):
                np.testing.assert_array_equal(frame['J_previous'], previous)
                np.testing.assert_allclose(frame['A_over_c'], old_A-dt*frame['E_at_points'], rtol=0, atol=1e-18)
                if frame['electronic_field_clock'] != (n+.5)*dt: raise AssertionError('electronic clock shifted')
                previous = frame['J_charge']; old_A = frame['A_over_c']
            np.savez(output/'response.npz', point_ids=list(points), A_over_c=A, E=E, j=j, serial_replay=replay)
            ids, counts = np.unique(geometry.material_ids(), return_counts=True)
            report = {'status': 'passed', 'protected_steps': args.protect_steps, 'steps': args.steps, 'dt': dt, 'tddft_ranks': standard_inputs['si-tddft'].ranks if 'si-tddft' in standard_inputs else 0, 'field_grid': list(args.field_grid),
                      'point_materials': {str(p): bindings[p].key for p in points},
                      'initial_charge_current': session.initial_current,
                      'outer_mpi_ranks':world.size,
                      'field_shape':list(grid.counts),
                      **timing,
                      'serial_hse_workers':sum(b.key=='hse-point' for b in bindings.values()) if args.fast_hse_mpi_build is None else 0,
                      'hse_internal_mpi':args.fast_hse_mpi_build is not None,
                      'hse_k_ranks':args.hse_ranks,
                      'hse_symmetry':args.hse_symmetry,
                      'constitutive_cell_counts': dict(zip(map(str, ids.tolist()), counts.tolist())),
                      'ld_materials': {} if args.without_ld else {str(i): key for i, key in enumerate(ld_models, 1)},
                      'maximum_abs_current': peaks.tolist(), 'maximum_replay_error': maxima(j, replay).tolist(),
                      'timing': coupled.timing, 'communication': communication,
                      'native_steps_this_job': stop-start, 'restored_step': start,
                      'checkpoint_validation': getattr(coupled, 'checkpoint_validation', None),
                      'identity':identity,
                      'scope': 'tiny native E/H fixture; fixed-binary/input/topology restart; no physical convergence claim'}
            if args.tddft_materials is not None:
                report['standard_material_inputs'] = signature['standard_material_inputs']
            if assembly is not None:
                report['assembly'] = assembly.record()
                report['ld_materials'] = {str(v): k for k, v in report['assembly']['constitutive_material_ids'].items()}
            if args.compare is not None:
                expected = json.loads((args.compare/'result.json').read_text(encoding='utf-8'))
                if expected.get('status') != 'passed': raise ValueError('successful comparison run required')
                for key in ('steps', 'dt', 'point_materials', 'constitutive_cell_counts', 'ld_materials'):
                    if expected.get(key) != report[key]: raise ValueError('comparison configuration differs: '+key)
                if expected.get('field_shape',[40,40,40]) != report['field_shape']: raise ValueError('comparison field shape differs')
                differences = {}
                with np.load(args.compare/'response.npz', allow_pickle=False) as reference:
                    np.testing.assert_array_equal(reference['point_ids'], list(points))
                    for key, actual in (('A_over_c', A), ('E', E), ('j', j)):
                        if actual.shape != reference[key].shape or not np.isfinite(reference[key]).all():
                            raise ValueError('invalid comparison history: '+key)
                        np.testing.assert_allclose(actual, reference[key], rtol=2e-10, atol=2e-12)
                        differences[key] = float(np.max(abs(actual-reference[key])))
                report['decomposition_comparison'] = {'maximum_absolute_difference': differences,
                                                       'rtol': 2e-10, 'atol': 2e-12}
            from tempfile import TemporaryDirectory
            with TemporaryDirectory(dir=output) as staging:
                temporary = Path(staging) / 'result.json'
                with temporary.open('w', encoding='utf-8') as stream:
                    json.dump(report, stream, indent=2)
                    stream.write('\n')
                temporary.replace(output / 'result.json')
            print(output)
    except BaseException:
        # Unhandled errors remain fatal; --protect-steps handles only declared healthy-group rollback.
        import traceback
        traceback.print_exc()
        world.Abort(1)


if __name__ == '__main__': main()
