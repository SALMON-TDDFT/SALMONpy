"""Check native step-zero ACE redistribution with synthetic field, timing and A/J response."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from mpi4py import MPI
from salmonpy import _coupled_checkpoint as cp
from salmonpy.examples._direct_checkpoint import DirectCheckpoints, RepartitionStepper
from contextlib import nullcontext
from time import monotonic
from salmonpy._native_checkpoint import NativeRestoreCandidate
from salmonpy.checkpointing import CheckpointCapability
from salmonpy.distributed import ParallelContext, ParallelPlan, SolverGroup
from salmonpy.material_response import ResponseSession, _StepAdapter
from check_gamma_coupled_mpi import drive, run_transport
from salmonpy.errors import RuntimeFailure


def entry(args, groups, runner, strengths):
    saving = args.phase.endswith('-save')
    joint = not args.phase.startswith('entry-')
    coordinate = args.phase.startswith('coordinate-')
    # Synthetic transport epochs only. The native ACE payload is frozen at
    # initialization. Never use this test checkpoint for physical restart.
    final = args.phase.endswith('-final')
    extending = args.chain and joint and not saving and not final
    middle = 3 if args.resize else 6
    donors = middle if final else 4
    if joint:
        import check_field_history_transfer_mpi as history_io
        if not __debug__:
            raise RuntimeError('history checks require assertions')
        # Five synthetic ports including shared boundaries and empty tiles.
        history_io.X = np.array([0, 11, 17, 34, 68])
        history_io.XYZ = np.column_stack((history_io.X, np.full((5, 2), 2)))
        history_io.GRID = history_io._GridMap(history_io.XYZ)
    if args.schedule:
        history_io.NT = 10
    root = args.root/('extended' if final else 'published')
    if args.schedule:
        root = root / ('checkpoint-00000008' if final else 'checkpoint-00000004')
    world = MPI.COMM_WORLD
    rank = world.rank
    if final:
        groups = (SolverGroup('field', tuple(range(5)), role='field'),
                  SolverGroup('gamma1', tuple(range(5, 8)), (0, 1)),
                  SolverGroup('gamma2', tuple(range(8, 16)), (2, 3, 4)))
    elif joint and not saving:
        groups = (SolverGroup('field', tuple(range(middle)), role='field'),
                  SolverGroup('gamma1', tuple(range(middle, middle+4)), (0, 1)),
                  SolverGroup('gamma2', tuple(range(middle+4, world.size)), (2, 3, 4)))
    elif not saving:
        groups = (groups[0], SolverGroup('gamma1', tuple(range(4, 11)), (0, 1)),
                  SolverGroup('gamma2', tuple(range(11, 16)), (2, 3, 4)))
    plan = ParallelPlan(groups)

    dt = (.05 if coordinate else .003) if args.native_eh else .01
    ratio = args.field_steps
    subcycled = args.native_eh and args.schedule and (coordinate or ratio > 1 or args.current_policy)
    electronic_dt = ratio * dt
    policy = args.current_policy or 'linear-extrapolation'
    evidence = {}
    trace = [] if args.native_eh else None
    native = None
    initial_owners = [0, 0, 0, 1, 3]
    if args.native_eh:
        if coordinate:
            from check_gamma_coordinate_field_mpi import NativeFixture
        else:
            from check_gamma_native_field_mpi import NativeFixture

    def exercise(states=(), read=None, baseline=(), provider=None, engine=None):
        epoch = 5 if final else 3 if joint else 0
        if args.schedule:
            epoch = 8 if final else 4
        points = context.group.point_ids
        zero = np.zeros((5 if not states else len(points), 3))
        events = []
        staged, live = {}, {}
        compact = joint and not states
        rows = history_io.ports(rank, context.solver_comm.size) if compact else None
        if compact:
            zero = np.zeros((len(rows), 3))

        if args.native_eh:
            evidence['points'] = list(points) if states else native.field.current_rows.tolist()
            evidence['history'] = []

        def frame(t, ids):
            a = drive(5, t-1)
            def current(i):
                return (strengths[:, :1]*drive(5, i-1)[:, ::-1] + 0.)[ids]
            clock = (t + (0.5 if args.native_eh and not coordinate else 0))*dt
            if subcycled:
                clock = t * electronic_dt + (dt/2 if policy == 'hold-last-accepted' else 0.)
            return dict(field_time=t*ratio*dt, electronic_local_time=t*electronic_dt,
                        electronic_field_clock=clock, E_time=t*ratio*dt,
                        A_over_c=a[ids], E_at_points=history_io.vector(ids, 10+t),
                        J_charge=current(t), J_previous=current(t-1) if t > 1 else np.zeros_like(a[ids]))

        def vector(k):
            if joint and k in (0, 1, 3, 5):
                key = {0:'J_charge', 1:'A_over_c', 3:'E_at_points', 5:'J_previous'}[k]
                return frame(epoch, rows if compact else list(points))[key]

            return history_io.vector(rows, k) if compact else zero.copy()

        def publish_field():
            live.update(staged)
            staged.clear()
            events.append('field')

        def write(path, *, restore):
            if restore:
                raise RuntimeError('direct field restore')
            with Path(path).open('xb') as stream:
                stream.write(bytes([rank+1]))

        def candidate(paths, *, expected_step, expected_A, expected_E):
            def stage():
                if expected_step or np.any(expected_A) or np.any(expected_E):
                    raise ValueError('field history mismatch')
                if [path.read_bytes() for path in paths] != [bytes([i+1]) for i in range(donors)]:
                    raise ValueError('field donor order')
                return object()

            return NS(stage=stage, discard=staged.clear, publish=publish_field)

        field = None if states else NS(step_index=0, capacity=13 if args.chain else 3, _tiled=True,
            calculation=NS(input_text=lambda: 'synthetic field'),
            manifest=dict(library_sha256='fixture', grid_indices=list(range(5))),
            checkpoint_protocol='salmonpy.direct-state/1', checkpoint_decomposition=(context.solver_comm.size,),
            checkpoint_capability=CheckpointCapability('mock/1', ('save','restore'), (context.solver_comm.size,)),
            checkpoint=write, repartition_candidate=candidate, A=zero.copy(), E=zero.copy())
        dense_field = native is not None and args.mode == 'checked'
        if native is not None:
            field = native.field
            rows = field.current_rows
            zero = np.zeros((len(rows), 3))
            if saving:
                field.step_index = epoch * ratio
                if dense_field:
                    field.A = history_io.vector(np.arange(5), 2)
                    field.E = frame(epoch, np.arange(5))['E_at_points']
                else:
                    field.A, field.E = vector(2), vector(3)
        elif compact:
            field.dt = .01
            field.electronic_clock_offset = 0
            field.step_index = epoch if saving else 0
            field._port_peers = ()
            field.current_rows = rows
            field.A, field.E = (vector(2), vector(3)) if saving else (zero.copy(), zero.copy())
            if coordinate:
                from salmonpy._point_timing import TimingManifest
                tile = TimingManifest()
                tile.__dict__.update(vars(field))
                field = tile
                field._manifest = vars(tile).pop('manifest')
                field._comm = context.solver_comm
                field._grid_map = history_io.GRID
                field._local_state = NS(energy_balance_applicable=True)
                field.execution_mode = args.mode
                field.calculation.geometry = NS(grid=NS(counts=(history_io.NX, 5, 5)))
                field.calculation._coordinate_fingerprint = lambda: 'synthetic'

                def write_tile(path, *, restore, full_ports, port_rows):
                    assert not restore and rows.tolist() == port_rows
                    fields = dict(field_A=full_ports[0].tolist(), field_E=full_ports[1].tolist())
                    history_io.write_tile(path, rank, context.solver_comm.size, rows, fields, epoch,
                                          args.mode, prefix=live.get('observations'))

                def tile_candidate(paths, *, expected_step, expected_A, expected_E):
                    def prepare_tile():
                        assert expected_step == epoch and len(paths) == donors
                        history_io.bits(expected_A, vector(2))
                        history_io.bits(expected_E, vector(3))
                        grid, total, work = obj.tile_history
                        assert grid == (donors, 1, 1) and work.shape == (epoch, 2)
                        ref, ref_work = history_io.observations(0)
                        ref, ref_work = ref[:epoch+1], ref_work[:epoch]
                        for donor in range(1, donors):
                            h, w = history_io.observations(donor)
                            # Prefix was reduced in the four-rank layout.
                            first = (5 if args.schedule else 4) if donor >= 4 else 0
                            h = h[first:epoch+1]
                            start = max(0, first-1)
                            ref_work[start:] += w[start:epoch]
                            for j in range(1, 33):
                                ref[first:, j] = (np.maximum(ref[first:, j], h[:, j]) if j in (8, 9, 25, 32)
                                             else ref[first:, j]+h[:, j])
                        history_io.bits(total, ref)
                        history_io.bits(work, ref_work)
                        staged.update(rows=rows, observations=(total, work))
                        if trial == 'field' and rank == 1:
                            raise ValueError('synthetic field failure')
                        return object()
                    obj = NS(stage=prepare_tile, discard=staged.clear, publish=publish_field)
                    return obj

                field.checkpoint = write_tile
                field.repartition_candidate = tile_candidate
            else:
                # Model only the native slab ABI. The coordinator owns history I/O.
                import os
                del field.checkpoint_protocol
                field.calculation.input_assets = lambda: {}
                field.point_id = 'field'
                field._restore_candidate = None
                def slab(path, op):
                    if op == 0:
                        write(os.fsdecode(path), restore=False)
                    elif op == 2:
                        lines = Path(os.fsdecode(path)).read_text(encoding='utf-8').splitlines()
                        assert lines[0] == str(donors)
                        assert [Path(x).read_bytes() for x in lines[1:]] == [bytes([i+1]) for i in range(donors)]
                        staged.update(rows=rows)
                        if trial == 'field' and rank == 1:
                            raise ValueError('synthetic field failure')
                    elif op == 4:
                        staged.clear()
                    elif op == 3:
                        live.update(staged)
                        staged.clear()
                    else:
                        raise ValueError(op)
                    return 0
                field.lib = NS(sp_eh_checkpoint=slab, sp_eh_spatial_checkpoint=slab,
                               sp_eh_spatial_checkpoint_protocol=lambda: 1)
                field._call = lambda fn, path, op: fn(path, op)

        r = object.__new__(ResponseSession)
        r.context = context
        r._point_metadata = None
        r.states = dict(zip(points, states))
        r.failed = r.closed = False
        r.step_index = 0
        r._owned_rows = rows
        r._A = vector(1) if saving else zero.copy()
        r._local_rows = np.asarray(points, dtype=int)
        r.bindings = {p: NS(key=str(p), backend=engine, provider=provider, material_record=None)
                      for p in points}
        r._adapters = {p: _StepAdapter(state) for p, state in r.states.items()}

        def history():
            return dict(step=epoch, field_owner=field is not None, J_accepted=vector(0).tolist(),
                        initial_E=vector(4).tolist(), J_preceding=vector(5).tolist() if compact else None,
                        current_rows=rows.tolist() if compact else None)

        def prepare(data, *, response_step, field_step):
            if data != history() or response_step != epoch or field_step != epoch:
                raise ValueError('synthetic clock mismatch')
            if compact:
                return (epoch, *(np.asarray(data[key]).reshape(-1, 3) for key in
                             ('J_accepted', 'J_preceding', 'initial_E')))
            return epoch, vector(0), None, zero.copy()

        coupled = NS(response=r, field=field, step_index=0, field_steps=1, J=vector(0) if saving else zero.copy(),
                     _timing={'dt': dt}, export_history=history, _prepare_history=prepare)
        if joint:
            from salmonpy.coupled import FieldSubcycledStepper, _subcycle_clock
            coupled = object.__new__(FieldSubcycledStepper if subcycled else RepartitionStepper)
            coupled.response, coupled.field = r, field
            coupled.step_index = 0
            coupled.J = vector(0) if saving else zero.copy()
            coupled._timing = {'dt': dt}
            if subcycled:
                r.dt = electronic_dt
                coupled.field_dt = electronic_dt / ratio
                coupled.field_steps = ratio
                coupled.current_policy = policy
                coupled._timing = _subcycle_clock(electronic_dt, ratio, policy)
            coupled._initial_E = vector(4) if compact and saving else zero.copy()
            coupled._previous_J = None
        direct = DirectCheckpoints(world, coupled, {'steps': 13}, True)
        if joint and not args.schedule:
            from salmonpy.examples.checkpoint_preflight import validate_confirmation
            from salmonpy.examples._field_history import checkpoint_schedule
            options = NS(checkpoint_repartition=True, confirm_checkpoint='no' if final else 'yes',
                         confirm_timed_checkpoint='no', non_pjm=True, job_script=None,
                         job_limit_seconds=100, checkpoint_margin_seconds=5, checkpoint_save_seconds=5,
                         quarter_checkpoint=False, checkpoint_interval_steps=None,
                         checkpoint_interval_seconds=None, stop_after_seconds=None,
                         no_checkpoint_history=False, steps=13, save_at=None, resume=None,
                         direct_resume=None if saving else root,
                         direct_save_at=None if final else (3 if saving else 5))
            validate_confirmation(options)
            manual = checkpoint_schedule(options, world, monotonic())


        def verify_resave(out, label):
            if rank:
                return
            files = json.loads((out/'complete.json').read_bytes())['files']
            assert {n for n in files if n.endswith('.group')} == {cp._group_file(middle), cp._group_file(middle+4)}
            assert all(sha256((out/name).read_bytes()).hexdigest() == digest for name, digest in files.items())
            print('PASS', label, 'SHA256', len(files), flush=True)

        def append_frames(previous, captured, owners):
            frames = list(previous)
            r._owned_rows = rows
            if args.mode == 'checked':
                r._A = context.solver_comm.bcast(r._A if rank == 0 else None, root=0)[rows]
            primary = [i for i, p in enumerate(rows) if rank == owners[p]]
            r._direct_routes = NS(drives=((0, np.array(primary, dtype=int)),))
            for t, (a, j) in enumerate(captured, len(frames)+1):
                sample = frame(t, rows)
                sample.update(A_over_c=a, J_charge=j)
                if frames:
                    sample['J_previous'] = frames[-1]['J_charge']
                frames.append(sample)
            coupled.J = frames[-1]['J_charge']
            return frames

        def automatic(previous, owners, reference):
            from check_gamma_schedule_mpi import scheduled_transport
            def advance(step):
                nonlocal epoch
                epoch = step
            scheduled_transport(args, groups, strengths, owners, direct, read, reference,
                                rows, previous, frame, advance, native=native, trace=trace)
            snapshot_bits()

        def snapshot_bits():
            if not args.native_eh:
                return
            if states:
                evidence['ace'] = [[sha256(v.tobytes()).hexdigest() for v in read(s)[2:4]] for s in states]
            else:
                evidence['field'] = native.digest()
                first = 1 if saving else 6 if final else 4
                last = 3 if saving else 5 if extending else 8
                if args.schedule:
                    first = 1 if saving else 9 if final else 5
                    last = 4 if saving else 13 if final else 9 if args.schedule == "seconds" else 10
                assert r.step_index == last and [row[0] for row in trace] == list(range(first, last+1))
                evidence['transport'] = trace

        if saving:
            if args.schedule:
                r._A = np.zeros((5, 3)) if compact else zero.copy()
                automatic([], initial_owners, baseline)
                return
            frames = None
            if joint:
                r._A = np.zeros((5, 3)) if compact else zero.copy()
                captured = []
                run_transport(args, groups, initial_owners, strengths, None, checkpoint=True,
                              resume=(coupled, read, baseline), field_rows=rows if compact else np.array([], int),
                              length=epoch, capture=captured, trace=trace)
                coupled.step_index = epoch
                if compact:
                    frames = append_frames([], captured, initial_owners)
                history_io.bits(r._A, vector(1))
            if joint:
                manual.after_step(epoch, None)
            direct.save(root, frames)
            if native:
                native.check_saved(root)
            snapshot_bits()
            if not rank:
                print('PASS entry save', flush=True)
            return

        original_manifest = (root/'complete.json').read_bytes() if not rank else None
        manifest = json.loads(original_manifest) if not rank else None

        def protected():
            if not rank and args.resize:
                assert manifest['ranks'] == (12 if final else 16)
                assert (root/'complete.json').read_bytes() == original_manifest
                for name, digest in manifest['files'].items():
                    assert sha256((root/name).read_bytes()).hexdigest() == digest, name

        protected()
        load = cp.load_ranges
        original = cp._verify_shard
        publish = NativeRestoreCandidate.publish

        def read_blocks(stream, ranges, stamp):
            result = load(stream, ranges, stamp)
            blocks.extend(row[0] for row in ranges)
            return result

        def verify(directory, shard, owner, inventory=None):
            verified.extend(name for name, _ in shard)
            return original(directory, shard, owner, inventory)

        def record(obj):
            events.append('field' if obj.owner is field else obj.owner.point_id)
            return publish(obj)

        stage = NativeRestoreCandidate.stage

        def inject(obj):
            if trial == 'electronic' and obj.owner is not field and obj.owner.point_id == 4:
                raise ValueError('synthetic point 4 failure')
            result = stage(obj)
            if native is not None and trial == 'field' and rank == 1:
                raise ValueError('synthetic field failure')
            return result

        trials = ('unsupported', 'field', 'electronic', 'valid') if joint else ('unsupported', 'missing', 'corrupt', 'valid')
        if args.native_eh:
            trials = ('field-corrupt', 'corrupt', *trials)
        if ratio > 1:
            trials = ('field-step', 'electronic-step', *trials)
        if subcycled and args.schedule != 'none':
            trials = ('clock', *trials)
        for trial in trials:
            events.clear()
            verified, blocks = [], []
            directory = root
            if trial in ('missing', 'corrupt', 'field-corrupt'):
                directory = args.root/(args.phase+'-'+trial)
                if not rank:
                    name = cp._group_file(middle+4 if final else 9)
                    if trial == 'field-corrupt':
                        name = f'field-{donors-1}.bin' if coordinate else f'field-spatial-{donors-1}.bin'
                    shutil.copytree(root, directory, ignore=shutil.ignore_patterns(name) if trial == 'missing' else None)
                    if trial in ('corrupt', 'field-corrupt'):
                        with (directory/name).open('r+b') as stream:
                            stream.seek(-1, 2)
                            byte = stream.read(1)[0]
                            stream.seek(-1, 2)
                            stream.write(bytes([byte ^ 1]))
                world.Barrier()
            change = nullcontext()
            if trial in ('field-step', 'electronic-step') and rank == 1:
                # Perturb just one decoded counter at scheduler admission.
                prepare_history = coupled._prepare_history
                def wrong_step(saved, *, response_step, field_step):
                    if trial == 'electronic-step':
                        saved = dict(saved, step=saved['step'] + 1)
                    else:
                        field_step += 1
                    return prepare_history(saved, response_step=response_step, field_step=field_step)
                change = patch.object(coupled, '_prepare_history', wrong_step)
            if trial == 'clock' and rank == 1:
                # Inject one ULP after SHA256 verification on one field rank.
                from salmonpy import _checkpoint_frames as cf
                decode = cf.read_frames
                def wrong_clock(*values):
                    frames = decode(*values)
                    key = 'electronic_field_clock'
                    frames[-1][key] = float(np.nextafter(frames[-1][key], np.inf))
                    return frames
                change = patch.object(cf, 'read_frames', wrong_clock)
            if trial == 'unsupported' and 2 in r.states:
                change = patch.object(r.states[2], '_checkpoint_decomposition',
                                      (context.solver_comm.size, 1, 1, 1, 1))
            with patch.object(NativeRestoreCandidate, 'stage', inject), patch.object(cp, 'load_ranges', read_blocks), patch.object(
                    cp, '_verify_shard', verify), patch.object(NativeRestoreCandidate, 'publish', record):
                try:
                    with change:
                        scope = native.observe(trial, events) if native and coordinate else nullcontext()
                        with scope:
                            direct.restore(directory)
                except (ValueError, RuntimeFailure) as exc:
                    if trial == 'valid':
                        raise
                    error = str(exc)
                else:
                    error = ''
            errors = world.allgather(error)
            protected()
            if native is not None:
                native.check(trial, trial == 'valid')
            if trial != 'valid':
                reason = {'field-step': 'restore field before scheduler history',
                          'electronic-step': 'restore response before its scheduler history',
                          'clock': f'checkpoint sample clock mismatch at step {epoch}: electronic_field_clock',
                          'field': 'synthetic field failure', 'electronic': 'synthetic point 4 failure',
                          'unsupported': 'cannot change the k axis',
                          'missing': 'missing checkpoint payload',
                          'field-corrupt': 'checkpoint checksum mismatch',
                          'corrupt': 'checkpoint checksum mismatch'}[trial]
                if args.native_eh and not rank:
                    # The verifying rank may differ. Compare the reported cause
                    # and file, retaining the full message for staging failures.
                    diagnostic = errors[0]
                    if trial in ('corrupt', 'field-corrupt'):
                        reason += ': ' + name
                        diagnostic = diagnostic[diagnostic.index(reason):]
                    assert all(msg == errors[0] for msg in errors), errors
                    evidence[trial] = diagnostic
                if not all(reason in msg for msg in errors) or events or r.failed or staged or live:
                    raise RuntimeError((trial, errors[0], events))
                if joint and (hasattr(coupled, 'checkpoint_frames') or r.step_index or coupled.step_index
                              or (compact and field.step_index)):
                    raise RuntimeError('history published after rejection')
                if compact:
                    for value in (field.A, field.E):
                        history_io.bits(value, np.zeros((5, 3)) if dense_field else zero)
                    for value in (coupled.J, r._A):
                        history_io.bits(value, zero)
                    if getattr(field, '_restore_candidate', None) is not None:
                        raise RuntimeError('failed field candidate retained')
                if not rank:
                    print('PASS rejection', trial, errors[0][:240], flush=True)
            else:
                if events != (list(points) if states else ['field']):
                    raise RuntimeError('wrong publication order')
                owners = world.gather(blocks, root=0)
                reports = world.gather(verified, root=0)
                if not rank:
                    if sorted(i for batch in owners for i in batch) != list(range(manifest['ranks'])):
                        raise RuntimeError('missing or duplicate manifest range')
                    print('PASS manifest owners', owners, flush=True)
                    names = [key for batch in reports for key in batch]
                    if sorted(names) != sorted(manifest['files']) or sum(map(bool, reports)) < 2:
                        raise RuntimeError('verification ownership mismatch')
                    for name, digest in manifest['files'].items():
                        if sha256((root/name).read_bytes()).hexdigest() != digest:
                            raise RuntimeError('independent SHA256 mismatch')
                    print('PASS entry read', len(names), list(map(len, reports)), flush=True)
            for i, state in enumerate(states):
                if state._restore_candidate is not None or state.failed or state.steps != (epoch if trial == 'valid' else 0):
                    raise RuntimeError('candidate retained')
                observed = tuple(sha256(x.tobytes()).digest() for x in read(state)[1:])
                if observed != baseline[i-1 if trial == 'valid' else i]:
                    raise RuntimeError('point mismatch')

        if joint:
            rows = np.array([], dtype=int)
            if not states:
                rows = field.current_rows if native else live['rows']
                if subcycled:
                    assert field.step_index == epoch * ratio and coupled.step_index == r.step_index == epoch
                    evidence['steps'] = [r.step_index, field.step_index]
                    history_io.bits(coupled._previous_J, vector(5))
                    evidence['previous_J'] = coupled._previous_J.tobytes().hex()
                restored = coupled.checkpoint_frames
                steps = list(range(1, epoch+1))
                if args.schedule:
                    steps = {'none': [], 'steps': [2, 4, 6, 8], 'seconds': [1, 4, 5, 8]}[args.schedule]
                    steps = [t for t in steps if t <= epoch]
                    assert list(restored.sample_steps) == steps
                if len(restored) != len(steps):
                    raise RuntimeError('missing history')
                for t, actual in zip(steps, restored, strict=True):
                    expected = frame(t, rows)
                    if actual.keys() != expected.keys():
                        raise RuntimeError('wrong frame columns')
                    for key, value in expected.items():
                        history_io.bits(actual[key], np.asarray(value))
                    if args.native_eh:
                        evidence['history'].append([t, {k: np.asarray(v, dtype=np.float64).tobytes().hex()
                                                        for k, v in actual.items()}])
                for k, value in enumerate((coupled.J, r._A, field.A, field.E, coupled._initial_E)):
                    if dense_field and k in (2, 3):
                        value = value[rows]
                    history_io.bits(value, vector(k))
                if getattr(field, '_restore_candidate', None) is not None:
                    raise RuntimeError('field candidate retained')
                # The route initializer accepts dense input. Assemble only
                # restored rows here, before the A/J traffic audit begins.
                dense = np.full((2, 5, 3), np.nan)
                for indices, a, e in context.solver_comm.allgather((rows, r._A, coupled._initial_E)):
                    dense[0, indices] = a
                    dense[1, indices] = e
                if not native:
                    r._A = dense[0]
                for value, k in zip(dense, (1, 4)):
                    history_io.bits(value, frame(epoch, np.arange(5))['A_over_c'] if k == 1 else history_io.vector(np.arange(5), k))
                expected_rows = (([0, 1], [2], [3], [], [4]) if final else
                                 ([0, 1], [1, 2], [3], [3], [], [4]))
                if staged or (not native and rows.tolist() != expected_rows[rank]):
                    raise RuntimeError('field ownership mismatch')
                if not rank:
                    print('PASS joint history', args.phase, flush=True)
            elif any(state.point_id != p or r.states[p] is not state or r._adapters[p].state is not state
                     for p, state in zip(points, states)):
                raise RuntimeError('wrong live material owner')
            if states:
                for i, p in enumerate(points):
                    history_io.bits(r._adapters[p].A, vector(1)[i])
                    history_io.bits(r.states[p].A, vector(1)[i])
                    history_io.bits(r.states[p].current, vector(0)[i])
            primary = [0, 0, 1, 2, 4] if final else [0, 0, 1, 2, 5]
            if args.native_eh:
                primary = initial_owners
                if native and args.chain:
                    r._A = dense[0]
            if args.native_eh and not args.chain:
                # Save while all clocks still agree, before the synthetic A/J steps.
                if native:
                    primary_rows = [i for i, p in enumerate(rows) if rank == primary[p]]
                    r._direct_routes = NS(drives=((0, np.asarray(primary_rows, dtype=int)),))
                out = args.root/'republished'
                direct.save(out, restored if compact else None)
                if native:
                    native.check_saved(out)
                    r._A = dense[0]
                verify_resave(out, 're-save')
            if extending and args.schedule:
                automatic(coupled.checkpoint_frames, primary, baseline[-1:]+baseline[:-1])
                protected()
                return
            captured = [] if extending else None
            length = 5 if args.schedule else 2 if extending else 8
            if args.native_eh and not args.schedule:
                length = (5 if extending else 8) - epoch
            run_transport(args, groups, primary, strengths, None, checkpoint=True,
                          resume=(coupled, read, baseline[-1:]+baseline[:-1]), field_rows=rows,
                          start=epoch, length=length, capture=captured, trace=trace)
            if native is not None:
                native.check('resumed', True)
            snapshot_bits()
            if extending:
                epoch = coupled.step_index = r.step_index
                assert epoch == 5
                frames = None
                if compact:
                    frames = append_frames(restored, captured, primary)
                    field.step_index = epoch
                    field.E = frame(epoch, np.arange(5))['E_at_points'] if dense_field else frames[-1]['E_at_points']
                else:
                    coupled.J = np.array([s.current for s in states])
                history_io.bits(r._A, vector(1))
                history_io.bits(coupled.J, vector(0))
                manual.after_step(epoch, None)
                if native:
                    native.extend()
                out = args.root/'extended'
                direct.save(out, frames)
                if native:
                    native.check_saved(out)
                if args.native_eh:
                    verify_resave(out, 'extended')
                if args.resize:
                    # Fail a separate publication after all writers have staged
                    # payloads. No further transport is allowed in this session.
                    from salmonpy import _checkpoint_frames
                    failed = args.root/'failed-publication'
                    if not rank:
                        prior = (out/'complete.json').read_bytes()
                    message = ''
                    with patch.object(_checkpoint_frames, 'write_index',
                                      side_effect=OSError('synthetic resize index failure')):
                        try:
                            direct.save(failed, frames)
                        except RuntimeError as exc:
                            message = str(exc)
                    reports = world.allgather((message, r.failed))
                    assert all('synthetic resize index failure' in msg and stopped
                               for msg, stopped in reports), reports
                    if not rank:
                        assert not (failed/'complete.json').exists()
                        assert (out/'complete.json').read_bytes() == prior
                        print('PASS failed publication rejected on all ranks', flush=True)
                    verify_resave(out, 'protected')
                if not rank:
                    print('PASS extended history 3 -> 5', flush=True)
            protected()
            if not rank and args.resize:
                print('PASS protected generation', manifest['ranks'], '->', world.size, flush=True)
            return

        # Re-save before synthetic traffic, while all physical clocks agree.
        out = args.root/'republished'
        direct.save(out, None)
        if not rank:
            saved = json.loads((out/'complete.json').read_bytes())
            if {n for n in saved['files'] if n.endswith('.group')} != {cp._group_file(4), cp._group_file(11)}:
                raise RuntimeError('stale group leader')
            for name, digest in saved['files'].items():
                if sha256((out/name).read_bytes()).hexdigest() != digest:
                    raise RuntimeError('re-save checksum')
            print('PASS re-save leaders 4,11', flush=True)
        for p, state in zip(points, states):
            if r.states[p] is not state or state.point_id != p or r._adapters[p].state is not state:
                raise RuntimeError('wrong live owner')
        run_transport(args, groups, [3, 0, 2, 0, 1], strengths, None, checkpoint=True,
                      resume=(coupled, read, baseline[-1:]+baseline[:-1]))

    context = ParallelContext.create(world, plan)
    # On a rank-local assertion let mpi4py abort before collective cleanup.
    if args.native_eh:
        if rank in groups[0].ranks:
            native = NativeFixture(args, context, saving)
        initial_owners = world.bcast(native.owners if not rank else None)
    if rank in groups[0].ranks:
        exercise()
        if native is not None:
            native.close()
    else:
        runner(args, context.solver_comm, exercise)
    context.close()
    if args.native_eh:
        # Test-only collection after every participant has released its resources.
        records = world.gather(evidence, root=0)
        if not rank:
            with (args.root/f'{args.phase}.bits.json').open('x', encoding='utf-8') as stream:
                json.dump(records, stream, sort_keys=True)
            print('PASS native comparison records', len(records), flush=True)
