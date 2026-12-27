"""Synthetic scheduled-save phase for check_gamma_multi_mpi.py --chain."""
from contextlib import ExitStack
from hashlib import sha256
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from mpi4py import MPI
from salmonpy import checkpointing as policy
from salmonpy import _checkpoint_frames as cf
from salmonpy.examples.checkpoint_preflight import validate_confirmation
from salmonpy.examples._field_history import checkpoint_schedule, checkpoint_after_step
from salmonpy.errors import RuntimeFailure
from check_gamma_coupled_mpi import run_transport


def snapshot(path):
    return {p.name: (p.stat().st_ino, sha256(p.read_bytes()).digest()) for p in path.iterdir()}


def inodes(path):
    return len({(p.stat().st_dev, p.stat().st_ino) for p in path.rglob('*')})


def scheduled_transport(args, groups, strengths, owners, direct, read, reference, rows,
                        previous, frame, advance, *, native=None, trace=None):
    world = MPI.COMM_WORLD
    coupled = direct.coupled
    r, field = coupled.response, coupled.field
    start = r.step_index
    assert start in (0, 4)
    timed = args.schedule == 'seconds'
    due = (1, 4, 5, 8) if timed else (2, 4, 6, 8)
    fault = 9 if timed else 10
    output = args.root/('extended' if start else 'published')
    if not world.rank:
        output.mkdir()
    world.Barrier()
    options = NS(checkpoint_interval_steps=None if timed else 2,
                 checkpoint_interval_seconds=3 if timed else None,
                 no_checkpoint_history=args.schedule == 'none',
                 stop_after_seconds=None, steps=13, save_at=None, resume=None,
                 checkpoint_repartition=direct.repartition, confirm_checkpoint='yes',
                 confirm_timed_checkpoint='yes' if timed else 'no', non_pjm=True,
                 job_script=None, job_limit_seconds=100, checkpoint_margin_seconds=5,
                 checkpoint_save_seconds=5)
    validate_confirmation(options)
    now = 0.
    with ExitStack() as stack:
        stack.enter_context(patch.object(policy, 'time', NS(monotonic=lambda: now)))
        schedule = checkpoint_schedule(options, world, 0.)
        schedule._align_accepted_steps(start)
        history = []
        if field is not None:
            history = cf.CheckpointHistory(output, interval_steps=schedule.interval_steps,
                                           on_save=timed, record=schedule.record_history)
            stack.callback(history.close)
            history.seed_history(previous, start)
            primary = np.array([i for i, p in enumerate(rows) if owners[p] == world.rank], dtype=int)
        advance(start)
        if field is not None:
            field.step_index = start * coupled.field_steps
        writer = direct.scheduled(output, history)
        peaks = []
        retire = writer._retire
        def observe(old, new):
            peaks.append(inodes(output))
            return retire(old, new)
        writer._retire = observe
        accepted = []
        before = None

        def after(step, packet):
            nonlocal now, before
            now = (3, 4, 5, 6, 9, 10)[step-start-1]
            advance(step)
            coupled.step_index = step
            with ExitStack() as temporary:
                if field is not None:
                    a, j = packet
                    sample = frame(step, rows)
                    sample.update(A_over_c=a.copy(), J_charge=j.copy())
                    if hasattr(coupled, 'current_policy'):
                        # Use the actual last A/J return, including the first
                        # step after migration. Keep the oracle independent.
                        previous_j = coupled.J.copy() if step > 1 else np.zeros_like(j)
                        assert previous_j.tobytes() == sample['J_previous'].tobytes()
                        coupled._previous_J = previous_j
                        sample['J_previous'] = previous_j
                    history.capture(step, sample)
                    coupled.J = j.copy()
                    field.E = (frame(step, np.arange(5))['E_at_points']
                               if native and args.mode == 'checked' else sample['E_at_points'])
                    if native and (step in due or step == fault):
                        native.extend(step * coupled.field_steps)
                    field.step_index = step * coupled.field_steps
                    # Checked routes use global offsets. Bind their primary
                    # senders to owner-local frame offsets only during I/O.
                    temporary.enter_context(patch.object(r, '_owned_rows', rows))
                    temporary.enter_context(patch.object(r, '_A', a.copy()))
                    temporary.enter_context(patch.object(r, '_direct_routes', NS(drives=((0, primary),))))
                else:
                    coupled.J = np.array([state.current for state in r.states.values()])
                if step == fault:
                    temporary.enter_context(patch.object(cf, 'write_index',
                                                         side_effect=OSError('synthetic index failure')))
                failure = None
                try:
                    stopped = checkpoint_after_step(schedule, step, writer, retention=writer)
                except RuntimeFailure as exc:
                    if step != fault:
                        raise
                    failure = str(exc)
                if step == fault:
                    reports = world.allgather((failure, schedule.last_saved_step, r.failed))
                    assert all(error and 'synthetic index failure' in error and saved == 8 and failed
                               for error, saved, failed in reports), reports
                    if not world.rank:
                        assert writer.latest.step == 8 and writer.retirement is None
                        assert before == snapshot(output/'checkpoint-00000008')
                        assert not (output/f'checkpoint-{step:08d}'/'complete.json').exists()
                        print('PASS protected step 8, failed-save inodes', inodes(output), flush=True)
                    return
                assert not stopped
            assert (schedule.last_saved_step == step) == (step in due)
            if step in due:
                accepted.append(step)
                if native:
                    native.check_saved(output/f"checkpoint-{step:08d}")
                if not world.rank:
                    path = output/f'checkpoint-{step:08d}'
                    assert writer.latest.step == step and not writer.last_cleanup_error
                    assert list(output.iterdir()) == [path]
                    if args.schedule == 'none':
                        assert not list(path.glob('frames-*.bin'))
                    before = snapshot(path)
                    print('PASS scheduled', args.schedule, step, 'retained inodes', inodes(output), flush=True)

        run_transport(args, groups, owners, strengths, None, checkpoint=True,
                      resume=(coupled, read, reference), field_rows=rows if field is not None else np.array([], int),
                      start=start, length=fault-start if start else 4, after_step=after, trace=trace)
        assert accepted == list(due[2:] if start else due[:2])
        if not world.rank:
            assert len(peaks) == 1
            print('PASS pre-retirement inodes', peaks[0], flush=True)
