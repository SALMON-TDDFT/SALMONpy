"""16-rank synthetic endurance test. No physical propagation or real restart.

PYTHONPATH=.:tools mpirun -np 16 python -B -m mpi4py tools/check_window_endurance_mpi.py \
    NEW_DIR GRID POLICY MODE off|save|fixed|heap|trace|growth|packed-growth|separate-growth AUDITED_EH_BUILD_JSON AUDITED_LD_LIBRARY [REPEATS]

packed-growth forces field packing only in this synthetic coordinate test.
growth uses 100 generations at 64-step intervals and fails the 101st
after writing its history index. Use a new directory for each invocation.
Run each case in a fresh process. Compare the reported stream hashes across
modes and save policies. The fixed case prepares once and repeats the writer
100 times by default. On macOS use heap or trace for separate allocator and tracemalloc
runs with coordinate performance. Each probes GC and allocator relief only
after the last save. All fixed cases run without time stepping, retirement
or synthetic re-stamping in the loop. Compare rss_after_cleanup per rank
in fixed.json. Peak RSS is a high-water mark. The malloc statistics include
Python allocations and cannot be added to the tracemalloc totals.

Example arguments after NEW_DIR for a long run with psutil and mpi4py
    coordinate linear-extrapolation performance heap BUILD_JSON LD_LIBRARY 1000
"""
import json
from hashlib import sha256
from pathlib import Path
import resource
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import psutil
from mpi4py import MPI

from check_window_restart_mpi import (WORLD, Traffic, ParallelContext, ParallelPlan, SolverGroup,
                                      ResponseSession, FieldSubcycledStepper, feedback, material,
                                      direct, CheckpointSchedule, checkpoint_after_step, cf)
from salmonpy import _material_handles
from salmonpy.checkpointing import CheckpointCapability
from salmonpy.examples._field_history import _ScheduledSave

WINDOW = 256
INTERVAL = 1024
STEPS = 10 * INTERVAL
POINTS = tuple(range(5))


def synthetic_state(state, ctx):
    state.A = np.zeros(3)
    state.current = np.zeros(3)
    original = state.step

    def step(a):
        state.A = a.copy()
        state.current = original(a)
        return state.current

    def payload():
        return state.A.tobytes() + state.current.tobytes()

    def write(path, *, restore):
        assert not restore
        with path.open('xb') as stream:
            stream.write(payload())

    state.step = step
    state.checkpoint = write
    state._checkpoint_bytes = payload
    state.checkpoint_protocol = 'salmonpy.direct-state/1'
    state.checkpoint_capability = CheckpointCapability('synthetic/1', ('save',), (ctx.solver_comm.size,))


def count_inodes(root):
    return len({p.stat().st_ino for p in root.rglob('*')})


class Writer(_ScheduledSave):
    peak = 0

    def _retire(self, old, current):
        self.peak = max(self.peak, count_inodes(self.output))
        super()._retire(old, current)


def inventory(path):
    manifest = (path/'complete.json').read_bytes()
    files = json.loads(manifest)['files']
    assert files and set(files) | {'complete.json'} == {p.name for p in path.iterdir()}
    buffer = memoryview(bytearray(65536))
    for name, expected in files.items():
        h = sha256()
        with (path/name).open('rb') as stream:
            while size := stream.readinto(buffer):
                h.update(buffer[:size])
        assert h.hexdigest() == expected, name
    return sha256(manifest).hexdigest()


def hash_frame(h, frame):
    for key in ('A_over_c', 'E_at_points', 'J_charge', 'J_previous', 'field_time',
                'electronic_local_time', 'electronic_field_clock', 'E_time'):
        value = np.asarray(frame[key], dtype=np.float64)
        h.update(str(value.shape).encode())
        h.update(value.tobytes())


def dense_sample(frame, owned, comm):
    # Synthetic feedback updates extrapolated currents only on owned rows.
    # Supply complete dense A/E/J to the checked writer without changing live fields.
    keys = ('A_over_c', 'E_at_points', 'J_previous', 'J_charge')
    parts = comm.allgather((owned, *(frame[k][owned] for k in keys)))
    result = frame.copy()
    for key in keys:
        result[key] = np.empty_like(frame[key])
    seen = set()
    for rows, *arrays in parts:
        for j, point in enumerate(rows):
            for key, array in zip(keys, arrays):
                value = array[j]
                if point in seen:
                    assert result[key][point].tobytes() == value.tobytes()
                result[key][point] = value
            seen.add(point)
    assert seen == set(POINTS)
    return result


def verify_history(path, step, rows, comm, reference):
    history, indices = cf.history_index(cf.frame_header(path, comm), step)
    assert list(indices) == list(range(INTERVAL, step+1, INTERVAL))
    expected = reference.digest()
    if isinstance(history, dict):
        history = cf.read_frames(path, history, len(POINTS), len(indices), rows, tuple(range(comm.size)))
    assert len(history) == len(indices)
    observed = sha256()
    for frame in history:
        hash_frame(observed, frame)
    assert observed.digest() == expected, (step, WORLD.rank)


def verified_payloads(path, files, buffer):
    """Compare logical slots even when concurrent reservations change their offsets."""
    from salmonpy._checkpoint_inventory import read_record_range
    required = {f'field-{rank}.bin' for rank in range(4)}
    required.update(f'rank-{rank}.json' for rank in range(WORLD.size))
    required.update(('electronic-4.group', 'electronic-8.group', 'frames.json'))
    assert required <= files.keys(), required - files.keys()
    result = {}
    for name, checksum in files.items():
        with (path/name).open('rb') as stream:
            h = sha256()
            while size := stream.readinto(buffer):
                h.update(buffer[:size])
            assert h.hexdigest() == checksum, name
            if not name.endswith('.group'):
                result[name] = checksum
                continue
            ranks, points = {'electronic-4.group': (range(4, 8), POINTS[:3]),
                             'electronic-8.group': (range(8, 16), POINTS[3:])}[name]
            for ordinal, rank in enumerate(ranks):
                for j, point in enumerate(points):
                    index = ordinal*len(points)+j
                    start, n, expected = read_record_range(stream, index, len(ranks)*len(points), rank)
                    stream.seek(start)
                    key = f'worker-{rank}-point-{point}.bin'
                    h = sha256(key.encode())
                    payload = stream.read(n)
                    assert len(payload) == n == 6 * np.dtype(np.float64).itemsize
                    h.update(payload)
                    assert h.digest() == expected, key
                    result[key] = h.hexdigest()
    return result


def repeat_frozen(root, native, coordinate, driver, history, proc, drained, repeats, probe_mode):
    """Exercise the production writer with a single immutable synthetic epoch."""
    if native:
        native.extend(3 * STEPS)
        if coordinate:
            assert native.field._local_state.step_number == len(native.field.work_history) == 3 * STEPS
    drained()
    # Preallocate and touch the entire measurement buffer before the baseline.
    samples = np.full((repeats, 7), -1, dtype=np.int64)
    tmp = tempfile.TemporaryDirectory(dir=root) if not WORLD.rank else None
    output = Path(WORLD.bcast(tmp.name if tmp else None, root=0))
    writer = _ScheduledSave(WORLD, driver, output, {'steps': STEPS}, history)
    expected = None
    buffer = memoryview(bytearray(65536)) if not WORLD.rank else None
    probe = None
    if probe_mode:
        from check_window_memory import MemoryProbe
        probe = MemoryProbe(proc, repeats, probe_mode == 'trace')
    for i in range(repeats):
        # No previous generation: equal-step saves cannot advance retention.
        # Only the owner removes this iteration's freshly created directory.
        if history is not None:
            history.published = None
        WORLD.Barrier()
        samples[i, 0:2] = proc.memory_info().rss, proc.num_fds()
        if probe:
            probe.sample(probe.data[i, 0])
        started = MPI.Wtime()
        receipt = writer(STEPS)
        elapsed = MPI.Wtime() - started
        if probe:
            probe.sample(probe.data[i, 1])
        samples[i, 2:4] = proc.memory_info().rss, proc.num_fds()
        samples[i, 4] = round(elapsed * 1e9)
        drained()
        if not WORLD.rank:
            path = writer.output / f'checkpoint-{STEPS:08d}'
            assert receipt.step == STEPS
            manifest = json.loads((path/'complete.json').read_bytes())
            files = manifest['files']
            assert manifest['step'] == STEPS and files
            assert set(files) | {'complete.json'} == {p.name for p in path.iterdir()}
            if expected is None:
                expected = verified_payloads(path, files, buffer)
            else:
                assert verified_payloads(path, files, buffer) == expected, 'changed checkpoint payload'
            for name in (*files, 'complete.json'):
                (path/name).unlink()
            path.rmdir()
        del receipt
        WORLD.Barrier()
        if probe:
            probe.sample(probe.data[i, 2])
        samples[i, 5] = proc.memory_info().rss
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        samples[i, 6] = peak if sys.platform == 'darwin' else peak*1024
        if native:
            if coordinate:
                assert native.field._local_state._handle and native.field._fdtd._comm is not None
            else:
                from check_eh_native_repartition_mpi import resources
                assert resources(native.field) == (1, 0, 0)
        if not WORLD.rank and (i+1) % 10 == 0:
            print('fixed', i+1, samples[i].tolist(), flush=True)
    if probe:
        probe.finish(root, WORLD.rank)
    assert np.all(samples[:, 1] == samples[:, 3])
    assert np.all(samples[:, 1] == samples[0, 1])
    if tmp:
        tmp.cleanup()
    return samples, expected


def run(root, grid, policy, mode, saving, record, fixed=False, probe_mode=None, repeats=100, growth=False, separate=False):
    coordinate = grid == 'coordinate'
    if coordinate:
        from check_gamma_coordinate_field_mpi import NativeFixture
    else:
        from check_gamma_native_field_mpi import NativeFixture
        from check_eh_native_repartition_mpi import resources
    proc = psutil.Process()
    output = root/'checkpoints'
    if not WORLD.rank:
        root.mkdir(parents=True, exist_ok=False)
        if saving:
            output.mkdir()
    WORLD.Barrier()
    metrics = []

    def sample(step):
        rss = proc.memory_info().rss
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        metrics.append([step, rss, peak if sys.platform == 'darwin' else peak*1024, proc.num_fds()])

    sample(-1)
    ctx = ParallelContext.create(WORLD, ParallelPlan((
        SolverGroup('field', tuple(range(4)), role='field'),
        SolverGroup('first', tuple(range(4, 8)), POINTS[:3]),
        SolverGroup('second', tuple(range(8, 16)), POINTS[3:]))))
    comm = ctx.solver_comm
    dt = .05 if coordinate else .003
    r = ResponseSession(ctx, dict.fromkeys(POINTS, material()), dt=3*dt, execution_mode=mode)
    for state in r.states.values():
        synthetic_state(state, ctx)
    native = field = None
    if ctx.group.role == 'field':
        options = NS(root=root, phase='endurance-save', resize=True, schedule='steps',
                     field_steps=3, mode=mode, record=record)
        native = NativeFixture(options, ctx, True, window_ends=(0, INTERVAL, 2*INTERVAL, STEPS))
        field = feedback(native.field, mode)
    d = FieldSubcycledStepper(r, field, field_steps=3, current_policy=policy, sampling='dynamic')
    assert r._direct_enabled
    traffic = Traffic(ctx._error_comm)
    ctx._error_comm = traffic
    history = None
    if field:
        rows = np.arange(len(POINTS)) if d.current_rows is None else d.current_rows
        io = NS(context=ctx, _owned_rows=rows, _direct_routes=r._direct_routes)
        if saving or fixed:
            history = (cf.AnalysisHistory(root, rank=WORLD.rank, rows=rows, interval_steps=INTERVAL)
                       if separate else cf.CheckpointHistory(root, interval_steps=INTERVAL))
    schedule = CheckpointSchedule(comm=WORLD, interval_steps=INTERVAL if saving else None)
    writer = Writer(WORLD, d, output, {'steps': STEPS}, history) if saving else None
    digest = sha256()
    saves = []
    requests = 0
    events = 0

    if growth:
        from salmonpy.errors import RuntimeFailure
        reference = sha256()
        measurements = np.zeros((100, 8), dtype=np.int64)
        previous = None

    def observe(f):
        nonlocal events
        events += 1

    def drained():
        nonlocal requests
        assert all(req == MPI.REQUEST_NULL for req in traffic.requests)
        assert getattr(r, '_inflight_current_sum', None) is None
        requests += len(traffic.requests)
        traffic.requests.clear()
        WORLD.Barrier()
        for channel in (WORLD, comm, ctx.leaders, traffic):
            if channel:
                assert not channel.Iprobe()
        WORLD.Barrier()

    def save(step):
        assert saving and step % INTERVAL == 0
        if native:
            # Keep fixture-only exports outside the published generation.
            tmp = tempfile.TemporaryDirectory(dir=root) if not comm.rank else None
            previous = native.root
            native.root = Path(comm.bcast(tmp.name if tmp else None, root=0))
            try:
                native.extend(step*3)
                if coordinate:
                    assert field._local_state.step_number == len(field.work_history) == step*3
            finally:
                native.root = previous
            comm.Barrier()
            if tmp:
                tmp.cleanup()
        if growth:
            writer.before = proc.memory_info().rss
        started = MPI.Wtime()
        receipt = writer(step)
        writer.elapsed_ns = round((MPI.Wtime() - started)*1e9)
        if growth:
            writer.after = proc.memory_info().rss
        return receipt

    sample(0)
    for start in range(0, STEPS, WINDOW):
        frames = []
        pairs = [(observe if field and comm.rank == 0 and i % 2 else None,
                  observe if field and comm.rank == 1 and i % 4 >= 2 else None)
                 for i in range(start+1, start+WINDOW+1)]
        for frame in d.step_window(pairs):
            step = d.step_index
            if field:
                assert frame['field_step'] == 3*step and frame['electronic_step'] == step
                assert frame['point_sampling'] == ('per-optical-step' if step % 4 else 'electronic-endpoint')
                frames.append(frame)
                if saving or fixed:
                    captured = dict(A_over_c=frame['A_electronic_over_c'],
                                    E_time=frame['field_time'], **{k: frame[k] for k in
                                    ('E_at_points', 'J_charge', 'J_previous', 'field_time',
                                     'electronic_local_time', 'electronic_field_clock')})
                    if growth and mode == 'checked' and step % INTERVAL == 0:
                        captured = dense_sample(captured, field.current_rows, comm)
                    history.capture(step, captured)
                    if growth and step % INTERVAL == 0:
                        hash_frame(reference, captured)
            if growth and step == STEPS:
                assert not r.failed
                original_index = cf.write_index

                def fail_index(*args, **kwargs):
                    original_index(*args, **kwargs)
                    raise OSError('synthetic history index failure')

                error = ''
                with patch.object(cf, 'write_index', fail_index):
                    try:
                        checkpoint_after_step(schedule, step, save, retention=writer)
                    except (RuntimeFailure, RuntimeError) as exc:
                        error = str(exc)
                errors = WORLD.allgather(error)
                assert all(errors) and any('synthetic history index failure' in e for e in errors), errors
                assert schedule.last_saved_step == step - INTERVAL
                if not WORLD.rank:
                    assert writer.latest.step == step - INTERVAL
                    assert not (output/f'checkpoint-{step:08d}'/'complete.json').exists()
                    assert inventory(output/f'checkpoint-{step-INTERVAL:08d}') == previous
                    failure_inodes = count_inodes(output)
                continue
            stopped = checkpoint_after_step(schedule, step, save, retention=writer)
            assert not stopped
            if saving and step % INTERVAL == 0:
                assert schedule.last_saved_step == step
                if not WORLD.rank:
                    assert not writer.last_cleanup_error and writer.latest.step == step
                    assert list(output.iterdir()) == [output/f'checkpoint-{step:08d}']
                    saves.append([step, schedule.last_save_seconds, count_inodes(output)])
                if growth:
                    WORLD.Barrier()
                    path = output/f'checkpoint-{step:08d}'
                    if not WORLD.rank:
                        previous = inventory(path)
                    if field:
                        if separate:
                            assert cf.history_index(cf.frame_header(path, comm), step) == ([], [])
                            assert not list(path.glob('frames-*.bin'))
                            observed = sha256()
                            samples = cf.analysis_samples(history.path)
                            for expected, (actual, ids, values) in zip(range(INTERVAL, step+1, INTERVAL), samples, strict=True):
                                assert expected == actual and tuple(rows) == ids
                                hash_frame(observed, values)
                            assert observed.digest() == reference.digest()
                        else:
                            verify_history(path, step, rows, comm, reference)
                    WORLD.Barrier()
                    measurements[step//INTERVAL-1] = (
                        step, proc.memory_info().rss, proc.num_fds(), writer.elapsed_ns,
                        writer.peak, (schedule.last_save_seconds or 0) * 1e9,
                        writer.before, writer.after)
                    if not WORLD.rank and step % (10*INTERVAL) == 0:
                        print('verified generation', step//INTERVAL, flush=True)
        if field:
            gathered = direct.gather_history(io, frames)
            if not comm.rank:
                for item in gathered:
                    for key, value in sorted(item.items()):
                        digest.update(value.encode() if isinstance(value, str) else np.asarray(value).tobytes())
            del gathered
            if coordinate:
                assert field._local_state._handle and field._fdtd._comm is not None
            else:
                assert resources(field) == (1, 0, 0)
        del frames
        drained()
        sample(step)
        if not WORLD.rank and step % INTERVAL == 0:
            print('sample', step, metrics[-1], flush=True)
    assert r.step_index == d.step_index == STEPS and bool(r.failed) == growth
    assert events == (3*STEPS//2 if field and comm.rank in (0, 1) else 0)
    if growth:
        assert np.all(measurements[:, 2] == measurements[0, 2])
        samples = WORLD.gather(measurements.tolist(), root=0)
        if not WORLD.rank:
            with (root/'growth.json').open('x', encoding='utf-8') as out:
                json.dump(dict(columns=['step', 'rss', 'fds', 'writer_ns', 'peak_inodes_so_far',
                                        'scheduled_ns', 'rss_before_writer', 'rss_after_writer'], ranks=samples, failure_inodes=failure_inodes,
                               last_manifest=previous), out)
    else:
        assert schedule.last_saved_step == (STEPS if saving else None)
    if fixed:
        samples, hashes = repeat_frozen(root, native, coordinate, d, history, proc, drained, repeats, probe_mode)
        reports = WORLD.gather(samples.tolist(), root=0)
        if not WORLD.rank:
            with (root/'fixed.json').open('x', encoding='utf-8') as out:
                json.dump(dict(grid=grid, mode=mode, policy=policy, payload_hashes=hashes, repeats=repeats, ranks=reports,
                               columns=['rss_before','fds_before','rss_after','fds_after',
                                        'writer_ns','rss_after_cleanup','peak_rss']), out)
    if history is not None:
        assert len(history) == (0 if separate else STEPS//INTERVAL)
        history.close()
    ctx._error_comm = traffic.comm
    r.close()
    if native:
        native.close()
    ctx.close()
    sample(STEPS+1)
    reports = WORLD.gather(dict(rank=WORLD.rank, samples=metrics, requests=requests), root=0)
    if not WORLD.rank:
        assert output.exists() == saving
        assert not saving or len(saves) == STEPS//INTERVAL - int(growth)
        result = dict(grid=grid, policy=policy, mode=mode, saving=saving, steps=STEPS,
                      columns=['step','rss_bytes','peak_bytes','fds'], ranks=reports,
                      saves=saves, retirement_inodes=writer.peak if writer else 0, digest=digest.hexdigest())
        with (root/'result.json').open('x', encoding='utf-8') as out:
            json.dump(result, out)
        print('PASS', grid, policy, mode, 'fixed' if fixed else saving, digest.hexdigest(), flush=True)


if __name__ == '__main__':
    root, grid, policy, mode, flag, record, library, *extra = sys.argv[1:]
    separate = flag == 'separate-growth'
    packed = separate or flag == 'packed-growth'
    if packed:
        from salmonpy import _coupled_checkpoint as cp
        assert grid == 'coordinate'
        flag = 'growth'
    if extra and (len(extra) != 1 or flag in ('off', 'save', 'growth') or int(extra[0]) < 1):
        raise ValueError('REPEATS requires a positive fixed-state save count')
    if not __debug__ or WORLD.size != 16 or flag not in ('off', 'save', 'fixed', 'heap', 'trace', 'growth'):
        raise RuntimeError('requires 16 ranks, assertions and explicit off/save/fixed/heap/trace/growth')
    assert grid in ('regular', 'coordinate') and mode in ('performance', 'checked')
    assert policy in ('hold-last-accepted', 'linear-extrapolation')
    probe_mode = flag if flag in ('heap', 'trace') else None
    if probe_mode and (grid, mode) != ('coordinate', 'performance'):
        raise ValueError('memory probe requires coordinate performance')
    if flag == 'growth':
        WINDOW = INTERVAL = 64
        STEPS = 101 * INTERVAL
    from contextlib import nullcontext
    with (patch.object(cp, '_field_pack_enabled', return_value=True) if packed else nullcontext()), \
            patch.object(_material_handles, '_library_path', return_value=Path(library)):
        run(Path(root).resolve(), grid, policy, mode, flag in ('save', 'growth'), Path(record), growth=flag == 'growth', separate=separate,
            fixed=flag == 'fixed' or bool(probe_mode), probe_mode=probe_mode,
            repeats=int(extra[0]) if extra else 100)
