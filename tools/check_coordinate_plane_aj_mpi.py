"""Synthetic field ports and material groups with real distributed slice I/O.

PYTHONPATH=.:tools mpirun -np 16 python -B -m mpi4py tools/check_coordinate_plane_aj_mpi.py NEW_ROOT AUDITED_LD_LIBRARY
"""
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from mpi4py import MPI

from check_coordinate_planes_mpi import planes, synthetic
from check_gamma_coordinate_field_mpi import NativeFixture
from check_window_restart_mpi import (WORLD, Traffic, MaterialBinding, ParallelContext,
                                      ParallelPlan, SolverGroup, ResponseSession, direct,
                                      FieldSubcycledStepper, crystal_default, digest)
from salmonpy import _material_handles
from salmonpy.coupled import read_coordinate_planes
from salmonpy.errors import InputError

points = tuple(range(5))
steps = 96
interval = 7


def model(samples, released):
    def create(prepared, point, dt, context):
        samples[point] = []

        def step(a):
            samples[point].append(a.copy())
            return a[::-1] + point + 1.

        return NS(step=step, close=lambda: released.append(point), timing=crystal_default(dt))
    return MaterialBinding('sample', NS(identity='sample', prepare=lambda context: None),
                           NS(identity='sample', execution='collective', create_state=create,
                              reduction='leader'))


def install(native):
    f = native.field
    tile = f._fdtd
    rows = f.current_rows if hasattr(f, '_port_indices') else np.arange(len(points))

    def stub(handle, n, indices, current, advance, sample, electric, volumes, work, *rest):
        assert advance and n == max(1, len(rows))
        t = f.step_index+1
        local = f._local_state
        assert local.step_number == t-1
        local._fields.fill(np.nan)
        core = local._fields[:, 1:-1, 1:-1, 1:-1]
        core[:] = synthetic(t, tile.offset, tile.core)
        ct.memset(work, 0, 16)
        ct.memset(volumes, 0, 8*n)
        ct.memset(electric, 0, 24*n)
        target = np.ctypeslib.as_array((ct.c_double*(3*n)).from_address(electric)).reshape(n, 3)
        j = np.ctypeslib.as_array((ct.c_double*(3*n)).from_address(current)).reshape(n, 3)
        # Only the core owner supplies the synthetic port. Halo copies contribute zero.
        loc = np.ctypeslib.as_array((ct.c_int*(3*n)).from_address(indices)).reshape(n, 3)-2
        for i in range(len(rows)):
            x, y, z = loc[i]
            if np.all(loc[i] >= 0) and np.all(loc[i] < tile.core):
                split = core[:6, z, y, x]
                target[i] = (split[::2]+split[1::2])/2**30 + j[i]/32
        return 0

    f._fn = stub


def verify(path, case, mesh, dt):
    if case == 'off':
        assert not path.exists()
        return
    stream = read_coordinate_planes(path)
    if case == 'fault':
        try:
            next(stream)
        except ValueError:
            return
        raise AssertionError('partial plane file accepted')
    h = sha256()
    count = 0
    for t in range(interval, 3*steps+1, interval):
        raw = synthetic(t, (0, 0, 0), mesh.counts)
        for axis, index in planes:
            step, te, th, a, k, e, magnetic, faces = next(stream)
            assert (step, te, th, a, k) == (t, t*dt, (t+.5)*dt, axis, index)
            for actual, expected in zip(faces, mesh.cell_faces, strict=True):
                assert actual.tobytes() == np.asarray(expected, dtype=float).tobytes()
            expected = np.take(raw[::2]+raw[1::2], index, axis=3-axis)
            assert e.tobytes()+magnetic.tobytes() == expected.tobytes()
            h.update(e)
            h.update(magnetic)
            count += 1
    assert next(stream, None) is None
    return count, h.hexdigest()


def run(root, mode, policy, case):
    plan = ParallelPlan((SolverGroup('field', tuple(range(4)), role='field'),
                         SolverGroup('first', tuple(range(4, 8)), points[:3]),
                         SolverGroup('second', tuple(range(8, 16)), points[3:])))
    ctx = ParallelContext.create(WORLD, plan)
    comm = ctx.solver_comm
    samples, released = {}, []
    binding = model(samples, released)
    r = ResponseSession(ctx, dict.fromkeys(points, binding), dt=3*.05, execution_mode=mode)
    native = f = None
    if ctx.group.role == 'field':
        options = NS(root=root, phase=case, schedule='steps', resize=True, field_steps=3,
                     mode=mode, analysis_interval_steps=5, plane_indices=planes,
                     plane_interval_steps=None if case == 'off' else interval)
        native = NativeFixture(options, ctx, True, window_ends=(0, 32, 64, steps))
        f = native.field
        assert bool(len(f.current_rows)) == bool(comm.rank)
        assert sum(comm.allgather(len(f.current_rows))) > len(points)
    d = FieldSubcycledStepper(r, f, field_steps=3, current_policy=policy, sampling='dynamic')
    assert r._direct_enabled
    traffic = Traffic(ctx._error_comm)
    ctx._error_comm = traffic
    if f:
        install(native)
        writer = f._plane_writer
        field_comm = Traffic(comm)
        f._comm = field_comm
        rows = np.arange(len(points)) if d.current_rows is None else d.current_rows
        io = NS(context=ctx, _owned_rows=rows, _direct_routes=r._direct_routes)

    def drained():
        assert getattr(r, '_inflight_current_sum', None) is None
        for tracker in ([traffic, field_comm] if f else [traffic]):
            assert all(req == MPI.REQUEST_NULL for req in tracker.requests)
            tracker.requests.clear()
        WORLD.Barrier()
        for channel in (WORLD, comm, ctx.leaders, traffic):
            if channel:
                assert not channel.Iprobe()
        WORLD.Barrier()

    frames = []
    for start in range(0, steps, 32):
        if start == 32 and case == 'fault' and WORLD.rank == 1:
            assert writer.count == 3*start//interval and not writer.error
            writer.stream.close()
        pairs = [(None, (lambda field: None) if WORLD.rank == 1 and i % 4 else None)
                 for i in range(start+1, start+33)]
        for frame in d.step_window(pairs):
            if f:
                frames.append(frame)
        # The probe runs only in the test harness, between complete windows.
        if mode == 'performance':
            assert WORLD.allreduce(len(traffic.requests)) > 0
            if f:
                assert comm.allreduce(len(field_comm.requests)) > 0
        drained()
    assert d.step_index == r.step_index == steps and not r.failed
    history = direct.gather_history(io, frames) if f else None
    collected = WORLD.gather(samples)
    signature = None
    if not WORLD.rank:
        assert len(history) == steps
        for previous, current in zip(history, history[1:]):
            assert current['J_previous'].tobytes() == previous['J_charge'].tobytes()
        for rank, received in enumerate(collected):
            ids = () if rank < 4 else points[:3] if rank < 8 else points[3:]
            assert set(received) == set(ids)
            for point in ids:
                for a, frame in zip(received[point], history, strict=True):
                    assert a.tobytes() == frame['A_electronic_over_c'][point].tobytes()
                    assert (a[::-1]+point+1.).tobytes() == frame['J_charge'][point].tobytes()
        assert np.any(history[-1]['A_electronic_over_c'])
        signature = digest(history)
    drained()
    ctx._error_comm = traffic.comm
    r.close()
    assert r.closed and sorted(released) == sorted(samples)
    error = None
    if f:
        f._comm = comm
        assert f.step_index == 3*steps and len(f.work_history) == 3*steps//5
        if writer:
            assert bool(writer.error) == (case == 'fault' and WORLD.rank == 1)
            if not writer.error:
                assert writer.count == 3*steps//interval
        halo = getattr(f._fdtd, '_tensor_halo', None)
        try:
            native.close()
        except InputError as exc:
            error = str(exc)
        assert f.closed and not native.initial._handle and f._fdtd._comm is None
        assert halo is None or not halo.handle
        assert writer is None or writer.stream is None or writer.stream.closed
    errors = WORLD.allgather(error)
    assert [bool(x) for x in errors] == [case == 'fault' and i < 4 for i in range(16)], errors
    if case == 'fault':
        assert len(set(errors[:4])) == 1 and errors[0].startswith('field rank 1:'), errors
        assert 'closed' in errors[0].lower(), errors
    drained()
    ctx.close()
    assert ctx.closed and not ctx.solver_comm and not ctx._error_comm
    if not WORLD.rank:
        result = verify(root/case/'planes.bin', case, f.calculation.geometry.grid, f.dt)
        print('PASS', policy, mode, case, signature, result, flush=True)
        return signature, result


if __name__ == '__main__':
    if not __debug__ or WORLD.size != 16:
        raise RuntimeError('requires 16 MPI ranks and assertions')
    base = Path(sys.argv[1])
    if not WORLD.rank:
        base.mkdir()
    WORLD.Barrier()
    with patch.object(_material_handles, '_library_path', return_value=Path(sys.argv[2])):
        plane_results = set()
        for policy in ('hold-last-accepted', 'linear-extrapolation'):
            results = []
            for mode in ('performance', 'checked'):
                trial = [run(base/policy/mode, mode, policy, case) for case in ('off', 'on', 'fault')]
                if not WORLD.rank:
                    assert len({x[0] for x in trial}) == 1
                    assert trial[1][1][0] == (3*steps//interval)*len(planes)
                    plane_results.add(trial[1][1])
                    results.append(trial)
            if not WORLD.rank:
                assert results[0] == results[1]
        if not WORLD.rank:
            assert len(plane_results) == 1
            print('MATCH modes, plane data, current continuity and fault diagnostics', flush=True)
    WORLD.Barrier()
