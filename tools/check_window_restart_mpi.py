"""Synthetic FDTD port history with optional frozen native checkpoint tiles. Run phases 0,1,2 in separate 16,12,16 rank jobs.

mpirun -np 16 python -B -m mpi4py tools/check_window_restart_mpi.py NEW_ROOT 0
For the synthetic two-rank smoke test use -np 2 for all three phases.
Repeat with the same root for phases 1 and 2. For native tests append
GRID POLICY MODE AUDITED_EH_BUILD_JSON AUDITED_LD_LIBRARY [off|INTERVAL|planes] to each command.
Run performance and checked in separate jobs. The second mode compares both
digests with the first, using the same fresh root. Never use these files for physics.
Native coordinate jobs persist just the last port frame and no analysis prefix.
Use planes for analysis every 7 field steps and slices every 17.
Only synthetic port feedback advances. Fortran tiles carry synthetic time stamps.
"""
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
from mpi4py import MPI

from check_layout_coupled_mpi import WORLD, ParallelContext, ResponseSession, direct, MaterialBinding
from salmonpy import _checkpoint_frames as cf
from salmonpy.checkpointing import CheckpointSchedule
from salmonpy.coupled import FieldSubcycledStepper, NativeEHField, CoordinateEHField
from salmonpy.distributed import ParallelPlan, SolverGroup
from salmonpy.timing import crystal_default

ENDS = (0, 255, 511, 768)
FIELDS = (1, 1, 1) if WORLD.size == 2 else (4, 3, 5)
POINTS = tuple(range(7))
DT = 1 / 1024


class Traffic:
    """Keep request handles through each window without driving MPI progress."""

    def __init__(self, comm):
        self.comm = comm
        self.requests = []

    def __getattr__(self, key):
        return getattr(self.comm, key)

    def Isend(self, *args, **kwargs):
        req = self.comm.Isend(*args, **kwargs)
        self.requests.append(req)
        return req

    def Irecv(self, *args, **kwargs):
        req = self.comm.Irecv(*args, **kwargs)
        self.requests.append(req)
        return req


def material():
    def create(prepared, point, dt, context):
        def step(a):
            return a[::-1] + point + 1.
        return NS(step=step, close=lambda: None, timing=crystal_default(dt))
    return MaterialBinding('sample', NS(identity='sample', prepare=lambda context: None),
                           NS(identity='sample', execution='collective', create_state=create,
                              reduction='leader'))


def fused_mix(mode):
    """Determine contraction independently before comparing the trajectory."""
    import ctypes as ct
    from salmonpy._material_handles import kernel_function
    fn = kernel_function('sp_field_history_mix',
                         [ct.c_int, ct.c_double, ct.c_int] + [ct.c_void_p]*4)
    # (1+eps)*(1-eps)-1 rounds to zero if the product rounds separately.
    eps = 2.**-27
    arrays = [np.full((5, 3), v) for v in (-1., 1.-eps, 0., np.nan)]
    status = fn(5, 1.+eps, int(mode == 'checked'), *(a.ctypes.data for a in arrays))
    assert status == 0
    result = arrays[-1]
    assert np.all(result == 0.) or np.all(result == -eps**2)
    return bool(result[0, 0])


def ports(ctx, coordinate, mode, points, dt, *, fused=False):
    cls = CoordinateEHField if coordinate else NativeEHField
    f = object.__new__(cls)
    f.context, f.point_ids = ctx, points
    f.dt, f.capacity, f.step_index = dt, 3*ENDS[-1], 0
    f.failed = f.closed = False
    f._manifest, f._port_layout = {}, None
    f._write_manifest = lambda: None
    size = ctx.solver_comm.size
    tiles = direct._coordinate_tiles if coordinate else direct._yee_tiles
    owners = tiles((60, 10, 10), (size, 1, 1), size)
    cells = (2, 11, 12, 15, 20, 30, 48)
    f.current_rows = np.array([i for i, x in enumerate(cells[:len(points)])
                               if ctx.solver_comm.rank in owners((x, 3, 3))], dtype=np.intp)
    f.A = np.zeros((len(points), 3))
    f.E = f.A.copy()

    def pack():
        f._port_peers = ()  # packed A/E indexed by local offset
        f.A, f.E = f.A[f.current_rows], f.E[f.current_rows]

    f._pack_ports = pack
    return feedback(f, mode, fused=fused)


def instrument(native, start):
    """Exercise the actual port recorder and subcycling, with no native time update."""
    import ctypes as ct
    from check_coordinate_planes_mpi import synthetic
    f = native.field
    tile = f._fdtd
    original = f._port
    native.frozen = native.snapshot('frozen')
    native.origin = 3*start

    def stub(handle, n, indices, current, advance, sample, electric, volumes, work, *rest):
        assert advance
        t = f.step_index
        local = f._local_state
        assert local.step_number == t
        ct.memset(electric, 0, 24*n)
        ct.memset(volumes, 0, 8*n)
        value = native.rank+t/8
        (ct.c_double*2).from_address(work)[:] = (value, -value)
        local._fields.fill(np.nan)
        if (t+1) % 17 == 0:
            local._fields[:, 1:-1, 1:-1, 1:-1] = synthetic(t+1, tile.offset, tile.core)
        return 0

    def port(current, *, advance, collect=True):
        original(current, advance=advance, collect=False)
        return feedback_values(f, f.execution_mode, current)

    f._fn = stub
    f._port = port


def verify_planes(root, phase, mesh):
    from check_coordinate_planes_mpi import planes, synthetic
    from salmonpy.coupled import read_coordinate_planes
    digest = sha256()
    count = 0
    paths = []
    for j, folder in enumerate(('window-save', 'window-read', 'window-final')[:phase+1]):
        path = root/folder/'planes.bin'
        assert list(path.parent.glob('planes*')) == [path]
        paths.append(path)
        stream = read_coordinate_planes(path)
        for t in range(3*ENDS[j]+1, 3*ENDS[j+1]+1):
            if t % 17:
                continue
            raw = synthetic(t, (0, 0, 0), mesh.counts)
            for axis, index in planes:
                step, te, th, a, k, e, h, faces = next(stream)
                assert (step, te, th, a, k) == (t, t*.05, (t+.5)*.05, axis, index)
                for actual, expected_faces in zip(faces, mesh.cell_faces, strict=True):
                    assert actual.tobytes() == np.asarray(expected_faces, dtype=np.float64).tobytes()
                expected = np.take(raw[::2]+raw[1::2], k, axis=3-a)
                assert e.tobytes()+h.tobytes() == expected.tobytes()
                digest.update(e)
                digest.update(h)
                count += 1
        assert next(stream, None) is None
    assert count == 3*ENDS[phase+1]//17*len(planes)
    joined = sha256()
    seen = 0
    for step, te, th, a, k, e, h, _ in read_coordinate_planes(paths):
        t = 17*(1+seen//len(planes))
        assert (step, te, th) == (t, t*.05, (t+.5)*.05)
        assert (a, k) == planes[seen % len(planes)]
        joined.update(e)
        joined.update(h)
        seen += 1
    assert seen == count and joined.digest() == digest.digest()
    print('PLANES', count, digest.hexdigest(), flush=True)
    return digest.hexdigest()


def feedback_values(f, mode, current):
    # Deterministic nonphysical feedback makes stale J observable in later A/E.
    rows = f.current_rows if mode == 'performance' else np.arange(len(f.point_ids))
    f.E = f.E / 32 + current / 8 + rows[:, None] + f.step_index / 64
    f.A = f.E[:, ::-1].copy() / 16 + np.array([.25, -.5, .75])
    return f.A.copy()


def feedback(f, mode, *, fused=False):
    def advance(current):
        f.step_index += 1
        return feedback_values(f, mode, current)

    def block(now, previous, *, field_steps, current_policy):
        assert field_steps == 3
        for j in range(3):
            current = now
            if previous is not None and current_policy == 'linear-extrapolation':
                weight = (j+.5)/3
                if fused:
                    try:
                        from math import fma
                    except ImportError:
                        from fractions import Fraction

                        def fma(w, v, b):
                            return float(Fraction(w)*Fraction(float(v))+Fraction(float(b)))
                    current = np.array([fma(weight, a-b, a)
                                        for a, b in zip(now.flat, previous.flat)]).reshape(now.shape)
                else:
                    current = now + weight*(now-previous)
            a = advance(current)
        return a

    f.advance_owned, f.advance_substeps = advance, block
    return f


def digest(frames, offset=0):
    h = sha256()
    for step, frame in enumerate(frames, offset+1):
        assert (frame['electronic_step'], frame['field_step']) == (step, 3*step)
        assert frame['point_sampling'] == ('per-optical-step' if step % 4 else 'electronic-endpoint')
        for key, value in sorted(frame.items()):
            h.update(key.encode())
            h.update(value.encode() if isinstance(value, str) else np.asarray(value).tobytes())
    return h.hexdigest()


def restore_tiles(native, coordinate, path, start, phase, comm):
    from salmonpy._native_checkpoint import NativeRestoreCandidate
    from check_eh_native_repartition_mpi import SPATIAL, listing
    if coordinate:
        paths = [path/f'field-{i}.bin' for i in range(FIELDS[phase-1])]
        full = cf.read_frames(path, cf.frame_header(path, comm), len(native.field.point_ids), 1,
                              None, tuple(range(FIELDS[phase-1])))[-1]
        item = native.field.repartition_candidate(
            paths, expected_step=3*start, expected_A=full['A_field_integral_over_c'].tolist(),
            expected_E=full['E_at_points'].tolist())
    else:
        paths = [path/f'field-spatial-{i}.bin' for i in range(FIELDS[phase-1])]
        item = NativeRestoreCandidate(native.field, SPATIAL, listing(native.root, 'incoming', paths))
    item.stage()
    comm.Barrier()
    item.publish()
    native.check('retiled', True)


def save_tiles(native, coordinate, path, step, io, frames, check_prior=None):
    import os
    f = native.field
    if hasattr(native, 'frozen'):
        native.seed(native.frozen, native.origin, 3*step, recorded=True)
        if native.origin:
            from io import BytesIO

            class ShortDisk(BytesIO):
                def write(self, data):
                    if self.tell() > 128:
                        raise OSError('synthetic disk full')
                    return super().write(data)

            failed = False
            if native.rank == 1:
                try:
                    f.checkpoint(ShortDisk(), restart_only=True, full_ports=(f.A, f.E),
                                 port_rows=f.current_rows.tolist() if hasattr(f, '_port_peers') else None)
                except OSError as exc:
                    assert str(exc) == 'synthetic disk full'
                    failed = True
            assert native.comm.allgather(failed) == [i == 1 for i in range(native.comm.size)]
            check_prior()
            if not native.rank:
                print('PASS failed write, previous generation intact', flush=True)
    else:
        native.extend(3*step)
    if coordinate:
        if hasattr(f, '_port_peers'):
            f.checkpoint(path/f'field-{native.rank}.bin', restart_only=True, full_ports=(f.A, f.E),
                         port_rows=f.current_rows.tolist())
        else:
            full = direct.gather_history(io, frames[-1:])
            last = f.context.solver_comm.bcast(full[0] if not native.rank else None, root=0)
            f.checkpoint(path/f'field-{native.rank}.bin', restart_only=True,
                         full_ports=(last['A_field_integral_over_c'], last['E_at_points']))
    else:
        from check_eh_native_repartition_mpi import SPATIAL
        name = path/f'field-spatial-{native.rank}.bin'
        rc = f._call(getattr(f.lib, SPATIAL), os.fsencode(name), 0)
        assert not rc, rc
    native.check_saved(path)


def run(root, phase, coordinate, policy, mode, reference, record=None, stride=1, slices=False):
    points = tuple(range(5)) if record else POINTS
    dt = (.05 if coordinate else .003) if record else DT
    start, end = ENDS[phase:phase+2]
    endpoint = bool(record and coordinate)
    offset = start if endpoint else 0
    if reference:
        start = 0
    n = FIELDS[phase]
    groups = ((SolverGroup('mixed', (1,), points),) if WORLD.size == 2 else
              (SolverGroup('first', tuple(range(n, n+4)), points[:3]),
               SolverGroup('second', tuple(range(n+4, WORLD.size)), points[3:])))
    plan = ParallelPlan((SolverGroup('field', tuple(range(n)), role='field'), *groups))
    ctx = ParallelContext.create(WORLD, plan)
    r = ResponseSession(ctx, dict.fromkeys(points, material()), dt=3*dt, execution_mode=mode)
    native = f = None
    if ctx.group.role == 'field':
        if record and not reference:
            if coordinate:
                from check_gamma_coordinate_field_mpi import NativeFixture
            else:
                from check_gamma_native_field_mpi import NativeFixture
            options = NS(root=root, phase=('window-save','window-read','window-final')[phase],
                         resize=True, schedule='steps', field_steps=3, mode=mode, record=record,
                         analysis_interval_steps=stride)
            if slices:
                from check_coordinate_planes_mpi import planes
                options.plane_indices = planes
                options.plane_interval_steps = 17
            native = NativeFixture(options, ctx, phase == 0, window_ends=ENDS)
            f = native.field if slices else feedback(native.field, mode)
        else:
            fused = slices and policy == 'linear-extrapolation' and fused_mix(mode)
            f = ports(ctx, coordinate, mode, points, dt, fused=fused)
    d = FieldSubcycledStepper(r, f, field_steps=3, current_policy=policy, sampling='dynamic')
    assert r._direct_enabled
    comm = ctx.solver_comm
    traffic = Traffic(ctx._error_comm)
    ctx._error_comm = traffic

    def drained():
        assert getattr(r, '_inflight_current_sum', None) is None
        assert all(req == MPI.REQUEST_NULL for req in traffic.requests)
        traffic.requests.clear()
        WORLD.Barrier()
        for channel in (WORLD, comm, ctx.leaders, traffic):
            if channel:
                assert not channel.Iprobe()
        WORLD.Barrier()

    def inventory(directory):
        return {p.name: sha256(p.read_bytes()).digest() for p in directory.iterdir()}

    frames, events = [], []
    if f is not None:
        rows = np.arange(len(points)) if d.current_rows is None else d.current_rows
        # Checked direct routes index dense frames, but only owned ports are valid.
        io = NS(context=ctx, _owned_rows=rows, _direct_routes=r._direct_routes)
    if start:
        r.step_index = start
        saved = d.export_history()
        saved['step'] = start
        if f is not None:
            path = root / str(start)
            if endpoint:
                prior = inventory(path)
            header = cf.frame_header(path, comm)
            frames = cf.read_frames(path, header, len(points), 1 if endpoint else start, rows, tuple(range(FIELDS[phase-1])))
            if native:
                restore_tiles(native, coordinate, path, start, phase, comm)
            last = frames[-1]
            if endpoint:
                assert len(frames) == 1 and last['electronic_step'] == start and last['field_step'] == 3*start
                frames.clear()
            f.step_index = last['field_step']
            f.A, f.E = last['A_field_integral_over_c'], last['E_at_points']
            saved.update(J_accepted=last['J_charge'].tolist(), J_preceding=last['J_previous'].tolist())
        d.restore_history(saved)

    if slices and native:
        instrument(native, start)
    schedule = CheckpointSchedule(interval_steps=end-start, initial_step=start, comm=WORLD)
    saves = []

    def save(step):
        assert step == end and len(frames) == (end-offset if f is not None else 0)
        drained()
        saves.append(step)
        if f is not None:
            path = root / str(step)
            if not comm.rank:
                path.mkdir(parents=True)
            comm.Barrier()
            if native:
                def check_prior():
                    assert inventory(root / str(start)) == prior

                save_tiles(native, coordinate, path, step, io, frames, check_prior)
            saved_frames = frames[-1:] if endpoint else frames
            count = len(saved_frames)
            layout = cf.plan_frames(io, saved_frames, count)
            cf.write_frames(path, io, saved_frames, layout, [])
            if not comm.rank:
                cf.write_index(path/'frames.json', saved_frames, layout)
            comm.Barrier()
            restored = cf.read_frames(path, cf.frame_header(path, comm), len(points), count, rows, tuple(range(n)))
            def owned(history):
                if d.current_rows is not None:
                    return history
                return [{k: v[f.current_rows] if isinstance(v, np.ndarray) else v
                         for k, v in item.items()} for item in history]
            assert digest(owned(restored), step-count) == digest(owned(saved_frames), step-count)
            if endpoint and start:
                assert inventory(root / str(start)) == prior

    def before(field):
        events.append(('before', field.step_index))

    def after(field):
        events.append(('after', field.step_index))

    def callbacks(i):
        return (before if f is not None and i % 2 and comm.rank == 0 else None,
                after if f is not None and i % 4 >= 2 and comm.rank == min(1, n-1) else None)

    expected = []
    for i in range(start+1, end+1):
        b, a = callbacks(i)
        for j in range(3*(i-1), 3*i):
            if b:
                expected.append(('before', j))
            if a:
                expected.append(('after', j+1))
        if reference:
            frame = d.step(before_field_step=b, after_field_step=a)
            if f is not None:
                frames.append(frame)
        if reference and (i-start) % 256 == 0:
            drained()
    if not reference:
        d.run_until(end, callbacks_at=callbacks, on_frame=frames.append, schedule=schedule, save=save)
    drained()
    assert events == expected and d.step_index == r.step_index == end and not r.failed
    if not reference:
        assert saves == [end] and schedule.last_saved_step == end
    result = None
    if f is not None:
        gathered = direct.gather_history(io, frames)
        if not comm.rank:
            result = digest(gathered[offset:] if reference else gathered, offset)
    drained()
    ctx._error_comm = traffic.comm
    r.close()
    if record and not reference:
        states = WORLD.gather(native.digest() if native else None, root=0)
        if not WORLD.rank:
            result = result + ' ' + sha256(''.join(states[:n]).encode()).hexdigest()
        if native:
            writer = native.field._plane_writer if slices else None
            native.close()
            if slices:
                assert writer.stream is None or writer.stream.closed
                assert not native.initial._handle
                if not comm.rank:
                    result += ' ' + verify_planes(root, phase, native.field.calculation.geometry.grid)
        if slices:
            WORLD.Barrier()
    ctx.close()
    return result


def main():
    root, phase = Path(sys.argv[1]), int(sys.argv[2])
    if not __debug__ or phase not in range(3) or (WORLD.size != (16, 12, 16)[phase] and not (WORLD.size == 2 and len(sys.argv) == 3)):
        raise RuntimeError('expected phases 0..2 with 16,12,16 ranks and assertions enabled')
    if len(sys.argv) > 3:
        from unittest.mock import patch
        from salmonpy import _material_handles
        grid, policy, mode, record, library, *extra = sys.argv[3:]
        assert not extra or (len(extra) == 1 and grid == 'coordinate')
        slices = extra == ['planes']
        stride = 7 if slices else None if extra == ['off'] else int(extra[0]) if extra else 1
        assert grid in ('regular', 'coordinate') and mode in ('checked', 'performance')
        assert policy in ('hold-last-accepted', 'linear-extrapolation')
        args = (root/grid/policy/mode, phase, grid == 'coordinate', policy, mode)
        with patch.object(_material_handles, '_library_path', return_value=Path(library)):
            expected = run(*args, True, record=Path(record), slices=slices)
            actual = run(*args, False, record=Path(record), stride=stride, slices=slices)
        if not WORLD.rank:
            assert actual.split()[0] == expected, (actual, expected)
            other = 'performance' if mode == 'checked' else 'checked'
            sibling = root/grid/policy/other/f'phase-{phase}.sha256'
            if sibling.exists():
                assert sibling.read_text(encoding='ascii') == actual, 'mode mismatch'
                print('MATCH modes', grid, policy, phase, flush=True)
            with (args[0]/f'phase-{phase}.sha256').open('x', encoding='ascii') as stream:
                stream.write(actual)
            print('PASS', phase, grid, policy, mode, ENDS[phase+1], actual, flush=True)
        return
    for grid in ('regular', 'coordinate'):
        for policy in ('hold-last-accepted', 'linear-extrapolation'):
            baseline = None
            for mode in ('performance', 'checked'):
                args = (root/grid/policy/mode, phase, grid == 'coordinate', policy, mode)
                expected = run(*args, True)
                actual = run(*args, False)
                if WORLD.rank == 0:
                    assert actual == expected and (baseline is None or baseline == actual), (actual, expected, baseline)
                    baseline = actual
                    print('PASS', phase, grid, policy, mode, ENDS[phase+1], actual, flush=True)


if __name__ == '__main__':
    main()
