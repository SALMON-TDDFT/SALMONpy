"""16-rank synthetic dynamic sampling and owner history integration."""
import numpy as np

from check_layout_coupled_mpi import (
    WORLD, SHAPE, STEPS, ParallelContext, ResponseSession, direct, drive, layout,
)
from salmonpy.coupled import FieldSubcycledStepper, NativeEHField
from salmonpy.timing import crystal_default


class FieldCalls:
    """Forward actual MPI calls and record only the stepping interval."""
    def __init__(self, comm):
        self.comm = comm
        self.reductions = []
        self.flags = 0

    def __getattr__(self, name):
        return getattr(self.comm, name)

    def Allreduce(self, send, recv, **kwargs):
        self.reductions.append(send.nbytes)
        return self.comm.Allreduce(send, recv, **kwargs)

    def allgather(self, value):
        if type(value) is bool:
            self.flags += 1
        return self.comm.allgather(value)


def synthetic_field(ctx, chosen, mode, field_type=NativeEHField):
    f = object.__new__(field_type)
    f.context = ctx
    f.point_ids = chosen.parallel_plan.point_ids
    f.dt = .0015
    f.capacity = STEPS * 2
    f.step_index = 0
    f.failed = f.closed = False
    f._manifest = {}
    f._write_manifest = lambda: None
    f._port_layout = None
    owners = direct._yee_tiles(SHAPE, chosen.field_grid, ctx.solver_comm.size)
    f.current_rows = np.array([i for i, p in enumerate(f.point_ids)
                               if ctx.solver_comm.rank in owners(chosen.points[p])], dtype=np.intp)
    f.E = np.zeros((len(f.point_ids), 3))
    f.A = f.E.copy()

    def pack():
        f.A = f.A[f.current_rows]
        f.E = f.E[f.current_rows]

    def advance(current):
        f.step_index += 1
        a = np.array([drive((f.step_index-1)//2, p) for p in f.point_ids])
        if mode == 'performance':
            a = a[f.current_rows]
        f.A = a
        f.E = a + f.step_index
        return a.copy()

    def block(now, previous, *, field_steps, current_policy):
        assert field_steps == 2 and current_policy == 'hold-last-accepted'
        f.step_index += 1
        return advance(now)

    f._pack_ports = pack
    f.advance_owned = advance
    f.advance_substeps = block
    return f


def snapshot(frame):
    return tuple((key, (v.dtype.str, v.shape, v.tobytes()) if isinstance(v, np.ndarray) else v)
                 for key, v in frame.items())


def run(case, mode, window):
    chosen, sizes = layout(case)
    ctx = ParallelContext.create(WORLD, chosen.parallel_plan)
    r = ResponseSession(ctx, chosen.bindings, dt=.003, execution_mode=mode)
    for state in r.states.values():
        state.timing = crystal_default(r.dt)
    field = synthetic_field(ctx, chosen, mode) if ctx.group.role == 'field' else None
    driver = FieldSubcycledStepper(r, field, field_steps=2, current_policy='hold-last-accepted',
                                   sampling='dynamic')
    assert r._direct_enabled and driver._merge_response_admission
    events = []
    expected_events = []

    def record(f, kind):
        rows = f.current_rows if mode == 'checked' else slice(None)
        events.append((kind, f.step_index, f.E[rows].tobytes(),
                       driver.field_current[rows].tobytes()))

    pairs = []
    for i in range(STEPS):
        before = after = None
        if field is not None:
            if i % 4 in (1, 3) and ctx.solver_comm.rank == 0:
                before = lambda f: record(f, 'before')
            if i % 4 in (2, 3) and ctx.solver_comm.rank == 2:
                after = lambda f: record(f, 'after')
            for j in range(2):
                if before:
                    expected_events.append(('before', 2*i+j))
                if after:
                    expected_events.append(('after', 2*i+j+1))
        pairs.append((before, after))

    if field is not None:
        calls = FieldCalls(ctx.solver_comm)
        ctx.solver_comm = calls
    frames = []
    if window:
        for start in range(0, STEPS, 11):
            frames.extend(driver.step_window(pairs[start:start+11]))
    else:
        for before, after in pairs:
            frames.append(driver.step(before_field_step=before, after_field_step=after))
    if field is not None:
        ctx.solver_comm = calls.comm
        if mode == 'performance':
            assert calls.reductions == ([34]*5 if window else [8]*STEPS), calls.reductions
        else:
            assert calls.flags == STEPS, calls.flags
        if ctx.is_leader:
            print(case, mode, 'window' if window else 'step', 'Allreduce', len(calls.reductions),
                  'input bytes per rank', sum(calls.reductions), 'bool allgather', calls.flags, flush=True)
    assert driver.step_index == r.step_index == STEPS and not r.failed
    assert [e[:2] for e in events] == expected_events
    history = []
    local = []
    if field is not None:
        for i, frame in enumerate(frames):
            assert frame['point_sampling'] == ('per-optical-step' if i % 4 else 'electronic-endpoint')
            rows = field.current_rows if mode == 'checked' else slice(None)
            local.append(snapshot({k: v[rows] if isinstance(v, np.ndarray) else v for k, v in frame.items()}))
        gathered = driver.gather_history(frames)
        if mode == 'performance' and not ctx.is_leader:
            assert gathered is None
        if ctx.is_leader:
            assert len(gathered) == STEPS
            points = tuple(field.point_ids)
            previous = np.zeros((len(points), 3))
            for i, frame in enumerate(gathered):
                assert (frame['electronic_step'], frame['field_step']) == (i+1, 2*i+2)
                a = np.array([drive(i, p) for p in points])
                j = np.empty_like(a)
                k = sizes['alpha']
                for row, p in enumerate(points):
                    if case == 'auto' or p <= 4:
                        j[row] = k*(p-a[row, ::-1]) + k*(k-1)//2
                    else:
                        j[row] = a[row]-p
                for key, expected in [('A_electronic_over_c', a), ('A_field_integral_over_c', a),
                                      ('E_at_points', a+(2*i+2)), ('J_charge', j), ('J_previous', previous)]:
                    assert frame[key].tobytes() == expected.tobytes(), (case, mode, i, key)
                previous = j
                history.append(snapshot(frame))
    else:
        assert all(frame is None for frame in frames)
        assert all(s.count == STEPS for s in r.states.values())
    r.close()
    ctx.close()
    return events, local, history


if __name__ == '__main__':
    if WORLD.size != 16 or not __debug__:
        raise RuntimeError('requires 16 ranks with assertions enabled')
    for case in ('auto', 'mixed', 'explicit'):
        reference = None
        for mode in ('checked', 'performance'):
            baseline = run(case, mode, False)
            actual = run(case, mode, True)
            assert baseline == actual, (case, mode, WORLD.rank)
            if reference is not None:
                assert reference == actual, (case, WORLD.rank)
            reference = actual
            WORLD.Barrier()
            if not WORLD.rank:
                print('PASS', case, mode, STEPS, 'frames', len(actual[2]), flush=True)
