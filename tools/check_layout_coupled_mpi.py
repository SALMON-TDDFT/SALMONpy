"""16-rank synthetic layer planning through J collection. No field or material solver."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy import _direct_response as direct
from salmonpy.distributed import ParallelContext
from salmonpy.examples.mpi_mixed_native import _select_layout
from salmonpy.fdtd import PlaneWave
from salmonpy.fields import AcosPulse
from salmonpy.geometry import Grid
from salmonpy.layers import assemble_native_layers
from salmonpy.material_response import MaterialBinding, ResponseSession

WORLD = MPI.COMM_WORLD
SHAPE = (40, 40, 40)
STEPS = 48


def drive(step, point):
    x = step / 16
    if step % 6 >= 4:
        x += point / 8
    sign = 0. if step % 6 == 3 and point == 1 else -0.
    return np.array([x, sign, -x])


def binding(key):
    def create(prepared, point, dt, context):
        assert prepared == key
        state = SimpleNamespace(count=0)

        def step(a):
            assert a.tobytes() == drive(state.count, point).tobytes()
            state.count += 1
            if key == 'alpha':
                return point + context.solver_comm.rank - a[::-1]
            return -point + a

        state.step = step
        state.close = lambda: None
        return state

    provider = SimpleNamespace(identity=key, prepare=lambda context: key)
    backend = SimpleNamespace(identity=key, execution='collective', create_state=create,
                              reduction='sum' if key == 'alpha' else 'leader')
    return MaterialBinding(key, provider, backend)


def layout(case):
    if case == 'auto':
        sizes = {'alpha': 3}
        options = {'points_per_group': {'alpha': 2}}
        widths = [4]
    elif case == 'mixed':
        sizes = {'alpha': 2, 'beta': 4}
        options = {'points_per_group': {'alpha': 3, 'beta': 3}}
        widths = [2, 3]
    else:
        sizes = {'alpha': 12, 'beta': 12}
        options = {'model_groups': {'film': ['alpha', 'beta']}}
        widths = [2, 3]
    data = {
        'schema': 'salmonpy.native-layers/1',
        'length_unit': 'bohr',
        'axis': 0,
        'origin_cell': [19, 20, 20],
        'layers': [
            dict(id=k, material_id=k, thickness=2., transverse_cells=[2, width])
            for k, width in zip(sizes, widths)
        ],
    }
    base = assemble_native_layers(data, {k: binding(k) for k in sizes},
                                  grid=Grid(SHAPE, (2.,)*3), dt=.003, steps=STEPS,
                                  source=PlaneWave(AcosPulse(.001, 20., .15), 0, -16.),
                                  field_grid=(1, 4, 1), rank_budget=16, ranks_per_point=sizes,
                                  **options)
    grid, _, chosen = _select_layout(WORLD, base.parallel_plan, base.points if not WORLD.rank else None,
                                     SHAPE, base.field_grid, 'auto', base)
    groups = chosen.parallel_plan.groups
    if case == 'auto':
        assert grid == (1, 1, 4) and chosen.material_grouping == 'stripe-v1'
        assert groups != base.parallel_plan.groups
    else:
        assert groups == base.parallel_plan.groups
        expected = [(2, 3), (2, 1), (4, 3), (4, 3)] if case == 'mixed' else [(12, 10)]
        assert [(len(g.ranks), len(g.point_ids)) for g in groups if g.role == 'material'] == expected
    return chosen, sizes


def run(case, mode):
    chosen, sizes = layout(case)
    ctx = ParallelContext.create(WORLD, chosen.parallel_plan)
    session = ResponseSession(ctx, chosen.bindings, dt=.003, execution_mode=mode)
    field = ctx.group.role == 'field'
    points = tuple(chosen.parallel_plan.point_ids)
    assert points == tuple(range(1, 9 if case == 'auto' else 11))
    if field:
        owners = direct._yee_tiles(SHAPE, chosen.field_grid, ctx.solver_comm.size)
        rows = [i for i, p in enumerate(points) if ctx.solver_comm.rank in owners(chosen.points[p])]
        # Independent tile check using the center and three lower Yee faces.
        coords = np.unravel_index(ctx.solver_comm.rank, chosen.field_grid, order='F')
        widths = np.ceil(np.array(SHAPE) / chosen.field_grid).astype(int)
        lower = coords * widths
        upper = lower + widths
        reference = []
        for i, p in enumerate(points):
            cells = np.array(chosen.points[p]) - np.vstack((np.zeros(3, int), np.eye(3, dtype=int)))
            if np.any(np.all((lower <= cells) & (cells < upper), axis=1)):
                reference.append(i)
        assert rows == reference
        session._field_local_rows = tuple(rows)
    direct.configure(session)
    assert session._direct_enabled
    for step in range(STEPS):
        payload = None
        if field:
            a = np.array([drive(step, p) for p in points])
            payload = a[rows] if mode == 'performance' else a
        j = session._step_from_field(payload, None)
        assert session.step_index == step+1 and not session.failed
        if field:
            expected = np.empty_like(a)
            k = sizes['alpha']
            for i, p in enumerate(points):
                if case == 'auto' or p <= 4:
                    expected[i] = k*(p-a[i, ::-1]) + k*(k-1)//2
                else:
                    expected[i] = a[i]-p
            local = j if mode == 'performance' else j[rows]
            assert local.tobytes() == expected[rows].tobytes(), (case, mode, WORLD.rank, step)
            if mode == 'checked' and ctx.is_leader:
                assert j.tobytes() == expected.tobytes()
        else:
            assert set(session.states) == set(ctx.group.point_ids)
            assert all(state.count == step+1 for state in session.states.values())
    session.close()
    ctx.close()
    WORLD.Barrier()
    if WORLD.rank == 0:
        print('PASS', case, mode, chosen.field_grid, chosen.material_grouping, STEPS, flush=True)


if __name__ == '__main__':
    if WORLD.size != 16 or not __debug__:
        raise RuntimeError('requires 16 ranks with assertions enabled')
    for case in ('auto', 'mixed', 'explicit'):
        for mode in ('checked', 'performance'):
            run(case, mode)
