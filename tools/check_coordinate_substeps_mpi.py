"""Synthetic nonuniform CP field. From the source tree with PYTHONPATH=.:salmonpy/tests
mpirun -np 2 python -B -m mpi4py tools/check_coordinate_substeps_mpi.py NEW_ROOT
"""
from contextlib import ExitStack
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from mpi4py import MPI

from salmonpy.coordinate_coupling import CoordinateEHField
from test_coordinate_coupling import calculation


def snapshot(field):
    local = field._local_state
    # Time-centered H needs the preceding half-step, including interpolation halos.
    axes = local.calculation.geometry.grid.cell_faces
    samples = local.sample_fields([[axis[i] for axis in axes] for i in (0, 2, -1)])
    # CP checkpoint files mask three unavailable energy-balance columns.
    # Compare published histories and all raw rows generated after restart.
    return tuple(np.asarray(x).tobytes() for x in (
        field.A, field.E, field.volumes, field._local_A, field._local_E, local._fields,
        samples['E'], samples['H'], *local._buffers, local.history, local.material_history, local.source_history,
        local.balance_history, *(rows[7:] for rows in local._histories), field.work_history))


def bits(a, b):
    assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def run(root, comm, point, policy):
    ctx = SimpleNamespace(group=SimpleNamespace(role='field'), solver_comm=comm,
                          plan=SimpleNamespace(point_ids=(10,)))
    with ExitStack() as stack:
        def make(name, **kwargs):
            field = CoordinateEHField(ctx, calculation(), root/name, points={10: point},
                                      grid=(2, 1, 1), execution_mode='performance', **kwargs)
            stack.callback(field.close)
            field._pack_ports()
            return field

        ref = make('one')
        ref._block_fn = None
        block = make('block')
        assert block._block_fn is not None
        block._block_fn = Mock(wraps=block._block_fn)
        ref._fn = Mock(wraps=ref._fn)
        sampled = make('sampled', diagnostic_interval_steps=4)
        restarts = ((block, make('full-resume')), (sampled, make('resume', diagnostic_interval_steps=4)))
        plane = make('planes', plane_indices=((0, 2),), plane_interval_steps=2)
        j = np.array([[.001, .002, -.003]])[block.current_rows]
        previous = None
        for n in range(5):
            for f in (ref, block, plane):
                f.advance_substeps(j, previous, field_steps=3, current_policy=policy)
                assert f.step_index == f._local_state.step_number == 3*(n+1)
                diff = [k for k, (u, v) in enumerate(zip(snapshot(f), snapshot(ref), strict=True)) if u != v]
                assert not diff, (comm.rank, f.directory, n, diff)
            sampled.advance_substeps(j, previous, field_steps=3, current_policy=policy)
            for left, right in zip(snapshot(sampled)[:8], snapshot(ref)[:8], strict=True):
                assert left == right
            bits(sampled.work_history, ref.work_history)
            h = sampled._local_state.history
            bits(h[:, 2:8], ref._local_state.history[:, 2:8])
            bits(h[::4], ref._local_state.history[::4])
            energy = sampled.gather_energy_balance()
            all_steps = ref.gather_energy_balance()
            if not comm.rank:
                bits(energy, all_steps[::4])
            for source, resumed in restarts:
                if n >= 2:
                    resumed.advance_substeps(j, previous, field_steps=3, current_policy=policy)
                    assert snapshot(resumed) == snapshot(source)
            assert block._block_fn.call_count == n+1 and ref._fn.call_count == 3*(n+1)
            assert block._fdtd.communication == ref._fdtd.communication
            assert not hasattr(plane._local_state._port_workspace, 'rows')
            if n == 1:
                for i, (source, resumed) in enumerate(restarts):
                    path = root/f'tile-{comm.rank}-{i}.bin'
                    source.checkpoint(path, full_ports=(source.A, source.E), port_rows=source.current_rows.tolist())
                    candidate = resumed.restore_candidate(path, expected_step=6,
                        expected_A=source.A.tolist(), expected_E=source.E.tolist())
                    candidate.stage()
                    candidate.publish()
                    resumed.step_index = 6
                    resumed.A, resumed.E = source.A.copy(), source.E.copy()
            previous, j = j, -j


if __name__ == '__main__':
    world = MPI.COMM_WORLD
    if world.size != 2 or not __debug__:
        raise RuntimeError('requires two ranks and assertions')
    root = Path(sys.argv[1])/'substeps'
    if not world.rank:
        root.mkdir()
    world.Barrier()
    for x in (2, 4):
        for policy in ('hold-last-accepted', 'linear-extrapolation'):
            run(root/f'{x}-{policy}', world, (x, 2, 2), policy)
            world.Barrier()
            if not world.rank:
                print('PASS', x, policy, flush=True)
