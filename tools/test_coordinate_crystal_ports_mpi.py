"""Manual synthetic checks of sparse crystal ports on caller-owned field MPI.

No electronic solver or GS is opened. The supplied coordinate field is driven
with synthetic point currents. Normal/rejected input, collective candidates,
local work, subcycle endpoint reduction and caller-MPI survival are checked.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--grid', nargs=3, type=int, required=True)
    parser.add_argument('--package-root', type=Path)
    parser.add_argument('--repartition', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(args.package_root or Path(__file__).resolve().parents[1]))
    from mpi4py import MPI
    from salmonpy.coupled import CoordinateEHField
    from salmonpy.fdtd import FDTD
    from salmonpy.errors import InputError
    comm = MPI.COMM_WORLD
    cfg = json.loads(args.input.read_text(encoding='utf-8'))
    calculation = FDTD._from_coordinate_data(cfg['coordinate_field'])
    context = SimpleNamespace(group=SimpleNamespace(role='field'), solver_comm=comm,
                              plan=SimpleNamespace(point_ids=(10,)))
    dest = args.output.absolute()
    if comm.rank == 0:
        dest.mkdir(parents=True, exist_ok=False)
    comm.Barrier()
    point = tuple(cfg['point'])
    rejected = False
    try:
        CoordinateEHField(context, calculation, dest/'bad',
                          points={10: (999, 999, 999) if comm.rank == comm.size - 1 else point},
                          grid=tuple(args.grid))
    except InputError:
        rejected = True
    assert all(comm.allgather(rejected))
    field = CoordinateEHField(context, calculation, dest/'field',
                              points={10: point}, grid=tuple(args.grid))
    try:
        initial = field._local_state.fields_split
        for invalid in (float('nan'), float('inf')):
            bad = np.zeros((1, 3))
            if comm.rank == comm.size - 1:
                bad[0, 0] = invalid
            rejected = False
            try:
                field.advance_owned(bad)
            except InputError:
                rejected = True
            assert all(comm.allgather(rejected))
            assert field.step_index == 0
            np.testing.assert_array_equal(initial, field._local_state.fields_split)
        current = np.array([[.001, .002, .003]])
        before = field.port_reductions
        for _ in range(2):
            field.advance_substeps(current, None, field_steps=4, current_policy='hold-last-accepted')
        assert field.port_reductions - before == 2
        path = dest/f'field-{comm.rank}.bin'
        field.checkpoint(path)
        checkpoint_paths = comm.allgather(str(path))
        factory = field.repartition_candidate if args.repartition else field.restore_candidate
        payload = checkpoint_paths if args.repartition else path
        A, E = field.A.copy(), field.E.copy()
        field.advance_substeps(current, None, field_steps=4, current_policy='hold-last-accepted')
        expected = field._local_state.fields_split
        bad = factory(payload, expected_step=7 if comm.rank == comm.size - 1 else 8,
                                      expected_A=A.tolist(), expected_E=E.tolist())
        error = None
        try:
            bad.stage()
        except InputError as exc:
            error = str(exc)
        assert any(comm.allgather(error))
        bad.discard()
        np.testing.assert_array_equal(expected, field._local_state.fields_split)
        good = factory(payload, expected_step=8, expected_A=A.tolist(), expected_E=E.tolist())
        good.stage()
        good.publish()
        field.step_index = 8
        field.A, field.E = A, E
        field.advance_substeps(current, None, field_steps=4, current_policy='hold-last-accepted')
        np.testing.assert_array_equal(expected, field._local_state.fields_split)
        work = np.asarray(field.work_history)
        np.testing.assert_allclose(work[:, 0], work[:, 1], atol=1e-18, rtol=1e-13)
        np.savez(dest/f'local-{comm.rank}.npz', fields=expected, work=work)
    finally:
        field.close()
    assert comm.allreduce(1) == comm.size
    if comm.rank == 0:
        (dest/'result.json').write_text(json.dumps({
            'ranks':comm.size, 'grid':args.grid, 'rank_local_invalid_input_rejected':True,
            'rejected_candidate_preserves_state':True, 'retry_matches_continuous':True,
            'port_reductions_per_four_optical_updates':1, 'caller_MPI_survives_close':True,
        }, indent=2)+'\n', encoding='utf-8')
        print('PASS: collective input, sparse ports, direct retry and caller MPI', flush=True)


if __name__ == '__main__':
    main()
