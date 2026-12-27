"""Synthetic coordinate Yee planes. No solver advances.

PYTHONPATH=.:tools mpirun -np 16 python -B -m mpi4py tools/check_coordinate_planes_mpi.py NEW_ROOT AUDITED_LD_LIBRARY
"""
import ctypes as ct
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from mpi4py import MPI

from check_coordinate_native_repartition_mpi import calculation
from salmonpy import _material_handles
from salmonpy.coupled import CoordinateEHField, read_coordinate_planes, read_coordinate_plane_geometry
from salmonpy.errors import InputError
from salmonpy.fdtd import CurrentSource

world = MPI.COMM_WORLD
steps = 257
planes = ((2, 4), (0, 0), (1, 8), (0, 13))


def synthetic(step, offset, core):
    i, j, k = offset
    z, y, x = np.indices(core[::-1])
    label = step*1000000 + (k+z)*10000 + (j+y)*100 + i+x
    data = label + np.arange(12)[:, None, None, None]/16
    data[::2, :, :, :] *= -0.5
    data[:2, :, :, 0] = -0. if i == 0 else data[:2, :, :, 0]
    return data


def exercise(root, mode, stride, history, fault=False):
    folder = root/f'{mode}-{stride}-{history}-{fault}'
    calc = calculation()
    calc = replace(calc, material_ids=None, steps=steps,
                   source=CurrentSource(calc.source.profile, np.zeros(steps)))
    ctx = NS(solver_comm=world, group=NS(role='field'), plan=NS(point_ids=(0,)))
    field = CoordinateEHField(ctx, calc, folder, points={0: (12, 4, 4)}, grid=(4, 2, 2),
                              execution_mode=mode, analysis_interval_steps=history,
                              plane_indices=planes, plane_interval_steps=stride)
    tile = field._fdtd
    local = field._local_state
    target = folder/'planes.bin'

    def stub(handle, n, indices, current, advance, sample, electric, volumes, work, *rest):
        assert advance
        for addr, size in ((electric, 3*n), (volumes, n), (work, 2)):
            ct.memset(addr, 0, size*8)
        local._fields.fill(np.nan)  # Poison every halo.
        local._fields[:, 1:-1, 1:-1, 1:-1] = synthetic(field.step_index+1, tile.offset, tile.core)
        return 0

    field._fn = stub
    field._mix = lambda base, *args: base
    first = 11
    local.step_number = field.step_index = first
    local._observation_start = first
    if fault and world.rank == 1:
        field._plane_writer.stream.close()
    for _ in range(first, steps):
        field._port(np.zeros((1, 3)), advance=True, collect=False)
    assert len(field.work_history) == (steps//history-first//history if history else 0)
    error = None
    try:
        field.close()
    except InputError as exc:
        error = str(exc)
    assert all(world.allgather(bool(error) == fault)), error
    assert not local._handle
    if world.rank:
        return
    if not stride:
        assert not target.exists()
        return
    if fault:
        try:
            next(read_coordinate_planes(target))
        except ValueError:
            return
        raise AssertionError('partial plane output accepted')
    assert list(folder.glob('planes*')) == [target]
    for axis, index in planes:
        ids, pml = read_coordinate_plane_geometry(target, axis, index)
        expected_ids = np.take(calc.material_ids, index, axis=3-axis)
        np.testing.assert_array_equal(ids, expected_ids)
        np.testing.assert_array_equal(pml, calc.pml_thickness)
    data = read_coordinate_planes(target)
    digest = sha256()
    count = 0
    mesh = calc.geometry.grid
    for t in range(first+1, steps+1):
        if t % stride:
            continue
        split = synthetic(t, (0, 0, 0), mesh.counts)
        full = split[0::2]+split[1::2]
        for a, p in planes:
            n, te, th, axis, index, e, h, faces = next(data)
            assert (n, axis, index) == (t, a, p)
            assert (te, th) == (t*field.dt, (t+.5)*field.dt)
            assert all(np.array_equal(x, y) for x, y in zip(faces, mesh.cell_faces))
            expected = np.take(full, p, axis=3-a)
            assert e.tobytes()+h.tobytes() == expected.tobytes()
            digest.update(expected)
            count += 1
    assert next(data, None) is None
    print('PASS', mode, stride, history, count, target.stat().st_size, digest.hexdigest(), flush=True)
    return digest.hexdigest()


def run(root):
    if not world.rank:
        root.mkdir(parents=True, exist_ok=False)
    world.Barrier()
    results = []
    for mode in ('performance', 'checked'):
        results.append([exercise(root, mode, stride, history) for stride, history in
                        ((None, 5), (17, None), (1, 7), (17, 1))])
        exercise(root, mode, 17, None, True)
        assert results[-1][1] == results[-1][3]
    assert results[0] == results[1]
    world.Barrier()
    if not world.rank:
        print('PASS modes, off, ordered output, independent histories and failed writer')


if __name__ == '__main__':
    if not __debug__ or world.size != 16:
        raise RuntimeError('requires 16 ranks and assertions')
    with patch.object(_material_handles, '_library_path', return_value=Path(sys.argv[2])):
        run(Path(sys.argv[1]).resolve())
