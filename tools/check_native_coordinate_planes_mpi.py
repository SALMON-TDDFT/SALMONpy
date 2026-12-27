"""Compare native checkpoint state to every saved Yee plane without time evolution.

PYTHONPATH=.:tools mpirun -np 16 python -B -m mpi4py tools/check_native_coordinate_planes_mpi.py NEW_ROOT AUDITED_LD_LIBRARY
"""
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from mpi4py import MPI

from check_coordinate_native_repartition_mpi import arrays, calculation, dynamic, fill, record
from salmonpy import _material_handles
from salmonpy.coupled import CoordinateEHField, read_coordinate_planes
from salmonpy.fdtd import FDTDState
from salmonpy.plane_movie import _position

world = MPI.COMM_WORLD
rank = world.rank
steps = (2, 4)


def inject(tile, folder, step):
    """Stamp a new synthetic fixture, never write into an existing user checkpoint."""
    tile._local.save_checkpoint(folder)
    path = folder/'state.bin'
    data, values = arrays(path)
    fill(values, rank)
    # The checkpoint includes a stencil shell outside the MPI halo.
    core = values['f'][2:-2, 2:-2, 2:-2]
    assert core.shape == (*tile.core, 12)
    x, y, z = np.indices(tile.core)
    i, j, k = tile.offset
    label = step*1000000 + (i+x)*10000 + (j+y)*100 + k+z
    for q in range(12):
        core[..., q] = (label+q/16)*(-.25 if q % 2 else 1.)
    # Signed zeros must be independent of tile boundaries.
    core[..., :2][label % 113 == 0] = -0.
    struct.pack_into('=i', data, 84, step)
    path.write_bytes(data)
    header = folder/'checkpoint.json'
    meta = json.loads(header.read_bytes())
    meta.update(step_number=step, observation_start=step,
                field_steps=dict(E=step, H_twice=2*step+1, material=step))
    meta['files']['state.bin'] = record(path)
    header.write_text(json.dumps(meta), encoding='utf-8')
    state = FDTDState._load_checkpoint(folder, allow_mpi=True)
    try:
        tile._attach(local=state)
    except BaseException:
        state.close()
        raise
    previous = tile._local
    tile._local = state
    previous.close()
    assert not previous._handle
    return values


def inspect(tile, folder, seeded, step, mesh):
    local = tile._local
    local.save_checkpoint(folder)
    meta = json.loads((folder/'checkpoint.json').read_bytes())
    assert meta['field_steps'] == dict(E=step, H_twice=2*step+1, material=step)
    for name, item in meta['files'].items():
        assert record(folder/name) == item
    data, saved = arrays(folder/'state.bin')
    assert struct.unpack_from('=i', data, 84)[0] == step
    # Check the actual material and PML tables, including the off-diagonal
    # tensor and the two dispersive poles of the second medium.
    for key in (*dynamic, 'owner', 'background', 'gamma', 'omega', 'boundary%rate'):
        assert saved[key].shape == seeded[key].shape, key
        assert saved[key].tobytes() == seeded[key].tobytes(), key
    tensor = saved['background'][:, :, 1]
    assert np.any(np.triu(tensor, 1) != 0.)
    assert np.all(saved['gamma'][:, 1] > 0.)
    assert np.all(saved['omega'][:, 1] > 0.)
    for axis, (off, n) in enumerate(zip(tile.offset, tile.core)):
        pos = saved['coord'][1:n+1, axis]
        width = saved['h'][2:n+2, axis]
        for component in range(6):
            center = (axis == component % 3) != (component >= 3)
            expected = pos+.5*width if center else pos
            actual = _position(np.asarray(mesh.cell_faces[axis]), center)[off:off+n]
            assert actual.tobytes() == expected.tobytes(), (axis, off, n, actual, expected)
    raw = saved['f'][2:-2, 2:-2, 2:-2]
    assert raw.transpose(3, 2, 1, 0).tobytes() == local._fields[:, 1:-1, 1:-1, 1:-1].tobytes()
    result = np.stack([raw[..., q]+raw[..., q+1] for q in range(0, 12, 2)], axis=-1)
    owners = np.unique(saved['owner'][:, 1:-1, 1:-1, 1:-1])
    return tile.offset, tile.core, result, owners, bool(np.any(saved['boundary%rate'] > 0.))


def check_extents(writer, tile, planes):
    """Catch overlapping writes even if both writers would emit identical values."""
    owned = [(3-axis, index-tile.offset[axis]) for axis, index in planes
             if tile.offset[axis] <= index < tile.offset[axis]+tile.core[axis]]
    assert [(dim, i) for _, dim, i in writer.parts] == owned
    spans = []
    for offset, dim, _ in writer.parts:
        pixels = np.prod([n for d, n in enumerate(tile.core) if d != 3-dim])
        spans.append((offset, offset+sha256().digest_size+6*8*int(pixels)))
    gathered = world.gather(spans)
    if not rank:
        cursor = 0
        for begin, end in sorted(span for group in gathered for span in group):
            assert begin == cursor and end > begin, (cursor, begin, end)
            cursor = end
        assert cursor == writer.width


def run(root, mode, grid):
    calc = calculation()
    mesh = calc.geometry.grid
    planes = tuple((a, i) for a in (2, 0, 1) for i in range(mesh.counts[a]))
    ctx = NS(solver_comm=world, group=NS(role='field'), plan=NS(point_ids=(0,)))
    field = CoordinateEHField(ctx, calc, root, points={0: (12, 4, 4)}, grid=grid,
                              execution_mode=mode, analysis_interval_steps=None,
                              plane_indices=planes, plane_interval_steps=2)
    tile = field._fdtd
    reference = []
    try:
        check_extents(field._plane_writer, tile, planes)
        for step in steps:
            seeded = inject(tile, root/f'in-{step}-{rank}', step)
            field._plane_writer.capture(tile._local.step_number, tile._local._fields)
            parts = world.gather(inspect(tile, root/f'out-{step}-{rank}', seeded, step, mesh))
            if not rank:
                volume = np.empty((*mesh.counts, 6))
                cover = np.zeros(mesh.counts, dtype=int)
                materials = set()
                for offset, size, block, ids, _ in parts:
                    region = tuple(slice(i, i+n) for i, n in zip(offset, size))
                    volume[region] = block
                    cover[region] += 1
                    materials.update(ids)
                assert np.all(cover == 1)
                assert {0, 1, 2} <= materials, materials
                assert any(part[-1] for part in parts)
                reference.append(volume)
    finally:
        field.close()
    assert not tile._local._handle and tile._comm is None and field._plane_writer.stream.closed
    world.Barrier()
    if rank:
        return
    stream = read_coordinate_planes(root/'planes.bin')
    digest = sha256()
    for step, volume in zip(steps, reference, strict=True):
        for axis, index in planes:
            t, te, th, a, k, e, h, faces = next(stream)
            assert (t, a, k) == (step, axis, index)
            assert (te, th) == (step*calc.dt, (2*step+1)*calc.dt/2)
            for actual, expected in zip(faces, mesh.cell_faces, strict=True):
                assert actual.tobytes() == np.asarray(expected, dtype=float).tobytes()
            plane = np.take(volume, index, axis=axis).transpose(2, 1, 0)
            for q, component in enumerate((*e, *h)):
                assert component.tobytes() == plane[q].tobytes(), (step, axis, index, q)
                digest.update(component)
    assert next(stream, None) is None
    print('PASS', mode, grid, mesh.counts, len(steps)*len(planes), digest.hexdigest(), flush=True)
    return digest.hexdigest()


if __name__ == '__main__':
    if not __debug__ or world.size != 16:
        raise RuntimeError('requires 16 MPI ranks and assertions')
    base = Path(sys.argv[1])
    if not rank:
        base.mkdir()
    world.Barrier()
    with patch.object(_material_handles, '_library_path', return_value=Path(sys.argv[2])):
        checks = [run(base/f'{mode}-{i}', mode, grid)
                  for i, grid in enumerate(((4, 2, 2), (2, 4, 2)))
                  for mode in ('performance', 'checked')]
    if not rank:
        assert len(set(checks)) == 1
        print("MATCH both modes and decompositions", flush=True)
    world.Barrier()
