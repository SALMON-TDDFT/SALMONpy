"""Synthetic checkpoint I/O on the actual embedded E/H library. No time steps.

Use a matching audited host-MPI build record, a fresh absolute shared directory
and a separate MPI launch for each phase (one native lifetime per process):
  PYTHONPATH=. mpirun -np 16 python -m mpi4py tools/check_eh_native_repartition_mpi.py BUILD ROOT save checked
  PYTHONPATH=. mpirun -np 16 python -m mpi4py tools/check_eh_native_repartition_mpi.py BUILD ROOT retile checked
Repeat in a new directory for performance. The synthetic V1 image and digest
catalog are test fixtures, not restart inputs for a physical run.
"""
import ctypes as c
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace as NS

from mpi4py import MPI
import numpy as np

from salmonpy._coupled_checkpoint import _verify_shard, _checkpoint_failure
from salmonpy.errors import RuntimeFailure
from salmonpy.api import _bind_field_operations
from salmonpy.coupled import NativeEHField
from salmonpy.examples._inputs import read_example
from salmonpy.examples.mpi_mixed_native import _field_models
from salmonpy._native_checkpoint import NativeRestoreCandidate

world = MPI.COMM_WORLD
rank = world.rank
SPATIAL = 'sp_eh_spatial_checkpoint'
LOCAL = 'sp_eh_checkpoint'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def resources(field, name='sp_eh_resources'):
    values = (c.c_int * 3)()
    query = getattr(field.lib, name)
    query.argtypes = [c.POINTER(c.c_int)]
    query.restype = c.c_int
    assert query(values) == 0
    return tuple(values)


def save(field, path, symbol=SPATIAL, *, reject=False):
    _bind_field_operations(field.lib, (symbol,))
    rc = field._call(getattr(field.lib, symbol), os.fsencode(path), 0)
    assert world.allgather(bool(rc)) == [reject]*world.size, rc


# Native V1 stream uses int32/logical32, real64 and Fortran array order.
HEADER = struct.Struct('=32s25i4d3i2d')
NAMES = ('ex_y ex_z ey_z ey_x ez_x ez_y hx_y hx_z hy_z hy_x hz_x hz_y '
         'ex_s ey_s ez_s hx_s hy_s hz_s rjx_fdtd_ld rjy_fdtd_ld rjz_fdtd_ld '
         'ex_old_ld ey_old_ld ez_old_ld current coupling_h_left '
         'rjx_ld rjx_old_ld rjy_ld rjy_old_ld rjz_ld rjz_old_ld px_ld py_ld pz_ld').split()


def oracle(template, origin, mapping, *, points=2, capacity=8):
    """Build an expected shard from global coordinates, never reading donor values."""
    data = bytearray(template.read_bytes())
    h = list(HEADER.unpack_from(data))
    assert h[0].rstrip() == b'SALMONPY_EH_SPATIAL_V1' and h[1:3] == [capacity, 0]
    assert h[21:26] == [1, 2, 2, 0, 0]
    lo, hi = np.array(h[15:18]), np.array(h[18:21])
    assert h[3:9] == [-20, -22, -19, 21, 23, 20]
    assert np.array_equal(lo, origin-1) and np.array_equal(hi-lo-1, mapping)
    assert np.array_equal(h[9:12], np.where(origin == h[3:6], lo, origin))
    assert np.array_equal(h[12:15], np.where(hi-1 == h[6:9], hi, hi-1))
    h[2] = h[32] = 3
    h[-2:] = [7., 9.]
    HEADER.pack_into(data, 0, *h)
    p = HEADER.size
    assert struct.unpack_from('=5i', data, p) == (1, 1, 1, 3, points)
    p += 20 + 12*points
    for slot, name in enumerate(NAMES, 1):
        nd = 3 if slot <= 24 else 4
        assert struct.unpack_from('=i', data, p)[0] == 1, name
        p += 4
        bounds = np.frombuffer(data, dtype='=i4', count=2*nd, offset=p).reshape(2, nd)
        p += nd*8
        start = int(name in ('current', 'coupling_h_left'))
        assert np.array_equal(bounds[:, start:start+3], [lo, hi]), name
        shape = bounds[1]-bounds[0]+1
        if nd == 4:
            assert shape[0 if start else 3] == (3 if start else 2)
        array = np.ndarray(tuple(shape), dtype='=f8', buffer=data, offset=p, order='F')
        # Each component, pole, PML cell and halo has a unique binary fraction.
        coords = np.ogrid[tuple(slice(a, b+1) for a, b in zip(*bounds))]
        code = slot
        for index in coords:
            code = code*128 + index.astype(np.int64)+48
        array[:] = np.where(code % 2, -code, code) / 1024.
        zero = tuple(-int(i) for i in lo)
        if all(0 <= i < s for i, s in zip(zero, hi-lo+1)):
            array[(0,)*start + zero + (0,)*(nd-3-start)] = -0.
        p += array.nbytes
    assert data[p:] == b'SALMONPY_EH_SPATIAL_COMPLETE'.ljust(32)
    return data


def listing(root, name, paths):
    path = root/f'{name}-{rank}.txt'
    with path.open('x', encoding='utf-8') as stream:
        stream.write(str(len(paths))+'\n'+''.join(str(p)+'\n' for p in paths))
    return path


def candidate(field, path, *, symbol=SPATIAL, reject=False, discard=False):
    item = NativeRestoreCandidate(field, symbol, path)
    try:
        item.stage()
    except RuntimeFailure as exc:
        assert reject and 'native candidate stage rejected' in str(exc)
        failed = True
    else:
        failed = False
        assert resources(field) == (1, 0, 1)
    assert world.allgather(failed) == [reject]*16
    if reject or discard:
        item.discard()
    else:
        item.publish()
    assert resources(field) == (1, 0, 0) and field._restore_candidate is None


def verify(root, catalog, expected_error=None):
    error = None
    try:
        _verify_shard(root, [(name, catalog[name]) for name in sorted(catalog)[rank::16]], rank)
    except (ValueError, OSError) as exc:
        error = str(exc)
    reason = _checkpoint_failure(world, world, error)
    if expected_error is None:
        assert reason is None, reason
    else:
        assert reason and expected_error in reason, reason
        assert world.allgather(reason) == [reason]*world.size


def exercise(field, root, phase, grid, field_mode):
    template = root/f'{phase}-initial-{rank}'
    save(field, template)
    # SALMON subdivides each axis independently, giving the first blocks
    # the ceiling width and the last block the remaining cells.
    pos = np.unravel_index(rank, grid, order='F')
    shape = np.array([42, 46, 40])
    width = (shape + grid - 1)//grid
    expected = oracle(template, np.array([-20, -22, -19])+width*pos, np.minimum(width, shape-width*pos))
    paths = [root/f'donor-{r}' for r in range(16)]
    manifest = root/'sha256.json'
    if phase == 'save':
        seed = root/f'seed-{rank}'
        with seed.open('xb') as stream:
            stream.write(expected)
        world.Barrier()
        candidate(field, listing(root, 'seed', [root/f'seed-{r}' for r in range(16)]))
        save(field, paths[rank])
        assert paths[rank].read_bytes() == expected
        local = root/f'local-{rank}'
        save(field, local, LOCAL)
        catalog = dict(pair for chunk in world.allgather([(p.name, digest(p)) for p in (local, paths[rank])])
                       for pair in chunk)
        verify(root, catalog)
        if not rank:
            with (root/'fixture-mode').open('x', encoding='utf-8') as marker:
                marker.write(field_mode)
            with manifest.open('x', encoding='utf-8') as stream:
                json.dump(catalog, stream, sort_keys=True)
        return
    proof = digest(manifest)
    catalog = json.loads(manifest.read_bytes())
    assert set(catalog) == {f'{prefix}-{i}' for prefix in ('local', 'donor') for i in range(16)}
    verify(root, catalog)
    original = digest(template)
    good = listing(root, 'good', paths)
    candidate(field, good, discard=True)
    discarded = root/f'discard-{rank}'
    save(field, discarded)
    assert digest(discarded) == original
    damaged = root/'damaged'
    if not rank:
        raw = bytearray(paths[0].read_bytes())
        struct.pack_into('=d', raw, HEADER.size+44+28, float('nan'))
        with damaged.open('xb') as stream:
            stream.write(raw)
    world.Barrier()
    verify(root, {'damaged': catalog['donor-0']}, 'checksum mismatch')
    verify(root, {'absent': catalog['donor-0']}, 'missing checkpoint payload')
    # Independently exercise the native decoder with a single bad reader.
    for name, alternate in [('missing', paths[1:]), ('duplicate', paths+[paths[0]]),
                            ('nonfinite', [damaged]+paths[1:])]:
        candidate(field, listing(root, name, alternate if rank == 0 else paths), reject=True)
        check = root/f'after-{name}-{rank}'
        save(field, check)
        assert digest(check) == original
    candidate(field, good)
    actual = root/f'retiled-{rank}'
    save(field, actual)
    assert actual.read_bytes() == expected, rank
    local = root/f'new-local-{rank}'
    save(field, local, LOCAL)
    # Reset the live payload before exercising the same-layout checkpoint.
    initials = [root/f'retile-initial-{i}' for i in range(16)]
    candidate(field, listing(root, 'reset', initials))
    reset = root/f'reset-state-{rank}'
    save(field, reset)
    assert digest(reset) == original
    candidate(field, local, symbol=LOCAL)
    again = root/f'again-{rank}'
    save(field, again)
    assert again.read_bytes() == expected
    verify(root, catalog)
    # Only rank seven gets a nonexistent parent. Never overwrite the old generation.
    target = root/'absent-parent' if rank == 7 else root
    for symbol in (LOCAL, SPATIAL):
        save(field, target/f'partial-{symbol}-{rank}', symbol, reject=True)
    verify(root, catalog)
    assert digest(manifest) == proof
    after = root/f'after-failure-{rank}'
    save(field, after)
    assert after.read_bytes() == expected
    if not rank:
        print('PASS 35 arrays, discard, missing, duplicate, nonfinite, SHA256, local round trip, failed writes, prior generation', flush=True)


def main():
    if not __debug__ or world.size != 16:
        raise RuntimeError('requires 16 ranks and assertions')
    build, root = map(Path, sys.argv[1:3])
    phase, mode = sys.argv[3:]
    assert phase in ('save', 'retile') and mode in ('checked', 'performance')
    root = root.resolve(strict=True)
    if not rank:
        if phase == 'save':
            assert not any(root.iterdir())
        else:
            assert (root/'sha256.json').is_file()
            assert (root/'fixture-mode').read_text(encoding='utf-8') == mode
            assert not any(root.glob('retile-initial-*'))
    world.Barrier()
    record = json.loads(build.read_bytes())
    assert digest(Path(record['library'])) == record['sha256']
    if not rank:
        print('PASS library', record['sha256'], flush=True)
    config = read_example('mpi_mixed_native')['parameters']['field']
    calc, points, _ = _field_models((42, 46, 40), .003, 8, False, **config)
    assert calc.boundaries.faces == ('pml',)*6
    calc = replace(calc, observation_stride=8)
    context = NS(solver_comm=world, group=NS(role='field'), plan=NS(point_ids=tuple(points)),
                 closed=False, is_leader=not rank, _dependents=0)
    grid = (4, 2, 2) if phase == 'save' else (2, 4, 2)
    field = NativeEHField(context, calc, build, root/phase, points=points, grid=grid, execution_mode=mode)
    try:
        children = resources(field, 'sp_eh_mpi_resources')
        exercise(field, root, phase, grid, mode)
        assert resources(field, 'sp_eh_mpi_resources') == children
        assert resources(field) == (1, 0, 0)
    finally:
        field.close()
    assert resources(field) == resources(field, 'sp_eh_mpi_resources') == (0, 0, 0)
    assert field.closed and field.native.closed and context._dependents == 0
    world.Barrier()
    if not rank:
        print('PASS', mode, phase, grid, 'all ranks released', flush=True)


if __name__ == '__main__':
    main()
