"""Synthetic coordinate plane endurance on one shared filesystem, no solver steps.

PYTHONPATH=.:tools mpirun -np 16 python -B -m mpi4py tools/check_coordinate_plane_endurance_mpi.py SHARED_TMP AUDITED_LD_LIBRARY NEW_JSON [--reverse] [--split]
"""
import ctypes as ct
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import psutil

from check_coordinate_planes_mpi import (world, calculation, planes, CoordinateEHField,
                                         CurrentSource, read_coordinate_planes, synthetic)
from salmonpy import _material_handles, _coordinate_planes as cp
from salmonpy._coordinate_planes import _END

STEPS = 65536
BLOCK = 2048
GRID = (4, 2, 2)


def validate(path, mesh, dt, stride):
    # Independent reference: component pairs gain exactly 2*t at every pixel.
    raw = synthetic(1, (0, 0, 0), mesh.counts)
    base = raw[::2]+raw[1::2]
    slices = [np.take(base, k, axis=3-a) for a, k in planes]
    stream = read_coordinate_planes(path)
    for t in range(stride, STEPS+1, stride):
        for (a, k), ref in zip(planes, slices, strict=True):
            step, te, th, axis, index, e, h, _ = next(stream)
            assert (step, te, th, axis, index) == (t, t*dt, (t+.5)*dt, a, k)
            assert e.tobytes()+h.tobytes() == (ref+2*t).tobytes(), (step, a, k)
    assert next(stream, None) is None


def split_tile(stream, pos, step, offset, values):
    """Pre-batching baseline, including its two seeks."""
    cp._write(stream, pos, cp._digest(step, offset, values))
    cp._write(stream, pos+cp._HASH, values)


def measure(root, stride, split):
    folder = root/str(stride)
    calc = calculation()
    calc = replace(calc, material_ids=None, steps=STEPS,
                   source=CurrentSource(calc.source.profile, np.zeros(STEPS)))
    ctx = NS(solver_comm=world, group=NS(role='field'), plan=NS(point_ids=(0,)))
    f = CoordinateEHField(ctx, calc, folder, points={0: (12, 4, 4)}, grid=GRID,
                          execution_mode='performance', analysis_interval_steps=None,
                          plane_indices=planes, plane_interval_steps=stride)
    local, tile, writer = f._local_state, f._fdtd, f._plane_writer
    path = folder/'planes.bin'
    base = synthetic(1, tile.offset, tile.core)
    core = local._fields[:, 1:-1, 1:-1, 1:-1]
    local._fields.fill(np.nan)
    current = np.zeros((1, 3))

    def stub(handle, n, indices, j, advance, sample, electric, volumes, work, *args):
        ct.memset(electric, 0, 24*n)
        ct.memset(volumes, 0, 8*n)
        ct.memset(work, 0, 16)
        np.add(base, f.step_index+1, out=core)
        return 0

    f._fn = stub
    f._mix = lambda a, *args: a
    proc = psutil.Process()
    samples = np.zeros((1+STEPS//BLOCK, 5))
    parts = len(writer.parts) if writer else 0
    identity = None
    calls = 0
    write, writev = cp._write, cp._writev

    def counted_write(*args):
        nonlocal calls
        calls += 1
        return write(*args)

    def counted_writev(*args):
        nonlocal calls
        calls += 1
        return writev(*args)

    # Count only temporal tile writes. Static maps and footer are outside this scope.
    vector = patch.object(cp, '_writev', counted_writev if writev else None)
    scalar = patch.object(cp, '_write', counted_write)
    vector.start()
    scalar.start()
    for i, row in enumerate(samples):
        world.Barrier()
        start = perf_counter()
        if i:
            for _ in range(BLOCK):
                f._port(current, advance=True, collect=False)
        elapsed = perf_counter()-start
        world.Barrier()
        row[:] = f.step_index, elapsed, proc.memory_info().rss, proc.num_fds(), 0
        if writer:
            assert not writer.error and writer.count == f.step_index//stride
        if not world.rank:
            assert len(list(folder.glob('planes*'))) == int(bool(writer))
            if writer:
                info = path.stat()
                if not i:
                    identity = (info.st_dev, info.st_ino)
                assert identity == (info.st_dev, info.st_ino)
                row[4] = info.st_size
                assert info.st_size == writer.base+writer.width*writer.count
            if i and i % 8 == 0:
                print('progress', stride, f.step_index, int(row[4]), flush=True)
    scalar.stop()
    vector.stop()
    assert not f.work_history and f._scratch is None
    world.Barrier()
    start = perf_counter()
    f.close()
    close = perf_counter()-start
    assert not local._handle and tile._comm is None
    assert not writer or writer.stream is None or writer.stream.closed
    assert calls == parts*(STEPS//stride if stride else 0)*(2 if split else 1)
    results = world.gather((samples, parts, close, calls))
    if world.rank:
        return
    data = np.stack([r[0] for r in results])
    times = data[:, 1:, 1].max(axis=0)
    rss = data[:, :, 2].astype(int)
    counts = [r[1] for r in results]
    frames = STEPS//stride if stride else 0
    size = 0
    if writer:
        info = path.stat()
        assert identity == (info.st_dev, info.st_ino)
        size = info.st_size
        assert size == writer.base+frames*writer.width+_END.size
        validate(path, calc.geometry.grid, calc.dt, stride)
    report = dict(interval=stride, frames=frames, bytes=size, inodes=int(bool(writer)),
                  frame_bytes=writer.width if writer else 0, tiles=counts,
                  frame_write_calls=sum(r[3] for r in results),
                  seconds=float(times.sum()), close_seconds=max(r[2] for r in results),
                  peak_rss=int(rss.max()), max_growth=int((rss[:, -1]-rss[:, 0]).max()),
                  max_second_half_span=int(np.ptp(rss[:, len(samples)//2:], axis=1).max()),
                  max_fd_span=int(np.ptp(data[:, :, 3], axis=1).max()))
    print('PASS', json.dumps(report), flush=True)
    report['samples'] = data.tolist()
    return report


if __name__ == '__main__':
    if not __debug__ or world.size != 16:
        raise RuntimeError('requires 16 ranks and assertions')
    if set(sys.argv[4:]) - {'--split', '--reverse'}:
        raise ValueError('expected SHARED_TMP AUDITED_LD_LIBRARY NEW_JSON [--reverse] [--split]')
    split = '--split' in sys.argv[4:]
    order = (1, 16, None) if '--reverse' in sys.argv[4:] else (None, 16, 1)
    tmp, library, target = map(Path, sys.argv[1:4])
    if not world.rank:
        assert not target.exists() and shutil.disk_usage(tmp).free > 5*1024**3
        scratch = TemporaryDirectory(dir=tmp)
    root = Path(world.bcast(scratch.name if not world.rank else None))
    with patch.object(_material_handles, '_library_path', return_value=library):
        with patch.object(cp, '_write_tile', split_tile if split else cp._write_tile):
            reports = [measure(root, stride, split) for stride in order]
    world.Barrier()
    if not world.rank:
        with target.open('x', encoding='utf-8') as out:
            json.dump(dict(split=split, steps=STEPS, block=BLOCK, grid=GRID, planes=planes,
                           columns=['step', 'seconds', 'rss', 'fds', 'root_file_bytes'],
                           reports=reports), out)
        scratch.cleanup()
