"""Fortran-only control for the macOS coordinate performance memory probe.

PYTHONPATH=.:tools mpirun -np 16 python -B -m mpi4py tools/check_coordinate_save_memory_mpi.py NEW_DIR AUDITED_LD_LIBRARY
"""
from hashlib import sha256
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import psutil

from check_window_endurance_mpi import (WORLD, ParallelContext, ParallelPlan, SolverGroup,
                                        POINTS, INTERVAL, STEPS)
from check_gamma_coordinate_field_mpi import NativeFixture
from check_window_memory import MemoryProbe
from salmonpy import _material_handles


def run(root):
    if not WORLD.rank:
        root.mkdir(parents=True, exist_ok=False)
    WORLD.Barrier()
    ctx = ParallelContext.create(WORLD, ParallelPlan((
        SolverGroup('field', tuple(range(4)), role='field'),
        SolverGroup('first', tuple(range(4, 8)), POINTS[:3]),
        SolverGroup('second', tuple(range(8, 16)), POINTS[3:]))))
    native = None
    if ctx.group.role == 'field':
        options = NS(root=root, phase='control-save', resize=True, schedule='steps',
                     field_steps=3, mode='performance')
        native = NativeFixture(options, ctx, True, window_ends=(0, INTERVAL, 2*INTERVAL, STEPS))
        native.field._pack_ports()
        native.extend(3*STEPS)
        local = native.field._local_state
        save, _ = local._checkpoint_functions()
        path = root/f'control-{WORLD.rank}.bin'
        target = os.fsencode(path)
        buffer = memoryview(bytearray(65536))
    proc = psutil.Process()
    probe = MemoryProbe(proc, 100, False)
    fds = proc.num_fds()
    for i in range(100):
        WORLD.Barrier()
        probe.sample(probe.data[i, 0])
        if native:
            local._check(save(local._handle, target))
        probe.sample(probe.data[i, 1])
        if native:
            h = sha256()
            with path.open('rb') as stream:
                while size := stream.readinto(buffer):
                    h.update(buffer[:size])
            assert h.hexdigest() == native.accepted['sha256']
            path.unlink()
        WORLD.Barrier()
        probe.sample(probe.data[i, 2])
        assert proc.num_fds() == fds
    probe.finish(root, WORLD.rank)
    if native:
        native.close()
    ctx.close()
    WORLD.Barrier()
    if not WORLD.rank:
        print('PASS 100 coordinate native saves', flush=True)


if __name__ == '__main__':
    if not __debug__ or WORLD.size != 16:
        raise RuntimeError('requires 16 ranks and enabled assertions')
    with patch.object(_material_handles, '_library_path', return_value=Path(sys.argv[2])):
        run(Path(sys.argv[1]).resolve())
