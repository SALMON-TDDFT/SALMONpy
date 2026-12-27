"""macOS synthetic coordinate tile controls. Each invocation needs a fresh directory.

PYTHONPATH=.:tools mpirun -np 16 python -B -m mpi4py tools/check_coordinate_growth_mpi.py NEW_DIR AUDITED_LD_LIBRARY CASE
Cases: full, fixed, history, archive, collect, prebuilt, stream, growing_bytes, reuse_bytes. No physical time stepping.
"""
import gc
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import numpy as np
import psutil

import check_gamma_coordinate_field_mpi as fixture
from check_coordinate_save_memory_mpi import (
    WORLD, ParallelContext, ParallelPlan, SolverGroup, POINTS, NativeFixture, MemoryProbe,
)
from salmonpy import _material_handles, fdtd

STAGES = ('before', 'export', 'rebuilt', 'rows', 'loaded', 'closed', 'returned', 'settled')
COUNT = 100
STRIDE = 192


def exercise(native, root, case, probe):
    field = native.field
    folder = native.root / f'initial-{WORLD.rank}'
    read = fdtd._read_coordinate_histories
    load = fdtd.FDTDState._load_checkpoint
    close = fdtd.FDTDState.close
    snapshot = native.snapshot
    data = np.full((COUNT, len(STAGES), len(probe.columns)), -1, dtype=np.int64)
    sizes = np.zeros((COUNT, 3), dtype=np.int64)
    handles = []
    retained = None
    if case == 'prebuilt':
        # Retain exactly the same rows, allocated before the short-lived arrays.
        prepared = [[WORLD.rank+t/8, -WORLD.rank-t/8] for t in range(COUNT*STRIDE)]

        class WorkRows(list):
            def extend(self, values):
                batch = prepared[len(self):len(self)+len(values)]
                assert batch == values
                super().extend(batch)

        assert not field.work_history
        field.work_history = WorkRows()

    def stats(index):
        if not WORLD.rank and hasattr(sys, '_debugmallocstats'):
            print('allocator sample', index, file=sys.stderr, flush=True)
            sys._debugmallocstats()

    stats(0)

    # Match the observed four float64 history widths without allocating rows.
    width = sum(h[0].nbytes for h in field._local_state._histories)
    reusable = bytearray((COUNT*STRIDE+1)*width) if case == 'reuse_bytes' else None

    def touch(size):
        block = bytearray(size) if reusable is None else reusable
        block[:size:4096] = b'x' * ((size+4095)//4096)
        mark('rebuilt')

    def mark(stage):
        probe.sample(data[i, STAGES.index(stage)])

    def export(name):
        result = snapshot(name)
        mark('export')
        return result

    def rows(*args, **kwargs):
        result = read(*args, **kwargs)
        mark('rows')
        return result

    def reload(*args, **kwargs):
        mark('rebuilt')
        result = load(*args, **kwargs)
        assert result._handle
        mark('loaded')
        return result

    def release(state):
        if state._handle:
            close(state)
            assert not state._handle
            mark('closed')

    def archive(stop):
        # Same repeated observation as the fixture. No native session replacement.
        with np.load(folder/'observations.npz', allow_pickle=False) as arrays:
            expanded = {k: np.repeat(arrays[k][-1:], stop + 1, axis=0) for k in arrays.files}
        np.savez(work/'observations.npz', **expanded)
        mark('rebuilt')
        if case == 'history':
            return rows(work, stop, energy_applicable=field._local_state.energy_balance_applicable)

    # Keep the original full-file allocation as the reference for the controls.
    record = fixture.observation_record if case == 'stream' else fixture.record
    with patch.object(fixture, 'observation_record', record), patch.object(native, 'snapshot', export), patch.object(
            fdtd, '_read_coordinate_histories', rows), patch.object(
            fdtd.FDTDState, '_load_checkpoint', staticmethod(reload)), patch.object(
            fdtd.FDTDState, 'close', release):
        for i in range(COUNT):
            stop = (i + 1)*STRIDE
            mark('before')
            with tempfile.TemporaryDirectory(dir=root) as directory:
                work = Path(directory)
                if case in ('full', 'collect', 'prebuilt', 'stream'):
                    native.root = work
                    handles.append(weakref.ref(field._local_state))
                    native.extend(stop)
                    assert field._local_state.step_number == stop
                elif case in ('growing_bytes', 'reuse_bytes'):
                    touch((stop+1)*width)
                elif case == 'fixed':
                    candidate = reload(folder, allow_mpi=True)
                    try:
                        field._fdtd._attach(local=candidate)
                    finally:
                        candidate.close()
                    handles.append(weakref.ref(candidate))
                    del candidate
                else:
                    retained = archive(stop)
            mark('returned')
            if case == 'collect':
                gc.collect()
            mark('settled')
            histories = retained if retained is not None else field._local_state._histories
            sizes[i] = (sum(len(h) for h in histories),
                        sum(len(h)*h[0].nbytes for h in histories),
                        sum(ref() is not None for ref in handles))
            if case in ('full', 'collect', 'history', 'prebuilt', 'stream'):
                assert all(len(h) == stop + 1 for h in histories)
            del histories
            if not WORLD.rank and (i+1) % 25 == 0:
                stats(i+1)
                print(case, i+1, data[i, -1, :3].tolist(), flush=True)
    if case in ('full', 'collect', 'prebuilt', 'stream'):
        assert len(field.work_history) == COUNT*STRIDE
    del retained
    native.close()
    probe.sample(probe.data[0, 1])
    with (root/f'phases-{WORLD.rank}.json').open('x', encoding='utf-8') as out:
        json.dump(dict(case=case, stages=STAGES, columns=probe.columns, samples=data.tolist(),
                       size_columns=['rows', 'payload_bytes', 'surviving_old_states'], sizes=sizes.tolist()), out)


def run(root, case):
    if not WORLD.rank:
        root.mkdir(parents=True, exist_ok=False)
    WORLD.Barrier()
    ctx = ParallelContext.create(WORLD, ParallelPlan((
        SolverGroup('field', tuple(range(4)), role='field'),
        SolverGroup('first', tuple(range(4, 8)), POINTS[:3]),
        SolverGroup('second', tuple(range(8, 16)), POINTS[3:]))))
    if ctx.group.role == 'field':
        options = SimpleNamespace(root=root, phase='control', resize=True, schedule='steps',
                                  field_steps=3, mode='performance')
        native = NativeFixture(options, ctx, True, window_ends=(0, 64, 128, 6464))
        native.field._pack_ports()
        probe = MemoryProbe(psutil.Process(), 1, False)
        probe.sample(probe.data[0, 0])
        exercise(native, root, case, probe)
        del native
        probe.sample(probe.data[0, 2])
        probe.finish(root, WORLD.rank)
        if not WORLD.rank and hasattr(sys, '_debugmallocstats'):
            print('allocator sample released', file=sys.stderr, flush=True)
            sys._debugmallocstats()
    ctx.close()
    WORLD.Barrier()
    if not WORLD.rank:
        print('PASS', case, flush=True)


if __name__ == '__main__':
    directory, library, case = sys.argv[1:]
    assert case in ('full', 'collect', 'fixed', 'history', 'archive', 'prebuilt', 'stream', 'growing_bytes', 'reuse_bytes')
    if not __debug__ or WORLD.size != 16:
        raise RuntimeError('requires 16 ranks and assertions')
    with patch.object(_material_handles, '_library_path', return_value=Path(library)):
        run(Path(directory).resolve(), case)
