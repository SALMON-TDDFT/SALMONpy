"""Synthetic coordinate history only. No physical updates.

PYTHONPATH=.:tools mpirun -np 16 python -B -m mpi4py tools/check_coordinate_analysis_mpi.py NEW_ROOT AUDITED_LD_LIBRARY [noise|off|INTERVAL]
"""
from hashlib import sha256
import json
import os
from time import perf_counter
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import psutil

from check_coordinate_save_memory_mpi import WORLD, ParallelContext, ParallelPlan, SolverGroup, POINTS, NativeFixture
from salmonpy import _material_handles

STEPS = 262144


def batch(start, end, rank):
    rows = np.arange(start, end)[:, None] + np.arange(35)/64 + rank
    if sys.argv[3:] == ['noise']:
        # Independent finite bit patterns. Keep work dyadic for exact MPI reduction.
        rng = np.random.PCG64(rank)
        rng.advance(start*33)
        words = rng.random_raw((end-start, 33))
        words[(words & 0x7ff0000000000000) == 0x7ff0000000000000] = 0
        rows[:, :33] = words.view(np.float64)
    rows[:, 4] = -0.
    rows[:, -1] *= -1
    return rows


def measure(root, ctx, mode):
    option = sys.argv[3:]
    stride = None if option == ['off'] else 1 if not option or option == ['noise'] else int(option[0])
    args = NS(analysis_interval_steps=stride, root=root, phase=mode, resize=True, schedule='steps', field_steps=3, mode=mode)
    native = NativeFixture(args, ctx, True, window_ends=(0, 64, 128, (STEPS+2)//3))
    field = native.field
    local = field._local_state
    proc = psutil.Process()
    samples = []
    digest = sha256()
    # Only exercise the recorder. No calls to the field update or clock changes.
    try:
        start_time = perf_counter()
        elapsed = 0.
        for start in range(1, STEPS+1, 1024):
            for step, row in enumerate(batch(start, start+1024, WORLD.rank), start):
                for target, part in zip(local._buffers, (row[:10], row[10:21], row[21:26], row[26:33])):
                    target[:] = part
                boundary = step % 2048 == 0
                if boundary:
                    t = perf_counter()
                field._prepare_analysis(local)
                if boundary:
                    elapsed += perf_counter()-t
                local.step_number = step
                field._record_analysis(local, row[33:])
            if (start-1) % 8192 == 0 or start+1023 == STEPS:
                samples.append((start+1023, proc.memory_info().rss, proc.num_fds()))
        seconds = perf_counter()-start_time
        if stride != 1:
            assert all(len(h) == 1 for h in local._histories)
            assert np.concatenate([h[0] for h in local._checkpoint_rows(True)]).tobytes() == row[:33].tobytes()
            assert local._observation_start == STEPS
            if stride is None:
                assert field._scratch is None and not hasattr(local, '_analysis_log')
                assert not hasattr(local, '_analysis_rows') and not field.analysis_steps
                assert not field.work_history
                work, energy = field.gather_work(), field.gather_energy_balance()
                if not WORLD.rank:
                    assert work.shape == (0, 2) and energy.shape == (0, 7)
                digest.update(row[:33])
                stats = dict(size=0, allocated=0, seconds=seconds, payload_writes=0)
            else:
                assert field.analysis_steps == range(stride, STEPS+1, stride)
                for i in range(0, len(field.analysis_steps), 137):
                    steps = field.analysis_steps[i:i+137]
                    columns = [h[i+1:i+1+len(steps)] for h in local._analysis_rows]
                    actual = np.column_stack(columns + [field.work_history[i:i+len(steps)]])
                    expected = batch(steps[0], steps[-1]+1, WORLD.rank)[::stride]
                    assert actual.tobytes() == expected.tobytes()
                    digest.update(actual)
                ctx.solver_comm.Barrier()
                log = getattr(local, '_analysis_log', None)
                if log is None:
                    assert field._scratch is None
                    stats = dict(size=0, allocated=0, seconds=seconds, payload_writes=0)
                else:
                    stat = os.fstat(log.file.fileno())
                    stats = dict(size=stat.st_size, allocated=stat.st_blocks*512, seconds=seconds,
                                 payload_writes=log.flushed//log.capacity)
            return dict(io=stats, samples=samples, digest=digest.hexdigest(), count=len(field.work_history),
                        rss_span=int(np.ptp([s[1] for s in samples[4:]])))
        log = local._analysis_log
        ctx.solver_comm.Barrier()
        stat = os.fstat(log.file.fileno())
        stats = dict(inode=[stat.st_dev, stat.st_ino], allocated=stat.st_blocks*512,
                     size=stat.st_size, seconds=seconds, spill_seconds=elapsed)
        assert log.shared and stat.st_nlink == 0
        assert stat.st_size <= (log.tail.nbytes + log.index.size)*log.limit*ctx.solver_comm.size
        assert len({tuple(v) for v in ctx.solver_comm.allgather(stats['inode'])}) == 1
        stats['payload_writes'] = stats['index_writes'] = log.flushed//log.capacity
        stats['read_bytes'] = stats['read_calls'] = 0
        read = log.file.read
        def counted(n):
            data = read(n)
            stats['read_bytes'] += len(data)
            stats['read_calls'] += 1
            return data
        log.file.read = counted
        read_start = perf_counter()
        assert log.count == STEPS+1 and len(field.work_history) == STEPS
        assert log.flushed == STEPS
        assert len(set(s[2] for s in samples[2:])) == 1
        for start in range(1, STEPS+1, 1531):
            stop = min(start+1531, STEPS+1)
            columns = [h[start:stop] for h in local._histories]
            actual = np.column_stack(columns + [field.work_history[start-1:stop-1]])
            assert actual.tobytes() == batch(start, stop, WORLD.rank).tobytes()
            digest.update(actual)
        stats["verify_seconds"] = perf_counter()-read_start
        stats['scan_bytes'] = stats['read_bytes']
        assert stats['read_calls'] == 2*log.limit
        # Verify the actual NPY member sequence using bounded reads.
        from salmonpy.fdtd import _write_coordinate_histories, _COORDINATE_HISTORIES
        import tempfile
        import zipfile
        with tempfile.TemporaryFile() as target:
            _write_coordinate_histories(target, local._histories, True)
            with zipfile.ZipFile(target) as archive:
                col = 0
                for name, width in _COORDINATE_HISTORIES.items():
                    with archive.open(name+'.npy') as member:
                        assert np.lib.format.read_magic(member) == (1, 0)
                        shape, order, dtype = np.lib.format.read_array_header_1_0(member)
                        assert shape == (STEPS+1, width) and not order and dtype == np.float64
                        assert member.read(width*8) == local._histories[list(_COORDINATE_HISTORIES).index(name)][0].tobytes()
                        for i in range(1, STEPS+1, 1024):
                            expected = batch(i, i+1024, WORLD.rank)[:, col:col+width]
                            assert member.read(expected.nbytes) == expected.tobytes()
                        assert not member.read()
                    col += width
        work = field.gather_work()
        if not WORLD.rank:
            for i in range(0, STEPS, 1024):
                expected = sum(batch(i+1, i+1025, r)[:, 33:] for r in range(4))
                assert expected.tobytes() == work[i:i+1024].tobytes()
            digest.update(work)
        del log.file.read
        return dict(io=stats, samples=samples, digest=digest.hexdigest(), tail=log.tail.nbytes,
                    rss_span=int(np.ptp([s[1] for s in samples[4:]])))
    finally:
        native.close()
        assert not hasattr(local, '_analysis_log') or local._analysis_log.file.closed


def run(root):
    if not WORLD.rank:
        root.mkdir(parents=True, exist_ok=False)
    WORLD.Barrier()
    ctx = ParallelContext.create(WORLD, ParallelPlan((
        SolverGroup('field', tuple(range(4)), role='field'),
        SolverGroup('first', tuple(range(4, 8)), POINTS[:3]),
        SolverGroup('second', tuple(range(8, 16)), POINTS[3:]))))
    results = {}
    for mode in ('performance', 'checked'):
        if sys.argv[3:] == ['off']:
            with patch('salmonpy.coordinate_coupling._node_scratch', side_effect=AssertionError('node scratch')), \
                    patch('salmonpy.coordinate_coupling._AnalysisLog.__init__', side_effect=AssertionError('history log')):
                result = measure(root, ctx, mode) if ctx.group.role == 'field' else None
        else:
            result = measure(root, ctx, mode) if ctx.group.role == 'field' else None
        ranks = WORLD.gather(result, root=0)
        if not WORLD.rank:
            results[mode] = ranks[:4]
            print(mode, [r['rss_span'] for r in ranks[:4]], flush=True)
    ctx.close()
    if not WORLD.rank:
        assert [r['digest'] for r in results['performance']] == [r['digest'] for r in results['checked']]
        with (root/'analysis.json').open('x', encoding='utf-8') as out:
            json.dump(dict(steps=STEPS, columns=['step', 'rss', 'fds'], modes=results), out)
        print('PASS', STEPS, flush=True)


if __name__ == '__main__':
    assert 3 <= len(sys.argv) <= 4
    if not __debug__ or WORLD.size != 16:
        raise RuntimeError('requires 16 ranks and assertions')
    with patch.object(_material_handles, '_library_path', return_value=Path(sys.argv[2])):
        run(Path(sys.argv[1]).resolve())
