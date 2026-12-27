"""16-rank observation benchmark and failure injection. Use a fresh local root."""
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace as NS

import numpy as np
from mpi4py import MPI

from salmonpy.aj_observations import CoupledObservations, _FILES, _RECEIPT

world = MPI.COMM_WORLD
points = tuple(range(256))


class Serial(CoupledObservations):
    """Reference with a collective agreement between the two writes."""

    def _flush(self, n):
        for index, (name, root) in enumerate(zip(_FILES, self.writers)):
            parts = self.comm.gather(self._packet(index, n), root=root)
            error = None
            if world.rank == root:
                try:
                    self._write_batch(name, index, parts, n)
                except Exception as exc:
                    error = repr(exc)
            self._agree(error, root)


def case(root, cls, fault=None):
    material = world.rank >= 4
    ids = points[world.rank-4::12] if material else points[world.rank::4]
    context = NS(plan=NS(point_ids=points), is_leader=True,
                 group=NS(role='material' if material else 'field', point_ids=ids))
    current = np.array([[p+.25, -0., -p/3] for p in ids])
    response = NS(context=context, step_index=256, failed=False, _A=current.copy(),
                  _adapters={p: NS(A=row) for p, row in zip(ids, current)}, _aj_current=current)
    driver = NS(response=response, current_rows=ids, J=current, step_index=256)
    def raw(r, p, j):
        if fault == 'raw' and p == 7:
            return '123'
        return j

    n = 2 if fault else 128
    obs = cls(driver, world, root, 256+n, interval=n, raw_current=raw)
    assert obs.writers[0] != obs.writers[1]
    original = obs._write_batch
    span = None

    def measured(name, index, parts, count):
        nonlocal span
        if fault == index:
            raise OSError('injected writer fault')
        start = perf_counter()
        original(name, index, parts, count)
        span = (start, perf_counter())

    obs._write_batch = measured
    for step in range(257, 256+n+1):
        driver.step_index = response.step_index = step
        current[:, 0] += .125
        if step == 256+n:
            world.Barrier()
            start = perf_counter()
        try:
            obs.record()
        except RuntimeError as exc:
            assert fault is not None and obs.closed
            assert ('Cartesian current' if fault == 'raw' else 'writer fault') in str(exc)
            assert not (obs.folder/_RECEIPT).exists()
            return
    assert fault is None
    elapsed = world.allreduce(perf_counter()-start, op=MPI.MAX)
    intervals = [item for item in world.allgather(span) if item]
    overlap = max(0., min(b for a,b in intervals)-max(a for a,b in intervals))
    folder = obs.finish()
    if world.rank == 0:
        assert len(list(folder.iterdir())) == 3
    return folder, elapsed, overlap


if __name__ == '__main__':
    assert world.size == 16 and __debug__
    root = Path(sys.argv[1])
    if '--fail' in sys.argv:
        for _ in range(2):
            case(root, CoupledObservations)
        world.Barrier()
        sys.exit(7)
    for fault in ('raw', 0, 1):
        case(root, CoupledObservations, fault)
    if world.rank == 0:
        print('raw and both writer faults rejected on all ranks', flush=True)
    ref = None
    times = {Serial: [], CoupledObservations: []}
    for trial in range(6):
        for cls in list(times)[::(-1 if trial % 2 else 1)]:
            folder, elapsed, overlap = case(root, cls)
            if trial:
                times[cls].append(elapsed)
            if world.rank == 0:
                if ref is None:
                    ref = folder
                for name in (*_FILES, _RECEIPT):
                    assert (folder/name).read_bytes() == (ref/name).read_bytes()
                print(trial, cls.__name__, 'flush / overlap ms', round(1000*elapsed,2),
                      round(1000*overlap,2), flush=True)
    if world.rank == 0:
        print('median ms', {c.__name__: median(v)*1000 for c,v in times.items()})
