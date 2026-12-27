"""Synthetic 16-rank tensor progress probe. Arguments: library, run number."""
import ctypes as ct
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy.fdtd import MPIFDTDState

kernel = ct.CDLL(sys.argv[1])
order = int(sys.argv[2])
callback = ct.CFUNCTYPE(None)
kernel.configure.argtypes = [callback, ct.c_int]
kernel.setup.argtypes = [ct.c_int]*5
kernel.sweep.argtypes = [ct.c_int]*3 + [ct.c_void_p]*2
kernel.configure.restype = kernel.setup.restype = kernel.sweep.restype = None


class Pipeline(MPIFDTDState):
    """Expose only the first suspension to the normal begin/end callback."""
    stages = None

    def _tensor_faces(self, v, mask, waitall):
        stages = super()._tensor_faces(v, mask, waitall, defer_each=True)
        for _ in stages:
            self.stages = stages
            yield
            # Finish all remaining groups if polling was too late.
            for _ in stages:
                pass
            self.stages = None
            return


def measure(comm, core, models, mask):
    nx, ny, nz = (n+2 for n in core)
    kernel.setup(nx, ny, nz, models, mask)
    data = np.arange(nx*ny*nz*3, dtype='d').reshape(nz, ny, nx, 3)+comm.rank*1.e7
    data.flat[::17] = -0.
    result = np.zeros_like(data)
    tile = object.__new__(MPIFDTDState)
    tile.grid, tile.rank, tile.core = comm.dims, comm.rank, core
    tile._exchange_workspace = None
    tile._coordinate_stop = lambda *args: comm.Abort(1)
    candidate = object.__new__(Pipeline)
    candidate.__dict__.update(tile.__dict__)
    standard = tile
    pending = []
    ids = np.empty(12, dtype=np.intc)
    stats = np.empty(3, dtype=np.intc)
    done = set()
    trace = []

    def post(method):
        def issue(*args, **kwargs):
            req = method(*args, **kwargs)
            trace.append((method.__name__, tuple(sorted(kwargs.items())), args[0].nbytes))
            pending.append(req)
            return req
        return issue

    def finish(requests):
        nonlocal first, total
        start = MPI.Wtime()
        MPI.Request.Waitall(requests)
        elapsed = MPI.Wtime()-start
        if first is None:
            first = elapsed
        total += elapsed
        pending.clear()

    @callback
    def poll():
        nonlocal calls, hits, cost, visits, advances
        try:
            visits += 1
            if direct:
                for j, req in enumerate(pending):
                    if j not in done:
                        calls += 1
                        if req.Get_status():
                            done.add(j)
                            hits += 1
                return
            start = MPI.Wtime()
            if chaining:
                if pending and MPI.Request.Testall(pending) and pipeline:
                    next(tile.stages, None)
                    if pending:
                        advances += 1
            else:
                for req in pending:
                    if req:
                        calls += 1
                        if interval > 0 and req.Test():
                            hits += 1
            cost += MPI.Wtime()-start
        except BaseException:
            comm.Abort(2)

    tile._comm = SimpleNamespace(Shift=comm.Shift, Irecv=post(comm.Irecv), Isend=post(comm.Isend))
    tile._MPI = SimpleNamespace(Request=SimpleNamespace(Waitall=finish))
    candidate._comm, candidate._MPI = tile._comm, tile._MPI
    # Negative intervals measure callback, clock and request traversal without MPI_Test.
    modes = (0, -8, 8, -4, 4, -1, 1)
    # With --chain, negative modes only Testall, positive modes also advance.
    samples = {m: [] for m in modes}
    reference = None
    for trial in range(22):
        for slot in range(len(modes)):
            mode = modes[(slot if trial == 0 else slot+trial+order) % len(modes)]
            pipeline = chaining and mode > 0
            tile = candidate if pipeline else standard
            interval = abs(mode) if chaining else mode
            advances = 0
            trace.clear()
            kernel.configure(poll, abs(interval))
            if direct:
                kernel.select_native(mode)
                done.clear()
            v = data.copy()
            tile.communication = dict(halo_calls=0, halo_bytes_sent=0)
            first = None
            calls = hits = visits = 0
            cost = total = 0.
            comm.Barrier()
            start = MPI.Wtime()
            if tile._exchange(nx, ny, nz, 3, 16+mask, v.ctypes.data):
                comm.Abort(3)
            posted = len(pending)
            if direct and mode > 0:
                # Borrow Fortran handles only until the matching Waitall.
                for j, req in enumerate(pending):
                    ids[j] = req.py2f()
                kernel.attach_requests(ids.ctypes.data, posted)
            # Keep the Fortran intent(in) array immutable during ghost writes.
            kernel.sweep(nx, ny, nz, (data if chaining else v).ctypes.data, result.ctypes.data)
            if tile._exchange(nx, ny, nz, 3, 15, v.ctypes.data):
                comm.Abort(4)
            elapsed = MPI.Wtime()-start
            if direct:
                kernel.counts(stats.ctypes.data)
                if mode > 0:
                    assert visits == 0
                    visits, calls, hits = map(int, stats)
                else:
                    assert not stats.any()
                assert hits <= posted and calls <= visits*posted
            assert posted and not pending and first is not None
            assert visits == (models*((nz-3)//abs(interval)) if interval and min(core)>1 else 0)
            check = (result.tobytes(), v.tobytes(), tile.communication['halo_bytes_sent'], tuple(trace))
            if reference is None:
                reference = check
            assert check == reference
            metrics = np.array([elapsed, first, total, cost, visits, calls, hits, posted])
            if direct:
                metrics[3] = elapsed-total
            if chaining:
                assert candidate.stages is None
                metrics = np.array([elapsed, first, total, cost, visits, advances, int(advances>0), 1])
            comm.Reduce(metrics, peak := np.empty_like(metrics), op=MPI.MAX)
            comm.Reduce(metrics, sums := np.empty_like(metrics), op=MPI.SUM)
            if comm.rank == 0 and trial:
                samples[mode].append([*(peak[:4]*1e6), *(sums[4:7]/comm.size), sums[6]/sums[7]])
    if comm.rank == 0:
        for mode, rows in samples.items():
            print(*core, models, mask, mode, *np.median(rows, axis=0), flush=True)


# --direct: positive intervals poll from Fortran, negative from Python.
# Columns after mode: elapsed, first wait, total wait, non-wait (us),
# mean visits, probes, completed requests, fraction complete before Waitall.
direct = "--direct" in sys.argv
chaining = "--chain" in sys.argv
if direct:
    if chaining:
        raise ValueError("direct probes cannot advance the Python generator")
    kernel.select_native.argtypes = [ct.c_int]
    kernel.select_native.restype = None
    kernel.attach_requests.argtypes = [ct.c_void_p, ct.c_int]
    kernel.counts.argtypes = [ct.c_void_p]
    kernel.attach_requests.restype = kernel.counts.restype = None
if MPI.COMM_WORLD.size != 16:
    raise ValueError('requires 16 ranks')
comm = MPI.COMM_WORLD.Create_cart((4, 2, 2), periods=True)
cases = [(shape, m, mask) for shape in [(8, 8, 9), (16, 16, 17), (24, 24, 25), (32, 32, 33)]
         for m in (1, 4) for mask in (1, 7)]
if chaining or direct:
    cases += [((12, 12, 13), 2, mask) for mask in (2, 3, 4, 5, 6)]
    cases += [((1, 2, 3), 1, 7)]
if order == 2:
    cases.reverse()
elif order == 3:
    cases = cases[8:] + cases[:8]
for case in cases:
    measure(comm, *case)
comm.Free()
