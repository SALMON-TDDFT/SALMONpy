"""16-rank synthetic tensor halo comparison. Arguments: dylib and run order."""
import ctypes as ct
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace

from mpi4py import MPI
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy.fdtd import MPIFDTDState

lib = ct.CDLL(sys.argv[1])
order = int(sys.argv[2])
I, P = ct.c_int, ct.c_void_p
for name, args in [('setup', [I]*5), ('plan', [I, P, I, P]),
                   ('sweep', [I]*3+[P]*2), ('exchange_sweep', [I]*3+[P]*3)]:
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, None


def compare(comm, shape, models, mask, uneven):
    grid = np.array(comm.dims, dtype=np.intc)
    core = tuple(x + int(uneven and c == 0) for x, c in zip(shape, comm.coords))
    dims = np.array(core, dtype=np.intc)+2
    nx, ny, nz = map(int, dims)
    lib.setup(nx, ny, nz, models, mask)
    lib.plan(comm.py2f(), dims.ctypes.data, mask, grid.ctypes.data)
    tile = object.__new__(MPIFDTDState)
    tile.grid, tile.rank, tile.core = comm.dims, comm.rank, core
    tile._MPI, tile._exchange_workspace = MPI, None
    tile._coordinate_stop = lambda *args: comm.Abort(1)
    data = np.arange(nx*ny*nz*3, dtype='d').reshape(nz, ny, nx, 3)+comm.rank*1.e7
    data.flat[::17] = -0.
    trace = np.zeros((12, 4), dtype=np.intc)
    events = []

    def record(op, fn):
        def post(a, **kw):
            events.append((op, kw['source' if op == 1 else 'dest'], kw['tag'], a.size))
            return fn(a, **kw)
        return post

    tile._comm = SimpleNamespace(Shift=comm.Shift, Irecv=record(1, comm.Irecv), Isend=record(2, comm.Isend))
    times = [[], []]
    for trial in range(25):
        data[1, 1, 1, 0] = comm.rank + trial + .25
        answers = {}
        for mode in ((0, 1) if (trial+order)%2 else (1, 0)):
            v = data.copy()
            out = np.zeros_like(v)
            addr, dest = v.ctypes.data, out.ctypes.data
            tile.communication = dict(halo_calls=0, halo_bytes_sent=0)
            comm.Barrier()
            start = MPI.Wtime()
            if mode:
                lib.exchange_sweep(nx, ny, nz, addr, dest, trace.ctypes.data)
            else:
                if tile._exchange(nx, ny, nz, 3, 16+mask, addr):
                    comm.Abort(3)
                lib.sweep(nx, ny, nz, addr, dest)
                if tile._exchange(nx, ny, nz, 3, 15, addr):
                    comm.Abort(4)
            elapsed = MPI.Wtime()-start
            peak = comm.reduce(elapsed, op=MPI.MAX)
            if trial and comm.rank == 0:
                times[mode].append(peak*1e6)
            answers[mode] = (v.tobytes(), out.tobytes())
            if not mode:
                sent = tile.communication['halo_bytes_sent']
        assert answers[0] == answers[1], (core, mask, trial, comm.rank)
        assert events == [tuple(row) for row in trace if row[0]]
        assert sent == sum(8*n for op, _, _, n in events if op == 2)
        tile._comm = comm
    size = comm.reduce(sent, op=MPI.SUM)
    if comm.rank == 0:
        print(*grid, *shape, int(uneven), models, mask, size, *map(median, times), flush=True)


if MPI.COMM_WORLD.size != 16:
    raise ValueError('requires 16 ranks')
cases = [(shape, m, mask, False) for shape in [(8, 8, 9), (16, 16, 17), (24, 24, 25), (32, 32, 33)]
         for m in (1, 4) for mask in (1, 7)]
cases += [((12, 12, 13), 2, mask, True) for mask in range(1, 8)]
cases += [((1, 2, 3), 1, 7, False)]
if order == 2:
    cases.reverse()
elif order == 3:
    cases = cases[8:] + cases[:8]
for grid in ((4, 2, 2), (4, 4, 1)):
    comm = MPI.COMM_WORLD.Create_cart(grid, periods=True)
    for case in cases:
        compare(comm, *case)
    comm.Free()
