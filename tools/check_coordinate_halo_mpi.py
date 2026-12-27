"""16-rank synthetic periodic halo check. No native library or field evolution."""
from pathlib import Path
import sys
from statistics import median
from types import SimpleNamespace

from mpi4py import MPI
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy.fdtd import MPIFDTDState


def stencil(v, mask):
    yield v[1:-1, 1:-1, 1:-1]
    for bit, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        if mask & (1 << bit):
            for x, y in ((a, b), (b, a)):
                for dx in (0, 1):
                    for dy in (0, -1):
                        key = [slice(1, -1)]*3 + [y]
                        key[2-x] = slice(1+dx, v.shape[2-x]-1+dx)
                        key[2-y] = slice(1+dy, v.shape[2-y]-1+dy)
                        yield v[tuple(key)]


def run(grid, base, uneven=False):
    comm = MPI.COMM_WORLD.Create_cart(grid, periods=True, reorder=False)
    coords = comm.Get_coords(comm.rank)
    core = tuple(n + int(uneven and x == 0) for n, x in zip(base, coords))
    blocking = SimpleNamespace(Shift=comm.Shift, Sendrecv=comm.Sendrecv)
    tile = object.__new__(MPIFDTDState)
    tile.rank, tile.grid, tile.core = comm.rank, grid, core
    tile._comm, tile._MPI, tile._exchange_workspace = comm, MPI, None
    tile.communication = dict(halo_calls=0, halo_bytes_sent=0)
    nx, ny, nz = (i+2 for i in core)

    def waitall(requests):
        nonlocal waited
        start = MPI.Wtime()
        MPI.Request.Waitall(requests)
        waited += MPI.Wtime() - start

    def interior(v, phase):
        if kernel is not None:
            kernel.sweep(nx, ny, nz, v.ctypes.data, scratch.ctypes.data)
            return
        # Independent synthetic work on strictly interior cells only.
        src = (v[2:-2, 2:-2, 2:-2, :] if phase >= 17 else
               v[:6 if phase == 9 else 12, 3:-3, 3:-3, 3:-3][-6:])
        if src.size:
            np.square(src, out=scratch)
            for _ in range(3):
                np.add(scratch, src, out=scratch)

    def halo(v, phase):
        addr = v.ctypes.data
        for code in ([phase, phase+2] if phase in (9, 10) else [phase, 15] if phase >= 14 else [phase]):
            if tile._exchange(nx, ny, nz, 12 if phase in (1, 9, 10) else 3, code, addr):
                raise RuntimeError(getattr(tile, '_callback_error', 'halo failed'))

            if overlap and (code == phase) == (fast == 1):
                interior(v, phase)

    def exchange(v, mask):
        if mask:
            halo(v, 16+mask)
        else:
            halo(v, 9)
            halo(v, 10)

    # Compare the actual callback with separate scalar MPI sums.
    for fast in (False, True):
        tile._coordinate_stop = (lambda *args: comm.Abort(1)) if fast else None
        tile.communication['scalar_reductions'] = 0
        tile._coordinate_checks = 0
        for width in (1, 2, 3):
            a = np.array([comm.rank*.1, -0., (2.**54, -2.**54, 1., 0.)[comm.rank % 4]])[:width]
            ref = a.copy()
            for i in range(width):
                comm.Allreduce(MPI.IN_PLACE, ref[i:i+1], op=MPI.SUM)
            if tile._reduce(width, 0, a.ctypes.data) or a.tobytes() != ref.tobytes():
                raise AssertionError((width, a, ref))
        status = np.zeros(1)
        if tile._reduce(1, 1, status.ctypes.data) or tile.communication['scalar_reductions'] != 4-int(fast):
            raise AssertionError('unexpected status collective')
    for mask in ((1, 7) if kernel is not None else range(8)):
        # Synthetic candidate only. Use the global shape, never the local extent.
        extent = tuple(n*d + int(uneven) for n, d in zip(base, grid))
        compact_blocking = bool(mask) and all(n <= 4*d for n, d in zip(extent, grid))
        if len(set(comm.allgather(compact_blocking))) != 1:
            raise AssertionError("inconsistent transport")
        shape = (nz, ny, nx, 3) if mask else (12, nz+2, ny+2, nx+2)
        data = np.arange(np.prod(shape), dtype=float).reshape(shape)+comm.rank*1e7
        data.flat[::17] = -0.
        if overlap:
            tile._MPI = SimpleNamespace(Request=SimpleNamespace(Waitall=waitall))
            scratch = np.empty_like(data[2:-2, 2:-2, 2:-2, :] if mask else
                                    data[:6, 3:-3, 3:-3, 3:-3])
            if kernel is not None:
                kernel.setup(nx, ny, nz, models, mask)
                scratch = np.zeros_like(data)
            waits = [[], []]
        times = [[], [], []]
        sizes = [0, 0, 0]
        for trial in range(25):
            outputs = {}
            for slot in range(3):
                fast = (trial+slot) % 3
                # Keep performance packing and stop policy for both transports.
                tile._comm = blocking if fast == 2 else comm
                tile._coordinate_stop = (lambda *args: comm.Abort(1)) if fast or overlap else None
                waited = 0.0
                v = data.copy()
                tile.communication.update(halo_calls=0, halo_bytes_sent=0)
                comm.Barrier()
                start = MPI.Wtime()
                exchange(v, mask)
                elapsed = MPI.Wtime()-start
                slow = comm.reduce(elapsed, op=MPI.MAX)
                sizes[fast] = comm.reduce(tile.communication['halo_bytes_sent'], op=MPI.SUM)
                if trial and comm.rank == 0:
                    times[fast].append(1e6*slow)
                if overlap:
                    if fast != 2:
                        peak = comm.reduce(waited, op=MPI.MAX)
                        if trial and comm.rank == 0:
                            waits[fast].append(1e6*peak)
                    if slot == 0:
                        reference = scratch.tobytes()
                    elif reference != scratch.tobytes():
                        raise AssertionError("interior mismatch")
                outputs[fast] = v
            views = [stencil(outputs[i], mask) if mask else [outputs[i]] for i in range(3)]
            for a, b, c in zip(*views, strict=True):
                if not a.tobytes() == b.tobytes() == c.tobytes():
                    raise AssertionError((grid, core, comm.rank, mask))
        # Replay outside the benchmark. This test-only vote adds no solver traffic.
        tile._comm = blocking if compact_blocking else comm
        tile._coordinate_stop = lambda *args: comm.Abort(1)
        tile.communication.update(halo_calls=0, halo_bytes_sent=0)
        fast = 2 if compact_blocking else 1
        candidate = data.copy()
        exchange(candidate, mask)
        if candidate.tobytes() != outputs[2 if compact_blocking else 1].tobytes():
            raise AssertionError("transport replay mismatch")
        sent = comm.reduce(tile.communication['halo_bytes_sent'], op=MPI.SUM)
        if comm.rank == 0:
            if sent != sizes[1]:
                raise AssertionError("transport changed payload")
            if max(sizes[1:]) > sizes[0]:
                raise AssertionError(sizes)
            if overlap:
                if len(set(sizes)) != 1:
                    raise AssertionError(sizes)
                times.extend(waits)
            print(*([models] if kernel is not None else []), *grid, *base, int(uneven), mask, *sizes, *(round(median(t), 2) for t in times), flush=True)
    comm.Free()


if MPI.COMM_WORLD.size != 16:
    raise ValueError('requires 16 ranks')
overlap = "--overlap" in sys.argv
order = int(sys.argv[1]) if len(sys.argv)>1 else 1
cases = [(dims, (n, n, n), False) for dims in ((4, 2, 2), (4, 4, 1))
         for n in (1, 2, 4, 8, 12, 16, 24, 32)]
cases += [((4, 2, 2), (1, 2, 3), False), ((4, 2, 2), (24, 20, 16), False),
          ((4, 2, 2), (7, 8, 9), True), ((4, 2, 2), (15, 16, 17), True)]
if order == 2:
    cases.reverse()
elif order == 3:
    cases = cases[10:] + cases[:10]
kernel = None
if "--kernel" in sys.argv:
    import ctypes as ct
    kernel = ct.CDLL(sys.argv[sys.argv.index("--kernel")+1])
    kernel.setup.argtypes = [ct.c_int]*5
    kernel.sweep.argtypes = [ct.c_int]*3 + [ct.c_void_p]*2
    kernel.setup.restype = kernel.sweep.restype = None
    overlap = True
    # Zero models measures diagonal work under the same forced halo traffic.
    for case in cases:
        for models in ((0, 1, 2, 4) if order == 1 else
                       (4, 2, 1, 0) if order == 2 else (2, 4, 0, 1)):
            run(*case)
else:
    for case in cases:
        run(*case)
