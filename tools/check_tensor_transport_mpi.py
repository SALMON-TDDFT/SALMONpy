"""16-rank synthetic tensor halo comparison. Arguments: synthetic sweep library, order, MPI LD library."""
import ctypes as ct
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace

from mpi4py import MPI
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy.fdtd import MPIFDTDState

if not __debug__:
    raise RuntimeError("run this verification with assertions enabled")
lib = ct.CDLL(sys.argv[1])
order = int(sys.argv[2])
transport = ct.CDLL(sys.argv[3])
I, P = ct.c_int, ct.c_void_p
for name, args in [('setup', [I]*5),
                   ('sweep', [I]*3+[P]*2)]:
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, None


def compare(comm, shape, models, mask, uneven):
    grid = np.array(comm.dims, dtype=np.intc)
    core = tuple(x + int(uneven and c == 0) for x, c in zip(shape, comm.coords))
    dims = np.array(core, dtype=np.intc)+2
    nx, ny, nz = map(int, dims)
    lib.setup(nx, ny, nz, models, mask)
    tile = object.__new__(MPIFDTDState)
    tile.grid, tile.rank, tile.core = comm.dims, comm.rank, core
    tile._MPI, tile._exchange_workspace = MPI, None
    tile._coordinate_stop = lambda *args: comm.Abort(1)
    data = np.arange(nx*ny*nz*3, dtype='d').reshape(nz, ny, nx, 3)+comm.rank*1.e7
    data.flat[::17] = -0.
    tile._comm = comm
    native = object.__new__(MPIFDTDState)
    native.__dict__.update(tile.__dict__)
    native._local = SimpleNamespace(_lib=transport)
    times = [[], []]
    for trial in range(25):
        data[1, 1, 1, 0] = comm.rank + trial + .25
        answers = {}
        for mode in ((0, 1) if (trial+order)%2 else (1, 0)):
            v = data.copy()
            out = np.zeros_like(v)
            addr, dest = v.ctypes.data, out.ctypes.data
            state = native if mode else tile
            state.communication = dict(halo_calls=0, halo_bytes_sent=0)
            comm.Barrier()
            start = MPI.Wtime()
            if state._exchange(nx, ny, nz, 3, 16+mask, addr):
                raise AssertionError(state._callback_error)
            lib.sweep(nx, ny, nz, addr, dest)
            if state._exchange(nx, ny, nz, 3, 15, addr):
                raise AssertionError(state._callback_error)
            elapsed = MPI.Wtime()-start
            peak = comm.reduce(elapsed, op=MPI.MAX)
            if trial and comm.rank == 0:
                times[mode].append(peak*1e6)
            answers[mode] = (v.tobytes(), out.tobytes(), state.communication.copy())
            if not mode:
                sent = tile.communication['halo_bytes_sent']
        assert answers[0] == answers[1], (core, mask, trial, comm.rank)
        assert native._tensor_halo.allocations.value == 1
    native._tensor_halo.close()
    size = comm.reduce(sent, op=MPI.SUM)
    if comm.rank == 0:
        print(*grid, *shape, int(uneven), models, mask, size, *map(median, times), flush=True)


def isolation():
    from salmonpy.fdtd import _TensorHalo

    parent = MPI.COMM_WORLD.Split(MPI.COMM_WORLD.rank % 2, -MPI.COMM_WORLD.rank)
    grid = (2, 2, 2)
    states = []
    for _ in range(2):
        state = object.__new__(MPIFDTDState)
        state._comm = parent.Create_cart(grid, periods=True)
        state._MPI = MPI
        state.rank = state._comm.rank
        state.grid = grid
        state.core = (4, 4, 4)
        state._local = SimpleNamespace(_lib=transport, close=lambda: None)
        state._coordinate_stop = None
        state._exchange_workspace = None
        state.communication = dict(halo_calls=0, halo_bytes_sent=0)
        states.append(state)
    try:
        _TensorHalo(transport, MPI, parent, state.core, grid)
    except RuntimeError:
        pass
    else:
        raise AssertionError("accepted non-Cartesian group")
    values = [np.full((6, 6, 6, 3), MPI.COMM_WORLD.rank + 100.*i) for i in range(2)]
    for state, v in zip(states, values):
        for code in (23, 15):
            assert state._exchange(6, 6, 6, 3, code, v.ctypes.data) == 0
        assert not hasattr(state, '_tensor_halo')
        state._coordinate_stop = lambda *args: MPI.COMM_WORLD.Abort(5)
    # Reject malformed phases without consuming or replacing live requests.
    halo = _TensorHalo(transport, MPI, states[0]._comm, states[0].core, grid)

    def phase(code, v):
        return halo.step(halo.handle, code, 6, 6, 6, v.ctypes.data,
                         ct.byref(halo.sent), ct.byref(halo.allocations))

    assert phase(15, values[0]) != 0
    assert phase(23, values[0]) == 0
    assert phase(23, values[1]) != 0
    assert phase(15, values[1]) != 0
    assert halo.release(ct.byref(halo.handle)) != 0
    assert phase(15, values[0]) == 0
    assert phase(15, values[0]) != 0
    halo.close()
    for mask, expected in ((7, 1), (1, 1), (3, 2), (7, 2), (3, 2)):
        for state, v in zip(states, values):
            if state._exchange(6, 6, 6, 3, 16+mask, v.ctypes.data):
                raise AssertionError(state._callback_error)
            try:
                state.close()
            except RuntimeError:
                pass
            else:
                raise AssertionError("released in-flight buffers")
        for i in (1, 0):
            state, v = states[i], values[i]
            assert state._exchange(6, 6, 6, 3, 15, v.ctypes.data) == 0
            assert state._tensor_halo.allocations.value == expected
            peer = state._comm.Shift(0, 1)[0]
            assert v[1, 1, 0, 0] == 2*(7-peer) + MPI.COMM_WORLD.rank%2 + 100*i
    for state in states:
        halo = state._tensor_halo
        assert halo.allocations.value == 2
        state.close()
        assert not halo.handle
    parent.Barrier()
    parent.Free()


if MPI.COMM_WORLD.size != 16:
    raise ValueError('requires 16 ranks')
isolation()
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
