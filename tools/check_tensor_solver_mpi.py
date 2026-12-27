"""Run on 16 ranks with the audited tensor_solver_probe library. --abort kills this job."""
import ctypes as c
from pathlib import Path
import sys
from types import SimpleNamespace

from mpi4py import MPI
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy.coordinate_coupling import CoordinateEHField
from salmonpy.fdtd import MPIFDTDState

world = MPI.COMM_WORLD
if world.size != 16 or not __debug__:
    raise RuntimeError('requires 16 ranks and assertions')
lib = c.CDLL(sys.argv[1])
I, P = c.c_int, c.c_void_p
lib.probe.argtypes = [I]*3 + [P]*6 + [I]*2 + [P]*4
lib.probe.restype = None
exchange = c.CFUNCTYPE(I, *([I]*5), P)
reduce = c.CFUNCTYPE(I, I, I, P)


def probe(metric, model, diag, mat, rhs, limit=-1, fast=False, callbacks=(None, None)):
    out = np.full_like(rhs, np.nan)
    stats = np.empty(4, np.intc)
    res = c.c_double()
    lib.probe(*rhs.shape[1:], *(a.ctypes.data for a in (metric, model, diag, mat, rhs, out)),
              limit, fast, *callbacks, stats.ctypes.data, c.byref(res))
    return out, tuple(map(int, stats)), res.value


def test(shape, mask, fault=None):
    dims = (4, 2, 2)
    comm = world.Create_cart(dims, periods=True, reorder=False)
    start = np.array(shape)*comm.coords//dims
    end = np.array(shape)*(np.array(comm.coords)+1)//dims
    core = tuple(map(int, end-start))
    slices = (slice(None), *(slice(l, h) for l, h in zip(start, end)))
    ghost = np.ix_(np.arange(3), *(np.arange(l-1, h+1) % n for l, h, n in zip(start, end, shape)))
    model = np.ones((3, *shape), dtype=np.intc, order='F')
    model[:, shape[0]//2:] = 2
    mat = np.zeros((3, 3, 2), order='F')
    for d in range(3):
        mat[d, d] = [2+d, 3+d]
    for bit, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
        if mask & 1 << bit:
            mat[i, j, 1] = mat[j, i, 1] = .18/(bit+1)
    diag = np.asfortranarray(model + 1. + np.arange(3)[:, None, None, None])
    exact = np.asfortranarray(np.random.default_rng(175).normal(size=model.shape))
    metric = np.ones((max(shape)+1, 3, 2), order='F')
    local_metric = np.ones((max(core)+3, 3, 2), order='F')
    weights = np.ones_like(exact)
    for d, n in enumerate(shape):
        spacing = 1 + np.arange(n) % 5 / 16
        dual = (spacing + np.roll(spacing, 1)) / 2
        indices = np.arange(start[d]-1, end[d]+1) % n
        for j, values in enumerate((spacing, dual)):
            metric[1:n+1, d, j] = values
            local_metric[1:len(indices)+1, d, j] = values[indices]
        for component in range(3):
            values = spacing if component == d else dual
            weights[component] *= values.reshape(tuple(n if i == d else 1 for i in range(3)))

    rhs, status, _ = probe(metric, model, diag, mat, exact)
    assert status[0] == 0
    local = [np.asfortranarray(a[ghost]) for a in (model, diag, rhs)]
    if fault in ('nan', 'inf') and comm.rank == 15:
        local[2][0, 1, 1, 1] = np.nan if fault == 'nan' else np.inf

    def solve(limit, fast):
        tile = object.__new__(MPIFDTDState)
        tile.grid, tile.rank, tile.core = dims, comm.rank, core
        tile._comm, tile._MPI, tile._exchange_workspace = comm, MPI, None
        tile._local = SimpleNamespace(_lib=lib)
        tile.communication = dict(halo_calls=0, halo_bytes_sent=0, scalar_reductions=0)
        field = object.__new__(CoordinateEHField)
        field._tiled = True
        field._fdtd = tile
        field._comm = comm
        field.context = SimpleNamespace(_error_comm=world)
        field.step_index = 0
        field.execution_mode = 'performance' if fast else 'checked'
        def post(*args):
            if fault == 'post' and comm.rank == 15 and args[4] == 15:
                return tile._callback_failure(RuntimeError('synthetic failure before halo completion'))
            return tile._exchange(*args)

        callbacks = exchange(post), reduce(tile._reduce)
        field._port_impl = lambda *args, **kw: probe(local_metric, local[0], local[1], mat, local[2], limit, fast, callbacks)
        out, stats, res = field._port(None, advance=True)
        assert getattr(tile, '_pending_field_exchange', None) is None
        halo = getattr(tile, '_tensor_halo', None)
        if halo is not None:
            assert halo.allocations.value == 1
            halo.close()
        if fault:
            assert not fast and stats[0] == 4 and np.isnan(out).all(), stats
            return
        assert stats[0] == 0 and stats[3] == int(fast), stats
        assert all(s == (stats, res) for s in comm.allgather((stats, res)))
        data = out[:, 1:-1, 1:-1, 1:-1].copy()
        assert np.isfinite(data).all()
        if fast:
            assert bool(halo) == bool(mask)
        return data, stats[1:3], res, tile.communication

    if fault:
        solve(100, '--abort' in sys.argv)
        if '--abort' in sys.argv:
            raise AssertionError('fatal callback returned')
        comm.Barrier()
        if not comm.rank:
            print('PASS checked rejection', fault, flush=True)
    else:
        for index in range(4 if mask else 2):
            limit = 100 if not index else (0, 1, converged)[index-1]
            ref, counts, residual, slow = solve(limit, False)
            data, actual, res, quick = solve(limit, True)
            assert counts == actual and residual == res and ref.tobytes() == data.tobytes(), (counts, actual, residual, res)
            if not index:
                converged = actual[0]
                assert 0 < converged < limit
            assert actual == (min(limit, converged), int(limit < converged)), actual
            assert quick['halo_bytes_sent'] <= slow['halo_bytes_sent']
            full = np.zeros_like(exact)
            full[slices] = data
            comm.Allreduce(MPI.IN_PLACE, full)
            applied, status, _ = probe(metric, model, diag, mat, full)
            true = np.sqrt(np.sum(weights*(rhs-applied)**2)/np.sum(weights*rhs**2))
            assert status[0] == 0 and abs(true-res) < 5e-15, (true, res)
            assert (true <= 1e-12) == (limit >= converged)
            if limit >= converged:
                assert np.linalg.norm(full-exact)/np.linalg.norm(exact) < 4e-12
            if not comm.rank:
                print('PASS', shape, mask, limit, actual, res, 'reductions',
                      slow['scalar_reductions'], quick['scalar_reductions'], flush=True)
    comm.Free()


if '--abort' not in sys.argv:
    for shape in ((17, 9, 7), (5, 3, 3)):
        for mask in range(8):
            test(shape, mask)
    test((5, 3, 3), 7, 'inf')
test((5, 3, 3), 7, 'post' if '--abort' in sys.argv else 'nan')
