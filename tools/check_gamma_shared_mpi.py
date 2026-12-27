"""Run after a new synthetic check_gamma_repartition_mpi.py save (11 donors).

mpirun -np 16 python -B -m mpi4py tools/check_gamma_shared_mpi.py BUILD_JSON ROOT checked 18
"""
import argparse
import ctypes as ct
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mpi4py import MPI
from check_gamma_native_mpi import (FastHSEMaterialProvider, NativeFastHSEBackend,
                                    check_exchange, fixture, wave_numbers)
from check_gamma_repartition_mpi import reference
from salmonpy._native_checkpoint import NativeRestoreCandidate
from salmonpy.errors import RuntimeFailure


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('mode', choices=['checked', 'performance'])
    parser.add_argument('no', type=int, choices=[18, 56])
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    if comm.size != 16:
        raise ValueError('16 ranks required')
    return args


def diagnostics(model, comm, no, start, local):
    get = model.lib.sp_fast_hse_handle_gamma_columns
    z = np.ctypeslib.ndpointer(dtype=np.complex128, flags='F_CONTIGUOUS')
    get.argtypes = [ct.c_int64, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_int)] + [z]*4
    get.restype = ct.c_int
    resources = model.lib.sp_fast_hse_mpi_resources
    resources.argtypes = [ct.POINTER(ct.c_int)]
    resources.restype = ct.c_int

    def require(ok, msg):
        if not all(comm.allgather(bool(ok))):
            raise RuntimeError(msg)

    def live():
        value = (ct.c_int * 2)()
        require(model._call(resources, value) == 0, 'resource query failed')
        return value[0]

    def read(state, invalid=None):
        first = ct.c_int()
        u, w, y = (np.empty((1728,local), np.complex128, order='F') for _ in range(3))
        m = np.empty((no,no), np.complex128, order='F')
        token = state.handle if invalid is None else invalid
        code = state._call(get, token, 1728, no, local, ct.byref(first), u, w, m, y)
        if invalid is not None:
            require(code != 0, 'unexpected handle acceptance')
            return
        require(code == 0 and first.value == start+1, 'wrong orbital owner')
        return first.value, u, w, m, y

    return require, live, read


def run_model(args, comm, exchange=None, *, redistribute=None):
    root, no = args.root.resolve(), args.no
    work = root/('receiver' if redistribute else 'shared')
    bundle = work/'initial'
    initial_modes = np.roll(wave_numbers(no), 1, axis=0)
    initial_modes[0] = (3, 0, 0)
    if not comm.rank:
        work.mkdir()
        fixture(bundle, no)
        wave = bundle/'data_for_restart'/'wfn.bin'
        # Change both orbital ownership and the occupied subspace.
        data = np.fromfile(wave, np.complex128).reshape(no, -1)
        data = np.roll(data, 1, axis=0)
        x = np.indices((12,)*3)[0].ravel(order='F')
        data[0] = np.exp(2j*np.pi/12*3*x)/12**1.5
        data.tofile(wave)
    comm.Barrier()
    paths = [root/f'rank-{i}.bin' for i in range(11)]
    columns, metric, _ = reference(root, paths, no)
    bounds = np.arange(comm.size+1)*no//comm.size
    counts = np.diff(bounds).tolist()
    start, local = int(bounds[comm.rank]), counts[comm.rank]
    expected = b''.join(v for _, v in columns[start:start+local])
    context = SimpleNamespace(solver_comm=comm, point_ids=(0,1,2))
    initial = FastHSEMaterialProvider(bundle, max_steps=3).prepare(context)
    engine = NativeFastHSEBackend(args.record, work, decomposition=(1,comm.size,1,1,1),
                                  execution_mode=args.mode, shared_model=True)
    model = engine.open_model(initial, .01, context)
    require, live, read = diagnostics(model, comm, no, start, local)

    def fingerprint(state, donor=False):
        snap = read(state)
        modes = wave_numbers(no) if donor else initial_modes
        if not check_exchange(comm, state, no, counts, None, snapshot=snap, modes=modes):
            raise RuntimeError('exchange precision')
        if donor:
            require(snap[2].tobytes(order='F') == expected and snap[3].tobytes(order='F') == metric,
                    'published factors or metric differ from saved bytes')
        return tuple(hashlib.sha256(x.tobytes()).digest() for x in snap[1:])

    def prepare(state, bad):
        files = paths.copy()
        if bad and comm.rank == 3:
            files[-1] = root/'absent.bin'
        index = work/f'list-{comm.rank}-{bad}'
        index.write_text('11 1 11 1 1 1\n'+''.join(f'{p}\n' for p in files), encoding='utf-8')
        candidate = NativeRestoreCandidate(state, 'sp_fast_hse_repartition_checkpoint', index)
        try:
            candidate.stage()
        except RuntimeFailure:
            if not bad:
                raise
            candidate.discard()
            return
        if bad:
            raise RuntimeError('accepted missing donor')
        return candidate

    states = []
    try:
        a = model.new_state(0)
        states.append(a)
        one = live()
        b = model.new_state(1)
        states.append(b)
        two = live()
        original = fingerprint(a)
        require(fingerprint(b) == original and two > one > 0, 'initial states')
        target = a if redistribute else b
        candidate = prepare(target, False)
        require(fingerprint(a) == original, 'staging changed A')
        candidate.publish()
        changed = fingerprint(target, True)
        if redistribute:
            require(fingerprint(b) == original, 'preload changed B')
            redistribute((a, b), read, (changed, original))
            require(fingerprint(a) == original and fingerprint(b, True) == changed,
                    'point identities after redistribution')
        require(all(x != y for x,y in zip(original, changed)), 'indistinguishable fixture')
        if exchange is not None:
            exchange((a, b), read, (original, changed))
        read(a, b.handle if comm.rank == 3 else a.handle)
        prepare(a, True)
        for _ in range(2):
            require(fingerprint(a) == original, 'A changed')
            require(fingerprint(b, True) == changed, 'B changed')
        a.close()
        require(live() == one, 'child communicators not released')
        c = model.new_state(2)
        states.append(c)
        read(c, a.handle)
        require(c.handle != a.handle, 'stale token reused')
        require(fingerprint(c) == original, 'reused stale state')
        require(fingerprint(b, True) == changed, 'replacement changed B')
        b.close()
        require(fingerprint(c) == original, 'closing B changed C')
        c.close()
        require(live() == 0 and not model._states, 'retained children')
    finally:
        for state in reversed(states):
            state.close()
        model.close()
    require(model._native.closed and all(s.closed for s in states), 'detach failed')
    if not comm.rank:
        print('PASS shared Gamma', args.mode, no, 'live children', one, two, one, 0, flush=True)


if __name__ == '__main__':
    run_model(arguments(), MPI.COMM_WORLD)
