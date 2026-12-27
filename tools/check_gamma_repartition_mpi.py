"""Launch each phase separately with mpirun -np 16 python -B -m mpi4py.

tools/check_gamma_repartition_mpi.py BUILD_JSON NEW_ROOT checked 18 11 16 save
tools/check_gamma_repartition_mpi.py BUILD_JSON SAME_ROOT checked 18 11 16 stage

Use install instead of stage to publish only the final verified candidate,
then check its action and save again. Use only a fresh synthetic save. No propagation.
"""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from check_gamma_native_mpi import (
    MPI, np, FastHSEMaterialProvider, NativeFastHSEBackend, fixture, inspect_shard, resources, check_exchange,
)


from salmonpy._native_checkpoint import NativeRestoreCandidate
from salmonpy.errors import InputError, RuntimeFailure


def active(state, no, local):
    ng = 12**3
    get = state.lib.sp_fast_hse_gamma_local_columns
    z = np.ctypeslib.ndpointer(dtype=np.complex128, flags='F_CONTIGUOUS')
    get.argtypes = [ct.c_int]*3 + [ct.POINTER(ct.c_int)] + [z]*4
    get.restype = ct.c_int
    first = ct.c_int()
    u, w, y = (np.empty((ng, local), dtype=np.complex128, order='F') for _ in range(3))
    metric = np.empty((no, no), dtype=np.complex128, order='F')
    if state._call(get, ng, no, local, ct.byref(first), u, w, metric, y):
        raise RuntimeError('source snapshot failed')
    return first.value, u, w, metric, y


def save(comm, state, root, no, local):
    first, _, w, metric, _ = active(state, no, local)
    path = root/f'rank-{comm.rank}.bin'
    state.checkpoint(path, False)
    data = path.read_bytes()
    positions = inspect_shard(data, comm.rank, first, w, metric, comm.size, capacity=state.capacity)
    records = comm.gather((first, local, positions, hashlib.sha256(data).hexdigest()), root=0)
    if not comm.rank:
        (root/'index.json').write_text(json.dumps(records), encoding='utf-8')


def reference(root, paths, no):
    records = json.loads((root/'index.json').read_text(encoding='utf-8'))
    columns, metric = [], None
    if len(paths) != len(records):
        raise ValueError('wrong donor count')
    for path, (first, count, positions, digest) in zip(paths, records):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest or first != len(columns)+1:
            raise ValueError('invalid donor or non-contiguous ownership')
        _, oi, ri, wi, mi = positions
        offsets = np.frombuffer(raw, np.int32, count+1, oi)
        for a, b in zip(offsets[:-1]-1, offsets[1:]-1):
            columns.append((raw[ri+4*a:ri+4*b], raw[wi+16*a:wi+16*b]))
        replica = raw[mi:mi+16*no*no]
        if metric is not None and replica != metric:
            raise ValueError('inconsistent donor metric')
        metric = replica
    if len(columns) != no:
        raise ValueError('missing donor columns')
    return columns, metric, records[-1][2][-1]


def stage(comm, state, root, no, donors, counts, install):
    paths = [root/f'rank-{i}.bin' for i in range(donors)]
    columns, metric, metric_pos = reference(root, paths, no)
    start = sum(counts[:comm.rank])
    local = counts[comm.rank]
    owned = columns[start:start+local]
    expected = np.cumsum([1]+[len(r)//4 for r, _ in owned], dtype=np.int32)
    nnz = int(expected[-1])-1
    span, offset, row = (np.empty(n, np.int32) for n in (2, local+1, nnz))
    w = np.empty(nnz, np.complex128)
    m = np.empty((no, no), np.complex128, order='F')
    probe = state.lib.sp_fast_hse_gamma_pending
    probe.argtypes = [ct.c_int]*3 + [np.ctypeslib.ndpointer(dtype=t, flags='F_CONTIGUOUS')
                                    for t in [np.int32]*3 + [np.complex128]*2]
    probe.restype = ct.c_int

    def fingerprint():
        first, *arrays = active(state, no, local)
        return first, *(hashlib.sha256(v.tobytes(order='F')).digest() for v in arrays)

    original = fingerprint()
    if install and not all(comm.allgather(original[2] != hashlib.sha256(
            b''.join(v for _, v in owned)).digest())):
        raise RuntimeError('target must differ from donor before installation')

    def pending_status():
        return state._call(probe, no, local, nnz, span, offset, row, w, m)

    # 0 = readable, 1 = invalid/partial, 2 = both staging allocations absent.
    empty = [2]*comm.size
    if comm.allgather(pending_status()) != empty:
        raise RuntimeError('unexpected candidate before staging')
    for trial in ('valid', 'missing', 'duplicate', 'truncated', 'metric', 'retry'):
        parts = paths.copy()
        if comm.rank == 3:
            if trial == 'missing':
                parts[-1] = root/'absent.bin'
            elif trial == 'duplicate':
                parts[-1] = parts[-2]
            elif trial == 'truncated':
                broken = root/('install' if install else 'stage')/'truncated.bin'
                broken.write_bytes(parts[-1].read_bytes()[:-1])
                parts[-1] = broken
            elif trial == 'metric':
                broken = root/('install' if install else 'stage')/'metric.bin'
                raw = bytearray(parts[-1].read_bytes())
                raw[metric_pos] ^= 1
                broken.write_bytes(raw)
                parts[-1] = broken
        index = root/('install' if install else 'stage')/f'list-{comm.rank}-{trial}'
        index.write_text(f'{donors} 1 {donors} 1 1 1\n' + ''.join(f'{p}\n' for p in parts), encoding='utf-8')
        candidate = NativeRestoreCandidate(state, 'sp_fast_hse_repartition_checkpoint', index)
        try:
            candidate.stage()
            code = 0
        except RuntimeFailure as exc:
            code = str(exc)
        codes = comm.allgather(code)
        valid = trial in ('valid', 'retry')
        observed = comm.allgather(pending_status())
        expected_status = [0]*comm.size if valid else empty
        if len(set(codes)) != 1 or (codes[0] == 0) != valid or observed != expected_status:
            raise RuntimeError(f'{trial} status={codes} pending={observed}')
        if valid:
            # A wrong capacity must not look like an empty candidate.
            if comm.allgather(state._call(probe, no, local, nnz-1, span, offset, row, w, m)) != [1]*comm.size:
                raise RuntimeError('invalid candidate query not distinguished from empty')
            if comm.allgather(pending_status()) != expected_status:
                raise RuntimeError('candidate lost after rejected query')
            matches = (tuple(span) == (start+1, start+local) and offset.tobytes() == expected.tobytes()
                       and row.tobytes() == b''.join(r for r, _ in owned)
                       and w.tobytes() == b''.join(v for _, v in owned)
                       and m.tobytes(order='F') == metric)
            votes = comm.allgather(matches)
            if not all(votes):
                raise RuntimeError(f'candidate mismatch {votes}')
        if install and not valid:
            try:
                candidate.publish()
            except InputError:
                pass
            else:
                raise RuntimeError('failed preparation allowed publication')
            # Independently exercise the native guard with no staged payload.
            rejected = comm.allgather(state._call(candidate.fn, b'', 3))
            if not all(rejected) or len(set(rejected)) != 1:
                raise RuntimeError(f'native publication not collectively rejected {rejected}')
        publish = install and trial == 'retry'
        if publish:
            candidate.publish()
        else:
            candidate.discard()
        if comm.allgather(pending_status()) != empty or not candidate.finished or state._restore_candidate is not None:
            raise RuntimeError('candidate resources retained')
        try:
            candidate.publish()
        except InputError:
            pass
        else:
            raise RuntimeError('retired candidate was published')
        if not publish and not all(comm.allgather(fingerprint() == original)):
            raise RuntimeError('active state changed before publication')
        if publish:
            first, _, live_w, live_metric, _ = active(state, no, local)
            equal = (first == start+1 and live_w.tobytes(order='F') == w.tobytes()
                     and live_metric.tobytes(order='F') == metric)
            if not all(comm.allgather(equal)) or not check_exchange(comm, state, no, counts, None):
                raise RuntimeError('installed factors or action differ')
            out = root/'install'
            save(comm, state, out, no, local)
            comm.Barrier()
            saved, replica, _ = reference(out, [out/f'rank-{i}.bin' for i in range(comm.size)], no)
            if saved != columns or replica != metric:
                raise RuntimeError('re-saved factors or metric differ')
            if not comm.rank:
                print('PASS install, exchange and re-save', no, donors, comm.size, flush=True)
        if not comm.rank:
            print('PASS', trial, donors, '->', comm.size, no, counts, codes[0], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('mode', choices=['checked','performance'])
    parser.add_argument('no', type=int, choices=[18,24,56,72])
    for key in ('donors', 'receivers'):
        parser.add_argument(key, type=int, choices=[8,11,16])
    parser.add_argument('phase', choices=['save','stage','install'])
    a = parser.parse_args()
    world = MPI.COMM_WORLD
    if world.size != 16 or a.donors == a.receivers:
        raise ValueError('requires 16 ranks and different layouts')
    writing = a.phase == 'save'
    peers = a.donors if writing else a.receivers
    comm = world.Split(0 if world.rank < peers else MPI.UNDEFINED, world.rank)
    if world.rank >= peers:
        return
    root = a.root.resolve()
    work = root/a.phase
    install = a.phase == 'install'
    bundle = work/'receiver' if install else root/'bundle'
    if not comm.rank:
        if writing:
            root.mkdir()
            fixture(root/'bundle', a.no)
        work.mkdir()
        if install:
            # Reverse the initial orbital phases so an ineffective publish cannot pass.
            fixture(bundle, a.no)
            wave = bundle/'data_for_restart'/'wfn.bin'
            (-np.fromfile(wave, dtype=np.complex128)).tofile(wave)
    comm.Barrier()
    engine = NativeFastHSEBackend(a.record, work, decomposition=(1,peers,1,1,1), execution_mode=a.mode)
    context = SimpleNamespace(solver_comm=comm, point_ids=(0,))
    initial = FastHSEMaterialProvider(bundle, max_steps=3).prepare(context)
    state = engine.create_state(initial, 0, .01, context)
    try:
        before = resources(state.lib)
        counts = comm.allgather(before[1][13])
        bounds = [i*a.no//peers for i in range(peers+1)]
        if before[0] or counts != [end-start for start, end in zip(bounds, bounds[1:])]:
            raise RuntimeError('invalid local layout')
        if writing:
            save(comm, state, root, a.no, counts[comm.rank])
        else:
            stage(comm, state, root, a.no, a.donors, counts, install)
        if resources(state.lib) != before or state.steps or state.failed:
            raise RuntimeError('unexpected active state change')
    finally:
        state.close()
    if not all(comm.allgather(state.closed and resources(state.lib) == (1, (0,)*20))):
        raise RuntimeError('native close or invalidation failed')
    comm.Free()


if __name__ == '__main__':
    main()
