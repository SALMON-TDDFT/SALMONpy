"""mpirun -np 16 python -B -m mpi4py tools/check_gamma_native_mpi.py BUILD_JSON EMPTY_DIR checked [16|18|24|48|56|64|72] [--checkpoint]"""
from pathlib import Path
import ctypes as ct
import hashlib
import math
import os
import shutil
import struct
import sys
from types import SimpleNamespace

from mpi4py import MPI
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from salmonpy.errors import InputError, RuntimeFailure
from salmonpy.fast_hse import FastHSEMaterialProvider
from salmonpy.fast_hse_mpi import NativeFastHSEBackend


def frame(data):
    size = struct.pack('=i', len(data))
    return size + data + size


def wave_numbers(no):
    # Keep pair differences inside the Nyquist limit of the 12-point axes.
    if no <= 24:
        return np.array([(i%3-1, i//3%3-1, i//9) for i in range(no)])
    return np.array([(i%5-2, i//5%5-2, i//25-1) for i in range(no)])


def fixture(bundle, no):
    restart = bundle/'data_for_restart'
    restart.mkdir(parents=True)
    (restart/'info.bin').write_bytes(b''.join(frame(struct.pack('=i', x)) for x in (1,no,0,1,0)))
    (restart/'occupation.bin').write_bytes(frame(struct.pack(f'={no}d', *([2.]*no))))
    # Orthogonal Fourier modes, unit grid spacing, x fastest.
    x, y, z = np.indices((12,)*3)
    with (restart/'wfn.bin').open('xb') as stream:
        for a, b, c in wave_numbers(no):
            phase = a*x + b*y + c*z
            stream.write((np.exp(2j*np.pi/12*phase)/12**1.5).tobytes(order='F'))
    shutil.copyfile(ROOT/'salmonpy/examples/si_intro_data/Si_rps.dat', bundle/'Si_rps.dat')
    extra = (" 'Si' .5 0 0 1", " 'Si' 0 .5 0 1", " 'Si' 0 0 .5 1", " 'Si' .5 .5 .5 1")
    # The eight base sites have all-even or all-odd quarter coordinates.
    if no > 24:
        extra = [f" 'Si' {i/4} {j/4} {k/4} 1"
                 for i, j, k in np.ndindex(4, 4, 4) if not (i%2 == j%2 == k%2)]
    sites = ''.join(line + '\n' for line in extra[:no//2-8])
    (bundle/'rt.inp').write_text(f"""&calculation theory='tddft_response' /
&control directory_read_data='./data_for_restart/' /
&analysis out_rt_energy_step=1 /
&system yn_periodic='y', al=3*12, natom={no//2}, nelem=1, nstate={no}, nelec={2*no} /
&functional xc='hse06', exx_factor_mode='off' /
&propagation propagator='hse_taylor4' /
&emfield trans_longi='tr', ae_shape1='impulse', e_impulse=0 /
&kgrid num_kgrid=1,1,1 /
&rgrid num_rgrid=3*12 /
&pseudo file_pseudo(1)='Si_rps.dat', izatom(1)=14, lloc_ps(1)=0 /
&atomic_red_coor
 'Si' 0 0 0 1
 'Si' 0 .5 .5 1
 'Si' .5 0 .5 1
 'Si' .5 .5 0 1
 'Si' .25 .25 .25 1
 'Si' .25 .75 .75 1
 'Si' .75 .25 .75 1
 'Si' .75 .75 .25 1
{sites}/
""", encoding='utf-8')


def resources(lib):
    read = lib.sp_fast_hse_gamma_resources
    read.argtypes = [ct.POINTER(ct.c_int64)]
    read.restype = ct.c_int
    data = (ct.c_int64 * 20)()
    return read(data), tuple(data)


def inspect_shard(data, rank, first, w, metric, peers=16, *, capacity=3):
    """Decode the host stream V3/V1 directly, without installing checkpoint state."""
    ng, local = w.shape
    no = len(metric)
    marker = b'SALMONPY_HSE_NUMERIC_V1'.ljust(32)
    footer = b'SALMONPY_HSE_COMPLETE_V1'.ljust(32) + b'SALMONPY_FAST_HSE_RT_COMPLETE_1'.ljust(32)
    if (not data.startswith(b'SALMONPY_FAST_HSE_RT_V3'.ljust(32))
            or not data.endswith(footer) or data.count(marker) != 1):
        raise ValueError('invalid checkpoint framing')
    header = struct.unpack_from('=32i', data, 32)
    if (header[:8] != (3, capacity, 1, no, 1, 12, 12, 12)
            or header[20:] != (first, first+local-1, 1, 1, 64, 32, 128, peers, rank, 1, peers, 1)):
        raise ValueError('incorrect checkpoint ownership')
    offsets = [32 + 20*4]  # io_s, then the four packed array payloads
    pos = data.index(marker) + 32

    def take(n):
        nonlocal pos
        if n < 0 or pos+n > len(data)-len(footer):
            raise ValueError('invalid checkpoint length')
        pos += n
        return data[pos-n:pos]

    def ints(n):
        return struct.unpack(f'={n}i', take(4*n))

    def array(ndim, width, expected=None):
        present, = ints(1)
        if present == 0 and expected is None:
            return
        if present != 1:
            raise ValueError('invalid array marker')
        lo, hi = ints(ndim), ints(ndim)
        shape = tuple(b-a+1 for a, b in zip(lo, hi))
        if min(shape) < 0:
            raise ValueError('invalid bounds')
        if expected is not None:
            offsets.append(pos)
        raw = take(width*math.prod(shape))
        if expected is not None and (lo != (1,)*ndim or shape != expected.shape
                                     or raw != expected.tobytes(order='F')):
            raise ValueError(f'bit mismatch at {pos-len(raw)}, shape {shape}')

    if ints(11)[:9] != (12,12,12,1,1,1,ng,1,1):
        raise ValueError('incorrect kernel dimensions')
    for dim, width in ((1,4),(2,4),(2,4),(4,4),(3,8),(2,16)):
        array(dim, width)
    take(4*4+8)  # exchange flags and energy
    array(2, 8)
    array(3, 16)
    take(4*4)
    # Empty damped ACE followed by the active packed ACE.
    if ints(1) != (0,) or take(16) != bytes(16) or ints(10) != (0,)*10:
        raise ValueError('unexpected damped ACE')
    if ints(1) != (0,):
        raise ValueError('unexpected dense factors')
    dv, condition = struct.unpack('=dd', take(16))
    if dv != 1 or not math.isfinite(condition) or condition < 1 or ints(6) != (1,0,0,0,0,ng):
        raise ValueError(f'invalid packed metadata {dv} {condition}')
    # Every plane-wave W entry is nonzero. Compare bytes including signed zeros.
    array(1, 4, np.arange(local+1, dtype=np.int32)*ng+1)
    array(1, 4, np.tile(np.arange(1, ng+1, dtype=np.int32), local))
    array(1, 16, w.ravel(order='F'))
    array(2, 16, metric)
    return offsets


def checkpoint_trial(comm, state, root, first, w, metric):
    path = root/f'accepted-{comm.rank}.bin'
    state.checkpoint(path, False)
    error = None
    try:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).digest()
        offsets = inspect_shard(raw, comm.rank, first, w, metric)
        # Corrupt only in-memory copies, never the accepted generation.
        for index in offsets:
            damaged = bytearray(raw)
            damaged[index] ^= 1
            try:
                inspect_shard(damaged, comm.rank, first, w, metric)
            except ValueError:
                continue
            raise RuntimeError(f'undetected bit change at {index}')
    except Exception as exc:
        error = str(exc)
    errors = comm.allgather(error)
    if any(e is not None for e in errors):
        raise RuntimeError(f'checkpoint inspection failed {errors}')
    # A single overlong component passes the path length gate but fails native OPEN.
    failed = root/(('x' * (os.pathconf(root, 'PC_NAME_MAX')+1)) if comm.rank == 3
                   else f'incomplete-{comm.rank}.bin')
    rejected = False
    try:
        state.checkpoint(failed, False)
    except RuntimeFailure:
        rejected = state.failed
    if not all(comm.allgather(rejected)):
        raise RuntimeError('save failure not agreed')
    blocked = False
    retry = root/f'retry-{comm.rank}.bin'
    try:
        state.checkpoint(retry, False)
    except InputError:
        blocked = True
    intact = (blocked and not retry.exists() and hashlib.sha256(path.read_bytes()).digest() == digest
              and (comm.rank == 3 or failed.stat().st_size == 0))
    if not all(comm.allgather(intact)):
        raise RuntimeError('failed save damaged previous files or permitted reuse')
    if not comm.rank:
        print('PASS checkpoint ownership, offsets, rows, W and metric bits, five bit flips, failure and protection', flush=True)


def exchange_strengths(modes, ng):
    q2 = (2*np.pi/12)**2 * np.sum((modes[:, None] - modes)**2, axis=2)
    omega = .11
    spectrum = np.full_like(q2, np.pi/omega**2)
    positive = q2 > 0
    spectrum[positive] = -4*np.pi*np.expm1(-q2[positive]/(4*omega**2))/q2[positive]
    return spectrum.sum(axis=1)/ng


def check_exchange(comm, state, no, counts, checkpoint_root, *, snapshot=None, modes=None):
    """Independent plane-wave reference for unscaled exchange on the occupied space."""
    ng, local = 12**3, counts[comm.rank]
    if snapshot is not None:
        start, u, w, m, y = snapshot
    else:
        first = ct.c_int()
        read = state.lib.sp_fast_hse_gamma_local_columns
        array = np.ctypeslib.ndpointer(dtype=np.complex128, flags='F_CONTIGUOUS')
        read.argtypes = [ct.c_int]*3 + [ct.POINTER(ct.c_int)] + [array]*4
        read.restype = ct.c_int
        u, w, y = (np.empty((ng, local), dtype=np.complex128, order="F") for _ in range(3))
        m = np.empty((no, no), dtype=np.complex128, order='F')
        code = state._call(read, ng, no, local, ct.byref(first), u, w, m, y)
        if any(comm.allgather(code)):
            raise RuntimeError('Gamma column inspection failed')
        start = first.value
    starts = comm.allgather(start - 1)
    if starts != np.cumsum([0] + counts[:-1]).tolist():
        raise RuntimeError('overlap, gap or misordered orbital ownership')
    if not comm.rank:
        print('orbital counts', counts, 'starts (zero based)', starts, flush=True)
    if len(set(comm.allgather(m.tobytes()))) != 1:
        raise RuntimeError('metric replicas differ')

    # Unit grid volume. Each pair density has exactly one Fourier coefficient.
    if modes is None:
        modes = wave_numbers(no)
    strengths = exchange_strengths(modes, ng)
    owned = slice(start - 1, start - 1 + local)
    phase = np.indices((12,)*3).reshape(3, ng, order='F').T @ modes[owned].T
    source = np.exp(2j*np.pi/12*phase)/np.sqrt(ng)
    direct = -strengths[owned]*source
    norm = np.linalg.norm
    inverse = np.diag(1/strengths)
    def relative(actual, reference):
        return np.max(norm(actual-reference, axis=0)/norm(reference, axis=0))

    errors = [relative(u, source), relative(w, direct),
              norm(m @ m.conj().T-inverse)/norm(inverse),
              relative(y, direct), relative(y, w), np.max(np.abs(y-direct))]
    # Pairing restarts at each owner. Report both lanes and the odd tail separately.
    by_rank = comm.allgather(norm(y-direct, axis=0)/norm(direct, axis=0))
    if not comm.rank:
        groups = {'first': [], 'second': [], 'tail': []}
        for columns in by_rank:
            stop = len(columns) - len(columns)%2
            groups['first'].extend(columns[:stop:2])
            groups['second'].extend(columns[1:stop:2])
            groups['tail'].extend(columns[stop:])
        print('panel relative (count, maximum)',
              {key: (len(v), float(max(v)) if v else None) for key, v in groups.items()}, flush=True)
    worst = np.max(comm.allgather(errors), axis=0)
    if not comm.rank:
        print('max errors (source, W relative, inverse relative, action relative, '
              'action vs W relative, absolute element)', worst.tolist(), flush=True)
    if checkpoint_root is not None:
        checkpoint_trial(comm, state, checkpoint_root, start, w, m)
    return bool(np.isfinite(worst).all() and np.max(worst) < 1e-12)


def main():
    comm = MPI.COMM_WORLD
    if comm.size != 16:
        raise ValueError('requires 16 ranks')
    checkpoint = sys.argv[-1] == '--checkpoint'
    args = sys.argv[1:-1] if checkpoint else sys.argv[1:]
    record, directory, mode = args[:3]
    no = int(args[3]) if len(args) == 4 else 16
    if no not in (16, 18, 24, 48, 56, 64, 72) or len(args) > 4:
        raise ValueError('unsupported synthetic orbital count')
    root = Path(directory).resolve()
    if not comm.rank:
        if any(root.iterdir()):
            raise ValueError('empty scratch directory required')
        fixture(root/'bundle', no)
    comm.Barrier()
    layout = (1,16,1,1,1)
    engine = NativeFastHSEBackend(Path(record), root, decomposition=layout, execution_mode=mode)
    context = SimpleNamespace(solver_comm=comm, point_ids=(0,))
    initial = FastHSEMaterialProvider(root/'bundle', max_steps=3).prepare(context)
    state = engine.create_state(initial, 0, .01, context)
    try:
        first = resources(state.lib)
        snapshots = comm.allgather(first)
        if not comm.rank:
            print('Gamma resources (status, fields), rank counts:',
                  {x: snapshots.count(x) for x in set(snapshots)}, flush=True)
        # initialization_rt -> exchange_correlation -> exx_refresh, before step 1.
        ng = 12**3
        counts = [v[13] for code, v in snapshots]
        base, remainder = divmod(no, comm.size)
        if sorted(counts) != [base]*(comm.size-remainder) + [base+1]*remainder:
            raise RuntimeError(f'unexpected column distribution {counts}')
        local = counts[comm.rank]
        expected = (0, (
            1, 1,                       # admitted, native owner enabled
            ng, 1, 1, 1,                # grid, k, q, phase/kernel/work allocated
            1, 1, 0,                    # forward/backward plans, pair FFT counter
            1, 1, 0,                    # ready, packed, replicated metric
            ng, local, ng*local, no, no,          # rows, local columns, stored values, metric shape
            ng, local, 1,               # cached source shape
        ))
        accurate = check_exchange(comm, state, no, counts, root if checkpoint else None)
        ok = (accurate and first == expected and resources(state.lib) == first
              and state.initialized and state.steps == 0 and state.checkpoint_orbital_repartition
              and state.checkpoint_decomposition == layout and np.isfinite(state.initial_current).all())
        results = comm.allgather((bool(ok), state.initial_current.tobytes()))
    finally:
        state.close()
    if not all(comm.allgather(state.closed and resources(state.lib) == (1, (0,) * 20))) or not all(r[0] for r in results) or len(set(results)) != 1:
        raise RuntimeError('Gamma initialization or close mismatch')
    if not comm.rank:
        print('PASS Gamma HSE06 factor off', mode, no, layout, engine.sha256, results[0][1].hex(), flush=True)


if __name__ == '__main__':
    main()
