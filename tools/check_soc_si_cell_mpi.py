"""Si two-atom SOC HSE06 GS, 4^3 k, 12^3 real grid. Initialization only.
mpirun -np 16 python -B -m mpi4py tools/check_soc_si_cell_mpi.py BUILD GS NEW_WORK MODE
"""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy.fast_hse import FastHSEMaterialProvider
from salmonpy.fast_hse_mpi import NativeFastHSEBackend


def bundle(gs, work):
    work.mkdir()
    root = work/'bundle'
    root.mkdir()
    restart = {'data_for_restart/' + f for f in
               ('atomic_coor.txt', 'atomic_vel.txt', 'info.bin', 'occupation.bin', 'wfn.bin')}
    required = restart | {'input.inp', 'Si.upf', 'Si_k.data', 'gs_status.dat'}
    verified = set()
    for manifest in ('hashes.txt', 'results.sha256'):
        for line in (gs/manifest).read_text(encoding='utf-8').splitlines():
            digest, name = line.split(None, 1)
            if name in required:
                if (gs/name).is_symlink() or hashlib.sha256((gs/name).read_bytes()).hexdigest() != digest:
                    raise ValueError(f'Invalid Si input: {name}')
                verified.add(name)
    if required - verified:
        raise ValueError(f'Missing Si digests: {sorted(required - verified)}')
    status = (gs/'gs_status.dat').read_text(encoding='utf-8').split()
    assert status[:2] == ['SALMONPY_GS_V1', '1'] and float(status[3]) < float(status[4])
    (root/'data_for_restart').mkdir()
    for name in sorted(restart):
        shutil.copyfile(gs/name, root/name)
    shutil.copyfile(gs/'Si.upf', root/'Si.upf')
    groups = [line for line in (gs/'input.inp').read_text(encoding='utf-8').splitlines()
              if not line.startswith(('&calculation','&units','&control','&scf','&parallel'))]
    (root/'rt.inp').write_text("""&calculation theory='tddft_response' /
&control directory_read_data='./data_for_restart/' /
&analysis out_rt_energy_step=1 /
&propagation propagator='hse_taylor4' /
&emfield trans_longi='tr', ae_shape1='impulse', e_impulse=0 /
""" + '\n'.join(groups)+'\n', encoding='utf-8')


def direct(u, k, mesh, reciprocal):
    # Explicit sum over occupied spinors. Fold frequencies on the 48^3 supercell.
    g = np.indices((12,12,12)).reshape(3,-1)[::-1].T
    result = np.zeros_like(u[k])
    for q, source in enumerate(u):
        # Production uses the real part of the real-space kernel. In Fourier
        # space this pairs G and -G *after* wrapping each on the discrete grid.
        # At a Nyquist face the two norms can differ for oblique cells.
        freq = g + mesh[k] - mesh[q]
        kernel = np.zeros(len(g))
        for sign in (1,-1):
            wrapped = (sign*freq + 6) % 12 - 6
            q2 = np.sum((wrapped @ reciprocal.T)**2, axis=1)
            v = np.full_like(q2, np.pi/.11**2)
            np.divide(-4*np.pi*np.expm1(-q2/(4*.11**2)), q2, out=v, where=q2!=0)
            kernel += .5*v
        pairs = np.einsum('jsr,isr->jir',source.conj(),u[k])
        spectrum = np.fft.fftn(pairs.reshape(8,8,12,12,12), axes=(-3,-2,-1))
        conv = np.fft.ifftn(spectrum*kernel.reshape(12,12,12), axes=(-3,-2,-1))
        result -= np.einsum('jsr,jir->isr',source,conv.reshape(8,8,-1))/64
    return result.reshape(8,-1)


def main():
    comm = MPI.COMM_WORLD
    if not __debug__ or comm.size != 16:
        raise RuntimeError('requires 16 ranks and assertions')
    record, directory, new, mode = sys.argv[1:]
    gs, work = Path(directory).resolve(), Path(new).resolve()
    if not comm.rank:
        bundle(gs, work)
    comm.Barrier()
    ctx = SimpleNamespace(solver_comm=comm, point_ids=(0,))
    engine = NativeFastHSEBackend(record, work, decomposition=(16,1,1,1,1), execution_mode=mode)
    initial = FastHSEMaterialProvider(work/'bundle', max_steps=1).prepare(ctx)
    state = engine.create_state(initial, 0, .01, ctx)
    try:
        assert state.soc_initial_only and state.steps == 0
        get = state.lib.sp_fast_hse_soc_columns_v1
        get.argtypes = [ct.c_int]*3 + [ct.c_void_p]*6
        get.restype = ct.c_int
        span = np.zeros(2, np.int32)
        kv, energy = np.empty((4,3)), np.empty(1)
        src, b, y = [np.empty((4,8,3456),complex) for _ in range(3)]
        args = [a.ctypes.data for a in (span,kv,energy,src,b,y)]
        assert get(3456,8,4,*args)==0
        first, count = map(int,span)
        assert (first,count)==(1+4*comm.rank,4)
        cell = 5.13*(np.ones((3,3))-np.eye(3))
        dv = np.linalg.det(cell)/1728
        reciprocal = 2*np.pi*np.linalg.inv(cell).T
        mesh = (np.indices((4,4,4)).reshape(3,-1).T[:,::-1]-1.5)/4
        np.testing.assert_allclose(kv,mesh[first-1:first+3]@reciprocal.T,atol=1e-14,rtol=0)
        u = np.memmap(work/'bundle/data_for_restart/wfn.bin',dtype='=c16',mode='r',shape=(64,8,2,1728))
        assert src.tobytes()==u[first-1:first+3].tobytes()
        ref = np.stack([direct(u,k,mesh,reciprocal) for k in range(first-1,first+3)])
        factor = -dv*((src @ b.conj().transpose(0,2,1)) @ b)
        expected = comm.allreduce(float(.125*dv*np.vdot(src,ref).real/64))
        def relative(a):
            return float(np.max(np.abs(a-ref))/np.max(np.abs(ref)))
        errors = [relative(y),relative(factor),float(abs(energy[0]/expected-1))]
        assert np.isfinite(errors).all() and max(errors)<1e-10, errors
        assert len(set(comm.allgather(energy.tobytes())))==1
        hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in (src,b,y,energy,state.initial_current)]
        rows = comm.gather((errors,hashes))
    finally:
        state.close()
    assert state.closed
    comm.Barrier()
    if not comm.rank:
        print('SI_REPORT',json.dumps(dict(energy=float(energy[0]),reference=expected,
              errors=np.max([a for a,_ in rows],axis=0).tolist(), hashes=[b for _,b in rows])),flush=True)


if __name__=='__main__':
    main()
