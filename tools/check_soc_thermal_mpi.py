"""Synthetic fixed SOC occupations. Run via mpirun -np 16 python -B -m mpi4py
tools/check_soc_thermal_mpi.py BUILD_JSON NEW_DIR NI_SOC_UPF MODE [--verify-taylor|--verify-taylor-fatal].
"""
from pathlib import Path
import sys
from types import SimpleNamespace

from mpi4py import MPI
import numpy as np

from check_soc_hse_init_mpi import (fixture, frame, FastHSEMaterialProvider,
                                   NativeFastHSEBackend, InputError)
from soc_hse_reference import verify


def main():
    comm = MPI.COMM_WORLD
    if not __debug__ or comm.size != 16:
        raise RuntimeError('requires 16 ranks and assertions')
    record, directory, pseudo, mode = sys.argv[1:5]
    assert sys.argv[5:] in ([],['--verify-taylor'],['--verify-taylor-fatal'])
    fatal = sys.argv[5:]==['--verify-taylor-fatal']
    assert not fatal or mode=='performance'
    root = Path(directory)
    base = root/'bundle'
    path = base/'data_for_restart'/'occupation.bin'
    if not comm.rank:
        fixture(root, pseudo, paired=True)
        inp = base/'rt.inp'
        text = inp.read_text(encoding='utf-8')
        inp.write_text(text.replace('nelec=18', 'nelec=16,temperature_k=300'), encoding='utf-8')
    comm.Barrier()
    ctx = SimpleNamespace(solver_comm=comm, point_ids=(0,))
    engine = NativeFastHSEBackend(record, root, decomposition=(16,1,1,1,1), execution_mode=mode)
    f = np.ones((18,18))
    # 15 full, two complementary fractions, one empty. Vary the k-resolved totals too.
    f[:,16] = (np.arange(18)%8+1)/32.
    f[:,15] = 1.-f[:,16]
    f[::2,15] -= 1./64
    f[1::2,15] += 1./64
    f[:,17] = 0.
    assert f.sum()/18 == 16
    for reason, channel, value in [('finite',0,np.nan), ('finite',1,np.inf),
                                    ('[0,1]',0,-1.e-9), ('[0,1]',1,1.00001),
                                    ('duplicate',1,.5), ('weighted',slice(None),.5),
                                    (None,None,None)]:
        if not comm.rank:
            data = np.stack((f,f))
            if reason:
                data[channel,-1,-1] = value
            path.write_bytes(frame(data.tobytes()))
        comm.Barrier()
        initial = FastHSEMaterialProvider(base, max_steps=3).prepare(ctx)
        if reason is None:
            break
        try:
            engine.create_state(initial, 0, .01, ctx)
        except InputError as exc:
            rejected = reason in str(exc)
        else:
            rejected = False
        assert all(comm.allgather(rejected)), reason
        if not comm.rank:
            assert list(root.iterdir()) == [base]
    state = engine.create_state(initial, 0, .01, ctx)
    try:
        assert state.soc_initial_only and not state.checkpoint_modes
        if sys.argv[5:]:
            from soc_hse_reference import verify_thermal_taylor
            verify_thermal_taylor(state,comm,mode,f,fatal)
        else:
            verify(state,comm,occupations=f)
        assert state.steps==0 and np.isfinite(state.initial_current).all()
        assert len(set(comm.allgather(state.initial_current.tobytes())))==1
    finally:
        state.close()
    assert state.closed
    comm.Barrier()
    if not comm.rank:
        print('PASS thermal SOC, six rejections, release',mode,state.initial_current.tolist())


if __name__=='__main__':
    main()
