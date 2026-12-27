"""Synthetic initialization and private Taylor probes: mpirun -np 16 python -B -m mpi4py tools/check_soc_hse_init_mpi.py BUILD_JSON NEW_DIR NI_SOC_UPF MODE [--verify-ace|--verify-taylor|--verify-taylor-fatal]"""
from pathlib import Path
import shutil
import struct
import sys
from types import SimpleNamespace

from mpi4py import MPI
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy.fast_hse import FastHSEMaterialProvider
from salmonpy.fast_hse_mpi import NativeFastHSEBackend
from salmonpy.errors import InputError


def frame(data):
    n = struct.pack('=i', len(data))
    return n + data + n


def fixture(root, pseudo, paired=False):
    root.mkdir()
    base = root/'bundle'
    data = base/'data_for_restart'
    data.mkdir(parents=True)
    shutil.copyfile(pseudo, base/'pseudo1.upf')
    (data/'info.bin').write_bytes(b''.join(frame(struct.pack('=i', n)) for n in (18,18,0,1,0)))
    (data/'occupation.bin').write_bytes(frame(np.ones((2,18,18)).tobytes()))
    x,y,z = np.indices((8,8,8))
    with (data/'wfn.bin').open('xb') as stream:
        for k in range(18):
            for column in range(18):
                twin = paired and column == 1
                b = 0 if twin else column
                phase = x*(b%3-1)+y*((b//3)%3-1)+z*(b//9)
                wave = np.exp(2j*np.pi*phase/8)/32
                stream.write(wave.tobytes(order='F'))
                stream.write((wave*np.exp(1j*(k+b))*(-1 if twin else 1)).tobytes(order='F'))
    (base/'rt.inp').write_text("""&calculation theory='tddft_response' /
&control directory_read_data='./data_for_restart/' /
&analysis out_rt_energy_step=1 /
&system spin='noncollinear', yn_spinorbit='y', yn_periodic='y', al=3*8, natom=1, nelem=1, nstate=18, nelec=18 /
&functional xc='hse06', exx_factor_mode='off' /
&propagation propagator='hse_taylor4' /
&emfield trans_longi='tr', ae_shape1='impulse', e_impulse=0 /
&kgrid num_kgrid=3,3,2 /
&rgrid num_rgrid=3*8 /
&pseudo file_pseudo(1)='pseudo1.upf', izatom(1)=28, lloc_ps(1)=2 /
&atomic_red_coor
 'Ni' 0 0 0 1
/
""", encoding='utf-8')


if __name__ == '__main__':
    comm = MPI.COMM_WORLD
    if not __debug__ or comm.size != 16:
        raise RuntimeError('requires 16 ranks and assertions')
    record, folder, pseudo, mode = sys.argv[1:5]
    assert sys.argv[5:] in ([], ["--verify-ace"], ["--verify-taylor"], ["--verify-taylor-fatal"])
    verify_ace = bool(sys.argv[5:])
    root = Path(folder)
    if not comm.rank:
        fixture(root, pseudo, verify_ace)
    comm.Barrier()
    ctx = SimpleNamespace(solver_comm=comm, point_ids=(0,))
    engine = NativeFastHSEBackend(record, root, decomposition=(16,1,1,1,1), execution_mode=mode)
    # Every rejection must precede the copy and native attachment.
    inp = root/'bundle'/'rt.inp'
    original = inp.read_text(encoding='utf-8')
    for before, after in [
            ("'off'", "'learned'"), ("'off'", "'off', exx_kpoint_backend='gpu'"),
            ("'off'", "'off', exx_local_backend='gpu'"),
            ("'off'", "'off', hse_q_reduction=1,1,2"),
            ('3,3,2','1,1,1'), ('3,3,2','2,2,2'),
            ('nstate=18','nstate=19'), ('nelec=18','nelec=18,temperature_k=300'),
            ("'hse_taylor4'","'hse_ptcn'"), ("yn_spinorbit='y'","yn_spinorbit='n'"),
            ('nelec=18','nelec=18,temperature=0'), ('&control ', '&control checkpoint_interval=5, ')]:
        if not comm.rank:
            assert before in original
            inp.write_text(original.replace(before,after),encoding='utf-8')
        comm.Barrier()
        bad = FastHSEMaterialProvider(root/'bundle', max_steps=3).prepare(ctx)
        try:
            engine.create_state(bad, 0, .01, ctx)
        except InputError as exc:
            rejected = 'SOC HSE06' in str(exc) or 'full-q' in str(exc)
        else:
            rejected = False
        assert all(comm.allgather(rejected)), after
    if not comm.rank:
        assert list(root.iterdir())==[root/'bundle']
        inp.write_text(original,encoding='utf-8')
    comm.Barrier()
    initial = FastHSEMaterialProvider(root/'bundle', max_steps=3).prepare(ctx)
    for layout in ((8,2,1,1,1),(1,16,1,1,1),(1,1,4,2,2)):
        other = NativeFastHSEBackend(record, root, decomposition=layout, execution_mode=mode)
        try:
            other.create_state(initial, 0, .01, ctx)
        except InputError as exc:
            rejected = 'group size' in str(exc) or 'k-only' in str(exc)
        else:
            rejected = False
        assert all(comm.allgather(rejected)), layout
    occ = root/'bundle'/'data_for_restart'/'occupation.bin'
    if not comm.rank:
        good = occ.read_bytes()
        occ.write_bytes(good[:-12]+struct.pack('=d', .5)+good[-4:])
    comm.Barrier()
    bad = FastHSEMaterialProvider(root/'bundle', max_steps=3).prepare(ctx)
    try:
        engine.create_state(bad, 0, .01, ctx)
    except InputError as exc:
        rejected = 'unit occupations' in str(exc)
    else:
        rejected = False
    assert all(comm.allgather(rejected))
    if not comm.rank:
        occ.write_bytes(good)
        assert list(root.iterdir())==[root/'bundle']
        print('PASS 16 unsupported cases before attachment', flush=True)
    comm.Barrier()
    state = engine.create_state(initial, 0, .01, ctx)
    try:
        assert not state.checkpoint_modes and state.soc_initial_only
        assert state.steps == 0
        if sys.argv[5:] and sys.argv[5].startswith('--verify-taylor'):
            fatal = sys.argv[5] == '--verify-taylor-fatal'
            assert not fatal or mode == 'performance'
            from soc_hse_reference import verify_taylor
            verify_taylor(state,comm,mode,fatal)
        elif verify_ace:
            from soc_hse_reference import verify
            verify(state,comm)
            assert state.steps == 0
        assert np.isfinite(state.initial_current).all()
        assert len(set(comm.allgather(state.initial_current.tobytes())))==1
        if not comm.rank:
            print('initial current',state.initial_current.tolist(),flush=True)
    finally:
        state.close()
    assert state.closed
    comm.Barrier()
    if not comm.rank:
        print('PASS SOC initialization and release',mode)
