"""Run with a fresh prepare_fast_hse_symmetry_fixture.py --group full bundle.
mpirun -np 2 python tools/test_hse_endpoint_donors.py BUILD BUNDLE NEW_ROOT save
# Repeat with MODE = rank-A, rank-J, direct in independent two-rank jobs.
mpirun -np 2 python tools/test_hse_endpoint_donors.py BUILD BUNDLE NEW_ROOT MODE
mpirun -np 1 python tools/test_hse_endpoint_donors.py BUILD BUNDLE NEW_ROOT check
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np


def variants(shard):
    # For this synthetic native V3 fixture Ac_ext and Ac_tot contain the same
    # nonzero sample at t=1, with Ac_ind between them. Check layout before edits.
    raw = shard.read_bytes()
    if not raw.startswith(b'SALMONPY_FAST_HSE_RT_V3'):
        raise ValueError('unexpected checkpoint schema')
    head = struct.pack('=5i', 1, 1, 0, 3, 5)
    sample = struct.pack('=3d', 0., 0., 1e-5)
    hits = [i for i in range(len(raw)) if raw.startswith(head,i)
            and raw.startswith(sample,i+len(head)+24)]
    if len(hits) != 2 or hits[1]-hits[0] != 2*(len(head)+6*24):
        raise ValueError(f'unexpected Ac_tot layout {hits}')
    ext,i = hits
    fields = raw.index(b'SALMONPY_HSE_NUMERIC_') - 128
    if raw[fields:fields+48] != sample*2:
        raise ValueError('unexpected vector potential layout')
    offsets = (ext+44,i+44,fields,fields+24)
    for name,pos in zip(('Ac_ext','Ac_tot','vec_Ac','vec_Ac_ext'),offsets):
        yield name,raw[:pos]+struct.pack('=d',.02)+raw[pos+8:]
    yield 'missing_ext',raw[:ext]+struct.pack('=i',0)+raw[ext+164:]
    # Keep all four copies consistent to isolate symmetry and rank checks.
    for name,v in [('transverse',(.02,0.,1e-5)),('finite',(0.,0.,2e-5))]:
        changed = bytearray(raw)
        for pos in offsets:
            struct.pack_into('=3d',changed,pos,*v)
        yield name,bytes(changed)
    z = i+len(head)+24+16
    for kind,value in [('nan',np.nan),('inf',np.inf)]:
        yield kind,raw[:z]+struct.pack('=d',value)+raw[z+8:]
    yield 'missing',raw[:i]+struct.pack('=i',0)+raw[i+len(head)+6*24:]
    yield 'short',raw[:i]+struct.pack('=5i',1,1,0,3,0)+raw[i+len(head):i+len(head)+24]+raw[i+len(head)+6*24:]


def main():
    from mpi4py import MPI
    from salmonpy._native_checkpoint import NativeRestoreCandidate
    from salmonpy.errors import RuntimeFailure
    from salmonpy.fast_hse import FastHSEMaterialProvider
    from salmonpy.fast_hse_mpi import NativeFastHSEBackend
    parser = argparse.ArgumentParser()
    for key in ('build','bundle','root'):
        parser.add_argument(key,type=Path)
    parser.add_argument('mode',choices=('save','check','rank-A','rank-J','direct'))
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    saving = args.mode == 'save'
    if comm.size != (1 if args.mode == 'check' else 2):
        raise ValueError('use two writers and one reader')
    fixture = json.loads((args.bundle/'fixture.json').read_text(encoding='utf-8'))
    if fixture['group'] != 'full' or not fixture['scope'].startswith('synthetic'):
        raise ValueError('expected synthetic full-k bundle')
    for name,digest in fixture['files'].items():
        if hashlib.sha256((args.bundle/name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    root = args.root.resolve()
    work = root/args.mode
    work.mkdir(parents=True,exist_ok=True)
    context = SimpleNamespace(solver_comm=comm,point_ids=(0,))
    provider = FastHSEMaterialProvider(args.bundle,max_steps=4)
    state = NativeFastHSEBackend(args.build,work,execution_mode='checked').create_state(
        provider.prepare(context),0,.001,context)
    try:
        first,second = (root/f'writer-{r}.bin' for r in range(2))
        if saving:
            state.step(np.array([0.,0.,1e-5]))
            state.checkpoint((first,second)[comm.rank],False)
            np.save(root/f'j-{comm.rank}.npy',state.current)
            return
        J = np.load(root/'j-0.npy')
        np.testing.assert_array_equal(J,np.load(root/'j-1.npy'))
        if args.mode != 'check':
            path = (first, second)[comm.rank]
            if args.mode == 'direct':
                state.checkpoint(path,True)
                np.testing.assert_array_equal(state.A,[0.,0.,1e-5])
                np.testing.assert_array_equal(state.current,J)
                return
            if args.mode == 'rank-J':
                raw = second.read_bytes()
                sample = (-J).astype('=f8').tobytes()
                header = struct.pack('=5i',1,1,0,3,5)
                pos = raw.find(sample)
                if raw.count(sample) != 1 or raw[pos-44:pos-24] != header:
                    raise ValueError('unexpected synthetic current layout')
            if comm.rank == 1:
                path = work/'changed.bin'
                if args.mode == 'rank-A':
                    path.write_bytes(dict(variants(second))['finite'])
                else:
                    path.write_bytes(raw[:pos+16]+struct.pack('=d',.125)+raw[pos+24:])
            try:
                state.checkpoint(path,True)
            except RuntimeFailure as exc:
                rejected = 'native checkpoint failed' in str(exc) and state.failed and state.steps == 0
            else:
                rejected = False
            if not all(comm.allgather(rejected)):
                raise RuntimeError('inconsistent endpoint not rejected by every rank')
            print(args.mode,'rejected',comm.rank)
            return
        before = work/'before.bin'
        state.checkpoint(before,False)
        def stage(name,donor):
            index = work/(name+'.txt')
            index.write_text(f'2 2 1 1 1 1\n{first}\n{donor}\n', encoding='utf-8')
            return NativeRestoreCandidate(state,'sp_fast_hse_repartition_checkpoint',index,
                                           expected_endpoint=(1,[0.,0.,1e-5],J))
        for name,payload in variants(second):
            donor = work/(name+'.bin')
            donor.write_bytes(payload)
            candidate = stage(name,donor)
            try:
                candidate.stage()
            except RuntimeFailure as error:
                if 'native candidate stage rejected' not in str(error):
                    raise
            else:
                raise RuntimeError(f'{name} accepted')
            finally:
                candidate.discard()
            after = work/(name+'-after.bin')
            state.checkpoint(after,False)
            if before.read_bytes()!=after.read_bytes():
                raise RuntimeError(f'{name} changed live state')
            print(name,'rejected, live bytes unchanged')
        candidate = stage('good',second)
        candidate.stage()
        candidate.publish()
        print('valid donors accepted')
    finally:
        state.close()


if __name__ == '__main__':
    main()
