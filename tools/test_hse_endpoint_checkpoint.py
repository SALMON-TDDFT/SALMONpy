"""Synthetic c2z fixture only. Run save, direct, mismatch in separate MPI jobs.

python tools/test_hse_endpoint_checkpoint.py BUILD BUNDLE NEW_ROOT save
Reuse ROOT for direct and mismatch. No GS calculation or production data.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def main():
    from mpi4py import MPI
    from salmonpy.fast_hse import FastHSEMaterialProvider
    from salmonpy.fast_hse_mpi import NativeFastHSEBackend
    from salmonpy.material_response import _StepAdapter
    from salmonpy._coupled_checkpoint import (_coupling_record, _check_material_A,
                                             _check_restored_worker, _restore_protected)
    from salmonpy.checkpointing import (AtomicRestoreError, CheckpointCapability,
                                        check_checkpoint_compatibility)
    from salmonpy.errors import InputError, RuntimeFailure
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('build','bundle','root'):
        parser.add_argument(name, type=Path)
    parser.add_argument('mode', choices=('save','direct','mismatch','missing','short','nan','inf','transverse'))
    parser.add_argument('--shared', action='store_true')
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    fixture = json.loads((args.bundle/'fixture.json').read_text(encoding='utf-8'))
    if fixture['group'] != 'c2z' or not fixture['scope'].startswith('synthetic'):
        raise ValueError('synthetic c2z fixture required')
    for name, sha in fixture['files'].items():
        if hashlib.sha256((args.bundle/name).read_bytes()).hexdigest() != sha:
            raise ValueError(name)
    root = args.root.resolve()
    if comm.rank == 0:
        if args.mode == 'save':
            root.mkdir()
        (root/args.mode).mkdir()
    comm.Barrier()
    context = SimpleNamespace(solver_comm=comm,point_ids=(0,))
    provider = FastHSEMaterialProvider(args.bundle, max_steps=4)
    backend = NativeFastHSEBackend(args.build,root/args.mode,allow_symmetry=True,
                                   shared_model=args.shared)
    initial = provider.prepare(context)
    model = backend.open_model(initial,.001,context) if args.shared else None
    state = model.new_state(0) if model is not None else backend.create_state(initial,0,.001,context)
    path = root/f'worker-{comm.rank}-point-0.bin'
    record = root/f'rank-{comm.rank}.json'
    reference = root/f'next-{comm.rank}.npz'
    raw = np.array([.02,-.03,1e-5])
    following = np.array([.04,.05,2e-5])
    adapter = _StepAdapter(state)
    try:
        if args.mode in ('missing','short','nan','inf','transverse'):
            from test_hse_endpoint_donors import variants
            damaged = root/args.mode/path.name
            damaged.write_bytes(dict(variants(path))[args.mode])
            try:
                state.checkpoint(damaged,True)
            except RuntimeFailure:
                if not state.failed:
                    raise
                print('direct invalid endpoint blocked',args.mode,comm.rank)
                return
            raise RuntimeError('invalid endpoint accepted')
        if args.mode == 'save':
            # V3 synthetic fixture: step zero has no applied impulse.
            from salmonpy._native_checkpoint import NativeRestoreCandidate
            zero = root/f'zero-{comm.rank}.bin'
            state.checkpoint(zero,False)
            blob = bytearray(zero.read_bytes())
            head = struct.pack('=5i',1,1,0,3,5)
            rows = [i+20 for i in range(len(blob)) if blob.startswith(head,i)]
            vec = blob.index(b'SALMONPY_HSE_NUMERIC_')-128
            if len(rows)!=7 or struct.unpack_from('=2i',blob,vec+120)!=(0,0):
                raise ValueError('unexpected step-zero layout')
            for pos in (rows[4],rows[6],vec,vec+24):
                struct.pack_into('=d',blob,pos+16,1e-5)
            nonzero = root/f'nonzero-{comm.rank}.bin'
            nonzero.write_bytes(blob)
            for source in (zero,nonzero):
                candidate = NativeRestoreCandidate(state,'sp_fast_hse_checkpoint',source)
                try:
                    candidate.stage()
                    if source == nonzero: raise AssertionError('nonzero initial A accepted')
                except RuntimeFailure:
                    if source == zero: raise
                finally:
                    candidate.discard()
            adapter.step(raw)
            np.testing.assert_array_equal(state.A,[0.,0.,raw[2]])
            state.checkpoint(path,False)
            response = SimpleNamespace(states={0:state},_adapters={0:adapter},_A=raw[None,:],
                context=SimpleNamespace(group=SimpleNamespace(name='material'),
                                        plan=SimpleNamespace(point_ids=(0,))),step_index=1,failed=False)
            coupled = SimpleNamespace(response=response,field=None,step_index=1,J=state.current[None,:])
            data,_ = _coupling_record(coupled,False)
            data['states']['0'] = dict(A=state.A.tolist(),current=state.current.tolist())
            data['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            record.write_text(json.dumps(data), encoding='utf-8')
            adapter.step(following)
            np.savez(reference,A=state.A,J=state.current,energy=state.energy)
            groups = [dict(name='material',ranks=list(range(comm.size)),point_ids=[0])]
            cap = CheckpointCapability('salmonpy.direct-state/1',('save','restore'),(comm.size,))
            compatibility = check_checkpoint_compatibility(None,groups,states={0:cap})
            before = root/f'before-{comm.rank}.bin'
            state.checkpoint(before,False)
            for bad in ('A','step','J',None):
                data = json.loads(record.read_text(encoding='utf-8'))
                if bad == 'J' and comm.rank == 0:
                    data['states']['0']['current'][2] += .01
                if bad == 'step' and comm.rank == 0:
                    data['step'] = 2
                if bad == 'A' and comm.rank == 0:
                    data['response_A'][0][2] = data['states']['0']['A'][2] = 3e-5
                _check_material_A(state,data,0,0)
                try:
                    _restore_protected(comm,coupled,root,data,compatibility,[])
                except AtomicRestoreError as error:
                    if not bad or 'staged HSE ' not in str(error):
                        raise
                    if state.steps != 2 or state._restore_candidate is not None:
                        raise RuntimeError('failed candidate retained')
                    np.testing.assert_array_equal(state.A,[0.,0.,following[2]])
                    after = root/f'preserved-{bad}-{comm.rank}.bin'
                    state.checkpoint(after,False)
                    if before.read_bytes() != after.read_bytes():
                        raise RuntimeError('live state changed after rejection')
                    continue
                if bad:
                    raise RuntimeError('mismatched candidate accepted')
                np.testing.assert_array_equal(response._A[0],raw)
                response._adapters[0].step(following)
        else:
            data = json.loads(record.read_text(encoding='utf-8'))
            if args.mode == 'mismatch':
                data['response_A'][0][2] = data['states']['0']['A'][2] = 3e-5
            _check_material_A(state,data,0,0)
            state.checkpoint(path,True)
            try:
                _check_restored_worker(state,data['step'],data['states']['0'])
            except ValueError:
                if args.mode != 'mismatch' or not state.failed:
                    raise
                np.testing.assert_array_equal(state.A,[0.,0.,raw[2]])
                try:
                    adapter.step(following)
                except InputError:
                    print('direct mismatch blocked',comm.rank)
                    return
                raise RuntimeError('advanced after mismatch')
            if args.mode == 'mismatch':
                raise RuntimeError('direct mismatch accepted')
            adapter.step(following)
        if hashlib.sha256(path.read_bytes()).hexdigest() != data['sha256']:
            raise RuntimeError('shard changed')
        with np.load(reference) as expected:
            for key,value in [('A',state.A),('J',state.current),('energy',state.energy)]:
                np.testing.assert_array_equal(value,expected[key])
        print(args.mode,'PASS',comm.rank,path.stat().st_size,state.steps,state.A,state.current,state.energy)
    finally:
        state.close()
        if model is not None:
            model.close()


if __name__ == '__main__':
    main()
