"""Synthetic receiver side of check_ace_transfer_mpi.py, run after donor generation."""
import ctypes as c
from pathlib import Path
import sys
from types import SimpleNamespace

from mpi4py import MPI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from salmonpy.config import _configure_cli_streams
from salmonpy._native_checkpoint import NativeRestoreCandidate, InputError, RuntimeFailure


def check_profiles(world, lib):
    from salmonpy.fast_hse_mpi import _orbital_profile, _require_orbital_protocol, _agree
    layout = (1, world.size, 1, 1, 1)
    _require_orbital_protocol(lib, layout)
    profile = lib.owner_profile
    profile.argtypes = [c.c_int]*5
    profile.restype = c.c_int
    for mesh in (1, 2):
        for xc, mode in (('hse06', 'off'), ('hse06', 'learned'), ('pbe0', 'off')):
            groups = dict(functional=f"xc='{xc}', exx_factor_mode='{mode}'",
                          system='nstate=23, nelec=46, al_vec1=8,0,0, al_vec2=0,8,0, al_vec3=0,0,8',
                          kgrid=f'num_kgrid={mesh},{mesh},{mesh}')
            try:
                _orbital_profile(groups, 'hse_taylor4', layout, False, gamma_library=lib)
                accepted = True
            except InputError as exc:
                if 'full-k' not in str(exc):
                    raise
                accepted = False
            args = mesh, world.size, xc == 'pbe0', mode == 'learned'
            native = profile(*args, 0)
            ground_profile = profile(*args, 1)
            expected = (mesh > 1 or (xc == 'hse06' and mode == 'off'), int(mesh > 1 or (xc == 'hse06' and mode == 'off')), int(xc == 'hse06'))
            votes = world.allgather((accepted, native, ground_profile))
            assert votes == [expected]*world.size, votes
            if not world.rank:
                print('PASS profiles', mesh**3, xc, mode, 'python/RT/DFT', votes[0], flush=True)


    from salmonpy.fast_hse import _input_text
    entry = lib.rt_admission
    entry.argtypes = [c.c_int]*8
    entry.restype = c.c_int
    for case in ('ok', 'old', 'shift', 'occupation', 'pbe0', 'learned', 'spatial', 'k', 'empty', 'local'):
        shift = int(case == 'shift')
        states = 15 if case == 'empty' else 23
        nelec = 2*states - int(case == 'occupation')
        pbe = case == 'pbe0'
        learned = case == 'learned'
        xc = 'pbe0' if pbe else 'hse06'
        mode = 'learned' if learned else 'off'
        k = 2 if case == 'k' else 1
        spatial = 2 if case == 'spatial' else 1
        norb = world.size//(k*spatial)
        groups, prop = _input_text(
            f"&calculation theory='tddft_response' /\n&system nstate={states},nelec={nelec} /\n"
            f"&functional xc='{xc}',exx_factor_mode='{mode}' /\n&kgrid num_kgrid=1,1,1,dk_shift={shift},0,0 /\n"
            "&propagation propagator='hse_taylor4' /\n", allow_pbe0=True)
        probe = None if case == 'old' or (case == 'local' and world.rank == 3) else lib
        error = None
        try:
            assert _orbital_profile(groups, prop, (k,norb,spatial,1,1), False, gamma_library=probe)
        except InputError as exc:
            error = str(exc)
        native = entry(norb,k,spatial,states,nelec,shift,pbe,learned)
        assert native == int(case in ('ok','old','local'))
        assert (error is None) == bool(native and probe is not None)
        try:
            _agree(world, error)
        except InputError:
            assert case != 'ok'
        else:
            assert case == 'ok' and profile(1,norb,pbe,learned,0) == 1
        if not world.rank:
            print('PASS Gamma admission', case, flush=True)


def check_gamma_creation(world, lib):
    """Run the Python constructor through work-copy and initialization agreement.
    Replace attachment and physical initialization with the audited gate fixture.
    """
    import hashlib
    import json
    import struct
    from unittest.mock import patch
    from salmonpy import fast_hse_mpi as backend
    from salmonpy.fast_hse import FastHSEMaterialProvider, _input_text
    from salmonpy._hse_geometry import _numeric, _string

    root = Path.cwd()
    record = root/'fixture-build.json'
    if not world.rank:
        binary = Path(lib._name)
        digest = hashlib.sha256(binary.read_bytes()).hexdigest()
        record.write_text(json.dumps(dict(schema='salmonpy.fast-hse-mpi/1', status='built-and-audited',
            library=str(binary), sha256=digest, origin_sha256=digest, synthetic=True)), encoding='utf-8')
    world.Barrier()
    layout = (1, world.size, 1, 1, 1)
    engine = backend.NativeFastHSEBackend(record, root, decomposition=layout, execution_mode='checked')
    assert engine.supported_group_sizes == (16,)
    context = SimpleNamespace(solver_comm=world, point_ids=(0,))

    def frame(data):
        size = struct.pack('=i',len(data))
        return size+data+size

    def initialize(state, entry, filename, dt, steps, current):
        groups, prop = _input_text((state.work/filename.decode()).read_text(encoding='utf-8'))
        parallel = groups['parallel']
        nk, no = (int(_numeric(parallel, key, integer=True)[0]) for key in ('nproc_k','nproc_ob'))
        grid = tuple(map(int,_numeric(parallel,'nproc_rgrid',3,True)))
        assert (nk,no,*grid) == layout and prop == 'hse_taylor4'
        states, nelec = (int(_numeric(groups['system'],key,integer=True)[0]) for key in ('nstate','nelec'))
        mesh = _numeric(groups['kgrid'], 'num_kgrid', 3, True)
        shift = _numeric(groups['kgrid'], 'dk_shift', 3)
        assert tuple(mesh) == (1,1,1) and not shift.any()
        xc = _string(groups['functional'], 'xc', '')
        factor = _string(groups['functional'], 'exx_factor_mode', '')
        assert (xc, factor) == ('hse06', 'off')
        assert entry(no,nk,grid[0],states,nelec,int(shift[0]),xc=='pbe0',factor=='learned') == 1
        assert lib.owner_profile(int(mesh[0]),no,xc=='pbe0',factor=='learned',0) == 1
        current.fill(0.)
        return 0

    for bad in (True,False):
        bundle = root/f'gamma-bundle-{bad}'
        if not world.rank:
            restart = bundle/'data_for_restart'
            restart.mkdir(parents=True)
            (restart/'info.bin').write_bytes(b''.join(frame(struct.pack('=i',x)) for x in (1,23,0,1,0)))
            (restart/'occupation.bin').write_bytes(frame(struct.pack('=23d', *([2.]*22+[1. if bad else 2.]))))
            (restart/'wfn.bin').write_bytes(bytes(8**3*23*16))
            (bundle/'Si_rps.dat').write_text('1 .1 0 4\n0 1\n0 0 -1\n.1 0 -1\n0 0\n.1 0\n',encoding='utf-8')
            (bundle/'rt.inp').write_text("""&calculation theory='tddft_response' /
&control directory_read_data='./data_for_restart/' /
&system yn_periodic='y', al=3*8, natom=1, nelem=1, nstate=23, nelec=46 /
&functional xc='hse06', exx_factor_mode='off' /
&propagation propagator='hse_taylor4' /
&emfield trans_longi='tr', ae_shape1='impulse', e_impulse=0 /
&kgrid num_kgrid=1,1,1 /
&rgrid num_rgrid=3*8 /
&pseudo file_pseudo(1)='Si_rps.dat', izatom(1)=14, lloc_ps(1)=0 /
&atomic_red_coor
 'Si' 0 0 0 1
/
""",encoding='utf-8')
        world.Barrier()
        initial = FastHSEMaterialProvider(bundle,max_steps=3).prepare(context)
        with patch.object(backend,'_configure'), patch.object(backend,'_initializer',return_value=lib.rt_admission), \
             patch.object(backend,'NativeParallelContext',side_effect=lambda owner,*args: SimpleNamespace(context=owner)) as attach, \
             patch.object(backend._State,'_call',initialize), patch.object(backend,'_used',False), \
             patch.object(backend.embedded,'_used',False):
            try:
                state = engine.create_state(initial,0,.01,context)
            except InputError as exc:
                assert bad and 'occupation to equal two' in str(exc), exc
                attach.assert_not_called()
            else:
                assert not bad and state.initialized and state.checkpoint_orbital_repartition
                assert state.checkpoint_decomposition == layout
        world.Barrier()
        if not world.rank:
            print('PASS Gamma state creation, invalid occupation', bad, flush=True)


def publication():
    # Exercise the exact local batch and global failure vote without restoring a solver.
    path = ROOT/'salmonpy/_coupled_checkpoint.py'
    source = path.read_text(encoding='utf-8').split('def _restore_protected(', 1)[1]
    start = source.index('    publication_error=None')
    end = source.index('    for owner,name,value in updates:', start)
    namespace = dict(NativeRestoreCandidate=NativeRestoreCandidate, RuntimeFailure=RuntimeFailure)
    exec('def publish(world,r,native):\n' + source[start:end], namespace)
    return namespace['publish']


class Owner:
    def __init__(self, operate, slot, tag, reader, scenario):
        self.args = slot, tag, reader
        self.operate = operate
        self.scenario = scenario if reader == 0 and slot == 2 else 'ok'
        self.calls = []

    def _call(self, fn, path, stage):
        self.calls.append(stage)
        fault = {(2, 'reject'): 3, (3, 'before'): 1, (3, 'after'): 2}.get((stage, self.scenario), 0)
        slot, tag, reader = self.args
        return fn(slot, stage, tag, reader, fault)

    def candidate(self):
        # Skip symbol lookup for the synthetic ABI. Use real lifecycle methods.
        item = NativeRestoreCandidate.__new__(NativeRestoreCandidate)
        item.owner, item.fn, item.path = self, self.operate, b''
        item.ready = item.finished = item.reserved = False
        return item

    def check(self, installed, pending):
        slot, tag, reader = self.args
        assert self.operate(slot, 5, tag, reader, 0) == 2*installed + pending
        assert (self._restore_candidate is not None) == pending


def run(world, publish, operate, tag, scenario):
    reader = 15-world.rank
    active = (12, 16, 7, 16, 7, 16)[tag-1]
    items = [Owner(operate, slot, tag, reader, scenario).candidate()
             for slot in range(1, 4) if reader < active]
    rejected = False
    for item in items:
        try:
            item.stage()
        except RuntimeFailure:
            assert item.owner.scenario == 'reject'
            rejected = True
    rejected_count = world.allreduce(int(rejected))
    assert rejected_count == int(scenario == 'reject')
    commit = not rejected_count and scenario != 'discard'
    assert world.allreduce(int(commit)) == 16*commit
    failed = scenario in ('before', 'after')
    runtime = SimpleNamespace(failed=False)
    if commit:
        try:
            publish(world, runtime, items)
        except RuntimeFailure as exc:
            assert failed and 'publication failed after ready vote' in str(exc)
        assert runtime.failed == failed
    assert world.allreduce(int(runtime.failed)) == 16*failed
    for slot, item in enumerate(items, 1):
        owner = item.owner
        pending = failed and reader == 0 and slot >= 2
        applied = commit and (not pending or (slot == 2 and scenario == 'after'))
        attempted = commit and not (pending and slot == 3)
        owner.check(applied, pending or not commit)
        if pending:
            assert owner._restore_candidate is item and not item.ready
            try:
                owner.candidate().stage()
            except InputError:
                pass
            else:
                raise AssertionError('owner reused')
        # Explicit teardown only after observing reservations. No implicit rollback.
        for cleanup in (False, True):
            if cleanup:
                item.discard()
                item.discard()
                owner.check(applied, False)
            if commit or cleanup:
                try:
                    item.publish()
                except InputError:
                    pass
                else:
                    raise AssertionError('republished')
        assert owner.calls == [2] + [3]*attempted + [4]*(pending or not commit)
    assert world.allreduce(len(items)) == 3*active
    if world.rank == 0:
        print('PASS publication', tag, scenario, 'active', active, 'failed', 16*failed, flush=True)


if __name__ == '__main__':
    _configure_cli_streams()
    if not __debug__ or MPI.COMM_WORLD.size != 16:
        raise RuntimeError('requires assertions and 16 ranks')
    lib = c.CDLL(sys.argv[1])
    check_profiles(MPI.COMM_WORLD, lib)
    check_gamma_creation(MPI.COMM_WORLD, lib)
    operation = lib.operate
    operation.argtypes = [c.c_int]*5
    operation.restype = c.c_int
    batch = publication()
    for layout in range(1, 7):
        for case in ('ok', 'discard', 'reject', 'before', 'after'):
            run(MPI.COMM_WORLD, batch, operation, layout, case)
