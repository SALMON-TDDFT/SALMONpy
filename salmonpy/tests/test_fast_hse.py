"""Protocol/lifecycle tests with an executable mock, not a physics validation."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from salmonpy.errors import InputError, RuntimeFailure
from salmonpy.fast_hse import FastHSEMaterialProvider, FastHSEResponseBackend


@unittest.skipUnless(os.name == 'posix', 'worker requires POSIX')
class FastHSEProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bundle = self.root / 'initial'
        (self.bundle / 'data_for_restart').mkdir(parents=True)
        for name in ('info.bin', 'occupation.bin', 'wfn.bin'):
            (self.bundle / 'data_for_restart' / name).write_bytes(b'fixture')
        self.text = ("&calculation theory='tddft_response'/\n&functional xc='hse06'/\n"
                     "&propagation propagator='hse_taylor4', n_hamil=4/\n&tgrid dt=.1,nt=99/\n")
        (self.bundle / 'rt.inp').write_text(self.text, encoding='utf-8')
        self.executable = self.root / 'worker'
        self.executable.write_text('#!' + sys.executable + '\n' + '''
import os, sys, time
from pathlib import Path
Path('pid').write_text(str(os.getpid()), encoding='utf-8')
step = 0
endpoint = '0 0 0'
print('ordinary native output ignored by protocol', flush=True)
print('SALMONPY_HSE_READY 0 1 2 3', flush=True)
for line in sys.stdin:
    command, _, data = line.strip().partition(' ')
    if command == 'MODE_PERFORMANCE':
        print('SALMONPY_HSE_PERFORMANCE 1',flush=True)
    elif command == 'STEP':
        if Path('hang').exists():
            time.sleep(60)
        if Path('bad-response').exists():
            print('SALMONPY_HSE_STEP 999 4 5 6 7', flush=True)
            continue
        step += 1
        endpoint = data
        print('SALMONPY_HSE_STEP', step, '4 5 6 7', flush=True)
    elif command == 'SAVE':
        Path(data).write_text(str(step)+" "+endpoint, encoding='utf-8')
        print('SALMONPY_HSE_SAVED', step, flush=True)
    elif command == 'LOAD':
        step, endpoint = Path(data).read_text(encoding='utf-8').split(' ',1)
        step = int(step)
        print('SALMONPY_HSE_LOADED', step, '4 5 6', endpoint, flush=True)
    elif command == 'CLOSE':
        print('SALMONPY_HSE_CLOSED', step, flush=True)
        break
''', encoding='utf-8')
        self.executable.chmod(0o700)
        self.record = self.root / 'build.json'
        self.metadata = dict(schema='salmonpy.fast-hse-worker/1', status='built-and-audited',
                             executable=str(self.executable), origin_sha256='a' * 64,
                             sha256=hashlib.sha256(self.executable.read_bytes()).hexdigest())
        self.record.write_text(json.dumps(self.metadata), encoding='utf-8')
        self.provider = FastHSEMaterialProvider(self.bundle, max_steps=3)

    def test_pbe0_memory_input_opt_in(self):
        from salmonpy.fast_hse import _input_text
        text=self.text.replace("xc='hse06'","xc='pbe0',pbe0_rsh_file='material.rsh'")
        with self.assertRaises(InputError):_input_text(text)
        groups,propagator=_input_text(text,allow_pbe0=True)
        self.assertEqual(propagator,'hse_taylor4')
        for bad in (text.replace("'material.rsh'","'../escape.rsh'"),
                    text.replace('hse_taylor4','hse_ptcn')):
            with self.assertRaises(InputError):_input_text(bad,allow_pbe0=True)

    def test_pbe0_provider_and_rsh_assets_for_mpi(self):
        (self.bundle / 'data_for_restart/hybrid_gs.bin').write_bytes(b'fixture; numerical metadata is checked by Fortran')
        for screened in (False, True):
            with self.subTest(screened=screened):
                functional = "xc='pbe0'"
                if screened:
                    functional += ",pbe0_rsh_file='material.rsh'"
                    (self.bundle / 'material.rsh').write_text(
                        'SALMON_RSH_LITERATURE_V1\nSkone-Govoni-Galli-PRB93-235106-2016-TableI\nSi\nerfc-fit\nEND_RSH_PARAMETERS\n', encoding='utf-8')
                (self.bundle / 'rt.inp').write_text(self.text.replace("xc='hse06'", functional), encoding='utf-8')
                provider = FastHSEMaterialProvider(self.bundle, max_steps=3)
                self.assertEqual(provider.initial.propagator, 'hse_taylor4')
                backend = FastHSEResponseBackend(self.record, self.root)
                before = set(self.root.glob('fast-hse-*'))
                with self.assertRaises(InputError):
                    backend.create_state(provider.initial, 7, .01, None)
                self.assertEqual(set(self.root.glob('fast-hse-*')), before)
                if screened:
                    (self.bundle / 'material.rsh').unlink()
                    with self.assertRaises(InputError):
                        FastHSEMaterialProvider(self.bundle)

    def state(self, *, timeout=2., context=None, **kwargs):
        backend = FastHSEResponseBackend(self.record, self.root, timeout=timeout, **kwargs)
        state = backend.create_state(self.provider.prepare(context), 7, .01, context)
        self.addCleanup(state.close)
        return state

    def test_performance_mode_handshake_and_restore(self):
        s=self.state(execution_mode='performance')
        self.assertEqual(s.execution_mode,'performance')
        with self.assertRaises(AttributeError):s.execution_mode='checked'
        np.testing.assert_array_equal(s.advance([99,99,99],[.1,.2,.3]),[4,5,6])
        path=self.root/'performance-state.bin';s.checkpoint(path,False)
        s.close();fresh=self.state(execution_mode='performance');fresh.checkpoint(path,True)
        self.assertEqual(fresh.execution_mode,'performance');self.assertEqual(fresh.steps,1)
        np.testing.assert_array_equal(fresh.A,[.1,.2,.3]);np.testing.assert_array_equal(fresh.step([0,0,0]),[4,5,6])

    def test_current_endpoint_and_capacity(self):
        state = self.state(execution_mode='checked')
        self.assertEqual(state.time, 0.)
        np.testing.assert_array_equal(state.initial_current, [1, 2, 3])
        old = np.zeros(3); new = np.array([.1, .2, .3])
        np.testing.assert_array_equal(state.advance(old, new), [4, 5, 6])
        self.assertEqual(state.energy, 7.)
        np.testing.assert_array_equal(old, [0, 0, 0])
        new[:] = 9
        np.testing.assert_array_equal(state.A, [.1, .2, .3])
        with self.assertRaises(InputError):
            state.advance([0, 0, 0], [1, 2, 3])
        self.assertEqual(state.steps, 1)
        self.assertEqual(state.time, .01)
        np.testing.assert_array_equal(state.current, [4, 5, 6])
        state.step([0, 0, 0]); state.step([0, 0, 0])
        with self.assertRaises(InputError):
            state.step([0, 0, 0])
        self.assertEqual(state.steps, 3)
        self.assertIn("propagator='hse_taylor4', n_hamil=4", (state.work / 'inputfile').read_text(encoding='utf-8'))
        self.assertIn('nt=3', (state.work / 'inputfile').read_text(encoding='utf-8'))

    def test_direct_checkpoint_and_cleanup(self):
        first = self.state(); first.step([.1, .2, .3])
        checkpoint = self.root / 'state with spaces.bin'
        first.checkpoint(checkpoint, False)
        with self.assertRaises(InputError):
            first.checkpoint(checkpoint, True)
        first.close(); first.close()
        self.assertIsNotNone(first._process.poll())
        self.assertFalse(first._reader.is_alive())
        fresh = self.state(); fresh.checkpoint(checkpoint, True)
        self.assertEqual(fresh.checkpoint_protocol, 'salmonpy.direct-state/1')
        self.assertEqual(fresh.steps, 1)
        self.assertEqual(fresh.time, .01)
        np.testing.assert_array_equal(fresh.current, [4, 5, 6])
        np.testing.assert_array_equal(fresh.initial_current, [1, 2, 3])
        np.testing.assert_array_equal(fresh.A,[.1,.2,.3])
        fresh.step([0, 0, 0]); self.assertEqual(fresh.steps, 2)

    def test_missing_or_nonfinite_restored_endpoint_is_fatal(self):
        path = self.root/'incomplete.bin'
        for content in ('1 ', '1 0 nan 1', '1 inf 0 0'):
            path.write_text(content, encoding='utf-8')
            fresh = self.state()
            with self.assertRaises(RuntimeFailure):
                fresh.checkpoint(path,True)
            self.assertTrue(fresh._failed)

    def test_worker_endpoint_mismatch_blocks_next_step(self):
        from salmonpy._coupled_checkpoint import _check_restored_worker
        fresh = self.state()
        path = self.root/'endpoint.bin'
        path.write_text('1 0 0 .125', encoding='utf-8')
        fresh.checkpoint(path,True)
        with self.assertRaisesRegex(ValueError,'A/c'):
            _check_restored_worker(fresh,1,dict(A=[0.,0.,.25],current=[4.,5.,6.]))
        np.testing.assert_array_equal(fresh.A,[0.,0.,.125])
        with self.assertRaises(InputError):
            fresh.step([0.,0.,0.])

    def test_timeout_and_protocol_failure_invalidate_and_reap(self):
        for marker, timeout in [('hang', .3), ('bad-response', 2.)]:
            with self.subTest(marker=marker):
                # Exercise the injected step timeout, not interpreter startup.
                state = self.state(timeout=2.)
                state._timeout = timeout
                (state.work / marker).touch()
                with self.assertRaises(RuntimeFailure):
                    state.step([0, 0, 0])
                self.assertTrue(state.closed)
                self.assertIsNotNone(state._process.poll())
                self.assertFalse(state._reader.is_alive())
                self.assertEqual(state.steps, 0)
                with self.assertRaises(InputError):
                    state.step([0, 0, 0])

    def test_hashes_bundle_and_paths(self):
        changed = dict(self.metadata, sha256='0' * 64)
        self.record.write_text(json.dumps(changed), encoding='utf-8')
        with self.assertRaises(InputError):
            FastHSEResponseBackend(self.record, self.root)
        self.record.write_text(json.dumps(self.metadata), encoding='utf-8')
        backend = FastHSEResponseBackend(self.record, self.root)
        self.executable.write_text(self.executable.read_text(encoding='utf-8') + '\n# changed\n', encoding='utf-8')
        with self.assertRaises(InputError):
            backend.create_state(self.provider.prepare(None), 0, .01, None)
        with self.assertRaises(InputError):
            FastHSEMaterialProvider(self.bundle, '../rt.inp')
        (self.bundle / 'link').symlink_to(self.bundle / 'rt.inp')
        with self.assertRaises(InputError):
            self.provider.prepare(None)
        (self.bundle / 'link').unlink()
        (self.bundle / 'data_for_restart' / 'wfn.bin').write_bytes(b'changed')
        with self.assertRaises(InputError):
            self.provider.prepare(None)

    def test_nested_work_root_preserves_bundle(self):
        from salmonpy.embedded_tddft import _manifest
        nested = self.bundle / 'work'
        nested.mkdir()
        provider = FastHSEMaterialProvider(self.bundle, max_steps=3)
        before = _manifest(self.bundle)
        directories = tuple(sorted(p.relative_to(self.bundle) for p in self.bundle.rglob('*')))
        for work_root in (self.bundle, nested):
            backend = FastHSEResponseBackend(self.record, work_root)
            with self.assertRaisesRegex(InputError, 'outside the initial bundle'):
                backend.create_state(provider.prepare(None), 0, .01, None)
            self.assertEqual(_manifest(self.bundle), before)
            self.assertEqual(tuple(sorted(p.relative_to(self.bundle) for p in self.bundle.rglob('*'))), directories)

    def test_profiles_and_rank_contract(self):
        for text in [self.text.replace("theory='tddft_response'", "theory='dft'"),
                     self.text.replace("propagator='hse_taylor4'", "propagator='middlepoint'"),
                     self.text + "&pseudo file_pseudo(1)='../external.upf'/\n"]:
            (self.bundle / 'rt.inp').write_text(text, encoding='utf-8')
            with self.assertRaises(InputError):
                FastHSEMaterialProvider(self.bundle)
        (self.bundle / 'rt.inp').write_text(self.text, encoding='utf-8')
        context = SimpleNamespace(solver_comm=SimpleNamespace(size=2))
        with self.assertRaises(InputError):
            self.state(context=context)

    def test_atomic_units_and_external_A_only(self):
        for extra in ("&units unit_system='A_eV_fs'/", "&emfield ae_shape1='Acos2'/",
                      "&emfield ae_shape1='impulse',e_impulse=.01/", "&emfield trans_longi='lo'/"):
            (self.bundle/'rt.inp').write_text(self.text+extra+'\n', encoding='utf-8')
            with self.assertRaises(InputError):
                FastHSEMaterialProvider(self.bundle,max_steps=3)
        (self.bundle/'rt.inp').write_text(self.text+"&emfield ae_shape1='impulse',e_impulse=0d0/\n", encoding='utf-8')
        FastHSEMaterialProvider(self.bundle,max_steps=3)


if __name__ == '__main__':
    unittest.main()
