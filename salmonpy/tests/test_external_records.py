"""External GS/runtime inventory tests using synthetic saved bytes only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import unittest
from unittest.mock import patch

from salmonpy import external_gs, external_runtime
from salmonpy.exciting_live import open_exciting_transport
from salmonpy.errors import InputError
from salmonpy import research_sealing


@unittest.skipUnless(research_sealing._SUPPORTED, 'external records require POSIX no-follow storage')
class ExternalRecordsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.run = self.root/'run'; self.run.mkdir()
        self.gs = self.root/'gs'; self.gs.mkdir()
        for name, data in [('exciting', b'program'), ('libblas.dylib', b'blas'), ('abi.txt', b'LP64 Fortran ABI')]:
            (self.root/name).write_bytes(data)
        for name, data in [('STATE.OUT', b'state'), ('input.xml', b'gs input'), ('Si.xml', b'species')]:
            (self.gs/name).write_bytes(data)
            (self.run/name).write_bytes(data if name != 'input.xml' else b'rt input')
        self.runtime_manifest = self.root/'external-runtime.json'
        self.runtime_sha = external_runtime.record_runtime(self.runtime_manifest, solver='exciting', version='sodium',
            executable=self.root/'exciting', libraries={'blas': self.root/'libblas.dylib'},
            abi={'status':'observed','details':{'fortran_integer_bits':32,'blas':'LP64'}},
            abi_evidence={'probe': self.root/'abi.txt'}, dependency_status='declared')
        self.conditions = {'kgrid':[8,8,8], 'xc':'LDA_PW', 'rgkmax':6.0}
        self.gs_sha = external_gs.record_ground_state(self.gs, solver='exciting', version='sodium', material_id='Si',
            conditions=self.conditions, files={'STATE.OUT':'state','input.xml':'input','Si.xml':'species'},
            runtime_manifest_sha256=self.runtime_sha, convergence={'status':'converged','basis':'saved synthetic SCF log'})

    def test_roundtrip_and_no_permissions(self):
        runtime = external_runtime.inspect_runtime(self.runtime_manifest,self.runtime_sha)
        self.assertTrue(runtime['recorded_files_match']); self.assertTrue(runtime['host_match'])
        self.assertFalse(runtime['actual_loads_verified']); self.assertFalse(runtime['abi_compatibility_verified'])
        gs = external_gs.inspect_ground_state(self.gs,self.gs_sha,expected_conditions=self.conditions,
             expected_runtime_sha256=self.runtime_sha,expected_solver='exciting')
        self.assertTrue(gs['recorded_files_match']); self.assertTrue(gs['conditions_match']); self.assertTrue(gs['runtime_match'])
        self.assertFalse(gs['human_adopted']); self.assertFalse(gs['execution_authorized'])
        self.assertFalse(external_gs.inspect_ground_state(self.gs,self.gs_sha,expected_conditions={'xc':'PBE'})['conditions_match'])
        self.assertFalse(external_gs.inspect_ground_state(self.gs,self.gs_sha,expected_runtime_sha256='1'*64)['runtime_match'])

    def test_conditions_keep_json_types_and_reject_nested_nonstring_keys(self):
        requested = dict(self.conditions, kgrid=[8.0, 8, 8])
        self.assertFalse(external_gs.inspect_ground_state(self.gs, self.gs_sha,
                         expected_conditions=requested)['conditions_match'])
        with self.assertRaises(InputError):
            external_gs.inspect_ground_state(self.gs, self.gs_sha,
                                            expected_conditions={'nested': {1: 'different'}})
        with self.assertRaises(InputError):
            external_gs.inspect_ground_state(self.gs, self.gs_sha,
                                            expected_conditions={'nested': [float('nan')]})

    def test_changed_missing_and_wrong_manifest(self):
        (self.root/'libblas.dylib').write_bytes(b'changed')
        (self.gs/'STATE.OUT').unlink()
        runtime=external_runtime.inspect_runtime(self.runtime_manifest,self.runtime_sha)
        self.assertFalse(runtime['recorded_files_match']); self.assertIn('mismatch',[f['status'] for f in runtime['files']])
        gs=external_gs.inspect_ground_state(self.gs,self.gs_sha)
        self.assertFalse(gs['recorded_files_match']); self.assertIn('unreadable',[f['status'] for f in gs['files']])
        with self.assertRaisesRegex(InputError,'manifest SHA256 mismatch'):
            external_runtime.inspect_runtime(self.runtime_manifest,'1'*64)

    def test_unknown_abi_and_no_overwrite(self):
        path=self.root/'unknown-runtime.json'
        args=dict(solver='other',version='1',executable=self.root/'exciting',libraries={},abi={'status':'unknown','reason':'no evidence'},abi_evidence={},dependency_reason='shared cache unknown')
        sha=external_runtime.record_runtime(path,**args)
        self.assertEqual(external_runtime.inspect_runtime(path,sha)['metadata']['abi']['status'],'unknown')
        with self.assertRaises(FileExistsError): external_runtime.record_runtime(path,**args)
        with self.assertRaises(InputError): external_runtime.record_runtime(self.root/'bad.json',**dict(args,abi={'status':'observed','details':{'blas':'LP64'}}))

    def test_unsafe_gs_files_rejected(self):
        args=dict(solver='exciting',version='sodium',material_id='Si',conditions=self.conditions,
                  runtime_manifest_sha256=self.runtime_sha,convergence={'status':'unknown','basis':'no trace'})
        for files in ({'../exciting':'state','input.xml':'input'},{'STATE.OUT':'state'},{'STATE.OUT':'state','input.xml':'bad'}):
            with self.assertRaises(InputError): external_gs.record_ground_state(self.gs,files=files,**args)
        (self.gs/'alias').symlink_to(self.root/'exciting')
        with self.assertRaises(InputError): external_gs.record_ground_state(self.gs,files={'alias':'state','input.xml':'input'},**args)

    def _launch_args(self):
        def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
        return dict(executable=self.root/'exciting',executable_sha256=sha(self.root/'exciting'),directory=self.run,
                    input_sha256={p.name:sha(p) for p in self.run.iterdir()},runtime_manifest=self.runtime_manifest,
                    runtime_manifest_sha256=self.runtime_sha,gs_directory=self.gs,gs_manifest_sha256=self.gs_sha,
                    gs_conditions=self.conditions)

    def test_launch_rejects_changed_dependency_and_gs_before_process(self):
        args=self._launch_args()
        with patch('subprocess.Popen') as launch:
            (self.root/'libblas.dylib').write_bytes(b'changed')
            with self.assertRaisesRegex(InputError,'verification failed'): open_exciting_transport(**args)
            (self.root/'libblas.dylib').write_bytes(b'blas')
            with self.assertRaisesRegex(ValueError,'conditions'): open_exciting_transport(**dict(args,gs_conditions={'xc':'PBE'}))
            (self.run/'STATE.OUT').write_bytes(b'wrong state')
            with self.assertRaisesRegex(ValueError,'GS files differ'): open_exciting_transport(**self._launch_args())
            launch.assert_not_called()
        self.assertFalse((self.run/'salmonpy-aj.stdout.log').exists())

    def test_state_out_must_be_declared_as_native_state(self):
        gs = self.root/'other-gs'; gs.mkdir()
        for name in ('STATE.OUT', 'input.xml', 'Si.xml'):
            (gs/name).write_bytes((self.gs/name).read_bytes())
        (gs/'other-state').write_bytes(b'other')
        (self.run/'other-state').write_bytes(b'other')
        digest = external_gs.record_ground_state(gs, solver='exciting', version='sodium',
            material_id='Si', conditions=self.conditions, runtime_manifest_sha256=self.runtime_sha,
            files={'STATE.OUT':'species','other-state':'state','input.xml':'input'},
            convergence={'status':'converged','basis':'synthetic'})
        with patch('subprocess.Popen') as launch:
            with self.assertRaisesRegex(ValueError,'GS files differ'):
                open_exciting_transport(**dict(self._launch_args(), gs_directory=gs, gs_manifest_sha256=digest))
            launch.assert_not_called()

    def test_verified_inventories_reach_mocked_launch(self):
        with patch('subprocess.Popen',side_effect=RuntimeError('mock stop')) as launch:
            with self.assertRaisesRegex(RuntimeError,'mock stop'): open_exciting_transport(**self._launch_args())
            launch.assert_called_once()
