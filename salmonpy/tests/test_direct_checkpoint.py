"""Admission failures must precede native mutation."""
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from salmonpy._coupled_checkpoint import checkpoint, digest


class DirectCheckpointTests(unittest.TestCase):
    def world(self):
        return SimpleNamespace(rank=0, size=1, allgather=lambda x:[x], Barrier=lambda:None)

    def coupled(self):
        from salmonpy.distributed import SolverGroup
        group = SolverGroup('electronic', (0,), point_ids=(1,))
        raw=SimpleNamespace(snapshot=lambda:None)
        response=SimpleNamespace(states={1:SimpleNamespace(_raw=raw)}, failed=False,
                                 context=SimpleNamespace(group=group, plan=SimpleNamespace(point_ids=(1,))))
        return SimpleNamespace(response=response, field=None)

    def test_unsupported_backend_before_directory_creation(self):
        c=self.coupled();c.response.states={1:object()}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'checkpoint'
            with self.assertRaisesRegex(ValueError,'capability'):checkpoint(self.world(),c,path,{})
            self.assertFalse(path.exists())

    def test_incomplete_rejected_before_state_change(self):
        with tempfile.TemporaryDirectory() as d:
            c=self.coupled()
            with self.assertRaises(ValueError):checkpoint(self.world(),c,d,{},restore=True)
            self.assertFalse(c.response.failed)

    def test_changed_signature_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            coupled = self.coupled()
            (p / 'rank-0.json').write_text('{}', encoding='utf-8')
            (p / 'frames.json').write_text('[]', encoding='utf-8')
            files = {name: digest(p / name) for name in ('rank-0.json', 'frames.json')}
            for schema in ('salmonpy.native-direct/2', 'salmonpy.native-direct/3',
                           'unknown', 'salmonpy.native-direct/4'):
                (p/'complete.json').write_text(json.dumps({
                    'schema': schema, 'signature': {'old': 1}, 'ranks': 1, 'files': files}), encoding='utf-8')
                with self.subTest(schema=schema), self.assertRaisesRegex(ValueError, 'mismatch'):
                    checkpoint(self.world(), coupled, p, {'steps': 128}, restore=True)
                self.assertFalse(coupled.response.failed)

    def test_corrupted_rank_file_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);data=p/'rank-0.json';data.write_text('{}', encoding='utf-8');(p/'frames.json').write_text('[]', encoding='utf-8')
            m={'schema':'salmonpy.native-direct/4','signature':{'steps':128},'step':64,'ranks':1,'files':{data.name:digest(data), 'frames.json':digest(p/'frames.json')}}
            (p/'complete.json').write_text(json.dumps(m), encoding='utf-8');data.write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'checksum'):checkpoint(self.world(),self.coupled(),p,{'steps':128},restore=True)

    def test_inspect_native_checkpoint_without_a_live_state(self):
        from unittest.mock import patch
        from salmonpy.checkpointing import inspect_native_checkpoint_bundle
        from salmonpy.errors import InputError

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'rank-0.json').write_text('{"step": 2, "states": {}}', encoding='utf-8')
            (root / 'rank-1.json').write_text('{"step": 2, "states": {"7": {}}}', encoding='utf-8')
            (root / 'frames.json').write_text('[]', encoding='utf-8')
            payload = root / 'worker-1-point-7.bin'
            payload.write_bytes(b'opaque backend payload')
            files = {path.name: digest(path) for path in root.iterdir()}
            manifest = {
                'schema': 'salmonpy.native-direct/4', 'ranks': 2, 'step': 2,
                'signature': {'steps': 10}, 'files': files,
                'compatibility': {
                    'schema': 'salmonpy.direct-compatibility/1',
                    'groups': [
                        {'name': 'field', 'role': 'field', 'ranks': [0]},
                        {'name': 'matter', 'role': 'material', 'ranks': [1], 'point_ids': [7]},
                    ],
                    'participants': [{'rank': 0, 'group': 'field'}, {'rank': 1, 'group': 'matter'}],
                },
            }
            complete = root / 'complete.json'

            def publish():
                complete.write_text(json.dumps(manifest), encoding='utf-8')
                return digest(complete)

            from salmonpy.coupled import _subcycle_clock
            cap = dict(format='test/1', modes=['save', 'restore'], decomposition=[1])
            compat = manifest['compatibility']
            compat['participants'][0].update(field=cap, states={})
            compat['participants'][1].update(field=None, states={'7': cap})
            signature = manifest['signature']
            signature.update(input='synthetic', library='mock', materials={'7': 'Si'}, field_grid=[1,1,1])
            resume = dict(signature=signature, compatibility=compat, identity=None,
                          step=2, field_step=2, stop_step=10)
            def check(**changes):
                return inspect_native_checkpoint_bundle(root, manifest_sha256=pinned,
                                                        resume={**resume, **changes})
            pinned = publish()
            self.assertEqual(check()['next_step'], 3)
            from salmonpy.check import diagnose
            for step, decision in ((2, 'allow'), (3, 'reject')):
                result = diagnose('checkpoint', directory=root, manifest_sha256=pinned,
                                  resume={**resume, 'step': step})
                self.assertEqual(result['decision'], decision)
                self.assertFalse(result['execution_authorized'])
            signature['timing'] = _subcycle_clock(.03, 3, 'linear-extrapolation')
            resume['field_step'] = 6
            pinned = publish()
            original_rank = (root / 'rank-1.json').read_bytes()
            with patch('salmonpy._coupled_checkpoint.checkpoint',
                       side_effect=AssertionError('inspection cannot run a restore')), \
                    patch('subprocess.Popen', side_effect=AssertionError('inspection cannot launch')):
                candidate = check()
                self.assertTrue(candidate['resume_candidate'])
                self.assertFalse(candidate['execution_authorized'] or candidate['retry_authorized']
                                 or candidate['state_modified'])
                with self.assertRaises(InputError):
                    inspect_native_checkpoint_bundle(root, resume=resume)
                for changes in (dict(step=1), dict(field_step=5), dict(stop_step=2),
                                dict(stop_step=11), dict(step=True), dict(stop_step=None),
                                dict(identity={'material': 'changed'}), dict(compatibility={}),
                                dict(signature=dict(signature, input='changed')),
                                dict(signature=dict(signature, timing=_subcycle_clock(.03, 3, 'hold-last-accepted')))):
                    with self.subTest(changes=changes), self.assertRaises(InputError):
                        check(**changes)
                cap['modes'] = ['save']
                pinned = publish()
                with self.assertRaisesRegex(InputError, 'does not support restore'):
                    check()
                cap['modes'] = ['save', 'restore']
                pinned = publish()
                result = inspect_native_checkpoint_bundle(root, manifest_sha256=pinned)
                self.assertEqual((result['ranks'], result['step'], result['files_checked']), (2, 2, 4))
                self.assertEqual(result['groups'][1]['point_ids'], [7])
                self.assertTrue(result['manifest_sha256_matched'])
                self.assertFalse(result['state_modified'])
                self.assertFalse(result['native_payload_semantics_verified'])
                self.assertFalse(inspect_native_checkpoint_bundle(root)['manifest_sha256_matched'])
                with self.assertRaisesRegex(InputError, 'manifest checksum mismatch'):
                    inspect_native_checkpoint_bundle(root, manifest_sha256='0' * 64)
                manifest['compatibility']['participants'][1]['rank'] = 0
                publish()
                with self.assertRaisesRegex(InputError, 'rank ownership differs at rank 1'):
                    inspect_native_checkpoint_bundle(root)
                manifest['compatibility']['participants'][1]['rank'] = 1
                for data, diagnostic in (
                    ({'step': 1, 'states': {'7': {}}}, 'accepted step differs'),
                    ({'step': 2, 'states': {}}, 'point ownership differs'),
                ):
                    with self.subTest(data=data):
                        rank = root / 'rank-1.json'
                        rank.write_text(json.dumps(data), encoding='utf-8')
                        files[rank.name] = digest(rank)
                        publish()
                        with self.assertRaisesRegex(InputError, diagnostic + ': rank-1.json'):
                            inspect_native_checkpoint_bundle(root)
                (root / 'rank-1.json').write_bytes(original_rank)
                files['rank-1.json'] = digest(root / 'rank-1.json')
                frames_digest = files.pop('frames.json')
                publish()
                with self.assertRaisesRegex(InputError, 'missing rank checkpoint or frames.json'):
                    inspect_native_checkpoint_bundle(root)
                files['frames.json'] = frames_digest
                pinned = publish()
                payload.write_bytes(b'different bytes')
                with self.assertRaisesRegex(InputError, 'checksum mismatch: worker-1-point-7.bin'):
                    check()
                payload.unlink()
                with self.assertRaisesRegex(InputError, 'missing checkpoint payload: worker-1-point-7.bin'):
                    inspect_native_checkpoint_bundle(root)

    def test_inspect_pinned_embedded_eh_header(self):
        import struct
        from salmonpy.checkpointing import inspect_embedded_eh_checkpoint_header
        from salmonpy.errors import InputError

        global_bounds = (-2, -2, -2, 2, 2, 2)
        owned = (0, -2, -2, 2, 2, 2)
        allocated = (-1, -3, -3, 3, 3, 3)
        payload = struct.pack('<24s20i', b'SALMONPY_EH_CHECKPOINT_2'.ljust(24),
                              *global_bounds, *owned, *allocated, 100, 47) + b'opaque payload'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'field.bin'
            path.write_bytes(payload)
            expected = digest(path)
            result = inspect_embedded_eh_checkpoint_header(
                path, expected_sha256=expected, byte_order='little', expected_field_step=47,
            )
            self.assertEqual(result['owned_bounds'], [[0, -2, -2], [2, 2, 2]])
            self.assertEqual(result['field_step'], 47)
            self.assertEqual(result['capacity'], 100)
            self.assertFalse(result['owns_full_global_grid'])
            self.assertFalse(result['native_payload_semantics_verified'])
            for changes, reason in (
                ({'expected_sha256': '0' * 64}, 'SHA256 differs'),
                ({'byte_order': 'big'}, 'header bounds inconsistent|field step differs'),
                ({'expected_field_step': 46}, 'field step differs'),
            ):
                with self.subTest(changes=changes), self.assertRaisesRegex(InputError, reason):
                    inspect_embedded_eh_checkpoint_header(path, **{
                        **{'expected_sha256': expected, 'byte_order': 'little', 'expected_field_step': 47},
                        **changes,
                    })
            path.write_bytes(b'SALMONPY_FAST_HSE_RT_V1'.ljust(104, b' '))
            with self.assertRaisesRegex(InputError, 'format unsupported'):
                inspect_embedded_eh_checkpoint_header(
                    path, expected_sha256=digest(path), byte_order='little', expected_field_step=47,
                )
            path.write_bytes(payload[:103])
            with self.assertRaisesRegex(InputError, 'header is truncated'):
                inspect_embedded_eh_checkpoint_header(
                    path, expected_sha256=digest(path), byte_order='little', expected_field_step=47,
                )

    def test_files_hashed_once_across_ranks(self):
        from salmonpy._coupled_checkpoint import _verify_files
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            files={}
            for i in range(9):
                p=root/f'payload-{i}.bin';p.write_bytes(bytes([i])*(i+1));files[p.name]=digest(p)
            (root/'complete.json').write_text('{}', encoding='utf-8')
            seen=[]
            def counted(path):
                seen.append(Path(path).name)
                return digest(path)
            with patch('salmonpy._coupled_checkpoint.digest',side_effect=counted):
                reports=[_verify_files(root,files,rank,4) for rank in range(4)]
            self.assertCountEqual(seen,files)
            self.assertEqual(sum(x['files_checked'] for x in reports),9)
            self.assertEqual(sum(x['bytes_checked'] for x in reports),45)

    def test_assigned_corruption_detected(self):
        from salmonpy._coupled_checkpoint import _verify_files
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'payload';p.write_bytes(b'ok');files={p.name:digest(p)}
            (root/'complete.json').write_text('{}', encoding='utf-8');p.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'checksum'):_verify_files(root,files,0,4)

    def test_reject_path_escape_on_nonassigned_rank(self):
        from salmonpy._coupled_checkpoint import _verify_files
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):_verify_files(Path(d),{'../escape':'0'*64},3,4)
            root = Path(d)
            payload = root/'payload.bin'
            payload.write_bytes(b'user-defined opaque payload')
            (root/'complete.json').write_text('{}', encoding='utf-8')
            for invalid_hash in (None, '0'*63, 'G'*64, 123):
                with self.subTest(sha=invalid_hash), self.assertRaises(ValueError):
                    _verify_files(root, {payload.name: invalid_hash}, 3, 4)
            valid = {payload.name: digest(payload)}
            self.assertEqual(_verify_files(root, valid, 3, 4)['files_checked'], 0)
            (root/'extra.bin').write_bytes(b'extra')
            with self.assertRaisesRegex(ValueError, 'inventory'):
                _verify_files(root, valid, 0, 4)
            (root/'extra.bin').unlink()
            self.assertEqual(_verify_files(root, valid, 0, 4)['files_checked'], 1)


    def test_manifest_disagreement_rejected_before_mutation(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            data={'step':64,'J':[[0.,0.,0.]],'response_A':[[0.,0.,0.]],'states':{'1':{}}}
            (p/'rank-0.json').write_text(json.dumps(data), encoding='utf-8');(p/'frames.json').write_text('[]', encoding='utf-8')
            files={n:digest(p/n) for n in ('rank-0.json','frames.json')}
            (p/'complete.json').write_text(json.dumps({'schema':'salmonpy.native-direct/4',
                'signature':{'steps':128},'ranks':1,'step':64,'files':files}), encoding='utf-8')
            world=self.world();world.allgather=lambda value:[value,(None,'different-manifest',value[2])]
            coupled=self.coupled();coupled.response.context=SimpleNamespace(plan=SimpleNamespace(point_ids=(1,)))
            with self.assertRaisesRegex(ValueError,'manifests differ'):
                checkpoint(world,coupled,p,{'steps':128},restore=True)
            self.assertFalse(coupled.response.failed)

    def test_worker_A_mismatch_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            data={'step':64,'J':[[0.,0.,0.]],'response_A':[[0.,0.,0.]],
                  'states':{'1':{'A':[1.,0.,0.],'current':[0.,0.,0.]}}}
            (p/'rank-0.json').write_text(json.dumps(data), encoding='utf-8');(p/'frames.json').write_text('[]', encoding='utf-8')
            files={n:digest(p/n) for n in ('rank-0.json','frames.json')}
            (p/'complete.json').write_text(json.dumps({'schema':'salmonpy.native-direct/4',
                'signature':{'steps':128},'ranks':1,'step':64,'files':files}), encoding='utf-8')
            coupled=self.coupled()
            coupled.response.states={1:SimpleNamespace(checkpoint_protocol='salmonpy.direct-state/1',
                checkpoint=lambda *a,**k:self.fail('must reject before native load'))}
            with self.assertRaisesRegex(ValueError,'A differs'):
                checkpoint(self.world(),coupled,p,{'steps':128},restore=True)
            self.assertFalse(coupled.response.failed)

    def test_standard_current_rejected_before_staging(self):
        from unittest.mock import Mock
        import numpy as np
        for bad in (None, [0.,0.], [0.,float('inf'),0.]):
            with self.subTest(current=bad), tempfile.TemporaryDirectory() as d:
                p=Path(d)
                data={'step':64,'J':[[0.,0.,0.]],'response_A':[[0.,0.,0.]],
                      'states':{'1':{'A':[0.,0.,0.],'current':bad}}}
                (p/'rank-0.json').write_text(json.dumps(data), encoding='utf-8');(p/'frames.json').write_text('[]', encoding='utf-8')
                files={n:digest(p/n) for n in ('rank-0.json','frames.json')}
                (p/'complete.json').write_text(json.dumps({'schema':'salmonpy.native-direct/4',
                    'signature':{'steps':128},'ranks':1,'step':64,'files':files}), encoding='utf-8')
                state=SimpleNamespace(native=object(),current=np.zeros(3),checkpoint=Mock(),
                                      lib=SimpleNamespace(sp_tddft_checkpoint=Mock()))
                coupled=self.coupled();coupled.response.states={1:state}
                with self.assertRaisesRegex(ValueError,'invalid checkpoint material current'):
                    checkpoint(self.world(),coupled,p,{'steps':128},restore=True,protected=True)
                state.checkpoint.assert_not_called()
                np.testing.assert_array_equal(state.current,np.zeros(3))
                self.assertFalse(coupled.response.failed)

    def test_multiple_worker_files_cannot_collide(self):
        from salmonpy._coupled_checkpoint import _state_filename
        state=lambda:SimpleNamespace(checkpoint_protocol='salmonpy.direct-state/1')
        r=SimpleNamespace(states={1:state(),2:state()})
        self.assertEqual({_state_filename(r,p,0) for p in r.states},
                         {'worker-0-point-1.bin','worker-0-point-2.bin'})

    def test_restart_layout_includes_inner_decomposition_and_capability(self):
        from salmonpy._coupled_checkpoint import _compatibility
        from salmonpy.distributed import ParallelPlan,SolverGroup
        from unittest.mock import Mock
        group=SolverGroup('electronic',(0,),point_ids=(1,))
        state=SimpleNamespace(checkpoint_protocol='salmonpy.direct-state/1',
            checkpoint_format='custom-numeric/1',checkpoint_modes=('save','restore'),
            checkpoint_decomposition=(1,1,1,1,1),checkpoint=Mock())
        context=SimpleNamespace(group=group,plan=ParallelPlan((group,SolverGroup('field',(1,),role='field'))))
        coupled=SimpleNamespace(response=SimpleNamespace(states={1:state},context=context),field=None)
        record=_compatibility(self.compat_world(),coupled,restore=False)
        self.assertEqual(record,_compatibility(self.compat_world(),coupled,restore=True,saved=record))
        bad=json.loads(json.dumps(record));bad['participants'][0]['states']['1']['decomposition']=[1,2,1,1,1]
        with self.assertRaisesRegex(ValueError,'compatibility'):
            _compatibility(self.compat_world(),coupled,restore=True,saved=bad)
        state.checkpoint_modes=('save',)
        with self.assertRaisesRegex(ValueError,'capability'):
            _compatibility(self.compat_world(),coupled,restore=True,saved=record)
        state.checkpoint_modes=('save','restore');state.steps=1
        with self.assertRaisesRegex(ValueError,'fresh'):
            _compatibility(self.compat_world(),coupled,restore=True,saved=record)
        state.checkpoint.assert_not_called()

        from salmonpy.fast_hse import _State as WorkerHSEState
        from salmonpy.fast_hse_mpi import _State as MPIHSEState
        state.steps = 0
        state.checkpoint_modes = ('save', 'restore')
        formats = ('salmonpy.eh-native/1', 'salmonpy.tddft-native/2',
                   MPIHSEState.checkpoint_format, WorkerHSEState.checkpoint_format)
        for format_name in formats:
            state.checkpoint_format = format_name
            expected = _compatibility(self.compat_world(), coupled, restore=False)
            self.assertEqual(expected['participants'][0]['states']['1']['format'], format_name)
            for wrong_format in ('unrelated-format/1', format_name.rsplit('/', 1)[0] + '/0'):
                wrong = json.loads(json.dumps(expected))
                wrong['participants'][0]['states']['1']['format'] = wrong_format
                with self.subTest(format=format_name, saved=wrong_format):
                    with self.assertRaisesRegex(ValueError, 'compatibility'):
                        _compatibility(self.compat_world(), coupled, restore=True, saved=wrong)
                    state.checkpoint.assert_not_called()
            self.assertEqual(expected, _compatibility(self.compat_world(), coupled,
                                                      restore=True, saved=expected))
            state.checkpoint.assert_not_called()

    def test_snapshot_alone_does_not_prove_direct_restart_support(self):
        from salmonpy._coupled_checkpoint import _compatibility
        from salmonpy.distributed import ParallelPlan,SolverGroup
        from unittest.mock import Mock
        group=SolverGroup('electronic',(0,),point_ids=(1,))
        raw=SimpleNamespace(snapshot=Mock(),restore=Mock())
        coupled=SimpleNamespace(field=None,response=SimpleNamespace(states={1:SimpleNamespace(_raw=raw)},
            context=SimpleNamespace(group=group,plan=ParallelPlan((group,SolverGroup('field',(1,),role='field'))))))
        with self.assertRaisesRegex(ValueError,'capability'):
            _compatibility(self.compat_world(),coupled,restore=False)
        raw.snapshot.assert_not_called();raw.restore.assert_not_called()

    def compat_world(self):
        def gather(value):
            return [value,(None,value[1],{'rank':1,'group':'field','states':{},
                'field':{'format':'field/1','modes':['restore','save'],'decomposition':[1]}},value[3],value[4])]
        return SimpleNamespace(rank=0,size=2,allgather=gather)

    def test_multiple_native_files_cannot_collide(self):
        from salmonpy._coupled_checkpoint import _state_filename
        r=SimpleNamespace(states={1:SimpleNamespace(native=object()),2:SimpleNamespace(native=object())})
        self.assertEqual({_state_filename(r,p,0) for p in r.states},
                         {'electronic-0-point-1.bin','electronic-0-point-2.bin'})

    def test_public_capability_object_on_custom_backend(self):
        from salmonpy.checkpointing import CheckpointCapability
        from salmonpy.distributed import ParallelPlan,SolverGroup
        from salmonpy._coupled_checkpoint import _compatibility
        from unittest.mock import Mock
        group=SolverGroup('electronic',(0,),point_ids=(1,))
        state=SimpleNamespace(checkpoint_protocol='salmonpy.direct-state/1',
            checkpoint_capability=CheckpointCapability('custom/1',('save','restore'),(1,),identity='model-v1'),
            checkpoint=Mock())
        coupled=SimpleNamespace(field=None,response=SimpleNamespace(states={1:state},
            context=SimpleNamespace(group=group,plan=ParallelPlan((group,SolverGroup('field',(1,),role='field'))))))
        record=_compatibility(self.compat_world(),coupled,restore=False)
        self.assertEqual(record['participants'][0]['states']['1']['identity'],'model-v1')
        self.assertEqual(record, _compatibility(self.compat_world(), coupled,
                                              restore=True, saved=record))
        original_capability = state.checkpoint_capability
        for change in ({'modes': ['save']}, {'decomposition': [True]},
                       {'decomposition': [2]}, {'identity': 'different'},
                       {'typo': 'unknown'}):
            invalid = original_capability.to_dict()
            invalid.update(change)
            state.checkpoint_capability = invalid
            with self.subTest(change=change), self.assertRaises(ValueError):
                _compatibility(self.compat_world(), coupled, restore=True, saved=record)
            state.checkpoint.assert_not_called()
        state.checkpoint_capability = original_capability.to_dict()
        self.assertEqual(record, _compatibility(self.compat_world(), coupled,
                                              restore=True, saved=record))
        callback = state.checkpoint
        state.checkpoint = None
        with self.assertRaises(ValueError):
            _compatibility(self.compat_world(), coupled, restore=True, saved=record)
        callback.assert_not_called()
        state.checkpoint = callback

    def test_protected_policy_agreed_before_branch(self):
        from unittest.mock import patch
        world=self.world()
        world.allgather=lambda value:[value,(None,value[1],(False,False))]
        coupled=self.coupled()
        with tempfile.TemporaryDirectory() as root:
            with patch('salmonpy._coupled_checkpoint._compatibility') as admission:
                with self.assertRaisesRegex(ValueError,'checkpoint policies differ'):
                    checkpoint(world,coupled,Path(root)/'new',{},protected=True)
                admission.assert_not_called()
        self.assertFalse(coupled.response.failed)

    def test_binary_names_include_rank_and_point(self):
        from salmonpy._coupled_checkpoint import _state_filename
        worker=lambda:SimpleNamespace(checkpoint_protocol='salmonpy.direct-state/1')
        a,b=worker(),worker()
        r=SimpleNamespace(states={10:a,20:b})
        self.assertEqual(_state_filename(r,10,3),'worker-3-point-10.bin')
        self.assertNotEqual(_state_filename(r,10,3),_state_filename(r,20,3))
        self.assertEqual(_state_filename(SimpleNamespace(states={10:a}),10,3),'worker-3-point-10.bin')

    def test_version_four_identity_cannot_be_silently_downgraded(self):
        from salmonpy._coupled_checkpoint import check_identity
        from salmonpy.errors import InputError
        identity={'run':'example','points':[10,20]}
        check_identity(identity,identity,'salmonpy.native-direct/4')
        check_identity(None,None,'salmonpy.native-direct/4')
        with self.assertRaises(InputError):check_identity(identity,None,'salmonpy.native-direct/4')
        with self.assertRaises(InputError):check_identity(None,identity,'salmonpy.native-direct/4')

    def test_subcycled_signature_ignores_work_directory_but_pins_physical_inputs(self):
        from salmonpy._coupled_checkpoint import subcycled_signature
        from salmonpy.embedded_tddft import NativeTDDFTBackend
        from salmonpy.distributed import ParallelPlan, SolverGroup
        backend = object.__new__(NativeTDDFTBackend)
        backend.sha256 = 'runtime-A'
        backend.decomposition = (2,1,1,1,1)
        backend.shared_model = True
        backend.registry_model = False
        backend.identity = 'live-owner-output-A'
        state = SimpleNamespace(steps=3, model_identity='live-model-output-A')
        binding = SimpleNamespace(key='si', provider=SimpleNamespace(identity='fixed-GS-A'),
                                  backend=backend, material_record=None)
        response = SimpleNamespace(closed=False, failed=False, step_index=3,
            states={10:state},bindings={10:binding},
            context=SimpleNamespace(plan=ParallelPlan((SolverGroup('field',(0,),role='field'),
                                                      SolverGroup('si',(1,2),point_ids=(10,))))))
        field = SimpleNamespace(step_index=12, capacity=256, checkpoint_decomposition=(1,),
            calculation=SimpleNamespace(input_text=lambda:'fixed-field', input_assets=lambda:{}),
            manifest={'library_sha256':'field-A','grid_indices':[[20,20,20]]})
        coupled = SimpleNamespace(response=response,field=field,field_steps=4,step_index=3,
                                  timing={'electronic_dt':.04,'field_dt':.01})
        # Three ranks, with one shared descriptor for the two peers.
        from salmonpy.checkpointing import _metadata_digest
        peer = {'field': None, 'states': {}}
        def gather(value):
            if isinstance(value, tuple):
                return [value] + [(None, value[1], _metadata_digest(peer))] * 2
            return [value, peer, None]
        comm = SimpleNamespace(rank=0, size=3, allgather=gather)
        a = subcycled_signature(comm,coupled,saving=True)
        backend.identity = 'live-owner-output-B'
        state.model_identity = 'live-model-output-B'
        self.assertEqual(a,subcycled_signature(comm,coupled,saving=True))
        backend.sha256 = 'runtime-B'
        self.assertNotEqual(a,subcycled_signature(comm,coupled,saving=True))
        backend.sha256 = 'runtime-A'
        binding.provider.identity = 'fixed-GS-B'
        self.assertNotEqual(a,subcycled_signature(comm,coupled,saving=True))


class RepartitionSignatureTests(unittest.TestCase):
    def signature(self, fields):
        from copy import deepcopy
        groups = [
            {'name': 'field', 'ranks': list(range(fields)), 'point_ids': [], 'role': 'field'},
            {'name': 'matter', 'ranks': [fields, fields + 1], 'point_ids': [10], 'role': 'material'},
        ]
        field = {'input': 'fixed physics', 'assets': {}, 'library': 'abc', 'points': [[2, 2, 2]],
                 'decomposition': [fields, 1, 1], 'electronic_capacity': 64}
        records = []
        for rank in range(fields + 2):
            records.append({'groups': deepcopy(groups), 'timing': {'dt': .04},
                            'field': deepcopy(field) if rank < fields else None,
                            'states': {} if rank < fields else {'10': {'provider': 'GS', 'model': 'model', 'backend': 'same'}}})
        return {'steps': 64, 'participants': records}

    def test_field_rank_change_preserves_material_local_ordinals(self):
        from salmonpy._coupled_checkpoint import _repartition_map
        self.assertEqual(_repartition_map(self.signature(1), self.signature(2)), [0, 0, 1, 2])
        self.assertEqual(_repartition_map(self.signature(2), self.signature(1)), [0, 2, 3])

    def test_changed_physics_and_material_identity_are_rejected(self):
        from salmonpy._coupled_checkpoint import _repartition_map
        for component, key in [('field', 'input'), ('states', '10'), ('timing', 'dt')]:
            changed = self.signature(2)
            if component == 'field':
                for record in changed['participants'][:2]:
                    record[component][key] = 'different'
            else:
                changed['participants'][2][component][key] = 'different'
            with self.subTest(component=component), self.assertRaisesRegex(ValueError, 'repartition'):
                _repartition_map(self.signature(1), changed)

        from copy import deepcopy
        changed = self.signature(1)
        changed['participants'].append(deepcopy(changed['participants'][-1]))
        for record in changed['participants']:
            record['groups'][1]['ranks'] = [1, 2, 3]
        with self.assertRaisesRegex(ValueError, 'repartition'):
            _repartition_map(self.signature(1), changed)


    def test_field_history_rebinds_ownership_without_changing_physics(self):
        from salmonpy._coupled_checkpoint import _repartition_field_history
        original = {'scheduler_history': {'field_owner': True, 'current_rows': [0],
                                         'current_policy': 'linear-extrapolation',
                                         'J_preceding': [[1., 2., 3.]]}}
        moved = _repartition_field_history(original, [])
        self.assertEqual(original['scheduler_history']['current_rows'], [0])
        self.assertEqual(moved['scheduler_history']['current_rows'], [])
        self.assertEqual(moved['scheduler_history']['J_preceding'], [[1., 2., 3.]])
        self.assertEqual(moved['scheduler_history']['current_policy'], 'linear-extrapolation')
        with self.assertRaisesRegex(ValueError, 'field history'):
            _repartition_field_history({'scheduler_history': {'field_owner': False}}, [])


    def test_hse_k_repartition_rejects_other_internal_axes(self):
        from copy import deepcopy
        from salmonpy._coupled_checkpoint import _repartition_map
        old = self.signature(1)
        new = self.signature(1)
        new['participants'].pop()
        for signature, ranks in ((old, 2), (new, 1)):
            for record in signature['participants']:
                record['groups'][1]['ranks'] = list(range(1, ranks + 1))
                if record['states']:
                    record['states']['10'] = {
                        'provider': 'GS', 'model': 'fixed-model',
                        'backend': {'identity': 'fixed-HSE', 'decomposition': [ranks, 1, 1, 1, 1],
                                    'electronic_repartition': 'hse-k-orbital/4'},
                    }
        self.assertEqual(_repartition_map(old, new), [0, 1])
        changed = deepcopy(new)
        changed['participants'][1]['states']['10']['backend']['decomposition'] = [1, 1, 2, 1, 1]
        with self.assertRaisesRegex(ValueError, 'repartition'):
            _repartition_map(old, changed)

    def test_hse_orbital_repartition_requires_plain_ace_and_no_k_axis_change(self):
        from copy import deepcopy
        from salmonpy._coupled_checkpoint import _repartition_map
        old, new = self.signature(1), self.signature(1)
        new['participants'].pop()
        for signature, ranks in ((old, 2), (new, 1)):
            for record in signature['participants']:
                record['groups'][1]['ranks'] = list(range(1, ranks + 1))
                if record['states']:
                    record['states']['10'] = {
                        'provider': 'GS', 'model': 'fixed-model',
                        'backend': {'identity': 'HSE', 'decomposition': [1, ranks, 1, 1, 1],
                                    'orbital_profile': True, 'electronic_repartition': 'hse-k-orbital/4'},
                    }
        self.assertEqual(_repartition_map(old, new), [0, 1])
        for changes in ({'orbital_profile': False}, {'decomposition': [1, 1, 2, 1, 1]}):
            bad = deepcopy(old)
            for record in bad['participants']:
                if record['states']:
                    record['states']['10']['backend'].update(changes)
            with self.assertRaises(ValueError):
                _repartition_map(bad, new)

    def test_hse_spatial_repartition_requires_explicit_spatial_profile(self):
        from copy import deepcopy
        from salmonpy._coupled_checkpoint import _repartition_map
        old, new = self.signature(1), self.signature(1)
        new['participants'].pop()
        for signature, layout, ranks in ((old, [1, 1, 2, 1, 1], 2),
                                         (new, [1, 1, 1, 1, 1], 1)):
            for record in signature['participants']:
                record['groups'][1]['ranks'] = list(range(1, ranks + 1))
                if record['states']:
                    record['states']['10'] = {
                        'provider': 'GS', 'model': 'fixed-model',
                        'backend': {'identity': 'HSE', 'decomposition': layout,
                                    'orbital_profile': True, 'spatial_profile': True,
                                    'electronic_repartition': 'hse-k-orbital/4'},
                    }
        self.assertEqual(_repartition_map(old, new), [0, 1])
        bad = deepcopy(old)
        for record in bad['participants']:
            if record['states']:
                record['states']['10']['backend']['spatial_profile'] = False
        with self.assertRaises(ValueError):
            _repartition_map(bad, new)

    def test_hse_mixed_repartition_requires_explicit_joint_ownership(self):
        from copy import deepcopy
        from salmonpy._coupled_checkpoint import _repartition_map

        def signature(layout):
            count = math.prod(layout)
            value = self.signature(1)
            template = deepcopy(value['participants'][1])
            value['participants'] = [value['participants'][0]] + [deepcopy(template) for _ in range(count)]
            for record in value['participants']:
                record['groups'][1]['ranks'] = list(range(1, count + 1))
                if record['states']:
                    record['states']['10'] = {
                        'provider': 'GS',
                        'model': 'fixed-model',
                        'backend': {
                            'identity': 'HSE',
                            'decomposition': layout.copy(),
                            'orbital_profile': True,
                            'spatial_profile': True,
                            'mixed_profile': True,
                            'electronic_repartition': 'hse-k-orbital/4',
                        },
                    }
            return value

        old = signature([1, 2, 2, 1, 1])
        for layout in ([1, 1, 1, 1, 1], [1, 2, 1, 1, 1], [1, 1, 2, 1, 1], [1, 2, 1, 2, 1]):
            new = signature(layout)
            self.assertEqual(len(_repartition_map(old, new)), len(new['participants']))
            self.assertEqual(len(_repartition_map(new, old)), len(old['participants']))
        bad = deepcopy(old)
        for record in bad['participants']:
            if record['states']:
                record['states']['10']['backend']['mixed_profile'] = False
        with self.assertRaises(ValueError):
            _repartition_map(bad, signature([1, 1, 1, 1, 1]))
        with self.assertRaises(ValueError):
            _repartition_map(old, signature([2, 1, 1, 1, 1]))

    def test_hse_repartition_cannot_exchange_k_and_orbital_axes(self):
        from salmonpy._coupled_checkpoint import _repartition_map
        old, new = self.signature(1), self.signature(1)
        for signature, layout in ((old, [1, 2, 1, 1, 1]), (new, [2, 1, 1, 1, 1])):
            for record in signature['participants']:
                if record['states']:
                    record['states']['10']['backend'] = {
                        'identity': 'HSE', 'decomposition': layout,
                        'orbital_profile': True, 'electronic_repartition': 'hse-k-orbital/4',
                    }
        with self.assertRaises(ValueError):
            _repartition_map(old, new)

    def test_ordinary_material_can_opt_in_to_k_orbital_repartition(self):
        from salmonpy._coupled_checkpoint import _repartition_map
        old = self.signature(1)
        new = self.signature(1)
        new['participants'].pop()
        for signature, ranks in ((old, 2), (new, 1)):
            for record in signature['participants']:
                record['groups'][1]['ranks'] = list(range(1, ranks + 1))
                if record['states']:
                    record['states']['10'] = {
                        'provider': 'GS', 'model': None,
                        'backend': {'library_sha256': 'fixed', 'decomposition': [ranks, 1, 1, 1, 1],
                                    'electronic_repartition': 'orbital-k-space/2'},
                    }
        self.assertEqual(_repartition_map(old, new), [0, 1])
        from copy import deepcopy
        spatial = deepcopy(old)
        for record in spatial['participants']:
            if record['states']:
                record['states']['10']['backend']['decomposition'] = [1, 1, 2, 1, 1]
        self.assertEqual(_repartition_map(old, spatial), [0, 1, 2])
        from salmonpy._coupled_checkpoint import _repartition_source
        self.assertEqual([_repartition_source(new, old, i) for i in range(3)], [0, 1, 1])
        self.assertEqual([_repartition_source(old, new, i) for i in range(2)], [0, 1])
        self.assertEqual([_repartition_source(spatial, old, i) for i in range(len(old['participants']))],
                         _repartition_map(spatial, old))
        spatial['participants'][1]['states']['10']['provider'] = 'different-GS'
        with self.assertRaisesRegex(ValueError, 'repartition'):
            _repartition_map(old, spatial)
