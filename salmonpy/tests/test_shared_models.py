"""Standard TDDFT/HSE shared-model ownership; numerical parity lives in MPI probes."""
import tempfile
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from salmonpy.errors import InputError
from salmonpy.native_steps import _AppendJournal


class SharedTDDFTTests(unittest.TestCase):
    def test_performance_shared_state_skips_diagnostic_votes(self):
        import inspect
        import numpy as np
        from salmonpy._shared_tddft import NativeTDDFTModel,_SharedState,_Library
        from salmonpy._tddft_registry import _RegisteredModel
        self.assertIn('execution_mode',inspect.signature(NativeTDDFTModel.new_state).parameters)
        self.assertIn('execution_mode',inspect.signature(_RegisteredModel.new_state).parameters)
        def forbidden(*args):raise AssertionError('update diagnostic agreement')
        def step(token,old,new,j):self.assertEqual(token,17);j[:]=new;return 0
        lib=SimpleNamespace(sp_tddft_handle_step_performance=step,
            sp_tddft_handle_step=lambda *a:0,sp_tddft_handle_close=lambda *a:0,
            sp_tddft_handle_checkpoint=lambda *a:0,sp_tddft_handle_transaction=lambda *a:0)
        native=SimpleNamespace(_live=lambda:None,context=SimpleNamespace(solver_comm=SimpleNamespace(allgather=forbidden)))
        state=_SharedState(native,_Library(lib,17,execution_mode='performance'),Path('/unused'),3,execution_mode='performance')
        state._current_sign=1;state._call_performance=lambda fn,*args:fn(*args)
        with patch('salmonpy._shared_tddft._agree',side_effect=forbidden):
            np.testing.assert_array_equal(state.advance([9.,9.,9.],[.1,.2,.3]),[.1,.2,.3])
        self.assertEqual(state.execution_mode,'performance')
        from salmonpy.material_response import _StepAdapter
        adapter = _StepAdapter(state)
        drive = np.arange(6., dtype=np.float64)[::2]
        result = adapter.step(drive)
        drive[:] = -1
        result[:] = -1
        for value in (adapter.A, state.A, state.current):
            np.testing.assert_array_equal(value, [0., 2., 4.])
        self.assertFalse(np.shares_memory(adapter.A, state.A))
        # Shared registry ownership must not override each binding's selected default.
        from unittest.mock import Mock
        from salmonpy.embedded_tddft import NativeTDDFTBackend
        backend=object.__new__(NativeTDDFTBackend)
        backend.registry_model=True;backend._execution_mode='performance'
        backend.sha256='same';backend.work_root=Path('/work');backend.decomposition=(1,1,1,1,1)
        registry=SimpleNamespace(backend=SimpleNamespace(sha256='same',work_root=Path('/work')),open_model=Mock(return_value='model'))
        context=SimpleNamespace(group_resources={'salmonpy.standard-tddft.registry/1':registry})
        backend.open_group('initial',.001,context)
        registry.open_model.assert_called_once_with('initial',.001,decomposition=(1,1,1,1,1),execution_mode='performance')

    def test_public_entry_and_legacy_factory_opt_in(self):
        from salmonpy.embedded_tddft import NativeTDDFTBackend,NativeTDDFTModel
        self.assertTrue(callable(NativeTDDFTModel.new_state))
        backend=object.__new__(NativeTDDFTBackend);backend.shared_model=False
        self.assertIsNone(backend.open_group(None,None,None))
        backend.shared_model=True
        with self.assertRaisesRegex(InputError,'open_group'):
            backend.create_state(None,None,None,None)

    def model(self):
        from salmonpy._shared_tddft import NativeTDDFTModel
        events=[]
        native=SimpleNamespace(context=SimpleNamespace(solver_comm=SimpleNamespace(allgather=lambda x:[x])),
                               closed=False,_live=lambda:None)
        def close():events.append('detach');native.closed=True
        native.close=close
        model=NativeTDDFTModel(native,None,Path('.'),SimpleNamespace(max_steps=32,manifest='manifest'),
                              .003,(1,1,1,1,1),'id',Path('.'))
        return model,events

    def test_model_close_keeps_siblings_live(self):
        from salmonpy._shared_tddft import _Lease
        model,events=self.model();model._attempted=True
        a,b=object(),object();model._states={a,b}
        first,second=_Lease(model),_Lease(model);first.state=a;second.state=b
        model.close();first._live();first.close();self.assertEqual(events,[])
        second._live()
        with self.assertRaises(InputError):model.new_state()
        second.close();second.close();model.close();self.assertEqual(events,['detach'])

    def test_common_parameters_are_read_only_and_empty_close_is_idempotent(self):
        from salmonpy import embedded_tddft
        model,events=self.model()
        for name,value in (('dt',1.),('capacity',5),('decomposition',(1,2,1,1,1)),('initial',None)):
            with self.assertRaises(AttributeError):setattr(model,name,value)
        with patch.object(embedded_tddft,'_used',True):
            model.close();self.assertFalse(embedded_tddft._used)
            embedded_tddft._used=True;model.close();self.assertTrue(embedded_tddft._used)
        self.assertEqual(events,['detach'])

    def test_checked_scope_still_checks_protocol_and_leaves_on_error(self):
        from unittest.mock import Mock
        from salmonpy._native_group import _directory_call, _HandleBindings
        lib = SimpleNamespace(sp_io_directory_protocol=Mock(side_effect=[3, 3, 2]),
                              sp_io_directory_enter=Mock(return_value=0), sp_io_directory_leave=Mock())
        wrapper = _HandleBindings(lib)
        comm = SimpleNamespace(allgather=lambda v: [v])
        self.assertEqual(_directory_call(wrapper, comm, '.', lambda: 7), 7)
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            _directory_call(wrapper, comm, '.', Mock(side_effect=RuntimeError('injected')))
        with self.assertRaisesRegex(InputError, 'protocol3'):
            _directory_call(wrapper, comm, '.', lambda: 7)
        self.assertEqual(lib.sp_io_directory_enter.call_count, 2)
        self.assertEqual(lib.sp_io_directory_leave.call_count, 2)

    def test_bound_handle_cannot_overwrite_abi_signature(self):
        from salmonpy.api import native_contract, _bind_state_operations
        from salmonpy.errors import InputError
        for component in ('tddft','fast_hse'):
            for route in ('shared','registry'):
                operations=native_contract(component,route=route)['state_operations']
                self.assertTrue(any(name.endswith('handle_step') for name in operations))
                step_spec=next(v for k,v in operations.items() if k.endswith('handle_step'))
                self.assertEqual([p['name'] for p in step_spec['parameters']][:4],['state','old_A','new_A','j'])
                self.assertEqual(step_spec['parameters'][3]['direction'],'out')
                self.assertTrue(any(name.endswith('handle_checkpoint') for name in operations))
                class Fn:
                    def __call__(self,*args):raise AssertionError('binding must not execute state operations')
                functions={name:Fn() for name in operations}
                for missing in functions:
                    partial=SimpleNamespace(**{k:v for k,v in functions.items() if k!=missing})
                    with self.subTest(component=component,route=route,missing=missing),self.assertRaisesRegex(InputError,missing):
                        _bind_state_operations(partial,component,route=route)
                    self.assertFalse(any(hasattr(f,'argtypes') for f in functions.values()))
                _bind_state_operations(SimpleNamespace(**functions),component,route=route)
                import ctypes as c
                for name,fn in functions.items():self.assertIs(fn.restype,c.c_int,name)
                checkpoint=next(v for k,v in operations.items() if k.endswith('handle_checkpoint'))
                self.assertEqual(checkpoint['modes'],{0:'save',1:'fresh load',2:'stage',3:'commit',4:'cancel'})
                checkpoint['modes'][0]='edited'
                fresh=native_contract(component,route=route)['state_operations']
                self.assertEqual(next(v for k,v in fresh.items() if k.endswith('handle_checkpoint'))['modes'][0],'save')
        from salmonpy._shared_tddft import _Library
        calls=[]
        def fn(*args):calls.append(args);return 0
        fn.argtypes=['native ABI']
        lib=SimpleNamespace(**{'sp_tddft_handle_'+key:fn for key in ('step','close','checkpoint','transaction')})
        a,b=(_Library(lib,token,execution_mode='checked') for token in (31,32))
        a.sp_tddft_step.argtypes=['compatibility ABI'];a.sp_tddft_step(1);b.sp_tddft_step(2)
        self.assertEqual(calls,[(31,1),(32,2)]);self.assertEqual(fn.argtypes,['native ABI'])

    def test_state_owned_timer_query_and_old_runtime(self):
        from salmonpy._shared_tddft import _SharedState
        from salmonpy.errors import RuntimeFailure
        import ctypes as c
        def probe():return 1
        def timers(token, address):
            self.assertEqual(token,17)
            values=c.cast(address,c.POINTER(c.c_double))
            for i in range(4):values[i]=float(i+1)
            return 0
        lib=SimpleNamespace(sp_tddft_timer_protocol=probe,sp_tddft_handle_timers=timers)
        state=object.__new__(_SharedState);state.closed=False;state.failed=False;state.handle=17
        state.native=SimpleNamespace(model=SimpleNamespace(lib=lib),
            context=SimpleNamespace(solver_comm=SimpleNamespace(allgather=lambda x:[x])))
        state._call=lambda fn,*args:fn(*args)
        self.assertEqual(state.timing_seconds,dict(total=1.,initialization=2.,density=3.,hartree=4.))
        del lib.sp_tddft_timer_protocol
        with self.assertRaisesRegex(RuntimeFailure,'timer'): _=state.timing_seconds
        from salmonpy.fast_hse_mpi import _State
        hse=object.__new__(_State);hse.closed=False;hse.failed=False;hse.handle=17
        hse._native=SimpleNamespace(context=state.native.context)
        hse.lib=SimpleNamespace(sp_fast_hse_timer_protocol=probe,sp_fast_hse_handle_timers=timers)
        hse._call=state._call
        self.assertEqual(hse.timing_seconds,dict(total=1.,initialization=2.,density=3.,hartree=4.))
        del hse.lib.sp_fast_hse_timer_protocol
        with self.assertRaisesRegex(RuntimeFailure,'timer'): _=hse.timing_seconds
        from salmonpy.embedded_tddft import _NativeState
        def legacy_timers(address):return timers(17,address)
        legacy=object.__new__(_NativeState);legacy.closed=False;legacy.failed=False
        legacy.native=state.native;legacy._call=state._call
        legacy.lib=SimpleNamespace(sp_tddft_legacy_timer_protocol=probe,sp_tddft_legacy_timers=legacy_timers)
        self.assertEqual(legacy.timing_seconds,dict(total=1.,initialization=2.,density=3.,hartree=4.))
        del legacy.lib.sp_tddft_legacy_timer_protocol
        with self.assertRaisesRegex(RuntimeFailure,'timer'): _=legacy.timing_seconds
        hse_legacy=object.__new__(_State);hse_legacy.closed=False;hse_legacy.failed=False
        hse_legacy._native=hse._native;hse_legacy._call=state._call
        hse_legacy.lib=SimpleNamespace(sp_fast_hse_legacy_timer_protocol=probe,sp_fast_hse_legacy_timers=legacy_timers)
        self.assertEqual(hse_legacy.timing_seconds,dict(total=1.,initialization=2.,density=3.,hartree=4.))
        del hse_legacy.lib.sp_fast_hse_legacy_timer_protocol
        with self.assertRaisesRegex(RuntimeFailure,'timer'): _=hse_legacy.timing_seconds

    def test_unsupported_output_and_unsafe_paths_reject_before_attach(self):
        from salmonpy._shared_tddft import _profile
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'rt.inp';initial=SimpleNamespace(directory=Path(d),input_file='rt.inp')
            for extra in ("yn_out_dns_rt='y'", "base_directory='../escape'", "trans_longi='lo'", "xc='hse'"):
                p.write_text("&calculation\nyn_periodic='y', "+extra+"\n/\n", encoding='utf-8')
                with self.assertRaises(InputError):_profile(initial)
            p.write_text("&calculation\nyn_periodic='y', xc='libxc_pbe'\n/\n", encoding='utf-8')
            self.assertEqual(_profile(initial),Path('.'))

    def test_restored_epoch_disagreement_is_not_published(self):
        from salmonpy._shared_tddft import _SharedState
        from salmonpy.errors import RuntimeFailure
        import numpy as np
        calls=[]
        def gather(value):
            calls.append(value)
            return [value,value] if value is None else [value,(9,(0.,0.,0.),(0.,0.,0.))]
        def info(token,step,A,j):step._obj.value=8;return 0
        model=SimpleNamespace(lib=SimpleNamespace(sp_tddft_handle_info=info))
        native=SimpleNamespace(model=model,context=SimpleNamespace(solver_comm=SimpleNamespace(allgather=gather)))
        state=object.__new__(_SharedState);state.native=native;state.handle=5;state.capacity=32
        state.failed=False;state.steps=0;state.A=np.zeros(3);state.current=np.zeros(3)
        state._call=lambda fn,*args:fn(*args)
        with self.assertRaisesRegex(RuntimeFailure,'endpoints differ'):state._refresh()
        self.assertTrue(state.failed);self.assertEqual(state.steps,0)

    def test_profile_ignores_coordinate_blocks_after_last_namelist(self):
        from salmonpy._shared_tddft import _profile
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'rt.inp').write_text("&system\nyn_periodic='y'\n/\n&emfield\ntrans_longi='tr'\n/\n&atomic_red_coor\n'Si' .3 .4 .45 1\n/\n", encoding='utf-8')
            self.assertEqual(_profile(SimpleNamespace(directory=root,input_file='rt.inp')),Path('.'))

    def test_session_registry_shared_across_bindings_and_owned_by_context(self):
        from salmonpy.embedded_tddft import NativeTDDFTBackend
        events=[]
        registry=SimpleNamespace(backend=None,open_model=lambda initial,dt,**kw:SimpleNamespace(
            new_state=lambda p:events.append(('state',initial,p)),close=lambda:events.append(('model-close',initial))))
        backend=object.__new__(NativeTDDFTBackend)
        backend.registry_model=True;backend.shared_model=False;backend._execution_mode="checked"
        backend.sha256='sha';backend.work_root=Path('/tmp/work');backend.decomposition=(1,1,1,1,1)
        registry.backend=backend;ctx=SimpleNamespace(group_resources={})
        with patch.object(backend,'open_registry',return_value=registry) as opener:
            first=backend.open_group('a',.01,ctx);second=backend.open_group('b',.01,ctx)
            first.new_state(1);second.new_state(2)
            self.assertEqual(opener.call_count,1)
            self.assertIs(ctx.group_resources['salmonpy.standard-tddft.registry/1'],registry)
            self.assertEqual(events,[('state','a',1),('state','b',2)])


class SharedHSETests(unittest.TestCase):
    def test_performance_handle_update_and_state_mode_selection(self):
        import inspect
        import numpy as np
        from salmonpy._shared_hse import NativeFastHSEModel,_HandleLibrary
        from salmonpy.fast_hse_mpi import _State
        self.assertIn('execution_mode',inspect.signature(NativeFastHSEModel.new_state).parameters)
        def forbidden(*args):raise AssertionError('diagnostic vote during performance update')
        def step(token,old,new,j,energy):
            self.assertEqual(token,17)
            if new[0] < 0:
                energy._obj.value = -9.
                return 34
            j[:]=new;energy._obj.value=3.;return 0
        lib=SimpleNamespace(**{'sp_fast_hse_handle_'+name:lambda *a:0 for name in
            ('step','checkpoint','info','close','history','transaction')})
        lib.sp_fast_hse_handle_step_performance=step
        native=SimpleNamespace(_live=lambda:None,context=SimpleNamespace(solver_comm=SimpleNamespace(size=1,allgather=forbidden)))
        state=_State(native,_HandleLibrary(lib,17,execution_mode='performance'),Path('/unused'),.001,3,'taylor',decomposition=(1,1,1,1,1),execution_mode='performance')
        state._call_performance=lambda fn,*args:fn(*args)
        np.testing.assert_array_equal(state.advance([9.,9.,9.],[.1,.2,.3]),[.1,.2,.3])
        self.assertEqual(state.energy,3.);self.assertEqual(state.execution_mode,'performance')
        from salmonpy.material_response import _StepAdapter
        adapter = _StepAdapter(state)
        saved = adapter.step(np.array([.2, .3, .4]))
        with self.assertRaisesRegex(InputError, 'symmetry'):
            adapter.step(np.array([-.1, .3, .4]))
        self.assertEqual((state.steps, state.energy, state.failed), (2, 3., False))
        np.testing.assert_array_equal(state.current, saved)
        np.testing.assert_array_equal(adapter.A, state.A)
        adapter.step(np.ones(3))
        np.testing.assert_array_equal(saved, [.2, .3, .4])
        from salmonpy.fast_hse_mpi import NativeFastHSEBackend
        from unittest.mock import Mock
        backend=object.__new__(NativeFastHSEBackend)
        backend.registry_model=True;backend._execution_mode='performance'
        backend.sha256='sha';backend.work_root=Path('/work');backend.allow_symmetry=False
        registry=SimpleNamespace(backend=SimpleNamespace(sha256='sha',work_root=Path('/work'),allow_symmetry=False),open_model=Mock(return_value='model'))
        backend.open_group('initial',.001,SimpleNamespace(group_resources={'salmonpy.fast-hse.registry/1':registry}))
        registry.open_model.assert_called_once_with('initial',.001,execution_mode='performance')



    def test_journal_does_not_truncate_other_state(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'a.data').write_bytes(b'a')
            (root/'b.data').write_bytes(b'b')
            journal=_AppendJournal.capture(root,files=('a.data',))
            (root/'a.data').write_bytes(b'a-tail')
            (root/'b.data').write_bytes(b'b-tail')
            (root/'new.data').write_bytes(b'new')
            journal.restore()
            self.assertEqual((root/'a.data').read_bytes(),b'a')
            self.assertEqual((root/'b.data').read_bytes(),b'b-tail')
            self.assertEqual((root/'new.data').read_bytes(),b'new')

    def test_hse_bad_layout_rejected_before_native_initialization(self):
        from salmonpy._shared_hse import NativeFastHSEModel
        comm = SimpleNamespace(size=2, allgather=lambda value: [value, (bytes(16), *value[1:])])
        native = SimpleNamespace(context=SimpleNamespace(solver_comm=comm), _live=lambda: None)
        model = NativeFastHSEModel(
            native, None, Path('/unused'), .01, 8, 'hse_taylor4', 'identity', (),
            decomposition=(1, 1, 1, 1, 1),
        )
        with patch.object(model, '_call', side_effect=AssertionError('native call before layout rejection')):
            with self.assertRaisesRegex(InputError, 'decomposition'):
                model.new_state(10, execution_mode='checked')
        self.assertFalse(model._attempted)
        self.assertFalse(model._initialized)

    def test_quarantine_retains_owner_and_isolates_allocations(self):
        import gc
        import weakref
        from unittest.mock import Mock
        from salmonpy._hse_quarantine import _quarantine
        from salmonpy._shared_hse import NativeFastHSEModel
        from salmonpy.fast_hse_mpi import quarantined_resources
        from salmonpy.errors import RuntimeFailure

        comm = SimpleNamespace(size=1, allgather=lambda value: [value])

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        work = Path(temp.name)
        (work / 'inputfile').write_text("&functional xc='hse06' /", encoding='utf-8')

        def make_model():
            attachment = SimpleNamespace(context=SimpleNamespace(solver_comm=comm),
                                         _live=lambda: None, closed=False)
            return NativeFastHSEModel(attachment, Mock(), work, .01, 8,
                                      "hse_taylor4", "same", (), execution_mode="checked",
                                      prepared_input_sha256=sha256((work/'inputfile').read_bytes()).hexdigest())

        bad, healthy = make_model(), make_model()
        # Both independent tables issue the same first handle.
        def boundary(lib, comm, work, fn, *args):
            if fn is lib.sp_fast_hse_handle_init or fn is lib.sp_fast_hse_model_new:
                args[-2]._obj.value = 7 if fn is lib.sp_fast_hse_handle_init else 8
            elif fn is lib.sp_fast_hse_handle_label:
                args[1].value = b"mock"
            elif fn is lib.sp_fast_hse_close:
                return 11 if lib._lib is bad.lib and fn.token == 7 else 0
            elif fn is not lib.sp_fast_hse_info:
                raise AssertionError("unexpected mock call")
            return 0

        with patch.dict(_quarantine._held, clear=True), patch(
                "salmonpy._native_group._directory_call", side_effect=boundary) as calls:
            failed = bad.new_state()
            sibling = bad.new_state()
            with self.assertRaisesRegex(RuntimeFailure, "native close failed"):
                failed.close()
            count = calls.call_count
            with self.assertRaisesRegex(InputError, "quarantined"):
                bad.new_state()
            self.assertEqual(calls.call_count, count)
            sibling.close()
            self.assertTrue(sibling.closed)
            fresh = healthy.new_state()
            self.assertEqual(fresh.handle, failed.handle)
            fresh.close()
            self.assertTrue(fresh.closed)
            ref = weakref.ref(failed)
            # Drop the ordinary owner graph and mock call history.
            calls.reset_mock()
            del failed, sibling, bad
            gc.collect()
            self.assertIsNotNone(ref())
            record, = quarantined_resources()
            self.assertEqual(record["owner_id"], id(ref()))
            self.assertEqual(record["handle"], 7)
            self.assertEqual(record["phase"], "close_agreement_unknown")
            self.assertIn("11", record["reason"])
            record.clear()
            self.assertEqual(quarantined_resources()[0]["handle"], 7)

    def test_uncertain_close_blocks_candidate_access(self):
        from salmonpy.fast_hse_mpi import _State
        from salmonpy.errors import RuntimeFailure
        from salmonpy._native_checkpoint import NativeRestoreCandidate
        from unittest.mock import Mock

        for status in (0, 11):
            with self.subTest(status=status):
                comm = SimpleNamespace(allgather=lambda v: [v])
                state = _State.__new__(_State)
                state.closed = state.failed = False
                state.initialized = True
                state.work = None
                state.lib = SimpleNamespace(sp_fast_hse_close=object(), checkpoint=Mock(),
                                            checkpoint_protocol=Mock(return_value=1))
                state._native = SimpleNamespace(context=SimpleNamespace(solver_comm=comm),
                                                _live=lambda: None, close=lambda: None)
                waiting = NativeRestoreCandidate(state, "checkpoint", "unused")
                pending = NativeRestoreCandidate(state, "checkpoint", "unused")
                with patch("salmonpy._native_group._directory_call", return_value=0) as boundary:
                    pending.stage()
                    boundary.return_value = status
                    if status:
                        with self.assertRaisesRegex(RuntimeFailure, "native close failed"):
                            state.close()
                    else:
                        state.close()
                    with self.assertRaisesRegex(RuntimeFailure, "owner unavailable"):
                        pending.discard()
                    with self.assertRaisesRegex(RuntimeFailure, "owner unavailable"):
                        pending.publish()
                    with self.assertRaisesRegex(InputError, "owner is closing or closed"):
                        waiting.stage()
                    with self.assertRaisesRegex(InputError, "owner is closing or closed"):
                        NativeRestoreCandidate(state, "checkpoint", "unused")
                    self.assertIs(state._restore_candidate, pending)
                    self.assertEqual(boundary.call_count, 2)
                    self.assertEqual(state.lib.checkpoint_protocol.call_count, 2)

    def test_state_close_unknown_never_reenters_native(self):
        from salmonpy.fast_hse_mpi import _State
        from salmonpy.errors import RuntimeFailure

        for fault in ("call", "status", "vote", "attachment"):
            with self.subTest(fault=fault):
                events = []

                def effect(name):
                    events.append(name)
                    if name == fault:
                        raise RuntimeError(name)

                def gather(code):
                    effect("vote")
                    return [code, int(fault == "status")]

                comm = SimpleNamespace(allgather=gather)
                native = SimpleNamespace(context=SimpleNamespace(solver_comm=comm),
                                         close=lambda: effect("attachment"))
                state = _State.__new__(_State)
                state._native = native
                state.closed = state.failed = False
                state.initialized = True
                state.lib = SimpleNamespace(sp_fast_hse_close=object())
                state._call = lambda fn: effect("call") or 0
                with self.assertRaises(RuntimeError):
                    state.close()
                first = list(events)
                with self.assertRaisesRegex(RuntimeFailure, "cannot be repeated"):
                    state.close()
                self.assertEqual(events, first)
                self.assertEqual(events.count("call"), 1)
                self.assertTrue(state.failed)
                self.assertFalse(state.closed)

    def test_registry_detach_failure_is_not_retried(self):
        from salmonpy._hse_registry import NativeFastHSERegistry
        from salmonpy.errors import RuntimeFailure

        for reported_closed in (False, True):
            with self.subTest(reported_closed=reported_closed):
                calls = []
                native = SimpleNamespace(closed=False, _live=lambda: None)

                def detach():
                    calls.append("detach")
                    native.closed = reported_closed
                    raise RuntimeError("interrupted")

                native.close = detach
                registry = NativeFastHSERegistry(None, native, None)
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    registry.close()
                phase = "detached_with_error" if reported_closed else "detach_unknown"
                with self.assertRaisesRegex(RuntimeFailure, phase):
                    registry.close()
                self.assertEqual(calls, ["detach"])

    def test_registered_model_close_failure_is_not_retried(self):
        from salmonpy._hse_registry import NativeFastHSERegistry, _ModelLease, _RegisteredModel
        from salmonpy.errors import RuntimeFailure

        comm = SimpleNamespace(size=1, allgather=lambda value: [value])
        native = SimpleNamespace(closed=False, _live=lambda: None, context=SimpleNamespace(solver_comm=comm))
        registry = NativeFastHSERegistry(None, native, None)
        lease = _ModelLease(registry)
        lib = SimpleNamespace(token=7, sp_fast_hse_model_close=object())
        child = _RegisteredModel(lease, lib, Path("."), .01, 8, "hse_taylor4", "id", ())
        child._registry_id = 0
        lease.model = child
        registry._models.add(child)
        calls = []
        child._call = lambda fn, token: calls.append(token) or 11
        with self.assertRaisesRegex(RuntimeFailure, "native model close failed"):
            child.close()
        with self.assertRaisesRegex(RuntimeFailure, "outcome unknown"):
            registry.close()
        self.assertEqual(calls, [7])
        self.assertIn(child, registry._models)
        self.assertFalse(lease.closed)
        self.assertTrue(child.failed)
        with self.assertRaisesRegex(InputError, "quarantined"):
            registry.open_model(None, .01)
        self.assertEqual(calls, [7])

    def test_shared_symmetry_consensus_before_publication(self):
        from salmonpy._shared_hse import NativeFastHSEModel
        from salmonpy.errors import RuntimeFailure
        peer = []
        def gather(value):
            if isinstance(value, tuple) and len(value) == 9:
                if not peer:
                    peer.append(value)
                    return [value, None]
                return [value, peer[0]]
            return [value, value]
        comm = SimpleNamespace(size=2, allgather=gather)
        native = SimpleNamespace(context=SimpleNamespace(solver_comm=comm), _live=lambda: None)
        matrix = ((0.,0.,0.), (0.,0.,0.), (0.,0.,1.))
        with tempfile.TemporaryDirectory() as root, patch(
            'salmonpy._shared_hse._AllocationComm', return_value=comm
        ), patch('salmonpy._hybrid_preflight.audit', return_value='hse06'), patch(
            'salmonpy._hse_geometry.preflight', return_value=(None, matrix)
        ):
            work = Path(root)
            (work/'inputfile').write_text("&system\n yn_symmetry='yyy'\n/\n", encoding='utf-8')
            c2 = '1 0 0 0\n0 1 0 0\n0 0 1 0\n-1 0 0 0\n0 -1 0 0\n0 0 1 0\n'
            mirrors = '1 0 0 0\n0 -1 0 0\n0 0 1 0\n-1 0 0 0\n0 1 0 0\n0 0 1 0\n'
            def prepare(group):
                manifest = (('sym.dat', sha256(group.encode()).hexdigest()),
                            ('inputfile', sha256((work/'inputfile').read_bytes()).hexdigest()))
                return NativeFastHSEModel(native, SimpleNamespace(sp_fast_hse_handle_init=None),
                    work, .01, 8, 'hse_taylor4', 'id', manifest, symmetry=True, execution_mode='checked')
            # Different locally valid manifests must still fail group consensus.
            for group in (c2, c2 + mirrors):
                (work/'sym.dat').write_bytes(group.encode())
                model = prepare(group)
                with self.assertRaisesRegex(InputError, 'parameters differ'):
                    model.new_state()
                self.assertIsNone(model._current_projector)
                self.assertFalse(model._attempted)
            # Both ranks now see the same replacement with an unchanged projector.
            comm.allgather = lambda value: [value, value]
            model = prepare(c2)
            model._current_projector = matrix
            with patch.object(model, '_call', return_value=1) as init:
                with self.assertRaisesRegex(InputError, 'prepared manifest'):
                    model.new_state()
                init.assert_not_called()
                self.assertFalse(model._attempted)
                self.assertEqual(model._current_projector, matrix)
                (work/'sym.dat').write_bytes(c2.encode())
                final = work/'inputfile'
                original = final.read_bytes()
                final.write_bytes(original + b'&tgrid dt=0.02 /\n')
                with self.assertRaisesRegex(InputError, 'prepared final input'):
                    model.new_state()
                init.assert_not_called()
                self.assertFalse(model._attempted)
                final.write_bytes(original)
                with self.assertRaisesRegex(RuntimeFailure, 'initialization failed'):
                    model.new_state()
                init.assert_called_once()
                self.assertEqual(model._current_projector, matrix)

    def test_model_close_keeps_live_leases(self):
        from salmonpy._shared_hse import NativeFastHSEModel,_Lease
        from salmonpy.errors import InputError
        calls=[]
        comm=SimpleNamespace(size=1, allgather=lambda x:[x])
        native=SimpleNamespace(closed=False,context=SimpleNamespace(solver_comm=comm),_live=lambda:None)
        def detach():
            calls.append('detach');native.closed=True
        native.close=detach
        model=NativeFastHSEModel(native,None,Path('.'),.01,8,'hse_taylor4','identity',())
        model._attempted=True
        a,b=object(),object();model._states={a,b}
        first,second=_Lease(model),_Lease(model);first.state=a;second.state=b
        model.close()
        self.assertEqual(calls,[])
        first._live();first.close()
        self.assertEqual(calls,[])
        second._live()
        with self.assertRaises(InputError):model.new_state()
        second.close();second.close();model.close()
        self.assertEqual(calls,['detach'])

    def test_handle_binding_does_not_overwrite_shared_signature(self):
        from salmonpy._shared_hse import _HandleLibrary
        calls=[]
        def fn(*args):calls.append(args);return 0
        fn.argtypes=['actual ABI']
        lib=SimpleNamespace(**{'sp_fast_hse_handle_'+key:fn for key in
                              ('step','checkpoint','info','close','history','transaction')})
        a,b=(_HandleLibrary(lib,token,execution_mode='checked') for token in (21,22))
        a.sp_fast_hse_step.argtypes=['compatibility signature']
        a.sp_fast_hse_step(1);b.sp_fast_hse_step(2)
        self.assertEqual(calls,[(21,1),(22,2)])
        self.assertEqual(fn.argtypes,['actual ABI'])

    def test_empty_model_release_does_not_reset_a_later_owner(self):
        from unittest.mock import patch
        from salmonpy import fast_hse_mpi
        from salmonpy._shared_hse import NativeFastHSEModel
        native=SimpleNamespace(closed=False,_live=lambda:None)
        def detach():native.closed=True
        native.close=detach
        model=NativeFastHSEModel(native,None,Path('.'),.01,8,'hse_taylor4','identity',())
        with patch.object(fast_hse_mpi,'_used',True),patch.object(fast_hse_mpi.embedded,'_used',True):
            model.close()
            self.assertFalse(fast_hse_mpi._used)
            fast_hse_mpi._used=fast_hse_mpi.embedded._used=True
            model.close()
            self.assertTrue(fast_hse_mpi._used)
            self.assertTrue(fast_hse_mpi.embedded._used)

        # A never-initialized registered model must not release its live registry.
        from salmonpy._hse_registry import NativeFastHSERegistry,_ModelLease,_ModelLibrary,_RegisteredModel
        comm=SimpleNamespace(allgather=lambda value:[value])
        native=SimpleNamespace(closed=False,_live=lambda:None,context=SimpleNamespace(solver_comm=comm))
        def retire():native.closed=True
        native.close=retire
        registry=NativeFastHSERegistry(None,native,None)
        lease=_ModelLease(registry)
        child=_RegisteredModel(lease,_ModelLibrary(registry),Path('.'),.01,8,'hse_taylor4','id',())
        child._registry_id=0;lease.model=child;registry._models.add(child)
        with patch.object(fast_hse_mpi,'_used',True),patch.object(fast_hse_mpi.embedded,'_used',True):
            child.close()
            self.assertTrue(fast_hse_mpi._used);self.assertTrue(fast_hse_mpi.embedded._used)
            self.assertFalse(native.closed)
            registry.close();self.assertTrue(native.closed)

    def test_session_factory_attempts_all_returned_state_cleanup(self):
        from salmonpy._shared_hse import _SessionGroup
        from salmonpy.errors import RuntimeFailure
        events=[]
        def fail():events.append('first');raise RuntimeError('close failed')
        group=_SessionGroup(SimpleNamespace(close=lambda:events.append('model')))
        group.states=[SimpleNamespace(close=fail),SimpleNamespace(close=lambda:events.append('unadmitted'))]
        with self.assertRaisesRegex(RuntimeFailure,'close failed'):group.close()
        self.assertEqual(events,['first','unadmitted','model'])

    def test_shared_symmetry_requires_new_capability_but_full_k_stays_compatible(self):
        from salmonpy._shared_hse import _configure_handles
        from salmonpy.errors import InputError
        class Fn:
            def __init__(self,value=0):self.value=value
            def __call__(self,*args):return self.value
        names=('init','step','info','history','transaction','checkpoint','close','label')
        lib=SimpleNamespace(**{'sp_fast_hse_handle_'+name:Fn() for name in names},
            sp_fast_hse_handle_protocol=Fn(1),sp_fast_hse_model_protocol=Fn(1),sp_fast_hse_model_new=Fn())
        _configure_handles(lib)
        with self.assertRaisesRegex(InputError,'shared symmetry HSE'):_configure_handles(lib,symmetry=True)
        lib.sp_fast_hse_shared_symmetry_protocol=Fn(0)
        with self.assertRaisesRegex(InputError,'unsupported'):_configure_handles(lib,symmetry=True)
        lib.sp_fast_hse_shared_symmetry_protocol=Fn(1)
        with self.assertRaisesRegex(InputError,'projector'):_configure_handles(lib,symmetry=True)
        lib.sp_fast_hse_current_projector_protocol=Fn(1)
        _configure_handles(lib,symmetry=True)
