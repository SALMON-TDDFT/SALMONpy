"""One contract for geometry ownership and caller-supplied coupling backends."""
import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
from salmonpy.near_field import GridFieldSeries,MolecularFieldTransfer
from salmonpy.coupled import MolecularFeedbackStepper
from salmonpy.stepping import StepTarget,StepRecoveryError
from salmonpy.errors import InputError,RuntimeFailure

class MolecularFeedbackTests(unittest.TestCase):
    def test_field_group_representative_and_local_failure_agreement(self):
        from salmonpy.coupled import _MolecularFieldOwner,_MolecularFieldOwnerDisk
        messages=[]
        class Comm:
            size=2
            def __init__(self,rank):self.rank=rank;self.cursor=0
            def bcast(self,value,root=0):
                if self.rank==0:messages.append(value);return value
                result=messages[self.cursor];self.cursor+=1;return result
            def allgather(self,value):return [value,None] if self.rank==0 else [None,value]
        leader=Comm(0);peer=Comm(1)
        root=_MolecularFieldOwner(object(),leader);other=_MolecularFieldOwner(None,peer)
        calls=[]
        self.assertEqual(root.call(lambda:calls.append('root') or 7),7)
        self.assertEqual(other.call(lambda:(_ for _ in ()).throw(AssertionError('peer called owner'))),7)
        self.assertEqual(calls,['root'])
        def fail():raise RuntimeError()
        with self.assertRaises(RuntimeFailure):root.call(fail)
        with self.assertRaises(RuntimeFailure):other.call(fail)
        # An opaque token stays on its owner; no token/state object is broadcast.
        class State:
            def savepoint(self):return object()
            def restore_savepoint(self,token):calls.append('restore')
            def release_savepoint(self,token=None):calls.append('release')
        root.state=State()
        token=root.capture();self.assertIsNone(other.capture())
        self.assertIsNotNone(token);root.rollback(token);other.rollback(None)
        root.release(token);other.release(None)
        self.assertEqual(calls,['root','restore','release'])
        # Only the representative stages and owns the electronic disk payload.
        from unittest.mock import patch
        class Backend:
            def __init__(self,state,factory):self.identity={'kind':'test'};self.step_index=2
            def save(self,folder):calls.append(('save',folder))
            def stage(self,folder):
                calls.append(('stage',folder))
                class Candidate:
                    step_index=2
                    def prepare_publish(self):calls.append('prepare')
                    def commit(self):calls.append('commit')
                    def discard(self):calls.append('discard')
                    def finish(self):calls.append('finish')
                return Candidate()
        with patch('salmonpy.coupled._MolecularMPIStateDisk',Backend):
            disk=_MolecularFieldOwnerDisk(root,None);replica=_MolecularFieldOwnerDisk(other,None)
            self.assertIsNone(replica.backend)
            self.assertEqual(disk.identity,replica.identity)
            disk.backend.checkpoint_compatible=lambda saved:saved==disk.backend.identity
            self.assertTrue(disk.checkpoint_compatible({'kind':'test'}))
            self.assertTrue(replica.checkpoint_compatible({'kind':'test'}))
            self.assertTrue(disk.checkpoint_compatible({'kind':'test'}))
            self.assertFalse(replica.checkpoint_compatible({'kind':'tampered-peer-row'}))
            self.assertEqual(disk.step_index,replica.step_index)
            disk.save('root-path');replica.save('unused-peer-path')
            staged=disk.stage('root-path');peer_staged=replica.stage('unused-peer-path')
            self.assertEqual(staged.step_index,peer_staged.step_index)
            staged.prepare_publish();peer_staged.prepare_publish()
            staged.commit();peer_staged.commit();staged.finish();peer_staged.finish()
            self.assertEqual(calls[-5:],[('save','root-path'),('stage','root-path'),'prepare','commit','finish'])
        stepper=object.__new__(MolecularFeedbackStepper);stepper._step_comm=leader
        with self.assertRaises(RuntimeFailure):stepper._phase(fail)
        stepper._step_comm=peer
        with self.assertRaises(RuntimeFailure):stepper._phase(fail)
        # The sample must share the exact electronic dt, not recompute it as optical dt*N.
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from salmonpy.coupled import NativeEHField
        from salmonpy.examples.molecular_feedback import feedback_steps
        root_field=MagicMock(spec=NativeEHField);root_field.calculation=SimpleNamespace(dt=.0003)
        peer_field=MagicMock(spec=NativeEHField);peer_field.calculation=SimpleNamespace(dt=.0003)
        root_field.context=SimpleNamespace(solver_comm=leader)
        peer_field.context=SimpleNamespace(solver_comm=peer)
        transfer=MagicMock();coupling=SimpleNamespace(step_index=0,step=lambda:{'step_index':1})
        with patch.object(MolecularFieldTransfer,'from_field',return_value=transfer) as make_transfer,patch.object(MolecularFeedbackStepper,'from_mpi',return_value=coupling):
            list(feedback_steps(root_field,SimpleNamespace(dt=.003),None,start=(1,1,1),cells=(2,2,2),steps=1,molecular_mpi=True))
            root_dt=make_transfer.call_args.kwargs['dt']
            list(feedback_steps(peer_field,None,None,start=(1,1,1),cells=(2,2,2),steps=1,molecular_mpi=True))
            self.assertEqual(root_dt,make_transfer.call_args.kwargs['dt'])

    def test_field_partition_checkpoint_contract(self):
        from salmonpy.coupled import _MolecularFieldDisk
        from unittest.mock import patch,PropertyMock
        import copy
        current={'scheme':'same','library':'same','input':'same physical input','assets':{},
                                            'points':[[20,20,20]],'decomposition':[2,1,1],'spatial_checkpoint':1}
        disk=_MolecularFieldDisk(object())
        with patch.object(_MolecularFieldDisk,'identity',new_callable=PropertyMock,return_value=current):
            saved=copy.deepcopy(current);saved['decomposition']=[1,1,1]
            self.assertTrue(disk.checkpoint_compatible(saved))
            for key,value in [('library','different'),('input','different'),('points',[[19,20,20]]),
                                                                                    ('decomposition',[0,1,1]),('decomposition',[True,1,1]),('spatial_checkpoint',0)]:
                wrong=copy.deepcopy(saved);wrong[key]=value
                self.assertFalse(disk.checkpoint_compatible(wrong))
            current['spatial_checkpoint']=0
            self.assertFalse(disk.checkpoint_compatible(saved))
            self.assertTrue(disk.checkpoint_compatible(copy.deepcopy(current)))

    def test_molecular_partition_checkpoint_contract(self):
        from salmonpy.coupled import _MolecularMPIStateDisk
        from types import SimpleNamespace
        import copy
        state=SimpleNamespace(usable=True,_savepoint=None,_identity='same-input-and-runtime',dt=.003,
                                                                                                capacity=3,decomposition=(1,2,2,1,1))
        disk=_MolecularMPIStateDisk(state,None)
        saved=copy.deepcopy(disk.identity);saved['decomposition']=[1,1,1,1,1]
        self.assertTrue(disk.checkpoint_compatible(saved))
        for key,value in [('settings','different-input'),('dt',.004),('capacity',4),
                                                                                ('decomposition',[2,1,1,1,1]),('decomposition',[1,0,1,1,1]),
                                                                                ('decomposition',[1,True,1,1,1])]:
            wrong=copy.deepcopy(saved);wrong[key]=value
            self.assertFalse(disk.checkpoint_compatible(wrong))
        wrong=copy.deepcopy(saved);wrong['extra']='unrecognized'
        self.assertFalse(disk.checkpoint_compatible(wrong))
        self.assertFalse(disk.checkpoint_compatible(None))

    def test_bridge_and_custom_transaction_contract(self):
        h=np.array([.7,.9,1.1]);E=np.tile(-1.+.5*h,(3,1));E+=np.diag(.5*h)
        origin=np.stack((E,E+.5*h-np.diag(h)))
        fine=GridFieldSeries(origin,h,[0.,.1],np.zeros((2,4,4,4,3)),np.zeros((2,4,4,4,3)))
        kwargs=dict(coarse_counts=(7,6,8),coarse_origin=(-2.,-2.,-2.),coarse_spacing=(.9,1.2,1.1),dt=.1,optical_steps=2)
        p0=np.zeros((4,4,4,3));p1=p0.copy();p1[1,1,1,0]=.001;m=p0.copy();m[2,1,1,2]=.002
        with MolecularFieldTransfer(fine,**kwargs) as first, MolecularFieldTransfer(fine,**kwargs) as second:
            with self.assertRaisesRegex(InputError,'charge-cloud stencil'):
                MolecularFieldTransfer(fine,**dict(kwargs,coarse_origin=(-1.,-1.,-1.)))
            with self.assertRaises(AttributeError):first.coarse_counts=(1,1,1)
            with self.assertRaises(AttributeError):first.dt=.2
            first.set_reference(p0);second.set_reference(p0)
            for item in (first,second):item.begin(p0,p1,m,m)
            np.testing.assert_array_equal(first.source_current(),second.source_current())
            original=p1.copy();fields=np.zeros(first.field_shape)
            with self.assertRaises(InputError):first.interval()
            for i in (1,2):
                first.observe_optical_step(i,fields,fields);second.observe_optical_step(i,fields,fields)
            a=first.interval();b=second.interval()
            np.testing.assert_array_equal(a.E,b.E);np.testing.assert_array_equal(p1,original)
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'transfer.bin';first.save_checkpoint(path);path.chmod(0o444)
                from unittest.mock import patch
                before_work = second.interval().work.copy()
                before_current = second.source_current().copy()
                with self.assertRaises(InputError):
                    second.adopt_checkpoint(second)
                candidate = second.stage_checkpoint(path, reference=first.reference)
                try:
                    for key, value in (('dt', .2), ('kernel_sha256', '0' * 64),
                                       ('molecule_position', [99., 0., 0.]), ('optical_steps', 3)):
                        settings = candidate.checkpoint_settings()
                        settings[key] = value
                        with self.subTest(transfer_setting=key):
                            with patch.object(candidate, 'checkpoint_settings', return_value=settings):
                                with self.assertRaises(InputError):
                                    second.adopt_checkpoint(candidate)
                            np.testing.assert_array_equal(second.interval().work, before_work)
                            np.testing.assert_array_equal(second.source_current(), before_current)
                finally:
                    candidate.close()
                with self.assertRaises(InputError):
                    second.adopt_checkpoint(candidate)
                candidate=second.stage_checkpoint(path,reference=first.reference)
                try:
                    np.testing.assert_array_equal(candidate.source_current(),first.source_current())
                    np.testing.assert_array_equal(candidate.interval().work,a.work)
                    second.adopt_checkpoint(candidate)
                finally:candidate.close()
                np.testing.assert_array_equal(second.interval().E,a.E)
                bad=Path(tmp)/'truncated.bin';bad.write_bytes(path.read_bytes()[:100])
                with self.assertRaises(RuntimeFailure):second.stage_checkpoint(bad,reference=first.reference)
                np.testing.assert_array_equal(second.interval().work,a.work)
                other_order=MolecularFieldTransfer(fine,**kwargs,quadrature_order=64)
                try:
                    with self.assertRaises(RuntimeFailure):other_order.stage_checkpoint(path,reference=first.reference)
                finally:other_order.close()
                trailer=Path(tmp)/'trailing.bin';trailer.write_bytes(path.read_bytes()+b'x')
                with self.assertRaises(RuntimeFailure):second.stage_checkpoint(trailer,reference=first.reference)


            self.assertLess(abs(a.work[3]),1e-15);self.assertFalse(a.E.flags.writeable)
            bad=fields.copy();bad[0,2,2,2,1]=np.nan
            first.begin(p0,p1,m,m)
            with self.assertRaises((InputError,ValueError)):first.observe_optical_step(1,bad,fields)
            np.testing.assert_array_equal(first.source_current(),second.source_current())
        with self.assertRaises(InputError):first.source_current()

        class Field:
            dt=.05
            def __init__(self):self.step_index=0;self.lines=[]
            def component_fields(self,indices):return np.zeros((2,len(indices),3))
            def advance_edges(self,indices,current):self.step_index+=1;self.lines.append(self.step_index)
            def save(self):return self.step_index,list(self.lines)
            def restore(self,t):self.step_index,self.lines=t[0],list(t[1])
        class Material:
            def __init__(self):self.n=0;self.p=p0.copy();self.lines=[]
            def sources(self):return self.p,m*0.
            def advance(self,E,H0,H1,n):self.n=n;self.p=p0.copy();self.p[1,1,1,0]=n*.001;self.lines.append(n);return n
            def save(self):return self.n,self.p.copy(),list(self.lines)
            def restore(self,t):self.n,self.p,self.lines=t[0],t[1].copy(),list(t[2])
        class Disk:
            def __init__(self,owner):self.owner=owner;self.fail=False
            @property
            def step_index(self):return self.owner.step_index if isinstance(self.owner,Field) else self.owner.n
            @property
            def identity(self):return {'kind':'field' if isinstance(self.owner,Field) else 'material','version':1}
            def save(self,folder):
                state=self.owner.save()
                data={'step':state[0],'lines':state[-1]}
                if isinstance(self.owner,Material):data['p']=state[1].tolist()
                (folder/'state.json').write_text(json.dumps(data), encoding='utf-8')
            def stage(self,folder):
                if self.fail:raise OSError('injected independent candidate failure')
                owner=self.owner;data=json.loads((folder/'state.json').read_text(encoding='utf-8'))
                class Candidate:
                    step_index=data['step']
                    def commit(self):
                        if isinstance(owner,Field):owner.restore((data['step'],data['lines']))
                        else:owner.restore((data['step'],np.array(data['p']),data['lines']))
                    def discard(self):pass
                return Candidate()
        def make():
            bridge=MolecularFieldTransfer(fine,**kwargs)
            # A custom field may use an arbitrary address table but still returns its full patch.
            bridge.bind_field_indices(np.zeros((np.prod(np.array(kwargs['coarse_counts'])+1),3),dtype=np.int32))
            field=Field();matter=Material()
            targets=(StepTarget('field',field,field.save,field.restore),StepTarget('material',matter,matter.save,matter.restore))
            return bridge,field,matter,MolecularFeedbackStepper(field,bridge,sources=matter.sources,advance=matter.advance,targets=targets,
                            checkpoint_backends={'field':Disk(field),'molecule':Disk(matter)})
        first,field,matter,stepper=make();second,control,reference,other=make()
        try:
            def fail(record):raise RuntimeError('handled candidate failure')
            with self.assertRaises(StepRecoveryError) as raised:stepper.step(after_trial=fail)
            self.assertTrue(raised.exception.original_preserved);self.assertEqual(field.step_index,0)
            self.assertEqual(matter.n,0);self.assertEqual(field.lines,[]);self.assertEqual(matter.lines,[])
            actual=stepper.step();expected=other.step()
            self.assertTrue(actual['converged']);self.assertEqual(len(actual['trials']),2)
            np.testing.assert_array_equal(actual['interval'].E,expected['interval'].E)
            np.testing.assert_array_equal(stepper.injected_polarization,other.injected_polarization)
            self.assertEqual(field.lines,control.lines);self.assertEqual(matter.lines,reference.lines)
        finally:first.close();second.close()
        bridge,field,matter,stepper=make()
        try:
            stepper.max_iterations=1
            with self.assertWarns(RuntimeWarning):result=stepper.step()
            self.assertFalse(result['converged']);self.assertEqual(matter.n,1);self.assertEqual(field.step_index,2)
        finally:bridge.close()

        # Backend-owned identity may be any detached JSON value, including a string.
        first,field,matter,one=make();second,other_field,other_matter,two=make()
        class StringDisk(Disk):
            @property
            def identity(self):return 'field-v1' if isinstance(self.owner,Field) else 'material-v1'
        try:
            one.checkpoint_backends={'field':StringDisk(field),'molecule':StringDisk(matter)}
            two.checkpoint_backends={'field':StringDisk(other_field),'molecule':StringDisk(other_matter)}
            one.step()
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'checkpoint';one.save_checkpoint(path);two.restore_checkpoint(path)
                np.testing.assert_array_equal(one.polarization,two.polarization)
                np.testing.assert_array_equal(one.step()['interval'].work,two.step()['interval'].work)
        finally:first.close();second.close()

        # A custom transfer may wrap another Fortran/C implementation, without inheritance.
        bridge,field,matter,_=make()
        class Proxy:
            def __getattr__(self,name):return getattr(bridge,name)
        try:
            targets=(StepTarget('field',field,field.save,field.restore),StepTarget('material',matter,matter.save,matter.restore))
            stepper=MolecularFeedbackStepper(field,Proxy(),sources=matter.sources,advance=matter.advance,targets=targets)
            self.assertTrue(stepper.step()['converged'])
        finally:bridge.close()

        # Persist an accepted but finitely unconverged source ledger: injected and
        # measured P must remain different across a restart, without a hidden update.
        bridge,field,matter,stepper=make();fresh,other_field,other_matter,resumed=make()
        try:
            stepper.max_iterations=resumed.max_iterations=1
            with self.assertWarns(RuntimeWarning):stepper.step()
            self.assertFalse(np.array_equal(stepper.polarization,stepper.injected_polarization))
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'checkpoint';stepper.save_checkpoint(path,history=[{'step':1}])
                # A user backend must explicitly admit identity changes. Unknown custom
                # partition changes are rejected before any candidate is staged.
                class NewDisk(Disk):
                    @property
                    def identity(self):return dict(super().identity,partition=2)
                custom=NewDisk(other_matter);resumed.checkpoint_backends['molecule']=custom
                with self.assertRaises(InputError):resumed.restore_checkpoint(path)
                self.assertEqual(other_field.step_index,0);self.assertEqual(other_matter.n,0)
                custom.checkpoint_compatible=lambda saved:saved==Disk.identity.fget(custom)
                old_field=resumed.checkpoint_backends['field']
                resumed.checkpoint_backends['field']=NewDisk(other_field)
                with self.assertRaises(InputError):resumed.restore_checkpoint(path)
                resumed.checkpoint_backends['field']=old_field
                resumed.checkpoint_backends['molecule'].fail=True
                from salmonpy.checkpointing import AtomicRestoreError
                with self.assertRaises(AtomicRestoreError) as failure:resumed.restore_checkpoint(path)
                self.assertTrue(failure.exception.original_preserved)
                self.assertEqual(other_field.step_index,0);self.assertEqual(other_matter.n,0)
                resumed.checkpoint_backends['molecule'].fail=False
                disk=resumed.checkpoint_backends['molecule'];original_stage=disk.stage
                def exhausted(folder):raise StopIteration()
                disk.stage=exhausted
                try:
                    with self.assertRaises(AtomicRestoreError) as empty_failure:resumed.restore_checkpoint(path)
                    self.assertTrue(empty_failure.exception.original_preserved)
                    self.assertEqual(other_field.step_index,0);self.assertEqual(other_matter.n,0)
                finally:disk.stage=original_stage
                original_sources=resumed.sources
                def no_recomputation():raise AssertionError('restore must not recompute polarization')
                resumed.sources=no_recomputation
                try:record=resumed.restore_checkpoint(path)
                finally:resumed.sources=original_sources
                self.assertEqual(record,[{'step':1}]);self.assertEqual(resumed.step_index,1)
                self.assertEqual(other_field.step_index,2);self.assertEqual(other_matter.n,1)
                np.testing.assert_array_equal(resumed.polarization,stepper.polarization)
                np.testing.assert_array_equal(resumed.injected_polarization,stepper.injected_polarization)
                np.testing.assert_array_equal(resumed.transfer.source_current(),stepper.transfer.source_current())
                saved=json.loads((path/'complete.json').read_text(encoding='utf-8'))
                import copy
                import hashlib
                from unittest.mock import patch

                before_p = resumed.polarization.copy()
                before_injected = resumed.injected_polarization.copy()
                before_source = resumed.transfer.source_current().copy()
                before_lines = (list(other_field.lines), list(other_matter.lines))
                invalid = []
                wrong = copy.deepcopy(saved)
                wrong['schema'] = 'salmonpy.molecular-em-direct/0'
                invalid.append(wrong)
                for key, value in (('step', True), ('optical_step', 3), ('field_origin', True)):
                    wrong = copy.deepcopy(saved)
                    wrong['rows'][0][key] = value
                    invalid.append(wrong)
                wrong = copy.deepcopy(saved)
                wrong['history'] = []
                invalid.append(wrong)
                wrong = copy.deepcopy(saved)
                wrong['rows'][0]['identity']['max_iterations'] += 1
                invalid.append(wrong)
                for name in ('../escape', '/absolute', 'rank-1/ledger.npz'):
                    wrong = copy.deepcopy(saved)
                    wrong['rows'][0]['files'][name] = '0' * 64
                    invalid.append(wrong)

                def unchanged():
                    self.assertEqual(other_field.step_index, 2)
                    self.assertEqual(other_matter.n, 1)
                    self.assertEqual(before_lines, (other_field.lines, other_matter.lines))
                    np.testing.assert_array_equal(resumed.polarization, before_p)
                    np.testing.assert_array_equal(resumed.injected_polarization, before_injected)
                    np.testing.assert_array_equal(resumed.transfer.source_current(), before_source)

                with patch.object(resumed.checkpoint_backends['field'], 'stage',
                                  side_effect=AssertionError('admission must precede staging')):
                    for wrong in invalid:
                        with self.subTest(record=wrong):
                            (path / 'complete.json').write_text(json.dumps(wrong), encoding='utf-8')
                            with self.assertRaises(InputError):
                                resumed.restore_checkpoint(path)
                            unchanged()
                    (path / 'complete.json').write_text(json.dumps(saved), encoding='utf-8')
                    ledger_path = path / 'rank-0' / 'ledger.npz'
                    original_bytes = ledger_path.read_bytes()
                    with np.load(ledger_path, allow_pickle=False) as data:
                        arrays = {name: data[name].copy() for name in data.files}
                    try:
                        for bad in (float('nan'), float('inf'), -float('inf')):
                            with self.subTest(ledger=bad):
                                wrong_arrays = {name: value.copy() for name, value in arrays.items()}
                                wrong_arrays['injected_p'].flat[-1] = bad
                                np.savez(ledger_path, **wrong_arrays)
                                wrong = copy.deepcopy(saved)
                                wrong['rows'][0]['files']['rank-0/ledger.npz'] = hashlib.sha256(ledger_path.read_bytes()).hexdigest()
                                (path / 'complete.json').write_text(json.dumps(wrong), encoding='utf-8')
                                with self.assertRaises(InputError):
                                    resumed.restore_checkpoint(path)
                                unchanged()
                    finally:
                        ledger_path.write_bytes(original_bytes)
                        (path / 'complete.json').write_text(json.dumps(saved), encoding='utf-8')
                resumed.restore_checkpoint(path)
                unchanged()
                a=stepper.step();b=resumed.step()
                np.testing.assert_array_equal(a['interval'].work,b['interval'].work)
                np.testing.assert_array_equal(stepper.injected_polarization,resumed.injected_polarization)
                self.assertEqual(field.lines,other_field.lines);self.assertEqual(matter.lines,other_matter.lines)
        finally:bridge.close();fresh.close()


class MolecularDriveMetadataTests(unittest.TestCase):
 def test_bad_drive_metadata_rejected_before_source_callback(self):
  from types import SimpleNamespace
  calls=[]
  no_op=lambda *args:None
  transfer=SimpleNamespace(shape=(2,2,2,3),dt=.1,optical_steps=1,magnetic=True,
      field_indices=(0,),reference=None,**{name:no_op for name in
      ('set_reference','predict','refine','begin','source_current','observe_optical_step','interval','work_gap')})
  for changes in ({'unit':'SI:V/m'},{'axes':['x','y','z','xyz']},
                  {'convention':'magnetic-field-intensity'},
                  {'gauge':'velocity'},{'spatial_sampling':'point'}):
   metadata={q:dict(unit=q+':au',axes=['z','y','x','xyz'],
       convention='electric-field' if q=='E' else 'magnetic-field-intensity',
       gauge='gauge-invariant',spatial_sampling='electronic-grid') for q in ('E','H')}
   metadata['E'].update(changes)
   with self.subTest(changes=changes),self.assertRaises(InputError):
    MolecularFeedbackStepper(object(),transfer,sources=lambda:calls.append('source'),
        advance=no_op,targets=(),drive_metadata=metadata)
  self.assertEqual(calls,[])
