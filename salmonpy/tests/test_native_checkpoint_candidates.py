import unittest
from types import SimpleNamespace
from salmonpy._native_checkpoint import NativeRestoreCandidate
from salmonpy.errors import InputError, RuntimeFailure


class Function:
    def __init__(self, call):
        self.call = call
    def __call__(self, *args):
        return self.call(*args)


class NativeCandidateTests(unittest.TestCase):
    def owner(self, status=0):
        calls=[]
        fn=Function(lambda path,mode: calls.append((path,mode)) or (status if mode==2 else 0))
        owner=SimpleNamespace(lib=SimpleNamespace(checkpoint=fn,checkpoint_protocol=Function(lambda:1)),
                              _call=lambda f,*args:f(*args))
        return owner,calls

    def test_stage_discard_and_no_destructive_fallback(self):
        owner,calls=self.owner()
        candidate=NativeRestoreCandidate(owner,'checkpoint','saved.bin')
        self.assertIs(candidate.stage(),candidate)
        candidate.discard();candidate.discard()
        self.assertEqual(calls,[(b'saved.bin',2),(b'',4)])
        with self.assertRaises(InputError):candidate.publish()

    def test_stage_failure_can_cleanup_without_publication(self):
        owner,calls=self.owner(7)
        candidate=NativeRestoreCandidate(owner,'checkpoint','broken.bin')
        with self.assertRaises(RuntimeFailure):candidate.stage()
        candidate.discard()
        self.assertEqual([m for p,m in calls],[2,4])

    def test_publish_does_not_reopen_archive(self):
        owner,calls=self.owner()
        candidate=NativeRestoreCandidate(owner,'checkpoint','saved.bin')
        candidate.stage();candidate.publish()
        self.assertEqual(calls,[(b'saved.bin',2),(b'',3)])
        with self.assertRaises(InputError):candidate.publish()

    def test_publication_is_single_use_even_when_native_call_fails(self):
        for failure in ("status", "exception"):
            with self.subTest(failure=failure):
                owner, calls = self.owner()
                candidate = NativeRestoreCandidate(owner, "checkpoint", "mock.bin")
                candidate.stage()

                def fail(path, mode):
                    calls.append((path, mode))
                    if mode == 3:
                        if failure == "exception":
                            raise RuntimeError("publication interrupted")
                        return 7
                    return 0

                owner.lib.checkpoint.call = fail
                with self.assertRaisesRegex(RuntimeError, "publication"):
                    candidate.publish()
                with self.assertRaises(InputError):
                    candidate.publish()
                with self.assertRaises(InputError):
                    candidate.stage()
                self.assertIs(owner._restore_candidate, candidate)
                self.assertEqual([mode for _, mode in calls], [2, 3])
                candidate.discard()
                candidate.discard()
                self.assertEqual([mode for _, mode in calls], [2, 3, 4])
                self.assertIsNone(owner._restore_candidate)

    def test_repartition_uses_its_declared_protocol(self):
        for symbol, expected in (('sp_tddft_repartition_checkpoint', 2), ('sp_fast_hse_repartition_checkpoint', 6)):
            with self.subTest(symbol=symbol):
                owner, calls = self.owner()
                setattr(owner.lib, symbol, owner.lib.checkpoint)
                setattr(owner.lib, symbol + '_protocol', Function(lambda: expected))
                candidate = NativeRestoreCandidate(owner, symbol, 'shards.txt')
                candidate.stage()
                candidate.discard()
                self.assertEqual(calls, [(b'shards.txt', 2), (b'', 4)])
                for protocol in (1, 2, 3, 4, 5):
                    if protocol == expected:
                        continue
                    setattr(owner.lib, symbol + '_protocol', Function(lambda: protocol))
                    with self.assertRaises(InputError):
                        NativeRestoreCandidate(owner, symbol, 'shards.txt')

    def test_old_runtime_rejected_before_checkpoint(self):
        owner,calls=self.owner();del owner.lib.checkpoint_protocol
        with self.assertRaises(InputError):NativeRestoreCandidate(owner,'checkpoint','saved.bin')
        self.assertEqual(calls,[])

    def test_second_candidate_cannot_discard_first(self):
        owner,calls=self.owner()
        first=NativeRestoreCandidate(owner,'checkpoint','first.bin')
        second=NativeRestoreCandidate(owner,'checkpoint','second.bin')
        first.stage()
        with self.assertRaises(InputError):second.stage()
        second.discard()
        self.assertEqual(calls,[(b'first.bin',2)])
        first.discard()

    def test_stage_rejects_step_backup_without_reserving_or_native_call(self):
        owner,calls=self.owner();owner._step_guard=object()
        candidate=NativeRestoreCandidate(owner,'checkpoint','saved.bin')
        with self.assertRaises(InputError):candidate.stage()
        self.assertEqual(calls,[])
        self.assertIsNone(getattr(owner,'_restore_candidate',None))
