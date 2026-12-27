"""Inert callbacks and independent Python processes only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from salmonpy import research_save_journal as api
from salmonpy import research_writer_releases as releases


@unittest.skipUnless(os.name == 'posix', 'Requires POSIX no-follow storage and locking')
class SaveJournalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Path(self.temp.name).resolve()
        self.owners = {"rank-0": ["state"], "rank-1": []}
        self.context = {
            "kind": "caller-owned-mpi-save",
            "attempt_id": "attempt-1",
            "save_id": "save-1",
            "generation": 1,
            "step": 3,
            "layout_sha256": releases.release_layout_sha256(self.owners),
        }
        self.calls = []

    def callback(self, owner):
        self.calls.append(owner)
        return {"status": 0, "step": 3}

    def run_save(self, callback=None, **changes):
        opts = {"context": self.context, "owners": self.owners,
                "max_bytes": 1024, "callback_id": "inert-v1"}
        opts.update(changes)
        return api.simulate_durable_save(self.store, callback or self.callback, **opts)

    def test_success_replay_is_detached_and_does_not_call_again(self):
        first = self.run_save()
        first["owners"].clear()
        second = self.run_save()
        self.assertEqual(len(second["owners"]), 2)
        self.assertEqual(len(self.calls), 2)
        self.assertFalse(second["execution_authorized"])
        self.assertFalse(second["checkpoint_commit_allowed"])

    def test_failure_and_partial_success_are_sticky(self):
        def fail(owner):
            self.calls.append(owner)
            return {"status": int(len(self.calls) == 2), "step": 3}
        with self.assertRaises(ValueError):
            self.run_save(fail)
        with self.assertRaises(ValueError):
            self.run_save()
        self.assertEqual(len(self.calls), 2)

    def test_callback_exception_and_stale_step_are_sticky(self):
        with self.assertRaises(RuntimeError):
            self.run_save(lambda owner: (_ for _ in ()).throw(RuntimeError("inert fault")))
        with self.assertRaises(ValueError):
            self.run_save()
        self.assertEqual(self.calls, [])

    def test_request_changes_refuse_before_callback(self):
        self.run_save()
        for changes in ({"max_bytes": 1025}, {"callback_id": "other"},
                        {"context": {**self.context, "step": 4}}):
            with self.assertRaises(ValueError):
                self.run_save(**changes)
        self.assertEqual(len(self.calls), 2)

    def test_reservation_write_failure_never_calls_callback(self):
        with patch.object(api, "_publish", side_effect=OSError("inert fsync fault")):
            with self.assertRaises(OSError):
                self.run_save()
        self.assertEqual(self.calls, [])

    def test_outcome_failure_leaves_running_and_never_reinvokes(self):
        publish = api._publish
        def fault(root, name, value):
            if name.endswith("outcome.json"):
                raise OSError("inert outcome fault")
            return publish(root, name, value)
        with patch.object(api, "_publish", side_effect=fault):
            with self.assertRaises(OSError):
                self.run_save()
        with self.assertRaises(ValueError):
            self.run_save()
        self.assertEqual(len(self.calls), 2)

    def test_competing_request_is_busy(self):
        def callback(owner):
            with self.assertRaisesRegex(ValueError, "busy"):
                self.run_save()
            return {"status": 0, "step": 3}
        self.run_save(callback)

    def test_orphan_outcome_pending_and_symlink_refuse(self):
        journal = self.store / "simulation-save-journal"
        journal.mkdir()
        (journal / "save-1.outcome.json.pending").write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_save()
        self.assertEqual(self.calls, [])

    def test_corrupt_outcome_refuses(self):
        self.run_save()
        p = self.store / "simulation-save-journal/save-1.outcome.json"
        p.write_text('{"bad":1,"bad":2}', encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_save()
        self.assertEqual(len(self.calls), 2)

    def test_replay_in_separate_process_never_calls_callback(self):
        expected = self.run_save()
        script = """import json,sys
from salmonpy.research_save_journal import simulate_durable_save
opts=json.loads(sys.argv[2])
def forbidden(owner):
    raise AssertionError('replay called callback')
print(json.dumps(simulate_durable_save(sys.argv[1],forbidden,**opts)))
"""
        opts = {"context": self.context, "owners": self.owners,
                "max_bytes": 1024, "callback_id": "inert-v1"}
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        result = subprocess.run([sys.executable, "-c", script, str(self.store), json.dumps(opts)],
                                env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), expected)


    def test_real_process_exit_during_callback_blocks_replay(self):
        script = """import json,os,sys
from salmonpy.research_save_journal import simulate_durable_save
opts=json.loads(sys.argv[2])
def stop(owner):
    os._exit(17)
simulate_durable_save(sys.argv[1],stop,**opts)
"""
        opts = {"context": self.context, "owners": self.owners,
                "max_bytes": 1024, "callback_id": "inert-v1"}
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        result = subprocess.run([sys.executable, "-c", script, str(self.store), json.dumps(opts)],
                                env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 17, result.stderr)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.run_save()
        self.assertEqual(self.calls, [])

    def test_symlink_and_oversized_record_refuse(self):
        self.run_save()
        p = self.store / "simulation-save-journal/save-1.outcome.json"
        saved = p.read_bytes()
        p.unlink()
        target = self.store / "outside"
        target.write_bytes(saved)
        p.symlink_to(target)
        with self.assertRaises((ValueError, OSError)):
            self.run_save()
        p.unlink()
        p.write_bytes(b" " * (api.storage._MANIFEST_LIMIT + 1))
        with self.assertRaises(ValueError):
            self.run_save()
        self.assertEqual(len(self.calls), 2)

    def test_rehashed_false_permission_and_wrong_result_are_refused(self):
        self.run_save()
        p = self.store / "simulation-save-journal/save-1.outcome.json"
        original = json.loads(p.read_text(encoding="utf-8"))["record"]
        original["result"]["execution_authorized"] = True
        p.write_bytes(api.storage._encoded(api._record(original)))
        with self.assertRaises(ValueError):
            self.run_save()
        self.assertEqual(len(self.calls), 2)

    def test_wrong_digest_and_orphan_outcome_refuse(self):
        self.run_save()
        directory = self.store / "simulation-save-journal"
        p = directory / "save-1.outcome.json"
        value = json.loads(p.read_text(encoding="utf-8"))
        value["sha256"] = "0" * 64
        p.write_text(json.dumps(value), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_save()
        (directory / "save-1.intent.json").unlink()
        with self.assertRaisesRegex(ValueError, "orphan"):
            self.run_save()
        self.assertEqual(len(self.calls), 2)


    def test_response_lost_after_final_sync_replays_without_callback(self):
        publish = api._publish
        def lose_response(root, name, value):
            publish(root, name, value)
            if name.endswith("outcome.json"):
                raise ConnectionError("synthetic response loss after sync")
        with patch.object(api, "_publish", side_effect=lose_response):
            with self.assertRaises(ConnectionError):
                self.run_save()
        result = self.run_save()
        self.assertTrue(result["reports_complete"])
        self.assertEqual(len(self.calls), 2)

    def test_final_directory_sync_failure_rechecks_visible_outcome(self):
        sync = api.storage._sync
        fired = []
        outcome = self.store / "simulation-save-journal/save-1.outcome.json"
        def fail_final(fd):
            if outcome.exists() and not fired:
                fired.append(True)
                raise OSError("synthetic final directory sync fault")
            return sync(fd)
        with patch.object(api.storage, "_sync", side_effect=fail_final):
            with self.assertRaises(OSError):
                self.run_save()
        self.assertEqual(fired, [True])
        result = self.run_save()
        self.assertFalse(result["checkpoint_commit_allowed"])
        self.assertEqual(len(self.calls), 2)

    def test_failed_replay_sync_never_returns_success_or_calls_callback(self):
        self.run_save()
        read = api._read
        sync = api.storage._sync
        checked = []
        def track_read(root, name):
            result = read(root, name)
            if name.endswith("outcome.json"):
                checked.append(True)
            return result
        def fail_replay(fd):
            if checked:
                raise OSError("synthetic replay sync fault")
            return sync(fd)
        with patch.object(api, "_read", side_effect=track_read):
            with patch.object(api.storage, "_sync", side_effect=fail_replay):
                with self.assertRaises(OSError):
                    self.run_save()
        self.assertEqual(checked, [True])
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(self.run_save()["reports_complete"])
        self.assertEqual(len(self.calls), 2)

    def test_failure_record_itself_fails_and_running_blocks_replay(self):
        publish = api._publish
        def fail_record(root, name, value):
            if name.endswith("outcome.json"):
                raise OSError("synthetic failure record error")
            return publish(root, name, value)
        def callback(owner):
            self.calls.append(owner)
            raise RuntimeError("synthetic callback error")
        with patch.object(api, "_publish", side_effect=fail_record):
            with self.assertRaises(OSError) as raised:
                self.run_save(callback)
        self.assertIsInstance(raised.exception.__context__, RuntimeError)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.run_save()
        self.assertEqual(len(self.calls), 1)

    def test_partial_failed_record_is_preserved_and_blocks_replay(self):
        write = api.storage._write
        def partial(root, name, data):
            if name.endswith("outcome.json.pending"):
                write(root, name, b'{"partial":')
                raise OSError("synthetic partial failure record")
            return write(root, name, data)
        def callback(owner):
            self.calls.append(owner)
            return {"status": 1, "step": 3}
        with patch.object(api.storage, "_write", side_effect=partial):
            with self.assertRaises(OSError):
                self.run_save(callback)
        pending = self.store / "simulation-save-journal/save-1.outcome.json.pending"
        before = pending.read_bytes()
        with self.assertRaisesRegex(ValueError, "unfinished"):
            self.run_save()
        self.assertEqual(pending.read_bytes(), before)
        self.assertEqual(len(self.calls), 1)

    def test_simultaneous_independent_process_is_busy_then_replays(self):
        opts = {"context": self.context, "owners": self.owners,
                "max_bytes": 1024, "callback_id": "inert-v1"}
        script = """import json,sys
from salmonpy.research_save_journal import simulate_durable_save
opts=json.loads(sys.argv[2])
mode=sys.argv[3]
def callback(owner):
    if mode!='writer':
        raise AssertionError('second process invoked callback')
    if owner=='rank-0':
        print('ready',flush=True)
        sys.stdin.readline()
    return {'status':0,'step':3}
try:
    result=simulate_durable_save(sys.argv[1],callback,**opts)
    print(json.dumps(result),flush=True)
except ValueError as error:
    if mode=='contender' and 'busy' in str(error):
        print('busy',flush=True)
    else:
        raise
"""
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        cmd = [sys.executable, "-u", "-c", script, str(self.store), json.dumps(opts)]
        writer = subprocess.Popen([*cmd, "writer"], env=env, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            import selectors
            with selectors.DefaultSelector() as selector:
                selector.register(writer.stdout, selectors.EVENT_READ)
                self.assertTrue(selector.select(timeout=10), "writer did not become ready")
            self.assertEqual(writer.stdout.readline().strip(), "ready")
            contender = subprocess.run([*cmd, "contender"], env=env, capture_output=True,
                                       text=True, timeout=10)
            self.assertEqual(contender.returncode, 0, contender.stderr)
            self.assertEqual(contender.stdout.strip(), "busy")
            stdout, stderr = writer.communicate("release\n", timeout=10)
            self.assertEqual(writer.returncode, 0, stderr)
            expected = json.loads(stdout)
            replay = subprocess.run([*cmd, "replay"], env=env, capture_output=True,
                                    text=True, timeout=10)
            self.assertEqual(replay.returncode, 0, replay.stderr)
            self.assertEqual(json.loads(replay.stdout), expected)
        finally:
            if writer.poll() is None:
                writer.communicate("release\n", timeout=10)
            for stream in (writer.stdin, writer.stdout, writer.stderr):
                stream.close()


    def test_proposal_binding_cannot_change_on_replay(self):
        binding = {
            'project_id': 'project-1',
            'proposal_id': 'proposal-1',
            'proposal_sha256': 'a' * 64,
            'case_id': 'case-1',
            'kind': 'initial',
        }
        self.run_save(proposal_binding=binding)
        with self.assertRaises(ValueError):
            self.run_save(proposal_binding={**binding, 'proposal_sha256': 'b' * 64})
        with self.assertRaises(ValueError):
            self.run_save()
        self.assertEqual(len(self.calls), 2)

    def test_invalid_proposal_binding_refused_before_callback(self):
        for binding in ({}, {'approved': True}, True):
            with self.assertRaises(ValueError):
                self.run_save(proposal_binding=binding)
        self.assertEqual(self.calls, [])


    def test_execution_components_cannot_be_changed_or_added_on_replay(self):
        components = {'input_sha256': 'a' * 64, 'code_sha256': None, 'runtime_sha256': 'b' * 64}
        execution = {'adapter_id': 'adapter', 'snapshot_id': 'snapshot',
                     'execution_sha256': api._digest(components), 'components': components}
        self.run_save(execution_binding=execution)
        with self.assertRaises(ValueError):
            self.run_save(execution_binding={**execution, 'adapter_id': 'other'})
        with self.assertRaises(ValueError):
            self.run_save(execution_binding={**execution, 'execution_sha256': '0' * 64})
        self.assertEqual(len(self.calls), 2)


@unittest.skipUnless(os.name == 'posix', 'Requires POSIX no-follow storage and locking')
class SaveJournalQueryTests(unittest.TestCase):
    def setUp(self):
        self.fixture = SaveJournalTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def query(self):
        return api.query_simulated_save(self.fixture.store, "save-1")

    def snapshot(self):
        return {str(p.relative_to(self.fixture.store)): (p.stat().st_mtime_ns,
                p.read_bytes() if p.is_file() else None)
                for p in self.fixture.store.rglob("*")}

    def test_success_is_read_only_and_does_not_authorize(self):
        self.fixture.run_save()
        before = self.snapshot()
        with patch.object(api.storage, "_write", side_effect=AssertionError("write")):
            with patch.object(api.storage, "_sync", side_effect=AssertionError("sync")):
                result = self.query()
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["step"], 3)
        self.assertFalse(result["execution_authorized"])
        self.assertFalse(result["restart_registered"])
        self.assertEqual(self.snapshot(), before)
        self.assertTrue(Path(result["records"]["intent"]).is_absolute())

    def test_failure_is_reported_without_callback(self):
        with self.assertRaises(RuntimeError):
            self.fixture.run_save(lambda owner: (_ for _ in ()).throw(RuntimeError("inert")))
        self.assertEqual(self.query()["status"], "failed")

    def test_absent_store_or_lock_never_creates_anything(self):
        before = self.snapshot()
        self.assertEqual(self.query()["status"], "execution_unknown")
        self.assertEqual(self.snapshot(), before)
        missing = self.fixture.store / "missing"
        self.assertEqual(api.query_simulated_save(missing, "save-1")["status"], "execution_unknown")
        self.assertFalse(missing.exists())

    def test_running_and_pending_are_unknown(self):
        publish = api._publish
        def stop(root, name, value):
            if name.endswith("outcome.json"):
                raise OSError("inert outcome fault")
            return publish(root, name, value)
        with patch.object(api, "_publish", side_effect=stop):
            with self.assertRaises(OSError):
                self.fixture.run_save()
        self.assertEqual(self.query()["status"], "execution_unknown")
        p = self.fixture.store / "simulation-save-journal/save-1.outcome.json.pending"
        p.write_bytes(b"partial")
        self.assertEqual(self.query()["status"], "execution_unknown")

    def test_corrupt_and_orphan_records_are_not_success(self):
        self.fixture.run_save()
        root = self.fixture.store / "simulation-save-journal"
        (root / "save-1.outcome.json").write_bytes(b"invalid JSON")
        self.assertEqual(self.query()["status"], "corrupt")
        (root / "save-1.intent.json").unlink()
        self.assertEqual(self.query()["status"], "corrupt")

    def test_rehashed_scope_and_result_changes_are_rejected(self):
        self.fixture.run_save()
        root = self.fixture.store / "simulation-save-journal"
        p = root / "save-1.intent.json"
        original = p.read_bytes()
        value = json.loads(original)["record"]
        value["scope"]["context"]["step"] = True
        p.write_bytes(api.storage._encoded(api._record(value)))
        self.assertEqual(self.query()["status"], "corrupt")
        p.write_bytes(original)
        q = root / "save-1.outcome.json"
        value = json.loads(q.read_bytes())["record"]
        value["result"]["execution_authorized"] = True
        q.write_bytes(api.storage._encoded(api._record(value)))
        self.assertEqual(self.query()["status"], "corrupt")

    def test_bad_id_is_rejected_before_file_access(self):
        with self.assertRaises(ValueError):
            api.query_simulated_save(self.fixture.store, "../outside")

    def test_symlink_record_is_not_followed(self):
        self.fixture.run_save()
        p = self.fixture.store / "simulation-save-journal/save-1.outcome.json"
        target = self.fixture.store / "target"
        target.write_bytes(p.read_bytes())
        p.unlink()
        p.symlink_to(target)
        before = target.read_bytes()
        self.assertEqual(self.query()["status"], "corrupt")
        self.assertEqual(target.read_bytes(), before)



    def test_busy_query_does_not_create_or_change_files(self):
        self.fixture.run_save()
        before = self.snapshot()
        with api.storage._store(self.fixture.store):
            result = self.query()
        self.assertEqual(result["status"], "execution_unknown")
        self.assertEqual(result["reason"], "busy")
        self.assertEqual(self.snapshot(), before)

    def test_record_permission_failure_is_unknown_not_corruption(self):
        import errno
        self.fixture.run_save()
        with patch.object(api, "_read", side_effect=PermissionError(errno.EACCES, "synthetic access fault")):
            result = self.query()
        self.assertEqual(result["status"], "execution_unknown")
        self.assertEqual(result["reason"], "record_io_unavailable")


    def test_old_scope_is_preserved_without_migration_or_callback_replay(self):
        self.fixture.run_save()
        path = self.fixture.store / 'simulation-save-journal/save-1.intent.json'
        record = json.loads(path.read_bytes())['record']
        record['scope'].pop('proposal_binding')
        path.write_bytes(api.storage._encoded(api._record(record)))
        before = self.snapshot()
        self.assertEqual(self.query()['status'], 'corrupt')
        with self.assertRaises(ValueError):
            self.fixture.run_save()
        self.assertEqual(self.fixture.calls, ['rank-0', 'rank-1'])
        self.assertEqual(self.snapshot(), before)
