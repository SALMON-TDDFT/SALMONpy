import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from salmonpy import aj_observations as aj
from salmonpy.examples.aj_observations import record_si_step


class AJObservations(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.target = self.root / "OneDrive" / "new"
        self.target.parent.mkdir()
        self.a = [5e-324, -0., 1.2345678901234567]
        self.j = [-1e-20, 0., 3.125]

    def job_state(self, folder):
        return json.loads((folder/aj._RECEIPT).read_bytes())["state"]

    def writer(self, last=3, first=1, interval=2):
        return aj.ObservationCSV(self.root, last, first=first, interval=interval)

    def append(self, writer, step):
        writer.append(step, self.a, [0.,0.,self.a[2]], self.j, [0.,0.,self.j[2]])

    def complete(self):
        writer = self.writer()
        for step in range(1, 4):
            self.append(writer,step)
        return writer.finish()

    def test_full_run_and_tail(self):
        writer = self.writer(10336,interval=128)
        with patch.object(writer,"_flush",wraps=writer._flush) as flush:
            for step in range(1,10337):
                self.append(writer, step)
            folder = writer.finish()
            self.assertEqual(flush.call_count,81)
        aj.publish_after_job(self.root,self.target,0)
        for name in aj._FILES:
            self.assertEqual((folder/name).read_bytes(),(self.target/name).read_bytes())
            self.assertEqual(len((self.target/name).read_bytes().splitlines()),10337)
        self.assertTrue((self.target/aj._RECEIPT).exists())
        with self.assertRaises(FileExistsError):
            aj.publish(folder,self.target)

    def test_restart_and_leader(self):
        writer = self.writer(129,first=129)
        state = SimpleNamespace(steps=129,A=[0.,0.,self.a[2]],current=self.j)
        response = SimpleNamespace(
            context=SimpleNamespace(group=SimpleNamespace(role="material",point_ids=(10,)),
                                    solver_comm=SimpleNamespace(rank=1)),
            _local_bindings={10:SimpleNamespace(backend=SimpleNamespace(reduction="leader"))},
            states={10:state}, _A=[self.a], failed=False, step_index=129)
        with self.assertRaises(ValueError):
            record_si_step(response,writer,[0.,0.,3.125])
        response.context.solver_comm.rank=0
        record_si_step(response,writer,[0.,0.,3.125])
        folder = writer.finish()
        self.assertEqual(json.loads((folder/aj._RECEIPT).read_bytes())["first"],129)
        row = (folder/"raw-and-feedback-J.csv").read_text(encoding='utf-8').splitlines()[1].split(",")
        self.assertEqual(list(map(float,row[1:])),self.j+[0.,0.,3.125])

    def test_incomplete_and_bad_steps(self):
        for wrong in (1,3):
            writer = self.writer()
            self.append(writer,1)
            with self.assertRaises(ValueError):
                self.append(writer,wrong)
            with self.assertRaises(ValueError):
                writer.finish()
            self.assertFalse((writer.folder/aj._RECEIPT).exists())
        with self.assertRaises(ValueError):
            self.writer().finish()
        with self.assertRaises(ValueError):
            aj.ObservationCSV(self.target.parent,1)
        with self.assertRaises(ValueError):
            self.writer().append(1,self.a,self.a,[0,0,float('nan')],self.j)

    def test_corrupt_local_never_publishes(self):
        for fault in ("missing","repeat","order","negative-zero","extra","number"):
            folder = self.complete()
            aj.publish_after_job(self.root,self.target.with_name(fault),0)
            folder = folder.rename(self.root/fault)
            path = folder/"raw-and-applied-Ac.csv"
            lines = path.read_bytes().splitlines(keepends=True)
            if fault == "missing":
                lines.pop()
            elif fault == "repeat":
                lines[2] = lines[1]
            elif fault == "order":
                lines[1],lines[2] = lines[2],lines[1]
            elif fault == "negative-zero":
                lines[1] = lines[1].replace(b",-0,",b",0,")
            elif fault == "extra":
                lines.append(lines[-1])
            else:
                lines[1] = lines[1].replace(b"1.234",b"1.235")
            path.write_bytes(b"".join(lines))
            with self.assertRaises(ValueError):
                aj.publish(folder,self.target)
            self.assertFalse(self.target.exists())

    def test_supervisor_waits_for_success(self):
        folder = self.complete()
        for status in (None, False, -15, 1, 0):
            with self.assertRaises(RuntimeError):
                aj.publish_after_job(self.root, self.target, status)
        with self.assertRaises(RuntimeError):
            aj.publish(folder, self.target)
        self.assertFalse(self.target.exists())
        folder.rename(self.root/"failed")
        self.complete()
        aj.publish_after_job(self.root, self.target, 0)
        self.assertTrue((self.target/aj._RECEIPT).is_file())
        self.complete()
        with self.assertRaises(ValueError):
            aj.publish_after_job(self.root, self.target.with_name("ambiguous"), 0)

    def test_transfer_failure_and_retry(self):
        folder = self.complete()
        with patch.object(aj.shutil,"copyfileobj",return_value=None):
            with self.assertRaises(ValueError):
                aj.publish_after_job(self.root,self.target,0)
        self.assertFalse((self.target/aj._RECEIPT).exists())
        self.assertTrue((folder/aj._RECEIPT).exists())
        self.assertFalse(self.target.exists())
        self.assertFalse(list(self.target.parent.iterdir()))
        aj.publish(folder,self.target)
        self.assertEqual(len(list(self.target.iterdir())), 3)

    def test_failed_job_blocks_all_candidates(self):
        folders = [self.complete(), self.complete()]
        with self.assertRaises(RuntimeError):
            aj.publish_after_job(self.root, self.target, 7)
        for folder in folders:
            self.assertEqual(self.job_state(folder), "failed")
            self.assertEqual(len(list(folder.iterdir())), 3)
            with self.assertRaises(RuntimeError):
                aj.publish(folder, self.target)
        folders[0].rename(self.root/"other")
        with self.assertRaises(RuntimeError):
            aj.publish_after_job(self.root, self.target, 0)
        self.assertFalse(self.target.exists())

    def test_multi_point_restart_and_partial_batch(self):
        writer = aj.ObservationCSV(self.root, 385, first=257, points=(0, 91))
        with patch.object(writer, '_flush', wraps=writer._flush) as flush:
            for step in range(257, 386):
                for point in (0, 91):
                    writer.append(step, [-0., point, step], [0., point, step],
                                  [1., 2., 3.], [0., 0., 3.], point=point)
            folder = writer.finish()
            self.assertEqual(flush.call_count, 2)
        aj.publish_after_job(self.root, self.target, 0)
        self.assertEqual(len(list(self.target.iterdir())), 3)
        path = folder / next(iter(aj._FILES))
        rows = path.read_bytes().splitlines()
        self.assertEqual(rows[1], b'257,0,-0,0,257,0,0,257')
        self.assertEqual(rows[-1], b'385,91,-0,91,385,0,91,385')
        rows[2] = rows[1]
        path.write_bytes(b'\n'.join(rows)+b'\n')
        with self.assertRaisesRegex(ValueError, 'unordered point'):
            aj.publish(folder, self.target.with_name('duplicate'))

    def test_raw_current_requires_real_finite_triple(self):
        import numpy as np
        for value in ("123", 1., [1.], [[1., 2., 3.]], [1j, 0, 0], [1., 2., np.nan],
                      [0., np.inf, 3.], ['1','2','3']):
            with self.assertRaises(ValueError):
                aj._triple(value)
            writer = self.writer(last=1)
            with self.assertRaises(ValueError):
                writer.append(1, self.a, self.a, value, self.j)
            with self.assertRaises(ValueError):
                writer.finish()
        self.assertEqual(aj._triple(self.a).tobytes(), np.asarray(self.a).tobytes())

    def test_job_transitions(self):
        # Columns are exit zero, nonzero, and transfer-only retry.
        table = {
            "pending": ("success", "failed", "pending"),
            "success": ("success", "failed", "success"),
            "failed": ("failed", "failed", "failed"),
            "unknown": ("unknown", "failed", "unknown"),
        }
        for initial, row in table.items():
            for code, expected in zip((0, 7, None), row):
                with self.subTest(initial=initial, code=code):
                    folder = self.complete()
                    marker = folder/aj._RECEIPT
                    inode = marker.stat().st_ino
                    record = json.loads(marker.read_bytes())
                    marker.write_text(json.dumps(dict(record, state=initial)), encoding='utf-8')
                    target = self.target.with_name(f"{initial}-{code}")
                    def notify():
                        if code is None:
                            return aj.publish(folder, target)
                        return aj.publish_after_job(self.root, target, code)
                    if expected == "success":
                        notify()
                    else:
                        with self.assertRaises(RuntimeError):
                            notify()
                    self.assertEqual(self.job_state(folder), expected)
                    self.assertEqual(target.exists(), expected == "success")
                    self.assertEqual(marker.stat().st_ino, inode)
                    self.assertEqual(len(list(folder.iterdir())), 3)
                    folder.rename(self.root/target.name)

    def test_missing_csv_and_invalid_receipt_cannot_reopen(self):
        for fault in ("missing-csv", "invalid-on-failure", "duplicate", "empty", "bad-hash", "bad-range"):
            with self.subTest(fault=fault):
                folder = self.complete()
                path = folder/aj._RECEIPT
                record = json.loads(path.read_bytes())
                if fault == "missing-csv":
                    for name in aj._FILES:
                        (folder/name).rename(self.root/name)
                elif fault == "invalid-on-failure":
                    path.write_text("{", encoding='utf-8')
                elif fault == "duplicate":
                    path.write_text('{"state":"failed",' + path.read_text(encoding='utf-8')[1:], encoding='utf-8')
                elif fault == "empty":
                    path.write_text("{}", encoding='utf-8')
                elif fault == "bad-hash":
                    record["sha256"] = {}
                    path.write_text(json.dumps(record), encoding='utf-8')
                else:
                    path.write_text(json.dumps(dict(record, last=0)), encoding='utf-8')
                failure = fault in ("missing-csv", "invalid-on-failure")
                with self.assertRaises(RuntimeError):
                    aj.publish_after_job(self.root, self.target, 7 if failure else 0)
                if fault == "missing-csv":
                    for name in aj._FILES:
                        (self.root/name).rename(folder/name)
                self.assertEqual(self.job_state(folder), "failed" if failure else "unknown")
                with self.assertRaises(RuntimeError):
                    aj.publish_after_job(self.root, self.target, 0)
                with self.assertRaises(RuntimeError):
                    aj.publish(folder, self.target)
                self.assertFalse(self.target.exists())
                folder.rename(self.root/fault)

    def test_record_error_and_failure_after_copy_error(self):
        for fault in ("write", "notice"):
            folder = self.complete()
            with patch.object(aj.shutil, "copyfileobj", side_effect=OSError("copy")):
                with self.assertRaises(OSError):
                    aj.publish_after_job(self.root, self.target, 0)
            self.assertEqual(self.job_state(folder), "success")
            with patch.object(aj.os, "fsync", side_effect=[OSError("disk"), None] if fault == "write" else None):
                with self.assertRaises(RuntimeError):
                    aj.publish_after_job(self.root, self.target, -15)
            self.assertEqual(self.job_state(folder), "unknown" if fault == "write" else "failed")
            with self.assertRaises(RuntimeError):
                aj.publish(folder, self.target)
            self.assertFalse(self.target.exists())
            folder.rename(self.root/fault)

    def test_recheck_immediately_before_publication(self):
        for change in ("notice", "failed", "removed", "changed"):
            with self.subTest(change=change):
                folder = self.complete()
                original = aj._check

                def check_then_change(path, record):
                    original(path, record)
                    if path == folder:
                        return
                    if change == "notice":
                        with self.assertRaises(RuntimeError):
                            aj.publish_after_job(self.root, self.target, 7)
                    elif change == "failed":
                        marker = folder/aj._RECEIPT
                        marker.write_text(json.dumps(dict(json.loads(marker.read_bytes()), state="failed")), encoding='utf-8')
                    elif change == "removed":
                        marker = folder/aj._RECEIPT
                        try:
                            marker.rename(folder/"missing")
                        except PermissionError as exc:
                            if getattr(exc, "winerror", None) != 32:
                                raise
                            # Windows pins the open file. Simulate a missing entry
                            # only at the final lookup, leaving other paths intact.
                            lstat = Path.lstat
                            def lookup(path):
                                if path == marker:
                                    raise FileNotFoundError(path)
                                return lstat(path)
                            self.enterContext(patch.object(Path, "lstat", lookup))
                    else:
                        with (folder/aj._RECEIPT).open("ab") as stream:
                            stream.write(b" ")

                with patch.object(aj, "_check", side_effect=check_then_change):
                    with self.assertRaises(RuntimeError):
                        aj.publish_after_job(self.root, self.target, 0)
                self.assertFalse(list(self.target.parent.iterdir()))
                folder.rename(self.root/change)

    def test_identical_receipt_replacement_cannot_publish(self):
        folder = self.complete()
        marker = folder/aj._RECEIPT
        original = aj.shutil.copyfileobj

        def replace(reader, writer):
            original(reader, writer)
            if reader.name.endswith("J.csv"):
                stale = marker.read_bytes()
                with self.assertRaises(RuntimeError):
                    aj.publish_after_job(self.root, self.target, 7)
                marker.rename(self.root/"revoked")
                marker.write_bytes(stale)

        with patch.object(aj.shutil, "copyfileobj", replace):
            # Windows can reject the replacement itself while the file is open.
            with self.assertRaises((RuntimeError, PermissionError)):
                aj.publish_after_job(self.root, self.target, 0)
        self.assertFalse(list(self.target.parent.iterdir()))

    def test_single_pass_for_local_and_collective_completion(self):
        import io
        from collections import Counter
        names = tuple(aj._FILES)
        serial = self.writer(last=1)
        self.append(serial, 1)
        serial._flush()
        mpi = object.__new__(aj.CoupledObservations)
        mpi.folder = self.root/"collective"
        mpi.folder.mkdir()
        mpi.comm = SimpleNamespace(rank=0, allgather=lambda x: [x], bcast=lambda x, root: x)
        mpi.driver = SimpleNamespace(response=SimpleNamespace())
        mpi.writers = (0, 0)
        mpi.first = mpi.last = mpi.count = mpi.interval = 1
        mpi.closed = False
        mpi.points = (7,)
        mpi.digests = {}
        for name in names:
            data = (serial.folder/name).read_bytes().replace(b"step,", b"step,point_id,").replace(b"\n1,", b"\n1,7,")
            (mpi.folder/name).write_bytes(data)
            mpi.digests[name] = (serial._values[name], aj.hashlib.sha256(data))

        opened, consumed = Counter(), Counter()
        original = Path.open
        def track(path, mode, *args, **kwargs):
            if path.name not in names or mode != 'rb':
                return original(path, mode, *args, **kwargs)
            opened[path] += 1
            class Scan(io.BytesIO):
                def readline(self, *args):
                    line = super().readline(*args)
                    consumed[path] += len(line)
                    return line
                def read(self, *args):
                    block = super().read(*args)
                    consumed[path] += len(block)
                    return block
            with original(path, mode) as stream:
                return Scan(stream.read())

        with patch.object(Path, "open", track):
            serial.finish()
            mpi.finish()
        for folder in (serial.folder, mpi.folder):
            self.assertEqual(len(list(folder.iterdir())), 3)
            for name in names:
                self.assertEqual(opened[folder/name], 1)
                self.assertEqual(consumed[folder/name], (folder/name).stat().st_size)
            path = folder/names[0]
            path.write_bytes(path.read_bytes().replace(b",-0,", b",-0.0,"))
            with self.assertRaisesRegex(ValueError, "CSV bytes differ"):
                aj._check(folder, json.loads((folder/aj._RECEIPT).read_bytes()))

    def test_same_metadata_contract_at_seal_and_read(self):
        record = json.loads((self.complete()/aj._RECEIPT).read_bytes())
        for changes in (dict(first=True), dict(points=[3, 3]), dict(sha256={}),
                        dict(binary64=dict.fromkeys(aj._FILES, "g"*64)), dict(extra=1)):
            with self.subTest(changes=changes):
                invalid = dict(record, **changes)
                with self.assertRaises(ValueError):
                    aj._seal(self.root, invalid)
                self.assertFalse((self.root/aj._RECEIPT).exists())
                self.assertEqual(aj._read_job(json.dumps(invalid))[0], "unknown")
