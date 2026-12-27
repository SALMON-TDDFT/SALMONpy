"""Synthetic bytes only: no GS, solver, adoption, service or system changes."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from salmonpy import research_sealing as api


@unittest.skipUnless(api._SUPPORTED, "POSIX no-follow sealing adapter")
class SealingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root / "source"
        self.store = self.root / "store"
        self.source.mkdir()
        self.store.mkdir()
        (self.source / "nested").mkdir()
        (self.source / "a.bin").write_bytes(b"source")
        (self.source / "nested/b.bin").write_bytes(b"synthetic")
        self.names = ["a.bin", "nested/b.bin"]

    def seal(self, **overrides):
        options = {"attempt_id": "attempt-1", "seal_id": "seal-1",
                   "request_sha256": "a" * 64, "names": self.names, "max_bytes": 1024}
        options.update(overrides)
        return api.seal_artifacts(self.source, self.store, **options)

    def test_copied_bytes_and_manifest_are_committed_without_restart_permission(self):
        result = self.seal()
        target = self.store / "sealed/seal-1"
        self.assertEqual((target / "a.bin").read_bytes(), b"source")
        self.assertEqual((target / "nested/b.bin").read_bytes(), b"synthetic")
        self.assertNotEqual((target / "a.bin").stat().st_ino,
                            (self.source / "a.bin").stat().st_ino)
        self.assertEqual(result["state"], "bytes_sealed")
        self.assertFalse(result["restart_registered"])
        self.assertFalse(result["execution_authorized"])
        self.assertIn("writer_quiescence", result["not_checked"])
        self.assertTrue((self.store / "receipts/seal-1.json").is_file())

    def test_old_open_writer_and_source_alias_do_not_mutate_sealed_bytes(self):
        with (self.source / "a.bin").open("r+b") as writer:
            self.seal()
            os.link(self.source / "a.bin", self.source / "alias")
            writer.seek(0)
            writer.write(b"change")
            writer.flush()
            self.assertEqual((self.store / "sealed/seal-1/a.bin").read_bytes(), b"source")

    def test_successful_replay_reuses_original_bytes_not_changed_source(self):
        original = self.seal()
        (self.source / "a.bin").write_bytes(b"different")
        self.assertEqual(self.seal(), original)
        self.assertEqual((self.store / "sealed/seal-1/a.bin").read_bytes(), b"source")

    def test_same_id_with_changed_request_or_scope_is_refused(self):
        self.seal()
        for options in ({"request_sha256": "b" * 64}, {"attempt_id": "another"},
                        {"names": ["a.bin"]}):
            with self.assertRaisesRegex(ValueError, "differs"):
                self.seal(**options)

    def test_competing_same_request_produces_one_result(self):
        def request(unused):
            try:
                return self.seal()
            except ValueError as error:
                self.assertIn("busy", str(error))
                return None
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [result for result in pool.map(request, range(2)) if result is not None]
        self.assertTrue(results)
        for result in results:
            self.assertEqual(result, self.seal())
        self.assertEqual(len(list((self.store / "sealed").iterdir())), 1)

    def test_traversal_absolute_reserved_duplicate_names_refused(self):
        for names in (["../outside"], ["/absolute"], ["a//b"], ["./a.bin"],
                      ["manifest.json"], ["a.bin", "a.bin"], ["a\\b"]):
            with self.assertRaises(ValueError):
                self.seal(names=names)
        self.assertEqual(list(self.store.iterdir()), [])

    def test_bad_budget_and_identifiers_are_refused_before_io(self):
        for options in ({"max_bytes": True}, {"max_bytes": -1}, {"seal_id": "../escape"},
                        {"attempt_id": ""}, {"request_sha256": "short"}):
            with self.assertRaises(ValueError):
                self.seal(**options)
        self.assertEqual(list(self.store.iterdir()), [])

    def test_unregistered_output_and_capacity_are_refused(self):
        with self.assertRaises(ValueError):
            self.seal(names=["a.bin"])
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.seal(max_bytes=1)
        self.assertEqual(list((self.store / "sealed").iterdir()), [])

    def test_source_symlinks_hardlinks_and_fifo_are_refused(self):
        for kind in ("symlink", "hardlink", "fifo"):
            with self.subTest(kind=kind):
                extra = self.source / "extra"
                if kind == "symlink":
                    extra.symlink_to(self.source / "a.bin")
                elif kind == "hardlink":
                    os.link(self.source / "a.bin", extra)
                else:
                    os.mkfifo(extra)
                try:
                    with self.assertRaises(ValueError):
                        self.seal()
                finally:
                    extra.unlink()

    def test_store_child_symlink_and_ancestor_symlink_are_refused(self):
        (self.store / "sealed").symlink_to(self.source, target_is_directory=True)
        with self.assertRaises(OSError):
            self.seal()
        alias = self.root / "alias"
        alias.symlink_to(self.source, target_is_directory=True)
        with self.assertRaises(OSError):
            api._open_dir(alias)

    def test_same_tick_change_during_copy_is_not_published(self):
        signature = api._signature
        def same_tick(fd):
            dev, ino, size, _, _, links = signature(fd)
            return dev, ino, size, 0, 0, links
        with patch.object(api, "_signature", same_tick):
            self._check_source_change()

    def test_source_change_during_copy_is_not_published(self):
        self._check_source_change()

    def _check_source_change(self):
        original = api._sync
        changed = False
        def mutate(fd):
            nonlocal changed
            info = os.fstat(fd)
            if not changed and stat.S_ISREG(info.st_mode) and info.st_size == 6:
                changed = True
                (self.source / "a.bin").write_bytes(b"mutate")
            return original(fd)
        with patch.object(api, "_sync", side_effect=mutate):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.seal()
        self.assertFalse((self.store / "sealed/seal-1").exists())
        self.assertFalse((self.store / "receipts/seal-1.json").exists())

    def test_manifest_write_failure_retains_old_artifact_and_partial_evidence(self):
        self.seal()
        write = api._write
        def fail(root, name, data):
            if name == "manifest.json":
                raise OSError("synthetic write failure")
            return write(root, name, data)
        with patch.object(api, "_write", side_effect=fail):
            with self.assertRaises(OSError):
                self.seal(seal_id="seal-2")
        self.assertEqual((self.store / "sealed/seal-1/a.bin").read_bytes(), b"source")
        self.assertTrue((self.store / "staging/seal-2").is_dir())
        self.assertFalse((self.store / "receipts/seal-2.json").exists())
        with self.assertRaisesRegex(ValueError, "reconciliation"):
            self.seal(seal_id="seal-2")

    def test_receipt_failure_leaves_orphan_unregistered_and_blocks_replay(self):
        write = api._write
        def fail(root, name, data):
            if name.endswith(".pending"):
                raise OSError("synthetic receipt failure")
            return write(root, name, data)
        with patch.object(api, "_write", side_effect=fail):
            with self.assertRaises(OSError):
                self.seal()
        self.assertTrue((self.store / "sealed/seal-1").is_dir())
        self.assertFalse((self.store / "receipts/seal-1.json").exists())
        with self.assertRaisesRegex(ValueError, "reconciliation"):
            self.seal()

    def test_rename_failure_cannot_make_partial_bytes_restartable(self):
        with patch.object(api.os, "rename", side_effect=OSError("synthetic rename failure")):
            with self.assertRaises(OSError):
                self.seal()
        self.assertFalse((self.store / "sealed/seal-1").exists())
        self.assertFalse((self.store / "receipts/seal-1.json").exists())

    def test_sync_failure_is_not_returned_as_success(self):
        with patch.object(api, "_sync", side_effect=OSError("synthetic sync failure")):
            with self.assertRaises(OSError):
                self.seal()
        self.assertFalse((self.store / "receipts/seal-1.json").exists())

    def test_explicit_replay_reconciles_receipt_sync_uncertainty(self):
        sync = api._sync
        def fail(fd):
            if ((self.store / "receipts/seal-1.json").exists()
                    and os.fstat(fd).st_ino == (self.store / "receipts").stat().st_ino):
                raise OSError("synthetic final sync failure")
            return sync(fd)
        with patch.object(api, "_sync", side_effect=fail):
            with self.assertRaises(OSError):
                self.seal()
        result = self.seal()
        self.assertEqual(result["state"], "bytes_sealed")
        self.assertFalse(result["restart_registered"])

    def test_tampered_content_manifest_and_inventory_are_detected(self):
        self.seal()
        target = self.store / "sealed/seal-1"
        original = (target / "a.bin").read_bytes()
        (target / "a.bin").write_bytes(b"change")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.seal()
        (target / "a.bin").write_bytes(original)
        extra = target / "extra"
        extra.write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.seal()
        extra.unlink()
        (target / "manifest.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest checksum"):
            self.seal()

    def test_receipt_corruption_is_not_an_approval_or_repair_request(self):
        self.seal()
        receipt = self.store / "receipts/seal-1.json"
        receipt.write_text('{"approved":true}', encoding="utf-8")
        with self.assertRaises(ValueError):
            self.seal()
        self.assertEqual(receipt.read_text(encoding="utf-8"), '{"approved":true}')

    def test_utf8_names_and_zero_size_files_are_preserved(self):
        (self.source / "測定.bin").write_bytes(b"")
        names = [*self.names, "測定.bin"]
        first = self.seal(names=names)
        self.assertEqual((self.store / "sealed/seal-1/測定.bin").read_bytes(), b"")
        self.assertEqual(self.seal(names=names), first)

    def test_file_sync_failure_preserves_partial_evidence_without_publication(self):
        sync = api._sync
        def fail(fd):
            if stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError("synthetic file sync failure")
            return sync(fd)
        with patch.object(api, "_sync", side_effect=fail):
            with self.assertRaises(OSError):
                self.seal()
        self.assertTrue((self.store / "staging/seal-1").is_dir())
        self.assertFalse((self.store / "sealed/seal-1").exists())
        self.assertFalse((self.store / "receipts/seal-1.json").exists())

    def test_busy_store_refuses_without_waiting_or_starting_another_copy(self):
        self.seal()
        fd = os.open(self.store / "seal.lock", os.O_RDWR)
        try:
            api.fcntl.flock(fd, api.fcntl.LOCK_EX | api.fcntl.LOCK_NB)
            with self.assertRaisesRegex(ValueError, "busy"):
                self.seal(seal_id="seal-2")
            self.assertFalse((self.store / "staging/seal-2").exists())
        finally:
            os.close(fd)

    def test_unsupported_platform_refuses_instead_of_following_paths(self):
        with patch.object(api, "_SUPPORTED", False):
            with self.assertRaisesRegex(ValueError, "adapter unavailable"):
                self.seal()
        self.assertEqual(list(self.store.iterdir()), [])

    def test_returned_receipt_mutation_does_not_change_saved_result(self):
        first = self.seal()
        first["receipt"]["scope"]["names"].clear()
        self.assertEqual(self.seal()["receipt"]["scope"]["names"], self.names)
