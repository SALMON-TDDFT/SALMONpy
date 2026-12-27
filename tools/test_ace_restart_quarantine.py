"""Restart exercises use only temporary records and in-memory MPI doubles."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from salmonpy._hse_allocation_record import AllocationRecord
from salmonpy._hse_quarantine import _quarantine
from salmonpy.fast_hse_mpi import supervised_allocations
from salmonpy._hse_registry import NativeFastHSERegistry, _ModelLease
from salmonpy._shared_hse import NativeFastHSEModel
from salmonpy.errors import RuntimeFailure
from test_ace_production_agreement import Gather


class RestartQuarantine(unittest.TestCase):
    def generation(self, resource, *, route="state", reason=None, fault=None,
                   root=None, group_name="alpha", omitted=(), swapped=(), other=None, resource_dir=None, lost=(), supervised=True, required=(), unmanaged=()):
        # Each invocation starts with empty ownership and communication state.
        group = Gather(3)
        calls = []

        def boundary(lib, comm, work, fn, *args):
            calls.append(comm.rank)
            if fn is lib.sp_fast_hse_handle_init:
                args[-2]._obj.value = 7
            elif fn is lib.sp_fast_hse_handle_label:
                args[1].value = b"mock"
            elif fn is lib.sp_fast_hse_close:
                return 11 if fault == comm.rank else 0
            elif fn is not lib.sp_fast_hse_info:
                raise AssertionError("unexpected native entry")
            return 0

        def participant(rank):
            comm = NS(size=3, rank=rank, allgather=group.endpoint(rank))
            native = NS(context=NS(solver_comm=comm, group_name=group_name), _live=lambda: None, closed=False)
            supplied = None if rank in omitted else other if rank in swapped else resource
            manager = NS(_hse_managed=supervised and rank not in unmanaged, work_root=root, _hse_resource_dir=None if rank in lost else resource_dir,
                         _hse_allocation_record=copy(supplied), _create=Mock(
                side_effect=AssertionError("model factory reached")))
            pool = NativeFastHSERegistry(manager, native, None)
            owner = native if route == "standalone" else _ModelLease(pool)
            lib = Mock()
            lib.sp_io_directory_protocol.return_value = 3
            lib.sp_io_directory_enter.return_value = 0
            lib.sp_io_directory_leave.return_value = None
            model = NativeFastHSEModel(owner, lib, work, .01, 8, "hse_taylor4",
                                       "same", manifest, manager=manager)
            if reason:
                for request in (lambda: pool.open_model(None, .01) if route == "registry"
                                else model.new_state(), model.new_state):
                    with self.assertRaisesRegex(RuntimeFailure, reason):
                        request()
                self.assertFalse(hasattr(manager, "_hse_managed_roster"))
                self.assertFalse(hasattr(native, "_hse_allocation_roster"))
                manager._create.assert_not_called()
            else:
                state = model.new_state()
                if fault is None:
                    state.close()
                    self.assertTrue(state.closed)
                else:
                    with self.assertRaisesRegex(RuntimeFailure, "native close failed"):
                        state.close()

        def run(rank):
            with supervised_allocations() if rank in required else nullcontext():
                participant(rank)

        with patch.dict(_quarantine._held, clear=True), patch(
                "salmonpy._native_group._directory_call", new=boundary):
            # Keep model input independent of the resource records under test.
            with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=3) as workers:
                work = Path(tmp)
                raw = b"&functional xc='hse06' /\n&parallel nproc_k=3 /"
                (work / 'inputfile').write_bytes(raw)
                manifest = (('inputfile', sha256(raw).hexdigest()),)
                list(workers.map(run, range(3)))
            records = _quarantine.report()
            if reason:
                self.assertEqual(calls, [])
                self.assertEqual(len(records), 3)
                for row in records:
                    self.assertEqual(row["phase"], "allocation_agreement_unknown")
                    self.assertIn(reason, row["reason"])
                    if lost:
                        if len(lost) < 3:
                            self.assertIn(f"at ranks {list(lost)}", row["reason"])
                    elif resource_dir is not None:
                        self.assertIn(str(resource_dir), row["reason"])
                    elif omitted or swapped:
                        if omitted:
                            self.assertIn(f"persistent record unspecified at ranks {list(omitted)}", row["reason"])
                        if swapped:
                            self.assertIn(f"persistent record mismatch at ranks {list(swapped)}", row["reason"])
                    elif resource is not None:
                        self.assertIn(str(resource.directory), row["reason"])
            elif fault is not None:
                self.assertEqual(len(records), 3)
            else:
                self.assertFalse(records)
            return records

    def test_supervisor_rejects_unmanaged_route(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for route in ("state", "registry", "standalone"):
                for required in ((0,), (0, 1, 2)):
                    for missing in ((1,), (0, 1, 2)):
                        with self.subTest(route=route, required=required, missing=missing):
                            rows = self.generation(None, root=root, route=route, required=required,
                                                   unmanaged=missing, reason="unmanaged allocation rejected")
                            for row in rows:
                                self.assertIn(f"at ranks {list(missing)}", row["reason"])
            self.assertEqual(list(root.iterdir()), [])
            self.generation(None, root=root, supervised=False)
            fresh = AllocationRecord.issue(root)
            self.generation(fresh, root=root, resource_dir=fresh.directory, required=(0, 1, 2))

    def test_supervision_scope_and_entry_guards(self):
        from salmonpy.fast_hse_mpi import NativeFastHSEBackend
        from salmonpy._hse_quarantine import _supervision_required
        from salmonpy.errors import InputError

        backend = NativeFastHSEBackend.__new__(NativeFastHSEBackend)
        backend.shared_model = backend.registry_model = False
        backend._decomposition = None
        comm = NS(allgather=lambda v: [v])
        ctx = NS(solver_comm=comm)
        self.assertFalse(_supervision_required())
        with self.assertRaisesRegex(RuntimeError, "scope exit"):
            with supervised_allocations():
                with supervised_allocations():
                    self.assertTrue(_supervision_required())
                for entry in (lambda: backend.open_model(None, .01, ctx),
                              lambda: backend.open_registry(ctx),
                              lambda: backend.create_state(None, 0, .01, ctx)):
                    with self.assertRaisesRegex(InputError, "unmanaged allocation rejected"):
                        entry()
                raise RuntimeError("scope exit")
        self.assertFalse(_supervision_required())

    def test_cached_registry_inherits_requirement(self):
        from salmonpy.fast_hse_mpi import NativeFastHSEBackend
        backend = NativeFastHSEBackend.__new__(NativeFastHSEBackend)
        backend.registry_model = True
        backend._execution_mode = "checked"
        backend._hse_managed = False
        backend.sha256, backend.work_root, backend.allow_symmetry = "mock", None, False
        comm = NS(size=1, allgather=lambda v: [v])
        native = NS(context=NS(solver_comm=comm), _live=lambda: None, closed=False)
        registry = NativeFastHSERegistry(copy(backend), native, None)
        ctx = NS(group_resources={"salmonpy.fast-hse.registry/1": registry})
        backend._hse_required = True
        with patch.dict(_quarantine._held, clear=True):
            with self.assertRaisesRegex(RuntimeFailure, "unmanaged allocation rejected"):
                backend.open_group(None, .01, ctx)
            self.assertEqual(len(_quarantine.report()), 1)

    def test_total_identity_loss(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            for route in ("state", "registry", "standalone"):
                for root in (None, base):
                    with self.subTest(route=route, root=root):
                        self.generation(None, root=root, route=route,
                                        reason="supervised HSE allocation identity unavailable")
            self.assertEqual(list(base.iterdir()), [])
            self.generation(None, root=base, supervised=False)
            new = AllocationRecord.issue(base)
            self.generation(new, root=base, resource_dir=new.directory)

    def test_supervisor_directory_lost(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            root = base / "work"
            root.mkdir()
            first = AllocationRecord.issue(base)
            self.generation(first, root=root, fault=1, resource_dir=first.directory)
            original = AllocationRecord(first.directory)
            new = AllocationRecord.issue(base)
            before = {p: p.read_bytes() for p in base.rglob("*") if p.is_file()}
            for route in ("state", "registry", "standalone"):
                for lost in ((0,), (1, 2), (0, 1, 2)):
                    for selected in (original, None, new):
                        with self.subTest(route=route, lost=lost, selected=selected):
                            self.generation(selected, route=route, root=root, lost=lost,
                                            resource_dir=first.directory,
                                            reason="supervisor resource_dir missing")
                # With a different root, only the resource-side claim survives.
                self.generation(original, route=route, root=base, lost=(0, 1, 2),
                                reason="supervisor resource_dir missing")
            self.assertEqual(before, {p: p.read_bytes() for p in base.rglob("*") if p.is_file()})
            self.generation(new, root=root, group_name="beta", resource_dir=new.directory)

    def test_restart_binding_changes(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            for case in ("root", "group", "both", "missing", "truncated", "bitflip",
                         "reverse_missing", "reverse_corrupt"):
                root = base / case
                root.mkdir()
                record = AllocationRecord.issue(base)
                self.generation(record, root=root, fault=1, resource_dir=record.directory)
                binding, = root.glob(".hse-allocation-*")
                if case.startswith("reverse_"):
                    binding = record.directory / "binding"
                if case in ("missing", "reverse_missing"):
                    binding.unlink()
                elif case == "truncated":
                    binding.write_bytes(b"broken")
                elif case in ("bitflip", "reverse_corrupt"):
                    data = binding.read_bytes()
                    binding.write_bytes(bytes([data[0] ^ 1]) + data[1:])
                if case in ("root", "both"):
                    root = base / (case + "-moved")
                    root.mkdir()
                name = "other" if case in ("group", "both") else "alpha"
                reason = {"root": "work root changed", "group": "solver group changed",
                          "both": "work root changed", "missing": "missing HSE resource binding",
                          "reverse_missing": "missing HSE resource binding"
                          }.get(case, "corrupt HSE resource binding")
                old = AllocationRecord(record.directory)
                fresh = AllocationRecord.issue(base)
                before = {p: p.read_bytes() for p in base.rglob("*") if p.is_file()}
                for route in ("state", "registry", "standalone"):
                    for selected in (old, None, fresh):
                        with self.subTest(case=case, route=route, selected=selected):
                            self.generation(selected, root=root, group_name=name, route=route,
                                            resource_dir=old.directory, reason=reason)
                self.assertEqual(before, {p: p.read_bytes() for p in base.rglob("*") if p.is_file()})

    def test_restart_record_selection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            target, other = AllocationRecord.issue(root), AllocationRecord.issue(root)
            self.generation(target, root=root, fault=1)
            self.generation(other, root=root, group_name="beta")
            target, other = AllocationRecord(target.directory), AllocationRecord(other.directory)
            fresh = AllocationRecord.issue(root)
            before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            for route in ("state", "registry", "standalone"):
                for ranks in ((0, 1, 2), (1,)):
                    with self.subTest(route=route, ranks=ranks):
                        self.generation(target, root=root, route=route, omitted=ranks,
                                        reason="persistent record unspecified")
                        for wrong in (other, fresh):
                            self.generation(target, root=root, route=route, swapped=ranks,
                                            other=wrong, reason="persistent record mismatch")
                self.generation(target, root=root, route=route, omitted=(0,), swapped=(2,),
                                other=other, reason="persistent record unspecified")
                self.generation(target, root=root, route=route, reason="persistent resource roster mismatch")
            self.assertEqual(before, {p: p.read_bytes() for p in root.rglob("*") if p.is_file()})
            self.generation(fresh, root=root, group_name="gamma")

    def test_process_state_lost(self):
        with TemporaryDirectory() as root:
            for rank in range(3):
                resource = AllocationRecord.issue(root)
                self.generation(resource, fault=rank)
                directory = resource.directory
                del resource
                original = (directory / "roster").read_bytes()
                for route in ("state", "registry", "standalone"):
                    with self.subTest(rank=rank, route=route):
                        self.generation(AllocationRecord(directory), route=route,
                                        reason="persistent resource roster mismatch")
                        self.assertEqual((directory / "roster").read_bytes(), original)
                self.generation(AllocationRecord.issue(root))

    def test_session_cannot_substitute_record(self):
        from salmonpy.fast_hse_mpi import NativeFastHSEBackend
        from salmonpy.errors import InputError

        with TemporaryDirectory() as root:
            backend = NativeFastHSEBackend.__new__(NativeFastHSEBackend)
            backend.registry_model = True
            backend.sha256, backend.work_root, backend.allow_symmetry = "mock", root, False
            other = copy(backend)
            backend._hse_allocation_record = AllocationRecord.issue(root)
            other._hse_allocation_record = AllocationRecord.issue(root)
            registry = NS(backend=other, open_model=Mock())
            context = NS(group_resources={"salmonpy.fast-hse.registry/1": registry})
            with self.assertRaisesRegex(InputError, "resource record differs"):
                backend.open_group(None, .01, context)
            registry.open_model.assert_not_called()
            backend.shared_model = backend.registry_model = False
            with self.assertRaisesRegex(InputError, "shared model or registry"):
                backend.create_state(None, None, .01, context)

    def test_missing_or_corrupt_record(self):
        with TemporaryDirectory() as root:
            directory = AllocationRecord.issue(root).directory
            path = directory / "roster"
            self.generation(AllocationRecord(directory), reason="persistent resource record missing")
            self.assertFalse(path.exists())
            path.write_bytes(bytes(64))
            self.generation(AllocationRecord(directory), reason="persistent resource record corrupt")
            self.assertEqual(path.read_bytes(), bytes(64))
