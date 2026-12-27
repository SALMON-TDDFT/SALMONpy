"""Synthetic admission tests without a native library or physical calculation."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from test_ace_production_agreement import Gather
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from salmonpy.errors import InputError
from shared_hse_probe_checks import create_models, managed, run_rounds, create_states, configure_group, verify_pseudos, load_verified, stage, attach


def _record(path, data):
    return dict(library=str(path), sha256=sha256(data).hexdigest(), schema="salmonpy.fast-hse-mpi/1",
                status="built-and-audited", origin_sha256="a"*64)


class ProbeChecks(TestCase):
    world = SimpleNamespace(allgather=lambda value: [value])

    def test_group_requirements(self):
        for first, present, second, expected in (
            (False, False, True, (False, False, False)),
            (True, False, False, (True, True, True)),
            (True, True, False, (True, True, False)),
            (False, True, True, (True, False, True)),
            (True, True, True, (True, True, True)),
        ):
            for group, enabled in enumerate(expected):
                configure = Mock()
                configure_group(self.world, None, configure, group, first, present, second)
                configure.assert_called_once_with(None, symmetry=enabled)

    def test_unsupported_and_peer_failure(self):
        with self.assertRaisesRegex(InputError, "unsupported"):
            configure_group(self.world, None, Mock(side_effect=InputError("unsupported")),
                            0, False, True, True)
        with self.assertRaisesRegex(InputError, "preparation failed"):
            verify_pseudos(self.world, [], ["missing input"])
        peer = SimpleNamespace(allgather=lambda value: [value, "other group rejected"])
        with self.assertRaisesRegex(InputError, "other group rejected"):
            verify_pseudos(peer, [])

    def test_pseudo_changed_missing_or_ambiguous(self):
        with TemporaryDirectory() as root:
            work = Path(root)
            path = work / "pseudo1_rps.dat"
            path.write_bytes(b"original")
            manifest = ((path.name, sha256(b"original").hexdigest()),)
            verify_pseudos(self.world, [(work, manifest)])
            for invalid in ((), manifest * 2):
                with self.assertRaisesRegex(InputError, "mismatch"):
                    verify_pseudos(self.world, [(work, invalid)])
            path.write_bytes(b"modified")
            with self.assertRaisesRegex(InputError, "mismatch"):
                verify_pseudos(self.world, [(work, manifest)])
            with self.assertRaisesRegex(InputError, "FileNotFoundError"):
                verify_pseudos(self.world, [(work / "missing", manifest)])

    def test_invalid_audit_never_loads(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "mock"
            path.write_bytes(b"fixture")
            record = Path(root) / "record"
            for key in ("schema", "status", "origin_sha256", "sha256"):
                loader = Mock()
                record.write_text(json.dumps(dict(_record(path, b"fixture"), **{key: "bad"})), encoding="utf-8")
                with self.assertRaises(InputError):
                    load_verified(self.world, record, loader, Mock(), group=0)
                loader.assert_not_called()

    def test_collective_startup(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "mock"
            path.write_bytes(b"fixture")
            good = Path(root) / "record"
            bad = Path(root) / "bad"
            for target, raw in ((good, b"fixture"), (bad, b"wrong")):
                target.write_text(json.dumps(_record(path, raw)),
                                  encoding="utf-8")
            for fault in ("verification", "loading", "configuration", "registry protocol",
                          "native attachment", "registry creation", None):
                with self.subTest(fault=fault):
                    gather = Gather(3)
                    def run(rank):
                        world = SimpleNamespace(allgather=gather.endpoint(rank))
                        def check(name):
                            if rank == 0 and fault == name:
                                raise RuntimeError(name)
                        loader = Mock(side_effect=lambda _: check("loading"))
                        try:
                            record, lib = load_verified(world, bad if rank == 0 and fault == "verification"
                                                        else good, loader, lambda _: check("configuration"), group=rank)
                            stage(world, "registry protocol", lambda: check("registry protocol") if rank == 0 else None)
                            def factory(context, library, digest):
                                self.assertEqual(context.group.role, "material")
                                check("native attachment")
                            attach(world, world, record, factory)
                            stage(world, "registry creation", lambda: check("registry creation") if rank == 0 else None)
                        except InputError as exc:
                            return str(exc), loader.call_count
                        return None, loader.call_count
                    with ThreadPoolExecutor(max_workers=3) as pool:
                        results = list(pool.map(run, range(3)))
                    self.assertEqual(len(set(results)), 1)
                    message, loads = results[0]
                    self.assertEqual(loads, 0 if fault == "verification" else 1)
                    if fault:
                        self.assertIn(fault, message)
                    else:
                        self.assertIsNone(message)

    def test_group_library_identity_before_loading(self):
        with TemporaryDirectory() as tmp:
            records = []
            for index in range(2):
                path = Path(tmp) / str(index)
                data = bytes([index])
                path.write_bytes(data)
                record = path.with_suffix(".json")
                record.write_text(json.dumps(_record(path, data)), encoding='utf-8')
                records.append(record)
            for mismatch in (True, False):
                gather = Gather(6)
                def run(rank):
                    world = SimpleNamespace(allgather=gather.endpoint(rank))
                    group = rank // 2
                    index = int(group != 0 or (mismatch and rank == 1))
                    loader = Mock()
                    if mismatch:
                        with self.assertRaisesRegex(InputError, "differs within group"):
                            load_verified(world, records[index], loader, Mock(), group=group)
                        loader.assert_not_called()
                    else:
                        load_verified(world, records[index], loader, Mock(), group=group)
                        loader.assert_called_once()
                with ThreadPoolExecutor(max_workers=6) as pool:
                    list(pool.map(run, range(6)))

    def test_unequal_state_rounds(self):
        for failure in (None, (0, 2), (3, 0)):
            gather = Gather(6)
            def run(rank):
                world = SimpleNamespace(allgather=gather.endpoint(rank))
                def create(index, execution_mode):
                    if (rank, int(index)) == failure:
                        raise ValueError("injected")
                    return SimpleNamespace(index=index, close=Mock())
                model = SimpleNamespace(new_state=Mock(side_effect=create))
                specs = [(model, 1, "checked")] * (4 if rank < 2 else 1)
                if failure is None:
                    self.assertEqual([s.index for s in create_states(world, rank // 2, specs)],
                                     [str(i) for i in range(len(specs))])
                else:
                    with self.assertRaisesRegex(InputError, "injected"):
                        create_states(world, rank // 2, specs)
                    self.assertEqual(model.new_state.call_count, min(len(specs), failure[1]+1))
            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(run, range(6)))

    def test_optimized_probe_keeps_all_checks(self):
        import ast
        source = Path(__file__).with_name("test_shared_fast_hse_performance_mpi.py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        self.assertFalse(any(isinstance(node, ast.Assert) for node in ast.walk(tree)))
        compile(tree, str(source), "exec", optimize=1)

    def test_creation_rollback_and_combined_cleanup_errors(self):
        for phase in ("create", "step", "save", "restore", "compare", "close"):
            with self.subTest(phase=phase):
                gather = Gather(6)
                def run(rank):
                    world = SimpleNamespace(allgather=gather.endpoint(rank))
                    group = rank // 2
                    closed = []
                    def resource(name):
                        def release():
                            closed.append(name)
                            if rank == 0 and name == "1" and phase in ("compare", "close"):
                                raise ValueError("close failed")
                        return SimpleNamespace(close=release)
                    def create(index, execution_mode):
                        if phase == "create" and group == 1 and index == "1":
                            raise ValueError("create failed")
                        return resource(index)
                    def operations():
                        for name in ("step", "save", "restore"):
                            def call():
                                if rank == 2 and phase == name:
                                    raise ValueError(name + " failed")
                            yield name, call
                        if phase == "compare" and rank == 4:
                            raise AssertionError("compare failed")
                    specs = [(SimpleNamespace(new_state=create), 1, "checked")] * 2
                    with self.assertRaisesRegex(InputError, phase + " failed") as failure:
                        with managed(world, group, "registry", [resource("registry")]), \
                             managed(world, group, "model", [resource("model")]):
                            states = create_states(world, group, specs)
                            with managed(world, group, "state", states):
                                run_rounds(world, group, operations())
                    if phase == "compare":
                        self.assertIn("close failed", str(failure.exception))
                    expected = ["0"] if phase == "create" and group == 1 else ["1", "0"]
                    self.assertEqual(closed, expected + ["model", "registry"])
                with ThreadPoolExecutor(max_workers=6) as pool:
                    list(pool.map(run, range(6)))

    def test_partial_state_blocks_parent_detach(self):
        from salmonpy._shared_hse import NativeFastHSEModel
        for size in (2, 6):
            gather = Gather(size)
            def run(rank):
                world = SimpleNamespace(size=2, allgather=gather.endpoint(rank))
                group = rank // 2
                native = SimpleNamespace(context=SimpleNamespace(solver_comm=world),
                                         closed=False, _live=lambda: None, close=Mock())
                model = NativeFastHSEModel(native, None, Path("."), .01, 8, "hse_taylor4", "id", ())
                model._attempted = True
                def create(index, execution_mode):
                    if rank == 1:
                        raise ValueError("injected")
                    handle = object()
                    model._states.add(handle)
                    return SimpleNamespace(close=lambda: model._states.remove(handle))
                model.new_state = create
                owner = SimpleNamespace(close=Mock())
                with self.assertRaisesRegex(InputError, "partial group allocation"):
                    with managed(world, group, "attachment", [owner]), managed(world, group, "model", [model]):
                        create_states(world, group, [(model, 1, None)])
                self.assertEqual(native.close.call_count, int(group != 0))
                self.assertEqual(owner.close.call_count, int(group != 0))
                self.assertEqual(model.closed, group != 0)
                self.assertEqual(len(model._states), int(rank == 0))
            with ThreadPoolExecutor(max_workers=size) as pool:
                list(pool.map(run, range(size)))

    def test_model_construction_failure_stops_all_groups(self):
        for failed_tag in ("first", "second", "control"):
            gather = Gather(6)
            def run(rank):
                group = rank // 2
                world = SimpleNamespace(allgather=gather.endpoint(rank))
                calls = []
                models = []
                owner = SimpleNamespace(close=Mock())
                def factory(tag, source, symmetry):
                    calls.append(tag)
                    if tag == failed_tag and rank == (3 if tag == "control" else 1):
                        raise ValueError("injected constructor")
                    model = SimpleNamespace(close=Mock())
                    models.append(model)
                    return model
                with self.assertRaisesRegex(InputError, "injected constructor"):
                    with managed(world, group, "attachment", [owner]), managed(world, group, "model", models):
                        create_models(world, group, factory, ("a", True), ("b", False))
                affected = 1 if failed_tag == "control" else 0
                self.assertEqual(owner.close.call_count, int(group != affected))
                self.assertEqual("second" in calls, group == 0 and failed_tag == "second")
                if group != affected:
                    self.assertFalse(models)
            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(run, range(6)))
