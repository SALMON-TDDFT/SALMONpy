"""Exercise diagnostic wiring with fake candidates and scripted votes only."""
import ast
import json
from ace_transfer_check import compare, indices
from copy import copy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np

from ace_diagnostic_route import Diagnostic
from prepare_ace_route import instrument
import test_ace_handle_trial as abi


def mock_route(source, candidate_type, vote):
    # Keep the generated control flow, replace all solver imports and the
    # coordinator before compiling. No production module is imported or run.
    tree = ast.parse(instrument(source))
    fn, = [n for n in tree.body if getattr(n, "name", "") == "_restore_protected"]
    fn.name = "simulate"
    fn.body = [n for n in fn.body if not (isinstance(n, ast.ImportFrom) and n.module.startswith("salmonpy"))]
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and node.id == "restore_checkpoint":
            node.id = "mock_vote"
    env = dict(np=np, Path=Path, NativeRestoreCandidate=candidate_type, mock_vote=vote,
               CheckpointTarget=lambda cap, **kw: NS(**kw), CheckpointState=NS,
               _StepAdapter=NS, RuntimeFailure=RuntimeError, _state_filename=lambda *args: "unused")
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<mock votes>", "exec"), env)
    return env["simulate"]


class Route(unittest.TestCase):
    def setUp(self):
        self.abi = abi.Client()
        self.abi.setUp()
        self.events = []
        self.fault = None
        self.world = NS(rank=1, size=2, allgather=self.gather)
        self.response = NS(context=NS(group=NS(name="matter"), plan=NS(point_ids=[10])),
                           states={10: self.abi.owner}, _adapters={10: NS()}, failed=False)
        self.abi.owner.checkpoint_protocol = "salmonpy.direct-state/1"
        names = [f"worker-{i}-point-10.bin" for i in range(1, 5)]
        group = dict(role="material", ranks=[1, 2, 3, 4], point_ids=[10])
        self.manifest = dict(step=47, compatibility=dict(groups=[group]),
                             files={n: sha256(n.encode()).hexdigest() for n in names})
        self.raw = json.dumps(self.manifest).encode()
        digest = sha256(self.raw).hexdigest()
        rows = []
        for i, name in enumerate(names):
            x = 1 + 4 * (i % 2)
            orb = 1 + i // 2
            rows.append(dict(rank=i, path=name, sha256=self.manifest["files"][name], manifest=digest,
                             bounds=[[x, x+3], [1, 8], [1, 8], [orb, orb]]))
        grid = (8, 8, 8, 2)
        owners = [x//4 + 2*orb for x, y, z, orb in indices(grid)]
        ref = self.abi.ref
        report = dict(sources=rows, reverse_order=True, assembly_control=compare(ref, ref, owners, grid, 8),
                      metadata_sha256={k: sha256(v).hexdigest() for k, v in ref.metadata.items()})
        assembly = json.dumps(report).encode()
        self.plan = Diagnostic(abi.TRIAL, 1, 10, digest, sha256(assembly).hexdigest(),
                               assembly=assembly, reference=ref, donors=owners)
        self.signature = {"participants": [{}, {
            "groups": [{"role": "material", "ranks": [1], "point_ids": [10]}],
            "states": {"10": {"backend": {"decomposition": [1]*5, "electronic_repartition": "hse-k-orbital/4"}}},
        }]}
        self.source = (Path(__file__).resolve().parents[1] / "salmonpy/_coupled_checkpoint.py").read_text(encoding="utf-8")
        self.shards = {10: names}
        self.layouts = {10: [1, 2, 2, 1, 1]}

    def gather(self, value):
        self.events.append("vote")
        remote = "remote failure" if self.fault == "peer_post" and self.events.count("vote") == 3 else None
        return [remote, value]

    def run_case(self):
        events = self.events
        fault = self.fault

        class Candidate:
            def __init__(self, owner, symbol, path):
                self.owner = owner
                self.fn = getattr(owner.lib, symbol)

            def stage(self):
                events.append("stage")
                if fault == "stage":
                    raise RuntimeError("stage fault")
                return self

            def discard(self):
                events.append("discard")

            def publish(self):
                events.append("publish")
                if fault == "publish":
                    raise RuntimeError("publish fault")

        def vote(*args, **kw):
            if kw["local_error"]:
                raise ValueError(kw["local_error"])
            target = kw["states"][10]
            try:
                target.stage_restore()
                events.append("ready")
                if fault == "peer_stage":
                    raise RuntimeError("peer stage fault")
            except Exception:
                target.discard_restore(None)
                raise

        simulate = mock_route(self.source, Candidate, vote)
        self.plan.admit(self.world, self.manifest, self.raw, self.signature, self.shards, self.layouts)
        data = dict(step=47, response_A=[[0]*3], J=[[0]*3], states={"10": {"current": [0]*3}})
        compatibility = {"participants": [{}, {"states": {"10": {}}}], "groups": []}
        with self.plan:
            return simulate(self.world, NS(response=self.response, field=None), Path("mock"), data, compatibility,
                            None, diagnostic=self.plan, electronic_shards=self.shards, electronic_source_layouts=self.layouts)

    def test_success(self):
        self.assertEqual(self.run_case(), 47)
        self.abi.assert_calls("begin", 2, 4)
        self.assertEqual(self.events, ["stage", "ready", "publish", "vote", "vote", "vote"])
        report = self.plan.report["observation"]
        self.assertEqual(report["status"], "verified")
        self.assertEqual(len(report["comparisons"]), 3)

    def test_prevote_difference(self):
        self.abi.mutate = 2
        with self.assertRaisesRegex(RuntimeError, "staged ACE differs"):
            self.run_case()
        self.assertEqual(self.events, ["stage", "discard"])
        self.abi.assert_calls("begin", 2, "cancel")

    def test_peer_stage_failure(self):
        self.fault = "peer_stage"
        with self.assertRaisesRegex(RuntimeError, "peer stage"):
            self.run_case()
        self.assertEqual(self.events, ["stage", "ready", "discard"])
        self.abi.assert_calls("begin", 2, "cancel")

    def test_publication_failure(self):
        self.fault = "publish"
        with self.assertRaisesRegex(RuntimeError, "native publication"):
            self.run_case()
        self.assertTrue(self.response.failed)
        self.assertEqual(self.plan.report["publication"], "unknown_or_partial")
        self.abi.assert_calls("begin", 2, "cancel")
        self.assertNotIn("discard", self.events)

    def test_published_difference(self):
        self.abi.mutate = 4
        with self.assertRaisesRegex(RuntimeError, "after publication"):
            self.run_case()
        self.assertEqual(self.plan.report["publication"], "completed")
        self.assertTrue(self.response.failed)
        self.assertNotIn("discard", self.events)
        self.abi.assert_calls("begin", 2, 4)

    def test_other_rank_votes_without_observer(self):
        self.world.rank = 0
        self.world.allgather = lambda value: [value, "peer mismatch"]
        self.plan.require_binding(0)
        with self.assertRaisesRegex(RuntimeError, "after publication"):
            self.plan.postcheck(self.world, self.response)
        self.assertTrue(self.response.failed)
        self.abi.assert_calls()

    def test_bad_manifest(self):
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.plan.admit(self.world, {"step": 47}, b"foreign", self.signature, self.shards, self.layouts)
        self.abi.assert_calls()

    def test_missing_donor(self):
        self.shards[10].pop()
        with self.assertRaisesRegex(ValueError, "donor"):
            self.run_case()
        self.abi.assert_calls()

    def test_stage_exception(self):
        self.fault = "stage"
        with self.assertRaisesRegex(RuntimeError, "stage fault"):
            self.run_case()
        self.assertEqual(self.events, ["stage", "discard"])
        self.abi.assert_calls("begin", "cancel")

    def test_entry_routes_only_to_protected_repartition(self):
        tree = ast.parse(instrument(self.source))
        entry, = [n for n in tree.body if getattr(n, "name", "") == "diagnose_ace_transfer"]
        env = dict(subcycled_signature=lambda w, c, saving: (w, c, saving),
                   checkpoint=lambda *args, **kwargs: (args, kwargs))
        exec(compile(ast.Module(body=[entry], type_ignores=[]), "<mock entry>", "exec"), env)
        args, kw = env["diagnose_ace_transfer"](self.world, self.response, "mock", self.plan)
        self.assertEqual(args[-1], (self.world, self.response, False))
        self.assertEqual(kw, dict(diagnostic=self.plan, restore=True, protected=True, repartition=True))

    def test_receiver_must_be_single_rank(self):
        self.signature["participants"][1]["groups"][0]["ranks"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "single full-k"):
            self.run_case()
        self.abi.assert_calls()

    def test_peer_postcheck_failure(self):
        self.fault = "peer_post"
        with self.assertRaisesRegex(RuntimeError, "remote failure"):
            self.run_case()
        self.assertTrue(self.response.failed)
        self.assertNotIn("discard", self.events)

    def test_reuse_rejected(self):
        self.run_case()
        with self.assertRaisesRegex(ValueError, "reused"):
            self.run_case()
        self.abi.assert_calls("begin", 2, 4)

    def test_reference_tampering_before_stage(self):
        for name, reason in (("report", "report hash"), ("values", "array mismatch"),
                             ("metadata", "metadata mismatch"), ("owner", "coverage mismatch"),
                             ("order", "order mismatch"), ("manifest", "manifest mismatch")):
            with self.subTest(name=name):
                self.setUp()
                if name == "report":
                    self.plan.assembly += b" "
                elif name == "values":
                    self.plan.reference.arrays["ace.factors"] = bytes(131072)
                elif name == "metadata":
                    self.plan.reference.metadata["history[3].coeff"] = bytes(16)
                elif name == "owner":
                    self.plan.donors[0] = 2
                elif name == "order":
                    self.shards[10].reverse()
                else:
                    self.manifest["step"] = 46
                with self.assertRaisesRegex(ValueError, reason):
                    self.run_case()
                self.assertEqual(self.events, [])
                self.abi.assert_calls()

    def test_reference_snapshot(self):
        self.plan.admit(self.world, self.manifest, self.raw, self.signature, self.shards, self.layouts)
        self.plan.reference.arrays.clear()
        self.plan.donors.clear()
        self.assertEqual(len(self.plan._sample.arrays), 9)
        self.assertEqual(len(self.plan._owners), 1024)

    def test_source_drift(self):
        with self.assertRaises(ValueError):
            instrument(self.source.replace("stage_restore=candidate.stage", "stage_restore=other"))


if __name__ == "__main__":
    unittest.main()
