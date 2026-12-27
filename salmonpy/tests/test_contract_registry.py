"""Registry claims require named implementation and refusal-test evidence."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import salmonpy
import unittest

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless((ROOT / "tools/build_contract_registry.py").is_file(),
                     "registry regeneration requires the source checkout")
class ContractRegistryTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location(
            "build_contract_registry", ROOT / "tools/build_contract_registry.py"
        )
        self.tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.tool)
        self.definitions = json.loads(
            (ROOT / "tools/contract_definitions.json").read_text(encoding='utf-8')
        )

    def test_generated_registry_matches_and_unproved_claims_are_reported(self):
        actual = self.tool.build(ROOT, self.definitions)
        expected = json.loads((ROOT / "salmonpy/contracts.json").read_text(encoding='utf-8'))
        self.assertEqual(actual, expected)
        self.assertEqual(actual["contracts"]["salmonpy.time/2"]["enforcement"], "enforced")
        units = actual["contracts"]["salmonpy.units/1"]
        self.assertEqual(units["enforcement"], "declared")
        self.assertEqual(units["kind"], "descriptor")
        self.assertEqual(actual["review_needed"], [])
        self.assertEqual(actual['contracts']['salmonpy.communication/1']['kind'], 'report')
        self.assertEqual(actual['contracts']['salmonpy.communication/1']['enforcement'], 'declared')
        self.assertEqual(actual['contracts']['salmonpy.direct-state/1']['kind'], 'interface')
        self.assertEqual(actual['contracts']['salmonpy.band-run/1']['kind'], 'report')
        for schema in ('salmonpy.snapshot/1', 'salmonpy.outputs/1',
                       'salmonpy.research-record/1', 'salmonpy.coupled-checkpoint-index/1',
                       'salmonpy.field-substeps-history/1', 'salmonpy.materials/1',
                       'salmonpy.input-bundle/1', 'salmonpy.gs/1', 'salmonpy.gs/2',
                       'salmonpy.material-sources/1', 'salmonpy.fdtd-coordinates/1',
                       'salmonpy.fdtd-coordinate-input/1', 'salmonpy.coordinate-fdtd-direct/1',
                       'salmonpy.coordinate-fdtd-mpi-direct/2', 'salmonpy.fdtd-field-stream/1',
                       'salmonpy.point-checkpoint/1', 'salmonpy.point-snapshot/1',
                       'salmonpy.runtimes/1', 'salmonpy.runtime/1', 'salmonpy.runtime-job/1',
                       'salmonpy.structure-batch/1', 'salmonpy.structure-batch-results/1',
                       'salmonpy.point-run/1', 'salmonpy.tddft-checkpoint/1',
                       'salmonpy.isolated-tddft-checkpoint/3', 'salmonpy.isolated-direct/1',
                       'salmonpy.molecular-mpi-checkpoint/2', 'salmonpy.native-direct/4',
                       'salmonpy.direct-state/1', 'salmonpy.band-run/1',
                       'salmonpy.optical-materials/1', 'salmonpy.pseudopotential-catalog/1',
                       'salmonpy.pseudopotential-download/1', 'salmonpy.grid-scan/1',
                       'salmonpy.dt-scan/1', 'salmonpy.k-scan/1',
                       'salmonpy.nlcc-forces/1', 'salmonpy.nlcc-native-validation/1',
                       'salmonpy.isolated-worker-validation/5', 'salmonpy.isolated-near-field-validation/1',
                       'salmonpy.solid-field-validation/1', 'salmonpy.charge-density-validation/1',
                       'salmonpy.orbital-magnetic-validation/1', 'salmonpy.grid-stream-validation/1',
                       'salmonpy.near-eh-validation/3', 'salmonpy.grid-field-validation/1',
                       'salmonpy.native-layers/1', 'salmonpy.native-tddft-materials/1',
                       'salmonpy.local-grid-plan/1', 'salmonpy.molecular-em-direct/1',
                       'salmonpy.molecular-feedback-direct/1', 'salmonpy.native-scf-disk/1',
                       'salmonpy.scf-rebuild/2', 'salmonpy.native-scf-memory/1',
                       'salmonpy.gs-native-export/1', 'salmonpy.retained-gs-export/1',
                       'salmonpy.retained-gs-reexport/1', 'salmonpy.gs-gamma-bundle/1',
                       'salmonpy.gs-serial-bundle/1', 'salmonpy.example/1',
                       'salmonpy.eh-centered-current/1', 'salmonpy.field-substeps-held-current/1',
                       'salmonpy.field-substeps-linear-current/1', 'salmonpy.molecular-drive/1',
                       'salmonpy.molecular-transfer/1', 'salmonpy.molecular-clock/1',
                       'salmonpy.mixed-identity/1', 'salmonpy.native-replay/2',
                       'salmonpy.one-way-molecular-mpi/1', 'salmonpy.fdtd-molecule-stream/1',
                       'salmonpy.packet-coupling/1', 'salmonpy.retained-gs-import/1',
                       'salmonpy.si-intro/1', 'salmonpy.si-intro-preparation/1',
                       'salmonpy.eh-native/1', 'salmonpy.tddft-native/2',
                       'salmonpy.fast-hse-kmpi-native/3', 'salmonpy.fast-hse-worker-native/2'):
            with self.subTest(schema=schema):
                self.assertEqual(actual['contracts'][schema]['enforcement'], 'enforced')
                self.assertNotIn(schema, [item['schema'] for item in actual['review_needed']])


    def test_false_evidence_and_unclassified_schema_are_rejected(self):
        # The full registry is regenerated above. Exercise mutations on the
        # real timing source and refusal test without rescanning unrelated files.
        schema = "salmonpy.time/2"
        evidence = next(item for item in self.definitions[schema]["evidence"]
                        if item["check"] == "salmonpy/timing.py:TimeSpec.from_dict")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative in ("salmonpy/timing.py", "salmonpy/tests/test_timing.py"):
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((ROOT / relative).read_bytes())
            definitions = {schema: dict(self.definitions[schema], evidence=[evidence])}
            valid = self.tool.build(root, definitions)
            self.assertEqual(valid["contracts"][schema]["enforcement"], "enforced")
            for key, value, reason in (
                ("check", "salmonpy/timing.py:missing", "missing evidence symbol"),
                ("test", "salmonpy/tests/test_timing.py:CheckLoopTests.missing", "missing evidence symbol"),
                ("test", "salmonpy/tests/test_timing.py:TimeSpecTests.test_record_is_json",
                 "test has no refusal assertion"),
            ):
                with self.subTest(key=key, value=value):
                    changed = copy.deepcopy(definitions)
                    changed[schema]["evidence"][0][key] = value
                    with self.assertRaisesRegex(ValueError, reason):
                        self.tool.build(root, changed)
            with self.assertRaisesRegex(ValueError, "classification"):
                self.tool.build(root, {})

        sync_spec = importlib.util.spec_from_file_location(
            "sync_manual_contracts", ROOT / "tools/check_manual_catalog.py"
        )
        sync = importlib.util.module_from_spec(sync_spec)
        sync_spec.loader.exec_module(sync)
        from salmonpy.manual import load
        data = load()
        task = next(item for item in data['tasks'] if item['id'] == 'macro_field')
        task['api'].append('salmonpy.maxwell.missing_api')
        task['contract_bindings']['salmonpy.time/2'][0]['api'] = 'salmonpy.maxwell.missing_api'
        paths = sorted((ROOT / 'salmonpy/manual_catalog').rglob('*.json'))
        before = {path: path.read_bytes() for path in paths}
        with self.assertRaisesRegex(ValueError, "missing API binding"):
            sync.validate_contract_references(ROOT, data)
        self.assertEqual({path: path.read_bytes() for path in paths}, before)

    def test_discovery_tracks_named_constants_without_importing_code(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "salmonpy").mkdir()
            (root / "salmonpy/sample.py").write_text(
                "raise RuntimeError('must not import')\n"
                "SCHEMA = 'salmonpy.sample/1'\n"
                "def read(record):\n"
                "    if record['schema'] != SCHEMA: raise ValueError('schema')\n"
            , encoding='utf-8')
            result = self.tool.discover(root)
            self.assertEqual(result["salmonpy.sample/1"]["readers"],
                             ["salmonpy/sample.py:read"])


class InstalledRegistryTests(unittest.TestCase):
    def test_packaged_registry_distinguishes_declarations_from_evidence(self):
        package = Path(salmonpy.__file__).resolve().parent
        registry = json.loads((package / "contracts.json").read_text(encoding='utf-8'))
        self.assertEqual(registry["schema"], "salmonpy.contract-registry/1")
        self.assertGreaterEqual(len(registry["contracts"]), 121)
        self.assertEqual(registry["contracts"]["salmonpy.units/1"]["enforcement"], "declared")
        for record in registry["contracts"].values():
            self.assertEqual(record["enforcement"] == "enforced", bool(record["evidence"]))
            for evidence in record["evidence"]:
                self.assertTrue(all(evidence[key] for key in ("scope", "check", "test")))


class ReportRefusalEvidenceTests(unittest.TestCase):
    def test_failed_status_is_refusal_but_passed_status_is_not(self):
        import ast
        import importlib.util
        tool_path = Path(__file__).resolve().parents[2]/'tools/build_contract_registry.py'
        spec = importlib.util.spec_from_file_location('report_registry', tool_path)
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        self.assertTrue(tool._has_refusal_assertion(ast.parse("self.assertEqual(report['status'], 'failed')")))
        self.assertFalse(tool._has_refusal_assertion(ast.parse("self.assertEqual(report['status'], 'passed')")))
        self.assertFalse(tool._has_refusal_assertion(ast.parse("self.assertEqual(other, 'failed')")))
        self.assertTrue(tool._has_refusal_assertion(ast.parse("self.assertRaises(ValueError)")))
