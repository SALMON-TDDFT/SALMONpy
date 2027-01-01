"""Offline research preparation must never become calculation permission."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from salmonpy.errors import InputError


def comparison():
    option = {
        'fixed_and_changed': 'Keep the material; compare grid resolutions.',
        'benefits': 'Resolve the requested observable.',
        'risks': 'Resolution error remains unmeasured.',
        'applicability': 'Only the stated geometry.',
        'cost': {'kind': 'unknown', 'basis': 'No measurement yet.', 'source': 'none'},
        'figures': [{'quantity': 'current', 'x': 'time', 'y': 'current', 'reference': 'fine grid'}],
        'criteria': {'status': 'undecided', 'description': 'Human selects the tolerance.'},
    }
    return {'accuracy': option, 'lower_cost': dict(option)}


def proposal():
    return {
        'conditions': {'grid': [8, 8, 8]},
        'cases': ['reference'],
        'resources': {'mpi_ranks': 1, 'threads': 1, 'memory': 'unknown'},
        'endpoint': 'Save results and stop for review.',
        'comparison': comparison(),
    }


class ResearchJsonTests(unittest.TestCase):
    def test_strict_read_without_reserializing_plain_records(self):
        from salmonpy import research
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'research.json'
            path.write_text('["日本語", 1e-300, -0.0]', encoding='utf-8')
            with patch.object(json, 'dumps', side_effect=AssertionError):
                self.assertEqual(research._read(path), ['日本語', 1e-300, -0.0])
            path.write_text(r'"\uD83D\ude00"', encoding='utf-8')
            self.assertEqual(research._read(path), '\U0001f600')
            for raw in ('[1e999]', '-1e999', 'NaN', 'Infinity', '{"x":0,"x":1}',
                        r'{"\ud800":0}', r'["\uDFFF"]'):
                path.write_text(raw, encoding='utf-8')
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    research._read(path)


@unittest.skipUnless(os.name == 'posix', 'Research writes currently require POSIX locking')
class ResearchFixture(unittest.TestCase):
    """Shared setup and helpers without inheritable test methods."""

    def setUp(self, *, prepare_project=True):
        self.assertIsNotNone(importlib.util.find_spec('salmonpy.research'),
                             'offline research harness is not implemented')
        from salmonpy import research
        self.api = research
        # Synthetic terminal tests model the human's own terminal, not an AI tool shell.
        cleared = patch.dict(os.environ, {name: '' for name in research._AGENT_MARKERS})
        cleared.start()
        self.addCleanup(cleared.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'input.json'
        self.source.write_text('{"value": 1}', encoding='utf-8')
        if not prepare_project:
            return  # The subclass prepares its own project in this workspace.
        self.project = self.root / 'project'
        prepared = self.api.prepare(self.project, task_id='research_crystal_workflow',
                                    purpose='Compare an observable without launching a solver.')
        self.prepared_project_id = prepared['project_id']

    def stage(self, plan=None, code=None):
        return self.api.propose(self.project, proposal() if plan is None else plan,
                                inputs=self.source, code=code)

    def ready(self):
        result = self.stage()
        self.api.inspect(self.project)
        return result


class ResearchTests(ResearchFixture):
    def test_prepare_exports_skill_and_task_without_mpi(self):
        state = self.api.status(self.project)
        self.assertFalse(state['solver_started'])
        self.assertFalse(state['approval_available'])
        self.assertEqual(state['task_id'], 'research_crystal_workflow')
        self.assertTrue((self.project / 'skill' / 'SKILL.md').is_file())
        with self.assertRaises(FileExistsError):
            self.api.prepare(self.project, task_id='research_gs_workflow', purpose='Other')

    def test_unsupported_preparation_record_is_rejected(self):
        path = self.project / 'research.json'
        original = path.read_bytes()
        for field, value in (('schema', 'salmonpy.research-preparation/3'),
                             ('schema', None),
                             ('generation', -1),
                             ('generation', 'one'),
                             ('proposals', [])):
            state = json.loads(original)
            state[field] = value
            path.write_bytes(self.api._bytes(state))
            with self.assertRaises(InputError):
                self.api.status(self.project)
        path.write_bytes(original)
        self.assertEqual(self.api.status(self.project)['task_id'], 'research_crystal_workflow')

    def test_proposal_is_detached_and_copies_inputs(self):
        plan = proposal()
        result = self.stage(plan)
        plan['cases'].append('unapproved')
        self.source.write_text('{"value": 2}', encoding='utf-8')
        self.assertEqual(self.api.status(self.project)['proposals'][result['id']]['plan']['cases'],
                         ['reference'])
        self.assertEqual(json.loads((self.project / result['input_path']).read_text(encoding='utf-8')),
                         {'value': 1})

    def test_comparison_gaps_prevent_display(self):
        plan = proposal()
        plan['comparison']['accuracy'] = {}
        result = self.stage(plan)
        self.assertTrue(result['gaps'])
        self.api.inspect(self.project)
        with self.assertRaisesRegex(ValueError, 'comparison|incomplete'):
            self.api.display(self.project)
        self.assertIsNone(self.api.status(self.project)['displayed'])

    def test_unknown_cost_and_not_applicable_option_are_not_banned(self):
        plan = proposal()
        plan['comparison']['lower_cost'] = {
            'status': 'not_applicable', 'reason': 'Would remove requested physics.',
            'applicability': 'This experiment only.', 'uncertainty': 'Cost is unknown.',
        }
        self.stage(plan)
        audit = self.api.inspect(self.project)
        self.assertEqual(audit['status'], 'passed')
        shown = self.api.display(self.project)
        self.assertFalse(shown['human_approved'])
        self.assertTrue(shown['not_checked'])

    def test_audit_does_not_execute_user_code(self):
        code = self.root / 'calculation.py'
        marker = self.root / 'should-not-exist'
        code.write_text('from pathlib import Path\nPath(' + repr(str(marker)) +
                        ').write_text("ran", encoding="utf-8")\n', encoding='utf-8')
        self.stage(code=code)
        report = self.api.inspect(self.project)
        self.assertFalse(report['code_executed'])
        self.assertFalse(marker.exists())

    def test_conditional_import_visible_without_blocking_review(self):
        code = self.root / 'driver.py'
        code.write_text("""def main(rank):
    if rank == 0: import hashlib
    if rank == 0: print(hashlib)
""", encoding='utf-8')
        self.stage(code=code)
        report = self.api.inspect(self.project)
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['warnings'][0]['line'], 3)
        packet = self.api.display(self.project)
        self.assertFalse(packet['human_approved'])
        self.assertTrue(any('hashlib' in item for item in packet['not_checked']))

    def test_late_import_blocks_display_before_launch(self):
        code = self.root / 'driver.py'
        code.write_text("""import hashlib
def main(rank):
    digest = hashlib.sha256(b'fixture')
    if rank == 0:
        import hashlib
main(0)
""", encoding='utf-8')
        self.stage(code=code)
        report = self.api.inspect(self.project)
        self.assertEqual(report['status'], 'failed')
        self.assertFalse(report['code_executed'])
        error = report['errors'][0]
        self.assertEqual((error['type'], error['line']), ('UnboundLocalError', 3))
        self.assertIn('hashlib', error['message'])
        with self.assertRaisesRegex(ValueError, 'audit'):
            self.api.display(self.project)

    def test_mpi_errors_block_display_before_launch(self):
        code = self.root / 'job.py'
        code.write_text("""ctx = SimpleNamespace(solver_comm=comm, closed=False, _dependents=0)
with backend.open(ctx) as session:
    with session.run(model) as state:
        if comm.rank == 0: print(state.info)
        state.export_archive(path)
""", encoding='utf-8')
        self.stage(code=code)
        report = self.api.inspect(self.project)
        self.assertEqual(report['status'], 'failed')
        self.assertFalse(report['code_executed'])
        self.assertEqual([e['line'] for e in report['errors']], [1, 4])
        with self.assertRaisesRegex(ValueError, 'audit'):
            self.api.display(self.project)

    def test_bad_json_audit_blocks_display(self):
        self.source.write_text('{"value": NaN}', encoding='utf-8')
        self.stage()
        self.assertEqual(self.api.inspect(self.project)['status'], 'failed')
        with self.assertRaisesRegex(ValueError, 'audit'):
            self.api.display(self.project)

    def test_snapshot_edit_and_checker_change_reject_stale_audit(self):
        staged = self.ready()
        path = self.project / staged['input_path']
        original = path.read_bytes()
        path.write_bytes(b'{"value": 99}')
        with self.assertRaisesRegex(ValueError, 'snapshot'):
            self.api.display(self.project)
        path.write_bytes(original)
        with patch.object(self.api, '_checker_identity', return_value={'changed': True}):
            with self.assertRaisesRegex(ValueError, 'audit'):
                self.api.display(self.project)

    def test_display_tracks_exact_revision_and_does_not_approve(self):
        first = self.ready()
        shown = self.api.display(self.project)
        self.assertEqual(shown['proposal_id'], first['id'])
        self.assertEqual(shown['proposal_sha256'], first['sha256'])
        second = self.stage()
        state = self.api.status(self.project)
        self.assertEqual(state['displayed']['proposal_id'], first['id'])
        self.assertEqual(state['latest'], second['id'])
        self.assertFalse(state['human_approved'])
        with self.assertRaisesRegex(ValueError, 'audit'):
            self.api.display(self.project)

    def test_copied_project_is_readable_but_not_writable(self):
        self.ready()
        other = self.root / 'copy'
        shutil.copytree(self.project, other)
        self.assertTrue(self.api.status(other)['read_only'])
        with self.assertRaisesRegex(ValueError, 'identity|read.only'):
            self.api.propose(other, proposal(), inputs=self.source)

    def test_import_does_not_load_mpi_or_numerical_modules(self):
        script = (
            'import sys, ctypes; import salmonpy; from unittest.mock import patch;\n'
            'with patch.object(ctypes, "CDLL", side_effect=AssertionError("library load")):\n'
            ' import salmonpy.research\n'
            ' assert "mpi4py.MPI" not in sys.modules\n'
            ' assert "salmonpy.fdtd" not in sys.modules\n'
        )
        result = subprocess.run([sys.executable, '-c', script],
                                cwd=Path(__file__).resolve().parents[2], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr.decode('utf-8'))

    def test_checker_covers_loaded_sources_and_package_reads(self):
        from salmonpy import preparation
        import io
        self.stage()
        package = Path(preparation.__file__).parent
        opened = set()
        original = preparation.check_job
        real_open = io.open

        def observe(path, *args, **kwargs):
            if isinstance(path, (str, Path)) and Path(path).is_relative_to(package):
                opened.add(Path(path).relative_to(package).as_posix())
            return real_open(path, *args, **kwargs)

        def monitored(*args):
            with patch('io.open', side_effect=observe), patch('builtins.open', side_effect=observe):
                (package / 'pseudopotential_catalog.json').read_bytes()
                return original(*args)

        with patch.object(preparation, 'check_job', side_effect=monitored):
            self.api.inspect(self.project)
        state = self.api.status(self.project)
        checker = state['proposals'][state['latest']]['audit']['checker']
        self.assertIn('pseudopotential_catalog.json', opened)
        self.assertLessEqual(opened, set(checker['data']))
        for name, module in sys.modules.copy().items():
            if name.startswith('salmonpy.') and getattr(module, '__file__', None):
                self.assertIn(Path(module.__file__).relative_to(package).as_posix(), checker['sources'])
        self.assertEqual(checker['python'], f'{sys.implementation.name}-{sys.version_info.major}.{sys.version_info.minor}')
        with patch.object(sys, 'version', 'different patch and build'):
            self.api.display(self.project)

    def test_package_data_drift_during_check_prevents_publication(self):
        self.stage()
        original = Path.read_bytes
        reads = []

        def changing(path):
            data = original(path)
            if path.name == 'pseudopotential_catalog.json':
                reads.append(path)
                if len(reads) > 1:
                    return data + b' '
            return data

        with patch.object(Path, 'read_bytes', changing):
            with self.assertRaisesRegex(ValueError, 'checker changed'):
                self.api.inspect(self.project)
        state = self.api.status(self.project)
        self.assertIsNone(state['proposals'][state['latest']]['audit'])

    def test_modified_audit_report_is_rejected(self):
        self.ready()
        path = self.project / 'research.json'
        state = json.loads(path.read_text(encoding='utf-8'))
        state['proposals'][state['latest']]['audit']['report']['not_checked'] = []
        path.write_text(json.dumps(state), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'audit'):
            self.api.display(self.project)

    def test_audit_time_snapshot_change_preserves_previous_record(self):
        staged = self.stage()
        before = self.api.status(self.project)
        from salmonpy.preparation import check_job

        def changing(*args, **kwargs):
            report = check_job(*args, **kwargs)
            (self.project / staged['input_path']).write_text('{}', encoding='utf-8')
            return report

        with patch('salmonpy.preparation.check_job', side_effect=changing):
            with self.assertRaisesRegex(ValueError, 'snapshot'):
                self.api.inspect(self.project)
        self.assertEqual(self.api.status(self.project), before)

    def test_failed_state_replace_retains_previous_state(self):
        before = self.api.status(self.project)
        with patch.object(self.api.os, 'replace', side_effect=OSError('synthetic disk failure')):
            with self.assertRaises(OSError):
                self.stage()
        self.assertEqual(self.api.status(self.project), before)

    def test_concurrent_proposals_preserve_both_generations(self):
        self.stage()
        script = ('import json,sys; from salmonpy.research import propose; '
                  'propose(sys.argv[1],json.loads(sys.argv[3]),inputs=sys.argv[2])')
        args = [sys.executable, '-c', script, str(self.project), str(self.source), json.dumps(proposal())]
        processes = [subprocess.Popen(args, cwd=Path(__file__).resolve().parents[2],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
        for process in processes:
            out, err = process.communicate(timeout=30)
            self.assertEqual(process.returncode, 0, err.decode('utf-8'))
        state = self.api.status(self.project)
        self.assertEqual(len(state['proposals']), 3)
        self.assertEqual(state['generation'], 3)

    def test_cli_never_accepts_or_executes(self):
        self.ready()
        from io import StringIO
        for operation in ('accept', 'execute'):
            with self.subTest(operation=operation), patch('sys.stderr', new_callable=StringIO):
                self.assertEqual(self.api.main([operation, str(self.project)]), 2)
        self.assertFalse(self.api.status(self.project)['human_approved'])
        self.assertFalse(self.api.status(self.project)['solver_started'])


if __name__ == '__main__':
    unittest.main()
