"""CI policy checks; Python3.12+ and PyYAML, no solver or GS execution."""
import fnmatch
import importlib.util
import json
import sys
import subprocess
import tempfile
from types import ModuleType
from unittest.mock import patch
from pathlib import Path
import tomllib
import unittest
import yaml

ROOT=Path(__file__).resolve().parents[1]


def workflow(name):
    # BaseLoader follows YAML string keys, including GitHub's unquoted `on`.
    return yaml.load((ROOT/'.github/workflows'/name).read_text(encoding='utf-8'),Loader=yaml.BaseLoader)


class CIConfiguration(unittest.TestCase):
    def test_all_platforms_and_python_versions_keep_wheel_checks(self):
        wheel=workflow('ld-wheels.yml')['jobs']['wheels']
        self.assertEqual(set(wheel['strategy']['matrix']['os']),
                         {'ubuntu-22.04','windows-2022','macos-15'})
        config=tomllib.loads((ROOT/'pyproject.toml').read_text(encoding='utf-8'))['tool']['cibuildwheel']
        self.assertIn('--suite core',config['test-command'])
        self.assertEqual(config.get('test-extras',[]),[])
        for version in ('310','311','312','313','314'):
            identifier='cp'+version+'-manylinux_x86_64'
            self.assertTrue(any(fnmatch.fnmatchcase(identifier,p) for p in config['build'].split()))
            selected=dict(config)
            for override in config['overrides']:
                if fnmatch.fnmatchcase(identifier,override['select']):selected.update(override)
            self.assertIn('--suite '+('full' if version=='312' else 'core'),selected['test-command'])
            self.assertEqual(selected.get('test-extras',[]),['bands','plot'] if version=='312' else [])

    def test_single_python_keeps_full_suite_on_each_os(self):
        jobs = workflow('ld-wheels.yml')['jobs']
        self.assertEqual(jobs['static']['outputs']['single_python'], '${{ steps.plan.outputs.single_python }}')
        self.assertEqual(jobs['sdist']['outputs']['single_python'], '${{ needs.static.outputs.single_python }}')
        steps = jobs['wheels']['steps']
        limit = next(s for s in steps if 'CIBW_BUILD=' in s.get('run', ''))
        build = next(s for s in steps if s.get('uses', '').startswith('pypa/cibuildwheel@'))
        self.assertLess(steps.index(limit), steps.index(build))
        self.assertEqual(limit['if'], "needs.sdist.outputs.single_python == 'true'")
        self.assertIn('CIBW_BUILD=cp312-*', limit['run'])
        upload = next(s for s in steps if s.get('uses', '').startswith('actions/upload-artifact@'))
        self.assertEqual(upload['with']['retention-days'], '1')
        config = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
        self.assertEqual(config['tool']['cibuildwheel']['build'].split(),
                         ['cp310-*', 'cp311-*', 'cp312-*', 'cp313-*', 'cp314-*'])
        self.assertIn('$GITHUB_ENV', limit['run'])

    def test_matrix_builds_the_shared_checked_sdist(self):
        jobs=workflow('ld-wheels.yml')['jobs']
        steps = jobs['static']['steps']
        check_index = next(i for i, step in enumerate(steps)
                           if 'check_manual_catalog.py' in step.get('run', ''))
        dependency_index = next(i for i, step in enumerate(steps)
                                if 'pip install' in step.get('run', '')
                                and 'numpy' in step['run'].split())
        self.assertLess(dependency_index, check_index)
        self.assertIn('sdist',jobs['wheels']['needs'])
        download=next(s for s in jobs['wheels']['steps'] if s.get('uses','').startswith('actions/download-artifact@'))
        self.assertEqual(download['with']['name'],'ld-sdist')
        archive = next(s for s in jobs['sdist']['steps'] if s.get('uses', '').startswith('actions/upload-artifact@'))
        self.assertEqual(archive['with']['name'], download['with']['name'])
        self.assertEqual(archive['with']['retention-days'], '1')
        build=next(s for s in jobs['wheels']['steps'] if s.get('uses','').startswith('pypa/cibuildwheel@'))
        self.assertIn('needs.sdist.outputs.archive',build['with']['package-dir'])
        serial='\n'.join(s.get('run','') for s in steps + jobs['sdist']['steps'])
        self.assertIn('test_wheel_native_hash.py',serial)
        self.assertIn('test_installed_ld.py',serial)
        self.assertIn('test_ci_configuration.py',serial)
        self.assertIn('check_source_portability.py', serial)
        upload=next(s for s in jobs['wheels']['steps'] if s.get('uses','').startswith('actions/upload-artifact@'))
        self.assertIn('wheelhouse/*.whl.sha256',upload['with']['path'])

    def test_physics_campaigns_remain_manual_and_worker_is_consolidated(self):
        for name in ('runtime-bundles.yml','nlcc-consistency.yml'):
            self.assertEqual(set(workflow(name)['on']),{'workflow_dispatch'})
        nickel='\n'.join(s.get('run','') for s in workflow('nlcc-consistency.yml')['jobs']['nlcc']['steps'])
        self.assertIn('test_nickel_soc.py',nickel)
        self.assertEqual(nickel.count('python -m salmonpy.runtime build'),2)
        self.assertFalse((ROOT/'.github/workflows/tddft-worker.yml').exists())
        bundled=workflow('runtime-bundles.yml')
        self.assertEqual(bundled['on']['workflow_dispatch']['inputs']['scope']['options'],['bundle','worker'])
        matrix=bundled['jobs']['bundle']['strategy']['matrix']['os']
        self.assertIn("inputs.scope == 'worker'",matrix)
        self.assertEqual([json.loads(part) for part in matrix.split("'") if part.startswith('[')],
                         [['ubuntu-22.04'], ['ubuntu-22.04', 'macos-15']])
        steps=bundled['jobs']['bundle']['steps']
        worker=next(s for s in steps if s.get('name')=='Standalone TDDFT worker regression')
        self.assertEqual(worker['if'],"inputs.scope == 'worker'")
        self.assertEqual(sum(s.get('name')=='Explicit build using the public command' for s in steps),1)
        commands='\n'.join(s.get('run','') for s in steps)
        self.assertIn('test_runtime_preparation.py',commands)
        self.assertIn('relocation-test',commands)
        self.assertIn('SALMONPY_TEST_PC=y',commands)
        logs=next(s for s in steps if s.get('name')=='Build diagnostics')['with']['path']
        self.assertIn('worker-check/**/run.log',logs)
        self.assertNotIn('worker-check/*\n',logs)

    def test_source_portability_checks_boundaries_and_explicit_text_encodings(self):
        path = ROOT/'tools/check_source_portability.py'
        self.assertTrue(path.is_file(), 'source portability checker is missing')
        spec = importlib.util.spec_from_file_location('portability_checker', path)
        checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        valid = "print *, '" + 'x'*121 + "'"
        self.assertEqual(len(valid), 132)
        self.assertEqual(checker.fortran_issues(valid, 'x.f90'), [])
        self.assertTrue(checker.fortran_issues(valid+'x', 'x.f90'))
        self.assertEqual(checker.fortran_issues('!'+200*'x', 'x.f90'), [])
        for directive in ('!$omp', '!$acc'):
            self.assertTrue(checker.fortran_issues(directive+140*'x', 'x.f90'))
        self.assertEqual(checker.fortran_issues("x=1 !"+200*'x', 'x.f90'), [])
        self.assertTrue(checker.fortran_issues("print *, '"+50*'あ'+"'", 'x.f90'))
        self.assertTrue(checker.python_issues('def main():\n    pass\n', 'x.py'))
        entry = ('def main():\n'
                 '    from salmonpy.config import _configure_cli_streams\n'
                 '    _configure_cli_streams()\n')
        self.assertEqual(checker.python_issues(entry, 'x.py'), [])
        for code in ("p.read_text()", "p.write_text('日本語')",
                     "p.read_text(encoding=None)", "p.open()", "open(path)"):
            with self.subTest(code=code):
                self.assertTrue(checker.python_issues(code, 'x.py'))
        for code in ("p.read_text(encoding='utf-8')", "p.read_text('ascii')",
                     "p.write_text('日本語', encoding='utf-8')", "p.read_bytes()",
                     "p.open('rb')", "p.open(encoding='utf-8')",
                     "opener.open(request)", "OutputArchive.open(path)"):
            with self.subTest(code=code):
                self.assertEqual(checker.python_issues(code, 'x.py'), [])

    def test_research_harness_lightweight_checks(self):
        steps = workflow('ld-wheels.yml')['jobs']['static']['steps']
        harness = [step for step in steps if 'test_research*.py' in step.get('run', '')]
        self.assertEqual(len(harness), 1)
        self.assertEqual(harness[0]['if'], "steps.plan.outputs.harness == 'true'")
        self.assertIn('unittest discover -s salmonpy/tests', harness[0]['run'])
        for script in ('test_ci_plan.py', 'test_ci_configuration.py',
                       'check_source_portability.py', 'build_contract_registry.py',
                       'check_manual_catalog.py'):
            check = next(step for step in steps if script in step.get('run', ''))
            self.assertNotIn('if', check)

    def test_ld_selection_and_gate(self):
        workflow_data = workflow('ld-wheels.yml')
        self.assertFalse(workflow_data['on']['pull_request'])
        jobs = workflow_data['jobs']
        self.assertEqual(jobs['python']['strategy']['matrix']['os'],
                         jobs['wheels']['strategy']['matrix']['os'])
        for job, flag in [('python', 'python'), ('sdist', 'wheels')]:
            self.assertEqual(jobs[job]['needs'], 'static')
            self.assertEqual(jobs[job]['if'], f"needs.static.outputs.{flag} != 'false'")
        self.assertEqual(jobs['wheels']['needs'], ['sdist'])
        commands = [s.get('run', '') for s in jobs['python']['steps']]
        self.assertIn('python tools/run_source_regression.py', commands)
        self.assertNotIn('python -m build', commands)
        gate = jobs['coverage']
        self.assertEqual(set(gate['needs']), {'static', 'python', 'sdist', 'wheels'})
        self.assertEqual(gate['if'], 'always()')
        script = gate['steps'][0]['run']
        for source, wheels in [('false','false'), ('true','false'), ('false','true')]:
            results = {'static': {'outputs': {'python': source, 'wheels': wheels}, 'result': 'success'}}
            for job in ('python', 'wheels', 'sdist'):
                enabled = source if job == 'python' else wheels
                results[job] = {'result': 'success' if enabled == 'true' else 'skipped'}
            def verify(ok):
                import os
                proc = subprocess.run([sys.executable, '-c', '\n'.join(script.splitlines()[1:-1])],
                                      env=dict(os.environ, RESULTS=json.dumps(results)),
                                      capture_output=True, timeout=10)
                self.assertEqual(proc.returncode == 0, ok, proc.stderr)
            verify(True)
            for item in results.values():
                saved = item['result']
                for outcome in ('failure', 'cancelled', 'skipped'):
                    if outcome != saved:
                        item['result'] = outcome
                        verify(False)
                item['result'] = saved
            del results['static']['outputs']['python']
            verify(False)

    def test_wheel_deadlines(self):
        jobs=workflow('ld-wheels.yml')['jobs']
        self.assertEqual(jobs['sdist']['timeout-minutes'], '10')
        self.assertIn("matrix.os == 'macos-15' && 25 || 35", jobs['wheels']['timeout-minutes'])

    def test_installed_runner_watchdog(self):
        # A hard exit must affect only this disposable interpreter.
        code = """
import sys, threading, unittest
from unittest.mock import patch
import test_installed_ld as runner
watch = runner.faulthandler.dump_traceback_later
def fast(seconds, **kwargs):
    print('deadline', seconds, flush=True)
    watch(0.25, **kwargs)
class Fixture(unittest.TestCase):
    def test_case(self):
        if sys.argv[1] == 'hang':
            threading.Event().wait(4)
        elif sys.argv[1] == 'fail':
            self.fail('ordinary failure')
if sys.argv[1] == 'hang':
    Fixture.__module__ = 'test_checkpoint_frames'
with patch.object(runner.faulthandler, 'dump_traceback_later', fast):
    result = unittest.TextTestRunner(verbosity=2, resultclass=runner.TimedResult).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Fixture))
threading.Event().wait(0.4)
print('finished')
sys.exit(0 if result.wasSuccessful() else 2)
"""
        for mode, status in [('ok', 0), ('fail', 2), ('hang', 1)]:
            with self.subTest(mode=mode):
                run = subprocess.run([sys.executable, '-B', '-c', code, mode],
                                     cwd=ROOT/'tools', capture_output=True, timeout=10)
                self.assertEqual(run.returncode, status, run.stderr)
                self.assertIn(b'deadline 120' if mode=='hang' else b'deadline 60', run.stdout)
                self.assertEqual(b'finished' in run.stdout, mode!='hang')
                self.assertIn(b'test_case', run.stderr)
                self.assertEqual(b'Timeout' in run.stderr, mode=='hang')

    def test_installed_runner_selects_core_and_rejects_missing_tests(self):
        spec=importlib.util.spec_from_file_location('installed_runner',ROOT/'tools/test_installed_ld.py')
        runner=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)  # No installed package or numerical import.
        required = {
            'test_public_api.py', 'test_ld.py', 'test_sbe.py',
            'test_manual.py', 'test_sdm.py',
        }
        self.assertTrue(required <= set(runner.CORE_PATTERNS))
        names=[Path(p).stem for p in runner.CORE_PATTERNS]+['test_extra']
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules):
            folder=Path(tmp)/'salmonpy/tests';folder.mkdir(parents=True)
            for name in names:
                sys.modules.pop(name,None)
                (folder/(name+'.py')).write_text('import unittest\nclass Example(unittest.TestCase):\n def test_ok(self):pass\n', encoding='utf-8')
            # Model the installed wheel without putting the checkout on sys.path.
            installed = ModuleType('salmonpy')
            installed.__path__ = []
            sys.modules['salmonpy'] = installed
            for name in ('salmonpy.tests', 'tools'):
                sys.modules.pop(name, None)
            tools = Path(tmp) / 'tools'
            tools.mkdir()
            (folder / 'fixture_only.py').write_text('value = 42', encoding='utf-8')
            (tools / 'offline_only.py').write_text('value = 42', encoding='utf-8')
            (folder / 'test_extra.py').write_text(
                'import unittest\nfrom fixture_only import value\n'
                'from tools import offline_only\n'
                'class Example(unittest.TestCase):\n'
                '    def test_ok(self): self.assertEqual(value, offline_only.value)\n',
                encoding='utf-8')
            previous=list(sys.path)
            try:
                self.assertEqual(runner.build_suite(Path(tmp),'core').countTestCases(),len(names)-1)
                self.assertNotIn('salmonpy.tests', sys.modules)
                suite = runner.build_suite(Path(tmp), 'full')
                self.assertEqual(suite.countTestCases(), len(names))
                result = unittest.TestResult()
                suite.run(result)
                self.assertTrue(result.wasSuccessful(), result.errors + result.failures)
                self.assertNotIn('salmonpy.tests', sys.modules)
                self.assertIs(sys.modules['salmonpy'], installed)
                self.assertEqual(installed.__path__, [])
                self.assertNotIn(str(Path(tmp).resolve()), sys.path)
                with self.assertRaisesRegex(RuntimeError, 'Unexpected test namespace'):
                    runner._test_namespace('tools', folder)
                (folder/runner.CORE_PATTERNS[0]).unlink()
                with self.assertRaisesRegex(RuntimeError,'missing'):
                    runner.build_suite(Path(tmp),'core')
            finally:sys.path[:]=previous

    def test_source_contract_is_preserved_but_ci_runs_only_for_pull_requests(self):
        native=workflow('native-contract.yml')
        for name in ('ld-wheels.yml', 'native-contract.yml'):
            self.assertEqual(set(workflow(name)['on']), {'pull_request'})
        paths = native['on']['pull_request']['paths']
        required_paths = ['runtime/source.json', 'tools/build_embedded_tddft.py',
                          'tools/check_forbidden_eigensolvers.py', 'tests/native/host_abi.c']
        required_paths += list(json.loads((ROOT/'runtime/source.json').read_text(encoding='utf-8'))['shared_kernels'])
        for path in required_paths:
            self.assertTrue(any(fnmatch.fnmatchcase(path, pattern) for pattern in paths), path)
        commands='\n'.join(s.get('run','') for s in native['jobs']['query-and-parser']['steps'])
        for required in ('git archive HEAD','test_runtime_sources.py','check_forbidden_eigensolvers.py',
                         'build_embedded_tddft.py','--abi-contract','--parser-host --ranks 2'):
            self.assertIn(required,commands)
        for name in ('ld-wheels.yml','native-contract.yml'):
            concurrency=workflow(name)['concurrency']
            self.assertEqual(concurrency['cancel-in-progress'], 'true')
            self.assertIn('github.event.pull_request.number', concurrency['group'])
            self.assertIn('github.workflow',concurrency['group'])


if __name__=='__main__':unittest.main()
