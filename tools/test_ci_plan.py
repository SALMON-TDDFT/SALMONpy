import subprocess
import unittest
from unittest.mock import patch

import ci_plan as plan


def diff(*paths):
    return b''.join(b':100644 100644 abc1234 def1234 M\0' + p.encode() + b'\0' for p in paths)


class Selection(unittest.TestCase):
    def test_docs(self):
        self.assertEqual(plan.select(diff('docs/example.md'))[0], {'static'})

    def test_document_changes(self):
        for header in (b':000000 100644 0000000 abc1234 A', b':100644 000000 abc1234 0000000 D'):
            for path, expected in [('docs/notes.md', {'static'}), (plan.PACKAGED_DOC, plan.FULL)]:
                self.assertEqual(plan.select(header + b'\0' + path.encode() + b'\0')[0], expected)
        solver = 'runtime/sources/solver/src/xc/exx_native.f90'
        self.assertEqual(plan.select(diff(solver, 'docs/notes.md'))[0], plan.FULL | {'single_python'})

    @patch('ci_plan.subprocess.run')
    def test_probes(self, grep):
        grep.return_value.returncode = 1
        for path in ('tools/check_example_mpi.py', 'tools/benchmark_example.py'):
            self.assertEqual(plan.select(diff(path, 'docs/notes.md'))[0], {'static'})
            self.assertEqual(plan.select(diff(path, 'salmonpy/dft.py'))[0], plan.FULL)
            self.assertEqual(plan.select(diff(path).replace(b' M', b' A'))[0], plan.FULL)
        harness = ['salmonpy/research.py', 'salmonpy/tests/test_research_chat.py']
        self.assertEqual(plan.select(diff(path, *harness))[0], plan.FULL)
        with patch('ci_plan.tomllib.loads', return_value={
            'tool': {'scikit-build': {'sdist': {'include': ['tools/benchmark_*.py']}}}
        }):
            self.assertEqual(plan.select(diff(path))[0], plan.FULL)
        for code in (0, 2):
            grep.return_value.returncode = code
            self.assertEqual(plan.select(diff(path))[0], plan.FULL)
        grep.side_effect = subprocess.TimeoutExpired('git', 10)
        self.assertEqual(plan.select(diff(path))[0], plan.FULL)

    def test_union(self):
        paths = ['salmonpy/research_gs.py', 'skills/salmonpy-optics-research/SKILL.md']
        for order in (paths, paths[::-1]):
            self.assertEqual(plan.select(diff(*order))[0],
                             plan.FULL)

    def test_source_and_distribution(self):
        status = 'salmonpy/tests/test_research_status_summary.py'
        self.assertEqual(plan.select(diff(status, 'docs/example.md'))[0], {'static', 'python'})
        for path in (plan.PACKAGED_DOC, 'salmonpy/tests/test_skill.py', 'salmonpy/skill.py',
                     'salmonpy/tests/test_research_dft_result.py',
                     'salmonpy/tests/test_dft_residual_plot.py', 'salmonpy/dft.py',
                     'salmonpy/README.md', 'salmonpy/research.py',
                     'salmonpy/manual_catalog/index.json', 'README.md'):
            for paths in ((path,), (path, status), (status, path)):
                self.assertEqual(plan.select(diff(*paths))[0], plan.FULL, paths)

    def test_packaged_documents(self):
        docs = ('salmonpy/COUPLED.en.md', 'salmonpy/COUPLED.md',
                'salmonpy/manual_catalog/tasks/runtime.json',
                'skills/salmonpy-optics-research/SKILL.md',
                'skills/salmonpy-optics-research/references/research-workflows.md')
        for paths in [(p,) for p in docs] + [docs]:
            self.assertEqual(plan.select(diff(*paths))[0], plan.FULL | {'single_python'})
        for extra in ('pyproject.toml', 'salmonpy/README.md', 'salmonpy/contracts.json',
                      'salmonpy/tests/test_skill.py', 'packaging/ld/CMakeLists.txt',
                      'salmonpy/manual_catalog/tasks/../runtime.json', 'native/abi.h'):
            self.assertEqual(plan.select(diff(*docs, extra))[0], plan.FULL)
        for change in (b' A', b' D', b' R100'):
            self.assertEqual(plan.select(diff(*docs).replace(b' M', change, 1))[0], plan.FULL)

    def test_source_inventory(self):
        for name in plan.SOURCE_ONLY:
            self.assertTrue(name.startswith('salmonpy/tests/test_research'))
            self.assertEqual(plan.select(diff(name))[0], {'static', 'python'})
            self.assertEqual(plan.select(diff(name, 'native/foo.f90'))[0], plan.FULL)
        self.assertEqual(plan.select(diff('salmonpy/tests/test_research_new.py'))[0], plan.FULL)

    def test_single_python(self):
        source = 'runtime/sources/solver/src/xc/exx_k_exchange.f90'
        for paths in [(source,), (source, 'runtime/source.json', 'runtime/source-trees/solver.json')]:
            self.assertEqual(plan.select(diff(*paths))[0], plan.FULL | {'single_python'})
        for other in ('pyproject.toml', 'salmonpy/dft.py', 'runtime/unknown.json',
                      'runtime/sources/solver/src/../other.f90', 'native/kernel.f90'):
            self.assertEqual(plan.select(diff(source, other))[0], plan.FULL)
        self.assertEqual(plan.select(diff(source).replace(b' M', b' A'))[0], plan.FULL)

    @patch('ci_plan.subprocess.check_output')
    def test_recovery_selection(self, show):
        paths = sorted(plan.RECOVERY | plan.RECOVERY_TESTS | (plan.RECOVERY_SUPPORT - {plan.RECOVERY_MPI}))
        raw = diff(*paths) + b':000000 100644 0000000 abc1234 A\0tools/test_research_recovery_mpi.py\0'
        show.return_value = b'pass'
        self.assertEqual(plan.select(raw)[0], {'static', 'recovery'})
        for other in ('pyproject.toml', 'packaging/ld/CMakeLists.txt', 'native/a.f90',
                      'runtime/sources/solver/src/a.f90', 'salmonpy/ld_c_api.f90',
                      'salmonpy/_version.py', 'salmonpy/new.py', '.github/workflows/native-contract.yml'):
            self.assertEqual(plan.select(raw + diff(other))[0], plan.FULL, other)
        for bad in (raw.replace(b'100644', b'120000', 1), raw.replace(b' M', b' D', 1),
                    diff(*sorted(plan.RECOVERY)), raw.replace(b' A', b' T')):
            self.assertEqual(plan.select(bad)[0], plan.FULL)
        for change in (b'import scipy', b'query.argtypes = [int]', b'query.restype = int',
                       b'lib.sp_step(1)', b'query = "sp_new_protocol"'):
            show.side_effect = lambda args, timeout: change if args[-1] == 'HEAD:salmonpy/coupled.py' else b'pass'
            self.assertEqual(plan.select(raw)[0], plan.FULL, change)
        show.side_effect = lambda args, timeout: b'wheels: {}' if args[-1] == 'HEAD:' + plan.LD_WORKFLOW else b'pass'
        self.assertEqual(plan.select(raw)[0], plan.FULL)

    def test_recovery_workflow(self):
        text = (plan.Path(__file__).resolve().parents[1] / plan.LD_WORKFLOW).read_text(encoding='utf-8')
        block = text.split('      - name: Coupled recovery regression')[1].split('      - name: Verify immutable')[0]
        self.assertIn("if: steps.plan.outputs.recovery == 'true'", block)
        for path in plan.RECOVERY_TESTS:
            self.assertIn(plan.Path(path).stem.removeprefix('test_'), block)
        for command in ('salmonpy.build_native', plan.RECOVERY_MPI, 'coordinate_sampling_yee_positions'):
            self.assertIn(command, block)

    def test_harness_only(self):
        paths = sorted(plan.HARNESS | plan.HARNESS_TESTS | plan.HARNESS_SUPPORT)
        self.assertEqual(plan.select(diff(*paths))[0], {'static', 'harness'})
        self.assertEqual(plan.select(diff(*paths, 'docs/notes.md'))[0], {'static', 'harness'})
        for extra in ('pyproject.toml', 'salmonpy/dft.py', 'native/foo.f90', 'salmonpy/tests/test_new.py'):
            self.assertEqual(plan.select(diff(*paths, extra))[0], plan.FULL)
        self.assertEqual(plan.select(diff(*paths).replace(b' M', b' A', 1))[0], plan.FULL)

    def test_unknown_wins(self):
        for path in ('native/foo.f90', 'pyproject.toml', 'tools/ci_plan.py',
                     'salmonpy/unknown.py', '.github/workflows/ld-wheels.yml',
                     'docs/../other.md', 'docs/a\nb.md', 'runtime/source.json'):
            self.assertEqual(plan.select(diff('docs/guide.md', path))[0], plan.FULL, path)

    def test_structural(self):
        raw = diff('docs/a.md')
        for data in (b'', raw[:-1], raw.replace(b' M', b' D') + raw.replace(b' M', b' A'),
                     raw.replace(b'100644', b'120000'), raw.replace(b' M', b' R100')):
            self.assertEqual(plan.select(data)[0], plan.FULL)

    @patch('ci_plan.subprocess.check_output')
    def test_development_matrix(self, git):
        path = 'salmonpy/fields.py'
        old = b'def scale(x): return x * 2'
        new = b'def scale(x): return x * 3'
        def preview(raw, *sources):
            git.side_effect = [b'base head', raw, *sources]
            return plan.preview('base', 'head')[0]
        reduced = plan.FULL | {'single_python'}
        self.assertEqual(preview(diff(path, 'docs/a.md'), old, new), reduced)
        self.assertEqual(preview(diff(path, 'salmonpy/tests/test_fields.py'), old, new, old, new), reduced)
        for module in ('crystal_symmetry', 'snapshots', 'session_series', 'session_notes'):
            mixed = diff('salmonpy/' + module + '.py', 'salmonpy/COUPLED.md')
            self.assertEqual(preview(mixed, old, new), reduced)
            self.assertEqual(preview(mixed, old, b'import ctypes'), plan.FULL)
        for extra in ('pyproject.toml', 'native/abi.h', 'salmonpy/geometry.py', 'requirements.txt',
                      'packaging/build.py', '.github/workflows/ld-wheels.yml', 'unknown'):
            self.assertEqual(preview(diff(path, extra)), plan.FULL)
        for changed in (b'import numpy', b'import ctypes', b'if sys.version_info: pass',
                        b'def scale(x): return x.new_method()', b'type X = int',
                        b'def scale(x): return x[*x]', b'async def scale(x): return x * 2',
                        b'def scale(x, y): pass', b'invalid !', subprocess.TimeoutExpired('git', 1)):
            self.assertEqual(preview(diff(path), old, changed), plan.FULL)
        self.assertEqual(preview(diff(path), b'def f(x): return f"{x}"',
                                 b'def f(x): return f"{ x }"'), plan.FULL)
        self.assertEqual(preview(diff(path).replace(b' M', b' A')), plan.FULL)
        solver = diff('runtime/sources/solver/src/xc/test.f90')
        self.assertEqual(preview(solver, b'x=1', b'x=2'), reduced)
        for bound in (b'use iso_c_binding', b'subroutine f() BIND(C)'):
            self.assertEqual(preview(solver, b'x=1', bound), plan.FULL)
            self.assertEqual(preview(solver, bound, b'x=1'), plan.FULL)

    @patch('ci_plan.subprocess.check_output')
    def test_merge(self, git):
        git.side_effect = [b'base head', diff('docs/a.md')]
        self.assertEqual(plan.preview('base', 'head')[0], {'static'})
        git.side_effect = [b'other head']
        self.assertEqual(plan.preview('base', 'head')[0], plan.FULL)
        git.side_effect = subprocess.TimeoutExpired('git', 1)
        self.assertEqual(plan.preview('base', 'head')[0], plan.FULL)


if __name__ == '__main__':
    unittest.main()
