"""Select LD jobs. Native contract checks retain their independent workflow."""
import ast
import fnmatch
import json
import os
import re
import subprocess
import tomllib
from pathlib import Path

# The installed cp312 full suite already discovers the research tests.
FULL = frozenset({'static', 'wheels'})
# Freeze the source-only inventory. New modules require distribution checks.
SOURCE_ONLY = {f'salmonpy/tests/{name}.py' for name in (
    'test_research_attempts',
    'test_research_boundary',
    'test_research_checkpoint_commit',
    'test_research_confirmation',
    'test_research_external',
    'test_research_gs',
    'test_research_gs_review',
    'test_research_gs_terminal',
    'test_research_host',
    'test_research_host_events',
    'test_research_host_multiline',
    'test_research_host_parser_limits',
    'test_research_ingress',
    'test_research_inventory',
    'test_research_loader_cache',
    'test_research_loader_probe',
    'test_research_native_gs',
    'test_research_observations',
    'test_research_os_writers',
    'test_research_path_permissions',
    'test_research_process',
    'test_research_pty_guard',
    'test_research_rank_inventory',
    'test_research_report',
    'test_research_review',
    'test_research_runtime_declaration',
    'test_research_runtime_files',
    'test_research_runtime_inventory',
    'test_research_sealing',
    'test_research_slurm',
    'test_research_start_context',
    'test_research_status_summary',
    'test_research_worker_image',
    'test_research_writer_releases',
)}
PACKAGED_DOC = 'docs/plans/2026-11-20-scf-declared-source-migration.md'


def classify(path):
    if path in SOURCE_ONLY:
        return {'python'}
    if (path != PACKAGED_DOC and re.fullmatch(r'docs/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-][A-Za-z0-9_.-]*\.md', path)):
        return {'static'}
    return FULL


def solver_only(raw):
    """Only existing bundled Fortran sources and their inventory hashes."""
    fields = raw.split(b'\0')
    if not raw or fields.pop() or len(fields) % 2:
        return False
    source = False
    for header, path in zip(fields[::2], fields[1::2]):
        if not re.fullmatch(rb':100644 100644 [0-9a-f]+ [0-9a-f]+ M', header):
            return False
        if re.fullmatch(rb'runtime/sources/solver/src/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+[.][fF]90', path):
            source = True
        elif path not in (b'runtime/source-trees/solver.json', b'runtime/source.json',
                          b'runtime/hse-explicit-routing.json', b'runtime/hse-rt-state.json',
                          b'runtime/rt-step-config.json'):
            return False
    return source


# Only existing harness files with regression coverage in the same PR.
HARNESS = {
    'salmonpy/research.py', 'salmonpy/research_attempts.py', 'salmonpy/research_gs.py',
    'salmonpy/_research_native_gs.py', 'salmonpy/research_scheduler.py', 'salmonpy/research_slurm.py',
}
HARNESS_TESTS = {
    'salmonpy/tests/test_research_chat.py', 'salmonpy/tests/test_research_scheduler.py',
    'salmonpy/tests/test_research_status_summary.py', 'salmonpy/tests/test_research_sealing.py',
}
HARNESS_SUPPORT = {
    'salmonpy/research_sealing.py',
    'salmonpy/RESEARCH_WORKFLOWS.md', 'salmonpy/RESEARCH_WORKFLOWS.en.md',
}


def independent_probe(path):
    """Only existing standalone scripts with no tracked consumers."""
    if not re.fullmatch(r'tools/(?:check_[a-z0-9_]+_mpi|benchmark_[a-z0-9_]+)\.py', path):
        return False
    root = Path(__file__).resolve().parents[1]
    try:
        config = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))
        includes = config['tool']['scikit-build']['sdist']['include']
        if any(fnmatch.fnmatchcase(path, pattern) for pattern in includes):
            return False
        result = subprocess.run(
            ['git', 'grep', '-q', '-F', '-e', Path(path).stem, 'HEAD', '--',
             'tools', 'salmonpy', 'packaging', 'tests', 'native', 'runtime',
             '.github', 'pyproject.toml', ':(exclude)' + path],
            cwd=root, timeout=10)
        return result.returncode == 1
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return False


RECOVERY = {f'salmonpy/{name}.py' for name in (
    '_coupled_checkpoint', 'checkpointing', 'coupled', 'embedded_tddft', 'errors', 'fast_hse_mpi', 'research')}
RECOVERY_TESTS = {f'salmonpy/tests/test_{name}.py' for name in (
    'checkpointing', 'direct_checkpoint', 'embedded_tddft', 'fast_hse_mpi', 'packet_coupling',
    'research_status_summary', 'skill')}
RECOVERY_MPI = 'tools/test_research_recovery_mpi.py'
LD_WORKFLOW = '.github/workflows/ld-wheels.yml'
RECOVERY_SUPPORT = {RECOVERY_MPI, LD_WORKFLOW, 'tools/ci_plan.py', 'tools/test_ci_plan.py',
                    'salmonpy/RESEARCH_WORKFLOWS.md', 'salmonpy/RESEARCH_WORKFLOWS.en.md',
                    'skills/salmonpy-optics-research/SKILL.md',
                    'skills/salmonpy-optics-research/references/research-workflows.md'}


def recovery_surface(source):
    """Keep distribution dependencies and native declarations/calls unchanged."""
    surface = []
    for node in ast.walk(ast.parse(source, feature_version=(3, 10))):
        if isinstance(node, ast.ImportFrom):
            if not node.level and not (node.module or '').startswith('salmonpy.'):
                surface.append(ast.dump(node))
        elif isinstance(node, ast.Import):
            surface.append(ast.dump(node))
        elif isinstance(node, ast.Attribute) and node.attr.startswith('sp_'):
            surface.append(ast.dump(node))
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Attribute)
                and t.attr in ('argtypes', 'restype') for t in node.targets):
            surface.append(ast.dump(node))
        elif isinstance(node, ast.Call) and re.search(
                r'\b(?:ctypes|CDLL|sp_\w+|c|lib|fn|query|__import__|import_module)\b', ast.unparse(node.func)):
            surface.append(ast.dump(node))
    return sorted(surface)


def recovery_only(fields):
    paths = {name.decode('utf-8', 'replace') for name in fields[1::2]}
    if not (paths & RECOVERY and RECOVERY_TESTS <= paths <= RECOVERY | RECOVERY_TESTS | RECOVERY_SUPPORT):
        return False
    for header, name in zip(fields[::2], fields[1::2]):
        if name.decode() == RECOVERY_MPI and re.fullmatch(rb':000000 100644 0+ [0-9a-f]+ A', header):
            continue
        if not re.fullmatch(rb':100644 100644 [0-9a-f]+ [0-9a-f]+ M', header):
            return False
    symbols = [set(), set()]
    for path in paths & (RECOVERY | {LD_WORKFLOW}):
        old, new = (subprocess.check_output(['git', 'show', rev + ':' + path], timeout=10)
                    for rev in ('HEAD^1', 'HEAD'))
        if path == LD_WORKFLOW:
            # Only the static recovery step and its two opt-outs may accompany this rollout.
            stripped = re.sub(rb'      - name: Coupled recovery regression\n.*?(?=      - name: Verify immutable)',
                              b'', new, count=1, flags=re.S)
            guard = b"if: steps.plan.outputs.harness != 'true'"
            if stripped != old.replace(guard, guard + b" && steps.plan.outputs.recovery != 'true'"):
                return False
        else:
            if recovery_surface(old) != recovery_surface(new):
                return False
            for names, source in zip(symbols, (old, new)):
                names.update(re.findall(rb'\bsp_\w+', source))
    return symbols[0] == symbols[1]


def select(raw):
    # Strip only reviewed paths before applying the existing job rules.
    fields = raw.split(b'\0')
    if not raw or fields.pop() or len(fields) % 2:
        return FULL, 'missing or malformed diff'
    remaining = []
    # Bound the number of repository scans. Overflow keeps full checks.
    probes = 0
    for header, name in zip(fields[::2], fields[1::2]):
        path = name.decode('utf-8', 'replace')
        modified = re.fullmatch(rb':100644 100644 [0-9a-f]+ [0-9a-f]+ M', header)
        if classify(path) == {'static'} and (modified or re.fullmatch(
                rb':(?:000000 100644 0+ [0-9a-f]+ A|100644 000000 [0-9a-f]+ 0+ D)', header)):
            continue
        if modified and path.startswith('tools/') and probes < 8 and independent_probe(path):
            probes += 1
            continue
        remaining.extend((header, name))
    if not remaining:
        return {'static'}, 'documentation or standalone probes only'
    fields = remaining
    raw = b'\0'.join(fields) + b'\0'
    if solver_only(raw):
        return FULL | {'single_python'}, 'bundled solver only'
    paths = {name.decode('utf-8', 'replace') for name in fields[1::2]}
    if not probes and recovery_only(fields):
        return {'static', 'recovery'}, 'coupled recovery and regression tests'
    if (not probes and paths & HARNESS and 'salmonpy/tests/test_research_chat.py' in paths
            and paths <= HARNESS | HARNESS_TESTS | HARNESS_SUPPORT
            and all(re.fullmatch(rb':100644 100644 [0-9a-f]+ [0-9a-f]+ M', h) for h in fields[::2])):
        return {'static', 'harness'}, 'research harness and regression tests'
    if development_only(raw):
        return FULL | {'single_python'}, 'reviewed implementation or packaged documentation'
    checks = {'static'}
    for header, name in zip(fields[::2], fields[1::2]):
        if not re.fullmatch(rb':100644 100644 [0-9a-f]+ [0-9a-f]+ M', header):
            return FULL, 'structural or nonregular change'
        group = classify(name.decode('utf-8', 'replace'))
        if group == FULL:
            return FULL, 'outside reviewed paths'
        checks.update(group)
    return checks, 'reviewed paths only'


# Existing numerical modules and matching tests only. Never infer eligibility
# from a .py suffix alone, especially for loaders, packaging and ABI wrappers.
DEVELOPMENT = frozenset("""
    bands builtin_materials coupling_energy crystal crystal_symmetry disordered_response
    snapshots session_series session_notes
    field_sampling fields material_response materials optical_fit outputs plane_movie timing
""".split())


def python_surface(source):
    text = source.decode('utf-8')
    if re.search(r'ctypes|cffi|version_info|sys[.]version|python_version|importlib|__import__|sysconfig', text):
        raise ValueError('compatibility-sensitive module')
    tree = ast.parse(text, feature_version=(3, 10))
    surface = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            surface.append((type(node), node.name, ast.dump(node.args), tuple(map(ast.dump, node.decorator_list)),
                            ast.dump(node.returns) if node.returns else None))
        elif isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.Call,
                               ast.Attribute, ast.AnnAssign, ast.Match, ast.Try, ast.Starred,
                               ast.AsyncFor, ast.AsyncWith, ast.Await, ast.Yield, ast.YieldFrom)):
            surface.append(ast.dump(node))
        # feature_version is best-effort. In particular, starred subscripts
        # and newer f-string spellings may parse even with the 3.10 grammar.
        elif isinstance(node, ast.JoinedStr):
            surface.append(ast.get_source_segment(text, node))
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            surface.append(node.value)
        elif isinstance(node, ast.Name):
            surface.append(node.id)
    return surface


def packaged_document(path):
    # Keep packaged content in the installed full suite on every OS. The
    # project readme also supplies distribution metadata, so exclude it.
    return path != 'salmonpy/README.md' and bool(re.fullmatch(
        r'salmonpy/[A-Z][A-Z0-9_]*(?:\.en)?\.md'
        r'|salmonpy/manual_catalog/tasks/[a-z][a-z0-9_]*\.json'
        r'|skills/salmonpy-optics-research/(?:SKILL|references/[a-z0-9_-]+)\.md',
        path))


def development_only(raw):
    fields = raw.split(b'\0')
    if not raw or fields.pop() or len(fields) % 2:
        return False
    paths = []
    for header, name in zip(fields[::2], fields[1::2]):
        path = name.decode('utf-8')
        if not re.fullmatch(rb':100644 100644 [0-9a-f]+ [0-9a-f]+ M', header):
            return False
        if packaged_document(path):
            continue
        match = re.fullmatch(r'salmonpy/(?:tests/test_)?([a-z_]+)\.py', path)
        if not match or match[1] not in DEVELOPMENT:
            return False
        paths.append(path)
    for path in paths:
        before, after = (subprocess.check_output(['git', 'show', rev + ':' + path], timeout=10)
                         for rev in ('HEAD^1', 'HEAD'))
        if python_surface(before) != python_surface(after):
            return False
    return True


def preview(base, head):
    try:
        parents = subprocess.check_output(['git', 'show', '-s', '--format=%P', 'HEAD'],
                                          timeout=15).decode('ascii').split()
        if parents != [base, head]:
            return FULL, 'unexpected merge parents'
        raw = subprocess.check_output(['git', 'diff', '--raw', '-z', '--no-renames',
                                       '--no-ext-diff', 'HEAD^1', 'HEAD', '--'], timeout=30)
        checks, reason = select(raw)
        if 'single_python' in checks:
            for name in raw.split(b'\0')[1::2]:
                if name.lower().endswith(b'.f90'):
                    for rev in ('HEAD^1', 'HEAD'):
                        source = subprocess.check_output(['git', 'show', rev + ':' + name.decode()], timeout=10)
                        if re.search(rb'(?i)\b(?:bind|iso_c_binding|c_funptr|c_ptr)\b', source):
                            return FULL, 'possible solver ABI change'
        return checks, reason
    except (OSError, subprocess.SubprocessError, UnicodeError, SyntaxError, ValueError, RecursionError):
        return FULL, 'diff unavailable'


if __name__ == '__main__':
    checks, reason = preview(os.getenv('BASE_SHA'), os.getenv('HEAD_SHA'))
    report = json.dumps(dict(checks=sorted(checks), reason=reason))
    print(report, flush=True)
    if 'GITHUB_STEP_SUMMARY' in os.environ:
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as out:
            print('Selected LD checks', file=out)
            print('\n    ' + report, file=out)

    if 'GITHUB_OUTPUT' in os.environ:
        with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as out:
            for job in ('python', 'wheels', 'single_python', 'harness', 'recovery'):
                print(job + '=' + str(job in checks).lower(), file=out)
