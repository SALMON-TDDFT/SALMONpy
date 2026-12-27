"""Report stale names between the AI catalog, guides, Skill and implementation.

Read-only. Checks only names that can be resolved mechanically:
  - task API names, sample files, guides and guide sections in the assembled task catalog
  - commands written in guides/Skill (`python -m salmonpy...`, `tools/*.py`)
    and their `--options`
  - `from salmonpy.X import Y` in guides/Skill
  - `--task ID` references and relative Markdown links (with explicit anchors)
It does not judge units, gauges, clocks or physics; those need a reviewer.
Exit status 1 when an error-level finding exists; --json prints all findings.
"""
import argparse
import ast
import importlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'salmonpy'
SKILL = ROOT / 'skills'

COMMAND = re.compile(r'(?:python3?|mpiexec[^`\n]*?python3?)\s+(?:-m\s+(salmonpy(?:\.[A-Za-z_][\w]*)+)|((?:\.\./)*tools/[\w/]+\.py))')
OPTION = re.compile(r'(?<![\w-])(--[a-z][a-z0-9-]*)')
IMPORT = re.compile(r'^\s*from\s+(salmonpy(?:\.\w+)*)\s+import\s+\(?([^#\n)]+)', re.M)
LINK = re.compile(r'(?<!!)\[[^\]]*\]\(([^)\s]+)\)')
TASK = re.compile(r'--task\s+([a-z][a-z0-9_]+)')
ANCHOR = re.compile(r'<a id="([^"]+)"')


def finding(level, kind, where, detail):
    if level == 'error' and 'requires the optional' in detail:
        level, kind = 'info', 'optional-dependency'
    return {'level': level, 'kind': kind, 'where': where, 'detail': detail}


def _defined_names(path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split('.')[0] for a in node.names)
    return names


def resolve_api(name):
    """Return None or an error text. Example scripts are parsed, never imported."""
    parts = name.split('.')
    if parts[:2] == ['salmonpy', 'examples']:
        path = PACKAGE / 'examples' / (parts[2] + '.py') if len(parts) > 2 else PACKAGE / 'examples' / '__init__.py'
        if not path.is_file():
            return f'no example file {path.relative_to(ROOT).as_posix()}'
        if len(parts) > 3 and parts[3] not in _defined_names(path):
            return f'{parts[2]} defines no {parts[3]}'
        return None
    for cut in range(len(parts), 0, -1):
        module_name = '.'.join(parts[:cut])
        try:
            obj = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name and module_name.startswith(exc.name):
                continue
            return f'import {module_name}: {exc}'
        except Exception as exc:  # import-time failure is itself a finding
            return f'import {module_name}: {type(exc).__name__}: {exc}'
        for attribute in parts[cut:]:
            if not hasattr(obj, attribute):
                return f'{".".join(parts[:parts.index(attribute)])} has no {attribute}'
            obj = getattr(obj, attribute)
        return None
    return 'no importable module'


def script_path(module, tool):
    if tool:
        return ROOT / 'tools' / Path(tool).name if tool.startswith('tools/') or '/tools/' in tool else None
    relative = Path(*module.split('.'))
    for candidate in (ROOT / relative.with_suffix('.py'), ROOT / relative / '__main__.py'):
        if candidate.is_file():
            return candidate
    return None


def option_sources(path, seen=None):
    """Script text plus local modules it imports (one level), for option lookup."""
    seen = set() if seen is None else seen
    if path in seen or not path.is_file():
        return ''
    seen.add(path)
    text = path.read_text(encoding='utf-8')
    extra = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
            names += [node.module + '.' + alias.name for alias in node.names]
        elif isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        for name in names:
            for candidate in (ROOT / Path(*name.split('.'))).with_suffix('.py'), path.parent / (name + '.py'):
                if candidate.is_file() and candidate not in seen and len(seen) < 12:
                    extra.append(candidate)
    return text + ''.join(c.read_text(encoding='utf-8') for c in extra if c not in seen and not seen.add(c))


def logical_lines(text):
    """Join shell continuation lines so options stay with their command."""
    return re.sub(r'\\\n\s*', ' ', text).splitlines()


def check_commands(path, text, findings):
    rel = path.relative_to(ROOT).as_posix()
    for number, line in enumerate(logical_lines(text), 1):
        for segment in re.split(r'`|;|&&|\|\|', line):
            match = COMMAND.search(segment)
            if not match:
                continue
            module, tool = match.group(1), match.group(2)
            if module and any(part.isupper() for part in module.split('.')):
                continue  # placeholder such as salmonpy.examples.NAME
            target = script_path(module, tool)
            if target is None:
                findings.append(finding('error', 'missing-command', f'{rel}:{number}', module or tool))
                continue
            source = option_sources(target)
            for option in OPTION.findall(segment[match.end():]):
                if option == '--help':
                    continue
                if f"'{option}'" not in source and f'"{option}"' not in source:
                    findings.append(finding('error', 'unknown-option', f'{rel}:{number}',
                                            f'{option} not defined by {target.relative_to(ROOT).as_posix()}'))


def check_imports(path, text, findings):
    rel = path.relative_to(ROOT).as_posix()
    for match in IMPORT.finditer(text):
        number = text.count('\n', 0, match.start()) + 1
        for raw in match.group(2).split(','):
            name = raw.strip().split(' as ')[0].strip()
            if not name or not name.isidentifier():
                continue
            error = resolve_api(match.group(1) + '.' + name)
            if error:
                findings.append(finding('error', 'unknown-import', f'{rel}:{number}', f'{match.group(1)}.{name}: {error}'))


def check_links(path, text, findings, anchors):
    rel = path.relative_to(ROOT).as_posix()
    for match in LINK.finditer(text):
        target = match.group(1)
        if re.match(r'[a-z]+:', target) or target.startswith('#') and not target[1:]:
            continue
        file_part, _, anchor = target.partition('#')
        destination = (path.parent / file_part).resolve() if file_part else path
        number = text.count('\n', 0, match.start()) + 1
        if not destination.exists():
            findings.append(finding('error', 'broken-link', f'{rel}:{number}', target))
        elif anchor and destination.suffix == '.md':
            ids = anchors.setdefault(destination, set(ANCHOR.findall(destination.read_text(encoding='utf-8'))))
            if anchor not in ids and not re.search(r'[^\x00-\x7f]', anchor):
                headings = {re.sub(r'[^\w\- ]', '', h.strip().lower()).replace(' ', '-')
                            for h in re.findall(r'^#+\s+(.*)$', destination.read_text(encoding='utf-8'), re.M)}
                if anchor not in headings:
                    findings.append(finding('warning', 'unresolved-anchor', f'{rel}:{number}', target))


def check_catalog(catalog, findings):
    task_ids = {task['id'] for task in catalog['tasks']}
    for task in catalog['tasks']:
        where = 'manual_catalog/tasks/' + task['id'] + '.json'
        for name in task.get('api', []):
            error = resolve_api(name)
            if error:
                findings.append(finding('error', 'unknown-api', where, f'{name}: {error}'))
        sample_paths = []
        for entry in task.get('sample_files', []):
            # Strings are source-distribution or package-relative paths; mappings are packaged files.
            if isinstance(entry, str):
                path = ROOT / entry if (ROOT / entry).exists() or not (PACKAGE / entry).exists() else PACKAGE / entry
            else:
                path = PACKAGE / entry['path']
            if not path.exists():
                findings.append(finding('error', 'missing-sample-file', where, str(entry)))
            elif isinstance(entry, dict) and entry.get('module'):
                error = resolve_api(entry['module'])
                if error:
                    findings.append(finding('error', 'unknown-sample-module', where, f"{entry['module']}: {error}"))
            sample_paths.append(path)
        for name in (task.get('guides') or {}).values():
            if name not in catalog['documents']:
                findings.append(finding('error', 'unregistered-guide', where, name))
        def flatten(value):
            if isinstance(value, str):
                return [value]
            if isinstance(value, dict):
                return [text for item in value.values() for text in flatten(item)]
            if isinstance(value, list):
                return [text for item in value for text in flatten(item)]
            return []
        texts = flatten([task.get('inputs', ''), task.get('outputs', ''), task.get('advisory', {}).get('notes', [])])
        scripts = [path for path in sample_paths if path.suffix == '.py']
        for text in texts:
            for match in COMMAND.finditer(text):
                target = script_path(match.group(1), match.group(2))
                if target:
                    scripts.append(target)
        if scripts:
            source = ''.join(option_sources(path) for path in scripts)
            for text in texts:
                for option in OPTION.findall(text):
                    if f"'{option}'" not in source and f'"{option}"' not in source:
                        findings.append(finding('warning', 'unmatched-note-option', where,
                                                f'{option} not found in the task scripts'))
    return task_ids


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from salmonpy.manual import load
    catalog = load()
    findings = []
    task_ids = check_catalog(catalog, findings)
    anchors = {}
    documents = sorted(PACKAGE.glob('*.md')) + sorted((PACKAGE / 'examples').glob('*.md')) + sorted(SKILL.rglob('*.md'))
    for path in documents:
        text = path.read_text(encoding='utf-8')
        check_commands(path, text, findings)
        check_imports(path, text, findings)
        check_links(path, text, findings, anchors)
        for match in TASK.finditer(text):
            if match.group(1) not in task_ids:
                number = text.count('\n', 0, match.start()) + 1
                findings.append(finding('error', 'unknown-task', f'{path.relative_to(ROOT).as_posix()}:{number}', match.group(1)))
    unique = {(f['level'], f['kind'], f['where'], f['detail']): f for f in findings}
    findings = sorted(unique.values(), key=lambda f: (('error', 'warning', 'info').index(f['level']), f['kind'], f['where']))
    if args.json:
        print(json.dumps(findings, ensure_ascii=False, indent=2))
    else:
        for item in findings:
            print(f"{item['level']:7} {item['kind']:22} {item['where']}: {item['detail']}")
        print(f"{sum(f['level'] == 'error' for f in findings)} errors, {sum(f['level'] == 'warning' for f in findings)} warnings, "
              f"{sum(f['level'] == 'info' for f in findings)} not checked (optional dependency missing)")
    return 1 if any(f['level'] == 'error' for f in findings) else 0


if __name__ == '__main__':
    raise SystemExit(main())
