"""Cheap source-only checks: free-form Fortran columns and explicit text encodings.

Run during development/build/PR checks, never at production-job startup.
Python checks cover Path-style read_text/write_text, builtin open and identifiable
text-mode .open calls; dynamic wrappers and arbitrary user backends are outside
this static check. Binary I/O and explicit non-UTF-8 formats remain supported.
"""
import argparse
import ast
from pathlib import Path
import re
import sys


def fortran_code(line):
    """Keep quoted ! characters; remove only an actual Fortran comment."""
    quote = None
    index = 0
    while index < len(line):
        char = line[index]
        if quote:
            if char == quote:
                if index + 1 < len(line) and line[index + 1] == quote:
                    index += 2
                    continue
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif char == '!':
            return line[:index].rstrip()
        index += 1
    return line.rstrip()


def fortran_issues(text, name):
    issues = []
    for number, line in enumerate(text.splitlines(), 1):
        directive = line.lstrip().lower().startswith(('!$omp', '!$acc'))
        if line.lstrip().startswith(('!', '#')) and not directive:
            continue
        code = (line if directive else fortran_code(line)).expandtabs(8)
        if len(code.encode('utf-8')) > 132:
            issues.append(f'{name}:{number}: Fortran code exceeds 132 UTF-8 columns')
    return issues


def _encoding_position(call):
    func = call.func
    if isinstance(func, ast.Attribute):
        if func.attr in ('read_text', 'write_text'):
            return 0 if func.attr == 'read_text' else 1
        if func.attr != 'open':
            return None
        if isinstance(func.value, ast.Name) and func.value.id[:1].isupper():
            return None  # Archive/model constructors are not file streams.
        mode_position, encoding_position = 0, 2
    elif isinstance(func, ast.Name) and func.id == 'open':
        mode_position, encoding_position = 1, 3
    else:
        return None
    mode = next((k.value for k in call.keywords if k.arg == 'mode'), None)
    if mode is None:
        mode = call.args[mode_position] if len(call.args) > mode_position else ast.Constant('r')
    if not isinstance(mode, ast.Constant) or not isinstance(mode.value, str):
        return None
    if not re.fullmatch(r'[rwax][bt+]*', mode.value) or 'b' in mode.value:
        return None
    return encoding_position


def python_issues(text, name, *, check_cli=True):
    issues = []
    tree = ast.parse(text, filename=name)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        position = _encoding_position(node)
        if position is None:
            continue
        encoding = next((k.value for k in node.keywords if k.arg == 'encoding'), None)
        if encoding is None and len(node.args) > position:
            encoding = node.args[position]
        if encoding is None or isinstance(encoding, ast.Constant) and encoding.value is None:
            issues.append(f'{name}:{node.lineno}: text I/O requires an explicit encoding')
    for node in tree.body if check_cli else ():
        if not isinstance(node, ast.FunctionDef) or node.name != 'main':
            continue
        body = list(node.body)
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            body = body[1:]
        imported = (len(body) >= 2 and isinstance(body[0], ast.ImportFrom)
                    and body[0].module == 'salmonpy.config'
                    and any(item.name == '_configure_cli_streams' for item in body[0].names))
        called = (len(body) >= 2 and isinstance(body[1], ast.Expr)
                  and isinstance(body[1].value, ast.Call)
                  and isinstance(body[1].value.func, ast.Name)
                  and body[1].value.func.id == '_configure_cli_streams')
        if not imported or not called:
            issues.append(f'{name}:{node.lineno}: CLI main must configure UTF-8 streams first')
    return issues


def check(root):
    issues = []
    folders = ('native', 'salmonpy', 'runtime/sources/solver/src', 'tests/native', 'tests/runtime')
    for folder in folders:
        directory = root / folder
        if not directory.is_dir():
            raise ValueError(f'missing source directory: {directory}')
        for path in sorted(directory.rglob('*')):
            if path.suffix.lower() not in ('.f90', '.f95', '.f03', '.f08'):
                continue
            if any(part in ('_native', '_runtime_source', '__pycache__') for part in path.parts):
                continue
            issues.extend(fortran_issues(path.read_text(encoding='utf-8'), str(path.relative_to(root))))
    paths = sorted((root / 'salmonpy').rglob('*.py')) + sorted((root / 'tools').glob('*.py'))
    for path in paths:
        if any(part in ('_native', '_runtime_source', '__pycache__') for part in path.parts):
            continue
        check_cli = path.is_relative_to(root / 'salmonpy') and 'tests' not in path.relative_to(root).parts
        issues.extend(python_issues(path.read_text(encoding='utf-8'), str(path.relative_to(root)), check_cli=check_cli))
    return issues


def check_fortran_tree(directory):
    if not directory.is_dir():
        raise ValueError(f'missing Fortran source directory: {directory}')
    issues = []
    for path in sorted(directory.rglob('*')):
        if path.suffix.lower() in ('.f90', '.f95', '.f03', '.f08'):
            issues.extend(fortran_issues(path.read_text(encoding='utf-8'), str(path)))
    return issues


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--root', type=Path)
    group.add_argument('--fortran-root', type=Path)
    args = parser.parse_args()
    try:
        if args.fortran_root is not None:
            issues = check_fortran_tree(args.fortran_root.resolve())
        else:
            root = args.root or Path(__file__).resolve().parents[1]
            issues = check(root.resolve())
    except (OSError, UnicodeError, SyntaxError, ValueError) as error:
        parser.exit(2, str(error) + '\n')
    if issues:
        parser.exit(1, '\n'.join(issues) + '\n')
    print('Source portability check PASS (no calculation or MPI initialization)')


if __name__ == '__main__':
    main()
