"""Optional host guard for common research-accept calls; never grants approval.

This recognizer covers documented literal CLI calls, simple Python API calls and
common wrappers that create a pseudo-terminal or run a command string (script,
expect, unbuffer, tmux, screen, socat, Python pty/subprocess literals). It cannot
inspect arbitrary scripts, aliases, dynamic imports or existing PTYs.
Configuration export does not activate or verify a host hook.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys

from .errors import InputError

_HOSTS = ('codex', 'claude')
_PYTHON = re.compile(r'python(?:\d+(?:\.\d+)*)?(?:\.exe)?$', re.IGNORECASE)
_ASSIGNMENT = re.compile(r'[A-Za-z_][A-Za-z0-9_]*=')
# Wrappers that give a command a pseudo-terminal or run it from a string in
# another language. Their payload is matched textually and conservatively.
_TEXT_WRAPPERS = ('script', 'expect', 'unbuffer', 'tmux', 'screen', 'socat',
                  'tclsh', 'pexpect', 'ptyrun', 'faketty', 'dtach', 'abduco', 'zpty')
# Transparent prefixes whose remaining words are the wrapped command.
_PREFIX_WRAPPERS = ('nohup', 'setsid', 'command', 'exec', 'time', 'caffeinate',
                    'nice', 'timeout', 'stdbuf', 'sudo', 'doas', 'xargs')
_MODULE_TEXT = re.compile(r'salmonpy[./]research(?:_gs_review)?(?![\w])')
_ACTION_TEXT = re.compile(r'(?<![\w-])(?:accept|gs-declare|_manual_accept|_manual_declare)(?![\w-])')


def _mentions_accept(text):
    """Conservative textual match used only inside wrapper payloads."""
    return bool(_MODULE_TEXT.search(text)) and bool(_ACTION_TEXT.search(text))


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _name(node.value)
        return parent + '.' + node.attr if parent else ''
    return ''


def _python_accept(text):
    tree = ast.parse(text)
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name in ('salmonpy.research', 'salmonpy.research_gs_review'):
                    aliases[item.asname or item.name] = item.name
        elif isinstance(node, ast.ImportFrom):
            for item in node.names:
                if node.module == 'salmonpy' and item.name in ('research', 'research_gs_review'):
                    aliases[item.asname or item.name] = 'salmonpy.' + item.name
                elif node.module in ('salmonpy.research', 'salmonpy.research_gs_review'):
                    aliases[item.asname or item.name] = node.module + '.' + item.name
    spawners = {'pty', 'pexpect', 'subprocess', 'os', 'ptyprocess', 'asyncio'}
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(item.name.split('.')[0] for item in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split('.')[0])
    if imported & spawners:
        # Literal argv lists or command strings handed to a process/PTY spawner.
        for node in ast.walk(tree):
            if isinstance(node, (ast.List, ast.Tuple)) and node.elts and all(
                    isinstance(item, ast.Constant) and isinstance(item.value, str) for item in node.elts):
                if _argv_accept([item.value for item in node.elts], 1)[0]:
                    return True
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if _mentions_accept(node.value):
                    return True
                try:
                    if _shell_accept(node.value, 3)[0]:
                        return True
                except (ValueError, SyntaxError):
                    pass  # Not a shell command string; other literals remain uninspected.
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _name(node.func)
        for alias in sorted(aliases, key=len, reverse=True):
            if name == alias or name.startswith(alias + '.'):
                name = aliases[alias] + name[len(alias):]
                break
        if name in ('salmonpy.research._manual_accept', 'salmonpy.research_gs_review._manual_declare'):
            return True
        if name == 'salmonpy.research.main' and node.args:
            argument = node.args[0]
            if isinstance(argument, (ast.List, ast.Tuple)) and argument.elts:
                first = argument.elts[0]
                if isinstance(first, ast.Constant) and first.value in ('accept', 'gs-declare'):
                    return True
    return False


def _argv_accept(argv, depth, stdin=None):
    while argv and _ASSIGNMENT.match(argv[0]):
        argv = argv[1:]
    if not argv:
        return False, False
    program = Path(argv[0]).name
    if program in _TEXT_WRAPPERS:
        return _mentions_accept(' '.join(argv[1:])), False
    if program in _PREFIX_WRAPPERS:
        if depth >= 4:
            return False, False
        remaining = argv[1:]
        # Options and their values are skipped by trying each later word as a start.
        for start in range(len(remaining)):
            denied, _ = _argv_accept(remaining[start:], depth + 1, stdin=stdin)
            if denied:
                return True, True
        return False, False
    if program == 'env':
        remaining = argv[1:]
        while remaining:
            if _ASSIGNMENT.match(remaining[0]) or remaining[0] in ('-i', '--ignore-environment'):
                remaining = remaining[1:]
            elif remaining[0] == '-u' and len(remaining) > 1:
                remaining = remaining[2:]
            else:
                break
        return _argv_accept(remaining, depth + 1, stdin=stdin) if depth < 4 else (False, False)
    if program in ('bash', 'zsh', 'sh') and len(argv) == 3 and argv[1] in ('-c', '-lc'):
        return _shell_accept(argv[2], depth + 1, stdin=stdin) if depth < 4 else (False, False)
    if not _PYTHON.fullmatch(program):
        return False, False
    index = 1
    while index < len(argv):
        value = argv[index]
        if value in ('-u', '-B', '-I', '-E', '-s', '-S'):
            index += 1
        elif value in ('-W', '-X') and index + 1 < len(argv):
            index += 2
        else:
            break
    if (argv[index:index + 2] == ['-m', 'salmonpy.research']
            and len(argv) > index + 2 and argv[index + 2] in ('accept', 'gs-declare')):
        return True, True
    if argv[index:index + 2] == ['-m', 'salmonpy.research']:
        return False, True
    if argv[index:index + 1] == ['-c'] and index + 1 < len(argv):
        # A negative AST result cannot certify arbitrary Python as safe.
        return _python_accept(argv[index + 1]), False
    if stdin is not None and (index == len(argv) or argv[index:index + 1] == ["-"]):
        return _python_accept(stdin), False
    return False, False


# Shell words that only open or close a compound command before the real program.
_COMPOUND_WORDS = ('{', '}', '!', 'if', 'then', 'else', 'elif', 'fi', 'do', 'done',
                   'while', 'until', 'esac')
_SUBSTITUTION_WORD = '__salmonpy_substitution__'
_SEPARATORS = ';&|\n()'


def _substitution_end(text, start):
    """Return the index of the ')' closing a $( or $(( opened before start."""
    depth = 1
    quote = None
    index = start
    while index < len(text):
        char = text[index]
        if quote == "'":
            if char == "'":
                quote = None
        elif char == "\\":
            index += 1
        elif char == '"':
            quote = None if quote == '"' else '"'
        elif char == "'" and quote is None:
            quote = "'"
        elif char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
            if depth == 0:
                return index
        index += 1
    raise ValueError('unterminated command substitution')


def _split_substitutions(command):
    """Replace $(...) and backquote substitutions by one word and return their bodies.

    Arithmetic $((...)) is replaced without inspection. Single-quoted text is literal.
    """
    words = []
    bodies = []
    quote = None
    index = 0
    while index < len(command):
        char = command[index]
        if quote == "'":
            words.append(char)
            if char == "'":
                quote = None
            index += 1
            continue
        if char == "\\" and index + 1 < len(command):
            words.append(command[index:index + 2])
            index += 2
            continue
        if char == "'" and quote is None:
            quote = "'"
        elif char == '"':
            quote = None if quote == '"' else '"'
        elif command.startswith('$((', index):
            end = _substitution_end(command, index + 2)
            words.append(_SUBSTITUTION_WORD)
            index = end + 1
            continue
        elif command.startswith('$(', index):
            end = _substitution_end(command, index + 2)
            bodies.append(command[index + 2:end])
            words.append(_SUBSTITUTION_WORD)
            index = end + 1
            continue
        elif char == '\x60':
            end = command.find('\x60', index + 1)
            if end < 0:
                raise ValueError('unterminated backquote substitution')
            bodies.append(command[index + 1:end])
            words.append(_SUBSTITUTION_WORD)
            index = end + 1
            continue
        words.append(char)
        index += 1
    return ''.join(words), bodies


def _shell_header_accept(command, depth=0, stdin=None):
    command, substitutions = _split_substitutions(command)
    covered = True
    for body in substitutions:
        if depth >= 4:
            covered = False
            continue
        denied, recognized = _shell_accept(body, depth + 1)
        if denied:
            return True, True
        covered = covered and recognized
    lexer = shlex.shlex(command, posix=True, punctuation_chars=_SEPARATORS)
    lexer.whitespace = ' \t\r'
    lexer.whitespace_split = True
    lexer.commenters = '#'
    groups = [[]]
    for token in lexer:
        if token and all(char in _SEPARATORS for char in token):
            groups.append([])
        else:
            groups[-1].append(token)
    for argv in groups:
        while argv and argv[0] in _COMPOUND_WORDS:
            argv = argv[1:]
        if not argv:
            continue
        denied, recognized = _argv_accept(argv, depth, stdin=stdin)
        if denied:
            return True, True
        covered = covered and recognized
    return False, covered


_SUBSTITUTION = re.compile(r"\$\(([^()]*)\)|\x60([^\x60]*)\x60", re.DOTALL)


def _continued_header(text):
    """Remove shell backslash-newlines outside single quotes and comments."""
    result = []
    quote = None
    comment = False
    continued = False
    index = 0
    while index < len(text):
        char = text[index]
        if comment:
            result.append(char)
            comment = char != "\n"
        elif char == "#" and quote is None and (index == 0 or text[index - 1] in " \t\r\n;&|"):
            comment = True
            result.append(char)
        elif char == "\\" and quote != "'" and index + 1 < len(text):
            following = text[index + 1]
            if following == "\n":
                continued = index + 2 == len(text)
            else:
                result.extend((char, following))
            index += 2
            continue
        else:
            if char in ("'", '"'):
                if quote is None:
                    quote = char
                elif quote == char:
                    quote = None
            result.append(char)
        index += 1
    return "".join(result), continued


def _document_specs(tokens):
    """Locate common << / <<- redirects, preserving delimiter quoting."""
    specs = []
    groups = {}
    connectors = {}
    prefix = []
    group = 0
    arithmetic = 0
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token.startswith(("'", '\"')):
            arithmetic += token.count("$((") + int(token.startswith("(("))
        if arithmetic:
            arithmetic = max(0, arithmetic - token.count("))"))
            prefix.append(token)
            index += 1
            continue
        if token and all(char in ";&|" for char in token):
            groups[group] = prefix
            connectors[group] = token
            group += 1
            prefix = []
        elif token == "<<":
            if index + 1 >= len(tokens):
                raise ValueError("missing here-document delimiter")
            raw = tokens[index + 1]
            strip_tabs = raw.startswith("-")
            if strip_tabs:
                raw = raw[1:]
                if not raw:
                    index += 1
                    if index + 1 >= len(tokens):
                        raise ValueError("missing tab-stripping delimiter")
                    raw = tokens[index + 1]
            words = shlex.split(raw)
            if len(words) != 1:
                raise ValueError("unsupported here-document delimiter")
            specs.append({
                "delimiter": words[0],
                "quoted": any(char in raw for char in ("'", '"', "\\")),
                "strip_tabs": strip_tabs,
                "argv": shlex.split(" ".join(prefix)),
                "group": group,
            })
            prefix.extend((token, tokens[index + 1]))
            index += 1
        else:
            prefix.append(token)
        index += 1
    groups[group] = prefix
    for spec in specs:
        spec["pipeline"] = []
        argv = spec["argv"]
        target = spec["group"]
        while len(argv) == 1 and Path(argv[0]).name == "cat" and connectors.get(target) == "|":
            target += 1
            argv = shlex.split(" ".join(groups[target]))
            if any(token in argv for token in ("<", "<<", "<<<")):
                break
            spec["pipeline"].append(argv)
    return specs, arithmetic


def _raw_shell_tokens(text):
    """Keep adjacent quoted/escaped parts in one raw shell word."""
    tokens = []
    word = []
    quote = None
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and quote != "'":
            if index + 1 == len(text):
                raise ValueError("unfinished shell escape")
            word.extend((char, text[index + 1]))
            index += 2
            continue
        if quote is not None:
            word.append(char)
            if char == quote:
                quote = None
        elif char in ("'", '"'):
            quote = char
            word.append(char)
        elif char == "#" and not word:
            newline = text.find("\n", index)
            index = len(text) if newline < 0 else newline
            continue
        elif char.isspace():
            if word:
                tokens.append("".join(word))
                word = []
        elif char in ";&|<>":
            if word:
                tokens.append("".join(word))
                word = []
            end = index + 1
            while end < len(text) and text[end] in ";&|<>":
                end += 1
            tokens.append(text[index:end])
            index = end
            continue
        else:
            word.append(char)
        index += 1
    if quote is not None:
        raise ValueError("unclosed shell quote")
    if word:
        tokens.append("".join(word))
    return tokens


def _shell_header_end(command, start):
    """Find a logical newline once, retaining quote and arithmetic state."""
    index = start
    quote = None
    comment = False
    arithmetic = 0
    while index < len(command):
        char = command[index]
        if comment:
            if char == "\n":
                comment = False
                if not arithmetic:
                    return index + 1
            index += 1
            continue
        if char == "\\" and quote != "'":
            if index + 1 == len(command):
                raise ValueError("unfinished shell escape")
            index += 2
            continue
        if quote is not None:
            if char == quote:
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif char == "#" and (index == start or command[index - 1] in " \t\r\n;&|"):
            comment = True
        elif command.startswith("$((", index):
            arithmetic += 1
            index += 3
            continue
        elif command.startswith("((", index):
            arithmetic += 1
            index += 2
            continue
        elif arithmetic and command.startswith("))", index):
            arithmetic -= 1
            index += 2
            continue
        elif char == "\n" and not arithmetic:
            return index + 1
        index += 1
    if quote is not None:
        raise ValueError("unclosed shell quote")
    if arithmetic:
        raise ValueError("unterminated arithmetic expression")
    return index


def _shell_headers(command):
    """Yield logical headers without rescanning every growing line prefix."""
    index = 0
    while index < len(command):
        end = _shell_header_end(command, index)
        normalized, _ = _continued_header(command[index:end])
        index = end
        documents, arithmetic = _document_specs(_raw_shell_tokens(normalized))
        if arithmetic:
            raise ValueError("unterminated arithmetic expression")
        for spec in documents:
            body = []
            while index < len(command):
                end = command.find("\n", index)
                end = len(command) if end < 0 else end + 1
                line = command[index:end]
                index = end
                if spec["strip_tabs"]:
                    line = line.lstrip("\t")
                if line.rstrip("\r\n") == spec["delimiter"]:
                    break
                body.append(line)
            else:
                raise ValueError("unterminated here-document")
            spec["body"] = "".join(body)
        yield normalized, documents


def _shell_accept(command, depth=0, stdin=None):
    covered = True
    for header, documents in _shell_headers(command):
        denied, recognized = _shell_header_accept(header, depth, stdin=stdin)
        if denied:
            return True, True
        covered = covered and recognized
        last = {spec["group"]: spec for spec in documents}
        for spec in documents:
            if not spec["quoted"]:
                for match in _SUBSTITUTION.finditer(spec["body"]):
                    if depth < 4 and _shell_accept(match.group(1) or match.group(2) or "", depth + 1)[0]:
                        return True, True
            if last[spec["group"]] is spec:
                if _argv_accept(spec["argv"], depth, stdin=spec["body"])[0]:
                    return True, True
                for argv in spec["pipeline"]:
                    if _argv_accept(argv, depth, stdin=spec["body"])[0]:
                        return True, True
        if documents:
            # Known calls are rejected, but arbitrary stdin/expansions remain uninspected.
            covered = False
    return False, covered


def check_tool_request(host, event):
    """Inspect host-supplied data without invoking the described tool or Python.

    decision=None means no hook decision, not an authorization. Unknown tools and
    opaque commands remain uninspected. A malformed matching request is denied.
    """
    if host not in _HOSTS:
        raise InputError('host must be codex or claude')
    result = {
        'host': host,
        'decision': None,
        'scope': 'uninspected',
        'complete_enforcement': False,
        'human_approval_verified': False,
        'reason': 'No decision; arbitrary programs and host coverage are not verified.',
    }
    if not isinstance(event, dict) or event.get('hook_event_name') != 'PreToolUse':
        result.update(decision='deny', reason='Expected a PreToolUse request.')
        return result
    if event.get('tool_name') not in ('Bash', 'exec_command'):
        return result
    inputs = event.get('tool_input')
    command = inputs.get('command', inputs.get('cmd')) if isinstance(inputs, dict) else None
    if not isinstance(command, str) or not command.strip():
        result.update(decision='deny', reason='Cannot inspect the shell request.')
        return result
    try:
        denied, recognized = _shell_accept(command)
    except (ValueError, SyntaxError, RecursionError, MemoryError):
        result.update(decision='deny', reason='Cannot parse the literal shell/Python request.')
        return result
    if denied:
        result.update(
            decision='deny',
            scope='recognized_accept_call',
            reason='AI must not record manual acceptance. Ask the human to review in their own terminal.',
        )
    elif recognized:
        result['scope'] = 'recognized_cli'
    return result


def inspect_host_event(host, event):
    """Inspect native hook fields without evaluating prompt text or granting consent.

    UserPromptSubmit includes automatic inputs on some hosts. A MessageDisplay
    final batch need not contain the preceding text or prove screen rendering.
    This reader does not assemble displays or enable any hook configuration.
    """
    if host not in _HOSTS or not isinstance(event, dict):
        raise InputError('select codex/claude and a native event object')
    try:
        payload = json.dumps(event, ensure_ascii=False, allow_nan=False,
                             sort_keys=True).encode('utf-8')
    except (ValueError, TypeError) as error:
        raise InputError('host event must be finite JSON data') from error
    result = {
        'host': host,
        'event_class': 'uninspected',
        'payload_sha256': hashlib.sha256(payload).hexdigest(),
        'correlation': {},
        'human_source_verified': False,
        'presentation_verified': False,
        'execution_authorized': False,
        'reason': 'Unknown event; no approval or display evidence is inferred.',
    }
    name = event.get('hook_event_name')
    if name != 'UserPromptSubmit' and not (host == 'claude' and name == 'MessageDisplay'):
        return result
    if not isinstance(event.get('session_id'), str) or not event['session_id'].strip():
        raise InputError('host event session_id is required')
    for key in ('session_id', 'turn_id', 'message_id'):
        if key in event:
            if not isinstance(event[key], str) or not event[key].strip():
                raise InputError('invalid host correlation identifier: ' + key)
            result['correlation'][key] = event[key]
    if name == 'UserPromptSubmit':
        if not isinstance(event.get('prompt'), str):
            raise InputError('native prompt must be text')
        result['event_class'] = 'prompt'
        result['reason'] = 'Prompt received; human origin and proposal reply are not verified.'
    else:
        if (not isinstance(event.get('message_id'), str)
                or type(event.get('index')) is not int or event['index'] < 0
                or type(event.get('final')) is not bool
                or not isinstance(event.get('delta'), str)):
            raise InputError('invalid native display batch')
        result['event_class'] = 'display_fragment'
        result['reason'] = 'Display fragment received; final does not prove a complete proposal display.'
    return result


def hook_configuration(host, *, python):
    """Return a configuration fragment only; never read or edit host settings."""
    if host not in _HOSTS:
        raise InputError('host must be codex or claude')
    executable = Path(python).expanduser()
    if not executable.is_absolute() or not executable.is_file():
        raise InputError('select an existing absolute Python executable path')
    command = shlex.join([str(executable), '-m', 'salmonpy.research_host', '--host', host])
    return {
        'hooks': {
            'PreToolUse': [{
                'matcher': 'Bash',
                'hooks': [{
                    'type': 'command',
                    'command': command,
                    'timeout': 5,
                }],
            }],
        },
    }


def main(argv=None):
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', choices=_HOSTS, required=True)
    parser.add_argument('--print-config', action='store_true', help='Print configuration only; do not activate it')
    parser.add_argument('--python', default=sys.executable, help='Durable installed Python path for configuration export')
    args = parser.parse_args(argv)
    if args.print_config:
        try:
            print(json.dumps(hook_configuration(args.host, python=args.python), indent=2))
            return 0
        except (ValueError, OSError) as error:
            print(str(error), file=sys.stderr)
            return 2
    try:
        data = sys.stdin.read(1048577)
        if len(data) > 1048576:
            raise InputError('hook request exceeds 1 MiB')
        report = check_tool_request(args.host, json.loads(data))
    except (ValueError, OSError, MemoryError, RecursionError) as error:
        report = {'decision': 'deny', 'reason': 'Malformed hook input: ' + str(error)}
    if report['decision'] == 'deny':
        print(json.dumps({'hookSpecificOutput': {
            'hookEventName': 'PreToolUse',
            'permissionDecision': 'deny',
            'permissionDecisionReason': report['reason'],
        }}, ensure_ascii=False))
    # Silence delegates to the host's normal policy; it is never an allow decision.
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
