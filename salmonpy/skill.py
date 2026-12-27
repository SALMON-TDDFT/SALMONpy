"""Export research instructions or supply them to a host session; runs no calculation."""
from pathlib import Path
import argparse
import shutil
import hashlib
import json
import os
import shlex
import subprocess
import sys


def _source():
    package = Path(__file__).resolve().parent
    installed = package / 'skills' / 'salmonpy-optics-research'
    # The repository keeps one canonical copy; CMake installs that directory.
    source = installed if installed.is_dir() else package.parent / 'skills' / 'salmonpy-optics-research'
    if not (source / 'SKILL.md').is_file():
        raise FileNotFoundError('research Skill missing; install a complete SALMONpy wheel')
    return source


def export(directory):
    """Write the complete version-matched Skill into a new directory."""
    target = Path(directory).expanduser()
    source = _source()
    # copytree refuses any existing destination, including empty directories.
    return shutil.copytree(source, target)


_CORE_END = '<!-- salmonpy-skill-core-end'
# Claude Code saves a longer additionalContext string to a file and shows only
# a preview; the core supplied by default must stay within this cap.
_CORE_LIMIT = 10000


def _core(text):
    """Return the Skill text from its title through the core-end marker."""
    if text.count(_CORE_END) != 1:
        raise ValueError('Skill core marker must occur exactly once; read the Skill directly')
    start = text.find('\n# ')
    end = text.index(_CORE_END)
    if start < 0 or start > end:
        raise ValueError('Skill title must precede the core marker; read the Skill directly')
    return text[start + 1:text.index('-->', end) + 3]


def hook_context(event, full=False):
    """Supply the full Skill or its core without granting execution permission."""
    if not isinstance(event, dict) or event.get('hook_event_name') != 'SessionStart':
        raise ValueError('Skill context supports SessionStart only')
    from ._version import __version__
    source = _source() / 'SKILL.md'
    data = source.read_bytes()
    if len(data) > 131072:
        raise ValueError('Skill exceeds the 128 KiB hook context limit; read it directly')
    text = data.decode('utf-8')
    if full:
        body = text
        instruction = (
            'Read the entire Skill before any research answer or action: use the text below, '
            'the complete saved Hook output, or the source file. '
            'If a research folder exists, before answering even a brief question, record '
            'package_version and SHA256 in the Skill receipt section of progress.md. '
            'Record how you read the full text: "Hookで全文受領" for direct Hook context, '
            'tool-results file for saved Hook output, or source for the Skill file.'
        )
    else:
        body = _core(text)
        instruction = (
            'Skill core only. Before any research answer or action, including brief parameter, '
            'convergence or method questions, read the source file from the core-end marker '
            'to the end for the research stages, harness commands, parameter, convergence '
            'and validation rules.'
        )
    receipt = {
        'read_before_research': instruction + (
            ' A receipt or excerpt does not prove full reading. Follow the relevant workflow and human review steps. '
            'For brief TDDFT grid or k-point questions, give the convergence order '
            '(grid → time step → k points) and compare the full spectra.'
        ),
        'supplied': 'full' if full else 'core',
        'body_bytes': len(data),
        'supplied_chars': len(body),
        'skill': 'salmonpy-optics-research',
        'package_version': __version__,
        'sha256': hashlib.sha256(data).hexdigest(),
        'source': str(source),
        'meaning': 'Text supplied to host; not proof of compliance or human approval.',
    }
    context = json.dumps(receipt, ensure_ascii=False) + '\n\n' + body
    if not full and len(context) > _CORE_LIMIT:
        raise ValueError('Skill core exceeds the 10000-character hook context cap; read it directly')
    return {'hookSpecificOutput': {
        'hookEventName': 'SessionStart',
        'additionalContext': context,
    }}


def hook_config(host):
    """Describe a project Hook bound to this Python/package, without installing it."""
    if host not in ('codex', 'claude'):
        raise ValueError('host must be codex or claude')
    # An absolute interpreter and import root also work from project subfolders.
    # Quote the complete argument vector, never interpolate host input into code.
    code = ('import sys,runpy;sys.path.insert(0,'
            + repr(str(Path(__file__).resolve().parent.parent))
            + ');runpy.run_module("salmonpy.skill",run_name="__main__")')
    argv = [sys.executable, '-c', code, 'hook']
    if host == 'codex':
        # Codex is configured without a preview threshold, so it receives the
        # whole Skill body; Claude Code receives the core within its cap.
        argv.append('--full')
    command = subprocess.list2cmdline(argv) if os.name == 'nt' else shlex.join(argv)
    handler = {'type': 'command', 'command': command, 'timeout': 10}
    if host == 'codex':
        # The reader strictly caps bytes; avoid the host replacing the body with
        # a preview when it exceeds the default additional-context threshold.
        handler['additionalContextLimit'] = 0
    return {'hooks': {'SessionStart': [{'hooks': [handler]}]}}


_PLACEMENT = (
    'Place this only in a research folder created by python -m salmonpy.research prepare, '
    'not in the SALMONpy development repository. Use either this Hook or the host\'s Skill '
    'registration, not both. Record the received package_version and sha256 in progress.md.'
)


def main(argv=None):
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('export', help='write Skill files into a new directory')
    command.add_argument('directory', type=Path)
    command = commands.add_parser('hook', help='read SessionStart JSON on stdin and supply Skill context')
    command.add_argument('--full', action='store_true', help='supply the whole Skill body, not only the core')
    command = commands.add_parser('hook-config', help='print project Hook configuration; installs nothing')
    command.add_argument('--host', choices=('codex', 'claude'), required=True)
    args = parser.parse_args(argv)
    try:
        if args.command in ('hook', 'hook-config'):
            result = (hook_context(json.load(sys.stdin), full=args.full) if args.command == 'hook'
                      else hook_config(args.host))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            if args.command == 'hook-config':
                # Placement advice only; stdout stays the configuration JSON.
                print(_PLACEMENT, file=sys.stderr)
            return
        target = export(args.directory)
    except (OSError, shutil.Error, ValueError) as exc:
        parser.exit(2, str(exc) + '\n')
    print(target)


if __name__ == '__main__':
    main()
