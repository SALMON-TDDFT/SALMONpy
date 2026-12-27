"""Observe a fixed Python probe; this module cannot start a scientific run."""
import argparse
import math
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import uuid

from .research import _bytes, _digest, _read


def _psutil():
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError('optional psutil is required for process observations') from exc
    return psutil


def _identity():
    return {
        'pid': os.getpid(),
        'create_time': _psutil().Process().create_time(),
        'host': socket.gethostname(),
    }


def _query_identity(identity):
    if identity['host'] != socket.gethostname():
        return {'state': 'other_host'}
    api = _psutil()
    try:
        process = api.Process(identity['pid'])
        same = process.create_time() == identity['create_time']
        return {'state': 'running' if same else 'pid_reused'}
    except api.NoSuchProcess:
        return {'state': 'absent'}
    except api.AccessDenied:
        return {'state': 'inaccessible'}


def _write(root, name, value):
    with (root / name).open('xb') as stream:
        stream.write(_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())


def _hash(root, name):
    return _digest((root / name).read_bytes())


def _child(root):
    intent = _read(root / 'intent.json')
    if intent['mode'] != 'observer_probe':
        raise ValueError('not an observer probe')
    module_sha256 = _digest(Path(__file__).read_bytes())
    if intent['module_sha256'] != module_sha256:
        raise ValueError('observer module changed before child start')
    start = {
        'module_sha256': module_sha256,
        'intent_sha256': _hash(root, 'intent.json'),
        'token': intent['token'],
        'identity': _identity(),
    }
    _write(root, 'start.json', start)
    _write(root, 'finish.json', {
        'start_sha256': _hash(root, 'start.json'),
        'token': intent['token'],
        'probe_body_complete': True,
    })


def run_probe(directory, *, request_id, planning_context=None):
    """Run only the built-in observer body once in a new directory."""
    _psutil()
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError('request_id must be nonempty')
    context = None
    if planning_context is not None:
        context = json.loads(_bytes(planning_context))
        if (not isinstance(context, dict)
                or context.get('request_id') != request_id
                or context.get('mode') != 'planning_only'
                or context.get('execution_authorized') is not False):
            raise ValueError('invalid planning context; never grants authorization')
    root = Path(directory).resolve()
    parent = _identity()
    root.mkdir(parents=False, exist_ok=False)
    intent = {
        'mode': 'observer_probe',
        'request_id': request_id,
        'token': str(uuid.uuid4()),
        'parent_identity': parent,
        'planning_context': context,
        'module_sha256': _digest(Path(__file__).read_bytes()),
        'solver_started': False,
    }
    _write(root, 'intent.json', intent)
    env = dict(os.environ)
    package_root = str(Path(__file__).resolve().parent.parent)
    env['PYTHONPATH'] = package_root + os.pathsep + env.get('PYTHONPATH', '')
    command = [sys.executable, '-m', 'salmonpy.research_process', '_probe-child', str(root)]
    with (root / 'stdout.log').open('xb') as out, (root / 'stderr.log').open('xb') as err:
        process = subprocess.Popen(command, cwd=root, env=env, stdout=out, stderr=err)
        timed_out = False
        try:
            code = process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            code = process.wait()
        _write(root, 'supervision.json', {
            'intent_sha256': _hash(root, 'intent.json'),
            'token': intent['token'],
            'child_pid': process.pid,
            'wait_returncode': code,
            'timed_out': timed_out,
        })
    return reconcile_probe(root)


def reconcile_probe(directory):
    """Read observations without launching or restarting any process.

    Receipts protect against accidental mismatches, not same-user forgery.
    A child finish receipt alone does not establish operating-system exit.
    """
    root = Path(directory).resolve()
    result = {
        'mode': 'observer_probe',
        'state': 'unknown',
        'solver_started': False,
        'execution_authorized': False,
        'wait_returncode': None,
    }
    try:
        intent = _read(root / 'intent.json')
        if intent['mode'] != 'observer_probe':
            raise ValueError('wrong mode')
        if not (root / 'start.json').exists():
            return result
        start = _read(root / 'start.json')
        if (start['intent_sha256'] != _hash(root, 'intent.json')
                or start['token'] != intent['token']
                or start['module_sha256'] != intent['module_sha256']):
            raise ValueError('start mismatch')
        identity = start['identity']
        if type(identity['pid']) is not int or identity['pid'] <= 0:
            raise ValueError('invalid PID')
        created = identity['create_time']
        if (type(created) not in (int, float) or not math.isfinite(created)
                or created <= 0 or identity['host'] != intent['parent_identity']['host']):
            raise ValueError('invalid process identity')
        result['child_identity'] = identity
        finished = False
        if (root / 'finish.json').exists():
            finish = _read(root / 'finish.json')
            if (finish['start_sha256'] != _hash(root, 'start.json')
                    or finish['token'] != intent['token']):
                raise ValueError('finish mismatch')
            finished = finish['probe_body_complete'] is True
        if (root / 'supervision.json').exists():
            supervision = _read(root / 'supervision.json')
            if (supervision['intent_sha256'] != _hash(root, 'intent.json')
                    or supervision['token'] != intent['token']
                    or supervision['child_pid'] != identity['pid']
                    or type(supervision['wait_returncode']) is not int):
                raise ValueError('supervision mismatch')
            result['wait_returncode'] = supervision['wait_returncode']
            if supervision['wait_returncode'] != 0 or supervision['timed_out']:
                result['state'] = 'observer_failed'
            elif finished:
                result['state'] = 'observer_completed'
        else:
            observation = _query_identity(identity)
            result['identity_state'] = observation['state']
            if observation['state'] == 'running':
                result['state'] = 'observer_running'
    except (ValueError, KeyError, TypeError, OSError) as exc:
        result['state'] = 'invalid'
        result['error'] = str(exc)
    return result


def main(argv=None):
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    run = commands.add_parser('run')
    run.add_argument('directory')
    run.add_argument('--request', required=True)
    inspect = commands.add_parser('inspect')
    inspect.add_argument('directory')
    child = commands.add_parser('_probe-child', help=argparse.SUPPRESS)
    child.add_argument('directory')
    args = parser.parse_args(argv)
    if args.action == '_probe-child':
        _child(Path(args.directory))
        return 0
    if args.action == 'run':
        result = run_probe(args.directory, request_id=args.request)
    else:
        result = reconcile_probe(args.directory)
    print(_bytes(result).decode('utf-8'))
    return 0 if result['state'] == 'observer_completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
