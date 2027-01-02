"""Research preparation and chat or terminal declarations; explicit guarded mixed launch."""
import argparse
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
from importlib.resources import files
import json
import math
import os
from pathlib import Path
import socket
import sys
import tempfile
import uuid

from .errors import InputError, _failure_info

_LEGACY_SCHEMA = 'salmonpy.research-preparation/1'
_SCHEMA = 'salmonpy.research-preparation/2'
# Each Workflow task copies one unadopted packaged input template and notes.
_TEMPLATES = {
    'research_gs_workflow': (
        'dft_si.json',
        'Si GS input example. Replace material, structure, potentials, grid and k sampling; nothing is adopted.',
        'SiのGS入力例。物質・構造・擬ポテンシャル・格子・k点を置き換えてください。採用済みの値はありません。',
    ),
    'research_crystal_workflow': (
        'tddft_response.json',
        'Response input example; supply an already selected compatible GS and review the waveform.',
        '応答の入力例。採用済みの対応GSを指定し、波形の条件を確認してください。',
    ),
    'research_optical_fdtd_workflow': (
        'optical_fit_selection.json',
        'Silver fit-comparison template. Edit material, plan and all cases; no candidate is adopted.',
        '銀の方式比較用ひな型。物質・plan・全casesを編集してください。候補は未採用です。',
    ),
    'research_mixed_workflow': (
        'mpi_mixed_native.json',
        'Mixed LD/TDDFT example with a four-rank Si layout. Placement, GS and MPI layout are not recommendations.',
        'LD/TDDFT混在計算の例（4ランク・Si）。配置・GS・MPI構成は推奨値ではありません。',
    ),
    'research_molecular_workflow': (
        'prepare_molecular_grid_batch.json',
        'Prescribed saved E/H history input example with placeholder paths. '
        'It is one-way driving, not a full feedback demo. Select one-way or feedback in the workflow.',
        '保存E/H履歴を与える入力例で、ファイル名は仮置きです。'
        '一方向駆動用で、戻り場を含むデモ一式ではありません。Workflowで一方向／双方向を選んでください。',
    ),
}
_TASKS = frozenset(_TEMPLATES)
_NOTES = ('README.md', 'comparison-plan.md', 'progress.md', 'site.md')


def _bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, indent=2).encode('utf-8')


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json_digest(value):
    return _digest(_bytes(value))


def _json_copy(value):
    """Detach a record using the same JSON representation as the ledger."""
    return json.loads(_bytes(value))


def _read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise InputError('duplicate JSON key: ' + key)
            result[key] = value
        return result

    def invalid(value):
        raise InputError('nonfinite JSON number: ' + value)

    def finite(token):
        number = float(token)
        if not math.isfinite(number):
            raise ValueError('Out of range float values are not JSON compliant')
        return number

    text = path.read_text(encoding='utf-8')
    value = json.loads(text, object_pairs_hook=unique, parse_constant=invalid, parse_float=finite)
    # Strict UTF-8 excludes raw surrogates. Only JSON escapes can introduce them.
    if '\\ud' in text or '\\uD' in text:
        del text
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
    return value


def _identity(root):
    info = root.stat()
    return {
        'host': socket.gethostname(),
        'path': str(root),
        'device': info.st_dev,
        'inode': info.st_ino,
    }


def _same_folder(stored, root):
    """Recognize the prepared folder by resolved path and directory inode.

    A copy gets a new inode or path and stays read-only. Host name and device
    number are recorded for information only: host names change with networks,
    and shared filesystems report different device numbers on different nodes.
    """
    if not isinstance(stored, dict):
        return False
    current = _identity(root)
    return stored.get('path') == current['path'] and stored.get('inode') == current['inode']


def _identity_notes(stored, root):
    if not isinstance(stored, dict) or not _same_folder(stored, root):
        return []
    current = _identity(root)
    return [
        name + ' differs from preparation; the folder is recognized by path and inode'
        for name in ('host', 'device')
        if stored.get(name) != current[name]
    ]


def _load(root):
    state = _read(root / 'research.json')
    if not isinstance(state, dict) or state.get('schema') not in (_SCHEMA, _LEGACY_SCHEMA):
        raise InputError('unsupported research preparation record')
    if type(state.get('generation')) is not int or state['generation'] < 0:
        raise InputError('invalid research generation')
    if not isinstance(state.get('proposals'), dict):
        raise InputError('invalid research proposals')
    from .research_attempts import _load_attempts
    try:
        _load_attempts(root, state)
    except (KeyError, TypeError, AttributeError) as exc:
        raise InputError('invalid project attempts') from exc
    return state


def _save(root, state):
    data = _bytes(state) + b'\n'
    fd, name = tempfile.mkstemp(prefix='.research-', dir=root)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, root / 'research.json')
        descriptor = os.open(root, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextmanager
def _locked(directory):
    root = Path(directory).expanduser().resolve(strict=True)
    if os.name != 'posix':
        raise InputError('research writes currently require a POSIX local filesystem')
    import fcntl
    with (root / '.research.lock').open('a+b') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            state = _load(root)
            if not _same_folder(state.get('identity'), root):
                raise InputError('research identity differs; copied project is read-only')
            yield root, state
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def prepare(directory, *, task_id, purpose, lang='ja'):
    """Create a new offline research folder; starts no solver, MPI or download.

    Writes the version-matched Skill, the selected Workflow guide, editable notes
    and one unadopted input template, then research.json. Template numbers are
    examples, not adopted parameters. A failed filesystem operation may leave
    partial preparation without research.json. Existing folders are never
    overwritten. Task/Skill discovery is not proof of reading or approval.
    """
    if task_id not in _TASKS or lang not in ('ja', 'en'):
        raise InputError('select a research Workflow task and ja/en language')
    if not isinstance(purpose, str) or not purpose.strip():
        raise InputError('research purpose is required')
    root = Path(directory).expanduser().resolve()
    if os.name != 'posix':
        if root.exists():
            raise FileExistsError(root)
        raise InputError('research writes currently require a POSIX local filesystem')
    import shlex
    from .manual import task_details
    from .skill import export, _source
    from ._version import __version__
    details = task_details(task_id, lang=lang)
    package = Path(__file__).resolve().parent
    filename, note_en, note_ja = _TEMPLATES[task_id]
    # export() copies these bytes into skill/; progress.md compares session receipts with them.
    skill_sha256 = _digest((_source() / 'SKILL.md').read_bytes())
    context = {
        'task': task_id,
        'directory': shlex.quote(str(root)),
        'package_version': __version__,
        'filename': filename,
        'note_en': note_en,
        'note_ja': note_ja,
        'skill_sha256': skill_sha256,
    }
    # Resolve every owned file before creating the target; no example runs.
    assets = _source() / 'assets' / 'research-preparation' / lang
    files = {
        name: (assets / name).read_text(encoding='utf-8').format_map(context).encode('utf-8')
        for name in _NOTES
    }
    guide = 'RESEARCH_WORKFLOWS.en.md' if lang == 'en' else 'RESEARCH_WORKFLOWS.md'
    files['workflow.md'] = (package / guide).read_bytes()
    files['inputs/' + filename] = (package / 'examples' / 'inputs' / filename).read_bytes()
    root.mkdir(parents=True, exist_ok=False)
    export(root / 'skill')
    (root / 'inputs').mkdir()
    for name, contents in files.items():
        (root / name).write_bytes(contents)
    state = {
        'schema': _SCHEMA,
        'project_id': uuid.uuid4().hex,
        'identity': _identity(root),
        'generation': 0,
        'task_id': task_id,
        'lang': lang,
        'purpose': purpose,
        'package_version': __version__,
        'skill_sha256': _digest((root / 'skill' / 'SKILL.md').read_bytes()),
        'task_sha256': _json_digest(details),
        'state': 'preparing',
        'latest': None,
        'displayed': None,
        'presentation': None,
        'confirmations': [],
        'proposals': {},
        'attempts': {},
        'attempts_sha256': _json_digest({}),
    }
    _save(root, state)
    return status(root)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _gaps(plan):
    gaps = []
    for name in ('conditions', 'cases', 'resources', 'endpoint'):
        if not plan.get(name):
            gaps.append(name)
    if plan.get('cases'):
        from .research_attempts import _ledger_for_plan
        try:
            _ledger_for_plan(plan)
        except InputError as error:
            gaps.append('cases/execution_budget: ' + str(error))
    options = plan.get('comparison', {})
    if not isinstance(options, dict):
        return gaps + ['comparison']
    for role in ('accuracy', 'lower_cost'):
        option = options.get(role)
        prefix = 'comparison.' + role
        if not isinstance(option, dict):
            gaps.append(prefix)
            continue
        if option.get('status') == 'not_applicable':
            for name in ('reason', 'applicability', 'uncertainty'):
                if not _text(option.get(name)):
                    gaps.append(prefix + '.' + name)
            continue
        for name in ('fixed_and_changed', 'benefits', 'risks', 'applicability'):
            if not _text(option.get(name)):
                gaps.append(prefix + '.' + name)
        cost = option.get('cost', {})
        if not isinstance(cost, dict):
            cost = {}
        if cost.get('kind') not in ('measured', 'estimated', 'unknown'):
            gaps.append(prefix + '.cost.kind')
        for name in ('basis', 'source'):
            if not _text(cost.get(name)):
                gaps.append(prefix + '.cost.' + name)
        criteria = option.get('criteria', {})
        if (not isinstance(criteria, dict)
                or criteria.get('status') not in ('proposed', 'accepted', 'undecided')
                or not _text(criteria.get('description'))):
            gaps.append(prefix + '.criteria')
        figures = option.get('figures')
        if not isinstance(figures, list) or not figures:
            gaps.append(prefix + '.figures')
        else:
            for index, figure in enumerate(figures):
                if (not isinstance(figure, dict)
                        or any(not _text(figure.get(key))
                               for key in ('quantity', 'x', 'y', 'reference'))):
                    gaps.append(prefix + '.figures.' + str(index))
    return gaps


def _snapshot_name(path):
    name = Path(path).name
    if not name or name.startswith('.') or any(char in name for char in '\\\0'):
        raise InputError('snapshot file names must be plain, non-hidden file names: ' + str(path))
    return name


def _pin_record(path):
    """Fix a file by resolved path, size and SHA256 without copying it."""
    source = Path(path).expanduser().resolve(strict=True)
    if not source.is_file():
        raise InputError('only regular files can be pinned: ' + str(source))
    digest = hashlib.sha256()
    size = 0
    with source.open('rb') as stream:
        before = os.fstat(stream.fileno())
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    after = source.stat()
    if (not os.path.samestat(before, after) or size != before.st_size or size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns or before.st_ctime_ns != after.st_ctime_ns):
        raise InputError('pinned file changed while reading: ' + str(source))
    return {'path': str(source), 'bytes': size, 'sha256': digest.hexdigest()}


def _pin_mismatches(entry):
    changed = []
    for pin in entry.get('pins', []):
        try:
            current = _pin_record(pin['path'])
        except (InputError, OSError) as error:
            changed.append({'path': pin['path'], 'error': str(error)})
            continue
        if current != pin:
            changed.append({'path': pin['path'], 'error': 'pinned file changed'})
    return changed


def _check_runtime(plan, pins):
    """Refuse a malformed plan runtime declaration; absence is allowed.

    {"executable": PATH} names a file that must also be pinned, so its path,
    size and SHA256 are checked again before display and reservation.
    {"status": "unavailable", "reason": TEXT} records that no executable is
    prepared yet; it becomes the launch blocker runtime_unavailable.
    """
    if 'runtime' not in plan:
        return
    runtime = plan['runtime']
    if isinstance(runtime, dict) and set(runtime) == {'executable'}:
        executable = runtime['executable']
        if not _text(executable):
            raise InputError('runtime.executable must name the executable file')
        try:
            path = str(Path(executable).expanduser().resolve(strict=True))
        except OSError as error:
            raise InputError('runtime.executable does not exist: ' + str(executable)) from error
        if path not in {pin['path'] for pin in pins}:
            raise InputError('runtime.executable must also be pinned with --pin: ' + path)
        return
    if (isinstance(runtime, dict) and set(runtime) == {'status', 'reason'}
            and runtime['status'] == 'unavailable' and _text(runtime['reason'])):
        return
    raise InputError('runtime must be {"executable": PATH} with that file pinned, '
                     'or {"status": "unavailable", "reason": TEXT}')


def _runtime_blockers(proposal):
    """Launch blockers from an already checked runtime declaration."""
    runtime = proposal['plan'].get('runtime')
    if isinstance(runtime, dict) and runtime.get('status') == 'unavailable':
        return ['runtime_unavailable']
    return []


def _valid_argv(argv):
    return (isinstance(argv, list) and bool(argv) and _text(argv[0])
            and all(isinstance(arg, str) and arg.isprintable() for arg in argv))


def _check_launch_argv(plan):
    if 'launch_argv' not in plan:
        return
    from .research_attempts import _KINDS
    commands = plan['launch_argv']
    cases = plan.get('cases')
    if not isinstance(commands, dict) or not commands or not isinstance(cases, list):
        raise InputError('launch_argv requires a nonempty mapping of declared cases')
    for case, kinds in commands.items():
        if not _text(case) or case not in cases or not case.isprintable():
            raise InputError('launch_argv requires a declared, printable case ID')
        if not isinstance(kinds, dict) or not kinds:
            raise InputError('launch_argv requires a nonempty mapping of attempt kinds')
        for kind, argv in kinds.items():
            if kind not in _KINDS or not _valid_argv(argv):
                raise InputError('launch_argv requires initial/resume/retry and a printable string '
                                 'array with a nonblank executable')


def _execution_scope(plan):
    """Validate optional per-case actions covered by one reviewed plan."""
    scope = plan.get('execution_scope')
    if 'execution_scope' not in plan:
        return {}
    cases = plan.get('cases')
    if (not isinstance(scope, dict) or not scope or not isinstance(cases, list)
            or any(not _text(case) for case in cases) or set(scope) - set(cases)):
        raise InputError('execution_scope must name declared cases')
    commands = plan.get('launch_argv', {})
    for case, actions in scope.items():
        if not isinstance(actions, dict) or not actions or set(actions) - {'initial', 'resume', 'retry'}:
            raise InputError(f'{case}: invalid execution scope actions')
        for kind, rule in actions.items():
            if (not isinstance(rule, dict) or set(rule) != {'max_attempts', 'after', 'evidence_required'}
                    or type(rule['max_attempts']) is not int or rule['max_attempts'] < 1
                    or not isinstance(rule['after'], list)
                    or any(state not in ('completed', 'failed') for state in rule['after'])
                    or not isinstance(rule['evidence_required'], dict)
                    or not _valid_argv(commands.get(case, {}).get(kind))):
                raise InputError(f'{case}: invalid scope for {kind}')
            checks = rule['evidence_required']
            if 'failed' in rule['after'] and (type(checks.get('exit_code')) is not int
                                              or not 1 <= checks['exit_code'] <= 255):
                raise InputError('failed predecessor requires a specific nonzero exit_code')
            if kind == 'initial' and (rule['max_attempts'] != 1 or rule['after']):
                raise InputError(f'{case}: initial scope allows one start without a predecessor')
            if kind != 'initial':
                budget = plan.get('execution_budget')
                maximum = budget.get(f'{kind}_limit') if isinstance(budget, dict) else None
                if not rule['after'] or type(maximum) is not int or maximum < rule['max_attempts']:
                    raise InputError(f'{case}: continuation requires predecessor states and a matching budget')
    return scope


def propose(directory, plan, *, inputs=None, code=None, files=(), pins=()):
    """Snapshot explicit inputs and record comparison omissions.

    inputs is an optional JSON file, code optional Python, files further files of
    any format copied into the snapshot (under files/), and pins files fixed by
    resolved path, size and SHA256 without copying (for example a GS manifest).
    At least one of inputs, code or files is required. Unknown formats are not
    audited and are listed as not checked. Does not discover dynamic
    dependencies, inspect GS arrays or import user code. Orphan snapshot
    directories after failed writes are not committed proposals.
    """
    if not isinstance(plan, dict):
        raise InputError('proposal must be a JSON object')
    _check_launch_argv(plan)
    _execution_scope(plan)
    from .research_attempts import _resume_spec
    specs = plan.get('checkpoint_resume', {})
    if not isinstance(specs, dict) or any(case not in plan.get('cases', []) for case in specs):
        raise InputError('checkpoint_resume requires declared cases')
    for case in specs.keys() | plan.get('launch_argv', {}).keys():
        _resume_spec(plan, case)
    files = [Path(item).expanduser() for item in files]
    if inputs is None and code is None and not files:
        raise InputError('supply --inputs, --code or at least one --file to snapshot')
    plan = _json_copy(plan)
    payload = None if inputs is None else Path(inputs).expanduser().read_bytes()
    python = None if code is None else Path(code).expanduser().read_bytes()
    copied = {}
    for item in files:
        name = _snapshot_name(item)
        if name in copied:
            raise InputError('duplicate snapshot file name: ' + name)
        copied[name] = item.read_bytes()
    pinned = [_pin_record(item) for item in pins]
    if len({pin['path'] for pin in pinned}) != len(pinned):
        raise InputError('duplicate pinned file')
    if type(plan.get('require_host_receipt', False)) is not bool:
        raise InputError('require_host_receipt must be boolean')
    _check_runtime(plan, pinned)
    with _locked(directory) as (root, state):
        error = _stage_error(state['task_id'], plan)
        if error:
            raise InputError(error)
        identifier = uuid.uuid4().hex
        target = root / 'proposals' / identifier
        target.mkdir(parents=True, exist_ok=False)
        snapshots = {}
        input_path = None
        if payload is not None:
            (target / 'input.json').write_bytes(payload)
            snapshots['input.json'] = _digest(payload)
            input_path = 'proposals/' + identifier + '/input.json'
        code_path = None
        if python is not None:
            (target / 'calculation.py').write_bytes(python)
            snapshots['calculation.py'] = _digest(python)
            code_path = 'proposals/' + identifier + '/calculation.py'
        if copied:
            (target / 'files').mkdir()
        for name, data in copied.items():
            (target / 'files' / name).write_bytes(data)
            snapshots['files/' + name] = _digest(data)
        entry = {
            'id': identifier,
            'plan': plan,
            'input_path': input_path,
            'code_path': code_path,
            'snapshots': snapshots,
            'gaps': _gaps(plan),
        }
        # Older proposals have neither key; omit empty ones to keep their shape.
        if pinned:
            entry['pins'] = pinned
        entry['sha256'] = _json_digest(entry)
        state['proposals'][identifier] = {
            'proposal': entry,
            'audit': None,
        }
        state['latest'] = identifier
        state['state'] = 'preparing'
        state['generation'] += 1
        _save(root, state)
        from .research_attempts import _attempt_summary
        summary = _attempt_summary(state, entry)
        response = dict(entry, unresolved_attempts=summary['unresolved_attempts'])
        return _json_copy(response)


_LATEST = object()


def _entry(root, state, proposal_id=_LATEST):
    identifier = state.get('latest') if proposal_id is _LATEST else proposal_id
    if not isinstance(identifier, str) or len(identifier) != 32:
        raise InputError('prepare a proposal first')
    try:
        uuid.UUID(hex=identifier)
        record = state['proposals'][identifier]
        entry = record['proposal']
        unsigned = {key: value for key, value in entry.items() if key != 'sha256'}
        if entry['sha256'] != _json_digest(unsigned) or entry['id'] != identifier:
            raise InputError('proposal checksum mismatch')
        for name, digest in entry['snapshots'].items():
            if name not in ('input.json', 'calculation.py') and not (
                    name.startswith('files/') and _snapshot_name(Path(name[6:])) == name[6:]):
                raise InputError('invalid snapshot member')
            path = root / 'proposals' / identifier / name
            if path.is_symlink() or _digest(path.read_bytes()) != digest:
                raise InputError('snapshot checksum mismatch')
        expected_input = ('proposals/' + identifier + '/input.json'
                          if 'input.json' in entry['snapshots'] else None)
        if entry['input_path'] != expected_input:
            raise InputError('invalid snapshot input path')
        expected_code = ('proposals/' + identifier + '/calculation.py'
                         if 'calculation.py' in entry['snapshots'] else None)
        if entry['code_path'] != expected_code:
            raise InputError('invalid snapshot code path')
    except (KeyError, TypeError, OSError) as error:
        raise InputError('invalid or missing proposal snapshot') from error
    return record, entry


def _checker_identity():
    from ._version import __version__
    from .preparation import _CHECK_JOB_DATA
    package = files('salmonpy')
    sources = {'__init__.py', 'research.py'}
    for name, module in sys.modules.copy().items():
        if not name.startswith('salmonpy.') or module is None:
            continue
        path = getattr(module, '__file__', None)
        if path is None:  # Namespace packages have no source file.
            continue
        relative = Path(path).relative_to(Path(__file__).parent).as_posix()
        if not relative.endswith('.py'):
            raise InputError('checker module has no Python source: ' + name)
        sources.add(relative)
    return {
        'package_version': __version__,
        'python': f'{sys.implementation.name}-{sys.version_info.major}.{sys.version_info.minor}',
        'sources': {name: _digest(package.joinpath(name).read_bytes()) for name in sorted(sources)},
        'data': {name: _digest(package.joinpath(name).read_bytes()) for name in _CHECK_JOB_DATA},
    }


def _available_checker():
    """An unavailable checker makes a prior pass stale, without hiding its results."""
    try:
        return _checker_identity()
    except (OSError, ImportError, ValueError):
        return None


def _checker_matches(saved, current, *, extra_sources=None):
    # The reader can have a different import set. Check the exact sources
    # recorded at inspection, including ones not imported by this process.
    if current is None:
        return False
    if saved == current:
        return True
    if not isinstance(saved, dict) or not isinstance(saved.get('sources'), dict):
        return False
    if {**saved, 'sources': {}} != {**current, 'sources': {}}:
        return False
    if not {'__init__.py', 'preparation.py', 'research.py'} <= saved['sources'].keys():
        return False
    sources = current.get('sources', {})
    if extra_sources is None:
        extra_sources = {}
    for name, expected in saved['sources'].items():
        if not name.endswith('.py') or not all(part.isidentifier() for part in name[:-3].split('/')):
            return False
        actual = sources.get(name, extra_sources.get(name))
        if actual is None:
            try:
                actual = _digest(files('salmonpy').joinpath(name).read_bytes())
            except OSError:
                return False
            extra_sources[name] = actual
        if actual != expected:
            return False
    return True


def _audit_changes(before, after):
    # Only unordered findings are sorted. Preserve nested order and JSON types,
    # including any newly introduced checker fields, by default.
    def normalized(report):
        result = dict(report)
        for key in ('errors', 'not_checked', 'advisory', 'warnings'):
            if isinstance(result.get(key), list):
                result[key] = sorted(result[key], key=_bytes)
        return result

    old, new = normalized(before), normalized(after)
    return {key: {'before': old.get(key), 'after': new.get(key)}
            for key in sorted(old.keys() | new.keys())
            if key not in old or key not in new or _bytes(old[key]) != _bytes(new[key])}


def _valid_audit(audit, proposal):
    if not isinstance(audit, dict) or not isinstance(audit.get('report'), dict):
        return False
    unsigned = {k: v for k, v in audit.items() if k != 'sha256'}
    return (audit.get('sha256') == _json_digest(unsigned)
            and audit.get('proposal_sha256') == proposal['sha256'])


def _review_audit(record):
    audit = record['audit']
    if 'review_sha256' not in audit:
        return audit
    digest = audit['review_sha256']
    original = record.get('audit_history', {}).get(digest)
    if (not _valid_audit(original, record['proposal']) or original['sha256'] != digest
            or _audit_changes(original['report'], audit['report'])):
        raise InputError('invalid equivalent audit reference')
    return original


def _inspect_hybrid_snapshots(root, entry, report):
    for item in report['checks'].get('snapshot_files', []):
        name = item['name']
        if Path(name).name not in ('inputfile', 'gs.inp', 'rt.inp'):
            continue
        from ._hybrid_preflight import audit as audit_hybrid
        try:
            text = (root / 'proposals' / entry['id'] / name).read_text(encoding='utf-8')
            final = Path(name).name != 'rt.inp'
            sym_name = str(Path(name).with_name('sym.dat').as_posix())
            operations = None
            if final and any(f['name'] == sym_name for f in report['checks']['snapshot_files']):
                operations = (root / 'proposals' / entry['id'] / sym_name).read_bytes()
            xc = audit_hybrid(text, final=final, operations=operations, report=item)
            if xc:
                item.update(status='hybrid_options_checked', xc=xc, final_layout=final)
        except (ValueError, OSError, OverflowError) as exc:
            item['status'] = 'failed'
            report['errors'].append({'phase': 'hybrid', 'path': name, 'message': str(exc)})
    from .preparation import _decide
    _decide(report)


def inspect(directory):
    """Run the existing static checker on exact snapshots; never execute Python."""
    from .preparation import check_job
    with _locked(directory) as (root, state):
        record, entry = _entry(root, state)
        checker = _checker_identity()
        report = check_job(None if entry['code_path'] is None else root / entry['code_path'],
                           None if entry['input_path'] is None else root / entry['input_path'])
        listed = sorted(name for name in entry['snapshots'] if name.startswith('files/'))
        extended = bool(listed or entry.get('pins'))
        report['not_checked'].extend([
            'Dynamic input references and original relative-path semantics are not resolved.',
            'This milestone does not audit compiled features, accepted GS, or execution scope.',
            'Checker identity covers recorded package sources, not every system dependency.',
            ('Only the listed snapshot and pinned files are fixed. Content checks are limited to reported items, '
             'and other files the calculation reads are not checked.') if extended else
            'Indirect pseudopotential, structure and GS file identities are not checked.',
        ])
        if listed:
            report['checks']['snapshot_files'] = [
                {'name': name, 'sha256': entry['snapshots'][name], 'status': 'not_checked'}
                for name in listed
            ]
        if entry.get('pins'):
            changed = {item['path']: item['error'] for item in _pin_mismatches(entry)}
            report['checks']['pins'] = [
                dict(pin, status='failed' if pin['path'] in changed else 'match')
                for pin in entry['pins']
            ]
            for path, error in changed.items():
                report['errors'].append({'phase': 'pins', 'path': path, 'message': error})
        from .local_mpi import plan_resources
        try:
            resources = plan_resources(entry['plan'])
            if resources:
                report.setdefault('warnings', []).extend(resources.pop('warnings', []))
                report['checks']['resources'] = resources
                if resources.get('allocation_checked') is False:
                    report['not_checked'].append('Node capacity and rank placement require a runtime check.')
        except (InputError, OSError) as exc:
            report['errors'].append(dict(phase='resources', message=str(exc)))
        _inspect_hybrid_snapshots(root, entry, report)
        _entry(root, state)
        current = _checker_identity()
        if not _checker_matches(checker, current):
            raise InputError('audit checker changed during inspection')
        if 'sources' in current:
            current['sources'] = {**checker['sources'], **current['sources']}
        checker = current
        audit = {
            'proposal_sha256': entry['sha256'],
            'checker': checker,
            'report': report,
        }
        previous = record.get('audit')
        result = dict(report)
        if previous is not None:
            valid = _valid_audit(previous, entry)
            changes = (_audit_changes(previous['report'], report) if valid
                       else {'audit': {'before': 'invalid', 'after': report['status']}})
            equivalent = valid and not changes and report['status'] == 'passed'
            result['reaudit'] = {'changes': changes, 'review_required': not equivalent}
            if valid and checker == previous.get('checker') and _bytes(report) == _bytes(previous['report']):
                audit = previous
            else:
                if valid:
                    record.setdefault('audit_history', {})[previous['sha256']] = previous
                # A later reversion must not revive an earlier review.
                audit['revision'] = state['generation'] + 1
                if equivalent:
                    audit['review_sha256'] = _review_audit(record)['sha256']
        if audit is not previous:
            audit['sha256'] = _json_digest(audit)
        record['audit'] = audit
        if audit is not previous and 'review_sha256' in audit:
            packet = _review_packet(state, entry, _review_audit(record))
            record.setdefault('reaudit_links', []).append({
                'packet_sha256': packet['packet_sha256'],
                'previous_audit_sha256': previous['sha256'],
                'audit_sha256': audit['sha256'],
            })
        state['generation'] += 1
        _save(root, state)
        return _json_copy(result)


def _audit_verdict(record, checker, *, extra_sources=None):
    """Return the status and its verified review record for this read only."""
    audit = record.get('audit')
    if audit is None:
        return 'missing', None
    if not _valid_audit(audit, record['proposal']) or audit['report'].get('status') != 'passed':
        return 'failed', None
    try:
        review = _review_audit(record)
    except (InputError, TypeError, AttributeError):
        return 'failed', None
    if not _checker_matches(audit.get('checker'), checker, extra_sources=extra_sources):
        return 'stale', None
    return 'current', review


class _PinMismatch(InputError):
    pass


def _packet(root, state, *, verdict=None):
    record, entry = _entry(root, state)
    gaps = _gaps(entry['plan'])
    if gaps:
        raise InputError('incomplete comparison proposal: ' + ', '.join(gaps))
    audit = record['audit']
    if not isinstance(audit, dict):
        raise InputError('current static audit required')
    if verdict is None:
        verdict = _audit_verdict(record, _available_checker())
    status, review = verdict
    if status != 'current':
        raise InputError('static audit is failed or stale; inspect exact snapshots again')
    changed = _pin_mismatches(entry)
    if changed:
        raise _PinMismatch('pinned file changed or missing: ' + changed[0]['path'] + '; propose again')
    return _review_packet(state, entry, review)


def _review_packet(state, entry, audit):
    packet = {
        'project_id': state['project_id'],
        'purpose': state['purpose'],
        'proposal_id': entry['id'],
        'proposal_sha256': entry['sha256'],
        'task_id': state['task_id'],
        'lang': state['lang'],
        'plan': entry['plan'],
        'audit_sha256': audit['sha256'],
        'not_checked': audit['report']['not_checked'],
        'human_approved': False,
    }
    # Shown only when used, so packets of older proposals keep their digest.
    listed = {name[6:]: digest for name, digest in entry['snapshots'].items() if name.startswith('files/')}
    if listed:
        packet['files'] = listed
    if entry.get('pins'):
        packet['pins'] = entry['pins']
    packet['packet_sha256'] = _json_digest(packet)
    return packet


_SUMMARY_FIELDS = ('attempt_history', 'unresolved_attempts', 'launch_blockers', 'attempt_budget')


def _display_packet(root, state):
    from .research_attempts import _attempt_summary
    packet = _packet(root, state)
    summary = _attempt_summary(state, state['proposals'][packet['proposal_id']]['proposal'])
    return dict(packet, **summary, attempt_summary_sha256=_json_digest(summary))


def _matches_display(shown, packet):
    """Check the saved snapshot independently of subsequent attempt transitions."""
    if not isinstance(shown, dict) or set(shown) != set(packet) | set(_SUMMARY_FIELDS) | {'attempt_summary_sha256'}:
        return False
    summary = {k: shown[k] for k in _SUMMARY_FIELDS}
    return (shown['attempt_summary_sha256'] == _json_digest(summary)
            and _bytes({k: shown[k] for k in packet}) == _bytes(packet))


def display(directory):
    """Return and record an exact review packet; no host display or approval proof."""
    with _locked(directory) as (root, state):
        packet = _display_packet(root, state)
        state['displayed'] = packet
        state['presentation'] = None  # invalidate an outstanding terminal prompt too
        # Keep the one-time challenge out of the stable review packet and ledger.
        state['chat_display'] = {'id': uuid.uuid4().hex, 'thread': _conversation_digest()}
        state['state'] = 'review_packet_ready'
        state['generation'] += 1
        _save(root, state)
        return _json_copy(packet)


def _same_presentation(root, state, packet):
    if state['latest'] != packet['proposal_id']:
        raise InputError('proposal changed while waiting for manual confirmation')
    current = _packet(root, state)
    if not _matches_display(packet, current):
        raise InputError('proposal or audit changed while waiting for manual confirmation')


# Environment variables that AI coding tools set in the shells they run.
# A heuristic usability guard, not authentication: a process can clear them.
_AGENT_MARKERS = ('CLAUDECODE', 'AI_AGENT', 'CODEX_SANDBOX', 'CODEX_SANDBOX_NETWORK_DISABLED')


def _refuse_agent_shell(operation):
    """Refuse a manual declaration started from an AI tool's shell."""
    found = [name for name in _AGENT_MARKERS if os.environ.get(name)]
    if found:
        raise InputError(
            operation + ' was started from an AI tool shell (' + ', '.join(found)
            + '); the human runs it in their own terminal. AI must not act for the operator')


def _print_review_value(value, indent='  ', labels=None):
    """Render JSON values as indented terminal text with escaped controls."""
    def scalar(item):
        if not isinstance(item, str):
            return json.dumps(item, ensure_ascii=False)
        return ''.join(char if char.isprintable() else ascii(char)[1:-1] for char in item)

    if isinstance(value, dict) and value:
        for key, item in value.items():
            label = labels.get(key, key) if labels else key
            if (key in ('grid', 'k_points') and isinstance(item, list) and len(item) == 3
                    and all(type(component) is int for component in item)):
                print(indent + scalar(label) + '  ' + ' × '.join(map(str, item)))
            elif item and isinstance(item, (dict, list)):
                print(indent + scalar(label))
                _print_review_value(item, indent + '  ', labels)
            else:
                print(indent + scalar(label) + '  ' + scalar(item))
    elif isinstance(value, list) and value:
        for item in value:
            if item and isinstance(item, (dict, list)):
                print(indent + '-')
                _print_review_value(item, indent + '  ', labels)
            else:
                print(indent + '- ' + scalar(item))
    else:
        print(indent + scalar(value))


_NOT_CHECKED_JA = {
    'Agreement between Python code and input parameters or paths.':
        'Pythonコードと入力パラメータ・パスの整合性',
    'Imported modules, runtime/MPI availability and native namelist semantics.':
        'インポート先、実行環境・MPIの利用可否、ネイティブ namelist の意味',
    'Physical convergence, GS compatibility and memory capacity.':
        '物理量の収束、GSの互換性、メモリ容量',
    'Python source was not supplied.': 'Pythonソースの提示なし',
    'Input JSON was not supplied.': '入力JSONの提示なし',
    'Dynamic input references and original relative-path semantics are not resolved.':
        '動的な入力参照と、元の相対パスが指すファイル',
    'This milestone does not audit compiled features, accepted GS, or execution scope.':
        'ビルド時の機能、採用済みGS、実行範囲',
    'Checker identity covers recorded package sources, not every system dependency.':
        '監査器の識別情報に含まれないシステム依存関係',
    'Indirect pseudopotential, structure and GS file identities are not checked.':
        '間接参照される擬ポテンシャル・構造・GSファイルの同一性',
    ('Only the listed snapshot and pinned files are fixed. Content checks are limited to reported items, '
     'and other files the calculation reads are not checked.'):
        '明示した検査項目以外のファイル内容と、計算が参照する一覧外のファイル',
}

_COMPARISON_LABELS_JA = {
    'applicability': '適用範囲', 'benefits': '利点', 'risks': 'リスク',
    'fixed_and_changed': '固定する条件と変更する条件', 'cost': '費用',
    'basis': '根拠', 'kind': '区分', 'source': '出典', 'criteria': '判定基準',
    'description': '説明', 'status': '状態', 'figures': '確認する図',
    'quantity': '物理量', 'reference': '比較対象', 'x': '横軸', 'y': '縦軸',
    'reason': '理由', 'uncertainty': '不確かさ',
}


_COMPARISON_LABELS_EN = {
    'applicability': 'When to use', 'benefits': 'Benefits', 'risks': 'Risks',
    'fixed_and_changed': 'What stays fixed and what changes', 'cost': 'Cost',
    'basis': 'Basis', 'kind': 'Type', 'source': 'Source', 'criteria': 'Decision criteria',
    'description': 'Description', 'status': 'Status', 'figures': 'Figures to review',
    'quantity': 'Quantity', 'reference': 'Reference', 'x': 'X axis', 'y': 'Y axis',
    'reason': 'Reason', 'uncertainty': 'Uncertainty',
}


def _print_accept_review(packet, *, inspected_sha256=None):
    """Present every packet field while putting the decision items first."""
    ja = packet['lang'] == 'ja'
    print('計算開始前の提案確認' if ja else 'Review proposal before calculation')
    if 'slurm' in packet['plan']:
        print('Slurmの自動投入が待機中の場合、この確認後にジョブが投入されます。' if ja else
              'If automatic Slurm submission is waiting, confirming can submit this job.')
    else:
        print('この操作で提案への確認を記録します。計算の起動は別操作です。' if ja else
              'This records your confirmation of the proposal. Starting the calculation is a separate step.')
    print('本人が自分の端末で操作してください。' if ja else
          'Use your own terminal. This declaration is not proof of human identity.')
    if 'runtime_unavailable' in packet['launch_blockers']:
        print('実行ファイルが未準備です。用意した後に再提案してください。' if ja else
              'The executable is unavailable. Prepare it and submit a new proposal.')
    plan = packet['plan']
    labels = {
        'purpose': '目的', 'cases': 'ケース', 'endpoint': '終了条件',
        'conditions': '条件', 'resources': '資源', 'runtime': '実行環境',
        'launch_blockers': '起動を妨げる項目', 'unresolved_attempts': '未解決の試行',
        'not_checked': '未検査事項', 'accuracy': '精度重視', 'lower_cost': '費用重視',
        'attempt_budget': '試行枠', 'attempt_history': '試行履歴',
    } if ja else {
        'purpose': 'Purpose', 'cases': 'Cases', 'endpoint': 'Stopping point',
        'conditions': 'Conditions', 'resources': 'Resources', 'runtime': 'Runtime',
        'grid': 'Real-space grid', 'k_points': 'k-point mesh',
        'launch_blockers': 'Launch blockers', 'unresolved_attempts': 'Unresolved attempts',
        'not_checked': 'Items not checked', 'accuracy': 'Accuracy-focused option',
        'lower_cost': 'Lower-cost option', 'attempt_budget': 'Attempt budget',
        'attempt_history': 'Attempt history',
    }
    comparison_labels = _COMPARISON_LABELS_JA if ja else _COMPARISON_LABELS_EN
    review_items = {key: packet[key] for key in ('launch_blockers', 'unresolved_attempts', 'not_checked')}
    if ja:
        review_items['not_checked'] = [_NOT_CHECKED_JA.get(item, item) for item in review_items['not_checked']]
    verification = {key: value for key, value in packet.items()
                    if key not in ('purpose', 'plan', 'not_checked', *_SUMMARY_FIELDS)}
    if 'slurm' in plan and inspected_sha256 is not None:
        label = '現在の監査 SHA256' if ja else 'Current audit SHA256'
        verification[label] = inspected_sha256
    sections = (
        ('目的と対象ケース', 'Purpose and cases',
         {'purpose': packet['purpose'], 'cases': plan['cases'], 'endpoint': plan['endpoint']}),
        ('計算条件と資源', 'Calculation conditions and resources',
         {key: plan[key] for key in ('conditions', 'resources', 'runtime') if key in plan}),
        ('起動を妨げる項目と未検査事項', 'Launch blockers and items not checked',
         review_items),
        ('比較案と判断材料', 'Alternatives and review criteria', plan['comparison']),
        ('実行予算と試行履歴', 'Attempt budget and history',
         {key: packet[key] for key in ('attempt_budget', 'attempt_history')}),
        ('対象ファイルと照合情報', 'Files and verification details', verification),
        ('提案の追加項目', 'Additional proposal fields',
         {key: value for key, value in plan.items()
          if key not in ('cases', 'endpoint', 'conditions', 'resources', 'runtime', 'comparison')}),
    )
    for japanese, english, value in sections:
        if value:
            print('\n' + (japanese if ja else english))
            section_labels = dict(labels, **comparison_labels) if value is plan['comparison'] else labels
            _print_review_value(value, labels=section_labels)


def _launch_match(argv, pinned, ja):
    # No PATH lookup or shell expansion. A launcher argument is weaker evidence
    # than a direct match and does not establish what the launcher will run.
    launcher = Path(argv[0]).name in ('mpiexec', 'mpiexec.hydra', 'mpirun', 'srun', 'orterun')
    if pinned:
        for index, arg in enumerate(argv):
            if index and not launcher:
                break
            if arg == pinned:
                if index:
                    return '固定パスが引数に一致' if ja else 'Pinned path in launcher arguments'
                return '固定実行ファイルに一致' if ja else 'Pinned executable matches'
    return '照合なし' if ja else 'Not verified'


def _print_launch_summary(packet, ja):
    plan = packet['plan']
    for case, spec in plan.get('checkpoint_resume', {}).items():
        print('  ' + ('再開' if ja else 'Resume') + f" [{case}] {spec['source_request']} {spec['directory']} "
              f"SHA256={spec['manifest_sha256']} step={spec['resume']['step']}..{spec['resume']['stop_step']}")
    if 'launch_argv' not in plan:
        return
    _check_launch_argv(plan)  # Older proposals predate validation at propose.
    target = plan.get('runtime', {}).get('executable')
    pinned = next((pin['path'] for pin in packet.get('pins', []) if pin['path'] == target), None)
    print('  起動コマンド' if ja else '  Launch commands')
    for case in plan['cases']:
        for kind, argv in plan['launch_argv'].get(case, {}).items():
            command = _human_command(plan, {'case_id': case, 'kind': kind})
            print(f'    {case} / {kind}  [{_launch_match(argv, pinned, ja)}]')
            print('      ' + command)
            if 'execution_scope' in plan:
                print('      execution_scope:', plan['execution_scope'].get(case, {}).get(kind, 'excluded'))


def _print_accept_summary(packet):
    """Show the decision scope again immediately before the confirmation line."""
    ja = packet['lang'] == 'ja'
    plan = packet['plan']

    def short(value, limit):
        value = ' '.join(value.split())
        return value if len(value) <= limit else value[:limit - 1] + '…'

    conditions = plan['conditions']
    stage_purpose = conditions.get('stage_purpose') if isinstance(conditions, dict) else None
    purpose = stage_purpose if isinstance(stage_purpose, str) and stage_purpose.strip() else packet['purpose']
    cases = plan['cases']
    case_names = ', '.join(short(case, 28) for case in cases[:3])
    if len(cases) > 3:
        case_names += ', …'
    blockers = packet['launch_blockers']
    if blockers:
        blocker_text = f"{len(blockers)}{'件' if ja else ''} ({short(blockers[0], 60)})"
    else:
        blocker_text = 'なし' if ja else 'None'
    slurm = plan.get('slurm')
    if 'slurm' in plan:
        launch = ('Slurm自動投入が待機中ならジョブを投入' if ja else
                  'May submit if automatic Slurm submission is waiting')
    else:
        launch = ('確認を記録。計算起動は別操作' if ja else
                  'Record confirmation. Launch is a separate step')
    if isinstance(slurm, dict) and isinstance(slurm.get('time'), str):
        launch += f" ({'制限時間' if ja else 'time limit'} {short(slurm['time'], 20)})"
    resources = plan['resources']
    if isinstance(resources, dict):
        ranks = resources.get('mpi_ranks', resources.get('ranks'))
        threads = resources.get('threads')
        if type(ranks) is int and type(threads) is int:
            launch += f" | MPI {'ランク' if ja else 'ranks'} {ranks} / {'スレッド' if ja else 'threads'} {threads}"
    remaining = ' / '.join(
        f"{label} {packet['attempt_budget'][kind]['remaining']}"
        for kind, label in zip(('initial', 'resume', 'retry'),
                               ('初回', '再開', '再試行') if ja else ('initial', 'resume', 'retry'))
        if kind in packet['attempt_budget']
    )
    summary = {
        ('目的' if ja else 'Purpose'): short(purpose, 100),
        ('対象ケース' if ja else 'Cases'): f"{len(cases)}{'件' if ja else ''} ({case_names})",
        ('確認後の動作' if ja else 'After confirmation'): launch,
        ('起動を妨げる項目' if ja else 'Launch blockers'): blocker_text,
    }
    if remaining:
        summary['残り試行枠' if ja else 'Remaining attempts'] = remaining
    print('\n承認対象の要約' if ja else '\nConfirmation summary')
    _print_review_value(summary)
    _print_launch_summary(packet, ja)


def _manual_accept(directory):
    """CLI-only operator declaration, not an authenticated human decision.

    TTY is a usability guard, not proof of identity: an AI can create a PTY.
    No text argument, host event ingestion or execution authorization is exposed.
    Never hold the project lock while waiting for terminal input.
    """
    _refuse_agent_shell('manual accept')
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise InputError('manual accept requires an interactive terminal; AI must not act for the operator')
    with _locked(directory) as (root, state):
        packet = _display_packet(root, state)
        inspected_sha256 = state['proposals'][packet['proposal_id']]['audit']['sha256']
        display_id = (state.get('chat_display') or {}).get('id')
    _print_accept_review(packet, inspected_sha256=inspected_sha256)
    print('\n確認する場合は、末尾の CONFIRM 行を入力してください。変更が必要なら Ctrl+C で中止します。'
          if packet['lang'] == 'ja' else
          '\nTo confirm this proposal, enter the final CONFIRM line. Press Ctrl+C to cancel.')
    _print_accept_summary(packet)
    sys.stdout.flush()
    # Persist the presentation only after its complete output was flushed.
    with _locked(directory) as (root, state):
        _same_presentation(root, state, packet)
        if (state.get('chat_display') or {}).get('id') != display_id:
            raise InputError('display changed while printing terminal review')
        presentation = {
            'id': uuid.uuid4().hex,
            'proposal_id': packet['proposal_id'],
            'proposal_sha256': packet['proposal_sha256'],
            'packet_sha256': packet['packet_sha256'],
            'attempt_summary_sha256': packet['attempt_summary_sha256'],
            'attempt_summary': {k: packet[k] for k in _SUMMARY_FIELDS},
            'source': 'manual_terminal_output',
            'human_reading_verified': False,
        }
        state['presentation'] = presentation
        state['state'] = 'manual_confirmation_pending'
        state['generation'] += 1
        _save(root, state)
    phrase = 'CONFIRM ' + packet['proposal_id'] + ' ' + packet['packet_sha256']
    print(phrase)
    sys.stdout.flush()
    try:
        response = sys.stdin.readline(512)
    except KeyboardInterrupt:
        raise InputError('確認を中止しました。' if packet['lang'] == 'ja'
                         else 'Confirmation cancelled.') from None
    if response.rstrip('\r\n') != phrase:
        raise InputError('confirmation phrase did not match; no confirmation recorded')
    with _locked(directory) as (root, state):
        _same_presentation(root, state, packet)
        if _bytes(_display_packet(root, state)) != _bytes(packet):
            raise InputError('attempts changed while waiting for manual confirmation')
        if state.get('presentation') != presentation:
            raise InputError('presentation changed while waiting for manual confirmation')
        if state['proposals'][packet['proposal_id']]['audit']['sha256'] != inspected_sha256:
            raise InputError('audit changed while waiting for manual confirmation')
        confirmation = {
            'id': uuid.uuid4().hex,
            'kind': 'proposal_scope_declaration',
            'project_id': state['project_id'],
            'proposal_id': packet['proposal_id'],
            'proposal_sha256': packet['proposal_sha256'],
            'packet_sha256': packet['packet_sha256'],
            'presentation_id': presentation['id'],
            'inspected_sha256': inspected_sha256,
            'attempt_summary_sha256': packet['attempt_summary_sha256'],
            'display_id': display_id,
            'source': 'manual_operator_declaration',
            'human_identity_verified': False,
            'host_tool_restrictions_verified': False,
            'execution_authorized': False,
        }
        state.setdefault('confirmations', []).append(confirmation)
        state['state'] = 'manual_confirmation_recorded'
        state['generation'] += 1
        _save(root, state)
        return _json_copy(confirmation)


def _manual_matches(state, packet):
    """Use only a freshly checked packet from this operation."""
    records = state.get('confirmations', [])
    if not records or packet is None:
        return False
    latest = records[-1]
    return (isinstance(latest.get('id'), str) and len(latest['id']) == 32
            and latest.get('display_id') == (state.get('chat_display') or {}).get('id')
            and latest.get('project_id') == state['project_id']
            and latest.get('proposal_id') == packet['proposal_id']
            and latest.get('proposal_sha256') == packet['proposal_sha256']
            and latest.get('packet_sha256') == packet['packet_sha256']
            and latest.get('kind') == 'proposal_scope_declaration'
            and latest.get('source') == 'manual_operator_declaration'
            and latest.get('human_identity_verified') is False
            and latest.get('execution_authorized') is False)


@contextmanager
def _chat_inbox():
    """Independent host publishes receipts here. No project or environment override."""
    import stat
    if os.name != 'posix' or not os.geteuid():
        raise PermissionError('a separate privileged publisher is required')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parts = (['private'] if sys.platform == 'darwin' else []) + [
        'var', 'lib', 'salmonpy', 'chat-v1', str(os.geteuid())]
    fd = os.open('/', flags)
    try:
        for part in parts:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
            info = os.fstat(fd)
            if info.st_uid != 0 or stat.S_IMODE(info.st_mode) & 0o022:
                raise PermissionError('unsafe chat inbox')
        yield fd
    finally:
        os.close(fd)


def _chat_available():
    try:
        with _chat_inbox():
            return True
    except OSError:
        return False


def _read_host_event(name):
    import stat
    with _chat_inbox() as directory:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, 'rb', buffering=0) as stream:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_nlink != 1
                    or info.st_mode & 0o022 or not 0 < info.st_size <= 8192):
                return None
            data = stream.read(8193)
            if len(data) != info.st_size:
                return None
    return data


def _host_receipt(binding, *, kind='confirm_run'):
    """Require a protected reply event, including the exact display and conversation."""
    try:
        data = _read_host_event(_json_digest(binding) + '.json')
        if not data:
            return None
        event = json.loads(data.decode('utf-8'))
    except (OSError, ValueError, RecursionError):
        return None
    if (not isinstance(event, dict) or event.get('origin') != 'human'
            or event.get('kind') != kind or event.get('binding') != binding
            or not _text(event.get('event_id')) or len(event['event_id']) > 256):
        return None
    return _digest(data)


def _chat_binding(state, packet):
    """Bind a human-readable one-time reply to the displayed evidence."""
    display = state.get('chat_display')
    thread = _conversation_digest()
    if not thread or not isinstance(display, dict) or display.get('thread') != thread:
        return None
    nonce = display.get('id')
    if not isinstance(nonce, str) or len(nonce) != 32:
        return None
    binding = {key: packet[key] for key in (
        'project_id', 'proposal_id', 'proposal_sha256', 'packet_sha256',
        'audit_sha256', 'attempt_summary_sha256')}
    binding.update(presentation_id=nonce, conversation_sha256=thread,
                   require_host_receipt=packet['plan'].get('require_host_receipt', False))
    binding['reply'] = 'RUN ' + packet['proposal_id'] + ' ' + _json_digest(binding)[:16]
    return binding


def record_chat(directory, *, reply):
    """Record a transcribed chat decision. No identity proof, GS adoption or launch."""
    with _locked(directory) as (root, state):
        packet = _display_packet(root, state)
        if _bytes(state.get('displayed')) != _bytes(packet):
            raise InputError('proposal, audit or attempts changed; display again')
        binding = _chat_binding(state, packet)
        if not binding or reply != binding['reply']:
            raise InputError('exact reply to the current display in the same conversation required')
        # Recheck pending GS reviews and unresolved attempts under the project lock.
        summary = status(root)['summary']
        actions = summary['next_actions']
        if _reservation_blocked(summary) or not actions or actions[0]['action'] != 'confirm_in_chat':
            raise InputError('chat decision already recorded or blocked by current review state')
        if any(item.get('presentation_id') == binding['presentation_id']
               for item in state.get('chat_confirmations', [])):
            raise InputError('display already used; display again before confirming')
        receipt = _host_receipt(binding) if binding['require_host_receipt'] else None
        if binding['require_host_receipt'] and not receipt:
            raise InputError('independent host reply receipt required; use human terminal confirmation')
        record = dict(binding, id=uuid.uuid4().hex, kind='proposal_scope_declaration',
                      source='host_chat_receipt' if receipt else 'transcribed_chat_reply',
                      receipt_sha256=receipt, human_identity_verified=False,
                      execution_authorized=False, host_tool_restrictions_verified=False)
        state.setdefault('chat_confirmations', []).append(record)
        state['state'] = 'chat_confirmation_recorded'
        state['generation'] += 1
        _save(root, state)
        return record


def _current_chat_confirmation(state):
    history = state.get('chat_confirmations')
    if not history or not isinstance(history, list) or not isinstance(history[-1], dict):
        return False
    binding = _chat_binding(state, state['displayed'])
    latest = history[-1]
    return bool(binding and isinstance(latest.get('id'), str) and len(latest['id']) == 32
                and latest.get('kind') == 'proposal_scope_declaration'
                and latest.get('human_identity_verified') is False
                and latest.get('execution_authorized') is False
                and all(latest.get(k) == v for k, v in binding.items())
                and _matches_chat_source(latest, binding))


def _confirmation_for_display(state, packet):
    """Resolve one confirmation for an already matched display, including its method."""
    if _manual_matches(state, packet):
        return state['confirmations'][-1]['id'], 'terminal'
    if _current_chat_confirmation(state):
        latest = state['chat_confirmations'][-1]
        return latest['id'], latest['source']
    return None, None


def _matches_chat_source(record, binding):
    if not binding['require_host_receipt']:
        return record.get('source') == 'transcribed_chat_reply' and record.get('receipt_sha256') is None
    return (record.get('source') == 'host_chat_receipt' and _text(record.get('receipt_sha256'))
            and record['receipt_sha256'] == _host_receipt(binding))


def status(directory):
    """Read metadata even from a relocated copy, without approval or solver imports."""
    root = Path(directory).expanduser().resolve(strict=True)
    state = _load(root)
    from .research_attempts import _attempt_summary
    # Overlay durable stops in this read-only view even if ledger I/O failed.
    for attempt in state['attempts'].values():
        if 'scheduler' in attempt:
            from .research_scheduler import _project_stopped
            trial = attempt['scheduler']
            if _project_stopped(root, trial['ticket']):
                trial['blockers'] = sorted(set(trial['blockers']) | {'handoff_record_error'})
                attempt['state'] = 'unknown'
    result = dict(state)
    latest = state['proposals'].get(state.get('latest'), {}).get('proposal')
    result.update(_attempt_summary(state, latest))
    result['read_only'] = not _same_folder(state.get('identity'), root)
    result['identity_notes'] = _identity_notes(state.get('identity'), root)
    result['approval_available'] = False
    result['manual_confirmation_available'] = os.name == 'posix' and not result['read_only']
    result['human_approved'] = False
    result['solver_started'] = False
    # Public summaries expose the detached plan while retaining full proposal evidence.
    checker = _available_checker() if state['proposals'] else None
    result['proposals'] = {}
    latest_verdict = None
    extra_sources = {}  # Measured digests only, scoped to this status read.
    for key, value in state['proposals'].items():
        verdict = _audit_verdict(value, checker, extra_sources=extra_sources)
        if key == state.get('latest'):
            latest_verdict = verdict
        result['proposals'][key] = dict(value, plan=value['proposal']['plan'], audit_status=verdict[0])
    result['summary'] = _summary(root, state, result, latest_verdict)
    for key in ('current_manual_confirmation', 'current_chat_confirmation', 'current_confirmation'):
        result[key] = result['summary'][key]
    return result


def review_checkpoint_resume(directory, checkpoint, *, request_id, proposal_sha256,
                             manifest_sha256, resume):
    """Read-only same-layout review. Caller supplies independent plan and file pins.

    Neither the association of files to a job nor operator evidence is authenticated.
    Never reserve, release, adopt or launch from this result.
    """
    from .checkpointing import inspect_native_checkpoint_bundle

    def source():
        view = status(directory)
        row = view['attempts'].get(request_id)
        if (view['read_only'] or view['unresolved_attempts'] or not row
                or row['state'] not in ('failed', 'completed')
                or row['proposal_id'] != view['latest'] or row['proposal_sha256'] != proposal_sha256
                or view['summary']['latest_proposal']['audit_status'] != 'current'
                or any(x.startswith('legacy_conflict:') for x in view['launch_blockers'])):
            raise InputError('resolve attempts and verify the current audited source before resume review')
        return view['generation'], row['case_id'], view['attempt_budget']['resume']['remaining']

    binding = source()
    if resume is None:
        raise InputError('explicit checkpoint resume conditions required')
    checkpoint = Path(checkpoint).expanduser().resolve()
    result = inspect_native_checkpoint_bundle(checkpoint, manifest_sha256=manifest_sha256, resume=resume)
    result['checkpoint_resume'] = {binding[1]: dict(source_request=request_id,
        source_proposal_sha256=proposal_sha256, directory=str(checkpoint),
        manifest_sha256=manifest_sha256, resume=_json_copy(resume))}
    if source() != binding:
        raise InputError('research records changed during checkpoint review')
    return dict(result, request_id=request_id, case_id=binding[1], resume_remaining=binding[2],
                source_authenticated=False, solver_started=False, restart_registered=False)


def _quote(value):
    import shlex
    return shlex.quote(str(value))


def _command(operation, root, *options):
    return ' '.join(['python -m salmonpy.research', operation, _quote(root), *options])


def _gs_requests(root, record, entry):
    """Summarize recorded GS saves for one proposal; read only."""
    from .research_gs_review import declaration_status
    rows = []
    history = record.get('gs_completions', {})
    # A later failure cannot replace saved evidence that still needs terminal review.
    entries = set(record.get('gs_completion_latest', {}).items())
    entries.update((value['request_id'], key) for key, value in history.items()
                   if value.get('save_status') == 'completed')
    for request_id, identifier in sorted(entries):
        value = history.get(identifier, {})
        decisions = record.get('gs_save_decisions', {}).get(identifier, [])
        try:
            review = declaration_status(root, proposal_id=entry['id'], proposal_sha256=entry['sha256'],
                                        request_id=request_id, completion_id=identifier)
        except (InputError, OSError, ValueError, KeyError, TypeError):
            review = {}
        rows.append({
            'evidence_error': review.get('evidence_error'),
            'excluded': identifier in record.get('gs_exclusions', {}),
            'retry_id': decisions[-1].get('retry_id') if decisions else None,
            'request_id': request_id,
            'completion_id': identifier,
            'save_decision': decisions[-1]['decision'] if decisions else None,
            'state': value.get('state'),
            'converged': value.get('converged'),
            'current_gs_declaration': (review.get('current_gs_declaration') is True
                                       or review.get('current_manual_declaration') is True),
            'current_chat_declaration': review.get('current_chat_declaration') is True,
            'chat_error': review.get('chat_error'),
            'current_manual_declaration': review.get('current_manual_declaration') is True,
        })
    return rows


def _stage(plan, task=None):
    """Read structured declarations only. Preserve the original signed plan."""
    kinds = set()

    def collect(scope):
        if not isinstance(scope, dict):
            return
        stages = scope.get('stages', [])
        if not isinstance(stages, list):
            kinds.add('invalid')
            return
        for value in ([scope['stage']] if 'stage' in scope else []) + stages:
            if not _text(value):
                kinds.add('invalid')
                continue
            name = value.strip().lower()
            if name in ('gs', 'ground_state', 'ground-state'):
                kinds.add('gs')
            elif task in ('research_optical_fdtd_workflow', 'research_mixed_workflow'):
                # Fit, pilot and response labels may coexist. None permits a GS save.
                kinds.add('non_gs')
            elif name in ('rt', 'response'):
                kinds.add('response')
            else:
                kinds.add('other')

    scopes = (plan, plan.get('conditions'))
    for scope in scopes:
        collect(scope)
    declared = bool(kinds)
    covered = set()
    for scope in scopes:
        if not isinstance(scope, dict):
            continue
        cases = scope.get('case_parameters', [])
        if isinstance(cases, dict):
            rows = cases.items()
        elif isinstance(cases, list):
            rows = ((case.get('case_id'), case) for case in cases if isinstance(case, dict))
        else:
            continue
        for key, case in rows:
            if isinstance(case, dict):
                for item in (case, case.get('conditions')):
                    collect(item)
                    if isinstance(item, dict) and ('stage' in item or item.get('stages')) and _text(key):
                        covered.add(key)
    if 'invalid' in kinds or len(kinds) > 1:
        return 'conflict'
    # An isolated per-case RT label cannot waive review for other cases.
    if not declared and kinds == {'response'}:
        ids = plan.get('cases')
        if not isinstance(ids, list) or not ids or not all(_text(k) and k in covered for k in ids):
            return None
    return next(iter(kinds), None)


def _response_only(plan):
    return _stage(plan) == 'response'


def _requires_gs(task, plan):
    return task == 'research_gs_workflow' and not _response_only(plan)


def _stage_error(task, plan):
    stage = _stage(plan, task)
    if stage == 'conflict':
        return 'Conflicting or malformed stage declarations; separate GS and response proposals.'
    if stage == 'gs' and task != 'research_gs_workflow':
        return 'GS requires research_gs_workflow for gs-record and adoption review.'


def _review_blocked(summary, *, planning_request=None):
    return bool(summary['attention']) or any(
        a['action'] in ('reconcile_attempt', 'gs-record', 'gs-declare', 'check_slurm_job', 'ingest-scheduler')
        for a in summary['next_actions']
        if planning_request is None or planning_request not in (a.get('unbound_planning_request'), a.get('scheduler_request')))


def _reservation_blocked(summary):
    return _review_blocked(summary) or summary['pending_gs_attempt']


def _human_command(plan, row):
    commands = plan.get('launch_argv')
    kinds = commands.get(row['case_id']) if isinstance(commands, dict) else None
    argv = kinds.get(row['kind']) if isinstance(kinds, dict) else None
    if _valid_argv(argv):
        return ' '.join(_quote(arg) for arg in argv)
    return None


def _claude_host():
    return bool(os.environ.get('CLAUDECODE'))


_batch_conversation = ContextVar('batch_conversation', default=None)


def _conversation_digest():
    # Advisory continuity only. Host metadata cannot prove human approval.
    # Claude's SessionStart event is not available to later CLI invocations.
    if _claude_host():
        return None
    value = os.environ.get('CODEX_THREAD_ID', '').strip()
    return _digest(value.encode('utf-8')) if value else _batch_conversation.get()


def _summary(root, state, result, latest_verdict):
    """Advisory orientation derived from the records; never approval or verification.

    next_actions orders the Skill's harness steps by the first missing record.
    Each check stays in the command it names; this summary enforces nothing.
    """
    summary = {
        'advisory': True,
        'meaning': ('Derived from research records for orientation only; not human approval, '
                    'verification or an execution decision. Mandatory stops are defined in the Skill.'),
        'task_id': state['task_id'],
        'state': state['state'],
        'read_only': result['read_only'],
        'latest_proposal': None,
        'displayed_current': False,
        'current_manual_confirmation': False,
        'confirmation_id': None,
        'confirmation_method': None,
        'current_chat_confirmation': False,
        'current_confirmation': False,
        'unresolved_attempts': len(result['unresolved_attempts']),
        'launch_blockers': result['launch_blockers'],
        'gs_saves': [],
        'pending_gs_attempt': False,
        'attention': [],
        'next_actions': [],
    }
    from . import research_attempts as attempts
    actions = summary['next_actions']

    def add(actor, action, command, reason):
        actions.append({
            'actor': actor,
            'action': action,
            'command': command,
            'reason': reason,
        })

    if result['read_only']:
        add('human', 'use_original_folder', None,
            'this is a relocated copy; records are read only')
        return summary
    identifier = state.get('latest')
    if identifier not in state['proposals']:
        add('ai', 'propose', _command('propose', root, '--plan PLAN.json', '--inputs INPUT.json'),
            'no proposal recorded yet')
        return summary
    record = state['proposals'][identifier]
    entry = record['proposal']
    error = _stage_error(state['task_id'], entry['plan'])
    if error:
        summary['attention'].append(error)
        add('ai', 'propose', None, error)
    if state['task_id'] == 'research_mixed_workflow' and not error:
        from .research_gs import _mixed_errors
        failures = _mixed_errors(root, state, entry)
        if failures:
            summary['attention'].extend(failures)
            add('human', 'review_mixed_gs', None, 'Verify all selected TDDFT GS records before launch.')
    gaps = _gaps(entry['plan'])
    audit = result['proposals'][identifier]['audit_status']
    summary['latest_proposal'] = {
        'id': entry['id'],
        'sha256': entry['sha256'],
        'audit_status': audit,
        'gaps': gaps,
    }
    pin_error = None
    try:
        packet = _packet(root, state, verdict=latest_verdict)
    except _PinMismatch as error:
        packet = None
        pin_error = str(error)
    except (InputError, OSError, ValueError):
        packet = None
    summary['displayed_current'] = packet is not None and _matches_display(state.get('displayed'), packet)
    if summary['displayed_current']:
        confirm_id, method = _confirmation_for_display(state, packet)
        summary.update(confirmation_id=confirm_id, confirmation_method=method,
                       current_manual_confirmation=method == 'terminal',
                       current_chat_confirmation=method not in (None, 'terminal'),
                       current_confirmation=confirm_id is not None)
    # Mandatory stops come first: unresolved attempts and saved GS awaiting review.
    attempts_by_owner = {
        (attempt['proposal_id'], attempt['request_id']): attempt
        for attempt in state['attempts'].values()
    }
    ready_reservations = []
    for row in result['unresolved_attempts']:
        owner_plan = state['proposals'][row['proposal_id']]['proposal']['plan']
        if _requires_gs(state['task_id'], owner_plan):
            summary['pending_gs_attempt'] = True
        binding = ('--proposal', row['proposal_id'], '--sha256', row['proposal_sha256'],
                   '--request', _quote(row['request_id']))
        owner = attempts_by_owner[(row['proposal_id'], row['request_id'])]
        trial = owner.get('scheduler')
        pending_receipt = (trial is not None and not trial.get('start_rechecked')
                           and trial['blockers'] == ['incomplete_start']
                           and not owner['started_observed'] and 'ledger_claim' not in trial)
        if row['state'] == 'unknown' and (owner.get('slurm_evidence_error')
                                          or (trial is not None and not pending_receipt)):
            add('human', 'reconcile_attempt', None,
                'Resolve conflicting or missing scheduler evidence for ' + row['request_id']
                + '. Do not relaunch or release the slot.')
        elif row['request_id'] in state.get('slurm_submissions', {}):
            add('ai', 'check_slurm_job',
                'python -m salmonpy.research_slurm status ' + _quote(root) + ' ' + _quote(row['request_id']),
                'check the existing Slurm submission for ' + row['request_id'] + ' before any new launch')
        elif trial is not None:
            add('ai', 'ingest-scheduler', _command('ingest-scheduler', root,
                '--request=' + _quote(row['request_id'])),
                'Start receipt is being published. Recheck once, then ask the operator if still incomplete.'
                if pending_receipt else 'Import scheduler receipts only. Do not launch directly or use record-attempt.')
            actions[-1]['scheduler_request'] = row['request_id']
        elif row['proposal_id'] != identifier:
            add('human', 'reconcile_attempt', None,
                'unresolved ' + row['state'] + ' attempt ' + row['request_id']
                + ' from proposal ' + row['proposal_id'] + '; resolve it before launching')
        elif row['state'] == 'unknown':
            add('human', 'reconcile_attempt', None,
                'launch state of ' + row['request_id'] + ' is unknown: stop; do not relaunch until the human reconciles it')
        elif row['state'] == 'reserved':
            reservation = attempts_by_owner[(row['proposal_id'], row['request_id'])]
            packet_binding = reservation['binding'] or {}
            if (row['proposal_id'] != identifier or reservation.get('legacy_conflict')
                    or (packet is not None
                        and packet_binding.get('packet_sha256') != packet['packet_sha256'])):
                add('human', 'reconcile_attempt', None,
                    'reservation ' + row['request_id'] + ' does not match the current review packet; '
                    'resolve it before launching')
                continue
            conversation = _conversation_digest()
            human_launch = reservation.get('human_launch') is True
            if not human_launch and (not conversation or reservation.get('conversation_sha256') != conversation):
                add('human', 'reconcile_attempt', None,
                    'reservation ' + row['request_id'] + ': conversation changed or unknown; '
                    'check whether it started before any launch or release')
                if not conversation and not reservation.get('conversation_sha256') and not reservation.get('confirmation_id'):
                    # A scheduler may prepare a counter stub, never a confirmed launch.
                    actions[-1]['unbound_planning_request'] = row['request_id']
                continue
            if (not summary['displayed_current'] or not summary['current_confirmation']
                    or 'runtime_unavailable' in result['launch_blockers']):
                # The reservation is planning-only. Let the checks below name the missing step.
                continue
            if (not summary['confirmation_id']
                    or reservation.get('confirmation_id') != summary['confirmation_id']
                    or reservation.get('confirmation_method') != summary['confirmation_method']):
                add('human', 'reconcile_attempt', None,
                    'reservation ' + row['request_id'] + ' was not made under this confirmation; '
                    'check whether it started before resolving it')
                continue
            try:
                attempts._recheck_scope(root, state, reservation)
            except InputError as exc:
                add('human', 'reconcile_attempt', None, str(exc))
                continue
            ready_reservations.append((row, binding, human_launch))
        else:
            owner = attempts_by_owner[(row['proposal_id'], row['request_id'])]
            actor = 'human' if owner.get('human_launch') else 'ai'
            add(actor, 'record_outcome', _command('record-attempt', root, *binding,
                                                   '--state OUTCOME', '--reference REF'),
                'started ' + row['request_id'] + ': replace OUTCOME with completed, failed or unknown '
                'and REF with the observed evidence')
        if row['state'] == 'unknown':
            actions[-1].update(request_id=row['request_id'], failure=row['failure'])
    if any(item.startswith('legacy_conflict:') for item in result['launch_blockers']):
        add('human', 'reconcile_attempt', None,
            'migrated legacy attempts conflict: the human reconciles them before any reservation')
    if state['task_id'] == 'research_gs_workflow':
        summary['gs_saves'] = _gs_requests(root, record, entry)
        recorded = set()
        for proposal_id, gs_record in state['proposals'].items():
            gs_proposal = gs_record['proposal']
            current = proposal_id == identifier
            # Late completion evidence must not reopen a stopped proposal.
            if current and any(history and history[-1]['decision'] == 'stop'
                               for history in gs_record.get('gs_save_decisions', {}).values()):
                summary['attention'].append('GS proposal stopped: ' + proposal_id + '; propose a new stage')
            saves = (summary['gs_saves'] if current else
                     _gs_requests(root, gs_record, gs_proposal))
            for row in saves:
                recorded.add((proposal_id, row['request_id']))
                if row['excluded']:
                    continue
                if row['state'] == 'gs_adoption_pending' and row['evidence_error'] is not None:
                    from .research_gs import resolution_prefix
                    prefix = resolution_prefix(state, row['completion_id'], 'exclude')
                    message = ('Cannot verify saved GS ' + row['completion_id'] + ' for ' + row['request_id']
                               + ' in ' + proposal_id + ': ' + row['evidence_error'])
                    summary['attention'].append(message)
                    add('human', 'exclude_unavailable_gs',
                        _command('gs-resolve', root, '--proposal', proposal_id, '--sha256', gs_proposal['sha256'],
                                 '--request', _quote(row['request_id']), '--completion', row['completion_id'],
                                 '--decision exclude --reason REASON --reply REPLY') if prefix else None, message)
                    actions[-1]['reply_prefixes'] = {'exclude': prefix}
                elif row['state'] == 'gs_adoption_pending' and not row['current_gs_declaration']:
                    add('human', 'gs-declare',
                        _command('gs-declare', root, '--proposal', proposal_id,
                                 '--sha256', gs_proposal['sha256'], '--request', _quote(row['request_id']),
                                 '--completion', row['completion_id']),
                        'saved GS waits for human review; AI never runs gs-declare')
                    if (_conversation_digest() and not result['unresolved_attempts'] and not row['chat_error']
                            and gs_record['gs_completion_latest'].get(row['request_id']) == row['completion_id']
                            and attempts_by_owner.get((proposal_id, row['request_id']), {}).get('state') == 'completed'):
                        for operation in ('gs-chat-display', 'gs-record-chat'):
                            actions[-1][operation] = _command(
                                operation, root, '--proposal', proposal_id, '--sha256', gs_proposal['sha256'],
                                '--request', _quote(row['request_id']), '--completion', row['completion_id'])
                        actions[-1]['gs-record-chat'] += ' --reply EXACT_REPLY'
                elif row['state'] == 'gs_save_failed':
                    choice = row['save_decision']
                    if choice in ('discard', 'stop'):
                        continue
                    message = ('GS save failed for ' + row['request_id'] + ' in ' + proposal_id
                               + ('; awaiting a new save record' if choice == 'retry-save'
                                  else '; ask the human to retry saving, discard or stop'))
                    summary['attention'].append(message)
                    add('human', 'resolve_gs_save',
                        _command('gs-resolve', root, '--proposal', proposal_id, '--sha256', gs_proposal['sha256'],
                                 '--request', _quote(row['request_id']), '--completion', row['completion_id'],
                                 '--decision DECISION', '--reason REASON', '--reply REPLY'), message)
                    from .research_gs import resolution_prefix
                    choices = ('retry-save', 'discard', 'stop')
                    actions[-1]['reply_prefixes'] = {
                        option: resolution_prefix(state, row['completion_id'], option) for option in choices}
                    if choice == 'retry-save':
                        actions[-1]['retry_id'] = row['retry_id']
                        claim = gs_record.get('gs_retry_writes', {}).get(row['retry_id'])
                        if claim:
                            actions[-1]['retry_state'] = claim['state']
                            actions[-1]['target'] = claim['target']
                            if claim['state'] == 'saving':
                                from .research_gs import interruption_prefix
                                prefix = interruption_prefix(root, state, row['completion_id'],
                                                             row['retry_id'], claim)
                                if prefix:
                                    actions[-1]['interruption_prefix'] = prefix
                                    actions[-1]['interruption_command'] = _command(
                                        'gs-interrupted', root, '--proposal', proposal_id,
                                        '--sha256', gs_proposal['sha256'], '--request', _quote(row['request_id']),
                                        '--completion', row['completion_id'], '--retry-id', row['retry_id'],
                                        '--reason REASON --reply REPLY')
                                actions[-1].update(command=None, reply_prefixes={})
                                actions[-1]['reason'] = (
                                    'Confirm all writers stopped and inspect target before reporting interruption.'
                                    if prefix else 'Writer active or guard unavailable. Wait and check status again.')
                            elif claim['state'] == 'unknown':
                                actions[-1]['reason'] = ('Save outcome unknown. Inspect the target before '
                                                         'requesting a new decision. Never reuse this ID.')
                    actions[-1]['save_error'] = gs_record['gs_completions'][row['completion_id']]['save_error']
                    if not _conversation_digest():
                        actions[-1]['command'] = None
                        actions[-1]['reason'] = 'A stable conversation ID is required to resolve this failure.'
        for key, row in attempts_by_owner.items():
            if row['state'] == 'completed' and key not in recorded:
                # _load_attempts verified the owning proposal's digest. Do not
                # reread all snapshots per case or infer stage from the latest plan.
                owner = state['proposals'][row['proposal_id']]['proposal']
                if _response_only(owner['plan']):
                    continue
                add('ai', 'gs-record', _command('gs-record', root, '--proposal', row['proposal_id'],
                                                '--sha256', row['proposal_sha256'], '--request', _quote(row['request_id']),
                                                '--result GS_DIR', '--material-id MATERIAL',
                                                '--output NEW_DIAGNOSTICS'),
                    'record the finished GS save, then stop for review')
    # Pending GS review or reconciliation takes precedence over any unstarted case.
    if summary['pending_gs_attempt'] and not actions and len(result['unresolved_attempts']) > 1:
        add('human', 'reconcile_attempt', None, 'Resolve pending GS reservations before launching.')
    if _review_blocked(summary) or (summary['pending_gs_attempt'] and actions):
        return summary
    for row, binding, human_launch in ready_reservations:
        request_id = row['request_id']
        preflight = (_command('check-mixed-launch', root, *binding)
                     if state['task_id'] == 'research_mixed_workflow' else None)
        command = _human_command(entry['plan'], row)
        if preflight and not command:
            add('human', 'review_mixed_command', None,
                'No reviewed argv for direct mixed launch. Do not start manually. '
                'Use the bound scheduler procedure or reconcile before proposing again.')
            continue
        if preflight:
            command = _command('launch-mixed', root, *binding, '--', command)
        if human_launch:
            add('human', 'launch_and_record', command,
                'Claude Code reservation ' + request_id + ': only the human may launch. '
                'First check for a previous start. Never repeat a launch or start if uncertain. '
                + ('' if command else 'Use the exact reviewed procedure; no argv available. ')
                + 'After observing the start, record it with record_started_command.')
            if preflight:
                actions[-1]['preflight_command'] = preflight
                actions[-1]['reason'] = 'Human launch only. launch-mixed records command start. Check status before recording outcome.'
                continue
            actions[-1]['record_started_command'] = _command(
                'record-attempt', root, *binding, '--state started', '--reference REF')
            continue
        add('ai', 'launch_or_release', _command('record-attempt', root, *binding,
                                                '--state started|not_started', '--reference REF'),
            'reserved ' + request_id + ': launch exactly the confirmed stage, then record what was observed')
        if preflight:
            actions[-1]['preflight_command'] = preflight
            actions[-1]['reason'] = ('Require successful preflight immediately before launch. '
                                     'launch-mixed records command start. Verify output before recording outcome.')
            actions[-1]['command'] = None
            if command:
                actions[-1]['launch_command'] = command
    if actions:
        return summary
    if gaps or pin_error:
        add('ai', 'propose', _command('propose', root, '--plan PLAN.json', '--inputs INPUT.json'),
            pin_error or 'fill or justify the comparison/plan gaps')
        if pin_error:
            actions[-1]['failure'] = _failure_info('preflight')
        return summary
    if audit != 'current' or packet is None:
        add('ai', 'inspect', _command('inspect', root), 'static audit is ' + audit)
        if audit in ('failed', 'stale'):
            actions[-1]['failure'] = _failure_info('preflight')
        return summary
    if not summary['displayed_current']:
        add('ai', 'display', _command('display', root), 'show the current review packet to the human')
        return summary
    if 'runtime_unavailable' in result['launch_blockers']:
        add('human', 'provide_runtime', None,
            'no executable is prepared yet: the human prepares or chooses it, then the AI proposes '
            'again with runtime.executable pinned; a changed proposal needs its own confirmation')
        return summary
    if not summary['current_confirmation']:
        binding = _chat_binding(state, state['displayed'])
        if binding and any(item.get('presentation_id') == binding['presentation_id']
                           for item in state.get('chat_confirmations', [])):
            add('human', 'accept', _command('accept', root),
                'The reply for this display was already used and is no longer valid. '
                'The human can confirm in their own terminal or request a fresh display.')
            return summary
        if binding and (not binding['require_host_receipt'] or _chat_available()):
            from .research_attempts import _attempt_summary
            if _json_digest(_attempt_summary(state, entry)) != binding['attempt_summary_sha256']:
                add('ai', 'display', _command('display', root), 'attempts changed; show updated budget')
                return summary
            add('human', 'confirm_in_chat', None, 'reply in this conversation after reviewing the proposal')
            actions[-1]['reply'] = binding['reply']
            actions[-1]['receipt_binding'] = binding
            actions[-1]['require_host_receipt'] = binding['require_host_receipt']
            if binding['require_host_receipt'] and not _host_receipt(binding):
                actions[-1]['terminal_fallback'] = _command('accept', root)
                actions[-1]['reason'] = ('No matching receipt yet. If the publisher is unavailable, '
                                         'the human can use terminal_fallback in their own terminal.')
        elif not binding and _conversation_digest():
            add('ai', 'display', _command('display', root), 'display again in the current conversation')
        else:
            add('human', 'accept', _command('accept', root),
                'no trusted chat inbox or stable conversation identifier; the human can confirm in their own terminal')
        return summary
    # Only one active reservation per case. A release cannot erase an earlier failure.
    history = result['attempt_history']
    try:
        scope = _execution_scope(entry['plan'])
    except InputError as exc:
        add('ai', 'propose', None, str(exc))
        return summary
    attempted = {row['case_id'] for row in history if row['state'] != 'not_started'}
    latest = {}
    for row in history:
        key = row['case_key']
        if row['state'] in ('completed', 'failed') and (
                key not in latest or row['reservation_order'] > latest[key]['reservation_order']):
            latest[key] = row
    failed = [row for row in latest.values() if row['state'] == 'failed']
    if scope:
        budget = result['attempt_budget']
        by_key = {}
        for row in state['attempts'].values():
            by_key.setdefault(row['case_key'], []).append(row)
        for case, rules in scope.items():
            prior = by_key.get(attempts._case_key(state, entry, case), ())
            for kind in rules:
                if not budget[kind]['remaining']:
                    continue
                try:
                    attempts._scope_check(root, state, entry, case, kind, prior)
                except attempts._EvidenceRequired as exc:
                    add('ai', 'check_planned_action', None, str(exc))
                    actions[-1].update(case=case, kind=kind)
                    continue
                except InputError:
                    continue
                add('ai', 'plan-attempt', _command('plan-attempt', root, '--confirmed', '--proposal',
                    entry['id'], '--sha256', entry['sha256'], '--request REQUEST', '--case',
                    _quote(case), '--kind', kind), 'Reserve the reviewed action before launch.')
                actions[-1].update(case=case, kind=kind)
        if not actions:
            if failed or set(scope) - attempted:
                add('human', 'review_restart', None, 'No eligible action in the confirmed scope.')
            else:
                add('ai', 'report', None, 'Connect saved evidence with report.')
        return summary
    if failed:
        add('human', 'review_restart', None,
            'Check failure evidence and a verified checkpoint (resume) or fresh start inputs '
            '(retry, including adopted GS where required). Recheck confirmation and budget '
            'before a new reservation with a new request ID.')
        actions[-1].update(cases=sorted({r['case_id'] for r in failed}), failure=_failure_info('job_failed'),
                           failures=[{k: r[k] for k in ('case_id', 'proposal_id', 'request_id', 'reported_cause')
                                      if k in r} for r in failed],
                           native_resume_review='salmonpy.research.review_checkpoint_resume')
    waiting = [case for case in entry['plan'].get('cases', []) if case not in attempted]
    if waiting:
        add('ai', 'plan-attempt', _command('plan-attempt', root, '--confirmed', '--proposal', entry['id'],
                                           '--sha256', entry['sha256'], '--request REQUEST',
                                           '--case', _quote(waiting[0]), '--kind initial'),
            'reserve before launching exactly the confirmed stage; cases without attempts: '
            + ', '.join(waiting))
    if not actions:
        add('ai', 'report', None, 'connect saved evidence with report, or propose the next stage')
    return summary


def _gs_record(args):
    """Dispatch gs-record to the existing research_gs recorders; never launch."""
    from . import research_gs
    binding = {
        'proposal_id': args.proposal,
        'proposal_sha256': args.sha256,
        'request_id': args.request,
    }
    if args.retry_id is not None:
        binding['retry_id'] = args.retry_id
    archive_options = {
        '--manifest-sha256': args.manifest_sha256,
        '--archive-format': args.archive_format,
        '--diagnostics': args.diagnostics,
        '--diagnostics-sha256': args.diagnostics_sha256,
    }
    result_options = {
        '--material-id': args.material_id,
        '--output': args.output,
    }
    if args.result is not None:
        extra = [name for name, value in archive_options.items() if value is not None]
        if args.converged is not None:
            extra.append('--converged')
        if extra:
            raise InputError('--result reads convergence and checksums itself; remove ' + ', '.join(extra))
        if args.material_id is None or args.output is None:
            raise InputError('--result requires --material-id and a new --output directory')
        return research_gs.record_saved_result(
            args.directory, args.result, output_directory=args.output,
            material_id=args.material_id, **binding)
    extra = [name for name, value in result_options.items() if value is not None]
    if args.save_error is not None:
        extra += [name for name, value in archive_options.items() if value is not None]
    if extra:
        raise InputError('options not used by this gs-record form: ' + ', '.join(extra))
    if args.converged is None:
        raise InputError('--converged yes|no is required with --archive or --save-error')
    if args.archive is not None and args.manifest_sha256 is None:
        raise InputError('--archive requires --manifest-sha256')
    if (args.diagnostics is None) != (args.diagnostics_sha256 is None):
        raise InputError('--diagnostics and --diagnostics-sha256 go together')
    return research_gs.record_completion(
        args.directory, converged=args.converged == 'yes',
        archive=args.archive, archive_sha256=args.manifest_sha256,
        save_error=args.save_error, diagnostics_record=args.diagnostics,
        diagnostics_sha256=args.diagnostics_sha256, archive_format=args.archive_format or 'gs2', **binding)


def main(argv=None):
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    create = sub.add_parser('prepare', help='Create offline research files only')
    create.add_argument('directory')
    create.add_argument('--task', required=True, choices=sorted(_TASKS))
    create.add_argument('--purpose', required=True)
    create.add_argument('--lang', choices=('ja', 'en'), default='ja')
    stage = sub.add_parser('propose', help='Copy explicit inputs and record a comparison plan')
    stage.add_argument('directory')
    stage.add_argument('--plan', required=True, type=Path)
    stage.add_argument('--inputs', type=Path, help='Input JSON (statically checked)')
    stage.add_argument('--code', type=Path, help='Python source (syntax checked, never executed)')
    stage.add_argument('--file', action='append', default=[], type=Path, dest='files',
                       help='Further file of any format copied into the snapshot; repeatable; not audited')
    stage.add_argument('--pin', action='append', default=[], type=Path, dest='pins',
                       help='File fixed by path, size and SHA256 without copying (e.g. GS manifest); repeatable')
    ingest = sub.add_parser('ingest-scheduler', help='Import generic scheduler receipts without launching')
    ingest.add_argument('directory')
    ingest.add_argument('--request', required=True)
    launch = sub.add_parser('launch-mixed', help='Recheck and execute only the reviewed mixed argv once')
    launch.add_argument('--proposal', required=True)
    launch.add_argument('--sha256', required=True)
    launch.add_argument('--request', required=True)
    launch.add_argument('directory')
    launch.add_argument('command', nargs='+')
    for name in ('plan-attempt', 'record-attempt', 'attempt-plan', 'check-mixed-launch'):
        help_text = ('Recheck all mixed GS adoptions immediately before launch; never starts a process'
                     if name == 'check-mixed-launch' else 'Planning-only counters; no process launch or verification')
        operation = sub.add_parser(name, help=help_text)
        operation.add_argument('directory')
        operation.add_argument('--proposal', required=True, help='Exact current proposal ID')
        operation.add_argument('--sha256', required=True, help='Exact proposal SHA256, not a binary hash')
        if name != 'attempt-plan':
            operation.add_argument('--request', required=True)
        if name == 'plan-attempt':
            operation.add_argument('--confirmed', action='store_true',
                                   help='Require a current scope declaration and recheck review stops')
            operation.add_argument('--case', required=True)
            operation.add_argument('--kind', choices=('initial', 'resume', 'retry'), required=True)
        elif name == 'record-attempt':
            operation.add_argument('--state', choices=('started', 'unknown', 'not_started', 'completed', 'failed'), required=True)
            operation.add_argument('--failure-class', help='Unverified failure_info class for failed or unknown')
            operation.add_argument('--reference', required=True,
                                   help='Operator-supplied reference (log path, job ID, note); not verified evidence')
    reporting = sub.add_parser('report', help='Read existing evidence and list missing figure associations only')
    reporting.add_argument('directory')
    reporting.add_argument('--proposal', required=True)
    reporting.add_argument('--sha256', required=True)
    reporting.add_argument('--evidence', required=True, type=Path)
    reporting.add_argument('--session-note', type=Path, help='Append the report to an existing session notebook')
    reporting.add_argument('--manifest-sha256', required=True)
    reporting.add_argument('--figures', type=Path, help='JSON mapping from accuracy/0 etc. to artifact names')
    reporting.add_argument('--save-journals', type=Path,
                           help='JSON list of existing simulation save journal references; read only')
    for name in ('gs-fetch', 'gs-interrupted'):
        operation = sub.add_parser(name, help='Check proposal snapshots and GS ledger evidence without reading the archive' if name == 'gs-fetch'
                                   else 'Mark an interrupted GS retry unknown after explicit chat confirmation')
        operation.add_argument('directory')
        for flag in ('--proposal', '--sha256', '--request', '--completion'):
            operation.add_argument(flag, required=True)
        if name == 'gs-interrupted':
            for flag in ('--retry-id', '--reason', '--reply'):
                operation.add_argument(flag, required=True)
    resolution = sub.add_parser('gs-resolve', help='Record a GS save failure decision without adoption')
    resolution.add_argument('directory')
    for flag in ('--proposal', '--sha256', '--request', '--completion', '--reason', '--reply'):
        resolution.add_argument(flag, required=True)
    resolution.add_argument('--decision', required=True, choices=('retry-save', 'discard', 'stop', 'exclude'))
    for name in ('gs-review', 'gs-declare', 'gs-chat-display', 'gs-record-chat'):
        operation = sub.add_parser(name, help='Saved-GS review, chat or terminal declaration; never launch')
        operation.add_argument('directory')
        operation.add_argument('--proposal', required=True)
        operation.add_argument('--sha256', required=True)
        operation.add_argument('--request', required=True)
        operation.add_argument('--completion', required=name in ('gs-chat-display', 'gs-record-chat'))
        if name == 'gs-record-chat':
            operation.add_argument('--reply', required=True)
    recording = sub.add_parser('gs-record', help='Record a finished GS save and stop for human review; never launch')
    recording.add_argument('directory')
    recording.add_argument('--proposal', required=True)
    recording.add_argument('--sha256', required=True)
    recording.add_argument('--request', required=True)
    recording.add_argument('--retry-id')
    source = recording.add_mutually_exclusive_group(required=True)
    source.add_argument('--result', type=Path, help='Saved DFT.run result directory (ground-state.json)')
    source.add_argument('--archive', type=Path, help='Saved GS/2 or external GS archive directory')
    recording.add_argument('--archive-format', choices=('gs2', 'external'), help='Format of --archive (default gs2)')
    source.add_argument('--save-error', help='Describe a GS save that failed')
    recording.add_argument('--material-id', help='Material ID for --result diagnostics')
    recording.add_argument('--output', type=Path, help='New diagnostics directory for --result')
    recording.add_argument('--manifest-sha256', help='Exact saved GS manifest SHA256 for --archive')
    recording.add_argument('--converged', choices=('yes', 'no'),
                           help='Reported SCF convergence for --archive or --save-error')
    recording.add_argument('--diagnostics', type=Path, help='Existing SCF research record for --archive')
    recording.add_argument('--diagnostics-sha256', help='Exact SHA256 of --diagnostics')
    chat = sub.add_parser('record-chat', help='Record an exact proposal reply without launching')
    chat.add_argument('directory')
    chat.add_argument('--reply', required=True)
    for name in ('inspect', 'display', 'status', 'accept', 'execute'):
        sub.add_parser(name).add_argument('directory')
    args = parser.parse_args(argv)
    try:
        if args.operation == 'execute':
            raise InputError('verified approval and execution adapters are not implemented; no calculation started')
        if args.operation in ('gs-fetch', 'gs-interrupted'):
            from .research_gs import completion_status, resolve_interrupted
            scope = dict(proposal_id=args.proposal, proposal_sha256=args.sha256, request_id=args.request,
                         completion_id=args.completion)
            if args.operation == 'gs-fetch':
                result = completion_status(args.directory, **scope)
            else:
                result = resolve_interrupted(args.directory, **scope, retry_id=args.retry_id,
                                             reason=args.reason, reply=args.reply)
        elif args.operation == 'gs-resolve':
            from .research_gs import exclude_unavailable, resolve_save_failure
            scope = dict(proposal_id=args.proposal, proposal_sha256=args.sha256, request_id=args.request,
                         completion_id=args.completion, reason=args.reason, reply=args.reply)
            if args.decision == 'exclude':
                result = exclude_unavailable(args.directory, **scope)
            else:
                result = resolve_save_failure(args.directory, decision=args.decision, **scope)
        elif args.operation in ('gs-review', 'gs-declare', 'gs-chat-display', 'gs-record-chat'):
            from . import research_gs_review
            binding = dict(proposal_id=args.proposal, proposal_sha256=args.sha256, request_id=args.request)
            if args.completion is not None:
                binding['completion_id'] = args.completion
            if args.operation == 'gs-chat-display':
                result = research_gs_review.display_chat_review(args.directory, **binding)
            elif args.operation == 'gs-record-chat':
                result = research_gs_review.record_chat_declaration(args.directory, reply=args.reply, **binding)
            elif args.operation == 'gs-review':
                result = research_gs_review.prepare_review(args.directory, **binding)
            else:
                result = research_gs_review._manual_declare(args.directory, **binding)
        elif args.operation == 'gs-record':
            result = _gs_record(args)
        elif args.operation == 'ingest-scheduler':
            from .research_scheduler import ingest
            row = ingest(args.directory, request_id=args.request)
            result = dict(request_id=args.request, state=row['state'], blockers=row['scheduler']['blockers'])
        elif args.operation == 'launch-mixed':
            from .research_gs import launch_mixed
            return launch_mixed(args.directory, proposal_id=args.proposal, proposal_sha256=args.sha256,
                                request_id=args.request, argv=args.command)
        elif args.operation in ('plan-attempt', 'record-attempt', 'attempt-plan', 'check-mixed-launch'):
            from . import research_attempts
            binding = {
                'proposal_id': args.proposal,
                'proposal_sha256': args.sha256,
            }
            if args.operation == 'check-mixed-launch':
                from .research_gs import check_mixed_launch
                result = check_mixed_launch(args.directory, request_id=args.request, **binding)
            elif args.operation == 'plan-attempt':
                result = research_attempts.reserve_planned_attempt(
                    args.directory, request_id=args.request, case_id=args.case,
                    kind=args.kind, require_confirmation=args.confirmed, **binding)
            elif args.operation == 'record-attempt':
                result = research_attempts.record_planned_transition(
                    args.directory, request_id=args.request, state=args.state,
                    reference=args.reference, failure_class=args.failure_class, **binding)
            else:
                result = research_attempts.planned_attempts(args.directory, **binding)
        elif args.operation == 'report':
            from . import research_report
            result = research_report.report(
                args.directory, args.evidence, proposal_id=args.proposal,
                proposal_sha256=args.sha256, manifest_sha256=args.manifest_sha256,
                figure_artifacts={} if args.figures is None else _read(args.figures),
                save_journals=None if args.save_journals is None else _read(args.save_journals))
            if args.session_note is not None:
                from .session_notes import append_report
                append_report(args.session_note, result)
        elif args.operation == 'record-chat':
            result = record_chat(args.directory, reply=args.reply)
        elif args.operation == 'accept':
            result = _manual_accept(args.directory)
        elif args.operation == 'prepare':
            result = prepare(args.directory, task_id=args.task, purpose=args.purpose, lang=args.lang)
        elif args.operation == 'propose':
            result = propose(args.directory, _read(args.plan), inputs=args.inputs, code=args.code,
                             files=args.files, pins=args.pins)
        else:
            result = globals()[args.operation](args.directory)
        print(_bytes(result).decode('utf-8'))
        return 1 if result.get('status') == 'failed' else 0
    except (InputError, OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
