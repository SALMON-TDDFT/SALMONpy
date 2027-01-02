"""Planning-only scheduler receipts. Prior Slurm submissions require status checks.

The job claims its reservation in the project ledger before continuing. Receipts and
manual declarations are unverified evidence, never authority to launch.
"""
from datetime import datetime, timezone
import hashlib
import os
import re
from pathlib import Path
import secrets
import socket
import stat
import sys
import tempfile
import uuid

from . import research, research_attempts as attempts
from .errors import InputError
from .research import _json_digest as _hash

DUPLICATE, RECORD_ERROR, MISMATCH, CANCELLED, RESTART = 80, 81, 82, 83, 84
_SCOPE = ('proposal_id', 'proposal_sha256', 'request_id', 'case_id', 'case_key', 'kind')


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sync(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _record_bytes(data):
    payload = research._bytes(data)
    if len(payload) > 65536:
        raise InputError('oversized scheduler record')
    return payload


def _publish(path, data, *, replace=False):
    """Readers see a complete record. A second finish cannot replace the first."""
    _publish_bytes(path, _record_bytes(data), replace=replace)


def _publish_bytes(path, payload, *, replace=False):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.pending-')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(name, path)
        else:
            os.link(name, path)
        _sync(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


def _present(path, *, directory=False):
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not (stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)):
        raise InputError('invalid scheduler path: ' + path.name)
    return True


def _read(path):
    if not _present(path) or path.stat().st_size > 65536:
        raise InputError('missing or oversized record: ' + path.name)
    data = research._read(path)
    if not isinstance(data, dict):
        raise InputError('invalid scheduler record')
    return data


def _project_stop_path(root, ticket):
    return root / ('.scheduler-stop-' + _hash(ticket) + '.json')


def _project_stopped(root, ticket):
    # No contents can authorize clearing a stop. Even a broken link blocks.
    try:
        _project_stop_path(root, ticket).lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True


def _record_stop(root, ticket, reason=None):
    """Attempt both independent writes without replacing previous evidence."""
    record = dict(ticket_sha256=_hash(ticket))
    if reason is not None:
        record['reason'] = reason
    try:
        try:
            _publish(_project_stop_path(root, ticket), record)
        except FileExistsError:
            pass
    finally:
        try:
            _publish(_trial_directory(ticket) / 'handoff-error.json', record)
        except FileExistsError:
            pass


def _trial_directory(ticket):
    path = Path(ticket['directory'])
    if path.resolve(strict=True) != path or not _present(path, directory=True):
        raise InputError('scheduler directory differs')
    return path


def _trial(ticket):
    path = _trial_directory(ticket)
    if _read(path / 'intent.json') != ticket:
        raise InputError('scheduler directory or intent differs')
    return path


def _save(root, project):
    attempts._seal(project)
    attempts._load_attempts(root, project)
    project['generation'] += 1
    research._save(root, project)


def prepare_attempt(directory, shared_directory, *, script, proposal_id, proposal_sha256, request_id):
    """Bind a pre-existing stub and frozen proposal to a fresh reservation."""
    digest = research._digest(Path(script).read_bytes())
    return _prepare(directory, shared_directory, proposal_id, proposal_sha256, request_id,
                    digest=digest)


def generate_script(directory, shared_directory, *, proposal_id, proposal_sha256,
                    request_id, case_id, kind, dependencies=None, job_array=None, segments=None):
    """Publish a single counter-only Python stub for an existing reservation.

    The reservation identifies the segment. Only the proposal supplies its endpoint.
    No caller command, launcher or scheduler directive is interpolated.
    """
    if not all(map(attempts._text, (proposal_id, proposal_sha256, request_id, case_id, kind))):
        raise InputError('one proposal, request, case and kind required')
    if dependencies is not None or job_array is not None or segments is not None:
        raise InputError('dependencies, job arrays and custom segments are unsupported')
    return _prepare(directory, shared_directory, proposal_id, proposal_sha256, request_id,
                    selection=(case_id, kind))


def _check_segment(row, plan, selection):
    if selection != (row['case_id'], row['kind']):
        raise InputError('reservation case or kind differs')
    for options in (plan, plan.get('resources'), plan.get('scheduler')):
        if not isinstance(options, dict):
            continue
        for key in ('dependencies', 'dependency', 'afterok', 'job_array', 'array', 'segments', 'intervals'):
            if key in options:
                raise InputError('unsupported scheduler option: ' + key)
    if not attempts._text(plan['endpoint']):
        raise InputError('one fixed proposal endpoint required')


def _check_budget(project, row, entry):
    ledger = attempts._ledger_for_plan(entry['plan'])
    keys = {case: attempts._case_key(project, entry, case) for case in ledger['cases']}
    if keys[row['case_id']] != row['case_key']:
        raise InputError('scheduler case identity differs')
    for other in project['attempts'].values():
        if other is not row and other['case_key'] == row['case_key'] and (
                other['state'] in attempts._ACTIVE or other.get('legacy_conflict')):
            raise InputError('unresolved or disputed case')
    kind = row['kind']
    if kind != 'initial':
        # The current reserved request already contributes exactly one slot.
        others = attempts._usage_by_case(project, keys)[0][kind] - 1
        if others >= ledger['limits'][kind]:
            raise InputError(kind + ' budget exhausted')


def _site_policy(plan, request_id):
    """Use only audited plan fields. Never accept raw scheduler directives."""
    options = plan.get('scheduler', {})
    if options == {}:
        return dict(system='generic', verified=False, requeue='unverified',
                    job_name=None, request_id_status='unavailable')
    if not isinstance(options, dict) or options.get('system') != 'slurm':
        raise InputError('unsupported scheduler profile')
    if set(options) - {'system', 'job_name_limit', 'no_requeue'}:
        raise InputError('unsupported Slurm settings')
    # 64 is the generator default, not a claim about a site's actual limit.
    limit = options.get('job_name_limit', 64)
    disable = options.get('no_requeue', True)
    if type(limit) is not int or limit < 0 or type(disable) is not bool:
        raise InputError('invalid Slurm job_name_limit or no_requeue')
    name = None
    if limit == 0:
        status = 'unavailable'
    elif not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', request_id):
        status = 'unsafe'
    else:
        name = request_id[:limit]
        status = 'full' if name == request_id else 'partial'
    return dict(system='slurm', verified=False, job_name_limit=limit,
                requeue='disable_requested' if disable else 'unavailable',
                job_name=name, request_id_status=status)


def _header(site):
    lines = ['#!/usr/bin/env python3']
    if site['system'] == 'slurm':
        if site['requeue'] == 'disable_requested':
            lines.append('#SBATCH --no-requeue')
        if site['job_name']:
            lines.append('#SBATCH --job-name=' + site['job_name'])
    return '\n'.join(lines) + '\n'


def _render(ticket):
    # Embed data as one escaped bytes literal, including newlines in IDs and paths.
    # The final digest lives in the sealed ledger and detached intent to avoid a cycle.
    entry = '    jobs.record_execution(ticket)\n' if ticket.get('execution_receipt') else ''
    argument = ''
    if ticket.get('execution_token'):
        entry = '    token = jobs.record_execution(ticket)\n'
        argument = 'execution_token=token, '
    return (_header(ticket['site']) + """# SALMONpy synthetic counter only. No scientific execution.
import json
import os
from pathlib import Path
from salmonpy import research_scheduler as jobs

ticket = json.loads(""" + repr(research._bytes(ticket)) + """)
trial = Path(ticket['directory'])
ticket['script_sha256'] = json.loads((trial / 'intent.json').read_bytes())['script_sha256']
status = jobs.begin(ticket, __file__)
if status:
    raise SystemExit(status)
with (trial / 'counter').open('xb') as stream:
""" + entry + """    stream.write(b'once\\n')
    stream.flush()
    os.fsync(stream.fileno())
jobs.finish(ticket, """ + argument + """exit_code=0, saved=True, artifacts=['counter'])
""").encode('utf-8')


def _prepare(directory, shared_directory, proposal_id, proposal_sha256, request_id,
             *, digest=None, selection=None):
    shared = Path(shared_directory).resolve(strict=True)
    with research._locked(directory) as (root, project):
        row = project['attempts'].get(request_id)
        if (not row or row['request_id'] != request_id or row['proposal_id'] != proposal_id
                or project['latest'] != proposal_id or row['proposal_sha256'] != proposal_sha256
                or row['state'] != 'reserved' or row.get('legacy_conflict')):
            raise InputError('current reserved request required')
        if request_id in project.get('slurm_submissions', {}):
            raise InputError('Slurm submissions require Slurm status reconciliation')
        packet = research._packet(root, project)
        if selection is not None:
            if not row['binding'] or row['binding']['packet_sha256'] != packet['packet_sha256']:
                raise InputError('reservation and current packet differ')
            _check_segment(row, packet['plan'], selection)
        entry = project['proposals'][proposal_id]['proposal']
        _check_budget(project, row, entry)
        if research._review_blocked(research.status(root)['summary'], planning_request=request_id):
            raise InputError('resolve outstanding review before preparing a scheduler trial')
        scope = {key: row[key] for key in _SCOPE}
        scope['project_id'] = project['project_id']
        path = shared / ('trial-' + _hash(scope))
        ticket = dict(scope, directory=str(path), snapshots=entry['snapshots'], task_id=project['task_id'],
                      snapshot_directory=str(root / 'proposals' / proposal_id),
                      execution_authorized=False, mkdir_exclusivity='unverified',
                      schema='salmonpy.scheduler-trial/1')
        # Preserve the exact intent of already staged legacy trials.
        if 'scheduler' not in row or row['scheduler']['ticket'].get('launch_claim'):
            ticket['launch_claim'] = True
        if 'scheduler' not in row or row['scheduler']['ticket'].get('execution_receipt'):
            ticket['execution_receipt'] = True
        if 'scheduler' not in row or row['scheduler']['ticket'].get('execution_token'):
            ticket['execution_token'] = True
        if selection is not None:
            script_path = path / 'counter_job.py'
            ticket.update(script_path=str(script_path), endpoint=entry['plan']['endpoint'],
                          site=_site_policy(entry['plan'], request_id),
                          mode='synthetic_counter', packet_sha256=packet['packet_sha256'])
            payload = _render(ticket)
            digest = research._digest(payload)
        ticket['script_sha256'] = digest
        if 'scheduler' in row:
            if row['scheduler']['ticket'] != ticket:
                raise InputError('request already bound to another script or directory')
            _trial(ticket)
        else:
            try:
                path.mkdir(mode=0o700)
            except FileExistsError:
                # A failed project write can leave a durable intent, never a
                # published script. Do not adopt any other directory contents.
                _trial(ticket)
                if {member.name for member in path.iterdir()} != {'intent.json'}:
                    raise InputError('unexpected files in uncommitted trial')
            else:
                _sync(shared)
                _publish(path / 'intent.json', ticket)
            row['scheduler'] = dict(ticket=ticket, declarations=[], blockers=[], evidence_verified=False)
            _save(root, project)
        if selection is not None:
            if _present(path / 'started', directory=True) or _present(path / 'cancelled.json'):
                raise InputError('trial already started or cancelled')
            if _present(script_path):
                if script_path.read_bytes() != payload:
                    raise InputError('generated script differs')
            else:
                # Publish only after committing the exact digest. A failed publication
                # can be retried under the same reservation without spending a slot.
                _publish_bytes(script_path, payload)
        return ticket


def _job_id():
    ids = {os.environ[name] for name in ('SLURM_JOB_ID', 'PBS_JOBID') if os.environ.get(name)}
    if len(ids) > 1:
        raise InputError('ambiguous scheduler job ID')
    return next(iter(ids), None)


def _check_claim(ticket, start):
    # Pre-claim receipts remain readable. New trials must never lose their claim.
    claim = Path(ticket['directory']) / 'launch-claim.json'
    if ticket.get('launch_claim') or _present(claim):
        if _read(claim) != dict(start, inputs='checking'):
            raise InputError('scheduler launch claim differs')


def _check_batch_start(project, request_id, *, ticket=None, slurm=None, publishing=None):
    """Accept an early started observation only for the same in-flight job."""
    row = project['attempts'][request_id]
    attempts._check_scheduler_disputes(project, row)
    job = _job_id()
    # A reader can see mkdir before the first atomic start.json publication.
    # Only the publisher can proceed, after matching its exact receipt below.
    pending = (ticket is not None and slurm is None and publishing is not None
               and row['state'] == 'unknown' and not row['started_observed']
               and row['scheduler']['blockers'] == ['incomplete_start']
               and 'ledger_claim' not in row['scheduler']
               and row['scheduler'].get('publishing_claim') == _hash(publishing)
               and row['scheduler'].get('start', publishing) == publishing)
    if row.get('legacy_conflict') or (row['state'] not in ('reserved', 'started') and not pending):
        raise InputError('inactive or disputed scheduler reservation')
    if slurm is not None:
        expected = slurm.get('job_id')
        if (ticket is not None or 'scheduler' in row or not expected
                or not os.environ.get('SLURM_JOB_ID') or slurm['request_id'] != request_id
                or slurm.get('status') != 'RUNNING'
                or (slurm.get('launch_claim') and not _present(Path(slurm['directory']) / '.launch-claim', directory=True))
                or not _present(Path(slurm['directory']) / '.started', directory=True)
                or os.environ.get('SLURM_RESTART_COUNT', '0') != '0'):
            raise InputError('Slurm job or launch marker differs')
    else:
        data = _bound(project, request_id)['scheduler']
        if ('ledger_claim' in data or data['ticket'] != ticket
                or (data['blockers'] and not pending) or 'finish' in data):
            raise InputError('scheduler ticket differs or is disputed')
        expected = data.get('job_id')
        marker = _trial(ticket) / 'started'
        if not _present(marker, directory=True):
            raise InputError('missing scheduler start marker')
        receipt = _read(marker / 'start.json')
        _check_claim(ticket, receipt)
        if (data.get('publishing_claim') != _hash(receipt)
                or (publishing is not None and receipt != publishing)
                or receipt['inputs'] != 'checking' or receipt['ticket_sha256'] != _hash(ticket)
                or receipt['request_id'] != request_id or receipt['job_id'] != job
                or receipt['script_sha256'] != ticket['script_sha256']
                or _present(marker / 'finish.json')
                or (row['state'] == 'started' and data.get('start') != receipt)):
            raise InputError('scheduler start receipt differs')
    # Unregistered counter trials may run without a scheduler job ID.
    if expected is not None and (not job or job != expected):
        raise InputError('scheduler job ID differs')


def _handoff_conflict(root, project, request, path):
    """Under the project lock, reject live or previously imported stop evidence."""
    data = _bound(project, request)['scheduler']
    if _project_stopped(root, data['ticket']):
        _import_locked(root, project, request)
        return RECORD_ERROR
    blockers = data['blockers']
    for reason, name, code in (
            ('handoff_record_error', 'handoff-error.json', RECORD_ERROR),
            ('cancellation_conflicts_with_start', 'cancelled.json', CANCELLED),
            ('duplicate_submission', 'duplicates', DUPLICATE)):
        try:
            if reason in blockers or _present(path / name, directory=name == 'duplicates'):
                break
        except (OSError, ValueError):
            reason, code = 'invalid_scheduler_record', RECORD_ERROR
            break
    else:
        return None
    _import_locked(root, project, request, observed_blocker=reason)
    return code


def _inputs_match(ticket, script, snapshots):
    def matches(path, digest):
        return _present(path) and research._digest(path.read_bytes()) == digest

    return (matches(Path(script), ticket['script_sha256'])
            and all(matches(snapshots / name, digest) for name, digest in ticket['snapshots'].items()))


def _handoff_failure(root, ticket, path, exc):
    """Outside the launch lock, preserve both the failure and concurrent evidence."""
    print('scheduler handoff failed:', exc, file=sys.stderr)
    try:
        _record_stop(root, ticket)
    finally:
        # Reload even after an uncertain commit. Never save the failed writer's copy.
        with research._locked(root) as (_, project):
            _import_locked(root, project, ticket['request_id'], observed_blocker='handoff_record_error')
    return RECORD_ERROR


def _verify_handoff(root, ticket, start):
    """Read back the committed ledger and both independent files before handoff."""
    path = _trial(ticket)
    marker = path / 'started'
    row = _bound(research._load(root), ticket['request_id'])
    data = row['scheduler']
    checking = dict(start, inputs='checking')
    if (row['state'] != 'started' or data['ticket'] != ticket or data['blockers']
            or data.get('publishing_claim') != _hash(checking)
            or data.get('ledger_claim') != _hash(checking) or data.get('start') != checking
            or data.get('job_id') != start['job_id']
            or not _present(marker, directory=True) or _present(marker / 'finish.json')):
        raise InputError('scheduler handoff evidence differs')
    _check_claim(ticket, start)
    if _read(marker / 'start.json') != start:
        raise InputError('final start receipt differs')


def begin(ticket, script):
    """Preflight for a single process before the counter stub. Never launches it."""
    # An unset variable is normal on the first run. Fail closed on malformed counts.
    restarts = os.environ.get('SLURM_RESTART_COUNT')
    if restarts is not None and not re.fullmatch('0+', restarts):
        print('scheduler preflight rejected SLURM_RESTART_COUNT', file=sys.stderr)
        return RESTART
    try:
        path = _trial(ticket)
        if _present(path / 'cancelled.json'):
            return CANCELLED
        if _present(path / 'handoff-error.json') and not _present(path / 'started', directory=True):
            return RECORD_ERROR
        if ticket.get('mode') == 'synthetic_counter' and not ticket.get('execution_token'):
            raise InputError('legacy counter script lacks execution token support')
        job = _job_id()
        marker = path / 'started'
        claim = path / 'launch-claim.json'
        snapshots = Path(ticket['snapshot_directory'])
        root = snapshots.parent.parent
        start = dict(request_id=ticket['request_id'], ticket_sha256=_hash(ticket),
                     job_id=job, host=socket.gethostname(), time=_now(), nonce=uuid.uuid4().hex,
                     script_sha256=ticket['script_sha256'], inputs='checking')
        request = ticket['request_id']
        with research._locked(root) as (_, project):
            row = _bound(project, request)
            data = row['scheduler']
            if data['ticket'] != ticket:
                raise InputError('scheduler ticket differs')
            if _present(path / 'cancelled.json'):
                return CANCELLED
            if _present(path / 'handoff-error.json') and not _present(marker, directory=True):
                return RECORD_ERROR
            if _present(claim) or _present(marker, directory=True):
                # Serialize the dispute with final permission, even without a poll.
                data['blockers'].append('duplicate_submission')
                try:
                    duplicates = path / 'duplicates'
                    duplicates.mkdir(exist_ok=True)
                    _sync(path)
                    if not _present(duplicates, directory=True):
                        raise InputError('missing duplicate directory')
                    _publish(duplicates / (uuid.uuid4().hex + '.json'), dict(job_id=job, time=_now()))
                finally:
                    _import_locked(root, project, request)
                return DUPLICATE
            if ('publishing_claim' in data or 'ledger_claim' in data or 'start' in data
                    or data['blockers'] or row['state'] != 'reserved'
                    or _present(path / 'duplicates', directory=True)):
                _import_locked(root, project, request)
                return DUPLICATE
            if _project_stopped(root, ticket):
                _import_locked(root, project, request)
                return RECORD_ERROR
            # Reserve before exposing any marker. A failed readback grants no rights.
            data['publishing_claim'] = _hash(start)
            try:
                _save(root, project)
                if _bound(research._load(root), request) != row:
                    raise InputError('scheduler publication reservation differs')
            except (OSError, ValueError, KeyError, TypeError, RuntimeError):
                _record_stop(root, ticket)
                raise
            marker.mkdir()
        _publish(claim, start)
        _sync(path)
        # A cancellation after reservation conflicts even before start.json exists.
        with research._locked(root) as (_, project):
            conflict = _handoff_conflict(root, project, request, path)
            if conflict is not None:
                return conflict
        _publish(marker / 'start.json', start)
        try:
            valid = _inputs_match(ticket, script, snapshots)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            return _handoff_failure(root, ticket, path, exc)
        if valid:
            committing = False
            try:
                with research._locked(root) as (_, project):
                    conflict = _handoff_conflict(root, project, request, path)
                    if conflict is not None:
                        return conflict
                    _refresh_prior(root, project, request)
                    from .research_gs import _check_locked
                    _check_locked(root, project, ticket['proposal_id'], ticket['proposal_sha256'],
                                  request, ticket=ticket, publishing=start, batch=True)
                    row = _bound(project, request)
                    data = row['scheduler']
                    data['ledger_claim'] = _hash(start)
                    data['authorization'] = None
                    data['execution'] = None
                    data['start'] = dict(start)
                    data['job_id'] = job
                    if 'incomplete_start' in data['blockers']:
                        data['blockers'].remove('incomplete_start')
                    _transition(row, 'started', _hash(start))
                    committing = True
                    _save(root, project)
                    start['inputs'] = 'matched'
                    _publish(marker / 'start.json', start, replace=True)
                    # Check both sides of link creation. A provisional link alone
                    # cannot authorize launch or finish, even after a crash.
                    for linked in (False, True):
                        if linked:
                            os.link(marker / 'start.json', marker / 'verified.json')
                            _sync(marker)
                        valid = _inputs_match(ticket, script, snapshots)
                        _verify_handoff(root, ticket, start)
                        if linked and not _linked_receipt(marker, start):
                            raise InputError('provisional scheduler receipt differs')
                        conflict = _handoff_conflict(root, project, request, path)
                        if conflict is not None:
                            return conflict
                        if not valid:
                            _import_locked(root, project, request, observed_blocker='launch_inputs_changed')
                            return MISMATCH
                    attempts._recheck_scope(root, project, row)
                    data['authorization'] = _hash(start)
                    _save(root, project)
                    if _bound(research._load(root), request) != row:
                        raise InputError('scheduler authorization readback differs')
                    # A persisted authorization alone is ambiguous after a lost acknowledgement.
                    os.link(marker / 'verified.json', marker / 'authorized.json')
                    _sync(marker)
                    return 0
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                if committing or isinstance(exc, OSError):
                    # Never label an uncertain commit as an input mismatch.
                    return _handoff_failure(root, ticket, path, exc)
                print('scheduler launch rejected:', exc, file=sys.stderr)
        with research._locked(root) as (_, project):
            conflict = _handoff_conflict(root, project, request, path)
            if conflict is not None:
                return conflict
            start['inputs'] = 'mismatch'
            _publish(marker / 'start.json', start, replace=True)
            _check_claim(ticket, start)
            return _handoff_conflict(root, project, request, path) or MISMATCH
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print('scheduler preflight failed:', exc, file=sys.stderr)
        return RECORD_ERROR


def _linked_receipt(marker, start):
    receipt, link = marker / 'start.json', marker / 'verified.json'
    return (_present(receipt) and _present(link) and receipt.samefile(link)
            and _read(link) == start)


def _requires_entry(data):
    return data['ticket'].get('execution_receipt') or 'execution_token' in data['ticket'] or 'execution' in data


def _verified(ticket, marker, start, data):
    # Older attempts have no authorization field. An explicit null is pending.
    if 'authorization' in data:
        if data['authorization'] != _hash(start) or not _linked_receipt(marker, start):
            return False
        if _requires_entry(data):
            ack = marker / 'authorized.json'
            return _present(ack) and ack.samefile(marker / 'start.json')
        return True
    return not _requires_entry(data) and (not ticket.get('launch_claim') or _linked_receipt(marker, start))


def _active_launch(root, project, ticket):
    """Reconcile live evidence under the same lock as the next publication."""
    marker = _trial(ticket) / 'started'
    request = ticket['request_id']
    row = _bound(project, request)
    data = row['scheduler']
    if data['ticket'] != ticket:
        raise InputError('scheduler ticket differs')
    _import_locked(root, project, request)
    start = data.get('start')
    if (row['state'] != 'started' or data['blockers'] or not start or 'finish' in data
            or start['inputs'] != 'matched' or start['job_id'] != _job_id()
            or not _verified(ticket, marker, start, data)):
        raise InputError('inactive or disputed scheduler launch')
    return marker, data, start


def record_execution(ticket):
    """Return the in-memory token for finish only after successful entry confirmation."""
    root = Path(ticket['snapshot_directory']).parent.parent
    with research._locked(root) as (_, project):
        marker, data, start = _active_launch(root, project, ticket)
        if not _requires_entry(data) or data.get('execution') is not None:
            raise InputError('unexpected or repeated execution entry')
        if ticket.get('mode') == 'synthetic_counter' and not _present(marker.parent / 'counter'):
            raise InputError('counter has not started')
        # A failed sync can leave both the ledger and the receipt visible.
        # Neither contains the value returned to a successfully started workload.
        token = secrets.token_hex(32)
        data['execution'] = dict(start_sha256=_hash(start), time=_now(), job_id=start['job_id'],
                                 token_sha256=_hash(token))
        _save(root, project)
        stored = _bound(research._load(root), ticket['request_id'])['scheduler']
        if stored != data:
            raise InputError('scheduler execution readback differs')
        # A committed entry may have lost its acknowledgement. Only the writer
        # that read it back can publish this independent confirmation.
        try:
            _publish(marker / 'execution.json', data['execution'])
        except (OSError, ValueError):
            _import_locked(root, project, ticket['request_id'], observed_blocker='unconfirmed_execution')
            raise
    return token


def _entry_matches(entry, start):
    return (isinstance(entry, dict) and entry.get('start_sha256') == _hash(start)
            and entry.get('job_id') == start['job_id'] and attempts._text(entry.get('time')))


def _executed(data, start, marker):
    entry = data.get('execution')
    return (_entry_matches(entry, start)
            and _present(marker / 'execution.json') and _read(marker / 'execution.json') == entry)


def _legacy_entry_only(data, start):
    """Identify historical entries before finish arrives. Import only, never launch."""
    ticket, entry = data['ticket'], data.get('execution')
    return (ticket.get('execution_receipt') is True and 'execution_token' not in ticket
            and _entry_matches(entry, start) and set(entry) == {'start_sha256', 'job_id', 'time'}
            and 'finish_sha256' not in data and 'execution_receipt_seen' not in data)


_TRIAL_METADATA = frozenset({
    'started', 'duplicates', 'intent.json', 'launch-claim.json',
    'cancelled.json', 'handoff-error.json', 'counter_job.py',
})


def _metadata_identities(root):
    """Include directories so aliases cannot expose receipts below them."""
    identities = set()
    for name in _TRIAL_METADATA:
        try:
            info = (root / name).lstat()
        except FileNotFoundError:
            continue
        identities.add((info.st_dev, info.st_ino))
    return identities


def _check_artifact_stat(path, before):
    after = path.lstat()
    if (after.st_nlink != 1 or not os.path.samestat(before, after)
            or before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns
            or before.st_ctime_ns != after.st_ctime_ns):
        raise InputError('scheduler artifact changed during verification')


def _artifact_hashes(ticket, names):
    """Hash regular files under the trial root without following links."""
    root = _trial(ticket)
    counter = ticket.get('mode') == 'synthetic_counter'
    if counter and names != ['counter']:
        raise InputError('unexpected counter artifacts')
    protected = _metadata_identities(root)
    hashes = {}
    seen = {}
    for name in names:
        relative = Path(name)
        if (not relative.parts or relative.is_absolute() or '..' in relative.parts
                or str(relative) != name or name in hashes
                or relative.parts[0].casefold() in _TRIAL_METADATA
                or any(part.casefold().startswith('.pending-') for part in relative.parts)):
            raise InputError('invalid scheduler artifact path')
        if len(relative.parts) > 1:
            parent = (root / relative.parts[0]).lstat()
            if (parent.st_dev, parent.st_ino) in protected:
                raise InputError('scheduler metadata directory is not an artifact')
        path = root / relative
        if path.resolve(strict=True) != path or not _present(path):
            raise InputError('invalid scheduler artifact')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            before = os.fstat(stream.fileno())
            identity = (before.st_dev, before.st_ino)
            if before.st_nlink != 1 or identity in protected or identity in seen:
                raise InputError('linked or duplicate scheduler artifact')
            seen[identity] = (path, before)
            if not before.st_size or not stat.S_ISREG(before.st_mode):
                raise InputError('empty or invalid scheduler artifact')
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
            if stream.tell() != before.st_size:
                raise InputError('incomplete scheduler artifact read')
            _check_artifact_stat(path, before)
        hashes[name] = digest.hexdigest()
    # Earlier files may change while later files are hashed. Recheck the
    # complete set without rereading file contents or keeping descriptors open.
    for path, before in seen.values():
        if path.resolve(strict=True) != path:
            raise InputError('scheduler artifact path changed')
        _check_artifact_stat(path, before)
    if counter and hashes['counter'] != research._digest(b'once\n'):
        raise InputError('invalid counter contents')
    return hashes


def finish(ticket, *, exit_code, saved, artifacts, residual_reference=None, execution_token=None):
    """Only accept an outcome for an active, undisputed workload."""
    root = Path(ticket['snapshot_directory']).parent.parent
    with research._locked(root) as (_, project):
        marker, data, start = _active_launch(root, project, ticket)
        if _requires_entry(data) and not _executed(data, start, marker):
            raise InputError('missing execution entry')
        if _requires_entry(data) and (not isinstance(execution_token, str)
                or not re.fullmatch('[0-9a-f]{64}', execution_token)
                or not secrets.compare_digest(data['execution'].get('token_sha256', ''), _hash(execution_token))):
            raise InputError('missing or incorrect execution token')
        job = start['job_id']
        end = dict(request_id=ticket['request_id'], job_id=job, time=_now(), start_sha256=_hash(start),
                   exit_code=exit_code, saved=saved, artifacts=artifacts, residual_reference=residual_reference)
        _validate_finish(end, start)
        if exit_code == 0 and saved and artifacts:
            try:
                end['artifact_sha256'] = _artifact_hashes(ticket, artifacts)
            except (OSError, ValueError) as exc:
                _import_locked(root, project, ticket['request_id'], observed_blocker='invalid_artifacts')
                raise InputError('scheduler artifact verification failed') from exc
        if _project_stopped(root, ticket):
            _import_locked(root, project, ticket['request_id'])
            raise InputError('scheduler handoff failed during finish')
        # Bind the manifest before first import, including the reported outcome.
        payload = _record_bytes(end)
        data['finish_sha256'] = research._digest(payload)
        _save(root, project)
        if _bound(research._load(root), ticket['request_id'])['scheduler'] != data:
            raise InputError('scheduler finish readback differs')
        _publish_bytes(marker / 'finish.json', payload)


def _validate_finish(end, start):
    if (end['request_id'] != start['request_id'] or end['job_id'] != start['job_id']
            or end['start_sha256'] != _hash(start) or start['inputs'] != 'matched'
            or type(end['exit_code']) is not int or type(end['saved']) is not bool
            or not isinstance(end['artifacts'], list) or not all(map(attempts._text, end['artifacts']))
            or (end['residual_reference'] is not None and not attempts._text(end['residual_reference']))
            or not attempts._text(end['time'])):
        raise InputError('invalid finish receipt')


def _bound(project, request_id):
    row = project['attempts'].get(request_id)
    if not row or 'scheduler' not in row:
        raise InputError('scheduler-bound request required')
    ticket = row['scheduler']['ticket']
    if (ticket['project_id'] != project['project_id'] or request_id != row['request_id']
            or any(ticket[k] != row[k] for k in _SCOPE)):
        raise InputError('scheduler binding differs')
    return row


def _pre_token(ticket):
    return ticket.get('execution_receipt') is True and 'execution_token' not in ticket


def _observe_execution_path(data, marker):
    """Remember even a malformed pre-token receipt without following links."""
    if not _pre_token(data['ticket']):
        return False
    try:
        mode = (marker / 'execution.json').lstat().st_mode
    except FileNotFoundError:
        return False
    data['execution_receipt_seen'] = True
    if not stat.S_ISREG(mode):
        raise InputError('invalid scheduler path: execution.json')
    return True


def _observe(data):
    """Return a provisional finish. Only the final evidence check can accept it."""
    ticket = data['ticket']
    path = _trial(ticket)
    marker = path / 'started'
    intermediate = _pre_token(ticket)
    if _present(path / 'handoff-error.json'):
        data['blockers'].append('handoff_record_error')
        if intermediate and _read(path / 'handoff-error.json').get('reason') == 'execution_receipt_save_failed':
            data['execution_receipt_seen'] = True
    if _present(path / 'duplicates', directory=True):
        duplicates = [_read(p) for p in sorted((path / 'duplicates').glob('*.json'))]
        data['duplicates'] = duplicates
        data['blockers'].append('duplicate_submission')
    if not _present(marker, directory=True):
        if ('publishing_claim' in data or 'start' in data or 'incomplete_start' in data['blockers']
                or _present(path / 'launch-claim.json')):
            data['blockers'].append('missing_start')
        return
    _observe_execution_path(data, marker)
    if not _present(marker / 'start.json'):
        if ('publishing_claim' in data and _present(path / 'launch-claim.json')
                and _hash(_read(path / 'launch-claim.json')) != data['publishing_claim']):
            data['blockers'].append('launch_claim_changed')
            return
        lost = ('start' in data or _present(marker / 'finish.json')
                or any(item['action'] == 'ended' for item in data['declarations']))
        data['blockers'].append('missing_start' if lost else 'incomplete_start')
        return
    start = _read(marker / 'start.json')
    _check_claim(ticket, start)
    if (start['ticket_sha256'] != _hash(ticket) or start['request_id'] != ticket['request_id']
            or start['script_sha256'] != ticket['script_sha256']
            or start['inputs'] not in ('checking', 'matched', 'mismatch')
            or not attempts._text(start['host']) or not attempts._text(start['time'])
            or (start['job_id'] is not None and not attempts._text(start['job_id']))):
        raise InputError('invalid start receipt')
    # A checking receipt precedes the ledger commit. In particular the disk
    # may have filled before either the ledger or the error receipt was saved.
    if start['inputs'] == 'checking':
        data['blockers'].append('incomplete_start')
    elif 'incomplete_start' in data['blockers']:
        data['blockers'].remove('incomplete_start')
    if ((start['inputs'] == 'mismatch' and 'ledger_claim' in data)
            or (start['inputs'] != 'matched' and _present(marker / 'verified.json'))):
        data['blockers'].append('handoff_changed')
    if start['inputs'] == 'matched' and not _verified(ticket, marker, start, data):
        data['blockers'].append('unverified_handoff')
    if ticket.get('launch_claim') and start['inputs'] == 'matched' and 'ledger_claim' not in data:
        data['blockers'].append('missing_ledger_claim')
    if any(data[key] != _hash(dict(start, inputs='checking'))
           for key in ('publishing_claim', 'ledger_claim') if key in data):
        data['blockers'].append('launch_claim_changed')
        return
    old = data.get('start')
    if old and start != old and not (old['inputs'] == 'checking' and dict(start, inputs='checking') == old):
        data['blockers'].append('start_changed')
        return
    data['start'] = start
    end = _read(marker / 'finish.json') if _present(marker / 'finish.json') else None
    legacy = _legacy_entry_only(data, start)
    executed = legacy or _executed(data, start, marker)
    if data.get('execution') is not None and not executed:
        data['blockers'].append('unconfirmed_execution')
    if end is not None:
        if _requires_entry(data) and not executed:
            data['blockers'].append('missing_execution')
            return
        if end.get('job_id') != start['job_id']:
            data['conflicting_finish_job_id'] = end.get('job_id')
            data['blockers'].append('job_id_mismatch')
            return
        _validate_finish(end, start)
        # Older generic receipts stored opaque references, not local paths.
        # A manifest always requires its matching sealed finish digest.
        sealed = ('finish_sha256' in data or 'artifact_sha256' in end
                  or (_requires_entry(data) and not legacy))
        if sealed and data.get('finish_sha256') != _hash(end):
            data['blockers'].append('finish_changed')
            return
        if end['exit_code'] == 0 and end['saved'] and end['artifacts'] and (
                sealed or ticket.get('mode') == 'synthetic_counter'):
            try:
                actual = _artifact_hashes(ticket, end['artifacts'])
                if sealed and actual != end.get('artifact_sha256'):
                    raise InputError('scheduler artifact digest differs')
            except (OSError, ValueError):
                data['blockers'].append('invalid_artifacts')
                return
        if 'finish' in data and data['finish'] != end:
            data['blockers'].append('finish_changed')
            return
    elif 'finish' in data or 'finish_sha256' in data:
        data['blockers'].append('missing_finish')

    return end


def _finalize_observation(data, candidate):
    # Run after cancellation checks, including early returns and invalid records.
    # Latch receipt presence before reading its contents so even malformed
    # evidence gets the independent journal if the ledger write fails.
    ticket = data['ticket']
    marker = _trial(ticket) / 'started'
    start = data.get('start')
    legacy = start is not None and _legacy_entry_only(data, start)
    if not _present(marker, directory=True):
        if start is not None or candidate is not None:
            data['blockers'].append('missing_start')
        return
    # Check execution last, including when another receipt cannot be read.
    try:
        if start is not None:
            if not _present(marker / 'start.json') or _read(marker / 'start.json') != start:
                data['blockers'].append('start_changed')
                return
            if start['inputs'] == 'matched' and not _verified(ticket, marker, start, data):
                data['blockers'].append('unverified_handoff')
                return
        if candidate is not None:
            if not _present(marker / 'finish.json') or _read(marker / 'finish.json') != candidate:
                data['blockers'].append('finish_changed')
                return
    finally:
        receipt = _observe_execution_path(data, marker)
    if receipt:
        if start is None or not _executed(data, start, marker):
            data['blockers'].append('unconfirmed_execution')
            return
        if legacy and candidate is not None:
            # A ledger-only finish lacks the now-required sealed digest.
            data['blockers'].append('finish_changed')
            return
    elif not legacy and (candidate is not None or data.get('execution') is not None):
        if _requires_entry(data) and (start is None or not _executed(data, start, marker)):
            data['blockers'].append('unconfirmed_execution')
            return
    if candidate is not None and 'handoff_record_error' not in data['blockers']:
        data['finish'] = candidate


def _transition(row, state, reason):
    if row['state'] == state:
        return
    if state not in attempts._TRANSITIONS[row['state']]:
        raise InputError('inconsistent scheduler transition')
    if state == 'not_started' and row['started_observed']:
        raise InputError('cannot release an observed start')
    row['history'].append(attempts._event(state, reason))
    row['state'] = state
    if state == 'started':
        row['started_observed'] = True


def _reconcile(root, row, declaration, *, requires_gs):
    data = row['scheduler']
    ticket = data['ticket']
    if row['state'] == 'not_started' and declaration:
        raise InputError('reservation already released')
    if declaration and declaration not in data['declarations']:
        data['declarations'].append(declaration)
    had_finish = 'finish' in data
    candidate = None
    try:
        candidate = _observe(data)
        cancelled = _trial(ticket) / 'cancelled.json'
        if row['state'] == 'not_started':
            release = _read(cancelled)
            if release.get('action') != 'never_ran' or release not in data['declarations']:
                data['blockers'].append('cancellation_changed')
            if ('start' in data or 'ledger_claim' in data or _present(cancelled.parent / 'started', directory=True)
                    or _present(cancelled.parent / 'launch-claim.json')):
                data['blockers'].append('activity_after_release')
        elif _present(cancelled) and ('publishing_claim' in data or 'start' in data or 'ledger_claim' in data):
            data['blockers'].append('cancellation_conflicts_with_start')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        data['blockers'].append('invalid_scheduler_record')
        data['diagnostic'] = str(exc) or type(exc).__name__
    if _project_stopped(root, ticket):
        data['blockers'].append('handoff_record_error')
    try:
        _finalize_observation(data, candidate)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        data['blockers'].append('invalid_scheduler_record')
        data.setdefault('diagnostic', str(exc) or type(exc).__name__)
    start, end = data.get('start'), data.get('finish')
    if end and not had_finish and row['state'] == 'failed':
        data['blockers'].append('late_finish')
    ids = {item['job_id'] for item in data['declarations']}
    if start:
        ids.add(start['job_id'])
    if len(ids) > 1:
        data['blockers'].append('job_id_mismatch')
    data['job_id'] = next(iter(ids)) if len(ids) == 1 else None
    # An operator's ended declaration asserts termination without a finish
    # receipt. Recheck it on every import, including older ledger entries.
    ended = any(item['action'] == 'ended' for item in data['declarations'])
    if ended:
        if not start:
            data['blockers'].append('missing_start')
        elif start['inputs'] == 'checking':
            data['blockers'].append('unfinished_handoff')
        if end:
            data['blockers'].append('finish_conflicts_with_ended')
    data['blockers'] = sorted(set(data['blockers']))
    action = declaration['action'] if declaration else None
    if data['blockers']:
        attempts._dispute_scheduler_result(row, ','.join(data['blockers']))
        return
    if row['state'] in ('completed', 'failed'):
        return
    if not start:
        return
    _transition(row, 'started', _hash(start))
    if end:
        complete = end['exit_code'] == 0 and end['saved'] and bool(end['artifacts'])
        if requires_gs and not end['residual_reference']:
            complete = False
        _transition(row, 'completed' if complete else 'failed', _hash(end))
    elif start['inputs'] == 'mismatch':
        _transition(row, 'failed', 'fixed input or script mismatch')
    elif action == 'ended':
        _transition(row, 'failed', declaration['reference'])


def _refresh_prior(root, project, request_id):
    """Recheck settled attempts of this case under the existing launch lock."""
    from . import research_slurm as slurm
    row = project['attempts'][request_id]
    attempts._check_scheduler_disputes(project, row)
    for key, old in project['attempts'].items():
        if (old is row or old['case_key'] != row['case_key']
                or old['state'] not in ('completed', 'failed', 'not_started')):
            continue
        if 'scheduler' in old:
            _import_locked(root, project, key)
        elif key in project.get('slurm_submissions', {}):
            slurm._poll_locked(root, project, key, preflight=True)
        if old['state'] == 'unknown':
            raise InputError('disputed prior scheduler outcome')


def _save_evidence(root, project, row, *, first_receipt=False):
    """Verify the ledger commit or leave a durable stop outside the ledger."""
    ticket = row['scheduler']['ticket']
    try:
        _save(root, project)
        if _bound(research._load(root), row['request_id']) != row:
            raise InputError('scheduler evidence observation not durable')
    except Exception:
        reason = 'execution_receipt_save_failed' if first_receipt else 'scheduler_dispute_save_failed'
        _record_stop(root, ticket, reason)
        raise


def _release(root, project, row, declaration):
    data = row['scheduler']
    ticket = data['ticket']
    if row['state'] != 'reserved' or data.get('job_id') not in (None, declaration['job_id']):
        raise InputError('reservation or scheduler job ID differs')
    start = data.get('start')
    if (data['blockers'] or start or 'publishing_claim' in data
            or 'ledger_claim' in data or row['started_observed']):
        raise InputError('cannot release a started or disputed request')
    path = _trial(ticket)
    cancelled = path / 'cancelled.json'
    if _present(cancelled):
        if _read(cancelled) != declaration:
            raise InputError('cancellation record differs')
    else:
        _publish(cancelled, declaration)
    try:
        if _present(path / 'started', directory=True) or _present(path / 'launch-claim.json'):
            raise InputError('start marker or launch claim exists')
        if _project_stopped(root, ticket):
            raise InputError('scheduler handoff failed during release')
        if _read(_trial(ticket) / 'cancelled.json') != declaration:
            raise InputError('cancellation not durable')
    except (OSError, ValueError):
        # The cancellation marker is already public. Preserve the conflict
        # even if a racing publisher subsequently removes its evidence.
        data['blockers'].append('cancellation_evidence_conflict')
        attempts._dispute_scheduler_result(row, 'cancellation_evidence_conflict')
        _save_evidence(root, project, row)
        raise
    _transition(row, 'not_started', declaration['reference'])
    data['declarations'].append(declaration)
    data['job_id'] = declaration['job_id']


def _import(directory, request_id, declaration=None, expected=None):
    with research._locked(directory) as (root, project):
        return _import_locked(root, project, request_id, declaration, expected)


def _import_locked(root, project, request_id, declaration=None, expected=None, *, observed_blocker=None):
    row = _bound(project, request_id)
    before = _hash(row)
    if expected is not None and expected != before:
        raise InputError('attempt changed during operator declaration')
    plan = project['proposals'][row['proposal_id']]['proposal']['plan']
    # Only an explicit repeat import consumes the one automatic recheck.
    # Do not invalidate an in-flight publisher that still owns the exact claim.
    data = row['scheduler']
    previous_blockers = set(data['blockers'])
    seen = data.get('execution_receipt_seen') is True
    if _project_stopped(root, data['ticket']):
        data['blockers'].append('handoff_record_error')
    # Preserve the first observation even if a second filesystem read differs.
    if observed_blocker and observed_blocker not in data['blockers']:
        data['blockers'].append(observed_blocker)
    rechecking = declaration is None and data['blockers'] == ['incomplete_start']
    # Persist independent receipt evidence even when the requested release fails.
    release = declaration and declaration['action'] == 'never_ran'
    _reconcile(root, row, None if release else declaration,
               requires_gs=research._requires_gs(project['task_id'], plan))
    if rechecking and data['blockers'] == ['incomplete_start']:
        data['start_rechecked'] = True
    first_receipt = not seen and data.get('execution_receipt_seen') is True
    # Only a start still being published can clear without operator review.
    # Treat future blocker types as serious unless explicitly transient.
    new_disputes = set(data['blockers']) - previous_blockers - {'incomplete_start'}
    if first_receipt or new_disputes:
        _save_evidence(root, project, row, first_receipt=first_receipt)
    elif before != _hash(row):
        _save(root, project)
    if release:
        _release(root, project, row, declaration)
        _save(root, project)
    return row


def ingest(directory, *, request_id):
    """Import existing receipts, also for an older proposal. No scheduler query."""
    return _import(directory, request_id)


def manual_record(directory, *, request_id, action):
    """Unverified operator declaration, never an approval. AI must not act for the operator."""
    if action not in ('queued', 'never_ran', 'ended'):
        raise InputError('unknown scheduler declaration')
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise InputError('interactive terminal required for scheduler declarations')
    with research._locked(directory) as (_, project):
        row = _bound(project, request_id)
        expected = _hash(row)
        print(research._bytes(dict(ticket=row['scheduler']['ticket'], state=row['state'],
                                   job_id=row['scheduler'].get('job_id'))).decode())
    job = input('Scheduler job ID: ').strip()
    reference = input('Reference to the scheduler record inspected by the operator: ').strip()
    message = {'queued': 'Job submitted', 'never_ran': 'Cancelled and verified never entered running state',
               'ended': 'Verified job ended without a finish receipt'}[action]
    if not job or not reference or input(f'{message}. Type {action} to record: ') != action:
        raise InputError('incomplete scheduler declaration')
    declaration = dict(action=action, job_id=job, reference=reference,
                       source='manual_operator_declaration', human_identity_verified=False)
    return _import(directory, request_id, declaration, expected)
