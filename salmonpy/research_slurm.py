"""Wait for a terminal declaration and submit one reviewed Slurm case."""
import argparse
from datetime import datetime, timedelta
import errno
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

from . import research, research_attempts
from .errors import InputError


_CLOCK_SKEW = timedelta(minutes=2)
_UNSENT = ('not_submitted_timeout', 'not_submitted_client_error')
_EXEC_ERRORS = {errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.ENOEXEC, errno.E2BIG}
_SLURM_CONNECTION_ENV = {'SLURM_CONF', 'SLURM_CONF_SERVER'}


def _binding(packet, state):
    return {
        'packet_sha256': packet['packet_sha256'],
        'inspected_sha256': state['proposals'][packet['proposal_id']]['audit']['sha256'],
        'attempt_summary_sha256': packet['attempt_summary_sha256'],
    }


def _launch_config(packet, validated_sha256):
    plan = packet['plan']
    config = plan.get('slurm')
    if not isinstance(config, dict) or not {'input', 'time'} <= config.keys() or (
            config.keys() - {'input', 'time', 'partition', 'account', 'mpi', 'kind'}):
        raise InputError('Include slurm.input and slurm.time in the reviewed plan.')
    name = config['input']
    if not isinstance(name, str) or name not in packet.get('files', {}):
        raise InputError('slurm.input must name a native input snapshot supplied with --file.')
    if not isinstance(config['time'], str) or not re.fullmatch(r'[0-9][0-9:-]{0,15}', config['time']):
        raise InputError('Use a numeric Slurm time limit in the plan.')
    for field in ('partition', 'account', 'mpi'):
        if field in config and (not isinstance(config[field], str)
                                or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', config[field])):
            raise InputError(f'Invalid reviewed Slurm {field}.')
    resources = plan['resources']
    if not isinstance(resources, dict) or any(
            type(resources.get(key)) is not int or resources[key] < 1 for key in ('mpi_ranks', 'threads')):
        raise InputError('Set positive mpi_ranks and threads in the reviewed resources.')
    if len(plan['cases']) != 1:
        raise InputError('Slurm submission supports one case per proposal.')
    spec = research_attempts._resume_spec(plan, plan['cases'][0])
    if config.get('kind', 'initial') != ('resume' if spec else 'initial'):
        raise InputError('Slurm resume requires both slurm.kind=resume and checkpoint_resume')
    runtime = plan.get('runtime', {})
    if 'executable' not in runtime:
        raise InputError('The reviewed proposal must pin the validated executable.')
    digest = research._pin_record(runtime['executable'])
    if digest['sha256'] != validated_sha256 or digest not in packet.get('pins', []):
        raise InputError('The executable differs from its recorded validated SHA256 or proposal pin.')
    return config, resources, digest


def _command(root, packet, tracked, config, resources, binary):
    directory = Path(tempfile.mkdtemp(prefix='slurm-' + tracked['request_id'] + '-', dir=root))
    tracked['directory'] = str(directory)
    tracked['launch_claim'] = True
    snapshots = root / 'proposals' / packet['proposal_id'] / 'files'
    checks = []
    for name, digest in packet['files'].items():
        contents = (snapshots / name).read_bytes()
        if research._digest(contents) != digest:
            raise InputError('A job snapshot changed. Propose and inspect it again.')
        (directory / name).write_bytes(contents)
        checks.append(digest + '  ' + name)
    executable = directory / '.salmon-executable'
    shutil.copyfile(binary['path'], executable)
    if research._pin_record(executable)['sha256'] != binary['sha256']:
        raise InputError('The executable changed while staging it. Verify the original executable again.')
    executable.chmod(0o500)
    checks.append(binary['sha256'] + '  ' + executable.name)
    checks.extend(pin['sha256'] + '  ' + pin['path'] for pin in packet['pins'] if pin != binary)
    if any(any(character in line for character in ('\n', '\r', '\\')) for line in checks):
        raise InputError('Slurm checksum paths must not contain line breaks or backslashes.')
    manifest = directory / '.launch-sha256'
    manifest.write_text('\n'.join(checks) + '\n', encoding='utf-8')
    manifest.chmod(0o400)
    from .local_mpi import _BLAS, _count
    blas = _count(resources.get('blas_threads', 1), 'BLAS')
    tasks = [f"--ntasks={resources['mpi_ranks']}", f"--cpus-per-task={resources['threads'] * blas}"]
    mpi = ['--mpi=' + config['mpi']] if 'mpi' in config else []
    plan = packet['plan']
    spec = research_attempts._resume_spec(plan, plan['cases'][0])
    options = research_attempts._resume_options(spec) if spec else {}
    args = [arg for pair in options.items() for arg in pair]
    step = shlex.join(['srun', *tasks, *mpi, str(executable), *args])
    # claim-start also rechecks mixed GS bindings inside the same ledger lock.
    gate = shlex.join([sys.executable, '-m', 'salmonpy.research_slurm',
                       'claim-start', str(root), tracked['request_id']])
    command = ' && '.join((
        '[ "${SLURM_RESTART_COUNT:-0}" = 0 ]',
        'mkdir -- ' + shlex.quote(str(directory / '.launch-claim')),
        'mkdir -- ' + shlex.quote(str(directory / '.started')),
        'sha256sum --check --status --strict .launch-sha256',
        'export OMP_NUM_THREADS=' + str(resources['threads']),
        'export OMP_MAX_ACTIVE_LEVELS=1 OMP_NESTED=FALSE ' + ' '.join(f'{key}={blas}' for key in _BLAS),
        gate,
        'exec ' + step + ' < ' + shlex.quote('./' + config['input']),
    ))
    return ['sbatch', '--parsable', '--no-requeue', '--job-name=' + tracked['job_name'],
            *tasks,
            '--chdir=' + str(directory), '--time=' + config['time'],
            *('--' + key + '=' + config[key] for key in ('partition', 'account') if key in config),
            '--wrap=' + command]


def _save(root, state):
    state['generation'] += 1
    research._save(root, state)


def wait_submit(directory, *, validated_sha256, timeout=3600, interval=2, on_ready=None):
    if not re.fullmatch(r'[0-9a-f]{64}', validated_sha256) or not 0 < timeout or not 0 < interval:
        raise InputError('Provide a recorded SHA256 and positive wait settings.')
    deadline = time.monotonic() + timeout
    expected = None
    initial_confirmation_id = None
    while time.monotonic() < deadline:
        with research._locked(directory) as (root, state):
            try:
                packet = research._display_packet(root, state)
            except (InputError, OSError, ValueError) as error:
                raise InputError('Proposal or audit needs a new display and confirmation: ' + str(error)) from error
            bound = _binding(packet, state)
            confirmation = (state.get('confirmations') or [{}])[-1]
            first_poll = expected is None
            if first_poll:
                expected = bound
                initial_confirmation_id = confirmation.get('id')
            base_request = 'slm-' + packet['proposal_id']
            request_id = base_request
            submissions = state.setdefault('slurm_submissions', {})
            retry = 0
            while request_id in submissions:
                prior = submissions[request_id]
                if prior['status'] not in _UNSENT:
                    return dict(prior)
                retry += 1
                request_id = f'{base_request}-{retry}'
            displayed = state.get('displayed')
            reviewed = {k: v for k, v in packet.items()
                        if k not in research._SUMMARY_FIELDS and k != 'attempt_summary_sha256'}
            if expected != bound or not research._matches_display(displayed, reviewed):
                raise InputError('Proposal, audit or attempts changed. Display it and request a new confirmation.')
            config, resources, binary = _launch_config(packet, validated_sha256)
            if packet['launch_blockers'] or any(
                    state['attempts'][key]['state'] in ('reserved', 'started', 'unknown')
                    for key in submissions):
                raise InputError('Resolve the existing Slurm submission or other launch blockers first.')
            summary = research.status(root)['summary']
            if research._reservation_blocked(summary):
                raise InputError('Resolve outstanding GS review or attempt reconciliation before submitting.')
            if time.monotonic() >= deadline:
                break
            if first_poll and on_ready is not None:
                on_ready(root, packet['lang'])
            if ((confirmation.get('id') != initial_confirmation_id or 'execution_scope' in packet['plan'])
                    and research._manual_matches(state, reviewed)
                    and all(confirmation.get(key) == value for key, value in expected.items())):
                tracked = dict(request_id=request_id, job_name=request_id, job_id=None,
                               status='submission_unknown', **bound)
                _, planned, _ = research_attempts._project_plan(
                    root, state, packet['proposal_id'], packet['proposal_sha256'])
                case = packet['plan']['cases'][0]
                kind = config.get('kind', 'initial')
                if not research_attempts._reserve_project(
                        state, planned, packet, request_id, case, kind,
                        root=root, confirmation=dict(id=confirmation['id'], method='terminal')):
                    raise InputError('An existing reservation requires reconciliation.')
                cmd = _command(root, packet, tracked, config, resources, binary)
                if time.monotonic() >= deadline:
                    break
                env = {key: value for key, value in os.environ.items()
                       if key in _SLURM_CONNECTION_ENV or not key.startswith(('SBATCH_', 'SLURM_', 'SRUN_'))}
                tracked['submitted_at'] = datetime.now().isoformat(timespec='seconds')
                submissions[request_id] = tracked
                _save(root, state)  # Durable before contacting Slurm. Never repeat an ambiguous submission.
                if time.monotonic() >= deadline:
                    research_attempts._record_project_transition(
                        state, planned, request_id, 'not_started', 'Wait expired before invoking sbatch.')
                    tracked['status'] = 'not_submitted_timeout'
                    _save(root, state)
                    break
                try:
                    result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                                            timeout=30, env=env)
                except OSError as error:
                    if error.errno in _EXEC_ERRORS:
                        diagnostic = f'sbatch could not start: {error.strerror}'
                        research_attempts._record_project_transition(
                            state, planned, request_id, 'not_started', diagnostic)
                        tracked.update(status='not_submitted_client_error', diagnostic=diagnostic)
                        _save(root, state)
                except (subprocess.SubprocessError, UnicodeError):
                    pass
                else:
                    job = re.fullmatch(r'([0-9]+)(?:;([A-Za-z0-9_.-]+))?', result.stdout.strip())
                    if result.returncode == 0 and job:
                        tracked.update(job_id=job[1], cluster=job[2], status='submitted',
                                       cluster_scope='named' if job[2] else 'local',
                                       acknowledged_at=datetime.now().isoformat(timespec='seconds'))
                        _save(root, state)
                return dict(tracked)
        time.sleep(min(interval, max(0, deadline - time.monotonic())))
    raise InputError('Wait expired before submission; no submission was attempted.')


def job_status(directory, request_id):
    with research._locked(directory) as (root, state):
        return _poll_locked(root, state, request_id)


def _poll_locked(root, state, request_id, *, preflight=False):
    tracked = state.get('slurm_submissions', {}).get(request_id)
    if tracked is None:
        raise InputError('Unknown Slurm request ID.')
    if tracked['status'] in _UNSENT:
        return dict(tracked)
    result = _query_job(tracked)
    unavailable = result.pop("_unavailable", False)
    # Keep positive evidence in the sealed ledger, even on a step-only poll.
    row = state['attempts'][request_id]
    evidence = result.pop('_execution', [])
    # A marker may disappear before accounting confirms a cancellation.
    # Keep its identity even across queue-only reports and query outages.
    if row['state'] == 'reserved':
        for name in ('.launch-claim', '.started'):
            try:
                (Path(tracked['directory']) / name).lstat()
            except FileNotFoundError:
                continue
            except OSError:
                result.setdefault('evidence_error', 'cannot inspect Slurm marker ' + name)
            else:
                evidence.append('local_marker:' + name)
    reports_changed, candidate = _remember_reports(row, tracked, result, evidence)
    steps_changed = _bind_steps(row, result, evidence)
    prior = row.get('slurm_execution', [])
    changed = bool(set(evidence).difference(prior))
    if changed or steps_changed or reports_changed:
        row['slurm_execution'] = sorted(set(prior).union(evidence))
        research_attempts._seal(state)
    if row.get('slurm_execution'):
        result['accounting_no_start'] = False
    # A clean accounting cancellation cannot release a slot during a queue outage.
    # Keep contradictory evidence, and allow a later complete poll to confirm release.
    if (unavailable and result.get('accounting_no_start') and not result.get('evidence_error')
            and result['status'].split()[0].rstrip('+') == 'CANCELLED' and row['state'] == 'reserved'):
        result.update(status='scheduler_status_unavailable', accounting_no_start=False)
    updated = _record_observation(root, state, result) or changed or steps_changed or reports_changed
    # Store observations even on failure, but commit a trusted state only
    # after the receipt checks and ledger transition have both succeeded.
    if (candidate and candidate != row.get('slurm_last_state')
            and row['state'] != 'unknown' and not result.get('evidence_error')
            and result['status'] not in _NO_REPORT):
        row['slurm_last_state'] = candidate
        research_attempts._seal(state)
        updated = True
    persist_report = result['status'] not in _NO_REPORT or 'queue_status' in result
    if updated or (result != tracked and persist_report):
        if persist_report:
            state['slurm_submissions'][request_id] = result
        _save(root, state)
    if preflight and (unavailable or result['status'] in _NO_REPORT):
        raise InputError('cannot verify Slurm outcome before launch')
    return result


def _remember_reports(row, tracked, result, evidence):
    """Keep a bounded, source-specific history under the attempt checksum."""
    prior = row.get('slurm_reports', [])
    reports = set(prior)
    # Import the last queue observation from ledgers predating this history.
    if tracked.get('queue_status'):
        reports.add('squeue:' + tracked['queue_status'].split()[0].rstrip('+'))
    if 'queue_completion' in row.get('slurm_execution', ()):
        reports.add('squeue:COMPLETED')
    # Reinterpret previously recorded states with the same policy as new ones.
    previous = {entry.partition(':')[2] for entry in reports}
    if previous & _ACTIVE_REPORTS:
        evidence.append('execution_observed')
    ended = previous & _TERMINAL_STATES
    # Older ledgers retain the last effective response, but the sorted report
    # set cannot tell which state came last. Never infer order from that set.
    last = row.get('slurm_last_state')
    if last is None:
        saved = tracked['status'].split()[0].rstrip('+')
        if saved in _ACCOUNTING_STATES:
            last = saved
    samples = result.pop('_reports', [])
    for source, status, allocated in samples:
        # Queue terminal flags constrain later reports but carry no allocation
        # counts. Only accounting can confirm a cancellation or completion.
        provisional = source == 'squeue' and status in _TERMINAL_STATES
        if (source == 'sacct' and status == 'CANCELLED' and not allocated
                and row['started_observed'] and last == 'CANCELLED'):
            result.setdefault('evidence_error', 'Slurm cancellation lost previously reported allocation')
        if (ended and status not in ended) or (
                last and not _progresses(last, status, allocated, provisional=provisional)):
            result.setdefault('evidence_error', f'Slurm reported {status} after {last or sorted(ended)[0]}')
            if len(samples) > 1 and result['status'] not in _NO_REPORT:
                result['status'] = 'reconcile_multiple_jobs'
        elif not provisional:
            last = status
        reports.add(source + ':' + status)
        if status in _TERMINAL_STATES:
            ended.add(status)
        if status in _ACTIVE_REPORTS or status == 'COMPLETED':
            evidence.append('execution_observed')
    for entry in reports:
        status = entry.partition(':')[2]
        if _STATE_POLICY.get(status, 'disputed') == 'disputed':
            result.setdefault('evidence_error', f'Slurm state requires reconciliation: {status}')
    changed = sorted(reports) != prior
    if changed:
        row['slurm_reports'] = sorted(reports)
    return changed, last


def _terminal_seen(row):
    return ('queue_completion' in row.get('slurm_execution', ()) or
            any(entry.split(':')[1] in _TERMINAL_STATES
                for entry in row.get('slurm_reports', ())))


def _bind_steps(row, result, evidence):
    """Resolve step candidates only after the allocation identity is known."""
    previous = row.get('slurm_pending_steps', [])
    latest = {(job, cluster): stamp for job, cluster, stamp in previous}
    for job, cluster, stamp in result.pop('_steps', ()):
        key = job, cluster
        latest[key] = max(latest.get(key, ''), stamp)
    submitted = result.get('scheduler_submitted_at')
    if submitted and result.get('job_id') and result.get('cluster'):
        key = result['job_id'], result['cluster']
        if latest.get(key, '') >= submitted:
            evidence.append('job_step')
        latest.clear()
    pending = [[job, cluster, latest[job, cluster]] for job, cluster in sorted(latest)]
    if pending == previous:
        return False
    if pending:
        row['slurm_pending_steps'] = pending
    else:
        del row['slurm_pending_steps']
    return True


def _query_time():
    return datetime.now().replace(microsecond=0)


def _check_query_time(fields, observed_at):
    # Both commands use Slurm standard local timestamps. Allow the same clock
    # offset as submission matching, never a future execution beyond that.
    upper = (observed_at + _CLOCK_SKEW).isoformat()
    if any(stamp != 'Unknown' and stamp > upper for stamp in fields[4:7]):
        raise ValueError('Slurm timestamp later than query')


def _progresses(before, after, allocated, *, provisional=False):
    """Apply the same ordering to consecutive samples within and across polls."""
    if before == after:
        return True
    if before in _WAITING_REPORTS:
        return after in _ACTIVE_REPORTS or after in _FAILURE_REPORTS or after in (
            'COMPLETED', 'CANCELLED') or (before == 'PENDING' and after in _WAITING_REPORTS)
    if before in _ACTIVE_REPORTS:
        if after == 'CANCELLED':
            return provisional or allocated
        if after == 'COMPLETED' or after in _FAILURE_REPORTS:
            return True
        if before in _FINISHING_REPORTS:
            return after in _FINISHING_REPORTS
        return after in _ACTIVE_REPORTS
    return False


def _slurm_time(value):
    if not re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}', value):
        raise ValueError('invalid Slurm time')
    return datetime.fromisoformat(value)


_JOB_ID = re.compile(r'([1-9][0-9]*)(?:[.](batch|extern|interactive|[0-9]+))?')


def _foreign_record(fields, tracked, earliest, latest, width):
    """Discard only identifiable other allocations. Steps may be submitted later."""
    match = _JOB_ID.fullmatch(fields[0])
    if not match:
        return False
    if len(fields) > 1 and tracked['job_id'] and match[1] != tracked['job_id']:
        return True
    if not earliest or len(fields) != width:
        return False
    origin, submitted = fields[3:5]
    cluster = tracked.get('cluster')
    if cluster and re.fullmatch(r'[A-Za-z0-9_.-]+', origin) and origin != cluster:
        return True
    try:
        _slurm_time(submitted)
    except ValueError:
        return False
    pinned = tracked.get('scheduler_submitted_at')
    if match[2]:
        return submitted < (pinned or earliest)
    return bool(submitted < earliest or (latest and submitted > latest)
            or (pinned and submitted != pinned)
            or (fields[2] and fields[2].isprintable() and fields[2] != tracked['job_name']))


def _validate_header(fields, *, queue):
    identifier, status, name, origin, submitted = fields
    match = _JOB_ID.fullmatch(identifier)
    if not match or (queue and match[2]):
        raise ValueError('invalid Slurm job or step ID')
    if not name or not name.isprintable() or not re.fullmatch(r'[A-Za-z0-9_.-]+', origin):
        raise ValueError('invalid Slurm identity')
    if not re.fullmatch(r'(?:[A-Z_]+[+]?|CANCELLED by [0-9]+)', status):
        raise ValueError('invalid Slurm status')
    if status.split()[0].rstrip('+') not in _ACCOUNTING_STATES:
        raise ValueError('unrecognized Slurm status')
    return _slurm_time(submitted)


def _accounting_record(line):
    """Validate the ten accounting fields independently of job selection."""
    fields = tuple(part.strip() for part in line.split('|'))
    start, end, elapsed, nodes, cpus = fields[5:]
    previous = _validate_header(fields[:5], queue=False)
    for stamp in (start, end):
        if stamp != 'Unknown':
            current = _slurm_time(stamp)
            if current < previous:
                raise ValueError('out-of-order Slurm timestamps')
            previous = current
    for value in (elapsed, nodes, cpus):
        if not re.fullmatch(r'[0-9]{1,20}', value) or int(value) >= 2**64:
            raise ValueError('invalid Slurm accounting counter')
    return fields


def _accounting_conflict(fields):
    _, status, _, _, _, start, end, elapsed, nodes, cpus = fields
    state = status.split()[0].rstrip('+')
    if state == 'RUNNING':
        if start == 'Unknown' or end != 'Unknown' or not int(nodes) or not int(cpus):
            return 'Slurm RUNNING requires a start, no end and allocated nodes and CPUs'
    if state == 'CANCELLED':
        if bool(int(nodes)) != bool(int(cpus)) or (int(elapsed) and not int(nodes)):
            return 'Slurm cancellation has inconsistent resource allocation'
        if start != 'Unknown' and start == end and int(elapsed):
            return 'Slurm elapsed time contradicts equal start and end times'
    if state == 'COMPLETED':
        if 'Unknown' in (start, end) or not int(nodes) or not int(cpus):
            return 'Slurm completion lacks execution times or allocated resources'
        if start == end and int(elapsed):
            return 'Slurm elapsed time contradicts equal start and end times'


def _query_job(tracked):
    result = dict(tracked)
    result.pop('queue_status', None)
    job_id = tracked['job_id']
    cluster = tracked.get('cluster')
    scope = tracked.get('cluster_scope', 'local')
    since = tracked.get('submitted_at')
    acknowledged = tracked.get('acknowledged_at')
    earliest = (datetime.fromisoformat(since) - _CLOCK_SKEW).isoformat() if since else None
    latest = (datetime.fromisoformat(acknowledged) + _CLOCK_SKEW).isoformat() if acknowledged else None
    locator = ['--clusters', cluster] if scope == 'named' and cluster else ['--local']
    queue_filter = ['--jobs', job_id] if job_id else ['--name', tracked['job_name']]
    accounting_filter = ['--jobs', job_id] if job_id else ['--job-name', tracked['job_name']]
    if earliest:
        accounting_filter += ['--starttime', earliest]
    queue = ['squeue', '--noheader', '--Format=JobID:0|,State:0|,Name:0|,Cluster:0|,SubmitTime:0']
    accounting = ['sacct', '--noheader', '--parsable2', '--duplicates',
                  '--format=JobIDRaw,State%64,JobName%128,Cluster%128,Submit,Start,End,ElapsedRaw,AllocNodes,AllocCPUS']
    env = dict(os.environ, SLURM_TIME_FORMAT='standard')
    env.pop('SLURM_CLUSTERS', None)
    queue_match = None
    for command, selector, field_count in ((queue, queue_filter, 5), (accounting, accounting_filter, 10)):
        try:
            observed = subprocess.run(command + locator + selector, capture_output=True, text=True,
                                      encoding='utf-8', timeout=10, env=env)
            output, partial = observed.stdout, bool(observed.returncode)
        except subprocess.SubprocessError as exc:
            output, partial = getattr(exc, 'output', None), True
        except UnicodeError:
            result.update(status='invalid_output', evidence_error='undecodable Slurm query output')
            return result
        except OSError:
            result['_unavailable'] = True
            continue
        if partial:
            result['_unavailable'] = True
        if not output:
            continue
        if isinstance(output, bytes):
            output = output.decode('utf-8', errors='replace')
        observations = set()
        observed_at = _query_time()
        for line in output.splitlines(keepends=True):
            # A failed query can end halfway through a different-looking job ID.
            # Never discard its unfinished tail, even after a complete foreign row.
            complete = not partial or line.endswith('\n')
            fields = tuple(part.strip() for part in line.split('|'))
            if complete and _foreign_record(fields, tracked, earliest, latest, field_count):
                continue
            if partial:
                # Even a plausible row from an unsuccessful query cannot authorize
                # a start, a terminal transition or a release.
                result.setdefault('_execution', []).append('partial_' + command[0])
                result.update(status='partial_' + command[0],
                              evidence_error='partial Slurm output from ' + command[0])
            accounting_row = command[0] == 'sacct'
            try:
                if accounting_row:
                    fields = _accounting_record(line)
                else:
                    _validate_header(fields, queue=True)
                _check_query_time(fields, observed_at)
            except ValueError as exc:
                source = 'accounting' if accounting_row else 'queue'
                result.setdefault('_execution', []).append('incomplete_' + source)
                result['status'] = 'invalid_' + source
                result['evidence_error'] = f'invalid Slurm {source} record: {exc}'
                return result
            identifier, status, name, origin, submitted, *_ = fields
            if not earliest:
                continue
            allocation, separator, _ = identifier.partition('.')
            if separator:
                result.setdefault('_steps', []).append((allocation, origin, submitted))
                continue
            allocated = accounting_row and int(fields[8]) > 0 and int(fields[9]) > 0
            result.setdefault('_reports', []).append((command[0], status.split()[0].rstrip('+'), allocated))
            observations.add(fields)
        if partial and result.get('evidence_error'):
            return result
        if len(observations) > 1:
            result['status'] = 'reconcile_multiple_jobs'
            return result
        if observations:
            match = observations.pop()
            if command[0] == 'squeue':
                queue_match = match
                continue
            if queue_match and (queue_match[0] != match[0] or queue_match[2:5] != match[2:5]):
                result['status'] = 'reconcile_multiple_jobs'
                return result
            # Preserve the earlier sample only for this identity-matched pair.
            # Historical execution flags alone cannot prove a fresh start.
            if queue_match:
                result['_queue_sample'] = queue_match[1].split()[0].rstrip('+')
            identifier, status, _, origin, submitted, start, end, elapsed, nodes, cpus = match
            if any(x.isdigit() and x.strip('0') for x in (elapsed, nodes, cpus)):
                result.setdefault('_execution', []).append('allocation_or_elapsed')
            if start not in ('Unknown', '', end):
                result.setdefault('_execution', []).append('distinct_start')
            # Name-filtered accounting can omit steps. Require a second lookup by ID.
            no_start = (job_id is not None
                        and elapsed == nodes == cpus == '0'
                        and (start == 'Unknown' or start == end))
            result.update(job_id=identifier, status=status, cluster=origin, cluster_scope=scope,
                          scheduler_submitted_at=submitted, accounting_no_start=bool(no_start))
            conflict = _accounting_conflict(match)
            if conflict:
                result['evidence_error'] = conflict
            return result
    # Queue-only reports may dispute a release but cannot prove a terminal outcome.
    if queue_match:
        identifier, status, _, origin, submitted = queue_match
        observed = status.split()[0].rstrip('+')
        result.update(job_id=identifier, cluster=origin, cluster_scope=scope,
                      scheduler_submitted_at=submitted, accounting_no_start=False)
        if observed not in _TERMINAL_STATES:
            result['status'] = status
            return result
        result['queue_status'] = status
    result['status'] = 'scheduler_status_unavailable' if job_id else 'submission_unknown'
    return result


def _claim_start(directory, request_id):
    """Persist a one-shot handoff, bound to both job-side markers."""
    from . import research_scheduler as jobs
    with research._locked(directory) as (root, state):
        tracked = state.get('slurm_submissions', {}).get(request_id)
        row = state['attempts'].get(request_id)
        if (not tracked or not row or not tracked.get('launch_claim') or 'slurm_claim' in row
                or _terminal_seen(row) or row.get('slurm_evidence_error')):
            raise InputError('missing or consumed Slurm reservation')
        jobs._refresh_prior(root, state, request_id)
        tracked = _poll_locked(root, state, request_id, preflight=True)
        if _terminal_seen(row) or row.get('slurm_evidence_error'):
            raise InputError('Slurm job ended or is disputed')
        from .research_gs import _check_locked
        _check_locked(root, state, row['proposal_id'], row['proposal_sha256'], request_id, batch=True)
        evidence = dict(request_id=request_id, job_id=tracked['job_id'],
                        proposal_sha256=row['proposal_sha256'], nonce=os.urandom(16).hex())
        for name in ('.launch-claim', '.started'):
            jobs._publish(Path(tracked['directory']) / name / 'receipt.json', evidence)
        row['slurm_claim'] = jobs._hash(evidence)
        jobs._save(root, state)
        saved = research._load(root)['attempts'][request_id]
        if saved.get('slurm_claim') != row['slurm_claim'] or not _intact_claim(saved, tracked, pending=True):
            raise InputError('Slurm handoff evidence differs')
        # Publish permission only after both receipts and the committed ledger agree.
        research_attempts._recheck_scope(root, state, row)
        marker = Path(tracked['directory']) / '.started'
        os.link(marker / 'receipt.json', marker / 'verified.json')
        return dict(request_id=request_id, claimed=True)


def _intact_claim(attempt, result, *, pending=False):
    from . import research_scheduler as jobs
    try:
        for name in ('.launch-claim', '.started'):
            folder = Path(result['directory']) / name
            if not jobs._present(folder, directory=True):
                return False
            evidence = jobs._read(folder / 'receipt.json')
            if (jobs._hash(evidence) != attempt.get('slurm_claim')
                    or evidence.get('request_id') != attempt['request_id']
                    or evidence.get('job_id') != result['job_id']
                    or evidence.get('proposal_sha256') != attempt['proposal_sha256']):
                return False
        return pending or jobs._read(Path(result['directory']) / '.started' / 'verified.json') == evidence
    except (OSError, ValueError, TypeError, KeyError):
        return False


# Every accepted state must have an explicit policy. Requeue and hold flags
# cannot establish a safe first launch under the single-submission contract.
_STATE_GROUPS = {
    'waiting': ('PENDING', 'CONFIGURING', 'POWER_UP_NODE'),
    'active': ('RUNNING', 'SUSPENDED', 'STOPPED', 'RESIZING', 'SIGNALING'),
    'finishing': ('COMPLETING', 'STAGE_OUT'),
    'failure': ('FAILED', 'NODE_FAIL', 'OUT_OF_MEMORY', 'TIMEOUT', 'PREEMPTED'),
    'abort': ('CANCELLED', 'BOOT_FAIL', 'DEADLINE', 'REVOKED', 'SPECIAL_EXIT'),
    'success': ('COMPLETED',),
    'disputed': ('REQUEUED', 'REQUEUE_FED', 'REQUEUE_HOLD', 'RESV_DEL_HOLD'),
}
_STATE_POLICY = {status: group for group, statuses in _STATE_GROUPS.items() for status in statuses}
_WAITING_REPORTS = frozenset(_STATE_GROUPS['waiting'])
_FINISHING_REPORTS = frozenset(_STATE_GROUPS['finishing'])
_ACTIVE_REPORTS = frozenset(_STATE_GROUPS['active']) | _FINISHING_REPORTS
_FAILURE_REPORTS = frozenset(_STATE_GROUPS['failure'])
_ABORT_REPORTS = frozenset(_STATE_GROUPS['abort'])
_TERMINAL_STATES = _FAILURE_REPORTS | _ABORT_REPORTS | frozenset(_STATE_GROUPS['success'])
_ACCOUNTING_STATES = frozenset(_STATE_POLICY)
# An unavailable query carries no new job state. A positive report of a
# different state after completion needs reconciliation, even with intact files.
_NO_REPORT = frozenset(('scheduler_status_unavailable', 'submission_unknown'))
_TERMINAL_REPORTS = {
    'completed': {'COMPLETED'},
    'failed': _FAILURE_REPORTS | _ABORT_REPORTS,
    'not_started': {'CANCELLED'},
}


def _clear_for_release(attempt, result):
    directory = Path(result['directory'])
    if not directory.is_dir() or 'slurm_claim' in attempt or attempt.get('slurm_execution'):
        return False
    for name in ('.launch-claim', '.started'):
        try:
            (directory / name).lstat()
        except FileNotFoundError:
            continue
        except OSError:
            return False
        return False
    return True


def _dispute(attempt, result, observed, started):
    previous = attempt.get('slurm_evidence_error') or result.get('evidence_error')
    if previous:
        return previous
    current = attempt['state']
    if observed == 'reconcile_multiple_jobs':
        return 'conflicting Slurm observations'
    if observed not in _NO_REPORT and _STATE_POLICY.get(observed, 'disputed') == 'disputed':
        return 'unclassified or disputed Slurm state'
    if current in _TERMINAL_REPORTS and result.get('queue_status'):
        queue = result['queue_status'].split()[0].rstrip('+')
        if queue not in _TERMINAL_REPORTS[current]:
            return f'Slurm queue reported {queue} after {current}'
    if observed == 'CANCELLED' and attempt.get('slurm_execution') and not started:
        return 'Slurm cancellation with prior execution evidence'
    if current in _TERMINAL_REPORTS and observed not in _NO_REPORT:
        if observed not in _TERMINAL_REPORTS[current]:
            return f'Slurm reported {observed} after {current}'
        if current == 'not_started' and not result.get('accounting_no_start'):
            return 'Slurm no longer confirms cancellation before start'
    releasing = observed == 'CANCELLED' and result.get('accounting_no_start') and not started
    if (current == 'not_started' or releasing) and not _clear_for_release(attempt, result):
        return 'disputed Slurm release'
    if current == 'completed' or observed == 'COMPLETED' or 'slurm_claim' in attempt:
        if not _intact_claim(attempt, result):
            return 'missing or inconsistent Slurm launch evidence'


def _record_observation(root, state, result):
    request_id = result['request_id']
    attempt = state['attempts'][request_id]
    current = attempt['state']
    observed = result['status'].split()[0].rstrip('+')
    queue_sample = result.pop('_queue_sample', None)
    started = attempt['started_observed'] or queue_sample in _ACTIVE_REPORTS
    error = _dispute(attempt, result, observed, started)
    if error:
        result['evidence_error'] = error
        result['scheduler_status'] = result.get('queue_status', result['status'])
        result['status'] = 'unknown'
        if current == 'unknown' and attempt.get('slurm_evidence_error'):
            return False
        attempt['slurm_evidence_error'] = error
        research_attempts._dispute_scheduler_result(attempt, error)
        research_attempts._seal(state)
        return True
    elif current in _TERMINAL_REPORTS:
        return False
    elif observed in _ACTIVE_REPORTS:
        target = 'started'
    elif observed == 'COMPLETED':
        target = 'completed'
    elif observed in _FAILURE_REPORTS:
        target = 'failed'
    elif observed == 'CANCELLED' and result.get('accounting_no_start') and not started:
        target = 'not_started'  # Local evidence checked by _dispute before committing.
    elif observed in _ABORT_REPORTS:
        target = 'failed' if started else 'unknown'
    else:
        return False
    if current == target:
        return False
    _, planned, _ = research_attempts._project_plan(
        root, state, attempt['proposal_id'], attempt['proposal_sha256'])
    reference = f"Slurm job {result['job_id']}: {result['status']}"
    if target == 'not_started':
        reference += '; no allocated nodes or CPUs, elapsed time, recorded steps or local start marker; no distinct start time'
    if current == 'reserved' and target in ('completed', 'failed'):
        start_reference = (f"Slurm job {result['job_id']}: {queue_sample}"
                           if queue_sample in _ACTIVE_REPORTS else reference)
        research_attempts._record_project_transition(state, planned, request_id, 'started', start_reference)
    return research_attempts._record_project_transition(state, planned, request_id, target, reference)


def _print_wait_ready(root, lang):
    command = shlex.join(['python', '-m', 'salmonpy.research', 'accept', str(root)])
    message = ('確認待ちの準備ができました。ご自身のSSH端末で次を実行してください。' if lang == 'ja'
               else 'Ready for confirmation. Run the following in your own SSH terminal.')
    print(message, command, sep='\n', file=sys.stderr, flush=True)


def main(argv=None):
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    wait = commands.add_parser('wait-submit')
    wait.add_argument('directory')
    wait.add_argument('--validated-sha256', required=True)
    wait.add_argument('--timeout', type=int, default=3600)
    claim = commands.add_parser('claim-start')
    claim.add_argument('directory')
    claim.add_argument('request_id')
    status = commands.add_parser('status')
    status.add_argument('directory')
    status.add_argument('request_id')
    args = parser.parse_args(argv)
    try:
        if args.command == 'wait-submit':
            result = wait_submit(args.directory, validated_sha256=args.validated_sha256,
                                 timeout=args.timeout, on_ready=_print_wait_ready)
            result = job_status(args.directory, result['request_id'])
        elif args.command == 'claim-start':
            result = _claim_start(args.directory, args.request_id)
        else:
            result = job_status(args.directory, args.request_id)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (InputError, OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
