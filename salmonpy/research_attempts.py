"""Pure accounting for execution requests, without authorization or process I/O.

Standalone ledgers pool limits. Project reservations count each case across proposal versions. The caller must independently establish
permission, reconcile actual processes and save returned records under a lock.
Evidence strings are supplied references, not verified process observations.
"""
import json

from .errors import InputError, _FAILURES, _failure_info

_KINDS = ('initial', 'resume', 'retry')
_ACTIVE = ('reserved', 'started', 'unknown')
_STATES = (*_ACTIVE, 'not_started', 'completed', 'failed')
_TRANSITIONS = {
    'reserved': ('started', 'unknown', 'not_started'),
    'started': ('unknown', 'completed', 'failed'),
    'unknown': ('started', 'not_started', 'completed', 'failed'),
    'not_started': (),
    'completed': (),
    'failed': (),
}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _limit(value):
    if type(value) is not int or value < 0:
        raise InputError('attempt limits must be nonnegative integers')
    return value


def new_ledger(cases, *, resume_limit=0, retry_limit=0):
    """Create counters only; initial starts are limited to one per case.

    Resume and retry limits are separate totals, not per-case limits. This object
    is not an accepted plan or a launch token and cannot establish human approval.
    """
    if (not isinstance(cases, list) or not cases
            or any(not _text(case) for case in cases) or len(set(cases)) != len(cases)):
        raise InputError('cases must be a nonempty list of distinct identifiers')
    return {
        'cases': list(cases),
        'limits': {
            'resume': _limit(resume_limit),
            'retry': _limit(retry_limit),
        },
        'attempts': {},
        'execution_authorized': False,
    }


def _checked(ledger):
    try:
        result = json.loads(json.dumps(ledger, allow_nan=False))
        if not isinstance(result, dict) or result.get('execution_authorized') is not False:
            raise InputError('accounting does not grant execution permission')
        new_ledger(result['cases'], resume_limit=result['limits']['resume'],
                   retry_limit=result['limits']['retry'])
        if not isinstance(result['attempts'], dict):
            raise InputError('invalid attempts record')
        active = set()
        initial = set()
        for request, attempt in result['attempts'].items():
            if (not _text(request) or not isinstance(attempt, dict)
                    or attempt.get('case_id') not in result['cases']
                    or attempt.get('kind') not in _KINDS
                    or attempt.get('state') not in _STATES
                    or type(attempt.get('started_observed')) is not bool
                    or not isinstance(attempt.get('history'), list)):
                raise InputError('invalid attempt record')
            state = attempt['state']
            case = attempt['case_id']
            if state in _ACTIVE:
                if case in active:
                    raise InputError('multiple active attempts for one case')
                active.add(case)
            if attempt['kind'] == 'initial' and state != 'not_started':
                if case in initial:
                    raise InputError('multiple consumed initial starts')
                initial.add(case)
            if state in ('started', 'completed', 'failed') and not attempt['started_observed']:
                raise InputError('inconsistent started observation')
            if state == 'not_started' and attempt['started_observed']:
                raise InputError('cannot release an observed start')
        usage = _usage(result)
        for kind in ('resume', 'retry'):
            if usage[kind] > result['limits'][kind]:
                raise InputError('attempt budget exceeded')
        return result
    except (KeyError, TypeError, ValueError) as error:
        raise InputError('invalid attempt accounting: ' + str(error)) from error


def _usage(ledger):
    counts = dict.fromkeys(_KINDS, 0)
    for attempt in ledger['attempts'].values():
        if attempt['state'] != 'not_started':
            counts[attempt['kind']] += 1
    return counts


def budget_usage(ledger):
    """Return reserved/consumed starts; unknown starts keep their reservation."""
    return _usage(_checked(ledger))


def reserve_attempt(ledger, *, request_id, case_id, kind):
    """Return a detached ledger with one reservation; starts no process.

    Same request and scope is idempotent, including released requests. A new
    attempt needs a new request ID. Classify checkpoint continuation as resume,
    even after failure; this helper cannot infer how the caller uses a checkpoint.
    """
    result = _checked(ledger)
    if not _text(request_id) or case_id not in result['cases'] or kind not in _KINDS:
        raise InputError('invalid request, case or attempt kind')
    existing = result['attempts'].get(request_id)
    if existing is not None:
        if existing['case_id'] != case_id or existing['kind'] != kind:
            raise InputError('request ID cannot change its scope')
        return result
    result['attempts'][request_id] = _new_attempt(
        result['attempts'].values(), case_id, kind, _usage(result), result['limits'])
    return result


def _new_attempt(attempts, case_id, kind, usage, limits):
    previous = [attempt for attempt in attempts
                if attempt['case_id'] == case_id and attempt['state'] != 'not_started']
    if any(attempt['state'] in _ACTIVE for attempt in previous):
        raise InputError('an active or unknown attempt already owns this case')
    if kind == 'initial' and previous:
        raise InputError('initial start already consumed; use the applicable resume/retry budget')
    if kind != 'initial':
        if not previous:
            raise InputError('resume/retry requires a previous consumed start')
        if usage[kind] >= limits[kind]:
            raise InputError(kind + ' budget exhausted')
    return {
        'case_id': case_id,
        'kind': kind,
        'state': 'reserved',
        'started_observed': False,
        'history': [],
    }


_ATTEMPT_FAILURE = {'unknown': 'unresolved', 'failed': 'job_failed'}


def _event(state, reference, failure_class=None):
    """Only the attempt state determines guidance. A reported cause is unverified."""
    event = dict(state=state, supplied_reference=reference)
    if state in _ATTEMPT_FAILURE:
        event['failure_class'] = _ATTEMPT_FAILURE[state]
    if failure_class is not None:
        if 'failure_class' not in event or not isinstance(failure_class, str) or failure_class not in _FAILURES:
            raise InputError('known failure class requires failed or unknown state')
        event['reported_failure_class'] = failure_class
    return event


def transition_attempt(ledger, request_id, state, *, evidence, failure_class=None):
    """Record a caller-supplied observation, without inspecting real processes.

    Release is allowed only before any observed start and with an explicit
    supplied reference. The launcher must verify it; text alone is not proof.
    """
    result = _checked(ledger)
    if request_id not in result['attempts'] or not _text(evidence):
        raise InputError('known request and supplied evidence reference required')
    attempt = result['attempts'][request_id]
    if state not in _TRANSITIONS[attempt['state']]:
        raise InputError('unsupported attempt transition')
    if state == 'not_started' and attempt['started_observed']:
        raise InputError('transition cannot release an observed start')
    attempt['state'] = state
    if state in ('started', 'completed', 'failed'):
        attempt['started_observed'] = True
    attempt['history'].append(_event(state, evidence, failure_class))
    return result


def _ledger_for_plan(plan):
    budget = plan.get('execution_budget', {})
    if (not isinstance(budget, dict)
            or set(budget) - {'resume_limit', 'retry_limit'}):
        raise InputError('invalid execution_budget fields in proposal')
    return new_ledger(
        plan['cases'],
        resume_limit=budget.get('resume_limit', 0),
        retry_limit=budget.get('retry_limit', 0),
    )


def _proposal_plan(root, project, proposal_id, proposal_sha256):
    from . import research
    record, proposal = research._entry(root, project, proposal_id)
    if proposal['sha256'] != proposal_sha256:
        raise InputError('proposal SHA256 does not match the planning scope')
    initial = _ledger_for_plan(proposal['plan'])
    expected = {
        'project_id': project['project_id'],
        'proposal_id': proposal_id,
        'proposal_sha256': proposal_sha256,
        'mode': 'planning_only',
        'ledger': initial,
        'execution_authorized': False,
        'process_observations_verified': False,
    }
    return record, expected


def _legacy_plan(record, expected):
    from . import research
    initial = expected['ledger']
    stored = record.get('planned_attempts')
    if not isinstance(stored, dict) or set(stored) - {'reservation_bindings'} != set(expected) | {'sha256'}:
        raise InputError('invalid planned attempt record')
    unsigned = {key: value for key, value in stored.items() if key != 'sha256'}
    if stored['sha256'] != research._json_digest(unsigned):
        raise InputError('planned attempt checksum mismatch')
    for key in set(expected) - {'ledger'}:
        if stored[key] != expected[key]:
            raise InputError('planned attempt proposal binding differs')
    budget_usage(stored['ledger'])
    if (stored['ledger']['cases'] != initial['cases']
            or stored['ledger']['limits'] != initial['limits']):
        raise InputError('planned budget differs from the exact proposal')
    bindings = unsigned.get('reservation_bindings', {})
    if not isinstance(bindings, dict):
        raise InputError('invalid reservation bindings')
    for request, binding in bindings.items():
        if (request not in stored['ledger']['attempts'] or not isinstance(binding, dict)
                or set(binding) != {'audit_sha256', 'packet_sha256'}
                or any(not isinstance(v, str) or len(v) != 64 for v in binding.values())):
            raise InputError('invalid reservation binding')
    return unsigned


def _case_key(project, proposal, case_id):
    from . import research
    plan = proposal['plan']
    value = dict(
        project_id=project['project_id'], task_id=project['task_id'],
        snapshots=proposal['snapshots'], conditions=plan['conditions'],
        endpoint=plan['endpoint'], case_id=case_id)
    if proposal.get('pins'):
        # Absent for older proposals, so their case keys are unchanged.
        value['pins'] = proposal['pins']
    return research._json_digest(value)


def _seal(project):
    from . import research
    project['attempts_sha256'] = research._json_digest(project['attempts'])


def _migrate(root, project):
    from . import research
    if 'attempts' in project or 'attempts_sha256' in project:
        raise InputError('ambiguous legacy attempt storage')
    attempts = project['attempts'] = {}
    original_ids = {req for record in project['proposals'].values()
                    for req in (record.get('planned_attempts') or {}).get('ledger', {}).get('attempts', {})}
    for pid, record in project['proposals'].items():
        if record.get('planned_attempts') is not None:
            _, expected = _proposal_plan(root, project, pid, record['proposal']['sha256'])
            old = _legacy_plan(record, expected)
            for request, item in old['ledger']['attempts'].items():
                key = _case_key(project, record['proposal'], item['case_id'])
                row = dict(item, request_id=request, case_key=key, proposal_id=pid,
                           proposal_sha256=expected['proposal_sha256'],
                           binding=old.get('reservation_bindings', {}).get(request))
                # V1 request IDs were unique only within a proposal. Preserve both originals.
                slot = request
                if slot in attempts:
                    slot = pid + '/' + request
                    while slot in original_ids or slot in attempts:
                        slot = '/' + slot
                if row['state'] == 'reserved':
                    row['reservation_order'] = len(attempts) + 1
                attempts[slot] = row
        record.pop('planned_attempts', None)
    project['schema'] = research._SCHEMA


def _load_attempts(root, project):
    """Normalize v1 in memory. Only a successful locked write publishes the migration."""
    from . import research
    legacy = project['schema'] == research._LEGACY_SCHEMA
    if legacy:
        _migrate(root, project)
    attempts = project.get('attempts')
    if not isinstance(attempts, dict) or (not legacy and
            project.get('attempts_sha256') != research._json_digest(attempts)):
        raise InputError('project attempt checksum mismatch')
    if any(record.get('planned_attempts') is not None for record in project['proposals'].values()):
        raise InputError('mixed project and proposal attempt ledgers')
    groups, owners, verified = {}, set(), set()
    orders = set()
    disputed_results = set()
    disputed_releases = set()
    for row in attempts.values():
        if not isinstance(row, dict):
            raise InputError('invalid project attempt')
        pid, request, case = row.get('proposal_id'), row.get('request_id'), row.get('case_id')
        if not all(_text(x) for x in (pid, request, case)) or (pid, request) in owners:
            raise InputError('invalid attempt ownership')
        owners.add((pid, request))
        proposal = project['proposals'][pid]['proposal']
        if pid not in verified:
            unsigned = {k: v for k, v in proposal.items() if k != 'sha256'}
            if research._json_digest(unsigned) != proposal['sha256']:
                raise InputError('attempt proposal checksum mismatch')
            verified.add(pid)
        if request not in attempts or attempts[request]['request_id'] != request:
            raise InputError('invalid request index')
        if (proposal['id'] != pid or proposal['sha256'] != row['proposal_sha256']
                or case not in proposal['plan']['cases'] or row['case_key'] != _case_key(project, proposal, case)):
            raise InputError('attempt proposal or case binding differs')
        binding = row['binding']
        if binding is not None and (not isinstance(binding, dict)
                or set(binding) != {'audit_sha256', 'packet_sha256'}
                or any(not isinstance(v, str) or len(v) != 64 for v in binding.values())):
            raise InputError('invalid reservation binding')
        order = row.get('reservation_order')
        if type(order) is not int or not 1 <= order <= len(attempts) or order in orders:
            raise InputError('invalid reservation order')
        orders.add(order)
        state, observed = 'reserved', False
        if row['kind'] not in _KINDS or not isinstance(row['history'], list):
            raise InputError('invalid attempt history')
        for event in row['history']:
            target = event['state']
            if event != _event(target, event['supplied_reference'], event.get('reported_failure_class')):
                raise InputError('attempt failure classification differs from state')
            slurm_dispute = (target == 'unknown' and row.get('slurm_evidence_error')
                             and request in project.get('slurm_submissions', {}))
            late_conflict = (state in ('completed', 'failed', 'not_started') and target == 'unknown'
                             and (row.get('scheduler', {}).get('blockers') or slurm_dispute))
            if state == 'not_started' and late_conflict:
                # Another initial reservation may already have used the released slot.
                disputed_releases.add((pid, request))
            if late_conflict:
                # A delayed duplicate can arrive after another reservation. It blocks
                # future work but did not itself acquire a second active reservation.
                disputed_results.add((pid, request))
            if ((target not in _TRANSITIONS[state] and not late_conflict) or not _text(event['supplied_reference'])
                    or (target == 'not_started' and observed)):
                raise InputError('invalid attempt transition history')
            state = target
            observed |= state in ('started', 'completed', 'failed')
        if row['state'] != state or row['started_observed'] is not observed:
            raise InputError('attempt differs from history')
        groups.setdefault(row['case_key'], []).append(row)
    for rows in groups.values():
        active = sum(r['state'] in _ACTIVE and (r['proposal_id'], r['request_id']) not in disputed_results
                     for r in rows)
        conflict = (active > 1 or
                    sum(r['kind'] == 'initial' and r['state'] != 'not_started'
                        and (r['proposal_id'], r['request_id']) not in disputed_releases for r in rows) > 1)
        if not any(r['kind'] == 'initial' and r['state'] != 'not_started' for r in rows) and any(
                r['kind'] != 'initial' for r in rows):
            raise InputError('resume/retry requires a previous consumed start')
        if conflict:
            if legacy:
                for row in rows:
                    row['legacy_conflict'] = True
            elif not all(r.get('legacy_conflict') is True for r in rows):
                raise InputError('conflicting project attempts')
    if legacy:
        _seal(project)


def _project_plan(root, project, proposal_id, proposal_sha256):
    record, plan = _proposal_plan(root, project, proposal_id, proposal_sha256)
    plan['case_keys'] = {case: _case_key(project, record['proposal'], case)
                         for case in plan['ledger']['cases']}
    local = plan['ledger']['attempts']
    for row in project['attempts'].values():
        if row['proposal_id'] == proposal_id:
            request = row['request_id']
            local[request] = {k: row[k] for k in ('case_id', 'kind', 'state', 'started_observed', 'history')}
            if row['binding'] is not None:
                plan.setdefault('reservation_bindings', {})[request] = row['binding']
    return record, plan, bool(local)


def _attempt_summary(project, proposal):
    """Summarize matching cases only. Never expose supplied evidence in a display."""
    keys = {}
    limits = None
    if proposal is not None:
        plan = proposal['plan']
        cases = plan.get('cases')
        # Incomplete drafts can still be saved and inspected.
        if isinstance(cases, list) and 'conditions' in plan and 'endpoint' in plan:
            keys = {case: _case_key(project, proposal, case) for case in cases if _text(case)}
            try:
                limits = _ledger_for_plan(plan)['limits']
            except InputError:
                pass  # An incomplete draft has no authoritative budget.
    matching = set(keys.values())
    history = []
    unresolved = []
    blockers = set()
    for row in project['attempts'].values():
        matches = row['case_key'] in matching
        if not matches and row['state'] not in _ACTIVE:
            continue
        item = {k: row[k] for k in ('request_id', 'case_id', 'case_key', 'proposal_id',
                                    'proposal_sha256', 'kind', 'state', 'reservation_order')}
        if row['state'] in _ATTEMPT_FAILURE:
            # A durable scheduler stop can overlay unknown before any ledger event.
            event = row['history'][-1] if row['history'] else {}
            item['failure'] = _failure_info(_ATTEMPT_FAILURE[row['state']])
            if event.get('state') == row['state'] and 'reported_failure_class' in event:
                info = _failure_info(event['reported_failure_class'])
                item['reported_cause'] = dict(verified=False, **{k: info[k] for k in (
                    'failure_class', 'phase', 'scope', 'state_preserved', 'mpi_consistent')})
        if 'scheduler' in row:
            data = row['scheduler']
            blockers.update(data['blockers'])
            item['scheduler'] = dict(job_id=data.get('job_id'), blockers=data['blockers'],
                                     mkdir_exclusivity=data['ticket']['mkdir_exclusivity'],
                                     mode=data['ticket'].get('mode', 'external_stub'),
                                     site=data['ticket'].get('site'),
                                     script_sha256=data['ticket']['script_sha256'],
                                     evidence_verified=False)
        if matches:
            history.append(item)
        if row['state'] in _ACTIVE:
            unresolved.append(item)
            blockers.add(f"unresolved_attempt:{row['case_id']}:{row['state']}")
        if row.get('legacy_conflict'):
            blockers.add(f"legacy_conflict:{row['case_id']}")
    if proposal is not None:
        from .research import _runtime_blockers
        blockers.update(_runtime_blockers(proposal))
    budget = {}
    if limits is not None:
        usage, breakdown = _usage_by_case(project, keys)
        for kind, limit in dict(initial=len(keys), **limits).items():
            budget[kind] = dict(limit=limit, used=usage[kind], remaining=max(0, limit - usage[kind]),
                                by_case={case: counts[kind] for case, counts in breakdown.items()})
    return dict(attempt_history=history, unresolved_attempts=unresolved,
                launch_blockers=sorted(blockers), attempt_budget=budget)


def _usage_by_case(project, case_keys):
    cases = {key: case for case, key in case_keys.items()}
    counts = dict.fromkeys(_KINDS, 0)
    breakdown = {case: dict.fromkeys(_KINDS, 0) for case in case_keys}
    for row in project['attempts'].values():
        case = cases.get(row['case_key'])
        if case is not None and row['state'] != 'not_started':
            counts[row['kind']] += 1
            breakdown[case][row['kind']] += 1
    return counts, breakdown


def _project_usage(project, planned):
    return _usage_by_case(project, planned['case_keys'])[0]


def _resume_spec(plan, case):
    """Bind native-direct arguments to one proposal-reviewed checkpoint per case."""
    from pathlib import Path
    specs = plan.get('checkpoint_resume', {})
    spec = specs.get(case)
    if case in specs and (not isinstance(spec, dict) or set(spec) != {
            'source_request', 'source_proposal_sha256', 'directory', 'manifest_sha256', 'resume'}
            or not isinstance(spec['resume'], dict) or not isinstance(spec['resume'].get('signature'), dict)
            or any(type(spec['resume'].get(k)) is not int for k in ('step', 'field_step', 'stop_step'))
            or not all(_text(spec[k]) and spec[k].isprintable() for k in spec if k != 'resume')
            or not Path(spec['directory']).is_absolute()):
        raise InputError('invalid checkpoint_resume binding')
    for kind, argv in plan.get('launch_argv', {}).get(case, {}).items():
        direct = spec if kind == 'resume' else None
        expected = _resume_options(direct) if direct else {}
        seen = {}
        # A launcher may consume its own separator before the driver. Options
        # after the driver's separator are positional and cannot bind a resume.
        start = next((i + 1 for i, arg in enumerate(argv) if arg == 'salmonpy.examples.mpi_mixed_native'
                      or Path(arg).name == 'mpi_mixed_native.py'), 0)
        for i, arg in enumerate(argv[start:], start):
            if not arg.startswith('--'):
                continue
            if arg == '--' and direct:
                break
            if arg == '--':
                continue
            flag, sep, value = arg.partition('=')
            if flag in expected and flag not in seen:
                seen[flag] = value if sep else (argv[i+1] if i+1 < len(argv) else None)
            elif (flag.startswith('--direct-r') and '--direct-resume'.startswith(flag)) or (
                    direct and any(opt.startswith(flag) for opt in (
                        '--direct-save-at', '--steps', '--resume', '--save-at', '--checkpoint-repartition'))):
                raise InputError('ambiguous direct checkpoint command')
        if seen != expected:
            raise InputError('checkpoint path or steps differ from reviewed resume command')
    return spec


def _resume_options(spec):
    expected = spec['resume']
    steps = expected['signature'].get('steps')
    options = {'--direct-resume': spec['directory'], '--steps': str(steps)}
    if expected['stop_step'] != steps:
        options['--direct-save-at'] = str(expected['stop_step'])
    return options


def _check_resume(project, row, *, reserving=False):
    """Recheck sealed plan data under the reservation or handoff lock."""
    from pathlib import Path
    from . import research
    from .checkpointing import inspect_native_checkpoint_bundle
    plan = project['proposals'][row['proposal_id']]['proposal']['plan']
    spec = _resume_spec(plan, row['case_id'])
    if (row['kind'] == 'resume' and spec is None and row.get('confirmation_id')
            and project['task_id'] == 'research_mixed_workflow'):
        raise InputError('confirmed mixed resume requires checkpoint_resume')
    if row['kind'] != 'resume' or spec is None:
        if 'checkpoint_sha256' in row:
            raise InputError('unexpected checkpoint binding')
        return
    source = project['attempts'].get(spec['source_request'])
    pin = research._json_digest(spec)
    if (not row.get('confirmation_id') or not source or source['state'] not in ('completed', 'failed')
            or source.get('legacy_conflict') or source['case_key'] != row['case_key']
            or source['proposal_sha256'] != spec['source_proposal_sha256']
            or (not reserving and row.get('checkpoint_sha256') != pin)):
        raise InputError('confirmed checkpoint source and matching case required')
    path = Path(spec['directory'])
    try:
        if str(path.resolve(strict=True)) != spec['directory']:
            raise InputError('checkpoint directory changed')
    except (OSError, RuntimeError) as exc:
        raise InputError('checkpoint directory unavailable') from exc
    result = inspect_native_checkpoint_bundle(path, manifest_sha256=spec['manifest_sha256'], resume=spec['resume'])
    if result['ranks'] != plan['resources'].get('mpi_ranks'):
        raise InputError('checkpoint MPI layout differs from proposal')
    if reserving:
        row['checkpoint_sha256'] = pin


class _EvidenceRequired(InputError):
    """Eligible action awaiting a matching verifier receipt."""


def _scope_check(root, project, entry, case, kind, prior, *, reserved=None):
    """Match the approved checks to a local verifier receipt, never grant permission."""
    from . import research
    if 'execution_scope' not in entry['plan']:
        return
    rule = entry['plan']['execution_scope'].get(case, {}).get(kind)
    if not rule:
        raise InputError('action outside confirmed execution scope')
    used = [r for r in prior if r is not reserved and r['state'] != 'not_started']
    prev = max(used, key=lambda r: r['reservation_order'], default=None)
    if (sum(r['kind'] == kind for r in used) >= rule['max_attempts']
            or (kind == 'initial' and prev)
            or (kind != 'initial' and (not prev or prev['proposal_id'] != entry['id']
                                       or prev['state'] not in rule['after']))
            or any(r.get('legacy_conflict') or r['state'] in _ACTIVE for r in used)):
        raise InputError('ineligible predecessor or exhausted execution scope')
    if (kind == 'resume' and project['task_id'] == 'research_mixed_workflow'
            and case not in entry['plan'].get('checkpoint_resume', {})):
        raise InputError('confirmed mixed resume requires checkpoint_resume')
    checks = rule['evidence_required']
    if not isinstance(checks, dict):
        raise InputError('structured evidence required; revise the plan')
    if prev and prev['state'] == 'completed' and 'failed' in rule['after']:
        checks = {k: v for k, v in checks.items() if k != 'exit_code'}
    if not checks:
        return
    source = prev['request_id'] if prev else None
    binding = dict(proposal_sha256=entry['sha256'], case_id=case, kind=kind, source_request=source)
    name = 'evidence-' + research._json_digest(binding) + '.json'
    from .research_scheduler import _read
    try:
        data = _read(root / name)
        expected = dict(binding, checks=checks)
        if prev and prev['state'] == 'failed':
            outcome = data.get('outcome')
            if (not isinstance(outcome, dict) or outcome.get('request_id') != source
                    or type(outcome.get('exit_code')) is not int
                    or outcome['exit_code'] != checks.get('exit_code')
                    or research._json_digest(outcome) != prev['history'][-1]['supplied_reference']):
                raise ValueError('outcome differs')
            expected['outcome'] = outcome
        pin = research._json_digest(data)
        if pin != research._json_digest(expected) or (reserved and reserved.get('scope_sha256') != pin):
            raise ValueError('receipt differs')
        return pin
    except (OSError, ValueError, RecursionError) as exc:
        raise _EvidenceRequired('Missing or mismatched scope evidence: ' + name) from exc


def _recheck_scope(root, project, row):
    entry = project['proposals'][row['proposal_id']]['proposal']
    if 'execution_scope' in entry['plan']:
        prior = (r for r in project['attempts'].values() if r['case_key'] == row['case_key'])
        _scope_check(root, project, entry, row['case_id'], row['kind'], prior, reserved=row)


def _reserve_project(project, planned, packet, request_id, case_id, kind, *, conversation=None,
                     human_launch=False, confirmation=None, root=None):
    ledger = planned['ledger']
    if not _text(request_id) or case_id not in ledger['cases'] or kind not in _KINDS:
        raise InputError('invalid request, case or attempt kind')
    if request_id in project['attempts']:
        old = ledger['attempts'].get(request_id)
        if old is None or old['case_id'] != case_id or old['kind'] != kind:
            raise InputError('request ID cannot change its scope')
        return False
    key = planned['case_keys'][case_id]
    prior = [row for row in project['attempts'].values() if row['case_key'] == key]
    if any(row.get('legacy_conflict') for row in prior):
        raise InputError('legacy_conflict: reconcile historical attempts first')
    # Case ownership is local, but both additional-start limits span the proposal.
    item = _new_attempt(prior, case_id, kind, _project_usage(project, planned), ledger['limits'])
    entry = project['proposals'][planned['proposal_id']]['proposal']
    if 'execution_scope' in entry['plan']:
        from . import research
        research._execution_scope(entry['plan'])
        if not confirmation:
            raise InputError('confirmed execution scope required')
    pin = _scope_check(root, project, entry, case_id, kind, prior)
    ledger['attempts'][request_id] = item
    # The review packet may refer to an equivalent earlier inspection.
    current = project['proposals'][planned['proposal_id']]['audit']
    _bind_reservation(planned, request_id, dict(packet, audit_sha256=current['sha256']))
    project['attempts'][request_id] = dict(
        item, request_id=request_id, case_key=key, proposal_id=planned['proposal_id'],
        reservation_order=len(project['attempts']) + 1,
        proposal_sha256=planned['proposal_sha256'], binding=planned['reservation_bindings'][request_id])
    if pin:
        project['attempts'][request_id]['scope_sha256'] = pin
    if confirmation is not None:
        project['attempts'][request_id].update(confirmation_id=confirmation['id'],
                                               confirmation_method=confirmation['method'])
    if confirmation and project['task_id'] == 'research_mixed_workflow':
        from . import research
        from .research_gs import _mixed_declarations
        project['attempts'][request_id]['mixed_thread_sha256'] = research._conversation_digest()
        project['attempts'][request_id]['mixed_declarations'] = _mixed_declarations(root, project, entry)
    _check_resume(project, project['attempts'][request_id], reserving=True)
    if human_launch:
        project['attempts'][request_id]['human_launch'] = True
    elif conversation:
        project['attempts'][request_id]['conversation_sha256'] = conversation
    _seal(project)
    return True


def _bind_reservation(planned, request_id, packet):
    planned.setdefault('reservation_bindings', {})[request_id] = {
        key: packet[key] for key in ('audit_sha256', 'packet_sha256')
    }


def _plan_summary(root, project, planned, persisted):
    from . import research
    result = research._json_copy(planned)
    result['usage'] = _project_usage(project, planned)
    result['persisted'] = persisted
    result['project_generation'] = project['generation']
    result['read_only'] = not research._same_folder(project['identity'], root)
    return result


def planned_attempts(directory, *, proposal_id, proposal_sha256):
    """Read an audited proposal's planning counters, including relocated copies.

    The ledger lists this proposal's own requests. Usage includes all matching case keys.
    Missing local counters return a preview with persisted=False. This reads no process
    state and does not turn a manual declaration into execution permission.
    """
    from pathlib import Path
    from . import research
    root = Path(directory).expanduser().resolve(strict=True)
    project = research._load(root)
    record, planned, persisted = _project_plan(root, project, proposal_id, proposal_sha256)
    return _plan_summary(root, project, planned, persisted)


def reserve_planned_attempt(directory, *, proposal_id, proposal_sha256,
                            request_id, case_id, kind, require_confirmation=False):
    """Commit a planning-only reservation in the same file as proposal state.

    This is a budget simulation, not an execution intent cleared for launch.
    Repeated identical requests return the committed record without another write.
    """
    from . import research
    with research._locked(directory) as (root, project):
        record, planned, persisted = _project_plan(root, project, proposal_id, proposal_sha256)
        if project.get('latest') != proposal_id:
            raise InputError('proposal is not the current planning scope')
        packet = research._packet(root, project)
        if research._runtime_blockers(record['proposal']):
            raise InputError('runtime_unavailable: prepare the executable and propose again '
                             'with runtime.executable pinned before reserving')
        entry = record['proposal']
        confirmation = None
        if require_confirmation:
            summary = research.status(root)['summary']
            if (not summary['current_confirmation'] or not summary['displayed_current']
                    or research._reservation_blocked(summary)):
                raise InputError('current confirmation and resolved review required')
            if not summary['confirmation_id'] or not summary['confirmation_method']:
                raise InputError('missing confirmation binding')
            confirmation = dict(id=summary['confirmation_id'], method=summary['confirmation_method'])
            # Direct local runs can lose PYTHONPATH after inspection. Recheck
            # before consuming an attempt, without executing the supplied code.
            runtime = entry['plan'].get('runtime', {}).get('executable')
            if (request_id not in project['attempts'] and runtime and
                    'mpi4py' in record['audit']['report']['checks']):
                from .preparation import _mpi_location
                dep = record['audit']['report']['checks']['mpi4py']
                _mpi_location(root / entry['code_path'], dep, runtime)
        created = _reserve_project(project, planned, packet, request_id, case_id, kind,
                                   conversation=research._conversation_digest(),
                                   human_launch=research._claude_host(), confirmation=confirmation, root=root)
        if created:
            project['generation'] += 1
            research._save(root, project)
        result = _plan_summary(root, project, planned, True)
        if require_confirmation:
            result['reservation_created'] = created
        return result


def _record_project_transition(project, planned, request_id, state, reference, failure_class=None):
    previous = planned['ledger']['attempts'].get(request_id)
    if previous is None:
        raise InputError('known request required')
    history = previous['history']
    if previous['state'] == state and history and history[-1] == _event(state, reference, failure_class):
        return False
    single = dict(planned['ledger'], attempts={request_id: previous})
    item = transition_attempt(single, request_id, state, evidence=reference,
                              failure_class=failure_class)['attempts'][request_id]
    planned['ledger']['attempts'][request_id] = item
    # Migrated requests may share an ID across proposal versions.
    for row in project['attempts'].values():
        if row['proposal_id'] == planned['proposal_id'] and row['request_id'] == request_id:
            row.update(item)
            break
    else:
        raise InputError('known request required')
    _seal(project)
    return True


def record_planned_transition(directory, *, proposal_id, proposal_sha256,
                              request_id, state, reference, failure_class=None):
    """Persist an operator-reported attempt transition; never a process receipt.

    Use it to record what was observed after a manual launch, or to model a
    hypothetical failure. The reference (log path, job ID, note) is stored as
    supplied and is not verified. Counters remain planning_only. No process is
    queried or created; this never substitutes for verified launcher observations.
    """
    from . import research
    with research._locked(directory) as (root, project):
        record, planned, persisted = _project_plan(root, project, proposal_id, proposal_sha256)
        if not persisted:
            raise InputError('reserve a planned attempt before recording its transition')
        if 'scheduler' in project['attempts'].get(request_id, {}):
            raise InputError('scheduler-bound attempts require scheduler reconciliation')
        if request_id in project.get('slurm_submissions', {}):
            raise InputError('A Slurm attempt cannot be updated by a supplied reference. Use Slurm status.')
        if _record_project_transition(project, planned, request_id, state, reference, failure_class):
            project['generation'] += 1
            research._save(root, project)
        return _plan_summary(root, project, planned, True)


def _dispute_scheduler_result(row, reason):
    """Retain prior history and consumption evidence even after a late conflict."""
    if row['state'] != 'unknown':
        row['history'].append(_event('unknown', reason))
        row['state'] = 'unknown'


def _check_scheduler_disputes(project, row):
    if any(other['case_key'] == row['case_key'] and other.get('slurm_evidence_error')
           for other in project['attempts'].values()):
        raise InputError('unresolved Slurm evidence for this case')
    if any(other['case_key'] == row['case_key'] and other['request_id'] != row['request_id']
           and other.get('scheduler', {}).get('blockers') for other in project['attempts'].values()):
        raise InputError('unresolved scheduler evidence for this case')
