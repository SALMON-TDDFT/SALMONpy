"""Associate completed fixed probes with plans, without authorizing execution."""
import json
from pathlib import Path

from . import research
from . import research_attempts
from . import research_process
from .errors import InputError

_RECEIPTS = ('intent.json', 'start.json', 'finish.json', 'supervision.json')


def _context(root, project, proposal_id, proposal_sha256, request_id):
    record, planned, persisted = research_attempts._project_plan(
        root, project, proposal_id, proposal_sha256)
    if not persisted or request_id not in planned['ledger']['attempts']:
        raise InputError('a persisted planned request is required')
    attempt = planned['ledger']['attempts'][request_id]
    return record, {
        'project_id': project['project_id'],
        'proposal_id': proposal_id,
        'proposal_sha256': proposal_sha256,
        'request_id': request_id,
        'case_id': attempt['case_id'],
        'mode': 'planning_only',
        'execution_authorized': False,
    }


def probe_context(directory, *, proposal_id, proposal_sha256, request_id):
    """Return a fixed-probe label for a current audited planning reservation.

    This label never authorizes a solver, consumes execution permission or changes
    a planned transition into an actual scientific process observation.
    """
    root = Path(directory).expanduser().resolve(strict=True)
    project = research._load(root)
    if project.get('latest') != proposal_id:
        raise InputError('proposal is not the current planning scope')
    research._packet(root, project)
    record, context = _context(root, project, proposal_id, proposal_sha256, request_id)
    return context


def _snapshot(directory):
    root = Path(directory).expanduser().resolve(strict=True)
    receipts = {}
    hashes = {}
    for name in _RECEIPTS:
        path = root / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
            raise InputError('missing or invalid fixed-probe receipt: ' + name)
        before = path.read_bytes()
        receipts[name] = research._read(path)
        if before != path.read_bytes():
            raise InputError('probe receipts changed during inspection')
        hashes[name] = research._digest(before)
    result = research_process.reconcile_probe(root)
    if result['state'] not in ('observer_completed', 'observer_failed'):
        raise InputError('a parent-observed terminal fixed probe is required')
    for name in _RECEIPTS:
        if hashes[name] != research._digest((root / name).read_bytes()):
            raise InputError('probe receipts changed during inspection')
    return receipts, hashes, result


def record_probe_observation(directory, probe_directory, *, proposal_id,
                             proposal_sha256, request_id):
    """Commit a terminal fixed-probe receipt beside its unchanged planning ledger.

    Evidence is copied as JSON into the same atomic project record. No launch,
    retry, budget release, approval or solver-state transition is performed.
    Repeating identical evidence is idempotent; replacing it is refused.
    """
    receipts, hashes, observation = _snapshot(probe_directory)
    with research._locked(directory) as (root, project):
        record, context = _context(root, project, proposal_id, proposal_sha256, request_id)
        intent = receipts['intent.json']
        if intent.get('planning_context') != context or intent.get('request_id') != request_id:
            raise InputError('fixed-probe planning context binding differs')
        value = {
            'mode': 'fixed_probe_observation',
            'context': context,
            'receipt_sha256': hashes,
            'receipts': receipts,
            'observation': observation,
            'execution_authorized': False,
            'solver_started': False,
        }
        value['sha256'] = research._digest(research._bytes(value))
        observations = record.setdefault('probe_observations', {})
        if not isinstance(observations, dict):
            raise InputError('invalid probe observation storage')
        previous = observations.get(request_id)
        if previous is not None:
            if previous != value:
                raise InputError('different probe cannot replace a recorded request')
        else:
            observations[request_id] = value
            project['generation'] += 1
            research._save(root, project)
        return json.loads(research._bytes(value))
