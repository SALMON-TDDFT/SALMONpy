"""Record GS-only adapter completion and stop at human review; no solver launch."""
import json
import subprocess
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

from . import research
from . import research_attempts
from .errors import InputError


def _scope(root, project, proposal_id, proposal_sha256, request_id):
    if project['task_id'] != 'research_gs_workflow':
        raise InputError('GS-only research workflow required; combined response routes are not registered')
    record, planned, persisted = research_attempts._project_plan(
        root, project, proposal_id, proposal_sha256)
    if not persisted or request_id not in planned['ledger']['attempts']:
        raise InputError('record a planned GS request first')
    return record


def _record_scope(root, project, proposal_id, proposal_sha256, request_id):
    record = _scope(root, project, proposal_id, proposal_sha256, request_id)
    if research._response_only(record['proposal']['plan']):
        raise InputError('cannot record a GS save for a response attempt')
    return record


def _saved_archive(directory, expected, archive_format):
    from .gs_archive import GroundStateArchive
    if (not isinstance(expected, str) or len(expected) != 64
            or any(char not in '0123456789abcdef' for char in expected)):
        raise InputError('exact saved GS manifest SHA256 required')
    root = Path(directory).expanduser()
    if archive_format == 'external':
        from .external_gs import MANIFEST, SCHEMA, inspect_ground_state
        from ._external_records import require_match
        report = inspect_ground_state(root, expected)
        require_match(report['files'])
        return {'directory': report['directory'], 'schema': SCHEMA,
                'manifest_name': MANIFEST, 'manifest_sha256': expected,
                'validated_at_recording': True,
                'reported_convergence': report['metadata']['convergence']['status']}
    manifest_name = 'manifest.json' if archive_format == 'gs2' else 'ground-state.json'
    manifest = root / manifest_name
    if research._digest(manifest.read_bytes()) != expected:
        raise InputError('saved GS manifest differs')
    if archive_format == 'gs2':
        archive = GroundStateArchive.open(root)
        schema = archive.schema
    else:
        from .dft import GroundStateResult
        archive = GroundStateResult.open(root)
        if not archive.restart_saved:
            raise InputError('GS restart files were not saved')
        schema = 'salmonpy.gs/1'
    if research._digest(manifest.read_bytes()) != expected:
        raise InputError('GS manifest changed during verification')
    return {
        'directory': str(archive.directory),
        'schema': schema,
        'manifest_name': manifest_name,
        'manifest_sha256': expected,
        'validated_at_recording': True,
    }


def _diagnostics(path, expected):
    if path is None and expected is None:
        return {'status': 'missing', 'error': 'SCF diagnostics record not supplied',
                'missing': ['residuals', 'residual_plot'], 'record': None}
    from .research_report import _evidence
    try:
        source, record = _evidence(path, expected)
    except (InputError, OSError, TypeError) as error:
        return {'status': 'failed', 'error': str(error),
                'missing': ['residuals', 'residual_plot'], 'record': None}
    return {
        'status': 'failed' if record['outcome'] == 'failed' else 'available',
        'error': record['results'].get('diagnostic_error') if record['outcome'] == 'failed' else None,
        'missing': [key for key in ('residuals', 'residual_plot') if key not in record['artifacts']],
        'record': {
            'path': str(source),
            'manifest_sha256': expected,
            'artifacts': record['artifacts'],
            'convergence': record['convergence'],
        },
    }


def record_completion(directory, *, proposal_id, proposal_sha256, request_id,
                      converged, archive=None, archive_sha256=None, save_error=None,
                      diagnostics_record=None, diagnostics_sha256=None, archive_format='gs2', retry_id=None, _owner=None):
    """Record supplied GS completion plus verified saved bytes, never execute SCF.

    Even converged=True with a valid archive stops for adoption. Archive checking
    verifies storage, not SCF convergence or scientific validity. A save error
    takes precedence over an old/partial archive still present on disk. This does
    not retry saving live state or turn planning reservations into observed runs.
    """
    if archive_format not in ('gs2', 'dft-result', 'external'):
        raise InputError('explicit gs2, dft-result or external storage format required')
    if type(converged) is not bool:
        raise InputError('converged must be the explicitly supplied boolean result')
    if save_error is not None and not research._text(save_error):
        raise InputError('save_error must describe the failure')
    if archive is None and save_error is None:
        raise InputError('supply a saved GS archive or an explicit save failure')
    root = Path(directory).expanduser().resolve(strict=True)
    _record_scope(root, research._load(root), proposal_id, proposal_sha256, request_id)
    saved = None
    error = save_error
    if error is None:
        try:
            saved = _saved_archive(archive, archive_sha256, archive_format)
            if archive_format == 'external' and saved['reported_convergence'] != ('converged' if converged else 'unconverged'):
                saved = None
                raise InputError('external GS convergence observation differs from completion claim')
        except (InputError, OSError, TypeError) as failure:
            error = str(failure)
    diagnostics = _diagnostics(diagnostics_record, diagnostics_sha256)
    return _publish_completion(
        root, proposal_id, proposal_sha256, request_id, converged,
        archive_format, saved, error, diagnostics, retry_id=retry_id, owner=_owner,
    )


def _check_retry(record, request_id, retry_id, owner=None):
    decisions = record.get('gs_save_decisions', {}).get(record.get('gs_completion_latest', {}).get(request_id), [])
    pending = decisions and decisions[-1]['decision'] == 'retry-save'
    if pending:
        if not research._text(retry_id) or retry_id != decisions[-1].get('retry_id'):
            raise InputError('current GS retry ID required; request retry-save again if missing')
        claim = record.get('gs_retry_writes', {}).get(retry_id)
        if claim is not None and (claim['state'] != 'saving' or not owner
                                  or claim['owner_sha256'] != research._digest(owner.encode())):
            raise InputError('GS retry already claimed: ' + claim['state'])
        if owner is not None and claim is None:
            raise InputError('GS retry ownership lost')
    elif retry_id is not None:
        raise InputError('no matching pending GS retry')


@contextmanager
def _retry_write(root, proposal_id, proposal_sha256, request_id, retry_id, target):
    """Share a liveness lock with other writers, never hold the ledger lock across MPI."""
    if retry_id is None:
        yield None
        return
    with _writer_guard(root, recovery=False):
        with _claim_write(root, proposal_id, proposal_sha256, request_id, retry_id, target) as owner:
            yield owner


@contextmanager
def _writer_guard(root, *, recovery):
    import fcntl
    # A single project-wide file keeps inode use bounded. Never wait under the ledger lock.
    # Status and recovery must never recreate a missing guard.
    with (root / '.gs-writers.lock').open('rb' if recovery else 'a+b') as guard:
        try:
            # Writers may briefly wait for a status probe before taking the ledger lock.
            mode = (fcntl.LOCK_EX | fcntl.LOCK_NB) if recovery else fcntl.LOCK_SH
            fcntl.flock(guard.fileno(), mode)
        except BlockingIOError as error:
            raise InputError('GS writer or recovery still active in this project') from error
        yield


@contextmanager
def _claim_write(root, proposal_id, proposal_sha256, request_id, retry_id, target):
    owner = uuid.uuid4().hex
    with research._locked(root) as (root, project):
        record = _scope(root, project, proposal_id, proposal_sha256, request_id)
        _check_retry(record, request_id, retry_id)
        record.setdefault('gs_retry_writes', {})[retry_id] = dict(
            owner_sha256=research._digest(owner.encode()), state='saving', request_id=request_id, target=str(target))
        project['generation'] += 1
        research._save(root, project)
    try:
        yield owner
    except BaseException:
        # Do not overwrite a committed outcome after a lost acknowledgement.
        with research._locked(root) as (root, project):
            record = _scope(root, project, proposal_id, proposal_sha256, request_id)
            claim = record['gs_retry_writes'][retry_id]
            if claim['owner_sha256'] == research._digest(owner.encode()) and claim['state'] == 'saving':
                claim['state'] = 'unknown'
                project['generation'] += 1
                research._save(root, project)
        raise


def _publish_completion(root, proposal_id, proposal_sha256, request_id,
                        converged, archive_format, saved, error, diagnostics, retry_id=None, owner=None):
    """Publish validated storage evidence; never grant adoption or execution."""
    value = {
        'mode': 'adapter_supplied_gs_completion',
        'storage_format': archive_format,
        'proposal_id': proposal_id,
        'proposal_sha256': proposal_sha256,
        'request_id': request_id,
        'computation_observation_verified': False,
        'converged': converged,
        'save_status': 'completed' if saved is not None else 'failed',
        'saved_gs': saved,
        'save_error': error,
        'diagnostics_status': diagnostics['status'],
        'diagnostics_error': diagnostics['error'],
        'diagnostics': diagnostics['record'],
        'missing_diagnostics': diagnostics['missing'],
        'diagnostic_rendering_verified': False,
        'conditions_correspondence_verified': False,
        'state': 'gs_adoption_pending' if saved is not None else 'gs_save_failed',
        'human_adopted': False,
        'response_authorized': False,
        'execution_authorized': False,
        'solver_started': False,
    }
    with research._locked(root) as (root, project):
        record = _scope(root, project, proposal_id, proposal_sha256, request_id)
        if saved is not None:
            manifest = Path(saved['directory']) / saved['manifest_name']
            if research._digest(manifest.read_bytes()) != saved['manifest_sha256']:
                raise InputError('GS manifest changed before completion publication')
        value['project_id'] = project['project_id']
        if retry_id is not None:
            value['retry_id'] = retry_id
        identifier = research._json_digest(value)
        value['id'] = identifier
        history = record.setdefault('gs_completions', {})
        latest = record.setdefault('gs_completion_latest', {})
        if not isinstance(history, dict) or not isinstance(latest, dict):
            raise InputError('invalid GS completion record')
        if identifier in history:
            if history[identifier] != value:
                raise InputError('GS completion checksum differs')
            if identifier in record.get('gs_exclusions', {}):
                return dict(value, state='excluded', recorded_state=value['state'],
                            replayed=True, excluded=True, eligible_for_adoption=False)
        else:
            # Exact replays above are always inert, including old successes.
            _check_retry(record, request_id, retry_id, owner)
            if owner is not None:
                record['gs_retry_writes'][retry_id].update(
                    state=value['save_status'], completion_id=identifier)
            history[identifier] = value
            latest[request_id] = identifier
            if project.get('latest') == proposal_id:
                project['state'] = value['state']
            project['generation'] += 1
            research._save(root, project)
        return research._json_copy(value)


def resolution_prefix(project, completion_id, decision):
    thread = research._conversation_digest()
    if not thread:
        return None
    scope = [project['project_id'], project['generation'], completion_id, decision, thread]
    return 'RESOLVE ' + decision + ' ' + research._json_digest(scope)[:24] + ' '


def interruption_prefix(root, project, completion_id, retry_id, claim):
    try:
        with _writer_guard(root, recovery=True):
            return _interruption_reply(project, completion_id, retry_id, claim)
    except (InputError, OSError, ImportError):
        return None


def _interruption_reply(project, completion_id, retry_id, claim):
    thread = research._conversation_digest()
    if not thread:
        return None
    # Reject codes produced by versions which issued them while writers were active.
    scope = ['interruption-v2', project['project_id'], project['generation'], completion_id, retry_id,
             claim['owner_sha256'], claim['target'], thread]
    return 'WRITER-STOPPED TARGET-CHECKED ' + research._json_digest(scope)[:24] + ' '


def resolve_interrupted(directory, *, proposal_id, proposal_sha256, request_id, completion_id,
                        retry_id, reason, reply):
    """Record a user-reported interruption. Never clear ownership or retry automatically."""
    with research._locked(directory) as (root, project):
        record = _scope(root, project, proposal_id, proposal_sha256, request_id)
        failure = completion_status(root, proposal_id=proposal_id, proposal_sha256=proposal_sha256,
                                    request_id=request_id, completion_id=completion_id)
        decisions = record.get('gs_save_decisions', {}).get(completion_id, [])
        claim = record.get('gs_retry_writes', {}).get(retry_id)
        if (failure['state'] != 'gs_save_failed' or record['gs_completion_latest'][request_id] != completion_id
                or not decisions or decisions[-1]['decision'] != 'retry-save'
                or decisions[-1].get('retry_id') != retry_id or not claim
                or claim['request_id'] != request_id or claim['state'] != 'saving'):
            raise InputError('current interrupted GS retry required')
        with _writer_guard(root, recovery=True):
            prefix = _interruption_reply(project, completion_id, retry_id, claim)
            if (not prefix or not research._text(reason) or reason != reason.strip()
                    or len(reason.splitlines()) != 1 or reply != prefix + reason):
                raise InputError('explicit chat confirmation of writer exit and target inspection required')
            event = dict(completion_id=completion_id, retry_id=retry_id, request_id=request_id,
                         proposal_id=proposal_id, proposal_sha256=proposal_sha256, target=claim['target'],
                         reason=reason, reply=reply, conversation_sha256=research._conversation_digest(),
                         state='unknown', source='transcribed_chat_reply', human_identity_verified=False,
                         execution_authorized=False, human_adopted=False)
            claim.update(state='unknown', interruption=event)
            _invalidate_review(root, project)
            return event


def exclude_unavailable(directory, *, proposal_id, proposal_sha256, request_id,
                        completion_id, reason, reply):
    """Keep the original evidence and budget. Only close this review obligation."""
    from .research_gs_review import _packet, UnavailableEvidence
    with research._locked(directory) as (root, project):
        record = _scope(root, project, proposal_id, proposal_sha256, request_id)
        prefix = resolution_prefix(project, completion_id, 'exclude')
        if (not prefix or not research._text(reason) or reason != reason.strip()
                or len(reason.splitlines()) != 1 or reply != prefix + reason):
            raise InputError('exact chat reply and reason required to exclude this GS')
        binding = dict(proposal_id=proposal_id, proposal_sha256=proposal_sha256,
                       request_id=request_id, completion_id=completion_id)
        try:
            _packet(root, project, binding)
        except UnavailableEvidence as error:
            evidence_error = str(error)
        else:
            raise InputError('verifiable GS cannot be excluded')
        item = dict(binding, decision='exclude', reason=reason, reply=reply,
                    evidence_error=evidence_error, source='transcribed_chat_reply',
                    conversation_sha256=research._conversation_digest(),
                    human_identity_verified=False, human_adopted=False, execution_authorized=False)
        record.setdefault('gs_exclusions', {})[completion_id] = item
        _invalidate_review(root, project)
        return item


def _invalidate_review(root, project):
    project['displayed'] = project['presentation'] = None
    project['chat_display'] = dict(id=uuid.uuid4().hex, thread=None)
    project['generation'] += 1
    research._save(root, project)


def resolve_save_failure(directory, *, proposal_id, proposal_sha256, request_id,
                         completion_id, decision, reason, reply=None):
    """Record a user's disposition only. Never save, delete, adopt or run anything."""
    if decision not in ('retry-save', 'discard', 'stop') or not research._text(reason):
        raise InputError('explicit GS save decision and reason required')
    with research._locked(directory) as (root, project):
        record = _scope(root, project, proposal_id, proposal_sha256, request_id)
        failure = record.get('gs_completions', {}).get(completion_id)
        if (record.get('gs_completion_latest', {}).get(request_id) != completion_id
                or not failure or failure.get('state') != 'gs_save_failed'
                or failure.get('request_id') != request_id
                or failure.get('proposal_id') != proposal_id
                or failure.get('proposal_sha256') != proposal_sha256
                or failure.get('project_id') != project['project_id']
                or failure.get('id') != completion_id
                or research._json_digest({k: v for k, v in failure.items()
                                                if k != 'id'}) != completion_id):
            raise InputError('latest matching GS save failure required')
        history = record.setdefault('gs_save_decisions', {}).setdefault(completion_id, [])
        item = dict(proposal_id=proposal_id, proposal_sha256=proposal_sha256,
                    request_id=request_id, completion_id=completion_id, decision=decision,
                    reason=reason, human_adopted=False, execution_authorized=False)
        prefix = resolution_prefix(project, completion_id, decision)
        if not prefix or len(reason.splitlines()) != 1 or reason != reason.strip():
            raise InputError('stable conversation and a single-line GS decision reason required')
        item.update(conversation_sha256=research._conversation_digest(), reply=reply,
                    source='transcribed_chat_reply', human_identity_verified=False)
        if decision == 'retry-save' and research._text(reply):
            item['retry_id'] = research._json_digest(item)
        if reply and history and history[-1] == item:
            return item
        if history and record.get('gs_retry_writes', {}).get(
                history[-1].get('retry_id'), {}).get('state') == 'saving':
            raise InputError('GS retry save in progress; cannot change decision')
        if history and history[-1]['decision'] != 'retry-save':
            raise InputError('GS failure already closed')
        if reply != prefix + reason:
            raise InputError('exact chat reply for this GS failure, decision and reason required')
        history.append(item)
        # A closed failure cannot silently unlock a previously reviewed launch.
        _invalidate_review(root, project)
        return item


def completion_status(directory, *, proposal_id, proposal_sha256, request_id, completion_id=None):
    """Read a specific completion or the latest by default; does not rescan GS arrays or establish adoption."""
    root = Path(directory).expanduser().resolve(strict=True)
    project = research._load(root)
    record = _scope(root, project, proposal_id, proposal_sha256, request_id)
    try:
        identifier = record['gs_completion_latest'][request_id] if completion_id is None else completion_id
        value = record['gs_completions'][identifier]
        unsigned = {key: item for key, item in value.items() if key != 'id'}
        if (identifier != research._json_digest(unsigned)
                or value['id'] != identifier or value['request_id'] != request_id
                or value['project_id'] != project['project_id']
                or value['proposal_id'] != proposal_id
                or value['proposal_sha256'] != proposal_sha256
                or value['human_adopted'] is not False
                or value['response_authorized'] is not False):
            raise InputError('GS completion binding or checksum differs')
    except (KeyError, TypeError) as error:
        raise InputError('GS completion record is unavailable') from error
    result = research._json_copy(value)
    result['read_only'] = not research._same_folder(project['identity'], root)
    if identifier in record.get('gs_exclusions', {}):
        result.update(state='excluded', recorded_state=value['state'], excluded=True,
                      eligible_for_adoption=False, exclusion=record['gs_exclusions'][identifier])
    result['archive_revalidated_on_read'] = False
    return result


def require_adopted_gs(directory, *, proposal_id, proposal_sha256, request_id):
    """Refuse response entry until independent GS adoption is implemented.

    No supplied approval flags, convergence result, TTY declaration or unverified
    host candidate can enable a response; this helper invokes no backend.
    """
    status = completion_status(directory, proposal_id=proposal_id,
                               proposal_sha256=proposal_sha256, request_id=request_id)
    if status['save_status'] != 'completed':
        raise InputError('GS save incomplete; human adoption and response are unavailable')
    raise InputError('verified human GS adoption and response launch are not connected')


def record_dft_result(directory, result, *, output_directory, material_id,
                      proposal_id, proposal_sha256, request_id, retry_id=None):
    """Collect a completed DFT.run result or its SCFReviewRequired pause.

    This never invokes DFT.run, continues SCF, converts restart arrays or starts
    TDDFT. It uses the existing result/report readers and retains the source GS.
    NativeGSState ownership and native-scf-disk saves use the separate
    collective record_native_state entry. A corrupt/missing save is recorded as failed.
    """
    from .dft import GroundStateResult
    from .errors import SCFReviewRequired
    from .outputs import save_research_record
    if isinstance(result, SCFReviewRequired):
        result = result.result
    if not isinstance(result, GroundStateResult):
        raise InputError('completed DFT.run GroundStateResult or its review pause required')
    if not research._text(material_id):
        raise InputError('material_id is required')
    root = Path(directory).expanduser().resolve(strict=True)
    record = _record_scope(root, research._load(root), proposal_id, proposal_sha256, request_id)
    _check_retry(record, request_id, retry_id)
    source = Path(result.directory).expanduser().resolve()
    target = Path(output_directory).expanduser().resolve()
    if target == source or source in target.parents:
        raise InputError('completion diagnostics must be outside the saved GS')
    if retry_id is not None and target.exists():
        raise InputError('diagnostics output already exists')
    with _retry_write(root, proposal_id, proposal_sha256, request_id, retry_id, target) as owner:
        target.mkdir(parents=True, exist_ok=False)
        try:
            data = result.research_record_data(report_directory=target / 'residuals')
        except Exception as error:
            try:
                data = result.research_record_data()
            except Exception:
                data = {
                    'conditions': {},
                    'results': {},
                    'convergence': {'status': 'not-available'},
                    'cost': {},
                    'artifacts': {},
                    'outcome': 'failed',
                }
            data['results']['diagnostic_error'] = str(error)
            data['outcome'] = 'failed'
        artifacts = data['artifacts']
        for old, new in (('residual_history', 'residuals'), ('residual_figure', 'residual_plot')):
            if old in artifacts:
                artifacts[new] = artifacts.pop(old)
        diagnostic_record = target / 'research-record.json'
        save_research_record(diagnostic_record, material={'id': material_id}, **data)
        manifest = source / 'ground-state.json'
        save_error = None if result.restart_saved else 'DFT result has no saved GS restart arrays'
        manifest_sha256 = None
        try:
            manifest_sha256 = research._digest(manifest.read_bytes())
        except OSError as error:
            save_error = str(error)
        return record_completion(
            directory, proposal_id=proposal_id, proposal_sha256=proposal_sha256,
            request_id=request_id, retry_id=retry_id, _owner=owner, converged=result.converged,
            archive=source, archive_sha256=manifest_sha256, save_error=save_error,
            diagnostics_record=diagnostic_record,
            diagnostics_sha256=research._digest(diagnostic_record.read_bytes()),
            archive_format='dft-result',
        )


def record_saved_result(directory, result_directory, *, output_directory, material_id,
                        proposal_id, proposal_sha256, request_id, retry_id=None):
    """Record a DFT.run result directory saved by a finished, separate process.

    This is the file-based counterpart of record_dft_result for launches outside
    this Python process. A verifiable result goes through record_dft_result. A
    result whose saved files fail verification is recorded as a save failure
    using the convergence flag stored in its own manifest; it is never rerun,
    repaired or converted. Without a readable manifest nothing is recorded.
    """
    from .dft import GroundStateResult
    source = Path(result_directory).expanduser().resolve()
    try:
        result = GroundStateResult.open(source)
    except (InputError, OSError, ValueError, KeyError, TypeError):
        result = None
    if result is not None:
        return record_dft_result(
            directory, result, output_directory=output_directory, material_id=material_id,
            proposal_id=proposal_id, proposal_sha256=proposal_sha256, request_id=request_id, retry_id=retry_id,
        )
    manifest = source / 'ground-state.json'
    try:
        raw = manifest.read_bytes()
        stored = json.loads(raw.decode('utf-8'))
    except (OSError, UnicodeError, ValueError) as error:
        raise InputError('GS result manifest is unreadable; record an explicit save failure instead') from error
    converged = stored.get('converged') if isinstance(stored, dict) else None
    if type(converged) is not bool:
        raise InputError('GS result manifest has no convergence flag; record an explicit save failure instead')
    return record_completion(
        directory, proposal_id=proposal_id, proposal_sha256=proposal_sha256,
        request_id=request_id, retry_id=retry_id, converged=converged, archive=source,
        archive_sha256=research._digest(raw), archive_format='dft-result',
    )


def record_native_state(directory, state, *, output_directory,
                         proposal_id, proposal_sha256, request_id, retry_id=None):
    """Collectively save an already computed retained GS and stop for review.

    All owning solver ranks call this with matching arguments. Only rank zero
    writes the research record and returns it; workers return None. The state and
    caller communicator remain owned by the caller, also on IO failure. No SCF,
    response, GS/2 conversion or automatic retry is performed.
    """
    from ._research_native_gs import record_native_state as record
    return record(
        directory, state, output_directory=output_directory,
        proposal_id=proposal_id, proposal_sha256=proposal_sha256, request_id=request_id, retry_id=retry_id,
    )


def _legacy_hse_restart(saved, spec, groups, material):
    """Reconstruct the three native restart digests from reviewed GS/2 arrays."""
    import hashlib
    import struct
    import numpy as np
    from .gs_archive import GroundStateArchive
    from . import _hse_geometry as geom, _hse_assets as assets

    archive = GroundStateArchive.open(saved['directory'])
    meta = archive.metadata
    origin = meta.get('provenance', {})
    root = spec.bundle
    system, pseudo = groups['system'], groups['pseudo']
    grid = geom.preflight(root, groups)
    assets.preflight(root, groups, None, grid, 1)
    cell = np.diag(geom._numeric(system, 'al', 3))
    atoms = archive.array('atomic_numbers')
    nk, nb = meta['n_kpoints'], meta['n_bands']
    mesh, _, _ = assets._mesh(groups, None)
    if (not research._text(material) or origin.get('material_id') != material
            or origin.get('schema') != 'salmonpy.retained-gs-export/1'
            or origin.get('converged') is not True or meta['xc'] != 'hse06'
            or meta['spin'] != 'unpolarized' or meta['boundary'] != 'periodic'
            or geom._string(system, 'yn_symmetry', 'n') != 'n'
            or geom._string(groups['control'], 'directory_read_data', '') not in
            ('./data_for_restart/', 'data_for_restart/', './data_for_restart', 'data_for_restart')
            or any(np.any(geom._numeric(system, 'al_vec' + str(i), 3)) for i in (1, 2, 3))
            or not np.array_equal(cell, archive.array('cell_bohr'))
            or tuple(grid[::-1]) != tuple(meta['grid_zyx'])
            or int(geom._numeric(system, 'natom', integer=True)[0]) != len(atoms)
            or int(geom._numeric(system, 'nelem', integer=True)[0]) != 1
            or int(geom._numeric(system, 'nstate', integer=True)[0]) != nb
            or int(geom._numeric(system, 'nelec', integer=True)[0]) != meta['electrons']
            or np.any(geom._numeric(groups['kgrid'], 'dk_shift', 3))
            or int(np.prod(mesh)) != nk):
        raise InputError('legacy HSE GS model differs')
    positions, _ = geom._atoms(root, groups, cell, len(atoms), 1)
    k = (np.indices(tuple(mesh[::-1]))[::-1].reshape(3, -1).T + 0.5) / mesh - 0.5
    z = int(geom._numeric(pseudo, 'izatom', integer=True, array=True)[0])
    channel = int(geom._numeric(pseudo, 'lloc_ps', integer=True, array=True, default=-1)[0])
    pp = assets._path(root, assets._string_array(pseudo, 'file_pseudo', 1)[0])
    if (not np.allclose(positions, archive.array('fractional_positions'), rtol=0, atol=1e-14)
            or not np.array_equal(k, archive.array('kpoints'))
            or not np.all(archive.array('weights') == 1 / nk)
            or not np.all(atoms == z)
            or tuple(origin.get('local_channels', ())) != ({'atomic_number': z, 'local_channel': channel},)
            or len(meta['pseudopotentials']) != 1
            or research._pin_record(pp)['sha256'] != meta['pseudopotentials'][0]['sha256']):
        raise InputError('legacy HSE GS geometry, mesh or pseudopotential differs')

    def record(payload):
        size = struct.pack('=i', len(payload))
        return size + payload + size

    evidence = {}
    def bind(name, blocks):
        digest = hashlib.sha256()
        size = 0
        for block in blocks:
            digest.update(block)
            size += len(block)
        evidence['restart/' + name] = dict(sha256=digest.hexdigest(), size_bytes=size)

    bind('info.bin', (record(struct.pack('=i', n)) for n in (nk, nb, 0, 1, 0)))
    bind('occupation.bin', [record(archive.array('occupations').astype('=f8').tobytes())])
    bind('wfn.bin', (archive.wavefunctions(i).astype('=c16').tobytes() for i in range(nk)))
    return dict(artifacts=evidence)


def _check_mixed_source(key, spec, ref, pins, *, reference=False):
    from . import research_gs_review as review

    source = Path(ref['directory'])
    if not source.is_absolute():
        raise InputError('absolute GS project directory required')
    source = source.resolve(strict=True)
    project = research._load(source)
    scope = {k: ref[k] for k in ('proposal_id', 'proposal_sha256', 'request_id')}
    completion = completion_status(source, **scope)
    if (completion['id'] != ref['completion_id'] or completion['converged'] is not True
            or completion['state'] != 'gs_adoption_pending' or completion['read_only']
            or completion['saved_gs']['manifest_sha256'] != ref['manifest_sha256']):
        raise InputError('GS completion or archive differs')
    proposal = project['proposals'][scope['proposal_id']]['proposal']
    conditions = proposal['plan']['conditions']
    legacy = (key == 'hse-point' and not reference and isinstance(conditions, str)
              and completion['storage_format'] == 'gs2' and completion['diagnostics_status'] == 'missing'
              and completion['diagnostics'] is None and 'legacy_material_id' in ref)
    if not legacy and (not isinstance(conditions, dict) or conditions.get('material_id') != key):
        raise InputError('GS material ID differs')
    if key == 'hse-point':
        from .fast_hse import _input_text, _hybrid_assets
        gs = {} if legacy else conditions
        if gs.get('hse_role', 'primary') != ('reference' if reference else 'primary'):
            raise InputError('hse-point GS role differs')
        if str(spec.bundle / spec.input_file) not in pins:
            raise InputError('unpinned hse-point input')
        if not legacy and gs.get('xc') != 'hse06':
            raise InputError('hse-point requires a reviewed hse06 GS')
        groups, _ = _input_text((spec.bundle / spec.input_file).read_text(encoding='utf-8'))
        _hybrid_assets(spec.bundle, groups)
    if any(row['state'] in ('reserved', 'started', 'unknown') for row in project['attempts'].values()):
        raise InputError('unresolved GS attempt')
    if project['attempts'][scope['request_id']]['state'] != 'completed':
        raise InputError('GS attempt not completed')
    scope['completion_id'] = completion['id']
    status = review.declaration_status(source, **scope)
    if not status['current_gs_declaration']:
        raise InputError('no current GS adoption declaration')
    if not status['current_chat_declaration']:
        review._check_archive({'completion': completion})
    # Restart files are outputs, so bind them through the reviewed completion
    # evidence, not through inputs pinned before the GS job started.
    diagnostic = completion['diagnostics']
    if legacy:
        diagnostic = _legacy_hse_restart(completion['saved_gs'], spec, groups, ref['legacy_material_id'])
    elif not diagnostic or completion['diagnostics_status'] != 'available':
        raise InputError('reviewed restart evidence required')
    restart = spec.bundle / 'data_for_restart'
    required = {'info.bin', 'occupation.bin', 'wfn.bin'}
    reviewed = {name[8:] for name in diagnostic['artifacts'] if name.startswith('restart/')}
    for path in spec.bundle.rglob('*'):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise InputError('linked or non-regular bundle asset')
        if path.is_dir():
            continue
        pin = pins.get(str(path))
        if not pin:
            raise InputError('unpinned bundle asset: ' + path.name)
        if restart in path.parents:
            name = path.relative_to(restart).as_posix()
            evidence = diagnostic['artifacts'].get('restart/' + name)
            if (not evidence or not pin['bytes'] or pin['sha256'] != evidence['sha256']
                    or pin['bytes'] != evidence['size_bytes']):
                raise InputError('unbound GS restart file: ' + name)
            required.discard(name)
            reviewed.discard(name)
    if required or reviewed or str(spec.bundle / spec.input_file) not in pins:
        raise InputError('missing restart files or RT input')
    if research._load(source)['generation'] != project['generation']:
        raise InputError('GS project changed during verification')
    return {k: status[k] for k in ('chat_declaration_id', 'declaration_id') if k in status}


def _mixed_stages(plan, conditions):
    inventory = {'layout', 'tddft_ids', 'tddft_gs', 'tddft_catalog',
                 'hse_bundle', 'hse_reference_bundle', 'hse_reference_gs'}
    if inventory.intersection(plan):
        raise InputError('put the mixed inventory in conditions')
    if 'launch_argv' in conditions:
        raise InputError('put launch_argv at proposal level')
    scopes = [plan, conditions]
    for parent in (plan, conditions):
        rows = parent.get('case_parameters', [])
        if not isinstance(rows, (dict, list)):
            raise InputError('invalid mixed case parameters')
        for case in (rows.values() if isinstance(rows, dict) else rows):
            if not isinstance(case, dict) or not isinstance(case.get('conditions', {}), dict):
                raise InputError('invalid mixed case')
            for scope in (case, case.get('conditions', {})):
                if inventory.intersection(scope) or 'launch_argv' in scope:
                    raise InputError('separate proposals required for different mixed inventories')
                scopes.append(scope)
    return {stage.strip().lower() for scope in scopes
            for stage in [scope.get('stage', ''), *scope.get('stages', [])]}


def _mixed_hse_launch(conditions, cli, options, argv, native, selected):
    bundle = options.get('--hse-bundle', cli.get('hse_bundle'))
    reference = options.get('--hse-reference-bundle', cli.get('hse_reference_bundle'))
    symmetry = options.get('--hse-symmetry', cli.get('hse_symmetry', False))
    if not selected:
        if (bundle is not None or reference is not None or symmetry
                or any(k in conditions for k in ('hse_bundle', 'hse_reference_bundle', 'hse_reference_gs'))):
            raise InputError('HSE evidence or launch without hse-point')
        return
    if conditions.get('layout') is None:
        raise InputError('hse-point requires explicit layers')
    if native is not None:
        if not options.get('--fast-hse-build', cli.get('fast_hse_build')):
            raise InputError('hse-point requires --fast-hse-build')
        if bundle is None:
            positional = argv[native + 1:]
            if len(positional) < 4 or any(x.startswith('-') for x in positional[:4]):
                raise InputError('use explicit --hse-bundle for ambiguous positional inputs')
            bundle = positional[2]
    if bundle is None and not argv:
        bundle = conditions.get('hse_bundle')
    if not bundle or not Path(bundle).is_absolute() or Path(bundle).resolve() != Path(conditions['hse_bundle']).resolve():
        raise InputError('hse-point launch bundle differs')
    if type(symmetry) is not bool or symmetry != (reference is not None):
        raise InputError('HSE symmetry requires a separate reference bundle')
    if symmetry != ('hse_reference_gs' in conditions) or symmetry != ('hse_reference_bundle' in conditions):
        raise InputError('HSE reference GS evidence differs from launch')
    if symmetry:
        if native is not None and not options.get('--fast-hse-mpi-build', cli.get('fast_hse_mpi_build')):
            raise InputError('HSE symmetry requires the MPI build')
        if (not Path(reference).is_absolute() or Path(reference).resolve() == Path(bundle).resolve()
                or Path(reference).resolve() != Path(conditions['hse_reference_bundle']).resolve()):
            raise InputError('HSE reference bundle differs or aliases hse-point')


def _mixed_launches(entry, data, keys, pins, specs):
    """Compare every declared launch with the same frozen mixed inventory."""
    plan = entry['plan']
    conditions = plan['conditions']
    layout = conditions.get('layout')
    catalog = conditions.get('tddft_catalog')
    cli = data.get('parameters', {}).get('cli', {})
    flags = ('--input', '--layers', '--tddft-materials', '--hse-bundle', '--hse-reference-bundle',
             '--fast-hse-build', '--fast-hse-mpi-build', '--hse-symmetry')
    research._check_launch_argv(plan)
    commands = [argv for kinds in plan.get('launch_argv', {}).values() for argv in kinds.values()]
    # JSON defaults are also effective when the human supplies the command later.
    for argv in commands or [[]]:
        native = next((i for i, arg in enumerate(argv)
                       if arg == 'salmonpy.examples.mpi_mixed_native'
                       or Path(arg).name == 'mpi_mixed_native.py'), None)
        options = {}
        start = native + 1 if native is not None else 0
        for i in range(start, len(argv)):
            arg = argv[i]
            if arg == '--':
                continue
            flag, sep, value = arg.partition('=')
            if not flag.startswith('--'):
                continue
            if flag not in flags:
                if any(full.startswith(flag) for full in flags):
                    raise InputError('spell mixed input options in full')
                continue
            if flag == '--hse-symmetry':
                if sep or flag in options:
                    raise InputError('invalid HSE symmetry option')
                options[flag] = True
                continue
            if flag in options or (not sep and i + 1 == len(argv)):
                raise InputError('duplicate or missing mixed option: ' + flag)
            options[flag] = value if sep else argv[i + 1]
        _mixed_hse_launch(conditions, cli, options, argv, native, 'hse-point' in specs)
        if not keys and '--tddft-materials' in options:
            raise InputError('launch catalog differs from empty TDDFT inventory')
        if native is not None and data.get('example') != 'mpi_mixed_native':
            raise InputError('mixed driver requires a reviewed mpi_mixed_native input')
        if '--input' in options:
            path = Path(options['--input'])
            if not path.is_absolute() or research._digest(path.read_bytes()) != entry['snapshots'].get('input.json'):
                raise InputError('launch input differs from proposal snapshot')
        elif native is not None:
            from .examples._inputs import read_example
            if research._bytes(data) != research._bytes(read_example('mpi_mixed_native')):
                raise InputError('default mixed input differs from proposal snapshot')
        layers = options.get('--layers', cli.get('layers'))
        materials = options.get('--tddft-materials', cli.get('tddft_materials'))
        if layers is not None:
            path = Path(layers)
            if (not path.is_absolute() or str(path.resolve()) not in pins or layout is None
                    or research._bytes(research._read(path)) != research._bytes(layout)):
                raise InputError('unbound or different launch layer layout')
        elif native is not None and layout is not None:
            raise InputError('mixed launch missing reviewed --layers')
        if materials is not None:
            path = Path(materials)
            if not keys or not catalog or not path.is_absolute() or path.resolve() != Path(catalog).resolve():
                raise InputError('launch catalog differs from reviewed TDDFT inventory')
            if native is not None and layers is None:
                raise InputError('mixed driver requires --layers with --tddft-materials')
        elif native is not None and keys:
            # Without a catalog the sample uses its positional BUNDLE and rt.inp.
            args = argv[native + 1:]
            if (keys != {'si-tddft'} or len(args) < 4 or any(x.startswith('-') for x in args[:4])
                    or not Path(args[2]).is_absolute() or Path(args[2]).resolve() != specs['si-tddft'].bundle
                    or specs['si-tddft'].input_file != 'rt.inp'):
                raise InputError('mixed launch bundle differs from reviewed TDDFT inventory')


def _mixed_errors(root, project, entry, *, declarations=None):
    """Fail closed on incomplete mixed inventories, without updating the GS projects."""
    from .examples._tddft_materials import MaterialInput, load_materials
    errors = []
    invalid = (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError)
    try:
        plan = entry['plan']
        conditions = plan['conditions']
        stages = _mixed_stages(plan, conditions)
        ids = conditions.get('tddft_ids', [])
        if (not isinstance(ids, list) or not all(research._text(k) for k in ids)
                or len(set(ids)) != len(ids)):
            raise InputError('unique TDDFT material IDs required')
        refs = conditions.get('tddft_gs', {})
        if not isinstance(refs, dict):
            raise InputError('tddft_gs must map material IDs to GS records')
        research._entry(root, project, entry['id'])
        data = (research._read(root / 'proposals' / entry['id'] / 'input.json')
                if 'input.json' in entry['snapshots'] else {})
        layout = conditions.get('layout')
        if layout is not None:
            ld = {item['id'] for item in data['parameters']['field']['ld_materials']}
            if 'hse-point' in ld:
                raise InputError('hse-point is reserved for fast HSE')
            keys = {layer['material_id'] for layer in layout['layers']} - ld - {None, 'sbe-point'}
        elif data.get('example') == 'mpi_mixed_native':
            keys = {'si-tddft'}
        else:
            if 'tddft_ids' not in conditions:
                raise InputError('explicit tddft_ids required without a layer layout')
            keys = set(ids)
        if 'tddft_ids' in conditions and set(ids) != keys:
            raise InputError('TDDFT IDs disagree with selected materials')
        if 'hse-point' not in keys and stages.intersection({'hse-point', 'fast_hse', 'fast-hse'}):
            raise InputError('fast HSE stage requires hse-point')
        if not keys and ('tddft_catalog' in conditions or any('tddft' in s for s in stages)):
            raise InputError('TDDFT requires a nonempty material inventory')
        if keys != set(refs):
            raise InputError('GS inventory differs for ' + ', '.join(sorted(keys ^ set(refs))))
        pins = {item['path']: item for item in entry.get('pins', [])}
        if research._pin_mismatches(entry):
            raise InputError('missing or changed pinned mixed input')
        standard = keys - {'hse-point'}
        specs = {}
        if standard or 'tddft_catalog' in conditions:
            catalog = Path(conditions['tddft_catalog'])
            if not catalog.is_absolute() or str(catalog.resolve()) not in pins:
                raise InputError('unbound TDDFT catalog')
            specs = load_materials(catalog)
            if set(specs) != standard:
                raise InputError('catalog and selected TDDFT material IDs differ')
        if 'hse-point' in keys:
            bundle = Path(conditions['hse_bundle'])
            if not bundle.is_absolute():
                raise InputError('absolute hse-point bundle required')
            if any(spec.bundle == bundle.resolve() for spec in specs.values()):
                raise InputError('hse-point aliases a standard TDDFT bundle')
            specs['hse-point'] = MaterialInput(bundle.resolve())
        _mixed_launches(entry, data, standard, pins, specs)
        checks = [(key, key, specs[key], refs[key]) for key in sorted(keys)]
        if 'hse_reference_gs' in conditions:
            reference = Path(conditions['hse_reference_bundle'])
            if not reference.is_absolute():
                raise InputError('absolute HSE reference bundle required')
            if any(spec.bundle == reference.resolve() for spec in specs.values()):
                raise InputError('HSE reference aliases a selected bundle')
            ref = conditions['hse_reference_gs']
            if ref['completion_id'] == refs['hse-point']['completion_id']:
                raise InputError('HSE reference requires independent adoption')
            checks.append(('hse-reference', 'hse-point', MaterialInput(reference.resolve()), ref))
        for label, key, spec, ref in checks:
            try:
                proof = _check_mixed_source(key, spec, ref, pins, reference=label != key)
                if declarations is not None:
                    declarations[label] = proof
            except invalid as exc:
                errors.append(f'{label}: {exc}')
    except invalid as exc:
        errors.append('mixed TDDFT GS: ' + str(exc))
    return errors


def _mixed_declarations(root, project, entry):
    declarations = {}
    failures = _mixed_errors(root, project, entry, declarations=declarations)
    if failures:
        raise InputError('; '.join(failures))
    return declarations


def check_mixed_launch(directory, *, proposal_id, proposal_sha256, request_id, ticket=None, publishing=None):
    """Read-only last check. Never creates a reservation or grants launch authority."""
    root = Path(directory).resolve(strict=True)
    with research._locked(root) as (_, project):
        return _check_locked(root, project, proposal_id, proposal_sha256, request_id, ticket, publishing)


def _check_locked(root, project, proposal_id, proposal_sha256, request_id, ticket=None, publishing=None, *, batch=False, direct_handoff=False):
    """Shared reservation gate. Only mixed workflows expose a direct launch."""
    mixed = project['task_id'] == 'research_mixed_workflow'
    row = project['attempts'].get(request_id)
    slurm = project.get('slurm_submissions', {}).get(request_id)
    if (not research._same_folder(project['identity'], root)
            or (not mixed and not batch) or project['latest'] != proposal_id
            or (batch and ticket is None and slurm is None)
            or (ticket is not None and ticket['task_id'] != project['task_id'])
            or not row or row.get('legacy_conflict')
            or row['proposal_id'] != proposal_id or row['proposal_sha256'] != proposal_sha256
            or (ticket is None and not row.get('confirmation_id'))):
        raise InputError('current confirmed mixed reservation required')
    if ticket is not None or slurm is not None:
        from .research_scheduler import _check_batch_start
        _check_batch_start(project, request_id, ticket=ticket, slurm=slurm, publishing=publishing)
    elif 'scheduler' in row:
        raise InputError('scheduler-bound request requires scheduler preflight')
    elif row['state'] != 'reserved':
        raise InputError('current confirmed mixed reservation required')
    else:
        from .research_attempts import _check_scheduler_disputes
        _check_scheduler_disputes(project, row)
    entry = project['proposals'][proposal_id]['proposal']
    research_attempts._recheck_scope(root, project, row)
    # The generic counter protocol permits anonymous, non-executing trials.
    from .local_mpi import plan_resources
    scheduled = slurm is not None or (ticket is not None and publishing and publishing.get('job_id'))
    resources = plan_resources(entry['plan'], handoff=True, batch=bool(scheduled))
    notes = (resources or {}).get('warnings', [])
    if notes and (batch or direct_handoff):
        row['resource_warnings'] = notes
        research_attempts._seal(project)
        for note in notes:
            print('SALMONpy warning:', note['message'], file=sys.stderr)
    if ticket is not None and not row.get('confirmation_id'):
        research_attempts._check_resume(project, row)
        # Existing planning-only counter trials can have no electronic materials.
        if (ticket['execution_authorized'] is not False
                or (mixed and _mixed_declarations(root, project, entry))):
            raise InputError('confirmed mixed reservation required for TDDFT')
        return dict(request_id=request_id, kind=row['kind'], mixed_gs_checked=mixed, **({'warnings': notes} if notes else {}))
    # Only a bound batch preflight may recover the digest on a node without host metadata.
    thread = row.get('mixed_thread_sha256' if mixed else 'conversation_sha256')
    current = research._conversation_digest()
    if thread and current != thread and (current or not (ticket or slurm) or research._claude_host()):
        raise InputError('launch conversation changed')
    token = research._batch_conversation.set(thread if ticket or slurm else None)
    try:
        _verify_launch_review(root, project, row)
        if mixed and _mixed_declarations(root, project, entry) != row.get('mixed_declarations', {}):
            raise InputError('mixed GS adoption changed since reservation')
        if not direct_handoff:
            research_attempts._check_resume(project, row)
    finally:
        research._batch_conversation.reset(token)
    return dict(request_id=request_id, kind=row['kind'], mixed_gs_checked=mixed, **({'warnings': notes} if notes else {}))


def _verify_launch_review(root, project, row):
    packet = research._packet(root, project)
    if (packet['proposal_sha256'] != row['proposal_sha256']
            or packet['packet_sha256'] != (row.get('binding') or {}).get('packet_sha256')
            or not research._matches_display(project.get('displayed'), packet)):
        raise InputError('launch review packet changed')
    if research._confirmation_for_display(project, packet) != (row['confirmation_id'], row['confirmation_method']):
        method = 'terminal' if row['confirmation_method'] == 'terminal' else 'chat'
        raise InputError(f'{method} confirmation changed')


def launch_mixed(directory, *, proposal_id, proposal_sha256, request_id, argv):
    """Claim a single direct handoff. Keep uncertainty visible until reconciled."""
    with research._locked(directory) as (root, project):
        if request_id in project.get('slurm_submissions', {}):
            raise InputError('Slurm owns this request')
        _check_locked(root, project, proposal_id, proposal_sha256, request_id, direct_handoff=True)
        from .research_scheduler import _refresh_prior
        _refresh_prior(root, project, request_id)
        row = project['attempts'][request_id]
        plan = project['proposals'][proposal_id]['proposal']['plan']
        reviewed = plan.get('launch_argv', {}).get(row['case_id'], {}).get(row['kind'])
        if not research._valid_argv(reviewed) or argv != reviewed:
            raise InputError('exact reviewed mixed launch command required')
        if not row.get('human_launch') and (not row.get('conversation_sha256')
                                            or row['conversation_sha256'] != research._conversation_digest()):
            raise InputError('direct launch requires original conversation')
        summary = research.status(root)['summary']
        if research._review_blocked(summary) or not summary['current_confirmation']:
            raise InputError('resolve outstanding review before launch')
        _, planned, _ = research_attempts._project_plan(root, project, proposal_id, proposal_sha256)
        research_attempts._recheck_scope(root, project, row)
        research_attempts._check_resume(project, row)
        research_attempts._record_project_transition(project, planned, request_id, 'unknown',
                                                     'mixed exec handoff; verify actual start')
        project['generation'] += 1
        research._save(root, project)
        # Persist the claim before spawn. Only the lock holder that created
        # this claim can attest to the child. Never infer start on replay.
        write_error = None
        child = subprocess.Popen(reviewed)
        try:
            research_attempts._record_project_transition(
                project, planned, request_id, 'started',
                f'reviewed mixed command started, pid={child.pid}')
            project['generation'] += 1
            research._save(root, project)
        except (OSError, ValueError, InputError) as exc:
            # A live child must not be mistaken for a failed launch.
            print(f'mixed child pid={child.pid} started but ledger write uncertain, '
                  'do not relaunch', file=sys.stderr, flush=True)
            write_error = exc
    # Release the project lock before waiting. The exit code alone does
    # not establish that scientific output is complete.
    code = child.wait()
    if write_error is not None:
        raise write_error
    return code if code >= 0 else 128 - code
