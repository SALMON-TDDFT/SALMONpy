"""Bind unverified GS review to exact proposal, save and diagnostic evidence.

No host provenance is authenticated here. No candidate becomes adoption or
response permission, even when all supplied identifiers match.
"""
import json
from pathlib import Path

from . import research, research_gs, research_review
from .errors import InputError

_FIELDS = research_review._CONFIRMATION_FIELDS | {'completion_id'}


class UnavailableEvidence(InputError):
    """A valid completion whose review files cannot currently be verified."""


def _review_metadata(completion):
    saved = completion['saved_gs']
    manifest = Path(saved['directory']) / saved['manifest_name']
    data = manifest.read_bytes()
    if research._digest(data) != saved['manifest_sha256']:
        raise InputError('saved GS manifest changed since completion recording')
    diagnostic = completion['diagnostics']
    if diagnostic is not None:
        checked = research_gs._diagnostics(diagnostic['path'], diagnostic['manifest_sha256'])
        if (checked['status'] != completion['diagnostics_status']
                or checked['record'] != diagnostic):
            raise InputError('GS diagnostics changed or cannot be verified for review')
    observation_keys = ('info', 'energy_hartree', 'gs_status', 'convergence')
    if completion['storage_format'] == 'external':
        from ._external_records import load
        metadata = load(manifest, saved['manifest_sha256'])
        observation_keys += ('conditions', 'solver', 'version', 'material_id', 'runtime_manifest_sha256')
    else:
        metadata = research._read(manifest)
        if research._digest(manifest.read_bytes()) != saved['manifest_sha256']:
            raise InputError('saved GS manifest changed while reading review metadata')
    return metadata, observation_keys


def _packet(root, project, binding):
    record = research_gs._scope(root, project, binding['proposal_id'], binding['proposal_sha256'],
                                binding['request_id'])
    reserved = next(row['binding'] or {} for row in project['attempts'].values()
                    if row['proposal_id'] == binding['proposal_id'] and row['request_id'] == binding['request_id'])
    # Older reservations did not retain the original audit. Never infer it from a later inspection.
    proposal = {
        'proposal_id': binding['proposal_id'],
        'proposal_sha256': binding['proposal_sha256'],
        'audit_sha256': reserved.get('audit_sha256'),
        'packet_sha256': reserved.get('packet_sha256'),
    }
    completion = research_gs.completion_status(root, **binding)
    if completion['read_only']:
        raise InputError('copied research project is read-only')
    if completion['save_status'] != 'completed':
        raise InputError('GS save must be complete before preparing adoption review')
    if completion['id'] in record.get('gs_exclusions', {}):
        raise InputError('GS completion excluded from adoption')
    try:
        metadata, observation_keys = _review_metadata(completion)
    except (OSError, ValueError, InputError) as error:
        raise UnavailableEvidence(str(error)) from error
    value = {
        'mode': 'gs_adoption_review_packet',
        'project_id': project['project_id'],
        'request_id': binding['request_id'],
        'proposal': proposal,
        'completion': completion,
        'saved_observations': {key: metadata[key] for key in observation_keys if key in metadata},
        'archive_revalidated_on_read': False,
        'human_adopted': False,
        'response_authorized': False,
        'execution_authorized': False,
    }
    # V1 embedded the display-time proposal. Preserve that exact evidence
    # only for the same completion, without inferring a reservation-time audit.
    existing = project.get('gs_review_packets', {}).get(_review_key(project, binding))
    if (not reserved and existing is not None and 'plan' in existing['proposal']
            and existing['completion']['id'] == completion['id']):
        embedded = existing['proposal']
        reference = {'sha256': embedded.get('audit_sha256'),
                     'report': {'not_checked': embedded.get('not_checked')}}
        value['proposal'] = research._review_packet(project, record['proposal'], reference)
        value['packet_sha256'] = research._digest(research._bytes(value))
        if research._bytes(existing) != research._bytes(value):
            raise InputError('legacy GS review packet binding or checksum differs')
        return value
    value['packet_sha256'] = research._digest(research._bytes(value))
    return value


def _review_key(project, binding):
    # Preserve legacy keys for the first owner, isolate repeated IDs on other proposals.
    request = binding['request_id']
    packet = project.get('gs_review_packets', {}).get(request)
    identifier = binding.get('completion_id')
    if identifier is None:
        record = project['proposals'][binding['proposal_id']]
        identifier = record['gs_completion_latest'][request]
    if packet is None or (packet['proposal']['proposal_id'] == binding['proposal_id']
                          and packet['completion']['id'] == identifier):
        return request
    return research._digest(research._bytes(dict(binding, completion_id=identifier)))


def _current(root, project, binding):
    packet = _packet(root, project, binding)
    if project.get('gs_review_packets', {}).get(_review_key(project, binding)) != packet:
        raise InputError('current saved GS review packet has not been prepared')
    return packet


def prepare_review(directory, *, proposal_id, proposal_sha256, request_id, completion_id=None):
    """Return exact display data; no proof it was displayed or adopted.

    Rechecks the manifest and diagnostic artifacts, not all GS numerical files.
    Missing figures remain explicit. Does not change GS review state or launch.
    """
    binding = dict(proposal_id=proposal_id, proposal_sha256=proposal_sha256, request_id=request_id)
    if completion_id is not None:
        binding["completion_id"] = completion_id
    with research._locked(directory) as (root, project):
        packet = _packet(root, project, binding)
        packets = project.setdefault('gs_review_packets', {})
        key = _review_key(project, binding)
        if packets.get(key) != packet:
            packets[key] = packet
            project['generation'] += 1
            research._save(root, project)
        return json.loads(research._bytes(packet))


def record_presentation(directory, event, *, proposal_id, proposal_sha256, request_id):
    """Store a claimed complete display, never authenticate human rendering."""
    binding = dict(proposal_id=proposal_id, proposal_sha256=proposal_sha256, request_id=request_id)
    with research._locked(directory) as (root, project):
        packet = _current(root, project, binding)
        event = research_review._check_presentation(event, packet)
        value = research_review._envelope(event)
        key = _review_key(project, binding)
        presentations = project.setdefault('gs_review_presentations', {})
        history = project.setdefault('gs_review_display_history', [])
        for stored in history:
            older = research_review._unpack(stored)
            if research_review._key(older) == research_review._key(event):
                if stored != value or presentations.get(key) != value:
                    raise InputError('GS display cannot change scope or be replayed as latest')
                return json.loads(research._bytes(value))
        presentations[key] = value
        history.append(value)
        project['generation'] += 1
        research._save(root, project)
        return json.loads(research._bytes(value))


def _presentation(root, project, binding):
    packet = _current(root, project, binding)
    stored = project.get('gs_review_presentations', {}).get(_review_key(project, binding))
    if stored is None:
        raise InputError('GS review presentation record required')
    return research_review._check_presentation(research_review._unpack(stored), packet)


def _candidate(event, presentation):
    event = research_review._event(event, _FIELDS)
    packet = presentation['packet']
    if (event['host'] != presentation['host']
            or event['conversation_id'] != presentation['conversation_id']
            or event['reply_to'] != presentation['event_id']
            or event['event_id'] == event['reply_to']):
        raise InputError('GS candidate host, conversation or reply differs')
    if event['kind'] != 'adopt_gs' or event['origin'] != 'human':
        raise InputError('explicit GS adoption and claimed human origin required; not an execution confirmation')
    if (event['proposal_id'] != packet['proposal']['proposal_id']
            or event['completion_id'] != packet['completion']['id']
            or event['packet_sha256'] != packet['packet_sha256']):
        raise InputError('GS candidate proposal, completion or packet differs')
    phrase = 'ADOPT GS ' + packet['completion']['id'] + ' ' + packet['packet_sha256']
    if event['text'] != phrase:
        raise InputError('explicit saved-GS-bound adoption phrase required')
    return event


def _summary(matched):
    return {
        'mode': 'unverified_gs_adoption_review',
        'binding_matched': matched,
        'human_source_verified': False,
        'human_adopted': False,
        'response_authorized': False,
        'execution_authorized': False,
        'solver_started': False,
        'launch_blockers': ['human_source_not_verified', 'response_adapter_unavailable'],
    }


def record_candidate(directory, event, *, proposal_id, proposal_sha256, request_id):
    """Store an unverified exact-match candidate outside adoption/accept records."""
    binding = dict(proposal_id=proposal_id, proposal_sha256=proposal_sha256, request_id=request_id)
    with research._locked(directory) as (root, project):
        presentation = _presentation(root, project, binding)
        event = _candidate(event, presentation)
        value = research_review._envelope(event)
        history = project.setdefault('gs_review_candidates', [])
        for stored in history:
            older = research_review._unpack(stored)
            if research_review._key(older) == research_review._key(event):
                if stored != value:
                    raise InputError('GS candidate cannot change its recorded scope')
                return _summary(True)
        history.append(value)
        project['generation'] += 1
        research._save(root, project)
        return _summary(True)


def review_status(directory, *, proposal_id, proposal_sha256, request_id):
    """Read/recheck GS-specific review binding; no approval or numerical reread."""
    root = Path(directory).expanduser().resolve(strict=True)
    project = research._load(root)
    binding = dict(proposal_id=proposal_id, proposal_sha256=proposal_sha256, request_id=request_id)
    result = _summary(False)
    result['read_only'] = not research._same_folder(project['identity'], root)
    if result['read_only']:
        result['binding_error'] = 'copied research project is read-only'
        return result
    try:
        presentation = _presentation(root, project, binding)
        for stored in reversed(project.get('gs_review_candidates', [])):
            event = research_review._unpack(stored)
            if event['completion_id'] == presentation['packet']['completion']['id']:
                _candidate(event, presentation)
                result['binding_matched'] = True
                break
    except (InputError, OSError, TypeError, KeyError) as error:
        result['binding_error'] = str(error)
    return result


def _manual_event(packet, presentation):
    return {
        'kind': 'saved_gs_operator_declaration',
        'source': 'manual_operator_declaration',
        'project_id': packet['project_id'],
        'request_id': packet['request_id'],
        'proposal_id': packet['proposal']['proposal_id'],
        'proposal_sha256': packet['proposal']['proposal_sha256'],
        'completion_id': packet['completion']['id'],
        'packet_sha256': packet['packet_sha256'],
        'presentation_id': presentation['id'],
        'human_identity_verified': False,
        'host_tool_restrictions_verified': False,
        'human_adopted': False,
        'response_authorized': False,
        'execution_authorized': False,
    }


def _manual_declare(directory, *, proposal_id, proposal_sha256, request_id, completion_id=None):
    """CLI-only operator claim; AI must not call this on the human's behalf.

    TTY is not authentication: it is a usability guard. No text argument bypass,
    solver, human-provenance upgrade or execution permission is provided.
    """
    import sys
    import uuid
    research._refuse_agent_shell('GS declaration')
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise InputError('GS declaration requires an interactive terminal; AI must not act for the operator')
    binding = dict(proposal_id=proposal_id, proposal_sha256=proposal_sha256, request_id=request_id)
    if completion_id is not None:
        binding["completion_id"] = completion_id
    with research._locked(directory) as (root, project):
        latest_at_display = project.get('latest')
        last_save = project['proposals'].get(proposal_id, {}).get('gs_completion_latest', {}).get(request_id)
        packet = _packet(root, project, binding)
    print('Manual saved-GS operator declaration: not proof of human identity. '
          'AI must not perform this operation. No calculation is authorized or started.')
    print(research._bytes(packet).decode('utf-8'))
    sys.stdout.flush()
    with research._locked(directory) as (root, project):
        if _packet(root, project, binding) != packet:
            raise InputError('GS proposal, saved state or diagnostics changed during terminal display')
        presentation = {
            'id': uuid.uuid4().hex,
            'source': 'manual_terminal_output',
            'completion_id': packet['completion']['id'],
            'packet_sha256': packet['packet_sha256'],
            'human_reading_verified': False,
        }
        key = _review_key(project, binding)
        project.setdefault('gs_review_packets', {})[key] = packet
        project.setdefault('gs_manual_presentations', {})[key] = presentation
        project['generation'] += 1
        research._save(root, project)
    phrase = 'DECLARE GS ' + packet['completion']['id'] + ' ' + packet['packet_sha256']
    print('Review the saved GS and residual figure paths, then type: ' + phrase)
    sys.stdout.flush()
    response = sys.stdin.readline(512)
    if response.rstrip('\r\n') != phrase:
        raise InputError('saved-GS declaration phrase did not match; no declaration recorded')
    with research._locked(directory) as (root, project):
        if (project.get('latest') != latest_at_display
                or project['proposals'][proposal_id]['gs_completion_latest'][request_id] != last_save
                or _current(root, project, binding) != packet):
            raise InputError('GS proposal, saved state or diagnostics changed while awaiting declaration')
        if project.get('gs_manual_presentations', {}).get(_review_key(project, binding)) != presentation:
            raise InputError('GS terminal presentation changed while awaiting declaration')
        value = research_review._envelope(_manual_event(packet, presentation))
        project.setdefault('gs_manual_declarations', []).append(value)
        project['generation'] += 1
        research._save(root, project)
    return declaration_status(directory, **binding)


def declaration_status(directory, *, proposal_id, proposal_sha256, request_id, completion_id=None):
    """Check the current operator claim, without treating it as human proof."""
    root = Path(directory).expanduser().resolve(strict=True)
    project = research._load(root)
    binding = dict(proposal_id=proposal_id, proposal_sha256=proposal_sha256, request_id=request_id)
    if completion_id is not None:
        binding["completion_id"] = completion_id
    result = {
        'mode': 'unverified_manual_gs_declaration',
        'current_manual_declaration': False,
        'current_chat_declaration': False,
        'current_gs_declaration': False,
        'human_identity_verified': False,
        'host_tool_restrictions_verified': False,
        'human_adopted': False,
        'response_authorized': False,
        'execution_authorized': False,
        'solver_started': False,
        'read_only': not research._same_folder(project['identity'], root),
    }
    if result['read_only']:
        result['binding_error'] = 'copied research project is read-only'
        return result
    try:
        packet = _current(root, project, binding)
        key = _review_key(project, binding)
        records = project.get('gs_chat_declarations', {})
        if not isinstance(records, dict):
            raise InputError('invalid GS chat declarations')
        stored_chat = records.get(key)
        if stored_chat is not None:
            try:
                display = _read_chat_display(project, key)
                if research_review._unpack(stored_chat) != _chat_event(project, packet, display):
                    raise InputError('GS chat declaration differs')
                _check_archive(packet)
                result.update(current_gs_declaration=True, current_chat_declaration=True, chat_declaration_id=stored_chat['sha256'])
            except (ValueError, OSError, KeyError, TypeError, InputError) as error:
                result['chat_error'] = str(error)
        presentation = project.get('gs_manual_presentations', {}).get(_review_key(project, binding))
        if presentation is None and result['current_chat_declaration']:
            return result
        if presentation is None:
            raise InputError('GS manual presentation record required')
        if (presentation.get('source') != 'manual_terminal_output'
                or presentation.get('completion_id') != packet['completion']['id']
                or presentation.get('packet_sha256') != packet['packet_sha256']
                or presentation.get('human_reading_verified') is not False):
            raise InputError('GS manual presentation differs from the current packet')
        expected = _manual_event(packet, presentation)
        for stored in reversed(project.get('gs_manual_declarations', [])):
            event = research_review._unpack(stored)
            if (event.get('request_id') == request_id and event.get('proposal_id') == proposal_id
                    and event.get('completion_id') == packet['completion']['id']):
                if event != expected:
                    raise InputError('GS manual declaration scope differs')
                result['current_manual_declaration'] = True
                result['current_gs_declaration'] = True
                result['declaration_id'] = stored['sha256']
                break
    except (InputError, OSError, TypeError, KeyError) as error:
        result['binding_error'] = str(error)
        if isinstance(error, UnavailableEvidence):
            result['evidence_error'] = str(error)
    return result


def _chat_target(project, packet):
    proposal = packet['proposal']
    completion = packet['completion']
    entry = project['proposals'][proposal['proposal_id']]['proposal']
    if research._pin_mismatches(entry):
        raise InputError('pinned GS proposal inputs changed')
    plan = entry['plan']
    return dict(project_id=packet['project_id'], proposal_id=proposal['proposal_id'],
                proposal_sha256=proposal['proposal_sha256'], request_id=packet['request_id'],
                completion_id=completion['id'], packet_sha256=packet['packet_sha256'],
                manifest_sha256=completion['saved_gs']['manifest_sha256'],
                require_host_receipt=plan.get('require_host_receipt', False))


def _chat_reply(display):
    return 'ADOPT GS ' + display['completion_id'] + ' ' + research._digest(research._bytes(display))[:24]


def _read_chat_display(project, key):
    displays = project.get('gs_chat_displays', {})
    if not isinstance(displays, dict):
        raise InputError('invalid GS chat displays')
    display = research_review._unpack(displays.get(key))
    if not isinstance(display, dict):
        raise InputError('invalid GS chat display')
    nonce = display.get('presentation_id')
    generation = display.get('generation')
    if (not isinstance(nonce, str) or len(nonce) != 32
            or any(c not in '0123456789abcdef' for c in nonce)
            or type(generation) is not int or not 0 < generation <= project['generation']
            or not isinstance(display.get('completion_id'), str)):
        raise InputError('invalid GS chat display scope')
    return display


def _chat_event(project, packet, display):
    thread = research._conversation_digest()
    expected = _chat_target(project, packet)
    expected.update(conversation_sha256=thread, presentation_id=display['presentation_id'],
                    generation=display['generation'], kind='gs_chat_display')
    if not thread or display != expected:
        raise InputError('saved GS or conversation differs from the display')
    binding = dict(display, reply=_chat_reply(display))
    receipt = research._host_receipt(binding, kind='adopt_gs') if display['require_host_receipt'] else None
    if display['require_host_receipt'] and not receipt:
        raise InputError('independent GS adoption receipt required')
    return dict(binding=binding, kind='saved_gs_chat_declaration', receipt_sha256=receipt,
                source='host_chat_receipt' if receipt else 'transcribed_chat_reply',
                human_identity_verified=False, response_authorized=False, execution_authorized=False)


def _check_native_archive(saved):
    """Verify the recorded disk inventory without opening a solver or MPI session."""
    import math
    from .runtime import _hash
    root = Path(saved['directory'])
    manifest = root / 'manifest.json'
    schema = 'salmonpy.native-scf-disk/1'
    if (saved.get('schema') != schema or saved.get('manifest_name') != manifest.name
            or saved.get('validated_at_recording') is not True or root.is_symlink()
            or manifest.is_symlink() or not manifest.is_file()
            or _hash(manifest) != saved['manifest_sha256']):
        raise InputError('invalid native SCF manifest binding')
    data = research._read(manifest)
    if not isinstance(data, dict) or data.get('schema') != schema:
        raise InputError('invalid native SCF schema')
    ranks, layout, files = data.get('ranks'), data.get('decomposition'), data.get('files')
    if (type(ranks) is not int or not 1 <= ranks < 2**31
            or not isinstance(layout, list) or len(layout) != 5
            or any(type(n) is not int or n < 1 for n in layout) or math.prod(layout) != ranks
            or not isinstance(files, list) or len(files) != ranks):
        raise InputError('invalid native SCF rank inventory')
    for rank, entry in enumerate(files):
        path = root / f'rank-{rank:08d}.bin'
        if (not isinstance(entry, dict) or entry.get('name') != path.name
                or type(entry.get('bytes')) is not int or entry['bytes'] <= 0
                or path.is_symlink() or not path.is_file() or path.stat().st_size != entry['bytes']
                or _hash(path) != entry.get('sha256')):
            raise InputError('invalid native SCF rank file: ' + path.name)
    if _hash(manifest) != saved['manifest_sha256']:
        raise InputError('native SCF manifest changed during verification')


def _check_archive(packet):
    completion = packet['completion']
    saved = completion['saved_gs']
    if completion['storage_format'] == 'native-scf':
        return _check_native_archive(saved)
    if completion['storage_format'] not in ('gs2', 'dft-result', 'external'):
        raise InputError('unsupported GS review storage format')
    if research_gs._saved_archive(saved['directory'], saved['manifest_sha256'],
                                  completion['storage_format']) != saved:
        raise InputError('saved GS differs from completion')


def _chat_review(directory, binding, reply):
    import uuid
    from .research_attempts import _ACTIVE
    with research._locked(directory) as (root, project):
        thread = research._conversation_digest()
        if not thread:
            raise InputError('stable conversation required for GS chat review')
        if any(a['state'] in _ACTIVE or a.get('legacy_conflict') or a.get('scheduler', {}).get('blockers')
               for a in project['attempts'].values()):
            raise InputError('resolve outstanding attempts before GS chat review')
        packet = _packet(root, project, binding)
        key = _review_key(project, binding)
        latest = project['proposals'][binding['proposal_id']]['gs_completion_latest']
        if packet['completion']['id'] != latest[binding['request_id']]:
            raise InputError('use terminal review for a historical save')
        if not any(a['proposal_id'] == binding['proposal_id'] and a['request_id'] == binding['request_id']
                   and a['state'] == 'completed' for a in project['attempts'].values()):
            raise InputError('completed attempt required for GS chat review')
        if declaration_status(root, **binding)['current_manual_declaration']:
            raise InputError('GS already declared in terminal')
        displays = project.setdefault('gs_chat_displays', {})
        records = project.setdefault('gs_chat_declarations', {})
        if not isinstance(records, dict) or not isinstance(displays, dict):
            raise InputError('invalid GS chat records')
        if key in records:
            raise InputError('GS chat reply already recorded')
        if reply is None:
            _check_archive(packet)
            project.setdefault('gs_review_packets', {})[key] = packet
            display = dict(_chat_target(project, packet), kind='gs_chat_display',
                           generation=project['generation'] + 1, presentation_id=uuid.uuid4().hex,
                           conversation_sha256=thread)
            displays[key] = research_review._envelope(display)
            result = dict(packet=packet, binding=dict(display, reply=_chat_reply(display)))
        else:
            if project.get('gs_review_packets', {}).get(key) != packet:
                raise InputError('current saved GS review packet required')
            display = _read_chat_display(project, key)
            if project['generation'] != display['generation'] or reply != _chat_reply(display):
                raise InputError('exact new reply to the current GS display required')
            _check_archive(packet)
            result = records[key] = research_review._envelope(_chat_event(project, packet, display))
        project['generation'] += 1
        research._save(root, project)
        return result


def display_chat_review(directory, **binding):
    return _chat_review(directory, binding, None)


def record_chat_declaration(directory, *, reply, **binding):
    if not isinstance(reply, str):
        raise InputError('exact GS reply required')
    return _chat_review(directory, binding, reply)
