"""Match unverified host review events; never grant scientific execution.

These normalized records are not a Codex or Claude transport protocol. A claimed
human origin, event ID or complete display is not authenticated by this module.
No live host adapter is enabled and no review record is execution permission.
"""

from . import research
from .errors import InputError

_PRESENTATION_FIELDS = {'host', 'conversation_id', 'event_id', 'complete', 'packet'}
_CONFIRMATION_FIELDS = {
    'host', 'conversation_id', 'event_id', 'reply_to', 'kind',
    'proposal_id', 'packet_sha256', 'origin', 'text',
}


def _event(value, fields):
    if not isinstance(value, dict) or set(value) != fields:
        raise InputError('unexpected host event fields; verified-origin claims are not accepted')
    result = research._json_copy(value)
    if result['host'] not in ('codex', 'claude'):
        raise InputError('host must be codex or claude')
    for key in ('conversation_id', 'event_id'):
        if not research._text(result[key]) or len(result[key]) > 256:
            raise InputError('host event identifiers are required')
    return result


def _envelope(event):
    value = {'event': event, 'source_verification': 'unverified'}
    value['sha256'] = research._json_digest(value)
    return value


def _unpack(value):
    if not isinstance(value, dict) or set(value) != {'event', 'source_verification', 'sha256'}:
        raise InputError('invalid host event record')
    unsigned = {key: item for key, item in value.items() if key != 'sha256'}
    if (value['source_verification'] != 'unverified'
            or value['sha256'] != research._json_digest(unsigned)):
        raise InputError('host event checksum or provenance differs')
    return value['event']


def _key(event):
    return tuple(event[key] for key in ('host', 'conversation_id', 'event_id'))


def _current_packet(root, project):
    packet = research._packet(root, project)
    if not research._matches_display(project.get('displayed'), packet):
        raise InputError('current proposal review packet has not been prepared for display')
    return packet


def _check_presentation(event, packet, *, saved_summary=False):
    event = _event(event, _PRESENTATION_FIELDS)
    if event['complete'] is not True:
        raise InputError('complete presentation is required')
    # New claims must match the exact prepared display. A saved event retains
    # its own checksummed history even after a later refresh of the same proposal.
    matches = (research._matches_display(event['packet'], packet) if saved_summary
               else research._bytes(event['packet']) == research._bytes(packet))
    if not matches:
        raise InputError('presented proposal packet is not the current audited packet')
    return event


def _presentation(root, project):
    stored = project.get('host_presentation')
    if stored is None:
        raise InputError('host presentation record is required')
    return _check_presentation(_unpack(stored), _current_packet(root, project), saved_summary=True)


def _check_confirmation(event, presentation):
    event = _event(event, _CONFIRMATION_FIELDS)
    packet = presentation['packet']
    if event['host'] != presentation['host'] or event['conversation_id'] != presentation['conversation_id']:
        raise InputError('confirmation host/conversation differs from the presentation')
    if event['reply_to'] != presentation['event_id'] or event['event_id'] == event['reply_to']:
        raise InputError('confirmation reply does not identify the latest presentation')
    if event['kind'] != 'execute':
        raise InputError('GS adoption or comparison waiver is not an execution confirmation')
    if event['origin'] != 'human':
        raise InputError('nonhuman or unknown origin cannot be a confirmation candidate')
    if (event['proposal_id'] != packet['proposal_id']
            or event['packet_sha256'] != packet['packet_sha256']):
        raise InputError('confirmation proposal or packet differs')
    phrase = 'CONFIRM ' + packet['proposal_id'] + ' ' + packet['packet_sha256']
    if event['text'] != phrase:
        raise InputError('explicit proposal-bound confirmation phrase required')
    return event


def _summary(matched):
    return {
        'mode': 'unverified_host_review',
        'binding_matched': matched,
        'human_source_verified': False,
        'execution_authorized': False,
        'solver_started': False,
        'launch_blockers': ['human_source_not_verified', 'scientific_execution_adapter_unavailable'],
    }


def record_host_presentation(directory, event):
    """Store a claimed complete display of the current exact packet.

    Caller-supplied event metadata is unverified, not proof of host rendering or
    human reading. Exporting a packet with research.display alone is insufficient.
    """
    with research._locked(directory) as (root, project):
        _current_packet(root, project)
        event = _check_presentation(event, project['displayed'])
        return _store_presentation(root, project, event, latest=project, key='host_presentation',
                                   history=project.setdefault('host_presentation_history', []))


def _store_presentation(root, project, event, *, latest, key, history):
    """A repeated event is valid only while it is still the latest for its scope."""
    value = _envelope(event)
    event_key = _key(event)
    for stored in history:
        if _key(_unpack(stored)) != event_key:
            continue
        if stored != value or latest.get(key) != value:
            raise InputError('presentation event cannot be changed or replayed as the latest display')
        return research._json_copy(value)
    latest[key] = value
    history.append(value)
    project['generation'] += 1
    research._save(root, project)
    return research._json_copy(value)


def record_host_confirmation(directory, event):
    """Match/store an unverified candidate, never in the acceptance records.

    Even origin='human' remains a claim. There is no parameter for upgrading the
    source to verified and no launcher is called, including for exact matches.
    """
    with research._locked(directory) as (root, project):
        presentation = _presentation(root, project)
        event = _check_confirmation(event, presentation)
        value = _envelope(event)
        history = project.setdefault('host_review_candidates', [])
        for stored in history:
            older = _unpack(stored)
            if _key(older) == _key(event):
                if stored != value:
                    raise InputError('confirmation event cannot change its recorded scope')
                return _summary(True)
        history.append(value)
        project['generation'] += 1
        research._save(root, project)
        return _summary(True)


def review_status(directory):
    """Recheck the current match; source verification/execution remain false."""
    from pathlib import Path
    root = Path(directory).expanduser().resolve(strict=True)
    project = research._load(root)
    result = _summary(False)
    result['read_only'] = not research._same_folder(project['identity'], root)
    if result['read_only']:
        result['binding_error'] = 'copied research project is read-only'
        return result
    try:
        presentation = _presentation(root, project)
        records = project.get('host_review_candidates', [])
        if records:
            _check_confirmation(_unpack(records[-1]), presentation)
            result['binding_matched'] = True
    except (InputError, OSError, TypeError, KeyError) as error:
        result['binding_error'] = str(error)
    return result
