"""Read-only main executable observation for an owned Darwin child."""
import ctypes
import errno
import os
from pathlib import Path
import stat
import subprocess
import sys

from .errors import InputError
from .research_loader_regions import _adapter, _compare_header, _query_region
from .research_os_writers import _process_identity
from .research_runtime_files import (
    _observation_manifest_path,
    _recorded_observation_manifest,
    _sample_observation_manifest,
    inspect_runtime_file,
)
from .research_sealing import _SHA


# Darwin SDK sys/proc_info.h PROC_PIDPATHINFO_MAXSIZE.
_PATH_BUFFER_BYTES = 4096
_MAX_WORKER_REGIONS = 2048


def _process_image_path(pid):
    try:
        libproc = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
        query = libproc.proc_pidpath
    except (AttributeError, OSError) as error:
        raise InputError('Darwin executable path adapter unavailable') from error
    query.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    query.restype = ctypes.c_int
    buffer = ctypes.create_string_buffer(_PATH_BUFFER_BYTES)
    ctypes.set_errno(0)
    copied = query(pid, buffer, len(buffer))
    if not 0 < copied < len(buffer):
        code = ctypes.get_errno()
        raise InputError('OS executable path unavailable: ' + errno.errorcode.get(code, str(code)))
    raw = buffer.value
    if len(raw) != copied:
        raise InputError('OS executable path length disagrees')
    path = os.fsdecode(raw)
    if not Path(path).is_absolute() or '..' in path.split('/'):
        raise InputError('OS executable path is not absolute and non-traversing')
    return path


def _walk_mapped_regions(query, pid, *, limit=_MAX_WORKER_REGIONS):
    """Read bounded kernel metadata. EINVAL alone cannot prove map completeness."""
    next_address = 0
    regions = []
    for _ in range(limit):
        value, error = _query_region(query, pid, next_address)
        if error is not None:
            return regions, error
        region = value.region
        end = region.address + region.size
        if region.address < next_address or region.size == 0 or end >= 2**64:
            return regions, {'status': 'invalid_or_nonadvancing_vm_range'}
        info = value.vnode_stat
        path = os.fsdecode(value.path) if value.path and info.inode and stat.S_ISREG(info.mode) else None
        regions.append({
            'address': region.address,
            'size': region.size,
            'protection': region.flags_and_protection[0],
            'file_offset': region.offset if path is not None else None,
            'path': path,
            'identity': (info.device, info.inode) if path is not None else None,
        })
        next_address = end
    return regions, {'status': 'region_capacity_exceeded'}


def _summarize_mapped_files(first, second, main_path, file_check):
    before, terminal = first
    after, final_terminal = second
    result = {
        'status': 'unverified',
        'main_file_correspondence': 'unverified',
        'files': [],
        'regions_without_verified_file_name': None,
        'enumeration_stop': terminal,
        'final_enumeration_stop': final_terminal,
        'complete_dynamic_image_inventory': False,
    }
    if not before or not after:
        return {**result, 'reason': 'no_region_metadata_observed'}
    by_address = {row['address']: row for row in after}
    stable = [row for row in before if row['path'] is not None
              and by_address.get(row['address']) == row]
    all_regions_stable = before == after and terminal == final_terminal
    main_counts = [
        sum(row['path'] is not None and Path(row['path']) == Path(main_path) for row in snapshot)
        for snapshot in (before, after)
    ]
    return _mapped_stable_result(result, stable, main_path, file_check, main_counts, all_regions_stable,
                                 sum(row['path'] is None for row in before),
                                 sum(row['path'] is None for row in after))


def _mapped_stable_result(result, stable, main_path, file_check, main_counts, all_regions_stable,
                          unlabelled_before, unlabelled_after):
    files = {}
    for region in stable:
        path = region['path']
        device, inode = region['identity']
        key = path, device, inode
        entry = files.setdefault(key, {
            'path': path,
            'identity': {'device': device, 'inode': inode},
            'regions': [],
        })
        recorded_region = {field: region[field] for field in ('file_offset', 'size', 'protection')}
        if path == main_path:
            recorded_region['address'] = region['address']
        entry['regions'].append(recorded_region)
    main = [entry for entry in files.values() if Path(entry['path']) == Path(main_path)]
    disk_identity = file_check.get('observed_file_identity') if file_check is not None else None
    stable_main_count = sum(len(entry['regions']) for entry in main)
    correspondence = 'main_mapping_not_observed'
    if main_counts != [stable_main_count, stable_main_count]:
        correspondence = 'main_mapping_not_stable'
    elif len(main) > 1:
        correspondence = 'ambiguous_main_mapping_identity'
    elif main:
        if disk_identity is None:
            correspondence = 'disk_identity_unverified'
        else:
            correspondence = ('same_backing_file' if main[0]['identity'] == disk_identity
                              else 'different_backing_file')
    return {
        **result,
        'status': ('observed_stable_regions' if all_regions_stable else
                   'observed_stable_file_regions' if stable else 'unverified'),
        'reason': None if all_regions_stable else 'process_region_snapshots_differ',
        'main_file_correspondence': correspondence,
        'files': list(files.values()),
        'regions_without_verified_file_name': unlabelled_before,
        'final_regions_without_verified_file_name': unlabelled_after,
    }


def _parent_observer_identity():
    from .research_os_writers import _process_identity as read_identity

    try:
        return {'status': 'observed', 'identity': read_identity(os.getpid())}
    except (InputError, OSError):
        return {'status': 'unavailable', 'reason': 'worker_parent_observer_os_identity_unavailable'}


def observe_owned_worker_image(child, expected_path, expected_sha256, *, max_bytes=2**31,
                               observe_mappings=False, runtime_directory=None, runtime_manifest_sha256=None,
                               loader_subject_id=None, main_text_sample=None):
    """Compare an existing direct child's executable name and current disk file.

    The caller remains responsible for launch, lifetime and wait ownership.
    The image on disk is read independently of the memory mapped by the child.
    """
    if type(child) is not subprocess.Popen:
        raise InputError('a Popen child owned by the caller is required')
    if type(observe_mappings) is not bool:
        raise InputError('observe_mappings must be boolean')
    expected_path = os.fspath(expected_path)
    if (not isinstance(expected_path, str) or not Path(expected_path).is_absolute()
            or '..' in expected_path.split('/') or '\x00' in expected_path
            or not isinstance(expected_sha256, str) or _SHA.fullmatch(expected_sha256) is None
            or type(max_bytes) is not int or not 0 <= max_bytes < 2**63):
        raise InputError('absolute worker filename, exact SHA256 and capacity required')
    manifest = _observation_manifest_path(runtime_directory, runtime_manifest_sha256)
    if loader_subject_id is not None:
        from .research_sealing import _identifier

        if manifest is None or not _identifier(loader_subject_id):
            raise InputError('worker subject ID requires a fixed runtime manifest')


    result = {
        'status': 'unavailable',
        'source': 'darwin_owned_child_executable_path',
        'expected_path': expected_path,
        'observed_path': None,
        'process_identity': None,
        'file_check': None,
        'mapped_file_check': None,
        'execution_authorized': False,
        'retry_authorized': False,
        'not_checked': ['mapped_executable_bytes', 'dependent_images', 'protected_runtime'],
    }
    if sys.platform != 'darwin':
        return {**result, 'reason': 'Darwin executable path observer unavailable'}
    if child.returncode is not None:
        return {**result, 'reason': 'child_already_reaped'}

    pid = child.pid
    stage = 'initial_identity'
    try:
        before = _process_identity(pid)
        if before['parent_pid'] != os.getpid():
            return {**result, 'reason': 'not_a_direct_child'}
        stage = 'initial_path'
        path = _process_image_path(pid)
        result['observed_path'] = path
        path_matches = Path(path) == Path(expected_path)
        mapped = None
        subject = None
        if path_matches:
            if loader_subject_id is not None:
                from .research_loader_probe import _local_subject

                subject = _local_subject(loader_subject_id, 'worker')

            if manifest is not None:
                stage = 'initial_manifest'
                initial_manifest = _sample_observation_manifest(
                    manifest, runtime_manifest_sha256, stage='before',
                    executable=(Path(expected_path), expected_sha256), subject=subject,
                )
                if initial_manifest['status'] != 'match':
                    return {**result, 'reason': initial_manifest['reason'],
                            'manifest_capture': initial_manifest}
            if observe_mappings:
                stage = 'initial_vm_regions'
                query = _adapter()
                regions_before = _walk_mapped_regions(query, pid)
            stage = 'disk_file'
            result['file_check'] = inspect_runtime_file(path, expected_sha256, max_bytes=max_bytes)
            if observe_mappings:
                stage = 'final_vm_regions'
                regions_after = _walk_mapped_regions(query, pid)
                mapped = _summarize_mapped_files(regions_before, regions_after, path, result['file_check'])
        stage = 'final_path'
        final_path = _process_image_path(pid)
        stage = 'final_identity'
        final = _process_identity(pid)
        if before != final or child.returncode is not None:
            return {**result, 'status': 'changed', 'reason': 'process_identity_or_lifetime_changed'}
        if path != final_path:
            return {**result, 'status': 'changed', 'reason': 'executable_path_changed',
                    'final_observed_path': final_path}
        result['process_identity'] = before
        result['mapped_file_check'] = mapped
        if not path_matches:
            return {**result, 'status': 'different_executable', 'reason': 'unexpected_os_executable_path'}
        if manifest is not None:
            stage = 'final_manifest'
            if result['file_check']['status'] != 'match':
                return {**result, 'reason': 'worker_disk_sha256_not_matched'}
            final_manifest = _sample_observation_manifest(
                manifest, runtime_manifest_sha256, stage='after',
            )
            if final_manifest['status'] != 'match':
                return {**result, 'reason': final_manifest['reason'], 'manifest_capture': final_manifest}
            if initial_manifest['file_identity'] != final_manifest['file_identity']:
                reason = 'runtime_manifest_file_identity_changed'
                return {**result, 'status': 'changed', 'reason': reason, 'manifest_capture': {
                    'stage': 'after', 'status': 'changed', 'reason': reason,
                }}
            if subject is not None:
                if _local_subject(loader_subject_id, 'worker') != subject:
                    return {**result, 'status': 'changed', 'reason': 'worker_loader_subject_changed'}
                result['loader_subject'] = subject
                result['parent_observer'] = _parent_observer_identity()
            result['runtime_manifest_sha256'] = runtime_manifest_sha256
            result['manifest_capture'] = {
                'status': 'match_before_and_after', 'file_identity': final_manifest['file_identity'],
            }
        if main_text_sample is not None:
            result['main_text_sample'] = main_text_sample
        result['main_text_check'] = _compare_worker_main_text(
            result, result['file_check'], manifest_matched=manifest is not None, max_file_bytes=max_bytes,
        )
        if result['main_text_check']['status'] in ('match', 'mismatch'):
            result['not_checked'][0] = 'mapped_executable_bytes_outside_checked_text'

        child._salmonpy_observed_worker_identity = dict(before)
        return {
            **result,
            'status': 'observed',
            'reason': None,
        }
    except (InputError, OSError) as error:
        return {**result, 'stage': stage, 'reason': str(error)}


def record_owned_worker_completion(child, observation):
    """Attach the owning caller's existing return code without polling or waiting."""
    if (type(child) is not subprocess.Popen or not isinstance(observation, dict)
            or observation.get('source') != 'darwin_owned_child_executable_path'
            or observation.get('status') != 'observed'):
        raise InputError('owning Popen child and successful worker observation required')
    process = observation.get('process_identity')
    if (not _valid_process_identity(process)
            or process['pid'] != child.pid or process['parent_pid'] != os.getpid()
            or process != getattr(child, '_salmonpy_observed_worker_identity', None)):
        raise InputError('worker completion does not belong to the observed child')
    return {
        **observation,
        'completion': {
            'process_identity': dict(process),
            'returncode': child.returncode,
        },
    }


def summarize_saved_worker_image(path, expected_record_sha256, runtime_check, *, inventory=None, expected_subject=None):
    """Compare caller-supplied evidence with the currently checked runtime file."""
    import hashlib
    from . import research_sealing as storage

    result = {
        'status': 'not_checked',
        'reason': 'fixed_runtime_file_unavailable',
        'observation_authenticated': False,
        'production_runtime_verified': False,
        'execution_authorized': False,
        'retry_authorized': False,
        'main_mapping': {'status': 'not_checked'},
        'not_checked': ['mapped_executable_bytes', 'dependent_images', 'protected_runtime'],
    }
    current_identity = runtime_check.get('observed_file_identity')
    if runtime_check['status'] != 'match' or not _valid_file_identity(current_identity):
        return result
    source = Path(path)
    try:
        parent = storage._open_dir(str(source.parent))
        try:
            raw, observation = storage._read(parent, source.name)
        finally:
            os.close(parent)
    except OSError:
        return {**result, 'reason': 'worker_observation_unreadable'}
    except InputError:
        return {**result, 'reason': 'worker_observation_refused'}
    if hashlib.sha256(raw).hexdigest() != expected_record_sha256:
        return {**result, 'reason': 'worker_observation_sha256_mismatch'}
    if (not isinstance(observation, dict) or observation.get('source') != 'darwin_owned_child_executable_path'
            or observation.get('status') != 'observed'):
        return {**result, 'reason': 'worker_observation_unavailable'}
    process = observation.get('process_identity')
    if not _valid_process_identity(process):
        return {**result, 'reason': 'invalid_worker_process_identity'}
    if expected_subject is not None:
        claimed = observation.get('loader_subject')
        if 'loader_subject' not in observation:
            result['subject_binding'] = {
                'status': 'unverified', 'reason': 'worker_loader_subject_missing',
            }
        elif claimed != expected_subject:
            return {**result, 'reason': 'worker_loader_subject_differs'}
        else:
            result['claimed_process_identity'] = {'host': claimed['host'], **process}
            result['subject_binding'] = {'status': 'recorded_match', 'reason': None}
    runtime_path = runtime_check['path']
    if any(not isinstance(observation.get(field), str) or Path(observation[field]) != Path(runtime_path)
           for field in ('observed_path', 'expected_path')):
        return {**result, 'reason': 'worker_executable_path_differs'}
    recorded_file = observation.get('file_check')
    expected_sha256 = runtime_check['expected_sha256']
    if (not isinstance(recorded_file, dict) or recorded_file.get('status') != 'match'
            or recorded_file.get('expected_sha256') != expected_sha256
            or recorded_file.get('observed_sha256') != expected_sha256):
        return {**result, 'reason': 'worker_disk_sha256_not_matched'}
    recorded_identity = recorded_file.get('observed_file_identity')
    if not _valid_file_identity(recorded_identity) or recorded_identity != current_identity:
        return {**result, 'reason': 'worker_disk_file_identity_differs'}
    mapped = observation.get('mapped_file_check')
    if (inventory is not None and inventory['status'] in ('match', 'incomplete')
            and Path(inventory['executable_path']) == Path(runtime_path)):
        manifest_binding = _recorded_observation_manifest(
            observation, inventory['manifest_check']['expected_sha256'],
        )
    else:
        recorded = observation.get('runtime_manifest_sha256')
        manifest_binding = {
            'expected_sha256': None,
            'recorded_sha256': recorded if isinstance(recorded, str) and _SHA.fullmatch(recorded) else None,
            'status': 'unverified',
            'reason': 'fixed_runtime_manifest_unavailable',
        }

    main_text = _compare_worker_main_text(
        observation, runtime_check, manifest_matched=manifest_binding['status'] == 'recorded_match',
    )
    if main_text['status'] in ('match', 'mismatch'):
        result['not_checked'][0] = 'mapped_executable_bytes_outside_checked_text'
    return {
        **result,
        'status': 'compared_saved_observation',
        'reason': None,
        'executable_path': runtime_path,
        'current_file_identity': current_identity,
        'recorded_process_identity': process,
        'recorded_parent_observer': _saved_parent_observer(observation, process),
        'completion': _saved_worker_completion(observation, process),
        'manifest_binding': manifest_binding,
        'main_mapping': _saved_main_mapping(mapped, runtime_path, recorded_identity),
        'main_text_check': main_text,
        'declared_dependency_mappings': _saved_required_mappings(
            mapped, inventory, runtime_path, manifest_binding=manifest_binding,
            role=expected_subject['role'] if expected_subject is not None else None,
        ),
    }


def _saved_worker_completion(observation, process):
    result = {'status': 'unverified'}
    if 'completion' not in observation:
        return {**result, 'reason': 'worker_completion_record_missing'}
    completion = observation['completion']
    if not isinstance(completion, dict) or completion.keys() != {'process_identity', 'returncode'}:
        return {**result, 'reason': 'worker_completion_record_invalid'}
    recorded_process = completion['process_identity']
    if not _valid_process_identity(recorded_process) or recorded_process != process:
        return {**result, 'reason': 'worker_completion_process_identity_differs'}
    code = completion['returncode']
    if code is None:
        return {**result, 'reason': 'worker_exit_status_unavailable'}
    if type(code) is not int or not -255 <= code <= 255:
        return {**result, 'reason': 'worker_completion_returncode_invalid'}
    if code < 0:
        status, reason = 'signaled', 'worker_terminated_by_signal'
    elif code > 0:
        status, reason = 'exited_nonzero', 'worker_nonzero_exit_status'
    else:
        status, reason = 'exited_zero', None
    return {'status': status, 'reason': reason, 'returncode': code}


def _valid_process_identity(process):
    fields = {'pid', 'parent_pid', 'uid', 'start_sec', 'start_usec'}
    return (isinstance(process, dict) and process.keys() == fields
            and all(type(value) is int and value >= 0 for value in process.values())
            and process['pid'] > 0 and process['parent_pid'] > 0 and process['start_sec'] > 0
            and process['start_usec'] < 1_000_000)


def _saved_parent_observer(observation, process):
    recorded = observation.get('parent_observer')
    result = {'status': 'unverified', 'worker_parent_pid': process['parent_pid']}
    if 'parent_observer' not in observation:
        return {**result, 'reason': 'worker_parent_observer_missing'}
    if isinstance(recorded, dict) and recorded.get('status') == 'unavailable':
        return {**result, 'reason': 'worker_parent_observer_os_identity_unavailable'}
    identity = recorded.get('identity') if isinstance(recorded, dict) else None
    if (not isinstance(recorded, dict) or recorded.get('status') != 'observed'
            or not _valid_process_identity(identity)):
        return {**result, 'reason': 'worker_parent_observer_invalid'}
    if identity['pid'] != process['parent_pid']:
        return {**result, 'status': 'mismatch', 'reason': 'worker_parent_observer_pid_differs'}
    if (identity['start_sec'], identity['start_usec']) >= (process['start_sec'], process['start_usec']):
        return {**result, 'status': 'mismatch', 'reason': 'worker_parent_observer_start_not_before_child'}
    return {**result, 'status': 'recorded_match', 'reason': None, 'identity': identity}


def _compare_worker_main_text(observation, disk, *, manifest_matched, max_file_bytes=2**31):
    """Bind one cooperative memory sample to the independently read worker mapping."""
    from .research_loader_probe import _WORKER_TEXT_SOURCE

    result = {'status': 'unverified', 'reason': 'worker_main_text_sample_missing'}
    sample = observation.get('main_text_sample')
    if sample is None:
        return result
    if not manifest_matched or disk.get('status') != 'match':
        return {**result, 'reason': 'worker_main_text_requires_matching_manifest'}
    if (not isinstance(sample, dict) or sample.get('source') != _WORKER_TEXT_SOURCE
            or sample.get('status') != 'observed'):
        return {**result, 'reason': 'worker_main_text_sample_unavailable'}
    result['memory_source'] = 'cooperative_worker_self_observation'
    path = disk['path']
    identity = disk.get('observed_file_identity')
    if (sample.get('process_identity') != observation.get('process_identity')
            or not observation.get('loader_subject')
            or sample.get('loader_subject') != observation['loader_subject']
            or sample.get('runtime_manifest_sha256') != observation.get('runtime_manifest_sha256')
            or sample.get('main_executable') != {'status': 'observed', 'path': path}):
        return {**result, 'reason': 'worker_main_text_sample_binding_differs'}

    mapped = observation.get('mapped_file_check')
    main = _saved_main_mapping(mapped, path, identity)
    if main['status'] != 'recorded_match':
        return {**result, 'reason': 'worker_main_text_mapping_unverified', 'mapping_reason': main['reason']}
    entries = sample.get('mapped_file_checks')
    if (not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict)
            or entries[0].get('image_name') != path):
        return {**result, 'reason': 'worker_main_text_sample_image_invalid'}
    entry = entries[0]
    backing = entry.get('kernel_region')
    if (not isinstance(backing, dict) or backing.get('path') != path
            or backing.get('identity') != identity or backing.get('status') != 'file_backing_reported'
            or type(backing.get('protection')) is not int or backing['protection'] & 7 != 5
            or type(backing.get('header_file_offset')) is not int
            or type(backing.get('region_bytes_from_header')) is not int):
        return {**result, 'reason': 'worker_main_text_sample_backing_invalid'}
    named = next(row for row in mapped['files'] if Path(row['path']) == Path(path))
    offset = backing['header_file_offset']
    extent = backing['region_bytes_from_header']
    covering = [
        region for region in named['regions']
        if region['file_offset'] <= offset and 0 < extent <= region['size'] - (offset - region['file_offset'])
    ]
    address = sample.get('main_text_address')
    address_check = {'status': 'unverified', 'reason': 'worker_main_text_sample_address_missing'}
    if 'main_text_address' in sample:
        if type(address) is not int or not 0 < address < 2**64 or address + extent > 2**64:
            return {**result, 'reason': 'worker_main_text_sample_address_invalid'}
        address_check = {'status': 'unverified', 'reason': 'worker_main_text_parent_address_missing'}
        if covering and all('address' in region for region in covering):
            covering = [
                region for region in covering
                if region['address'] + offset - region['file_offset'] == address
            ]
            if not covering:
                return {**result, 'reason': 'worker_main_text_virtual_address_differs',
                        'virtual_address_check': {'status': 'mismatch', 'sample_address': address}}
            if len(covering) == 1:
                address_check = {
                    'status': 'match', 'reason': None, 'sample_address': address,
                    'parent_region_address': covering[0]['address'],
                }
    result['virtual_address_check'] = address_check
    if len(covering) > 1:
        return {**result, 'reason': 'worker_main_text_parent_mapping_ambiguous',
                'covering_region_count': len(covering)}
    if not covering or covering[0]['protection'] & 7 != 5:
        return {**result, 'reason': 'worker_main_text_parent_mapping_disagrees'}
    header = entry.get('header_bytes_check')
    memory = header.get('memory') if isinstance(header, dict) else None
    if (not isinstance(memory, dict) or memory.get('status') != 'read'
            or not isinstance(memory.get('sha256'), str) or _SHA.fullmatch(memory['sha256']) is None):
        return {**result, 'reason': 'worker_main_text_memory_header_unavailable'}
    compared = _compare_header(
        path, backing, memory, 'same_backing_file', None,
        expected_sha256=disk['expected_sha256'], max_file_bytes=max_file_bytes,
    )
    if compared['status'] != 'match':
        reason = compared.get('reason') or 'worker_main_text_disk_header_differs'
        return {**result, 'reason': reason}
    commands = compared['load_commands_check']
    text_check = commands.get('text_check', {
        'reason': commands.get('reason') or 'worker_main_text_unverified',
    })
    if text_check.get('status') == 'mismatch' and not text_check.get('reason'):
        text_check = {**text_check, 'reason': 'text_sha256_differs'}
    return {**result, **text_check}


def _valid_file_identity(identity):
    return (isinstance(identity, dict) and identity.keys() == {'device', 'inode'}
            and all(type(value) is int and value >= 0 for value in identity.values())
            and identity['inode'] > 0)


def _saved_main_mapping(mapped, runtime_path, identity):
    if not isinstance(mapped, dict):
        return {'status': 'unverified', 'reason': 'worker_mapping_observation_missing'}
    correspondence = mapped.get('main_file_correspondence')
    if correspondence not in ('same_backing_file', 'different_backing_file'):
        return {'status': 'unverified', 'reason': correspondence
                if isinstance(correspondence, str) else 'worker_mapping_correspondence_unavailable'}
    files = _saved_named_region_records(mapped)
    if files is None:
        return {'status': 'unverified', 'reason': 'invalid_worker_mapping_record'}
    record = _saved_named_mapping(files, runtime_path, identity)
    if record['status'] not in ('recorded_match', 'recorded_mismatch'):
        return {**record, 'status': 'unverified'}
    byte_file_matches = record['status'] == 'recorded_match'
    if (correspondence == 'same_backing_file') != byte_file_matches:
        return {'status': 'unverified', 'reason': 'inconsistent_worker_mapping_record'}
    return record


def _saved_named_region_records(mapped):
    if not isinstance(mapped, dict):
        return None
    files = mapped.get('files')
    if (mapped.get('status') not in ('observed_stable_regions', 'observed_stable_file_regions')
            or not isinstance(files, list) or len(files) > _MAX_WORKER_REGIONS
            or any(not isinstance(item, dict) or not isinstance(item.get('path'), str)
                   or not Path(item['path']).is_absolute() or '..' in item['path'].split('/')
                   or chr(0) in item['path'] for item in files)):
        return None
    return files


def _saved_named_mapping(files, path, identity):
    candidates = [item for item in files if Path(item['path']) == Path(path)]
    if not candidates:
        return {'status': 'not_observed', 'reason': 'file_path_absent_from_saved_vm_regions'}
    if len(candidates) != 1 or not _valid_file_identity(candidates[0].get('identity')):
        return {'status': 'unverified', 'reason': 'ambiguous_or_invalid_vm_file_identity'}
    regions = candidates[0].get('regions')
    if (not isinstance(regions, list) or not 0 < len(regions) <= _MAX_WORKER_REGIONS
            or any(not isinstance(region, dict)
                   or region.keys() not in (
                       {'size', 'file_offset', 'protection'}, {'size', 'file_offset', 'protection', 'address'})
                   or any(type(value) is not int or value < 0 for value in region.values())
                   or ('address' in region and (region['address'] == 0
                                                or region['address'] + region['size'] > 2**64))
                   or region['size'] == 0 for region in regions)):
        return {'status': 'unverified', 'reason': 'invalid_worker_file_mapping_regions'}
    mapped_identity = candidates[0]['identity']
    matched = mapped_identity == identity
    return {
        'status': 'recorded_match' if matched else 'recorded_mismatch',
        'reason': None if matched else 'mapped_and_disk_file_identifiers_differ',
        'mapped_file_identity': mapped_identity,
        'mapped_region_count': len(regions),
    }


def _saved_required_mappings(mapped, inventory, runtime_path, *, manifest_binding=None, role=None):
    result = {
        'status': 'not_checked',
        'reason': 'fixed_runtime_inventory_unavailable',
        'required_files': [],
        'observed_paths_outside_inventory': [],
        'shared_cache_image_coverage_verified': False,
        'complete_dynamic_image_inventory': False,
    }
    if inventory is None or inventory['status'] not in ('match', 'incomplete'):
        return result
    if Path(inventory['executable_path']) != Path(runtime_path):
        return {**result, 'reason': 'inventory_executable_path_differs'}
    if manifest_binding is not None and manifest_binding['status'] in ('mismatch', 'invalid'):
        return {**result, 'reason': manifest_binding['reason']}
    files = _saved_named_region_records(mapped)
    if files is None:
        return {**result, 'reason': 'worker_vm_region_records_unavailable'}
    checks = {item['path']: item for item in inventory['files']}
    required = inventory.get('required_loads_by_role', {}).get(role, {})
    for path in required.get('files', inventory['required_load_paths']):
        if Path(path) == Path(runtime_path):
            continue
        disk = checks[path]
        identity = disk.get('observed_file_identity')
        if disk['status'] != 'match' or not _valid_file_identity(identity):
            row = {'status': 'unverified', 'reason': 'current_manifest_file_not_matched'}
        else:
            row = _saved_named_mapping(files, path, identity)
        result['required_files'].append({
            'path': path,
            'current_manifest_file_status': disk['status'],
            **row,
        })
    declared = {Path(path) for path in checks}
    result['observed_paths_outside_inventory'] = sorted(
        {item['path'] for item in files if Path(item['path']) not in declared})
    result['status'] = 'compared_recorded_file_backings'
    result['reason'] = None
    cache = inventory.get('required_shared_cache')
    if cache is not None and required.get('shared_cache_images', cache['images']):
        result['shared_cache_reason'] = 'external_vm_listing_does_not_identify_shared_cache_images'
    return result
