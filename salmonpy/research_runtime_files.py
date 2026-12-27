"""Compare one designated runtime file without loading it or granting permission."""
import hashlib
import os
from pathlib import Path
from uuid import UUID

from .errors import InputError
from . import research_sealing as storage


def inspect_runtime_file(path, expected_sha256, *, max_bytes=2**31):
    """Bounded no-follow read. A hash match is only a transient byte observation.

    Does not cover dependent libraries, environment variables, ownership isolation,
    or later replacement. It does not perform build audits or execute the file.
    """
    if (not isinstance(path, str) or not Path(path).is_absolute()
            or '..' in path.split('/') or '\x00' in path
            or not isinstance(expected_sha256, str)
            or storage._SHA.fullmatch(expected_sha256) is None
            or type(max_bytes) is not int or not 0 <= max_bytes <= 2**63 - 1):
        raise InputError('absolute runtime file, exact SHA256 and capacity required')
    result = {
        'path': path,
        'status': 'unreadable',
        'expected_sha256': expected_sha256,
        'observed_sha256': None,
        'observed_file_identity': None,
        'file_bytes_matched': False,
        'protected_runtime_verified': False,
        'execution_authorized': False,
        'retry_authorized': False,
    }
    parent = None
    fd = None
    reopened = None
    reopened_parent = None
    try:
        parent = storage._open_dir(str(Path(path).parent))
        fd = storage._regular(parent, Path(path).name)
        signature = storage._signature(fd)
        if signature[2] > max_bytes:
            result['status'] = 'capacity_exceeded'
            return result
        digest = hashlib.sha256()
        size = 0
        while True:
            chunk = os.read(fd, min(1024 * 1024, max_bytes - size + 1))
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                result['status'] = 'changed'
                return result
            digest.update(chunk)
        if size != signature[2] or storage._signature(fd) != signature:
            result['status'] = 'changed'
            return result
        reopened_parent = storage._open_dir(str(Path(path).parent))
        first_parent = os.fstat(parent)
        latest_parent = os.fstat(reopened_parent)
        if (first_parent.st_dev, first_parent.st_ino) != (latest_parent.st_dev, latest_parent.st_ino):
            result['status'] = 'changed'
            return result
        reopened = storage._regular(reopened_parent, Path(path).name)
        if storage._signature(reopened) != signature:
            result['status'] = 'changed'
            return result
        result['observed_sha256'] = digest.hexdigest()
        result['observed_file_identity'] = {'device': signature[0] & 0xffffffff, 'inode': signature[1]}
        matched = result['observed_sha256'] == expected_sha256
        result['status'] = 'match' if matched else 'mismatch'
        result['file_bytes_matched'] = matched
        return result
    except OSError:
        return result
    except InputError:
        result['status'] = 'refused'
        return result
    finally:
        for item in (reopened, reopened_parent, fd, parent):
            if item is not None:
                os.close(item)


def _cache_uuid(value):
    if not isinstance(value, str) or len(value) != 36:
        return False
    try:
        return str(UUID(value)) == value and UUID(value).int != 0
    except ValueError:
        return False


def _required_shared_cache(value):
    if (not isinstance(value, dict) or value.keys() != {'cache_uuid', 'images'}
            or not _cache_uuid(value['cache_uuid'])
            or not isinstance(value['images'], dict) or not 0 < len(value['images']) <= 1024):
        raise InputError('required shared cache needs an exact UUID and a bounded image map')
    for name, entry in value['images'].items():
        if (not isinstance(name, str) or not name.startswith('/') or chr(0) in name
                or any(part in ('', '.', '..') for part in name[1:].split('/'))
                or not isinstance(entry, dict) or entry.keys() != {'member_uuid', 'header_file_offset'}
                or not _cache_uuid(entry['member_uuid'])
                or type(entry['header_file_offset']) is not int
                or not 0 <= entry['header_file_offset'] < 2**63):
            raise InputError('required shared cache image needs an exact name, member UUID and offset')
    return value


_MAX_LOADER_SUBJECTS = 16


def _loader_host(value):
    return (isinstance(value, str) and 0 < len(value) <= 253
            and all(storage._identifier(label) for label in value.split('.')))


def _required_loader_subjects(value):
    """Validate one bounded observation group with globally numbered ranks."""
    if not isinstance(value, dict) or not 0 < len(value) <= _MAX_LOADER_SUBJECTS:
        raise InputError('bounded required loader subject map required')
    ranks = set()
    for name, subject in value.items():
        if (not storage._identifier(name) or not isinstance(subject, dict)
                or subject.keys() != {'role', 'host', 'rank'}
                or subject['role'] not in ('worker', 'python_host', 'mpi_launcher', 'mpi_rank', 'inert_probe')
                or not _loader_host(subject['host'])):
            raise InputError('invalid loader observation subject')
        rank = subject['rank']
        if subject['role'] == 'mpi_rank':
            if type(rank) is not int or not 0 <= rank < 2**31 or rank in ranks:
                raise InputError('unique nonnegative global MPI ranks required')
            ranks.add(rank)
        elif rank is not None:
            raise InputError('rank is only applicable to MPI rank subjects')
    return value


def _required_loads_by_role(value, subjects, directory, files, shared_cache):
    """Resolve optional role overrides against the same fixed inventory."""
    declared_roles = {subject['role'] for subject in (subjects or {}).values()}
    if not isinstance(value, dict) or not value or not value.keys() <= declared_roles:
        raise InputError('role load overrides need declared loader roles')
    permitted = {
        'files': files,
        'shared_cache_images': shared_cache['images'] if shared_cache is not None else {},
    }
    result = {}
    for role, overrides in value.items():
        if not isinstance(overrides, dict) or not overrides or not overrides.keys() <= permitted.keys():
            raise InputError('role load override needs files or shared_cache_images')
        selected = {}
        for key, paths in overrides.items():
            members = permitted[key]
            if (not isinstance(paths, list) or len(paths) > len(members)
                    or any(not isinstance(path, str) or path not in members for path in paths)
                    or len(set(paths)) != len(paths)):
                raise InputError('role loads must be unique declared inventory members')
            selected[key] = sorted(paths)
        if 'files' in selected:
            selected['files'] = [str(Path(directory) / name) for name in selected['files']]
        if 'shared_cache_images' in selected and shared_cache is None:
            raise InputError('role cache image override needs a shared cache declaration')
        result[role] = selected
    return result


def _validate_loader_runtime_bindings(bindings):
    """Check fixed executable and manifest digests for every loader subject."""
    if not isinstance(bindings, dict) or not 0 < len(bindings) <= _MAX_LOADER_SUBJECTS:
        raise InputError('bounded loader runtime binding map required')
    subjects = {}
    digest_fields = {'runtime_sha256', 'runtime_manifest_sha256'}
    subject_fields = {'role', 'host', 'rank'}
    for subject_id, binding in bindings.items():
        if (not isinstance(binding, dict)
                or binding.keys() != digest_fields | subject_fields
                or any(not isinstance(binding[key], str)
                       or storage._SHA.fullmatch(binding[key]) is None
                       for key in digest_fields)):
            raise InputError('loader runtime binding needs executable and manifest SHA256')
        subjects[subject_id] = {key: binding[key] for key in subject_fields}
    _required_loader_subjects(subjects)


def _observation_manifest_path(directory, expected_sha256):
    if directory is None and expected_sha256 is None:
        return None
    if (not isinstance(directory, (str, Path)) or not Path(directory).is_absolute()
            or '..' in Path(directory).parts or chr(0) in str(directory)
            or not isinstance(expected_sha256, str) or storage._SHA.fullmatch(expected_sha256) is None):
        raise InputError('loader capture needs an absolute runtime directory and exact manifest SHA256')
    return Path(directory) / 'runtime.json'


def _sample_observation_manifest(path, expected_sha256, *, stage, subject=None, executable=None):
    from . import runtime

    check = inspect_runtime_file(str(path), expected_sha256, max_bytes=storage._MANIFEST_LIMIT)
    summary = {'stage': stage, 'status': check['status']}
    if check['status'] != 'match':
        return {**summary, 'reason': 'runtime_manifest_' + check['status']}
    if stage == 'before':
        reason = 'runtime_manifest_refused'
        try:
            root = storage._open_dir(path.parent)
            try:
                raw, manifest = storage._read(root, path.name)
            finally:
                os.close(root)
            if hashlib.sha256(raw).hexdigest() != expected_sha256:
                return {**summary, 'status': 'changed', 'reason': 'runtime_manifest_changed'}
            if subject is not None:
                reason = 'runtime_manifest_subjects_refused'
                subjects = _required_loader_subjects(manifest.get('required_loader_subjects'))
                identifier = subject['id']
                if identifier not in subjects or subject != {'id': identifier, **subjects[identifier]}:
                    return {**summary, 'status': 'refused', 'reason': 'runtime_manifest_subject_differs'}
            if executable is not None:
                reason = 'runtime_manifest_refused'
                files = runtime._validate_runtime_metadata(manifest)
                name = manifest['executable']
                actual = (path.parent / runtime._relative(name), files[name])
                if actual != executable:
                    return {**summary, 'status': 'refused', 'reason': 'runtime_manifest_executable_differs'}
        except OSError:
            return {**summary, 'status': 'unreadable', 'reason': 'runtime_manifest_unreadable'}
        except (ValueError, TypeError, KeyError, AttributeError, runtime.RuntimeUnavailable):
            return {**summary, 'status': 'refused', 'reason': reason}
    return {**summary, 'file_identity': check['observed_file_identity']}


def _recorded_observation_manifest(observation, expected_sha256):
    recorded = observation.get('runtime_manifest_sha256')
    result = {'expected_sha256': expected_sha256, 'recorded_sha256': None}
    if 'runtime_manifest_sha256' not in observation:
        return {**result, 'status': 'unverified', 'reason': 'saved_observation_manifest_digest_missing'}
    if not isinstance(recorded, str) or storage._SHA.fullmatch(recorded) is None:
        return {**result, 'status': 'invalid', 'reason': 'saved_observation_manifest_digest_invalid'}
    result['recorded_sha256'] = recorded
    if recorded != expected_sha256:
        return {**result, 'status': 'mismatch', 'reason': 'saved_observation_manifest_digest_differs'}
    return {**result, 'status': 'recorded_match', 'reason': None}


def inspect_runtime_inventory(directory, expected_manifest_sha256, *, host=None,
                              max_file_bytes=2**31, expected_executable_sha256=None):
    """Inspect only a pinned runtime.json inventory, without loading a runtime.

    Each file is a separate transient observation, not an atomic bundle snapshot.
    Unlisted files and actual dynamic loader resolution are not inspected.
    The caller-supplied manifest digest is not authenticated execution metadata.
    When supplied, the executable digest must match the manifest's executable entry
    before reading any inventory member.
    """
    from . import runtime

    if (expected_executable_sha256 is not None
            and (not isinstance(expected_executable_sha256, str)
                 or storage._SHA.fullmatch(expected_executable_sha256) is None)):
        raise InputError('exact expected executable SHA256 required')
    manifest_path = str(Path(directory) / 'runtime.json')
    initial = inspect_runtime_file(
        manifest_path, expected_manifest_sha256,
        max_bytes=storage._MANIFEST_LIMIT)
    if type(max_file_bytes) is not int or not 0 <= max_file_bytes <= 2**63 - 1:
        raise InputError('nonnegative per-file capacity required')
    result = {
        'status': 'not_checked',
        'scope': 'recorded_inventory_only',
        'manifest_check': initial,
        'files': [],
        'required_load_paths': [],
        'executable_path': None,
        'required_shared_cache': None,
        'required_loader_subjects': None,
        'required_loads_by_role': {},
        'recorded_file_bytes_matched': False,
        'digest_source': 'caller_unverified',
        'not_checked': [
            'unlisted_files',
            'actual_dynamic_load_targets',
            'environment_and_system_libraries',
            'atomic_bundle_snapshot',
            'protection_against_later_changes',
            'execution_record_binding',
            'independent_human_review',
        ],
        'protected_runtime_verified': False,
        'execution_authorized': False,
        'retry_authorized': False,
    }
    if initial['status'] != 'match':
        return result
    root = None
    try:
        root = storage._open_dir(directory)
        raw, metadata = storage._read(root, 'runtime.json')
        if hashlib.sha256(raw).hexdigest() != expected_manifest_sha256:
            result['status'] = 'changed'
            return result
        if not isinstance(metadata, dict):
            raise InputError('runtime metadata object required')
        files = runtime._validate_runtime_metadata(metadata, host=host)
        if not 0 < len(files) <= 1024:
            raise InputError('runtime inventory requires 1 to 1024 files')
        for name, digest in files.items():
            runtime._relative(name)
            if (name == 'runtime.json' or not isinstance(digest, str)
                    or storage._SHA.fullmatch(digest) is None):
                raise InputError('invalid runtime inventory digest or reserved path')
        declared_loads = metadata.get('required_load_paths', [])
        if (not isinstance(declared_loads, list) or len(declared_loads) > len(files)
                or any(not isinstance(name, str) or name not in files for name in declared_loads)
                or len(set(declared_loads)) != len(declared_loads)):
            raise InputError('required load paths must be unique members of the runtime inventory')
        required_cache = None
        if 'required_shared_cache' in metadata:
            required_cache = _required_shared_cache(metadata['required_shared_cache'])
        required_subjects = None
        if 'required_loader_subjects' in metadata:
            required_subjects = _required_loader_subjects(metadata['required_loader_subjects'])
        role_loads = {}
        if 'required_loads_by_role' in metadata:
            role_loads = _required_loads_by_role(
                metadata['required_loads_by_role'], required_subjects, directory, files, required_cache,
            )
        if (expected_executable_sha256 is not None
                and files[metadata['executable']] != expected_executable_sha256):
            result['status'] = 'different_executable'
            return result
        for name, digest in sorted(files.items()):
            result['files'].append(inspect_runtime_file(
                str(Path(directory) / name), digest, max_bytes=max_file_bytes))
        result['manifest_check'] = inspect_runtime_file(
            manifest_path, expected_manifest_sha256,
            max_bytes=storage._MANIFEST_LIMIT)
        if result['manifest_check']['status'] != 'match':
            result['status'] = 'changed'
            return result
        result['executable_path'] = str(Path(directory) / metadata['executable'])
        result['required_load_paths'] = [
            str(Path(directory) / name)
            for name in sorted(set(declared_loads) | {metadata['executable']})
        ]
        result['required_shared_cache'] = required_cache
        result['required_loader_subjects'] = required_subjects
        result['required_loads_by_role'] = role_loads
        matched = all(item['file_bytes_matched'] for item in result['files'])
        result['recorded_file_bytes_matched'] = matched
        result['status'] = 'match' if matched else 'incomplete'
    except OSError:
        result['status'] = 'unreadable'
    except (ValueError, TypeError, KeyError, AttributeError, runtime.RuntimeUnavailable):
        result['status'] = 'refused'
    finally:
        if root is not None:
            os.close(root)
    return result
