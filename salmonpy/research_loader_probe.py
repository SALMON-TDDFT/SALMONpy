"""Observe dyld inside one fixed, inert Darwin child."""
from collections import Counter
import ctypes
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading

from .errors import InputError
from .research_os_writers import _process_identity
from .research_loader_regions import _header_reader, inspect_regions, path_metadata
from .research_loader_cache import observe_shared_cache


_FIXTURE = '/usr/lib/libncurses.5.4.dylib'
_MAX_IMAGES = 2048
_MAX_FRAME = 2 * 1024**2
_TIMEOUT = 5
_SNAPSHOT_TIMEOUT = 45
_CHILD_SOURCE = 'child_dyld_image_names'
_HOST_SOURCE = 'darwin_current_python_dyld'
_MPI_SOURCE = 'darwin_current_mpi_rank_dyld'
_WORKER_TEXT_SOURCE = 'darwin_current_worker_main_text'


def _images():
    dyld = ctypes.CDLL(None)
    count = dyld._dyld_image_count
    count.argtypes = []
    count.restype = ctypes.c_uint32
    name = dyld._dyld_get_image_name
    name.argtypes = [ctypes.c_uint32]
    name.restype = ctypes.c_char_p
    header = dyld._dyld_get_image_header
    header.argtypes = [ctypes.c_uint32]
    header.restype = ctypes.c_void_p
    slide = dyld._dyld_get_image_vmaddr_slide
    slide.argtypes = [ctypes.c_uint32]
    slide.restype = ctypes.c_ssize_t
    cache = getattr(dyld, '_dyld_shared_cache_contains_path', None)
    if cache is not None:
        cache.argtypes = [ctypes.c_char_p]
        cache.restype = ctypes.c_bool

    def snapshot():
        size = count()
        if not 0 < size <= _MAX_IMAGES:
            raise InputError('dyld image count is outside the probe bounds')
        images = []
        for index in range(size):
            raw = name(index)
            if not raw:
                raise InputError('dyld image name was unavailable')
            images.append({
                'name': os.fsdecode(raw),
                'address': header(index),
                'slide': slide(index),
                'shared_cache_member': cache(raw) if cache is not None else None,
            })
        if count() != size:
            raise InputError('dyld image list changed')
        return images

    first = snapshot()
    if first != snapshot():
        raise InputError('dyld image list differed between snapshots')
    return first


def _inspect_images(images):
    """Sample the current process images without loading any target image."""
    read_header = _header_reader()
    sampled = []
    for image in images:
        item = {key: image[key] for key in ('name', 'address', 'shared_cache_member')}
        if item['shared_cache_member'] is not True:
            item['memory_header'] = read_header(item['address'], image['slide'])
        sampled.append(item)
    return sampled, observe_shared_cache(sampled)


def _send(channel, value):
    raw = json.dumps(value, allow_nan=False).encode('ascii') + b'\n'
    if len(raw) > _MAX_FRAME:
        raise InputError('loader probe frame exceeds bounds')
    channel.sendall(raw)


def _receive(stream):
    frame = stream.readline(_MAX_FRAME + 1)
    if not frame.endswith(b'\n') or len(frame) > _MAX_FRAME:
        raise InputError('loader probe frame missing or exceeds bounds')
    return json.loads(frame)


def _child(channel):
    with channel.makefile('rb') as stream:
        start = {
            'loader_subject': _inert_subject(),
            'child_identity': _process_identity(os.getpid()),
        }
        _send(channel, start)
        if _receive(stream) != 'observe':
            raise InputError('loader probe start handshake failed')
        before = _images()
        library = ctypes.CDLL(_FIXTURE)
        after, cache = _inspect_images(_images())
        _send(channel, {
            'before': [image['name'] for image in before],
            'after': after,
            'shared_cache': cache,
            'loader_subject': _inert_subject(),
        })
        if _receive(stream) != 'finish':
            raise InputError('loader probe finish handshake failed')
        # Keep the fixture handle alive through the final handshake.
        return library


def _local_subject(identifier, role):
    from .research_runtime_files import _loader_host

    host = socket.gethostname()
    if not _loader_host(host):
        raise InputError('local hostname is unavailable or outside observation format')
    return {'id': identifier, 'role': role, 'host': host, 'rank': None}


def _inert_subject():
    return _local_subject('inert-probe', 'inert_probe')


def _verify_probe_start(pid, frame, expected_subject):
    if (not isinstance(frame, dict) or frame.keys() != {'loader_subject', 'child_identity'}
            or frame['loader_subject'] != expected_subject):
        raise InputError('inert loader probe subject disagrees at start')
    return _verify_identity(pid, frame['child_identity'])


def _verify_probe_snapshots(frame, expected_subject):
    if (not isinstance(frame, dict)
            or frame.keys() != {'before', 'after', 'shared_cache', 'loader_subject'}):
        raise InputError('invalid loader snapshot frame')
    if frame['loader_subject'] != expected_subject or _inert_subject() != expected_subject:
        raise InputError('inert loader probe subject changed at observation')


def _verify_identity(pid, claimed):
    observed = _process_identity(pid)
    if observed != claimed or observed['parent_pid'] != os.getpid():
        raise InputError('loader probe child identity changed or disagrees')
    return observed


def _compare(observation):
    if not isinstance(observation, dict) or observation.keys() != {'before', 'after'}:
        raise InputError('loader probe requires both snapshots')
    for names in observation.values():
        if (not isinstance(names, list) or not 0 < len(names) <= _MAX_IMAGES
                or any(not isinstance(name, str) or not name for name in names)):
            raise InputError('invalid loader image list')
    before = set(observation['before'])
    after = set(observation['after'])
    added = sorted(after - before)
    return {
        'status': 'observed' if _FIXTURE in added else 'fixture_not_newly_observed',
        'before': sorted(before),
        'after': sorted(after),
        'added': added,
        'removed': sorted(before - after),
        'additional_images': [name for name in added if name != _FIXTURE],
        'unresolved_image_names': sorted(name for name in before | after if not name.startswith('/')),
    }


def observe_inert_child():
    """Launch one fixed Python child on Darwin and compare two dyld snapshots."""
    result = {
        'status': 'unavailable',
        'source': _CHILD_SOURCE,
        'fixture': _FIXTURE,
        'execution_authorized': False,
        'retry_authorized': False,
        'not_checked': [
            'mapped_bytes_outside_checked_text_ranges',
            'image_segments_beyond_header_region',
            'continuous_load_history',
            'production_worker_or_rank_coverage',
            'protected_runtime',
        ],
    }
    if sys.platform != 'darwin':
        return {**result, 'reason': 'Darwin loader observer unavailable'}
    parent, child = socket.socketpair()
    with parent, child:
        parent.settimeout(_TIMEOUT)
        package_root = str(Path(__file__).resolve().parents[1])
        code = (
            'import socket,sys; sys.path.insert(0, sys.argv[1]); '
            'from salmonpy.research_loader_probe import _child; '
            'with_socket = socket.socket(fileno=int(sys.argv[2])); '
            'with_socket.settimeout(5); _child(with_socket)'
        )
        command = [sys.executable, '-E', '-B', '-c', code, package_root, str(child.fileno())]
        stage = 'local_subject'
        try:
            expected_subject = _inert_subject()
            stage = 'launch'
            with subprocess.Popen(command, cwd='/', pass_fds=(child.fileno(),),
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL) as process:
                child.close()
                try:
                    with parent.makefile('rb') as stream:
                        stage = 'initial_identity'
                        identity = _verify_probe_start(process.pid, _receive(stream), expected_subject)
                        _send(parent, 'observe')
                        stage = 'snapshots'
                        parent.settimeout(_SNAPSHOT_TIMEOUT)
                        observed = _receive(stream)
                        parent.settimeout(_TIMEOUT)
                        stage = 'final_identity'
                        _verify_identity(process.pid, identity)
                        _verify_probe_snapshots(observed, expected_subject)
                        stage = 'mapped_regions'
                        regions = inspect_regions(process.pid, observed['after'], max_images=_MAX_IMAGES)
                        _verify_identity(process.pid, identity)
                        comparison = _compare({
                            'before': observed['before'],
                            'after': [image['name'] for image in observed['after']],
                        })
                        _send(parent, 'finish')
                    stage = 'child_exit'
                    if process.wait(timeout=_TIMEOUT) != 0:
                        raise InputError('loader probe child exited unsuccessfully')
                    return {
                        **result,
                        **comparison,
                        'child_identity': identity,
                        'loader_subject': expected_subject,
                        'mapped_file_checks': regions,
                        'shared_cache': observed['shared_cache'],
                    }
                finally:
                    if process.poll() is None:
                        process.kill()
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            return {**result, 'stage': stage, 'reason': str(error)}


def observe_current_python(*, runtime_directory=None, runtime_manifest_sha256=None):
    """Explicitly sample the calling Python process on Darwin."""
    return _observe_current_process(
        _HOST_SOURCE, lambda: (_local_subject('python-host', 'python_host'), {}),
        runtime_directory=runtime_directory, runtime_manifest_sha256=runtime_manifest_sha256,
    )


def observe_current_mpi_rank(*, runtime_directory=None, runtime_manifest_sha256=None):
    """Sample a Darwin rank whose caller has already initialized mpi4py."""
    return _observe_current_process(
        _MPI_SOURCE, _current_mpi_subject,
        runtime_directory=runtime_directory, runtime_manifest_sha256=runtime_manifest_sha256,
    )


def observe_current_worker_text(*, runtime_directory, runtime_manifest_sha256, loader_subject_id):
    """Sample only the calling worker's main executable using its own task."""
    from .research_sealing import _identifier

    if runtime_directory is None or runtime_manifest_sha256 is None or not _identifier(loader_subject_id):
        raise InputError('worker text observation requires a fixed manifest and registered subject')
    return _observe_current_process(
        _WORKER_TEXT_SOURCE, lambda: (_local_subject(loader_subject_id, 'worker'), {}),
        runtime_directory=runtime_directory, runtime_manifest_sha256=runtime_manifest_sha256,
    )


def save_loader_observation(directory, observation):
    """Publish a saved observation once and return a report reference.

    The caller supplies a new per-attempt root that already exists. A reserved
    subject directory is never reused. This is local, unauthenticated evidence.
    """
    from . import research_sealing as storage
    from .research_runtime_files import _required_loader_subjects

    # Validate the serialized snapshot that will be written.
    try:
        raw = (json.dumps(observation, allow_nan=False, sort_keys=True) + '\n').encode('ascii')
    except (ValueError, TypeError, RecursionError) as error:
        raise InputError('invalid loader observation') from error
    if len(raw) > storage._MANIFEST_LIMIT:
        raise InputError('loader observation exceeds report read limit')
    frozen = json.loads(raw)
    if not _is_loader_observation(frozen):
        raise InputError('available loader observation required')
    if 'runtime_manifest_sha256' in frozen:
        digest = frozen['runtime_manifest_sha256']
        if not isinstance(digest, str) or storage._SHA.fullmatch(digest) is None:
            raise InputError('invalid recorded loader manifest SHA256')
    subject = frozen.get('loader_subject')
    if not isinstance(subject, dict) or subject.keys() != {'id', 'role', 'host', 'rank'}:
        raise InputError('loader observation subject is missing or invalid')
    identifier = subject['id']
    if not storage._identifier(identifier):
        raise InputError('invalid loader observation subject ID')
    _required_loader_subjects({identifier: {key: subject[key] for key in ('role', 'host', 'rank')}})
    identity, reason = _claimed_loader_subject(frozen, subject)
    if identity is None:
        raise InputError(reason)
    _compare({key: frozen.get(key) for key in ('before', 'after')})

    root = storage._open_dir(directory)
    reservation = None
    try:
        # mkdir is exclusive even if an existing subject name is a link.
        os.mkdir(identifier, mode=0o700, dir_fd=root)
        reservation = storage._child(root, identifier)
        storage._sync(root)
        storage._write(reservation, '.observation.pending', raw)
        os.rename('.observation.pending', 'observation.json', src_dir_fd=reservation,
                  dst_dir_fd=reservation)
        storage._sync(reservation)
    finally:
        if reservation is not None:
            os.close(reservation)
        os.close(root)
    return {
        'subject_id': identifier,
        'path': str(Path(directory) / identifier / 'observation.json'),
        'sha256': hashlib.sha256(raw).hexdigest(),
    }


def save_current_mpi_rank_observation(directory, *, runtime_directory=None, runtime_manifest_sha256=None):
    """Observe the active calling rank and save it once without MPI communication."""
    observation = observe_current_mpi_rank(
        runtime_directory=runtime_directory, runtime_manifest_sha256=runtime_manifest_sha256,
    )
    result = {'observation': observation, 'reference': None}
    if observation['status'] == 'observed':
        result['reference'] = save_loader_observation(directory, observation)
    return result


def inspect_saved_loader_observations(directory, expected_subjects):
    """Inspect explicit subjects in an attempt root and assemble report references."""
    from . import research_sealing as storage
    from .research_runtime_files import _required_loader_subjects

    subjects = _required_loader_subjects(expected_subjects)
    result = {
        'status': 'not_checked',
        'reason': 'attempt_root_unavailable',
        'subjects': [],
        'references': [],
        'observation_authenticated': False,
        'execution_authorized': False,
        'retry_authorized': False,
    }
    try:
        root = storage._open_dir(directory)
    except (OSError, InputError):
        return result
    try:
        for identifier, subject in sorted(subjects.items()):
            row, digest = _inspect_published_loader_observation(root, identifier, subject)
            result['subjects'].append({'subject_id': identifier, **row})
            if digest is not None:
                result['references'].append({
                    'subject_id': identifier,
                    'path': str(Path(directory) / identifier / 'observation.json'),
                    'sha256': digest,
                })
    finally:
        os.close(root)
    complete = len(result['references']) == len(subjects)
    result['status'] = 'all_references_available' if complete else 'incomplete'
    result['reason'] = None if complete else 'some_subject_references_unavailable'
    return result


def _inspect_published_loader_observation(root, identifier, subject):
    from . import research_sealing as storage

    def unavailable(status, reason):
        return {'status': status, 'reason': reason}, None

    try:
        reservation = storage._child(root, identifier)
    except FileNotFoundError:
        return unavailable('missing', 'subject_directory_missing')
    except OSError:
        return unavailable('unreadable', 'subject_directory_unreadable')
    try:
        try:
            os.stat('.observation.pending', dir_fd=reservation, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            return unavailable('pending', 'publication_pending')
        try:
            raw, observation = storage._read(reservation, 'observation.json')
        except FileNotFoundError:
            return unavailable('incomplete', 'reserved_subject_without_final_record')
        if not _is_loader_observation(observation):
            return unavailable('refused', 'loader_observation_unavailable')
        identity, reason = _claimed_loader_subject(observation, {'id': identifier, **subject})
        if identity is None:
            return unavailable('refused', reason)
        _compare({key: observation.get(key) for key in ('before', 'after')})
        return {'status': 'available', 'reason': None}, hashlib.sha256(raw).hexdigest()
    except OSError:
        return unavailable('unreadable', 'observation_unreadable')
    except InputError:
        return unavailable('refused', 'invalid_observation_record')
    finally:
        os.close(reservation)


def _current_mpi_subject():
    # Importing mpi4py.MPI may initialize MPI. Consult only the caller's live module.
    mpi = sys.modules.get('mpi4py.MPI')
    if mpi is None:
        raise InputError('caller-owned MPI module is not loaded')
    if threading.current_thread() is not threading.main_thread():
        raise InputError('MPI loader observation requires the main Python thread')
    if not mpi.Is_initialized() or mpi.Is_finalized():
        raise InputError('caller-owned MPI is not active')
    if not mpi.Is_thread_main():
        raise InputError('MPI loader observation requires the MPI main thread')
    world = mpi.COMM_WORLD
    rank, size = world.Get_rank(), world.Get_size()
    if type(rank) is not int or type(size) is not int or not 0 <= rank < size < 2**31:
        raise InputError('invalid MPI world rank or size')
    subject = _local_subject(f'mpi-rank-{rank}', 'mpi_rank')
    subject['rank'] = rank
    return subject, {'mpi_world_size': size}


def _python_executable_path(pid, stage):
    from .research_worker_image import _process_image_path

    try:
        return {'status': 'observed', 'path': _process_image_path(pid)}
    except (OSError, InputError) as error:
        return {
            'status': 'unavailable', 'stage': stage,
            'reason': 'python_executable_path_query_failed', 'detail': str(error),
        }


def _recheck_python_executable(pid, before):
    after = _python_executable_path(pid, 'after')
    if after['status'] == 'observed' and after['path'] != before['path']:
        return {'status': 'changed', 'reason': 'python_executable_path_changed'}
    return after

def _observe_current_process(source, read_subject, *, runtime_directory=None, runtime_manifest_sha256=None):
    from .research_runtime_files import _observation_manifest_path, _sample_observation_manifest

    manifest = _observation_manifest_path(runtime_directory, runtime_manifest_sha256)
    result = {
        'status': 'unavailable',
        'source': source,
        'scope': 'already_loaded_images_in_calling_process',
        'execution_authorized': False,
        'retry_authorized': False,
        'not_checked': [
            'mapped_bytes_outside_checked_text_ranges',
            'continuous_load_history',
            'production_worker_or_rank_coverage',
            'protected_runtime',
        ],
    }
    if sys.platform != 'darwin':
        return {**result, 'reason': 'Darwin loader observer unavailable'}
    pid = os.getpid()
    try:
        subject, scope = read_subject()
        identity = _process_identity(pid)
        if manifest is not None:
            initial_manifest = _sample_observation_manifest(
                manifest, runtime_manifest_sha256, subject=subject, stage='before',
            )
            if initial_manifest['status'] != 'match':
                return {**result, 'reason': initial_manifest['reason'], 'manifest_capture': initial_manifest}

        if source in (_HOST_SOURCE, _WORKER_TEXT_SOURCE):
            main = _python_executable_path(pid, 'before')
        before = _images()
        if source == _WORKER_TEXT_SOURCE:
            if main['status'] != 'observed':
                return {**result, 'reason': main['reason'], 'main_executable': main}
            selected = [image for image in before if image['name'] == main['path']]
            if len(selected) != 1:
                return {**result, 'reason': 'worker_main_image_missing_or_ambiguous'}
            read_header = _header_reader()
            image = selected[0]
            sampled = [{key: image[key] for key in ('name', 'address', 'shared_cache_member')}]
            sampled[0]['memory_header'] = read_header(image['address'], image['slide'])
            cache = None
        else:
            sampled, cache = _inspect_images(before)
        mapped = inspect_regions(pid, sampled, max_images=_MAX_IMAGES)
        after = _images()
        if read_subject() != (subject, scope) or _process_identity(pid) != identity:
            raise InputError('loader subject or process identity changed')
        if after != before:
            raise InputError('Python host image table changed during sampling')
        if source in (_HOST_SOURCE, _WORKER_TEXT_SOURCE):
            if main['status'] == 'observed':
                main = _recheck_python_executable(pid, main)
            result['main_executable'] = main
        if source == _WORKER_TEXT_SOURCE and main['status'] == 'observed' and image['address'] is not None:
            result['main_text_address'] = image['address']
        if manifest is not None:
            final_manifest = _sample_observation_manifest(
                manifest, runtime_manifest_sha256, subject=subject, stage='after',
            )
            if final_manifest['status'] != 'match':
                return {**result, 'reason': final_manifest['reason'], 'manifest_capture': final_manifest}
            if initial_manifest['file_identity'] != final_manifest['file_identity']:
                reason = 'runtime_manifest_file_identity_changed'
                return {**result, 'reason': reason, 'manifest_capture': {
                    'stage': 'after', 'status': 'changed', 'reason': reason,
                }}
            result['runtime_manifest_sha256'] = runtime_manifest_sha256
            result['manifest_capture'] = {
                'status': 'match_before_and_after', 'file_identity': final_manifest['file_identity'],
            }
    except (AttributeError, OSError, RuntimeError, ValueError) as error:
        return {**result, 'reason': str(error)}
    return {
        **result,
        'status': 'observed',
        'process_identity': identity,
        'loader_subject': subject,
        **scope,
        'before': [image['name'] for image in before],
        'after': [image['name'] for image in after],
        'mapped_file_checks': mapped,
        'shared_cache': cache,
    }


def _is_loader_observation(value):
    if not isinstance(value, dict):
        return False
    if value.get('source') == _HOST_SOURCE:
        subject = value.get('loader_subject')
        return (value.get('status') == 'observed' and isinstance(subject, dict)
                and subject.get('id') == 'python-host' and subject.get('role') == 'python_host'
                and subject.get('rank') is None)
    if value.get('source') == _MPI_SOURCE:
        subject = value.get('loader_subject')
        size = value.get('mpi_world_size')
        if value.get('status') != 'observed' or not isinstance(subject, dict):
            return False
        rank = subject.get('rank')
        return (subject.get('role') == 'mpi_rank' and type(rank) is int and type(size) is int
                and 0 <= rank < size < 2**31 and subject.get('id') == f'mpi-rank-{rank}')
    return (value.get('source') == _CHILD_SOURCE
            and value.get('status') in ('observed', 'fixture_not_newly_observed'))


def compare_observed_runtime(observation, directory, expected_manifest_sha256, *,
                             host=None, max_file_bytes=2**31, expected_executable_sha256=None):
    """Compare the names from two loader snapshots with a pinned inventory.

    A name match can be paired with a current disk read, but cannot establish
    which bytes were mapped by the loader. No process is launched here.
    """
    from .research_runtime_files import inspect_runtime_inventory

    result = {
        'status': 'not_checked',
        'reason': 'loader_observation_unavailable',
        'inventory': None,
        'images': [],
        'recorded_paths_not_observed': [],
        'execution_authorized': False,
        'retry_authorized': False,
        'protected_runtime_verified': False,
        'not_checked': [
            'mapped_bytes_outside_checked_text_ranges',
            'image_segments_beyond_header_region',
            'unlisted_file_bytes',
            'continuous_load_history',
            'production_worker_or_rank_coverage',
            'observation_authenticity',
        ],
    }
    if not _is_loader_observation(observation):
        return result
    snapshots = _compare({key: observation.get(key) for key in ('before', 'after')})
    before = set(snapshots['before'])
    after = set(snapshots['after'])
    inventory = inspect_runtime_inventory(
        directory, expected_manifest_sha256, host=host, max_file_bytes=max_file_bytes,
        expected_executable_sha256=expected_executable_sha256)
    result['inventory'] = inventory
    if inventory['status'] not in ('match', 'incomplete'):
        result['reason'] = 'runtime_inventory_unavailable'
        return result

    files = {item['path']: item for item in inventory['files']}
    observed_paths = set()
    mapping_by_name = {}
    for check in observation.get('mapped_file_checks', []):
        mapping_by_name.setdefault(check['image_name'], []).append(check)
    for name in sorted(before | after):
        member = None
        if not name.startswith('/') or '..' in name.split('/') or '\x00' in name:
            membership = 'unresolved_name'
            disk_status = 'not_checked'
        else:
            path = Path(name)
            member = files.get(str(path))
            if member is None:
                membership = 'unlisted'
                disk_status, _ = path_metadata(name)
            else:
                observed_paths.add(str(path))
                membership = 'listed'
                disk_status = member['status']
        result['images'].append({
            'image_name': name,
            'observed_before': name in before,
            'observed_after': name in after,
            'manifest_membership': membership,
            'disk_status': disk_status,
            'recorded_path': member['path'] if member is not None else None,
            'mapped_file_checks': mapping_by_name.get(name, []),
        })
    result['recorded_paths_not_observed'] = sorted(files.keys() - observed_paths)
    result['status'] = 'compared'
    result['reason'] = None
    return result


def summarize_saved_text_observation(path, expected_sha256, inventory, *,
                                     expected_subject=None, expected_manifest_sha256=None):
    """Read saved evidence for required paths; never launch or authenticate a child."""
    from . import research_sealing as storage
    from .research import _digest

    result = {
        'status': 'not_checked',
        'reason': 'runtime_inventory_unavailable',
        'source': 'caller_supplied_saved_probe',
        'observation_authenticated': False,
        'production_runtime_verified': False,
        'execution_authorized': False,
        'retry_authorized': False,
        'required_files': [],
    }
    if inventory['status'] not in ('match', 'incomplete'):
        return result
    if expected_subject is not None:
        subject_id = expected_subject.get('id') if isinstance(expected_subject, dict) else None
        subjects = inventory.get('required_loader_subjects') or {}
        registered = subjects.get(subject_id) if isinstance(subject_id, str) else None
        if registered is None or expected_subject != {'id': subject_id, **registered}:
            return {**result, 'reason': 'expected_loader_subject_not_registered'}
    source = Path(path)
    try:
        parent = storage._open_dir(str(source.parent))
        try:
            raw, observation = storage._read(parent, source.name)
        finally:
            os.close(parent)
        if _digest(raw) != expected_sha256:
            return {**result, 'reason': 'observation_sha256_mismatch'}
    except OSError:
        return {**result, 'reason': 'observation_unreadable'}
    except InputError:
        return {**result, 'reason': 'observation_refused'}
    if not _is_loader_observation(observation):
        return {**result, 'reason': 'observation_unavailable'}
    if expected_subject is not None:
        process, reason = _claimed_loader_subject(observation, expected_subject)
        if process is None:
            return {**result, 'reason': reason}
        result['claimed_process_identity'] = process
        if observation['source'] == _MPI_SOURCE:
            result['claimed_mpi_world_size'] = observation['mpi_world_size']
    if expected_manifest_sha256 is not None:
        from .research_runtime_files import _recorded_observation_manifest

        binding = _recorded_observation_manifest(observation, expected_manifest_sha256)
        result['manifest_binding'] = binding
        if binding['status'] in ('invalid', 'mismatch'):
            return {**result, 'reason': binding['reason']}

    try:
        snapshots = _compare({key: observation.get(key) for key in ('before', 'after')})
    except InputError:
        return {**result, 'reason': 'invalid_loader_snapshots'}
    mapped = observation.get('mapped_file_checks', [])
    if (not isinstance(mapped, list) or len(mapped) > _MAX_IMAGES
            or any(not isinstance(item, dict) or not isinstance(item.get('image_name'), str)
                   for item in mapped)):
        return {**result, 'reason': 'invalid_mapped_file_records'}

    after = set(snapshots['after'])
    role = expected_subject['role'] if expected_subject is not None else None
    role_loads = inventory.get('required_loads_by_role', {}).get(role, {})
    result['required_load_scope'] = {
        'role': role,
        'files': 'role' if 'files' in role_loads else 'default',
        'shared_cache_images': 'role' if 'shared_cache_images' in role_loads else 'default',
    }
    by_name = {}
    for item in mapped:
        by_name.setdefault(item['image_name'], []).append(item)
    files = {item['path']: item for item in inventory['files']}
    if observation['source'] == _HOST_SOURCE:
        result['main_executable_check'] = _compare_saved_python_executable(
            observation.get('main_executable'), inventory['executable_path'], files, after, by_name,
        )
    for name in role_loads.get('files', inventory['required_load_paths']):
        status, reason = _required_text_status(name in after, by_name.get(name, []), storage._SHA)
        result['required_files'].append({
            'path': name,
            'status': status,
            'reason': reason,
            'current_manifest_file_status': files[name]['status'],
        })
    result['observed_image_scope'] = _observed_image_scope(
        snapshots, files, inventory.get('required_shared_cache'))
    cache = inventory.get('required_shared_cache')
    if cache is not None:
        if 'shared_cache_images' in role_loads:
            cache = {
                **cache,
                'images': {
                    name: cache['images'][name] for name in role_loads['shared_cache_images']
                },
            }
        result['shared_cache'] = _summarize_cache_text(
            cache, after, observation.get('shared_cache'), storage._SHA)
    result['required_text_status_counts'] = {
        'files': dict(Counter(row['status'] for row in result['required_files'])),
        'shared_cache_images': (
            dict(Counter(row['status'] for row in result['shared_cache']['required_images']))
            if 'shared_cache' in result else None
        ),
        'current_manifest_files': dict(Counter(
            row['current_manifest_file_status'] for row in result['required_files']
        )),
    }
    result['status'] = 'compared_saved_observation'
    result['reason'] = None
    return result


def _observed_image_scope(snapshots, files, required_cache):
    """Compare recorded names without dereferencing names outside the inventory."""
    before = set(snapshots['before'])
    after = set(snapshots['after'])
    observed = before | after
    cache_names = required_cache['images'] if required_cache is not None else {}
    unresolved = {
        name for name in observed
        if not name.startswith('/') or chr(0) in name
        or any(part in ('', '.', '..') for part in name[1:].split('/'))
    }
    observed_files = (observed - unresolved) & files.keys()
    observed_cache = (observed - unresolved) & cache_names.keys()
    return {
        'observed_name_count': len(observed),
        'before_only_names': sorted(before - after),
        'observed_inventory_files': sorted(observed_files),
        'observed_declared_shared_cache_images': sorted(observed_cache),
        'unlisted_absolute_names': sorted(observed - unresolved - observed_files - observed_cache),
        'unresolved_names': sorted(unresolved),
    }


def _claimed_loader_subject(observation, expected):
    claimed = observation.get('loader_subject')
    if not isinstance(claimed, dict) or claimed.keys() != {'id', 'role', 'host', 'rank'}:
        return None, 'loader_subject_missing_or_invalid'
    if (claimed != expected
            or (claimed['rank'] is not None and type(claimed['rank']) is not int)):
        return None, 'loader_subject_differs'
    identity_field = 'child_identity' if observation['source'] == _CHILD_SOURCE else 'process_identity'
    identity = observation.get(identity_field)
    fields = {'pid', 'parent_pid', 'uid', 'start_sec', 'start_usec'}
    if (not isinstance(identity, dict) or identity.keys() != fields
            or any(type(value) is not int or value < 0 for value in identity.values())
            or not identity['pid'] or not identity['parent_pid'] or not identity['start_sec']
            or identity['start_usec'] >= 1_000_000):
        return None, 'invalid_claimed_process_identity'
    return {'host': claimed['host'], **identity}, None


def _loader_group_result():
    return {
        'status': 'not_checked',
        'reason': 'runtime_inventory_unavailable',
        'observation_authenticated': False,
        'production_runtime_verified': False,
        'execution_authorized': False,
        'retry_authorized': False,
        'subjects': [],
        'unexpected_subjects': [],
    }


def summarize_loader_runtime_group(references, bindings, directories, *,
                                   execution_matched, within_budget):
    """Compare each declared loader subject against its own fixed manifest."""
    result = _loader_group_result()
    result['manifest_scope'] = 'per_subject'
    if not execution_matched:
        return {**result, 'reason': 'fixed_execution_not_matched'}
    if not bindings:
        return {**result, 'reason': 'no_recorded_loader_runtime_bindings'}
    if not within_budget:
        return {**result, 'reason': 'report_loader_reference_limit'}

    references = {item['subject_id']: item for item in references}
    result['unexpected_subjects'] = sorted(references.keys() - bindings.keys())
    result['unexpected_runtime_directories'] = sorted(directories.keys() - bindings.keys())
    inventories = {}
    for name, binding in sorted(bindings.items()):
        row = _compare_bound_loader_runtime(
            name, binding, directories.get(name), references.get(name), inventories,
        )
        result['subjects'].append(row)
    return _finish_loader_group(result)


def _compare_bound_loader_runtime(name, binding, directory, reference, inventories):
    from .research_runtime_files import inspect_runtime_inventory

    subject = {key: binding[key] for key in ('role', 'host', 'rank')}
    manifest_sha256 = binding['runtime_manifest_sha256']
    executable_sha256 = binding['runtime_sha256']
    row = {
        'subject_id': name,
        **subject,
        'runtime_directory': directory,
        'expected_manifest_sha256': manifest_sha256,
        'expected_executable_sha256': executable_sha256,
        'status': 'missing',
        'reason': 'runtime_directory_missing',
    }
    if directory is None:
        return row

    key = (directory, manifest_sha256, executable_sha256)
    if key not in inventories:
        inventories[key] = inspect_runtime_inventory(
            directory, manifest_sha256, expected_executable_sha256=executable_sha256,
        )
    inventory = inventories[key]
    manifest_status = inventory['manifest_check']['status']
    row['runtime_inventory'] = {
        'status': inventory['status'],
        'manifest_status': manifest_status,
        'observed_manifest_sha256': inventory['manifest_check']['observed_sha256'],
        'executable_path': inventory['executable_path'],
    }
    if inventory['status'] not in ('match', 'incomplete'):
        reason = {
            'mismatch': 'runtime_manifest_sha256_mismatch',
            'changed': 'runtime_manifest_changed',
            'unreadable': 'runtime_manifest_unreadable',
            'refused': 'runtime_manifest_refused',
            'capacity_exceeded': 'runtime_manifest_capacity_exceeded',
        }.get(manifest_status, 'runtime_inventory_' + inventory['status'])
        return {**row, 'status': 'unverified', 'reason': reason}

    registered_subject = (inventory['required_loader_subjects'] or {}).get(name)
    if registered_subject is None:
        return {**row, 'status': 'unverified', 'reason': 'runtime_manifest_subject_missing'}
    if registered_subject != subject:
        return {**row, 'status': 'unverified', 'reason': 'runtime_manifest_subject_differs'}
    if reference is None:
        return {**row, 'reason': 'saved_observation_reference_missing'}
    kind = reference.get('kind', 'dyld')
    expected_subject = {'id': name, **subject}
    if kind == 'worker_image':
        if subject['role'] != 'worker':
            return {**row, 'status': 'unverified', 'reason': 'worker_image_observation_requires_worker_role'}
        compared = _compare_registered_worker_image(reference, inventory, expected_subject)
    else:
        compared = summarize_saved_text_observation(
            reference['path'], reference['sha256'], inventory,
            expected_subject=expected_subject, expected_manifest_sha256=manifest_sha256,
        )
    row.update(status=compared['status'], reason=compared['reason'], observation=compared,
               observation_kind=kind)
    if compared['status'] == 'compared_saved_observation':
        for binding in (compared.get('subject_binding'), compared['manifest_binding']):
            if binding is not None and binding['status'] != 'recorded_match':
                row.update(status='unverified', reason=binding['reason'])
                break
    return row


def _compare_registered_worker_image(reference, inventory, expected_subject):
    from .research_worker_image import summarize_saved_worker_image

    executable = next(
        item for item in inventory['files'] if item['path'] == inventory['executable_path']
    )
    return summarize_saved_worker_image(
        reference['path'], reference['sha256'], executable, inventory=inventory,
        expected_subject=expected_subject,
    )


def summarize_loader_group(references, inventory):
    """Compare a bounded set of claimed process records without authenticating it."""
    result = _loader_group_result()
    if inventory['status'] not in ('match', 'incomplete'):
        return result
    expected = inventory.get('required_loader_subjects')
    if expected is None:
        return {**result, 'reason': 'no_bound_loader_subjects'}

    references = {item['subject_id']: item for item in references}
    result['unexpected_subjects'] = sorted(references.keys() - expected.keys())
    for name, subject in sorted(expected.items()):
        row = {'subject_id': name, **subject, 'status': 'missing',
               'reason': 'saved_observation_reference_missing'}
        reference = references.get(name)
        if reference is not None:
            compared = summarize_saved_text_observation(
                reference['path'], reference['sha256'], inventory,
                expected_subject={'id': name, **subject})
            row.update(status=compared['status'], reason=compared['reason'])
            if compared['status'] == 'compared_saved_observation':
                row['observation'] = compared
        result['subjects'].append(row)
    return _finish_loader_group(result)


def _finish_loader_group(result):
    identities = {}
    for row in result['subjects']:
        observation = row.get('observation', {})
        process = observation.get('claimed_process_identity')
        if observation.get('status') == 'compared_saved_observation' and process is not None:
            birth = tuple(process[key] for key in ('host', 'pid', 'start_sec', 'start_usec'))
            identities.setdefault(birth, []).append(row)
    for rows in identities.values():
        if len(rows) > 1:
            for row in rows:
                # Diagnostic details remain visible, but neither subject counts as compared.
                row.update(status='unverified', reason='claimed_process_reused')
    ranked = [row for row in result['subjects']
              if row['status'] == 'compared_saved_observation'
              and 'claimed_mpi_world_size' in row['observation']]
    world_sizes = {row['observation']['claimed_mpi_world_size'] for row in ranked}
    if len(world_sizes) > 1:
        for row in ranked:
            row.update(status='unverified', reason='claimed_mpi_world_sizes_differ')
    complete = (not result['unexpected_subjects']
                and not result.get('unexpected_runtime_directories')
                and all(row['status'] == 'compared_saved_observation' for row in result['subjects']))
    result['status'] = 'all_declared_subjects_compared' if complete else 'incomplete'
    result['reason'] = None if complete else 'declared_subject_coverage_incomplete'
    main_checks = _summarize_group_main_executables(result['subjects'])
    if main_checks:
        result['main_executable_checks'] = main_checks
    _attach_worker_python_parents(result['subjects'])
    return result


def _summarize_group_main_executables(subjects):
    rows = []
    for subject in subjects:
        role = subject['role']
        if role not in ('python_host', 'worker'):
            continue
        observation = subject.get('observation', {})
        row = {'subject_id': subject['subject_id'], 'role': role}
        if subject['status'] != 'compared_saved_observation':
            observation = {}
        text = observation.get('main_text_check')
        if role == 'python_host':
            checks = {'main_file': observation.get('main_executable_check')}
            fallback = subject['reason'] or 'python_main_executable_check_unavailable'
        else:
            checks = {
                'main_file': observation.get('main_mapping'),
                'text': text,
                'virtual_address': text.get('virtual_address_check') if text is not None else None,
                'completion': observation.get('completion'),
            }
            fallback = subject['reason'] or 'worker_main_executable_check_unavailable'
        for field, check in checks.items():
            if check is None:
                reason = fallback
                if field == 'virtual_address' and text is not None and text['reason'] is not None:
                    reason = text['reason']
                row[field] = {'status': 'not_checked', 'reason': reason}
            else:
                row[field] = {'status': check['status'], 'reason': check.get('reason')}
                if 'returncode' in check:
                    row[field]['returncode'] = check['returncode']
        rows.append(row)
    return rows


def _attach_worker_python_parents(subjects):
    python_hosts = {row['subject_id']: row for row in subjects if row['role'] == 'python_host'}
    if not python_hosts:
        return
    eligible = {
        name: row['observation']['claimed_process_identity'] for name, row in python_hosts.items()
        if row['status'] == 'compared_saved_observation'
    }
    for worker in subjects:
        recorded = worker.get('observation', {}).get('recorded_parent_observer')
        if worker['role'] != 'worker' or recorded is None:
            continue
        check = {'status': recorded['status'], 'reason': recorded['reason']}
        worker['python_parent_binding'] = check
        if worker['status'] != 'compared_saved_observation':
            check.update(status='unverified', reason=worker['reason'])
        elif recorded['status'] == 'recorded_match':
            expected = {'host': worker['host'], **recorded['identity']}
            matching = [name for name, identity in eligible.items() if identity == expected]
            if len(matching) == 1:
                check['subject_id'] = matching[0]
            elif not eligible:
                check.update(status='unverified', reason='python_host_observation_unavailable')
            else:
                check.update(status='mismatch', reason='worker_parent_observer_differs_from_python_host')


def _compare_saved_python_executable(main, expected_path, files, after, by_name):
    from .research_sealing import _SHA
    from .research_worker_image import _valid_file_identity

    result = {
        'status': 'unverified',
        'reason': 'saved_python_executable_path_missing',
        'expected_path': expected_path,
        'observed_path': None,
    }
    if main is None:
        return result
    if not isinstance(main, dict):
        return {**result, 'reason': 'saved_python_executable_record_invalid'}
    if main.get('status') == 'unavailable':
        return {**result, 'reason': 'python_executable_path_query_failed', 'observation_stage': main.get('stage')}
    if main.get('status') == 'changed':
        return {**result, 'reason': 'python_executable_path_changed'}
    path = main.get('path')
    if (main.get('status') != 'observed' or not isinstance(path, str)
            or not Path(path).is_absolute() or '..' in path.split('/') or chr(0) in path):
        return {**result, 'reason': 'saved_python_executable_record_invalid'}
    result['observed_path'] = path
    if path != expected_path:
        return {**result, 'status': 'recorded_mismatch', 'reason': 'python_executable_path_differs'}

    disk = files[expected_path]
    result['current_manifest_file_status'] = disk['status']
    current_identity = disk.get('observed_file_identity')
    if disk['status'] != 'match' or not _valid_file_identity(current_identity):
        return {**result, 'reason': 'python_executable_current_manifest_file_not_matched'}
    if path not in after:
        return {**result, 'reason': 'python_executable_absent_from_loader_snapshot'}
    records = by_name.get(path, [])
    if len(records) != 1:
        return {**result, 'reason': 'python_executable_mapping_ambiguous' if records
                else 'python_executable_mapping_missing'}
    record = records[0]
    backing = record.get('kernel_region')
    if (not isinstance(backing, dict) or backing.get('status') != 'file_backing_reported'
            or not _valid_file_identity(backing.get('identity'))):
        return {**result, 'reason': 'python_executable_backing_unavailable'}
    result.update(current_file_identity=current_identity, recorded_backing_identity=backing['identity'])
    if backing['identity'] != current_identity:
        return {**result, 'status': 'recorded_mismatch', 'reason': 'python_executable_backing_identity_differs'}
    if backing.get('path') != path or record.get('status') != 'same_backing_file':
        return {**result, 'reason': 'python_executable_backing_evidence_inconsistent'}
    status, reason = _required_text_status(True, records, _SHA)
    return {**result, 'status': status, 'reason': reason}


def _required_text_status(observed, records, sha_pattern):
    if not observed:
        return 'not_observed', 'absent_from_after_snapshot'
    if len(records) != 1:
        reason = 'ambiguous_mapped_file_records' if records else 'mapped_file_record_missing'
        return 'unverified', reason
    record = records[0]
    text = record.get('text_bytes_check')
    if isinstance(text, dict) and text.get('status') != 'unverified' and record.get('status') != 'same_backing_file':
        return 'unverified', 'invalid_text_comparison_evidence'
    return _recorded_text_status(text, sha_pattern)


def _recorded_text_status(text, sha_pattern):
    if not isinstance(text, dict):
        return 'unverified', 'text_check_missing'
    if text.get('status') == 'unverified':
        reason = text.get('reason')
        return 'unverified', reason if isinstance(reason, str) else 'text_comparison_unavailable'
    size = text.get('byte_count')
    memory = text.get('memory_sha256')
    disk = text.get('disk_sha256')
    if (type(size) is not int or size <= 0
            or any(not isinstance(value, str) or sha_pattern.fullmatch(value) is None
                   for value in (memory, disk))):
        return 'unverified', 'invalid_text_comparison_evidence'
    observed_status = 'match' if memory == disk else 'mismatch'
    if text.get('status') != observed_status:
        return 'unverified', 'inconsistent_text_comparison_evidence'
    return 'recorded_' + observed_status, None if observed_status == 'match' else 'text_sha256_differs'


def _summarize_cache_text(required, after, observation, sha_pattern):
    rows = []
    expected_uuid = required['cache_uuid']
    observed_uuid = None
    error = 'shared_cache_observation_unavailable'
    by_name = {}
    if (isinstance(observation, dict) and observation.get('status') == 'observed'
            and observation.get('source') == 'child_dyld_cache_uuid_and_live_mapping_tables'):
        observed_uuid = observation.get('cache_uuid')
        if observed_uuid != expected_uuid:
            error = 'shared_cache_uuid_differs'
        else:
            records = observation.get('images')
            if (not isinstance(records, list) or len(records) > _MAX_IMAGES
                    or any(not isinstance(record, dict) or not isinstance(record.get('image_name'), str)
                           for record in records)):
                error = 'invalid_shared_cache_records'
            else:
                error = None
                for record in records:
                    by_name.setdefault(record['image_name'], []).append(record)
    for name, expected in sorted(required['images'].items()):
        records = by_name.get(name, [])
        record = records[0] if len(records) == 1 else {}
        if name not in after:
            status, reason = 'not_observed', 'absent_from_after_snapshot'
        elif error is not None:
            status, reason = 'unverified', error
        elif len(records) != 1:
            status = 'unverified'
            reason = 'ambiguous_shared_cache_records' if records else 'shared_cache_record_missing'
        else:
            status, reason = _required_cache_text_status(expected, record, sha_pattern)
        rows.append({
            'image_name': name,
            'expected_member_uuid': expected['member_uuid'],
            'expected_header_file_offset': expected['header_file_offset'],
            'observed_member_uuid': record.get('member_uuid'),
            'observed_header_file_offset': record.get('header_file_offset'),
            'status': status,
            'reason': reason,
        })
    return {
        'expected_cache_uuid': expected_uuid,
        'observed_cache_uuid': observed_uuid,
        'reason': error if required['images'] else None,
        'required_images': rows,
    }


def _required_cache_text_status(expected, record, sha_pattern):
    if record.get('status') != 'mapped_cache_member':
        reason = record.get('reason')
        return 'unverified', reason if isinstance(reason, str) else 'cache_mapping_unavailable'
    if record.get('member_uuid') != expected['member_uuid']:
        return 'unverified', 'shared_cache_member_uuid_differs'
    offset = record.get('header_file_offset')
    if type(offset) is not int or offset != expected['header_file_offset']:
        return 'unverified', 'shared_cache_header_offset_differs'
    disk = record.get('disk_cache_file')
    if (not isinstance(disk, dict) or disk.get('status') != 'uuid_match'
            or disk.get('disk_uuid') != expected['member_uuid']):
        return 'unverified', 'disk_cache_member_uuid_unverified'
    text = record.get('text_bytes_check')
    status, reason = _recorded_text_status(text, sha_pattern)
    if status in ('recorded_match', 'recorded_mismatch'):
        size = text['byte_count']
        file_size = disk.get('file_size')
        if (type(text.get('file_offset')) is not int or text['file_offset'] != offset
                or type(file_size) is not int or size > file_size - offset):
            return 'unverified', 'invalid_cache_text_file_range'
    return status, reason
