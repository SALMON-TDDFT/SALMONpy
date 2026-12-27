"""Darwin kernel evidence for the VM region containing a dyld image header."""
import ctypes as c
import errno
import hashlib
import os
from pathlib import Path
import stat
import struct
import sys

from . import research_sealing as storage
from .errors import InputError


class _Region(c.Structure):
    _fields_ = [
        ('flags_and_protection', c.c_uint32 * 4),
        ('offset', c.c_uint64),
        ('accounting', c.c_uint32 * 14),
        ('address', c.c_uint64),
        ('size', c.c_uint64),
    ]


class _VnodeStat(c.Structure):
    _fields_ = [
        ('device', c.c_uint32),
        ('mode', c.c_uint16),
        ('links', c.c_uint16),
        ('inode', c.c_uint64),
        ('uid_gid', c.c_uint32 * 2),
        ('times_size_blocks', c.c_int64 * 10),
        ('blocksize_flags_gen_rdev', c.c_uint32 * 4),
        ('reserved', c.c_int64 * 2),
    ]


class _RegionPath(c.Structure):
    # Darwin SDK sys/proc_info.h: proc_regioninfo + vnode_info_path.
    _fields_ = [
        ('region', _Region),
        ('vnode_stat', _VnodeStat),
        ('vnode_type_pad_fsid', c.c_int32 * 4),
        ('path', c.c_char * 1024),
    ]


_PROC_PIDREGIONPATHINFO = 8

_HEADER_BYTES = 32
_MAX_COMMAND_BYTES = 64 * 1024
_MAX_TEXT_BYTES = 16 * 1024**2
_MAX_PROBE_TEXT_BYTES = 64 * 1024**2
_TEXT_CHUNK_BYTES = 256 * 1024
_VM_READ_EXECUTE = 5
_VM_ACCESS_MASK = 7
_MAX_HEADER_OFFSET = 2**63 - 1 - _HEADER_BYTES


def _memory_sampler():
    """Read a caller-bounded byte range from this process via Mach."""
    try:
        system = c.CDLL(None)
        query = system.mach_vm_read_overwrite
        task = c.c_uint32.in_dll(system, 'mach_task_self_').value
    except (AttributeError, OSError, ValueError):
        return None
    query.argtypes = [c.c_uint32, c.c_uint64, c.c_uint64, c.c_uint64,
                      c.POINTER(c.c_uint64)]
    query.restype = c.c_int
    def sample(address, size):
        data = c.create_string_buffer(size)
        copied = c.c_uint64()
        result = query(task, address, size, c.addressof(data), c.byref(copied))
        if result != 0 or copied.value != size:
            return None, {'status': 'memory_read_failed', 'mach_error': result,
                          'bytes_returned': copied.value}
        return data.raw, None

    return sample


def _header_reader():
    sample = _memory_sampler()
    if sample is None:
        return lambda address, slide: {'status': 'memory_adapter_unavailable'}
    region_query = _adapter()
    text_budget = _MAX_PROBE_TEXT_BYTES

    def read(address, slide):
        nonlocal text_budget
        if address is None:
            return {'status': 'header_address_unavailable'}
        header, error = sample(address, _HEADER_BYTES)
        if error is not None:
            return error
        if header[:4] != bytes.fromhex('cffaedfe'):
            return {'status': 'unsupported_mach_header'}
        result = {'status': 'read', 'sha256': hashlib.sha256(header).hexdigest()}
        count, size = struct.unpack_from('<II', header, 16)
        if size > _MAX_COMMAND_BYTES:
            commands = {'status': 'load_command_capacity_exceeded', 'byte_count': size}
        elif not count or count > size // 8 or size % 8:
            commands = {'status': 'invalid_load_command_bounds', 'byte_count': size}
        else:
            block, error = sample(address, _HEADER_BYTES + size)
            if error is not None:
                commands = error
            elif block[:_HEADER_BYTES] != header:
                commands = {'status': 'header_changed_during_memory_read'}
            else:
                payload = block[_HEADER_BYTES:]
                commands = _summarize_commands(payload, count)
                if commands['status'] == 'read':
                    extent, reason = _text_extent(payload, count)
                    if reason is None:
                        sampled, spent = _sample_text(
                            sample, region_query, address, slide, extent, text_budget)
                        text_budget -= spent
                    else:
                        sampled = {'status': reason}
                    commands['text'] = sampled
        result['load_commands'] = commands
        return result

    return read


def _summarize_commands(payload, count):
    cursor = 0
    for _ in range(count):
        if len(payload) - cursor < 8:
            return {'status': 'invalid_load_command_layout'}
        size = struct.unpack_from('<I', payload, cursor + 4)[0]
        if not 8 <= size <= len(payload) - cursor or size % 8:
            return {'status': 'invalid_load_command_layout'}
        cursor += size
    if cursor != len(payload):
        return {'status': 'invalid_load_command_layout'}
    return {'status': 'read', 'byte_count': cursor, 'sha256': hashlib.sha256(payload).hexdigest()}


def _text_extent(payload, count, *, expected_file_offset=0):
    """Read a unique header-anchored LC_SEGMENT_64 __TEXT from validated commands."""
    cursor = 0
    found = None
    for _ in range(count):
        kind, size = struct.unpack_from('<II', payload, cursor)
        if kind == 0x19:
            if size < 72:
                return None, 'invalid_segment_command'
            name, vmaddr, vmsize, fileoff, filesize, _, initprot = struct.unpack_from(
                '<16sQQQQii', payload, cursor + 8)
            if name.rstrip(b'\0') == b'__TEXT':
                if found is not None:
                    return None, 'multiple_text_segments'
                found = (vmaddr, vmsize, fileoff, filesize, initprot)
        cursor += size
    if found is None:
        return None, 'text_segment_missing'
    vmaddr, vmsize, fileoff, filesize, initprot = found
    if fileoff != expected_file_offset or not _HEADER_BYTES + len(payload) <= filesize <= vmsize:
        return None, 'unsupported_text_file_range'
    if initprot & _VM_ACCESS_MASK != _VM_READ_EXECUTE:
        return None, 'text_declared_protection_not_read_execute'
    return (vmaddr, filesize), None


def _text_region_reason(backing, size):
    if backing['status'] != 'file_backing_reported':
        return backing['status']
    if backing.get('protection', 0) & _VM_ACCESS_MASK != _VM_READ_EXECUTE:
        return 'text_vm_protection_not_read_execute'
    if backing['region_bytes_from_header'] < size:
        return 'text_crosses_vm_region'
    return None


def _sample_text(sample, query, address, slide, extent, remaining):
    vmaddr, size = extent
    if vmaddr + slide != address or address + size > 2**64:
        return {'status': 'text_address_disagrees_with_dyld'}, 0
    if size > _MAX_TEXT_BYTES or size > remaining:
        return {'status': 'text_capacity_exceeded', 'byte_count': size}, 0
    before = _region_backing(query, os.getpid(), address)
    reason = _text_region_reason(before, size)
    if reason is not None:
        return {'status': reason}, 0
    digest = hashlib.sha256()
    for start in range(0, size, _TEXT_CHUNK_BYTES):
        block, error = sample(address + start, min(_TEXT_CHUNK_BYTES, size - start))
        if error is not None:
            return error, size
        digest.update(block)
    if _region_backing(query, os.getpid(), address) != before:
        return {'status': 'text_vm_region_changed'}, size
    return {'status': 'read', 'byte_count': size, 'sha256': digest.hexdigest()}, size


def path_metadata(name):
    """Read current path metadata without following links or reading bytes."""
    if not name.startswith('/') or '..' in name.split('/') or '\x00' in name:
        return 'unresolved_path', None
    path = Path(name)
    try:
        parent = storage._open_dir(str(path.parent))
        try:
            info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        finally:
            os.close(parent)
    except FileNotFoundError:
        return 'path_missing', None
    except (OSError, InputError):
        return 'path_unavailable', None
    if not stat.S_ISREG(info.st_mode):
        return 'path_not_regular', None
    return 'regular_file_at_path', {
        'device': info.st_dev & 0xffffffff,
        'inode': info.st_ino,
    }


def _adapter():
    if sys.platform != 'darwin' or c.sizeof(_RegionPath) != 1272:
        return None
    try:
        libproc = c.CDLL('/usr/lib/libproc.dylib', use_errno=True)
        query = libproc.proc_pidinfo
    except (AttributeError, OSError):
        return None
    query.argtypes = [c.c_int, c.c_int, c.c_uint64, c.c_void_p, c.c_int]
    query.restype = c.c_int
    return query


def _query_region(query, pid, address):
    if query is None:
        return None, {'status': 'kernel_adapter_unavailable'}
    value = _RegionPath()
    c.set_errno(0)
    size = c.sizeof(value)
    copied = query(pid, _PROC_PIDREGIONPATHINFO, address, c.byref(value), size)
    if copied != size:
        error = c.get_errno()
        return None, {'status': 'kernel_region_query_failed', 'bytes_returned': copied,
                      'errno': error, 'error_name': errno.errorcode.get(error)}
    return value, None


def _region_backing(query, pid, address):
    if address is None:
        return {'status': 'header_address_unavailable'}
    value, error = _query_region(query, pid, address)
    if error is not None:
        return error
    if not value.region.address <= address < value.region.address + value.region.size:
        return {'status': 'region_does_not_cover_header'}
    extent = {
        'offset_from_region_start': address - value.region.address,
        'region_bytes_from_header': value.region.address + value.region.size - address,
        'protection': value.region.flags_and_protection[0],
    }
    info = value.vnode_stat
    if not info.inode or not value.path:
        return {'status': 'no_file_backing_reported', **extent}
    if not stat.S_ISREG(info.mode):
        return {'status': 'backing_not_regular', **extent}
    return {
        'status': 'file_backing_reported',
        'path': os.fsdecode(value.path),
        'identity': {'device': info.device, 'inode': info.inode},
        'header_file_offset': value.region.offset + (address - value.region.address),
        **extent,
    }


def _compare_backing(image, backing, disk_status, disk_identity):
    if image['shared_cache_member'] is True:
        return 'unverified', 'image_name_is_in_dyld_shared_cache'
    if backing['status'] != 'file_backing_reported':
        return 'unverified', backing['status']
    if disk_identity is None:
        return 'unverified', disk_status
    if backing['identity'] != disk_identity:
        return 'different_backing_file', 'device_or_inode_differs'
    return 'same_backing_file', None


def _universal_header(fd, magic, file_size, expected):
    """Find a unique slice with the observed header in a bounded fat table."""
    entry_format = {'cafebabe': '>IIIII', 'cafebabf': '>IIQQII'}[magic.hex()]
    entry_size = struct.calcsize(entry_format)
    count = int.from_bytes(os.pread(fd, 4, 4), 'big')
    if not 0 < count <= 32:
        return None, 'universal_slice_count_out_of_bounds'
    table = os.pread(fd, count * entry_size, 8)
    if len(table) != count * entry_size:
        return None, 'invalid_universal_slice_table'
    matches = []
    for entry in struct.iter_unpack(entry_format, table):
        offset, size = entry[2:4]
        if (offset < 8 + len(table) or size < _HEADER_BYTES
                or offset > file_size or size > file_size - offset):
            return None, 'invalid_universal_slice_range'
        data = os.pread(fd, _HEADER_BYTES, offset)
        if len(data) != _HEADER_BYTES:
            return None, 'short_disk_header'
        if data[:4] == bytes.fromhex('cffaedfe') and hashlib.sha256(data).hexdigest() == expected:
            matches.append((offset, size, data))
    if len(matches) != 1:
        reason = 'ambiguous_universal_slice' if matches else 'universal_slice_not_identified'
        return None, reason
    return matches[0], None


def _compare_header(name, backing, memory, backing_status, backing_reason, *,
                    expected_sha256=None, max_file_bytes=2**31):
    result = {
        'status': 'unverified',
        'byte_count': _HEADER_BYTES,
        'memory': memory,
        'load_commands_check': {'status': 'unverified', 'reason': 'header_not_matched'},
    }
    if backing_status != 'same_backing_file':
        return {**result, 'reason': backing_reason}
    if memory['status'] != 'read':
        return {**result, 'reason': memory['status']}
    offset = backing.get('header_file_offset')
    if (type(offset) is not int or not 0 <= offset <= _MAX_HEADER_OFFSET
            or backing.get('region_bytes_from_header', 0) < _HEADER_BYTES):
        return {**result, 'reason': 'header_range_unavailable'}
    result['file_offset'] = offset
    parent = fd = None
    try:
        path = Path(name)
        parent = storage._open_dir(str(path.parent))
        fd = storage._regular(parent, path.name)
        signature = storage._signature(fd)
        disk_id = {'device': signature[0] & 0xffffffff, 'inode': signature[1]}
        if disk_id != backing['identity']:
            return {**result, 'reason': 'file_identity_changed_before_read'}
        if expected_sha256 is not None:
            if signature[2] > max_file_bytes:
                return {**result, 'reason': 'disk_file_capacity_exceeded'}
            digest = hashlib.sha256()
            for start in range(0, signature[2], _TEXT_CHUNK_BYTES):
                size = min(_TEXT_CHUNK_BYTES, signature[2] - start)
                block = os.pread(fd, size, start)
                if len(block) != size:
                    return {**result, 'reason': 'short_disk_file'}
                digest.update(block)
            if digest.hexdigest() != expected_sha256:
                return {**result, 'reason': 'disk_file_sha256_differs_from_manifest'}
        data = os.pread(fd, _HEADER_BYTES, offset)
        disk_span = signature[2] - offset
        if offset == 0 and data[:4] in (bytes.fromhex('cafebabe'), bytes.fromhex('cafebabf')):
            member, reason = _universal_header(fd, data[:4], signature[2], memory['sha256'])
            if reason is not None:
                return {**result, 'reason': reason}
            result['file_offset'], disk_span, data = member
            result['offset_source'] = 'unique_matching_universal_slice'
        else:
            result['offset_source'] = 'kernel_region'
        if len(data) != _HEADER_BYTES:
            return {**result, 'reason': 'short_disk_header'}
        disk_digest = hashlib.sha256(data).hexdigest()
        matched = memory['sha256'] == disk_digest
        if matched:
            commands = _compare_commands(
                fd, result['file_offset'], data, memory.get('load_commands'),
                disk_span, backing)
        else:
            commands = result['load_commands_check']
        if storage._signature(fd) != signature:
            return {**result, 'reason': 'file_changed_during_read'}
    except (OSError, InputError):
        return {**result, 'reason': 'disk_header_unavailable'}
    finally:
        if fd is not None:
            os.close(fd)
        if parent is not None:
            os.close(parent)
    return {
        **result,
        'status': 'match' if matched else 'mismatch',
        'disk_sha256': disk_digest,
        'load_commands_check': commands,
        'reason': None,
    }


def _compare_commands(fd, offset, header, memory, disk_span, backing):
    result = {'status': 'unverified'}
    if memory is None:
        return {**result, 'reason': 'load_commands_not_sampled'}
    if not isinstance(memory, dict) or not isinstance(memory.get('status'), str):
        return {**result, 'reason': 'invalid_load_command_sample'}
    if memory['status'] != 'read':
        return {**result, 'reason': memory['status']}
    size = struct.unpack_from('<I', header, 20)[0]
    digest = memory.get('sha256')
    if (type(memory.get('byte_count')) is not int or memory['byte_count'] != size
            or not 0 < size <= _MAX_COMMAND_BYTES
            or not isinstance(digest, str) or storage._SHA.fullmatch(digest) is None):
        return {**result, 'reason': 'invalid_load_command_sample'}
    if _HEADER_BYTES + size > backing['region_bytes_from_header']:
        return {**result, 'reason': 'load_commands_cross_vm_region'}
    if _HEADER_BYTES + size > disk_span:
        return {**result, 'reason': 'load_commands_exceed_file_or_slice'}
    try:
        data = os.pread(fd, size, offset + _HEADER_BYTES)
    except OSError:
        return {**result, 'reason': 'disk_load_commands_unavailable'}
    if len(data) != size:
        return {**result, 'reason': 'short_disk_load_commands'}
    disk_digest = hashlib.sha256(data).hexdigest()
    matched = digest == disk_digest
    text = {'status': 'unverified', 'reason': 'load_commands_not_matched'}
    if matched and memory.get('text') is not None:
        text = _compare_text(fd, offset, header, data, memory['text'], disk_span, backing)
    return {
        'status': 'match' if matched else 'mismatch',
        'text_check': text,
        'byte_count': size,
        'memory_sha256': digest,
        'disk_sha256': disk_digest,
        'reason': None,
    }


def _compare_text(fd, offset, header, commands, memory, disk_span, backing):
    result = {'status': 'unverified'}
    if not isinstance(memory, dict) or not isinstance(memory.get('status'), str):
        return {**result, 'reason': 'invalid_text_sample'}
    if memory['status'] != 'read':
        return {**result, 'reason': memory['status']}
    count = struct.unpack_from('<I', header, 16)[0]
    if not count or count > len(commands) // 8 or _summarize_commands(commands, count)['status'] != 'read':
        return {**result, 'reason': 'invalid_disk_load_command_layout'}
    extent, reason = _text_extent(commands, count)
    if reason is not None:
        return {**result, 'reason': reason}
    _, size = extent
    digest = memory.get('sha256')
    if (size > _MAX_TEXT_BYTES or type(memory.get('byte_count')) is not int
            or size != memory['byte_count']
            or not isinstance(digest, str) or storage._SHA.fullmatch(digest) is None):
        return {**result, 'reason': 'invalid_text_sample'}
    reason = _text_region_reason(backing, size)
    if reason is not None:
        return {**result, 'reason': reason}
    if size > disk_span:
        return {**result, 'reason': 'text_exceeds_file_or_slice'}
    disk = hashlib.sha256()
    for start in range(0, size, _TEXT_CHUNK_BYTES):
        length = min(_TEXT_CHUNK_BYTES, size - start)
        try:
            block = os.pread(fd, length, offset + start)
        except OSError:
            return {**result, 'reason': 'disk_text_unavailable'}
        if len(block) != length:
            return {**result, 'reason': 'short_disk_text'}
        disk.update(block)
    disk_digest = disk.hexdigest()
    return {
        'status': 'match' if disk_digest == digest else 'mismatch',
        'file_offset': offset,
        'byte_count': size,
        'memory_sha256': digest,
        'disk_sha256': disk_digest,
        'reason': None,
    }


def inspect_regions(pid, images, *, max_images):
    """Measure header-region vnode and current path identity while the child waits."""
    if not isinstance(images, list) or not 0 < len(images) <= max_images:
        raise InputError('bounded loader region list required')
    query = _adapter()
    results = []
    for image in images:
        required = {'name', 'address', 'shared_cache_member'}
        if (not isinstance(image, dict) or not required <= image.keys()
                or image.keys() - required - {'memory_header'}):
            raise InputError('invalid loader image region')
        name = image['name']
        address = image['address']
        cache = image['shared_cache_member']
        if (not isinstance(name, str) or not name
                or (address is not None and (type(address) is not int or not 0 < address < 2**64))
                or (cache is not None and type(cache) is not bool)):
            raise InputError('invalid loader image region values')
        memory = image.get('memory_header', {'status': 'not_sampled'})
        if (not isinstance(memory, dict) or not isinstance(memory.get('status'), str)
                or (memory['status'] == 'read'
                    and (not isinstance(memory.get('sha256'), str)
                         or storage._SHA.fullmatch(memory['sha256']) is None))):
            raise InputError('invalid mapped header sample')
        backing = _region_backing(query, pid, address)
        disk_status, disk_identity = path_metadata(name)
        status, reason = _compare_backing(image, backing, disk_status, disk_identity)
        header = _compare_header(name, backing, memory, status, reason)
        commands = header['load_commands_check']
        text = commands.get('text_check', {
            'status': 'unverified',
            'reason': header['reason'] or commands.get('reason') or 'text_not_sampled',
        })
        results.append({
            'image_name': name,
            'status': status,
            'reason': reason,
            'shared_cache_member': cache,
            'kernel_region': backing,
            'disk_status': disk_status,
            'disk_identity': disk_identity,
            'header_bytes_check': header,
            'text_bytes_check': text,
        })
    return results
