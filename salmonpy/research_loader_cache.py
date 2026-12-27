"""Identify the in-memory dyld cache member containing each observed header."""
import ctypes as c
import hashlib
import os
from pathlib import Path
import struct
from uuid import UUID

from . import research_sealing as storage
from .errors import InputError
from .research_loader_regions import (
    _HEADER_BYTES, _MAX_COMMAND_BYTES, _VM_ACCESS_MASK, _VM_READ_EXECUTE,
    _adapter, _memory_sampler, _region_backing, _summarize_commands, _text_extent,
)


# Apple dyld_cache_format.h, little-endian Darwin 64-bit format.
_UUID_OFFSET = 88
_SUBCACHE_FIELDS = 392
_CACHE_SUBTYPE = 456
_MAPPING = struct.Struct('<QQQII')
_MAX_MEMBERS = 128
_MAX_MAPPINGS = 64
_MAX_TABLE_OFFSET = 4 * 1024**2
_MAX_CACHE_TEXT_BYTES = 32 * 1024**2
_MAX_PROBE_CACHE_TEXT_BYTES = 384 * 1024**2
_CACHE_CHUNK_BYTES = 1024**2
_MAX_TEXT_VM_REGIONS = 64


def _read_at(sample, base, span, offset, length):
    if not 0 <= offset <= span or not 0 < length <= span - offset:
        raise InputError('cache metadata range outside live cache')
    data, error = sample(base + offset, length)
    if error is not None or data is None or len(data) != length:
        raise InputError('cache metadata unreadable')
    return data


def _header(sample, base, span, offset):
    data = _read_at(sample, base, span, offset, _UUID_OFFSET + 16)
    uuid = data[_UUID_OFFSET:_UUID_OFFSET + 16]
    if not data.startswith(b'dyld_v1') or not any(uuid):
        raise InputError('unsupported or invalid cache header')
    table_offset, count = struct.unpack_from('<II', data, 16)
    if not len(data) <= table_offset <= _MAX_TABLE_OFFSET or not 0 < count <= _MAX_MAPPINGS:
        raise InputError('invalid cache mapping table bounds')
    return uuid, table_offset, count


def _members(sample, base, span, cache_uuid):
    uuid, table_offset, _ = _header(sample, base, span, 0)
    if uuid != cache_uuid:
        raise InputError('primary cache UUID disagrees with dyld')
    yield 0, uuid, ''
    if table_offset < _SUBCACHE_FIELDS + 8:
        return
    fields = _read_at(sample, base, span, _SUBCACHE_FIELDS, 8)
    offset, count = struct.unpack('<II', fields)
    if not count:
        return
    if not 0 < offset <= _MAX_TABLE_OFFSET or count > _MAX_MEMBERS:
        raise InputError('invalid subcache directory bounds')
    entry_size = 56 if table_offset > _CACHE_SUBTYPE else 24
    data = _read_at(sample, base, span, offset, count * entry_size)
    offsets = {0}
    uuids = {uuid}
    for index in range(count):
        entry = data[index * entry_size:(index + 1) * entry_size]
        uuid, vm_offset = struct.unpack_from('<16sQ', entry)
        if vm_offset in offsets or not 0 < vm_offset < span or uuid in uuids or not any(uuid):
            raise InputError('invalid or duplicate subcache identity')
        offsets.add(vm_offset)
        uuids.add(uuid)
        if entry_size == 24:
            suffix = f'.{index + 1}'
        else:
            raw, separator, _ = entry[24:].partition(b'\0')
            if (not separator or not raw.startswith(b'.') or len(raw) < 2
                    or any(byte not in b'.-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz'
                           for byte in raw)):
                raise InputError('invalid subcache suffix')
            suffix = raw.decode('ascii')
        yield vm_offset, uuid, suffix


def _live_mappings(sample, base, span, cache_uuid):
    members = list(_members(sample, base, span, cache_uuid))
    mappings = []
    slide = None
    unavailable = []
    for offset, expected, suffix in members:
        try:
            actual, table_offset, count = _header(sample, base, span, offset)
            if actual != expected:
                raise InputError('mapped subcache UUID disagrees with primary directory')
            table = _read_at(sample, base, span, offset + table_offset, count * _MAPPING.size)
            entries = list(_MAPPING.iter_unpack(table))
            if entries[0][2] != 0 or not entries[0][1]:
                raise InputError('cache header mapping has no usable file range')
            if offset == 0:
                slide = base - entries[0][0]
            if entries[0][0] + slide != base + offset:
                raise InputError('subcache VM offset disagrees with live mapping table')
            pending = []
            for address, size, file_offset, _, initprot in entries:
                start = address + slide - base
                if not 0 <= start < span or not 0 < size <= span - start or file_offset + size > 2**64:
                    raise InputError('cache mapping exceeds its live range')
                pending.append((start, start + size, file_offset, expected, suffix, initprot))
            mappings.extend(pending)
        except InputError as error:
            if offset == 0:
                raise
            unavailable.append({'member_uuid': str(UUID(bytes=expected)), 'reason': str(error)})
    return mappings, unavailable, slide


def _cache_file_check(path, expected):
    if path is None:
        return {'status': 'unverified', 'reason': 'dyld_cache_path_unavailable'}
    if not path.startswith('/') or '..' in path.split('/') or '\0' in path:
        return {'status': 'unverified', 'reason': 'invalid_dyld_cache_path'}
    parent = fd = None
    result = {'path': path}
    try:
        name = Path(path)
        parent = storage._open_dir(str(name.parent))
        fd = storage._regular(parent, name.name)
        before = storage._signature(fd)
        raw = os.pread(fd, _UUID_OFFSET + 16, 0)
        if storage._signature(fd) != before:
            return {**result, 'status': 'unverified', 'reason': 'cache_file_changed'}
        if len(raw) != _UUID_OFFSET + 16 or not raw.startswith(b'dyld_v1'):
            return {**result, 'status': 'unverified', 'reason': 'invalid_disk_cache_header'}
        observed = raw[_UUID_OFFSET:_UUID_OFFSET + 16]
        return {
            **result,
            'status': 'uuid_match' if observed == expected else 'uuid_mismatch',
            'disk_uuid': str(UUID(bytes=observed)),
            'device': before[0],
            'inode': before[1],
            'file_size': before[2],
        }
    except FileNotFoundError:
        return {**result, 'status': 'unverified', 'reason': 'cache_file_missing'}
    except (OSError, InputError):
        return {**result, 'status': 'unverified', 'reason': 'cache_file_unreadable'}
    finally:
        if fd is not None:
            os.close(fd)
        if parent is not None:
            os.close(parent)


def _associate(address, base, span, mappings):
    if address is None:
        return 'image_header_address_unavailable', None
    offset = address - base
    if not 0 <= offset < span:
        return 'image_address_outside_live_cache', None
    candidates = [entry for entry in mappings if entry[0] <= offset < entry[1]]
    if len(candidates) != 1:
        return ('ambiguous_cache_mapping' if candidates else 'no_verified_cache_member_mapping'), None
    return None, candidates[0]


def _unverified(reason):
    return {'status': 'unverified', 'reason': reason}


def _cache_text_size(sample, address, slide, mapping_span, file_offset):
    try:
        header = _read_at(sample, address, mapping_span, 0, _HEADER_BYTES)
        if header[:4] != bytes.fromhex('cffaedfe'):
            return None, 'unsupported_mach_header'
        count, command_size = struct.unpack_from('<II', header, 16)
        if not 0 < command_size <= _MAX_COMMAND_BYTES or not 0 < count <= command_size // 8:
            return None, 'invalid_cache_load_command_bounds'
        block = _read_at(sample, address, mapping_span, 0, _HEADER_BYTES + command_size)
    except InputError as error:
        return None, str(error)
    if block[:_HEADER_BYTES] != header:
        return None, 'header_changed_during_memory_read'
    commands = block[_HEADER_BYTES:]
    if _summarize_commands(commands, count)['status'] != 'read':
        return None, 'invalid_load_command_layout'
    extent, reason = _text_extent(commands, count, expected_file_offset=file_offset)
    if extent is None:
        return None, reason
    vmaddr, size = extent
    if vmaddr + slide != address:
        return None, 'cache_text_address_disagrees_with_live_mapping'
    return size, None


def _read_text_pair(fd, sample, address, offset, size):
    memory = hashlib.sha256()
    disk = hashlib.sha256()
    for position in range(0, size, _CACHE_CHUNK_BYTES):
        length = min(_CACHE_CHUNK_BYTES, size - position)
        live, error = sample(address + position, length)
        if error is not None or live is None or len(live) != length:
            return _unverified('cache_text_memory_unreadable')
        raw = os.pread(fd, length, offset + position)
        if len(raw) != length:
            return _unverified('short_disk_cache_text')
        memory.update(live)
        disk.update(raw)
    return {
        'status': 'match' if memory.digest() == disk.digest() else 'mismatch',
        'reason': None,
        'byte_count': size,
        'file_offset': offset,
        'memory_sha256': memory.hexdigest(),
        'disk_sha256': disk.hexdigest(),
    }


def _read_only_cache_region(region):
    access = region.get('protection', 0) & _VM_ACCESS_MASK
    return access in (1, _VM_READ_EXECUTE)


def _cache_text_regions(query, address, size):
    """Walk the exact text range, preserving partial records and query failures."""
    cursor = address
    end = address + size
    regions = []
    while cursor < end:
        offset = cursor - address
        if len(regions) >= _MAX_TEXT_VM_REGIONS:
            return {
                'status': 'walk_incomplete',
                'reason': 'cache_text_vm_region_limit_exceeded',
                'failed_offset': offset,
                'regions': regions,
            }
        current = _region_backing(query, os.getpid(), cursor)
        remaining = current.get('region_bytes_from_header', 0)
        if remaining <= 0:
            return {
                'status': 'query_unavailable',
                'reason': current['status'],
                'failed_offset': offset,
                'failed_query': current,
                'regions': regions,
            }
        regions.append({
            'text_offset': offset,
            'covered_bytes': min(remaining, end - cursor),
            **current,
        })
        if not _read_only_cache_region(current):
            return {
                'status': 'protection_rejected',
                'reason': 'cache_text_vm_protection_not_read_only',
                'failed_offset': offset,
                'regions': regions,
            }
        cursor += min(remaining, end - cursor)
    return {'status': 'complete', 'reason': None, 'regions': regions}


def _region_recheck(before, after):
    if before == after:
        return None
    reasons = {
        'query_unavailable': 'cache_text_vm_region_requery_failed',
        'walk_incomplete': 'cache_text_vm_region_recheck_incomplete',
        'protection_rejected': 'cache_text_vm_protection_changed',
        'complete': 'cache_text_vm_region_differed',
    }
    old = {region['text_offset']: region for region in before['regions']}
    new = {region['text_offset']: region for region in after['regions']}
    changes = []
    for offset in sorted(old.keys() | new.keys()):
        prior = old.get(offset)
        current = new.get(offset)
        if prior is None or current is None:
            changes.append({'text_offset': offset, 'status': (
                'only_before' if current is None else 'only_after')})
        else:
            fields = {
                field: {'before': prior.get(field), 'after': current.get(field)}
                for field in sorted(prior.keys() | current.keys())
                if prior.get(field) != current.get(field)
            }
            if fields:
                changes.append({'text_offset': offset, 'fields': fields})
    return {
        **_unverified(reasons[after['status']]),
        'vm_region_recheck': {'before': before, 'after': after, 'differences': changes},
    }


def _text_coverage(snapshot, size):
    """Normalize only fully observed, read-only text ranges."""
    if snapshot['status'] != 'complete':
        return None
    expected = 0
    intervals = []
    for region in snapshot['regions']:
        start = region.get('text_offset')
        span = region.get('covered_bytes')
        mode = region.get('protection')
        if (type(start) is not int or type(span) is not int or type(mode) is not int
                or start != expected or not 0 < span <= size - start
                or not _read_only_cache_region(region)):
            return None
        if region['status'] == 'no_file_backing_reported':
            backing = ('no_file_backing_reported',)
        elif region['status'] == 'file_backing_reported':
            identity = region.get('identity')
            offset = region.get('header_file_offset')
            path = region.get('path')
            if (not isinstance(identity, dict) or type(offset) is not int or offset < start
                    or not isinstance(path, str)
                    or any(type(identity.get(key)) is not int for key in ('device', 'inode'))):
                return None
            backing = (path, identity['device'], identity['inode'], offset - start)
        else:
            return None
        expected += span
        evidence = (mode, backing)
        if intervals and intervals[-1][2] == evidence:
            intervals[-1] = (intervals[-1][0], expected, evidence)
        else:
            intervals.append((start, expected, evidence))
    return intervals if expected == size and intervals else None


def _resolve_region_recheck(recheck, byte_result, size, verify_mapping):
    fallback = {**recheck, 'provisional_byte_comparison': byte_result}
    if recheck['reason'] != 'cache_text_vm_region_differed' or byte_result['status'] != 'match':
        return fallback
    evidence = recheck['vm_region_recheck']
    old = _text_coverage(evidence['before'], size)
    new = _text_coverage(evidence['after'], size)
    if old is None or old != new:
        return {**fallback, 'coverage_status': 'different_or_unavailable'}
    fallback['coverage_status'] = 'same_protection_and_kernel_backing_over_text'
    if verify_mapping is None:
        return {**fallback, 'reason': 'cache_mapping_recheck_unavailable'}
    mapping = verify_mapping()
    if mapping['status'] != 'match':
        return {**fallback, 'reason': mapping['reason'], 'cache_mapping_recheck': mapping}
    return {
        **byte_result,
        'confirmation': 'same_text_coverage_and_cache_mapping',
        'vm_region_count': len(evidence['after']['regions']),
        'vm_region_recheck': evidence,
        'cache_mapping_recheck': mapping,
    }


def _compare_cache_text(sample, query, address, slide, mapping_span, protection,
                        offset, expected_uuid, disk, budget, *, verify_mapping=None):
    if disk['status'] != 'uuid_match':
        return _unverified(disk.get('reason', 'disk_cache_uuid_mismatch')), 0
    if protection & _VM_ACCESS_MASK != _VM_READ_EXECUTE:
        return _unverified('cache_mapping_protection_not_read_execute'), 0
    live = _region_backing(query, os.getpid(), address)
    if 'protection' not in live:
        return _unverified(live['status']), 0
    if not _read_only_cache_region(live):
        return _unverified('cache_text_vm_protection_not_read_only'), 0
    size, reason = _cache_text_size(
        sample, address, slide, min(mapping_span, live['region_bytes_from_header']), offset)
    if size is None:
        return _unverified(reason), 0
    if size > mapping_span:
        return _unverified('cache_text_crosses_member_mapping'), 0
    if size > _MAX_CACHE_TEXT_BYTES or size > budget:
        return _unverified('cache_text_capacity_exceeded'), 0
    regions = _cache_text_regions(query, address, size)
    if regions['status'] != 'complete':
        return {
            **_unverified(regions['reason']),
            'vm_region_recheck': {'before': regions, 'after': None},
        }, 0
    parent = fd = None
    spent = 0
    try:
        path = Path(disk['path'])
        parent = storage._open_dir(str(path.parent))
        fd = storage._regular(parent, path.name)
        before = storage._signature(fd)
        if before[:2] != (disk['device'], disk['inode']):
            return _unverified('disk_cache_identity_changed'), 0
        raw_uuid = os.pread(fd, 16, _UUID_OFFSET)
        if raw_uuid != expected_uuid:
            return _unverified('disk_cache_uuid_mismatch'), 0
        if not 0 <= offset <= before[2] or size > before[2] - offset:
            return _unverified('cache_text_exceeds_disk_file'), 0
        spent = size
        result = _read_text_pair(fd, sample, address, offset, size)
        if storage._signature(fd) != before:
            return _unverified('disk_cache_changed_during_read'), spent
        current_regions = _cache_text_regions(query, address, size)
        recheck = _region_recheck(regions, current_regions)
        if recheck is not None:
            return _resolve_region_recheck(recheck, result, size, verify_mapping), spent
        return {**result, 'vm_region_count': len(regions['regions'])}, spent
    except (OSError, InputError, OverflowError):
        return _unverified('disk_cache_text_unreadable'), spent
    finally:
        if fd is not None:
            os.close(fd)
        if parent is not None:
            os.close(parent)


def _mapping_witness(entry):
    start, end, file_offset, uuid, suffix, protection = entry
    return {
        'cache_vm_offset': start,
        'cache_vm_end': end,
        'cache_file_offset': file_offset,
        'member_uuid': str(UUID(bytes=uuid)),
        'member_suffix': suffix,
        'mapping_protection': protection,
    }


def _recheck_cache_mapping(sample, get_uuid, get_range, base, span, uuid, address, original):
    before = _mapping_witness(original)
    size = c.c_size_t()
    current_uuid = (c.c_ubyte * 16)()
    live_base = get_range(c.byref(size))
    if not live_base or not size.value or not get_uuid(current_uuid):
        return {**_unverified('dyld_cache_identity_requery_failed'), 'before': before}
    if (live_base, size.value, bytes(current_uuid)) != (base, span, uuid):
        return {**_unverified('dyld_cache_identity_changed_during_read'), 'before': before}
    try:
        mappings, _, _ = _live_mappings(sample, base, span, uuid)
    except InputError as error:
        return {**_unverified('cache_mapping_requery_failed'), 'before': before, 'detail': str(error)}
    reason, current = _associate(address, base, span, mappings)
    if current is None:
        return {**_unverified('cache_mapping_requery_failed'), 'before': before, 'detail': reason}
    after = _mapping_witness(current)
    if current != original:
        return {'status': 'mismatch', 'reason': 'cache_mapping_changed_during_read',
                'before': before, 'after': after}
    return {'status': 'match', 'reason': None, 'before': before, 'after': after}


def observe_shared_cache(images):
    """Use cache metadata in this fixed child without extracting or loading images."""
    candidates = [image for image in images if image['shared_cache_member'] is True]
    result = {
        'status': 'unavailable',
        'source': 'child_dyld_cache_uuid_and_live_mapping_tables',
        'cache_uuid': None,
        'images': [],
        'unresolved_members': [],
        'execution_authorized': False,
        'image_bytes_verified': False,
    }
    def unavailable_result(reason):
        return {
            **result,
            'reason': reason,
            'images': [
                {'image_name': image['name'], 'status': 'unverified', 'reason': reason,
                 'text_bytes_check': _unverified(reason)}
                for image in candidates
            ],
        }

    if not candidates:
        return unavailable_result('no_cache_member_names_observed')
    try:
        dyld = c.CDLL(None)
        get_uuid = dyld._dyld_get_shared_cache_uuid
        get_range = dyld._dyld_get_shared_cache_range
    except (AttributeError, OSError):
        return unavailable_result('dyld_cache_identity_adapter_unavailable')
    get_uuid.argtypes = [c.c_void_p]
    get_uuid.restype = c.c_bool
    get_range.argtypes = [c.POINTER(c.c_size_t)]
    get_range.restype = c.c_void_p
    size = c.c_size_t()
    raw_uuid = (c.c_ubyte * 16)()
    base = get_range(c.byref(size))
    if not base or not size.value or not get_uuid(raw_uuid) or not any(raw_uuid):
        return unavailable_result('dyld_cache_uuid_or_range_unavailable')
    uuid = bytes(raw_uuid)
    result['cache_uuid'] = str(UUID(bytes=uuid))
    sample = _memory_sampler()
    if sample is None:
        return unavailable_result('cache_memory_adapter_unavailable')
    try:
        mappings, unavailable, slide = _live_mappings(sample, base, size.value, uuid)
    except InputError as error:
        return unavailable_result(str(error))
    result['unresolved_members'] = unavailable
    get_path = getattr(dyld, 'dyld_shared_cache_file_path', None)
    primary_path = None
    if get_path is not None:
        get_path.argtypes = []
        get_path.restype = c.c_char_p
        path = get_path()
        if path:
            primary_path = os.fsdecode(path)
    disk_files = {}
    region_query = _adapter()
    budget = _MAX_PROBE_CACHE_TEXT_BYTES
    for image in candidates:
        reason, entry = _associate(image['address'], base, size.value, mappings)
        row = {'image_name': image['name'], 'status': 'unverified', 'reason': reason,
               'text_bytes_check': _unverified(reason)}
        if entry is not None:
            start, end, file_offset, member_uuid, suffix, protection = entry
            if member_uuid not in disk_files:
                disk_files[member_uuid] = _cache_file_check(
                    primary_path + suffix if primary_path is not None else None, member_uuid)
            address = image['address']
            relative = address - base
            header_offset = file_offset + relative - start
            disk = disk_files[member_uuid]
            text, spent = _compare_cache_text(
                sample, region_query, address, slide, end - relative, protection,
                header_offset, member_uuid, disk, budget,
                verify_mapping=lambda: _recheck_cache_mapping(
                    sample, get_uuid, get_range, base, size.value, uuid, address, entry))
            budget -= spent
            row.update({
                'status': 'mapped_cache_member',
                'member_uuid': str(UUID(bytes=member_uuid)),
                'member_suffix': suffix,
                'header_file_offset': header_offset,
                'disk_cache_file': disk,
                'text_bytes_check': text,
            })
        result['images'].append(row)
    result['status'] = 'observed'
    result['reason'] = None
    return result
