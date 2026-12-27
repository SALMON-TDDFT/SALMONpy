import struct
import os
import unittest
from unittest.mock import patch

from salmonpy import research_loader_cache as cache
from salmonpy.errors import InputError


class SharedCacheMappingTests(unittest.TestCase):
    def setUp(self):
        self.data = bytearray(4096)
        self.base = 0x20000
        self.main_uuid = b'a' * 16
        self.part_uuid = b'b' * 16
        self.header(0, self.main_uuid, 0x10000)
        self.header(2048, self.part_uuid, 0x10800)
        struct.pack_into('<II', self.data, cache._SUBCACHE_FIELDS, 560, 1)
        struct.pack_into('<16sQ32s', self.data, 560, self.part_uuid, 2048, b'.01')

    def header(self, offset, uuid, vmaddr):
        self.data[offset:offset + 7] = b'dyld_v1'
        self.data[offset + 88:offset + 104] = uuid
        struct.pack_into('<II', self.data, offset + 16, 512, 1)
        struct.pack_into('<QQQII', self.data, offset + 512, vmaddr, 768, 0, 5, 5)

    def sample(self, address, length):
        offset = address - self.base
        return bytes(self.data[offset:offset + length]), None

    def test_distinct_subcache_uuid_and_exact_mapping(self):
        ranges, missing, _ = cache._live_mappings(self.sample, self.base, len(self.data), self.main_uuid)
        self.assertEqual(missing, [])
        reason, part = cache._associate(self.base + 2056, self.base, len(self.data), ranges)
        self.assertIsNone(reason)
        self.assertEqual(part, (2048, 2816, 0, self.part_uuid, '.01', 5))
        self.assertEqual(cache._associate(self.base + 1000, self.base, len(self.data), ranges)[0],
                         'no_verified_cache_member_mapping')
        self.assertEqual(cache._associate(self.base - 1, self.base, len(self.data), ranges)[0],
                         'image_address_outside_live_cache')
        self.assertEqual(cache._associate(self.base + 2056, self.base, len(self.data), ranges * 2)[0],
                         'ambiguous_cache_mapping')

    def test_mismatched_subcache_uuid_cannot_supply_a_range(self):
        self.data[2048 + 88:2048 + 104] = b'c' * 16
        ranges, missing, _ = cache._live_mappings(self.sample, self.base, len(self.data), self.main_uuid)
        self.assertEqual(len(ranges), 1)
        self.assertIn('UUID disagrees', missing[0]['reason'])

    def test_primary_uuid_mismatch_refuses_metadata(self):
        with self.assertRaisesRegex(InputError, 'primary cache UUID disagrees'):
            cache._live_mappings(self.sample, self.base, len(self.data), b'c' * 16)

    def test_absent_dyld_adapter_preserves_each_observed_name(self):
        with patch.object(cache.c, 'CDLL', side_effect=OSError):
            result = cache.observe_shared_cache([
                {'name': '/usr/lib/a', 'shared_cache_member': True, 'address': 123},
            ])
        self.assertEqual(result['images'][0]['image_name'], '/usr/lib/a')
        self.assertEqual(result['images'][0]['reason'], 'dyld_cache_identity_adapter_unavailable')


class SharedCacheTextTests(unittest.TestCase):
    def setUp(self):
        self.address = 0x12000
        self.slide = 0x10000
        self.offset = 512
        self.uuid = b'b' * 16
        header = struct.pack('<8I', 0xfeedfacf, 0, 0, 0, 1, 72, 0, 0)
        command = struct.pack('<II16sQQQQiiII', 0x19, 72, b'__TEXT',
                              0x2000, 128, self.offset, 128, 7, 5, 0, 0)
        self.image = (header + command).ljust(128, b'x')
        self.region = {'status': 'no_file_backing_reported', 'protection': 5,
                       'region_bytes_from_header': 128}

    def sample(self, address, length):
        start = address - self.address
        return self.image[start:start + length], None

    def compare(self, disk, *, span=128, protection=5, budget=128):
        with patch.object(cache, '_region_backing', return_value=self.region):
            return cache._compare_cache_text(
                self.sample, None, self.address, self.slide, span, protection,
                self.offset, self.uuid, disk, budget)

    def test_file_offset_comes_from_matching_cache_mapping(self):
        result, reason = cache._cache_text_size(self.sample, self.address, self.slide, 128, self.offset)
        self.assertEqual((result, reason), (128, None))
        self.assertEqual(cache._cache_text_size(self.sample, self.address, self.slide, 128, 0)[1],
                         'unsupported_text_file_range')
        self.assertEqual(cache._cache_text_size(self.sample, self.address, self.slide + 1, 128, self.offset)[1],
                         'cache_text_address_disagrees_with_live_mapping')

    def test_refuses_mapping_span_vm_span_and_writable_memory(self):
        disk = {'status': 'uuid_match'}
        self.assertEqual(self.compare(disk, span=110)[0]['reason'], 'cache_text_crosses_member_mapping')
        self.region['protection'] = 7
        self.assertEqual(self.compare(disk)[0]['reason'], 'cache_text_vm_protection_not_read_only')

    def test_cache_text_can_span_read_only_then_read_execute_regions(self):
        first = {'status': 'no_file_backing_reported', 'protection': 1,
                 'region_bytes_from_header': 112}
        second = {'status': 'no_file_backing_reported', 'protection': 5,
                  'region_bytes_from_header': 16}
        with patch.object(cache, '_region_backing', side_effect=[first, second]) as region:
            actual = cache._cache_text_regions(None, self.address, 128)
        self.assertEqual(actual['status'], 'complete')
        self.assertEqual(actual['regions'], [
            {**first, 'text_offset': 0, 'covered_bytes': 112},
            {**second, 'text_offset': 112, 'covered_bytes': 16},
        ])
        self.assertEqual(region.call_args.args[-1], self.address + 112)
        with patch.object(cache, '_region_backing', side_effect=[first, {**second, 'protection': 7}]):
            self.assertEqual(cache._cache_text_regions(None, self.address, 128)['reason'],
                             'cache_text_vm_protection_not_read_only')

    @unittest.skipUnless(os.name == 'posix', 'POSIX no-follow adapter for Mach-O cache files')
    def test_matching_then_changed_text_and_uuid(self):
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / 'cache-part'
            header = bytearray(self.offset)
            header[:7] = b'dyld_v1'
            header[88:104] = self.uuid
            path.write_bytes(header + self.image)
            disk = cache._cache_file_check(str(path), self.uuid)
            def region(query, pid, address):
                if address == self.address:
                    return {'status': 'no_file_backing_reported', 'protection': 1,
                            'region_bytes_from_header': 112}
                self.assertEqual(address, self.address + 112)
                return {'status': 'no_file_backing_reported', 'protection': 5,
                        'region_bytes_from_header': 16}
            with patch.object(cache, '_region_backing', side_effect=region):
                matched, _ = cache._compare_cache_text(
                    self.sample, None, self.address, self.slide, 128, 5,
                    self.offset, self.uuid, disk, 128)
            self.assertEqual((matched['status'], matched['vm_region_count']), ('match', 2))
            path.write_bytes(header + self.image[:-1] + b'y')
            self.assertEqual(self.compare(disk)[0]['status'], 'mismatch')
            header[88:104] = b'd' * 16
            path.write_bytes(header + self.image)
            self.assertEqual(self.compare(disk)[0]['reason'], 'disk_cache_uuid_mismatch')


    def test_recheck_distinguishes_failed_query_and_returned_difference(self):
        with patch.object(cache, '_region_backing', return_value=self.region):
            before = cache._cache_text_regions(None, self.address, 128)
        failed = {'status': 'kernel_region_query_failed', 'errno': 3, 'bytes_returned': 0}
        with patch.object(cache, '_region_backing', return_value=failed):
            unavailable = cache._cache_text_regions(None, self.address, 128)
        result = cache._region_recheck(before, unavailable)
        self.assertEqual(result['reason'], 'cache_text_vm_region_requery_failed')
        self.assertEqual(result['vm_region_recheck']['after']['failed_query'], failed)
        with patch.object(cache, '_region_backing', return_value={**self.region, 'protection': 1}):
            changed = cache._cache_text_regions(None, self.address, 128)
        result = cache._region_recheck(before, changed)
        self.assertEqual(result['reason'], 'cache_text_vm_region_differed')
        self.assertEqual(result['vm_region_recheck']['differences'][0]['fields'],
                         {'protection': {'before': 5, 'after': 1}})

    def test_equal_coverage_requires_independent_cache_mapping_recheck(self):
        first = {**self.region, 'text_offset': 0, 'covered_bytes': 64}
        second = {**self.region, 'text_offset': 64, 'covered_bytes': 64}
        merged = {**self.region, 'text_offset': 0, 'covered_bytes': 128}
        before = {'status': 'complete', 'regions': [first, second]}
        after = {'status': 'complete', 'regions': [merged]}
        evidence = cache._region_recheck(before, after)
        result = {'status': 'match', 'byte_count': 128}
        self.assertEqual(cache._resolve_region_recheck(evidence, result, 128, None)['reason'],
                         'cache_mapping_recheck_unavailable')
        with patch.object(cache, '_recheck_cache_mapping',
                          return_value={'status': 'match', 'reason': None}) as verify:
            confirmed = cache._resolve_region_recheck(evidence, result, 128, verify)
        verify.assert_called_once()
        self.assertEqual(confirmed['status'], 'match')
        self.assertEqual(confirmed['confirmation'], 'same_text_coverage_and_cache_mapping')
        changed = lambda: {'status': 'mismatch', 'reason': 'cache_mapping_changed_during_read'}
        self.assertEqual(cache._resolve_region_recheck(evidence, result, 128, changed)['status'],
                         'unverified')

    def test_normalization_retains_protection_file_offsets_and_full_coverage(self):
        first = {**self.region, 'status': 'file_backing_reported', 'text_offset': 0, 'covered_bytes': 64,
                 'path': '/cache', 'identity': {'device': 1, 'inode': 2}, 'header_file_offset': 512}
        second = {**first, 'text_offset': 64, 'header_file_offset': 576}
        merged = {**first, 'covered_bytes': 128}
        def coverage(*regions):
            return cache._text_coverage({'status': 'complete', 'regions': regions}, 128)
        self.assertEqual(coverage(first, second), coverage(merged))
        self.assertNotEqual(coverage(first, {**second, 'header_file_offset': 640}), coverage(merged))
        self.assertNotEqual(coverage(first, {**second, 'protection': 1}), coverage(merged))
        self.assertIsNone(coverage(first, {**second, 'text_offset': 65}))
