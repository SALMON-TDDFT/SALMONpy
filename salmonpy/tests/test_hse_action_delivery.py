"""Packed ACE action replay. No MPI or solver imports."""
import math
import struct
import unittest

from tools.model_ace_action import BuildMask, PairWorkspace, compare, replay, structural_pairs
from tools.model_hse_traffic import packed_action_tree


def bits(value):
    return struct.pack('dd', value.real, value.imag)


class ActionDelivery(unittest.TestCase):
    def test_owner_order_and_costs(self):
        for counts in ([1], [2, 1], [0, 3, 2], [2, 0, 1, 3, 0], [1]*7, [1]*64, [0]*3):
            p, nt, grid = len(counts), sum(counts), 9
            support = [[int((i+r) % 4 == 0 or i == 8) for i in range(grid)] for r in range(p)]
            parts = [[[complex(-0., -0.) if i == 8 else complex(.1*(r+1), -.3*k)
                       if support[r][i] and (i+k) % 3 else 0j for i in range(grid)]
                      for k in range(nt)] for r in range(p)]
            active = [sum(any(bits(v[k][i]) != bytes(16) for v in parts) for i in range(grid))
                      for k in range(nt)]
            bound = sum(any(row) for row in zip(*support))
            ref = []
            for owner, count in enumerate(counts):
                for k in range(sum(counts[:owner]), sum(counts[:owner])+count):
                    for i in range(grid):
                        values = [v[k][i] for v in parts]
                        y, _ = packed_action_tree(values, owner if p == 2 else None)
                        ref.append(bits(y[owner]))
            for method, cost in compare(counts, grid, active, bound).items():
                out, size, calls, rounds = replay(parts, counts, grid, method, support=support)
                self.assertEqual(list(map(len, out)), list(counts))
                self.assertEqual([bits(x) for rank in out for v in rank for x in v], ref)
                self.assertEqual((size, calls, rounds),
                                 (cost['total_bytes'], cost['transfers'], cost['rounds']))

    def test_shifted_tree(self):
        big = 2.**54
        for terms in ([big, -big, 1., 0.], [1., big, -big, 0.], [.1, .2, .3, 0.]):
            parts = [[[complex(x, -x), 0j]]*2 for x in terms]
            counts = [0, 0, 0, 2]
            options = dict(support=[[1, 0]]*4, shift=True)
            def result(route):
                return replay(parts, counts, 2, route, **options)[0][-1][0][0]
            self.assertEqual(bits(result('fixed')), bits(result('current')))
            self.assertEqual(bits(result('fixed_pairs')), bits(result('current')))
            for method in ('pairs', 'exact', 'support'):
                self.assertNotEqual(bits(result(method)), bits(result('current')))
                self.assertEqual(result(method).real, (terms[1]+terms[2])+(terms[3]+terms[0]))
            self.assertIn(math.fsum(terms), (result('current').real, result('pairs').real))

    def test_empty_mask_and_validation(self):
        for method in ('exact', 'support'):
            out, size, calls, _ = replay([[[0j]], [[0j]]], [1, 0], 1, method, support=[[0], [0]])
            self.assertEqual((out, size, calls), ([[[0j]], []], 2, 1))
        with self.assertRaises(ValueError):
            replay([[[1j]], [[0j]]], [1, 0], 1, 'support', support=[[0], [0]])
        with self.assertRaises(ValueError):
            compare([1], 4, [3], 2)

    def test_scale(self):
        case = compare([8]*64, 8192, [2048]*512, 2048)
        for key, size, calls, rounds in (('current', 8064, 512, 6144),
                                        ('fixed', 4032, 512, 3072),
                                        ('fixed_pairs', 4032, 256, 1536),
                                        ('pairs', 8064, 256, 3072),
                                        ('exact', 2079, 1024, 12288),
                                        ('support', 2016+63/512, 513, 6156)):
            self.assertEqual(case[key]['total_bytes'], size*2**20)
            self.assertEqual(case[key]['transfers'], calls)
            self.assertEqual(case[key]['rounds'], rounds)
            scratch = {'exact': 1024, 'support': 1024, 'fixed_pairs': 131072}
            self.assertEqual(case[key]['extra_bytes_per_rank'], scratch.get(key, 0))
        self.assertEqual(case['fixed_pairs']['messages'], 16128)
        spread = compare([8]*64, 8192, [2048]*512, 8192)
        self.assertGreater(spread['support']['total_bytes'], spread['current']['total_bytes'])
        self.assertEqual(compare([2, 1], 2**30, [1]*3, 1)['pairs']['transfers'], 3)


    def test_pair_boundaries_and_scratch(self):
        for counts, grid, batches in (([0, 3, 1, 0, 5], 7, 6), ([0]*5, 7, 0),
                                      ([1]*5, 7, 5), ([3], 7, 2),
                                      ([2, 1], 2**30, 3), ([2, 1], 2**30-1, 2)):
            model = compare(counts, grid, [1]*sum(counts), 1)
            pair = model['fixed_pairs']
            self.assertEqual(pair['total_bytes'], model['fixed']['total_bytes'])
            self.assertEqual(pair['transfers'], batches)
            self.assertEqual(pair['messages'], batches*(len(counts)-1))
            needs_pair = len(counts) > 1 and batches < sum(counts)
            self.assertEqual(pair['extra_bytes_per_rank'], 16*grid if needs_pair else 0)

    def test_segmented_accumulator(self):
        for counts in ([0, 3, 1, 0, 5], [2, 0, 1, 3], [3, 1], [3], [0]*5, [1]*7):
            for grid in (7, 8, 9, 19):
                parts = [[[complex(-0., -0.) if j == 0 else
                           complex((2.**54, -2.**54, 1., 0.)[r % 4], k-j*.3+r)
                           for j in range(grid)] for k in range(sum(counts))]
                         for r in range(len(counts))]
                traces = [[] for _ in counts]
                ref = replay(parts, counts, grid, 'fixed_pairs', traces=traces)
                actual = [[] for _ in counts]
                got = replay(parts, counts, grid, 'reuse_pairs', bands=2, traces=actual, shift=True)
                self.assertEqual(actual, traces)
                self.assertEqual(got[1:], ref[1:])
                for a, b in zip(got[0], ref[0], strict=True):
                    self.assertEqual([bits(z) for col in a for z in col],
                                     [bits(z) for col in b for z in col])
                model = compare(counts, grid, [grid]*sum(counts), grid, bands=2)['reuse_pairs']
                paired = len(counts) > 1 and max(counts) >= 2
                extra = len(PairWorkspace(grid, 2, paired).tail)*16
                self.assertEqual(extra, model['extra_bytes_per_rank'])
        for bands, extra in ((512, 98304), (2047, 64), (2048, 0), (2049, 0)):
            case = compare([8]*64, 8192, [8192]*512, 8192, bands=bands)
            self.assertEqual(case['reuse_pairs'], dict(case['fixed_pairs'], extra_bytes_per_rank=extra))

    def test_incomplete_panel(self):
        work = PairWorkspace(9, 2, True)
        with self.assertRaises(ConnectionError):
            work.merge([1j]*18, [2j]*17, True)
        for offset in (0, 8, 9, 17):
            panel = [1j]*18
            with self.assertRaises(ConnectionError):
                work.merge(panel, [2j]*18, False, fail_after=offset)
            self.assertEqual(panel, [2j]*offset + [1j]*(18-offset))
            # Discard damaged columns. No stale accumulator enters a new call.
            panel = [3j]*18
            work.merge(panel, [4j]*18, True)
            self.assertEqual(panel, [7j]*18)


    def test_structural_pairs(self):
        for counts in ([0, 3, 1, 0, 5], [2, 1], [1], [0]*4, [2]*8):
            p = len(counts)
            for step in (0, 1, 3, 4):
                # Each rank stores four rows. Change overlap without changing local density.
                support = [[int((i-r*step) % 16 < 4) for i in range(16)] for r in range(p)]
                if step == 3:
                    support = [[0]*16 for _ in counts]
                rows = sum(any(col) for col in zip(*support))
                parts = [[[complex(-0., -0.) if i == 0 else
                           complex((2.**54, -2.**54, 1., 0.)[r % 4], .1*k-r)
                           if i % 3 else 0j for i in range(16)] for k in range(sum(counts))]
                         for r in range(p)]
                for rank, mask in zip(parts, support):
                    for vector in rank:
                        for i, present in enumerate(mask):
                            if not present:
                                vector[i] = 0j
                ref = replay(parts, counts, 16, 'fixed')[0]
                out, size, calls, rounds = replay(parts, counts, 16, 'structural_pairs',
                                                  support=support, bands=1, shift=True)
                cost = structural_pairs(counts, 16, rows, 1)
                self.assertEqual((size, calls, rounds),
                                 (cost['total_bytes'], cost['transfers'], cost['rounds']))
                for a, b in zip(out, ref, strict=True):
                    self.assertEqual([bits(z) for v in a for z in v], [bits(z) for v in b for z in v])
        for bad in (1j, complex(-0., 0.), complex(0., -0.)):
            with self.assertRaisesRegex(ValueError, 'omitted'):
                replay([[[bad]], [[0j]]], [1, 0], 1, 'structural_pairs',
                       support=[[0], [0]], bands=1)

    def test_structural_break_even(self):
        for rows in (0, 2048, 4096, 8192):
            cost = structural_pairs([8]*64, 8192, rows, 512)
            self.assertEqual(cost['total_bytes'], 63*512*16*rows + 129024)
            self.assertEqual(cost['rounds'], 1548 if rows else 12)
            self.assertEqual(cost['extra_bytes_per_rank'], 1024 + (98304 if rows == 8192 else 0))
            self.assertEqual(cost['compressed'], rows < 8192)
        # One target, 1024 mask bytes per rank: 128 omitted rows just break even.
        for omitted in (127, 128, 129):
            cost = structural_pairs([1, 0], 8192, 8192-omitted, 512)
            self.assertEqual(cost['compressed'], omitted > 128)
            self.assertEqual(cost['total_bytes'], 2048 + 16*(8192-(omitted if omitted > 128 else 0)))


    def test_build_mask_reuse(self):
        for counts in ([0, 3, 1, 0, 5], [3, 1], [2], [0, 0]):
            for rows in ([], [1, 1, 9], list(range(1, 10))):
                cache, gen, layout = BuildMask(), object(), object()
                ranks = [rows[r::len(counts)] for r in range(len(counts))]
                setup = cache.build(gen, layout, 9, 1, ranks)
                p = len(counts)
                self.assertEqual(setup, (4*(p-1), int(p > 1), 2*(p-1).bit_length()))
                for repeat in range(3):
                    counts = counts[1:]+counts[:1]
                    parts = [[[complex(-0., -0.) if j == 1 else complex(r+repeat, k) for j in range(1, 10)]
                              for k in range(sum(counts))] for r in range(p)]
                    for r, rank in enumerate(parts):
                        for vector in rank:
                            for j in range(9):
                                if j+1 not in ranks[r]:
                                    vector[j] = 0j
                    ref = replay(parts, counts, 9, 'fixed_pairs')
                    out, size, calls, rounds = replay(parts, counts, 9, 'cached_pairs',
                                                      bands=1, cache=cache, generation=gen, layout=layout)
                    self.assertEqual(size, (p-1)*len(set(rows))*sum(counts)*16)
                    self.assertEqual((calls, rounds), ref[2:] if rows or p == 1 else (0, 0))
                    for a, b in zip(out, ref[0], strict=True):
                        self.assertEqual([bits(z) for v in a for z in v], [bits(z) for v in b for z in v])

    def test_build_mask_lifetime(self):
        cache, gen, layout = BuildMask(), object(), object()
        cache.build(gen, layout, 3, 1, [[1], []])
        for args in ((object(), layout, 3, 1, 2), (gen, object(), 3, 1, 2),
                     (gen, layout, 4, 1, 2), (gen, layout, 3, 2, 2), (gen, layout, 3, 1, 3)):
            with self.assertRaisesRegex(ValueError, 'stale'):
                cache.indices(*args)
        with self.assertRaisesRegex(ValueError, 'omitted'):
            replay([[[0j, complex(-0., 0.), 0j]], [[0j]*3]], [1, 0], 3, 'cached_pairs',
                   cache=cache, generation=gen, layout=layout, bands=1)
        for rows, error in (([[0], []], ValueError), ([[4], []], ValueError), ([[], [2]], ConnectionError)):
            cache.build(gen, layout, 3, 1, [[1], []])
            with self.assertRaises(error):
                cache.build(object(), layout, 3, 1, rows, fail=True)
            with self.assertRaisesRegex(ValueError, 'stale'):
                cache.indices(gen, layout, 3, 1, 2)
        new = object()
        cache.build(new, layout, 3, 1, [[], [2]])
        self.assertEqual(cache.indices(new, layout, 3, 1, 2), [1])
        with self.assertRaisesRegex(ValueError, 'stale'):
            cache.indices(gen, layout, 3, 1, 2)

    def test_build_amortization(self):
        for rows in (0, 2048, 4096, 8192):
            one = structural_pairs([8]*64, 8192, rows, 512)
            eight = structural_pairs([8]*64, 8192, rows, 512, applies=8)
            self.assertEqual(eight['total_bytes'], 8*one['total_bytes']-7*129024)
            self.assertEqual(eight['rounds'], 8*one['rounds']-7*12)
            self.assertEqual(eight['extra_bytes_per_rank'], one['extra_bytes_per_rank'])
        for omitted in (16, 17):
            result = structural_pairs([1, 0], 8192, 8192-omitted, 1, applies=8)
            self.assertEqual(result['compressed'], omitted == 17)
